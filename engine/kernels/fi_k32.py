"""SM120 W8A16 HyperConnection for Qwen4Exp NVIDIA decode."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import logging
import os
from pathlib import Path

from .fi_k30 import CUBIN, HC_SYMBOLS, Plan, load_cubin

LOG = logging.getLogger(__name__)
HIDDEN, STREAMS, RANK = 2048, 4, 256
WIDTH = HIDDEN * STREAMS
DOWN_PLAN = Plan(4, 8)
UP_PLAN = Plan(4, 1)


def pack_weights(down, up, inject):
    """Use vLLM's PTPC quantizer and place the four up rows for one hidden index together."""
    from vllm.model_executor.layers.quantization.online.fp8 import (
        _fp8_channel_scale,
        _fp8_quant_per_channel,
    )

    def quantize(weight):
        scale = _fp8_channel_scale(weight.amax(-1, keepdim=True).maximum(
            -weight.amin(-1, keepdim=True)))
        return _fp8_quant_per_channel(weight, scale), scale.reshape(-1)

    if inject:
        padded = down.new_zeros((320, WIDTH))
        padded[:RANK + STREAMS].copy_(down[:RANK + STREAMS])
        down = padded
    up = up.view(STREAMS, HIDDEN, RANK).transpose(0, 1).reshape(WIDTH, RANK)
    return *quantize(down), *quantize(up)


def plain_weights(module):
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    down = (module.input_mix_weight_down_block_inject if module.use_combine
            else module.input_mix_weight_down)
    up = module.input_mix_weight_up
    down_cls = MergedColumnParallelLinear if module.use_combine else ReplicatedLinear
    if (type(down) is down_cls and type(up) is ReplicatedLinear and
            all(type(linear.quant_method) is UnquantizedLinearMethod and linear.bias is None
                for linear in (down, up))):
        return down.weight, up.weight
    return None


@dataclass
class HyperConnection:
    module: object
    down: object
    down_scale: object
    up: object
    up_scale: object
    source_down: object
    source_up: object

    def __call__(self, residual, norm, eps, block=None, previous=None, shared=None, gate=None):
        import torch

        m = residual.shape[0]
        n = self.down.shape[0]
        ws_shape, counter_shape = DOWN_PLAN.scratch(n)
        ws = residual.new_empty(ws_shape, dtype=torch.float32)
        counters = residual.new_empty(counter_shape, dtype=torch.int32)
        normalized = residual.new_empty((m, WIDTH))
        combined = residual.new_empty((m, WIDTH)) if block is not None else residual
        latent = residual.new_empty((m, RANK))
        injection = residual.new_empty((m, STREAMS)) if n == 320 else None
        mixed = residual.new_empty((m, HIDDEN))
        stream = torch.cuda.current_stream(residual.device).cuda_stream

        def launch(symbol, grid, tensors, integers, floats=()):
            args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in tensors]
            args.extend(ct.c_int(i) for i in integers)
            args.extend(ct.c_float(f) for f in floats)
            self.module.launch(symbol, grid, stream, args)

        launch(HC_SYMBOLS[0], (m * STREAMS, 1),
               (residual, block, previous, shared, gate, norm, combined, normalized, counters),
               (residual.stride(0), block.stride(0) if block is not None else 0,
                previous.stride(0) if previous is not None else 0,
                shared.stride(0) if shared is not None else 0,
                0 if norm.numel() == HIDDEN else HIDDEN, counters.numel()), (eps,))
        launch(HC_SYMBOLS[1], DOWN_PLAN.grid(n),
               (self.down, self.down_scale, normalized, latent, injection, ws, counters),
               (n, m, DOWN_PLAN.splits))
        launch(HC_SYMBOLS[2], UP_PLAN.grid(WIDTH),
               (self.up, self.up_scale, latent, normalized, mixed), (m,))
        return combined, mixed, injection


def prepare(module):
    """Rebuild from finalized BF16 weights, retaining addresses for replay on reload."""
    import torch

    old = getattr(module, "_fi_k32_hc", None)
    if (module.hc_count, module.hidden_size, module.hc_lowrank) != (STREAMS, HIDDEN, RANK):
        return
    weights = plain_weights(module)
    if weights is None:
        return
    down, up = weights
    norm = module.hc_norm.weight
    down_widths = (272, 320) if module.use_combine else (256,)
    if (down.ndim != 2 or down.shape[0] not in down_widths or down.shape[1] != WIDTH or
            up.shape != (WIDTH, RANK) or norm.numel() not in (HIDDEN, WIDTH) or
            any(not t.is_cuda or t.device != down.device or t.dtype != torch.bfloat16
                or not t.is_contiguous() for t in (down, up, norm)) or
            torch.cuda.get_device_capability(down.device) != (12, 0)):
        return
    path = os.environ.get("FI_WQ_CUBIN", str(Path(__file__).with_name(CUBIN)))
    driver = load_cubin(path, down.device, HC_SYMBOLS)
    packed = pack_weights(down, up, module.use_combine)
    if (old is not None and old.module is driver and old.down.device == down.device and
            old.down.shape == packed[0].shape):
        for dest, src in zip((old.down, old.down_scale, old.up, old.up_scale), packed):
            dest.copy_(src)
        old.source_down, old.source_up = down, up
    else:
        module._fi_k32_hc = HyperConnection(driver, *packed, down, up)
    return down.device


def prepare_model(model):
    import torch
    import vllm.envs as envs
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    if envs.VLLM_BATCH_INVARIANT:
        return
    devices = set()
    count = 0
    for module in model.modules():
        if isinstance(module, GatedResidual):
            device = prepare(module)
            if device is not None:
                devices.add(device)
                count += 1
    for device in devices:
        torch.cuda.current_stream(device).synchronize()
    if count:
        LOG.info("FI_K32_HC prepared %d mixers", count)


def try_mix(module, residual, output=None, previous=None, *, combine=False):
    import torch
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    binding = getattr(module, "_fi_k32_hc", None)
    if (binding is None or type(residual) is not torch.Tensor or residual.ndim != 2 or
            not 1 <= residual.shape[0] <= 8):
        return None
    weights = plain_weights(module)
    if weights is None or weights[0] is not binding.source_down or weights[1] is not binding.source_up:
        return None

    m = residual.shape[0]
    device = binding.down.device

    def valid(x, width):
        return (type(x) is torch.Tensor and x.device == device and x.dtype == torch.bfloat16
                and x.shape == (m, width) and x.stride(1) == 1
                and width <= x.stride(0) < 2**28)

    norm = module.hc_norm.weight
    if (not valid(residual, WIDTH) or norm.device != device or norm.dtype != torch.bfloat16
            or not norm.is_contiguous() or norm.numel() not in (HIDDEN, WIDTH)):
        return None
    block, shared, gate = output, None, None
    if isinstance(output, GatedSharedMoEOutput):
        block, shared, gate = output.routed, output.shared, output.shared_gate
        if not valid(shared, HIDDEN) or not valid(gate, 1) or not gate.is_contiguous():
            return None
    if combine and not valid(block, HIDDEN):
        return None
    if previous is not None and (block is None or not valid(previous, STREAMS)):
        return None
    return binding(residual, norm, module.config.rms_norm_eps, block, previous, shared, gate)
