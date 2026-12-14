#!/usr/bin/env python3
"""K30 CPU checks, SM120 correctness gate and cold-weight vLLM microbench."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
import ctypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import traceback
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVIEW = ROOT / "reference/kernel30"
sys.path.insert(0, str(ROOT / "engine/kernels"))
from fi_k30 import CUBIN, PROBE, SPLITS, SYMBOLS, Plan, SkinnyLinear, compile_cubin, load_cubin, read_config, select_plan  # noqa: E402


@dataclass(frozen=True)
class Projection:
    name: str
    weight_keys: tuple[str, ...]
    n: int
    k: int
    padding: int = 0

    @property
    def kind(self):
        return self.name.split("_")[0]


def target_projections():
    result = []
    for layer in range(40):
        prefix = f"model.language_model.layers.{layer}."

        def add(name, n, k, *suffixes):
            result.append(Projection(name, tuple(prefix + s + ".weight" for s in suffixes), n, k))

        if layer % 4 == 3:
            add("qsa_qkv", 9216, 2048, *[f"self_attn.{s}_proj" for s in ("q", "k", "v")])
            add("qsa_o", 2048, 4096, "self_attn.o_proj")
        else:
            add("gdn_qkvz", 12288, 2048, "linear_attn.in_proj_qkv", "linear_attn.in_proj_z")
            add("gdn_out", 2048, 4096, "linear_attn.out_proj")
        add("shared_gu", 1024, 2048, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")
        add("shared_down", 2048, 512, "mlp.shared_expert.down_proj")
    return result


HEAD = Projection("head", ("lm_head.weight",), 248320, 2048)


def hc_projections(layers, n=320):
    for layer in layers:
        for site in ("attn", "mlp"):
            prefix = f"model.language_model.layers.{layer}.{site}_hyper_connection."
            yield Projection("hc_down", (prefix + "input_mix_weight_down.weight",
                                         prefix + "block_inject_weight.weight"), n, 8192, n - 260)
            yield Projection("hc_up", (prefix + "input_mix_weight_up.weight",), 8192, 256)


def gate_projections():
    body = [p for i, p in enumerate(target_projections()) if i // 4 in (0, 3, 39)]
    qsa = next(proj for proj in body if proj.name == "qsa_qkv")
    fused_qsa = Projection("qsa_qkv_indexer", (*qsa.weight_keys,
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"), 9856, 2048)
    return body + [HEAD, fused_qsa, *hc_projections((0,)), next(hc_projections((0,), n=272))]


class Checkpoint:
    def __init__(self, path):
        from safetensors import safe_open

        self.path, self.open = Path(path), safe_open
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            self.files = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", framework="pt") as shard:
                self.files = dict.fromkeys(shard.keys(), "model.safetensors")

    def load(self, projection):
        import torch

        # Copy only the requested tensors, never materialize whole shards.
        output = torch.empty((projection.n, projection.k), device="cuda", dtype=torch.bfloat16)
        offset = 0
        for key in projection.weight_keys:
            with self.open(self.path / self.files[key], framework="pt", device="cpu") as shard:
                tensor = shard.get_tensor(key)
                if tensor.dtype != torch.bfloat16 or tensor.ndim != 2 or tensor.shape[1] != projection.k:
                    raise ValueError(f"{key}: expected BF16 [N,{projection.k}], got {tensor.dtype} {tensor.shape}")
                output[offset:offset + tensor.shape[0]].copy_(tensor)
                offset += tensor.shape[0]
        if offset != projection.n - projection.padding:
            raise ValueError(f"{projection.name}: expected {projection.n - projection.padding} rows, got {offset}")
        if projection.padding:
            output[offset:].zero_()
        return output


@contextmanager
def vllm_context(model):
    import torch
    from vllm.config import KernelConfig, ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment

    torch.cuda.set_device(0)
    torch.manual_seed(30)
    torch.set_default_dtype(torch.bfloat16)
    config = VllmConfig(
        model_config=ModelConfig(model=str(model), dtype="bfloat16", trust_remote_code=True,
                                 skip_tokenizer_init=True, max_model_len=4096, language_model_only=True),
        kernel_config=KernelConfig(linear_backend_per_quant={"fp8_w8a8": "cutlass", "w8a16_fp8": "marlin"}),
    )
    with tempfile.TemporaryDirectory() as directory, set_current_vllm_config(config), torch.device("cuda"):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=Path(directory, "dist").as_uri())
        ensure_model_parallel_initialized(1, 1)
        with torch.inference_mode():
            yield


def baseline(weight, *, marlin=False, prefix=""):
    import torch
    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticChannelSym

    n, k = weight.shape
    spec = (QuantSpec(weight=kFp8StaticChannelSym, activation=None) if marlin
            else QuantSpec(weight=kFp8StaticChannelSym))
    config = OnlineQuantizationConfig(QuantizationConfigArgs(linear=spec))
    layer = ReplicatedLinear(k, n, bias=False, return_bias=False,
                             params_dtype=torch.bfloat16, quant_config=config, prefix=prefix)
    method = layer.quant_method
    expected = "MarlinFp8LinearKernel" if marlin else "CutlassFp8LinearKernel"
    actual = type(method.fp8_linear).__name__
    if actual != expected:
        raise RuntimeError(f"expected {expected}, got {actual}")
    layer.weight.weight_loader(layer.weight, weight)
    if not getattr(layer, "_already_called_process_weights_after_loading", False):
        if layer.weight.is_meta:
            raise RuntimeError("vLLM did not materialize the online FP8 weight")
        method.process_weights_after_loading(layer)
    return layer


def bits_equal(actual, expected):
    import torch

    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


def fp64_reference(x, cutlass):
    import torch

    n = cutlass.weight.shape[1]
    x64 = x.double()
    ref = torch.empty((x.shape[0], n), device=x.device, dtype=torch.float64)
    abs_sum = torch.empty_like(ref)
    for start in range(0, n, 4096):
        rows = slice(start, start + 4096)
        weight = cutlass.weight[:, rows].t().double()
        scale = cutlass.weight_scale.reshape(-1)[rows].double()
        ref[:, rows] = (x64 @ weight.t()) * scale
        abs_sum[:, rows] = (x64.abs() @ weight.abs().t()) * scale
    return ref, abs_sum


def accuracy(actual, ref, abs_sum):
    import torch

    rounded = ref.to(torch.bfloat16)
    exponent = torch.frexp(ref.abs().clamp_min(2.0**-126))[1]
    ulp = torch.exp2(exponent.double() - 8)
    delta = (actual.double() - rounded.double()).abs()
    if not torch.all(delta <= ulp + 2.0**-20 * abs_sum):
        raise AssertionError(f"FP64 error bound exceeded: {delta.max().item():.6g}")
    return (actual == rounded).double().mean().item()


def normalized_errors(actual, ref):
    error = (actual.double() - ref).abs()
    return (error.max() / ref.abs().max().clamp_min(1e-12)).item(), (
        error.norm() / ref.norm().clamp_min(1e-12)).item()


def check_widths(linear, x, base):
    ref, abs_sum = fp64_reference(x, base)
    whole = linear(x, tokens=16)
    for m in range(1, 17):
        inputs = x[:m]
        actual = linear(inputs)
        bits_equal(actual, whole[:m])
        if m <= 8:
            # Exercise the same tokens at new positions with a padded LDX.
            shifted = linear(x[16 - m:])
            bits_equal(shifted, whole[16 - m:])
        exact = accuracy(actual, ref[:m], abs_sum[:m])
        if exact < 0.97:
            raise AssertionError(f"M={m}: BF16 exact agreement {exact:.3%} below 97%")
        yield m, inputs, actual, ref[:m], exact


def graph_replay_check(linear, x):
    import torch

    n, m = linear.n, x.shape[0]
    storage = torch.full((16, n + 8), 55, dtype=torch.bfloat16, device=x.device)
    out = storage[:, :n]
    # Keep x's original leading stride in the graph.
    variants = (x.clone(), -x)
    expected = tuple(linear(value) for value in variants)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear(x, out=out)
    for replay in range(100):
        sample = replay % len(variants)
        x.copy_(variants[sample])
        storage.fill_(55)
        graph.replay()
        bits_equal(out[:m], expected[sample])
        assert torch.all(storage[m:] == 55) and torch.all(storage[:, n:] == 55)
        if linear.counters is not None:
            assert torch.count_nonzero(linear.counters).item() == 0
    x.copy_(variants[0])


def aux_stream_check(module, first, second, x):
    import torch

    left = SkinnyLinear(module, first.weight, first.weight_scale, Plan(4, 4))
    right = SkinnyLinear(module, second.weight, second.weight_scale, Plan(4, 4))
    variants = (x.clone(), -x)
    expected = [(left(value), right(value)) for value in variants]
    out_left, out_right = (torch.empty_like(value) for value in expected[0])
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        left(x, out=out_left)
        with torch.cuda.stream(side):
            right(x, out=out_right)
        main.wait_stream(side)
    for replay in range(100):
        sample = replay % len(variants)
        x.copy_(variants[sample])
        out_left.fill_(55)
        out_right.fill_(55)
        graph.replay()
        bits_equal(out_left, expected[sample][0])
        bits_equal(out_right, expected[sample][1])
        assert torch.count_nonzero(left.counters).item() == 0
        assert torch.count_nonzero(right.counters).item() == 0
    x.copy_(variants[0])
    print("K30 GPU PASS independent split-K workspaces on main and auxiliary graph streams", flush=True)


def patched_linear_check(checkpoint, cubin):
    import torch
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.online import fp8

    proj = gate_projections()[0]
    with patch.dict(os.environ, {"FI_K30": "1", "FI_WQ_CUBIN": str(cubin),
                                 "FI_WQ_CLASSES": "gdn", "FI_WQ_CONFIG": "",
                                 "FI_WQ_MAX_M": "8"}):
        layer = baseline(checkpoint.load(proj), prefix="model.layers.0.linear_attn.in_proj_qkvz")
        binding = getattr(layer, "_fi_wq", None)
        if binding is None:
            raise AssertionError("K30 binding missing; install vm/patch_vllm_k30.py before --gpu")
        linear = binding[0]
        method = layer.quant_method
        backend = method.fp8_linear
        inputs = torch.randn((17, proj.k + 8), dtype=torch.bfloat16, device="cuda")[:, :proj.k]
        stock_apply = method._fi_k30_stock_apply
        short_method = copy(method)
        with patch.object(method, "_fi_k30_stock_apply", wraps=stock_apply) as stock:
            for m in range(1, 9):
                bits_equal(layer(inputs[:m]), linear(inputs[:m]))
            stock.assert_not_called()
            for m in (9, 17):
                x = inputs[:m].contiguous()
                bits_equal(layer(x), backend.apply_weights(layer, x, None))
            assert stock.call_count == 2
            x = inputs[:4].contiguous()
            bias = torch.ones(proj.n, dtype=x.dtype, device=x.device)
            bits_equal(method.apply(layer, x, bias), backend.apply_weights(layer, x, bias))
            # Model the shortlist's copied binding, sliced tensors and backend
            # whose logical width is adjusted to the shortlist size.
            n = 1024
            proxy = SimpleNamespace(
                _fi_wq=binding, weight=layer.weight[:, :n].clone(),
                weight_scale=layer.weight_scale[:n].clone(), input_scale=None)
            short_method.fp8_linear = copy(backend)
            short_method.fp8_linear.logical_output_size = n
            # short_method was copied before `method` was patched, so its stock
            # calls are counted by a separate wrapper, not by `stock`.
            with patch.object(short_method, "_fi_k30_stock_apply",
                              wraps=short_method._fi_k30_stock_apply) as short_stock:
                actual = short_method.apply(proxy, x)
            assert short_stock.call_count == 1
            assert actual.shape == (4, n)
            bits_equal(actual, short_method.fp8_linear.apply_weights(proxy, x, None))
            data, scale = backend.quant_fp8(x, None, None)
            quantized = QuantizedActivation(data, scale, x.dtype, x.shape, backend.input_quant_key())
            bits_equal(method.apply(layer, quantized), backend.apply_weights(layer, quantized, None))
            assert stock.call_count == 4
            with patch.object(fp8.envs, "VLLM_BATCH_INVARIANT", True):
                bits_equal(method.apply(layer, x), stock_apply(layer, x, None))
            assert stock.call_count == 5
    print("K30 GPU PASS patched PTPC dispatch, cloned binding and stock fallback paths", flush=True)


def correctness(module, checkpoint, cubin, draft=None):
    import torch
    from vllm.model_executor.layers.quantization.online.fp8 import _fp8_channel_scale, _fp8_quant_per_channel

    bits = torch.empty(256, device="cuda", dtype=torch.int32)
    module.launch(PROBE, (2, 1), torch.cuda.current_stream().cuda_stream,
                  [ctypes.c_void_p(bits.data_ptr())])
    codes = torch.arange(256, device="cuda", dtype=torch.int32)
    pairs = torch.stack((codes ^ 0x5A, codes), dim=1).to(torch.uint8)
    actual = bits.view(torch.bfloat16).view(256, 2)
    expected = pairs.view(torch.float8_e4m3fn).to(torch.bfloat16)
    finite = (pairs & 127) != 127
    bits_equal(actual[finite], expected[finite])
    assert torch.isnan(actual[~finite]).all()
    print("K30 GPU PASS all 256 FP8 probe codes in both packed halves", flush=True)
    patched_linear_check(checkpoint, cubin)

    projections = [(p, checkpoint) for p in gate_projections()]
    if draft is not None:
        projections.extend((p, draft) for p in draft_projections(draft))
    for index, (proj, source) in enumerate(projections):
        weight = source.load(proj)
        base = baseline(weight)
        marlin = baseline(weight, marlin=True)
        scale = _fp8_channel_scale(weight.amax(dim=-1, keepdim=True).maximum(-weight.amin(dim=-1, keepdim=True)))
        raw = _fp8_quant_per_channel(weight, scale)
        torch.testing.assert_close(raw.view(torch.uint8), base.weight.t().view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(scale, base.weight_scale, atol=0, rtol=0)
        del raw, scale, weight
        plan = select_plan(proj.n, proj.k)
        linear = SkinnyLinear(module, base.weight, base.weight_scale, plan)
        samples = []
        for seed in range(3):
            generator = torch.Generator(device="cuda").manual_seed(3000 + seed)
            for outliers in (False, True):
                # Aligned, non-contiguous X exercises the serving stride path.
                padded = torch.randn((16, proj.k + 8), device="cuda", dtype=torch.bfloat16, generator=generator)
                x = padded[:, :proj.k]
                if outliers:
                    mask = torch.rand(x.shape, device="cuda", dtype=torch.float32, generator=generator) < 0.01
                    x[mask] *= 64
                for m, inputs, actual, expected, exact in check_widths(linear, x, base):
                    samples.append(exact)
                    ours = normalized_errors(actual, expected)
                    stock_inputs = inputs.contiguous()
                    w8a8 = normalized_errors(base(stock_inputs), expected)
                    w8a16 = normalized_errors(marlin(stock_inputs), expected)
                    if any(a > b or a > max(1.05 * c, c + 1e-4)
                           for a, b, c in zip(ours, w8a8, w8a16)):
                        raise AssertionError(f"{proj.name} M={m} seed={seed} outliers={outliers}: "
                                             f"normalized max/L2 ours={ours}, CUTLASS={w8a8}, Marlin={w8a16}")
        graph_replay_check(linear, x[:7])
        graph_replay_check(linear, x[:13])
        print(f"K30 GPU PASS {index + 1}/{len(projections)} {proj.name} {proj.n}x{proj.k} "
              f"BF16 exact mean={statistics.mean(samples):.3%} min={min(samples):.3%}", flush=True)

    # Exercise KW1/S>1 even when the default plans use KW4 for split-K.
    proj = next(p for p in gate_projections() if p.name == "shared_gu")
    base = baseline(checkpoint.load(proj))
    x = torch.randn((16, proj.k), device="cuda", dtype=torch.bfloat16)
    ref, abs_sum = fp64_reference(x, base)
    for kw in (1, 4):
        for splits in SPLITS:
            plan = Plan(kw, splits)
            if plan.valid(proj.n, proj.k):
                linear = SkinnyLinear(module, base.weight, base.weight_scale, plan)
                accuracy(linear(x), ref, abs_sum)
                bits_equal(linear(x[:8]), linear(x, tokens=16)[:8])
                graph_replay_check(linear, x[:13])
    second = next(p for p in target_projections()[4:] if p.name == "shared_gu")
    aux_stream_check(module, base, baseline(checkpoint.load(second)), x[:8])

    # Exercise an odd number of 256-K batches even without a drafter checkpoint.
    for n, k, plan in ((64, 768, Plan(1, 1)), (2048, 6144, Plan(4, 2)),
                       (2048, 10240, Plan(4, 2))):
        base = baseline(torch.randn((n, k), device="cuda", dtype=torch.bfloat16))
        linear = SkinnyLinear(module, base.weight, base.weight_scale, plan)
        x = torch.randn((16, k + 8), device="cuda", dtype=torch.bfloat16)[:, :k]
        for m, inputs, actual, _, _ in check_widths(linear, x, base):
            if m <= 8:
                # With the caching allocator disabled, memcheck can catch an
                # unpredicated read past this exact-size activation allocation.
                bits_equal(linear(inputs.contiguous()), actual)
        graph_replay_check(linear, x[:13])


def draft_projections(checkpoint):
    """Read the optional DFlash2 body layout from its local BF16 checkpoint."""
    keys = checkpoint.files
    groups = {}
    for key in sorted(keys):
        parts = key.split(".")
        if "layers" in parts:
            pos = parts.index("layers")
            if pos + 1 < len(parts) and parts[pos + 1].isdigit():
                prefix = ".".join(parts[:pos + 2])
                groups[prefix] = int(parts[pos + 1])

    def make(suffix, names):
        shapes = []
        for key in names:
            with checkpoint.open(checkpoint.path / keys[key], framework="pt", device="cpu") as shard:
                shapes.append(shard.get_slice(key).get_shape())
        k = shapes[0][1]
        if any(len(shape) != 2 or shape[1] != k for shape in shapes):
            raise ValueError(f"incompatible draft checkpoint tensors: {names}")
        return Projection(f"draft_{suffix}", tuple(names), sum(shape[0] for shape in shapes), k)

    result, context = [], []
    for prefix in sorted(groups, key=groups.get):
        for name, suffixes in (("qkv", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
                               ("o", ("self_attn.o_proj",)),
                               ("gu", ("mlp.gate_proj", "mlp.up_proj")),
                               ("down", ("mlp.down_proj",))):
            names = tuple(f"{prefix}.{suffix}.weight" for suffix in suffixes)
            if all(key in keys for key in names):
                result.append(make(name, names))
                if name == "qkv":
                    context.extend(names[1:])
                continue
            packed = {"qkv": "self_attn.qkv_proj", "gu": "mlp.gate_up_proj"}.get(name)
            packed_key = f"{prefix}.{packed}.weight"
            if packed and packed_key in keys:
                result.append(make(name, (packed_key,)))
    for key in keys:
        if key.split(".")[-2:] == ["fc", "weight"]:
            result.append(make("fc", (key,)))
    if context:
        result.append(make("context_kv", context))
    if not result:
        raise ValueError("no DFlash2 body projections found in --draft-dir")
    for proj in result:
        if select_plan(proj.n, proj.k) is None:
            print(f"K30 draft stock fallback {proj.name} {proj.n}x{proj.k}", flush=True)
    return [p for p in result if select_plan(p.n, p.k) is not None]


@dataclass
class BenchLayer:
    proj: Projection
    weight: object
    cutlass: object
    marlin: object


def graph_times(work, evict=None):
    import torch

    work()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        work()
    for _ in range(20):
        if evict is not None:
            evict()
        graph.replay()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(200)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for start, end in zip(starts, ends):
        if evict is not None:
            evict()
        start.record()
        graph.replay()
        end.record()
    ends[-1].synchronize()
    values = sorted(start.elapsed_time(end) * 1000 for start, end in zip(starts, ends))
    return statistics.median(values), values[math.ceil(0.95 * len(values)) - 1]


def benchmark(module, checkpoint, config_out, draft=None, *, correctness_passed):
    import torch
    import torch.nn.functional as F

    chain_count = 160
    hc = list(hc_projections(range(40)))
    projections = [(proj, checkpoint) for proj in (*target_projections(), HEAD, *hc)]
    if draft is not None:
        projections.extend((proj, draft) for proj in draft_projections(draft))
    all_layers, groups, shapes = [], defaultdict(list), defaultdict(list)
    for proj, source in projections:
        weight = source.load(proj)
        layer = BenchLayer(proj, weight, baseline(weight), baseline(weight, marlin=True))
        all_layers.append(layer)
        groups[proj.name].append(layer)
        shapes[proj.n, proj.k].append(layer)
    core = all_layers[:chain_count]
    if sum(layer.cutlass.weight.numel() for layer in core) != 1_405_091_840:
        raise AssertionError("incorrect attn8 chain shape or count")

    # Even a short class graph sees cold weights. The 256 MiB buffer is
    # touched outside the timed span and is twice the G4's measured L2.
    eviction = torch.ones(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    eviction_sink = torch.empty((), dtype=eviction.dtype, device=eviction.device)

    def evict():
        torch.sum(eviction, dim=(0,), out=eviction_sink)

    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    resident = {kw: module.active_blocks_per_sm(SYMBOLS[kw, 8]) for kw in (1, 4)}
    widths = (1, 4, 8)
    inputs = {k: torch.randn((8, k), dtype=torch.bfloat16, device="cuda") for _, k in shapes}

    def work(layers, m, arm, plans=None, keep=None):
        calls = []
        for layer in layers:
            p = layer.proj
            x = inputs[p.k][:m]
            if arm == "ours" and (keep is None or p.kind in keep):
                linear = SkinnyLinear(module, layer.cutlass.weight, layer.cutlass.weight_scale,
                                      plans[p.n, p.k])
                calls.append((linear, (x,)))
            elif arm in ("cutlass", "ours"):
                calls.append((layer.cutlass, (x,)))
            elif arm == "marlin":
                calls.append((layer.marlin, (x,)))
            else:
                calls.append((F.linear, (x, layer.weight)))

        def run():
            for call, args in calls:
                call(*args)

        return run

    plans = {}
    for (n, k), layers in shapes.items():
        trials = {}
        for kw in (1, 4):
            for split in SPLITS:
                plan = Plan(kw, split)
                if not plan.valid(n, k):
                    continue
                trials[plan] = [graph_times(work(layers, m, "ours", {(n, k): plan}), evict)[0]
                                for m in widths]
                ctas = math.prod(plan.grid(n))
                print(f"K30 SWEEP {n}x{k} KW{kw}S{split} "
                      f"ctas={ctas} sms={sms} blocks_per_sm={resident[kw]} "
                      f"waves={ctas / (sms * resident[kw]):.3f} "
                      f"m1={trials[plan][0] / len(layers):.3f} "
                      f"m4={trials[plan][1] / len(layers):.3f} "
                      f"m8={trials[plan][2] / len(layers):.3f}", flush=True)
        # One plan across M preserves batch invariance. Weight verify width 8
        # twice in the median-time objective.
        plans[n, k] = min(trials, key=lambda p: sum(trials[p]) + trials[p][-1])
    if correctness_passed:
        for (n, k), plan in plans.items():
            base = shapes[n, k][0].cutlass
            linear = SkinnyLinear(module, base.weight, base.weight_scale, plan)
            x = torch.randn((16, k + 8), device="cuda", dtype=torch.bfloat16)[:, :k]
            for outliers in (False, True):
                if outliers:
                    x[torch.rand(x.shape, device=x.device, dtype=torch.float32) < 0.01] *= 64
                for _ in check_widths(linear, x, base):
                    pass
            graph_replay_check(linear, x[:7])
            graph_replay_check(linear, x[:13])
            print(f"K30 CONFIG PASS {n}x{k} KW{plan.kw}S{plan.splits}", flush=True)

    results = {}

    def measure(label, layers, m, cold, keep=None):
        modes = ("ours", "cutlass", "marlin", "bf16")
        values = {arm: graph_times(work(layers, m, arm, plans, keep), evict if cold else None)
                  for arm in modes}
        divisor = len(layers) if cold else 1
        med = {arm: values[arm][0] / divisor for arm in modes}
        p = layers[0].proj
        shape = f"{label}_{p.n}x{p.k}_M{m}" if cold else f"{label}_M{m}"
        print(f"K30 BENCH {shape} {med['ours']:.3f} {med['cutlass']:.3f} "
              f"{med['cutlass']/med['ours']:.4f}", flush=True)
        details = " ".join(f"{arm}={med[arm]:.3f} p95_{arm}={values[arm][1]/divisor:.3f}" for arm in modes)
        plan = plans[p.n, p.k]
        cfg = f" cfg=KW{plan.kw}S{plan.splits}" if cold else ""
        print(f"WQ BENCH {label} M={m} {details}{cfg}", flush=True)
        return med

    for name, layers in groups.items():
        # Draft can contain heterogeneous shapes (e.g. a distinct full-attn
        # block). Group benchmark output by both label and shape.
        by_shape = defaultdict(list)
        for layer in layers:
            by_shape[layer.proj.n, layer.proj.k].append(layer)
        for (n, k), same_shape in by_shape.items():
            label = name if len(by_shape) == 1 else f"{name}_{n}x{k}"
            for m in widths:
                results[label, m] = measure(label, same_shape, m, True)

    for m in widths:
        results["attn8", m] = measure("attn8", core, m, False)

    eligible = set()
    saving = 0.0
    for kind, threshold in (("gdn", 0.8), ("qsa", 0.8), ("shared", 0.85)):
        names = [name for name, layers in groups.items() if layers[0].proj.kind == kind]

        def totals(m, arm):
            return sum(len(groups[name]) * results[name, m][arm] for name in names)

        if (totals(8, "ours") <= threshold * totals(8, "cutlass") and
                all(totals(m, "ours") <= totals(m, "cutlass") for m in widths)):
            eligible.add(kind)
            saving += (totals(8, "cutlass") - totals(8, "ours")) * (0.5 if kind == "shared" else 1)

    if eligible == {"gdn", "qsa", "shared"}:
        deploy = {m: results["attn8", m] for m in widths}
    else:
        deploy = {m: measure("eligible_attn8", core, m, False, eligible) for m in widths}
    passes_chain = (all(deploy[m]["ours"] <= (0.8 if m == 8 else 0.9) * deploy[m]["cutlass"]
                        for m in widths) and deploy[8]["ours"] <= 0.9 * deploy[8]["marlin"])
    passes_absolute = results["gdn_qkvz", 8]["ours"] <= 20.1
    head = results["head", 8]
    if head["ours"] <= 0.9 * head["cutlass"]:
        eligible.add("head")
    verdict = "NO-GO"
    if correctness_passed and passes_chain and passes_absolute and saving >= 150:
        verdict = "GO" if saving >= 300 else "INFO"
    if correctness_passed:
        config_out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=config_out.parent, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_text(json.dumps({f"{n}x{k}": {"kw": p.kw, "splits": p.splits}
                                          for (n, k), p in plans.items()}, indent=2) + "\n")
            if read_config(staged) != plans:
                raise AssertionError("serving config did not round-trip")
            staged.replace(config_out)
        finally:
            staged.unlink(missing_ok=True)
        print(f"K30 BENCH CONFIG {config_out}", flush=True)
    classes = ",".join(sorted(eligible))
    print(f"WQ GATE: {verdict} saving_us={saving:.1f} classes={classes}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--require-torch", action="store_true", help="fail the CPU gate if Torch parity cannot run")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--gpu", nargs="*", metavar="CUBIN_OR_MODEL",
                        help="run correctness; optional legacy arguments CUBIN MODEL_DIR")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--model-dir", type=Path, help="local BF16 Qwen4 checkpoint")
    parser.add_argument("--draft-dir", type=Path, help="optional local BF16 DFlash2 checkpoint")
    parser.add_argument("--cubin", type=Path, default=REVIEW / CUBIN, help="compile output path")
    parser.add_argument("--config-out", type=Path, default=REVIEW / "runs/wq_config.json")
    args = parser.parse_args()
    if args.gpu is not None and len(args.gpu) not in (0, 2):
        parser.error("--gpu takes either no values or CUBIN MODEL_DIR")
    if args.gpu:
        args.cubin, args.model_dir = map(Path, args.gpu)
    gpu_requested = args.gpu is not None or args.bench
    if args.cpu or args.compose or not gpu_requested:
        sys.path.insert(0, str(REVIEW))
        from test_reference import composition_test, cpu_test

        if args.cpu or not (args.compose or gpu_requested):
            cpu_test(require_torch=args.require_torch)
        if args.compose:
            composition_test()
    if not gpu_requested:
        return 0

    try:
        if args.model_dir is None or not args.model_dir.is_dir():
            raise ValueError("GPU tests require a local BF16 checkpoint via --model-dir")
        if args.draft_dir is not None and not args.draft_dir.is_dir():
            raise ValueError("--draft-dir must be a local BF16 DFlash2 checkpoint")
        source = ROOT / "engine/kernels/fi_wq_skinny.cu"
        if not source.is_file():
            source = HERE / source.name
        cubin = compile_cubin(source, args.cubin)
        print(f"K30 BUILD PASS {cubin} (four kernels, <=128 registers, no stack or spills)", flush=True)
        # The baseline must remain on vLLM even when the patched package is installed.
        import torch

        with (patch.dict(os.environ, {"FI_K30": "0", "VLLM_BATCH_INVARIANT": "0"}),
              vllm_context(args.model_dir.resolve())):
            torch.cuda.init()
            module = load_cubin(cubin, torch.cuda.current_device())
            checkpoint = Checkpoint(args.model_dir)
            draft = Checkpoint(args.draft_dir) if args.draft_dir else None
            failed = False
            if args.gpu is not None:
                try:
                    correctness(module, checkpoint, cubin, draft)
                except Exception:
                    traceback.print_exc()
                    print("K30 GATE FAIL", flush=True)
                    failed = True
                else:
                    print("K30 GATE PASS", flush=True)
            if args.bench:
                try:
                    benchmark(module, checkpoint, args.config_out, draft,
                              correctness_passed=args.gpu is not None and not failed)
                except Exception:
                    traceback.print_exc()
                    print("K30 BENCH FAIL", flush=True)
                    failed = True
            return int(failed)
    except Exception as exc:
        print(f"K30 error: {exc}", file=sys.stderr, flush=True)
        print("K30 GATE FAIL" if args.gpu is not None else "K30 BENCH FAIL", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
