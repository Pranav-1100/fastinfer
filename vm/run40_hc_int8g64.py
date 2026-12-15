"""Host packing for the SM120 HC group-64 Triton path."""
import os

if __package__:
    from .run39_hc_quant import quantize
else:
    from run39_hc_quant import quantize

GROUP = 64
MIXERS = 81


def enabled(environ):
    value = environ.get("FI_HC_INT8G64", "0")
    if value == "0":
        return False
    if value != "1":
        raise ValueError("FI_HC_INT8G64 must be 0 or 1")
    if environ.get("FI_HC_TRITON120") != "1":
        raise ValueError("FI_HC_INT8G64=1 requires FI_HC_TRITON120=1")
    return True


def pack(weight):
    codes, scales = quantize(weight, "int8")
    return codes.reshape(weight.shape), scales.reshape(weight.shape[0], weight.shape[1] // GROUP)


def pack_tensor(weight):
    import torch

    codes, scales = pack(weight.detach().to(device="cpu", dtype=torch.float32).numpy())
    return tuple(torch.from_numpy(array).to(device=weight.device) for array in (codes, scales))


def projections(mixer):
    down = (mixer.input_mix_weight_down_block_inject if mixer.use_combine
            else mixer.input_mix_weight_down)
    return down, mixer.input_mix_weight_up


def pack_mixer(mixer):
    import torch

    for layer in projections(mixer):
        codes, scales = pack_tensor(layer.weight)
        layer.weight = torch.nn.Parameter(codes, requires_grad=False)
        layer.register_buffer("_fi_hc_g64_scale", scales, persistent=False)
    mixer._fi_hc_int8g64 = True


def prepare_model(model):
    if not enabled(os.environ):
        return

    import torch
    from vllm import envs
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.platforms import current_platform

    mixers = [module for module in model.modules() if isinstance(module, GatedResidual)]
    if not mixers:  # DFlash2 drafter
        return
    if len(mixers) != MIXERS:
        raise RuntimeError(f"FI_HC_INT8G64 expected {MIXERS} mixers, found {len(mixers)}")
    if envs.VLLM_BATCH_INVARIANT or not current_platform.is_device_capability_family(120):
        raise RuntimeError("FI_HC_INT8G64 requires SM120 with batch invariance disabled")
    for mixer in mixers:
        if getattr(mixer, "_fi_hc_int8g64", False):
            raise RuntimeError("FI_HC_INT8G64 requires a fresh model load")
        down, up = (layer.weight for layer in projections(mixer))
        for weight, shape in ((down, (256 + (4 + mixer.pad_size if mixer.use_combine else 0), 8192)),
                              (up, (8192, 256))):
            if weight.shape != shape or weight.dtype != torch.bfloat16 or not weight.is_cuda:
                raise RuntimeError(f"FI_HC_INT8G64 expected CUDA BF16 HC matrix {shape}")
    for mixer in mixers:
        pack_mixer(mixer)
    print(f"FI_HC_INT8G64 packed mixers={len(mixers)} matrices={2 * len(mixers)}", flush=True)
