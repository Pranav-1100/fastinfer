"""Run39 group-64 weight quantize/dequantize, preserving the serving dtype."""
import os

import numpy as np

MODES = ("int8", "e4m3")
_MAG_CODES = np.arange(127, dtype=np.int16)
_EXP, _MANT = _MAG_CODES >> 3, _MAG_CODES & 7
_FP8_MAG = np.where(_EXP == 0, _MANT * 2.0**-9,
                    np.ldexp(1.0 + _MANT / 8.0, _EXP - 7)).astype(np.float32)


def quantize(weight, mode):
    if mode not in MODES or weight.ndim != 2 or weight.shape[1] % 64:
        raise ValueError(f"invalid HC group-64 shape or mode: {weight.shape}, {mode}")
    groups = np.asarray(weight, dtype=np.float32).reshape(weight.shape[0], -1, 64)
    if not np.isfinite(groups).all():
        raise ValueError("HC weights must be finite")
    limit = 127 if mode == "int8" else 448
    peak = np.max(np.abs(groups), axis=-1, keepdims=True)
    scale = np.where(peak == 0, np.float32(1), peak / np.float32(limit))
    units = np.clip(groups / scale, -limit, limit)
    if mode == "int8":
        return np.rint(units).astype(np.int8), scale

    magnitude = np.abs(units)
    # At each exponent the representable values are uniformly spaced.
    # ldexp handles the fixed subnormal quantum and exponent boundaries.
    _, exponent = np.frexp(magnitude)
    quantum_exp = np.maximum(exponent.astype(np.int16) - 4, -9)
    mantissa = np.rint(np.ldexp(magnitude, -quantum_exp)).astype(np.int16)
    codes = np.where(magnitude == 0, 0, mantissa + np.maximum(quantum_exp + 9, 0) * 8)
    return (codes | np.where(np.signbit(units), 128, 0)).astype(np.uint8), scale


def dequantize(codes, scale):
    values = (codes.astype(np.float32) if codes.dtype == np.int8 else
              np.copysign(_FP8_MAG[codes & 127], np.where(codes & 128, -1.0, 1.0)).astype(np.float32))
    return (values * scale).reshape(codes.shape[0], -1)


def simulated_weight(weight, mode):
    import torch

    fp32 = weight.detach().to(device="cpu", dtype=torch.float32).numpy()
    return torch.from_numpy(dequantize(*quantize(fp32, mode))).to(weight)


def hc_weights(module):
    down = (module.input_mix_weight_down_block_inject if module.use_combine
            else module.input_mix_weight_down)
    return down.weight, module.input_mix_weight_up.weight


def simulate_hc(model):
    mode = os.environ.get("FI_RUN39_HC", "off")
    if mode == "off":
        return
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    if mode not in MODES:
        raise ValueError(f"unknown FI_RUN39_HC={mode}")
    applied = 0
    for module in model.modules():
        if isinstance(module, GatedResidual):
            for weight in hc_weights(module):
                weight.data.copy_(simulated_weight(weight, mode))
                applied += 1
    if not applied:  # The DFlash2 draft model has no HC mixers.
        return
    if applied != 162:
        raise RuntimeError(f"run39 HC expected 162 matrices, changed {applied}")
    print(f"FI_RUN39_HC {mode} matrices={applied}", flush=True)
