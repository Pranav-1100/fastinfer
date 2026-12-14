#!/usr/bin/env python3
"""FI_HC_QUANT=off|fp8|nvfp4 on the pinned vLLM wheel (32f238dfd): online load-time
quantization of Qwen4 HyperConnection (GatedResidual) down/up weights for decode.

Why `--quantization-config` targets alone cannot quantize HC in stock vLLM 32f238dfd:
  1. `vllm/models/qwen4_exp/nvidia/hyperconnection.py` (`GatedResidual.__init__`)
     hardcodes `quant_config=None` on all three HC linears:
       - `input_mix_weight_down_block_inject` (MergedColumnParallelLinear, 80 modules)
       - `input_mix_weight_down` (ReplicatedLinear, final mixer)
       - `input_mix_weight_up` (ReplicatedLinear, 81 modules)
     In `LinearBase.__init__`, `quant_config=None` unconditionally installs
     `UnquantizedLinearMethod()` without consulting `vllm_config.quant_config`, so
     `--quantization-config '{"targets": ...}'` silently leaves all 162 HC linears
     in BF16 (verified in run25 `q_nvfp4x_marlin_body_attn8.server.log:68`).
  2. Even if `quant_config` were forwarded, `OnlineLinearBase.create_weights()`
     registers `weight` on `device="meta"` with `dtype=torch.bfloat16` before
     materialization. `GatedResidual.__init__` caches `self._use_hc_down_silu=True`
     and `self._use_hc_up_gate_mix_small_m=True` from that meta BF16 dtype; after
     `process_weights_after_loading()` swaps in packed FP8/NVFP4 weights, decode
     (`M <= 32`) still dispatches to the BF16-only CuTeDSL `hc_down_silu` and
     `hc_up_gate_mix_small_m` kernels and crashes.
  3. Stock `self.pad_size = (-(hc_lowrank + hc_count)) % 16 = 12` gives `N = 272`.
     Because `272 % 64 != 0`, Marlin pads `272 -> 320` and runs an extra
     `marlin_unpad_output` (`output[..., :272].contiguous()`) copy kernel on every
     one of the 80 `hc_down` calls per step, right before `.split()` discards the
     padded columns anyway. Aligning `self.pad_size` to 64 (`60 -> N = 320`) when
     quantized makes `padded_n == size_n == 320` (zero extra VRAM vs Marlin's own
     320-row repack, and 80 fewer copy kernel launches per decode step).

Modes (`FI_HC_QUANT`, default `off`, activations stay BF16, execution order unchanged):
  - `off` (unset / "" / "0" / "off" / "false" / "no" / "none" / "bf16"):
      Exact stock BF16 behavior (`quant_config=None`, `pad_size % 16`, CuTeDSL
      `hc_down_silu` and `hc_up_gate_mix_small_m` active).
  - `fp8`:
      Online FP8 E4M3 per-output-channel weights with BF16 activations (W8A16:
      `Fp8PtpcOnlineLinearMethod(activation_quant_key=None)` -> `MarlinFp8LinearKernel`
      on CUDA sm_120; equivalent target spec:
      `{"weight": "fp8_per_channel_static", "activation": null}`).
  - `nvfp4`:
      Online NVFP4 block-16 E2M1 weights (FP8 E4M3 local block scales + FP32
      per-tensor global scale) with BF16 activations (W4A16:
      `Nvfp4WeightOnlyOnlineLinearMethod()` -> `MarlinNvFp4LinearKernel` on CUDA
      sm_120; equivalent target spec: `"nvfp4_weight_only"`).
  - `fp8_w8a8` (optional A/B mode):
      Online FP8 E4M3 per-output-channel weights with dynamic per-token FP8
      activations (`Fp8PtpcOnlineLinearMethod()` -> `CutlassFp8LinearKernel`;
      equivalent target spec: `"fp8_per_channel"`).

If `--quantization-config` `targets` also explicitly matches an HC linear prefix
while `FI_HC_QUANT` is active, `fi_hc_quant_config()` delegates to vLLM's active
`OnlineQuantizationConfig` so the layer appears in `base_loader.py`'s unified
`Quantizing N layers of types: ...` log as well.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile

MARKER = "# fastinfer: FI_HC_QUANT v1 (32f238dfd)"
HYPER = "models/qwen4_exp/nvidia/hyperconnection.py"
MODULE = "models/qwen4_exp/nvidia/ops/fi_hc_quant.py"

MODULE_SOURCE = '''# SPDX-License-Identifier: Apache-2.0
# fastinfer: FI_HC_QUANT v1 (32f238dfd). Written by vm/patch_vllm_hc_quant.py; do not edit.
"""Env-gated online FP8 (per-channel E4M3 W8A16) and NVFP4 (block-16 E2M1 W4A16)
weight quantization for Qwen4 HyperConnection (GatedResidual) down/up projections."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FI_HC_QUANT_OFF_VALUES = frozenset(("", "0", "off", "false", "no", "none", "bf16"))
FI_HC_QUANT_ACTIVE_VALUES = frozenset(("fp8", "nvfp4", "fp8_w8a8"))
HC_TARGETS_REGEX = (
    r"re:.*(?:attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)"
    r"\\.input_mix_weight_(?:down_block_inject|down|up)$"
)

FP8_E4M3_MAX = 448.0
FP8_CHANNEL_SCALE_MIN = 1.0 / (FP8_E4M3_MAX * 512.0)
FP4_E2M1_MAX = 6.0
NVFP4_BLOCK_SIZE = 16
NVFP4_GLOBAL_SCALE_MIN = 1e-12

_E2M1_TABLE_F32 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def fi_hc_quant_mode(raw: str | None = None) -> str:
    """Parse `FI_HC_QUANT` into `'off'`, `'fp8'`, `'nvfp4'`, or `'fp8_w8a8'`."""
    value = os.environ.get("FI_HC_QUANT", "") if raw is None else raw
    mode = value.strip().lower()
    if mode in FI_HC_QUANT_OFF_VALUES:
        return "off"
    if mode in FI_HC_QUANT_ACTIVE_VALUES:
        return mode
    raise ValueError(
        f"FI_HC_QUANT={value!r}: expected off, fp8, or nvfp4 (or fp8_w8a8)"
    )


# Fail fast at import time if the environment contains a malformed FI_HC_QUANT.
# patch_vllm_nvfp4_dense.py's FI_RUN28_SPLIT_HC=1 returns from GatedResidual.__init__
# before this patch's code runs, so FI_HC_QUANT would be silently inert: refuse.
if fi_hc_quant_mode() != "off" and os.environ.get("FI_RUN28_SPLIT_HC") == "1":
    raise ValueError("FI_HC_QUANT and FI_RUN28_SPLIT_HC=1 are mutually exclusive")


def fi_hc_target_spec_dict(mode: str | None = None) -> dict[str, Any] | str | None:
    """Return the equivalent `--quantization-config` `targets` value for `mode`."""
    resolved = fi_hc_quant_mode(mode)
    if resolved == "off":
        return None
    if resolved == "fp8":
        return {"weight": "fp8_per_channel_static", "activation": None}
    if resolved == "fp8_w8a8":
        return "fp8_per_channel"
    if resolved == "nvfp4":
        return "nvfp4_weight_only"
    raise AssertionError(f"unhandled FI_HC_QUANT mode: {resolved!r}")


def fi_hc_pad_alignment(quant_config: Any) -> int:
    """Row alignment for `input_mix_weight_down_block_inject`.

    Stock BF16 pads `256 + 4 = 260` to a multiple of 16 (`pad_size=12`, `N=272`).
    Marlin W8A16/W4A16 requires `(N % 64 == 0, K % 128 == 0)` or `(N % 128 == 0,
    K % 64 == 0)` and otherwise pads `272 -> 320` in VRAM while launching an extra
    `output[..., :272].contiguous()` copy on every forward. Aligning directly to 64
    (`pad_size=60`, `N=320`) uses identical VRAM to Marlin's internal repack and
    eliminates 80 slice-copy kernel launches per decode step.
    """
    return 64 if quant_config is not None else 16


def fi_hc_is_unquantized_linear(linear: Any) -> bool:
    """True iff `linear` still executes an unquantized BF16/FP16 linear method."""
    qmethod = getattr(linear, "quant_method", None)
    if qmethod is None:
        return True
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except ImportError:
        return "Unquantized" in type(qmethod).__name__
    return isinstance(qmethod, UnquantizedLinearMethod)


_CACHED_ONLINE_CONFIGS: dict[str, Any] = {}
_LOGGED_MODES: set[str] = set()


def _build_online_quant_config(mode: str) -> Any:
    cached = _CACHED_ONLINE_CONFIGS.get(mode)
    if cached is not None:
        return cached

    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
        kNvfp4Static,
    )

    if mode == "fp8":
        linear_spec = QuantSpec(weight=kFp8StaticChannelSym, activation=None)
    elif mode == "fp8_w8a8":
        linear_spec = QuantSpec(weight=kFp8StaticChannelSym)
    elif mode == "nvfp4":
        linear_spec = QuantSpec(weight=kNvfp4Static)
    else:
        raise ValueError(f"Unsupported active FI_HC_QUANT mode: {mode!r}")

    cfg = OnlineQuantizationConfig(QuantizationConfigArgs(linear=linear_spec))
    cfg.packed_modules_mapping = {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }
    _CACHED_ONLINE_CONFIGS[mode] = cfg
    return cfg


def _active_vllm_online_target_config(
    prefix: str, linear_cls: type | None
) -> Any | None:
    """If `vllm_config` already has an explicit `targets` rule matching `prefix`,
    return that `QuantizationConfig` so `base_loader` tracks it in one place."""
    if not prefix or linear_cls is None:
        return None
    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )
    except ImportError:
        return None

    vllm_cfg = get_current_vllm_config_or_none()
    if vllm_cfg is None or vllm_cfg.quant_config is None:
        return None
    qcfg = vllm_cfg.quant_config
    online_cfg = (
        qcfg
        if isinstance(qcfg, OnlineQuantizationConfig)
        else getattr(qcfg, "online_quantization_config", None)
    )
    if not isinstance(online_cfg, OnlineQuantizationConfig):
        return None
    if online_cfg.args.targets is None:
        return None
    if online_cfg._resolve_targets_quant_method_metadata(prefix, linear_cls) is not None:
        return qcfg
    return None


def fi_hc_quant_config(
    prefix: str = "",
    linear_cls: type | None = None,
    *,
    quant_config_builder: Any | None = None,
) -> Any | None:
    """Return the `QuantizationConfig` for a Qwen4 HC linear, or `None` when off."""
    mode = fi_hc_quant_mode()
    if mode == "off":
        return None

    if quant_config_builder is not None:
        cfg = quant_config_builder(mode, prefix, linear_cls)
    else:
        cfg = _active_vllm_online_target_config(prefix, linear_cls)
        if cfg is None:
            cfg = _build_online_quant_config(mode)

    if mode not in _LOGGED_MODES:
        _LOGGED_MODES.add(mode)
        logger.info(
            "FI_HC_QUANT=%s active: online %s on Qwen4 HyperConnection down/up "
            "linears (BF16 activations=%s, pad_align=64)",
            mode,
            fi_hc_target_spec_dict(mode),
            mode in ("fp8", "nvfp4"),
        )
    return cfg


# ---------------------------------------------------------------------------
# Bit-exact CPU reference codecs matching vLLM's online FP8 / NVFP4 math
# (used by vm/test_hc_quant.py with NumPy and/or PyTorch on CPU)
# ---------------------------------------------------------------------------
def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """IEEE FP32 -> BF16 round-to-nearest-even -> FP32, matching `tensor.bfloat16()`."""
    arr = np.asarray(x, dtype=np.float32)
    bits = arr.view(np.uint32).copy()
    nan_mask = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    nan_mask &= (bits & np.uint32(0x007FFFFF)) != 0
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(nan_mask, (bits | np.uint32(0x00400000)) & np.uint32(0xFFFF0000), rounded)
    return rounded.astype(np.uint32).view(np.float32)


def _build_e4m3fn_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute all 128 non-negative S1E4M3FN byte values and RNE midpoints."""
    pos_vals = np.empty(127, dtype=np.float32)
    for code in range(127):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            pos_vals[code] = np.float32(mant) * np.float32(2.0**-9)
        else:
            pos_vals[code] = np.float32((1.0 + mant * 0.125) * (2.0 ** (exp - 7)))
    decode = np.empty(256, dtype=np.float32)
    decode[:127] = pos_vals
    decode[127] = np.float32(np.nan)
    decode[128:255] = -pos_vals
    decode[255] = np.float32(np.nan)
    mids = 0.5 * (pos_vals[:-1].astype(np.float64) + pos_vals[1:].astype(np.float64))
    return pos_vals, decode, mids


_E4M3_POS_VALS, _E4M3_DECODE_F32, _E4M3_MIDS_F64 = _build_e4m3fn_tables()


def float32_to_e4m3fn_bytes(x: np.ndarray) -> np.ndarray:
    """Convert FP32 array to IEEE/OCP `float8_e4m3fn` uint8 codes (saturating at 448,
    round-to-nearest-even, preserving sign and NaNs)."""
    arr = np.asarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    sign = ((bits >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    nan_mask = np.isnan(arr)
    abs_f64 = np.minimum(np.abs(arr).astype(np.float64), float(FP8_E4M3_MAX))
    abs_f64 = np.where(nan_mask, 0.0, abs_f64)

    # searchsorted(..., side="left") gives idx where mids[idx-1] < v <= mids[idx].
    idx_left = np.searchsorted(_E4M3_MIDS_F64, abs_f64, side="left")
    idx_right = np.searchsorted(_E4M3_MIDS_F64, abs_f64, side="right")
    # When v == mids[k], idx_left == k (rounds down to k) and idx_right == k + 1
    # (rounds up to k + 1). RNE picks the code with even LSB.
    on_tie = idx_left != idx_right
    even_choice = np.where((idx_left & 1) == 0, idx_left, idx_right)
    mag_code = np.where(on_tie, even_choice, idx_left).astype(np.uint8)
    out = sign | mag_code
    return np.where(nan_mask, sign | np.uint8(0x7F), out).astype(np.uint8)


def e4m3fn_bytes_to_float32(codes: np.ndarray) -> np.ndarray:
    """Decode `float8_e4m3fn` uint8 codes to FP32."""
    return _E4M3_DECODE_F32[np.asarray(codes, dtype=np.uint8)]


def quantize_fp8_per_channel_ref(
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference for vLLM `online/fp8.py` `_fp8_channel_scale` + `_fp8_quant_per_channel`.

    Args:
        weight: 2D array `[N, K]` (first rounded to BF16 if given in higher precision).
    Returns:
        `(qweight_u8 [N, K], weight_scale_f32 [N, 1])`.
    """
    w = bf16_round_f32(weight)
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight, got shape={w.shape}")
    amax = np.max(np.abs(w), axis=-1, keepdims=True).astype(np.float32)
    scale = np.maximum(
        amax / np.float32(FP8_E4M3_MAX),
        np.float32(FP8_CHANNEL_SCALE_MIN),
    ).astype(np.float32)
    scaled = np.clip(w / scale, np.float32(-FP8_E4M3_MAX), np.float32(FP8_E4M3_MAX))
    qweight = float32_to_e4m3fn_bytes(scaled)
    return qweight, scale


def dequantize_fp8_per_channel_ref(
    qweight_u8: np.ndarray,
    scale_f32: np.ndarray,
    *,
    to_bf16: bool = True,
) -> np.ndarray:
    """Dequantize per-channel FP8 E4M3 weights (`W8A16` Marlin dequantizes to BF16)."""
    deq = e4m3fn_bytes_to_float32(qweight_u8) * np.asarray(scale_f32, dtype=np.float32)
    return bf16_round_f32(deq) if to_bf16 else deq


def cast_to_e2m1_codes(x: np.ndarray) -> np.ndarray:
    """Round FP32 values in `[-6, 6]` to 4-bit `S1E2M1` nibble codes (`0..15`),
    matching `vllm/.../nvfp4_emulation_utils.py:cast_to_fp4` bit-for-bit."""
    arr = np.asarray(x, dtype=np.float32)
    sign_bit = ((arr.view(np.uint32) >> np.uint32(28)) & np.uint32(0x8)).astype(np.uint8)
    # Zero magnitude never carries a negative-zero code in vLLM's `_pack_nvfp4` (`values < 0`).
    ax = np.abs(arr)
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag = np.where((ax > 0.25) & (ax < 0.75), np.uint8(1), mag)
    mag = np.where((ax >= 0.75) & (ax <= 1.25), np.uint8(2), mag)
    mag = np.where((ax > 1.25) & (ax < 1.75), np.uint8(3), mag)
    mag = np.where((ax >= 1.75) & (ax <= 2.5), np.uint8(4), mag)
    mag = np.where((ax > 2.5) & (ax < 3.5), np.uint8(5), mag)
    mag = np.where((ax >= 3.5) & (ax <= 5.0), np.uint8(6), mag)
    mag = np.where(ax > 5.0, np.uint8(7), mag)
    sign_bit = np.where((mag == 0) | (arr >= 0.0), np.uint8(0), np.uint8(0x8))
    return (sign_bit | mag).astype(np.uint8)


def decode_e2m1_codes(codes: np.ndarray) -> np.ndarray:
    """Decode 4-bit `S1E2M1` nibble codes (`0..15`) to FP32."""
    c = np.asarray(codes, dtype=np.uint8)
    vals = _E2M1_TABLE_F32[c & np.uint8(0x7)]
    return np.where((c & np.uint8(0x8)) != 0, -vals, vals).astype(np.float32)


def quantize_nvfp4_block16_ref(
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Reference for vLLM `online/nvfp4.py:_quantize_nvfp4` + `ref_nvfp4_quant`.

    Args:
        weight: 2D array `[N, K]` with `K % 16 == 0`.
    Returns:
        `(packed_u8 [N, K // 2], block_scales_e4m3_u8 [N, K // 16], global_scale_f32)`.
    """
    w = bf16_round_f32(weight)
    if w.ndim != 2 or w.shape[1] % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"NVFP4 requires 2D weight with K % 16 == 0, got shape={w.shape}"
        )
    n_rows, k_cols = w.shape
    amax = float(np.max(np.abs(w))) if w.size else 0.0
    global_scale = np.float32(
        max(amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), NVFP4_GLOBAL_SCALE_MIN)
    )
    inv_global_scale = np.float32(1.0) / global_scale

    blocks = w.reshape(n_rows, k_cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    vec_max = np.max(np.abs(blocks), axis=-1, keepdims=True).astype(np.float32)
    raw_scale = inv_global_scale * (vec_max * np.float32(1.0 / FP4_E2M1_MAX))
    raw_scale = np.clip(raw_scale, np.float32(-FP8_E4M3_MAX), np.float32(FP8_E4M3_MAX))
    scale_u8 = float32_to_e4m3fn_bytes(raw_scale)
    scale_f32 = e4m3fn_bytes_to_float32(scale_u8)

    denom = scale_f32 * (np.float32(1.0) / (inv_global_scale + np.float32(inv_global_scale == 0) * np.float32(1e8)))
    output_scale = np.float32(1.0) / (denom + (denom == 0).astype(np.float32) * np.float32(1e8))
    scaled = np.clip(blocks * output_scale, np.float32(-FP4_E2M1_MAX), np.float32(FP4_E2M1_MAX)).reshape(n_rows, k_cols)
    codes = cast_to_e2m1_codes(scaled)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return packed, scale_u8.squeeze(-1), global_scale


def dequantize_nvfp4_block16_ref(
    packed_u8: np.ndarray,
    scale_u8: np.ndarray,
    global_scale_f32: float | np.floating,
    *,
    marlin_s0e5m3: bool = False,
    to_bf16: bool = True,
) -> np.ndarray:
    """Dequantize NVFP4 block-16 weights.

    When `marlin_s0e5m3=True`, also simulates Marlin's `nvfp4_marlin_process_scales`
    `S1E4M3 -> S0E5M3` hardware fast-dequant scale encoding (power-of-two rescaling
    and flushing sub-threshold `scale * scale_factor * 128 < 2` blocks to zero).
    """
    packed = np.asarray(packed_u8, dtype=np.uint8)
    n_rows, half_k = packed.shape
    k_cols = half_k * 2
    codes = np.empty((n_rows, k_cols), dtype=np.uint8)
    codes[:, 0::2] = packed & np.uint8(0x0F)
    codes[:, 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    vals = decode_e2m1_codes(codes).reshape(
        n_rows, k_cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE
    )

    scales = e4m3fn_bytes_to_float32(scale_u8).astype(np.float32)
    gscale = np.float32(global_scale_f32)
    if marlin_s0e5m3:
        ws_f32 = scales * np.float32(128.0)
        nz = ws_f32 > 0
        scale_factor = np.float32(1.0)
        if np.any(nz):
            max_val = float(np.max(ws_f32[nz]))
            if max_val < 448.0 * 128.0:
                scale_factor = np.float32(
                    2.0 ** np.floor(np.log2((448.0 * 128.0) / max_val))
                )
        s_fp16 = (scales * scale_factor).astype(np.float16)
        s_shifted = (s_fp16 * np.float16(128.0)).astype(np.float16)
        s_shifted = np.where(s_shifted < np.float16(2.0), np.float16(0.0), s_shifted)
        scales = s_shifted.astype(np.float32) / np.float32(128.0)
        gscale = gscale / scale_factor

    deq = (vals * scales[:, :, None] * gscale).reshape(n_rows, k_cols)
    return bf16_round_f32(deq) if to_bf16 else deq


__all__ = [
    "FI_HC_QUANT_ACTIVE_VALUES",
    "FI_HC_QUANT_OFF_VALUES",
    "FP4_E2M1_MAX",
    "FP8_CHANNEL_SCALE_MIN",
    "FP8_E4M3_MAX",
    "HC_TARGETS_REGEX",
    "NVFP4_BLOCK_SIZE",
    "bf16_round_f32",
    "cast_to_e2m1_codes",
    "decode_e2m1_codes",
    "dequantize_fp8_per_channel_ref",
    "dequantize_nvfp4_block16_ref",
    "e4m3fn_bytes_to_float32",
    "fi_hc_is_unquantized_linear",
    "fi_hc_pad_alignment",
    "fi_hc_quant_config",
    "fi_hc_quant_mode",
    "fi_hc_target_spec_dict",
    "float32_to_e4m3fn_bytes",
    "quantize_fp8_per_channel_ref",
    "quantize_nvfp4_block16_ref",
]
'''

EDITS = (
    (
        "import FI_HC_QUANT helpers",
        "from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu\n",
        "from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu\n"
        "from .ops.fi_hc_quant import (  # fastinfer FI_HC_QUANT\n"
        "    fi_hc_is_unquantized_linear,\n"
        "    fi_hc_pad_alignment,\n"
        "    fi_hc_quant_config,\n"
        ")\n",
    ),
    (
        "configure online quant_config, 64-row Marlin pad_size, and BF16 fused guards in GatedResidual.__init__",
        "        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0\n"
        "        if use_combine:\n"
        "            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(\n"
        "                self.hyper_hidden_size,\n"
        "                [self.hc_lowrank, self.hc_count],\n"
        "                padding_size=self.pad_size,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        "                quant_config=None,\n"
        '                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),\n'
        "                return_bias=False,\n"
        "                disable_tp=True,\n"
        "            )\n"
        "            weight = self.input_mix_weight_down_block_inject.weight\n"
        "            self._use_hc_down_silu = (\n"
        "                weight.shape[1] % 8 == 0\n"
        "                and weight.dtype == torch.bfloat16\n"
        "                and current_platform.has_device_capability(90)\n"
        "            )\n"
        "            self._use_hc_down_silu_sm100 = (\n"
        "                not envs.VLLM_BATCH_INVARIANT\n"
        "                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)\n"
        "            )\n"
        "            self._use_hc_down_silu_triton = (\n"
        "                not envs.VLLM_BATCH_INVARIANT\n"
        "                and current_platform.is_device_capability_family(80)\n"
        "                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8\n"
        "            )\n"
        "            # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is\n"
        "            # never slower than Linear + hc_silu up to these M, and cuBLAS wins\n"
        "            # at most M above them on the datacenter GPUs.\n"
        "            self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64\n"
        "        else:\n"
        "            self._use_hc_down_silu_sm100 = False\n"
        "            self.input_mix_weight_down = ReplicatedLinear(\n"
        "                self.hyper_hidden_size,\n"
        "                self.hc_lowrank,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        "                quant_config=None,\n"
        '                prefix=maybe_prefix(prefix, "input_mix_weight_down"),\n'
        "                return_bias=False,\n"
        "            )\n"
        "        self.input_mix_weight_up = ReplicatedLinear(\n"
        "            self.hc_lowrank,\n"
        "            self.hyper_hidden_size,\n"
        "            bias=False,\n"
        "            params_dtype=config.params_dtype,\n"
        "            quant_config=None,\n"
        '            prefix=maybe_prefix(prefix, "input_mix_weight_up"),\n'
        "            return_bias=False,\n"
        "        )\n"
        "        w_up = self.input_mix_weight_up.weight\n"
        "        batch_invariant = envs.VLLM_BATCH_INVARIANT\n"
        "        self._use_hc_up_gate_mix_small_m = not batch_invariant and (\n"
        "            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)\n"
        "        )\n"
        "        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (\n"
        "            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)\n"
        "        )\n"
        "        self._use_hc_up_gate_mix_triton = not batch_invariant and (\n"
        "            hc_up_gate_mix_triton_supported(w_up, self.hc_count)\n"
        "        )\n",
        "        down_name = (\n"
        '            "input_mix_weight_down_block_inject"\n'
        "            if use_combine\n"
        '            else "input_mix_weight_down"\n'
        "        )\n"
        "        down_prefix = maybe_prefix(prefix, down_name)\n"
        "        down_cls = MergedColumnParallelLinear if use_combine else ReplicatedLinear\n"
        "        down_quant_config = fi_hc_quant_config(down_prefix, down_cls)\n"
        '        up_prefix = maybe_prefix(prefix, "input_mix_weight_up")\n'
        "        up_quant_config = fi_hc_quant_config(up_prefix, ReplicatedLinear)\n"
        "        pad_align = fi_hc_pad_alignment(down_quant_config)\n"
        "        self.pad_size = (\n"
        "            (-(self.hc_lowrank + self.hc_count)) % pad_align if use_combine else 0\n"
        "        )\n"
        "        if use_combine:\n"
        "            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(\n"
        "                self.hyper_hidden_size,\n"
        "                [self.hc_lowrank, self.hc_count],\n"
        "                padding_size=self.pad_size,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        "                quant_config=down_quant_config,\n"
        "                prefix=down_prefix,\n"
        "                return_bias=False,\n"
        "                disable_tp=True,\n"
        "            )\n"
        "            down_unquantized = fi_hc_is_unquantized_linear(\n"
        "                self.input_mix_weight_down_block_inject\n"
        "            )\n"
        "            weight = self.input_mix_weight_down_block_inject.weight\n"
        "            self._use_hc_down_silu = (\n"
        "                down_unquantized\n"
        "                and weight.shape[1] % 8 == 0\n"
        "                and weight.dtype == torch.bfloat16\n"
        "                and current_platform.has_device_capability(90)\n"
        "            )\n"
        "            self._use_hc_down_silu_sm100 = (\n"
        "                down_unquantized\n"
        "                and not envs.VLLM_BATCH_INVARIANT\n"
        "                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)\n"
        "            )\n"
        "            self._use_hc_down_silu_triton = (\n"
        "                down_unquantized\n"
        "                and not envs.VLLM_BATCH_INVARIANT\n"
        "                and current_platform.is_device_capability_family(80)\n"
        "                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8\n"
        "            )\n"
        "            # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is\n"
        "            # never slower than Linear + hc_silu up to these M, and cuBLAS wins\n"
        "            # at most M above them on the datacenter GPUs.\n"
        "            self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64\n"
        "        else:\n"
        "            self._use_hc_down_silu_sm100 = False\n"
        "            self.input_mix_weight_down = ReplicatedLinear(\n"
        "                self.hyper_hidden_size,\n"
        "                self.hc_lowrank,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        "                quant_config=down_quant_config,\n"
        "                prefix=down_prefix,\n"
        "                return_bias=False,\n"
        "            )\n"
        "        self.input_mix_weight_up = ReplicatedLinear(\n"
        "            self.hc_lowrank,\n"
        "            self.hyper_hidden_size,\n"
        "            bias=False,\n"
        "            params_dtype=config.params_dtype,\n"
        "            quant_config=up_quant_config,\n"
        "            prefix=up_prefix,\n"
        "            return_bias=False,\n"
        "        )\n"
        "        up_unquantized = fi_hc_is_unquantized_linear(self.input_mix_weight_up)\n"
        "        w_up = self.input_mix_weight_up.weight\n"
        "        batch_invariant = envs.VLLM_BATCH_INVARIANT\n"
        "        self._use_hc_up_gate_mix_small_m = (\n"
        "            up_unquantized\n"
        "            and not batch_invariant\n"
        "            and hc_up_gate_mix_small_m_supported(w_up, self.hc_count)\n"
        "        )\n"
        "        self._use_hc_up_gate_mix_tcgen05 = (\n"
        "            up_unquantized\n"
        "            and not batch_invariant\n"
        "            and hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)\n"
        "        )\n"
        "        self._use_hc_up_gate_mix_triton = (\n"
        "            up_unquantized\n"
        "            and not batch_invariant\n"
        "            and hc_up_gate_mix_triton_supported(w_up, self.hc_count)\n"
        "        )\n",
    ),
    (
        "route quantized _down_and_inject through Linear quant_method",
        "        if not self.use_combine:\n"
        "            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None\n"
        "\n"
        "        num_tokens = xn.shape[0]\n",
        "        if not self.use_combine:\n"
        "            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None\n"
        "\n"
        "        if not fi_hc_is_unquantized_linear(self.input_mix_weight_down_block_inject):\n"
        "            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n"
        "            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]\n"
        "            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)\n"
        "            return hc_silu(lowrank, self.hc_count), injection\n"
        "\n"
        "        num_tokens = xn.shape[0]\n",
    ),
    (
        "route quantized _up_gate_mix through Linear quant_method",
        # Anchor deliberately excludes the docstring line: patch_vllm_nvfp4_dense.py
        # (FI_RUN28_SPLIT_HC) inserts right after that docstring, which broke the
        # already-patched (pass 2) anchor match.
        "        num_tokens = xn.shape[0]\n"
        "        w_up = self.input_mix_weight_up.weight\n",
        "        if not fi_hc_is_unquantized_linear(self.input_mix_weight_up):\n"
        "            gate = self.input_mix_weight_up(lowrank)  # [M, D]\n"
        "            return hc_gate_mix(xn, gate, self.hc_count)\n"
        "        num_tokens = xn.shape[0]\n"
        "        w_up = self.input_mix_weight_up.weight\n",
    ),
)


def patched_hyper(path: Path | str, source: str) -> str:
    """Return the patched `hyperconnection.py` source; raise on any missing anchor."""
    lines = source.splitlines()
    marked = MARKER in lines
    if marked and lines.count(MARKER) != 1:
        raise ValueError(f"{path}: expected exactly one {MARKER!r} line")
    if not marked and ("fi_hc_quant" in source or "FI_HC_QUANT" in source):
        raise ValueError(
            f"{path}: FI_HC_QUANT fragments without {MARKER!r}; restore the pinned file"
        )
    for label, before, after in EDITS:
        anchor = after if marked else before
        found = source.count(anchor)
        if found != 1:
            state = "patched" if marked else "original"
            raise ValueError(
                f"{path}: {state} anchor for '{label}' matched {found} times (expected 1)"
            )
    if marked:
        fragments = {
            "from .ops.fi_hc_quant import": 1,
            "fi_hc_quant_config(": 2,
            "fi_hc_pad_alignment(": 1,
            "fi_hc_is_unquantized_linear(": 4,
        }
        for fragment, expected in fragments.items():
            if source.count(fragment) != expected:
                raise ValueError(
                    f"{path}: {fragment!r} appears {source.count(fragment)} times "
                    f"(expected {expected}); restore the pinned file"
                )
        return source
    for _, before, after in EDITS:
        source = source.replace(before, after, 1)
    return source.rstrip("\n") + "\n\n" + MARKER + "\n"


def write_atomic(path: Path, data: bytes, mode: int) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.fi-hcq-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(mode))
            stream.write(data)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(root: Path) -> None:
    hyper = root / HYPER
    module = root / MODULE
    if not module.parent.is_dir():
        raise ValueError(f"{module.parent}: missing Qwen4 NVIDIA ops package")
    if not hyper.is_file():
        raise ValueError(f"{hyper}: missing Qwen4 NVIDIA hyperconnection.py")
    original = hyper.read_text(encoding="utf-8")
    updated = patched_hyper(hyper, original)
    # Validate syntax of both files before writing either.
    compile(updated, str(hyper), "exec")
    compile(MODULE_SOURCE, str(module), "exec")
    module_current = (
        module.is_file() and module.read_text(encoding="utf-8") == MODULE_SOURCE
    )
    if updated == original and module_current:
        print(f"Already patched {hyper} and {module}")
        return
    mode = hyper.stat().st_mode
    # Write helper module first so a marked hyperconnection.py never imports a missing file.
    if not module_current:
        write_atomic(module, MODULE_SOURCE.encode("utf-8"), mode)
        print(f"Wrote {module}")
    if updated != original:
        write_atomic(hyper, updated.encode("utf-8"), mode)
        for label, _, _ in EDITS:
            print(f"Patched {hyper}: {label}")
    else:
        print(f"Already patched {hyper}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        help="vLLM package directory (defaults to installed vllm package)",
    )
    root = parser.parse_args().root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None or not spec.submodule_search_locations:
            raise ValueError(
                "vLLM package not found; pass --root or run with the venv Python"
            )
        root = Path(spec.origin).resolve().parent
    else:
        root = root.resolve()
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"FI_HC_QUANT patch failed: {exc}", file=sys.stderr)
        sys.exit(1)
