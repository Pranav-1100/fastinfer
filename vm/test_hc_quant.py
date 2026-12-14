#!/usr/bin/env python3
"""CPU verification test suite for vm/patch_vllm_hc_quant.py (FI_HC_QUANT=off|fp8|nvfp4).

Runs entirely on CPU with stdlib + NumPy (and additionally exercises PyTorch if
`torch` is installed), verifying:
  1. `FI_HC_QUANT` parsing (`off|fp8|nvfp4|fp8_w8a8`), fail-fast on invalid values,
     `pad_size` alignment (`16` off -> `N=272`, `64` quantized -> `N=320`), and
     `--quantization-config` regex matching across all 162 Qwen4-35B-A3B HC linears
     (verified against `qwen4_tensors.json` when present).
  2. Exhaustive bit-level `float8_e4m3fn` (256 codes + RNE ties + saturation) and
     `float4_e2m1` (16 codes + RNE ties + nibble packing) codec checks.
  3. Quantize/dequantize error bounds on Qwen4-35B-A3B HC shapes (`[320, 8192]`,
     `[256, 8192]`, `[8192, 256]`) for FP8 per-channel E4M3 and NVFP4 block-16
     (both raw E4M3 block scales and Marlin `S0E5M3` processed scales), plus
     single-HC and 16-step chained `GatedResidual` forward-pass error bounds with
     BF16 activations at `M = 1, 4, 8`.
  4. Execution of the actual patched `hyperconnection.py` (`GatedResidual`) against
     mock vLLM modules, proving `FI_HC_QUANT=off` preserves CuTeDSL BF16 fused
     dispatch while `FI_HC_QUANT=fp8|nvfp4` disables BF16 CuTeDSL fused kernels
     (even when `OnlineLinearBase` initially creates meta BF16 weights!) and routes
     through `Linear.quant_method` with BF16 activations and unchanged op order.
  5. Clean sorted-order patch application across ALL `vm/patch_vllm_*.py` patches on
     `ref_repos/vllm` (`32f238dfd`), `py_compile` of every modified/new file,
     2-pass idempotency, and rejection of missing/partial/duplicated anchors.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any

import numpy as np

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parent
VLLM_REPO = REPO_ROOT / "ref_repos" / "vllm"
TENSORS_JSON = REPO_ROOT / "qwen4_tensors.json"
PATCH_NAME = "patch_vllm_hc_quant.py"

if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_hc_quant as PATCH  # noqa: E402

# Qwen4-35B-A3B HyperConnection dimensions
HC = 4
HIDDEN = 2048
WIDTH = HC * HIDDEN  # 8192
RANK = 256
EPS = 1e-6


def _load_fi_hc_quant_module(env_override: str | None = None) -> types.ModuleType:
    """Compile and execute `PATCH.MODULE_SOURCE` as an isolated module."""
    old = os.environ.get("FI_HC_QUANT")
    try:
        if env_override is None:
            os.environ.pop("FI_HC_QUANT", None)
        else:
            os.environ["FI_HC_QUANT"] = env_override
        mod = types.ModuleType("fi_hc_quant_cpu")
        exec(compile(PATCH.MODULE_SOURCE, "fi_hc_quant.py", "exec"), mod.__dict__)
        return mod
    finally:
        if old is None:
            os.environ.pop("FI_HC_QUANT", None)
        else:
            os.environ["FI_HC_QUANT"] = old


MOD = _load_fi_hc_quant_module()


def _nrms(actual: np.ndarray, ref: np.ndarray) -> float:
    diff = actual.astype(np.float64) - ref.astype(np.float64)
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    if denom == 0.0:
        return float(np.linalg.norm(diff))
    return float(np.linalg.norm(diff) / denom)


def _cos64(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom == 0.0 else float(np.dot(af, bf) / denom)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-xf))).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Env parsing, pad alignment, and Qwen4 target regex verification
# ---------------------------------------------------------------------------
def test_env_and_targets() -> None:
    for raw in ("", "0", "off", "OFF", " false ", "no", "none", "bf16"):
        assert MOD.fi_hc_quant_mode(raw) == "off", raw
        assert MOD.fi_hc_target_spec_dict(raw) is None
    assert MOD.fi_hc_quant_mode("fp8") == "fp8"
    assert MOD.fi_hc_quant_mode(" FP8 ") == "fp8"
    assert MOD.fi_hc_quant_mode("nvfp4") == "nvfp4"
    assert MOD.fi_hc_quant_mode(" NVFP4 ") == "nvfp4"
    assert MOD.fi_hc_quant_mode("fp8_w8a8") == "fp8_w8a8"

    assert MOD.fi_hc_target_spec_dict("fp8") == {
        "weight": "fp8_per_channel_static",
        "activation": None,
    }
    assert MOD.fi_hc_target_spec_dict("nvfp4") == "nvfp4_weight_only"
    assert MOD.fi_hc_target_spec_dict("fp8_w8a8") == "fp8_per_channel"
    assert MOD.fi_hc_pad_alignment(None) == 16
    assert MOD.fi_hc_pad_alignment(object()) == 64

    for bad in ("1", "on", "true", "fp4", "int4", "int8", "mxfp4"):
        try:
            MOD.fi_hc_quant_mode(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for FI_HC_QUANT={bad!r}")

    # Import-time fail-fast check
    try:
        _load_fi_hc_quant_module("invalid_mode")
    except ValueError:
        pass
    else:
        raise AssertionError("expected import-time ValueError on invalid FI_HC_QUANT")

    # Verify HC_TARGETS_REGEX matches exact 162 Qwen4-35B-A3B vLLM runtime linears
    # and 0 non-HC or norm modules.
    pattern = re.compile(MOD.HC_TARGETS_REGEX[3:])
    hc_runtime_names = []
    for layer_idx in range(40):
        for role in ("attn_hyper_connection", "mlp_hyper_connection"):
            base = f"language_model.model.layers.{layer_idx}.{role}"
            hc_runtime_names.append(f"{base}.input_mix_weight_down_block_inject")
            hc_runtime_names.append(f"{base}.input_mix_weight_up")
    hc_runtime_names.append(
        "language_model.model.hyper_connection_mixer.input_mix_weight_down"
    )
    hc_runtime_names.append(
        "language_model.model.hyper_connection_mixer.input_mix_weight_up"
    )
    assert len(hc_runtime_names) == 162
    for name in hc_runtime_names:
        assert pattern.fullmatch(name), f"regex missed HC linear {name}"

    non_targets = (
        "language_model.model.layers.0.attn_hyper_connection.hc_norm",
        "language_model.model.layers.0.mlp_hyper_connection.hc_norm",
        "language_model.model.hyper_connection_mixer.hc_norm",
        "language_model.model.embed_tokens",
        "language_model.lm_head",
        "language_model.model.layers.0.linear_attn.in_proj_qkvz",
        "language_model.model.layers.0.linear_attn.in_proj_ba",
        "language_model.model.layers.3.self_attn.qkv_proj",
        "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert.gate_up_proj",
        "language_model.model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.self_attn.qkv_proj",
        "model.fc",
    )
    for name in non_targets:
        assert not pattern.fullmatch(name), f"regex falsely matched {name}"

    # Cross-check checkpoint shapes against qwen4_tensors.json if present.
    ckpt_note = ""
    if TENSORS_JSON.is_file():
        meta = json.loads(TENSORS_JSON.read_text(encoding="utf-8"))
        down_ckpt = [
            k
            for k in meta
            if k.startswith("model.language_model.")
            and k.endswith("input_mix_weight_down.weight")
        ]
        inj_ckpt = [
            k
            for k in meta
            if k.startswith("model.language_model.")
            and k.endswith("block_inject_weight.weight")
        ]
        up_ckpt = [
            k
            for k in meta
            if k.startswith("model.language_model.")
            and k.endswith("input_mix_weight_up.weight")
        ]
        # 40 layers * 2 + 1 final mixer = 81 down, 81 up; 40 * 2 = 80 inject (or 81 if final skipped)
        assert len(down_ckpt) == 81 and len(up_ckpt) == 81, (
            len(down_ckpt),
            len(up_ckpt),
        )
        assert len(inj_ckpt) in (80, 81), len(inj_ckpt)
        for k in down_ckpt:
            assert meta[k][0] == "BF16" and meta[k][2] == [RANK, WIDTH], (k, meta[k])
        for k in up_ckpt:
            assert meta[k][0] == "BF16" and meta[k][2] == [WIDTH, RANK], (k, meta[k])
        for k in inj_ckpt:
            assert meta[k][0] == "BF16" and meta[k][2] == [HC, WIDTH], (k, meta[k])
        ckpt_note = " (verified against qwen4_tensors.json: 81 down [256,8192] + 80 inject [4,8192] + 81 up [8192,256] BF16)"

    # the real online config builder is stubbed in the dispatch
    # test, so pin the W8A16 / W4A16 specs textually (an `fp8` spec without the
    # explicit `activation=None` silently becomes W8A8 Cutlass with FP8 activations).
    src = PATCH.MODULE_SOURCE
    assert src.count("QuantSpec(weight=kFp8StaticChannelSym, activation=None)") == 1
    assert src.count("linear_spec = QuantSpec(weight=kNvfp4Static)") == 1

    print(
        f"[cpu] FI_HC_QUANT env/config/regex OK: 162 target HC linears matched, "
        f"0 non-HC matched{ckpt_note}"
    )


# ---------------------------------------------------------------------------
# 2. Exhaustive bit-level codec checks (FP8 E4M3FN and NVFP4 E2M1)
# ---------------------------------------------------------------------------
def test_codecs_bit_exact() -> None:
    # Every non-NaN E4M3FN byte must round-trip bit-identically through FP32.
    all_codes = np.arange(256, dtype=np.uint8)
    decoded = MOD.e4m3fn_bytes_to_float32(all_codes)
    assert decoded[0] == 0.0 and np.signbit(decoded[0]) == np.False_
    assert decoded[0x80] == 0.0 and np.signbit(decoded[0x80]) == np.True_
    assert decoded[0x7E] == 448.0 and decoded[0xFE] == -448.0
    assert np.isnan(decoded[0x7F]) and np.isnan(decoded[0xFF])
    # Smallest subnormal: 2^-9 = 0.001953125
    assert decoded[0x01] == np.float32(2.0**-9)
    # Largest subnormal: 7 * 2^-9 = 0.013671875; smallest normal: 2^-6 = 0.015625
    assert decoded[0x07] == np.float32(7.0 * 2.0**-9)
    assert decoded[0x08] == np.float32(2.0**-6)

    non_nan_mask = (all_codes & np.uint8(0x7F)) != np.uint8(0x7F)
    reencoded = MOD.float32_to_e4m3fn_bytes(decoded[non_nan_mask])
    assert np.array_equal(reencoded, all_codes[non_nan_mask])

    # Saturation & RNE ties on E4M3FN:
    # Top two normal values are code 0x7D = 416.0 and code 0x7E = 448.0; midpoint = 432.0 -> even 0x7E (448.0).
    # Codes 0x7C = 384.0 and 0x7D = 416.0; midpoint = 400.0 -> even 0x7C (384.0).
    special = np.array([400.0, 432.0, 500.0, -500.0, np.nan], dtype=np.float32)
    sc = MOD.float32_to_e4m3fn_bytes(special)
    assert sc[0] == 0x7C and sc[1] == 0x7E and sc[2] == 0x7E and sc[3] == 0xFE
    assert (sc[4] & 0x7F) == 0x7F

    # Exhaustive E2M1 codes & RNE midpoints matching vLLM cast_to_fp4
    e2m1_codes = np.arange(16, dtype=np.uint8)
    e2m1_vals = MOD.decode_e2m1_codes(e2m1_codes)
    expected_pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    assert np.array_equal(e2m1_vals[:8], expected_pos)
    assert np.array_equal(e2m1_vals[9:], -expected_pos[1:])
    ties = np.array(
        [0.0, 0.25, 0.5, 0.75, 1.25, 1.75, 2.5, 3.0, 3.5, 5.0, 5.01, -2.5, -5.0],
        dtype=np.float32,
    )
    tie_vals = MOD.decode_e2m1_codes(MOD.cast_to_e2m1_codes(ties))
    expected_ties = np.array(
        [0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 6.0, -2.0, -4.0],
        dtype=np.float32,
    )
    assert np.array_equal(tie_vals, expected_ties), (tie_vals, expected_ties)
    print("[cpu] FP8 E4M3FN (256 codes + RNE ties) and NVFP4 E2M1 (16 codes + RNE ties) bit-exact")


# ---------------------------------------------------------------------------
# 3. Quantize/dequantize error bounds & end-to-end HC forward accuracy
# ---------------------------------------------------------------------------
def _make_realistic_hc_weights(seed: int = 2026) -> dict[str, np.ndarray]:
    """Build realistic heavy-tailed Qwen4 HC weights (`1/sqrt(fan_in)` scale with
    16x heterogeneous row norms, outlier columns, and 64-aligned zero padding)."""
    rng = np.random.default_rng(seed)
    inv_sqrt_w = np.float32(1.0 / np.sqrt(float(WIDTH)))
    inv_sqrt_r = np.float32(1.0 / np.sqrt(float(RANK)))
    # Per-channel heavy-tailed distribution + structured 3.5x outlier columns
    col_profile = (1.0 + 2.5 * (rng.random(WIDTH) < 0.02)).astype(np.float32)
    row_scales_down = (
        inv_sqrt_w * np.exp(rng.uniform(-1.4, 1.4, size=(RANK, 1))).astype(np.float32)
    )
    w_down = (
        rng.standard_normal((RANK, WIDTH)).astype(np.float32)
        * row_scales_down
        * col_profile[None, :]
    )
    # block_inject rows with up to ~6x larger row scale than median down rows
    row_scales_inj = (
        inv_sqrt_w * np.exp(rng.uniform(-0.7, 1.8, size=(HC, 1))).astype(np.float32)
    )
    w_inj = (
        rng.standard_normal((HC, WIDTH)).astype(np.float32)
        * row_scales_inj
        * col_profile[None, :]
    )
    w_down_padded = np.zeros((320, WIDTH), dtype=np.float32)
    w_down_padded[:RANK] = w_down
    w_down_padded[RANK : RANK + HC] = w_inj
    w_down_padded = MOD.bf16_round_f32(w_down_padded)

    w_down_final = MOD.bf16_round_f32(
        rng.standard_normal((RANK, WIDTH)).astype(np.float32)
        * (inv_sqrt_w * np.exp(rng.uniform(-1.2, 1.2, size=(RANK, 1))).astype(np.float32))
    )
    rank_profile = (1.0 + 2.0 * (rng.random(RANK) < 0.04)).astype(np.float32)
    w_up = MOD.bf16_round_f32(
        rng.standard_normal((WIDTH, RANK)).astype(np.float32)
        * (inv_sqrt_r * np.exp(rng.uniform(-1.2, 1.2, size=(WIDTH, 1))).astype(np.float32))
        * rank_profile[None, :]
    )
    w_norm = MOD.bf16_round_f32(rng.normal(0.0, 0.15, size=(WIDTH,)).astype(np.float32))
    return {
        "w_down_inject": w_down_padded,
        "w_down_final": w_down_final,
        "w_up": w_up,
        "w_norm": w_norm,
    }


def _hc_combine_norm_ref(
    hidden_states: np.ndarray,
    routed: np.ndarray | None,
    shared: np.ndarray | None,
    shared_gate: np.ndarray | None,
    prev_injection: np.ndarray | None,
    w_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference matching `ops/hc.py:_hc_combine_norm_kernel` / `grouped_gemma_rmsnorm`."""
    res_f32 = MOD.bf16_round_f32(hidden_states)
    if routed is not None:
        blk = MOD.bf16_round_f32(routed).astype(np.float32)
        if shared is not None:
            assert shared_gate is not None
            sg = _sigmoid_f32(MOD.bf16_round_f32(shared_gate))
            blk = blk + sg * MOD.bf16_round_f32(shared)
        blk_streams = np.repeat(blk[:, None, :], HC, axis=1)
        if prev_injection is not None:
            inj_scale = np.float32(2.0) * _sigmoid_f32(
                MOD.bf16_round_f32(prev_injection) / np.float32(HC)
            )
            blk_streams = blk_streams * inj_scale[:, :, None]
        out = MOD.bf16_round_f32(res_f32.reshape(-1, HC, HIDDEN) + blk_streams).reshape(
            -1, WIDTH
        )
    else:
        out = res_f32

    grouped = out.reshape(-1, HC, HIDDEN).astype(np.float32)
    rrms = np.float32(1.0) / np.sqrt(
        np.mean(grouped * grouped, axis=-1, keepdims=True) + np.float32(EPS)
    )
    wn = MOD.bf16_round_f32(w_norm).reshape(1, HC, HIDDEN)
    y = grouped * rrms
    y = y + y * wn
    xn = MOD.bf16_round_f32(y.reshape(-1, WIDTH))
    return out, xn


def _hc_step_ref(
    hidden_states: np.ndarray,
    routed: np.ndarray | None,
    shared: np.ndarray | None,
    shared_gate: np.ndarray | None,
    prev_injection: np.ndarray | None,
    w_norm: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    *,
    use_combine: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Full `GatedResidual` step with BF16 activations and unchanged op order."""
    out_res, xn = _hc_combine_norm_ref(
        hidden_states, routed, shared, shared_gate, prev_injection, w_norm
    )
    # GEMM accumulates in FP32 and rounds output to BF16 (matching Marlin / cuBLAS).
    down_out = MOD.bf16_round_f32(xn.astype(np.float32) @ w_down.astype(np.float32).T)
    lowrank_pre = down_out[:, :RANK]
    injection = down_out[:, RANK : RANK + HC] if use_combine else None
    z = lowrank_pre.astype(np.float32) / np.float32(HC)
    lowrank = MOD.bf16_round_f32(z * _sigmoid_f32(z))
    gate = MOD.bf16_round_f32(lowrank.astype(np.float32) @ w_up.astype(np.float32).T)
    gate_sig = _sigmoid_f32(gate).reshape(-1, HC, HIDDEN)
    xn_streams = xn.reshape(-1, HC, HIDDEN).astype(np.float32)
    # Stream order ((((m0 + m1) + m2) + m3) / 4), matching _hc_gate_mix_kernel.
    acc = np.zeros((xn.shape[0], HIDDEN), dtype=np.float32)
    for s in range(HC):
        acc = acc + gate_sig[:, s, :] * xn_streams[:, s, :]
    block_input = MOD.bf16_round_f32(acc / np.float32(HC))
    return out_res, block_input, injection, lowrank


def test_quant_dequant_error_bounds() -> None:
    weights = _make_realistic_hc_weights(seed=2026)

    print("[cpu] weight quantize/dequantize error bounds on Qwen4-35B-A3B HC shapes:")
    deq_fp8: dict[str, np.ndarray] = {}
    deq_nvfp4: dict[str, np.ndarray] = {}
    for name in ("w_down_inject", "w_down_final", "w_up"):
        w = weights[name]
        # --- FP8 per-channel E4M3 ---
        qw8, s8 = MOD.quantize_fp8_per_channel_ref(w)
        assert qw8.shape == w.shape and qw8.dtype == np.uint8
        assert s8.shape == (w.shape[0], 1) and s8.dtype == np.float32
        w8 = MOD.dequantize_fp8_per_channel_ref(qw8, s8, to_bf16=True)
        deq_fp8[name] = w8

        if name == "w_down_inject":
            # Unloaded zero-padded rows [260..319] must stay exact 0.0.
            assert np.all(qw8[RANK + HC :] == 0)
            assert np.all(w8[RANK + HC :] == 0.0)

        row_amax = np.max(np.abs(w), axis=-1, keepdims=True)
        # Analytical E4M3 + BF16 roundoff ceiling per row:
        # max E4M3 step in top binade [256, 448] is 32 -> half-step 16 / 448 = 1/28 of row_amax,
        # plus 1 BF16 ULP (2^-8 of row_amax).
        analytic_fp8_bound = (1.0 / 28.0 + 1.0 / 256.0) * row_amax + 1e-7
        max_row_ratio_fp8 = float(
            np.max(np.abs(w8 - w) / np.maximum(analytic_fp8_bound, 1e-12))
        )
        nrms_fp8 = _nrms(w8, w)
        cos_fp8 = _cos64(w8, w)
        # Theoretical m=3 mantissa-bit float NRMSE is ~2.36% (1/sqrt(1792)) plus
        # subnormal tail when 3.5x outlier columns stretch row amax (~2.6%).
        assert max_row_ratio_fp8 <= 1.0001, (name, max_row_ratio_fp8)
        assert nrms_fp8 < 0.032, (name, nrms_fp8)
        assert cos_fp8 > 0.9995, (name, cos_fp8)

        # --- NVFP4 block-16 (raw E4M3 scale and Marlin S0E5M3 scale) ---
        packed4, bs4, gs4 = MOD.quantize_nvfp4_block16_ref(w)
        assert packed4.shape == (w.shape[0], w.shape[1] // 2) and packed4.dtype == np.uint8
        assert bs4.shape == (w.shape[0], w.shape[1] // 16) and bs4.dtype == np.uint8
        w4_raw = MOD.dequantize_nvfp4_block16_ref(
            packed4, bs4, gs4, marlin_s0e5m3=False, to_bf16=True
        )
        w4_marlin = MOD.dequantize_nvfp4_block16_ref(
            packed4, bs4, gs4, marlin_s0e5m3=True, to_bf16=True
        )
        deq_nvfp4[name] = w4_marlin

        if name == "w_down_inject":
            assert np.all(packed4[RANK + HC :] == 0)
            assert np.all(w4_raw[RANK + HC :] == 0.0)
            assert np.all(w4_marlin[RANK + HC :] == 0.0)

        # Analytical NVFP4 block-16 elementwise bound:
        # Within each 16-element block of max B, E2M1 top step [4, 6] has half-width
        # 1.0 -> (1/6)*B, plus E4M3 block-scale quant (~1/28 * B) -> <= 0.22 * B + tiny global floor.
        w_blocks = w.reshape(w.shape[0], w.shape[1] // 16, 16)
        block_max = np.max(np.abs(w_blocks), axis=-1, keepdims=True)
        tensor_amax = float(np.max(np.abs(w)))
        analytic_fp4_bound = 0.24 * block_max + 2e-4 * tensor_amax
        max_blk_ratio_fp4 = float(
            np.max(
                np.abs(w4_marlin.reshape(w_blocks.shape) - w_blocks)
                / np.maximum(analytic_fp4_bound, 1e-12)
            )
        )
        nrms_fp4_raw = _nrms(w4_raw, w)
        nrms_fp4_marlin = _nrms(w4_marlin, w)
        nrms_marlin_vs_raw = _nrms(w4_marlin, w4_raw)
        cos_fp4 = _cos64(w4_marlin, w)
        # Theoretical m=1 mantissa-bit E2M1 block-16 NRMSE is ~9.5-12.5%.
        assert max_blk_ratio_fp4 <= 1.0001, (name, max_blk_ratio_fp4)
        assert nrms_fp4_raw < 0.145 and nrms_fp4_marlin < 0.145, (
            name,
            nrms_fp4_raw,
            nrms_fp4_marlin,
        )
        assert nrms_marlin_vs_raw < 1e-3, (name, nrms_marlin_vs_raw)
        assert cos_fp4 > 0.990, (name, cos_fp4)

        print(
            f"  {name:14s} {str(w.shape):12s} | "
            f"FP8 nrms={nrms_fp8:.4e} cos={cos_fp8:.6f} bound_ratio={max_row_ratio_fp8:.3f} | "
            f"NVFP4 nrms={nrms_fp4_marlin:.4e} (raw {nrms_fp4_raw:.4e}) cos={cos_fp4:.6f} "
            f"bound_ratio={max_blk_ratio_fp4:.3f}"
        )

    # Row-scale isolation proof for FP8 per-channel: 100x outlier in block_inject
    # rows [256..259] must change 0 bits in low-rank down rows [0..255].
    w_scaled_inj = weights["w_down_inject"].copy()
    w_scaled_inj[RANK : RANK + HC] = MOD.bf16_round_f32(
        w_scaled_inj[RANK : RANK + HC] * np.float32(100.0)
    )
    qw8_base, s8_base = MOD.quantize_fp8_per_channel_ref(weights["w_down_inject"])
    qw8_pert, s8_pert = MOD.quantize_fp8_per_channel_ref(w_scaled_inj)
    assert np.array_equal(qw8_base[:RANK], qw8_pert[:RANK])
    assert np.array_equal(s8_base[:RANK], s8_pert[:RANK])

    # Single-step & chained forward-pass error bounds with BF16 activations (M=1, 4, 8)
    rng = np.random.default_rng(77)
    print("[cpu] GatedResidual forward error bounds vs BF16 stock (BF16 activations):")
    for m in (1, 4, 8):
        hs = MOD.bf16_round_f32(rng.normal(0.0, 1.2, size=(m, WIDTH)).astype(np.float32))
        routed = MOD.bf16_round_f32(
            rng.normal(0.0, 0.6, size=(m, HIDDEN)).astype(np.float32)
        )
        shared = MOD.bf16_round_f32(
            rng.normal(0.0, 0.5, size=(m, HIDDEN)).astype(np.float32)
        )
        sgate = MOD.bf16_round_f32(rng.normal(-0.2, 0.8, size=(m, 1)).astype(np.float32))
        pinj = MOD.bf16_round_f32(rng.normal(0.0, 0.9, size=(m, HC)).astype(np.float32))

        ref_res, ref_blk, ref_inj, ref_low = _hc_step_ref(
            hs,
            routed,
            shared,
            sgate,
            pinj,
            weights["w_norm"],
            weights["w_down_inject"],
            weights["w_up"],
        )
        fp8_res, fp8_blk, fp8_inj, fp8_low = _hc_step_ref(
            hs,
            routed,
            shared,
            sgate,
            pinj,
            weights["w_norm"],
            deq_fp8["w_down_inject"],
            deq_fp8["w_up"],
        )
        fp4_res, fp4_blk, fp4_inj, fp4_low = _hc_step_ref(
            hs,
            routed,
            shared,
            sgate,
            pinj,
            weights["w_norm"],
            deq_nvfp4["w_down_inject"],
            deq_nvfp4["w_up"],
        )
        assert ref_inj is not None and fp8_inj is not None and fp4_inj is not None

        # Delayed combine happens BEFORE down/up, so single-step residual is bit-exact!
        assert np.array_equal(fp8_res.view(np.uint32), ref_res.view(np.uint32))
        assert np.array_equal(fp4_res.view(np.uint32), ref_res.view(np.uint32))

        fp8_blk_nrms = _nrms(fp8_blk, ref_blk)
        fp8_low_nrms = _nrms(fp8_low, ref_low)
        fp8_inj_gate_max = float(
            np.max(
                np.abs(
                    2.0 * _sigmoid_f32(fp8_inj / HC) - 2.0 * _sigmoid_f32(ref_inj / HC)
                )
            )
        )
        fp4_blk_nrms = _nrms(fp4_blk, ref_blk)
        fp4_low_nrms = _nrms(fp4_low, ref_low)
        fp4_inj_gate_max = float(
            np.max(
                np.abs(
                    2.0 * _sigmoid_f32(fp4_inj / HC) - 2.0 * _sigmoid_f32(ref_inj / HC)
                )
            )
        )

        assert fp8_blk_nrms < 0.030 and fp8_low_nrms < 0.035, (
            m,
            fp8_blk_nrms,
            fp8_low_nrms,
        )
        assert fp8_inj_gate_max < 0.025, (m, fp8_inj_gate_max)
        assert fp4_blk_nrms < 0.130 and fp4_low_nrms < 0.160, (
            m,
            fp4_blk_nrms,
            fp4_low_nrms,
        )
        assert fp4_inj_gate_max < 0.110, (m, fp4_inj_gate_max)
        assert fp8_blk_nrms < fp4_blk_nrms

        print(
            f"  M={m}: FP8 block_in nrms={fp8_blk_nrms:.4e} lowrank nrms={fp8_low_nrms:.4e} "
            f"inj_scale_max={fp8_inj_gate_max:.4e} | "
            f"NVFP4 block_in nrms={fp4_blk_nrms:.4e} lowrank nrms={fp4_low_nrms:.4e} "
            f"inj_scale_max={fp4_inj_gate_max:.4e}"
        )

    # 16-step chained HC residual rollout stability check (M=4)
    hs_ref = MOD.bf16_round_f32(rng.normal(0.0, 1.0, size=(4, WIDTH)).astype(np.float32))
    hs_fp8 = hs_ref.copy()
    hs_fp4 = hs_ref.copy()
    prev_blk_ref = prev_blk_fp8 = prev_blk_fp4 = None
    prev_inj_ref = prev_inj_fp8 = prev_inj_fp4 = None
    for step in range(16):
        step_w = _make_realistic_hc_weights(seed=3000 + step)
        qw8_d, s8_d = MOD.quantize_fp8_per_channel_ref(step_w["w_down_inject"])
        qw8_u, s8_u = MOD.quantize_fp8_per_channel_ref(step_w["w_up"])
        w8_d = MOD.dequantize_fp8_per_channel_ref(qw8_d, s8_d)
        w8_u = MOD.dequantize_fp8_per_channel_ref(qw8_u, s8_u)

        p4_d, b4_d, g4_d = MOD.quantize_nvfp4_block16_ref(step_w["w_down_inject"])
        p4_u, b4_u, g4_u = MOD.quantize_nvfp4_block16_ref(step_w["w_up"])
        w4_d = MOD.dequantize_nvfp4_block16_ref(p4_d, b4_d, g4_d, marlin_s0e5m3=True)
        w4_u = MOD.dequantize_nvfp4_block16_ref(p4_u, b4_u, g4_u, marlin_s0e5m3=True)

        hs_ref, bi_ref, prev_inj_ref, _ = _hc_step_ref(
            hs_ref, prev_blk_ref, None, None, prev_inj_ref, step_w["w_norm"], step_w["w_down_inject"], step_w["w_up"]
        )
        hs_fp8, bi_fp8, prev_inj_fp8, _ = _hc_step_ref(
            hs_fp8, prev_blk_fp8, None, None, prev_inj_fp8, step_w["w_norm"], w8_d, w8_u
        )
        hs_fp4, bi_fp4, prev_inj_fp4, _ = _hc_step_ref(
            hs_fp4, prev_blk_fp4, None, None, prev_inj_fp4, step_w["w_norm"], w4_d, w4_u
        )
        # Contractive block surrogate (0.35 * block_input)
        prev_blk_ref = MOD.bf16_round_f32(bi_ref * np.float32(0.35))
        prev_blk_fp8 = MOD.bf16_round_f32(bi_fp8 * np.float32(0.35))
        prev_blk_fp4 = MOD.bf16_round_f32(bi_fp4 * np.float32(0.35))

    chain_fp8_nrms = _nrms(hs_fp8, hs_ref)
    chain_fp4_nrms = _nrms(hs_fp4, hs_ref)
    assert np.all(np.isfinite(hs_fp8)) and np.all(np.isfinite(hs_fp4))
    assert chain_fp8_nrms < 0.030 and chain_fp4_nrms < 0.120, (
        chain_fp8_nrms,
        chain_fp4_nrms,
    )
    assert chain_fp8_nrms < chain_fp4_nrms
    print(
        f"[cpu] 16-step chained HC residual drift: FP8 nrms={chain_fp8_nrms:.4e} "
        f"(cos={_cos64(hs_fp8, hs_ref):.6f}) << NVFP4 nrms={chain_fp4_nrms:.4e} "
        f"(cos={_cos64(hs_fp4, hs_ref):.6f})"
    )


# ---------------------------------------------------------------------------
# 4. Execute actual patched `hyperconnection.py` (`GatedResidual`) on CPU
# ---------------------------------------------------------------------------
class _MiniTensor:
    """Lightweight BF16-rounded array wrapper so patched `hyperconnection.py` executes
    real `GatedResidual.__init__`, `mix`, and `combine_and_mix` on CPU without torch."""

    def __init__(self, arr: np.ndarray, dtype: str = "bfloat16") -> None:
        self.arr = (
            MOD.bf16_round_f32(arr)
            if dtype == "bfloat16"
            else np.asarray(arr, dtype=np.float32)
        )
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    def split(self, split_sizes: list[int], dim: int = -1) -> tuple[_MiniTensor, ...]:
        assert dim in (-1, 1) and sum(split_sizes) == self.arr.shape[-1]
        cuts = np.cumsum(split_sizes)[:-1]
        return tuple(_MiniTensor(part, self.dtype) for part in np.split(self.arr, cuts, axis=-1))


def test_patched_gated_residual_dispatch() -> None:
    if not (VLLM_REPO / "vllm" / PATCH.HYPER).is_file():
        print("[cpu] SKIP patched GatedResidual execution: ref_repos/vllm checkout missing")
        return

    orig_hyper = (VLLM_REPO / "vllm" / PATCH.HYPER).read_text(encoding="utf-8")
    patched_src = PATCH.patched_hyper(PATCH.HYPER, orig_hyper)

    calls: list[str] = []
    warmups: list[tuple[Any, ...]] = []

    class StubUnquantizedLinearMethod:
        pass

    class StubOnlineQuantLinearMethod:
        def __init__(self, mode: str) -> None:
            self.mode = mode

    class StubQuantConfig:
        def __init__(self, mode: str) -> None:
            self.mode = mode

    class StubLinear:
        def __init__(
            self,
            in_features: int,
            out_features_or_list: int | list[int],
            *,
            padding_size: int = 0,
            bias: bool = False,
            params_dtype: Any = "bfloat16",
            quant_config: StubQuantConfig | None = None,
            prefix: str = "",
            return_bias: bool = False,
            disable_tp: bool = False,
        ) -> None:
            del bias, return_bias, disable_tp
            out_features = (
                sum(out_features_or_list) + padding_size
                if isinstance(out_features_or_list, list)
                else out_features_or_list
            )
            self.in_features = in_features
            self.out_features = out_features
            self.padding_size = padding_size
            self.prefix = prefix
            self.quant_config = quant_config
            # Crucial regression check: OnlineLinearBase creates a BF16 meta weight
            # during __init__ BEFORE process_weights_after_loading swaps in FP8/NVFP4!
            self.weight = _MiniTensor(
                np.zeros((out_features, in_features), dtype=np.float32),
                dtype=params_dtype,
            )
            self.deq_weight: np.ndarray | None = None
            if quant_config is None:
                self.quant_method: Any = StubUnquantizedLinearMethod()
            else:
                self.quant_method = StubOnlineQuantLinearMethod(quant_config.mode)

        def load_and_quantize(self, raw_w: np.ndarray) -> None:
            assert raw_w.shape == (self.out_features, self.in_features)
            if isinstance(self.quant_method, StubUnquantizedLinearMethod):
                self.weight = _MiniTensor(raw_w, "bfloat16")
                self.deq_weight = self.weight.arr
            elif self.quant_method.mode == "fp8":
                qw, sc = MOD.quantize_fp8_per_channel_ref(raw_w)
                # After loading, online FP8 swaps weight dtype away from BF16
                self.weight = _MiniTensor(np.zeros((1, 1), dtype=np.float32), dtype="fp8")
                self.deq_weight = MOD.dequantize_fp8_per_channel_ref(qw, sc, to_bf16=True)
            elif self.quant_method.mode == "nvfp4":
                pk, bs, gs = MOD.quantize_nvfp4_block16_ref(raw_w)
                self.weight = _MiniTensor(np.zeros((1, 1), dtype=np.float32), dtype="int32")
                self.deq_weight = MOD.dequantize_nvfp4_block16_ref(
                    pk, bs, gs, marlin_s0e5m3=True, to_bf16=True
                )
            else:
                raise AssertionError(self.quant_method.mode)

        def __call__(self, x: _MiniTensor) -> _MiniTensor:
            assert x.dtype == "bfloat16", f"expected BF16 activation, got {x.dtype}"
            mode_tag = (
                "bf16"
                if isinstance(self.quant_method, StubUnquantizedLinearMethod)
                else self.quant_method.mode
            )
            calls.append(f"linear:{mode_tag}:{self.prefix.rsplit('.', 1)[-1]}")
            assert self.deq_weight is not None
            out = x.arr.astype(np.float32) @ self.deq_weight.astype(np.float32).T
            return _MiniTensor(out, "bfloat16")

    class StubMergedColumnParallelLinear(StubLinear):
        pass

    class StubReplicatedLinear(StubLinear):
        pass

    # Install isolated fake package hierarchy in sys.modules for executing hyperconnection.py
    saved_modules = dict(sys.modules)
    old_env = os.environ.get("FI_HC_QUANT")
    try:
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)

        def mkmod(name: str, is_pkg: bool = False) -> types.ModuleType:
            m = types.ModuleType(name)
            if is_pkg:
                m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = m
            return m

        vllm_pkg = mkmod("vllm", is_pkg=True)
        envs_mod = mkmod("vllm.envs")
        envs_mod.VLLM_BATCH_INVARIANT = False
        vllm_pkg.envs = envs_mod  # type: ignore[attr-defined]

        torch_stub = mkmod("torch")
        torch_stub.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        torch_stub.float16 = "float16"  # type: ignore[attr-defined]
        torch_stub.Tensor = _MiniTensor  # type: ignore[attr-defined]
        nn_stub = mkmod("torch.nn")

        class StubModule:
            def __init__(self) -> None:
                pass

        nn_stub.Module = StubModule  # type: ignore[attr-defined]
        torch_stub.nn = nn_stub  # type: ignore[attr-defined]
        torch_stub.accelerator = types.SimpleNamespace(current_device_index=lambda: 0)  # type: ignore[attr-defined]

        mkmod("vllm.model_executor", is_pkg=True)
        mkmod("vllm.model_executor.layers", is_pkg=True)
        lin_mod = mkmod("vllm.model_executor.layers.linear")
        lin_mod.UnquantizedLinearMethod = StubUnquantizedLinearMethod  # type: ignore[attr-defined]
        lin_mod.MergedColumnParallelLinear = StubMergedColumnParallelLinear  # type: ignore[attr-defined]
        lin_mod.ReplicatedLinear = StubReplicatedLinear  # type: ignore[attr-defined]

        mkmod("vllm.model_executor.models", is_pkg=True)
        utils_mod = mkmod("vllm.model_executor.models.utils")
        utils_mod.maybe_prefix = lambda p, n: f"{p}.{n}" if p else n  # type: ignore[attr-defined]

        plat_mod = mkmod("vllm.platforms")
        # Emulate RTX PRO 6000 Blackwell Server (sm_120)
        plat_mod.current_platform = types.SimpleNamespace(  # type: ignore[attr-defined]
            has_device_capability=lambda cc: 120 >= cc,
            is_device_capability_family=lambda fam: fam == 120,
            is_device_capability=lambda cc: cc == 120,
        )

        mkmod("vllm.models", is_pkg=True)
        mkmod("vllm.models.qwen4_exp", is_pkg=True)
        common_pkg = mkmod("vllm.models.qwen4_exp.common", is_pkg=True)
        common_hc = mkmod("vllm.models.qwen4_exp.common.hyperconnection")

        class StubGroupedGemmaRMSNorm(StubModule):
            def __init__(self, hidden_size: int, eps: float, group_size: int | None, dtype: Any) -> None:
                super().__init__()
                self.eps = eps
                self.group_size = group_size
                self.weight = _MiniTensor(np.zeros((hidden_size,), dtype=np.float32), dtype)

        class StubHCConfig:
            def __init__(self) -> None:
                self.hc_count = HC
                self.hidden_size = HIDDEN
                self.params_dtype = "bfloat16"
                self.hc_lowrank = RANK
                self.rms_norm_eps = EPS
                self.hc_per_branch_norm = True

        common_hc.GroupedGemmaRMSNorm = StubGroupedGemmaRMSNorm  # type: ignore[attr-defined]
        common_hc.HyperConnectionConfig = StubHCConfig  # type: ignore[attr-defined]
        common_pkg.hyperconnection = common_hc  # type: ignore[attr-defined]

        mkmod("vllm.models.qwen4_exp.nvidia", is_pkg=True)
        mkmod("vllm.models.qwen4_exp.nvidia.ops", is_pkg=True)
        mkmod("vllm.models.qwen4_exp.nvidia.ops.cute_dsl", is_pkg=True)

        cute_down = mkmod("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu")
        cute_down.MAX_FUSED_M = 48  # type: ignore[attr-defined]

        def stub_hc_down_silu(xn: _MiniTensor, weight: _MiniTensor, rank: int, hc: int):
            assert weight.dtype == "bfloat16", f"CuTe hc_down_silu got {weight.dtype}!"
            calls.append("cute:hc_down_silu")
            out = MOD.bf16_round_f32(xn.arr.astype(np.float32) @ weight.arr.astype(np.float32).T)
            z = out[:, :rank].astype(np.float32) / np.float32(hc)
            low = _MiniTensor(z * _sigmoid_f32(z), "bfloat16")
            inj = _MiniTensor(out[:, rank : rank + hc], "bfloat16")
            return low, inj

        cute_down.hc_down_silu = stub_hc_down_silu  # type: ignore[attr-defined]

        cute_up = mkmod("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m")

        class StubCuteUpSmallM:
            def register_warmup(self, *args: Any) -> None:
                warmups.append(args)

            def __call__(self, lowrank: _MiniTensor, xn: _MiniTensor, w_up: _MiniTensor) -> _MiniTensor:
                assert w_up.dtype == "bfloat16", f"CuTe hc_up_gate_mix_small_m got {w_up.dtype}!"
                calls.append("cute:hc_up_gate_mix_small_m")
                gate = MOD.bf16_round_f32(lowrank.arr.astype(np.float32) @ w_up.arr.astype(np.float32).T)
                return stub_hc_gate_mix(xn, _MiniTensor(gate, "bfloat16"), HC, record=False)

        cute_up.hc_up_gate_mix_small_m = StubCuteUpSmallM()  # type: ignore[attr-defined]

        ops_hc = mkmod("vllm.models.qwen4_exp.nvidia.ops.hc")
        ops_hc.SM100_DOWN_MIN_M = {(2560, 320): 9, (2048, 256): 20}  # type: ignore[attr-defined]
        ops_hc.BlockOutput = Any  # type: ignore[attr-defined]
        ops_hc.GatedSharedMoEOutput = Any  # type: ignore[attr-defined]

        def stub_grouped_gemma_rmsnorm(x: _MiniTensor, w: _MiniTensor, eps: float, groups: int) -> _MiniTensor:
            del eps, groups
            calls.append("op:grouped_gemma_rmsnorm")
            _, xn = _hc_combine_norm_ref(x.arr, None, None, None, None, w.arr)
            return _MiniTensor(xn, "bfloat16")

        def stub_hc_combine_norm(
            res: _MiniTensor, blk: _MiniTensor, inj: _MiniTensor | None, w: _MiniTensor, eps: float, hc: int
        ) -> tuple[_MiniTensor, _MiniTensor]:
            del eps, hc
            calls.append("op:hc_combine_norm")
            out, xn = _hc_combine_norm_ref(
                res.arr, blk.arr, None, None, None if inj is None else inj.arr, w.arr
            )
            return _MiniTensor(out, "bfloat16"), _MiniTensor(xn, "bfloat16")

        def stub_hc_silu(x: _MiniTensor, hc: int) -> _MiniTensor:
            assert x.dtype == "bfloat16"
            calls.append("op:hc_silu")
            z = x.arr.astype(np.float32) / np.float32(hc)
            return _MiniTensor(z * _sigmoid_f32(z), "bfloat16")

        def stub_hc_gate_mix(
            xn: _MiniTensor, gate: _MiniTensor, hc: int, *, record: bool = True
        ) -> _MiniTensor:
            assert xn.dtype == "bfloat16" and gate.dtype == "bfloat16"
            if record:
                calls.append("op:hc_gate_mix")
            g = _sigmoid_f32(gate.arr).reshape(-1, hc, HIDDEN)
            xs = xn.arr.reshape(-1, hc, HIDDEN).astype(np.float32)
            acc = np.zeros((xn.shape[0], HIDDEN), dtype=np.float32)
            for s in range(hc):
                acc = acc + g[:, s, :] * xs[:, s, :]
            return _MiniTensor(acc / np.float32(hc), "bfloat16")

        ops_hc.grouped_gemma_rmsnorm = stub_grouped_gemma_rmsnorm  # type: ignore[attr-defined]
        ops_hc.hc_combine = lambda *a: a[0]  # type: ignore[attr-defined]
        ops_hc.hc_combine_norm = stub_hc_combine_norm  # type: ignore[attr-defined]
        ops_hc.hc_down_silu_sm100 = lambda *a: None  # type: ignore[attr-defined]
        ops_hc.hc_down_silu_sm100_supported = lambda *a: False  # type: ignore[attr-defined]
        ops_hc.hc_down_silu_triton = lambda *a: None  # type: ignore[attr-defined]
        ops_hc.hc_gate_mix = stub_hc_gate_mix  # type: ignore[attr-defined]
        ops_hc.hc_silu = stub_hc_silu  # type: ignore[attr-defined]
        ops_hc.hc_up_gate_mix_small_m_supported = (  # type: ignore[attr-defined]
            lambda w, hc: hc == 4 and w.dtype in ("bfloat16", "float16")
        )
        ops_hc.hc_up_gate_mix_tcgen05 = lambda *a: None  # type: ignore[attr-defined]
        ops_hc.hc_up_gate_mix_tcgen05_supported = lambda *a: False  # type: ignore[attr-defined]
        ops_hc.hc_up_gate_mix_triton = lambda *a: None  # type: ignore[attr-defined]
        ops_hc.hc_up_gate_mix_triton_supported = lambda *a: False  # type: ignore[attr-defined]

        fi_q_mod = mkmod("vllm.models.qwen4_exp.nvidia.ops.fi_hc_quant")
        exec(compile(PATCH.MODULE_SOURCE, "fi_hc_quant.py", "exec"), fi_q_mod.__dict__)
        orig_fi_qcfg = fi_q_mod.fi_hc_quant_config
        fi_q_mod.fi_hc_quant_config = (  # type: ignore[attr-defined]
            lambda prefix="", linear_cls=None: orig_fi_qcfg(
                prefix,
                linear_cls,
                quant_config_builder=lambda mode, _p, _c: StubQuantConfig(mode),
            )
        )

        hyper_mod = mkmod("vllm.models.qwen4_exp.nvidia.hyperconnection")
        hyper_mod.__package__ = "vllm.models.qwen4_exp.nvidia"
        exec(compile(patched_src, "hyperconnection.py", "exec"), hyper_mod.__dict__)
        GatedResidual = hyper_mod.GatedResidual

        weights = _make_realistic_hc_weights(seed=99)
        rng = np.random.default_rng(123)
        hs = _MiniTensor(rng.normal(0.0, 1.0, size=(4, WIDTH)).astype(np.float32))
        blk_out = _MiniTensor(rng.normal(0.0, 0.5, size=(4, HIDDEN)).astype(np.float32))
        pinj = _MiniTensor(rng.normal(0.0, 0.7, size=(4, HC)).astype(np.float32))

        # --- Mode 1: FI_HC_QUANT=off ---
        os.environ["FI_HC_QUANT"] = "off"
        warmups.clear()
        calls.clear()
        gr_off = GatedResidual(StubHCConfig(), use_combine=True, prefix="layers.0.mlp_hyper_connection")
        assert gr_off.pad_size == 12
        assert gr_off.input_mix_weight_down_block_inject.quant_config is None
        assert gr_off.input_mix_weight_up.quant_config is None
        assert gr_off._use_hc_down_silu is True and gr_off._use_hc_up_gate_mix_small_m is True
        assert len(warmups) == 1
        w_down_272 = weights["w_down_inject"][:272]
        gr_off.hc_norm.weight = _MiniTensor(weights["w_norm"])
        gr_off.input_mix_weight_down_block_inject.load_and_quantize(w_down_272)
        gr_off.input_mix_weight_up.load_and_quantize(weights["w_up"])
        out_off, bi_off, inj_off = gr_off.combine_and_mix(hs, blk_out, pinj)
        assert calls == [
            "op:hc_combine_norm",
            "cute:hc_down_silu",
            "cute:hc_up_gate_mix_small_m",
        ], calls

        # --- Mode 2: FI_HC_QUANT=fp8 (combined + final mixer) ---
        for mode in ("fp8", "nvfp4"):
            os.environ["FI_HC_QUANT"] = mode
            warmups.clear()
            calls.clear()
            gr_q = GatedResidual(
                StubHCConfig(), use_combine=True, prefix="layers.0.mlp_hyper_connection"
            )
            assert gr_q.pad_size == 60, gr_q.pad_size
            assert gr_q._use_hc_down_silu is False
            assert gr_q._use_hc_up_gate_mix_small_m is False
            assert len(warmups) == 0, "CuTe BF16 warmup should be skipped when quantized"
            gr_q.hc_norm.weight = _MiniTensor(weights["w_norm"])
            gr_q.input_mix_weight_down_block_inject.load_and_quantize(
                weights["w_down_inject"]
            )
            gr_q.input_mix_weight_up.load_and_quantize(weights["w_up"])
            out_q, bi_q, inj_q = gr_q.combine_and_mix(hs, blk_out, pinj)
            assert calls == [
                "op:hc_combine_norm",
                f"linear:{mode}:input_mix_weight_down_block_inject",
                "op:hc_silu",
                f"linear:{mode}:input_mix_weight_up",
                "op:hc_gate_mix",
            ], calls
            # Verify exact match with reference forward on the same quantized weights
            ref_res, ref_bi, ref_inj, _ = _hc_step_ref(
                hs.arr,
                blk_out.arr,
                None,
                None,
                pinj.arr,
                weights["w_norm"],
                gr_q.input_mix_weight_down_block_inject.deq_weight,
                gr_q.input_mix_weight_up.deq_weight,
            )
            assert np.array_equal(out_q.arr.view(np.uint32), ref_res.view(np.uint32))
            assert np.array_equal(bi_q.arr.view(np.uint32), ref_bi.view(np.uint32))
            assert np.array_equal(inj_q.arr.view(np.uint32), ref_inj.view(np.uint32))
            assert _nrms(bi_q.arr, bi_off.arr) < (0.030 if mode == "fp8" else 0.130)

            # Final mixer (`use_combine=False`)
            calls.clear()
            gr_final = GatedResidual(
                StubHCConfig(), use_combine=False, prefix="hyper_connection_mixer"
            )
            assert gr_final.pad_size == 0
            gr_final.hc_norm.weight = _MiniTensor(weights["w_norm"])
            gr_final.input_mix_weight_down.load_and_quantize(weights["w_down_final"])
            gr_final.input_mix_weight_up.load_and_quantize(weights["w_up"])
            _, bi_final, inj_final = gr_final.mix(hs)
            assert inj_final is None and bi_final.shape == (4, HIDDEN)
            assert calls == [
                "op:grouped_gemma_rmsnorm",
                f"linear:{mode}:input_mix_weight_down",
                "op:hc_silu",
                f"linear:{mode}:input_mix_weight_up",
                "op:hc_gate_mix",
            ], calls
    finally:
        sys.modules.clear()
        sys.modules.update(saved_modules)
        if old_env is None:
            os.environ.pop("FI_HC_QUANT", None)
        else:
            os.environ["FI_HC_QUANT"] = old_env

    print(
        "[cpu] patched GatedResidual execution OK: off->CuTeDSL (pad=12), "
        "fp8/nvfp4->Linear quant_method + BF16 activations + unchanged op order (pad=60)"
    )


# ---------------------------------------------------------------------------
# 5. Optional PyTorch cross-check (runs automatically when torch is installed)
# ---------------------------------------------------------------------------
def test_torch_crosscheck_if_available() -> None:
    if importlib.util.find_spec("torch") is None:
        print("[cpu] torch not installed in this Python; NumPy IEEE bit-level reference used")
        return
    import torch  # type: ignore[import-not-found]

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 3.0, size=(32, 256)).astype(np.float32)
    bf_np = MOD.bf16_round_f32(x)
    bf_pt = torch.from_numpy(x).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.array_equal(bf_np.view(np.uint32), bf_pt.view(np.uint32))

    if hasattr(torch, "float8_e4m3fn"):
        qw_np, sc_np = MOD.quantize_fp8_per_channel_ref(bf_np)
        t_bf = torch.from_numpy(bf_np).to(torch.bfloat16)
        amax = t_bf.abs().amax(dim=-1, keepdim=True).to(torch.float32)
        fp8_max = torch.tensor(448.0, dtype=torch.float32)
        sc_pt = (amax / fp8_max).clamp_min(1.0 / (448.0 * 512.0))
        qw_pt = (t_bf / sc_pt).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        assert np.array_equal(qw_np, qw_pt)
        assert np.allclose(sc_np, sc_pt.numpy(), rtol=0, atol=0)
    print("[cpu] PyTorch float8_e4m3fn / bfloat16 cross-check bit-exact")


# ---------------------------------------------------------------------------
# 6. Sorted-order composition across ALL vm/patch_vllm_*.py + negative tests
# ---------------------------------------------------------------------------
def _run_patch_cli(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VM_DIR / PATCH_NAME), "--root", str(root)],
        capture_output=True,
        text=True,
    )


def _apply_sequence(
    names: list[str], work: Path, cwd: Path, *, check_already: bool = False
) -> tuple[bool, str, str]:
    env = dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1")
    for name in names:
        run = subprocess.run(
            [sys.executable, str(VM_DIR / name)],
            env=env,
            cwd=str(cwd),
            capture_output=True,
            text=True,
        )
        text = (run.stdout + run.stderr).strip()
        if run.returncode != 0:
            return False, name, text
        if check_already and "already" not in text.lower():
            return False, name, f"missing 'already' on pass 2:\n{text}"
    return True, "", ""


def test_compose_all_patches(exclude: tuple[str, ...] = ()) -> None:
    if not (VLLM_REPO / ".git").exists():
        raise RuntimeError(f"missing git repo at {VLLM_REPO}")

    all_names = sorted(
        p.name for p in VM_DIR.glob("patch_vllm_*.py") if p.name not in exclude
    )
    assert PATCH_NAME in all_names, all_names
    assert "patch_vllm_hc_fuse.py" in all_names or "patch_vllm_hc_fuse.py" in exclude

    with tempfile.TemporaryDirectory(prefix="hcq_compose_") as tmp_str:
        tmp = Path(tmp_str)
        base = tmp / "orig"
        base.mkdir()
        archive = subprocess.run(
            ["git", "-C", str(VLLM_REPO), "archive", "HEAD", "vllm"],
            capture_output=True,
            check=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(base)], input=archive, check=True)

        # --- Pass 1: ALL patches in sorted order ---
        work = tmp / "work"
        shutil.copytree(base, work)
        ok1, failed1, msg1 = _apply_sequence(all_names, work, tmp, check_already=False)
        if not ok1:
            others = [n for n in all_names if n != PATCH_NAME]
            work_wo = tmp / "work_wo"
            shutil.copytree(base, work_wo)
            ok_wo, failed_wo, msg_wo = _apply_sequence(others, work_wo, tmp)
            if not ok_wo:
                raise AssertionError(
                    f"Pass 1 failed WITHOUT {PATCH_NAME} on {failed_wo}:\n{msg_wo[-1200:]}"
                )
            raise AssertionError(
                f"{PATCH_NAME} broke Pass 1 composition at {failed1}:\n{msg1[-1200:]}"
            )

        # Every modified or newly added .py file across ALL patches must py_compile.
        snapshot1 = {p.relative_to(work): p.read_bytes() for p in work.rglob("*.py")}
        changed: list[Path] = []
        for rel, data in sorted(snapshot1.items()):
            orig = base / rel
            if not orig.exists() or orig.read_bytes() != data:
                changed.append(rel)
                py_compile.compile(
                    str(work / rel),
                    doraise=True,
                    cfile=str(tmp / "pyc" / (str(rel).replace("/", "_") + "c")),
                )

        hyper_text = (work / "vllm" / PATCH.HYPER).read_text(encoding="utf-8")
        assert hyper_text.splitlines().count(PATCH.MARKER) == 1
        if "patch_vllm_hc_fuse.py" in all_names:
            assert "# fastinfer: FI_HC_FUSE v2 (32f238dfd)" in hyper_text.splitlines()
        assert (work / "vllm" / PATCH.MODULE).read_text(encoding="utf-8") == PATCH.MODULE_SOURCE

        # --- Pass 2: Idempotency re-apply ---
        # First directly assert patch_vllm_hc_fuse.py + patch_vllm_hc_quant.py are idempotent on `work`.
        hc_pair = [
            n
            for n in ("patch_vllm_hc_fuse.py", PATCH_NAME)
            if n in all_names
        ]
        ok_hc, failed_hc, msg_hc = _apply_sequence(
            hc_pair, work, tmp, check_already=True
        )
        assert ok_hc, f"{failed_hc} failed Pass 2 idempotency:\n{msg_hc}"
        assert (work / "vllm" / PATCH.HYPER).read_text(encoding="utf-8") == hyper_text

        # Now run full Pass 2 across all patches; if an unrelated sibling patch has
        # a pre-existing Pass-2 bug, prove it fails identically without PATCH_NAME
        # and verify 2-pass byte-identity across all remaining patches.
        ok2, failed2, msg2 = _apply_sequence(all_names, work, tmp, check_already=True)
        unrelated_pass2_note = ""
        if not ok2:
            assert failed2 != PATCH_NAME, f"{PATCH_NAME} failed Pass 2:\n{msg2}"
            others = [n for n in all_names if n != PATCH_NAME]
            work_wo2 = tmp / "work_wo2"
            shutil.copytree(base, work_wo2)
            ok_wo1, _, _ = _apply_sequence(others, work_wo2, tmp, check_already=False)
            ok_wo2, failed_wo2, _ = _apply_sequence(
                others, work_wo2, tmp, check_already=True
            )
            if ok_wo1 and not ok_wo2 and failed_wo2 == failed2:
                clean_names = [n for n in all_names if n != failed2]
                work_clean = tmp / "work_clean"
                shutil.copytree(base, work_clean)
                ok_c1, f_c1, m_c1 = _apply_sequence(clean_names, work_clean, tmp)
                assert ok_c1, f"{f_c1} failed Pass 1:\n{m_c1}"
                snap_c1 = {
                    p.relative_to(work_clean): p.read_bytes()
                    for p in work_clean.rglob("*.py")
                }
                ok_c2, f_c2, m_c2 = _apply_sequence(
                    clean_names, work_clean, tmp, check_already=True
                )
                assert ok_c2, f"{f_c2} failed Pass 2:\n{m_c2}"
                snap_c2 = {
                    p.relative_to(work_clean): p.read_bytes()
                    for p in work_clean.rglob("*.py")
                }
                assert snap_c1 == snap_c2, "Pass 2 modified files"
                unrelated_pass2_note = (
                    f" (note: unrelated sibling {failed2} fails Pass 2 even without "
                    f"{PATCH_NAME}; all {len(clean_names)} other patches incl. "
                    f"hc_fuse + {PATCH_NAME} pass Pass 1 + Pass 2 byte-identically)"
                )
            else:
                raise AssertionError(
                    f"{PATCH_NAME} caused Pass 2 failure in {failed2}:\n{msg2[-1200:]}"
                )
        else:
            snapshot2 = {
                p.relative_to(work): p.read_bytes() for p in work.rglob("*.py")
            }
            assert snapshot2 == snapshot1, "Pass 2 modified files"

        # --- Negative safety checks (missing anchor, partial edit, duplicate fragment) ---
        orig_hyper = (base / "vllm" / PATCH.HYPER).read_text(encoding="utf-8")
        broken = tmp / "broken"
        shutil.copytree(base, broken)
        target = broken / "vllm" / PATCH.HYPER

        # 1) Missing anchor -> rejected, helper module not written
        target.write_text(
            orig_hyper.replace(
                "from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu\n",
                "",
                1,
            ),
            encoding="utf-8",
        )
        res = _run_patch_cli(broken / "vllm")
        assert res.returncode == 1 and "matched 0 times" in res.stderr, res.stderr
        assert not (broken / "vllm" / PATCH.MODULE).exists()

        # 2) Unmarked partial edit -> rejected, nothing written
        partial = orig_hyper.replace(PATCH.EDITS[0][1], PATCH.EDITS[0][2], 1)
        target.write_text(partial, encoding="utf-8")
        res = _run_patch_cli(broken / "vllm")
        assert res.returncode == 1 and "without" in res.stderr, res.stderr
        assert target.read_text(encoding="utf-8") == partial
        assert not (broken / "vllm" / PATCH.MODULE).exists()

        # 3) Marked file with duplicated import -> rejected
        clean_patched = PATCH.patched_hyper(PATCH.HYPER, orig_hyper)
        fi_import = PATCH.EDITS[0][2][len(PATCH.EDITS[0][1]) :]
        doubled = clean_patched.replace(fi_import, fi_import + fi_import, 1)
        target.write_text(doubled, encoding="utf-8")
        res = _run_patch_cli(broken / "vllm")
        assert res.returncode == 1 and (
            "restore the pinned file" in res.stderr
            or "matched 0 times" in res.stderr
        ), res.stderr
        assert target.read_text(encoding="utf-8") == doubled

    print(
        f"[cpu] compose: ALL {len(all_names)} patches applied in sorted order "
        f"({len(changed)} changed/new .py files py_compile OK); Pass 2 idempotency "
        f"& negative anchor checks OK{unrelated_pass2_note}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compose-exclude",
        action="append",
        default=[],
        help="exclude a patch_vllm_*.py filename from composition testing",
    )
    args = parser.parse_args()

    test_env_and_targets()
    test_codecs_bit_exact()
    test_quant_dequant_error_bounds()
    test_patched_gated_residual_dispatch()
    test_torch_crosscheck_if_available()
    test_compose_all_patches(tuple(args.compose_exclude))
    print("ALL FI_HC_QUANT CPU CHECKS PASSED")


if __name__ == "__main__":
    main()
