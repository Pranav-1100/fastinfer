#!/usr/bin/env python3
"""FI_HC_FUSE=1 on the pinned vLLM wheel (32f238dfd): two-launch Qwen4 HyperConnection for 1 <= M <= 8.

Stock sm_120 decode runs three kernels per HC application (`_hc_combine_norm_kernel`, CuTe
`hc_down_silu_{fma,mma}`, CuTe `hc_up_gate_mix_small_m`), four under FI_BI_M8 (plus the zero-row
`cat`), and four or five for the final mixer (`hc_combine_norm`, Linear, `hc_silu`, up/mix).
This patch replaces each `GatedResidual.mix` / `GatedResidual.combine_and_mix` call with M <= 8
by two Triton launches:

  K1 `_fi_hc_down_kernel`, grid (32 K-slices, ceil((rank + hc) / 32) row groups):
     pending combine (routed + sigmoid(gate) * shared, injection scale, residual add, BF16
     round, the same expression as `_hc_combine_norm_kernel`), per-slice sum of squares,
     v = out * (1 + w) in FP32 and a [16 x 256] x [256 x 32] tl.dot against the down+inject
     weight, on v split into two BF16 terms (default) or as an IEEE FP32 dot
     (FI_HC_FUSE_DOT=ieee).
     Slice partials go to a workspace; the last CTA of each row group (device-scope acq_rel
     arrival counter, no spinning) reduces them in a fixed order, applies the per-stream
     1/rms (sum_s rrms_s * P_s, the RMS factored out of the GEMV), and writes
     silu(bf16(.) / hc) and the injection logits. Group 0 writes the new residual stream.
  K2 `_fi_hc_up_mix_kernel`, grid (hidden / 16): per stream a [16 x 256] x [256 x 16] tl.dot
     for the gate, xn recomputed from the residual, rrms and the norm weight (never
     materialized), sigmoid(gate) * xn summed in stream order, times 1/hc.

Every launch uses a fixed 16-row tile, a fixed grid and fixed reduction orders for all
M in 1..8 (M is a masked runtime argument, `do_not_specialize`), so each row's bits do
not depend on M. Both kernels prefetch their static weights before the PDL wait. Graph
safe: no host sync, no allocation that outlives a call except one per-module int32
counter array that the last CTA of each group resets in-kernel.

Not bitwise equal to stock: the residual stream uses stock's expression, but the RMS
reduction order differs and the down GEMV runs on out * (1 + w) carried to ~2^-18
(two-term BF16 split) or FP32 precision, with 1/rms applied after the dot, instead of on
stock's BF16 xn = bf16(out * rrms * (1 + w)).
It is closer to exact than stock (no operand rounding).
"""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile

MARKER = "# fastinfer: FI_HC_FUSE v2 (32f238dfd)"
HYPER = "models/qwen4_exp/nvidia/hyperconnection.py"
MODULE = "models/qwen4_exp/nvidia/ops/fi_hc_fuse.py"

MODULE_SOURCE = '''# SPDX-License-Identifier: Apache-2.0
# fastinfer: FI_HC_FUSE v2 (32f238dfd). Written by vm/patch_vllm_hc_fuse.py; do not edit.
"""Two-launch Qwen4 HyperConnection (combine + RMS + down + inject + SiLU, then
up + gate + stream mix) for decode batches of 1..8 rows. See the patch docstring."""

import logging
import os

import torch

try:
    from vllm.triton_utils import tl, triton
except ImportError:  # standalone tests outside vLLM
    import triton
    import triton.language as tl

logger = logging.getLogger(__name__)

FI_HC_FUSE = os.environ.get("FI_HC_FUSE") == "1"
# Down-projection operand precision: "bf16x2" (two BF16 tensor-core dots) or "ieee".
FI_HC_FUSE_DOT = os.environ.get("FI_HC_FUSE_DOT", "bf16x2")
if FI_HC_FUSE_DOT not in ("bf16x2", "ieee"):
    raise ValueError(f"FI_HC_FUSE_DOT={FI_HC_FUSE_DOT!r}: expected bf16x2 or ieee")
FI_HC_FUSE_MAX_M = 8
# Fixed tiles. They must not depend on M: that is what keeps each row's math
# identical for M = 1..8 (batch invariance of speculative verify rows).
KS = 256  # K slice per down CTA, inside one HC stream
BN = 32  # down/inject output rows per CTA
BLOCK_M = 16  # row tile for every M (tl.dot needs 16 rows; rows >= M are masked)
BLOCK_D = 16  # hidden columns per up CTA
COUNTER_SLOTS = 16  # arrival counters per module (one per down row group)


@triton.jit(do_not_specialize=["M"])
def _fi_hc_down_kernel(
    res_ptr,
    blk_ptr,
    sh_ptr,
    sg_ptr,
    pinj_ptr,
    wn_ptr,
    wd_ptr,
    out_ptr,
    u_ptr,
    inj_ptr,
    rrms_ptr,
    part_ptr,
    ssq_ptr,
    cnt_ptr,
    M,
    stride_res,
    stride_blk,
    stride_sh,
    stride_pinj,
    stride_out,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    N_OUT: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    KS: tl.constexpr,
    BN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_BLOCK: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_PINJ: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    DOT_IEEE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    WIDTH: tl.constexpr = HC * HIDDEN
    NUM_SLICES: tl.constexpr = WIDTH // KS
    SPS: tl.constexpr = HIDDEN // KS
    N_PAD: tl.constexpr = NUM_GROUPS * BN

    j = tl.program_id(0)
    g = tl.program_id(1)
    stream = j // SPS
    offs_k = j * KS + tl.arange(0, KS)
    offs_h = (j % SPS) * KS + tl.arange(0, KS)
    offs_n = g * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    mask_mk = mask_m[:, None]

    # Static weights only before the PDL wait. Pad rows (>= N_OUT) are never read.
    w = tl.load(
        wd_ptr + offs_n[:, None] * WIDTH + offs_k[None, :],
        mask=(offs_n < N_OUT)[:, None],
        other=0.0,
    )
    if W_SHARED:
        wn = tl.load(wn_ptr + offs_h).to(tl.float32)
    else:
        wn = tl.load(wn_ptr + offs_k).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()

    res = tl.load(
        res_ptr + offs_m[:, None] * stride_res + offs_k[None, :], mask=mask_mk, other=0.0
    )
    if HAS_BLOCK:
        # Same expression and rounding points as _hc_combine_norm_kernel.
        blk = tl.load(
            blk_ptr + offs_m[:, None] * stride_blk + offs_h[None, :],
            mask=mask_mk,
            other=0.0,
        )
        if HAS_SHARED:
            sh = tl.load(
                sh_ptr + offs_m[:, None] * stride_sh + offs_h[None, :],
                mask=mask_mk,
                other=0.0,
            )
            sg = tl.sigmoid(tl.load(sg_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32))
            blk = blk.to(tl.float32) + sg[:, None] * sh.to(tl.float32)
        if HAS_PINJ:
            pinj = tl.load(pinj_ptr + offs_m * stride_pinj + stream, mask=mask_m, other=0.0)
            blk = blk.to(tl.float32) * (2.0 * tl.sigmoid(pinj.to(tl.float32) / HC))[:, None]
        out = (res.to(tl.float32) + blk.to(tl.float32)).to(tl.bfloat16)
        if g == 0:
            tl.store(
                out_ptr + offs_m[:, None] * stride_out + offs_k[None, :], out, mask=mask_mk
            )
    else:
        out = res.to(tl.bfloat16)

    of = out.to(tl.float32)
    ssq = tl.sum(of * of, axis=1)
    # GemmaRMSNorm affine without the 1/rms factor, which is applied per stream
    # after the K reduction: sum_k W[n, k] * x_k * r_s = r_s * sum_k W[n, k] * x_k.
    # A single BF16 cast here, before the 1/rms scale, can round away small
    # differences that stock (which rounds after scaling) keeps, e.g. 1 vs
    # 1 + 1/256. So the FP32 operand is either split into two BF16 terms,
    # v = hi + lo + O(2^-18 |v|), for two tensor-core dots (default), or used
    # directly in an IEEE FP32 FMA dot (DOT_IEEE).
    v = of + of * wn[None, :]
    if DOT_IEEE:
        acc = tl.dot(v, tl.trans(w.to(tl.float32)), input_precision="ieee")
    else:
        wt = tl.trans(w)
        hi = v.to(tl.bfloat16)
        lo = (v - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(hi, wt)
        acc = tl.dot(lo, wt, acc)
    tl.store(
        part_ptr + (j * BLOCK_M + offs_m[:, None]) * N_PAD + offs_n[None, :],
        acc,
        mask=mask_mk,
    )
    tl.store(ssq_ptr + (g * NUM_SLICES + j) * BLOCK_M + offs_m, ssq, mask=mask_m)

    # Publish this CTA's partials, then arrive. The last arrival of the group
    # reduces; nobody spins, so no co-residency is required.
    tl.debug_barrier()
    arrived = tl.atomic_add(cnt_ptr + g, 1, sem="acq_rel", scope="gpu")
    if arrived == NUM_SLICES - 1:
        tot = tl.zeros([BLOCK_M, BN], dtype=tl.float32)
        for s in tl.static_range(HC):
            t = tl.zeros([BLOCK_M], dtype=tl.float32)
            p = tl.zeros([BLOCK_M, BN], dtype=tl.float32)
            for jj in tl.static_range(SPS):
                js = s * SPS + jj
                t += tl.load(
                    ssq_ptr + (g * NUM_SLICES + js) * BLOCK_M + offs_m,
                    mask=mask_m,
                    other=0.0,
                    cache_modifier=".cg",
                )
                p += tl.load(
                    part_ptr + (js * BLOCK_M + offs_m[:, None]) * N_PAD + offs_n[None, :],
                    mask=mask_mk,
                    other=0.0,
                    cache_modifier=".cg",
                )
            r = tl.rsqrt(t / HIDDEN + EPS)
            # An overflowed sum of squares gives r = 0, which zeroes the stream in
            # stock (xn = out * 0). Match it instead of forming 0 * inf = NaN.
            tot += tl.where(r[:, None] == 0.0, 0.0, r[:, None] * p)
            if g == 0:
                tl.store(rrms_ptr + offs_m * HC + s, r, mask=mask_m)
        # The down GEMM output is BF16 in stock; SiLU reads the rounded value.
        low = tot.to(tl.bfloat16)
        z = low.to(tl.float32) / HC
        tl.store(
            u_ptr + offs_m[:, None] * RANK + offs_n[None, :],
            (z * tl.sigmoid(z)).to(tl.bfloat16),
            mask=mask_mk & (offs_n < RANK)[None, :],
        )
        if N_OUT > RANK:
            tl.store(
                inj_ptr + offs_m[:, None] * HC + (offs_n - RANK)[None, :],
                low,
                mask=mask_mk & ((offs_n >= RANK) & (offs_n < N_OUT))[None, :],
            )
        tl.atomic_xchg(cnt_ptr + g, 0, sem="relaxed", scope="gpu")


@triton.jit
def _fi_hc_stream(
    u,
    w,
    wn,
    x_ptr,
    rrms_ptr,
    offs_m,
    offs_d,
    mask_m,
    stride_x,
    S: tl.constexpr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
):
    gate = tl.dot(u, tl.trans(w))  # FP32 gate, as hc_up_gate_mix_small_m
    r = tl.load(rrms_ptr + offs_m * HC + S, mask=mask_m, other=0.0)
    x = tl.load(
        x_ptr + offs_m[:, None] * stride_x + (S * HIDDEN + offs_d)[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    y = x * r[:, None]
    y += y * wn[None, :]
    xn = y.to(tl.bfloat16).to(tl.float32)  # stock materializes xn in BF16
    return tl.sigmoid(gate) * xn


@triton.jit(do_not_specialize=["M"])
def _fi_hc_up_mix_kernel(
    u_ptr,
    wu_ptr,
    x_ptr,
    wn_ptr,
    rrms_ptr,
    y_ptr,
    M,
    stride_x,
    stride_y,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    W_SHARED: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    tl.static_assert(HC == 4)
    offs_d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_r = tl.arange(0, RANK)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # Static weights only before the PDL wait.
    w0 = tl.load(wu_ptr + (0 * HIDDEN + offs_d)[:, None] * RANK + offs_r[None, :])
    w1 = tl.load(wu_ptr + (1 * HIDDEN + offs_d)[:, None] * RANK + offs_r[None, :])
    w2 = tl.load(wu_ptr + (2 * HIDDEN + offs_d)[:, None] * RANK + offs_r[None, :])
    w3 = tl.load(wu_ptr + (3 * HIDDEN + offs_d)[:, None] * RANK + offs_r[None, :])
    if W_SHARED:
        n0 = tl.load(wn_ptr + offs_d).to(tl.float32)
        n1 = n0
        n2 = n0
        n3 = n0
    else:
        n0 = tl.load(wn_ptr + 0 * HIDDEN + offs_d).to(tl.float32)
        n1 = tl.load(wn_ptr + 1 * HIDDEN + offs_d).to(tl.float32)
        n2 = tl.load(wn_ptr + 2 * HIDDEN + offs_d).to(tl.float32)
        n3 = tl.load(wn_ptr + 3 * HIDDEN + offs_d).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()

    u = tl.load(
        u_ptr + offs_m[:, None] * RANK + offs_r[None, :], mask=mask_m[:, None], other=0.0
    )
    m0 = _fi_hc_stream(u, w0, n0, x_ptr, rrms_ptr, offs_m, offs_d, mask_m, stride_x, 0, HIDDEN, HC)
    m1 = _fi_hc_stream(u, w1, n1, x_ptr, rrms_ptr, offs_m, offs_d, mask_m, stride_x, 1, HIDDEN, HC)
    m2 = _fi_hc_stream(u, w2, n2, x_ptr, rrms_ptr, offs_m, offs_d, mask_m, stride_x, 2, HIDDEN, HC)
    m3 = _fi_hc_stream(u, w3, n3, x_ptr, rrms_ptr, offs_m, offs_d, mask_m, stride_x, 3, HIDDEN, HC)
    # Stream order ((((m0 + m1) + m2) + m3) / 4), as the stock small-M kernel.
    mixed = ((m0 + m1) + m2) + m3
    tl.store(
        y_ptr + offs_m[:, None] * stride_y + offs_d[None, :],
        (mixed * (1.0 / HC)).to(tl.bfloat16),
        mask=mask_m[:, None],
    )


def fi_hc_eligible_shape(num_tokens: int, hc: int, hidden: int, rank: int) -> bool:
    """Shape-only part of the dispatch predicate (also used by the CPU tests)."""
    return (
        1 <= num_tokens <= FI_HC_FUSE_MAX_M
        and hc == 4
        and 32 <= rank <= 512
        and rank & (rank - 1) == 0
        and hidden % KS == 0
        and hidden % BLOCK_D == 0
        and triton.cdiv(rank + hc, BN) <= COUNTER_SLOTS
    )


_PDL: dict[int, bool] = {}


def _use_pdl(device: torch.device) -> bool:
    index = device.index if device.index is not None else torch.cuda.current_device()
    enabled = _PDL.get(index)
    if enabled is None:
        enabled = (
            os.environ.get("FI_HC_FUSE_PDL", "1") != "0"
            and torch.cuda.get_device_capability(index)[0] >= 9
        )
        _PDL[index] = enabled
    return enabled


def fi_hc_fused_tensors(
    hidden_states: torch.Tensor,
    routed: torch.Tensor | None,
    shared: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    rank: int,
    hc: int,
    n_out: int,
    eps: float,
    counters: torch.Tensor,
    use_pdl: bool | None = None,
    dot: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Returns (multi-stream residual, block input, new injection logits or None,
    SiLU low-rank activations).

    `counters` is a zeroed int32 tensor with at least ceil(n_out / BN) slots,
    owned by the caller and not shared with a concurrently running launch.
    """
    num_tokens, width = hidden_states.shape
    hidden = width // hc
    if use_pdl is None:
        use_pdl = _use_pdl(hidden_states.device)
    num_slices = width // KS
    groups = triton.cdiv(n_out, BN)
    assert groups <= counters.numel() and counters.dtype == torch.int32
    has_block = routed is not None
    device = hidden_states.device
    f32 = torch.float32
    out = hidden_states.new_empty((num_tokens, width)) if has_block else hidden_states
    lowrank = hidden_states.new_empty((num_tokens, rank))
    new_injection = hidden_states.new_empty((num_tokens, hc)) if n_out > rank else None
    rrms = torch.empty((BLOCK_M, hc), dtype=f32, device=device)
    partial = torch.empty((num_slices, BLOCK_M, groups * BN), dtype=f32, device=device)
    ssq = torch.empty((groups, num_slices, BLOCK_M), dtype=f32, device=device)
    dummy = hidden_states
    _fi_hc_down_kernel[(num_slices, groups)](
        hidden_states,
        routed if has_block else dummy,
        shared if shared is not None else dummy,
        shared_gate if shared_gate is not None else dummy,
        injection if injection is not None else dummy,
        norm_weight,
        w_down,
        out,
        lowrank,
        new_injection if new_injection is not None else lowrank,
        rrms,
        partial,
        ssq,
        counters,
        num_tokens,
        hidden_states.stride(0),
        routed.stride(0) if has_block else 0,
        shared.stride(0) if shared is not None else 0,
        injection.stride(0) if injection is not None else 0,
        out.stride(0),
        HIDDEN=hidden,
        HC=hc,
        RANK=rank,
        N_OUT=n_out,
        NUM_GROUPS=groups,
        KS=KS,
        BN=BN,
        BLOCK_M=BLOCK_M,
        HAS_BLOCK=has_block,
        HAS_SHARED=shared is not None,
        HAS_PINJ=injection is not None,
        W_SHARED=norm_weight.numel() == hidden,
        EPS=eps,
        DOT_IEEE=(dot or FI_HC_FUSE_DOT) == "ieee",
        launch_pdl=use_pdl,
        num_warps=8,
    )
    block_input = hidden_states.new_empty((num_tokens, hidden))
    _fi_hc_up_mix_kernel[(hidden // BLOCK_D,)](
        lowrank,
        w_up,
        out,
        norm_weight,
        rrms,
        block_input,
        num_tokens,
        out.stride(0),
        block_input.stride(0),
        HIDDEN=hidden,
        HC=hc,
        RANK=rank,
        BLOCK_D=BLOCK_D,
        BLOCK_M=BLOCK_M,
        W_SHARED=norm_weight.numel() == hidden,
        launch_pdl=use_pdl,
        num_warps=4,
    )
    return out, block_input, new_injection, lowrank


def _ok2d(t: torch.Tensor, rows: int, cols: int, bf16: bool) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dim() == 2
        and tuple(t.shape) == (rows, cols)
        and t.stride(1) == 1
        and (t.dtype == torch.bfloat16 if bf16 else t.dtype.is_floating_point)
    )


def _down_linear(module):
    if module.use_combine:
        return module.input_mix_weight_down_block_inject, module.hc_lowrank + module.hc_count
    return module.input_mix_weight_down, module.hc_lowrank


def _static_ok(module) -> bool:
    try:
        hc, hidden, rank = module.hc_count, module.hidden_size, module.hc_lowrank
        if not fi_hc_eligible_shape(1, hc, hidden, rank):
            return False
        down, n_out = _down_linear(module)
        up = module.input_mix_weight_up
        try:
            from vllm.model_executor.layers.linear import (
                MergedColumnParallelLinear,
                ReplicatedLinear,
            )
        except ImportError:
            plain = True
        else:
            # LoRA wraps these modules; its delta must not be skipped.
            down_cls = MergedColumnParallelLinear if module.use_combine else ReplicatedLinear
            plain = isinstance(up, ReplicatedLinear) and isinstance(down, down_cls)
        wd, wu, wn = down.weight, up.weight, module.hc_norm.weight
        width = hc * hidden
        return bool(
            plain
            and all(
                isinstance(t, torch.Tensor)
                and t.is_cuda
                and t.is_contiguous()
                and t.dtype == torch.bfloat16
                for t in (wd, wu, wn)
            )
            and wd.dim() == 2
            and wd.shape[1] == width
            and wd.shape[0] >= n_out
            and tuple(wu.shape) == (width, rank)
            and wn.numel() in (hidden, width)
            and torch.cuda.get_device_capability(wd.device) >= (8, 0)
        )
    except (AttributeError, RuntimeError):
        return False


def _strict_vllm_bi() -> bool:
    try:
        import vllm.envs as envs

        return bool(envs.VLLM_BATCH_INVARIANT)
    except (ImportError, AttributeError):
        return os.environ.get("VLLM_BATCH_INVARIANT", "0") not in ("", "0")


def fi_hc_fuse_supported(module, hidden_states, block_output, injection) -> bool:
    if not FI_HC_FUSE:
        return False
    if _strict_vllm_bi():
        # Stock selects its own batch-invariant HC kernels in this mode.
        return False
    if not _ok2d(hidden_states, hidden_states.shape[0], hidden_states.shape[-1], True):
        return False
    num_tokens = hidden_states.shape[0]
    if not 1 <= num_tokens <= FI_HC_FUSE_MAX_M:
        return False
    static = module.__dict__.get("_fi_hc_fuse_static")
    if static is None:
        static = module.__dict__["_fi_hc_fuse_static"] = _static_ok(module)
    hc, hidden = module.hc_count, module.hidden_size
    if not static or hidden_states.shape[1] != hc * hidden:
        return False
    if injection is not None and (
        block_output is None or not _ok2d(injection, num_tokens, hc, False)
    ):
        return False
    if block_output is None:
        return True
    if isinstance(block_output, torch.Tensor):
        return _ok2d(block_output, num_tokens, hidden, False)
    routed = getattr(block_output, "routed", None)
    shared = getattr(block_output, "shared", None)
    gate = getattr(block_output, "shared_gate", None)
    return (
        _ok2d(routed, num_tokens, hidden, False)
        and _ok2d(shared, num_tokens, hidden, False)
        and isinstance(gate, torch.Tensor)
        and gate.is_cuda
        and tuple(gate.shape) == (num_tokens, 1)
        and gate.is_contiguous()
        and gate.dtype.is_floating_point
    )


# Arrival counters. A launch's counters must never be shared with a launch that
# can overlap it. Eager launches on one stream are serialized, so each module gets
# one counter array per (device, stream). Every captured graph gets its own arena,
# allocated (and zeroed by one captured memset) at its first HC call and kept alive
# for the life of the process, so different graphs never share counters even if
# they are replayed concurrently. Replays of one graph exec are serialized by CUDA.
# The last CTA of each group resets its counter, so no per-call memset is needed.
ARENA_MODULES = 128
_ARENAS: dict = {}
_CAPTURE_ID_WARNED = False


def _capture_id(stream: torch.cuda.Stream) -> int | None:
    handle = stream.cuda_stream
    try:
        from cuda.bindings import runtime as cudart

        for arg in (handle, cudart.cudaStream_t(handle)):
            try:
                result = cudart.cudaStreamGetCaptureInfo(arg)
            except TypeError:
                continue
            if result[0] == cudart.cudaError_t.cudaSuccess:
                return int(result[2])
    except Exception:  # noqa: BLE001
        pass
    try:
        from cuda.bindings import driver

        result = driver.cuStreamGetCaptureInfo(driver.CUstream(handle))
        if result[0] == driver.CUresult.CUDA_SUCCESS:
            return int(result[2])
    except Exception:  # noqa: BLE001
        pass
    return None


def _counters(module, device: torch.device) -> torch.Tensor:
    global _CAPTURE_ID_WARNED
    stream = torch.cuda.current_stream(device)
    if not torch.cuda.is_current_stream_capturing():
        cache = module.__dict__.setdefault("_fi_hc_fuse_counters", {})
        key = (device.index, stream.cuda_stream)
        counters = cache.get(key)
        if counters is None:
            counters = torch.zeros(COUNTER_SLOTS, dtype=torch.int32, device=device)
            cache[key] = counters
        return counters
    capture = _capture_id(stream)
    if capture is None:
        # Correct but one memset node per HC call: the graph owns these counters.
        if not _CAPTURE_ID_WARNED:
            _CAPTURE_ID_WARNED = True
            logger.warning("FI_HC_FUSE: no capture id (cuda-python); per-call counters")
        return torch.zeros(COUNTER_SLOTS, dtype=torch.int32, device=device)
    arena = _ARENAS.setdefault((device.index, capture), {"chunks": [], "slots": {}})
    counters = arena["slots"].get(id(module))
    if counters is None:
        used = len(arena["slots"]) % ARENA_MODULES
        if used == 0:
            arena["chunks"].append(
                torch.zeros(ARENA_MODULES * COUNTER_SLOTS, dtype=torch.int32, device=device)
            )
        counters = arena["chunks"][-1][used * COUNTER_SLOTS : (used + 1) * COUNTER_SLOTS]
        arena["slots"][id(module)] = counters
    return counters


_LOGGED = False


def fi_hc_fuse(module, hidden_states, block_output, injection):
    """Drop-in for GatedResidual.mix / combine_and_mix when supported."""
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info(
            "FI_HC_FUSE active: two-launch HC for 1..%d rows (PDL=%s)",
            FI_HC_FUSE_MAX_M,
            _use_pdl(hidden_states.device),
        )
    down, n_out = _down_linear(module)
    if block_output is None or isinstance(block_output, torch.Tensor):
        routed, shared, gate = block_output, None, None
    else:
        routed = block_output.routed
        shared = block_output.shared
        gate = block_output.shared_gate
    out, block_input, new_injection, _ = fi_hc_fused_tensors(
        hidden_states,
        routed,
        shared,
        gate,
        injection,
        module.hc_norm.weight,
        down.weight,
        module.input_mix_weight_up.weight,
        rank=module.hc_lowrank,
        hc=module.hc_count,
        n_out=n_out,
        eps=module.config.rms_norm_eps,
        counters=_counters(module, hidden_states.device),
    )
    return out, block_input, new_injection


__all__ = [
    "FI_HC_FUSE",
    "fi_hc_eligible_shape",
    "fi_hc_fuse",
    "fi_hc_fuse_supported",
    "fi_hc_fused_tensors",
]
'''

EDITS = (
    (
        "import the FI_HC_FUSE dispatch",
        "from .ops.hc import (\n    SM100_DOWN_MIN_M,\n",
        "from .ops.fi_hc_fuse import (  # fastinfer FI_HC_FUSE\n"
        "    FI_HC_FUSE,\n"
        "    fi_hc_fuse,\n"
        "    fi_hc_fuse_supported,\n"
        ")\n"
        "from .ops.hc import (\n    SM100_DOWN_MIN_M,\n",
    ),
    (
        "route mix() for 1..8 rows to the two-launch HC",
        "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:\n"
        "        xn = grouped_gemma_rmsnorm(\n",
        "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:\n"
        "        if FI_HC_FUSE and fi_hc_fuse_supported(self, hidden_states, None, None):\n"
        "            return fi_hc_fuse(self, hidden_states, None, None)\n"
        "        xn = grouped_gemma_rmsnorm(\n",
    ),
    (
        "route combine_and_mix() for 1..8 rows to the two-launch HC",
        "        to every stream with unit weight.\n"
        '        """\n'
        "        hidden_states, xn = hc_combine_norm(\n",
        "        to every stream with unit weight.\n"
        '        """\n'
        "        if FI_HC_FUSE and fi_hc_fuse_supported(\n"
        "            self, hidden_states, prev_block_output, prev_injection\n"
        "        ):\n"
        "            return fi_hc_fuse(\n"
        "                self, hidden_states, prev_block_output, prev_injection\n"
        "            )\n"
        "        hidden_states, xn = hc_combine_norm(\n",
    ),
)


def patched_hyper(path, source):
    """Return the patched hyperconnection.py source; raise on any missing anchor."""
    marked = MARKER in source.splitlines()
    if marked and source.splitlines().count(MARKER) != 1:
        raise ValueError(f"{path}: expected exactly one {MARKER!r} line")
    if not marked and ("fi_hc_fuse" in source or "FI_HC_FUSE" in source):
        # The original import anchor is a suffix of its replacement, so a partial
        # edit would otherwise pass validation and be duplicated.
        raise ValueError(f"{path}: FI_HC_FUSE fragments without {MARKER!r}; restore the pinned file")
    for label, before, after in EDITS:
        anchor = after if marked else before
        found = source.count(anchor)
        if found != 1:
            state = "patched" if marked else "original"
            raise ValueError(f"{path}: {state} anchor for '{label}' matched {found} times (expected 1)")
    if marked:
        fragments = {"from .ops.fi_hc_fuse import": 1, "return fi_hc_fuse(": 2, "fi_hc_fuse_supported(": 2}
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


def write_atomic(path, data, mode):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.fi-hcf-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(mode))
            stream.write(data)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(root):
    hyper = root / HYPER
    module = root / MODULE
    if not module.parent.is_dir():
        raise ValueError(f"{module.parent}: missing Qwen4 NVIDIA ops package")
    original = hyper.read_text(encoding="utf-8")
    updated = patched_hyper(hyper, original)
    # Validate both files before writing either.
    compile(updated, str(hyper), "exec")
    compile(MODULE_SOURCE, str(module), "exec")
    module_current = module.is_file() and module.read_text(encoding="utf-8") == MODULE_SOURCE
    if updated == original and module_current:
        print(f"Already patched {hyper} and {module}")
        return
    mode = hyper.stat().st_mode
    # Module first, so a marked hyperconnection.py never imports a missing file.
    if not module_current:
        write_atomic(module, MODULE_SOURCE.encode("utf-8"), mode)
        print(f"Wrote {module}")
    if updated != original:
        write_atomic(hyper, updated.encode("utf-8"), mode)
        for label, _, _ in EDITS:
            print(f"Patched {hyper}: {label}")
    else:
        print(f"Already patched {hyper}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, help="vLLM package directory (defaults to installed package)")
    root = parser.parse_args().root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise ValueError("vLLM package not found; use the VM venv's Python")
        root = Path(spec.origin).resolve().parent
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        print(f"FI_HC_FUSE patch failed: {error}", file=sys.stderr)
        sys.exit(1)
