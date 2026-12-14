#!/usr/bin/env python3
"""Tests for FI_MOE_ROUTE_FI (vm/patch_vllm_moe_route_fi.py + engine/kernels/fi_route.cu).

CPU (always; no GPU needed):
  1. Route math: a lane-faithful emulator of fi_route.cu phase 2 (redux top-k, union by ballot rank) against an
     independent torch reimplementation of stock vLLM topkGating (stable sort selection, serial union), bitwise,
     at M=1..8 on random, tied, NaN, +-Inf, saturated, subnormal and padded rows, renormalize on and off.
  2. GEMV math: emulator of phase 1 (dot8 FP32 FMA chain + XOR-tree warp sum + BF16 RNE), batch invariance, and an
     informational estimate of how often these logits / routes differ from a differently ordered FP32 GEMM.
  3. Mutation kills on the emulator.
  4. Patch mechanics on the real 32f238dfd sources: anchors, idempotency, every single-edit revert refused,
     missing prerequisite refused, rollback of a failed multi-file install.
  5. The FI expert predicate used by the route agrees with the installed _fi_moe_maybe_forward dispatch.
  6. Patched control flow and runtime guard truth table on CPU fakes.
GPU gate (--gpu-only; strict: fails without CUDA, vLLM's topk_softmax, the fi_kernels_v2 cubin in FI_MOE_CUBIN):
  - kernel suite: fused / topk kernels vs the CPU emulator and vLLM's topk_softmax, every check named;
  - installed path (two subprocesses, fused and topk): the INSTALLED patched MoERunner, Qwen4 block (real aux
    stream) and FI forward_native, eager and under two CUDA graphs per width replayed in reverse and concurrently;
  - --mutants: each fi_route.cu source mutant must fail its own named check.
--compose: every vm/patch_vllm_*.py in sorted order on a scratch `git archive` of vLLM 32f238dfd, twice.

Usage: python vm/test_moe_route_fi.py [--compose]                         (CPU)
       FI_MOE_CUBIN=<fi_kernels_v2 cubin> python test_moe_route_fi.py --gpu-only --cubin <fi_route cubin> --mutants
"""

import argparse
import ast
import contextlib
import ctypes
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
VM_DIR = Path(__file__).resolve().parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_moe_fi as moe_fi  # noqa: E402
import patch_vllm_moe_route_fi as rfi  # noqa: E402

E, H, TOPK, MAXM = 256, 2048, 8, 8
BF16, FP32 = torch.bfloat16, torch.float32
REPO = ROOT / "ref_repos" / "vllm"
TREE = [16, 8, 4, 2, 1]
LANE = torch.arange(32)


# ----------------------------------------------------------------------------------------------------------------
# Emulators and references
# ----------------------------------------------------------------------------------------------------------------
def f32(v) -> torch.Tensor:
    return torch.tensor(v, dtype=FP32)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32 if t.dtype == FP32 else torch.int16)


def check_bits(label: str, a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, f"{label}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    if a.dtype in (FP32, BF16):
        a, b = bits(a), bits(b)
    if not torch.equal(a.cpu(), b.cpu()):
        n = int((a.cpu() != b.cpu()).sum())
        raise AssertionError(f"{label}: {n}/{a.numel()} elements differ bitwise")


def emu_gemv(W: torch.Tensor, X: torch.Tensor, *, chunk_order=range(8)) -> torch.Tensor:
    """fi_route.cu phase 1: lane l owns uint4 c*32+l; dot8 FMA chain in element order; XOR-tree warp sum.

    bf16*bf16 is exact in FP32, so __fmaf_rn(w, x, s) == fp32(s + w*x). Returns FP32 [M, R] (lane 0's value).
    """
    R, M = W.shape[0], X.shape[0]
    Wr = W.float().reshape(R, 8, 32, 8)
    Xr = X.float().reshape(M, 8, 32, 8)
    s = torch.zeros(M, R, 32, dtype=FP32)
    for c in chunk_order:
        for j in range(8):
            s = s + Wr[None, :, c, :, j] * Xr[:, None, c, :, j]
    for o in TREE:
        s = s + s[..., LANE ^ o]
    return s[..., 0]


def _softmax_lanes(row: torch.Tensor, *, seq_sum: bool = False, clamp: bool = True) -> torch.Tensor:
    """topkGating softmax on one BF16 row; lane l owns experts 8l..8l+7. Returns FP32 [256] after the clamp."""
    v = row.float().reshape(32, 8)
    m = v[:, 0].clone()
    for ii in range(1, 8):
        m = torch.fmax(m, v[:, ii])
    for o in TREE:
        m = torch.fmax(m, m[LANE ^ o])
    e = torch.exp(v - m[:, None])
    if seq_sum:  # mutant: one sequential sum over the 256 experts
        tot = f32(0.0)
        for val in e.reshape(-1):
            tot = tot + val
        s = tot.expand(32).clone()
    else:
        s = torch.zeros(32, dtype=FP32)
        for ii in range(8):
            s = s + e[:, ii]
        for o in TREE:
            s = s + s[LANE ^ o]
    rcp = f32(1.0) / s[0]
    p = e * rcp
    if clamp:
        p = torch.where(torch.isnan(p) | torch.isinf(p), torch.zeros_like(p), p)
    return p.reshape(-1)


def emu_route_kernel(logits: torch.Tensor, renorm: bool, is_padding=None, mut: frozenset = frozenset()):
    """fi_route.cu phase 2 (route_row + build_union), lane by lane. Returns ids, weights, experts, masks, count."""
    M = logits.shape[0]
    ids = torch.empty(M, TOPK, dtype=torch.int32)
    wts = torch.empty(M, TOPK, dtype=FP32)
    for m in range(M):
        p = _softmax_lanes(logits[m], seq_sum="seq_sum" in mut, clamp="no_nan_clamp" not in mut).reshape(32, 8)
        keys = (p.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF) + 1
        score_l, exp_l, ssum = [], [], f32(0.0)

        def scan(lane):
            ks = keys[lane].tolist()
            best, slot = ks[0], 0
            for s in range(1, 8):
                if ks[s] > best or ("tie_high" in mut and ks[s] == best):
                    best, slot = ks[s], s
            return best, slot

        best = [scan(lane) for lane in range(32)]
        for _ in range(TOPK):
            mk = max(b[0] for b in best)
            holders = [lane * 8 + best[lane][1] for lane in range(32) if best[lane][0] == mk]
            ex = max(holders) if "tie_high" in mut else min(holders)
            score = torch.tensor([mk - 1], dtype=torch.int64).to(torch.int32).view(FP32)[0]
            score_l.append(score)
            exp_l.append(ex)
            lane = ex // 8
            keys[lane, ex % 8] = 0
            best[lane] = scan(lane)
        order = range(TOPK - 1, -1, -1) if "sum_reverse" in mut else range(TOPK)
        for k in order:
            ssum = ssum + score_l[k]
        scale = f32(1.0)
        if renorm and "no_renorm" not in mut:
            denom = ssum if float(ssum) > 0.0 else f32(1.0)
            scale = scale / denom
        pad = is_padding is not None and bool(is_padding[m]) and "ignore_padding" not in mut
        for k in range(TOPK):
            if "renorm_div" in mut and renorm:
                denom = ssum if float(ssum) > 0.0 else f32(1.0)
                wts[m, k] = score_l[k] / denom
            else:
                wts[m, k] = score_l[k] * scale
            ids[m, k] = -1 if pad else exp_l[k]
    ex, mk, cnt = emu_union_kernel(ids, mut)
    return ids, wts, ex, mk, cnt


def emu_union_kernel(ids: torch.Tensor, mut: frozenset = frozenset()):
    """build_union: threads t < 64 test first appearance, OR row bits, rank by ballot popcount."""
    sel = ids.reshape(-1).tolist()
    n = len(sel)
    if "union_drop_last_row" in mut:
        n = max(n - TOPK, TOPK) if n > TOPK else n
    first = [False] * 64
    masks = [0] * 64
    for t in range(min(n, 64)):
        e = sel[t]
        valid = (0 <= e < E) or ("union_no_skip" in mut and t < n)
        if not valid:
            continue
        first[t] = True
        for j in range(n):
            if sel[j] == e:
                if j < t:
                    first[t] = False
                masks[t] |= 1 << (j // TOPK)
    experts, out_masks = [], []
    for t in range(64):
        if first[t]:
            experts.append(sel[t])
            out_masks.append(masks[t])
    if "union_sorted" in mut:
        pairs = sorted(zip(experts, out_masks))
        experts, out_masks = [p[0] for p in pairs], [p[1] for p in pairs]
    return experts, out_masks, len(experts)


def stock_route_ref(logits: torch.Tensor, renorm: bool, is_padding=None):
    """Independent torch reimplementation of vLLM topk_softmax (topkGating FULL_WARP path, routed_scaling 1.0)."""
    M = logits.shape[0]
    v = logits.float().reshape(M, 32, 8)
    vmax = torch.where(torch.isnan(v), torch.full_like(v, float("-inf")), v).amax(dim=(1, 2))  # fmaxf skips NaN
    e = torch.exp(v - vmax[:, None, None])
    s = e[:, :, 0].clone()
    for ii in range(1, 8):
        s = s + e[:, :, ii]
    for o in TREE:
        s = s + s[:, LANE ^ o]
    p = e * (f32(1.0) / s[:, :1])[:, :, None]
    p = torch.where(torch.isnan(p) | torch.isinf(p), torch.zeros_like(p), p).reshape(M, E)
    vals, idx = torch.sort(p, dim=1, descending=True, stable=True)  # ties: lowest expert first
    vals, idx = vals[:, :TOPK].contiguous(), idx[:, :TOPK].to(torch.int32).contiguous()
    w = torch.empty(M, TOPK, dtype=FP32)
    for m in range(M):
        ssum = f32(0.0)
        for k in range(TOPK):
            ssum = ssum + vals[m, k]
        rcp = f32(1.0) / (ssum if float(ssum) > 0.0 else f32(1.0))
        w[m] = vals[m] * rcp if renorm else vals[m]
        if is_padding is not None and bool(is_padding[m]):
            idx[m] = -1
    return idx, w


def union_ref(ids: torch.Tensor):
    """moe_union_from_ids_v2's serial loop."""
    pos, experts, masks = {}, [], []
    for m in range(ids.shape[0]):
        for k in range(TOPK):
            e = int(ids[m, k])
            if e < 0 or e >= E:
                continue
            if e not in pos:
                pos[e] = len(experts)
                experts.append(e)
                masks.append(1 << m)
            else:
                masks[pos[e]] |= 1 << m
    return experts, masks, len(experts)


def crafted_logits(gen: torch.Generator) -> dict:
    """Rows that stress tie-breaking, the NaN/Inf clamp, saturation and the renorm guard. Each is [M, 256] bf16."""
    def rnd(M, scale=2.0):
        return (torch.randn(M, E, generator=gen) * scale).to(BF16)

    rows = {}
    t = rnd(8, 0.5)
    for m in range(8):  # 10 equal maxima spread over lanes: top-8 = 8 lowest of them
        tie = torch.tensor([3, 17, 40, 41, 77, 128, 129, 200, 201, 255]) + m
        t[m, tie.clamp(max=255)] = 4.0
    rows["ties_across_lanes"] = t
    t = rnd(8, 0.5)
    for m in range(8):  # 9th/8th boundary tie inside one lane and across lanes
        t[m, 8 * m: 8 * m + 8] = 3.0
        t[m, (8 * m + 100) % 256] = 3.0
    rows["boundary_tie"] = t
    rows["all_equal"] = torch.zeros(8, E, dtype=BF16)
    t = rnd(8)
    t[0, 5] = float("nan")
    t[2, :] = float("nan")
    t[3, 77] = float("inf")
    t[4, 1] = float("-inf")
    t[5, :] = float("-inf")
    t[6, 9] = float("-inf")
    t[6, 10] = float("inf")
    rows["nan_inf"] = t
    t = rnd(8, 30.0)  # saturated: one-hot softmax, many exact zeros and subnormals
    t[1, 100] = 3.0e38
    rows["saturated"] = t
    t = rnd(8, 1.0)
    t[:, ::2] = t[:, 1::2]  # duplicated values inside a lane
    rows["pair_ties"] = t
    for i in range(6):
        rows[f"random_{i}"] = rnd(8, [0.3, 1.0, 2.0, 4.0, 8.0, 0.05][i])
    return rows


# ----------------------------------------------------------------------------------------------------------------
# 1-3. CPU math
# ----------------------------------------------------------------------------------------------------------------
def _route_equal(lg, renorm, pad, mut=frozenset()):
    ids, w, ex, mk, cnt = emu_route_kernel(lg, renorm, pad, mut)
    rids, rw = stock_route_ref(lg, renorm, pad)
    ok = torch.equal(ids, rids) and torch.equal(bits(w), bits(rw))
    uref = union_ref(rids)
    ok_u = (ex, mk, cnt) == uref
    return ok, ok_u


def test_cpu_route_math() -> None:
    gen = torch.Generator().manual_seed(20261211)
    cases = crafted_logits(gen)
    n_rows = 0
    for label, lg8 in cases.items():
        for M in (1, 3, 8):
            lg = lg8[:M]
            for renorm in (True, False):
                for pad in (None, torch.tensor([m % 3 == 1 for m in range(M)])):
                    ok, ok_u = _route_equal(lg, renorm, pad)
                    assert ok, f"route {label} M={M} renorm={renorm} pad={pad is not None}: ids/weights differ"
                    assert ok_u, f"union {label} M={M} renorm={renorm}: differs from the serial loop"
                    n_rows += M
    # Spot checks of stock semantics on the crafted rows.
    ids, w = stock_route_ref(cases["all_equal"][:1], True)
    assert ids[0].tolist() == list(range(8)) and torch.all(w == 0.125), (ids, w)
    ids, w = stock_route_ref(cases["nan_inf"], True)
    for m in (0, 2, 3, 5, 6):  # any NaN / +Inf (or all -Inf) row -> experts 0..7 with weight 0
        assert ids[m].tolist() == list(range(8)) and torch.all(w[m] == 0), (m, ids[m], w[m])
    tie = torch.tensor([3, 17, 40, 41, 77, 128, 129, 200])
    ids, _ = stock_route_ref(cases["ties_across_lanes"][:1], True)
    assert ids[0].tolist() == tie.tolist(), ids[0]
    print(f"PASS: route emulator == stock topk_softmax reimplementation, bitwise ({n_rows} rows incl. ties/NaN/Inf/pad)")


def test_cpu_gemv_math() -> None:
    gen = torch.Generator().manual_seed(7)
    W = (torch.randn(E + 1, H, generator=gen) * 0.02).to(BF16)
    X = torch.randn(MAXM, H, generator=gen).to(BF16)
    y8 = emu_gemv(W, X)
    for m in range(MAXM):  # batch invariance: a row's dots do not depend on M
        check_bits(f"gemv row {m} M=8 vs M=1", y8[m], emu_gemv(W, X[m:m + 1])[0])
    lg_fi = y8[:, :E].to(BF16)
    ideal = (X.double() @ W.double().T)[:, :E].to(BF16)  # a differently ordered (exact) GEMM, rounded once
    other = (X.float() @ W.float().T)[:, :E].to(BF16)    # torch's own FP32 order
    d_ideal = int((bits(lg_fi) != bits(ideal)).sum())
    d_other = int((bits(lg_fi) != bits(other)).sum())
    # Routing divergence estimate over many tokens (informational: fi-vs-stock is not bit-exact by design).
    Xb = torch.randn(512, H, generator=gen).to(BF16)
    lf = emu_gemv(W[:E], Xb)[:, :E].to(BF16)
    lo = (Xb.double() @ W[:E].double().T).to(BF16)
    i1, w1 = stock_route_ref(lf, True)
    i2, w2 = stock_route_ref(lo, True)
    rows_ids = int((i1 != i2).any(dim=1).sum())
    rows_w = int((bits(w1) != bits(w2)).any(dim=1).sum())
    print(f"INFO: fi logits vs exact-then-BF16 GEMM: {d_ideal}/{lg_fi.numel()} BF16 logits differ; "
          f"vs torch FP32 order: {d_other}/{lg_fi.numel()}")
    print(f"INFO: over 512 tokens, fi logits change top-8 ids in {rows_ids} rows and weights in {rows_w} rows "
          f"(vs exact GEMM). fi-vs-stock exactness is therefore NOT claimed for mode=fused.")
    print("PASS: GEMV emulator batch-invariant (M=8 rows == M=1)")


MUTANTS = {  # mutant: (crafted case or None for 64 random rows, use a padding mask)
    "tie_high": ("ties_across_lanes", False),
    "no_renorm": ("random_1", False),
    "renorm_div": (None, False),
    "sum_reverse": (None, False),
    "seq_sum": (None, False),
    "no_nan_clamp": ("nan_inf", False),
    "ignore_padding": ("random_2", True),
    "union_sorted": ("random_3", False),
    "union_drop_last_row": ("random_0", False),
    "union_no_skip": ("random_2", True),
}


def test_cpu_mutations() -> None:
    gen = torch.Generator().manual_seed(99)
    cases = crafted_logits(gen)
    big = (torch.randn(64, E, generator=gen) * 2.0).to(BF16)
    pad = torch.tensor([m % 2 == 1 for m in range(8)])
    killed = []
    for mut, (label, use_pad) in MUTANTS.items():
        dead = False
        sets = [cases[label]] if label else [big[i:i + 8] for i in range(0, 64, 8)]
        for lg in sets:
            ok, ok_u = _route_equal(lg, True, pad if use_pad else None, frozenset([mut]))
            if not (ok and ok_u):
                dead = True
                break
        assert dead, f"CPU mutant {mut} survived"
        killed.append(mut)
    print(f"PASS: CPU mutants killed {len(killed)}/{len(MUTANTS)}: {', '.join(killed)}")


# ----------------------------------------------------------------------------------------------------------------
# 4. Patch mechanics on the real sources
# ----------------------------------------------------------------------------------------------------------------
def _git_show(rel: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:vllm/{rel}"], check=True,
                          capture_output=True, text=True).stdout


def real_sources(with_moe_fi: bool = True):
    try:
        src = {rel: _git_show(rel) for rel in rfi.FILES}
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: real vLLM sources unavailable ({exc!r})")
        return None
    if with_moe_fi:
        src[rfi.UNQ] = moe_fi.patch_source(src[rfi.UNQ], rfi.UNQ)[0]
    return src


def _expect_raise(label, fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError")


def test_real_source_patch() -> None:
    src = real_sources(with_moe_fi=False)
    if src is None:
        return
    _expect_raise("without moe_fi", lambda: rfi.patch_sources(src))
    src = real_sources()
    up, changed, changes = rfi.patch_sources(src)
    assert changed and len(changes) == 11, changes
    for rel in rfi.FILES:
        compile(up[rel], rel, "exec")
        assert up[rel].splitlines().count(rfi.MARKER) == 1
    again, changed2, _ = rfi.patch_sources(up)
    assert not changed2 and again == up
    # Placement: the gate replacement sits in the non-FSE branch of _forward_impl, the take in the modular branch.
    tree = ast.parse(up[rfi.RUNNER])
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoERunner")
    fns = {n.name: ast.unparse(n) for n in cls.body if isinstance(n, ast.FunctionDef)}
    fwd = fns["_forward_impl"]
    assert "self._combined_gate_weight" in fwd and fwd.index("_fi_route_try(self, hidden_states)") > fwd.index(
        "self._combined_gate_weight")
    assert fwd.index("_fi_route_try(self") < fwd.index("self._maybe_dispatch(")
    aq = fns["_apply_quant_method"]
    assert aq.count("self.router.select_experts(") == 2  # DP-padding branch untouched + modular fallback
    assert aq.index("_fi_route_take(self, router_logits, hidden_states)") < aq.index("forward_modular(")
    assert aq.index("topk_indices_dtype=torch.int32") < aq.index("_fi_route_take(")
    unq = up[rfi.UNQ]
    assert unq.index("def _fi_route_prebuilt_union(") < unq.index("def _fi_moe_run_kernels(")
    assert "    if _fi_pre is None:\n        cubin._call(\n            cubin.fn_union," in unq
    assert "_fi_moe_post_load(self, layer)\n        _fi_route_post_load(layer)\n" in unq
    # Mixed / corrupted states refuse loudly.
    mixed = dict(up)
    mixed[rfi.MODEL] = src[rfi.MODEL]
    _expect_raise("mixed files", lambda: rfi.patch_sources(mixed))
    bad = dict(src)
    bad[rfi.RUNNER] = src[rfi.RUNNER] + "\n" + rfi.MARKER + "\n"
    _expect_raise("marker only", lambda: rfi.patch_sources(bad))
    bad = dict(up)
    bad[rfi.UNQ] = up[rfi.UNQ].replace(rfi.MARKER, "")
    _expect_raise("runtime without marker", lambda: rfi.patch_sources(bad))
    for rel, anchor in ((rfi.RUNNER, rfi.RUNNER_GATE_OLD), (rfi.MODEL, rfi.MODEL_RET_OLD),
                        (rfi.UNQ, rfi.UNQ_UNION_OLD)):
        bad = dict(src)
        bad[rel] = src[rel].replace(anchor, anchor.replace("(", "( ", 1), 1)
        _expect_raise(f"missing anchor in {rel}", lambda b=bad: rfi.patch_sources(b))
    bad = dict(src)
    bad[rfi.RUNNER] = src[rfi.RUNNER] + "\n#" + rfi.RUNNER_GATE_OLD
    _expect_raise("duplicated anchor", lambda: rfi.patch_sources(bad))
    # Re-apply validates every installed edit, not just the marker: revert each edit alone and expect a refusal.
    reverts = [(rfi.RUNNER, rfi.RUNNER_GATE_NEW, rfi.RUNNER_GATE_OLD),
               (rfi.RUNNER, rfi.RUNNER_SELECT_NEW, rfi.RUNNER_SELECT_OLD),
               (rfi.RUNNER, rfi.RUNNER_RUNTIME, ""),
               (rfi.MODEL, rfi.MODEL_IMPORT, ""),
               (rfi.MODEL, rfi.MODEL_SKIP_NEW, rfi.MODEL_SKIP_OLD),
               (rfi.MODEL, rfi.MODEL_REQ_NEW, rfi.MODEL_REQ_OLD),
               (rfi.MODEL, rfi.MODEL_RET_NEW, rfi.MODEL_RET_OLD),
               (rfi.UNQ, rfi.UNQ_RUNTIME, ""),
               (rfi.UNQ, rfi.UNQ_ALLOC_NEW, rfi.UNQ_ALLOC_OLD),
               (rfi.UNQ, rfi.UNQ_UNION_NEW, rfi.UNQ_UNION_OLD),
               (rfi.UNQ, rfi.UNQ_HOOK_NEW, rfi.UNQ_HOOK_OLD),
               (rfi.UNQ, rfi.MOE_FI_MARKER + "\n", "\n"),
               (rfi.UNQ, "_fi_out = _fi_moe_maybe_forward(", "_fi_out = None and _fi_moe_maybe_forward(")]
    for i, (rel, new, old) in enumerate(reverts):
        bad = dict(up)
        assert bad[rel].count(new) == 1, (i, rel)
        bad[rel] = bad[rel].replace(new, old, 1)
        _expect_raise(f"reverted edit {i} in {rel}", lambda b=bad: rfi.patch_sources(b))
    bad = dict(up)
    bad[rfi.RUNNER] = bad[rfi.RUNNER].replace(rfi.RUNNER_GATE_NEW, rfi.RUNNER_GATE_NEW * 2, 1)
    _expect_raise("duplicated installed edit", lambda: rfi.patch_sources(bad))
    _install_rollback(src)
    print("PASS: real 32f238dfd patch: 11 anchors, placement, idempotent, mixed/missing/duplicate refusal, "
          f"{len(reverts)} single-edit reverts refused, rollback on a failed rename")


def _install_rollback(src) -> None:
    """install() must leave the tree untouched if the third rename fails."""
    with tempfile.TemporaryDirectory(prefix="fi-route-rb-") as tmp:
        root = Path(tmp)
        for rel in rfi.FILES:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(src[rel])
        before = {rel: (root / rel).read_bytes() for rel in rfi.FILES}
        real_replace = rfi.os.replace

        def flaky(a, b):
            if str(b).endswith(rfi.UNQ) and ".fi-route-" in str(a):
                raise OSError("injected rename failure")
            return real_replace(a, b)

        rfi.os.replace = flaky
        try:
            try:
                rfi.install(root)
            except OSError:
                pass
            else:
                raise AssertionError("injected failure did not propagate")
        finally:
            rfi.os.replace = real_replace
        after = {rel: (root / rel).read_bytes() for rel in rfi.FILES}
        assert after == before, "a failed install left files half patched"
        assert not [p for p in root.rglob(".*fi-route-*")], "staged files left behind"
        rfi.install(root)  # and a clean install still works afterwards
        assert all(rfi.MARKER in (root / rel).read_text().splitlines() for rel in rfi.FILES)


def test_cpu_fi_predicate_sync() -> None:
    """_fi_route_fi_eligible must say "dispatch" exactly when the installed _fi_moe_maybe_forward dispatches."""
    import test_moe_fi as tmf

    src = rfi.patch_unq(moe_fi.patch_source(tmf.MOCK_METHOD_SRC, "mock.py")[0])[0]
    ns = tmf._load_patched_namespace(src, {"FI_MOE_KERNEL": "fi"})
    ns["_fi_moe_run_kernels"] = lambda *a: "FI"
    pred = ns["_fi_route_fi_eligible"]
    I = 512
    buf = torch.empty(E * 2 * I * H, dtype=BF16)
    w13, w2 = fc(buf.view(E, 2 * I, H)), fc(buf[: E * H * I].view(E, H, I))
    Act, Backend = ns["MoEActivation"], ns["UnquantizedMoeBackend"]

    def layer(**kw):
        attrs = dict(w13_weight=w13, w2_weight=w2, activation=Act.SILU, expert_map=None,
                     apply_router_weight_on_input=False, global_num_experts=E)
        attrs.update(kw)
        return type("L", (), attrs)()

    def method(backend=Backend.TRITON):
        m = ns["UnquantizedFusedMoEMethod"](backend)
        m._fi_moe_mod = type("Mod", (), {"path": "fake"})()
        return m

    def x_(M=4, dtype=BF16):
        return fc(torch.zeros(M, H, dtype=dtype))

    cases = {f"M={M}": (method(), layer(), x_(M)) for M in (1, 4, 8, 9)}
    cases.update({
        "FLASHINFER": (method(Backend.FLASHINFER_CUTLASS), layer(), x_()),
        "expert_map": (method(), layer(expert_map=torch.zeros(E)), x_()),
        "GELU": (method(), layer(activation=Act.GELU), x_()),
        "router weight on input": (method(), layer(apply_router_weight_on_input=True), x_()),
        "w13_bias": (method(), layer(w13_bias=torch.zeros(1)), x_()),
        "has_bias": (method(), layer(has_bias=True), x_()),
        "dp 2": (method(), layer(dp_size=2), x_()),
        "257 experts": (method(), layer(global_num_experts=257), x_()),
        "x fp16": (method(), layer(), x_(dtype=torch.float16)),
        "x strided": (method(), layer(), fc(torch.zeros(4, H + 8, dtype=BF16))[:, :H]),
        "x CPU": (method(), layer(), torch.zeros(4, H, dtype=BF16)),
        "w13 transposed": (method(), layer(w13_weight=w13.transpose(1, 2)), x_()),
        "w2 fp32": (method(), layer(w2_weight=fc(torch.zeros(1)).expand(E, H, I)), x_()),
    })
    for label, (m, lay, x) in cases.items():
        M = x.shape[0]
        tw, ti = fc(torch.zeros(M, TOPK)), fc(torch.zeros(M, TOPK, dtype=torch.int32))
        dispatched = m.forward_native(lay, x, tw, ti) == "FI"
        assert (pred(m, lay, x) is None) == dispatched, f"predicate out of sync with the FI dispatch: {label}"
    with _env(FI_MOE_KERNEL=None):
        off = tmf._load_patched_namespace(src, {"FI_MOE_KERNEL": None})
    assert off["_fi_route_fi_eligible"](*cases["M=4"][:2], cases["M=4"][2]) is not None
    print(f"PASS: FI expert predicate agrees with _fi_moe_maybe_forward on {len(cases)} cases")


# ----------------------------------------------------------------------------------------------------------------
# 5. Patched control flow on CPU (fakes)
# ----------------------------------------------------------------------------------------------------------------
class _FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):  # type: ignore[override]
        return True

    @property
    def device(self):  # type: ignore[override]
        return torch.device("cuda", 0)


def fc(t: torch.Tensor) -> torch.Tensor:
    return torch.Tensor._make_subclass(_FakeCuda, t)


class _TorchProxy(types.ModuleType):
    """`torch` for exec'd runtime code on a CPU host: allocations ignore device and come back as fake-CUDA."""

    capturing = False

    def __init__(self):
        super().__init__("torch_proxy")
        stream = types.SimpleNamespace(cuda_stream=0x1234)
        self.cuda = types.SimpleNamespace(current_stream=lambda dev=None: stream,
                                          is_current_stream_capturing=lambda: _TorchProxy.capturing)

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*shape, dtype=None, device=None):
        return fc(torch.empty(*shape, dtype=dtype))

    @staticmethod
    def zeros(*shape, dtype=None, device=None):
        return fc(torch.zeros(*shape, dtype=dtype))


class _Launcher:
    def __init__(self):
        self.calls = []
        self.path = "fake_route.cubin"
        self.fn_fused, self.fn_topk = "FUSED", "TOPK"

    def _call(self, fn, grid, block, stream_ptr, holders):
        self.calls.append((fn, grid, block, [getattr(h, "value", None) for h in holders]))


@contextlib.contextmanager
def _env(**kv):
    saved = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class FusedTopKRouter:
    def __init__(self, **kw):
        self.scoring_func, self.top_k, self.global_num_experts = "softmax", TOPK, E
        self.eplb_state, self.masks_padding, self.renormalize, self.capture_fn = None, True, True, None
        self.select_calls = 0
        self.__dict__.update(kw)

    def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, input_ids=None):
        self.select_calls += 1
        M = hidden_states.shape[0]
        return ("STOCK_W", M), ("STOCK_IDS", M)


class UnquantizedLinearMethod:
    pass


FI_EXPERTS = {"reason": None}  # what the stub FI expert predicate answers


@contextlib.contextmanager
def _stub_vllm_modules():
    names = ["vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
             "vllm.model_executor.layers.fused_moe.router",
             "vllm.model_executor.layers.fused_moe.router.fused_topk_router", "vllm.model_executor.layers.linear",
             "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        for n in names:
            sys.modules[n] = types.ModuleType(n)
        sys.modules["vllm.model_executor.layers.fused_moe.router.fused_topk_router"].FusedTopKRouter = FusedTopKRouter
        sys.modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = UnquantizedLinearMethod
        unq = sys.modules["vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"]
        unq._fi_route_fi_eligible = lambda method, layer, x: FI_EXPERTS["reason"]
        sys.modules["vllm.model_executor.layers.fused_moe"].unquantized_fused_moe_method = unq
        FI_EXPERTS["reason"] = None
        yield
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


def runner_ns(env: dict, padding=None):
    """Exec RUNNER_RUNTIME (as installed) with a torch proxy, a stub padding mask and a recording launcher."""
    ns = {"__name__": "_fi_route_runtime_test", "torch": torch,
          "get_moe_padding_mask": lambda M: padding}
    with _env(**env):
        exec(compile(rfi.RUNNER_RUNTIME, "<RUNNER_RUNTIME>", "exec"), ns)
    ns["torch"] = _TorchProxy()
    launcher = _Launcher()
    ns["_fi_route_ensure_loaded"] = lambda dev: launcher
    return ns, launcher


class RunnerNS(types.SimpleNamespace):
    """Fake MoERunner; calling it runs `_experts_fn` (used as Qwen4ExpSparseMoeBlock.experts)."""

    def __call__(self, hidden_states, router_logits):
        return self._experts_fn(hidden_states, router_logits)


def make_runner(**kw):
    gate = types.SimpleNamespace(weight=fc(torch.zeros(E, H, dtype=BF16)), bias=None, is_unquantized=True,
                                 out_dtype=None)
    qm = types.SimpleNamespace(is_monolithic=False, topk_indices_dtype=None)
    r = RunnerNS(
        gate=gate, router=FusedTopKRouter(), _fse_fuse_gate=False, _shared_experts=None,
        moe_config=types.SimpleNamespace(dp_size=1, pcp_size=1, ep_size=1, is_sequence_parallel=False),
        routed_experts=types.SimpleNamespace(quant_method=qm), _quant_method=qm)
    for k, v in kw.items():
        obj, _, attr = k.rpartition("__")
        target = r
        for part in obj.split("__") if obj else []:
            target = getattr(target, part)
        setattr(target, attr, v)
    return r


FULL_ON = {"FI_MOE_ROUTE_FI": "1", "FI_MOE_KERNEL": "fi", "FI_MOE_ROUTE_FI_SGATE": None}


def test_cpu_runtime_guards() -> None:
    with _stub_vllm_modules():
        _runtime_guards()


def _runtime_guards() -> None:
    # Env parsing.
    for val, mode in (("1", "fused"), ("fused", "fused"), ("topk", "topk"), ("0", ""), ("", ""), ("yes", "")):
        ns, _ = runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI": val})
        assert ns["_FI_ROUTE_FI_MODE"] == mode, (val, ns["_FI_ROUTE_FI_MODE"])
    ns, _ = runner_ns({**FULL_ON, "FI_MOE_KERNEL": None})
    assert ns["_FI_ROUTE_FI_MODE"] == "", "FI_MOE_ROUTE_FI without FI_MOE_KERNEL=fi must stay stock"
    assert runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI_SGATE": "0"})[0]["_FI_ROUTE_FI_SGATE"] is False
    assert runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI": "topk"})[0]["_FI_ROUTE_FI_SGATE"] is False
    assert runner_ns(FULL_ON)[0]["_FI_ROUTE_FI_SGATE"] is True

    # Eligible calls, M = 1..8: one launch, grid 33 x 256, ABI order.
    for M in range(1, 9):
        ns, L = runner_ns(FULL_ON)
        r = make_runner()
        x = fc(torch.zeros(M, H, dtype=BF16))
        lg = ns["_fi_route_try"](r, x)
        assert lg is not None and tuple(lg.shape) == (M, E) and lg.dtype == BF16
        (fn, grid, block, args), = L.calls
        assert (fn, grid, block, len(args)) == ("FUSED", 33, 256, 15)
        assert args[0] == x.data_ptr() and args[1] == H and args[2] == r.gate.weight.data_ptr()
        assert args[3] is None and args[4] is None and args[5] == M and args[6] == 1 and args[8] is None
        logits, w, ids = r._fi_route_pending[id(lg)]
        assert logits is lg and tuple(ids.shape) == (M, 8) and ids.dtype == torch.int32 and w.dtype == FP32
        ex, mk, cnt, m = ids._fi_route_union
        assert m == M and ex.numel() == 8 * M and mk.numel() == 8 * M and cnt.numel() == 1
        assert args[9:14] == [ids.data_ptr(), w.data_ptr(), ex.data_ptr(), mk.data_ptr(), cnt.data_ptr()]
        assert ns["_fi_route_take"](r, lg, x) == (w, ids)
        assert not r._fi_route_pending  # consumed once
        assert ns["_fi_route_take"](r, lg, x) is None
    assert {k[1] for k in ns["_fi_route_dispatched"]} == {8}  # per-namespace set; one line per (mode, M, sgate)

    # renormalize off, padding mask, capture_fn, x row stride.
    pad = fc(torch.tensor([False, True, False]))
    ns, L = runner_ns(FULL_ON, padding=pad)
    seen = []
    replay = fc(torch.full((8, TOPK), -5, dtype=torch.int16))  # [max_tokens, top_k] like the capturer
    r = make_runner(router__renormalize=False, router__capture_fn=seen.append)
    r.router._routing_replay_out = replay
    big = fc(torch.zeros(3, H + 64, dtype=BF16))
    xs = big[:, :H]
    lg = ns["_fi_route_try"](r, xs)
    assert lg is not None
    args = L.calls[0][3]
    assert args[1] == H + 64 and args[4] == pad.data_ptr() and args[6] == 0
    ids3 = r._fi_route_pending[id(lg)][2]
    assert len(seen) == 1 and seen[0] is ids3
    assert torch.equal(replay[:3], ids3.to(torch.int16)) and (replay[3:] == -5).all()  # FusedMoERouter bookkeeping

    # Counter ownership: eager launches share one counter per stream; every captured launch gets its own.
    ns, L = runner_ns(FULL_ON)
    r = make_runner()
    for _ in range(2):
        ns["_fi_route_try"](r, fc(torch.zeros(2, H, dtype=BF16)))
    assert L.calls[0][3][14] == L.calls[1][3][14] and not r.__dict__.get("_fi_route_graph_counters")
    _TorchProxy.capturing = True
    try:
        for _ in range(2):
            ns["_fi_route_try"](r, fc(torch.zeros(2, H, dtype=BF16)))
    finally:
        _TorchProxy.capturing = False
    cap = [c[3][14] for c in L.calls[2:]]
    assert len(set(cap)) == 2 and L.calls[0][3][14] not in cap and len(r._fi_route_graph_counters) == 2

    # Silent out-of-range M; every fallback row logs a reason and launches nothing.
    ns, L = runner_ns(FULL_ON)
    for M in (0, 9, 64):
        assert ns["_fi_route_try"](make_runner(), fc(torch.zeros(M, H, dtype=BF16))) is None
    assert not L.calls and not ns["_fi_route_fallback_reasons"]
    x4 = fc(torch.zeros(4, H, dtype=BF16))
    rows = {
        "FSE gate": dict(_fse_fuse_gate=True),
        "FP32-out gate": dict(gate__out_dtype=torch.float32),
        "shared experts in runner": dict(_shared_experts=object()),
        "DBO": dict(enable_dbo=True),
        "gate bias": dict(gate__bias=torch.zeros(E)),
        "quantized gate": dict(gate__is_unquantized=False),
        "gate fp32": dict(gate__weight=fc(torch.zeros(E, H))),
        "gate 512 experts": dict(gate__weight=fc(torch.zeros(512, H, dtype=BF16))),
        "gate transposed": dict(gate__weight=fc(torch.zeros(H, E, dtype=BF16)).t()),
        "gate on CPU": dict(gate__weight=torch.zeros(E, H, dtype=BF16)),
        "other router": dict(router=types.SimpleNamespace(scoring_func="softmax")),
        "sigmoid": dict(router__scoring_func="sigmoid"),
        "top-6": dict(router__top_k=6),
        "512 global experts": dict(router__global_num_experts=512),
        "EPLB": dict(router__eplb_state=object()),
        "AITER no padding mask": dict(router__masks_padding=False),
        "dp 2": dict(moe_config__dp_size=2),
        "pcp 2": dict(moe_config__pcp_size=2),
        "ep 2": dict(moe_config__ep_size=2),
        "sequence parallel": dict(moe_config__is_sequence_parallel=True),
        "monolithic": dict(routed_experts__quant_method__is_monolithic=True),
        "int64 ids": dict(_quant_method__topk_indices_dtype=torch.int64),
    }
    for label, kw in rows.items():
        ns, L = runner_ns(FULL_ON)
        assert ns["_fi_route_try"](make_runner(**kw), x4) is None and not L.calls, label
        assert ns["_fi_route_fallback_reasons"], f"{label}: no fallback reason logged"
    # The FI experts would fall back (e.g. FLASHINFER backend): fused AND topk routing stay stock.
    for mode in ("fused", "topk"):
        ns, L = runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI": mode})
        FI_EXPERTS["reason"] = "experts backend is not TRITON"
        try:
            if mode == "fused":
                assert ns["_fi_route_try"](make_runner(), x4) is None
            else:
                ns["_fi_route_try_topk"](make_runner(), x4, fc(torch.zeros(4, E, dtype=BF16)))
        finally:
            FI_EXPERTS["reason"] = None
        assert not L.calls and any("FI experts would not dispatch" in m for m in ns["_fi_route_fallback_reasons"])
    xrows = {
        "x fp16": fc(torch.zeros(4, H, dtype=torch.float16)),
        "x 4096 wide": fc(torch.zeros(4, 2 * H, dtype=BF16)),
        "x column-major": fc(torch.zeros(H, 4, dtype=BF16)).t(),
        "x row stride % 8": fc(torch.zeros(4, H + 4, dtype=BF16))[:, :H],
        "x misaligned": fc(torch.zeros(4 * H + 1, dtype=BF16))[1:].view(4, H),
        "x CPU": torch.zeros(4, H, dtype=BF16),
    }
    for label, x in xrows.items():
        ns, L = runner_ns(FULL_ON)
        assert ns["_fi_route_try"](make_runner(), x) is None and not L.calls, label
        assert ns["_fi_route_fallback_reasons"], label
    for label, pad in (("pad int8", fc(torch.zeros(4, dtype=torch.int8))), ("pad len 3", fc(torch.zeros(3, dtype=torch.bool)))):
        ns, L = runner_ns(FULL_ON, padding=pad)
        assert ns["_fi_route_try"](make_runner(), x4) is None and not L.calls, label
    # take refuses a replaced router_logits / resized hidden states.
    ns, L = runner_ns(FULL_ON)
    r = make_runner()
    lg = ns["_fi_route_try"](r, x4)
    assert ns["_fi_route_take"](r, lg.clone(), x4) is None and ns["_fi_route_fallback_reasons"]
    lg = ns["_fi_route_try"](r, x4)
    assert ns["_fi_route_take"](r, lg, fc(torch.zeros(8, H, dtype=BF16))) is None
    lg_a = ns["_fi_route_try"](r, x4)  # two pending calls on one runner are matched by logits identity
    lg_b = ns["_fi_route_try"](r, fc(torch.zeros(2, H, dtype=BF16)))
    assert ns["_fi_route_take"](r, lg_b, fc(torch.zeros(2, H, dtype=BF16)))[1].shape[0] == 2
    assert ns["_fi_route_take"](r, lg_a, x4)[1].shape[0] == 4

    # Exact (topk) mode.
    ns, L = runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI": "topk"})
    r = make_runner()
    stock_lg = fc(torch.zeros(4, E, dtype=BF16))
    ns["_fi_route_try_topk"](r, x4, stock_lg)
    (fn, grid, block, args), = L.calls
    assert (fn, grid, block, len(args)) == ("TOPK", 1, 256, 10) and args[0] == stock_lg.data_ptr() and args[1] == E
    assert ns["_fi_route_take"](r, stock_lg, x4)[1] is not None
    for label, lgb in (("fp32 logits", fc(torch.zeros(4, E))), ("strided logits", fc(torch.zeros(4, 2 * E, dtype=BF16))[:, :E]),
                       ("wrong M", fc(torch.zeros(3, E, dtype=BF16)))):
        ns, L = runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI": "topk"})
        r = make_runner()
        ns["_fi_route_try_topk"](r, x4, lgb)
        assert not L.calls and not r.__dict__.get("_fi_route_pending"), label

    # Shared-gate request / produce / collect, and the stock fallback when the runner does not produce it.
    ns, L = runner_ns(FULL_ON)
    gate_calls = []

    def expert_gate(x):
        gate_calls.append(x)
        return fc(torch.full((x.shape[0], 1), 7.0, dtype=BF16)), None

    def block_for(runner, wsg=None):
        eg = types.SimpleNamespace(weight=wsg if wsg is not None else fc(torch.zeros(1, H, dtype=BF16)), bias=None,
                                   quant_method=UnquantizedLinearMethod())
        mlp = types.SimpleNamespace(expert_gate=_CallableNS(eg, expert_gate))
        return types.SimpleNamespace(shared_expert=mlp, experts=runner)

    r = make_runner()
    blk = block_for(r)
    assert ns["_fi_route_sgate_request"](blk, x4) is True and ns["_fi_route_sgate_skip"](blk, x4)
    assert not ns["_fi_route_sgate_skip"](blk, x4.clone())
    ns["_fi_route_try"](r, x4)
    args = L.calls[0][3]
    assert args[3] == blk.shared_expert.expert_gate.weight.data_ptr() and args[8] is not None
    sg = ns["_fi_route_sgate_collect"](blk, x4, None)
    assert tuple(sg.shape) == (4, 1) and sg.dtype == BF16 and sg.data_ptr() == args[8] and not gate_calls
    assert "_fi_route_sg_x" not in blk.__dict__ and "_fi_route_sg_req" not in r.__dict__
    # Runner fell back (e.g. sigmoid router): collect runs the stock gate on the main stream.
    r2 = make_runner(router__scoring_func="sigmoid")
    blk2 = block_for(r2)
    assert ns["_fi_route_sgate_request"](blk2, x4)
    assert ns["_fi_route_try"](r2, x4) is None
    sg2 = ns["_fi_route_sgate_collect"](blk2, x4, None)
    assert len(gate_calls) == 1 and float(sg2[0, 0]) == 7.0
    assert ns["_fi_route_sgate_request"](blk2, x4) is False  # static fallback known: gate stays on the aux stream
    # Ineligible shared gates are never requested.
    for label, kw in (("fp32", dict(wsg=fc(torch.zeros(1, H)))), ("2 rows", dict(wsg=fc(torch.zeros(2, H, dtype=BF16))))):
        assert ns["_fi_route_sgate_request"](block_for(make_runner(), **kw), x4) is False, label
    assert ns["_fi_route_sgate_request"](block_for(make_runner()), fc(torch.zeros(9, H, dtype=BF16))) is False
    ns_off, _ = runner_ns({**FULL_ON, "FI_MOE_ROUTE_FI_SGATE": "0"})
    assert ns_off["_fi_route_sgate_request"](block_for(make_runner()), x4) is False
    print("PASS: runtime guards (env, ABI, counters per capture, 28 fallback rows + FI-expert gate, padding, capture_fn, take, topk mode, shared gate)")


class _CallableNS:
    def __init__(self, ns, fn):
        self.__dict__.update(vars(ns))
        self._fn = fn

    def __call__(self, x):
        return self._fn(x)


def _extract(source: str, cls_name: str, fn_names) -> str:
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    out = []
    for n in cls.body:
        if isinstance(n, ast.FunctionDef) and n.name in fn_names:
            n.returns = None
            for a in (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs):
                a.annotation = None
            n.decorator_list = []
            out.append(ast.unparse(n))
    assert len(out) == len(fn_names), (cls_name, fn_names)
    return "\n\n".join(out)


def test_cpu_patched_control_flow() -> None:
    src = real_sources()
    if src is None:
        return
    up, _, _ = rfi.patch_sources(src)
    with _stub_vllm_modules():
        for mode in ("fused", "topk", ""):
            _control_flow_runner(up, mode)
        _control_flow_model(up)
        _union_handoff(up)
    print("PASS: patched _forward_impl/_apply_quant_method, Qwen4 block forward and fi union hand-off on CPU")


def _control_flow_runner(up, mode) -> None:
    env = {**FULL_ON, "FI_MOE_ROUTE_FI": mode or None}
    ns, L = runner_ns(env)
    ns.update(RoutingSimulatorRouter=type("RSR", (), {}), SharedExpertsOrder=types.SimpleNamespace(NO_OVERLAP=0),
              get_moe_padding_mask=lambda M: None, nullcontext=contextlib.nullcontext,
              dispatch_unquantized_gemm=None)
    code = _extract(up[rfi.RUNNER], "MoERunner", ("_forward_impl", "_apply_quant_method"))
    exec(compile(code, "<patched MoERunner>", "exec"), ns)

    class Runner:
        _forward_impl = ns["_forward_impl"]
        _apply_quant_method = ns["_apply_quant_method"]

        def __init__(self):
            base = make_runner()
            self.__dict__.update(vars(base))
            self.modular = []
            self._shared_experts = None
            self.gate = _CallableNS(base.gate, self._gate)
            self.routed_experts = types.SimpleNamespace(
                quant_method=base.routed_experts.quant_method, _ensure_moe_quant_config_init=lambda: None,
                forward_modular=lambda **kw: self.modular.append(kw) or "OUT")
            self.gate_calls = 0

        def _gate(self, x):
            self.gate_calls += 1
            return fc(torch.zeros(x.shape[0], E, dtype=BF16)), None

        def _sequence_parallel_context(self):
            return contextlib.nullcontext()

        def _maybe_dispatch(self, hs, rl):
            return hs, rl, None

        def _maybe_combine(self, shared, hs):
            return hs

        def _maybe_apply_shared_experts(self, *a):
            pass

    for M in (1, 4, 8, 9):
        r = Runner()
        x = fc(torch.zeros(M, H, dtype=BF16))
        L.calls.clear()
        assert r._forward_impl(x, x, None) == "OUT"
        kw = r.modular[0]
        if mode and M <= 8:
            assert len(L.calls) == 1 and L.calls[0][0] == ("FUSED" if mode == "fused" else "TOPK")
            assert r.gate_calls == (0 if mode == "fused" else 1) and r.router.select_calls == 0
            assert kw["topk_ids"].dtype == torch.int32 and hasattr(kw["topk_ids"], "_fi_route_union")
        else:
            assert not L.calls and r.gate_calls == 1 and r.router.select_calls == 1
            assert kw["topk_ids"] == ("STOCK_IDS", M)


def _control_flow_model(up) -> None:
    ns, L = runner_ns(FULL_ON)
    gate_calls = []

    class GSO:
        def __init__(self, routed, shared, shared_gate):
            self.routed, self.shared, self.shared_gate = routed, shared, shared_gate

    ns.update(envs=types.SimpleNamespace(VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=10 ** 9),
              maybe_fused_act_quant=lambda act, gu, down: gu, GatedSharedMoEOutput=GSO, current_stream=None)
    code = _extract(up[rfi.MODEL], "Qwen4ExpSparseMoeBlock", ("_ungated_shared_expert", "forward"))
    exec(compile(code, "<patched Qwen4ExpSparseMoeBlock>", "exec"), ns)

    class Block:
        _ungated_shared_expert = ns["_ungated_shared_expert"]
        forward = ns["forward"]

    def eg(x):
        gate_calls.append(x)
        return fc(torch.full((x.shape[0], 1), 3.0, dtype=BF16)), None

    def run(runner_kw, M=4):
        r = make_runner(**runner_kw)
        r._experts_fn = lambda hs, rl: "ROUTED" if ns["_fi_route_try"](r, hs) is not None else "ROUTED_STOCK"
        eg_ns = types.SimpleNamespace(weight=fc(torch.zeros(1, H, dtype=BF16)), bias=None,
                                      quant_method=UnquantizedLinearMethod())
        b = Block()
        b.defer_shared_add, b._shared_stream, b.experts = True, None, r
        b.shared_expert = types.SimpleNamespace(gate_up_proj=lambda x: (x, None), act_fn=None,
                                                down_proj=lambda x: (x, None), expert_gate=_CallableNS(eg_ns, eg))
        return b.forward(fc(torch.zeros(M, H, dtype=BF16)))

    gate_calls.clear()
    out = run({})
    assert out.routed == "ROUTED" and not gate_calls and out.shared_gate.dtype == BF16
    assert out.shared_gate.data_ptr() == L.calls[-1][3][8] and tuple(out.shared_gate.shape) == (4, 1)
    gate_calls.clear()
    out = run({"router__scoring_func": "sigmoid"})  # runner falls back: stock gate on the main stream
    assert out.routed == "ROUTED_STOCK" and len(gate_calls) == 1 and float(out.shared_gate[0, 0]) == 3.0
    gate_calls.clear()
    out = run({}, M=12)  # prefill: stock everywhere, gate on the shared path
    assert out.routed == "ROUTED_STOCK" and len(gate_calls) == 1


def _union_handoff(up) -> None:
    import test_moe_fi as tmf  # mock UnquantizedFusedMoEMethod source of the fi port tests

    mock = moe_fi.patch_source(tmf.MOCK_METHOD_SRC, "mock.py")[0]
    patched_mock = rfi.patch_unq(mock)[0]
    ns = {"__name__": "_mock_unq"}
    with _env(FI_MOE_KERNEL="fi"):
        exec(compile(patched_mock, "<patched mock unq>", "exec"), ns)
    ns["torch"] = _TorchProxy()
    calls = []

    class Cub:
        fn_union, fn_gate_up, fn_down, fn_combine_bf16 = "U", "G", "D", "C"

        def _call(self, fn, gx, gy, bx, stream, holders):
            calls.append((fn, [getattr(h, "value", None) for h in holders]))

    M = 4
    x = fc(torch.zeros(M, H, dtype=BF16))
    tw = fc(torch.zeros(M, TOPK))
    ti = fc(torch.zeros(M, TOPK, dtype=torch.int32))
    w13, w2 = fc(torch.zeros(1, dtype=BF16)), fc(torch.zeros(1, dtype=BF16))
    ns["_fi_moe_run_kernels"](Cub(), w13, w2, x, tw, ti)
    assert [c[0] for c in calls] == ["U", "G", "D", "C"]
    calls.clear()
    ex, mk, cnt = fc(torch.zeros(8 * M, dtype=torch.int32)), fc(torch.zeros(8 * M, dtype=torch.int32)), fc(
        torch.zeros(1, dtype=torch.int32))
    ti._fi_route_union = (ex, mk, cnt, M)
    ns["_fi_moe_run_kernels"](Cub(), w13, w2, x, tw, ti)
    assert [c[0] for c in calls] == ["G", "D", "C"], calls
    g = calls[0][1]
    assert g[2] == ex.data_ptr() and g[3] == mk.data_ptr() and g[4] == cnt.data_ptr()
    calls.clear()
    ti64 = fc(torch.zeros(M, TOPK, dtype=torch.int64))
    ti64._fi_route_union = (ex, mk, cnt, M)  # a cast copy must not reuse the union
    ns["_fi_moe_run_kernels"](Cub(), w13, w2, x, tw, ti64)
    assert [c[0] for c in calls] == ["U", "G", "D", "C"]
    calls.clear()
    ti._fi_route_union = (ex, mk, cnt, M - 1)  # stale M
    ns["_fi_moe_run_kernels"](Cub(), w13, w2, x, tw, ti)
    assert [c[0] for c in calls] == ["U", "G", "D", "C"]


# ----------------------------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------------------------
def _nvcc():
    return "/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")


def _arch():
    maj, minor = torch.cuda.get_device_capability(0)
    return (["-gencode", "arch=compute_120a,code=sm_120a"] if (maj, minor) == (12, 0) else [f"-arch=sm_{maj}{minor}"],
            "sm120a" if (maj, minor) == (12, 0) else f"sm{maj}{minor}")


def _route_cu() -> Path | None:
    for c in (Path(os.environ.get("FI_MOE_ROUTE_CU", "")), ROOT / "engine" / "kernels" / "fi_route.cu",
              VM_DIR / "engine" / "kernels" / "fi_route.cu"):
        if str(c) not in ("", ".") and c.is_file():
            return c
    return None


def resolve_cubin(explicit):
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(explicit)
        return explicit, None
    env = os.environ.get("FI_MOE_ROUTE_CUBIN", "").strip()
    if env and os.path.isfile(env):
        return env, None
    arch, sfx = _arch()
    for c in (ROOT / "engine" / "kernels" / f"fi_route_{sfx}.cubin", Path(f"/content/fi/engine/kernels/fi_route_{sfx}.cubin")):
        if c.is_file():
            return str(c), None
    cu, nvcc = _route_cu(), _nvcc()
    if cu is None or not nvcc:
        raise FileNotFoundError(f"no fi_route cubin and cannot build (cu={cu}, nvcc={nvcc})")
    tmp = tempfile.TemporaryDirectory(prefix="fi-route-")
    out = os.path.join(tmp.name, f"fi_route_{sfx}.cubin")
    subprocess.run([nvcc, "-O3", "-cubin", *arch, "-o", out, str(cu)], check=True)
    return out, tmp


class GpuRoute:
    def __init__(self, cubin: str, device):
        ns = {"__name__": "_fi_route_gpu", "torch": torch, "get_moe_padding_mask": lambda M: None}
        with _env(**FULL_ON), _stub_vllm_modules():
            exec(compile(rfi.RUNNER_RUNTIME, "<RUNNER_RUNTIME>", "exec"), ns)
        self.mod = ns["_FiRouteCubin"](cubin, device)  # the patch's own loader
        self.dev = device
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)

    def _p(self, t):
        return ctypes.c_void_p(t.data_ptr() if t is not None else None)

    def fused(self, x, W, wsg, M, renorm=True, pad=None, out=None):
        dev = self.dev
        o = out or dict(logits=torch.full((M, E), float("nan"), dtype=BF16, device=dev),
                        sgate=torch.full((M, 1), float("nan"), dtype=BF16, device=dev),
                        ids=torch.full((M, 8), -777, dtype=torch.int32, device=dev),
                        w=torch.full((M, 8), float("nan"), device=dev),
                        ex=torch.full((8 * M,), -777, dtype=torch.int32, device=dev),
                        mk=torch.full((8 * M,), -777, dtype=torch.int32, device=dev),
                        cnt=torch.full((1,), -1, dtype=torch.int32, device=dev))
        c_int = ctypes.c_int
        h = (self._p(x), c_int(x.stride(0)), self._p(W), self._p(wsg), self._p(pad), c_int(M), c_int(int(renorm)),
             self._p(o["logits"]), self._p(o["sgate"] if wsg is not None else None), self._p(o["ids"]),
             self._p(o["w"]), self._p(o["ex"]), self._p(o["mk"]), self._p(o["cnt"]), self._p(self.counter))
        self.mod._call(self.mod.fn_fused, 33, 256, ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream), h)
        return o

    def topk(self, logits, M, renorm=True, pad=None):
        dev = self.dev
        o = dict(ids=torch.full((M, 8), -777, dtype=torch.int32, device=dev), w=torch.full((M, 8), float("nan"), device=dev),
                 ex=torch.full((8 * M,), -777, dtype=torch.int32, device=dev),
                 mk=torch.full((8 * M,), -777, dtype=torch.int32, device=dev),
                 cnt=torch.full((1,), -1, dtype=torch.int32, device=dev))
        c_int = ctypes.c_int
        h = (self._p(logits), c_int(logits.stride(0)), self._p(pad), c_int(M), c_int(int(renorm)), self._p(o["ids"]),
             self._p(o["w"]), self._p(o["ex"]), self._p(o["mk"]), self._p(o["cnt"]))
        self.mod._call(self.mod.fn_topk, 1, 256, ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream), h)
        return o


DRYRUN = os.environ.get("FI_ROUTE_DRYRUN") == "1"  # CPU dry-run of the harness only (scratchpad/dryrun_gpu.py)
DRY_HOOK = None  # set by the dry-run: maps a CPU tensor to its fake-CUDA stand-in


def _to_dev(t: torch.Tensor, dev) -> torch.Tensor:
    return DRY_HOOK(t) if DRY_HOOK is not None else t.to(dev).contiguous()


class Checker:
    """Collects every named check instead of stopping at the first failure; mutants must fail a NAMED check."""

    def __init__(self):
        self.failed, self.n = [], 0

    def ok(self, label: str, cond: bool, detail: str = "") -> None:
        self.n += 1
        if not cond:
            self.failed.append(label)
            print(f"CHECK FAILED: [{label}] {detail}".rstrip())

    def bits(self, label: str, a: torch.Tensor, b: torch.Tensor) -> None:
        a, b = a.cpu(), b.cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            return self.ok(label, False, f"shape/dtype {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}")
        if a.dtype in (FP32, BF16):
            a, b = bits(a), bits(b)
        n = int((a != b).sum())
        self.ok(label, n == 0, f"{n}/{a.numel()} elements differ bitwise")

    def finish(self, what: str) -> None:
        if self.failed:
            raise AssertionError(f"{what}: {len(self.failed)}/{self.n} checks failed")
        print(f"PASS: {what}: {self.n} checks")


def _stock_topk_gpu(logits, renorm, pad):
    """vLLM's real topk_softmax op. Required on GPU: any import or call failure is fatal (no torch fallback)."""
    if DRYRUN:
        return _gpu_ref(logits, renorm, pad.cpu() if pad is not None else None)
    import vllm._custom_ops as ops

    M = logits.shape[0]
    w = torch.empty(M, 8, dtype=FP32, device=logits.device)
    ids = torch.empty(M, 8, dtype=torch.int32, device=logits.device)
    tei = torch.empty(M, 8, dtype=torch.int32, device=logits.device)

    ops.topk_softmax(w, ids, tei, logits, renorm, None, pad)
    return ids, w


def _gpu_ref(logits, renorm, pad):
    """stock_route_ref in torch. Used ONLY by the CPU dry-run of this harness (the gate requires vLLM's op)."""
    logits = torch.Tensor(logits.cpu()) if isinstance(logits, torch.Tensor) else logits
    M = logits.shape[0]
    v = logits.float().reshape(M, 32, 8)
    lane = LANE.to(logits.device)
    vmax = torch.where(torch.isnan(v), torch.full_like(v, float("-inf")), v).amax(dim=(1, 2))
    e = torch.exp(v - vmax[:, None, None])
    s = e[:, :, 0].clone()
    for ii in range(1, 8):
        s = s + e[:, :, ii]
    for o in TREE:
        s = s + s[:, lane ^ o]
    p = e * (torch.ones((), device=logits.device) / s[:, :1])[:, :, None]
    p = torch.where(torch.isnan(p) | torch.isinf(p), torch.zeros_like(p), p).reshape(M, E).cpu()
    vals, idx = torch.sort(p, dim=1, descending=True, stable=True)
    vals, idx = vals[:, :8].contiguous(), idx[:, :8].to(torch.int32).contiguous()
    out = torch.empty(M, 8)
    for m in range(M):
        ssum = f32(0.0)
        for k in range(8):
            ssum = ssum + vals[m, k]
        rcp = f32(1.0) / (ssum if float(ssum) > 0 else f32(1.0))
        out[m] = vals[m] * rcp if renorm else vals[m]
        if pad is not None and bool(pad[m]):
            idx[m] = -1
    return idx, out


def _check_route(ck, label, o, logits, renorm, pad):
    ref = _stock_topk_gpu(logits, renorm, pad)
    ck.bits(f"{label} ids", o["ids"], ref[0])
    ck.bits(f"{label} weights", o["w"], ref[1])
    ex, mk, cnt = union_ref(o["ids"].cpu())
    ck.ok(f"{label} union count", int(o["cnt"]) == cnt, f"{int(o['cnt'])} != {cnt}")
    ck.ok(f"{label} union experts", o["ex"][:cnt].cpu().tolist() == ex)
    ck.ok(f"{label} union masks", [v & 0xFF for v in o["mk"][:cnt].cpu().tolist()] == mk)


def _fi_cubin_path() -> str:
    cub = os.environ.get("FI_MOE_CUBIN", "").strip()
    if not cub or not os.path.isfile(cub):
        raise FileNotFoundError(f"FI_MOE_CUBIN must point to the fi_kernels_v2 cubin (got {cub!r})")
    return cub


def run_gpu_suite(cubin: str, device: str = "cuda:0", route_cls=None) -> None:
    """Kernel-level suite: the fused / topk kernels against the CPU emulator and vLLM's topk_softmax."""
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ck = Checker()
    g = (route_cls or GpuRoute)(cubin, dev)
    gen = torch.Generator().manual_seed(1211)
    W = (torch.randn(E, H, generator=gen) * 0.02).to(BF16)
    Wsg = (torch.randn(1, H, generator=gen) * 0.02).to(BF16)
    X = torch.randn(MAXM, H, generator=gen).to(BF16)
    Wall = torch.cat([W, Wsg])
    emu = emu_gemv(Wall, X)
    Wd, Wsgd, Xd = W.to(dev), Wsg.to(dev).contiguous(), X.to(dev)
    one = {}
    for M in range(1, MAXM + 1):
        for renorm in (True, False):
            o = g.fused(Xd[:M], Wd, Wsgd, M, renorm)
            torch.cuda.synchronize()
            ck.bits(f"fused M={M} renorm={renorm} logits vs emulator", o["logits"], emu[:M, :E].to(BF16))
            ck.bits(f"fused M={M} renorm={renorm} sgate vs emulator", o["sgate"], emu[:M, E:].to(BF16))
            _check_route(ck, f"fused M={M} renorm={renorm}", o, o["logits"], renorm, None)
            ck.ok("counter reset", int(g.counter) == 0)
            if renorm:
                one[M] = o
    # Summation-order canary: products 1, 2^25, -2^25 in chunks 0, 1, 2 of lane 0. Forward order gives 0
    # (2^25 + 1 rounds to 2^25), any other chunk order gives 1.
    Wo, Xo = W.clone(), torch.zeros(1, H, dtype=BF16)
    Wo[0].zero_()
    Wo[0, 0], Wo[0, 256], Wo[0, 512] = 1.0, 2.0 ** 25, -(2.0 ** 25)
    Xo[0, 0] = Xo[0, 256] = Xo[0, 512] = 1.0
    o = g.fused(Xo.to(dev), Wo.to(dev), Wsgd, 1)
    torch.cuda.synchronize()
    ck.ok("gemv-order logits", float(o["logits"][0, 0]) == 0.0, f"got {float(o['logits'][0, 0])}")
    ck.bits("gemv-order logits vs emulator", o["logits"], emu_gemv(torch.cat([Wo, Wsg]), Xo)[:, :E].to(BF16))
    for m in range(MAXM):  # batch invariance: row m at M=8 == the same token alone
        o1 = g.fused(Xd[m:m + 1], Wd, Wsgd, 1)
        for key in ("logits", "sgate", "ids", "w"):
            ck.bits(f"batch invariance row {m} {key}", one[MAXM][key][m:m + 1], o1[key])
    for i in range(50):  # determinism, same inputs
        o = g.fused(Xd, Wd, Wsgd, MAXM)
        for key in ("logits", "sgate", "ids", "w", "ex", "mk", "cnt"):
            ck.bits(f"determinism {key}", o[key], one[MAXM][key])
    ck.ok("counter reset", int(g.counter) == 0)
    # Hand-off stress: new inputs and widths every launch, no sync in between, then check every launch.
    sgen = torch.Generator().manual_seed(77)
    batch = []
    for i in range(200):
        M = 1 + i % MAXM
        xi = torch.randn(M, H, generator=sgen).to(BF16)
        batch.append((xi, g.fused(xi.to(dev), Wd, Wsgd, M)))
    torch.cuda.synchronize()
    for i, (xi, o) in enumerate(batch):
        ref = emu_gemv(Wall, xi)
        ck.bits(f"stress {i} logits vs emulator", o["logits"], ref[:, :E].to(BF16))
        _check_route(ck, f"stress {i}", o, o["logits"], True, None)
    ck.ok("counter reset", int(g.counter) == 0)
    o = g.fused(Xd, Wd, None, MAXM)  # no shared gate: sgate untouched, routing unchanged
    ck.bits("no-sgate ids", o["ids"], one[MAXM]["ids"])
    ck.ok("no-sgate sgate untouched", bool(torch.isnan(o["sgate"].float()).all()))
    pad = torch.tensor([False, True, False, False, True, False, False, True], device=dev)
    o = g.fused(Xd, Wd, Wsgd, MAXM, True, pad)
    _check_route(ck, "fused padded", o, o["logits"], True, pad)
    ck.ok("fused padded ids", bool((o["ids"][pad] == -1).all()))
    ck.bits("fused padded weights unchanged", o["w"], one[MAXM]["w"])
    for label, lg8 in crafted_logits(torch.Generator().manual_seed(5)).items():
        for M in (1, 4, 8):
            lg = lg8[:M].to(dev).contiguous()
            for renorm in (True, False):
                _check_route(ck, f"topk {label} M={M} renorm={renorm}", g.topk(lg, M, renorm), lg, renorm, None)
            _check_route(ck, f"topk {label} M={M} padded", g.topk(lg, M, True, pad[:M]), lg, True, pad[:M])
    llg, src = _stock_router_gemm()
    for M in range(1, MAXM + 1):
        lg = llg(Xd[:M].contiguous(), Wd).contiguous()
        _check_route(ck, f"topk stock-logits M={M}", g.topk(lg, M), lg, True, None)
    stock_lg = llg(Xd, Wd).contiguous()
    fi8 = one[MAXM]
    d = int((bits(fi8["logits"].cpu()) != bits(stock_lg.cpu())).sum())
    ri, rw = _stock_topk_gpu(stock_lg, True, None)
    di = int((fi8["ids"].cpu() != ri.cpu()).any(dim=1).sum())
    dw = int((bits(fi8["w"].cpu()) != bits(rw.cpu())).any(dim=1).sum())
    print(f"INFO: fi logits vs stock {src} at M=8: {d}/{E * MAXM} BF16 logits differ; rows with different ids "
          f"{di}/8, different weights {dw}/8 (fi-vs-fi exactness only for mode=fused)")
    for M in (1, 4, 8):  # CUDA graph capture and replay, static buffers, new inputs at replay
        xs = Xd[:M].clone()
        out = g.fused(xs, Wd, Wsgd, M)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            g.fused(xs, Wd, Wsgd, M, out=out)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=st):
                g.fused(xs, Wd, Wsgd, M, out=out)
        torch.cuda.current_stream().wait_stream(st)
        for trial in range(3):
            newx = torch.randn(M, H, generator=gen).to(BF16)
            xs.copy_(newx.to(dev))
            graph.replay()
            torch.cuda.synchronize()
            ck.bits(f"graph M={M} logits", out["logits"], emu_gemv(Wall, newx)[:, :E].to(BF16))
            _check_route(ck, f"graph M={M} replay {trial}", out, out["logits"], True, None)
        ck.ok("counter reset", int(g.counter) == 0)
    if not DRYRUN:
        _gpu_moe_handoff(ck, g, Xd, Wd, Wsgd)
        try:
            _gpu_bench(g, Xd, Wd, Wsgd, llg)
        except Exception as exc:  # noqa: BLE001  (informational only)
            print(f"INFO: bench skipped ({exc!r})")
    ck.finish("kernel suite (ids/weights bit-identical to vLLM topk_softmax)")
    print("ALL FI_MOE_ROUTE_FI KERNEL TESTS PASSED")


def _stock_router_gemm():
    """The BF16-out router GEMM stock vLLM runs on SM120 (CuTe skinny plan, F.linear where it has no plan)."""
    try:
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _qwen4_exp_low_latency_gemm as _llg
    except Exception:  # noqa: BLE001
        _llg = None
    used = set()

    def llg(a, b):
        if _llg is not None:
            try:
                out = _llg(a, b)
                used.add("qwen4 low-latency GEMM")
                return out
            except Exception:  # noqa: BLE001
                pass
        used.add("F.linear")
        return torch.nn.functional.linear(a, b)

    class Src:
        def __str__(self):
            return "/".join(sorted(used))

    return llg, Src()


def _gpu_bench(g, Xd, Wd, Wsgd, llg, layers: int = 40, reps: int = 20) -> None:
    """Graph-timed, informational: 40 layers of the fused launch vs the stock chain it replaces on the fi path
    (router GEMM + topk_softmax + moe_union_from_ids_v2 + shared-gate GEMV)."""
    import vllm._custom_ops as ops
    import test_moe_fi as tmf

    ns = tmf._load_patched_namespace(moe_fi.patch_source(tmf.MOCK_METHOD_SRC, "mock.py")[0],
                                     {"FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": _fi_cubin_path()})
    union = ns["_fi_moe_ensure_loaded"](g.dev)
    Ws = [Wd.clone() for _ in range(layers)]  # distinct weights per layer: no L2 reuse across layers
    for M in (1, 4, 8):
        x = Xd[:M].contiguous()
        outs = [g.fused(x, Ws[i], Wsgd, M) for i in range(layers)]
        tw = torch.empty(M, 8, device=g.dev)
        ti = torch.empty(M, 8, dtype=torch.int32, device=g.dev)
        te = torch.empty(M, 8, dtype=torch.int32, device=g.dev)
        ex = torch.empty(8 * M, dtype=torch.int32, device=g.dev)
        mk = torch.empty(8 * M, dtype=torch.int32, device=g.dev)
        cnt = torch.empty(1, dtype=torch.int32, device=g.dev)

        def stock():
            for i in range(layers):
                lg = llg(x, Ws[i])
                ops.topk_softmax(tw, ti, te, lg, True, None, None)
                torch.nn.functional.linear(x, Wsgd)
                union._call(union.fn_union, 1, 1, 256, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                            (ctypes.c_void_p(ti.data_ptr()), ctypes.c_int(M), ctypes.c_void_p(ex.data_ptr()),
                             ctypes.c_void_p(mk.data_ptr()), ctypes.c_void_p(cnt.data_ptr())))

        def fused():
            for i in range(layers):
                g.fused(x, Ws[i], Wsgd, M, out=outs[i])

        res = {}
        for name, fn in (("stock", stock), ("fused", fused)):
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                fn()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=st):
                    fn()
            torch.cuda.current_stream().wait_stream(st)
            graph.replay()
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(reps):
                graph.replay()
            t1.record()
            torch.cuda.synchronize()
            res[name] = t0.elapsed_time(t1) * 1000.0 / reps / layers
        print(f"INFO: bench M={M}: stock chain {res['stock']:.2f} us/layer, fused {res['fused']:.2f} us/layer, "
              f"saving {(res['stock'] - res['fused']) * layers / 1000.0:.3f} ms per 40-layer round "
              f"(shared-gate GEMV serialized here; in vLLM it runs on the aux stream)")


def _gpu_moe_handoff(ck, g, Xd, Wd, Wsgd) -> None:
    """Kernel-level ABI check: our union drives the fi MoE kernels exactly like moe_union_from_ids_v2."""
    import test_moe_fi as tmf

    cub = _fi_cubin_path()
    updated, _, _ = moe_fi.patch_source(tmf.MOCK_METHOD_SRC, "mock.py")
    ns = tmf._load_patched_namespace(rfi.patch_unq(updated)[0], {"FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": cub})
    mod = ns["_fi_moe_ensure_loaded"](g.dev)
    launched = _record_launches(mod)
    torch.manual_seed(3)
    I = 512
    w13 = (torch.randn(E, 2 * I, H, device=g.dev, dtype=BF16) * 0.02).contiguous()
    w2 = (torch.randn(E, H, I, device=g.dev, dtype=BF16) * 0.02).contiguous()
    for M in (1, 4, 8):
        o = g.fused(Xd[:M], Wd, Wsgd, M)
        launched.clear()
        ref = ns["_fi_moe_run_kernels"](mod, w13, w2, Xd[:M], o["w"], o["ids"].clone())  # builds its own union
        ck.ok(f"handoff M={M} reference ran the union kernel", mod.fn_union.value in launched)
        ids = o["ids"]
        ids._fi_route_union = (o["ex"], o["mk"], o["cnt"], M)
        launched.clear()
        got = ns["_fi_moe_run_kernels"](mod, w13, w2, Xd[:M], o["w"], ids)
        torch.cuda.synchronize()
        ck.ok(f"handoff M={M} union launch skipped", mod.fn_union.value not in launched and len(launched) == 3)
        ck.bits(f"handoff M={M} MoE output", got, ref)


def _record_launches(mod) -> list:
    """Wrap a loaded cubin module's cuLaunchKernel to record which CUfunctions ran (values of c_void_p)."""
    launched, orig = [], mod._launch

    def rec(fn, *a):
        launched.append(fn.value)
        return orig(fn, *a)

    mod._launch = rec
    return launched


# ----------------------------------------------------------------------------------------------------------------
# Installed path: the patched vLLM modules on the VM, exercised through their real entry points
# ----------------------------------------------------------------------------------------------------------------
def run_installed(mode: str) -> None:
    """Drive the INSTALLED patched MoERunner._forward_impl/_apply_quant_method, the installed patched
    Qwen4ExpSparseMoeBlock.forward (real aux stream) and the installed FI forward_native, eagerly and under CUDA
    graphs. Env (set by the parent): FI_MOE_KERNEL=fi, FI_MOE_CUBIN, FI_MOE_ROUTE_FI=<mode>, FI_MOE_ROUTE_CUBIN."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as uq
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter as RealRouter
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as mr
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod as RealULM
    from vllm.models.qwen4_exp.nvidia import model as qmod
    from vllm.models.qwen4_exp.nvidia.ops import hc as hcops

    ck = Checker()
    for name, mod_, attr in (("runner", mr, "_fi_route_try"), ("unquantized", uq, "_fi_route_fi_eligible"),
                             ("model", qmod, "_fi_route_sgate_request")):
        ck.ok(f"installed {name} patch present", hasattr(mod_, attr))
    ck.ok("installed mode", mr._FI_ROUTE_FI_MODE == mode, repr(mr._FI_ROUTE_FI_MODE))
    ck.ok("installed FI enabled", bool(uq._FI_MOE_ENABLED))
    if ck.failed:
        ck.finish(f"installed {mode}")
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    I, SI = 512, 512

    def rnd(*shape):
        return _to_dev((torch.randn(*shape) * 0.02).to(BF16), dev)

    Wr, Wsg, w13, w2 = rnd(E, H), rnd(1, H), rnd(E, 2 * I, H), rnd(E, H, I)
    Wgu, Wdn = rnd(2 * SI, H), rnd(H, SI)
    meth = types.SimpleNamespace(unquantized_backend=types.SimpleNamespace(name="TRITON"), moe=None,
                                 is_monolithic=False, topk_indices_dtype=None)
    calls = {"modular": 0, "gate": 0, "sgate": 0, "select": 0}
    consumed = []
    real_run = uq._fi_moe_run_kernels

    def run_rec(cubin, a, b, x, tw, ti):
        consumed.append((tw, ti, hasattr(ti, "_fi_route_union")))
        return real_run(cubin, a, b, x, tw, ti)

    uq._fi_moe_run_kernels = run_rec

    def forward_modular(x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        calls["modular"] += 1
        # The installed forward_native: if the FI path falls back it reaches self.moe_kernel, which does not exist.
        return uq.UnquantizedFusedMoEMethod.forward_native(meth, routed, x, topk_weights, topk_ids,
                                                           shared_experts, shared_experts_input)

    routed = types.SimpleNamespace(w13_weight=w13, w2_weight=w2, activation="silu", expert_map=None,
                                   apply_router_weight_on_input=False, global_num_experts=E, quant_method=meth,
                                   _ensure_moe_quant_config_init=lambda: None, forward_modular=forward_modular)
    uq._fi_moe_post_load(meth, routed)  # loads the fi cubin exactly like process_weights_after_loading
    mr._fi_route_post_load_hook(routed)  # and the route cubin
    fi_launched = _record_launches(meth._fi_moe_mod)
    route_mod = mr._fi_route_ensure_loaded(dev)
    route_counters = []  # counter pointer (kernel arg 14) of every fused launch, read from the real launch args
    orig_route_launch = route_mod._launch

    def route_launch(fn, *a):
        if fn.value == route_mod.fn_fused.value:
            args = a[8]
            route_counters.append(ctypes.cast(args[14], ctypes.POINTER(ctypes.c_void_p)).contents.value)
        return orig_route_launch(fn, *a)

    route_mod._launch = route_launch
    llg, _ = _stock_router_gemm()
    last_gate = {}

    class Gate:
        weight, bias, is_unquantized, out_dtype = Wr, None, True, None

        def __call__(self, x):
            calls["gate"] += 1
            last_gate["logits"] = llg(x, Wr)
            return last_gate["logits"], None

    try:
        router = RealRouter(top_k=TOPK, global_num_experts=E, scoring_func="softmax", renormalize=True)
    except Exception:  # noqa: BLE001  (PluggableLayer may want a config context: build it bare)
        router = RealRouter.__new__(RealRouter)
        for k, v in dict(top_k=TOPK, global_num_experts=E, scoring_func="softmax", renormalize=True,
                         eplb_state=None, capture_fn=None, _routing_replay_out=None, bias_vl=None).items():
            object.__setattr__(router, k, v)
    real_select = router.select_experts

    def select_rec(*a, **kw):
        calls["select"] += 1
        return real_select(*a, **kw)

    object.__setattr__(router, "select_experts", select_rec)

    class Runner:
        _forward_impl = mr.MoERunner._forward_impl
        _apply_quant_method = mr.MoERunner._apply_quant_method

        def __init__(self):
            self.gate, self.router, self.routed_experts, self._quant_method = Gate(), router, routed, meth
            self._fse_fuse_gate, self.enable_dbo, self._shared_experts = False, False, None
            self.moe_config = types.SimpleNamespace(dp_size=1, pcp_size=1, ep_size=1, is_sequence_parallel=False)

        def __call__(self, hidden_states, router_logits):
            return self._forward_impl(hidden_states, router_logits, None)

        def _sequence_parallel_context(self):
            return contextlib.nullcontext()

        def _maybe_dispatch(self, hs, rl):
            return hs, rl, None

        def _maybe_combine(self, shared, hs):
            return hs

        def _maybe_apply_shared_experts(self, *a):
            pass

    class SGate:
        weight, bias = Wsg, None
        quant_method = object.__new__(RealULM)

        def __call__(self, x):
            calls["sgate"] += 1
            return torch.nn.functional.linear(x, Wsg), None

    class Block:
        _ungated_shared_expert = qmod.Qwen4ExpSparseMoeBlock._ungated_shared_expert
        forward = qmod.Qwen4ExpSparseMoeBlock.forward

    qmod.maybe_fused_act_quant = lambda act, x, lin: act(x)  # test-only: plain activation, no quant fusion
    blk = Block()
    blk.defer_shared_add, blk.experts = True, Runner()
    blk._shared_stream = torch.cuda.Stream()
    blk._shared_events = (torch.cuda.Event(), torch.cuda.Event())
    blk.shared_expert = types.SimpleNamespace(
        gate_up_proj=lambda x: (torch.nn.functional.linear(x, Wgu), None),
        act_fn=lambda gu: torch.nn.functional.silu(gu[:, :SI]) * gu[:, SI:],
        down_proj=lambda x: (torch.nn.functional.linear(x, Wdn), None), expert_gate=SGate())
    Wall = torch.cat([Wr, Wsg]).cpu()

    def check_call(tag, x, out, M, n_before):
        """One block forward: who ran, what reached the FI consumer, and the output."""
        tw, ti, had_union = consumed[-1]
        ck.ok(f"{tag} FI consumer ran once", len(consumed) == n_before + 1)
        if mode == "fused":
            ck.ok(f"{tag} dispatch fused sgate=1", ("fused", M, True) in mr._fi_route_dispatched)
            ck.ok(f"{tag} stock gate/select/sgate not called",
                  calls["gate"] == 0 and calls["select"] == 0 and calls["sgate"] == 0, repr(calls))
            emu = emu_gemv(Wall, x.cpu())
            lg = emu[:, :E].to(BF16)
            ck.bits(f"{tag} shared gate == kernel sgate (emulator)", out.shared_gate, emu[:, E:].to(BF16))
            ref_ids, ref_w = _stock_topk_gpu(_to_dev(lg, dev), True, None)
        else:
            ck.ok(f"{tag} dispatch topk", ("topk", M, False) in mr._fi_route_dispatched)
            ck.ok(f"{tag} stock gate once, select_experts never, stock shared gate once",
                  calls["gate"] == 1 and calls["select"] == 0 and calls["sgate"] == 1, repr(calls))
            ref_w, ref_ids = real_select(hidden_states=x, router_logits=last_gate["logits"])
            ck.bits(f"{tag} shared gate == stock", out.shared_gate, torch.nn.functional.linear(x, Wsg))
        ck.ok(f"{tag} FI consumer got the route ids with the prebuilt union", had_union)
        ck.ok(f"{tag} union launch skipped", meth._fi_moe_mod.fn_union.value not in fi_launched)
        ck.bits(f"{tag} ids == stock router", ti, ref_ids)
        ck.bits(f"{tag} weights == stock router", tw, ref_w)
        routed_ref = real_run(meth._fi_moe_mod, w13, w2, x, ref_w.contiguous(), ref_ids.contiguous().clone())
        ck.bits(f"{tag} routed output", out.routed, routed_ref)
        r_, s_, g_, _ = hcops._split_block_output(out)  # the HC consumer accepts it and sees our gate
        ck.ok(f"{tag} HC consumer reads the BF16 [M,1] gate", g_ is out.shared_gate and g_.dtype == BF16)

    gen = torch.Generator().manual_seed(21)
    for M in range(1, MAXM + 1):
        x = _to_dev(torch.randn(M, H, generator=gen).to(BF16), dev)
        for k in calls:
            calls[k] = 0
        fi_launched.clear()
        n0 = len(consumed)
        out = blk.forward(x)
        torch.cuda.synchronize()
        check_call(f"eager M={M}", x, out, M, n0)
    # Serving-style capture: two graphs per width on one capture stream, replayed in reverse order and then
    # concurrently on two streams (separate counters per captured launch are required for this to be exact).
    gen = torch.Generator().manual_seed(22)
    for M in (1, 4, 8):
        xs = _to_dev(torch.randn(M, H, generator=gen).to(BF16), dev)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        graphs, outs = [], []
        with torch.cuda.stream(st):
            blk.forward(xs)
            torch.cuda.synchronize()
            eager_counters = set(route_counters)
            route_counters.clear()
            for _ in range(2):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=st):
                    outs.append(blk.forward(xs))
                graphs.append(gr)
        torch.cuda.current_stream().wait_stream(st)
        if mode == "fused":
            ck.ok(f"graph M={M} one fresh counter per captured launch",
                  len(route_counters) == 2 and len(set(route_counters)) == 2
                  and not (set(route_counters) & eager_counters), repr((route_counters, eager_counters)))
        for k in calls:
            calls[k] = 0
        eager = blk.forward(xs)
        torch.cuda.synchronize()
        for trial in range(3):
            graphs[1].replay()
            graphs[0].replay()
            torch.cuda.synchronize()
            for gi in (0, 1):
                ck.bits(f"graph M={M} reverse replay {trial} graph {gi} routed", outs[gi].routed, eager.routed)
                ck.bits(f"graph M={M} reverse replay {trial} graph {gi} gate", outs[gi].shared_gate,
                        eager.shared_gate)
            s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
            s1.wait_stream(torch.cuda.current_stream())
            s2.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s1):
                graphs[0].replay()
            with torch.cuda.stream(s2):
                graphs[1].replay()
            torch.cuda.synchronize()
            for gi in (0, 1):
                ck.bits(f"graph M={M} concurrent replay {trial} graph {gi} routed", outs[gi].routed, eager.routed)
    ck.ok("no route fallback logged", not mr._fi_route_fallback_reasons, repr(mr._fi_route_fallback_reasons))
    ck.ok("no FI expert fallback logged", not uq._fi_moe_fallback_reasons, repr(uq._fi_moe_fallback_reasons))
    ck.finish(f"installed {mode}")


def run_installed_both(route_cubin: str) -> int:
    rc = 0
    for mode in ("fused", "topk"):
        env = {**os.environ, "FI_MOE_KERNEL": "fi", "FI_MOE_ROUTE_FI": mode, "FI_MOE_ROUTE_CUBIN": route_cubin,
               "FI_MOE_CUBIN": _fi_cubin_path()}
        env.pop("FI_MOE_ROUTE_FI_SGATE", None)
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--installed", mode], env=env,
                           capture_output=True, text=True, timeout=1800)
        out = r.stdout + r.stderr
        tail = "\n".join(ln for ln in out.splitlines() if "CHECK FAILED" in ln or "PASS" in ln or "Error" in ln)
        print(tail[-4000:])
        if r.returncode != 0 or f"PASS: installed {mode}:" not in out:
            print(f"FAIL: installed {mode} (rc={r.returncode})\n{out[-3000:]}")
            rc = 1
    if rc == 0:
        print("ALL FI_MOE_ROUTE_FI INSTALLED-PATH TESTS PASSED")
    return rc


# Each mutant must fail at least one check whose label matches its regex (a crash or an unrelated failure does
# not count as a kill).
KERNEL_MUTANTS = {
    "tie_high_expert": ("__reduce_min_sync(kFullWarp, best_key == max_key ? best_expert : 0xffffffffu)",
                        "__reduce_max_sync(kFullWarp, best_key == max_key ? best_expert : 0u)",
                        r"^topk (ties_across_lanes|boundary_tie|all_equal|pair_ties) .* ids$"),
    "no_renorm": ("        if (renormalize) {\n            const float denom",
                  "        if (false && renormalize) {\n            const float denom", r"renorm=True weights$"),
    "renorm_div": ("weights_row[lane] = my_score * scale;",
                   "weights_row[lane] = renormalize ? my_score / (selected_sum > 0.f ? selected_sum : 1.f) : my_score;",
                   r" weights$"),
    "no_nan_clamp": ("if (isnan(row_chunk[ii]) || isinf(row_chunk[ii])) row_chunk[ii] = 0.f;",
                     "if (false) row_chunk[ii] = 0.f;", r"^topk nan_inf .* (ids|weights)$"),
    "fast_expf": ("row_chunk[ii] = expf(row_chunk[ii] - thread_max);",
                  "row_chunk[ii] = __expf(row_chunk[ii] - thread_max);", r" weights$"),
    "no_padding": ("const int id = pad_row ? -1 : my_expert;", "const int id = my_expert;", r"padded.* ids$"),
    "union_drops_last_row": ("const int n = rows * kTopK;", "const int n = (rows > 1 ? rows - 1 : rows) * kTopK;",
                             r" union (count|experts|masks)$"),
    "union_mask_row0": ("mask |= 1u << (j / kTopK);", "mask |= 1u;", r" union masks$"),
    "gemv_reversed_chunks": ("for (int c = 0; c < 8; ++c) sum = dot8(sum, w[c], src[c * 32]);",
                             "for (int c = 7; c >= 0; --c) sum = dot8(sum, w[c], src[c * 32]);",
                             r"^gemv-order logits$"),
    "gemv_drops_last_token": ("for (int i = threadIdx.x; i < rows * (kHidden / 8); i += kThreads) {",
                              "for (int i = threadIdx.x; i < (rows > 1 ? rows - 1 : rows) * (kHidden / 8); i += kThreads) {",
                              r"^fused M=\d+ renorm=\w+ logits vs emulator$"),
    "sgate_skipped": ("(r == kExperts && w_sgate != nullptr ? w_sgate : nullptr)", "(nullptr)",
                      r"sgate vs emulator$"),
    "counter_no_reset": ("if (threadIdx.x == 0) atomicExch(counter, 0u);", "", r"^counter reset$"),
}


def run_kernel_mutants(cubin_ref: str) -> int:
    import re

    cu, nvcc = _route_cu(), _nvcc()
    if cu is None or not nvcc:
        print(f"MUTANTS FAIL: cannot run (cu={cu}, nvcc={nvcc})")
        return 1
    arch, _ = _arch()
    text = cu.read_text()
    me = [sys.executable, str(Path(__file__).resolve()), "--gpu-only", "--kernel-only", "--cubin"]
    base = subprocess.run(me + [cubin_ref], capture_output=True, text=True)
    if base.returncode != 0 or "ALL FI_MOE_ROUTE_FI KERNEL TESTS PASSED" not in base.stdout:
        print("MUTANTS ABORT: unmutated cubin fails\n" + (base.stdout + base.stderr)[-2000:])
        return 1
    survived = []
    with tempfile.TemporaryDirectory(prefix="fi-route-mut-") as tmp:
        for name, (old, new, want) in KERNEL_MUTANTS.items():
            if text.count(old) != 1:
                print(f"MUTANT {name}: anchor found {text.count(old)} times (expected 1)")
                survived.append(name)
                continue
            src = Path(tmp) / f"{name}.cu"
            src.write_text(text.replace(old, new))
            out = Path(tmp) / f"{name}.cubin"
            cc = subprocess.run([nvcc, "-O3", "-cubin", *arch, "-o", str(out), str(src)], capture_output=True, text=True)
            if cc.returncode != 0:
                print(f"MUTANT {name}: nvcc failed\n{cc.stderr[-800:]}")
                survived.append(name)
                continue
            try:
                r = subprocess.run(me + [str(out)], capture_output=True, text=True, timeout=900)
                failed = re.findall(r"^CHECK FAILED: \[(.*)\]", r.stdout, flags=re.M)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                failed, rc = [], 0  # a hang is not a kill: no named check failed
            hits = [f for f in failed if re.search(want, f)]
            killed = rc != 0 and bool(hits)
            print(f"MUTANT {name}: {'KILLED' if killed else 'SURVIVED'} "
                  f"({len(failed)} failed checks; matching /{want}/: {hits[:2]})")
            if not killed:
                survived.append(name)
    print(f"MUTANTS: {len(KERNEL_MUTANTS) - len(survived)}/{len(KERNEL_MUTANTS)} killed")
    return 1 if survived else 0


# ----------------------------------------------------------------------------------------------------------------
# Composition
# ----------------------------------------------------------------------------------------------------------------
def run_composition() -> None:
    """All vm/patch_vllm_*.py in sorted order on a scratch git archive, twice (the VM loop at smoke_vllm.py:727).

    Our patch must apply in round 1, be a no-op in round 2, and every touched file must py_compile. Failures of
    other patches are reported (WARN) with whether they touch our three files; they fail this check only if so.
    """
    patches = sorted(p.name for p in VM_DIR.glob("patch_vllm_*.py"))
    mine = "patch_vllm_moe_route_fi.py"
    foreign_fail = []
    with tempfile.TemporaryDirectory(prefix="fi-compose-") as tmp:
        arch = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "vllm"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "xf", "-", "-C", tmp], input=arch, check=True)
        root = Path(tmp) / "vllm"
        before = {p: p.read_bytes() for p in root.rglob("*.py")}
        env = {**os.environ, "PYTHONPATH": tmp}
        snap = {}
        for rnd in (1, 2):
            for name in patches:
                r = subprocess.run([sys.executable, str(VM_DIR / name)], env=env, capture_output=True, text=True,
                                   cwd=tmp)
                note = (r.stdout + r.stderr).strip().splitlines()
                print(f"  round {rnd} {name}: {'OK' if r.returncode == 0 else f'FAILED rc={r.returncode}'} "
                      f"{note[-1][-110:] if note else ''}")
                if name == mine:
                    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
                    if rnd == 2:
                        assert "Already patched" in r.stdout, r.stdout
                elif r.returncode != 0:
                    foreign_fail.append((rnd, name, note[-1] if note else ""))
            snap[rnd] = {rel: (root / rel).read_bytes() for rel in rfi.FILES}
        assert snap[1] == snap[2], "our three files changed in round 2 (not idempotent under composition)"
        after = {p: p.read_bytes() for p in root.rglob("*.py")}
        touched = sorted(str(p.relative_to(root)) for p in after if before.get(p) != after[p])
        for rel in touched:
            py_compile.compile(str(root / rel), doraise=True)
        assert all(rel in touched for rel in rfi.FILES)
        for rel in rfi.FILES:
            assert (root / rel).read_text().splitlines().count(rfi.MARKER) == 1
        for rnd, name, msg in foreign_fail:
            hits = [rel for rel in rfi.FILES if rel in msg]
            print(f"WARN: {name} failed in round {rnd} (not this patch; touches our files: {hits or 'no'}): {msg[-160:]}")
            assert not hits, f"{name} fails on one of our files"
        print(f"PASS: composition of {len(patches)} patches in sorted order, twice: {mine} applies, round 2 no-op, "
              f"{len(touched)} files changed, all py_compile")
        for t in touched:
            print(f"    {t}")


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cubin", default=None, help="fi_route cubin (built from engine/kernels/fi_route.cu if absent)")
    ap.add_argument("--gpu-only", action="store_true", help="the GPU gate: strict, fails without CUDA / vLLM / cubins")
    ap.add_argument("--kernel-only", action="store_true", help="with --gpu-only: kernel suite only (mutant runs)")
    ap.add_argument("--installed", choices=("fused", "topk"), help="internal: one installed-path mode")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--compose", action="store_true")
    args = ap.parse_args()
    if args.installed:
        run_installed(args.installed)
        return 0
    if not args.gpu_only:
        test_cpu_route_math()
        test_cpu_gemv_math()
        test_cpu_mutations()
        test_real_source_patch()
        test_cpu_fi_predicate_sync()
        test_cpu_runtime_guards()
        test_cpu_patched_control_flow()
        if args.compose:
            run_composition()
        print("ALL FI_MOE_ROUTE_FI CPU TESTS PASSED")
        if not torch.cuda.is_available():
            print("SKIP: CUDA not available; GPU gate not run (use --gpu-only on the VM)")
            return 0
    if not torch.cuda.is_available():
        print("FAIL: --gpu-only requires CUDA")
        return 1
    cubin, tmp = resolve_cubin(args.cubin)
    try:
        run_gpu_suite(cubin)
        if not args.kernel_only:
            if run_installed_both(cubin) != 0:
                return 1
        if args.mutants and run_kernel_mutants(cubin) != 0:
            return 1
    finally:
        if tmp is not None:
            tmp.cleanup()
    if not args.kernel_only:
        print("FI_MOE_ROUTE_FI GPU GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
