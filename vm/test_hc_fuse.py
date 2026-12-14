#!/usr/bin/env python3
"""Checks for FI_HC_FUSE (vm/patch_vllm_hc_fuse.py).

CPU (no Triton needed; always run unless --gpu-only):
  1. The generated module compiles; shape predicate (M=1..8 fused, 0 and 9+ fall back).
  2. All vm/patch_vllm_*.py applied in sorted filename order to a scratch copy of the pinned
     vLLM tree (ref_repos/vllm HEAD), twice: every patch succeeds, the second pass is a no-op,
     every changed or new file py_compiles. A missing anchor and an unmarked partial edit
     are both rejected before any write.
  3. A tile-level torch emulation of the two kernels (same grid, slice, group, mask and
     reduction structure; rows >= M and pad weight rows poisoned with NaN) against the stock
     vLLM HC math and an FP64 reference, for the five call shapes, plus a
     cancellation counterexample and an overflowing-RMS case.
  4. Emulation invariance: rows of M=1..8 calls equal the M=8 rows, and a token's bits do not
     depend on its row position or on the other rows.
GPU (--gpu-only makes every item mandatory: it FAILS without CUDA, Triton, or the INSTALLED
patched vLLM module; the default run may skip the GPU section):
  5. Installed kernels vs the installed stock chain (hc_combine_norm, CuTe hc_down_silu,
     hc_up_gate_mix_small_m) and FP64: residual bits equal, error bounds, elementwise
     injection bound, cancellation case. Per-row invariance over M=1..8 and every row
     position, determinism, poisoned backing rows, PDL on and off.
  6. The patched GatedResidual entry points: M=8 goes through FI_HC_FUSE, M=9 does not and
     matches the stock chain bitwise.
  7. CUDA graphs: chained calls through one owner, every replay snapshotted in stream order,
     PDL on and off, M=1 and M=8, counters back to zero; two graphs of one owner replayed
     concurrently on two streams.
  8. --bench: CUDA-graph time of 80 chained HC calls (distinct weights) vs the stock chain,
     with PDL on/off results checked bitwise.

Usage: python vm/test_hc_fuse.py [--cpu-only | --gpu-only] [--bench] [--quick]
  --quick: reduced GPU set, e.g. under `compute-sanitizer --tool memcheck`.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types

os.environ["FI_HC_FUSE"] = "1"  # read by the patched module at import

import torch

VM = Path(__file__).resolve().parent
REPO = VM.parent / "ref_repos" / "vllm"
PATCH_NAME = "patch_vllm_hc_fuse.py"
HC, HIDDEN, RANK, EPS = 4, 2048, 256, 1e-6
WIDTH = HC * HIDDEN
N_PAD_ROWS = 272  # merged down+inject weight rows in vLLM (260 used + 12 pad)
BF = torch.bfloat16
F32 = torch.float32

# Tolerances. Errors are measured against an
# FP64 evaluation of the same model math (only the BF16 residual stream materialization
# kept), normalized by the RMS of the FP64 result. The fused path may not be worse than
# REL_FACTOR times stock's own error, plus an absolute slack of SLACK.
REL_FACTOR = 1.5
SLACK = {"block_input": 5e-4, "lowrank": 5e-4, "injection": 5e-4}
MAX_NRMS = {"block_input": 1.5e-2, "lowrank": 1.5e-2, "injection": 1.5e-2}


def load_patch():
    spec = importlib.util.spec_from_file_location("patch_vllm_hc_fuse", VM / PATCH_NAME)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATCH = load_patch()


def stub_triton_module():
    """Exec MODULE_SOURCE with a stand-in Triton (kernels are never launched on CPU)."""

    class _Jit:
        def __call__(self, fn=None, **_):
            return fn if fn is not None else (lambda f: f)

    triton = types.ModuleType("triton")
    triton.jit = _Jit()
    triton.cdiv = lambda a, b: -(-a // b)
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    triton.language = tl
    saved = {k: sys.modules.get(k) for k in ("triton", "triton.language", "vllm.triton_utils")}
    sys.modules["triton"], sys.modules["triton.language"] = triton, tl
    sys.modules.pop("vllm.triton_utils", None)
    try:
        namespace = {"__name__": "fi_hc_fuse_cpu"}
        exec(compile(PATCH.MODULE_SOURCE, "fi_hc_fuse.py", "exec"), namespace)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return types.SimpleNamespace(**namespace)


CPU_MOD = None


def constants():
    global CPU_MOD
    if CPU_MOD is None:
        CPU_MOD = stub_triton_module()
    return CPU_MOD.KS, CPU_MOD.BN, CPU_MOD.BLOCK_M, CPU_MOD.BLOCK_D


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def make_case(kind, rows, seed, device="cpu", w_shared=False, scales=(3.0, 0.7, 12.0, 1.5)):
    """kind: attn (tensor block + injection), moe (gated shared + injection),
    mix (no pending combine, layer 0 / after PLE), final (final mixer: combine with
    injection, down without inject rows)."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(BF).to(device)

    case = {"kind": kind}
    # Residual streams of mixed scale per stream, like a mid-depth layer.
    stream_scale = torch.tensor(scales, dtype=torch.float64).repeat_interleave(HIDDEN)
    case["hs"] = (torch.randn(rows, WIDTH, generator=g, dtype=torch.float64) * stream_scale).to(BF).to(device)
    case["wn"] = rnd(HIDDEN if w_shared else WIDTH, scale=0.3)
    use_combine = kind != "final"
    n_out = RANK + HC if use_combine else RANK
    wd = rnd(N_PAD_ROWS if use_combine else RANK, WIDTH, scale=2.5 / WIDTH**0.5)
    if use_combine:
        wd[n_out:] = float("nan")  # pad rows must never be read
    case["wd"], case["n_out"] = wd, n_out
    case["wu"] = rnd(WIDTH, RANK, scale=4.0 / RANK**0.5)
    case["routed"] = case["shared"] = case["sgate"] = case["pinj"] = None
    if kind != "mix":
        case["routed"] = rnd(rows, HIDDEN, scale=2.0)
        case["pinj"] = rnd(rows, HC, scale=3.0)
    if kind == "moe":
        case["shared"] = rnd(rows, HIDDEN, scale=1.5)
        case["sgate"] = rnd(rows, 1, scale=2.0)
    return case


ROW_KEYS = ("hs", "routed", "shared", "sgate", "pinj")


def prefix(case, rows):
    out = dict(case)
    for key in ROW_KEYS:
        if case[key] is not None:
            out[key] = case[key][:rows].contiguous()
    return out


def select_rows(case, order):
    out = dict(case)
    index = torch.tensor(order, device=case["hs"].device)
    for key in ROW_KEYS:
        if case[key] is not None:
            out[key] = case[key].index_select(0, index).contiguous()
    return out


def to_device(case, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in case.items()}


# ---------------------------------------------------------------------------
# Stock vLLM math (hc_combine_norm -> merged down GEMM (BF16 out) -> hc_silu ->
# up GEMM with FP32 gate -> sigmoid -> stream mean), and an FP64 reference.
# ---------------------------------------------------------------------------
def combine(case, dtype):
    hs = case["hs"]
    if case["routed"] is None:
        return hs
    blk = case["routed"].to(dtype)
    if case["shared"] is not None:
        blk = blk + torch.sigmoid(case["sgate"].to(dtype)) * case["shared"].to(dtype)
    scale = 2.0 * torch.sigmoid(case["pinj"].to(dtype) / HC)  # [M, HC]
    out = hs.to(dtype).view(-1, HC, HIDDEN) + blk[:, None, :] * scale[:, :, None]
    return out.reshape(hs.shape).to(BF)  # the residual stream is materialized in BF16


def model_math(case, dtype, round_bf16):
    """dtype=float32 with BF16 roundings: stock vLLM. dtype=float64 without: reference."""
    rnd = (lambda t: t.to(BF).to(dtype)) if round_bf16 else (lambda t: t)
    out = combine(case, dtype)
    o = out.to(dtype).view(-1, HC, HIDDEN)
    wn = case["wn"].to(dtype)
    wn = wn.repeat(HC) if wn.numel() == HIDDEN else wn
    rrms = torch.rsqrt(o.square().mean(-1, keepdim=True) + EPS)
    y = o * rrms
    y = y + y * wn.view(HC, HIDDEN)
    xn = rnd(y.reshape(-1, WIDTH))
    down = rnd(xn @ case["wd"][: case["n_out"]].to(dtype).T)
    low = down[:, :RANK]
    z = low / HC
    lowrank = rnd(z * torch.sigmoid(z))
    gate = lowrank @ case["wu"].to(dtype).T  # stock small-M keeps the gate in FP32
    mixed = (torch.sigmoid(gate) * xn).view(-1, HC, HIDDEN)
    total = ((mixed[:, 0] + mixed[:, 1]) + mixed[:, 2]) + mixed[:, 3]
    block_input = rnd(total * (1.0 / HC))
    inj = down[:, RANK:] if case["n_out"] > RANK else None
    # Magnitude of the injection dot's terms, for an FP32-accumulation error bound.
    scale = (xn.abs() @ case["wd"][RANK : case["n_out"]].to(dtype).abs().T) if inj is not None else None
    return {"hidden": out, "block_input": block_input, "lowrank": lowrank, "injection": inj,
            "injection_scale": scale}


# ---------------------------------------------------------------------------
# Tile-level emulation of _fi_hc_down_kernel and _fi_hc_up_mix_kernel.
# Index expressions, masks, slice/group partition and reduction order follow
# the Triton source; only the arithmetic inside one tl.dot/tl.sum differs.
# ---------------------------------------------------------------------------
DOTS = ("bf16x2", "ieee")


def emulate(case, dot="bf16x2"):
    KS, BN, BLOCK_M, BLOCK_D = constants()
    hs = case["hs"]
    dev = hs.device
    M = hs.shape[0]
    rank, hc, n_out, hidden = RANK, HC, case["n_out"], HIDDEN
    width = hc * hidden
    S, SPS = width // KS, hidden // KS
    G = -(-n_out // BN)
    NPAD = G * BN
    nan = float("nan")
    rows = torch.arange(BLOCK_M, device=dev)
    mm = rows < M
    mmk = mm[:, None]

    def pad(t):  # rows >= M hold NaN: any unmasked read would poison the result
        p = torch.full((BLOCK_M, *t.shape[1:]), nan, dtype=t.dtype, device=dev)
        p[:M] = t
        return p

    def ld(t, mask):  # masked load, other=0
        return torch.where(mask, t, torch.zeros((), dtype=t.dtype, device=dev))

    hs_p = pad(hs)
    has_block = case["routed"] is not None
    if has_block:
        blk_p = pad(case["routed"])
        sh_p = pad(case["shared"]) if case["shared"] is not None else None
        sg_p = pad(case["sgate"]) if case["shared"] is not None else None
        pinj_p = pad(case["pinj"]) if case["pinj"] is not None else None
    wn, wd, wu = case["wn"], case["wd"], case["wu"]
    w_shared = wn.numel() == hidden

    part = torch.full((S * BLOCK_M * NPAD,), nan, dtype=F32, device=dev)
    ssqb = torch.full((G * S * BLOCK_M,), nan, dtype=F32, device=dev)
    rrms = torch.full((BLOCK_M * hc,), nan, dtype=F32, device=dev)
    out = torch.full((M * width,), nan, dtype=BF, device=dev) if has_block else None
    u = torch.full((M * rank,), nan, dtype=BF, device=dev)
    inj = torch.full((M * hc,), nan, dtype=BF, device=dev) if n_out > rank else None
    m_idx = rows[:M]

    # ---- K1, grid (S, G); the epilogue runs once per group after all S CTAs.
    for g in range(G):
        offs_n = g * BN + torch.arange(BN, device=dev)
        nmask = offs_n < n_out
        for j in range(S):
            stream = j // SPS
            offs_k = j * KS + torch.arange(KS, device=dev)
            offs_h = (j % SPS) * KS + torch.arange(KS, device=dev)
            w = ld(wd[offs_n.clamp(max=wd.shape[0] - 1)][:, offs_k], nmask[:, None])
            wnv = (wn[offs_h] if w_shared else wn[offs_k]).float()
            res = ld(hs_p[:, offs_k], mmk)
            if has_block:
                blk = ld(blk_p[:, offs_h], mmk)
                if sh_p is not None:
                    sh = ld(sh_p[:, offs_h], mmk)
                    sg = torch.sigmoid(ld(sg_p[:, 0], mm).float())
                    blk = blk.float() + sg[:, None] * sh.float()
                if pinj_p is not None:
                    p = ld(pinj_p[:, stream], mm).float()
                    blk = blk.float() * (2.0 * torch.sigmoid(p / hc))[:, None]
                o = (res.float() + blk.float()).to(BF)
                if g == 0:
                    out[(m_idx[:, None] * width + offs_k[None, :]).flatten()] = o[:M].flatten()
            else:
                o = res.to(BF)
            of = o.float()
            ssq = (of * of).sum(1)
            v = of + of * wnv[None, :]
            if dot == "ieee":
                acc = v @ w.float().T
            else:
                hi = v.to(BF).float()
                lo = (v - hi).to(BF).float()
                acc = hi @ w.float().T + lo @ w.float().T
            pi = (j * BLOCK_M + m_idx[:, None]) * NPAD + offs_n[None, :]
            part[pi.flatten()] = acc[:M].flatten()
            ssqb[(g * S + j) * BLOCK_M + m_idx] = ssq[:M]
        tot = torch.zeros(BLOCK_M, BN, dtype=F32, device=dev)
        for s in range(hc):
            t = torch.zeros(BLOCK_M, dtype=F32, device=dev)
            p = torch.zeros(BLOCK_M, BN, dtype=F32, device=dev)
            for jj in range(SPS):
                js = s * SPS + jj
                t = t + ld(ssqb[(g * S + js) * BLOCK_M + rows], mm)
                p = p + ld(part[(js * BLOCK_M + rows[:, None]) * NPAD + offs_n[None, :]], mmk)
            r = torch.rsqrt(t / hidden + EPS)
            tot = tot + torch.where(r[:, None] == 0, torch.zeros((), device=dev), r[:, None] * p)
            if g == 0:
                rrms[m_idx * hc + s] = r[:M]
        low = tot.to(BF)
        z = low.float() / hc
        uu = (z * torch.sigmoid(z)).to(BF)
        lowcols = offs_n < rank
        idx = (m_idx[:, None] * rank + offs_n[None, :].clamp(max=rank - 1))[:, lowcols]
        u[idx.flatten()] = uu[:M][:, lowcols].flatten()
        if inj is not None:
            ic = (offs_n >= rank) & (offs_n < n_out)
            idx = (m_idx[:, None] * hc + (offs_n - rank)[None, :].clamp(min=0))[:, ic]
            inj[idx.flatten()] = low[:M][:, ic].flatten()

    # ---- K2, grid (hidden / BLOCK_D)
    xsrc = out.view(M, width) if has_block else hs
    x_p = pad(xsrc)
    u_p = pad(u.view(M, rank))
    rr_p = rrms.view(BLOCK_M, hc)
    y = torch.full((M, hidden), nan, dtype=BF, device=dev)
    uu = ld(u_p, mmk).float()
    for pid in range(hidden // BLOCK_D):
        offs_d = pid * BLOCK_D + torch.arange(BLOCK_D, device=dev)
        vals = []
        for s in range(hc):
            w = wu[s * hidden + offs_d].float()
            nw = (wn[offs_d] if w_shared else wn[s * hidden + offs_d]).float()
            gate = uu @ w.T
            r = ld(rr_p[:, s], mm)
            x = ld(x_p[:, s * hidden + offs_d], mmk).float()
            yy = x * r[:, None]
            yy = yy + yy * nw[None, :]
            xn = yy.to(BF).float()
            vals.append(torch.sigmoid(gate) * xn)
        mixed = ((vals[0] + vals[1]) + vals[2]) + vals[3]
        y[:, offs_d] = (mixed * (1.0 / hc)).to(BF)[:M]
    return {
        "hidden": out.view(M, width) if has_block else hs,
        "block_input": y,
        "lowrank": u.view(M, rank),
        "injection": inj.view(M, hc) if inj is not None else None,
    }


def nrms_err(a, ref):
    ref = ref.double()
    return ((a.double() - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30)).item()


def max_rel_err(a, ref):
    ref = ref.double()
    return ((a.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def bf16_ulp(x):
    x = x.double().abs()
    exp = torch.floor(torch.log2(x.clamp_min(2.0**-126)))
    return torch.pow(2.0, exp - 7)


def bits(t):
    return t.view(torch.int16) if t.dtype == BF else t


def same_bits(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(bits(a), bits(b))


KEYS = ("hidden", "block_input", "lowrank", "injection")


def check_accuracy(label, fused, case, report, stock=None):
    """fused/stock: dicts on any device. stock defaults to the torch model of stock math.
    Asserts (a) nrms error vs FP64 within REL_FACTOR * stock + SLACK and MAX_NRMS,
    (b) every injection logit within 1 BF16 ulp of FP64 plus 1e-5 of the sum of |terms|
        (covers FP32 accumulation and the 2^-18 two-term split residual),
    (c) the residual stream bitwise equal to stock's."""
    case = to_device(case, "cpu")
    fused = {k: (v.cpu() if v is not None else None) for k, v in fused.items()}
    stock = model_math(case, F32, True) if stock is None else {
        k: (v.cpu() if v is not None else None) for k, v in stock.items()}
    exact = model_math(case, torch.float64, False)
    failures = []
    for key in ("block_input", "lowrank", "injection"):
        if exact[key] is None:
            if fused.get(key) is not None:
                failures.append(f"unexpected {key}")
            continue
        if not torch.isfinite(fused[key].float()).all():
            failures.append(f"non-finite {key}")
            continue
        ef, es = nrms_err(fused[key], exact[key]), nrms_err(stock[key], exact[key])
        bound = REL_FACTOR * es + SLACK[key]
        good = ef <= bound and ef <= MAX_NRMS[key]
        if not good:
            failures.append(f"{key} nrms {ef:.2e} > bound {bound:.2e}")
        report.append(f"  {label:<16} {key:<12} fused nrms {ef:.2e} (max {max_rel_err(fused[key], exact[key]):.2e})"
                      f"  stock nrms {es:.2e} (max {max_rel_err(stock[key], exact[key]):.2e})  {'ok' if good else 'FAIL'}")
    if exact["injection"] is not None and fused.get("injection") is not None:
        err = (fused["injection"].double() - exact["injection"]).abs()
        allowed = bf16_ulp(exact["injection"]) + 1e-5 * exact["injection_scale"] + 1e-30
        worst = (err / allowed).max().item()
        serr = ((stock["injection"].double() - exact["injection"]).abs() / allowed).max().item()
        report.append(f"  {label:<16} injection    elementwise: fused worst {worst:.2f} ulp-bound, stock {serr:.2f}")
        if worst > 1.0:
            failures.append(f"injection elementwise error {worst:.2f} x (1 ulp + fp32 term)")
    same = same_bits(fused["hidden"], stock["hidden"])
    report.append(f"  {label:<16} residual     bitwise equal to stock: {same}")
    if not same:
        failures.append("residual stream differs from stock")
    return [f"{label}: {f}" for f in failures]


def cancellation_case(device="cpu"):
    """A counterexample, embedded in stream 0 of a mix() call (M=1):
    residual [1, 1, 0.125], norm offsets [0, 1/256, 0], injection weights [1, -1, 0].
    Stock: -0.125; FP64: -0.12445; a BF16 cast before the 1/rms scale gives 0."""
    case = make_case("mix", 1, seed=0)
    case["hs"] = torch.zeros(1, WIDTH, dtype=BF)
    case["hs"][0, :3] = torch.tensor([1.0, 1.0, 0.125])
    case["wn"] = torch.zeros(WIDTH, dtype=BF)
    case["wn"][1] = 1.0 / 256
    case["wd"][RANK : RANK + HC] = 0
    case["wd"][RANK, :3] = torch.tensor([1.0, -1.0, 0.0])
    return to_device(case, device)


# ---------------------------------------------------------------------------
# CPU tests
# ---------------------------------------------------------------------------
def test_module_and_predicate():
    compile(PATCH.MODULE_SOURCE, "fi_hc_fuse.py", "exec")
    constants()
    mod = CPU_MOD
    for m in range(0, 12):
        assert mod.fi_hc_eligible_shape(m, HC, HIDDEN, RANK) == (1 <= m <= 8), m
    assert not mod.fi_hc_eligible_shape(4, 3, HIDDEN, RANK)
    assert not mod.fi_hc_eligible_shape(4, HC, HIDDEN, 320)  # rank must be a power of two
    assert not mod.fi_hc_eligible_shape(4, HC, 2560 + 16, RANK)
    assert 'input_precision="ieee"' in PATCH.MODULE_SOURCE and "acc = tl.dot(lo, wt, acc)" in PATCH.MODULE_SOURCE
    print("[cpu] module compiles; predicate: M=1..8 fused, M=0 and M>=9 fall back")


def run_patch(root):
    return subprocess.run([sys.executable, str(VM / PATCH_NAME), "--root", str(root)],
                          capture_output=True, text=True)


def apply_all(names, base, work, tmp):
    """Apply `names` in order twice to a copy of `base`; return the final snapshot."""
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(base, work)
    env = dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1")
    for attempt in (1, 2):
        for name in names:
            run = subprocess.run([sys.executable, str(VM / name)], env=env, cwd=str(tmp),
                                 capture_output=True, text=True)
            text = (run.stdout + run.stderr).strip()
            assert run.returncode == 0, f"{name} pass {attempt} failed:\n{text[-1500:]}"
            if attempt == 2:
                assert "already" in text.lower(), f"{name} not idempotent:\n{text[-600:]}"
        snapshot = {p.relative_to(work): p.read_bytes() for p in work.rglob("*.py")}
        if attempt == 1:
            first = snapshot
    assert snapshot == first, "second pass changed files"
    return snapshot


def test_compose(exclude=()):
    if not (REPO / ".git").exists():
        print("[cpu] SKIP compose: ref_repos/vllm not present")
        return
    names = sorted(p.name for p in VM.glob("patch_vllm_*.py") if p.name not in exclude)
    assert PATCH_NAME in names
    with tempfile.TemporaryDirectory(prefix="hcf_compose_") as tmp:
        tmp = Path(tmp)
        base = tmp / "orig"
        base.mkdir()
        archive = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "vllm"],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(base)], input=archive, check=True)
        work = tmp / "work"
        try:
            snapshot = apply_all(names, base, work, tmp)
        except AssertionError as error:
            others = [n for n in names if n != PATCH_NAME]
            try:
                apply_all(others, base, tmp / "without", tmp)
            except AssertionError as error2:
                raise AssertionError(
                    f"composition fails WITHOUT {PATCH_NAME} too (a conflict among the other "
                    f"patches; use --compose-exclude to isolate it):\n{error2}") from None
            raise AssertionError(f"{PATCH_NAME} breaks the composition:\n{error}") from None
        changed = []
        for rel, data in snapshot.items():
            orig = base / rel
            if not orig.exists() or orig.read_bytes() != data:
                changed.append(rel)
                py_compile.compile(str(work / rel), doraise=True,
                                   cfile=str(tmp / "pyc" / (str(rel).replace("/", "_") + "c")))
        hyper = (work / "vllm" / PATCH.HYPER).read_text()
        assert hyper.count("return fi_hc_fuse(") == 2 and hyper.count("from .ops.fi_hc_fuse import") == 1
        assert hyper.splitlines().count(PATCH.MARKER) == 1
        assert (work / "vllm" / PATCH.MODULE).read_text() == PATCH.MODULE_SOURCE
        hc_ops = (work / "vllm" / "models/qwen4_exp/nvidia/ops/hc.py").read_text()
        assert 'os.environ.get("FI_BI_M8") == "1" and 1 <= num_tokens <= 8' in hc_ops
        # Missing anchor: rejected, nothing written.
        original = (base / "vllm" / PATCH.HYPER).read_text()
        broken = tmp / "broken"
        shutil.copytree(base, broken)
        target = broken / "vllm" / PATCH.HYPER
        target.write_text(original.replace("        xn = grouped_gemma_rmsnorm(\n", "        xn = None\n", 1))
        run = run_patch(broken / "vllm")
        assert run.returncode == 1 and "matched 0 times" in run.stderr, run.stderr
        assert not (broken / "vllm" / PATCH.MODULE).exists(), "module written despite a missing anchor"
        # Unmarked partial edit (import only): rejected, not duplicated, nothing written.
        before, after = PATCH.EDITS[0][1], PATCH.EDITS[0][2]
        partial = original.replace(before, after, 1)
        target.write_text(partial)
        run = run_patch(broken / "vllm")
        assert run.returncode == 1 and "without" in run.stderr, run.stderr
        assert target.read_text() == partial and not (broken / "vllm" / PATCH.MODULE).exists()
        # Marked file with a duplicated import or call site: rejected by the fragment counts.
        fi_import = after[: after.index("from .ops.hc import (")]
        for doubled in (hyper.replace(fi_import, fi_import + fi_import, 1),
                        hyper.replace(PATCH.EDITS[1][2], PATCH.EDITS[1][2].replace(
                            "        xn = grouped_gemma_rmsnorm(\n",
                            "        if FI_HC_FUSE and fi_hc_fuse_supported(self, hidden_states, None, None):\n"
                            "            return fi_hc_fuse(self, hidden_states, None, None)\n"
                            "        xn = grouped_gemma_rmsnorm(\n"), 1)):
            assert doubled != hyper
            target.write_text(doubled)
            run = run_patch(broken / "vllm")
            assert run.returncode == 1 and ("restore the pinned file" in run.stderr
                                            or "matched 0 times" in run.stderr), run.stderr
            assert target.read_text() == doubled
    print(f"[cpu] compose: {len(names)} patches in sorted order {names}"
          + (f" (excluded: {sorted(exclude)})" if exclude else ""))
    print(f"      applied twice (second pass no-op), {len(changed)} changed/new files py_compile OK; "
          "missing anchor, unmarked partial edit and duplicated edit all rejected before any write")


def test_numerics_cpu(rows=4):
    report, failures = [], []
    for dot in DOTS:
        for kind in ("attn", "moe", "mix", "final"):
            case = make_case(kind, rows, seed=11 + len(kind))
            failures += check_accuracy(f"{kind}/{dot}", emulate(case, dot), case, report)
        case = make_case("attn", rows, seed=5, w_shared=True)
        failures += check_accuracy(f"attn_wsh/{dot}", emulate(case, dot), case, report)
    print(f"[cpu] emulated fused math (both dot modes) vs stock vs FP64 (M={rows}):")
    print("\n".join(report))
    assert not failures, failures


def test_cancellation_and_overflow_cpu():
    case = cancellation_case()
    stock = model_math(case, F32, True)
    exact = model_math(case, torch.float64, False)
    s, e = (float(x["injection"][0, 0]) for x in (stock, exact))
    assert abs(s + 0.125) < 1e-9 and abs(e + 0.12445) < 1e-4, (s, e)
    line = []
    for dot in DOTS:
        f = float(emulate(case, dot)["injection"][0, 0])
        assert abs(f - e) <= float(bf16_ulp(torch.tensor(e))), (dot, f, e)
        line.append(f"{dot} {f:.6f}")
    print(f"[cpu] cancellation case: injection fused {', '.join(line)}; stock {s:.6f}; FP64 {e:.6f}")
    # Stream 2 holds 2e38 (finite in BF16) against positive down weights: its FP32 sum of
    # squares and its unscaled partial dots overflow, and stock zeroes the stream
    # (rrms = 0). Stream 0 is large but finite. Fused must be finite and agree with stock.
    report = []
    for kind, dot in (("moe", "bf16x2"), ("mix", "bf16x2"), ("moe", "ieee")):
        case = make_case(kind, 2, seed=31, scales=(3e17, 0.7, 1.0, 1.5))
        case["hs"][:, 2 * HIDDEN : 3 * HIDDEN] = 2e38
        case["wd"][: case["n_out"], 2 * HIDDEN : 3 * HIDDEN] = 0.03
        fused = emulate(case, dot)
        stock = model_math(case, F32, True)
        for key in ("block_input", "lowrank", "injection"):
            assert torch.isfinite(fused[key].float()).all(), (kind, key)
            assert torch.isfinite(stock[key].float()).all(), (kind, key)
            err = nrms_err(fused[key], stock[key])
            report.append(f"{kind}/{dot}/{key} {err:.1e}")
            assert err < 2e-2, (kind, key, err)
    print("[cpu] overflowing-RMS case finite and within 2e-2 nrms of stock: " + ", ".join(report))


def position_orders(max_m=8):
    """(M, position) layouts that put token 0 at every row of every M; fillers are 1..8."""
    for m in range(1, max_m + 1):
        for pos in range(m):
            fill = list(range(1, m))
            yield m, pos, fill[:pos] + [0] + fill[pos:]


def check_invariance(run, case8, pool, kinds_label, positions=True):
    """run(case) -> dict. Prefix rows of M=1..8 vs M=8, and token 0 of `pool` at every
    row position vs alone."""
    full = run(case8)
    for rows in range(1, 9):
        part = run(prefix(case8, rows))
        for key in KEYS:
            if part[key] is not None or full[key] is not None:
                assert same_bits(part[key], None if full[key] is None else full[key][:rows]), \
                    (kinds_label, "prefix", rows, key)
    if not positions:
        return
    alone = run(select_rows(pool, [0]))
    for m, pos, order in position_orders():
        got = run(select_rows(pool, order))
        for key in KEYS:
            if alone[key] is None:
                continue
            assert same_bits(got[key][pos : pos + 1], alone[key]), (kinds_label, "position", m, pos, key)


def test_batch_invariance_cpu():
    torch.set_num_threads(1)
    for kind in ("moe", "final"):
        case = make_case(kind, 8, seed=101)
        pool = make_case(kind, 9, seed=202)
        check_invariance(emulate, case, pool, kind, positions=(kind == "moe"))
    case, pool = make_case("attn", 8, seed=103), make_case("attn", 9, seed=203)
    check_invariance(lambda c: emulate(c, "ieee"), case, pool, "attn/ieee", positions=False)
    print("[cpu] emulation: M=1..8 prefix rows equal the M=8 rows (moe, final); token bits equal "
          "at every row position of every M (moe); NaN-poisoned rows and pad weight rows never read")


# ---------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------
class GateSkip(Exception):
    pass


def gpu_requirements():
    if not torch.cuda.is_available():
        raise GateSkip("CUDA not available")
    try:
        import triton  # noqa: F401
    except ImportError as error:
        raise GateSkip(f"triton not importable: {error}") from error
    if os.environ.get("VLLM_BATCH_INVARIANT", "0") not in ("", "0"):
        raise GateSkip("VLLM_BATCH_INVARIANT is set: FI_HC_FUSE defers to stock by design")
    try:
        from vllm.models.qwen4_exp.nvidia import hyperconnection as hyper
        from vllm.models.qwen4_exp.nvidia.ops import fi_hc_fuse as mod
    except Exception as error:  # noqa: BLE001
        raise GateSkip(f"installed patched vLLM module not importable: {type(error).__name__}: {error}") from error
    if mod.FI_HC_FUSE is not True or getattr(hyper, "FI_HC_FUSE", None) is not True:
        raise GateSkip("FI_HC_FUSE not active in the installed modules")
    if open(mod.__file__).read() != PATCH.MODULE_SOURCE:
        raise GateSkip(f"installed {mod.__file__} differs from this patch's MODULE_SOURCE")
    return mod, hyper


def stock_ops():
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        GatedSharedMoEOutput,
        grouped_gemma_rmsnorm,
        hc_combine_norm,
        hc_silu,
    )

    def block_of(c):
        if c["routed"] is None:
            return None
        if c["shared"] is None:
            return c["routed"]
        return GatedSharedMoEOutput(c["routed"], c["shared"], c["sgate"])

    def run(c):
        """The stock sm_120 chain for M <= 32 (no FI_BI_M8 padding): combine+norm (or the
        grouped norm for mix()), CuTe down+SiLU (final mixer: Linear + hc_silu), CuTe up+mix."""
        if c["routed"] is None:
            hidden, xn = c["hs"], grouped_gemma_rmsnorm(c["hs"], c["wn"], EPS, HC)
        else:
            hidden, xn = hc_combine_norm(c["hs"], block_of(c), c["pinj"], c["wn"], EPS, HC)
        if c["n_out"] > RANK:
            low, inj = hc_down_silu(xn, c["wd"], RANK, HC)
        else:
            low, inj = hc_silu(torch.nn.functional.linear(xn, c["wd"]), HC), None
        block_input = hc_up_gate_mix_small_m(low, xn, c["wu"])
        return {"hidden": hidden, "block_input": block_input, "lowrank": low, "injection": inj}

    return run, block_of


def run_fused(mod, case, counters, use_pdl=None, dot=None):
    out, y, inj, low = mod.fi_hc_fused_tensors(
        case["hs"], case["routed"], case["shared"], case["sgate"], case["pinj"],
        case["wn"], case["wd"], case["wu"], rank=RANK, hc=HC, n_out=case["n_out"], eps=EPS,
        counters=counters, use_pdl=use_pdl, dot=dot)
    return {"hidden": out, "block_input": y, "lowrank": low, "injection": inj}


def poisoned(case, rows, backing=16):
    """Row-dependent inputs as [:rows] views of NaN-filled 16-row backings."""
    out = dict(case)
    for key in ROW_KEYS:
        if case[key] is not None:
            t = case[key][:rows]
            store = torch.full((backing, *t.shape[1:]), float("nan"), dtype=t.dtype, device=t.device)
            store[:rows] = t
            out[key] = store[:rows]
    return out


def gpu_kernel_checks(mod, dev, quick):
    stock_run, _ = stock_ops()
    counters = torch.zeros(mod.COUNTER_SLOTS, dtype=torch.int32, device=dev)
    report, failures = [], []
    shapes = [("moe", False), ("final", False)] if quick else \
        [("attn", False), ("attn", True), ("moe", False), ("mix", False), ("final", False)]
    for (kind, w_shared), dot in [(shape, dot) for dot in DOTS for shape in shapes]:
        label = kind + ("_wsh" if w_shared else "") + "/" + dot
        case = make_case(kind, 8, seed=7 + len(kind), device=dev, w_shared=w_shared)
        stock_case = dict(case)
        stock_case["wd"] = case["wd"].nan_to_num(0.0)  # stock reads only the first n_out rows anyway
        for pdl in (True, False):
            run = lambda c, pdl=pdl, dot=dot: run_fused(mod, c, counters, use_pdl=pdl, dot=dot)  # noqa: E731
            pool = make_case(kind, 9, seed=300 + len(kind), device=dev, w_shared=w_shared)
            pool["wd"], pool["wn"], pool["wu"] = case["wd"], case["wn"], case["wu"]
            check_invariance(run, case, pool, f"{label} pdl={pdl}", positions=not quick or kind == "moe")
            ref = run(case)
            for _ in range(5):
                again = run(case)
                assert all(same_bits(again[k], ref[k]) for k in KEYS), f"{label}: run-to-run difference"
            for rows in (1, 8):
                got = run(poisoned(case, rows))
                assert all(same_bits(got[k], None if ref[k] is None else ref[k][:rows]) for k in KEYS), \
                    f"{label}: poisoned backing rows changed M={rows}"
            if pdl:
                pdl_ref = ref
            else:
                assert all(same_bits(ref[k], pdl_ref[k]) for k in KEYS), f"{label}: PDL on/off differ"
        for rows in (1, 4, 8):
            c = prefix(case, rows)
            failures += check_accuracy(f"{label} M={rows}", run_fused(mod, c, counters, dot=dot), c, report,
                                       stock=stock_run(prefix(stock_case, rows)))
        assert int(counters.abs().sum()) == 0, "arrival counters not reset"
    case = cancellation_case(dev)
    s = float(stock_run(dict(case, wd=case["wd"].nan_to_num(0.0)))["injection"][0, 0])
    e = float(model_math(to_device(case, "cpu"), torch.float64, False)["injection"][0, 0])
    for dot in DOTS:
        f = float(run_fused(mod, case, counters, dot=dot)["injection"][0, 0])
        report.append(f"  cancellation/{dot:<6} injection fused {f:.6f}  stock {s:.6f}  FP64 {e:.6f}")
        if abs(f - e) > float(bf16_ulp(torch.tensor(e))):
            failures.append(f"cancellation case ({dot}) outside 1 ulp of FP64")
    print("[gpu] installed kernels: invariance (prefix and every row position, PDL on/off), "
          "determinism, poisoned rows; accuracy vs installed stock chain and FP64:")
    print("\n".join(report))
    assert not failures, failures


def build_gated_residual(case, use_combine, dev):
    """Real GatedResidual if it can be constructed here; otherwise the same object built
    without __init__ (flags computed as __init__ does on this GPU). Either way the patched
    mix/combine_and_mix methods are the code under test."""
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
    from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm, HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_up_gate_mix_small_m_supported

    cfg = HyperConnectionConfig(hc_count=HC, hidden_size=HIDDEN, params_dtype=BF, hc_lowrank=RANK,
                                rms_norm_eps=EPS, hc_per_branch_norm=True)
    how = "GatedResidual.__init__"
    try:
        from vllm.config import VllmConfig, set_current_vllm_config

        with set_current_vllm_config(VllmConfig()), torch.device(dev):
            module = GatedResidual(cfg, use_combine=use_combine, prefix="fi_test")
    except Exception as error:  # noqa: BLE001
        how = f"manual construction ({type(error).__name__} in __init__)"
        module = GatedResidual.__new__(GatedResidual)
        torch.nn.Module.__init__(module)
        module.config, module.hc_lowrank, module.hc_count = cfg, RANK, HC
        module.hidden_size, module.use_combine = HIDDEN, use_combine
        module.hc_norm = GroupedGemmaRMSNorm(WIDTH, eps=EPS, group_size=HIDDEN, dtype=BF).to(dev)
        down_cls = MergedColumnParallelLinear if use_combine else ReplicatedLinear
        down = down_cls.__new__(down_cls)
        torch.nn.Module.__init__(down)
        down.weight = torch.nn.Parameter(torch.empty(case["wd"].shape, dtype=BF, device=dev), requires_grad=False)
        up = ReplicatedLinear.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(up)
        up.weight = torch.nn.Parameter(torch.empty(WIDTH, RANK, dtype=BF, device=dev), requires_grad=False)
        if use_combine:
            module.input_mix_weight_down_block_inject = down
            module.pad_size = (-(RANK + HC)) % 16
            module._use_hc_down_silu = torch.cuda.get_device_capability(dev) >= (9, 0)
            module._use_hc_down_silu_triton = False
            module._hc_down_triton_max_m = 32
        else:
            module.input_mix_weight_down = down
        module._use_hc_down_silu_sm100 = False
        module.input_mix_weight_up = up
        module._use_hc_up_gate_mix_small_m = hc_up_gate_mix_small_m_supported(up.weight, HC)
        module._use_hc_up_gate_mix_tcgen05 = False
        module._use_hc_up_gate_mix_triton = False
        module._sm100_down_min_m = 9
    down = module.input_mix_weight_down_block_inject if use_combine else module.input_mix_weight_down
    with torch.no_grad():
        down.weight.copy_(case["wd"].nan_to_num(0.0))
        module.input_mix_weight_up.weight.copy_(case["wu"])
        module.hc_norm.weight.copy_(case["wn"])
    return module, how


def gpu_entry_points(mod, hyper, dev):
    stock_run, block_of = stock_ops()
    calls = []
    original = hyper.fi_hc_fuse

    def counting(*args):
        calls.append(args[1].shape[0])
        return original(*args)

    hyper.fi_hc_fuse = counting
    lines = []
    try:
        for kind, method in (("moe", "combine_and_mix"), ("attn", "combine_and_mix"), ("mix", "mix"),
                             ("final", "combine_and_mix")):
            case9 = make_case(kind, 9, seed=900 + len(kind), device=dev)
            case9["wd"] = case9["wd"].nan_to_num(0.0)
            module, how = build_gated_residual(case9, kind != "final", dev)
            for rows in (8, 9) if (kind != "final" or how == "GatedResidual.__init__") else (8,):
                c = prefix(case9, rows)
                del calls[:]
                if method == "mix":
                    got = module.mix(c["hs"])
                else:
                    got = module.combine_and_mix(c["hs"], block_of(c), c["pinj"])
                got = dict(zip(("hidden", "block_input", "injection"), got))
                if rows == 8:
                    assert calls == [8], f"{kind}: M=8 did not take FI_HC_FUSE ({calls})"
                    ref = run_fused(mod, c, torch.zeros(mod.COUNTER_SLOTS, dtype=torch.int32, device=dev))
                else:
                    assert calls == [], f"{kind}: M=9 took FI_HC_FUSE"
                    ref = stock_run(c)
                if rows == 9 and kind == "final":
                    # The final mixer's stock down projection is vLLM's Linear dispatch, which
                    # the direct chain replaces with F.linear: compare numerically.
                    for key in ("hidden", "block_input"):
                        err = nrms_err(got[key].float(), ref[key].float())
                        assert err < 1e-2, f"final M=9 {key} nrms {err:.1e} vs the stock chain"
                    continue
                for key in ("hidden", "block_input", "injection"):
                    assert same_bits(got[key], ref[key]), f"{kind} M={rows} {method}: {key} differs from " \
                        + ("the direct fused call" if rows == 8 else "the stock chain")
            lines.append(f"  {kind:<6} {method:<16} M=8 fused (bitwise = direct fused call), M=9 stock "
                         f"({'numeric' if kind == 'final' else 'bitwise'} vs the stock chain); {how}")
    finally:
        hyper.fi_hc_fuse = original
    print("[gpu] patched GatedResidual entry points:")
    print("\n".join(lines))


def gpu_graphs(mod, dev, quick):
    """Chained calls through one owner inside one graph; every replay snapshotted."""
    chain_len = 6
    cases = [make_case("moe" if i % 2 else "attn", 8, seed=500 + i, device=dev) for i in range(chain_len)]

    def chain(owner, rows, pdl):
        hs = poisoned(cases[0], rows)["hs"]
        outs = []
        for case in cases:
            c = poisoned(case, rows)
            c["hs"] = hs
            r = run_fused(mod, c, mod._counters(owner, dev), use_pdl=pdl)
            hs = r["hidden"]
            outs += [r["hidden"], r["block_input"], r["injection"], r["lowrank"]]
        return outs

    def arena_zero():
        return all(int(ch.abs().sum()) == 0 for a in mod._ARENAS.values() for ch in a["chunks"])

    modes = []
    for rows in (1, 8):
        for pdl in (True, False):
            owner = types.SimpleNamespace()
            eager = [t.clone() for t in chain(owner, rows, pdl)]
            eager_counters = dict(owner._fi_hc_fuse_counters)
            arenas = len(mod._ARENAS)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    static = chain(owner, rows, pdl)
            torch.cuda.current_stream().wait_stream(stream)
            now = owner._fi_hc_fuse_counters
            assert now.keys() == eager_counters.keys() and all(now[k] is eager_counters[k] for k in now), \
                "capture cached counters in the eager per-stream cache"
            modes.append("arena" if len(mod._ARENAS) == arenas + 1 else "per-call counters")
            snaps = []
            for _ in range(5 if quick else 12):
                graph.replay()
                snaps.append([t.clone() for t in static])  # same stream: ordered after the replay
            torch.cuda.synchronize()
            for i, snap in enumerate(snaps):
                for a, b in zip(snap, eager):
                    assert same_bits(a, b), f"replay {i} differs (rows={rows}, pdl={pdl})"
            assert arena_zero() and all(int(t.abs().sum()) == 0 for t in eager_counters.values()), \
                "counters not reset after replays"
            del graph
    print(f"[gpu] CUDA graphs: {chain_len} chained calls through one owner, every replay bitwise equal to "
          f"eager, M=1 and M=8 (poisoned backing rows), PDL on/off, counters reset; capture counters: "
          f"{sorted(set(modes))}")
    if quick:
        return
    # Two graphs of the same owner replayed concurrently on two streams.
    owner = types.SimpleNamespace()
    graphs, statics, eagers = [], [], []
    for rows in (1, 8):
        eagers.append([t.clone() for t in chain(owner, rows, True)])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                statics.append(chain(owner, rows, True))
        torch.cuda.current_stream().wait_stream(stream)
        graphs.append(graph)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    snaps = [[], []]
    for _ in range(20):
        for i in (0, 1):
            with torch.cuda.stream(streams[i]):
                graphs[i].replay()
                snaps[i].append([t.clone() for t in statics[i]])
    torch.cuda.synchronize()
    for i in (0, 1):
        for n, snap in enumerate(snaps[i]):
            for a, b in zip(snap, eagers[i]):
                assert same_bits(a, b), f"concurrent replay {n} of graph {i} differs"
    assert arena_zero(), "counters not reset after concurrent replays"
    print("[gpu] two graphs of one owner replayed concurrently on two streams (20 x 2): all bitwise equal")


def test_gpu(bench, quick, required):
    try:
        mod, hyper = gpu_requirements()
    except GateSkip as reason:
        if required:
            raise AssertionError(f"[gpu] FAIL (--gpu-only requires it): {reason}") from None
        print(f"[gpu] SKIPPED: {reason}")
        return False
    dev = torch.device("cuda", torch.cuda.current_device())
    print(f"[gpu] {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"installed module {mod.__file__}")
    gpu_kernel_checks(mod, dev, quick)
    gpu_entry_points(mod, hyper, dev)
    gpu_graphs(mod, dev, quick)
    if bench and not quick:
        benchmark(mod, dev)
    return True


def benchmark(mod, dev, layers=80):
    """CUDA-graph time of `layers` chained HC applications with distinct weights (> L2)."""
    stock_run, _ = stock_ops()
    print(f"[bench] {layers} chained HC calls, distinct weights per call, CUDA graph, median of 20")
    cases = [make_case("moe" if i % 2 else "attn", 8, seed=1000 + i, device=dev) for i in range(layers)]
    for case in cases:
        case["wd"][case["n_out"]:] = 0
    counters = [torch.zeros(mod.COUNTER_SLOTS, dtype=torch.int32, device=dev) for _ in cases]

    def chain_fused(rows, pdl, dot="bf16x2"):
        hs = cases[0]["hs"][:rows]
        for case, cnt in zip(cases, counters):
            c = prefix(case, rows)
            c["hs"] = hs
            hs = run_fused(mod, c, cnt, use_pdl=pdl, dot=dot)["hidden"]
        return hs

    def chain_stock(rows, pdl):
        hs = cases[0]["hs"][:rows]
        for case in cases:
            c = prefix(case, rows)
            c["hs"] = hs
            hs = stock_run(c)["hidden"]
        return hs

    def timed(fn, rows, pdl):
        result = fn(rows, pdl).clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static = fn(rows, pdl)
        times = []
        for _ in range(20):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / layers)
        assert same_bits(static, result), "graph result differs from eager"
        return sorted(times)[len(times) // 2], result

    for rows in (1, 4, 8):
        t_pdl, r_pdl = timed(chain_fused, rows, True)
        t_nopdl, r_nopdl = timed(chain_fused, rows, False)
        assert same_bits(r_pdl, r_nopdl), "PDL on/off results differ"
        t_ieee, _ = timed(lambda r, p: chain_fused(r, p, "ieee"), rows, True)
        t_stock, r_stock = timed(chain_stock, rows, None)
        drift = nrms_err(r_pdl.float(), r_stock.float())
        print(f"  M={rows}: fused bf16x2 {t_pdl:.2f} us/HC (PDL), {t_nopdl:.2f} (no PDL), fused ieee "
              f"{t_ieee:.2f} (PDL), stock {t_stock:.2f}; residual after {layers} layers, fused vs stock "
              f"nrms {drift:.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu-only", action="store_true")
    group.add_argument("--gpu-only", action="store_true", help="the serving gate: GPU checks are mandatory")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--quick", action="store_true", help="reduced GPU set (compute-sanitizer)")
    parser.add_argument("--compose-exclude", action="append", default=[], metavar="PATCH",
                        help="leave a patch_vllm_*.py out of the composition check")
    args = parser.parse_args()
    if not args.gpu_only:
        test_module_and_predicate()
        test_compose(tuple(args.compose_exclude))
        test_numerics_cpu()
        test_cancellation_and_overflow_cpu()
        test_batch_invariance_cpu()
    gpu_ran = False
    if not args.cpu_only:
        gpu_ran = test_gpu(args.bench, args.quick, required=args.gpu_only)
    if args.gpu_only:
        print("GPU GATE PASSED")
    elif gpu_ran:
        print("ALL CHECKS PASSED (CPU and GPU)")
    else:
        print("CPU CHECKS PASSED" + ("" if args.cpu_only else " (GPU SKIPPED, not a serving gate)"))


if __name__ == "__main__":
    main()
