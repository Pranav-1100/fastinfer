"""CPU regression tests for K31: exact math, data layout, routing, loader helpers, vLLM patch, CUDA front end.

Run: python3 vm/test_k31.py --cpu   (or pytest reference/kernel31/test_reference.py). Needs numpy only;
the CUDA front-end check needs Homebrew LLVM clang with the NVPTX target and is skipped otherwise.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT / "engine/kernels"), str(ROOT / "vm")]
import reference as R  # noqa: E402
import fi_k31  # noqa: E402
import patch_vllm_k31 as P  # noqa: E402
from patch_vllm_k31 import CLASS, LOADER, MARKER, TARGET, transform  # noqa: E402

PIN = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"
REPO = ROOT / "ref_repos/vllm"
VM = ROOT / "vm"
GIT = ["git", "-C", str(REPO)]
SOURCE = ROOT / "engine/kernels/fi_moe_k31.cu"


def ok(msg):
    print(f"K31 CPU PASS {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
def cpu_codes():
    """All 16 e2m1 codes x 127 finite ue4m3 scales: kernel bit path == code * s * 2^-8, exact, normal."""
    table = R.kernel_table().astype(np.float64)
    want = R.E2M1[None, :] * R.decode_e4m3(np.arange(127))[:, None] * 2.0 ** -8
    assert np.array_equal(table[:127], want)
    nz = np.abs(want[want != 0])
    assert nz.min() >= 2.0 ** -18 and nz.max() <= 10.5        # bf16 normal range, no overflow
    # The raw bf16 of the bit trick for 0.5 is a subnormal (Marlin's assumption, checked on GPU by the probe).
    assert int(R.fp4_pair(0x1000)) & 0xFFFF == 0x0040
    # Pairs from one word: P_j = (code j, code j + 4).
    for j, p in enumerate(R.dequant_word(0x76543210, R.scale_bf16x2(0x38))):   # scale 1.0
        assert R.bf16_to_f64(int(p) & 0xFFFF) == R.E2M1[j] * 2.0 ** -8
        assert R.bf16_to_f64(int(p) >> 16) == R.E2M1[j + 4] * 2.0 ** -8
    # e4m3 decode sanity against known codes.
    assert R.decode_e4m3(0x38) == 1.0 and R.decode_e4m3(0x7E) == 448.0 and R.decode_e4m3(0x01) == 2.0 ** -9
    ok("e2m1 x ue4m3 bit-trick dequant exact for 16 x 127 codes")


def cpu_maps():
    a_map, b_map = R.unit_maps()
    covered = set()
    for s in range(8):
        a, b = a_map[s], b_map[s]
        assert set(a) == {(r, k) for r in range(16) for k in range(16)}
        assert set(b) == {(k, n) for k in range(16) for n in range(8)}
        # A column kk and B row kk carry the same physical k in every lane quad c.
        for (row, kk), (lane, k) in a.items():
            c = lane % 4
            assert any(b[(kk, n)][1] == k and b[(kk, n)][0] % 4 == c for n in range(8))
        ks = {k for (_, _), (_, k) in a.items()}
        assert len(ks) == 16 and not covered & ks
        covered |= ks
    assert covered == set(range(128))
    rng = np.random.default_rng(31)
    for trial in range(4):
        rb = rng.integers(0, 256, (16, 64), dtype=np.uint8)
        sb = rng.integers(0, 127, (16, 8), dtype=np.uint8)
        if trial == 3:
            rb[:, :8] = 0x88                                   # signed zeros
        x = R.round_bf16(rng.standard_normal((8, 128)) * 4)
        w = R.E2M1[R.unpack_fp4(rb)] * np.repeat(R.decode_e4m3(sb), 16, axis=1) * 2.0 ** -8
        d = R.emulate_unit(rb, sb, x)
        assert np.allclose(d, w @ x.T, rtol=1e-12, atol=1e-12)
    # Mutation: swapping the B permutation selectors must be detected.
    saved = R.SEL_LO, R.SEL_HI
    try:
        R.SEL_LO, R.SEL_HI = 0x5410, 0x5410
        bad = R.emulate_unit(rb, sb, x)
        assert not np.allclose(bad, w @ x.T, rtol=1e-6)
    finally:
        R.SEL_LO, R.SEL_HI = saved
    ok("fragment maps: 8 MMAs per 128-k unit form a bijection, A/B k maps agree, lane emulation == W@x")


def cpu_swizzle():
    rng = np.random.default_rng(7)
    for rows, kblocks in ((2 * R.I, R.H // 16), (R.H, R.I // 16)):
        raw = rng.integers(0, 127, (3, rows, kblocks), dtype=np.uint8)
        swz = R.swizzle_blockscale(raw)
        assert swz.shape == raw.shape                       # no padding at the Qwen4 shapes
        e, r, k = np.meshgrid(np.arange(3), np.arange(rows), np.arange(kblocks), indexing="ij")
        flat = swz.reshape(-1)
        assert np.array_equal(flat[R.scale_offset(e, r, k, rows, kblocks, True)], raw)
        assert np.array_equal(raw.reshape(-1)[R.scale_offset(e, r, k, rows, kblocks, False)], raw)
        # Each lane's two blocks (2c, 2c+1) are adjacent bytes in both layouts (one u16 load).
        kb = np.arange(0, kblocks, 2)
        off = R.scale_offset(1, 77, kb, rows, kblocks, True)
        assert np.array_equal(R.scale_offset(1, 77, kb + 1, rows, kblocks, True), off + 1) and np.all(off % 2 == 0)
    ok("swizzle_blockscale offsets (1024x128, 2048x32) match vLLM's reshape/permute; block pairs adjacent")


def cpu_routes():
    rng = np.random.default_rng(3)
    for m, topk, e in ((1, 8, 256), (8, 8, 256), (64, 8, 256), (5, 9, 257), (3, 8, 16)):
        ids = np.stack([rng.permutation(e)[:topk] for _ in range(m)]).astype(np.int64)
        ids[rng.random(ids.shape) < 0.05] = -1
        u, experts, lists = R.select_routes(ids, e)
        flat = ids.reshape(-1)
        assert experts == sorted(set(int(v) for v in flat if v >= 0)) and u == len(experts)
        assert sum(len(v) for v in lists.values()) == int((flat >= 0).sum())
        assert all(v == sorted(v) and len(v) <= m for v in lists.values())
        gu, dn = R.grids(m, topk, e)
        assert gu[1] >= u and dn[1] >= u and gu[0] == 64 and dn[0] == 32
        assert (gu[0], gu[1], 1) == fi_k31.grids(m, topk, e)[0]
    ok("route compaction: ascending distinct experts, per-expert lists, rank grid covers U")


def _problem(n_experts, m, topk, seed, swizzled, up_first):
    rng = np.random.default_rng(seed)
    w13 = rng.standard_normal((n_experts, 2 * R.I, R.H)) * 0.02
    w2 = rng.standard_normal((n_experts, R.H, R.I)) * 0.02
    p13, s13, g13 = R.nvfp4_quantize(w13)
    p2, s2, g2 = R.nvfp4_quantize(w2)
    # vLLM serves w13 with the gate's global scale for both halves; use one scale per expert.
    truth13 = R.dequant_fp64(p13, s13, g13)
    truth2 = R.dequant_fp64(p2, s2, g2)
    kp13, ks13 = p13, s13
    if up_first:
        kp13 = np.concatenate([p13[:, R.I:], p13[:, :R.I]], axis=1)
        ks13 = np.concatenate([s13[:, R.I:], s13[:, :R.I]], axis=1)
    if swizzled:
        ks13, ks2 = R.swizzle_blockscale(ks13), R.swizzle_blockscale(s2)
    else:
        ks2 = s2
    x = R.round_bf16(rng.standard_normal((m, R.H)))
    ids = np.stack([rng.permutation(n_experts)[:topk] for _ in range(m)]).astype(np.int64)
    tw = rng.random((m, topk)).astype(np.float32)
    tw /= tw.sum(axis=1, keepdims=True)
    return dict(x=x, ids=ids, tw=tw, truth13=truth13, truth2=truth2,
                kernel=(kp13, ks13, g13, p2, ks2, g2), swizzled=swizzled, up_first=up_first)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _bf16_rank(value):
    """Signed rank of a BF16 value stored exactly in float32."""
    bits = np.asarray(value, dtype=np.float32).view(np.uint32) >> 16
    magnitude = (bits & 0x7FFF).astype(np.int32)
    return np.where(bits & 0x8000, -magnitude, magnitude)


def cpu_end_to_end():
    cases = ((8, 1, 8, True, True), (8, 8, 8, True, False), (8, 3, 4, False, False), (8, 13, 4, True, True))
    for n_experts, m, topk, swz, upf in cases:
        p = _problem(n_experts, m, topk, 100 + m, swz, upf)
        y, u = R.emulate(p["x"], p["ids"], p["tw"], *p["kernel"][:3], *p["kernel"][3:], up_first=upf, swizzled=swz)
        ref = R.moe_fp64(p["x"], p["ids"], p["tw"], p["truth13"], p["truth2"], round_h=True)
        ref_exact = R.moe_fp64(p["x"], p["ids"], p["tw"], p["truth13"], p["truth2"], round_h=False)
        err, err_exact = _rel(y, ref), _rel(y, ref_exact)
        ulp = np.abs(_bf16_rank(y) - _bf16_rank(R.round_bf16(ref))) <= 1
        assert err < 3e-3 and err_exact < 6e-3 and ulp.mean() > 0.99, (err, err_exact, ulp.mean())
        # Batch invariance: token 0 alone gives bit-identical output.
        y0, _ = R.emulate(p["x"][:1], p["ids"][:1], p["tw"][:1], *p["kernel"][:3], *p["kernel"][3:],
                          up_first=upf, swizzled=swz)
        assert np.array_equal(y0[0], y[0])
        print(f"K31 CPU e2e E={n_experts} M={m} topk={topk} swizzled={swz} up_first={upf} U={u} "
              f"relL2(vs fp64, bf16 h)={err:.2e} relL2(vs fp64)={err_exact:.2e} within1ulp={ulp.mean():.4f}")
    # Mutation sanity: wrong half order or wrong scale layout must blow the tolerance.
    p = _problem(8, 4, 8, 7, True, True)
    ref = R.moe_fp64(p["x"], p["ids"], p["tw"], p["truth13"], p["truth2"])
    for upf, swz, what in ((False, True, "half order"), (True, False, "scale layout")):
        y, _ = R.emulate(p["x"], p["ids"], p["tw"], *p["kernel"][:3], *p["kernel"][3:], up_first=upf, swizzled=swz)
        assert _rel(y, ref) > 0.1, what
    bad = list(p["kernel"])
    bad[3] = bad[3].copy()
    e_used = int(p["ids"][0, 0])
    bad[3][e_used, :, :] ^= 0x11                               # flip codes of one used expert's w2
    y, _ = R.emulate(p["x"], p["ids"], p["tw"], *bad[:3], *bad[3:], up_first=True, swizzled=True)
    assert _rel(y, ref) > 0.01
    # Duplicate ids inside rows push expert 5 past its list capacity 8 at M = 8 (NT = 1): the kernel
    # keeps the first 8 assignments (ascending t * topk + slot) and the rest contribute exact zeros.
    p = _problem(8, 8, 8, 21, True, True)
    ids = p["ids"].copy()
    for t in range(8):
        row = [5, 5] + [e for e in range(8) if e != 5][:6] if t < 5 else [5] + [e for e in range(8) if e != 5][:7]
        ids[t] = row
    y, _ = R.emulate(p["x"], ids, p["tw"], *p["kernel"][:3], *p["kernel"][3:], up_first=True, swizzled=True)
    flat = ids.reshape(-1)
    dropped = np.nonzero(flat == 5)[0][8:]
    masked = flat.copy()
    masked[dropped] = -1
    ref_cap = R.moe_fp64(p["x"], masked.reshape(ids.shape), p["tw"], p["truth13"], p["truth2"])
    assert len(dropped) == 5 and _rel(y, ref_cap) < 3e-3, _rel(y, ref_cap)
    ok("end-to-end emulation (kernel numerics) vs FP64 MoE; mutations (half order, scale layout, weights) "
       "caught; duplicate-id overflow keeps the first 8 * NT assignments")


def cpu_loader():
    assert [fi_k31.nt_for(m) for m in (1, 8, 9, 16, 17, 32, 33, 64)] == [1, 1, 2, 2, 4, 4, 8, 8]
    try:
        fi_k31.nt_for(65)
        raise AssertionError("M=65 accepted")
    except ValueError:
        pass
    assert fi_k31.workspace_shapes(8, 8) == ((64, 512), (64, 2048), (32,))
    assert fi_k31.layout_for("FLASHINFER_CUTLASS")[:2] == (True, True)
    assert fi_k31.layout_for("VLLM_CUTLASS")[:2] == (True, False)
    assert fi_k31.layout_for("B12X", use_a16=False)[:2] == (True, False)
    assert fi_k31.layout_for("B12X", use_a16=True)[:2] == (True, True)
    assert fi_k31.layout_for("B12X", csf=True)[0] is False
    for repacked in ("MARLIN", "FLASHINFER_TRTLLM", "HUMMING", "FLASHINFER_CUTEDSL", "EMULATION"):
        assert fi_k31.layout_for(repacked)[0] is False
    entries = []
    for (kind, nt), symbol in fi_k31.SYMBOLS.items():
        entries.append(f"ptxas info    : Compiling entry function '{symbol}' for 'sm_120a'\n"
                       f"ptxas info    : Function properties for {symbol}\n"
                       f"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                       f"ptxas info    : Used {96 if nt < 4 else 168} registers, used 0 barriers")
    fi_k31.check_ptxas("\n".join(entries))
    try:
        fi_k31.check_ptxas("\n".join(entries).replace("0 bytes spill stores", "8 bytes spill stores", 1))
        raise AssertionError("spill accepted")
    except RuntimeError:
        pass
    # Partial ptxas gate (round 2): a spill in an NT above the deployment's max M does not abort the build.
    assert [fi_k31.required_nts(m) for m in (1, 8, 9, 16, 17, 64)] == [(1,), (1,), (1, 2), (1, 2), (1, 2, 4),
                                                                       (1, 2, 4, 8)]
    spill8 = "\n".join(entries).split("ptxas info    : Compiling entry function 'fi_k31_gate_up_nt8'")
    spill8 = spill8[0] + "ptxas info    : Compiling entry function 'fi_k31_gate_up_nt8'" + spill8[1].replace(
        "0 bytes spill stores", "16 bytes spill stores", 1)
    assert fi_k31.check_ptxas(spill8, fi_k31.required_nts(8)) == [1, 2, 4]
    assert fi_k31.check_ptxas("\n".join(entries)) == [1, 2, 4, 8]
    try:
        fi_k31.check_ptxas(spill8, fi_k31.required_nts(64))
        raise AssertionError("NT=8 spill accepted at max_m=64")
    except RuntimeError as exc:
        assert "fi_k31_gate_up_nt8" in str(exc) and "fi_k31_down_nt1" not in str(exc)
    # Adaptive build: NT=1 spills at MINB 4 -> one rebuild with MINB 3 (cap 168) passes; metadata records it.
    assert fi_k31.REG_CAP == {1: 128, 2: 168, 4: 255, 8: 255}

    def fake_nvcc(cmd, **_):
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_bytes(b"cubin " + " ".join(cmd).encode())
        nt1 = next(c for c in cmd if c.startswith("-DK31_MINB_NT1=")).split("=")[1]
        log = []
        for (kind, nt), symbol in fi_k31.SYMBOLS.items():
            spill = 24 if (nt == 1 and kind == "down" and nt1 == "4") else 0
            regs = 128 if spill else (120 if nt == 1 else 160)
            log.append(f"ptxas info    : Compiling entry function '{symbol}' for 'sm_120a'\n"
                       f"    0 bytes stack frame, {spill} bytes spill stores, {spill} bytes spill loads\n"
                       f"ptxas info    : Used {regs} registers, used 1 barriers")
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": "\n".join(log)})()
    import json
    with tempfile.TemporaryDirectory(prefix="fi-k31-build-") as directory:
        cubin = fi_k31.compile_cubin(SOURCE, Path(directory) / fi_k31.CUBIN, 8, nvcc="nvcc", run=fake_nvcc)
        meta = json.loads(cubin.with_suffix(".json").read_text())
        assert meta["minb"] == {"1": 3, "2": 3, "4": 2, "8": 2} and meta["usable_nts"] == [1, 2, 4, 8]
        assert fi_k31.validated_nts(cubin, meta["sha256"]) == (1, 2, 4, 8)
        try:
            fi_k31.validated_nts(cubin, "wrong-digest")
        except ValueError:
            pass
        else:
            raise AssertionError("resource metadata accepted a mismatched cubin hash")
        assert b"-DK31_MINB_NT1=3" in cubin.read_bytes() and meta["sha256"] == fi_k31.file_sha256(cubin)
        assert cubin.with_suffix(".ptxas.log").read_text().count("# attempt") == 2
    assert R.bytes_per_step(1, 1) == 1769472                    # 1.6875 MiB per expert per layer
    assert R.bytes_per_step(256, 40) == 18_119_393_280          # KEEP_SOURCE bank: 18.12 GB, not 16.1 GB
    # Output/input aliasing guard (round 2) on duck-typed strided tensors.
    class T:   # noqa: E306
        def __init__(self, ptr, shape, stride, size):
            self.ptr, self.shape, self._stride, self.size = ptr, shape, stride, size

        def data_ptr(self):
            return self.ptr

        def stride(self):
            return self._stride

        def element_size(self):
            return self.size

        def numel(self):
            return int(np.prod(self.shape))
    h = T(1 << 20, (64, 512), (512, 1), 2)
    assert fi_k31.extent(h) == (1 << 20, (1 << 20) + 64 * 512 * 2)
    assert fi_k31.overlaps(T((1 << 20) + 4096, (2, 2048), (2048, 1), 2), h)            # out view inside h
    assert not fi_k31.overlaps(T((1 << 20) + 65536, (2, 2048), (2048, 1), 2), h)       # adjacent, disjoint
    assert fi_k31.extent(T(4096, (3, 2048), (2176, 1), 2)) == (4096, 4096 + (2 * 2176 + 2048) * 2)
    assert fi_k31.extent(T(4096, (0, 2048), (2048, 1), 2)) == (4096, 4096)
    ok("loader helpers: tiles, workspace, backend layouts, ptxas gate (partial by max M), adaptive MINB "
       "rebuild, aliasing extents")


def cpu_guards():
    """Round-2 eligibility guards on duck-typed vLLM objects (no torch, no vLLM import)."""
    from types import SimpleNamespace as NS

    finalize = type("MoEPrepareAndFinalizeNoDPEPModular", (), {})()
    par = NS(tp_size=1, dp_size=1, ep_size=1, pcp_size=1, sp_size=1, use_ep=False, enable_eplb=False)
    moe = NS(is_act_and_mul=True, moe_parallel_config=par, has_bias=False)
    method = NS(moe=moe, moe_kernel=NS(prepare_finalize=finalize))
    layer = NS(activation="silu")
    saved = os.environ.pop("VLLM_BATCH_INVARIANT", None)
    try:
        assert fi_k31._model_ok(method, layer) is None
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        assert "BATCH_INVARIANT" in fi_k31._model_ok(method, layer)
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
        assert fi_k31._model_ok(method, layer) is None
        par.enable_eplb = True
        assert "EPLB" in fi_k31._model_ok(method, layer)
        par.enable_eplb = False
        moe.has_bias = True
        assert "bias" in fi_k31._model_ok(method, layer)
        moe.has_bias = False
        layer.w2_bias = object()
        assert "bias" in fi_k31._model_ok(method, layer)
        del layer.w2_bias
        method.moe_kernel = NS(prepare_finalize=type("MoEPrepareAndFinalizeNaiveDPEPModular", (), {})())
        assert "not the local" in fi_k31._model_ok(method, layer)
    finally:
        os.environ.pop("VLLM_BATCH_INVARIANT", None)
        if saved is not None:
            os.environ["VLLM_BATCH_INVARIANT"] = saved
    # apply(): post-GEMM2 hooks fall back before any tensor check.
    method = NS(moe_kernel=NS(fused_experts=NS(_lora_context=None, post_gemm2_hook=lambda *a: None),
                              can_overlap_shared_experts=False))
    assert fi_k31.apply(method, NS(expert_map=None), (None, 8), None, None, None, None) is None
    # retire(): a dropped binding stays alive for graphs that captured it.
    layer = NS(_fi_k31=("experts-object", 8))
    before = len(fi_k31._RETIRED)
    fi_k31.retire(layer, "test")
    assert layer._fi_k31 is None and fi_k31._RETIRED[before:] == ["experts-object"]
    del fi_k31._RETIRED[before:]
    ok("vLLM guards: pre-processed/batch-invariant/EPLB/bias/finalize fallbacks, post-GEMM2 hook, retired bindings")


def _pinned(path):
    return subprocess.check_output([*GIT, "show", f"{PIN}:vllm/{path}"], text=True, stdin=subprocess.DEVNULL)


def patch_test():
    source = _pinned(TARGET)
    updated = transform(source)
    assert transform(updated) == updated and MARKER in updated.splitlines()
    tree = ast.parse(updated)
    (cls,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == CLASS)
    names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
    for name in ("process_weights_after_loading", "_build_moe_kernel", "apply"):
        assert names.count(name) == 1 and names.count(f"_fi_k31_stock_{name}") == 1
        assert names.index(name) < names.index(f"_fi_k31_stock_{name}")
    # Other classes in modelopt.py keep their own methods untouched.
    others = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name != CLASS]
    assert all(not any(m.name.startswith("_fi_k31") for m in c.body if isinstance(m, ast.FunctionDef))
               for c in others)
    assert "_fi_k31_enabled" in updated and 'environ.get("FI_K31", "0") == "1"' in updated
    compile(updated, "modelopt.py", "exec")
    # Loader and pinned-signature checks.
    compile(Path(ROOT / "engine/kernels/fi_k31.py").read_text(), "fi_k31.py", "exec")
    stock = ast.parse(source)
    (scls,) = (n for n in stock.body if isinstance(n, ast.ClassDef) and n.name == CLASS)
    apply_args = [a.arg for a in next(n for n in scls.body if getattr(n, "name", "") == "apply").args.args]
    assert apply_args == ["self", "layer", "x", "topk_weights", "topk_ids", "shared_experts", "shared_experts_input"]
    # Anchors the binding relies on in the pinned tree.
    oracle = _pinned("model_executor/layers/fused_moe/oracle/nvfp4.py")
    assert "reorder_w13=use_a16 or csf_scales" in oracle and "def _use_a16(" in oracle
    fi = _pinned("model_executor/layers/quantization/utils/flashinfer_fp4_moe.py")
    assert "NvFp4MoeBackend.FLASHINFER_CUTLASS," in fi and "reorder_w1w3_to_w3w1(w13, w13_scale)" in fi
    nodp = _pinned("model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py")
    assert all(f"class {name}(" in nodp for name in fi_k31.LOCAL_FINALIZE)
    # Experts that edit global scales in place: K31 must snapshot copies before stock processing.
    for path in ("model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py",
                 "model_executor/layers/fused_moe/experts/cutlass_moe.py"):
        assert "layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)" in _pinned(path)
    loader = Path(ROOT / "engine/kernels/fi_k31.py").read_text()
    assert 'snapshot[name].detach().to(torch.float32).clone()' in loader
    swz = _pinned("model_executor/layers/quantization/utils/nvfp4_utils.py")
    assert "padded.permute(0, 1, 4, 3, 2, 5)" in swz
    ok("patch transform on pinned modelopt.py: anchors, idempotent, compiles, pinned layout anchors present")


def install_test():
    """Installer round 2: validates a marked overlay, upgrades a stale loader, installs a cubin."""
    pinned = _pinned(TARGET)
    with tempfile.TemporaryDirectory(prefix="fi-k31-install-") as directory:
        root = Path(directory)
        (root / TARGET).parent.mkdir(parents=True)
        (root / TARGET).write_text(pinned)
        P.install(root)
        assert P.overlay_problems((root / TARGET).read_text()) == []
        P.install(root)                                                  # idempotent
        (root / LOADER).write_text("# stale loader\n")
        P.install(root)                                                  # upgrades the loader
        assert (root / LOADER).read_text() == P.loader_source()
        good = (root / TARGET).read_text()
        broken = good.replace("self._fi_k31_stock_apply(", "self._fi_k31_other_apply(", 1)
        assert any("apply" in problem for problem in P.overlay_problems(broken))
        (root / TARGET).write_text(broken)
        try:
            P.install(root)
            raise AssertionError("incomplete overlay accepted")
        except ValueError as exc:
            assert "inconsistent" in str(exc)
        # Round-1 hooks are migrated in place; a wrapper with K31 dispatch removed is refused.
        legacy = transform(pinned).replace(P.HOOKS, P.LEGACY_HOOKS[0])
        (root / TARGET).write_text(legacy)
        P.install(root)
        assert P.overlay_problems((root / TARGET).read_text()) == [] and P.HOOKS in (root / TARGET).read_text()
        no_dispatch = good.replace("result = _fi_k31_apply(", "result = None and _fi_k31_apply(", 1)
        assert P.overlay_problems(no_dispatch), "overlay without K31 dispatch accepted"
        cubin = root / "built.cubin"
        cubin.write_bytes(b"\x7fELF fake cubin")
        cubin.with_suffix(".json").write_text('{"sha256": "x", "usable_nts": [1]}')
        dest = P.install_cubin(root, cubin)
        assert dest == (root / LOADER).with_name(fi_k31.CUBIN) and dest.read_bytes() == cubin.read_bytes()
        assert dest.with_suffix(".json").read_text() == cubin.with_suffix(".json").read_text()
    assert P.overlay_problems(transform(pinned)) == [] and P.overlay_problems(pinned)
    ok("installer: marked overlay validated (hooks, 3 wrapper/stock pairs), round-1 hooks migrated, stale "
       "loader upgraded, dispatch-less overlay refused, cubin + sidecar installed beside the loader")


def _clang():
    for candidate in (shutil.which("clang++"), "/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++"):
        if candidate and Path(candidate).is_file():
            targets = subprocess.run([candidate, "--print-targets"], capture_output=True, text=True,
                                     stdin=subprocess.DEVNULL)
            if targets.returncode == 0 and "nvptx64" in targets.stdout:
                return candidate
    return None


def cuda_frontend_test():
    clang = _clang()
    if clang is None:
        print("K31 CPU SKIP CUDA front end (Clang with NVPTX target unavailable)")
        return False
    # Declarations that let Clang instantiate the real .cu without a CUDA toolkit. They cannot check
    # ptxas resources or device behaviour (the --gpu gate does that).
    shim = """#pragma once
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))
#define __restrict__ __restrict
struct uint4 { unsigned x, y, z, w; };
__device__ float __uint_as_float(unsigned);
__device__ unsigned __float_as_uint(float);
__device__ int __popc(unsigned);
__device__ int __ffs(int);
__device__ int __shfl_up_sync(unsigned, int, unsigned);
__device__ int __shfl_sync(unsigned, int, int);
__device__ unsigned __ballot_sync(unsigned, int);
__device__ unsigned atomicOr(unsigned*, unsigned);
__device__ unsigned atomicAdd(unsigned*, unsigned);
__device__ void __syncthreads();
__device__ void __threadfence();
__device__ float expf(float);
"""
    stdint = """#pragma once
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef unsigned long size_t;
"""
    with tempfile.TemporaryDirectory(prefix="fi-k31-clang-") as directory:
        Path(directory, "k31_shim.h").write_text(shim)
        Path(directory, "stdint.h").write_text(stdint)
        command = [clang, "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_120a", "-nocudainc",
                   "-nocudalib", "-I", directory, "-include", "k31_shim.h", "-std=c++17", "-O2", "-S",
                   str(SOURCE), "-o", "-"]
        ptx = subprocess.check_output(command, text=True, stdin=subprocess.DEVNULL)
    for symbol in (*fi_k31.SYMBOLS.values(), fi_k31.PROBE):
        assert f".entry {symbol}(" in ptx, symbol
    for needle in ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", "mul.rn.bf16x2",
                   "ld.global.nc.L1::no_allocate.L2::256B.v4.u32", "prmt.b32", "ld.global.cg.f32",
                   "cvt.rn.bf16.f32", "atom.acq_rel.gpu.global.add.u32"):
        assert needle in ptx, needle
    assert ".local" not in ptx, "unexpected local-memory arrays in clang PTX"
    ok("clang CUDA front end: 9 entries emitted for sm_120a, expected PTX instructions present")
    return True


def _compose(patches):
    """Install `patches` twice on a fresh pinned extract. Returns (failures, original, once, final, root, dir)."""
    directory = tempfile.mkdtemp(prefix="fi-k31-compose-")
    root = Path(directory) / "vllm"
    archive = Path(directory) / "pin.tar"
    with archive.open("wb") as stream:
        subprocess.run([*GIT, "archive", PIN, "vllm"], stdout=stream, check=True, stdin=subprocess.DEVNULL)
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")

    def snapshot():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*.py")}

    original = snapshot()
    env = {**os.environ, "PYTHONPATH": directory, "PYTHONDONTWRITEBYTECODE": "1"}
    failures, once, outputs = {}, None, {}
    for attempt in (1, 2):
        for installer in patches:
            result = subprocess.run([sys.executable, str(installer)], cwd=directory, env=env,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True)
            outputs[attempt, installer.name] = result.stdout
            if result.returncode:
                message = result.stderr.strip().splitlines()[-1:]
                failures[attempt, installer.name] = [line.replace(directory, "<tree>") for line in message]
        if attempt == 1:
            once = snapshot()
    return failures, original, once, snapshot(), root, directory, outputs


def composition_test():
    patches = sorted(VM.glob("patch_vllm_*.py"))
    failures, original, once, final, root, directory, outputs = _compose(patches)
    try:
        mine = {key: v for key, v in failures.items() if key[1] == "patch_vllm_k31.py"}
        assert not mine, mine
        others = sorted({name for (_, name) in failures})
        if others:
            # Re-run the stack without K31 (pass 1 and pass 2 failures alike): identical failures mean
            # the conflict predates K31; anything else is K31's.
            base = [p for p in patches if p.name != "patch_vllm_k31.py"]
            base_result = _compose(base)
            shutil.rmtree(base_result[5], ignore_errors=True)
            base_failures = base_result[0]
            assert base_failures == failures, ("K31 changes other installers' behaviour", failures, base_failures)
            for (attempt, name), message in sorted(failures.items()):
                print(f"K31 COMPOSE WARN pre-existing (also without K31): pass={attempt} {name}: {message}")
        print(f"K31 COMPOSE PASS pass=1 patches={len(patches)} (all installers, K31 included; "
              f"{len([k for k in failures if k[0] == 1])} pre-existing pass-1 failures)")
        assert "Already patched" in outputs[2, "patch_vllm_k31.py"]
        print("K31 COMPOSE PASS pass=2 patch_vllm_k31.py idempotent (Already patched)")
        changed = [path for path, contents in once.items() if original.get(path) != contents]
        assert TARGET in changed and LOADER in changed
        assert final[TARGET] == once[TARGET] and final[LOADER] == once[LOADER]
        for index, path in enumerate(changed):
            py_compile.compile(str(root / path), str(Path(directory) / f"{index}.pyc"), doraise=True)
        assert MARKER in (root / TARGET).read_text().splitlines()
        # No other installer touches modelopt.py: the file differs from pin only by the K31 overlay.
        assert (root / TARGET).read_bytes() == transform(_pinned(TARGET)).encode()
        if not others:
            assert once == final
        print(f"K31 COMPOSE PASS idempotency and py_compile files={len(changed)}; modelopt.py == pin + K31 overlay")
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def gate_harness_test():
    """vm/test_k31.py's GPU gates driven against an emulated kernel (needs torch; skipped without it)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("K31 CPU SKIP gate harness (torch unavailable; run reference/kernel31/cpu_gate_harness.py where it is)")
        return False
    import cpu_gate_harness

    cpu_gate_harness.main()
    return True


def cpu_test():
    cpu_codes()
    cpu_maps()
    cpu_swizzle()
    cpu_routes()
    cpu_loader()
    cpu_guards()
    patch_test()
    install_test()
    cuda_frontend_test()
    cpu_end_to_end()
    gate_harness_test()


# pytest entry points
def test_codes():
    cpu_codes()


def test_maps():
    cpu_maps()


def test_swizzle():
    cpu_swizzle()


def test_routes():
    cpu_routes()


def test_loader():
    cpu_loader()


def test_patch():
    patch_test()


def test_guards():
    cpu_guards()


def test_install():
    install_test()


def test_gate_harness():
    if not gate_harness_test():
        import pytest

        pytest.skip("torch unavailable")


def test_end_to_end():
    cpu_end_to_end()


def test_cuda_frontend():
    if not cuda_frontend_test():
        import pytest

        pytest.skip("Clang with NVPTX target unavailable")


if __name__ == "__main__":
    cpu_test()
