#!/usr/bin/env python3
"""Tests for FI_MOE_KERNEL=fi (vm/patch_vllm_moe_fi.py + fi_kernels_v2.cu MoE kernels).

Covers:
  1. CPU-safe patch mechanics: string/AST anchor application, idempotency, missing-anchor
     rejection, mixed-marker rejection, and every fallback guard.
  2. GPU tests (skip cleanly without CUDA):
     - moe_union_from_ids_v2 bitwise parity vs reference for M=1..8, including duplicate
       experts across rows, identical/disjoint routes, and masked ids < 0 (and all -1).
     - Full MoE pipeline (union + gate_up + down + combine_bf16) vs PyTorch FP32 and
       staged-BF16 references on random BF16 weights at M=1..8.
     - moe_combine_bf16_v2 bitwise parity vs moe_combine_v2 + .to(torch.bfloat16).
     - int64 topk_ids cast path and masked ids < 0 with NaN-prefilled scratch.
     - Bitwise batch invariance: M=1 vs M=4 (and all M=1..8) row equality, plus determinism.
     - CUDA graph capture & replay at M=1, 4, 8 (no host sync, eager CUfunction resolution).
     - End-to-end patched UnquantizedFusedMoEMethod dispatch & missing-cubin loud failure.

Usage:
  python vm/test_moe_fi.py [--cubin path/to/fi_kernels_v2_sm120a.cubin]
  pytest vm/test_moe_fi.py
"""

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
VM_DIR = Path(__file__).resolve().parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_moe_fi as moe_patch  # noqa: E402

E, H, I, TOPK = 256, 2048, 512, 8
BF16, FP32 = torch.bfloat16, torch.float32

MOCK_METHOD_SRC = '''
import torch
from enum import Enum


class UnquantizedMoeBackend(Enum):
    TRITON = "triton"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"


class MoEActivation(Enum):
    SILU = "silu"
    GELU = "gelu"
    SILU_NO_MUL = "silu_no_mul"


class CustomOp:
    @staticmethod
    def register(name):
        def deco(cls):
            cls._registered_name = name
            return cls
        return deco


@CustomOp.register("unquantized_fused_moe")
class UnquantizedFusedMoEMethod:
    def __init__(self, backend=UnquantizedMoeBackend.TRITON):
        self.unquantized_backend = backend
        self.moe = type("Cfg", (), {"has_bias": False, "dp_size": 1, "activation": MoEActivation.SILU})()
        self.moe_kernel = type("Kernel", (), {"apply": staticmethod(lambda *a, **kw: ("STOCK", a, kw))})()
        self.post_load_calls = 0

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.post_load_calls += 1

    def forward_native(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ):
        """Mock native forward."""
        return self.moe_kernel.apply(
            x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
'''.lstrip("\n")


def _load_patched_namespace(source: str, env_overrides: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in env_overrides}
    try:
        for k, v in env_overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        ns: dict = {"__name__": "_mock_unquantized_fused_moe_method"}
        exec(compile(source, "<mock_unquantized_fused_moe_method>", "exec"), ns)
        return ns
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _check_bits(label: str, a: torch.Tensor, b: torch.Tensor) -> None:
    int_dt = {BF16: torch.int16, FP32: torch.int32}.get(a.dtype, a.dtype)
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"{label}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    av = a.contiguous().view(int_dt)
    bv = b.contiguous().view(int_dt)
    if not torch.equal(av, bv):
        n_diff = int((av != bv).sum().item())
        raise AssertionError(f"{label}: {n_diff}/{a.numel()} elements differ bitwise")


def _union_ref(topk_ids: torch.Tensor) -> tuple[list[int], list[int], int]:
    M, K = topk_ids.shape
    pos: dict[int, int] = {}
    experts: list[int] = []
    masks: list[int] = []
    rows = topk_ids.to(torch.int64).cpu().tolist()
    for m in range(min(M, 8)):
        for k in range(K):
            e = rows[m][k]
            if e < 0 or e >= E:
                continue
            p = pos.get(e)
            if p is None:
                pos[e] = len(experts)
                experts.append(e)
                masks.append(1 << m)
            else:
                masks[p] |= 1 << m
    return experts, masks, len(experts)


def _torch_moe_ref(
    w13: torch.Tensor,
    w2: torch.Tensor,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    staged_bf16: bool = False,
) -> torch.Tensor:
    M = x.shape[0]
    out = torch.zeros((M, H), dtype=FP32, device=x.device)
    x_f = x.float()
    wts_f = topk_weights.float()
    ids_rows = topk_ids.to(torch.int64).cpu().tolist()
    for m in range(M):
        acc = torch.zeros((H,), dtype=FP32, device=x.device)
        xm = x_f[m]
        for k in range(topk_ids.shape[1]):
            e = ids_rows[m][k]
            if e < 0 or e >= E:
                continue
            gate = xm @ w13[e, :I].float().t()
            up = xm @ w13[e, I:].float().t()
            if staged_bf16:
                gate = gate.to(BF16).float()
                up = up.to(BF16).float()
            h = F.silu(gate) * up
            if staged_bf16:
                h = h.to(BF16).float()
            dn = h @ w2[e].float().t()
            term = wts_f[m, k] * dn
            if staged_bf16:
                term = term.to(BF16).float()
            acc = acc + term
        out[m] = acc
    return out.to(BF16)


def _distinct_topk_ids(M: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    rows = []
    for _ in range(M):
        rows.append(torch.randperm(E, generator=gen)[:TOPK])
    return torch.stack(rows, dim=0).to(dtype=torch.int32, device=device)


def _resolve_or_compile_cubin(explicit: str | None) -> tuple[str, tempfile.TemporaryDirectory | None]:
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"--cubin path does not exist: {explicit}")
        return explicit, None
    env_path = os.environ.get("FI_MOE_CUBIN", "").strip()
    if env_path:
        if not os.path.isfile(env_path):
            raise FileNotFoundError(f"FI_MOE_CUBIN does not exist: {env_path}")
        return env_path, None

    maj, minor = torch.cuda.get_device_capability(0)
    sfx = "sm120a" if (maj, minor) == (12, 0) else f"sm{maj}{minor}"
    candidates = [
        ROOT / "engine" / "kernels" / f"fi_kernels_v2_{sfx}.cubin",
        Path(f"/content/fi/engine/kernels/fi_kernels_v2_{sfx}.cubin"),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand), None

    cu_src = ROOT / "engine" / "kernels" / "fi_kernels_v2.cu"
    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    if not cu_src.is_file() or not nvcc:
        raise FileNotFoundError(
            "No prebuilt fi_kernels_v2 cubin found (set FI_MOE_CUBIN or --cubin) "
            f"and nvcc/source unavailable (cu={cu_src}, nvcc={nvcc})"
        )
    tmpdir = tempfile.TemporaryDirectory(prefix="fi-moe-test-")
    out_cubin = os.path.join(tmpdir.name, f"fi_kernels_v2_{sfx}.cubin")
    arch_flags = (
        ["-gencode", "arch=compute_120a,code=sm_120a"]
        if (maj, minor) == (12, 0)
        else [f"-arch=sm_{maj}{minor}"]
    )
    cmd = [nvcc, "-O3", "-cubin", *arch_flags, "-o", out_cubin, str(cu_src)]
    subprocess.run(cmd, check=True)
    return out_cubin, tmpdir


def test_patch_mechanics_and_cpu_fallbacks() -> None:
    """Verify anchor validation, idempotency, mixed markers, and fallback predicates (no CUDA needed)."""
    updated, changed, changes = moe_patch.patch_source(MOCK_METHOD_SRC, "mock.py")
    assert changed and len(changes) == 4, changes
    assert moe_patch.MARKER in updated.splitlines()

    # Idempotency: second apply is a no-op with byte-identical output.
    updated2, changed2, changes2 = moe_patch.patch_source(updated, "mock.py")
    assert not changed2 and not changes2 and updated2 == updated

    # Missing anchor must raise ValueError.
    for broken_name, broken_src in (
        ("missing_import", MOCK_METHOD_SRC.replace("import torch\n", "")),
        ("missing_class", MOCK_METHOD_SRC.replace("UnquantizedFusedMoEMethod", "OtherMethod")),
        ("missing_apply", MOCK_METHOD_SRC.replace("self.moe_kernel.apply(", "self.other_call(")),
        (
            "missing_post_load",
            MOCK_METHOD_SRC.replace("process_weights_after_loading", "other_hook"),
        ),
        (
            "mixed_marker_only",
            MOCK_METHOD_SRC + "\n" + moe_patch.MARKER + "\n",
        ),
        (
            "mixed_runtime_without_marker",
            updated.replace(moe_patch.MARKER, ""),
        ),
    ):
        try:
            moe_patch.patch_source(broken_src, f"{broken_name}.py")
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {broken_name}")

    # Verify FI_MOE_KERNEL != "fi" stays on stock path.
    ns_off = _load_patched_namespace(updated, {"FI_MOE_KERNEL": None})
    assert ns_off["_FI_MOE_ENABLED"] is False
    m_off = ns_off["UnquantizedFusedMoEMethod"]()
    layer = type(
        "Layer",
        (),
        {
            "w13_weight": torch.empty(1),
            "w2_weight": torch.empty(1),
            "activation": ns_off["MoEActivation"].SILU,
            "expert_map": None,
            "apply_router_weight_on_input": False,
        },
    )()
    m_off.process_weights_after_loading(layer)
    assert m_off.post_load_calls == 1
    ret = m_off.forward_native(layer, torch.zeros(1, H, dtype=BF16), torch.ones(1, TOPK), torch.zeros(1, TOPK, dtype=torch.int32))
    assert isinstance(ret, tuple) and ret[0] == "STOCK"

    # Verify helper predicates when FI_MOE_KERNEL=fi (non-CUDA tensors fall back cleanly).
    ns_on = _load_patched_namespace(updated, {"FI_MOE_KERNEL": "fi"})
    assert ns_on["_FI_MOE_ENABLED"] is True
    assert ns_on["_fi_moe_is_triton_backend"](ns_on["UnquantizedFusedMoEMethod"](ns_on["UnquantizedMoeBackend"].TRITON))
    assert not ns_on["_fi_moe_is_triton_backend"](ns_on["UnquantizedFusedMoEMethod"](ns_on["UnquantizedMoeBackend"].FLASHINFER_CUTLASS))
    assert ns_on["_fi_moe_is_silu"](ns_on["MoEActivation"].SILU)
    assert ns_on["_fi_moe_is_silu"]("silu")
    assert not ns_on["_fi_moe_is_silu"](ns_on["MoEActivation"].GELU)
    assert not ns_on["_fi_moe_is_silu"](ns_on["MoEActivation"].SILU_NO_MUL)


# ---------------------------------------------------------------------------------------------
# Added by the v2 verification: real-source anchor check, CPU
# dispatch truth table, a CPU emulator of the four kernels, and mutation tests.
# ---------------------------------------------------------------------------------------------

REAL_REL = "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py"


def test_real_vllm_source_patch() -> None:
    """Patch the real 32f238dfd file (ref_repos/vllm, git object store) and check placement."""
    import ast as _ast

    repo = ROOT / "ref_repos" / "vllm"
    try:
        src = subprocess.run(
            ["git", "-C", str(repo), "show", f"HEAD:{REAL_REL}"],
            check=True, capture_output=True, text=True,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: real vLLM source unavailable ({exc!r})")
        return
    updated, changed, changes = moe_patch.patch_source(src, REAL_REL)
    assert changed and len(changes) == 4, changes
    compile(updated, REAL_REL, "exec")
    again, changed2, _ = moe_patch.patch_source(updated, REAL_REL)
    assert not changed2 and again == updated
    tree = _ast.parse(updated)
    cls = next(n for n in tree.body if isinstance(n, _ast.ClassDef) and n.name == "UnquantizedFusedMoEMethod")
    fns = {n.name: n for n in cls.body if isinstance(n, _ast.FunctionDef)}
    fwd = fns["forward_native"]
    # The dispatch must be the first statement, before the stock assert and moe_kernel.apply.
    first, second = fwd.body[0], fwd.body[1]
    assert isinstance(first, _ast.If) and _ast.unparse(first.test) == "_FI_MOE_ENABLED", _ast.unparse(first)
    assert "_fi_moe_maybe_forward(self, layer, x, topk_weights, topk_ids" in _ast.unparse(first)
    assert "shared_experts=shared_experts" in _ast.unparse(first)
    assert isinstance(second, _ast.Assert), _ast.unparse(second)
    assert "self.moe_kernel.apply(" in _ast.unparse(fwd)
    pw = _ast.unparse(fns["process_weights_after_loading"])
    assert "_fi_moe_orig_process_weights_after_loading(layer" in pw and "_fi_moe_post_load(self, layer)" in pw
    assert "super().process_weights_after_loading(layer)" in _ast.unparse(
        fns["_fi_moe_orig_process_weights_after_loading"]
    )
    # Mixed / corrupted states refuse loudly.
    for label, bad in (
        ("marker_only", src + "\n" + moe_patch.MARKER + "\n"),
        ("runtime_without_marker", updated.replace(moe_patch.MARKER, "")),
    ):
        try:
            moe_patch.patch_source(bad, label)
        except ValueError:
            pass
        else:
            raise AssertionError(f"real source {label}: expected ValueError")
    # Env unset: the module-level switch is False, so forward_native is the stock body.
    assert '_FI_MOE_ENABLED = _fi_moe_os.environ.get("FI_MOE_KERNEL", "").strip().lower() == "fi"' in updated


class _FakeCuda(torch.Tensor):
    """CPU tensor that reports is_cuda/device like cuda:0, to drive the dispatch predicates on CPU."""

    @property
    def is_cuda(self):  # type: ignore[override]
        return True

    @property
    def device(self):  # type: ignore[override]
        return torch.device("cuda", 0)


def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return torch.Tensor._make_subclass(_FakeCuda, t)


def test_cpu_dispatch_truth_table() -> None:
    """Every fallback row of the spec, on CPU, with the kernel launcher replaced by a recorder."""
    updated, _, _ = moe_patch.patch_source(MOCK_METHOD_SRC, "mock.py")
    ns = _load_patched_namespace(updated, {"FI_MOE_KERNEL": "fi"})
    calls = []

    def fake_run(mod, w13, w2, x, tw, ti):
        calls.append((mod, w13, w2, x, tw, ti))
        return "FI"

    ns["_fi_moe_run_kernels"] = fake_run
    # One lazily committed buffer backs both weight views (1 GiB virtual, never touched).
    buf = torch.empty(E * 2 * I * H, dtype=BF16)
    w13 = _fake_cuda(buf.view(E, 2 * I, H))
    w2 = _fake_cuda(buf[: E * H * I].view(E, H, I))
    Act, Backend = ns["MoEActivation"], ns["UnquantizedMoeBackend"]

    def make_layer(**kw):
        attrs = dict(w13_weight=w13, w2_weight=w2, activation=Act.SILU, expert_map=None,
                     apply_router_weight_on_input=False, global_num_experts=E)
        attrs.update(kw)
        return type("L", (), attrs)()

    def inputs(M, dtype=BF16, k=TOPK, ids_dtype=torch.int32):
        x = _fake_cuda(torch.zeros(M, H, dtype=dtype))
        tw = _fake_cuda(torch.full((M, k), 1.0 / k))
        ti = _fake_cuda(torch.arange(M * k, dtype=ids_dtype).view(M, k) % E)
        return x, tw, ti

    method = ns["UnquantizedFusedMoEMethod"](Backend.TRITON)
    MOD = type("Mod", (), {"path": "fake.cubin"})()
    method._fi_moe_mod = MOD
    layer = make_layer()
    for M in range(1, 9):
        x, tw, ti = inputs(M)
        calls.clear()
        assert method.forward_native(layer, x, tw, ti) == "FI", M
        mod, cw13, cw2, cx, ctw, cti = calls[0]
        # Weights are passed by identity: no copy, no gate/up reorder (0 extra bytes).
        assert mod is MOD and cw13 is w13 and cw2 is w2 and cx is x and ctw is tw and cti is ti
    assert ns["_fi_moe_dispatched_m"] == set(range(1, 9))
    # int64 ids still dispatch (the cast happens inside _fi_moe_run_kernels).
    assert method.forward_native(layer, *inputs(2, ids_dtype=torch.int64)) == "FI"

    def stock(ret):
        return isinstance(ret, tuple) and ret[0] == "STOCK"

    x4, tw4, ti4 = inputs(4)
    cases = {
        "M=9": lambda: method.forward_native(layer, *inputs(9)),
        "M=0": lambda: method.forward_native(layer, *inputs(0)),
        "FLASHINFER_CUTLASS (w13 holds [up; gate])": lambda: ns["UnquantizedFusedMoEMethod"](
            Backend.FLASHINFER_CUTLASS).forward_native(layer, x4, tw4, ti4),
        "shared_experts": lambda: method.forward_native(layer, x4, tw4, ti4, shared_experts=object()),
        "shared_experts_input": lambda: method.forward_native(layer, x4, tw4, ti4, shared_experts_input=x4),
        "expert_map": lambda: method.forward_native(make_layer(expert_map=torch.zeros(E)), x4, tw4, ti4),
        "GELU": lambda: method.forward_native(make_layer(activation=Act.GELU), x4, tw4, ti4),
        "SILU_NO_MUL": lambda: method.forward_native(make_layer(activation=Act.SILU_NO_MUL), x4, tw4, ti4),
        "router weight on input": lambda: method.forward_native(
            make_layer(apply_router_weight_on_input=True), x4, tw4, ti4),
        "w13_bias": lambda: method.forward_native(make_layer(w13_bias=torch.zeros(1)), x4, tw4, ti4),
        "has_bias": lambda: method.forward_native(make_layer(has_bias=True), x4, tw4, ti4),
        "dp_size 2": lambda: method.forward_native(make_layer(dp_size=2), x4, tw4, ti4),
        "global_num_experts 257": lambda: method.forward_native(make_layer(global_num_experts=257), x4, tw4, ti4),
        "x fp16": lambda: method.forward_native(layer, *inputs(4, dtype=torch.float16)),
        "x non-contiguous": lambda: method.forward_native(
            layer, _fake_cuda(torch.zeros(H, 4, dtype=BF16)).t(), tw4, ti4),
        "top-7": lambda: method.forward_native(layer, *inputs(4, k=7)),
        "w13 257 experts": lambda: method.forward_native(
            make_layer(w13_weight=_fake_cuda(buf[: 257 * 2 * I * H // 2].view(257, I, H))), x4, tw4, ti4),
        "w13 transposed (non-contiguous)": lambda: method.forward_native(
            make_layer(w13_weight=w13.transpose(1, 2)), x4, tw4, ti4),
        "CPU x": lambda: method.forward_native(layer, torch.zeros(4, H, dtype=BF16), tw4, ti4),
    }
    for label, fn in cases.items():
        calls.clear()
        assert stock(fn()) and not calls, f"{label}: expected stock fallback"
    assert ns["_fi_moe_fallback_reasons"], "fallbacks inside 1<=M<=8 must log a reason"

    # Env unset: patched module is inert even with a perfect TRITON layer.
    ns_off = _load_patched_namespace(updated, {"FI_MOE_KERNEL": None})
    ns_off["_fi_moe_run_kernels"] = fake_run
    calls.clear()
    m_off = ns_off["UnquantizedFusedMoEMethod"](ns_off["UnquantizedMoeBackend"].TRITON)
    assert stock(m_off.forward_native(layer, x4, tw4, ti4)) and not calls
    for val in ("", "0", "1", "stock", "triton"):
        assert _load_patched_namespace(updated, {"FI_MOE_KERNEL": val})["_FI_MOE_ENABLED"] is False, val


# ---- CPU emulator of moe_union_from_ids_v2 / moe_gate_up_dyn_v2 / moe_down_dyn_v2 / moe_combine_bf16_v2 ----
# Mirrors the CUDA indexing and FP32 operation order. bf16*bf16 products are exact in FP32, so
# __fmaf_rn(w, x, s) == fp32(s + w*x). Only __expf in SiLU is not bit-exact here (torch.exp).


def _emu_warp_dot(W: torch.Tensor, xv: torch.Tensor, chunks: int) -> torch.Tensor:
    """Lane l owns uint4 index c*32+l (8 bf16) for c < chunks; dot8 FMA chain, then XOR-tree warp_sum."""
    R = W.shape[0]
    Wr = W.reshape(R, chunks, 32, 8)
    Xr = xv.reshape(chunks, 32, 8)
    acc = torch.zeros(R, 32, dtype=FP32)
    for c in range(chunks):
        for t in range(8):
            acc = acc + Wr[:, c, :, t] * Xr[c, :, t]
    lanes = torch.arange(32)
    for o in (16, 8, 4, 2, 1):
        acc = acc + acc[:, lanes ^ o]
    return acc[:, 0]


def _bf16_round(v: torch.Tensor) -> torch.Tensor:
    return v.to(BF16).to(FP32)


def _emu_moe(w13, w2, x, topk_weights, topk_ids, *, swap_gate_up=False, apply_weight=True,
             combine_order=tuple(range(TOPK)), skip_invalid=True, part_fill=0.0):
    M = x.shape[0]
    experts, masks, count = _union_ref(topk_ids)
    ids = topk_ids.to(torch.int64).tolist()
    part = torch.full((M, TOPK, H), part_fill, dtype=FP32)
    for u in range(count):
        e = experts[u]
        W1 = w13[e].float()
        W2 = w2[e].float()
        for m in range(M):
            if not (masks[u] >> m) & 1:
                continue
            proj = _bf16_round(_emu_warp_dot(W1, x[m].float(), 8))
            gate, up = (proj[I:], proj[:I]) if swap_gate_up else (proj[:I], proj[I:])
            h = (gate / (1.0 + torch.exp(-gate)) * up).to(BF16).float()
            dn = _emu_warp_dot(W2, h, 2)
            slot = 0
            for k in range(TOPK):
                if ids[m][k] == e:
                    slot = k
            w = topk_weights[m, slot].float()
            part[m, slot] = _bf16_round(w * dn) if apply_weight else _bf16_round(dn)
    return _emu_combine(part, topk_ids, order=combine_order, skip_invalid=skip_invalid), part


def _emu_combine(part, topk_ids, *, order=tuple(range(TOPK)), skip_invalid=True, out_fp32=False):
    M = part.shape[0]
    ids = topk_ids.to(torch.int64).tolist()
    out = torch.zeros((M, part.shape[2]), dtype=FP32)
    for m in range(M):
        s = torch.zeros(part.shape[2], dtype=FP32)
        for slot in order:
            if skip_invalid and not (0 <= ids[m][slot] < E):
                continue
            s = s + part[m, slot].float()
        out[m] = s
    return out if out_fp32 else out.to(BF16)


def _crafted_combine_part(M: int, device) -> torch.Tensor:
    """176 columns that expose every non-equivalent slot order (checked over all 8! orders).

    big = 2^24 + 2^16 is a BF16 rounding tie; two 1.0 terms flip the BF16 result iff both are added
    before big. Swapping slots 0 and 1 is the only order equivalent to 0..7 (0.f + a + b == 0.f + b + a).
    """
    import itertools

    big = float(2 ** 24 + 2 ** 16)
    cols = []
    for p, q, r in itertools.permutations(range(TOPK), 3):
        if q < r:
            v = [0.0] * TOPK
            v[p], v[q], v[r] = big, 1.0, 1.0
            cols.append(v)
    for p in range(TOPK):
        v = [1.0] * TOPK
        v[p] = big
        cols.append(v)
    V = torch.tensor(cols, dtype=FP32).t()  # [8, ncols]
    part = torch.zeros((M, TOPK, H), dtype=FP32)
    reps = (H + V.shape[1] - 1) // V.shape[1]
    tiled = V.repeat(1, reps)[:, :H]
    for m in range(M):
        part[m] = tiled.roll(shifts=37 * m, dims=1)
    return part.to(device)


def _assert_matches_ref(label, y, w13, w2, x, tw, ti):
    """Same acceptance thresholds as the GPU suite (section 2)."""
    ref32 = _torch_moe_ref(w13, w2, x, tw, ti, staged_bf16=False)
    refst = _torch_moe_ref(w13, w2, x, tw, ti, staged_bf16=True)
    cos = F.cosine_similarity(y.float().flatten(), ref32.float().flatten(), dim=0).item()
    rel = ((y.float() - ref32.float()).norm() / ref32.float().norm().clamp_min(1e-6)).item()
    mx = (y.float() - refst.float()).abs().max().item()
    assert cos > 0.9999 and rel < 1.5e-2 and mx < 0.05, f"{label}: cos={cos:.6f} rel_l2={rel:.4g} max_abs={mx:.4g}"
    return cos


def test_cpu_emulator_and_mutations() -> None:
    """The reference checks used on GPU must reject gate/up swaps, the FlashInfer [up; gate] layout,
    a dropped router weight, any non-equivalent combine order, and a missing -1 skip."""
    gen = torch.Generator().manual_seed(7)
    n_exp = 12  # only experts 0..11 are routed, so the emulator needs only these rows
    w13 = (torch.randn((n_exp, 2 * I, H), generator=gen) * 0.02).to(BF16)
    w2 = (torch.randn((n_exp, H, I), generator=gen) * 0.02).to(BF16)
    M = 3
    x = torch.randn((M, H), generator=gen).to(BF16)
    ids = torch.stack([torch.randperm(n_exp, generator=gen)[:TOPK] for _ in range(M)]).to(torch.int32)
    tw = torch.randn((M, TOPK), generator=gen).softmax(-1)

    y, _ = _emu_moe(w13, w2, x, tw, ids)
    _assert_matches_ref("emulator (gate first)", y, w13, w2, x, tw, ids)

    # Batch invariance of the emulated union/h/slot indexing: every row equals its M=1 result.
    for m in range(M):
        y1, _ = _emu_moe(w13, w2, x[m:m + 1], tw[m:m + 1], ids[m:m + 1])
        _check_bits(f"emulator row {m} M={M} vs M=1", y[m], y1[0])

    killed = {}
    mutants = {
        "gate_up_swap (kernel rows)": lambda: _emu_moe(w13, w2, x, tw, ids, swap_gate_up=True)[0],
        "FlashInfer [up; gate] w13 fed to correct kernel": lambda: _emu_moe(
            torch.cat([w13[:, I:], w13[:, :I]], dim=1), w2, x, tw, ids)[0],
        "router weight not applied": lambda: _emu_moe(w13, w2, x, tw, ids, apply_weight=False)[0],
    }
    for label, fn in mutants.items():
        try:
            _assert_matches_ref(label, fn(), w13, w2, x, tw, ids)
        except AssertionError as exc:
            killed[label] = str(exc)
        else:
            raise AssertionError(f"mutant survived the reference check: {label}")

    # Combine order: crafted columns, bitwise vs the fixed 0..7 order (as the GPU suite checks).
    Mc = 4
    part = _crafted_combine_part(Mc, "cpu")
    ids_c = torch.stack([torch.randperm(E, generator=gen)[:TOPK] for _ in range(Mc)]).to(torch.int32)
    fixed = _emu_combine(part, ids_c)
    for label, order in {
        "combine reversed": tuple(range(TOPK - 1, -1, -1)),
        "combine pairwise-ish": (0, 2, 4, 6, 1, 3, 5, 7),
        "combine rotate": (1, 2, 3, 4, 5, 6, 7, 0),
        "combine swap last two": (0, 1, 2, 3, 4, 5, 7, 6),
    }.items():
        mut = _emu_combine(part, ids_c, order=order)
        n = int((mut.view(torch.int16) != fixed.view(torch.int16)).sum())
        assert n > 0, f"mutant survived crafted combine check: {label}"
        killed[label] = f"{n} BF16 elements differ"
    equiv = _emu_combine(part, ids_c, order=(1, 0, 2, 3, 4, 5, 6, 7))
    _check_bits("swap of slots 0/1 is an equivalent order", equiv, fixed)

    # -1 ids: the combine must skip the never-written slot (scratch here is NaN-filled like the GPU test).
    ids_m = ids.clone()
    ids_m[1, :] = -1
    ids_m[2, 3] = -1
    y_ok, _ = _emu_moe(w13, w2, x, tw, ids_m, part_fill=float("nan"))
    assert torch.isfinite(y_ok.float()).all() and (y_ok[1] == 0).all()
    _check_bits("masked batch row 0 unchanged", y_ok[0], y[0])
    y_bad, _ = _emu_moe(w13, w2, x, tw, ids_m, part_fill=float("nan"), skip_invalid=False)
    assert not torch.isfinite(y_bad.float()).all(), "no-skip combine mutant survived"
    killed["combine without -1 skip"] = "NaN leaks"
    for label, why in killed.items():
        print(f"  killed: {label}: {why}")


def _run_gpu_suite(cubin_path: str) -> None:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")

    saved_cubin_env = os.environ.get("FI_MOE_CUBIN")
    os.environ["FI_MOE_CUBIN"] = cubin_path
    try:
        _run_gpu_suite_inner(cubin_path, device)
    finally:
        if saved_cubin_env is None:
            os.environ.pop("FI_MOE_CUBIN", None)
        else:
            os.environ["FI_MOE_CUBIN"] = saved_cubin_env


def _run_gpu_suite_inner(cubin_path: str, device: torch.device) -> None:
    updated, _, _ = moe_patch.patch_source(MOCK_METHOD_SRC, "mock.py")
    ns = _load_patched_namespace(
        updated, {"FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": cubin_path}
    )
    cubin = ns["_fi_moe_ensure_loaded"](device)
    run_kernels = ns["_fi_moe_run_kernels"]

    # Also resolve legacy fp32 moe_combine_v2 to verify moe_combine_bf16_v2 bitwise parity.
    lib = ns["_fi_moe_get_libcuda"]()
    fn_combine_fp32 = cubin._resolve(lib, "moe_combine_v2")

    gen_cpu = torch.Generator(device="cpu").manual_seed(20261211)

    # 1. Bitwise test of moe_union_from_ids_v2 (M=1..8, duplicates across rows, identical, disjoint, <0).
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    for M in range(1, 9):
        cases = {
            "random_overlap": _distinct_topk_ids(M, gen_cpu, device),
            "identical_rows": _distinct_topk_ids(1, gen_cpu, device).expand(M, TOPK).contiguous(),
            "disjoint_rows": (
                torch.arange(M * TOPK, dtype=torch.int32, device=device).view(M, TOPK) % E
            ),
            "with_neg1": _distinct_topk_ids(M, gen_cpu, device),
            "all_neg1": torch.full((M, TOPK), -1, dtype=torch.int32, device=device),
        }
        cases["with_neg1"][0, 2] = -1
        cases["with_neg1"][-1, -1] = -1
        if M >= 2:
            cases["with_neg1"][1, :] = -1  # whole masked row

        for label, ids in cases.items():
            experts = torch.full((TOPK * M,), -777, dtype=torch.int32, device=device)
            masks = torch.full((TOPK * M,), -777, dtype=torch.int32, device=device)
            count = torch.full((1,), -1, dtype=torch.int32, device=device)
            stream = c_void_p(torch.cuda.current_stream(device).cuda_stream)
            cubin._call(
                cubin.fn_union,
                1,
                1,
                256,
                stream,
                (
                    c_void_p(ids.data_ptr()),
                    c_int(M),
                    c_void_p(experts.data_ptr()),
                    c_void_p(masks.data_ptr()),
                    c_void_p(count.data_ptr()),
                ),
            )
            torch.cuda.synchronize(device)
            ref_e, ref_m, ref_n = _union_ref(ids)
            got_n = int(count.item())
            assert got_n == ref_n, f"union M={M} {label}: count {got_n} != {ref_n}"
            if ref_n > 0:
                got_e = experts[:got_n].cpu().tolist()
                got_m = masks[:got_n].cpu().tolist()
                assert got_e == ref_e, f"union M={M} {label}: experts mismatch"
                assert got_m == ref_m, f"union M={M} {label}: masks mismatch"
    print("PASS: moe_union_from_ids_v2 bitwise parity (M=1..8, duplicates, identical, disjoint, <0)")

    # 2. Full MoE vs PyTorch reference on random BF16 weights at M=1..8.
    torch.manual_seed(2026)
    w13 = torch.empty((E, 2 * I, H), dtype=BF16, device=device).normal_(0.0, 0.02)
    w2 = torch.empty((E, H, I), dtype=BF16, device=device).normal_(0.0, 0.02)
    x8 = torch.empty((8, H), dtype=BF16, device=device).normal_(0.0, 1.0)
    ids8 = _distinct_topk_ids(8, gen_cpu, device)
    # Force guaranteed cross-row expert overlap between row 0 and rows 1..3.
    ids8[1, :3] = ids8[0, :3]
    ids8[2, :2] = ids8[0, 2:4]
    ids8[3, 0] = ids8[0, 0]
    # Keep each row's 8 expert ids strictly distinct.
    for r in range(1, 4):
        seen = set()
        row = ids8[r].cpu().tolist()
        nxt = 0
        for idx, e_val in enumerate(row):
            if e_val in seen:
                while nxt in seen or nxt in row:
                    nxt += 1
                row[idx] = nxt
            seen.add(row[idx])
        ids8[r] = torch.tensor(row, dtype=torch.int32, device=device)
    wts8 = torch.randn((8, TOPK), dtype=FP32, device=device).softmax(dim=-1)

    singles = []
    for m in range(8):
        y1 = run_kernels(cubin, w13, w2, x8[m : m + 1].contiguous(), wts8[m : m + 1].contiguous(), ids8[m : m + 1].contiguous())
        singles.append(y1[0].clone())
    torch.cuda.synchronize(device)

    out_by_m = {}
    for M in range(1, 9):
        x = x8[:M].contiguous()
        ids = ids8[:M].contiguous()
        wts = wts8[:M].contiguous()
        y_fi = run_kernels(cubin, w13, w2, x, wts, ids)
        torch.cuda.synchronize(device)
        assert y_fi.shape == (M, H) and y_fi.dtype == BF16
        assert torch.isfinite(y_fi).all(), f"Non-finite output at M={M}"
        out_by_m[M] = y_fi.clone()

        y_ref_fp32 = _torch_moe_ref(w13, w2, x, wts, ids, staged_bf16=False)
        y_ref_staged = _torch_moe_ref(w13, w2, x, wts, ids, staged_bf16=True)

        cos = F.cosine_similarity(y_fi.float().flatten(), y_ref_fp32.float().flatten(), dim=0).item()
        rel_l2 = (
            (y_fi.float() - y_ref_fp32.float()).norm() / y_ref_fp32.float().norm().clamp_min(1e-6)
        ).item()
        max_abs_staged = (y_fi.float() - y_ref_staged.float()).abs().max().item()
        assert cos > 0.9999, f"M={M}: cosine similarity too low ({cos:.6f})"
        assert rel_l2 < 1.5e-2, f"M={M}: relative L2 error too high ({rel_l2:.6f})"
        assert max_abs_staged < 0.05, f"M={M}: staged BF16 ref max abs diff {max_abs_staged:.6f}"

        # Bitwise batch invariance vs standalone M=1 for every row m in 0..M-1.
        for m in range(M):
            _check_bits(f"batch_invariance M={M} row={m} vs M=1", y_fi[m], singles[m])

    # Explicit M=1 vs M=4 bitwise row equality check (as required).
    _check_bits("M=1 vs M=4 row 0", out_by_m[1][0], out_by_m[4][0])
    for m in range(4):
        _check_bits(f"M=4 row {m} vs standalone M=1", out_by_m[4][m], singles[m])
    print("PASS: full MoE vs PyTorch ref (M=1..8) and bitwise M=1 vs M=4 / M=1..8 invariance")

    # 3. moe_combine_bf16_v2 bitwise parity vs moe_combine_v2 + .to(bf16), plus int64 ids & masked -1 ids.
    M = 4
    part = torch.randn((M, TOPK, H), dtype=FP32, device=device)
    ids_ok = ids8[:M].contiguous()
    out_fp32 = torch.empty((M, H), dtype=FP32, device=device)
    out_bf16 = torch.empty((M, H), dtype=BF16, device=device)
    stream = c_void_p(torch.cuda.current_stream(device).cuda_stream)
    cubin._call(
        fn_combine_fp32, (M * H + 255) // 256, 1, 256, stream,
        (c_void_p(part.data_ptr()), c_void_p(out_fp32.data_ptr()), c_int(M)),
    )
    cubin._call(
        cubin.fn_combine_bf16, (M * H + 255) // 256, 1, 256, stream,
        (c_void_p(part.data_ptr()), c_void_p(ids_ok.data_ptr()), c_void_p(out_bf16.data_ptr()), c_int(M)),
    )
    torch.cuda.synchronize(device)
    _check_bits("moe_combine_bf16_v2 vs moe_combine_v2.to(bf16)", out_bf16, out_fp32.to(BF16))

    # Crafted columns: random parts rarely expose a changed slot order after BF16 rounding, these
    # expose every non-equivalent order (see _crafted_combine_part). Check both combine kernels.
    for Mc in (1, 8):
        part_c = _crafted_combine_part(Mc, device)
        ids_c = ids8[:Mc].contiguous()
        want32 = _emu_combine(part_c.cpu(), ids_c.cpu(), out_fp32=True)
        oc32 = torch.empty((Mc, H), dtype=FP32, device=device)
        oc16 = torch.empty((Mc, H), dtype=BF16, device=device)
        grid = (Mc * H + 255) // 256
        cubin._call(fn_combine_fp32, grid, 1, 256, stream,
                    (c_void_p(part_c.data_ptr()), c_void_p(oc32.data_ptr()), c_int(Mc)))
        cubin._call(cubin.fn_combine_bf16, grid, 1, 256, stream,
                    (c_void_p(part_c.data_ptr()), c_void_p(ids_c.data_ptr()), c_void_p(oc16.data_ptr()), c_int(Mc)))
        torch.cuda.synchronize(device)
        _check_bits(f"crafted combine order moe_combine_v2 M={Mc}", oc32.cpu(), want32)
        _check_bits(f"crafted combine order moe_combine_bf16_v2 M={Mc}", oc16.cpu(), want32.to(BF16))

    # int64 topk_ids + bf16 topk_weights cast path produces bitwise identical output.
    y_i64 = run_kernels(cubin, w13, w2, x8[:4].contiguous(), wts8[:4].contiguous(), ids8[:4].to(torch.int64))
    torch.cuda.synchronize(device)
    _check_bits("int64 topk_ids cast parity", y_i64, out_by_m[4])

    # Masked ids (< 0) with explicitly NaN-prefilled h/part scratch must never leak NaNs.
    ids_masked = ids8[:4].clone()
    ids_masked[1, :] = -1
    ids_masked[2, 3] = -1
    max_u_m = TOPK * 4
    exp_m = torch.full((max_u_m,), -1, dtype=torch.int32, device=device)
    msk_m = torch.full((max_u_m,), -1, dtype=torch.int32, device=device)
    cnt_m = torch.full((1,), -1, dtype=torch.int32, device=device)
    h_m = torch.full((max_u_m, 4, I), float("nan"), dtype=BF16, device=device)
    part_m = torch.full((4, TOPK, H), float("nan"), dtype=FP32, device=device)
    y_masked = torch.full((4, H), float("nan"), dtype=BF16, device=device)
    x4 = x8[:4].contiguous()
    w4 = wts8[:4].contiguous()
    stream = c_void_p(torch.cuda.current_stream(device).cuda_stream)
    cubin._call(
        cubin.fn_union, 1, 1, 256, stream,
        (c_void_p(ids_masked.data_ptr()), c_int(4), c_void_p(exp_m.data_ptr()),
         c_void_p(msk_m.data_ptr()), c_void_p(cnt_m.data_ptr())),
    )
    cubin._call(
        cubin.fn_gate_up, I // 4, max_u_m, 256, stream,
        (c_void_p(w13.data_ptr()), c_void_p(x4.data_ptr()), c_void_p(exp_m.data_ptr()),
         c_void_p(msk_m.data_ptr()), c_void_p(cnt_m.data_ptr()), c_void_p(h_m.data_ptr()), c_int(4)),
    )
    cubin._call(
        cubin.fn_down, H // 8, max_u_m, 128, stream,
        (c_void_p(w2.data_ptr()), c_void_p(h_m.data_ptr()), c_void_p(exp_m.data_ptr()),
         c_void_p(msk_m.data_ptr()), c_void_p(cnt_m.data_ptr()), c_void_p(ids_masked.data_ptr()),
         c_void_p(w4.data_ptr()), c_void_p(part_m.data_ptr()), c_int(4)),
    )
    cubin._call(
        cubin.fn_combine_bf16, (4 * H + 255) // 256, 1, 256, stream,
        (c_void_p(part_m.data_ptr()), c_void_p(ids_masked.data_ptr()), c_void_p(y_masked.data_ptr()), c_int(4)),
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(y_masked).all(), "NaN leaked from masked slots"
    assert (y_masked[1] == 0).all(), "Fully masked row must output exact 0"
    _check_bits("masked batch row 0 unchanged", y_masked[0], singles[0])
    y_masked_ref = _torch_moe_ref(w13, w2, x4, w4, ids_masked, staged_bf16=False)
    cos_masked = F.cosine_similarity(y_masked[2].float(), y_masked_ref[2].float(), dim=0).item()
    assert cos_masked > 0.9999, f"Partial masked row cosine {cos_masked:.6f}"
    print("PASS: combine_bf16 bitwise parity, int64 cast, and masked ids (< 0) safety")

    # 4. CUDA graph capture & replay at M=1, 4, 8 (verifies no host sync & eager CUfunction handles).
    for M in (1, 4, 8):
        gx = x8[:M].clone()
        gw = wts8[:M].clone()
        gi = ids8[:M].clone()

        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(cap_stream):
            _ = run_kernels(cubin, w13, w2, gx, gw, gi)
        torch.cuda.current_stream(device).wait_stream(cap_stream)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            g_out = run_kernels(cubin, w13, w2, gx, gw, gi)

        # Replay with mutated inputs (reversed rows & shifted weights).
        gx.copy_(x8[:M].flip(0))
        gi.copy_(ids8[:M].flip(0))
        gw.copy_(wts8[:M].flip(0))
        g.replay()
        torch.cuda.synchronize(device)

        eager = run_kernels(cubin, w13, w2, gx, gw, gi)
        torch.cuda.synchronize(device)
        _check_bits(f"CUDA graph replay M={M}", g_out, eager)
    print("PASS: CUDA graph capture & replay (M=1, 4, 8)")

    # 5. Patched UnquantizedFusedMoEMethod integration: TRITON dispatch, non-TRITON fallback, missing cubin raises.
    layer = type(
        "MockLayer",
        (),
        {
            "w13_weight": w13,
            "w2_weight": w2,
            "activation": ns["MoEActivation"].SILU,
            "expert_map": None,
            "apply_router_weight_on_input": False,
            "has_bias": False,
            "w13_bias": None,
            "w2_bias": None,
            "dp_size": 1,
            "global_num_experts": E,
        },
    )()
    method_triton = ns["UnquantizedFusedMoEMethod"](ns["UnquantizedMoeBackend"].TRITON)
    method_triton.process_weights_after_loading(layer)
    assert getattr(method_triton, "_fi_moe_mod", None) is not None
    out_patched = method_triton.forward_native(layer, x8[:4].contiguous(), wts8[:4].contiguous(), ids8[:4].contiguous())
    torch.cuda.synchronize(device)
    _check_bits("patched forward_native TRITON M=4", out_patched, out_by_m[4])

    # Fallback checks on GPU tensors: M=9, FLASHINFER_CUTLASS, shared_experts, expert_map, non-SiLU, bias.
    x9 = torch.cat([x8, x8[:1]], dim=0).contiguous()
    w9 = torch.cat([wts8, wts8[:1]], dim=0).contiguous()
    i9 = torch.cat([ids8, ids8[:1]], dim=0).contiguous()
    assert method_triton.forward_native(layer, x9, w9, i9)[0] == "STOCK"
    assert method_triton.forward_native(layer, x8[:4], wts8[:4], ids8[:4], shared_experts=object())[0] == "STOCK"

    method_fi_cutlass = ns["UnquantizedFusedMoEMethod"](ns["UnquantizedMoeBackend"].FLASHINFER_CUTLASS)
    method_fi_cutlass.process_weights_after_loading(layer)
    assert method_fi_cutlass.forward_native(layer, x8[:4], wts8[:4], ids8[:4])[0] == "STOCK"

    layer.expert_map = torch.arange(E, dtype=torch.int32, device=device)
    assert method_triton.forward_native(layer, x8[:4], wts8[:4], ids8[:4])[0] == "STOCK"
    layer.expert_map = None

    layer.activation = ns["MoEActivation"].GELU
    assert method_triton.forward_native(layer, x8[:4], wts8[:4], ids8[:4])[0] == "STOCK"
    layer.activation = ns["MoEActivation"].SILU

    layer.apply_router_weight_on_input = True
    assert method_triton.forward_native(layer, x8[:4], wts8[:4], ids8[:4])[0] == "STOCK"
    layer.apply_router_weight_on_input = False

    layer.w13_bias = torch.zeros((E, 2 * I), dtype=BF16, device=device)
    assert method_triton.forward_native(layer, x8[:4], wts8[:4], ids8[:4])[0] == "STOCK"
    layer.w13_bias = None

    # Missing FI_MOE_CUBIN must raise at process_weights_after_loading (no silent fallback).
    ns_missing = _load_patched_namespace(updated, {"FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": None})
    m_missing = ns_missing["UnquantizedFusedMoEMethod"](ns_missing["UnquantizedMoeBackend"].TRITON)
    os.environ.pop("FI_MOE_CUBIN", None)
    try:
        try:
            m_missing.process_weights_after_loading(layer)
        except (RuntimeError, FileNotFoundError):
            pass
        else:
            raise AssertionError("Expected loud failure when FI_MOE_CUBIN is unset")
    finally:
        os.environ["FI_MOE_CUBIN"] = cubin_path
    print("PASS: patched UnquantizedFusedMoEMethod dispatch, fallbacks, and missing-cubin check")


def test_gpu_moe_fi() -> None:
    """Pytest entry point for GPU tests; skips cleanly when CUDA is unavailable."""
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("CUDA not available")
        except ImportError:
            print("SKIP: CUDA not available")
            return
    cubin_path, tmpdir = _resolve_or_compile_cubin(None)
    try:
        _run_gpu_suite(cubin_path)
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


# Source mutants of fi_kernels_v2.cu. Each must make the GPU suite fail (run in a subprocess, so a
# mutant that faults the CUDA context cannot poison the next one).
KERNEL_MUTANTS = {
    "gate_up_swap": ("const int row = j + (warp >= 4 ? I : 0);", "const int row = j + (warp >= 4 ? 0 : I);"),
    "combine_bf16_reversed": (
        "    for (int slot = 0; slot < TOPK; ++slot) {\n        const int e = __ldg(ids + m * TOPK + slot);",
        "    for (int slot = TOPK - 1; slot >= 0; --slot) {\n        const int e = __ldg(ids + m * TOPK + slot);",
    ),
    "combine_bf16_swap_last_two": (
        "        const int e = __ldg(ids + m * TOPK + slot);\n"
        "        if (e >= 0 && e < 256) sum = __fadd_rn(sum, part[(m * TOPK + slot) * H + o]);",
        "        const int s = slot >= 6 ? 13 - slot : slot;\n"
        "        const int e = __ldg(ids + m * TOPK + s);\n"
        "        if (e >= 0 && e < 256) sum = __fadd_rn(sum, part[(m * TOPK + s) * H + o]);",
    ),
    "combine_bf16_no_neg_skip": ("if (e >= 0 && e < 256) sum = __fadd_rn(", "if (e == e) sum = __fadd_rn("),
    "down_no_router_weight": (
        "dst[0] = bf16_round(w * a);\n            dst[1] = bf16_round(w * b);",
        "dst[0] = bf16_round(a);\n            dst[1] = bf16_round(b + 0.f * w);",
    ),
    "union_drops_last_row": (
        "const int rows = M < 8 ? (M > 0 ? M : 0) : 8;",
        "const int rows = M < 8 ? (M > 1 ? M - 1 : 0) : 8;",
    ),
}


def run_kernel_mutants(cubin_ref: str) -> int:
    """Compile each mutant of fi_kernels_v2.cu and require the GPU suite to fail on it."""
    # Repo layout (vm/ next to engine/) or VM layout (/content/fi/test_moe_fi.py + /content/fi/engine/).
    cands = [Path(os.environ.get("FI_MOE_CU", "")), ROOT / "engine" / "kernels" / "fi_kernels_v2.cu",
             VM_DIR / "engine" / "kernels" / "fi_kernels_v2.cu"]
    cu_src = next((c for c in cands if str(c) not in ("", ".") and c.is_file()), None)
    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    if not nvcc or cu_src is None:
        print(f"MUTANTS FAIL: cannot run (nvcc={nvcc}, source candidates={[str(c) for c in cands]})")
        return 1
    maj, minor = torch.cuda.get_device_capability(0)
    arch = (["-gencode", "arch=compute_120a,code=sm_120a"] if (maj, minor) == (12, 0)
            else [f"-arch=sm_{maj}{minor}"])
    text = cu_src.read_text()
    me = [sys.executable, str(Path(__file__).resolve()), "--gpu-only", "--cubin"]
    base = subprocess.run(me + [cubin_ref], capture_output=True, text=True)
    if base.returncode != 0:
        print("MUTANTS ABORT: unmutated cubin fails the suite\n" + (base.stdout + base.stderr)[-2000:])
        return 1
    survived = []
    with tempfile.TemporaryDirectory(prefix="fi-moe-mut-") as tmp:
        for name, (old, new) in KERNEL_MUTANTS.items():
            n = text.count(old)
            if n != 1:
                print(f"MUTANT {name}: anchor found {n} times (expected 1)")
                survived.append(name)
                continue
            src = Path(tmp) / f"{name}.cu"
            src.write_text(text.replace(old, new))
            out = Path(tmp) / f"{name}.cubin"
            cc = subprocess.run([nvcc, "-O3", "-cubin", *arch, "-o", str(out), str(src)],
                                capture_output=True, text=True)
            if cc.returncode != 0:
                print(f"MUTANT {name}: nvcc failed\n{cc.stderr[-800:]}")
                survived.append(name)
                continue
            r = subprocess.run(me + [str(out)], capture_output=True, text=True, timeout=900)
            tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
            verdict = "KILLED" if r.returncode != 0 else "SURVIVED"
            print(f"MUTANT {name}: {verdict} ({tail[0][:200]})")
            if r.returncode == 0:
                survived.append(name)
    print(f"MUTANTS: {len(KERNEL_MUTANTS) - len(survived)}/{len(KERNEL_MUTANTS)} killed")
    return 1 if survived else 0


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin", default=None, help="Path to compiled fi_kernels_v2 cubin")
    parser.add_argument("--gpu-only", action="store_true", help="skip the CPU tests (mutant subprocesses)")
    parser.add_argument("--mutants", action="store_true",
                        help="also compile fi_kernels_v2.cu mutants and require each to fail the GPU suite")
    args = parser.parse_args()

    if not args.gpu_only:
        test_patch_mechanics_and_cpu_fallbacks()
        print("PASS: CPU patch mechanics, idempotency, anchor/marker checks, and predicates")
        test_real_vllm_source_patch()
        print("PASS: real 32f238dfd unquantized_fused_moe_method.py patch placement (or SKIP above)")
        test_cpu_dispatch_truth_table()
        print("PASS: CPU dispatch truth table (identity weights, every fallback row, env unset inert)")
        test_cpu_emulator_and_mutations()
        print("PASS: CPU kernel emulator vs reference, batch invariance, and mutation kills")

    if not torch.cuda.is_available():
        print("SKIP: CUDA not available; skipping GPU MoE kernel tests")
        return 0

    cubin_path, tmpdir = _resolve_or_compile_cubin(args.cubin)
    try:
        _run_gpu_suite(cubin_path)
        print("ALL FI_MOE_KERNEL=fi TESTS PASSED")
        if args.mutants:
            return run_kernel_mutants(cubin_path)
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
