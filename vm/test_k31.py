#!/usr/bin/env python3
"""K31 gates: CPU checks, patch composition, SM120 correctness, and a cold-weight microbenchmark.

  --cpu       numpy reference tests (math, layout, routing, patch anchors, clang front end). Mac-safe.
  --compose   install every vm/patch_vllm_*.py twice on a pinned vLLM extract; idempotency + py_compile.
  --gpu       nvcc build + ptxas gate, dequant probe, K31 vs FP64 at the real shapes (every NT tail:
              M=1..9,15..17,31..33,63,64; correlated/random/skewed/hot routes; 3 layouts; int32/int64 ids;
              fp32/bf16 weights; strided x/out; poisoned workspace), directed sparse fixtures (masks,
              out-of-range and >32-bit ids, duplicate-id overflow, single contributions), vs vLLM Marlin
              W4A16 / FlashInfer CUTLASS W4A4 / b12x, the patched vLLM apply (fail-closed), graph replay
              with changed data, batch invariance and mutation sanity. Prints "K31 GATE PASS|FAIL", or
              "K31 KERNEL GATE PASS" (kernel-only, never a deployment gate) without --model-dir.
  --bench     cold-weight CUDA-graph timing per MoE layer vs Marlin / FlashInfer CUTLASS / b12x at
              M=1..9,12,16,17,24,32,33,48,64 (int32 ids, no cast in any timed graph, read-only L2 scrub).
              Prints "K31 BENCH ...", "K31 THRESHOLD ..." and "K31 GATE GO|NO-GO ...". GO needs the full
              correctness gate to have passed in the same invocation (--gpu --bench).

GPU modes need --model-dir (local RadixArk/Qwen4-35B-A3B-NVFP4 snapshot: config.json for vLLM and,
unless --synthetic, the routed-expert tensors). Example:
  python vm/test_k31.py --gpu --bench --model-dir $HF_SNAPSHOT --out-json runs/k31_bench.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVIEW = ROOT / "reference/kernel31"
sys.path.insert(0, str(ROOT / "engine/kernels"))
from fi_k31 import (  # noqa: E402
    CUBIN, H, I, K31Experts, compile_cubin, load_cubin, nt_for, probe,
)

E, TOPK, N_LAYERS = 256, 8, 40
# Every token-tile boundary of NT = 1, 2, 4, 8 (cnt per expert can reach M with skewed routes).
MS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64)
ROUTE_MODES = ("correlated", "random", "skewed", "hot")
BENCH_MS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64)
BACKENDS = ("marlin", "flashinfer_cutlass", "b12x")
HBM_GBPS = 1524.0          # G4 bwtest read roof (run 28 bwtest)
DEV = "cuda"               # cpu_gate_harness.py sets "cpu" to drive these gates against a kernel emulator
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
EXPERT_BYTES = 2 * I * H // 2 + 2 * I * H // 16 + H * I // 2 + H * I // 16


# ------------------------------------------------------------------------------------------------
# Weights: real NVFP4 checkpoint or synthetic NVFP4 (ModelOpt recipe)
# ------------------------------------------------------------------------------------------------
class Raw:
    """Raw ModelOpt layout of one MoE layer (gate rows first, unswizzled scales)."""

    def __init__(self, w13, s13, g13, a13, w2, s2, g2, a2):
        self.w13, self.s13, self.g13, self.a13 = w13, s13, g13, a13     # u8, e4m3, f32 [E,2], f32 [E,2]
        self.w2, self.s2, self.g2, self.a2 = w2, s2, g2, a2             # u8, e4m3, f32 [E], f32 [E]


def quantize_nvfp4(w):
    """[E, R, K] float32 CUDA -> (packed u8 [E,R,K/2], scales e4m3 [E,R,K/16], global f32 [E])."""
    import torch

    e, r, k = w.shape
    gs = (w.abs().amax(dim=(1, 2)) / (6.0 * 448.0)).clamp_min(1e-12)
    blocks = w.view(e, r, k // 16, 16)
    s8 = (blocks.abs().amax(-1) / 6.0 / gs.view(-1, 1, 1)).clamp(max=448.0).to(torch.float8_e4m3fn)
    sv = s8.float() * gs.view(-1, 1, 1)
    q = torch.where(sv[..., None] > 0, blocks / sv[..., None].clamp_min(1e-30), torch.zeros_like(blocks))
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w.device)
    codes = torch.bucketize(q.abs().clamp(max=6.0).contiguous(), mids).to(torch.uint8)
    codes |= (q < 0).to(torch.uint8) << 3
    codes = codes.view(e, r, k)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return packed, s8.contiguous(), gs.float()


def synthetic_layer(seed, device, n_experts=None):
    import torch

    n_experts = n_experts or E
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for rows, k in ((2 * I, H), (H, I)):
        w = torch.randn((n_experts, rows, k), generator=g, device=device) * 0.02
        # A few heavy rows so block scales span the e4m3 range.
        w[:, :: 97] *= 8.0
        out.append(quantize_nvfp4(w))
        del w
    (w13, s13, g13), (w2, s2, g2) = out
    a = torch.full((n_experts,), 4.0 / (6.0 * 448.0), device=device)
    return Raw(w13, s13, torch.stack([g13, g13], 1), torch.stack([a, a], 1), w2, s2, g2, a.clone())


class Checkpoint:
    """Per-expert ModelOpt NVFP4 tensors of a local snapshot (safetensors)."""

    PATTERN = r"(?:^|\.)layers\.{layer}\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$"

    def __init__(self, path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            self.files = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            self.files = {}
            for file in sorted(self.path.glob("*.safetensors")):
                with safe_open(str(file), "pt") as handle:
                    self.files.update(dict.fromkeys(handle.keys(), file.name))

    def layer(self, layer, device):
        import torch
        from safetensors import safe_open

        pattern = re.compile(self.PATTERN.format(layer=layer))
        found = {}
        for key, file in self.files.items():
            match = pattern.search(key)
            if match and "mtp" not in key.split("."):
                slot = int(match[1]), match[2], match[3]
                if slot in found:
                    raise RuntimeError(f"layer {layer}: two checkpoint keys map to {slot}: {found[slot][0]}, {key}")
                found[slot] = (key, file)
        if len(found) != E * 3 * 4:
            sample = [k for k in self.files if f"layers.{layer}.mlp.experts" in k][:8]
            raise RuntimeError(f"layer {layer}: expected {E * 12} per-expert NVFP4 tensors, found {len(found)}; "
                               f"sample keys {sample}. Use --synthetic.")
        handles = {}

        def get(e, proj, name):
            key, file = found[e, proj, name]
            if file not in handles:
                handles[file] = safe_open(str(self.path / file), "pt", device="cpu")
            return handles[file].get_tensor(key)

        w13 = torch.stack([torch.cat([get(e, "gate_proj", "weight"), get(e, "up_proj", "weight")]) for e in range(E)])
        s13 = torch.stack([torch.cat([get(e, "gate_proj", "weight_scale"), get(e, "up_proj", "weight_scale")])
                           for e in range(E)])
        g13 = torch.tensor([[float(get(e, p, "weight_scale_2")) for p in ("gate_proj", "up_proj")] for e in range(E)])
        a13 = torch.tensor([[float(get(e, p, "input_scale")) for p in ("gate_proj", "up_proj")] for e in range(E)])
        w2 = torch.stack([get(e, "down_proj", "weight") for e in range(E)])
        s2 = torch.stack([get(e, "down_proj", "weight_scale") for e in range(E)])
        g2 = torch.tensor([float(get(e, "down_proj", "weight_scale_2")) for e in range(E)])
        a2 = torch.tensor([float(get(e, "down_proj", "input_scale")) for e in range(E)])
        raw = Raw(*(t.to(device).contiguous() for t in (w13, s13, g13.float(), a13.float(), w2, s2,
                                                          g2.float(), a2.float())))
        assert raw.w13.dtype == torch.uint8 and tuple(raw.w13.shape) == (E, 2 * I, H // 2)
        assert raw.s13.dtype == torch.float8_e4m3fn and tuple(raw.s13.shape) == (E, 2 * I, H // 16)
        return raw


def load_layers(args, layers, device):
    if args.synthetic:
        return [synthetic_layer(1000 + layer, device) for layer in layers]
    checkpoint = Checkpoint(args.model_dir)
    return [checkpoint.layer(layer, device) for layer in layers]


# ------------------------------------------------------------------------------------------------
# Layout helpers (torch mirrors of vLLM)
# ------------------------------------------------------------------------------------------------
def swizzle(scale):
    """vLLM swizzle_blockscale for [E, rows, kb] with rows % 128 == 0 and kb % 4 == 0."""
    e, m, k = scale.shape
    return scale.reshape(e, m // 128, 4, 32, k // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(e, m, k)


def k31_from_raw(module, raw, *, swizzled, up_first, max_m=64):
    import torch

    # Byte views: cat/permute on uint8 avoid relying on float8 kernel coverage in torch.
    w13, s13 = raw.w13, raw.s13.view(torch.uint8)
    if up_first:
        w13 = torch.cat([w13[:, I:], w13[:, :I]], 1).contiguous()
        s13 = torch.cat([s13[:, I:], s13[:, :I]], 1).contiguous()
    s2 = raw.s2.view(torch.uint8)
    if swizzled:
        s13, s2 = swizzle(s13), swizzle(s2)
    return K31Experts(module, w13, s13, raw.g13[:, 0].contiguous(), raw.w2, s2, raw.g2, up_first=up_first,
                      swizzled=swizzled, max_m=max_m, topk=TOPK)


def dequant(packed, scales, gscale):
    """float64 [n, rows, K] from packed u8 / e4m3 scales / per-expert global scale."""
    import torch

    table = torch.tensor(E2M1, dtype=torch.float64, device=packed.device)
    codes = torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2).long()
    s = scales.float().double().repeat_interleave(16, dim=-1)
    return table[codes] * s * gscale.to(torch.float64).view(-1, 1, 1)


def list_cap(m):
    """Assignments per expert the kernel keeps (8 * NT for the launched variant)."""
    return 8 * nt_for(m)


def fp64_moe(raw, x, ids, tw, *, round_h=True, scale_mode="vllm", cap=None):
    """FP64 routed MoE on the raw tensors. Returns (y float64 [M, H], abs bound float64 [M, H]).

    cap: keep only the first `cap` assignments (ascending t * topk + slot) per expert, as the kernel
    does when duplicate ids push one expert past its list capacity. Ids outside [0, E) are skipped.
    """
    import torch

    m = x.shape[0]
    ids = ids.long()
    valid = (ids >= 0) & (ids < E)
    if cap is not None:
        flat = torch.where(valid, ids, torch.full_like(ids, -1)).reshape(-1)
        keep = torch.zeros_like(flat, dtype=torch.bool)
        for e in torch.unique(flat[flat >= 0]).tolist():
            keep[torch.nonzero(flat == e).reshape(-1)[:cap]] = True
        valid = keep.view_as(ids)
    experts = torch.unique(ids[valid]).tolist()
    y = torch.zeros((m, H), dtype=torch.float64, device=x.device)
    bound = torch.zeros_like(y)
    xd = x.double()
    for e in experts:
        g_gate = raw.g13[e, 0]
        g_up = raw.g13[e, 1] if scale_mode == "checkpoint" else g_gate
        w13 = dequant(raw.w13[e:e + 1], raw.s13[e:e + 1], torch.ones(1, device=x.device))[0]
        gate_w, up_w = w13[:I] * g_gate.double(), w13[I:] * g_up.double()
        w2 = dequant(raw.w2[e:e + 1], raw.s2[e:e + 1], raw.g2[e:e + 1])[0]
        rows, slots = torch.nonzero((ids == e) & valid, as_tuple=True)
        gate, up = xd[rows] @ gate_w.T, xd[rows] @ up_w.T
        h = gate / (1 + torch.exp(-gate)) * up
        if round_h:
            h = h.float().bfloat16().double()
        w = tw[rows, slots].double().view(-1, 1)
        y.index_add_(0, rows, w * (h @ w2.T))
        bound.index_add_(0, rows, w.abs() * (h.abs() @ w2.abs().T))
    return y, bound


def make_routes(m, mode, gen, device, n_experts=None):
    """topk ids [m, 8] int32 (the dtype vLLM's softmax router emits) and renormalized fp32 weights.

    correlated: tokens share a pool of 3.5 M experts (DFlash verify rows of one sequence route alike).
    random: independent uniform top-8 per row. skewed: every row routes to the same 8 experts, so each
    active expert gets cnt = M and every token tile nt < NT runs. hot: one expert in every row (cnt = M),
    the other 7 slots random, so full and sparse experts share one launch.
    """
    import torch

    n_experts = n_experts or E
    perm = lambda n: torch.randperm(n, generator=gen, device="cpu")  # noqa: E731
    if mode == "skewed":
        ids = perm(n_experts)[:TOPK].repeat(m, 1)
        ids = torch.stack([row[perm(TOPK)] for row in ids])           # slot order differs per row
    elif mode == "hot":
        hot = int(perm(n_experts)[0])
        others = torch.tensor([e for e in range(n_experts) if e != hot])
        ids = torch.stack([torch.cat([torch.tensor([hot]), others[perm(len(others))[:TOPK - 1]]])[perm(TOPK)]
                           for _ in range(m)])
    else:
        if mode == "random":
            pool = torch.arange(n_experts)
        else:
            pool = perm(n_experts)[:min(n_experts, max(TOPK, round(3.5 * m)))]
        ids = torch.stack([pool[perm(len(pool))[:TOPK]] for _ in range(m)])
    logits = torch.randn((m, TOPK), generator=gen, device="cpu")
    tw = torch.softmax(logits, -1).float()
    return ids.to(device=device, dtype=torch.int32).contiguous(), tw.to(device).contiguous()


def routes_from_trace(path, m, layers, gen, device):
    """Per-layer routes for an M-row step from a run31 route trace (JSONL), or None if M is absent.

    Uses the full per-row ids when the trace has them ("ids": [layer][row][slot]); otherwise rebuilds
    rows from the recorded per-layer union ("active_ids"), so U is exact and every row has TOPK
    distinct experts (row r slot k = union[(r * TOPK + k) % U]); multiplicity and slot order are not.
    """
    import torch

    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if record.get("rows") != m:
            continue
        out = []
        for layer in range(layers):
            if "ids" in record:
                ids = torch.tensor(record["ids"][layer][:m])
            else:
                union = record["active_ids"][layer]
                ids = torch.tensor([[union[(r * TOPK + k) % len(union)] for k in range(TOPK)] for r in range(m)])
            tw = torch.softmax(torch.randn((m, TOPK), generator=gen), -1).float()
            out.append((ids.to(device=device, dtype=torch.int32).contiguous(), tw.to(device).contiguous()))
        return out
    return None


def check_close(name, y, ref, bound, row_tol=1e-2):
    """Element bound: |y - ref| <= 2 ulp_bf16(ref) + 2^-9 * abs-sum; >= 99% within 1 ulp of bf16(ref);
    every token row within relL2 row_tol (rows with an all-zero reference must be exactly zero)."""
    import torch

    yd = y.double()
    ulp = torch.where(ref.abs() > 0, 2.0 ** (torch.floor(torch.log2(ref.abs().clamp_min(1e-38))) - 7),
                      torch.full_like(ref, 2.0 ** -133))
    err = (yd - ref).abs()
    ok = err <= 2 * ulp + 2.0 ** -9 * bound
    within = (yd - ref.float().bfloat16().double()).abs() <= ulp
    rel = float(torch.linalg.vector_norm(yd - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-30))
    # Per-row check (k31 round 2): a localized error (one token row, one slot) is a small share of
    # the whole sample and can hide under the global 99 % rule.
    row_norm = torch.linalg.vector_norm(ref, dim=1)
    row_rel = torch.linalg.vector_norm(yd - ref, dim=1) / row_norm.clamp_min(1e-30)
    row_rel = torch.where(row_norm > 0, row_rel, (yd != 0).any(dim=1).double())
    worst_row = float(row_rel.max()) if row_rel.numel() else 0.0
    if not bool(ok.all()) or float(within.double().mean()) < 0.99 or worst_row > row_tol:
        bad = torch.nonzero(~ok)[:4].tolist()
        raise AssertionError(f"{name}: relL2={rel:.3e} worst_row_relL2={worst_row:.3e} "
                             f"within1ulp={float(within.double().mean()):.4f} violations={int((~ok).sum())} "
                             f"first={bad}")
    return rel


# ------------------------------------------------------------------------------------------------
# vLLM baselines
# ------------------------------------------------------------------------------------------------
@contextmanager
def vllm_context(model_dir, backend):
    import torch
    from vllm.config import KernelConfig, ModelConfig, VllmConfig, set_current_vllm_config

    config = VllmConfig(
        model_config=ModelConfig(model=str(model_dir), dtype="bfloat16", trust_remote_code=True,
                                 skip_tokenizer_init=True, max_model_len=4096, language_model_only=True),
        # Serving runs with --disable-flashinfer-autotune (vm/smoke_vllm.py server_extra).
        kernel_config=KernelConfig(moe_backend=backend, enable_flashinfer_autotune=False),
    )
    with set_current_vllm_config(config), torch.device("cuda"), torch.inference_mode():
        yield config


_COUNTER = [0]


def vllm_moe(model_dir, backend, raw, *, k31=False, env=None):
    """Stock (or K31-patched) ModelOptNvFp4FusedMoE for `backend` with raw's weights.

    Returns (routed layer, call, ids_dtype). call(x, ids, tw) converts nothing: callers pre-cast ids to
    ids_dtype outside any timed region, as vLLM's router already emits that dtype.
    """
    import torch
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    _COUNTER[0] += 1
    env = {"FI_K31": "1" if k31 else "0", **(env or {})}
    with patch.dict(os.environ, env), vllm_context(model_dir, backend):
        quant = ModelOptNvFp4Config("NVFP4", True, None, [], 16)
        runner = FusedMoEFactory(num_experts=E, top_k=TOPK, hidden_size=H, intermediate_size=I,
                                 params_dtype=torch.bfloat16, renormalize=True, quant_config=quant,
                                 prefix=f"k31test{_COUNTER[0]}.layers.0.mlp.experts", activation="silu")
        routed = runner.routed_experts
        with torch.no_grad():
            routed.w13_weight.data.copy_(raw.w13)
            routed.w13_weight_scale.data.copy_(raw.s13)
            routed.w13_weight_scale_2.data.copy_(raw.g13)
            routed.w13_input_scale.data.copy_(raw.a13.reshape(routed.w13_input_scale.shape))
            routed.w2_weight.data.copy_(raw.w2)
            routed.w2_weight_scale.data.copy_(raw.s2)
            routed.w2_weight_scale_2.data.copy_(raw.g2)
            routed.w2_input_scale.data.copy_(raw.a2.reshape(routed.w2_input_scale.shape))
        routed.quant_method.process_weights_after_loading(routed)
        backend_name = getattr(routed.quant_method.nvfp4_backend, "value", "?")
        print(f"K31 vLLM layer backend={backend} nvfp4_backend={backend_name} "
              f"experts={type(routed.quant_method.moe_kernel.fused_experts).__name__} "
              f"k31_bound={getattr(routed, '_fi_k31', None) is not None}", flush=True)
    ids_dtype = routed.quant_method.topk_indices_dtype or torch.int32

    def call(x, ids, tw, *, k31_env=None):
        if ids.dtype != ids_dtype:
            raise TypeError(f"pre-cast topk ids to {ids_dtype} outside the timed region (got {ids.dtype})")
        run_env = env if k31_env is None else {**env, "FI_K31": k31_env}
        with patch.dict(os.environ, run_env), torch.inference_mode():
            return routed.quant_method.apply(routed, x, tw, ids, None, None)

    return routed, call, ids_dtype


def init_vllm():
    import torch
    from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment

    from vllm.config import VllmConfig, set_current_vllm_config

    torch.cuda.set_device(0)
    directory = tempfile.mkdtemp(prefix="k31-dist-")
    # initialize_model_parallel reads parallel_config from the current vLLM config (run33b failed without it).
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=Path(directory, "dist").as_uri())
        ensure_model_parallel_initialized(1, 1)
    try:
        from vllm.v1.worker.workspace import init_workspace_manager

        init_workspace_manager(torch.device("cuda"))
    except Exception as exc:  # noqa: BLE001
        print(f"K31 note: workspace manager init skipped: {exc}", flush=True)


def install_cubin_for_server(cubin, sha256):
    """Publish a passed candidate beside the installed vLLM loader."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("vLLM not importable; cannot publish the K31 cubin")
    root = Path(spec.origin).resolve().parent
    if not (root / "model_executor/layers/quantization/fi_k31.py").is_file():
        raise RuntimeError("K31 overlay not installed; cannot publish the cubin")
    sys.path.insert(0, str(HERE))
    from patch_vllm_k31 import install_cubin

    from vllm.model_executor.layers.quantization import fi_k31 as installed

    dest = install_cubin(root, cubin).resolve()
    with patch.dict(os.environ, {}):
        os.environ.pop("FI_K31_CUBIN", None)
        default, _, _ = installed._settings()
    if Path(default).resolve() != dest or installed.file_sha256(dest) != sha256:
        raise AssertionError(f"server default did not resolve to the gated cubin: {default}")
    installed.validated_nts(dest, sha256)


# ------------------------------------------------------------------------------------------------
# Correctness gate
# ------------------------------------------------------------------------------------------------
def probe_gate(module):
    import torch

    bits = probe(module).cpu()
    codes = torch.tensor(E2M1, dtype=torch.float64)
    scales = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().double()
    want = (scales[:, None] * codes[None, :] * 2.0 ** -8).float().bfloat16()
    # Exactness: the expected bf16 must reproduce the float64 product.
    assert torch.equal(want.double(), scales[:, None] * codes[None, :] * 2.0 ** -8)
    got = bits[:127].view(torch.bfloat16)
    if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
        bad = torch.nonzero(got.view(torch.int16) != want.view(torch.int16))[:8].tolist()
        raise AssertionError(f"dequant probe mismatch (subnormal bf16 multiply?) at [scale, code] {bad}")
    print("K31 GPU PASS dequant probe: 16 codes x 127 scales bit-exact (bf16 subnormal operand honoured)",
          flush=True)


def poison(experts):
    """NaN-fill the workspace: any read of h or a partial the kernel did not write this call shows up."""
    experts.h.fill_(float("nan"))
    experts.part.fill_(float("nan"))


def strided(t, pad=128):
    """The same values in a row-strided view (stride H + pad) whose padding is NaN."""
    import torch

    big = torch.full((t.shape[0], t.shape[1] + pad), float("nan"), dtype=t.dtype, device=t.device)
    big[:, :t.shape[1]] = t
    return big[:, :t.shape[1]]


def run_case(experts, raw, x, ids, tw, name, *, strided_io=False, ref=None, cap=None, row_tol=1e-2):
    """One poisoned K31 call (optionally strided x and a pitched, sentinel-guarded out) vs FP64."""
    import torch

    m = x.shape[0]
    poison(experts)
    if strided_io:
        big = torch.full((m + 2, H + 128), 3.0, dtype=torch.bfloat16, device=x.device)
        y = experts(strided(x), ids, tw, big[:, :H])[:m]
        if not (torch.all(big[m:] == 3.0) and torch.all(big[:m, H:] == 3.0)):
            raise AssertionError(f"{name}: wrote outside out[:M, :H] of a pitched output")
    else:
        y = experts(x, ids, tw)
    if ref is None:
        ref = fp64_moe(raw, x, ids, tw.float(), cap=cap)
    return check_close(name, y, *ref, row_tol=row_tol)


def kernel_gate(module, raws, max_m):
    import torch

    gen = torch.Generator().manual_seed(31)
    layouts = ((True, True), (False, False), (True, False))
    ms = [m for m in MS if m <= max_m]
    for li, raw in enumerate(raws):
        gdiff = float(((raw.g13[:, 0] - raw.g13[:, 1]).abs() / raw.g13[:, 0].abs().clamp_min(1e-30)).max())
        print(f"K31 GPU note layer{li}: max |gs_gate - gs_up| / gs_gate = {gdiff:.3e} "
              f"(K31, like vLLM, serves both w13 halves with gs_gate)", flush=True)
        bound_layouts = {lay: k31_from_raw(module, raw, swizzled=lay[0], up_first=lay[1]) for lay in layouts}
        worst = 0.0
        for case, m in enumerate(ms):
            for mode in ROUTE_MODES:
                ids, tw = make_routes(m, mode, gen, DEV)
                if mode == "skewed":
                    assert int(torch.unique(ids, return_counts=True)[1].max()) == m   # cnt = M: all tiles run
                if case % 3 == 1:
                    ids[0, 0] = -1                                  # padded / masked slot
                x = (torch.randn((m, H), generator=gen).to(DEV) * (1 + 4 * (case % 2))).bfloat16()
                refs = {}
                for lay_i, (lay, experts) in enumerate(bound_layouts.items()):
                    k = case + lay_i
                    call_ids = ids.long() if k % 2 else ids
                    call_tw = tw.bfloat16() if k % 4 == 3 else tw
                    if call_tw.dtype not in refs:
                        refs[call_tw.dtype] = fp64_moe(raw, x, ids, call_tw.float())
                    rel = run_case(experts, raw, x, call_ids.contiguous(), call_tw.contiguous(),
                                   f"layer{li} M={m} {mode} layout={lay} ids={call_ids.dtype} tw={call_tw.dtype}",
                                   strided_io=k % 3 == 0, ref=refs[call_tw.dtype])
                    worst = max(worst, rel)
        # All slots invalid -> exact zeros.
        experts = bound_layouts[True, True]
        ids = torch.full((4, TOPK), -1, dtype=torch.int64, device=DEV)
        y = experts(torch.randn((4, H), device=DEV).bfloat16(), ids, torch.ones((4, TOPK), device=DEV))
        assert torch.count_nonzero(y) == 0
        print(f"K31 GPU PASS layer{li} vs FP64: M={ms}, routes={ROUTE_MODES}, 3 layouts, ids i32/i64, "
              f"tw f32/bf16, strided x/out, poisoned workspace, masked slots; worst relL2={worst:.3e}", flush=True)


def sparse_gate(module, raw):
    """Directed fixtures: id bounds, >32-bit ids, masked rows, duplicate-id overflow, single contributions."""
    import torch

    experts = k31_from_raw(module, raw, swizzled=True, up_first=True)
    gen = torch.Generator().manual_seed(17)
    dev = DEV

    def xs(m):
        return torch.randn((m, H), generator=gen).to(dev).bfloat16()

    # 1. Bounds (int64): E-1, E, 2^32, 2^32 + 5 (narrows to 5 without the range check), -1; a fully
    #    masked row inside a partially valid call; hand-picked weights with a zero and a non-unit sum.
    ids = torch.tensor([[E - 1, E, 1 << 32, -1, 0, 7, 9, 11],
                        [(1 << 32) + 5, 3, 4, 5, 6, 8, 10, 12],
                        [-1] * TOPK], dtype=torch.int64, device=dev)
    tw = torch.tensor([[0.5, 0.3, 0.2, 0.9, 0.0, 1.5, 0.25, 0.125],
                       [0.7, 0.1, 0.05, 0.6, 0.3, 0.2, 0.01, 1.0],
                       [1.0] * TOPK], dtype=torch.float32, device=dev)
    run_case(experts, raw, xs(3), ids, tw, "bounds int64", strided_io=True)
    ids32 = torch.tensor([[E - 1, E, 511, -1, 0, 7, 9, 11],
                          [100000, 3, 4, 5, 6, 8, 10, 12],
                          [-1] * TOPK], dtype=torch.int32, device=dev)
    run_case(experts, raw, xs(3), ids32, tw, "bounds int32")
    # 2. Duplicate ids inside rows: no overflow (cnt 4 <= 8), then overflow at M = 8 (expert 5 gets
    #    13 assignments, list capacity 8: assignments 9..13 must contribute zero, deterministically).
    dup = torch.tensor([[5, 5, 1, 2, 3, 4, 6, 7], [5, 9, 5, 10, 11, 12, 13, 14]], dtype=torch.int32, device=dev)
    run_case(experts, raw, xs(2), dup, torch.rand((2, TOPK), generator=gen).to(dev), "duplicates (no overflow)")
    rows = []
    for t in range(8):
        others = [e for e in torch.randperm(E, generator=gen).tolist() if e != 5][:TOPK]
        row = [5, 5] + others[:6] if t < 5 else [5] + others[:7]
        rows.append(row)
    over = torch.tensor(rows, dtype=torch.int32, device=dev)
    tw8 = torch.rand((8, TOPK), generator=gen).to(dev)
    run_case(experts, raw, xs(8), over, tw8, "duplicate overflow M=8", cap=list_cap(8))
    # 3. Single contributions: one valid slot (first, then a low-weight last slot) per row.
    for slot, weight in ((0, 1.0), (TOPK - 1, 0.01)):
        ids1 = torch.full((1, TOPK), -1, dtype=torch.int32, device=dev)
        ids1[0, slot] = min(200, E - 1)
        tw1 = torch.zeros((1, TOPK), device=dev)
        tw1[0, slot] = weight
        run_case(experts, raw, xs(1), ids1, tw1, f"single contribution slot={slot} w={weight}", row_tol=5e-3)
    print("K31 GPU PASS sparse fixtures: id bounds (E-1, E, 511, 2^32, 2^32+5), masked row, zero/non-unit "
          "weights, duplicate ids with and without list overflow, single-slot contributions", flush=True)


def within_one_bf16_step(a, b):
    import torch

    ai, bi = (t.view(torch.int16).to(torch.int32) for t in (a, b))
    ai = torch.where(ai < 0, -32768 - ai, ai)
    bi = torch.where(bi < 0, -32768 - bi, bi)
    return torch.isfinite(a) & torch.isfinite(b) & ((ai - bi).abs() <= 1)


def replay_gate(module, raw, max_m):
    """Graph replay determinism and changed-data replays through one workspace, batch invariance."""
    import torch

    experts = k31_from_raw(module, raw, swizzled=True, up_first=True)
    gen = torch.Generator().manual_seed(7)
    for m in [m for m in (8, 16, 32, 64) if m <= max_m]:
        ids, tw = make_routes(m, "skewed", gen, DEV)
        x = torch.randn((m, H), generator=gen).to(DEV).bfloat16()
        sx, sids, stw = x.clone(), ids.clone(), tw.clone()            # static graph inputs
        out = torch.empty((m, H), dtype=torch.bfloat16, device=DEV)
        experts(sx, sids, stw, out)
        first = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            experts(sx, sids, stw, out)
        for _ in range(50):
            out.fill_(7)
            graph.replay()
            if not torch.equal(out.view(torch.int16), first.view(torch.int16)):
                raise AssertionError(f"M={m}: graph replay is not bitwise deterministic")
        torch.cuda.synchronize()
        assert torch.count_nonzero(experts.counters) == 0, "tile tickets not reset"
        # Changed data through the same captured workspace: other routes, half the slots masked, a hot expert.
        masked, mtw = make_routes(m, "random", gen, DEV)
        masked[:, ::2] = -1
        variants = [make_routes(m, "random", gen, DEV), (masked, mtw), make_routes(m, "hot", gen, DEV)]
        for vi, (ids2, tw2) in enumerate(variants):
            x2 = torch.randn((m, H), generator=gen).to(DEV).bfloat16()
            sids.copy_(ids2)
            stw.copy_(tw2)
            sx.copy_(x2)
            poison(experts)
            out.fill_(7)
            graph.replay()
            torch.cuda.synchronize()
            check_close(f"replay M={m} variant={vi}", out, *fp64_moe(raw, x2, ids2, tw2))
            assert torch.count_nonzero(experts.counters) == 0, "tile tickets not reset after a changed replay"
        sids.copy_(ids)
        stw.copy_(tw)
        sx.copy_(x)
        graph.replay()
        if not torch.equal(out.view(torch.int16), first.view(torch.int16)):
            raise AssertionError(f"M={m}: replay after changed data differs from the first result")
        # Batch invariance: prefixes inside the same NT must be bit-identical; across NT variants the
        # math is the same, so report (and bound) any difference.
        for mm in sorted({1, 2, m // 2 + 1, m - 1, m}):
            y = experts(x[:mm].contiguous(), ids[:mm].contiguous(), tw[:mm].contiguous())
            same = torch.equal(y.view(torch.int16), first[:mm].view(torch.int16))
            if not same and nt_for(mm) == nt_for(m):
                raise AssertionError(f"batch invariance broken at M={mm} inside the M={m} batch")
            if not same:
                if not bool(within_one_bf16_step(y, first[:mm]).all()):
                    raise AssertionError(f"M={mm} vs M={m} (different NT) differ by more than 1 bf16 ulp")
                print(f"K31 GPU WARN batch invariance across NT: M={mm} vs M={m} within 1 ulp, not bitwise",
                      flush=True)
        del graph
    print("K31 GPU PASS replay: graph replays bitwise equal at M=8..64 skewed (all tiles), changed-data "
          "replays (random, masked, hot) vs FP64 through one poisoned workspace, tickets reset, batch invariant",
          flush=True)


def mutation_gate(module, raw):
    import torch

    gen = torch.Generator().manual_seed(11)
    ids, tw = make_routes(8, "correlated", gen, DEV)
    x = torch.randn((8, H), generator=gen).to(DEV).bfloat16()
    ref, bound = fp64_moe(raw, x, ids, tw)
    good = k31_from_raw(module, raw, swizzled=True, up_first=True)
    check_close("mutation baseline", good(x, ids, tw), ref, bound)
    mutants = {}

    def mutant(name, edit=None, ids_m=ids, tw_m=tw):
        experts = k31_from_raw(module, raw, swizzled=True, up_first=True)
        if edit is not None:
            edit(experts)
        mutants[name] = (experts, ids_m, tw_m)

    mutant("half order", lambda e: setattr(e, "flags", e.flags ^ 2))
    mutant("scale layout", lambda e: setattr(e, "flags", e.flags ^ 4))
    mutant("nibble order", lambda e: setattr(e, "w13", ((e.w13 & 0xF) << 4 | (e.w13 >> 4)).contiguous()))
    mutant("gate_up global scale dropped", lambda e: setattr(e, "gs13", torch.ones_like(e.gs13)))
    mutant("down global scale dropped", lambda e: setattr(e, "gs2", torch.ones_like(e.gs2)))
    slot = int(tw[0].argmax())                                         # the heaviest slot of row 0
    hit = int(ids[0, slot])

    def corrupt(e):
        e.w2 = e.w2.clone()
        e.w2[hit, :64] ^= 0x22
    mutant("one expert's w2 rows", corrupt)
    wrong = ids.clone()
    wrong[0, slot] = next(v for v in range(E) if v not in set(ids[0].tolist()))
    mutant("wrong expert for one slot", ids_m=wrong)
    mutant("top-k weights ignored", tw_m=torch.ones_like(tw))
    mutant("top-k weights squared", tw_m=tw * tw)
    for name, (experts, ids_m, tw_m) in mutants.items():
        try:
            check_close(name, experts(x, ids_m, tw_m), ref, bound)
        except AssertionError:
            continue
        raise AssertionError(f"mutation '{name}' was not detected by the tolerance gate")
    print(f"K31 GPU PASS mutation sanity: {', '.join(mutants)} all rejected", flush=True)


def _rel(a, b):
    import torch

    return float(torch.linalg.vector_norm(a.double() - b.double()) / torch.linalg.vector_norm(b.double()))


def backend_gate(module, model_dir, raw, required, max_m):
    """vLLM baselines on the same weights. Fail-closed: every required backend must build."""
    import torch

    gen = torch.Generator().manual_seed(5)
    cases = []
    for m, mode in ((1, "correlated"), (4, "correlated"), (8, "correlated"), (8, "skewed"), (16, "correlated"),
                    (64, "random")):
        if m > max_m:
            continue
        ids, tw = make_routes(m, mode, gen, DEV)
        x = (torch.randn((m, H), generator=gen).to(DEV)).bfloat16()
        cases.append((m, mode, x, ids, tw, fp64_moe(raw, x, ids, tw, round_h=False)[0]))
    ours = k31_from_raw(module, raw, swizzled=True, up_first=True)
    k31_y = {(m, mode): ours(x, ids, tw).clone() for m, mode, x, ids, tw, _ in cases}
    k31_err = {key: _rel(k31_y[key], ref) for key, (m, mode, x, ids, tw, ref) in
               zip(k31_y, cases)}
    results, outputs = {}, {}
    for backend in BACKENDS:
        try:
            routed, call, ids_dtype = vllm_moe(model_dir, backend, raw)
            errs, ys = {}, {}
            for m, mode, x, ids, tw, ref in cases:
                y = call(x, ids.to(ids_dtype), tw)
                ys[m, mode] = y.clone()
                errs[m, mode] = _rel(y, ref)
            results[backend], outputs[backend] = errs, ys
            print(f"K31 GPU backend {backend}: relL2 vs FP64 {errs} | k31 {k31_err}", flush=True)
            del routed
        except Exception as exc:  # noqa: BLE001
            print(f"K31 GPU backend {backend} UNAVAILABLE: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    missing = [b for b in required if b not in results]
    if missing:
        raise AssertionError(f"required vLLM baselines unavailable: {missing} (pass --require-backends to narrow)")
    if "marlin" in results:
        for key, err in results["marlin"].items():
            # The FP64 reference shares K31's decode conventions; Marlin is an independent decode. If the
            # shared convention were wrong, Marlin would sit far from FP64 and far from K31.
            assert err <= 2e-2, f"Marlin W4A16 far from the FP64 reference at {key}: {err:.3e} (decode convention?)"
            direct = _rel(k31_y[key], outputs["marlin"][key])
            assert direct <= 2e-2, f"K31 vs Marlin W4A16 relL2 {direct:.3e} at {key}"
            assert k31_err[key] <= 1.05 * err + 1e-4, f"k31 less accurate than Marlin W4A16 at {key}"
    for backend in ("flashinfer_cutlass", "b12x"):
        for key, err in results.get(backend, {}).items():
            assert k31_err[key] <= 1.05 * err + 1e-4, f"k31 less accurate than {backend} W4A4 at {key}"
    print(f"K31 GPU PASS vLLM baselines {sorted(results)}: K31 within Marlin W4A16 error and direct relL2 "
          f"<= 2e-2 vs Marlin", flush=True)
    return results


def patched_gate(module, model_dir, raw, cubin_sha):
    """Exercise the installed overlay with the staged cubin before publishing it."""
    import torch

    try:
        import vllm.model_executor.layers.quantization.fi_k31 as installed
    except ImportError as exc:
        raise AssertionError("vm/patch_vllm_k31.py overlay not installed in this vLLM (run it first, or "
                             "--kernel-only for a kernel bring-up that is not a deployment gate)") from exc
    candidate = Path(module.path)
    installed.validated_nts(candidate, cubin_sha)
    gen = torch.Generator().manual_seed(9)
    plans = (("marlin", "1", "retained"), ("flashinfer_cutlass", "0", "zero-copy"),
             ("b12x", "0", "bind-or-released"), ("b12x", "1", "bind"))
    for backend, keep, expect in plans:
        tag = f"patched {backend} KEEP_SOURCE={keep}"
        with patch.dict(os.environ, {}):
            env = {"FI_K31_MAX_M": "8", "FI_K31_KEEP_SOURCE": keep, "FI_K31_CUBIN": str(candidate)}
            routed, call, ids_dtype = vllm_moe(model_dir, backend, raw, k31=True, env=env)
            binding = getattr(routed, "_fi_k31", None)
            why = getattr(routed, "_fi_k31_reason", None)
            if binding is None:
                if expect == "bind-or-released" and why and "released the source tensors" in why:
                    print(f"K31 GPU PASS {tag}: falls back (sources released); run29-d needs "
                          f"FI_K31_KEEP_SOURCE=1", flush=True)
                    continue
                raise AssertionError(f"{tag}: K31 not bound: {why}")
            experts = binding[0]
            if Path(experts.module.path) != candidate or experts.module.sha256 != cubin_sha:
                raise AssertionError(f"{tag}: bound cubin {experts.module.path} is not the gated one")
            zero_copy = all(getattr(experts, k).data_ptr() == getattr(routed, n).data_ptr() for k, n in
                            (("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"),
                             ("s2", "w2_weight_scale")))
            if expect == "zero-copy" and not zero_copy:
                raise AssertionError(f"{tag}: expected a zero-copy binding")
            if expect == "retained" and (zero_copy or experts.flags != 0):
                raise AssertionError(f"{tag}: expected retained raw gate-first sources")
            for m in (1, 8, 9):
                ids, tw = make_routes(m, "correlated", gen, DEV)
                ids = ids.to(ids_dtype)
                x = torch.randn((m, H), generator=gen).to(DEV).bfloat16()
                before = experts.calls
                y = call(x, ids, tw)
                if m <= 8:
                    if experts.calls != before + 1:
                        raise AssertionError(f"{tag} M={m}: patched apply did not dispatch K31")
                    direct = experts(x, ids, tw)
                    assert torch.equal(y.view(torch.int16), direct.view(torch.int16)), "patched apply != K31"
                    check_close(f"{tag} M={m}", y, *fp64_moe(raw, x, ids, tw))
                    if m == 8:
                        graph = torch.cuda.CUDAGraph()
                        before_capture = experts.calls
                        with torch.cuda.graph(graph):
                            captured = call(x, ids, tw)
                        assert experts.calls == before_capture + 1, f"{tag}: capture bypassed K31"
                        graph.replay()
                        assert torch.equal(captured.view(torch.int16), direct.view(torch.int16)), tag
                        del graph, captured
                else:
                    if experts.calls != before:
                        raise AssertionError(f"{tag}: K31 dispatched above FI_K31_MAX_M")
                    stock = call(x, ids, tw, k31_env="0")             # same layer, stock path
                    rel = _rel(y, stock)
                    assert rel <= 1e-3, f"{tag} M=9 differs from the same layer's stock path: {rel:.3e}"
            print(f"K31 GPU PASS {tag}: bound ({'zero-copy' if zero_copy else 'retained source'}) from the "
                  f"staged cubin, M<=8 dispatches K31 (== direct, vs FP64 ok), M=9 stays stock", flush=True)
            del call, routed, binding, experts


def correctness(module, args, cubin_sha):
    """Returns True when the vLLM integration checks ran (a deployment gate), False for kernel-only."""
    import torch

    probe_gate(module)
    raws = load_layers(args, args.layers_gpu, DEV)
    kernel_gate(module, raws, args.max_m)
    sparse_gate(module, raws[0])
    replay_gate(module, raws[0], args.max_m)
    mutation_gate(module, raws[0])
    integrated = args.model_dir is not None and not args.kernel_only
    if integrated:
        # Marlin W4A16 is the independent decode check: always required for a deployment gate.
        backend_gate(module, args.model_dir, raws[0], sorted(set(args.require_backends) | {"marlin"}), args.max_m)
        patched_gate(module, args.model_dir, raws[0], cubin_sha)
    del raws
    torch.cuda.empty_cache()
    return integrated and not args.synthetic     # synthetic weights never make a deployment gate


# ------------------------------------------------------------------------------------------------
# Cold-weight benchmark
# ------------------------------------------------------------------------------------------------
def graph_time(work, evict, reps=100):
    import torch

    work()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        work()
    for _ in range(10):
        evict()
        graph.replay()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for start, end in zip(starts, ends):
        evict()
        start.record()
        graph.replay()
        end.record()
    ends[-1].synchronize()
    values = sorted(s.elapsed_time(e) * 1000 for s, e in zip(starts, ends))
    return statistics.median(values), values[math.ceil(0.95 * len(values)) - 1]


def benchmark(module, args, gate_passed):
    import torch

    n = args.bench_layers
    raws = load_layers(args, list(range(n)), "cuda")
    # Read-only L2 scrub (k31 round 2): summing 512 MiB (4x L2) leaves only clean lines, so no dirty
    # write-back lands inside the timed replay.
    scratch = torch.zeros(128 << 20, dtype=torch.float32, device=DEV)
    sink = torch.empty((), dtype=torch.float32, device=DEV)

    def evict():
        torch.sum(scratch, dim=0, out=sink)

    # Every arm: call(x, ids, tw) with ids already in its dtype and its own output allocation (as served).
    k31_layers = [k31_from_raw(module, raw, swizzled=True, up_first=True) for raw in raws]
    arms = {"k31": ([(lambda x, ids, tw, e=e: e(x, ids, tw)) for e in k31_layers], torch.int32)}
    if args.model_dir is not None:
        for backend in BACKENDS:
            try:
                built = [vllm_moe(args.model_dir, backend, raw) for raw in raws]
                arms[backend] = ([call for _, call, _ in built], built[0][2])
            except Exception as exc:  # noqa: BLE001
                print(f"K31 BENCH {backend} UNAVAILABLE: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
    gen = torch.Generator().manual_seed(2026)
    traces = {("trace" if len(args.routes_jsonl) == 1 else f"trace:{path.stem}"): path
              for path in args.routes_jsonl}
    modes = ("correlated", "random", *traces)
    rows, table = [], {}
    for mode in modes:
        for m in args.bench_ms:
            if mode in traces:
                routes = routes_from_trace(traces[mode], m, n, gen, "cuda")
                if routes is None:
                    continue
            else:
                routes = [make_routes(m, mode, gen, DEV) for _ in range(n)]
            xs = [torch.randn((m, H), generator=gen).to(DEV).bfloat16() for _ in range(n)]
            u = statistics.mean(len(torch.unique(ids[(ids >= 0) & (ids < E)])) for ids, _ in routes)
            floor_us = u * EXPERT_BYTES / (HBM_GBPS * 1e3)
            line = {"M": m, "route": mode, "U": u, "floor_us": floor_us}
            for arm, (calls, ids_dtype) in arms.items():
                cast = [(ids.to(ids_dtype).contiguous(), tw) for ids, tw in routes]   # outside the graph

                def work(calls=calls, cast=cast, xs=xs):
                    for call, (ids, tw), x in zip(calls, cast, xs):
                        call(x, ids, tw)
                try:
                    med, p95 = graph_time(work, evict)
                    line[arm] = med / n
                    line[arm + "_p95"] = p95 / n
                except Exception as exc:  # noqa: BLE001
                    print(f"K31 BENCH {arm} M={m} failed: {type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
            rows.append(line)
            table[mode, m] = line
            cells = " ".join(f"{arm}={line[arm]:.2f}us" for arm in arms if arm in line)
            print(f"K31 BENCH M={m} route={mode} U={u:.1f} floor={floor_us:.2f}us {cells} "
                  f"(per MoE layer, cold weights, median of 100 graph replays x {n} layers)", flush=True)
    # Gate (stated thresholds): Marlin W4A16 is the 1-user production path.
    verdict, why = "NO-GO", []
    c8 = table.get(("correlated", 8), {})
    if not gate_passed:
        why.append("the full correctness gate did not pass in this invocation (run --gpu --bench with --model-dir)")
    if "marlin" in c8 and "k31" in c8:
        saving_round = N_LAYERS * (c8["marlin"] - c8["k31"])
        small_ok = all(("correlated", m) in table and
                       table[("correlated", m)].get("k31", 1e9) <= table[("correlated", m)].get("marlin", 0)
                       for m in (1, 2, 4))
        ratio = c8["k31"] / c8["marlin"]
        if ratio <= 0.90 and small_ok and saving_round >= 150 and gate_passed:
            verdict = "GO"
        why.append(f"M8 k31/marlin={ratio:.3f} saving_per_round={saving_round:.0f}us small_M_ok={small_ok}")
    else:
        why.append("marlin baseline missing")
    # A cap also enables intervening M values, so only a contiguous measured prefix is safe.
    thresholds, passing = {}, {}
    for backend in ("b12x", "flashinfer_cutlass", "marlin"):
        passing[backend] = [m for m in sorted(args.bench_ms)
                            if all((mode, m) in table and backend in table[mode, m] and "k31" in table[mode, m] and
                                   table[mode, m]["k31"] < table[mode, m][backend]
                                   for mode in modes)]
        thresholds[backend] = next(m for m in range(1, args.max_m + 2) if m not in passing[backend]) - 1
    print(f"K31 THRESHOLD FI_K31_MAX_M vs b12x={thresholds['b12x']} vs flashinfer_cutlass="
          f"{thresholds['flashinfer_cutlass']} vs marlin={thresholds['marlin']} "
          f"(contiguous measured wins from M=1 in all route modes {modes}; "
          f"requested Ms: {sorted(args.bench_ms)})",
          flush=True)
    print(f"K31 PASSING_SHAPES vs b12x={passing['b12x']} vs flashinfer_cutlass={passing['flashinfer_cutlass']}",
          flush=True)
    print(f"K31 GATE {verdict} {' '.join(why)} (GO needs: full correctness gate passed, k31 <= 0.90x Marlin at "
          f"M=8 correlated, no slower than Marlin at M=1,2,4, and >= 150 us saved per 40-layer verify round)",
          flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"rows": rows, "verdict": verdict, "thresholds": thresholds,
                                                   "passing_shapes": passing, "gate_passed": gate_passed}, indent=1))
    return verdict


# ------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--model-dir", type=Path, help="local NVFP4 checkpoint snapshot (config + tensors)")
    parser.add_argument("--synthetic", action="store_true", help="synthetic NVFP4 experts instead of checkpoint")
    parser.add_argument("--kernel-only", action="store_true",
                        help="skip the vLLM checks even with --model-dir (prints K31 KERNEL GATE PASS, never GO)")
    parser.add_argument("--require-backends", nargs="*", default=list(BACKENDS),
                        help="vLLM baselines that must build for the gate to pass")
    parser.add_argument("--max-m", type=int, default=64,
                        help="largest M the GPU gate covers (8..64); higher NT variants may spill")
    parser.add_argument("--layers-gpu", type=int, nargs="+", default=[0, 20, 39])
    parser.add_argument("--bench-layers", type=int, default=12, help="distinct layers in the cold-weight graph")
    parser.add_argument("--bench-ms", type=int, nargs="+", help="defaults to the standard sweep up to --max-m")
    parser.add_argument("--routes-jsonl", type=Path, action="append", default=[],
                        help="run31 route trace replayed by --bench (repeat for separate trace modes)")
    parser.add_argument("--cubin", type=Path, default=REVIEW / "runs" / CUBIN)
    parser.add_argument("--out-json", type=Path, default=REVIEW / "runs/k31_bench.json")
    args = parser.parse_args()
    gpu = args.gpu or args.bench
    if args.cpu or args.compose or not gpu:
        sys.path.insert(0, str(REVIEW))
        from test_reference import composition_test, cpu_test

        if args.cpu or not (args.compose or gpu):
            cpu_test()
        if args.compose:
            composition_test()
    if not gpu:
        return 0
    if args.model_dir is None and not args.synthetic:
        parser.error("GPU modes need --model-dir, or --synthetic for kernel-only checks")
    if not 8 <= args.max_m <= 64:
        parser.error("--max-m must be in 8..64 (the sparse and integration gates require M=8)")
    if args.bench_ms is None:
        args.bench_ms = [m for m in BENCH_MS if m <= args.max_m]
    elif any(m < 1 or m > args.max_m for m in args.bench_ms):
        parser.error("--bench-ms must be in 1..--max-m")
    else:
        args.bench_ms = sorted(set(args.bench_ms))
    if args.model_dir is None:
        print("K31 note: no --model-dir: kernel-only run (no vLLM baselines, no patched apply, no GO)", flush=True)
    failed, gate_passed = False, False
    bench_verdict = None
    try:
        source = ROOT / "engine/kernels/fi_moe_k31.cu"
        if not source.is_file():
            source = HERE / source.name
        cubin = compile_cubin(source, args.cubin, max_m=args.max_m)
        meta = json.loads(args.cubin.with_suffix(".json").read_text())
        ptxas = args.cubin.with_suffix(".ptxas.log").read_text()
        regs = re.findall(r"Compiling entry function '(\w+)'.*?Used (\d+) registers", ptxas, re.S)
        print(f"K31 BUILD PASS {cubin} sha256={meta['sha256'][:16]} registers={dict(regs)} spill-free NT="
              f"{meta['usable_nts']} (required up to M={args.max_m})", flush=True)
        import torch

        with patch.dict(os.environ, {"FI_K31": "0"}):
            torch.cuda.init()
            module = load_cubin(cubin, torch.cuda.current_device())
            if args.model_dir is not None and (args.bench or not args.kernel_only):
                init_vllm()
            if args.gpu:
                try:
                    integrated = correctness(module, args, meta["sha256"])
                except Exception:
                    traceback.print_exc()
                    print("K31 GATE FAIL", flush=True)
                    failed = True
                else:
                    if integrated:
                        gate_passed = True
                        print("K31 GATE PASS", flush=True)
                    else:
                        print("K31 KERNEL GATE PASS (kernel-only or synthetic weights: not a deployment gate)",
                              flush=True)
            if args.bench:
                if failed:
                    print("K31 BENCH SKIPPED: the correctness gate failed", flush=True)
                else:
                    try:
                        bench_verdict = benchmark(module, args, gate_passed)
                    except Exception:
                        traceback.print_exc()
                        print("K31 BENCH FAIL", flush=True)
                        failed = True
            if gate_passed and (not args.bench or bench_verdict == "GO"):
                install_cubin_for_server(cubin, meta["sha256"])
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"K31 error: {exc}", file=sys.stderr, flush=True)
        print("K31 GATE FAIL" if args.gpu else "K31 BENCH FAIL", flush=True)
        return 1
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
