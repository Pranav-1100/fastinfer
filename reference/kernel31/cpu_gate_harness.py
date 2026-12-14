"""Drive vm/test_k31.py's GPU correctness gates on the host, against an ABI-level emulation of the K31 kernels.

Why: the gates themselves are code. Before they cost GPU time, this checks that (a) they pass a correct
kernel and (b) they reject plausible kernel bugs (k31 round 2). The emulator receives exactly the launch
arguments K31Experts passes to cuLaunchKernel (raw pointers, M, ldx/ldy, topk, E, flags), reads and writes
host memory through those pointers, and reproduces the kernel's numerics (kernel-path dequant, FP32
epilogues, bf16 h, FP32 partials, ordered slot sums, list capacity 8 * NT, int64 range check, U == 0).

Needs torch (CPU build) and numpy. Uses 16 synthetic experts at the real H = 2048, I = 512.
binding_checks() also drives fi_k31's vLLM binding (before_build / prepare / apply) on duck-typed layers.
Not covered here: CUDA graphs (replay_gate), real vLLM baselines and patched apply, ptxas, the real MMA.

Run: python3 reference/kernel31/cpu_gate_harness.py
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
import hashlib
import os
from pathlib import Path
import sys
import types

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "engine/kernels"), str(ROOT / "vm")]
import reference as R  # noqa: E402

H, I = R.H, R.I
N_EXPERTS = 16
BUGS = (None, "nibble_swap", "ignore_ldx", "drop_tail_column", "stale_overflow", "int64_wrap", "skip_tw",
        "ignore_up_first")


def _view(ptr, ctype, count):
    return np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(ctype)), shape=(count,))


class EmulatedModule:
    """Stands in for fi_k31.DriverModule: launch() emulates fi_k31_gate_up_nt* / fi_k31_down_nt*."""

    def __init__(self, bug=None):
        self.bug = bug
        self.cache = {}
        self.sha256 = "emulated"
        self.path = "<emulated>"

    # --- helpers -------------------------------------------------------------------------------
    def _ids(self, ptr, a_total, flags):
        if flags & 1:
            raw = _view(ptr, ct.c_int64, a_total).astype(np.int64)
            if self.bug == "int64_wrap":
                return raw.astype(np.int32).astype(np.int64)        # narrowing without the range check
            return np.where((raw >= 0) & (raw < 512), raw, -1)
        return _view(ptr, ct.c_int32, a_total).astype(np.int64)

    def _weights(self, wptr, sptr, e, rows, k, swizzled):
        nbytes, sbytes = rows * k // 2, rows * k // 16
        packed = _view(wptr + e * nbytes, ct.c_uint8, nbytes).reshape(1, rows, k // 2).copy()
        scales = _view(sptr + e * sbytes, ct.c_uint8, sbytes).copy()
        key = (hashlib.blake2b(packed.tobytes() + scales.tobytes(), digest_size=16).digest(), swizzled, self.bug)
        if key not in self.cache:
            if self.bug == "nibble_swap":
                packed = ((packed & 0xF) << 4 | (packed >> 4)).astype(np.uint8)
            self.cache[key] = R.kernel_weights(packed, scales, swizzled)[0].astype(np.float64)
        return self.cache[key]

    @staticmethod
    def _routes(ids, n_experts):
        experts = sorted({int(e) for e in ids if 0 <= e < n_experts})
        return experts, {e: [a for a, x in enumerate(ids) if x == e] for e in experts}

    def _bf16_rows(self, ptr, m, ld, cols):
        flat = _view(ptr, ct.c_uint16, (m - 1) * ld + cols)
        rows = np.stack([flat[r * ld:r * ld + cols] for r in range(m)]) if m else np.zeros((0, cols), np.uint16)
        return R.bf16_to_f64(rows)

    # --- launch ----------------------------------------------------------------------------------
    def launch(self, name, grid, block, stream, args):
        v = [a.value for a in args]
        nt = int(name.rsplit("nt", 1)[1])
        cap = 8 * nt
        if self.bug == "drop_tail_column" and nt > 1:
            cap -= 1                                                  # last column of the last tile lost
        if name.startswith("fi_k31_gate_up"):
            self._gate_up(*v, cap=cap)
        else:
            self._down(*v, cap=cap)

    def _gate_up(self, w13, s13, gs13, x, ids_p, hbuf, m, ldx, topk, n_experts, flags, *, cap):
        a_total = m * topk
        ids = self._ids(ids_p, a_total, flags)
        experts, lists = self._routes(ids, n_experts)
        gs = _view(gs13, ct.c_float, n_experts)
        if self.bug == "ignore_ldx":
            ldx = H
        xs_all = self._bf16_rows(x, m, ldx, H)
        h = _view(hbuf, ct.c_uint16, a_total * I)
        up_first = bool(flags & 2) and self.bug != "ignore_up_first"
        f32 = np.float32
        for e in experts:
            assigns = lists[e][:cap]
            w = self._weights(w13, s13, e, 2 * I, H, bool(flags & 4))
            g_rows, u_rows = (w[I:], w[:I]) if up_first else (w[:I], w[I:])
            xs = xs_all[[a // topk for a in assigns]]
            gsc = f32(gs[e]) * f32(256.0)
            gate = (g_rows @ xs.T).astype(f32) * gsc
            up = (u_rows @ xs.T).astype(f32) * gsc
            with np.errstate(over="ignore"):
                hv = (gate / (f32(1.0) + np.exp(-gate)) * up).astype(f32)
            bits = R.f32_to_bf16_bits(hv.T)
            for row, a in enumerate(assigns):
                h[a * I:(a + 1) * I] = bits[row]

    def _down(self, w2, s2, gs2, hbuf, ids_p, tw_p, part_p, counters, y_p, m, ldy, topk, n_experts, flags, *,
              cap):
        a_total = m * topk
        ids = self._ids(ids_p, a_total, flags)
        experts, lists = self._routes(ids, n_experts)
        gs = _view(gs2, ct.c_float, n_experts)
        if flags & 8:
            tw = R.bf16_to_f64(_view(tw_p, ct.c_uint16, a_total)).astype(np.float32)
        else:
            tw = _view(tw_p, ct.c_float, a_total).astype(np.float32)
        if self.bug == "skip_tw":
            tw = np.ones_like(tw)
        h = _view(hbuf, ct.c_uint16, a_total * I)
        part = _view(part_p, ct.c_float, a_total * H)
        y = _view(y_p, ct.c_uint16, (m - 1) * ldy + H)
        f32 = np.float32
        if not experts:
            for t in range(m):
                y[t * ldy:t * ldy + H] = 0
            return
        for e in experts:
            assigns = lists[e][:cap]
            w = self._weights(w2, s2, e, H, I, bool(flags & 4))
            hs = np.stack([R.bf16_to_f64(h[a * I:(a + 1) * I]) for a in assigns])
            acc = (w @ hs.T).astype(f32)                                # [H, cnt]
            gsc = f32(gs[e]) * f32(256.0)
            for col, a in enumerate(assigns):
                part[a * H:(a + 1) * H] = acc[:, col] * (tw[a] * gsc)
            if self.bug != "stale_overflow":
                for a in lists[e][cap:]:
                    part[a * H:(a + 1) * H] = 0.0
        for t in range(m):
            s = np.zeros(H, dtype=f32)
            for k in range(topk):
                a = t * topk + k
                if 0 <= ids[a] < n_experts:
                    s = (s + part[a * H:(a + 1) * H]).astype(f32)
            y[t * ldy:t * ldy + H] = R.f32_to_bf16_bits(s)
        _view(counters, ct.c_uint32, H // 64)[:] = 0


@contextmanager
def host_fakes():
    """Point the harness at the host: DEV=cpu, 16 experts, no CUDA streams, no CUDA-only tensor check,
    and an emulated cubin for the vLLM binding. Everything is restored on exit (a --cpu --gpu run shares
    this process with the real GPU gates)."""
    import torch
    import test_k31 as T
    import fi_k31 as fi

    saved = (T.DEV, T.E, T.MS, fi.K31Experts.REQUIRE_CUDA, torch.cuda.current_stream, fi.load_cubin)
    stream = types.SimpleNamespace(cuda_stream=0, synchronize=lambda: None)
    T.DEV, T.E = "cpu", N_EXPERTS
    fi.K31Experts.REQUIRE_CUDA = False
    torch.cuda.current_stream = lambda device=None: stream
    try:
        yield T, fi
    finally:
        T.DEV, T.E, T.MS, fi.K31Experts.REQUIRE_CUDA, torch.cuda.current_stream, fi.load_cubin = saved


def run(bug=None, quick=False):
    """Run kernel_gate, sparse_gate and mutation_gate on the emulator. Returns None or the failure."""
    with host_fakes() as (T, _):
        module = EmulatedModule(bug)
        raws = [T.synthetic_layer(1000 + layer, "cpu") for layer in ((0,) if quick else (0, 1))]
        if quick:
            T.MS = (1, 8, 9, 16, 17, 33, 64)
        try:
            T.kernel_gate(module, raws, 64)
            T.sparse_gate(module, raws[0])
            T.mutation_gate(module, raws[0])
        except AssertionError as exc:
            return str(exc).splitlines()[0][:200]
    return None


def binding_checks():
    """fi_k31 vLLM binding lifecycle on CPU tensors with duck-typed vLLM objects and the emulated cubin."""
    import torch
    from types import SimpleNamespace as NS

    with host_fakes() as (T, fi):
        near = torch.tensor([0.99609375, 0.9921875, -0.99609375, -0.9921875], dtype=torch.bfloat16)
        ref_steps = torch.tensor([1, 1, -1, -1], dtype=torch.bfloat16)
        assert T.within_one_bf16_step(near, ref_steps).tolist() == [True, False, True, False]
        module = EmulatedModule()
        fi.load_cubin = lambda path, device: module
        raw = T.synthetic_layer(77, "cpu")
        finalize = type("MoEPrepareAndFinalizeNoDPEPModular", (), {})()
        par = NS(tp_size=1, dp_size=1, ep_size=1, pcp_size=1, sp_size=1, use_ep=False, enable_eplb=False)

        def fresh(backend="FLASHINFER_CUTLASS"):
            """A converted layer as convert_to_nvfp4_moe_kernel_format leaves it for an in-place backend."""
            w13 = torch.cat([raw.w13[:, I:], raw.w13[:, :I]], 1).contiguous()       # [w3; w1]
            s13 = T.swizzle(torch.cat([raw.s13.view(torch.uint8)[:, I:], raw.s13.view(torch.uint8)[:, :I]], 1))
            layer = NS(w13_weight=w13, w13_weight_scale=s13.view(torch.float8_e4m3fn),
                       w13_weight_scale_2=raw.g13[:, 0].clone(), w2_weight=raw.w2.clone(),
                       w2_weight_scale=T.swizzle(raw.s2.view(torch.uint8)).view(torch.float8_e4m3fn),
                       w2_weight_scale_2=raw.g2.clone(), w13_input_scale=raw.a13[:, 0].clone(),
                       w2_input_scale=raw.a2.clone(), top_k=T.TOPK, activation="silu")
            method = NS(nvfp4_backend=NS(value=backend), use_a16=False, csf_scales=False,
                        moe=NS(is_act_and_mul=True, moe_parallel_config=par, has_bias=False, experts_per_token=8),
                        moe_kernel=NS(prepare_finalize=finalize, is_monolithic=False,
                                      fused_experts=NS(_lora_context=None)))
            return method, layer

        def stock_cutlass(layer):   # FlashInferExperts.process_weights_after_loading
            layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)
            layer.w2_weight_scale_2.data.mul_(layer.w2_input_scale)

        def build(method, layer, stock):
            snapshot = fi.before_build(method, layer)
            stock(layer)
            fi.prepare(method, layer, snapshot)
            return layer._fi_k31

        gen = torch.Generator().manual_seed(3)
        ids, tw = T.make_routes(4, "correlated", gen, "cpu")
        x = torch.randn((4, H), generator=gen).bfloat16()
        ref = T.fp64_moe(raw, x, ids, tw)

        # 1. Fresh FlashInfer CUTLASS build: weight-only scales bound although the experts folded them.
        method, layer = fresh()
        binding = build(method, layer, stock_cutlass)
        assert binding is not None and binding[0].w13.data_ptr() == layer.w13_weight.data_ptr()
        assert torch.equal(binding[0].gs13, raw.g13[:, 0]) and torch.equal(binding[0].gs2, raw.g2)
        T.check_close("binding fresh", fi.apply(method, layer, binding, x, tw, ids, None), *ref)
        experts = binding[0]
        # 2. Re-entry without a reload: the layer holds the folded values; K31 must keep weight-only ones
        #    and keep the graph-visible object.
        binding2 = build(method, layer, stock_cutlass)
        assert binding2[0] is experts and torch.equal(experts.gs13, raw.g13[:, 0]), "re-entry rebound folded scales"
        T.check_close("binding re-entry", fi.apply(method, layer, binding2, x, tw, ids, None), *ref)
        # 3. Output aliasing: an out view into the workspace or the weights is refused.
        for name, alias in (("h", experts.h.view(-1)[:4 * H].view(4, H)),
                            ("w13", experts.w13.view(-1)[:8 * 2 * H].view(torch.bfloat16).view(4, -1)[:, :H])):
            try:
                experts(x, ids, tw, alias)
                raise AssertionError(f"out aliasing {name} accepted")
            except ValueError:
                pass
        # 4. b12x-style rebind of a block-scale param: released -> fallback unless KEEP_SOURCE, which retains.
        def b12x_release(layer):
            layer.w13_weight_scale_2.data.fill_(1.0)
            layer.w13_weight_scale = layer.w13_weight_scale.clone()
        for keep, expect in (("0", None), ("1", "retained")):
            method, layer = fresh("FLASHINFER_B12X")
            os.environ["FI_K31_KEEP_SOURCE"] = keep
            try:
                binding = build(method, layer, b12x_release)
            finally:
                os.environ.pop("FI_K31_KEEP_SOURCE", None)
            if expect is None:
                assert binding is None, "released sources bound without KEEP_SOURCE"
            else:
                assert binding is not None and torch.equal(binding[0].gs13, raw.g13[:, 0])
                T.check_close("binding b12x retained", fi.apply(method, layer, binding, x, tw, ids, None), *ref)
        # 5. In-place rewrite of the codes -> fallback; NaN block scales -> fallback; pre-processed -> fallback,
        #    and a fallback after a binding retires (keeps alive) the old one.
        method, layer = fresh()
        build(method, layer, stock_cutlass)
        retired = len(fi._RETIRED)
        assert build(method, layer, lambda lyr: lyr.w2_weight.view(-1)[:16].fill_(0x77)) is None
        assert len(fi._RETIRED) == retired + 1
        method, layer = fresh()
        layer.w2_weight_scale.view(torch.uint8).view(-1)[5] = 0x7F
        assert build(method, layer, stock_cutlass) is None
        method, layer = fresh()
        saved_pp = fi._pre_processed
        fi._pre_processed = lambda: True
        try:
            assert build(method, layer, lambda lyr: None) is None
        finally:
            fi._pre_processed = saved_pp
        # 6. Routing tensors aliasing the workspace fall back; a partial global-scale reload, a spilled
        #    NT for FI_K31_MAX_M and a re-entry onto new storage fall back with a recorded reason.
        method, layer = fresh()
        binding = build(method, layer, stock_cutlass)
        alias_ids = binding[0].h.view(-1)[:4 * 8 * 2].view(torch.int32)[:32].view(4, 8)
        assert fi.apply(method, layer, binding, x, tw, alias_ids, None) is None
        alias_weights = binding[0].part.view(-1)[:32].view(4, 8)
        assert fi.apply(method, layer, binding, x, alias_weights, ids, None) is None
        layer.w2_weight_scale_2 = raw.g2.clone()          # only w2's globals reloaded
        assert build(method, layer, stock_cutlass) is None and "some global scales" in layer._fi_k31_reason
        method, layer = fresh()
        module.usable_nts = (1,)
        os.environ["FI_K31_MAX_M"] = "16"
        try:
            assert build(method, layer, stock_cutlass) is None and "spilled" in layer._fi_k31_reason
        finally:
            os.environ.pop("FI_K31_MAX_M", None)
            del module.usable_nts
        method, layer = fresh()
        build(method, layer, stock_cutlass)
        layer.w13_weight = layer.w13_weight.clone()       # same values, new storage, no fresh load
        assert build(method, layer, stock_cutlass) is None and "new storage" in layer._fi_k31_reason
        method, layer = fresh("MARLIN")
        layer.w13_weight, layer.w13_weight_scale = raw.w13, raw.s13
        layer.w2_weight, layer.w2_weight_scale = raw.w2, raw.s2
        layer.w13_weight_scale_2 = raw.g13
        with T.patch.dict(os.environ, {"FI_K31_KEEP_SOURCE": "1"}):
            fi.capture_source(method, layer)
            retained = build(method, layer, lambda lyr: None)
            assert retained[0].flags == 0 and retained[0].w13.data_ptr() != raw.w13.data_ptr()
            T.check_close("binding Marlin retained", fi.apply(method, layer, retained, x, tw, ids, None), *ref)
            layer.w13_weight_scale_2 = raw.g13[:, :1]
            fi.capture_source(method, layer)
            assert layer._fi_k31_source is None
        del fi._RETIRED[retired:]
    print("K31 CPU PASS binding lifecycle: weight-only scales survive the experts' mul_ and a re-entry, "
          "zero-copy bind, out aliasing refused, b12x release falls back / KEEP_SOURCE retains, in-place "
          "rewrite, NaN scales, pre-processed weights, partial reloads, spilled NTs, re-entry onto new storage and "
          "workspace-aliasing routing tensors fall back, retired bindings kept alive", flush=True)


def main():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("K31 CPU SKIP gate harness (torch unavailable)")
        return 0
    binding_checks()
    failure = run(None)
    if failure is not None:
        raise SystemExit(f"K31 CPU FAIL gate harness: the gates reject the correct emulated kernel: {failure}")
    print("K31 CPU PASS gate harness: kernel/sparse/mutation gates pass the emulated kernel", flush=True)
    missed = []
    for bug in BUGS[1:]:
        failure = run(bug, quick=True)
        print(f"K31 CPU gate harness: emulated bug {bug!r} -> {'caught: ' + failure if failure else 'MISSED'}",
              flush=True)
        if failure is None:
            missed.append(bug)
    if missed:
        raise SystemExit(f"K31 CPU FAIL gate harness: gates missed emulated kernel bugs {missed}")
    print(f"K31 CPU PASS gate harness: all {len(BUGS) - 1} emulated kernel bugs rejected", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
