"""K31: SM120 fused NVFP4 routed-MoE decode (W4A16) loader, launcher and vLLM binding.

Imported three ways: by the CPU tests (no torch needed for the pure helpers), by vm/test_k31.py on the
GPU, and as vllm/model_executor/layers/quantization/fi_k31.py after vm/patch_vllm_k31.py installs it.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

LOG = logging.getLogger(__name__)

H, I = 2048, 512                 # Qwen4-35B-A3B hidden size and per-expert intermediate size
TILE_J, TILE_N = 8, 64           # gate_up CTA: 8 intermediate columns; down CTA: 64 output rows
NTS = (1, 2, 4, 8)               # token tiles of 8 per expert -> M <= 8, 16, 32, 64
MAX_TOPK, MAX_E = 16, 512
FLAG_IDS64, FLAG_UP_FIRST, FLAG_SWIZZLED, FLAG_TW_BF16 = 1, 2, 4, 8
SYMBOLS = {("gate_up", nt): f"fi_k31_gate_up_nt{nt}" for nt in NTS}
SYMBOLS.update({("down", nt): f"fi_k31_down_nt{nt}" for nt in NTS})
PROBE = "fi_k31_probe"
CUBIN = "fi_moe_k31_sm120a.cubin"
SOURCE = "fi_moe_k31.cu"
# __launch_bounds__(128, MINB) per token-tile variant (macros K31_MINB_NT*). Round 2: NT=2 uses 3 (168
# registers) instead of 4 (128); the CTA count, not occupancy, bounds these bandwidth kernels.
MINB = {1: 4, 2: 3, 4: 2, 8: 2}


def reg_cap(minb, threads=128):
    """Register cap ptxas applies for __launch_bounds__(threads, minb) on a 64K-register SM."""
    return min(255, (65536 // (threads * minb)) // 8 * 8)


REG_CAP = {nt: reg_cap(b) for nt, b in MINB.items()}   # {1: 128, 2: 168, 4: 255, 8: 255}

# Backends whose post-load tensors are still the checkpoint bytes (packed e2m1 [E, rows, K/2]) with
# swizzle_blockscale scales. Value: w13 half order after convert_to_nvfp4_moe_kernel_format.
IN_PLACE = {
    "FLASHINFER_CUTLASS": "up_first",     # reorder_w1w3_to_w3w1
    "FLASHINFER_B12X": "up_first",        # reorder_w1w3_to_w3w1 (experts may still release sources)
    "VLLM_CUTLASS": "gate_first",
    "B12X": "b12x",                       # [w3; w1] only when use_a16 or csf (swap_w13_to_w31)
}


# Pinned vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py: the only prepare/finalize
# whose work (none beyond the top-k sum) K31 fully replaces.
LOCAL_FINALIZE = frozenset({"MoEPrepareAndFinalizeNoDPEPModular"})


def nt_for(m):
    """Token tile count of 8 per expert for a step of m tokens (tokens per expert <= m)."""
    for nt in NTS:
        if m <= 8 * nt:
            return nt
    raise ValueError(f"K31 supports at most {8 * NTS[-1]} tokens per step, got {m}")


def grids(m, topk, e):
    """CUDA grids of the two launches: (gate_up, down). Rows = rank upper bound min(M*topk, E)."""
    ranks = min(m * topk, e)
    return (I // TILE_J, ranks, 1), (H // TILE_N, ranks, 1)


def workspace_shapes(max_m, topk):
    """h [A, I] bf16, part [A, H] fp32, counters [H/64] u32 for A = max_m * topk assignments."""
    a = max_m * topk
    return (a, I), (a, H), (H // TILE_N,)


def layout_for(backend, use_a16=False, csf=False):
    """(in_place, up_first, reason). in_place False means K31 needs FI_K31_KEEP_SOURCE=1."""
    kind = IN_PLACE.get(backend)
    if kind is None:
        return False, False, f"backend {backend} repacks or shuffles the NVFP4 weights"
    if backend == "B12X" and csf:
        return False, False, "b12x keeps CSF-compressed scales"
    if kind == "b12x":
        return True, bool(use_a16 or csf), None
    return True, kind == "up_first", None


def required_nts(max_m):
    """Token-tile variants a deployment with FI_K31_MAX_M = max_m can launch."""
    return tuple(nt for nt in NTS if nt <= nt_for(max_m))


class PtxasGateError(RuntimeError):
    def __init__(self, message, nts):
        super().__init__(message)
        self.nts = nts


def check_ptxas(log, required=NTS, caps=None):
    """ptxas resource gate. Every kernel of a `required` NT must stay within its register cap with no
    stack frame and no spills (raises PtxasGateError naming the failing NTs). Returns the sorted NTs whose
    two kernels pass; a variant above the deployment's FI_K31_MAX_M may spill without failing the build."""
    caps = caps or REG_CAP
    usable, failed = [], {}
    for nt in NTS:
        nt_ok = True
        for kind in ("gate_up", "down"):
            symbol = SYMBOLS[kind, nt]
            match = re.search(
                rf"Compiling entry function '{symbol}'[^\n]*\n(.*?)(?=\nptxas info\s*: Compiling entry|\Z)", log, re.S)
            block = match[1] if match else ""
            registers = re.search(r"Used (\d+) registers", block)
            scratch = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
            if (not registers or int(registers[1]) > caps[nt] or not scratch or
                    scratch.groups() != ("0", "0", "0")):
                failed[symbol] = block
                nt_ok = False
        if nt_ok:
            usable.append(nt)
    bad_nts = [nt for nt in required if nt not in usable]
    if bad_nts:
        bad = {symbol: block for symbol, block in failed.items()
               if any(symbol == SYMBOLS[kind, nt] for kind in ("gate_up", "down") for nt in bad_nts)}
        raise PtxasGateError("ptxas resource gate failed for " +
                             "\n".join(f"{symbol}\n{block}" for symbol, block in bad.items()), bad_nts)
    return usable


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validated_nts(path, sha256):
    meta = Path(path).with_suffix(".json")
    info = json.loads(meta.read_text())
    nts = info.get("usable_nts")
    if (info.get("sha256") != sha256 or not isinstance(nts, list) or not nts
            or any(type(nt) is not int or nt not in NTS for nt in nts)):
        raise ValueError(f"FI_K31 invalid resource gate metadata in {meta}")
    return tuple(nts)


def compile_cubin(source, output, max_m=8 * NTS[-1], *, nvcc=None, run=subprocess.run):
    """nvcc -> cubin with the ptxas resource gate for the NTs max_m needs. If a required variant spills,
    rebuild once or twice with a lower min-blocks for that variant (4 -> 3 -> 2, cap 128 -> 168 -> 255)
    instead of failing the GPU session at its first step. Writes <cubin>.json with sha256 and the MINB used."""
    nvcc = nvcc or shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc unavailable; CUDA 12.9 or newer is required for sm_120a")
    source, output = Path(source), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    minb, logs = dict(MINB), []
    with tempfile.TemporaryDirectory(prefix="k31-build-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        for attempt in range(3):
            build = run(
                [nvcc, "-O3", "-std=c++17", "-cubin", "-gencode", "arch=compute_120a,code=sm_120a",
                 *(f"-DK31_MINB_NT{nt}={b}" for nt, b in sorted(minb.items())),
                 "-Xptxas", "-v", str(source), "-o", str(staged)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
            )
            log = build.stdout + build.stderr
            logs.append(f"# attempt {attempt} MINB={minb}\n{log}")
            output.with_suffix(".ptxas.log").write_text("\n".join(logs))
            if build.returncode:
                raise RuntimeError(f"nvcc exited {build.returncode}\n{log}")
            try:
                usable = check_ptxas(log, required_nts(max_m), {nt: reg_cap(b) for nt, b in minb.items()})
                break
            except PtxasGateError as exc:
                relax = [nt for nt in exc.nts if minb[nt] > 2]
                if not relax or attempt == 2:
                    raise
                for nt in relax:
                    minb[nt] -= 1
                LOG.warning("FI_K31 ptxas: NT %s spilled; rebuilding with MINB=%s", relax, minb)
        staged.replace(output)
    output.with_suffix(".json").write_text(json.dumps(
        {"cubin": str(output), "sha256": file_sha256(output), "usable_nts": usable, "minb": minb,
         "spill_free_max_m": 8 * max(usable) if usable else 0}, indent=1))
    return output


def _check(result, operation):
    if result:
        raise RuntimeError(f"FI_K31 {operation} failed with CUDA driver status {result}")


class DriverModule:
    """Owns the cubin module for the lifetime of every CUDA graph that launches it."""

    def __init__(self, path):
        self.driver = lib = ct.CDLL("libcuda.so.1")
        ptr, uint = ct.c_void_p, ct.c_uint
        for name, args in {
            "cuInit": [uint],
            "cuModuleLoad": [ct.POINTER(ptr), ct.c_char_p],
            "cuModuleGetFunction": [ct.POINTER(ptr), ptr, ct.c_char_p],
            "cuModuleUnload": [ptr],
            "cuLaunchKernel": [ptr, *([uint] * 7), ptr, ct.POINTER(ptr), ptr],
        }.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, ct.c_int
        eager = getattr(lib, "cuFuncLoad", None)
        if eager is not None:
            eager.argtypes, eager.restype = [ptr], ct.c_int
        _check(lib.cuInit(0), "cuInit")
        self.module = ptr()
        _check(lib.cuModuleLoad(ct.byref(self.module), os.fsencode(path)), f"cuModuleLoad({path})")
        self.functions = {}
        try:
            for name in (*SYMBOLS.values(), PROBE):
                fn = ptr()
                _check(lib.cuModuleGetFunction(ct.byref(fn), self.module, name.encode()), name)
                if eager is not None:
                    _check(eager(fn), f"cuFuncLoad({name})")
                self.functions[name] = fn
        except BaseException:
            lib.cuModuleUnload(self.module)
            raise

    def launch(self, name, grid, block, stream, args):
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        _check(self.driver.cuLaunchKernel(self.functions[name], *grid, block, 1, 1, 0, stream, params, None), name)


@lru_cache(maxsize=None)
def _load_cached(path, device):
    import torch

    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise RuntimeError("FI_K31 requires an SM 12.0 device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FI_K31 cubin must be loaded before CUDA graph capture")
        sha256 = file_sha256(path)
        usable_nts = validated_nts(path, sha256)
        # The driver API needs a current context; torch creates its primary context lazily (run33 got status 201).
        torch.zeros(1, device=f"cuda:{device}")
        torch.cuda.synchronize(device)
        module = DriverModule(path)
        module.path, module.sha256, module.usable_nts = path, sha256, usable_nts
        return module


def load_cubin(path, device):
    import torch

    if not Path(path).is_file():
        raise FileNotFoundError(
            f"FI_K31 cubin {path} not found: build it with `vm/test_k31.py --gpu` (which also installs it beside "
            f"the vLLM fi_k31.py), run `vm/patch_vllm_k31.py --cubin <cubin>`, or set FI_K31_CUBIN=<absolute path>")
    if not isinstance(device, int):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"FI_K31 requires a CUDA device, got {device}")
        device = device.index if device.index is not None else torch.cuda.current_device()
    return _load_cached(str(Path(path).resolve(strict=True)), device)


def probe(module, device=None):
    """bf16 bits [256, 16] of the kernel's dequantized code * e4m3(s) * 2^-8."""
    import torch

    out = torch.zeros(256 * 16, dtype=torch.int16, device=device or "cuda")
    module.launch(PROBE, (1, 1, 1), 256, torch.cuda.current_stream(out.device).cuda_stream,
                  [ct.c_void_p(out.data_ptr())])
    torch.cuda.current_stream(out.device).synchronize()
    return out.view(256, 16)


def extent(t):
    """[start, end) device byte range a strided tensor can touch (duck-typed: data_ptr/shape/stride)."""
    start = t.data_ptr()
    if t.numel() == 0:
        return start, start
    span = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return start, start + span * t.element_size()


def overlaps(a, b):
    (a0, a1), (b0, b1) = extent(a), extent(b)
    return a0 < b1 and b0 < a1


class K31Experts:
    """Binds one MoE layer's NVFP4 tensors (zero copy) plus a private workspace.

    Workspace contract (k31 round 2): one binding owns one workspace (h, FP32 partials, tile tickets), so
    its launches must be serialized: one stream at a time, and at most one in-flight CUDA graph replay
    that contains this layer. vLLM's runner satisfies this (routed experts run on the main stream; graphs
    replay one at a time). Concurrent graphs or eager calls on two streams would race on the workspace.
    """

    REQUIRE_CUDA = True   # host-side emulation harnesses (reference/kernel31/cpu_gate_harness.py) clear it

    @classmethod
    def incompatible(cls, w13, s13, gs13, w2, s2, gs2, max_m, topk):
        """None when the tensors match the compiled H=2048 / I=512 kernel, else the reason."""
        import torch

        if any(getattr(t, "ndim", 0) == 0 for t in (w13, s13, w2, s2)):
            return "missing expert tensors"
        e = w13.shape[0]
        dev = w13.device
        u8, f8 = torch.uint8, torch.float8_e4m3fn
        if not (w13.dtype == u8 and w2.dtype == u8 and tuple(w13.shape) == (e, 2 * I, H // 2) and
                tuple(w2.shape) == (e, H, I // 2) and s13.dtype in (u8, f8) and s2.dtype in (u8, f8) and
                tuple(s13.shape) == (e, 2 * I, H // 16) and tuple(s2.shape) == (e, H, I // 16)):
            return f"expert shapes/dtypes {tuple(w13.shape)} {tuple(w2.shape)} differ from H=2048, I=512 NVFP4"
        if not all((t.is_cuda or not cls.REQUIRE_CUDA) and t.device == dev and t.is_contiguous() and
                   t.data_ptr() % 16 == 0 for t in (w13, w2, s13, s2)):
            return "expert tensors not contiguous, 16 B aligned CUDA tensors on one device"
        if gs13.numel() != e or gs2.numel() != e or gs13.device != dev or gs2.device != dev:
            return "global scales shape or device"
        if not (1 <= e <= MAX_E and 1 <= topk <= MAX_TOPK and 1 <= max_m <= 8 * NTS[-1]):
            return f"limits E={e} topk={topk} max_m={max_m}"
        return None

    def pointers(self):
        return tuple(t.data_ptr() for t in (self.w13, self.s13, self.w2, self.s2))

    def __init__(self, module, w13, s13, gs13, w2, s2, gs2, *, up_first, swizzled, max_m, topk):
        import torch

        reason = self.incompatible(w13, s13, gs13, w2, s2, gs2, max_m, topk)
        if reason is not None:
            raise ValueError(f"incompatible FI_K31 NVFP4 expert tensors or limits: {reason}")
        e = w13.shape[0]
        dev = w13.device
        self.module, self.e, self.topk, self.max_m = module, e, topk, max_m
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2
        # Per-expert FP32 global scales; a private copy only if the bound tensor is not already one.
        self.gs13 = gs13.detach().reshape(e).to(torch.float32).clone()   # private: immune to in-place edits
        self.gs2 = gs2.detach().reshape(e).to(torch.float32).clone()
        self.flags = (FLAG_UP_FIRST if up_first else 0) | (FLAG_SWIZZLED if swizzled else 0)
        h_shape, part_shape, counter_shape = workspace_shapes(max_m, topk)
        self.h = torch.empty(h_shape, dtype=torch.bfloat16, device=dev)
        self.part = torch.empty(part_shape, dtype=torch.float32, device=dev)
        self.counters = torch.zeros(counter_shape, dtype=torch.int32, device=dev)
        self.calls = 0   # host-side launch count: lets tests assert K31 actually dispatched
        torch.cuda.current_stream(dev).synchronize()

    def workspace(self):
        return self.h, self.part, self.counters

    def bound_tensors(self):
        return self.w13, self.s13, self.gs13, self.w2, self.s2, self.gs2

    def eligible(self, x, topk_ids, topk_weights):
        """None if the call can run on K31, else a fallback reason."""
        import torch

        if type(x) is not torch.Tensor or x.dtype != torch.bfloat16 or x.device != self.w13.device:
            return "activation type, dtype or device"
        if (x.ndim != 2 or x.shape[1] != H or x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16 or
                not H <= x.stride(0) <= (2**31 - 1) // (8 * NTS[-1])):
            return "activation shape, stride or alignment"
        m = x.shape[0]
        if not 1 <= m <= self.max_m:
            return "activation M"
        if nt_for(m) not in getattr(self.module, "usable_nts", NTS):
            return "activation M needs a variant outside the ptxas gate"
        if any(overlaps(x, t) for t in self.workspace()):
            return "activation aliases the K31 workspace"
        if (topk_ids.dtype not in (torch.int32, torch.int64) or tuple(topk_ids.shape) != (m, self.topk) or
                not topk_ids.is_contiguous() or topk_ids.device != x.device):
            return "topk_ids dtype, shape or layout"
        if (topk_weights.dtype not in (torch.float32, torch.bfloat16) or
                tuple(topk_weights.shape) != (m, self.topk) or not topk_weights.is_contiguous() or
                topk_weights.device != x.device):
            return "topk_weights dtype, shape or layout"
        if any(overlaps(r, t) for r in (topk_ids, topk_weights) for t in self.workspace()):
            return "routing tensors alias the K31 workspace"
        return None

    def __call__(self, x, topk_ids, topk_weights, out=None):
        import torch

        reason = self.eligible(x, topk_ids, topk_weights)
        if reason is not None:
            raise ValueError(f"invalid FI_K31 call: {reason}")
        m = x.shape[0]
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
        elif (out.dtype != torch.bfloat16 or out.device != x.device or out.ndim != 2 or out.shape[0] < m or
              out.shape[1] != H or out.stride(1) != 1 or not H <= out.stride(0) <= (2**31 - 1) // (8 * NTS[-1])):
            raise ValueError("invalid FI_K31 output tensor")
        elif any(overlaps(out[:m], t) for t in (x, topk_ids, topk_weights, *self.workspace(), *self.bound_tensors())):
            # The down kernel's last CTA per tile writes y while other tiles still read h / partials,
            # and a view into the weights would corrupt the next call.
            raise ValueError("FI_K31 output tensor aliases an input, the workspace or the bound weights")
        nt = nt_for(m)
        flags = self.flags | (FLAG_IDS64 if topk_ids.dtype == torch.int64 else 0)
        flags |= FLAG_TW_BF16 if topk_weights.dtype == torch.bfloat16 else 0
        stream = torch.cuda.current_stream(x.device).cuda_stream
        grid_gu, grid_dn = grids(m, self.topk, self.e)
        p = lambda t: ct.c_void_p(t.data_ptr())  # noqa: E731
        i = ct.c_int
        self.module.launch(SYMBOLS["gate_up", nt], grid_gu, 128, stream,
                           [p(self.w13), p(self.s13), p(self.gs13), p(x), p(topk_ids), p(self.h),
                            i(m), i(x.stride(0)), i(self.topk), i(self.e), i(flags)])
        self.module.launch(SYMBOLS["down", nt], grid_dn, 128, stream,
                           [p(self.w2), p(self.s2), p(self.gs2), p(self.h), p(topk_ids), p(topk_weights),
                            p(self.part), p(self.counters), p(out), i(m), i(out.stride(0)), i(self.topk),
                            i(self.e), i(flags)])
        self.calls += 1
        return out


# ------------------------------------------------------------------------------------------------
# vLLM binding (ModelOptNvFp4FusedMoE), installed by vm/patch_vllm_k31.py
# ------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _fallback(reason):
    LOG.warning("FI_K31 fallback to stock NVFP4 MoE: %s", reason)


@lru_cache(maxsize=None)
def _dispatched(m):
    LOG.info("FI_K31 dispatched M=%d", m)


@lru_cache(maxsize=None)
def _ready(path, sha256, backend, layout, max_m, keep):
    LOG.info("FI_K31 ready cubin=%s sha256=%s backend=%s layout=%s max_m=%d keep_source=%s",
             path, sha256[:16], backend, layout, max_m, keep)


# Bindings replaced by a rebind or dropped by a fallback. CUDA graphs captured earlier may still hold
# their weight, scale and workspace addresses, so they are kept alive (never freed) and a warning asks
# for a recapture. Only reachable on weight reload / re-entry of _build_moe_kernel, which our runs never do.
_RETIRED = []


def retire(layer, why):
    old = getattr(layer, "_fi_k31", None)
    if old is not None:
        _RETIRED.append(old[0])
        LOG.warning("FI_K31 %s: the previous binding is kept alive for graphs that captured it; recapture "
                    "CUDA graphs before replaying them", why)
    if hasattr(layer, "_fi_k31"):
        layer._fi_k31 = None


def _settings():
    max_m = int(os.environ.get("FI_K31_MAX_M", "8"))
    if not 1 <= max_m <= 8 * NTS[-1]:
        raise ValueError(f"FI_K31_MAX_M must be in 1..{8 * NTS[-1]}, got {max_m}")
    path = os.environ.get("FI_K31_CUBIN", str(Path(__file__).with_name(CUBIN)))
    return path, max_m, os.environ.get("FI_K31_KEEP_SOURCE", "0") == "1"


def _backend(method):
    backend = getattr(method, "nvfp4_backend", None)
    return getattr(backend, "value", str(backend))


def _use_a16(method):
    try:
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import _use_a16 as stock
        return bool(stock(method.nvfp4_backend, method.use_a16))
    except Exception:  # noqa: BLE001 - only the checkpoint flag is then known
        return bool(getattr(method, "use_a16", False))


def _pre_processed():
    try:
        from vllm.model_executor.utils import is_weights_pre_processed
    except ImportError:
        return False
    return bool(is_weights_pre_processed())


def _env_flag(name):
    try:
        return bool(int(os.environ.get(name, "0") or "0"))
    except ValueError:
        return True


def _model_ok(method, layer):
    moe = getattr(method, "moe", None)
    if _pre_processed():
        # Pre-processed VLLM_CUTLASS / TRT-LLM weights carry global scales already folded with the input
        # scales (the stock experts skip their mul_): no verified weight-only scale contract.
        return "pre-processed weights (global scales of unknown provenance)"
    if _env_flag("VLLM_BATCH_INVARIANT"):
        return "VLLM_BATCH_INVARIANT (W4A16 at M <= max_m vs stock above it breaks cross-M invariance)"
    if getattr(layer, "apply_router_weight_on_input", False):
        return "apply_router_weight_on_input"
    if getattr(layer, "expert_map", None) is not None:
        return "expert parallel map"
    act = getattr(layer, "activation", None)
    if str(getattr(act, "value", act)).lower() != "silu":
        return f"activation {act}"
    if moe is not None and not getattr(moe, "is_act_and_mul", True):
        return "non-gated experts"
    if any(getattr(layer, name, None) is not None for name in ("swiglu_limit", "swiglu_alpha", "swiglu_beta")):
        return "swiglu clamp or alpha"
    par = getattr(moe, "moe_parallel_config", None)
    if par is not None and any(int(getattr(par, f, 1) or 1) > 1
                               for f in ("tp_size", "dp_size", "ep_size", "pcp_size", "sp_size")):
        return "TP/DP/EP/PCP > 1 (stock dispatch/combine required)"
    if par is not None and getattr(par, "use_ep", False):
        return "expert parallel"
    if par is not None and getattr(par, "enable_eplb", False):
        return "EPLB (rearranges expert weights and scales after binding)"
    if getattr(moe, "has_bias", False) or any(getattr(layer, n, None) is not None for n in ("w13_bias", "w2_bias")):
        return "expert bias"
    finalize = type(getattr(getattr(method, "moe_kernel", None), "prepare_finalize", None)).__name__
    if finalize not in LOCAL_FINALIZE:
        return f"prepare/finalize {finalize} is not the local no-DP/EP path"
    return None


def capture_source(method, layer):
    """Never raises (a failure leaves no source and prepare() falls back); see _capture_source."""
    try:
        _capture_source(method, layer)
    except Exception as exc:  # noqa: BLE001
        layer._fi_k31_source = None
        _fallback(f"raw-source capture failed: {type(exc).__name__}: {exc}")


def _capture_source(method, layer):
    """Before stock conversion: keep the raw ModelOpt tensors when the backend will repack them.

    Only with FI_K31_KEEP_SOURCE=1. Costs one extra copy of the routed experts: 18.12 GB (16.875 GiB) of
    packed codes plus block scales for 40 layers.
    """
    layer._fi_k31_source = None
    _, max_m, keep = _settings()
    in_place, _, _ = layout_for(_backend(method), _use_a16(method), getattr(method, "csf_scales", False))
    if in_place or not keep or getattr(method, "csf_scales", False) or _pre_processed():
        return
    w13, w2 = layer.w13_weight, layer.w2_weight
    s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    gs13, gs2 = layer.w13_weight_scale_2, layer.w2_weight_scale_2
    e = w13.shape[0]
    if tuple(gs13.shape) != (e, 2) or tuple(gs2.shape) != (e,):
        return
    if K31Experts.incompatible(w13, s13, gs13[:, 0], w2, s2, gs2, max_m, int(layer.top_k)):
        return
    import torch

    layer._fi_k31_source = dict(
        w13=w13.detach().clone(), s13=s13.detach().clone(),
        # vLLM serves both halves with the gate's global scale ([:, 0]); match it.
        gs13=gs13[:, 0].detach().to(torch.float32).clone(),
        w2=w2.detach().clone(), s2=s2.detach().clone(),
        gs2=gs2.detach().float().clone(),
        up_first=False, swizzled=False, layout="raw-gate-first",
    )


def before_build(method, layer):
    """Between stock conversion and the experts' own weight processing: snapshot the in-place tensors.
    Never raises: a probe failure is recorded and prepare() falls back, so the stock load proceeds."""
    try:
        return _before_build(method, layer)
    except Exception as exc:  # noqa: BLE001
        return {"_error": f"snapshot failed: {type(exc).__name__}: {exc}"}


def _before_build(method, layer):
    names = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2", "w2_weight", "w2_weight_scale",
             "w2_weight_scale_2")
    import torch

    # `.data` aliases pin the storage as it is now: later `param.data = ...` rebinds (FlashInfer b12x)
    # show up as released tensors instead of silently changing what K31 reads.
    snapshot = {name: (getattr(layer, name).data if getattr(layer, name, None) is not None else None)
                for name in names}
    # Weight-only global scales, copied now: FlashInfer CUTLASS / vLLM CUTLASS experts multiply
    # w*_weight_scale_2 by the activation input scale in place, FlashInfer b12x fills them with ones.
    gs_names = ("w13_weight_scale_2", "w2_weight_scale_2")
    for name in gs_names:
        if snapshot[name] is not None:
            snapshot[name] = snapshot[name].detach().to(torch.float32).clone()
    # Re-entry without a fresh weight load (k31 round 2): the layer still holds the values the stock
    # experts left after the previous build (input-scale-folded or ones). Recognise them and reuse the
    # weight-only values captured before that build instead of binding the mutated ones.
    state = getattr(layer, "_fi_k31_gs_state", None)
    if state is not None and all(state["pre"].get(n) is not None for n in gs_names):
        # Only vectors the previous build's experts changed in place can tell a re-entry from a reload.
        changed = [n for n in gs_names if not _same(state["pre"][n], state["post"].get(n))]
        still_post = [n for n in changed if _same(snapshot[n], state["post"].get(n))]
        if changed and len(still_post) == len(changed):
            for name in gs_names:
                snapshot[name] = state["pre"][name].clone()
            snapshot["_reentry"] = True
        elif still_post:
            snapshot["_error"] = "rebuild with only some global scales reloaded (unknown provenance)"
    # Fingerprint of expert 0 and the last expert, compared after the experts' own processing so an
    # in-place repack into the same storage cannot be bound silently.
    if getattr(layer, "_fi_k31_source", None) is None:
        snapshot["_probe"] = _fingerprint(snapshot)
    return snapshot


def _same(a, b):
    import torch

    return a is not None and b is not None and tuple(a.shape) == tuple(b.shape) and bool(torch.equal(a, b))


def _record_global_scales(layer, snapshot):
    """After the stock build: remember the weight-only values and what the experts left in the layer."""
    import torch

    post = {}
    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        t = getattr(layer, name, None)
        post[name] = t.detach().to(torch.float32).clone() if t is not None else None
    layer._fi_k31_gs_state = {"pre": {n: snapshot.get(n) for n in post}, "post": post}


def _nan_block_scales(*scales):
    """E4M3FN bytes 0x7F / 0xFF are NaN. The kernel's bit path would read them as +-480, so refuse them."""
    import torch

    return any(bool(((s.view(torch.uint8) & 0x7F) == 0x7F).any()) for s in scales)


def _fingerprint(tensors):
    import torch

    w13, s13, w2, s2 = (tensors[n] for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"))
    if any(t is None or t.ndim != 3 or t.numel() == 0 for t in (w13, s13, w2, s2)):
        return None
    if len({t.shape[0] for t in (w13, s13, w2, s2)}) != 1:
        return None
    out = []
    for e in (0, w13.shape[0] - 1):
        for packed in (w13[e], w2[e]):
            codes = torch.stack([packed & 0xF, packed >> 4], -1)
            out.append(torch.where((codes & 7) == 0, torch.zeros_like(codes), codes).clone())   # -0 == +0
        out.extend(t[e].view(torch.uint8).clone() for t in (s13, s2))
    return out


def prepare(method, layer, snapshot):
    """After the stock _build_moe_kernel: bind K31 or record why not."""
    old = getattr(layer, "_fi_k31", None)
    source = getattr(layer, "_fi_k31_source", None)
    layer._fi_k31_source = None
    backend = _backend(method)
    path, max_m, keep = _settings()
    reason = snapshot.get("_error")
    if reason is None:
        try:
            _record_global_scales(layer, snapshot)
        except Exception as exc:  # noqa: BLE001
            reason = f"global-scale record failed: {type(exc).__name__}: {exc}"
    if reason is None:
        reason = _model_ok(method, layer)
    if reason is None and getattr(getattr(method, "moe_kernel", None), "is_monolithic", False):
        reason = "monolithic backend (routing inside the experts)"
    binding, layout = None, None
    try:
        if reason is None and source is not None:
            binding, layout = source, source["layout"]
        elif reason is None:
            binding, layout, reason = _in_place_binding(method, layer, snapshot, backend, keep)
        if reason is None:
            topk = int(getattr(layer, "top_k", 0) or getattr(method.moe, "experts_per_token"))
            reason = K31Experts.incompatible(binding["w13"], binding["s13"], binding["gs13"], binding["w2"],
                                             binding["s2"], binding["gs2"], max_m, topk)
        if reason is None and _nan_block_scales(binding["s13"], binding["s2"]):
            reason = "NaN (0x7F/0xFF) E4M3 block scales"
        if reason is None and not all(bool(t.isfinite().all()) and bool((t > 0).all())
                                      for t in (binding["gs13"], binding["gs2"])):
            reason = "non-finite or non-positive global scales"
        if reason is None and snapshot.get("_reentry") and not (
                old is not None and old[0].pointers() == tuple(binding[k].data_ptr()
                                                                for k in ("w13", "s13", "w2", "s2"))):
            # Re-entry without a fresh load onto different storage (e.g. b12x retained sources whose
            # live copies the experts already processed): provenance unknown.
            reason = "rebuild without a fresh weight load onto new storage"
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        reason = f"malformed NVFP4 metadata: {type(exc).__name__}: {exc}"
    if reason is None:
        module = load_cubin(path, binding["w13"].device)   # missing/bad cubin with FI_K31=1: fail loud
        unavailable = set(required_nts(max_m)) - set(getattr(module, "usable_nts", NTS))
        if unavailable:
            reason = (f"FI_K31_MAX_M={max_m} needs NTs {sorted(unavailable)}, which spilled or were not "
                      f"approved by ptxas (spill-free NTs {module.usable_nts})")
    layer._fi_k31_reason = reason
    if reason is not None:
        if old is not None:
            retire(layer, "layer fell back to stock after a rebuild")
        layer._fi_k31 = None
        _fallback(f"{reason} (backend={backend})")
        return
    ptrs = tuple(binding[k].data_ptr() for k in ("w13", "s13", "w2", "s2"))
    flags = (FLAG_UP_FIRST if binding["up_first"] else 0) | (FLAG_SWIZZLED if binding["swizzled"] else 0)
    if (old is not None and old[0].pointers() == ptrs and old[0].module is module and old[0].flags == flags
            and old[0].max_m == max_m and old[0].topk == topk):
        experts = old[0]   # keep graph-visible workspace and scale storage; refresh scale values only
        experts.gs13.copy_(binding["gs13"].reshape(-1))
        experts.gs2.copy_(binding["gs2"].reshape(-1))
    else:
        if old is not None:
            retire(layer, "rebinding a layer with new tensor addresses, layout or limits")
        experts = K31Experts(module, binding["w13"], binding["s13"], binding["gs13"], binding["w2"],
                             binding["s2"], binding["gs2"], up_first=binding["up_first"],
                             swizzled=binding["swizzled"], max_m=max_m, topk=topk)
    layer._fi_k31 = (experts, max_m)
    _ready(path, module.sha256, backend, layout + ("-reentry" if snapshot.get("_reentry") else ""), max_m, keep)


def _in_place_binding(method, layer, snapshot, backend, keep):
    """(binding, layout, reason) for backends that keep the checkpoint bytes."""
    in_place, up_first, why = layout_for(backend, _use_a16(method), getattr(method, "csf_scales", False))
    if not in_place:
        return None, None, why + ("" if keep else "; set FI_K31_KEEP_SOURCE=1 to keep a raw copy")
    w13, w2 = snapshot["w13_weight"], snapshot["w2_weight"]
    if any(snapshot[n] is None for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale",
                                          "w13_weight_scale_2", "w2_weight_scale_2")):
        return None, None, "missing expert tensors"
    released = any(
        getattr(layer, name, None) is None or getattr(layer, name).data_ptr() != snapshot[name].data_ptr()
        or getattr(layer, name).numel() != snapshot[name].numel()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"))
    # Current contents of exactly the tensors K31 would bind (the layer's, or the retained ones).
    after = _fingerprint(snapshot)
    before = snapshot.get("_probe")
    if released and not keep:
        return None, None, f"backend {backend} released the source tensors; FI_K31_KEEP_SOURCE=1 retains them"
    if (before is None or after is None or len(before) != len(after) or
            not all(a.shape == b.shape and bool((a == b).all()) for a, b in zip(before, after))):
        return None, None, f"backend {backend} rewrote the NVFP4 tensors in place"
    s2_13, s2_2 = snapshot["w13_weight_scale_2"], snapshot["w2_weight_scale_2"]
    e = w13.shape[0]
    if tuple(s2_13.shape) != (e,) or tuple(s2_2.shape) != (e,):
        return None, None, "converted global scales must have shape [E]"
    binding = dict(w13=w13, s13=snapshot["w13_weight_scale"],
                   gs13=s2_13.contiguous(), w2=w2,
                   s2=snapshot["w2_weight_scale"], gs2=s2_2.reshape(-1).contiguous(),
                   up_first=up_first, swizzled=True,
                   layout=("swizzled-up-first" if up_first else "swizzled-gate-first") +
                          ("-retained" if released else ""))
    return binding, binding["layout"], None


def apply(method, layer, binding, x, topk_weights, topk_ids, shared_experts):
    """Return the routed output, or None to run the stock modular kernel."""
    experts, max_m = binding
    kernel = getattr(method, "moe_kernel", None)
    if shared_experts is not None and getattr(kernel, "can_overlap_shared_experts", False):
        reason = "modular kernel runs the shared experts internally"
    elif getattr(getattr(kernel, "fused_experts", None), "_lora_context", None) is not None:
        reason = "LoRA context"
    elif getattr(getattr(kernel, "fused_experts", None), "post_gemm2_hook", None) is not None:
        reason = "experts post-GEMM2 hook"
    elif getattr(layer, "expert_map", None) is not None:
        reason = "expert parallel map"
    else:
        reason = experts.eligible(x, topk_ids, topk_weights)
    if reason is None:
        _dispatched(x.shape[0])
        return experts(x, topk_ids, topk_weights)
    if not (reason == "activation M" and x.ndim == 2 and x.shape[0] > max_m):
        _fallback(reason)
    return None
