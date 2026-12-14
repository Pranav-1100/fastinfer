#!/usr/bin/env python3
"""Install FI_MOE_ROUTE_FI: fused Qwen4 MoE routing for 1 <= M <= 8 on top of FI_MOE_KERNEL=fi.

Layered on vm/patch_vllm_moe_fi.py (must be applied first; sorted order does that). Touches three files of
vLLM 32f238dfd, all by exact string anchors (raise on a missing or duplicated anchor), idempotent by marker:

  model_executor/layers/fused_moe/runner/moe_runner.py
      MoERunner._forward_impl: the router GEMM `self.gate(hidden_states)` is replaced, for eligible calls, by one
      launch of fi_route_fused_v1 (router logits + shared-expert gate + vLLM-exact top-8 + expert union).
      MoERunner._apply_quant_method: the modular `self.router.select_experts(...)` takes the pending result.
  models/qwen4_exp/nvidia/model.py
      Qwen4ExpSparseMoeBlock: the shared-expert gate GEMV leaves the aux stream; its [M, 1] BF16 logits come from
      the same launch (stock GEMV on the main stream if the runner fell back).
  model_executor/layers/fused_moe/unquantized_fused_moe_method.py (already patched by moe_fi)
      _fi_moe_run_kernels uses the union built by the route kernel and skips moe_union_from_ids_v2; the cubin is
      loaded eagerly from process_weights_after_loading.

Runtime env (read once at import):
  FI_MOE_ROUTE_FI=1|fused  router GEMV + shared gate + top-8 + union in one launch (fi-vs-fi exact: the logits
                           use a fixed FP32 order that differs from the stock skinny GEMM / cuBLAS).
  FI_MOE_ROUTE_FI=topk     stock router GEMM, then top-8 + union in one launch: topk_ids / topk_weights are
                           bit-identical to stock vLLM routing.
  FI_MOE_ROUTE_FI_SGATE=0  fused mode without the shared-expert gate (stock aux-stream GEMV).
  FI_MOE_ROUTE_CUBIN=path  fi_route cubin (sm_120a, nvcc -O3 -cubin, NO --use_fast_math). Missing -> raise at load.
Requires FI_MOE_KERNEL=fi (else one warning and stock routing). Any other value / unset = stock, untouched.
"""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile

RUNNER = "model_executor/layers/fused_moe/runner/moe_runner.py"
MODEL = "models/qwen4_exp/nvidia/model.py"
UNQ = "model_executor/layers/fused_moe/unquantized_fused_moe_method.py"
FILES = (RUNNER, MODEL, UNQ)
MARKER = "# fastinfer: FI_MOE_ROUTE_FI (32f238dfd)"
MOE_FI_MARKER = "# fastinfer: FI_MOE_KERNEL=fi (32f238dfd)"

RUNNER_RUNTIME = r'''
# fastinfer: FI_MOE_ROUTE_FI runtime (32f238dfd)
import ctypes as _fi_route_ctypes
import os as _fi_route_os

try:
    from vllm.logger import init_logger as _fi_route_init_logger

    _fi_route_logger = _fi_route_init_logger(__name__)
except Exception:  # noqa: BLE001
    import logging as _fi_route_logging

    _fi_route_logger = _fi_route_logging.getLogger(__name__)


def _fi_route_mode_from_env() -> str:
    val = _fi_route_os.environ.get("FI_MOE_ROUTE_FI", "").strip().lower()
    if val in ("1", "fused"):
        return "fused"
    if val == "topk":
        return "topk"
    return ""


_FI_ROUTE_FI_MODE = _fi_route_mode_from_env()
if _FI_ROUTE_FI_MODE and (
    _fi_route_os.environ.get("FI_MOE_KERNEL", "").strip().lower() != "fi"
):
    _fi_route_logger.warning(
        "FI_MOE_ROUTE_FI=%s requires FI_MOE_KERNEL=fi; routing stays stock",
        _FI_ROUTE_FI_MODE,
    )
    _FI_ROUTE_FI_MODE = ""
_FI_ROUTE_FI_SGATE = _FI_ROUTE_FI_MODE == "fused" and (
    _fi_route_os.environ.get("FI_MOE_ROUTE_FI_SGATE", "1").strip().lower()
    not in ("0", "", "false", "off")
)
_FI_ROUTE_CUBIN_ENV = "FI_MOE_ROUTE_CUBIN"
_FI_ROUTE_E = 256
_FI_ROUTE_H = 2048
_FI_ROUTE_TOPK = 8
_FI_ROUTE_MAX_M = 8
_FI_ROUTE_GEMV_CTAS = 33  # ceil((256 + 1) / 8 warps), static_assert in fi_route.cu
_FI_ROUTE_THREADS = 256
_fi_route_libcuda = None
_fi_route_modules: dict = {}
_fi_route_dispatched: set = set()
_fi_route_fallback_reasons: set = set()
_fi_route_logged_ready = False


def _fi_route_fallback(reason: str):
    # Grep-able once-per-reason marker: an M <= 8 call whose routing stays (partly) stock.
    if reason not in _fi_route_fallback_reasons:
        _fi_route_fallback_reasons.add(reason)
        _fi_route_logger.warning("FI_MOE_ROUTE_FI fallback to stock routing: %s", reason)
    return None


def _fi_route_get_libcuda():
    global _fi_route_libcuda
    if _fi_route_libcuda is None:
        lib = _fi_route_ctypes.CDLL("libcuda.so.1")
        c_void_p, c_uint, c_int = (
            _fi_route_ctypes.c_void_p,
            _fi_route_ctypes.c_uint,
            _fi_route_ctypes.c_int,
        )
        ptr = _fi_route_ctypes.POINTER
        lib.cuModuleLoad.argtypes = [ptr(c_void_p), _fi_route_ctypes.c_char_p]
        lib.cuModuleLoad.restype = c_int
        lib.cuModuleGetFunction.argtypes = [
            ptr(c_void_p),
            c_void_p,
            _fi_route_ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = c_int
        lib.cuLaunchKernel.argtypes = [
            c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
            c_void_p, ptr(c_void_p), ptr(c_void_p),
        ]
        lib.cuLaunchKernel.restype = c_int
        _fi_route_libcuda = lib
    return _fi_route_libcuda


class _FiRouteCubin:
    __slots__ = ("path", "mod", "fn_fused", "fn_topk", "_launch")

    def __init__(self, path: str, device: torch.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FI_MOE_ROUTE_FI cannot load its cubin during CUDA graph capture"
            )
        if not path or not _fi_route_os.path.isfile(path):
            raise FileNotFoundError(
                f"FI_MOE_ROUTE_FI cubin not found (set {_FI_ROUTE_CUBIN_ENV}): {path!r}"
            )
        lib = _fi_route_get_libcuda()
        with torch.cuda.device(device):
            torch.cuda.init()
            torch.empty(1, dtype=torch.int8, device=device)  # primary context current
            mod = _fi_route_ctypes.c_void_p()
            rc = lib.cuModuleLoad(_fi_route_ctypes.byref(mod), path.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoad({path}) failed with CUresult {rc}")
            self.path = path
            self.mod = mod
            self._launch = lib.cuLaunchKernel
            self.fn_fused = self._resolve(lib, "fi_route_fused_v1")
            self.fn_topk = self._resolve(lib, "fi_route_topk_v1")

    def _resolve(self, lib, name: str):
        fn = _fi_route_ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(
            _fi_route_ctypes.byref(fn), self.mod, name.encode("utf-8")
        )
        if rc != 0:
            raise RuntimeError(
                f"cuModuleGetFunction({name}) in {self.path} failed with CUresult {rc}"
            )
        return fn

    def _call(self, fn, grid: int, block: int, stream_ptr, holders) -> None:
        c_void_p = _fi_route_ctypes.c_void_p
        arr = (c_void_p * len(holders))(
            *(
                _fi_route_ctypes.cast(_fi_route_ctypes.byref(h), c_void_p)
                for h in holders
            )
        )
        rc = self._launch(fn, grid, 1, 1, block, 1, 1, 0, stream_ptr, arr, None)
        if rc != 0:
            raise RuntimeError(f"FI_MOE_ROUTE_FI cuLaunchKernel failed with CUresult {rc}")


def _fi_route_ensure_loaded(device: torch.device) -> _FiRouteCubin:
    path = _fi_route_os.environ.get(_FI_ROUTE_CUBIN_ENV, "").strip()
    if not path:
        raise RuntimeError(
            f"FI_MOE_ROUTE_FI requires {_FI_ROUTE_CUBIN_ENV} to point to the compiled "
            "fi_route cubin (e.g. fi_route_sm120a.cubin)"
        )
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, path)
    mod = _fi_route_modules.get(key)
    if mod is None:
        mod = _FiRouteCubin(path, device)
        _fi_route_modules[key] = mod
    return mod


def _fi_route_post_load_hook(layer) -> None:
    # Called from UnquantizedFusedMoEMethod.process_weights_after_loading (eager, before any capture).
    global _fi_route_logged_ready
    if not _FI_ROUTE_FI_MODE:
        return
    w13 = getattr(layer, "w13_weight", None)
    if isinstance(w13, torch.Tensor) and w13.is_cuda:
        mod = _fi_route_ensure_loaded(w13.device)
        if not _fi_route_logged_ready:
            _fi_route_logged_ready = True
            _fi_route_logger.info(
                "FI_MOE_ROUTE_FI active: mode=%s sgate=%s loaded %s",
                _FI_ROUTE_FI_MODE,
                int(_FI_ROUTE_FI_SGATE),
                mod.path,
            )


def _fi_route_same(a, b) -> bool:
    return a is b or (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.device == b.device
        and a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and tuple(a.stride()) == tuple(b.stride())
        and a.data_ptr() == b.data_ptr()
    )


def _fi_route_static_check(runner):
    cached = runner.__dict__.get("_fi_route_static")
    if cached is not None:
        return cached
    reason = None
    try:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            FusedTopKRouter as _FusedTopKRouter,
        )
    except Exception as exc:  # noqa: BLE001
        _FusedTopKRouter = None
        reason = f"FusedTopKRouter import failed ({exc!r})"
    gate = getattr(runner, "gate", None)
    router = getattr(runner, "router", None)
    w = getattr(gate, "weight", None)
    cfg = getattr(runner, "moe_config", None)
    if reason is not None:
        pass
    elif gate is None:
        reason = "runner holds no router gate"
    elif getattr(runner, "_fse_fuse_gate", False):
        reason = "fused shared-expert gate (FSE)"
    elif getattr(runner, "enable_dbo", False):
        reason = "dual-batch overlap (two ubatches share the runner)"
    elif getattr(gate, "bias", None) is not None:
        reason = "router gate has a bias"
    elif not getattr(gate, "is_unquantized", True):
        reason = "router gate is quantized"
    elif getattr(gate, "out_dtype", None) not in (None, torch.bfloat16):
        reason = f"router gate emits {getattr(gate, 'out_dtype', None)} logits (stock top-k input would not be BF16)"
    elif (
        not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or tuple(w.shape) != (_FI_ROUTE_E, _FI_ROUTE_H)
        or not w.is_contiguous()
        or (w.data_ptr() & 15) != 0
    ):
        reason = "router gate weight is not contiguous CUDA BF16 [256, 2048]"
    elif type(router) is not _FusedTopKRouter:
        reason = f"router {type(router).__name__} is not FusedTopKRouter"
    elif getattr(router, "scoring_func", None) != "softmax":
        reason = f"scoring_func {getattr(router, 'scoring_func', None)!r} is not softmax"
    elif getattr(router, "top_k", None) != _FI_ROUTE_TOPK:
        reason = f"top_k {getattr(router, 'top_k', None)!r} != 8"
    elif getattr(router, "global_num_experts", None) != _FI_ROUTE_E:
        reason = "global_num_experts != 256"
    elif getattr(router, "eplb_state", None) is not None:
        reason = "EPLB"
    elif not getattr(router, "masks_padding", True):
        reason = "router does not mask padding rows (ROCm AITER)"
    elif (
        getattr(cfg, "dp_size", 1) > 1
        or getattr(cfg, "pcp_size", 1) > 1
        or getattr(cfg, "ep_size", 1) > 1
        or bool(getattr(cfg, "is_sequence_parallel", False))
    ):
        reason = "DP / PCP / EP / sequence-parallel MoE"
    else:
        try:
            qm = runner.routed_experts.quant_method
            monolithic = bool(getattr(qm, "is_monolithic", False))
            tid = runner._quant_method.topk_indices_dtype
        except Exception as exc:  # noqa: BLE001
            monolithic, tid = True, None
            reason = f"cannot inspect the quant method ({exc!r})"
        if reason is None and monolithic:
            reason = "monolithic experts (kernel routes from logits)"
        elif reason is None and tid not in (None, torch.int32):
            reason = f"topk_indices_dtype {tid} is not int32"
        elif reason is None and getattr(runner, "_shared_experts", None) is not None:
            reason = "shared experts inside the MoE runner (the FI experts would fall back)"
    result = (reason is None, reason)
    runner.__dict__["_fi_route_static"] = result
    return result


def _fi_route_padding(M: int, device):
    is_padding = get_moe_padding_mask(M)
    if is_padding is None:
        return True, None
    if (
        not isinstance(is_padding, torch.Tensor)
        or is_padding.dtype != torch.bool
        or is_padding.ndim != 1
        or is_padding.shape[0] != M
        or not is_padding.is_contiguous()
        or is_padding.device != device
    ):
        return False, None
    return True, is_padding


def _fi_route_counter(runner, device, stream_int: int) -> torch.Tensor:
    """The fused kernel's hand-off counter.

    During CUDA-graph capture every captured invocation gets its own counter: torch.zeros records its zero-fill in
    THIS graph (so every replay starts from 0) and the tensor is kept alive forever, so two graph executables can
    never share a counter even when replayed concurrently on different streams. Eager launches use one counter per
    (layer, device, stream), allocated outside capture; stream order serializes them and the kernel resets it.
    """
    if torch.cuda.is_current_stream_capturing():
        c = torch.zeros((1,), dtype=torch.int32, device=device)
        runner.__dict__.setdefault("_fi_route_graph_counters", []).append(c)
        return c
    counters = runner.__dict__.setdefault("_fi_route_counters", {})
    key = (device.index, stream_int)
    c = counters.get(key)
    if c is None:
        c = torch.zeros((1,), dtype=torch.int32, device=device)
        counters[key] = c
    return c


_fi_route_unq_mod = None


def _fi_route_fi_experts_reason(runner, x):
    """None if the FI_MOE_KERNEL=fi experts will dispatch for this call, else why not (route stays stock)."""
    global _fi_route_unq_mod
    if _fi_route_unq_mod is None:
        try:
            from vllm.model_executor.layers.fused_moe import (
                unquantized_fused_moe_method as _fi_route_unq_mod,
            )
        except Exception as exc:  # noqa: BLE001
            return f"cannot import the FI expert predicate ({exc!r})"
    pred = getattr(_fi_route_unq_mod, "_fi_route_fi_eligible", None)
    if pred is None:
        return "FI expert predicate missing (moe_fi / route_fi patch not installed)"
    try:
        layer = runner.routed_experts
        return pred(layer.quant_method, layer, x)
    except Exception as exc:  # noqa: BLE001
        return f"FI expert predicate failed ({exc!r})"


def _fi_route_finish(runner, logits, ids, weights, experts, masks, count, M, mode, sg):
    router = runner.router
    capture_fn = getattr(router, "capture_fn", None)
    if capture_fn is not None:
        capture_fn(ids)  # stock order: logical ids before EPLB mapping (BaseRouter._select_experts)
    replay_out = getattr(router, "_routing_replay_out", None)
    if replay_out is not None:  # FusedMoERouter.select_experts bookkeeping
        replay_out[: ids.shape[0]].copy_(ids.to(torch.int16))
    ids._fi_route_union = (experts, masks, count, M)
    pending = runner.__dict__.setdefault("_fi_route_pending", {})
    if len(pending) > 8:  # never consumed (e.g. an exception between gate and experts): drop stale entries
        pending.clear()
    pending[id(logits)] = (logits, weights, ids)
    key = (mode, M, sg)
    if key not in _fi_route_dispatched:
        _fi_route_dispatched.add(key)
        _fi_route_logger.info(
            "FI_MOE_ROUTE_FI dispatch M=%d (mode=%s, sgate=%d, launches=1)",
            M,
            mode,
            int(sg),
        )


def _fi_route_alloc(M: int, device):
    ids = torch.empty((M, _FI_ROUTE_TOPK), dtype=torch.int32, device=device)
    weights = torch.empty((M, _FI_ROUTE_TOPK), dtype=torch.float32, device=device)
    experts = torch.empty((_FI_ROUTE_TOPK * M,), dtype=torch.int32, device=device)
    masks = torch.empty((_FI_ROUTE_TOPK * M,), dtype=torch.int32, device=device)
    count = torch.empty((1,), dtype=torch.int32, device=device)
    return ids, weights, experts, masks, count


def _fi_route_try(runner, x):
    """Fused mode: returns BF16 router logits [M, 256] and stashes ids/weights/union, or None (stock)."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        return None
    M = int(x.shape[0])
    if not (1 <= M <= _FI_ROUTE_MAX_M):
        return None  # prefill / wide batches: normal stock path, not a fallback
    ok, reason = _fi_route_static_check(runner)
    if not ok:
        return _fi_route_fallback(reason)
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] != _FI_ROUTE_H
        or x.stride(1) != 1
        or x.stride(0) % 8 != 0
        or (x.data_ptr() & 15) != 0
    ):
        return _fi_route_fallback(
            f"hidden_states not CUDA BF16 [M, 2048] with 16-byte rows "
            f"(dtype={x.dtype}, shape={tuple(x.shape)}, stride={tuple(x.stride())})"
        )
    w = runner.gate.weight
    if w.device != x.device:
        return _fi_route_fallback("router weight on another device")
    why = _fi_route_fi_experts_reason(runner, x)
    if why is not None:
        # Fusing would change router numerics for experts that are not ours: keep everything stock.
        return _fi_route_fallback(f"FI experts would not dispatch: {why}")
    pad_ok, is_padding = _fi_route_padding(M, x.device)
    if not pad_ok:
        return _fi_route_fallback("is_padding mask is not a contiguous bool [M] tensor")
    mod = _fi_route_ensure_loaded(x.device)
    sg_w = None
    req = runner.__dict__.pop("_fi_route_sg_req", None)
    if req is not None and _FI_ROUTE_FI_SGATE and _fi_route_same(req[0], x):
        sg_w = req[1]
    dev = x.device
    logits = torch.empty((M, _FI_ROUTE_E), dtype=torch.bfloat16, device=dev)
    sgate = (
        torch.empty((M, 1), dtype=torch.bfloat16, device=dev) if sg_w is not None else None
    )
    ids, weights, experts, masks, count = _fi_route_alloc(M, dev)
    stream_int = torch.cuda.current_stream(dev).cuda_stream
    counter = _fi_route_counter(runner, dev, stream_int)
    c_void_p, c_int = _fi_route_ctypes.c_void_p, _fi_route_ctypes.c_int
    holders = (
        c_void_p(x.data_ptr()),
        c_int(int(x.stride(0))),
        c_void_p(w.data_ptr()),
        c_void_p(sg_w.data_ptr() if sg_w is not None else None),
        c_void_p(is_padding.data_ptr() if is_padding is not None else None),
        c_int(M),
        c_int(1 if runner.router.renormalize else 0),
        c_void_p(logits.data_ptr()),
        c_void_p(sgate.data_ptr() if sgate is not None else None),
        c_void_p(ids.data_ptr()),
        c_void_p(weights.data_ptr()),
        c_void_p(experts.data_ptr()),
        c_void_p(masks.data_ptr()),
        c_void_p(count.data_ptr()),
        c_void_p(counter.data_ptr()),
    )
    mod._call(
        mod.fn_fused, _FI_ROUTE_GEMV_CTAS, _FI_ROUTE_THREADS, c_void_p(stream_int), holders
    )
    if sgate is not None:
        runner.__dict__["_fi_route_sg_out"] = (req[0], sgate)
    _fi_route_finish(
        runner, logits, ids, weights, experts, masks, count, M, "fused", sgate is not None
    )
    return logits


def _fi_route_try_topk(runner, x, router_logits) -> None:
    """Exact mode: stock logits in, one launch for top-8 + union (bit-identical ids/weights)."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        return None
    M = int(x.shape[0])
    if not (1 <= M <= _FI_ROUTE_MAX_M):
        return None
    ok, reason = _fi_route_static_check(runner)
    if not ok:
        return _fi_route_fallback(reason)
    lg = router_logits
    if (
        not isinstance(lg, torch.Tensor)
        or not lg.is_cuda
        or lg.dtype != torch.bfloat16
        or tuple(lg.shape) != (M, _FI_ROUTE_E)
        or tuple(lg.stride()) != (_FI_ROUTE_E, 1)
        or (lg.data_ptr() & 15) != 0
        or lg.device != x.device
    ):
        # Stock topkGating takes another code path for non-contiguous or FP32 logits.
        return _fi_route_fallback(
            "router logits not contiguous CUDA BF16 [M, 256] (stock topkGating path differs)"
        )
    why = _fi_route_fi_experts_reason(runner, x)
    if why is not None:
        return _fi_route_fallback(f"FI experts would not dispatch: {why}")
    pad_ok, is_padding = _fi_route_padding(M, lg.device)
    if not pad_ok:
        return _fi_route_fallback("is_padding mask is not a contiguous bool [M] tensor")
    mod = _fi_route_ensure_loaded(lg.device)
    dev = lg.device
    ids, weights, experts, masks, count = _fi_route_alloc(M, dev)
    stream_int = torch.cuda.current_stream(dev).cuda_stream
    c_void_p, c_int = _fi_route_ctypes.c_void_p, _fi_route_ctypes.c_int
    holders = (
        c_void_p(lg.data_ptr()),
        c_int(_FI_ROUTE_E),
        c_void_p(is_padding.data_ptr() if is_padding is not None else None),
        c_int(M),
        c_int(1 if runner.router.renormalize else 0),
        c_void_p(ids.data_ptr()),
        c_void_p(weights.data_ptr()),
        c_void_p(experts.data_ptr()),
        c_void_p(masks.data_ptr()),
        c_void_p(count.data_ptr()),
    )
    mod._call(mod.fn_topk, 1, _FI_ROUTE_THREADS, c_void_p(stream_int), holders)
    _fi_route_finish(runner, lg, ids, weights, experts, masks, count, M, "topk", False)
    return None


def _fi_route_take(runner, router_logits, hidden_states):
    slots = runner.__dict__.get("_fi_route_pending")
    pending = slots.pop(id(router_logits), None) if slots else None
    if pending is None:
        if slots:
            slots.clear()
            return _fi_route_fallback(
                "router_logits changed between the gate and select_experts"
            )
        return None
    logits, weights, ids = pending
    if (
        logits is not router_logits
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.shape[0] != ids.shape[0]
    ):
        return _fi_route_fallback(
            "router_logits or hidden_states changed between the gate and select_experts"
        )
    return weights, ids


def _fi_route_sgate_request(block, x) -> bool:
    """Ask the runner to produce this block's shared-expert gate logits in the route launch."""
    if not _FI_ROUTE_FI_SGATE:
        return False
    try:
        if torch.compiler.is_compiling():
            return False
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        return False
    if not (1 <= x.shape[0] <= _FI_ROUTE_MAX_M):
        return False
    mlp = getattr(block, "shared_expert", None)
    g = getattr(mlp, "expert_gate", None)
    w = getattr(g, "weight", None)
    runner = getattr(block, "experts", None)
    static = getattr(runner, "__dict__", {}).get("_fi_route_static")
    if static is not None and not static[0]:
        return False  # the runner already fell back for good: keep the gate on the shared stream
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod as _ULM
    except Exception:  # noqa: BLE001
        _ULM = None
    if (
        runner is None
        or _ULM is None
        or not isinstance(getattr(g, "quant_method", None), _ULM)
        or getattr(g, "bias", None) is not None
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or tuple(w.shape) != (1, _FI_ROUTE_H)
        or not w.is_contiguous()
        or (w.data_ptr() & 15) != 0
        or w.device != x.device
    ):
        _fi_route_fallback("shared-expert gate is not an unquantized BF16 [1, 2048] linear")
        return False
    block.__dict__["_fi_route_sg_x"] = x
    runner.__dict__["_fi_route_sg_req"] = (x, w)
    return True


def _fi_route_sgate_skip(block, x) -> bool:
    return block.__dict__.get("_fi_route_sg_x") is x


def _fi_route_sgate_collect(block, x, shared_gate):
    block.__dict__.pop("_fi_route_sg_x", None)
    runner = block.experts
    runner.__dict__.pop("_fi_route_sg_req", None)
    out = runner.__dict__.pop("_fi_route_sg_out", None)
    if out is not None and _fi_route_same(out[0], x):
        return out[1]
    if shared_gate is not None:
        return shared_gate
    _fi_route_fallback("shared-expert gate computed by the stock GEMV on the main stream")
    gate, _ = block.shared_expert.expert_gate(x)
    return gate
'''.lstrip("\n")

UNQ_RUNTIME = r'''
# fastinfer: FI_MOE_ROUTE_FI union hand-off (32f238dfd)
_fi_route_union_logged: set = set()


def _fi_route_prebuilt_union(topk_ids, ids, M: int):
    # The route kernel already wrote experts/masks/count for exactly these ids (same tensor object).
    u = getattr(topk_ids, "_fi_route_union", None)
    if u is None or ids is not topk_ids:
        return None
    experts, masks, count, m = u
    if m != M or experts.numel() < _FI_MOE_TOPK * M or experts.device != ids.device:
        return None
    if M not in _fi_route_union_logged:
        _fi_route_union_logged.add(M)
        _fi_moe_logger.info("FI_MOE_ROUTE_FI union hand-off M=%d (moe_union_from_ids_v2 skipped)", M)
    return experts, masks, count


def _fi_route_fi_eligible(method, layer, x):
    """Side-effect-free mirror of _fi_moe_maybe_forward's guards for a forward_native call from the runner
    (shared_experts=None, output=None, activation/expert_map/... taken from the layer, topk ids int32 [M, 8]).
    Returns None when the FI experts will dispatch, else the reason. Kept in sync by vm/test_moe_route_fi.py."""
    if not _FI_MOE_ENABLED:
        return "FI_MOE_KERNEL is not fi"
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not (1 <= x.shape[0] <= _FI_MOE_MAX_M):
        return "M outside 1..8"
    if not _fi_moe_is_triton_backend(method, layer):
        return "experts backend is not TRITON"
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] != _FI_MOE_H
        or not x.is_contiguous()
        or (x.data_ptr() & 15) != 0
    ):
        return "x not CUDA BF16 contiguous [M, 2048] 16B-aligned"
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if (
        not isinstance(w13, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.device != x.device
        or w2.device != x.device
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or tuple(w13.shape) != (_FI_MOE_E, 2 * _FI_MOE_I, _FI_MOE_H)
        or tuple(w2.shape) != (_FI_MOE_E, _FI_MOE_H, _FI_MOE_I)
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or (w13.data_ptr() & 15) != 0
        or (w2.data_ptr() & 15) != 0
    ):
        return "expert weights are not contiguous CUDA BF16 [256,1024,2048]/[256,2048,512]"
    moe_cfg = getattr(method, "moe", None)
    if (
        getattr(layer, "has_bias", False)
        or getattr(moe_cfg, "has_bias", False)
        or getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "expert biases"
    if getattr(layer, "expert_map", None) is not None:
        return "expert_map set (EP)"
    p_cfg = getattr(moe_cfg, "moe_parallel_config", None)
    if (
        getattr(layer, "dp_size", 1) > 1
        or getattr(moe_cfg, "dp_size", 1) > 1
        or getattr(p_cfg, "dp_size", 1) > 1
    ):
        return "dp_size > 1"
    if bool(getattr(layer, "apply_router_weight_on_input", False)):
        return "apply_router_weight_on_input"
    act = getattr(layer, "activation", None)
    if act is None:
        act = getattr(moe_cfg, "activation", None)
    if not _fi_moe_is_silu(act):
        return f"activation {act!r} is not SiLU"
    gne = getattr(layer, "global_num_experts", None)
    if gne is not None and int(gne) != _FI_MOE_E:
        return f"global_num_experts {gne} != {_FI_MOE_E}"
    if getattr(method, "_fi_moe_mod", None) is None:
        return "FI cubin not loaded for this layer"
    return None


def _fi_route_post_load(layer) -> None:
    try:
        from vllm.model_executor.layers.fused_moe.runner import moe_runner as _fi_route_mr
    except Exception:  # noqa: BLE001
        return
    hook = getattr(_fi_route_mr, "_fi_route_post_load_hook", None)
    if hook is not None:
        hook(layer)
'''.lstrip("\n")

MODEL_IMPORT = f"""{MARKER.replace(")", ") shared-gate hand-off")}
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (  # noqa: E402
    _fi_route_sgate_collect,
    _fi_route_sgate_request,
    _fi_route_sgate_skip,
)


"""

UNQ_ALLOC_OLD = (
    "    max_u = _FI_MOE_TOPK * M\n"
    "    experts = torch.empty((max_u,), dtype=torch.int32, device=dev)\n"
    "    masks = torch.empty((max_u,), dtype=torch.int32, device=dev)\n"
    "    count = torch.empty((1,), dtype=torch.int32, device=dev)\n"
)
UNQ_ALLOC_NEW = (
    "    max_u = _FI_MOE_TOPK * M\n"
    "    _fi_pre = _fi_route_prebuilt_union(topk_ids, ids, M)\n"
    "    if _fi_pre is not None:\n"
    "        experts, masks, count = _fi_pre\n"
    "    else:\n"
    "        experts = torch.empty((max_u,), dtype=torch.int32, device=dev)\n"
    "        masks = torch.empty((max_u,), dtype=torch.int32, device=dev)\n"
    "        count = torch.empty((1,), dtype=torch.int32, device=dev)\n"
)
UNQ_UNION_OLD = (
    "    cubin._call(\n"
    "        cubin.fn_union,\n"
    "        1,\n"
    "        1,\n"
    "        256,\n"
    "        stream_ptr,\n"
    "        (p_ids, c_M, p_experts, p_masks, p_count),\n"
    "    )\n"
)
UNQ_UNION_NEW = (
    "    if _fi_pre is None:\n"
    "        cubin._call(\n"
    "            cubin.fn_union,\n"
    "            1,\n"
    "            1,\n"
    "            256,\n"
    "            stream_ptr,\n"
    "            (p_ids, c_M, p_experts, p_masks, p_count),\n"
    "        )\n"
)
UNQ_HOOK_OLD = "        _fi_moe_post_load(self, layer)\n"
UNQ_HOOK_NEW = "        _fi_moe_post_load(self, layer)\n        _fi_route_post_load(layer)\n"

RUNNER_GATE_OLD = "                router_logits, _ = self.gate(hidden_states)\n"
RUNNER_GATE_NEW = (
    "                _fi_rl = (\n"
    "                    _fi_route_try(self, hidden_states)\n"
    "                    if _FI_ROUTE_FI_MODE == \"fused\"\n"
    "                    else None\n"
    "                )\n"
    "                if _fi_rl is not None:\n"
    "                    router_logits = _fi_rl\n"
    "                else:\n"
    "                    router_logits, _ = self.gate(hidden_states)\n"
    "                    if _FI_ROUTE_FI_MODE == \"topk\":\n"
    "                        _fi_route_try_topk(self, hidden_states, router_logits)\n"
)
RUNNER_SELECT_OLD = (
    "            topk_weights, topk_ids = self.router.select_experts(\n"
    "                hidden_states=hidden_states,\n"
    "                router_logits=router_logits,\n"
    "                topk_indices_dtype=self._quant_method.topk_indices_dtype,\n"
    "                input_ids=input_ids,\n"
    "            )\n"
)
RUNNER_SELECT_NEW = (
    "            _fi_sel = (\n"
    "                _fi_route_take(self, router_logits, hidden_states)\n"
    "                if _FI_ROUTE_FI_MODE\n"
    "                else None\n"
    "            )\n"
    "            if _fi_sel is not None:\n"
    "                topk_weights, topk_ids = _fi_sel\n"
    "            else:\n"
    "                topk_weights, topk_ids = self.router.select_experts(\n"
    "                    hidden_states=hidden_states,\n"
    "                    router_logits=router_logits,\n"
    "                    topk_indices_dtype=self._quant_method.topk_indices_dtype,\n"
    "                    input_ids=input_ids,\n"
    "                )\n"
)
MODEL_SKIP_OLD = "        gate, _ = mlp.expert_gate(x)\n        return out, gate\n"
MODEL_SKIP_NEW = (
    "        if _fi_route_sgate_skip(self, x):\n"
    "            return out, None\n"
    "        gate, _ = mlp.expert_gate(x)\n"
    "        return out, gate\n"
)
MODEL_REQ_OLD = "        stream = self._shared_stream\n"
MODEL_REQ_NEW = (
    "        _fi_sg = _fi_route_sgate_request(self, hidden_states)\n"
    "        stream = self._shared_stream\n"
)
MODEL_RET_OLD = "        return GatedSharedMoEOutput(routed, shared, shared_gate)\n"
MODEL_RET_NEW = (
    "        if _fi_sg:\n"
    "            shared_gate = _fi_route_sgate_collect(self, hidden_states, shared_gate)\n"
    "        return GatedSharedMoEOutput(routed, shared, shared_gate)\n"
)


class _Edit:
    def __init__(self, rel: str, source: str):
        self.rel = rel
        self.source = source
        self.changes: list[str] = []

    def _once(self, what: str, anchor: str) -> int:
        n = self.source.count(anchor)
        if n != 1:
            raise ValueError(f"{self.rel}: {what}: expected 1 anchor {anchor!r}, found {n}")
        return self.source.index(anchor)

    def replace(self, what: str, old: str, new: str) -> None:
        pos = self._once(what, old)
        self.source = self.source[:pos] + new + self.source[pos + len(old):]
        self.changes.append(f"{self.rel}:{self.source.count(chr(10), 0, pos) + 1}: {what}")

    def before(self, what: str, anchor: str, text: str) -> None:
        self.replace(what, anchor, text + anchor)

    def finish(self) -> str:
        out = self.source.rstrip("\n") + "\n\n" + MARKER + "\n"
        compile(out, self.rel, "exec")
        return out


# Every fragment an installed file must contain exactly once (re-apply validates all of them, not just markers).
INSTALLED = {
    RUNNER: (RUNNER_RUNTIME, RUNNER_GATE_NEW, RUNNER_SELECT_NEW),
    MODEL: (MODEL_IMPORT, MODEL_SKIP_NEW, MODEL_REQ_NEW, MODEL_RET_NEW),
    UNQ: (UNQ_RUNTIME, UNQ_ALLOC_NEW, UNQ_UNION_NEW, UNQ_HOOK_NEW),
}
# The moe_fi prerequisite must still be intact in the unquantized file.
MOE_FI_REQUIRED = ("def _fi_moe_maybe_forward(", "def _fi_moe_post_load(", "def _fi_moe_run_kernels(",
                   "_fi_out = _fi_moe_maybe_forward(")


def _check_moe_fi(source: str) -> None:
    if MOE_FI_MARKER not in source.splitlines() or not all(f in source for f in MOE_FI_REQUIRED):
        raise ValueError(
            f"{UNQ}: FI_MOE_ROUTE_FI requires an intact patch_vllm_moe_fi.py (FI_MOE_KERNEL=fi) install"
        )


def _state(rel: str, source: str) -> bool:
    """True if fully installed, False if pristine; raises on any partial, reverted or duplicated state."""
    n = sum(1 for ln in source.splitlines() if ln == MARKER)
    if n > 1:
        raise ValueError(f"{rel}: found {n} duplicate FI_MOE_ROUTE_FI markers")
    if n == 0:
        if "_fi_route_" in source:
            raise ValueError(f"{rel}: FI_MOE_ROUTE_FI code without marker; restore the pinned wheel")
        return False
    bad = [i for i, frag in enumerate(INSTALLED[rel]) if source.count(frag) != 1]
    if bad:
        raise ValueError(
            f"{rel}: FI_MOE_ROUTE_FI marker present but edit(s) {bad} missing, reverted or duplicated; "
            "restore the pinned wheel"
        )
    if rel == UNQ:
        _check_moe_fi(source)
    return True


def patch_sources(sources: dict) -> tuple[dict, bool, list[str]]:
    """sources: {RUNNER: text, MODEL: text, UNQ: text}. Returns (updated, changed, change descriptions).

    Raises ValueError on a missing/duplicated anchor, a mixed marker state across or inside files, or an
    unquantized_fused_moe_method.py that lacks the FI_MOE_KERNEL=fi patch.
    """
    missing = [rel for rel in FILES if rel not in sources]
    if missing:
        raise ValueError(f"missing sources: {missing}")
    states = {rel: _state(rel, sources[rel]) for rel in FILES}
    if all(states.values()):
        return dict(sources), False, []
    if any(states.values()):
        done = [rel for rel, s in states.items() if s]
        raise ValueError(f"mixed FI_MOE_ROUTE_FI state (patched: {done}); restore the pinned wheel")
    _check_moe_fi(sources[UNQ])

    updated, changes = {}, []
    for rel, fn in ((RUNNER, _patch_runner), (MODEL, _patch_model), (UNQ, patch_unq)):
        updated[rel], ch = fn(sources[rel])
        changes += ch
    return updated, True, changes


def _patch_runner(source: str):
    r = _Edit(RUNNER, source)
    if "\nimport torch\n" not in r.source or "get_moe_padding_mask" not in r.source:
        raise ValueError(f"{RUNNER}: expected 'import torch' and get_moe_padding_mask in the module")
    r.before("install FI_MOE_ROUTE_FI runtime", "\ndef register_layer_for_moe_forward_op(\n",
             "\n" + RUNNER_RUNTIME + "\n")
    r.replace("fused route instead of the router GEMM in _forward_impl", RUNNER_GATE_OLD, RUNNER_GATE_NEW)
    r.replace("take the fused route in _apply_quant_method", RUNNER_SELECT_OLD, RUNNER_SELECT_NEW)
    return r.finish(), r.changes


def _patch_model(source: str):
    m = _Edit(MODEL, source)
    m.before("import the shared-gate hand-off", "class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n",
             MODEL_IMPORT)
    m.replace("skip the aux-stream shared gate when the route launch makes it", MODEL_SKIP_OLD, MODEL_SKIP_NEW)
    m.replace("request the shared gate before the shared stream starts", MODEL_REQ_OLD, MODEL_REQ_NEW)
    m.replace("collect the shared gate after the routed experts", MODEL_RET_OLD, MODEL_RET_NEW)
    return m.finish(), m.changes


def patch_unq(source: str):
    """Edits of the moe_fi-patched unquantized_fused_moe_method.py only (also used by the tests' mock)."""
    _check_moe_fi(source)
    u = _Edit(UNQ, source)
    u.before("install the union hand-off", "def _fi_moe_run_kernels(\n", UNQ_RUNTIME + "\n\n")
    u.replace("use the prebuilt union", UNQ_ALLOC_OLD, UNQ_ALLOC_NEW)
    u.replace("skip moe_union_from_ids_v2 when prebuilt", UNQ_UNION_OLD, UNQ_UNION_NEW)
    u.replace("eager route cubin load in process_weights_after_loading", UNQ_HOOK_OLD, UNQ_HOOK_NEW)
    return u.finish(), u.changes


def _stage(path: Path, data: bytes, mode: int) -> Path:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.fi-route-", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fchmod(tmp.fileno(), stat.S_IMODE(mode))
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    return staged


def install(root: Path) -> None:
    paths = {rel: root / rel for rel in FILES}
    for rel, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"vLLM target file not found: {p}")
    sources = {rel: p.read_text(encoding="utf-8") for rel, p in paths.items()}
    updated, changed, changes = patch_sources(sources)
    if not changed:
        print(f"Already patched {root} (FI_MOE_ROUTE_FI)")
        return
    originals = {rel: paths[rel].read_bytes() for rel in FILES}
    staged = {rel: _stage(paths[rel], updated[rel].encode("utf-8"), paths[rel].stat().st_mode) for rel in FILES}
    done = []
    try:
        for rel in FILES:  # all anchors validated above; three renames
            os.replace(staged[rel], paths[rel])
            done.append(rel)
    except BaseException:
        for rel in done:  # roll back the files already replaced, so the tree is never half patched
            back = _stage(paths[rel], originals[rel], paths[rel].stat().st_mode)
            os.replace(back, paths[rel])
        raise
    finally:
        for st in staged.values():
            st.unlink(missing_ok=True)
    for c in changes:
        print(c)
    print(f"Patched {root} (FI_MOE_ROUTE_FI)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="vLLM package directory (defaults to installed vllm package)")
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise ValueError("vLLM package not found; run with the VM venv Python after installing vLLM")
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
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
        print(f"FI_MOE_ROUTE_FI patch failed: {exc}", file=sys.stderr)
        sys.exit(1)
