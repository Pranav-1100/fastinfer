#!/usr/bin/env python3
"""Install the FI_MOE_KERNEL=fi vLLM source patch for BF16 Qwen4 routed MoE.

Anchors on UnquantizedFusedMoEMethod.process_weights_after_loading and
UnquantizedFusedMoEMethod.forward_native in
vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py.

Runtime env vars (read once at import / load time):
  FI_MOE_KERNEL=fi   Enable our v2 BF16 routed-MoE cubin for 1 <= M <= 8.
                     Any other value (or unset) uses stock vLLM untouched.
  FI_MOE_CUBIN=<path> Path to compiled fi_kernels_v2 cubin (sm_120a / sm_80,
                     compiled with nvcc -O3 -cubin without --use_fast_math).
                     Required when FI_MOE_KERNEL=fi; missing cubin raises at load.

Requires --moe-backend triton (FlashInfer CUTLASS swaps w13 gate/up halves).
Zero extra weight memory: vLLM's Triton w13_weight [256, 1024, 2048] and
w2_weight [256, 2048, 512] BF16 row-major layouts match fi_kernels_v2.cu directly.
"""

import argparse
import ast
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile
from textwrap import indent


RELATIVE = Path("model_executor/layers/fused_moe/unquantized_fused_moe_method.py")
MARKER = "# fastinfer: FI_MOE_KERNEL=fi (32f238dfd)"

FI_MOE_RUNTIME = '''
# fastinfer: FI_MOE_KERNEL=fi runtime (32f238dfd)
_FI_MOE_ENABLED = _fi_moe_os.environ.get("FI_MOE_KERNEL", "").strip().lower() == "fi"
_FI_MOE_CUBIN_ENV = "FI_MOE_CUBIN"
_FI_MOE_E = 256
_FI_MOE_H = 2048
_FI_MOE_I = 512
_FI_MOE_TOPK = 8
_FI_MOE_MAX_M = 8
_FI_MOE_UNSET = object()

try:
    from vllm.logger import init_logger as _fi_moe_init_logger
    _fi_moe_logger = _fi_moe_init_logger(__name__)
except Exception:
    import logging as _fi_moe_logging
    _fi_moe_logger = _fi_moe_logging.getLogger(__name__)

_fi_moe_libcuda = None
_fi_moe_modules: dict = {}
_fi_moe_logged_ready = False
_fi_moe_warned_backends: set = set()
_fi_moe_dispatched_m: set = set()
_fi_moe_fallback_reasons: set = set()


def _fi_moe_fallback(reason: str):
    # Grep-able once-per-reason marker: a 1 <= M <= 8 call that stays on stock MoE.
    if reason not in _fi_moe_fallback_reasons:
        _fi_moe_fallback_reasons.add(reason)
        _fi_moe_logger.warning("FI_MOE_KERNEL=fi fallback to stock MoE: %s", reason)
    return None


def _fi_moe_get_libcuda():
    global _fi_moe_libcuda
    if _fi_moe_libcuda is None:
        lib = _fi_moe_ctypes.CDLL("libcuda.so.1")
        c_void_p = _fi_moe_ctypes.c_void_p
        c_uint = _fi_moe_ctypes.c_uint
        c_int = _fi_moe_ctypes.c_int
        c_char_p = _fi_moe_ctypes.c_char_p
        lib.cuModuleLoad.argtypes = [_fi_moe_ctypes.POINTER(c_void_p), c_char_p]
        lib.cuModuleLoad.restype = c_int
        lib.cuModuleGetFunction.argtypes = [
            _fi_moe_ctypes.POINTER(c_void_p),
            c_void_p,
            c_char_p,
        ]
        lib.cuModuleGetFunction.restype = c_int
        lib.cuLaunchKernel.argtypes = [
            c_void_p,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_void_p,
            _fi_moe_ctypes.POINTER(c_void_p),
            _fi_moe_ctypes.POINTER(c_void_p),
        ]
        lib.cuLaunchKernel.restype = c_int
        _fi_moe_libcuda = lib
    return _fi_moe_libcuda


class _FiMoeCubin:
    __slots__ = (
        "path",
        "mod",
        "fn_union",
        "fn_gate_up",
        "fn_down",
        "fn_combine_bf16",
        "_launch",
    )

    def __init__(self, path: str, device: torch.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FI_MOE_KERNEL=fi cannot load cubin or resolve CUfunction "
                "during CUDA graph capture"
            )
        if not path or not _fi_moe_os.path.isfile(path):
            raise FileNotFoundError(
                f"FI_MOE_KERNEL=fi cubin not found (set {_FI_MOE_CUBIN_ENV}): {path!r}"
            )
        lib = _fi_moe_get_libcuda()
        with torch.cuda.device(device):
            torch.cuda.init()
            # Ensure PyTorch's primary CUDA context is current before cuModuleLoad.
            torch.empty(1, dtype=torch.int8, device=device)
            mod = _fi_moe_ctypes.c_void_p()
            rc = lib.cuModuleLoad(_fi_moe_ctypes.byref(mod), path.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(
                    f"cuModuleLoad({path}) failed with CUresult {rc}"
                )
            self.path = path
            self.mod = mod
            self._launch = lib.cuLaunchKernel
            # Eagerly resolve all required CUfunctions before CUDA graph capture.
            self.fn_union = self._resolve(lib, "moe_union_from_ids_v2")
            self.fn_gate_up = self._resolve(lib, "moe_gate_up_dyn_v2")
            self.fn_down = self._resolve(lib, "moe_down_dyn_v2")
            self.fn_combine_bf16 = self._resolve(lib, "moe_combine_bf16_v2")

    def _resolve(self, lib, name: str):
        fn = _fi_moe_ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(
            _fi_moe_ctypes.byref(fn), self.mod, name.encode("utf-8")
        )
        if rc != 0:
            raise RuntimeError(
                f"cuModuleGetFunction({name}) in {self.path} failed with CUresult {rc}"
            )
        return fn

    def _call(self, fn, gx: int, gy: int, bx: int, stream_ptr, holders) -> None:
        c_void_p = _fi_moe_ctypes.c_void_p
        cast = _fi_moe_ctypes.cast
        byref = _fi_moe_ctypes.byref
        arr = (c_void_p * len(holders))(*(cast(byref(h), c_void_p) for h in holders))
        rc = self._launch(fn, gx, gy, 1, bx, 1, 1, 0, stream_ptr, arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with CUresult {rc}")


def _fi_moe_get_backend(method, layer=None):
    backend = getattr(method, "unquantized_backend", None)
    if backend is None and layer is not None:
        qm = getattr(layer, "quant_method", None)
        if qm is not None:
            backend = getattr(qm, "unquantized_backend", None)
    return backend


def _fi_moe_is_triton_backend(method, layer=None) -> bool:
    backend = _fi_moe_get_backend(method, layer)
    if backend is None:
        return False
    name = getattr(backend, "name", None)
    if isinstance(name, str):
        return name == "TRITON"
    return str(backend).upper() in ("TRITON", "UNQUANTIZEDMOEBACKEND.TRITON")


def _fi_moe_is_silu(act) -> bool:
    if act is None:
        return False
    if isinstance(act, str):
        return act.lower() == "silu"
    name = getattr(act, "name", None)
    if isinstance(name, str):
        return name.upper() == "SILU"
    val = getattr(act, "value", None)
    return isinstance(val, str) and val.lower() == "silu"


def _fi_moe_warn_backend_once(method, layer=None) -> None:
    backend_str = str(_fi_moe_get_backend(method, layer))
    if backend_str not in _fi_moe_warned_backends:
        _fi_moe_warned_backends.add(backend_str)
        _fi_moe_logger.warning(
            "FI_MOE_KERNEL=fi requires --moe-backend triton (got backend=%s; "
            "FlashInfer CUTLASS swaps w13 gate/up halves). Falling back to stock MoE.",
            backend_str,
        )


def _fi_moe_ensure_loaded(device: torch.device) -> _FiMoeCubin:
    cubin_path = _fi_moe_os.environ.get(_FI_MOE_CUBIN_ENV, "").strip()
    if not cubin_path:
        raise RuntimeError(
            f"FI_MOE_KERNEL=fi requires {_FI_MOE_CUBIN_ENV} to point to the compiled "
            "fi_kernels_v2 cubin (e.g. fi_kernels_v2_sm120a.cubin)"
        )
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    key = (dev_idx, cubin_path)
    mod = _fi_moe_modules.get(key)
    if mod is None:
        mod = _FiMoeCubin(cubin_path, device)
        _fi_moe_modules[key] = mod
    return mod


def _fi_moe_post_load(method, layer) -> None:
    global _fi_moe_logged_ready
    if not _FI_MOE_ENABLED:
        return
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if not (isinstance(w13, torch.Tensor) and w13.is_cuda):
        return
    # Always validate and eagerly load the cubin at load time (raise if missing).
    mod = _fi_moe_ensure_loaded(w13.device)
    method._fi_moe_mod = mod
    if not _fi_moe_is_triton_backend(method, layer):
        _fi_moe_warn_backend_once(method, layer)
        return
    if (
        isinstance(w2, torch.Tensor)
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and tuple(w13.shape) == (_FI_MOE_E, 2 * _FI_MOE_I, _FI_MOE_H)
        and tuple(w2.shape) == (_FI_MOE_E, _FI_MOE_H, _FI_MOE_I)
        and w13.is_contiguous()
        and w2.is_contiguous()
    ):
        if not _fi_moe_logged_ready:
            _fi_moe_logged_ready = True
            _fi_moe_logger.info(
                "FI_MOE_KERNEL=fi active: loaded %s (backend=TRITON, native "
                "[E,2I,H]/[E,H,I], extra_weight_bytes=0)",
                mod.path,
            )
    else:
        _fi_moe_fallback(
            "layer weights are not contiguous BF16 [256,1024,2048]/[256,2048,512]"
        )


def _fi_moe_run_kernels(
    cubin: _FiMoeCubin,
    w13: torch.Tensor,
    w2: torch.Tensor,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    c_void_p = _fi_moe_ctypes.c_void_p
    c_int = _fi_moe_ctypes.c_int
    M = int(x.shape[0])
    dev = x.device

    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    if not ids.is_contiguous():
        ids = ids.contiguous()
    weights = (
        topk_weights
        if topk_weights.dtype == torch.float32
        else topk_weights.to(torch.float32)
    )
    if not weights.is_contiguous():
        weights = weights.contiguous()

    max_u = _FI_MOE_TOPK * M
    experts = torch.empty((max_u,), dtype=torch.int32, device=dev)
    masks = torch.empty((max_u,), dtype=torch.int32, device=dev)
    count = torch.empty((1,), dtype=torch.int32, device=dev)
    h = torch.empty((max_u, M, _FI_MOE_I), dtype=torch.bfloat16, device=dev)
    part = torch.empty((M, _FI_MOE_TOPK, _FI_MOE_H), dtype=torch.float32, device=dev)
    out = torch.empty((M, _FI_MOE_H), dtype=torch.bfloat16, device=dev)

    stream_ptr = c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    p_w13 = c_void_p(w13.data_ptr())
    p_w2 = c_void_p(w2.data_ptr())
    p_x = c_void_p(x.data_ptr())
    p_ids = c_void_p(ids.data_ptr())
    p_weights = c_void_p(weights.data_ptr())
    p_experts = c_void_p(experts.data_ptr())
    p_masks = c_void_p(masks.data_ptr())
    p_count = c_void_p(count.data_ptr())
    p_h = c_void_p(h.data_ptr())
    p_part = c_void_p(part.data_ptr())
    p_out = c_void_p(out.data_ptr())
    c_M = c_int(M)

    cubin._call(
        cubin.fn_union,
        1,
        1,
        256,
        stream_ptr,
        (p_ids, c_M, p_experts, p_masks, p_count),
    )
    cubin._call(
        cubin.fn_gate_up,
        _FI_MOE_I // 4,
        max_u,
        256,
        stream_ptr,
        (p_w13, p_x, p_experts, p_masks, p_count, p_h, c_M),
    )
    cubin._call(
        cubin.fn_down,
        _FI_MOE_H // 8,
        max_u,
        128,
        stream_ptr,
        (p_w2, p_h, p_experts, p_masks, p_count, p_ids, p_weights, p_part, c_M),
    )
    cubin._call(
        cubin.fn_combine_bf16,
        (M * _FI_MOE_H + 255) // 256,
        1,
        256,
        stream_ptr,
        (p_part, p_ids, p_out, c_M),
    )
    return out


def _fi_moe_maybe_forward(
    method,
    layer,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    shared_experts=None,
    shared_experts_input=None,
    activation=_FI_MOE_UNSET,
    expert_map=_FI_MOE_UNSET,
    apply_router_weight_on_input=_FI_MOE_UNSET,
    global_num_experts=_FI_MOE_UNSET,
    output=None,
):
    if not _FI_MOE_ENABLED:
        return None
    # Out of range M (prefill, wide batches) is a normal stock call, not a fallback.
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or not (1 <= x.shape[0] <= _FI_MOE_MAX_M)
    ):
        return None
    if output is not None:
        return _fi_moe_fallback("caller passed output=")
    if shared_experts is not None or shared_experts_input is not None:
        return _fi_moe_fallback("shared_experts inside the MoE (TP>1)")
    if not _fi_moe_is_triton_backend(method, layer):
        _fi_moe_warn_backend_once(method, layer)
        return None
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] != _FI_MOE_H
        or not x.is_contiguous()
        or (x.data_ptr() & 15) != 0
    ):
        return _fi_moe_fallback(
            f"x not CUDA BF16 contiguous [M,{_FI_MOE_H}] 16B-aligned "
            f"(dtype={x.dtype}, shape={tuple(x.shape)})"
        )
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
        return _fi_moe_fallback(
            "expert weights are not contiguous CUDA BF16 [256,1024,2048]/[256,2048,512]"
        )
    moe_cfg = getattr(method, "moe", None)
    if (
        getattr(layer, "has_bias", False)
        or getattr(moe_cfg, "has_bias", False)
        or getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return _fi_moe_fallback("expert biases")
    if (
        (expert_map is not _FI_MOE_UNSET and expert_map is not None)
        or getattr(layer, "expert_map", None) is not None
    ):
        return _fi_moe_fallback("expert_map set (EP)")
    p_cfg = getattr(moe_cfg, "moe_parallel_config", None)
    if (
        getattr(layer, "dp_size", 1) > 1
        or getattr(moe_cfg, "dp_size", 1) > 1
        or getattr(p_cfg, "dp_size", 1) > 1
    ):
        return _fi_moe_fallback("dp_size > 1")
    if (
        (
            apply_router_weight_on_input is not _FI_MOE_UNSET
            and bool(apply_router_weight_on_input)
        )
        or bool(getattr(layer, "apply_router_weight_on_input", False))
    ):
        return _fi_moe_fallback("apply_router_weight_on_input")
    act = activation
    if act is _FI_MOE_UNSET or act is None:
        act = getattr(layer, "activation", None)
    if act is None:
        act = getattr(moe_cfg, "activation", None)
    if not _fi_moe_is_silu(act):
        return _fi_moe_fallback(f"activation {act!r} is not SiLU")
    gne = (
        getattr(layer, "global_num_experts", None)
        if global_num_experts is _FI_MOE_UNSET or global_num_experts is None
        else global_num_experts
    )
    if gne is not None and int(gne) != _FI_MOE_E:
        return _fi_moe_fallback(f"global_num_experts {gne} != {_FI_MOE_E}")
    if (
        not isinstance(topk_ids, torch.Tensor)
        or not isinstance(topk_weights, torch.Tensor)
        or not topk_ids.is_cuda
        or not topk_weights.is_cuda
        or topk_ids.device != x.device
        or topk_weights.device != x.device
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.shape != (x.shape[0], _FI_MOE_TOPK)
        or topk_weights.shape != (x.shape[0], _FI_MOE_TOPK)
    ):
        return _fi_moe_fallback("topk_ids/topk_weights are not CUDA [M, 8]")
    mod = getattr(method, "_fi_moe_mod", None)
    if mod is None:
        mod = _fi_moe_ensure_loaded(x.device)
        method._fi_moe_mod = mod
    M = int(x.shape[0])
    if M not in _fi_moe_dispatched_m:
        # Grep-able proof that the cubin path really runs (logged at warmup/capture).
        _fi_moe_dispatched_m.add(M)
        _fi_moe_logger.info(
            "FI_MOE_KERNEL=fi dispatch M=%d (union+gate_up+down+combine_bf16, %s)",
            M,
            mod.path,
        )
    return _fi_moe_run_kernels(mod, w13, w2, x, topk_weights, topk_ids)
'''.lstrip("\n")


def _allowed_pw_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Name) and dec.id == "override":
        return True
    if (
        isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr == "no_grad"
    ):
        return True
    return False


def patch_source(source: str, path: str = str(RELATIVE)) -> tuple[str, bool, list[str]]:
    """Apply the FI_MOE_KERNEL=fi patch to unquantized_fused_moe_method.py text.

    Returns (updated_source, changed, change_descriptions).
    Raises ValueError on missing/ambiguous anchors or mixed/corrupted markers.
    """
    lines_raw = source.splitlines()
    marker_count = sum(1 for ln in lines_raw if ln == MARKER)
    has_runtime = ("_fi_moe_maybe_forward(" in source) or ("_fi_moe_post_load(" in source)

    if marker_count > 1:
        raise ValueError(f"{path}: found {marker_count} duplicate FI_MOE_KERNEL markers")
    if marker_count == 1:
        if "_fi_moe_maybe_forward(" not in source or "_fi_moe_post_load(" not in source:
            raise ValueError(
                f"{path}: mixed/corrupted FI_MOE_KERNEL marker state; restore the pinned wheel"
            )
        return source, False, []
    if has_runtime:
        raise ValueError(
            f"{path}: mixed FI_MOE_KERNEL runtime without marker; restore the pinned wheel"
        )

    changes: list[str] = []

    # 1. String anchor: top-level unindented 'import torch' line.
    src_lines = source.splitlines(keepends=True)
    torch_imp = [i for i, ln in enumerate(src_lines) if ln == "import torch\n"]
    if len(torch_imp) != 1:
        raise ValueError(
            f"{path}: import ctypes and os for FI_MOE_KERNEL: "
            f"expected 1 top-level 'import torch' anchor, found {len(torch_imp)}"
        )
    src_lines[torch_imp[0]] = (
        "import torch\nimport ctypes as _fi_moe_ctypes\nimport os as _fi_moe_os\n"
    )
    source = "".join(src_lines)
    changes.append(f"{path}:{torch_imp[0] + 1}: import ctypes and os for FI_MOE_KERNEL")

    # 2. String + AST anchor: UnquantizedFusedMoEMethod class and target methods.
    if source.count("class UnquantizedFusedMoEMethod") != 1:
        raise ValueError(
            f"{path}: expected 1 'class UnquantizedFusedMoEMethod' anchor, "
            f"found {source.count('class UnquantizedFusedMoEMethod')}"
        )

    tree = ast.parse(source, filename=path)
    cls_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UnquantizedFusedMoEMethod"
    ]
    if len(cls_nodes) != 1:
        raise ValueError(
            f"{path}: expected 1 top-level UnquantizedFusedMoEMethod class, "
            f"found {len(cls_nodes)}"
        )
    cls_node = cls_nodes[0]

    pw_nodes = [
        node
        for node in cls_node.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "process_weights_after_loading"
    ]
    if len(pw_nodes) != 1:
        raise ValueError(
            f"{path}: expected 1 UnquantizedFusedMoEMethod.process_weights_after_loading, "
            f"found {len(pw_nodes)}"
        )
    pw_node = pw_nodes[0]
    pw_params = [a.arg for a in (*pw_node.args.posonlyargs, *pw_node.args.args)]
    if len(pw_params) < 2 or pw_params[0] != "self" or pw_params[1] != "layer":
        raise ValueError(
            f"{path}: unexpected process_weights_after_loading parameters {pw_params}"
        )
    if any(not _allowed_pw_decorator(d) for d in pw_node.decorator_list):
        raise ValueError(
            f"{path}: unexpected decorator on process_weights_after_loading"
        )

    fn_nodes = [
        node
        for node in cls_node.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward_native"
    ]
    if len(fn_nodes) != 1:
        raise ValueError(
            f"{path}: expected 1 UnquantizedFusedMoEMethod.forward_native, "
            f"found {len(fn_nodes)}"
        )
    fn_node = fn_nodes[0]
    fn_params = [
        a.arg
        for a in (
            *fn_node.args.posonlyargs,
            *fn_node.args.args,
            *fn_node.args.kwonlyargs,
        )
    ]
    x_arg = (
        "x"
        if "x" in fn_params
        else ("hidden_states" if "hidden_states" in fn_params else None)
    )
    if (
        not fn_params
        or fn_params[0] != "self"
        or "layer" not in fn_params
        or x_arg is None
        or "topk_weights" not in fn_params
        or "topk_ids" not in fn_params
    ):
        raise ValueError(
            f"{path}: unexpected forward_native parameters {fn_params}; "
            "expected self, layer, x/hidden_states, topk_weights, topk_ids"
        )

    lines = source.splitlines(keepends=True)
    fn_text = "".join(lines[fn_node.lineno - 1 : fn_node.end_lineno])
    if "self.moe_kernel.apply(" not in fn_text:
        raise ValueError(
            f"{path}:{fn_node.lineno}: missing 'self.moe_kernel.apply(' anchor "
            "inside UnquantizedFusedMoEMethod.forward_native"
        )

    pw_header = lines[pw_node.lineno - 1]
    if "def process_weights_after_loading(" not in pw_header:
        raise ValueError(
            f"{path}:{pw_node.lineno}: missing 'def process_weights_after_loading(' header"
        )
    pw_indent = pw_header[: len(pw_header) - len(pw_header.lstrip(" "))]

    has_docstring = (
        len(fn_node.body) > 1 and ast.get_docstring(fn_node, clean=False) is not None
    )
    first_stmt = fn_node.body[1] if has_docstring else fn_node.body[0]
    if first_stmt.lineno <= fn_node.lineno:
        raise ValueError(
            f"{path}:{fn_node.lineno}: expected multi-line forward_native body"
        )
    first_line = lines[first_stmt.lineno - 1]
    fn_indent = first_line[: len(first_line) - len(first_line.lstrip(" "))]

    opt_bindings = []
    for opt_name, default_expr in (
        ("shared_experts", "None"),
        ("shared_experts_input", "None"),
        ("activation", "_FI_MOE_UNSET"),
        ("expert_map", "_FI_MOE_UNSET"),
        ("apply_router_weight_on_input", "_FI_MOE_UNSET"),
        ("global_num_experts", "_FI_MOE_UNSET"),
        ("output", "None"),
    ):
        expr = opt_name if opt_name in fn_params else default_expr
        opt_bindings.append(f"        {opt_name}={expr},")

    dispatch_block = (
        "if _FI_MOE_ENABLED:\n"
        "    _fi_out = _fi_moe_maybe_forward(\n"
        "        self,\n"
        "        layer,\n"
        f"        {x_arg},\n"
        "        topk_weights,\n"
        "        topk_ids,\n"
        + "\n".join(opt_bindings)
        + "\n"
        "    )\n"
        "    if _fi_out is not None:\n"
        "        return _fi_out\n"
    )
    dispatch_indented = indent(dispatch_block, fn_indent)

    pw_wrapper = (
        f"{pw_indent}def process_weights_after_loading(\n"
        f"{pw_indent}    self, layer: torch.nn.Module, *args, **kwargs\n"
        f"{pw_indent}):\n"
        f"{pw_indent}    result = self._fi_moe_orig_process_weights_after_loading(\n"
        f"{pw_indent}        layer, *args, **kwargs\n"
        f"{pw_indent}    )\n"
        f"{pw_indent}    _fi_moe_post_load(self, layer)\n"
        f"{pw_indent}    return result\n\n"
    )

    cls_insert_lineno = (
        cls_node.decorator_list[0].lineno
        if cls_node.decorator_list
        else cls_node.lineno
    )

    # Apply edits bottom-to-top so line numbers remain exact.
    ops = [
        (first_stmt.lineno, "forward_native"),
        (pw_node.lineno, "process_weights_after_loading"),
        (cls_insert_lineno, "runtime"),
    ]
    ops.sort(key=lambda item: item[0], reverse=True)

    for lineno, kind in ops:
        if kind == "forward_native":
            lines.insert(lineno - 1, dispatch_indented)
            changes.append(
                f"{path}:{lineno}: dispatch M<=8 BF16 TRITON MoE in forward_native"
            )
        elif kind == "process_weights_after_loading":
            lines[lineno - 1] = lines[lineno - 1].replace(
                "def process_weights_after_loading(",
                "def _fi_moe_orig_process_weights_after_loading(",
                1,
            )
            lines.insert(lineno - 1, pw_wrapper)
            changes.append(
                f"{path}:{lineno}: wrap process_weights_after_loading for eager cubin load"
            )
        elif kind == "runtime":
            lines.insert(lineno - 1, FI_MOE_RUNTIME + "\n\n")
            changes.append(
                f"{path}:{lineno}: install FI_MOE_KERNEL=fi ctypes cubin runtime"
            )

    updated = "".join(lines).rstrip("\n") + "\n\n" + MARKER + "\n"
    compile(updated, path, "exec")
    return updated, True, changes


def _stage(path: Path, data: bytes, mode: int) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.fi-moe-", delete=False
    ) as tmp:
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
    path = root / RELATIVE
    if not path.is_file():
        raise FileNotFoundError(f"vLLM target file not found: {path}")
    original_bytes = path.read_bytes()
    mode = path.stat().st_mode
    updated, changed, changes = patch_source(
        original_bytes.decode("utf-8"), path=str(path)
    )
    if not changed:
        print(f"Already patched {path}")
        return
    staged = _stage(path, updated.encode("utf-8"), mode)
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    for change in changes:
        print(change)
    print(f"Patched {path} (FI_MOE_KERNEL=fi)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        help="vLLM package directory (defaults to installed vllm package)",
    )
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(
                "vLLM package not found; run with the VM venv Python after installing vLLM"
            )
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
        print(f"FI_MOE_KERNEL patch failed: {exc}", file=sys.stderr)
        sys.exit(1)
