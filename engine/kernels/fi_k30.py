"""SM120 cubin loader and zero-copy PyTorch launcher for vLLM online FP8."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

LOG = logging.getLogger(__name__)
SPLITS = (1, 2, 4, 8)
CLASSES = frozenset(("gdn", "qsa", "shared", "head", "draft", "hc", "qsa_index"))
SYMBOLS = {(kw, tokens): f"fi_wq_e4m3_kw{kw}_t{tokens}"
           for kw in (1, 4) for tokens in (8, 16)}
PROBE = "fi_wq_e4m3_probe"
HC_SYMBOLS = ("fi_k32_hc_norm", "fi_k32_hc_down", "fi_k32_hc_up")
CUBIN = "fi_wq_skinny_sm120a.cubin"


@dataclass(frozen=True)
class Plan:
    kw: int
    splits: int

    def valid(self, n, k):
        if (type(self.kw) is not int or type(self.splits) is not int or
                self.kw not in (1, 4) or self.splits not in SPLITS or
                n <= 0 or n % (64 // self.kw) or k <= 0 or k % 64 or
                k % (self.kw * self.splits)):
            return False
        warp_k = k // (self.kw * self.splits)
        return warp_k in (64, 128) or warp_k % 256 == 0

    def grid(self, n):
        return n // (64 // self.kw), self.splits

    def scratch(self, n):
        return ((self.splits, 16, n), (n // 16,)) if self.splits > 1 else (None, None)


DEFAULT_PLANS = {
    (12288, 2048): Plan(4, 1), (2048, 4096): Plan(4, 2),
    (9216, 2048): Plan(4, 1), (1024, 2048): Plan(4, 4),
    (2048, 512): Plan(4, 1), (248320, 2048): Plan(1, 1),
    (256, 8192): Plan(4, 8), (8192, 256): Plan(4, 1),
}


def select_plan(n, k, overrides=None):
    plans = overrides or {}
    plan = plans.get((n, k), DEFAULT_PLANS.get((n, k)))
    if plan is not None:
        return plan if plan.valid(n, k) else None
    valid = [plan for s in SPLITS if (plan := Plan(4, s)).valid(n, k)]
    if not valid:
        return None
    return next((plan for plan in valid if n // 16 * plan.splits >= 376), valid[-1])


def read_config(path):
    config = {}
    for shape, values in json.loads(Path(path).read_text()).items():
        n, k = map(int, shape.split("x"))
        plan = Plan(values["kw"], values["splits"])
        if not plan.valid(n, k):
            raise ValueError(f"FI_WQ_CONFIG has an invalid plan for {shape}: {plan}")
        config[n, k] = plan
    return config


def classify(prefix, n, k):
    parts = prefix.split(".")
    leaf = parts[-1]
    shape = (n, k)
    # DFlash numbers its blocks after the target's forty decoder blocks.
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    if ((match and int(match[1]) >= 40) or
            leaf in ("fc", "fi_context_kv_proj")):
        return "draft"
    if leaf == "lm_head" and shape == (248320, 2048):
        return "head"
    if leaf.startswith(("input_mix_weight_", "output_mix_weight_")):
        return "hc"
    if "shared_expert" in parts and (
        (leaf == "gate_up_proj" and shape == (1024, 2048)) or
        (leaf == "down_proj" and shape == (2048, 512))
    ):
        return "shared"
    if ((leaf == "in_proj_qkvz" and shape == (12288, 2048)) or
            (leaf == "out_proj" and shape == (2048, 4096) and "linear_attn" in parts)):
        return "gdn"
    if (parts[-3:] == ["self_attn", "indexer", "index_qk_proj"] and shape == (640, 2048)):
        return "qsa_index"
    if ((leaf == "qkv_proj" and shape in ((9216, 2048), (9856, 2048))) or
            (leaf == "o_proj" and shape == (2048, 4096))) and "self_attn" in parts:
        return "qsa"
    return None


def qsa_enabled_for(prefix):
    if os.environ.get("FI_K32_QSA") != "1":
        return False
    match = re.search(
        r"(?:^|\.)layers\.(\d+)\.self_attn\.(qkv_proj|indexer\.index_qk_proj)$", prefix)
    return match is not None and int(match[1]) < 40


def check_ptxas(log, extra_symbols=()):
    for symbol in (*SYMBOLS.values(), *extra_symbols):
        match = re.search(rf"Compiling entry function '{symbol}'[^\n]*\n(.*?)(?=\nptxas info\s*: Compiling entry|\Z)",
                          log, re.S)
        block = match[1] if match else ""
        registers = re.search(r"Used (\d+) registers", block)
        scratch = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
        if not registers or int(registers[1]) > 128 or not scratch or scratch.groups() != ("0", "0", "0"):
            raise RuntimeError(f"ptxas resource gate failed for {symbol}\n{block}")


def compile_cubin(source, output, extra_symbols=()):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc unavailable. CUDA 12.9 or newer is required for SM120a.")
    source, output = Path(source), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="k30-build-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        build = subprocess.run(
            [nvcc, "-O3", "-std=c++17", "-cubin", "-gencode", "arch=compute_120a,code=sm_120a",
             "-Xptxas", "-v", str(source), "-o", str(staged)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
        )
        log = build.stdout + build.stderr
        output.with_suffix(".ptxas.log").write_text(log)
        if build.returncode:
            raise RuntimeError(f"nvcc exited {build.returncode}\n{log}")
        check_ptxas(log, extra_symbols)
        staged.replace(output)
    return output


def _check(result, operation):
    if result:
        raise RuntimeError(f"FI_WQ {operation} failed with CUDA driver status {result}")


class DriverModule:
    """Owns a driver module for the lifetime of all PyTorch CUDA graphs."""

    def __init__(self, path, extra_symbols=()):
        self.driver = lib = ct.CDLL("libcuda.so.1")
        ptr, uint = ct.c_void_p, ct.c_uint
        for name, args in {
            "cuInit": [uint],
            "cuModuleLoad": [ct.POINTER(ptr), ct.c_char_p],
            "cuModuleGetFunction": [ct.POINTER(ptr), ptr, ct.c_char_p],
            "cuModuleUnload": [ptr],
            "cuOccupancyMaxActiveBlocksPerMultiprocessor": [ct.POINTER(ct.c_int), ptr, ct.c_int, ct.c_size_t],
            "cuLaunchKernel": [ptr, *([uint] * 7), ptr, ct.POINTER(ptr), ptr],
        }.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, ct.c_int
        eager_load = getattr(lib, "cuFuncLoad", None)
        if eager_load is not None:
            eager_load.argtypes, eager_load.restype = [ptr], ct.c_int
        _check(lib.cuInit(0), "cuInit")
        self.module = ptr()
        _check(lib.cuModuleLoad(ct.byref(self.module), os.fsencode(path)), f"cuModuleLoad({path})")
        self.functions = {}
        try:
            for name in (*SYMBOLS.values(), PROBE, *extra_symbols):
                fn = ptr()
                _check(lib.cuModuleGetFunction(ct.byref(fn), self.module, name.encode()), name)
                if eager_load is not None:
                    _check(eager_load(fn), f"cuFuncLoad({name})")
                self.functions[name] = fn
        except BaseException:
            lib.cuModuleUnload(self.module)
            raise

    def active_blocks_per_sm(self, name):
        blocks = ct.c_int()
        _check(self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ct.byref(blocks), self.functions[name], 128, 0), f"occupancy({name})")
        return blocks.value

    def launch(self, name, grid, stream, args):
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        _check(self.driver.cuLaunchKernel(self.functions[name], *grid, 1, 128, 1, 1,
                                         0, stream, params, None), name)


@lru_cache(maxsize=None)
def _load_cached(path, device, extra_symbols):
    import torch

    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise RuntimeError("FI_WQ requires an SM 12.0 device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FI_WQ cubin must be loaded before CUDA graph capture")
        return DriverModule(path, extra_symbols)


def load_cubin(path, device, extra_symbols=()):
    import torch

    if not isinstance(device, int):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"FI_WQ requires a CUDA device, got {device}")
        device = device.index if device.index is not None else torch.cuda.current_device()
    return _load_cached(str(Path(path).resolve(strict=True)), device, extra_symbols)


class SkinnyLinear:
    def __init__(self, module, weight, scale, plan):
        import torch

        self.module, self.weight, self.plan = module, weight, plan
        self.k, self.n = weight.shape
        if (weight.dtype != torch.float8_e4m3fn or not weight.is_cuda or
                not weight.t().is_contiguous() or weight.data_ptr() % 16 or
                scale.shape not in ((self.n,), (self.n, 1)) or scale.device != weight.device or
                not plan.valid(self.n, self.k)):
            raise ValueError("incompatible FI_WQ weights, scales or launch plan")
        self.scale = scale.detach().reshape(self.n).to(torch.float32).contiguous()
        ws, counters = plan.scratch(self.n)
        self.ws = torch.empty(ws, device=weight.device, dtype=torch.float32) if ws else None
        self.counters = (torch.zeros(counters, device=weight.device, dtype=torch.int32)
                         if counters else None)
        # Publish initialized counters and scales before another stream can
        # launch this layer, including when its first launch is captured.
        torch.cuda.current_stream(weight.device).synchronize()

    def input_view(self, x, max_m):
        import torch

        if type(x) is not torch.Tensor or x.dtype != torch.bfloat16 or x.device != self.weight.device:
            return None, "activation type, dtype or device"
        if x.ndim == 0 or x.shape[-1] != self.k:
            return None, "activation K"
        m = math.prod(x.shape[:-1])
        if not 1 <= m <= max_m:
            return None, "activation M"
        try:
            view = x.view(m, self.k)
        except RuntimeError:
            return None, "activation view"
        if (view.stride(1) != 1 or not self.k <= view.stride(0) < 2**31 or
                view.stride(0) % 8 or view.data_ptr() % 16):
            return None, "activation alignment or strides"
        return view, None

    def __call__(self, x, out=None, tokens=None):
        import torch

        if (x.ndim != 2 or x.shape[1] != self.k or x.dtype != torch.bfloat16 or
                x.device != self.weight.device or x.stride(1) != 1 or
                not self.k <= x.stride(0) < 2**31 or x.stride(0) % 8 or x.data_ptr() % 16):
            raise ValueError("invalid FI_WQ input")
        m = x.shape[0]
        tokens = tokens or (8 if m <= 8 else 16)
        if not 1 <= m <= tokens or tokens not in (8, 16):
            raise ValueError("invalid FI_WQ token tile")
        if out is None:
            out = torch.empty((m, self.n), dtype=torch.bfloat16, device=x.device)
        if (out.ndim != 2 or out.shape[0] < m or out.shape[1] != self.n or
                out.dtype != torch.bfloat16 or out.device != x.device or out.stride(1) != 1 or
                not self.n <= out.stride(0) < 2**31 or out.stride(0) % 8 or out.data_ptr() % 16):
            raise ValueError("invalid FI_WQ output")
        stream = torch.cuda.current_stream(x.device)
        pointers = (self.weight, self.scale, x, out, self.ws, self.counters)
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in pointers]
        args.extend(ct.c_int(i) for i in
                    (self.n, self.k, m, x.stride(0), out.stride(0), self.plan.splits))
        self.module.launch(SYMBOLS[self.plan.kw, tokens], self.plan.grid(self.n),
                           stream.cuda_stream, args)
        return out


@lru_cache(maxsize=None)
def _fallback(kind, n, k, reason):
    LOG.info("FI_WQ fallback: class=%s shape=%sx%s reason=%s", kind, n, k, reason)


@lru_cache(maxsize=None)
def _dispatched(kind, m):
    LOG.info("FI_WQ dispatched class=%s M=%d", kind, m)


@lru_cache(maxsize=None)
def _configured(path, classes, max_m, config):
    enabled = frozenset(v.strip() for v in classes.split(",") if v.strip())
    limit = int(max_m)
    if enabled - CLASSES or not 1 <= limit <= 16:
        raise ValueError(f"invalid FI_WQ_CLASSES or FI_WQ_MAX_M: {classes}, {max_m}")
    overrides = read_config(config) if config else {}
    return path, enabled, limit, overrides


@lru_cache(maxsize=None)
def _ready(path, kind, n, k, plan):
    LOG.info("FI_WQ ready cubin=%s class=%s shape=%dx%d plan=KW%dS%d",
             path, kind, n, k, plan.kw, plan.splits)


def prepare(method, layer, batch_invariant, expected_backend):
    """Called after the pinned stock load routine, including early returns."""
    import torch

    old = getattr(layer, "_fi_wq", None)
    layer._fi_wq = None
    weight, scale = getattr(layer, "weight", None), getattr(layer, "weight_scale", None)
    k, n = weight.shape if getattr(weight, "ndim", 0) == 2 else (0, 0)
    prefix = getattr(layer, "prefix", "")
    kind = classify(prefix, n, k)
    qsa_index = qsa_enabled_for(prefix) and (
        (kind == "qsa" and n == 9856) or
        (prefix.endswith(".indexer.index_qk_proj") and (n, k) == (640, 2048))
    )
    if qsa_index:
        kind = "qsa_index"
    elif kind == "qsa_index" or os.environ.get("FI_K30", os.environ.get("FI_WQ_SKINNY", "0")) != "1":
        return
    if batch_invariant:
        _fallback(kind, n, k, "VLLM_BATCH_INVARIANT")
        return
    backend = method.fp8_linear
    if type(backend) is not expected_backend:
        _fallback(kind, n, k, "weight backend")
        return
    if (weight is None or weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or
            not weight.is_cuda or not weight.t().is_contiguous() or weight.data_ptr() % 16):
        _fallback(kind, n, k, "weight layout")
        return
    if (backend.logical_output_size != n or backend.config.weight_shape[-1] != k or
            backend.config.out_dtype != torch.bfloat16 or scale is None or
            scale.device != weight.device or scale.shape not in ((n,), (n, 1))):
        _fallback(kind, n, k, "weight padding, output dtype or scale layout")
        return

    path, classes, max_m, plans = _configured(
        os.environ.get("FI_WQ_CUBIN", str(Path(__file__).with_name(CUBIN))),
        os.environ.get("FI_WQ_CLASSES", "gdn,qsa,shared"),
        os.environ.get("FI_WQ_MAX_M", "8"),
        os.environ.get("FI_WQ_CONFIG", ""),
    )
    if kind == "qsa_index":
        if torch.cuda.get_device_capability(weight.device) != (12, 0):
            return
        max_m = min(max_m, 8)
    elif kind not in classes:
        _fallback(kind, n, k, "shape class disabled or unknown")
        return
    plan = select_plan(n, k, plans)
    if plan is None:
        _fallback(kind, n, k, "shape divisibility")
        return
    module = load_cubin(path, weight.device)
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    fresh_scale = scale
    retained = get_layerwise_info(layer).kernel_tensors
    if retained is not None:
        # vLLM copies freshly processed values into the retained tensors after
        # the hook, restoring the original addresses used by captured graphs.
        params, buffers = retained
        weight = params.get("weight", buffers.get("weight", weight))
        scale = params.get("weight_scale", buffers.get("weight_scale", scale))
    if (old is not None and old[0].weight is weight and old[3] is scale and
            old[0].plan == plan and old[0].module is module):
        linear = old[0]
    else:
        linear = SkinnyLinear(module, weight, scale, plan)
    if fresh_scale is not scale and linear.scale.data_ptr() != scale.data_ptr():
        linear.scale.copy_(fresh_scale.reshape(n))
        torch.cuda.current_stream(weight.device).synchronize()
    layer._fi_wq = linear, kind, max_m, scale
    _ready(path, kind, n, k, plan)


def apply(layer, binding, x, bias, batch_invariant):
    linear, kind, limit, scale = binding
    if getattr(layer, "weight", None) is not linear.weight or getattr(layer, "weight_scale", None) is not scale:
        reason = "binding tensor identity"
    elif kind == "qsa_index" and not qsa_enabled_for(getattr(layer, "prefix", "")):
        reason = "FI_K32_QSA"
    elif batch_invariant:
        reason = "VLLM_BATCH_INVARIANT"
    elif bias is not None:
        reason = "bias"
    else:
        view, reason = linear.input_view(x, limit)
        if reason is None:
            _dispatched(kind, view.shape[0])
            return linear(view).view(*x.shape[:-1], linear.n)
    _fallback(kind, linear.n, linear.k, reason)
    return None
