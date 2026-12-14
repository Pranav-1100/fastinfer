#!/usr/bin/env python3
"""Install the opt-in K31 NVFP4 MoE decode path into the pinned vLLM ModelOpt NVFP4 MoE method.

Target: vllm/model_executor/layers/quantization/modelopt.py, class ModelOptNvFp4FusedMoE.
  process_weights_after_loading -> optional raw-source capture (FI_K31_KEEP_SOURCE=1), then stock.
  _build_moe_kernel             -> snapshot the converted tensors, stock build, bind K31 (layer._fi_k31).
  apply                         -> K31 for 1 <= M <= FI_K31_MAX_M when eligible, stock otherwise.
Runtime module: vllm/model_executor/layers/quantization/fi_k31.py (copied from engine/kernels/fi_k31.py).

Env (read at load and per call): FI_K31=1 enables; FI_K31_CUBIN=<path> (default: fi_moe_k31_sm120a.cubin
beside the installed fi_k31.py; `--cubin <path>` or `vm/test_k31.py --gpu` puts it there); FI_K31_MAX_M
(default 8, <= 64); FI_K31_KEEP_SOURCE=1 keeps a raw copy for backends that repack or release the weights.
No other vm/patch_vllm_*.py touches modelopt.py. Idempotent; --check validates anchors only. A marked
modelopt.py must still hold all three wrapper/stock pairs; a stale fi_k31.py loader is upgraded in place.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile

TARGET = Path("model_executor/layers/quantization/modelopt.py")
LOADER = TARGET.with_name("fi_k31.py")
MARKER = "# FI_K31 NVFP4 MoE overlay"
CLASS = "ModelOptNvFp4FusedMoE"
METHODS = {
    "process_weights_after_loading": (["self", "layer"], "convert_to_nvfp4_moe_kernel_format("),
    "_build_moe_kernel": (["self", "layer"], "self.moe_kernel.fused_experts.process_weights_after_loading(layer)"),
    "apply": (["self", "layer", "x", "topk_weights", "topk_ids", "shared_experts", "shared_experts_input"],
              "self.moe_kernel.apply("),
}

HOOKS = '''    def process_weights_after_loading(self, layer) -> None:
        if _fi_k31_enabled():
            from .fi_k31 import capture_source

            capture_source(self, layer)
        self._fi_k31_stock_process_weights_after_loading(layer)

    def _build_moe_kernel(self, layer) -> None:
        snapshot = None
        if _fi_k31_enabled():
            from .fi_k31 import before_build

            snapshot = before_build(self, layer)
        self._fi_k31_stock__build_moe_kernel(layer)
        if snapshot is not None:
            from .fi_k31 import prepare

            prepare(self, layer, snapshot)
        elif getattr(layer, "_fi_k31", None) is not None:
            from .fi_k31 import retire

            retire(layer, "FI_K31 disabled on rebuild")

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
    ):
        binding = getattr(layer, "_fi_k31", None)
        if binding is not None and _fi_k31_enabled() and not torch.compiler.is_compiling():
            from .fi_k31 import apply as _fi_k31_apply

            result = _fi_k31_apply(self, layer, binding, x, topk_weights, topk_ids, shared_experts)
            if result is not None:
                return result
        return self._fi_k31_stock_apply(
            layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        )

'''

# Round-1 hooks (cleared the binding instead of retiring it); migrated in place on reinstall.
LEGACY_HOOKS = ('    def process_weights_after_loading(self, layer) -> None:\n        if _fi_k31_enabled():\n            from .fi_k31 import capture_source\n\n            capture_source(self, layer)\n        self._fi_k31_stock_process_weights_after_loading(layer)\n\n    def _build_moe_kernel(self, layer) -> None:\n        snapshot = None\n        if _fi_k31_enabled():\n            from .fi_k31 import before_build\n\n            snapshot = before_build(self, layer)\n        self._fi_k31_stock__build_moe_kernel(layer)\n        if snapshot is not None:\n            from .fi_k31 import prepare\n\n            prepare(self, layer, snapshot)\n        elif hasattr(layer, "_fi_k31"):\n            layer._fi_k31 = None\n\n    def apply(\n        self,\n        layer,\n        x: torch.Tensor,\n        topk_weights: torch.Tensor,\n        topk_ids: torch.Tensor,\n        shared_experts,\n        shared_experts_input,\n    ):\n        binding = getattr(layer, "_fi_k31", None)\n        if binding is not None and _fi_k31_enabled() and not torch.compiler.is_compiling():\n            from .fi_k31 import apply as _fi_k31_apply\n\n            result = _fi_k31_apply(self, layer, binding, x, topk_weights, topk_ids, shared_experts)\n            if result is not None:\n                return result\n        return self._fi_k31_stock_apply(\n            layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input\n        )\n\n',)

GATE = '''import os as _fi_k31_os


def _fi_k31_enabled():
    return _fi_k31_os.environ.get("FI_K31", "0") == "1"


'''


def transform(source):
    if MARKER in source.splitlines():
        return source
    tree = ast.parse(source)
    (cls,) = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == CLASS)
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    lines = source.splitlines(keepends=True)
    first = None
    for name, (args, anchor) in METHODS.items():
        method = methods.get(name)
        if method is None:
            raise ValueError(f"{CLASS}.{name} not found")
        if [arg.arg for arg in method.args.args] != args:
            raise ValueError(f"unexpected {CLASS}.{name} signature")
        if anchor not in ast.get_source_segment(source, method):
            raise ValueError(f"missing stock anchor in {CLASS}.{name}: {anchor}")
        if method.decorator_list:
            raise ValueError(f"unexpected decorator on {CLASS}.{name}")
        i = method.lineno - 1
        head = f"    def {name}("
        if not lines[i].startswith(head):
            raise ValueError(f"unexpected source line for {CLASS}.{name}")
        lines[i] = lines[i].replace(head, f"    def _fi_k31_stock_{name}(", 1)
        first = i if first is None else min(first, i)
    lines[first] = HOOKS + lines[first]
    lines[cls.lineno - 1 - len(cls.decorator_list)] = GATE + lines[cls.lineno - 1 - len(cls.decorator_list)]
    updated = "".join(lines).rstrip() + "\n\n" + MARKER + "\n"
    compile(updated, str(TARGET), "exec")
    return updated


def overlay_problems(source):
    """Reasons a marked modelopt.py is not a complete K31 overlay (empty list when it is)."""
    problems = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax: {exc}"]
    if not any(isinstance(n, ast.FunctionDef) and n.name == "_fi_k31_enabled" for n in tree.body):
        problems.append("module gate _fi_k31_enabled missing")
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == CLASS]
    if len(classes) != 1:
        return problems + [f"{CLASS} missing"]
    methods = {}
    for node in classes[0].body:
        if isinstance(node, ast.FunctionDef):
            methods.setdefault(node.name, []).append(node)
    if HOOKS not in source:
        problems.append("K31 hooks differ from this installer's (edited or unknown version)")
    for name in METHODS:
        stock = f"_fi_k31_stock_{name}"
        if len(methods.get(name, [])) != 1 or len(methods.get(stock, [])) != 1:
            problems.append(f"{name}/{stock} pair incomplete")
            continue
        calls = {getattr(c.func, "attr", None) for c in ast.walk(methods[name][0]) if isinstance(c, ast.Call)}
        if stock not in calls:
            problems.append(f"{name} wrapper does not call {stock}")
    return problems


def loader_source():
    here = Path(__file__).resolve().parent
    for path in (here.parent / "engine/kernels/fi_k31.py", here / "fi_k31.py"):
        if path.is_file():
            return path.read_text()
    raise ValueError("ship engine/kernels/fi_k31.py alongside the K31 installer")


def stage(path, source):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.k31-", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(source)
    staged = Path(name)
    staged.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    return staged


def install_cubin(root, cubin):
    """Copy a built cubin beside the installed loader (the server's default FI_K31_CUBIN)."""
    cubin = Path(cubin)
    if not cubin.is_file():
        raise ValueError(f"cubin {cubin} not found")
    dest = (root / LOADER).with_name("fi_moe_k31_sm120a.cubin")
    # The .json sidecar (sha256, spill-free NTs) goes first so the loader never pairs a new cubin with
    # stale metadata; it is keyed by sha256 anyway.
    pairs = [(cubin.with_suffix(".json"), dest.with_suffix(".json"))] if cubin.with_suffix(".json").is_file() else []
    for src, dst in pairs + [(cubin, dest)]:
        fd, name = tempfile.mkstemp(prefix=".fi_moe_k31.", dir=dest.parent)
        os.close(fd)
        staged = Path(name)
        try:
            shutil.copyfile(src, staged)
            os.replace(staged, dst)
        finally:
            staged.unlink(missing_ok=True)
    print(f"Installed FI_K31 cubin {dest}")
    return dest


def install(root, check=False):
    target, loader = root / TARGET, root / LOADER
    source = target.read_text()
    runtime = loader_source()
    if MARKER in source.splitlines() and HOOKS not in source:
        for legacy in LEGACY_HOOKS:
            if legacy in source and source.count(legacy) == 1:
                migrated = source.replace(legacy, HOOKS)
                compile(migrated, str(TARGET), "exec")
                if not check:
                    staged = stage(target, migrated)
                    try:
                        os.replace(staged, target)
                    finally:
                        staged.unlink(missing_ok=True)
                    print(f"Migrated older FI_K31 hooks in {target}")
                source = migrated
                break
    if MARKER in source.splitlines() or loader.exists():
        problems = overlay_problems(source) if MARKER in source.splitlines() else ["marker missing"]
        if problems or not loader.is_file():
            raise ValueError("inconsistent K31 installation: " + "; ".join(problems or ["loader missing"]))
        if loader.read_text() != runtime:
            compile(runtime, str(loader), "exec")
            if check:
                print(f"FI_K31 overlay OK in {target}; loader {loader} is stale (would upgrade)")
                return
            staged = stage(loader, runtime)
            try:
                os.replace(staged, loader)
            finally:
                staged.unlink(missing_ok=True)
            print(f"Already patched {target} with FI_K31; upgraded loader {loader}")
            return
        print(f"Already patched {target} with FI_K31")
        return
    updated = transform(source)
    compile(runtime, str(loader), "exec")
    if check:
        print(f"FI_K31 anchors OK in {target}")
        return
    staged = []
    try:
        for path, contents in ((loader, runtime), (target, updated)):
            staged.append(stage(path, contents))
        os.replace(staged[0], loader)
        try:
            os.replace(staged[1], target)
        except BaseException:
            loader.unlink()
            raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
    print(f"Patched {target} with FI_K31")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate anchors without editing")
    parser.add_argument("--root", type=Path, help="path to the vllm package directory")
    parser.add_argument("--cubin", type=Path, help="also install this built cubin beside the loader")
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise ValueError("vLLM package not found")
        root = Path(spec.origin).resolve().parent
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root, args.check)
        if args.cubin is not None and not args.check:
            install_cubin(root, args.cubin)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        sys.exit(f"FI_K31 patch failed: {exc}")
