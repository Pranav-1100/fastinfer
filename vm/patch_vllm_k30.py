#!/usr/bin/env python3
"""Install the opt-in K30 path in the pinned vLLM online PTPC FP8 method."""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

TARGET = Path("model_executor/layers/quantization/online/fp8.py")
LOADER = TARGET.with_name("fi_k30.py")
MARKER = "# FI_K30 online PTPC overlay"
LEGACY_LOADER_SHA256 = "8d2f2cb2e371a905559886535f9b1d0f32125c633ab087d6b2d898f3269bbd90"
CLASS = "Fp8PtpcOnlineLinearMethod"
_LOAD = "process_weights_after_loading"
_APPLY = "apply"

HOOKS = '''    def process_weights_after_loading(self, layer: Module) -> None:
        self._fi_k30_stock_process_weights_after_loading(layer)
        if _fi_k30_enabled():
            from .fi_k30 import prepare

            prepare(self, layer, envs.VLLM_BATCH_INVARIANT, CutlassFp8LinearKernel)
        elif hasattr(layer, "_fi_wq"):
            layer._fi_wq = None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        binding = getattr(layer, "_fi_wq", None)
        if binding is not None and _fi_k30_enabled() and not torch.compiler.is_compiling():
            from .fi_k30 import apply

            result = apply(layer, binding, x, bias, envs.VLLM_BATCH_INVARIANT)
            if result is not None:
                return result
        return self._fi_k30_stock_apply(layer, x, bias)

'''

GATE = '''import os as _fi_k30_os


def _fi_k30_enabled():
    return _fi_k30_os.environ.get(
        "FI_K30", _fi_k30_os.environ.get("FI_WQ_SKINNY", "0")
    ) == "1"


'''


def transform(source):
    if MARKER in source.splitlines():
        return source
    tree = ast.parse(source)
    (cls,) = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == CLASS)
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    load, apply = methods[_LOAD], methods[_APPLY]
    if ([arg.arg for arg in load.args.args] != ["self", "layer"] or
            [arg.arg for arg in apply.args.args] != ["self", "layer", "x", "bias"]):
        raise ValueError("unexpected online PTPC signatures")
    if ("_fp8_quant_per_channel" not in ast.get_source_segment(source, load) or
            "self.fp8_linear.apply_weights(layer, x, bias)" not in ast.get_source_segment(source, apply)):
        raise ValueError("missing stock PTPC quantization and apply anchors")
    lines = source.splitlines(keepends=True)
    for method in (load, apply):
        if method.decorator_list:
            raise ValueError(f"unexpected decorator on {method.name}")
        i = method.lineno - 1
        anchor = f"    def {method.name}("
        if not lines[i].startswith(anchor):
            raise ValueError(f"unexpected source line for {method.name}")
        lines[i] = lines[i].replace(anchor, f"    def _fi_k30_stock_{method.name}(", 1)
    lines[load.lineno - 1] = HOOKS + lines[load.lineno - 1]
    # Leave the existing import order and any future imports intact.
    lines[cls.lineno - 1] = GATE + lines[cls.lineno - 1]
    updated = "".join(lines).rstrip() + "\n\n" + MARKER + "\n"
    compile(updated, str(TARGET), "exec")
    return updated


def loader_source():
    here = Path(__file__).resolve().parent
    for path in (here.parent / "engine/kernels/fi_k30.py", here / "fi_k30.py"):
        if path.is_file():
            return path.read_text()
    raise ValueError("ship engine/kernels/fi_k30.py alongside the K30 installer")


def stage(path, source):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.k30-", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(source)
    staged = Path(name)
    staged.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    return staged


def install(root, check=False):
    target, loader = root / TARGET, root / LOADER
    source = target.read_text()
    runtime = loader_source()
    if MARKER in source.splitlines() or loader.exists():
        if MARKER not in source.splitlines() or not loader.is_file():
            raise ValueError("inconsistent K30 installation")
        installed = loader.read_bytes()
        if installed == runtime.encode():
            print(f"Already patched {target} with FI_K30")
            return
        if hashlib.sha256(installed).hexdigest() != LEGACY_LOADER_SHA256:
            raise ValueError("inconsistent K30 installation")
        compile(runtime, str(loader), "exec")
        if check:
            print(f"FI_K30 loader upgrade available in {loader}")
            return
        staged = stage(loader, runtime)
        try:
            staged.replace(loader)
        finally:
            staged.unlink(missing_ok=True)
        print(f"Upgraded K30 loader in {loader}")
        return
    updated = transform(source)
    compile(runtime, str(loader), "exec")
    if check:
        print(f"FI_K30 anchors OK in {target}")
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
    print(f"Patched {target} with FI_K30")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate anchors without editing")
    parser.add_argument("--root", type=Path, help="path to the vllm package directory")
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
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        sys.exit(f"FI_K30 patch failed: {exc}")
