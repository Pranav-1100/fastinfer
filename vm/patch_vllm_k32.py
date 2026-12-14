#!/usr/bin/env python3
"""Install opt-in K32 HC and QSA overlays over the pinned vLLM/K30 stack."""
from __future__ import annotations

import argparse
import ast
import fcntl
import importlib.util
import os
from pathlib import Path
import sys

import patch_vllm_k30 as k30

MARKER = "# FI_K32 overlay"
HC = Path("models/qwen4_exp/nvidia/hyperconnection.py")
ONLINE = k30.TARGET.with_name("base.py")
RUNTIME = k30.LOADER.with_name("fi_k32.py")
LOAD = Path("model_executor/model_loader/utils.py")
RELOAD = LOAD.parent / "reload/lifecycle.py"
LEGACY_QSA_TARGET = r"re:.*\.self_attn\.(qkv_proj|o_proj)$"

QSA_HOOK = f'''        if not matches and not ignored and prefix.endswith(".indexer.index_qk_proj"):
            from .fi_k30 import qsa_enabled_for

            if (
                not envs.VLLM_BATCH_INVARIANT
                and qsa_enabled_for(prefix)
                and self.args.targets.get({LEGACY_QSA_TARGET!r}) == "fp8_per_channel"
            ):
                sibling = prefix.removesuffix(".indexer.index_qk_proj") + ".qkv_proj"
                if (
                    _find_matching_targets(
                        sibling, self.args.targets, fused_mapping=self.packed_modules_mapping
                    ) == [{LEGACY_QSA_TARGET!r}]
                    and not should_ignore_layer(
                        sibling, ignore=self.ignored_layers,
                        fused_mapping=self.packed_modules_mapping, use_fnmatch=True,
                    )
                ):
                    matches = [{LEGACY_QSA_TARGET!r}]
'''

HC_WRAPPERS = '''    def mix(self, hidden_states):
        if (
            _fi_k32_os.environ.get("FI_K32_HC") == "1"
            and not envs.VLLM_BATCH_INVARIANT
            and not torch.compiler.is_compiling()
        ):
            from vllm.model_executor.layers.quantization.online.fi_k32 import try_mix

            result = try_mix(self, hidden_states)
            if result is not None:
                return result
        return self._fi_k32_previous_mix(hidden_states)

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if (
            _fi_k32_os.environ.get("FI_K32_HC") == "1"
            and not envs.VLLM_BATCH_INVARIANT
            and not torch.compiler.is_compiling()
        ):
            from vllm.model_executor.layers.quantization.online.fi_k32 import try_mix

            result = try_mix(self, hidden_states, prev_block_output, prev_injection, combine=True)
            if result is not None:
                return result
        return self._fi_k32_previous_combine_and_mix(hidden_states, prev_block_output, prev_injection)

'''


def replace(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"expected one K32 anchor {anchor!r}")
    return source.replace(anchor, replacement, 1)


def init_hook(indent):
    return (
        f'{indent}import os as _fi_k32_os\n\n'
        f'{indent}if _fi_k32_os.environ.get("FI_K32_HC") == "1":\n'
        f'{indent}    from vllm.model_executor.layers.quantization.online.fi_k32 import prepare_model\n\n'
        f'{indent}    prepare_model(model)\n'
    )


def transform(path, source):
    if MARKER in source.splitlines():
        return source
    if path == HC:
        tree = ast.parse(source)
        cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GatedResidual")
        methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
        lines = source.splitlines(keepends=True)
        for name, stock_call in (("mix", "grouped_gemma_rmsnorm"), ("combine_and_mix", "hc_combine_norm")):
            method = methods[name]
            if method.decorator_list or stock_call not in ast.get_source_segment(source, method):
                raise ValueError(f"unexpected GatedResidual.{name}")
            i = method.lineno - 1
            lines[i] = replace(lines[i], f"    def {name}(", f"    def _fi_k32_previous_{name}(")
        lines[methods["mix"].lineno - 1] = HC_WRAPPERS + lines[methods["mix"].lineno - 1]
        lines[cls.lineno - 1] = "import os as _fi_k32_os\n\n\n" + lines[cls.lineno - 1]
        source = "".join(lines)
    elif path == ONLINE:
        anchor = "        if ignored or not matches:\n"
        source = replace(source, anchor, QSA_HOOK + anchor)
    elif path == k30.TARGET:
        if k30.MARKER not in source.splitlines():
            raise ValueError("K32 requires the K30 online FP8 overlay")
        helper = '''def _fi_k32_k30_enabled(layer):
    if _fi_k30_enabled():
        return True
    if _fi_k30_os.environ.get("FI_K32_QSA") == "1":
        from .fi_k30 import qsa_enabled_for

        return qsa_enabled_for(getattr(layer, "prefix", ""))
    return False


'''
        anchor = f"class {k30.CLASS}("
        source = replace(source, anchor, helper + anchor)
        source = replace(source, "        if _fi_k30_enabled():\n",
                         "        if _fi_k32_k30_enabled(layer):\n")
        source = replace(source, "binding is not None and _fi_k30_enabled()",
                         "binding is not None and _fi_k32_k30_enabled(layer)")
    elif path == LOAD:
        anchor = "    finalize_model_weights(model, target_device)\n"
        source = replace(source, anchor, anchor + "\n" + init_hook("    "))
    elif path == RELOAD:
        anchor = "        finalize_layerwise_reload(model, model_config)\n"
        source = replace(source, anchor, anchor + "\n" + init_hook("        "))
    else:
        raise ValueError(path)
    return source.rstrip() + "\n\n" + MARKER + "\n"


def install(root, check=False):
    here = Path(__file__).resolve().parent
    paths = (here / "engine/kernels/fi_k32.py", here.parent / "engine/kernels/fi_k32.py", here / "fi_k32.py")
    runtime = next((path.read_text() for path in paths if path.is_file()), None)
    if runtime is None:
        raise ValueError("ship engine/kernels/fi_k32.py alongside the K32 installer")
    changes = {}
    for path in (HC, ONLINE, LOAD, RELOAD, k30.TARGET):
        contents = (root / path).read_text()
        base = k30.transform(contents) if path == k30.TARGET else contents
        updated = transform(path, base)
        compile(updated, str(path), "exec")
        if updated != contents:
            changes[root / path] = updated
    installed_runtime = root / RUNTIME
    if installed_runtime.exists() and installed_runtime.read_text() != runtime:
        raise ValueError("inconsistent K32 runtime installation")
    compile(runtime, str(RUNTIME), "exec")
    if not installed_runtime.exists():
        changes = {installed_runtime: runtime, **changes}
    k30.install(root, check)
    if check:
        print(f"FI_K32 anchors OK in {root}")
        return
    staged, backups, applied = {}, {}, []
    try:
        for path, contents in changes.items():
            staged[path] = k30.stage(path, contents)
            if path.exists():
                backups[path] = k30.stage(path, path.read_text())
        for path, temp in staged.items():
            os.replace(temp, path)
            applied.append(path)
    except OSError:
        for path in reversed(applied):
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink()
        raise
    finally:
        for temp in (*staged.values(), *backups.values()):
            temp.unlink(missing_ok=True)
    print(f"{'Patched' if changes else 'Already patched'} {root} with FI_K32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, help="vLLM package directory")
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
        sys.exit(f"FI_K32 patch failed: {exc}")
