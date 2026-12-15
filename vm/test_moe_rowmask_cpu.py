#!/usr/bin/env python3
"""Check the row-mask overlay using a clean archive of the pinned vLLM tree."""

from pathlib import Path
import py_compile
import tempfile

import patch_vllm_moe_rowmask as rowmask
from test_run36_patches_cpu import VM, archive, full_stack_test, run_patch, snapshot


def check_refusal(root, name, anchor):
    path = root / "vllm" / name
    original = path.read_text()
    assert original.count(anchor) == 1
    path.write_text(original.replace(anchor, "# changed anchor\n", 1))
    try:
        broken = snapshot(root / "vllm")
        run_patch(Path(rowmask.__file__), root, failure=True)
        assert snapshot(root / "vllm") == broken
    finally:
        path.write_text(original)


def test_archive_overlay():
    with tempfile.TemporaryDirectory(prefix="moe-rowmask-archive-") as directory:
        root = Path(directory)
        archive(root)
        package = root / "vllm"
        script = Path(rowmask.__file__).resolve()
        pristine = snapshot(package)
        run_patch(script, root, failure=True)
        assert snapshot(package) == pristine

        for overlay in sorted(VM.glob("patch_vllm_dflash*.py")):
            assert overlay.name < script.name
            run_patch(overlay, root)

        before = snapshot(package)
        for name, edits in rowmask.EDITS.items():
            for anchor, _ in edits:
                check_refusal(root, name, anchor)
        assert snapshot(package) == before

        run_patch(script, root)
        installed = snapshot(package)
        changed = {path for path in installed if before.get(path) != installed[path]}
        assert changed == {*rowmask.EDITS, rowmask.RUNTIME}
        assert "Already patched" in run_patch(script, root)
        assert snapshot(package) == installed

        for name in changed:
            py_compile.compile(
                str(package / name), cfile=str(root / "check.pyc"), doraise=True
            )
        for name, edits in rowmask.EDITS.items():
            for _, anchor in edits:
                check_refusal(root, name, anchor)
        check_refusal(root, rowmask.RUNTIME, rowmask.MARKER)
        assert snapshot(package) == installed
        print(
            "CPU: pinned archive, dependency, anchors, idempotence and bytecode passed"
        )


def test_full_stack_reapply():
    with tempfile.TemporaryDirectory(prefix="moe-rowmask-full-") as directory:
        full_stack_test(Path(directory))


if __name__ == "__main__":
    test_archive_overlay()
    test_full_stack_reapply()
