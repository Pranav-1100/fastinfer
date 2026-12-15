#!/usr/bin/env python3
"""CPU-only source patch tests against an archived vLLM 32f238dfd7."""

import ast
from dataclasses import dataclass, replace
import hashlib
from math import prod
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import SkipTest
from unittest.mock import patch as mock_patch

import patch_vllm_dflash_ctxkv as ctxkv
import patch_vllm_hc_triton120 as hc
import patch_vllm_moe_align1cta as moe

ROOT = Path(__file__).resolve().parents[1]
VM = ROOT / "vm"
PIN = "32f238dfd7"
PATCHES = {
    hc: {hc.TARGET: hc.ANCHOR},
    moe: {str(moe.TARGET): moe.CALL},
    ctxkv: {name: edits[0][0] for name, edits in ctxkv.EDITS.items()},
}


def archive(destination):
    if not (ROOT / "ref_repos/vllm").is_dir():
        raise SkipTest("requires the pinned vLLM source checkout at ref_repos/vllm")
    with subprocess.Popen(
        ["git", "-C", str(ROOT / "ref_repos/vllm"), "archive", PIN, "vllm/"],
        stdout=subprocess.PIPE,
    ) as git:
        subprocess.run(
            ["tar", "-x", "-C", str(destination)], stdin=git.stdout, check=True
        )
        assert git.wait() == 0


def run_patch(script, tree, *, failure=False):
    result = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    if failure:
        assert result.returncode != 0 and "anchor mismatch" in result.stderr, result
    else:
        assert result.returncode == 0, result
        print(result.stdout.strip(), flush=True)
    return result.stdout


def snapshot(tree):
    return {
        path.relative_to(tree): hashlib.sha256(path.read_bytes()).digest()
        for path in tree.rglob("*.py")
    }


def check_hc_dispatch(path):
    module = ast.parse(path.read_text())
    cls = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "GatedResidual"
    )
    function = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_up_gate_mix"
    )
    environ = {}
    platform = SimpleNamespace(
        is_device_capability_family=lambda arch: arch == 120,
        is_device_capability=lambda arch: False,
    )

    class Linear:
        weight = object()

        def __call__(self, lowrank):
            return lowrank

    namespace = {
        "torch": SimpleNamespace(Tensor=object),
        "ReplicatedLinear": Linear,
        "_fi_hc_os": SimpleNamespace(environ=environ),
        "_fi_hc_audit_pending": True,
        "current_platform": platform,
        "hc_up_gate_mix_triton": lambda *_: "triton",
        "hc_gate_mix": lambda *_: "stock",
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    up_gate = namespace[function.name]
    model = SimpleNamespace(
        input_mix_weight_up=Linear(),
        hc_count=4,
        _use_hc_up_gate_mix_small_m=False,
        _use_hc_up_gate_mix_triton=True,
    )
    assert up_gate(model, None, SimpleNamespace(shape=(33,))) == "stock"
    environ["FI_HC_TRITON120"] = "1"
    assert up_gate(model, None, SimpleNamespace(shape=(32,))) == "stock"
    with mock_patch("builtins.print") as audit:
        for _ in range(2):
            assert up_gate(model, None, SimpleNamespace(shape=(33,))) == "triton"
        audit.assert_called_once_with("FI_HC_TRITON120 dispatched", flush=True)
    model._use_hc_up_gate_mix_triton = False  # value derived when batch-invariant
    assert up_gate(model, None, SimpleNamespace(shape=(33,))) == "stock"
    model._use_hc_up_gate_mix_triton = True

    class Lora:
        weight = object()

        def __call__(self, lowrank):
            return lowrank

    model.input_mix_weight_up = Lora()
    assert up_gate(model, None, SimpleNamespace(shape=(33,))) == "stock"
    print("CPU: HC gating passed for environment, M=32/33, BI support flag and LoRA")


def check_moe_dispatch(path):
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "moe_align_block_size"
        and not node.decorator_list
    )
    calls = []
    environ = {"FI_MOE_ALIGN1CTA": "1"}
    torch = SimpleNamespace(
        Tensor=object,
        version=SimpleNamespace(cuda="12.9"),
        int32="int32",
        int64="int64",
        empty=lambda *args, **kwargs: object(),
    )
    namespace = {
        "__package__": "fi_test_moe",
        "_fi_moe_os": SimpleNamespace(environ=environ),
        "_fi_moe_audit_pending": True,
        "torch": torch,
        "triton": SimpleNamespace(cdiv=lambda n, block: (n + block - 1) // block),
        "ops": SimpleNamespace(moe_align_block_size=lambda *_: calls.append("stock")),
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )

    def check(
        expected, shape=(8, 8), block=8, experts=256, *,
        is_cuda=True, contiguous=True, dtype="int32", **kwargs,
    ):
        ids = SimpleNamespace(
            shape=shape,
            device="cuda" if is_cuda else "cpu",
            is_cuda=is_cuda,
            is_contiguous=lambda: contiguous,
            dtype=dtype,
            dim=lambda: len(shape),
            numel=lambda: prod(shape),
        )
        namespace[function.name](ids, block, experts, **kwargs)
        assert calls == [expected], (shape, block, expected, calls)
        calls.clear()

    kernel = SimpleNamespace(align=lambda *_: calls.append("single CTA"))
    with mock_patch.dict(sys.modules, {"fi_test_moe.fi_moe_align1cta": kernel}):
        with mock_patch("builtins.print") as audit:
            check("stock", (9, 8))
            check("single CTA")
            check("single CTA")
            audit.assert_called_once_with("FI_MOE_ALIGN1CTA dispatched", flush=True)
        for block in (8, 16, 32, 48, 64):
            check("single CTA", (block, 8), block)
            check("stock", (block + 1, 1), block)
        check("stock", (9, 8))
        check("single CTA", (1, 8), dtype="int64", ignore_invalid_experts=True)
        check("stock", (3, 171))
        check("stock", (0, 8))
        check("stock", (8,))
        check("stock", (1, 8, 1))
        check("stock", experts=128)
        check("stock", (1, 8), 65)
        check("stock", expert_map=object(), ignore_invalid_experts=True)
        check("stock", return_scatter_idx=True)
        check("stock", is_cuda=False)
        check("stock", contiguous=False)
        check("stock", dtype="float32")
        torch.version.cuda = None
        check("stock")
        torch.version.cuda = "12.9"
        environ.clear()
        check("stock")
    print("CPU: MoE dispatch passed row and route limits, CUDA input and stock fallbacks")


def check_draft_backend(package):
    """Execute the patched draft config selection without importing vLLM or Torch."""
    path = package / "v1/worker/gpu/spec_decode/dflash/utils.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "load_dflash_model"
    )
    function.body = [
        node for node in function.body if not isinstance(node, ast.ImportFrom)
    ]
    config_index = next(
        i
        for i, node in enumerate(function.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "draft_vllm_config"
    )
    function.body = [
        *function.body[: config_index + 1],
        ast.Return(value=ast.Name(id="draft_vllm_config", ctx=ast.Load())),
    ]

    @dataclass(frozen=True)
    class AttentionConfig:
        backend: str
        use_non_causal: bool = False
        use_trtllm_attention: bool | None = None

    @dataclass(frozen=True)
    class Config:
        attention_config: AttentionConfig
        speculative_config: SimpleNamespace
        cache_config: object = None
        load_config: object = None

    environ = {}
    xqa = {"ok": True}
    platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda arch: arch == 120,
    )
    namespace = {
        "VllmConfig": Config,
        "nn": SimpleNamespace(Module=object),
        "os": SimpleNamespace(environ=environ),
        "current_platform": platform,
        "dflash_has_any_non_causal": lambda hf: hf.non_causal,
        "AttentionBackendEnum": SimpleNamespace(
            TRITON_ATTN="TRITON_ATTN", FLASHINFER="FLASHINFER"
        ),
        "get_draft_load_config": lambda config: config.load_config,
        "supports_trtllm_attention": lambda is_prefill=False: xqa["ok"],
        "replace": replace,
    }
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    load = namespace[function.name]
    hf = SimpleNamespace(non_causal=False)
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf),
        attention_backend="TRITON_ATTN",
        kv_cache_dtype=None,
    )
    target = Config(AttentionConfig("TARGET_BACKEND"), spec)
    assert load(None, target).attention_config.backend == "TRITON_ATTN"
    environ["FI_DFL_CTXKV"] = "1"
    assert load(None, target).attention_config.backend == "FLASHINFER"
    assert target.attention_config.backend == "TARGET_BACKEND"
    # No XQA (batch-invariant, no cubins) or TRTLLM disabled: keep Triton.
    xqa["ok"] = False
    assert load(None, target).attention_config.backend == "TRITON_ATTN"
    xqa["ok"] = True
    no_trtllm = Config(AttentionConfig("TARGET_BACKEND", use_trtllm_attention=False), spec)
    assert load(None, no_trtllm).attention_config.backend == "TRITON_ATTN"
    assert spec.attention_backend == "TRITON_ATTN"
    hf.non_causal = True
    draft = load(None, target)
    assert draft.attention_config == AttentionConfig("TRITON_ATTN", use_non_causal=True)
    hf.non_causal = False
    assert load(None, target).attention_config.backend == "FLASHINFER"
    spec.attention_backend = "FLASH_ATTN"
    assert load(None, target).attention_config.backend == "FLASH_ATTN"
    print("CPU: DFlash draft backend selection passed with target configuration intact")


def pristine_test(root):
    archive(root)
    package = root / "vllm"
    for patch, paths in PATCHES.items():
        script = Path(patch.__file__)
        before = snapshot(package)
        for name, anchor in paths.items():
            path = package / name
            original = path.read_text()
            assert original.count(anchor) == 1
            changed = original.replace(anchor, "# deliberately missing anchor\n", 1)
            path.write_text(changed)
            try:
                broken = snapshot(package)
                run_patch(script, root, failure=True)
                assert snapshot(package) == broken
            finally:
                path.write_text(original)

        run_patch(script, root)
        after = snapshot(package)
        assert before != after
        assert "Already patched" in run_patch(script, root)
        assert snapshot(package) == after
        changed_paths = {name for name in after if before.get(name) != after[name]}
        expected = {Path(name) for name in paths}
        if patch is moe:
            expected.add(moe.KERNEL)
        if patch is ctxkv:
            expected.add(Path(ctxkv.WRITER_PATH))
        assert changed_paths == expected, changed_paths
        for name in sorted(changed_paths):
            py_compile.compile(
                str(package / name), cfile=str(root / "check.pyc"), doraise=True
            )

        # Check that a marked file still rejects drift in its installed anchors.
        name = next(iter(paths))
        path = package / name
        installed = path.read_text()
        anchor = (
            hc.EDIT
            if patch is hc
            else moe.BRANCH
            if patch is moe
            else ctxkv.EDITS[name][0][1]
        )
        assert installed.count(anchor) == 1
        path.write_text(
            installed.replace(anchor, "# deliberately missing installed anchor\n", 1)
        )
        try:
            broken = snapshot(package)
            run_patch(script, root, failure=True)
            assert snapshot(package) == broken
        finally:
            path.write_text(installed)
        if patch is moe:
            path.write_text(installed.replace(moe.PREDICATE, moe.OLD_PREDICATE, 1))
            assert "Patched" in run_patch(script, root)
            assert snapshot(package) == after
        print(
            f"CPU: {script.name} passed changed-set, idempotence, anchor and py_compile checks"
        )

    check_hc_dispatch(package / hc.TARGET)
    check_moe_dispatch(package / moe.TARGET)
    check_draft_backend(package)


def stack_test(root, *, legacy_first=False):
    archive(root)
    package = root / "vllm"
    # Smoke applies sorted names, so ctxkv naturally lands between body and head.
    script = Path(ctxkv.__file__).resolve()
    stack = sorted(VM.glob("patch_vllm_dflash*.py"))
    if legacy_first:
        stack.remove(script)
        stack.append(script)
    for overlay in stack:
        run_patch(overlay, root)
    before = snapshot(package)
    assert "Already patched" in run_patch(script, root)
    assert snapshot(package) == before
    for name in (*ctxkv.EDITS, ctxkv.WRITER_PATH):
        py_compile.compile(
            str(package / name), cfile=str(root / "check.pyc"), doraise=True
        )
    order = "legacy overlays first" if legacy_first else "launcher sort order"
    print(
        f"CPU: DFlash stack with {order}, second ctxkv application and compilation passed"
    )


def full_stack_test(root):
    """Every vm/patch_vllm_*.py in launcher (sorted) order, twice: a reused
    VM re-runs all overlays on an already patched tree."""
    archive(root)
    package = root / "vllm"
    stack = sorted(VM.glob("patch_vllm_*.py"))
    for overlay in stack:
        run_patch(overlay, root)
    before = snapshot(package)
    for overlay in stack:
        run_patch(overlay, root)
    assert snapshot(package) == before
    print(f"CPU: full {len(stack)}-overlay launcher stack re-applied cleanly")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="run36-vllm-pristine-") as directory:
        pristine_test(Path(directory))
    with tempfile.TemporaryDirectory(prefix="run36-vllm-stack-") as directory:
        stack_test(Path(directory))
    with tempfile.TemporaryDirectory(prefix="run36-vllm-legacy-first-") as directory:
        stack_test(Path(directory), legacy_first=True)
    with tempfile.TemporaryDirectory(prefix="run36-vllm-full-") as directory:
        full_stack_test(Path(directory))
