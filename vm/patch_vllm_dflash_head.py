#!/usr/bin/env python3
"""Enable drafter-only LM-head quantization in vLLM 0.35.0rc1.dev647 (32f238dfd)."""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer DFlash draft LM-head quantization (32f238dfd)"
CONFIG = "v1/worker/gpu/spec_decode/dflash/config.py"
LOADER = "v1/worker/gpu/spec_decode/dflash/utils.py"

EDITS = {
    CONFIG: (
        (
            "import the EAGLE/MTP head dtype check",
            "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config\n",
            "from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
            "    check_draft_lm_head_quantization,\n"
            "    wrap_eagle_hf_config,\n"
            ")\n",
        ),
        (
            "allow draft_lm_head_quantization for DFlash and DFlash2",
            "    uses_target_hidden_states = True\n"
            "    parallel_drafting = True\n",
            f"    {MARKER}\n"
            "    supported_options = DraftModelSpeculatorConfig.supported_options | {\n"
            '        "draft_lm_head_quantization",\n'
            "    }\n"
            "    uses_target_hidden_states = True\n"
            "    parallel_drafting = True\n",
        ),
        (
            "validate the opt-in head quantization",
            "    @classmethod\n"
            '    def supports_draft_eplb(cls, draft_model_config: "ModelConfig") -> bool:\n',
            "    @classmethod\n"
            '    def apply_options(cls, spec: "SpeculativeConfig") -> None:\n'
            "        if spec.draft_lm_head_quantization is None:\n"
            "            return\n"
            "        from vllm.v1.worker.gpu.spec_decode.dflash2.config import (\n"
            "            DFlash2SpeculatorConfig,\n"
            "        )\n"
            "\n"
            "        if cls not in (DFlashSpeculatorConfig, DFlash2SpeculatorConfig):\n"
            "            raise ValueError(\n"
            '                "draft_lm_head_quantization is not supported with speculative "\n'
            '                f"method {spec.custom_method or spec.method!r}."\n'
            "            )\n"
            "        check_draft_lm_head_quantization(spec)\n"
            "\n"
            "    @classmethod\n"
            '    def supports_draft_eplb(cls, draft_model_config: "ModelConfig") -> bool:\n',
        ),
    ),
    LOADER: (
        (
            "import the EAGLE/MTP head-sharing helper",
            "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n"
            "    _should_share,\n"
            "    get_target_lm_head,\n"
            "    maybe_share_target_embed,\n"
            ")\n",
            "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n"
            "    get_target_lm_head,\n"
            "    maybe_share_target_embed,\n"
            "    share_target_lm_head,\n"
            ")\n",
        ),
        (
            "install a private quantized draft head when requested",
            "    target_lm_head = get_target_lm_head(target_model, target_language_model)\n"
            '    draft_lm_head = getattr(dflash_model, "lm_head", None)\n'
            "    if (\n"
            "        target_lm_head is not None\n"
            '        and not getattr(dflash_model.config, "has_own_lm_head", False)\n'
            "        and _should_share(\n"
            '            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head\n'
            "        )\n"
            "    ):\n"
            "        if draft_lm_head is not None:\n"
            "            del dflash_model.lm_head\n"
            "        dflash_model.lm_head = target_lm_head\n",
            f"    {MARKER}\n"
            "    share_target_lm_head(\n"
            "        dflash_model,\n"
            "        get_target_lm_head(target_model, target_language_model),\n"
            "        speculative_config.draft_lm_head_quantization,\n"
            '        can_share=not getattr(dflash_model.config, "has_own_lm_head", False),\n'
            "    )\n",
        ),
    ),
}


def patched_source(path, source, edits):
    marker_count = source.count(MARKER)
    if marker_count > 1:
        raise ValueError(f"{path}: expected exactly one patch marker")
    for description, before, after in edits:
        anchor = after if marker_count else before
        matches = source.count(anchor)
        if matches != 1:
            state = "patched" if marker_count else "original"
            raise ValueError(
                f"{path}: {state} anchor for '{description}' matched {matches} "
                f"times (expected 1). Anchor: {anchor!r}"
            )
    if marker_count:
        return source
    for _, before, after in edits:
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    return source


def replace_source(path, content):
    """Write through a sibling temp file to avoid truncating live source."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
            stream.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def main():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found. Run with the VM venv's Python.")
    package = Path(next(iter(spec.submodule_search_locations))).resolve()

    pending = []
    for relative_path, edits in EDITS.items():
        path = package / relative_path
        original = path.read_bytes()
        updated = patched_source(path, original.decode("utf-8"), edits).encode("utf-8")
        if updated != original:
            pending.append((path, original, updated, edits))

    applied = []
    try:
        for path, original, updated, _ in pending:
            replace_source(path, updated)
            applied.append((path, original))
    except OSError:
        for path, original in reversed(applied):
            try:
                replace_source(path, original)
            except OSError as error:
                print(f"Rollback failed for {path}: {error}", file=sys.stderr)
        raise

    if not pending:
        print(f"Already patched: {package}. No files changed.")
    for path, _, _, edits in pending:
        for description, _, _ in edits:
            print(f"Patched {path}: {description}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"DFlash draft LM-head patch failed: {error}")
