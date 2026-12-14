#!/usr/bin/env python3
"""Patch the CUDA Qwen4 target in vLLM 0.35.0rc1.dev647 (32f238dfd)."""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer Qwen4 DFlash2 patch (32f238dfd)"
CONFIG = "model_executor/models/config.py"
MODEL = "models/qwen4_exp/nvidia/model.py"

# DFlash2 uses the existing DFlash loader for embedding and LM-head sharing.
# eagle3_utils.get_eagle3_aux_layers_from_config already applies the +1. For
# RadixArk/Qwen4-35B-A3B-Dflash2 the resulting indices are 20, 24, 28, 32, 36.
# UNVERIFIED on GPU: checkpoint startup, acceptance, graph replay and parity.
EDITS = {
    MODEL: (
        (
            "import EagleModelMixin and SupportsEagle3",
            "from vllm.model_executor.models.interfaces import (\n"
            "    HasInnerState,\n"
            "    IsHybrid,\n"
            "    MambaStateShapes,\n"
            "    MixtureOfExperts,\n"
            "    MultiModalEmbeddings,\n"
            "    SupportsHCSP,",
            "from vllm.model_executor.models.interfaces import (\n"
            "    EagleModelMixin,\n"
            "    HasInnerState,\n"
            "    IsHybrid,\n"
            "    MambaStateShapes,\n"
            "    MixtureOfExperts,\n"
            "    MultiModalEmbeddings,\n"
            "    SupportsEagle3,\n"
            "    SupportsHCSP,",
        ),
        (
            "expose SupportsEagle3 on Qwen4ExpForCausalLM",
            "class Qwen4ExpForCausalLM(\n    nn.Module,\n    HasInnerState,",
            "class Qwen4ExpForCausalLM(\n    nn.Module,\n"
            "    SupportsEagle3,\n    HasInnerState,",
        ),
        (
            "make Qwen4ExpModel discoverable by the EAGLE3 setter",
            "class Qwen4ExpModel(nn.Module):\n",
            f"{MARKER}\n"
            "# Mirror LlamaModel (model_executor/models/llama.py): return the\n"
            "# primary hidden states plus an ordered list of requested taps.\n"
            "# Keep the mixin's default PP restriction: Qwen4 has no aux relay.\n"
            "class Qwen4ExpModel(nn.Module, EagleModelMixin):\n",
        ),
        (
            "add an optional layer-local capture argument",
            "        ngram_context: torch.Tensor | None,\n"
            "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
            "        ngram_context: torch.Tensor | None,\n"
            "        aux_hidden_states: list[torch.Tensor] | None = None,\n"
            "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        ),
        (
            "clone the HC-mixed attention input after the existing SP gather",
            "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
            '        if self.layer_type == "linear_attention":',
            "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
            "        if aux_hidden_states is not None:\n"
            "            aux_hidden_states.append(block_input.clone())\n"
            '        if self.layer_type == "linear_attention":',
        ),
        (
            "allocate the per-forward tap list",
            "        full_num_tokens = positions.shape[-1]\n"
            "        block_output = None",
            "        full_num_tokens = positions.shape[-1]\n"
            "        aux_hidden_states: list[torch.Tensor] = []\n"
            "        block_output = None",
        ),
        (
            "select taps in layer order using the runner's already-adjusted IDs",
            "                ngram_context=ngram_context,\n"
            "            )\n"
            "            if deepstack_input_embeds is not None",
            "                ngram_context=ngram_context,\n"
            "                # The runner's +1 maps to this layer's attention input.\n"
            "                aux_hidden_states=(\n"
            "                    aux_hidden_states\n"
            "                    if layer_idx in self.aux_hidden_state_layers\n"
            "                    else None\n"
            "                ),\n"
            "            )\n"
            "            if deepstack_input_embeds is not None",
        ),
        (
            "return the ordinary hidden tensor plus taps when collected",
            "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
            "        return sample_hidden_states\n",
            "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
            "        if aux_hidden_states:\n"
            "            return sample_hidden_states, aux_hidden_states\n"
            "        return sample_hidden_states\n",
        ),
        (
            "declare the auxiliary return type on Qwen4ExpModel.forward",
            "        deepstack_input_embeds: IntermediateTensors | None = None,\n"
            "    ) -> torch.Tensor | IntermediateTensors:",
            "        deepstack_input_embeds: IntermediateTensors | None = None,\n"
            "    ) -> (\n"
            "        torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]\n"
            "    ):",
        ),
        (
            "declare the auxiliary return type on Qwen4ExpForCausalLM.forward",
            "    ) -> torch.Tensor | IntermediateTensors:\n"
            "        # Forward kwargs unchanged",
            "    ) -> (\n"
            "        torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]\n"
            "    ):\n"
            "        # Forward kwargs unchanged",
        ),
        (
            "declare the auxiliary return type on Qwen4ExpForConditionalGeneration.forward",
            "        **kwargs: object,\n"
            "    ) -> torch.Tensor | IntermediateTensors:\n"
            "        if intermediate_tensors is not None:",
            "        **kwargs: object,\n"
            "    ) -> (\n"
            "        torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]\n"
            "    ):\n"
            "        if intermediate_tensors is not None:",
        ),
    ),
    CONFIG: (
        (
            "allow dflash in the Qwen4Exp speculative-method guard",
            "        if spec_config is not None and spec_config.method not in {\n"
            '            "mtp",\n'
            '            "ngram",\n'
            '            "ngram_gpu",\n'
            "        }:\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp speculative decoding supports only its native MTP "\n'
            '                "checkpoint and linear n-gram proposers"\n'
            "            )",
            f"        {MARKER}\n"
            "        if spec_config is not None and spec_config.method not in {\n"
            '            "mtp",\n'
            '            "ngram",\n'
            '            "ngram_gpu",\n'
            '            "dflash",\n'
            "        }:\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp speculative decoding supports native MTP, "\n'
            '                "linear n-gram proposers, and DFlash"\n'
            "            )",
        ),
    ),
}


def patched_source(path, source, edits):
    marked = MARKER in source
    if marked and source.count(MARKER) != 1:
        raise ValueError(f"{path}: expected exactly one patch marker")

    # Check every anchor against the original source before applying any edit.
    for description, before, after in edits:
        anchor = after if marked else before
        matches = source.count(anchor)
        if matches != 1:
            state = "patched" if marked else "original"
            raise ValueError(
                f"{path}: {state} anchor for '{description}' matched {matches} "
                f"times (expected 1). Anchor: {anchor!r}"
            )

    if marked:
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
        sys.exit(f"Qwen4 DFlash2 patch failed: {error}")
