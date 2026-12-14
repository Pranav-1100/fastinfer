#!/usr/bin/env python3
"""Enable the run28 split Qwen4 HC and TP=1 online NVFP4 head on vLLM 32f238dfd."""

import argparse
import importlib.util
from pathlib import Path

from patch_vllm_hc_quant import write_atomic

HC = "models/qwen4_exp/nvidia/hyperconnection.py"
MODEL = "models/qwen4_exp/nvidia/model.py"
MTP = "models/qwen4_exp/nvidia/mtp.py"
NVFP4 = "model_executor/layers/quantization/online/nvfp4.py"
SHARE = "v1/worker/gpu/spec_decode/eagle/utils.py"

MARKER = "# fastinfer: run28 NVFP4 dense (32f238dfd)"

EDITS = {
    HC: [
        ("import torch\n", "import os\n\nimport torch\n"),
        (
            "class GatedResidual(nn.Module):",
            MARKER + '''
FI_SPLIT_HC = os.environ.get("FI_RUN28_SPLIT_HC") == "1"


class GatedResidual(nn.Module):''',
        ),
        (
            '        prefix: str = "",\n    ) -> None:',
            '        prefix: str = "",\n        quant_config=None,\n    ) -> None:',
        ),
        (
            "        # -- vLLM Linear weights ",
            '''        if FI_SPLIT_HC:
            from vllm.model_executor.layers.quantization.online.fp8 import (
                OnlineLinearBase,
            )

            def projection(name, size_k, size_n, quant):
                return ReplicatedLinear(
                    size_k,
                    size_n,
                    bias=False,
                    params_dtype=config.params_dtype,
                    quant_config=quant,
                    prefix=maybe_prefix(prefix, name),
                    return_bias=False,
                )

            self.input_mix_weight_down = projection(
                "input_mix_weight_down", self.hyper_hidden_size,
                self.hc_lowrank, quant_config,
            )
            self.input_mix_weight_up = projection(
                "input_mix_weight_up", self.hc_lowrank,
                self.hyper_hidden_size, quant_config,
            )
            if not all(isinstance(layer.quant_method, OnlineLinearBase) for layer in (
                self.input_mix_weight_down, self.input_mix_weight_up
            )):
                raise ValueError(f"{prefix}: split HC requires online down/up targets")
            if use_combine:
                self.block_inject_weight = projection(
                    "block_inject_weight", self.hyper_hidden_size, self.hc_count, None,
                )
            return

        # -- vLLM Linear weights ''',
        ),
        (
            '        """Down projection + SiLU; also returns injection logits if combined."""\n',
            '''        """Down projection + SiLU; also returns injection logits if combined."""
        if FI_SPLIT_HC:
            lowrank = hc_silu(self.input_mix_weight_down(xn), self.hc_count)
            injection = self.block_inject_weight(xn) if self.use_combine else None
            return lowrank, injection
''',
        ),
        (
            '        """Up projection, sigmoid gate and gated mean over the HC streams."""\n',
            '''        """Up projection, sigmoid gate and gated mean over the HC streams."""
        if FI_SPLIT_HC:
            return hc_gate_mix(xn, self.input_mix_weight_up(lowrank), self.hc_count)
''',
        ),
    ],
    MODEL: [
        (
            "from .hyperconnection import (\n    BlockOutput,",
            "from .hyperconnection import (\n    FI_SPLIT_HC,\n    BlockOutput,",
        ),
        (
            '''_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)''',
            MARKER + '''
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)
if not FI_SPLIT_HC:
    _EXTRA_WEIGHTS_MAPPER |= WeightsMapper(
        orig_to_new_stacked={
            "hyper_connection.input_mix_weight_down.weight": (
                "hyper_connection.input_mix_weight_down_block_inject.weight",
                0,
            ),
            "hyper_connection.block_inject_weight.weight": (
                "hyper_connection.input_mix_weight_down_block_inject.weight",
                1,
            ),
        }
    )''',
        ),
        *[
            (
                f'\n{indent}prefix=maybe_prefix(prefix, "{name}"),',
                f'\n{indent}prefix=maybe_prefix(prefix, "{name}"),'
                f"\n{indent}quant_config=vllm_config.quant_config,",
            )
            for name, indent in [
                ("attn_hyper_connection", " " * 12),
                ("mlp_hyper_connection", " " * 12),
                ("hyper_connection_mixer", " " * 16),
            ]
        ],
        (
            "        if self.model_config.dtype == torch.bfloat16:\n"
            "            # Precompile the fused HC",
            "        if self.model_config.dtype == torch.bfloat16 and not FI_SPLIT_HC:\n"
            "            # Precompile the fused HC",
        ),
    ],
    MTP: [
        (
            '            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),',
            f'            {MARKER}\n'
            '            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),\n'
            "            quant_config=draft_vllm_config.quant_config,",
        ),
    ],
    NVFP4: [
        (
            "import torch\n",
            "import os\n\nimport torch\n",
        ),
        (
            "    activation_quant_key: QuantKey | None = None\n",
            f"    {MARKER}\n"
            '    supports_lm_head = os.environ.get("FI_RUN28_NVFP4_HEAD") == "1"\n'
            "    activation_quant_key: QuantKey | None = None\n",
        ),
        (
            "        if input_size_per_partition % NVFP4_BLOCK_SIZE != 0:",
            '''        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
        )

        if (
            self.supports_lm_head
            and isinstance(layer, ParallelLMHead)
            and (layer.tp_size != 1 or layer.has_bias)
        ):
            raise ValueError("run28 NVFP4 lm_head requires TP=1 and no bias")
        if input_size_per_partition % NVFP4_BLOCK_SIZE != 0:''',
        ),
        (
            "        weight = self.get_weight_for_quantization(layer)\n",
            '''        weight = self.get_weight_for_quantization(layer)
        if os.environ.get("FI_RUN28_DFLASH_FP8_HEAD") == "1":
            from copy import copy

            from vllm.model_executor.layers.quantization.online.lm_head import (
                _quantize_copy,
            )
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead,
                UnquantizedEmbeddingMethod,
            )

            if isinstance(layer, ParallelLMHead):
                # Borrow the loaded BF16 storage until the independent FP8 copy
                # is built. Keep it outside module traversal during target load.
                source = copy(layer)
                source.quant_method = UnquantizedEmbeddingMethod()
                draft_head = _quantize_copy(source, "fp8")
                object.__setattr__(layer, "_fi_run28_draft_head", draft_head)
''',
        ),
    ],
    SHARE: [
        (
            '    if quantization is not None:\n        head = quantized_lm_head_copy',
            f'''    {MARKER}
    ready_fp8 = getattr(target_lm_head, "_fi_run28_draft_head", None)
    if ready_fp8 is not None:
        if quantization != "fp8":
            raise ValueError("run28 DFlash2 FP8 head requires draft_lm_head_quantization=fp8")
        head = ready_fp8
        del target_lm_head._fi_run28_draft_head
    elif quantization is not None:
        head = quantized_lm_head_copy''',
        ),
    ],
}


def patched_source(path, source):
    edits = EDITS[path]
    if MARKER in source:
        for _, replacement in edits:
            if source.count(replacement) != 1:
                raise ValueError(f"{path}: incomplete run28 patch")
        return source
    for original, replacement in edits:
        if source.count(original) != 1:
            raise ValueError(f"{path}: expected exactly one anchor {original!r}")
        source = source.replace(original, replacement, 1)
    compile(source, path, "exec")
    return source


def install(root):
    updates = {}
    for relative in EDITS:
        path = root / relative
        original = path.read_text()
        updated = patched_source(relative, original)
        if updated != original:
            updates[path] = updated
    for path, source in updates.items():
        write_atomic(path, source.encode(), path.stat().st_mode)
        print(f"Patched {path}")
    if not updates:
        print("Run28 patch already installed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="vllm package directory")
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            parser.error("install the pinned vLLM wheel or pass --root")
        root = Path(next(iter(spec.submodule_search_locations)))
    install(root)


if __name__ == "__main__":
    main()
