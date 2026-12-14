#!/usr/bin/env python3
"""CPU checks for run28 against the exact pinned source, using CPU PyTorch."""

import ast
import json
import re
import subprocess

import torch

import patch_vllm_nvfp4_dense as patch
import patch_vllm_dflash as dflash_patch
from run28_nvfp4_dense import (
    ARMS, ATTN, EXTRA, HC, HC_QUANT, HEAD, NVFP4, PRECISION, ROOT, arm_command, traffic,
)

REF = ROOT / "ref_repos" / "vllm"
PIN = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"


def git(*args):
    return subprocess.check_output(["git", "-C", str(REF), *args], text=True)


def source(path):
    return git("show", f"{PIN}:vllm/{path}")


def load_functions(path, names, namespace):
    # Importing the full CUDA vLLM stack is unnecessary for these CPU functions.
    nodes = [node for node in ast.parse(source(path)).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(nodes, type_ignores=[]), path, "exec"), namespace)


def test_pack():
    namespace = {
        "torch": torch,
        "FLOAT4_E2M1_MAX": 6.0,
        "FLOAT4_E2M1_MAX_RECIPROCAL": 1 / 6.0,
        "FLOAT8_E4M3_MAX": 448.0,
        "NVFP4_BLOCK_SIZE": 16,
        "cutlass_fp4_supported": lambda: False,
    }
    load_functions(
        "model_executor/layers/quantization/utils/nvfp4_emulation_utils.py",
        ("cast_to_fp4", "get_reciprocal", "ref_nvfp4_quant"),
        namespace,
    )
    load_functions(patch.NVFP4, ("_quantize_nvfp4", "_pack_nvfp4"), namespace)
    quantize = namespace["_quantize_nvfp4"]
    values = torch.tensor(
        [[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]],
        dtype=torch.bfloat16,
    )
    weights = torch.cat([values, values / 2, values * 0, values / 4], dim=1)
    weights = torch.cat([weights, weights / 2], dim=0)
    packed, scales, global_scale = quantize(weights, weights.abs().max(), chunk_rows=1)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 32)
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (2, 4)
    assert global_scale.dtype == torch.float32 and global_scale.shape == ()
    torch.testing.assert_close(global_scale, torch.tensor(1 / 448))
    assert packed[0, :8].tolist() == [0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE]
    assert scales.view(torch.uint8).tolist() == [[0x7E, 0x76, 0, 0x6E], [0x76, 0x6E, 0, 0x66]]

    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).long()
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    decoded = e2m1[codes & 7] * torch.where(codes & 8 != 0, -1, 1)
    reconstructed = decoded * (scales.float() * global_scale).repeat_interleave(16, dim=1)
    torch.testing.assert_close(reconstructed, weights.float(), atol=1e-6, rtol=0)

    # E2M1 half-way values round to the even code, including negative zero.
    ties = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6,
                          -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5, -6]],
                        dtype=torch.bfloat16)
    packed, _, _ = quantize(ties, ties.abs().max())
    assert packed[0].tolist() == [0x20, 0x42, 0x64, 0x76, 0xA0, 0xCA, 0xEC, 0xFE]


def test_wiring():
    assert git("rev-parse", "HEAD").strip() == PIN
    for path in patch.EDITS:
        original = source(path)
        updated = patch.patched_source(path, original)
        assert updated != original and patch.patched_source(path, updated) == updated
    run25_model = dflash_patch.patched_source(
        patch.MODEL, source(patch.MODEL), dflash_patch.EDITS[patch.MODEL],
    )
    assert patch.patched_source(patch.MODEL, run25_model) != run25_model

    def matching(name):
        return [pattern for pattern in (*ATTN, *EXTRA, HEAD) if re.match(pattern[3:], name)]

    for suffix in (
        "self_attn.qkv_proj", "self_attn.o_proj", "linear_attn.in_proj_qkvz",
        "linear_attn.out_proj", "mlp.shared_expert.gate_up_proj", "mlp.shared_expert.down_proj",
        "ple.kv_proj", "attn_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
    ):
        assert len(matching(f"model.language_model.model.layers.1.{suffix}")) == 1
    for name in ("mtp.fc_embedding", "model.mtp.fc_hidden", "lm_head",
                 "model.language_model.lm_head", "model.hyper_connection_mixer.input_mix_weight_down"):
        assert len(matching(name)) == 1
    for suffix in (
        "self_attn.indexer.index_qk_proj", "linear_attn.in_proj_ba", "linear_attn.in_proj_a",
        "linear_attn.in_proj_b", "mlp.shared_expert_gate", "mlp.gate",
        "mlp.experts.routed_experts", "attn_hyper_connection.block_inject_weight",
        "attn_hyper_connection.input_mix_weight_down_block_inject", "ple.ple_embedding",
        "embed_tokens", "norm",
    ):
        assert not matching(f"model.language_model.model.layers.1.{suffix}")

    for arm in ARMS:
        argv = arm_command(arm, "/content/fi", 8103)
        if "--quantization-config" in argv:
            targets = json.loads(argv[argv.index("--quantization-config") + 1])["targets"]
            assert targets == PRECISION[ARMS[arm][2]]
        if "--speculative-config" in argv:
            spec = json.loads(argv[argv.index("--speculative-config") + 1])
            if spec["method"] == "dflash" and "FI_RUN28_NVFP4_HEAD=1" in argv:
                assert "FI_RUN28_DFLASH_FP8_HEAD=1" in argv
                assert targets[HEAD] == NVFP4 and spec["draft_lm_head_quantization"] == "fp8"

    # semantic checks the anchor/idempotence checks above do not cover.
    nvfp4 = patch.patched_source(patch.NVFP4, source(patch.NVFP4))
    draft = nvfp4.index("FI_RUN28_DFLASH_FP8_HEAD")
    assert draft < nvfp4.index("_quantize_nvfp4(weight, amax)"), "FP8 draft head must precede packing"
    assert draft < nvfp4.index('replace_parameter(layer, "weight", packed)')
    hc = patch.patched_source(patch.HC, source(patch.HC))
    assert '"block_inject_weight", self.hyper_hidden_size, self.hc_count, None,' in hc
    mtp = patch.patched_source(patch.MTP, source(patch.MTP))
    assert "quant_config=draft_vllm_config.quant_config" in mtp.split("hyper_connection_mixer = GatedResidual(")[1][:400]
    share = patch.patched_source(patch.SHARE, source(patch.SHARE))
    assert "del target_lm_head._fi_run28_draft_head" in share
    for arm, (_, _, precision, split_hc) in ARMS.items():
        targets = PRECISION.get(precision, {})
        # Without the split, GatedResidual ignores quant_config: HC targets would be inert.
        assert split_hc == (HC in targets), arm
        argv = arm_command(arm, "/content/fi", 8103)
        hcq = HC_QUANT.get(arm, "off")
        assert f"FI_HC_QUANT={hcq}" in argv and f"FI_RUN28_SPLIT_HC={int(split_hc)}" in argv, arm
        assert hcq == "off" or not split_hc, f"{arm}: FI_HC_QUANT and split HC are exclusive"

    manifest = json.loads((ROOT / "qwen4_tensors.json").read_text())
    _, attn8, _, dense4 = traffic(manifest)
    assert attn8 - dense4 == 1_866_963_696


if __name__ == "__main__":
    test_pack()
    print("PASS pinned vLLM CPU NVFP4 pack, scale bytes, round trip and ties")
    test_wiring()
    print("PASS patch anchors, idempotence, target selection, arm arguments and traffic")
