#!/usr/bin/env python3
"""Print run28 setup, serve and benchmark commands, or compute traffic estimates."""

import argparse
import json
from math import prod
from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parents[1]
NV = ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53")
FP8 = ("Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e")
DRAFT = ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")
BF16 = ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")
ATTN = (
    r"re:.*\.linear_attn\.(in_proj_qkvz|out_proj)$",
    r"re:.*\.self_attn\.(qkv_proj|o_proj)$",
    r"re:.*\.mlp\.shared_expert\.(gate_up_proj|down_proj)$",
)
EXTRA = (
    r"re:.*\.ple\.kv_proj$",
    r"re:.*(?:attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)"
    r"\.input_mix_weight_(down|up)$",
    r"re:(?:.*\.)?mtp\.fc_(embedding|hidden)$",
)
HEAD = r"re:(?:.*\.)?lm_head$"
HC = EXTRA[1]
# dense4_head4 without the HC targets, to isolate the HC change (split HC
# disables the fused BF16 CuTe HC kernels and adds a block_inject GEMM per layer).
NOHC = (*ATTN, *(p for p in EXTRA if p != HC), HEAD)

FP8_CHANNEL = "fp8_per_channel"
NVFP4 = "nvfp4_weight_only"
PRECISION = {
    "run25_attn8": dict.fromkeys(ATTN, FP8_CHANNEL),
    "attn8_head8": dict.fromkeys((*ATTN, HEAD), FP8_CHANNEL),
    "dense8_head8": dict.fromkeys((*ATTN, *EXTRA, HEAD), FP8_CHANNEL),
    "dense4_head8": dict.fromkeys((*ATTN, *EXTRA), NVFP4) | {HEAD: FP8_CHANNEL},
    "dense4_head4": dict.fromkeys((*ATTN, *EXTRA, HEAD), NVFP4),
    "dense4_head4_nohc": dict.fromkeys(NOHC, NVFP4),
}
ARMS = {
    "bf16_ref": (BF16, "none", None, False),
    "run25_attn8": (NV, "dflash", "run25_attn8", False),
    "attn8_head8": (NV, "dflash", "attn8_head8", False),
    "dense8_head8": (NV, "dflash", "dense8_head8", True),
    "dense4_head8": (NV, "dflash", "dense4_head8", True),
    "dense4_head4": (NV, "dflash", "dense4_head4", True),
    # HC stays BF16 on the fused kernels; or HC via vm/patch_vllm_hc_quant.py
    # (merged down+block_inject, inject rows quantized too). Mutually exclusive
    # with FI_RUN28_SPLIT_HC=1: patch_vllm_hc_quant.py raises on both.
    "dense4_head4_hcbf16": (NV, "dflash", "dense4_head4_nohc", False),
    "dense4_head4_hcq": (NV, "dflash", "dense4_head4_nohc", False),
    # Same as dense4_head4 on the native SM12x B12X W4A16 kernel instead of Marlin
    # (pinned kernels/linear/nvfp4/b12x.py; needs flashinfer>=0.7.2, else vLLM warns
    # and falls back: check the server log for the selected NVFP4 kernel).
    "dense4_head4_b12x": (NV, "dflash", "dense4_head4", True),
    "official_fp8_run25": (FP8, "dflash", None, False),
    "mtp3_attn8": (NV, "mtp", "run25_attn8", False),
    "mtp3_dense4_head4": (NV, "mtp", "dense4_head4", True),
}
# FI_HC_QUANT per arm (default off). Pinned explicitly so an inherited value cannot
# silently quantize HC in a control arm or crash a split-HC arm.
HC_QUANT = {"dense4_head4_hcq": "nvfp4"}
W4A16_BACKEND = {"dense4_head4_b12x": "b12x"}


def arm_command(arm, fi, port):
    checkpoint, method, precision, split_hc = ARMS[arm]
    head_mode = PRECISION.get(precision, {}).get(HEAD)
    env = {
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_USE_RUST_FRONTEND": "0",
        "VLLM_BATCH_INVARIANT": "0",
        "FI_RUN28_SPLIT_HC": str(int(split_hc)),
        "FI_HC_QUANT": HC_QUANT.get(arm, "off"),
        "FI_RUN28_NVFP4_HEAD": str(int(head_mode == NVFP4)),
        "FI_RUN28_DFLASH_FP8_HEAD": str(int(method == "dflash" and head_mode == NVFP4)),
        "FI_DFL_BODY": "fp8" if method == "dflash" else "0",
        "FI_DFL_WIDTH": "auto" if method == "dflash" else "0",
        "FI_DFL_WIDTH_FLOOR": "bf16",
        "FI_DFL_VOCAB": "32768" if method == "dflash" else "0",
        "FI_DFL_VOCAB_FILE": f"{fi}/draft_vocab_32768.txt",
        "FI_DFL_SUFFIX": "0",
        "FI_DFL_HEAD": "bf16",
        "FI_MTP_VOCAB": "0",
    }
    command = [
        "env", *(f"{key}={value}" for key, value in env.items()),
        f"{fi}/.venv/bin/vllm", "serve", checkpoint[0],
        "--revision", checkpoint[1],
        "--served-model-name", "qwen4", "--trust-remote-code",
        "--tensor-parallel-size", "1", "--max-num-seqs", "1",
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "4096",
        "--max-num-batched-tokens", "2048", "--language-model-only",
        "--no-enable-prefix-caching", "--disable-flashinfer-autotune",
        "--gpu-memory-utilization", "0.90",
    ]
    if checkpoint == NV:
        command += ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
                    "--mamba-ssm-cache-dtype", "bfloat16"]
    else:
        command += ["--kv-cache-dtype", "bfloat16", "--attention-config.indexer_kv_dtype", "bf16"]
    if checkpoint != BF16:
        command += ["--moe-backend", "marlin"]
    if precision:
        targets = PRECISION[precision]
        command += ["--quantization-config", json.dumps({"targets": targets})]
        if NVFP4 in targets.values():
            backend = W4A16_BACKEND.get(arm, "marlin")
            command += ["--kernel-config", json.dumps({"linear_backend_per_quant": {"nvfp4_w4a16": backend}})]
    if method == "dflash":
        spec = dict(method="dflash", model=DRAFT[0], revision=DRAFT[1],
                    num_speculative_tokens=7, attention_backend="TRITON_ATTN")
        if head_mode != FP8_CHANNEL:
            spec["draft_lm_head_quantization"] = "fp8"
        command += ["--speculative-config", json.dumps(spec)]
    elif method == "mtp":
        # Pin the draft as well. It reads the MTP tensors from the same source.
        spec = dict(method="mtp", model=NV[0], revision=NV[1], quantization="modelopt_mixed",
                    num_speculative_tokens=3, index_share_for_mtp_iteration=True)
        command += ["--speculative-config", json.dumps(spec)]
    return command


def traffic(manifest):
    """One streaming read of each active matrix, using config shapes from ARCH_QWEN4."""
    groups = (
        ("GDN qkv/z/o", r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$", 90, 60),
        ("QSA q/k/v/o", r"\.self_attn\.[qkvo]_proj\.weight$", 40, 20),
        ("Shared gate/up/down", r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$", 120, 80),
        ("HC down/up", r"\.input_mix_weight_(down|up)\.weight$", 162, 162),
        ("PLE k/v", r"\.ple\.(key|value)_proj\.weight$", 2, 1),
        ("LM head", r"^lm_head\.weight$", 1, 1),
    )
    total = [0, 0, 0, 0]  # BF16, attn8, dense8, dense4
    for i, (name, pattern, count, packed_count) in enumerate(groups):
        shapes = [shape for key, (dtype, _, shape) in manifest.items()
                  if dtype == "BF16" and not key.startswith("mtp.") and re.search(pattern, key)]
        if len(shapes) != count or any(len(shape) != 2 or shape[1] % 16 for shape in shapes):
            raise ValueError(f"{name}: unexpected checkpoint shapes")
        n_par = sum(map(prod, shapes))
        # FP32 per-output-channel scales and one FP32 global per fused NVFP4 linear.
        dense8 = n_par + 4 * sum(n for n, _ in shapes)
        dense4 = n_par * 9 // 16 + 4 * packed_count
        sizes = (2 * n_par, dense8 if i < 3 else 2 * n_par, dense8, dense4)
        print(f"{name:22s} {n_par:>14,d} " + " ".join(f"{v / 1e6:>11.3f}" for v in sizes))
        total = [a + b for a, b in zip(total, sizes)]
    return total


def print_budget(manifest):
    print(f"{'Matmul':22s} {'parameters':>14s} {'BF16 MB':>11s} {'attn8 MB':>11s} "
          f"{'dense8 MB':>11s} {'dense4 MB':>11s}")
    bf16, attn8, dense8, dense4 = traffic(manifest)
    print(f"{'Total':37s} " + " ".join(f"{v / 1e6:>11.3f}" for v in (bf16, attn8, dense8, dense4)))
    saved = attn8 - dense4
    print(f"Savings vs attn8: {saved:,} B/target round. Vs BF16 dense: {bf16-dense4:,} B."
          f" Vs dense8/head8: {dense8-dense4:,} B.")
    head_n, head_k = manifest["lm_head.weight"][2]
    print(f"Head-only NVFP4 vs FP8: {head_n*head_k*7//16 + 4*head_n - 4:,} B/target round.")
    fc_shapes = [manifest[f"mtp.fc_{name}.weight"][2] for name in ("embedding", "hidden")]
    mtp_fc = sum(map(prod, fc_shapes))
    print(f"MTP fc only: {mtp_fc*23//16 - 8:,} B saved per MTP forward. "
          "DFlash2 does not execute MTP fc.")
    baseline_tps, tokens_per_round = 427.505, 2.6641
    baseline_ms = tokens_per_round / baseline_tps * 1000
    low = tokens_per_round * 1000 / (baseline_ms - saved / 1.6e9 + 0.5)
    high = tokens_per_round * 1000 / (baseline_ms - saved / 1.1e9 + 0.2)
    print(f"Conditional model: {low:.0f}–{high:.0f} tok/s at unchanged acceptance "
          "(1.1–1.6 TB/s marginal bandwidth and 0.2–0.5 ms extra round overhead).")


def print_setup(fi):
    print("Apply on the pinned run25 wheel, from the workspace root.")
    for name in ("dflash", "dflash_body", "dflash_head", "dflash_vocab", "dflash_width", "hc_quant",
                 "nvfp4_dense"):
        print(shlex.join([f"{fi}/.venv/bin/python", f"vm/patch_vllm_{name}.py"]))


def print_bench(arm, fi, port):
    python = f"{fi}/.venv/bin/python"
    url = f"http://127.0.0.1:{port}"
    out = "out/run28_g4"
    qual = f"{out}/qual_{arm}"
    print(shlex.join([python, "bench/fastbench.py", "--url", url, "--model", "qwen4",
                      "--prompts", "bench/prompts_smoke.jsonl", "--tag", arm,
                      "--out", out, "--max-tokens", "512"]))
    mode = "ref" if arm == "bf16_ref" else "cmp"
    ref = [] if mode == "ref" else ["--ref", f"{out}/qual_bf16_ref/ref.jsonl"]
    for qual_mode, extra in ((mode, ref), ("tasks", [])):
        print(shlex.join([python, "bench/qualbench.py", "--mode", qual_mode, "--url", url,
                          "--out", qual, "--budget-seconds", "270", *extra]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fi", default="/content/fi")
    parser.add_argument("--port", type=int, default=8103)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--budget", action="store_true")
    parser.add_argument("--manifest", type=Path, default=ROOT / "qwen4_tensors.json")
    args = parser.parse_args()
    if args.budget:
        print_budget(json.loads(args.manifest.read_text()))
    elif args.arm:
        print(shlex.join(arm_command(args.arm, args.fi, args.port)))
        print_bench(args.arm, args.fi, args.port)
    else:
        print_setup(args.fi)
        for arm in ARMS:
            print(f"\n# {arm}")
            print(shlex.join(arm_command(arm, args.fi, args.port)))
            print_bench(arm, args.fi, args.port)


if __name__ == "__main__":
    main()
