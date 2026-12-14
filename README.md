# fastinfer

Fast serving of Qwen4-35B-A3B on one RTX PRO 6000 Blackwell (SM120), built on a pinned vLLM nightly (commit `32f238dfd`).
Lossless first (original BF16 weights; at 1 user the output is token-checked against a BF16 control with stock kernels), then compressed tiers with measured quality cost.

## Results (one RTX PRO 6000, one run per point)

NInfer's own JSONL benchmark (8,192 tokens per request), steady decode tok/s, both engines run by us on the same GPU. NInfer was run with its own `run_serve_concurrency.py` (commit dc60e8e, model artifact rev 007cddbf) and its 5090 config; its numbers are recorded in `vm/smoke_vllm.py`.

| users | fastinfer 4-bit (Marlin W4A16 experts + FP8 K30 dense layers, DFlash2; KL 0.084) | NInfer |
|---|---|---|
| 1 | 1,115 | 1,115 |
| 8 | 4,538 | 4,185 |
| 16 | 6,786 | 6,190 |
| 32 | 9,420 | 8,715 |

- Original BF16 weights, no compression: 5,396 tok/s at 32 users (output token-checked at 1 user; at 32 users batching is not bit-invariant).
- Exact tier: 277.3 tok/s for one user, every token identical to batch-invariant plain greedy decoding on the same kernels (10 of 10 prompts).
- Caveats: NInfer measures steady speed on its server, we measure it from streamed tokens. NInfer's greedy mode sets only temperature 0, so its non-thinking preset's presence penalty of 1.5 still applies; ours use none. Run-to-run spread is about 2-3%. KL is teacher-forced on a full prompt pass vs BF16 (the BF16 noise floor, a second BF16 setup scored the same way, is 0.028), so it checks the compressed weights, not the small-batch decode kernels, which have their own gates.

## Layout

| path | what |
|---|---|
| `engine/kernels/` | our CUDA kernels. `fi_wq_skinny.cu` + `fi_k30.py`: SM120 FP8-weight skinny GEMM (M <= 8), used in the 9,420 setup. `fi_kernels_v2.cu`: batch-invariant MoE kernel used by the exact tier. `fi_moe_k31.cu`: small-M NVFP4 MoE kernel (measured, not used: about 30% faster than Marlin at M = 1-2, slower once about 25+ experts are active, and short of the strict 1-ulp gate). |
| `engine/tests/` | kernel correctness tests (bitwise / FP64 references, batch invariance, mutation tests) |
| `engine/fi-engine`, `engine/fi-bench` | small Rust crates: zero-copy safetensors loading and a Qwen4 tensor registry; kernel microbenchmarks (GB/s, error vs FP64, determinism, batch invariance) |
| `vm/patch_vllm_*.py` | patches applied to vLLM: batch-invariant verify (`bi`), DFlash2 drafter width / vocab shortlist / FP8 body, GDN state replay, MoE kernel hook (`moe_fi`), K30 hook, and others |
| `vm/test_*.py` | gate tests for each patch |
| `vm/smoke_vllm.py` | the run harness: applies patches, starts servers, runs benchmarks, checks parity |
| `bench/` | `fastbench.py` (single user), `concbench.py` (many users, incl. NInfer's JSONL wave), `qualbench.py` (teacher-forced KL vs BF16, task checks) |
| `build_launcher.py` | packs the harness and sources into one self-contained script for a notebook GPU |
| `reference/` | NumPy/FP64 reference models used by the K30/K31/K32 CPU gates |

## Requirements

Linux, nvcc 12.9+ (for `sm_120a`), PyTorch with CUDA, the pinned vLLM nightly, and the Qwen4-35B-A3B weights. The published runs used CUDA 13.2 with torch 2.14 (cu132) and vLLM cu132 wheels.
`engine/make_cubins.sh` builds `fi_kernels.cu` for sm_80 and sm_120a; the other kernels are compiled by the harness (`vm/smoke_vllm.py`) or by their loaders. `fi_k30.py` compiles `fi_wq_skinny.cu` to an `sm_120a` cubin with nvcc and loads it before CUDA graph capture.

CPU gates (`python3 vm/test_k30.py --cpu`, `vm/test_k31.py --cpu`) check patch anchors against a vLLM source checkout at `ref_repos/vllm` (commit `32f238dfd`); clone it there first. `qwen4_tensors.json` is the model's tensor name/shape list used by the gates.

Some harness plans (for example run28, run33) and their tests (`vm/test_run32.py`, `vm/test_run33.py`, `vm/test_run34.py`) need inputs or launchers from earlier runs that are not in this repo; they are kept as a record.

Third-party material (vLLM, NInfer's benchmark request and wave seeds, Perence's H2H prompts, flash-linear-attention code via vLLM) is credited in `NOTICE`; the Apache-2.0 text is in `LICENSES/`. This repository has no licence of its own yet.
