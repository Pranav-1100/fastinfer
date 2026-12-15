# fastinfer

Fast serving of Qwen4-35B-A3B on one RTX PRO 6000 Blackwell (SM120), built on a pinned vLLM nightly (commit `32f238dfd`).
Lossless first (original BF16 weights; at 1 user the output is token-checked against a BF16 control with stock kernels), then compressed tiers with measured quality cost.

## Results (one RTX PRO 6000 Blackwell)

NInfer's own JSONL benchmark uses 8,192 tokens per request. Rates are greedy, with T = 0.6 in parentheses. Perence reports whole-wave throughput. The other rows report steady decode.

| NInfer's JSONL test, 8,192 tokens per request (tok/s) | 1 user | 8 users | 16 users | 32 users |
| --- | --- | --- | --- | --- |
| fastinfer 4-bit, best all-round (run 34, KL 0.084) | 1,115 (1,055) | 4,538 (4,158) | 6,786 (6,338) | 9,420 (8,692) |
| fastinfer 4-bit, many-user tuned (runs 29, 29b and 31, KL 0.125) | 854 (824) | 3,927 (3,683) | 6,347 (6,068) | 9,240 (8,604) |
| NInfer, same GPU | 1,115 (1,011) | 4,185 (4,047) | 6,190 (5,998) | 8,715 (8,508) |
| Basalt v0.7.3, same GPU | 1,089 (1,164) | 4,176 (3,848) | 5,914 (5,205) | 7,058 (6,573) |
| fastinfer, original BF16 weights | 539 | N/A | N/A | 5,396 |
| Perence latest, same GPU (whole wave) | 850 | 1,361 | 2,702 | 3,522 |

- The original BF16 weights reached 5,396 tok/s at 32 users and matched the BF16 control at one user.
- On the same 10 greedy prompts, the exact tier reached 277.3 tok/s at one user and stock vLLM reached 160.2 tok/s. The exact tier matched batch-invariant plain decoding on the same kernels for every token.
- The three 16-user runs measured 6,786, 6,723 and 6,743 tok/s.

See [RESULTS.md](RESULTS.md) for the Perence comparisons and follow-up experiments, and the [fastinfer research story](https://yajurlabs.com/research/fastinfer) for methodology.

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

The smoke harness accepts `run26` through `run40`, including `run29b`. Some plans require earlier run artifacts. To package runs 33, 36 or 38, set `FI_RUN31_TRACE_DIR` to the directory containing `run31_best_combo.routes.jsonl` and `run31_d_gdn_fused.routes.jsonl`. Quality comparisons use the reference JSONL passed via `FI_QUAL_REF_BF16`. Plans that measure Basalt prompts use `FI_EXTRA_BENCH=fixtures/ninfer_jsonl.json,fixtures/basalt_bench.json,basaltbench.py`. The archived-run tests expect their original launchers or logs.

Third-party material (vLLM, NInfer's benchmark request and wave seeds, Perence's H2H prompts, Basalt's benchmark prompts, flash-linear-attention code via vLLM) is credited in `NOTICE`. The Apache-2.0 text is in `LICENSES/`.

Author: Pranav Aggarwal

## LICENSE

Licensed under the Apache License 2.0 (see `LICENSE`). Copyright 2026 Pranav Aggarwal. Third-party credits are in `NOTICE`.
