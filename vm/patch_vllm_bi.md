# Qwen4-35B-A3B small-batch verification

Target `vLLM 0.35.0rc1.dev647+g32f238dfd`, strict BF16, one request and one GPU on A100 or sm_120. `M` is the row count presented to the operator. Plain decode uses one row and MTP3 verify uses up to four. The patch covers rows 1–8 where the affected operators see them, including small prefill and draft calls. Start each server with its environment set before importing vLLM. The same installation can run stock paths with `FI_BI_M8` unset or set to `0`. Calls above eight rows retain stock dispatch.

## Install on the VM

Stop vLLM workers before changing installed sources. From the checkout root, use the Python from the VM venv containing the pinned wheel.

```bash
source /path/to/venv/bin/activate
python vm/patch_vllm_bi.py
python vm/patch_vllm_bi.py
```

The installer resolves the package with `importlib.util.find_spec` without importing vLLM. It checks all anchors and compiles the generated source before writing the first file. It prints each edit, returns nonzero on missing or ambiguous anchors, and rejects a mix of marked and unmarked files. The second invocation reports the existing markers. If an interrupted installation leaves mixed markers, reinstall the pinned wheel and rerun the installer.

## Patched dispatch

The source lines below refer to the checkout before patching, relative to `ref_repos/vllm/vllm/`.

| Operator | Change and source |
| --- | --- |
| Dense BF16 GEMMs, including the shared expert, PLE projection and `lm_head` | `models/qwen4_exp/nvidia/low_latency_gemm.py:746–812, 931–959, 975–1013` uses the existing sm_120 M=8 plan per `(N,K)` and presents a packed eight-row activation even when there is only one live row. Shapes without an M=8 plan, including `(9856,2048)` and `(12288,2048)`, use fixed-shape cuBLAS. A100 has no Qwen4 skinny table. The CUDA unquantized entry point in `model_executor/layers/utils.py:694–709,933–965` uses eight-row `F.linear` before the generic skinny dispatch. Explicit FlashInfer BF16 linear reaches the same small-M fallback via `utils.py:216–237`. The shared expert calls regular linears in `models/qwen4_exp/nvidia/model.py:229–236`. The strict BF16 head goes through the quant method in `model_executor/layers/logits_processor.py:143–150` and `vocab_parallel_embedding.py:78–90`. |
| A100 Triton `hc_down_silu` | `models/qwen4_exp/nvidia/ops/hc.py:245–261,264–318` pins `BLOCK_M=16` and selects split-K as for eight rows, with `BLOCK_N=16`, `BLOCK_K=128`, two warps and three stages. The split remains a function of weight shape and SM count. Both launches use the real M for masking, workspace indexing and output. |
| sm_120 CuTe `hc_down_silu` | `models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py:34–69,160–207,210–225` uses the eight-row MMA key `("mma", 2, 5, 8)` for production down-projection widths. The launch pads to eight, bypasses the PDL weight-prefetch FMA variant, and slices the output to live rows. Warmup uses the same cache instance and key. |
| Triton routed MoE | `model_executor/layers/fused_moe/fused_moe.py::try_get_optimal_moe_config` selects the stock M=8 config for all small M on the target unquantized expert geometry, 256 experts with intermediate width 512 and top-8. The guard also accepts the extra shared-expert slot. Both tuned and default selection see the same M. Routing, assignment and expert arithmetic still receive the live row count. **UNVERIFIED** on the pinned wheel because the getter and callers are absent from the sparse checkout. The source anchor follows the [upstream fused MoE getter](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py). |
| Router GEMM | The model constructs `GateLinear` in `model_executor/models/qwen3_next.py:208–213`. The patch calls the original `GateLinear.forward` at M=8, including any specialized tier, then slices the logits before top-k. **UNVERIFIED** on the pinned wheel because `gate_linear.py` is absent from the sparse checkout. The anchor follows the [upstream router dispatch](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/router/gate_linear.py). |
| QSA indexer score GEMM | `models/qwen4_exp/nvidia/ops/qsa_indexer.py:21–115,357–395,621–689` fixes the padded query extent at 8 for one-request BF16 decode, including warmup. The actual query length still controls indexing and masks. This keeps the `tl.dot` tile shape constant with no padded cache rows or fake query positions. The NVIDIA call site at `nvidia/qsa_indexer.py:414–428` calls the selector whenever decode rows are present. Exercise long contexts where score and tie differences can affect selection. |

Dense and CuTe padding use a fixed zero buffer cached per CUDA stream, dtype and input width. Each call builds its own packed input from the live rows and immutable zeros. A cold graph capture can allocate its zero buffer in the graph pool without publishing it to the cache. The padding and generic cuBLAS calls sit behind custom ops so tracing can infer shapes without accessing CUDA pointers.

## Other decode operators checked

- **QSA attention and prepare.** `nvidia/ops/qsa.py:563–710,874–885` stays in the same small-row BF16 tuning bucket on both GPUs at the target TP1 KV-head count. The selected block size and split count then depend on the attention selection width. `nvidia/ops/qsa_prepare.py:367–401,611–621` keeps the query tile and pooling reduction fixed across these M values. `nvidia/ops/qsa_indexer.py:289–304,475–489,572–608` shows the score scheduling depends on request count and page-table width, and the QSA top-k backend stays in the same dispatch tier on A100 and sm_120. Persistent top-k tie handling and cache-state parity on hardware are **UNVERIFIED**.
- **Hyper-connections and norms.** `nvidia/ops/hc.py:739–747` keeps the same warps and reduction width for `hc_combine_norm` throughout this range. `nvidia/hyperconnection.py:236–274` keeps the same small-M `up_gate_mix` backend, and `nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py:148,280–291` keeps one row group per CTA and the same MMA tile. `model_executor/layers/layernorm.py:162–178,410–421` dispatches Gemma and GDN gated norms per feature row. The CUDA RMSNorm launch has a block-size threshold of 256 rows in `csrc/layernorm_kernels.cu:246–258,328–341`. The selected IR/compiler backend and generated reduction instructions on the VM are **UNVERIFIED**.
- **PLE.** `common/ops/ple.py:277,376–401,597,633` keeps the gate per token/stream and the short-convolution tap accumulation in the same FP32 order with eight warps for both decode modes. Speculative state addressing and writeback are distinct from plain decode at `common/ops/ple.py:327–374,432–456,493–515`. Their bitwise state and rollback parity is **UNVERIFIED**. The dense `kv_proj` follows the linear patch.
- **MoE top-k and sum.** The reviewed path uses the same expert count and top-k per live row, so the routing scores and expert sum are row-local. The sparse clone lacks the Triton MoE callers and router/top-k kernel sources. **UNVERIFIED** for the pinned wheel, including near-tie ordering, accumulation order, and any M-dependent expert alignment or finalize branch outside the config getter.
- **GDN.** `envs.py:1309–1320` exposes both launcher switches. `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:2563,2610` calls the same Triton recurrence entry point for spec and plain decode with those switches. The causal convolution calls at `2339,2431` have different state and varlen inputs. Bitwise parity of recurrence state, convolution, gated norm and the accepted-token commit is **UNVERIFIED**.

## Expected cost and risks

Padding adds a copy launch and can increase work at small M. For the TP1 vocabulary head, the temporary BF16 output is about 3.8 MiB at eight rows. The audit estimates a 1–4% cost for cuBLAS padding and roughly 1–2% for forcing GDN through Triton. Those estimates, CuTe and Triton tile costs, MoE throughput, compilation and CUDA graph replay are **UNVERIFIED** on these binaries. The fixed M=8 MoE config can trade away the best M=1 configuration. The two large projection shapes without an M=8 skinny plan can also give up the stock G4 skinny performance. Fixed GEMM shapes reduce dispatch variance. cuBLAS determinism can still depend on workspace and stream behavior, and compiler specializations can still affect the row-local paths.

## Launcher A/B

Run sequential servers on each GPU. Start from the launcher's strict BF16 flags and pass this environment to **both** server processes and their workers.

```bash
export FI_BI_M8=1
export VLLM_GDN_DECODE_KERNEL=triton
export VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
unset VLLM_BATCH_INVARIANT
```

Keep the BF16 checkpoint, tokenizer, CUDA graph mode and capture sizes, seed, context limit and KV/cache dtype identical. Use `--max-num-seqs 1`, TP=1, strict `--dtype bfloat16 --kv-cache-dtype bfloat16 --attention-config.indexer_kv_dtype bf16`, and select `--moe-backend triton` for both so they exercise the config getter. Confirm the server selected Triton MoE and captured the decode graphs covering M=1 and M=4. Use the normal launcher server environment, including an identical cuBLAS workspace setting if one is configured.

1. Launch `nospec` with no speculative config. Once ready, run the benchmark below with `TAG=nospec`, then stop the server.
2. Launch `mtp3` with `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`. Run with `TAG=mtp3`. Confirm the trace or counters show MTP verification actually ran. Use the BF16 head in both arms.
3. Compare all 10 completed outputs by token ID and length. For a performance control, repeat the same pair with `FI_BI_M8=0`, keeping both GDN switches set.

```bash
python bench/fastbench.py --url http://127.0.0.1:8000 --model qwen4 \
  --prompts bench/prompts_smoke.jsonl --tag "$TAG" --out runs/bi --max-tokens 512
# After both runs
python bench/fastbench.py --compare runs/bi/nospec.jsonl runs/bi/mtp3.jsonl
```

Require 10/10 exact generated sequences. Check that the prompt token IDs agree too and retain both JSONLs and server logs. A 10/10 pass checks greedy output for these prompts. Bitwise per-row acceptance additionally requires comparing raw BF16 logits for identical token histories and initial state, at M=1 versus each live row of M=2–8. Compare the raw BF16 bit patterns with `torch.equal(a.view(torch.int16), b.view(torch.int16))`. Use cached prefix state to replay the same continuation one token at a time, including a rejected suffix and a long context with real QSA selection. If greedy output diverges, use the first differing token reported by the benchmark and compare intermediate outputs around that prefix, starting with GDN convolution and state, then routing and QSA selection.

Local verification covered `py_compile`, a staged install on copied sparse sources with fixture files for the missing MoE/router sources, a no-write anchor failure, and marker idempotence. The pinned VM install, GPU numerics, CUDA-graph replay, and 10-prompt parity are **UNVERIFIED**.
