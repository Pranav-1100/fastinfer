# Qwen4 GDN speculative replay

`FI_GDN_REPLAY=1` enables one recurrent-state page per request in each target
GDN cache group and one convolution page in the PLE group. This patch targets
vLLM `32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180`
(`0.35.0rc1.dev647`) and the NVIDIA GPU model runner. With the variable unset
or set to `0`, vLLM uses its stock snapshot path.

## Install and run

Run these commands with the Python interpreter in the VM's vLLM environment.
For DFlash2 with BI and worker-local adaptive widths, install in this order.

```sh
python vm/patch_vllm_bi.py
python vm/patch_vllm_dflash.py
python vm/patch_vllm_dflash_width.py
python vm/patch_vllm_gdn_replay.py
```

For native MTP, the replay patch can be installed by itself, or after BI. For
fixed-width DFlash2, the DFlash2 patch is required and the width patch is
optional. Set `FI_GDN_REPLAY=1` **only in each replay arm's server environment**.
Keep it out of the launcher's global environment, including for the tiny sanity
server and no-spec arms. Replay requires an explicit
`VLLM_GDN_DECODE_KERNEL=triton` and raises at startup if that setting is absent
or selects another kernel.

For snapshot and replay Triton arms, set `VLLM_GDN_DECODE_KERNEL=triton` and
`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0`. Keep the same `FI_BI_M8` setting
and MoE backend in both arms if using BI. Run5's MTP-3 baseline used the CUDA
GDN spec kernel, which is vLLM's stock default. Keep a separately labeled
CUDA snapshot arm with `VLLM_GDN_DECODE_KERNEL=cuda` when comparing with run5.

Use a BF16 target on one NVIDIA GPU with FP32 GDN recurrent state,
`--no-enable-prefix-caching`, and `--language-model-only` for the archived
text workload. Set `--max-num-seqs 256` in every comparison arm. Use native MTP
with `num_speculative_tokens` from 1 to 4 or
DFlash2 with 1 to 7. To exercise the width patch, configure DFlash2 at
`k=7` and use its separate FULL decode graph mode. This includes the
`FI_DFL_WIDTH=+0` one-row verify case. Keep vLLM's built-in adaptive verification,
ReplaySSM, KV transfer, microbatching, and stochastic recurrent rounding
disabled.

The installer locates vLLM with `importlib.util.find_spec`, validates every
required anchor and compiles the proposed Python before staging any edit. It
prints each edit and recognizes its marker on a repeat run. Add
`patch_vllm_gdn_replay.py` to the launcher's `FI_PATCHES` list and
`patch_vllm_gdn_replay` to the experiment arm's `needs` when embedding it.
**For a v1 installation or mixed replay markers, reinstall the pinned vLLM wheel
and reapply the desired patches.**

## Verification and commit

For a configured width `W = k + 1`, the GDN metadata builder maps each group's
one physical slot to an index row with `W` null write columns and a final
read-only column holding that slot's ID. The unmodified
`fused_sigmoid_gating_delta_rule_update_kernel` can already pick its initial
column with `num_accepted_tokens - 1` and skip stores to null IDs. Verification
therefore emits the usual outputs and leaves the committed FP32 state intact.
The model copies the post-convolution Q, K, V and the two input gate projections
into model-load buffers at their original dtype. Both verification and commit
read those same buffers.

After sampling, the GPU worker commits `executed_query_length - num_rejected`
input rows, matching its computed-token advance. A first-draft rejection still
commits the first input. An intermediate prompt extension can commit input
without emitting an output token. The worker maps packed GDN/PLE rows back to
sampler order and skips filtered, null, and empty rows. An alternating null lane
spans each rejected suffix so the original packed token addresses can be reused.
The replay call starts from the same FP32 state, runs only the live prefix in
ascending token order, and writes its last state to the physical slot. The bonus
or replacement token is an input to a later round.

Bitwise equivalence to Triton snapshots follows per recurrent row. Each
iteration gets the same state and the same input bits and runs the same
unmodified kernel body with the same head/tile shape, normalization, gating,
reductions, and FP32 update order. The snapshot store copies the FP32 value
that stays in registers for the next iteration. Omitting intermediate stores and ending
the loop immediately after the accepted row therefore selects the same FP32
bits as reading that row's snapshot. This comparison is at fixed verifier
inputs and execution shapes. GPU confirmation still requires comparing the
states as raw bits against the matching Triton snapshot arm.

Both convolutions retain their existing extended windows. Verify reads
canonical history at offset zero, and commit shifts the selected history
`accepted_input_rows - 1` columns back to offset zero. The GDN and dilated PLE
windows are compacted before the next forward. The runner consumes each step's
metadata once, on the model stream before draft proposal. FULL graph forwards
use fixed-address verify inputs and per-layer record buffers.

Set `FI_GDN_REPLAY_CHECK=1` on replay parity arms to compare each live spec
row's computed advance against `max(num_sampled, 1)`, the stock snapshot
selection count. The replay stats log reports the cumulative
`count_mismatches` on the first checked step and every 100 checked steps. It
must stay at zero. Each report reads the GPU counter, so leave the debug flag
unset for timed runs.

## Source anchors

| Pinned source | Anchor |
| --- | --- |
| `model_executor/layers/mamba/abstract.py` | `MambaBase.get_kv_cache_config` and `get_mamba_num_speculative_blocks` carry the one-page policy and reserve zero draft pages. |
| `v1/core/single_type_kv_cache_manager.py` | `MambaManager.Params`, `get_num_blocks_to_allocate`, and `allocate_new_blocks` apply it to scheduler admission and allocation. The existing `1 + num_speculative_blocks` budget sizes the pool and the block table. |
| `v1/attention/backends/gdn_attn.py` | `GDNAttentionMetadataBuilder.build` and `update_block_table` stage the read column and null write IDs for each group. |
| `v1/attention/backends/short_conv_attn.py` | `PleShortConvAttentionMetadataBuilder.build` supplies the canonical history offset, including for capture. |
| `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | The constructor and `_forward_core` allocate and fill replay inputs and keep convolution query width independent of block-table width. |
| `v1/worker/gpu/model_states/mamba_hybrid.py` | `MambaHybridModelState.prepare_attn` records per-step metadata for the commit planner and convolution compaction. |
| `v1/worker/gpu/model_runner.py` | `GPUModelRunner.postprocess_sampled` commits before the next forward or draft proposal. |

The installer also checks the stock Triton scan and null-index rules, the
worker's computed-token advance, and the PLE cache view. The target attention
and the drafter retain their own KV allocation policies, so the scheduler can
spend the freed recurrent pages on additional requests.

## 96 GB estimate at max-model-len 1088

The run5 BF16 MTP-3 arm used `--max-model-len 1088 --max-num-batched-tokens 8192
--max-num-seqs 96` and reported 934 shared-pool blocks and a 21.99 GiB
post-warmup budget. Use at least 160 sequences to measure the projected
residency and set 256 in every comparison arm. The four recurrent groups and
two attention groups use 18 block IDs per full-length request with snapshots and
six with replay. The `--max-num-seqs 256` record reservation is
`30 * 256 * 4 * (2 * 16 * 128 + 32 * 128 + 2 * 32) * 2` bytes,
or **0.47 GiB**. After allowing for extra graph and sampler memory at the higher
batch cap, expect **about 130–155 resident MTP-3 requests**, up from about 51
in run5. Read the server's `Maximum concurrency` line for the estimate based
on the actual cache budget and report offered versus resident requests at 256.
MTP-4 reserves about 0.59 GiB of records and should have similar residency if
its other memory and page costs match MTP-3.

DFlash2 also has a drafter KV group. At `k=7` the records reserve about
0.94 GiB. Applying the run6 DFlash2 stride of roughly 23.2 MiB and eight IDs
per 1,088-token request (four recurrent, two target attention, and a
two-block drafter allowance), the old 17.81 GiB pool budget gives **about
90–95 resident DFlash2 requests** before any additional large-batch graph
cost. A 21.99 GiB pool budget with the same stride and record cost gives
**about 115**. Run6 used a 4,096-token limit, a 90% memory cap, and
single-request graph captures. These DFlash2 figures are conditional
projections. Use each arm's final pool size and block plan to check residency.

## Checks

```sh
python -m py_compile vm/patch_vllm_gdn_replay.py vm/test_gdn_replay_bits.py
python vm/patch_vllm_gdn_replay.py --simulate
```

The dependency-free simulation compares replay with separate snapshots across
variable executed widths and acceptance counts, mixed sampler ordering,
zero-output prompt extensions, null/filtered lanes, and padded graph rows. It
checks both convolution histories across successive rounds.
Standalone and composed installs on pinned source fixtures passed Python
compilation, idempotence, and no-write checks for missing anchors and mixed
markers. The recurrence file remained byte-for-byte stock.

On the NVIDIA VM, run Stage 0 with the patched vLLM venv before starting a
server or running paid benchmarks.

```sh
.venv/bin/python vm/test_gdn_replay_bits.py
'''

The test runs the real Triton snapshot and replay kernels for `k=1,3,4,7` in
eager mode and with verify inside a CUDA graph. Each case carries state through
three consecutive rounds with mixed widths and acceptance counts, a
zero-sampled prompt tail, a NULL row, and graph padding. It checks verify
outputs, committed FP32 state as `int32` bits, and the canonical GDN and dilated
PLE convolution windows. It prints `PASS GDN replay Stage 0` on success and
exits nonzero on failure. Gate the subsequent runs on PASS.

Then compare greedy token IDs under BI and measure cache blocks,
running/waiting requests, preemptions, and throughput at 128 and 256 offered
requests under the same memory policy across arms. The server runs also cover
mixed prefill and decode, preemption and reuse, cancellation, and live DFlash2
width changes, including `q=1`.
