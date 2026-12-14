# DFlash2 adaptive verification width

This patch targets the vLLM V2 GPU runner at `32f238dfd` (`0.35.0rc1.dev647+g32f238dfd`). To rerun run9 with this revision, start from a fresh pinned vLLM copy. Apply `patch_vllm_dflash.py` before `patch_vllm_dflash_width.py`. For the batch-invariant runs, also apply `patch_vllm_bi.py`. The patchers have disjoint write targets. The width patch validates its write anchors and the pinned scheduler and recurrent-state contracts before replacing any file.

Set `FI_DFL_WIDTH` in the server environment before startup.

| Value | Effect |
| --- | --- |
| Unset, empty, or `0` | Stock verify width and stock graph configuration |
| `auto` | Per-request acceptance estimates with a shared prior and decaying wider probes |
| `+0` | Forced cap of zero for the sweep, with the DFlash2 drafter still configured for seven |
| `1` through `7` | Forced cap of that many scheduled draft slots |

The experiment requires CUDA DFlash2 with `K_max=7`, one bonus token, and TP=PP=DP=1. Use the run6 settings with prefix caching, context parallelism, and stock adaptive verification disabled. Startup raises if an enabled width mode cannot be active. Eligible steps have one resident request, one scheduled request, completed prefill, and exactly one input row plus its scheduled draft slots. New requests, encoder work, requests using vLLM structured output constraints, and KV-transfer connector steps use the stock execution view. The run9 JSON and math prompts use ordinary greedy decoding and are eligible.

## Where the patch acts

| vLLM anchor | Behavior |
| --- | --- |
| `gpu/cudagraph_utils.py`, `ModelCudaGraphManager.__init__` | Passes the optional decode request counts through to the graph manager. |
| `gpu/model_runner.py`, `initialize_kv_cache` and `capture_model` | With a separate FULL decode routine, requests eight uniform target descriptors `(num_reqs, num_tokens, uniform_token_count) = (1, q, q)` for `q=1..8`, alongside any stock multi-request descriptors. Validates the captured C=1 descriptors and logs them at startup. |
| `gpu/model_runner.py`, `execute_model` | Applies the original scheduler updates, then uses a shortened local output for target dispatch and input preparation. The local copy holds the retained draft prefix and the executed row counts. The scheduler output also carries the original next-proposal count and skip flag. |
| `gpu/model_runner.py`, `sample_tokens`, `_get_num_drafted_and_verified`, and `_remove_request` | Carries the width and graph hit across execution and sampling. Reads completed copies of proposed, verified, and sampled counts using the existing output event. Drops request history on removal or preemption. |
| `core/sched/scheduler.py`, `update_from_output` and `core/sched/async_scheduler.py`, `_update_after_schedule` | Uses the existing retirement path. The scheduler releases the original in-flight row reservation, rolls back the original scheduled draft count minus accepted drafts, then retires the returned tokens from async placeholders. |
| `gpu/model_states/mamba_hybrid.py`, `prepare_attn`, `attention/backends/gdn_attn.py`, `build_for_cudagraph_capture`, and `spec_decode/dflash/speculator.py`, `prepare_dflash_inputs` | Uses the stock recurrent metadata path with zero draft slots at `q=1`, preserving the previous accepted offset. Worker rollback and DFlash context use the executed query end and the sampler’s rejected count. |

With `A` accepted draft tokens, the worker advances by `(1 + k_eff) - (k_eff - A) = 1 + A`. The scheduler arrives at the same position by subtracting `original_draft_slots - A` from the original reservation. The zero-cap step uses the ordinary sampler and emits one token. A reserved seven-slot step can therefore report seven proposed, zero verified, and zero accepted.

In run9, the old policy used widths 1–2 on 351 of the first 600 eligible rounds and width 7 on another 82. Those windows cover the prose requests and the start of chat. Each request began with eight wide rounds and fresh 0.8 acceptance estimates for every position. A single rejection then moved the affected estimate by 20% of the error, so early failures could push the width down and keep the suffix unobserved. Untested positions retained their optimistic prior, and fixed 16-round probes paid the full width cost even after prolonged low acceptance.

Auto now starts at width 3, clamped to the available draft slots. During the first eight choices, feedback showing at least three accepted drafts triggers a wide choice so short, high-acceptance requests can move to width 7 quickly. Scheduled wide probes occur at choices 4, 20, 52, 116, and every 128 choices thereafter. Each request starts with a two-observation Beta prior per position. Its mean comes from worker-wide conditional counts with eight seed observations per position. Feedback adds counts through the first rejection or the last verified slot, whichever comes first. Later positions are unobserved. Between probes, auto maximizes expected emitted tokens divided by round time. A narrower width must beat width 3 by more than 3% when width 3 is available, with the same margin applied to the clamped starting width on shorter proposals.

Set `FI_DFL_WIDTH_MS="7.6,8.234,9.219,9.695,10.682,11.063,11.64,12.278"` to override the auto seed. Supply eight positive finite millisecond values in `k_eff` order from 0 through 7. The example is also the default. Widths 1–7 use the final run9 auto estimates. Width 0 uses the forced-zero run’s 131.2 tok/s, about 7.6 ms per one-token round. Completed CUDA event timings from target forward through sampling and the K=7 draft round refine the estimates. Only exact FULL graph rounds with seven reserved slots and seven slots requested for the next proposal contribute.

In auto mode, `FI_DFL_WIDTH_FLOOR=bf16` (the default) clamps each width's estimate to its seed. Set it to `off` to update the exponential moving average without a floor, or to `calib` to let each width update freely for its first 64 valid timed rounds. On sample 64, calibration sets that width's fixed floor to 90% of its EMA. Unmeasured widths keep their seed until their first timing. The `FI_DFL_WIDTH final request=...` entry records the current worker-wide timing table when each measured request is removed, including the observed sample count per width.

Every 200 completed eligible rounds, `FI_DFL_WIDTH stats ...` reports the width histogram, accepted-count histogram, and per-width proposed, verified, accepted, and exact FULL-graph totals for the window. Arrays are indexed from 0 through 7. The `steps` counter is cumulative. Feedback is polled on subsequent worker steps without a host wait.

## Run9 throughput targets

These G4 C=1 targets use the run9 fixed-width results or the previous auto result where it already matched width 7. The width-3 start can cost a small amount on short JSON or math responses.

| Kind | Previous auto (tok/s) | Target (tok/s) | Target width |
| --- | ---: | ---: | ---: |
| Chat | 233 | 243 | 3 |
| Prose | 184 | 203 | 3 |
| Code | 417 | 431 | 7 |
| JSON | 542 | 542 | 7 |
| Math | 531 | 531 | 7 |

## Risks and VM test plan

1. Use the run6 BF16 model, KV, and indexer settings and the G4 `TRITON_ATTN` drafter. Confirm that unset and literal `0` reproduce the stock capture shape and outputs. For each enabled mode, confirm the startup line lists all eight `(1,q,q)` target descriptors. Verify exact FULL replay and width histograms for the `+0`, `1`, …, `7` sweep, including proposed/verified separation in `+0`. Eight graphs can increase startup time and graph memory.
2. With matching `FI_BI_M8`, Triton MoE, and GDN settings, compare every greedy token ID against `nospec_bi` for every cap. Repeat with a temporary VM test override cycling query widths `1→8→3→1` within the same request. Exercise immediate rejection, partial and full acceptance, and EOS or length truncation. Trace GPU computed positions, the scheduler’s computed and placeholder counters, and the next DFlash context anchor in both sync and async scheduling. Check QSA, GDN, and PLE at each width, particularly one-row decode after a wider verify with more than one accepted draft.
3. Check chunked prefill, structured output, request replacement, and out-of-scope server configurations for stock execution. In `auto`, use a long request whose acceptance improves after a low-acceptance span and confirm wider probes can raise the chosen cap. Sweep representative and held-out prompts. Compare fixed-width and auto throughput, tail latency, and graph hits against stock DFlash2 and static DFlash2 K=2/3. The seed costs are estimates, and the K=7 draft path and auto timing events both contribute to round cost.

The rerun passed Python compilation, both BI patch orders, idempotence, and zero writes on missing edit and scheduler anchors on copies of the pinned sources. The CPU harness exercised all eight dispatch descriptors, scheduler rollback with async placeholders and stop truncation, seed validation, stock and inactive mode handling, censored feedback, probe spacing, low- and high-acceptance width selection, and a 200-round stats window. GPU throughput for the revised policy remains unmeasured.
