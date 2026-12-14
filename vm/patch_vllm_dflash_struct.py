#!/usr/bin/env python3
"""Install FI_DFL_STRUCT for vLLM 32f238dfd with the VM's venv Python.

===============================================================================
DESIGN NOTE — FI_DFL_STRUCT (Zero-Extra-Sync Deterministic Hybrid Drafter)
===============================================================================

1. Background & Root-Cause Lessons (Perence V24 §2.6, runs 19-20)
   Our previous suffix hybrid (`vm/patch_vllm_dflash_suffix.py`) regressed by
   -5.6% to -8.3% on smoke and produced `suffix_rounds=0` across all 44 requests
   in runs 19–20 for three distinct reasons:
     (a) Startup-order bug: it lazily read `runner.cudagraph_manager.graphs` on
         vLLM's greedy `_warmup_0_` request *before* `capture_model()` populated
         CUDA graphs, caching `widths=()` forever.
     (b) Host-sync tax (+0.42–0.47 ms/round): calling
         `output.wait_for_sampled_tokens()` inside `sample_tokens(N)` before
         launching the drafter broke vLLM's 1-step async lookahead, exposing
         ~1.75 ms of host scheduling/prep against ~1.3 ms of drafter GPU time.
     (c) Policy & scope limits: restricted to `max_num_reqs == 1`, disabled on
         `structured_outputs`, unconditional overwrite without per-request EMA
         acceptance arbitration, and no JSONL record continuation.

2. Zero-Extra-Sync Architecture (Single-User C=1 and Many-User C=2..64+)
   - NEVER calls `output.wait_for_sampled_tokens()` or `copy_event.synchronize()`
     inside `sample_tokens` (or anywhere in the hot path).
   - Completed `AsyncOutput` buffers are drained solely via non-blocking
     `copy_event.query()` (at `execute_model` before `finish_requests` so final
     request stats are complete, and at the top of `plan_step`).
   - Under vLLM async scheduling (`batch_queue_size=2`), the host already holds
     committed tokens `S_{N-2}` while the GPU is at exact `T = total_len[req]`
     (`S_N`, 1–2 steps ahead). Rather than syncing `S_N` back to the host, the
     host builds a bounded 64-token deterministic continuation `plan` anchored
     at `anchor_pos = len(S_host)` (an initial contiguous deterministic span
     plus `-1`-delimited fixed template segments for JSONL/schema) and uploads
     it asynchronously (`async_tensor_h2d`) on `main_stream`.
   - A tiny Triton kernel (`_fi_struct_apply_kernel`, <15 us on GPU, zero sync;
     bit-exact CPU fallback `_fi_struct_apply_cpu` for CPU tests) runs on
     `main_stream` right after `speculator.propose(...)` and aligns `plan` to
     the GPU's exact `total_len[req_idx]` and `all_token_ids[req_idx, :T]`:
       * Mode 1 (`STANDALONE_SKIP`): checks exact offset `off = T - anchor_pos`
         verified against the last <=4 committed tokens, else matches a fixed
         segment in `plan` (catching GPU progress across variable JSONL fields
         during async lag!), else bounded on-device 4-gram suffix fallback over
         `all_token_ids[:T]`.
       * Mode 2 (`CHAIN_BEHIND_TAIL`): preserves DFlash2's `k_neural` drafts
         and extends slots `[k_neural .. target_width - 1]` by matching the
         virtual tail `[...all_token_ids[:T], draft_tokens[:k_neural]]` against
         `plan` or `all_token_ids[:T]` (min match 3 behind DFlash2 tail).
       * Mode 3 (`PREFIX_FORCE_AND_KEEP`): overwrites 1..3 uniquely forced
         grammar tokens at slots `0..m-1` when aligned, keeping DFlash2 + tail.
   - Safe padding invariant: at TP=1, `VocabParallelEmbedding` indexes directly
     into `F.embedding(input_ids.long())` and asserts on `-1`. Executed draft
     slots NEVER receive `-1` (spare executed slots fall back to `last_sampled`
     or existing DFlash2 drafts, matching vLLM's `NgramGPUSpeculator`); `-1` is
     written ONLY to unexecuted tail slots past a shortened C=1 `execution_view`.

3. Lazy Post-Capture Widths & `FI_DFL_WIDTH` Coordination
   - `GPUModelRunner.capture_model(profile_only=False)` invokes
     `self._fi_dflash_struct.on_capture_complete(self)` *after* target and
     speculator CUDA graphs are captured. Before capture completes, empty graph
     sets are never cached (ignoring `_warmup_0_`).
   - Verify widths are read per batch size `num_reqs` (including padded FULL
     decode graph sizes for multi-user batches) from FULL uniform descriptors.
   - Verify widths > 7 are allowed ONLY when a captured FULL uniform CUDA graph
     actually exists for that width (and `FI_BI_M8 != "1"`); otherwise strictly
     capped at `min(7, num_speculative_steps)`.
   - If `FI_DFL_WIDTH` (`runner._fi_dflash_width`) is active, its live
     `execution_view` is wrapped cleanly at runtime so deterministic/chained
     rounds are never truncated by neural width policies and never pollute
     neural acceptance/`round_ms` EMAs.

4. Three Deterministic Sources + Per-Request EMA Arbitration
   (a) Suffix / n-gram (`_FiStructSuffixIndex`): per-request isolated over
       prompt + generated tokens; 8/4/3-gram hash tables (`deque(maxlen=16)`),
       backward extension up to 128 tokens, `min_match=4` standalone and
       `min_match=3` behind DFlash2 tail.
   (b) JSONL Record Continuation (`_FiJsonlTracker`): 100% token-ID-only (no
       tokenizer on worker). Automatically detects repeating record boundaries
       `(close_tok, open_2gram)`, aligns up to 10 recent records into fixed
       template segments + variable slots, detects exact periodic slots
       (period 1..6 over >= max(2*p, 3) records — e.g. alternating fields or
       4:1 status patterns), wraps across record boundaries (`Seg_last -> Seg_0`),
       and emits `-1`-delimited fixed segments into the 64-token async plan.
   (c) Structured Outputs Forced Tokens (`StructuredOutputManager` +
       `GrammarOutput.fi_forced_tokens`): when `structured_outputs`/JSON schema
       is active, probes `StructuredOutputGrammar` via a reusable 1-row
       `fill_bitmask` popcount==1 check (plus optional `xgrammar`
       `find_jump_forward_string()` tokenized and validated through
       `grammar.validate_tokens`), always rolling back the FSM in `finally:`,
       and delivers `(anchor_pos, forced_tokens)` in `GrammarOutput`.
   - Per-request EMA (`alpha=0.25`) tracks `ema_accept_rate` and
     `ema_accepted_len` per source `("grammar", "jsonl", "suffix", "neural")`.
     Deterministic sources are scored by geometric expected acceptance
     `sum_{j=1..L} q^j`; the highest-scoring source wins. When deterministic
     length >= 4 (at the expected async offset) and viable vs neural EMA,
     DFlash2's query pass is skipped (`num_speculative_tokens=0`, ingest-only
     context KV + `FI_DFL_VOCAB` anchor sync) for the batch; otherwise DFlash2
     runs and deterministic tokens chain behind DFlash2's tail.

5. Losslessness & Batch-Invariant Parity
   - Every drafted token is verified by the target's exact `rejection_sampler`.
   - For `temperature > 0` when `speculator.draft_logits` is active (TP=1),
     modified slots are updated on-device to a Dirac distribution (`0.0` at the
     deterministic token, `-inf` elsewhere, updating `cached_candidate_ids`),
     keeping probabilistic rejection sampling mathematically exact.
   - Under `FI_BI_M8=1` (greedy, `M <= 8`), verify width is capped at 7 and
     output is bit-for-bit token-identical to plain `nospec_bi` decoding.

6. Env Flags & Telemetry
   - `FI_DFL_STRUCT=0/1` (default `0`, active only when `"1"`).
   - Optional: `FI_DFL_STRUCT_MIN_SKIP` (4), `FI_DFL_STRUCT_MIN_MATCH` (4),
     `FI_DFL_STRUCT_TAIL_MATCH` (3), `FI_DFL_STRUCT_MAXK` (15).
   - Round 2: `FI_DFL_STRUCT_GRAMMAR` (default 0 = no scheduler-side
     grammar probing), `FI_DFL_STRUCT_GRAMMAR_FILLS` (16 fill_bitmask calls per
     scheduler step), `FI_DFL_STRUCT_SKIP_SAVE_MS` (0.6 ms credited to rounds
     that skip DFlash2). With FI_DFL_WIDTH at C=1, struct overrides the width
     policy only when its expected tokens/ms on the policy's own round_ms table
     beats the policy's choice by 3% (chained slots use a measured per-slot
     acceptance, prior 0.5 over 4 pseudo-trials). Worker and scheduler host
     ms/round are logged every 2000 rounds/steps.
   - GPU gate: `python3 vm/test_dflash_struct.py --gpu` compares both Triton
     kernels bitwise with their CPU twins on random inputs (exit 0 = pass).
   - Logs startup settings, post-capture widths, and per-request summary:
     rounds, primary source, per-source drafted/accepted counts, DFlash2 skipped
     rounds, and host ms per round.
===============================================================================
"""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_DFL_STRUCT (32f238dfd)"
SCHED_OUTPUT = "v1/core/sched/output.py"
STRUCT_MGR = "v1/structured_output/__init__.py"
SCHEDULER = "v1/core/sched/scheduler.py"
RUNNER = "v1/worker/gpu/model_runner.py"
DFLASH = "v1/worker/gpu/spec_decode/dflash/speculator.py"


# Scheduler-side forced-token extractor shared by structured_output/__init__.py
# and CPU unit tests.
GRAMMAR_HELPER = '''
from os import getenv as _fi_struct_mgr_getenv


def _fi_struct_mgr_log(fmt, *args):
    try:
        logger.info(fmt, *args)
    except NameError:
        pass


def _fi_struct_single_allowed_token(bitmask_row: "np.ndarray", vocab_size: int) -> int:
    """Return the unique allowed token ID if popcount == 1, else -1."""
    if vocab_size <= 0:
        return -1
    u = np.asarray(bitmask_row, dtype=np.int32).view(np.uint32)
    n_words = (vocab_size + 31) >> 5
    if u.size < n_words:
        return -1
    u = u[:n_words]
    rem = vocab_size & 31
    if rem:
        last_word = int(u[n_words - 1]) & ((1 << rem) - 1)
        nz = np.flatnonzero(u[:-1])
        if nz.size > 1:
            return -1
        if nz.size == 1:
            if last_word != 0:
                return -1
            word_idx = int(nz[0])
            word = int(u[word_idx])
        else:
            if last_word == 0:
                return -1
            word_idx = n_words - 1
            word = last_word
    else:
        nz = np.flatnonzero(u)
        if nz.size != 1:
            return -1
        word_idx = int(nz[0])
        word = int(u[word_idx])
    if word == 0 or (word & (word - 1)):
        return -1
    tok = (word_idx << 5) + (word.bit_length() - 1)
    return tok if tok < vocab_size else -1


def _fi_struct_probe_forced_chain(
    grammar: "StructuredOutputGrammar",
    req_id: str,
    probe_mask: "torch.Tensor",
    vocab_size: int,
    max_tokens: int,
    tokenizer=None,
    fill_budget: "list[int] | None" = None,
) -> list[int]:
    """Extract uniquely forced (or jump-forward validated) tokens and roll back.

    `fill_budget` is a one-element list shared across a scheduler step: each
    `fill_bitmask` call (one full-vocab FSM mask) spends one unit, and probing
    stops when it reaches 0, bounding the scheduler-thread cost.
    """
    forced: list[int] = []
    advanced = 0
    try:
        while len(forced) < max_tokens and not grammar.is_terminated():
            if fill_budget is not None:
                if fill_budget[0] <= 0:
                    break
                fill_budget[0] -= 1
            if hasattr(probe_mask, "zero_"):
                probe_mask.zero_()
            else:
                probe_mask.fill(0)
            grammar.fill_bitmask(probe_mask, 0)
            row_np = (
                probe_mask[0].numpy()
                if hasattr(probe_mask, "numpy")
                else np.asarray(probe_mask[0], dtype=np.int32)
            )
            tok = _fi_struct_single_allowed_token(row_np, vocab_size)
            if tok >= 0:
                if not grammar.accept_tokens(req_id, [tok]):
                    break
                forced.append(tok)
                advanced += 1
                continue

            # Optional BPE jump-forward hint (e.g. xgrammar) validated strictly
            # through the grammar FSM so only grammar-legal tokens are proposed.
            matcher = getattr(grammar, "matcher", None)
            jf_fn = getattr(matcher, "find_jump_forward_string", None)
            if jf_fn is None or tokenizer is None:
                break
            jf_str = jf_fn()
            if not isinstance(jf_str, str) or not jf_str:
                break
            try:
                cand_ids = tokenizer.encode(jf_str, add_special_tokens=False)
            except Exception:
                break
            if not cand_ids:
                break
            progressed = 0
            for cid in cand_ids:
                if len(forced) >= max_tokens or grammar.is_terminated():
                    break
                if not grammar.accept_tokens(req_id, [int(cid)]):
                    break
                forced.append(int(cid))
                advanced += 1
                progressed += 1
            if progressed == 0:
                break
    finally:
        if advanced > 0:
            grammar.rollback(advanced)
    return forced
'''


STRUCT_MGR_METHOD = '''
    def fi_extract_forced_tokens(
        self,
        requests: dict[str, "Request"],
        structured_output_request_ids: list[str],
        scheduled_spec_decode_tokens: dict[str, list[int]],
        max_tokens: int = 24,
    ) -> dict[str, tuple[int, list[int]]] | None:
        """Probe grammar FSMs for forced token chains without mutating state.

        Off unless FI_DFL_STRUCT_GRAMMAR=1. Each step may spend at most
        FI_DFL_STRUCT_GRAMMAR_FILLS (default 16) `fill_bitmask` calls in total
        across all structured requests; scheduler host time is logged.
        """
        if _fi_struct_mgr_getenv("FI_DFL_STRUCT") != "1":
            return None
        if _fi_struct_mgr_getenv("FI_DFL_STRUCT_GRAMMAR", "0") != "1":
            return None
        if not structured_output_request_ids:
            return None
        from time import perf_counter as _fi_struct_mgr_clock

        t_start = _fi_struct_mgr_clock()
        budget_total = int(_fi_struct_mgr_getenv("FI_DFL_STRUCT_GRAMMAR_FILLS", "16"))
        fill_budget = [max(0, budget_total)]
        try:
            return self._fi_extract_forced_tokens_inner(
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
                max_tokens,
                fill_budget,
            )
        finally:
            stats = getattr(self, "_fi_struct_probe_stats", None)
            if stats is None:
                stats = self._fi_struct_probe_stats = [0, 0, 0.0]
            stats[0] += 1
            stats[1] += max(0, budget_total) - fill_budget[0]
            stats[2] += _fi_struct_mgr_clock() - t_start
            if stats[0] % 2000 == 0:
                _fi_struct_mgr_log(
                    "FI_DFL_STRUCT grammar probe: steps=%d fill_bitmask=%d "
                    "host_ms_per_step=%.4f",
                    stats[0],
                    stats[1],
                    1000.0 * stats[2] / stats[0],
                )

    def _fi_extract_forced_tokens_inner(
        self,
        requests,
        structured_output_request_ids,
        scheduled_spec_decode_tokens,
        max_tokens,
        fill_budget,
    ):
        vocab_size = self.vllm_config.model_config.get_vocab_size()
        probe_mask = getattr(self, "_fi_struct_probe_mask", None)
        if probe_mask is None:
            probe_mask = allocate_token_bitmask(1, vocab_size)
            self._fi_struct_probe_mask = probe_mask
        tokenizer = getattr(self, "tokenizer", None)
        result: dict[str, tuple[int, list[int]]] = {}
        for req_id in structured_output_request_ids:
            request = requests.get(req_id)
            if request is None:
                continue
            structured_req = request.structured_output_request
            if structured_req is None:
                continue
            grammar = structured_req.grammar
            if grammar is None or isinstance(grammar, Exception) or grammar.is_terminated():
                continue
            bounds = self._get_constraint_bounds(request, ())
            if bounds.constraint_start != 0:
                continue
            anchor_pos = request.num_tokens
            if fill_budget[0] <= 0:
                break
            forced_now = _fi_struct_probe_forced_chain(
                grammar, req_id, probe_mask, vocab_size, max_tokens, tokenizer, fill_budget
            )
            best_anchor, best_forced = anchor_pos, forced_now
            req_tokens = scheduled_spec_decode_tokens.get(req_id)
            if req_tokens and len(best_forced) < 4:
                unpadded = strip_speculative_padding(req_tokens)
                if unpadded:
                    advanced_drafts = 0
                    try:
                        for dt in unpadded:
                            if grammar.is_terminated():
                                break
                            if grammar.accept_tokens(req_id, [int(dt)]):
                                advanced_drafts += 1
                            else:
                                break
                        if advanced_drafts > 0:
                            forced_after = _fi_struct_probe_forced_chain(
                                grammar,
                                req_id,
                                probe_mask,
                                vocab_size,
                                max_tokens,
                                tokenizer,
                                fill_budget,
                            )
                            if len(forced_after) > len(best_forced):
                                best_anchor = anchor_pos + advanced_drafts
                                best_forced = forced_after
                    finally:
                        if advanced_drafts > 0:
                            grammar.rollback(advanced_drafts)
            if best_forced:
                result[req_id] = (best_anchor, best_forced)
        return result or None
'''


# Worker-side runtime code shared verbatim by model_runner.py and CPU tests.
RUNTIME = '''
from collections import deque as _FiStructDeque
from dataclasses import dataclass as _fi_struct_dataclass
from dataclasses import field as _fi_struct_field
from difflib import SequenceMatcher as _FiStructSeqMatcher
from os import getenv as _fi_struct_getenv
from time import perf_counter as _fi_struct_clock

try:
    from vllm.triton_utils import HAS_TRITON as _FI_STRUCT_HAS_TRITON
    from vllm.triton_utils import tl as _fi_struct_tl
    from vllm.triton_utils import triton as _fi_struct_triton
except Exception:
    _FI_STRUCT_HAS_TRITON = False
    _fi_struct_tl = None
    _fi_struct_triton = None


_FI_STRUCT_PLAN_CAP = 64
_FI_STRUCT_MODE_NOOP = 0
_FI_STRUCT_MODE_STANDALONE = 1
_FI_STRUCT_MODE_CHAIN = 2
_FI_STRUCT_MODE_FORCE_PREFIX = 3

_FI_STRUCT_SOURCES = ("grammar", "jsonl", "suffix", "chain", "neural")
_FI_STRUCT_LOG_SOURCES = ("grammar", "jsonl", "suffix", "chain", "neural")
_FI_STRUCT_EMA_ALPHA = 0.25
# Chained-slot prior: one deterministic slot behind DFlash2's tail is accepted
# half the time until measured (weight = pseudo-trials).
_FI_STRUCT_CHAIN_PRIOR = 0.5
_FI_STRUCT_CHAIN_PRIOR_WEIGHT = 4.0
# Rounds that skip DFlash2 save its query pass (run 20: 0.72 ms on G4).
_FI_STRUCT_SKIP_SAVE_MS = float(_fi_struct_getenv("FI_DFL_STRUCT_SKIP_SAVE_MS", "0.6"))
# Required speed margin before struct overrides FI_DFL_WIDTH's verify width.
_FI_STRUCT_WIDTH_MARGIN = 1.03
_FI_STRUCT_HOST_LOG_EVERY = 2000


def _fi_struct_single_bit_tok(bitmask_row, vocab_size: int) -> int:
    if vocab_size <= 0:
        return -1
    u = np.asarray(bitmask_row, dtype=np.int32).view(np.uint32)
    n_words = (vocab_size + 31) >> 5
    if u.size < n_words:
        return -1
    u = u[:n_words]
    rem = vocab_size & 31
    if rem:
        last_word = int(u[n_words - 1]) & ((1 << rem) - 1)
        nz = np.flatnonzero(u[:-1])
        if nz.size > 1:
            return -1
        if nz.size == 1:
            if last_word != 0:
                return -1
            word_idx = int(nz[0])
            word = int(u[word_idx])
        else:
            if last_word == 0:
                return -1
            word_idx = n_words - 1
            word = last_word
    else:
        nz = np.flatnonzero(u)
        if nz.size != 1:
            return -1
        word_idx = int(nz[0])
        word = int(u[word_idx])
    if word == 0 or (word & (word - 1)):
        return -1
    tok = (word_idx << 5) + (word.bit_length() - 1)
    return tok if tok < vocab_size else -1


def _fi_struct_expected_accept(rate: float, length: int) -> float:
    """Geometric survival expectation sum_{j=1..length} rate^j."""
    if length <= 0 or rate <= 0.0:
        return 0.0
    if rate >= 0.999999:
        return float(length)
    return rate * (1.0 - rate ** length) / (1.0 - rate)


class _FiStructSuffixIndex:
    """Per-request exact 3/4/8-gram index over prompt + generated tokens."""

    def __init__(self):
        self.tokens: list[int] = []
        self.tables: dict[int, dict[tuple[int, ...], _FiStructDeque]] = {
            3: {},
            4: {},
            8: {},
        }

    def extend(self, tokens) -> None:
        toks = self.tokens
        t3, t4, t8 = self.tables[3], self.tables[4], self.tables[8]
        for token in tokens:
            tok = int(token)
            toks.append(tok)
            end = len(toks)
            if end >= 3:
                k3 = (toks[end - 3], toks[end - 2], toks[end - 1])
                d = t3.get(k3)
                if d is None:
                    d = t3[k3] = _FiStructDeque(maxlen=16)
                d.append(end)
            if end >= 4:
                k4 = (toks[end - 4], toks[end - 3], toks[end - 2], toks[end - 1])
                d = t4.get(k4)
                if d is None:
                    d = t4[k4] = _FiStructDeque(maxlen=16)
                d.append(end)
            if end >= 8:
                k8 = tuple(toks[end - 8 : end])
                d = t8.get(k8)
                if d is None:
                    d = t8[k8] = _FiStructDeque(maxlen=16)
                d.append(end)

    def has_tail_repeat(self, n: int = 3) -> bool:
        """O(1) necessary condition for any match of length >= n at the tail:
        the last min(n, 4)-gram occurs earlier in this request."""
        toks = self.tokens
        end = len(toks)
        key_len = 3 if n <= 3 else 4
        if end < key_len + 1:
            return False
        cands = self.tables[key_len].get(tuple(toks[end - key_len : end]))
        return bool(cands) and (len(cands) > 1 or cands[-1] != end)

    def propose(
        self,
        limit: int,
        min_match: int = 4,
        min_copy: int = 1,
        extra_tail: tuple[int, ...] | list[int] = (),
    ) -> tuple[list[int], int]:
        """Return (continuation_tokens, matched_length) without mutating index."""
        if limit <= 0 or min_copy <= 0:
            return [], 0
        tokens = self.tokens
        base_len = len(tokens)
        extra_len = len(extra_tail)
        virt_end = base_len + extra_len
        if virt_end < min_match:
            return [], 0

        def _get(idx: int) -> int:
            return tokens[idx] if idx < base_len else int(extra_tail[idx - base_len])

        key_lens = (8, 4) if min_match >= 4 else (8, 4, 3)
        best_length, best_end = 0, 0
        for key_len in key_lens:
            if virt_end < key_len:
                continue
            if extra_len == 0:
                key = tuple(tokens[base_len - key_len : base_len])
            elif extra_len >= key_len:
                key = tuple(int(x) for x in extra_tail[extra_len - key_len : extra_len])
            else:
                key = tuple(tokens[base_len - (key_len - extra_len) : base_len]) + tuple(
                    int(x) for x in extra_tail
                )
            cands = self.tables[key_len].get(key)
            if not cands:
                continue
            for previous in reversed(cands):
                if previous == virt_end:
                    continue
                avail = min(base_len, previous + limit) - previous
                if avail < min_copy:
                    continue
                length = key_len
                max_match = min(previous, virt_end, 128)
                while length < max_match and (
                    tokens[previous - length - 1] == _get(virt_end - length - 1)
                ):
                    length += 1
                if length > best_length:
                    best_length, best_end = length, previous
        if best_length < min_match:
            return [], 0
        return tokens[best_end : min(base_len, best_end + limit)], best_length


class _FiJsonlTracker:
    """Token-ID-only repeated JSONL / structured record continuation tracker.

    Detects repeating record boundaries `(close_tok, open_2gram)` in generated
    output, decomposes recent complete records into alternating fixed template
    segments and variable slots, detects exact periodic slots (periods 1..6),
    and proposes remaining fixed/periodic tokens across line boundaries.
    """

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.boundary: tuple[int, tuple[int, int]] | None = None
        self.fixed_segs: list[list[int]] = []
        self.slot_values: list[list[list[int]]] = []
        self.slot_periods: list[int] = []
        self.slot_max_lens: list[int] = []
        self.slot_avg_lens: list[int] = []
        self.slot_seen_tokens: list[set[int]] = []
        self.cur_start: int = prompt_len
        self.last_complete_end: int = prompt_len
        self.num_records: int = 0
        self.template_version: int = 0
        self._last_scan_len: int = 0

    @staticmethod
    def _diff_two(a: list[int], b: list[int]) -> list[list[int]]:
        sm = _FiStructSeqMatcher(None, a, b, autojunk=False)
        segs: list[list[int]] = []
        for i, _j, size in sm.get_matching_blocks():
            if size > 0:
                segs.append(a[i : i + size])
        return segs

    @staticmethod
    def _align_segs_in_record(
        record: list[int], segs: list[list[int]]
    ) -> list[tuple[int, int]] | None:
        """Locate every fixed segment sequentially inside `record`."""
        spans: list[tuple[int, int]] = []
        pos = 0
        n = len(record)
        for seg in segs:
            slen = len(seg)
            first = seg[0]
            found = -1
            limit = n - slen + 1
            idx = pos
            while idx < limit:
                if record[idx] == first and record[idx : idx + slen] == seg:
                    found = idx
                    break
                idx += 1
            if found < 0:
                return None
            spans.append((found, found + slen))
            pos = found + slen
        return spans

    @classmethod
    def _build_template(
        cls, records: list[list[int]]
    ) -> tuple[list[list[int]], list[list[list[int]]], list[int], list[int], list[set[int]]] | None:
        if len(records) < 2:
            return None
        recent = records[-10:]
        segs = cls._diff_two(recent[-2], recent[-1])
        if not segs:
            return None

        # Refine fixed segments against earlier records (backwards, newest first
        # so .reverse() restores exact chronological order R_0 .. R_{m-1}).
        aligned_records: list[list[int]] = [recent[-1], recent[-2]]
        for rec in reversed(recent[:-2]):
            if cls._align_segs_in_record(rec, segs) is not None:
                aligned_records.append(rec)
                continue
            # Intersect each segment with `rec` via SequenceMatcher.
            sm = _FiStructSeqMatcher(None, recent[-1], rec, autojunk=False)
            rec_matches = [recent[-1][i : i + sz] for i, _j, sz in sm.get_matching_blocks() if sz > 0]
            if not rec_matches:
                break
            flat_rec_fixed = [t for blk in rec_matches for t in blk]
            if len(flat_rec_fixed) < 0.45 * len(rec):
                break
            new_segs: list[list[int]] = []
            r_pos = 0
            for seg in segs:
                sub = _FiStructSeqMatcher(None, seg, rec[r_pos:], autojunk=False)
                for i, j, sz in sub.get_matching_blocks():
                    if sz > 0:
                        new_segs.append(seg[i : i + sz])
                        r_pos = r_pos + j + sz
            if not new_segs:
                break
            # Keep refinement only if it still aligns recent[-2] and recent[-1].
            if (
                cls._align_segs_in_record(recent[-2], new_segs) is not None
                and cls._align_segs_in_record(recent[-1], new_segs) is not None
            ):
                segs = new_segs
                aligned_records.append(rec)
            else:
                break

        aligned_records.reverse()
        total_fixed = sum(len(s) for s in segs)
        avg_len = sum(len(r) for r in aligned_records) / len(aligned_records)
        if avg_len < 8.0 or (total_fixed / avg_len) < 0.45:
            return None
        long_segs = sum(1 for s in segs if len(s) >= 2)
        max_seg = max(len(s) for s in segs)
        if long_segs < 2 and max_seg < 6:
            return None

        # Extract variable slot histories across aligned records.
        # Slot i sits between segs[i] and segs[i + 1] (num_slots = len(segs) - 1).
        # Also require segs[0] to start at index 0 and segs[-1] to reach the end
        # of recent[-1] (standard for record-boundary-split JSONL lines).
        num_slots = len(segs) - 1
        slot_values: list[list[list[int]]] = [[] for _ in range(num_slots)]
        for rec in aligned_records:
            spans = cls._align_segs_in_record(rec, segs)
            if spans is None:
                return None
            if spans[0][0] != 0 or spans[-1][1] != len(rec):
                return None
            for si in range(num_slots):
                slot_values[si].append(rec[spans[si][1] : spans[si + 1][0]])

        slot_periods: list[int] = []
        slot_max_lens: list[int] = []
        slot_avg_lens: list[int] = []
        slot_seen: list[set[int]] = []
        for vals in slot_values:
            max_l = max((len(v) for v in vals), default=0)
            avg_l = max(1, int(round(sum(len(v) for v in vals) / max(len(vals), 1))))
            slot_max_lens.append(max_l)
            slot_avg_lens.append(avg_l)
            seen: set[int] = set()
            for v in vals:
                seen.update(v)
            slot_seen.append(seen)
            period = 0
            n_vals = len(vals)
            for p in (1, 2, 3, 4, 5, 6):
                if n_vals < max(2 * p, 3):
                    continue
                if all(vals[k] == vals[k - p] for k in range(p, n_vals)):
                    period = p
                    break
            slot_periods.append(period)
        return segs, slot_values, slot_periods, slot_max_lens, slot_avg_lens, slot_seen

    def _split_with_boundary(
        self, gen: list[int], close_tok: int, open_2gram: tuple[int, int]
    ) -> tuple[list[list[int]], int, int]:
        n = len(gen)
        w_start = max(0, n - 768)
        a, b = open_2gram
        starts: list[int] = []
        i = w_start
        while i + 1 < n:
            if gen[i] == a and gen[i + 1] == b:
                if not starts:
                    if i == w_start or gen[i - 1] == close_tok or i <= w_start + 8:
                        starts.append(i)
                        i += 8
                        continue
                elif gen[i - 1] == close_tok and (i - starts[-1]) >= 8:
                    starts.append(i)
                    i += 8
                    continue
            i += 1
        if not starts:
            return [], n, n
        records: list[list[int]] = []
        for j in range(len(starts) - 1):
            rec = gen[starts[j] : starts[j + 1]]
            if 8 <= len(rec) <= 256:
                records.append(rec)
            else:
                records.clear()
        last_s = starts[-1]
        if gen[-1] == close_tok and 8 <= (n - last_s) <= 256:
            records.append(gen[last_s:n])
            return records, n, n
        if (
            (n - last_s) >= 9
            and gen[n - 2] == close_tok
            and gen[n - 1] == a
            and 8 <= (n - 1 - last_s) <= 256
        ):
            records.append(gen[last_s : n - 1])
            return records, n - 1, n - 1
        return records, last_s, last_s

    def update(self, all_tokens: list[int]) -> None:
        gen_len = len(all_tokens) - self.prompt_len
        if gen_len < 16:
            return
        gen = all_tokens[self.prompt_len :]

        if self.boundary is not None:
            close_tok, open_2gram = self.boundary
            records, cur_off, complete_end = self._split_with_boundary(
                gen, close_tok, open_2gram
            )
            cur_len = gen_len - cur_off
            if len(records) >= 2 and cur_len <= 320:
                self.cur_start = self.prompt_len + cur_off
                abs_complete_end = self.prompt_len + complete_end
                if abs_complete_end != self.last_complete_end or not self.fixed_segs:
                    lens = [len(r) for r in records[-6:]]
                    if max(lens) <= 2 * min(lens) + 8:
                        tpl = self._build_template(records)
                        if tpl is not None:
                            old_sig = (self.fixed_segs, self.slot_periods)
                            (
                                self.fixed_segs,
                                self.slot_values,
                                self.slot_periods,
                                self.slot_max_lens,
                                self.slot_avg_lens,
                                self.slot_seen_tokens,
                            ) = tpl
                            if (self.fixed_segs, self.slot_periods) != old_sig:
                                self.template_version += 1
                            self.last_complete_end = abs_complete_end
                            self.num_records = len(records)
                            return
                else:
                    return
            # Structure broke or drifted far past a record length: unlock.
            self.boundary = None
            self.fixed_segs = []

        # Throttle fresh boundary scans on non-JSONL text.
        if gen_len - self._last_scan_len < 4:
            return
        self._last_scan_len = gen_len

        w_start = max(0, gen_len - 640)
        window = gen[w_start:]
        wlen = len(window)
        by_bigram: dict[tuple[int, int], list[int]] = {}
        for idx in range(wlen - 1):
            bg = (window[idx], window[idx + 1])
            lst = by_bigram.get(bg)
            if lst is None:
                by_bigram[bg] = [idx]
            elif idx - lst[-1] >= 8:
                lst.append(idx)

        # Prefer earliest repeating record-start bigram.
        candidates = [
            (positions[0], bg, positions)
            for bg, positions in by_bigram.items()
            if len(positions) >= 2 and 8 <= (positions[1] - positions[0]) <= 256
        ]
        candidates.sort(key=lambda item: item[0])

        for _first, bg, positions in candidates[:16]:
            p1 = positions[1]
            if p1 <= 0:
                continue
            close_tok = window[p1 - 1]
            records, cur_off, complete_end = self._split_with_boundary(
                gen, close_tok, bg
            )
            if len(records) < 2:
                continue
            lens = [len(r) for r in records[-6:]]
            if max(lens) > 2 * min(lens) + 8:
                continue
            tpl = self._build_template(records)
            if tpl is not None:
                self.boundary = (close_tok, bg)
                (
                    self.fixed_segs,
                    self.slot_values,
                    self.slot_periods,
                    self.slot_max_lens,
                    self.slot_avg_lens,
                    self.slot_seen_tokens,
                ) = tpl
                self.cur_start = self.prompt_len + cur_off
                self.last_complete_end = self.prompt_len + complete_end
                self.num_records = len(records)
                self.template_version += 1
                return

    @property
    def active(self) -> bool:
        return bool(self.fixed_segs)

    def _predict_slot(self, slot_idx: int, record_offset: int) -> list[int] | None:
        period = self.slot_periods[slot_idx]
        if period <= 0:
            return None
        vals = self.slot_values[slot_idx]
        idx = len(vals) + record_offset - period
        while idx >= len(vals):
            idx -= period
        if idx < 0:
            return None
        return vals[idx]

    def _emit_from(self, seg_idx: int, seg_off: int, limit: int) -> list[int]:
        """Emit contiguous fixed + periodic tokens starting at (seg_idx, seg_off)."""
        out: list[int] = []
        segs = self.fixed_segs
        num_segs = len(segs)
        rec_off = 0
        si = seg_idx
        off = seg_off
        while len(out) < limit:
            seg = segs[si]
            take = min(limit - len(out), len(seg) - off)
            if take > 0:
                out.extend(seg[off : off + take])
            if len(out) >= limit:
                break
            if si < num_segs - 1:
                pred = self._predict_slot(si, rec_off)
                if pred is None:
                    break
                take_p = min(limit - len(out), len(pred))
                if take_p > 0:
                    out.extend(pred[:take_p])
                si += 1
                off = 0
            else:
                # Wrap seamlessly from end of record into start of next record!
                rec_off += 1
                si = 0
                off = 0
        return out

    def _locate_cursor(self, cur: list[int]) -> tuple[str, int, int]:
        """Locate `cur` in the record template.

        Returns:
          ("seg", seg_idx, seg_off)   -> inside fixed segment `seg_idx` at `seg_off`
          ("slot", slot_idx, 0)       -> right at start of variable slot `slot_idx`
          ("in_slot", slot_idx, dist) -> inside variable slot `slot_idx` (`dist` tokens in)
          ("none", -1, 0)             -> does not align with template
        """
        segs = self.fixed_segs
        num_segs = len(segs)
        if not cur:
            return ("seg", 0, 0)
        pos = 0
        clen = len(cur)
        for si in range(num_segs):
            seg = segs[si]
            slen = len(seg)
            rem = clen - pos
            if rem <= 0:
                return ("seg", si, 0)
            if rem < slen:
                if cur[pos:] == seg[:rem]:
                    return ("seg", si, rem)
                return ("none", -1, 0)
            if cur[pos : pos + slen] != seg:
                return ("none", -1, 0)
            pos += slen
            if si == num_segs - 1:
                if pos == clen:
                    return ("seg", 0, 0)
                return ("none", -1, 0)
            if pos == clen:
                return ("slot", si, 0)
            next_seg = segs[si + 1]
            nlen = len(next_seg)
            max_slot = self.slot_max_lens[si] + 8
            found_full = -1
            scan_limit = min(clen - nlen + 1, pos + max_slot + 1)
            for j in range(pos, scan_limit):
                if cur[j] == next_seg[0] and cur[j : j + nlen] == next_seg:
                    found_full = j
                    break
            if found_full >= 0:
                pos = found_full
                continue
            max_pref = min(nlen - 1, clen - pos)
            for m in range(max_pref, 0, -1):
                if (clen - m - pos) > max_slot:
                    continue
                if cur[clen - m :] == next_seg[:m]:
                    if m >= 2 or (
                        nlen >= 2 and next_seg[0] not in self.slot_seen_tokens[si]
                    ):
                        return ("seg", si + 1, m)
            if (clen - pos) <= max_slot:
                return ("in_slot", si, clen - pos)
            return ("none", -1, 0)
        return ("none", -1, 0)

    def at_variable_slot(self, all_tokens: list[int]) -> bool:
        """True if current position is at a non-periodic changing variable slot."""
        if not self.fixed_segs:
            return False
        cur = all_tokens[self.cur_start :]
        kind, idx, _off = self._locate_cursor(cur)
        if kind in ("slot", "in_slot") and 0 <= idx < len(self.slot_periods):
            return self.slot_periods[idx] == 0
        return False

    def guaranteed_async_span(
        self, all_tokens: list[int], lo_off: int, hi_off: int, min_rem: int
    ) -> list[int]:
        """Return remaining fixed tokens after `hi_off` iff BOTH `lo_off` and `hi_off`
        land inside the SAME contiguous fixed/periodic span (no unknown variable slot
        between `lo_off` and `hi_off`) with >= `min_rem` tokens left after `hi_off`.
        """
        if not self.fixed_segs or lo_off <= 0 or hi_off < lo_off:
            return []
        cur = all_tokens[self.cur_start :]
        kind, idx, off = self._locate_cursor(cur)
        if kind == "none":
            return []
        segs = self.fixed_segs
        num_segs = len(segs)
        # Step token-by-token (hi_off <= 32, < 2 us) tracking span IDs across unknown slots.
        state = "seg" if kind == "seg" else "slot"
        si = idx
        soff = off if kind != "slot" else 0
        rec_off = 0
        span_id = 0
        lo_span = -1
        for step_i in range(hi_off):
            if state == "seg":
                if step_i == lo_off:
                    lo_span = span_id
                soff += 1
                if soff >= len(segs[si]):
                    if si < num_segs - 1:
                        state, soff = "slot", 0
                    else:
                        rec_off += 1
                        state, si, soff = "seg", 0, 0
            else:
                pred = self._predict_slot(si, rec_off)
                if pred is not None:
                    if step_i == lo_off:
                        lo_span = span_id
                    soff += 1
                    if soff >= len(pred):
                        state, si, soff = "seg", si + 1, 0
                else:
                    # Unknown variable slot breaks contiguous span!
                    span_id += 1
                    if step_i >= lo_off:
                        return []
                    slen = max(1, self.slot_avg_lens[si])
                    soff += 1
                    if soff >= slen:
                        span_id += 1
                        state, si, soff = "seg", si + 1, 0
        if lo_span < 0:
            # lo_off == hi_off
            lo_span = span_id
        if state == "slot" and self._predict_slot(si, rec_off) is None:
            return []
        if span_id != lo_span:
            return []
        if state == "seg":
            rem = self._emit_from(si, soff, 32)
        else:
            pred = self._predict_slot(si, rec_off)
            rem = list(pred[soff:]) + self._emit_from(si + 1, 0, 32)
        return rem[:32] if len(rem) >= min_rem else []

    def propose(
        self,
        all_tokens: list[int],
        limit: int,
        extra_tail: tuple[int, ...] | list[int] = (),
    ) -> list[int]:
        """Propose next contiguous fixed/periodic tokens for the current record."""
        if not self.fixed_segs or limit <= 0:
            return []
        cur = list(all_tokens[self.cur_start :])
        if extra_tail:
            cur.extend(int(t) for t in extra_tail)
            if self.boundary is not None:
                close_tok, (a, b) = self.boundary
                for idx in range(len(cur) - 1, 0, -1):
                    if cur[idx - 1] == close_tok and cur[idx] == a and (
                        idx + 1 == len(cur) or cur[idx + 1] == b
                    ):
                        cur = cur[idx:]
                        break
                else:
                    if cur and cur[-1] == close_tok and len(cur) >= 8:
                        cur = []

        kind, idx, off = self._locate_cursor(cur)
        if kind == "seg":
            return self._emit_from(idx, off, limit)
        if kind == "slot":
            pred = self._predict_slot(idx, 0)
            if pred is None:
                return []
            out = list(pred[:limit])
            if len(out) < limit:
                out.extend(self._emit_from(idx + 1, 0, limit - len(out)))
            return out
        return []

    def template_plan_segments(self, max_tokens: int = _FI_STRUCT_PLAN_CAP) -> list[int]:
        """Pack fixed/periodic record segments delimited by -1 for async GPU match."""
        if not self.fixed_segs:
            return []
        packed: list[int] = []
        segs = self.fixed_segs
        num_segs = len(segs)
        # Emit chained chunks across predictable slots, delimited by -1 at unknown slots.
        chunks: list[list[int]] = []
        cur_chunk: list[int] = []
        for si in range(num_segs):
            cur_chunk.extend(segs[si])
            if si < num_segs - 1:
                pred = self._predict_slot(si, 0)
                if pred is not None:
                    cur_chunk.extend(pred)
                else:
                    if cur_chunk:
                        chunks.append(cur_chunk)
                        cur_chunk = []
        # Append wrap-around `segs[0]` onto the final chunk so cross-line matches work!
        cur_chunk.extend(segs[0])
        if cur_chunk:
            chunks.append(cur_chunk)
        for ci, chunk in enumerate(chunks):
            if ci > 0 and len(packed) < max_tokens:
                packed.append(-1)
            rem = max_tokens - len(packed)
            if rem <= 0:
                break
            packed.extend(chunk[:rem])
        return packed


@_fi_struct_dataclass
class _FiStructProposal:
    source: str
    width: int
    dflash_skipped: bool = False
    # Neural (DFlash2) prefix length kept before chained deterministic slots.
    k_neural: int = 0


@_fi_struct_dataclass
class _FiStructPendingFeedback:
    copy_event: object
    sampled_np: object
    num_sampled_np: object
    items: list[tuple[str, str | None, int, int, int, int]]


@_fi_struct_dataclass
class _FiStructStepPlan:
    orig_num_spec_tokens: int
    neural_budget: int
    publish_width: int
    skip_dflash: bool
    modes: list[int]
    k_neurals: list[int]
    target_widths: list[int]
    pad_tail_minus1: list[int]
    anchor_positions: list[int]
    contig_lens: list[int]
    plan_lens: list[int]
    plan_rows: list[list[int]]
    req_proposals: list[tuple[str, _FiStructProposal]]
    host_start_s: float


class _FiStructRequest:
    def __init__(
        self,
        req_id: str,
        prefix,
        prompt_len: int,
        max_seq_len: int,
        temperature: float,
        has_structured_output: bool,
    ):
        self.req_id = req_id
        self.prompt_len = min(int(prompt_len), len(prefix))
        self.max_seq_len = int(max_seq_len)
        self.temperature = float(temperature)
        self.has_structured_output = bool(has_structured_output)
        self.suffix = _FiStructSuffixIndex()
        self.suffix.extend(prefix)
        self.jsonl = _FiJsonlTracker(self.prompt_len)
        if len(self.suffix.tokens) > self.prompt_len:
            self.jsonl.update(self.suffix.tokens)

        self.in_flight_proposal: _FiStructProposal | None = None
        self.next_verify_width: int = 0
        self.pending_steps: int = 0
        self.pending_est_tokens: int = 0
        self.pending_max_tokens: int = 0

        self.rounds: dict[str, int] = {s: 0 for s in _FI_STRUCT_LOG_SOURCES}
        self.drafted: dict[str, int] = {s: 0 for s in _FI_STRUCT_LOG_SOURCES}
        self.accepted: dict[str, int] = {s: 0 for s in _FI_STRUCT_LOG_SOURCES}
        self.dflash_skipped_rounds: int = 0
        self.host_s: float = 0.0

        # Per-request EMA of acceptance rate and accepted length per source.
        self.ema_rate: dict[str, float] = {
            "grammar": 0.99,
            "jsonl": 0.92,
            "suffix": 0.85,
            "chain": 0.65,
            "neural": 0.45,
        }
        self.ema_len: dict[str, float] = {
            "grammar": 6.5,
            "jsonl": 5.5,
            "suffix": 4.5,
            "chain": 4.0,
            "neural": 2.5,
        }
        self.ema_obs: dict[str, int] = {s: 0 for s in _FI_STRUCT_SOURCES}
        self._seen_jsonl_ver: int = self.jsonl.template_version
        # Per-slot acceptance of chained slots, conditional on reaching them
        # (i.e. on every neural slot before them being accepted).
        self.chain_slot_accepted: int = 0
        self.chain_slot_trials: int = 0

    def chain_rate(self) -> float:
        """Beta-smoothed per-slot acceptance of chained deterministic slots."""
        w = _FI_STRUCT_CHAIN_PRIOR_WEIGHT
        return (self.chain_slot_accepted + w * _FI_STRUCT_CHAIN_PRIOR) / (
            self.chain_slot_trials + w
        )

    def ingest_committed(
        self,
        sampled: list[int],
        source: str | None,
        drafted_width: int,
        k_neural: int = 0,
    ) -> None:
        if sampled:
            self.suffix.extend(sampled)
            self.jsonl.update(self.suffix.tokens)
            if self.jsonl.template_version != self._seen_jsonl_ver:
                self._seen_jsonl_ver = self.jsonl.template_version
                # Template refined (e.g. learned a new periodic slot): refresh EMA.
                self.ema_rate["jsonl"] = max(self.ema_rate["jsonl"], 0.88)
                self.ema_len["jsonl"] = max(self.ema_len["jsonl"], 5.0)
                self.ema_obs["jsonl"] = min(self.ema_obs["jsonl"], 1)
        if source is not None and sampled and drafted_width > 0:
            acc = max(0, min(len(sampled) - 1, drafted_width))
            if source == "chain" and 0 <= k_neural < drafted_width and acc >= k_neural:
                # Chained slots were reached: count trials up to the first rejection.
                chained = drafted_width - k_neural
                self.chain_slot_accepted += acc - k_neural
                self.chain_slot_trials += min(acc - k_neural + 1, chained)
            self.rounds[source] = self.rounds.get(source, 0) + 1
            self.drafted[source] = self.drafted.get(source, 0) + drafted_width
            self.accepted[source] = self.accepted.get(source, 0) + acc
            if source in self.ema_rate:
                rate = acc / float(drafted_width)
                a = _FI_STRUCT_EMA_ALPHA
                self.ema_obs[source] += 1
                self.ema_rate[source] = (1.0 - a) * self.ema_rate[source] + a * rate
                self.ema_len[source] = (1.0 - a) * self.ema_len[source] + a * float(acc)

    def suffix_prior_rate(self, match_len: int) -> float:
        if match_len >= 24:
            return 0.97
        if match_len >= 12:
            return 0.94
        if match_len >= 6:
            return 0.88
        # Short (4-5 token) repeats in fresh prose continue far less often.
        return 0.50

    def effective_rate(self, source: str, match_len: int = 0) -> float:
        obs = self.ema_obs.get(source, 0)
        measured = self.ema_rate.get(source, 0.5)
        if source == "suffix" and obs < 3:
            prior = self.suffix_prior_rate(match_len)
            w = obs / 3.0
            return w * measured + (1.0 - w) * prior
        return measured

    def choose_source(
        self,
        cap: int,
        min_match_standalone: int,
        forced_info: tuple[int, list[int]] | None,
        est_offset: int,
    ) -> tuple[str | None, list[int], int, int]:
        """Evaluate all active deterministic sources and return the EMA winner.

        Returns `(source, contig_tokens, anchor_pos, match_len)` where
        `contig_tokens` starts at `anchor_pos` and has up to `_FI_STRUCT_PLAN_CAP`
        lookahead tokens.
        """
        tokens = self.suffix.tokens
        host_len = len(tokens)
        lookahead = max(cap + est_offset + 8, _FI_STRUCT_PLAN_CAP)
        lookahead = min(lookahead, _FI_STRUCT_PLAN_CAP)
        candidates: list[tuple[float, int, int, str, list[int], int, int]] = []
        # Priority tie-breaker: grammar (3) > jsonl (2) > suffix (1).

        if forced_info is not None:
            f_anchor, f_toks = forced_info
            if f_toks:
                eff_off = max(0, (host_len + est_offset) - f_anchor)
                rem = len(f_toks) - eff_off
                if rem > 0:
                    q = self.effective_rate("grammar")
                    score = _fi_struct_expected_accept(q, min(rem, cap))
                    candidates.append((score, min(rem, cap), 3, "grammar", f_toks[:lookahead], f_anchor, rem))

        jsonl_aligned = False
        if self.jsonl.active:
            cur = tokens[self.jsonl.cur_start :]
            kind, _idx, _off = self.jsonl._locate_cursor(cur)
            jsonl_aligned = kind != "none"
            j_toks = self.jsonl.propose(tokens, lookahead)
            rem = max(0, len(j_toks) - est_offset)
            if rem > 0:
                q = self.effective_rate("jsonl")
                score = _fi_struct_expected_accept(q, min(rem, cap))
                candidates.append((score, min(rem, cap), 2, "jsonl", j_toks[:lookahead], host_len, rem))
            elif est_offset > 0 and self.pending_steps > 0 and self.pending_max_tokens >= self.pending_steps:
                # Mathematically sound interval-containment check: every decode step
                # emits >= 1 token and <= (1 + verified_w) tokens, so GPU progress is
                # guaranteed in [pending_steps, pending_max_tokens]. If that entire
                # interval lies inside ONE fixed/periodic span with >= 4 tokens left
                # after pending_max_tokens, skipping DFlash2 is guaranteed aligned!
                g_rem = self.jsonl.guaranteed_async_span(
                    tokens, self.pending_steps, self.pending_max_tokens, 4
                )
                if g_rem:
                    q = self.effective_rate("jsonl")
                    score = _fi_struct_expected_accept(q, min(len(g_rem), cap))
                    # Signal GPU suffix-only match against template_plan_segments() by
                    # marking anchor = -(host_len + self.pending_max_tokens + 1) (< 0);
                    # rem_for_skip still uses len(g_rem) while c_len = 0 prevents blind off==0 copy.
                    candidates.append(
                        (score, min(len(g_rem), cap), 2, "jsonl", g_rem, -(host_len + 1), len(g_rem))
                    )

        # When JSONL template is locked and aligned on the current record, veto short
        # suffix matches (which copy stale variable values from the previous record);
        # allow suffix only on long verbatim repeats (>= 16 tokens) or outside JSONL.
        s_min_match = max(min_match_standalone, 16) if jsonl_aligned else min_match_standalone
        s_toks, s_match = self.suffix.propose(
            lookahead, min_match=s_min_match, min_copy=1
        )
        if s_toks:
            rem = max(0, len(s_toks) - est_offset)
            if rem > 0:
                q = self.effective_rate("suffix", s_match)
                score = _fi_struct_expected_accept(q, min(rem, cap))
                candidates.append((score, min(rem, cap), 1, "suffix", s_toks[:lookahead], host_len, s_match))

        if not candidates:
            return None, [], host_len, 0

        # Prefer source with highest EMA expected acceptance (ties -> longer, priority).
        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _score, _eff_len, _prio, src, toks, anchor, match_len = candidates[0]

        # If grammar won with a short forced prefix, chain JSONL/suffix behind it
        # so deterministic skips fill full verify width whenever possible!
        if src == "grammar" and len(toks) < lookahead and anchor == host_len:
            rem_cap = lookahead - len(toks)
            extra: list[int] = []
            if self.jsonl.active:
                extra = self.jsonl.propose(tokens, rem_cap, extra_tail=toks)
            if not extra:
                extra, _ = self.suffix.propose(
                    rem_cap, min_match=3, min_copy=1, extra_tail=toks
                )
            if extra:
                toks = list(toks) + list(extra[:rem_cap])
        return src, toks, anchor, match_len

    def det_beats_neural(
        self, source: str, det_width: int, match_len: int
    ) -> bool:
        if source == "grammar":
            return True
        obs = self.ema_obs.get(source, 0)
        if obs < 2:
            # Cold-start: allow JSONL immediately and suffix with match >= 4.
            return True
        q = self.effective_rate(source, match_len)
        exp_det = _fi_struct_expected_accept(q, det_width)
        # Skipping DFlash2 saves ~0.7-1.3 ms (~10% of round latency), so allow
        # deterministic when expected tokens >= 0.90 * neural EMA or rate >= neural.
        neural_len = self.ema_len["neural"]
        neural_rate = self.ema_rate["neural"]
        return exp_det >= 0.90 * neural_len or q >= neural_rate


def _fi_struct_match_plan_tail(
    plan: list[int], plan_len: int, tail_rev: list[int], min_match: int
) -> int:
    """Find best continuation offset in `plan` matching reversed tail `tail_rev`."""
    tlen = len(tail_rev)
    if tlen < 2 or plan_len < 3:
        return -1
    best_score = 0
    best_p = -1
    for p in range(2, plan_len):
        if plan[p] < 0:
            continue
        ml = 0
        max_k = min(4, p, tlen)
        while ml < max_k:
            pv = plan[p - 1 - ml]
            if pv < 0 or pv != tail_rev[ml]:
                break
            ml += 1
        if ml < 2:
            continue
        at_seg_start = (p == ml) or (plan[p - ml - 1] < 0)
        if ml < min_match and not (ml == 2 and at_seg_start):
            continue
        score = ml * 128 + (_FI_STRUCT_PLAN_CAP - p)
        if score > best_score:
            best_score = score
            best_p = p
    return best_p


def _fi_struct_fallback_suffix_scan(
    history: list[int], total_len: int, tail_rev: list[int], min_match: int, limit: int
) -> list[int]:
    """Bounded recent-window suffix scan matching the GPU fallback kernel."""
    if total_len <= min_match or len(tail_rev) < min_match or limit <= 0:
        return []
    win_start = max(min_match, total_len - 2048)
    best_ml = 0
    best_pos = -1
    for pos in range(total_len - 1, win_start - 1, -1):
        ml = 0
        max_k = min(4, pos, len(tail_rev))
        while ml < max_k and history[pos - 1 - ml] == tail_rev[ml]:
            ml += 1
        if ml >= min_match and ml > best_ml and pos < total_len:
            best_ml = ml
            best_pos = pos
            if best_ml == 4:
                break
    if best_pos < 0:
        return []
    return [int(x) for x in history[best_pos : min(total_len, best_pos + limit)]]


def _fi_struct_virtual_tail(row, hist_row, T: int, end_slot: int) -> list[int]:
    """Last 4 tokens (newest first) of `hist[:T] + row[:end_slot]`.

    Mirrors the GPU kernel exactly: draft slots are read as-is (a -1 draft
    stays -1 and simply never matches), positions before 0 read as -2.
    """
    out: list[int] = []
    for i in range(4):
        pos = T + end_slot - 1 - i
        if pos >= T:
            out.append(int(row[pos - T]))
        elif pos >= 0:
            out.append(int(hist_row[pos]))
        else:
            out.append(-2)
    return out


def _fi_struct_dirac_cpu(vals, cached_ids, draft_tokens_buf, idx_map, temps, modified) -> None:
    """Pure-CPU twin of `_fi_struct_dirac_logits_kernel` (bitwise reference).

    For every modified slot of a request with temperature > 0, turn the cached
    proposal q into a one-hot at the slot's draft token: previous candidate ids
    -> -inf, draft token -> 0.0, candidate cache -> the draft token. The target
    distribution is never touched, so rejection sampling stays exact.
    `temps` maps req_idx -> temperature (missing means 0).
    """
    vocab_size = vals.shape[-1]
    for b, slots in enumerate(modified):
        if not slots:
            continue
        req_idx = int(idx_map[b])
        if float(temps.get(req_idx, 0.0) if hasattr(temps, "get") else temps[req_idx]) == 0.0:
            continue
        for step in sorted(set(int(x) for x in slots)):
            tok = int(draft_tokens_buf[req_idx][step])
            if tok < 0 or tok >= vocab_size:
                continue
            for old_tok in cached_ids[req_idx][step]:
                oi = int(old_tok)
                if 0 <= oi < vocab_size:
                    vals[req_idx][step][oi] = float("-inf")
            vals[req_idx][step][tok] = 0.0
            for j in range(len(cached_ids[req_idx][step])):
                cached_ids[req_idx][step][j] = tok


def _fi_struct_apply_cpu(
    draft_tokens,
    all_token_ids,
    total_len,
    last_sampled,
    idx_mapping,
    num_sampled,
    plan_rows: list[list[int]],
    plan_lens: list[int],
    contig_lens: list[int],
    anchor_positions: list[int],
    modes: list[int],
    k_neurals: list[int],
    target_widths: list[int],
    pad_tail_minus1: list[int],
    k_buf: int,
    standalone_min_match: int = 4,
    tail_min_match: int = 3,
) -> list[list[int]]:
    """Pure-CPU reference matching `_fi_struct_apply_kernel` bit-for-bit.

    Mutates `draft_tokens[req_idx]` in place and returns the per-row lists of
    modified slot indices (for Dirac `draft_logits` updates when T > 0).
    """
    modified_slots: list[list[int]] = []
    num_reqs = len(modes)
    for b in range(num_reqs):
        mod: list[int] = []
        modified_slots.append(mod)
        mode = modes[b]
        if mode == _FI_STRUCT_MODE_NOOP:
            continue
        # Rows that sampled nothing this step (chunked prefill) are still processed
        # so their draft slots never keep -1 (num_sampled kept for ABI only).
        req_idx = int(idx_mapping[b])
        T = int(total_len[req_idx])
        if T <= 0:
            continue
        last_tok = int(last_sampled[req_idx])
        row = draft_tokens[req_idx]
        hist_row = all_token_ids[req_idx]
        plan = plan_rows[b]
        plen = plan_lens[b]
        clen = contig_lens[b]
        anchor = anchor_positions[b]
        target_w = min(target_widths[b], k_buf)
        k_neural = min(k_neurals[b], target_w)
        pad_m1 = pad_tail_minus1[b]
        off = T - anchor

        if mode == _FI_STRUCT_MODE_STANDALONE:
            src_start = -1
            if 0 <= off < clen:
                v = min(off, 4, T)  # GPU masks lanes >= T: never read history[-1]
                ok = True
                for j in range(v):
                    if int(hist_row[T - 1 - j]) != plan[off - 1 - j]:
                        ok = False
                        break
                if ok:
                    src_start = off
            if src_start < 0 and plen >= 3:
                tail_rev = [int(hist_row[T - 1 - j]) for j in range(min(4, T))]
                src_start = _fi_struct_match_plan_tail(plan, plen, tail_rev, 3)

            written = 0
            if src_start >= 0:
                while written < target_w and (src_start + written) < plen:
                    tok = plan[src_start + written]
                    if tok < 0:
                        break
                    row[written] = tok
                    mod.append(written)
                    written += 1

            if written == 0 and T > standalone_min_match:
                tail_rev = _fi_struct_virtual_tail(row, hist_row, T, 0)
                fb = _fi_struct_fallback_suffix_scan(
                    hist_row, T, tail_rev, standalone_min_match, target_w - written
                )
                for tok in fb:
                    if written >= target_w:
                        break
                    row[written] = tok
                    mod.append(written)
                    written += 1

            for j in range(written, target_w):
                # Never leave -1 in an executed slot!
                row[j] = last_tok
                mod.append(j)
            for j in range(target_w, k_buf):
                row[j] = -1 if pad_m1 else last_tok
                if not pad_m1:
                    mod.append(j)
            continue

        if mode == _FI_STRUCT_MODE_FORCE_PREFIX:
            if 0 <= off < clen:
                v = min(off, 4, T)  # GPU masks lanes >= T: never read history[-1]
                ok = True
                for j in range(v):
                    if int(hist_row[T - 1 - j]) != plan[off - 1 - j]:
                        ok = False
                        break
                if ok:
                    f_cnt = min(clen - off, target_w)
                    for j in range(f_cnt):
                        if plan[off + j] < 0:
                            break
                        row[j] = plan[off + j]
                        mod.append(j)

        # Mode CHAIN (and tail extension of FORCE_PREFIX):
        # 1) If host supplied a JSONL/template plan (plen >= 3), check whether
        #    GPU's exact committed tail (cut=0) or DFlash2's prefix (cut=1..k_neural)
        #    entered a fixed template segment, and overwrite/chain from there!
        if mode == _FI_STRUCT_MODE_CHAIN and plen >= 3 and k_neural == target_w:
            # Template-assist inside full K: check committed tail (cut=0) first,
            # then DFlash2 tail cuts 1..target_w-2.
            for cut in range(0, target_w - 1):
                tail_rev_c = _fi_struct_virtual_tail(row, hist_row, T, cut)
                sp = _fi_struct_match_plan_tail(plan, plen, tail_rev_c, tail_min_match)
                if sp >= 0:
                    avail_c = 0
                    while (cut + avail_c) < target_w and (sp + avail_c) < plen and plan[sp + avail_c] >= 0:
                        avail_c += 1
                    if avail_c >= 2:
                        for j in range(avail_c):
                            row[cut + j] = plan[sp + j]
                            mod.append(cut + j)
                        break

        rem = target_w - k_neural
        if rem > 0:
            # Build 4-token virtual tail ending at draft_tokens[req_idx, k_neural - 1].
            tail_rev = _fi_struct_virtual_tail(row, hist_row, T, k_neural)

            written = 0
            if plen >= 3:
                src_start = _fi_struct_match_plan_tail(
                    plan, plen, tail_rev, tail_min_match
                )
                if src_start >= 0:
                    while written < rem and (src_start + written) < plen:
                        tok = plan[src_start + written]
                        if tok < 0:
                            break
                        row[k_neural + written] = tok
                        mod.append(k_neural + written)
                        written += 1

            # Fallback only when the plan matched nothing (GPU semantics).
            if written == 0 and T > tail_min_match:
                fb = _fi_struct_fallback_suffix_scan(
                    hist_row, T, tail_rev, tail_min_match, rem
                )
                for tok in fb:
                    if written >= rem:
                        break
                    row[k_neural + written] = tok
                    mod.append(k_neural + written)
                    written += 1

        # No executed slot may hold -1 (embedding asserts at TP=1).
        for j in range(target_w):
            if int(row[j]) < 0:
                row[j] = last_tok
                mod.append(j)

        for j in range(target_w, k_buf):
            if pad_m1:
                row[j] = -1
            elif int(row[j]) < 0:
                row[j] = last_tok
                mod.append(j)

    return modified_slots


if _FI_STRUCT_HAS_TRITON:

    @_fi_struct_triton.jit
    def _fi_struct_apply_kernel(
        draft_tokens_ptr,  # [max_num_reqs, K_BUF] int64
        draft_stride,
        all_token_ids_ptr,  # [max_num_reqs, max_model_len] int32
        token_ids_stride,
        total_len_ptr,  # [max_num_reqs] int32
        last_sampled_ptr,  # [max_num_reqs] int64
        idx_mapping_ptr,  # [B] int64
        num_sampled_ptr,  # [B] int32
        plan_tokens_ptr,  # [B, 64] int64
        plan_len_ptr,  # [B] int32
        contig_len_ptr,  # [B] int32
        anchor_pos_ptr,  # [B] int32
        mode_ptr,  # [B] int32
        k_neural_ptr,  # [B] int32
        target_width_ptr,  # [B] int32
        pad_m1_ptr,  # [B] int32
        modified_mask_ptr,  # [B, K_BUF] int8 (1 where slot overwritten)
        K_BUF: _fi_struct_tl.constexpr,
        K_PO2: _fi_struct_tl.constexpr,
        STANDALONE_MIN_MATCH: _fi_struct_tl.constexpr,
        TAIL_MIN_MATCH: _fi_struct_tl.constexpr,
    ):
        b = _fi_struct_tl.program_id(0).to(_fi_struct_tl.int64)
        mode = _fi_struct_tl.load(mode_ptr + b).to(_fi_struct_tl.int32)
        if mode == 0:
            return
        # num_sampled_ptr is unused: rows that sampled nothing are still repaired so
        # no draft slot keeps -1 (matches _fi_struct_apply_cpu).

        req_idx = _fi_struct_tl.load(idx_mapping_ptr + b).to(_fi_struct_tl.int64)
        T = _fi_struct_tl.load(total_len_ptr + req_idx).to(_fi_struct_tl.int64)
        if T <= 0:
            return
        last_tok = _fi_struct_tl.load(last_sampled_ptr + req_idx).to(_fi_struct_tl.int64)
        last_tok_vec = _fi_struct_tl.zeros([K_PO2], dtype=_fi_struct_tl.int64) + last_tok
        minus1_vec = _fi_struct_tl.full([K_PO2], -1, _fi_struct_tl.int64)
        ones_i8 = _fi_struct_tl.full([K_PO2], 1, _fi_struct_tl.int8)
        neg1_i32 = _fi_struct_tl.full((), -1, _fi_struct_tl.int32)

        draft_row = draft_tokens_ptr + req_idx * draft_stride
        hist_row = all_token_ids_ptr + req_idx * token_ids_stride
        plan_row = plan_tokens_ptr + b * 64
        mod_row = modified_mask_ptr + b * K_BUF

        plen = _fi_struct_tl.load(plan_len_ptr + b).to(_fi_struct_tl.int32)
        clen = _fi_struct_tl.load(contig_len_ptr + b).to(_fi_struct_tl.int32)
        anchor = _fi_struct_tl.load(anchor_pos_ptr + b).to(_fi_struct_tl.int64)
        target_w = _fi_struct_tl.minimum(_fi_struct_tl.load(target_width_ptr + b).to(_fi_struct_tl.int32), K_BUF)
        k_neural = _fi_struct_tl.minimum(_fi_struct_tl.load(k_neural_ptr + b).to(_fi_struct_tl.int32), target_w)
        pad_m1 = _fi_struct_tl.load(pad_m1_ptr + b).to(_fi_struct_tl.int32)
        off = T - anchor

        p_iota = _fi_struct_tl.arange(0, 64)
        k_iota = _fi_struct_tl.arange(0, K_PO2)
        k_in = k_iota < K_BUF

        if mode == 1:
            # 1a: Direct offset check inside initial contiguous prefix.
            direct_ok = (off >= 0) & (off < clen)
            v_iota = _fi_struct_tl.arange(0, 4)
            v_mask = direct_ok & (v_iota < off) & (v_iota < T)
            h_idx = _fi_struct_tl.maximum(T - 1 - v_iota.to(_fi_struct_tl.int64), 0)
            p_idx = _fi_struct_tl.maximum(off - 1 - v_iota.to(_fi_struct_tl.int64), 0)
            h_vals = _fi_struct_tl.load(hist_row + h_idx, mask=v_mask, other=0).to(_fi_struct_tl.int64)
            p_vals = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(p_idx, 63), mask=v_mask, other=-1)
            mismatch = _fi_struct_tl.sum((v_mask & (h_vals != p_vals)).to(_fi_struct_tl.int32), axis=0)
            src_start = _fi_struct_tl.where(direct_ok & (mismatch == 0), off.to(_fi_struct_tl.int32), neg1_i32)

            # 1b: Vectorized plan suffix match if direct offset missed.
            if (src_start < 0) & (plen >= 3):
                t0 = _fi_struct_tl.load(hist_row + T - 1).to(_fi_struct_tl.int64)
                t1 = _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(T - 2, 0), mask=T >= 2, other=-2).to(_fi_struct_tl.int64)
                t2 = _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(T - 3, 0), mask=T >= 3, other=-2).to(_fi_struct_tl.int64)
                t3 = _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(T - 4, 0), mask=T >= 4, other=-2).to(_fi_struct_tl.int64)
                pv = (p_iota >= 2) & (p_iota < plen)
                nxt = _fi_struct_tl.load(plan_row + p_iota, mask=pv, other=-1)
                act = pv & (nxt >= 0)
                m0 = act & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 1, 0), mask=act, other=-1) == t0)
                m1 = m0 & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 2, 0), mask=m0, other=-1) == t1)
                m2 = m1 & (p_iota >= 3) & (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota >= 3), other=-1) == t2
                )
                m3 = m2 & (p_iota >= 4) & (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 4, 0), mask=m2 & (p_iota >= 4), other=-1) == t3
                )
                sep2 = (p_iota == 2) | (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota > 2), other=-1) < 0
                )
                ml = _fi_struct_tl.where(m3, 4, _fi_struct_tl.where(m2, 3, _fi_struct_tl.where(m1 & sep2, 2, 0)))
                sc = _fi_struct_tl.where(ml >= 2, ml * 128 + (64 - p_iota), 0)
                best = _fi_struct_tl.max(sc, axis=0)
                src_start = _fi_struct_tl.where(best > 0, 64 - (best % 128), neg1_i32)

            # 1c: Copy contiguous valid tokens from plan[src_start:].
            src_idx = src_start + k_iota
            in_p = (src_start >= 0) & (k_iota < target_w) & (src_idx < plen)
            cand = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(_fi_struct_tl.maximum(src_idx, 0), 63), mask=in_p, other=-1)
            bad = (~in_p) | (cand < 0)
            valid_c = _fi_struct_tl.cumsum(bad.to(_fi_struct_tl.int32), axis=0) == 0
            written = _fi_struct_tl.sum(valid_c.to(_fi_struct_tl.int32), axis=0)

            out_vals = _fi_struct_tl.where(valid_c, cand, last_tok_vec)
            out_vals = _fi_struct_tl.where(k_iota < target_w, out_vals, _fi_struct_tl.where(pad_m1 != 0, minus1_vec, last_tok_vec))
            _fi_struct_tl.store(draft_row + k_iota, out_vals, mask=k_in)
            mod_flag = _fi_struct_tl.where((k_iota < target_w) | (pad_m1 == 0), 1, 0).to(_fi_struct_tl.int8)
            _fi_struct_tl.store(mod_row + k_iota, mod_flag, mask=k_in)

            # 1d: On-device recent-window suffix fallback if plan missed completely.
            # Same rule as _fi_struct_fallback_suffix_scan: longest match (<= 4,
            # >= STANDALONE_MIN_MATCH) within the newest 2048 positions, newest wins.
            if (written == 0) & (T > STANDALONE_MIN_MATCH):
                t0 = _fi_struct_tl.load(hist_row + T - 1).to(_fi_struct_tl.int64)
                t1 = _fi_struct_tl.load(hist_row + T - 2).to(_fi_struct_tl.int64)
                t2 = _fi_struct_tl.load(hist_row + T - 3).to(_fi_struct_tl.int64)
                t3 = _fi_struct_tl.load(hist_row + T - 4).to(_fi_struct_tl.int64)
                win_start = _fi_struct_tl.maximum(T - 2048, STANDALONE_MIN_MATCH)
                best_score = _fi_struct_tl.full((), 0, _fi_struct_tl.int64)
                blk_iota = _fi_struct_tl.arange(0, 128).to(_fi_struct_tl.int64)
                for blk in range(16):
                    pos = T - 1 - blk * 128 - blk_iota
                    ok = (pos >= win_start) & (pos < T)
                    c0 = ok & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 1, 0), mask=ok, other=-2).to(_fi_struct_tl.int64) == t0)
                    c1 = c0 & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 2, 0), mask=c0, other=-2).to(_fi_struct_tl.int64) == t1)
                    c2 = c1 & (pos >= 3) & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 3, 0), mask=c1 & (pos >= 3), other=-2).to(_fi_struct_tl.int64) == t2)
                    c3 = c2 & (pos >= 4) & (
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 4, 0), mask=c2 & (pos >= 4), other=-2).to(_fi_struct_tl.int64) == t3
                    )
                    ml = _fi_struct_tl.where(c3, 4, _fi_struct_tl.where(c2, 3, 0)).to(_fi_struct_tl.int64)
                    sc = _fi_struct_tl.where(
                        ml >= STANDALONE_MIN_MATCH,
                        ml * (T + 1) + pos,
                        _fi_struct_tl.zeros([128], dtype=_fi_struct_tl.int64),
                    )
                    best_score = _fi_struct_tl.maximum(best_score, _fi_struct_tl.max(sc, axis=0))
                if best_score > 0:
                    fb_pos = best_score % (T + 1)
                    fb_idx = fb_pos + k_iota.to(_fi_struct_tl.int64)
                    fb_ok = (k_iota < target_w) & (fb_idx < T)
                    fb_tok = _fi_struct_tl.load(hist_row + _fi_struct_tl.minimum(fb_idx, T - 1), mask=fb_ok, other=last_tok).to(_fi_struct_tl.int64)
                    _fi_struct_tl.store(draft_row + k_iota, fb_tok, mask=fb_ok)
            return

        # Mode 3: optional forced grammar prefix before chaining.
        if mode == 3:
            direct_ok = (off >= 0) & (off < clen)
            v_iota = _fi_struct_tl.arange(0, 4)
            v_mask = direct_ok & (v_iota < off) & (v_iota < T)
            h_idx = _fi_struct_tl.maximum(T - 1 - v_iota.to(_fi_struct_tl.int64), 0)
            p_idx = _fi_struct_tl.maximum(off - 1 - v_iota.to(_fi_struct_tl.int64), 0)
            h_vals = _fi_struct_tl.load(hist_row + h_idx, mask=v_mask, other=0).to(_fi_struct_tl.int64)
            p_vals = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(p_idx, 63), mask=v_mask, other=-1)
            mismatch = _fi_struct_tl.sum((v_mask & (h_vals != p_vals)).to(_fi_struct_tl.int32), axis=0)
            if direct_ok & (mismatch == 0):
                f_idx = off.to(_fi_struct_tl.int32) + k_iota
                f_in = (k_iota < target_w) & (f_idx < clen) & (f_idx < plen)
                f_tok = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(_fi_struct_tl.maximum(f_idx, 0), 63), mask=f_in, other=-1)
                f_bad = (~f_in) | (f_tok < 0)
                f_valid = _fi_struct_tl.cumsum(f_bad.to(_fi_struct_tl.int32), axis=0) == 0
                _fi_struct_tl.store(draft_row + k_iota, f_tok, mask=f_valid)
                _fi_struct_tl.store(mod_row + k_iota, ones_i8, mask=f_valid)
        # Stores above are read back below by other lanes (virtual tail).
        _fi_struct_tl.debug_barrier()

        # Mode 2 (and tail of Mode 3): chain deterministic tokens behind DFlash2 tail.
        rem = target_w - k_neural
        if (mode == 2) & (rem == 0) & (plen >= 3):
            # Template-assist at full K: match GPU's committed tail (cut=0) or
            # DFlash2 prefix (cut=1..K-2) into the JSONL fixed template segments.
            matched_assist = _fi_struct_tl.full((), 0, _fi_struct_tl.int32)
            for cut in range(0, K_BUF - 1):
                if (cut < target_w - 1) & (matched_assist == 0):
                    v_end_c = T + cut
                    vp0 = v_end_c - 1
                    ct0 = _fi_struct_tl.where(
                        vp0 >= T,
                        _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp0 - T, 0), mask=vp0 >= T, other=-2).to(_fi_struct_tl.int64),
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp0, 0), mask=(vp0 < T) & (vp0 >= 0), other=-2).to(_fi_struct_tl.int64),
                    )
                    vp1 = v_end_c - 2
                    ct1 = _fi_struct_tl.where(
                        vp1 >= T,
                        _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp1 - T, 0), mask=vp1 >= T, other=-2).to(_fi_struct_tl.int64),
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp1, 0), mask=(vp1 < T) & (vp1 >= 0), other=-2).to(_fi_struct_tl.int64),
                    )
                    vp2 = v_end_c - 3
                    ct2 = _fi_struct_tl.where(
                        vp2 >= T,
                        _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp2 - T, 0), mask=vp2 >= T, other=-2).to(_fi_struct_tl.int64),
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp2, 0), mask=(vp2 < T) & (vp2 >= 0), other=-2).to(_fi_struct_tl.int64),
                    )
                    vp3 = v_end_c - 4
                    ct3 = _fi_struct_tl.where(
                        vp3 >= T,
                        _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp3 - T, 0), mask=vp3 >= T, other=-2).to(_fi_struct_tl.int64),
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp3, 0), mask=(vp3 < T) & (vp3 >= 0), other=-2).to(_fi_struct_tl.int64),
                    )
                    if (ct0 >= 0) & (ct1 >= 0):
                        pv = (p_iota >= 2) & (p_iota < plen)
                        nxt = _fi_struct_tl.load(plan_row + p_iota, mask=pv, other=-1)
                        act = pv & (nxt >= 0)
                        m0 = act & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 1, 0), mask=act, other=-1) == ct0)
                        m1 = m0 & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 2, 0), mask=m0, other=-1) == ct1)
                        m2 = m1 & (p_iota >= 3) & (ct2 >= 0) & (
                            _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota >= 3), other=-1) == ct2
                        )
                        m3 = m2 & (p_iota >= 4) & (ct3 >= 0) & (
                            _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 4, 0), mask=m2 & (p_iota >= 4), other=-1) == ct3
                        )
                        sep2 = (p_iota == 2) | (
                            _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota > 2), other=-1) < 0
                        )
                        ml = _fi_struct_tl.where(m3, 4, _fi_struct_tl.where(m2, 3, _fi_struct_tl.where(m1 & sep2, 2, 0)))
                        sc = _fi_struct_tl.where((ml >= TAIL_MIN_MATCH) | ((ml == 2) & sep2), ml * 128 + (64 - p_iota), 0)
                        best = _fi_struct_tl.max(sc, axis=0)
                        sp = _fi_struct_tl.where(best > 0, 64 - (best % 128), neg1_i32)
                        if sp >= 0:
                            c_idx = sp + k_iota
                            c_in = (k_iota < (target_w - cut)) & (c_idx < plen)
                            c_tok = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(_fi_struct_tl.maximum(c_idx, 0), 63), mask=c_in, other=-1)
                            c_bad = (~c_in) | (c_tok < 0)
                            c_ok = _fi_struct_tl.cumsum(c_bad.to(_fi_struct_tl.int32), axis=0) == 0
                            cnt = _fi_struct_tl.sum(c_ok.to(_fi_struct_tl.int32), axis=0)
                            if cnt >= 2:
                                dst_idx = cut + k_iota
                                dst_ok = c_ok & (dst_idx < K_BUF)
                                _fi_struct_tl.store(draft_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), c_tok, mask=dst_ok)
                                _fi_struct_tl.store(mod_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), ones_i8, mask=dst_ok)
                                matched_assist = _fi_struct_tl.full((), 1, _fi_struct_tl.int32)
        if rem > 0:
            # Gather 4-token virtual tail ending at draft_row[k_neural - 1].
            v_end = T + k_neural.to(_fi_struct_tl.int64)
            vp0 = v_end - 1
            t0 = _fi_struct_tl.where(
                vp0 >= T,
                _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp0 - T, 0), mask=vp0 >= T, other=-2).to(_fi_struct_tl.int64),
                _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp0, 0), mask=(vp0 < T) & (vp0 >= 0), other=-2).to(_fi_struct_tl.int64),
            )
            vp1 = v_end - 2
            t1 = _fi_struct_tl.where(
                vp1 >= T,
                _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp1 - T, 0), mask=vp1 >= T, other=-2).to(_fi_struct_tl.int64),
                _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp1, 0), mask=(vp1 < T) & (vp1 >= 0), other=-2).to(_fi_struct_tl.int64),
            )
            vp2 = v_end - 3
            t2 = _fi_struct_tl.where(
                vp2 >= T,
                _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp2 - T, 0), mask=vp2 >= T, other=-2).to(_fi_struct_tl.int64),
                _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp2, 0), mask=(vp2 < T) & (vp2 >= 0), other=-2).to(_fi_struct_tl.int64),
            )
            vp3 = v_end - 4
            t3 = _fi_struct_tl.where(
                vp3 >= T,
                _fi_struct_tl.load(draft_row + _fi_struct_tl.maximum(vp3 - T, 0), mask=vp3 >= T, other=-2).to(_fi_struct_tl.int64),
                _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(vp3, 0), mask=(vp3 < T) & (vp3 >= 0), other=-2).to(_fi_struct_tl.int64),
            )

            src_start = neg1_i32
            if (plen >= 3) & (t0 >= 0) & (t1 >= 0):
                pv = (p_iota >= 2) & (p_iota < plen)
                nxt = _fi_struct_tl.load(plan_row + p_iota, mask=pv, other=-1)
                act = pv & (nxt >= 0)
                m0 = act & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 1, 0), mask=act, other=-1) == t0)
                m1 = m0 & (_fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 2, 0), mask=m0, other=-1) == t1)
                m2 = m1 & (p_iota >= 3) & (t2 >= 0) & (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota >= 3), other=-1) == t2
                )
                m3 = m2 & (p_iota >= 4) & (t3 >= 0) & (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 4, 0), mask=m2 & (p_iota >= 4), other=-1) == t3
                )
                sep2 = (p_iota == 2) | (
                    _fi_struct_tl.load(plan_row + _fi_struct_tl.maximum(p_iota - 3, 0), mask=m1 & (p_iota > 2), other=-1) < 0
                )
                ml = _fi_struct_tl.where(m3, 4, _fi_struct_tl.where(m2, 3, _fi_struct_tl.where(m1 & sep2, 2, 0)))
                sc = _fi_struct_tl.where((ml >= TAIL_MIN_MATCH) | ((ml == 2) & sep2), ml * 128 + (64 - p_iota), 0)
                best = _fi_struct_tl.max(sc, axis=0)
                src_start = _fi_struct_tl.where(best > 0, 64 - (best % 128), neg1_i32)

            written = _fi_struct_tl.full((), 0, _fi_struct_tl.int32)
            if src_start >= 0:
                c_idx = src_start + k_iota
                c_in = (k_iota < rem) & (c_idx < plen)
                c_tok = _fi_struct_tl.load(plan_row + _fi_struct_tl.minimum(_fi_struct_tl.maximum(c_idx, 0), 63), mask=c_in, other=-1)
                c_bad = (~c_in) | (c_tok < 0)
                c_ok = _fi_struct_tl.cumsum(c_bad.to(_fi_struct_tl.int32), axis=0) == 0
                written = _fi_struct_tl.sum(c_ok.to(_fi_struct_tl.int32), axis=0)
                dst_idx = k_neural + k_iota
                dst_ok = c_ok & (dst_idx < K_BUF)
                _fi_struct_tl.store(draft_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), c_tok, mask=dst_ok)
                _fi_struct_tl.store(mod_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), ones_i8, mask=dst_ok)

            # Fallback on-device suffix match (min_match=3 behind DFlash2 tail).
            if (written == 0) & (T > TAIL_MIN_MATCH) & (t0 >= 0) & (t1 >= 0) & (t2 >= 0):
                win_start = _fi_struct_tl.maximum(T - 2048, TAIL_MIN_MATCH)
                best_score = _fi_struct_tl.full((), 0, _fi_struct_tl.int64)
                blk_iota = _fi_struct_tl.arange(0, 128).to(_fi_struct_tl.int64)
                for blk in range(16):
                    pos = T - 1 - blk * 128 - blk_iota
                    ok = (pos >= win_start) & (pos < T)
                    c0 = ok & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 1, 0), mask=ok, other=-2).to(_fi_struct_tl.int64) == t0)
                    c1 = c0 & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 2, 0), mask=c0, other=-2).to(_fi_struct_tl.int64) == t1)
                    c2 = c1 & (_fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 3, 0), mask=c1, other=-2).to(_fi_struct_tl.int64) == t2)
                    c3 = c2 & (t3 >= 0) & (pos >= 4) & (
                        _fi_struct_tl.load(hist_row + _fi_struct_tl.maximum(pos - 4, 0), mask=c2 & (pos >= 4), other=-2).to(_fi_struct_tl.int64) == t3
                    )
                    ml = _fi_struct_tl.where(c3, 4, _fi_struct_tl.where(c2, 3, 0)).to(_fi_struct_tl.int64)
                    sc = _fi_struct_tl.where(
                        ml >= TAIL_MIN_MATCH,
                        ml * (T + 1) + pos,
                        _fi_struct_tl.zeros([128], dtype=_fi_struct_tl.int64),
                    )
                    best_score = _fi_struct_tl.maximum(best_score, _fi_struct_tl.max(sc, axis=0))
                if best_score > 0:
                    fb_pos = best_score % (T + 1)
                    fb_idx = fb_pos + k_iota.to(_fi_struct_tl.int64)
                    dst_idx = k_neural + k_iota
                    fb_ok = (k_iota < rem) & (fb_idx < T) & (dst_idx < K_BUF)
                    fb_tok = _fi_struct_tl.load(hist_row + _fi_struct_tl.minimum(fb_idx, T - 1), mask=fb_ok, other=last_tok).to(_fi_struct_tl.int64)
                    _fi_struct_tl.store(draft_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), fb_tok, mask=fb_ok)
                    _fi_struct_tl.store(mod_row + _fi_struct_tl.minimum(dst_idx, K_BUF - 1), ones_i8, mask=fb_ok)

        # Ensure no executed slot contains -1, and apply tail padding cleanly.
        # Chain/template stores used shifted lanes (cut + k), so sync before reading.
        _fi_struct_tl.debug_barrier()
        cur_vals = _fi_struct_tl.load(draft_row + k_iota, mask=k_in, other=-1)
        need_fix_exec = (k_iota < target_w) & (cur_vals < 0)
        _fi_struct_tl.store(draft_row + k_iota, last_tok_vec, mask=need_fix_exec)
        _fi_struct_tl.store(mod_row + k_iota, ones_i8, mask=need_fix_exec)
        if pad_m1 != 0:
            _fi_struct_tl.store(draft_row + k_iota, minus1_vec, mask=k_in & (k_iota >= target_w))
        else:
            need_fix_tail = k_in & (k_iota >= target_w) & (cur_vals < 0)
            _fi_struct_tl.store(draft_row + k_iota, last_tok_vec, mask=need_fix_tail)
            _fi_struct_tl.store(mod_row + k_iota, ones_i8, mask=need_fix_tail)

    @_fi_struct_triton.jit
    def _fi_struct_dirac_logits_kernel(
        draft_logits_ptr,  # [max_num_reqs, K_BUF, V] fp32
        logits_stride_0,
        logits_stride_1,
        draft_vocab_size,
        cached_ids_ptr,  # [max_num_reqs, K_BUF, TOP_K] int64
        draft_tokens_ptr,  # [max_num_reqs, K_BUF] int64
        draft_stride,
        idx_mapping_ptr,  # [B] int64
        temp_ptr,  # [max_num_reqs] fp32
        modified_mask_ptr,  # [B, K_BUF] int8
        K_BUF: _fi_struct_tl.constexpr,
        TOP_K: _fi_struct_tl.constexpr,
        BLOCK_K: _fi_struct_tl.constexpr,
    ):
        flat = _fi_struct_tl.program_id(0)
        b = flat // K_BUF
        step = flat % K_BUF
        if _fi_struct_tl.load(modified_mask_ptr + b * K_BUF + step) == 0:
            return
        req_idx = _fi_struct_tl.load(idx_mapping_ptr + b).to(_fi_struct_tl.int64)
        temp = _fi_struct_tl.load(temp_ptr + req_idx).to(_fi_struct_tl.float32)
        if temp == 0.0:
            return
        tok = _fi_struct_tl.load(draft_tokens_ptr + req_idx * draft_stride + step).to(_fi_struct_tl.int64)
        if (tok < 0) | (tok >= draft_vocab_size):
            return
        offsets = _fi_struct_tl.arange(0, BLOCK_K)
        mask = offsets < TOP_K
        cache_base = (req_idx * K_BUF + step) * TOP_K
        old_ids = _fi_struct_tl.load(cached_ids_ptr + cache_base + offsets, mask=mask, other=0)
        row_ptr = draft_logits_ptr + req_idx * logits_stride_0 + step * logits_stride_1
        neg_inf_vec = _fi_struct_tl.full([BLOCK_K], float("-inf"), _fi_struct_tl.float32)
        tok_vec = _fi_struct_tl.zeros([BLOCK_K], dtype=_fi_struct_tl.int64) + tok
        # Never let a -inf store and the 0.0 store hit the same address (the draft
        # token is often one of DFlash2's cached candidates): no cross-thread race.
        _fi_struct_tl.store(
            row_ptr + old_ids,
            neg_inf_vec,
            mask=mask & (old_ids >= 0) & (old_ids < draft_vocab_size) & (old_ids != tok),
        )
        _fi_struct_tl.store(row_ptr + tok, 0.0)
        _fi_struct_tl.store(cached_ids_ptr + cache_base + offsets, tok_vec, mask=mask)


class _FiDFlashStruct:
    """Zero-extra-sync deterministic hybrid drafter for DFlash2 (C=1 and C>1)."""

    def __init__(
        self,
        min_skip: int = 4,
        min_match_standalone: int = 4,
        min_match_tail: int = 3,
        max_k: int = 15,
        bi_mode: bool = False,
    ):
        self.min_skip = min_skip
        self.min_match_standalone = min_match_standalone
        self.min_match_tail = min_match_tail
        self.max_k = max_k
        self.bi_mode = bi_mode

        self.requests: dict[str, _FiStructRequest] = {}
        self.pending: _FiStructDeque[_FiStructPendingFeedback] = _FiStructDeque()
        self._capture_done: bool = False
        self._widths_by_reqs: dict[int, tuple[int, ...]] = {}
        self._active_step_override: bool = False
        self._width_wrapped: bool = False
        self._host_rounds: int = 0
        self._host_s_total: float = 0.0

    @classmethod
    def for_runner(cls, runner) -> "_FiDFlashStruct | None":
        if _fi_struct_getenv("FI_DFL_STRUCT") != "1":
            return None
        if _fi_struct_getenv("FI_DFL_SUFFIX") == "1":
            raise ValueError(
                "FI_DFL_STRUCT=1 cannot be combined with FI_DFL_SUFFIX=1"
            )
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

        parallel = runner.parallel_config
        spec = runner.speculative_config
        if (
            not current_platform.is_cuda()
            or not isinstance(runner.speculator, DFlash2Speculator)
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or runner.dp_size != 1
            or runner.use_dcp
            or runner.pcp_manager is not None
            or runner.lora_config is not None
            or runner.vllm_config.kv_transfer_config is not None
            or runner.adaptive_verification is not None
            or spec.rejection_sample_method != "standard"
            or runner.speculator.context_kv_only
        ):
            raise ValueError(
                "FI_DFL_STRUCT=1 requires single-GPU DFlash2 with standard "
                "verification, one bonus token, and no LoRA, context "
                "parallelism, KV transfer, or stock adaptive verification"
            )

        min_skip = int(_fi_struct_getenv("FI_DFL_STRUCT_MIN_SKIP", "4"))
        min_match = int(_fi_struct_getenv("FI_DFL_STRUCT_MIN_MATCH", "4"))
        tail_match = int(_fi_struct_getenv("FI_DFL_STRUCT_TAIL_MATCH", "3"))
        max_k = int(_fi_struct_getenv("FI_DFL_STRUCT_MAXK", "15"))
        if not 1 <= min_skip <= max_k <= 31:
            raise ValueError("FI_DFL_STRUCT requires 1 <= MIN_SKIP <= MAXK <= 31")
        if not 3 <= tail_match <= min_match <= 64:
            raise ValueError("FI_DFL_STRUCT requires 3 <= TAIL_MATCH <= MIN_MATCH <= 64")
        bi_mode = _fi_struct_getenv("FI_BI_M8") == "1"
        policy = cls(min_skip, min_match, tail_match, max_k, bi_mode=bi_mode)
        policy._bind_width_policy(runner)
        logger.info(
            "FI_DFL_STRUCT active: max_spec_steps=%d decode_query_len=%d bi_cap=%d "
            "min_standalone=%d min_match_standalone=%d min_match_tail=%d",
            runner.num_speculative_steps,
            runner.decode_query_len,
            7 if bi_mode else max_k,
            min_skip,
            min_match,
            tail_match,
        )
        return policy

    def _bind_width_policy(self, runner) -> None:
        width_policy = getattr(runner, "_fi_dflash_width", None)
        if width_policy is None or self._width_wrapped:
            return
        orig_exec_view = width_policy.execution_view
        struct_policy = self

        def _wrapped_execution_view(inner_runner, scheduled):
            if struct_policy._active_step_override:
                return scheduled, None
            return orig_exec_view(inner_runner, scheduled)

        width_policy.execution_view = _wrapped_execution_view
        self._width_wrapped = True

    def _is_eager(self, runner) -> bool:
        needs = getattr(runner, "needs_cudagraph_capture", None)
        if callable(needs):
            try:
                return not needs()
            except Exception:
                return False
        comp = getattr(runner, "compilation_config", None)
        cg_mode = getattr(comp, "cudagraph_mode", None)
        return cg_mode == getattr(CUDAGraphMode, "NONE", None)

    def _refresh_widths(self, runner, *, force: bool = False) -> None:
        if self._widths_by_reqs and not force:
            return
        mgr = getattr(runner, "cudagraph_manager", None)
        graphs = getattr(mgr, "graphs", None) if mgr is not None else None
        if not graphs:
            return
        cap = min(
            int(runner.num_speculative_steps),
            int(runner.decode_query_len) - 1,
            self.max_k,
        )
        by_reqs: dict[int, set[int]] = {}
        for desc in graphs:
            if (
                desc.cg_mode == CUDAGraphMode.FULL
                and desc.num_ubatches == 1
                and desc.num_active_loras == 0
                and desc.num_reqs is not None
                and desc.num_reqs >= 1
                and desc.uniform_token_count is not None
                and desc.num_tokens == desc.num_reqs * desc.uniform_token_count
            ):
                w = int(desc.uniform_token_count) - 1
                if 1 <= w <= cap:
                    by_reqs.setdefault(int(desc.num_reqs), set()).add(w)
        resolved = {r: tuple(sorted(ws)) for r, ws in sorted(by_reqs.items())}
        if resolved != self._widths_by_reqs:
            max_w = max((ws[-1] for ws in resolved.values()), default=0)
            logger.info(
                "FI_DFL_STRUCT captured verify widths_by_reqs=%s max_width=%d",
                resolved,
                max_w,
            )
            self._widths_by_reqs = resolved

    def on_capture_complete(self, runner) -> None:
        """Called once CUDA graph capture finishes (never before)."""
        self._capture_done = True
        self._bind_width_policy(runner)
        self._refresh_widths(runner, force=True)

    def allowed_widths(self, runner, num_reqs: int) -> tuple[int, ...]:
        """Allowed verify widths for `num_reqs`; >7 ONLY if captured FULL graphs exist."""
        self._refresh_widths(runner)
        max_steps = min(
            int(runner.num_speculative_steps),
            int(runner.decode_query_len) - 1,
            self.max_k,
        )
        bi_cap = 7 if self.bi_mode else max_steps
        limit = min(max_steps, bi_cap)
        if limit < 1:
            return ()

        if self._widths_by_reqs:
            ws = self._widths_by_reqs.get(num_reqs)
            if not ws:
                # Multi-user batches pad up to the next captured batch size.
                padded_r = min((r for r in self._widths_by_reqs if r >= num_reqs), default=0)
                ws = self._widths_by_reqs.get(padded_r, ()) if padded_r else ()
            if ws:
                # Allow >7 ONLY for widths that have an actual captured FULL graph.
                return tuple(w for w in ws if 1 <= w <= limit)
            # No captured FULL graph for this batch size: cap strictly at 7.
            cap7 = min(7, limit)
            return tuple(range(1, cap7 + 1))

        # Before capture_model finishes (e.g. _warmup_0_), do NOT cache empty widths
        # and do NOT activate deterministic overrides unless truly eager.
        if self._capture_done or self._is_eager(runner):
            cap7 = min(7, limit)
            return tuple(range(1, cap7 + 1))
        return ()

    def drain_ready(self) -> int:
        """Non-blocking drain of completed AsyncOutputs via event.query() only."""
        drained = 0
        while self.pending and self.pending[0].copy_event.query():
            entry = self.pending.popleft()
            sampled_np = entry.sampled_np
            num_sampled_np = entry.num_sampled_np
            for b, (req_id, source, drafted_w, est_toks, max_toks, k_neu) in enumerate(entry.items):
                req = self.requests.get(req_id)
                if req is None:
                    continue
                n = int(num_sampled_np[b])
                sampled = (
                    sampled_np[b, :n].tolist()
                    if hasattr(sampled_np, "tolist")
                    else list(sampled_np[b][:n])
                )
                req.ingest_committed(sampled, source, drafted_w, k_neu)
                if req.pending_steps > 0:
                    req.pending_steps -= 1
                if req.pending_steps == 0:
                    req.pending_est_tokens = 0
                    req.pending_max_tokens = 0
                else:
                    req.pending_est_tokens = max(0, req.pending_est_tokens - est_toks)
                    req.pending_max_tokens = max(0, req.pending_max_tokens - max_toks)
            drained += 1
        return drained

    def add_request(self, new_req, max_model_len: int, req_index: int = -1) -> None:
        del req_index
        if new_req.req_id.startswith("_warmup_"):
            return
        params = new_req.sampling_params
        if (
            params is None
            or new_req.prompt_token_ids is None
            or new_req.prompt_embeds is not None
            or new_req.mm_features
        ):
            return
        max_seq_len = int(max_model_len)
        if params.max_tokens is not None:
            max_seq_len = min(max_seq_len, int(new_req.prompt_len) + int(params.max_tokens))
        self.requests[new_req.req_id] = _FiStructRequest(
            req_id=new_req.req_id,
            prefix=new_req.prefill_token_ids,
            prompt_len=new_req.prompt_len,
            max_seq_len=max_seq_len,
            temperature=float(getattr(params, "temperature", 0.0) or 0.0),
            has_structured_output=getattr(params, "structured_outputs", None) is not None,
        )

    def forget(self, req_id: str) -> None:
        # Drain any completed async outputs first so final round stats are counted.
        self.drain_ready()
        req = self.requests.pop(req_id, None)
        if req is None:
            return
        total_rounds = sum(req.rounds.values())
        primary = max(
            _FI_STRUCT_LOG_SOURCES, key=lambda s: (req.rounds[s], req.accepted[s])
        )
        if total_rounds == 0:
            primary = "none"
        det_drafted = sum(req.drafted[s] for s in ("grammar", "jsonl", "suffix"))
        det_accepted = sum(req.accepted[s] for s in ("grammar", "jsonl", "suffix"))
        neu_drafted = req.drafted["neural"] + req.drafted["chain"]
        neu_accepted = req.accepted["neural"] + req.accepted["chain"]
        host_ms = req.host_s * 1000.0
        logger.info(
            "FI_DFL_STRUCT request=%r total_rounds=%d primary_source=%s "
            "rounds={grammar:%d,jsonl:%d,suffix:%d,chain:%d,neural:%d} "
            "drafted={grammar:%d,jsonl:%d,suffix:%d,chain:%d,neural:%d} "
            "accepted={grammar:%d,jsonl:%d,suffix:%d,chain:%d,neural:%d} "
            "dflash_skipped_rounds=%d det_accept_rate=%.3f neural_accept_rate=%.3f "
            "host_ms_total=%.3f host_ms_per_round=%.4f",
            req_id,
            total_rounds,
            primary,
            req.rounds["grammar"],
            req.rounds["jsonl"],
            req.rounds["suffix"],
            req.rounds["chain"],
            req.rounds["neural"],
            req.drafted["grammar"],
            req.drafted["jsonl"],
            req.drafted["suffix"],
            req.drafted["chain"],
            req.drafted["neural"],
            req.accepted["grammar"],
            req.accepted["jsonl"],
            req.accepted["suffix"],
            req.accepted["chain"],
            req.accepted["neural"],
            req.dflash_skipped_rounds,
            det_accepted / max(det_drafted, 1),
            neu_accepted / max(neu_drafted, 1),
            host_ms,
            host_ms / max(total_rounds, 1),
        )

    def execution_view(self, runner, scheduled):
        """Shorten C=1 execution view to snapped deterministic/chained graph width."""
        self._active_step_override = False
        if (
            len(scheduled.num_scheduled_tokens) != 1
            or scheduled.has_structured_output_requests
            or getattr(scheduled, "scheduled_new_reqs", None)
            or getattr(scheduled, "scheduled_encoder_inputs", None)
            or getattr(scheduled, "skip_drafts", False)
        ):
            return scheduled
        req_id, rows = next(iter(scheduled.num_scheduled_tokens.items()))
        req = self.requests.get(req_id)
        if req is None or req.next_verify_width <= 0:
            return scheduled
        drafts = scheduled.scheduled_spec_decode_tokens.get(req_id, ())
        available = len(drafts)
        if not available or rows != 1 + available:
            return scheduled

        widths = self.allowed_widths(runner, 1)
        target = min(req.next_verify_width, available)
        snapped = max((w for w in widths if w <= target), default=0)
        if snapped <= 0:
            return scheduled
        self._active_step_override = True
        if req.in_flight_proposal is not None:
            req.in_flight_proposal.width = snapped
        if snapped == available:
            return scheduled
        return replace(
            scheduled,
            num_scheduled_tokens={req_id: 1 + snapped},
            total_num_scheduled_tokens=1 + snapped,
            scheduled_spec_decode_tokens={req_id: drafts[:snapped]},
        )

    def _extract_forced_from_grammar_output(
        self, runner, grammar_output
    ) -> dict[str, tuple[int, list[int]]]:
        if grammar_output is None:
            return {}
        forced = getattr(grammar_output, "fi_forced_tokens", None)
        if forced:
            return forced
        if _fi_struct_getenv("FI_DFL_STRUCT_GRAMMAR", "0") != "1":
            return {}
        # Fallback if caller supplied raw GrammarOutput without scheduler helper:
        # inspect bitmask rows directly on CPU for single-bit forced tokens.
        req_ids = getattr(grammar_output, "structured_output_request_ids", None)
        bitmask = getattr(grammar_output, "grammar_bitmask", None)
        if not req_ids or bitmask is None:
            return {}
        vocab_size = int(getattr(runner, "vocab_size", 0))
        if vocab_size <= 0:
            return {}
        mask_stride = bitmask.shape[0] // max(len(req_ids), 1)
        out: dict[str, tuple[int, list[int]]] = {}
        for g_idx, req_id in enumerate(req_ids):
            req = self.requests.get(req_id)
            if req is None:
                continue
            toks: list[int] = []
            base = g_idx * mask_stride
            for i in range(mask_stride):
                t = _fi_struct_single_bit_tok(bitmask[base + i], vocab_size)
                if t < 0:
                    break
                toks.append(t)
            if toks:
                out[req_id] = (len(req.suffix.tokens), toks)
        return out

    def _width_peek(self, runner, req_id: str, available: int):
        """Read-only mirror of FI_DFL_WIDTH's next choice for this request.

        Mirrors `_FiDFlashWidth.execution_view` + `_choose` exactly for the same
        policy state: forced cap, `available > _FI_DFLASH_MAX_K` passthrough, a
        new request's pooled prior, the probe (`choices + 1 >= next_probe` ->
        full width), the early-confirm rule and the rate argmax with the 3%
        start-k hysteresis. `available` is the scheduled draft count the live
        policy will see (the published width). Returns
        `(k_pol, survival, round_ms)` or None when the live choice cannot be
        priced (no policy, conf mode, width beyond the timing table); None means
        "never override". Nothing in the policy is mutated.
        """
        wp = getattr(runner, "_fi_dflash_width", None)
        if wp is None:
            return None
        g = globals()
        max_k = int(g.get("_FI_DFLASH_MAX_K", 7))
        round_ms = list(getattr(wp, "round_ms", None) or ())
        available = int(available)
        if available < 1 or available > max_k or len(round_ms) <= available:
            return None
        forced_cap = getattr(wp, "forced_cap", None)
        if forced_cap is None and getattr(wp, "mode", "auto") != "auto":
            return None
        prior_w = float(g.get("_FI_DFLASH_PRIOR_WEIGHT", 2))
        start_const = int(g.get("_FI_DFLASH_START_K", 3))
        base_prior = list(g.get("_FI_DFLASH_PRIOR", (0.65, 0.60, 0.55, 0.40, 0.40, 0.40, 0.40)))
        hist = getattr(wp, "histories", {}).get(req_id)
        if hist is not None:
            prior = list(hist.prior)
            accepted, trials = hist.accepted, hist.trials
            choices, next_probe = int(hist.choices), int(hist.next_probe)
            observations, last_accepted = int(hist.observations), int(hist.last_accepted)
        else:
            # Same pooled prior the live policy snapshots for a new request.
            g_acc = list(getattr(wp, "global_accepted", [0] * len(base_prior)))
            g_tri = list(getattr(wp, "global_trials", [0] * len(base_prior)))
            prior = [(g_acc[i] + 8 * base) / (g_tri[i] + 8) for i, base in enumerate(base_prior)]
            accepted = trials = [0] * len(prior)
            choices, next_probe, observations, last_accepted = 0, 4, 0, 0
        n = available
        if n > len(prior):
            return None
        survival = [1.0]
        s = 1.0
        for i in range(n):
            s *= (accepted[i] + prior_w * prior[i]) / (trials[i] + prior_w)
            survival.append(s)
        start_k = min(n, start_const)
        if forced_cap is not None:
            k_pol = min(n, int(forced_cap))
        else:
            choices += 1  # local copy only
            if choices >= next_probe:
                k_pol = n
            elif not observations:
                k_pol = start_k
            elif choices <= 8 and last_accepted >= start_const:
                k_pol = n
            else:
                best_k, best_rate = 0, 1.0 / round_ms[0]
                start_rate = best_rate
                expected = 1.0
                for k in range(1, n + 1):
                    expected += survival[k]
                    rate = expected / round_ms[k]
                    if k == start_k:
                        start_rate = rate
                    if rate > best_rate:
                        best_k, best_rate = k, rate
                if best_k < start_k and best_rate <= 1.03 * start_rate:
                    best_k = start_k
                k_pol = best_k
        return k_pol, survival, round_ms

    @staticmethod
    def _policy_rate(peek) -> float:
        k_pol, survival, round_ms = peek
        return (1.0 + sum(survival[1 : k_pol + 1])) / round_ms[k_pol]

    def _best_chain_width(self, peek, widths, req_cap: int, q_chain: float):
        """Widest-payoff chain width W > k_pol, or 0 if FI_DFL_WIDTH's choice is faster.

        Expected tokens at W = E[policy] + P(all k_pol neural accepted) *
        sum_{j=1..W-k_pol} q_chain^j, divided by the same measured round_ms table
        the width policy uses.
        """
        k_pol, survival, round_ms = peek
        base_e = 1.0 + sum(survival[1 : k_pol + 1])
        need = self._policy_rate(peek) * _FI_STRUCT_WIDTH_MARGIN
        best_w, best_r = 0, need
        for w in widths:
            if w <= k_pol or w > req_cap or w >= len(round_ms):
                continue
            geo = sum(q_chain ** j for j in range(1, w - k_pol + 1))
            r = (base_e + survival[k_pol] * geo) / round_ms[w]
            if r > best_r:
                best_w, best_r = w, r
        return best_w

    def _standalone_beats_policy(self, peek, q_det: float, det_w: int) -> bool:
        """Skip-DFlash2 round at width det_w vs FI_DFL_WIDTH's neural choice."""
        _k_pol, _survival, round_ms = peek
        if det_w >= len(round_ms):
            return False
        exp = 1.0 + _fi_struct_expected_accept(q_det, det_w)
        ms = max(round_ms[det_w] - _FI_STRUCT_SKIP_SAVE_MS, 1e-3)
        return exp / ms > self._policy_rate(peek) * _FI_STRUCT_WIDTH_MARGIN

    def plan_step(
        self, runner, input_batch, async_output, grammar_output, num_spec_tokens: int
    ) -> _FiStructStepPlan | None:
        """Zero-sync planning before speculator.propose()."""
        t0 = _fi_struct_clock()
        self.drain_ready()

        req_ids = list(input_batch.req_ids)
        num_reqs = len(req_ids)
        nd_per_req = getattr(input_batch, "num_draft_tokens_per_req", None)

        # Snapshot the proposal that THIS step just verified for async_output.
        feedback_items: list[tuple[str, str | None, int, int, int, int]] = []
        for b, req_id in enumerate(req_ids):
            req = self.requests.get(req_id)
            if req is None:
                feedback_items.append((req_id, None, 0, 0, 0, 0))
                continue
            prev = req.in_flight_proposal
            verified_w = 0
            if prev is not None and nd_per_req is not None:
                verified_w = min(prev.width, int(nd_per_req[b]))
            est = 1
            if prev is not None and verified_w > 0:
                q = req.effective_rate(prev.source)
                est = 1 + int(round(_fi_struct_expected_accept(q, verified_w)))
            max_adv = 1 + verified_w
            feedback_items.append(
                (
                    req_id,
                    prev.source if verified_w > 0 else None,
                    verified_w,
                    est,
                    max_adv,
                    prev.k_neural if prev is not None else 0,
                )
            )

        if async_output is not None and hasattr(async_output, "copy_event"):
            self.pending.append(
                _FiStructPendingFeedback(
                    copy_event=async_output.copy_event,
                    sampled_np=async_output.sampled_token_ids,
                    num_sampled_np=async_output.num_sampled_tokens_np,
                    items=feedback_items,
                )
            )
            for req_id, _src, _vw, est, max_adv, _kn in feedback_items:
                req = self.requests.get(req_id)
                if req is not None:
                    req.pending_steps += 1
                    req.pending_est_tokens += est
                    req.pending_max_tokens += max_adv

        if num_spec_tokens <= 0 or num_reqs == 0:
            self._charge_host_time(req_ids, _fi_struct_clock() - t0)
            return None

        widths = self.allowed_widths(runner, num_reqs)
        if not widths:
            self._charge_host_time(req_ids, _fi_struct_clock() - t0)
            return None

        max_graph_w = min(widths[-1], num_spec_tokens)
        neural_cap = min(7, num_spec_tokens)
        forced_map = self._extract_forced_from_grammar_output(runner, grammar_output)
        single_req = num_reqs == 1
        has_so_batch = bool(getattr(input_batch, "has_structured_output_reqs", False))
        # Multi-user batches & structured-output batches keep full scheduled width
        # to stay on uniform FULL CUDA graphs and preserve grammar mask alignment.
        can_shorten_view = single_req and not has_so_batch

        # Check whether draft_logits can be updated for temp > 0 requests.
        speculator = getattr(runner, "speculator", None)
        draft_logits = getattr(speculator, "draft_logits", None)
        sharded_logits = draft_logits is not None and getattr(draft_logits, "row_mapping", None) is not None

        modes: list[int] = []
        k_neurals: list[int] = []
        target_widths: list[int] = []
        pad_m1s: list[int] = []
        anchors: list[int] = []
        contig_lens: list[int] = []
        plan_lens: list[int] = []
        plan_rows: list[list[int]] = []
        req_proposals: list[tuple[str, _FiStructProposal]] = []

        all_can_skip = True
        any_active = False

        for b, req_id in enumerate(req_ids):
            req = self.requests.get(req_id)
            if req is None or (sharded_logits and req.temperature > 0.0):
                all_can_skip = False
                modes.append(_FI_STRUCT_MODE_NOOP)
                k_neurals.append(neural_cap)
                target_widths.append(neural_cap)
                pad_m1s.append(0)
                anchors.append(0)
                contig_lens.append(0)
                plan_lens.append(0)
                plan_rows.append([-1] * _FI_STRUCT_PLAN_CAP)
                if req is not None:
                    req.next_verify_width = 0
                    req_proposals.append((req_id, _FiStructProposal("neural", neural_cap, False)))
                continue

            est_offset = req.pending_est_tokens
            est_total = len(req.suffix.tokens) + est_offset
            room = max(0, req.max_seq_len - est_total - 1)
            req_cap = min(max_graph_w, room)

            forced_info = forced_map.get(req_id)
            # C=1 with FI_DFL_WIDTH: struct may only override the width policy when
            # its round is priced faster on the policy's own table (needs a peek).
            width_gated = can_shorten_view and getattr(runner, "_fi_dflash_width", None) is not None
            peek = self._width_peek(runner, req_id, num_spec_tokens) if width_gated else None
            # Cheap early-out (O(1)): no override is possible when the width policy
            # cannot be priced, or when no source can propose anything (every
            # source needs a forced chain, an active JSONL template, or at least a
            # repeated 3-gram at the host tail). Skips all host planning.
            no_override = (width_gated and peek is None) or (
                forced_info is None
                and not req.jsonl.active
                and not req.suffix.has_tail_repeat(self.min_match_tail)
            )

            if req_cap < 1 or no_override:
                all_can_skip = False
                modes.append(_FI_STRUCT_MODE_NOOP)
                k_neurals.append(neural_cap)
                target_widths.append(neural_cap)
                pad_m1s.append(0)
                anchors.append(len(req.suffix.tokens))
                contig_lens.append(0)
                plan_lens.append(0)
                plan_rows.append([-1] * _FI_STRUCT_PLAN_CAP)
                req.next_verify_width = 0
                req_proposals.append((req_id, _FiStructProposal("neural", neural_cap, False)))
                continue

            src, contig_toks, anchor_pos, match_len = req.choose_source(
                req_cap, self.min_match_standalone, forced_info, est_offset
            )
            if anchor_pos < 0:
                # Suffix-only template plan (crossed a variable slot via guaranteed_async_span).
                rem_det = len(contig_toks)
                plan_seq: list[int] = []
                c_len = 0
            else:
                eff_off = max(0, (len(req.suffix.tokens) + est_offset) - anchor_pos)
                rem_det = max(0, len(contig_toks) - eff_off)
                plan_seq = list(contig_toks[:_FI_STRUCT_PLAN_CAP])
                c_len = len(plan_seq)
            if req.jsonl.active and len(plan_seq) + 4 < _FI_STRUCT_PLAN_CAP:
                tpl_segs = req.jsonl.template_plan_segments(
                    _FI_STRUCT_PLAN_CAP - len(plan_seq) - (1 if plan_seq else 0)
                )
                if tpl_segs:
                    if plan_seq:
                        plan_seq.append(-1)
                    plan_seq.extend(tpl_segs[: _FI_STRUCT_PLAN_CAP - len(plan_seq)])

            p_len = len(plan_seq)
            padded_plan = plan_seq + [-1] * (_FI_STRUCT_PLAN_CAP - p_len)

            # Standalone skip condition: det length >= min_skip (4) and viable vs neural.
            # Under 2-step async lag (pending_steps >= 2), check runway against
            # pending_max_tokens when a span ends before a variable boundary so GPU
            # does not overshoot into an unpredictable slot while DFlash2 is skipped.
            if anchor_pos < 0:
                rem_for_skip = rem_det
            else:
                skip_off = (
                    req.pending_max_tokens
                    if (req.pending_steps >= 2 and src in ("jsonl", "suffix") and len(contig_toks) < 32)
                    else est_offset
                )
                skip_eff_off = max(0, (len(req.suffix.tokens) + skip_off) - anchor_pos)
                rem_for_skip = max(0, len(contig_toks) - skip_eff_off)
            snapped_det_w = max((w for w in widths if w <= min(rem_for_skip, req_cap)), default=0)
            if snapped_det_w < self.min_skip and rem_for_skip >= self.min_skip:
                # Stock uniform graphs (e.g. widths=(7,)) have no exact 4/5/6-row graph:
                # verify at the smallest captured graph >= rem_for_skip (padded safely).
                snapped_det_w = min(
                    (w for w in widths if rem_for_skip <= w <= req_cap), default=0
                )
            eff_det_tokens = min(rem_for_skip, snapped_det_w)
            if (
                src is not None
                and rem_for_skip >= self.min_skip
                and snapped_det_w >= self.min_skip
                and req.det_beats_neural(src, eff_det_tokens, match_len)
                and (
                    not width_gated
                    or (
                        peek is not None
                        and self._standalone_beats_policy(
                            peek, req.effective_rate(src, match_len), snapped_det_w
                        )
                    )
                )
            ):
                any_active = True
                exec_w = snapped_det_w if can_shorten_view else min(req_cap, max_graph_w)
                modes.append(_FI_STRUCT_MODE_STANDALONE)
                k_neurals.append(0)
                target_widths.append(exec_w)
                # Never publish -1: if the batch grows next step, execution_view keeps
                # the full schedule and these slots feed the target embedding.
                pad_m1s.append(0)
                anchors.append(anchor_pos)
                contig_lens.append(c_len)
                plan_lens.append(p_len)
                plan_rows.append(padded_plan)
                req.next_verify_width = exec_w if can_shorten_view else 0
                req_proposals.append((req_id, _FiStructProposal(src, exec_w, True)))
                continue

            # Otherwise DFlash2 must run for this request; check chaining behind tail!
            all_can_skip = False
            if width_gated and peek is not None:
                k_neu = int(peek[0])
            else:
                k_neu = min(neural_cap, req_cap)
            # Allow chaining if spare slots exist up to a captured graph width OR
            # active JSONL template can assist/extend behind DFlash2's variable slots!
            has_tail_signal = p_len >= 3 or req.jsonl.active or forced_info is not None
            if not has_tail_signal and k_neu < req_cap:
                tail_probe, _ = req.suffix.propose(
                    min(4, req_cap), min_match=self.min_match_tail, min_copy=1
                )
                has_tail_signal = bool(tail_probe)
            force_short_grammar = src == "grammar" and 0 < rem_det < self.min_skip
            chain_w = 0
            if width_gated:
                # Chain wider than FI_DFL_WIDTH's choice only when the measured
                # chained-slot acceptance pays for the wider round (tokens/ms).
                if peek is not None and has_tail_signal and k_neu < req_cap:
                    chain_w = self._best_chain_width(peek, widths, req_cap, req.chain_rate())
                assist = (
                    chain_w == 0
                    and peek is not None
                    and req.jsonl.active
                    and p_len >= 3
                    and k_neu >= 2
                    and k_neu in widths
                    and req.effective_rate("jsonl") >= req.effective_rate("neural")
                )
                if assist:
                    chain_w = k_neu  # template-assist inside the policy's own width
                can_chain = chain_w > 0
            else:
                can_chain = (k_neu < req_cap and has_tail_signal) or (req.jsonl.active and p_len >= 3)

            if force_short_grammar or can_chain:
                any_active = True
                if chain_w > 0:
                    chain_target = chain_w
                else:
                    chain_target = max(
                        (w for w in widths if w <= req_cap),
                        default=min(req_cap, max_graph_w),
                    )
                exec_w = chain_target if can_shorten_view else min(req_cap, max_graph_w)
                mode = (
                    _FI_STRUCT_MODE_FORCE_PREFIX
                    if force_short_grammar
                    else _FI_STRUCT_MODE_CHAIN
                )
                modes.append(mode)
                k_neurals.append(min(k_neu, exec_w))
                target_widths.append(exec_w)
                # Never publish -1: if the batch grows next step, execution_view keeps
                # the full schedule and these slots feed the target embedding.
                pad_m1s.append(0)
                anchors.append(anchor_pos)
                contig_lens.append(c_len)
                plan_lens.append(p_len)
                plan_rows.append(padded_plan)
                req.next_verify_width = exec_w if (can_shorten_view and can_chain) else 0
                prop_src = "grammar" if (force_short_grammar and not can_chain) else "chain"
                req_proposals.append(
                    (req_id, _FiStructProposal(prop_src, exec_w, False, min(k_neu, exec_w)))
                )
            else:
                modes.append(_FI_STRUCT_MODE_NOOP)
                k_neurals.append(neural_cap)
                target_widths.append(neural_cap)
                pad_m1s.append(0)
                anchors.append(anchor_pos)
                contig_lens.append(c_len)
                plan_lens.append(p_len)
                plan_rows.append(padded_plan)
                req.next_verify_width = 0
                req_proposals.append((req_id, _FiStructProposal("neural", neural_cap, False)))

        if not any_active:
            for req_id, prop in req_proposals:
                req = self.requests.get(req_id)
                if req is not None:
                    req.in_flight_proposal = prop
            self._charge_host_time(req_ids, _fi_struct_clock() - t0)
            return None

        skip_dflash = all_can_skip
        neural_budget_now = 0 if skip_dflash else neural_cap
        if neural_budget_now < num_spec_tokens:
            # DFlash2 leaves slots >= its budget at -1 for every row, published at
            # full width: turn NOOP rows into repair-only rows (CHAIN, empty plan,
            # k_neural == target_w) so those slots get a valid, Dirac-marked token.
            for b in range(len(modes)):
                if modes[b] == _FI_STRUCT_MODE_NOOP:
                    modes[b] = _FI_STRUCT_MODE_CHAIN
                    plan_lens[b] = 0
                    contig_lens[b] = 0
                    k_neurals[b] = neural_cap
                    target_widths[b] = neural_cap
        if skip_dflash:
            for req_id, prop in req_proposals:
                prop.dflash_skipped = True
                req = self.requests.get(req_id)
                if req is not None:
                    req.dflash_skipped_rounds += 1
            # Keep FI_DFL_VOCAB shortlist context ring synced on skipped rounds.
            self._maybe_note_vocab_anchors(runner, input_batch)
        else:
            for _req_id, prop in req_proposals:
                prop.dflash_skipped = False

        neural_budget = 0 if skip_dflash else neural_cap
        # Preserve full placeholder count in DraftTokensHandler when structured
        # outputs are inactive so AsyncScheduler never starves step N+2 after a
        # shortened C=1 verify round; execution_view slices step N+1 dynamically.
        publish_width = (
            min(max(target_widths), num_spec_tokens)
            if has_so_batch
            else num_spec_tokens
        )
        return _FiStructStepPlan(
            orig_num_spec_tokens=num_spec_tokens,
            neural_budget=neural_budget,
            publish_width=publish_width,
            skip_dflash=skip_dflash,
            modes=modes,
            k_neurals=k_neurals,
            target_widths=target_widths,
            pad_tail_minus1=pad_m1s,
            anchor_positions=anchors,
            contig_lens=contig_lens,
            plan_lens=plan_lens,
            plan_rows=plan_rows,
            req_proposals=req_proposals,
            host_start_s=t0,
        )

    def _maybe_note_vocab_anchors(self, runner, input_batch) -> None:
        if _fi_struct_getenv("FI_DFL_SUFFIX") == "1":
            return
        spec = getattr(runner, "speculator", None)
        model = getattr(spec, "model", None) if spec is not None else None
        vocab = getattr(model, "_fi_dflash_vocab", None) if model is not None else None
        if vocab is None or input_batch.num_reqs <= 0:
            return
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping[:n].to(torch.int64)
        anchors = runner.req_states.last_sampled_tokens[idx, 0].to(torch.int64)
        vocab.note_tokens(anchors)

    def _charge_host_time(self, req_ids: list[str], elapsed_s: float) -> None:
        if not req_ids or elapsed_s <= 0.0:
            return
        self._host_rounds += 1
        self._host_s_total += elapsed_s
        if self._host_rounds % _FI_STRUCT_HOST_LOG_EVERY == 0:
            logger.info(
                "FI_DFL_STRUCT worker host: rounds=%d host_ms_per_round=%.4f",
                self._host_rounds,
                1000.0 * self._host_s_total / self._host_rounds,
            )
        share = elapsed_s / len(req_ids)
        for req_id in req_ids:
            req = self.requests.get(req_id)
            if req is not None:
                req.host_s += share

    def apply_plan(
        self, runner, input_batch, plan: _FiStructStepPlan, draft_tokens_buf, num_sampled=None
    ) -> int:
        """Apply deterministic overwrite/extension asynchronously with zero sync."""
        num_reqs = len(plan.modes)
        k_buf = int(runner.num_speculative_steps)
        req_states = runner.req_states

        if num_sampled is None:
            # Default: all rows sampled (CPU tests can pass explicit num_sampled).
            num_sampled_vec = [1] * num_reqs
        else:
            num_sampled_vec = num_sampled

        is_cuda_buf = hasattr(draft_tokens_buf, "is_cuda") and bool(draft_tokens_buf.is_cuda)
        if is_cuda_buf and _FI_STRUCT_HAS_TRITON:
            device = draft_tokens_buf.device
            plan_t = async_tensor_h2d(plan.plan_rows, device=device, dtype=torch.int64)
            meta_t = async_tensor_h2d(
                [
                    plan.plan_lens,
                    plan.contig_lens,
                    plan.anchor_positions,
                    plan.modes,
                    plan.k_neurals,
                    plan.target_widths,
                    plan.pad_tail_minus1,
                ],
                device=device,
                dtype=torch.int32,
            )
            mod_mask = torch.zeros((num_reqs, k_buf), dtype=torch.int8, device=device)
            ns_t = (
                num_sampled_vec
                if isinstance(num_sampled_vec, torch.Tensor)
                else async_tensor_h2d(num_sampled_vec, device=device, dtype=torch.int32)
            )
            k_po2 = max(8, 1 << (max(1, k_buf) - 1).bit_length())
            _fi_struct_apply_kernel[(num_reqs,)](
                draft_tokens_buf,
                draft_tokens_buf.stride(0),
                req_states.all_token_ids.gpu,
                req_states.all_token_ids.gpu.stride(0),
                req_states.total_len.gpu,
                req_states.last_sampled_tokens.view(-1),
                input_batch.idx_mapping,
                ns_t,
                plan_t,
                meta_t[0],
                meta_t[1],
                meta_t[2],
                meta_t[3],
                meta_t[4],
                meta_t[5],
                meta_t[6],
                mod_mask,
                K_BUF=k_buf,
                K_PO2=k_po2,
                STANDALONE_MIN_MATCH=self.min_match_standalone,
                TAIL_MIN_MATCH=self.min_match_tail,
                num_warps=2,
            )
            self._maybe_update_dirac_logits_gpu(runner, input_batch, plan, mod_mask, k_buf)
        else:
            all_ids = (
                req_states.all_token_ids.gpu
                if hasattr(req_states.all_token_ids, "gpu")
                else req_states.all_token_ids
            )
            tot_len = (
                req_states.total_len.gpu
                if hasattr(req_states.total_len, "gpu")
                else req_states.total_len
            )
            last_samp = req_states.last_sampled_tokens
            if hasattr(last_samp, "ndim") and last_samp.ndim > 1:
                last_samp = last_samp[:, 0]
            idx_map = (
                input_batch.idx_mapping_np
                if hasattr(input_batch, "idx_mapping_np")
                else input_batch.idx_mapping
            )
            modified = _fi_struct_apply_cpu(
                draft_tokens_buf,
                all_ids,
                tot_len,
                last_samp,
                idx_map,
                num_sampled_vec,
                plan.plan_rows,
                plan.plan_lens,
                plan.contig_lens,
                plan.anchor_positions,
                plan.modes,
                plan.k_neurals,
                plan.target_widths,
                plan.pad_tail_minus1,
                k_buf,
                standalone_min_match=self.min_match_standalone,
                tail_min_match=self.min_match_tail,
            )
            self._maybe_update_dirac_logits_cpu(
                runner, idx_map, plan, draft_tokens_buf, modified, list(input_batch.req_ids)
            )

        for req_id, prop in plan.req_proposals:
            req = self.requests.get(req_id)
            if req is not None:
                req.in_flight_proposal = prop
        self._charge_host_time(list(input_batch.req_ids), _fi_struct_clock() - plan.host_start_s)
        return plan.publish_width

    def _maybe_update_dirac_logits_gpu(
        self, runner, input_batch, plan: _FiStructStepPlan, mod_mask, k_buf: int
    ) -> None:
        spec = getattr(runner, "speculator", None)
        draft_logits = getattr(spec, "draft_logits", None)
        if draft_logits is None or getattr(draft_logits, "row_mapping", None) is not None:
            return
        if not any(
            (req := self.requests.get(rid)) is not None and req.temperature > 0.0
            for rid in input_batch.req_ids
        ):
            return
        cand_sampler = getattr(spec, "candidate_sampler", None)
        cached_ids = getattr(cand_sampler, "cached_candidate_ids", None)
        if cached_ids is None:
            return
        top_k = int(cached_ids.shape[-1])
        block_k = max(8, 1 << (max(1, top_k) - 1).bit_length())
        vals = draft_logits.values
        _fi_struct_dirac_logits_kernel[(len(plan.modes) * k_buf,)](
            vals,
            vals.stride(0),
            vals.stride(1),
            vals.shape[-1],
            cached_ids,
            runner.req_states.draft_tokens,
            runner.req_states.draft_tokens.stride(0),
            input_batch.idx_mapping,
            runner.sampler.sampling_states.temperature.gpu,
            mod_mask,
            K_BUF=k_buf,
            TOP_K=top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )

    def _maybe_update_dirac_logits_cpu(
        self, runner, idx_map, plan: _FiStructStepPlan, draft_tokens_buf, modified, req_ids=None
    ) -> None:
        spec = getattr(runner, "speculator", None)
        draft_logits = getattr(spec, "draft_logits", None)
        if draft_logits is None or getattr(draft_logits, "row_mapping", None) is not None:
            return
        cand_sampler = getattr(spec, "candidate_sampler", None)
        cached_ids = getattr(cand_sampler, "cached_candidate_ids", None)
        if cached_ids is None:
            return
        # Batch position b -> request: plan.req_proposals skips unknown requests,
        # so it is not aligned with batch rows; use the batch's own req_ids.
        if req_ids is None:
            req_ids = [rid for rid, _prop in plan.req_proposals]
        temps: dict[int, float] = {}
        for b, req_id in enumerate(req_ids):
            req = self.requests.get(req_id)
            if req is not None and b < len(modified):
                temps[int(idx_map[b])] = req.temperature
        _fi_struct_dirac_cpu(
            draft_logits.values, cached_ids, draft_tokens_buf, idx_map, temps, modified
        )


'''


EDITS = {
    SCHED_OUTPUT: (
        (
            "add optional forced-token metadata field to GrammarOutput",
            """@dataclass(slots=True)
class GrammarOutput:
    # ids of structured output requests.
    structured_output_request_ids: list[str]
    # Bitmask ordered as structured_output_request_ids.
    grammar_bitmask: "npt.NDArray[np.int32]"
""",
            f"""{MARKER}
@dataclass(slots=True)
class GrammarOutput:
    # ids of structured output requests.
    structured_output_request_ids: list[str]
    # Bitmask ordered as structured_output_request_ids.
    grammar_bitmask: "npt.NDArray[np.int32]"
    # Optional fastinfer forced token continuations: req_id -> (anchor_pos, tokens).
    fi_forced_tokens: "dict[str, tuple[int, list[int]]] | None" = None
""",
        ),
    ),
    STRUCT_MGR: (
        (
            "define forced-token bitmask and jump-forward helpers in StructuredOutputManager",
            "logger = init_logger(__name__)\n",
            f"logger = init_logger(__name__)\n{MARKER}\n{GRAMMAR_HELPER}",
        ),
        (
            "add fi_extract_forced_tokens method to StructuredOutputManager",
            "    def clear_backend(self) -> None:\n",
            f"{STRUCT_MGR_METHOD}\n    def clear_backend(self) -> None:\n",
        ),
    ),
    SCHEDULER: (
        (
            "attach optional forced tokens to GrammarOutput when FI_DFL_STRUCT=1",
            """        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)
""",
            f"""        {MARKER}
        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        fi_forced = self.structured_output_manager.fi_extract_forced_tokens(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask, fi_forced)
""",
        ),
    ),
    RUNNER: (
        (
            "define zero-sync deterministic hybrid drafter runtime",
            "from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker\n",
            "from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker\n"
            f"\n{MARKER}\n{RUNTIME}",
        ),
        (
            "initialize _fi_dflash_struct slot on GPUModelRunner",
            "        self.output_copy_stream = new_d2h_stream(self.device)\n",
            "        self.output_copy_stream = new_d2h_stream(self.device)\n"
            "        self._fi_dflash_struct: _FiDFlashStruct | None = None\n",
        ),
        (
            "instantiate FI_DFL_STRUCT after speculator cudagraph setup",
            "        allocate_fn = None\n        if self.extensible_kv_cache is not None:\n",
            "        if self._fi_dflash_struct is None:\n"
            "            self._fi_dflash_struct = _FiDFlashStruct.for_runner(self)\n"
            "        allocate_fn = None\n"
            "        if self.extensible_kv_cache is not None:\n",
        ),
        (
            "initialize captured verify widths lazily after capture_model",
            "        if not profile_only:\n"
            "            # Lock workspace to prevent resizing during execution.",
            "        if not profile_only:\n"
            "            if self._fi_dflash_struct is not None:\n"
            "                self._fi_dflash_struct.on_capture_complete(self)\n"
            "            # Lock workspace to prevent resizing during execution.",
        ),
        (
            "log and release per-request structural drafter state on removal",
            "        self.model_state.remove_request(req_id)\n",
            "        self.model_state.remove_request(req_id)\n"
            "        if self._fi_dflash_struct is not None:\n"
            "            self._fi_dflash_struct.forget(req_id)\n",
        ),
        (
            "register new request prompt and constraints for FI_DFL_STRUCT",
            "            if self.speculator is not None:\n"
            "                self.speculator.add_request(req_index, new_req_data)\n",
            "            if self.speculator is not None:\n"
            "                self.speculator.add_request(req_index, new_req_data)\n"
            "            if self._fi_dflash_struct is not None:\n"
            "                self._fi_dflash_struct.add_request(\n"
            "                    new_req_data, self.max_model_len, req_index\n"
            "                )\n",
        ),
        (
            "drain completed async outputs non-blockingly before finishing requests",
            "            self.update_pp_decode_requests(has_forward)\n",
            "            if self._fi_dflash_struct is not None:\n"
            "                self._fi_dflash_struct.drain_ready()\n"
            "            self.update_pp_decode_requests(has_forward)\n",
        ),
        (
            "apply snapped deterministic verify width before target graph dispatch",
            "            if scheduler_output.total_num_scheduled_tokens == 0:\n",
            "            if (\n"
            "                self._fi_dflash_struct is not None\n"
            "                and not is_profile\n"
            "                and scheduler_output.total_num_scheduled_tokens > 0\n"
            "            ):\n"
            "                scheduler_output = self._fi_dflash_struct.execution_view(\n"
            "                    self, scheduler_output\n"
            "                )\n"
            "            if scheduler_output.total_num_scheduled_tokens == 0:\n",
        ),
        (
            "plan zero-sync deterministic skip or tail-chain before speculator.propose",
            """        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
""",
            """        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
        fi_struct_plan = None
        if self._fi_dflash_struct is not None and self.speculator is not None:
            fi_struct_plan = self._fi_dflash_struct.plan_step(
                self, input_batch, async_output, grammar_output, num_spec_tokens
            )
            if fi_struct_plan is not None:
                num_spec_tokens = fi_struct_plan.neural_budget
""",
        ),
        (
            "overwrite or extend draft_tokens on device without syncing sampled output",
            "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n",
            "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n"
            "            if fi_struct_plan is not None:\n"
            "                num_spec_tokens = self._fi_dflash_struct.apply_plan(\n"
            "                    self,\n"
            "                    input_batch,\n"
            "                    fi_struct_plan,\n"
            "                    self.req_states.draft_tokens,\n"
            "                    num_sampled,\n"
            "                )\n",
        ),
    ),
}


def require_anchor(path, source, description, anchor):
    matches = source.count(anchor)
    if matches != 1:
        raise ValueError(
            f"{path}: anchor for '{description}' matched {matches} times (expected 1)"
        )


def inserted_text(before, after):
    """The part of `after` this patch adds to `before` (common prefix/suffix stripped).

    The second-pass (already-patched) check looks only for this inserted text, not the
    whole `after` block, so a later patch that inserts lines right next to our anchor
    (e.g. patch_vllm_expert_dump.py after an import line) cannot make pass 2 fail.
    """
    if after.startswith(before):
        return after[len(before):]
    if after.endswith(before):
        return after[: len(after) - len(before)]
    prefix = 0
    limit = min(len(before), len(after))
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]
    ):
        suffix += 1
    # Snap inward to whole lines so the check never spans an upstream anchor line.
    start = after.rfind("\n", 0, prefix) + 1
    mid_end = len(after) - suffix
    last_nl = after.rfind("\n", start, mid_end)
    end = last_nl + 1 if last_nl >= start else mid_end
    return after[start:end] or after


def patched_source(path, source, edits):
    marked = MARKER in source
    if marked:
        require_anchor(path, source, "patch marker", MARKER)
    for description, before, after in edits:
        require_anchor(
            path, source, description, inserted_text(before, after) if marked else before
        )
    if marked:
        return source
    for _, before, after in edits:
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    return source


def replace_source(path, content):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
            stream.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def install(package: Path) -> list[Path]:
    require_anchor(
        DFLASH,
        (package / DFLASH).read_text(encoding="utf-8"),
        "ingest-only path",
        """        if num_speculative_tokens == 0:
            # No drafts are needed: store the context K/V to keep the drafter in
            # sync, and skip the query pass.
""",
    )
    pending = []
    for relative_path, edits in EDITS.items():
        path = package / relative_path
        original = path.read_bytes()
        updated = patched_source(path, original.decode("utf-8"), edits).encode("utf-8")
        if updated != original:
            pending.append((path, original, updated))

    applied = []
    try:
        for path, original, updated in pending:
            replace_source(path, updated)
            applied.append((path, original))
    except OSError:
        for path, original in reversed(applied):
            try:
                replace_source(path, original)
            except OSError as error:
                print(f"Rollback failed for {path}: {error}", file=sys.stderr)
        raise
    return [path for path, _, _ in pending]


def main():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found. Run with the VM venv's Python.")
    package = Path(next(iter(spec.submodule_search_locations))).resolve()
    changed = install(package)
    for path in changed:
        print(f"Patched {path}: {MARKER}")
    if not changed:
        print(f"Already patched: {package}. No files changed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"FI_DFL_STRUCT patch failed: {error}")
