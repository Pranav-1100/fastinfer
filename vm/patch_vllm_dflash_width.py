#!/usr/bin/env python3
"""Patch vLLM 32f238dfd for worker-local DFlash2 verification widths."""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_DFL_WIDTH (32f238dfd)"
RUNNER = "v1/worker/gpu/model_runner.py"
GRAPHS = "v1/worker/gpu/cudagraph_utils.py"
DFLASH2 = "v1/worker/gpu/spec_decode/dflash2/speculator.py"

# The worker keeps these installed paths intact. Validate the contracts the
# shortened execution view relies on before staging any edits.
CHECKS = {
    "v1/core/sched/scheduler.py": (
        (
            "retire the original in-flight token reservation",
            "request.num_in_flight_tokens -= num_tokens_scheduled",
        ),
        (
            "roll back all uncommitted reserved rows, including omitted drafts",
            "num_accepted = max(len(generated_token_ids) - num_sampled, 0)\n"
            "                num_rejected = len(scheduled_spec_token_ids) - num_accepted",
        ),
        (
            "retire rejected rows from computed tokens and async placeholders",
            "request.num_computed_tokens -= num_rejected\n"
            "                    if request.num_output_placeholders > 0:\n"
            "                        request.num_output_placeholders -= num_rejected",
        ),
        (
            "retire the returned tokens from async placeholders",
            "request.num_output_placeholders -= num_new_tokens",
        ),
    ),
    "v1/core/sched/async_scheduler.py": (
        (
            "reserve the bonus and original speculative slots",
            "request.num_output_placeholders += (\n"
            "                self.num_sampled_tokens_per_step + cur_num_spec_tokens\n"
            "            )",
        ),
    ),
    "v1/worker/gpu/model_states/mamba_hybrid.py": (
        (
            "keep zero-draft decode on the recurrent speculative state path",
            "num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(\n"
            "                is_decode, num_draft_tokens_per_req, -1\n"
            "            )",
        ),
    ),
    "v1/attention/backends/gdn_attn.py": (
        (
            "keep capture and replay on the same GDN path at q=1",
            "num_decode_draft_tokens_cpu = torch.diff(m.query_start_loc_cpu).sub_(1)",
        ),
    ),
    "v1/worker/gpu/spec_decode/dflash/speculator.py": (
        (
            "anchor DFlash context at the executed end minus actual rejections",
            "ctx_end = tl.load(target_query_start_loc_ptr + req_idx + 1)",
        ),
        (
            "exclude rejected executed rows from context",
            "valid_ctx_end = ctx_end - num_rejected",
        ),
    ),
}

POLICY = '''
_FI_DFLASH_MAX_K = 7
_FI_DFLASH_START_K = 3
_FI_DFLASH_ROUND_MS = (7.6, 8.234, 9.219, 9.695, 10.682, 11.063, 11.64, 12.278)
_FI_DFLASH_PRIOR = (0.65, 0.60, 0.55, 0.40, 0.40, 0.40, 0.40)
_FI_DFLASH_PRIOR_WEIGHT = 2
_FI_DFLASH_CONF_BINS = (0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99)
_FI_DFLASH_CONF_ACCEPT = (0.12, 0.32, 0.50, 0.64, 0.75, 0.85, 0.93, 0.99)


def _fi_conf_threshold(name: str, default: float) -> float:
    value = float(os.getenv(f"FI_DFL_CONF_{name}", str(default)))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"FI_DFL_CONF_{name} must be in [0, 1]")
    return value


@dataclass
class _FiDFlashConfidence:
    # Basalt include/basalt/core/draft_cum.hpp:35-47,68-94 (DFlash2 table).
    observed: float = 0.0
    expected: float = 0.0

    def threshold(self, base: float, low: float) -> float:
        if self.expected < 0.5:
            return base
        ratio = (self.observed / self.expected - 0.9) / 0.2
        return base + min(1.0, max(0.0, ratio)) * (min(low, base) - base)

    def observe(self, expected: float, accepted: int) -> None:
        self.observed = 0.97 * self.observed + accepted
        self.expected = 0.97 * self.expected + expected


def _fi_profile_range(mode: str, name: str):
    if mode == "nsys":
        return torch.cuda.nvtx.range(name)
    if mode == "torch":
        return torch.profiler.record_function(name)
    return nullcontext()


@dataclass
class _FiDFlashWidthHistory:
    # Beta prior means for acceptance conditional on reaching each position.
    prior: list[float]
    accepted: list[int] = field(default_factory=lambda: [0] * _FI_DFLASH_MAX_K)
    trials: list[int] = field(default_factory=lambda: [0] * _FI_DFLASH_MAX_K)
    observations: int = 0
    choices: int = 0
    last_accepted: int = 0
    next_probe: int = 4


@dataclass
class _FiDFlashWidthStep:
    req_id: str
    reserved_drafts: int
    k_eff: int
    history: _FiDFlashWidthHistory | None
    full_graph: bool = False
    timing_start: torch.Event | None = None
    confidence: _FiDFlashConfidence | None = None
    survival: tuple[float, ...] = ()


class _FiDFlashWidth:
    def __init__(self, mode: str, forced_cap: int | None):
        self.mode = mode
        self.forced_cap = forced_cap
        self.histories: dict[str, _FiDFlashWidthHistory] = {}
        self.global_accepted = [0] * _FI_DFLASH_MAX_K
        self.global_trials = [0] * _FI_DFLASH_MAX_K
        self.feedback: deque[
            tuple[_FiDFlashWidthStep, torch.Event, np.ndarray, np.ndarray, np.ndarray]
        ] = deque()
        self.timings: deque[tuple[int, torch.Event, torch.Event]] = deque()
        # Seed estimates in ms for the same K=7 drafter. Refine using complete
        # target+draft rounds, grouped by their actual FULL target width.
        self.round_ms = list(_FI_DFLASH_ROUND_MS)
        if mode == "conf":
            self.conf_base = _fi_conf_threshold("BASE", 0.35)
            self.conf_low = _fi_conf_threshold("LOW", 0.25)
            self.conf_min_prob = _fi_conf_threshold("MIN_PROB", 0.0)
            self.conf_min_margin = _fi_conf_threshold("MIN_MARGIN", 0.0)
            self.conf_histories: dict[str, _FiDFlashConfidence] = {}
            self.conf_cpu = torch.empty(
                (_FI_DFLASH_MAX_K, 2), dtype=torch.float32, pin_memory=True
            )
            self.conf_ready = torch.Event()
            self.conf_req_id: str | None = None
            self.conf_waits = 0
            self.conf_wait_ms_total = 0.0
            self.conf_misses = 0
        if mode == "auto":
            raw = os.getenv("FI_DFL_WIDTH_MS")
            if raw is not None:
                try:
                    self.round_ms = [float(value) for value in raw.split(",")]
                except ValueError:
                    self.round_ms = []
                if len(self.round_ms) != _FI_DFLASH_MAX_K + 1 or not all(
                    math.isfinite(ms) and ms > 0 for ms in self.round_ms
                ):
                    raise ValueError(
                        "FI_DFL_WIDTH_MS must contain 8 positive finite milliseconds "
                        "in k_eff order (0..7)"
                    )
            self.floor_mode = os.getenv("FI_DFL_WIDTH_FLOOR", "bf16").strip()
            if self.floor_mode not in ("bf16", "off", "calib"):
                raise ValueError("FI_DFL_WIDTH_FLOOR must be bf16, off, or calib")
            if raw is not None and os.environ.get("FI_PLAN") in ("run38", "run39", "run40"):
                logger.info("FI_DFL_WIDTH cost table floor=%s round_ms=%s",
                            self.floor_mode, self.round_ms)
            self.round_ms_floor = (
                self.round_ms.copy() if self.floor_mode == "bf16" else [0.0] * len(self.round_ms)
            )
            self.timed_rounds = [0] * len(self.round_ms)
            self.request_width_hist: dict[str, list[int]] = {}
        self.steps = 0
        self._reset_stats()

    @classmethod
    def for_runner(cls, runner: "GPUModelRunner") -> "_FiDFlashWidth | None":
        mode = os.getenv("FI_DFL_WIDTH", "0").strip()
        if mode in ("", "0"):
            return None

        cap = None
        if mode not in ("auto", "conf"):
            if mode not in ("+0", "1", "2", "3", "4", "5", "6", "7"):
                raise ValueError("FI_DFL_WIDTH must be 0, auto, conf, +0, or 1..7")
            cap = int(mode)

        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

        parallel = runner.parallel_config
        if (
            not current_platform.is_cuda()
            or not isinstance(runner.speculator, DFlash2Speculator)
            or runner.num_speculative_steps != _FI_DFLASH_MAX_K
            or runner.decode_query_len != _FI_DFLASH_MAX_K + 1
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or runner.dp_size != 1
            or runner.use_dcp
            or runner.pcp_manager is not None
            or runner.cache_config.enable_prefix_caching
            or runner.adaptive_verification is not None
        ):
            raise ValueError(
                "FI_DFL_WIDTH is set but cannot be active: requires CUDA DFlash2 K=7, one bonus "
                "token, TP=PP=DP=1, and context parallelism, "
                "prefix caching and stock adaptive verification disabled"
            )
        return cls(mode, cap)

    def _reset_stats(self) -> None:
        self.width_hist = [0] * (_FI_DFLASH_MAX_K + 1)
        self.accepted_hist = [0] * (_FI_DFLASH_MAX_K + 1)
        self.proposed = [0] * (_FI_DFLASH_MAX_K + 1)
        self.verified = [0] * (_FI_DFLASH_MAX_K + 1)
        self.accepted = [0] * (_FI_DFLASH_MAX_K + 1)
        self.full_hits = [0] * (_FI_DFLASH_MAX_K + 1)

    def forget(self, req_id: str) -> None:
        self.histories.pop(req_id, None)
        if self.mode == "auto":
            hist = self.request_width_hist.pop(req_id, None)
            if hist is not None:
                logger.info("FI_DFL_WIDTH request=%s k_eff=%s", req_id, hist)
                logger.info(
                    "FI_DFL_WIDTH final request=%s floor=%s timed_rounds=%s round_ms=%s",
                    req_id, self.floor_mode, self.timed_rounds,
                    [round(ms, 3) for ms in self.round_ms],
                )
        if self.mode == "conf":
            self.conf_histories.pop(req_id, None)
            if self.conf_req_id == req_id:
                self.conf_req_id = None

    def remember_proposal(
        self, runner: "GPUModelRunner", batch: InputBatch, num_spec_tokens: int
    ) -> None:
        self.conf_req_id = None
        speculator = runner.speculator
        suffix = getattr(runner, "_fi_dflash_suffix", None)
        if (
            num_spec_tokens == 0
            or batch.num_reqs != 1
            or (suffix is not None and suffix.copy_width(batch.req_ids[0]))
            or speculator.context_kv_only
            or runner.sampler.sampling_states.temperature.np[batch.idx_mapping_np[0]] != 0
        ):
            return
        # Same stream as the draft graph, before the next proposal can overwrite
        # the device result. Transfer only seven (probability, margin) pairs.
        confidence = speculator.candidate_sampler.fi_confidence
        assert confidence is not None
        self.conf_cpu.copy_(confidence[0], non_blocking=True)
        self.conf_ready.record(runner.main_stream)
        self.conf_req_id = batch.req_ids[0]

    def _confidence_width(
        self, req_id: str, available: int
    ) -> tuple[int, _FiDFlashConfidence | None, tuple[float, ...]]:
        if self.conf_req_id != req_id:
            self.conf_misses += 1
            return available, None, ()
        self.conf_req_id = None
        # A deterministic per-proposal gate needs the current proposal, even
        # when the CPU reaches dispatch before the drafter has finished.
        if not self.conf_ready.query():
            self.conf_waits += 1
            wait_start = time.perf_counter()
            # A non-blocking CUDA event spin-waits without an OS wake-up.
            self.conf_ready.synchronize()
            self.conf_wait_ms_total += (time.perf_counter() - wait_start) * 1000
            self.consume_ready()
        state = self.conf_histories.get(req_id)
        if state is None:
            state = self.conf_histories[req_id] = _FiDFlashConfidence()
        threshold = state.threshold(self.conf_base, self.conf_low)
        survival = []
        cumulative = 1.0
        for prob, margin in self.conf_cpu.numpy()[:available]:
            prob, margin = float(prob), float(margin)
            if not (math.isfinite(prob) and math.isfinite(margin)):
                break
            cumulative *= _FI_DFLASH_CONF_ACCEPT[bisect_right(_FI_DFLASH_CONF_BINS, prob)]
            keep = (
                cumulative >= threshold
                and prob >= self.conf_min_prob
                and margin >= self.conf_min_margin
            )
            if survival and not keep:
                break
            survival.append(cumulative)
            if not keep:
                break
        # Always verify one available draft: on G4 even 0.12 acceptance at k=1
        # gives 1.12 / 8.234 tokens/ms versus 1 / 7.6 at k=0.
        return max(1, len(survival)), state if survival else None, tuple(survival)

    def _choose(self, history: _FiDFlashWidthHistory, available: int) -> int:
        history.choices += 1
        start_k = min(available, _FI_DFLASH_START_K)
        if history.choices >= history.next_probe:
            history.next_probe += 32
            return available
        if not history.observations:
            return start_k
        if history.choices <= 8 and history.last_accepted >= _FI_DFLASH_START_K:
            # Confirm high acceptance early enough for short requests.
            return available
        survival = expected = 1.0
        best_k = 0
        best_rate = 1.0 / self.round_ms[0]
        start_rate = best_rate
        for k in range(1, available + 1):
            i = k - 1
            survival *= (
                history.accepted[i] + _FI_DFLASH_PRIOR_WEIGHT * history.prior[i]
            ) / (history.trials[i] + _FI_DFLASH_PRIOR_WEIGHT)
            expected += survival
            rate = expected / self.round_ms[k]
            if k == start_k:
                start_rate = rate
            if rate > best_rate:
                best_k, best_rate = k, rate
        # Avoid dropping below the default width on small, noisy gains.
        if best_k < start_k:
            if best_rate <= 1.03 * start_rate:
                return start_k
            # Narrow rounds censor deeper positions. Probe within eight choices.
            history.next_probe = min(history.next_probe, history.choices + 8)
        return best_k

    def execution_view(
        self, runner: "GPUModelRunner", scheduled: SchedulerOutput
    ) -> tuple[SchedulerOutput, _FiDFlashWidthStep | None]:
        if (
            runner.req_states.num_reqs != 1
            or len(scheduled.num_scheduled_tokens) != 1
            or scheduled.scheduled_new_reqs
            or scheduled.scheduled_encoder_inputs
            or scheduled.has_structured_output_requests
            or runner.kv_connector is not NO_OP_KV_CONNECTOR
        ):
            return scheduled, None

        req_id, rows = next(iter(scheduled.num_scheduled_tokens.items()))
        suffix = getattr(runner, "_fi_dflash_suffix", None)
        if suffix is not None and suffix.copy_width(req_id):
            return scheduled, None
        idx = runner.req_states.req_id_to_index[req_id]
        computed_prefill = runner.req_states.num_computed_prefill_tokens[idx]
        if computed_prefill < runner.req_states.prefill_len.np[idx]:
            return scheduled, None

        drafts = scheduled.scheduled_spec_decode_tokens.get(req_id, [])
        available = len(drafts)
        if (
            rows != 1 + available
            or rows != scheduled.total_num_scheduled_tokens
            or available > _FI_DFLASH_MAX_K
        ):
            return scheduled, None

        history = confidence = None
        survival = ()
        k_eff = available
        if self.forced_cap is not None:
            k_eff = min(available, self.forced_cap)
        elif available and self.mode == "conf":
            k_eff, confidence, survival = self._confidence_width(req_id, available)
        elif available:
            history = self.histories.get(req_id)
            if history is None:
                # Snapshot the pooled conditional rates as a weak request prior.
                prior = [
                    (self.global_accepted[i] + 8 * base) / (self.global_trials[i] + 8)
                    for i, base in enumerate(_FI_DFLASH_PRIOR)
                ]
                history = self.histories[req_id] = _FiDFlashWidthHistory(prior)
            k_eff = self._choose(history, available)

        step = _FiDFlashWidthStep(
            req_id, available, k_eff, history, confidence=confidence, survival=survival
        )
        if k_eff == available:
            return scheduled, step
        # EngineCore retires the original reservation from the returned token
        # count. Keep the execution row counts and draft prefix local here.
        executed = replace(
            scheduled,
            num_scheduled_tokens={req_id: 1 + k_eff},
            total_num_scheduled_tokens=1 + k_eff,
            scheduled_spec_decode_tokens={req_id: drafts[:k_eff]} if k_eff else {},
        )
        return executed, step

    def remember(
        self, step: _FiDFlashWidthStep, output: AsyncOutput, stream: torch.Stream
    ) -> None:
        proposed = output.num_drafted_tokens_per_req_np
        verified = output.num_verified_tokens_per_req_np
        assert proposed is not None and verified is not None
        self.feedback.append(
            (step, output.copy_event, output.num_sampled_tokens_np, proposed, verified)
        )
        if self.mode == "auto":
            # Count executed rounds here so removal includes copies still in flight.
            hist = self.request_width_hist.get(step.req_id)
            if hist is None:
                hist = self.request_width_hist[step.req_id] = [0] * (_FI_DFLASH_MAX_K + 1)
            hist[step.k_eff] += 1
        if step.timing_start is not None:
            end = torch.Event(enable_timing=True)
            end.record(stream)
            self.timings.append((step.k_eff, step.timing_start, end))

    def consume_ready(self) -> None:
        while self.timings and self.timings[0][2].query():
            k, start, end = self.timings.popleft()
            elapsed = start.elapsed_time(end)
            if math.isfinite(elapsed) and elapsed > 0:
                self.round_ms[k] += 0.1 * (elapsed - self.round_ms[k])
                if self.mode == "auto":
                    self.timed_rounds[k] += 1
                    if self.floor_mode == "calib" and self.timed_rounds[k] == 64:
                        self.round_ms_floor[k] = 0.9 * self.round_ms[k]
                    self.round_ms[k] = max(self.round_ms[k], self.round_ms_floor[k])

        while self.feedback and self.feedback[0][1].query():
            step, _, sampled_cpu, proposed_cpu, verified_cpu = self.feedback.popleft()
            k = step.k_eff
            accepted = max(0, int(sampled_cpu[0]) - 1)
            proposed = int(proposed_cpu[0])
            verified = int(verified_cpu[0])
            assert 0 <= accepted <= verified <= min(k, proposed)
            if verified and step.confidence is not None:
                step.confidence.observe(sum(step.survival[:verified]), accepted)
            history = step.history
            if verified and history is not None:
                live = self.histories.get(step.req_id) is history
                if live:
                    history.observations += 1
                    history.last_accepted = accepted
                # A rejected position is observed; later positions are censored.
                # Full acceptance at a short width censors the whole suffix.
                for i in range(min(accepted + 1, verified)):
                    hit = int(i < accepted)
                    self.global_accepted[i] += hit
                    self.global_trials[i] += 1
                    if live:
                        history.accepted[i] += hit
                        history.trials[i] += 1

            self.steps += 1
            self.width_hist[k] += 1
            self.accepted_hist[accepted] += 1
            self.proposed[k] += proposed
            self.verified[k] += verified
            self.accepted[k] += accepted
            self.full_hits[k] += int(step.full_graph)
            if self.steps % 200 == 0:
                logger.info(
                    "FI_DFL_WIDTH stats mode=%s steps=%d k_eff=%s accepted_hist=%s "
                    "proposed_by_k=%s verified_by_k=%s accepted_by_k=%s "
                    "full_graph_hits=%d full_graph_hits_by_k=%s round_ms=%s",
                    self.mode, self.steps, self.width_hist, self.accepted_hist,
                    self.proposed, self.verified, self.accepted, sum(self.full_hits),
                    self.full_hits, [round(ms, 3) for ms in self.round_ms],
                )
                if self.mode == "conf":
                    logger.info(
                        "FI_DFL_CONF stats steps=%d waits=%d wait_ms_total=%.3f misses=%d",
                        self.steps, self.conf_waits, self.conf_wait_ms_total, self.conf_misses,
                    )
                self._reset_stats()


'''

EDITS = {
    DFLASH2: (
        (
            "pass an optional confidence output to the selector walk",
            "    realized_scores_ptr,\n    num_steps: tl.constexpr,",
            "    realized_scores_ptr,\n    fi_confidence_ptr,\n"
            "    FI_CONFIDENCE: tl.constexpr,\n    num_steps: tl.constexpr,",
        ),
        (
            "export selected draft probability and its probability margin",
            "        previous = index\n",
            """        if FI_CONFIDENCE:
            # Unit-temperature confidence over the realized selector candidates.
            logits = scores.to(tl.float32)
            weights = tl.exp(logits - tl.max(logits, 0))
            chosen = tl.sum(tl.where(offsets == index, weights, 0.0), 0)
            alternative = tl.max(tl.where(offsets == index, 0.0, weights), 0)
            total = tl.sum(weights, 0)
            tl.store(fi_confidence_ptr + 2 * flat, chosen / total, mask=valid)
            tl.store(fi_confidence_ptr + 2 * flat + 1, (chosen - alternative) / total, mask=valid)
        previous = index
""",
        ),
        (
            "allocate confidence storage only for the enabled DFlash2 sampler",
            "        self.num_steps = num_steps\n        self.top_k = top_k\n",
            f"""        {MARKER}
        self.num_steps = num_steps
        self.top_k = top_k
        self.fi_confidence: torch.Tensor | None = None
""",
        ),
        (
            "wire the selector confidence output into the existing draft graph",
            "            self.scores,\n            num_steps=self.num_steps,",
            """            self.scores,
            self.scores if self.fi_confidence is None else self.fi_confidence,
            FI_CONFIDENCE=self.fi_confidence is not None,
            num_steps=self.num_steps,""",
        ),
    ),
    GRAPHS: (
        (
            "forward explicit request sizes through ModelCudaGraphManager",
            '''        ubatch_runner: "UBatchRunner | None" = None,
    ):
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.hidden_states: torch.Tensor | None = None
''',
            f'''        ubatch_runner: "UBatchRunner | None" = None,
        decode_request_sizes: Sequence[int] | None = None,
    ):
        {MARKER}
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
            decode_request_sizes=decode_request_sizes,
        )
        self.hidden_states: torch.Tensor | None = None
''',
        ),
    ),
    RUNNER: (
        (
            "import host policy dependencies",
            """import functools
import gc
import time
from collections.abc import Generator, Iterable
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import replace
""",
            """import functools
import gc
import math
import os
import time
from bisect import bisect_right
from collections import deque
from collections.abc import Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
""",
        ),
        (
            "define the DFlash2 history, probes and confidence policy",
            "logger = init_logger(__name__)\n\n\nclass GPUModelRunner",
            f"logger = init_logger(__name__)\n\n\n{MARKER}\n{POLICY}class GPUModelRunner",
        ),
        (
            "initialize the optional policy state",
            "        self.adaptive_verification: AdaptiveVerificationManager | None = None\n",
            "        self.adaptive_verification: AdaptiveVerificationManager | None = None\n"
            "        self._fi_dflash_width: _FiDFlashWidth | None = None\n"
            "        self._fi_profile = os.getenv(\"FI_PROFILE_RANGES\", \"\")\n",
        ),
        (
            "configure the target for eight exact C=1 FULL decode shapes",
            """        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
                self.decode_query_len
            ),
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
        )
""",
            """        self._fi_dflash_width = _FiDFlashWidth.for_runner(self)
        if self._fi_dflash_width is not None and self._fi_dflash_width.mode == "conf":
            candidate_sampler = self.speculator.candidate_sampler
            if candidate_sampler.fi_confidence is None:
                candidate_sampler.fi_confidence = candidate_sampler.scores.new_empty(
                    (candidate_sampler.scores.shape[0], _FI_DFLASH_MAX_K, 2)
                )
        decode_query_lens = self.vllm_config.get_decode_cudagraph_query_lens(
            self.decode_query_len
        )
        decode_request_sizes = None
        if self._fi_dflash_width is not None:
            if not (
                cudagraph_mode.separate_routine()
                and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            ):
                raise ValueError("FI_DFL_WIDTH requires a separate FULL decode graph mode")
            decode_request_sizes = [1]
            single_request_widths = {q: 1 for q in range(1, _FI_DFLASH_MAX_K + 2)}
            if self.max_num_reqs > 1:
                # Preserve the stock FULL shapes for ineligible multi-request batches.
                single_request_widths.update(
                    (q, max(1, size)) for q, size in decode_query_lens.items()
                )
                stock_sizes = self.compilation_config.decode_cudagraph_capture_request_sizes
                decode_request_sizes = sorted({1, *(stock_sizes or [])})
            decode_query_lens = single_request_widths
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_lens=decode_query_lens,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
            decode_request_sizes=decode_request_sizes,
        )
""",
        ),
        (
            "check and log the actually captured target descriptors",
            "                    self.model_state.capture_inner_cudagraphs(\n",
            """                    if self._fi_dflash_width is not None and not profile_only:
                        shapes = sorted(
                            (d.num_reqs, d.num_tokens, d.uniform_token_count)
                            for d in self.cudagraph_manager.graphs
                            if d.cg_mode == CUDAGraphMode.FULL
                            and d.num_reqs == 1
                            and d.uniform_token_count is not None
                            and d.num_active_loras == 0
                        )
                        expected = [(1, q, q) for q in range(1, _FI_DFLASH_MAX_K + 2)]
                        if shapes != expected:
                            raise RuntimeError(
                                f"FI_DFL_WIDTH expected target graphs {expected}, got {shapes}"
                            )
                        logger.info("FI_DFL_WIDTH captured target graphs %s", shapes)
                    self.model_state.capture_inner_cudagraphs(
""",
        ),
        (
            "discard request-local acceptance history on removal",
            """    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
""",
            """    def _remove_request(self, req_id: str) -> bool:
        if self._fi_dflash_width is not None:
            self._fi_dflash_width.forget(req_id)
        # Call model_state.remove_request *before* req_states.remove_request
""",
        ),
        (
            "consume completed feedback before updating live requests",
            """        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
""",
            """        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            if self._fi_dflash_width is not None:
                self._fi_dflash_width.consume_ready()
            self.draft_tokens_handler.begin_step(scheduler_output)
""",
        ),
        (
            "dispatch using the worker execution view after scheduler updates",
            """        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
""",
            """        execution_output = scheduler_output
        width_step = None
        if self._fi_dflash_width is not None and not (dummy_run or is_profile):
            execution_output, width_step = self._fi_dflash_width.execution_view(
                self, scheduler_output
            )

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(execution_output.num_scheduled_tokens)
        num_toks = execution_output.total_num_scheduled_tokens
        max_query_len: int | None = max(execution_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            execution_output, dummy_run
        )
""",
        ),
        (
            "build input, attention and logit offsets from executed rows",
            """            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
""",
            """            input_batch = self.prepare_inputs(
                execution_output, batch_req_state, batch_desc, num_active_loras
            )
""",
        ),
        (
            "record an exact-width FULL graph hit and time eligible auto rounds",
            """        self.step_timing.forward_start()

        # Run model.
""",
            """        self.step_timing.forward_start()
        if width_step is not None:
            width_step.full_graph = (
                batch_desc.cg_mode == CUDAGraphMode.FULL
                and batch_desc.num_reqs == 1
                and batch_desc.num_tokens == batch_desc.uniform_token_count
                == width_step.k_eff + 1
            )
            if (
                width_step.full_graph
                and width_step.reserved_drafts == _FI_DFLASH_MAX_K
                and scheduler_output.num_spec_tokens_to_schedule == _FI_DFLASH_MAX_K
                and not scheduler_output.skip_drafts
            ):
                width_step.timing_start = torch.Event(enable_timing=True)
                width_step.timing_start.record(self.main_stream)

        # Run model.
        phase = "fi_prefill" if input_batch.has_prefill else "fi_target"
""",
        ),
        (
            "annotate target graph replay for the profile stage",
            "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n",
            """            with _fi_profile_range(self._fi_profile, phase):
                model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
""",
        ),
        (
            "annotate the eager and piecewise target forward paths",
            "            with set_forward_context(\n                attn_metadata,\n",
            """            with _fi_profile_range(self._fi_profile, phase), set_forward_context(
                attn_metadata,
""",
        ),
        (
            "annotate the target head independently of its GEMM kernel name",
            "            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n",
            """            with _fi_profile_range(self._fi_profile, "fi_lm_head"):
                logits = self.model_state.compute_sample_logits(sample_hidden_states)
""",
        ),
        (
            "annotate the drafter proposal path",
            "            with self.draft_context():\n                draft_tokens = self.speculator.propose(\n",
            """            with self.draft_context(), _fi_profile_range(self._fi_profile, "fi_drafter"):
                draft_tokens = self.speculator.propose(
""",
        ),
        (
            "carry the latest realized draft confidence to the next verify dispatch",
            "                    mm_inputs=mm_inputs,\n                )\n            if self.pcp_manager is not None:\n",
            """                    mm_inputs=mm_inputs,
                )
            if self._fi_dflash_width is not None and self._fi_dflash_width.mode == "conf":
                self._fi_dflash_width.remember_proposal(self, input_batch, num_spec_tokens)
            if self.pcp_manager is not None:
""",
        ),
        (
            "carry width metadata on the execute/sample boundary",
            """                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )
""",
            """                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
            fi_dflash_width_step=width_step,
        )
""",
        ),
        (
            "add a defaulted width tag to execute state",
            "    num_spec_tokens_to_schedule: int\n\n\nclass BatchReqState",
            "    num_spec_tokens_to_schedule: int\n"
            "    fi_dflash_width_step: _FiDFlashWidthStep | None = None\n\n\n"
            "class BatchReqState",
        ),
        (
            "recover the width tag when sampling the executed batch",
            """        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None
""",
            """        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        width_step = self.execute_model_state.fi_dflash_width_step
        self.execute_model_state = None
""",
        ),
        (
            "report real proposed and verified counts even for a zero cap",
            """        num_drafted_tokens_per_req, num_verified_tokens_per_req = (
            self._get_num_drafted_and_verified(input_batch)
        )
""",
            """        num_drafted_tokens_per_req, num_verified_tokens_per_req = (
            self._get_num_drafted_and_verified(
                input_batch, report_no_verify=width_step is not None
            )
        )
""",
        ),
        (
            "reuse async count copies and leave proposal K and rollback untouched",
            """        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)

        return async_output
""",
            """        if self.speculator is not None and self.kv_connector.requires_step_completion:
            # The output copy was enqueued before the drafter's KV writes.
            async_output.wait_for_stream(self.main_stream)

        if width_step is not None:
            assert self._fi_dflash_width is not None
            self._fi_dflash_width.remember(width_step, async_output, self.main_stream)
        return async_output
""",
        ),
        (
            "count GPU drafts independently of the executed logit width",
            """    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        \"\"\"Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        \"\"\"
        if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
""",
            """    def _get_num_drafted_and_verified(
        self, input_batch: InputBatch, *, report_no_verify: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        \"\"\"Drafted and verified draft tokens per request.

        Must run before the drafter overwrites the draft tokens being verified.
        \"\"\"
        if self.speculator is None or (
            input_batch.num_draft_tokens_per_req is None and not report_no_verify
        ):
            return None, None
""",
        ),
    ),
}


def require_anchor(path, source, description, anchor):
    matches = source.count(anchor)
    if matches != 1:
        raise ValueError(
            f"{path}: anchor for '{description}' matched {matches} times "
            f"(expected 1). Anchor: {anchor!r}"
        )


def patched_source(path, source, edits):
    marked = MARKER in source
    if marked:
        require_anchor(path, source, "patch marker", MARKER)
    for description, before, after in edits:
        require_anchor(path, source, description, after if marked else before)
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


def main():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found. Run with the VM venv's Python.")
    package = Path(next(iter(spec.submodule_search_locations))).resolve()

    for relative_path, checks in CHECKS.items():
        path = package / relative_path
        source = path.read_text(encoding="utf-8")
        for description, anchor in checks:
            require_anchor(path, source, description, anchor)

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
        sys.exit(f"FI_DFL_WIDTH patch failed: {error}")
