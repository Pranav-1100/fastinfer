#!/usr/bin/env python3
"""Install device-side DFlash2 verification widths on vLLM 32f238dfd7."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


GPU = "v1/worker/gpu/"
RUNTIME = GPU + "spec_decode/dflash2/fi_adapt.py"
MARKER = "# fastinfer: FI_DFL_ADAPT (32f238dfd7)"

RUNTIME_SOURCE = f"{MARKER}\n" + '''"""Predictable prefix stopping and optional nonblocking exact-shape dispatch."""

from dataclasses import replace
from math import isfinite
from os import getenv

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.async_utils import new_d2h_stream, stream
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

logger = init_logger(__name__)


@triton.jit
def _update_widths(
    scores, draft_temperature, slots, sampled, verified,
    confidence, calibration, widths,
    threshold,
    BUDGET: tl.constexpr, STEPS: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr, PROBABILISTIC: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    sampled_count = tl.load(sampled + row)
    accepted = tl.maximum(sampled_count - 1, 0)
    observed = tl.load(calibration + 2 * slot)
    expected = tl.load(calibration + 2 * slot + 1)
    if verified is not None:
        offered = tl.where(sampled_count > 0, tl.load(verified + row), 0)
        if offered > 0:
            # The first rejection is a trial. Its unvisited suffix is censored.
            trials = tl.minimum(offered, accepted + 1)
            total = 0.0
            for step in tl.static_range(STEPS):
                prob = tl.load(confidence + slot * STEPS + step)
                total += tl.where(step < trials, prob, 0.0)
            observed = 0.95 * observed + 0.05 * (accepted / trials)
            expected = 0.95 * expected + 0.05 * (total / trials)
        else:
            # Return toward the neutral prior during zero-width windows.
            observed = 0.95 * observed + 0.05 * 0.75
            expected = 0.95 * expected + 0.05 * 0.75
        tl.store(calibration + 2 * slot, observed)
        tl.store(calibration + 2 * slot + 1, expected)

    width = 0
    survival = 1.0
    correction = tl.minimum(1.5, tl.maximum(0.2, observed / tl.maximum(expected, 1e-6)))
    if BUDGET > 0:
        temperature = 1.0
        if PROBABILISTIC:
            temp = tl.load(draft_temperature + slot)
            temperature = tl.where(temp > 0.0, temp, 1.0)
        lanes = tl.arange(0, BLOCK_K)
        for step in tl.static_range(STEPS):
            prob = 0.0
            if step < BUDGET:
                # Realized conditional logits, along the proposed prefix.
                # The maximum softmax probability is available before drawing
                # this token, even when the sampled token is not the argmax.
                logits = tl.load(
                    scores + (row * STEPS + step) * TOP_K + lanes,
                    mask=lanes < TOP_K,
                    other=-float("inf"),
                ).to(tl.float32)
                peak = tl.max(logits, axis=0)
                safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
                mass = tl.sum(tl.exp((logits - safe_peak) / temperature), axis=0)
                prob = tl.where(mass > 0.0, 1.0 / mass, 0.0)
                survival *= tl.minimum(1.0, correction * prob)
                width += (survival >= threshold).to(tl.int32)
            tl.store(confidence + slot * STEPS + step, prob)
    tl.store(widths + slot, width)


class DFlashAdaptiveWidth:
    def __init__(self, runner):
        config = runner.speculative_config
        self.threshold = float(getenv("FI_DFL_ADAPT_T", "0.25"))
        if not isfinite(self.threshold) or not 0.0 < self.threshold <= 1.0:
            raise ValueError("FI_DFL_ADAPT_T must be in (0, 1]")
        self.interval = int(getenv("FI_DFL_ADAPT_LOG_EVERY", "200"))
        if self.interval <= 0:
            raise ValueError("FI_DFL_ADAPT_LOG_EVERY must be positive")

        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

        if (
            not isinstance(runner.speculator, DFlash2Speculator)
            or runner.device.type != "cuda"
            or runner.parallel_config.tensor_parallel_size != 1
            or runner.parallel_config.pipeline_parallel_size != 1
            or runner.dp_size != 1
            or runner.use_dcp
            or runner.pcp_manager is not None
            or runner.lora_config is not None
            or runner.adaptive_verification is not None
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or runner.vllm_config.watermark_config is not None
            or runner.model_config.enable_trace_replay
            or runner.cache_config.enable_prefix_caching
            or runner.kv_connector is not NO_OP_KV_CONNECTOR
            or runner.aux_output_connector is not None
            or config.rejection_sample_method != "standard"
            or runner.speculator.context_kv_only
            or getenv("FI_DFL_STRUCT") == "1"
            or getenv("FI_DFL_SUFFIX") == "1"
        ):
            raise ValueError(
                "FI_DFL_ADAPT requires single-GPU neural DFlash2 with standard "
                "rejection, one bonus and no prefix cache, transfer connectors, LoRA, "
                "watermark, trace replay or competing draft overlays"
            )

        self.steps = runner.num_speculative_steps
        self.widths = torch.full(
            (runner.max_num_reqs,), self.steps, dtype=torch.int32, device=runner.device
        )
        self.confidence = torch.zeros(
            (runner.max_num_reqs, self.steps), device=runner.device, dtype=torch.float32
        )
        self.calibration = self.confidence.new_full((runner.max_num_reqs, 2), 0.75)

        self.copy_stream = new_d2h_stream(runner.device)
        self.event = torch.Event()
        self.width_gpu = self.widths.new_empty(1)
        self.width_cpu = torch.empty(1, dtype=torch.int32, pin_memory=True)
        self.pending_req = None
        self.pending_current = False
        self.rounds = self.requests = self.chosen = self.accepted = self.physical = 0
        logger.info(
            "FI_DFL_ADAPT enabled threshold=%.3f log_every=%d",
            self.threshold, self.interval,
        )

    def reset_slot(self, slot):
        self.widths[slot] = self.steps
        self.confidence[slot].zero_()
        self.calibration[slot].fill_(0.75)

    def execution_view(self, runner, output):
        # This hint is valid only for the immediately preceding proposal.
        # A busy event keeps the scheduled-width graph and GPU masking path.
        if self.pending_req is None or not self.event.query():
            return output
        req_id, self.pending_req = self.pending_req, None
        if (
            not self.pending_current
            or output.has_structured_output_requests
            or output.scheduled_new_reqs
            or output.scheduled_encoder_inputs
            or len(output.num_scheduled_tokens) != 1
            or req_id not in output.num_scheduled_tokens
        ):
            return output
        drafts = output.scheduled_spec_decode_tokens.get(req_id, ())
        rows = output.num_scheduled_tokens[req_id]
        slot = runner.req_states.req_id_to_index.get(req_id)
        if (
            slot is None
            or runner.req_states.num_computed_prefill_tokens[slot]
                < runner.req_states.prefill_len.np[slot]
            or rows != len(drafts) + 1
        ):
            return output
        # Keep one physical draft slot even at logical width zero. It is a
        # placeholder so the standard speculative sampler emits one target draw.
        needed = max(2, int(self.width_cpu[0]) + 1)
        for q in range(needed, rows):
            manager = runner.cudagraph_manager
            desc = manager.dispatch(1, q, q, 0, max_query_len=q)
            if (
                desc.cg_mode == CUDAGraphMode.FULL
                and desc.uniform_token_count == q
                and desc.num_reqs == 1
                and desc.num_tokens == q
                and desc in manager.graphs
            ):
                return replace(
                    output,
                    num_scheduled_tokens={req_id: q},
                    total_num_scheduled_tokens=q,
                    scheduled_spec_decode_tokens={req_id: drafts[:q - 1]},
                )
        return output

    def publish(self, runner, batch, sampled, verified, budget):
        sampler = runner.speculator.candidate_sampler
        temperature = runner.sampler.sampling_states.draft_temperature.gpu
        _update_widths[(batch.num_reqs,)](
            sampler.scores, temperature, batch.idx_mapping, sampled,
            verified if batch.fi_adapt_widths is not None else None,
            self.confidence, self.calibration, self.widths, self.threshold,
            BUDGET=budget,
            STEPS=self.steps,
            TOP_K=sampler.top_k,
            BLOCK_K=triton.next_power_of_2(sampler.top_k),
            PROBABILISTIC=runner.speculator.draft_logits is not None,
            num_warps=4,
        )

        # A new proposal makes any older copy stale even if it later completes.
        self.pending_current = False
        graph_mode = runner.cudagraph_manager.cudagraph_mode
        if (
            self.pending_req is not None
            or not graph_mode.separate_routine()
            or graph_mode.decode_mode() != CUDAGraphMode.FULL
            or batch.num_reqs != 1
            or batch.has_structured_output_reqs
            or budget <= 1
        ):
            return
        slot = int(batch.idx_mapping_np[0])
        self.width_gpu.copy_(self.widths[slot:slot + 1])
        self.copy_stream.wait_stream(runner.main_stream)
        with stream(self.copy_stream, runner.main_stream):
            self.width_cpu.copy_(self.width_gpu, non_blocking=True)
            self.event.record()
        self.pending_req = batch.req_ids[0]
        self.pending_current = True

    def record_stats(self, sampled, verified, physical):
        self.rounds += 1
        self.requests += len(verified)
        self.chosen += sum(verified)
        self.accepted += sum(max(int(count) - 1, 0) for count in sampled)
        self.physical += sum(physical)
        if self.rounds % self.interval == 0:
            logger.info(
                "FI_DFL_ADAPT stats rounds=%d requests=%d mean_width=%.3f "
                "mean_accepted=%.3f acceptance=%.3f mean_physical_width=%.3f",
                self.rounds, self.requests, self.chosen / self.requests,
                self.accepted / self.requests, self.accepted / max(self.chosen, 1),
                self.physical / self.requests,
            )
            self.requests = self.chosen = self.accepted = self.physical = 0
'''


def insert(anchor, addition):
    return anchor, anchor + addition


EDITS = {
    GPU + "model_runner.py": (
        insert(
            "        self.step_timing = StepTimingCollector()\n",
            f"        {MARKER}\n        self._fi_dflash_adapt = None\n",
        ),
        (
            "    def _init_kv_zero_meta(self) -> None:\n",
            '''        from os import getenv as fi_adapt_getenv

        if not is_profiling and fi_adapt_getenv("FI_DFL_ADAPT") == "1":
            from vllm.v1.worker.gpu.spec_decode.dflash2.fi_adapt import DFlashAdaptiveWidth

            self._fi_dflash_adapt = DFlashAdaptiveWidth(self)

    def _init_kv_zero_meta(self) -> None:
''',
        ),
        insert(
            "            self.model_state.add_request(req_index, new_req_data)\n",
            '''            if self._fi_dflash_adapt is not None:
                self._fi_dflash_adapt.reset_slot(req_index)
''',
        ),
        insert(
            "        randomize_inputs: bool = False,\n"
            "    ) -> ModelRunnerOutput | IntermediateTensors | None:\n",
            '''        if self._fi_dflash_adapt is not None and not (dummy_run or is_profile):
            # Legacy width may have supplied the captured buckets at startup.
            # All live width choices belong to the device policy in this mode.
            if hasattr(self, "_fi_dflash_width"):
                self._fi_dflash_width = None
            scheduler_output = self._fi_dflash_adapt.execution_view(self, scheduler_output)

''',
        ),
        (
            "        if self.pcp_manager is not None:\n"
            "            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)\n",
            '''        if (
            self._fi_dflash_adapt is not None
            and input_batch.num_draft_tokens
            and not input_batch.has_structured_output_reqs
        ):
            input_batch.fi_adapt_widths = self._fi_dflash_adapt.widths
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)
''',
        ),
        (
            "        # Start async output copy here so that it can overlap with speculator proposal.\n",
            '''        if input_batch.fi_adapt_widths is not None:
            num_verified_tokens_per_req = torch.minimum(
                num_verified_tokens_per_req, input_batch.fi_adapt_widths[input_batch.idx_mapping]
            )
        # Start async output copy here so that it can overlap with speculator proposal.
''',
        ),
        (
            "        # Collect KV transfer results now; finalize saves after the drafter runs.\n",
            '''        if input_batch.fi_adapt_widths is not None:
            async_output.fi_adapt_stats = (
                self._fi_dflash_adapt,
                (input_batch.num_draft_tokens_per_req > 0) & ~input_batch.is_prefilling_np,
                input_batch.num_draft_tokens_per_req,
            )
        # Collect KV transfer results now; finalize saves after the drafter runs.
''',
        ),
        (
            "        if defer_kv_finalize:\n",
            '''        if self._fi_dflash_adapt is not None:
            self._fi_dflash_adapt.publish(
                self, input_batch, num_sampled, num_verified_tokens_per_req, num_spec_tokens
            )
        if defer_kv_finalize:
''',
        ),
    ),
    GPU + "cudagraph_utils.py": (
        (
            "        # Uniform decode query length -> the most requests a batch of it has.\n",
            '''        from os import getenv as fi_adapt_getenv

        if (
            type(self) is ModelCudaGraphManager
            and fi_adapt_getenv("FI_DFL_ADAPT") == "1"
            and decode_request_sizes is None
            and self.compilation_config.decode_cudagraph_capture_request_sizes
        ):
            # Add only single-request narrow buckets. Multi-request graphs
            # retain the configured grid and pad short logical widths.
            decode_query_lens = {
                **{q: 1 for q in range(2, max(decode_query_lens))},
                **decode_query_lens,
            }
            self.decode_request_sizes = sorted(
                {1, *self.compilation_config.decode_cudagraph_capture_request_sizes}
            )
        # Uniform decode query length -> the most requests a batch of it has.
''',
        ),
    ),
    GPU + "input_batch.py": (
        insert(
            '    num_admitted_draft_tokens: "AdmittedDraftCounts | None" = None\n',
            '''
    # Persistent request-slot logical DFlash2 widths, independent of graph padding.
    fi_adapt_widths: torch.Tensor | None = None
''',
        ),
    ),
    GPU + "spec_decode/rejection_sampler.py": (
        insert(
            "    prefill_len_ptr,\n",
            "    fi_adapt_widths_ptr,\n",
        ),
        insert(
            "    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)\n",
            '''    if fi_adapt_widths_ptr is not None:
        # Input row j contains draft token j-1; row zero is the anchor.
        logical_width = tl.load(fi_adapt_widths_ptr + req_state_idx, mask=mask)
        is_placeholder |= local_pos > logical_width
''',
        ),
        insert(
            "    prefill_len: torch.Tensor,\n",
            "    fi_adapt_widths: torch.Tensor | None = None,\n",
        ),
        insert(
            "        prefill_len,\n",
            "        fi_adapt_widths,\n",
        ),
        insert(
            "            input_batch.expanded_local_pos,\n"
            "            self.sampler.req_states.prefill_len.gpu,\n",
            "            input_batch.fi_adapt_widths,\n",
        ),
    ),
    GPU + "async_utils.py": (
        insert(
            "            self.model_runner_output.num_verified_tokens_per_req = num_verified\n",
            '''            fi_adapt_stats = getattr(self, "fi_adapt_stats", None)
            if fi_adapt_stats is not None:
                policy, mask, physical = fi_adapt_stats
                if mask.any():
                    policy.record_stats(
                        self.num_sampled_tokens_np[mask],
                        self.num_verified_tokens_per_req_np[mask],
                        physical[mask],
                    )
''',
        ),
    ),
}

# Preserve important upstream behavior used by the padded verification path.
CHECKS = {
    GPU + "spec_decode/rejection_sampler_utils.py": (
        "verifying &= is_valid_draft",
        "if is_bonus or not is_valid_rejected_draft:",
        "\n                accepted &= is_valid_draft\n",
    ),
    GPU + "input_batch.py": ("num_rejected = num_logits - num_sampled",),
    GPU + "spec_decode/dflash2/speculator.py": ("            realized_scores_ptr + candidate_base + offsets,",),
    "v1/core/sched/scheduler.py": (
        "num_rejected = len(scheduled_spec_token_ids) - num_accepted",
    ),
}


def require(path, source, anchor):
    count = source.count(anchor)
    if count != 1:
        raise ValueError(f"{path}: anchor mismatch ({count} matches) for {anchor!r}")


def package_edits(package):
    pending = {}
    for name, anchors in CHECKS.items():
        path = package / name
        source = path.read_text()
        for anchor in anchors:
            require(path, source, anchor)
    installed = (package / RUNTIME).exists()
    for name, edits in EDITS.items():
        path = package / name
        source = original = path.read_text()
        for before, after in edits:
            if installed:
                require(path, source, after)
                continue
            if source.count(after) == 1:
                continue
            require(path, source, before)
            source = source.replace(before, after, 1)
        if source != original:
            pending[path] = source
    path = package / RUNTIME
    if not path.exists():
        pending[path] = RUNTIME_SOURCE
    elif path.read_text() != RUNTIME_SOURCE:
        raise ValueError(f"{path}: anchor mismatch in installed runtime")
    for path, source in pending.items():
        compile(source, str(path), "exec")
    return pending


def main():
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found")
    package = Path(next(iter(spec.submodule_search_locations))).resolve()
    pending = package_edits(package)
    staged = {}
    try:
        for path, source in pending.items():
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as temp:
                staged[path] = Path(temp.name)
                os.fchmod(temp.fileno(), path.stat().st_mode & 0o777 if path.exists() else 0o644)
                temp.write(source)
        for path, temp in staged.items():
            temp.replace(path)
            print(f"Patched {path}")
    finally:
        for temp in staged.values():
            temp.unlink(missing_ok=True)
    if not pending:
        print(f"Already patched: {package}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"FI_DFL_ADAPT patch failed: {error}")
