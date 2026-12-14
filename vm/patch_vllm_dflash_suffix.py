#!/usr/bin/env python3
"""Install FI_DFL_SUFFIX for vLLM 32f238dfd with the VM's venv Python.

Uses the sampler's existing output-copy wait before choosing the next draft.
The output consumer skips that wait when it has already been completed.
No new sync object is added, but the wait now happens before the drafter
launch, so the host no longer runs a step ahead of the target while it is
enabled. Env: FI_DFL_SUFFIX=1, FI_DFL_SUFFIX_MIN
(copy length, 3), FI_DFL_SUFFIX_MATCH (matched history, 6), FI_DFL_SUFFIX_MAXK (7).
"""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_DFL_SUFFIX (32f238dfd)"
RUNNER = "v1/worker/gpu/model_runner.py"
ASYNC_OUTPUT = "v1/worker/gpu/async_utils.py"
DFLASH = "v1/worker/gpu/spec_decode/dflash/speculator.py"

# This code is shared verbatim by the installed runner and the CPU tests.
RUNTIME = '''
from collections import deque as _FiSuffixDeque
from os import getenv as _fi_suffix_getenv
from time import perf_counter as _fi_suffix_clock


class _FiSuffixIndex:
    """Two exact n-gram keys, with TensorFold's bounded candidate search."""

    def __init__(self):
        self.tokens: list[int] = []
        self.tables = {3: {}, 8: {}}

    def extend(self, tokens):
        for token in tokens:
            self.tokens.append(token)
            end = len(self.tokens)
            for key_len, table in self.tables.items():
                if end < key_len:
                    continue
                key = tuple(self.tokens[end - key_len:end])
                ends = table.get(key)
                if ends is None:
                    ends = table[key] = _FiSuffixDeque(maxlen=16)
                ends.append(end)

    def propose(self, limit, min_match=3, min_copy=1):
        # fastinfer verify fix: TensorFold requires a 6-token match before a
        # copy may replace DFlash2 (drafts.zig:145-206). A bare trigram hit in
        # fresh text displaces a good neural proposal. Candidates whose
        # continuation is shorter than min_copy (e.g. the overlapping occurrence
        # one token back in a repeated run) are skipped, not chosen and dropped.
        tokens = self.tokens
        end = len(tokens)
        best_length, best_end = 0, 0
        for key_len in (8, 3):
            if end < key_len:
                continue
            key = tuple(tokens[end - key_len:end])
            for previous in reversed(self.tables[key_len].get(key, ())):
                if previous == end or min(end, previous + limit) - previous < min_copy:
                    continue
                length = key_len
                max_match = min(previous, 128)
                while (
                    length < max_match
                    and tokens[previous - length - 1] == tokens[end - length - 1]
                ):
                    length += 1
                if length > best_length:
                    best_length, best_end = length, previous
        if not best_length or best_length < min_match:
            return []
        return tokens[best_end:min(end, best_end + limit)]


class _FiSuffixRequest:
    def __init__(self, prefix, max_seq_len):
        self.index = _FiSuffixIndex()
        self.index.extend(prefix)
        self.max_seq_len = max_seq_len
        self.source = None
        self.copy_width = 0
        self.rounds = {"suffix": 0, "neural": 0}
        self.accepted = {"suffix": 0, "neural": 0}
        self.copied_tokens = 0
        self.wait_s = 0.0

    def choose(self, sampled, widths, budget, min_copy, min_match=3):
        # One target-picked token per nonempty result is the bonus/anchor.
        # The other IDs are the prefix accepted from the preceding proposal.
        if self.source is not None and sampled:
            self.rounds[self.source] += 1
            self.accepted[self.source] += len(sampled) - 1
            self.copied_tokens += self.copy_width

        self.source = None
        self.copy_width = 0
        self.index.extend(sampled)
        if not sampled or not budget:
            return []

        self.source = "neural"
        # Leave space for a target pick after the copied chain.
        room = self.max_seq_len - len(self.index.tokens) - 1
        cap = min(room, budget, widths[-1] if widths else 0)
        if cap < min_copy:
            return []
        copied = self.index.propose(cap, min_match, min_copy)
        # fastinfer verify fix: verify only at a captured FULL target width.
        # The old rule snapped only widths above 7, so e.g. a 4-token copy ran
        # a 5-row target batch even when only the 8-row graph was captured.
        width = max((k for k in widths if k <= len(copied)), default=0)
        if width < min_copy:
            return []
        self.source = "suffix"
        self.copy_width = width
        return copied[:width]


class _FiDFlashSuffix:
    def __init__(self, min_copy, max_copy, min_match=6):
        self.min_copy = min_copy
        self.max_copy = max_copy
        self.min_match = min_match
        self.requests = {}
        self.widths = None

    @classmethod
    def for_runner(cls, runner):
        if _fi_suffix_getenv("FI_DFL_SUFFIX") != "1":
            return None

        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

        parallel = runner.parallel_config
        spec = runner.speculative_config
        if (
            not current_platform.is_cuda()
            or not isinstance(runner.speculator, DFlash2Speculator)
            or runner.max_num_reqs != 1
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or runner.dp_size != 1
            or runner.use_dcp
            or runner.pcp_manager is not None
            or runner.lora_config is not None
            or runner.vllm_config.kv_transfer_config is not None
            or runner.cache_config.enable_prefix_caching
            or runner.adaptive_verification is not None
            or spec.rejection_sample_method != "standard"
            or runner.speculator.context_kv_only
        ):
            raise ValueError(
                "FI_DFL_SUFFIX=1 requires single-GPU DFlash2 with max-num-seqs=1, "
                "standard verification, one bonus token, and no LoRA, context "
                "parallelism, KV transfer, prefix caching or stock adaptive verification"
            )
        min_copy = int(_fi_suffix_getenv("FI_DFL_SUFFIX_MIN", "3"))
        max_copy = int(_fi_suffix_getenv("FI_DFL_SUFFIX_MAXK", "7"))
        min_match = int(_fi_suffix_getenv("FI_DFL_SUFFIX_MATCH", "6"))
        if not 1 <= min_copy <= max_copy <= 15:
            raise ValueError("FI_DFL_SUFFIX requires 1 <= MIN <= MAXK <= 15")
        if not 3 <= min_match <= 128:
            raise ValueError("FI_DFL_SUFFIX_MATCH must be in [3, 128]")
        return cls(min_copy, max_copy, min_match)

    def capture_widths(self, runner):
        # A graph cannot extend the scheduler's reservation or draft buffer.
        cap = min(runner.num_speculative_steps, runner.decode_query_len - 1)
        widths = tuple(sorted({
            desc.num_tokens - 1
            for desc in runner.cudagraph_manager.graphs
            if desc.cg_mode == CUDAGraphMode.FULL
            and desc.num_reqs == desc.num_ubatches == 1
            and desc.num_active_loras == 0
            and desc.uniform_token_count == desc.num_tokens
            and 1 <= desc.num_tokens - 1 <= cap
        }))
        if widths != self.widths:
            logger.info("FI_DFL_SUFFIX captured copy widths=%s min=%d max=%d match=%d",
                        widths, self.min_copy, self.max_copy, self.min_match)
        self.widths = widths

    def add_request(self, new_req, max_model_len):
        params = new_req.sampling_params
        if (
            params is not None
            and params.temperature == 0
            and params.structured_outputs is None
            and new_req.prompt_token_ids is not None
            and new_req.prompt_embeds is None
            and not new_req.mm_features
        ):
            max_seq_len = max_model_len
            if params.max_tokens is not None:
                max_seq_len = min(max_model_len, new_req.prompt_len + params.max_tokens)
            self.requests[new_req.req_id] = _FiSuffixRequest(
                new_req.prefill_token_ids, max_seq_len,
            )

    def forget(self, req_id):
        request = self.requests.pop(req_id, None)
        if request is None:
            return
        suffix_rounds = request.rounds["suffix"]
        logger.info(
            "FI_DFL_SUFFIX request=%r suffix_rounds=%d neural_rounds=%d "
            "suffix_accepted=%d neural_accepted=%d copied_tokens=%d mean_copied_length=%.3f "
            "sampler_wait_ms=%.1f",
            req_id, suffix_rounds, request.rounds["neural"],
            request.accepted["suffix"], request.accepted["neural"],
            request.copied_tokens, request.copied_tokens / max(suffix_rounds, 1),
            request.wait_s * 1000,
        )

    def copy_width(self, req_id):
        request = self.requests.get(req_id)
        return request.copy_width if request is not None else 0

    def execution_view(self, scheduled):
        if len(scheduled.num_scheduled_tokens) != 1 or scheduled.has_structured_output_requests:
            return scheduled
        req_id, rows = next(iter(scheduled.num_scheduled_tokens.items()))
        copied = self.copy_width(req_id)
        drafts = scheduled.scheduled_spec_decode_tokens.get(req_id, ())
        available = len(drafts)
        if not copied or rows != 1 + available:
            return scheduled

        width = min(copied, available)
        # The scheduler can shorten a reservation near context limits. Prefer a
        # captured verify size; with none at or below it, run what was reserved.
        width = max((k for k in self.widths or () if k <= width), default=width)
        # Count what is verified, not what was offered.
        self.requests[req_id].copy_width = width
        if width == available:
            return scheduled
        # As with the neural width patch, only the worker execution view is
        # shortened. The scheduler retires its original reservation.
        return replace(
            scheduled,
            num_scheduled_tokens={req_id: 1 + width},
            total_num_scheduled_tokens=1 + width,
            scheduled_spec_decode_tokens={req_id: drafts[:width]},
        )

    def choose(self, runner, batch, output, budget):
        if batch.num_reqs != 1 or batch.has_structured_output_reqs:
            return budget, []
        request = self.requests.get(batch.req_ids[0])
        if request is None:
            return budget, []
        # fastinfer debug fix: vLLM's
        # warmup_kernels sends a greedy _warmup_0_ request through
        # sample_tokens after initialize_kv_cache built an empty cudagraph
        # manager and before capture_model fills it. Caching that empty set
        # (the old "is None" test) disabled every copy for the server's life
        # (run19: suffix_rounds=0). Re-read until a captured width exists.
        if not self.widths:
            self.capture_widths(runner)
        # Same event/copy the output consumer already waits on, but reached
        # before the drafter launch: the host now waits for the target verify
        # every round instead of running a step ahead (timed for the log). A
        # zero sample count on a partial prefill supplies no new committed IDs.
        start = _fi_suffix_clock()
        output.wait_for_sampled_tokens()
        request.wait_s += _fi_suffix_clock() - start
        n = int(output.num_sampled_tokens_np[0])
        sampled = output.sampled_token_ids[0, :n].tolist()
        copied = request.choose(
            sampled, self.widths, min(budget, self.max_copy), self.min_copy,
            self.min_match,
        )
        return (0, copied) if copied else (budget, [])


'''

EDITS = {
    ASYNC_OUTPUT: (
        (
            "track whether the sampler's output copy has already been consumed",
            "        self.copy_event = torch.Event(blocking=True)\n        self._has_fault:",
            f"        {MARKER}\n"
            "        self.copy_event = torch.Event(blocking=True)\n"
            "        self._sampled_tokens_ready = False\n        self._has_fault:",
        ),
        (
            "share the existing sampler wait with the CPU proposal decision",
            """        self.copy_event.record(self.copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        try:
            self.copy_event.synchronize()
""",
            """        self.copy_event.record(self.copy_stream)
        self._sampled_tokens_ready = False

    def wait_for_sampled_tokens(self) -> None:
        if not self._sampled_tokens_ready:
            self.copy_event.synchronize()
            self._sampled_tokens_ready = True

    def get_output(self) -> ModelRunnerOutput:
        try:
            self.wait_for_sampled_tokens()
""",
        ),
    ),
    RUNNER: (
        (
            "define the CPU index and arbitration policy",
            "logger = init_logger(__name__)\n",
            f"{MARKER}\n{RUNTIME}logger = init_logger(__name__)\n",
        ),
        (
            "initialize before model and cache warmup",
            "        self.draft_tokens_handler = DraftTokensHandler(self.device)\n",
            "        self.draft_tokens_handler = DraftTokensHandler(self.device)\n"
            "        self._fi_dflash_suffix: _FiDFlashSuffix | None = None\n",
        ),
        (
            "enable the policy after target and draft cache initialization",
            "            self.speculator.init_cudagraph_manager(cudagraph_mode)\n",
            """            self.speculator.init_cudagraph_manager(cudagraph_mode)
        self._fi_dflash_suffix = _FiDFlashSuffix.for_runner(self)
""",
        ),
        (
            "log and release request-local state",
            "        self.draft_tokens_handler.discard(req_id)\n",
            """        self.draft_tokens_handler.discard(req_id)
        if self._fi_dflash_suffix is not None:
            self._fi_dflash_suffix.forget(req_id)
""",
        ),
        (
            "seed the index with the prompt and any resumed committed output",
            "            req_index = self.req_states.req_id_to_index[req_id]\n"
            "            if self.adaptive_verification is not None:\n",
            """            req_index = self.req_states.req_id_to_index[req_id]
            if self._fi_dflash_suffix is not None:
                self._fi_dflash_suffix.add_request(new_req_data, self.max_model_len)
            if self.adaptive_verification is not None:
""",
        ),
        (
            "verify just the available copied prefix before applying neural width",
            "                return self._merge_ec_connector_no_forward(\n"
            "                    scheduler_output, empty_output\n                )\n",
            """                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )
            if self._fi_dflash_suffix is not None and not is_profile:
                scheduler_output = self._fi_dflash_suffix.execution_view(scheduler_output)
""",
        ),
        (
            "choose a proposal using the committed sampler output",
            """            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
""",
            """            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            fi_draft_budget = num_spec_tokens
            if self._fi_dflash_suffix is not None:
                fi_draft_budget, fi_copied = self._fi_dflash_suffix.choose(
                    self, input_batch, async_output, num_spec_tokens
                )
""",
        ),
        (
            "invoke DFlash2's existing ingest-only branch on a copy win",
            """                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
""",
            # Keep the proposal tail that the subsequent width patch anchors on.
            """                    num_speculative_tokens=fi_draft_budget,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
""",
        ),
        (
            "publish only the copied prefix, with the standard empty-slot marker",
            "            if num_spec_tokens < self.num_speculative_steps:\n"
            "                draft_tokens[:, num_spec_tokens:] = -1\n",
            """            if fi_copied:
                padded = fi_copied + [-1] * (self.num_speculative_steps - len(fi_copied))
                draft_tokens = async_tensor_h2d(
                    padded, device=self.device, dtype=torch.int64
                ).unsqueeze(0)
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
""",
        ),
        (
            "publish the true proposal width to the draft token handler",
            "                input_batch, draft_tokens[:, :num_spec_tokens]\n",
            "                input_batch, draft_tokens[:, :(len(fi_copied) or num_spec_tokens)]\n",
        ),
        (
            "provide the proposal length on the common handoff including diffusion",
            """        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
""",
            """        fi_copied = []
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
""",
        ),
    ),
}


def require_anchor(path, source, description, anchor):
    matches = source.count(anchor)
    if matches != 1:
        raise ValueError(
            f"{path}: anchor for '{description}' matched {matches} times (expected 1)"
        )


def patched_source(path, source, edits):
    marked = MARKER in source
    if marked:
        require_anchor(path, source, "patch marker", MARKER)
    anchor_source = source
    if marked and "# fastinfer: run31 profile metadata" in source:
        # Run31 can wrap part of a suffix anchor in an NVTX context. Validate
        # the original statements after removing only that profiling wrapper.
        scope = '            with _fi_profile_range(self._fi_profile, "fi_drafter"):\n'
        lines = []
        in_scope = False
        for line in source.splitlines(keepends=True):
            if line == scope:
                in_scope = True
                continue
            if line.strip() and not line.startswith(" " * 16):
                in_scope = False
            lines.append(line[4:] if in_scope and line.strip() else line)
        anchor_source = "".join(lines)
    for description, before, after in edits:
        require_anchor(path, anchor_source, description, after if marked else before)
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
    require_anchor(
        DFLASH, (package / DFLASH).read_text(encoding="utf-8"), "ingest-only path",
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
    for path, _, _ in pending:
        print(f"Patched {path}: {MARKER}")
    if not pending:
        print(f"Already patched: {package}. No files changed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"FI_DFL_SUFFIX patch failed: {error}")
