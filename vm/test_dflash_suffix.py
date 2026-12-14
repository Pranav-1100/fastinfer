#!/usr/bin/env python3
"""CPU-only tests of the exact runtime inserted by patch_vllm_dflash_suffix."""

from dataclasses import dataclass, replace
import os
import random
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from patch_vllm_dflash_suffix import ASYNC_OUTPUT, EDITS, RUNTIME, patched_source


logger = Mock()
CUDAGraphMode = SimpleNamespace(FULL="full")
exec(RUNTIME)


@dataclass
class Schedule:
    num_scheduled_tokens: dict
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict
    has_structured_output_requests: bool = False


def graph(width, mode="full", requests=1):
    return SimpleNamespace(
        num_tokens=width + 1, cg_mode=mode, num_reqs=requests,
        num_ubatches=1, num_active_loras=0, uniform_token_count=width + 1,
    )


def runner(width, graphs):
    return SimpleNamespace(
        num_speculative_steps=width, decode_query_len=width + 1,
        cudagraph_manager=SimpleNamespace(graphs=graphs),
    )


def batch(req_id="a", count=1, structured=False):
    return SimpleNamespace(
        num_reqs=count, req_ids=[req_id], has_structured_output_reqs=structured,
    )


def output(sampled):
    return SimpleNamespace(
        wait_for_sampled_tokens=Mock(),
        num_sampled_tokens_np=[len(sampled)],
        sampled_token_ids=MagicMock(
            **{"__getitem__.return_value.tolist.return_value": sampled}
        ),
    )


def new_request(req_id="a", prefix=(1, 2, 3, 4, 5, 6, 7, 8, 1, 2), **params):
    sampling = dict(temperature=0, structured_outputs=None, max_tokens=128)
    sampling.update(params)
    return SimpleNamespace(
        req_id=req_id, prompt_len=len(prefix), prefill_token_ids=prefix,
        prompt_token_ids=prefix, prompt_embeds=None, mm_features=[],
        sampling_params=SimpleNamespace(**sampling),
    )


class SuffixIndexTests(unittest.TestCase):
    def test_match_and_self_exclusion(self):
        index = _FiSuffixIndex()
        index.extend([1, 2, 3, 4, 5, 6])
        self.assertEqual(index.propose(7), [])
        index.extend([1, 2, 3])
        self.assertEqual(index.propose(3), [4, 5, 6])
        self.assertEqual(index.propose(2), [4, 5])

    def test_longest_match_beats_most_recent_trigram(self):
        index = _FiSuffixIndex()
        tail = list(range(1, 10))
        index.extend(tail + [91, 92, 93, 94, 7, 8, 9, 81, 82, 83] + tail)
        self.assertEqual(index.propose(3), [91, 92, 93])

    def test_incremental_update_across_prompt_and_output(self):
        index = _FiSuffixIndex()
        index.extend([20, 21, 22, 23, 24, 25, 20])
        self.assertEqual(index.propose(3), [])
        index.extend([21, 22])
        self.assertEqual(index.propose(3), [23, 24, 25])
        index.extend([23])
        self.assertEqual(index.propose(3), [24, 25, 20])

    def test_no_cross_request_leakage(self):
        first, second = _FiSuffixIndex(), _FiSuffixIndex()
        first.extend([1, 2, 3, 4, 5, 6, 1, 2, 3])
        second.extend([1, 2, 3])
        self.assertEqual(first.propose(3), [4, 5, 6])
        self.assertEqual(second.propose(3), [])


class ArbitrationTests(unittest.TestCase):
    def setUp(self):
        logger.reset_mock()
        # The width patch captures every 1..8-row target graph.
        self.runner = runner(7, [graph(k) for k in range(1, 8)])
        self.policy = _FiDFlashSuffix(3, 7, min_match=3)
        self.policy.add_request(new_request(), max_model_len=128)

    def choose(self, sampled, budget=7, input_batch=None):
        result = output(sampled)
        decision = self.policy.choose(self.runner, input_batch or batch(), result, budget)
        result.wait_for_sampled_tokens.assert_called_once_with()
        result.sampled_token_ids.__getitem__.assert_called_once_with((0, slice(None, len(sampled))))
        return decision

    def test_copy_runs_ingest_only_then_resumes_neural(self):
        drafter = Mock()
        for sampled in ([3], [4, 5, 99], [100, 101]):
            draft_budget, copied = self.choose(sampled)
            drafter(num_speculative_tokens=draft_budget, copied=copied)
        self.assertEqual(
            [call.kwargs for call in drafter.call_args_list],
            [
                {"num_speculative_tokens": 0, "copied": [4, 5, 6, 7, 8, 1, 2]},
                {"num_speculative_tokens": 7, "copied": []},
                {"num_speculative_tokens": 7, "copied": []},
            ],
        )
        self.policy.forget("a")
        self.assertEqual(logger.info.call_args.args[1:8], ("a", 1, 1, 2, 1, 7, 7.0))
        self.assertFalse(self.policy.requests)

    def test_short_copy_and_execution_view_preserve_reservation(self):
        self.assertEqual(self.choose([3], budget=4), (0, [4, 5, 6, 7]))
        original = Schedule({"a": 8}, 8, {"a": [-1] * 7})
        executed = self.policy.execution_view(original)
        self.assertEqual(executed, Schedule({"a": 5}, 5, {"a": [-1] * 4}))
        self.assertEqual(original.num_scheduled_tokens, {"a": 8})
        self.assertEqual(original.scheduled_spec_decode_tokens, {"a": [-1] * 7})

    def test_below_threshold_and_budget_limits_use_neural(self):
        self.assertEqual(self.choose([3], budget=2), (2, []))
        self.policy.forget("a")
        self.policy.add_request(new_request(max_tokens=4), max_model_len=128)
        self.assertEqual(self.choose([3]), (7, []))

    def test_ineligible_batches_never_wait(self):
        self.policy.add_request(new_request("sampled", temperature=0.1), 128)
        self.policy.add_request(new_request("structured", structured_outputs=object()), 128)
        result = output([3])
        for input_batch in (batch("sampled"), batch("structured"), batch(count=2), batch(structured=True)):
            self.assertEqual(self.policy.choose(self.runner, input_batch, result, 7), (7, []))
        result.wait_for_sampled_tokens.assert_not_called()

    def test_partial_prefill_and_zero_budget(self):
        self.assertEqual(self.choose([]), (7, []))
        self.assertEqual(self.choose([3], budget=0), (0, []))
        request = self.policy.requests["a"]
        self.assertIsNone(request.source)
        self.assertEqual(request.index.tokens[-3:], [1, 2, 3])

    def test_reused_request_id_only_sees_new_prefix(self):
        self.assertEqual(self.choose([3])[0], 0)
        self.policy.forget("a")
        self.policy.add_request(new_request(prefix=(1, 2)), 128)
        self.assertEqual(self.choose([3]), (7, []))

    def test_wide_copies_require_a_captured_graph_and_scheduler_room(self):
        prefix = [1, 2, 3] + list(range(10, 35)) + [1, 2]
        for shapes, configured_width, expected in (
            ([graph(7), graph(15, "piecewise"), graph(15, requests=2)], 15, 7),
            ([graph(7), graph(11), graph(15)], 15, 15),
            ([graph(7), graph(15)], 7, 7),
        ):
            with self.subTest(configured_width=configured_width, expected=expected):
                self.policy = _FiDFlashSuffix(3, 15, min_match=3)
                self.runner = runner(configured_width, shapes)
                self.policy.add_request(new_request(prefix=prefix), 128)
                self.assertEqual(self.choose([3], budget=configured_width), (0, list(range(10, 10 + expected))))
                if expected == 15:
                    limited = Schedule({"a": 14}, 14, {"a": [-1] * 13})
                    self.assertEqual(self.policy.execution_view(limited).total_num_scheduled_tokens, 12)


class VerifyMutationTests(unittest.TestCase):
    """Regression tests; each fails on the pre-fix code."""

    def setUp(self):
        logger.reset_mock()
        self.runner = runner(7, [graph(k) for k in range(1, 8)])

    def decide(self, policy, sampled, budget=7):
        return policy.choose(self.runner, batch(), output(sampled), budget)

    def test_default_needs_six_matching_tokens(self):
        # A bare trigram repeat must not displace the DFlash2 proposal.
        policy = _FiDFlashSuffix(3, 7)
        policy.add_request(new_request(prefix=(1, 2, 3, 4, 5, 6, 7, 8, 1, 2)), 128)
        self.assertEqual(self.decide(policy, [3]), (7, []))
        policy.forget("a")
        prefix = (1, 2, 3, 4, 5, 6, 40, 41, 42, 43, 44, 45, 46, 9, 1, 2, 3, 4, 5)
        policy.add_request(new_request(prefix=prefix), 128)
        self.assertEqual(self.decide(policy, [6]), (0, [40, 41, 42, 43, 44, 45, 46]))

    def test_unusable_overlapping_candidate_is_skipped(self):
        # In a long run the newest occurrence (one token back) is the longest
        # match but offers one token; the old code chose it and then dropped it.
        index = _FiSuffixIndex()
        index.extend([9] * 6 + [50, 51, 52] + [9] * 20)
        self.assertEqual(index.propose(7, min_match=3, min_copy=3), [9, 9, 9])
        self.assertEqual(index.propose(7, min_match=3), [9])

    def test_copy_width_snaps_to_captured_target_graphs(self):
        prefix = (1, 2, 3, 4, 5, 6, 40, 41, 42, 43, 44, 9, 1, 2, 3, 4, 5)
        # A five-token budget yields a five-token copy; 6-row target graph absent.
        for shapes, expected in (([graph(7)], (5, [])), ([graph(4), graph(7)], (0, [40, 41, 42, 43]))):
            with self.subTest(shapes=[g.num_tokens for g in shapes]):
                self.runner = runner(7, shapes)
                policy = _FiDFlashSuffix(3, 7, min_match=3)
                policy.add_request(new_request(prefix=prefix), 128)
                self.assertEqual(self.decide(policy, [6], budget=5), expected)

    def test_verified_width_is_what_gets_counted(self):
        policy = _FiDFlashSuffix(3, 7, min_match=3)
        policy.add_request(new_request(), 128)
        self.assertEqual(self.decide(policy, [3]), (0, [4, 5, 6, 7, 8, 1, 2]))
        limited = Schedule({"a": 6}, 6, {"a": [-1] * 5})
        self.assertEqual(policy.execution_view(limited).total_num_scheduled_tokens, 6)
        self.decide(policy, [4, 5, 6, 7, 8, 99])
        self.assertEqual(policy.requests["a"].copied_tokens, 5)
        self.assertEqual(policy.requests["a"].accepted["suffix"], 5)

    def test_disabled_unless_exactly_one(self):
        for value in (None, "0", "", "true"):
            env = {} if value is None else {"FI_DFL_SUFFIX": value}
            with self.subTest(value=value), patch.dict(os.environ, env, clear=True):
                self.assertIsNone(_FiDFlashSuffix.for_runner(object()))

    def test_greedy_output_and_copy_acceptance_match_plain_decode(self):
        # Target: greedy continuation that recites the prompt (period 40).
        rng = random.Random(0)
        prompt = [rng.randrange(1000, 2000) for _ in range(40)]

        def target(ctx):
            return ctx[len(ctx) - 40]

        plain = list(prompt)
        for _ in range(150):
            plain.append(target(plain))

        for neural_ok in (True, False):
            with self.subTest(neural_ok=neural_ok):
                policy = _FiDFlashSuffix(3, 7)
                policy.add_request(new_request(prefix=tuple(prompt), max_tokens=150), 4096)
                ctx = list(prompt)
                sampled = [target(ctx)]
                ctx += sampled
                drafter_ctx = list(prompt)  # tokens whose target taps the drafter ingested
                suffix_rounds = []
                while len(ctx) - len(prompt) < 150:
                    budget, copied = self.decide(policy, sampled)
                    if copied:
                        drafts = copied
                    elif neural_ok:
                        drafts = []
                        for _ in range(budget):
                            drafts.append(target(ctx + drafts))
                    else:
                        drafts = [0] * budget
                    accepted = []
                    for d in drafts:
                        if d != target(ctx + accepted):
                            break
                        accepted.append(d)
                    if copied:
                        suffix_rounds.append((len(copied), len(accepted)))
                    bonus = target(ctx + accepted)
                    drafter_ctx += [ctx[-1]] + accepted  # anchor row plus accepted rows
                    sampled = accepted + [bonus]
                    ctx += sampled
                n = len(plain)
                self.assertEqual(ctx[:n], plain)
                self.assertEqual(drafter_ctx, ctx[:-1])
                self.assertTrue(suffix_rounds)
                # Copies start right after the bonus token, so a recital lands in full.
                self.assertTrue(all(width == landed for width, landed in suffix_rounds[:-1]))


class StartupOrderTests(unittest.TestCase):
    """Regression test (run19 logged suffix_rounds=0)."""

    def test_kernel_warmup_before_graph_capture_does_not_disable_copies(self):
        # gpu_worker.compile_or_warm_up_model: initialize_kv_cache creates the
        # policy and an empty cudagraph manager, warmup_kernels(greedy=True)
        # runs _warmup_0_ (prompt range(9)) through sample_tokens, and only
        # then does capture_model fill the graphs.
        logger.reset_mock()
        graphs = []
        live = runner(7, graphs)
        policy = _FiDFlashSuffix(3, 7)
        policy.add_request(new_request("_warmup_0_", prefix=tuple(range(9)), max_tokens=1), 8192)
        for sampled in ([0], [0] * 8, [0]):
            policy.choose(live, batch("_warmup_0_"), output(sampled), 7)
        policy.forget("_warmup_0_")
        self.assertEqual(policy.widths, ())
        graphs.extend(graph(k) for k in range(0, 8))  # 1..8-row FULL graphs
        span = list(range(1000, 1030))
        policy.add_request(new_request("r", prefix=tuple(range(500, 520)) + tuple(span)), 8192)
        # The reply recites the span; after six matched tokens the copy fires.
        self.assertEqual(policy.choose(live, batch("r"), output(span[:6]), 7), (0, span[6:13]))
        self.assertEqual(policy.widths, tuple(range(1, 8)))
        widths_logs = [c for c in logger.info.call_args_list if "captured copy widths" in c.args[0]]
        self.assertEqual([c.args[1] for c in widths_logs], [(), tuple(range(1, 8))])


class AsyncOutputEditTests(unittest.TestCase):
    SOURCE = """class AsyncOutput:
    def __init__(self, copy_stream):
        self.copy_stream = copy_stream
        self.copy_event = torch.Event(blocking=True)
        self._has_fault: object = None
        self.copy_event.record(copy_stream)

    def wait_for_stream(self, main_stream) -> None:
        self.copy_stream.wait_stream(main_stream)
        self.copy_event.record(self.copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        try:
            self.copy_event.synchronize()
        finally:
            pass
        return "out"
"""

    def test_one_wait_shared_and_rearmed_by_wait_for_stream(self):
        source = patched_source("async_utils.py", self.SOURCE, EDITS[ASYNC_OUTPUT])
        self.assertEqual(patched_source("async_utils.py", source, EDITS[ASYNC_OUTPUT]), source)
        event = Mock()
        namespace = {"torch": SimpleNamespace(Event=Mock(return_value=event)), "ModelRunnerOutput": str}
        exec(source, namespace)
        out = namespace["AsyncOutput"](Mock())
        out.wait_for_sampled_tokens()
        out.wait_for_sampled_tokens()
        self.assertEqual(out.get_output(), "out")
        self.assertEqual(event.synchronize.call_count, 1)
        out.wait_for_stream(Mock())
        out.get_output()
        self.assertEqual(event.synchronize.call_count, 2)
        # Unpatched consumers (FI_DFL_SUFFIX unset) still wait exactly once.
        fresh = namespace["AsyncOutput"](Mock())
        fresh.get_output()
        self.assertEqual(event.synchronize.call_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
