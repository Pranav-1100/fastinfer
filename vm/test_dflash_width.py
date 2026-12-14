#!/usr/bin/env python3
"""CPU tests for the auto policy injected by the DFlash2 width patch."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
import os
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from patch_vllm_dflash_width import POLICY


logger = Mock()
runtime = dict(
    __name__=__name__, dataclass=dataclass, field=field, deque=deque,
    math=math, os=os, logger=logger,
)
exec(POLICY, runtime)
WidthPolicy = runtime["_FiDFlashWidth"]
WidthHistory = runtime["_FiDFlashWidthHistory"]
WidthStep = runtime["_FiDFlashWidthStep"]
READY = SimpleNamespace(query=lambda: True)


def auto_policy(round_ms=None, floor=None):
    with patch.dict(os.environ):
        if floor is None:
            os.environ.pop("FI_DFL_WIDTH_FLOOR", None)
        else:
            os.environ["FI_DFL_WIDTH_FLOOR"] = floor
        if round_ms is None:
            os.environ.pop("FI_DFL_WIDTH_MS", None)
        else:
            os.environ["FI_DFL_WIDTH_MS"] = ",".join(map(str, round_ms))
        return WidthPolicy("auto", None)


def timing_samples(policy, k, ms, count=1):
    start = SimpleNamespace(elapsed_time=lambda end: ms)
    policy.timings.extend((k, start, READY) for _ in range(count))


def remember_round(policy, step, accepted, ready=READY):
    output = SimpleNamespace(
        num_drafted_tokens_per_req_np=[step.reserved_drafts],
        num_verified_tokens_per_req_np=[step.k_eff],
        num_sampled_tokens_np=[1 + accepted],
        copy_event=ready,
    )
    policy.remember(step, output, stream=None)


class AutoWidthTests(unittest.TestCase):
    def test_recovers_from_two_rows_on_prose(self):
        policy = auto_policy()
        table = tuple(policy.round_ms)
        probabilities = (0.46, 0.45, 0.48, 0.50, 0.55, 0.55, 0.60)
        expected_tokens = [1.0]
        survival = 1.0
        for probability in probabilities:
            survival *= probability
            expected_tokens.append(expected_tokens[-1] + survival)
        optimal_k = max(range(len(table)), key=lambda k: expected_tokens[k] / table[k])
        self.assertEqual(optimal_k + 1, 4)

        # Model the fast two-row timings inherited from earlier requests in run 20.
        timing_samples(policy, k=1, ms=7.67, count=50)
        policy.consume_ready()
        history = policy.histories["prose"] = WidthHistory(list(runtime["_FI_DFLASH_PRIOR"]))
        rng = Random(0)
        widths = []
        for _ in range(160):
            k = policy._choose(history, available=7)
            widths.append(k + 1)
            # Draw a full potential prefix each round, then censor at the chosen width.
            hits = [rng.random() < probability for probability in probabilities]
            accepted = next((i for i in range(k) if not hits[i]), k)
            remember_round(policy, WidthStep("prose", 7, k, history), accepted)
            timing_samples(policy, k, 7.67 if k == 1 else table[k])
            policy.consume_ready()

        self.assertIn(2, widths[:48])
        tail = Counter(widths[-64:])
        self.assertGreaterEqual(tail[optimal_k + 1], 58, f"final 64 widths = {dict(tail)}")

    def test_narrow_choices_keep_probes_close_and_within_available_width(self):
        policy = auto_policy()
        history = WidthHistory([0.0] * 7, observations=100)
        history.accepted[0] = 50
        history.trials[:3] = [100, 50, 0]
        choices = [policy._choose(history, available=5) for _ in range(80)]
        self.assertEqual(set(choices), {1, 5})
        probes = [i for i, k in enumerate(choices, 1) if k == 5]
        self.assertEqual(probes[0], 4)
        self.assertLessEqual(max(b - a for a, b in zip(probes, probes[1:])), 9)
        self.assertLessEqual(len(choices) - probes[-1], 8)

    def test_timing_floor_uses_configured_table(self):
        table = (7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0)
        policy = auto_policy(table)
        timing_samples(policy, k=1, ms=7.0, count=50)
        policy.consume_ready()
        self.assertEqual(policy.round_ms[1], table[1])

        timing_samples(policy, k=1, ms=10.0)
        policy.consume_ready()
        self.assertAlmostEqual(policy.round_ms[1], 8.2)

    def test_calibration_counts_valid_timings_per_width(self):
        policy = auto_policy(floor="calib")
        timing_samples(policy, k=3, ms=6.2, count=63)
        timing_samples(policy, k=7, ms=7.4, count=3)
        timing_samples(policy, k=3, ms=float("nan"))
        policy.consume_ready()
        self.assertEqual(policy.timed_rounds[3], 63)
        self.assertEqual(policy.round_ms_floor[3], 0)
        self.assertLess(policy.round_ms[3], 6.21)

        timing_samples(policy, k=3, ms=6.2)
        policy.consume_ready()
        calibrated = 0.9 * policy.round_ms[3]
        self.assertEqual(policy.round_ms_floor[3], calibrated)
        self.assertEqual(policy.round_ms_floor[7], 0)
        self.assertEqual(policy.timed_rounds[7], 3)

        timing_samples(policy, k=3, ms=2.0, count=100)
        policy.consume_ready()
        self.assertEqual(policy.round_ms[3], calibrated)
        self.assertEqual(policy.round_ms_floor[3], calibrated)

    def test_off_never_clamps_and_bad_mode_is_rejected(self):
        policy = auto_policy(floor="off")
        timing_samples(policy, k=7, ms=6.2, count=100)
        policy.consume_ready()
        self.assertAlmostEqual(policy.round_ms[7], 6.2, places=3)
        self.assertEqual(policy.round_ms_floor[7], 0)
        with self.assertRaisesRegex(ValueError, "FI_DFL_WIDTH_FLOOR"):
            auto_policy(floor="invalid")

    def test_request_histogram_includes_pending_rounds(self):
        policy = auto_policy()
        pending = SimpleNamespace(query=lambda: False)
        remember_round(policy, WidthStep("prose", 7, 3, None), 0, pending)
        remember_round(policy, WidthStep("prose", 0, 0, None), 0, pending)
        remember_round(policy, WidthStep("chat", 7, 7, None), 0, pending)
        with patch.object(logger, "info") as log:
            policy.forget("prose")
            policy.forget("prose")
            self.assertEqual(log.call_count, 2)
            self.assertEqual(log.call_args_list[0].args, (
                "FI_DFL_WIDTH request=%s k_eff=%s", "prose", [1, 0, 0, 1, 0, 0, 0, 0],
            ))
            self.assertEqual(log.call_args.args, (
                "FI_DFL_WIDTH final request=%s floor=%s timed_rounds=%s round_ms=%s",
                "prose", "bf16", [0] * 8, policy.round_ms,
            ))


if __name__ == "__main__":
    unittest.main()
