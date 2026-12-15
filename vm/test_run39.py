#!/usr/bin/env python3
"""CPU-only tests for run39's launcher, replay, HC math, and Marlin parsing."""
import argparse
import ast
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main

import numpy as np

from run39_hc_quant import dequantize, quantize
from run39_marlin import configs, parse_config
from run39_replay import pmf, replay, sampled_path, tree, validated_rounds
from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets
from test_run36_patches_cpu import archive, run_patch


def target(token, p, second):
    return {"top": [[token, float(np.log(p))], [second, float(np.log(1 - p))], [99, None]]}


def trace():
    return dict(request="conv_0", pos=3, anchor=1, proposed=[10, 20], chain=[10, 20],
                accepted=0, bonus=11, ids=[[10, 11], [20, 21]],
                probs=[[0.6, 0.4], [[0.9, 0.1], [0.2, 0.8]]],
                target=[target(10, 0.2, 11), target(20, 0.9, 21), target(30, 0.8, 31)],
                ratio_q="one_hot")


class Run39Tests(TestCase):
    def test_replay_cli_and_conditional_probabilities(self):
        row = trace()
        requests = [dict(request="conv_0", prompt=[4, 5, 6], output=[1, 11], max_tokens=40,
                         finish="length", stop_ids=[99])]
        rows = list(validated_rounds([row], requests))
        children = tree(rows[0], 4, retain_chain=False)
        self.assertEqual(children[(11,)], {21: (11, 21)})
        self.assertEqual(sampled_path(rows[0], children), (1, (11,)))
        # The realized trace rejected its first draft and emitted residual token 11.
        # The tree can prove a second draw, and the model adds p(21 | 11).
        alt = dict(request="conv_0", pos=3, path=[11], target=target(21, 0.25, 31))
        result = replay(rows, [alt])["conv"]
        score = result["trees"]["best_first_4"]
        self.assertEqual(result["chain"], 1)
        self.assertEqual(score["lower_bound"], 2)
        self.assertEqual(score["covered_rejection_siblings"], 1)
        self.assertAlmostEqual(score["model_estimate"], 2.8)
        self.assertAlmostEqual(score["model_with_eager_probes"], 2.25)
        with TemporaryDirectory() as directory:
            paths = [Path(directory, name) for name in ("rounds", "requests", "alt")]
            for path, data in zip(paths, (row, requests[0], alt)):
                path.write_text(json.dumps(data) + "\n")
            output = subprocess.check_output([sys.executable, str(VM / "run39_replay.py"),
                                              *map(str, paths[:2]), "--alternatives", str(paths[2])])
        self.assertEqual(json.loads(output)["conv"], dict(result, post_finish_rounds_skipped=0))

    def test_replay_no_false_sample_match_or_terminal_gain(self):
        row = trace()
        row.update(accepted=1, bonus=21, remaining=10, committed=2, terminal=False, stop_ids=[])
        # A tree with only the residual sibling cannot reuse a ratio-accepted
        # chain continuation and must emit the actual accepted draw as its bonus.
        children = tree(row, 1, retain_chain=False)
        children[()] = {11: (11,)}
        self.assertEqual(sampled_path(row, children), (1, None))
        row.update(accepted=0, bonus=11, terminal=True, stop_ids=[11], committed=1)
        self.assertEqual(replay([row])["conv"]["trees"]["best_first_16"]["lower_bound"], 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pmf({"top": [[1, -4.0]]})

    def test_round_history_validation(self):
        row = trace()
        request = dict(request="conv_0", prompt=[4, 5, 6], output=[1], max_tokens=40,
                       finish="stop", stop_ids=[11])
        end, = validated_rounds([row], [request])
        self.assertTrue(end["terminal"])
        self.assertEqual(end["committed"], 1)
        with self.assertRaisesRegex(ValueError, "history gap"):
            list(validated_rounds([dict(row, pos=4)], [request]))
        # Async scheduling runs one more verify step after the EOS. It is skipped and
        # counted, and a real gap before the end still fails.
        late = dict(row, pos=4, anchor=11, chain=[7], proposed=[7], accepted=1, bonus=8)
        skipped = {}
        end, = validated_rounds([row, late], [request], skipped)
        self.assertEqual((end["committed"], skipped), (1, {"conv": 1}))
        # Returned EOS: the post-finish step anchors on the EOS itself and is skipped.
        returned = dict(request, output=[1, 11])
        skipped = {}
        end, = validated_rounds([row, dict(late, pos=4)], [returned], skipped)
        self.assertEqual((end["committed"], skipped), (1, {"conv": 1}))
        longer = dict(request, output=[1, 11, 12], finish="length")
        with self.assertRaisesRegex(ValueError, "history gap"):
            list(validated_rounds([dict(row, accepted=0, bonus=11), dict(late, pos=5)], [longer]))
        with self.assertRaisesRegex(ValueError, "missing speculative rounds"):
            list(validated_rounds([dict(row, accepted=0, bonus=11)], [longer]))

    def test_hc_round_trip(self):
        weight = np.zeros((2, 128), dtype=np.float32)
        weight[0, :64] = np.linspace(-1, 1, 64)
        weight[0, 64:] = weight[0, :64] * 64
        weight[1, 0] = 448
        weight[1, 1:6] = [2**-9, 1.0625, 1.1875, -1.1875, 432]
        for mode in ("int8", "e4m3"):
            codes, scale = quantize(weight, mode)
            got = dequantize(codes, scale)
            self.assertEqual(codes.nbytes, weight.size)
            self.assertEqual(scale.shape, (2, 2, 1))
            self.assertEqual(scale[0, 1, 0], 64 * scale[0, 0, 0])
            np.testing.assert_array_equal(got[1, 64:], 0)
            np.testing.assert_array_equal(got[[0, 0, 1], [0, 127, 0]], [-1, 64, 448])
            np.testing.assert_array_equal(got[0, 64:], 64 * got[0, :64])
        # E4M3 midpoint ties round toward the even mantissa.
        np.testing.assert_array_equal(got[1, 1:6], [2**-9, 1, 1.25, -1.25, 448])
        codes, scale = quantize(weight[:1], "int8")
        self.assertLessEqual(float(np.max(np.abs(dequantize(codes, scale)[:, :64] - weight[:1, :64]))),
                             float(scale[0, 0, 0] / 2))
        with self.assertRaises(ValueError):
            quantize(weight[:, :-1], "int8")
        from patch_vllm_hc_quant import MODULE_SOURCE

        old = {"__name__": "reference_hc"}
        exec(MODULE_SOURCE, old)
        rng = np.random.default_rng(39)
        data = rng.uniform(-448, 448, (10, 64)).astype(np.float32)
        data[0, :20] *= 0.0001
        data[:, -1] = 448
        actual, _ = quantize(data, "e4m3")
        expected = old["float32_to_e4m3fn_bytes"](data)
        np.testing.assert_array_equal(actual.reshape(data.shape), expected)

    def test_marlin_config_parse(self):
        self.assertEqual(parse_config("default"), (8, -1, -1, -1))
        self.assertEqual(parse_config("48:64:256:2"), (48, 64, 256, 2))
        labels = list(configs())
        self.assertEqual(len(labels), 65)
        self.assertEqual(len(labels), len(set(map(parse_config, labels))))
        for malformed in ("", "8:128:128", "0:128:128:1", "8:64:256:1", "32:128:128:1",
                          "8:-1:128:1", "8:128:128:5"):
            with self.subTest(malformed=malformed), self.assertRaises(argparse.ArgumentTypeError):
                parse_config(malformed)

    def test_launcher_deadline_and_assets(self):
        launcher = historical_launcher("run39").read_text()
        runner = (VM / "smoke_vllm.py").read_text()
        self.assertTrue(launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run39')\n"
                                            "os.environ.setdefault('FI_DEADLINE_MIN', '90')\n"))
        self.assertTrue(launcher.endswith(runner))
        self.assertFalse((VM / "READY_g4v39").exists())
        body = ast.parse(runner).body
        assignments = [node for node in body if isinstance(node, ast.Assign)]
        start = next(node for node in assignments if isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "T_START")
        stop = next(node for node in assignments if isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "FI")
        ns = dict(time=SimpleNamespace(time=lambda: 0),
                  os=SimpleNamespace(environ={"FI_PLAN": "run39", "FI_DEADLINE_MIN": "118"}))
        exec(compile(ast.Module(body=body[body.index(start):body.index(stop)], type_ignores=[]),
                     "<deadline>", "exec"), ns)
        self.assertEqual(ns["DEADLINE_S"], 5400)
        assets = launcher_assets("run39")
        self.assertEqual(gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertEqual(assets["fixtures/basalt_bench.json"],
                         (ROOT / "bench/fixtures/basalt_bench.json").read_bytes())
        for name in ("capture", "replay", "requests", "hc_quant", "hc_gate", "marlin"):
            filename = f"run39_{name}.py"
            self.assertEqual(assets[filename], (VM / filename).read_bytes())

    def test_marlin_skips_when_less_than_sixteen_minutes_remain(self):
        runner = ast.parse((VM / "smoke_vllm.py").read_text())
        function = next(node for node in runner.body if isinstance(node, ast.FunctionDef)
                        and node.name == "run39_c")
        calls = []
        ns = {"left": lambda: 16 * 60 - 1, "run39_report": lambda *args, **kwargs: calls.append(args)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<run39 test>", "exec"), ns)
        ns["run39_c"](None)
        self.assertEqual(calls, [("C", "SKIP")])

    def test_pinned_patch_stack_twice(self):
        assets = launcher_assets("run39")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive(root)
            scripts = root / "overlays"
            scripts.mkdir()
            for name, data in assets.items():
                if name.startswith(("patch_vllm_", "run39_", "fi_")):
                    (scripts / name).write_bytes(data)
            stack = sorted(scripts.glob("patch_vllm_*.py"))
            for _ in range(2):
                for overlay in stack:
                    run_patch(overlay, root)


if __name__ == "__main__":
    main()
