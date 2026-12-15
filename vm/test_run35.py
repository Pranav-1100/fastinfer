#!/usr/bin/env python3
"""CPU-only checks for the run35 launcher, benchmark, and arm selection."""
import ast
import gzip
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets

sys.path.insert(0, str(ROOT / "bench"))
import basaltbench  # noqa: E402


FIXTURE = ROOT / "bench/fixtures/basalt_bench.json"


def runner_namespace():
    source = ast.parse((VM / "smoke_vllm.py").read_text())
    constants = {"FP8_TARGETS", "K30", "GDN_FUSED", "RUN31_K30_CLASSES"}
    helpers = {"run31_configs", "run32_configs", "run34_configs", "run29b_fused_config",
               "run29_fp8_targets", "run29_moe_backend", "run29b_wave_parity"}
    body = [node for node in source.body
            if (isinstance(node, ast.FunctionDef) and (node.name.startswith("run35_") or node.name in helpers))
            or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants
                                                    for t in node.targets))]
    namespace = dict(FI="/content/fi", RUN="/content/fi/runs", MODEL="/content/models/Qwen4-35B-A3B",
                     MODEL_REV="pin", RUN25_CLEANUP_MIN=3, DEADLINE_S=6000, Path=Path, json=json, os=os,
                     left=Mock(return_value=6000), log=Mock())
    exec(compile(ast.Module(body=body, type_ignores=[]), "<run35 CPU mock>", "exec"), namespace)
    return namespace


class Run35Tests(unittest.TestCase):
    def test_fixtures_and_launcher(self):
        fixtures = json.loads(FIXTURE.read_text())
        self.assertEqual([(row["id"], row["max_tokens"], row["temperature"], row["top_p"], row["top_k"])
                          for row in fixtures], [("conv", 1200, 0.6, 0.95, 20), ("struct", 8192, 0, 0.95, 20),
                                                 ("prose", 1200, 0.6, 0.95, 20)])
        launcher = historical_launcher("run35").read_text()
        if not (ROOT / "ref_repos/basalt/data/bench").is_dir():
            self.skipTest("requires the Basalt source checkout")
        for row in fixtures:
            source = ROOT / "ref_repos/basalt/data/bench" / f"{row['id']}.ids"
            self.assertEqual(row["prompt_token_ids"], list(map(int, source.read_text().split(","))))
        self.assertTrue(launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run35')\n"
                                            "os.environ.setdefault('FI_DEADLINE_MIN', '100')\n"))
        self.assertTrue(launcher.endswith((VM / "smoke_vllm.py").read_text()))
        assets = launcher_assets("run35")
        self.assertEqual(assets["fixtures/basalt_bench.json"], FIXTURE.read_bytes())
        self.assertEqual(assets["basaltbench.py"], (ROOT / "bench/basaltbench.py").read_bytes())
        self.assertEqual(gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertEqual(len([name for name in assets if name.startswith("patch_vllm_")]), 8)
        for name, data in assets.items():
            if name.endswith(".py"):
                ast.parse(data, name)
        self.assertFalse((VM / "READY_g4v35").exists())

    def test_mocked_completion_benchmark(self):
        fixtures = {tuple(row["prompt_token_ids"]): row for row in json.loads(FIXTURE.read_text())}
        calls = []

        def stream(request, **_kwargs):
            self.assertTrue(request.full_url.endswith("/v1/completions"))
            payload = json.loads(request.data)
            prompt = payload["prompt"]
            fixture = fixtures[tuple(prompt)]
            calls.append((fixture["id"], payload["seed"]))
            for key in ("max_tokens", "temperature", "top_p", "top_k"):
                self.assertEqual(payload[key], fixture[key])
            self.assertFalse(payload["add_special_tokens"])
            self.assertTrue(payload["return_token_ids"])
            events = [
                {"choices": [{"index": 0, "prompt_token_ids": prompt, "token_ids": [1, 2], "text": "one"}]},
                {"choices": [{"index": 0, "token_ids": [3], "text": " two", "finish_reason": "stop"}]},
                {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": len(prompt)}},
            ]
            return io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n" for event in events)
                              + b"data: [DONE]\n")

        before = dict.fromkeys(basaltbench.SPEC, 0)
        after = dict(zip(basaltbench.SPEC, (2, 7, 3)))
        ticks = iter(range(200))
        with tempfile.TemporaryDirectory() as tmp:
            with (patch.object(sys, "argv", ["basaltbench.py", "--fixture", str(FIXTURE), "--out", tmp]),
                  patch.object(basaltbench.urllib.request, "urlopen", side_effect=stream),
                  patch.object(basaltbench, "scrape", side_effect=[before, after] * 14),
                  patch.object(basaltbench.time, "perf_counter", side_effect=lambda: next(ticks)),
                  patch.object(basaltbench.time, "sleep"), patch("builtins.print")):
                self.assertEqual(basaltbench.main(), 0)
            rows = [json.loads(line) for line in Path(tmp, "basalt.basalt.jsonl").read_text().splitlines()]
            report = json.loads(Path(tmp, "basalt.basalt_summary.json").read_text())
        self.assertEqual(calls, [(name, 0) for name in ("conv", "struct", "prose")] * 2
                         + [(name, seed) for seed in (1, 2) for name in ("conv", "prose") * 2])
        self.assertEqual([row["pass_number"] for row in rows], [1] * 3 + [2] * 3 + [1, 1, 2, 2] * 2)
        self.assertEqual(rows[0]["token_ids"], [1, 2, 3])
        self.assertEqual(rows[0]["text"], "one two")
        self.assertEqual(rows[0]["spec"]["accepted_tokens_per_step"], 1.5)
        self.assertEqual(report["mixed"]["decode_tok_s"], 3)
        self.assertEqual(report["mixed"]["e2e_minus_ttft_tok_s"], 0.75)
        self.assertEqual(report["seed_spread"]["conv"]["mean"], 3)
        self.assertEqual(report["seed_spread"]["conv"]["stdev"], 0)

    def test_prompt_mismatch_fails(self):
        fixture = json.loads(FIXTURE.read_text())[0]
        body = b'data: {"choices":[{"index":0,"prompt_token_ids":[1],"token_ids":[2]}]}\n'
        with (patch.object(basaltbench.urllib.request, "urlopen", return_value=io.BytesIO(body)),
              patch.object(basaltbench, "scrape", return_value=None), patch.object(basaltbench.time, "sleep")):
            row = basaltbench.run_one("http://localhost", "qwen4", fixture, 0, 2)
        self.assertIn("different prompt token IDs", row["error"])
        self.assertIsNone(row["decode_tok_s"])

    def test_both_parity_checks_and_token_length_mismatch(self):
        ns = runner_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            ns["RUN"] = tmp
            for name in ("D0", "W1"):
                wave = dict(concurrency=1, id="wave-0", seed=0, prompt_token_ids=[5], token_ids=[1] * 8192,
                            completion_tokens=8192, error=None, cut=False)
                Path(tmp, f"run35_{name}_greedy_c1.conc.jsonl").write_text(json.dumps(wave) + "\n")
                rows = [dict(id="struct", seed=0, pass_number=p, prompt_token_ids=[6], token_ids=[2, 3],
                             completion_tokens=2, error=None) for p in (1, 2)]
                Path(tmp, f"run35_{name}.basalt.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = ns["run35_parity"]("run35_D0", "run35_W1")
            self.assertEqual(result["status"], "PASS")
            self.assertIsNone(result["struct"]["reference_pass1_vs_pass2_first_mismatch"])
            rows[1].update(token_ids=[2], completion_tokens=1)
            Path(tmp, "run35_W1.basalt.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = ns["run35_parity"]("run35_D0", "run35_W1")
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["struct"]["first_mismatch_token_index"], 1)
            # The reference's own pass-1/pass-2 split is reported as the noise floor.
            Path(tmp, "run35_D0.basalt.jsonl").write_text("".join(json.dumps(dict(row, token_ids=ids, completion_tokens=2)) + "\n" for row, ids
                                                          in zip(rows, ([2, 3], [2, 4]))))
            self.assertEqual(ns["run35_parity"]("run35_D0", "run35_W1")["struct"]
                             ["reference_pass1_vs_pass2_first_mismatch"], 1)
            self.assertEqual(result["greedy_c1"]["status"], "PASS")
            wave["token_ids"][75] = 6
            Path(tmp, "run35_W1_greedy_c1.conc.jsonl").write_text(json.dumps(wave) + "\n")
            self.assertEqual(ns["run35_parity"]("run35_D0", "run35_W1")["greedy_c1"]
                             ["c1_first_mismatch_token_index"], 75)

    @patch.dict(os.environ, {"FI_RUN35_WIDTH": "1"})
    def test_order_winner_fallback_and_budget(self):
        ns = runner_namespace()
        target = dict(model="nvfp4", download=("repo", "revision"))
        spec = dict(method="dflash", num_speculative_tokens=7)
        d0, ctrl, lossless = cfgs = ns["run35_configs"](target, spec)
        self.assertEqual(d0, ns["run34_configs"](target, spec)[0])
        self.assertEqual(lossless["spec"], ctrl["spec"])
        self.assertEqual(lossless["env"], dict(ctrl["env"], FI_GDN_FUSED="1"))
        ns.update(run_path=Mock(return_value=dict(scrape=Mock(), SPEC=())), download_local_model=Mock(return_value=0),
                  drop_local_model=Mock(), run31_k30_prepare=Mock(return_value=True),
                  run34_gdn_gates=Mock(return_value=True))

        d0_struct = 800

        def arm(cfg, *_args, **_kwargs):
            tag = cfg["tag"]
            if tag in ("W1", "L-W"):
                return dict(status="FAIL", parity=dict(status="FAIL"))
            struct = d0_struct if tag == "D0" else 900 if tag == "W2" else 800
            return dict(status="OK", parity=dict(status="PASS"),
                        points=dict(basalt=dict(fixtures=dict(struct=dict(decode_tok_s=struct))),
                                    greedy_c1=dict(steady_tok_s=1000 if tag == "D0" else 1100)))

        run_arm = ns["run35_arm"] = Mock(side_effect=arm)
        ns["run35_execute"](cfgs)
        calls = [call.args[0] for call in run_arm.call_args_list]
        # W2 beats D0 on both greedy rates; W3 ties D0 on struct and is not eligible. L runs before L-W.
        self.assertEqual([cfg["tag"] for cfg in calls], ["D0", "W1", "W2", "W3", "L_ctrl", "L", "L-W"])
        for cfg, cutoff in zip(calls[1:4], ("0.15", "0.25", "0.35")):
            self.assertEqual(cfg["env"], dict(d0["env"], FI_DFL_WIDTH="conf", FI_DFL_CONF_BASE=cutoff,
                                             FI_DFL_CONF_LOW=cutoff, FI_DFL_CONF_MIN_PROB="0",
                                             FI_DFL_CONF_MIN_MARGIN="0"))
        self.assertEqual(calls[6]["cutoff"], 0.25)
        self.assertEqual(calls[6]["parity_ref"], "L_ctrl")
        self.assertEqual(calls[5]["parity_ref"], "L_ctrl")
        self.assertNotIn("cutoff", calls[5])
        # No parity-passing W arm beats D0 on both greedy rates: L runs and L-W is skipped.
        d0_struct = 950
        run_arm.reset_mock()
        ns["run35_execute"](cfgs)
        self.assertEqual([call.args[0]["tag"] for call in run_arm.call_args_list],
                         ["D0", "W1", "W2", "W3", "L_ctrl", "L"])
        ns["left"].return_value = 240
        run_arm.reset_mock()
        ns["download_local_model"].reset_mock()
        ns["run35_execute"](cfgs)
        run_arm.assert_not_called()
        ns["download_local_model"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
