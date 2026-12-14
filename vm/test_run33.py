#!/usr/bin/env python3
"""CPU mocks for the run33 G4 job. Never execute a launcher."""
import ast
import gzip
import json
from pathlib import Path
import re
from shlex import quote
from shutil import rmtree
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from run31_profile import Activity, Scope, STEP
from test_run31_profile import ROOT, VM, launcher_assets


class Run33Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        source = ast.parse((VM / "smoke_vllm.py").read_text())
        constants = {"K30", "K31", "GDN_FUSED", "RUN33_TRACES", "RUN25_CLEANUP_MIN", "FP8_TARGETS",
                     "RUN31_K30_CLASSES"}
        helpers = {"run31_configs", "run29b_fused_config", "run29_fp8_targets", "run29_moe_backend",
                   "run31_wave_command"}
        body = [n for n in source.body if (
            isinstance(n, ast.FunctionDef) and (n.name.startswith("run33_") or n.name in helpers)
        ) or (
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets)
        )]
        self.runner = dict(Path=Path, json=json, re=re, quote=quote, rmtree=rmtree,
                           FI=temp.name, RUN=temp.name, PY="python", DEADLINE_S=6000,
                           ARM_RESERVE_S=0, left=Mock(return_value=5000), log=Mock())
        exec(compile(ast.Module(body=body, type_ignores=[]), "<run33 CPU mocks>", "exec"), self.runner)
        self.cfgs = self.runner["run31_configs"](
            {"model": "/model/NVFP4", "download": ("repo", "pin")}, {"method": "dflash"})
        self.digest = "a" * 64
        self.gate = {"status": "OK", "sha256": self.digest, "cubin": "/gated/cubin",
                     "thresholds": {"marlin": 10, "b12x": 0}}

    def test_launcher_embeds_current_inputs(self):
        files = launcher_assets("run33")
        launcher = (VM / "_launch_g4v33.py").read_text()
        self.assertTrue(launcher.endswith((VM / "smoke_vllm.py").read_text()))
        self.assertIn("setdefault('FI_DEADLINE_MIN', '100')", launcher[:160])
        for name, data in files.items():
            if name.endswith(".py"):
                ast.parse(data, name)
        for name in ("engine/kernels/fi_k31.py", "engine/kernels/fi_moe_k31.cu", "vm/test_k31.py",
                     "vm/patch_vllm_k31.py"):
            self.assertEqual(files[name], (ROOT / name).read_bytes())
            path = self.path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[name])
        self.assertEqual(files["fi_k31.py"], files["engine/kernels/fi_k31.py"])
        self.assertEqual(files["patch_vllm_k31.py"], files["vm/patch_vllm_k31.py"])
        subprocess.run([sys.executable, "-B", str(self.path / "vm/test_k31.py"), "--help"],
                       cwd=self.path, check=True, capture_output=True)
        for name in self.runner["RUN33_TRACES"]:
            self.assertEqual(gzip.decompress(files[f"routes/{name}.gz"]),
                             (ROOT / "out/run31_g4/runs" / name).read_bytes())
        self.assertEqual(gzip.decompress(files["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertFalse((VM / "READY_g4v33").exists())

    def test_canonical_gate_requires_markers_and_json_go(self):
        cubin = self.path / "k31" / "fi_moe_k31_sm120a.cubin"
        output = (f"K31 BUILD PASS cubin sha256={self.digest[:16]} registers=x\n"
                  "K31 GATE PASS\nK31 BENCH M=8\nK31 GATE GO details\nInstalled FI_K31 cubin path\n")
        bench = self.runner["run33_bench"]

        def gate_log(name, command, timeout, **opts):
            self.assertIn("--gpu --bench --model-dir /model/NVFP4", command)
            self.assertIn("--bench-ms " + " ".join(map(str, range(1, 65))), command)
            cubin.write_bytes(b"cubin")
            cubin.with_suffix(".json").write_text(json.dumps({"sha256": self.digest}))
            (self.path / f"{name}.json").write_text(json.dumps(data))
            return rc, markers

        self.runner["run22_gate_log"] = gate_log
        data = {"verdict": "GO", "gate_passed": True, "thresholds": {"marlin": 8, "b12x": 0}}
        rc, markers = 0, output
        self.assertEqual(bench("/model/NVFP4")["status"], "OK")
        self.runner["log"].assert_any_call("K31 BENCH M=8")
        markers = output.replace("K31 GATE PASS\n", "")
        self.assertEqual(bench("/model/NVFP4")["status"], "FAIL")
        rc, markers = 1, output
        self.assertEqual(bench("/model/NVFP4")["status"], "FAIL")
        rc, markers = 0, output.replace("K31 GATE GO", "K31 GATE NO-GO")
        data["verdict"] = "NO-GO"
        self.assertEqual(bench("/model/NVFP4")["status"], "NO-GO")

    def test_trace_pass_replays_both_archives_separately(self):
        traces = self.runner["RUN33_TRACES"]

        timed = {"k31": 10.0, "marlin": 12.0}

        def trace_log(name, command, *args, **kwargs):
            self.assertNotIn("--gpu", command)
            self.assertEqual(command.count("--routes-jsonl"), 2)
            for path in traces:
                self.assertIn(f"--routes-jsonl {self.path}/routes/{path}", command)
            data = dict(verdict="NO-GO", gate_passed=False, thresholds={"b12x": 0},
                        rows=[{"M": 8, "route": f"trace:{Path(path).stem}", **timed} for path in traces])
            (self.path / f"{name}.json").write_text(json.dumps(data))
            return 0, f"K31 BUILD PASS cuda sha256={self.digest[:16]} registers=x\nK31 GATE NO-GO diag\n"

        self.runner["run22_gate_log"] = trace_log
        result = self.runner["run33_bench"]("/model", trace=True)
        self.assertEqual(result["status"], "OK")
        timed = {}  # rows whose timings all failed must not count as measurements
        self.assertEqual(self.runner["run33_bench"]("/model", trace=True)["status"], "FAIL")
        self.assertEqual(result["measured_trace_ms"], dict.fromkeys(traces, [8]))

    def prepare_execute(self, gate_status="OK", trace_status="OK", *, b12x=0, k30=True, check=0):
        self.gate["status"] = gate_status
        self.gate["thresholds"]["b12x"] = b12x

        def prepare(cfg, **kwargs):
            cfg["env"] = dict(cfg["env"], **cfg["k30_env"])
            return k30

        self.runner.update(PATCHED={"patch_vllm_k31"}, sh=Mock(return_value=check), require_gpu_free=Mock(),
                           download_local_model=Mock(return_value=0), run22_gate=Mock(return_value=True),
                           run33_bench=Mock(side_effect=[self.gate, {"status": trace_status}]),
                           run33_arm=Mock(return_value={"status": "FAIL"}), run33_compare=Mock(),
                           run31_k30_prepare=Mock(side_effect=prepare),
                           run_path=Mock(return_value={"scrape": Mock(), "SPEC": ()}))

    def test_order_k30_and_caps(self):
        self.prepare_execute(b12x=7)
        self.runner["run33_execute"](self.cfgs)
        calls = self.runner["run33_arm"].call_args_list
        self.assertEqual([c.args[1] for c in calls], ["A1", "B1", "A2", "B2", "d_gdn_fused_A", "d_gdn_fused_B"])
        self.assertEqual([c.args[2] for c in calls], [8, 8, 8, 8, 7, 7])
        self.assertEqual([c.args[0]["env"].get("FI_K30") for c in calls], ["1"] * 4 + [None, None])
        self.assertEqual([c.kwargs["profile"] for c in calls], [False, False, True, True, True, True])
        self.assertEqual(self.runner["run22_gate"].call_count, 2)

    def test_zero_b12x_cap_skips_wave(self):
        self.prepare_execute()
        self.runner["run33_execute"](self.cfgs)
        self.assertEqual(self.runner["run33_arm"].call_count, 4)
        self.runner["run22_gate"].assert_not_called()

    def test_gate_failures_and_budget_prevent_start(self):
        for change in ({"gate_status": "NO-GO"}, {"check": 1}, {"k30": False}):
            with self.subTest(change=change):
                self.prepare_execute(**change)
                self.runner["run33_execute"](self.cfgs)
                self.runner["run33_arm"].assert_not_called()
        self.prepare_execute()
        self.runner["left"].return_value = 5 * 60
        self.runner["run33_execute"](self.cfgs)
        self.runner["download_local_model"].assert_not_called()
        self.runner["run33_arm"].assert_not_called()

    def test_trace_failure_preserves_approved_serving_comparison(self):
        self.prepare_execute(trace_status="FAIL")
        self.runner["run33_execute"](self.cfgs)
        self.assertEqual(self.runner["run33_arm"].call_count, 4)

    def test_arm_clients_environment_and_cleanup(self):
        best, _ = self.cfgs
        best["env"].update(best["k30_env"])
        best["needs"] = []
        server, slog = Mock(), Mock(name="log")
        self.runner.update(PATCHED=set(), serve=Mock(return_value=(server, slog, True)),
                           run31_audit=Mock(), server_extra=Mock(return_value=[]),
                           run33_dispatch=Mock(return_value={}), killgroup=Mock(),
                           run32_wave=Mock(return_value={"valid": True}),
                           run32_kl=Mock(return_value={"mean_kl_nats": 0.09}))

        def write_summary(tag, n, field):
            # Real fastbench.summarize layout: "errors" is top-level, "all" holds the successful rows only.
            stats = {"n": n, field: 500, "accept_len": 4, "accept_rate": 0.5}
            (self.path / f"{tag}.summary.json").write_text(json.dumps({"n": n, "errors": 0, "all": stats}))

        def sh(cmd, **kwargs):
            if "--prompts prompts_smoke.jsonl" in cmd:
                write_summary("run33_B1", 10, "tokens_over_decode_time_tps")
            elif "--mode tasks" in cmd:
                qd = self.path / "qual_run33_B1"
                qd.mkdir(exist_ok=True)
                (qd / "tasks.summary.json").write_text('{"completed": 1, "n": 1, "accuracy_pct": 100}')
            else:
                self.fail(cmd)
            return 0

        def h2h(tag, *args, **kwargs):
            write_summary(f"{tag}_h2h", 3, "median_perence_decode_tps")
            return 0

        self.runner.update(sh=Mock(side_effect=sh), public_h2h=Mock(side_effect=h2h))
        result = self.runner["run33_arm"](best, "B1", 8, self.gate, Mock(), ())
        self.assertEqual(result["status"], "OK")
        env = self.runner["serve"].call_args.args[5]
        self.assertEqual([env[k] for k in ("FI_K30", "FI_K31", "FI_K31_KEEP_SOURCE", "FI_K31_MAX_M")],
                         ["1", "1", "1", "8"])
        self.assertEqual(self.runner["serve"].call_args.kwargs["max_seqs"], 1)
        self.assertEqual(self.runner["run32_wave"].call_args.kwargs["max_tokens"], 3072)
        self.runner["killgroup"].assert_called_once_with(server)
        slog.close.assert_called_once()
        self.assertEqual(self.runner["ARM_RESERVE_S"], 0)

    def test_dispatch_audit_checks_binding_hash_and_range(self):
        path = self.path / "server.log"
        audit = self.runner["run33_dispatch"]
        path.write_text("other output\n")
        self.assertEqual(audit(path, False, 4, self.digest, "MARLIN")["dispatch_ms"], [])
        with self.assertRaises(ValueError):
            audit(path, True, 4, self.digest, "MARLIN")
        ready = f"FI_K31 ready cubin=x sha256={self.digest[:16]} backend=MARLIN layout=raw max_m=4 keep_source=True"
        path.write_text(ready + "\nFI_K31 dispatched M=4\n")
        self.assertEqual(audit(path, True, 4, self.digest, "MARLIN")["dispatch_ms"], [4])
        for enabled, cap, sha in ((False, 4, self.digest), (True, 3, self.digest), (True, 4, "b" * 64)):
            with self.assertRaises(ValueError):
                audit(path, enabled, cap, sha, "MARLIN")

    def test_profile_checks_eligible_k31_and_above_cap_stock_replays(self):
        (self.path / "run33_d_B.torch").mkdir()
        (self.path / "run33_d_B.torch" / "run33_mock.pt.trace.json.gz").touch()
        c1 = Scope(1, 2, "fi_target|1|8|8|FULL|d_gdn_fused_c1_0")
        c8 = Scope(3, 4, "fi_target|8|64|64|FULL|d_gdn_fused_c8_0")
        events = [
            Activity(1, 2, f"fi_k31_{op}_nt1", "kernel", "1", (), None, c1, True)
            for op in ("gate_up", "down") for _ in range(40)
        ]
        events.append(Activity(3, 4, "kernel_b12xmoe", "kernel", "2", (), None, c8, True))
        self.runner.update(run31_client=Mock(),
                           run_path=Mock(return_value={"STEP": STEP, "torch_data": Mock(return_value=()),
                                                       "project": Mock(return_value=(events, [(1, c1), (3, c8)]))}))
        audit = self.runner["run33_profile"]
        result = audit("d_B", self.cfgs[1], 8233, 8, True)
        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["full_replay_padded_rows"]["d_gdn_fused_c8_0:c8:m64"]["above_cap"])
        events.pop(0)
        self.assertEqual(audit("d_B", self.cfgs[1], 8233, 8, True)["status"], "FAIL")
        self.assertEqual(audit("d_B", self.cfgs[1], 8233, 8, False)["status"], "FAIL")

    def test_verdict_has_a_b_averages_and_aa_bb_noise(self):
        self.runner["run33_wave_divergence"] = Mock(return_value=42)
        data = {}
        for tag, speed in zip(("A1", "B1", "A2", "B2"), (100, 120, 102, 122)):
            data[tag] = dict(status="OK", profile="OK", smoke_tps=speed, h2h_tps=speed,
                             points={"greedy_c1": {"steady_tok_s": speed, "whole_tok_s": speed}},
                             quality={"mean_kl_nats": 0.09, "top1_agreement_pct": 96, "tasks_pct": 90})
        self.runner["run33_compare"](data)
        line = self.runner["log"].call_args.args[0]
        self.assertTrue(line.startswith("RUN33 E2E VERDICT GO "))
        values = json.loads(line.split(" GO ")[1])["metrics"]["smoke_tps"]
        self.assertEqual(values, {"a_avg": 101, "b_avg": 121, "b_over_a": 121/101, "aa": 2/101, "bb": 2/121})
        # faster on every gated mean but inside the AA spread -> WITHIN-NOISE, not NO-GO.
        data["A2"]["h2h_tps"] = 130
        self.runner["run33_compare"](data)
        self.assertTrue(self.runner["log"].call_args.args[0].startswith("RUN33 E2E VERDICT WITHIN-NOISE "))
        data["B2"]["h2h_tps"] = 90
        self.runner["run33_compare"](data)
        self.assertTrue(self.runner["log"].call_args.args[0].startswith("RUN33 E2E VERDICT NO-GO "))
        data["B2"]["h2h_tps"] = 122
        data["B1"]["quality"] = dict(data["B1"]["quality"], tasks_pct=80)
        self.runner["run33_compare"](data)
        self.assertTrue(self.runner["log"].call_args.args[0].startswith("RUN33 E2E VERDICT NO-GO "))


if __name__ == "__main__":
    unittest.main()
