#!/usr/bin/env python3
"""CPU-only checks for the run32 launcher, recipes and job orchestration."""
import argparse
import ast
import gzip
import json
from pathlib import Path
import re
from shlex import quote
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from test_run31_profile import ROOT, VM, compose, launcher_assets


class Run32Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        source = ast.parse((VM / "smoke_vllm.py").read_text())
        assignments = {"FP8_TARGETS", "K30", "K32", "GDN_FUSED", "RUN32_NINFER", "RUN31_K30_CLASSES"}
        helpers = {"run29b_fused_config", "run29_moe_backend", "run29_fp8_targets", "run31_configs",
                   "run31_wave_command"}
        body = [
            node for node in source.body
            if (isinstance(node, ast.FunctionDef) and (node.name.startswith("run32_") or node.name in helpers))
            or (isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in assignments for t in node.targets))
        ]
        self.runner = dict(Path=Path, re=re, json=json, subprocess=subprocess, quote=quote, FI=str(self.path),
                           RUN=str(self.path), PY="python", DEADLINE_S=105 * 60, RUN25_CLEANUP_MIN=3,
                           MODEL=str(self.path / "bf16"), MODEL_REV="pin", left=lambda: 75 * 60, log=Mock(),
                           run_path=Mock(return_value={"scrape": Mock(), "SPEC": ("rounds", "drafted", "accepted")}))
        exec(compile(ast.Module(body=body, type_ignores=[]), "<run32 CPU mock>", "exec"), self.runner)
        self.cfgs = self.runner["run32_configs"](
            {"model": str(self.path / "target"), "download": ("repo", "rev")}, {"method": "dflash"})

    def test_launcher_assets(self):
        files = launcher_assets("run32")
        for name, data in files.items():
            if name.endswith(".py"):
                ast.parse(data, name)
        for name in ("vm/test_k30.py", "vm/test_k32.py", "engine/kernels/fi_k30.py", "engine/kernels/fi_k32.py",
                     "engine/kernels/fi_wq_skinny.cu", "reference/kernel32/hc_reference.py"):
            self.assertEqual(files[name], (ROOT / name).read_bytes())
            path = self.path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[name])
        subprocess.run([sys.executable, "-B", "-c", "from engine.kernels import fi_k32"], cwd=self.path, check=True)
        ref = gzip.decompress(files["qual_ref_bf16.jsonl.gz"])
        self.assertEqual(ref, (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertEqual(len(ref.splitlines()), 50)
        self.assertFalse((VM / "READY_g4v32").exists())

    def test_recipes(self):
        a, b, c, d = self.cfgs
        self.assertEqual([cfg["tag"] for cfg in self.cfgs], list("ABCD"))
        for cfg in self.cfgs:
            self.assertEqual(cfg["maxlen"], "9216")
            self.assertGreaterEqual(cfg["seqs"], 32)
        self.assertEqual(a["env"], b["env"])
        self.assertEqual(a["env"]["FI_DFL_WIDTH_FLOOR"], "calib")
        self.assertEqual(a["env"]["FI_GDN_FUSED"], "1")
        for key in ("FI_DFL_BODY", "FI_DFL_WIDTH", "FI_DFL_WIDTH_FLOOR", "FI_DFL_VOCAB", "FI_DFL_VOCAB_FILE"):
            self.assertEqual(c["env"][key], d["env"][key])
        self.assertEqual(c["env"]["FI_DFL_WIDTH_FLOOR"], "off")
        self.assertEqual(c["env"]["FI_DFL_VOCAB"], "65536")
        self.assertEqual(d["extra"][d["extra"].index("--moe-backend") + 1], "marlin")
        for cfg in self.cfgs:
            extra = cfg["extra"]
            patterns = json.loads(extra[extra.index("--quantization-config") + 1])["targets"]
            self.assertEqual(any(re.fullmatch(p[3:], "layers.3.self_attn.indexer.index_qk_proj")
                                 for p in patterns), cfg["tag"] in "BC")

    def test_audit_dispatch_and_fused_indexer(self):
        a, b, c, _ = self.cfgs
        fp8 = "\n".join(f"| CutlassFp8LinearKernel | {n}" for n in
                        ("model.linear_attn.proj", "model.self_attn.proj", "model.shared_expert.proj",
                         "language_model.lm_head"))
        base = ("FI_DFL_WIDTH captured target graphs\nB12xExperts [w=nvfp4, a=nvfp4]\n"
                "FI_GDN_REPLAY enabled:\nFI_GDN_FUSED enabled:\n" + fp8 + "\n")
        path = self.path / "server.log"
        path.write_text(base)
        audit = self.runner["run32_audit"]
        self.assertEqual(audit(a, path)["dispatches"], [])
        for cfg in (b, c):
            cfg["env"] = cfg["env"] | {"FI_K30": "1", "FI_WQ_CLASSES": "draft,gdn,qsa,shared"}
        wq = "".join(f"FI_WQ ready cubin=x class={cls} shape={shape}\nFI_WQ dispatched class={cls} M=8\n"
                     for cls, shape in (("gdn", "12288x2048"), ("qsa", "9856x2048"), ("shared", "1024x2048")))
        path.write_text(base + wq)
        self.assertEqual(len(audit(b, path)["dispatches"]), 3)
        path.write_text(base + wq.replace("9856x2048", "9216x2048"))
        with self.assertRaisesRegex(ValueError, "fused FP8 QSA"):
            audit(b, path)
        path.write_text(base + wq + "FI_WQ dispatched class=qsa M=9\n")
        with self.assertRaisesRegex(ValueError, "K30 audit"):
            audit(b, path)
        path.write_text(base + wq + "FI_DFL_BODY=fp8 quantized\nFI_DFL_VOCAB active: base=65536\n")
        with self.assertRaisesRegex(ValueError, "K30 audit"):
            audit(c, path)

    def test_benchmark_matrix_and_spec_counters(self):
        a = self.cfgs[0]
        server = Mock()
        calls = []

        def sh(command, **kwargs):
            calls.append(command)
            if "fastbench.py" in command:
                (self.path / "run32_A.summary.json").write_text(json.dumps({"all": {
                    "n": 10, "tokens_over_decode_time_tps": 500, "accept_len": 5, "accept_rate": 0.7}}))
            return 0

        self.runner.update(PATCHED=set(a["needs"]), serve=Mock(return_value=(server, Mock(), True)),
                           server_extra=Mock(return_value=[]), run32_audit=Mock(return_value={"ready": []}),
                           run32_wave=Mock(return_value={"steady_tok_s": 1000, "valid": True}), sh=sh, killgroup=Mock(),
                           run32_kl=Mock(return_value={"mean_kl_nats": 0.1}))
        result = self.runner["run32_arm"](a, Mock(), ())
        self.assertEqual(result["status"], "OK")
        self.assertIn("--conc 32 --temperature 0 --max-tokens 256", calls[0])
        self.assertEqual([call.args[2:5] for call in self.runner["run32_wave"].call_args_list],
                         [("greedy", 1, 0), ("greedy", 8, 0), ("greedy", 32, 0), ("sampled", 1, 0.6), ("sampled", 8, 0.6)])
        self.runner["killgroup"].assert_called_once_with(server)
        self.assertEqual(self.runner["ARM_RESERVE_S"], 0)
        counters = self.runner["run32_spec_stats"]
        before, after = dict(r=20, d=140, a=90), dict(r=1020, d=7140, a=6090)
        self.assertEqual(counters(before, after, 8, ("r", "d", "a")),
                         dict(spec_rounds=1000, accept_len=7, accept_rate=6 / 7, ms_per_round=8))
        self.assertEqual(counters(before, {}, None, ("r", "d", "a")), {})

    def test_optional_hc_gate_failure_and_winner_kl(self):
        cfgs = self.cfgs
        seen = []
        gates = []
        self.runner.update(download_local_model=Mock(return_value=0), run22_gate=Mock(return_value=True),
                           run31_k30_prepare=Mock(return_value=True))

        def arm(cfg, scrape, keys, *, kl_only=False):
            tag = cfg["tag"]
            seen.append((tag, kl_only, cfg["env"].get("FI_K32_HC")))
            if kl_only:
                return {"status": "OK", "quality": {"mean_kl_nats": 0.12}}
            ratio = {"A": 0.8, "B": 0.87, "C": 0.91, "D": 0.86, "E": 0.93}[tag]
            return dict(status="OK", audit={"ready": []},
                        points={key: dict(ratio_vs_ninfer=ratio, steady_tok_s=ratio * tps, valid=True)
                                for key, tps in self.runner["RUN32_NINFER"].items()},
                        quality=({"error": "timeout"} if tag == "E" else {"mean_kl_nats": 0.1}))

        def gate(config):
            gates.append(config)
            return (None, "test_k32.py --gpu failed") if len(gates) == 1 else ("gated.cubin", None)

        self.runner.update(run32_arm=arm, run32_hc_gate=gate)
        for winner, expected in (("C", list("ABCD")), ("E", list("ABCDEE"))):
            seen.clear()
            self.runner["run32_execute"](cfgs)
            self.assertEqual([tag for tag, _, _ in seen], expected)
            final_log = self.runner["log"].call_args.args[0]
            result = json.loads(final_log.removeprefix("RUN32 BEST "))
            self.assertEqual(result["arm"], winner)
            self.assertEqual(result["mean_kl_nats"], 0.1 if winner == "C" else 0.12)
        self.assertEqual(seen[-2:], [("E", False, "1"), ("E", True, "1")])
        seen.clear()
        self.runner["left"] = lambda: 60
        self.runner["run32_execute"](cfgs)
        self.assertEqual(seen, [])
        self.assertIsNone(json.loads(self.runner["log"].call_args.args[0].removeprefix("RUN32 BEST "))["arm"])

    def test_c_drops_indexer_only_when_b_fails_before_waves(self):
        a, b, c, d = self.cfgs
        self.runner.update(download_local_model=Mock(return_value=0), run22_gate=Mock(return_value=True),
                           run31_k30_prepare=Mock(return_value=True),
                           run32_hc_gate=Mock(return_value=(None, "skip")))

        def indexer(cfg):
            extra = cfg["extra"]
            return "index_qk_proj" in extra[extra.index("--quantization-config") + 1]

        for b_points, c_indexer in (({}, False), ({"greedy_c1": {}}, True)):
            seen = {}

            def arm(cfg, scrape, keys, *, kl_only=False):
                seen[cfg["tag"]] = cfg
                if cfg["tag"] == "B":
                    return dict(status="FAIL", points=b_points, problems=["server failed to start"])
                return dict(status="FAIL", points={}, problems=["x"])

            self.runner["run32_arm"] = arm
            self.runner["run32_execute"]((a, b, c, d))
            self.assertTrue(indexer(seen["B"]))
            self.assertEqual(indexer(seen["C"]), c_indexer)
            self.assertEqual(seen["C"]["fp8_indexer"], c_indexer)
            self.assertEqual(seen["C"]["env"]["FI_DFL_BODY"], "fp8")
            if not c_indexer:
                self.assertEqual(seen["C"]["extra"], a["extra"])
                self.assertIn("FP8 indexer dropped", seen["C"]["recipe"])

    def test_short_wave_preserves_measurements_but_is_invalid(self):
        point = dict(whole_wave_tok_s=980, steady={"decode_tokens_per_second": 1000},
                     n_err=0, completion_tokens=7900, jsonl={"valid_lines": 40})

        def sh(command, **kwargs):
            (self.path / "run32_D_greedy_c1.conc_summary.json").write_text(json.dumps({"points": {"1": point}}))
            (self.path / "run32_D_greedy_c1.conc.jsonl").write_text(json.dumps({"chunk_t": [1, 9]}))
            return 0

        self.runner["sh"] = sh
        scrape = Mock(side_effect=[dict(r=5, d=35, a=20), dict(r=1005, d=7035, a=6020)])
        result = self.runner["run32_wave"]("D", 8232, "greedy", 1, 0, scrape, ("r", "d", "a"))
        self.assertFalse(result["valid"])
        self.assertEqual(result["steady_tok_s"], 1000)
        self.assertEqual(result["ms_per_round"], 8)

    def test_hc_gate_validates_cubin_and_cleans_up_checkpoint(self):
        self.runner.update(PATCHED={"patch_vllm_k32"}, require_gpu_free=Mock(),
                           download_local_model=Mock(return_value=0), drop_local_model=Mock(),
                           run22_gate=Mock(return_value=True))
        gate = self.runner["run32_hc_gate"]
        env = self.cfgs[3]["k30_env"]
        cubin = self.path / "k32" / Path(env["FI_WQ_CUBIN"]).name
        self.assertIsNone(gate(env)[0])
        cubin.parent.mkdir()
        cubin.write_bytes(b"stale cubin")

        def build(*args, **kwargs):
            self.assertFalse(cubin.exists())
            cubin.write_bytes(b"new cubin")
            return True

        self.runner["run22_gate"].side_effect = build
        self.assertEqual(gate(env), (str(cubin), None))
        self.assertIn("vm/test_k32.py --gpu --model-dir", self.runner["run22_gate"].call_args.args[2])
        self.assertEqual(self.runner["drop_local_model"].call_count, 2)
        self.runner["left"] = lambda: 32 * 60
        self.assertIsNone(gate(env)[0])
        self.assertEqual(self.runner["download_local_model"].call_count, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compose", action="store_true")
    args = parser.parse_args()
    if args.compose:
        compose("run32")
    else:
        unittest.main()
