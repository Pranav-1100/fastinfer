#!/usr/bin/env python3
"""CPU-only run34 launcher, recipe, result and scheduling checks."""
import ast
import gzip
import json
from math import prod
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from test_run31_profile import ROOT, VM, compose, launcher_assets


class Run34Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        source = ast.parse((VM / "smoke_vllm.py").read_text())
        assignments = {"FP8_TARGETS", "K30", "GDN_FUSED", "RUN32_NINFER", "RUN31_K30_CLASSES"}
        helpers = {"run29b_fused_config", "run29b_wave_parity", "run29_fp8_targets", "run29_moe_backend",
                   "run31_configs", "run31_wave_command", "run32_configs", "run32_audit", "run32_wave",
                   "run32_spec_stats", "server_extra"}
        body = [
            node for node in source.body
            if (isinstance(node, ast.FunctionDef) and (node.name.startswith("run34_") or node.name in helpers))
            or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                and (t.id in assignments or t.id.startswith("RUN34_") or t.id == "STRICT") for t in node.targets))
        ]
        self.runner = dict(Path=Path, re=re, json=json, subprocess=subprocess, prod=prod, FI=str(self.path),
                           RUN=str(self.path), PY="python", DEADLINE_S=105 * 60, RUN25_CLEANUP_MIN=3,
                           MAXLEN="4096", MODEL="/content/models/Qwen4-35B-A3B", MODEL_REV="pin",
                           left=lambda: 75 * 60, log=Mock(), run_path=Mock(return_value={"scrape": Mock(), "SPEC": ()}))
        exec(compile(ast.Module(body=body, type_ignores=[]), "<run34 CPU mock>", "exec"), self.runner)
        self.target = {"model": "/content/models/Qwen4-35B-A3B-NVFP4", "download": ("repo", "rev")}
        self.spec = {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2",
                     "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8", "num_speculative_tokens": 7,
                     "attention_backend": "TRITON_ATTN"}
        self.cfgs = self.runner["run34_configs"](self.target, self.spec)
        self.runner["PATCHED"] = {patch for cfg in self.cfgs for patch in cfg["needs"]}

    def test_launcher_assets(self):
        files = launcher_assets("run34")
        text = (VM / "_launch_g4v34.py").read_text()
        self.assertTrue(text.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run34')\n"
                                        "os.environ.setdefault('FI_DEADLINE_MIN', '105')\n"))
        self.assertTrue(text.endswith((VM / "smoke_vllm.py").read_text()))
        for name, data in files.items():
            if name.endswith(".py"):
                ast.parse(data, name)
        ref = ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl"
        self.assertEqual(gzip.decompress(files["qual_ref_bf16.jsonl.gz"]), ref.read_bytes())
        self.assertEqual(len(ref.read_bytes().splitlines()), 50)
        self.assertFalse((VM / "READY_g4v34").exists())
        self.assertEqual(set(name.removesuffix(".py") for name in files if name.startswith("patch_vllm_")),
                         self.runner["PATCHED"])

    def test_recipes_match_historical_start(self):
        d0, d1, ctrl, light = self.cfgs
        d = self.runner["run32_configs"](self.target, self.spec)[-1]
        self.assertEqual(dict(d0, tag="D"), d)
        for cfg, log_name, tag in ((d0, "run32", "run32_D"), (ctrl, "run29b", "g_bf16_ctrl")):
            archived = ROOT / "out" / f"{log_name}.log"
            if not archived.is_file():
                self.skipTest(f"requires the archived {log_name} log at {archived}")
            line = next(line.split(f" START {tag} ", 1)[1] for line in archived.read_text().splitlines()
                        if f" START {tag} " in line)
            flags = (f"{cfg['model']} --served-model-name qwen4 --trust-remote-code --tensor-parallel-size 1 "
                     f"--max-num-seqs {cfg['seqs']} --host 127.0.0.1 --port PORT "
                     + " ".join(self.runner["server_extra"](cfg)))
            self.assertEqual(re.sub(r"--port \d+", "--port PORT", line), flags)
        self.assertEqual(d1["extra"], ["1.0" if value == "0.90" else "float32" if value == "bfloat16" else value
                                       for value in d0["extra"]])
        self.assertEqual(d1["env"]["FI_GDN_REPLAY"], "1")
        self.assertEqual(d1["env"]["FI_GDN_FUSED"], "1")
        self.assertEqual(light["env"]["FI_DFL_BODY"], "fp8")
        self.assertEqual(light["env"]["FI_DFL_VOCAB"], "65536")
        self.assertEqual(light["env"]["FI_DFL_WIDTH_FLOOR"], "off")
        self.assertEqual(light["extra"], ctrl["extra"])
        self.assertNotIn("FI_K30", light["env"])
        self.assertNotIn(self.runner["K30"], light["needs"])
        self.assertNotIn("--quantization-config", self.runner["server_extra"](light))

    def test_real_run32_control_startup_audit_and_gdn_pairing(self):
        d0, d1, *_ = self.cfgs
        for cfg in (d0, d1):
            cfg["env"] |= cfg["k30_env"]
        archived = ROOT / "out/run32_g4/runs/run32_D.server.log"
        audit = self.runner["run32_audit"]
        self.assertEqual(audit(d0, archived)["ready"], ["draft", "gdn", "qsa", "shared"])
        with self.assertRaisesRegex(ValueError, "FI_GDN_REPLAY"):
            audit(d1, archived)
        modified = self.path / "D1.server.log"
        modified.write_text(archived.read_text() + "\nFI_GDN_REPLAY enabled:\nFI_GDN_FUSED enabled:\n")
        self.assertEqual(audit(d1, modified), audit(d0, archived))
        with self.assertRaisesRegex(ValueError, "FI_GDN_REPLAY"):
            audit(d0, modified)

    def test_public_matrix_and_real_smoke_summary(self):
        smoke = ROOT / "out/run32_g4/runs/run32_D.summary.json"
        summary = self.path / "run34_D0.summary.json"
        h2h_summary = self.path / "run34_D0_h2h_conc.conc_summary.json"

        def sh(command, **kwargs):
            summary.write_bytes(smoke.read_bytes())
            return 0

        def h2h(cfg, port):
            self.assertEqual(cfg, {"tag": "run34_D0", "h2h_conc": True})
            h2h_summary.write_text(json.dumps({"n_err": 0, "points": {
                str(c): dict(median_aggregate_tok_s=100 * c, batches=[{}, {}, {}]) for c in (4, 8, 16, 32, 64)}}))
            return {"h2h_conc": 0}

        wave = Mock(return_value={"valid": True})
        self.runner.update(sh=sh, run32_wave=wave, run27_public_benches=h2h,
                           run32_kl=Mock(return_value={"mean_kl_nats": 0.085}))
        points, problems = {}, []
        quality = self.runner["run34_public"](self.cfgs[0], 8234, Mock(), (), points, problems)
        self.assertEqual(problems, [])
        self.assertEqual(quality["mean_kl_nats"], 0.085)
        self.assertIn("recurrent decode", self.runner["run32_kl"].call_args.kwargs["scope"])
        self.assertEqual([call.args[2:5] for call in wave.call_args_list],
                         [(label, c, t) for label, t in (("greedy", 0), ("sampled", 0.6)) for c in (1, 8, 16, 32)])
        self.assertEqual(points["smoke_c1"]["n"], 10)
        self.assertEqual(points["h2h_c64"]["median_aggregate_tok_s"], 6400)

    def test_c1_parity_requires_complete_matching_token_streams(self):
        def write(name, ladder, changed=False):
            with (self.path / f"{name}_wave.conc.jsonl").open("w") as stream:
                for c in ladder:
                    for i in range(c):
                        tokens = [c] * 8192
                        if c == 1 and changed:
                            tokens[500] = 2
                        row = dict(concurrency=c, id=f"wave-{i}", seed=i, error=False, cut=False,
                                   prompt_token_ids=[9], token_ids=tokens, completion_tokens=8192)
                        stream.write(json.dumps(row) + "\n")

        parity = self.runner["run29b_wave_parity"]
        write("run34_L_ctrl", (1,))
        write("run34_L", (1, 32))
        self.assertEqual(parity("run34_L_ctrl", "run34_L", compare_c32=False)["status"], "PASS")
        self.assertEqual(parity("run34_L_ctrl", "run34_L")["status"], "UNAVAILABLE")
        write("run34_L_ctrl_full", (1, 32))
        self.assertEqual(parity("run34_L_ctrl_full", "run34_L")["c32_info"]["identical_requests"], 32)
        write("run34_L", (1,))
        self.assertEqual(parity("run34_L_ctrl", "run34_L", compare_c32=False)["status"], "PASS")
        write("run34_L", (1, 32), changed=True)
        result = parity("run34_L_ctrl", "run34_L", compare_c32=False)
        self.assertEqual((result["status"], result["c1_first_mismatch_token_index"]), ("FAIL", 500))

    def test_lossless_audit_parity_and_run29b_twins(self):
        d0, d1, ctrl, light = self.cfgs
        replay, fused = "FI_GDN_REPLAY enabled: x\n", "FI_GDN_FUSED enabled: x\n"
        drafter = "FI_DFL_BODY=fp8 quantized 21\nFI_DFL_VOCAB active: base=65536\n"

        def benches(cfg, port, *, tokens=None):
            ladder = [int(c) for c in cfg["wave"].split(",")]
            with (self.path / f"{cfg['tag']}_wave.conc.jsonl").open("w") as stream:
                for c in ladder:
                    for i in range(c):
                        stream.write(json.dumps(dict(
                            concurrency=c, id=f"wave-{i}", seed=i, error=False, cut=False, prompt_token_ids=[9],
                            token_ids=tokens or [7] * 8192, completion_tokens=8192)) + "\n")
            (self.path / f"{cfg['tag']}_wave.conc_summary.json").write_text(json.dumps({"n_err": 0, "points": {
                str(c): dict(n_err=0, completion_tokens=8192 * c, whole_wave_tok_s=500.0 * c,
                             steady={"decode_tokens_per_second": 540.0 * c}) for c in ladder}}))
            return {"wave": 0}

        def run(cfg, startup, tokens=None):
            log = self.path / f"{cfg['tag']}.server.log"
            log.write_text(startup)
            self.runner["run27_public_benches"] = lambda c, port: benches(c, port, tokens=tokens)
            details = dict(points={}, problems=[])
            self.runner["run34_lossless"](cfg, f"run34_{cfg['tag']}", 8234, log, details)
            return details

        with self.assertRaisesRegex(ValueError, "BF16 startup audit"):
            run(ctrl, replay + fused)
        with self.assertRaisesRegex(ValueError, "BF16 startup audit"):
            run(light, replay + fused + drafter + "FI_WQ ready x\n")
        base = run(ctrl, replay)
        self.assertEqual(base["points"]["greedy_c1"]["run29b_arm"], "g_bf16_ctrl")
        self.assertAlmostEqual(base["points"]["greedy_c1"]["ratio_vs_run29b"], 540 / 545.71)
        result = run(light, replay + fused + drafter)
        self.assertEqual((result["parity"]["status"], result["problems"]), ("PASS", []))
        self.assertEqual(result["points"]["greedy_c32"]["run29b_steady_tok_s"], 5395.96)
        changed = [7] * 8192
        changed[100] = 8
        result = run(light, replay + fused + drafter, tokens=changed)
        self.assertEqual(result["parity"]["c1_first_mismatch_token_index"], 100)
        self.assertEqual(result["problems"], ["C=1 token parity FAIL"])

    def test_mixed_uses_run29b_windows_and_baselines(self):
        rates = self.runner["RUN34_MIXED_MTP3"]

        def bench(name, port, c, duration, **kwargs):
            return 0, dict(concurrency=c, n_err=0, n_done=c, aggregate_output_tok_s=rates[c] * 1.5)

        mixed = Mock(side_effect=bench)
        self.runner["mixed_conc_bench"] = mixed
        points, problems = {}, []
        self.runner["run34_mixed"]("run34_D2", 8234, points, problems)
        self.assertEqual(problems, [])
        self.assertEqual([call.args[2:] for call in mixed.call_args_list], [(64, 90), (128, 90), (256, 90)])
        self.assertTrue(all(call.kwargs == dict(fixed_window=True, timeout=150) for call in mixed.call_args_list))
        self.assertEqual(points["mixed_c256"]["ratio_vs_mtp3"], 1.5)

    def test_arm_skip_and_cleanup(self):
        server, slog = Mock(), Mock()
        serve = Mock(return_value=(server, slog, False))
        self.runner.update(serve=serve, killgroup=Mock())
        cfg = self.cfgs[0]
        arm = self.runner["run34_arm"]
        self.assertEqual(arm(cfg, Mock(), (), minimum=13, maximum=20)["status"], "FAIL")
        self.runner["killgroup"].assert_called_once_with(server)
        slog.close.assert_called_once()
        self.assertEqual(self.runner["ARM_RESERVE_S"], 0)
        self.runner["left"] = lambda: 15 * 60
        self.assertEqual(arm(cfg, Mock(), (), minimum=13, maximum=20)["status"], "SKIP")
        serve.assert_called_once()

    def test_order_gate_failure_and_mixed_parent(self):
        for gated, selected, disk_retry in ((True, "D1", False), (False, "D0", False), (True, "D1", True)):
            with self.subTest(gated=gated, disk_retry=disk_retry):
                order, served = [], {}

                def gate(patches, name, command, timeout, **kwargs):
                    order.append(name)
                    return gated

                def arm(cfg, scrape, keys, **kwargs):
                    tag = cfg["tag"]
                    order.append(tag)
                    served[tag] = cfg
                    ratio = 1.1 if tag == "D1" else 1.0
                    return dict(status="OK", points={key: {"ratio_vs_ninfer": ratio}
                                                     for key in self.runner["RUN34_NINFER"]})

                download = Mock(side_effect=[0, 75, 0, 0] if disk_retry else [0, 0])
                self.runner.update(download_local_model=download, drop_local_model=Mock(), run22_gate=gate,
                                   run31_k30_prepare=Mock(return_value=True), run34_arm=arm)
                self.runner["run34_execute"](self.cfgs)
                self.assertEqual(order, (["D0", "run34_gdn_replay", "run34_gdn_fused", "D1", "L_ctrl", "L", "D2"]
                                         if gated else ["D0", "run34_gdn_replay", "D2"]))
                self.assertEqual(download.call_count, 4 if disk_retry else 2 if gated else 1)
                mixed = served["D2"]
                self.assertEqual((mixed["parent"], mixed["maxlen"], mixed["seqs"], mixed["mbt"]),
                                 (selected, "1088", 512, 8192))
                self.assertEqual(mixed["env"], served[selected]["env"])
                self.assertEqual(mixed["extra"], served[selected]["extra"])
                if gated:
                    self.assertEqual(served["D1"]["env"]["FI_K30"], "1")
                    self.assertEqual(served["D1"]["env"]["FI_GDN_FUSED"], "1")


    def test_l_control_failure_does_not_block_d2(self):
        def arm(cfg, *args, **kwargs):
            if cfg["tag"] == "L_ctrl":
                return {"status": "FAIL"}
            return {"status": "OK", "points": {key: {"ratio_vs_ninfer": 1.0}
                                               for key in self.runner["RUN34_NINFER"]}}

        run_arm = Mock(side_effect=arm)
        self.runner.update(download_local_model=Mock(return_value=0), drop_local_model=Mock(),
                           run22_gate=Mock(return_value=True), run31_k30_prepare=Mock(return_value=True),
                           run34_arm=run_arm)
        self.runner["run34_execute"](self.cfgs)
        self.assertEqual([call.args[0]["tag"] for call in run_arm.call_args_list], ["D0", "D1", "L_ctrl", "D2"])
        self.assertTrue(any("RUN34 RESULT L SKIP" in call.args[0] for call in self.runner["log"].call_args_list))

    def test_short_budget_skips_all_arms(self):
        self.runner.update(left=lambda: 5 * 60, download_local_model=Mock(), run22_gate=Mock(), run34_arm=Mock())
        self.runner["run34_execute"](self.cfgs)
        for name in ("download_local_model", "run22_gate", "run34_arm"):
            self.runner[name].assert_not_called()
        results = [call.args[0].split()[:4] for call in self.runner["log"].call_args_list]
        for tag in ("D0", "D1", "L_ctrl", "L", "D2"):
            self.assertIn(["RUN34", "RESULT", tag, "SKIP"], results)


if __name__ == "__main__":
    if sys.argv[1:] == ["--compose"]:
        compose("run34")
    else:
        unittest.main()
