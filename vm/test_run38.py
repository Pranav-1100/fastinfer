#!/usr/bin/env python3
"""CPU-only checks for the run38 launcher and benchmark schedule."""

import ast
import gzip
import json
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, call

from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets
from test_run37 import base_configs, namespace as run37_namespace, overlap_log


def namespace(tmp):
    ns = run37_namespace()
    names = {"RUN33_TRACES", "RUN34_LADDER", "RUN36_LADDER", "RUN36_PATCHES"}
    helpers = {"run32_audit", "run36_config", "run36_drafter_audit"}
    tree = ast.parse((VM / "smoke_vllm.py").read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (node.name.startswith("run38_") or node.name in helpers):
            nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = node.targets[0]
            targets = targets.elts if isinstance(targets, ast.Tuple) else [targets]
            if any(isinstance(t, ast.Name) and (t.id.startswith("RUN38_") or t.id in names) for t in targets):
                nodes.append(node)
    ns.update(RUN=str(tmp), stdev=stdev, PLAN="run38")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<run38 CPU mock>", "exec"), ns)
    ns["PATCHED"].update(patch for _, patch in ns["RUN36_PATCHES"].values())
    return ns


class Run38Tests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ns = namespace(self.tmp)
        self.base = base_configs(self.ns)
        self.configs = self.ns["run38_configs"](*self.base)

    def test_launcher_assets(self):
        launcher = historical_launcher("run38").read_text()
        self.assertTrue(launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run38')\n"
                                            "os.environ.setdefault('FI_DEADLINE_MIN', '100')\n"))
        self.assertTrue(launcher.endswith((VM / "smoke_vllm.py").read_text()))
        assets = launcher_assets("run38")
        old = launcher_assets("run36")
        patches = {name for name in old if name.startswith("patch_vllm_")} | {"patch_vllm_gdn_overlap.py"}
        self.assertEqual({name for name in assets if name.startswith("patch_vllm_")}, patches)
        gates = {name for name in old if name.startswith("test_")} | {"test_gdn_overlap_bits.py"}
        for name in patches | gates:
            self.assertEqual(assets[name], (VM / name).read_bytes(), name)
        for name in ("fixtures/basalt_bench.json", "fixtures/ninfer_jsonl.json", "basaltbench.py"):
            self.assertEqual(assets[name], (ROOT / "bench" / name).read_bytes())
        for name in old:
            if name.startswith("routes/"):
                self.assertEqual(gzip.decompress(assets[name]), gzip.decompress(old[name]))
        self.assertEqual(gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertFalse((VM / "READY_g4v38").exists())

    def test_recipes_and_order(self):
        ns, cfg = self.ns, self.configs
        d0, ctrl, lossless = self.base
        self.assertEqual(ns["RUN38_NVFP4_ORDER"], ("B0", "N1", "N1", "B0"))
        self.assertEqual(ns["RUN38_BF16_ORDER"], ("L_ctrl", "L+OVs", "L", "L+OVs", "L_ctrl"))
        self.assertEqual(cfg["B0"], ns["run36_config"](d0, "B0"))
        self.assertEqual(cfg["N1"]["env"], cfg["B0"]["env"] | {
            "FI_HC_TRITON120": "1", "FI_MOE_ALIGN1CTA": "1",
            "FI_DFL_WIDTH_MS": ns["RUN37_WIDTH_MS"], "FI_DFL_WIDTH_FLOOR": "calib"})
        self.assertEqual(cfg["X1"]["env"], cfg["N1"]["env"] | {"FI_DFL_CTXKV": "1"})
        self.assertEqual(cfg["X1"]["spec"], cfg["B0"]["spec"])
        self.assertEqual(cfg["L_ctrl"], ctrl)
        self.assertEqual(cfg["L"], lossless)
        self.assertEqual(cfg["L+OVs"]["env"], lossless["env"] | {
            "FI_GDN_OVERLAP": "1", "FI_GDN_OVERLAP_MAX_REQS": "4"})

    def test_deadline_is_capped_at_100_minutes(self):
        tree = ast.parse((VM / "smoke_vllm.py").read_text())
        start = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign) and n.targets[0].id == "T_START")
        stop = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign) and n.targets[0].id == "FI")
        deadline = compile(ast.Module(body=tree.body[start:stop], type_ignores=[]), "<deadline>", "exec")
        for requested, expected in (("118", 6000), ("100", 6000), ("80", 4800)):
            ns = dict(time=SimpleNamespace(time=lambda: 0),
                      os=SimpleNamespace(environ={"FI_PLAN": "run38", "FI_DEADLINE_MIN": requested}))
            exec(deadline, ns)
            self.assertTrue(ns["PUBLIC_PLANS"] and ns["TIMED_PLAN"])
            self.assertEqual(ns["DEADLINE_S"], expected)

    def test_gate_order_failure_and_logs(self):
        ns = self.ns
        ns["run22_gate_log"] = gate = Mock(side_effect=[(1, "ctxkv traceback"), (0, overlap_log()),
                                                       (0, ""), (0, "")])
        results = ns["run38_gates"]()
        self.assertEqual([args[0] for args, _ in gate.call_args_list],
                         ["run38_ctxkv_gate", "run38_overlap_gate", "run38_hc_gate", "run38_moealign_gate"])
        self.assertIn("-u test_dflash_ctxkv.py", gate.call_args_list[0].args[1])
        self.assertEqual(results["CTXKV"]["status"], "FAIL")
        self.assertEqual(results["CTXKV"]["log"], "run38_ctxkv_gate.log")
        self.assertEqual(results["overlap"]["pass_lines"], 12)
        ns["left"].return_value = 0
        gate.reset_mock()
        self.assertTrue(all(g["status"] == "SKIP" for g in ns["run38_gates"]().values()))
        gate.assert_not_called()

    def test_audits_and_adapt_fix(self):
        ns, cfg = self.ns, self.configs
        audit = ns["run38_audit"]
        path = self.tmp / "server.log"
        common = (
            "MarlinExperts [w=nvfp4, a=none]\nFI_DFL_BODY=fp8 quantized\nFI_DFL_VOCAB active: base=65536\n"
            + "\n".join(f"| CutlassFp8LinearKernel | {name}" for name in
                        ("a.linear_attn.b", "a.self_attn.b", "a.shared_expert.b", "language_model.lm_head"))
        )
        width_graph = "\nFI_DFL_WIDTH captured target graphs\n"
        path.write_text(common + width_graph)
        audit(cfg["B0"], path)
        markers = ["FI_HC_TRITON120 dispatched", "FI_MOE_ALIGN1CTA dispatched",
                   "FI_DFL_WIDTH cost table floor=calib round_ms=[5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4]"]
        path.write_text(common + width_graph + "\n".join(markers))
        audit(cfg["N1"], path)
        for absent in markers:
            path.write_text(common + width_graph + "\n".join(m for m in markers if m != absent))
            with self.subTest(absent=absent), self.assertRaises(ValueError):
                audit(cfg["N1"], path)
        ctxkv = [
            "FLASHINFER [kv_cache=auto] | model.layers.[0-4].self_attn.attn",
            "Using BLNHC KV cache layout", "Capturing dflash2 CUDA graphs (FULL)",
            "FI_DFL_CTXKV fused qknorm_rope_kv_insert layers=5/5 context_writer=True",
        ]
        full = common + width_graph + "\n".join(markers + ctxkv)
        path.write_text(full)
        self.assertTrue(audit(cfg["X1"], path)["drafter"]["ctxkv_context_writer"])
        for missing in ctxkv:
            path.write_text(full.replace(missing, ""))
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                audit(cfg["X1"], path)
        ov = width_graph + "FI_GDN_REPLAY enabled:\nFI_GDN_FUSED enabled:\nFI_GDN_OVERLAP enabled\n"
        path.write_text(ov + "FI_GDN_OVERLAP max_reqs=4\n")
        audit(cfg["L+OVs"], path)
        for suffix in ("", "FI_GDN_OVERLAP max_reqs=40\n",
                       "FI_GDN_OVERLAP max_reqs=4\nFI_GDN_OVERLAP disabled\n"):
            path.write_text(ov + suffix)
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                audit(cfg["L+OVs"], path)
        adapt = dict(cfg["B0"], env=cfg["B0"]["env"] | {"FI_DFL_ADAPT": "1"})
        path.write_text(common + "\nFI_DFL_ADAPT enabled\nFI_DFL_ADAPT stats")
        ns["run37_audit"](adapt, path)
        with self.assertRaisesRegex(ValueError, "captured target graphs"):
            ns["run32_audit"](cfg["B0"], path)

    def test_wave_timing(self):
        ns = self.ns
        ns["run32_wave"] = wave = Mock(return_value=dict(valid=True, steady_tok_s=1000, accept_len=5))
        for c in (8, 16, 32):
            self.assertEqual(ns["run38_wave"]("N1_1", 8238, c, None, ())["ms_per_round"], 5 * c)
            wave.assert_called_with("N1_1", 8238, "greedy", c, 0, None, (), plan="run38")
        wave.return_value = dict(valid=True, steady_tok_s=1000, accept_len=5)
        self.assertFalse(ns["run38_wave"]("B0_1", 8238, 1, None, ())["valid"])
        wave.return_value = dict(valid=True, steady_tok_s=1000, accept_len=5, ms_per_round=6.65)
        self.assertEqual(ns["run38_wave"]("B0_1", 8238, 1, None, ())["ms_per_round"], 6.65)

    def test_arm_measurements_parity_and_budget(self):
        ns = self.ns
        ns["PATCHED"].update(patch for cfg in self.configs.values() for patch in cfg["needs"])
        slog = self.tmp / "server.log"
        slog.touch()
        ns.update(serve=Mock(return_value=(Mock(), Mock(**{"name": str(slog)}), True)),
                  killgroup=Mock(), server_extra=Mock(), run31_wave_command=Mock(), sh=Mock(return_value=0),
                  run38_audit=Mock(return_value={}), run37_basalt=Mock(return_value={}),
                  run38_wave=Mock(return_value={"valid": True}), run32_kl=Mock(return_value={}),
                  run29b_wave_parity=Mock(return_value={"status": "PASS"}))
        for tag, attempt in (("B0", 1), ("N1", 1), ("N1", 2), ("B0", 2), ("X1", 1)):
            with self.subTest(tag=tag, attempt=attempt):
                ns["run38_wave"].reset_mock()
                points = ns["run38_arm"](self.configs[tag], attempt, None, ())["points"]
                self.assertEqual(list(points), ["greedy_c1", "greedy_c8", "greedy_c16", "greedy_c32", "basalt"])
                self.assertEqual([args[2] for args, _ in ns["run38_wave"].call_args_list], [1, 8, 16, 32])
        self.assertEqual([args[0] for args, _ in ns["run32_kl"].call_args_list], ["B0_1", "N1_1", "B0_2"])
        for tag, attempt in (("L_ctrl", 1), ("L+OVs", 1), ("L", 1), ("L+OVs", 2), ("L_ctrl", 2)):
            points = ns["run38_arm"](self.configs[tag], attempt, None, ())["points"]
            self.assertEqual(list(points), ["greedy_c1", "greedy_c8", "greedy_c32"])
        self.assertEqual(ns["run29b_wave_parity"].call_args_list, [
            call("run38_L_ctrl_1", f"run38_{tag}_{attempt}", compare_c32=False, wave_suffix="_greedy_c1")
            for tag, attempt in (("L+OVs", 1), ("L", 1), ("L+OVs", 2), ("L_ctrl", 2))])
        ns["left"].return_value = (3 + 5 + 5) * 60 - 1
        ns["serve"].reset_mock()
        self.assertEqual(ns["run38_arm"](self.configs["B0"], 1, None, (), reserve=5)["status"], "SKIP")
        ns["serve"].assert_not_called()

    def test_entry_thresholds_and_gate_skips(self):
        ns = self.ns
        for minutes, ctxkv, overlap, x1, bf16 in (
            (45, True, True, True, True), (44, True, True, False, True),
            (40, False, True, False, True), (39, False, True, False, False),
            (45, False, False, False, True),
        ):
            with self.subTest(minutes=minutes, ctxkv=ctxkv, overlap=overlap):
                ns["left"].return_value = minutes * 60
                ns["run38_gates"] = Mock(return_value={
                    "CTXKV": {"status": "PASS" if ctxkv else "FAIL"},
                    "overlap": {"status": "PASS" if overlap else "FAIL"},
                    "HC": {"status": "PASS"}, "MOEALIGN": {"status": "PASS"}})
                ns["run38_arm"] = arm = Mock(return_value={"status": "OK"})
                ns["run38_execute"](self.base)
                observed = [(args[0]["tag"], args[1]) for args, _ in arm.call_args_list]
                expected = [("B0", 1), ("N1", 1), ("N1", 2), ("B0", 2)]
                if x1:
                    expected.append(("X1", 1))
                if bf16:
                    expected += ([("L_ctrl", 1), ("L+OVs", 1), ("L", 1), ("L+OVs", 2), ("L_ctrl", 2)]
                                 if overlap else [("L_ctrl", 1), ("L", 1), ("L_ctrl", 2)])
                self.assertEqual(observed, expected)
                report = json.loads((self.tmp / "run38_comparison.json").read_text())
                self.assertEqual(report["attempts"]["nvfp4"]["X1"][0]["status"], "OK" if x1 else "SKIP")

    def test_closing_control_survives_candidate_audit_failure(self):
        ns = self.ns
        ns["run38_arm"] = arm = Mock(side_effect=[
            {"status": "OK"}, {"status": "FAIL", "audit_failed": True}, {"status": "OK"}])
        matrix = ns["run38_run_matrix"](ns["RUN38_NVFP4_ORDER"], self.configs, None, (), {})
        self.assertEqual(matrix["N1"][1]["status"], "SKIP")
        self.assertEqual([(args[0]["tag"], args[1]) for args, _ in arm.call_args_list],
                         [("B0", 1), ("N1", 1), ("B0", 2)])
        ns["run38_arm"] = arm = Mock(return_value={"status": "FAIL"})
        matrix = ns["run38_run_matrix"](ns["RUN38_BF16_ORDER"], self.configs, None, (), {})
        self.assertEqual(matrix["L_ctrl"][1]["status"], "SKIP")
        self.assertEqual(matrix["L"][0]["status"], "SKIP")
        arm.assert_called_once()

    def test_noise_uses_two_controls_and_seed_sd_is_reported(self):
        def measure(rate, ms, kl=None):
            spread = dict(mean=rate, stdev=17, mean_ms_per_round=ms,
                          ms_per_round_by_seed={"0": ms - 1, "1": ms, "2": ms + 1})
            points = dict(greedy_c8=dict(valid=True, steady_tok_s=rate, whole_tok_s=rate, ms_per_round=ms, accept_len=7),
                          basalt=dict(seed_spread={"conv": spread},
                                      fixtures={"struct": {"decode_tok_s": rate, "ms_per_round": ms}}))
            result = dict(status="OK", audit={}, points=points)
            if kl is not None:
                result["quality"] = dict(mean_kl_nats=kl, top1_agreement_pct=92)
            return result

        compare = self.ns["run38_compare"]
        results = {"B0": [measure(100, 8, 0.08), measure(110, 10, 0.09)],
                   "N1": [measure(116, 10, 0.084), measure(124, 11)]}
        points = compare(results, "B0", "N1", 2)
        conv = points["conv"]
        self.assertEqual(conv["control_runs"][0]["tok_s_seed_sd"], 17)
        self.assertEqual(conv["candidate_runs"][0]["ms_per_round_seed_sd"], 1)
        self.assertEqual(conv["metrics"]["tok_s"]["candidate_mean"], 120)
        self.assertEqual(conv["metrics"]["tok_s"]["control_spread"], 10)
        self.assertEqual(conv["metrics"]["tok_s"]["noise_flag"], "ABOVE-NOISE")
        # VERIFY_run38: +1.5 ms against a 2 ms B0-B0 spread is noise, not a loss.
        self.assertEqual(conv["metrics"]["ms_per_round"]["noise_flag"], "WITHIN-NOISE")
        self.assertEqual(points["quality"]["metrics"]["mean_kl_nats"]["noise_flag"], "WITHIN-NOISE")
        slower = compare(results | {"N1": [measure(116, 12, 0.1), measure(124, 13)]}, "B0", "N1", 2)
        self.assertEqual(slower["conv"]["metrics"]["ms_per_round"]["noise_flag"], "NEGATIVE")
        self.assertEqual(slower["quality"]["metrics"]["mean_kl_nats"]["noise_flag"], "NEGATIVE")
        self.assertEqual(slower["conv"]["metrics"]["tok_s"]["noise_flag"], "ABOVE-NOISE")
        self.assertEqual(compare(results | {"N1": results["N1"][:1]}, "B0", "N1", 2)["conv"]["status"],
                         "INCOMPLETE")

    def test_closing_control_parity_mismatch_keeps_its_speed(self):
        def bf16(rate, parity=None):
            point = dict(valid=True, steady_tok_s=rate, whole_tok_s=rate, ms_per_round=1000 / rate, accept_len=7)
            result = dict(status="OK", audit={}, points={f"greedy_c{c}": dict(point) for c in (1, 8, 32)})
            if parity:
                result["parity"] = dict(status=parity)
            return result

        compare = self.ns["run38_compare"]
        results = {"L_ctrl": [bf16(540), bf16(536, "FAIL")], "L": [bf16(538, "PASS")],
                   "L+OVs": [bf16(550, "PASS"), bf16(551, "FAIL")]}
        self.assertEqual(compare(results, "L_ctrl", "L", 1)["greedy_c1"]["status"], "OK")
        # A candidate whose lossless parity failed is still excluded.
        self.assertEqual(compare(results, "L_ctrl", "L+OVs", 2)["greedy_c1"]["status"], "INCOMPLETE")


if __name__ == "__main__":
    main()
