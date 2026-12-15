#!/usr/bin/env python3
"""Exercise the run37 launcher and benchmark scheduling on CPU."""

import ast
import gzip
from itertools import product
from pathlib import Path
import re
from statistics import mean
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets
from test_run35 import runner_namespace


def namespace():
    tree = ast.parse((VM / "smoke_vllm.py").read_text())
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name.startswith("run37_"))
        or (isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id.startswith("RUN37_") for t in node.targets))
    ]
    ns = runner_namespace()
    ns.update(re=re, mean=mean, subprocess=subprocess, PY="/content/fi/.venv/bin/python", local_model=None,
              run_path=Mock(return_value={"scrape": Mock(), "SPEC": ()}),
              run31_k30_prepare=Mock(return_value=True), download_local_model=Mock(return_value=0),
              run34_gdn_gates=Mock(return_value=True), drop_local_model=Mock())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<run37 CPU mock>", "exec"), ns)
    ns["PATCHED"] = set(ns["RUN37_PATCHES"].values()) | {ns["GDN_FUSED"]}
    return ns


def base_configs(ns):
    return ns["run35_configs"](dict(download=("repo", "rev"), model="/nvfp4"), {"attention_backend": "TRITON_ATTN"})


def rowmask_log(three=8.0, four=8.0, eight=-3.0):
    timings = [f"stock align pool36: kept={rows}/8 drafts={rows-1} experts=31->19 "
               f"baseline=50.00 us/layer masked={50-saved:.2f} us/layer saved={saved:.2f} us/layer"
               for rows, saved in ((3, three), (4, four), (8, eight))]
    parity = [f"{align}: torch.{dtype} replay parity passed: bitwise=50 (expert set unchanged) "
              "numeric=160 masked relL2 median=3.00e-04 max=5.00e-04; "
              "D0 draft-route relL2 median=1.00e-04 max=6.00e-04"
              for align, dtype in product(("stock align", "ALIGN1CTA"), ("int32", "int64"))]
    return "\n".join(timings + parity)


def overlap_log():
    return "\n".join(f"PASS GPU GDN overlap C={c} prefix={prefix} graph={graph} (28 rounds)"
                     for c, prefix, graph in product((1, 8, 32), (False, True), (False, True)))


class Run37Tests(unittest.TestCase):
    def test_launcher_contents(self):
        launcher = historical_launcher("run37").read_text()
        self.assertTrue(launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run37')\n"
                                           "os.environ.setdefault('FI_DEADLINE_MIN', '100')\n"))
        self.assertTrue(launcher.endswith((VM / "smoke_vllm.py").read_text()))
        assets = launcher_assets("run37")
        old_patches = {name for name in launcher_assets("run35") if name.startswith("patch_vllm_")}
        new_patches = {f"{name}.py" for name in namespace()["RUN37_PATCHES"].values()}
        self.assertEqual({name for name in assets if name.startswith("patch_vllm_")}, old_patches | new_patches)
        gate_scripts = {"test_moe_rowmask.py", "test_gdn_overlap_bits.py", "test_moe_align1cta.py",
                        "test_moe_align1cta_output.py", "test_gdn_replay_bits.py", "test_gdn_fused_bits.py"}
        for name in old_patches | new_patches | gate_scripts:
            self.assertEqual(assets[name], (VM / name).read_bytes())
        for name in ("basaltbench.py", "concbench.py", "fixtures/basalt_bench.json", "fixtures/ninfer_jsonl.json"):
            self.assertEqual(assets[name], (ROOT / "bench" / name).read_bytes())
        self.assertEqual(assets["fi_moe_align1cta.py"], (ROOT / "engine/kernels/fi_moe_align1cta.py").read_bytes())
        self.assertEqual(gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertFalse((VM / "READY_g4v37").exists())

    def test_gate_thresholds_and_exact_cases(self):
        ns = namespace()
        rowmask, overlap = ns["run37_rowmask_gate"], ns["run37_overlap_gate"]
        self.assertEqual(rowmask(rowmask_log())["saved_us_per_layer"], {3: 8.0, 4: 8.0, 8: -3.0})
        for bad in (rowmask_log(three=7.99), rowmask_log(four=7.99), rowmask_log(eight=-3.01),
                    rowmask_log().replace("pool36", "disjoint"), rowmask_log().replace("stock align", "ALIGN1CTA"),
                    rowmask_log().replace("3.00e-04", "3.01e-04"),
                    "\n".join(line for line in rowmask_log().splitlines()
                              if not line.startswith("stock align: torch.int64"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rowmask(bad)
        lines = overlap_log().splitlines()
        self.assertEqual(overlap(overlap_log()), {"pass_lines": 12})
        for bad in (lines[:-1], lines[:-1] + lines[:1], lines + lines[:1]):
            with self.assertRaises(ValueError):
                overlap("\n".join(bad))

        # ALIGN1CTA parity is information only: measured servers keep FI_MOE_ALIGN1CTA=0.
        align_only = rowmask_log().rsplit("\n", 1)[0]
        self.assertIn("ALIGN1CTA int32", rowmask(align_only)["median_rel_l2"])
        stock_only = "\n".join(line for line in rowmask_log().splitlines() if not line.startswith("ALIGN1CTA"))
        ns["run22_gate_log"] = Mock(side_effect=[(1, stock_only), (0, overlap_log())])
        self.assertEqual(ns["run37_gates"](), {"rowmask": True, "overlap": True})
        ns["run22_gate_log"] = Mock(side_effect=[(1, stock_only.rsplit("\n", 1)[0]), (1, overlap_log())])
        self.assertEqual(ns["run37_gates"](), {"rowmask": False, "overlap": False})
        ns["run22_gate_log"] = Mock(side_effect=[(0, rowmask_log()), (0, overlap_log())])
        self.assertEqual(ns["run37_gates"](), {"rowmask": True, "overlap": True})
        calls = ns["run22_gate_log"].call_args_list
        self.assertIn("test_moe_rowmask.py", calls[0].args[1])
        self.assertIn("test_gdn_overlap_bits.py", calls[1].args[1])

    def test_control_recipes_and_audits(self):
        ns = namespace()
        d0, ctrl, lossless = base_configs(ns)
        arms = ns["run37_configs"](d0, ctrl, lossless)
        self.assertEqual(arms["A0"]["env"], d0["env"])
        self.assertEqual(arms["A1"]["env"], d0["env"] | {"FI_DFL_ADAPT": "1", "FI_DFL_ADAPT_T": "0.25"})
        self.assertEqual(arms["A3"]["env"], arms["A1"]["env"] | {"FI_MOE_ROWMASK": "1"})
        self.assertEqual(arms["C1"]["env"], d0["env"] | {"FI_DFL_WIDTH_MS": "5.0,5.2,5.4,5.6,5.8,6.0,6.2,6.4",
                                                      "FI_DFL_WIDTH_FLOOR": "calib"})
        self.assertEqual(arms["C1"]["needs"], d0["needs"])
        self.assertEqual(arms["L_ctrl"], ctrl)
        self.assertEqual(arms["L"], lossless)
        self.assertEqual(arms["L+OV"]["env"], lossless["env"] | {"FI_GDN_OVERLAP": "1"})
        self.assertEqual(arms["L+OV"]["needs"], [*lossless["needs"], "patch_vllm_gdn_overlap"])
        ns["run32_audit"] = Mock(return_value={"ok": True})
        bf16 = "FI_GDN_REPLAY enabled:\nFI_GDN_FUSED enabled:\nFI_DFL_WIDTH captured target graphs\n"
        adapt, rowmask, overlap = "FI_DFL_ADAPT stats rounds=200", "FI_MOE_ROWMASK active", "FI_GDN_OVERLAP enabled"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "server.log")
            for arm, good, bad in (
                ("A1", adapt, ["FI_DFL_ADAPT initialized", f"{adapt}\n{rowmask}"]),
                ("A3", f"{adapt}\n{rowmask}", [adapt, rowmask]),
                ("A0", "", [adapt, rowmask]),
                ("L+OV", bf16 + overlap, [bf16, bf16 + overlap + "\nFI_GDN_OVERLAP disabled during graph"]),
                ("L", bf16, [bf16 + overlap]),
            ):
                path.write_text(good)
                ns["run37_audit"](arms[arm], path)
                for text in bad:
                    with self.subTest(arm=arm, text=text), self.assertRaises(ValueError):
                        path.write_text(text)
                        ns["run37_audit"](arms[arm], path)

    def test_pair_order_and_branch_budget(self):
        for remaining, rowmask, overlap, turns in (
            (35 * 60, True, True, "A0 A1 A3 C1 C1 A3 A1 A0 L_ctrl L L+OV L+OV L"),
            (35 * 60 - 1, False, True, "A0 A1 C1 C1 A1 A0"),
            (35 * 60, True, False, "A0 A1 A3 C1 C1 A3 A1 A0 L_ctrl L L"),
        ):
            with self.subTest(remaining=remaining, rowmask=rowmask, overlap=overlap), tempfile.TemporaryDirectory() as tmp:
                ns = namespace()
                ns.update(RUN=tmp, left=Mock(return_value=remaining),
                          run37_gates=Mock(return_value=dict(rowmask=rowmask, overlap=overlap)),
                          run37_arm=Mock(return_value=dict(status="OK", points={})),
                          run37_decisions=Mock(return_value={}))
                ns["run37_execute"](base_configs(ns))
                calls = ns["run37_arm"].call_args_list
                self.assertEqual([call.args[0]["tag"] for call in calls], turns.split())
                self.assertEqual([call.args[1] for call in calls if call.args[0]["tag"] == "A0"], [1, 2])
                self.assertEqual(ns["download_local_model"].call_count, 2 if remaining >= 35 * 60 else 1)
                self.assertTrue(Path(tmp, "run37_comparison.json").is_file())

    def test_skip_repeat_after_audit_failure_and_lossless_after_bad_control(self):
        ns = namespace()
        arms = ns["run37_configs"](*base_configs(ns))
        arm = ns["run37_arm"] = Mock(side_effect=lambda cfg, *_a, **_kw:
                                     {"status": "FAIL", "audit_failed": True}
                                     if cfg["tag"] in ("A1", "L_ctrl") else {"status": "OK"})
        nv = ns["run37_run_matrix"](ns["RUN37_NVFP4_ORDER"], arms, Mock(), (), {})
        self.assertEqual([r["status"] for r in nv["A1"]], ["FAIL", "SKIP"])
        self.assertEqual([r["status"] for r in nv["A3"]], ["OK", "OK"])
        arm.reset_mock()
        bf = ns["run37_run_matrix"](ns["RUN37_BF16_ORDER"], arms, Mock(), (), {})
        self.assertEqual([call.args[0]["tag"] for call in arm.call_args_list], ["L_ctrl"])
        self.assertTrue(all(r["status"] == "SKIP" for tag in ("L", "L+OV") for r in bf[tag]))

    def test_arm_workloads_and_failed_audit(self):
        ns = namespace()
        arms = ns["run37_configs"](*base_configs(ns))
        proc, slog = Mock(), Mock()
        ns["PATCHED"].update(p for cfg in arms.values() for p in cfg["needs"])
        ns.update(serve=Mock(return_value=(proc, slog, True)), server_extra=Mock(return_value=[]),
                  run31_wave_command=Mock(return_value="bench"), sh=Mock(return_value=0),
                  run37_audit=Mock(return_value={}), run37_basalt=Mock(return_value={}),
                  run32_wave=Mock(return_value={"valid": True}), run32_kl=Mock(return_value={}),
                  killgroup=Mock(), run29b_wave_parity=Mock(return_value={"status": "PASS"}))
        with tempfile.TemporaryDirectory() as tmp:
            slog.name = str(Path(tmp, "server.log"))
            Path(slog.name).write_text("FI_DFL_ADAPT stats rounds=200\n")
            for tag, attempt, ladder, kl in (
                ("A0", 1, (1, 8, 32), False), ("A0", 2, (1, 8), False),
                ("A3", 1, (1, 8, 32), True), ("A3", 2, (1, 8), False),
                ("C1", 1, (1, 8), True), ("C1", 2, (1, 8), False), ("L+OV", 1, (1, 8, 32), False),
            ):
                with self.subTest(tag=tag, attempt=attempt):
                    for key in ("run32_wave", "run32_kl", "run37_basalt", "run29b_wave_parity"):
                        ns[key].reset_mock()
                    result = ns["run37_arm"](arms[tag], attempt, Mock(), (), reserve=0)
                    self.assertEqual(result["status"], "OK")
                    self.assertEqual([call.args[3] for call in ns["run32_wave"].call_args_list], list(ladder))
                    self.assertTrue(all(call.args[4] == 0 for call in ns["run32_wave"].call_args_list))
                    self.assertEqual(ns["run32_kl"].call_count, int(kl))
                    self.assertEqual(ns["run37_basalt"].call_count, int(tag != "L+OV"))
                    if tag == "L+OV":
                        ns["run29b_wave_parity"].assert_called_once_with(
                            "run37_L_ctrl_1", "run37_L+OV_1", compare_c32=False, wave_suffix="_greedy_c1")
            ns["run37_audit"].side_effect = ValueError("missing stats")
            ns["run32_wave"].reset_mock()
            result = ns["run37_arm"](arms["A1"], 1, Mock(), (), reserve=0)
            self.assertEqual(result["status"], "FAIL")
            self.assertTrue(result["audit_failed"])
            ns["run32_wave"].assert_not_called()
            self.assertEqual(ns["ARM_RESERVE_S"], 0)

    def test_paired_means_seed_sd_and_single_c32(self):
        ns = namespace()

        def point(rate, *, sd=4, c32=False):
            data = {"greedy_c1": {"steady_tok_s": rate},
                    "basalt": {"seed_spread": {"conv": {"mean": rate, "stdev": sd}},
                               "fixtures": {"struct": {"decode_tok_s": rate}}}}
            if c32:
                data["greedy_c32"] = {"steady_tok_s": 10 * rate}
            return dict(status="OK", points=data)

        scores = ns["run37_compare"](
            {"A0": [point(99, c32=True), point(101)], "A3": [point(103, c32=True), point(105)],
             "A1": [point(103), point(107)], "C1": [point(115), {"status": "FAIL"}]}, "A0")
        conv = scores["A3"]["conv"]
        self.assertEqual((conv["mean"], conv["pct_vs_control_mean"], conv["control_spread"], conv["seed_sd"]),
                         (104, 4, 2, 4))
        self.assertEqual(conv["noise_flag"], "WITHIN-NOISE")
        self.assertIsNone(scores["A3"]["greedy_c1"]["noise_flag"])
        self.assertIsNone(scores["A1"]["conv"]["noise_flag"])
        self.assertEqual(scores["A3"]["greedy_c32"]["expected"], 1)
        self.assertAlmostEqual(scores["A3"]["greedy_c32"]["pct_vs_control_mean"], 400 / 99)
        self.assertEqual(scores["A3"]["greedy_c32"]["noise_flag"], "UNAVAILABLE")
        self.assertEqual(scores["C1"]["conv"], dict(runs=[115], n=1, expected=2))


    def test_a3_go_rule_and_overlap_decision(self):
        ns = namespace()
        scores = {"A3": {key: dict(pct_vs_control_mean=4, noise_flag=None)
                         for key in ("conv", "prose", "struct", "greedy_c8", "greedy_c32")}}

        def run(ms, quality=None):
            spread = {key: dict(mean_ms_per_round=ms) for key in ("conv", "prose")}
            return dict(status="OK", points=dict(basalt=dict(seed_spread=spread)), quality=quality or {})

        nv = {"A1": [run(6.2), run(6.4)], "A3": [run(5.9, {"mean_kl_nats": 0.0841}), run(5.9)]}
        bf = {"L+OV": {"greedy_c32": dict(pct_vs_control_mean=1, noise_flag="WITHIN-NOISE")}}
        verdict = ns["run37_decisions"](nv, scores, bf)
        self.assertEqual(verdict["A3"]["status"], "GO")
        self.assertEqual(verdict["L+OV"]["status"], "NO-GO")
        # A third same-recipe KL sample can exceed both archived D0 values by noise alone.
        nv["A3"][0]["quality"]["mean_kl_nats"] = 0.0845
        self.assertEqual(ns["run37_decisions"](nv, scores, bf)["A3"]["status"], "GO")
        nv["A3"][0]["quality"]["mean_kl_nats"] = 0.0852
        self.assertEqual(ns["run37_decisions"](nv, scores, bf)["A3"]["status"], "NO-GO")
        nv["A3"][0]["quality"]["mean_kl_nats"] = 0.0841
        scores["A3"]["conv"]["noise_flag"] = "WITHIN-NOISE"
        self.assertEqual(ns["run37_decisions"](nv, scores, bf)["A3"]["status"], "NO-GO")
        scores["A3"]["conv"]["noise_flag"] = None
        scores["A3"].pop("greedy_c32")
        self.assertEqual(ns["run37_decisions"](nv, scores, bf)["A3"]["status"], "INCOMPLETE")


if __name__ == "__main__":
    unittest.main()
