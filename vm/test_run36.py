#!/usr/bin/env python3
"""CPU-only checks for run36 orchestration and embedded inputs."""

import ast
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets
from test_run35 import FIXTURE, basaltbench, runner_namespace


def run36_namespace():
    source = ast.parse((VM / "smoke_vllm.py").read_text())
    body = [
        node for node in source.body
        if (isinstance(node, ast.FunctionDef) and node.name.startswith("run36_"))
        or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
            and (t.id.startswith("RUN36_") or t.id == "RUN33_TRACES") for t in node.targets))
    ]
    ns = runner_namespace()
    ns.update(PY="/content/fi/.venv/bin/python", re=re, subprocess=subprocess,
              run_path=Mock(return_value={"scrape": Mock(), "SPEC": ()}),
              download_local_model=Mock(return_value=0), run31_k30_prepare=Mock(return_value=True),
              run34_gdn_gates=Mock(return_value=True), drop_local_model=Mock())
    exec(compile(ast.Module(body=body, type_ignores=[]), "<run36 CPU mock>", "exec"), ns)
    ns["PATCHED"] = {patch for _, patch in ns["RUN36_PATCHES"].values()}
    return ns


def configs(ns):
    base = dict(download=("repo", "rev"), model="/nvfp4")
    return ns["run35_configs"](base, {"attention_backend": "TRITON_ATTN"})


class Run36Tests(unittest.TestCase):
    def test_launcher_contents(self):
        launcher = historical_launcher("run36").read_text()
        self.assertTrue(launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run36')\n"
                                            "os.environ.setdefault('FI_DEADLINE_MIN', '100')\n"))
        self.assertTrue(launcher.endswith((VM / "smoke_vllm.py").read_text()))
        assets = launcher_assets("run36")
        old_patches = {name for name in launcher_assets("run35") if name.startswith("patch_vllm_")}
        new_patches = {f"{name}.py" for _, name in run36_namespace()["RUN36_PATCHES"].values()}
        self.assertEqual({name for name in assets if name.startswith("patch_vllm_")}, old_patches | new_patches)
        for name in new_patches | {"test_hc_triton120.py", "test_moe_align1cta.py",
                                   "test_moe_align1cta_output.py", "test_dflash_ctxkv.py"}:
            self.assertEqual(assets[name], (VM / name).read_bytes())
        kernel = ROOT / "engine/kernels/fi_moe_align1cta.py"
        self.assertEqual(assets[kernel.name], kernel.read_bytes())
        for name in run36_namespace()["RUN33_TRACES"]:
            self.assertEqual(gzip.decompress(assets[f"routes/{name}.gz"]),
                             (ROOT / "out/run31_g4/runs" / name).read_bytes())
        self.assertEqual(gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]),
                         (ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes())
        self.assertFalse((VM / "READY_g4v36").exists())

    def test_kernel_gates_order_and_failure(self):
        ns = run36_namespace()
        ns["PATCHED"].remove("patch_vllm_hc_triton120")
        gate_log = ns["run22_gate_log"] = Mock(side_effect=[(0, ""), (1, "")])
        self.assertEqual(ns["run36_kernel_gates"](), {"MOEALIGN": True, "CTXKV": False, "HC": False})
        moe, ctx = gate_log.call_args_list
        self.assertIn("test_moe_align1cta_output.py --trace", moe.args[1])
        self.assertIn("run31_best_combo.routes.jsonl", moe.args[1])
        self.assertIn("run31_d_gdn_fused.routes.jsonl", moe.args[1])
        self.assertIn("&& /content/fi/.venv/bin/python test_moe_align1cta.py", moe.args[1])
        self.assertIn("test_dflash_ctxkv.py", ctx.args[1])
        self.assertTrue(all(call.args[2] > 0 and call.kwargs["reserve_seconds"] > 0 for call in (moe, ctx)))

    def test_engine_audit_requires_draft_backend_layout_and_full_graph(self):
        audit = run36_namespace()["run36_drafter_audit"]
        table = "attention | 5 | FLASHINFER [kv_cache=fp8] | model.layers.[0-4].self_attn.attn"
        layout = "Using BLNHC KV cache layout."
        graph = "Capturing dflash2 CUDA graphs (FULL)"
        self.assertTrue(audit("\n".join((table, layout, graph)))["drafter_flashinfer"])
        self.assertTrue(audit("\n".join((table.replace("fp8", "bfloat16"), layout, graph)))["drafter_flashinfer"])
        for bad in ((layout, graph), (table, graph), (table, layout), (table, layout, graph, "running the draft eagerly"),
                    (table.replace("model.layers.[0-4]", "target.layers.[0-39]"), layout, graph)):
            with self.subTest(lines=bad), self.assertRaises(ValueError):
                audit("\n".join(bad))
        with self.assertRaises(ValueError):
            audit("\n".join((table, layout, graph, "FlashInfer kernels are disabled: flashinfer-cubin ...")))
        # CTXKV arms must also prove the fused QK-norm/RoPE/KV insert is live on every draft layer.
        fused = "FI_DFL_CTXKV fused qknorm_rope_kv_insert layers=5/5 context_writer=True"
        checks = audit("\n".join((table, layout, graph, fused)), ctxkv=True)
        self.assertEqual((checks["ctxkv_layers"], checks["ctxkv_context_writer"]), (["5/5"], True))
        for bad in ((table, layout, graph), (table, layout, graph, fused.replace("5/5", "0/5"))):
            with self.subTest(ctxkv=bad), self.assertRaises(ValueError):
                audit("\n".join(bad), ctxkv=True)

    def test_matrix_and_bf16_order(self):
        ns = run36_namespace()
        ns["run36_kernel_gates"] = Mock(return_value=dict(HC=True, MOEALIGN=True, CTXKV=True))
        arm = ns["run36_arm"] = Mock(side_effect=lambda cfg, *_args, **_kw: {
            "status": "PASS" if cfg.get("smoke") else "OK"})
        ns["run36_compare"] = Mock()
        ns["run36_execute"](configs(ns))
        calls = {call.args[0]["tag"]: call for call in arm.call_args_list}
        self.assertEqual(list(calls), ["ctxkv_engine", "D0", "D0+HC", "D0+MOEALIGN", "D0+CTXKV", "D0+FLASHINFER",
                                       "D0+ALL", "D0_end", "L_ctrl", "L", "L+MOEALIGN+CTXKV"])
        recipe = {tag: call.args[0] for tag, call in calls.items()}
        self.assertEqual(recipe["D0"]["env"], recipe["D0_end"]["env"])
        self.assertEqual(recipe["ctxkv_engine"]["spec"]["attention_backend"], "TRITON_ATTN")
        ctx, flash = recipe["D0+CTXKV"], recipe["D0+FLASHINFER"]
        self.assertEqual(ctx["spec"], flash["spec"])
        self.assertEqual(ctx["spec"]["attention_backend"], "FLASHINFER")
        self.assertEqual({k for k in ctx["env"] if ctx["env"][k] != flash["env"][k]}, {"FI_DFL_CTXKV"})
        self.assertEqual(calls["D0+CTXKV"].kwargs["reserve"], 12)
        self.assertEqual(recipe["D0+ALL"]["overlays"], ("HC", "MOEALIGN", "CTXKV"))
        self.assertEqual(recipe["L+MOEALIGN+CTXKV"]["env"]["FI_HC_TRITON120"], "0")
        self.assertEqual([tag for tag, cfg in recipe.items() if cfg.get("quality")], ["D0+HC", "D0+ALL"])
        self.assertEqual([tag for tag, cfg in recipe.items() if cfg.get("basalt")],
                         ["D0", "D0+ALL", "D0_end", "L_ctrl", "L", "L+MOEALIGN+CTXKV"])

    def test_failed_engine_and_patch_skip_their_arms_and_bf16_drops_first(self):
        ns = run36_namespace()
        ns["left"] = Mock(return_value=30 * 60)
        ns["run36_kernel_gates"] = Mock(return_value=dict(HC=True, MOEALIGN=False, CTXKV=True))
        arm = ns["run36_arm"] = Mock(side_effect=lambda cfg, *_args, **_kw: {
            "status": "FAIL" if cfg.get("smoke") else "OK"})
        compare = ns["run36_compare"] = Mock()
        ns["run36_execute"](configs(ns))
        actual = [call.args[0] for call in arm.call_args_list]
        self.assertEqual([cfg["tag"] for cfg in actual], ["ctxkv_engine", "D0", "D0+HC", "D0+ALL", "D0_end"])
        self.assertEqual(actual[-2]["overlays"], ("HC",))
        for tag in ("D0+MOEALIGN", "D0+CTXKV", "D0+FLASHINFER"):
            self.assertEqual(compare.call_args.args[0][tag]["status"], "SKIP")
        ns["run34_gdn_gates"].assert_not_called()
        self.assertEqual(ns["download_local_model"].call_count, 1)

    def test_arm_warmups_and_workloads_share_one_server(self):
        ns = run36_namespace()
        d0, _, _ = configs(ns)
        cfg = ns["run36_config"](d0, "D0+ALL", "HC", quality=True, basalt=True)
        ns["PATCHED"].update(cfg["needs"])
        proc, slog = Mock(), Mock()
        ns.update(serve=Mock(return_value=(proc, slog, True)), server_extra=Mock(return_value=[]),
                  run31_wave_command=Mock(return_value="concbench.py"), sh=Mock(return_value=0),
                  run32_audit=Mock(return_value={}), run32_wave=Mock(return_value={"valid": True}),
                  run36_basalt=Mock(return_value={}), run32_kl=Mock(return_value={}), killgroup=Mock())
        result = ns["run36_arm"](cfg, Mock(), ())
        self.assertEqual(result["status"], "OK")
        ns["serve"].assert_called_once()
        self.assertEqual([re.search(r"--conc (\d+)", call.args[0])[1] for call in ns["sh"].call_args_list],
                         ["32", "8", "1"])
        self.assertTrue(all("--temperature 0 --max-tokens 256" in call.args[0] for call in ns["sh"].call_args_list))
        self.assertEqual([call.args[3:5] for call in ns["run32_wave"].call_args_list], [(1, 0), (8, 0), (32, 0)])
        ns["run36_basalt"].assert_called_once_with("run36_D0+ALL", 8236, struct_only=False)
        ns["run32_kl"].assert_called_once()
        ns["killgroup"].assert_called_once_with(proc)
        slog.close.assert_called_once()
        self.assertEqual(ns["ARM_RESERVE_S"], 0)

    def test_drift_noise_and_matched_control(self):
        ns = run36_namespace()

        def arm(rate):
            return {"status": "OK", "points": {"greedy_c1": {"valid": True, "steady_tok_s": rate}}}

        results = {"D0": arm(99), "D0_end": arm(101), "D0+HC": arm(102), "D0+ALL": arm(103),
                   "D0+CTXKV": arm(110), "D0+FLASHINFER": arm(100), "D0+MOEALIGN": {"status": "SKIP"}}
        with tempfile.TemporaryDirectory() as tmp:
            ns["RUN"] = tmp
            ns["run36_compare"](results)
            report = json.loads(Path(tmp, "run36_comparison.json").read_text())
        self.assertEqual(report["baseline"]["greedy_c1"], dict(first=99, last=101, mean=100, spread_pct=2))
        scores = {tag: row["metrics"].get("greedy_c1", {}) for tag, row in report["arms"].items()}
        self.assertEqual(scores["D0+HC"], dict(noise_flag="WITHIN-NOISE", pct_vs_d0_mean=2))
        self.assertIsNone(scores["D0+ALL"]["noise_flag"])
        self.assertAlmostEqual(scores["D0+CTXKV"]["pct_vs_flashinfer_control"], 10)
        self.assertFalse(scores["D0+MOEALIGN"])

    def test_basalt_fixture_selection(self):
        def result(_url, _model, fixture, seed, pass_number):
            return dict(id=fixture["id"], seed=seed, pass_number=pass_number, completion_tokens=10,
                        ttft_s=1, e2e_s=3, decode_s=2, e2e_minus_ttft_s=2,
                        decode_tok_s=5, e2e_minus_ttft_tok_s=5, spec=None, finish_reason="length", error=None)

        for flag, fixtures in (("--seed-zero", ("conv", "struct", "prose")), ("--struct-only", ("struct",))):
            with (tempfile.TemporaryDirectory() as tmp,
                  patch.object(sys, "argv", ["basaltbench.py", "--fixture", str(FIXTURE), "--out", tmp, flag]),
                  patch.object(basaltbench, "run_one", side_effect=result) as bench,
                  patch("builtins.print")):
                self.assertEqual(basaltbench.main(), 0)
                self.assertEqual([(c.args[2]["id"], c.args[3], c.args[4]) for c in bench.call_args_list],
                                 [(fixture, 0, p) for p in (1, 2) for fixture in fixtures])


if __name__ == "__main__":
    unittest.main()
