#!/usr/bin/env python3
"""CPU-only run31 fixtures, orchestration mocks and pinned patch composition."""
import argparse
import ast
import base64
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

import run31_profile as profile

VM = Path(__file__).resolve().parent
ROOT = VM.parent
PIN = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"


def historical_launcher(plan):
    source = VM / f"_launch_g4v{plan.removeprefix('run')}.py"
    if not source.is_file():
        raise unittest.SkipTest(f"{plan} historical launcher is unavailable")
    return source


def launcher_assets(plan="run31"):
    source = historical_launcher(plan)
    text = source.read_text()
    tree = ast.parse(text, str(source))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(t.id == "FILES" for t in node.targets if isinstance(t, ast.Name)))
    if plan in ("run32", "run33"):
        assert text.split("\n", assignment.end_lineno)[-1] == (VM / "smoke_vllm.py").read_text()
    return {name: base64.b64decode(data) for name, data in ast.literal_eval(assignment.value).items()}


def compose(plan="run31"):
    files = launcher_assets(plan)
    with tempfile.TemporaryDirectory(prefix=f"fi-{plan}-compose-") as tmp:
        path = Path(tmp)
        with (path / "pin.tar").open("wb") as stream:
            subprocess.run(["git", "-C", str(ROOT / "ref_repos/vllm"), "archive", PIN, "vllm"],
                           stdout=stream, check=True)
        with tarfile.open(path / "pin.tar") as archive:
            archive.extractall(path, filter="data")
        patches = sorted(name for name in files if name.startswith("patch_vllm_"))
        runtime = ["fi_gdn_fused.py", "fi_k30.py", "engine/kernels/fi_k32.py", "fi_k31.py"]
        for name in [*patches, *(name for name in runtime if name in files)]:
            file = path / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(files[name])

        def snapshot():
            return {file: file.read_bytes() for file in (path / "vllm").rglob("*.py")}

        baseline = snapshot()
        first = None
        for _ in range(2):
            for name in patches:
                subprocess.run([sys.executable, str(path / name)], cwd=path,
                               env=dict(os.environ, PYTHONPATH=tmp), check=True, stdout=subprocess.DEVNULL)
            current = snapshot()
            if first is None:
                first = current
            else:
                assert first == current
        changed = [file for file, data in current.items() if baseline.get(file) != data]
        for file in changed:
            compile(current[file], str(file), "exec")
        print(f"PASS exact {plan} composition twice ({len(patches)} patches, {len(changed)} changed Python files)")


def mock_activity():
    """Two C=1 complete rounds, one discarded C=1->C=8 boundary."""
    scopes, launches, events = defaultdict(list), defaultdict(list), []
    thread = "42", "42"

    def scope(start, end, name):
        scopes[thread].append(profile.Scope(start, end, name))

    def launch(ts, name):
        corr = str(len(launches[thread]) + 1)
        launches[thread].append((ts, corr, name))
        return corr

    def event(start, end, name, corr, cat="kernel", copy_bytes=None):
        events.append(profile.Activity(start, end, name, cat, corr, (), copy_bytes, stream="15"))

    for offset, reqs, phase in [(0, 1, "prefill"), (100, 1, "target"), (200, 1, "target"),
                                (300, 1, "target"), (700, 8, "target")]:
        scope(offset + 1, offset + 3, f"fi_{phase}|{reqs}|{reqs * 8}|{reqs * 8}|FULL")
        graph = launch(offset + 2, "cudaGraphLaunch_v10000")
        event(offset + 10, offset + 12, "_hc_up_gate_mix_triton_kernel", graph)
        event(offset + 12, offset + 14, "sm120_gemm_float_e4m3", graph)
        event(offset + 14, offset + 16, "_replay_verify", graph)
        event(offset + 16, offset + 18, "fi_wq_e4m3_kw4_t8", graph)  # K30 skinny FP8 GEMM
        event(offset + 18, offset + 20, "_hc_up_gate_mix_triton_kernel", graph)
        event(offset + 20, offset + 22, "sm120_gemm_float_e4m3", graph)
        event(offset + 22, offset + 24, "nvjet_generic_bf16", graph)
        event(offset + 24, offset + 26, "vllm::moe::topkGating", graph)
        event(offset + 26, offset + 28, "b12x_expert", graph)
        event(offset + 28, offset + 30, "_hc_up_gate_mix_triton_kernel", graph)
        event(offset + 30, offset + 32, "sm120_gemm_float_e4m3", graph)
        event(offset + 32, offset + 34, "_qsa_sparse_paged_decode_kernel", graph)
        event(offset + 34, offset + 36, "_hc_up_gate_mix_triton_kernel", graph)
        event(offset + 36, offset + 38, "fi_wq_e4m3_kw1_t16", graph)  # K30 skinny FP8 GEMM
        event(offset + 38, offset + 40, "_hc_up_gate_mix_triton_kernel", graph)  # final mixer
        scope(offset + 42, offset + 58, "fi_sampler")
        scope(offset + 43, offset + 45, "fi_lm_head")
        event(offset + 56, offset + 66, "head_e4m3_gemm", launch(offset + 44, "cudaLaunchKernel"))
        event(offset + 66, offset + 68, "opaque_sampler", launch(offset + 50, "cudaLaunchKernel"))
        scope(offset + 59, offset + 78, "fi_drafter")
        event(offset + 68, offset + 76, "_draft_opaque_graph_node", launch(offset + 60, "cudaGraphLaunch"))
        event(offset + 68, offset + 72, "Memcpy DtoH", launch(offset + 57, "cudaMemcpyAsync"), "gpu_memcpy", 32)
    return scopes, launches, events


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_launcher_ast_and_assets(self):
        files = launcher_assets()
        for name in ("run31_profile.py", "patch_vllm_run31_profile.py", "prof_summary.py", "test_gdn_fused_bits.py"):
            ast.parse(files[name], name)
            self.assertEqual(files[name], (VM / name).read_bytes())
        self.assertEqual(files["fi_gdn_fused.py"], (ROOT / "engine/kernels/fi_gdn_fused.py").read_bytes())
        self.assertEqual(files["fi_k30.py"], (ROOT / "engine/kernels/fi_k30.py").read_bytes())
        # Keep the already-run launcher pinned to its historical CUDA source.
        self.assertEqual(hashlib.sha256(files["fi_wq_skinny.cu"]).hexdigest(),
                         "b5eb57d71c17eb301ccf30977dd10b077e81cf5222c14f5b7adc3d1d638e8597")
        self.assertEqual(files["patch_vllm_k30.py"], (VM / "patch_vllm_k30.py").read_bytes())
        self.assertEqual(files["fixtures/ninfer_jsonl.json"], (ROOT / "bench/fixtures/ninfer_jsonl.json").read_bytes())
        launcher = (VM / "_launch_g4v31.py").read_text()
        self.assertIn("setdefault('FI_PLAN', 'run31')", launcher)
        self.assertIn("setdefault('FI_DEADLINE_MIN', '100')", launcher)

    def test_capture_client(self):
        import shutil

        for name in ("prompts_smoke.jsonl", "fixtures"):
            source, destination = ROOT / "bench" / name, self.path / name
            if source.is_dir():
                destination.mkdir()
                shutil.copyfile(source / "ninfer_jsonl.json", destination / "ninfer_jsonl.json")
            else:
                shutil.copyfile(source, destination)
        calls = []

        def backend(port, route, body, timeout):
            self.assertEqual(port, 8231)
            self.assertGreater(timeout, 0)
            calls.append((route, body))
            if route == "/v1/chat/completions":
                self.assertNotIn("stream_options", body)
                self.assertTrue(body["ignore_eos"])
                return json.dumps({"usage": {"completion_tokens": body["max_tokens"]}}).encode()
            return b""

        with patch.object(profile, "post", side_effect=backend):
            profile.stimulate(8231, ("best_combo", "d_gdn_fused_c32"), self.path, "test", 60)
        self.assertEqual(calls[0], ("/start_profile", {"profile_prefix": "test"}))
        self.assertEqual(calls[-1], ("/stop_profile", {}))
        self.assertEqual(len(calls[1:-1]), 99)
        self.assertEqual(len({body["seed"] for _, body in calls[4:36]}), 32)
        with patch.object(profile, "post", side_effect=[b"", b'{"usage":{"completion_tokens":0}}', b""]) as post:
            with self.assertRaisesRegex(ValueError, "incomplete profile request"):
                profile.stimulate(8231, ("best_combo",), self.path, "test", 60)
        self.assertEqual(post.call_args.args[1], "/stop_profile")

    def test_trace_normalization_and_breakdown(self):
        scopes, launches, events = mock_activity()
        layers = ["linear_attention", "indexed_attention"]
        chrome = []
        for ranges in scopes.values():
            chrome += [{"ph": "X", "cat": "user_annotation", "pid": 42, "tid": 42,
                        "ts": s.start, "dur": s.end - s.start, "name": s.name} for s in ranges]
        for api in launches.values():
            chrome += [{"ph": "X", "cat": "cuda_runtime", "pid": 42, "tid": 42, "ts": ts, "dur": 1,
                        "name": name, "args": {"correlation": int(corr)}} for ts, corr, name in api]
        for event in events:
            chrome.append({"ph": "X", "cat": event.category, "pid": 0, "tid": 15,
                           "ts": event.start, "dur": event.end - event.start, "name": event.name,
                           "args": {"correlation": int(event.correlation), "stream": 15, "bytes": event.copy_bytes}})
        trace = self.path / "test.pt.trace.json.gz"
        with gzip.open(trace, "wt") as stream:
            json.dump({"traceEvents": chrome}, stream)
        result = profile.summarize(profile.torch_data(trace), 1, layers)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["step_us"], 100)
        self.assertEqual(result["graph"]["target_step_mode_counts"], {"FULL": 2})
        expected = {"moe_experts": 2, "routing_topk": 4, "dense_fp8_gdn": 4,
                    "dense_fp8_full_attention": 2, "dense_fp8_shared_expert": 4,
                    "gdn": 2, "full_attention": 2, "hc": 10, "lm_head": 10,
                    "sampler_rejection": 2, "drafter": 6, "memcpy": 2, "gpu_idle": 50}
        for key, us in expected.items():
            self.assertAlmostEqual(result["classes"][key]["us_per_step"], us, msg=key)
        self.assertAlmostEqual(sum(row["pct"] for row in result["classes"].values()), 100)
        self.assertEqual(result["decode_steps"][0]["known_copy_bytes"], 32)
        self.assertEqual(result["graph"]["steps_with_traced_graph_kernels"], 2)
        profile.export(self.path / "out.json", "best_combo", {"captures": {"torch": result}})
        self.assertIn("| gpu_idle | 50.00", (self.path / "out.md").read_text())

        prefix = self.path / "test"
        for report, header, records in [
            ("nvtx_pushpop_trace", ("Start (ns)", "End (ns)", "Name", "PID", "TID"),
             [(s.start * 1000, s.end * 1000, ":" + s.name, 42, 42) for ss in scopes.values() for s in ss]),
            ("cuda_api_trace", ("Start (ns)", "CorrID", "Name", "Pid", "Tid"),
             [(ts * 1000, corr, name, 42, 42) for aa in launches.values() for ts, corr, name in aa]),
            ("cuda_gpu_trace", ("Start (ns)", "Duration (ns)", "Name", "CorrId", "GrdX", "GrdY", "GrdZ", "Strm"),
             [(a.start * 1000, (a.end-a.start) * 1000, a.name, a.correlation,
               *([1] * 3 if a.category == "kernel" else [""] * 3), "15") for a in events]),
        ]:
            with Path(f"{prefix}_{report}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(records)
        nsys = profile.summarize(profile.nsys_data(prefix), 1, layers)
        self.assertEqual(result["classes"], nsys["classes"])
        self.assertEqual(result["kernels"], nsys["kernels"])
        with self.assertRaisesRegex(ValueError, "lack correlated GPU kernels"):
            profile.summarize((scopes, launches, []), 1, layers)
        with self.assertRaisesRegex(ValueError, "exactly C=32"):
            profile.summarize((scopes, launches, events), 32, layers)

    def test_large_m_hc_fallback_gemms_and_k30_names(self):
        target = profile.Scope(0, 100, "fi_target|8|64|64|FULL|d_gdn_fused_c8_0")
        names = ["_hc_combine_norm_kernel", "nvjet_sm120_tst_mma_64x8x128_bf16_TNNN",  # HC down (BF16 GEMM)
                 "nvjet_sm120_tst_mma_64x8x128_bf16_TNNN", "_hc_gate_mix_kernel",  # HC up + gate mix
                 "fi_wq_e4m3_kw4_t8", "nvjet_sm120_tst_mma_64x8x128_bf16_TNNN",  # K30 dense, then unknown BF16
                 "_fi_compact_conv_kernel", "kernel_cutlass_kernel_b12x_moe_static_object_at"]
        events = [profile.Activity(i, i + 1, n, "kernel", "1", (), None, target, True, "7")
                  for i, n in enumerate(names)]
        labels = list(profile.classify(events, target, ["linear_attention"]))
        self.assertEqual(labels, ["hc", "hc", "hc", "hc", "dense_fp8_unresolved", "other", "gdn", "moe_experts"])

    def test_roofline_checkpoint_and_matched_shapes(self):
        layers = ["linear_attention", "indexed_attention"]
        result = profile.summarize(mock_activity(), 1, layers)
        weights = {
            "lm_head.weight": ("BF16", 32, [4, 4]),
            "model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", 32, [4, 4]),
            "model.layers.1.self_attn.q_proj.weight": ("BF16", 32, [4, 4]),
            "model.layers.1.mlp.shared_expert.up_proj.weight": ("BF16", 32, [4, 4]),
            "model.layers.1.mlp.gate.weight": ("BF16", 16, [2, 4]),
            "model.layers.1.attn_hyper_connection.input_mix_weight_up.weight": ("BF16", 32, [4, 4]),
        }
        for layer in range(2):
            for name in ("gate_up_proj", "down_proj"):
                weights[f"model.layers.{layer}.mlp.experts.{name}.weight"] = ("U8", 32, [2, 4, 4])
        header = {}
        offset = 0
        for name, (dtype, size, shape) in weights.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset+size]}
            offset += size
        encoded = json.dumps(header).encode()
        (self.path / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
        self.assertEqual(profile.checkpoint_tensors(self.path), weights)
        config = {"text_config": {"layer_types": layers, "num_experts": 2}}
        draft = {"model.layers.0.mlp.down_proj.weight": ("BF16", 32, [4, 4])}
        observed = [{"requests": 1, "rows": 8, "padded_rows": 8, "experts": 2, "active_ids": [[0], [0, 1]]}]
        modeled = profile.roofline(result, weights, config, draft, observed, 1500, True, 2)
        self.assertEqual(modeled["classes"]["moe_experts"]["bytes_per_step"], 96)
        self.assertEqual(modeled["classes"]["drafter"]["bytes_per_step"], 48)
        self.assertAlmostEqual(modeled["classes"]["moe_experts"]["achieved_pct"], 0.0032)
        self.assertEqual(modeled["profile_steps_with_matching_route_shape"], 2)
        observed[0]["rows"] = 7
        gap = profile.roofline(result, weights, config, draft, observed, 1500, True, 2)
        self.assertEqual(gap["profile_steps_with_matching_route_shape"], 0)
        self.assertEqual(gap["classes"]["moe_experts"]["bytes_per_step"], 96)  # same-C fallback
        missing = profile.roofline(result, weights, config, draft, [], 1500, True, 2)
        self.assertIsNone(missing["classes"]["moe_experts"]["achieved_pct"])

    def test_capture_filters_draining_waves_by_request_id(self):
        scopes, launches, events = mock_activity()
        for thread, ranges in scopes.items():
            scopes[thread] = [
                s._replace(name=s.name + ("|d_gdn_fused_c1_0" if s.start < 300 else "|d_gdn_fused_c32_0"))
                if s.name.startswith(("fi_target", "fi_prefill")) else s for s in ranges
            ]
        result = profile.summarize((scopes, launches, events), 1, ["linear_attention", "indexed_attention"],
                                   "d_gdn_fused_c1")
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["decode_steps"][0]["wave"], "d_gdn_fused_c1_0")
        self.assertEqual(result["excluded_pairs"]["different_workload"], 2)

    def runner(self):
        tree = ast.parse((VM / "smoke_vllm.py").read_text())
        names = {"server_extra", "run29_fp8_targets", "run29_moe_backend", "run29b_fused_config"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and (node.name in names or node.name.startswith("run31_"))]
        globals_ = dict(Path=Path, json=json, os=os, re=__import__("re"), rmtree=__import__("shutil").rmtree,
                        subprocess=subprocess, quote=shlex.quote, log=Mock(), RUN=str(self.path), FI="/content/fi",
                        RUN25_CLEANUP_MIN=3, PY="python", STRICT=["--dtype", "bfloat16"],
                        GDN_FUSED="patch_vllm_gdn_fused", MAXLEN="4096", IS_A100=False,
                        K30="patch_vllm_k30", RUN31_K30_CLASSES="draft,gdn,qsa,shared",
                        RUN30_C_SMOKE_TPS=489.43, PATCHED=set(),
                        FP8_TARGETS={"targets": {"test": "fp8_per_channel"}},
                        ARM_RESERVE_S=0)
        exec(compile(ast.Module(body=functions, type_ignores=[]), "<smoke_vllm mock>", "exec"), globals_)
        return globals_

    def test_recipe_matches_historical_launches(self):
        runner = self.runner()
        tree = ast.parse((VM / "smoke_vllm.py").read_text())
        targets = {"STRICT", "FP8_TARGETS"}
        settings = [node for node in tree.body if isinstance(node, ast.Assign)
                    and any(t.id in targets for t in node.targets if isinstance(t, ast.Name))]
        exec(compile(ast.Module(body=settings, type_ignores=[]), "<smoke constants>", "exec"), runner)
        originals = [("26", "q_nvfp4x_best_combo"), ("29b", "d_repeat")]
        if any(not (ROOT / f"out/run{run}.log").is_file() for run, _ in originals):
            self.skipTest("requires the archived run26 and run29b logs as out/run26.log and out/run29b.log")
        logs = [
            next(line for line in (ROOT / f"out/run{run}.log").read_text().splitlines()
                 if f" START {tag} " in line)
            for run, tag in originals
        ]
        spec = json.loads(logs[0].split("--speculative-config ", 1)[1])
        cfgs = runner["run31_configs"]({"model": "/content/models/Qwen4-35B-A3B-NVFP4"}, spec)
        for cfg, line in zip(cfgs, logs):
            args, raw_spec = line.split(" --speculative-config ")
            server = runner["server_extra"](cfg)
            ordinary = server.index("--quantization-config")
            logged_args = args.split(" --dtype", 1)[1]
            self.assertTrue(logged_args.startswith(" " + " ".join(server[1:ordinary])))
            self.assertEqual(json.loads(logged_args.split("--quantization-config ", 1)[1].split(" --moe-backend")[0]),
                             json.loads(server[ordinary + 1]))
            self.assertEqual(json.loads(raw_spec), json.loads(server[-1]))
            self.assertIn(f"--max-num-seqs {cfg.get('seqs', 1)}", line)
        self.assertEqual(cfgs[0]["env"]["FI_DFL_WIDTH_FLOOR"], "off")
        self.assertEqual(cfgs[1]["env"]["FI_GDN_FUSED"], "1")

    def test_k30_recipe_and_audit(self):
        runner = self.runner()
        tree = ast.parse((VM / "smoke_vllm.py").read_text())
        consts = [node for node in tree.body if isinstance(node, ast.Assign)
                  and any(t.id == "RUN31_WQ_CONFIG" for t in node.targets if isinstance(t, ast.Name))]
        exec(compile(ast.Module(body=consts, type_ignores=[]), "<k30 constants>", "exec"), runner)
        archive = ROOT / "out/run30.results.tgz"
        if archive.is_file():  # the embedded config is byte-for-byte run30's validated bench output
            with tarfile.open(archive) as tgz:
                member = tgz.extractfile("runs/reference/kernel30/runs/wq_config.json")
                self.assertEqual(runner["RUN31_WQ_CONFIG"], json.load(member))
        best, fused = runner["run31_configs"]({"model": "/m"}, {"model": "draft", "revision": "pin"})
        self.assertNotIn("FI_K30", best["env"])
        self.assertNotIn("k30_env", fused)
        runner["RUN"] = str(self.path)
        best, _ = runner["run31_configs"]({"model": "/m"}, {"model": "draft", "revision": "pin"})
        built = []

        def fake_sh(cmd, timeout=None, check=True):
            built.append(cmd)
            Path(best["k30_env"]["FI_WQ_CUBIN"]).write_bytes(b"cubin")
            return 0

        runner.update(sh=fake_sh, quote=shlex.quote, run31_result=Mock())
        self.assertFalse(runner["run31_k30_prepare"](dict(best)))  # patch missing -> plain best_combo
        self.assertEqual(built, [])
        runner["PATCHED"] = {"patch_vllm_k30"}
        cfg = dict(best)
        self.assertTrue(runner["run31_k30_prepare"](cfg))
        self.assertIn("compile_cubin", built[0])
        self.assertEqual({k: cfg["env"][k] for k in ("FI_K30", "FI_WQ_CLASSES", "FI_WQ_MAX_M")},
                         {"FI_K30": "1", "FI_WQ_CLASSES": "draft,gdn,qsa,shared", "FI_WQ_MAX_M": "8"})
        self.assertEqual(json.loads(Path(cfg["env"]["FI_WQ_CONFIG"]).read_text()), runner["RUN31_WQ_CONFIG"])
        self.assertEqual(cfg["env"]["FI_DFL_WIDTH_FLOOR"], "off")
        runner["sh"] = lambda *a, **k: 1
        cfg_fail = dict(best)
        self.assertFalse(runner["run31_k30_prepare"](cfg_fail))
        self.assertNotIn("FI_K30", cfg_fail["env"])

        fp8 = "\n".join(f"| CutlassFp8LinearKernel | model.language_model.layers.0{n}" for n in
                        (".linear_attn.in_proj_qkvz", ".self_attn.qkv_proj", ".shared_expert.down_proj")) + \
            "\n| CutlassFp8LinearKernel | language_model.lm_head"
        base = ("FI_DFL_WIDTH captured target graphs\nMarlinExperts [w=nvfp4, a=none]\nFI_DFL_BODY=fp8 quantized\n"
                "FI_DFL_VOCAB active: base=65536\n" + fp8 + "\n")
        log = self.path / "server.log"
        k30 = "".join(f"FI_WQ ready cubin=x class={c} shape=1x1 plan=KW4S1\nFI_WQ dispatched class={c} M=8\n"
                      for c in ("draft", "gdn", "qsa", "shared"))
        log.write_text(base + k30)
        runner["run31_audit"](cfg, log)
        log.write_text(base + k30.replace("class=draft M=8", "class=draft M=9"))
        with self.assertRaisesRegex(ValueError, "K30 audit"):
            runner["run31_audit"](cfg, log)
        log.write_text(base)
        runner["run31_audit"](best, log)
        log.write_text(base + k30)
        with self.assertRaisesRegex(ValueError, "FI_K30 off"):
            runner["run31_audit"](best, log)

    def test_prune_keeps_results_small(self):
        runner = self.runner()
        (self.path / "a.nsys-rep").write_bytes(bytes(3 * 2**20))
        (self.path / "b_cuda_gpu_trace.csv.gz").write_bytes(bytes(2**20))
        (self.path / "c.pt.trace.json.gz").write_bytes(bytes(2**20))
        runner["run31_prune"](limit_mb=4)
        self.assertEqual(sorted(p.name for p in self.path.iterdir()),
                         ["b_cuda_gpu_trace.csv.gz", "c.pt.trace.json.gz"])
        runner["run31_prune"](limit_mb=1)  # never deletes compressed traces or reports
        self.assertEqual(len(list(self.path.iterdir())), 2)

    def test_budget_skip_and_gate_failed_keep_best_combo(self):
        runner = self.runner()
        fake_target = {"model": str(self.path / "target"), "download": ("repo", "pin")}
        cfgs = runner["run31_configs"](fake_target, {"model": "draft", "revision": "pin"})
        result = Mock()
        capture = Mock(side_effect=lambda cfg, mode, nsys: dict.fromkeys(cfg["arms"], self.path))
        report = Mock()
        download = Mock(return_value=0)
        nsys = Mock(return_value=None)
        gate = Mock(return_value=False)
        runner.update(run31_result=result, run31_capture=capture, run31_arm_reports=report,
                      run31_k30_prepare=Mock(return_value=True),
                      download_local_model=download, find_nsys=nsys, run22_gate=gate,
                      PATCHED={n for cfg in cfgs for n in cfg["needs"]} | {"patch_vllm_run31_profile"})
        runner["left"] = lambda: 60
        runner["run31_execute"](cfgs)
        download.assert_not_called()
        capture.assert_not_called()
        runner["left"] = lambda: 80 * 60
        runner["run31_execute"](cfgs)
        self.assertEqual([(c.args[0]["tag"], c.args[1]) for c in capture.call_args_list],
                         [("best_combo", "torch"), ("best_combo", "routes")])
        gate.assert_called_once()
        self.assertEqual([c.args[0]["tag"] for c in runner["run31_k30_prepare"].call_args_list], ["best_combo"])
        self.assertEqual(runner["ARM_RESERVE_S"], 0)
        nsys.assert_called_once()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compose", action="store_true")
    args, remainder = parser.parse_known_args()
    if args.compose:
        compose()
    else:
        sys.path.insert(0, str(ROOT / "bench"))
        unittest.main(argv=[sys.argv[0], *remainder])
