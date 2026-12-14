#!/usr/bin/env python3
"""CPU, pinned-stack composition, and opt-in SM120 gates for K32."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

import patch_vllm_k32 as installer
import test_k30 as k30

ROOT = k30.ROOT
REVIEW = ROOT / "reference/kernel32"
sys.path[:0] = [str(ROOT), str(REVIEW), str(k30.REVIEW)]
from engine.kernels import fi_k32  # noqa: E402
from fi_k30 import HC_SYMBOLS, classify, compile_cubin, qsa_enabled_for, select_plan  # noqa: E402
from hc_reference import bf16, hc, sigmoid  # noqa: E402


@contextmanager
def flags(*, k30_on=False, hc_on=False, qsa_on=False, **extra):
    with patch.dict(os.environ, {
        "FI_K30": str(int(k30_on)), "FI_K32_HC": str(int(hc_on)),
        "FI_K32_QSA": str(int(qsa_on)), "VLLM_BATCH_INVARIANT": "0",
        "FI_HC_FUSE": "0", "FI_HC_QUANT": "off", "FI_BI_M8": "0", **extra,
    }):
        yield


def test_cpu_reference():
    rng = np.random.default_rng(32)
    residual = bf16(rng.normal(size=(8, 8192)))
    routed = bf16(rng.normal(size=(8, 2048)))
    shared = bf16(rng.normal(size=routed.shape))
    gate = bf16(rng.normal(size=(8, 1)))
    previous = bf16(rng.normal(size=(8, 4)))
    norm = bf16(rng.normal(0, 0.1, 8192))
    down = np.zeros((320, 8192), np.float32)
    up = np.zeros((8192, 256), np.float32)
    # Each stream/branch has an independent normalization, injection and gate.
    for s in range(4):
        down[s, s * 2048] = s + 1
        down[256 + s, s * 2048] = s + 2
        up[s * 2048:(s + 1) * 2048, s] = 0.5 + s
    args = dict(block=routed, shared=shared, gate=gate, previous=previous)
    combined, mixed, inj = hc(residual, norm, down, up, **args)
    branch = bf16(residual.reshape(8, 4, 2048) +
                  (routed + shared * sigmoid(gate.astype(np.float64)))[:, None, :] *
                  (2 * sigmoid(previous.astype(np.float64) / 4))[..., None])
    np.testing.assert_array_equal(combined, branch.reshape(8, 8192))
    rms = np.sqrt(np.mean(branch.astype(np.float64)**2, axis=-1, keepdims=True) + 1e-6)
    xn = bf16(branch / rms * (1 + norm.astype(np.float64).reshape(4, 2048)))
    streams = np.arange(4)
    np.testing.assert_array_equal(inj, bf16(xn[:, :, 0] * (streams + 2)))
    d = xn[:, :, 0] * (streams + 1) / 4
    latent = bf16(d * sigmoid(d))
    packed = up.reshape(4, 2048, 256).transpose(1, 0, 2).reshape(8192, 256)
    packed_gates = (np.pad(latent, ((0, 0), (0, 252))).astype(np.float64) @ packed.T)
    expected = bf16((xn.transpose(0, 2, 1) * sigmoid(packed_gates.reshape(8, 2048, 4))).mean(-1))
    np.testing.assert_array_equal(mixed, expected)
    for m in range(1, 9):
        view = slice(8 - m, 8)
        result = hc(residual[view], norm, down, up, **{k: v[view] for k, v in args.items()})
        for actual, whole in zip(result, (combined, mixed, inj)):
            np.testing.assert_array_equal(actual, whole[view])
    final = hc(residual, norm[:2048], down[:256], up, inject=False)
    assert final[2] is None
    np.testing.assert_array_equal(final[0], residual)
    assert fi_k32.DOWN_PLAN.grid(320) == (20, 8)
    assert fi_k32.DOWN_PLAN.grid(256) == (16, 8)
    assert fi_k32.UP_PLAN.grid(8192) == (512, 1)
    print("K32 CPU PASS HC equation, FP64/BF16 boundaries, stream interleave, final mixer and M=1..8")


def test_cpu_qsa():
    from test_reference import GIT, PIN

    source = subprocess.check_output([*GIT, "show", f"{PIN}:vllm/{installer.ONLINE}"], text=True)
    updated = installer.transform(installer.ONLINE, source)
    assert installer.transform(installer.ONLINE, updated) == updated
    method = next(node for node in ast.walk(ast.parse(updated)) if isinstance(node, ast.FunctionDef)
                  and node.name == "_resolve_targets_quant_method_metadata")
    hook = next(node for node in method.body if isinstance(node, ast.If)
                and "qsa_enabled_for(prefix)" in ast.unparse(node))
    # Execute the actual injected block with vLLM's matcher inputs stubbed.
    program = compile(ast.Module(body=[hook], type_ignores=[]), "<QSA hook>", "exec")
    legacy = installer.LEGACY_QSA_TARGET
    prefix = "model.language_model.layers.3.self_attn.indexer.index_qk_proj"
    config = SimpleNamespace(args=SimpleNamespace(targets={legacy: "fp8_per_channel"}),
                             packed_modules_mapping={}, ignored_layers=[])
    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    helper = SimpleNamespace(qsa_enabled_for=qsa_enabled_for)
    scope = dict(self=config, envs=envs, __package__="k32_online_test", prefix=prefix,
                 should_ignore_layer=lambda layer, **_: layer in config.ignored_layers,
                 _find_matching_targets=lambda layer, *_args, **_kwargs: [legacy]
                 if layer.endswith(".qkv_proj") and legacy in config.args.targets else [])

    def resolve(matches=(), ignored=False, **extra):
        loc = {**scope, "matches": list(matches), "ignored": ignored, **extra}
        exec(program, loc)
        return loc["matches"]

    assert classify(prefix, 640, 2048) == "qsa_index"
    assert classify(prefix.replace(".3.", ".40."), 640, 2048) == "draft"
    assert select_plan(640, 2048).valid(640, 2048)
    with patch.dict(sys.modules, {"k32_online_test.fi_k30": helper}):
        with flags(k30_on=True):
            assert resolve() == []
        with flags(qsa_on=True):
            assert resolve() == [legacy]
            assert resolve(("explicit",)) == ["explicit"]
            assert resolve(ignored=True) == []
            assert resolve(prefix=prefix.replace(".3.", ".40.")) == []
            envs.VLLM_BATCH_INVARIANT = True
            assert resolve() == []
            envs.VLLM_BATCH_INVARIANT = False
            config.ignored_layers = [prefix.removesuffix(".indexer.index_qk_proj") + ".qkv_proj"]
            assert resolve() == []
            config.ignored_layers = []
            config.args.targets[legacy] = "fp8_per_block"
            assert resolve() == []
    print("K32 CPU PASS scoped QSA target expansion, ignore/explicit precedence and K30-only isolation")


def test_cpu_packing():
    try:
        import torch
    except ImportError:
        print("K32 CPU SKIP real PyTorch FP8 packing (torch unavailable)")
        return
    from test_reference import GIT, PIN

    source = subprocess.check_output([*GIT, "show", f"{PIN}:vllm/{installer.k30.TARGET}"], text=True)
    tree = ast.parse(source)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ("_fp8_max", "_fp8_scale", "_fp8_channel_scale", "_fp8_quant_per_channel")]
    chunk = next(n for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_QUANT_CHUNK_ELEMS" for t in n.targets))
    module = ModuleType("vllm.model_executor.layers.quantization.online.fp8")
    module.torch = torch
    module.current_platform = SimpleNamespace(fp8_dtype=lambda: torch.float8_e4m3fn)
    module.get_fp8_min_max = lambda: (-448.0, 448.0)
    exec(compile(ast.Module(body=[chunk, *defs], type_ignores=[]), "<pinned FP8 helpers>", "exec"),
         module.__dict__)
    gen = torch.Generator().manual_seed(32)
    down = torch.randn((272, 8192), dtype=torch.bfloat16, generator=gen)
    down[260:].fill_(float("nan"))
    up = torch.randn((8192, 256), dtype=torch.bfloat16, generator=gen)
    with patch.dict(sys.modules, {module.__name__: module}):
        dw, ds, uw, us = fi_k32.pack_weights(down, up, True)
        final, fs, _, _ = fi_k32.pack_weights(down[:256], up, False)
    scale = module._fp8_channel_scale(up.abs().amax(-1, keepdim=True))
    codes = module._fp8_quant_per_channel(up, scale)
    torch.testing.assert_close(uw.view(torch.uint8).reshape(2048, 4, 256).transpose(0, 1)
                               .reshape(8192, 256), codes.view(torch.uint8), atol=0, rtol=0)
    torch.testing.assert_close(us.reshape(2048, 4).T.reshape(-1), scale[:, 0], atol=0, rtol=0)
    assert dw.shape == (320, 8192) and dw.is_contiguous() and uw.is_contiguous()
    assert torch.count_nonzero(dw[260:].view(torch.uint8)).item() == 0
    torch.testing.assert_close(dw[:256].view(torch.uint8), final.view(torch.uint8), atol=0, rtol=0)
    torch.testing.assert_close(ds[:256], fs, atol=0, rtol=0)
    print("K32 CPU PASS actual vLLM PTPC code/scale packing, interleave, and ignored source padding")


def test_cpu_installer():
    from test_reference import GIT, PIN

    files = (installer.HC, installer.ONLINE, installer.k30.TARGET, installer.LOAD, installer.RELOAD)
    with tempfile.TemporaryDirectory(prefix="fi-k32-patch-") as directory:
        root = Path(directory)
        for path in files:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.check_output([*GIT, "show", f"{PIN}:vllm/{path}"]))
        before = {path: (root / path).read_bytes() for path in files}
        installer.install(root, check=True)
        assert all((root / p).read_bytes() == data for p, data in before.items())
        assert not (root / installer.RUNTIME).exists()
        installer.install(root)
        installed = {p: (root / p).read_bytes() for p in (*files, installer.RUNTIME, installer.k30.LOADER)}
        assert all(installer.MARKER.encode() in installed[p] for p in files)
        installer.install(root)
        assert all((root / p).read_bytes() == data for p, data in installed.items())
    print("K32 CPU PASS clean install, dry-run, auto-composed K30 and idempotency")


def compose():
    from test_reference import composition_test

    composition_test()
    print("K32 COMPOSE PASS K30 and all source overlays, two installation passes")


def hc_cases(checkpoint):
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual, HyperConnectionConfig
    import torch

    down, up, moe_down, moe_up = k30.hc_projections((0,), n=272)
    prefix = "model.language_model.hyper_connection_mixer."
    final_down = k30.Projection("final_down", (prefix + "input_mix_weight_down.weight",), 256, 8192)
    final_up = k30.Projection("final_up", (prefix + "input_mix_weight_up.weight",), 8192, 256)
    for label, d, u in (("attn", down, up), ("moe", moe_down, moe_up), ("final", final_down, final_up)):
        inject = label != "final"
        cfg = HyperConnectionConfig(hc_count=4, hidden_size=2048, hc_lowrank=256,
                                    hc_per_branch_norm=True, params_dtype=torch.bfloat16, rms_norm_eps=1e-6)
        module = GatedResidual(cfg, use_combine=inject, prefix=f"k32_test_{label}")
        wd, wu = fi_k32.plain_weights(module)
        wd.copy_(checkpoint.load(d))
        wu.copy_(checkpoint.load(u))
        norm_key = u.weight_keys[0].removesuffix("input_mix_weight_up.weight") + "hc_norm.weight"
        with checkpoint.open(checkpoint.path / checkpoint.files[norm_key], framework="pt", device="cpu") as f:
            module.hc_norm.weight.copy_(f.get_tensor(norm_key))
        yield label, module


def run_hc(layer, label, row_inputs, *, mix_only=False):
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    res, routed, previous, shared, gate = row_inputs
    if mix_only:
        return layer.mix(res)
    if label == "moe":
        routed = GatedSharedMoEOutput(routed, shared, gate.contiguous())
    return layer.combine_and_mix(res, routed, previous if label != "final" else None)


def input_rows(m=8):
    import torch

    return tuple(
        torch.randn((m, n + 8), device="cuda", dtype=torch.bfloat16)[:, :n]
        for n in (8192, 2048, 4, 2048, 1)
    )


def graph_check(work, inputs, equal):
    import torch

    graph = torch.cuda.CUDAGraph()
    work()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = work()
    changed = inputs[0]
    original = changed.clone()
    try:
        for shift in (0.1, -0.3, 0.6):
            changed.copy_(original).add_(shift)
            expected = work()
            graph.replay()
            equal(captured, expected)
    finally:
        changed.copy_(original)


def test_cpu_graph_check_restores_input():
    from contextlib import nullcontext

    import torch

    storage = torch.randn(3, 8, dtype=torch.bfloat16, device="cpu")
    original = storage.clone()
    rows = storage[:, :4]
    with (patch.object(torch.cuda, "CUDAGraph"), patch.object(torch.cuda, "synchronize"),
          patch.object(torch.cuda, "graph", return_value=nullcontext())):
        graph_check(rows.clone, (rows,), lambda actual, expected: None)
        assert torch.equal(storage, original)

        def fail(actual, expected):
            raise ValueError("mock replay comparison failure")

        try:
            graph_check(rows.clone, (rows,), fail)
        except ValueError as exc:
            assert str(exc) == "mock replay comparison failure"
        else:
            raise AssertionError("failed replay comparison was swallowed")
        assert torch.equal(storage, original)
    print("K32 CPU PASS graph check restores the shared strided input")


def tuple_bits(actual, expected):
    for a, b in zip(actual, expected):
        if a is None or b is None:
            assert a is b
        else:
            k30.bits_equal(a, b)


def hc_gate(runtime, cases):
    import torch
    import vllm.envs as envs

    for label, layer in cases:
        runtime.prepare_model(layer)
        binding = layer._fi_k32_hc
        rows = input_rows(9)
        original = [x.cpu().float().numpy() for x in rows]
        wn = layer.hc_norm.weight.cpu().float().numpy()
        wd, wu = [t.cpu().float().numpy() for t in fi_k32.plain_weights(layer)]
        dq = (binding.down.float() * binding.down_scale[:, None]).cpu().numpy()
        uq = (binding.up.float() * binding.up_scale[:, None]).view(2048, 4, 256)
        uq = uq.transpose(0, 1).reshape(8192, 256).cpu().numpy()
        for mix_only in (False, True):
            def run(ts):
                return run_hc(layer, label, ts, mix_only=mix_only)

            for m in range(1, 10):
                inputs = tuple(x[:m] for x in rows)
                with flags():
                    stock = run(inputs)
                got = run(inputs)
                if m == 9:
                    tuple_bits(got, stock)
                    continue
                opts = dict(inject=label != "final", eps=layer.config.rms_norm_eps)
                if not mix_only:
                    opts.update(block=original[1][:m],
                                previous=original[2][:m] if label != "final" else None)
                    if label == "moe":
                        opts.update(shared=original[3][:m], gate=original[4][:m])
                fp64 = hc(original[0][:m], wn, dq, uq, **opts)
                stock_fp64 = hc(original[0][:m], wn, wd, wu, stock_final=label == "final", **opts)
                for i, (a, b, ref, original_ref) in enumerate(zip(got, stock, fp64, stock_fp64)):
                    if ref is None:
                        assert a is b is None
                        continue
                    ref = torch.as_tensor(ref, device=a.device)
                    original_ref = torch.as_tensor(original_ref, device=a.device)
                    error = k30.normalized_errors(a, ref)
                    stock_error = k30.normalized_errors(b, original_ref)
                    drift = k30.normalized_errors(a, b)
                    assert max(error) <= 0.012 and max(stock_error) <= 0.012, (label, m, i, error, stock_error)
                    assert max(drift) <= (0.012 if i == 0 else 0.08), (label, m, i, drift)
                if m == 8:
                    for width in range(1, 8):
                        actual = run(tuple(x[8 - width:8] for x in rows))
                        tuple_bits(actual, tuple(y[8 - width:8] if y is not None else None for y in got))
            with patch.object(envs, "VLLM_BATCH_INVARIANT", True):
                inputs = tuple(x[:2] for x in rows)
                with flags():
                    stock = run(inputs)
                tuple_bits(run(inputs), stock)
            graph_check(lambda: run(tuple(x[:8] for x in rows)), rows, tuple_bits)
        # Existing graph addresses remain valid when load processing refreshes codes.
        before = binding.down.data_ptr(), binding.up.data_ptr()
        runtime.prepare_model(layer)
        assert binding is layer._fi_k32_hc and before == (binding.down.data_ptr(), binding.up.data_ptr())
        print(f"K32 GPU PASS HC {label}: stock/FP64, fallback, M invariance and graph replay", flush=True)


def qsa_weights(checkpoint):
    qkv = next(p for p in k30.target_projections() if p.name == "qsa_qkv")
    prefix = qkv.weight_keys[0].removesuffix("q_proj.weight")
    indexer = k30.Projection("indexer", (prefix + "indexer.index_qk_proj.weight",), 640, 2048)
    return prefix, checkpoint.load(qkv), checkpoint.load(indexer)


def qsa_gate(checkpoint, cubin):
    import torch
    from vllm.config import get_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod, envs
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAQKVIndexerLinear

    prefix, qkv, idx = qsa_weights(checkpoint)
    config = OnlineQuantizationConfig(QuantizationConfigArgs(
        targets={installer.LEGACY_QSA_TARGET: "fp8_per_channel"}))
    text_config = get_current_vllm_config().model_config.hf_text_config
    head_dim = text_config.head_dim or text_config.hidden_size // text_config.num_attention_heads
    with flags():
        assert config.resolve_quant_method_cls(ReplicatedLinear, prefix + "indexer.index_qk_proj") is None
    with flags(qsa_on=True, FI_WQ_CUBIN=str(cubin)):
        resolved = config.resolve_quant_method_cls(ReplicatedLinear, prefix + "indexer.index_qk_proj")
        assert resolved[-1] is Fp8PtpcOnlineLinearMethod
        separate = ReplicatedLinear(2048, 640, bias=False, return_bias=False,
                                    params_dtype=torch.bfloat16, quant_config=config,
                                    prefix=prefix + "indexer.index_qk_proj")
        qkv_linear = QKVParallelLinear(2048, head_dim, text_config.num_attention_heads * 2,
                                       text_config.num_key_value_heads, bias=False,
                                       params_dtype=torch.bfloat16, quant_config=config,
                                       prefix=prefix + "qkv_proj")
        assert type(separate.quant_method) is type(qkv_linear.quant_method) is Fp8PtpcOnlineLinearMethod
        merged = Qwen4ExpQSAQKVIndexerLinear(qkv_linear, 640, config)
        separate.weight.weight_loader(separate.weight, idx)
        for shard, weight in enumerate((*qkv.split(qkv_linear.output_sizes), idx)):
            merged.weight.weight_loader(merged.weight, weight, shard)
        for layer in (separate, merged):
            if not getattr(layer, "_already_called_process_weights_after_loading", False):
                layer.quant_method.process_weights_after_loading(layer)
            name = layer.prefix

            def forward(x):
                out = layer(x)
                return out[0] if isinstance(out, tuple) else out

            binding = layer._fi_wq
            assert binding[1] == "qsa_index"
            x = torch.randn((9, 2056), device="cuda", dtype=torch.bfloat16)[:, :2048]
            ref, abs_sum = k30.fp64_reference(x[:8], layer)
            whole = forward(x[:8])
            for m in range(1, 9):
                rows = x[8 - m:8]
                got = forward(rows)
                k30.bits_equal(got, whole[8 - m:])
                k30.accuracy(got, ref[8 - m:], abs_sum[8 - m:])
                with flags():
                    stock = forward(rows.contiguous())
                baseline = k30.normalized_errors(stock, ref[8 - m:])
                errs = k30.normalized_errors(got, ref[8 - m:])
                assert all(a <= max(1e-4, b * 1.05) for a, b in zip(errs, baseline)), (name, m, errs, baseline)
                bf16_index = torch.nn.functional.linear(rows, idx)
                index_drift = k30.normalized_errors(got[:, -640:], bf16_index)
                assert max(index_drift) <= 0.08, (name, m, index_drift)
            with flags():
                stock = forward(x.contiguous())
            k30.bits_equal(forward(x.contiguous()), stock)
            with patch.object(envs, "VLLM_BATCH_INVARIANT", True):
                with flags():
                    stock_bi = forward(x[:4].contiguous())
                k30.bits_equal(forward(x[:4].contiguous()), stock_bi)
            graph_check(lambda: forward(x[:8]), (x,), k30.bits_equal)
            print(f"K32 GPU PASS QSA {name}: stock/FP64, M invariance and graph replay", flush=True)


def benchmark(runtime, cases, checkpoint, cubin):
    import torch
    import torch.nn.functional as F

    prefix, qkv, idx = qsa_weights(checkpoint)
    with flags():
        cutlass = k30.baseline(qkv, prefix=prefix + "qkv_proj")
    with flags(k30_on=True, FI_WQ_CLASSES="qsa", FI_WQ_CUBIN=str(cubin)):
        k30_only = k30.baseline(qkv, prefix=prefix + "qkv_proj")
        assert k30_only._fi_wq[1] == "qsa"
    with flags(qsa_on=True, FI_WQ_CUBIN=str(cubin)):
        fused = k30.baseline(torch.cat((qkv, idx)), prefix=prefix + "qkv_proj")
        assert fused._fi_wq[1] == "qsa_index"
    for _, layer in cases:
        runtime.prepare_model(layer)

    # Match K30's 256 MiB cold-weight eviction, outside the timed interval.
    eviction = torch.ones(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)
    sink = torch.empty((), device="cuda", dtype=torch.float32)

    def evict():
        torch.sum(eviction, dim=(0,), out=sink)

    for m in (1, 4, 8):
        inputs = input_rows(m)
        x = inputs[1].contiguous()
        site_savings = {}
        for label, layer in cases:
            def work():
                return run_hc(layer, label, inputs)

            with flags():
                stock = k30.graph_times(work, evict)
            with flags(k30_on=True):
                before = k30.graph_times(work, evict)
            with flags(k30_on=True, hc_on=True):
                after = k30.graph_times(work, evict)
            site_savings[label] = before[0] - after[0]
            print(f"K32 BENCH HC {label} M={m} cold_us median/p95 "
                  f"stock={stock} k30={before} k32={after} saved_vs_k30={before[0] - after[0]:+.3f}",
                  flush=True)

        def qsa_work(arm):
            if arm is fused:
                return arm(x)
            return arm(x), F.linear(x, idx)

        times = []
        for arm in (cutlass, k30_only, fused):
            with flags(k30_on=arm is k30_only, qsa_on=arm is fused):
                times.append(k30.graph_times(lambda: qsa_work(arm), evict))
        hc_step = 40 * (site_savings["attn"] + site_savings["moe"]) + site_savings["final"]
        qsa_step = 10 * (times[1][0] - times[2][0])
        print(f"K32 BENCH EXTRAPOLATED M={m} saved_us_per_target_step "
              f"hc={hc_step:+.1f} qsa={qsa_step:+.1f}", flush=True)
        print(f"K32 BENCH QSA 9216+640->9856 M={m} cold_us median/p95 "
              f"stock={times[0]} k30={times[1]} k32={times[2]} "
              f"saved_vs_k30={times[1][0] - times[2][0]:+.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="run SM120 correctness and graph gates")
    parser.add_argument("--bench", action="store_true", help="run cold-weight checkpoint microbenchmarks")
    parser.add_argument("--model-dir", type=Path, help="local BF16 Qwen4 checkpoint for GPU modes")
    parser.add_argument("--cubin", type=Path, default=REVIEW / k30.CUBIN)
    args = parser.parse_args()
    if args.cpu or not (args.compose or args.gpu or args.bench):
        test_cpu_reference()
        test_cpu_qsa()
        test_cpu_packing()
        test_cpu_installer()
        test_cpu_graph_check_restores_input()
    if args.compose:
        compose()
    if args.gpu or args.bench:
        if args.model_dir is None or not args.model_dir.is_dir():
            parser.error("GPU modes require --model-dir pointing to a local BF16 checkpoint")
        from vllm.model_executor.layers.quantization.online import fi_k32 as runtime
        cubin = compile_cubin(ROOT / "engine/kernels/fi_wq_skinny.cu", args.cubin, HC_SYMBOLS).resolve()
        with flags(hc_on=True, FI_WQ_CUBIN=str(cubin)), k30.vllm_context(args.model_dir.resolve()):
            checkpoint = k30.Checkpoint(args.model_dir)
            cases = list(hc_cases(checkpoint))
            if args.gpu:
                hc_gate(runtime, cases)
                qsa_gate(checkpoint, cubin)
            if args.bench:
                benchmark(runtime, cases, checkpoint, cubin)


if __name__ == "__main__":
    main()
