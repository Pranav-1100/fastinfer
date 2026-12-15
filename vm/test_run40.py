"""CPU verification for run40 packing, launch composition and phase ordering."""
import ast
import gzip
import json
import logging
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from run39_hc_quant import dequantize, quantize
from run40_hc_gate import PARITY_LIMIT, VERIFY_ROWS, all_mixers, parity_passes, triton_oracle
from run40_hc_int8g64 import enabled, pack
from test_dflash_width import WidthPolicy, runtime as width_runtime
from test_run31_profile import ROOT, VM, historical_launcher, launcher_assets
from test_run36_patches_cpu import archive, run_patch
from test_run37 import base_configs
from test_run38 import namespace as run38_namespace

RUN40_LOGS = ROOT / "out/res_g4v40/runs"
requires_run40_logs = pytest.mark.skipif(
    not RUN40_LOGS.is_dir(), reason="requires archived run40 logs"
)


def test_packed_shape_and_scale_addressing():
    # Distinct per-output peaks and adjacent groups expose wrong row or K offsets.
    shape = (3, 256)
    seed = np.arange(-32, 32, dtype=np.float32)
    weights = (np.arange(1, 13, dtype=np.float32).reshape(3, 4, 1) * seed).reshape(shape)
    weights[0, :64] = 0
    codes, scales = pack(weights[:, ::-1])
    assert codes.shape == shape and scales.shape == (3, 4)
    assert codes.dtype == np.int8 and scales.dtype == np.float32
    assert codes.flags.c_contiguous and scales.flags.c_contiguous
    assert scales[0, 3] == 1 and not codes[0, 192:].any()
    n, k = np.indices(shape)
    offsets = n * (shape[1] // 64) + k // 64
    flat = codes.astype(np.float32) * scales.ravel()[offsets]
    np.testing.assert_array_equal(flat, dequantize(*quantize(weights[:, ::-1], "int8")))
    # Exercise both production load layouts, including merged down padding.
    for rows, cols in ((272, 8192), (256, 8192), (8192, 256)):
        weights = np.random.default_rng(40).normal(size=(rows, cols)).astype(np.float32)
        codes, scales = pack(weights)
        packed = codes.reshape(rows, -1, 64).astype(np.float32) * scales[..., None]
        expected_codes, expected_scales = quantize(weights, "int8")
        np.testing.assert_array_equal(codes, expected_codes.reshape(rows, cols))
        np.testing.assert_array_equal(scales, expected_scales[..., 0])
        np.testing.assert_array_equal(packed.reshape(rows, cols), dequantize(expected_codes, expected_scales))


@pytest.mark.parametrize("env,expected", [
    ({}, False),
    ({"FI_HC_INT8G64": "0", "FI_HC_TRITON120": "1"}, False),
    ({"FI_HC_INT8G64": "1", "FI_HC_TRITON120": "1"}, True),
])
def test_flag(env, expected):
    assert enabled(env) is expected


@pytest.mark.parametrize("env", [
    {"FI_HC_INT8G64": "1"},
    {"FI_HC_INT8G64": "1", "FI_HC_TRITON120": "0"},
    {"FI_HC_INT8G64": "yes", "FI_HC_TRITON120": "1"},
    {"FI_HC_INT8G64": ""},
])
def test_bad_flag(env):
    with pytest.raises(ValueError):
        enabled(env)


def test_triton_oracle_models_bf16_boundaries(monkeypatch):
    # An FP32 emulation of the Triton down epilogue and up gate must sit within one output ulp of
    # the INT8 oracle, at the BF16 boundaries the kernels round at (down accumulator, gate logits).
    monkeypatch.syspath_prepend(str(ROOT / "reference/kernel32"))
    from hc_reference import bf16, hc

    rng = np.random.default_rng(40)
    down = bf16(dequantize(*quantize(rng.normal(0, 0.02, (272, 8192)).astype(np.float32), "int8")))
    up = bf16(dequantize(*quantize(rng.normal(0, 0.15, (8192, 256)).astype(np.float32), "int8")))
    down[260:] = 0
    norm = rng.normal(0, 0.1, 8192).astype(np.float32)
    for m, inject in ((1, True), (8, True), (3, False)):
        res = bf16(rng.normal(size=(m, 8192)).astype(np.float32))
        _, mixed, injection = triton_oracle(res, norm, down, up, inject=inject, stock_final=not inject, eps=1e-6)
        x, _, stock_injection = hc(res, norm, down, up, inject=inject, eps=1e-6)
        xn = bf16(x.reshape(m, 4, 2048) / np.sqrt(np.mean(x.reshape(m, 4, 2048) ** 2, -1, keepdims=True) + 1e-6)
                  * (1 + norm.astype(np.float64).reshape(-1, 2048))).reshape(m, 8192)
        z = bf16(xn @ down.T.astype(np.float32))[:, :256] / 4
        u = bf16(bf16(z / (1 + np.exp(-z))) @ up.T.astype(np.float32))
        emulated = bf16((xn.reshape(m, 4, 2048) / (1 + np.exp(-u.reshape(m, 4, 2048)))).sum(1) / 4)
        assert np.abs(emulated - mixed).max() <= 2 ** -7 * np.abs(mixed).max()
        assert (injection is None) is (stock_injection is None) is (not inject)
    assert PARITY_LIMIT < 0.01


def test_gate_covers_all_mixers_and_c32_rows():
    mixes = list(all_mixers())
    assert len(mixes) == len({site for site, _, _ in mixes}) == 81
    assert len({p.weight_keys for _, d, u in mixes for p in (d, u)}) == 162
    assert list(VERIFY_ROWS) == list(range(1, 257))


@requires_run40_logs
@pytest.mark.parametrize("arm", ["N1", "INT8"])
def test_kl_audit_replays_run40_logs(arm, tmp_path, monkeypatch, caplog):
    ns = run38_namespace(tmp_path)
    node = next(n for n in ast.parse((VM / "smoke_vllm.py").read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "run40_audit")
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<run40 audit>", "exec"), ns)
    configs = base_configs(ns)
    # Match run31_k30_prepare's successful environment update without building a cubin.
    configs[0]["env"].update(configs[0]["k30_env"])
    cfg = ns["run38_configs"](*configs)["N1"]
    cfg["env"]["FI_HC_INT8G64"] = str(int(arm == "INT8"))

    path = tmp_path / "server.log"
    original = (RUN40_LOGS / f"run40_kl_{arm}.server.log").read_text(errors="replace")
    status = [json.loads(line) for line in (RUN40_LOGS / "run40_status.jsonl").read_text().splitlines()]
    failure = next(row["reason"] for row in status if row["stage"] == f"kl_{arm}")
    marker = failure.removesuffix(" disagrees with recipe")
    assert marker not in original
    assert "FI_DFL_WIDTH final request=_warmup_0_ floor=calib" in original
    path.write_text(original)
    with pytest.raises(ValueError, match="FI_DFL_WIDTH cost table disagrees"):
        ns["run40_audit"](cfg, path)

    monkeypatch.setenv("FI_PLAN", "run40")
    for flag in ("FI_DFL_WIDTH_MS", "FI_DFL_WIDTH_FLOOR"):
        monkeypatch.setenv(flag, cfg["env"][flag])
    logger = logging.getLogger("run40.width")
    monkeypatch.setitem(width_runtime, "logger", logger)
    with caplog.at_level(logging.INFO, logger=logger.name):
        WidthPolicy("auto", None)
    assert caplog.messages == [marker]
    path.write_text(f"{marker}\n{original}")
    audit = ns["run40_audit"](cfg, path)
    assert audit["FI_DFL_WIDTH_MS"] == marker
    assert audit["packed_hc_matrices"] == (162 if arm == "INT8" else 0)

    wrong_table = marker.replace("5.0,", "5.1,")
    for bad_markers in (marker.replace("floor=calib", "floor=off"), wrong_table, f"{marker}\n{wrong_table}"):
        path.write_text(f"{bad_markers}\n{original}")
        with pytest.raises(ValueError, match="FI_DFL_WIDTH cost table disagrees"):
            ns["run40_audit"](cfg, path)
    path.write_text(f"{marker}\n{original}")
    del cfg["env"]["FI_DFL_WIDTH_MS"]
    with pytest.raises(ValueError, match="FI_DFL_WIDTH cost table disagrees"):
        ns["run40_audit"](cfg, path)


@requires_run40_logs
def test_parity_limit_replays_run40_errors():
    rows = [json.loads(line) for line in (RUN40_LOGS / "run40_hc_parity.jsonl").read_text().splitlines()]
    errors = [row["max_normalized"] for row in rows]
    assert len(errors) == 20_736
    assert sum(error > 2 ** -8 for error in errors) == 133
    assert all(parity_passes([error]) for error in errors)
    assert parity_passes([PARITY_LIMIT])
    assert not parity_passes([0.0, None])
    assert not parity_passes([0.0, float("inf")])


@pytest.mark.parametrize("axis", [0, 1], ids=["scale-row", "scale-group"])
def test_parity_rejects_wrong_scale_index(axis):
    weights = np.repeat([[0.125, 0.25], [0.375, 0.5]], 64, axis=1).astype(np.float32)
    codes, scales = pack(weights)
    x = np.zeros((54, 128), dtype=np.float32)
    x[:, 0] = 1
    expected = x @ dequantize(*quantize(weights, "int8")).T
    wrong_weights = dequantize(codes.reshape(2, 2, 64), np.roll(scales, 1, axis=axis)[..., None])
    normalized = float(np.abs(x @ wrong_weights.T - expected).max() / np.abs(expected).max())
    assert normalized > 0.01
    assert not parity_passes([0.0, normalized])


def test_hard_cap():
    runner = (VM / "smoke_vllm.py").read_text()
    source = runner.split("T_START = time.time()", 1)[1].split('FI = "/content/fi"', 1)[0]
    for supplied, expected in (("118", 2700), ("24", 1440)):
        ns = {"os": SimpleNamespace(environ={"FI_PLAN": "run40", "FI_DEADLINE_MIN": supplied})}
        exec(source, ns)
        assert ns["DEADLINE_S"] == expected
        assert ns["PUBLIC_PLANS"]


def test_launcher_assets():
    launcher = historical_launcher("run40b").read_text()
    runner = (VM / "smoke_vllm.py").read_text()
    assert launcher.startswith("import os\nos.environ.setdefault('FI_PLAN', 'run40')\n"
                               "os.environ.setdefault('FI_DEADLINE_MIN', '45')\n")
    assert launcher.endswith(runner)
    assert not (VM / "READY_g4v40b").exists()
    assets = launcher_assets("run40b")
    for name in ("run40_hc_gate.py", "run40_hc_int8g64.py", "run39_hc_quant.py", "run39_hc_gate.py",
                 "patch_vllm_run40.py", "patch_vllm_dflash_width.py"):
        assert assets[name] == (VM / name).read_bytes()
    for name in ("fixtures/ninfer_jsonl.json", "fixtures/basalt_bench.json", "basaltbench.py"):
        assert assets[name] == (ROOT / "bench" / name).read_bytes()
    assert gzip.decompress(assets["qual_ref_bf16.jsonl.gz"]) == (
        ROOT / "out/run25_g4/runs/qual_q_bf16/ref.jsonl").read_bytes()


def test_pinned_overlays_reapply(tmp_path):
    archive(tmp_path)
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    for name, data in launcher_assets("run40b").items():
        if name.startswith(("patch_vllm_", "fi_", "run39_", "run40_")):
            (overlays / name).write_bytes(data)
    changes = (
        "models/qwen4_exp/nvidia/hyperconnection.py",
        "models/qwen4_exp/nvidia/ops/hc.py",
        "model_executor/model_loader/utils.py",
        "model_executor/layers/fused_moe/moe_align_block_size.py",
    )
    stack = sorted(overlays.glob("patch_vllm_*.py"))
    for overlay in stack:
        run_patch(overlay, tmp_path)
    snapshot = [(tmp_path / "vllm" / name).read_text() for name in changes]
    assert all("run40" in s.lower() or "FI_HC_INT8G64" in s for s in snapshot)
    for overlay in stack:
        run_patch(overlay, tmp_path)
    assert snapshot == [(tmp_path / "vllm" / name).read_text() for name in changes]


@pytest.mark.parametrize("gate_status", ["PASS", "FAIL"])
def test_runner_gates_before_abba_and_writes_partial_comparison(tmp_path, gate_status):
    node = ast.parse((VM / "smoke_vllm.py").read_text())
    names = {"run40_execute", "run38_compare", "run38_measurements", "run40_report"}
    nodes = [n for n in node.body if (
        isinstance(n, ast.FunctionDef) and n.name in names
        or isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("RUN40_ORDER", "RUN40_LADDER")
    )]
    calls = []
    n1 = dict(needs=["n1_patch"], recipe="N1", env={})

    def phase(cfg, label, **_):
        calls.append(label)
        return dict(stage=f"hc_{label}", status=gate_status if label == "parity" else "PASS")

    def quality(arms):
        assert arms["N1"]["env"]["FI_HC_INT8G64"] == "0"
        assert arms["INT8"]["env"]["FI_HC_INT8G64"] == "1"
        calls.append("quality")
        return dict(stage="kl_gate", status="PASS")

    def speed(cfg, label, *_args, **_kwargs):
        calls.append(label)
        return dict(audit={}, points={})

    ns = dict(DEADLINE_S=2700, PATCHED={"n1_patch", "patch_vllm_run40"},
              RUN=tmp_path, Path=Path, json=json, log=Mock(), mean=mean,
              run38_configs=lambda *_: {"N1": dict(n1, env={})},
              run38_download=lambda *_, **_kw: None, run31_k30_prepare=lambda *_, **_kw: True,
              run40_hc_phase=phase, run40_quality=quality, run40_speed=speed,
              run_path=lambda _: dict(scrape=None, SPEC=()), FI="/content/fi")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<run40 runner>", "exec"), ns)
    ns["run40_execute"](({}, None, None))
    expected = ["parity", "drift", "quality"]
    if gate_status == "PASS":
        expected += ["N1_1", "INT8_1", "INT8_2", "N1_2", "micro"]
    assert calls == expected
    report = ns["json"].loads((tmp_path / "run40_comparison.json").read_text())
    assert set(report) == {"conv", "prose", "greedy_c1", "greedy_c8", "greedy_c32"}
    assert all(p["status"] == "INCOMPLETE" for p in report.values())
