"""Numerical and pinned-source CPU regression tests for K30."""
import ast
import json
from pathlib import Path
import os
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "engine/kernels"), str(ROOT / "vm")]
from fi_k30 import (  # noqa: E402
    DEFAULT_PLANS, HC_SYMBOLS, PROBE, Plan, SYMBOLS, apply, check_ptxas, classify, compile_cubin, prepare, select_plan,
)
from test_k30 import gate_projections, hc_projections, target_projections  # noqa: E402
from patch_vllm_k30 import CLASS, LOADER, TARGET, transform  # noqa: E402
from reference import ORDER, bf16_bits, decode_e4m3, emulate, fragment_maps, from_bf16  # noqa: E402

PIN = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"
REPO = ROOT / "ref_repos/vllm"
VM = ROOT / "vm"
GIT = ["git", "-C", str(REPO)]


def cpu_math():
    seen = set()
    for q in range(4):
        a, b = fragment_maps(q)
        assert set(a) == {(r, k) for r in range(16) for k in range(16)}
        assert set(b) == {(t, k) for t in range(8) for k in range(16)}
        assert all(a[r, k] == b[t, k] for r in range(16) for t in range(8) for k in range(16))
        assert len(set(ORDER[q])) == 16 and not seen.intersection(ORDER[q])
        seen.update(ORDER[q])
    assert seen == set(range(64))

    rng = np.random.default_rng(30)
    for n, k, plan in ((64, 128, Plan(1, 1)), (64, 256, Plan(4, 1)),
                       (64, 1024, Plan(4, 4)),
                       (64, 512, Plan(4, 2)), (64, 512, Plan(1, 8)),
                       (64, 768, Plan(1, 1))):
        codes = rng.integers(0, 256, (n, k), dtype=np.uint8)
        codes[(codes & 127) == 127] = 0
        x = bf16_bits(rng.standard_normal((16, k)))
        scale = rng.uniform(0.001, 0.03, n).astype(np.float32)
        reference = (from_bf16(x).astype(np.float64) @ decode_e4m3(codes).astype(np.float64).T) * scale
        np.testing.assert_allclose(emulate(x, codes, scale, plan, exact=True), reference,
                                   rtol=1e-12, atol=1e-13)
        actual = emulate(x, codes, scale, plan)
        expected = from_bf16(bf16_bits(reference))
        bound = np.exp2(np.floor(np.log2(np.maximum(np.abs(reference), 2.0**-126))) - 7)
        error = np.abs(from_bf16(actual) - expected)
        assert np.all(error <= bound)
        for m in range(1, 17):
            np.testing.assert_array_equal(actual[:m], emulate(x[:m], codes, scale, plan))

        # Integer products and power-of-two scales make every intermediate exact.
        # This checks ordered accumulation and the epilogue bit-for-bit.
        x_exact = bf16_bits(rng.integers(-3, 4, (4, k)).astype(np.float32))
        simple_codes = rng.choice(np.array([0, 0x38, 0x40, 0xB8, 0xC0], np.uint8), size=(n, k))
        exact_scale = np.full(n, 1 / 8, np.float32)
        want = bf16_bits((from_bf16(x_exact) @ decode_e4m3(simple_codes).T) * exact_scale)
        np.testing.assert_array_equal(emulate(x_exact, simple_codes, exact_scale, plan), want)
    print("K30 CPU PASS lane mapping, FP64 contraction, BF16 rounding and batch invariance")


def cpu_codes():
    idx = np.arange(256, dtype=np.uint8)
    decoded = decode_e4m3(idx)
    finite = (idx & 127) != 127
    assert np.array_equal(np.isnan(decoded), ~finite)
    assert np.array_equal(np.signbit(decoded[finite]), idx[finite] >= 128)
    assert decoded[1] == 2**-9 and decoded[126] == 448
    # The FP16 bridge must also preserve the signed zero and all subnormals.
    recovered = from_bf16(bf16_bits(decoded.astype(np.float16).astype(np.float32)))
    np.testing.assert_array_equal(recovered[finite].view(np.uint32), decoded[finite].view(np.uint32))
    assert np.all(np.isnan(recovered[~finite]))
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        print("K30 CPU SKIP torch FP8 parity (torch unavailable)")
        return False
    raw = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    fp8 = raw.view(torch.float8_e4m3fn)
    actual = fp8.to(torch.bfloat16)
    bits = actual.view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(bits[finite], bf16_bits(decoded)[finite])
    assert torch.isnan(actual[~finite]).all()
    np.testing.assert_array_equal(actual.to(torch.float8_e4m3fn).view(torch.uint8).numpy()[finite], idx[finite])
    print("K30 CPU PASS torch parity and finite-code round trip")
    return True


def cpu_config():
    for (n, k), plan in DEFAULT_PLANS.items():
        assert plan.valid(n, k)
        assert plan.grid(n) == (n // (64 // plan.kw), plan.splits)
        assert plan.scratch(n) == (((plan.splits, 16, n), (n // 16,)) if plan.splits > 1
                                   else (None, None))
    assert select_plan(1536, 2048) == Plan(4, 4)
    for k, splits in ((5120, 1), (6144, 2), (7168, 1), (9216, 1), (10240, 2)):
        assert select_plan(2048, k) == Plan(4, splits)
    for n in (272, 320):
        assert select_plan(n, 8192) == Plan(4, 8)
    assert classify("model.layers.3.self_attn.qkv_proj", 9856, 2048) == "qsa"
    assert select_plan(132, 2048) is None and select_plan(64, 768, {(64, 768): Plan(4, 1)}) is None
    assert classify("language_model.model.layers.0.linear_attn.out_proj", 2048, 4096) == "gdn"
    assert classify("language_model.model.layers.3.self_attn.o_proj", 2048, 4096) == "qsa"
    assert classify("language_model.model.layers.0.mlp.shared_expert.gate_up_proj", 1024, 2048) == "shared"
    assert classify("model.layers.41.self_attn.o_proj", 2048, 4096) == "draft"
    assert classify("language_model.lm_head", 248320, 2048) == "head"
    assert classify("model.layers.0.attn_hyper_connection.input_mix_weight_up", 8192, 256) == "hc"
    assert classify("model.layers.3.self_attn.other", 2048, 4096) is None

    resource_log = "\n".join(f"ptxas info    : Compiling entry function '{s}' for 'sm_120a'\n"
                             "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                             "ptxas info    : Used 122 registers" for s in SYMBOLS.values())
    check_ptxas(resource_log)
    for invalid in (resource_log.replace("122", "129"), resource_log.replace("0 bytes spill loads", "4 bytes spill loads"),
                    resource_log.replace("0 bytes stack frame", "8 bytes stack frame"),
                    resource_log[(resource_log.index("\n") + 1):]):
        try:
            check_ptxas(invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted a bad ptxas report")
    with patch("fi_k30.shutil.which", return_value=None):
        try:
            compile_cubin("unused.cu", "unused.cubin")
        except RuntimeError as exc:
            assert "nvcc unavailable" in str(exc)
        else:
            raise AssertionError("accepted a missing nvcc")

    metadata = json.loads((ROOT / "qwen4_tensors.json").read_text())
    body = target_projections()
    assert len(body) == 160 and sum(p.n * p.k for p in body) == 1_405_091_840
    for projection in [*body, *gate_projections(), *hc_projections(range(40))]:
        shapes = [metadata[key][-1] for key in projection.weight_keys]
        assert sum(n for n, _ in shapes) + projection.padding == projection.n
        assert all(k == projection.k for _, k in shapes)
    print("K30 CPU PASS plans, class dispatch, real checkpoint layouts and build error handling")


def patch_test():
    source = subprocess.check_output([*GIT, "show", f"{PIN}:vllm/{TARGET}"], text=True,
                                     stdin=subprocess.DEVNULL)
    updated = transform(source)
    assert transform(updated) == updated
    with tempfile.TemporaryDirectory(prefix="fi-k30-patch-") as directory:
        root = Path(directory) / "vllm"
        (root / TARGET).parent.mkdir(parents=True)
        (root / TARGET).write_text(source)
        command = [sys.executable, str(VM / "patch_vllm_k30.py"), "--root", str(root)]
        subprocess.run([*command, "--check"], check=True, stdin=subprocess.DEVNULL)
        assert (root / TARGET).read_text() == source and not (root / LOADER).exists()
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
        assert (root / TARGET).read_text() == updated
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)

    tree = ast.parse(updated)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == CLASS)
    selected = [node for node in tree.body if isinstance(node, (ast.Import, ast.FunctionDef))
                and (isinstance(node, ast.FunctionDef) and node.name == "_fi_k30_enabled"
                     or isinstance(node, ast.Import) and any(alias.asname == "_fi_k30_os" for alias in node.names))]
    cls.body = [m for m in cls.body if isinstance(m, ast.FunctionDef)
                and m.name in ("process_weights_after_loading", "apply")]
    cls.bases, cls.name = [], "TestLinear"
    fake_torch = SimpleNamespace(nn=SimpleNamespace(Module=object), Tensor=object,
                                 compiler=SimpleNamespace(is_compiling=lambda: False))
    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    env = {"Module": object, "torch": fake_torch, "__package__": "k30test",
           "envs": envs, "CutlassFp8LinearKernel": object}
    exec(compile(ast.Module(body=[*selected, cls], type_ignores=[]), "<hooks>", "exec"), env)
    method = env["TestLinear"]()
    calls = []
    method._fi_k30_stock_process_weights_after_loading = lambda layer: calls.append(layer)
    method._fi_k30_stock_apply = lambda *args: args
    layer = SimpleNamespace(_fi_wq=object())
    with patch.dict(os.environ, {"FI_K30": "0", "FI_WQ_SKINNY": "1"}):
        assert not env["_fi_k30_enabled"]()
        method.process_weights_after_loading(layer)
        assert calls == [layer]
        assert layer._fi_wq is None
        assert method.apply(layer, "x", "bias") == (layer, "x", "bias")
    runtime = ModuleType("k30test.fi_k30")
    def prepare_stub(method, layer, bi, backend):
        calls.append((method, layer, bi, backend))
        layer._fi_wq = object()

    runtime.prepare = prepare_stub
    runtime.apply = lambda layer, binding, x, bias, bi: None if bias or bi else "k30"
    with (patch.dict(os.environ, {"FI_K30": "1", "FI_WQ_SKINNY": "0"}),
          patch.dict(sys.modules, {runtime.__name__: runtime})):
        assert env["_fi_k30_enabled"]()
        method.process_weights_after_loading(layer)
        assert calls[-2:] == [layer, (method, layer, False, object)]
        assert method.apply(layer, "x") == "k30"
        assert method.apply(layer, "x", "bias") == (layer, "x", "bias")
        envs.VLLM_BATCH_INVARIANT = True
        assert method.apply(layer, "x") == (layer, "x", None)
    print("K30 CPU PASS pinned patch anchors, dry-run, idempotency and stock opt-out")


def binding_test():
    weight, scale = object(), object()
    linear = SimpleNamespace(weight=weight, k=2048, n=248320)
    binding = (linear, "head", 8, scale)
    # A copied binding must reject either a replacement weight or scale, even
    # before inspecting the activation or accessing the CUDA launcher.
    for proxy in (SimpleNamespace(weight=object(), weight_scale=scale),
                  SimpleNamespace(weight=weight, weight_scale=object())):
        assert apply(proxy, binding, object(), None, False) is None
    layer = SimpleNamespace(weight=weight, weight_scale=scale, _fi_wq=binding)
    with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
        prepare(None, layer, True, None)
    assert layer._fi_wq is None
    print("K30 CPU PASS copied binding rejection and stale binding cleanup")


def cuda_frontend_test():
    candidates = (shutil.which("clang++"), "/opt/homebrew/opt/llvm/bin/clang++",
                  "/usr/local/opt/llvm/bin/clang++")
    clang = None
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            targets = subprocess.run([candidate, "--print-targets"], capture_output=True,
                                     text=True, stdin=subprocess.DEVNULL)
            if targets.returncode == 0 and "nvptx64" in targets.stdout:
                clang = candidate
                break
    if clang is None:
        print("K30 CPU SKIP CUDA front end (Clang with NVPTX target unavailable)")
        return False
    # These declarations let Clang instantiate the real .cu without a toolkit.
    # They cannot validate CUDA library ABI, ptxas resources or device behavior.
    header = """#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
#define __launch_bounds__(t, b) __attribute__((launch_bounds(t, b)))
struct uint4 { unsigned x, y, z, w; };
struct __nv_bfloat16 { unsigned short raw; };
__device__ __nv_bfloat16 __float2bfloat16_rn(float);
__device__ float __bfloat162float(__nv_bfloat16);
__device__ float __expf(float);
__device__ float rsqrtf(float);
__device__ float fmaf(float, float, float);
__device__ float __shfl_sync(unsigned, float, int, int);
__device__ float __shfl_down_sync(unsigned, float, unsigned);
__device__ void __syncwarp();
__device__ void __threadfence();
__device__ unsigned atomicExch(unsigned*, unsigned);
"""
    source = ROOT / "engine/kernels/fi_wq_skinny.cu"
    with tempfile.TemporaryDirectory(prefix="fi-k30-clang-") as directory:
        Path(directory, "cuda_bf16.h").write_text(header)
        for minor, instruction in ((0, "cvt.rn.f16x2.e4m3x2"), (2, "cvt.rn.bf16x2.e4m3x2")):
            command = [clang, "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_120",
                       "-nocudainc", "-nocudalib", "-I", directory, "-std=c++17", "-O2", "-S",
                       "-D__CUDACC_VER_MAJOR__=13", f"-D__CUDACC_VER_MINOR__={minor}",
                       str(source), "-o", "-"]
            ptx = subprocess.check_output(command, text=True, stdin=subprocess.DEVNULL)
            assert all(f".entry {symbol}(" in ptx for symbol in (*SYMBOLS.values(), PROBE, *HC_SYMBOLS))
            assert instruction in ptx
    print("K30 CPU PASS clang CUDA front end and PTX emission (CUDA 13.0 bridge, 13.2 native)")
    return True


def composition_test():
    patches = sorted(VM.glob("patch_vllm_*.py"))
    with tempfile.TemporaryDirectory(prefix="fi-k30-compose-") as directory:
        root = Path(directory) / "vllm"
        archive = Path(directory) / "pin.tar"
        with archive.open("wb") as stream:
            subprocess.run([*GIT, "archive", PIN, "vllm"], stdout=stream, check=True,
                           stdin=subprocess.DEVNULL)
        with tarfile.open(archive) as stream:
            stream.extractall(directory, filter="data")

        def snapshot():
            return {p.relative_to(root): p.read_bytes() for p in root.rglob("*.py")}

        original = snapshot()
        env = {**os.environ, "PYTHONPATH": directory, "PYTHONDONTWRITEBYTECODE": "1"}
        for attempt in (1, 2):
            for installer in patches:
                result = subprocess.run([sys.executable, str(installer)], cwd=directory, env=env,
                                        stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert result.returncode == 0, (installer.name, result.stdout, result.stderr)
                if attempt == 2 and installer.name == "patch_vllm_k30.py":
                    assert "Already patched" in result.stdout
            print(f"K30 COMPOSE PASS pass={attempt} patches={len(patches)}")
            if attempt == 1:
                once = snapshot()
        assert once == snapshot()
        changed = [path for path, contents in once.items() if original.get(path) != contents]
        assert TARGET in changed and LOADER in changed
        for index, path in enumerate(changed):
            py_compile.compile(str(root / path), str(Path(directory) / f"{index}.pyc"), doraise=True)
        print(f"K30 COMPOSE PASS idempotency and py_compile files={len(changed)}")


def cpu_test(require_torch=False):
    cpu_math()
    have_torch = cpu_codes()
    cpu_config()
    patch_test()
    binding_test()
    cuda_frontend_test()
    if require_torch and not have_torch:
        raise RuntimeError("torch is required for the full CPU gate")


def test_math():
    cpu_math()


def test_fp8_codes():
    if not cpu_codes():
        import pytest

        pytest.skip("PyTorch unavailable")


def test_plans():
    cpu_config()


def test_patch():
    patch_test()
    binding_test()


def test_cuda_frontend():
    if not cuda_frontend_test():
        import pytest

        pytest.skip("Clang with NVPTX target unavailable")
