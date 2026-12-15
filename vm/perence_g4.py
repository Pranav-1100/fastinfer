"""Build and benchmark the pinned Perence PRO 6000 checkout on a single Colab G4 VM.

Make a one-cell launcher from the fastinfer root with:
  FI_EXTRA_BENCH=fixtures/ninfer_jsonl.json FI_EXTRA_VM=qual_ref_bf16.jsonl \\
    python3 build_launcher.py vm/perence_g4.py /tmp/perence_launcher.py
Or run this file on the VM with the repo's bench/ next to vm/ (or the benchmark
inputs staged in /content/fi). For optional BF16 text parity, stage
/content/fi/qual_ref_bf16.jsonl or set FI_EXTRA_VM / FI_QUAL_REF_BF16 when building.

Builds the dedicated perence-pro6000 binary and wide-L2 sm_120a cubin
(crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu with -DQWEN4_WIDE_L2_SM120A
and -DQWEN4_ENABLE_PDL) for RTX PRO 6000 Blackwell Server Edition (188 SMs,
128 MiB L2, 96 GB GDDR7). Leaves perence-pro6000's 21 hardware env defaults
intact (including the 188-SM Green Context ladder, which degrades gracefully if
unsupported by the driver) and runs with --l2-arena-mode ssm-only and
--max-concurrent-slots 64 (--max-seq-len 1048576 on the default FP8 KV variant;
single-user only on the --kv-dtype bf16 variant).
"""

import base64
from contextlib import contextmanager
import gzip
import http.client
import json
import math
import os
import re
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request


FI = Path("/content/fi")
REPO = "https://github.com/PcificLtd/perence.git"
COMMIT = "c1e4bd91d4b9ea42cc091aed5f5f1dca49abd97b"
RUST_VERSION = "1.100.1"
MODEL = "RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REV = "b5e5f103d0413640b83981af5b9cb932fd0e6d53"
DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REV = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
MODEL_ID = "qwen4"
FIXTURE_REL = Path("fixtures/ninfer_jsonl.json")
BENCH_FIXTURE_REL = Path("bench") / FIXTURE_REL
INPUTS = ("fastbench.py", "concbench.py", "qualbench.py", "prompts_smoke.jsonl", str(FIXTURE_REL))
REF_NAME = "qual_ref_bf16.jsonl"
CUDA_REPO = "https://developer.download.nvidia.com/compute/cuda/repos"
COMPAT_DEB = "cuda-compat-13-2_595.91.07-1ubuntu1_amd64.deb"
COMPAT_LIB = Path("/opt/compat/usr/local/cuda-13.2/compat")


def positive_env(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def heartbeat(stop):
    path = FI / "heartbeat"
    temp = path.with_suffix(".tmp")
    while not stop.is_set():
        temp.write_text(str(int(time.time())))
        temp.replace(path)
        stop.wait(30)


def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def stage_inputs(log):
    files = globals().get("FILES", {})  # injected by build_launcher.py
    local_bench = Path(globals().get("__file__", "vm/perence_g4.py")).resolve().parents[1] / "bench"
    for name in INPUTS:
        dest = FI / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name in files:
            dest.write_bytes(base64.b64decode(files[name]))
        elif (local_bench / name).is_file():
            shutil.copyfile(local_bench / name, dest)
        elif (FI / "bench" / name).is_file():
            shutil.copyfile(FI / "bench" / name, dest)
        elif not dest.is_file():
            raise FileNotFoundError(f"Missing {dest}; stage it or use build_launcher.py")
    bench_fixture = FI / BENCH_FIXTURE_REL
    bench_fixture.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FI / FIXTURE_REL, bench_fixture)
    ref = FI / REF_NAME
    try:
        if REF_NAME in files:
            ref.write_bytes(base64.b64decode(files[REF_NAME]))
        elif REF_NAME + ".gz" in files:
            ref.write_bytes(gzip.decompress(base64.b64decode(files[REF_NAME + ".gz"])))
        elif (local_bench / REF_NAME).is_file():
            shutil.copyfile(local_bench / REF_NAME, ref)
    except (OSError, ValueError, EOFError) as exc:
        log("OPTIONAL BF16 reference staging failed", repr(exc))


class Run:
    def __init__(self, output, log_file, start):
        self.out = output
        self.log_file = log_file
        self.deadline = start + 60 * positive_env("FI_DEADLINE_MIN", "118")
        self.conc_duration = positive_env("FI_CONC_DUR", "90")
        self.venv = FI / ".perence-venv"
        self.python = self.venv / "bin/python"
        self.src = FI / "perence-src"
        self.cubin = self.src / "target/qwen4_sm120a.cubin"
        self.server = self.src / "target/release/perence-pro6000"
        self.env = dict(os.environ, CARGO_HOME=str(FI / ".perence-cargo"),
                        RUSTUP_HOME=str(FI / ".perence-rustup"))
        self.cargo = Path(self.env["CARGO_HOME"]) / "bin/cargo"

    def log(self, *items, timestamp=True):
        line = " ".join(map(str, items))
        if timestamp:
            line = time.strftime("%H:%M:%S ") + line
        print(line, flush=True)
        self.log_file.write(line + "\n")

    def left(self):
        return self.deadline - time.monotonic()

    @contextmanager
    def process(self, args, *, cwd=None, env=None, output=None):
        if self.left() <= 0:
            raise TimeoutError("global deadline reached")
        args = [str(arg) for arg in args]
        self.log("$", shlex.join(args))
        proc = subprocess.Popen(args, cwd=cwd, env=self.env if env is None else env,
                                stdout=output or self.log_file, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            yield proc
        finally:
            stop_group(proc)

    def command(self, args, *, timeout, check=True, **kwargs):
        if self.left() <= 0 and not check:
            self.log("SKIP", args[0], "(global deadline)")
            return 124
        try:
            with self.process(args, **kwargs) as proc:
                status = proc.wait(timeout=max(0, min(timeout, self.left())))
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            self.log("TIMEOUT", args[0], str(exc))
            status = 124
        except OSError as exc:
            self.log("COMMAND ERROR", args[0], str(exc))
            status = 127
        if check and status:
            raise RuntimeError(f"{args[0]} failed (rc={status})")
        return status

    def capture(self, args):
        if self.left() <= 0:
            raise TimeoutError("global deadline reached")
        return subprocess.check_output(args, env=self.env, text=True, stderr=subprocess.STDOUT,
                                       timeout=min(10, self.left())).strip()

    def preflight(self):
        gpu = self.capture(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                            "--format=csv,noheader"])
        self.log("PREFLIGHT GPU", gpu, "| free disk GiB", shutil.disk_usage(FI).free // (1 << 30))
        self.command(["free", "-h"], timeout=10, check=False)
        if len(gpu.splitlines()) != 1 or "RTX PRO 6000" not in gpu or not gpu.endswith(", 12.0"):
            raise RuntimeError("expected one RTX PRO 6000 Blackwell GPU with compute capability 12.0")
        self.require_gpu_free()

    def require_gpu_free(self):
        end = time.monotonic() + min(180, self.left())
        used = None
        while time.monotonic() < end:
            used = int(self.capture(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))
            if used < 2000:
                return
            time.sleep(max(0, min(5, end - time.monotonic())))
        raise RuntimeError(f"GPU did not become free ({used} MiB used)")

    def install(self):
        if not shutil.which("g++"):
            self.command(["apt-get", "update"], timeout=300)
            self.command(["apt-get", "install", "-y", "build-essential"], timeout=600)
        self.command([sys.executable, "-m", "pip", "install", "-q", "uv"], timeout=300)
        if not self.python.is_file():
            self.command(["uv", "venv", "--python", "3.12", self.venv], timeout=180)
        self.command(["uv", "pip", "install", "--python", self.python, "huggingface_hub", "hf_xet"], timeout=300)
        if not self.cargo.is_file():
            installer = FI / "rustup-init.sh"
            self.command(["curl", "-fsSL", "--retry", "3", "https://sh.rustup.rs", "-o", installer], timeout=120)
            self.command(["sh", installer, "-y", "--profile", "minimal", "--default-toolchain", RUST_VERSION,
                          "--no-modify-path"], timeout=600)
        elif self.command([self.cargo, f"+{RUST_VERSION}", "--version"], timeout=30, check=False):
            self.command([self.cargo.with_name("rustup"), "toolchain", "install", RUST_VERSION,
                          "--profile", "minimal"], timeout=600)
        self.command([self.cargo, f"+{RUST_VERSION}", "--version"], timeout=30)

    def build(self):
        # Ignore Git credential helpers, URL rewrites and prompts for this public HTTPS checkout.
        git_env = dict(self.env, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
        if not (self.src / ".git").exists():
            if self.src.exists():
                shutil.rmtree(self.src)
            self.command(["git", "clone", "--no-checkout", REPO, self.src], env=git_env, timeout=600)
        else:
            self.command(["git", "fetch", "origin"], cwd=self.src, env=git_env, timeout=600)
        self.command(["git", "checkout", "--force", "--detach", COMMIT], cwd=self.src, env=git_env, timeout=120)
        self.command([self.cargo, f"+{RUST_VERSION}", "build", "--locked", "--release", "--features", "cuda",
                      "-p", "perence-pro6000", "--bin", "perence-pro6000"], cwd=self.src, timeout=2400)

    def compile_cubin(self, nvcc, includes=(), *, check=True):
        # Exactly the PRO 6000 wide-L2 sm120a cubin command from README.md, plus wheel include search paths.
        start = time.monotonic()
        try:
            return self.command([nvcc, *[f"-I{path}" for path in includes], "-O3", "-gencode",
                                 "arch=compute_120a,code=sm_120a", "--use_fast_math",
                                 "-DQWEN4_WIDE_L2_SM120A", "-DQWEN4_ENABLE_PDL", "-cubin",
                                 "crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu", "-o", self.cubin],
                                cwd=self.src, timeout=2400, check=check)
        finally:
            self.log("NVCC", nvcc, f"wall_time={time.monotonic() - start:.1f}s")

    def cuda_toolkit(self):
        wheels = "cuda-toolkit[nvcc,cudart,crt,cccl,nvvm,cublas,nvjitlink]==13.2.0"
        status = self.command(["uv", "pip", "install", "--python", self.python, wheels], timeout=900, check=False)
        if status == 0:
            nvidia = next(self.venv.glob("lib/python*/site-packages/nvidia"), None)
            nvcc = next(nvidia.glob("**/bin/nvcc"), None) if nvidia else None
            cublas = next(nvidia.glob("**/libcublasLt.so.13"), None) if nvidia else None
            if nvcc and cublas:
                includes = sorted({p.parent for p in nvidia.glob("**/include/cuda_bf16.h")}
                                  | {p.parent.parent for p in nvidia.glob("**/include/**/nv/target")}
                                  | {p.parent.parent for p in nvidia.glob("**/include/crt/host_config.h")})
                status = self.command([nvcc, "--version"], timeout=30, check=False)
                if status == 0:
                    status = self.compile_cubin(nvcc, includes, check=False)
                if status == 0:
                    libs = sorted({cublas.parent, *(p.parent for p in nvidia.glob("**/libnvJitLink.so.13"))})
                    return libs, True
        if status == 124:
            raise RuntimeError("CUDA 13.2 wheel setup timed out (rc=124)")

        self.log("CUDA 13.2 wheel build unavailable; using the preinstalled CUDA 13.0 toolkit")
        toolkit = Path("/usr/local/cuda-13.0")
        nvcc = toolkit / "bin/nvcc"
        if not nvcc.is_file() or not (toolkit / "lib64/libcublasLt.so.13").is_file():
            raise RuntimeError(f"missing nvcc or libcublasLt.so.13 in {toolkit}")
        self.command([nvcc, "--version"], timeout=30)
        self.compile_cubin(nvcc)
        return [toolkit / "lib64"], False

    def runtime_env(self, cuda_libs, wheel_toolkit):
        env = dict(self.env, RUST_LOG="info", PYTHONUNBUFFERED="1")
        # Clear stray QWEN4_* and server overrides so perence-pro6000 applies all 21 PRO 6000 defaults.
        for key in list(env):
            if key.startswith("QWEN4_"):
                env.pop(key, None)
        for key in ("KV_DTYPE", "MAX_SEQ_LEN", "VIT_MAX_PIXELS", "SWIZZLE_NVFP4_SCALES",
                    "NVFP4_LM_HEAD", "MTP_STEPS", "PORT", "MODEL_DIR", "CACHE_IMAGE",
                    "CUBIN_PATH", "STATE_DIR", "DFLASH2_DIR", "LOAD_MODE", "OPENAI_API_KEY"):
            env.pop(key, None)
        libs = [str(p) for p in cuda_libs]
        if wheel_toolkit and os.environ.get("FI_COMPAT", "1") == "1":
            deb = FI / COMPAT_DEB
            self.command(["wget", "-q", "-O", deb, f"{CUDA_REPO}/ubuntu2204/x86_64/{COMPAT_DEB}"], timeout=300)
            self.command(["dpkg", "-x", deb, "/opt/compat"], timeout=120)
            if not (COMPAT_LIB / "libcuda.so.1").is_file():
                raise RuntimeError(f"CUDA compatibility package did not provide libcuda.so.1 in {COMPAT_LIB}")
            libs.insert(0, str(COMPAT_LIB))
        if env.get("LD_LIBRARY_PATH"):
            libs.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(libs)
        self.log("CUDA LD_LIBRARY_PATH", env["LD_LIBRARY_PATH"])
        probe = """
import ctypes as c
import sys

driver = c.CDLL('libcuda.so.1')
def check(call, *args):
    rc = getattr(driver, call)(*args)
    if rc:
        raise RuntimeError(f'{call} failed with CUDA status {rc}')

version, device, ctx, module = c.c_int(), c.c_int(), c.c_void_p(), c.c_void_p()
check('cuInit', 0)
check('cuDriverGetVersion', c.byref(version))
print('cuDriverGetVersion:', version.value)
check('cuDeviceGet', c.byref(device), 0)
check('cuDevicePrimaryCtxRetain', c.byref(ctx), device)
check('cuCtxSetCurrent', ctx)
check('cuModuleLoad', c.byref(module), sys.argv[1].encode())
c.CDLL('libcublas.so.13')
c.CDLL('libcublasLt.so.13')
print('CUDA cubin and cuBLAS libraries loaded')
"""
        self.command([self.python, "-c", probe, self.cubin], env=env, timeout=120)
        return env

    def download(self, repo, revision, *, draft=False):
        dest = Path("/content/models") / f"{repo.replace('/', '--')}-{revision[:12]}"
        hub_env = dict(self.env, HF_XET_HIGH_PERFORMANCE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                       HF_HUB_DISABLE_PROGRESS_BARS="1")
        self.command([self.venv / "bin/hf", "download", repo, "--revision", revision, "--local-dir", dest],
                     env=hub_env, timeout=3600)
        required = ["config.json"] + (["model.safetensors"] if draft else ["tiktoken.model", "tokenizer_config.json"])
        if not draft:
            index = dest / "model.safetensors.index.json"
            if index.is_file():
                required.extend(sorted(set(json.loads(index.read_text())["weight_map"].values())))
            else:
                required.append("model.safetensors")
        missing = [name for name in required if not (dest / name).is_file() or not (dest / name).stat().st_size]
        if missing:
            raise RuntimeError(f"incomplete checkpoint {repo}@{revision}: {missing[:5]}")
        return dest

    def get_json(self, url, timeout=5):
        if self.left() <= 0:
            raise TimeoutError("global deadline reached")
        with urllib.request.urlopen(url, timeout=min(timeout, self.left())) as response:
            return json.load(response)

    def wait_ready(self, proc, url):
        end = time.monotonic() + min(1200, self.left())
        while time.monotonic() < end:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during startup (rc={proc.returncode})")
            try:
                models = self.get_json(url + "/v1/models")
                if any(model["id"] == MODEL_ID for model in models["data"]):
                    # /v1/models flips at prefill-ready (live_server.rs:3971); decode graphs are
                    # still captured in idle gaps. Wait for decode_ready, then let the idle
                    # prewarm plan (config_and_types.rs:955) finish before measuring.
                    health = self.get_json(url + "/health")
                    while not health.get("decode_ready", True) and time.monotonic() < end:
                        if proc.poll() is not None:
                            raise RuntimeError(f"server exited during warmup (rc={proc.returncode})")
                        time.sleep(1)
                        health = self.get_json(url + "/health")
                    time.sleep(max(0, min(30, self.left() - 60)))
                    return self.get_json(url + "/health")
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(max(0, min(5, end - time.monotonic())))
        raise TimeoutError("server readiness deadline reached")

    def text_parity(self, tag):
        ref = FI / REF_NAME
        if not ref.is_file():
            return f"BF16 exact_match=n/a (missing {ref})"

        matched = compared = skipped = 0
        try:
            with ref.open(encoding="utf-8") as source:
                reference = {row["id"]: row["text"] for row in map(json.loads, filter(str.strip, source))
                             if not row.get("error") and isinstance(row.get("text"), str)}
            with (self.out / f"{tag}.jsonl").open(encoding="utf-8") as source:
                for row in map(json.loads, filter(str.strip, source)):
                    prompt_id = row["id"]
                    expected = reference.get(prompt_id)
                    actual = row.get("text")
                    if row.get("error") or not isinstance(actual, str) or expected is None:
                        skipped += 1
                        self.log("TEXT", tag, prompt_id, "comparison unavailable for this row")
                        continue
                    compared += 1
                    if actual == expected:
                        matched += 1
                        continue
                    index = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                                 min(len(actual), len(expected)))
                    self.log("TEXT", tag, prompt_id, f"first_diff_char={index} (zero-based)",
                             f"actual={actual[index:index + 1] or '<end>'!r}",
                             f"bf16={expected[index:index + 1] or '<end>'!r}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return f"BF16 exact_match=n/a ({exc!r})"
        percent = f"{100 * matched / compared:.1f}%" if compared else "n/a"
        return f"BF16 exact_match={percent} ({matched}/{compared} compared, {skipped} skipped)"

    def benchmark(self, tag, url, slots, env, *, bf16=False):
        prompts = ["--prompts", FI / "prompts_smoke.jsonl"]
        common = ["--perence", "--url", url, "--model", MODEL_ID]

        def bench(name, args, timeout):
            if self.left() <= 0:
                self.log("SKIP", tag, name, args, "(global deadline)")
                return 124
            rc = self.command([self.python, FI / f"{name}.py", *common, *args], timeout=timeout,
                              cwd=FI, env=env, check=False)
            self.log(tag, name, f"rc={rc}")
            return rc

        smoke_rc = bench("fastbench", ["--suite", "smoke", *prompts, "--tag", tag, "--out", self.out,
                                       "--max-tokens", "512"], 600)
        parity = self.text_parity(tag)
        self.log("TEXT", tag, parity)
        h2h_rc = bench("fastbench", ["--suite", "h2h", "--tag", f"{tag}_h2h", "--out", self.out], 600)
        perf_ok = smoke_rc == 0 and h2h_rc == 0

        if not bf16 and slots > 1:
            rc = bench("concbench", ["--mode", "h2h-conc", "--conc", "4,8,16,32,64",
                                     "--tag", f"{tag}_h2h_conc", "--out", self.out], 900)
            perf_ok = perf_ok and rc == 0
            rc = bench("concbench", ["--mode", "wave", "--fixture", str(BENCH_FIXTURE_REL),
                                     "--conc", "1,8,16,32", "--max-tokens", "8192",
                                     "--tag", f"{tag}_wave", "--out", self.out], 1800)
            perf_ok = perf_ok and rc == 0
            for concurrency in (32, 128):
                if self.left() < self.conc_duration + 15:
                    self.log("SKIP", tag, f"concurrency C={concurrency} (global deadline)")
                    perf_ok = False
                    break
                self.log("CONC", tag, f"C={concurrency} HTTP clients, server slots={slots}",
                         "(queued load)" if concurrency > slots else "")
                rc = bench("concbench", [*prompts, "--tag", f"{tag}_C{concurrency}", "--out", self.out,
                                         "--concurrency", concurrency, "--duration", self.conc_duration,
                                         "--max-tokens", "512", "--grace", "10"], self.conc_duration + 370)
                perf_ok = perf_ok and rc == 0

        qual_out = self.out / f"qual_{tag}"
        bench("qualbench", ["--mode", "tasks", "--out", qual_out, "--budget-seconds", "420"], 450)
        return perf_ok, parity

    def variant(self, tag, port, model, draft, runtime, *, bf16=False):
        url = f"http://127.0.0.1:{port}"
        args = [self.server, "--host", "127.0.0.1", "--port", port, "--served-model-name", MODEL_ID,
                "--nvfp4-lm-head", "--swizzle-nvfp4-scales", "--model-dir", model,
                "--cubin", self.cubin, "--dflash2-dir", draft, "--power-mode", "full",
                "--l2-arena-mode", "ssm-only", "--max-concurrent-slots", "64"]
        if bf16:
            # Verified CLI option. BF16 KV forces max_concurrent_slots=1 (gpu_engine/scheduler.rs:1249)
            # and disables CUDA decode graphs and FP8 Tensor Core QSA attention.
            args += ["--kv-dtype", "bf16"]
        else:
            args += ["--max-seq-len", "1048576"]
        env = dict(runtime)
        server_log = self.out / f"{tag}.server.log"
        start = time.monotonic()
        try:
            self.require_gpu_free()
            with server_log.open("w") as output, self.process(args, cwd=self.src, env=env, output=output) as proc:
                health = self.wait_ready(proc, url)
                boot = server_log.read_text(errors="replace")
                health["dflash2_loaded"] = "loaded DFlash2 drafter" in boot
                if not health["dflash2_loaded"]:
                    self.log("WARNING", tag, "DFlash2 load line missing; continuing with _nodflash")
                    tag += "_nodflash"
                    server_log = server_log.rename(self.out / f"{tag}.server.log")
                (self.out / f"{tag}.health.json").write_text(json.dumps(health, indent=2) + "\n")
                slots = health["max_concurrent_slots"]
                self.log(f"{tag} ready=True after {time.monotonic() - start:.0f}s", json.dumps(health))
                if "loaded cubin lacks FP8 KV kernels" in boot:
                    raise RuntimeError("loaded cubin lacks FP8 KV kernels")
                # Fast-path evidence on driver 580 + 13.2 compat (green ctx / L2 pin / batching / WARN).
                for line in boot.splitlines():
                    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
                    if any(key in line for key in ("96 GB VRAM plan", "Green Context", "LiveQwen4Engine ready",
                                                   "continuous batching pool", " WARN ", " ERROR ")):
                        self.log("BOOT", tag, line[-400:])
                if (bf16 and slots != 1) or (not bf16 and slots < 2):
                    self.log("WARNING", tag, f"unexpected slot count {slots}; see server log")
                try:
                    clock = self.capture(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader"])
                    self.log(tag, "observed SM clock at readiness:", clock)
                except (OSError, subprocess.SubprocessError) as exc:
                    self.log("OPTIONAL", tag, "SM clock unavailable", repr(exc))
                self.log(tag, "power mode full (the README command uses the default)")
                perf_ok, parity = self.benchmark(tag, url, slots, env, bf16=bf16)
                # Fetch kernel-coverage before profile so profile's microbenchmarks do not pollute launch counts.
                for debug in ("kernel-coverage", "profile", "ecu"):
                    try:
                        payload = self.get_json(url + f"/debug/{debug}", timeout=120)
                        (self.out / f"{tag}.{debug}.json").write_text(json.dumps(payload, indent=2) + "\n")
                    except (OSError, ValueError, http.client.HTTPException) as exc:
                        self.log("OPTIONAL", tag, f"debug {debug} unavailable", repr(exc))
            if perf_ok:
                summary = json.loads((self.out / f"{tag}.summary.json").read_text())["all"]
                self.log("SUMMARY perence", tag, f"median_decode_tps={summary['median_decode_tps']}",
                         f"tokens_over_decode_time_tps={summary['tokens_over_decode_time_tps']}",
                         f"accept_len={summary['accept_len']}", timestamp=False)
                h2h_path = self.out / f"{tag}_h2h.summary.json"
                if h2h_path.is_file():
                    h2h_all = json.loads(h2h_path.read_text())["all"]
                    self.log("SUMMARY perence_h2h", tag,
                             f"median_perence_decode_tps={h2h_all.get('median_perence_decode_tps')}",
                             f"median_ours_decode_tps={h2h_all.get('median_ours_decode_tps')}",
                             timestamp=False)
                self.log("PARITY perence", tag, parity, timestamp=False)
        except Exception as exc:
            self.log(tag, "failed", repr(exc), "see", server_log)
            if server_log.is_file():
                self.command(["tail", "-40", server_log], timeout=10, check=False)
            return False
        return perf_ok

    def execute(self):
        stage_inputs(self.log)
        self.preflight()
        self.install()
        self.build()
        runtime = self.runtime_env(*self.cuda_toolkit())
        model = self.download(MODEL, MODEL_REV)
        draft = self.download(DRAFT, DRAFT_REV, draft=True)
        fp8_ok = self.variant("perence_fp8_dflash2", 8100, model, draft, runtime)
        if os.environ.get("FI_PERENCE_BF16", "1") == "1" and self.left() > 120:
            self.variant("perence_bf16kv_dflash2", 8101, model, draft, runtime, bf16=True)
        else:
            self.log("SKIP BF16 KV (disabled or under two minutes left)")
        return 0 if fp8_ok else 1


def main():
    start = time.monotonic()
    output = FI / "runs" / f"perence-{time.time_ns()}"
    output.mkdir(parents=True)
    stop = threading.Event()
    worker = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    worker.start()
    log_path = FI / "run.log"
    try:
        with log_path.open("w", buffering=1) as log_file:
            status = 1
            try:
                status = Run(output, log_file, start).execute()
            except (Exception, KeyboardInterrupt):
                traceback.print_exc(file=log_file)
                print("PERENCE ABORT (see /content/fi/run.log)", flush=True)
            finally:
                # An external watcher can poll run.log for ALL DONE before fetching the archive.
                archive = FI / "results.tgz"
                try:
                    with tarfile.open(archive.with_suffix(".tmp"), "w:gz") as bundle:
                        bundle.add(output, arcname=output.relative_to(FI))
                        bundle.add(log_path, arcname="run.log")
                    archive.with_suffix(".tmp").replace(archive)
                except OSError as exc:
                    message = f"Archive creation failed: {exc}"
                    log_file.write(message + "\n")
                    print(message, flush=True)
                    status = 1
                end = time.strftime("%H:%M:%S ") + f"ALL DONE in {(time.monotonic() - start) / 60:.1f} min (rc={status})"
                log_file.write(end + "\n")
                print(end, flush=True)
            return status
    finally:
        stop.set()
        worker.join()


if __name__ == "__main__":
    status = main()
    if "__file__" in globals():
        raise SystemExit(status)
