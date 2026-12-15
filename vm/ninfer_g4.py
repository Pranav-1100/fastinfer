"""Build and benchmark pinned NInfer on one Colab G4 in a blocking cell.

Generate the cell from the fastinfer root:
  FI_EXTRA_BENCH=fixtures/ninfer_jsonl.json python3 build_launcher.py vm/ninfer_g4.py /tmp/ninfer_launcher.py
FI_DRY=1 prints the entire plan without running commands or writing files.
"""

import base64
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request


FI = Path("/content/fi")
CUDA = Path("/usr/local/cuda-13.4")
CUDA_APT = "https://developer.download.nvidia.com/compute/cuda/repos"
REPO = "https://github.com/Neroued/ninfer.git"
COMMIT = "dc60e8e94c3562386389b3ded024223e7000ffd1"
PRESET = "rtx5090-release"
HF_REPO = "neroued/Qwen4-35B-A3B-NInfer"
ARTIFACT = "qwen4_35b_a3b.ninfer"
MANIFEST = "artifact-manifest.json"
PERF_ID = "43b22931feef47d8a8ad5ea9fd6f37fb"
PERF_REV = "007cddbfff128ee6eeddeb516f978b521c8dcb74"
UPDATED_REV = "1aecb886299af09513dd714caf5c608ea836c24c"
FIXTURE = "fixtures/ninfer_jsonl.json"
INPUTS = ("fastbench.py", "concbench.py", "prompts_smoke.jsonl", FIXTURE)
PORT = 18952
URL = f"http://127.0.0.1:{PORT}"
ARCHIVE_RESERVE = 90

APT_DEPS = (
    "build-essential", "cmake", "ninja-build", "pkg-config", "python3-venv",
    "git", "curl", "ca-certificates", "libjpeg-dev", "libavcodec-dev", "libavformat-dev",
    "libavutil-dev", "libswscale-dev", "libhwloc-dev", "liburing-dev", "libcurl4-openssl-dev",
)

# Exercise an architecture-specific cubin and CUDA graph before the build/download.
CUDA_PROBE = r"""
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s: %d %s\n", #call, error, cudaGetErrorString(error)); \
        std::exit(1); \
    } \
} while (0)

__global__ void write_value(int* out) { *out = 120; }

int main() {
    int driver = 0, runtime = 0, value = 0;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("CUDA driver API %d, runtime %d\n", driver, runtime);
    CHECK(cudaSetDevice(0));
    int* out = nullptr;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CHECK(cudaMalloc(&out, sizeof(int)));
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    write_value<<<1, 1, 0, stream>>>(out);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&executable, graph, 0));
    CHECK(cudaGraphLaunch(executable, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(&value, out, sizeof(value), cudaMemcpyDeviceToHost));
    cublasHandle_t blas;
    cublasStatus_t status = cublasCreate(&blas);
    std::printf("sm_120a graph result %d, cuBLAS init status %d\n", value, status);
    return value == 120 && status == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}
"""


class Deadline(Exception):
    pass


def stop_group(proc):
    # The upstream benchmark spawns ninfer-serve in its own inherited group.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def heartbeat(stop):
    path = FI / "heartbeat"
    temp = path.with_suffix(".tmp")
    while not stop.is_set():
        temp.write_text(str(int(time.time())))
        temp.replace(path)
        stop.wait(30)


class Run:
    def __init__(self, output, log_file=None, *, dry=False, start=None):
        self.out = output
        self.log_file = log_file
        self.dry = dry
        self.start = start if start is not None else time.monotonic()
        minutes = float(os.environ.get("FI_DEADLINE_MIN", "115"))
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError("FI_DEADLINE_MIN must be finite and positive")
        self.finish_by = self.start + min(minutes, 115) * 60
        self.deadline = self.finish_by - ARCHIVE_RESERVE
        self.work = FI / "ninfer"
        self.repo = self.work / "src"
        self.venv = self.work / "venv"
        self.python = self.venv / "bin/python"
        self.cmake = "cmake"
        self.serve = self.repo / "build" / PRESET / "apps/ninfer-serve"
        self.config = self.out / "qwen4.toml"
        self.env = dict(os.environ, DEBIAN_FRONTEND="noninteractive", PYTHONUNBUFFERED="1",
                        GIT_TERMINAL_PROMPT="0", HF_XET_HIGH_PERFORMANCE="1",
                        HF_HOME=str(self.work / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        self.runtime = self.env.copy()
        self.failed = []

    def log(self, *parts):
        line = time.strftime("%H:%M:%S ") + " ".join(map(str, parts))
        print(line, flush=True)
        if self.log_file:
            print(line, file=self.log_file, flush=True)

    def left(self):
        return self.deadline - time.monotonic()

    @contextmanager
    def stage(self, name, minimum=0):
        self.log("START", name)
        try:
            if not self.dry and self.left() <= minimum:
                raise Deadline(f"remaining work skipped ({max(0, self.left()):.0f}s before cleanup)")
            yield
        except (Exception, KeyboardInterrupt) as exc:
            self.log("FAIL", name, repr(exc))
            raise
        else:
            self.log("OK", name)

    def command(self, args, *, cwd=None, env=None, timeout=120, capture=False):
        args = list(map(str, args))
        self.log("$", f"[{cwd}]" if cwd else "", shlex.join(args))
        if self.dry:
            return ""
        left = self.left()
        if left <= 0:
            raise Deadline("work deadline reached")
        with subprocess.Popen(args, cwd=cwd, env=env or self.env, start_new_session=True,
                              stdout=subprocess.PIPE if capture else self.log_file,
                              stderr=subprocess.STDOUT, text=True) as proc:
            try:
                output, _ = proc.communicate(timeout=min(timeout, left))
            except BaseException:
                stop_group(proc)
                raise
            if capture and output.strip():
                self.log(output.strip())
            if proc.returncode:
                stop_group(proc)
                raise RuntimeError(f"{args[0]} exited {proc.returncode}. See command output in run.log")
        return output.strip() if capture else ""

    def preflight(self):
        self.command(["cat", "/etc/os-release"])
        self.command(["nvidia-smi"])
        gpu = self.command(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total,compute_cap",
                            "--format=csv,noheader,nounits"], capture=True)
        self.command(["free", "-h"])
        self.command(["df", "-h", FI])
        if self.dry:
            self.command(["nvcc", "--version"])
            return "ubuntu2404", 580
        compilers = list(filter(None, [shutil.which("nvcc"), *Path("/usr/local").glob("cuda*/bin/nvcc")]))
        if not compilers:
            self.log("No installed nvcc found on PATH or under /usr/local/cuda*")
        for nvcc in dict.fromkeys(compilers):
            self.command([nvcc, "--version"])
        name, driver, memory, cc = (field.strip() for field in gpu.split(","))
        if "RTX PRO 6000 Blackwell Server" not in name or cc != "12.0" or int(memory) < 90000:
            raise RuntimeError(f"expected 96 GB RTX PRO 6000 Blackwell Server (SM 12.0), got {gpu}")
        distro = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines()
                      if line and not line.startswith("#") and "=" in line)
        release = distro.get("VERSION_ID", "").strip('"')
        if distro.get("ID", "").strip('"') != "ubuntu" or release != "24.04" or os.uname().machine != "x86_64":
            raise RuntimeError("expected Ubuntu 24.04 x86_64 for Ubuntu liburing >=2.5 and libcurl >=7.85")
        if shutil.disk_usage(FI).free < 48 * 1024**3:
            raise RuntimeError("need at least 48 GiB free for artifact, CUDA toolkit and build")
        self.work.mkdir(exist_ok=True)
        return "ubuntu" + release.replace(".", ""), int(driver.split(".")[0])

    def install(self, distro):
        keyring = self.work / "cuda-keyring.deb"
        repo_url = f"{CUDA_APT}/{distro}/x86_64"
        sources = [Path("/etc/apt/sources.list"), *Path("/etc/apt/sources.list.d").glob("*")]
        configured = [str(path) for path in sources if path.is_file()
                      and repo_url in path.read_text(errors="replace")]
        if configured and not self.dry:
            # A second entry with a different Signed-By makes apt-get update fail on Colab images.
            self.log("NVIDIA CUDA apt repository already configured in", ", ".join(configured),
                     "- skipping cuda-keyring")
        else:
            self.command(["curl", "-fLsS", "--retry", "3", "-o", keyring,
                          f"{repo_url}/cuda-keyring_1.1-1_all.deb"])
            self.command(["dpkg", "-i", keyring])
        apt = ["apt-get", "-o", "Acquire::Retries=3", "-o", "DPkg::Lock::Timeout=60"]
        try:
            self.command([*apt, "update"], timeout=300)
        except RuntimeError as exc:
            # Unrelated third-party list failures should not block; the install below is the real check.
            self.log("apt-get update reported errors; continuing to install:", repr(exc))
        self.command([*apt, "install", "-y", "--no-install-recommends", *APT_DEPS,
                      "cuda-toolkit-13-4"], timeout=1200)
        self.command(["pkg-config", "--modversion", "hwloc", "liburing", "libcurl"])
        self.command(["pkg-config", "--exists", "hwloc >= 2.5", "liburing >= 2.5", "libcurl >= 7.85"])
        self.command([CUDA / "bin/nvcc", "--version"])
        # Colab's /usr/local/bin/python3 has a broken ensurepip; use the apt system Python first.
        sys_py = "/usr/bin/python3.12" if Path("/usr/bin/python3.12").exists() else "/usr/bin/python3"
        try:
            self.command([sys_py, "-m", "venv", self.venv])
        except Exception as exc:
            self.log("venv via system python failed, falling back to --without-pip + get-pip:", repr(exc))
            shutil.rmtree(self.venv, ignore_errors=True)
            self.command(["python3", "-m", "venv", "--without-pip", self.venv])
            self.command(["curl", "-fsSL", "-o", self.work / "get-pip.py", "https://bootstrap.pypa.io/get-pip.py"])
            self.command([self.python, self.work / "get-pip.py"], timeout=300)
        self.command([self.python, "-m", "pip", "install", "huggingface_hub", "hf_xet"], timeout=300)
        cmake_version = self.command(["cmake", "--version"], capture=True)
        match = re.search(r"cmake version (\d+)\.(\d+)", cmake_version)
        if self.dry or match is None or tuple(map(int, match.groups())) < (3, 28):
            self.log("CMake pip fallback (only needed below 3.28)")
            self.command([self.python, "-m", "pip", "install", "cmake>=3.28,<5"], timeout=300)
            self.cmake = self.venv / "bin/cmake"
            self.command([self.cmake, "--version"])

    def cuda_runtime(self, driver_branch):
        toolkit_lib = CUDA / "lib64"
        inherited_libs = self.env.get("LD_LIBRARY_PATH")
        libdirs = [str(toolkit_lib)]
        if inherited_libs:
            libdirs.append(inherited_libs)
        self.runtime = dict(self.env, LD_LIBRARY_PATH=":".join(libdirs))
        source = self.out / "cuda_probe.cu"
        program = self.work / "cuda_probe"
        if not self.dry:
            source.write_text(CUDA_PROBE)
        self.command([CUDA / "bin/nvcc", "-arch=sm_120a", "--cudart=shared",
                      source, "-lcublas", "-o", program], env=self.runtime)
        if driver_branch < 615:
            self.log("CUDA compat candidate: NVIDIA lists R580 with cuda-compat-13-4 and limits RTX support "
                     "to select server SKUs. Probe will check whether this G4 exposes support.")
            compat = self.work / "compat"
            packages = self.work / "packages"
            # Extract user-space libraries as Perence did so apt cannot alter the kernel driver.
            try:
                if not self.dry:
                    packages.mkdir(exist_ok=True)
                    for old in packages.glob("cuda-compat-13-4_*.deb"):
                        old.unlink()
                self.command(["apt-get", "download", "cuda-compat-13-4"], cwd=packages, timeout=300)
                package = "<cuda-compat-13-4.deb>" if self.dry else next(
                    packages.glob("cuda-compat-13-4_*.deb"), None)
                if package is None:
                    raise RuntimeError("apt did not produce a cuda-compat-13-4 package")
                self.command(["dpkg-deb", "-x", package, compat])
                if not self.dry:
                    package.unlink()
                compat_lib = compat / "usr/local/cuda-13.4/compat"
                if not self.dry and not (compat_lib / "libcuda.so.1").is_file():
                    raise RuntimeError(f"missing {compat_lib}/libcuda.so.1")
                forward = dict(self.runtime, LD_LIBRARY_PATH=":".join([str(compat_lib), *libdirs]))
                self.log("CUDA probe with forward compatibility:", forward["LD_LIBRARY_PATH"])
                self.command([program], env=forward)
                if not self.dry:
                    self.log("CUDA forward compatibility verified by the probe")
                    self.runtime = forward
                    return
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                self.log("CUDA forward compatibility path failed:", repr(exc))
            self.log("CUDA 13.x minor compatibility probe (native host driver)")
        self.log("CUDA probe with toolkit libraries:", self.runtime["LD_LIBRARY_PATH"])
        self.command([program], env=self.runtime)
        if driver_branch < 615:
            self.log("CUDA minor compatibility works for this probe; newer driver API calls may still fail.")

    def build(self):
        git = ["git", "-c", "credential.helper="]
        if self.dry or not (self.repo / ".git").is_dir():
            self.command([*git, "clone", "--no-checkout", REPO, self.repo], timeout=360)
        else:
            origin = self.command([*git, "remote", "get-url", "origin"], cwd=self.repo, capture=True)
            if origin != REPO:
                raise RuntimeError(f"unexpected clone origin in {self.repo}")
        self.command([*git, "checkout", "--detach", COMMIT], cwd=self.repo)
        actual = self.command([*git, "rev-parse", "HEAD"], cwd=self.repo, capture=True)
        if not self.dry and actual != COMMIT:
            raise RuntimeError(f"checkout resolved to {actual}, expected {COMMIT}")
        # G4 has 48 vCPUs and 176 GiB RAM; 32 nvcc jobs fit comfortably.
        parallel = min(32, len(os.sched_getaffinity(0))) if not self.dry else 32
        self.command([self.cmake, "--preset", PRESET, f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc",
                      f"-DCUDAToolkit_ROOT={CUDA}"], cwd=self.repo, env=self.runtime, timeout=300)
        self.command([self.cmake, "--build", "--preset", PRESET, "-j", parallel], cwd=self.repo,
                     env=self.runtime, timeout=2100)

    def download(self):
        hf = [self.venv / "bin/hf", "download", HF_REPO]
        for revision in (PERF_REV, UPDATED_REV):
            model_dir = self.work / "models" / revision
            self.log("Checking pinned Hugging Face manifest", revision, "(HF_XET_HIGH_PERFORMANCE=1)")
            try:
                self.command([*hf, MANIFEST, "--revision", revision, "--local-dir", model_dir], timeout=180)
                if self.dry:
                    self.command([*hf, ARTIFACT, "--revision", revision, "--local-dir", model_dir],
                                 timeout=2100)
                    continue
                manifest = json.loads((model_dir / MANIFEST).read_text())["artifact"]
                manifest_id = manifest["artifact_id"]
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                # The historical revision may predate the manifest or use another schema.
                if revision == UPDATED_REV:
                    raise
                self.log("Manifest unusable at", revision, repr(exc), "- falling back to", UPDATED_REV)
                continue
            self.log("Hugging Face revision", revision, "artifact_id", manifest_id)
            if manifest_id == PERF_ID or revision == UPDATED_REV:
                break
        if self.dry:
            self.command(["sha256sum", self.work / "models" / PERF_REV / ARTIFACT], capture=True)
            self.command([self.python, "-m", "tools.artifact.inspect",
                          self.work / "models" / PERF_REV / ARTIFACT, "--json"], cwd=self.repo, capture=True)
            return self.work / "models" / PERF_REV / ARTIFACT
        if manifest["filename"] != ARTIFACT:
            raise RuntimeError(f"unexpected manifest filename {manifest['filename']}")
        if manifest["artifact_id"] != PERF_ID:
            self.log("Published performance artifact ID unavailable in the checked manifest; using", revision)
        self.command([*hf, ARTIFACT, "--revision", revision, "--local-dir", model_dir], timeout=2100)
        model = model_dir / ARTIFACT
        if model.stat().st_size != manifest["bytes"]:
            raise RuntimeError(f"downloaded size differs from pinned manifest for {model}")
        hash_line = self.command(["sha256sum", model], capture=True, timeout=240)
        if hash_line.split()[0] != manifest["sha256"]:
            raise RuntimeError(f"SHA-256 differs from pinned manifest for {model}")
        metadata = self.command([self.python, "-m", "tools.artifact.inspect", model, "--json"],
                                cwd=self.repo, capture=True)
        if json.loads(metadata)["artifact_id"] != manifest["artifact_id"]:
            raise RuntimeError("artifact header ID differs from pinned manifest")
        shutil.copyfile(model_dir / MANIFEST, self.out / MANIFEST)
        self.log("NINFER RESULT artifact", f"revision={revision}", f"id={manifest['artifact_id']}",
                 f"published_match={manifest['artifact_id'] == PERF_ID}")
        return model

    def stage_inputs(self):
        if self.dry:
            self.log("Stage", ", ".join(INPUTS))
            return
        embedded = globals().get("FILES", {})
        bench = Path(globals().get("__file__", "vm/ninfer_g4.py")).resolve().parents[1] / "bench"
        for name in INPUTS:
            target = self.out / "bench" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in embedded:
                target.write_bytes(base64.b64decode(embedded[name], validate=True))
            else:
                shutil.copyfile(bench / name, target)

    def write_config(self, model):
        config = f"""[model]
path = {json.dumps(str(model))}
vision = false

[engine]
max_context = 262144
prefill_chunk = 4096
kv_dtype = "fp8"
linear_state_dtype = "fp32"
ple_placement = "host"
context_capacity = "auto"
memory_headroom = "1GiB"
cuda_graph = true

[context_cache]
prefix_reuse = false
host_capacity = "0B"

[observability]
gpu_timing = true
"""
        if self.dry:
            self.log("Write", self.config, "(Host RAM PLE to match the RTX 5090)")
        else:
            self.config.write_text(config)

    def native_results(self, output, suite):
        reports = (output / "points").glob("*.json")
        points = sorted((json.loads(path.read_text()) for path in reports), key=lambda p: p["concurrency"])
        for point in points:
            label = f"native {suite} {point['sampling_mode']} C={point['concurrency']}"
            batch = next((b for b in (point.get("measurement") or {}).get("decode_by_batch", [])
                          if b["batch"] == point["concurrency"]), {})
            acceptance = point["totals"]["speculative_acceptance"]
            if suite == "decode-saturation":
                steady = point["metrics"]["steady"]
                self.log("NINFER RESULT", label, f"steady_tok_s={steady['decode_tokens_per_second']}",
                         f"acceptance={acceptance}", f"ms_per_step={batch.get('mean_ms')}",
                         f"steady_s={steady['seconds']}")
            else:
                requests = {}
                with Path(point["request_results"]).open() as source:
                    for line in source:
                        record = json.loads(line)
                        requests.setdefault(record["fixture"], []).append(record["metrics"])
                for fixture, rows in requests.items():
                    speeds = [row["decode_tok_s"] for row in rows if row["decode_tok_s"] is not None]
                    steps = [row["decode_step_ms"] for row in rows if row["decode_step_ms"] is not None]
                    drafted = sum(row["drafted_tokens"] for row in rows)
                    accepted = sum(row["accepted_tokens"] for row in rows)
                    self.log("NINFER RESULT", label, f"fixture={fixture}",
                             f"mean_decode_tok_s={statistics.mean(speeds) if speeds else None}",
                             f"acceptance={accepted / drafted if drafted else None}",
                             f"mean_ms_per_step={statistics.mean(steps) if steps else None}",
                             f"requests={len(rows)}")
        return len(points)

    def native(self, model, suite, sampling, concurrency):
        output = self.out / f"{suite}-{sampling}"
        cmd = [self.python, "tools/bench/run_serve_concurrency.py", "--serve", self.serve,
               "--artifact", f"qwen4_35b_a3b={model}", "--config", self.config, "--sampling", sampling,
               "--proposal-head", "full", "--kv-dtype", "fp8", "--context-capacity", "auto",
               "--prefill-chunk", "4096", "--device", "0", "--thinking", "fixture", "--port", "18951",
               "--mode", "dflash2_7", "--suite", suite, "--output", output]
        for point in concurrency:
            cmd += ["--concurrency", str(point)]
        if suite == "decode-saturation":
            cmd += ["--decode-tokens", "8192", "--max-context", "16384"]
        else:
            cmd += ["--max-context", "327680"]
        # Each point starts a fresh server (32 GiB load + CUDA graphs); upstream allows 30 min per start.
        timeout = 1500 if suite == "decode-saturation" else 1200
        try:
            self.command(cmd, cwd=self.repo, env=self.runtime, timeout=timeout)
        except (Exception, KeyboardInterrupt):
            if not self.dry:
                try:
                    self.native_results(output, suite)
                except Exception as exc:
                    self.log("Partial native results unreadable:", repr(exc))
            raise
        if not self.dry and self.native_results(output, suite) != len(concurrency):
            raise RuntimeError(f"missing native benchmark points under {output}")

    @contextmanager
    def server(self):
        args = [self.serve, "--config", self.config, "--host", "127.0.0.1", "--port", str(PORT),
                "--model-id", "qwen4", "--device", "0", "--spec", "dflash2", "--draft-tokens", "7",
                "--proposal-head", "full", "--max-context", "16384", "--max-concurrency", "64",
                "--max-pending-requests", "64", "--request-log-jsonl", self.out / "same-client.server.jsonl"]
        args = list(map(str, args))
        self.log("$", shlex.join(args))
        if self.dry:
            self.log("Wait for", URL + "/health", "and check /v1/models")
            yield
            return
        left = self.left()
        if left <= 0:
            raise Deadline("work deadline reached before server launch")
        with (self.out / "same-client.server.log").open("w") as log:
            proc = subprocess.Popen(args, cwd=self.repo, env=self.runtime, start_new_session=True,
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                with self.stage("same-client server readiness"):
                    ready_by = min(self.deadline, time.monotonic() + 600)
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError(f"ninfer-serve exited {proc.returncode}; see same-client.server.log")
                        if time.monotonic() >= ready_by:
                            raise RuntimeError("ninfer-serve readiness timed out; see same-client.server.log")
                        try:
                            with urllib.request.urlopen(URL + "/health", timeout=2) as response:
                                if json.load(response) == {"status": "ok"}:
                                    break
                        except OSError:
                            pass
                        time.sleep(0.5)
                    with urllib.request.urlopen(URL + "/v1/models", timeout=2) as response:
                        if "qwen4" not in {model["id"] for model in json.load(response)["data"]}:
                            raise RuntimeError("server did not advertise qwen4")
                yield
            finally:
                stop_group(proc)

    def client(self, script, tag, flags, timeout):
        bench = self.out / "bench"
        suffix = ".conc_summary.json" if script == "concbench" else ".summary.json"
        summary_file = self.out / f"{tag}{suffix}"
        with self.best_effort(tag, minimum=60):
            try:
                self.command([self.python, bench / f"{script}.py", "--url", URL, "--model", "qwen4",
                              "--tag", tag, "--out", self.out, *flags], cwd=self.out, timeout=timeout)
            finally:
                if not self.dry and summary_file.is_file():
                    try:
                        self.client_results(tag, json.loads(summary_file.read_text()))
                    except Exception as exc:
                        self.log("Client summary unreadable:", tag, repr(exc))
            if not self.dry and not summary_file.is_file():
                raise RuntimeError(f"missing client summary {summary_file}")

    @contextmanager
    def best_effort(self, name, minimum=0):
        # A failed benchmark is logged and the next one runs; only the deadline stops the run.
        try:
            with self.stage(name, minimum):
                yield
        except Deadline:
            raise
        except Exception as exc:
            self.failed.append(name)
            self.log("CONTINUE after", name, "failure:", repr(exc))

    def client_results(self, tag, summary):
        if "points" not in summary:
            result = summary["all"]
            self.log("NINFER RESULT", tag, "C=1",
                     f"median_decode_tok_s={result['median_decode_tps']}",
                     f"tokens_over_decode_time_tok_s={result['tokens_over_decode_time_tps']}",
                     f"median_perence_formula_decode_tok_s={result.get('median_perence_decode_tps')}",
                     f"requests={result['n']}", f"errors={summary['errors']}")
            return
        for concurrency, point in summary["points"].items():
            if summary["mode"] == "wave":
                self.log("NINFER RESULT", tag, f"C={concurrency}", f"whole_wave_tok_s={point['whole_wave_tok_s']}",
                         f"steady_tok_s={point['steady']['decode_tokens_per_second']}",
                         f"steady_unavailable_reason={point['steady_unavailable_reason']!r}", f"errors={point['n_err']}")
            else:
                self.log("NINFER RESULT", tag, f"C={concurrency}",
                         f"median_aggregate_tok_s={point['median_aggregate_tok_s']}",
                         f"errors={sum(batch['n_err'] for batch in point['batches'])}")

    def execute(self):
        with self.stage("preflight"):
            distro, driver = self.preflight()
            self.stage_inputs()
        with self.stage("install CUDA 13.4 and build dependencies", minimum=180):
            self.install(distro)
        with self.stage("verify CUDA runtime", minimum=60):
            self.cuda_runtime(driver)
        with self.stage("clone and build pinned NInfer", minimum=180):
            self.build()
        with self.stage("download and verify Qwen4 artifact", minimum=180):
            model = self.download()
            self.write_config(model)
        # Priority order: the published-comparable native point first, then same-client, then extras.
        # Benchmark failures are logged and skipped; only the deadline ends the sequence.
        with self.best_effort("native decode saturation stochastic", minimum=180):
            self.native(model, "decode-saturation", "stochastic", (1, 8, 16, 32))
        with self.best_effort("same-client OpenAI benchmarks", minimum=120), self.server():
            for tag, temp in (("wave_greedy", "0"), ("wave_t06", "0.6")):
                self.client("concbench", tag, ["--mode", "wave", "--fixture", "bench/" + FIXTURE,
                                             "--conc", "1,32", "--temperature", temp, "--max-tokens", "8192"], 600)
            self.client("concbench", "h2h_conc", ["--mode", "h2h-conc", "--conc", "4,8,16,32,64"], 600)
            self.client("fastbench", "h2h", ["--suite", "h2h"], 360)
            self.client("fastbench", "smoke", ["--suite", "smoke", "--prompts", "bench/prompts_smoke.jsonl",
                                             "--max-tokens", "512", "--usage-timing"], 360)
        with self.best_effort("native decode saturation greedy", minimum=180):
            self.native(model, "decode-saturation", "greedy", (1, 8, 16, 32))
        with self.best_effort("native single-request context profile", minimum=120):
            self.native(model, "context-profile", "stochastic", (1,))


def main():
    start = time.monotonic()
    if os.environ.get("FI_DRY") == "1":
        run = Run(FI / "runs" / "ninfer-DRY", dry=True, start=start)
        run.execute()
        run.log("ALL DONE (dry run)")
        return 0
    output = FI / "runs" / f"ninfer-{time.time_ns()}"
    output.mkdir(parents=True)
    stop = threading.Event()
    worker = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    log_path = FI / "run.log"
    archive = FI / "results.tgz"
    status = 1
    finish_by = start + 115 * 60
    try:
        with log_path.open("w", buffering=1) as log:
            archive.unlink(missing_ok=True)
            worker.start()
            try:
                run = Run(output, log, start=start)
                finish_by = run.finish_by
                run.execute()
                status = 1 if run.failed else 0
                if run.failed:
                    run.log("NINFER FAILED STAGES", "; ".join(run.failed))
            except (Exception, KeyboardInterrupt):
                traceback.print_exc(file=log)
                print("NINFER ABORT (see /content/fi/run.log)", flush=True)
            finally:
                elapsed = (time.monotonic() - start) / 60
                end = time.strftime("%H:%M:%S ") + f"ALL DONE in {elapsed:.1f} min (rc={status})"
                try:
                    temp = archive.with_suffix(".tmp")
                    # Include the mark in the archive before exposing it in run.log.
                    with tempfile.TemporaryDirectory(dir=FI) as staging:
                        snapshot = Path(staging) / "run.log"
                        shutil.copyfile(log_path, snapshot)
                        with snapshot.open("a") as copy:
                            print(end, file=copy)
                        with subprocess.Popen(
                            ["tar", "-czf", str(temp), "-C", str(FI), str(output.relative_to(FI)),
                             "-C", staging, "run.log"], start_new_session=True, stderr=log,
                        ) as proc:
                            try:
                                rc = proc.wait(timeout=max(0, finish_by - time.monotonic() - 10))
                            except BaseException:
                                stop_group(proc)
                                raise
                            if rc:
                                raise RuntimeError(f"tar exited {rc}")
                    temp.replace(archive)
                except (Exception, KeyboardInterrupt) as exc:
                    status = 1
                    end = time.strftime("%H:%M:%S ") + f"ALL DONE (rc=1, archive failed: {exc})"
                print(end, file=log, flush=True)
                print(end, flush=True)
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join()
    return status


if __name__ == "__main__":
    status = main()
    if "__file__" in globals():
        raise SystemExit(status)
