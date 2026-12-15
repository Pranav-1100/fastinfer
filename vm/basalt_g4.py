"""Build and benchmark Basalt on one Colab G4 in a blocking cell.

FI_DRY=1 prints the plan without commands, filesystem writes, or network access.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import http.client
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request


TAG = "g4b"
FI = Path("/content/fi")
CUDA = Path("/usr/local/cuda-13.4")
CUDA_APT = "https://developer.download.nvidia.com/compute/cuda/repos"
# Select the CUDA package repository for the installed Ubuntu release.
UBUNTU = ("22.04", "24.04")
DRY_UBUNTU = "24.04"
REPO = "https://github.com/jesdga95/basalt"
COMMIT = "7e8de8d2789489b3d27710851edc809abe1d0547"
TAG_OBJECT = "d569c5ced7a43baa8f12f4cbddf7a01e9a1a8718"
TAG_COMMIT = "fc721dec25adfb0ea7fb1dcbc2bd05c6508599af"
HF_REPO = "jesdga/Qwen4-35B-A3B-Basalt"
HF_REV = "9d50f2fabe6d78389e9ad26c013ac9d2bb45edd0"
PACK = "Qwen4-35B-A3B-NVFP4.basalt"
PACK_BYTES = 34_384_266_513
PACK_SHA256 = "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
FIXTURE = "fixtures/ninfer_jsonl.json"
INPUTS = ("fastbench.py", "concbench.py", "prompts_smoke.jsonl", FIXTURE)
CONCURRENCY = (1, 8, 16, 32)
D0 = {1: 1115, 8: 4538, 16: 6786, 32: 9420}
CONTEXT = 9216  # Per slot, with 1K beyond the 8192 generated tokens for the prompt and template.
WAVE_TOKENS = 8192
PORT = 18953
URL = f"http://127.0.0.1:{PORT}"
ARCHIVE_RESERVE = 120
GPU_FIELDS = ("name", "driver_version", "compute_cap", "memory.total", "power.limit",
              "power.default_limit", "clocks.current.graphics", "clocks.current.sm",
              "clocks.current.memory", "clocks.max.sm", "clocks.max.memory")

# Basalt exposes final usage but not vLLM's per-choice token_ids. Tap the real IDs at the
# point where Service.run counts them for usage. Add IDs to the existing SSE chunks, scoped
# to OpenAI streams requesting them. Load both pinned modules from memory to keep the
# checkout and clients intact. The loader rejects a different source shape on startup.
TOKEN_ID_BOOTSTRAP = r'''
import importlib.abc
import importlib.machinery
from pathlib import Path
import runpy
import sys

PATCHES = {
    "serve.service": (
        (
            '        sampling = self.with_defaults(sampling)\n',
            '        fi_ids = (sampling or {}).get("_fi_token_ids")\n'
            '        sampling = self.with_defaults(sampling)\n',
        ),
        (
            '                                    finish = "stop"\n'
            '                                    raw_ids.append(t)\n'
            '                                    break\n'
            '                                raw_ids.append(t)\n'
            '                                seg.append(t)\n',
            '                                    finish = "stop"\n'
            '                                    raw_ids.append(t)\n'
            '                                    if fi_ids is not None:\n'
            '                                        fi_ids.append(int(t))\n'
            '                                    break\n'
            '                                raw_ids.append(t)\n'
            '                                seg.append(t)\n'
            '                                if fi_ids is not None:\n'
            '                                    fi_ids.append(int(t))\n',
        ),
        (
            # Server-written continuation tokens (a marker inside a quote, a forced close) count in usage too.
            '                        for t in extra:\n'
            '                            n += 1\n'
            '                            raw_ids.append(t)\n',
            '                        for t in extra:\n'
            '                            n += 1\n'
            '                            raw_ids.append(t)\n'
            '                            if fi_ids is not None:\n'
            '                                fi_ids.append(int(t))\n',
        ),
    ),
    "serve.api.openai": (
        (
            '    want_lp = req.get(LOGPROBS_KEY) is not None\n',
            '    fi_ids = [] if req.get("stream") and req.get("return_token_ids") is True else None\n'
            '    if fi_ids is not None:\n'
            '        req = {**req, "_fi_token_ids": fi_ids}\n'
            '    want_lp = req.get(LOGPROBS_KEY) is not None\n',
        ),
        (
            '        choice = {"index": 0, "delta": delta, "finish_reason": finish}\n',
            '        choice = {"index": 0, "delta": delta, "finish_reason": finish}\n'
            '        if fi_ids:\n'
            '            choice["token_ids"] = fi_ids.copy()\n'
            '            fi_ids.clear()\n',
        ),
    ),
}


def instrument(name, source):
    for original, replacement in PATCHES[name]:
        if source.count(original) != 1:
            raise RuntimeError(f"g4b token ID adapter did not find a unique anchor in {name}")
        source = source.replace(original, replacement, 1)
    return source


class TokenIdLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        return compile(instrument(fullname, self.get_source(fullname)), self.path, "exec")


class TokenIdFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PATCHES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        spec.loader = TokenIdLoader(fullname, spec.origin)
        return spec


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    sys.meta_path.insert(0, TokenIdFinder())
    runpy.run_module("serve.server", run_name="__main__", alter_sys=True)
'''


class Deadline(RuntimeError):
    pass


def stop_group(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    proc.wait(timeout=3)


def heartbeat(stop):
    path = FI / "heartbeat"
    temporary = path.with_suffix(".tmp")
    while not stop.is_set():
        temporary.write_text(str(int(time.time())))
        temporary.replace(path)
        stop.wait(30)


def ubuntu_version():
    try:
        lines = Path("/etc/os-release").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    fields = dict(line.split("=", 1) for line in lines if "=" in line)
    return fields.get("VERSION_ID", "").strip('"')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Run:
    def __init__(self, output, start, log_file=None, *, dry=False):
        minutes = float(os.environ.get("FI_DEADLINE_MIN", "100"))
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError("FI_DEADLINE_MIN must be finite and positive")
        self.start = start
        self.finish_by = start + min(minutes, 100) * 60
        self.deadline = self.finish_by - ARCHIVE_RESERVE
        self.out = output
        self.log_file = log_file
        self.dry = dry
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.work = FI / TAG
        self.repo = self.work / "src"
        self.tools = self.work / "tools"
        self.python = self.tools / "bin/python"
        self.cmake = self.tools / "bin/cmake"
        self.basalt = self.repo / "bin/basalt"
        self.model = self.work / "models" / PACK
        self.ubuntu = DRY_UBUNTU if dry else ubuntu_version()
        self.env = dict(os.environ, DEBIAN_FRONTEND="noninteractive", PYTHONUNBUFFERED="1",
                        GIT_TERMINAL_PROMPT="0", HF_HOME=str(self.work / "hf"),
                        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_XET_HIGH_PERFORMANCE="1")
        compat = self.work / "compat/usr/local/cuda-13.4/compat"
        libdirs = [str(compat), str(CUDA / "lib64")]
        if self.env.get("LD_LIBRARY_PATH"):
            libdirs.append(self.env["LD_LIBRARY_PATH"])
        self.runtime = dict(self.env, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=":".join(libdirs),
                            PATH=f"{self.tools}/bin:{CUDA}/bin:{self.env.get('PATH', '')}")
        self.report = {
            "tag": TAG, "deadline_min": min(minutes, 100), "archive_reserve_s": ARCHIVE_RESERVE, "ubuntu": self.ubuntu,
            "basalt": {"repo": REPO, "commit": COMMIT, "v0.7.3_tag_object": TAG_OBJECT,
                       "v0.7.3_commit": TAG_COMMIT},
            "model": {"repo": HF_REPO, "revision": HF_REV, "filename": PACK, "bytes": PACK_BYTES,
                      "sha256": PACK_SHA256},
            "runtime": {key: self.runtime[key] for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")},
            "stages": {}, "commands": [], "community": {}, "waves": {}, "d0_greedy_steady_tok_s": D0,
        }

    def log(self, *parts):
        line = time.strftime("%H:%M:%S ") + " ".join(map(str, parts))
        with self.lock:
            print(line, flush=True)
            if self.log_file is not None:
                print(line, file=self.log_file, flush=True)

    @contextmanager
    def stage(self, name):
        started = time.monotonic()
        result = {"status": "interrupted"}
        self.log("START", name)
        try:
            yield
        except Exception as exc:
            result = {"status": "failed", "error": str(exc)}
            self.log("FAIL", name, repr(exc))
        except KeyboardInterrupt:
            self.log("FAIL", name, "interrupted")
            raise
        else:
            result = {"status": "ok"}
            self.log("OK", name)
        finally:
            self.report["stages"][name] = dict(result, elapsed_s=round(time.monotonic() - started, 2))

    def record_command(self, args, cwd, timeout):
        argv = list(map(str, args))
        record = {"argv": argv, "cwd": str(cwd) if cwd else None, "timeout_s": timeout}
        self.report["commands"].append(record)
        self.log("$", f"[{cwd}]" if cwd else "", shlex.join(argv), f"(timeout {timeout:g}s)")
        return record

    def work_left(self):
        remaining = self.deadline - time.monotonic()
        if self.cancel.is_set() or remaining <= 0:
            raise Deadline("work cancelled or work deadline reached")
        return remaining

    def command(self, args, timeout=60, *, cwd=None, env=None, output=None, echo=False):
        record = self.record_command(args, cwd, timeout)
        if output is not None:
            record["stdout"] = str(output.relative_to(self.out))
        if self.dry:
            return ""
        argv = record["argv"]
        end = time.monotonic() + min(timeout, self.work_left())
        # Put long output on disk to keep memory bounded and preserve partial logs on timeout.
        with (output.open("w+", encoding="utf-8") if output else tempfile.TemporaryFile(
                mode="w+", encoding="utf-8")) as capture:
            stream = capture if output or echo else self.log_file
            with subprocess.Popen(argv, cwd=cwd, env=env or self.env, start_new_session=True,
                                  stdout=stream, stderr=self.log_file if output else subprocess.STDOUT) as proc:
                try:
                    while True:
                        remaining = min(end - time.monotonic(), self.work_left())
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(argv, timeout)
                        try:
                            record["rc"] = proc.wait(timeout=min(remaining, 2))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                except BaseException:
                    stop_group(proc)
                    raise
                if record["rc"]:
                    stop_group(proc)
            if echo:
                capture.seek(0)
                value = capture.read().strip()
                if value:
                    self.log(value)
            else:
                value = ""
        if record["rc"]:
            raise RuntimeError(f"{argv[0]} exited {record['rc']}; see {output or 'run.log'}")
        return value

    def preflight(self):
        self.command(["cat", "/etc/os-release"], echo=True)
        self.command(["getconf", "GNU_LIBC_VERSION"], echo=True)
        self.command(["df", "-h", FI], echo=True)
        self.command(["free", "-h"], echo=True)
        self.log("Ubuntu release:", self.ubuntu, "(dry run assumes the 24.04 G4 image)" if self.dry else "")
        if not self.dry:
            if self.ubuntu not in UBUNTU or os.uname().machine != "x86_64":
                raise RuntimeError(f"expected Ubuntu 22.04 or 24.04 x86_64, got VERSION_ID {self.ubuntu!r}")
            if self.model.is_file() and self.model.stat().st_size == PACK_BYTES:
                required = 20
            else:
                required = 55
            if shutil.disk_usage(FI).free < required * 1024**3:
                raise RuntimeError(f"expected at least {required} GiB free for the pack, CUDA and build")

    def gpu_snapshot(self, label):
        self.command(["nvidia-smi", "-i", "0", "-q", "-d", "POWER,CLOCK"],
                     output=self.out / f"nvidia-smi-{label}.log")
        row = self.command(["nvidia-smi", "-i", "0", "--query-gpu=" + ",".join(GPU_FIELDS),
                            "--format=csv,noheader,nounits"], echo=True)
        if self.dry:
            return
        values = dict(zip(GPU_FIELDS, next(csv.reader([row], skipinitialspace=True)), strict=True))
        write_json(self.out / f"nvidia-smi-{label}.json", values)
        if ("RTX PRO 6000 Blackwell Server" not in values["name"] or values["compute_cap"] != "12.0"
                or int(values["memory.total"]) < 90000):
            raise RuntimeError(f"expected 96 GB RTX PRO 6000 Blackwell Server (SM 12.0), got {row}")

    def stage_inputs(self):
        self.log("Stage clients and fixtures:", ", ".join(INPUTS))
        if self.dry:
            return
        embedded = globals().get("FILES", {})
        bench = Path(__file__).resolve().parents[1] / "bench" if not embedded else None
        for name in INPUTS:
            target = self.out / "bench" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if embedded:
                target.write_bytes(base64.b64decode(embedded[name], validate=True))
            else:
                shutil.copyfile(bench / name, target)

    def python_tools(self):
        apt = ["apt-get", "-o", "Acquire::Retries=2", "-o", "DPkg::Lock::Timeout=60"]
        if self.dry or not self.python.is_file():
            # Colab's Python may lack a working ensurepip. The apt interpreter has a matching venv package.
            try:
                self.command([*apt, "install", "-y", "--no-install-recommends", "python3-venv"], 150)
                self.command(["/usr/bin/python3", "-m", "venv", self.tools])
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if isinstance(exc, Deadline):
                    raise
                self.log("Using Colab Python with get-pip:", exc)
                self.command([sys.executable, "-m", "venv", "--without-pip", self.tools])
                self.command(["curl", "-fLsS", "--retry", "2", "-o", self.work / "get-pip.py",
                              "https://bootstrap.pypa.io/get-pip.py"])
                self.command([self.python, self.work / "get-pip.py"], 120)
        self.command([self.python, "-m", "pip", "install", "cmake>=3.30,<5", "uv", "huggingface_hub", "hf_xet"],
                     240)
        self.command([self.cmake, "--version"], echo=True)

    def native_tools(self):
        apt = ["apt-get", "-o", "Acquire::Retries=2", "-o", "DPkg::Lock::Timeout=60"]
        repo = f"{CUDA_APT}/ubuntu{self.ubuntu.replace('.', '')}/x86_64"
        sources = [Path("/etc/apt/sources.list"), *Path("/etc/apt/sources.list.d").glob("*")] if not self.dry else []
        configured = [str(p) for p in sources if p.is_file() and repo in p.read_text(errors="replace")]
        if configured:
            # A second entry with another Signed-By makes apt-get update fail on Colab images (ninfer_g4.py).
            self.log("NVIDIA CUDA apt repository already configured in", ", ".join(configured))
        else:
            keyring = self.work / "cuda-keyring.deb"
            self.command(["curl", "-fLsS", "--retry", "2", "-o", keyring, f"{repo}/cuda-keyring_1.1-1_all.deb"])
            self.command(["dpkg", "-i", keyring])
        # Ubuntu 24.04 ships gcc-13 in main; only 22.04 (GCC 11) needs the toolchain PPA.
        if self.ubuntu == "22.04" and not Path("/usr/bin/g++-13").exists():
            self.command(["add-apt-repository", "-y", "-n", "ppa:ubuntu-toolchain-r/test"], 120)
        try:
            self.command([*apt, "update"], 180)
        except RuntimeError as exc:
            if isinstance(exc, Deadline):
                raise
            self.log("apt update reported an error; checking package installation:", exc)
        self.command([*apt, "install", "-y", "--no-install-recommends", "build-essential", "gcc-13", "g++-13",
                      "ninja-build", "git", "cuda-toolkit-13-4"], 900)
        self.command(["g++-13", "--version"], echo=True)
        self.command([CUDA / "bin/nvcc", "--version"], echo=True)

    def compat(self):
        # Unpack only user-space forward-compat libraries. Keep the VM's R580 kernel driver/NVML.
        compat = self.work / "compat"
        if self.dry or not (compat / "usr/local/cuda-13.4/compat/libcuda.so.1").is_file():
            if self.dry:
                self.unpack_compat(self.work / "packages")
            else:
                with tempfile.TemporaryDirectory(dir=self.work, prefix="cuda-packages-") as directory:
                    self.unpack_compat(Path(directory))
        if not self.dry and not (compat / "usr/local/cuda-13.4/compat/libcuda.so.1").is_file():
            raise RuntimeError("missing CUDA 13.4 compatibility libcuda.so.1")

    def unpack_compat(self, directory):
        self.command(["apt-get", "download", "cuda-compat-13-4"], 180, cwd=directory)
        deb = directory / "cuda-compat-13-4_*.deb" if self.dry else next(directory.glob("cuda-compat-13-4_*.deb"))
        self.command(["dpkg-deb", "-x", deb, self.work / "compat"], 60)

    def build(self):
        with self.stage("install CUDA 13.4, GCC 13 and Ninja"):
            self.native_tools()
        with self.stage("extract CUDA 13.4 forward compatibility"):
            self.compat()
        with self.stage("verify Basalt checkout and release tag"):
            git = ["git", "-c", "credential.helper="]
            if self.dry or not (self.repo / ".git").is_dir():
                self.command([*git, "clone", "--no-checkout", REPO, self.repo], 240)
            self.command([*git, "fetch", "--depth=1", REPO, COMMIT,
                          "refs/tags/v0.7.3:refs/tags/v0.7.3"], 180, cwd=self.repo)
            self.command([*git, "checkout", "--detach", COMMIT], cwd=self.repo)
            refs = self.command([*git, "rev-parse", "HEAD", "refs/tags/v0.7.3", "v0.7.3^{commit}"],
                                cwd=self.repo, echo=True)
            if not self.dry and refs.splitlines() != [COMMIT, TAG_OBJECT, TAG_COMMIT]:
                raise RuntimeError(f"unexpected Basalt refs after fetch: {refs}")
        with self.stage("configure qwen4exp Release"):
            if not self.dry and self.report["stages"]["verify Basalt checkout and release tag"]["status"] != "ok":
                raise RuntimeError("Basalt checkout verification failed")
            self.command([self.cmake, "--preset", "release", "-DBASALT_MODELS=qwen4exp",
                          "-DCMAKE_CUDA_ARCHITECTURES=120", "-DCMAKE_C_COMPILER=/usr/bin/gcc-13",
                          "-DCMAKE_CXX_COMPILER=/usr/bin/g++-13", "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13",
                          f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc", f"-DCUDAToolkit_ROOT={CUDA}",
                          f"-DBASALT_UV={self.tools}/bin/uv"], 240, cwd=self.repo, env=self.runtime)
        with self.stage("build qwen4exp and locked server venv"):
            if not self.dry and self.report["stages"]["configure qwen4exp Release"]["status"] != "ok":
                raise RuntimeError("Basalt configure failed")
            jobs = 24 if self.dry else min(24, len(os.sched_getaffinity(0)))
            self.command([self.cmake, "--build", "--preset", "release", "--parallel", jobs], 1800,
                         cwd=self.repo, env=self.runtime)

    def download(self):
        with self.stage("download and verify NVFP4 pack"):
            self.command([self.tools / "bin/hf", "download", HF_REPO, PACK, "--revision", HF_REV,
                          "--local-dir", self.model.parent], 2100)
            if not self.dry and self.model.stat().st_size != PACK_BYTES:
                raise RuntimeError(f"pack size differs from {PACK_BYTES} bytes")
            sha = self.command(["sha256sum", self.model], 240, echo=True)
            if not self.dry and sha.split()[0] != PACK_SHA256:
                raise RuntimeError("pack SHA-256 mismatch")

    def prepare(self):
        self.log("Run native setup/build and model download concurrently after Python tool setup.")
        if self.dry:
            self.download()
            self.build()
            return
        with ThreadPoolExecutor(max_workers=2) as pool:
            download = pool.submit(self.download)
            build = pool.submit(self.build)
            try:
                build.result()
                download.result()
            except BaseException:
                self.cancel.set()
                raise

    def require_artifacts(self):
        if self.dry:
            return
        for name in ("verify Basalt checkout and release tag", "configure qwen4exp Release",
                     "download and verify NVFP4 pack"):
            if self.report["stages"][name]["status"] != "ok":
                raise RuntimeError(f"prerequisite failed: {name}")

    def community(self, trial):
        self.require_artifacts()
        name = f"community-{trial}"
        directory = self.out / name
        raw = self.out / f"{name}.stdout.log"
        self.log("Community preset owns --kv int8, default DFlash 2 and context sizing. Trial", trial)
        self.command([self.repo / "bin/basalt-bench", "--community", "--model", self.model,
                      "--submitter", TAG, "--community-dir", directory, "--logs", directory / "engine-logs"],
                     420, cwd=self.repo, env=self.runtime, output=raw)
        if self.dry:
            return
        rows = list((directory / "runs").glob("*/*.json"))
        if len(rows) == 1:
            row = read_json(rows[0])
        else:
            # A valid row is printed even if the upstream tool could not write its own file.
            content = raw.read_text(encoding="utf-8").split("COMMUNITY ROW:\n", 1)
            if len(content) != 2:
                raise RuntimeError(f"community row absent in {raw}")
            row, _ = json.JSONDecoder().raw_decode(content[1].lstrip())
        self.report["community"][name] = row
        write_json(self.out / f"{name}.json", row)
        fields = ("decode_tps", "decode_conv_tps", "decode_struct_tps", "decode_prose_tps",
                  "accept_conv_pct", "accept_struct_pct", "accept_prose_pct", "prefill_16k_tps",
                  "prefill_64k_tps", "engine_args")
        self.log("BASALT RESULT", name, json.dumps({key: row.get(key) for key in fields}))
        if row.get("preset") != "community-1" or row.get("kv") != "int8" or any(key not in row for key in fields):
            raise RuntimeError("community row missing the required int8 performance or acceptance fields")

    def setup_server(self):
        config = self.out / "basalt-config.json"
        wrapper = self.out / "basalt-python"
        bootstrap = self.out / "openai_token_ids.py"
        model = {"model": str(self.model), "alias": "qwen4", "gpu": 0, "kv": "int8",
                 "max-context": CONTEXT, "max-running": max(CONCURRENCY), "kv-pool": "full",
                 "prompt-cache": 0, "ple-io": "ram"}
        settings = {"version": 2, "models": [model], "server": {"host": "127.0.0.1", "port": PORT}}
        self.report["server_config"] = settings
        self.log("Server config:", json.dumps(settings))
        self.log("OpenAI adapter:", bootstrap, "(committed token IDs for return_token_ids streams)")
        if not self.dry:
            write_json(config, settings)
            bootstrap.write_text(TOKEN_ID_BOOTSTRAP, encoding="utf-8")
            python = shlex.quote(str(self.repo / ".venv/bin/python"))
            wrapper.write_text(f'''#!/bin/sh
if [ "$1" = "-m" ] && [ "$2" = "serve.server" ]; then
    shift 2
    exec {python} {shlex.quote(str(bootstrap))} "$@"
fi
exec {python} "$@"
''', encoding="utf-8")
            wrapper.chmod(0o755)
        return [self.basalt, "serve", "--config", config, "--python", wrapper]

    @contextmanager
    def server(self):
        self.require_artifacts()
        args = self.setup_server()
        record = self.record_command(args, self.repo, 480)
        self.log("Wait for /health loaded, confirm qwen4 via /v1/models and audit /metrics slots.")
        if self.dry:
            yield
            return
        self.work_left()
        with (self.out / "basalt-serve.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(record["argv"], cwd=self.repo, env=self.runtime,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as proc:
                try:
                    self.wait_for_server(proc)
                    with self.stage("audit server context and slots"):
                        metrics = self.api_json("/metrics?model=qwen4")
                        write_json(self.out / "server-ready.metrics.json", metrics)
                        engine = metrics["engine"]
                        if engine.get("batch_slots_granted") != max(CONCURRENCY) or int(
                                engine.get("max_context") or 0) < CONTEXT:
                            raise RuntimeError(f"expected {max(CONCURRENCY)} slots with {CONTEXT} context each")
                    yield
                finally:
                    stop_group(proc)
                    record["rc"] = proc.returncode
                    self.log("STOP basalt serve")

    @staticmethod
    def api_json(endpoint):
        with urllib.request.urlopen(URL + endpoint, timeout=2) as response:
            return json.load(response)

    def wait_for_server(self, proc):
        until = min(self.deadline, time.monotonic() + 480)
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"basalt serve exited {proc.returncode}; see basalt-serve.log")
            try:
                health = self.api_json("/health")
                if health.get("loaded") is True:
                    models = self.api_json("/v1/models")
                    if "qwen4" in {model["id"] for model in models["data"]}:
                        write_json(self.out / "server-ready.health.json", health)
                        write_json(self.out / "server-ready.models.json", models)
                        return
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
                pass  # still starting: refused, 503, or a partial/odd body
            time.sleep(1)
        raise RuntimeError("basalt serve readiness timed out; see basalt-serve.log")

    def client(self, script, name, flags, timeout):
        bench = self.out / "bench"
        self.command([self.python, bench / f"{script}.py", "--url", URL, "--model", "qwen4",
                      "--tag", name, "--out", self.out, *flags], timeout, cwd=bench)

    def smoke(self):
        summary_file = self.out / "smoke.summary.json"
        try:
            self.client("fastbench", "smoke", ["--suite", "smoke", "--prompts", "prompts_smoke.jsonl",
                                               "--temperature", "0", "--max-tokens", "512", "--usage-timing"], 150)
        finally:
            if not self.dry and summary_file.is_file():
                self.report["smoke"] = read_json(summary_file)
                self.log("BASALT RESULT smoke per-kind", json.dumps(self.report["smoke"]["per_kind"]))
        if not self.dry and "smoke" not in self.report:
            raise RuntimeError(f"missing {summary_file.name}")

    def wave(self, name, concurrency, temperature, *, max_tokens=WAVE_TOKENS, warmup=False):
        summary_file = self.out / f"{name}.conc_summary.json"
        try:
            self.client("concbench", name, ["--mode", "wave", "--fixture", FIXTURE, "--conc", concurrency,
                                           "--temperature", temperature, "--max-tokens", max_tokens],
                        # A killed client writes no summary at all: leave room for a slow batched engine.
                        120 if warmup else 150 + 5 * concurrency)
        finally:
            if not self.dry and summary_file.is_file():
                summary = read_json(summary_file)
                point = summary["points"][str(concurrency)]
                steady = point["steady"]["decode_tokens_per_second"]
                valid = (not point["n_err"] and point["completion_tokens"] == concurrency * max_tokens
                         and steady is not None and 0 < steady < math.inf)
                result = dict(point, concurrency=concurrency, sampling=summary["sampling"],
                              same_length_steady=valid)
                if not warmup and temperature == "0":
                    result["d0_steady_tok_s"] = D0[concurrency]
                    result["ratio_vs_d0"] = steady / D0[concurrency] if valid else None
                self.report["waves"][name] = result
                self.log("BASALT RESULT", name, f"C={concurrency}", f"steady_tok_s={steady}",
                         f"whole_wave_tok_s={point['whole_wave_tok_s']:.1f}", f"errors={point['n_err']}",
                         f"same_length_steady={valid}", f"reason={point['steady_unavailable_reason']!r}")
        if not self.dry and name not in self.report["waves"]:
            raise RuntimeError(f"missing {summary_file.name}")
        if not self.dry and not warmup and not self.report["waves"][name]["same_length_steady"]:
            raise RuntimeError("wave did not meet run34's full token budget and client steady timing criteria")

    def execute(self):
        self.log("Basalt G4 tag", TAG, "commit", COMMIT, "v0.7.3 tag", TAG_OBJECT, "commit", TAG_COMMIT)
        self.log("NVFP4 pack", PACK, f"{PACK_BYTES} bytes", f"at {HF_REPO}@{HF_REV}")
        self.log("Deadline", f"{self.report['deadline_min']:g} min", f"({ARCHIVE_RESERVE}s reserved for archive)")
        self.log("Runtime library path:", self.runtime["LD_LIBRARY_PATH"])
        with self.stage("preflight"):
            self.preflight()
        with self.stage("GPU audit before workloads"):
            self.gpu_snapshot("before")
        with self.stage("stage benchmark clients"):
            self.stage_inputs()
        with self.stage("install Python build and download tools"):
            self.python_tools()
        self.prepare()
        with self.stage("basalt doctor"):
            self.command([self.basalt, "doctor", "--json"], 90, cwd=self.repo,
                         env=self.runtime, output=self.out / "doctor.json")
        for trial in (1, 2):
            with self.stage(f"community trial {trial}"):
                self.community(trial)
        with self.stage("basalt serve and OpenAI clients"), self.server():
            with self.stage("single-user smoke"):
                self.smoke()
            with self.stage("wave warmup C=32"):
                self.wave("wave-warmup", 32, "0", max_tokens=256, warmup=True)
            for sampling, temperature in (("greedy", "0"), ("t06", "0.6")):
                for concurrency in CONCURRENCY:
                    with self.stage(f"wave {sampling} C={concurrency}"):
                        self.wave(f"wave-{sampling}-c{concurrency}", concurrency, temperature)
            with self.stage("GPU audit with server loaded"):
                self.gpu_snapshot("server-loaded")
        with self.stage("Basalt version"):
            version = self.command([self.basalt, "--version"], cwd=self.repo, env=self.runtime, echo=True)
            self.report["basalt"]["version_output"] = version
        with self.stage("GPU audit after workloads"):
            self.gpu_snapshot("after")
        if self.report["stages"]["community trial 2"]["status"] == "ok":
            self.report["preferred_community_trial"] = "community-2"


def archive_results(run, log_path, end_marker):
    archive = FI / "results.tgz"
    temporary = FI / "results.tgz.tmp"
    # Publish the archive before writing the marker that tells the launcher to pull it.
    with tempfile.TemporaryDirectory(dir=FI) as staging:
        snapshot = Path(staging) / "run.log"
        shutil.copyfile(log_path, snapshot)
        with snapshot.open("a", encoding="utf-8") as copy:
            print(end_marker, file=copy)
        with subprocess.Popen(["tar", "-czf", temporary, "-C", FI, run.out.relative_to(FI),
                               "-C", staging, "run.log"], stderr=run.log_file, start_new_session=True) as proc:
            try:
                status = proc.wait(timeout=max(0, run.finish_by - time.monotonic() - 10))
            except BaseException:
                stop_group(proc)
                raise
            if status:
                raise RuntimeError(f"tar exited {status}")
    temporary.replace(archive)


def main():
    start = time.monotonic()
    if os.environ.get("FI_DRY") == "1":
        run = Run(FI / "out" / f"{TAG}-DRY", start, dry=True)
        run.execute()
        run.log("ALL DONE (dry run)")
        return int(any(stage["status"] != "ok" for stage in run.report["stages"].values()))

    output = FI / "out" / f"{TAG}-{time.time_ns()}"
    output.mkdir(parents=True)
    (FI / TAG).mkdir(exist_ok=True)
    (FI / "results.tgz").unlink(missing_ok=True)
    log_path = FI / "run.log"
    stop = threading.Event()
    worker = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    with log_path.open("w", buffering=1, encoding="utf-8") as log:
        run = Run(output, start, log)
        worker.start()
        try:
            try:
                run.execute()
            except (Exception, KeyboardInterrupt) as exc:
                run.report["error"] = repr(exc)
                traceback.print_exc(file=log)
                run.log("FAIL g4b run", repr(exc))
            failed = [name for name, stage in run.report["stages"].items() if stage["status"] != "ok"]
            rc = int(bool(failed or run.report.get("error")))
            elapsed = (time.monotonic() - start) / 60
            run.report.update(failed_stages=failed, status=rc, elapsed_min=round(elapsed, 2))
            end = f"ALL DONE in {elapsed:.1f} min (rc={rc})"
            try:
                write_json(output / "g4b-summary.json", run.report)
                archive_results(run, log_path, time.strftime("%H:%M:%S ") + end)
            except (Exception, KeyboardInterrupt) as exc:
                rc = 1
                end = f"ALL DONE (rc=1, archive failed: {exc})"
            run.log(end)
        finally:
            stop.set()
            worker.join()
    return rc


if __name__ == "__main__":
    status = main()
    if "__file__" in globals():  # as a Colab cell (no __file__), end quietly like ninfer_g4.py
        sys.exit(status)
