# P2 smoke v3 on one Colab GPU (G4 = RTX PRO 6000, or A100-80). Runs as ONE blocking cell (built by build_launcher.py).
# Order: preflight -> pinned install -> bandwidth test -> tiny-model runtime check (catches CUDA/driver problems BEFORE
# the 114 GB download) -> pinned download -> configs [nospec, mtp3, nospec_b] -> strict parity -> tar.
# Strict reference is FORCED by flags: --dtype bfloat16 --kv-cache-dtype bfloat16 --attention-config.indexer_kv_dtype bf16.
# Safety: everything inside try/finally (ALL DONE always written); heartbeat file for an external watcher; each server/bench
# in its own process group, SIGKILLed after SIGTERM; GPU must be free before the next start or we abort; global deadline.
import base64, csv, gzip, json, os, re, signal, subprocess, sys, tempfile, threading, time, urllib.request
from contextlib import contextmanager
from math import prod
from pathlib import Path
from runpy import run_path
from shlex import quote
from shutil import rmtree, which
from statistics import mean, stdev

T_START = time.time()
PLAN = os.environ.get("FI_PLAN", "run34")
RUN25 = PLAN == "run25"
RUN26 = PLAN == "run26"
RUN27 = PLAN == "run27"
RUN28 = PLAN == "run28"
RUN29 = PLAN == "run29"
RUN29B = PLAN == "run29b"
RUN29_FAMILY = RUN29 or RUN29B
RUN30 = PLAN == "run30"
RUN31 = PLAN == "run31"
RUN32 = PLAN == "run32"
RUN33 = PLAN == "run33"
RUN34 = PLAN == "run34"
RUN35 = PLAN == "run35"
RUN36 = PLAN == "run36"
RUN37 = PLAN == "run37"
RUN38 = PLAN == "run38"
RUN39 = PLAN == "run39"
RUN40 = PLAN == "run40"
PUBLIC_PLANS = RUN26 or RUN27 or RUN28 or RUN29_FAMILY or RUN30 or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40
if not PUBLIC_PLANS:
    raise SystemExit(f"Unknown public plan {PLAN!r}. Choose run26 through run40 (including run29b).")
LOSSY_C1 = PLAN in ("run23", "run25", "run26", "run28")
LOCAL_MODELS = LOSSY_C1 or PUBLIC_PLANS or PLAN in ("run17", "run18", "run24", "run27")
NEW_PLAN = LOCAL_MODELS or PLAN == "run13e"
RUN22 = PLAN in ("run22a", "run22b")
TIMED_PLAN = NEW_PLAN or RUN22 or PLAN in ("run16", "run19", "run20", "run21")
DEADLINE_S = float(os.environ.get("FI_DEADLINE_MIN", "118")) * 60
if TIMED_PLAN:
    DEADLINE_S = min(DEADLINE_S, (60 if PLAN == "run13e" else 70 if RUN29B else 45 if RUN40 else 90 if RUN39
                                 else 100 if RUN30 or RUN31 or RUN33 or RUN35 or RUN36 or RUN37 or RUN38
                                 else 105 if RUN32 or RUN34 else 115 if RUN29 else 118) * 60)
ARM_RESERVE_S = 0
FI = "/content/fi"; RUN = f"{FI}/runs"; os.makedirs(RUN, exist_ok=True)
LOG = open(f"{FI}/run.log", "w", buffering=1)
VLLM_COMMIT = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"
VLLM_VER = "0.35.0rc1.dev647+g32f238dfd"
MODEL_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MODEL = "/content/models/Qwen4-35B-A3B"
PY = f"{FI}/.venv/bin/python"
STRICT = ["--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16", "--attention-config.indexer_kv_dtype", "bf16"]
RUN19_SUITES = ("smoke", "copy")
RUN22_ARM_MIN = 7.3  # run16/run20 server startup plus the C=1 smoke suite
RUN25_SETUP_MIN = 12  # install, tiny-model check, and the BF16 download
RUN25_CLEANUP_MIN = 3
MOE_FI, ROUTE_FI, MOE_ROUTE = (f"patch_vllm_{name}" for name in ("moe_fi", "moe_route_fi", "moe_route"))
C12_HEAD, HC_FUSE, SM120_PLANS, BI_NOPAD, MTP_VOCAB = (
    f"patch_vllm_{name}" for name in ("c12_head", "hc_fuse", "sm120_plans", "bi_nopad", "mtp_vocab")
)
V2_CUBIN = f"{FI}/engine/kernels/fi_kernels_v2_sm120a.cubin"
ROUTE_CUBIN = f"{FI}/engine/kernels/fi_route_sm120a.cubin"
HC_QUANT = "patch_vllm_hc_quant"
NVFP4_DENSE = "patch_vllm_nvfp4_dense"
RUN28_OFF = {"FI_RUN28_SPLIT_HC": "0", "FI_RUN28_NVFP4_HEAD": "0", "FI_RUN28_DFLASH_FP8_HEAD": "0",
             "FI_HC_QUANT": "off", "FI_C12_HEAD": "0", "FI_C12_ARGMAX": "0", "FI_C12_KEEP_BF16": "0",
             "FI_HC_FUSE": "0", "FI_SM120_PLANS": "0", "FI_BI_NOPAD": "0", "FI_MOE_TRACE": "0"}
RUN28_CONTROL = "q_nvfp4x_marlin_body_attn8"
K30 = "patch_vllm_k30"
K31 = "patch_vllm_k31"
RUN33_TRACES = ("run31_best_combo.routes.jsonl", "run31_d_gdn_fused.routes.jsonl")
RUN36_PATCHES = {
    "HC": ("FI_HC_TRITON120", "patch_vllm_hc_triton120"),
    "MOEALIGN": ("FI_MOE_ALIGN1CTA", "patch_vllm_moe_align1cta"),
    "CTXKV": ("FI_DFL_CTXKV", "patch_vllm_dflash_ctxkv"),
}
RUN36_LADDER = (1, 8, 32)
RUN36_D0_END_MIN = 7
RUN37_NVFP4_ORDER = ("A0", "A1", "A3", "C1", "C1", "A3", "A1", "A0")
RUN37_BF16_ORDER = ("L_ctrl", "L", "L+OV", "L+OV", "L")
RUN37_PATCHES = {"adapt": "patch_vllm_dflash_adapt", "rowmask": "patch_vllm_moe_rowmask",
                 "overlap": "patch_vllm_gdn_overlap", "align": "patch_vllm_moe_align1cta"}
RUN37_WIDTH_MS = "5.0,5.2,5.4,5.6,5.8,6.0,6.2,6.4"
RUN38_NVFP4_ORDER = ("B0", "N1", "N1", "B0")
RUN38_BF16_ORDER = ("L_ctrl", "L+OVs", "L", "L+OVs", "L_ctrl")
RUN38_X1_MIN, RUN38_BF16_MIN = 45, 40
RUN38_NVFP4_ARM_MIN, RUN38_BF16_ARM_MIN = 5, 8
RUN38_QUALITY = {("B0", 1), ("N1", 1), ("B0", 2)}
# Same D0 recipe, reference and teacher-forced KL harness in archived run32 D and run34 D0.
RUN37_D0_KL = (0.08422880617316272, 0.08408240245876929)
# The two archived values differ by only 0.17%, so a third same-recipe sample exceeds their max about
# one time in three. KL is teacher-forced prefill, where neither ADAPT nor the 8-row mask runs. Allow 1% headroom.
RUN37_KL_CEILING = 1.01 * max(RUN37_D0_KL)
K32 = "patch_vllm_k32"
RUN30_CORE = ("gdn", "qsa", "shared")
RUN30_GATE_MIN, RUN30_BENCH_MIN, RUN30_DOWNLOAD_MIN, RUN30_ARM_MIN = 8, 15, 7, 12
# run31: the 1-user server is run26 best_combo + K30 exactly as run30 arm C (FI_K30=1, draft,gdn,qsa,shared).
# This is the WQ config that run30's `test_k30.py --gpu --bench` validated and published on the G4
# (WQ GATE: GO classes=gdn,qsa,shared).
# Rerunning the bench would need the 70 GB BF16 checkpoint, so run31 embeds it and only rebuilds the cubin.
RUN31_WQ_CONFIG = {"12288x2048": {"kw": 1, "splits": 1}, "2048x4096": {"kw": 4, "splits": 1},
                   "1024x2048": {"kw": 4, "splits": 1}, "2048x512": {"kw": 4, "splits": 1},
                   "9216x2048": {"kw": 4, "splits": 1}, "248320x2048": {"kw": 4, "splits": 1},
                   "320x8192": {"kw": 4, "splits": 8}, "8192x256": {"kw": 4, "splits": 1}}
RUN31_K30_CLASSES = "draft,gdn,qsa,shared"
RUN32_NINFER = {"greedy_c1": 1115, "greedy_c8": 4185, "sampled_c1": 1011, "sampled_c8": 4047,
                "greedy_c32": 8715}
RUN34_LADDER = (1, 8, 16, 32)
RUN34_NINFER = RUN32_NINFER | {"greedy_c16": 6190, "sampled_c16": 5998, "sampled_c32": 8508}
RUN34_MIXED_MTP3 = {64: 4330, 128: 5841, 256: 7822}
# run29b client steady tok/s. The recorded 537 tok/s at C=1 is whole-wave;
# run34 divides steady by steady, so use steady for both arms and compare each arm with its run29b twin.
RUN34_BF16_REFERENCE = {"L_ctrl": ("g_bf16_ctrl", {1: 545.71, 32: 5177.42}),
                        "L": ("g_bf16_fused", {1: 539.29, 32: 5395.96})}
RUN30_C_SMOKE_TPS = 489.43  # run30 arm C fastbench smoke decode tok/s (same recipe), for comparison only
GDN_FUSED = "patch_vllm_gdn_fused"
DFL_STRUCT = "patch_vllm_dflash_struct"
FP8_TARGETS = {"targets": {pattern: "fp8_per_channel" for pattern in (
    r"re:.*\.linear_attn\.(in_proj_qkvz|out_proj)$",
    r"re:.*\.self_attn\.(qkv_proj|o_proj)$",
    r"re:.*\.mlp\.shared_expert\.(gate_up_proj|down_proj)$",
    "re:.*lm_head$",
)}}
C12_REQUIRED = (
    "ALL c12 NUMPY ROUNDTRIP TESTS PASSED",
    "PASS: GPU-suite env scoping",
    "PASS: GPU cubin load refused during CUDA graph capture",
    "PASS: GPU gemv_mma2_c12_bf16 & gemv_mma2_c12_argmax lossless parity + batch invariance (M=1..8)",
    "PASS: GPU raw c12-decoded BF16 bits == original W bit for bit (4096x2048 incl. -0.0, subnormal, "
    "escapes; and all 65536 BF16 patterns",
    "PASS: GPU one-hot extraction through gemv_mma2_c12 == through unencoded gemv_mma2 bitwise",
    "PASS: GPU data mutants (one flipped code bit, one flipped mantissa bit) caught",
    "PASS: full-shape raw c12-decoded BF16 bits == original W bit for bit (248320x2048)",
    "ALL FI_C12_HEAD=1 TESTS PASSED",
    "PASS: all 8 kernel mutants killed",
)


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n")


def heartbeat():
    while True:
        open(f"{FI}/heartbeat", "w").write(str(int(time.time()))); time.sleep(30)


threading.Thread(target=heartbeat, daemon=True).start()


def left():
    return DEADLINE_S - (time.time() - T_START)


def killgroup(p):
    """SIGTERM the group, wait for the leader, then SIGKILL the whole group regardless (workers may outlive the leader)."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=15 if NEW_PLAN or RUN22 or PLAN == "run21" else 45)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(3)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=5 if NEW_PLAN or RUN22 or PLAN == "run21" else 15)
    except subprocess.TimeoutExpired:
        pass


def sh(cmd, timeout=None, check=True):
    remaining = left() - ARM_RESERVE_S
    if TIMED_PLAN:
        remaining -= RUN25_CLEANUP_MIN * 60 if RUN25 or PUBLIC_PLANS else 90  # Leave time for cleanup and packaging.
        if remaining <= 0:
            if check:
                raise TimeoutError(f"{PLAN} deadline: {cmd[:120]}")
            log("SKIP before deadline:", cmd[:120])
            return -9
    log("$", cmd[:300])
    p = subprocess.Popen(cmd, shell=True, stdout=LOG, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        rc = p.wait(timeout=max(1 if TIMED_PLAN else 30, min(timeout or 1e9, remaining)))
    except subprocess.TimeoutExpired:
        killgroup(p); log("TIMEOUT:", cmd[:120]); rc = -9
    if check and rc != 0:
        raise RuntimeError(f"stage failed rc={rc}: {cmd[:120]}")
    return rc


def gpu_used_mib():
    r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def require_gpu_free(limit=180):
    t = time.time()
    while time.time() - t < limit:
        u = gpu_used_mib()
        if 0 <= u < 2000:
            return
        subprocess.run("pkill -9 -f 'vllm serve|EngineCore|VLLM::' ", shell=True)
        time.sleep(5)
    raise RuntimeError(f"GPU memory not freed ({gpu_used_mib()} MiB used)")


def serve(tag, model_path, extra, port, start_limit, env_extra=None, max_seqs=1, wrapper=()):
    """Start vllm serve; return (proc, slog, ready)."""
    args = [f"{FI}/.venv/bin/vllm", "serve", model_path, "--served-model-name", "qwen4", "--trust-remote-code",
            "--tensor-parallel-size", "1", "--max-num-seqs", str(max_seqs), "--host", "127.0.0.1", "--port", str(port)] + extra
    free_limit = 30 if RUN30 or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40 else 180
    if RUN29B or RUN30 or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40:
        free_limit = min(free_limit, max(1, left() - ARM_RESERVE_S - RUN25_CLEANUP_MIN * 60))
    require_gpu_free(limit=free_limit)
    log("START", tag, " ".join(args[2:]))
    slog = open(f"{RUN}/{tag}.server.log", "w"); t0 = time.time()
    env = dict(os.environ, VLLM_ENGINE_READY_TIMEOUT_S="3600", VLLM_USE_RUST_FRONTEND="0")
    if PLAN == "run21" or RUN22:
        env.pop("VLLM_TUNED_CONFIG_FOLDER", None)
    if RUN22:
        env.pop("FI_MOE_KERNEL", None)
        env.pop("FI_SM120_PLANS_FILE", None)
    if RUN25 or PUBLIC_PLANS:
        env.update(FI_DFL_BODY="0", FI_MTP_VOCAB="0")
    if PUBLIC_PLANS:
        for name in ("VLLM_TUNED_CONFIG_FOLDER", "FI_DFL_WIDTH_MS", "FI_DFL_VOCAB_CTX", "FI_MOE_CUBIN", "FI_MOE_KERNEL"):
            env.pop(name, None)
        env.update(FI_DFL_WIDTH="0", FI_DFL_WIDTH_FLOOR="bf16", FI_DFL_VOCAB="0", FI_DFL_SUFFIX="0",
                   FI_DFL_HEAD="bf16", FI_GDN_REPLAY="0", FI_GDN_REPLAY_CHECK="0", FI_BI_M8="0",
                   VLLM_BATCH_INVARIANT="0", FI_MOE_ROUTE="0", FI_MOE_ROUTE_FI="0")
    if RUN28:
        env.update(RUN28_OFF)
    if RUN29_FAMILY or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40:
        env.update(FI_GDN_FUSED="0", FI_DFL_STRUCT="0", VLLM_B12X_MOE_FP4_FORCE_A16="0")
    if RUN37 or RUN38 or RUN39 or RUN40:
        env.update(FI_DFL_ADAPT="0", FI_DFL_ADAPT_LOG_EVERY="200", FI_MOE_ROWMASK="0",
                   FI_GDN_OVERLAP="0", FI_MOE_ALIGN1CTA="0")
    if RUN38 or RUN40:
        env.pop("FI_GDN_OVERLAP_MAX_REQS", None)
    env.update(env_extra or {})  # per-config overrides (e.g. VLLM_USE_RUST_FRONTEND=1) win
    proc = subprocess.Popen([*wrapper, *args], stdout=slog, stderr=subprocess.STDOUT, preexec_fn=os.setsid, env=env)
    ready = False
    while (time.time() - t0 < start_limit
           and left() - ARM_RESERVE_S > (RUN25_CLEANUP_MIN * 60 if RUN25 or PUBLIC_PLANS else 120)):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5); ready = True; break
        except Exception:
            time.sleep(5)
    log(f"{tag} ready={ready} after {time.time()-t0:.0f}s, gpu used {gpu_used_mib()} MiB")
    if not ready:
        sh(f"tail -60 {RUN}/{tag}.server.log", check=False)
    return proc, slog, ready


def server_extra(cfg):
    extra = STRICT + ["--max-model-len", cfg.get("maxlen", MAXLEN), "--max-num-batched-tokens", str(cfg.get("mbt", 2048)),
                      "--language-model-only", "--no-enable-prefix-caching", "--disable-flashinfer-autotune"]
    if not cfg.get("seqs"):
        extra += ["--gpu-memory-utilization", cfg.get("gpu_util", os.environ.get(
            "FI_GPU_UTIL", "0.93" if IS_A100 else "0.90"))]
    elif cfg.get("qual"):
        extra += ["--gpu-memory-utilization", "0.95"]
    extra += cfg.get("extra", [])
    if cfg["spec"]:
        extra += ["--speculative-config", json.dumps(cfg["spec"])]
    return extra


def bench_summary(tag):
    try:
        stats = json.loads(Path(RUN, f"{tag}.summary.json").read_text())["all"]
        log(f"SUMMARY {tag}: tps={stats.get('tokens_over_decode_time_tps')} accept_len={stats.get('accept_len')}")
    except Exception:
        pass


def bench_parity(ref, tag):
    rc = sh(f"cd {FI} && {PY} fastbench.py --compare {RUN}/{ref}.jsonl {RUN}/{tag}.jsonl", check=False)
    bench_summary(tag)
    log(f"PARITY {ref} vs {tag}: {'PASS' if rc == 0 else 'FAIL'}")
    return rc == 0


def log_run24_startup(tag, server_log):
    startup = Path(server_log).read_text(errors="replace")
    concurrency = re.search(r"^.*Maximum concurrency for .*?$", startup, re.MULTILINE)
    if concurrency:
        log(tag, concurrency[0])
    else:
        log(tag, "Maximum concurrency unavailable in server log")
    pool = re.search(r"Extended KV cache to ([\d,]+) blocks", startup)
    if pool:
        # The hybrid allocator uses one block-ID pool for attention and Mamba.
        log(tag, f"KV + Mamba shared pool: {pool[1]} blocks")
    else:
        log(tag, "KV + Mamba shared pool block count unavailable in server log")
    # Memory items that decide residency (run 18: why BF16 replay holds 138): weights + replay buffers,
    # peak activation (mbt, seqs), CUDA graph pool (capture sizes), and the block size forced by the FP32 GDN page.
    for pattern in (r"Model loading took [\d.]+ GiB", r"Setting attention block size to \d+ tokens",
                    r"kv cache group sizes \([^)]*\)", r"Graph capturing finished in .*", r"Actual usage is .*?CUDAGraph memory",
                    r"'max_cudagraph_capture_size': \d+", r"'max_decode_cudagraph_capture_requests': \d+",
                    r"'max_prefill_cudagraph_capture_tokens': \d+", r"mamba_ssm_cache_dtype[^,]*"):
        found = re.search(pattern, startup)
        log(tag, found[0] if found else f"unavailable: {pattern}")
    groups = re.search(r"kv cache group sizes \(([^)]*)\)", startup)
    if pool and groups:
        # Requests up to one block long take one block per group, so this is the hard resident cap.
        n_groups = len([g for g in groups[1].split(",") if g.strip()])
        log(tag, f"RESIDENT CAP {int(pool[1].replace(',', '')) // n_groups} = {pool[1]} blocks / {n_groups} groups")


def log_body_startup(tag, mode, server_log):
    # The backend table groups identical kernels into counted rows.
    cutlass_linears = 0
    fused_context_kv = False
    full_graph = False
    for line in Path(server_log).read_text(errors="replace").splitlines():
        match = re.search(r"\blinear\s*\|\s*(\d+)\s*\|\s*CutlassFp8LinearKernel\s*\|", line)
        if match:
            cutlass_linears += int(match[1])
            log(tag, line)
        if re.search(rf"FI_DFL_BODY={mode} quantized \d+ drafter body linears", line):
            fused_context_kv |= "fused_context_kv=True" in line
            log(tag, line)
        if re.search(r"Capturing dflash2 CUDA graphs \(FULL\):\s*100%", line):
            full_graph = True
            log(tag, line)
    expected = 22 if mode == "fp8" else 21
    log(f"FI_DFL_BODY STARTUP {tag}: CutlassFp8LinearKernel linears={cutlass_linears}/{expected} "
        f"fused_context_kv={fused_context_kv} dflash2_full_graph={full_graph}")


def run19_bench(cfg, port, server_log):
    tag = cfg["tag"]
    completed = set()
    for suite in RUN19_SUITES:
        fixture = f"prompts_{suite}.jsonl"
        bench_tag = f"{tag}_{suite}"
        with open(server_log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            log_offset = stream.tell()
        rc = sh(f"cd {FI} && {PY} fastbench.py --url http://127.0.0.1:{port} --model qwen4 "
                f"--prompts {fixture} --tag {bench_tag} --out {RUN} --max-tokens 512 --seed 0",
                timeout=180 if suite == "smoke" else 360, check=False)
        log(f"{bench_tag} fastbench rc={rc}")
        if rc == 0:
            stats = json.loads(Path(RUN, f"{bench_tag}.summary.json").read_text())["all"]
            log(f"SUMMARY {bench_tag} tps={stats.get('tokens_over_decode_time_tps')} "
                f"accept_len={stats.get('accept_len')}")
            completed.add((tag, suite))

        if cfg["env"].get("FI_DFL_SUFFIX") == "1":
            time.sleep(2)  # the last request's counters log on the engine's next (empty) step
            with open(server_log, "rb") as stream:
                stream.seek(log_offset)
                text = stream.read()
            counts = re.findall(
                rb"FI_DFL_SUFFIX request=.*? suffix_rounds=(\d+) neural_rounds=(\d+) "
                rb"suffix_accepted=(\d+) neural_accepted=(\d+) copied_tokens=(\d+)",
                text,
            )
            waits = [float(ms) for ms in re.findall(rb"FI_DFL_SUFFIX request=.*? sampler_wait_ms=([\d.]+)", text)]
            suffix, neural, suffix_accepted, neural_accepted, copied = (
                sum(int(row[i]) for row in counts) for i in range(5)
            )
            # neural_accept_per_round vs dflw_auto accept_len - 1 flags a drafter that
            # lost context on ingest-only rounds; sampler_wait_ms is host time spent
            # blocked on the target verify before each drafter launch.
            log(f"FI_DFL_SUFFIX SUMMARY {bench_tag} requests={len(counts)} (includes warmups) "
                f"suffix_rounds={suffix} neural_rounds={neural} suffix_accepted={suffix_accepted} "
                f"neural_accepted={neural_accepted} mean_copied_length={copied / max(suffix, 1):.3f} "
                f"suffix_accept_per_round={suffix_accepted / max(suffix, 1):.3f} "
                f"neural_accept_per_round={neural_accepted / max(neural, 1):.3f} "
                f"copy_landed_frac={suffix_accepted / max(copied, 1):.3f} "
                f"sampler_wait_ms_per_round={sum(waits) / max(suffix + neural, 1):.3f}")
            if rc == 0 and not counts:
                log(f"WARNING {bench_tag}: no per-request suffix counters found")
    return completed


def run19_parity(configs, completed):
    passed = set()
    for cfg in configs:
        tag = cfg["tag"]
        ref = cfg.get("ref", "nospec")
        if tag == ref:
            continue
        for suite in RUN19_SUITES:
            if (ref, suite) not in completed or (tag, suite) not in completed:
                log(f"PARITY {suite} {ref} vs {tag}: UNVERIFIED (missing successful benchmark)")
                continue
            paths = [Path(RUN, f"{arm}_{suite}.jsonl") for arm in (ref, tag)]
            rc = sh(f"cd {FI} && {PY} fastbench.py --compare {paths[0]} {paths[1]}", check=False)
            same = rc == 0
            if tag == "dflw_auto_sfx_bi" and same:
                expected_ids = {json.loads(line)["id"] for line in
                                Path(FI, f"prompts_{suite}.jsonl").read_text().splitlines() if line.strip()}
                ref_rows, test_rows = [
                    {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}
                    for path in paths
                ]
                same = ref_rows.keys() == test_rows.keys() == expected_ids and all(
                    a["prompt_token_ids"] and a["prompt_token_ids"] == test_rows[key]["prompt_token_ids"]
                    and a["finish"] == test_rows[key]["finish"]
                    and a["stop_reason"] == test_rows[key]["stop_reason"]
                    for key, a in ref_rows.items()
                )
                if not same:
                    log(f"PARITY {suite} {ref} vs {tag}: prompt IDs, fixture coverage or stop metadata differ")
            log(f"PARITY {suite} {ref} vs {tag}: {'PASS' if same else 'FAIL'}")
            if same and tag == "dflw_auto_sfx_bi":
                passed.add(suite)
    if passed != set(RUN19_SUITES):
        raise RuntimeError(f"run19 exact BI parity did not pass on {sorted(set(RUN19_SUITES) - passed)}")


def download_local_model(repo, revision, path, *, timeout=1200):
    """Measure the pinned snapshot before downloading its files into /content/models."""
    log(f"DOWNLOAD {repo}@{revision} --local-dir {path}")
    script = """
import os, shutil, sys
from huggingface_hub import HfApi

repo, revision, dest, hf = sys.argv[1:]
files = HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=30).siblings
if not files or any(file.size is None for file in files):
    raise RuntimeError(f"missing file sizes for {repo}@{revision}")
size = sum(file.size for file in files)
free = shutil.disk_usage('/content').free
required = size + 15_000_000_000
print(f'DISK {repo}: free={free / 1e9:.2f} GB model={size / 1e9:.2f} GB required={required / 1e9:.2f} GB', flush=True)
if free < required:
    print(f'SKIP {repo}: free space below model size + 15 GB', flush=True)
    sys.exit(75)
os.execv(hf, [hf, 'download', repo, '--revision', revision, '--local-dir', dest])
"""
    return sh(f"HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 {PY} -c {quote(script)} "
              f"{quote(repo)} {quote(revision)} {quote(path)} {FI}/.venv/bin/hf", timeout=timeout, check=False)


def drop_local_model(path, *, diagnostics=True):
    log("DROP", path)
    try:
        rmtree(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        log("DROP FAILED", path, error)
    if not diagnostics:
        return
    for cmd in (["df", "-h", "/content"], ["du", "-sh", "/content/models"],
                "du -sh /root/.cache/huggingface /root/.cache/vllm /tmp 2>/dev/null; "
                "find /proc/[0-9]*/fd -lname '*(deleted)' 2>/dev/null | head -5"):
        try:
            subprocess.run(cmd, shell=isinstance(cmd, str), stdout=LOG, stderr=subprocess.STDOUT, timeout=30,
                           check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            log("DISK CHECK FAILED", error)


def run23_score(tag, qual_dir, purpose="C=128 selection"):
    try:
        speed = json.loads(Path(RUN, f"{tag}.summary.json").read_text())
        quality = json.loads(Path(qual_dir, "cmp.summary.json").read_text())
        tps = float(speed["all"]["tokens_over_decode_time_tps"])
        kl = float(quality["mean_kl_nats"])
        if not (0 < tps < float("inf") and 0 <= kl < float("inf")):
            raise ValueError("invalid throughput or mean KL")
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"SKIP {tag} for {purpose}: {error}")
        return None
    return tps, kl


def run23_arms(configs, scores, *, single_user=False):
    if single_user:
        yield from run25_arms(configs)
        return
    for cfg in configs:
        if scores and left() < 30 * 60:
            log("SKIP remaining C=1 arms from", cfg["tag"], "- reserving time for C=128")
            break
        yield cfg

    if not scores:
        log("SKIP run23 C=128 - no lossy arm completed fastbench and qual cmp")
        return
    # Build C's +0.03 nats allowance over the measured run7 BF16 scoring floor.
    bf16_kl = 0.028431235920742468
    eligible = []
    for tag, (tps, kl) in scores.items():
        excess = kl - bf16_kl
        log(f"RUN23 SCORE {tag}: tps={tps:.3f} mean_kl={kl:.5f} excess_kl={excess:+.5f}")
        if excess <= 0.03:
            eligible.append(tag)
    if not eligible:
        log("RUN23 no arm met the +0.03 excess KL gate. Measuring the fastest completed arm at C=128")
    winner = max(eligible or scores, key=lambda tag: scores[tag][0])
    log(f"RUN23 C=128 selected {winner}: C=1 tps={scores[winner][0]:.3f}")
    cfg = next(cfg for cfg in configs if cfg["tag"] == winner)
    conc = dict(cfg, tag=f"{winner}_conc", qual=None, seqs=256, mbt=8192, conc=[128, 256], drop_after=False)
    yield conc
    # run18 concern 2: SM120 captures graphs only up to 512 tokens, so C=256 x (1 + 7 drafts) verify steps and every
    # mixed step above 512 tokens ran eager. Same server with wider graphs, C=256 only (compare with the window above).
    graphs = {"max_prefill_cudagraph_capture_tokens": 4096, "max_decode_cudagraph_capture_requests": 256}
    yield dict(conc, tag=f"{winner}_conc_cg", conc=[256], drop_after=True,
               extra=[*cfg.get("extra", []), "--compilation-config", json.dumps(graphs)])


def run25_arms(configs):
    arms = list(configs)
    total = sum(cfg["est_min"] for cfg in arms)
    log(f"RUN25 estimated total={RUN25_SETUP_MIN + total + RUN25_CLEANUP_MIN} min "
        f"(setup={RUN25_SETUP_MIN}, arms={total}, cleanup={RUN25_CLEANUP_MIN}, cap={DEADLINE_S / 60:g})")
    for cfg in arms:
        log(f"RUN25 ESTIMATE {cfg['tag']}: {cfg['est_min']} min")
    available = min(left() / 60, DEADLINE_S / 60 - RUN25_SETUP_MIN) - RUN25_CLEANUP_MIN
    while arms and total > available:
        cfg = arms.pop()
        total -= cfg["est_min"]
        log(f"SKIP {cfg['tag']} - lowest priority, outside run25 time budget")
    for i, cfg in enumerate(arms):
        if left() < (cfg["est_min"] + RUN25_CLEANUP_MIN) * 60:
            for skipped in arms[i:]:
                log(f"SKIP {skipped['tag']} - run25 time budget exhausted")
            return
        yield cfg


def public_arm_groups(groups, setup_min):
    """Keep comparison pairs together when dropping low-priority work."""
    groups = list(groups)
    cleanup_min = RUN25_CLEANUP_MIN
    total = sum(cfg["est_min"] for group in groups for cfg in group)
    log(f"{PLAN.upper()} estimated total={setup_min + total + cleanup_min} min "
        f"(setup={setup_min}, arms={total}, cleanup={cleanup_min}, cap={DEADLINE_S / 60:g})")
    for group in groups:
        for cfg in group:
            log(f"{PLAN.upper()} ESTIMATE {cfg['tag']}: {cfg['est_min']} min")
    available = min(left() / 60, DEADLINE_S / 60 - setup_min) - cleanup_min
    while groups and total > available:
        for cfg in groups.pop():
            total -= cfg["est_min"]
            prefix = f"RUN29 RESULT {cfg['tag']} SKIP" if RUN29 else f"SKIP {cfg['tag']}"
            log(f"{prefix} - lowest priority, outside {PLAN} time budget")
    for i, group in enumerate(groups):
        if left() < (sum(cfg["est_min"] for cfg in group) + cleanup_min) * 60:
            for skipped in groups[i:]:
                for cfg in skipped:
                    prefix = f"RUN29 RESULT {cfg['tag']} SKIP" if RUN29 else f"SKIP {cfg['tag']}"
                    log(f"{prefix} - {PLAN} time budget exhausted")
            return
        yield group


def run26_arms(configs, scores, exact):
    completed = {}
    for group in public_arm_groups([*([cfg] for cfg in configs), exact], setup_min=12):
        for cfg in group:
            if cfg is exact[0]:
                if not prepare_run26_exact():
                    break
            pick = cfg.get("pick")
            if pick:
                candidates = [tag for tag in pick if tag in scores]
                if not candidates:
                    log(f"SKIP {cfg['tag']} - no successful H2H, smoke and quality comparison among {pick}")
                    continue
                winner = max(candidates, key=lambda tag: (scores[tag][0], -scores[tag][1]))
                log(f"RUN26 SELECT {cfg['tag']}: {winner} H2H={scores[winner][0]:.3f} KL={scores[winner][1]:.5f}")
                base = completed[winner]
                cfg = dict(base | cfg, env=base["env"] | cfg.get("env", {}))
            completed[cfg["tag"]] = cfg
            yield cfg


def prepare_run26_exact():
    if MOE_FI not in PATCHED:
        log("SKIP run26 exact pair - MoE FI patch unavailable")
        return False
    nvcc = (f"mkdir -p {FI}/engine && tar xzf {FI}/engine.tgz -C {FI}/engine && cd {FI}/engine && "
            "/usr/local/cuda/bin/nvcc -O3 -cubin -gencode arch=compute_120a,code=sm_120a "
            "-o kernels/fi_kernels_v2_sm120a.cubin kernels/fi_kernels_v2.cu")
    return (run22_gate((MOE_FI,), "run26_exact_nvcc", nvcc, 180)
            and run22_gate((MOE_FI,), "run26_moe_fi", f"{PY} {FI}/test_moe_fi.py --cubin {V2_CUBIN} --mutants",
                           480, required=("ALL FI_MOE_KERNEL=fi TESTS PASSED", "MUTANTS: 6/6 killed")))


def make_run28_configs(ref, control, dflash, body_env, body_needs, kv8_marlin):
    dense = run_path(f"{FI}/run28_nvfp4_dense.py")
    base = dict(control, tag=RUN28_CONTROL, est_min=10, env=RUN28_OFF | body_env,
                needs=[*body_needs, "patch_vllm_dflash_head"],
                extra=kv8_marlin + ["--quantization-config", json.dumps({"targets": dense["PRECISION"]["run25_attn8"]})])
    base["env"]["FI_DFL_WIDTH_FLOOR"] = "calib"
    configs = [dict(ref, drop_base_after=False, est_min=14), base]
    for tag, minutes in (("dense4_head4", 8), ("dense4_head4_b12x", 9), ("dense4_head8", 8),
                         ("dense4_head4_hcbf16", 8), ("dense4_head4_hcq", 8)):
        _, _, precision, split_hc = dense["ARMS"][tag]
        targets = dense["PRECISION"][precision]
        nvfp4_head = targets[dense["HEAD"]] == dense["NVFP4"]
        hc_mode = dense["HC_QUANT"].get(tag, "off")
        backend = dense["W4A16_BACKEND"].get(tag, "marlin")
        kernel_config = {"linear_backend_per_quant": {"nvfp4_w4a16": backend}}
        env = base["env"] | {"FI_RUN28_SPLIT_HC": str(int(split_hc)), "FI_HC_QUANT": hc_mode,
                             "FI_RUN28_NVFP4_HEAD": str(int(nvfp4_head)),
                             "FI_RUN28_DFLASH_FP8_HEAD": str(int(nvfp4_head))}
        configs.append(dict(base, tag=tag, est_min=minutes, env=env,
                            spec=base["spec"] if nvfp4_head else dflash(),
                            needs=[*base["needs"], NVFP4_DENSE, HC_QUANT],
                            extra=kv8_marlin + ["--quantization-config", json.dumps({"targets": targets}),
                                               "--kernel-config", json.dumps(kernel_config)],
                            dense_backend={"marlin": "MarlinNvFp4LinearKernel",
                                           "b12x": "B12xNvFp4W4A16LinearKernel"}[backend]))
    hc_kernel = {"linear_backend_per_quant": {"nvfp4_w4a16": "marlin", "w8a16_fp8": "marlin"}}
    hc = [dict(base, tag=f"attn8_hc_{mode}", est_min=8, needs=[*base["needs"], HC_QUANT],
               env=base["env"] | {"FI_HC_QUANT": mode}, hc_keep=True,
               extra=[*base["extra"], "--kernel-config", json.dumps(hc_kernel)]) for mode in ("nvfp4", "fp8")]
    bip = "patch_vllm_bi"
    exact_env = RUN28_OFF | {"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
                            "FI_BI_M8": "1", "FI_MOE_ROUTE": "0", "FI_C12_HEAD": "1",
                            "FI_C12_ARGMAX": "1", "FI_C12_CUBIN": V2_CUBIN}
    exact = dict(spec=None, env=exact_env, needs=[bip, C12_HEAD], maxlen="8192",
                 extra=["--moe-backend", "triton"], est_min=9)  # run22a/b BF16 BI starts took 450-485 s
    return configs, hc, [
        dict(exact, tag="nospec_bi_c12h"),
        dict(exact, tag="dflw_auto_vocab_body_bi_c12h", ref="nospec_bi_c12h", spec=dflash(),
             env=exact_env | body_env | {"FI_DFL_WIDTH_FLOOR": "calib"}, needs=[*exact["needs"], *body_needs]),
    ]


def run28_hc_gate(model):
    if HC_QUANT not in PATCHED:
        log("RUN28 HC MARLIN SKIP - HC quant patch unavailable")
        return set()
    env = " ".join(f"{key}={value}" for key, value in RUN28_OFF.items())
    rc, output = run22_gate_log("run28_hc_marlin",
                                f"{env} VLLM_BATCH_INVARIANT=0 {PY} {FI}/bench_hc_marlin.py {quote(model)}",
                                120, reserve_seconds=(8 + RUN25_CLEANUP_MIN) * 60)
    rows = re.findall(r"(?m)^(nvfp4|fp8),(320|256),([1-8]),([\d.]+),([\d.]+),([\d.]+)$", output)
    estimates = {(mode, int(n), int(m)): max(float(down) + float(up) + 2.9, float(full))
                 for mode, n, m, down, up, full in rows}
    eligible = set()
    for mode in ("nvfp4", "fp8"):
        worst = max(estimates.get((mode, n, m), float("inf")) for n in (320, 256) for m in range(1, 9))
        passed = rc == 0 and worst <= 10.5
        log(f"RUN28 HC MARLIN {mode}: {'PASS' if passed else 'FAIL'} worst_us={worst:.3f} limit_us=10.5 rc={rc}")
        if passed:
            eligible.add(mode)
    return eligible


def run28_arms(configs, hc, exact):
    # Admit each tier using elapsed time so a fast setup can recover the optional exact pair.
    cleanup = RUN25_CLEANUP_MIN
    gate_min = 12
    setup_min = 12
    hc_gate = {"tag": "HC Marlin microbench", "est_min": 2}
    c12_gate = {"tag": "C12 build and gate", "est_min": gate_min}
    groups = [*([cfg] for cfg in configs), [hc_gate, hc[0]], [hc[1]], [c12_gate, *exact]]
    total = setup_min + cleanup + sum(cfg["est_min"] for group in groups for cfg in group)
    log(f"RUN28 estimated total={total} min (setup={setup_min}, cleanup={cleanup}, cap={DEADLINE_S / 60:g})")
    for group in groups:
        for cfg in group:
            log(f"RUN28 ESTIMATE {cfg['tag']}: {cfg['est_min']} min")
    eligible = set()
    for i, group in enumerate(groups):
        if left() < (sum(cfg["est_min"] for cfg in group) + cleanup) * 60:
            for skipped in groups[i:]:
                for cfg in skipped:
                    log(f"SKIP {cfg['tag']} - lowest priority, outside run28 time budget")
            return
        if group[0] is hc_gate:
            if local_model == hc[0]["model"]:
                eligible = run28_hc_gate(local_model)
            else:
                log("SKIP run28 standalone HC arms - NVFP4 checkpoint unavailable")
            group = group[1:]
        elif group[0] is c12_gate:
            needs = set().union(*(cfg["needs"] for cfg in exact))
            if not bf16_ready or needs - PATCHED:
                log(f"SKIP run28 exact pair - BF16 ready={bf16_ready}, missing patches={sorted(needs - PATCHED)}")
                continue
            reserve = (sum(cfg["est_min"] for cfg in exact) + cleanup) * 60
            nvcc = (f"mkdir -p {FI}/engine && tar xzf {FI}/engine.tgz -C {FI}/engine && cd {FI}/engine && "
                    "/usr/local/cuda/bin/nvcc -O3 -cubin -gencode arch=compute_120a,code=sm_120a "
                    "-o kernels/fi_kernels_v2_sm120a.cubin kernels/fi_kernels_v2.cu")
            env = " ".join(f"{key}={value}" for key, value in RUN28_OFF.items())
            if (run22_gate((C12_HEAD,), "run28_c12_nvcc", nvcc, 180, reserve_seconds=reserve)
                    and run22_gate((C12_HEAD,), "run28_c12_head",
                                   f"{env} {PY} {FI}/test_c12_head.py --gpu-only --cubin {V2_CUBIN} --mutants",
                                   1200, required=C12_REQUIRED, validate=check_c12_gate, reserve_seconds=reserve)):
                yield from exact
            continue
        for cfg in group:
            if cfg.get("hc_keep") and cfg["env"]["FI_HC_QUANT"] not in eligible:
                log(f"SKIP {cfg['tag']} - HC Marlin microbench did not pass")
            else:
                yield cfg


def public_h2h(tag, port, *, timeout=180):
    rc = sh(f"cd {FI} && {PY} fastbench.py --url http://127.0.0.1:{port} --model qwen4 "
            f"--suite h2h --temperature 0 --tag {tag}_h2h --out {RUN}", timeout=timeout, check=False)
    log(f"{tag} H2H rc={rc}")
    return rc


def run30_has_time(minutes):
    return left() >= (minutes + RUN25_CLEANUP_MIN) * 60


def run30_gpu(bf16_ready, cubin, config):
    if K30 not in PATCHED or not bf16_ready or not run30_has_time(RUN30_GATE_MIN):
        log("RUN30 GATE FAIL - K30 patch, BF16 checkpoint, or gate time budget unavailable")
        return None
    config.unlink(missing_ok=True)
    cubin.unlink(missing_ok=True)
    command = (f"cd {FI} && PATH=/usr/local/cuda/bin:\"$PATH\" FI_K30=0 VLLM_BATCH_INVARIANT=0 "
               f"{PY} test_k30.py --model-dir {MODEL} --cubin {cubin}")
    rc, output = run22_gate_log("run30_gate", f"{command} --gpu", RUN30_GATE_MIN * 60,
                                reserve_seconds=RUN25_CLEANUP_MIN * 60)
    passed = (rc == 0 and "K30 GATE PASS" in output.splitlines()
              and "K30 GATE FAIL" not in output.splitlines() and cubin.is_file())
    log(f"RUN30 GATE {'PASS' if passed else 'FAIL'} rc={rc} (runs/run30_gate.log)")
    if not passed:
        return None
    if not run30_has_time(RUN30_BENCH_MIN):
        log("RUN30 BENCH SKIP - time budget")
        return None

    # The harness only validates winning plans and publishes a config with --gpu --bench.
    rc, output = run22_gate_log("run30_bench", f"{command} --gpu --bench --config-out {config}",
                                RUN30_BENCH_MIN * 60, reserve_seconds=RUN25_CLEANUP_MIN * 60)
    lines = output.splitlines()
    for line in lines:
        if line.startswith(("K30 BENCH", "WQ GATE")):
            log(line)
    gates = [line for line in lines if line.startswith("WQ GATE:")]
    match = (re.fullmatch(r"WQ GATE: (GO|INFO) saving_us=\d+\.\d+ classes=([a-z,]+)", gates[0])
             if len(gates) == 1 else None)
    if (rc != 0 or not match or "K30 GATE PASS" not in lines or "K30 GATE FAIL" in lines
            or f"K30 BENCH CONFIG {config}" not in lines or not config.is_file()):
        log(f"RUN30 E2E SKIP - WQ gate or validated config unavailable (bench rc={rc})")
        return None
    classes = set(match[2].split(","))
    core = classes.intersection(RUN30_CORE)
    if not core or classes - set(RUN30_CORE) - {"head"}:
        log(f"RUN30 E2E SKIP - invalid benchmark classes {match[2]}")
        return None
    return match[1], core, "head" in classes


def run30_result(tag, status, **metrics):
    result = dict(status=status, **metrics)
    log(f"RUN30 RESULT {tag} {json.dumps(result)}")
    return result


def run30_arm(tag, base, env, requested, port):
    qd = Path(RUN, f"qual_{tag}")
    rmtree(qd, ignore_errors=True)
    qd.mkdir()
    for bench_tag in (tag, f"{tag}_h2h"):
        Path(RUN, f"{bench_tag}.summary.json").unlink(missing_ok=True)
    metrics = {}
    try:
        # First DFlash serve on a fresh VM took 115-140 s in run26/28/29 (drafter download, Triton JIT).
        proc, slog, ready = serve(tag, base["model"], server_extra(base), port, 420 if tag == "A1" else 300, env)
        try:
            if not ready:
                raise RuntimeError("server failed to start")
            url = f"http://127.0.0.1:{port}"
            smoke_rc = sh(f"cd {FI} && {PY} fastbench.py --url {url} --model qwen4 "
                          f"--prompts prompts_smoke.jsonl --tag {tag} --out {RUN} --max-tokens 512",
                          timeout=60, check=False)
            h2h_rc = public_h2h(tag, port, timeout=75)
            qual = f"cd {FI} && {PY} qualbench.py --url {url} --out {qd}"
            cmp_rc = sh(f"{qual} --mode cmp --ref {FI}/qual_ref_bf16.jsonl --budget-seconds 65",
                        timeout=75, check=False)
            tasks_rc = sh(f"{qual} --mode tasks --budget-seconds 270", timeout=285, check=False)
        finally:
            killgroup(proc)
            slog.close()
        output = Path(slog.name).read_text(errors="replace")
        bound = set(re.findall(r"FI_WQ ready [^\n]*? class=(\w+)", output))
        dispatched = set(re.findall(r"FI_WQ dispatched class=(\w+) M=[1-8]\b", output))
        core = requested.intersection(RUN30_CORE)
        audit = (bool(core) and core <= bound and core <= dispatched and dispatched <= requested
                 if requested else "FI_WQ dispatched" not in output and "FI_WQ ready" not in output)
        metrics.update(dispatch_ok=audit, requested_classes=sorted(requested), ready_classes=sorted(bound),
                       dispatched_classes=sorted(dispatched),
                       graph_capture="FI_DFL_WIDTH captured target graphs" in output,
                       fallback_count=output.count("FI_WQ fallback"),
                       rc={"smoke": smoke_rc, "h2h": h2h_rc, "cmp": cmp_rc, "tasks": tasks_rc})
        smoke = json.loads(Path(RUN, f"{tag}.summary.json").read_text())["all"]
        h2h = json.loads(Path(RUN, f"{tag}_h2h.summary.json").read_text())["all"]
        quality = json.loads(Path(qd, "cmp.summary.json").read_text())
        metrics.update(smoke_tps=smoke["tokens_over_decode_time_tps"],
                       h2h_tps=h2h["median_perence_decode_tps"], accept_len=smoke["accept_len"],
                       mean_kl_nats=quality["mean_kl_nats"], top1_pct=quality["top1_agreement_pct"])
        tasks = json.loads(Path(qd, "tasks.summary.json").read_text())
        metrics.update(tasks_pct=tasks["accuracy_pct"], tasks_completed=tasks["completed"], tasks_n=tasks["n"])
        valid = (audit and smoke_rc == h2h_rc == cmp_rc == tasks_rc == 0
                 and smoke["n"] == 10 and h2h["n"] == 3 and quality["ok"] == quality["n"] == 50
                 and 0 < metrics["smoke_tps"] < float("inf") and 0 < metrics["h2h_tps"] < float("inf")
                 and 0 <= metrics["mean_kl_nats"] < float("inf") and 0 <= metrics["top1_pct"] <= 100
                 and 0 <= metrics["tasks_pct"] <= 100 and 0 < tasks["completed"] == tasks["n"])
        return run30_result(tag, "OK" if valid else "FAIL", **metrics)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        return run30_result(tag, "FAIL", reason=str(error), **metrics)


def run30_compare(results, verdict):
    tags = ("A1", "B1", "A2", "B2")
    if any(results.get(tag, {}).get("status") != "OK" for tag in tags):
        log("RUN30 E2E VERDICT INCOMPLETE - need two valid A/B pairs")
        return
    a1, b1, a2, b2 = (results[tag] for tag in tags)
    smoke_ratio = (b1["smoke_tps"] + b2["smoke_tps"]) / (a1["smoke_tps"] + a2["smoke_tps"])
    h2h_ratio = (b1["h2h_tps"] + b2["h2h_tps"]) / (a1["h2h_tps"] + a2["h2h_tps"])
    quality_ok = all(b["mean_kl_nats"] <= min(0.12, a["mean_kl_nats"] + 0.005)
                     and b["top1_pct"] >= max(90.5, a["top1_pct"] - 0.5)
                     and b["tasks_pct"] >= a["tasks_pct"] - 1.0 for a, b in ((a1, b1), (a2, b2)))
    passed = (smoke_ratio >= 1.04 and h2h_ratio >= 1.03 and quality_ok
              and b1["smoke_tps"] > a1["smoke_tps"] and b2["smoke_tps"] > a2["smoke_tps"])
    label = "INFO" if verdict == "INFO" else "GO" if passed else "NO-GO"
    log(f"RUN30 E2E VERDICT {label} smoke_ratio={smoke_ratio:.4f} h2h_ratio={h2h_ratio:.4f} "
        f"quality_ok={quality_ok} thresholds_met={passed}")
    # Same-recipe noise: run26 head8 vs its best_combo rerun differed 2.8% smoke and 17% H2H.
    try:
        spread = {f"{key}_{pair}": abs(x[key] - y[key]) / ((x[key] + y[key]) / 2)
                  for key in ("smoke_tps", "h2h_tps", "accept_len") for pair, x, y in (("AA", a1, a2), ("BB", b1, b2))}
        log("RUN30 E2E NOISE " + " ".join(f"{key}={value:.4f}" for key, value in spread.items())
            + " accept_len " + " ".join(f"{tag}={float(results[tag]['accept_len']):.3f}" for tag in tags))
    except (TypeError, ValueError, ZeroDivisionError) as error:
        log(f"RUN30 E2E NOISE unavailable: {error}")


def run30_execute(base, bf16_ready):
    tags = ("A1", "B1", "A2", "B2", "C")
    cubin = Path(RUN, "k30", "fi_wq_skinny_sm120a.cubin")
    config = Path(RUN, "reference/kernel30/runs/wq_config.json")
    gate = run30_gpu(bf16_ready, cubin, config)
    if gate is None:
        return
    verdict, core, head_eligible = gate
    missing = set(base["needs"]) - PATCHED
    if missing or not run30_has_time(RUN30_DOWNLOAD_MIN + 2 * RUN30_ARM_MIN):
        reason = f"missing control patches {sorted(missing)}" if missing else "download and pair time budget"
        for tag in tags:
            run30_result(tag, "SKIP", reason=reason)
        return

    # The BF16 checkpoint is only needed by the GPU gates. Free space for NVFP4.
    drop_local_model(MODEL)
    model = base["model"]
    results = {}
    try:
        rc = download_local_model(*base["download"], model, timeout=RUN30_DOWNLOAD_MIN * 60)
        if rc != 0:
            for tag in tags:
                run30_result(tag, "SKIP", reason=f"NVFP4 download rc={rc}")
            return
        off = base["env"] | {"FI_K30": "0"}
        on = off | {"FI_K30": "1", "FI_WQ_CUBIN": str(cubin), "FI_WQ_CONFIG": str(config), "FI_WQ_MAX_M": "8"}
        for index, tag in enumerate(tags):
            # Start each primary pair only when both arms fit. C follows both primary pairs.
            remaining_arms = 2 if tag in ("A1", "A2") else 1
            if not run30_has_time(remaining_arms * RUN30_ARM_MIN):
                for skipped in tags[index:]:
                    run30_result(skipped, "SKIP", reason="time budget")
                break
            classes = set() if tag.startswith("A") else core.copy()
            if tag == "C":
                classes.add("draft")
                if head_eligible:
                    classes.add("head")
            env = on | {"FI_WQ_CLASSES": ",".join(sorted(classes))} if classes else off
            log(f"RUN30 ARM {tag} FI_K30={env['FI_K30']} classes={','.join(sorted(classes))}")
            results[tag] = run30_arm(tag, base, env, classes, 8100 + index)
        run30_compare(results, verdict)
    finally:
        drop_local_model(model)


def run26_score(tag, qual_dir):
    try:
        h2h = json.loads(Path(RUN, f"{tag}_h2h.summary.json").read_text())
        quality = json.loads(Path(qual_dir, "cmp.summary.json").read_text())
        tps = float(h2h["all"]["median_perence_decode_tps"])
        kl = float(quality["mean_kl_nats"])
        if h2h["all"]["n"] != 3 or not (0 < tps < float("inf") and 0 <= kl < float("inf")):
            raise ValueError("invalid prompt count, throughput or KL")
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"SKIP {tag} for run26 selection: {error}")
        return None
    log(f"RUN26 SCORE {tag}: H2H={tps:.3f} tok/s mean_kl={kl:.5f}")
    return tps, kl


def verify_run28_lossy(cfg, server_log):
    lines = Path(server_log).read_text(errors="replace")
    for marker in ("FI_DFL_WIDTH captured target graphs", "FI_DFL_VOCAB active",
                   "Online quantization as part of model loading took"):
        if marker not in lines:
            raise ValueError(f"missing server log marker {marker!r}")
    backend = cfg.get("dense_backend", "CutlassFp8LinearKernel")
    if not re.search(rf"\|\s*{backend}\b[^\n]*\|[^\n]*linear_attn.*in_proj_qkvz", lines):
        raise ValueError(f"target attention did not report {backend}")
    if cfg.get("dense_backend"):
        head = backend if cfg["env"]["FI_RUN28_NVFP4_HEAD"] == "1" else "CutlassFp8LinearKernel"
        if not re.search(rf"\|\s*{head}\b[^\n]*\|[^\n]*language_model\.lm_head\b", lines):
            raise ValueError(f"target head did not report {head}")
    mode = cfg["env"]["FI_HC_QUANT"]
    if mode != "off":
        hc_backend = {"nvfp4": "MarlinNvFp4LinearKernel", "fp8": "MarlinFp8LinearKernel"}[mode]
        if lines.count(f"FI_HC_QUANT={mode} active") != 1 or not re.search(
            rf"\|\s*{hc_backend}\b[^\n]*\|[^\n]*hyper_connection[^\n]*input_mix_weight_", lines
        ):
            raise ValueError(f"HC {mode} did not report activation and {hc_backend}")
    if cfg["env"]["FI_RUN28_SPLIT_HC"] == "1" and not re.search(
        rf"\|\s*{backend}\b[^\n]*\|[^\n]*hyper_connection[^\n]*input_mix_weight_down\b", lines
    ):
        raise ValueError(f"split HC did not report {backend}")
    log(f"RUN28 BACKEND {cfg['tag']} PASS attention={backend} hc_quant={mode}")


def run28_report(cfg, qual_dir, qual_ref, smoke_rc, h2h_rc, cmp_rc, tasks_rc, server_log, results):
    tag = cfg["tag"]
    try:
        quality = json.loads(Path(qual_dir, "cmp.summary.json").read_text())
        tasks = json.loads(Path(qual_dir, "tasks.summary.json").read_text())
        kl, top1, accuracy = (float(quality["mean_kl_nats"]), float(quality["top1_agreement_pct"]),
                              float(tasks["accuracy_pct"]))
        passed = (cmp_rc == tasks_rc == 0 and 0 < tasks["completed"] == tasks["n"]
                  and 0 <= kl <= 0.12 and 90.5 <= top1 <= 100 and 82 <= accuracy <= 100)
        log(f"RUN28 KL GATE {tag}: {'PASS' if passed else 'FAIL'} KL={kl:.5f} top-1={top1:.2f}% "
            f"tasks={accuracy:.2f}% ({tasks['completed']}/{tasks['n']}) cmp_rc={cmp_rc} tasks_rc={tasks_rc} "
            f"ref={qual_ref}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        passed = False
        log(f"RUN28 KL GATE {tag}: FAIL unavailable measurement (cmp_rc={cmp_rc}, tasks_rc={tasks_rc}): {error}")
    try:
        verify_run28_lossy(cfg, server_log)
        stats = json.loads(Path(RUN, f"{tag}.summary.json").read_text())["all"]
        h2h = json.loads(Path(RUN, f"{tag}_h2h.summary.json").read_text())["all"]
        tps, accept = float(stats["tokens_over_decode_time_tps"]), float(stats["accept_len"])
        h2h_tps = float(h2h["median_perence_decode_tps"])
        if (smoke_rc != 0 or h2h_rc != 0 or h2h["n"] != 3
                or not (0 < tps < float("inf") and 0 < h2h_tps < float("inf") and 1 < accept <= 8)):
            raise ValueError(f"invalid smoke or H2H result (smoke_rc={smoke_rc}, h2h_rc={h2h_rc}, accept_len={accept})")
        log(f"RUN28 SPEED {tag}: smoke={tps:.3f} tok/s h2h={h2h_tps:.3f} tok/s accept_len={accept:.5f}")
        if passed:
            results[tag] = tps, kl, accept
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"RUN28 ARM {tag}: FAIL {error}")
    if cfg.get("hc_keep"):
        if tag not in results or RUN28_CONTROL not in results:
            log(f"RUN28 HC KEEP {tag}: DROP - no valid same-session control or candidate result")
            return
        base_tps, base_kl, base_accept = results[RUN28_CONTROL]
        gain, delta, accept_drop = tps / base_tps - 1, kl - base_kl, 1 - accept / base_accept
        keep = tps >= base_tps * 1.015 and kl <= base_kl + 0.01 and accept > base_accept * 0.99
        log(f"RUN28 HC KEEP {tag}: {'KEEP' if keep else 'DROP'} tps_gain={gain:+.2%} "
            f"KL_delta={delta:+.5f} accept_len_drop={accept_drop:+.2%}")


def run27_public_benches(cfg, port):
    tag = cfg["tag"]
    base = (f"cd {FI} && {PY} concbench.py --url http://127.0.0.1:{port} --model qwen4 --out {RUN}")
    wave_rc = {}
    if ladder := cfg.get("wave"):
        wave = f"{base} --mode wave --fixture fixtures/ninfer_jsonl.json --max-tokens 8192"
        rc = sh(f"{wave} --conc {ladder} --temperature 0 --tag {tag}_wave",
                timeout=cfg.get("wave_timeout", 660), check=False)
        log(f"CONC {tag} wave greedy rc={rc}")
        wave_rc["wave"] = rc
        if sampled := cfg.get("sampled"):
            sampled_ladder = "32" if sampled is True else sampled
            rc = sh(f"{wave} --conc {sampled_ladder} --temperature 0.6 --tag {tag}_sampled", timeout=300, check=False)
            log(f"CONC {tag} wave sampled rc={rc}")
            wave_rc["sampled"] = rc
    if cfg.get("h2h_conc"):
        rc = sh(f"{base} --mode h2h-conc --conc 4,8,16,32,64 --tag {tag}_h2h_conc", timeout=240, check=False)
        log(f"CONC {tag} H2H rc={rc}")
        wave_rc["h2h_conc"] = rc
    return wave_rc


def mixed_conc_bench(tag, port, concurrency, duration, *, fixed_window, timeout=600):
    ulimit = "ulimit -n 65536 2>/dev/null; " if fixed_window else ""
    rc = sh(f"{ulimit}cd {FI} && {PY} concbench.py --url http://127.0.0.1:{port} --model qwen4 "
            f"--prompts prompts_smoke.jsonl --tag {tag}_C{concurrency} --out {RUN} --concurrency {concurrency} "
            f"--duration {duration} --max-tokens 512 --grace 10 "
            f"--metrics-url http://127.0.0.1:{port}/metrics", timeout=timeout, check=False)
    try:
        cs = json.loads(Path(RUN, f"{tag}_C{concurrency}.conc_summary.json").read_text())
        log(f"CONC {tag} C={concurrency} rc={rc} agg_tps={cs.get('aggregate_output_tok_s')} "
            f"per_req_med={cs.get('per_request_decode_tok_s_median', cs.get('per_request_tok_s_median'))} "
            f"ttft_med={cs.get('ttft_median')} errs={cs.get('n_err')} cut={cs.get('n_cut')} "
            f"metrics={json.dumps(cs.get('metrics'))}")
    except (OSError, ValueError, AttributeError) as error:
        log(f"CONC {tag} C={concurrency} rc={rc} no summary: {error!r}"[:300])
        cs = {}
    return rc, cs


def run29_fp8_targets(control, spec_with_target_head):
    return dict(control, spec=spec_with_target_head, fp8_targets=True,
                extra=control["extra"] + ["--quantization-config", json.dumps(FP8_TARGETS)])


def run29_moe_backend(cfg, backend, kernel):
    return dict(cfg, moe_kernel=kernel, start_s=360, extra=cfg["extra"] + ["--moe-backend", backend])


def run29_arms(control, bf16, spec_with_target_head, measured):
    # Auto already used W4A4 FlashInferExperts on all 40 routed layers in run27.
    log("RUN29 MOE run27 auto=flashinfer_cutlass (FlashInferExperts, w=nvfp4, a=nvfp4); "
        "reuse for b; compare native cutlass and b12x on SM120. "
        "Skip flashinfer_trtllm and flashinfer_cutedsl (SM100 family). "
        "Omit flashinfer_b12x (separate scale conversion and dynamic FC2 activation quantization).")
    # KL on the control too (after its waves, ~25 s) so b/c's KL has a same-MoE W4A4 baseline;
    # run26 head8's 0.085 was on Marlin W4A16 experts and is not the same baseline.
    control = dict(control, tag="c_nvfp4x_dfl_rp_control", wave="1,32", sampled="32,1",
                   moe_kernel="FlashInferExperts", est_min=8, start_s=300, kl=True)
    b = dict(run29_fp8_targets(control, spec_with_target_head),
             tag="b_attn8_head8", wave="32", sampled=True, est_min=10)
    candidates = [b]
    for backend, kernel, estimate in (("cutlass", "CutlassExpertsFp4", 11), ("b12x", "B12xExperts", 13)):
        candidates.append(dict(run29_moe_backend(b, backend, kernel), tag=f"c_{backend}", est_min=estimate))
    fused = {"tag": "d_gdn_fused", "est_min": 13, "gate_s": 330, "start_s": 360}
    struct = {"tag": "e_dflash_struct", "est_min": 12, "gate_s": 300, "start_s": 360}
    best_c1 = {"tag": "best_c1", "est_min": 7, "start_s": 300}
    bf16 = dict(bf16, tag="g_bf16_twin", est_min=19, start_s=540, wave="32", sampled=False,
                model=MODEL, download=("Qwen/Qwen4-35B-A3B", MODEL_REV))
    passed = {}

    def best(configs):
        eligible = [cfg for cfg in configs if cfg["tag"] in measured]
        return max(eligible, key=lambda cfg: measured[cfg["tag"]], default=None)

    groups = [[cfg] for cfg in [control, *candidates, fused, struct, best_c1, bf16]]
    for (cfg,) in public_arm_groups(groups, setup_min=14):
        if cfg is fused or cfg is struct:
            base = best(candidates if cfg is fused else [control, *candidates])
            if base is None:
                log(f"RUN29 RESULT {cfg['tag']} SKIP no valid parent wave")
                continue
            if cfg is fused:
                patch, flag, script, marker = (
                    GDN_FUSED, "FI_GDN_FUSED", "test_gdn_fused_bits.py", "PASS GPU GDN fused:",
                )
            else:
                patch, flag, script, marker = (
                    DFL_STRUCT, "FI_DFL_STRUCT", "test_dflash_struct.py", "GPU SELFTEST PASS",
                )
            reserve = RUN25_CLEANUP_MIN * 60 + cfg["est_min"] * 60 - cfg["gate_s"]
            if not run22_gate((patch,), f"run29_{flag.lower()}", f"{PY} {FI}/{script} --gpu",
                              cfg["gate_s"], required=(marker,), reserve_seconds=reserve):
                log(f"RUN29 RESULT {cfg['tag']} SKIP GPU gate unavailable or failed")
                continue
            passed[patch] = flag, cfg["tag"]
            cfg = dict(base | cfg, env=base["env"] | {flag: "1"}, needs=[*base["needs"], patch],
                       wave="32", sampled=cfg is fused, kl=False, parent=base["tag"])
            candidates.append(cfg)
        elif cfg is best_c1:
            base = best([control, *candidates])
            if base is None:
                log("RUN29 RESULT best_c1 SKIP no valid C=32 result")
                continue
            cfg = dict(base | cfg, wave="1", sampled="1" if base["sampled"] else False,
                       kl=False, parent=base["tag"])
        elif cfg is bf16:
            # Only overlays whose own NVFP4 arm also produced a valid wave (gate PASS alone is not
            # enough: a server that fails with the flag on would waste the 19-min BF16 download + start).
            ok = {patch: flag for patch, (flag, arm) in passed.items() if arm in measured}
            log(f"RUN29 g_bf16_twin overlays {sorted(ok.values())} (gate passed: {sorted(f for f, _ in passed.values())})")
            cfg = dict(cfg, env=cfg["env"] | dict.fromkeys(ok.values(), "1"),
                       needs=[*cfg["needs"], *ok])
        if cfg.get("parent"):
            log(f"RUN29 SELECT {cfg['tag']} parent={cfg['parent']} by C=32 greedy steady tok/s")
        yield cfg


def run29b_fused_config(cfg, spec_with_target_head):
    cfg = run29_moe_backend(run29_fp8_targets(cfg, spec_with_target_head), "b12x", "B12xExperts")
    return dict(cfg, env=dict(cfg["env"], FI_GDN_FUSED="1", FI_DFL_STRUCT="0"),
                needs=[*cfg["needs"], GDN_FUSED])


def run29b_arms(public, mixed, bf16, spec_with_target_head):
    # Reserve the checkpoint download and both BF16 starts. Once the control begins, keep
    # the fused server's startup and wave time reserved separately. Cleanup is reserved by sh/serve.
    bf16_pair_min, bf16_fused_min, mixed_min = 37, 16, 11
    pair_reserve = bf16_pair_min + RUN25_CLEANUP_MIN
    log(f"RUN29B BUDGET reserve {bf16_pair_min} min for BF16 and {RUN25_CLEANUP_MIN} min for cleanup; "
        f"mixed requires {mixed_min} additional min")
    gate_ok = run22_gate(
        (GDN_FUSED,), "run29b_fi_gdn_fused", f"{PY} {FI}/test_gdn_fused_bits.py --gpu", 330,
        required=("PASS GPU GDN fused:",), reserve_seconds=pair_reserve * 60,
    )
    for cfg in (
        dict(public, tag="d_repeat", wave="1,32", sampled="32,1", kl=True, h2h_conc=True),
        dict(mixed, tag="d_mixed"),
    ):
        tag = cfg["tag"]
        if not gate_ok:
            log(f"RUN29B RESULT {tag} SKIP GPU gate unavailable or failed")
        elif tag == "d_mixed" and left() < (pair_reserve + mixed_min) * 60:
            log(f"RUN29B RESULT {tag} SKIP preserving BF16 time reserve")
        else:
            yield dict(run29b_fused_config(cfg, spec_with_target_head), reserve_min=bf16_pair_min)

    # Run29's BF16 start took 485 s against a 540 s limit; C=1 is the strict parity point.
    ctrl = dict(bf16, tag="g_bf16_ctrl", start_s=660, wave="1,32", sampled=False, wave_timeout=240,
                model=MODEL, download=("Qwen/Qwen4-35B-A3B", MODEL_REV),
                env=dict(bf16["env"], FI_GDN_FUSED="0", FI_DFL_STRUCT="0"))
    ctrl.pop("fallback", None)  # Both twins must use run27's measured GPU utilization.
    yield dict(ctrl, reserve_min=bf16_fused_min if gate_ok else 0)
    if gate_ok:
        yield dict(ctrl, tag="g_bf16_fused", env=dict(ctrl["env"], FI_GDN_FUSED="1"),
                   needs=[*ctrl["needs"], GDN_FUSED], parity_ref=ctrl["tag"])
    else:
        log("RUN29B RESULT g_bf16_fused SKIP GPU gate unavailable or failed")


def run29b_wave_parity(ref, tag, *, compare_c32=True, wave_suffix="_wave"):
    # Run29's archived C=32 T=0 waves were not batch-invariant (32 copies of the same prompt gave
    # 7 distinct streams on g_bf16_twin, 4 on the NVFP4 control), so C=32 cross-run parity would FAIL even for a
    # bit-identical kernel. The strict check is C=1 (one request, no batch-composition effects); C=32 is reported
    # as information only, with each side's within-wave distinct-stream count as its noise floor.
    def read_wave(name, ladder):
        with Path(RUN, f"{name}{wave_suffix}.conc.jsonl").open() as stream:
            # The single-request wave is first. Its parity can still be reported
            # if a later C=32 measurement times out or fails.
            rows = [json.loads(line) for line in stream] if compare_c32 else [json.loads(next(stream, ""))]
        by_c = {}
        for row in rows:
            by_c.setdefault(row["concurrency"], {})[row["id"]] = row
        for c in ladder:
            if set(by_c.get(c, {})) != {f"wave-{i}" for i in range(c)}:
                raise ValueError(f"{name}: incomplete C={c} request set")
        if len(rows) != sum(ladder):
            raise ValueError(f"{name}: expected {sum(ladder)} wave rows, got {len(rows)}")
        for c, group in by_c.items():
            for row in group.values():
                if (row["error"] or row["cut"] or not row["prompt_token_ids"]
                        or len(row["token_ids"]) != row["completion_tokens"] or row["completion_tokens"] != 8192):
                    raise ValueError(f"{name}: incomplete token stream for C={c} {row['id']}")
        return by_c

    def first_diff(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)

    try:
        ladder = (1, 32) if compare_c32 else (1,)
        control, fused = read_wave(ref, ladder), read_wave(tag, ladder)
        for c in ladder:
            if any((a["prompt_token_ids"], a["seed"]) != (fused[c][key]["prompt_token_ids"], fused[c][key]["seed"])
                   for key, a in control[c].items()):
                raise ValueError(f"C={c}: prompt token IDs or seeds differ between waves")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "UNAVAILABLE", "reference": ref, "error": str(error)}
    c1 = first_diff(control[1]["wave-0"]["token_ids"], fused[1]["wave-0"]["token_ids"])
    result = {"status": "PASS" if c1 is None else "FAIL", "reference": ref, "strict": "C=1 greedy, 8192 tokens",
              "c1_first_mismatch_token_index": c1}
    if not compare_c32:
        return result
    c32 = {key: first_diff(a["token_ids"], fused[32][key]["token_ids"]) for key, a in control[32].items()}
    c32_mismatch = {key: i for key, i in c32.items() if i is not None}
    streams = {name: {tuple(row["token_ids"]) for row in side[32].values()}
               for name, side in (("control", control), ("fused", fused))}
    result["c32_info"] = {"identical_requests": 32 - len(c32_mismatch), "requests": 32,
                          "first_mismatch_token_index": c32_mismatch,
                          "distinct_streams_control": len(streams["control"]),
                          "distinct_streams_fused": len(streams["fused"]),
                          "shared_distinct_streams": len(streams["control"] & streams["fused"])}
    return result


def run29_report(cfg, port, server_log, measured):
    tag = cfg["tag"]
    followup = PLAN == "run29b"
    for label in ("wave", "sampled", "h2h_conc"):
        Path(RUN, f"{tag}_{label}.conc_summary.json").unlink(missing_ok=True)
    # Wave mode has no warmup and b..g measure C=32 first on a fresh server, while the control's C=32
    # follows its C=1 wave (as in run27). A short untimed C=32 wave on every arm removes that cold-start asymmetry.
    warm = sh(f"cd {FI} && {PY} concbench.py --url http://127.0.0.1:{port} --model qwen4 --out {RUN} --mode wave "
              f"--fixture fixtures/ninfer_jsonl.json --max-tokens 256 --conc 32 --temperature 0 --tag {tag}_warmup",
              timeout=120, check=False)
    log(f"{PLAN.upper()} WARMUP {tag} rc={warm}")
    wave_rc = run27_public_benches(cfg, port)
    h2h_rc = wave_rc.pop("h2h_conc", None)
    startup = Path(server_log).read_text(errors="replace")
    kernels = set(re.findall(r"\|\s*(\w+) \[w=nvfp4, a=nvfp4\]\s*\|[^\n]*routed_experts", startup))
    problems = []
    if followup and warm:
        problems.append(f"warmup rc={warm}")
    if cfg.get("moe_kernel") and kernels != {cfg["moe_kernel"]}:
        problems.append(f"expected W4A4 {cfg['moe_kernel']}, observed {sorted(kernels)}")
    if cfg.get("fp8_targets"):
        fp8 = "\n".join(line for line in startup.splitlines() if "| CutlassFp8LinearKernel" in line)
        if not all(name in fp8 for name in (".linear_attn.", ".self_attn.", ".shared_expert.", "language_model.lm_head")):
            problems.append("target FP8 projection/head kernels missing from server log")
    for flag, marker in (("FI_GDN_FUSED", "FI_GDN_FUSED enabled:"), ("FI_DFL_STRUCT", "FI_DFL_STRUCT active:")):
        if cfg["env"].get(flag) == "1" and marker not in startup:
            problems.append(f"{flag} activation missing from server log")
        if followup and cfg["env"].get(flag) == "0" and marker in startup:
            problems.append(f"unexpected {flag} activation")
    points = {}
    for label, rc in wave_rc.items():
        try:
            summary = json.loads(Path(RUN, f"{tag}_{label}.conc_summary.json").read_text())
            ladder = cfg["wave"] if label == "wave" else cfg["sampled"]
            if set(summary["points"]) != set(("32" if ladder is True else ladder).split(",")):
                raise ValueError("missing or unexpected concurrency points")
            for c, point in summary["points"].items():
                whole = float(point["whole_wave_tok_s"])
                steady = float(point["steady"]["decode_tokens_per_second"])
                # Keep the numbers even when the wave is short (early EOS); the arm is still marked FAIL below.
                points[f"{label}_c{c}"] = {"whole_tok_s": whole, "steady_tok_s": steady,
                                           "completion_tokens": point["completion_tokens"], "n_err": point["n_err"]}
                if (point["n_err"] or point["completion_tokens"] != int(c) * 8192
                        or not (0 < whole < float("inf") and 0 < steady < float("inf"))):
                    raise ValueError(f"C={c} incomplete or invalid wave")
            if rc:
                problems.append(f"{label} rc={rc}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{label} rc={rc} {error}")
    for c in cfg.get("conc", ()):
        Path(RUN, f"{tag}_C{c}.conc_summary.json").unlink(missing_ok=True)
        rc, summary = mixed_conc_bench(tag, port, c, 90, fixed_window=True, timeout=150)
        points[f"mixed_c{c}"] = {key: summary.get(key) for key in (
            "aggregate_output_tok_s", "per_request_decode_tok_s_median", "ttft_median", "n_done", "n_err", "n_cut",
            "metrics",
        )}
        if (rc or summary.get("concurrency") != c or summary.get("n_err") != 0 or not summary.get("n_done")
                or not 0 < (summary.get("aggregate_output_tok_s") or 0) < float("inf")):
            problems.append(f"mixed C={c} rc={rc} incomplete or invalid window")
    if followup and cfg.get("h2h_conc"):
        try:
            summary = json.loads(Path(RUN, f"{tag}_h2h_conc.conc_summary.json").read_text())
            ladder = ("4", "8", "16", "32", "64")
            if h2h_rc != 0 or summary["n_err"] or set(summary["points"]) != set(ladder):
                raise ValueError("incomplete or invalid H2H ladder")
            for c in ladder:
                point = summary["points"][c]
                rate = point["median_aggregate_tok_s"]
                if not 0 < rate < float("inf") or len(point["batches"]) != 3:
                    raise ValueError(f"invalid H2H C={c}")
                points[f"h2h_c{c}"] = {"median_aggregate_tok_s": rate}
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"H2H rc={h2h_rc} {error}")
    result = {"points": points, "moe_w4a4": sorted(kernels), "parent": cfg.get("parent"), "problems": problems}
    if cfg.get("kl"):
        qd = Path(RUN, f"qual_{tag}")
        qd.mkdir(exist_ok=True)
        summary_path = qd / "cmp.summary.json"
        summary_path.unlink(missing_ok=True)
        ref = f"{FI}/qual_ref_bf16.jsonl"
        rc = sh(f"cd {FI} && {PY} qualbench.py --mode cmp --url http://127.0.0.1:{port} "
                f"--out {qd} --ref {ref} --budget-seconds 270", timeout=300, check=False)
        try:
            quality = json.loads(summary_path.read_text())
            if rc or quality["ref_skipped"] or not (quality["n"] == quality["ok"] > 0 and quality["positions"] > 0):
                raise ValueError("incomplete teacher-forced comparison")
            result["quality"] = {key: quality[key] for key in ("mean_kl_nats", "top1_agreement_pct", "positions", "n")}
            if followup:
                baseline = 0.11825205256118178  # run29 c_b12x, same run25 BF16 reference
                kl = quality["mean_kl_nats"]
                if quality["n"] != 50 or quality["positions"] != 7154 or not 0 <= kl < float("inf"):
                    raise ValueError("KL did not cover all 50 prompts and 7,154 positions")
                result["quality"].update(run29_c_b12x_mean_kl_nats=baseline, delta_vs_run29_c_b12x=kl - baseline)
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["quality"] = {"error": str(error), "rc": rc}
            if followup:
                problems.append(f"KL rc={rc} {error}")
        result["quality"]["reference"] = "run25 q_bf16"
    if ref := cfg.get("parity_ref"):
        if ref in measured and {"wave_c1", "wave_c32"} <= points.keys():
            parity = run29b_wave_parity(ref, tag)
        else:
            parity = {"status": "UNAVAILABLE", "reference": ref, "error": "missing valid control or candidate wave"}
        result["parity"] = parity
        if parity["status"] != "PASS":
            problems.append(f"token parity {parity['status']}")
    if not problems and "wave_c32" in points:
        measured[tag] = points["wave_c32"]["steady_tok_s"]
    result = {"status": "FAIL" if problems else "OK", **result}
    log(f"{PLAN.upper()} RESULT {tag} {json.dumps(result)}")


def run25_report(tag, qual_dir, fastbench_rc, cmp_rc, tasks_rc):
    def read_summary(path):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as error:
            log(f"RUN25 {tag}: {path.name} unavailable ({error})")
            return {}

    speed = read_summary(Path(RUN, f"{tag}.summary.json"))
    quality = read_summary(Path(qual_dir, "cmp.summary.json")) if cmp_rc is not None else {}
    tasks = read_summary(Path(qual_dir, "tasks.summary.json"))
    score = run23_score(tag, qual_dir, purpose="run25 baseline comparison") if fastbench_rc == cmp_rc == 0 else None

    def metrics(speed, quality, tasks):
        return {
            "tok_s": speed.get("tokens_over_decode_time_tps"),
            "mean_kl_nats": quality.get("mean_kl_nats"),
            "top1_agreement_pct": quality.get("top1_agreement_pct"),
            "task_accuracy_pct": tasks.get("accuracy_pct"),
            "tasks_completed": tasks.get("completed"),
            "tasks_total": tasks.get("n"),
        }

    result = metrics(speed.get("all", {}), quality, tasks)
    result["delta_vs_407_9_tok_s"] = round(score[0] - 407.9, 3) if score else None
    result["rc"] = {"fastbench": fastbench_rc, "cmp": cmp_rc, "tasks": tasks_rc}
    result["per_kind"] = {
        kind: metrics(*(summary.get("per_kind", {}).get(kind, {}) for summary in (speed, quality, tasks)))
        for kind in ("json", "code", "math", "chat")
    }
    log(f"RUN25 RESULT {tag}: {json.dumps(result)}")


def engine_spec_summary(reports):
    prompt_count = len(Path(FI, "prompts_smoke.jsonl").read_text().splitlines())
    passed = completed = expected = 0
    widths = {}
    for name, precision, ks in reports:
        expected += prompt_count * len(ks)
        path = Path(RUN, f"engine_spec_{name}.json")
        cases = json.loads(path.read_text())["cases"] if path.is_file() else []
        passed += sum(case["passed"] for case in cases)
        completed += len(cases)
        for k in ks:
            rounds = [r for case in cases if case["k"] == k for r in case["rounds"]]
            wall = sum(r["wall_s"] for r in rounds)
            widths[f"{precision}_k{k}"] = {
                "accepted_drafts_mean": round(sum(r["accepted_drafts"] for r in rounds) / len(rounds), 3) if rounds else None,
                "round_ms": round(1000 * wall / len(rounds), 3) if rounds else None,
                "tok/s": round(sum(r["emitted"] for r in rounds) / wall, 2) if wall else None,
            }
    log(f"ENGINE_SPEC SUMMARY cases={passed}/{expected} completed={completed} {json.dumps(widths)}")


def find_nsys():
    """Check the VM and try its NVIDIA apt repo before using Torch."""
    def installed():
        for path in (which("nsys"), f"{FI}/.venv/bin/nsys", "/usr/local/cuda/bin/nsys",
                     "/usr/local/cuda-13.2/bin/nsys",
                     *sorted(Path("/opt/nvidia/nsight-systems").glob("*/target-linux-x64/nsys"), reverse=True)):
            path = str(path) if path else None
            if path and os.access(path, os.X_OK) and sh(f"{quote(path)} --version", timeout=15, check=False) == 0:
                return path
        return None

    if path := installed():
        return path
    sh("apt-cache show cuda-nsight-systems-13-2 >/dev/null 2>&1 || "
       "(deb=/tmp/fi-run16-cuda-keyring.deb && "
       "distro=$(lsb_release -rs | tr -d .) && "
       "wget -q -O \"$deb\" "
       "\"https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$distro/x86_64/cuda-keyring_1.1-1_all.deb\" && "
       "dpkg -i \"$deb\" && apt-get -q update)",
       timeout=100, check=False)
    sh("apt-get -qy --no-install-recommends install nsight-systems-cli || "
       "apt-get -qy --no-install-recommends install cuda-nsight-systems-13-2", timeout=140, check=False)
    return installed()


def nsys_wrapper(nsys, prefix):
    return [nsys, "profile", "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node",
            "--trace-fork-before-exec=true", "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop-shutdown", "--kill=none", "--sample=none", "--cpuctxsw=none",
            "--force-overwrite=true", "--output", prefix]


def profile_config(nsys, prefix):
    if nsys:
        return {"profiler": "cuda"}
    return {"profiler": "torch", "torch_profiler_dir": f"{prefix}.torch",
            "torch_profiler_with_stack": False, "torch_profiler_use_gzip": True,
            "ignore_frontend": True}


def profiler_sanity(nsys):
    """Give the tiny vLLM model 60 seconds to produce and verify CUDA activity."""
    kind = "nsys" if nsys else "torch"
    deadline = time.monotonic() + 60
    log("PROFILE SANITY", kind)
    with tempfile.TemporaryDirectory(prefix="fi-run16-profile-") as tmp:
        prefix = f"{tmp}/tiny"
        profiler = profile_config(nsys, prefix)
        # Use eager mode to fit the probe in 60 seconds and exercise CUPTI in
        # a spawned vLLM worker with the same profiler config as the full run.
        script = f"""
from vllm import LLM, SamplingParams
llm = LLM(model="/content/models/tiny", dtype="bfloat16", enforce_eager=True,
          max_model_len=128, max_num_batched_tokens=128, max_num_seqs=1,
          kv_cache_memory_bytes=64 * 1024**2, attention_config={{"backend": "TRITON_ATTN"}},
          profiler_config={profiler!r})
params = SamplingParams(temperature=0, max_tokens=4)
llm.generate(["1, 2, 3,"], params, use_tqdm=False)
llm.start_profile("run16_sanity")
llm.generate(["5, 6, 7,"], params, use_tqdm=False)
llm.stop_profile()
"""
        wrapper = nsys_wrapper(nsys, prefix) if nsys else []
        cmd = " ".join(quote(arg) for arg in [*wrapper, PY, "-c", script])
        if sh(f"export VLLM_ENABLE_V1_MULTIPROCESSING=1; exec {cmd}",
              timeout=max(1, deadline - time.monotonic()), check=False) != 0:
            return False
        if nsys:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            report = f"{prefix}.nsys-rep"
            rc = sh(f"{quote(nsys)} stats --report cuda_gpu_trace --format csv "
                    f"--output {prefix} {report}", timeout=remaining, check=False)
            trace = Path(f"{prefix}_cuda_gpu_trace.csv")
            if rc != 0 or not trace.is_file():
                return False
            with trace.open(newline="", encoding="utf-8-sig") as stream:
                return any(row.get("GrdX", "").strip() for row in csv.DictReader(stream))
        for trace in Path(f"{prefix}.torch").glob("run16_sanity_*.pt.trace.json*"):
            opener = gzip.open if trace.suffix == ".gz" else open
            with opener(trace, "rt", encoding="utf-8") as stream:
                if any(event.get("cat") == "kernel" for event in json.load(stream)["traceEvents"]):
                    return True
        return False


def profile_requests(port, prompts):
    greedy = run_path(f"{FI}/fastbench.py")["GREEDY"]

    def post(path, payload):
        if left() < 150:
            raise TimeoutError(f"{PLAN} profile deadline")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=min(60, left() - 120)) as response:
            return response.read()

    def generate(item, tokens):
        result = json.loads(post("/v1/chat/completions", {
            **greedy, "model": "qwen4", "seed": 0, "max_tokens": tokens,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "chat_template_kwargs": item.get("chat_template_kwargs", {}),
        }))
        log("PROFILE prompt", item["id"], "completion_tokens", result["usage"]["completion_tokens"])

    for item in prompts:
        generate(item, 24)
    post("/start_profile", {"profile_prefix": PLAN})
    try:
        for item in prompts:
            generate(item, 96)
    finally:
        post("/stop_profile", {})


def profile_arm(cfg, port, nsys, prompts):
    tag = f"{cfg['tag']}.profile"
    prefix = f"{RUN}/{tag}"
    kind = "nsys" if nsys else "torch"
    wrapper = nsys_wrapper(nsys, prefix) if nsys else []
    extra = server_extra(cfg) + ["--profiler-config", json.dumps(profile_config(nsys, prefix))]
    env = dict(cfg.get("env", {}), FI_PROFILE_RANGES=kind)
    started = time.time()
    proc, slog, ready = serve(f"{tag}.{kind}", MODEL, extra, port, start_limit=min(720, left() - 150),
                              env_extra=env, wrapper=wrapper)
    try:
        if not ready:
            raise RuntimeError("profile server failed to start")
        profile_requests(port, prompts)
        if nsys:
            # Let Nsight finalize the report and shut down its session before
            # sending signals to the server process group.
            try:
                rc = proc.wait(timeout=min(90, max(0, left() - 150)))
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("nsys did not exit after /stop_profile") from exc
            report = Path(f"{prefix}.nsys-rep")
            if rc != 0 or not report.is_file() or report.stat().st_mtime < started or report.stat().st_size == 0:
                raise RuntimeError(f"nsys did not finalize a capture (rc={rc})")
    finally:
        killgroup(proc)
        slog.close()
    if nsys:
        reports = "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_trace,cuda_api_trace,nvtx_pushpop_trace"
        sh(f"{quote(nsys)} stats --report {reports} --format csv --timeunit nsec "
           f"--force-export=true --force-overwrite=true --output {prefix} {report}", timeout=120)
        report.with_suffix(".sqlite").unlink(missing_ok=True)
        trace_arg = f"--nsys {prefix}"
    else:
        traces = [p for p in Path(f"{prefix}.torch").glob(f"{PLAN}_*.pt.trace.json*") if p.stat().st_mtime >= started]
        if len(traces) != 1:
            raise RuntimeError(f"expected one Torch worker trace, found {traces}")
        trace_arg = f"--torch {quote(str(traces[0]))}"
    if os.path.exists(f"{FI}/prof_summary.py"):
        sh(f"{PY} {FI}/prof_summary.py {trace_arg} --out {prefix}.summary.json", timeout=60)
    else:
        log("PROFILE parser not shipped. Use FI_EXTRA_VM=prof_summary.py or parse the capture locally.")


def run31_result(tag, status, **details):
    log(f"RUN31 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")


def run31_configs(target, spec):
    """Reproduce the logged run26 best_combo and run29b d_repeat launch flags."""
    quant = ["--quantization-config", json.dumps(FP8_TARGETS)]
    kv8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8"]
    best = dict(
        target, tag="best_combo", spec=spec, maxlen="4096", gpu_util="0.90",
        extra=kv8 + ["--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin"] + quant,
        env={"VLLM_LOGGING_LEVEL": "INFO", "FI_DFL_BODY": "fp8", "FI_DFL_WIDTH": "auto",
             "FI_DFL_WIDTH_FLOOR": "off", "FI_DFL_VOCAB": "65536",
             "FI_DFL_VOCAB_FILE": f"{FI}/draft_vocab_65536.txt"},
        needs=["patch_vllm_dflash", "patch_vllm_dflash_width", "patch_vllm_dflash_vocab",
               "patch_vllm_dflash_body"],
        arms=("best_combo",), start_s=420,
        # run30 arm C: applied by run31_execute only after the cubin builds (else plain best_combo, logged).
        k30_env={"FI_K30": "1", "FI_WQ_CUBIN": f"{RUN}/k30/fi_wq_skinny_sm120a.cubin",
                 "FI_WQ_CONFIG": f"{RUN}/k30/wq_config.json", "FI_WQ_MAX_M": "8",
                 "FI_WQ_CLASSES": RUN31_K30_CLASSES},
    )
    public = dict(
        target, tag="d_gdn_fused", spec=spec, maxlen="9216", seqs=64, mbt=8192,
        extra=["--gpu-memory-utilization", "1.0"] + kv8 + ["--mamba-ssm-cache-dtype", "float32"],
        env={"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
             "FI_GDN_REPLAY": "1", "FI_GDN_REPLAY_CHECK": "0", "FI_DFL_WIDTH": "auto",
             "FI_DFL_WIDTH_FLOOR": "calib"},
        needs=["patch_vllm_gdn_replay", "patch_vllm_dflash", "patch_vllm_dflash_width",
               "patch_vllm_dflash_head"], arms=("d_gdn_fused_c1", "d_gdn_fused_c32", "d_gdn_fused_c8"),
    )
    return best, run29b_fused_config(public, spec)


def run31_audit(cfg, server_log):
    startup = Path(server_log).read_text(errors="replace")
    fp8 = "\n".join(line for line in startup.splitlines() if "| CutlassFp8LinearKernel" in line)
    required = ["FI_DFL_WIDTH captured target graphs"]
    if cfg["tag"] == "best_combo":
        required += ["MarlinExperts [w=nvfp4, a=none]", "FI_DFL_BODY=fp8 quantized",
                     "FI_DFL_VOCAB active: base=65536"]
        if "FI_GDN_FUSED enabled:" in startup:
            raise ValueError("unexpected fused GDN in best_combo")
    else:
        required += ["B12xExperts [w=nvfp4, a=nvfp4]", "FI_GDN_FUSED enabled:", "FI_GDN_REPLAY enabled:"]
        if "FI_DFL_STRUCT active:" in startup or "FI_DFL_VOCAB active:" in startup:
            raise ValueError("unexpected drafter overlay in d_gdn_fused")
    if cfg["env"].get("FI_K30") == "1":
        # Same audit as run30 arm C: every requested class bound and dispatched (M<=8) before serving.
        requested = set(RUN31_K30_CLASSES.split(","))
        bound = set(re.findall(r"FI_WQ ready [^\n]*? class=(\w+)", startup))
        dispatched = set(re.findall(r"FI_WQ dispatched class=(\w+) M=[1-8]\b", startup))
        if not (requested <= bound and requested <= dispatched and dispatched <= requested):
            raise ValueError(f"K30 audit: requested={sorted(requested)} ready={sorted(bound)} "
                             f"dispatched={sorted(dispatched)}")
    elif "FI_WQ ready" in startup or "FI_WQ dispatched" in startup:
        raise ValueError("unexpected K30 binding with FI_K30 off")
    missing = [marker for marker in required if marker not in startup]
    missing += [name for name in (".linear_attn.", ".self_attn.", ".shared_expert.", "language_model.lm_head")
                if name not in fp8]
    if missing:
        raise ValueError(f"startup audit missing {missing}")


def run31_wave_command(port):
    return (f"cd {FI} && {PY} concbench.py --url http://127.0.0.1:{port} --model qwen4 --out {RUN} "
            "--mode wave --fixture fixtures/ninfer_jsonl.json")


def run31_warm_wave(port, suffix):
    if sh(f"{run31_wave_command(port)} --conc 32 --temperature 0 --max-tokens 256 --tag run31_warm_{suffix}",
          timeout=100, check=False):
        raise RuntimeError("C=32 JSONL warmup failed")


def run31_bench(cfg, port):
    if cfg["tag"] == "best_combo":
        tag = "run31_smoke"
        path = Path(RUN, f"{tag}.summary.json")
        path.unlink(missing_ok=True)
        rc = sh(f"cd {FI} && {PY} fastbench.py --url http://127.0.0.1:{port} --model qwen4 "
                f"--prompts prompts_smoke.jsonl --tag {tag} --out {RUN} --max-tokens 512",
                timeout=95, check=False)
        try:
            stats = json.loads(path.read_text())["all"]
            tps = float(stats["tokens_over_decode_time_tps"])
            valid = rc == 0 and stats["n"] == 10 and 0 < tps < float("inf")
            k30 = cfg["env"].get("FI_K30") == "1"
            run31_result("smoke", "OK" if valid else "FAIL", reason_code=rc, k30=k30,
                         prompts=stats["n"], decode_tok_s=tps, accept_len=stats.get("accept_len"),
                         run30_c_smoke_tok_s=RUN30_C_SMOKE_TPS if k30 else None)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            run31_result("smoke", "FAIL", reason=str(exc), reason_code=rc)
        return
    references = {0: {1: 1115, 8: 4185, 16: 6190, 32: 8715},
                  0.6: {1: 1011, 8: 4047, 16: 5998, 32: 8508}}
    for temp, reference in references.items():
        tag = f"run31_wave_t{str(temp).replace('.', '')}"
        path = Path(RUN, f"{tag}.conc_summary.json")
        path.unlink(missing_ok=True)
        rc = sh(f"{run31_wave_command(port)} --conc 1,8,16,32 --temperature {temp} --max-tokens 8192 --tag {tag}",
                timeout=190, check=False)
        try:
            points = json.loads(path.read_text())["points"]
        except (OSError, TypeError, KeyError, ValueError) as exc:
            for c in reference:
                run31_result(f"{tag}_c{c}", "FAIL", reason=str(exc), reason_code=rc)
            continue
        for c, ref in reference.items():
            try:
                point = points[str(c)]
                tps = float(point["steady"]["decode_tokens_per_second"])
                whole = float(point["whole_wave_tok_s"])
                valid = (not point["n_err"] and point["completion_tokens"] == c * 8192
                         and 0 < tps < float("inf") and 0 < whole < float("inf"))
                run31_result(f"{tag}_c{c}", "OK" if valid else "FAIL", steady_tok_s=tps, whole_tok_s=whole,
                             temperature=temp, n_err=point["n_err"], ninfer_steady_tok_s=ref,
                             vs_ninfer_pct=100 * (tps / ref - 1), reason_code=rc,
                             timing="client SSE steady vs NInfer server steady")
            except (TypeError, KeyError, ValueError) as exc:
                run31_result(f"{tag}_c{c}", "FAIL", reason=str(exc), reason_code=rc)


def run31_client(arms, port, prefix=None):
    seconds = min(125 if len(arms) > 1 else 90, left() - ARM_RESERVE_S - RUN25_CLEANUP_MIN * 60 - 22)
    if seconds < 35:
        raise TimeoutError("profile workload does not fit its time reserve")
    cmd = [PY, f"{FI}/run31_profile.py", "capture", "--port", str(port), "--root", FI,
           "--seconds", str(seconds), "--arms", *arms]
    if prefix:
        cmd += ["--prefix", prefix]
    sh(" ".join(map(quote, cmd)), timeout=seconds + 10)


def run31_capture(cfg, mode, nsys=None):
    tag = cfg["tag"]
    arms = cfg["arms"]
    prefix = f"{RUN}/run31_{tag}.{mode}"
    traces = {}
    extra = server_extra(cfg)
    env = dict(cfg["env"], FI_RUN31_ROUTES="", FI_PROFILE_RANGES="")
    wrapper = []
    if mode == "routes":
        path = Path(f"{prefix}.jsonl")
        path.unlink(missing_ok=True)
        env["FI_RUN31_ROUTES"] = str(path)
    elif mode == "torch":
        folder = Path(f"{prefix}.torch")
        rmtree(folder, ignore_errors=True)
        profiler = profile_config(None, prefix)
        profiler["torch_profiler_dump_cuda_time_total"] = False
        extra += ["--profiler-config", json.dumps(profiler)]
    else:
        wrapper = [arg if arg != "--trace=cuda,nvtx,osrt" else "--trace=cuda,nvtx"
                   for arg in nsys_wrapper(nsys, prefix)]
        path = Path(f"{prefix}.nsys-rep")
        path.unlink(missing_ok=True)
        extra += ["--profiler-config", json.dumps(profile_config(nsys, prefix))]
    port = 8231
    proc, slog, ready = serve(f"run31_{tag}.{mode}", cfg["model"], extra, port, cfg["start_s"],
                              env, max_seqs=cfg.get("seqs", 1), wrapper=wrapper)
    try:
        if not ready:
            raise RuntimeError("server failed to start")
        run31_audit(cfg, slog.name)
        if tag != "best_combo" and mode != "routes":
            try:
                run31_warm_wave(port, mode)
            except RuntimeError as exc:
                run31_result(f"{tag}_{mode}_warmup", "FAIL", reason=str(exc))
        if mode == "torch":
            run31_bench(cfg, port)
            for arm in arms:
                session = f"run31_{arm}"
                try:
                    run31_client((arm,), port, session)
                    candidates = list(folder.glob(f"{session}_*.pt.trace.json*"))
                    if len(candidates) != 1 or not candidates[0].stat().st_size:
                        raise ValueError(f"expected one nonempty worker trace, found {candidates}")
                    traces[arm] = candidates[0]
                except (OSError, RuntimeError, ValueError) as exc:
                    run31_result(f"{arm}_torch", "FAIL", reason=str(exc))
        elif mode == "routes":
            run31_client(arms, port)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError("routed-expert capture produced no observations")
            return dict.fromkeys(arms, path)
        else:
            run31_client(arms, port, "run31_nsys")
            rc = proc.wait(timeout=max(1, min(75, left() - ARM_RESERVE_S - RUN25_CLEANUP_MIN * 60)))
            if rc or not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Nsight report did not finalize (rc={rc})")
    finally:
        killgroup(proc)
        slog.close()
    if mode == "nsys":
        try:
            sh(f"{quote(nsys)} stats --report cuda_gpu_trace,cuda_api_trace,nvtx_pushpop_trace "
               f"--format csv --timeunit nsec --force-export=true --force-overwrite=true --output {prefix} {path}",
               timeout=120)
        finally:
            path.with_suffix(".sqlite").unlink(missing_ok=True)
        return dict.fromkeys(arms, prefix)
    return traces


def run31_arm_reports(cfg, mode, captures, bandwidth, update_roofline=False):
    for arm in cfg["arms"]:
        out = Path(RUN, f"run31_profile_{arm}.json")
        if arm not in captures and (not update_roofline or not out.is_file()):
            continue
        cmd = [PY, f"{FI}/run31_profile.py", "report", "--arm", arm, "--concurrency",
               arm.rsplit("_c", 1)[-1] if arm != "best_combo" else "1", "--root", FI,
               "--target", cfg["model"], "--out", str(out)]
        if update_roofline:
            cmd += ["--update-roofline", "--bandwidth", str(bandwidth),
                    "--draft-repo", cfg["spec"]["model"], "--draft-revision", cfg["spec"]["revision"]]
        if arm in captures:
            cmd += [f"--{mode}", str(captures[arm])]
        if sh(" ".join(map(quote, cmd)), timeout=100, check=False):
            run31_result(f"{arm}_{mode}_report", "FAIL", reason="summary subprocess failed")


def run31_k30_prepare(cfg, *, report=None):
    """Rebuild the K30 cubin and write run30's validated WQ config; enable K30 only if both exist."""
    env = cfg.get("k30_env")
    if not env:
        return False
    if report is None:
        report = run31_result
    cubin, config = Path(env["FI_WQ_CUBIN"]), Path(env["FI_WQ_CONFIG"])
    cubin.unlink(missing_ok=True)
    reason = None
    if K30 not in PATCHED:
        reason = "K30 patch did not apply"
    else:
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(RUN31_WQ_CONFIG, indent=2) + "\n")
        # Same nvcc build and ptxas resource gate that run30's test_k30.py --gpu used (fi_k30.compile_cubin).
        rc = sh(f"cd {FI} && PATH=/usr/local/cuda/bin:\"$PATH\" {PY} -c "
                + quote(f"import fi_k30; fi_k30.compile_cubin('fi_wq_skinny.cu', {str(cubin)!r})"),
                timeout=240, check=False)
        if rc or not cubin.is_file() or not cubin.stat().st_size:
            reason = f"cubin build failed rc={rc}"
    if reason:
        report("k30", "FAIL", reason=reason)
        return False
    cfg["env"] = dict(cfg["env"], **env)
    report("k30", "OK", classes=RUN31_K30_CLASSES, config=str(config), cubin=str(cubin),
           source="run30 test_k30 --gpu --bench wq_config.json (embedded)")
    return True


def run32_result(tag, status, **details):
    result = dict(status=status, **details)
    log(f"RUN32 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")
    return result


def run32_configs(target, spec):
    best, public = run31_configs(target, spec)
    a = dict(public, tag="A", env=dict(public["env"], VLLM_LOGGING_LEVEL="INFO"),
             recipe="d_gdn_fused")
    indexer_targets = {"targets": {
        pattern.replace("qkv_proj|o_proj", r"qkv_proj|o_proj|indexer\.index_qk_proj"): mode
        for pattern, mode in FP8_TARGETS["targets"].items()
    }}
    b = dict(a, tag="B", recipe="d_gdn_fused+k30+fp8_indexer", needs=[*a["needs"], K30],
             extra=[json.dumps(indexer_targets) if flag == json.dumps(FP8_TARGETS) else flag
                    for flag in a["extra"]], fp8_indexer=True)
    c = dict(b, tag="C", recipe="d_gdn_fused+k30+fp8_indexer+light_drafter",
             env=a["env"] | best["env"], needs=sorted(set(b["needs"] + best["needs"])))
    # Match run31's Marlin recipe, with enough context and scheduler capacity for the full JSONL waves.
    d = dict(best, tag="D", recipe="best_combo+k30", maxlen=a["maxlen"], seqs=a["seqs"], mbt=a["mbt"],
             extra=["--gpu-memory-utilization", best["gpu_util"], *best["extra"]],
             needs=[*best["needs"], K30])
    return a, b, c, d


def run32_audit(cfg, server_log):
    startup = Path(server_log).read_text(errors="replace")
    fp8 = "\n".join(line for line in startup.splitlines() if "| CutlassFp8LinearKernel" in line)
    required = (["FI_DFL_ADAPT enabled"] if cfg["env"].get("FI_DFL_ADAPT") == "1"
                else ["FI_DFL_WIDTH captured target graphs"])
    marlin = cfg["extra"][cfg["extra"].index("--moe-backend") + 1] == "marlin"
    required += ["MarlinExperts [w=nvfp4, a=none]" if marlin else "B12xExperts [w=nvfp4, a=nvfp4]"]
    light = cfg["env"].get("FI_DFL_BODY") == "fp8"
    if light:
        required += ["FI_DFL_BODY=fp8 quantized", "FI_DFL_VOCAB active: base=65536"]
    missing = [marker for marker in required if marker not in startup]
    missing += [name for name in (".linear_attn.", ".self_attn.", ".shared_expert.", "language_model.lm_head")
                if name not in fp8]
    if missing:
        raise ValueError(f"startup audit missing {missing}")
    if "FI_DFL_STRUCT active:" in startup or (not light and "FI_DFL_VOCAB active:" in startup):
        raise ValueError("unexpected drafter overlay")
    for mode in ("FI_GDN_REPLAY", "FI_GDN_FUSED"):
        if (f"{mode} enabled:" in startup) != (cfg["env"].get(mode) == "1"):
            raise ValueError(f"startup audit: {mode} disagrees with recipe")
    mixers = re.findall(r"FI_K32_HC prepared (\d+) mixers", startup)
    if any(int(n) > 0 for n in mixers) != (cfg["env"].get("FI_K32_HC") == "1"):
        raise ValueError("HC preparation did not match FI_K32_HC")

    requested = set(cfg["env"].get("FI_WQ_CLASSES", "").split(",")) if cfg["env"].get("FI_K30") == "1" else set()
    # The full BF16 drafter in B has no required W8A16 bindings. C and D must bind and dispatch draft too.
    expected = requested if light else requested - {"draft"}
    bound = set(re.findall(r"FI_WQ ready [^\n]*? class=(\w+)", startup))
    dispatches = {(cls, int(m)) for cls, m in re.findall(r"FI_WQ dispatched class=(\w+) M=(\d+)", startup)}
    dispatched = {cls for cls, m in dispatches if 1 <= m <= 8}
    if (not expected <= bound <= requested or not expected <= dispatched
            or any(cls not in requested or not 1 <= m <= 8 for cls, m in dispatches)):
        raise ValueError(f"K30 audit requested={sorted(requested)} required={sorted(expected)} "
                         f"ready={sorted(bound)} dispatched={sorted(dispatches)}")
    if cfg.get("fp8_indexer") and not re.search(r"FI_WQ ready [^\n]*class=qsa shape=9856x2048\b", startup):
        raise ValueError("K30 audit missing fused FP8 QSA indexer (9856x2048)")
    return dict(ready=sorted(bound), dispatches=sorted(dispatches), hc_prepared=max(map(int, mixers), default=0))


def run32_spec_stats(before, after, decode_seconds, keys):
    if not before or not after or any(key not in before or key not in after for key in keys):
        return {}
    rounds, drafted, accepted = (after[key] - before[key] for key in keys)
    if not (0 < rounds <= drafted < float("inf") and 0 <= accepted <= drafted):
        return {}
    stats = dict(spec_rounds=rounds, accept_len=1 + accepted / rounds, accept_rate=accepted / drafted)
    if decode_seconds is not None:
        stats["ms_per_round"] = 1000 * decode_seconds / rounds
    return stats


def run32_wave(tag, port, label, concurrency, temperature, scrape, keys, *, plan="run32", max_tokens=8192):
    name = f"{plan}_{tag}_{label}_c{concurrency}"
    path = Path(RUN, f"{name}.conc_summary.json")
    path.unlink(missing_ok=True)
    Path(RUN, f"{name}.conc.jsonl").unlink(missing_ok=True)
    url = f"http://127.0.0.1:{port}"
    before = scrape(url)
    rc = sh(f"{run31_wave_command(port)} --conc {concurrency} --temperature {temperature} "
            f"--max-tokens {max_tokens} --tag {name}", timeout=150, check=False)
    after = scrape(url)
    point = json.loads(path.read_text())["points"][str(concurrency)]
    whole, steady = point["whole_wave_tok_s"], point["steady"]["decode_tokens_per_second"]
    valid = (rc == 0 and point["n_err"] == 0 and point["completion_tokens"] == concurrency * max_tokens
             and 0 < (whole or 0) < float("inf") and 0 < (steady or 0) < float("inf"))
    decode_seconds = None
    if concurrency == 1:
        row = json.loads(Path(RUN, f"{name}.conc.jsonl").read_text())
        chunks = row["chunk_t"]
        if len(chunks) > 1:
            decode_seconds = chunks[-1] - chunks[0]
    result = dict(whole_tok_s=whole, steady_tok_s=steady, valid=valid, rc=rc,
                  completion_tokens=point["completion_tokens"], n_err=point["n_err"], jsonl=point["jsonl"],
                  **run32_spec_stats(before, after, decode_seconds, keys))
    if max_tokens == 8192:
        reference = RUN34_NINFER if plan in ("run34", "run36", "run38") else RUN32_NINFER
        ref = reference[f"{label}_c{concurrency}"]
        result.update(ninfer_tok_s=ref, ratio_vs_ninfer=steady / ref if steady is not None else None)
    return result


def run32_kl(tag, url, *, plan="run32",
             scope="teacher-forced prefill; K30/K32 M<=8 kernels not exercised", teacher_distributions=False):
    qd = Path(RUN, f"qual_{plan}_{tag}")
    qd.mkdir(exist_ok=True)
    summary = qd / "cmp.summary.json"
    summary.unlink(missing_ok=True)
    rc = sh(f"cd {FI} && {PY} qualbench.py --mode cmp --url {url} --out {qd} "
            f"--ref {FI}/qual_ref_bf16.jsonl --budget-seconds 270"
            + (" --teacher-distributions" if teacher_distributions else ""), timeout=300, check=False)
    try:
        quality = json.loads(summary.read_text())
        if (rc or quality["ref_skipped"] or quality["n"] != 50 or quality["ok"] != 50
                or quality["positions"] != 7154 or not 0 <= quality["mean_kl_nats"] < float("inf")):
            raise ValueError("incomplete teacher-forced comparison")
        # KL scores a teacher-forced prefill (M>8), so K30/K32 (M<=8 decode only) never run in it.
        # The free-run fields compare decode paths and are the only decode-side quality signal here.
        return dict(reference="run25 q_bf16", kl_scope=scope,
                    **{key: quality.get(key) for key in ("free_run_exact_matches", "median_first_divergence")},
                    **{key: quality[key] for key in ("mean_kl_nats", "top1_agreement_pct", "n", "positions")})
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(reference="run25 q_bf16", kl_scope=scope, rc=rc, error=str(exc))


def run32_arm(cfg, scrape, keys, *, kl_only=False):
    global ARM_RESERVE_S
    tag = cfg["tag"]
    minimum, maximum = (9, 12) if kl_only else (10, 14)
    missing = set(cfg["needs"]) - PATCHED
    if missing or left() < (minimum + RUN25_CLEANUP_MIN) * 60:
        return run32_result(f"F_{tag}" if kl_only else tag, "SKIP",
                            reason="required patches or time budget", missing=sorted(missing))
    # Bound any slow server or wave so later arms can still use the remaining VM time.
    ARM_RESERVE_S = max(0, left() - (maximum + RUN25_CLEANUP_MIN) * 60)
    port = 8232
    url = f"http://127.0.0.1:{port}"
    name = f"run32_{tag}" + ("_kl_retry" if kl_only else "")
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], parent=cfg.get("parent"), points=points, problems=problems)
    proc = slog = None
    try:
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port, cfg.get("start_s", 420),
                                  cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        details["audit"] = run32_audit(cfg, slog.name)
        if kl_only:
            quality = run32_kl(tag, url)
            return run32_result(f"F_{tag}", "FAIL" if "error" in quality else "OK", quality=quality)
        warm_rc = sh(f"{run31_wave_command(port)} --conc 32 --temperature 0 --max-tokens 256 "
                     f"--tag {name}_warmup", timeout=120, check=False)
        log(f"RUN32 WARMUP {tag} rc={warm_rc}")
        if warm_rc:
            problems.append(f"warmup rc={warm_rc}")
        for label, temperature, ladder in (("greedy", 0, (1, 8, 32)), ("sampled", 0.6, (1, 8))):
            for c in ladder:
                point = f"{label}_c{c}"
                try:
                    wave = points[point] = run32_wave(tag, port, label, c, temperature, scrape, keys)
                    if not wave["valid"]:
                        problems.append(f"{point}: incomplete wave rc={wave['rc']} "
                                        f"tokens={wave['completion_tokens']} errors={wave['n_err']}")
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    problems.append(f"{point}: {exc}")
        summary = Path(RUN, f"{name}.summary.json")
        summary.unlink(missing_ok=True)
        smoke_rc = sh(f"cd {FI} && {PY} fastbench.py --url {url} --model qwen4 --prompts prompts_smoke.jsonl "
                      f"--tag {name} --out {RUN} --max-tokens 512", timeout=95, check=False)
        try:
            smoke = json.loads(summary.read_text())["all"]
            if smoke_rc or smoke["n"] != 10 or not 0 < smoke["tokens_over_decode_time_tps"] < float("inf"):
                raise ValueError(f"incomplete smoke rc={smoke_rc}")
            points["smoke_c1"] = {key: smoke[key] for key in ("n", "tokens_over_decode_time_tps", "accept_len",
                                                              "accept_rate")}
        except (OSError, KeyError, TypeError, ValueError) as exc:
            problems.append(f"smoke_c1: {exc}")
        details["quality"] = run32_kl(tag, url)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run32_result(f"F_{tag}" if kl_only else tag, "FAIL" if problems else "OK", **details)


def run32_best(results, tags):
    scores = {}
    for tag in tags:
        result = results.get(tag, {})
        if result.get("status") == "OK":
            points = result["points"]
            scores[tag] = (points["greedy_c1"]["ratio_vs_ninfer"] * points["greedy_c8"]["ratio_vs_ninfer"]
                           * points["sampled_c1"]["ratio_vs_ninfer"] * points["sampled_c8"]["ratio_vs_ninfer"]) ** 0.25
    winner = max(scores, key=scores.get, default=None)
    return winner, scores


def run32_hc_gate(k30_env):
    # The full K32 GPU suite needs real BF16 checkpoint tensors. Download only after the four primary arms.
    if K32 not in PATCHED or left() < 33 * 60:
        return None, "K32 patch or time for BF16 download, GPU gate, and E unavailable"
    model = f"{MODEL}-run32-hc-gate"
    cubin = Path(RUN, "k32", Path(k30_env["FI_WQ_CUBIN"]).name)
    try:
        cubin.unlink(missing_ok=True)
        rc = download_local_model("Qwen/Qwen4-35B-A3B", MODEL_REV, model, timeout=720)
        if rc:
            return None, f"BF16 gate checkpoint download rc={rc}"
        require_gpu_free(limit=30)
        command = (f"cd {FI} && PATH=/usr/local/cuda/bin:\"$PATH\" PYTHONPATH={FI} "
                   f"{PY} vm/test_k32.py --gpu --model-dir {quote(model)} --cubin {quote(str(cubin))}")
        passed = run22_gate((K32,), "run32_k32_gpu", command, 420,
                            required=tuple(f"K32 GPU PASS HC {site}:" for site in ("attn", "moe", "final")),
                            reserve_seconds=13 * 60)
        if not passed or not cubin.is_file() or not cubin.stat().st_size:
            return None, "test_k32.py --gpu failed or gated cubin missing"
        return str(cubin), None
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    finally:
        drop_local_model(model)


def run32_execute(configs):
    global local_model
    a, b, c, d = configs
    results = {}
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    log(f"RUN32 BUDGET {DEADLINE_S / 60:g} min including setup; {RUN25_CLEANUP_MIN} min for cleanup")
    local_model = a["model"]
    downloaded = (left() >= 22 * 60
                  and download_local_model(*a["download"], local_model, timeout=720) == 0)
    run32_result("checkpoint", "OK" if downloaded else "SKIP",
                 reason=None if downloaded else "NVFP4 checkpoint unavailable or out of budget")
    gated = downloaded and left() >= 16 * 60 and run22_gate(
        ("patch_vllm_gdn_replay",), "run32_gdn_replay", f"cd {FI} && {PY} test_gdn_replay_bits.py", 330,
        reserve_seconds=13 * 60,
    ) and run22_gate(
        (GDN_FUSED,), "run32_gdn_fused", f"{PY} {FI}/test_gdn_fused_bits.py --gpu", 330,
        required=("PASS GPU GDN fused:",), reserve_seconds=13 * 60,
    )
    results["A"] = (run32_arm(a, scrape, keys) if gated else
                    run32_result("A", "SKIP", reason="checkpoint, fused GDN gate, or budget unavailable"))
    k30_ok = downloaded and left() >= 14 * 60 and run31_k30_prepare(d, report=run32_result)
    for cfg in (b, c, d):
        tag = cfg["tag"]
        if tag == "C" and results["B"].get("status") == "FAIL" and not results["B"].get("points"):
            # B died before its first wave (start or audit). The FP8 indexer fusion is the riskier
            # unserved change, so C drops that regex: a C start then isolates the cause and still measures K30.
            cfg = c = dict(c, extra=a["extra"], fp8_indexer=False,
                           recipe="d_gdn_fused+k30+light_drafter (B failed before waves; FP8 indexer dropped)")
        if k30_ok and (gated or tag == "D"):
            cfg["env"] = cfg["env"] | d["k30_env"]
            results[tag] = run32_arm(cfg, scrape, keys)
        else:
            results[tag] = run32_result(tag, "SKIP", reason="checkpoint, required gate, or budget unavailable")
    parent, _ = run32_best(results, ("B", "C"))
    e = None
    if parent is None:
        results["E"] = run32_result("E", "SKIP", reason="no valid B/C parent")
    else:
        cubin, reason = run32_hc_gate(d["k30_env"])
        if cubin:
            cfg = b if parent == "B" else c
            e = dict(cfg, tag="E", recipe=f"{cfg['recipe']}+k32_hc", parent=parent,
                     needs=[*cfg["needs"], K32], env=dict(cfg["env"], FI_K32_HC="1", FI_WQ_CUBIN=cubin))
            results["E"] = run32_arm(e, scrape, keys)
        else:
            results["E"] = run32_result("E", "SKIP", parent=parent, reason=reason)

    winner, scores = run32_best(results, ("A", "B", "C", "D", "E"))
    quality = {}
    by_tag = {cfg["tag"]: cfg for cfg in (a, b, c, d, e) if cfg is not None}
    for tag in dict.fromkeys(t for t in ("A", winner) if t):
        comparison = results[tag].get("quality", {})
        if (not comparison or "error" in comparison) and results[tag].get("audit"):
            comparison = run32_arm(by_tag[tag], scrape, keys, kl_only=True).get("quality", comparison)
        quality[tag] = comparison
    run32_result("F", "OK" if winner and all(q and "error" not in q for q in quality.values()) else "INCOMPLETE",
                 baseline="A", best=winner, quality=quality)

    def c32(tag):
        point = results[tag].get("points", {}).get("greedy_c32", {})
        return point.get("steady_tok_s") if point.get("valid") else None

    c32_vs_a = {tag: c32(tag) / c32("A") for tag in ("B", "C", "D", "E") if c32("A") and c32(tag)}
    log("RUN32 BEST " + json.dumps(dict(
        arm=winner, criterion="geomean of four JSONL steady throughput ratios vs NInfer at C=1 and C=8",
        scores=scores, points=results.get(winner, {}).get("points"), c32_ratios_vs_A=c32_vs_a,
        mean_kl_nats=quality.get(winner, {}).get("mean_kl_nats")), sort_keys=True))


def run34_result(tag, status, **details):
    log(f"RUN34 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run34_configs(target, spec):
    public, _, _, control = run32_configs(target, spec)
    d0 = dict(control, tag="D0")
    gdn = {key: public["env"][key] for key in ("VLLM_GDN_DECODE_KERNEL",
           "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "FI_GDN_REPLAY", "FI_GDN_REPLAY_CHECK", "FI_GDN_FUSED")}
    replay = "patch_vllm_gdn_replay"
    extra = control["extra"].copy()
    for flag in ("--gpu-memory-utilization", "--mamba-ssm-cache-dtype"):
        extra[extra.index(flag) + 1] = public["extra"][public["extra"].index(flag) + 1]
    d1 = dict(d0, tag="D1", recipe="best_combo+k30+gdn_replay+gdn_fused",
              env=d0["env"] | gdn, extra=extra, needs=[*d0["needs"], replay, GDN_FUSED])

    # run29b g_bf16_ctrl, with just C=1 measured for the parity reference.
    ctrl = dict(tag="L_ctrl", recipe="run29b g_bf16_ctrl", model=MODEL,
                download=("Qwen/Qwen4-35B-A3B", MODEL_REV), maxlen="9216", seqs=32, mbt=2048,
                start_s=660, wave="1", wave_timeout=240,
                spec=dict(spec, draft_lm_head_quantization="fp8"),
                extra=["--mamba-ssm-cache-dtype", "float32", "--gpu-memory-utilization", "1.0"],
                env=dict(public["env"], FI_GDN_FUSED="0", VLLM_LOGGING_LEVEL="INFO"),
                needs=[patch for patch in public["needs"] if patch != GDN_FUSED])
    light = dict(ctrl, tag="L", recipe="bf16+light_drafter+gdn_replay+gdn_fused", spec=spec, wave="1,32",
                 env=d0["env"] | gdn, needs=[patch for patch in d1["needs"] if patch != K30])
    return d0, d1, ctrl, light


def run34_public(cfg, port, scrape, keys, points, problems):
    tag, name = cfg["tag"], f"run34_{cfg['tag']}"
    for label, temperature in (("greedy", 0), ("sampled", 0.6)):
        for c in RUN34_LADDER:
            key = f"{label}_c{c}"
            try:
                wave = points[key] = run32_wave(tag, port, label, c, temperature, scrape, keys, plan="run34")
                if not wave["valid"]:
                    problems.append(f"{key}: incomplete wave rc={wave['rc']}")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"{key}: {exc}")

    summary = Path(RUN, f"{name}.summary.json")
    summary.unlink(missing_ok=True)
    url = f"http://127.0.0.1:{port}"
    rc = sh(f"cd {FI} && {PY} fastbench.py --url {url} --model qwen4 --prompts prompts_smoke.jsonl "
            f"--tag {name} --out {RUN} --max-tokens 512", timeout=95, check=False)
    try:
        data = json.loads(summary.read_text())
        smoke = data["all"]
        if (rc or data["n"] != 10 or data["errors"] != 0 or smoke["n"] != 10
                or not 0 < smoke["tokens_over_decode_time_tps"] < float("inf")):
            raise ValueError(f"incomplete smoke rc={rc}")
        points["smoke_c1"] = {key: smoke[key] for key in
                              ("n", "tokens_over_decode_time_tps", "accept_len", "accept_rate")}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"smoke_c1: {exc}")

    summary = Path(RUN, f"{name}_h2h_conc.conc_summary.json")
    summary.unlink(missing_ok=True)
    h2h_rc = run27_public_benches(dict(tag=name, h2h_conc=True), port)["h2h_conc"]
    try:
        data = json.loads(summary.read_text())
        ladder = ("4", "8", "16", "32", "64")
        if h2h_rc or data["n_err"] or set(data["points"]) != set(ladder):
            raise ValueError(f"incomplete ladder rc={h2h_rc}")
        for c in ladder:
            point = data["points"][c]
            rate = point["median_aggregate_tok_s"]
            if len(point["batches"]) != 3 or not 0 < rate < float("inf"):
                raise ValueError(f"invalid H2H C={c}")
            points[f"h2h_c{c}"] = {"median_aggregate_tok_s": rate}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"h2h_conc: {exc}")

    quality = run32_kl(tag, url, plan="run34",
                      scope="teacher-forced prefill; K30 M<=8 and GDN recurrent decode not exercised")
    if "error" in quality:
        problems.append(f"KL: {quality['error']}")
    return quality


def run34_lossless(cfg, name, port, server_log, details):
    startup = Path(server_log).read_text(errors="replace")
    light = cfg["tag"] == "L"
    if ("FI_GDN_REPLAY enabled:" not in startup or
            ("FI_GDN_FUSED enabled:" in startup) != light or
            ("FI_DFL_BODY=fp8 quantized" in startup) != light or
            ("FI_DFL_VOCAB active: base=65536" in startup) != light or
            "FI_WQ ready" in startup or "FI_WQ dispatched" in startup):
        raise ValueError("BF16 startup audit: GDN, light drafter, or K30 disagrees with recipe")

    ladder = cfg["wave"].split(",")
    summary = Path(RUN, f"{name}_wave.conc_summary.json")
    summary.unlink(missing_ok=True)
    Path(RUN, f"{name}_wave.conc.jsonl").unlink(missing_ok=True)
    rc = run27_public_benches(dict(cfg, tag=name), port)["wave"]
    if light:
        parity = details["parity"] = run29b_wave_parity("run34_L_ctrl", name, compare_c32=False)
        if parity["status"] != "PASS":
            details["problems"].append(f"C=1 token parity {parity['status']}")
    data = json.loads(summary.read_text())
    if rc or data["n_err"] or set(data["points"]) != set(ladder):
        raise ValueError(f"incomplete BF16 wave rc={rc}")
    for c in map(int, ladder):
        point = data["points"][str(c)]
        whole, steady = point["whole_wave_tok_s"], point["steady"]["decode_tokens_per_second"]
        if (point["n_err"] or point["completion_tokens"] != 8192 * c
                or not 0 < (whole or 0) < float("inf") or not 0 < (steady or 0) < float("inf")):
            raise ValueError(f"invalid BF16 wave C={c}")
        arm, refs = RUN34_BF16_REFERENCE[cfg["tag"]]
        details["points"][f"greedy_c{c}"] = dict(whole_tok_s=whole, steady_tok_s=steady, run29b_arm=arm,
                                                run29b_steady_tok_s=refs[c], ratio_vs_run29b=steady / refs[c])


def run34_mixed(name, port, points, problems):
    for c, ref in RUN34_MIXED_MTP3.items():
        Path(RUN, f"{name}_C{c}.conc_summary.json").unlink(missing_ok=True)
        rc, summary = mixed_conc_bench(name, port, c, 90, fixed_window=True, timeout=150)
        rate = summary.get("aggregate_output_tok_s")
        valid = (not rc and summary.get("concurrency") == c and summary.get("n_err") == 0
                 and summary.get("n_done") and 0 < (rate or 0) < float("inf"))
        points[f"mixed_c{c}"] = {key: summary.get(key) for key in (
            "aggregate_output_tok_s", "per_request_decode_tok_s_median", "ttft_median", "n_done", "n_err", "n_cut",
            "metrics",
        )}
        points[f"mixed_c{c}"].update(mtp3_tok_s=ref, ratio_vs_mtp3=rate / ref if valid else None)
        if not valid:
            problems.append(f"mixed C={c}: incomplete window rc={rc}")


def run34_arm(cfg, scrape, keys, *, minimum, maximum, reserve=0):
    global ARM_RESERVE_S
    tag, port = cfg["tag"], 8234
    name = f"run34_{tag}"
    missing = set(cfg["needs"]) - PATCHED
    usable = left() - RUN25_CLEANUP_MIN * 60
    if missing or usable < (minimum + reserve) * 60:
        return run34_result(tag, "SKIP", reason="required patches or time budget", missing=sorted(missing))
    ARM_RESERVE_S = max(reserve * 60, usable - maximum * 60)
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], parent=cfg.get("parent"), points=points, problems=problems)
    proc = slog = None
    try:
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port, cfg["start_s"],
                                  cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        if tag in ("D0", "D1", "D2"):
            details["audit"] = run32_audit(cfg, slog.name)
            log_run24_startup(name, slog.name)
        if tag == "D2":
            warm_rc, _ = mixed_conc_bench(f"{name}_warmup", port, 32, 10, fixed_window=True, timeout=45)
        else:
            warm_rc = sh(f"{run31_wave_command(port)} --conc 32 --temperature 0 --max-tokens 256 "
                         f"--tag {name}_warmup", timeout=120, check=False)
        log(f"RUN34 WARMUP {tag} rc={warm_rc}")
        if warm_rc:
            problems.append(f"warmup rc={warm_rc}")
        if tag == "D2":
            details["run18_reference"] = {"concurrency": 384, "aggregate_output_tok_s": 8072}
            run34_mixed(name, port, points, problems)
        elif tag in ("D0", "D1"):
            details["quality"] = run34_public(cfg, port, scrape, keys, points, problems)
        else:
            run34_lossless(cfg, name, port, slog.name, details)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run34_result(tag, "FAIL" if problems else "OK", **details)


def run34_gdn_gates(*, plan="run34", minimum=13):
    reserve = (RUN25_CLEANUP_MIN + minimum) * 60
    return run22_gate(
        ("patch_vllm_gdn_replay",), f"{plan}_gdn_replay", f"cd {FI} && {PY} test_gdn_replay_bits.py", 330,
        required=("PASS GDN replay Stage 0",), reserve_seconds=reserve,
    ) and run22_gate(
        (GDN_FUSED,), f"{plan}_gdn_fused", f"{PY} {FI}/test_gdn_fused_bits.py --gpu", 330,
        required=("PASS GPU GDN fused:",), reserve_seconds=reserve,
    )


def run34_execute(configs):
    global local_model
    d0, d1, ctrl, light = configs
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    cleanup = RUN25_CLEANUP_MIN
    log(f"RUN34 BUDGET {DEADLINE_S / 60:g} min including setup; {cleanup} min for cleanup")

    model = d0["model"]
    downloaded = False
    if left() >= (cleanup + 22) * 60:
        local_model = model
        downloaded = download_local_model(*d0["download"], model, timeout=min(720, left() - (cleanup + 17) * 60)) == 0
    run34_result("nvfp4_checkpoint", "OK" if downloaded else "SKIP")

    k30 = downloaded and left() >= (cleanup + 14) * 60 and run31_k30_prepare(d0, report=run34_result)
    d0_result = (run34_arm(d0, scrape, keys, minimum=13, maximum=20) if k30 else
                 run34_result("D0", "SKIP", reason="NVFP4 checkpoint, K30, or time budget unavailable"))
    # Run the bit gates only after D0. They gate D1 and L independently of K30.
    gated = left() > (cleanup + 13) * 60 and run34_gdn_gates()
    run34_result("gdn_gates", "OK" if gated else "SKIP", reason=None if gated else "GPU gate or time budget")
    if k30:
        d1["env"] = d1["env"] | d0["k30_env"]
    d1_result = (run34_arm(d1, scrape, keys, minimum=13, maximum=20) if k30 and gated else
                 run34_result("D1", "SKIP", reason="NVFP4 checkpoint, K30, GDN gates, or time budget unavailable"))

    scores = {}
    for cfg, result in ((d0, d0_result), (d1, d1_result)):
        if result["status"] == "OK":
            ratios = [result["points"][key]["ratio_vs_ninfer"] for key in RUN34_NINFER]
            scores[cfg["tag"]] = prod(ratios) ** (1 / len(ratios))
    parent = max(scores, key=scores.get, default=None)

    # Keep NVFP4 on disk for D2 where space allows. Free it and retry only if the
    # BF16 download preflight reports insufficient space.
    bf16_rc = None
    bf16_reserve = (cleanup + 28) * 60
    bf16_attempted = False
    missing = set(ctrl["needs"] + light["needs"]) - PATCHED
    try:
        if gated and not missing and left() >= bf16_reserve + 7 * 60:
            bf16_attempted = True
            bf16_rc = download_local_model(*ctrl["download"], MODEL, timeout=min(720, left() - bf16_reserve))
            if bf16_rc == 75 and local_model and left() >= bf16_reserve + 7 * 60:
                drop_local_model(local_model, diagnostics=False)
                local_model = None
                downloaded = False
                if left() >= bf16_reserve + 7 * 60:
                    bf16_rc = download_local_model(*ctrl["download"], MODEL,
                                                   timeout=min(720, left() - bf16_reserve))
        run34_result("bf16_checkpoint", "OK" if bf16_rc == 0 else "SKIP", rc=bf16_rc,
                     missing=sorted(missing))
        if bf16_rc == 0:
            ref = run34_arm(ctrl, scrape, keys, minimum=12, maximum=14, reserve=15)
        else:
            ref = run34_result("L_ctrl", "SKIP", reason="BF16 checkpoint, GDN gates, or time budget unavailable")
        if ref["status"] == "OK":
            run34_arm(light, scrape, keys, minimum=14, maximum=16)
        else:
            run34_result("L", "SKIP", reason="valid BF16 C=1 control unavailable")
    finally:
        if bf16_attempted and bf16_rc != 75:
            drop_local_model(MODEL, diagnostics=False)

    if parent and not downloaded and left() >= (cleanup + 16) * 60:
        local_model = model
        downloaded = download_local_model(*d0["download"], model,
                                          timeout=min(720, left() - (cleanup + 10) * 60)) == 0
        run34_result("nvfp4_reload", "OK" if downloaded else "SKIP")
    if parent and downloaded:
        winner = d0 if parent == "D0" else d1
        mixed = dict(winner, tag="D2", parent=parent, maxlen="1088", seqs=512, mbt=8192)
        run34_arm(mixed, scrape, keys, minimum=10, maximum=13)
    else:
        run34_result("D2", "SKIP", parent=parent, reason="valid D0/D1 parent or NVFP4 checkpoint unavailable")
    log("RUN34 BEST " + json.dumps(dict(arm=parent, scores=scores,
                                        criterion="geomean of eight steady JSONL ratios vs NInfer"), sort_keys=True))


def run35_result(tag, status, **details):
    log(f"RUN35 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run35_width(cfg, cutoff):
    # Pin both endpoints to isolate the cumulative cutoff from threshold adaptation.
    return dict(cfg, cutoff=cutoff, env=dict(cfg["env"], FI_DFL_WIDTH="conf",
                FI_DFL_CONF_BASE=str(cutoff), FI_DFL_CONF_LOW=str(cutoff),
                FI_DFL_CONF_MIN_PROB="0", FI_DFL_CONF_MIN_MARGIN="0"))


def run35_configs(target, spec):
    d0, _, ctrl, _ = run34_configs(target, spec)
    # The run34 light BF16 drafter failed C=1 parity. Use the run29b fused twin
    # with the same proposer as its validated BF16 control.
    lossless = dict(ctrl, tag="L", recipe="run29b g_bf16_fused",
                    env=dict(ctrl["env"], FI_GDN_FUSED="1"), needs=[*ctrl["needs"], GDN_FUSED])
    return d0, ctrl, lossless


def run35_struct_parity(ref, name):
    def read_struct(arm):
        with Path(RUN, f"{arm}.basalt.jsonl").open() as stream:
            rows = [row for line in stream if (row := json.loads(line))["id"] == "struct"]
        if ([(row["seed"], row["pass_number"]) for row in rows] != [(0, 1), (0, 2)]
                or any(row["error"] or not row["prompt_token_ids"] or not row["token_ids"]
                       or len(row["token_ids"]) != row["completion_tokens"] for row in rows)):
            raise ValueError(f"{arm}: incomplete struct token streams")
        return rows

    def first_diff(a, b):
        index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        return min(len(a), len(b)) if index is None and len(a) != len(b) else index

    try:
        reference = read_struct(ref)
        # Run32 D and run34 D0 (same recipe) split at JSONL token 82, so report the
        # reference's own pass-1 vs pass-2 split as the noise floor for a FAIL. Information only.
        noise = dict(reference_pass1_vs_pass2_first_mismatch=first_diff(*(row["token_ids"] for row in reference)))
        for control, candidate in zip(reference, read_struct(name)):
            if control["prompt_token_ids"] != candidate["prompt_token_ids"]:
                raise ValueError("struct prompt token IDs differ")
            expected, actual = control["token_ids"], candidate["token_ids"]
            mismatch = first_diff(expected, actual)
            if mismatch is not None:
                return dict(status="FAIL", pass_number=candidate["pass_number"], first_mismatch_token_index=mismatch,
                            reference_tokens=len(expected), candidate_tokens=len(actual), **noise)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(status="UNAVAILABLE", error=str(exc))
    return dict(status="PASS", passes=2, **noise)


def run35_parity(ref, name):
    struct = run35_struct_parity(ref, name)
    wave = run29b_wave_parity(ref, name, compare_c32=False, wave_suffix="_greedy_c1")
    status = "PASS" if struct["status"] == wave["status"] == "PASS" else "FAIL"
    result = dict(status=status, reference=ref, struct=struct, greedy_c1=wave)
    log(f"RUN35 PARITY {status} {name} {json.dumps(result, sort_keys=True)}")
    return result


def run35_arm(cfg, scrape, keys, *, minimum, maximum, reserve=0):
    global ARM_RESERVE_S
    tag, port = cfg["tag"], 8234
    name = f"run35_{tag}"
    missing = set(cfg["needs"]) - PATCHED
    usable = left() - RUN25_CLEANUP_MIN * 60
    if missing or usable < (minimum + reserve) * 60:
        return run35_result(tag, "SKIP", reason="required patches or time budget", missing=sorted(missing))
    ARM_RESERVE_S = max(reserve * 60, usable - maximum * 60)
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], cutoff=cfg.get("cutoff"), points=points, problems=problems)
    proc = slog = None
    try:
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port, cfg["start_s"],
                                  cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        ladder = (1, 8) if tag.startswith("W") else (1,)
        for c in reversed(ladder):
            rc = sh(f"{run31_wave_command(port)} --conc {c} --temperature 0 --max-tokens 256 "
                    f"--tag {name}_warmup_c{c}", timeout=90, check=False)
            log(f"RUN35 WARMUP {tag} C={c} rc={rc}")
            if rc:
                problems.append(f"C={c} warmup rc={rc}")

        if tag == "D0" or tag.startswith("W"):
            details["audit"] = run32_audit(cfg, slog.name)
        else:
            startup = Path(slog.name).read_text(errors="replace")
            if ("FI_GDN_REPLAY enabled:" not in startup
                    or ("FI_GDN_FUSED enabled:" in startup) != (tag != "L_ctrl")
                    or "FI_DFL_WIDTH captured target graphs" not in startup
                    or any(marker in startup for marker in ("FI_DFL_BODY=fp8 quantized", "FI_DFL_VOCAB active:",
                                                            "FI_WQ ready", "FI_WQ dispatched"))):
                raise ValueError("BF16 startup audit: GDN, width, drafter, or K30 disagrees with recipe")

        for ext in ("basalt.jsonl", "basalt_summary.json"):
            Path(RUN, f"{name}.{ext}").unlink(missing_ok=True)
        rc = sh(f"cd {FI} && {PY} basaltbench.py --url http://127.0.0.1:{port} --model qwen4 "
                f"--fixture fixtures/basalt_bench.json --out {RUN} --tag {name}", timeout=240, check=False)
        path = Path(RUN, f"{name}.basalt_summary.json")
        if path.is_file():
            basalt = points["basalt"] = json.loads(path.read_text())
            if any(row["spec"] is None for row in basalt["fixtures"].values()):
                problems.append("Basalt speculative counters unavailable")
        if rc or not points.get("basalt", {}).get("valid"):
            problems.append(f"incomplete Basalt benchmark rc={rc}")

        for c in ladder:
            try:
                wave = points[f"greedy_c{c}"] = run32_wave(tag, port, "greedy", c, 0, scrape, keys, plan="run35")
                if not wave["valid"]:
                    problems.append(f"invalid JSONL wave C={c}")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"JSONL wave C={c}: {exc}")

        if cfg.get("cutoff") is not None:
            server_log = Path(slog.name).read_text(errors="replace")
            stats = re.findall(r"FI_DFL_WIDTH stats mode=conf .*", server_log)
            if stats:
                details["confidence_first_stats"] = stats[0]
                details["confidence_last_stats"] = stats[-1]
            else:
                problems.append("confidence width stats unavailable")
        if ref := cfg.get("parity_ref"):
            parity = details["parity"] = run35_parity(f"run35_{ref}", name)
            if parity["status"] != "PASS":
                problems.append("C=1 greedy parity FAIL")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run35_result(tag, "FAIL" if problems else "OK", **details)


def run35_execute(configs):
    global local_model
    d0, ctrl, lossless = configs
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    cleanup = RUN25_CLEANUP_MIN
    bf16_reserve = 33  # Checkpoint download plus two BF16 starts and benchmarks.
    log(f"RUN35 BUDGET {DEADLINE_S / 60:g} min including setup; {cleanup} min for cleanup; "
        f"width sweep reserves {bf16_reserve} min for BF16")

    downloaded = False
    if left() >= (cleanup + 20) * 60:
        local_model = d0["model"]
        downloaded = download_local_model(*d0["download"], local_model,
                                          timeout=min(720, left() - (cleanup + 12) * 60)) == 0
    run35_result("nvfp4_checkpoint", "OK" if downloaded else "SKIP")
    k30 = downloaded and left() >= (cleanup + 12) * 60 and run31_k30_prepare(d0, report=run35_result)
    control = (run35_arm(d0, scrape, keys, minimum=9, maximum=14) if k30 else
               run35_result("D0", "SKIP", reason="NVFP4 checkpoint, K30, or time budget unavailable"))

    def greedy_rates(result):
        points = result["points"]
        return dict(struct_tok_s=points["basalt"]["fixtures"]["struct"]["decode_tok_s"],
                    jsonl_c1_tok_s=points["greedy_c1"]["steady_tok_s"])

    # Conf lost to auto in run16 (-5%) and run17 (-12%), so a W arm must also beat
    # D0 (auto width) on both greedy rates before its cutoff is carried to BF16.
    baseline = greedy_rates(control) if control["status"] == "OK" else None
    scores = {}
    # 14 Dec: D0 is not run-to-run token-identical (run32 D vs run34 D0 split at token 82 on the same prompt), so a strict
    # parity gate against D0 cannot pass; the width sweep is off unless FI_RUN35_WIDTH=1 (saves ~13 GPU-minutes).
    sweep = (("W1", 0.15), ("W2", 0.25), ("W3", 0.35)) if os.environ.get("FI_RUN35_WIDTH") == "1" else ()
    for tag, cutoff in (("W1", 0.15), ("W2", 0.25), ("W3", 0.35)):
        if not sweep:
            run35_result(tag, "SKIP", cutoff=cutoff, reason="width sweep off (FI_RUN35_WIDTH!=1)")
            continue
        if control["status"] != "OK":
            run35_result(tag, "SKIP", cutoff=cutoff, reason="valid D0 control unavailable")
            continue
        cfg = run35_width(dict(d0, tag=tag, parity_ref="D0"), cutoff)
        result = run35_arm(cfg, scrape, keys, minimum=9, maximum=13, reserve=bf16_reserve)
        if result["status"] == "OK" and result["parity"]["status"] == "PASS":
            scores[tag] = dict(cutoff=cutoff, **greedy_rates(result))
    eligible = [tag for tag in scores if all(scores[tag][key] > baseline[key] for key in baseline)]
    winner = max(eligible, key=lambda tag: (scores[tag]["struct_tok_s"], scores[tag]["jsonl_c1_tok_s"]), default=None)
    log("RUN35 BEST " + json.dumps(dict(arm=winner, scores=scores, d0=baseline, beat_d0=eligible,
                                        criterion="parity PASS and faster than D0 on both greedy struct decode tok/s "
                                        "and greedy JSONL C=1 steady tok/s; rank by struct, then JSONL C=1; "
                                        "ties favor sweep order"), sort_keys=True))

    # The NVFP4 arms are finished. Free disk before the BF16 download.
    if local_model:
        drop_local_model(local_model, diagnostics=False)
        local_model = None
    gates = left() >= (cleanup + bf16_reserve) * 60 and run34_gdn_gates(plan="run35", minimum=bf16_reserve)
    run35_result("gdn_gates", "OK" if gates else "SKIP", reason=None if gates else "GPU gate or time budget")
    bf16 = False
    if gates and left() >= (cleanup + 29) * 60:
        local_model = ctrl["model"]
        rc = download_local_model(*ctrl["download"], local_model, timeout=min(720, left() - (cleanup + 24) * 60))
        bf16 = rc == 0
        if rc == 75:
            local_model = None  # Disk preflight rejected the download before writing files.
    run35_result("bf16_checkpoint", "OK" if bf16 else "SKIP")
    ref = (run35_arm(ctrl, scrape, keys, minimum=11, maximum=14, reserve=12) if bf16 else
           run35_result("L_ctrl", "SKIP", reason="BF16 checkpoint, GDN gates, or time budget unavailable"))
    lossless = dict(lossless, parity_ref="L_ctrl")
    if ref["status"] != "OK":
        run35_result("L", "SKIP", reason="valid BF16 C=1 control unavailable", width_winner=winner)
        return
    # The run29b-proven L is the job's primary BF16 measurement, so it runs first.
    run35_arm(lossless, scrape, keys, minimum=11, maximum=15)
    if winner:
        candidate = run35_width(dict(lossless, tag="L-W", recipe=f"{lossless['recipe']} + {winner}"),
                                scores[winner]["cutoff"])
        run35_arm(candidate, scrape, keys, minimum=11, maximum=15)
    else:
        run35_result("L-W", "SKIP", reason="no W arm passed parity and beat D0")


def run36_report(tag, status, *, kind="RESULT", **details):
    log(f"RUN36 {kind} {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run36_kernel_gates():
    traces = " ".join(f"{FI}/routes/{name}" for name in RUN33_TRACES)
    commands = {
        "MOEALIGN": (f"{PY} test_moe_align1cta_output.py --trace {traces} && "
                     f"{PY} test_moe_align1cta.py", 360),
        "CTXKV": (f"{PY} test_dflash_ctxkv.py", 240),
        "HC": (f"{PY} test_hc_triton120.py", 240),
    }
    gates = {}
    for name, (command, timeout) in commands.items():
        _, patch = RUN36_PATCHES[name]
        archive = f"run36_{name.lower()}_gate"
        if patch not in PATCHED or left() <= (RUN25_CLEANUP_MIN + 25) * 60:
            status = run36_report(name, "SKIP", kind="GATE", reason="overlay or gate budget unavailable")
        else:
            rc, _ = run22_gate_log(archive, f"cd {FI} && {command}", timeout,
                                   reserve_seconds=(RUN25_CLEANUP_MIN + 25) * 60)
            status = run36_report(name, "PASS" if rc == 0 else "FAIL", kind="GATE", rc=rc, log=f"{archive}.log")
        gates[name] = status["status"] == "PASS"
    return gates


def run36_config(base, tag, *patches, force_flashinfer=False, **settings):
    env = dict(base["env"])
    needs = list(base["needs"])
    for name, (flag, patch) in RUN36_PATCHES.items():
        env[flag] = "1" if name in patches else "0"
        if name in patches:
            needs.append(patch)
    spec = dict(base["spec"])
    if force_flashinfer:
        spec["attention_backend"] = "FLASHINFER"
    return dict(base, tag=tag, env=env, needs=needs, spec=spec, overlays=patches,
                flashinfer=force_flashinfer or "CTXKV" in patches, **settings)


def run36_drafter_audit(startup, ctxkv=False):
    # The target uses other attention modules too. Match the five draft layers
    # in the backend table, with the row's backend column immediately before them.
    row = re.search(r"\bFLASHINFER \[kv_cache=(?:fp8(?:_e4m3)?|auto|bf16|bfloat16)\]\s*\|\s*"
                    r"model\.layers\.\[0-4\]\.self_attn\.attn(?:\s|$)", startup)
    checks = {
        "drafter_flashinfer": bool(row),
        "blnhc": "Using BLNHC KV cache layout" in startup,
        "full_graph": "Capturing dflash2 CUDA graphs (FULL)" in startup,
        "draft_eager": "running the draft eagerly" in startup.lower(),
        "flashinfer_disabled": "FlashInfer kernels are disabled" in startup,
    }
    ok = checks["drafter_flashinfer"] and checks["blnhc"] and checks["full_graph"]
    ok = ok and not checks["draft_eager"] and not checks["flashinfer_disabled"]
    if ctxkv:
        # The backend switch alone does not prove the fused QK-norm/RoPE/KV insert is live.
        fused = re.findall(r"FI_DFL_CTXKV fused qknorm_rope_kv_insert layers=(\d+)/(\d+) context_writer=(\w+)",
                           startup)
        checks["ctxkv_layers"] = [f"{a}/{b}" for a, b, _ in fused]
        checks["ctxkv_context_writer"] = any(writer == "True" for _, _, writer in fused)
        ok = ok and bool(fused) and all(a == b and int(b) > 0 for a, b, _ in fused)
    if not ok:
        raise ValueError(f"FlashInfer drafter audit failed: {checks}")
    return checks


def run36_basalt(name, port, *, struct_only):
    for ext in ("basalt.jsonl", "basalt_summary.json"):
        Path(RUN, f"{name}.{ext}").unlink(missing_ok=True)
    select = "--struct-only" if struct_only else "--seed-zero"
    rc = sh(f"cd {FI} && {PY} basaltbench.py --url http://127.0.0.1:{port} --model qwen4 "
            f"--fixture fixtures/basalt_bench.json --out {RUN} --tag {name} {select}", timeout=150, check=False)
    result = json.loads(Path(RUN, f"{name}.basalt_summary.json").read_text())
    expected = {"struct"} if struct_only else {"conv", "struct", "prose"}
    if (rc or not result["valid"] or set(result["fixtures"]) != expected or result["n_requests"] != 2 * len(expected)
            or result["primary_seed"] != 0 or result["reported_pass"] != 2
            or any(not 0 < (row["decode_tok_s"] or 0) < float("inf") for row in result["fixtures"].values())):
        raise ValueError(f"incomplete Basalt benchmark rc={rc}")
    return result


def run36_arm(cfg, scrape, keys, *, reserve=0):
    global ARM_RESERVE_S
    tag, port = cfg["tag"], 8236
    name = f"run36_{tag}"
    smoke, lossless = cfg.get("smoke", False), cfg.get("lossless", False)
    quality, basalt = cfg.get("quality", False), cfg.get("basalt", False)
    minimum, maximum = ((4, 6) if smoke else (7, 11) if lossless else
                        (8, 12) if quality else (7, 10) if basalt else (5, 8))
    kind = "GATE" if smoke else "RESULT"
    usable = left() - RUN25_CLEANUP_MIN * 60
    if missing := sorted(set(cfg["needs"]) - PATCHED):
        return run36_report(tag, "SKIP", kind=kind, reason="required overlays unavailable", missing=missing)
    if usable < (minimum + reserve) * 60:
        return run36_report(tag, "SKIP", kind=kind, reason="time budget")
    # Keep shutdown outside the server/benchmark allowance and protect later arms.
    ARM_RESERVE_S = max(reserve * 60, usable - maximum * 60) + 30
    proc = slog = None
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], overlays=cfg["overlays"], draft_config_backend=cfg["spec"]["attention_backend"],
                   points=points, problems=problems)
    stage_errors = (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError)
    try:
        # BF16 starts took 395-425 s in run29b/run34; 480 s left too little margin for the first (cold) start.
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port,
                                  min(cfg["start_s"], 540 if lossless else 360),
                                  cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        if cfg["flashinfer"]:
            details["drafter"] = run36_drafter_audit(Path(slog.name).read_text(errors="replace"),
                                                     ctxkv="CTXKV" in cfg["overlays"])
        if not smoke:
            ladder = (1,) if lossless else RUN36_LADDER
            for c in reversed(ladder):
                rc = sh(f"{run31_wave_command(port)} --conc {c} --temperature 0 --max-tokens 256 "
                        f"--tag {name}_warmup_c{c}", timeout=60, check=False)
                log(f"RUN36 WARMUP {tag} C={c} rc={rc}")
                if rc:
                    raise ValueError(f"C={c} warmup rc={rc}")

            if lossless:
                startup = Path(slog.name).read_text(errors="replace")
                if ("FI_GDN_REPLAY enabled:" not in startup
                        or ("FI_GDN_FUSED enabled:" in startup) != (tag != "L_ctrl")
                        or "FI_DFL_WIDTH captured target graphs" not in startup
                        or any(marker in startup for marker in ("FI_DFL_BODY=fp8 quantized", "FI_DFL_VOCAB active:",
                                                                "FI_WQ ready", "FI_WQ dispatched"))):
                    raise ValueError("BF16 startup audit: GDN, width, drafter, or K30 disagrees with recipe")
            else:
                details["audit"] = run32_audit(cfg, slog.name)

            for c in ladder:
                if left() - ARM_RESERVE_S - RUN25_CLEANUP_MIN * 60 <= 25:
                    problems.append(f"time budget before JSONL wave C={c}")
                    break
                try:
                    wave = points[f"greedy_c{c}"] = run32_wave(tag, port, "greedy", c, 0, scrape, keys, plan="run36")
                    if not wave["valid"]:
                        problems.append(f"invalid JSONL wave C={c}")
                except stage_errors as exc:
                    problems.append(f"JSONL wave C={c}: {exc}")
            if basalt:
                try:
                    points["basalt"] = run36_basalt(name, port, struct_only=lossless)
                except stage_errors as exc:
                    problems.append(f"Basalt: {exc}")
            if quality:
                result = details["quality"] = run32_kl(
                    tag, f"http://127.0.0.1:{port}", plan="run36",
                    scope="teacher-forced prefill vs run25 BF16, with separate free-run decode checks")
                if "error" in result:
                    problems.append(f"KL: {result['error']}")
            if lossless and tag != "L_ctrl":
                struct = run35_struct_parity("run36_L_ctrl", name)
                wave = run29b_wave_parity("run36_L_ctrl", name, compare_c32=False, wave_suffix="_greedy_c1")
                details["parity"] = dict(struct=struct, greedy_c1=wave)
                if struct["status"] != "PASS" or wave["status"] != "PASS":
                    problems.append("strict greedy token parity failed")
    except stage_errors as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run36_report(tag, "FAIL" if problems else "PASS" if smoke else "OK", kind=kind, **details)


def run36_rates(result):
    rates = {}
    for name, point in result.get("points", {}).items():
        if name == "basalt":
            rates.update({f"basalt_{fixture}": row["decode_tok_s"] for fixture, row in point["fixtures"].items()})
        elif point["valid"]:
            rates[name] = point["steady_tok_s"]
    return rates


def run36_compare(results):
    before, after = (run36_rates(results[tag]) for tag in ("D0", "D0_end"))
    baseline = {}
    for name in before.keys() & after.keys():
        mean = (before[name] + after[name]) / 2
        spread = abs(before[name] - after[name])
        baseline[name] = dict(first=before[name], last=after[name], mean=mean, spread_pct=100 * spread / mean)
    paired = run36_rates(results["D0+FLASHINFER"])
    all_scores = {}
    for tag, result in results.items():
        rates = run36_rates(result)
        scores = {}
        for name, rate in rates.items():
            score = {}
            if name in baseline:
                ref = baseline[name]
                delta = rate - ref["mean"]
                spread = abs(ref["last"] - ref["first"])
                score.update(pct_vs_d0_mean=100 * delta / ref["mean"],
                             noise_flag="WITHIN-NOISE" if 0 < delta <= spread else None)
            if tag == "D0+CTXKV" and name in paired:
                score["pct_vs_flashinfer_control"] = 100 * (rate / paired[name] - 1)
            if score:
                scores[name] = score
        all_scores[tag] = run36_report(f"{tag}_comparison", "OK" if scores else "UNAVAILABLE",
                                       arm_status=result["status"], metrics=scores)
    run36_report("D0_drift", "OK" if len(baseline) == 6 else "INCOMPLETE", metrics=baseline)
    Path(RUN, "run36_comparison.json").write_text(json.dumps(dict(baseline=baseline, arms=all_scores),
                                                            indent=2, sort_keys=True) + "\n")


def run36_bf16(ctrl, lossless, gates, scrape, keys):
    global local_model
    tag = "L+MOEALIGN+CTXKV"
    combo = gates["MOEALIGN"] and gates["CTXKV"]
    reserve = 33 if combo else 25
    ready = left() >= (RUN25_CLEANUP_MIN + reserve + 6) * 60
    if ready:
        ready = run34_gdn_gates(plan="run36", minimum=reserve)
        run36_report("BF16_GDN", "PASS" if ready else "FAIL", kind="GATE")
    else:
        run36_report("BF16_GDN", "SKIP", kind="GATE", reason="time budget")
    if ready:
        local_model = ctrl["model"]
        rc = download_local_model(*ctrl["download"], local_model,
                                  timeout=min(720, left() - (RUN25_CLEANUP_MIN + (21 if combo else 14)) * 60))
        ready = rc == 0
        if rc == 75:
            local_model = None
        run36_report("bf16_checkpoint", "OK" if ready else "FAIL", rc=rc)
    else:
        run36_report("bf16_checkpoint", "SKIP", reason="GDN gates or time budget")
    for base in (ctrl, lossless):
        cfg = run36_config(base, base["tag"], lossless=True, basalt=True)
        hold = (7 if combo else 0) + (7 if base["tag"] == "L_ctrl" else 0)
        result = (run36_arm(cfg, scrape, keys, reserve=hold) if ready else
                  run36_report(cfg["tag"], "SKIP", reason="BF16 checkpoint or valid L_ctrl unavailable"))
        if base["tag"] == "L_ctrl":
            ready = result["status"] == "OK"
    if combo and ready:
        run36_arm(run36_config(lossless, tag, "MOEALIGN", "CTXKV", lossless=True, basalt=True), scrape, keys)
    else:
        run36_report(tag, "SKIP", reason="MoE/ctxkv gate or valid L_ctrl unavailable")


def run36_execute(configs):
    global local_model
    d0, ctrl, lossless = configs
    gates = run36_kernel_gates()
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    log(f"RUN36 BUDGET {DEADLINE_S / 60:g} min including setup and cleanup; BF16 follows both D0 measurements")
    usable = left() - RUN25_CLEANUP_MIN * 60
    downloaded = False
    if usable >= 26 * 60:
        local_model = d0["model"]
        rc = download_local_model(*d0["download"], local_model, timeout=min(720, usable - 21 * 60))
        downloaded = rc == 0
        if rc == 75:
            local_model = None
    run36_report("nvfp4_checkpoint", "OK" if downloaded else "SKIP", reason=None if downloaded else "download or budget")
    prepared = downloaded and run31_k30_prepare(d0, report=run36_report)

    if gates["CTXKV"] and prepared:
        smoke = run36_config(d0, "ctxkv_engine", "CTXKV", smoke=True)
        result = run36_arm(smoke, scrape, keys, reserve=2 * RUN36_D0_END_MIN)
        gates["CTXKV"] = result["status"] == "PASS"
    else:
        gates["CTXKV"] = False
        run36_report("ctxkv_engine", "SKIP", kind="GATE", reason="ctxkv kernel gate or D0 preparation")

    enabled = tuple(name for name in RUN36_PATCHES if gates[name])
    matrix = (
        (run36_config(d0, "D0", basalt=True), True),
        (run36_config(d0, "D0+HC", "HC", quality=True), gates["HC"]),
        (run36_config(d0, "D0+MOEALIGN", "MOEALIGN"), gates["MOEALIGN"]),
        (run36_config(d0, "D0+CTXKV", "CTXKV", force_flashinfer=True), gates["CTXKV"]),
        (run36_config(d0, "D0+FLASHINFER", force_flashinfer=True), gates["CTXKV"]),
        (run36_config(d0, "D0+ALL", *enabled, basalt=True, quality=True), bool(enabled)),
        (run36_config(d0, "D0_end", basalt=True), True),
    )
    results = {}
    for cfg, eligible in matrix:
        tag = cfg["tag"]
        if prepared and eligible:
            reserve = 0 if tag == "D0_end" else RUN36_D0_END_MIN
            if tag == "D0+CTXKV":
                reserve += 5  # Preserve the matched FlashInfer control start.
            results[tag] = run36_arm(cfg, scrape, keys, reserve=reserve)
        else:
            reason = "D0 preparation unavailable" if not prepared else "required gate failed or skipped"
            results[tag] = run36_report(tag, "SKIP", reason=reason)
    run36_compare(results)
    if local_model:
        drop_local_model(local_model, diagnostics=False)
        local_model = None
    run36_bf16(ctrl, lossless, gates, scrape, keys)


def run37_report(tag, status, *, kind="RESULT", **details):
    log(f"RUN37 {kind} {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run37_rowmask_gate(output):
    parity = re.findall(r"^(stock align|ALIGN1CTA): torch\.(int32|int64) replay parity passed: "
                        r"bitwise=([1-9]\d*) .* numeric=([1-9]\d*) masked relL2 median=([\de.+-]+) "
                        r"max=[\de.+-]+; D0 draft-route relL2 median=([\de.+-]+)", output, re.M)
    # Measured servers keep FI_MOE_ALIGN1CTA=0, so only the stock-align cases gate A3. The script
    # finishes both stock dtypes before its ALIGN1CTA section, whose lines are recorded as information only.
    stock = [(align, dtype) for align, dtype, *_ in parity if align == "stock align"]
    if len(stock) != 2 or set(stock) != {("stock align", "int32"), ("stock align", "int64")}:
        raise ValueError("missing rowmask replay parity cases")
    ratios = {}
    for align, dtype, _, _, masked, d0 in parity:
        masked, d0 = float(masked), float(d0)
        if align == "stock align" and not 0 <= masked <= 3 * d0 < float("inf"):
            raise ValueError(f"{dtype} masked relL2 exceeds 3x the D0 draft-route median")
        ratios[f"{align} {dtype}"] = dict(masked=masked, d0=d0)
    points = re.findall(r"^stock align pool36: kept=([348])/8 .* saved=(-?\d+\.\d+) us/layer$",
                        output, re.M)
    savings = {int(rows): float(saved) for rows, saved in points}
    if len(points) != 3 or set(savings) != {3, 4, 8}:
        raise ValueError("missing stock-align pool36 timing cases")
    if min(savings[3], savings[4]) < 8 or savings[8] < -3:
        raise ValueError(f"rowmask timing gate failed, us/layer saved={savings}")
    return dict(saved_us_per_layer=savings, median_rel_l2=ratios)


def run37_overlap_gate(output):
    passes = re.findall(r"^PASS GPU GDN overlap C=(\d+) prefix=(True|False) graph=(True|False) "
                        r"\(\d+ rounds\)$", output, re.M)
    expected = {(str(c), prefix, graph) for c in (1, 8, 32)
                for prefix in ("True", "False") for graph in ("True", "False")}
    if len(passes) != 12 or set(passes) != expected:
        raise ValueError(f"GDN overlap gate requires 12 distinct PASS cases, got {len(set(passes) & expected)}")
    return dict(pass_lines=len(passes))


def run37_gates():
    gates = {}
    for tag, needs, script, timeout, validate in (
        ("rowmask", ("adapt", "rowmask", "align"), "test_moe_rowmask.py", 360, run37_rowmask_gate),
        ("overlap", ("overlap",), "test_gdn_overlap_bits.py", 600, run37_overlap_gate),
    ):
        required = {RUN37_PATCHES[name] for name in needs}
        if tag == "overlap":
            required.add(GDN_FUSED)
        name = f"run37_{tag}_gate"
        reserve = (RUN25_CLEANUP_MIN + 15) * 60
        if required - PATCHED or left() <= reserve:
            result = run37_report(tag, "SKIP", kind="GATE", reason="required overlays or time budget",
                                  missing=sorted(required - PATCHED))
        else:
            rc, output = run22_gate_log(name, f"cd {FI} && {PY} {script}", timeout, reserve_seconds=reserve)
            try:
                if rc and tag != "rowmask":
                    raise ValueError(f"gate exited rc={rc}")
                details = validate(output)
                if rc:  # Only the ALIGN1CTA section can fail after both stock-align parity lines are printed.
                    details["align1cta_section"] = f"failed rc={rc}; information only, unused by A3"
                result = run37_report(tag, "PASS", kind="GATE", log=f"{name}.log", **details)
            except ValueError as exc:
                result = run37_report(tag, "FAIL", kind="GATE", log=f"{name}.log", reason=str(exc))
        gates[tag] = result["status"] == "PASS"
    return gates


def run37_configs(d0, ctrl, lossless):
    adapt, rowmask, overlap = (RUN37_PATCHES[key] for key in ("adapt", "rowmask", "overlap"))
    a1 = dict(d0, env=dict(d0["env"], FI_DFL_ADAPT="1", FI_DFL_ADAPT_T="0.25"),
              needs=[*d0["needs"], adapt], recipe=f"{d0['recipe']} + ADAPT")
    a3 = dict(a1, env=dict(a1["env"], FI_MOE_ROWMASK="1"), needs=[*a1["needs"], rowmask],
              recipe=f"{a1['recipe']} + ROWMASK")
    c1 = dict(d0, env=dict(d0["env"], FI_DFL_WIDTH_MS=RUN37_WIDTH_MS, FI_DFL_WIDTH_FLOOR="calib"),
              recipe=f"{d0['recipe']} + calibrated width cost table")
    ov = dict(lossless, env=dict(lossless["env"], FI_GDN_OVERLAP="1"), needs=[*lossless["needs"], overlap],
              recipe=f"{lossless['recipe']} + overlap")
    return {tag: dict(cfg, tag=tag) for tag, cfg in zip(
        ("A0", "A1", "A3", "C1", "L_ctrl", "L", "L+OV"), (d0, a1, a3, c1, ctrl, lossless, ov))}


def run37_audit(cfg, server_log):
    startup = Path(server_log).read_text(errors="replace")
    for flag, marker in (("FI_DFL_ADAPT", "FI_DFL_ADAPT stats"), ("FI_MOE_ROWMASK", "FI_MOE_ROWMASK active"),
                         ("FI_GDN_OVERLAP", "FI_GDN_OVERLAP enabled")):
        if (marker in startup) != (cfg["env"].get(flag) == "1"):
            raise ValueError(f"{marker} disagrees with recipe")
    if "FI_GDN_OVERLAP disabled" in startup:
        raise ValueError("FI_GDN_OVERLAP disabled")
    if not cfg["tag"].startswith("L"):
        return run32_audit(cfg, server_log)
    if ("FI_GDN_REPLAY enabled:" not in startup
            or ("FI_GDN_FUSED enabled:" in startup) != (cfg["env"]["FI_GDN_FUSED"] == "1")
            or "FI_DFL_WIDTH captured target graphs" not in startup
            or any(marker in startup for marker in ("FI_DFL_BODY=fp8 quantized", "FI_DFL_VOCAB active:",
                                                    "FI_WQ ready", "FI_WQ dispatched"))):
        raise ValueError("BF16 startup audit: GDN, width, drafter, or K30 disagrees with recipe")
    return dict(overlap=cfg["env"].get("FI_GDN_OVERLAP") == "1")


def run37_basalt(name, port, *, sampled_only=False):
    for ext in ("basalt.jsonl", "basalt_summary.json"):
        Path(RUN, f"{name}.{ext}").unlink(missing_ok=True)
    selection = " --sampled-only" if sampled_only else ""
    fixtures = {"conv", "prose"} if sampled_only else {"conv", "prose", "struct"}
    rc = sh(f"cd {FI} && {PY} basaltbench.py --url http://127.0.0.1:{port} --model qwen4 "
            f"--fixture fixtures/basalt_bench.json --out {RUN} --tag {name}{selection}", timeout=240, check=False)
    result = json.loads(Path(RUN, f"{name}.basalt_summary.json").read_text())
    if (rc or not result["valid"] or result["n_requests"] != (12 if sampled_only else 14) or result["reported_pass"] != 2
            or result["primary_seed"] != 0 or set(result["fixtures"]) != fixtures):
        raise ValueError(f"incomplete Basalt benchmark rc={rc}")
    for fixture in result["fixtures"].values():
        if not fixture["spec"] or not 0 < fixture["decode_tok_s"] < float("inf"):
            raise ValueError("Basalt missing speculative counters or decode timing")
        fixture["ms_per_round"] = 1000 * fixture["decode_s"] / fixture["spec"]["spec_steps"]
    for fixture in ("conv", "prose"):
        spread = result["seed_spread"][fixture]
        if (set(spread["by_seed"]) != {"0", "1", "2"} or not 0 < spread["mean"] < float("inf")
                or not 0 <= spread["stdev"] < float("inf")):
            raise ValueError(f"Basalt {fixture} missing pass-2 seed rates")
    sampled_rounds = {"conv": {}, "prose": {}}
    with Path(RUN, f"{name}.basalt.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["pass_number"] == 2 and row["id"] in sampled_rounds:
                if not row["spec"] or not 0 < row["decode_s"] < float("inf"):
                    raise ValueError(f"Basalt {row['id']} seed {row['seed']} missing decode or round timing")
                sampled_rounds[row["id"]][str(row["seed"])] = 1000 * row["decode_s"] / row["spec"]["spec_steps"]
    for fixture, by_seed in sampled_rounds.items():
        if set(by_seed) != {"0", "1", "2"}:
            raise ValueError(f"Basalt {fixture} missing pass-2 round timings")
        result["seed_spread"][fixture].update(ms_per_round_by_seed=by_seed, mean_ms_per_round=mean(by_seed.values()))
    return result


def run37_arm(cfg, attempt, scrape, keys, *, reserve):
    global ARM_RESERVE_S
    tag, port = cfg["tag"], 8237
    name = f"run37_{tag}_{attempt}"
    label = f"{tag}_{attempt}"
    bf16 = tag.startswith("L")
    ladder = (1, 8, 32) if bf16 or (attempt == 1 and tag in ("A0", "A3")) else (1, 8)
    minimum, maximum = (8, 12) if bf16 else (4, 10)
    usable = left() - RUN25_CLEANUP_MIN * 60
    missing = sorted(set(cfg["needs"]) - PATCHED)
    if missing or usable < (minimum + reserve) * 60:
        return run37_report(label, "SKIP", reason="required overlays or time budget", missing=missing)
    ARM_RESERVE_S = max(reserve * 60, usable - maximum * 60) + 30
    proc = slog = None
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], points=points, problems=problems)
    try:
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port,
                                  min(cfg["start_s"], 540 if bf16 else 360), cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        # 2048 C=1 tokens force at least 256 verify rounds at width <= 7, so ADAPT can log before measuring.
        for c in reversed((1, 8, 32) if bf16 else (1, 8)):
            rc = sh(f"{run31_wave_command(port)} --conc {c} --temperature 0 "
                    f"--max-tokens {2048 if c == 1 else 256} --tag {name}_warmup_c{c}", timeout=60, check=False)
            log(f"RUN37 WARMUP {label} C={c} rc={rc}")
            if rc:
                raise ValueError(f"C={c} warmup rc={rc}")
        try:
            details["audit"] = run37_audit(cfg, slog.name)
        except (OSError, ValueError) as exc:
            details["audit_failed"] = True
            raise ValueError(f"startup audit: {exc}") from exc

        if not bf16:
            points["basalt"] = run37_basalt(name, port)
        for c in ladder:
            wave = points[f"greedy_c{c}"] = run32_wave(label, port, "greedy", c, 0, scrape, keys, plan="run37")
            if not wave["valid"]:
                problems.append(f"invalid JSONL wave C={c}")
            if c == 1 and bf16 and tag != "L_ctrl":
                parity = details["parity"] = run29b_wave_parity(
                    "run37_L_ctrl_1", name, compare_c32=False, wave_suffix="_greedy_c1")
                if parity["status"] != "PASS":
                    problems.append("strict C=1 JSONL token parity failed")
        if attempt == 1 and tag in ("A3", "C1"):
            quality = details["quality"] = run32_kl(
                label, f"http://127.0.0.1:{port}", plan="run37",
                scope="teacher-forced prefill vs run25 BF16; free-run decode checks reported separately")
            if "error" in quality:
                problems.append(f"KL: {quality['error']}")
        if bf16:
            # A disabled path that only appears when the server is exercised invalidates the run too.
            if "FI_GDN_OVERLAP disabled" in Path(slog.name).read_text(errors="replace"):
                details["audit_failed"] = True
                problems.append("FI_GDN_OVERLAP disabled during measurement")
        elif cfg["env"].get("FI_DFL_ADAPT") == "1":
            stats = re.findall(r"FI_DFL_ADAPT stats [^\n]+", Path(slog.name).read_text(errors="replace"))
            details["adapt_stats"] = dict(first=stats[0], last=stats[-1], lines=len(stats))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run37_report(label, "FAIL" if problems else "OK", **details)


def run37_run_matrix(order, configs, scrape, keys, blocked):
    results = {}
    for index, tag in enumerate(order):
        runs = results.setdefault(tag, [])
        attempt = len(runs) + 1
        bf16 = order[0] == "L_ctrl"
        reason = blocked.get(tag)
        if reason is None and bf16 and index and results["L_ctrl"][0]["status"] != "OK":
            reason = "valid BF16 L_ctrl unavailable"
        if reason is None and runs and runs[0].get("audit_failed"):
            reason = "first start failed its audit"
        if reason:
            result = run37_report(f"{tag}_{attempt}", "SKIP", reason=reason)
        else:
            # Leave room for the closing control, and for the first L after the BF16 reference.
            reserve = (16 if index == 0 else 8) if bf16 else 4
            result = run37_arm(configs[tag], attempt, scrape, keys, reserve=reserve if index < len(order) - 1 else 0)
        runs.append(result)
    return results


def run37_rates(result):
    if result["status"] != "OK":
        return {}, {}
    points = result["points"]
    rates = {key: val["steady_tok_s"] for key, val in points.items() if key.startswith("greedy_")}
    seed_sd = {}
    if basalt := points.get("basalt"):
        for key, spread in basalt["seed_spread"].items():
            rates[key] = spread["mean"]
            seed_sd[key] = spread["stdev"]
        rates["struct"] = basalt["fixtures"]["struct"]["decode_tok_s"]
    return rates, seed_sd


def run37_compare(results, control, *, bf16=False):
    series = {}
    for tag, runs in results.items():
        values = series[tag] = {}
        for result in runs:
            rates, seed_sd = run37_rates(result)
            for key, rate in rates.items():
                values.setdefault(key, []).append((rate, seed_sd.get(key, 0)))
    baseline = series[control]
    scores = {}
    for tag, metrics in series.items():
        scores[tag] = {}
        for key, samples in metrics.items():
            expected = 1 if tag == "L_ctrl" or (not bf16 and key == "greedy_c32") else 2
            values, sds = zip(*samples)
            point = scores[tag][key] = dict(runs=list(values), n=len(values), expected=expected)
            if len(values) != expected:
                continue
            avg = point["mean"] = mean(values)
            refs = baseline.get(key, [])
            if key in ("conv", "prose"):
                point["seed_sd_by_run"] = list(sds)
            needed = 1 if not bf16 and key == "greedy_c32" else 2
            if len(refs) != needed:
                continue
            ref_values, ref_sds = zip(*refs)
            ref_avg = mean(ref_values)
            point["pct_vs_control_mean"] = 100 * (avg - ref_avg) / ref_avg
            spread = abs(ref_values[0] - ref_values[1]) if len(ref_values) == 2 else None
            seed_sd = max(*sds, *ref_sds)
            point.update(control_mean=ref_avg, control_spread=spread,
                         seed_sd=seed_sd if key in ("conv", "prose") else None,
                         noise_flag=("UNAVAILABLE" if spread is None else
                                     "WITHIN-NOISE" if abs(avg - ref_avg) <= max(spread, seed_sd) else None))
        run37_report(tag, "OK" if all(run["status"] == "OK" for run in results[tag]) else "INCOMPLETE",
                     kind="COMPARISON", control=control, metrics=scores[tag])
    return scores


def run37_decisions(nvfp4, scores, bf16_scores):
    a3 = scores["A3"]
    quality = nvfp4["A3"][0].get("quality", {})
    checks, round_savings = {}, {}
    for fixture in ("conv", "prose"):
        point = a3.get(fixture, {})
        delta = point.get("pct_vs_control_mean")
        checks[f"{fixture}_gain_above_noise"] = None if delta is None else delta > 0 and not point["noise_flag"]

        def round_ms(tag):
            return [run["points"]["basalt"]["seed_spread"][fixture]["mean_ms_per_round"]
                    for run in nvfp4[tag] if run["status"] == "OK"]

        a1_ms, a3_ms = round_ms("A1"), round_ms("A3")
        saved = mean(a1_ms) - mean(a3_ms) if len(a1_ms) == len(a3_ms) == 2 else None
        round_savings[fixture] = saved
        checks[f"{fixture}_saves_0_3_ms_vs_A1"] = None if saved is None else saved >= 0.3
    for key in ("struct", "greedy_c8", "greedy_c32"):
        delta = a3.get(key, {}).get("pct_vs_control_mean")
        checks[f"{key}_regression_at_most_2pct"] = None if delta is None else delta >= -2
    kl = quality.get("mean_kl_nats")
    checks["kl_no_worse_than_archived_d0_range"] = None if kl is None else kl <= RUN37_KL_CEILING
    status = "NO-GO" if False in checks.values() else "INCOMPLETE" if None in checks.values() else "GO"
    a3_verdict = run37_report("A3", status, kind="DECISION", checks=checks, mean_kl_nats=kl,
                              ms_per_round_saved_vs_A1=round_savings, archived_d0_kl=RUN37_D0_KL,
                              kl_ceiling=RUN37_KL_CEILING)
    ov = bf16_scores["L+OV"].get("greedy_c32", {})
    delta = ov.get("pct_vs_control_mean")
    status = "INCOMPLETE" if delta is None else "GO" if delta > 0 and not ov["noise_flag"] else "NO-GO"
    return {"A3": a3_verdict, "L+OV": run37_report("L+OV", status, kind="DECISION", greedy_c32=ov)}


def run37_execute(configs):
    global local_model
    gates = run37_gates()
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    d0, ctrl, _ = configs
    log(f"RUN37 BUDGET {DEADLINE_S / 60:g} min including setup and cleanup; BF16 entry requires 35 min left")
    ready = False
    if left() > (RUN25_CLEANUP_MIN + 8) * 60:
        local_model = d0["model"]
        rc = download_local_model(*d0["download"], local_model, timeout=min(720, left() - (RUN25_CLEANUP_MIN + 8) * 60))
        if rc == 75:
            local_model = None
        ready = rc == 0
    run37_report("nvfp4_checkpoint", "OK" if ready else "SKIP")
    ready = ready and run31_k30_prepare(d0, report=run37_report)
    arms = run37_configs(*configs)
    blocked = {} if ready else dict.fromkeys(RUN37_NVFP4_ORDER, "NVFP4 checkpoint or K30 unavailable")
    if not gates["rowmask"]:
        blocked.setdefault("A3", "rowmask GPU gate did not pass")
    nvfp4 = run37_run_matrix(RUN37_NVFP4_ORDER, arms, scrape, keys, blocked)
    scores = run37_compare(nvfp4, "A0")
    if local_model:
        drop_local_model(local_model, diagnostics=False)
        local_model = None

    reason = None
    if left() < 35 * 60:
        reason = "under 35 minutes left"
    elif not run34_gdn_gates(plan="run37", minimum=26):
        reason = "BF16 replay/fused gate unavailable"
    else:
        local_model = ctrl["model"]
        rc = download_local_model(*ctrl["download"], local_model,
                                  timeout=min(720, left() - (RUN25_CLEANUP_MIN + 24) * 60))
        if rc == 75:
            local_model = None
        if rc:
            reason = f"BF16 checkpoint rc={rc}"
    run37_report("bf16_checkpoint", "SKIP" if reason else "OK", reason=reason)
    blocked = dict.fromkeys(RUN37_BF16_ORDER, reason) if reason else {}
    if not gates["overlap"]:
        blocked.setdefault("L+OV", "GDN overlap GPU gate did not pass")
    bf16 = run37_run_matrix(RUN37_BF16_ORDER, arms, scrape, keys, blocked)
    bf16_scores = run37_compare(bf16, "L", bf16=True)
    verdicts = run37_decisions(nvfp4, scores, bf16_scores)
    Path(RUN, "run37_comparison.json").write_text(json.dumps(
        dict(gates=gates, nvfp4=scores, bf16=bf16_scores, verdicts=verdicts,
             attempts=dict(nvfp4=nvfp4, bf16=bf16)), indent=2, sort_keys=True) + "\n")


def run38_report(tag, status, *, kind="RESULT", **details):
    log(f"RUN38 {kind} {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run38_gates():
    traces = " ".join(f"{FI}/routes/{name}" for name in RUN33_TRACES)
    specs = (
        ("CTXKV", (RUN36_PATCHES["CTXKV"][1],), f"{PY} -u test_dflash_ctxkv.py", 360),
        ("overlap", (RUN37_PATCHES["overlap"], GDN_FUSED), f"{PY} test_gdn_overlap_bits.py", 600),
        ("HC", (RUN36_PATCHES["HC"][1],), f"{PY} test_hc_triton120.py", 240),
        ("MOEALIGN", (RUN36_PATCHES["MOEALIGN"][1],),
         f"{PY} test_moe_align1cta_output.py --trace {traces} && {PY} test_moe_align1cta.py", 360),
    )
    gates = {}
    reserve = (RUN25_CLEANUP_MIN + 25) * 60
    for tag, patches, command, timeout in specs:
        missing = sorted(set(patches) - PATCHED)
        if missing or left() <= reserve:
            result = run38_report(tag, "SKIP", kind="GATE", reason="required overlays or time budget",
                                  missing=missing)
        else:
            name = f"run38_{tag.lower()}_gate"
            rc, output = run22_gate_log(name, f"cd {FI} && {command}", timeout, reserve_seconds=reserve)
            try:
                if rc:
                    raise ValueError(f"gate exited rc={rc}")
                details = run37_overlap_gate(output) if tag == "overlap" else {}
                result = run38_report(tag, "PASS", kind="GATE", log=f"{name}.log", **details)
            except ValueError as exc:
                result = run38_report(tag, "FAIL", kind="GATE", log=f"{name}.log", reason=str(exc))
        gates[tag] = result
    return gates


def run38_configs(d0, ctrl, lossless):
    width = dict(d0, env=dict(d0["env"], FI_DFL_WIDTH_MS=RUN37_WIDTH_MS, FI_DFL_WIDTH_FLOOR="calib"),
                 recipe=f"{d0['recipe']} + HC + MOEALIGN + calibrated width cost table")
    ov = dict(lossless, tag="L+OVs", env=dict(lossless["env"], FI_GDN_OVERLAP="1", FI_GDN_OVERLAP_MAX_REQS="4"),
              needs=[*lossless["needs"], RUN37_PATCHES["overlap"]], recipe=f"{lossless['recipe']} + overlap <=4")
    return {
        "B0": run36_config(d0, "B0"),
        "N1": run36_config(width, "N1", "HC", "MOEALIGN"),
        "X1": run36_config(dict(width, recipe=f"{width['recipe']} + CTXKV"), "X1", "HC", "MOEALIGN", "CTXKV"),
        "L_ctrl": ctrl, "L": lossless, "L+OVs": ov,
    }


def run38_audit(cfg, server_log):
    audit = run37_audit(cfg, server_log)
    startup = Path(server_log).read_text(errors="replace")
    # Compare the worker's startup seed and floor to this arm's recipe.
    width_marker = "FI_DFL_WIDTH cost table"
    observed_widths = set(re.findall(rf"{width_marker}[^\r\n]*", startup))
    expected_widths = set()
    if (width_ms := cfg["env"].get("FI_DFL_WIDTH_MS")) is not None:
        width = list(map(float, width_ms.split(",")))
        floor = cfg["env"].get("FI_DFL_WIDTH_FLOOR", "bf16").strip()
        marker = f"{width_marker} floor={floor} round_ms={width}"
        expected_widths.add(marker)
        audit["FI_DFL_WIDTH_MS"] = marker
    if observed_widths != expected_widths:
        raise ValueError(f"{width_marker} disagrees with recipe: "
                         f"expected {sorted(expected_widths)}, observed {sorted(observed_widths)}")
    for flag, marker in (
        ("FI_HC_TRITON120", "FI_HC_TRITON120 dispatched"),
        ("FI_MOE_ALIGN1CTA", "FI_MOE_ALIGN1CTA dispatched"),
        ("FI_DFL_CTXKV", "FI_DFL_CTXKV fused qknorm_rope_kv_insert"),
        ("FI_GDN_OVERLAP_MAX_REQS", "FI_GDN_OVERLAP max_reqs=4"),
    ):
        enabled = cfg["env"].get(flag, "0") != "0"
        present = marker in startup
        if flag == "FI_GDN_OVERLAP_MAX_REQS":
            caps = re.findall(r"FI_GDN_OVERLAP max_reqs=(\d+)\b", startup)
            present = caps == ["4"]
            if caps and not present:
                raise ValueError(f"unexpected FI_GDN_OVERLAP caps: {caps}")
        if present != enabled:
            raise ValueError(f"{marker} disagrees with recipe")
        if enabled:
            audit[flag] = marker
    if cfg["env"].get("FI_DFL_CTXKV") == "1":
        audit["drafter"] = run36_drafter_audit(startup, ctxkv=True)
    return audit


def run38_wave(label, port, c, scrape, keys, *, plan="run38"):
    wave = run32_wave(label, port, "greedy", c, 0, scrape, keys, plan=plan)
    if c > 1 and wave["valid"] and wave.get("accept_len"):
        wave["ms_per_round"] = 1000 * wave["accept_len"] * c / wave["steady_tok_s"]
    if not wave["valid"] or not 0 < wave.get("ms_per_round", 0) < float("inf"):
        wave["valid"] = False
    return wave


def run38_arm(cfg, attempt, scrape, keys, *, reserve=0):
    global ARM_RESERVE_S
    tag, port = cfg["tag"], 8238
    label = f"{tag}_{attempt}"
    name = f"run38_{label}"
    bf16 = tag.startswith("L")
    ladder = RUN36_LADDER if bf16 else RUN34_LADDER
    minimum = RUN38_BF16_ARM_MIN if bf16 else RUN38_NVFP4_ARM_MIN
    maximum = 12 if bf16 else 9
    usable = left() - RUN25_CLEANUP_MIN * 60
    missing = sorted(set(cfg["needs"]) - PATCHED)
    if missing or usable < (minimum + reserve) * 60:
        return run38_report(label, "SKIP", reason="required overlays or time budget", missing=missing)
    ARM_RESERVE_S = max(reserve * 60, usable - maximum * 60) + 30
    proc = slog = None
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], points=points, problems=problems)
    stage_errors = (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError)
    try:
        proc, slog, ready = serve(name, cfg["model"], server_extra(cfg), port,
                                  min(cfg["start_s"], 540 if bf16 else 360),
                                  cfg["env"], max_seqs=cfg["seqs"])
        if not ready:
            raise RuntimeError("server failed to start")
        for c in reversed(ladder):
            rc = sh(f"{run31_wave_command(port)} --conc {c} --temperature 0 --max-tokens 256 "
                    f"--tag {name}_warmup_c{c}", timeout=60, check=False)
            if rc:
                raise ValueError(f"C={c} warmup rc={rc}")
        try:
            details["audit"] = run38_audit(cfg, slog.name)
        except (OSError, ValueError) as exc:
            details["audit_failed"] = True
            raise ValueError(f"startup audit: {exc}") from exc

        for c in ladder:
            try:
                wave = points[f"greedy_c{c}"] = run38_wave(label, port, c, scrape, keys)
                if not wave["valid"]:
                    problems.append(f"invalid JSONL wave or round timing C={c}")
            except stage_errors as exc:
                problems.append(f"JSONL wave C={c}: {exc}")
        if not bf16:
            try:
                points["basalt"] = run37_basalt(name, port)
            except stage_errors as exc:
                problems.append(f"Basalt: {exc}")
        if (tag, attempt) in RUN38_QUALITY:
            quality = details["quality"] = run32_kl(
                label, f"http://127.0.0.1:{port}", plan="run38",
                scope="teacher-forced prefill vs run25 BF16; free-run decode checks reported separately")
            if "error" in quality:
                problems.append(f"KL: {quality['error']}")
        if bf16 and (tag, attempt) != ("L_ctrl", 1):
            parity = details["parity"] = run29b_wave_parity(
                "run38_L_ctrl_1", name, compare_c32=False, wave_suffix="_greedy_c1")
            if parity["status"] != "PASS":
                problems.append("strict C=1 JSONL token parity failed")
        if bf16 and "FI_GDN_OVERLAP disabled" in Path(slog.name).read_text(errors="replace"):
            details["audit_failed"] = True
            problems.append("FI_GDN_OVERLAP disabled during measurement")
    except stage_errors as exc:
        problems.append(str(exc))
    finally:
        if proc is not None:
            killgroup(proc)
        if slog is not None:
            slog.close()
        ARM_RESERVE_S = 0
    return run38_report(label, "FAIL" if problems else "OK", **details)


def run38_run_matrix(order, configs, scrape, keys, blocked):
    results = {}
    bf16 = order[0] == "L_ctrl"
    for index, tag in enumerate(order):
        runs = results.setdefault(tag, [])
        attempt = len(runs) + 1
        reason = blocked.get(tag)
        if not reason and bf16 and index and results["L_ctrl"][0]["status"] != "OK":
            reason = "valid first L_ctrl unavailable for parity"
        if not reason and runs and runs[0].get("audit_failed"):
            reason = "first start failed its audit"
        if reason:
            result = run38_report(f"{tag}_{attempt}", "SKIP", reason=reason)
        else:
            if bf16:
                reserve = RUN38_BF16_ARM_MIN if index < len(order) - 1 else 0
            else:
                reserve = sum(next_tag not in blocked for next_tag in order[index + 1:]) * RUN38_NVFP4_ARM_MIN
            result = run38_arm(configs[tag], attempt, scrape, keys, reserve=reserve)
        runs.append(result)
    return results


def run38_measurements(result, *, control=False):
    metrics = {}
    # Quality is an independent measurement. A failed KL can leave valid speed data.
    # The closing L_ctrl parity is a determinism probe (C=1 greedy is not run-to-run stable). Its speed stays a valid control, so a mismatch there must not void every BF16 comparison.
    if (result.get("audit_failed") or "audit" not in result
            or (not control and result.get("parity", {}).get("status") not in (None, "PASS"))):
        return metrics
    points = result["points"]
    for key, point in points.items():
        if key.startswith("greedy_") and point["valid"]:
            metrics[key] = dict(tok_s=point["steady_tok_s"], whole_tok_s=point["whole_tok_s"],
                                ms_per_round=point["ms_per_round"], accept_len=point["accept_len"])
    if basalt := points.get("basalt"):
        for key, spread in basalt["seed_spread"].items():
            metrics[key] = dict(tok_s=spread["mean"], ms_per_round=spread["mean_ms_per_round"],
                                tok_s_seed_sd=spread["stdev"],
                                ms_per_round_seed_sd=stdev(spread["ms_per_round_by_seed"].values()))
        if struct := basalt["fixtures"].get("struct"):
            metrics["struct"] = dict(tok_s=struct["decode_tok_s"], ms_per_round=struct["ms_per_round"])
    if (quality := result.get("quality")) and "error" not in quality:
        metrics["quality"] = {key: quality[key] for key in ("mean_kl_nats", "top1_agreement_pct")}
    return metrics


def run38_compare(results, control, candidate, expected, *, points=None, report=None):
    series = {}
    for tag, arms in results.items():
        by_point = series[tag] = {}
        for result in arms:
            for key, measurement in run38_measurements(result, control=tag == control).items():
                by_point.setdefault(key, []).append(measurement)
    comparison = {}
    base, other = series[control], series[candidate]
    if points is None:
        points = {f"greedy_c{c}" for c in (RUN34_LADDER if control == "B0" else RUN36_LADDER)}
        if control == "B0":
            points.update(("conv", "prose", "struct", "quality"))
    for key in sorted(points):
        refs, samples = base.get(key, []), other.get(key, [])
        candidate_n = 1 if key == "quality" else expected
        point = comparison[key] = dict(control_runs=refs, candidate_runs=samples, metrics={})
        if len(refs) != 2 or len(samples) != candidate_n:
            point["status"] = "INCOMPLETE"
            continue
        point["status"] = "OK"
        for metric in samples[0]:
            if metric.endswith("_seed_sd"):
                continue
            ref_values = [sample[metric] for sample in refs]
            base_mean = mean(ref_values)
            candidate_mean = mean(sample[metric] for sample in samples)
            spread = abs(ref_values[1] - ref_values[0])
            delta = candidate_mean - base_mean
            gain = -delta if metric in ("ms_per_round", "mean_kl_nats") else delta
            # A loss inside the B0-B0 spread is noise, as in run37. NEGATIVE means worse beyond it.
            flag = "WITHIN-NOISE" if abs(gain) <= spread else "ABOVE-NOISE" if gain > 0 else "NEGATIVE"
            point["metrics"][metric] = dict(control_mean=base_mean, candidate_mean=candidate_mean,
                                            control_spread=spread, delta=delta, noise_flag=flag)
            if base_mean:
                point["metrics"][metric]["pct_vs_control_mean"] = 100 * delta / base_mean
    status = "OK" if all(p["status"] == "OK" for p in comparison.values()) else "INCOMPLETE"
    if report is None:
        run38_report(candidate, status, kind="COMPARISON", control=control, points=comparison)
    else:
        report("paired_timing", status, control=control, candidate=candidate, points=comparison)
    return comparison


def run38_download(cfg, reserve):
    global local_model
    available = left() - (RUN25_CLEANUP_MIN + reserve) * 60
    if available <= 0:
        return "time budget"
    local_model = cfg["model"]
    rc = download_local_model(*cfg["download"], local_model, timeout=min(720, available))
    if rc == 75:
        local_model = None
    return f"checkpoint rc={rc}" if rc else None


def run38_execute(configs):
    global local_model
    log(f"RUN38 BUDGET {DEADLINE_S / 60:g} min including setup and cleanup; "
        f"X1 entry >= {RUN38_X1_MIN} min, BF16 entry >= {RUN38_BF16_MIN} min")
    gates = run38_gates()
    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    d0, ctrl, _ = configs
    reason = run38_download(d0, reserve=25)
    run38_report("nvfp4_checkpoint", "SKIP" if reason else "OK", reason=reason)
    if not reason and not run31_k30_prepare(d0, report=run38_report):
        reason = "K30 unavailable"
    arms = run38_configs(*configs)
    blocked = dict.fromkeys(RUN38_NVFP4_ORDER, reason) if reason else {}
    if any(gates[tag]["status"] != "PASS" for tag in ("HC", "MOEALIGN")):
        blocked.setdefault("N1", "HC or MOEALIGN GPU gate did not pass")
    nvfp4 = run38_run_matrix(RUN38_NVFP4_ORDER, arms, scrape, keys, blocked)
    x1_reason = blocked.get("N1")
    if not x1_reason and gates["CTXKV"]["status"] != "PASS":
        x1_reason = "CTXKV GPU gate did not pass"
    if not x1_reason and left() < RUN38_X1_MIN * 60:
        x1_reason = f"under {RUN38_X1_MIN} minutes left"
    nvfp4["X1"] = [run38_report("X1_1", "SKIP", reason=x1_reason) if x1_reason else
                   run38_arm(arms["X1"], 1, scrape, keys)]
    nvfp4_scores = run38_compare(nvfp4, "B0", "N1", 2)
    # Save the primary B0/N1 result before the BF16 phase, which can fail or hit the deadline.
    Path(RUN, "run38_comparison.json").write_text(json.dumps(
        dict(gates=gates, nvfp4=nvfp4_scores, bf16=None, attempts=dict(nvfp4=nvfp4, bf16=None)),
        indent=2, sort_keys=True) + "\n")
    if local_model:
        drop_local_model(local_model, diagnostics=False)
        local_model = None

    if left() < RUN38_BF16_MIN * 60:
        reason = f"under {RUN38_BF16_MIN} minutes left"
    elif not run34_gdn_gates(plan="run38", minimum=26):
        reason = "BF16 replay/fused gate unavailable"
    else:
        reason = run38_download(ctrl, reserve=28)
    run38_report("bf16_checkpoint", "SKIP" if reason else "OK", reason=reason)
    blocked = dict.fromkeys(RUN38_BF16_ORDER, reason) if reason else {}
    if gates["overlap"]["status"] != "PASS":
        blocked.setdefault("L+OVs", "GDN overlap GPU gate did not pass")
    bf16 = run38_run_matrix(RUN38_BF16_ORDER, arms, scrape, keys, blocked)
    bf16_scores = {tag: run38_compare(bf16, "L_ctrl", tag, expected)
                   for tag, expected in (("L", 1), ("L+OVs", 2))}
    Path(RUN, "run38_comparison.json").write_text(json.dumps(
        dict(gates=gates, nvfp4=nvfp4_scores, bf16=bf16_scores, attempts=dict(nvfp4=nvfp4, bf16=bf16)),
        indent=2, sort_keys=True) + "\n")


def run39_report(tag, status, **details):
    row = dict(status=status, **details)
    path = Path(RUN, "run39_status.jsonl")
    with path.open("a") as stream:
        stream.write(json.dumps(dict(stage=tag, **row), sort_keys=True, allow_nan=False) + "\n")
    log(f"RUN39 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")
    return row


@contextmanager
def run39_budget(minutes, *, reserve=0):
    global ARM_RESERVE_S
    prior = ARM_RESERVE_S
    usable = left() - RUN25_CLEANUP_MIN * 60
    ARM_RESERVE_S = max(prior, reserve * 60, usable - minutes * 60) + 30
    try:
        yield
    finally:
        ARM_RESERVE_S = prior


@contextmanager
def run39_server(cfg, label, *, start_limit=330, flags=None, eager=False):
    env = cfg["env"] | (flags or {})
    extra = server_extra(cfg)
    if eager:
        extra.append("--enforce-eager")
    proc, slog, ready = serve(f"run39_{label}", cfg["model"], extra, 8239, start_limit, env, max_seqs=1)
    try:
        if not ready:
            raise RuntimeError(f"{label} server failed to start")
        yield "http://127.0.0.1:8239", slog.name
    finally:
        killgroup(proc)
        slog.close()


def run39_client(mode, url, options="", *, timeout=120):
    rc = sh(f"cd {FI} && {PY} run39_requests.py {mode} --url {url} "
            f"--fixture fixtures/basalt_bench.json {options}", timeout=timeout, check=False)
    if rc:
        raise RuntimeError(f"run39 {mode} client rc={rc}")


def run39_a(cfg):
    rounds = Path(RUN, "run39_rounds.jsonl")
    requests = Path(RUN, "run39_requests.jsonl")
    probes = Path(RUN, "run39_branches.jsonl")
    alt_raw = Path(RUN, "run39_branches_raw.jsonl")
    replay_cmd = f"cd {FI} && {PY} run39_replay.py {rounds} {requests}"
    for path in (rounds, requests, probes, alt_raw):
        path.unlink(missing_ok=True)
    try:
        with run39_budget(10, reserve=20):
            with run39_server(cfg, "A", flags={"FI_RUN39_ROUNDS": str(rounds)}) as (url, slog):
                run39_client("observe", url, f"--model {quote(cfg['model'])} --out {requests}", timeout=180)
                audit = run38_audit(cfg, slog)
            report = Path(RUN, "run39_replay.json")
            sh(f"{replay_cmd} --out {report}", timeout=90)
            summary = json.loads(report.read_text())
            if set(summary) != {"conv", "prose"} or any(p["seeds"] != [0, 1, 2] for p in summary.values()):
                raise ValueError("incomplete six-request Phase A capture")
            run39_report("A", "OK", config="N1", audit=audit, result=report.name,
                         rounds={key: p["rounds"] for key, p in summary.items()})
    except Exception as exc:  # noqa: BLE001 (a phase must never abort later phases)
        run39_report("A", "FAIL", reason=str(exc))
        return

    if left() < 43 * 60:
        run39_report("A_eager", "SKIP", reason="under 43 minutes left")
        return
    # Independent prefix-prefill diagnostic for up to eight alternative nodes.
    # Disable the drafter and width dispatch, which requires FULL target graphs.
    eager = dict(cfg, spec=None, env=dict(cfg["env"], FI_DFL_WIDTH="0", FI_DFL_VOCAB="0", FI_DFL_BODY="0"))
    try:
        with run39_budget(5, reserve=37):
            with run39_server(eager, "A_eager", eager=True, start_limit=175,
                              flags={"FI_RUN39_ALT": str(alt_raw)}) as (url, _):
                run39_client("branches", url, f"--rounds {rounds} --requests {requests} "
                            f"--alt-raw {alt_raw} --out {probes}", timeout=65)
            if probes.is_file():
                report = Path(RUN, "run39_replay_eager.json")
                sh(f"{replay_cmd} --alternatives {probes} --out {report}", timeout=45)
                run39_report("A_eager", "OK", result=report.name, count=len(probes.read_text().splitlines()))
            else:
                run39_report("A_eager", "SKIP", reason="no eligible alternative prefixes")
    except Exception as exc:  # noqa: BLE001 (a phase must never abort later phases)
        run39_report("A_eager", "FAIL", reason=str(exc))


def run39_direct_kl(control, variant, *, plan="run39"):
    harness = run_path(f"{FI}/qualbench.py")
    kl = harness["kl_estimate"]

    def rows(label):
        path = Path(RUN, f"qual_{plan}_{label}", "cmp.jsonl")
        return {row["id"]: row["positions"] for line in path.open() if not (row := json.loads(line))["error"]}

    ref, candidate = rows(control), rows(variant)
    if ref.keys() != candidate.keys() or len(ref) != 50:
        raise ValueError("paired KL prompt mismatch")
    values = []
    for key, positions in ref.items():
        for a, b in zip(positions, candidate[key], strict=True):
            if a["ref_token_id"] != b["ref_token_id"] or a["position"] != b["position"]:
                raise ValueError("paired KL teacher token mismatch")
            tops = [{int(token): lp for token, lp in x["candidate_top_logprobs"].items()} for x in (a, b)]
            values.append(kl(*tops, a["ref_token_id"], b["candidate_ref_token_logprob"]))
    if len(values) != 7154:
        raise ValueError("paired KL position count mismatch")
    return mean(values)


def run39_b(cfg):
    weights = Path(f"{MODEL}-run39-hc-gate")
    cli = (f"cd {FI} && PYTHONPATH={FI}/vm OPENBLAS_NUM_THREADS=1 FI_HC_TRITON120=1 "
           "HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 "
           f"{PY} run39_hc_gate.py --weights {weights}")
    drift = {}
    drift_path = Path(RUN, "run39_hc_drift.jsonl")
    try:
        with run39_budget(9, reserve=24):
            if sh(f"{cli} --prepare Qwen/Qwen4-35B-A3B {MODEL_REV}", timeout=420, check=False):
                raise RuntimeError("BF16 HC gate shards unavailable")
            require_gpu_free(limit=20)
            if sh(f"{cli} --model {quote(cfg['model'])} --out {drift_path}",
                  timeout=110, check=False):
                raise RuntimeError("HC drift gate did not complete")
            drift = json.loads(drift_path.with_suffix(".summary.json").read_text())
        run39_report("B_drift", "OK", historical_arm_e=0.086, mixing_gate=0.08, measurements=drift)
    except Exception as exc:  # noqa: BLE001 (a phase must never abort later phases)
        run39_report("B_drift", "FAIL", reason=str(exc))
    finally:
        if weights.exists():
            drop_local_model(str(weights), diagnostics=False)

    control = None
    for i, mode in enumerate(("off", "int8", "e4m3")):
        label = f"B_{mode}"
        if left() < (8 + (2 - i) * 5) * 60:
            run39_report(label, "SKIP", reason="insufficient time for full 50-prompt arm")
            continue
        try:
            with run39_budget(9, reserve=(2 - i) * 5):
                with run39_server(cfg, label, flags={"FI_RUN39_HC": mode}) as (url, slog):
                    quality = run32_kl(label, url, plan="run39", teacher_distributions=True,
                                       scope="teacher-forced BF16 reference prefixes; free-run decode reported separately")
                    if "error" in quality:
                        raise ValueError(quality["error"])
                    run38_audit(cfg, slog)
                    active = re.findall(r"FI_RUN39_HC (\w+) matrices=(\d+)", Path(slog).read_text())
                    if active != ([] if mode == "off" else [(mode, "162")]):
                        raise ValueError(f"unexpected HC load audit {active}")
            if mode == "off":
                control = quality
            try:
                direct = run39_direct_kl("B_off", label) if mode != "off" and control else None
            except Exception as exc:  # noqa: BLE001 (keep the arm's own KL if the paired estimate fails)
                direct = dict(error=str(exc)[:300])
            delta = quality["mean_kl_nats"] - control["mean_kl_nats"] if control else None
            run39_report(label, "OK" if control else "INCOMPLETE", config="N1", quality=quality,
                         kl_n1_to_candidate_nats=direct, bf16_kl_delta_vs_n1_nats=delta,
                         drift=drift.get(mode))
        except Exception as exc:  # noqa: BLE001 (a phase must never abort later phases)
            run39_report(label, "FAIL", reason=str(exc), drift=drift.get(mode))


def run39_c(cfg):
    if left() < 16 * 60:
        run39_report("C", "SKIP", reason="under 16 minutes left")
        return
    routes = Path(RUN, "run39_routes.jsonl")
    output = Path(RUN, "run39_marlin.jsonl")
    routes.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    try:
        with run39_budget(15):
            with run39_server(cfg, "C_routes", flags={"FI_RUN39_ROUTES": str(routes)}) as (url, slog):
                run39_client("routes", url, timeout=65)
                run38_audit(cfg, slog)
            rows = [json.loads(line) for line in routes.read_text().splitlines()]
            widths = {row["rows"] for row in rows if row["requests"] == 1 and row["rows"] == row["padded_rows"]}
            if widths != {2, 4, 6, 8}:
                raise ValueError(f"missing exact physical widths, observed {sorted(widths)}")
            run39_report("C_routes", "OK", config="N1 with forced verify width", widths=sorted(widths))
            require_gpu_free(limit=25)
            rc = sh(f"cd {FI} && PYTHONPATH={FI}/vm FI_MOE_ALIGN1CTA=1 {PY} run39_marlin.py "
                    f"--model {quote(cfg['model'])} --routes {routes} --out {output}", timeout=480, check=False)
            data = [json.loads(line) for line in output.read_text().splitlines()]
            labels = run_path(f"{FI}/run39_marlin.py")["configs"]
            expected = {(m, p, c) for m in widths for p in ("gate_up", "down") for c in labels()}
            observed = {(row["M"], row["projection"], row["config"]) for row in data}
            run39_report("C", "OK" if not rc and expected == observed and len(data) == len(expected) else "PARTIAL",
                         config="N1 Marlin NVFP4 isolated GEMMs", rc=rc, result=output.name,
                         configs_measured=sum(row["status"] == "OK" for row in data), rows_written=len(data))
    except Exception as exc:  # noqa: BLE001 (a phase must never abort later phases)
        run39_report("C", "FAIL", reason=str(exc))


def run39_execute(configs):
    global local_model
    log(f"RUN39 BUDGET {DEADLINE_S / 60:g} min including setup and cleanup")
    d0, _, _ = configs
    n1 = run38_configs(*configs)["N1"]
    missing = (set(n1["needs"]) | {"patch_vllm_run39"}) - PATCHED
    if missing:
        raise RuntimeError(f"N1 or run39 instrumentation unavailable: {sorted(missing)}")
    reason = run38_download(d0, reserve=26)
    if reason or not run31_k30_prepare(d0, report=run39_report):
        raise RuntimeError(reason or "K30 unavailable")
    cfg = run38_configs(*configs)["N1"]
    run39_a(cfg)
    run39_b(cfg)
    run39_c(cfg)
    if local_model:
        drop_local_model(local_model, diagnostics=False)
        local_model = None


RUN40_LADDER = (1, 8, 32)
RUN40_ORDER = (("N1", 1), ("INT8", 1), ("INT8", 2), ("N1", 2))
RUN40_KL_LIMIT = 0.002


def run40_report(tag, status, **details):
    row = dict(stage=tag, status=status, **details)
    encoded = json.dumps(row, sort_keys=True, allow_nan=False)
    with Path(RUN, "run40_status.jsonl").open("a") as stream:
        stream.write(encoded + "\n")
    log(f"RUN40 RESULT {tag} {status} {encoded}")
    return row


@contextmanager
def run40_server(cfg, label, *, seqs, start_limit):
    port = 8240
    proc, slog, ready = serve(f"run40_{label}", cfg["model"], server_extra(cfg), port,
                              start_limit, cfg["env"], max_seqs=seqs)
    try:
        if not ready:
            raise RuntimeError(f"{label} server failed to start")
        yield port, slog.name
    finally:
        try:
            killgroup(proc)
        finally:
            slog.close()


def run40_audit(cfg, server_log):
    enabled = cfg["env"]["FI_HC_INT8G64"] == "1"
    startup = Path(server_log).read_text(errors="replace")
    packed = re.findall(r"FI_HC_INT8G64 packed mixers=(\d+) matrices=(\d+)", startup)
    dispatched = "FI_HC_INT8G64 dispatched" in startup
    if packed != ([("81", "162")] if enabled else []) or dispatched != enabled:
        raise ValueError(f"packed HC audit: packed={packed}, dispatched={dispatched}")
    # The candidate intercepts all HC rows before N1's BF16 large-M dispatch.
    legacy = dict(cfg, env=dict(cfg["env"], FI_HC_TRITON120="0")) if enabled else cfg
    return dict(run38_audit(legacy, server_log), packed_hc_matrices=162 if enabled else 0)


def run40_hc_phase(cfg, phase, timeout, reserve):
    tag = f"hc_{phase}"
    path = Path(RUN, f"run40_{tag}.jsonl")
    summary = path.with_suffix(".summary.json")
    try:
        summary.unlink(missing_ok=True)
        with run39_budget(timeout / 60 + 0.5, reserve=reserve):
            require_gpu_free(limit=15)
            rc = sh(f"cd {FI} && PYTHONPATH={FI}/vm OPENBLAS_NUM_THREADS=1 FI_HC_TRITON120=1 "
                    f"{PY} run40_hc_gate.py {phase} --model {quote(cfg['model'])} --out {path}",
                    timeout=timeout, check=False)
        report = json.loads(summary.read_text()) if summary.exists() else {}
        return run40_report(tag, "PASS" if not rc and report.get("passes") else "FAIL",
                            rc=rc, rows=path.name, summary=report)
    except Exception as exc:  # Keep later reports and packaging available after a phase failure.
        return run40_report(tag, "FAIL", reason=str(exc), rows=path.name)


def run40_quality(arms):
    results = {}
    for arm, reserve in (("N1", 17), ("INT8", 14)):
        label = f"kl_{arm}"
        cfg = arms[arm]
        try:
            with run39_budget(4.5, reserve=reserve):
                with run40_server(cfg, label, seqs=1, start_limit=180) as (port, slog):
                    result = run32_kl(
                        label, f"http://127.0.0.1:{port}", plan="run40", teacher_distributions=True,
                        scope="teacher-forced BF16 reference prefixes; free-run decode reported separately",
                    )
                    if "error" in result:
                        raise ValueError(result["error"])
                    audit = run40_audit(cfg, slog)
                run40_report(label, "OK", quality=result, audit=audit)
                results[arm] = result
        except Exception as exc:
            run40_report(label, "FAIL", reason=str(exc))
    if len(results) != 2:
        return run40_report("kl_gate", "INCOMPLETE", reason="a same-session 50-prompt arm is missing")
    try:
        delta = results["INT8"]["mean_kl_nats"] - results["N1"]["mean_kl_nats"]
        paired = run39_direct_kl("kl_N1", "kl_INT8", plan="run40")
        passed = 0 <= paired < float("inf") and delta <= RUN40_KL_LIMIT
        return run40_report("kl_gate", "PASS" if passed else "FAIL",
                            bf16_kl_delta_vs_n1_nats=delta, max_kl_increase_nats=RUN40_KL_LIMIT,
                            paired_n1_to_int8_kl_nats=paired, quality=results)
    except Exception as exc:
        return run40_report("kl_gate", "FAIL", reason=str(exc), quality=results)


def run40_speed(cfg, label, scrape, keys, reserve):
    points, problems = {}, []
    details = dict(recipe=cfg["recipe"], points=points, problems=problems)
    if left() < (RUN25_CLEANUP_MIN + reserve + 2) * 60:
        return run40_report(label, "SKIP", reason="insufficient time for the measured arm")
    try:
        with run39_budget(6, reserve=reserve):
            with run40_server(cfg, label, seqs=cfg["seqs"], start_limit=220) as (port, slog):
                for c in reversed(RUN40_LADDER):
                    sh(f"{run31_wave_command(port)} --conc {c} --temperature 0 --max-tokens 256 "
                       f"--tag run40_{label}_warmup_c{c}", timeout=60)
                details["audit"] = run40_audit(cfg, slog)
                for c in RUN40_LADDER:
                    key = f"greedy_c{c}"
                    try:
                        wave = points[key] = run38_wave(label, port, c, scrape, keys, plan="run40")
                        run40_report(f"{label}_{key}", "OK" if wave["valid"] else "FAIL", point=wave)
                        if not wave["valid"]:
                            problems.append(f"C={c} invalid steady or round timing")
                    except Exception as exc:
                        problems.append(f"C={c}: {exc}")
                        run40_report(f"{label}_{key}", "FAIL", reason=str(exc))
                try:
                    points["basalt"] = run37_basalt(f"run40_{label}", port, sampled_only=True)
                    run40_report(f"{label}_basalt", "OK", seeds=points["basalt"]["seed_spread"])
                except Exception as exc:
                    problems.append(f"Basalt: {exc}")
                    run40_report(f"{label}_basalt", "FAIL", reason=str(exc))
    except Exception as exc:
        problems.append(str(exc))
    return run40_report(label, "FAIL" if problems else "OK", **details)


def run40_execute(configs):
    log(f"RUN40 BUDGET {DEADLINE_S / 60:g} min including setup and cleanup")
    d0 = configs[0]
    n1 = run38_configs(*configs)["N1"]
    missing = (set(n1["needs"]) | {"patch_vllm_run40"}) - PATCHED
    if missing:
        raise RuntimeError(f"N1 or run40 overlay unavailable: {sorted(missing)}")
    reason = run38_download(d0, reserve=25)
    run40_report("nvfp4_checkpoint", "FAIL" if reason else "OK", reason=reason)
    if reason or not run31_k30_prepare(d0, report=run40_report):
        raise RuntimeError("Run40 checkpoint or K30 preparation failed")
    n1 = run38_configs(*configs)["N1"]
    n1["env"]["FI_HC_INT8G64"] = "0"
    candidate = dict(n1, tag="INT8", env=dict(n1["env"], FI_HC_INT8G64="1"),
                     recipe=f"{n1['recipe']} + INT8 group-64 HC")
    arms = {"N1": n1, "INT8": candidate}

    # About 40 cold Triton variants (M buckets x split-K x N x BF16/INT8) compile in parity.
    parity = run40_hc_phase(n1, "parity", timeout=360, reserve=21)
    drift = run40_hc_phase(n1, "drift", timeout=95, reserve=19)
    quality = run40_quality(arms)
    failed = [gate["stage"] for gate in (parity, drift, quality) if gate["status"] != "PASS"]
    bench = run_path(f"{FI}/fastbench.py")
    results = {tag: [] for tag in arms}
    for i, (tag, attempt) in enumerate(RUN40_ORDER):
        label = f"{tag}_{attempt}"
        result = (run40_report(label, "SKIP", gates=failed) if failed else
                  run40_speed(arms[tag], label, bench["scrape"], bench["SPEC"],
                              reserve=0.75 + 3.25 * (len(RUN40_ORDER) - 1 - i)))
        results[tag].append(result)
    points = {"conv", "prose", *(f"greedy_c{c}" for c in RUN40_LADDER)}
    comparison = run38_compare(results, "N1", "INT8", 2, points=points, report=run40_report)
    Path(RUN, "run40_comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    if failed:
        micro = run40_report("hc_micro", "SKIP", gates=failed)
    else:
        micro = run40_hc_phase(n1, "micro", timeout=150, reserve=0)  # vLLM import + CuTe M=32 compile
    complete = micro["status"] == "PASS" and all(p["status"] == "OK" for p in comparison.values())
    run40_report("job", "OK" if complete else "INCOMPLETE", failed_gates=failed)


def run33_result(tag, status, **details):
    log(f"RUN33 RESULT {tag} {status} {json.dumps(details, sort_keys=True)}")
    return dict(status=status, **details)


def run33_bench(model, *, trace=False):
    tag = "trace_bench" if trace else "gate_bench"
    out = Path(RUN, f"run33_{tag}.json")
    cubin = Path(RUN, "k31_trace" if trace else "k31", "fi_moe_k31_sm120a.cubin")
    cubin.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    ms = " ".join(map(str, range(1, 65)))
    command = (f"cd {FI} && PATH=/usr/local/cuda/bin:\"$PATH\" {PY} vm/test_k31.py "
               f"{'' if trace else '--gpu '}--bench --model-dir {quote(model)} --max-m 64 "
               f"--bench-ms {ms} --bench-layers 12 --cubin {cubin} --out-json {out}")
    if trace:
        command += "".join(f" --routes-jsonl {FI}/routes/{name}" for name in RUN33_TRACES)
    Path(RUN, f"run33_{tag}.log").unlink(missing_ok=True)
    # Keep the Marlin repeats ahead of optional b12x work when setup or a bench runs long.
    rc, output = run22_gate_log(f"run33_{tag}", command, 900 if trace else 1500,
                                reserve_seconds=(35 if trace else 42) * 60)
    for line in output.splitlines():
        if line.startswith(("K31 BUILD", "K31 GATE", "K31 BENCH", "K31 THRESHOLD",
                            "K31 PASSING_SHAPES", "Installed FI_K31 cubin")):
            log(line)
    details = {"rc": rc, "bench_json": str(out)}
    try:
        data = json.loads(out.read_text())
        details.update(verdict=data["verdict"], thresholds=data["thresholds"], gate_passed=data["gate_passed"])
        if rc:
            raise ValueError(f"bench exited with rc={rc}")
        build = re.search(r"^K31 BUILD PASS [^\n]+ sha256=([a-f0-9]{16})\b", output, re.M)
        if build is None or re.search(r"^K31 (?:GATE|BENCH) FAIL\b", output, re.M):
            raise ValueError("missing resource-gated build or a gate/bench failure was logged")
        if trace:
            traces = {name: sorted(row["M"] for row in data["rows"]
                                   if row["route"] == f"trace:{Path(name).stem}" and "k31" in row and "marlin" in row)
                      for name in RUN33_TRACES}
            details["measured_trace_ms"] = traces
            if not all(traces.values()):
                raise ValueError("missing archived route measurements")
            return run33_result(tag, "OK", **details)
        if not data["gate_passed"] or not re.search(r"^K31 GATE PASS$", output, re.M):
            raise ValueError("GPU correctness gate did not pass")
        if data["verdict"] != "GO":
            return run33_result(tag, "NO-GO", **details)
        meta = json.loads(cubin.with_suffix(".json").read_text())
        if (not re.search(r"^K31 GATE GO ", output, re.M)
                or not re.search(r"^Installed FI_K31 cubin ", output, re.M)
                or not cubin.stat().st_size or meta["sha256"][:16] != build[1]):
            raise ValueError("missing GO, installed cubin, or matching build digest")
        for backend in ("marlin", "b12x"):
            cap = data["thresholds"][backend]
            if type(cap) is not int or not 0 <= cap <= 64:
                raise ValueError(f"invalid {backend} threshold {cap!r}")
        return run33_result(tag, "OK", cubin=str(cubin), sha256=meta["sha256"], **details)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return run33_result(tag, "SKIP" if rc == -9 and not output else "FAIL", reason=str(exc), **details)


def run33_dispatch(path, enabled, cap, digest, backend):
    lines = Path(path).read_text(errors="replace").splitlines()
    ready = [line for line in lines if "FI_K31 ready " in line]
    dispatch = [line for line in lines if "FI_K31 dispatched " in line]
    fallback = [line for line in lines if "FI_K31 fallback" in line]
    for line in ready + dispatch + fallback:
        log("RUN33 DISPATCH", line)
    ms = sorted({int(m) for line in dispatch for m in re.findall(r"FI_K31 dispatched M=(\d+)\b", line)})
    if enabled:
        expected = f"sha256={digest[:16]} backend={backend} "
        if (not ready or not ms or any(not 1 <= m <= cap for m in ms)
                or any(expected not in line or f" max_m={cap} keep_source=True" not in line for line in ready)):
            raise ValueError("K31 binding, approved hash, cap, or dispatch marker missing/mismatched")
    elif ready or dispatch:
        raise ValueError("K31 bound or dispatched in the control")
    return dict(ready_markers=len(ready), dispatch_ms=ms, fallback_markers=len(fallback))


def run33_profile(tag, cfg, port, cap, enabled):
    folder = Path(RUN, f"run33_{tag}.torch")
    run31_client(cfg["arms"], port, f"run33_{tag}")
    traces = list(folder.glob("run33_*.pt.trace.json*"))
    if len(traces) != 1:
        raise ValueError(f"expected one Torch worker trace, found {traces}")
    profile = run_path(f"{FI}/run31_profile.py")
    events, markers = profile["project"](*profile["torch_data"](traces[0]))
    step = profile["STEP"]
    counts = {scope: [0, 0, 0] for _, scope in markers}
    stock_symbol = "marlin" if cfg["tag"] == "best_combo" else "b12x"
    for event in events:
        if not event.graph or event.scope not in counts or event.category != "kernel":
            continue
        name = event.name
        counts[event.scope][0] += "fi_k31_gate_up_nt" in name
        counts[event.scope][1] += "fi_k31_down_nt" in name
        counts[event.scope][2] += stock_symbol in name.lower()
    groups = {}
    for scope, (gate, down, stock) in counts.items():
        phase, requests, _, padded, mode, wave = step.fullmatch(scope.name).groups()
        if phase != "target" or mode != "FULL":
            continue
        key = f"{wave}:c{requests}:m{padded}"
        row = groups.setdefault(key, dict(steps=0, above_cap=int(padded) > cap, k31_40_layer_steps=0,
                                          stock_steps=0, unexpected_steps=0))
        row["steps"] += 1
        row["k31_40_layer_steps"] += gate == down == 40
        row["stock_steps"] += bool(stock)
        if (enabled and int(padded) <= cap):
            row["unexpected_steps"] += gate != 40 or down != 40
        else:
            row["unexpected_steps"] += bool(gate or down or not stock)
    coverage = any(row["k31_40_layer_steps"] if enabled else row["stock_steps"] for row in groups.values())
    return run33_result(f"{tag}_profile", "OK" if coverage and not any(
        row["unexpected_steps"] for row in groups.values()) else "FAIL",
        full_replay_padded_rows=groups, trace=str(traces[0]))


def run33_arm(cfg, tag, cap, gate, scrape, keys, *, profile=False, reserve=0):
    global ARM_RESERVE_S
    missing = set(cfg["needs"]) - PATCHED
    best = cfg["tag"] == "best_combo"
    enabled = tag.startswith("B") or tag.endswith("_B")
    if missing or left() < (reserve + RUN25_CLEANUP_MIN + 6) * 60:
        return run33_result(tag, "SKIP", reason="required patches or time budget", missing=sorted(missing))
    name, port = f"run33_{tag}", 8233
    url = f"http://127.0.0.1:{port}"
    env = dict(cfg["env"], FI_K31=str(int(enabled)), FI_K31_MAX_M=str(cap),
               FI_K31_KEEP_SOURCE=str(int(enabled)), FI_K31_CUBIN=gate["cubin"] if enabled else "",
               FI_PROFILE_RANGES="", FI_RUN31_ROUTES="", VLLM_LOGGING_LEVEL="INFO")
    cfg = dict(cfg, env=env)
    extra = server_extra(cfg)
    if profile:
        rmtree(Path(RUN, f"{name}.torch"), ignore_errors=True)
        profiler = profile_config(None, f"{RUN}/{name}")
        profiler["torch_profiler_dump_cuda_time_total"] = False
        extra += ["--profiler-config", json.dumps(profiler)]
    previous_reserve = ARM_RESERVE_S
    ARM_RESERVE_S = max(reserve * 60, left() - (15 + RUN25_CLEANUP_MIN) * 60)
    proc = slog = None
    problems, points = [], {}
    details = dict(cap=cap, k30=env.get("FI_K30") == "1", k31=enabled, points=points, problems=problems)
    try:
        proc, slog, ready = serve(name, cfg["model"], extra, port, cfg.get("start_s", 420), env,
                                  max_seqs=cfg.get("seqs", 1))
        if not ready:
            raise RuntimeError("server failed to start")
        run31_audit(cfg, slog.name)
        if best:
            smoke = Path(RUN, f"{name}.summary.json")
            h2h = Path(RUN, f"{name}_h2h.summary.json")
            smoke.unlink(missing_ok=True)
            h2h.unlink(missing_ok=True)
            smoke_rc = sh(f"cd {FI} && {PY} fastbench.py --url {url} --model qwen4 "
                          f"--prompts prompts_smoke.jsonl --tag {name} --out {RUN} --max-tokens 512",
                          timeout=90, check=False)
            h2h_rc = public_h2h(name, port, timeout=90)
            for path, rc, n, field, key in (
                (smoke, smoke_rc, 10, "tokens_over_decode_time_tps", "smoke_tps"),
                (h2h, h2h_rc, 3, "median_perence_decode_tps", "h2h_tps"),
            ):
                try:
                    # fastbench.summarize: "errors" is top-level; "all" aggregates the successful rows only.
                    summary = json.loads(path.read_text())
                    stats = summary["all"]
                    if (rc or summary["n"] != n or summary["errors"] or stats["n"] != n
                            or not 0 < stats[field] < float("inf")):
                        raise ValueError(f"incomplete run rc={rc}")
                    details[key] = stats[field]
                    if path == smoke:
                        details.update(accept_len=stats["accept_len"], accept_rate=stats["accept_rate"])
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    problems.append(f"{key}: {exc}")
        elif sh(f"{run31_wave_command(port)} --conc 32 --temperature 0 --max-tokens 256 --tag {name}_warm",
                timeout=100, check=False):
            problems.append("C=32 warmup failed")

        matrix = (("greedy", 1, 0),) if best else (
            ("greedy", 1, 0), ("greedy", 8, 0), ("sampled", 1, 0.6), ("sampled", 8, 0.6),
        )
        for label, c, temperature in matrix:
            point = f"{label}_c{c}"
            try:
                wave = points[point] = run32_wave(tag, port, label, c, temperature, scrape, keys,
                                                  plan="run33", max_tokens=3072 if best else 8192)
                if not wave["valid"]:
                    problems.append(f"{point}: incomplete wave rc={wave['rc']}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"{point}: {exc}")
        if best:
            quality = details["quality"] = run32_kl(
                tag, url, plan="run33",
                scope="teacher-forced prefill (M > FI_K31_MAX_M: K31 not exercised); tasks and free-run run decode")
            if "error" in quality:
                problems.append(f"KL: {quality['error']}")
            qd = Path(RUN, f"qual_run33_{tag}")
            tasks = qd / "tasks.summary.json"
            tasks.unlink(missing_ok=True)
            rc = sh(f"cd {FI} && {PY} qualbench.py --mode tasks --url {url} --out {qd} --budget-seconds 270",
                    timeout=285, check=False)
            try:
                stats = json.loads(tasks.read_text())
                if rc or not (0 < stats["completed"] == stats["n"] and 0 <= stats["accuracy_pct"] <= 100):
                    raise ValueError(f"incomplete tasks rc={rc}")
                quality["tasks_pct"] = stats["accuracy_pct"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"tasks: {exc}")

        details["audit"] = run33_dispatch(slog.name, enabled, cap, gate["sha256"], "MARLIN" if best else "B12X")
        if profile:
            if left() - ARM_RESERVE_S < (RUN25_CLEANUP_MIN + 1.5) * 60:
                details["profile"] = run33_result(f"{tag}_profile", "SKIP", reason="time reserve")["status"]
            else:
                try:
                    details["profile"] = run33_profile(tag, cfg, port, cap, enabled)["status"]
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    details["profile"] = run33_result(f"{tag}_profile", "FAIL", reason=str(exc))["status"]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        problems.append(str(exc))
    finally:
        try:
            if proc is not None:
                killgroup(proc)
            if slog is not None:
                slog.close()
        finally:
            ARM_RESERVE_S = previous_reserve
    return run33_result(tag, "FAIL" if problems else "OK", **details)


def run33_wave_divergence(a, b):
    def tokens(tag):
        path = Path(RUN, f"run33_{tag}_greedy_c1.conc.jsonl")
        return json.loads(path.read_text())["token_ids"]

    x, y = tokens(a), tokens(b)
    first = next((i for i, pair in enumerate(zip(x, y), 1) if pair[0] != pair[1]), None)
    if first is None and len(x) != len(y):
        first = min(len(x), len(y)) + 1
    return first


def run33_compare(results):
    tags = ("A1", "B1", "A2", "B2")
    if any(results.get(tag, {}).get("status") != "OK" for tag in tags):
        log("RUN33 E2E VERDICT INCOMPLETE - need two valid A/B pairs")
        return
    a1, b1, a2, b2 = (results[tag] for tag in tags)
    metrics = {}
    for key in ("smoke_tps", "h2h_tps", "wave_steady_tok_s", "wave_whole_tok_s"):
        if key.startswith("wave"):
            x, y, z, w = (r["points"]["greedy_c1"][key.removeprefix("wave_")] for r in (a1, b1, a2, b2))
        else:
            x, y, z, w = (r[key] for r in (a1, b1, a2, b2))
        a_avg, b_avg = (x + z) / 2, (y + w) / 2
        metrics[key] = dict(a_avg=a_avg, b_avg=b_avg, b_over_a=b_avg / a_avg,
                            aa=abs(x - z) / a_avg, bb=abs(y - w) / b_avg)
    quality_ok = all(b["quality"]["mean_kl_nats"] <= min(0.12, a["quality"]["mean_kl_nats"] + 0.005)
                     and b["quality"]["top1_agreement_pct"] >= max(90.5, a["quality"]["top1_agreement_pct"] - 0.5)
                     and b["quality"]["tasks_pct"] >= a["quality"]["tasks_pct"] - 1
                     for a, b in ((a1, b1), (a2, b2)))
    gated = [m for name, m in metrics.items() if name != "wave_whole_tok_s"]
    speed_ok = all(m["b_over_a"] - 1 > max(m["aa"], m["bb"]) for m in gated)
    profile_ok = a2.get("profile") == b2.get("profile") == "OK"
    verdict = "GO" if speed_ok and quality_ok else "NO-GO"
    if verdict == "NO-GO" and quality_ok and all(m["b_over_a"] > 1 for m in gated):
        # B faster on every gated mean but not beyond the AA/BB spread (run30 H2H BB was 8.7%,
        # the bench GO floor of 150 us/round is ~2% of run32 D's 6.67 ms C=1 round). Needs repeats, not rejection.
        verdict = "WITHIN-NOISE"
    if not profile_ok:
        verdict = "INCOMPLETE"
    divergence = {}
    try:
        for a, b in (("A1", "B1"), ("A2", "B2"), ("A1", "A2"), ("B1", "B2")):
            divergence[f"{a}_{b}"] = run33_wave_divergence(a, b)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        divergence["error"] = str(exc)
    log(f"RUN33 E2E VERDICT {verdict} " + json.dumps(dict(
        metrics=metrics, quality_ok=quality_ok, profile_ok=profile_ok, speed_above_noise=speed_ok,
        greedy_wave_first_divergence=divergence), sort_keys=True))


def run33_execute(configs):
    global local_model
    best, wave = configs
    wave = dict(wave, arms=("d_gdn_fused_c1", "d_gdn_fused_c8"))
    best_tags = ("A1", "B1", "A2", "B2")
    wave_tags = ("d_gdn_fused_A", "d_gdn_fused_B")
    log(f"RUN33 BUDGET {DEADLINE_S / 60:g} min including setup; {RUN25_CLEANUP_MIN} min for cleanup")
    local_model = best["model"]
    downloaded = left() >= 46 * 60 and download_local_model(*best["download"], local_model, timeout=720) == 0
    run33_result("checkpoint", "OK" if downloaded else "SKIP")
    reason = None
    if not downloaded:
        reason = "checkpoint unavailable or out of budget"
    elif K31 not in PATCHED or sh(f"{PY} {FI}/{K31}.py --check", timeout=90, check=False):
        reason = "K31 install or check failed"
        run33_result("patch", "FAIL", reason=reason)
    else:
        run33_result("patch", "OK", installer=K31, checked=True)
        require_gpu_free(limit=30)
        gate = run33_bench(local_model)
        # Replay both archives even if the synthetic comparison is NO-GO. The diagnostic cannot approve serving.
        run33_bench(local_model, trace=True)
        if gate["status"] != "OK":
            reason = f"canonical gate={gate['status']}"
    if reason:
        for tag in (*best_tags, *wave_tags):
            run33_result(tag, "SKIP", reason=reason)
        run33_compare({})
        return

    bench = run_path(f"{FI}/fastbench.py")
    scrape, keys = bench["scrape"], bench["SPEC"]
    cap = min(8, gate["thresholds"]["marlin"])
    results = {}
    if cap and left() >= 31 * 60 and run31_k30_prepare(best, report=run33_result):
        for i, tag in enumerate(best_tags):
            results[tag] = run33_arm(best, tag, cap, gate, scrape, keys, profile=i >= 2, reserve=(3 - i) * 6)
    else:
        for tag in best_tags:
            results[tag] = run33_result(tag, "SKIP", reason="Marlin cap, K30 build, or budget unavailable")
    run33_compare(results)

    cap = gate["thresholds"]["b12x"]
    if (cap and left() >= 20 * 60 and run22_gate(
            ("patch_vllm_gdn_replay",), "run33_gdn_replay", f"cd {FI} && {PY} test_gdn_replay_bits.py",
            330, reserve_seconds=15 * 60) and run22_gate(
            (GDN_FUSED,), "run33_gdn_fused", f"{PY} {FI}/test_gdn_fused_bits.py --gpu",
            330, required=("PASS GPU GDN fused:",), reserve_seconds=15 * 60)):
        a, b = [run33_arm(wave, tag, cap, gate, scrape, keys, profile=True, reserve=6 if i == 0 else 0)
                for i, tag in enumerate(wave_tags)]
        if a["status"] == b["status"] == "OK":
            ratios = {point: {key: b["points"][point][key] / a["points"][point][key]
                              for key in ("steady_tok_s", "whole_tok_s")} for point in a["points"]}
            profile_ok = a.get("profile") == b.get("profile") == "OK"
            run33_result("d_gdn_fused_AB", "OK" if profile_ok else "INCOMPLETE",
                         b_over_a=ratios, cap=cap, profile_ok=profile_ok)
        else:
            run33_result("d_gdn_fused_AB", "INCOMPLETE", cap=cap)
    else:
        for tag in wave_tags:
            run33_result(tag, "SKIP", cap=cap, reason="positive b12x cap, GDN gates, or budget unavailable")


def run31_execute(configs):
    global ARM_RESERVE_S, local_model
    target = configs[0]["model"]
    try:
        bandwidth = float(json.loads(Path(RUN, "run31_bandwidth.json").read_text())["read_GBps"])
    except (OSError, ValueError, KeyError, TypeError):
        bandwidth = 0
    for cfg in configs:
        for arm in cfg["arms"]:
            artifact = Path(RUN, f"run31_profile_{arm}.json")
            artifact.unlink(missing_ok=True)
            artifact.with_suffix(".md").unlink(missing_ok=True)
    routes = {}
    eligible = []
    log("RUN31 BUDGET 100 min max including setup; reserve 3 min for cleanup; normal benchmarks and Torch first")
    download_ok = False
    if left() >= 16 * 60:
        repo, rev = configs[0]["download"]
        local_model = target
        download_ok = download_local_model(repo, rev, target, timeout=720) == 0
    run31_result("checkpoint", "OK" if download_ok else "SKIP",
                 reason=None if download_ok else "target download unavailable or out of budget")

    def stage(cfg, mode, need_min, reserve_min=0, nsys=None):
        global ARM_RESERVE_S
        tag = cfg["tag"]
        if left() < (need_min + reserve_min + RUN25_CLEANUP_MIN) * 60:
            run31_result(f"{tag}_{mode}", "SKIP", reason="time reserve")
            return {}
        ARM_RESERVE_S = reserve_min * 60
        try:
            found = run31_capture(cfg, mode, nsys)
            run31_result(f"{tag}_{mode}", "OK" if len(found) == len(cfg["arms"]) else "PARTIAL",
                         captures=sorted(found))
            return found
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            run31_result(f"{tag}_{mode}", "FAIL", reason=str(exc))
            return {}
        finally:
            ARM_RESERVE_S = 0

    for cfg, minimum, reserve in zip(configs, (7, 12), (14, 0)):
        missing = set(cfg["needs"]) | {"patch_vllm_run31_profile"}
        missing -= PATCHED
        if not download_ok or missing:
            run31_result(f"{cfg['tag']}_torch", "SKIP",
                         reason="checkpoint or required patches unavailable", missing=sorted(missing))
            continue
        if cfg["tag"] == "best_combo":
            run31_k30_prepare(cfg)
        if cfg["tag"] == "d_gdn_fused":
            if left() < 15 * 60:
                run31_result("d_gdn_fused_torch", "SKIP", reason="time reserve before GDN gates")
                continue
            replay_ok = run22_gate(("patch_vllm_gdn_replay",), "run31_replay",
                                   f"cd {FI} && {PY} test_gdn_replay_bits.py", 330, reserve_seconds=12 * 60)
            fused_ok = replay_ok and run22_gate((GDN_FUSED,), "run31_fused", f"{PY} {FI}/test_gdn_fused_bits.py --gpu",
                                               330, required=("PASS GPU GDN fused:",), reserve_seconds=12 * 60)
            if not fused_ok:
                run31_result("d_gdn_fused_torch", "SKIP", reason="GDN replay or fused bit gate failed")
                continue
        eligible.append(cfg)
        captures = stage(cfg, "torch", minimum, reserve)
        run31_arm_reports(cfg, "torch", captures, bandwidth)

    for cfg in eligible:
        routes[cfg["tag"]] = stage(cfg, "routes", 7)
        run31_arm_reports(cfg, "routes", routes[cfg["tag"]], bandwidth, update_roofline=True)

    nsys = find_nsys() if eligible and left() > 13 * 60 else None
    for cfg in eligible:
        tag = cfg["tag"]
        if not nsys:
            run31_result(f"{tag}_nsys", "SKIP", reason="Nsight unavailable or insufficient time for quick install/capture")
            continue
        found = stage(cfg, "nsys", 9)
        run31_arm_reports(cfg, "nsys", found, bandwidth)
        if found:
            run31_arm_reports(cfg, "routes", routes.get(tag, {}), bandwidth, update_roofline=True)
            trace_prefix = next(iter(found.values()))
            sh(f"gzip -f {trace_prefix}_cuda_gpu_trace.csv {trace_prefix}_cuda_api_trace.csv "
               f"{trace_prefix}_nvtx_pushpop_trace.csv", timeout=75, check=False)

    for cfg in configs:
        for arm in cfg["arms"]:
            path = Path(RUN, f"run31_profile_{arm}.json")
            if not path.is_file():
                run31_result(arm, "SKIP", reason="no profile artifact generated")
                continue
            report = json.loads(path.read_text())
            candidates = [source for source in ("nsys", "torch")
                          if source in report["captures"] and "error" not in report["captures"][source]]
            selected = min(candidates, key=lambda s: len(report["captures"][s]["missing_expected_classes"]),
                           default=None)
            sources = {source: info.get("error", "OK") for source, info in report["captures"].items()}
            if not selected:
                run31_result(arm, "FAIL", sources=sources)
                continue
            capture = report["captures"][selected]
            roof = capture.get("roofline", {})
            for label, row in capture["classes"].items():
                log(f"RUN31 PROFILE {arm} {label} {row['us_per_step']:.3f} {row['pct']:.3f}")
                value = roof.get("classes", {}).get(label, {})
                achieved = value.get("achieved_pct")
                log(f"RUN31 ROOFLINE {arm} {label} bytes_per_step={value.get('bytes_per_step')} "
                    f"ideal_us={value.get('ideal_us')} achieved_pct={achieved}")
            roof_ok = ("modeled_ideal_us" in roof and roof["route_observation_steps"] > 0)
            complete = roof_ok and not capture["missing_expected_classes"]
            run31_result(arm, "OK" if complete else "PARTIAL", source=selected, sources=sources,
                         steps=capture["steps"], step_us=capture["step_us"], graph=capture["graph"],
                         missing_expected_classes=capture["missing_expected_classes"],
                         roofline_error=roof.get("error"), observed_route_steps=roof.get("route_observation_steps"),
                         route_fallback_steps=roof.get("route_fallback_steps"), hbm_ideal_us=roof.get("modeled_ideal_us"),
                         artifact=str(path))


def run31_prune(limit_mb=250, *, plan="RUN31"):
    """Keep results.tgz small for hunt3's download: drop raw Nsight reports first (CSV.gz stay)."""
    files = [p for p in Path(RUN).rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    log(f"{plan} SIZE runs/ {total / 2**20:.1f} MiB before packaging")
    for victim in sorted((p for p in files if p.suffix in (".nsys-rep", ".sqlite", ".csv")),
                         key=lambda p: -p.stat().st_size):
        if total <= limit_mb * 2**20:
            break
        size = victim.stat().st_size
        victim.unlink(missing_ok=True)
        total -= size
        log(f"{plan} PRUNE {victim.name} {size / 2**20:.1f} MiB (results.tgz cap {limit_mb} MiB)")


def profile_run16(configs, patched):
    tags = ("nospec", "dflw_auto", "dflw_conf")
    if "patch_vllm_dflash_width" not in patched or left() < 12 * 60:
        log("SKIP PROFILE - requires width instrumentation and at least 12 min remaining")
        return
    with open(f"{FI}/prompts_smoke.jsonl") as stream:
        fixtures = {item["id"]: item for item in map(json.loads, stream)}
    prompts = [fixtures[name] for name in ("chat1", "prose1")]
    nsys = find_nsys()
    def sanity_ok(backend):
        try:
            return profiler_sanity(backend)
        except (OSError, ValueError, KeyError, csv.Error) as error:
            log("PROFILE SANITY FAILED:", repr(error)[:300])
            return False

    if nsys and not sanity_ok(nsys):
        log("PROFILE SANITY nsys yielded no usable CUDA capture; trying Torch")
        nsys = None
    torch_usable = None
    if not nsys:
        torch_usable = sanity_ok(None)
        if not torch_usable:
            log("SKIP PROFILE - neither profiler produced a tiny-model CUDA capture")
            return
    log("PROFILE using", nsys or "torch.profiler")
    for cfg in configs:
        tag = cfg["tag"]
        if tag not in tags:
            continue
        if any(patch not in patched for patch in cfg.get("needs", [])):
            log("SKIP PROFILE", tag, "- required patch missing")
            continue
        if left() < 12 * 60:
            log("SKIP PROFILE", tag, "- under 12 min left before deadline")
            continue
        try:
            profile_arm(cfg, 8200 + tags.index(tag), nsys, prompts)
        except (OSError, RuntimeError, ValueError) as error:
            log("PROFILE FAILED", tag, repr(error)[:300])
            if nsys and left() > 12 * 60:
                if torch_usable is None:
                    torch_usable = sanity_ok(None)
                if not torch_usable:
                    log("SKIP PROFILE torch fallback - no tiny-model CUDA capture")
                    continue
                log("PROFILE retry with torch.profiler", tag)
                try:
                    profile_arm(cfg, 8200 + tags.index(tag), None, prompts)
                except (OSError, RuntimeError, ValueError) as fallback_error:
                    log("PROFILE FAILED", tag, repr(fallback_error)[:300])


def check_tiny_model():
    sh(f"HF_XET_HIGH_PERFORMANCE=1 {FI}/.venv/bin/hf download Qwen/Qwen3-0.6B --local-dir /content/models/tiny",
       timeout=600)
    tiny_extra = ["--max-model-len", "2048", "--dtype", "bfloat16"]
    if not IS_A100:  # FA2 has no sm_120 SASS; Qwen4 uses its own Triton QSA kernels, so test the runtime via Triton attention
        tiny_extra += ["--attention-config.backend", "TRITON_ATTN"]
    proc, slog, ok = serve("tiny", "/content/models/tiny", tiny_extra, 8099, 900)
    try:
        if ok:
            r = urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:8099/v1/completions", data=json.dumps(
                    {"model": "qwen4", "prompt": "1, 2, 3,", "max_tokens": 8, "temperature": 0}).encode(),
                headers={"Content-Type": "application/json"}), timeout=120).read()
            log("tiny OK:", r[:200])
    finally:
        killgroup(proc); slog.close()
    if not ok:
        raise RuntimeError("tiny-model runtime check failed (see runs/tiny.server.log)")
    if not IS_A100:
        sh(f"cd {FI} && PATH={FI}/.venv/bin:$PATH flashinfer download-kernels", timeout=900, check=False)


def probe_dflash_vocab(patched, vp):
    if vp in patched:
        vocab_probe = """
import torch
from vllm.model_executor.models.qwen3_dflash2 import _FiDFlashVocabShortlist
weight = torch.arange(64 * 16, dtype=torch.float32).view(64, 16).to(torch.bfloat16)
tokens = torch.tensor([3, 3, 4, -1, 0, 5, 6, 8, 9, 3, 10, 11])
shortlists = []
for device in ("cpu", "cuda"):
    head = torch.nn.Linear(16, 64, bias=False, device=device, dtype=weight.dtype)
    head.weight = torch.nn.Parameter(weight.to(device), requires_grad=False)
    shortlist = _FiDFlashVocabShortlist(head, [0, 1], 64, ctx_cap=4)
    shortlist.note_tokens(tokens)
    shortlists.append(shortlist)
cpu, gpu = shortlists
for state in ("shortlist_ids", "in_shortlist", "ctx_cursor"):
    torch.testing.assert_close(getattr(cpu, state), getattr(gpu, state).cpu())
torch.testing.assert_close(cpu.proxy.weight, gpu.proxy.weight.cpu())
print("FI_DFL_VOCAB Triton ring and row copy match CPU")
"""
        if sh(f"{PY} -c {quote(vocab_probe)}", timeout=90, check=False) != 0:
            log("SKIP vocab arms - shortlist CUDA ring check failed")
            patched.discard(vp)


def tune_run21(reserve_s=90):
    stage_end = time.monotonic() + min(24.5 * 60, left() - reserve_s)
    if stage_end <= time.monotonic():
        raise TimeoutError("no time remains for MoE tuning")
    bundle = Path(tempfile.mkdtemp(prefix=f"{PLAN}-moe-", dir=RUN)) / "configs"
    routes = bundle.parent / "routed_ids.json"
    command = (
        f"env -u VLLM_TUNED_CONFIG_FOLDER VLLM_BATCH_INVARIANT=0 FI_BI_M8=0 FI_MOE_ROUTE=0 "
        f"FI_DFL_WIDTH=0 FI_MOE_KERNEL=0 FI_MOE_ROUTE_FI=0 {PY} {FI}/tune_moe.py"
    )
    log("RUN21 STAGE 1:" if PLAN == "run21" else "RUN22A GATE:",
        "collect Qwen routes and tune sm_120 BF16 TritonExperts")
    # Cold vLLM import + CUDA init on the compat userland can take well over a minute.
    sh(f"{PY} {FI}/test_moe_route.py -v", timeout=min(240, max(1, stage_end - time.monotonic())))
    rc = sh(f"{command} --sample-model {quote(MODEL)} --prompts {FI}/prompts_smoke.jsonl "
            f"--routes {quote(str(routes))}", timeout=min(440, max(1, stage_end - time.monotonic())), check=False)
    use_routes = rc == 0 and routes.is_file()
    if not use_routes:
        log(PLAN.upper(), "routing sample unavailable; tuner will use uniform distinct experts")
    require_gpu_free(limit=min(45, max(1, stage_end - time.monotonic())))
    # Leave time for the outer subprocess cleanup and report handling. The
    # tuner has its own shorter hard timeout and owns its worker process group.
    budget = (stage_end - time.monotonic() - 30) / 60
    if budget < 0.5:
        raise TimeoutError("run21 tuning window exhausted")
    route_arg = f" --routes {quote(str(routes))}" if use_routes else ""
    sh(f"exec {command} --require-route-patch --budget-min {budget:.4f} "
       f"--out-dir {quote(str(bundle))}{route_arg}", timeout=budget * 60 + 5)
    report_path = bundle / "tune_moe_report.json"
    report = json.loads(report_path.read_text())
    log(PLAN.upper(), "tuning report", report_path, "routes", report["route_source"],
        "per-M wins", report["improved_sizes"], "BI improvement", report["bi_improved"])
    return bundle, report


def verify_run21_arm(cfg, server_log, trace=True):
    lines = server_log.read_text()
    tag, env = cfg["tag"], cfg["env"]
    triton = cfg.get("extra") == ["--moe-backend", "triton"]
    backend = "TritonExperts" if triton else "FlashInferExperts"
    if not re.search(rf"moe\s*\|\s*40\s*\|\s*{backend}\b", lines):
        raise RuntimeError(f"{tag}: expected 40 layers of {backend}")
    folder = env.get("VLLM_TUNED_CONFIG_FOLDER")
    if folder and f"Using configuration from {folder}/E=256,N=512," not in lines:
        raise RuntimeError(f"{tag}: tuning file was not loaded from {folder}")
    if trace and triton and not re.search(r"FI_MOE_TRACE effective M=[1-8]\b", lines):
        raise RuntimeError(f"{tag}: no small-M Triton MoE invocation recorded")
    route_active = "FI_MOE_ROUTE implicit assignment M=" in lines
    if route_active != (env["FI_MOE_ROUTE"] == "1"):
        raise RuntimeError(f"{tag}: unexpected FI_MOE_ROUTE activation state {route_active}")
    if cfg["spec"] and cfg["spec"]["method"] == "dflash" and (
        "FI_DFL_WIDTH captured target graphs" not in lines or "FI_DFL_VOCAB active" not in lines
    ):
        raise RuntimeError(f"{tag}: auto-width graphs or drafter shortlist missing")


def profile_run21(done, failed):
    def throughput(tag):
        stats = json.loads(Path(RUN, f"{tag}.summary.json").read_text())
        return stats["all"]["tokens_over_decode_time_tps"]

    eligible = {
        tag for tag, cfg in done.items()
        if tag not in failed and cfg.get("ref") not in failed
    }
    best = max(sorted(eligible), key=throughput)
    log("RUN21 PROFILE best parity-eligible arm", best, "tok/s", throughput(best))
    nsys = find_nsys()
    if nsys is None:
        raise RuntimeError("run21 requires Nsight Systems for the final profile")
    with open(f"{FI}/prompts_smoke.jsonl") as stream:
        fixtures = {item["id"]: item for item in map(json.loads, stream)}
    profile_arm(done[best], 8221, nsys, [fixtures["chat1"], fixtures["prose1"]])
    summary_path = Path(RUN, f"{best}.profile.summary.json")
    summary = json.loads(summary_path.read_text())
    for prompt, profile in summary["prompts"].items():
        values = profile["mean_ms"]
        if values["moe_experts_exclusive"] <= 0:
            raise RuntimeError(f"no expert GEMMs categorized in run21 profile for {prompt}")
        log(f"RUN21 MoE {prompt}: {values['moe_exclusive']:.3f} ms/round "
            f"(GEMMs {values['moe_experts_exclusive']:.3f}, routing {values['moe_route_exclusive']:.3f}, "
            f"{profile['n_rounds']} rounds)")


def run22_gate_log(name, command, timeout, *, reserve_seconds=15 * 60):
    output = Path(RUN, f"{name}.log")
    gate_seconds = left() - reserve_seconds
    if gate_seconds <= 0:
        log(name, "SKIP - gate time budget exhausted")
        return -9, ""
    rc = sh(f"({command}) > {quote(str(output))} 2>&1", timeout=min(timeout, gate_seconds), check=False)
    return rc, output.read_text(errors="replace") if output.is_file() else ""


def run22_gate(patches, name, command, timeout, *, required=(), validate=None, reserve_seconds=15 * 60):
    missing = set(patches) - PATCHED
    if missing:
        log(f"{name} SKIP - unavailable patches {sorted(missing)}")
        return False
    rc, output = run22_gate_log(name, command, timeout, reserve_seconds=reserve_seconds)
    failure = f"rc={rc}" if rc else next((f"missing {line!r}" for line in required if line not in output), None)
    if failure is None and validate:
        failure = validate(output)
    if failure:
        for patch in patches:
            PATCHED.discard(patch)
        log(f"{name} FAIL - {failure}; SKIP dependent arms {patches} (runs/{name}.log)")
        return False
    log(f"{name} PASS (runs/{name}.log)")
    return True


def route_fi_spills(output):
    spills = re.findall(
        r"Function properties for (fi_route_(?:fused|topk)_v1)\s*\n[^\n]*?"
        r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", output
    )
    return {kernel: (stores, loads) for kernel, stores, loads in spills}


def check_route_fi_gate(output):
    for line in output.splitlines():
        if line.startswith("INFO: bench"):
            log(line)
    # The test captures mutant subprocess output and reports their named failures on MUTANT lines.
    if re.search(r"(?m)^\s*CHECK FAILED\b", output):
        return "CHECK FAILED outside mutant subprocesses"
    return None


def check_c12_gate(output):
    table = output.partition("M  cublas_linear  c12_bf16  c12_argmax  c12_bf16+argmax")[2]
    rows = re.findall(r"(?m)^ *([1-8]) +([\d.]+) +[\d.]+ +([\d.]+) +[\d.]+ *$", table)
    # test_c12_head.py _run_full_shape times M in (1, 2, 4, 5, 8); it prints no M=3/6/7 rows.
    if [m for m, _, _ in rows] != list("12458"):
        return "missing c12 benchmark rows for M=1,2,4,5,8"
    for m, stock, argmax in rows:
        if not float(argmax) < float(stock) or float(argmax) > 530:
            return f"M={m} c12_argmax={argmax} us, cublas_linear={stock} us"


def check_sm120_sweep(output):
    table = output.partition("M,stock_step_us,plans_step_us")[2]
    rows = re.findall(r"(?m)^(\d+|BI\(M=8 for all widths\)),([\d.]+),([\d.]+)$", table)
    times = {m: (float(stock), float(plans)) for m, stock, plans in rows}
    if "bit mismatch" in output:
        return "bit mismatch"
    for m in ("5", "6", "7", "8", "BI(M=8 for all widths)"):
        if m not in times:
            return f"missing SM120 sweep row {m}"
        stock, plans = times[m]
        if plans > stock:
            return f"{m}: plans_step_us={plans} > stock_step_us={stock}"


def run22_gates(vp):
    log(PLAN.upper(), "GATE stage")
    probe_dflash_vocab(PATCHED, vp)
    unpacked = sh(f"mkdir -p {FI}/engine && tar xzf {FI}/engine.tgz -C {FI}/engine",
                  timeout=120, check=False) == 0
    cubin_patch = MOE_FI if PLAN == "run22a" else C12_HEAD
    nvcc = f"cd {FI}/engine && /usr/local/cuda/bin/nvcc -O3 -cubin -gencode arch=compute_120a,code=sm_120a"
    if not unpacked:
        PATCHED.discard(cubin_patch)
        log("GATE engine.tgz extraction failed; SKIP dependent arms", cubin_patch)
    if cubin_patch in PATCHED:
        rc, output = run22_gate_log("fi_kernels_v2_nvcc",
                                  f"{nvcc} -Xptxas -v -o kernels/fi_kernels_v2_sm120a.cubin "
                                  "kernels/fi_kernels_v2.cu", 180)
        for block in re.findall(r"(?m)^.*(?:gemv_mma2_c12_(?:bf16|argmax)|c12_greedy_verify_v2).*\n"
                                r"(?:[^\n]*\n){0,2}", output):
            log(block.rstrip())
        if rc:
            PATCHED.discard(cubin_patch)
            log(f"GATE fi_kernels_v2 nvcc failed rc={rc}; SKIP dependent arms {cubin_patch}")
    if PLAN == "run22a":
        moe_ok = run22_gate((MOE_FI,), "moe_fi_gate",
                            f"{PY} {FI}/test_moe_fi.py --cubin {V2_CUBIN} --mutants", 900,
                            required=("ALL FI_MOE_KERNEL=fi TESTS PASSED", "MUTANTS: 6/6 killed"))
        if not moe_ok:
            PATCHED.discard(ROUTE_FI)
            log("route_fi_gate SKIP - requires MoE fi Gate 0")
        elif ROUTE_FI in PATCHED:
            rc, output = run22_gate_log("fi_route_nvcc", f"{nvcc} -Xptxas -v "
                                       "-o kernels/fi_route_sm120a.cubin kernels/fi_route.cu", 120)
            spills = route_fi_spills(output)
            if rc or spills != {"fi_route_fused_v1": ("0", "0"), "fi_route_topk_v1": ("0", "0")}:
                PATCHED.discard(ROUTE_FI)
                log(f"route_fi_gate FAIL - nvcc rc={rc}, ptxas spills={spills}; SKIP routed fi arms")
            else:
                run22_gate((ROUTE_FI,), "route_fi_gate",
                           f"FI_MOE_CUBIN={V2_CUBIN} {PY} {FI}/test_moe_route_fi.py "
                           f"--gpu-only --cubin {ROUTE_CUBIN} --mutants", 900,
                           required=("ALL FI_MOE_ROUTE_FI KERNEL TESTS PASSED", "PASS: installed fused:",
                                     "PASS: installed topk:", "ALL FI_MOE_ROUTE_FI INSTALLED-PATH TESTS PASSED",
                                     "MUTANTS: 12/12 killed", "FI_MOE_ROUTE_FI GPU GATE PASSED"),
                           validate=check_route_fi_gate)
        else:
            log("route_fi_gate SKIP - route patch unavailable")
        if MOE_ROUTE in PATCHED:
            try:
                bundle, _ = tune_run21(reserve_s=15 * 60)
                return {"VLLM_TUNED_CONFIG_FOLDER": str(bundle / "per_m")}
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                PATCHED.discard(MOE_ROUTE)
                log("tune_moe FAIL - SKIP tuned Triton arm:", repr(error)[:300])
        else:
            log("tune_moe SKIP - tuning route patch unavailable")
        return {}

    # Cheapest gates first (MTP probe ~1 min, SM120 sweep ~3-6 min), so a slow c12 or HC gate cannot starve them.
    mtp_vocab_probe = """
import torch
from vllm.models.qwen4_exp.nvidia.mtp import _FiMTPVocabShortlist
H, V = 64, 256
toks = torch.tensor([3, 3, 200, -1, 0, 201, 202, 203, 204, 200, 205, 206, 207])
def heads(dev):
    bf = torch.nn.Linear(H, V, bias=False, device=dev, dtype=torch.bfloat16)
    bf.weight = torch.nn.Parameter((torch.arange(V * H).view(V, H) % 97 / 97.0).to(dev, torch.bfloat16), requires_grad=False)
    fp = torch.nn.Module()
    fp.weight = torch.nn.Parameter(((torch.arange(V * H).view(V, H) % 13) - 6.0).to(torch.float8_e4m3fn).t().to(dev), requires_grad=False)
    fp.weight_scale = torch.nn.Parameter((torch.arange(V).view(V, 1) / V + 0.5).to(dev), requires_grad=False)
    fp.embedding_dim, fp.num_embeddings_per_partition, fp.quant_method = H, V, None
    return bf, fp
out = {}
for dev in ("cpu", "cuda"):
    bf, fp = heads(dev)
    s_bf = _FiMTPVocabShortlist(bf, [0, 1], V, ctx_cap=4); s_bf.warmup_cuda_kernels(); s_bf.note_tokens(toks)
    s_fp = _FiMTPVocabShortlist(fp, [0, 1], V, ctx_cap=4); s_fp.warmup_cuda_kernels(); s_fp.note_tokens(toks)
    out[dev] = (s_bf, s_fp)
(cb, cf), (gb, gf) = out["cpu"], out["cuda"]
for a, b in ((cb, gb), (cf, gf)):
    for st in ("shortlist_ids", "in_shortlist", "ctx_cursor"):
        torch.testing.assert_close(getattr(a, st), getattr(b, st).cpu())
torch.testing.assert_close(cb.proxy.weight, gb.proxy.weight.cpu())
assert torch.equal(cf.proxy.weight.view(torch.uint8), gf.proxy.weight.cpu().view(torch.uint8))
assert gf.proxy.weight.stride() == (1, H)
torch.testing.assert_close(cf.proxy.weight_scale, gf.proxy.weight_scale.cpu())
h = torch.randn(2, H, dtype=torch.bfloat16)
torch.testing.assert_close(cb.scatter_to_full_logits(cb.compute_logits(h)),
                           gb.scatter_to_full_logits(gb.compute_logits(h.cuda())).cpu(), rtol=2e-2, atol=5e-2)
print("FI_MTP_VOCAB Triton ring, bf16 + fp8 raw row copy, and scatter match CPU")
"""
    run22_gate((MTP_VOCAB,), "mtp_vocab_gate", f"{PY} -c {quote(mtp_vocab_probe)}", 90,
               required=("FI_MTP_VOCAB Triton ring, bf16 + fp8 raw row copy, and scatter match CPU",))
    # run22_gate discards both patches on failure: every plans arm also sets FI_BI_NOPAD or is its reference.
    run22_gate((SM120_PLANS, BI_NOPAD), "sm120_gate",
               f"cd {FI} && {PY} test_sm120_plans.py --cuda --sweep", 900, validate=check_sm120_sweep)
    run22_gate((C12_HEAD,), "c12_head_gate",
               f"{PY} {FI}/test_c12_head.py --gpu-only --cubin {V2_CUBIN} --mutants", 1200,
               required=("ALL FI_C12_HEAD=1 TESTS PASSED", "PASS: all 8 kernel mutants killed"),
               validate=check_c12_gate)
    run22_gate((HC_FUSE,), "hc_fuse_gate", f"{PY} {FI}/test_hc_fuse.py --gpu-only --bench", 1800,
               required=("GPU GATE PASSED",))
    return {}


def verify_run22_arm(cfg, server_log):
    lines = server_log.read_text(errors="replace")
    tag, env, spec = cfg["tag"], cfg["env"], cfg["spec"]
    required, forbidden = [], []
    fi = env.get("FI_MOE_KERNEL") == "fi"
    route = env.get("FI_MOE_ROUTE_FI", "0")
    if fi and tag != "nospec_fi_on_flashinfer":
        required += [r"moe\s*\|\s*40\s*\|\s*TritonExperts\b",
                     "FI_MOE_KERNEL=fi active: loaded", r"FI_MOE_KERNEL=fi dispatch M=1\b"]
        forbidden += ["FI_MOE_KERNEL=fi fallback to stock MoE", "requires --moe-backend triton",
                      r"FI_MOE_TRACE effective M=[1-8]\b"]
        if spec:
            required += [r"FI_MOE_KERNEL=fi dispatch M=[2-8]\b", "FI_DFL_WIDTH captured target graphs",
                         "FI_DFL_VOCAB active"]
    else:
        verify_run21_arm(cfg, server_log, trace=PLAN == "run22a" and MOE_ROUTE in PATCHED)
        if fi:
            required.append("requires --moe-backend triton")
            forbidden.append("FI_MOE_KERNEL=fi dispatch")
        elif tag == "nospec_triton_fi_unset":
            forbidden.append("FI_MOE_KERNEL=fi")
    if route in ("1", "topk"):
        mode = "fused" if route == "1" else route
        required += [f"FI_MOE_ROUTE_FI active: mode={mode}", r"FI_MOE_ROUTE_FI dispatch M=1\b",
                     "FI_MOE_ROUTE_FI union hand-off M="]
        if spec:
            required.append(r"FI_MOE_ROUTE_FI dispatch M=[2-8]\b")
        forbidden.append("FI_MOE_ROUTE_FI fallback to stock routing")
    if env.get("FI_C12_HEAD") == "1":
        freed = "False reason=shared_module:" if spec else "True"
        required += [rf"FI_C12_HEAD=1 ready: shape=\(248320, 2048\).*bf16_freed={freed}",
                     "FI_C12_HEAD first_dispatch mode=argmax"]
    if env.get("FI_HC_FUSE") == "1" and lines.count("FI_HC_FUSE active") != 1:
        raise RuntimeError(f"{tag}: expected one FI_HC_FUSE active line from the TP1 worker")
    if env.get("FI_SM120_PLANS") == "1":
        required.append("FI_SM120_PLANS active")
    if env.get("FI_MTP_VOCAB") == "32768":
        required += [r"FI_MTP_VOCAB loaded 32768 base tokens \(vocab=248320,",
                     r"FI_MTP_VOCAB active: base=32768 ctx=1024 padded=33792 / vocab=248320 "
                     r"head_dtype=torch\.float8_e4m3fn quant=Fp8PtpcOnlineLinearMethod"]
    elif tag == "mtp3_dhfp8":
        forbidden.append(r"FI_MTP_VOCAB (?:loaded|active):?")
    if spec and spec["method"] == "mtp":
        forbidden.append(r"jit_monitor[^\n]*_fi_mtp_vocab_")
    for pattern in required:
        if not re.search(pattern, lines):
            raise RuntimeError(f"{tag}: missing required server log pattern {pattern!r}")
    for pattern in forbidden:
        if re.search(pattern, lines):
            raise RuntimeError(f"{tag}: forbidden server log pattern {pattern!r}")


def run22_arms(configs):
    for cfg in configs:
        # Negative controls need their own same-install references. Admit only a complete pair.
        if cfg.get("optional_pair") and all(n in PATCHED for n in cfg["needs"]):
            if left() < (2 * RUN22_ARM_MIN + 3) * 60:
                log("SKIP", cfg["tag"], "and", cfg["optional_pair"], "- insufficient time for both negative-control arms")
                continue
        yield cfg


def profile_run22(done, exact_results):
    preferred = (("dflw_auto_vocab_body_fi_rfi", "dflw_auto_vocab_body_fi") if PLAN == "run22a" else
                 ("dflw_auto_vocab_body_c12h", "dflw_auto_vocab_body_hcf", "dflw_auto_vocab_body_a_plans",
                  "dflw_auto_vocab_body_bi_c12h", "dflw_auto_vocab_body_bi_hcf"))
    tags = [tag for tag in preferred if tag in done and ("ref" not in done[tag] or exact_results.get(tag))]
    if not tags or left() < 10 * 60:
        log("SKIP PROFILE - requires a completed profile candidate and at least 10 min remaining")
        return
    nsys = find_nsys()
    if nsys is None:
        log("SKIP PROFILE - Nsight Systems unavailable")
        return
    fixtures = {item["id"]: item for item in map(json.loads, Path(FI, "prompts_smoke.jsonl").read_text().splitlines())}
    for i, tag in enumerate(tags if PLAN == "run22a" else tags[:1]):
        if left() < 10 * 60:
            log("SKIP PROFILE", tag, "- under 10 min remaining")
            break
        try:
            profile_arm(done[tag], 8222 + i, nsys, [fixtures["chat1"], fixtures["prose1"]])
        except (OSError, RuntimeError, ValueError) as error:
            log("PROFILE FAILED", tag, repr(error)[:300])


def log_run22_metrics(tag, spec):
    rows = [json.loads(line) for line in Path(RUN, f"{tag}.jsonl").read_text().splitlines()]
    decode_s = sum(row["e2e_s"] - row["ttft_s"] for row in rows)
    rounds = sum(row["spec"]["spec_decode_num_drafts"] for row in rows if row["spec"]) if spec else sum(
        max(0, row["out_tokens"] - 1) for row in rows)
    peak = None
    fb_col = None
    for line in Path(RUN, f"{tag}.dmon.txt").read_text().splitlines():
        if line.startswith("#") and "fb" in line.split():
            fb_col = line.lstrip("#").split().index("fb")
        if not line.startswith("#") and fb_col is not None:
            values = line.split()
            if len(values) > fb_col and values[fb_col].isdigit():
                peak = max(peak or 0, int(values[fb_col]))
    stats = json.loads(Path(RUN, f"{tag}.summary.json").read_text())["all"]
    log(f"RUN22 METRICS {tag}: tps={stats['tokens_over_decode_time_tps']} accept_len={stats['accept_len']} "
        f"median_ttft_ms={stats['median_ttft_ms']} mean_round_ms={1000 * decode_s / rounds if rounds else None} "
        f"sampled_peak_gpu_mib={peak}")


local_model = None
bf16_ready = False
engine_ready = False
engine_reports = (("bf16_all", "bf16", (1, 2, 3, 4)), ("bf16_k7", "bf16", (7,)), ("fp8_k3", "fp8", (3,)))

try:
    for name, b64 in FILES.items():  # noqa: F821  (injected by build_launcher.py)
        path = Path(FI, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(b64))
    if PLAN == "run19" and "prompts_copy.jsonl" not in FILES:
        raise RuntimeError("run19 requires FI_EXTRA_VM=prompts_copy.jsonl in build_launcher.py")
    if PLAN == "run20" and not {"draft_vocab_32768.txt", "prompts_copy.jsonl"} <= FILES.keys():
        raise RuntimeError("run20 requires FI_EXTRA_VM=draft_vocab_32768.txt,prompts_copy.jsonl in build_launcher.py")
    if PLAN == "run23" and not {"draft_vocab_32768.txt", "qual_ref_bf16.jsonl"} <= FILES.keys():  # noqa: F821
        raise RuntimeError("run23 requires FI_EXTRA_VM=qual_ref_bf16.jsonl,draft_vocab_32768.txt in build_launcher.py")
    if RUN25:
        required_files = {"draft_vocab_32768.txt", "qual_ref_bf16.jsonl", "qualbench.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"run25 launcher missing {sorted(required_files - FILES.keys())}")
    if RUN33:
        required_files = {"fixtures/ninfer_jsonl.json", "prompts_smoke.jsonl", "fastbench.py", "concbench.py",
                          "qualbench.py", "qual_ref_bf16.jsonl.gz", "draft_vocab_65536.txt",
                          "test_gdn_fused_bits.py", "test_gdn_replay_bits.py", "fi_gdn_fused.py",
                          "fi_k30.py", "fi_wq_skinny.cu", f"{K30}.py", f"{K31}.py", "vm/test_k31.py",
                          "fi_k31.py", "vm/patch_vllm_k31.py",
                          "engine/kernels/fi_k31.py", "engine/kernels/fi_moe_k31.cu", "run31_profile.py",
                          "prof_summary.py", "patch_vllm_run31_profile.py",
                          *(f"routes/{name}.gz" for name in RUN33_TRACES)}
        missing = required_files - FILES.keys()  # noqa: F821 (injected by build_launcher.py)
        if missing:
            raise RuntimeError(f"run33 launcher missing {sorted(missing)}")
        for name in ("qual_ref_bf16.jsonl", *(f"routes/{name}" for name in RUN33_TRACES)):
            Path(FI, name).write_bytes(gzip.decompress(Path(FI, f"{name}.gz").read_bytes()))
        sys.path.insert(0, FI)  # run_path(run31_profile.py) imports the adjacent prof_summary
        os.environ.update(FI_K31="0", FI_K31_KEEP_SOURCE="0", FI_K30="0", FI_K32_HC="0", FI_K32_QSA="0",
                          FI_HC_QUANT="off", FI_HC_FUSE="0", VLLM_BATCH_INVARIANT="0",
                          FI_PROFILE_RANGES="", FI_RUN31_ROUTES="")
        os.environ.pop("FI_K31_CUBIN", None)
    elif RUN40:
        required_files = {
            "fixtures/ninfer_jsonl.json", "fixtures/basalt_bench.json", "concbench.py", "fastbench.py",
            "basaltbench.py", "qualbench.py", "qual_ref_bf16.jsonl.gz", "draft_vocab_65536.txt",
            "fi_k30.py", "fi_wq_skinny.cu", "fi_moe_align1cta.py", "patch_vllm_run40.py",
            "run40_hc_int8g64.py", "run40_hc_gate.py", "run39_hc_quant.py", "run39_hc_gate.py",
            "vm/test_k30.py", "hc_reference.py", "engine/kernels/fi_k30.py",
        }
        if missing := required_files - FILES.keys():  # noqa: F821 (build_launcher.py)
            raise RuntimeError(f"run40 launcher missing {sorted(missing)}")
        Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
        os.environ.update(FI_K30="0", FI_K31="0", FI_K32_HC="0", FI_K32_QSA="0", FI_HC_QUANT="off",
                          FI_HC_FUSE="0", FI_HC_INT8G64="0", VLLM_BATCH_INVARIANT="0",
                          **{flag: "0" for flag, _ in RUN36_PATCHES.values()})
        for flag in ("FI_GDN_OVERLAP_MAX_REQS", "FI_K31_CUBIN"):
            os.environ.pop(flag, None)
    elif RUN39:
        required_files = {
            "fixtures/basalt_bench.json", "qualbench.py", "qual_ref_bf16.jsonl.gz",
            "draft_vocab_65536.txt", "fi_k30.py", "fi_wq_skinny.cu", "fi_moe_align1cta.py",
            "patch_vllm_run39.py", "run39_capture.py", "run39_hc_quant.py", "run39_hc_gate.py",
            "run39_marlin.py", "run39_replay.py", "run39_requests.py", "vm/test_k30.py", "vm/test_k31.py",
            "hc_reference.py", "engine/kernels/fi_k31.py", "engine/kernels/fi_k30.py",
        }
        if missing := required_files - FILES.keys():  # noqa: F821 (build_launcher.py)
            raise RuntimeError(f"run39 launcher missing {sorted(missing)}")
        Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
        os.environ.update(FI_K30="0", FI_K31="0", FI_K32_HC="0", FI_K32_QSA="0", FI_HC_QUANT="off",
                          FI_HC_FUSE="0", VLLM_BATCH_INVARIANT="0",
                          **{flag: "0" for flag, _ in RUN36_PATCHES.values()})
        for flag in ("FI_RUN39_ROUNDS", "FI_RUN39_ALT", "FI_RUN39_ROUTES", "FI_RUN39_HC",
                     "FI_GDN_OVERLAP_MAX_REQS", "FI_K31_CUBIN"):
            os.environ.pop(flag, None)
    elif RUN34 or RUN35 or RUN36 or RUN37 or RUN38:
        required_files = {"fixtures/ninfer_jsonl.json", "concbench.py", "fastbench.py", "prompts_smoke.jsonl",
                          "qualbench.py", "qual_ref_bf16.jsonl.gz", "draft_vocab_65536.txt",
                          "test_gdn_fused_bits.py", "test_gdn_replay_bits.py", "fi_gdn_fused.py",
                          "fi_k30.py", "fi_wq_skinny.cu", f"{K30}.py", f"{GDN_FUSED}.py",
                          "patch_vllm_gdn_replay.py", "patch_vllm_dflash.py", "patch_vllm_dflash_head.py",
                          "patch_vllm_dflash_body.py", "patch_vllm_dflash_vocab.py", "patch_vllm_dflash_width.py"}
        if RUN35 or RUN36 or RUN37 or RUN38:
            required_files.update(("basaltbench.py", "fixtures/basalt_bench.json"))
        if RUN37:
            required_files.update({"test_moe_rowmask.py", "test_gdn_overlap_bits.py", "test_moe_align1cta_output.py",
                                   "fi_moe_align1cta.py", *(f"{patch}.py" for patch in RUN37_PATCHES.values())})
        if RUN38:
            required_files.update({"test_gdn_overlap_bits.py", f"{RUN37_PATCHES['overlap']}.py"})
        if RUN36 or RUN38:
            required_files.update({"test_hc_triton120.py", "test_moe_align1cta_output.py", "test_moe_align1cta.py",
                                   "test_dflash_ctxkv.py", "fi_moe_align1cta.py",
                                   *(f"{patch}.py" for _, patch in RUN36_PATCHES.values()),
                                   *(f"routes/{name}.gz" for name in RUN33_TRACES)})
        if missing := required_files - FILES.keys():  # noqa: F821 (injected by build_launcher.py)
            raise RuntimeError(f"{PLAN} launcher missing {sorted(missing)}")
        Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
        os.environ.update(FI_K30="0", FI_K31="0", FI_K32_HC="0", FI_K32_QSA="0",
                          FI_HC_QUANT="off", FI_HC_FUSE="0")
        if RUN36 or RUN38:
            for name in RUN33_TRACES:
                Path(FI, "routes", name).write_bytes(gzip.decompress(Path(FI, "routes", f"{name}.gz").read_bytes()))
            os.environ.update({flag: "0" for flag, _ in RUN36_PATCHES.values()})
            os.environ["VLLM_BATCH_INVARIANT"] = "0"
        if RUN38:
            os.environ.pop("FI_GDN_OVERLAP_MAX_REQS", None)
    elif RUN32:
        required_files = {"fixtures/ninfer_jsonl.json", "concbench.py", "fastbench.py", "prompts_smoke.jsonl",
                          "qualbench.py", "qual_ref_bf16.jsonl.gz", "draft_vocab_65536.txt",
                          "test_gdn_fused_bits.py", "test_gdn_replay_bits.py", "fi_gdn_fused.py",
                          "fi_k30.py", "fi_wq_skinny.cu", f"{K30}.py", f"{K32}.py",
                          "engine/kernels/fi_k30.py", "engine/kernels/fi_k32.py",
                          "engine/kernels/fi_wq_skinny.cu", "vm/test_k30.py",
                          "vm/test_k32.py", "reference/kernel32/hc_reference.py"}
        missing = required_files - FILES.keys()  # noqa: F821 (injected by build_launcher.py)
        if missing:
            raise RuntimeError(f"run32 launcher missing {sorted(missing)}")
        Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
        os.environ.update(FI_K30="0", FI_K32_HC="0", FI_K32_QSA="0", FI_HC_QUANT="off", FI_HC_FUSE="0")
    elif RUN31:
        required_files = {"run31_profile.py", "prof_summary.py", "fixtures/ninfer_jsonl.json",
                          "concbench.py", "draft_vocab_65536.txt", "test_gdn_fused_bits.py",
                          "test_gdn_replay_bits.py", "fi_gdn_fused.py", "patch_vllm_run31_profile.py",
                          "fi_k30.py", "fi_wq_skinny.cu", f"{K30}.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"run31 launcher missing {sorted(required_files - FILES.keys())}")
        os.environ["FI_K30"] = "0"  # only the best_combo recipe enables K30, through its own env
    elif RUN30:
        required_files = {"draft_vocab_65536.txt", "qual_ref_bf16.jsonl.gz", "qualbench.py", "test_k30.py",
                          "fi_k30.py", "fi_wq_skinny.cu", f"{K30}.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"run30 launcher missing {sorted(required_files - FILES.keys())}")
        Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
        os.environ["FI_K30"] = "0"
        log(f"RUN30 G4 C=1 cap={DEADLINE_S / 60:g} min; teacher-forced reference is bundled run25 q_bf16")
        log(f"RUN30 ESTIMATE setup=15 gate={RUN30_GATE_MIN} bench={RUN30_BENCH_MIN} "
            f"NVFP4_download={RUN30_DOWNLOAD_MIN} A1_B1_A2_B2={4 * RUN30_ARM_MIN} "
            f"optional_C={RUN30_ARM_MIN} cleanup={RUN25_CLEANUP_MIN} min")
    elif RUN28:
        required_files = {"draft_vocab_32768.txt", "draft_vocab_65536.txt", "qual_ref_bf16.jsonl", "qualbench.py",
                          "engine.tgz", "bench_hc_marlin.py", "run28_nvfp4_dense.py",
                          "test_c12_head.py", "test_c12_numpy_roundtrip.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"run28 launcher missing {sorted(required_files - FILES.keys())}")
        log("RUN28 G4 C=1, deadline", DEADLINE_S / 60, "min; BF16 reference with bundled fallback")
    elif PUBLIC_PLANS:
        required_files = ({"draft_vocab_32768.txt", "draft_vocab_65536.txt", "qual_ref_bf16.jsonl", "qualbench.py",
                           "engine.tgz", "test_moe_fi.py"} if RUN26 else
                          {"fixtures/ninfer_jsonl.json", "concbench.py", "test_gdn_replay_bits.py"})
        if RUN29_FAMILY:
            required_files |= {"qualbench.py", "qual_ref_bf16.jsonl.gz", "test_gdn_fused_bits.py",
                               "test_dflash_struct.py", "fi_gdn_fused.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"{PLAN} launcher missing {sorted(required_files - FILES.keys())}")
        if RUN29_FAMILY:
            Path(FI, "qual_ref_bf16.jsonl").write_bytes(gzip.decompress(Path(FI, "qual_ref_bf16.jsonl.gz").read_bytes()))
            log(f"{PLAN.upper()} G4 deadline {DEADLINE_S / 60:g} min; teacher-forced reference is bundled run25 q_bf16")
    if PLAN == "run21":
        required_files = {"draft_vocab_32768.txt", "tune_moe.py", "test_moe_route.py", "prof_summary.py"}
        if required_files - FILES.keys():
            raise RuntimeError(f"run21 FI_EXTRA_VM missing {sorted(required_files - FILES.keys())}")
    if RUN22:
        width_patch = base64.b64decode(FILES.get("patch_vllm_dflash_width.py", ""))
        width_fixed = b"request_width_hist" in width_patch and b"history.next_probe += 32" in width_patch
        log(PLAN.upper(), f"G4 BF16 C=1, deadline {DEADLINE_S / 60:g} min, FI_DFL_BODY=fp8 on DFlash arms")
        log("FI_DFL_WIDTH=auto:", "updated default (bounded wider probes, timing floors, request histograms)"
            if width_fixed else "original default")

    # 0. preflight
    GPU = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True,
                         capture_output=True, text=True).stdout.strip()
    ram = int(subprocess.run("free -g | awk '/Mem:/{print $7}'", shell=True, capture_output=True, text=True).stdout or 0)
    disk = int(subprocess.run("df -BG --output=avail /content | tail -1 | tr -dc 0-9", shell=True, capture_output=True,
                              text=True).stdout or 0)
    log("PREFLIGHT gpu:", GPU, "| ram avail GB:", ram, "| disk avail GB:", disk)
    IS_A100 = "A100" in GPU
    if TIMED_PLAN and "RTX PRO 6000" not in GPU:
        raise RuntimeError(f"{PLAN} requires a G4 RTX PRO 6000 VM")
    if ram < 70:
        raise RuntimeError("preflight: need >=70 GB RAM")
    if not LOCAL_MODELS and disk < 140:
        raise RuntimeError("preflight: need >=140 GB disk")

    # 1. pinned install
    if RUN36 or RUN37 or RUN38 or RUN39 or RUN40:
        ARM_RESERVE_S = max(0, left() - (RUN25_CLEANUP_MIN + (11 if RUN40 else 23)) * 60)
    sh("pip -q install uv", timeout=300)
    sh("uv --version", check=False)
    sh(f"cd {FI} && (test -x .venv/bin/python || uv venv --python 3.12 .venv) && "
       f"uv pip install --python {FI}/.venv/bin/python --pre 'vllm=={VLLM_VER}' 'torch==2.14.0+cu132' "
       f"--extra-index-url https://wheels.vllm.ai/{VLLM_COMMIT}/cu132 "
       f"--extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match "
       f"hf_xet huggingface_hub > {FI}/uv_install.log 2>&1; rc=$?; grep -vE '^ [+-] ' {FI}/uv_install.log | tail -25; "
       f"exit $rc", timeout=1800)
    sh(f"{FI}/.venv/bin/python -m pip --version >/dev/null 2>&1; ls {FI}/.venv/lib/python3.12/site-packages | "
       f"grep -iE '^(vllm|torch)' | head", check=False)
    sh(f"{PY} -c 'import vllm,torch,importlib; assert vllm.__version__==\"{VLLM_VER}\", vllm.__version__; "
       f"importlib.import_module(\"vllm.models.qwen4_exp\"); "
       f"print(\"vllm\",vllm.__version__,\"torch\",torch.__version__,\"cuda\",torch.version.cuda)'", timeout=600)
    # sm_120 (G4): the nightly's CUDA 13.2 PTX cannot be JIT-compiled by the R580 (CUDA 13.0) driver. Use NVIDIA's CUDA
    # forward-compatibility userland (cuda-compat-13-2) for every GPU process. A100 has native sm_80 SASS: not needed.
    if not IS_A100 and os.environ.get("FI_COMPAT", "1") == "1":
        deb = "cuda-compat-13-2_595.91.07-1ubuntu1_amd64.deb"
        sh(f"cd /tmp && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/{deb} && "
           f"dpkg -x {deb} /opt/compat && ls /opt/compat/usr/local/cuda-13.2/compat", timeout=300, check=False)
        cdir = "/opt/compat/usr/local/cuda-13.2/compat"
        if os.path.isdir(cdir):
            os.environ["LD_LIBRARY_PATH"] = cdir + ":" + os.environ.get("LD_LIBRARY_PATH", "")
            sh(f"{PY} -c 'import torch; x=torch.ones(1,device=\"cuda\"); print(\"compat cuda ok\", "
               f"torch.cuda.get_device_name(0), (x+1).item())'", timeout=300, check=False)
    # 1b. optional vLLM source patches (embedded by build_launcher from vm/patch_vllm_*.py). Each is idempotent and
    # fails loudly on a missing anchor; configs that need a patch are skipped if it did not apply.
    PATCHED = set()
    for pf in sorted(n for n in FILES if n.startswith("patch_vllm_") and n.endswith(".py")):  # noqa: F821
        rc = sh(f"{PY} {FI}/{pf}", timeout=300, check=False)
        log(f"PATCH {pf}: {'OK' if rc == 0 else f'FAILED rc={rc}'}")
        if rc == 0:
            PATCHED.add(pf[:-3])
    if RUN36 or RUN37 or RUN38 or RUN39 or RUN40:
        ARM_RESERVE_S = 0
        # Run36 skips check_tiny_model, which is where `flashinfer download-kernels` runs. Without the
        # cubin and JIT-cache wheels a fresh G4 VM logs "FlashInfer kernels are disabled",
        # so the FlashInfer drafter cannot start and D0 loses the FlashInfer sampler used in run 34.
        sh(f"cd {FI} && PATH={FI}/.venv/bin:$PATH flashinfer download-kernels", timeout=120 if RUN40 else 600, check=False)
    if PLAN != "run13e" and not (RUN36 or RUN37 or RUN38 or RUN39 or RUN40):
        bw_cmd = f"{PY} {FI}/bwtest.py"
        if RUN31:
            bw_cmd += f" > {RUN}/run31_bandwidth.json && cat {RUN}/run31_bandwidth.json"
        sh(bw_cmd, timeout=300, check=False)

        if not RUN22:
            check_tiny_model()

    # 3. pinned download + completeness check
    bf16_ready = not (RUN29_FAMILY or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40)
    marker = f"{MODEL}/.complete_{MODEL_REV}"
    if not (RUN29_FAMILY or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40) and not os.path.exists(marker):
        t = time.time()
        repo = "Qwen/Qwen4-35B-A3B"
        if LOCAL_MODELS:
            rc = download_local_model(repo, MODEL_REV, MODEL)
            bf16_ready = rc == 0
            if not bf16_ready:
                log("SKIP BF16 arms - checkpoint download rc=", rc)
                if rc != 75:
                    drop_local_model(MODEL)
        else:
            sh(f"HF_XET_HIGH_PERFORMANCE=1 {FI}/.venv/bin/hf download {repo} --revision {MODEL_REV} "
               f"--local-dir {MODEL}", timeout=3600)
        if bf16_ready:
            idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))
            missing = [s for s in set(idx["weight_map"].values()) if not os.path.exists(f"{MODEL}/{s}")]
            if missing:
                raise RuntimeError(f"download incomplete: {missing[:5]}")
            open(marker, "w").write("ok"); log(f"download done in {time.time()-t:.0f}s")
    if not (RUN29_FAMILY or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40):
        sh(f"du -sh {MODEL}; free -g; df -h /content", check=False)

    # 4. configs (nospec repeated last = determinism baseline + order check). Strict BF16 forced on every config.
    MAXLEN = os.environ.get("FI_MAXLEN", "4096")
    def mtp(k, dh=None):
        c = {"method": "mtp", "num_speculative_tokens": k, "index_share_for_mtp_iteration": True}
        if dh:
            c["draft_lm_head_quantization"] = dh  # drafter-only copy of lm_head; target verifies with its own BF16 head
        return c
    DH = "nvfp4" if IS_A100 else "fp8"  # A100 has no FP8 math: use the weight-only FP4 path there
    BI = {"VLLM_BATCH_INVARIANT": "1"}
    if LOSSY_C1 or RUN22 or RUN27 or RUN29_FAMILY or RUN30 or RUN31 or RUN32 or RUN33 or RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40 or PLAN in (
            "run15", "run16", "run17", "run19", "run20", "run21"):
        DFP, WP, HP = "patch_vllm_dflash", "patch_vllm_dflash_width", "patch_vllm_dflash_head"
        D16 = ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")

        def dfl(drafter=D16, head=None):
            c = {"method": "dflash", "model": drafter[0], "revision": drafter[1], "num_speculative_tokens": 7}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"
            if head:
                c["draft_lm_head_quantization"] = head
            return c

    if LOCAL_MODELS:
        FP8 = ("Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e")
        NVFP4 = ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53")

        def local_target(repo, revision):
            return {"model": f"/content/models/{repo.split('/')[-1]}", "download": (repo, revision),
                    "drop_after": True}

    if PLAN in ("run14", "run18", "run24", "run27") or RUN29_FAMILY:
        RP = "patch_vllm_gdn_replay"
        if PLAN == "run24" and "test_gdn_replay_bits.py" not in FILES:  # noqa: F821
            # Weaker fallback when the launcher was built without FI_EXTRA_VM=test_gdn_replay_bits.py.
            rc0 = sh(f"{PY} {FI}/{RP}.py --simulate", timeout=60, check=False) if RP in PATCHED else 99
            log(f"STAGE0 replay CPU index check rc={rc0} (GPU bit test not shipped)")
        else:
            rc0 = sh(f"cd {FI} && {PY} test_gdn_replay_bits.py", timeout=900, check=False) if RP in PATCHED else 99
            log(f"STAGE0 replay bit test rc={rc0}")
        rp = [RP] if rc0 == 0 else ["__replay_failed_stage0__"]
        TRI = {"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0"}

    if RUN33:
        try:
            run33_execute(run31_configs(local_target(*NVFP4), dfl()))
        finally:
            try:
                run31_prune(plan="RUN33")
            except OSError as error:
                log("RUN33 PRUNE failed:", error)
        CONFIGS = []
    elif RUN40:
        run40_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN39:
        run39_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN38:
        run38_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN37:
        run37_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN36:
        run36_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN35:
        run35_execute(run35_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN34:
        run34_execute(run34_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN32:
        run32_execute(run32_configs(local_target(*NVFP4), dfl()))
        CONFIGS = []
    elif RUN31:
        try:
            run31_execute(run31_configs(local_target(*NVFP4), dfl()))
        finally:
            try:
                run31_prune()
            except OSError as error:
                log("RUN31 PRUNE failed:", error)
        CONFIGS = []
    elif RUN30:
        # run26 best_combo inherited the head8 arm and its selected 65k, floor-off DFlash2 recipe.
        control = dict(local_target(*NVFP4), spec=dfl(), maxlen="4096", gpu_util="0.90",
                       needs=[DFP, WP, "patch_vllm_dflash_vocab", "patch_vllm_dflash_body"],
                       env={"VLLM_LOGGING_LEVEL": "INFO", "FI_DFL_BODY": "fp8",
                            "FI_DFL_WIDTH": "auto", "FI_DFL_WIDTH_FLOOR": "off",
                            "FI_DFL_VOCAB": "65536", "FI_DFL_VOCAB_FILE": f"{FI}/draft_vocab_65536.txt"},
                       extra=["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
                              "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
                              "--quantization-config", json.dumps(FP8_TARGETS)])
        run30_execute(control, bf16_ready)
        CONFIGS = []
    elif PLAN == "run1":
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": "mtp3", "spec": mtp(3)},
            {"tag": f"mtp3_dh{DH}", "spec": mtp(3, DH)},
            {"tag": "nospec_prof", "spec": None, "profile": True},
            {"tag": f"mtp5_dh{DH}", "spec": mtp(5, DH)},
            {"tag": "nospec_b", "spec": None},
            {"tag": f"mtp3_dh{DH}_prof", "spec": mtp(3, DH), "profile": True},
        ]
    elif PLAN == "run4":  # exact-parity tests (GDN kernel choice) + DFlash2 drafter on the BF16 target
        TRI = {"VLLM_GDN_DECODE_KERNEL": "triton"}
        TRIB = {"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0"}
        def dfl(k, model="RadixArk/Qwen4-35B-A3B-Dflash2"):
            return {"method": "dflash", "model": model, "num_speculative_tokens": k}
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": f"mtp3_dh{DH}_triA", "spec": mtp(3, DH), "env": TRI},             # test A: vs default nospec
            {"tag": "nospec_triB", "spec": None, "env": TRIB},                        # test B reference
            {"tag": f"mtp3_dh{DH}_triB", "spec": mtp(3, DH), "env": TRIB, "ref": "nospec_triB"},
            # DFlash2 removed: this vLLM rejects method dflash for Qwen4 (config.py:1734) and has no Qwen4 taps
            {"tag": f"mtp1_dh{DH}_triB", "spec": mtp(1, DH), "env": TRIB, "ref": "nospec_triB"},
            {"tag": f"mtp4_dh{DH}_triB", "spec": mtp(4, DH), "env": TRIB, "ref": "nospec_triB"},
            {"tag": "ngram4_triB", "spec": {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4,
                                            "prompt_lookup_min": 2}, "env": TRIB, "ref": "nospec_triB"},
            {"tag": f"mtp3_dh{DH}", "spec": mtp(3, DH)},                               # repeat of best-so-far
        ]
    elif PLAN == "run6":  # DFlash2 (patched vLLM) + batch-invariant verify patch (FI_BI_M8) for exact speculative output
        DFP = "patch_vllm_dflash"; BIP = "patch_vllm_bi"
        def dfl(k, model="RadixArk/Qwen4-35B-A3B-Dflash2"):
            c = {"method": "dflash", "model": model, "num_speculative_tokens": k}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"  # sm_120: FA2 has no compiled kernels for the drafter
            return c
        TRIMOE = ["--moe-backend", "triton"]  # the BI patch pins the Triton MoE config
        BIENV = {"FI_BI_M8": "1", "VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0"}
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": f"mtp3_dh{DH}", "spec": mtp(3, DH)},
            {"tag": "dfl7", "spec": dfl(7), "needs": DFP, "ref": f"mtp3_dh{DH}"},
            {"tag": "dfl3", "spec": dfl(3), "needs": DFP, "ref": f"mtp3_dh{DH}"},
            {"tag": "nospec_bi", "spec": None, "env": BIENV, "needs": BIP, "extra": TRIMOE},
            {"tag": f"mtp3_dh{DH}_bi", "spec": mtp(3, DH), "env": BIENV, "needs": BIP, "ref": "nospec_bi", "extra": TRIMOE},
            {"tag": "dfl7_bi", "spec": dfl(7), "env": BIENV, "needs": [DFP, BIP], "ref": "nospec_bi", "extra": TRIMOE},
            {"tag": "nospec_bi0", "spec": None, "env": dict(BIENV, FI_BI_M8="0"), "needs": BIP, "extra": TRIMOE},  # cost control
        ]
    elif PLAN in ("run8", "run12", "run13e"):  # engine-only: no vLLM server; our kernels + whole decode step (vLLM ids shipped)
        CONFIGS = []
        if os.path.exists(f"{FI}/ref_nospec_g4.jsonl"):
            sh(f"cp {FI}/ref_nospec_g4.jsonl {RUN}/nospec.jsonl", check=PLAN == "run13e")
        elif PLAN == "run13e":
            raise RuntimeError("run13e requires ref_nospec_g4.jsonl for the exact prompt token IDs")
        engine_ready = True
    elif PLAN == "run15":  # SINGLE-USER MAX on G4: stack lossless host/kernel/drafter tricks, then lossy NVFP4/FP8 targets
        D8 = ("yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8", "b4abb5dcebecff6bded597b16ac1f436edeca0a3")
        REV = {"Qwen/Qwen4-35B-A3B-FP8": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
               "RadixArk/Qwen4-35B-A3B-NVFP4": "b5e5f103d0413640b83981af5b9cb932fd0e6d53",
               "Xylolabs/Qwen4-35B-A3B-NVFP4": "90a63e8db04d5bc9215401e7f0aa30e40d37f874"}
        W = {"FI_DFL_WIDTH": "auto"}
        FAST = dict(W, VLLM_USE_RUST_FRONTEND="1")
        TRIMOE = ["--moe-backend", "triton"]
        ASYNC = ["--async-scheduling"]
        KV8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8"]
        # run15b: the third-party FP8 DFlash2 drafter (D8) gave acceptance 1.00 (broken) -> use the BF16 drafter + FP8 drafter head
        def lossy(m, extra=(), env=None, tag=None, drop=True):
            return {"tag": tag, "spec": dfl(D16, "fp8"), "model": m, "qual": "cmp", "ref": "q_bf16",
                    "env": env or W, "needs": [DFP, WP, HP], "drop_after": drop,
                    "extra": ["--revision", REV[m]] + list(extra)}
        CONFIGS = [
            {"tag": "q_bf16", "spec": None, "qual": "ref"},                                        # quality ref (exact BF16)
            {"tag": "u0_auto", "spec": dfl(), "env": W, "needs": [DFP, WP]},                     # current best 268.9
            {"tag": "u4_fp8head", "spec": dfl(D16, "fp8"), "env": W, "needs": [DFP, WP, HP]},
            lossy("RadixArk/Qwen4-35B-A3B-NVFP4", tag="y1_nvfp4x", drop=False),
            lossy("RadixArk/Qwen4-35B-A3B-NVFP4", extra=KV8 + ["--mamba-ssm-cache-dtype", "bfloat16"], tag="y2_nvfp4x_kv8_ssm16"),
            lossy("Xylolabs/Qwen4-35B-A3B-NVFP4", tag="y3_nvfp4mix"),
            lossy("Qwen/Qwen4-35B-A3B-FP8", tag="y4_fp8"),
        ]
    elif RUN22 or PLAN in ("run16", "run20", "run21"):  # G4 BF16 C=1 width and shortlist experiments
        BIP = "patch_vllm_bi"
        VP = "patch_vllm_dflash_vocab"
        W = {"FI_DFL_WIDTH": "auto"}
        VOCAB = {"FI_DFL_VOCAB": "32768", "FI_DFL_VOCAB_FILE": "/content/fi/draft_vocab_32768.txt"}
        VOCAB_NEEDS = [DFP, WP, VP]
        BIENV = {"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
                 "FI_BI_M8": "1"}
        TRIMOE = ["--moe-backend", "triton"]
        if not RUN22:
            probe_dflash_vocab(PATCHED, VP)
        if RUN22:
            MAXLEN = os.environ.get("FI_MAXLEN", "8192")
            BP = "patch_vllm_dflash_body"
            BASE = {"FI_DFL_WIDTH": "0", "FI_DFL_VOCAB": "0", "FI_DFL_BODY": "0", "FI_DFL_SUFFIX": "0",
                    "FI_DFL_HEAD": "bf16", "FI_GDN_REPLAY": "0", "FI_BI_M8": "0", "VLLM_BATCH_INVARIANT": "0",
                    "FI_MOE_ROUTE": "0", "FI_MOE_ROUTE_FI": "0", "FI_MOE_TRACE": "1" if PLAN == "run22a" else "0",
                    "FI_C12_HEAD": "0", "FI_HC_FUSE": "0", "FI_SM120_PLANS": "0", "FI_BI_NOPAD": "0",
                    "FI_MTP_VOCAB": "0", "FI_EXPERT_DUMP": ""}
            BODY = BASE | W | VOCAB | {"FI_DFL_BODY": "fp8"}
            EXACT = {"spec": None, "env": BASE | BIENV, "needs": [BIP], "extra": TRIMOE}
            AUTO = {"spec": dfl(), "env": BODY, "needs": [*VOCAB_NEEDS, BP]}
            BI_AUTO = dict(AUTO, env=BODY | BIENV, needs=[*AUTO["needs"], BIP], extra=TRIMOE)
            if PLAN == "run22a":
                log("RUN22A ESTIMATE ~30 min setup+gates (install/download 7, moe_fi 6, route_fi 8, tune with "
                    "route sample 7, tiny 1) + 10 core arms x 7.3 = ~103 min; one profile only if gates finish "
                    "early. Negative-control pairs need 17.6 spare min and will likely be skipped.")
            else:
                log("RUN22B ESTIMATE ~30 min setup+gates (install/download 7, MTP probe 1, SM120 sweep 5, c12 9, "
                    "HC 6, tiny 1) + 12 core arms x 7.3 = ~118 min: about 11 arms fit, so expect the non-BI "
                    "dflw control and the c12/HC/plans non-exact variants to be skipped at the deadline.")
            TUNED = run22_gates(VP)
            # The reviewed gates must run before the first server, including tiny.
            check_tiny_model()
            if PLAN == "run22a":
                FI_ENV = {"FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": V2_CUBIN}
                RFI = {"FI_MOE_ROUTE_FI": "1", "FI_MOE_ROUTE_CUBIN": ROUTE_CUBIN}
                RTOPK = RFI | {"FI_MOE_ROUTE_FI": "topk"}
                EXACT_FI = dict(EXACT, env=EXACT["env"] | FI_ENV, needs=[BIP, MOE_FI])
                BI_AUTO_FI = dict(BI_AUTO, env=BI_AUTO["env"] | FI_ENV, needs=[*BI_AUTO["needs"], MOE_FI])
                AUTO_FI = dict(AUTO, env=BODY | FI_ENV, needs=[*AUTO["needs"], MOE_FI], extra=TRIMOE)
                CONFIGS = [
                    dict(EXACT, tag="nospec_bi"),
                    dict(EXACT_FI, tag="nospec_bi_fi", info_ref="nospec_bi"),
                    dict(BI_AUTO_FI, tag="dflw_auto_vocab_body_bi_fi", ref="nospec_bi_fi"),
                    dict(EXACT_FI, tag="nospec_bi_fi_rtopk", env=EXACT_FI["env"] | RTOPK,
                         needs=[*EXACT_FI["needs"], ROUTE_FI], ref="nospec_bi_fi"),
                    dict(EXACT_FI, tag="nospec_bi_fi_rfi", env=EXACT_FI["env"] | RFI,
                         needs=[*EXACT_FI["needs"], ROUTE_FI], info_ref="nospec_bi_fi"),
                    dict(BI_AUTO_FI, tag="dflw_auto_vocab_body_bi_fi_rfi", env=BI_AUTO_FI["env"] | RFI,
                         needs=[*BI_AUTO_FI["needs"], ROUTE_FI], ref="nospec_bi_fi_rfi"),
                    dict(AUTO, tag="dflw_auto_vocab_body"),
                    dict(AUTO, tag="dflw_auto_vocab_body_tuned", env=BODY | TUNED, extra=TRIMOE,
                         needs=[*AUTO["needs"], MOE_ROUTE], info_ref="dflw_auto_vocab_body"),
                    dict(AUTO_FI, tag="dflw_auto_vocab_body_fi", info_ref="dflw_auto_vocab_body"),
                    dict(AUTO_FI, tag="dflw_auto_vocab_body_fi_rfi", env=AUTO_FI["env"] | RFI,
                         needs=[*AUTO_FI["needs"], ROUTE_FI], info_ref="dflw_auto_vocab_body_fi"),
                    dict(tag="nospec", spec=None, env=BASE, needs=[MOE_FI], optional_pair="nospec_fi_on_flashinfer"),
                    dict(tag="nospec_fi_on_flashinfer", spec=None, env=BASE | FI_ENV, needs=[MOE_FI],
                         ref="nospec", negative_control=True),
                    dict(tag="nospec_triton", spec=None, env=BASE, needs=[MOE_FI], extra=TRIMOE,
                         optional_pair="nospec_triton_fi_unset"),
                    dict(tag="nospec_triton_fi_unset", spec=None, env=BASE, needs=[MOE_FI], extra=TRIMOE,
                         ref="nospec_triton", negative_control=True),
                ]
            else:
                PLANS = {"FI_SM120_PLANS": "1"}
                NOPAD = PLANS | {"FI_BI_NOPAD": "1"}
                C12 = {"FI_C12_HEAD": "1", "FI_C12_ARGMAX": "1", "FI_C12_CUBIN": V2_CUBIN}
                HCF = {"FI_HC_FUSE": "1"}
                MVOCAB = {"FI_MTP_VOCAB": "32768", "FI_MTP_VOCAB_FILE": VOCAB["FI_DFL_VOCAB_FILE"]}
                MTP = {"spec": mtp(3, DH), "env": BASE}
                CONFIGS = [
                    dict(EXACT, tag="nospec_bi"),
                    dict(EXACT, tag="nospec_bi_a_plans", env=EXACT["env"] | PLANS, needs=[BIP, SM120_PLANS]),
                    dict(EXACT, tag="nospec_bi_a_plans_nopad", env=EXACT["env"] | NOPAD,
                         needs=[BIP, SM120_PLANS, BI_NOPAD], ref="nospec_bi_a_plans"),
                    dict(BI_AUTO, tag="dflw_auto_vocab_body_bi_a_plans_nopad", env=BI_AUTO["env"] | NOPAD,
                         needs=[*BI_AUTO["needs"], SM120_PLANS, BI_NOPAD], ref="nospec_bi_a_plans_nopad",
                         additional_ref="nospec_bi_a_plans"),
                    dict(EXACT, tag="nospec_bi_c12h", env=EXACT["env"] | C12, needs=[BIP, C12_HEAD], info_ref="nospec_bi"),
                    dict(BI_AUTO, tag="dflw_auto_vocab_body_bi_c12h", env=BI_AUTO["env"] | C12,
                         needs=[*BI_AUTO["needs"], C12_HEAD], ref="nospec_bi_c12h"),
                    dict(EXACT, tag="nospec_bi_hcf", env=EXACT["env"] | HCF, needs=[BIP, HC_FUSE], info_ref="nospec_bi"),
                    dict(BI_AUTO, tag="dflw_auto_vocab_body_bi_hcf", env=BI_AUTO["env"] | HCF,
                         needs=[*BI_AUTO["needs"], HC_FUSE], ref="nospec_bi_hcf"),
                    # Exact MTP gate before the MTP speed pair: about 11 of these arms fit in 118 min.
                    dict(MTP, tag="mtp3_dhfp8_vocab_bi", env=BASE | MVOCAB | BIENV,
                         needs=[MTP_VOCAB, BIP], extra=TRIMOE, ref="nospec_bi"),
                    dict(MTP, tag="mtp3_dhfp8"),
                    dict(MTP, tag="mtp3_dhfp8_vocab", env=BASE | MVOCAB, needs=[MTP_VOCAB]),
                    dict(AUTO, tag="dflw_auto_vocab_body"),
                    dict(AUTO, tag="dflw_auto_vocab_body_c12h", env=BODY | C12,
                         needs=[*AUTO["needs"], C12_HEAD], info_ref="dflw_auto_vocab_body"),
                    dict(AUTO, tag="dflw_auto_vocab_body_hcf", env=BODY | HCF, needs=[*AUTO["needs"], HC_FUSE]),
                    dict(AUTO, tag="dflw_auto_vocab_body_a_plans", env=BODY | PLANS, needs=[*AUTO["needs"], SM120_PLANS]),
                ]
        elif PLAN == "run16":
            CONF = {"FI_DFL_WIDTH": "conf"}
            CONFIGS = [
                {"tag": "nospec", "spec": None, "env": {"FI_DFL_WIDTH": "0"}},
                {"tag": "nospec_bi", "spec": None, "env": dict(BIENV, FI_DFL_WIDTH="0"), "needs": BIP, "extra": TRIMOE},
                {"tag": "dflw_auto", "spec": dfl(), "env": W, "needs": [DFP, WP]},
                {"tag": "dflw_conf", "spec": dfl(), "env": CONF, "needs": [DFP, WP]},
                {"tag": "dflw_conf_bi", "spec": dfl(), "env": dict(BIENV, **CONF), "needs": [DFP, WP, BIP],
                 "ref": "nospec_bi", "extra": TRIMOE},
                {"tag": "dflw_conf_vocab", "spec": dfl(), "env": dict(CONF, **VOCAB), "needs": VOCAB_NEEDS},
                {"tag": "dflw_conf_vocab_bi", "spec": dfl(), "env": dict(BIENV, **CONF, **VOCAB),
                 "needs": [*VOCAB_NEEDS, BIP], "ref": "nospec_bi", "extra": TRIMOE},
                # Run14 dflw0 measured 131.2 tok/s with the full draft head.
                {"tag": "dflw0_vocab", "spec": dfl(), "env": dict(VOCAB, FI_DFL_WIDTH="+0"), "needs": VOCAB_NEEDS},
                {"tag": "dflw_conf_vocab_fp8head", "spec": dfl(D16, "fp8"), "env": dict(CONF, **VOCAB),
                 "needs": [*VOCAB_NEEDS, HP]},
            ]
        elif PLAN == "run21":
            MAXLEN = os.environ.get("FI_MAXLEN", "8192")  # match run20
            RP = "patch_vllm_moe_route"
            required = {*VOCAB_NEEDS, BIP, RP}
            if required - PATCHED:
                raise RuntimeError(f"run21 patches unavailable: {sorted(required - PATCHED)}")
            if not bf16_ready:
                raise RuntimeError("run21 requires the pinned BF16 target")
            bundle, tune_report = tune_run21()
            BASE = {
                "FI_DFL_WIDTH": "0", "FI_DFL_VOCAB": "0", "FI_DFL_BODY": "0",
                "FI_DFL_SUFFIX": "0", "FI_DFL_HEAD": "bf16", "FI_GDN_REPLAY": "0",
                "FI_BI_M8": "0", "FI_MOE_ROUTE": "0", "FI_MOE_TRACE": "1",
                "VLLM_BATCH_INVARIANT": "0",
            }
            ROUTE = {"FI_MOE_ROUTE": "1"}
            TUNED = {"VLLM_TUNED_CONFIG_FOLDER": str(bundle / "per_m")}
            BI_TUNED = {"VLLM_TUNED_CONFIG_FOLDER": str(bundle / "bi")}
            AUTO = {"spec": dfl(), "env": BASE | W | VOCAB, "needs": VOCAB_NEEDS}
            TRI = dict(AUTO, extra=TRIMOE)
            EXACT = {"spec": None, "env": BASE | BIENV, "needs": BIP, "extra": TRIMOE}
            exact_route_env = EXACT["env"] | BI_TUNED | ROUTE
            # Only same-config comparisons are exactness gates ("ref"). A tuned tile
            # may legitimately change bits vs the untuned table, and non-BI auto width
            # is timing-driven (round_ms EMA), so those pairs are logged only ("info_ref").
            # With an unchanged BI table, nospec_bi_tuned_route vs nospec_bi isolates
            # the route patch at served level and is gated.
            bi_gate = {"info_ref" if tune_report["bi_improved"] else "ref": "nospec_bi"}
            CONFIGS = [
                {"tag": "nospec", "spec": None, "env": BASE},
                dict(EXACT, tag="nospec_bi"),
                dict(EXACT, tag="nospec_bi_tuned_route", env=exact_route_env, **bi_gate),
                dict(TRI, tag="dflw_auto_vocab_tuned_route_bi", env=exact_route_env | W | VOCAB,
                     ref="nospec_bi_tuned_route"),
                dict(AUTO, tag="dflw_auto_vocab"),
                dict(TRI, tag="dflw_auto_vocab_triton"),
                dict(TRI, tag="dflw_auto_vocab_route", env=TRI["env"] | ROUTE,
                     info_ref="dflw_auto_vocab_triton"),
                dict(TRI, tag="dflw_auto_vocab_tuned", env=TRI["env"] | TUNED,
                     info_ref="dflw_auto_vocab_triton"),
                dict(TRI, tag="dflw_auto_vocab_tuned_route", env=TRI["env"] | TUNED | ROUTE,
                     info_ref="dflw_auto_vocab_tuned"),
            ]
        else:  # run20: auto width + vocab, FP8 body, then suffix on smoke and copy
            MAXLEN = os.environ.get("FI_MAXLEN", "8192")  # copy rows can generate up to 3072 tokens
            BP, SP = "patch_vllm_dflash_body", "patch_vllm_dflash_suffix"
            BASE = {"FI_DFL_WIDTH": "0", "FI_DFL_VOCAB": "0", "FI_DFL_BODY": "0", "FI_DFL_SUFFIX": "0",
                    "FI_DFL_HEAD": "bf16", "FI_GDN_REPLAY": "0", "FI_BI_M8": "0"}
            AUTO_VOCAB = BASE | W | VOCAB
            BODY = dict(AUTO_VOCAB, FI_DFL_BODY="fp8")
            BODY_NEEDS = [*VOCAB_NEEDS, BP]
            SFX = dict(BODY, FI_DFL_SUFFIX="1")
            NOSPEC_BI = {"spec": None, "env": BASE | BIENV, "needs": BIP, "extra": TRIMOE}
            CONFIGS = [
                {"tag": "nospec", "spec": None, "env": BASE},
                dict(NOSPEC_BI, tag="nospec_bi"),
                {"tag": "dflw_auto_vocab_bi", "spec": dfl(), "env": AUTO_VOCAB | BIENV,
                 "needs": [*VOCAB_NEEDS, BIP], "ref": "nospec_bi", "extra": TRIMOE},
                {"tag": "dflw_auto_vocab_body_bi", "spec": dfl(), "env": BODY | BIENV,
                 "needs": [*BODY_NEEDS, BIP], "ref": "nospec_bi", "extra": TRIMOE},
                dict(NOSPEC_BI, tag="nospec_bi_copy", suite="copy"),
                {"tag": "best_sfx_bi", "spec": dfl(), "env": SFX | BIENV, "needs": [*BODY_NEEDS, SP, BIP],
                 "ref": "nospec_bi", "extra": TRIMOE, "both_suites": True, "copy_ref": "nospec_bi_copy"},
                {"tag": "dflw_auto_vocab", "spec": dfl(), "env": AUTO_VOCAB, "needs": VOCAB_NEEDS},
                {"tag": "dflw_auto_vocab_body", "spec": dfl(), "env": BODY, "needs": BODY_NEEDS},
                {"tag": "dflw_auto_vocab_bodynofc", "spec": dfl(), "env": dict(BODY, FI_DFL_BODY="fp8_nofc"),
                 "needs": BODY_NEEDS},
                {"tag": "dflw0_vocab_body", "spec": dfl(), "env": dict(BODY, FI_DFL_WIDTH="+0"),
                 "needs": BODY_NEEDS},
                {"tag": "best_sfx", "spec": dfl(), "env": SFX, "needs": [*BODY_NEEDS, SP], "both_suites": True},
            ]
    elif PLAN == "run19":  # G4 BF16 C=1, fresh and copy-heavy prompts
        MAXLEN = os.environ.get("FI_MAXLEN", "8192")
        BIP, SP, RP = "patch_vllm_bi", "patch_vllm_dflash_suffix", "patch_vllm_gdn_replay"
        BASE = {"FI_BI_M8": "0", "FI_DFL_WIDTH": "0", "FI_DFL_SUFFIX": "0", "FI_DFL_VOCAB": "0",
                "FI_GDN_REPLAY": "0", "FI_GDN_REPLAY_CHECK": "0"}
        BIENV = dict(BASE, FI_BI_M8="1", VLLM_GDN_DECODE_KERNEL="triton",
                     VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE="0")
        TRIMOE = ["--moe-backend", "triton"]
        W = dict(BASE, FI_DFL_WIDTH="auto")
        DRAFT = dfl(D16, "fp8")
        NEEDS = [DFP, HP, WP]

        def qwen4_spec_methods():
            # Qwen4ExpConfig rejects spec methods outside a fixed set (model_executor/models/
            # config.py:1736-1745 at 32f238dfd: mtp, ngram, ngram_gpu, + dflash from patch_vllm_dflash).
            for path in Path(FI, ".venv/lib").glob("python3*/site-packages/vllm/model_executor/models/config.py"):
                text = path.read_text()
                end = text.find("Qwen4Exp speculative decoding")
                start = text.rfind("spec_config.method not in {", 0, end)
                if end >= 0 and start >= 0:
                    return set(re.findall(r'"([a-z0-9_]+)"', text[start:text.find("}", start)]))
            return None

        # The exactness gate runs third so a slow VM still reaches it before the deadline.
        CONFIGS = [
            {"tag": "nospec", "spec": None, "env": BASE},
            {"tag": "nospec_bi", "spec": None, "env": BIENV, "needs": [BIP], "extra": TRIMOE},
            {"tag": "dflw_auto_sfx_bi", "spec": DRAFT,
             "env": dict(BIENV, FI_DFL_WIDTH="auto", FI_DFL_SUFFIX="1", FI_GDN_REPLAY="1"),
             "needs": [*NEEDS, SP, BIP, RP], "ref": "nospec_bi", "extra": TRIMOE},
            {"tag": "dflw_auto", "spec": DRAFT, "env": W, "needs": NEEDS},
            {"tag": "dflw_auto_sfx", "spec": DRAFT,
             "env": dict(W, FI_DFL_SUFFIX="1"), "needs": [*NEEDS, SP]},
            {"tag": "ngram7", "spec": {"method": "ngram", "num_speculative_tokens": 7,
                                      "prompt_lookup_min": 3, "prompt_lookup_max": 8}, "env": BASE},
        ]
        qwen4_methods = qwen4_spec_methods()
        if qwen4_methods is not None and "suffix" not in qwen4_methods:
            log("SKIP suffix - installed Qwen4ExpConfig allows spec methods", sorted(qwen4_methods),
                "only; vLLM's V2 suffix speculator exists but Qwen4Exp rejects it at config time")
        else:
            CONFIGS.append({"tag": "suffix", "spec": {"method": "suffix", "num_speculative_tokens": 7,
                                                      "suffix_decoding_corpus_tokens": 0}, "env": BASE})
    elif PLAN == "run17":  # G4 single-user throughput and quality for pinned lossy targets
        Q = {"qual": "cmp", "ref": "q_bf16"}
        VOCAB = {"FI_DFL_WIDTH": "conf", "FI_DFL_VOCAB": "32768",
                 "FI_DFL_VOCAB_FILE": f"{FI}/draft_vocab_32768.txt"}
        KV8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
               "--mamba-ssm-cache-dtype", "bfloat16"]
        CONFIGS = [
            {"tag": "q_bf16", "spec": None, "qual": "ref", "drop_base_after": True},
            dict(local_target(*FP8), **Q, tag="y4_fp8", spec=dfl(D16, "fp8"),
                 env={"FI_DFL_WIDTH": "auto"}, needs=[DFP, HP, WP], drop_after=False),
            dict(local_target(*FP8), **Q, tag="q_fp8_mtp3", spec=mtp(3, DH)),
            dict(local_target(*NVFP4), **Q, tag="q_nvfp4x_conf_vocab_kv8_ssm16", spec=dfl(),
                 env=VOCAB, needs=[DFP, "patch_vllm_dflash_vocab", WP], extra=KV8),
        ]
    elif LOSSY_C1:  # G4 lossy MoE backends and online FP8 projections
        VOCAB = {"FI_DFL_WIDTH": "auto", "FI_DFL_VOCAB": "32768",
                 "FI_DFL_VOCAB_FILE": f"{FI}/draft_vocab_32768.txt"}
        Q = {"qual": "cmp", "spec": dfl(D16, "fp8"), "env": VOCAB,
             "needs": [DFP, HP, "patch_vllm_dflash_vocab", WP]}
        KV8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
               "--mamba-ssm-cache-dtype", "bfloat16"]
        MARLIN = ["--moe-backend", "marlin"]  # W4A16 for NVFP4 and W8A16 for official FP8.
        REF = {"tag": "q_bf16", "spec": None, "qual": "ref", "drop_base_after": True}
        CONTROL = dict(local_target(*NVFP4), **Q, tag="q_nvfp4x_marlin", extra=KV8 + MARLIN, drop_after=False)
        if RUN28:
            body_needs = [DFP, WP, "patch_vllm_dflash_vocab", "patch_vllm_dflash_body"]
            CONFIGS, hc_configs, exact_pair = make_run28_configs(
                REF, CONTROL, dfl, VOCAB | {"FI_DFL_BODY": "fp8"}, body_needs, KV8 + MARLIN)
        elif RUN26:
            ATTN8 = {"targets": {p: fmt for p, fmt in FP8_TARGETS["targets"].items() if p != "re:.*lm_head$"}}
            body_env = VOCAB | {"FI_DFL_BODY": "fp8"}
            body_needs = [DFP, WP, "patch_vllm_dflash_vocab", "patch_vllm_dflash_body"]
            base = dict(CONTROL, env=body_env | {"FI_DFL_WIDTH_FLOOR": "bf16"},
                        needs=[*body_needs, HP], extra=KV8 + MARLIN + ["--quantization-config", json.dumps(ATTN8)])
            control = "q_nvfp4x_marlin_body_attn8"
            off, calib, wide, head = (f"{control}_{suffix}" for suffix in ("off", "calib", "v65536", "head8"))
            CONFIGS = [
                dict(REF, drop_base_after=False, est_min=14),
                dict(base, tag=control, est_min=14),
                dict(base, tag=off, env=base["env"] | {"FI_DFL_WIDTH_FLOOR": "off"}, est_min=8),
                dict(base, tag=calib, env=base["env"] | {"FI_DFL_WIDTH_FLOOR": "calib"}, est_min=8),
                {"tag": wide, "pick": (control, off, calib), "est_min": 8,
                 "env": {"FI_DFL_VOCAB": "65536", "FI_DFL_VOCAB_FILE": f"{FI}/draft_vocab_65536.txt"}},
                {"tag": head, "pick": (wide,), "est_min": 8, "spec": dfl(), "needs": body_needs,
                 "extra": KV8 + MARLIN + ["--quantization-config", json.dumps(FP8_TARGETS)]},
                {"tag": "q_nvfp4x_best_combo", "pick": (control, off, calib, wide, head), "est_min": 8},
            ]
            bip = "patch_vllm_bi"
            exact_env = {"VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
                         "FI_BI_M8": "1", "FI_MOE_KERNEL": "fi", "FI_MOE_CUBIN": V2_CUBIN}
            exact = {"spec": None, "env": exact_env, "needs": [bip, MOE_FI], "maxlen": "8192",
                     "extra": ["--moe-backend", "triton"]}
            exact_pair = [
                dict(exact, tag="nospec_bi_fi", est_min=17),
                dict(exact, tag="dflw_auto_vocab_body_bi_fi", est_min=10, spec=dfl(), ref="nospec_bi_fi",
                     env=exact_env | body_env | {"FI_DFL_WIDTH_FLOOR": "calib"}, needs=[bip, MOE_FI, *body_needs]),
            ]
        elif RUN25:
            BODY = dict(Q, env=dict(VOCAB, FI_DFL_BODY="fp8"),
                        needs=[*Q["needs"], "patch_vllm_dflash_body"])
            NV_BODY = dict(CONTROL | BODY, tag="q_nvfp4x_marlin_body")
            # The checkpoint's target lm_head stays BF16 so DFlash2 can make its own FP8 copy.
            ATTN8 = {"targets": {p: fmt for p, fmt in FP8_TARGETS["targets"].items() if p != "re:.*lm_head$"}}
            MVOCAB = {"FI_MTP_VOCAB": "32768", "FI_MTP_VOCAB_FILE": VOCAB["FI_DFL_VOCAB_FILE"]}
            # serve already pins one sequence. The default prefill list was [1, 2, 4, 8, 16] in run23.
            CG = ["--compilation-config", json.dumps({"prefill_cudagraph_capture_token_sizes": list(range(1, 17)),
                                                      "decode_cudagraph_capture_request_sizes": [1]})]
            # Estimates allow for cold starts and quality tasks. Charge the checkpoint download at each model switch.
            CONFIGS = [
                dict(REF, est_min=17),
                dict(CONTROL, est_min=10),
                dict(NV_BODY, est_min=9),
                dict(NV_BODY, tag="q_nvfp4x_marlin_body_attn8", est_min=10,
                     extra=KV8 + MARLIN + ["--quantization-config", json.dumps(ATTN8)]),
                dict(local_target(*NVFP4), tag="q_nvfp4x_marlin_mtp3v", est_min=9, qual=Q["qual"],
                     spec=mtp(3, DH), env=MVOCAB, needs=[MTP_VOCAB], extra=KV8 + MARLIN),
                dict(local_target(*FP8), **BODY, tag="q_fp8_marlin_body", est_min=13, extra=MARLIN),
                dict(NV_BODY, tag="q_nvfp4x_marlin_body_ctx", est_min=12, extra=KV8 + MARLIN + CG, drop_after=True),
            ]
        else:
            CONFIGS = [
                REF,
                dict(local_target(*NVFP4), **Q, tag="q_nvfp4x_default", extra=KV8, drop_after=False),
                CONTROL,
                # Share the online FP8 target head with DFlash2 because its copy helper needs a BF16 source.
                dict(local_target(*NVFP4) | Q, tag="q_nvfp4x_fp8_dense", spec=dfl(),
                     extra=KV8 + ["--quantization-config", json.dumps(FP8_TARGETS)]),
                dict(local_target(*FP8), **Q, tag="q_fp8_default", drop_after=False),
                # Keep this download until C=128 selection so an FP8 winner can reuse it.
                dict(local_target(*FP8), **Q, tag="q_fp8_marlin", extra=MARLIN, drop_after=False),
            ]
    elif PLAN == "run18":  # G4 multi-user residency and throughput with 90 s windows
        MAXLEN = os.environ.get("FI_MAXLEN", "1088")
        CN = [64, 128, 256, 384, 512]
        # util 1.0 = this build's default that run14/run5 c_* arms used (run14 c_mtp3_tri_rp: 25.14 GiB KV, 149x);
        # 0.95 would cut BF16 KV by ~4.7 GiB. Retry once at 384 seqs / 0.95 if the server does not start.
        WIDE = {"seqs": 512, "mbt": 8192, "extra": ["--gpu-memory-utilization", "1.0"], "conc": CN,
                "fallback": {"seqs": 384, "extra": ["--gpu-memory-utilization", "0.95"]}}
        RPE = dict(TRI, FI_GDN_REPLAY="1", FI_GDN_REPLAY_CHECK="0")
        CONFIGS = [
            {"tag": "c_mtp3_tri_rp", "spec": mtp(3, DH), "env": RPE, "needs": rp, **WIDE},
            dict(WIDE, tag="c_mtp3_tri_rp_sanity", spec=mtp(3, DH), env=dict(RPE, FI_GDN_REPLAY_CHECK="1"),
                 needs=rp, conc=[64], replay_sanity=True),
            {"tag": "c_nospec", "spec": None, "env": {"FI_GDN_REPLAY": "0", "FI_GDN_REPLAY_CHECK": "0"}, **WIDE,
             "drop_base_after": True},  # last BF16 arm: free 106 GB before the FP8 (60 GB) and NVFP4x (47 GB) downloads
            dict(local_target(*FP8), **WIDE, tag="c_fp8_mtp3_tri_rp", spec=mtp(3, DH), env=RPE, needs=rp),
            dict(local_target(*NVFP4), **WIDE, tag="c_nvfp4x_mtp3_tri_rp", spec=mtp(3, DH), env=RPE, needs=rp),
        ]
    elif RUN27 or RUN29_FAMILY:
        rpe = dict(TRI, FI_GDN_REPLAY="1", FI_GDN_REPLAY_CHECK="0")
        dflash_env = dict(rpe, FI_DFL_WIDTH="auto", FI_DFL_WIDTH_FLOOR="calib")
        dflash_needs = [*rp, DFP, WP, HP]
        # FI_GDN_REPLAY raises at model init unless the recurrent state is FP32 (patch_vllm_gdn_replay.py GDN_INIT).
        kv8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
               "--mamba-ssm-cache-dtype", "float32"]
        util = ["--gpu-memory-utilization", "1.0"]
        nv_base = dict(local_target(*NVFP4), drop_after=False, mbt=8192, seqs=512)
        nv_mtp = dict(nv_base, env=rpe, needs=rp, spec=mtp(3, DH), extra=util)
        nv_dflash = dict(nv_base, env=dflash_env, needs=dflash_needs, spec=dfl(D16, "fp8"), extra=util + kv8)
        bf_extra = ["--mamba-ssm-cache-dtype", "float32"]
        bf_mtp = {"env": rpe, "needs": rp, "spec": mtp(3, DH), "seqs": 192, "mbt": 2048,
                  "extra": bf_extra + util, "fallback": {"extra": bf_extra + ["--gpu-memory-utilization", "0.95"]}}
        bf_dflash = dict(bf_mtp, env=dflash_env, needs=dflash_needs, spec=dfl(D16, "fp8"))
        public = {"maxlen": "9216", "wave": "1,8,16,32", "sampled": True, "h2h_conc": True, "seqs": 64}
        groups27 = [
            [dict(nv_mtp | public, tag="c_nvfp4x_mtp3_tri_rp_public", est_min=15),
             dict(nv_dflash | public, tag="c_nvfp4x_dfl_rp_public", est_min=15)],
            [dict(nv_mtp, tag="c_nvfp4x_mtp3_tri_rp", maxlen="1088", conc=[64, 128, 256], est_min=9,
                  fallback={"seqs": 384, "extra": ["--gpu-memory-utilization", "0.95"]}),
             dict(nv_dflash, tag="c_nvfp4x_dfl_rp", maxlen="1088", conc=[64, 128, 256], est_min=9)],
            [dict(bf_mtp, tag="mtp3_rp_s192_mbt2048_wave", maxlen="9216", wave="32", seqs=32, est_min=13),
             dict(bf_dflash, tag="dfl_rp_s192_mbt2048_wave", maxlen="9216", wave="32", seqs=32, est_min=13)],
            [dict(bf_mtp, tag="mtp3_rp_s192_mbt2048_ml2048", maxlen="2048", conc=[128], est_min=10),
             dict(bf_dflash, tag="dfl_rp_s192_mbt2048_ml2048", maxlen="2048", conc=[128], est_min=10)],
        ]
        CONFIGS = [cfg for group in groups27 for cfg in group]
    elif PLAN == "run24":  # G4 lossless multi-user residency and throughput
        # Lossless: BF16 weights, BF16 KV + indexer (STRICT), FP32 GDN state (the checkpoint's mamba_ssm_dtype, pinned
        # here explicitly). The drafter head is FP8 as in run14/run18; drafts are verified by the BF16 target head.
        # Residency = pool blocks / 6 groups (each request <= 1,088 tokens takes one 1,088-token block per group), so
        # the levers are the memory items in the startup report. Baselines: run14 (seqs 256,
        # mbt 8192, ml 1088) 149x / 4,275 tok/s at C=256; run18 (seqs 512, same otherwise) 139x / 4,110.
        # BF16 replay is flat from ~128 resident on (run18), so C=384/512 only measure queueing: ladder 128/160/256.
        # ~9.5 min setup + 7 arms x ~13 min (BF16 start ~7.2 min + 3 windows x 1.75 min) = ~101 min of 118.
        CN = [128, 160, 256]
        SSM = ["--mamba-ssm-cache-dtype", "float32"]
        UTIL = ["--gpu-memory-utilization", "1.0"]
        BASE = {"seqs": 192, "maxlen": "1088", "mbt": 2048, "conc": CN, "extra": SSM + UTIL,
                # Retry once at util 0.95 (same seqs) if a server does not start; logged as RETRY.
                "fallback": {"extra": SSM + ["--gpu-memory-utilization", "0.95"]}}
        RPE = dict(TRI, FI_GDN_REPLAY="1", FI_GDN_REPLAY_CHECK="0")
        REPLAY = dict(BASE, env=RPE, needs=rp)
        # SM120 default: graphs up to 512 tokens (128 MTP-3 decode requests). Steps with ~150 residents plus a prefill
        # chunk are 600-1,400 tokens, so they ran eager in run18. Capture prefill/mixed graphs up to mbt and uniform
        # decode graphs up to max-num-seqs (the SM100 defaults); the graph pool comes out of the KV pool.
        CG = ["--compilation-config", json.dumps({"max_prefill_cudagraph_capture_tokens": 2048,
                                                  "max_decode_cudagraph_capture_requests": 192})]
        CONFIGS = [
            dict(REPLAY, tag="mtp3_rp_s192_mbt2048", spec=mtp(3, DH)),
            dict(REPLAY, tag="mtp3_rp_s192_mbt2048_cg2048", spec=mtp(3, DH), extra=SSM + UTIL + CG,
                 fallback={"extra": SSM + ["--gpu-memory-utilization", "0.95"] + CG}),
            dict(REPLAY, tag="mtp3_rp_s192_mbt8192", spec=mtp(3, DH), mbt=8192),
            dict(REPLAY, tag="mtp3_rp_s192_mbt2048_ml2048", spec=mtp(3, DH), maxlen="2048"),
            dict(REPLAY, tag="mtp2_rp_s192_mbt2048", spec=mtp(2, DH)),
            dict(BASE, tag="nospec_s256_mbt2048", spec=None, seqs=256, conc=[128, 192, 256],
                 env={"FI_GDN_REPLAY": "0", "FI_GDN_REPLAY_CHECK": "0"}),
            dict(REPLAY, tag="mtp1_rp_s192_mbt2048", spec=mtp(1, DH)),
        ]
    elif PLAN == "run14":  # GDN replay (vm/patch_vllm_gdn_replay.py): stage-0 bit gate, exact parity, residency/throughput
        DFP, BIP, WP = "patch_vllm_dflash", "patch_vllm_bi", "patch_vllm_dflash_width"
        MAXLEN = os.environ.get("FI_MAXLEN", "1088")
        def dfl(k):
            c = {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": k,
                 "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"
            return c
        TRIMOE = ["--moe-backend", "triton"]
        BIENV = dict(TRI, FI_BI_M8="1")
        RPE = {"FI_GDN_REPLAY": "1", "FI_GDN_REPLAY_CHECK": "1"}
        CN = [32, 64, 128, 256]
        CONFIGS = [
            # stage 1: exact parity (C=1)
            {"tag": "nospec_bi", "spec": None, "env": BIENV, "needs": BIP, "extra": TRIMOE},
            {"tag": "mtp3_bi", "spec": mtp(3, DH), "env": BIENV, "needs": BIP, "ref": "nospec_bi", "extra": TRIMOE},
            {"tag": "mtp3_bi_rp", "spec": mtp(3, DH), "env": dict(BIENV, **RPE), "needs": [BIP] + rp, "ref": "nospec_bi",
             "extra": TRIMOE},
            {"tag": "dfl7_bi_rp", "spec": dfl(7), "env": dict(BIENV, **RPE), "needs": [DFP, BIP] + rp, "ref": "nospec_bi",
             "extra": TRIMOE},
            {"tag": "dflw_auto2_bi_rp", "spec": dfl(7), "env": dict(BIENV, FI_DFL_WIDTH="auto", **RPE),
             "needs": [DFP, WP, BIP] + rp, "ref": "nospec_bi", "extra": TRIMOE},
            # stage 2: residency + throughput (default numerics), max-num-seqs 256
            {"tag": "c_mtp3_cuda", "spec": mtp(3, DH), "seqs": 256, "conc": CN, "mbt": 8192},
            {"tag": "c_mtp3_tri", "spec": mtp(3, DH), "env": TRI, "seqs": 256, "conc": [32, 64], "mbt": 8192},
            {"tag": "c_mtp3_tri_rp", "spec": mtp(3, DH), "env": dict(TRI, **RPE), "needs": rp, "seqs": 256, "conc": CN,
             "mbt": 8192},
        ]
    elif PLAN == "run13":  # tuned DFlash2 auto width (plain + exact) and then exact in-engine MTP speculation (engine stage)
        DFP, BIP, WP = "patch_vllm_dflash", "patch_vllm_bi", "patch_vllm_dflash_width"
        def dfl(k):
            c = {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": k,
                 "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"
            return c
        TRIMOE = ["--moe-backend", "triton"]
        BIENV = {"FI_BI_M8": "1", "VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0"}
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": "dfl7", "spec": dfl(7), "needs": DFP, "ref": "nospec"},
            {"tag": "dflw_auto2", "spec": dfl(7), "env": {"FI_DFL_WIDTH": "auto"}, "needs": [DFP, WP], "ref": "dfl7"},
            {"tag": "dflw3", "spec": dfl(7), "env": {"FI_DFL_WIDTH": "3"}, "needs": [DFP, WP], "ref": "dfl7"},
            {"tag": "nospec_bi", "spec": None, "env": BIENV, "needs": BIP, "extra": TRIMOE},
            {"tag": "dflw_auto2_bi", "spec": dfl(7), "env": dict(BIENV, FI_DFL_WIDTH="auto"), "needs": [DFP, WP, BIP],
             "ref": "nospec_bi", "extra": TRIMOE},
            {"tag": "mtp3_bi", "spec": mtp(3, DH), "env": BIENV, "needs": BIP, "ref": "nospec_bi", "extra": TRIMOE},
        ]
    elif PLAN == "run9":  # DFlash2 adaptive verify width (vm/patch_vllm_dflash_width.py), plain and bit-exact (BI) arms
        DFP, BIP, WP = "patch_vllm_dflash", "patch_vllm_bi", "patch_vllm_dflash_width"
        def dfl(k):
            c = {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": k,
                 "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"
            return c
        TRIMOE = ["--moe-backend", "triton"]
        BIENV = {"FI_BI_M8": "1", "VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0"}
        def w(tag, val, ref, bi=False):
            env = dict(BIENV, FI_DFL_WIDTH=val) if bi else {"FI_DFL_WIDTH": val}
            c = {"tag": tag, "spec": dfl(7), "env": env, "needs": [DFP, WP] + ([BIP] if bi else []), "ref": ref}
            if bi:
                c["extra"] = TRIMOE
            return c
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": "dfl7", "spec": dfl(7), "needs": DFP, "ref": "nospec"},          # stock on the patched install
            w("dflw7", "7", "dfl7"),                                                   # must equal dfl7 10/10
            w("dflw_auto", "auto", "dfl7"),
            w("dflw3", "3", "dfl7"),
            w("dflw2", "2", "dfl7"),
            w("dflw0", "+0", "dfl7"),
            {"tag": "dfl3", "spec": dfl(3), "needs": DFP, "ref": "nospec"},
            {"tag": "nospec_bi", "spec": None, "env": BIENV, "needs": BIP, "extra": TRIMOE},
            w("dflw_auto_bi", "auto", "nospec_bi", bi=True),                           # exact + adaptive
            w("dflw7_bi", "7", "nospec_bi", bi=True),
            w("dflw3_bi", "3", "nospec_bi", bi=True),
            w("dflw0_bi", "+0", "nospec_bi", bi=True),
        ]
    elif PLAN in ("run10", "run11"):  # lower-bit ladder (lossy, measured quality) incl. multi-user; run11 = A100 subset
        REV = {"Qwen/Qwen4-35B-A3B-FP8": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
               "RadixArk/Qwen4-35B-A3B-NVFP4": "b5e5f103d0413640b83981af5b9cb932fd0e6d53",
               "Xylolabs/Qwen4-35B-A3B-NVFP4": "90a63e8db04d5bc9215401e7f0aa30e40d37f874",
               "Nicolassuez/Qwen4-35B-A3B-W4A16": "d6c7730391cadd00c4d9281846f9d2a742f259c0"}
        def q(m):
            return {"model": m, "drop_after": True, "extra": ["--revision", REV[m]]}
        def mtpr(k, m):  # MTP draft weights come from the target repo: pin the same revision
            return dict(mtp(k, DH), revision=REV[m])
        def dfl(k):
            c = {"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": k,
                 "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"}
            if not IS_A100:
                c["attention_backend"] = "TRITON_ATTN"
            return c
        KV8 = ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8"]  # overrides STRICT (last wins)
        if PLAN == "run10":
            CONFIGS = [
                {"tag": "q_bf16", "spec": None, "qual": "ref"},
                {"tag": f"q_bf16w_fp8kv_mtp3_dh{DH}", "spec": mtp(3, DH), "qual": "cmp", "ref": "q_bf16",
                 "extra": KV8, "conc": [1, 32, 128, 256], "seqs": 256},
                dict(q("Xylolabs/Qwen4-35B-A3B-NVFP4"), tag="q_nvfp4mix_dfl7", spec=dfl(7), qual="cmp", ref="q_bf16",
                     needs="patch_vllm_dflash", conc=[1, 32, 128], seqs=128),
                dict(q("RadixArk/Qwen4-35B-A3B-NVFP4"), tag="q_nvfp4x_dfl7", spec=dfl(7), qual="cmp", ref="q_bf16",
                     needs="patch_vllm_dflash", conc=[1, 32, 128, 256], seqs=256, drop_after=False),  # reused below
                dict(q("Nicolassuez/Qwen4-35B-A3B-W4A16"), tag=f"q_w4a16_mtp3_dh{DH}",
                     spec=mtpr(3, "Nicolassuez/Qwen4-35B-A3B-W4A16"), qual="cmp", ref="q_bf16", conc=[1, 32, 128], seqs=128),
                dict(q("RadixArk/Qwen4-35B-A3B-NVFP4"), tag=f"q_nvfp4x_fp8kv_mtp3_dh{DH}",
                     spec=mtpr(3, "RadixArk/Qwen4-35B-A3B-NVFP4"), qual="cmp",
                     ref="q_bf16", conc=[1, 32, 128, 256, 450], seqs=450),
            ]
            for c in CONFIGS[2:]:  # q() put its --revision in extra; KV8 only where wanted
                if c["tag"].startswith("q_nvfp4x_fp8kv"):
                    c["extra"] = c["extra"] + KV8
        else:  # run11: A100 80GB (no FP8/FP4 tensor cores: weight-only dequant kernels)
            CONFIGS = [
                {"tag": "q_bf16", "spec": None, "qual": "ref"},
                dict(q("Qwen/Qwen4-35B-A3B-FP8"), tag=f"q_fp8_mtp3_dh{DH}", spec=mtpr(3, "Qwen/Qwen4-35B-A3B-FP8"),
                     qual="cmp", ref="q_bf16", conc=[1, 16, 32, 64], seqs=64),
                dict(q("Nicolassuez/Qwen4-35B-A3B-W4A16"), tag=f"q_w4a16_mtp3_dh{DH}",
                     spec=mtpr(3, "Nicolassuez/Qwen4-35B-A3B-W4A16"), qual="cmp", ref="q_bf16", conc=[1, 16, 32, 64, 128], seqs=128),
                {"tag": "c_nospec_a100", "spec": None, "seqs": 128, "conc": [1, 16, 32, 64, 128], "mbt": 8192},
            ]
    elif PLAN == "run7":  # side-by-side minimal-loss tiers vs strict BF16: speed + measured quality (+ short multi-user)
        R7 = {"Qwen/Qwen4-35B-A3B-FP8": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
              "RadixArk/Qwen4-35B-A3B-NVFP4": "b5e5f103d0413640b83981af5b9cb932fd0e6d53"}
        CONFIGS = [
            {"tag": "q_bf16", "spec": None, "qual": "ref"},                                   # quality reference
            {"tag": f"q_bf16_mtp3_dh{DH}", "spec": mtp(3, DH), "qual": "cmp", "conc": [1, 32, 64], "seqs": 64,
             "ref": "q_bf16"},
            {"tag": f"q_fp8_mtp3_dh{DH}", "spec": dict(mtp(3, DH), revision=R7["Qwen/Qwen4-35B-A3B-FP8"]),
             "model": "Qwen/Qwen4-35B-A3B-FP8", "qual": "cmp",
             "conc": [1, 32, 128], "seqs": 128, "drop_after": True, "ref": "q_bf16",
             "extra": ["--revision", R7["Qwen/Qwen4-35B-A3B-FP8"]]},
            {"tag": f"q_nvfp4x_mtp3_dh{DH}", "spec": dict(mtp(3, DH), revision=R7["RadixArk/Qwen4-35B-A3B-NVFP4"]),
             "model": "RadixArk/Qwen4-35B-A3B-NVFP4", "qual": "cmp",
             "conc": [1, 32, 128], "seqs": 128, "drop_after": True, "ref": "q_bf16",
             "extra": ["--revision", R7["RadixArk/Qwen4-35B-A3B-NVFP4"]]},
        ]
    elif PLAN == "run5":  # multi-user aggregate throughput, strict BF16 (C = 1/8/16/32)
        def dfl(k, model="RadixArk/Qwen4-35B-A3B-Dflash2"):
            return {"method": "dflash", "model": model, "num_speculative_tokens": k}
        # prompts <= 77 tokens + 512 output: 1088 (= the hybrid QSA/Mamba page size) keeps each request to one KV page
        MAXLEN = os.environ.get("FI_MAXLEN", "1088")
        CN = [1, 8, 32, 64, 128, 256, 450]          # nospec: ~800+ requests fit (one page each)
        C3 = [1, 8, 32, 64, 96]                     # MTP-3: GDN spec snapshots cap it near ~85 resident requests
        C1 = [1, 8, 32, 64, 128, 256]               # MTP-1: fewer snapshots
        CONFIGS = [
            {"tag": "c_nospec", "spec": None, "seqs": max(CN), "conc": CN, "mbt": 8192},
            {"tag": f"c_mtp3_dh{DH}", "spec": mtp(3, DH), "seqs": max(C3), "conc": C3, "mbt": 8192},
            {"tag": f"c_mtp1_dh{DH}", "spec": mtp(1, DH), "seqs": max(C1), "conc": C1, "mbt": 8192},
        ]
    else:  # run 2: base, best-so-far, draft-length map, batch-invariant exactness test, profiles
        CONFIGS = [
            {"tag": "nospec", "spec": None},
            {"tag": "mtp3", "spec": mtp(3)},
            {"tag": f"mtp3_dh{DH}", "spec": mtp(3, DH)},
            {"tag": "nospec_prof", "spec": None, "profile": True},
            # batch-invariant configs removed: confirmed on A100 run 2 that vLLM refuses VLLM_BATCH_INVARIANT for this model
            {"tag": f"mtp1_dh{DH}", "spec": mtp(1, DH)},
            {"tag": f"mtp2_dh{DH}", "spec": mtp(2, DH)},
            {"tag": f"mtp4_dh{DH}", "spec": mtp(4, DH)},
            {"tag": f"mtp3_dh{DH}_prof", "spec": mtp(3, DH), "profile": True},
        ]
    done = {}
    failed_downloads = set()
    qual_ref = f"{RUN}/qual_q_bf16/ref.jsonl"
    if LOSSY_C1 or PLAN == "run17":
        qual_ref = f"{FI}/qual_ref_bf16.jsonl"
    run23_scores = {}
    run28_results = {}
    run29_measured = {}
    run28_ref_tasks = None
    arms = run23_arms(CONFIGS, run23_scores, single_user=RUN25) if LOSSY_C1 else CONFIGS
    if RUN22:
        arms = run22_arms(CONFIGS)
    elif RUN26:
        arms = run26_arms(CONFIGS, run23_scores, exact_pair)
    elif RUN27:
        arms = (cfg for group in public_arm_groups(groups27, setup_min=14) for cfg in group)
    elif RUN28:
        arms = run28_arms(CONFIGS, hc_configs, exact_pair)
    elif RUN29:
        arms = run29_arms(groups27[0][1], groups27[2][1], dfl(), run29_measured)
    elif RUN29B:
        arms = run29b_arms(groups27[0][1], groups27[1][1], groups27[2][1], dfl())
    run19_completed = set()
    exact_refs = {}
    exact_results = {}
    run26_exact_attempted = False
    if RUN22 or RUN26 or RUN28 or PLAN in ("run20", "run21"):
        parity_configs = exact_pair if RUN26 or RUN28 else CONFIGS
        for cfg in parity_configs:
            if "ref" in cfg:
                exact_refs[cfg["tag"]] = cfg["ref"]
            if "copy_ref" in cfg:
                exact_refs[f"{cfg['tag']}_copy"] = cfg["copy_ref"]
    for i, cfg in enumerate(arms):
        reserve_min = 9 if RUN22 else 11 if PLAN == "run21" else 15
        if not (RUN25 or PUBLIC_PLANS) and left() < reserve_min * 60:
            log("SKIP", cfg["tag"], f"- under {reserve_min} min left before deadline")
            if RUN22:
                continue
            break
        tag = cfg["tag"]; port = 8100 + i
        if RUN29B:
            ARM_RESERVE_S = cfg.get("reserve_min", 0) * 60
            if left() <= ARM_RESERVE_S + RUN25_CLEANUP_MIN * 60:
                log(f"RUN29B RESULT {tag} SKIP arm time budget exhausted")
                continue
        model = cfg.get("model", MODEL)
        if local_model and local_model != model:
            drop_local_model(local_model)
            local_model = None
        if model == MODEL and not bf16_ready and not (RUN29_FAMILY and cfg.get("download")):
            log("SKIP", tag, "- BF16 checkpoint unavailable"); continue
        needs = cfg.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        if any(n not in PATCHED for n in needs):
            if RUN29_FAMILY:
                log(f"{PLAN.upper()} RESULT {tag} SKIP missing patches {sorted(set(needs) - PATCHED)}")
            log("SKIP", tag, "- requires", needs, "but applied:", sorted(PATCHED)); continue
        if cfg.get("negative_control") and cfg["ref"] not in done:
            log("SKIP", tag, "- negative-control reference unavailable"); continue
        if cfg.get("download") and local_model != model:
            if model in failed_downloads:
                if RUN29_FAMILY:
                    log(f"{PLAN.upper()} RESULT {tag} SKIP checkpoint unavailable")
                log("SKIP", tag, "- checkpoint unavailable"); continue
            local_model = model
            rc = download_local_model(*cfg["download"], model)
            if RUN28 and rc == 75 and bf16_ready:
                log("RUN28 freeing BF16 for the higher-priority NVFP4 arms; exact pair unavailable")
                drop_local_model(MODEL)
                bf16_ready = False
                rc = download_local_model(*cfg["download"], model)
            if rc != 0:
                if RUN29_FAMILY:
                    log(f"{PLAN.upper()} RESULT {tag} SKIP checkpoint download rc={rc}")
                log("SKIP", tag, f"- checkpoint download rc={rc}")
                if rc != 75:
                    drop_local_model(local_model)
                local_model = None
                failed_downloads.add(model)
                continue
            if RUN29_FAMILY and model != MODEL:
                try:
                    names = json.loads(Path(model, "model.safetensors.index.json").read_text())["weight_map"]
                    count = sum(".experts." in key and key.endswith(".input_scale") for key in names)
                    log(f"{PLAN.upper()} MOE checkpoint index: {count} routed expert input_scale entries")
                except (OSError, ValueError, KeyError) as error:
                    log(f"{PLAN.upper()} MOE checkpoint scale index unavailable: {error}")
        extra = server_extra(cfg)
        if cfg.get("profile"):
            extra += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": f"{RUN}/prof_{tag}",
                                                       "torch_profiler_with_stack": False,
                                                       "torch_profiler_use_gzip": True})]
        start_limit = cfg.get("start_s", (720 if i == 0 else 540)
                              if LOSSY_C1 or RUN22 or PLAN in ("run16", "run19", "run20", "run21")
                              else (900 if LOCAL_MODELS else 2700))
        if RUN26 and tag in exact_refs:
            run26_exact_attempted = True
        proc, slog, ok = serve(tag, model, extra, port,
                               start_limit=start_limit, env_extra=cfg.get("env"),
                               max_seqs=cfg.get("seqs", 1))
        if not ok and cfg.get("fallback") and left() > 15 * 60:
            killgroup(proc); slog.close()
            os.replace(slog.name, f"{RUN}/{tag}.server.fail.log")
            cfg = dict(cfg, **cfg["fallback"]); cfg.pop("fallback")
            log(f"RETRY {tag} with seqs={cfg.get('seqs')} extra={cfg.get('extra')}")
            extra = server_extra(cfg)
            proc, slog, ok = serve(tag, model, extra, port, start_limit=start_limit, env_extra=cfg.get("env"),
                                   max_seqs=cfg.get("seqs", 1))
        dmon = subprocess.Popen(f"nvidia-smi dmon -s pucm -d 2 > {RUN}/{tag}.dmon.txt", shell=True,
                                preexec_fn=os.setsid)
        try:
            if not ok:
                if i == 0 and not LOCAL_MODELS and not RUN22:
                    raise RuntimeError(f"reference server failed to start: {tag}")
                log(f"SKIP {tag}: server failed to start (see runs/{tag}.server.log)")
                if RUN28 and cfg.get("qual") == "cmp":
                    log(f"RUN28 KL GATE {tag}: FAIL unavailable measurement (server failed to start)")
                if RUN29_FAMILY:
                    log(f"{PLAN.upper()} RESULT {tag} FAIL server failed to start; see runs/{tag}.server.log")
                continue
            if PLAN == "run21":
                verify_run21_arm(cfg, Path(slog.name))
            if PLAN == "run24" or RUN27:
                log_run24_startup(tag, slog.name)
            if RUN27:
                run27_public_benches(cfg, port)
                if not cfg.get("conc"):
                    continue
            if RUN29_FAMILY:
                log_run24_startup(tag, slog.name)
                run29_report(cfg, port, slog.name, run29_measured)
                continue
            if cfg.get("qual"):
                u = f"http://127.0.0.1:{port}"
                rc = sh(f"cd {FI} && {PY} fastbench.py --url {u} --model qwen4 --prompts prompts_smoke.jsonl --tag {tag} "
                        f"--out {RUN} --max-tokens 512", timeout=180 if LOSSY_C1 else 2400, check=False)
                log(f"{tag} fastbench rc={rc}")
                h2h_rc = public_h2h(tag, port) if RUN26 or (RUN28 and cfg["qual"] == "cmp") else None
                if rc in (0, 1):
                    done[tag] = cfg
                qd = f"{RUN}/qual_{tag}"; os.makedirs(qd, exist_ok=True)
                if RUN28:
                    for name in ("ref.jsonl", "cmp.summary.json", "tasks.summary.json", "tasks_vs_q_bf16.json"):
                        Path(qd, name).unlink(missing_ok=True)
                qual_timeout = 300 if LOSSY_C1 else 1000
                # run23: qualbench's own budget (tasks default 360 s, run17 q_bf16 used all of it) must end before the
                # 300 s kill so every mode writes its summary; a killed tasks run left no summary at all.
                qbudget = " --budget-seconds 270" if LOSSY_C1 else ""
                rq = None
                if cfg["qual"] == "ref":
                    rq = sh(f"cd {FI} && {PY} qualbench.py --mode ref --url {u} --out {qd}{qbudget}",
                            timeout=qual_timeout, check=False)
                    log(f"QUAL {tag} ref rc={rq}")
                    if (LOSSY_C1 or PLAN == "run17") and rq == 0 and os.path.isfile(f"{qd}/ref.jsonl"):
                        qual_ref = f"{qd}/ref.jsonl"
                    elif RUN28:
                        log(f"RUN28 using bundled q_bf16 quality reference at {qual_ref}")
                elif os.path.isfile(qual_ref):
                    rq = sh(f"cd {FI} && {PY} qualbench.py --mode cmp --url {u} --out {qd} --ref {qual_ref}{qbudget}",
                            timeout=qual_timeout, check=False)
                    log(f"QUAL {tag} cmp rc={rq}")
                elif LOSSY_C1 or PLAN == "run17":
                    log(f"SKIP QUAL {tag} cmp - reference unavailable at {qual_ref}")
                if not RUN26:
                    rt = sh(f"cd {FI} && {PY} qualbench.py --mode tasks --url {u} --out {qd}{qbudget}",
                            timeout=qual_timeout, check=False)
                    log(f"QUAL {tag} tasks rc={rt}")
                if RUN28:
                    arm_tasks = Path(qd, "tasks.summary.json")
                    if cfg["qual"] == "ref" and arm_tasks.is_file():
                        run28_ref_tasks = arm_tasks
                    elif cfg["qual"] == "cmp" and run28_ref_tasks and arm_tasks.is_file():
                        paired_rc = sh(f"cd {FI} && {PY} qualbench.py --compare {run28_ref_tasks} {arm_tasks} "
                                       f"> {qd}/tasks_vs_q_bf16.json", timeout=30, check=False)
                        log(f"QUAL {tag} tasks vs q_bf16 rc={paired_rc}")
                    elif cfg["qual"] == "cmp":
                        log(f"SKIP QUAL {tag} paired tasks - missing task summary")
                sh(f"ls {qd}; for f in {qd}/*summary*.json; do echo == $f; head -c 1500 $f; echo; done", check=False)
                # C=128 selection needs speed + KL only; the 300-item task suite rarely finishes inside 270 s at C=1.
                if RUN25:
                    run25_report(tag, qd, rc, rq if cfg["qual"] == "cmp" else None, rt)
                elif RUN28 and cfg["qual"] == "cmp":
                    run28_report(cfg, qd, qual_ref, rc, h2h_rc, rq, rt, slog.name, run28_results)
                elif RUN26 and cfg["qual"] == "cmp" and rc == rq == h2h_rc == 0:
                    score = run26_score(tag, qd)
                    if score is not None:
                        run23_scores[tag] = score
                elif PLAN == "run23" and cfg["qual"] == "cmp" and rc == rq == 0:
                    score = run23_score(tag, qd)
                    if score is not None:
                        run23_scores[tag] = score
                if not cfg.get("conc"):
                    continue
            if cfg.get("conc"):
                fixed_window = PLAN in ("run18", "run23", "run24", "run27")
                duration = "90" if fixed_window else os.environ.get("FI_CONC_DUR", "90")
                min_conc_time = (4 if fixed_window else 10) * 60
                for C in cfg["conc"]:
                    if left() < min_conc_time:
                        log("SKIP conc", tag, C, "- deadline"); break
                    mixed_conc_bench(tag, port, C, duration, fixed_window=fixed_window)
                continue
            if cfg.get("profile"):
                u = f"http://127.0.0.1:{port}"
                body = json.dumps({"model": "qwen4", "messages": [{"role": "user", "content":
                        "Write a 200-word short story about a lighthouse keeper."}], "max_tokens": 160, "temperature": 0,
                        "chat_template_kwargs": {"reasoning_effort": "off"}}).encode()
                post = lambda path, data=b"{}": urllib.request.urlopen(urllib.request.Request(
                    u + path, data=data, headers={"Content-Type": "application/json"}), timeout=600).read()
                post("/v1/chat/completions", body)  # warm
                post("/start_profile"); post("/v1/chat/completions", body); post("/stop_profile")
                time.sleep(20)
                sh(f"ls -la {RUN}/prof_{tag}; head -60 {RUN}/prof_{tag}/*profiler_out.txt", check=False)
                continue
            if PLAN == "run19":
                run19_completed.update(run19_bench(cfg, port, slog.name))
                continue
            benches = [(tag, cfg.get("suite", "smoke"))]
            if cfg.get("both_suites"):
                benches.append((f"{tag}_copy", "copy"))
            for bench_tag, suite in benches:
                timeout = 360 if suite == "copy" else (180 if RUN22 or RUN26 or RUN28 or PLAN in ("run16", "run20", "run21") else 2400)
                rc = sh(f"cd {FI} && {PY} fastbench.py --url http://127.0.0.1:{port} --model qwen4 "
                        f"--prompts prompts_{suite}.jsonl --tag {bench_tag} --out {RUN} --max-tokens 512",
                        timeout=timeout, check=False)
                log(f"{bench_tag} fastbench rc={rc}")
                if RUN26:
                    public_h2h(tag, port)
                    if rc == 0:
                        try:
                            verify_run22_arm(cfg, Path(slog.name))
                        except (OSError, RuntimeError) as error:
                            log(f"FAIL {bench_tag}: {error}")
                            continue
                if RUN28:
                    h2h_rc = public_h2h(tag, port)
                    try:
                        verify_run22_arm(cfg, Path(slog.name))
                        lines = Path(slog.name).read_text(errors="replace")
                        if cfg["spec"] and "bf16_freed=False reason=shared_module:draft.lm_head" not in lines:
                            raise RuntimeError("expected BF16 head retained for draft.lm_head")
                        stats = json.loads(Path(RUN, f"{tag}.summary.json").read_text())["all"]
                        if rc != 0 or h2h_rc != 0 or (cfg["spec"] and not stats["accept_len"]):
                            raise RuntimeError(f"invalid exact benchmark (smoke_rc={rc}, h2h_rc={h2h_rc})")
                    except (OSError, ValueError, KeyError, RuntimeError) as error:
                        log(f"RUN28 EXACT {tag}: FAIL {error}")
                        continue
                if RUN22:
                    if rc != 0:
                        log(f"{bench_tag} FAIL - fastbench rc={rc}")
                        continue
                    try:
                        verify_run22_arm(cfg, Path(slog.name))
                        stats = json.loads(Path(RUN, f"{bench_tag}.summary.json").read_text())["all"]
                        if stats["n"] != 10 or not stats["tokens_over_decode_time_tps"]:
                            raise RuntimeError(f"expected 10 measured smoke prompts, got {stats['n']}")
                        if cfg["spec"] and not stats["accept_len"]:
                            raise RuntimeError("speculation inactive")
                    except (OSError, ValueError, KeyError, RuntimeError) as error:
                        log(f"{bench_tag} FAIL - {error}")
                        continue
                if rc == 3 and suite == "smoke":
                    raise RuntimeError("fastbench signalled thinking leak / length cap")
                if rc == 0 or (rc == 1 and PLAN not in ("run20", "run21") and not (RUN22 or RUN26)):
                    s = json.load(open(f"{RUN}/{bench_tag}.summary.json"))
                    if PLAN == "run21" and not s["all"].get("tokens_over_decode_time_tps"):
                        raise RuntimeError(f"{bench_tag}: no throughput measurement")
                    if cfg["spec"] and not s["all"].get("accept_len"):
                        if RUN26:
                            log(f"FAIL {bench_tag}: speculation inactive")
                            continue
                        if PLAN == "run21":
                            raise RuntimeError(f"{bench_tag}: speculation inactive")
                        log(f"WARNING {bench_tag}: no speculative drafts observed; MTP may be inactive")
                    done[bench_tag] = cfg if suite == "smoke" else {"ref": None}
                    ref = exact_refs.get(bench_tag)
                    if ref in done:
                        exact_results[bench_tag] = bench_parity(ref, bench_tag)
                        if additional := cfg.get("additional_ref"):
                            if additional in done:
                                exact_results[bench_tag] = bench_parity(additional, bench_tag) and exact_results[bench_tag]
                            else:
                                log(f"PARITY {additional} vs {bench_tag}: UNVERIFIED (missing successful benchmark)")
                                del exact_results[bench_tag]
                    elif suite == "copy" or PLAN == "run21" or RUN22:
                        bench_summary(bench_tag)
                    info_ref = cfg.get("info_ref") if suite == "smoke" else None
                    if (PLAN == "run21" or RUN22) and info_ref in done:
                        rc_info = sh(f"cd {FI} && {PY} fastbench.py --compare {RUN}/{info_ref}.jsonl "
                                     f"{RUN}/{bench_tag}.jsonl", check=False)
                        log(f"PARITY-INFO {info_ref} vs {bench_tag}: {'PASS' if rc_info == 0 else 'FAIL'} "
                            f"(not gated)")
        finally:
            killgroup(dmon); killgroup(proc); slog.close()
            log(f"{tag} server stopped, gpu used {gpu_used_mib()} MiB")
            if RUN22 and tag in done:
                try:
                    log_run22_metrics(tag, cfg["spec"])
                except (OSError, ValueError, KeyError) as error:
                    log(f"RUN22 METRICS {tag}: {error}")
            if (PLAN == "run20" or RUN22) and (body := cfg["env"].get("FI_DFL_BODY")) in ("fp8", "fp8_nofc"):
                log_body_startup(tag, body, slog.name)
            if cfg.get("replay_sanity") and ok:
                with open(slog.name) as f:
                    stats = [tuple(map(int, pair)) for line in f
                             for pair in re.findall(r"FI_GDN_REPLAY stats: checked_steps=(\d+) count_mismatches=(\d+)", line)]
                if stats:
                    steps = max(steps for steps, _ in stats)
                    mismatches = max(count for _, count in stats)
                    status = "PASS" if steps > 0 and mismatches == 0 else "FAIL"
                    log(f"REPLAY SANITY {status}: checked_steps={steps} count_mismatches={mismatches}")
                else:
                    log("REPLAY SANITY FAIL: no count_mismatches stats")
            if cfg.get("drop_base_after") and LOCAL_MODELS:
                drop_local_model(MODEL)
                bf16_ready = False
            if cfg.get("drop_after") and cfg.get("model"):
                if cfg.get("download"):
                    drop_local_model(model)
                    local_model = None
                else:
                    d = "models--" + model.replace("/", "--")
                    hfh = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
                    hub = os.environ.get("HF_HUB_CACHE", os.path.join(hfh, "hub"))
                    sh(f"rm -rf {hub}/{d} {hfh}/xet; df -h /content | tail -1", check=False)

    # 5a. the key exactness question: with batch invariance ON, does speculative == plain decode?
    bi_spec = f"mtp3_dh{DH}_bi"
    if "nospec_bi" in done and bi_spec in done:
        rc = sh(f"cd {FI} && {PY} fastbench.py --compare {RUN}/nospec_bi.jsonl {RUN}/{bi_spec}.jsonl", check=False)
        log(f"PARITY nospec_bi vs {bi_spec}: {'PASS' if rc == 0 else 'FAIL'}")
    # 5. strict parity vs the first no-spec run (all configs are strict BF16 by construction)
    if PLAN != "run21" and not RUN22 and not RUN28:
        for tag in list(done)[1:]:
            ref = done[tag].get("ref", "nospec")
            if ref in done and tag not in exact_refs:
                bench_parity(ref, tag)
    if RUN26:
        for tag, ref in exact_refs.items():
            if tag not in exact_results:
                log(f"PARITY {ref} vs {tag}: UNVERIFIED (exact tier skipped or unsuccessful)")
                if run26_exact_attempted:
                    raise RuntimeError(f"run26 required parity could not be measured: {ref} vs {tag}")
            elif not exact_results[tag]:
                raise RuntimeError(f"run26 required parity failed: {ref} vs {tag}")
    if RUN28:
        for tag, ref in exact_refs.items():
            if tag not in exact_results:
                log(f"PARITY {ref} vs {tag}: UNVERIFIED (exact tier skipped or unsuccessful)")
    if PLAN == "run19":
        run19_parity(CONFIGS, run19_completed)
    elif PLAN == "run16":
        profile_run16(CONFIGS, PATCHED)
    elif RUN22 or PLAN in ("run20", "run21"):
        for tag, ref in exact_refs.items():
            if tag not in exact_results:
                log(f"PARITY {ref} vs {tag}: UNVERIFIED (missing successful benchmark)")
        failed = [tag for tag in exact_refs if not exact_results.get(tag)]
        if PLAN == "run21":
            missing = {cfg["tag"] for cfg in CONFIGS} - done.keys()
            if missing:
                raise RuntimeError(f"run21 incomplete arms: {sorted(missing)}")
            profile_run21(done, set(failed))
        if RUN22:
            mismatched = [tag for tag in failed if tag in exact_results]
            log(PLAN.upper(), "PARITY mismatches", mismatched, "unverified", [tag for tag in failed if tag not in exact_results])
            profile_run22(done, exact_results)
        elif failed:
            raise RuntimeError(f"{PLAN} required parity did not pass for {', '.join(failed)}")
except BaseException as e:  # noqa: BLE001  (log everything, including SystemExit/KeyboardInterrupt)
    log("ABORT:", repr(e)[:400])
    if RUN31:
        run31_result("job", "FAIL", reason=repr(e)[:400])
    if RUN33:
        run33_result("job", "FAIL", reason=repr(e)[:400])
        log("RUN33 E2E VERDICT INCOMPLETE - job aborted")
    if RUN40:
        run40_report("job", "FAIL", reason=repr(e)[:400])
    if RUN39:
        run39_report("job", "FAIL", reason=repr(e)[:400])
    if RUN38:
        run38_report("job", "FAIL", reason=repr(e)[:400])
    if RUN37:
        run37_report("job", "FAIL", reason=repr(e)[:400])
    if RUN36:
        run36_report("job", "FAIL", reason=repr(e)[:400])
    if RUN35:
        run35_result("job", "FAIL", reason=repr(e)[:400])
    if RUN34:
        run34_result("job", "FAIL", reason=repr(e)[:400])
        log('RUN34 BEST {"arm": null, "reason": "job aborted"}')
    if RUN32:
        run32_result("job", "FAIL", reason=repr(e)[:400])
        log('RUN32 BEST {"arm": null, "reason": "job aborted"}')
    if PLAN == "run21":
        raise
finally:
    if PLAN != "run13e":
        subprocess.run("pkill -9 -f 'vllm serve|EngineCore|VLLM::|nvidia-smi dmon'", shell=True)
    if local_model:
        drop_local_model(local_model, diagnostics=not (RUN34 or RUN35 or RUN36 or RUN37 or RUN38 or RUN39 or RUN40))
    if ((LOSSY_C1 or RUN27) and bf16_ready) or (RUN30 and Path(MODEL).exists()):
        drop_local_model(MODEL)
    # 5b. from-spec PyTorch reference vs vLLM greedy tokens (validates our model spec; reference for our kernels)
    try:
        if (not LOCAL_MODELS and not RUN22 and PLAN not in ("run8", "run12", "run13e", "run16", "run19", "run20", "run21")
                and left() > 22 * 60 and os.path.exists(f"{RUN}/nospec.jsonl") and os.path.exists(PY)):
            sh(f"cd {FI} && {PY} fi_ref.py --model {MODEL} --vllm-run {RUN}/nospec.jsonl --n 64 "
               f"--out {RUN}/fi_ref.jsonl", timeout=min(1500, max(60, left() - 13 * 60)), check=False)
    except BaseException as e:  # noqa: BLE001
        log("FI_REF ABORT:", repr(e)[:300])
    # 6. fastinfer kernel microbenchmarks (our Rust+CUDA kernels vs cuBLAS / vLLM Triton MoE on the same GPU)
    try:
        engine_enabled = not LOCAL_MODELS and not RUN22 and PLAN not in (
            "run5", "run7", "run9", "run10", "run11", "run14", "run15", "run16", "run19", "run20", "run21",
        )
        if PLAN == "run13e":
            engine_enabled = engine_ready
        if engine_enabled and left() > 12 * 60 and "engine.tgz" in FILES:  # noqa: F821
            KB = time.time()
            sh(f"mkdir -p {FI}/engine && tar xzf {FI}/engine.tgz -C {FI}/engine", check=False)
            cc = subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True,
                                capture_output=True, text=True).stdout.strip()
            arch = "-arch=sm_80" if cc.startswith("8.0") else "-gencode arch=compute_120a,code=sm_120a"
            cub = "fi_sm80.cubin" if cc.startswith("8.0") else "fi_sm120a.cubin"
            sh(f"cd {FI}/engine && /usr/local/cuda/bin/nvcc -O3 -cubin {arch} -o kernels/{cub} kernels/fi_kernels.cu",
               timeout=600)
            sfx = cub.replace("fi_", "").replace(".cubin", "")  # sm80 / sm120a
            sh(f"cp {FI}/engine/kernels/{cub} {FI}/engine/kernels/fi_kernels_{sfx}.cubin", check=False)
            sh(f"cd {FI}/engine/kernels && for f in *.cu; do [ \"$f\" = fi_kernels.cu ] && continue; "
               f"/usr/local/cuda/bin/nvcc -O3 -cubin {arch} -o ${{f%.cu}}_{sfx}.cubin $f || echo NVCC_FAIL $f; done",
               timeout=900, check=False)
            if PLAN in ("run13", "run13e"):  # exact in-engine MTP speculation
                K = f"{FI}/engine/kernels"; T = f"cd {FI}/engine/tests && {PY}"
                need = [f"{K}/{n}_{sfx}.cubin" for n in ("fi_kernels", "fi_kernels_v2", "qsa", "fi_glue", "fi_hc_v2", "moe_c12_v2")]
                miss = [n for n in need if not os.path.exists(n)]
                if miss:
                    raise RuntimeError(f"missing cubins (NVCC_FAIL?): {miss}")
                args = (f"{MODEL} {K}/fi_kernels_{sfx}.cubin {K}/fi_kernels_v2_{sfx}.cubin "
                        f"{K}/qsa_{sfx}.cubin --fuse --hc-v2 --glue --moe-c12 --ref-moe kernel "
                        f"--vllm-run {RUN}/nospec.jsonl")
                base = f"{T} engine_spec.py {args}"
                variants = [("bf16_all", "--k all --draft-head bf16 --n 256", 2400, 30),
                            ("fp8_k3", "--k 3 --draft-head fp8 --n 256", 1500, 15)]
                if PLAN == "run13e":  # run13's two arms first; k=7 and the engine_step baseline after them
                    variants.append(("bf16_k7", "--k 7 --draft-head bf16 --n 256", 900, 0))
                for name, flags, tmo, need_min in variants:
                    if PLAN == "run13" and left() < need_min * 60:
                        log("SKIP engine_spec", name, "- deadline"); continue
                    rc = sh(f"{base} {flags} --out {RUN}/engine_spec_{name}.json", timeout=tmo, check=False)
                    log(f"ENGINE_SPEC {name} rc={rc}")
                    sh(f"python3 -c \"import json;d=json.load(open('{RUN}/engine_spec_{name}.json'));"
                       f"print(json.dumps(d.get('summary'))[:1500])\" 2>&1 | head -c 1800", check=False)
                if PLAN == "run13e":
                    rc = sh(f"{T} engine_step.py {args} --n 64 --out {RUN}/engine_step_baseline.json",
                            timeout=720, check=False)
                    log(f"ENGINE_STEP baseline rc={rc}")
                raise StopIteration(f"{PLAN} engine spec stage done")
            if PLAN == "run12":  # engine v2: glue kernels + HC v2 + routed-MoE c12
                K = f"{FI}/engine/kernels"; T = f"cd {FI}/engine/tests && {PY}"
                sh(f"{T} test_hc_v2.py {MODEL} {K}/fi_kernels_{sfx}.cubin {K}/fi_hc_v2_{sfx}.cubin {RUN}/test_hc_v2.json",
                   timeout=900, check=False)
                base = (f"{T} engine_step.py {MODEL} {K}/fi_kernels_{sfx}.cubin {K}/fi_kernels_v2_{sfx}.cubin "
                        f"{K}/qsa_{sfx}.cubin --n 64 --ref-moe kernel --vllm-run {RUN}/nospec.jsonl")
                bl = f"--engine-baseline {RUN}/engine_step_bf16_fuse.json"
                combos = [("bf16_fuse", "--fuse", 1800, 12),
                          ("hc2_glue_fuse", f"--fuse --hc-v2 --glue {bl}", 1800, 12),
                          ("hc2_glue_c12moe_fuse", f"--fuse --hc-v2 --glue --moe-c12 {bl}", 3000, 25),
                          ("c12all_hc2_glue_fuse", f"--fuse --hc-v2 --glue --moe-c12 --c12 {bl}", 3000, 25),
                          ("hc2_fuse", f"--fuse --hc-v2 {bl}", 1800, 12),
                          ("glue_fuse", f"--fuse --glue {bl}", 1800, 12)]
                for name, flags, tmo, need in combos:
                    if left() < need * 60:
                        log("SKIP engine_step", name, "- deadline"); continue
                    rc = sh(f"{base} {flags} --out {RUN}/engine_step_{name}.json", timeout=tmo, check=False)
                    log(f"ENGINE {name} rc={rc}")
                    sh(f"python3 -c \"import json;d=json.load(open('{RUN}/engine_step_{name}.json'));"
                       f"print(json.dumps(d.get('summary'))[:600])\" 2>&1 | head -c 800", check=False)
                raise StopIteration("run12 engine v2 stage done")
            if PLAN == "run8":
                K = f"{FI}/engine/kernels"; T = f"cd {FI}/engine/tests && {PY}"
                sh(f"{T} test_qsa.py {MODEL} {K}/qsa_{sfx}.cubin {RUN}/test_qsa.json", timeout=900, check=False)
                sh(f"{T} test_hc_v2.py {MODEL} {K}/fi_kernels_{sfx}.cubin {K}/fi_hc_v2_{sfx}.cubin {RUN}/test_hc_v2.json",
                   timeout=900, check=False)
                sh(f"{T} test_moe_c12_v2.py {MODEL} {K}/fi_kernels_v2_{sfx}.cubin {K}/moe_c12_v2_{sfx}.cubin "
                   f"{RUN}/test_moe_c12_v2.json", timeout=900, check=False)
                base = (f"{T} engine_step.py {MODEL} {K}/fi_kernels_{sfx}.cubin {K}/fi_kernels_v2_{sfx}.cubin "
                        f"{K}/qsa_{sfx}.cubin --n 64 --ref-moe kernel --vllm-run {RUN}/nospec.jsonl")
                for name, flags in (("bf16", ""), ("bf16_fuse", "--fuse"), ("c12_fuse", "--c12 --fuse")):
                    if left() < 12 * 60:
                        log("SKIP engine_step", name, "- deadline"); break
                    rc = sh(f"{base} {flags} --out {RUN}/engine_step_{name}.json", timeout=1800, check=False)
                    log(f"ENGINE {name} rc={rc}")
                    sh(f"python3 -c \"import json;d=json.load(open('{RUN}/engine_step_{name}.json'));"
                       f"print({{k: d[k] for k in d if not isinstance(d[k], (list, dict))}})\" 2>&1 | head -c 1500",
                       check=False)
                raise StopIteration("run8 engine stage done")
            sh("test -x $HOME/.cargo/bin/cargo || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal)",
               timeout=600)
            sh(f"cd {FI}/engine && $HOME/.cargo/bin/cargo build --release --workspace --examples 2>&1 | tail -3 && "
               f"$HOME/.cargo/bin/cargo build --release -p fi-bench 2>&1 | tail -2", timeout=900)
            sh(f"cd {FI}/engine && ./target/release/examples/audit {MODEL} 2>&1 | tail -16", timeout=300, check=False)
            sh(f"cd {FI}/engine && ./target/release/fi-bench kernels {RUN}/fi_bench.json > {RUN}/fi_bench.txt 2>&1; "
               f"cat {RUN}/fi_bench.txt", timeout=900, check=False)
            if os.path.exists(PY):
                sh(f"{PY} {FI}/baseline_kernels.py > {RUN}/baseline_kernels.jsonl 2>&1; cat {RUN}/baseline_kernels.jsonl",
                   timeout=900, check=False)
            log(f"KBENCH done in {(time.time()-KB)/60:.1f} min")
            # 7. layer-kernel tests on REAL weights vs the from-spec reference (correctness in bf16 ulps + speed)
            if os.path.exists(PY) and os.path.exists(f"{MODEL}/model.safetensors.index.json"):
                sh(f"cd {FI}/engine/tests && {PY} test_c12.py {MODEL} {FI}/engine/kernels/{cub} {RUN}/test_c12.json",
                   timeout=900, check=False)
                sh(f"cd {FI}/engine/tests && {PY} fair_kernels.py {FI}/engine/kernels/{cub} {RUN}/fair_kernels.json",
                   timeout=900, check=False)
                sh(f"cd {FI}/engine/tests && {PY} test_hc.py {MODEL} {FI}/engine/kernels/{cub} {RUN}/test_hc.json",
                   timeout=600, check=False)
                sh(f"cd {FI}/engine/tests && {PY} test_gdn.py {MODEL} {FI}/engine/kernels/{cub} {RUN}/test_gdn.json",
                   timeout=600, check=False)
                sh(f"cd {FI}/engine/tests && {PY} test_moe.py {MODEL} {FI}/engine/kernels/{cub} {RUN}/test_moe.json",
                   timeout=600, check=False)
                if os.path.exists(f"{FI}/engine/kernels/qsa_{sfx}.cubin"):
                    sh(f"cd {FI}/engine/tests && {PY} test_qsa.py {MODEL} {FI}/engine/kernels/qsa_{sfx}.cubin "
                       f"{RUN}/test_qsa.json", timeout=900, check=False)
                if os.path.exists(f"{FI}/engine/kernels/moe_c12_{sfx}.cubin") and os.path.exists(f"{FI}/engine/tests/test_moe_c12.py"):
                    sh(f"cd {FI}/engine/tests && {PY} test_moe_c12.py {MODEL} {FI}/engine/kernels/{cub} "
                       f"{FI}/engine/kernels/moe_c12_{sfx}.cubin {RUN}/test_moe_c12.json", timeout=900, check=False)
                if os.path.exists(f"{FI}/engine/kernels/moe_c12_v2_{sfx}.cubin") and os.path.exists(f"{FI}/engine/kernels/fi_kernels_v2_{sfx}.cubin"):
                    sh(f"cd {FI}/engine/tests && {PY} test_moe_c12_v2.py {MODEL} {FI}/engine/kernels/fi_kernels_v2_{sfx}.cubin "
                       f"{FI}/engine/kernels/moe_c12_v2_{sfx}.cubin {RUN}/test_moe_c12_v2.json", timeout=900, check=False)
                if os.path.exists(f"{FI}/engine/kernels/fi_kernels_v2_{sfx}.cubin") and os.path.exists(f"{FI}/engine/tests/test_v2.py"):
                    sh(f"cd {FI}/engine/tests && {PY} test_v2.py {MODEL} {FI}/engine/kernels/{cub} "
                       f"{FI}/engine/kernels/fi_kernels_v2_{sfx}.cubin {RUN}/test_v2.json", timeout=1200, check=False)
    except StopIteration as e:
        log(str(e))
    except BaseException as e:  # noqa: BLE001
        log("KBENCH ABORT:", repr(e)[:300])
    if PLAN == "run13e" and Path(FI, "prompts_smoke.jsonl").is_file():
        try:
            engine_spec_summary(engine_reports)
        except (OSError, ValueError, KeyError) as error:
            log("ENGINE_SPEC SUMMARY failed:", error)
    if TIMED_PLAN:
        try:
            subprocess.run(["tar", "czf", "results.tgz", "runs", "run.log"], cwd=FI,
                           timeout=max(1, min(90, left())), check=True)
        except (OSError, subprocess.SubprocessError) as error:
            log("PACKAGE FAILED:", error)
    else:
        subprocess.run(f"cd {FI} && tar czf results.tgz runs run.log", shell=True)
    log(f"ALL DONE in {(time.time()-T_START)/60:.1f} min")
