"""Tune the pinned vLLM modular BF16 TritonExperts path on the G4 RTX PRO 6000.

FlashInfer CUTLASS (the default run16/run20 non-BI backend) does not read these
files. Serve the output with --moe-backend triton, and set
VLLM_TUNED_CONFIG_FOLDER to <out-dir>/per_m or <out-dir>/bi. The BI table uses
one config at M=1..8 and is compatible with FI_BI_M8 (which selects key 8).
Keep VLLM_BATCH_INVARIANT=0: vLLM's separate native flag bypasses JSON files.

This benchmarks the serving experts class, with a ring of random BF16 weights
at the real shapes. Real routed IDs can be collected with --sample-model; they
are consecutive accepted decode rows, so they approximate verify inputs.
M=16/32 mixes independent requests. The fallback is uniform distinct top-8
per row. Routing weights in both cases are synthetic, shared between contenders.
"""

import argparse
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

E, H, N, TOPK = 256, 2048, 512, 8
W1_SHAPE, W2_SHAPE = (E, 2 * N, H), (E, H, N)
SMALL = tuple(range(1, 9))
SIZES = (*SMALL, 16, 32)
MAX_M = 65536  # past the last transition (M=33024) in the pinned BF16 heuristic
KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
        "num_warps", "num_stages", "SPLIT_K")
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def build_table(base, replacements):
    """Place both endpoints of each unchanged interval into vLLM's nearest-key table."""
    table = {}
    start = 1
    previous = replacements.get(1, base[1])
    for m in range(2, len(base)):
        current = replacements.get(m, base[m])
        if current != previous:
            table[start] = table[m - 1] = previous
            start, previous = m, current
    table[start] = table[len(base) - 1] = previous
    # Expose every measured key explicitly, including BI key 8.
    table.update(replacements)
    return dict(sorted(table.items()))


def candidates(baseline):
    # Limit compile work on sm_120. Include both same- and mixed-expert tile
    # schedules for aligned M=16/32, and try deeper stages only at small K.
    tiles = [
        (16, 32, 64, 1, 4, 3), (16, 32, 128, 1, 4, 3),
        (16, 64, 64, 1, 4, 3), (16, 64, 64, 1, 4, 5),
        (16, 64, 128, 1, 4, 2), (16, 64, 128, 1, 4, 3),
        (16, 64, 128, 1, 8, 3), (16, 64, 256, 1, 4, 2),
        (16, 128, 64, 1, 4, 3), (16, 128, 128, 1, 4, 2),
        (16, 128, 128, 1, 8, 3), (16, 64, 128, 16, 4, 3),
        (16, 128, 64, 16, 4, 3), (32, 64, 64, 1, 4, 3),
        (32, 64, 128, 16, 4, 3), (32, 128, 64, 16, 8, 3),
    ]
    configs = []
    for config in baseline:
        if config not in configs:
            configs.append(config)
    for tile in tiles:
        config = dict(zip(KEYS, (*tile, 1)))
        if config not in configs:
            configs.append(config)
    return configs


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("MoE tuning deadline")
    return seconds


def sample_routes(args):
    """Collect real route IDs via vLLM's public offline routed-experts output."""
    from vllm import LLM, SamplingParams

    fixtures = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    model = LLM(
        model=args.sample_model, dtype="bfloat16", kv_cache_dtype="bfloat16",
        attention_config={"indexer_kv_dtype": "bf16"}, trust_remote_code=True,
        max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=1024,
        language_model_only=True, enforce_eager=True, enable_prefix_caching=True,
        enable_flashinfer_autotune=False, enable_return_routed_experts=True,
        moe_backend="triton",
    )
    requests = model.chat(
        [[{"role": "user", "content": item["prompt"]}] for item in fixtures[:8]],
        SamplingParams(temperature=0, max_tokens=40, min_tokens=32, seed=0),
        # Match the served benchmark: Qwen4 fixtures switch reasoning off this way.
        chat_template_kwargs=fixtures[0].get("chat_template_kwargs") or {"reasoning_effort": "off"},
        use_tqdm=False,
    )
    sequences = []
    for request in requests:
        completion = request.outputs[0]
        routes = completion.routed_experts
        # The first generated token comes from prefill. Each later token comes
        # from a forward of the preceding token, so use at most len(output)-1.
        count = min(len(completion.token_ids) - 1, len(routes)) if routes is not None else 0
        if count >= 16 and routes.shape[1:] == (40, TOPK):
            sequences.append(routes[-count:].tolist())
    if len(sequences) < 4:
        raise RuntimeError(f"only {len(sequences)} usable decode sequences")
    tmp = args.routes.with_suffix(".tmp")
    tmp.write_text(json.dumps(sequences))
    load_routes(tmp)
    os.replace(tmp, args.routes)
    print(f"Sampled {len(sequences)} Qwen decode sequences, 40 layers each", flush=True)


def load_routes(path):
    if path is None:
        return None
    sequences = json.loads(path.read_text())
    if (
        len(sequences) < 4
        or any(len(sequence) < 16 for sequence in sequences)
        or any(len(row) != 40 for sequence in sequences for row in sequence)
        or any(
            len(layer) != TOPK or len(set(layer)) != TOPK
            or not all(isinstance(e, int) and 0 <= e < E for e in layer)
            for sequence in sequences for row in sequence for layer in row
        )
    ):
        raise ValueError(f"invalid Qwen routing sample: {path}")
    return sequences


def make_route_pool(torch, sequences, seed, ring, held_out):
    rng = random.Random(seed)
    if sequences:
        split = len(sequences) // 2
        sequences = sequences[split:] if held_out else sequences[:split]
    pool = {}
    for m in SIZES:
        sets = []
        for _ in range(8):
            copies = []
            for _ in range(ring):
                if sequences is None:
                    ids = [rng.sample(range(E), TOPK) for _ in range(m)]
                else:
                    layer = rng.randrange(40)
                    if m in SMALL:
                        sequence = rng.choice(sequences)
                        start = rng.randrange(len(sequence) - m + 1)
                        ids = [row[layer] for row in sequence[start:start + m]]
                    else:
                        ids = [rng.choice(rng.choice(sequences))[layer] for _ in range(m)]
                copies.append(ids)
            ids = torch.tensor(copies, dtype=torch.int32, device="cuda")
            weights = torch.randn((ring, m, TOPK), device="cuda").softmax(-1)
            sets.append((ids, weights))
        pool[m] = sets
    return pool


@contextmanager
def override(package, config):
    # The pinned override_config context manager lacks exception cleanup.
    saved = package.get_config()
    try:
        with package.override_config(config):
            yield
    finally:
        package._config = saved


@contextmanager
def route_mode(enabled):
    old = os.environ.get("FI_MOE_ROUTE")
    os.environ["FI_MOE_ROUTE"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("FI_MOE_ROUTE", None)
        else:
            os.environ["FI_MOE_ROUTE"] = old


class CandidateUnavailable(Exception):
    """Triton rejected the candidate before graph capture."""


class ExpertsBenchmark:
    def __init__(self, torch, deadline, sequences, seed):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG, FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

        self.torch = torch
        self.deadline = deadline
        self.package = importlib.import_module("vllm.model_executor.layers.fused_moe")
        self.fm = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
        torch.manual_seed(seed)
        options = {"dtype": torch.bfloat16, "device": "cuda"}
        self.activation = MoEActivation.SILU
        config = FusedMoEConfig(
            num_experts=E, num_local_experts=E, num_logical_experts=E,
            experts_per_token=TOPK, hidden_dim=H, intermediate_size=N,
            activation=self.activation, in_dtype=torch.bfloat16, device="cuda",
            routing_method=RoutingMethodType.TopK, moe_backend="triton",
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        )
        self.experts = TritonExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
        props = torch.cuda.get_device_properties(0)
        # Reuse each address only after >=3x L2 in logical singleton weight
        # traffic. This targets cold weights, but is not a DRAM counter.
        l2_bytes = props.L2_cache_size
        bytes_per_call = TOPK * 3 * H * N * 2
        self.ring = 1 + (3 * l2_bytes + bytes_per_call - 1) // bytes_per_call
        self.w1 = torch.empty((self.ring, *W1_SHAPE), **options).normal_(0, 0.02)
        self.w2 = torch.empty((self.ring, *W2_SHAPE), **options).normal_(0, 0.02)
        self.inputs = torch.randn((self.ring, max(SIZES), H), **options)
        self.screen = make_route_pool(torch, sequences, seed, self.ring, False)
        self.final = make_route_pool(torch, sequences, seed + 1, self.ring, True)
        self.buffers = {}
        for m in SIZES:
            work1, work2, output = self.experts.workspace_shapes(m, 2 * N, H, TOPK, E, E, None, self.activation)
            ids, weights = self.screen[m][0]
            self.buffers[m] = (
                (ids.clone(), weights.clone()),
                (torch.empty(work1, **options), torch.empty(work2, **options), torch.empty((self.ring, *output), **options)),
            )

    def run(self, x, layer, ids, weights, work):
        cache1, cache2, out = work
        self.experts.apply(
            out[layer], x, self.w1[layer], self.w2[layer], weights, ids, self.activation, E,
            None, None, None, cache1, cache2, None, False,
        )
        return out[layer]

    def capture(self, config, m, *, route=False):
        from triton.compiler.errors import CompilationError
        from triton.runtime import errors as runtime_errors

        # ptxas rejections surface as PTXASError on current Triton; treat them like
        # shared-memory overflows (skip the tile) instead of killing the stage.
        rejected = (CompilationError, *(getattr(runtime_errors, name) for name in
                                       ("OutOfResources", "PTXASError") if hasattr(runtime_errors, name)))

        remaining(self.deadline)
        torch = self.torch
        (ids, weights), work = self.buffers[m]

        def calls():
            for layer in range(self.ring):
                self.run(self.inputs[layer, :m], layer, ids[layer], weights[layer], work)

        with override(self.package, config), route_mode(route):
            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            try:
                with torch.cuda.stream(warmup):
                    calls()
            except rejected as error:
                # Surface asynchronous launch failures before skipping the
                # candidate. Errors after capture starts are always fatal.
                torch.cuda.synchronize()
                raise CandidateUnavailable(str(error)) from error
            torch.cuda.current_stream().wait_stream(warmup)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                calls()
        graph.replay()
        torch.cuda.synchronize()
        return graph

    def set_routes(self, m, routes):
        ids, weights = self.buffers[m][0]
        ids.copy_(routes[0])
        weights.copy_(routes[1])

    def paired(self, m, graphs, routes):
        """Time paired complete rounds, randomizing claimant order per round."""
        torch = self.torch
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        timings = [[] for _ in graphs]
        ratios = [[] for _ in graphs]
        order = list(range(len(graphs)))
        rng = random.Random(942 + m)
        for sample in routes:
            remaining(self.deadline)
            self.set_routes(m, sample)
            # Both copies precede the first timing event on this stream.
            rng.shuffle(order)
            times = [0.0] * len(graphs)
            for index in order:
                before.record()
                graphs[index].replay()
                after.record()
                after.synchronize()
                times[index] = before.elapsed_time(after) * 1000 / self.ring
            for i, values in enumerate(ratios):
                values.append(times[i] / times[0])
                timings[i].append(times[i])
        return ([statistics.median(values) for values in ratios],
                [statistics.median(values) for values in timings])

    def check_graph_parity(self, config, m, *, invariant=False):
        """Check the patched graph against stock at M and, for BI, each singleton."""
        torch = self.torch
        stock, patched = (self.capture(config, m, route=route) for route in (False, True))
        out = self.buffers[m][1][-1]
        singleton_work = tuple(buf.clone() for buf in self.buffers[1][1])
        same = self.final[m][0][0][:, :1, :].expand(-1, m, -1)
        overlap = (torch.arange(TOPK, device="cuda")[None, :] * 3
                   + torch.arange(m, device="cuda")[:, None]).to(torch.int32)
        cases = [*self.final[m][:2], (same, self.final[m][0][1]),
                 (overlap.expand(self.ring, -1, -1), self.final[m][1][1])]
        if m in SMALL:
            padded = self.final[m][2][0].clone()
            padded[:, -1] = -1  # Stock topkGating marks graph padding this way.
            cases.append((padded, self.final[m][2][1]))
        with override(self.package, config), route_mode(True):
            for case, (ids, weights) in enumerate(cases):
                remaining(self.deadline)
                permutation = {
                    1: torch.arange(m - 1, -1, -1, device="cuda"),
                    2: torch.randperm(m, device="cuda"),
                }.get(case)
                if permutation is not None:
                    ids, weights = ids[:, permutation], weights[:, permutation]
                self.set_routes(m, (ids, weights))
                stock.replay()
                expected = out.clone()
                patched.replay()
                if not torch.isfinite(out).all() or not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
                    return False
                if invariant:
                    for layer in (0, self.ring - 1):
                        for row in range(m):
                            remaining(self.deadline)
                            singleton = self.run(
                                self.inputs[layer, row:row + 1], layer, ids[layer, row:row + 1],
                                weights[layer, row:row + 1], singleton_work,
                            )
                            if not torch.equal(
                                out[layer, row:row + 1].view(torch.int16), singleton.view(torch.int16),
                            ):
                                return False
        return True


def screen_and_retime(bench, configs, base):
    screening = {}
    screening_us = {}
    pool = {}
    for m in SIZES:
        stock = bench.capture(None, m)
        screening[m] = {}
        screening_us[m] = {}
        index = configs.index(base[m])
        for i, cfg in enumerate(configs):
            if i == index:
                _, times = bench.paired(m, (stock,), bench.screen[m][:3])
                screening[m][i] = 1.0
                screening_us[m][i] = times[0]
                continue
            try:
                graph = bench.capture(cfg, m)
            except CandidateUnavailable as error:
                print(f"M={m} skip {cfg}: {error}", flush=True)
                continue
            ratios, times = bench.paired(m, (stock, graph), bench.screen[m][:3])
            screening[m][i] = ratios[1]
            screening_us[m][i] = times[1]
            del graph
        pool[m] = sorted(screening[m], key=screening[m].get)[:3]

    def score(by_m, index):
        weights = {1: 4, 4: 4}
        return sum(weights.get(m, 1) * by_m[m][index] for m in SMALL)

    common = set.intersection(*(set(screening[m]) for m in SMALL))
    bi_stock = configs.index(base[8])
    bi_pool = sorted(common, key=lambda i: (score(screening, i), i))[:4]
    if bi_stock not in bi_pool:
        bi_pool.append(bi_stock)
    retimed = {}
    final_us = {}
    for m in SIZES:
        index = configs.index(base[m])
        finalists = set(pool[m]) | (set(bi_pool) if m in SMALL else set())
        finalists = sorted(finalists - {index})
        graphs = [bench.capture(None, m), *(bench.capture(configs[i], m) for i in finalists)]
        ratios, times = bench.paired(m, graphs, bench.final[m])
        retimed[m] = dict(zip([index, *finalists], ratios))
        final_us[m] = dict(zip([index, *finalists], times))
        del graphs
        print(f"M={m} finalist ratios to stock: {retimed[m]}", flush=True)

    per_m = {}
    for m in SIZES:
        # Choose stock if the measured win does not clear the timing margin.
        ordered = sorted(retimed[m], key=lambda i: (retimed[m][i], i))
        per_m[m] = base[m]
        for i in ordered:
            if retimed[m][i] >= 0.99:
                break
            if bench.check_graph_parity(configs[i], m):
                per_m[m] = configs[i]
                break

    bi_candidates = []
    for i in sorted(bi_pool, key=lambda i: (score(retimed, i), i)):
        if (
            all(retimed[m][i] <= (1.01 if m in (1, 4) else 1.03) for m in SMALL)
            and score(retimed, i) < 0.99 * score(retimed, bi_stock)
        ):
            bi_candidates.append(i)
    bi_candidates.append(bi_stock)
    for i in bi_candidates:
        if all(bench.check_graph_parity(configs[i], m, invariant=True) for m in SMALL):
            return per_m, configs[i], {
                "screening_us": screening_us, "screening_ratios": screening,
                "final_us": final_us, "final_ratios": retimed,
            }
    raise RuntimeError("no candidate passed modular BF16 batch invariance, including stock M=8")


def validate_table(bench, path, table, base, replacements, bi):
    fm = bench.fm
    os.environ["VLLM_TUNED_CONFIG_FOLDER"] = str(path.parent)
    os.environ["FI_BI_M8"] = "1" if bi else "0"
    fm.get_moe_configs.cache_clear()
    try:
        loaded = fm.get_moe_configs(E, N, None, 0, 0)
        if not path.is_file() or loaded is None or list(loaded.items()) != list(table.items()):
            raise RuntimeError(f"wrong table loaded from {path}")
        for m in range(1, MAX_M + 1):
            if m % 256 == 0:
                remaining(bench.deadline)
            config = fm.try_get_optimal_moe_config(W1_SHAPE, W2_SHAPE, TOPK, None, m)
            if config != replacements.get(m, base[m]):
                raise RuntimeError(f"selector mismatch M={m}: {config}")
        for m in SMALL if bi else SIZES:
            if not bench.check_graph_parity(None, m, invariant=bi):
                raise RuntimeError(f"staged {path.parent.name} graph parity failed at M={m}")
    finally:
        os.environ.pop("VLLM_TUNED_CONFIG_FOLDER", None)
        os.environ.pop("FI_BI_M8", None)
        fm.get_moe_configs.cache_clear()


def worker(args, stage):
    deadline = time.monotonic() + args.budget_min * 60 - 8
    for name in ("VLLM_TUNED_CONFIG_FOLDER", "VLLM_BATCH_INVARIANT", "FI_BI_M8", "FI_MOE_ROUTE"):
        os.environ.pop(name, None)
    import torch
    import vllm
    from vllm.triton_utils import triton

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("tuning requires CUDA sm_120")
    props = torch.cuda.get_device_properties(0)
    if props.name != DEVICE:
        raise RuntimeError(f"expected {DEVICE}, found {props.name}")
    samples = load_routes(args.routes)
    source = "Qwen decode route IDs; mixed requests at M=16/32" if samples else "uniform top-8 without replacement"
    print(f"Tuning modular TritonExperts {W1_SHAPE} {W2_SHAPE} top-{TOPK}: {source}", flush=True)
    with torch.inference_mode():
        bench = ExpertsBenchmark(torch, deadline, samples, args.seed)
        fm = bench.fm
        filename = fm.get_config_file_name(E, N, None)
        if args.require_route_patch and "fi_route_bf16" not in fm._prepare_expert_assignment.__kwdefaults__:
            raise RuntimeError("FI_MOE_ROUTE patch is missing")
        if args.require_route_patch:
            ids = bench.buffers[1][0][0][0]
            with route_mode(True):
                assignment = fm._prepare_expert_assignment(
                    ids, {"BLOCK_SIZE_M": 16}, 1, TOPK, E, None, fi_route_bf16=True,
                )
            if assignment[0] is not None or assignment[2] is not None:
                raise RuntimeError("FI_MOE_ROUTE did not select implicit small-M assignment")
        shipped = fm.get_moe_configs(E, N, None, 0, 0)
        if shipped and max(shipped) > MAX_M:
            raise RuntimeError("unexpected shipped Triton keys beyond the validated selector range")
        base = [None]
        for m in range(1, MAX_M + 1):
            if m % 256 == 0:
                remaining(deadline)
            base.append(fm.try_get_optimal_moe_config(W1_SHAPE, W2_SHAPE, TOPK, None, m))
        configs = candidates([base[1], base[8], base[16], base[32]])
        per_m, bi, timings = screen_and_retime(bench, configs, base)
        for label, replacement in (
            ("per_m", per_m),
            ("bi", {m: bi for m in SMALL} | {m: per_m[m] for m in (16, 32)}),
        ):
            table = build_table(base, replacement)
            path = stage / label / filename
            path.parent.mkdir()
            path.write_text(json.dumps({"triton_version": triton.__version__, **table}, indent=2) + "\n")
            validate_table(bench, path, table, base, replacement, bi=label == "bi")

    report = {
        "backend": "TritonExperts", "gpu": props.name, "vllm": vllm.__version__,
        "filename": filename, "route_source": source, "real_sequences": len(samples or []),
        "synthetic_weights": True, "weight_ring_layers": bench.ring,
        "baseline_source": "shipped file" if shipped else "pinned BF16 heuristic",
        "tuned_sizes": SIZES, "preserved_through_m": MAX_M,
        "baseline": {m: base[m] for m in SIZES},
        "per_m": per_m, "bi": bi, "candidates": configs, "timings": timings,
        "improved_sizes": [m for m in SIZES if per_m[m] != base[m]],
        "bi_improved": bi != base[8],
        "staged_graph_parity": True,
    }
    (stage / "tune_moe_report.json").write_text(json.dumps(report, indent=2) + "\n")
    remaining(deadline)


def supervise(args):
    """Only the supervisor can publish the validated bundle, after successful exit."""
    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(f"choose a fresh config directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".moe_stage_", dir=output.parent))
    process = None

    def stop_worker():
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        process = subprocess.Popen(
            [sys.executable, __file__, *sys.argv[1:], "--worker-stage", str(stage)],
            start_new_session=True,
        )
        try:
            rc = process.wait(timeout=args.budget_min * 60)
        except subprocess.TimeoutExpired:
            print("MoE tuning exceeded hard deadline; no bundle published", flush=True)
            return 3
        if rc != 0:
            return rc if rc > 0 else 128 - rc
        stop_worker()
        process = None
        report = json.loads((stage / "tune_moe_report.json").read_text())
        for folder in ("per_m", "bi"):
            if not (stage / folder / report["filename"]).is_file():
                raise RuntimeError(f"missing validated {folder} file")
        if output.exists():
            raise FileExistsError(output)
        print(f"Publishing validated configs: {output}; per-M wins {report['improved_sizes']}; "
              f"BI improvement {report['bi_improved']}", flush=True)
        # Commit point. Reporting and every validation precede this rename.
        os.rename(stage, output)
        return 0
    finally:
        stop_worker()
        shutil.rmtree(stage, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/fi/moe_configs"))
    parser.add_argument("--budget-min", type=float, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--routes", type=Path, help="real route IDs, written by --sample-model")
    parser.add_argument("--sample-model", help="collect BF16 decode route IDs from this local checkpoint")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--require-route-patch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-stage", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dry_run:
        print(f"sm_120 BF16 TritonExperts W1={W1_SHAPE}, W2={W2_SHAPE}, top-{TOPK}, M={SIZES}; "
              f"{len(candidates([]))} search tiles plus stock")
        return 0
    if args.sample_model:
        if args.prompts is None or args.routes is None:
            parser.error("--sample-model requires --prompts and --routes")
        sample_routes(args)
        return 0
    if not 0.5 <= args.budget_min <= 25:
        parser.error("--budget-min must be between 0.5 and 25")
    if args.worker_stage is not None:
        worker(args, args.worker_stage)
        return 0
    return supervise(args)


if __name__ == "__main__":
    sys.exit(main())
