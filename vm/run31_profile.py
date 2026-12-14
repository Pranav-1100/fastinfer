#!/usr/bin/env python3
"""Capture, attribute and export run31 decode timelines (only the standard library)."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import re
import struct
import threading
import time
from typing import NamedTuple
import urllib.request

from prof_summary import csv_rows

CLASSES = (
    "moe_experts", "routing_topk", "dense_fp8_gdn", "dense_fp8_full_attention",
    "dense_fp8_shared_expert", "dense_fp8_unresolved", "gdn", "full_attention",
    "hc", "norms_elementwise", "lm_head", "sampler_rejection", "drafter",
    "memcpy", "ple", "other", "gpu_idle",
)
SCOPE = {"fi_lm_head": "lm_head", "fi_sampler": "sampler_rejection", "fi_drafter": "drafter"}
STEP = re.compile(r"fi_(prefill|target)\|(\d+)\|(\d+)\|(\d+)\|(\w+)(?:\|(\w+))?$")
HC_UP = re.compile(r"hc_(?:up_gate_mix|gate_mix_kernel)")
FP8 = re.compile(r"e4m3|e5m2|float8|fp8|scaled_mm")
# fi_wq_e4m3_kw*_t*: K30 skinny FP8 weight GEMM (engine/kernels/fi_wq_skinny.cu), replaces CUTLASS at M<=8.
GEMM = re.compile(r"gemm|gemv|matmul|xmma|nvjet|scaled_mm|fi_wq_")
PATTERNS = {
    "hc": r"hc_|hyper_connection|hyperconnection|grouped_gemma_rmsnorm",
    "ple": r"ple_|ngram_embed",
    "gdn": r"gdn|gated_delta|recurrent_gated|causal_conv1d|selective_state_update|"
           r"fi_replay|replay_verify|compact_prefix_conv|compact_conv|plan_pending|fused_recurrent",
    "full_attention": r"qsa|sparse_paged|indexer|paged_(?:mqa|gqa|attention)|"
                      r"flash_(?:attn|fwd)|fmha|reshape_and_cache|persistent_topk|sigmoid_gate_mul",
    "routing_topk": r"topkgating|grouped_topk|moe_align|fusedbuildexpertmaps|"
                    r"expandinputrows|expert[_]?map|router|permute.*moe|moe.*permute",
    "moe_experts": r"fused_moe|moefcgemm|moe_wna16|moe_sum|finalizemoerouting|"
                   r"marlin.*(?:moe|kernel)|b12x|blockscaled.*(?:expert|nvfp4)|"
                   r"(?:grouped|group_gemm).*(?:nvfp4|float_e2m1|float4|e2m1)|"
                   r"(?:float_e2m1|float4|e2m1).*(?:grouped|nvfp4)|"
                   # Router kernels match routing_topk first, so any other MoE/expert kernel (e.g. b12x
                   # CuTe DSL names) is an expert kernel rather than "other".
                   r"moe|expert",
    # DFlash helpers launched outside the fi_drafter scope (e.g. shortlist ring updates).
    "drafter": r"fi_dfl|dflash",
    "sampler_rejection": r"rejection|sampled|sample_kernel|gumbel|sampling|spec_decode",
    "norms_elementwise": r"norm|elementwise|silu|gelu|swiglu|residual|pointwise|"
                         r"triton_(?:poi|red)|vectorized|(?:^|_)cast|copy_kernel|"
                         r"gather|scatter|index_select|fill|memset",
}
PATTERNS = {key: re.compile(value) for key, value in PATTERNS.items()}


class Scope(NamedTuple):
    start: float
    end: float
    name: str


class Activity(NamedTuple):
    start: float
    end: float
    name: str
    category: str
    correlation: str
    grid: tuple
    copy_bytes: int | None
    scope: Scope | None = None
    graph: bool = False
    stream: str = ""


def is_scope(name):
    return name in SCOPE or STEP.fullmatch(name)


def post(port, path, data, timeout):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def workloads(name, root):
    """Use public fixtures and the concbench seed/sampling recipe."""
    from concbench import request_body, wave_seeds
    from fastbench import GREEDY

    if name == "best_combo":
        items = [json.loads(line) for line in (root / "prompts_smoke.jsonl").read_text().splitlines()]
        items = {item["id"]: item for item in items}
        return [[{
            **GREEDY, "model": "qwen4", "seed": 0, "max_tokens": 96, "ignore_eos": True,
            "messages": [{"role": "user", "content": items[key]["prompt"]}],
            "chat_template_kwargs": items[key].get("chat_template_kwargs", {}),
        }] for key in ("prose1", "chat1", "code1")]
    concurrency = int(name.rsplit("c", 1)[1])
    messages = json.loads((root / "fixtures/ninfer_jsonl.json").read_text())
    wave = []
    for seed in wave_seeds(concurrency):
        body = json.loads(request_body(
            "qwen4", {"messages": messages, "seed": seed}, 128, mode="wave", temperature=0,
        ))
        del body["stream_options"]
        body.update(stream=False, ignore_eos=True, return_token_ids=False)
        wave.append(body)
    return [wave] * 3


@contextmanager
def capture(port, prefix, timeout):
    if prefix:
        post(port, "/start_profile", {"profile_prefix": prefix}, timeout())
    try:
        yield
    finally:
        if prefix:
            post(port, "/stop_profile", {}, timeout(cleanup=True))


def stimulate(port, arms, root, prefix, seconds):
    end = time.monotonic() + seconds

    def timeout(cleanup=False):
        remain = end - time.monotonic()
        if remain < 25 and not cleanup:
            raise TimeoutError("profile workload reached its deadline")
        return max(1, min(85, remain if cleanup else remain - 23))

    batches = [(arm, index, bodies) for arm in arms for index, bodies in enumerate(workloads(arm, root))]
    with capture(port, prefix, timeout):
        for arm, batch_index, bodies in batches:
            barrier = threading.Barrier(len(bodies))
            wait = timeout()

            def generate(body):
                barrier.wait(timeout=min(10, wait))
                result = json.loads(post(port, "/v1/chat/completions", body, wait))
                if result.get("error") or result["usage"]["completion_tokens"] != body["max_tokens"]:
                    raise ValueError(f"{arm}: incomplete profile request")

            with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
                requests = [dict(body, request_id=f"r31_{arm}_{batch_index}-{i}") for i, body in enumerate(bodies)]
                list(pool.map(generate, requests))
            print(f"RUN31 CAPTURE {arm} completed C={len(bodies)} tokens={bodies[0]['max_tokens']}", flush=True)


def torch_data(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    scopes, launches, activities = defaultdict(list), defaultdict(list), []
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        name, cat = event["name"], event.get("cat", "")
        ts, end = event["ts"], event["ts"] + event["dur"]
        thread = str(event["pid"]), str(event["tid"])
        corr = str(args.get("correlation", ""))
        if is_scope(name) and cat in ("user_annotation", "cpu_op"):
            scopes[thread].append(Scope(ts, end, name))
        elif cat in ("cuda_runtime", "cuda_driver") and corr and corr != "0":
            launches[thread].append((ts, corr, name))
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            node = args.get("graph node id") or args.get("graphNodeId")
            activities.append(Activity(ts, end, name, cat, corr, tuple(args.get("grid", ())),
                                       args.get("bytes"), graph=bool(node), stream=str(args.get("stream", ""))))
    return scopes, launches, activities


def nsys_data(prefix):
    scopes, launches, activities = defaultdict(list), defaultdict(list), []
    for row in csv_rows(prefix, "nvtx_pushpop_trace"):
        name = row["name"].rsplit(":", 1)[-1].strip()
        if is_scope(name):
            scopes[row["pid"], row["tid"]].append(Scope(int(row["start"]) / 1000, int(row["end"]) / 1000, name))
    for row in csv_rows(prefix, "cuda_api_trace"):
        launches[row["pid"], row["tid"]].append((int(row["start"]) / 1000, row["corrid"], row["name"]))
    for row in csv_rows(prefix, "cuda_gpu_trace"):
        start = int(row["start"])
        cat = "kernel" if row["grdx"] else ("gpu_memcpy" if "memcpy" in row["name"].lower() else "gpu_memset")
        grid = tuple(int(row[f"grd{axis}"]) for axis in "xyz") if cat == "kernel" else ()
        activities.append(Activity(start / 1000, (start + int(row["duration"])) / 1000,
                                   row["name"], cat, row["corrid"], grid, None, stream=row["strm"]))
    return scopes, launches, activities


def project(scopes, launches, activities):
    """Project nested CPU scopes by launch correlation, including graph nodes."""
    by_corr = {}
    for thread, api in launches.items():
        ranges = sorted(scopes.get(thread, ()))
        active = []
        index = 0
        for start, corr, name in sorted(api):
            while index < len(ranges) and ranges[index].start <= start:
                active.append(ranges[index])
                index += 1
            active = [scope for scope in active if start < scope.end]
            scope = min(active, key=lambda s: s.end - s.start, default=None)
            is_graph = "graphlaunch" in name.lower()
            # Nsight can show both a runtime and an enclosing driver API.
            previous = by_corr.get(corr, (None, False))
            if scope or is_graph:
                by_corr[corr] = scope or previous[0], is_graph or previous[1]
    result = []
    first_gpu = {}
    for event in activities:
        scope, graph = by_corr.get(event.correlation, (None, False))
        event = event._replace(scope=scope, graph=graph or event.graph)
        result.append(event)
        if scope and event.category == "kernel" and STEP.fullmatch(scope.name):
            first_gpu[scope] = min(event.start, first_gpu.get(scope, event.start))
    markers = sorted((first_gpu.get(scope), scope) for ranges in scopes.values() for scope in ranges
                     if STEP.fullmatch(scope.name) and scope in first_gpu)
    missing = [scope.name for ranges in scopes.values() for scope in ranges
               if STEP.fullmatch(scope.name) and scope not in first_gpu]
    if missing:
        raise ValueError(f"{len(missing)} target boundaries lack correlated GPU kernels, e.g. {missing[:3]}")
    return sorted(result, key=lambda a: a.start), markers


def classify(events, target, layer_types):
    target_names = [e.name.lower() if e.scope == target and e.category == "kernel" else "" for e in events]
    hc_ends = [i for i, name in enumerate(target_names) if HC_UP.search(name)]
    # Qwen4 has one attention and one MLP mixer per layer, then a final mixer.
    if len(hc_ends) not in (2 * len(layer_types), 2 * len(layer_types) + 1):
        hc_ends = []
    # The BF16 router GEMM commonly has a generic name. Require its immediate
    # successor in the target stream to be the router's specialized top-k.
    router_gemms = set()
    previous = {}
    for i, (event, name) in enumerate(zip(events, target_names)):
        if not name:
            continue
        stream = event.stream
        j = previous.get(stream)
        if "topkgating" in name and stream and j is not None:
            candidate = target_names[j]
            if GEMM.search(candidate) and not FP8.search(candidate) and not PATTERNS["moe_experts"].search(candidate):
                router_gemms.add(j)
        previous[stream] = i
    # At larger M (C>=8 verify rows) SM120 HC falls back from the fused CuTe/Triton mixers to plain BF16
    # GEMMs for input_mix_weight_down/up. A non-FP8 GEMM between an HC kernel and the closing HC up/gate
    # mixer in the target stream belongs to HC, not "other".
    mixer_gemms = set()
    in_mixer = False
    for i, name in enumerate(target_names):
        if not name:
            continue
        if HC_UP.search(name):
            in_mixer = False
        elif PATTERNS["hc"].search(name):
            in_mixer = True
        elif in_mixer and GEMM.search(name) and not FP8.search(name) and i not in router_gemms:
            mixer_gemms.add(i)
        elif in_mixer and not PATTERNS["norms_elementwise"].search(name):
            in_mixer = False
    for i, event in enumerate(events):
        name = event.name.lower()
        scope = event.scope.name if event.scope else ""
        if event.category == "gpu_memcpy":
            yield "memcpy"
        elif scope in SCOPE:
            yield SCOPE[scope]
        else:
            bucket = next((label for label, pattern in PATTERNS.items() if pattern.search(name)), None)
            if i in router_gemms:
                yield "routing_topk"
            elif i in mixer_gemms and bucket is None:
                yield "hc"
            elif event.scope == target and FP8.search(name) and GEMM.search(name) and bucket not in (
                "moe_experts", "hc", "gdn", "full_attention", "routing_topk",
            ):
                segment = bisect_left(hc_ends, i) - 1 if hc_ends else -1
                if segment < 0 or segment >= 2 * len(layer_types):
                    yield "dense_fp8_unresolved"
                elif segment % 2:
                    yield "dense_fp8_shared_expert"
                else:
                    kind = layer_types[segment // 2]
                    yield "dense_fp8_gdn" if kind == "linear_attention" else "dense_fp8_full_attention"
            elif "topk" in name and bucket is None and event.scope == target:
                # QSA's FlashInfer top-k and router top-k can share generic names.
                segment = bisect_left(hc_ends, i) - 1 if hc_ends else -1
                yield {0: "full_attention", 1: "routing_topk"}[segment % 2] if segment >= 0 else "other"
            else:
                yield bucket or "other"


def time_step(events, target, start, stop, layer_types, kernels):
    active = Counter()
    edges = defaultdict(Counter)
    graph_time = phase_time = 0.0
    gpu_by_phase = Counter()
    graph_by_phase = Counter()
    graph_kernels = kernel_count = 0
    copy_bytes = 0
    for event, label in zip(events, classify(events, target, layer_types)):
        lo, hi = max(start, event.start), min(stop, event.end)
        if hi <= lo:
            continue
        duration = hi - lo
        edges[lo][label] += 1
        edges[hi][label] -= 1
        if event.category == "gpu_memcpy" and event.copy_bytes is not None:
            copy_bytes += int(event.copy_bytes)
        if event.category == "kernel":
            key = label, event.name
            row = kernels[key]
            row["calls"] += start <= event.start < stop
            row["total_us"] += duration
            kernel_count += 1
            graph_kernels += event.graph
            graph_time += duration if event.graph else 0
            phase_time += duration if event.scope else 0
            phase = "target" if event.scope == target else SCOPE.get(event.scope.name if event.scope else "")
            if phase:
                gpu_by_phase[phase] += duration
                if event.graph:
                    graph_by_phase[phase] += duration
    idle = 0.0
    exclusive = Counter()
    last = start
    for timestamp, delta in sorted(edges.items()):
        count = active.total()
        if count:
            for label, n in active.items():
                exclusive[label] += (timestamp - last) * n / count
        else:
            idle += timestamp - last
        active.update(delta)
        active += Counter()  # Remove zeros without dropping negative entries from the delta.
        last = timestamp
    exclusive["gpu_idle"] = idle + stop - last
    return {
        "elapsed_us": stop - start, "classes_us": dict(exclusive), "graph_kernel_us": graph_time,
        "phase_correlated_kernel_us": phase_time, "graph_kernels": graph_kernels,
        "kernels": kernel_count, "known_copy_bytes": copy_bytes,
        "kernel_us_by_phase": dict(gpu_by_phase), "graph_us_by_phase": dict(graph_by_phase),
    }


def summarize(data, concurrency, layer_types, arm=None):
    events, markers = project(*data)
    starts = [e.start for e in events]
    rows = []
    kernels = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    first = 0
    excluded = Counter()
    for (start, scope), (stop, next_scope) in zip(markers, markers[1:]):
        phase, reqs, count, padded, graph, wave = STEP.fullmatch(scope.name).groups()
        next_phase, next_reqs, _, _, _, next_wave = STEP.fullmatch(next_scope.name).groups()
        if wave != next_wave or arm and (not wave or wave.rsplit("_", 1)[0] != arm):
            excluded["different_workload"] += 1
            continue
        if phase != "target" or next_phase != "target" or reqs != next_reqs or int(reqs) != concurrency:
            excluded["prefill_boundary_or_other_batch"] += 1
            continue
        if stop <= start:
            raise ValueError("non-positive interval between correlated target steps")
        while first < len(events) and events[first].end <= start:
            first += 1
        step_events = events[first:bisect_left(starts, stop)]
        row = time_step(step_events, scope, start, stop, layer_types, kernels)
        rows.append(dict(row, verify_rows=int(count), padded_rows=int(padded), target_graph_mode=graph, wave=wave))
    if not rows:
        raise ValueError(f"no consecutive decode target steps with exactly C={concurrency}")
    n = len(rows)
    elapsed = sum(row["elapsed_us"] for row in rows)
    class_totals = Counter()
    gpu_by_phase, graph_by_phase = Counter(), Counter()
    for row in rows:
        class_totals.update(row["classes_us"])
        gpu_by_phase.update(row["kernel_us_by_phase"])
        graph_by_phase.update(row["graph_us_by_phase"])
    kernel_sum = sum(row["total_us"] for row in kernels.values())
    if not kernel_sum or not class_totals["drafter"] or not class_totals["lm_head"]:
        raise ValueError("missing per-kernel GPU, drafter or target-head attribution")
    if any(r["target_graph_mode"] == "FULL" and not r["graph_us_by_phase"].get("target") for r in rows):
        raise ValueError("FULL replay selected but target graph kernels were not attributed in the trace")
    expected = (*LINEAR, "moe_experts", "routing_topk", "gdn", "full_attention", "hc", "sampler_rejection")
    missing = [label for label in expected if not class_totals[label]]
    return {
        "concurrency": concurrency, "steps": n, "step_us": elapsed / n, "decode_steps": rows,
        "excluded_pairs": dict(excluded), "missing_expected_classes": missing,
        "classes": {kind: {"us_per_step": class_totals[kind] / n, "pct": 100 * class_totals[kind] / elapsed}
                    for kind in CLASSES},
        "graph": {
            "target_step_mode_counts": dict(Counter(row["target_graph_mode"] for row in rows)),
            "steps_with_traced_graph_kernels": sum(row["graph_kernels"] > 0 for row in rows),
            "pct_kernel_time": 100 * sum(row["graph_kernel_us"] for row in rows) / kernel_sum,
            "pct_kernel_time_by_phase": {phase: 100 * graph_by_phase[phase] / duration
                                         for phase, duration in gpu_by_phase.items()},
            "phase_correlated_pct_kernel_time": 100 * sum(row["phase_correlated_kernel_us"] for row in rows) / kernel_sum,
        },
        "kernels": [dict(row, name=name, category=kind, us_per_step=row["total_us"] / n,
                         pct_kernel_time=100 * row["total_us"] / kernel_sum)
                    for (kind, name), row in sorted(kernels.items(), key=lambda pair: -pair[1]["total_us"])],
    }


def checkpoint_tensors(root):
    """Read safetensors headers only, checking the indexed shard inventory."""
    index = root / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"] if index.is_file() else {}
    shards = sorted(set(weights.values())) if weights else [p.name for p in sorted(root.glob("*.safetensors"))]
    tensors = {}
    for shard in shards:
        with (root / shard).open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 64 * 1024**2:
                raise ValueError(f"unexpected safetensors header size in {shard}")
            header = json.loads(stream.read(length))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if name in tensors or weights and weights.get(name) != shard:
                raise ValueError(f"checkpoint index/header mismatch for {name}")
            lo, hi = entry["data_offsets"]
            tensors[name] = (entry["dtype"], hi - lo, entry["shape"])
    if not tensors or weights and set(tensors) != set(weights):
        raise ValueError(f"incomplete checkpoint inventory at {root}")
    return tensors


LINEAR = {
    "dense_fp8_gdn": re.compile(r"\.linear_attn\.(?:in_proj_(?:qkvz|qkv|z)|out_proj)\.weight$"),
    "dense_fp8_full_attention": re.compile(r"\.self_attn\.(?:qkv_proj|[qkvo]_proj)\.weight$"),
    "dense_fp8_shared_expert": re.compile(r"\.shared_expert\.(?:gate_up_proj|gate_proj|up_proj|down_proj)\.weight$"),
}
EXPERT = re.compile(r"\.layers\.(\d+)\.mlp\.experts\.(?:routed_experts\.)?(?:(\d+)\.)?(.*)")
PROJ = re.compile(r"(gate_up|gate|up|down)_proj\.")
DRAFT_FP8 = re.compile(r"(?:^|\.)(?:fc|qkv_proj|[qkvo]_proj|gate_up_proj|gate_proj|up_proj|down_proj)\.weight$")
IGNORED = re.compile(r"(?:^|\.)(?:mtp|visual|vision_tower|vision_model)(?:\.|$)")


def fp8_weight(entry, keep_rows=None):
    dtype, size, shape = entry
    if len(shape) != 2 or not dtype.startswith(("F8", "BF16", "F16", "F32")):
        raise ValueError(f"unsupported online FP8 source: {entry}")
    rows, cols = shape
    if keep_rows:
        rows = min(rows, keep_rows)
    return rows * (cols + 4)  # FP8 weights and FP32 per-output-channel scales.


def target_inventory(tensors, config):
    model = config.get("text_config", config)
    layer_types = model["layer_types"]
    num_experts = model["num_experts"]
    expert_bytes, projection_names = defaultdict(Counter), defaultdict(set)
    static = Counter()
    target_head = None
    for name, entry in tensors.items():
        if IGNORED.search(name) or "ngram_embedding" in name:
            continue
        dtype, size, shape = entry
        if match := EXPERT.search(name):
            layer, expert, field = match.groups()
            layer = int(layer)
            if proj := PROJ.match(field):
                if re.search(r"\.weight(?:_packed)?$", field):
                    projection_names[layer].add(proj[1])
            if expert is not None:
                expert_bytes[layer][int(expert)] += size
            elif shape and shape[0] == num_experts:
                if size % num_experts:
                    raise ValueError(f"invalid packed expert tensor {name}")
                expert_bytes[layer].update(dict.fromkeys(range(num_experts), size // num_experts))
            else:
                # A non-expert-indexed scale is shared by all experts in a layer.
                static["moe_experts"] += size
            continue
        if name.endswith("lm_head.weight"):
            static["lm_head"] = fp8_weight(entry)
            target_head = entry
            continue
        if name.endswith("embed_tokens.weight"):
            if target_head is None and model.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
                target_head = entry
            continue
        dense = next((key for key, pattern in LINEAR.items() if pattern.search(name)), None)
        if dense:
            static[dense] += fp8_weight(entry)
        elif ".linear_attn." in name:
            static["gdn"] += size
        elif ".self_attn." in name:
            static["full_attention"] += size
        elif "_hyper_connection." in name or ".hyper_connection_mixer." in name:
            static["hc"] += size
        elif re.search(r"\.mlp\.(?:gate|shared_expert_gate)\.", name):
            static["routing_topk"] += size
        elif ".ple." in name:
            static["ple"] += size
        elif "norm" in name and name.endswith(".weight"):
            static["norms_elementwise"] += size
    if target_head is None:
        raise ValueError("cannot identify target lm_head or tied embedding")
    static["lm_head"] = fp8_weight(target_head)
    if set(expert_bytes) != set(range(len(layer_types))) or any(
        set(layer) != set(range(num_experts)) for layer in expert_bytes.values()
    ) or any("down" not in projection_names[layer] or not (
        "gate_up" in projection_names[layer] or {"gate", "up"} <= projection_names[layer]
    ) for layer in expert_bytes):
        raise ValueError("checkpoint inventory does not cover gate/up/down weights for every routed layer and expert")
    if not all(static[kind] for kind in (*LINEAR, "hc", "routing_topk")):
        raise ValueError("missing dense FP8, router, or HC weights in checkpoint inventory")
    return static, expert_bytes, target_head


def draft_weight_bytes(tensors, target_head, combo, vocab_rows):
    weights = 0
    head = target_head
    for name, entry in tensors.items():
        if IGNORED.search(name) or "embed_tokens" in name:
            continue
        if name.endswith("lm_head.weight"):
            head = entry
        elif combo and DRAFT_FP8.search(name):
            weights += fp8_weight(entry)
        else:
            weights += entry[1]
    if weights == 0:
        raise ValueError("no drafter body weights in checkpoint")
    return weights + fp8_weight(head, vocab_rows if combo else None)


def roofline(result, tensors, config, draft, routes, bw, combo, vocab_rows, arm=None):
    static, expert_bytes, head = target_inventory(tensors, config)
    static["drafter"] = draft_weight_bytes(draft, head, combo, vocab_rows)
    model = config.get("text_config", config)
    reqs = result["concurrency"]
    observed = defaultdict(list)
    count_totals = Counter()
    for record in routes:
        if record["requests"] != reqs or arm and record["wave"].rsplit("_", 1)[0] != arm:
            continue
        ids_by_layer = record["active_ids"]
        if (record["experts"] != model["num_experts"] or len(ids_by_layer) != len(expert_bytes)
                or any(not ids or len(ids) != len(set(ids)) for ids in ids_by_layer)):
            raise ValueError("invalid observed routed-expert IDs")
        byte_count = sum(expert_bytes[layer][idx] for layer, ids in enumerate(ids_by_layer) for idx in ids)
        observed[record["rows"], record["padded_rows"]].append(byte_count)
        count_totals.update({layer: len(ids) for layer, ids in enumerate(ids_by_layer)})
    n_routes = sum(map(len, observed.values()))
    matched = [observed[(r["verify_rows"], r["padded_rows"])] for r in result["decode_steps"]
               if (r["verify_rows"], r["padded_rows"]) in observed]
    if n_routes:
        # A repeat can have a different adaptive width histogram. Use the
        # observed same-C mean for widths absent from the diagnostic.
        overall_mean = sum(sum(samples) for samples in observed.values()) / n_routes
        fallback = result["steps"] - len(matched)
        static["moe_experts"] += (sum(sum(s) / len(s) for s in matched) + fallback * overall_mean) / result["steps"]
    else:
        del static["moe_experts"]
    # One recurrent state load and store per request and linear layer.
    state_dims = ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
    if all(model.get(key) for key in state_dims):
        heads, kd, vd = (model[key] for key in state_dims)
        static["gdn"] += 2 * reqs * model["layer_types"].count("linear_attention") * heads * kd * vd * (2 if combo else 4)
    # FP8 QSA cache writes for new rows. Sparse KV/indexer reads need actual
    # selected slots and L2 reuse and are not estimated from context length.
    kv_heads = model.get("num_key_value_heads")
    head_dim = model.get("head_dim")
    if kv_heads and head_dim:
        mean_rows = sum(r["verify_rows"] for r in result["decode_steps"]) / result["steps"]
        static["full_attention"] += model["layer_types"].count("indexed_attention") * mean_rows * 2 * kv_heads * head_dim
    copy_bytes = sum(row["known_copy_bytes"] for row in result["decode_steps"]) / result["steps"]
    classes = {}
    for key, actual in result["classes"].items():
        amount = static.get(key)
        floor = amount / bw / 1000 if amount else None  # GB/s to bytes/µs.
        classes[key] = {"bytes_per_step": amount, "ideal_us": floor,
                        "achieved_pct": 100 * floor / actual["us_per_step"] if floor and actual["us_per_step"] else None}
    total = sum(static.values())
    return {
        "bandwidth_GBps": bw, "scope": "modeled logical traffic; weights once per step or unique expert",
        "classes": classes, "measured_copy_payload_bytes_per_step": copy_bytes or None,
        "modeled_bytes_per_step": total, "modeled_ideal_us": total / bw / 1000,
        "route_observation_steps": n_routes, "profile_steps_with_matching_route_shape": len(matched),
        "route_fallback_steps": result["steps"] - len(matched) if n_routes else None,
        "active_experts_per_layer_mean": [count_totals[layer] / n_routes for layer in sorted(count_totals)],
        "observed_shapes": {f"{rows}/{padded}": len(values) for (rows, padded), values in sorted(observed.items())},
        "omissions": [
            "Unmodeled activation, sampling, indexing and sparse KV-read traffic, host PLE table and cache reuse.",
            "Drafter includes one copy of its resident body/head weights; fused context-KV repacking and repeated reads omitted.",
            "Memcpy payloads are reported separately; PCIe copies use a different roof.",
            "Modeled percentages use exclusive GPU class time and are not hardware DRAM counters.",
        ],
    }


def export(path, arm, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = [
        f"# Run31 {arm}", "",
        "Complete decode steps run from the first target GPU kernel to the first target GPU kernel of the next "
        "full-concurrency decode step. Cross-prefill and single-step tail intervals are excluded.", "",
        "Class times partition elapsed time by splitting overlap across active GPU operations. The idle row is "
        "time with no traced GPU operation on any stream, including launch/scheduling delays and waits.", "",
    ]
    for source, capture_result in result["captures"].items():
        lines += [f"## {source}", ""]
        if "error" in capture_result:
            lines.extend([capture_result["error"], ""])
            continue
        graph = capture_result["graph"]
        lines += [
            f"{capture_result['steps']} steps, {capture_result['step_us']:.2f} µs/step. "
            f"Target graph modes {graph['target_step_mode_counts']}. "
            f"Graph nodes account for {graph['pct_kernel_time']:.2f}% of summed kernel time.", "",
            f"Graph coverage by phase {graph['pct_kernel_time_by_phase']}. "
            f"Expected classes with no attribution {capture_result['missing_expected_classes']}.", "",
            "| Class | µs/step | Step % | Modeled bytes/step | HBM floor µs/step | Modeled % of roof |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        model = capture_result.get("roofline", {})
        for label, row in capture_result["classes"].items():
            modeled = model.get("classes", {}).get(label, {})
            values = [f"{modeled[key]:,.2f}" if modeled.get(key) is not None else "—"
                      for key in ("bytes_per_step", "ideal_us", "achieved_pct")]
            lines.append(f"| {label} | {row['us_per_step']:.2f} | {row['pct']:.2f} | " + " | ".join(values) + " |")
        if "error" in model:
            lines += ["", f"Roofline unavailable. {model['error']}"]
        elif model:
            lines += ["", f"Modeled classes sum to {model['modeled_ideal_us']:.2f} µs/step at "
                      f"{model['bandwidth_GBps']:.0f} GB/s. Route shapes cover "
                      f"{model['profile_steps_with_matching_route_shape']}/{capture_result['steps']} trace steps. "
                      "Unmatched shapes use the mean of observations at the same concurrency."]
            lines += ["", *[f"- {item}" for item in model["omissions"]]]
        lines += ["", "| Kernel | Class | Calls | Total µs | µs/step | Kernel time % |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for k in capture_result["kernels"]:
            name = k["name"].replace("|", "\\|").replace("\n", " ").replace("`", "'")
            lines.append(f"| `{name}` | {k['category']} | {k['calls']} | {k['total_us']:.2f} | "
                         f"{k['us_per_step']:.2f} | {k['pct_kernel_time']:.2f} |")
        lines.append("")
    path.with_suffix(".md").write_text("\n".join(lines))


def report(args):
    config = json.loads((args.target / "config.json").read_text())
    layers = config.get("text_config", config)["layer_types"]
    if not layers or set(layers) != {"linear_attention", "indexed_attention"}:
        raise ValueError(f"unexpected Qwen4 layer types {set(layers)}")
    inputs = []
    if args.torch:
        inputs.append(("torch", args.torch, torch_data))
    if args.nsys:
        inputs.append(("nsys", args.nsys, nsys_data))
    result = {"arm": args.arm, "captures": {}, "errors": {}}
    if args.out.exists():
        result = json.loads(args.out.read_text())
    for source, path, reader in inputs:
        item = {"trace": str(path)}
        result["captures"][source] = item
        try:
            item.update(summarize(reader(path), args.concurrency, layers, args.arm))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            item["error"] = str(exc)
    if not result["captures"]:
        result["errors"]["capture"] = "No trace was available"
    if args.routes or args.update_roofline:
        try:
            if args.routes is None:
                raise ValueError("routed-expert diagnostic unavailable")
            from huggingface_hub import snapshot_download

            draft = Path(snapshot_download(args.draft_repo, revision=args.draft_revision, local_files_only=True))
            target_weights, draft_weights = checkpoint_tensors(args.target), checkpoint_tensors(draft)
            routes = [json.loads(line) for line in args.routes.read_text().splitlines()]
            if not routes or not args.bandwidth or args.bandwidth <= 0:
                raise ValueError("routed-expert observations or measured DRAM bandwidth unavailable")
            vocab_rows = None
            if args.arm == "best_combo":
                startup = (args.out.parent / "run31_best_combo.torch.server.log").read_text()
                shortlist = re.search(r"FI_DFL_VOCAB active:[^\n]*padded=(\d+)", startup)
                if shortlist is None:
                    raise ValueError("FP8 draft head shortlist allocation missing from startup log")
                vocab_rows = int(shortlist[1])
            for item in result["captures"].values():
                if "error" not in item:
                    item["roofline"] = roofline(item, target_weights, config, draft_weights, routes,
                                               args.bandwidth, args.arm == "best_combo", vocab_rows, args.arm)
        except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
            for item in result["captures"].values():
                if "error" not in item and "roofline" not in item:
                    item["roofline"] = {"error": str(exc)}
    export(args.out, args.arm, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_cmd = commands.add_parser("capture")
    capture_cmd.add_argument("--port", type=int, required=True)
    capture_cmd.add_argument("--root", type=Path, required=True)
    capture_cmd.add_argument("--arms", nargs="+", required=True)
    capture_cmd.add_argument("--prefix")
    capture_cmd.add_argument("--seconds", type=float, required=True)
    summary = commands.add_parser("report")
    summary.add_argument("--arm", required=True)
    summary.add_argument("--concurrency", type=int, required=True)
    summary.add_argument("--root", type=Path, required=True)
    summary.add_argument("--target", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("--torch", type=Path)
    summary.add_argument("--nsys", type=Path)
    summary.add_argument("--routes", type=Path)
    summary.add_argument("--update-roofline", action="store_true")
    summary.add_argument("--draft-repo")
    summary.add_argument("--draft-revision")
    summary.add_argument("--bandwidth", type=float)
    args = parser.parse_args()
    if args.command == "capture":
        stimulate(args.port, args.arms, args.root, args.prefix, args.seconds)
    else:
        report(args)


if __name__ == "__main__":
    main()
