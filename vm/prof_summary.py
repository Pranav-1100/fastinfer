#!/usr/bin/env python3
"""Summarize one run16 arm's two-prompt Nsight CSVs or Torch Chrome trace."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import mean
from typing import NamedTuple


PROMPTS = ("chat1", "prose1")
PHASES = {"fi_prefill", "fi_target", "fi_lm_head", "fi_drafter"}
KERNEL_CLASSES = {
    "moe_route": re.compile(
        r"topkgating|expandinputrows|finalizemoerouting|fusedbuildexpertmaps|moe_align|"
        r"fi_moe_router_gemm|moe_sum"
    ),
    "moe_experts": re.compile(r"fused_moe_kernel|fused_moe::run_global|moefcgemm"),
    "gdn": re.compile(r"gdn|gated_delta|causal_conv1d|selective_state_update"),
    "attention": re.compile(r"qsa|attention|paged_(?:mqa|gqa)|flash_(?:attn|fwd)|fmha|reshape_and_cache"),
    "gemv_dense": re.compile(r"gem[mv]|matmul|nvjet|(?:cutlass|cublas).*mma"),
}
BUCKETS = (*KERNEL_CLASSES, "lm_head", "drafter", "other")


class Range(NamedTuple):
    start: int
    end: int
    name: str


class Activity(NamedTuple):
    start: int
    end: int
    bucket: str


def kernel_bucket(name, phase):
    if phase in ("fi_lm_head", "fi_drafter"):
        return phase.removeprefix("fi_")
    if phase == "fi_target":
        name = name.lower()
        for bucket, pattern in KERNEL_CLASSES.items():
            if pattern.search(name):
                return bucket
    return "other"


def project(ranges, launches, gpu):
    """Use the launch's CPU thread and correlation ID to label GPU activity."""
    ranges = {thread: sorted(events) for thread, events in ranges.items()}
    starts = {thread: [event.start for event in events] for thread, events in ranges.items()}
    by_correlation = {}
    for thread, start, correlation in launches:
        if thread not in starts:
            continue
        i = bisect_right(starts[thread], start) - 1
        if i >= 0 and start < ranges[thread][i].end:
            by_correlation[correlation] = ranges[thread][i]

    first_kernel = {}
    activities = []
    for start, end, correlation, name, is_kernel in gpu:
        scope = by_correlation.get(correlation) if correlation else None
        phase = scope.name if scope else None
        if is_kernel and phase in ("fi_target", "fi_prefill"):
            first_kernel[scope] = min(start, first_kernel.get(scope, start))
        bucket = kernel_bucket(name, phase) if is_kernel else "other"
        activities.append(Activity(start, end, bucket))

    # A missing replay correlation would merge two rounds and inflate idle.
    for events in ranges.values():
        for scope in events:
            if scope.name in ("fi_target", "fi_prefill") and scope not in first_kernel:
                raise ValueError(f"no GPU kernels correlated with {scope.name} at {scope.start} ns")
    return sorted(activities), sorted((ts, event.name) for event, ts in first_kernel.items())


def csv_rows(prefix, report):
    with Path(f"{prefix}_{report}.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        for row in rows:
            yield {key.lower().split(" (", 1)[0]: value for key, value in row.items()}


def nsys_trace(prefix):
    ranges = defaultdict(list)
    for row in csv_rows(prefix, "nvtx_pushpop_trace"):
        # The default NVTX domain may appear before the range name.
        name = row["name"].rsplit(":", 1)[-1].strip()
        if name in PHASES:
            ranges[row["pid"], row["tid"]].append(Range(int(row["start"]), int(row["end"]), name))
    # Only the engine process owns these ranges and runs GPU work in run16.
    launches = (
        ((row["pid"], row["tid"]), int(row["start"]), row["corrid"])
        for row in csv_rows(prefix, "cuda_api_trace")
    )
    gpu = []
    previous_kernel = {}
    for row in csv_rows(prefix, "cuda_gpu_trace"):
        start = int(row["start"])
        correlation, name = row["corrid"], row["name"]
        is_kernel = bool(row["grdx"])
        if is_kernel:
            stream = row["device"], row["ctx"], row["strm"], correlation
            previous = previous_kernel.get(stream)
            if "topkgating" in name.lower() and previous is not None:
                old = gpu[previous]
                if KERNEL_CLASSES["gemv_dense"].search(old[3].lower()):
                    gpu[previous] = (*old[:3], "fi_moe_router_gemm", True)
            previous_kernel[stream] = len(gpu)
        gpu.append((start, start + int(row["duration"]), correlation, name, is_kernel))
    return project(ranges, launches, gpu)


def torch_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    ranges = defaultdict(list)
    launches, gpu = [], []
    for event in events:
        if event.get("ph") != "X":
            continue
        start = round(event["ts"] * 1000)  # Chrome trace timestamps are in µs.
        end = start + round(event["dur"] * 1000)
        thread = event["pid"], event["tid"]
        name, category = event["name"], event.get("cat", "")
        correlation = event.get("args", {}).get("correlation")
        if name in PHASES and category == "user_annotation":
            ranges[thread].append(Range(start, end, name))
        elif category in ("cuda_runtime", "cuda_driver") and correlation:
            launches.append((thread, start, correlation))
        elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append((start, end, correlation, name, category == "kernel"))
    return project(ranges, launches, gpu)


def summarize(activities, markers):
    # A complete decode interval starts at one target forward and ends at
    # the next. Skip prefill, the final round, and inter-request time.
    groups = []
    for timestamp, phase in markers:
        if phase == "fi_prefill":
            if not groups or groups[-1]:
                groups.append([])
        elif groups:
            groups[-1].append(timestamp)
    if len(groups) != len(PROMPTS) or any(len(starts) < 2 for starts in groups):
        raise ValueError(f"expected decode boundaries for {PROMPTS}, got {[len(g) for g in groups]}")

    result = {}
    i = 0
    for prompt, starts in zip(PROMPTS, groups):
        rounds = []
        for start, stop in zip(starts, starts[1:]):
            while i < len(activities) and activities[i].end <= start:
                i += 1
            buckets = dict.fromkeys(BUCKETS, 0)
            edges = defaultdict(list)
            busy, frontier = 0, start
            for j in range(i, len(activities)):
                activity = activities[j]
                if activity.start >= stop:
                    break
                lo, hi = max(start, activity.start), min(stop, activity.end)
                if hi > lo:
                    buckets[activity.bucket] += hi - lo
                    edges[lo].append((activity.bucket, 1))
                    edges[hi].append((activity.bucket, -1))
                    busy += max(0, hi - max(lo, frontier))
                    frontier = max(frontier, hi)
            elapsed = stop - start
            counts = dict(buckets, round_wall=elapsed, gpu_busy=busy, gpu_idle=elapsed - busy,
                          overlap=sum(buckets.values()) - busy)
            # Split each elementary GPU interval evenly across active ops,
            # matching the exclusive-time convention in the run 16 results.
            active = defaultdict(int)
            exclusive = dict.fromkeys(("moe_route", "moe_experts"), 0.0)
            last, total = start, 0
            for timestamp, changes in sorted(edges.items()):
                if total:
                    for bucket in exclusive:
                        exclusive[bucket] += (timestamp - last) * active[bucket] / total
                for bucket, delta in changes:
                    active[bucket] += delta
                    total += delta
                last = timestamp
            counts["moe"] = buckets["moe_route"] + buckets["moe_experts"]
            counts.update({f"{bucket}_exclusive": value for bucket, value in exclusive.items()})
            counts["moe_exclusive"] = sum(exclusive.values())
            rounds.append({f"{key}_ms": value / 1e6 for key, value in counts.items()})
        result[prompt] = {
            "n_rounds": len(rounds),
            "mean_ms": {key.removesuffix("_ms"): mean(r[key] for r in rounds) for key in rounds[0]},
            "rounds": rounds,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--nsys", type=Path, help="prefix shared by the run16 Nsight stats CSVs")
    source.add_argument("--torch", type=Path, help="worker .pt.trace.json[.gz]")
    parser.add_argument("--out", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        if args.nsys:
            result = {"source": "nsys", "prompts": summarize(*nsys_trace(args.nsys))}
            result["capture_totals_ms"] = {
                report: sum(int(row["total time"]) for row in csv_rows(args.nsys, report)) / 1e6
                for report in ("cuda_gpu_kern_sum", "cuda_api_sum")
            }
        else:
            result = {"source": "torch", "prompts": summarize(*torch_trace(args.torch))}
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"profile summary failed: {exc}\n")
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
