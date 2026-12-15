#!/usr/bin/env python3
"""Run the CPU ordering oracle (--cpu) or the 1,000-case CUDA promotion gate."""

import argparse
import json
import os
from pathlib import Path

EXPERTS = 256
CASES = 1000
BLOCKS = (1, 8, 16, 32, 48, 64)
CANARY = 0x5A5A5A5A
CANARY_TAIL = 64
ROOT = Path(__file__).resolve().parents[1]


def case_specs():
    import numpy as np

    rng = np.random.default_rng(36)
    for case in range(CASES):
        top_k = (1, 2, 4, 8, 16)[case % 5]
        rows = 512 // top_k if case % 11 == 0 else rng.integers(1, 513 // top_k + 1)
        mode = (case // 5) % 5
        if mode == 0:
            ids = rng.integers(-3, 260, size=(rows, top_k))
        elif mode == 1:
            ids = rng.integers(0, 4, size=(rows, top_k))
        elif mode == 2:
            ids = rng.choice(EXPERTS, size=min(rows * top_k, EXPERTS), replace=False)
            ids = np.pad(ids, (0, rows * top_k - ids.size), constant_values=-1)
            rng.shuffle(ids)
            ids = ids.reshape(rows, top_k)
        elif mode == 3:
            ids = np.full((rows, top_k), rng.choice((-1, 255, 256)))
        else:
            ids = np.stack(
                [rng.choice(EXPERTS, top_k, replace=False) for _ in range(rows)]
            )
        yield (
            ids.astype(np.int32 if case % 2 else np.int64),
            BLOCKS[case % len(BLOCKS)],
            case % 3 == 0,
        )


def capacities(n, block, padded):
    capacity = n + EXPERTS * (block - 1)
    if padded:
        capacity = (capacity + block - 1) // block * block
    if n < EXPERTS:
        capacity = min(capacity, n * block)
    return capacity, (capacity + block - 1) // block


def stock_cpu(ids, block, padded, scatter_order):
    """Emulate both pinned CUDA launches, with an explicit atomic order."""
    import numpy as np

    routes = ids.ravel().astype(np.int32)
    n = routes.size
    size, blocks = capacities(n, block, padded)
    counts = np.zeros(EXPERTS, dtype=np.int32)
    for route in routes:
        if 0 <= route < EXPERTS:
            counts[route] += 1
    starts = np.zeros(EXPERTS + 1, dtype=np.int32)
    starts[1:] = np.cumsum((counts + block - 1) // block * block)
    experts = np.full(blocks, -1, dtype=np.int32)
    for expert, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
        experts[start // block : end // block] = expert
    sorted_ids = np.full(size, n, dtype=np.int32)
    cursors = starts[:-1].copy()
    for index in scatter_order:
        expert = routes[index]
        if 0 <= expert < EXPERTS:
            sorted_ids[cursors[expert]] = index
            cursors[expert] += 1
    return sorted_ids, experts, starts[-1:]


def single_cta_cpu(ids, block, padded):
    """Emulate the histogram, block-prefix scan and packed stable ranks."""
    import numpy as np

    routes = ids.ravel().astype(np.int32)
    n = routes.size
    size, nblocks = capacities(n, block, padded)
    lanes = np.arange(512, dtype=np.int32)
    buckets = np.full(512, EXPERTS, dtype=np.int32)
    buckets[:n] = np.where((routes >= 0) & (routes < EXPERTS), routes, EXPERTS)
    counts = np.bincount(buckets, minlength=EXPERTS + 1)[:EXPERTS]
    blocks = (counts + block - 1) // block
    ends = np.cumsum(blocks)
    first = ends - blocks
    packed = np.sort(buckets * 512 + lanes)
    expert = packed // 512
    previous = expert[np.maximum(lanes - 1, 0)]
    starts = np.maximum.accumulate(
        np.where((lanes == 0) | (expert != previous), lanes, 0)
    )
    valid = expert < EXPERTS
    sorted_ids = np.full(size, n, dtype=np.int32)
    sorted_ids[first[expert[valid]] * block + (lanes - starts)[valid]] = (
        packed[valid] % 512
    )
    expert_ids = np.full(nblocks, -1, dtype=np.int32)
    expert_ids[: ends[-1]] = np.repeat(np.arange(EXPERTS), blocks)
    return sorted_ids, expert_ids, np.array([ends[-1] * block], dtype=np.int32)


def canonical_sorted(result, block):
    """Canonicalize atomic order by sorting each expert's entire bucket."""
    import numpy as np

    sorted_ids, experts, post_pad = result
    canonical = sorted_ids.copy()
    active = experts[: int(post_pad[0]) // block]
    if not active.size:
        return canonical, experts, post_pad
    boundaries = np.flatnonzero(np.r_[True, active[1:] != active[:-1], True])
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        canonical[lo * block : hi * block].sort()
    return canonical, experts, post_pad


def trace_cases(path):
    import numpy as np

    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            rows = record["rows"]
            if not 1 <= rows <= 64:
                continue
            if "ids" in record:
                for ids in record["ids"]:
                    yield np.asarray(ids[:rows], dtype=np.int32)
            else:
                # Run31 stored active unions only. Reconstruct with the same
                # cyclic mapping as test_k31.py, preserving the expert set.
                for union in record["active_ids"]:
                    if 8 <= len(union) <= rows * 8:
                        yield np.asarray(union, dtype=np.int32)[
                            np.arange(rows * 8).reshape(rows, 8) % len(union)
                        ]


def cpu_gate():
    import numpy as np

    case_count = 0

    def check(ids, block, padded):
        nonlocal case_count
        ascending = stock_cpu(ids, block, padded, range(ids.size))
        descending = stock_cpu(ids, block, padded, range(ids.size - 1, -1, -1))
        candidate = single_cta_cpu(ids, block, padded)
        assert all(np.array_equal(a, b) for a, b in zip(ascending, candidate))
        canonical = canonical_sorted(descending, block)
        assert all(np.array_equal(a, b) for a, b in zip(canonical, candidate))
        if ids.size == 1:
            assert all(np.array_equal(a, b) for a, b in zip(descending, candidate))
        case_count += 1

    for spec in case_specs():
        check(*spec)
    for block in BLOCKS:
        for route in (-1, 0, 255, 256):
            for padded in (False, True):
                check(np.array([[route]], dtype=np.int32), block, padded)
    counterexample = np.full((8, 8), 17, dtype=np.int32)
    ascending = stock_cpu(counterexample, 8, False, range(64))
    # Preserve lane order within each warp and change only warp arrival order.
    swapped_warps = stock_cpu(counterexample, 8, False, [*range(32, 64), *range(32)])
    assert not np.array_equal(ascending[0], swapped_warps[0])
    assert np.array_equal(ascending[1], swapped_warps[1])
    assert np.array_equal(ascending[2], swapped_warps[2])
    print(f"CPU: {case_count} random and singleton cases passed for canonical ordering")
    for path in sorted((ROOT / "out/run31_g4/runs").glob("run31_*.routes.jsonl")):
        before = case_count
        for ids in trace_cases(path):
            check(ids, 8, False)
        print(f"CPU: {path.name}: {case_count - before} eligible layer matrices passed")
    print(
        "CPU: cross-warp repeated-expert counterexample confirms raw stock order is unspecified"
    )


def gpu_gate():
    import numpy as np
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.fi_moe_align1cta import align
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    def buffers(ids, block, padded):
        return tuple(
            torch.empty(size, dtype=torch.int32, device=ids.device)
            for size in (*capacities(ids.numel(), block, padded), 1)
        )

    def guarded(ids, block, padded):
        # Exact-size views into canary-tailed storage expose any write past
        # the wrapper-sized sorted_ids, expert_ids or post_pad buffers.
        sizes = (*capacities(ids.numel(), block, padded), 1)
        storage = tuple(
            torch.full(
                (size + CANARY_TAIL,), CANARY, dtype=torch.int32, device=ids.device
            )
            for size in sizes
        )
        views = tuple(t[:size] for t, size in zip(storage, sizes))
        tails = tuple(t[size:] for t, size in zip(storage, sizes))
        return views, tails

    def stock(ids, block, out):
        ops.moe_align_block_size(ids, EXPERTS, block, *out, None, None)

    os.environ["FI_MOE_ALIGN1CTA"] = "1"
    raw_mismatches = canonical_mismatches = dispatch_mismatches = 0
    stock_raw_drift = out_of_bounds = 0
    for cpu_ids, block, padded in case_specs():
        ids = torch.from_numpy(cpu_ids).cuda()
        expected = buffers(ids, block, padded)
        actual, tails = guarded(ids, block, padded)
        again = buffers(ids, block, padded)
        stock(ids, block, expected)
        stock(ids, block, again)
        align(ids, block, *actual)
        # Move as a group to avoid synchronizing on each individual output.
        ref, new, ref2, tail = (
            tuple(t.cpu().numpy() for t in group)
            for group in (expected, actual, again, tails)
        )
        out_of_bounds += not all((t == CANARY).all() for t in tail)
        # Informational only: stock ranks within an expert by global atomicAdd,
        # so raw order is not a contract (stock vs stock can differ too).
        stock_raw_drift += not all(np.array_equal(a, b) for a, b in zip(ref, ref2))
        raw_mismatches += not all(np.array_equal(a, b) for a, b in zip(ref, new))
        canonical = canonical_sorted(ref, block)
        canonical_mismatches += not all(
            np.array_equal(a, b) for a, b in zip(canonical, new)
        )
        dispatched = moe_align_block_size(ids, block, EXPERTS, pad_sorted_ids=padded)
        # Mirror the wrapper predicate (2-D CUDA routes, E=256, no map). An
        # eligible call must reproduce the deterministic candidate bit for bit,
        # which proves the wrapper reached it with identically sized buffers.
        if ids.shape[0] <= block <= 64 and 1 <= ids.numel() <= 512:
            dispatch_mismatches += not all(
                torch.equal(a, b) for a, b in zip(actual, dispatched)
            )
        else:
            # Stock fallback: atomic order is unspecified, so compare canonically.
            dispatch_mismatches += not all(
                np.array_equal(a, b)
                for a, b in zip(
                    canonical_sorted(tuple(t.cpu().numpy() for t in dispatched), block),
                    new,
                )
            )

    def graph_us(fn):
        fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(40):
                fn()
        for _ in range(10):
            graph.replay()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 100

    for rows in (1, 4, 8, 32, 64):
        ids = torch.randint(EXPERTS, (rows, 8), device="cuda", dtype=torch.int32)
        for block in (8, 16, 64):
            out = buffers(ids, block, False)
            baseline = graph_us(lambda: stock(ids, block, out))
            candidate = graph_us(lambda: align(ids, block, *out))
            print(
                f"M={rows:2d} block={block:2d}: 40 layers stock {baseline:.2f} µs, "
                f"single CTA {candidate:.2f} µs ({baseline / candidate:.2f}x)"
            )
    print(
        f"{CASES} CUDA cases: raw mismatches={raw_mismatches} (info), "
        f"stock-vs-stock raw drift={stock_raw_drift} (info), "
        f"canonical mismatches={canonical_mismatches}, "
        f"dispatch mismatches={dispatch_mismatches}, "
        f"out-of-bounds writes={out_of_bounds}"
    )
    # Gate on the order-free contract (expert_ids, post_pad, and each expert's
    # route set); raw within-expert order is unspecified in stock itself.
    if canonical_mismatches or dispatch_mismatches or out_of_bounds:
        raise SystemExit("MoE alignment did not pass the canonical array gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    if parser.parse_args().cpu:
        cpu_gate()
    else:
        gpu_gate()
