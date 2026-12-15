#!/usr/bin/env python3
"""Gate routed Marlin MoE output on G4 using patched vLLM 32f238dfd7."""

import argparse
from collections import Counter
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_moe_align1cta import trace_cases

ROOT = Path(__file__).resolve().parents[1]
EXPERTS = 256
HIDDEN = 2048
INTERMEDIATE = 512
TOP_K = 8
BLOCK = 8
ROWS = range(1, BLOCK + 1)
RANDOM_CASES = 500
GRAPH_LAYERS = 40
REPLAYS = 200


def random_cases(rng):
    import numpy as np

    for case in range(RANDOM_CASES):
        rows = ROWS[case % len(ROWS)]
        # Alternate uniform routing with shared hot experts. The smallest
        # pool lets each chosen expert fill a whole block at eight rows.
        pool_size = (EXPERTS, 32, 16, TOP_K)[case // len(ROWS) % 4]
        pool = rng.choice(EXPERTS, pool_size, replace=False)
        yield np.stack(
            [rng.choice(pool, TOP_K, replace=False) for _ in range(rows)]
        ).astype(np.int32)


def load_traces(paths):
    import numpy as np

    traces = {}
    for path in paths:
        cases = []
        for ids in trace_cases(path):
            if not 1 <= ids.shape[0] <= BLOCK:
                continue
            if (
                ids.shape != (ids.shape[0], TOP_K)
                or (ids < 0).any()
                or (ids >= EXPERTS).any()
                or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
            ):
                raise ValueError(f"{path}: expected distinct, valid top-{TOP_K} IDs")
            cases.append(ids)
        if not cases:
            raise ValueError(f"{path}: no route matrices with 1–{BLOCK} rows")
        traces[path] = cases
    return traces


def make_weights(torch):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_nvfp4_moe_layer_for_marlin,
    )

    layer = SimpleNamespace(
        num_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
    )

    def projection(out_features, in_features):
        packed = torch.randint(
            256,
            (EXPERTS, out_features, in_features // 2),
            dtype=torch.uint8,
            device="cuda",
        )
        scales = (
            torch.empty((EXPERTS, out_features, in_features // 16), device="cuda")
            .uniform_(0.5, 1.0)
            .to(torch.float8_e4m3fn)
        )
        global_scales = torch.full(
            (EXPERTS,), in_features**-0.5 / 3, dtype=torch.float32, device="cuda"
        )
        return packed, scales, global_scales

    return prepare_nvfp4_moe_layer_for_marlin(
        layer,
        *projection(2 * INTERMEDIATE, HIDDEN),
        *projection(HIDDEN, INTERMEDIATE),
        is_act_and_mul=True,
    )


def select_arm(enabled):
    os.environ["FI_MOE_ALIGN1CTA"] = str(int(enabled))


def require_bits(torch, expected, actual, label):
    # Integer views distinguish signed zeros and compare the BF16 payload bits.
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        count = (expected.view(torch.int16) != actual.view(torch.int16)).sum().item()
        max_diff = (expected.float() - actual.float()).abs().max().item()
        raise AssertionError(
            f"{label}: {count}/{expected.numel()} output values differ, max abs diff={max_diff:.6g}"
        )


def capture(torch, fn, *, enabled, layers=1):
    select_arm(enabled)
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(layers):
            output = fn()
    return graph, output


def graph_us(torch, fn, *, enabled):
    graph, output = capture(torch, fn, enabled=enabled, layers=GRAPH_LAYERS)
    for _ in range(10):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    del output  # Keep captured buffers alive through the timed replays.
    return start.elapsed_time(end) * 1000 / (REPLAYS * GRAPH_LAYERS)


def gpu_gate(traces):
    import numpy as np
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe import fi_moe_align1cta
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.scalar_type import scalar_types

    torch.manual_seed(36)
    rng = np.random.default_rng(36)
    w1, s1, g1, w2, s2, g2 = make_weights(torch)
    workspace = get_marlin_workspace(w1.device)

    def reduce_routes(routes, output, _topk_ids, _expert_map):
        # MarlinExperts.moe_sum on the no-expert-map path.
        ops.moe_sum(routes, output)
        return output

    # Pin's MarlinExperts.apply calls this NVFP4 W4A16 entry point. It includes
    # alignment, both Marlin GEMMs, activation, and the top-k reduction.
    moe = partial(
        fused_marlin_moe,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=s1,
        w2_scale=s2,
        global_scale1=g1,
        global_scale2=g2,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=EXPERTS,
        moe_sum=reduce_routes,
        workspace=workspace,
    )
    # fused_marlin_moe chooses block_size_m=8 at all tested shapes.
    align = partial(
        moe_align_block_size,
        block_size=BLOCK,
        num_experts=EXPERTS,
        ignore_invalid_experts=True,
    )

    def inputs(cpu_ids):
        rows = cpu_ids.shape[0]
        hidden = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        weights = torch.randn((rows, TOP_K), device="cuda").softmax(dim=-1)
        return {
            "hidden_states": hidden,
            "topk_weights": weights,
            "topk_ids": torch.from_numpy(cpu_ids).cuda(),
        }

    def poisoned(rows):
        # Fresh NaN intermediates per arm. Marlin writes only rows named in
        # sorted_ids, so a dropped or misplaced route (wrong padding value,
        # off-by-one rank or block count) would otherwise read stale rows,
        # possibly the stock arm's correct values from the caching allocator.
        width = max(2 * INTERMEDIATE, HIDDEN)
        nan = float("nan")
        return {
            "intermediate_cache13": torch.full(
                (rows * TOP_K * width,), nan, dtype=torch.bfloat16, device="cuda"
            ),
            "intermediate_cache2": torch.full(
                (rows * TOP_K, INTERMEDIATE), nan, dtype=torch.bfloat16, device="cuda"
            ),
        }

    def check_cases(label, cases, *, alternate_int64=False):
        by_rows = Counter()
        raw_mismatches = [0, 0, 0]
        for index, cpu_ids in enumerate(cases, 1):
            args = inputs(cpu_ids)
            if alternate_int64 and index % 2:
                args["topk_ids"] = args["topk_ids"].long()
            ids = args["topk_ids"]
            rows = ids.shape[0]
            select_arm(False)
            expected = moe(**args, **poisoned(rows))
            if not torch.isfinite(expected).all().item():
                raise AssertionError(f"{label} case {index}: stock read poisoned rows")
            stock_arrays = align(ids)
            select_arm(True)
            actual = moe(**args, **poisoned(rows))
            require_bits(
                torch, expected, actual, f"{label} case {index} M={rows} {ids.dtype}"
            )
            for slot, (a, b) in enumerate(zip(stock_arrays, align(ids))):
                raw_mismatches[slot] += not torch.equal(a, b)
            by_rows[ids.shape[0]] += 1
        print(
            f"{label}: {sum(by_rows.values())} bitwise matches, M counts "
            f"{dict(sorted(by_rows.items()))}; raw mismatches (info only) "
            f"sorted_ids={raw_mismatches[0]}, expert_ids={raw_mismatches[1]}, "
            f"post_pad={raw_mismatches[2]}",
            flush=True,
        )

    with torch.inference_mode(), patch.dict(os.environ):
        for rows in ROWS:
            pool = rng.choice(EXPERTS, TOP_K, replace=False)
            args = inputs(
                np.stack([rng.permutation(pool) for _ in range(rows)]).astype(np.int32)
            )
            layer = partial(moe, **args)
            # Prove both settings reach their expected alignment kernels from
            # inside the full layer before comparing or timing the outputs.
            with (
                patch.object(
                    ops, "moe_align_block_size", wraps=ops.moe_align_block_size
                ) as stock,
                patch.object(
                    fi_moe_align1cta, "align", wraps=fi_moe_align1cta.align
                ) as candidate,
            ):
                select_arm(False)
                layer()
                if (stock.call_count, candidate.call_count) != (1, 0):
                    raise AssertionError(f"M={rows}: stock arm dispatch mismatch")
                select_arm(True)
                layer()
                if (stock.call_count, candidate.call_count) != (1, 1):
                    raise AssertionError(f"M={rows}: candidate arm dispatch mismatch")
                if candidate.call_args.args[1] != BLOCK:
                    raise AssertionError(f"M={rows}: unexpected Marlin block size")

            # Separate poisoned intermediates per graph: a route the candidate
            # never writes stays NaN instead of inheriting the stock value.
            stock_graph, expected = capture(
                torch, partial(layer, **poisoned(rows)), enabled=False
            )
            candidate_graph, actual = capture(
                torch, partial(layer, **poisoned(rows)), enabled=True
            )
            stock_graph.replay()
            if (
                not torch.isfinite(expected).all().item()
                or not torch.count_nonzero(expected).item()
            ):
                raise AssertionError(
                    f"M={rows}: expected finite, nonzero Marlin output"
                )
            for replay in range(1, 4):
                candidate_graph.replay()
                require_bits(torch, expected, actual, f"M={rows} graph replay {replay}")

            timing_ids = np.stack(
                [rng.choice(EXPERTS, TOP_K, replace=False) for _ in range(rows)]
            ).astype(np.int32)
            timing_args = inputs(timing_ids)
            for label, fn in (
                ("moe_align", partial(align, timing_args["topk_ids"])),
                ("routed MoE", partial(moe, **timing_args)),
            ):
                stock_us = graph_us(torch, fn, enabled=False)
                candidate_us = graph_us(torch, fn, enabled=True)
                print(
                    f"M={rows} {label}: stock={stock_us:.2f} us/layer, "
                    f"FI={candidate_us:.2f} us/layer ({stock_us / candidate_us:.2f}x); "
                    f"{GRAPH_LAYERS} calls/graph, {REPLAYS} timed replays",
                    flush=True,
                )

        check_cases("random", random_cases(rng), alternate_int64=True)
        for path, cases in traces.items():
            check_cases(f"{path.name} (run31 trace)", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        nargs="+",
        metavar="JSONL",
        help="Run31 trace paths (default: all out/run31_g4/runs/run31_*.routes.jsonl)",
    )
    args = parser.parse_args()
    paths = args.trace or sorted(
        (ROOT / "out/run31_g4/runs").glob("run31_*.routes.jsonl")
    )
    if not paths:
        parser.error("no run31 traces found; supply --trace JSONL [JSONL ...]")
    gpu_gate(load_traces(paths))
