#!/usr/bin/env python3
"""Gate experimental row masking with NVFP4 Marlin on pinned CUDA vLLM."""

import argparse
from functools import partial
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from test_moe_align1cta_output import (
    BLOCK,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    TOP_K,
    make_weights,
    require_bits,
)


def gpu_gate(cases, layers, replays):
    import numpy as np
    import torch
    from vllm import _custom_ops as ops
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe import fi_moe_align1cta, fi_moe_rowmask
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.scalar_type import scalar_types

    torch.manual_seed(36)
    rng = np.random.default_rng(36)
    w1, s1, g1, w2, s2, g2 = make_weights(torch)

    def reduce_routes(routes, output, _ids, _expert_map):
        ops.moe_sum(routes, output)
        return output

    def cuda(values, dtype=torch.int32):
        return torch.tensor(values, device="cuda", dtype=dtype)

    hidden = torch.empty((BLOCK, HIDDEN), device="cuda", dtype=torch.bfloat16)
    weights = torch.empty((BLOCK, TOP_K), device="cuda", dtype=torch.float32)
    widths = cuda([7, 7, 7])
    keep = cuda([True] * BLOCK, torch.bool)
    batch = SimpleNamespace(
        num_reqs=1,
        fi_adapt_widths=widths,
        num_draft_tokens=7,
        has_prefill=False,
        idx_mapping=cuda([2], torch.int64),
        query_start_loc=cuda([0, 8]),
        cu_num_logits=cuda([0, 8]),
    )
    moe = partial(
        marlin_moe.fused_marlin_moe,
        hidden_states=hidden,
        topk_weights=weights,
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
        workspace=get_marlin_workspace(w1.device),
        moe_sum=reduce_routes,
        fi_rowmask_eligible=True,
    )

    def capture(ids, masked, *, calls=1, poison=False):
        extra = {fi_moe_rowmask.CONTEXT_KEY: keep} if masked else {}
        scratch13 = hidden.new_empty(BLOCK * TOP_K * max(2 * INTERMEDIATE, HIDDEN))
        scratch2 = hidden.new_empty((BLOCK * TOP_K, INTERMEDIATE))

        def forward():
            for _ in range(calls):
                if poison:
                    scratch13.fill_(float("nan"))
                    scratch2.fill_(float("nan"))
                result = moe(
                    topk_ids=ids,
                    intermediate_cache13=scratch13,
                    intermediate_cache2=scratch2,
                )
            return result

        with override_forward_context(SimpleNamespace(additional_kwargs=extra)):
            forward()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = forward()
        # Replay still writes to these buffers, which were allocated outside capture.
        return SimpleNamespace(graph=graph, output=output, scratch=(scratch13, scratch2))

    def time_graph(graph, masked):
        for _ in range(10):
            graph.replay()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(replays):
            if masked:
                fi_moe_rowmask.prepare_mask(keep, batch)
            graph.replay()
        end.record()
        end.synchronize()
        return 1000 * start.elapsed_time(end) / (replays * layers)

    def update_inputs(ids, pool_size):
        pool = rng.choice(EXPERTS, pool_size, replace=False)
        matrix = np.stack(
            [rng.choice(pool, TOP_K, replace=False) for _ in range(BLOCK)]
        )
        ids.copy_(torch.from_numpy(matrix))
        hidden.normal_()
        weights.copy_(torch.randn_like(weights).softmax(dim=-1))

    def set_width(rows):
        widths[2:3].fill_(rows - 1)

    # Marlin's Stream-K split (marlin_template.h:345-365)
    # depends on the number of expert blocks, so kept rows are bitwise equal
    # only when masking leaves the expert set (hence blocks) unchanged. D0
    # itself has the same dependence on the drafts' routes, so elsewhere the
    # gate bounds the error and reports D0's own draft-route sensitivity.
    stats = {"bitwise": 0, "numeric": 0, "masked": [], "d0_draft_routes": []}

    def rel_l2(expected, actual):
        diff = (expected.float() - actual.float()).norm()
        return (diff / expected.float().norm()).item()

    def check_output(expected, actual, kept, label, ids):
        assert torch.isfinite(expected).all().item(), label
        assert torch.isfinite(actual[kept]).all().item(), label
        assert torch.count_nonzero(expected[kept]).item(), label
        assert torch.equal(actual[~kept], torch.zeros_like(actual[~kept])), label
        same_blocks = torch.equal(ids[kept].unique(), ids.unique())
        if same_blocks:
            require_bits(torch, expected[kept], actual[kept], label)
            stats["bitwise"] += 1
            return
        error = rel_l2(expected[kept], actual[kept])
        # A dropped or misplaced route gives relL2 of order 0.1-1 (or NaN from
        # the poisoned scratch); reduction-order noise is orders smaller.
        assert error <= 1e-2, f"{label}: kept-row relL2 {error:.3e} > 1e-2"
        stats["numeric"] += 1
        stats["masked"].append(error)

    # The same captured mask sees every width and request layout via device
    # buffers. Only the gate synchronizes to inspect results and time them.
    for align1cta in (False, True):
        os.environ["FI_MOE_ALIGN1CTA"] = str(int(align1cta))
        arm = f"{'ALIGN1CTA' if align1cta else 'stock align'}"
        # Disjoint rows give the upper bound (64 experts at 8 rows). Rows
        # drawn from a 36-expert pool overlap like run31's real traces
        # (about 8/19/31 unique experts at 1/4/8 rows), the realistic case.
        pool = rng.choice(EXPERTS, 36, replace=False)
        layouts = {
            "disjoint": np.arange(BLOCK * TOP_K).reshape(BLOCK, TOP_K),
            "pool36": np.stack(
                [rng.choice(pool, TOP_K, replace=False) for _ in range(BLOCK)]
            ),
        }
        for layout, matrix in layouts.items():
            timing_ids = cuda(matrix)
            hidden.normal_()
            weights.copy_(torch.randn_like(weights).softmax(dim=-1))
            # Keep the physical shape and route inputs constant.
            baseline_time = capture(timing_ids, False, calls=layers)
            masked_time = capture(timing_ids, True, calls=layers)
            for rows in range(1, BLOCK + 1):
                set_width(rows)
                before, after = [], []
                for _ in range(3):
                    before.append(time_graph(baseline_time.graph, False))
                    after.append(time_graph(masked_time.graph, True))
                unique = (len(np.unique(matrix)), len(np.unique(matrix[:rows])))
                print(
                    f"{arm} {layout}: kept={rows}/8 drafts={rows - 1} "
                    f"experts={unique[0]}->{unique[1]} "
                    f"baseline={median(before):.2f} us/layer "
                    f"masked={median(after):.2f} us/layer "
                    f"saved={median(before) - median(after):.2f} us/layer",
                    flush=True,
                )
            del baseline_time, masked_time

        for dtype in (torch.int32, torch.int64):
            ids = torch.empty((BLOCK, TOP_K), dtype=dtype, device="cuda")
            update_inputs(ids, EXPERTS)
            baseline = capture(ids, False, poison=True)
            expected = baseline.output
            # Save the alignment inputs and outputs from the actual Marlin
            # call during capture. The saved tensors are updated on replay.
            align = marlin_moe.moe_align_block_size
            gemms = marlin_moe._fused_marlin_moe
            alignments, gemm_weights = [], []

            def record_align(*args, **kwargs):
                result = align(*args, **kwargs)
                alignments.append((args[0], result[2]))
                return result

            def record_gemms(**kwargs):
                gemm_weights.append(kwargs["topk_weights"])
                return gemms(**kwargs)

            with (
                patch.object(marlin_moe, "moe_align_block_size", record_align),
                patch.object(marlin_moe, "_fused_marlin_moe", record_gemms),
                patch.object(
                    fi_moe_align1cta, "align", wraps=fi_moe_align1cta.align
                ) as single_cta,
            ):
                masked = capture(ids, True, poison=True)
                actual = masked.output
                assert bool(single_cta.call_count) == align1cta, "wrong alignment path"
            routed_ids, post_pad = alignments[-1]
            routed_weights = gemm_weights[-1]
            assert routed_ids is not ids, "missing production mask hook"

            def check_replay(active_batch, kept, label):
                fi_moe_rowmask.prepare_mask(keep, active_batch)
                masked.graph.replay()
                assert torch.equal(keep, kept), label
                assert torch.equal(routed_ids[kept], ids[kept]), label
                assert (routed_ids[~kept] == -1).all().item(), label
                assert torch.equal(routed_weights[kept], weights[kept]), label
                assert (routed_weights[~kept] == 0).all().item(), label
                assert post_pad.item() == ids[kept].unique().numel() * BLOCK, label
                check_output(reference, actual, kept, label, ids)

            def d0_draft_route_sensitivity(kept):
                # Same kept rows, different (valid) experts on the other rows:
                # the unmasked D0 kernel's own kept-row change.
                original = ids.clone()
                for row in (~kept).nonzero().flatten().tolist():
                    ids[row] = cuda(
                        rng.choice(EXPERTS, TOP_K, replace=False), ids.dtype
                    )
                baseline.graph.replay()
                if not torch.equal(ids[kept].unique(), ids.unique()):
                    stats["d0_draft_routes"].append(
                        rel_l2(reference[kept], expected[kept])
                    )
                ids.copy_(original)

            for case in range(cases):
                update_inputs(ids, (EXPERTS, 32, 16, TOP_K)[case % 4])
                baseline.graph.replay()
                reference = expected.clone()
                # Decreasing and then increasing counts also tests that scratch
                # and keep bits from one replay cannot leak into the next one.
                for rows in (8, 1, 7, 2, 6, 3, 5, 4):
                    set_width(rows)
                    kept = torch.arange(BLOCK, device="cuda") < rows
                    check_replay(batch, kept, f"{arm} {dtype} case={case} kept={rows}")
                    if rows < BLOCK:
                        d0_draft_route_sensitivity(kept)
                baseline.graph.replay()  # restore expected for the original routes

            # Different persistent state slots, and a request with no draft.
            active_batch = SimpleNamespace(
                **vars(batch)
                | {
                    "num_reqs": 3,
                    "num_draft_tokens": 5,
                    "idx_mapping": cuda([2, 0, 1], torch.int64),
                    "query_start_loc": cuda([0, 4, 7, 8]),
                    "cu_num_logits": cuda([0, 4, 7, 8]),
                }
            )
            widths.copy_(cuda([1, 0, 0]))
            check_replay(
                active_batch,
                cuda([1, 0, 0, 0, 1, 1, 0, 1], torch.bool),
                f"{arm} {dtype} mixed requests",
            )
            active_batch.fi_adapt_widths = None
            check_replay(
                active_batch, cuda([1] * BLOCK, torch.bool), f"{arm} {dtype} reset"
            )
            masked_err = stats["masked"] or [0.0]
            d0_err = stats["d0_draft_routes"] or [0.0]
            print(
                f"{arm}: {dtype} replay parity passed: "
                f"bitwise={stats['bitwise']} (expert set unchanged) "
                f"numeric={stats['numeric']} masked relL2 median="
                f"{median(masked_err):.2e} max={max(masked_err):.2e}; "
                f"D0 draft-route relL2 median={median(d0_err):.2e} "
                f"max={max(d0_err):.2e}",
                flush=True,
            )
            stats.update(bitwise=0, numeric=0, masked=[], d0_draft_routes=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=int, default=32, help="route matrices per dtype"
    )
    parser.add_argument("--layers", type=int, default=40, help="calls per timing graph")
    parser.add_argument("--replays", type=int, default=200)
    args = parser.parse_args()
    if min(args.cases, args.layers, args.replays) < 1:
        parser.error("cases, layers and replays must be positive")
    import torch

    with torch.inference_mode(), patch.dict(os.environ):
        gpu_gate(args.cases, args.layers, args.replays)
