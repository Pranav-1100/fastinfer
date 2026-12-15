"""Run33 cold-weight trace replay with the existing Marlin MoE launch arguments."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

ROWS = (2, 4, 6, 8)
M_TILES = (8, 16, 32, 48, 64)
SMALL = ((128, 128), (64, 128), (128, 64))
LARGE = ((64, 256), (64, 128), (128, 64))


def parse_config(value):
    if value == "default":
        return 8, -1, -1, -1
    try:
        tile, k, n, blocks = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected default or tile:thread_k:thread_n:blocks") from exc
    auto = (k, n, blocks) == (-1, -1, -1)
    if tile not in M_TILES or not (auto or ((k, n) in (SMALL if tile <= 16 else LARGE)
                                           and 1 <= blocks <= 4)):
        raise argparse.ArgumentTypeError(f"unsupported Marlin launch configuration {value}")
    return tile, k, n, blocks


def configs():
    yield "default"
    for tile in M_TILES:
        if tile != 8:
            yield f"{tile}:-1:-1:-1"
        for k, n in SMALL if tile <= 16 else LARGE:
            for blocks in range(1, 5):
                yield f"{tile}:{k}:{n}:{blocks}"


def projections(call, x, ids, weights):
    import torch
    import vllm._custom_ops as ops

    gemm = ops.moe_wna16_marlin_gemm
    cases = []

    def capture(*args, **kwargs):
        # Stock scratch aliases the first and final projection outputs.
        # Snapshot each projection input and keep a distinct timed output.
        actual = gemm(*args, **kwargs)
        stable = (args[0].clone(), torch.empty_like(actual), *args[2:])
        cases.append((stable, kwargs, actual.clone()))
        return actual

    with patch.object(ops, "moe_wna16_marlin_gemm", capture):
        call(x, ids, weights)
    if len(cases) != 2:
        raise RuntimeError(f"expected gate_up and down Marlin GEMMs, observed {len(cases)}")
    return cases


def timed_projection(case, alignment, config):
    import vllm._custom_ops as ops

    args, kwargs, _ = case
    tile, k, n, blocks = config
    return partial(ops.moe_wna16_marlin_gemm, *args[:8], *alignment, args[11],
                   **(kwargs | dict(moe_block_size=tile, thread_k=k, thread_n=n, blocks_per_sm=blocks)))


def sweep(args):
    import torch
    from test_k31 import Checkpoint, H, graph_time, init_vllm, routes_from_trace, vllm_moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    init_vllm()
    gen = torch.Generator().manual_seed(2026)
    source = Checkpoint(args.model)
    layers = [vllm_moe(args.model, "marlin", source.layer(i, "cuda")) for i in range(args.layers)]
    scratch = torch.zeros(128 << 20, dtype=torch.float32, device="cuda")
    sink = torch.empty((), dtype=torch.float32, device="cuda")

    def evict():
        torch.sum(scratch, dim=0, out=sink)

    with args.out.open("w", buffering=1) as out, torch.inference_mode():
        for m in ROWS:
            routes = routes_from_trace(args.routes, m, args.layers, gen, "cuda")
            if routes is None:
                raise ValueError(f"no C=1 trace record for M={m}")
            cases, aligns = [], []
            for (_, call, dtype), (ids, weights) in zip(layers, routes):
                ids = ids.to(dtype).contiguous()
                x = torch.randn((m, H), generator=gen).cuda().bfloat16()
                pair = projections(call, x, ids, weights)
                if any(case[1]["moe_block_size"] != 8 for case in pair):
                    raise ValueError("unexpected default M tile at the pinned serving path")
                cases.append(pair)
                aligns.append({tile: moe_align_block_size(ids, tile, 256, None, ignore_invalid_experts=True)
                               for tile in M_TILES})
            unique = mean(int(ids.unique().numel()) for ids, _ in routes)
            for index, name in enumerate(("gate_up", "down")):
                baseline = None
                for label in args.configs or list(configs()):
                    config = parse_config(label)
                    row = dict(M=m, projection=name, config=label, layers=args.layers, trace=str(args.routes),
                               mean_unique_experts=unique)
                    try:
                        calls = [timed_projection(pair[index], align[config[0]], config)
                                 for pair, align in zip(cases, aligns)]
                        errors, bitwise = [], []
                        for call, pair in zip(calls, cases):
                            value = call()
                            ref = pair[index][2]
                            errors.append(float((value.float() - ref.float()).abs().max()))
                            bitwise.append(torch.equal(value.view(torch.int16), ref.view(torch.int16)))
                        if not all(float("-inf") < error < float("inf") for error in errors):
                            raise ValueError("non-finite projection output")
                        if label == "default" and not all(bitwise):
                            raise ValueError("projection capture disagrees with unchanged serving launch")

                        def work():
                            for call in calls:
                                call()

                        med, p95 = graph_time(work, evict, reps=args.reps)
                        med, p95 = med / args.layers, p95 / args.layers
                        if label == "default":
                            baseline = med
                        row.update(status="OK", us_per_layer=med, p95_us_per_layer=p95, default_us=baseline,
                                   delta_us=med - baseline, bitwise=all(bitwise), max_abs=max(errors),
                                   max_abs_by_layer=errors)
                    except (RuntimeError, ValueError) as exc:
                        if label == "default" or "illegal memory access" in str(exc):
                            raise
                        row.update(status="UNSUPPORTED_OR_FAILED", error=str(exc)[:500])
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                    if row["status"] == "OK":
                        print(f"RUN39 C M={m} {name} {label} {med:.3f} us/layer "
                              f"vs {baseline:.3f}, max_abs={row['max_abs']:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--configs", nargs="+", metavar="CONFIG")
    args = parser.parse_args()
    if args.configs:
        for label in args.configs:
            parse_config(label)
        args.configs = ["default", *(label for label in args.configs if label != "default")]
    if not 1 <= args.layers <= 40 or args.reps < 1:
        parser.error("expected 1–40 layers and at least one replay")
    sweep(args)


if __name__ == "__main__":
    main()
