#!/usr/bin/env python3
"""Compare the SM120 Triton HC path with the stock BF16 linear and gate mix."""

import json

ROWS = (33, 64, 128, 256)
HIDDEN, STREAMS, RANK = 2048, 4, 256
ATOL, RTOL = 0.002, 0.02


def graph_measure(torch, fn, *, calls=40, replays=100):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            output = fn()
    for _ in range(10):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return output, start.elapsed_time(end) * 1000 / (calls * replays)


def main():
    import torch
    from torch.nn.functional import linear
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_gate_mix,
        hc_up_gate_mix_triton,
        hc_up_gate_mix_triton_supported,
    )
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(120):
        raise SystemExit("SM120 required")
    torch.manual_seed(36)
    width = HIDDEN * STREAMS
    options = dict(device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(width, RANK, **options) / RANK**0.5
    if not hc_up_gate_mix_triton_supported(weight, STREAMS):
        raise SystemExit("The Qwen4 HC weight shape is unsupported")
    failed = []
    for m in ROWS:
        lowrank = torch.randn(m, RANK, **options)
        xn = torch.randn(m, width, **options)

        def stock():
            return hc_gate_mix(xn, linear(lowrank, weight), STREAMS)

        def candidate():
            return hc_up_gate_mix_triton(lowrank, xn, weight)

        expected, stock_us = graph_measure(torch, stock)
        actual, triton_us = graph_measure(torch, candidate)
        expected, actual = expected.float(), actual.float()
        error = (expected - actual).abs()
        passed = bool(torch.isclose(expected, actual, atol=ATOL, rtol=RTOL).all()
                      and torch.isfinite(expected).all() and torch.isfinite(actual).all())
        print(json.dumps(dict(m=m, shape=[width, RANK], max_abs=error.max().item(),
                              max_rel=(error / expected.abs().clamp_min(1e-6)).max().item(),
                              stock_us=stock_us, triton_us=triton_us,
                              atol=ATOL, rtol=RTOL, passed=passed)), flush=True)
        if not passed:
            failed.append(m)
    if failed:
        raise SystemExit(f"HC output tolerance failed at M={failed}")


if __name__ == "__main__":
    main()
