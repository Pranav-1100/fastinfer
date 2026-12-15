"""Run40 GPU gates and isolated CUDA-graph HC timings on real checkpoint weights."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import mean

from run39_hc_gate import GATES, cases as drift_cases
from run39_hc_quant import simulated_weight
from test_k30 import Checkpoint, hc_projections, normalized_errors, vllm_context

VERIFY_ROWS = range(1, 32 * (1 + 7) + 1)
MICRO_ROWS = (1, 4, 8, 32)
# The packed and dequantized BF16 paths share split-K and tile sizes but compile as
# separate Triton specializations. Small FP32 accumulation differences can cross
# a BF16 rounding boundary before SiLU and round again at the output. Run40 maxed
# at 0.00459 of the reference peak. Allow 2^-7 (about one to two BF16 steps at
# that peak), still below the 1% normalized error from a wrong scale index.
PARITY_LIMIT = 2.0**-7


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")


def all_mixers():
    for layer in range(40):
        attn_down, attn_up, moe_down, moe_up = hc_projections((layer,), n=272)
        yield f"{layer}.attn", attn_down, attn_up
        yield f"{layer}.moe", moe_down, moe_up
    _, down, up, _ = list(drift_cases())[-1]
    yield "final", down, up


def load_mixer(checkpoint, label, down, up, norm_key=None, *, prefix="run40"):
    import torch
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual, HyperConnectionConfig
    from vllm.fi_run40_hc_int8g64 import projections

    config = HyperConnectionConfig(hc_count=4, hidden_size=2048, hc_lowrank=256,
                                   hc_per_branch_norm=True, params_dtype=torch.bfloat16, rms_norm_eps=1e-6)
    module = GatedResidual(config, use_combine=label != "final", prefix=f"{prefix}_{label}")
    for layer, projection in zip(projections(module), (down, up), strict=True):
        layer.weight.copy_(checkpoint.load(projection))
    if norm_key:
        with checkpoint.open(checkpoint.path / checkpoint.files[norm_key], framework="pt", device="cpu") as shard:
            module.hc_norm.weight.copy_(shard.get_tensor(norm_key))
    return module


def triton_mixer(x, down, up, inject):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_down_silu_triton, hc_up_gate_mix_triton

    lowrank, injection = hc_down_silu_triton(x, down, 256, 4, has_injection=inject)
    return hc_up_gate_mix_triton(lowrank, x, up), lowrank, injection


def mixer(module, x):
    lowrank, injection = module._down_and_inject(x)
    return module._up_gate_mix(lowrank, x), lowrank, injection


def errors(actual, expected):
    """Max abs error per output, normalized by the reference max (None if not finite)."""
    import torch

    if any((a is None) != (b is None) for a, b in zip(actual, expected, strict=True)):
        raise ValueError("HC injection presence differs")
    pairs = [(a.float(), b.float()) for a, b in zip(actual, expected, strict=True) if a is not None]
    sampled = [(a - b).abs().amax() for a, b in pairs] + [b.abs().amax().clamp_min(1e-12) for _, b in pairs]
    values = torch.stack(sampled).tolist()
    absolute, scale = values[:len(pairs)], values[len(pairs):]
    absolute = [v if math.isfinite(v) else None for v in absolute]
    return absolute, [v / s if v is not None and math.isfinite(s) else None for v, s in zip(absolute, scale)]


def parity_passes(normalized):
    return all(v is not None and v <= PARITY_LIMIT for v in normalized)


def capture(fn):
    import torch

    fn()  # warm up compilation before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    graph.replay()
    return graph, result


def parity(checkpoint, stream):
    import torch
    from vllm.fi_run40_hc_int8g64 import pack_mixer, projections

    passed, checked, graph_cases, bitwise_cases, worst, worst_normalized = True, 0, 0, 0, 0.0, 0.0
    for label, down, up in all_mixers():
        module = load_mixer(checkpoint, label, down, up)
        wd, wu = (simulated_weight(layer.weight, "int8") for layer in projections(module))
        pack_mixer(module)
        # Match the non-unit row stride of views seen in the run39 gate.
        x = torch.randn((max(VERIFY_ROWS), 8200), dtype=torch.bfloat16, device="cuda")[:, :8192]
        for m in VERIFY_ROWS:
            rows = x[:m]
            ref = triton_mixer(rows, wd, wu, module.use_combine)
            values, normalized = errors(mixer(module, rows), ref)
            replay = label in ("0.attn", "final") and m in (*MICRO_ROWS, 256)
            if replay:
                graph, actual = capture(lambda: mixer(module, rows))
                rows.mul_(0.5)
                graph.replay()
                ref = triton_mixer(rows, wd, wu, module.use_combine)
                graph_values, graph_normalized = errors(actual, ref)
                values, normalized = ([max(a, b) if a is not None and b is not None else None
                                       for a, b in zip(old, new, strict=True)]
                                      for old, new in ((values, graph_values), (normalized, graph_normalized)))
                graph_cases += 1
            bitwise = all(v == 0 for v in values)
            ok = parity_passes(normalized)
            write_row(stream, dict(site=label, M=m, mode="graph" if replay else "eager",
                                   mixed_max_abs=values[0], lowrank_max_abs=values[1],
                                   injection_max_abs=values[2] if module.use_combine else None,
                                   max_normalized=max((v for v in normalized if v is not None), default=None),
                                   bitwise=bitwise, passes=ok))
            worst = max([worst, *(v for v in values if v is not None)])
            worst_normalized = max([worst_normalized, *(v for v in normalized if v is not None)])
            passed &= ok
            bitwise_cases += bitwise
            checked += 1
    return dict(passes=passed and checked == 81 * len(VERIFY_ROWS),
                cases=checked, bitwise_cases=bitwise_cases, graph_cases=graph_cases,
                worst_finite_max_abs=worst, worst_normalized=worst_normalized, normalized_limit=PARITY_LIMIT)


def triton_oracle(residual, norm, down, up, **opts):
    """hc_reference.hc at the Triton path's BF16 boundaries.

    hc_reference models the N1 CuTe path: SiLU of the FP32 down accumulator except at the stock final mixer, and
    sigmoid of the unrounded up accumulator. The Triton epilogue rounds the down accumulator to BF16 at every site
    (stock_final), and the Triton up kernel rounds the gate logits to BF16 before the sigmoid.
    """
    import numpy as np
    from hc_reference import bf16, hc, sigmoid

    x, _, injection = hc(residual, norm, down, up, **dict(opts, stock_final=True))
    m = x.shape[0]
    streams = x.reshape(m, 4, 2048)
    inverse = 1.0 / np.sqrt(np.mean(streams * streams, axis=-1, keepdims=True) + opts.get("eps", 1e-6))
    xn = bf16(streams * inverse * (1.0 + norm.astype(np.float64).reshape(-1, 2048)))
    d = bf16(xn.reshape(m, 8192).astype(np.float64) @ down.astype(np.float64).T[:, :256]).astype(np.float64) / 4
    latent = bf16(d * sigmoid(d)).astype(np.float64)
    u = bf16(latent @ up.astype(np.float64).T).astype(np.float64)
    mixed = bf16(np.mean(xn * sigmoid(u.reshape(m, 4, 2048)), axis=1))
    return x, mixed, injection


def drift(checkpoint, stream):
    import torch
    from hc_reference import hc
    from vllm.fi_run40_hc_int8g64 import pack_mixer, projections
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    torch.manual_seed(30)
    worst = [0.0] * 3
    oracle_errors = {"N1": 0.0, "INT8": 0.0}
    run39_model_errors = {"N1": 0.0, "INT8": 0.0}
    for label, down, up, norm_key in drift_cases():
        module = load_mixer(checkpoint, label, down, up, norm_key)
        inject = module.use_combine
        norm = module.hc_norm.weight.float().cpu().numpy()
        source = [layer.weight for layer in projections(module)]
        rows = [torch.randn((9, n + 8), device="cuda", dtype=torch.bfloat16)[:, :n]
                for n in (8192, 2048, 4, 2048, 1)]
        stock = {}
        for mode in ("N1", "INT8"):
            effective = source if mode == "N1" else [simulated_weight(w, "int8") for w in source]
            wd, wu = [w.float().cpu().numpy() for w in effective]
            if mode == "INT8":
                pack_mixer(module)
            for mix_only in (False, True):
                for m in range(1, 10):
                    res, block, prev, shared, gate = [x[:m] for x in rows]
                    opts = dict(inject=inject, stock_final=not inject, eps=module.config.rms_norm_eps)
                    if mix_only:
                        got = module.mix(res)
                    else:
                        c_block, c_prev, c_shared, c_gate = [x.float().cpu().numpy()
                                                            for x in (block, prev, shared, gate)]
                        opts.update(block=c_block, previous=c_prev if inject else None)
                        if label == "moe":
                            opts.update(shared=c_shared, gate=c_gate)
                            block = GatedSharedMoEOutput(block, shared, gate.contiguous())
                        got = module.combine_and_mix(res, block, prev if inject else None)
                    c_res = res.float().cpu().numpy()
                    # The run39 oracle models N1's CuTe boundaries. INT8 runs the Triton kernels, so its gated
                    # oracle uses their BF16 boundaries; the run39-model error is kept as a diagnostic.
                    ref = (hc if mode == "N1" else triton_oracle)(c_res, norm, wd, wu, **opts)
                    legacy = hc(c_res, norm, wd, wu, **opts) if mode == "INT8" else ref
                    if mode == "N1":
                        stock[mix_only, m] = got
                    for i, (value, oracle, base, old) in enumerate(zip(got, ref, stock[mix_only, m], legacy,
                                                                       strict=True)):
                        if oracle is None:
                            assert value is base is None
                            continue
                        oracle_error = max(normalized_errors(value, torch.as_tensor(oracle, device="cuda")))
                        run39_model = max(normalized_errors(value, torch.as_tensor(old, device="cuda")))
                        drift_max, drift_l2 = normalized_errors(value, base)
                        write_row(stream, dict(mode=mode, site=label, M=m, mix_only=mix_only, output=i,
                                               drift_max=drift_max, drift_l2=drift_l2,
                                               drift_limit=GATES[i], oracle_error=oracle_error,
                                               oracle_error_run39_model=run39_model))
                        if m <= 8:
                            oracle_errors[mode] = max(oracle_errors[mode], oracle_error)
                            run39_model_errors[mode] = max(run39_model_errors[mode], run39_model)
                            worst[i] = max(worst[i], drift_max, drift_l2)
    return dict(passes=all(error <= 0.012 for error in oracle_errors.values())
                and all(v <= g for v, g in zip(worst, GATES, strict=True)),
                worst_by_output=worst, limits=GATES, max_oracle_error=oracle_errors, oracle_limit=0.012,
                max_oracle_error_run39_model=run39_model_errors)


@contextmanager
def capture_timer(fn, calls=40, replays=100):
    import torch

    def batch():
        for _ in range(calls):
            mixer_output = fn()
        return mixer_output

    graph, output = capture(batch)

    def measure():
        for _ in range(10):
            graph.replay()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / (calls * replays)

    # Keep the capture's final outputs alive with its graph.
    yield measure
    del output


def micro(checkpoint, stream):
    import torch
    from vllm.fi_run40_hc_int8g64 import pack_mixer
    timings = []
    for label, down, up, _ in drift_cases():
        bf16 = load_mixer(checkpoint, label, down, up, prefix="run40_micro_bf16")
        int8 = load_mixer(checkpoint, label, down, up, prefix="run40_micro_int8")
        pack_mixer(int8)
        for m in MICRO_ROWS:
            x = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16)
            with (capture_timer(lambda: mixer(bf16, x)) as a, capture_timer(lambda: mixer(int8, x)) as b):
                a1, b1, b2, a2 = a(), b(), b(), a()
            point = dict(site=label, M=m, bf16_us=mean((a1, a2)), int8_us=mean((b1, b2)),
                         bf16_samples_us=[a1, a2], int8_samples_us=[b1, b2])
            write_row(stream, point)
            timings.append(point)
    passed = all(p["bf16_us"] > 0 and p["int8_us"] > 0 for p in timings)
    return dict(passes=passed, timings=timings, scope="warm-cache HC projections and epilogues")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("parity", "drift", "micro"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(120):
        raise SystemExit("Run40 requires SM120")
    phase = {"parity": parity, "drift": drift, "micro": micro}[args.phase]
    with vllm_context(args.model), args.out.open("w", buffering=1) as stream:
        summary = phase(Checkpoint(args.model), stream)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0 if summary["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
