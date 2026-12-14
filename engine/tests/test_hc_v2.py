"""Raw-bit HC checks and CUDA-graph benchmarks with real Qwen4 HC weights.

python test_hc_v2.py <model_dir> <fi_kernels_cubin> <hc_v2_cubin> [out.json]

Build the new cubin with nvcc -O3 -cubin -arch=sm_80 -Xptxas -v, or with
-gencode arch=compute_120a,code=sm_120a on G4. Check ptxas for zero spills.
One timed application consumes a pending combine and produces the next mix
and injection logits. B is precomputed for all three implementations.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

import fi_ref

BF16, FP32 = torch.bfloat16, torch.float32
STREAMS, HIDDEN, RANK = 4, 2048, 256
WIDTH = STREAMS * HIDDEN
MAX_M = 8
LAYERS = (0, 19, 39)
G4_L2_BYTES = 128 * 1024**2
NULL = ("u64", 0)
PREFIX = "model.language_model."


class HCWeights(NamedTuple):
    norm: torch.Tensor
    down: torch.Tensor
    inject: torch.Tensor | None
    up: torch.Tensor


class HCInputs(NamedTuple):
    residual: torch.Tensor
    block_out: torch.Tensor
    previous_inj: torch.Tensor


class HCOutputs(NamedTuple):
    combined: torch.Tensor
    normalized: torch.Tensor
    mixed: torch.Tensor
    inj: torch.Tensor


def allocate_outputs(m):
    return HCOutputs(*(torch.empty((m, n), device="cuda", dtype=BF16)
                       for n in (WIDTH, WIDTH, HIDDEN, STREAMS)))


class KernelRuns:
    def __init__(self, legacy, v2, m, zero_inject):
        self.legacy_module = legacy
        self.v2_module = v2
        self.m = m
        self.legacy_out = allocate_outputs(m)
        self.v2_out = allocate_outputs(m)
        self.zero_inject = zero_inject
        self.legacy_partial = torch.empty((32, 8, RANK + STREAMS), device="cuda", dtype=FP32)
        self.v2_partial = torch.empty((8, 32, m, 32 + STREAMS), device="cuda", dtype=FP32)
        self.arrivals = torch.zeros(8, device="cuda", dtype=torch.int32)
        self.u = torch.empty((m, RANK), device="cuda", dtype=FP32)

    def legacy(self, weights, inputs, pending=True, *, out=None):
        norm, down, inject, up = weights
        residual, block_out, previous_inj = inputs
        out = self.legacy_out if out is None else out
        combined, normalized, mixed, inj = out
        launch = self.legacy_module.launch
        if pending:
            launch("hc_combine", (self.m * WIDTH // 256,), (256,),
                   [residual, block_out, previous_inj, combined, self.m])
            residual = combined
        launch("hc_norm_down", (32, 4), (256,),
               [residual, norm, down, inject if inject is not None else self.zero_inject,
                normalized, self.legacy_partial, self.m])
        launch("hc_up_mix", (128,), (256,),
               [self.legacy_partial, up, normalized, mixed, inj, self.m])
        return out

    def v2(self, weights, inputs, pending=True, *, out=None, write_combined=True):
        norm, down, inject, up = weights
        residual, block_out, previous_inj = inputs
        out = self.v2_out if out is None else out
        combined, normalized, mixed, inj = out
        launch = self.v2_module.launch
        launch("hc_combine_norm_down_v2", (32, 8), (256,),
               [residual, block_out if pending else NULL, previous_inj if pending else NULL,
                norm, down, inject if inject is not None else NULL,
                combined if pending and write_combined else NULL,
                normalized, self.v2_partial, self.arrivals, self.u,
                inj if inject is not None else NULL, self.m])
        launch("hc_up_mix_v2", (256,), (256,), [self.u, up, normalized, mixed, self.m])
        return out


def torch_chain(weights, inputs):
    """Batched fi_ref HC math, with eager Torch ops recorded into the graph."""
    norm, down, inject, up = weights
    residual, block_out, previous_inj = inputs
    m = residual.shape[0]
    gate = 2 * torch.sigmoid(previous_inj.float() / STREAMS)
    combined = (residual.view(m, STREAMS, HIDDEN).float() + block_out[:, None] * gate[:, :, None]).to(BF16)
    value = combined.float()
    vr = value * torch.rsqrt(value.pow(2).sum(-1, keepdim=True) / HIDDEN + 1e-6)
    normalized = (vr + vr * norm.view(STREAMS, HIDDEN).float()).to(BF16)
    x = normalized.view(m, WIDTH)
    low = fi_ref.mm(x, down)
    u = torch.nn.functional.silu(low.float() / STREAMS).to(BF16)
    inj = fi_ref.mm(x, inject)
    g = fi_ref.mm32(u, up).view(m, STREAMS, HIDDEN)
    s = torch.sigmoid(g) * normalized.float()
    mixed = ((((s[:, 0] + s[:, 1]) + s[:, 2]) + s[:, 3]) / STREAMS).to(BF16)
    return HCOutputs(combined.view(m, WIDTH), x, mixed, inj)


def read_weights(model, prefix, inject=True):
    return HCWeights(model.get(prefix + "hc_norm.weight").contiguous(),
                     model.get(prefix + "input_mix_weight_down.weight").contiguous(),
                     model.get(prefix + "block_inject_weight.weight").contiguous() if inject else None,
                     model.get(prefix + "input_mix_weight_up.weight").contiguous())


def make_inputs(embedding, index, generator):
    first = 1000 + index * MAX_M * STREAMS
    x = embedding[first:first + MAX_M * STREAMS].to("cuda").reshape(MAX_M, STREAMS, HIDDEN)
    scale = 1 + 0.1 * torch.arange(STREAMS, device="cuda", dtype=FP32)
    residual = (x.float() * scale[None, :, None]).to(BF16).view(MAX_M, WIDTH)
    block_out = torch.randn((MAX_M, HIDDEN), device="cuda", dtype=FP32, generator=generator) * 0.1
    previous_inj = torch.randn((MAX_M, STREAMS), device="cuda", generator=generator).to(BF16)
    return HCInputs(residual, block_out, previous_inj)


def rows(tensors, begin, end):
    return type(tensors)(*(tensor[begin:end] for tensor in tensors))


def check_outputs(label, actual, expected, pending, inject):
    for field, lhs, rhs in zip(HCOutputs._fields, actual, expected):
        if (field == "combined" and not pending) or (field == "inj" and not inject):
            continue
        lhs, rhs = lhs.view(torch.int16), rhs.view(torch.int16)
        if not torch.equal(lhs, rhs):
            count = int((lhs != rhs).sum().item())
            raise AssertionError(f"{label} {field}: {count}/{lhs.numel()} elements differ bitwise")


def check_case(label, weights, inputs, batched, single):
    inject = weights.inject is not None
    for pending in (False, True):
        context = f"{label} M={batched.m} pending_combine={pending}"
        legacy = batched.legacy(weights, inputs, pending)
        actual = batched.v2(weights, inputs, pending)
        check_outputs(f"{context} legacy parity", actual, legacy, pending, inject)
        if batched.m > 1:
            for row in range(batched.m):
                solo = single.v2(weights, rows(inputs, row, row + 1), pending)
                check_outputs(f"{context} batch invariance row={row}", rows(actual, row, row + 1),
                              solo, pending, inject)


def check_chained_hc(runs, sources, final, seed):
    """Alternate both buffer pairs and consume a pending combine in the final mixer."""
    legacy_slots = (runs.legacy_out, allocate_outputs(runs.m))
    v2_slots = (runs.v2_out, allocate_outputs(runs.m))
    legacy_input = v2_input = seed
    for i, weights in enumerate((*sources[:4], final)):
        slot = i % 2
        pending = i > 0
        inject = weights.inject is not None
        legacy = runs.legacy(weights, legacy_input, pending, out=legacy_slots[slot])
        actual = runs.v2(weights, v2_input, pending, out=v2_slots[slot], write_combined=inject)
        check_outputs(f"chained HC M={runs.m} stage={i}", actual, legacy, pending and inject, inject)
        if inject:
            legacy_input = HCInputs(legacy.combined if pending else legacy_input.residual,
                                    legacy.mixed.float() * 0.25, legacy.inj)
            v2_input = HCInputs(actual.combined if pending else v2_input.residual,
                                actual.mixed.float() * 0.25, actual.inj)


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def graph_us(run, cases):
    """Capture every unique set of addresses once and time only graph replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for weights, inputs in cases[:3]:
            run(weights, inputs)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for weights, inputs in cases:
            run(weights, inputs)

    for _ in range(3):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    repeats = 10
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (repeats * len(cases)))
    return median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    parser.add_argument("fi_kernels_cubin")
    parser.add_argument("hc_v2_cubin")
    parser.add_argument("out", nargs="?", default="test_hc_v2.json", type=Path)
    args = parser.parse_args()

    from cu import Module

    legacy, v2 = Module(args.fi_kernels_cubin), Module(args.hc_v2_cubin)
    model = fi_ref.Weights(args.model_dir)
    names = [f"layers.{layer}.{kind}_hyper_connection." for layer in LAYERS for kind in ("attn", "mlp")]
    sources = [read_weights(model, PREFIX + name) for name in names]
    final = read_weights(model, PREFIX + "hyper_connection_mixer.", inject=False)
    zero_inject = torch.zeros((STREAMS, WIDTH), device="cuda", dtype=BF16)

    weights_bytes = [tensor_bytes(t) for t in sources[0]]
    calls = max(20, math.ceil(3 * G4_L2_BYTES / sum(weights_bytes)),
                1 + G4_L2_BYTES // min(weights_bytes[1], weights_bytes[3]))
    embedding = model.get(PREFIX + "embed_tokens.weight", "cpu")
    generator = torch.Generator(device="cuda").manual_seed(0)
    rotation = [(HCWeights(*(t.clone() for t in sources[i % len(sources)])), make_inputs(embedding, i, generator))
                for i in range(calls)]

    results = {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "weight_layers": names + ["hyper_connection_mixer."],
        "graph_calls": calls,
        "graph_weight_bytes": calls * sum(weights_bytes),
        "graph_down_bytes": calls * weights_bytes[1],
        "graph_up_bytes": calls * weights_bytes[3],
        "legacy_launches_per_call": 3,
        "v2_launches_per_call": 2,
        "torch_reference": "eager ops in a CUDA graph, including the fi_ref FP32 up-weight cast",
        "rows": {},
    }
    print(f"{results['device']}: {calls} calls/graph, {results['graph_weight_bytes'] / 1024**2:.1f} MiB of weights",
          flush=True)
    single = KernelRuns(legacy, v2, 1, zero_inject)
    for m in range(1, MAX_M + 1):
        batched = single if m == 1 else KernelRuns(legacy, v2, m, zero_inject)
        for i, (name, weights) in enumerate(zip(names, sources)):
            check_case(name, weights, rows(rotation[i][1], 0, m), batched, single)
        check_case("final mixer", final, rows(rotation[len(sources)][1], 0, m), batched, single)
        if m in (1, 4):
            check_chained_hc(batched, sources, final, rows(rotation[0][1], 0, m))

        cases = [(weights, rows(inputs, 0, m)) for weights, inputs in rotation]
        current_us = graph_us(batched.legacy, cases)
        v2_us = graph_us(batched.v2, cases)
        check_outputs(f"M={m} graph replay", batched.v2_out, batched.legacy_out, pending=True, inject=True)
        if torch.count_nonzero(batched.arrivals).item():
            raise AssertionError(f"M={m}: incoming-slice counters failed to reset after replay")
        torch_us = graph_us(torch_chain, cases)
        results["rows"][m] = {
            "bitwise": True, "batch_invariant": True, "graph_bitwise": True,
            "graph_input_bytes": calls * sum(tensor_bytes(t) for t in cases[0][1]),
            "legacy_us": current_us, "v2_us": v2_us, "torch_us": torch_us,
        }
        if m in (1, 4):
            results["rows"][m]["chained_bitwise"] = True
        print(f"M={m} bitwise and batch-invariant | legacy {current_us:.2f} us | "
              f"v2 {v2_us:.2f} us | torch {torch_us:.2f} us", flush=True)

    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
