"""Dense QSA on real layer-3 weights, from projected Q/K/V through the gate.

Usage: python test_qsa.py <model_dir> <cubin_of_qsa.cu> [out.json]
Timings use CUDA graph replay with resident inputs and a fixed KV prefix.
"""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # VM layout: /content/fi/fi_ref.py
import fi_ref

HEADS, KV_HEADS, D, TILE = 16, 2, 256, 32
DEV = "cuda"
HISTORY_LENGTHS = (31, 40, 300, 1500)  # 31 also makes the M=4 batch cross a split boundary.


def same_bits(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


def max_ulps(x, y):
    def ordered(t):
        bits = t.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    return int((ordered(x) - ordered(y)).abs().max())


def make_cache(history, rows):
    cache = tuple(h.new_empty((len(h) + rows, KV_HEADS, D)) for h in history)
    for c, h in zip(cache, history):
        c[:len(h)].copy_(h)
    return cache


def kernel_decode(mod, projected, norms, p0, cache):
    q2, kk, vv = projected
    rows = len(q2)
    splits = (p0 + rows + TILE - 1) // TILE
    q = q2.new_empty((rows, HEADS, D))
    gate = torch.empty_like(q)
    out = q2.new_empty((rows, HEADS * D))
    stats = torch.empty((rows, HEADS, splits, 2), device=DEV, dtype=torch.float32)
    acc = torch.empty((rows, HEADS, splits, D), device=DEV, dtype=torch.float32)
    kc, vc = cache

    def run():
        mod.launch("qsa_prep", (HEADS + KV_HEADS, rows), (32,),
                   [q2, kk, vv, *norms, p0, q, gate, kc, vc])
        mod.launch("qsa_attn_split", (HEADS, splits, rows), (128,), [q, kc, vc, p0, stats, acc])
        mod.launch("qsa_merge", (HEADS, rows), (D,), [stats, acc, gate, p0, splits, out])

    return run, (out, q, gate)


def reference_decode(ref, projected, norms, history):
    """Ref.qsa's per-row/per-head math, stopping before o_proj."""
    q2, kk, vv = projected
    q_norm, k_norm = norms
    keys, values = (list(h.unbind()) for h in history)
    outputs, queries = [], []
    for row, (q2_row, k, v) in enumerate(zip(q2, kk, vv)):
        pos = len(history[0]) + row
        q, gate = q2_row.view(HEADS, 2 * D).split(D, dim=-1)
        q = ref.rope(fi_ref.b16(fi_ref.gemma_rms(q, q_norm)), pos)
        k = ref.rope(fi_ref.b16(fi_ref.gemma_rms(k.view(KV_HEADS, D), k_norm)), pos)
        keys.append(k)
        values.append(v.view(KV_HEADS, D))
        K, V = torch.stack(keys).float(), torch.stack(values).float()
        out = []
        for h in range(HEADS):
            j = h // (HEADS // KV_HEADS)
            scores = (K[:, j, :] @ q[h].float()) * (D ** -0.5)
            probs = torch.softmax(scores, 0)
            o = fi_ref.b16(probs @ V[:, j, :])
            out.append(fi_ref.b16(o.float() * torch.sigmoid(gate[h].float())))
        outputs.append(torch.cat(out))
        queries.append(q)
    return torch.stack(outputs), torch.stack(queries), torch.stack(keys[-len(q2):])


def torch_decode(projected, norms, p0, cache):
    """Vectorized PyTorch baseline with the same BF16 boundaries and causal mask."""
    q2, kk, vv = projected
    q_norm, k_norm = norms
    rows = len(q2)
    heads_per_kv = HEADS // KV_HEADS
    stop = p0 + rows
    kc, vc = cache
    pos = torch.arange(p0, stop, device=DEV)
    i = torch.arange(32, device=DEV, dtype=torch.float32)
    base = torch.full((), 1e7, device=DEV, dtype=torch.float32)
    theta = pos.float()[:, None, None] * (1.0 / torch.pow(base, 2 * i / 64))  # vLLM inv_freq form
    c, s = fi_ref.b16(theta.cos()).float(), fi_ref.b16(theta.sin()).float()

    def norm_rope(x, w):
        x = fi_ref.b16(fi_ref.gemma_rms(x, w))
        x1, x2 = x[..., :32].float(), x[..., 32:64].float()
        return torch.cat((fi_ref.b16(x1 * c - x2 * s), fi_ref.b16(x2 * c + x1 * s), x[..., 64:]), -1)

    q, gate = q2.view(rows, HEADS, 2 * D).split(D, dim=-1)
    q = norm_rope(q, q_norm)
    kc[p0:stop].copy_(norm_rope(kk.view(rows, KV_HEADS, D), k_norm))
    vc[p0:stop].copy_(vv.view(rows, KV_HEADS, D))
    q = q.view(rows, KV_HEADS, heads_per_kv, D).transpose(0, 1).reshape(KV_HEADS, -1, D)
    scores = torch.bmm(q.float(), kc[:stop].permute(1, 2, 0).float()) * (D ** -0.5)
    scores = scores.view(KV_HEADS, rows, heads_per_kv, stop)
    future = torch.arange(stop, device=DEV)[None, :] > pos[:, None]
    scores = scores.masked_fill(future[None, :, None, :], -torch.inf)
    probs = scores.softmax(-1).reshape(KV_HEADS, -1, stop)
    o = fi_ref.b16(torch.bmm(probs, vc[:stop].transpose(0, 1).float()))
    o = o.view(KV_HEADS, rows, heads_per_kv, D).transpose(0, 1).reshape(rows, HEADS, D)
    return fi_ref.b16(o.float() * gate.float().sigmoid()).reshape(rows, HEADS * D)


def graph_us(fn):
    calls, replays = 20, 10
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (calls * replays)


def check_batch(mod, ref, projected, norms, history):
    p0 = len(history[0])
    rows = len(projected[0])
    expected, q_ref, k_ref = reference_decode(ref, projected, norms, history)
    cache = make_cache(history, rows)
    run, result = kernel_decode(mod, projected, norms, p0, cache)
    run()
    out, q, gate = result

    repeat_cache = make_cache(history, rows)
    repeat, repeat_result = kernel_decode(mod, projected, norms, p0, repeat_cache)
    repeat()
    deterministic = all(same_bits(x, y) for x, y in zip(result + cache, repeat_result + repeat_cache))

    step_cache = make_cache(history, rows)
    singles = []
    for row in range(rows):
        step_input = tuple(x[row:row + 1] for x in projected)
        step, step_result = kernel_decode(mod, step_input, norms, p0 + row, step_cache)
        step()
        singles.append(step_result)
    batch_invariant = all(same_bits(x, torch.cat(steps)) for x, steps in zip(result, zip(*singles)))
    batch_invariant &= all(same_bits(x, y) for x, y in zip(cache, step_cache))

    gate_expected = projected[0].view(rows, HEADS, 2 * D)[..., D:]
    copies_exact = same_bits(gate, gate_expected) and same_bits(cache[1][p0:], projected[2].view(rows, KV_HEADS, D))
    copies_exact &= all(same_bits(c[:p0], h) for c, h in zip(cache, history))

    timings = {}
    torch_error = {}
    for m in (1, rows):
        inputs = tuple(x[:m] for x in projected)
        kernel_run, _ = kernel_decode(mod, inputs, norms, p0, make_cache(history, m))
        torch_cache = make_cache(history, m)

        def baseline():
            return torch_decode(inputs, norms, p0, torch_cache)

        torch_error[m] = float((baseline().float() - expected[:m].float()).abs().max())
        timings[m] = {"kernel_us": graph_us(kernel_run), "torch_us": graph_us(baseline)}

    max_abs = float((out.float() - expected.float()).abs().max())
    # ULP counts can grow near zero from cancellation across FP32 reduction
    # orders. Also bound peak absolute error relative to the output magnitude.
    limit = 0.02 * float(expected.float().abs().max())
    assert p0 + 8 <= 2051, "dense QSA kernels are only valid up to 2051 tokens (MAX_SPLITS); caller must guard"
    return {
        "history_tokens": p0,
        "max_ulp_out": max_ulps(out, expected),
        "max_abs_out": max_abs,
        "max_ulp_q": max_ulps(q, q_ref),
        "max_ulp_k": max_ulps(cache[0][p0:], k_ref),
        "deterministic": deterministic,
        "batch_invariant": batch_invariant,
        "copies_exact": copies_exact,
        "within_tolerance": max_abs <= limit and all(err <= limit for err in torch_error.values()),
        # stricter gates (the 2%-of-max tolerance alone is too loose): q/k paths must be within 1 bf16 ulp
        "q_k_within_1ulp": max_ulps(q, q_ref) <= 1 and max_ulps(cache[0][p0:], k_ref) <= 1,
        "torch_max_abs_out": torch_error,
        "timings_by_batch": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("cubin")
    parser.add_argument("out", nargs="?")
    args = parser.parse_args()

    from cu import Module

    with torch.inference_mode():
        mod = Module(args.cubin)
        ref = object.__new__(fi_ref.Ref)  # Only load layer 3 and the input embeddings.
        ref.W = fi_ref.Weights(args.model_dir)
        ref.P = "model.language_model."
        layer = 3
        pfx = ref.P + f"layers.{layer}.self_attn."
        ref.kc, ref.vc = {layer: []}, {layer: []}
        emb = ref.W.get(ref.P + "embed_tokens.weight", "cpu")
        a_ins = emb[2000:2000 + 12 * 13:13].to(DEV) * 3
        norms = tuple(ref.W.get(pfx + name + ".weight").contiguous() for name in ("q_norm", "k_norm"))
        projections = [ref.W.get(pfx + name + ".weight") for name in ("q_proj", "k_proj", "v_proj")]
        projected = tuple(torch.stack([fi_ref.mm(a, w) for a in a_ins[-4:]]) for w in projections)
        results = []
        for length in HISTORY_LENGTHS:
            print(f"QSA with {length} history tokens", flush=True)
            for pos in range(len(ref.kc[layer]), length):
                ref.p = pos
                ref.qsa(layer, a_ins[pos % 8])
            history = torch.stack(ref.kc[layer]), torch.stack(ref.vc[layer])
            result = check_batch(mod, ref, projected, norms, history)
            print(json.dumps(result), flush=True)
            results.append(result)

    if args.out:
        Path(args.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "cases": results}, indent=2) + "\n")
    checks = ("deterministic", "batch_invariant", "copies_exact", "within_tolerance", "q_k_within_1ulp")
    if any(not result[key] for result in results for key in checks):
        raise SystemExit("QSA correctness check failed")


if __name__ == "__main__":
    main()
