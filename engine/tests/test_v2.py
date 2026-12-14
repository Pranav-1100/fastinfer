"""Strict-BF16 V2 parity and cold-weight CUDA graph benchmarks on Qwen4-35B-A3B.

Run from any directory:
    python test_v2.py <model_dir> <old_cubin> <v2_cubin> [out.json]

Build fi_kernels_v2.cu with nvcc -O3 -cubin -arch=sm_80 or
-gencode arch=compute_120a,code=sm_120a. Use the matching legacy cubin and
the default precise math flags. vLLM is optional. A missing baseline is
recorded in JSON and leaves its performance target unevaluated.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import c12
from cu import Module
import fi_ref

BF16, FP32 = torch.bfloat16, torch.float32
DEVICE = "cuda"
MIB = 2**20
P = "model.language_model."
GDN = P + "layers.0.linear_attn."
QSA = P + "layers.7.self_attn."
MOE = P + "layers.0.mlp."
H, I, TOPK = 2048, 512, 8
DENSE = {
    "gdn_qkv": (GDN + "in_proj_qkv.weight",),
    "gdn_z": (GDN + "in_proj_z.weight",),
    "gdn_ba": (GDN + "in_proj_b.weight", GDN + "in_proj_a.weight"),
    "gdn_out": (GDN + "out_proj.weight",),
    "qsa_q": (QSA + "q_proj.weight",),
    "qsa_kv": (QSA + "k_proj.weight",),
    "qsa_idx": (QSA + "indexer.index_qk_proj.weight",),
    "qsa_o": (QSA + "o_proj.weight",),
    "router": (MOE + "gate.weight",),
    "shared_gu": (MOE + "shared_expert.gate_proj.weight", MOE + "shared_expert.up_proj.weight"),
    "shared_down": (MOE + "shared_expert.down_proj.weight",),
    "lm_head": ("lm_head.weight",),
}


def empty(shape, dtype):
    return torch.empty(shape, dtype=dtype, device=DEVICE)


def check_bits(label, a, b):
    """Compare storage bits, including signed zeros and NaN payloads."""
    integer = {BF16: torch.int16, FP32: torch.int32}.get(a.dtype, a.dtype)
    assert a.shape == b.shape and a.dtype == b.dtype, label
    av, bv = a.contiguous().view(integer), b.contiguous().view(integer)
    if not torch.equal(av, bv):
        raise AssertionError(f"{label}: {int((av != bv).sum())}/{a.numel()} elements differ bitwise")


def graph_time(fn, rotation):
    """Every address in the rotation appears in the graph, including at replay boundaries."""
    calls = rotation * math.ceil(20 / rotation)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(3):
            fn(i % rotation)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(calls):
            fn(i % rotation)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (10 * calls)


def copies_for(nbytes, l2_bytes):
    return min(512, max(1, math.ceil(3 * l2_bytes / nbytes)))


def rotate(tensor, copies):
    return [tensor] + [tensor.clone() for _ in range(copies - 1)]


def legacy_gy(tiles, kb, sms):
    """The legacy fair_kernels.py split, used verbatim by both math paths."""
    gy = 1
    kb8 = kb // 8
    while tiles * gy < 2 * sms and gy * 2 <= kb8 and kb8 % (gy * 2) == 0:
        gy *= 2
    return gy


def report(results, row):
    results["rows"].append(row)
    timings = " | ".join(f"{k} {v:.2f}" for k, v in row.items() if k.endswith("_us") and v is not None)
    print(f"{row['shape']:14s} M={row['M']} | {timings}", flush=True)


def dense_test(name, weight, x8, old, new, sms, l2, peak, results, benchmark=True):
    N, K = weight.shape
    tiles = math.ceil(N / 16)
    gy = legacy_gy(tiles, K // 16, sms)
    nb = N * K * 2
    tiny = nb <= MIB
    # Leave early dense shapes as independent CTAs. Use grid-stride tiles only for very large N.
    grid_x = 8 * sms if tiles >= 16 * sms else tiles
    packed_old = empty((tiles * 16 * K,), BF16)
    packed_new = torch.empty_like(packed_old)
    padded = weight if N == tiles * 16 else F.pad(weight, (0, 0, 0, tiles * 16 - N))
    old.launch("permute_mma", (sms * 8,), (256,), [padded, packed_old, tiles * 16, K])
    new.launch("permute_mma_v2", (sms * 8,), (256,), [weight, packed_new, N, K])
    check_bits(f"{name} permutation", packed_old, packed_new)
    enc = c12.encode(packed_new, N, K)
    if not c12.verify(enc, packed_new, N, K):
        raise AssertionError(f"{name} c12 lossless round trip")
    del packed_old

    copies = copies_for(min(nb, enc["bytes"]), l2) if benchmark else 1
    raw, packed = rotate(weight, copies), rotate(packed_new, copies)
    keys = ("mant", "expn", "esc_off", "esc_idx", "esc_val", "e0")
    encoded = [[enc[k] if c == 0 or k == "e0" else enc[k].clone() for k in keys] for c in range(copies)]
    partial = empty((gy * 8, N), FP32)
    out = {key: empty((8, N), FP32) for key in ("old", "old_c12", "new", "new_c12")}
    x8 = x8[:, :K].contiguous()

    def run(key, index, x, M):
        is_old, is_c12 = key.startswith("old"), key.endswith("c12")
        module = old if is_old else new
        args = encoded[index] if is_c12 else [packed[index]]
        suffix = "_c12" if is_c12 else ""
        y = out[key]
        if not is_old and tiny:
            module.launch("gemv_mma2" + suffix + "_tiny", (tiles * 8,), (512,),
                          args + [x, y, N, K, M, gy], smem=gy * 8 * 4 * 16)
            return
        base = "gemv_mma" if is_old else "gemv_mma2"
        smem = 8 * (K + 8) * 2 if is_old else 0
        module.launch(base + suffix, (tiles if is_old else grid_x, gy), (256,),
                      args + [x, y if gy == 1 else partial, N, K, M], smem=smem)
        if gy > 1:
            module.launch(base + "_reduce", (math.ceil(M * N / 256),), (256,), [partial, y, N, M, gy])

    # Use each of the eight inputs in a standalone M=1 launch as well as in every prefix batch.
    single = {key: [] for key in ("new", "new_c12")}
    for token in range(8):
        for key, expected in single.items():
            # A row view stays aligned because K is a multiple of 16.
            run(key, 0, x8[token:token + 1], 1)
            expected.append(out[key][0].clone())
    for M in range(1, 9):
        for key in out:
            run(key, 0, x8, M)
        check_bits(f"{name} M={M} old/new", out["old"][:M], out["new"][:M])
        check_bits(f"{name} M={M} old c12/new c12", out["old_c12"][:M], out["new_c12"][:M])
        check_bits(f"{name} M={M} BF16/c12", out["new"][:M], out["new_c12"][:M])
        for key, expected in single.items():
            check_bits(f"{name} M={M} {key} batched/singles", out[key][:M], torch.stack(expected[:M]))
        if not benchmark or M > 5:
            continue
        timings = {key + "_us": graph_time(lambda i: run(key, i, x8, M), copies) for key in out}
        timings["cublas_us"] = graph_time(lambda i: F.linear(x8[:M], raw[i]), copies)
        bw = nb / (timings["new_us"] * 1000)
        speedup = timings["new_us"] / timings["new_c12_us"]
        report(results, {
            "shape": name, "N": N, "K": K, "M": M, "legacy_gy": gy, "tiny": tiny,
            "copies": copies, "bf16_bytes_per_call": nb, "c12_bytes_per_call": enc["bytes"],
            "c12_escape_count": enc["n_esc"], "bitwise": True, **timings,
            "old_GBps": nb / (timings["old_us"] * 1000), "new_GBps": bw,
            "cublas_GBps": nb / (timings["cublas_us"] * 1000),
            "c12_GBps": enc["bytes"] / (timings["new_c12_us"] * 1000),
            "c12_speedup_vs_new_bf16": speedup,
            "target_bandwidth_met": bw >= 0.85 * peak if nb >= 8 * MIB else None,
            "target_tiny_latency_met": timings["new_us"] <= 4.0 if tiny else None,
            "target_c12_speedup_met": speedup >= 1.2 if nb >= 8 * MIB else None,
        })


class MoeRun:
    def __init__(self, module, v2, x, logits):
        self.module, self.v2, self.x, self.logits = module, v2, x, logits
        self.M = len(x)
        M = self.M
        self.ids, self.weights = empty((M, TOPK), torch.int32), empty((M, TOPK), FP32)
        self.experts, self.masks = empty((8 * M,), torch.int32), empty((8 * M,), torch.int32)
        self.count = empty((1,), torch.int32)
        self.h = empty((8 * M, M, I), BF16).fill_(float("nan"))
        self.part = empty((M, TOPK, H), FP32).fill_(float("nan"))
        self.out = empty((M, H), FP32)

    def router(self):
        name = "moe_router_topk_v2" if self.v2 else "moe_router_topk"
        self.module.launch(name, (1,), (256,), [self.logits, self.M, self.ids, self.weights,
                                               self.experts, self.masks, self.count])

    def run(self, gu, dn):
        self.router()
        M = self.M
        route = [self.experts, self.masks, self.count]
        down = [dn, self.h, *route, self.ids, self.weights, self.part]
        if self.v2:
            self.module.launch("moe_gate_up_dyn_v2", (I // 4, 8 * M), (256,), [gu, self.x, *route, self.h, M])
            self.module.launch("moe_down_dyn_v2", (H // 8, 8 * M), (128,), down + [M])
            self.module.launch("moe_combine_v2", (math.ceil(M * H / 256),), (256,), [self.part, self.out, M])
        else:
            self.module.launch(f"moe_gate_up_dyn_m{M}", (8 * M, I // 16), (256,),
                               [gu, self.x, *route, self.h, H, I], smem=M * H * 4)
            self.module.launch(f"moe_down_dyn_m{M}", (8 * M, H // 32), (256,), down + [H, I, TOPK])
            self.module.launch("moe_combine", (math.ceil(M * H / 256),), (256,), [self.part, self.out, M, H, TOPK])


def vllm_baseline():
    try:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.fused_moe import fused_experts
    except Exception as exc:
        return None, None, repr(exc)
    return fused_experts, lambda: set_current_vllm_config(VllmConfig()), None


def moe_test(weights, x8, old, new, l2, results):
    gu, dn, gate = (weights.get(MOE + k) for k in ("experts.gate_up_proj", "experts.down_proj", "gate.weight"))
    x8 = x8[:, :H].contiguous()
    logits = F.linear(x8, gate)
    expert_bytes = (gu[0].numel() + dn[0].numel()) * gu.element_size()
    copies = copies_for(TOPK * expert_bytes, l2)
    gus, dns = rotate(gu, copies), rotate(dn, copies)
    fused_experts, vllm_context, import_error = vllm_baseline()

    # Exercise identical routes across tokens as well as the real routing, including exact top-k ties.
    tied = torch.zeros_like(logits)
    for M in range(1, 9):
        a, b = MoeRun(old, False, x8[:M], tied[:M]), MoeRun(new, True, x8[:M], tied[:M])
        a.router()
        b.router()
        check_bits(f"MoE M={M} tied routing ids", a.ids, b.ids)
        check_bits(f"MoE M={M} tied routing weights", a.weights, b.weights)
        check_bits(f"MoE M={M} tied routing count", a.count, b.count)
        check_bits(f"MoE M={M} tied routing experts", a.experts[:TOPK], b.experts[:TOPK])
        check_bits(f"MoE M={M} tied routing masks", a.masks[:TOPK], b.masks[:TOPK])

    singles = []
    for m in range(8):
        a = MoeRun(old, False, x8[m:m + 1], logits[m:m + 1])
        a.run(gu, dn)
        singles.append(a)

    for M in range(1, 9):
        a, b = MoeRun(old, False, x8[:M], logits[:M]), MoeRun(new, True, x8[:M], logits[:M])
        b.run(gu, dn)
        if M <= 5:
            a.run(gu, dn)
        else:
            a.router()  # the legacy cubin exports expert kernels for M=1..5 only
        n = int(a.count.item())
        for key in ("ids", "weights", "count"):
            check_bits(f"MoE M={M} {key}", getattr(a, key), getattr(b, key))
        for key in ("experts", "masks"):
            check_bits(f"MoE M={M} {key}", getattr(a, key)[:n], getattr(b, key)[:n])
        if M <= 5:
            for key in ("h", "part", "out"):
                check_bits(f"MoE M={M} {key}", getattr(a, key), getattr(b, key))
        positions = {e: idx for idx, e in enumerate(b.experts[:n].tolist())}
        for m, single in enumerate(singles[:M]):
            for key in ("ids", "weights", "part", "out"):
                check_bits(f"MoE M={M} token {m} standalone {key}", getattr(single, key)[0], getattr(b, key)[m])
            indices = [positions[e] for e in single.experts[:TOPK].tolist()]
            check_bits(f"MoE M={M} token {m} standalone h", single.h[:TOPK, 0], b.h[indices, m])
        if M > 5:
            continue

        # Match the actual selected weight bytes, and keep graph lengths symmetric between paths.
        rotation = copies_for(n * expert_bytes, l2)
        old_us = graph_time(lambda i: a.run(gus[i], dns[i]), rotation)
        new_us = graph_time(lambda i: b.run(gus[i], dns[i]), rotation)
        vllm_us, vllm_error = None, import_error
        if fused_experts is not None:
            try:
                with vllm_context():
                    vllm_us = graph_time(lambda i: fused_experts(b.x, gus[i], dns[i], b.weights, b.ids), rotation)
            except Exception as exc:
                vllm_error = repr(exc)
        row = {"shape": "moe_layer", "M": M, "union": n, "copies": rotation,
               "weight_bytes_per_call": n * expert_bytes, "bitwise": True, "old_us": old_us, "new_us": new_us,
               "vllm_fused_experts_us": vllm_us, "vllm_error": vllm_error,
               "target_moe_latency_met": new_us <= 1.2 * vllm_us if M == 1 and vllm_us is not None else None}
        report(results, row)


class GdnRun:
    def __init__(self, module, v2, params, inputs):
        self.module, self.v2 = module, v2
        self.w, self.A_log, self.dt_bias, self.norm_w = params
        self.qkv, self.z, self.a, self.b = inputs
        self.M = len(self.qkv)
        self.u = empty((self.M, 8192), BF16)
        self.pre_norm = empty((self.M, 4096), BF16)
        self.n = empty((self.M, 4096), BF16)
        self.conv_out = empty((8192, 3), BF16)
        self.state_out = empty((32, 128, 128), FP32)

    def conv(self, conv_in):
        name, block = ("gdn_conv_v2", 64) if self.v2 else ("gdn_conv", 256)
        self.module.launch(name, (8192 // block,), (block,),
                           [self.qkv, self.w, conv_in, self.conv_out, self.u, self.M])

    def recur(self, state_in):
        if self.v2:
            self.module.launch("gdn_recur_v2", (8, 32), (128,),
                               [self.u, self.a, self.b, self.A_log, self.dt_bias, state_in,
                                self.state_out, self.pre_norm, self.M])
        else:
            self.module.launch("gdn_recur", (32,), (256,),
                               [self.u, self.z, self.a, self.b, self.A_log, self.dt_bias, self.norm_w,
                                state_in, self.state_out, self.n, self.M])

    def norm(self):
        self.module.launch("gdn_norm_v2", (32, self.M), (32,),
                           [self.pre_norm, self.z, self.norm_w, self.n])

    def recur_norm(self, state_in):
        self.recur(state_in)
        if self.v2:
            self.norm()

    def run(self, state_in, conv_in):
        self.conv(conv_in)
        self.recur_norm(state_in)


def gdn_test(weights, x8, old, new, sms, l2, results):
    x = x8[:, :H].contiguous()
    inputs = tuple(F.linear(x, weights.get(GDN + f"in_proj_{name}.weight")) for name in ("qkv", "z", "a", "b"))
    params = tuple(weights.get(GDN + name) for name in ("conv1d.weight", "A_log", "dt_bias", "norm.weight"))
    # Nonzero starting states. Keep the same starting point for every prefix.
    state = empty((32, 128, 128), FP32).normal_(std=0.02)
    conv_state = empty((8192, 3), BF16).normal_(std=0.1)
    copies = copies_for(state.numel() * state.element_size(), l2)
    states, conv_states = rotate(state, copies), rotate(conv_state, copies)

    s, c = state, conv_state
    singles, prefixes = [], []
    for m in range(8):
        single = GdnRun(new, True, params, tuple(t[m:m + 1] for t in inputs))
        single.run(s, c)
        s, c = single.state_out, single.conv_out
        singles.append(single)
        prefixes.append((s, c))

    for M in range(1, 9):
        a, b = (GdnRun(module, v2, params, tuple(t[:M] for t in inputs))
                for module, v2 in ((old, False), (new, True)))
        a.run(state, conv_state)
        b.run(state, conv_state)
        for key in ("u", "conv_out", "state_out", "n"):
            check_bits(f"GDN M={M} {key}", getattr(a, key), getattr(b, key))
        for key in ("u", "pre_norm", "n"):
            check_bits(f"GDN M={M} {key} sequential", getattr(b, key),
                       torch.cat([getattr(single, key) for single in singles[:M]]))
        check_bits(f"GDN M={M} conv state sequential", b.conv_out, prefixes[M - 1][1])
        check_bits(f"GDN M={M} recurrent state sequential", b.state_out, prefixes[M - 1][0])
        if M > 5:
            continue
        report(results, {
            "shape": "gdn_layer", "M": M, "bitwise": True, "state_copies": copies,
            "old_us": graph_time(lambda i: a.run(states[i], conv_states[i]), copies),
            "new_us": graph_time(lambda i: b.run(states[i], conv_states[i]), copies),
            "old_recur_norm_us": graph_time(lambda i: a.recur_norm(states[i]), copies),
            "new_recur_norm_us": graph_time(lambda i: b.recur_norm(states[i]), copies),
            "new_recur_only_us": graph_time(lambda i: b.recur(states[i]), copies),
            "new_norm_only_us": graph_time(lambda _i: b.norm(), 1),
            "old_recur_blocks": 32, "new_recur_blocks": 256,
            "new_recur_blocks_per_sm": 256 / sms, "target_recur_grid_met": 256 >= sms,
        })


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("old_cubin")
    parser.add_argument("v2_cubin")
    parser.add_argument("out", nargs="?", default="test_v2.json", type=Path)
    args = parser.parse_args()

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    gpu_config = {(8, 0): (1760, 40 * MIB), (12, 0): (1524, 128 * MIB)}
    peak, fallback_l2 = gpu_config[(props.major, props.minor)]
    l2 = getattr(props, "L2_cache_size", fallback_l2) or fallback_l2
    sms = props.multi_processor_count
    old, new = Module(args.old_cubin), Module(args.v2_cubin)
    weights = fi_ref.Weights(args.model_dir)
    emb = weights.get(P + "embed_tokens.weight", device="cpu")
    x8 = torch.cat((emb[2000:2104:13], emb[3000:3104:13]), dim=1).to(DEVICE) * 3
    results = {"gpu": props.name, "sms": sms, "l2_bytes": l2, "measured_read_GBps": peak,
               "correctness_batch_sizes": list(range(1, 9)), "rows": []}

    # Padded N and nondivisible K-slices with multiple escaped exponents, including both signs.
    stress = empty((31, 304), BF16).uniform_(-0.1, 0.1)
    stress[0, ::17] = 2.0**-50
    stress[-1, ::19] = -(2.0**30)
    dense_test("edge_tail", stress, x8, old, new, sms, l2, peak, results, benchmark=False)
    for name, tensor_names in DENSE.items():
        tensors = [weights.get(key).contiguous() for key in tensor_names]
        weight = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
        dense_test(name, weight, x8, old, new, sms, l2, peak, results)
    moe_test(weights, x8, old, new, l2, results)
    gdn_test(weights, x8, old, new, sms, l2, results)

    results["bitwise_checks_passed"] = True
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Passed all bitwise checks for M=1..8. Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
