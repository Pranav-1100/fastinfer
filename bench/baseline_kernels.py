"""Baseline timings for the same shapes fi-bench measures, using what vLLM/torch run today:
cuBLAS (torch F.linear) for GEMV and lm_head(+argmax), and vLLM's Triton fused_experts for one MoE layer.
Weights rotate through copies so calls stream from DRAM, like a real decode step. Prints JSON lines."""
import json, sys, time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
POOL = 1 << 30  # bf16 elements (2 GiB)
pool = torch.empty(POOL, dtype=torch.bfloat16, device=dev).uniform_(-0.05, 0.05)
x5 = torch.empty(5, 2048, dtype=torch.bfloat16, device=dev).uniform_(-1, 1)


def timeit(fn, iters):
    for i in range(3):
        fn(i)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for i in range(iters):
        fn(i)
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1000


def out(d):
    print(json.dumps(d), flush=True)


K = 2048
for N in (256, 2048, 4096, 8192):
    sz = N * K; copies = max(1, min(64, POOL // sz))
    Ws = [pool[c * sz:(c + 1) * sz].view(N, K) for c in range(copies)]
    for M in range(1, 6):
        x = x5[:M]
        t = timeit(lambda i: F.linear(x, Ws[i % copies]), 200)
        out({"kernel": "torch_linear", "N": N, "K": K, "M": M, "GBps": round(sz * 2 / t / 1e9, 1), "us": round(t * 1e6, 2)})

V = 248320; sz = V * K
Ws = [pool[c * sz:(c + 1) * sz].view(V, K) for c in range(POOL // sz)]
for M in range(1, 6):
    x = x5[:M]
    t = timeit(lambda i: F.linear(x, Ws[i % len(Ws)]).argmax(-1), 30)
    out({"kernel": "torch_lmhead_argmax", "M": M, "GBps": round(sz * 2 / t / 1e9, 1), "us": round(t * 1e6, 1)})

# vLLM fused MoE (Triton) for one layer: w1 [E, 2I, H] (gate rows then up rows), w2 [E, H, I]
E, H, I, TOPK = 256, 2048, 512, 8
w1 = pool[: E * 2 * I * H].view(E, 2 * I, H)
w2 = pool[E * 2 * I * H: E * 2 * I * H + E * H * I].view(E, H, I)
try:
    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.config import VllmConfig, set_current_vllm_config
    ctx = set_current_vllm_config(VllmConfig())
except Exception as ex:  # noqa: BLE001
    fused_experts = None; ctx = None
    out({"kernel": "vllm_fused_moe", "error": repr(ex)[:300]})
if fused_experts is not None:
    g = torch.Generator(device="cpu").manual_seed(1)
    with ctx:
        for M in range(1, 6):
            sets = []
            for _ in range(32):
                ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(M)]).to(dev, torch.int32)
                w = torch.full((M, TOPK), 1.0 / TOPK, device=dev, dtype=torch.float32)
                sets.append((ids, w, len(torch.unique(ids))))
            try:
                t = timeit(lambda i: fused_experts(x5[:M], w1, w2, sets[i % 32][1], sets[i % 32][0]), 64)
                union = sum(s[2] for s in sets) / 32
                b = union * (2 * I * H + H * I) * 2
                out({"kernel": "vllm_fused_moe", "M": M, "union": union, "GBps": round(b / t / 1e9, 1), "us": round(t * 1e6, 1)})
            except Exception as ex:  # noqa: BLE001
                out({"kernel": "vllm_fused_moe", "M": M, "error": repr(ex)[:300]})
