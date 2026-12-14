"""Fair kernel comparison: ours vs cuBLAS (F.linear) vs vLLM fused_experts, ALL timed by CUDA-graph replay, at the real
Qwen4-35B-A3B decode shapes, with weight copies rotated so every call streams from DRAM (> 3x L2). No host overhead is
measured (the 9 Dec run-1 baselines were host-bound: flat ~495 us MoE / ~20 us GEMV). Correctness of ours is checked
against F.linear in fp32 (rel err) and rows must be bitwise identical across M.
  python fair_kernels.py <cubin> [out.json]"""
import json, math, sys, os
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cu import Module

cubin = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "fair_kernels.json"
mod = Module(cubin)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
dev = "cuda"; bf, f32 = torch.bfloat16, torch.float32
props = torch.cuda.get_device_properties(0)
L2 = props.L2_cache_size; SMS = props.multi_processor_count
REPS = 20  # calls captured per graph
res = {"gpu": props.name, "rows": []}

# real decode shapes (N out, K in): GDN qkv/z/ba/out, QSA q/kv/indexer/o, router, shared gate_up/down, lm_head
SHAPES = {"gdn_qkv": (8192, 2048), "gdn_z": (4096, 2048), "gdn_ba": (64, 2048), "gdn_out": (2048, 4096),
          "qsa_q": (8192, 2048), "qsa_kv": (512, 2048), "qsa_idx": (640, 2048), "qsa_o": (2048, 4096),
          "router": (256, 2048), "shared_gu": (1024, 2048), "shared_down": (2048, 512)}


def graph_time(fn):
    """Capture REPS calls of fn(i) in one CUDA graph; replay; return microseconds per call."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn(i)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(REPS):
            fn(i)
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (10 * REPS)


def copies_for(nbytes):
    return max(2, min(512, math.ceil(3 * L2 / nbytes)))


def choose_gy(tiles, kb8):
    gy = 1
    while tiles * gy < 2 * SMS and gy * 2 <= kb8 and kb8 % (gy * 2) == 0:
        gy *= 2
    return gy


x8 = torch.empty(8, 8192, dtype=bf, device=dev).uniform_(-1, 1)
for name, (N, K) in SHAPES.items():
    nb = N * K * 2; C = copies_for(nb)
    Ws = torch.empty(C, N, K, dtype=bf, device=dev).uniform_(-0.05, 0.05)
    Wp = torch.empty_like(Ws)
    for c in range(C):
        mod.launch("permute_mma", (SMS * 8,), (256,), [Ws[c], Wp[c], N, K])
    tiles = N // 16; gy = choose_gy(tiles, K // 16 // 8)
    ypart = torch.zeros(gy * 8 * N, dtype=f32, device=dev)
    row0 = None
    for M in range(1, 9):
        x = x8[:M, :K].contiguous()
        y = torch.zeros(8, N, dtype=f32, device=dev)

        def ours(i, M=M, x=x, y=y):
            w = Wp[i % C]
            if gy == 1:
                mod.launch("gemv_mma", (tiles, 1), (256,), [w, x, y, N, K, M], smem=8 * (K + 8) * 2)
            else:
                mod.launch("gemv_mma", (tiles, gy), (256,), [w, x, ypart, N, K, M], smem=8 * (K + 8) * 2)
                mod.launch("gemv_mma_reduce", ((M * N + 255) // 256,), (256,), [ypart, y, N, M, gy])

        t_ours = graph_time(ours)
        t_cub = graph_time(lambda i, x=x: F.linear(x, Ws[i % C]))
        # correctness (copy 0) and batch invariance of row 0
        ours(0); torch.cuda.synchronize()
        ref = F.linear(x.float(), Ws[0].float())
        err = float((y[:M] - ref).abs().max() / ref.abs().max())
        inv = True
        if M == 1:
            row0 = y[0].clone()
        else:
            inv = torch.equal(row0, y[0])
        r = {"shape": name, "N": N, "K": K, "M": M, "gy": gy, "ours_us": round(t_ours, 2), "cublas_us": round(t_cub, 2),
             "ours_GBps": round(nb / t_ours / 1e3, 0), "cublas_GBps": round(nb / t_cub / 1e3, 0),
             "speedup": round(t_cub / t_ours, 2), "rel_err": err, "batch_invariant": inv}
        res["rows"].append(r)
        print(f"{name:11s} M={M} ours {t_ours:6.2f} us ({r['ours_GBps']:5.0f} GB/s) | cuBLAS {t_cub:6.2f} us "
              f"({r['cublas_GBps']:5.0f} GB/s) | x{r['speedup']:.2f} | err {err:.1e} inv={inv}", flush=True)
    del Ws, Wp

# MoE: ours (router+union+gate_up+down+combine, all on GPU) vs vLLM fused_experts (+ torch softmax/topk), graph replay
E, H, I = 256, 2048, 512
LAYERS = max(2, math.ceil(3 * L2 / (E * 3 * H * I * 2)))  # rotate whole layers so experts come from DRAM
gu = torch.empty(LAYERS, E, 2 * I, H, dtype=bf, device=dev).uniform_(-0.05, 0.05)
dn = torch.empty(LAYERS, E, H, I, dtype=bf, device=dev).uniform_(-0.05, 0.05)
try:
    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.config import VllmConfig, set_current_vllm_config
    vctx = lambda: set_current_vllm_config(VllmConfig())  # fresh context manager per use
except Exception as ex:  # noqa: BLE001
    fused_experts = None; print("no vLLM:", repr(ex)[:200])
for M in range(1, 6):
    xm = (x8[:M, :H] * 2).contiguous()
    rl = torch.empty(M, 256, dtype=bf, device=dev).normal_()
    ids = torch.empty(M, 8, dtype=torch.int32, device=dev); wts = torch.empty(M, 8, dtype=f32, device=dev)
    uexp = torch.empty(64, dtype=torch.int32, device=dev); umask = torch.empty(64, dtype=torch.int32, device=dev)
    nu = torch.empty(1, dtype=torch.int32, device=dev)
    h = torch.empty(8 * M * M * I, dtype=bf, device=dev); part = torch.zeros(M * 8 * H, dtype=f32, device=dev)
    o = torch.empty(M, H, dtype=f32, device=dev)

    def ours(i, M=M):
        L = i % LAYERS
        mod.launch("moe_router_topk", (1,), (256,), [rl, M, ids, wts, uexp, umask, nu])
        mod.launch(f"moe_gate_up_dyn_m{M}", (8 * M, I // 16), (256,), [gu[L], xm, uexp, umask, nu, h, H, I], smem=M * H * 4)
        mod.launch(f"moe_down_dyn_m{M}", (8 * M, H // 32), (256,), [dn[L], h, uexp, umask, nu, ids, wts, part, H, I, 8])
        mod.launch("moe_combine", ((M * H + 255) // 256,), (256,), [part, o, M, H, 8])

    t_ours = graph_time(ours)
    t_v = None
    if fused_experts is not None:
        def vl(i, M=M):
            pr = torch.softmax(rl.float(), -1); tv, ti = torch.topk(pr, 8, -1)
            fused_experts(xm, gu[i % LAYERS], dn[i % LAYERS], tv / tv.sum(-1, keepdim=True), ti.to(torch.int32))
        try:
            with vctx():
                t_v = graph_time(vl)
        except Exception as ex:  # noqa: BLE001
            print("fused_experts not graph-capturable:", repr(ex)[:200])
    nu_v = int(nu.item())
    b = nu_v * 3 * H * I * 2
    r = {"shape": "moe_layer", "M": M, "union": nu_v, "ours_us": round(t_ours, 1), "ours_GBps": round(b / t_ours / 1e3),
         "vllm_us": None if t_v is None else round(t_v, 1), "speedup": None if t_v is None else round(t_v / t_ours, 2)}
    res["rows"].append(r)
    print(f"moe_layer M={M} union {nu_v}: ours {t_ours:6.1f} us ({r['ours_GBps']} GB/s) | vLLM fused_experts "
          f"{r['vllm_us']} us | x{r['speedup']}", flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
