"""c12 lossless-compressed GEMV vs uncompressed gemv_mma on REAL Qwen4 weights: bitwise equality (M = 1..5) and
graph-replay speed (weights rotated over copies so reads come from DRAM). python test_c12.py <model_dir> <cubin> [out]"""
import json, math, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/content/fi")
from cu import Module
import c12, fi_ref

model, cubin = sys.argv[1], sys.argv[2]; out = sys.argv[3] if len(sys.argv) > 3 else "test_c12.json"
mod = Module(cubin); W = fi_ref.Weights(model); P = "model.language_model."
props = torch.cuda.get_device_properties(0); L2 = props.L2_cache_size; SMS = props.multi_processor_count
bf, f32 = torch.bfloat16, torch.float32
res = {"gpu": props.name, "rows": []}
TENS = {"gdn_qkv_L5": P + "layers.5.linear_attn.in_proj_qkv.weight", "gdn_out_L5": P + "layers.5.linear_attn.out_proj.weight",
        "qsa_q_L7": P + "layers.7.self_attn.q_proj.weight", "lm_head": "lm_head.weight"}
REPS = 20


def graph_time(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3): fn(i)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(REPS): fn(i)
    g.replay(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for _ in range(10): g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (10 * REPS)


def choose_gy(tiles, KB):
    gy = 1
    while tiles * gy < 2 * SMS and gy < 16 and (KB // (8 * gy * 2)) >= 1:
        gy *= 2
    return gy


x8 = torch.empty(8, 4096, dtype=bf, device="cuda").uniform_(-1, 1)
for name, tn in TENS.items():
    Wt = W.get(tn); N, K = Wt.shape
    Wp = torch.empty_like(Wt).view(-1)
    mod.launch("permute_mma", (SMS * 8,), (256,), [Wt, Wp, N, K])
    enc = c12.encode(Wp, N, K)
    lossless = c12.verify(enc, Wp, N, K)
    nb16 = N * K * 2
    C = max(1, min(64, math.ceil(3 * L2 / nb16)))
    Wps = [Wp] + [Wp.clone() for _ in range(C - 1)]
    encs = [enc] + [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in enc.items()} for _ in range(C - 1)]
    tiles = N // 16; gy = choose_gy(tiles, K // 16)
    ypart = torch.zeros(gy * 8 * N, dtype=f32, device="cuda")
    smem = 8 * (K + 8) * 2
    for M in range(1, 6):
        x = x8[:M, :K].contiguous()
        y_a = torch.zeros(8, N, dtype=f32, device="cuda"); y_b = torch.zeros(8, N, dtype=f32, device="cuda")

        def run_u(i, y=y_a):
            if gy == 1:
                mod.launch("gemv_mma", (tiles, 1), (256,), [Wps[i % C], x, y, N, K, M], smem=smem)
            else:
                mod.launch("gemv_mma", (tiles, gy), (256,), [Wps[i % C], x, ypart, N, K, M], smem=smem)
                mod.launch("gemv_mma_reduce", ((M * N + 255) // 256,), (256,), [ypart, y, N, M, gy])

        def run_c(i, y=y_b):
            e = encs[i % C]
            args = [e["mant"], e["expn"], e["esc_off"], e["esc_idx"], e["esc_val"], e["e0"], x]
            if gy == 1:
                mod.launch("gemv_mma_c12", (tiles, 1), (256,), args + [y, N, K, M], smem=smem)
            else:
                mod.launch("gemv_mma_c12", (tiles, gy), (256,), args + [ypart, N, K, M], smem=smem)
                mod.launch("gemv_mma_reduce", ((M * N + 255) // 256,), (256,), [ypart, y, N, M, gy])

        run_u(0); run_c(0); torch.cuda.synchronize()
        bitwise = torch.equal(y_a[:M], y_b[:M])
        tu = graph_time(run_u); tc = graph_time(run_c)
        tb = graph_time(lambda i: torch.nn.functional.linear(x, Wt))  # cuBLAS reference (no rotation for 1 GB lm_head)
        r = {"tensor": name, "N": N, "K": K, "M": M, "lossless_roundtrip": lossless, "bitwise_equal_output": bitwise,
             "escape_rate": enc["n_esc"] / (N * K), "bytes_ratio": round(enc["bytes"] / nb16, 4),
             "bf16_mma_us": round(tu, 2), "c12_us": round(tc, 2), "speedup_vs_bf16_mma": round(tu / tc, 3),
             "cublas_us_no_rotation": round(tb, 2)}
        res["rows"].append(r)
        print(f"{name:11s} M={M}: lossless={lossless} bitwise={bitwise} esc={r['escape_rate']:.5f} bytes x{r['bytes_ratio']} | "
              f"bf16 mma {tu:7.1f} us | c12 {tc:7.1f} us | x{r['speedup_vs_bf16_mma']}", flush=True)
    del Wps, encs
json.dump(res, open(out, "w"), indent=1)
