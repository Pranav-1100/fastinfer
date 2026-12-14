"""Fused hyper-connection kernels vs the from-spec PyTorch reference (fi_ref), on REAL layer weights.
Reports max error in bf16 ulps, bitwise determinism, batch invariance, and time vs the torch op chain.
  python test_hc.py <model_dir> <cubin> [out.json]"""
import json, sys, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content/fi")
from cu import Module
import fi_ref

model, cubin = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "test_hc.json"
W = fi_ref.Weights(model)
ref = object.__new__(fi_ref.Ref); ref.W = W
P = "model.language_model.layers.0.attn_hyper_connection."
wn, Wd, Wi, Wu = (W.get(P + n) for n in ("hc_norm.weight", "input_mix_weight_down.weight",
                                          "block_inject_weight.weight", "input_mix_weight_up.weight"))
mod = Module(cubin)
torch.manual_seed(0)
emb = W.get("model.language_model.embed_tokens.weight")
results = {}


def ulps(a, b):  # distance in bf16 ulps between two bf16 tensors
    ia = a.view(torch.int16).to(torch.int32); ib = b.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia); ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs().max().item()


def fused(X, M):
    Xn = torch.empty(M, 8192, dtype=torch.bfloat16, device="cuda")
    part = torch.zeros(32, 8, 260, dtype=torch.float32, device="cuda")
    y = torch.empty(M, 2048, dtype=torch.bfloat16, device="cuda")
    inj = torch.empty(M, 4, dtype=torch.bfloat16, device="cuda")
    mod.launch("hc_norm_down", (32, 4), (256,), [X, wn, Wd, Wi, Xn, part, M])
    mod.launch("hc_up_mix", (128,), (256,), [part, Wu, Xn, y, inj, M])
    return Xn, y, inj


for M in (1, 2, 4, 5):
    # realistic multi-stream input: 4 different embedding rows per stream, perturbed per stream
    X = torch.stack([torch.cat([emb[1000 + 7 * m + s] * (1 + 0.1 * s) for s in range(4)]) for m in range(M)]).contiguous()
    Xn, y, inj = fused(X, M)
    Xn2, y2, inj2 = fused(X, M)
    det = torch.equal(y, y2) and torch.equal(Xn, Xn2) and torch.equal(inj, inj2)
    ex, ey, ei = 0, 0, 0
    for m in range(M):
        rXn = ref.hc_norm(X[m], wn)
        ry, rinj = ref.hc_mix(rXn, P, True)
        ex = max(ex, ulps(Xn[m], rXn)); ey = max(ey, ulps(y[m], ry)); ei = max(ei, ulps(inj[m], rinj))
    _, y1, _ = fused(X[:1].contiguous(), 1)
    inv = torch.equal(y1[0], y[0])
    # timing: fused (2 launches) vs the torch op chain of the reference (what an eager framework runs)
    torch.cuda.synchronize()
    for _ in range(5): fused(X, M)
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(200): fused(X, M)
    e.record(); torch.cuda.synchronize(); t_f = s.elapsed_time(e) / 200 * 1000
    def tref():
        for m in range(M):
            ref.hc_mix(ref.hc_norm(X[m], wn), P, True)
    for _ in range(3): tref()
    torch.cuda.synchronize(); s.record()
    for _ in range(50): tref()
    e.record(); torch.cuda.synchronize(); t_r = s.elapsed_time(e) / 50 * 1000
    results[M] = {"Xn_ulps": ex, "y_ulps": ey, "inj_ulps": ei, "deterministic": det, "batch_invariant": inv,
                  "fused_us": round(t_f, 2), "torch_chain_us": round(t_r, 1)}
    print(f"HC M={M}: max err Xn {ex} ulp, y {ey} ulp, inj {ei} ulp | det={det} inv={inv} | fused {t_f:.1f} us "
          f"vs torch op chain {t_r:.0f} us ({t_r / t_f:.0f}x)", flush=True)
json.dump(results, open(out, "w"), indent=1)
