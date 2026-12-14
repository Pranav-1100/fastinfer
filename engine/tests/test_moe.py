"""Full routed-MoE block on REAL layer weights: router softmax/top-8/union (moe_router_topk) + weight-major experts
(moe_gate_up_dyn, moe_down_dyn) + fixed-order combine, vs torch references. Also times vLLM fused_experts on the SAME
routing (the realistic baseline). python test_moe.py <model_dir> <cubin> [out.json]"""
import json, sys, os
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/content/fi")
from cu import Module
import fi_ref

model, cubin = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "test_moe.json"
f32, bf = torch.float32, torch.bfloat16
W = fi_ref.Weights(model); P = "model.language_model."
mod = Module(cubin)
emb = W.get(P + "embed_tokens.weight")
res = {}


def ulps(x, y):
    ia = x.contiguous().view(torch.int16).to(torch.int32); ib = y.contiguous().view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia); ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


try:
    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.config import VllmConfig, set_current_vllm_config
    vctx = lambda: set_current_vllm_config(VllmConfig())  # fresh context manager per use
except Exception as ex:  # noqa: BLE001
    fused_experts = None; print("vLLM fused_experts unavailable:", repr(ex)[:200])

for layer in (0, 20):
    pfx = P + f"layers.{layer}.mlp."
    gate = W.get(pfx + "gate.weight"); gu = W.get(pfx + "experts.gate_up_proj"); dn = W.get(pfx + "experts.down_proj")
    for M in (1, 3, 5):
        x = torch.stack([emb[3000 + 17 * m] * 4 for m in range(M)]).contiguous()
        rl = fi_ref.mm(x, gate).contiguous()  # [M,256] bf16
        ids = torch.empty(M, 8, dtype=torch.int32, device="cuda"); wts = torch.empty(M, 8, dtype=f32, device="cuda")
        uexp = torch.empty(64, dtype=torch.int32, device="cuda"); umask = torch.empty(64, dtype=torch.int32, device="cuda")
        nu = torch.empty(1, dtype=torch.int32, device="cuda")
        h = torch.empty(8 * M * M * 512, dtype=bf, device="cuda"); part = torch.zeros(M * 8 * 2048, dtype=f32, device="cuda")
        outp = torch.empty(M, 2048, dtype=f32, device="cuda")

        def run():
            mod.launch("moe_router_topk", (1,), (256,), [rl, M, ids, wts, uexp, umask, nu])
            mod.launch(f"moe_gate_up_dyn_m{M}", (8 * M, 512 // 16), (256,), [gu, x, uexp, umask, nu, h, 2048, 512], smem=M * 2048 * 4)
            mod.launch(f"moe_down_dyn_m{M}", (8 * M, 2048 // 32), (256,), [dn, h, uexp, umask, nu, ids, wts, part, 2048, 512, 8])
            mod.launch("moe_combine", ((M * 2048 + 255) // 256,), (256,), [part, outp, M, 2048, 8])
        run(); o1 = outp.clone(); run(); det = torch.equal(o1, outp)
        # routing vs torch
        pr = torch.softmax(rl.to(f32), -1); tv, ti = torch.topk(pr, 8, -1)
        route_ok = torch.equal(ti.to(torch.int32), ids)
        w_err = float((wts - tv / tv.sum(-1, keepdim=True)).abs().max())
        # reference with vLLM's rounding convention: routed = bf16( sum_k bf16(w_k * dot_k) ), dot fp32
        ref_routed = []
        for m in range(M):
            acc = torch.zeros(2048, dtype=f32, device="cuda")
            for k in range(8):
                e = int(ti[m, k]); w_ = (tv[m, k] / tv[m].sum())
                g_ = fi_ref.mm(x[m], gu[e]); act = fi_ref.b16(F.silu(g_[:512].to(f32)) * g_[512:].to(f32))
                acc = acc + fi_ref.b16(w_ * fi_ref.mm32(act, dn[e])).to(f32)
            ref_routed.append(fi_ref.b16(acc))
        ours = fi_ref.b16(outp)
        u = torch.stack([ulps(ours[m], ref_routed[m]) for m in range(M)])
        # timing: ours (4 launches) vs vLLM fused_experts with the same ids/weights
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        for _ in range(5): run()
        torch.cuda.synchronize(); s.record()
        for _ in range(100): run()
        e.record(); torch.cuda.synchronize(); t_ours = s.elapsed_time(e) / 100 * 1000
        t_v = None
        if fused_experts is not None:
            with vctx():
                try:
                    for _ in range(5): fused_experts(x, gu, dn, wts, ids)
                    torch.cuda.synchronize(); s.record()
                    for _ in range(100): fused_experts(x, gu, dn, wts, ids)
                    e.record(); torch.cuda.synchronize(); t_v = s.elapsed_time(e) / 100 * 1000
                except Exception as ex:  # noqa: BLE001
                    print("fused_experts failed:", repr(ex)[:200])
        r = {"union": int(nu), "route_ok": route_ok, "w_err": w_err, "max_ulp": int(u.max()),
             "frac_exact": float((u == 0).float().mean()), "det": det, "ours_us": round(t_ours, 1),
             "vllm_fused_experts_us": None if t_v is None else round(t_v, 1)}
        res[f"L{layer}_M{M}"] = r
        print(f"MoE layer {layer} M={M}: {r}", flush=True)
json.dump(res, open(out, "w"), indent=1)
