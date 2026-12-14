"""fi_ref: a from-spec PyTorch reference of Qwen4-35B-A3B decode (strict BF16, C=1, no speculation), written only from
docs/ARCH_QWEN4.md. Purpose: (1) prove our understanding of the model by reproducing vLLM's greedy tokens; (2) be the exact
per-op reference for the fastinfer CUDA kernels. Prefill = the same decode step applied token by token (valid while
p+1 <= 2051, where QSA attention is exactly dense causal attention and the indexer cannot change the result).

  python fi_ref.py --model /content/models/Qwen4-35B-A3B --vllm-run runs/nospec.jsonl --n 64 --out runs/fi_ref.jsonl
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from safetensors import safe_open

dev = "cuda"
bf, f32 = torch.bfloat16, torch.float32
# spec: FP32 accumulation all the way to the final BF16 cast -> forbid cuBLAS reduced-precision (BF16) split-K reductions
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_tf32 = False
H, L, E, TOPK, I, V, HCN = 2048, 40, 256, 8, 512, 248320, 4
EOS = 248044


def b16(x):
    return x.to(bf)


def mm(x, W):  # x @ W^T, fp32 accumulation, bf16 result (cuBLAS / F.linear semantics)
    return F.linear(x.to(bf), W)


def mm32(x, W):  # same product, fp32 result kept (bf16 x bf16 products are exact in fp32; only the sum order differs)
    return x.to(bf).to(f32) @ W.to(f32).t()


def gemma_rms(x, w, eps=1e-6):
    v = x.to(f32)
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.to(f32))


class Weights:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.d, self.idx, self.cache, self.handles = d, idx, {}, {}

    def _h(self, f):
        if f not in self.handles:
            self.handles[f] = safe_open(os.path.join(self.d, f), framework="pt", device="cpu")
        return self.handles[f]

    def get(self, name, device=dev):
        key = (name, device)
        if key not in self.cache:
            self.cache[key] = self._h(self.idx[name]).get_tensor(name).to(device)
        return self.cache[key]


class Ref:
    def __init__(self, model_dir):
        t = time.time()
        self.W = Weights(model_dir)
        P = "model.language_model."
        self.P = P
        g = self.W.get
        # preload all GPU weights (language model only); n-gram table stays on CPU (41 GB) and is gathered per token
        for name in self.W.idx:
            if "visual" in name or name.startswith("mtp") or "ngram_embedding.shard" in name:
                continue
            g(name)
        pe = P + "layers.1.ple.ple_embedding."
        self.mult = g(pe + "layer_multipliers", "cpu").tolist()
        self.off = g(pe + "ngram_heads_offsets", "cpu").tolist()
        self.size = g(pe + "ngram_heads_vocab_sizes", "cpu").tolist()
        self.shards = [g(pe + f"ngram_embedding.shard_{i}.weight", "cpu") for i in range(128)]
        self.rows_per_shard = self.shards[0].shape[0]
        print(f"loaded weights in {time.time()-t:.0f}s, gpu mem {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
        self.reset()

    def reset(self):
        self.gdn_state = {i: torch.zeros(32, 128, 128, dtype=f32, device=dev) for i in range(L) if i % 4 != 3}
        self.gdn_conv = {i: torch.zeros(8192, 3, dtype=bf, device=dev) for i in range(L) if i % 4 != 3}
        self.kc = {i: [] for i in range(L) if i % 4 == 3}
        self.vc = {i: [] for i in range(L) if i % 4 == 3}
        self.ple_conv = torch.zeros(8192, 9, dtype=bf, device=dev)
        self.hist = []
        self.p = 0

    # ---------------- hyper-connections
    def hc_norm(self, X, w):  # spec form: v*r + (v*r)*w (vLLM hc op), per 2048-stream
        v = X.view(HCN, H).to(f32)
        vr = v * torch.rsqrt(v.pow(2).sum(-1, keepdim=True) / H + 1e-6)
        return b16(vr + vr * w.view(HCN, H).to(f32)).view(-1)

    def hc_mix(self, Xn, pfx, inject):
        g = self.W.get
        low = mm(Xn, g(pfx + "input_mix_weight_down.weight"))
        u = b16(F.silu(low.to(f32) / HCN))
        inj = mm(Xn, g(pfx + "block_inject_weight.weight")) if inject else None
        gg = mm32(u, g(pfx + "input_mix_weight_up.weight")).view(HCN, H)
        s = torch.sigmoid(gg) * Xn.view(HCN, H).to(f32)
        y = b16((((s[0] + s[1]) + s[2]) + s[3]) / HCN)
        return y, inj

    def hc_combine(self, R, B, inj):
        a = 2 * torch.sigmoid(inj.to(f32) / HCN)  # [4]
        return b16(R.view(HCN, H).to(f32) + B.to(f32).view(1, H) * a.view(HCN, 1)).view(-1)

    # ---------------- PLE (layer 1)
    def ngram_ids(self, x, t1, t2):
        c0, c1, c2 = x, t1, t2
        if c1 == EOS:
            c2 = EOS
        m = self.mult
        wrap = lambda v: ((v + (1 << 63)) % (1 << 64)) - (1 << 63)
        h2 = wrap(wrap(c0 * m[0]) ^ wrap(c1 * m[1]))
        h3 = wrap(h2 ^ wrap(c2 * m[2]))
        return [((h2 if j < 8 else h3) % self.size[j]) + self.off[j] for j in range(16)]

    def ple(self, X, x, t1, t2):
        g = self.W.get; pfx = self.P + "layers.1.ple."
        ids = self.ngram_ids(x, t1, t2)
        rows = [self.shards[i // self.rows_per_shard][i % self.rows_per_shard] for i in ids]
        emb = torch.cat(rows).to(dev)  # bf16[2048]
        key = mm(emb, g(pfx + "key_proj.weight")).view(HCN, H)
        val = mm(emb, g(pfx + "value_proj.weight"))
        nk, nq, nc = (g(pfx + n).view(HCN, H) for n in ("norm_key.weight", "norm_query.weight", "norm_conv.weight"))
        Xs = X.view(HCN, H)
        kn = b16(gemma_rms(key, nk)); qn = b16(gemma_rms(Xs, nq))
        pr = b16(kn.to(f32) * qn.to(f32))
        dot = b16(pr.to(f32).sum(-1))
        d = b16(dot.to(f32) / math.sqrt(H))
        mag = b16(torch.sqrt(torch.clamp(d.to(f32).abs(), min=1e-6)))
        gate = b16(torch.sigmoid(torch.sign(d.to(f32)) * mag.to(f32)))  # [4]
        G = b16(gate.to(f32).view(HCN, 1) * val.to(f32).view(1, H))
        C = b16(gemma_rms(G, nc)).view(-1)  # [8192]
        w = g(pfx + "conv1d.weight").view(8192, 4).to(f32)
        S = self.ple_conv.to(f32)
        acc = w[:, 0] * S[:, 0] + w[:, 1] * S[:, 3] + w[:, 2] * S[:, 6] + w[:, 3] * C.to(f32)
        y = b16(F.silu(b16(acc).to(f32)))
        self.ple_conv = torch.cat([self.ple_conv[:, 1:], C.view(-1, 1)], 1)
        return b16(X.to(f32) + b16(G.view(-1).to(f32) + y.to(f32)).to(f32))

    # ---------------- Gated DeltaNet
    def gdn(self, i, a_in):
        g = self.W.get; pfx = self.P + f"layers.{i}.linear_attn."
        qkv = mm(a_in, g(pfx + "in_proj_qkv.weight"))
        z = mm(a_in, g(pfx + "in_proj_z.weight")).view(32, 128)
        b = mm(a_in, g(pfx + "in_proj_b.weight"))
        a = mm(a_in, g(pfx + "in_proj_a.weight"))
        n = self.gdn_core(i, qkv, z, a, b)
        return mm(n.view(-1), g(pfx + "out_proj.weight"))

    def gdn_core(self, i, qkv, z, a, b):  # conv + recurrence + gated norm -> n bf16[32,128] (before out_proj)
        g = self.W.get; pfx = self.P + f"layers.{i}.linear_attn."
        w = g(pfx + "conv1d.weight").view(8192, 4).to(f32)
        Sc = self.gdn_conv[i].to(f32)
        u = b16(F.silu(w[:, 0] * Sc[:, 0] + w[:, 1] * Sc[:, 1] + w[:, 2] * Sc[:, 2] + w[:, 3] * qkv.to(f32)))
        self.gdn_conv[i] = torch.cat([self.gdn_conv[i][:, 1:], qkv.view(-1, 1)], 1)
        q = u[:2048].view(16, 128).to(f32); k = u[2048:4096].view(16, 128).to(f32); v = u[4096:].view(32, 128).to(f32)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (128 ** -0.5)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = q.repeat_interleave(2, 0); k = k.repeat_interleave(2, 0)  # V head hv uses K head hv//2
        s = a.to(f32) + g(pfx + "dt_bias").to(f32)
        sp = torch.where(s <= 20, torch.log1p(torch.exp(s)), s)
        gl = -torch.exp(g(pfx + "A_log").to(f32)) * sp
        be = torch.sigmoid(b.to(f32))
        S = self.gdn_state[i] * torch.exp(gl).view(32, 1, 1)
        dv = (v - torch.einsum("hvk,hk->hv", S, k)) * be.view(32, 1)
        S = S + dv.unsqueeze(2) * k.unsqueeze(1)
        o = b16(torch.einsum("hvk,hk->hv", S, q))
        self.gdn_state[i] = S
        of = o.to(f32)
        r = torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + 1e-6)
        return b16(of * r * g(pfx + "norm.weight").to(f32) * torch.sigmoid(z.to(f32)))

    # ---------------- QSA (dense causal while p+1 <= 2051)
    def rope(self, x, pos):  # x [..., 256] bf16; rotate dims 0..63 (pairs i, i+32)
        i = torch.arange(32, device=dev, dtype=f32)
        inv_freq = 1.0 / torch.pow(torch.tensor(1e7, device=dev, dtype=f32), 2 * i / 64)  # vLLM form (ARCH_QWEN4 6.7)
        theta = torch.tensor(float(pos), device=dev, dtype=f32) * inv_freq
        c = b16(torch.cos(theta)).to(f32); s = b16(torch.sin(theta)).to(f32)
        xf = x.to(f32).clone()
        x1, x2 = xf[..., :32].clone(), xf[..., 32:64].clone()
        xf[..., :32] = x1 * c - x2 * s
        xf[..., 32:64] = x2 * c + x1 * s
        return b16(xf)

    def qsa(self, i, a_in):
        g = self.W.get; pfx = self.P + f"layers.{i}.self_attn."
        assert self.p + 1 <= 2051, "dense-equivalence only holds up to 2051 tokens"
        q2 = mm(a_in, g(pfx + "q_proj.weight")).view(16, 512)
        q, gate = q2[:, :256], q2[:, 256:]
        kk = mm(a_in, g(pfx + "k_proj.weight")).view(2, 256)
        vv = mm(a_in, g(pfx + "v_proj.weight")).view(2, 256)
        q = b16(gemma_rms(q, g(pfx + "q_norm.weight")))
        kk = b16(gemma_rms(kk, g(pfx + "k_norm.weight")))
        q = self.rope(q, self.p); kk = self.rope(kk, self.p)
        self.kc[i].append(kk); self.vc[i].append(vv)
        K = torch.stack(self.kc[i]).to(f32)  # [T, 2, 256]
        Vv = torch.stack(self.vc[i]).to(f32)
        out = []
        for h in range(16):
            j = h // 8
            sc = (K[:, j, :] @ q[h].to(f32)) * (256 ** -0.5)
            P_ = torch.softmax(sc, 0)
            o = b16(P_ @ Vv[:, j, :])
            out.append(b16(o.to(f32) * torch.sigmoid(gate[h].to(f32))))
        return mm(torch.cat(out), g(pfx + "o_proj.weight"))

    # ---------------- MoE
    def moe(self, i, m_in):
        g = self.W.get; pfx = self.P + f"layers.{i}.mlp."
        rl = mm(m_in, g(pfx + "gate.weight"))
        pr = torch.softmax(rl.to(f32), 0)
        val, idx = torch.topk(pr, TOPK)
        w = val / val.sum()
        gu_all = g(pfx + "experts.gate_up_proj"); dn_all = g(pfx + "experts.down_proj")
        acc = torch.zeros(H, dtype=f32, device=dev)
        for kk in range(TOPK):
            e = int(idx[kk])
            gu = mm(m_in, gu_all[e])
            act = b16(F.silu(gu[:I].to(f32)) * gu[I:].to(f32))
            acc = acc + w[kk] * mm32(act, dn_all[e])
        routed = b16(acc)
        sh = b16(F.silu(mm(m_in, g(pfx + "shared_expert.gate_proj.weight")).to(f32)) *
                 mm(m_in, g(pfx + "shared_expert.up_proj.weight")).to(f32))
        shared = mm(sh, g(pfx + "shared_expert.down_proj.weight"))
        sg = mm(m_in, g(pfx + "shared_expert_gate.weight"))
        return routed.to(f32) + torch.sigmoid(sg.to(f32)) * shared.to(f32)

    # ---------------- one decode step
    @torch.no_grad()
    def step(self, x):
        g = self.W.get; P = self.P
        t1 = self.hist[-1] if len(self.hist) >= 1 else EOS
        t2 = self.hist[-2] if len(self.hist) >= 2 else EOS
        e = g(P + "embed_tokens.weight")[x]
        X = e.repeat(HCN)
        for i in range(L):
            if i == 1:
                X = self.ple(X, x, t1, t2)
            pa = P + f"layers.{i}.attn_hyper_connection."
            Xn = self.hc_norm(X, g(pa + "hc_norm.weight"))
            a_in, inj = self.hc_mix(Xn, pa, True)
            a_out = self.gdn(i, a_in) if i % 4 != 3 else self.qsa(i, a_in)
            X = self.hc_combine(X, a_out, inj)
            pm = P + f"layers.{i}.mlp_hyper_connection."
            Xn = self.hc_norm(X, g(pm + "hc_norm.weight"))
            m_in, inj = self.hc_mix(Xn, pm, True)
            X = self.hc_combine(X, self.moe(i, m_in), inj)
        pf = P + "hyper_connection_mixer."
        Xn = self.hc_norm(X, g(pf + "hc_norm.weight"))
        h, _ = self.hc_mix(Xn, pf, False)
        logits = mm(h, g("lm_head.weight"))
        self.hist.append(x); self.p += 1
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--vllm-run", required=True)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.vllm_run)]
    if a.ids:
        rows = [r for r in rows if r["id"] in a.ids.split(",")]
    ref = Ref(a.model)
    with open(a.out, "w") as f:
        for r in rows:
            prompt = r.get("prompt_token_ids")
            if not prompt:
                print(r["id"], "no prompt_token_ids in vLLM run; skipping", flush=True); continue
            ref.reset(); t = time.time()
            for tok in prompt[:-1]:
                ref.step(tok)
            logits = ref.step(prompt[-1])
            gen = []
            want = min(a.n, len(r["token_ids"]))
            if want == 0 or r.get("error"):
                print(r["id"], "empty or failed vLLM trace; skipping", flush=True); continue
            while True:
                nxt = int(torch.argmax(logits.to(f32)))  # bf16-valued logits; first index wins ties
                gen.append(nxt)
                if nxt in (248046, 248044) or len(gen) >= want or len(prompt) + len(gen) >= 2051:
                    break
                logits = ref.step(nxt)
            vl = r["token_ids"][:len(gen)]
            first = next((j for j in range(len(gen)) if gen[j] != vl[j]), None)
            margin = None
            if first is not None:  # replay to the divergence and record our logit margin there (tie => numerics, not spec)
                ref.reset()
                for tok in prompt[:-1]:
                    ref.step(tok)
                lg = ref.step(prompt[-1])
                for j in range(first):
                    lg = ref.step(gen[j])
                lf = lg.to(f32)
                top2 = torch.topk(lf, 2)
                margin = {"ours_top1": int(top2.indices[0]), "vllm_token": int(vl[first]),
                          "top1_minus_top2": float(top2.values[0] - top2.values[1]),
                          "top1_minus_vllm_token": float(lf[top2.indices[0]] - lf[vl[first]])}
            res = {"id": r["id"], "n": len(gen), "match_prefix": len(gen) if first is None else first,
                   "identical": first is None, "secs": round(time.time() - t, 1), "gen": gen, "margin_at_divergence": margin}
            f.write(json.dumps(res) + "\n"); f.flush()
            print(f"{r['id']:8s} ref vs vLLM: {'IDENTICAL' if first is None else f'diverges at {first}'} "
                  f"over {len(gen)} tokens ({res['secs']} s) margin={margin}", flush=True)


if __name__ == "__main__":
    main()
