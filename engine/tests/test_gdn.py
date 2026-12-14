"""Gated DeltaNet kernels (gdn_conv + gdn_recur) vs fi_ref.gdn_core on REAL layer-0 weights, over T sequential tokens.
Checks: per-token output n (bf16 ulps), final conv state (exact) and recurrent state (rel err), determinism, and that one
M=T launch equals T single-token launches bit for bit (what exact speculative verify needs). Times vs the torch chain."""
import json, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/content/fi")
from cu import Module
import fi_ref

model, cubin = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "test_gdn.json"
f32, bf = torch.float32, torch.bfloat16
W = fi_ref.Weights(model); ref = object.__new__(fi_ref.Ref); ref.W = W; ref.P = "model.language_model."
i = 0; pfx = ref.P + f"layers.{i}.linear_attn."
g = W.get
mod = Module(cubin)
emb = g(ref.P + "embed_tokens.weight")
T = 5
a_ins = [emb[2000 + 13 * t] * 3 for t in range(T)]
qkv = torch.stack([fi_ref.mm(x, g(pfx + "in_proj_qkv.weight")) for x in a_ins]).contiguous()
z = torch.stack([fi_ref.mm(x, g(pfx + "in_proj_z.weight")) for x in a_ins]).contiguous()
bb = torch.stack([fi_ref.mm(x, g(pfx + "in_proj_b.weight")) for x in a_ins]).contiguous()
aa = torch.stack([fi_ref.mm(x, g(pfx + "in_proj_a.weight")) for x in a_ins]).contiguous()
# non-trivial starting state: run the reference over 3 warm-up tokens first
ref.gdn_state = {i: torch.zeros(32, 128, 128, dtype=f32, device="cuda")}; ref.gdn_conv = {i: torch.zeros(8192, 3, dtype=bf, device="cuda")}
for t in range(3):
    ref.gdn_core(i, qkv[(t + 2) % T], z[(t + 2) % T].view(32, 128), aa[(t + 2) % T], bb[(t + 2) % T])
S0 = ref.gdn_state[i].clone(); C0 = ref.gdn_conv[i].clone()
ref_n = [ref.gdn_core(i, qkv[t], z[t].view(32, 128), aa[t], bb[t]) for t in range(T)]
S_ref, C_ref = ref.gdn_state[i], ref.gdn_conv[i]
convw = g(pfx + "conv1d.weight").contiguous()


def run(M, S_in, C_in, rows):
    u = torch.empty(M, 8192, dtype=bf, device="cuda"); C_out = torch.empty_like(C_in)
    S_out = torch.empty_like(S_in); n = torch.empty(M, 4096, dtype=bf, device="cuda")
    mod.launch("gdn_conv", (32,), (256,), [qkv[rows].contiguous(), convw, C_in, C_out, u, M])
    mod.launch("gdn_recur", (32,), (256,), [u, z[rows].contiguous(), aa[rows].contiguous(), bb[rows].contiguous(),
                                            g(pfx + "A_log"), g(pfx + "dt_bias"), g(pfx + "norm.weight"), S_in, S_out, n, M])
    return n, S_out, C_out


def ulps(x, y):
    ia = x.view(torch.int16).to(torch.int32); ib = y.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia); ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


n, S1, C1 = run(T, S0.contiguous(), C0.contiguous(), list(range(T)))
nb, S1b, _ = run(T, S0.contiguous(), C0.contiguous(), list(range(T)))
det = torch.equal(n, nb) and torch.equal(S1, S1b)
u_ulps = [ulps(n[t], ref_n[t].view(-1)) for t in range(T)]
max_ulp = max(int(x.max()) for x in u_ulps); frac_exact = float(sum((x == 0).float().mean() for x in u_ulps) / T)
s_rel = float((S1 - S_ref).abs().max() / S_ref.abs().max())
conv_exact = torch.equal(C1, C_ref)
# M=T in one launch vs T single-token launches chained through the state (bitwise)
S, C, singles = S0.contiguous(), C0.contiguous(), []
for t in range(T):
    nt, S, C = run(1, S, C, [t]); singles.append(nt[0])
seq_equal = torch.equal(torch.stack(singles), n) and torch.equal(S, S1)
torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True)
for M in (1, T):
    for _ in range(5): run(M, S0, C0, list(range(M)))
    s.record()
    for _ in range(200): run(M, S0, C0, list(range(M)))
    e.record(); torch.cuda.synchronize(); tf = s.elapsed_time(e) / 200 * 1000
    ref.gdn_state = {i: S0.clone()}; ref.gdn_conv = {i: C0.clone()}
    s.record()
    for _ in range(50):
        for t in range(M): ref.gdn_core(i, qkv[t], z[t].view(32, 128), aa[t], bb[t])
    e.record(); torch.cuda.synchronize(); tr = s.elapsed_time(e) / 50 * 1000
    print(f"GDN M={M}: fused {tf:.1f} us vs torch chain {tr:.0f} us ({tr / tf:.0f}x)", flush=True)
res = {"max_ulp_n": max_ulp, "frac_exact_n": frac_exact, "state_rel_err": s_rel, "conv_state_exact": conv_exact,
       "deterministic": det, "M_equals_sequential_singles": seq_equal}
print("GDN correctness:", res, flush=True)
json.dump(res, open(out, "w"), indent=1)
