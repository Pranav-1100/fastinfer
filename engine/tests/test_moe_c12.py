"""Lossless 12-bit ("c12") weight-major MoE kernels vs BF16 dyn kernels on REAL Qwen4 layer-0 and layer-20 weights.

Verifies bit-for-bit host round-trip and bitwise-identical GPU outputs (h, part, combined out) for M=1..5, and
benchmarks both under CUDA-graph replay (rotating routed experts across the 256-expert layer via rolled router logits
so every graph call streams real experts from DRAM).

Usage:
  python test_moe_c12.py <model_dir> <main_cubin> <moe_c12_cubin> [out.json]"""
import json
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content/fi")
from cu import Module
import fi_ref
import moe_c12_encode

model, main_cubin, c12_cubin = sys.argv[1], sys.argv[2], sys.argv[3]
out = sys.argv[4] if len(sys.argv) > 4 else "test_moe_c12.json"

mod_main = Module(main_cubin)
mod_c12 = Module(c12_cubin)
W = fi_ref.Weights(model)
P = "model.language_model."
props = torch.cuda.get_device_properties(0)
bf, f32 = torch.bfloat16, torch.float32
REPS = 20  # calls captured per CUDA graph (pattern of tests/fair_kernels.py)
GU_TILE_ROWS = 2   # matches 2 rows/warp in moe_gate_up_c12_impl
DN_TILE_ROWS = 4   # matches 4 rows/warp in moe_down_c12_impl


def graph_time(fn):
    """Capture REPS calls of fn(i) in one CUDA graph; replay 10x; return microseconds per call."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(REPS):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (10 * REPS)


emb = W.get(P + "embed_tokens.weight")
res = {"gpu": props.name, "layers": {}, "rows": []}
all_ok = True

for layer in (0, 20):
    pfx = P + f"layers.{layer}.mlp."
    gate = W.get(pfx + "gate.weight")
    gu = W.get(pfx + "experts.gate_up_proj")
    dn = W.get(pfx + "experts.down_proj")
    E, twoI, H = gu.shape
    I = twoI // 2
    assert dn.shape == (E, H, I), f"Unexpected down_proj shape {tuple(dn.shape)}"

    gu_enc = moe_c12_encode.encode(gu, tile_rows=GU_TILE_ROWS)
    dn_enc = moe_c12_encode.encode(dn, tile_rows=DN_TILE_ROWS)
    gu_lossless = moe_c12_encode.verify(gu_enc, gu)
    dn_lossless = moe_c12_encode.verify(dn_enc, dn)

    gu_nb16 = gu.numel() * 2
    dn_nb16 = dn.numel() * 2
    gu_esc_rate = gu_enc["n_esc"] / gu.numel()
    dn_esc_rate = dn_enc["n_esc"] / dn.numel()
    tot_esc_rate = (gu_enc["n_esc"] + dn_enc["n_esc"]) / (gu.numel() + dn.numel())
    gu_bytes_ratio = gu_enc["bytes"] / gu_nb16
    dn_bytes_ratio = dn_enc["bytes"] / dn_nb16
    tot_bytes_ratio = (gu_enc["bytes"] + dn_enc["bytes"]) / (gu_nb16 + dn_nb16)

    layer_info = {
        "E": E,
        "H": H,
        "I": I,
        "gu_tile_rows": GU_TILE_ROWS,
        "dn_tile_rows": DN_TILE_ROWS,
        "gu_lossless": gu_lossless,
        "dn_lossless": dn_lossless,
        "gu_escape_rate": round(gu_esc_rate, 6),
        "dn_escape_rate": round(dn_esc_rate, 6),
        "escape_rate": round(tot_esc_rate, 6),
        "gu_bytes_ratio": round(gu_bytes_ratio, 4),
        "dn_bytes_ratio": round(dn_bytes_ratio, 4),
        "bytes_ratio": round(tot_bytes_ratio, 4),
    }
    res["layers"][f"L{layer}"] = layer_info
    print(
        f"Layer {layer} encode: lossless=(gu:{gu_lossless}, dn:{dn_lossless}) "
        f"esc=(gu:{gu_esc_rate:.5f}, dn:{dn_esc_rate:.5f}, all:{tot_esc_rate:.5f}) "
        f"bytes=(gu:x{gu_bytes_ratio:.4f}, dn:x{dn_bytes_ratio:.4f}, all:x{tot_bytes_ratio:.4f})",
        flush=True,
    )
    if not (gu_lossless and dn_lossless):
        all_ok = False

    for M in range(1, 6):
        x = torch.stack([emb[3000 + 17 * m] * 4 for m in range(M)]).contiguous()
        rl = fi_ref.mm(x, gate).contiguous()  # [M, E] bf16
        # Rotate expert ids across REPS calls via rolled router logits so graph replay streams from DRAM.
        # Shift 0 is the exact unrolled real routing; step 37 is coprime to E=256.
        rl_rot = [torch.roll(rl, shifts=(i * 37) % E, dims=-1).contiguous() for i in range(REPS)]

        ids = torch.empty(M, 8, dtype=torch.int32, device="cuda")
        wts = torch.empty(M, 8, dtype=f32, device="cuda")
        uexp = torch.empty(64, dtype=torch.int32, device="cuda")
        umask = torch.empty(64, dtype=torch.int32, device="cuda")
        nu = torch.empty(1, dtype=torch.int32, device="cuda")

        h_bf = torch.zeros(8 * M * M * I, dtype=bf, device="cuda")
        part_bf = torch.zeros(M * 8 * H, dtype=f32, device="cuda")
        out_bf = torch.zeros(M, H, dtype=f32, device="cuda")

        h_c12 = torch.zeros(8 * M * M * I, dtype=bf, device="cuda")
        part_c12 = torch.zeros(M * 8 * H, dtype=f32, device="cuda")
        out_c12 = torch.zeros(M, H, dtype=f32, device="cuda")

        def run_bf(i, M=M):
            mod_main.launch("moe_router_topk", (1,), (256,), [rl_rot[i % REPS], M, ids, wts, uexp, umask, nu])
            mod_main.launch(
                f"moe_gate_up_dyn_m{M}", (8 * M, I // 16), (256,),
                [gu, x, uexp, umask, nu, h_bf, H, I], smem=M * H * 4,
            )
            mod_main.launch(
                f"moe_down_dyn_m{M}", (8 * M, H // 32), (256,),
                [dn, h_bf, uexp, umask, nu, ids, wts, part_bf, H, I, 8],
            )
            mod_main.launch("moe_combine", ((M * H + 255) // 256,), (256,), [part_bf, out_bf, M, H, 8])

        def run_c12(i, M=M):
            mod_main.launch("moe_router_topk", (1,), (256,), [rl_rot[i % REPS], M, ids, wts, uexp, umask, nu])
            mod_c12.launch(
                f"moe_gate_up_c12_dyn_m{M}", (8 * M, I // 16), (256,),
                [
                    gu_enc["mant"], gu_enc["expn"], gu_enc["esc_off"], gu_enc["esc_idx"],
                    gu_enc["esc_val"], gu_enc["e0"], gu_enc["tile_rows"],
                    x, uexp, umask, nu, h_c12, H, I,
                ],
                smem=M * H * 4,
            )
            mod_c12.launch(
                f"moe_down_c12_dyn_m{M}", (8 * M, H // 32), (256,),
                [
                    dn_enc["mant"], dn_enc["expn"], dn_enc["esc_off"], dn_enc["esc_idx"],
                    dn_enc["esc_val"], dn_enc["e0"], dn_enc["tile_rows"],
                    h_c12, uexp, umask, nu, ids, wts, part_c12, H, I, 8,
                ],
            )
            mod_main.launch("moe_combine", ((M * H + 255) // 256,), (256,), [part_c12, out_c12, M, H, 8])

        # Bitwise verification across the real routing (i=0) and 3 rotated expert sets (i=1..3).
        bitwise_h = True
        bitwise_part = True
        bitwise_out = True
        nu_v = 0
        for chk in range(4):
            h_bf.zero_(); part_bf.zero_(); out_bf.zero_()
            h_c12.zero_(); part_c12.zero_(); out_c12.zero_()
            run_bf(chk)
            if chk == 0:
                torch.cuda.synchronize()
                nu_v = int(nu.item())
            run_c12(chk)
            torch.cuda.synchronize()
            bitwise_h = bitwise_h and bool(torch.equal(h_bf.view(torch.int16), h_c12.view(torch.int16)))
            bitwise_part = bitwise_part and bool(torch.equal(part_bf.view(torch.int32), part_c12.view(torch.int32)))
            bitwise_out = bitwise_out and bool(torch.equal(out_bf.view(torch.int32), out_c12.view(torch.int32)))

        # Determinism check on c12.
        out_c12.zero_()
        run_c12(0)
        torch.cuda.synchronize()
        ref_bits = out_c12.view(torch.int32).clone()
        out_c12.zero_()
        run_c12(0)
        torch.cuda.synchronize()
        det_c12 = bool(torch.equal(ref_bits, out_c12.view(torch.int32)))

        t_bf = graph_time(run_bf)
        t_c12 = graph_time(run_c12)

        bf16_bytes = nu_v * 3 * H * I * 2
        row = {
            "layer": layer,
            "M": M,
            "union": nu_v,
            "lossless_roundtrip": bool(gu_lossless and dn_lossless),
            "bitwise_h": bitwise_h,
            "bitwise_part": bitwise_part,
            "bitwise_out": bitwise_out,
            "det_c12": det_c12,
            "escape_rate": round(tot_esc_rate, 6),
            "bytes_ratio": round(tot_bytes_ratio, 4),
            "bf16_us": round(t_bf, 2),
            "c12_us": round(t_c12, 2),
            "speedup": round(t_bf / t_c12, 3),
            "bf16_GBps": round(bf16_bytes / t_bf / 1e3, 1),
            "c12_eff_GBps": round(bf16_bytes / t_c12 / 1e3, 1),
            "c12_actual_GBps": round(bf16_bytes * tot_bytes_ratio / t_c12 / 1e3, 1),
        }
        res["rows"].append(row)
        print(
            f"L{layer:2d} M={M} u={nu_v:2d}: bitwise=(h:{bitwise_h}, part:{bitwise_part}, out:{bitwise_out}) "
            f"det={det_c12} | bf16 {t_bf:6.1f} us ({row['bf16_GBps']:6.1f} GB/s) | "
            f"c12 {t_c12:6.1f} us ({row['c12_eff_GBps']:6.1f} eff GB/s) | x{row['speedup']:.3f}",
            flush=True,
        )
        if not (bitwise_h and bitwise_part and bitwise_out and det_c12):
            all_ok = False

    del gu, dn, gu_enc, dn_enc
    torch.cuda.empty_cache()

with open(out, "w") as f:
    json.dump(res, f, indent=1)
print("wrote", out, flush=True)

if not all_ok:
    raise SystemExit("FAILED: bitwise equality, lossless round-trip, or determinism check failed")
