"""Lossless 12-bit ("c12") v2 MoE kernels vs v2 BF16 kernels on REAL Qwen4 layer-0 and layer-20 weights.

Verifies bit-for-bit host round-trip, strictly increasing per-tile escape indices, bitwise-identical GPU outputs
(h, part, combined out) against fi_kernels_v2.cu (moe_gate_up_dyn_v2 / moe_down_dyn_v2) for M=1..5, batch
invariance, and determinism. Benchmarks full MoE layer and per-kernel (gate_up / down) latency under CUDA-graph
replay (rotating routed experts across the 256-expert layer via rolled router logits so weights stream from DRAM).

Usage:
  python test_moe_c12_v2.py <model_dir> <v2_cubin> <moe_c12_v2_cubin> [out.json]
"""
import json
from pathlib import Path
import sys

import torch

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
sys.path[:0] = [str(THIS_DIR), str(ROOT), str(ROOT / "bench"), "/content/fi"]

from cu import Module  # noqa: E402
import fi_ref  # noqa: E402
import moe_c12_encode  # noqa: E402

REPS = 20          # calls captured per CUDA graph (pattern of tests/fair_kernels.py)
GU_TILE_ROWS = 4   # matches 4 gate rows / 4 up rows per CTA in moe_gate_up_c12_dyn_v2
DN_TILE_ROWS = 8   # matches 8 rows per CTA in moe_down_c12_dyn_v2
TOPK = 8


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
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (10 * REPS)


def verify_sorted_esc(enc):
    """Verify esc_idx is strictly increasing inside every tile (binary search precondition)."""
    off = enc["esc_off"].to(torch.int64)
    idx = enc["esc_idx"].to(torch.int64)
    if idx.numel() <= 1:
        return True
    counts = off[1:] - off[:-1]
    tiles = torch.arange(len(counts), device=idx.device, dtype=torch.int64)
    tile_w = enc["tile_rows"] * enc["shape"][2]
    gidx = torch.repeat_interleave(tiles, counts) * tile_w + idx
    return bool((gidx[1:] > gidx[:-1]).all())


@torch.inference_mode()
def main():
    if len(sys.argv) < 4:
        raise SystemExit(f"Usage: {sys.argv[0]} <model_dir> <v2_cubin> <moe_c12_v2_cubin> [out.json]")
    model, v2_cubin, c12_cubin = sys.argv[1], sys.argv[2], sys.argv[3]
    out_path = sys.argv[4] if len(sys.argv) > 4 else "test_moe_c12_v2.json"

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False

    mod_v2 = Module(v2_cubin)
    mod_c12 = Module(c12_cubin)
    W = fi_ref.Weights(model)
    P = "model.language_model."
    props = torch.cuda.get_device_properties(0)
    bf, f32 = torch.bfloat16, torch.float32

    emb = W.get(P + "embed_tokens.weight")
    x5 = torch.stack([emb[3000 + 17 * m] * 4 for m in range(5)]).contiguous()
    del emb
    W.cache.clear()
    torch.cuda.empty_cache()

    res = {"gpu": props.name, "layers": {}, "rows": []}
    all_ok = True

    for layer in (0, 20):
        pfx = P + f"layers.{layer}.mlp."
        gate = W.get(pfx + "gate.weight")
        gu = W.get(pfx + "experts.gate_up_proj")
        dn = W.get(pfx + "experts.down_proj")
        E, twoI, H = gu.shape
        I = twoI // 2
        assert H == 2048 and I == 512, f"Expected H=2048, I=512, got H={H}, I={I}"
        assert dn.shape == (E, H, I), f"Unexpected down_proj shape {tuple(dn.shape)}"

        gu_enc = moe_c12_encode.encode(gu, tile_rows=GU_TILE_ROWS)
        dn_enc = moe_c12_encode.encode(dn, tile_rows=DN_TILE_ROWS)
        gu_lossless = moe_c12_encode.verify(gu_enc, gu) and verify_sorted_esc(gu_enc)
        dn_lossless = moe_c12_encode.verify(dn_enc, dn) and verify_sorted_esc(dn_enc)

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

        rl5 = fi_ref.mm(x5, gate).contiguous()  # [5, E] bf16

        # Standalone M=1 c12 outputs for batch-invariance check across M=1..5.
        singles_out = []
        singles_part = []
        ids1 = torch.empty(1, TOPK, dtype=torch.int32, device="cuda")
        wts1 = torch.empty(1, TOPK, dtype=f32, device="cuda")
        uexp1 = torch.empty(TOPK, dtype=torch.int32, device="cuda")
        umask1 = torch.empty(TOPK, dtype=torch.int32, device="cuda")
        nu1 = torch.empty(1, dtype=torch.int32, device="cuda")
        h1 = torch.empty(TOPK, 1, I, dtype=bf, device="cuda")
        part1 = torch.empty(1, TOPK, H, dtype=f32, device="cuda")
        out1 = torch.empty(1, H, dtype=f32, device="cuda")
        for m in range(5):
            xm = x5[m : m + 1].contiguous()
            rlm = rl5[m : m + 1].contiguous()
            mod_v2.launch("moe_router_topk_v2", (1,), (256,), [rlm, 1, ids1, wts1, uexp1, umask1, nu1])
            mod_c12.launch(
                "moe_gate_up_c12_dyn_v2", (I // 4, TOPK), (256,),
                [
                    gu_enc["mant"], gu_enc["expn"], gu_enc["esc_off"], gu_enc["esc_idx"],
                    gu_enc["esc_val"], gu_enc["e0"], gu_enc["tile_rows"],
                    xm, uexp1, umask1, nu1, h1, 1,
                ],
            )
            mod_c12.launch(
                "moe_down_c12_dyn_v2", (H // 8, TOPK), (128,),
                [
                    dn_enc["mant"], dn_enc["expn"], dn_enc["esc_off"], dn_enc["esc_idx"],
                    dn_enc["esc_val"], dn_enc["e0"], dn_enc["tile_rows"],
                    h1, uexp1, umask1, nu1, ids1, wts1, part1, 1,
                ],
            )
            mod_v2.launch("moe_combine_v2", ((H + 255) // 256,), (256,), [part1, out1, 1])
            singles_part.append(part1[0].clone())
            singles_out.append(out1[0].clone())
        torch.cuda.synchronize()

        for M in range(1, 6):
            x = x5[:M].contiguous()
            rl = rl5[:M].contiguous()
            # Rotate expert ids across REPS calls via rolled router logits so graph replay streams from DRAM.
            # Shift 0 is the exact unrolled real routing; step 37 is coprime to E=256.
            rl_rot = [torch.roll(rl, shifts=(i * 37) % E, dims=-1).contiguous() for i in range(REPS)]

            ids = torch.empty(M, TOPK, dtype=torch.int32, device="cuda")
            wts = torch.empty(M, TOPK, dtype=f32, device="cuda")
            uexp = torch.empty(TOPK * M, dtype=torch.int32, device="cuda")
            umask = torch.empty(TOPK * M, dtype=torch.int32, device="cuda")
            nu = torch.empty(1, dtype=torch.int32, device="cuda")

            h_bf = torch.empty(TOPK * M, M, I, dtype=bf, device="cuda")
            part_bf = torch.empty(M, TOPK, H, dtype=f32, device="cuda")
            out_bf = torch.empty(M, H, dtype=f32, device="cuda")

            h_c12 = torch.empty(TOPK * M, M, I, dtype=bf, device="cuda")
            part_c12 = torch.empty(M, TOPK, H, dtype=f32, device="cuda")
            out_c12 = torch.empty(M, H, dtype=f32, device="cuda")

            def run_bf(i, M=M):
                mod_v2.launch("moe_router_topk_v2", (1,), (256,), [rl_rot[i % REPS], M, ids, wts, uexp, umask, nu])
                mod_v2.launch("moe_gate_up_dyn_v2", (I // 4, TOPK * M), (256,), [gu, x, uexp, umask, nu, h_bf, M])
                mod_v2.launch(
                    "moe_down_dyn_v2", (H // 8, TOPK * M), (128,),
                    [dn, h_bf, uexp, umask, nu, ids, wts, part_bf, M],
                )
                mod_v2.launch("moe_combine_v2", ((M * H + 255) // 256,), (256,), [part_bf, out_bf, M])

            def run_c12(i, M=M):
                mod_v2.launch("moe_router_topk_v2", (1,), (256,), [rl_rot[i % REPS], M, ids, wts, uexp, umask, nu])
                mod_c12.launch(
                    "moe_gate_up_c12_dyn_v2", (I // 4, TOPK * M), (256,),
                    [
                        gu_enc["mant"], gu_enc["expn"], gu_enc["esc_off"], gu_enc["esc_idx"],
                        gu_enc["esc_val"], gu_enc["e0"], gu_enc["tile_rows"],
                        x, uexp, umask, nu, h_c12, M,
                    ],
                )
                mod_c12.launch(
                    "moe_down_c12_dyn_v2", (H // 8, TOPK * M), (128,),
                    [
                        dn_enc["mant"], dn_enc["expn"], dn_enc["esc_off"], dn_enc["esc_idx"],
                        dn_enc["esc_val"], dn_enc["e0"], dn_enc["tile_rows"],
                        h_c12, uexp, umask, nu, ids, wts, part_c12, M,
                    ],
                )
                mod_v2.launch("moe_combine_v2", ((M * H + 255) // 256,), (256,), [part_c12, out_c12, M])

            # Bitwise verification across the real routing (i=0) and 3 rotated expert sets (i=1..3).
            # NaN-fill catches any unwritten active slots while int16/int32 torch.equal verifies exact raw bits.
            bitwise_h = True
            bitwise_part = True
            bitwise_out = True
            batch_inv = True
            nu_v = 0
            for chk in range(4):
                h_bf.fill_(float("nan")); part_bf.fill_(float("nan")); out_bf.fill_(float("nan"))
                h_c12.fill_(float("nan")); part_c12.fill_(float("nan")); out_c12.fill_(float("nan"))
                run_bf(chk)
                run_c12(chk)
                torch.cuda.synchronize()
                n_chk = int(nu.item())
                if chk == 0:
                    nu_v = n_chk
                    batch_inv = (
                        bool(torch.equal(part_c12.view(torch.int32), torch.stack(singles_part[:M]).view(torch.int32)))
                        and bool(torch.equal(out_c12.view(torch.int32), torch.stack(singles_out[:M]).view(torch.int32)))
                    )
                masks_cpu = umask[:n_chk].tolist()
                active_ok = True
                for u_idx, msk in enumerate(masks_cpu):
                    for m_idx in range(M):
                        if (msk >> m_idx) & 1:
                            if bool(torch.isnan(h_c12[u_idx, m_idx]).any()):
                                active_ok = False
                bitwise_h = bitwise_h and active_ok and bool(torch.equal(h_bf.view(torch.int16), h_c12.view(torch.int16)))
                bitwise_part = (
                    bitwise_part
                    and not bool(torch.isnan(part_c12).any())
                    and bool(torch.equal(part_bf.view(torch.int32), part_c12.view(torch.int32)))
                )
                bitwise_out = (
                    bitwise_out
                    and not bool(torch.isnan(out_c12).any())
                    and bool(torch.equal(out_bf.view(torch.int32), out_c12.view(torch.int32)))
                )

            # Determinism check on c12.
            out_c12.fill_(float("nan"))
            run_c12(0)
            torch.cuda.synchronize()
            ref_bits = out_c12.view(torch.int32).clone()
            out_c12.fill_(float("nan"))
            run_c12(0)
            torch.cuda.synchronize()
            det_c12 = bool(torch.equal(ref_bits, out_c12.view(torch.int32)))

            # Precompute per-rotation routing tables for isolated gate_up and down graph timing.
            rot_routes = []
            for i in range(REPS):
                r_ids = torch.empty(M, TOPK, dtype=torch.int32, device="cuda")
                r_wts = torch.empty(M, TOPK, dtype=f32, device="cuda")
                r_uexp = torch.empty(TOPK * M, dtype=torch.int32, device="cuda")
                r_umask = torch.empty(TOPK * M, dtype=torch.int32, device="cuda")
                r_nu = torch.empty(1, dtype=torch.int32, device="cuda")
                mod_v2.launch("moe_router_topk_v2", (1,), (256,), [rl_rot[i], M, r_ids, r_wts, r_uexp, r_umask, r_nu])
                rot_routes.append((r_ids, r_wts, r_uexp, r_umask, r_nu))
            h_bf.zero_()
            h_c12.zero_()
            torch.cuda.synchronize()

            def run_bf_gu(i, M=M):
                _, _, r_uexp, r_umask, r_nu = rot_routes[i % REPS]
                mod_v2.launch("moe_gate_up_dyn_v2", (I // 4, TOPK * M), (256,), [gu, x, r_uexp, r_umask, r_nu, h_bf, M])

            def run_c12_gu(i, M=M):
                _, _, r_uexp, r_umask, r_nu = rot_routes[i % REPS]
                mod_c12.launch(
                    "moe_gate_up_c12_dyn_v2", (I // 4, TOPK * M), (256,),
                    [
                        gu_enc["mant"], gu_enc["expn"], gu_enc["esc_off"], gu_enc["esc_idx"],
                        gu_enc["esc_val"], gu_enc["e0"], gu_enc["tile_rows"],
                        x, r_uexp, r_umask, r_nu, h_c12, M,
                    ],
                )

            def run_bf_dn(i, M=M):
                r_ids, r_wts, r_uexp, r_umask, r_nu = rot_routes[i % REPS]
                mod_v2.launch(
                    "moe_down_dyn_v2", (H // 8, TOPK * M), (128,),
                    [dn, h_bf, r_uexp, r_umask, r_nu, r_ids, r_wts, part_bf, M],
                )

            def run_c12_dn(i, M=M):
                r_ids, r_wts, r_uexp, r_umask, r_nu = rot_routes[i % REPS]
                mod_c12.launch(
                    "moe_down_c12_dyn_v2", (H // 8, TOPK * M), (128,),
                    [
                        dn_enc["mant"], dn_enc["expn"], dn_enc["esc_off"], dn_enc["esc_idx"],
                        dn_enc["esc_val"], dn_enc["e0"], dn_enc["tile_rows"],
                        h_c12, r_uexp, r_umask, r_nu, r_ids, r_wts, part_c12, M,
                    ],
                )

            t_bf = graph_time(run_bf)
            t_c12 = graph_time(run_c12)
            t_bf_gu = graph_time(run_bf_gu)
            t_c12_gu = graph_time(run_c12_gu)
            t_bf_dn = graph_time(run_bf_dn)
            t_c12_dn = graph_time(run_c12_dn)

            bf16_bytes = nu_v * 3 * H * I * 2
            gu_bytes = nu_v * 2 * H * I * 2
            dn_bytes = nu_v * H * I * 2
            row = {
                "layer": layer,
                "M": M,
                "union": nu_v,
                "lossless_roundtrip": bool(gu_lossless and dn_lossless),
                "bitwise_h": bitwise_h,
                "bitwise_part": bitwise_part,
                "bitwise_out": bitwise_out,
                "batch_invariant": batch_inv,
                "det_c12": det_c12,
                "escape_rate": round(tot_esc_rate, 6),
                "bytes_ratio": round(tot_bytes_ratio, 4),
                "bf16_us": round(t_bf, 2),
                "c12_us": round(t_c12, 2),
                "speedup": round(t_bf / t_c12, 3),
                "bf16_GBps": round(bf16_bytes / t_bf / 1e3, 1),
                "c12_eff_GBps": round(bf16_bytes / t_c12 / 1e3, 1),
                "c12_actual_GBps": round(bf16_bytes * tot_bytes_ratio / t_c12 / 1e3, 1),
                "bf16_gu_us": round(t_bf_gu, 2),
                "c12_gu_us": round(t_c12_gu, 2),
                "gu_speedup": round(t_bf_gu / t_c12_gu, 3),
                "bf16_gu_GBps": round(gu_bytes / t_bf_gu / 1e3, 1),
                "c12_gu_eff_GBps": round(gu_bytes / t_c12_gu / 1e3, 1),
                "bf16_dn_us": round(t_bf_dn, 2),
                "c12_dn_us": round(t_c12_dn, 2),
                "dn_speedup": round(t_bf_dn / t_c12_dn, 3),
                "bf16_dn_GBps": round(dn_bytes / t_bf_dn / 1e3, 1),
                "c12_dn_eff_GBps": round(dn_bytes / t_c12_dn / 1e3, 1),
            }
            res["rows"].append(row)
            print(
                f"L{layer:2d} M={M} u={nu_v:2d}: bits=(h:{bitwise_h}, part:{bitwise_part}, out:{bitwise_out}, "
                f"inv:{batch_inv}, det:{det_c12}) | full {t_bf:6.1f}->{t_c12:6.1f} us (x{row['speedup']:.3f}, "
                f"{row['bf16_GBps']:6.1f}->{row['c12_eff_GBps']:6.1f} eff GB/s) | "
                f"gu {t_bf_gu:5.1f}->{t_c12_gu:5.1f} (x{row['gu_speedup']:.3f}) | "
                f"dn {t_bf_dn:5.1f}->{t_c12_dn:5.1f} (x{row['dn_speedup']:.3f})",
                flush=True,
            )
            if not (bitwise_h and bitwise_part and bitwise_out and batch_inv and det_c12):
                all_ok = False

        del gate, gu, dn, gu_enc, dn_enc
        W.cache.clear()
        torch.cuda.empty_cache()

    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_path, flush=True)

    if not all_ok:
        raise SystemExit("FAILED: bitwise equality, batch invariance, lossless round-trip, or determinism check failed")


if __name__ == "__main__":
    main()
