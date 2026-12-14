"""Lossless 12-bit ("c12") encoder for BF16 weights already in mma fragment order (permute_mma output).
Per weight: mant byte = sign<<7 | mantissa7; 4-bit exponent offset e-e0 in 0..14, 15 = escape (exact BF16 kept in a
per-16-row-tile list). decode(encode(W)) == W bit for bit (checked by verify())."""
import torch


def choose_e0(wp_u16):
    e = ((wp_u16.to(torch.int32) >> 7) & 0xFF).flatten()
    hist = torch.bincount(e, minlength=256)
    win = torch.stack([hist[i:i + 15].sum() for i in range(0, 242)])
    return int(torch.argmax(win))


def encode(wp, N, K):
    """wp: bf16 tensor [N*K] in permute_mma order (N multiple of 16). Returns dict of device tensors."""
    w = wp.view(torch.int16).to(torch.int32) & 0xFFFF
    e0 = choose_e0(w)
    s = (w >> 15) & 1; e = (w >> 7) & 0xFF; m = w & 0x7F
    off = e - e0
    esc = (off < 0) | (off > 14)
    code = torch.where(esc, torch.full_like(off, 15), off)
    mant = ((s << 7) | m).to(torch.uint8)
    expn = (code[0::2] | (code[1::2] << 4)).to(torch.uint8)
    tile_w = 16 * K
    gidx = torch.nonzero(esc.flatten()).flatten()
    tiles = (N + 15) // 16
    counts = torch.bincount(gidx // tile_w, minlength=tiles)
    esc_off = torch.zeros(tiles + 1, dtype=torch.int32, device=wp.device)
    esc_off[1:] = torch.cumsum(counts, 0).to(torch.int32)
    esc_idx = (gidx % tile_w).to(torch.int32)
    esc_val = w.flatten()[gidx].to(torch.int32)
    return {"mant": mant.contiguous(), "expn": expn.contiguous(), "esc_off": esc_off, "esc_idx": esc_idx.contiguous(),
            "esc_val": esc_val.to(torch.int16).contiguous(), "e0": e0, "n_esc": int(gidx.numel()),
            "bytes": mant.numel() + expn.numel() + esc_off.numel() * 4 + esc_idx.numel() * 6}


def verify(enc, wp, N, K):
    """Host-side exact decode; returns True iff every weight round-trips bit for bit."""
    mant = enc["mant"].to(torch.int32); code = torch.stack([enc["expn"].to(torch.int32) & 15, enc["expn"].to(torch.int32) >> 4], 1).flatten()
    v = ((mant & 0x80) << 8) | ((enc["e0"] + code) << 7) | (mant & 0x7F)
    tile_w = 16 * K
    off = enc["esc_off"].to(torch.int64)
    gidx = torch.repeat_interleave(torch.arange(len(off) - 1, device=v.device), off[1:] - off[:-1]) * tile_w + enc["esc_idx"].to(torch.int64)
    # Tile bases turn the per-tile escape indices into one ordered list.
    assert bool((gidx[1:] > gidx[:-1]).all()), "c12 esc_idx must be strictly increasing within each tile"
    v[gidx] = enc["esc_val"].to(torch.int32) & 0xFFFF
    w = wp.view(torch.int16).to(torch.int32) & 0xFFFF
    return bool(torch.equal(v, w))
