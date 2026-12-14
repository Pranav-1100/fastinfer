"""Lossless 12-bit ("c12") row-major encoder for [E][rows][K] MoE expert BF16 tensors.

Format (reusing tests/c12.py):
  - Per weight: mant byte = sign<<7 | mantissa7; 4-bit exponent offset (e - e0[expert]) in 0..14, 15 = escape.
  - Row-major planes (NOT mma fragment order):
      mant: uint8[E, rows, K]
      expn: uint8[E, rows, K // 2]  (even col in low nibble, odd col in high nibble)
      e0  : int32[E]                (optimal 15-exponent window start per expert, in 0..241)
  - Per-expert row-block escape lists (each tile covers `tile_rows` consecutive rows of an expert):
      tiles_per_e = (rows + tile_rows - 1) // tile_rows
      esc_off: int32[E * tiles_per_e + 1]
      esc_idx: int32[n_esc]  (offset within tile: (row % tile_rows) * K + col)
      esc_val: int16[n_esc]  (exact raw BF16 16-bit pattern)
decode(encode(W)) == W bit for bit (checked by verify())."""
import torch


def choose_e0(w_u16):
    """Pick the start e0 in 0..241 of the 15-value exponent window covering the most weights."""
    e = ((w_u16.to(torch.int32) >> 7) & 0xFF).flatten()
    hist = torch.bincount(e, minlength=256)
    win = hist.unfold(0, 15, 1).sum(1)
    return int(torch.argmax(win))


def encode(W, tile_rows=16):
    """Encode a row-major BF16 tensor W of shape [E, rows, K] (K multiple of 8) into c12 planes.

    Returns a dict of contiguous tensors on W.device plus metadata (tile_rows, shape, n_esc, bytes).
    """
    if W.ndim != 3:
        raise ValueError(f"Expected 3D tensor [E, rows, K], got shape {tuple(W.shape)}")
    if W.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 tensor, got {W.dtype}")
    E, rows, K = W.shape
    if K % 8 != 0:
        raise ValueError(f"K={K} must be a multiple of 8 for 8B mantissa / 4B exponent vector loads")
    if tile_rows < 1:
        raise ValueError(f"tile_rows must be >= 1, got {tile_rows}")

    dev = W.device
    tiles_per_e = (rows + tile_rows - 1) // tile_rows
    tile_w = tile_rows * K

    mant = torch.empty((E, rows, K), dtype=torch.uint8, device=dev)
    expn = torch.empty((E, rows, K // 2), dtype=torch.uint8, device=dev)
    e0_arr = torch.empty((E,), dtype=torch.int32, device=dev)
    esc_off = torch.zeros((E * tiles_per_e + 1,), dtype=torch.int32, device=dev)
    esc_idx_parts = []
    esc_val_parts = []

    for e in range(E):
        we_i16 = W[e].contiguous().view(torch.int16)
        w = we_i16.to(torch.int32) & 0xFFFF
        e0 = choose_e0(w)
        e0_arr[e] = e0

        s = (w >> 15) & 1
        ex = (w >> 7) & 0xFF
        m = w & 0x7F
        off = ex - e0
        esc = (off < 0) | (off > 14)
        code = torch.where(esc, torch.full_like(off, 15), off)

        mant[e] = ((s << 7) | m).to(torch.uint8)
        expn[e] = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)

        gidx = torch.nonzero(esc.flatten(), as_tuple=False).flatten()
        if gidx.numel() > 0:
            counts = torch.bincount(gidx // tile_w, minlength=tiles_per_e)
            esc_off[e * tiles_per_e + 1 : (e + 1) * tiles_per_e + 1] = counts.to(torch.int32)
            esc_idx_parts.append((gidx % tile_w).to(torch.int32))
            esc_val_parts.append(we_i16.flatten()[gidx])

    esc_off[1:] = torch.cumsum(esc_off[1:], dim=0, dtype=torch.int32)
    if esc_idx_parts:
        esc_idx = torch.cat(esc_idx_parts).contiguous()
        esc_val = torch.cat(esc_val_parts).contiguous()
    else:
        esc_idx = torch.empty((0,), dtype=torch.int32, device=dev)
        esc_val = torch.empty((0,), dtype=torch.int16, device=dev)

    n_esc = int(esc_idx.numel())
    nbytes = (
        mant.numel()
        + expn.numel()
        + esc_off.numel() * 4
        + esc_idx.numel() * 4
        + esc_val.numel() * 2
        + e0_arr.numel() * 4
    )
    return {
        "mant": mant.contiguous(),
        "expn": expn.contiguous(),
        "esc_off": esc_off.contiguous(),
        "esc_idx": esc_idx,
        "esc_val": esc_val,
        "e0": e0_arr.contiguous(),
        "tile_rows": int(tile_rows),
        "shape": (int(E), int(rows), int(K)),
        "n_esc": n_esc,
        "bytes": int(nbytes),
    }


def verify(enc, W):
    """Host-side exact decode; returns True iff every weight in [E, rows, K] round-trips bit for bit."""
    if tuple(W.shape) != tuple(enc["shape"]):
        return False
    E, rows, K = W.shape
    tile_rows = enc["tile_rows"]
    tiles_per_e = (rows + tile_rows - 1) // tile_rows
    tile_w = tile_rows * K
    if enc["esc_off"].numel() != E * tiles_per_e + 1:
        return False

    esc_off_cpu = enc["esc_off"].cpu()
    e0_cpu = enc["e0"].cpu()
    total_esc = int(esc_off_cpu[-1])
    if total_esc != int(enc["esc_idx"].numel()) or total_esc != int(enc["esc_val"].numel()):
        return False

    dev = enc["mant"].device
    tile_arange = torch.arange(tiles_per_e, device=dev, dtype=torch.int64)
    for e in range(E):
        mant = enc["mant"][e].to(torch.int32)
        expn = enc["expn"][e].to(torch.int32)
        code = torch.stack([expn & 15, expn >> 4], dim=-1).reshape(rows, K)
        e0 = int(e0_cpu[e])

        code_flat = code.reshape(-1)
        v = (((mant & 0x80) << 8) | ((e0 + code) << 7) | (mant & 0x7F)).reshape(-1)
        # Invalidate every escaped position so it MUST be restored from the escape list.
        esc_mask = code_flat == 15
        v = torch.where(esc_mask, torch.full_like(v, -1), v)

        t0 = e * tiles_per_e
        t1 = t0 + tiles_per_e
        eb = int(esc_off_cpu[t0])
        ee = int(esc_off_cpu[t1])
        if int(esc_mask.sum()) != (ee - eb):
            return False
        if ee > eb:
            off_e = enc["esc_off"][t0 : t1 + 1].to(torch.int64)
            counts = off_e[1:] - off_e[:-1]
            t_ids = torch.repeat_interleave(tile_arange, counts)
            gidx = t_ids * tile_w + enc["esc_idx"][eb:ee].to(torch.int64)
            v[gidx] = enc["esc_val"][eb:ee].to(torch.int32) & 0xFFFF

        w = W[e].to(dev).contiguous().view(torch.int16).to(torch.int32).reshape(-1) & 0xFFFF
        if not bool(torch.equal(v, w)):
            return False
    return True
