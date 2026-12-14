"""Numpy reference for K31: exact NVFP4 data layout, the kernel's bit-level dequant, its lane/fragment
maps, its routing compaction, and an end-to-end emulation of its numerics (FP32 epilogues, bf16 h,
fixed-order reductions) to compare with a plain FP64 MoE.

Only numpy. Every function mirrors a named piece of engine/kernels/fi_moe_k31.cu.
"""
from __future__ import annotations

import numpy as np

H, I = 2048, 512
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)
SEL_LO, SEL_HI = 0x5410, 0x7632


# ------------------------------------------------------------------------------------------------
# Scalar formats
# ------------------------------------------------------------------------------------------------
def decode_e4m3(code):
    """e4m3fn byte(s) -> float64 (NaN for 0x7F / 0xFF)."""
    c = np.asarray(code, dtype=np.int64) & 0xFF
    sign = np.where(c & 0x80, -1.0, 1.0)
    e, m = (c >> 3) & 15, c & 7
    value = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    return np.where((c & 0x7F) == 0x7F, np.nan, sign * value)


def bf16_to_f64(bits):
    b = np.asarray(bits, dtype=np.uint32) & 0xFFFF
    return (b << 16).astype(np.uint32).view(np.float32).astype(np.float64)


def f32_to_bf16_bits(values):
    """Round-to-nearest-even float32 -> bf16 bits (finite inputs)."""
    f = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    u = f.view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def round_bf16(values):
    return bf16_to_f64(f32_to_bf16_bits(values))


def exact_bf16_bits(value):
    """bf16 bits of a float64 that must be exactly representable (asserts it)."""
    bits = int(f32_to_bf16_bits(np.float32(value)).reshape(-1)[0])
    assert float(bf16_to_f64(bits)) == value, value
    return bits


# ------------------------------------------------------------------------------------------------
# Kernel bit tricks (fp4_pair, scale_bf16x2, mul.rn.bf16x2, dequant_word, prmt)
# ------------------------------------------------------------------------------------------------
def fp4_pair(v):
    v = np.uint32(v)
    return np.uint32((v & np.uint32(0x80008000)) | ((v >> np.uint32(6)) & np.uint32(0x01C001C0)))


def scale_bf16x2(b):
    b = int(b) & 0xFF
    e, m = (b >> 3) & 15, b & 7
    if e:
        f32 = np.array([((e + 238) << 23) | (m << 20)], dtype=np.uint32).view(np.float32)[0]
    else:
        f32 = np.float32(m) * np.float32(2.0 ** 109)
    bits = int(np.array([f32], dtype=np.float32).view(np.uint32)[0]) >> 16
    assert (int(np.array([f32], dtype=np.float32).view(np.uint32)[0]) & 0xFFFF) == 0
    bits |= (b & 0x80) << 8
    return np.uint32(bits | (bits << 16))


def bmul2(a, b):
    """mul.rn.bf16x2 on operands whose exact product is representable (subnormals honoured)."""
    out = 0
    for shift in (0, 16):
        x = bf16_to_f64((int(a) >> shift) & 0xFFFF)
        y = bf16_to_f64((int(b) >> shift) & 0xFFFF)
        out |= exact_bf16_bits(float(x * y)) << shift
    return np.uint32(out)


def dequant_word(v, s2):
    """[P0, P1, P2, P3]: Pj = bf16x2 (code j, code j+4) of word v times the scale."""
    v = int(v)
    return [bmul2(fp4_pair((v << (12 - 4 * j)) & 0xFFFFFFFF), s2) for j in range(4)]


def prmt(a, b, sel):
    src = [(int(a) >> (8 * i)) & 0xFF for i in range(4)] + [(int(b) >> (8 * i)) & 0xFF for i in range(4)]
    out = 0
    for i in range(4):
        nib = (sel >> (4 * i)) & 0xF
        assert nib < 8
        out |= src[nib] << (8 * i)
    return np.uint32(out)


def kernel_code_value(code, scale_byte):
    """Value the kernel feeds to the MMA for e2m1 code and scale byte (= code * s * 2^-8)."""
    word = int(code) & 0xF          # nibble 0 -> pair P0 low half
    p = dequant_word(word, scale_bf16x2(scale_byte))[0]
    return bf16_to_f64(int(p) & 0xFFFF)


# ------------------------------------------------------------------------------------------------
# Layouts
# ------------------------------------------------------------------------------------------------
def scale_offset(e, row, kb, rows, kblocks, swizzled):
    e, row, kb = (np.asarray(v, dtype=np.int64) for v in (e, row, kb))
    base = e * rows * kblocks
    if not swizzled:
        return base + row * kblocks + kb
    return (base + (((row >> 7) * (kblocks >> 2) + (kb >> 2)) << 9) + ((row & 31) << 4) +
            (((row >> 5) & 3) << 2) + (kb & 3))


def swizzle_blockscale(scale):
    """vLLM nvfp4_utils.swizzle_blockscale on a [E, rows, kblocks] uint8 array (no padding cases too)."""
    e, m, k = scale.shape
    mp, kp = -(-m // 128) * 128, -(-k // 4) * 4
    padded = np.zeros((e, mp, kp), dtype=scale.dtype)
    padded[:, :m, :k] = scale
    return padded.reshape(e, mp // 128, 4, 32, kp // 4, 4).transpose(0, 1, 4, 3, 2, 5).reshape(e, mp, kp).copy()


def pack_fp4(codes):
    """[..., K] codes 0..15 -> [..., K/2] bytes, low nibble = even k (ModelOpt / vLLM order)."""
    codes = np.asarray(codes, dtype=np.uint8)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def unpack_fp4(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2], out[..., 1::2] = packed & 0xF, packed >> 4
    return out


def dequant_fp64(packed, scales_raw, gscale):
    """Truth: E2M1[code] * e4m3(scale of its 16-block) * per-expert global scale, float64 [E, rows, K]."""
    codes = unpack_fp4(packed)
    s = decode_e4m3(scales_raw).repeat(16, axis=-1)
    return E2M1[codes] * s * np.asarray(gscale, dtype=np.float64).reshape(-1, 1, 1)


def kernel_weights(packed, scale_bytes, swizzled):
    """Values the kernel's MMA sees (code * s * 2^-8), gathering scales through scale_offset like the kernel."""
    e, rows, half = packed.shape
    k = half * 2
    kblocks = k // 16
    table = kernel_table()
    rr, kb = np.meshgrid(np.arange(rows), np.arange(kblocks), indexing="ij")
    flat = np.asarray(scale_bytes, dtype=np.uint8).reshape(-1)
    out = np.empty((e, rows, k), dtype=np.float32)   # bf16-exact values, so float32 is lossless
    for ei in range(e):
        sbytes = flat[scale_offset(ei, rr, kb, rows, kblocks, swizzled)].astype(np.intp)
        out[ei] = table[np.repeat(sbytes, 16, axis=-1), unpack_fp4(packed[ei]).astype(np.intp)]
    return out


_TABLE = None


def kernel_table():
    """[256, 16] float32: the kernel's MMA operand for (scale byte, e2m1 code)."""
    global _TABLE
    if _TABLE is None:
        _TABLE = np.array([[kernel_code_value(c, s) if (s & 0x7F) != 0x7F else np.nan for c in range(16)]
                           for s in range(256)], dtype=np.float32)
    return _TABLE


def nvfp4_quantize(w, rng=None):
    """ModelOpt-style NVFP4 of float weights [E, rows, K]: (packed, raw scales uint8, global scale [E])."""
    w = np.asarray(w, dtype=np.float64)
    e = w.shape[0]
    blocks = w.reshape(e, w.shape[1], -1, 16)
    amax_e = np.abs(w).reshape(e, -1).max(axis=1)
    gscale = np.where(amax_e > 0, amax_e / (6.0 * 448.0), 1.0)
    want = np.abs(blocks).max(axis=-1) / 6.0 / gscale.reshape(-1, 1, 1)
    codes_e4m3 = np.arange(127)
    values_e4m3 = decode_e4m3(codes_e4m3)
    idx = np.clip(np.searchsorted(values_e4m3, want), 0, 126)       # round scale up: no clipping
    scale_bytes = codes_e4m3[idx].astype(np.uint8)
    s = values_e4m3[idx] * gscale.reshape(-1, 1, 1)
    q = np.where(s[..., None] > 0, blocks / np.where(s[..., None] > 0, s[..., None], 1), 0)
    mags = E2M1[:8]
    nearest = np.abs(np.abs(q)[..., None] - mags).argmin(axis=-1)
    codes = (nearest | np.where(q < 0, 8, 0)).astype(np.uint8).reshape(w.shape)
    return pack_fp4(codes), scale_bytes, gscale


# ------------------------------------------------------------------------------------------------
# Fragment maps (one 128-k unit, one warp, 16 weight rows)
# ------------------------------------------------------------------------------------------------
def unit_maps():
    """For MMA s (0..7): A[s][(row, col)] -> (lane, physical k in unit), B[s][(krow, n)] -> (lane, physical k).

    A logical (row r, col kk): lanes g = r % 8, c from kk; row r < 8 -> weight row g, else g + 8.
    """
    a_map, b_map = [], []
    for s in range(8):
        i, h = divmod(s, 2)
        amap, bmap = {}, {}
        for lane in range(32):
            g, c = divmod(lane, 4)
            # pair (code 8i+j, code 8i+j+4) of the lane's 32-code chunk at k = 32c
            pair = lambda j: (32 * c + 8 * i + j, 32 * c + 8 * i + j + 4)  # noqa: E731
            a01, a45 = pair(2 * h), pair(2 * h + 1)
            for r_off in (0, 8):
                amap[(g + r_off, 2 * c)] = (lane, a01[0])
                amap[(g + r_off, 2 * c + 1)] = (lane, a01[1])
                amap[(g + r_off, 2 * c + 8)] = (lane, a45[0])
                amap[(g + r_off, 2 * c + 9)] = (lane, a45[1])
            bmap[(2 * c, g)] = (lane, a01[0])
            bmap[(2 * c + 1, g)] = (lane, a01[1])
            bmap[(2 * c + 8, g)] = (lane, a45[0])
            bmap[(2 * c + 9, g)] = (lane, a45[1])
        a_map.append(amap)
        b_map.append(bmap)
    return a_map, b_map


def emulate_unit(row_bytes, scale_bytes, x_unit):
    """Lane-level emulation of warp_tile for one unit.

    row_bytes [16, 64] packed codes (k 0..127) of weight rows 0..15 (rows g / g+8 of the warp),
    scale_bytes [16, 8], x_unit [8, 128] bf16 values. Returns D [16, 8] float64 = sum over 8 MMAs.
    """
    xbits = f32_to_bf16_bits(x_unit).astype(np.uint32)
    d = np.zeros((16, 8))
    afrag = np.zeros((8, 32, 4), dtype=np.uint32)
    bfrag = np.zeros((8, 32, 2), dtype=np.uint32)
    for lane in range(32):
        g, c = divmod(lane, 4)
        words = {}
        for r_off in (0, 8):
            chunk = row_bytes[g + r_off, 16 * c:16 * c + 16]
            words[r_off] = [int.from_bytes(bytes(chunk[4 * i:4 * i + 4]), "little") for i in range(4)]
        sc = {r_off: (scale_bf16x2(scale_bytes[g + r_off, 2 * c]), scale_bf16x2(scale_bytes[g + r_off, 2 * c + 1]))
              for r_off in (0, 8)}
        xr = [int(xbits[g, 32 * c + 2 * m]) | (int(xbits[g, 32 * c + 2 * m + 1]) << 16) for m in range(16)]
        for i in range(4):
            p0 = dequant_word(words[0][i], sc[0][i // 2])
            p1 = dequant_word(words[8][i], sc[8][i // 2])
            for h in range(2):
                s = 2 * i + h
                afrag[s, lane] = [p0[2 * h], p1[2 * h], p0[2 * h + 1], p1[2 * h + 1]]
                lo, hi = xr[4 * i + h], xr[4 * i + 2 + h]
                bfrag[s, lane] = [prmt(lo, hi, SEL_LO), prmt(lo, hi, SEL_HI)]
    for s in range(8):
        a = np.zeros((16, 16))
        b = np.zeros((16, 8))
        for lane in range(32):
            g, c = divmod(lane, 4)
            regs = afrag[s, lane]
            for reg, (row, col) in enumerate(((g, 2 * c), (g + 8, 2 * c), (g, 2 * c + 8), (g + 8, 2 * c + 8))):
                a[row, col] = bf16_to_f64(int(regs[reg]) & 0xFFFF)
                a[row, col + 1] = bf16_to_f64(int(regs[reg]) >> 16)
            for reg, krow in enumerate((2 * c, 2 * c + 8)):
                b[krow, g] = bf16_to_f64(int(bfrag[s, lane][reg]) & 0xFFFF)
                b[krow + 1, g] = bf16_to_f64(int(bfrag[s, lane][reg]) >> 16)
        d += a @ b
    return d


# ------------------------------------------------------------------------------------------------
# Routing compaction (select_route)
# ------------------------------------------------------------------------------------------------
def select_routes(ids, n_experts):
    """(U, experts ascending, {expert: [assignment indices ascending]}) over valid ids."""
    flat = np.asarray(ids).reshape(-1)
    valid = [(a, int(e)) for a, e in enumerate(flat) if 0 <= e < n_experts]
    experts = sorted({e for _, e in valid})
    lists = {e: [a for a, x in valid if x == e] for e in experts}
    return len(experts), experts, lists


def grids(m, topk, n_experts):
    ranks = min(m * topk, n_experts)
    return (I // 8, ranks), (H // 64, ranks)


# ------------------------------------------------------------------------------------------------
# End to end
# ------------------------------------------------------------------------------------------------
def silu(z):
    return z / (1.0 + np.exp(-z))


def moe_fp64(x, ids, tw, w13, w2, round_h=True):
    """Plain FP64 routed MoE. w13 [E, 2I, H] gate rows first, w2 [E, H, I] (global scales folded in)."""
    m, topk = ids.shape
    y = np.zeros((m, H))
    for t in range(m):
        for k in range(topk):
            e = int(ids[t, k])
            if not 0 <= e < w13.shape[0]:
                continue
            gate = w13[e, :I] @ x[t]
            up = w13[e, I:] @ x[t]
            h = silu(gate) * up
            if round_h:
                h = round_bf16(h)
            y[t] += float(tw[t, k]) * (w2[e] @ h)
    return y


def nt_for(m):
    """Token tiles of 8 per expert the launcher picks for a step of m tokens (fi_k31.nt_for)."""
    for nt in (1, 2, 4, 8):
        if m <= 8 * nt:
            return nt
    raise ValueError(m)


def emulate(x, ids, tw, w13_bytes, s13_bytes, gs13, w2_bytes, s2_bytes, gs2, *, up_first, swizzled,
            nt_cap=None):
    """Kernel numerics: kernel-path weights, FP32 epilogue order, bf16 h, f32 partials, f32 slot sum.

    Assignments of one expert past the list capacity 8 * NT (only reachable with duplicate ids inside a
    token row) contribute exact zeros, as in the kernel.
    """
    n_experts = w13_bytes.shape[0]
    m, topk = ids.shape
    if nt_cap is None:
        nt_cap = nt_for(m)
    f32 = np.float32
    wk13 = kernel_weights(w13_bytes, s13_bytes, swizzled)          # [E, 2I, H] = code*s*2^-8
    wk2 = kernel_weights(w2_bytes, s2_bytes, swizzled)             # [E, H, I]
    g_rows = slice(I, 2 * I) if up_first else slice(0, I)
    u_rows = slice(0, I) if up_first else slice(I, 2 * I)
    u_count, experts, lists = select_routes(ids, n_experts)
    a_total = m * topk
    hbuf = np.zeros((a_total, I))
    part = np.zeros((a_total, H), dtype=np.float32)
    for e in experts:
        assigns = lists[e][:8 * nt_cap]
        tokens = [a // topk for a in assigns]
        xs = x[tokens]                                             # [cnt, H] bf16 values
        gsc = f32(gs13[e]) * f32(256.0)
        gate = (wk13[e, g_rows] @ xs.T).astype(f32) * gsc          # [I, cnt]
        up = (wk13[e, u_rows] @ xs.T).astype(f32) * gsc
        h = (gate / (f32(1.0) + np.exp(-gate)) * up).astype(f32)
        hbuf[assigns] = round_bf16(h.T)
        gsc2 = f32(gs2[e]) * f32(256.0)
        weights = np.asarray(tw, dtype=np.float32).reshape(-1)[assigns] * gsc2
        acc = (wk2[e] @ hbuf[assigns].T).astype(f32)               # [H, cnt]
        part[assigns] = (acc * weights.astype(f32)).T
    y = np.zeros((m, H), dtype=np.float32)
    flat = np.asarray(ids).reshape(-1)
    for t in range(m):
        s = np.zeros(H, dtype=np.float32)
        for k in range(topk):
            a = t * topk + k
            if 0 <= flat[a] < n_experts:
                s = (s + part[a]).astype(np.float32)
        y[t] = s
    return round_bf16(y), u_count


def bytes_per_step(u, n_layers=40):
    """HBM bytes K31 reads per step for u distinct experts per layer (weights + block scales)."""
    per_expert = 2 * I * H // 2 + 2 * I * H // 16 + H * I // 2 + H * I // 16
    return u * per_expert * n_layers
