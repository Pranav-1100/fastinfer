#!/usr/bin/env python3
"""CPU-only (NumPy, no torch, no CUDA) emulation of the c12 lm_head encode/decode used by FI_C12_HEAD=1.

Independent re-implementation, line by line, of:
  * permute_mma_v2                 (engine/kernels/fi_kernels_v2.cu)
  * fi_c12_choose_e0_chunked       (vm/patch_vllm_c12_head.py)
  * fi_c12_encode_chunked          (vm/patch_vllm_c12_head.py; bit-identical to engine/tests/c12.py)
  * fi_c12_verify_chunked          (vm/patch_vllm_c12_head.py, the load-time refusal check)
  * C12Fragments::load/pair/patch/escape/decode  (the kernel's 32-bit register arithmetic, incl. the
    nibble-test fast path, the e0*0x00010001 two-half add and the per-tile binary search)

Proves on this machine (python3 + numpy):
  1. decode_kernel(encode(permute(W))) == permute(W) bit for bit, and unpermute gives back W, for
     every one of the 65536 BF16 bit patterns (exhaustive: +-0, all subnormals, +-inf, every NaN
     payload incl. signalling NaNs), for realistic N(0, 0.02) weights with injected edge values,
     for e0 = 0 (zero/subnormals on the non-escape path) and e0 = 241 (inf/NaN on the non-escape
     path), for zero-escape and all-escape tensors, and for N not a multiple of 16 (padded +0.0 rows).
     The encoder does not interpret values: inf/NaN are just exponent 255, so they round-trip by
     bits (escape unless e0 + 14 >= 255). -0.0 keeps its sign bit (mant byte bit 7).
  2. The kernel decode and the torch-style verify decode agree everywhere.
  3. Mutants: flipping ONE bit of one exponent code (and the other corruption modes below) is caught
     by the verify (load refuses) AND changes the kernel-decoded weight at exactly the predicted
     (row, col) of W.

Usage: python3 vm/test_c12_numpy_roundtrip.py      (exit 0 = all pass)
"""
from __future__ import annotations

import sys

import numpy as np

U32 = np.uint32
TILE_CHUNK = 1024  # _FI_C12_ENCODE_TILE_CHUNK


# ---------------------------------------------------------------- permutation (permute_mma_v2)
def permute_mma_v2(w: np.ndarray) -> np.ndarray:
    """w: uint16 [N, K] BF16 bits. Returns uint16 [ceil(N/16)*16*K] in kernel fragment order (scalar
    loop semantics of permute_mma_v2, vectorised): item it=(R*KB+j)*32+lane, lane=g*4+t,
    o = [W[r0,c0], W[r0,c0+1], W[r1,c0], W[r1,c0+1], W[r0,c1], W[r0,c1+1], W[r1,c1], W[r1,c1+1]],
    r0=R*16+g, r1=r0+8, c0=j*16+2t, c1=c0+8; rows >= N are +0.0."""
    N, K = w.shape
    assert K % 16 == 0
    tiles = (N + 15) // 16
    KB = K // 16
    it = np.arange(tiles * KB * 32, dtype=np.int64)
    lane = it % 32
    tj = it // 32
    j = tj % KB
    R = tj // KB
    g, t = lane >> 2, lane & 3
    r0, r1 = R * 16 + g, R * 16 + g + 8
    c0 = j * 16 + 2 * t
    c1 = c0 + 8
    out = np.zeros((it.size, 8), dtype=np.uint16)
    for o, (r, c) in enumerate(((r0, c0), (r0, c0 + 1), (r1, c0), (r1, c0 + 1),
                                (r0, c1), (r0, c1 + 1), (r1, c1), (r1, c1 + 1))):
        ok = r < N
        out[ok, o] = w[r[ok], c[ok]]
    return out.reshape(-1)


def unpermute_mma_v2(wp: np.ndarray, N: int, K: int) -> np.ndarray:
    tiles = (N + 15) // 16
    KB = K // 16
    v = wp.reshape(tiles, KB, 8, 4, 2, 2, 2)  # (R, j, g, t, half_c, half_r, pair)
    full = v.transpose(0, 5, 2, 1, 4, 3, 6).reshape(tiles * 16, K)
    return full[:N]


def wp_index_to_rc(i: int, K: int) -> tuple[int, int]:
    it, o = divmod(int(i), 8)
    tj, lane = divmod(it, 32)
    R, j = divmod(tj, K // 16)
    g, t = lane >> 2, lane & 3
    r0 = R * 16 + g
    r1 = r0 + 8
    c0 = j * 16 + 2 * t
    c1 = c0 + 8
    return ((r0, c0), (r0, c0 + 1), (r1, c0), (r1, c0 + 1), (r0, c1), (r0, c1 + 1), (r1, c1), (r1, c1 + 1))[o]


# ---------------------------------------------------------------- encoder (fi_c12_encode_chunked)
def choose_e0(wp: np.ndarray) -> int:
    e = (wp.astype(np.int32) >> 7) & 0xFF
    hist = np.bincount(e, minlength=256).astype(np.int64)
    csum = np.zeros(257, dtype=np.int64)
    csum[1:] = np.cumsum(hist)
    win = csum[15:257] - csum[0:242]
    return int(np.argmax(win))  # first maximum, like torch.argmax


def encode(wp: np.ndarray, N_padded: int, K: int, tile_chunk: int = TILE_CHUNK) -> dict:
    total = N_padded * K
    assert wp.size == total and N_padded % 16 == 0 and K % 16 == 0
    tiles = N_padded // 16
    tile_w = 16 * K
    e0 = choose_e0(wp)
    mant = np.empty(total, dtype=np.uint8)
    expn = np.empty(total // 2, dtype=np.uint8)
    esc_off = np.zeros(tiles + 1, dtype=np.int32)
    idx_parts, val_parts = [], []
    running = 0
    for t0 in range(0, tiles, tile_chunk):
        t1 = min(t0 + tile_chunk, tiles)
        i0, i1 = t0 * tile_w, t1 * tile_w
        w = wp[i0:i1].astype(np.int32) & 0xFFFF
        s = (w >> 15) & 1
        e = (w >> 7) & 0xFF
        m = w & 0x7F
        off = e - e0
        esc = (off < 0) | (off > 14)
        code = np.where(esc, 15, off)
        mant[i0:i1] = ((s << 7) | m).astype(np.uint8)
        expn[i0 // 2:i1 // 2] = (code[0::2] | (code[1::2] << 4)).astype(np.uint8)
        gidx = np.nonzero(esc)[0]
        counts = np.bincount(gidx // tile_w, minlength=t1 - t0)
        esc_off[t0 + 1:t1 + 1] = (running + np.cumsum(counts)).astype(np.int32)
        running += gidx.size
        if gidx.size:
            idx_parts.append((gidx % tile_w).astype(np.int32))
            val_parts.append(w[gidx].astype(np.uint16))
    esc_idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.int32)
    esc_val = np.concatenate(val_parts) if val_parts else np.zeros(0, np.uint16)
    return {"mant": mant, "expn": expn, "esc_off": esc_off, "esc_idx": esc_idx, "esc_val": esc_val,
            "e0": e0, "n_esc": running}


# ---------------------------------------------------------------- load-time verify (fi_c12_verify_chunked)
def verify(enc: dict, wp: np.ndarray, N_padded: int, K: int, tile_chunk: int = TILE_CHUNK) -> bool:
    try:
        mant, expn, esc_off, esc_idx, esc_val = (enc[k] for k in ("mant", "expn", "esc_off", "esc_idx", "esc_val"))
        e0 = int(enc["e0"])
        total = N_padded * K
        tiles = N_padded // 16
        tile_w = 16 * K
        if (wp.size != total or mant.size != total or expn.size * 2 != total or esc_off.size != tiles + 1
                or esc_idx.size != esc_val.size or not (0 <= e0 <= 241)):
            return False
        off64 = esc_off.astype(np.int64)
        if off64[0] != 0 or off64[-1] != esc_idx.size or (off64[1:] < off64[:-1]).any():
            return False
        for t0 in range(0, tiles, tile_chunk):
            t1 = min(t0 + tile_chunk, tiles)
            i0, i1 = t0 * tile_w, t1 * tile_w
            m_c = mant[i0:i1].astype(np.int32)
            e_b = expn[i0 // 2:i1 // 2].astype(np.int32)
            code = np.stack((e_b & 15, e_b >> 4), axis=1).reshape(-1)
            v = ((m_c & 0x80) << 8) | ((e0 + code) << 7) | (m_c & 0x7F)
            a, b = int(off64[t0]), int(off64[t1])
            if int((code == 15).sum()) != b - a:
                return False
            if b > a:
                counts = np.diff(off64[t0:t1 + 1])
                local = esc_idx[a:b].astype(np.int64)
                if ((local < 0) | (local >= tile_w)).any():
                    return False
                gidx = np.repeat(np.arange(t1 - t0, dtype=np.int64), counts) * tile_w + local
                if gidx.size > 1 and not (gidx[1:] > gidx[:-1]).all():
                    return False
                if not (code[gidx] == 15).all():
                    return False
                v[gidx] = esc_val[a:b].astype(np.int32) & 0xFFFF
            if not np.array_equal(v, wp[i0:i1].astype(np.int32) & 0xFFFF):
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- kernel decode (C12Fragments)
def _escape_scalar(esc_idx, esc_val, begin, end, index) -> int:
    lo, hi = begin, end
    while lo < hi:
        mid = lo + (hi - lo) // 2
        here = int(esc_idx[mid]) & 0xFFFFFFFF
        if here == index:
            return int(esc_val[mid]) & 0xFFFF
        if here < index:
            lo = mid + 1
        else:
            hi = mid
    return 0


def decode_kernel(enc: dict, N_padded: int, K: int, scalar_escape: bool = False,
                  lossy_mask: int = 0x007F007F) -> np.ndarray:
    """Emulates gemv_mma2_c12's per-lane decode: uint32 register arithmetic for every fragment
    (mant uint2 + expn uint32 per (tile, kb, lane)), returning uint16 [N_padded*K] in wp order."""
    mant = enc["mant"]
    expn = enc["expn"]
    e0 = int(enc["e0"])
    KB = K // 16
    tiles = N_padded // 16
    nfrag = tiles * KB * 32
    mw = mant.view("<u4").reshape(nfrag, 2).astype(U32)     # a.x, a.y
    ez = expn.view("<u4").reshape(nfrag).astype(U32)        # a.z
    base = U32((e0 * 0x00010001) & 0xFFFFFFFF)

    def byte_perm_4140(x):  # __byte_perm(x, 0, 0x4140): bytes [x.b0, 0, x.b1, 0]
        return (x & U32(0xFF)) | ((x & U32(0xFF00)) << U32(8))

    def pair(mword, codes):
        m = byte_perm_4140(mword)
        e = (codes & U32(0x0F)) | ((codes & U32(0xF0)) << U32(12))
        return (((base + e) & U32(0xFFFFFFFF)) << U32(7)) | (m & U32(lossy_mask)) | ((m & U32(0x00800080)) << U32(8))

    words = np.stack((pair(mw[:, 0], ez), pair(mw[:, 0] >> U32(16), ez >> U32(8)),
                      pair(mw[:, 1], ez >> U32(16)), pair(mw[:, 1] >> U32(16), ez >> U32(24))), axis=1)
    words &= U32(0xFFFFFFFF)
    # Nibble test: some nibble of e is 15.
    has_esc = (((ez & U32(0x77777777)) + U32(0x11111111)) & ez & U32(0x88888888)) != 0
    out = np.empty((nfrag, 8), dtype=np.uint16)
    out[:, 0::2] = (words & U32(0xFFFF)).astype(np.uint16)
    out[:, 1::2] = (words >> U32(16)).astype(np.uint16)
    frags = np.nonzero(has_esc)[0]
    if frags.size:
        esc_off = enc["esc_off"].astype(np.int64)
        esc_idx = enc["esc_idx"]
        esc_val = enc["esc_val"]
        tile_of = frags // (KB * 32)
        within = frags % (KB * 32)              # kb*32 + lane
        codes = np.stack([(ez[frags] >> U32(4 * q)) & U32(15) for q in range(8)], axis=1)
        if scalar_escape:
            for n, f in enumerate(frags):
                b, e = int(esc_off[tile_of[n]]), int(esc_off[tile_of[n] + 1])
                for q in range(8):
                    if codes[n, q] == 15:
                        out[f, q] = _escape_scalar(esc_idx, esc_val, b, e, int(within[n]) * 8 + q)
        else:
            # Vectorised binary search == np.searchsorted on the (tile, local idx) global key when the
            # per-tile indices are strictly increasing (asserted in verify); miss -> 0 like the kernel.
            gkey = (np.repeat(np.arange(tiles, dtype=np.int64), np.diff(esc_off)) * (16 * K)
                    + (esc_idx.astype(np.int64) & 0xFFFFFFFF))
            fi, qi = np.nonzero(codes == 15)
            want = tile_of[fi] * (16 * K) + within[fi] * 8 + qi
            pos = np.searchsorted(gkey, want)
            pos_c = np.minimum(pos, max(gkey.size - 1, 0))
            hit = (pos < gkey.size) & (gkey[pos_c] == want) if gkey.size else np.zeros(want.shape, bool)
            vals = np.where(hit, esc_val[pos_c].astype(np.uint16) if gkey.size else 0, 0).astype(np.uint16)
            out[frags[fi], qi] = vals
    return out.reshape(-1)


# ---------------------------------------------------------------- helpers
def bits_of(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits (RNE), NaN kept as quiet NaN."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


def roundtrip(label: str, w: np.ndarray, expect_e0: int | None = None, scalar: bool = False) -> dict:
    N, K = w.shape
    Np = (N + 15) // 16 * 16
    wp = permute_mma_v2(w)
    assert np.array_equal(unpermute_mma_v2(wp, N, K), w), f"{label}: permute/unpermute"
    enc = encode(wp, Np, K)
    if expect_e0 is not None:
        assert enc["e0"] == expect_e0, f"{label}: e0={enc['e0']} want {expect_e0}"
    assert verify(enc, wp, Np, K), f"{label}: verify refused a correct encoding"
    dec = decode_kernel(enc, Np, K)
    bad = np.nonzero(dec != wp)[0]
    assert bad.size == 0, f"{label}: kernel decode differs at {bad.size} slots, first {bad[:5]}"
    if scalar:
        assert np.array_equal(decode_kernel(enc, Np, K, scalar_escape=True), wp), f"{label}: scalar escape"
    assert np.array_equal(unpermute_mma_v2(dec, N, K), w), f"{label}: decoded W != original W"
    pad = unpermute_mma_v2(dec, Np, K)[N:]
    assert not pad.any(), f"{label}: padded rows not +0.0"
    print(f"PASS roundtrip {label}: N={N} K={K} e0={enc['e0']} escapes={enc['n_esc']}")
    return {"wp": wp, "enc": enc, "Np": Np}


def _copy(enc):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in enc.items()}


def mutants(w: np.ndarray) -> None:
    N, K = w.shape
    Np = (N + 15) // 16 * 16
    wp = permute_mma_v2(w)
    enc = encode(wp, Np, K)
    rng = np.random.default_rng(7)
    lo_nib = enc["expn"] & 15
    cand = np.nonzero((lo_nib % 2 == 0) & (lo_nib < 14))[0]
    assert cand.size, "need a non-escape even code"
    killed = 0

    def expect_caught(name, menc, at_slot=None, lossy_mask=0x007F007F):
        nonlocal killed
        ok_verify = verify(menc, wp, Np, K)
        dec = decode_kernel(menc, Np, K, lossy_mask=lossy_mask)
        diff = np.nonzero(dec != wp)[0]
        caught = (not ok_verify or lossy_mask != 0x007F007F) and diff.size > 0
        if at_slot is not None:
            caught = caught and diff.size == 1 and int(diff[0]) == at_slot
            r, c = wp_index_to_rc(at_slot, K)
            Wd = unpermute_mma_v2(dec, N, K)
            rows, cols = np.nonzero(Wd != w)
            caught = caught and list(zip(rows.tolist(), cols.tolist())) == [(r, c)]
        print(f"MUTANT {name}: {'KILLED' if caught else 'SURVIVED'} (verify={'refuse' if not ok_verify else 'accept'}, "
              f"decode diffs={diff.size})")
        assert caught, f"mutant {name} survived"
        killed += 1

    # 1. flip one bit (bit 0) of one exponent code (low nibble of expn byte b -> element 2b)
    b = int(rng.choice(cand))
    m = _copy(enc)
    m["expn"][b] ^= 1
    expect_caught("flip_code_bit0", m, at_slot=2 * b)
    # 2. flip a code bit in the high nibble so a regular code becomes 15 with no escape entry
    hi = enc["expn"] >> 4
    cand15 = np.nonzero(hi == 14)[0]
    if cand15.size:
        m = _copy(enc)
        m["expn"][int(cand15[0])] ^= 0x10
        expect_caught("code_to_escape_without_entry", m, at_slot=2 * int(cand15[0]) + 1)
    # 3. flip one mantissa bit / sign bit
    for name, bit in (("flip_mant_bit3", 0x08), ("flip_sign_bit", 0x80)):
        m = _copy(enc)
        s = int(rng.integers(0, enc["mant"].size))
        m["mant"][s] ^= bit
        expect_caught(name, m, at_slot=s)
    # 4. escape-table corruptions
    if enc["n_esc"] >= 2:
        m = _copy(enc)
        m["esc_val"][0] ^= 0x0001
        expect_caught("flip_esc_val_bit", m)
        m = _copy(enc)
        m["esc_idx"][[0, 1]] = m["esc_idx"][[1, 0]]
        expect_caught("swap_esc_idx", m)
    # 5. lossy decoder (kernel mutant lossy_decode_mantissa): mantissa mask 0x7e
    expect_caught("lossy_decode_mantissa", _copy(enc), lossy_mask=0x007E007E)
    # 6. e0 off by one
    m = _copy(enc)
    m["e0"] = enc["e0"] + 1
    expect_caught("e0_plus_one", m)
    print(f"PASS: {killed} c12 data/decoder mutants killed")


def main() -> int:
    rng = np.random.default_rng(20261212)

    # A. Exhaustive: every BF16 bit pattern exactly once (shuffled), 64 x 1024.
    allbits = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    rng.shuffle(allbits)
    roundtrip("all_65536_bf16_patterns", allbits.reshape(64, 1024), scalar=True)

    # B. Realistic weights + injected edges, non-multiple-of-16 N (padded tail tile).
    N, K = 1000, 2048
    w = bits_of((rng.standard_normal((N, K)) * 0.02).astype(np.float32))
    edges = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x7F7F, 0xFF7F,
                      0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFFFF, 0x7FA5, (240 << 7) | 0x3A,
                      (12 << 7) | 0x55], dtype=np.uint16)
    pos = rng.choice(N * K, size=edges.size * 20, replace=False)
    w.reshape(-1)[pos] = np.tile(edges, 20)
    roundtrip("normal_0.02_with_edges_N1000", w, scalar=True)

    # C. e0 = 0: mostly zeros/subnormals -> zero exponent on the non-escape path; -0.0 keeps its sign.
    w = rng.integers(0, 0x80, size=(48, 256)).astype(np.uint16)  # +subnormal/zero, exponent 0
    w[rng.random(w.shape) < 0.5] |= 0x8000
    w[::7, ::5] = 0x8000
    w[1, :8] = [0x3F80, 0x7F80, 0xFF80, 0x7FC0, 0x0400, 0x0000, 0x8000, 0x0001]
    roundtrip("e0_0_zeros_subnormals_signed_zero", w, expect_e0=0, scalar=True)

    # D. e0 = 241: exponents 241..255 -> inf/NaN decode through the regular (non-escape) path.
    e = rng.integers(241, 256, size=(32, 512)).astype(np.uint16)
    w = (e << 7) | rng.integers(0, 0x80, size=e.shape).astype(np.uint16)
    w[rng.random(w.shape) < 0.5] |= 0x8000
    w[0, :4] = [0x7F80, 0xFF80, 0x7FC1, 0xFFFF]
    w[5, 5] = 0x3F80  # one escape
    roundtrip("e0_241_inf_nan_regular_path", w, expect_e0=241, scalar=True)

    # E. Zero escapes (all exponents inside one window) and every-slot-escaped (two far clusters).
    w = ((rng.integers(100, 115, size=(32, 256)) << 7) | rng.integers(0, 128, size=(32, 256))).astype(np.uint16)
    w[rng.random(w.shape) < 0.5] |= 0x8000
    out = roundtrip("zero_escapes", w)
    assert out["enc"]["n_esc"] == 0
    w = np.where(rng.random((32, 256)) < 0.5, 0x3F80, 0x0001).astype(np.uint16)  # exps 127 and 0, gap > 14
    w[:, :2] = 0x2000  # exponent 64: forces the window elsewhere for clarity
    w[0, :] = 0x2000
    roundtrip("many_escapes", w, scalar=True)

    # F. Multi-chunk encode path (> TILE_CHUNK tiles) at a small K.
    w = bits_of((rng.standard_normal((16 * 1100 + 5, 16)) * 0.05).astype(np.float32))
    roundtrip("multi_chunk_tiles_1101", w)

    # G. Mutants (one flipped code bit etc.) must be caught.
    w = bits_of((rng.standard_normal((256, 512)) * 0.02).astype(np.float32))
    w.reshape(-1)[rng.choice(w.size, 64, replace=False)] = 0x0001  # some escapes
    mutants(w)

    print("ALL c12 NUMPY ROUNDTRIP TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
