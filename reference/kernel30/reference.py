"""CPU oracle for the K30 FP8/BF16 contraction and CUDA tile layout."""
import numpy as np


def decode_e4m3(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    exponent = ((codes >> 3) & 15).astype(np.int32)
    fraction = (codes & 7).astype(np.float32)
    value = np.ldexp(np.where(exponent == 0, fraction / 8, 1 + fraction / 8),
                     np.maximum(exponent, 1) - 7).astype(np.float32)
    value = np.where((codes & 127) == 127, np.float32(np.nan), value)
    return np.copysign(value, np.where(codes & 128, -1, 1)).astype(np.float32)


def bf16_bits(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(values), (bits >> 16).astype(np.uint16) | 0x40, rounded)


def from_bf16(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def fragment_maps(q):
    """Return logical (row,k) and (token,k) to physical lane addresses."""
    a, b = {}, {}
    for lane in range(32):
        g, c = divmod(lane, 4)
        for e in range(8):
            row = g + 8 * ((e // 2) % 2)
            logical_k = 2 * c + e % 2 + (8 if e >= 4 else 0)
            a[row, logical_k] = 16 * c + 4 * q + (e % 2) + (2 if e >= 4 else 0)
        for e in range(4):
            logical_k = 2 * c + e % 2 + (8 if e >= 2 else 0)
            b[g, logical_k] = 16 * c + 4 * q + e
    return a, b


ORDER = tuple(tuple(fragment_maps(q)[0][0, k] for k in range(16)) for q in range(4))


def _sum_ordered(parts):
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def emulate(x_bits, w_codes, scale, plan, *, exact=False):
    """Use the kernel's MMA grouping, then ordered warp/split sums and epilogue.

    exact uses FP64 for indexing verification. Otherwise the reference rounds
    to FP32 at each MMA boundary; the hardware's internal reduction is unspecified.
    The FP32 warp/split additions and the BF16 epilogue are modeled explicitly.
    """
    dtype = np.float64 if exact else np.float32
    x = from_bf16(x_bits).astype(np.float64)
    weights = decode_e4m3(w_codes).astype(np.float64)
    n, k = weights.shape
    if not plan.valid(n, k):
        raise ValueError("invalid emulation plan")
    warp_k = k // (plan.kw * plan.splits)
    splits = []
    for split in range(plan.splits):
        warps = []
        for warp in range(plan.kw):
            start = (split * plan.kw + warp) * warp_k
            acc = np.zeros((len(x), n), dtype=dtype)
            for offset in range(start, start + warp_k, 64):
                for order in ORDER:
                    indices = offset + np.asarray(order)
                    # Round the fused dot-plus-accumulator at the instruction
                    # boundary. Inputs and products are exactly representable.
                    acc = (acc.astype(np.float64) + x[:, indices] @ weights[:, indices].T).astype(dtype)
            warps.append(acc)
        splits.append(_sum_ordered(warps))
    result = _sum_ordered(splits) * np.asarray(scale, dtype=dtype)
    return result if exact else bf16_bits(result)
