// Lossless 12-bit ("c12") v2 MoE expert kernels for strict-BF16 Qwen4 decode (H=2048, I=512, TOPK=8).
// Targets: sm_80 (A100) and sm_120a (RTX PRO 6000). Compile with -O3 -cubin and without --use_fast_math.
//
// Design notes:
// - Weight format (engine/tests/moe_c12_encode.py): row-major per-expert planes
//     gate_up: mant uint8[E][2*I][H], expn uint8[E][2*I][H/2], e0 int32[E] (0..241)
//     down   : mant uint8[E][H][I],   expn uint8[E][H][I/2],   e0 int32[E] (0..241)
//   Each weight stores (sign<<7 | mant7) in mant and a 4-bit exponent offset (e - e0) in 0..14 (15 = escape) in
//   expn (even col in low nibble, odd col in high nibble). Per-tile escape tables (esc_off, esc_idx, esc_val) cover
//   tile_rows consecutive rows per expert; esc_idx MUST be strictly increasing within each [esc_off[t], esc_off[t+1])
//   range (guaranteed by moe_c12_encode.py).
// - Memory access & exact v2 arithmetic parity:
//     * moe_gate_up_c12_dyn_v2: matches moe_gate_up_dyn_v2 (block 256, grid (I/4, 8*M), 1 row/warp, gate+up paired in
//       CTA, 256 B static smem). Issues all 8 streaming (8B mant + 4B expn) loads upfront, decodes once per expert into
//       uint4 w[8], then runs the identical v2 token loop (dot8/dot_pair FMA order, __fadd_rn warp_sum, bf16_round,
//       SiLU, h store).
//     * moe_down_c12_dyn_v2: matches moe_down_dyn_v2 (block 128, grid (H/8, 8*M), 2 consecutive rows/warp). Issues all
//       4 streaming (8B mant + 4B expn) loads upfront, decodes once per expert into uint4 wa/wb/wc/wd, then runs the
//       identical v2 token loop (dot8, warp_sum, slot scan, bf16_round(w * a/b), part store).
// - Register decode & cold escape path:
//     * 8 weights unpack to packed bf16x2 (uint4) via __byte_perm (2 PRMTs to interleave low/high nibbles + 4 PRMTs
//       for exponent pairs + 4 PRMTs for mantissa pairs) and carry-safe 16-bit half addition ((e0*0x10001 + e) << 7),
//       ~4.1 INT ops/weight. Adding e0 in 16-bit halves prevents carry across halves even when e0=241 and nibble=15.
//     * SWAR nibble-15 test skips the cold path for ~90% of warp chunks. Escaped nibbles iterate via __ffs and call
//       a single __noinline__ binary search (c12_escape_lookup), avoiding code bloat and hot-path register pressure.
// - Register estimate & spill avoidance (sm_80 and sm_120a):
//     * c12_escape_lookup (__noinline__): 8 arg regs, 1 return reg, ~11-12 regs peak -> fits in scratch regs, 0 stack.
//     * moe_gate_up_c12_dyn_v2 (__launch_bounds__(256, 2), cap 128 regs/thread on sm_80 & sm_120a):
//         load/decode phase ~60-64 regs (32 weight regs + 7 meta + 8 decode temps + ~12-14 callee);
//         token loop ~76-88 regs (identical to moe_gate_up_dyn_v2: 32 w + up to 32 hoisted x + ~12 loop/meta).
//         ~40 regs headroom below 128 -> 0 spills on both sm_80 and sm_120a.
//     * moe_down_c12_dyn_v2 (__launch_bounds__(128, 8), cap 80 regs/thread on sm_80 & sm_120a):
//         load/decode phase ~44-50 regs (16 weight regs + 8 meta + 8 decode temps + ~12-14 callee);
//         token loop ~40-44 regs (16 w + 8 h + 2 acc + ~14 loop/meta).
//         Cap of 80 gives ~24-30 regs headroom for 0 spills on both sm_80 and sm_120a while still allowing 8 CTAs/SM
//         whenever ptxas compiles to <=64 regs (and 6-7 CTAs/SM otherwise, >5x Little's Law for DRAM saturation).

#include <cuda_bf16.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr unsigned full_warp = 0xffffffffu;

__device__ __forceinline__ uint2 ldg_stream_u64(const uint2* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ldg_stream_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(full_warp, v, o));
    return v;
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float dot_pair(float sum, uint32_t w, uint32_t x) {
    sum = __fmaf_rn(__uint_as_float(w << 16), __uint_as_float(x << 16), sum);
    return __fmaf_rn(__uint_as_float(w & 0xffff0000u), __uint_as_float(x & 0xffff0000u), sum);
}

__device__ __forceinline__ float dot8(float sum, uint4 w, uint4 x) {
    sum = dot_pair(sum, w.x, x.x);
    sum = dot_pair(sum, w.y, x.y);
    sum = dot_pair(sum, w.z, x.z);
    return dot_pair(sum, w.w, x.w);
}

// Cold-path binary search over a tile's strictly increasing escape index range.
// Kept non-inlined and lean (8 arg regs, 1 return reg, ~11-12 peak regs) to avoid caller spills and code bloat.
__device__ __noinline__ uint32_t c12_escape_lookup(
    const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
    const uint16_t* __restrict__ esc_val, int tile, uint32_t target) {
    int lo = __ldg(esc_off + tile);
    int hi = __ldg(esc_off + tile + 1);
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const uint32_t here = __ldg(esc_idx + mid);
        if (here == target) return (uint32_t)__ldg(esc_val + mid);
        if (here < target) lo = mid + 1;
        else hi = mid;
    }
    return 0u;
}

// Assemble two BF16 values packed in a uint32_t from expanded mantissa/sign bytes and exponent nibbles.
// m_exp = [0, s1|m1, 0, s0|m0], e_exp = [0, n1, 0, n0], eb = [0, e0, 0, e0].
__device__ __forceinline__ uint32_t c12_combine_pair(uint32_t m_exp, uint32_t e_exp, uint32_t eb) {
    const uint32_t exp_bits = (eb + e_exp) << 7;
    const uint32_t s_exp = exp_bits | ((m_exp << 8) & 0x80008000u);
    return s_exp | (m_exp & 0x007f007fu);
}

// Decode 8 consecutive row-major c12 weights into exact packed bf16x2 words (uint4).
__device__ __forceinline__ uint4 c12_decode8(
    uint2 mv, uint32_t ev, uint32_t eb,
    const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
    const uint16_t* __restrict__ esc_val, int tile, int local_base) {
    // Adding 1 to each nibble's low 3 bits sets its high bit iff all 3 low bits were 1.
    uint32_t has15 = ((ev & 0x77777777u) + 0x11111111u) & ev & 0x88888888u;
    const uint32_t ev_lo = ev & 0x0f0f0f0fu;
    const uint32_t ev_hi = (ev >> 4) & 0x0f0f0f0fu;
    const uint32_t e03 = __byte_perm(ev_lo, ev_hi, 0x5140u);  // bytes [n3, n2, n1, n0]
    const uint32_t e47 = __byte_perm(ev_lo, ev_hi, 0x7362u);  // bytes [n7, n6, n5, n4]

    uint4 w;
    w.x = c12_combine_pair(__byte_perm(mv.x, 0u, 0x4140u), __byte_perm(e03, 0u, 0x4140u), eb);
    w.y = c12_combine_pair(__byte_perm(mv.x, 0u, 0x4342u), __byte_perm(e03, 0u, 0x4342u), eb);
    w.z = c12_combine_pair(__byte_perm(mv.y, 0u, 0x4140u), __byte_perm(e47, 0u, 0x4140u), eb);
    w.w = c12_combine_pair(__byte_perm(mv.y, 0u, 0x4342u), __byte_perm(e47, 0u, 0x4342u), eb);

    if (__builtin_expect(has15 != 0u, 0)) {
#pragma unroll 1
        while (has15) {
            const int i = (__ffs(has15) - 1) >> 2;
            has15 &= has15 - 1u;
            const uint32_t val = c12_escape_lookup(esc_off, esc_idx, esc_val, tile, (uint32_t)(local_base + i));
            const uint32_t keep = (i & 1) ? 0x0000ffffu : 0xffff0000u;
            const uint32_t ins = (i & 1) ? (val << 16) : val;
            const int word = i >> 1;
            w.x = (word == 0) ? ((w.x & keep) | ins) : w.x;
            w.y = (word == 1) ? ((w.y & keep) | ins) : w.y;
            w.z = (word == 2) ? ((w.z & keep) | ins) : w.z;
            w.w = (word == 3) ? ((w.w & keep) | ins) : w.w;
        }
    }
    return w;
}
}  // namespace

// Qwen4 H=2048, I=512. Block 256, grid (I/4, 8*M). h layout [union capacity][M][I].
// esc_idx must be strictly increasing within each tile's [esc_off[t], esc_off[t + 1]) range.
extern "C" __global__ void __launch_bounds__(256, 2) moe_gate_up_c12_dyn_v2(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn,
    const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
    const uint16_t* __restrict__ esc_val, const int* __restrict__ e0_arr, int tile_rows,
    const bf16* __restrict__ x, const int* __restrict__ experts,
    const uint32_t* __restrict__ masks, const int* __restrict__ count,
    bf16* __restrict__ h, int M) {
    constexpr int H = 2048, I = 512;
    const int u = blockIdx.y;
    if (u >= *count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, pair = warp & 3;
    const int j = blockIdx.x * 4 + pair;
    const int row = j + (warp >= 4 ? I : 0);
    const int e = experts[u];
    const uint32_t mask = masks[u];

    const size_t row_off = ((size_t)e * 2 * I + row) * H;
    const uint2* mant_base = reinterpret_cast<const uint2*>(mant + row_off) + lane;
    const uint32_t* expn_base = reinterpret_cast<const uint32_t*>(expn + (row_off >> 1)) + lane;
    uint2 mv[8];
    uint32_t ev[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        mv[c] = ldg_stream_u64(mant_base + c * 32);
        ev[c] = ldg_stream_u32(expn_base + c * 32);
    }

    const uint32_t eb = (uint32_t)__ldg(e0_arr + e) * 0x00010001u;
    const int tiles_per_e = (2 * I + tile_rows - 1) / tile_rows;
    const int tile = e * tiles_per_e + row / tile_rows;
    const int local_row = (row % tile_rows) * H + lane * 8;

    uint4 w[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        w[c] = c12_decode8(mv[c], ev[c], eb, esc_off, esc_idx, esc_val, tile, local_row + c * 256);
    }

    __shared__ float projection[8][8];
    for (uint32_t active = mask; active; active &= active - 1) {
        const int m = __ffs(active) - 1;
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)m * H) + lane;
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) sum = dot8(sum, w[c], __ldg(src + c * 32));
        sum = warp_sum(sum);
        if (lane == 0) projection[warp][m] = bf16_round(sum);
    }
    __syncthreads();
    // Four lanes per token read the paired gate/up results, with adjacent h stores.
    if (warp == 0) {
        const int m = lane >> 2, p = lane & 3;
        if (mask >> m & 1u) {
            const float gate = projection[p][m], up = projection[p + 4][m];
            h[((size_t)u * M + m) * I + blockIdx.x * 4 + p] =
                __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
        }
    }
}

// Qwen4 H=2048, I=512, TOPK=8. Block 128, grid (H/8, 8*M). Each CTA writes disjoint rows of [M][8][H] FP32 scratch.
// esc_idx must be strictly increasing within each tile's [esc_off[t], esc_off[t + 1]) range.
extern "C" __global__ void __launch_bounds__(128, 8) moe_down_c12_dyn_v2(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn,
    const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
    const uint16_t* __restrict__ esc_val, const int* __restrict__ e0_arr, int tile_rows,
    const bf16* __restrict__ h, const int* __restrict__ experts,
    const uint32_t* __restrict__ masks, const int* __restrict__ count,
    const int* __restrict__ ids, const float* __restrict__ weights,
    float* __restrict__ part, int M) {
    constexpr int H = 2048, I = 512, TOPK = 8;
    const int u = blockIdx.y;
    if (u >= *count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, o = blockIdx.x * 8 + warp * 2;
    const int e = experts[u];

    const size_t row_off = ((size_t)e * H + o) * I;
    const uint2* mant_base = reinterpret_cast<const uint2*>(mant + row_off) + lane;
    const uint32_t* expn_base = reinterpret_cast<const uint32_t*>(expn + (row_off >> 1)) + lane;
    const uint2 ma = ldg_stream_u64(mant_base);
    const uint32_t ea = ldg_stream_u32(expn_base);
    const uint2 mb = ldg_stream_u64(mant_base + 32);
    const uint32_t eb_w = ldg_stream_u32(expn_base + 32);
    const uint2 mc = ldg_stream_u64(mant_base + 64);
    const uint32_t ec = ldg_stream_u32(expn_base + 64);
    const uint2 md = ldg_stream_u64(mant_base + 96);
    const uint32_t ed = ldg_stream_u32(expn_base + 96);

    const uint32_t eb = (uint32_t)__ldg(e0_arr + e) * 0x00010001u;
    const int tiles_per_e = (H + tile_rows - 1) / tile_rows;
    const int tile0 = e * tiles_per_e + o / tile_rows;
    const int local0 = (o % tile_rows) * I + lane * 8;
    const uint4 wa = c12_decode8(ma, ea, eb, esc_off, esc_idx, esc_val, tile0, local0);
    const uint4 wb = c12_decode8(mb, eb_w, eb, esc_off, esc_idx, esc_val, tile0, local0 + 256);

    const int tile1 = e * tiles_per_e + (o + 1) / tile_rows;
    const int local1 = ((o + 1) % tile_rows) * I + lane * 8;
    const uint4 wc = c12_decode8(mc, ec, eb, esc_off, esc_idx, esc_val, tile1, local1);
    const uint4 wd = c12_decode8(md, ed, eb, esc_off, esc_idx, esc_val, tile1, local1 + 256);

    for (uint32_t active = masks[u]; active; active &= active - 1) {
        const int m = __ffs(active) - 1;
        const uint4* src = reinterpret_cast<const uint4*>(h + ((size_t)u * M + m) * I) + lane;
        const uint4 h0 = __ldg(src), h1 = __ldg(src + 32);
        float a = dot8(0.f, wa, h0), b = dot8(0.f, wc, h0);
        a = warp_sum(dot8(a, wb, h1));
        b = warp_sum(dot8(b, wd, h1));
        if (lane == 0) {
            int slot = 0;
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
                if (ids[m * TOPK + k] == e) slot = k;
            const float w = weights[m * TOPK + slot];
            float* dst = part + ((size_t)m * TOPK + slot) * H + o;
            dst[0] = bf16_round(w * a);
            dst[1] = bf16_round(w * b);
        }
    }
}
