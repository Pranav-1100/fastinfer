// fi_moe_k31.cu - K31: SM120 fused NVFP4 routed-MoE decode for small M (1..64 tokens).
//
// Model shape (Qwen4-35B-A3B, TP=1): hidden H=2048, per-expert intermediate I=512, E<=512 experts,
// top-k<=16 (8 in the checkpoint). W4A16: NVFP4 weights (e2m1 codes, ue4m3 per-16 block scales,
// FP32 per-expert global scale) times BF16 activations, FP32 accumulation, warp mma.sync m16n8k16.
//
// Two launches per MoE layer, both graph-capturable and deterministic:
//   fi_k31_gate_up_nt{1,2,4,8}  grid (I/8 = 64, R)  : h[a][j] = bf16(silu(gs13*<x_t, Wg_j>) * gs13*<x_t, Wu_j>)
//   fi_k31_down_nt{1,2,4,8}     grid (H/64 = 32, R) : y[t][n] = bf16(sum_slot tw[a] * gs2 * <h_a, W2_n>)
// R = min(M*topk, E) is an upper bound on the distinct experts U of the step. CTA row blockIdx.y = rank r
// handles the r-th distinct expert in ascending expert id (ranks >= U exit at once). Every active expert's
// weights are therefore read exactly once per step, and all tokens routed to it ride in the MMA N dimension.
//
// Weights are read in place in the layout vLLM keeps after convert_to_nvfp4_moe_kernel_format for the
// FlashInfer CUTLASS / vLLM CUTLASS / b12x backends (packed bytes [E][rows][K/2], low nibble = even k,
// block scales swizzled by swizzle_blockscale) or in the raw ModelOpt layout (flags bit 4 clear).
//
// Dequant (exact): Marlin's e2m1 bit placement gives bf16 bits worth code * 2^-126 (0.5 is a bf16
// subnormal); one mul.rn.bf16x2 by bf16(s_e4m3 * 2^118) yields code * s * 2^-8, which is exact and normal
// (at most 6 significant bits, magnitude in [2^-18, 10.5]). The 2^8 is folded into the FP32 global scale.
// mul.rn.bf16x2 has no .ftz, so the subnormal operand is honoured; fi_k31_probe checks all 16 x 127 cases.
//
// K permutation (no repack, no SMEM for weights): lane l (g = l/4, c = l%4) of a warp loads 16 B
// = 32 codes at k = k0 + 32c + [0, 32) of weight rows g and g+8 for each 128-k unit. From u32 word i
// (codes 8i..8i+7) the bit trick yields pairs P_j = (code 8i+j, code 8i+j+4), j = 0..3. MMA s = 2i+h
// takes A = {P_2h(row g), P_2h(row g+8), P_2h+1(row g), P_2h+1(row g+8)}; the B fragment of the same
// lane is built from the same physical k with prmt, so A and B share one k map per lane quad.
//
// Reductions: gate_up sums its four K-quarter warps in SMEM in fixed order 0+1+2+3. down writes FP32
// partials part[a][n] (one writer per element); the last CTA to finish a 64-row tile (atomic ticket,
// no spinning, no co-residency assumption) sums slots 0..topk-1 in order and writes bf16 y, then resets
// its ticket to 0 so CUDA-graph replays start clean.
//
// Build: nvcc -O3 -std=c++17 -cubin -gencode arch=compute_120a,code=sm_120a -Xptxas -v (no fast-math).

#include <stdint.h>

namespace k31 {

constexpr int H = 2048;                 // hidden size (gate_up K, down N)
constexpr int I = 512;                  // per-expert intermediate size (gate_up N per half, down K)
constexpr int W13_ROW = H / 2;          // bytes per packed w13 row
constexpr int W2_ROW = I / 2;           // bytes per packed w2 row
constexpr int S13_KB = H / 16;          // scale bytes per w13 row
constexpr int S2_KB = I / 16;           // scale bytes per w2 row
constexpr int THREADS = 128;            // 4 warps
constexpr int MAX_LIST = 64;            // tokens per expert per step (NT=8 x 8)
constexpr int MAX_E = 512;              // bitmap capacity
constexpr int FLAG_IDS64 = 1;           // topk_ids are int64 (else int32)
constexpr int FLAG_UP_FIRST = 2;        // w13 rows are [up; gate] (FlashInfer order) instead of [gate; up]
constexpr int FLAG_SWIZZLED = 4;        // block scales in swizzle_blockscale layout (else raw [E][rows][K/16])
constexpr int FLAG_TW_BF16 = 8;         // topk_weights are bf16 (else fp32)

static_assert(H % 512 == 0 && I == 512, "warp tiles assume 4 x 128-k units per warp");

// ------------------------------------------------------------------------------------------------
// PTX helpers
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 ldg_weight(const void* p) {
    // Streamed once per step: do not pollute L1, ask L2 for the whole 256 B row run.
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ldg_act(const void* p) {
    // Activations are re-read by every CTA of the expert: keep them in L1/L2.
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ldg_u16(const void* p) {
    unsigned short v;
    asm("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint16_t f2bf(float f) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float bf2f(uint32_t bits16) {
    return __uint_as_float(bits16 << 16);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Nibbles 3 and 7 of v -> bf16x2 (low half = nibble 3) worth code * 2^-126 each.
__device__ __forceinline__ uint32_t fp4_pair(uint32_t v) {
    return (v & 0x80008000u) | ((v >> 6) & 0x01C001C0u);
}

// ue4m3 scale byte -> bf16x2 (both halves) of s * 2^118, exact.
__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t b) {
    b &= 0xFFu;
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float normal = __uint_as_float(((e + 238u) << 23) | (m << 20));   // 2^(e-7)(1+m/8) * 2^118
    const float subnormal = (float)m * 0x1p109f;                            // m * 2^-9 * 2^118
    uint32_t bits = __float_as_uint(e ? normal : subnormal) >> 16;          // 3 mantissa bits: exact
    bits |= (b & 0x80u) << 8;
    return bits | (bits << 16);
}

// Pairs (code j, code j+4) of word v, scaled: out[j] for j = 0..3.
__device__ __forceinline__ void dequant_word(uint32_t v, uint32_t s2, uint32_t (&out)[4]) {
    out[3] = bmul2(fp4_pair(v), s2);
    out[2] = bmul2(fp4_pair(v << 4), s2);
    out[1] = bmul2(fp4_pair(v << 8), s2);
    out[0] = bmul2(fp4_pair(v << 12), s2);
}

// Byte offset of block scale (row, kb) of expert e. Swizzled = vLLM swizzle_blockscale with
// rows % 128 == 0 and kblocks % 4 == 0 (true for 1024x128 and 2048x32, so no padding).
__device__ __forceinline__ size_t scale_offset(int e, int row, int kb, int rows, int kblocks, bool swz) {
    const size_t base = (size_t)e * rows * kblocks;
    if (!swz) return base + (size_t)row * kblocks + kb;
    return base + ((size_t)((row >> 7) * (kblocks >> 2) + (kb >> 2)) << 9) + ((row & 31) << 4) +
           (((row >> 5) & 3) << 2) + (kb & 3);
}

__device__ __forceinline__ int load_id(const void* ids, int a, bool i64) {
    if (!i64) return reinterpret_cast<const int*>(ids)[a];
    const long long v = reinterpret_cast<const long long*>(ids)[a];
    return (v >= 0 && v < MAX_E) ? (int)v : -1;   // range-check before narrowing
}

// Device-scope acq_rel ticket: releases this CTA's partials (after the CTA barrier) and, for the
// last arriver, acquires every other CTA's partials before its peers read them after the next barrier.
__device__ __forceinline__ unsigned ticket_acq_rel(unsigned* p) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

// ------------------------------------------------------------------------------------------------
// Distinct-expert selection (every CTA recomputes it from topk_ids; A <= 1024 ids, cheap).
// ------------------------------------------------------------------------------------------------
struct Route {
    int expert;   // -1 when rank >= U
    int cnt;      // assignments routed to the expert (list in s_list, ascending a)
    int U;        // distinct valid experts this step
};

__device__ __forceinline__ Route select_route(const void* ids, bool i64, int A, int E, int rank, int* s_list) {
    __shared__ unsigned s_bits[MAX_E / 32];
    __shared__ int s_info[3];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid < MAX_E / 32) s_bits[tid] = 0u;
    if (tid == 0) {
        s_info[0] = -1;
        s_info[1] = 0;
        s_info[2] = 0;
    }
    __syncthreads();
    for (int a = tid; a < A; a += THREADS) {
        const int e = load_id(ids, a, i64);
        if (e >= 0 && e < E) atomicOr(&s_bits[e >> 5], 1u << (e & 31));
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned word = lane < MAX_E / 32 ? s_bits[lane] : 0u;
        const int n = __popc(word);
        int incl = n;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, incl, d);
            if (lane >= d) incl += v;
        }
        const int U = __shfl_sync(0xFFFFFFFFu, incl, 31);
        const int excl = incl - n;
        if (rank < U && rank >= excl && rank < incl) {
            unsigned w = word;
            for (int k = rank - excl; k > 0; --k) w &= w - 1u;
            s_info[0] = lane * 32 + (__ffs((int)w) - 1);
        }
        if (lane == 0) s_info[1] = U;
    }
    __syncthreads();
    Route r;
    r.expert = s_info[0];
    r.U = s_info[1];
    r.cnt = 0;
    if (r.expert < 0) return r;   // block-uniform
    if (tid < 32) {
        int cnt = 0;
        for (int base = 0; base < A; base += 32) {
            const int a = base + lane;
            const bool hit = a < A && load_id(ids, a, i64) == r.expert;
            const unsigned m = __ballot_sync(0xFFFFFFFFu, hit);
            const int pos = cnt + __popc(m & ((1u << lane) - 1u));
            if (hit && pos < MAX_LIST) s_list[pos] = a;
            cnt += __popc(m);
        }
        if (lane == 0) s_info[2] = cnt;
    }
    __syncthreads();
    r.cnt = s_info[2];
    return r;
}

// ------------------------------------------------------------------------------------------------
// Warp tile: 16 weight rows (lane rows g and g+8) x 512 k (4 units of 128) against <= NT*8 activation
// rows. w0/w1 point at the lane's 16 B of unit 0; act at the lane's 32 elements of unit 0 of row 0
// (s_off[col] is added per activation row). s0/s1 hold the two scale bytes (blocks 2c, 2c+1) per unit.
//
// Register budget (k31 round 2): only one u32 word of dequantized A (8 regs) is live at a time, and
// only token tile 0's activations for the current unit (16 regs, issued before the dequant so their
// L1/L2 latency hides under it). Tiles nt >= 1 load the one 16 B activation chunk they need per word.
// Per tile the MMA sequence is still (unit, word i, half h) in lexicographic order, so results are
// bitwise identical to the round-1 schedule.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 act_chunk(const uint16_t* act, const int* s_off, int col, int cnt, int off) {
    uint4 v;
    if (col < cnt) {
        v = ldg_act(act + s_off[col] + off);
    } else {
        v.x = v.y = v.z = v.w = 0u;
    }
    return v;
}

template <int NT>
__device__ __forceinline__ void warp_tile(const uint8_t* w0, const uint8_t* w1, const uint32_t (&s0)[4],
                                          const uint32_t (&s1)[4], const uint16_t* act, const int* s_off,
                                          int cnt, float (&acc)[NT][4]) {
    const int g = (threadIdx.x & 31) >> 2;
    uint4 r0[4], r1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        r0[u] = ldg_weight(w0 + u * 64);
        r1[u] = ldg_weight(w1 + u * 64);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        uint4 x0[4];   // token tile 0, this unit: issued before the dequant
#pragma unroll
        for (int i = 0; i < 4; ++i) x0[i] = act_chunk(act, s_off, g, cnt, u * 128 + 8 * i);
        const uint32_t q0[4] = {r0[u].x, r0[u].y, r0[u].z, r0[u].w};
        const uint32_t q1[4] = {r1[u].x, r1[u].y, r1[u].z, r1[u].w};
        const uint32_t lo0 = scale_bf16x2(s0[u]), hi0 = scale_bf16x2(s0[u] >> 8);
        const uint32_t lo1 = scale_bf16x2(s1[u]), hi1 = scale_bf16x2(s1[u] >> 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t p0[4], p1[4];
            dequant_word(q0[i], i < 2 ? lo0 : hi0, p0);
            dequant_word(q1[i], i < 2 ? lo1 : hi1, p1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt * 8 >= cnt) break;   // warp-uniform
                const uint4 t = nt == 0 ? x0[i] : act_chunk(act, s_off, nt * 8 + g, cnt, u * 128 + 8 * i);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t a[4] = {p0[2 * h], p1[2 * h], p0[2 * h + 1], p1[2 * h + 1]};
                    const uint32_t lo = h ? t.y : t.x, hi = h ? t.w : t.z;
                    mma_bf16(acc[nt], a, prmt(lo, hi, 0x5410u), prmt(lo, hi, 0x7632u));
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// gate_up + SiLU*mul. CTA = 8 intermediate columns j0..j0+7 (16 rows: gate g, up g+8) x full K.
// Warp w owns K quarter [512w, 512w+512).
// ------------------------------------------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void gate_up_body(const uint8_t* __restrict__ w13, const uint8_t* __restrict__ s13,
                                             const float* __restrict__ gs13, const uint16_t* __restrict__ x,
                                             const void* __restrict__ ids, uint16_t* __restrict__ hbuf, int M,
                                             int ldx, int topk, int E, int flags) {
    __shared__ int s_list[MAX_LIST];
    __shared__ int s_off[MAX_LIST];
    __shared__ float s_red[4][NT][4][32];
    const Route r = select_route(ids, flags & FLAG_IDS64, M * topk, E, blockIdx.y, s_list);
    if (r.expert < 0) return;
    const int cnt = r.cnt < NT * 8 ? r.cnt : NT * 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    for (int i = tid; i < cnt; i += THREADS) s_off[i] = (s_list[i] / topk) * ldx;
    __syncthreads();

    const int e = r.expert, j0 = blockIdx.x * 8;
    const bool upf = flags & FLAG_UP_FIRST, swz = flags & FLAG_SWIZZLED;
    const int row_g = (upf ? I : 0) + j0 + g, row_u = (upf ? 0 : I) + j0 + g;
    const uint8_t* base = w13 + (size_t)e * (2 * I) * W13_ROW + warp * 256 + 16 * c;
    uint32_t s0[4], s1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int kb = warp * 32 + u * 8 + 2 * c;
        s0[u] = ldg_u16(s13 + scale_offset(e, row_g, kb, 2 * I, S13_KB, swz));
        s1[u] = ldg_u16(s13 + scale_offset(e, row_u, kb, 2 * I, S13_KB, swz));
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    warp_tile<NT>(base + (size_t)row_g * W13_ROW, base + (size_t)row_u * W13_ROW, s0, s1,
                  x + warp * 512 + 32 * c, s_off, cnt, acc);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int v = 0; v < 4; ++v) s_red[warp][nt][v][lane] = acc[nt][v];
    __syncthreads();
    const float gsc = gs13[e] * 256.0f;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if ((nt & 3) != warp || nt * 8 >= cnt) continue;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
            v[q] = ((s_red[0][nt][q][lane] + s_red[1][nt][q][lane]) + s_red[2][nt][q][lane]) + s_red[3][nt][q][lane];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = nt * 8 + 2 * c + i;
            if (col < cnt) {
                const float gate = v[i] * gsc, up = v[2 + i] * gsc;
                const float hv = gate / (1.0f + expf(-gate)) * up;
                hbuf[(size_t)s_list[col] * I + j0 + g] = f2bf(hv);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// down + weighted top-k sum. CTA = 64 output rows (warp w: rows 16w..16w+15) x full K = 512.
// ------------------------------------------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void down_body(const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
                                          const float* __restrict__ gs2, const uint16_t* __restrict__ hbuf,
                                          const void* __restrict__ ids, const void* __restrict__ tw,
                                          float* __restrict__ part, unsigned* __restrict__ counters,
                                          uint16_t* __restrict__ y, int M, int ldy, int topk, int E, int flags) {
    __shared__ int s_list[MAX_LIST];
    __shared__ int s_off[MAX_LIST];
    __shared__ float s_w[MAX_LIST];
    __shared__ int s_last;
    const bool i64 = flags & FLAG_IDS64;
    const int A = M * topk, tile = blockIdx.x, tid = threadIdx.x;
    const Route r = select_route(ids, i64, A, E, blockIdx.y, s_list);
    if (r.expert < 0) {
        if (r.U == 0 && blockIdx.y == 0)   // no valid route at all: the routed sum is zero
            for (int idx = tid; idx < M * 64; idx += THREADS)
                y[(size_t)(idx >> 6) * ldy + tile * 64 + (idx & 63)] = 0;
        return;
    }
    const int cnt = r.cnt < NT * 8 ? r.cnt : NT * 8;
    const int e = r.expert;
    const float gsc = gs2[e] * 256.0f;
    for (int i = tid; i < cnt; i += THREADS) {
        const int a = s_list[i];
        s_off[i] = a * I;
        const float w = (flags & FLAG_TW_BF16) ? bf2f(reinterpret_cast<const uint16_t*>(tw)[a])
                                               : reinterpret_cast<const float*>(tw)[a];
        s_w[i] = w * gsc;
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const bool swz = flags & FLAG_SWIZZLED;
    const int row0 = tile * 64 + warp * 16 + g, row1 = row0 + 8;
    const uint8_t* base = w2 + (size_t)e * H * W2_ROW + 16 * c;
    uint32_t s0[4], s1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int kb = u * 8 + 2 * c;
        s0[u] = ldg_u16(s2 + scale_offset(e, row0, kb, H, S2_KB, swz));
        s1[u] = ldg_u16(s2 + scale_offset(e, row1, kb, H, S2_KB, swz));
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    warp_tile<NT>(base + (size_t)row0 * W2_ROW, base + (size_t)row1 * W2_ROW, s0, s1, hbuf + 32 * c, s_off, cnt,
                  acc);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (nt * 8 >= cnt) break;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = nt * 8 + 2 * c + i;
            if (col < cnt) {
                const size_t a = (size_t)s_list[col];
                part[a * H + row0] = acc[nt][i] * s_w[col];
                part[a * H + row1] = acc[nt][2 + i] * s_w[col];
            }
        }
    }
    if (r.cnt > NT * 8 && tid < 32) {
        // Only reachable with duplicate expert ids inside a token row (top-k never emits them):
        // assignments past the list capacity get zero partials so the reducer never reads stale data.
        int seen = 0;
        for (int base = 0; base < A; base += 32) {
            const int a = base + (tid & 31);
            const bool hit = a < A && load_id(ids, a, i64) == e;
            const unsigned m = __ballot_sync(0xFFFFFFFFu, hit);
            const int pos = seen + __popc(m & ((1u << (tid & 31)) - 1u));
            if (hit && pos >= NT * 8)
                for (int n = 0; n < 64; ++n) part[(size_t)a * H + tile * 64 + n] = 0.f;
            seen += __popc(m);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = ticket_acq_rel(&counters[tile]) == (unsigned)(r.U - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int idx = tid; idx < M * 64; idx += THREADS) {
        const int t = idx >> 6, n = tile * 64 + (idx & 63);
        float sum = 0.f;
        for (int k = 0; k < topk; ++k) {
            const int a = t * topk + k, ex = load_id(ids, a, i64);
            if (ex >= 0 && ex < E) sum += ld_cg_f32(part + (size_t)a * H + n);
        }
        y[(size_t)t * ldy + n] = f2bf(sum);
    }
    if (tid == 0) counters[tile] = 0u;
}

}  // namespace k31

// ------------------------------------------------------------------------------------------------
// Entry points
// ------------------------------------------------------------------------------------------------
#define K31_GATE_UP(NT, MINB)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MINB) fi_k31_gate_up_nt##NT(                           \
        const uint8_t* w13, const uint8_t* s13, const float* gs13, const uint16_t* x, const void* ids,         \
        uint16_t* hbuf, int M, int ldx, int topk, int E, int flags) {                                          \
        k31::gate_up_body<NT>(w13, s13, gs13, x, ids, hbuf, M, ldx, topk, E, flags);                           \
    }

#define K31_DOWN(NT, MINB)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128, MINB) fi_k31_down_nt##NT(                              \
        const uint8_t* w2, const uint8_t* s2, const float* gs2, const uint16_t* hbuf, const void* ids,         \
        const void* tw, float* part, unsigned* counters, uint16_t* y, int M, int ldy, int topk, int E,         \
        int flags) {                                                                                           \
        k31::down_body<NT>(w2, s2, gs2, hbuf, ids, tw, part, counters, y, M, ldy, topk, E, flags);             \
    }

// Min resident CTAs per SM (register cap 65536 / (128 * MINB), rounded down to 8, at most 255). The
// builder (fi_k31.compile_cubin) lowers a variant's MINB if ptxas spills it; defaults: 128 / 168 / 255 / 255.
#ifndef K31_MINB_NT1
#define K31_MINB_NT1 4
#endif
#ifndef K31_MINB_NT2
#define K31_MINB_NT2 3
#endif
#ifndef K31_MINB_NT4
#define K31_MINB_NT4 2
#endif
#ifndef K31_MINB_NT8
#define K31_MINB_NT8 2
#endif
K31_GATE_UP(1, K31_MINB_NT1)
K31_GATE_UP(2, K31_MINB_NT2)
K31_GATE_UP(4, K31_MINB_NT4)
K31_GATE_UP(8, K31_MINB_NT8)
K31_DOWN(1, K31_MINB_NT1)
K31_DOWN(2, K31_MINB_NT2)
K31_DOWN(4, K31_MINB_NT4)
K31_DOWN(8, K31_MINB_NT8)

// out[s * 16 + code] = bf16 bits of the kernel's dequantized value for scale byte s (0..255) and
// e2m1 code (0..15): expected code * e4m3(s) * 2^-8 exactly, for every finite s.
extern "C" __global__ void __launch_bounds__(256, 1) fi_k31_probe(uint16_t* out) {
    const uint32_t s = k31::scale_bf16x2(threadIdx.x);
    const uint32_t words[2] = {0x76543210u, 0xFEDCBA98u};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t p[4];
        k31::dequant_word(words[w], s, p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[threadIdx.x * 16 + w * 8 + j] = (uint16_t)(p[j] & 0xFFFFu);
            out[threadIdx.x * 16 + w * 8 + j + 4] = (uint16_t)(p[j] >> 16);
        }
    }
}
