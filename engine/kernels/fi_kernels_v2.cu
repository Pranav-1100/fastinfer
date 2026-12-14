// Strict BF16 Qwen4 decode for sm_80 and sm_120a. Compile with -O3 -cubin and without --use_fast_math.
// Dense: keep the legacy logical eight-warp/GY split and both ordered sums. Stream the existing Marlin-style
// A fragments directly into registers. Gather B from cached activations, eliminating the full-K shared copy
// and its entry barrier. Eight independent A loads expose 4 KiB/warp, or 32 KiB/CTA. Two to four resident
// 256-thread blocks give 64-128 KiB of issued weight loads before use (a scheduling budget, not a measurement).
// Shared memory is just 4 KiB/CTA. The 4-CTA launch bound budgets up to 64 registers/thread. A bounded
// grid-stride launch amortizes block setup for lm_head, with one tile per block for the smaller projections.
// Tiny dense: one CTA per pair of output rows, with only the corresponding four lanes loading A. More SMs
// participate, and every legacy K slice and both sums fit in one CTA, removing the separate reduce launch.
// c12: the same fragment stream and MMA order, with packed exponent/mantissa reconstruction in registers.
// A nibble test skips the escape path for ordinary fragments. Sorted legacy escape indices support binary search.
// MoE: one warp per gate or up row, with both paired in the CTA. FC2 uses two rows per warp. The compact union
// loads each expert's weights once for all routed rows. FP32 FMA chains, warp sums and BF16 rounding match v1.
// Router: one warp per token, eight 32-expert groups in registers, parallel top-8 and a linear-time union lookup.
// GDN: 256 CTAs own disjoint 16-row state shards, four warps per CTA. Each lane holds 16 state values across M.
// A separate gated RMS pass consumes the rounded outputs, preserving its head-wide reduction order.
// Launch shapes and scratch layouts are specified at each entry point and exercised by tests/test_v2.py.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr unsigned full_warp = 0xffffffffu;

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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

__device__ __forceinline__ void mma_bf16_16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

struct Bf16Fragments {
    const uint4* weights;
    __device__ __forceinline__ void set_tile(int) {}
    __device__ __forceinline__ uint4 load(size_t i) const { return ldg_stream(weights + i); }
    __device__ __forceinline__ uint4 decode(uint4 a, int, int) const { return a; }
};

struct C12Fragments {
    const uint2* mant;
    const uint32_t* expn;
    const int* offsets;
    const uint32_t* indices;
    const uint16_t* values;
    uint32_t exponent_base;  // e0 replicated in the two 16-bit halves
    int begin, end;

    __device__ __forceinline__ void set_tile(int tile) {
        begin = __ldg(offsets + tile);
        end = __ldg(offsets + tile + 1);
    }
    __device__ __forceinline__ uint4 load(size_t i) const {
        uint4 a;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(a.x), "=r"(a.y) : "l"(mant + i));
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                     : "=r"(a.z) : "l"(expn + i));
        a.w = 0;
        return a;
    }
    __device__ __forceinline__ uint32_t escape(int index) const {
        int lo = begin, hi = end;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            const uint32_t here = __ldg(indices + mid);
            if (here == (uint32_t)index) return __ldg(values + mid);
            if (here < (uint32_t)index) lo = mid + 1;
            else hi = mid;
        }
        return 0;
    }
    __device__ __forceinline__ uint32_t pair(uint32_t mant_word, uint32_t codes) const {
        const uint32_t m = __byte_perm(mant_word, 0, 0x4140);
        // Expand the two nibbles and add e0 independently in each half.
        const uint32_t e = (codes & 0x0fu) | ((codes & 0xf0u) << 12);
        return ((exponent_base + e) << 7) | (m & 0x007f007fu) | ((m & 0x00800080u) << 8);
    }
    __device__ __forceinline__ uint32_t patch(uint32_t pair_bits, uint32_t codes, int first) const {
        if ((codes & 15) == 15) pair_bits = (pair_bits & 0xffff0000u) | escape(first);
        if ((codes & 240) == 240) pair_bits = (pair_bits & 0xffffu) | (escape(first + 1) << 16);
        return pair_bits;
    }
    __device__ __forceinline__ uint4 decode(uint4 a, int kb, int lane) const {
        const uint32_t e = a.z;
        uint4 w = make_uint4(pair(a.x, e), pair(a.x >> 16, e >> 8),
                             pair(a.y, e >> 16), pair(a.y >> 16, e >> 24));
        // Adding one to the low three bits sets a nibble's high bit exactly when all low bits were one.
        if (((e & 0x77777777u) + 0x11111111u) & e & 0x88888888u) {
            const int idx = (kb * 32 + lane) * 8;
            w.x = patch(w.x, e, idx);
            w.y = patch(w.y, e >> 8, idx + 2);
            w.z = patch(w.z, e >> 16, idx + 4);
            w.w = patch(w.w, e >> 24, idx + 6);
        }
        return w;
    }
};

template <int Unroll, bool PairOnly, class Fragments>
__device__ __forceinline__ float4 dense_slice(Fragments weights, const bf16* x, int tile,
                                              int KB, int M, int start, int count, int pair) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t* b = reinterpret_cast<const uint32_t*>(x + (size_t)(g < M ? g : 0) * KB * 16);
    const size_t tile_base = (size_t)tile * KB * 32 + lane;
    const bool load_a = !PairOnly || g == pair;
    float d[4] = {};
    for (int j = 0; j < count; j += Unroll) {
        uint4 raw[Unroll];
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            raw[u] = make_uint4(0, 0, 0, 0);
            if (load_a && j + u < count) raw[u] = weights.load(tile_base + (size_t)(start + j + u) * 32);
        }
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            if (j + u >= count) break;
            const int kb = start + j + u, k = kb * 8 + t;
            const uint32_t b0 = g < M ? __ldg(b + k) : 0;
            const uint32_t b1 = g < M ? __ldg(b + k + 4) : 0;
            const uint4 a = load_a ? weights.decode(raw[u], kb, lane) : make_uint4(0, 0, 0, 0);
            mma_bf16_16816(d, a, b0, b1);
        }
    }
    return make_float4(d[0], d[1], d[2], d[3]);
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ void store_value(float* y, size_t i, float v) { y[i] = v; }

template <class Output>
__device__ __forceinline__ void store_dense(Output y, float4 d, int tile, int N, int M) {
    const int lane = threadIdx.x & 31, row = tile * 16 + (lane >> 2), token = (lane & 3) * 2;
    if (token < M) {
        store_value(y, (size_t)token * N + row, d.x);
        if (row + 8 < N) store_value(y, (size_t)token * N + row + 8, d.z);
    }
    if (token + 1 < M) {
        store_value(y, (size_t)(token + 1) * N + row, d.y);
        if (row + 8 < N) store_value(y, (size_t)(token + 1) * N + row + 8, d.w);
    }
}

template <class Fragments>
__device__ __forceinline__ void dense_stream(Fragments weights, const bf16* x, float* y, int N, int K, int M) {
    __shared__ float4 partial[8][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KB = K / 16, GY = gridDim.y, gy = blockIdx.y;
    const int width = (KB + 8 * GY - 1) / (8 * GY);
    const int start = min(KB, (gy * 8 + warp) * width);
    const int count = min(KB - start, width);
    const int tiles = (N + 15) / 16, stride = gridDim.x;
    for (int tile = blockIdx.x; tile < tiles; tile += stride) {
        weights.set_tile(tile);
        partial[warp][lane] = dense_slice<8, false>(weights, x, tile, KB, M, start, count, 0);
        __syncthreads();
        if (warp == 0 && tile * 16 + (lane >> 2) < N) {
            float4 d = {};
#pragma unroll
            for (int w = 0; w < 8; ++w) d = add4(d, partial[w][lane]);
            store_dense(y + (size_t)gy * 8 * N, d, tile, N, GY == 1 ? M : 8);
        }
        if (tile + stride < tiles) __syncthreads();
    }
}

template <class Fragments, class Output>
__device__ __forceinline__ void dense_tiny(Fragments weights, const bf16* x, Output y,
                                          int N, int K, int M, int gy_count) {
    // 16 logical slices per round. Each slice publishes only the four lanes with the requested row pair.
    extern __shared__ float4 scratch[];
    const int tile = blockIdx.x / 8, pair = blockIdx.x % 8;
    if (tile * 16 + pair >= N) return;
    weights.set_tile(tile);
    const int KB = K / 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slices = 8 * gy_count, width = (KB + slices - 1) / slices;
    const int group = lane >> 2, t = lane & 3;
    constexpr int max_slices_per_warp = 8;
    if (width == 1 && slices <= 16 * max_slices_per_warp) {
        // Prefetch the A and B fragments for all of this warp's slices before the first MMA.
        const bool load_a = group == pair;
        const uint32_t* b = reinterpret_cast<const uint32_t*>(x + (size_t)(group < M ? group : 0) * KB * 16);
        const size_t tile_base = (size_t)tile * KB * 32 + lane;
        uint4 raw[max_slices_per_warp];
        uint32_t b0[max_slices_per_warp], b1[max_slices_per_warp];
#pragma unroll
        for (int i = 0; i < max_slices_per_warp; ++i) {
            const int slice = warp + i * 16;
            if (slice < slices && slice < KB) {
                if (load_a) raw[i] = weights.load(tile_base + (size_t)slice * 32);
                b0[i] = group < M ? __ldg(b + slice * 8 + t) : 0;
                b1[i] = group < M ? __ldg(b + slice * 8 + t + 4) : 0;
            }
        }
#pragma unroll
        for (int i = 0; i < max_slices_per_warp; ++i) {
            const int slice = warp + i * 16;
            if (slice < slices) {
                float d[4] = {};
                if (slice < KB) {
                    const uint4 a = load_a ? weights.decode(raw[i], slice, lane) : make_uint4(0, 0, 0, 0);
                    mma_bf16_16816(d, a, b0[i], b1[i]);
                }
                if (load_a) scratch[slice * 4 + t] = make_float4(d[0], d[1], d[2], d[3]);
            }
        }
    } else {
        for (int slice = warp; slice < slices; slice += 16) {
            const int start = min(KB, slice * width);
            const float4 d = dense_slice<4, true>(weights, x, tile, KB, M, start, min(KB - start, width), pair);
            if (group == pair) scratch[slice * 4 + t] = d;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float4 d = {};
        // Eight groups in parallel, followed by the original serial GY sum in each output lane.
        for (int gy0 = 0; gy0 < gy_count; gy0 += 8) {
            float4 sum = {};
            if (gy0 + group < gy_count) {
#pragma unroll
                for (int w = 0; w < 8; ++w) sum = add4(sum, scratch[((gy0 + group) * 8 + w) * 4 + t]);
            }
            for (int gy = 0; gy < min(gy_count - gy0, 8); ++gy) {
                const int src = gy * 4 + t;
                const float4 value = make_float4(__shfl_sync(full_warp, sum.x, src),
                                                 __shfl_sync(full_warp, sum.y, src),
                                                 __shfl_sync(full_warp, sum.z, src),
                                                 __shfl_sync(full_warp, sum.w, src));
                d = gy_count == 1 ? value : add4(d, value);
            }
        }
        if (group == pair) store_dense(y, d, tile, N, M);
    }
}
}  // namespace

#ifndef FI_DENSE_HELPERS_ONLY
// Wp has ceil(N/16)*16*K elements. K is a multiple of 16.
extern "C" __global__ void permute_mma_v2(const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Wp, int N, int K) {
    const size_t total = (size_t)((N + 15) / 16) * (K / 16) * 32;  // (tile, kblock, lane) items, 8 bf16 each
    for (size_t it = blockIdx.x * (size_t)blockDim.x + threadIdx.x; it < total; it += (size_t)gridDim.x * blockDim.x) {
        const int lane = it % 32; const size_t tj = it / 32;
        const int j = tj % (K / 16); const size_t R = tj / (K / 16);
        const int g = lane >> 2, t = lane & 3;
        const size_t r0 = R * 16 + g, r1 = r0 + 8; const int c0 = j * 16 + 2 * t, c1 = c0 + 8;
        __nv_bfloat16* o = Wp + it * 8;
        o[0] = (r0 < (size_t)N ? W[r0 * K + c0] : __float2bfloat16_rn(0.f)); o[1] = (r0 < (size_t)N ? W[r0 * K + c0 + 1] : __float2bfloat16_rn(0.f)); o[2] = (r1 < (size_t)N ? W[r1 * K + c0] : __float2bfloat16_rn(0.f)); o[3] = (r1 < (size_t)N ? W[r1 * K + c0 + 1] : __float2bfloat16_rn(0.f));
        o[4] = (r0 < (size_t)N ? W[r0 * K + c1] : __float2bfloat16_rn(0.f)); o[5] = (r0 < (size_t)N ? W[r0 * K + c1 + 1] : __float2bfloat16_rn(0.f)); o[6] = (r1 < (size_t)N ? W[r1 * K + c1] : __float2bfloat16_rn(0.f)); o[7] = (r1 < (size_t)N ? W[r1 * K + c1 + 1] : __float2bfloat16_rn(0.f));
    }
}

// Block 256, grid (up to ceil(N/16), legacy GY). GY > 1 writes [GY][8][N] FP32 scratch.
extern "C" __global__ void __launch_bounds__(256, 4) gemv_mma2(
    const bf16* __restrict__ Wp, const bf16* __restrict__ x, float* __restrict__ y, int N, int K, int M) {
    dense_stream(Bf16Fragments{reinterpret_cast<const uint4*>(Wp)}, x, y, N, K, M);
}

// esc_idx must be strictly increasing within each tile's [esc_off[tile], esc_off[tile + 1]) range.
extern "C" __global__ void __launch_bounds__(256, 4) gemv_mma2_c12(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    const bf16* __restrict__ x, float* __restrict__ y, int N, int K, int M) {
    dense_stream(C12Fragments{reinterpret_cast<const uint2*>(mant), reinterpret_cast<const uint32_t*>(expn),
                              esc_off, esc_idx, esc_val, (uint32_t)e0 * 0x00010001u, 0, 0}, x, y, N, K, M);
}

// Tiny for <= 1 MiB. Block 512, grid ceil(N/16)*8, dynamic shared = GY*8*4*sizeof(float4).
// Pass the legacy GY explicitly. Both variants write [M][N] directly.
extern "C" __global__ void __launch_bounds__(512, 2) gemv_mma2_tiny(
    const bf16* __restrict__ Wp, const bf16* __restrict__ x, float* __restrict__ y, int N, int K, int M, int GY) {
    dense_tiny(Bf16Fragments{reinterpret_cast<const uint4*>(Wp)}, x, y, N, K, M, GY);
}

// esc_idx must be strictly increasing within each tile's [esc_off[tile], esc_off[tile + 1]) range.
extern "C" __global__ void __launch_bounds__(512, 2) gemv_mma2_c12_tiny(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    const bf16* __restrict__ x, float* __restrict__ y, int N, int K, int M, int GY) {
    dense_tiny(C12Fragments{reinterpret_cast<const uint2*>(mant), reinterpret_cast<const uint32_t*>(expn),
                            esc_off, esc_idx, esc_val, (uint32_t)e0 * 0x00010001u, 0, 0}, x, y, N, K, M, GY);
}

extern "C" __global__ void gemv_mma2_reduce(const float* __restrict__ partial, float* __restrict__ y,
                                            int N, int M, int GY) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    float d = 0.f;
    for (int gy = 0; gy < GY; ++gy) d = __fadd_rn(d, partial[(size_t)gy * 8 * N + i]);
    y[i] = d;
}

namespace {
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

__device__ __forceinline__ void keep_best(float& best, int& id, float other, int other_id) {
    if (other > best || (other == best && other_id < id)) {
        best = other;
        id = other_id;
    }
}
}  // namespace

// Grid (1), block 256. Same logits, slots, and first-appearance union ABI as moe_router_topk.
extern "C" __global__ void __launch_bounds__(256) moe_router_topk_v2(
    const bf16* __restrict__ logits, int M, int* __restrict__ ids, float* __restrict__ weights,
    int* __restrict__ experts, uint32_t* __restrict__ masks, int* __restrict__ count) {
    __shared__ int positions[256], selected[8][8];
    const int lane = threadIdx.x & 31, m = threadIdx.x >> 5;
    positions[threadIdx.x] = -1;
    if (m < M) {
        float probs[8], maxval = -INFINITY;
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            probs[group] = __bfloat162float(logits[m * 256 + group * 32 + lane]);
            maxval = fmaxf(maxval, probs[group]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            maxval = fmaxf(maxval, __shfl_xor_sync(full_warp, maxval, o));
        float total = 0.f;
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            probs[group] = expf(probs[group] - maxval);
            // The old block sums lane 0 of each warp, even when another lane's XOR tree rounds differently.
            const float group_sum = warp_sum(probs[group]);
            total = __fadd_rn(total, __shfl_sync(full_warp, group_sum, 0));
        }
#pragma unroll
        for (int group = 0; group < 8; ++group) probs[group] /= total;

        float top[8], sum = 0.f;
#pragma unroll 1
        for (int slot = 0; slot < 8; ++slot) {
            float best = -1.f;
            int id = 256;
#pragma unroll
            for (int group = 0; group < 8; ++group)
                keep_best(best, id, probs[group], group * 32 + lane);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(full_warp, best, o);
                const int other_id = __shfl_xor_sync(full_warp, id, o);
                keep_best(best, id, other, other_id);
            }
            if (best < 0.f) id = 0;  // same fallback as the legacy scan for unusable logits
#pragma unroll
            for (int group = 0; group < 8; ++group)
                if (id == group * 32 + lane) probs[group] = -1.f;
            top[slot] = best;
            sum = __fadd_rn(sum, best);
            if (lane == 0) selected[m][slot] = ids[m * 8 + slot] = id;
        }
        if (lane < 8) weights[m * 8 + lane] = top[lane] / sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int m = 0; m < M; ++m) {
            for (int slot = 0; slot < 8; ++slot) {
                const int e = selected[m][slot];
                const int p = positions[e];
                if (p < 0) {
                    positions[e] = n;
                    experts[n] = e;
                    masks[n++] = 1u << m;
                } else {
                    masks[p] |= 1u << m;
                }
            }
        }
        *count = n;
    }
}

// Qwen4 H=2048, I=512. Block 256, grid (I/4, 8*M). h layout [union capacity][M][I].
// Allow more registers for the eight resident weight and activation fragments.
extern "C" __global__ void __launch_bounds__(256, 2) moe_gate_up_dyn_v2(
    const bf16* __restrict__ gu, const bf16* __restrict__ x, const int* __restrict__ experts,
    const uint32_t* __restrict__ masks, const int* __restrict__ count, bf16* __restrict__ h, int M) {
    constexpr int H = 2048, I = 512;
    const int u = blockIdx.y;
    if (u >= *count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, pair = warp & 3;
    const int j = blockIdx.x * 4 + pair;
    const int row = j + (warp >= 4 ? I : 0);
    const int e = experts[u];
    const uint32_t mask = masks[u];
    const uint4* base = reinterpret_cast<const uint4*>(gu + ((size_t)e * 2 * I + row) * H) + lane;
    uint4 w[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) w[c] = ldg_stream(base + c * 32);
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

// Block 128, grid (H/8, 8*M). Each CTA writes disjoint rows of [M][8][H] FP32 scratch.
extern "C" __global__ void __launch_bounds__(128, 8) moe_down_dyn_v2(
    const bf16* __restrict__ dw, const bf16* __restrict__ h, const int* __restrict__ experts,
    const uint32_t* __restrict__ masks, const int* __restrict__ count,
    const int* __restrict__ ids, const float* __restrict__ weights, float* __restrict__ part, int M) {
    constexpr int H = 2048, I = 512, TOPK = 8;
    const int u = blockIdx.y;
    if (u >= *count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, o = blockIdx.x * 8 + warp * 2;
    const int e = experts[u];
    const uint4* base = reinterpret_cast<const uint4*>(dw + ((size_t)e * H + o) * I) + lane;
    const uint4 wa = ldg_stream(base), wb = ldg_stream(base + 32);
    const uint4 wc = ldg_stream(base + 64), wd = ldg_stream(base + 96);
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

extern "C" __global__ void moe_combine_v2(const float* __restrict__ part, float* __restrict__ out, int M) {
    constexpr int H = 2048, TOPK = 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * H) return;
    const int m = i / H, o = i % H;
    float sum = 0.f;
#pragma unroll
    for (int slot = 0; slot < TOPK; ++slot) sum = __fadd_rn(sum, part[(m * TOPK + slot) * H + o]);
    out[i] = sum;
}

// Grid (1), block 256. Builds the first-appearance expert union from external int32 topk_ids [M][8].
// Valid expert IDs are in [0, 256); entries < 0 (or >= 256) are skipped. M is clamped to [0, 8].
extern "C" __global__ void __launch_bounds__(256) moe_union_from_ids_v2(
    const int* __restrict__ ids, int M,
    int* __restrict__ experts, uint32_t* __restrict__ masks, int* __restrict__ count) {
    __shared__ int positions[256], selected[64];
    const int tid = threadIdx.x;
    const int rows = M < 8 ? (M > 0 ? M : 0) : 8;
    positions[tid] = -1;
    if (tid < rows * 8) selected[tid] = ids[tid];
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int m = 0; m < rows; ++m) {
            for (int slot = 0; slot < 8; ++slot) {
                const int e = selected[m * 8 + slot];
                if (e < 0 || e >= 256) continue;
                const int p = positions[e];
                if (p < 0) {
                    positions[e] = n;
                    experts[n] = e;
                    masks[n++] = 1u << m;
                } else {
                    masks[p] |= 1u << m;
                }
            }
        }
        *count = n;
    }
}

// Grid ceil(M*H/256), block 256. Sums the 8 slots in fixed order 0..7, skipping masked ids outside [0, 256),
// and rounds once to BF16 (RNE). Bitwise identical to moe_combine_v2 + float->bf16 RNE on valid routes.
extern "C" __global__ void moe_combine_bf16_v2(
    const float* __restrict__ part, const int* __restrict__ ids, bf16* __restrict__ out, int M) {
    constexpr int H = 2048, TOPK = 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * H) return;
    const int m = i / H, o = i % H;
    float sum = 0.f;
#pragma unroll
    for (int slot = 0; slot < TOPK; ++slot) {
        const int e = __ldg(ids + m * TOPK + slot);
        if (e >= 0 && e < 256) sum = __fadd_rn(sum, part[(m * TOPK + slot) * H + o]);
    }
    out[i] = __float2bfloat16_rn(sum);
}

namespace {
template <bool snapshots>
__device__ __forceinline__ void gdn_conv_impl(
    const bf16* __restrict__ qkv, const bf16* __restrict__ w, const bf16* __restrict__ state_in,
    bf16* __restrict__ state_out, bf16* __restrict__ u, int M, size_t row_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(w) + c);
    const float w0 = __uint_as_float(v.x << 16), w1 = __uint_as_float(v.x & 0xffff0000u);
    const float w2 = __uint_as_float(v.y << 16), w3 = __uint_as_float(v.y & 0xffff0000u);
    bf16 s0 = state_in[c * 3], s1 = state_in[c * 3 + 1], s2 = state_in[c * 3 + 2];
    for (int m = 0; m < M; ++m) {
        const bf16 in = qkv[(size_t)m * 8192 + c];
        float sum = w0 * __bfloat162float(s0);
        sum = __fmaf_rn(w1, __bfloat162float(s1), sum);
        sum = __fmaf_rn(w2, __bfloat162float(s2), sum);
        sum = __fmaf_rn(w3, __bfloat162float(in), sum);
        u[(size_t)m * 8192 + c] = __float2bfloat16_rn(sum / (1.f + expf(-sum)));
        s0 = s1; s1 = s2; s2 = in;
        if (snapshots) {
            bf16* row = state_out + m * row_stride + c * 3;
            row[0] = s0; row[1] = s1; row[2] = s2;
        }
    }
    if (!snapshots) {
        state_out[c * 3] = s0;
        state_out[c * 3 + 1] = s1;
        state_out[c * 3 + 2] = s2;
    }
}

__device__ __forceinline__ void gdn_normalize(const bf16* src, int lane, float scale, float* v) {
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        v[t] = __bfloat162float(src[lane * 4 + t]);
        sum = __fmaf_rn(v[t], v[t], sum);
    }
    sum = warp_sum(sum);
    const float sc = rsqrtf(sum + 1e-6f) * scale;
#pragma unroll
    for (int t = 0; t < 4; ++t) v[t] *= sc;
}

__device__ __forceinline__ void gdn_store(float* dest, const float (&S)[4][4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
        reinterpret_cast<float4*>(dest)[32 * r] = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
}

template <bool snapshots>
__device__ __forceinline__ void gdn_recur_impl(
    const bf16* __restrict__ u, const bf16* __restrict__ a, const bf16* __restrict__ b,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, const float* __restrict__ state_in,
    float* __restrict__ state_out, bf16* __restrict__ pre_norm, int M, size_t row_stride) {
    const int hv = blockIdx.y, h = hv / 2, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 16 + warp * 4;
    const size_t offset = ((size_t)hv * 128 + row) * 128 + lane * 4;
    float S[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = reinterpret_cast<const float4*>(state_in + offset)[32 * r];
        S[r][0] = v.x; S[r][1] = v.y; S[r][2] = v.z; S[r][3] = v.w;
    }
    const float Alog = __bfloat162float(A_log[hv]), dtb = __bfloat162float(dt_bias[hv]);
    for (int m = 0; m < M; ++m) {
        const bf16* um = u + (size_t)m * 8192;
        float qq[4], kk[4];
        gdn_normalize(um + h * 128, lane, rsqrtf(128.f), qq);
        gdn_normalize(um + 2048 + h * 128, lane, 1.f, kk);
        float decay = 0.f, beta = 0.f;
        if (lane == 0) {
            const float s = __bfloat162float(a[m * 32 + hv]) + dtb;
            const float sp = s <= 20.f ? log1pf(expf(s)) : s;
            decay = expf(-expf(Alog) * sp);
            beta = 1.f / (1.f + expf(-__bfloat162float(b[m * 32 + hv])));
        }
        decay = __shfl_sync(full_warp, decay, 0);
        beta = __shfl_sync(full_warp, beta, 0);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sk = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                S[r][t] *= decay;
                sk = __fmaf_rn(S[r][t], kk[t], sk);
            }
            sk = warp_sum(sk);
            const float dv = (__bfloat162float(um[4096 + hv * 128 + row + r]) - sk) * beta;
            float output = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                S[r][t] = __fmaf_rn(dv, kk[t], S[r][t]);
                output = __fmaf_rn(S[r][t], qq[t], output);
            }
            output = warp_sum(output);
            if (lane == 0) pre_norm[m * 4096 + hv * 128 + row + r] = __float2bfloat16_rn(output);
        }
        if (snapshots) gdn_store(state_out + m * row_stride + offset, S);
    }
    if (!snapshots) gdn_store(state_out + offset, S);
}
}  // namespace

// Grid ceil(8192/blockDim.x). w must be 8-byte aligned for the uint2 load.
extern "C" __global__ void gdn_conv_v2(
    const bf16* __restrict__ qkv, const bf16* __restrict__ w, const bf16* __restrict__ state_in,
    bf16* __restrict__ state_out, bf16* __restrict__ u, int M) {
    gdn_conv_impl<false>(qkv, w, state_in, state_out, u, M, 0);
}

// Grid (8, 32), block 128. FP32 state and BF16 pre-norm output [M][32][128].
extern "C" __global__ void __launch_bounds__(128, 8) gdn_recur_v2(
    const bf16* __restrict__ u, const bf16* __restrict__ a, const bf16* __restrict__ b,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, const float* __restrict__ state_in,
    float* __restrict__ state_out, bf16* __restrict__ pre_norm, int M) {
    gdn_recur_impl<false>(u, a, b, A_log, dt_bias, state_in, state_out, pre_norm, M, 0);
}

// Same computation, additionally saving the state after each row. out points to
// this layer in row zero, with row_stride elements between its snapshots.
extern "C" __global__ void gdn_conv_snapshots(
    const bf16* __restrict__ qkv, const bf16* __restrict__ w, const bf16* __restrict__ state_in,
    bf16* __restrict__ out, bf16* __restrict__ u, int M, int row_stride) {
    gdn_conv_impl<true>(qkv, w, state_in, out, u, M, row_stride);
}

extern "C" __global__ void __launch_bounds__(128, 8) gdn_recur_snapshots(
    const bf16* __restrict__ u, const bf16* __restrict__ a, const bf16* __restrict__ b,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, const float* __restrict__ state_in,
    float* __restrict__ out, bf16* __restrict__ pre_norm, int M, int row_stride) {
    gdn_recur_impl<true>(u, a, b, A_log, dt_bias, state_in, out, pre_norm, M, row_stride);
}

// Grid (2, M), block 256. The second block normalizes the entire 8192-wide
// target/draft carry in one reduction, before the FC splits the streams.
extern "C" __global__ void mtp_pre_fc_norms(
    const bf16* __restrict__ embeddings, const int64_t* __restrict__ tokens,
    const bf16* __restrict__ hidden, const bf16* __restrict__ embed_norm,
    const bf16* __restrict__ hidden_norm, bf16* __restrict__ en, bf16* __restrict__ hn) {
    const bool is_hidden = blockIdx.x != 0;
    const int row = blockIdx.y, tid = threadIdx.x;
    const int n = is_hidden ? 8192 : 2048;
    const bf16* x = is_hidden ? hidden + row * n : embeddings + tokens[row] * n;
    const bf16* w = is_hidden ? hidden_norm : embed_norm;
    bf16* out = (is_hidden ? hn : en) + row * n;
    __shared__ float partials[8], scale;
    float sum = 0.f;
    for (int i = tid; i < n; i += 256) {
        const float v = __bfloat162float(x[i]);
        sum = __fmaf_rn(v, v, sum);
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) partials[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = warp_sum(tid < 8 ? partials[tid] : 0.f);
        if (tid == 0) scale = rsqrtf(sum / n + 1e-6f);
    }
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const float normalized = __bfloat162float(x[i]) * scale;
        out[i] = __float2bfloat16_rn(normalized * (1.f + __bfloat162float(w[i])));
    }
}

// Weight-only E4M3 draft head. Four independent vocab rows per block, one warp
// per row. K is a multiple of 512 and weights are row-major with one FP32
// scale per row. Both accumulation and logits remain FP32.
extern "C" __global__ void draft_head_fp8(
    const uint4* __restrict__ weight, const float* __restrict__ scales,
    const bf16* __restrict__ x, float* __restrict__ out, int N, int K) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= N) return;
    float sum = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 packed = ldg_stream(weight + ((size_t)row * K + k) / 16);
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                __nv_fp8x2_e4m3 pair;
                pair.__x = static_cast<uint16_t>(words[j] >> (p * 16));
                const float2 w = __half22float2(static_cast<__half2>(pair));
                const int i = k + j * 4 + p * 2;
                sum = __fmaf_rn(w.x, __bfloat162float(x[i]), sum);
                sum = __fmaf_rn(w.y, __bfloat162float(x[i + 1]), sum);
            }
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum * scales[row];
}

// Grid (32, M), block 32. One warp reduces the four contiguous elements per lane in the legacy order.
extern "C" __global__ void gdn_norm_v2(
    const bf16* __restrict__ pre_norm, const bf16* __restrict__ z,
    const bf16* __restrict__ norm_w, bf16* __restrict__ out) {
    const int d = threadIdx.x * 4, offset = blockIdx.y * 4096 + blockIdx.x * 128;
    float v[4], sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        v[t] = __bfloat162float(pre_norm[offset + d + t]);
        sum = __fmaf_rn(v[t], v[t], sum);
    }
    sum = warp_sum(sum);
    const float r = rsqrtf(sum / 128.f + 1e-6f);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = offset + d + t;
        const float zg = 1.f / (1.f + expf(-__bfloat162float(z[i])));
        out[i] = __float2bfloat16_rn(v[t] * r * __bfloat162float(norm_w[d + t]) * zg);
    }
}

#include <cuda/atomic>

namespace {
__device__ __forceinline__ void c12_store_bf16_dense(bf16* y, float4 d, int tile, int N, int M) {
    const int lane = threadIdx.x & 31, row = tile * 16 + (lane >> 2), token = (lane & 3) * 2;
    if (token < M) {
        y[(size_t)token * N + row] = __float2bfloat16_rn(d.x);
        if (row + 8 < N) y[(size_t)token * N + row + 8] = __float2bfloat16_rn(d.z);
    }
    if (token + 1 < M) {
        y[(size_t)(token + 1) * N + row] = __float2bfloat16_rn(d.y);
        if (row + 8 < N) y[(size_t)(token + 1) * N + row + 8] = __float2bfloat16_rn(d.w);
    }
}

// Monotonic (bf16_rounded_logit, ~vocab_id) key matching vLLM/PyTorch greedy argmax:
// -0.0 == +0.0, NaN -> -inf (keeps index in [0, vocab_limit)), lowest token ID wins ties, > 0ull always.
__device__ __forceinline__ uint64_t c12_argmax_key(float raw_fp32, int row) {
    const float v = bf16_round(raw_fp32);
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ uint64_t c12_load_u64_cg(const uint64_t* ptr) {
    unsigned long long v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<uint64_t>(v);
}

__device__ __forceinline__ int64_t c12_load_int(const void* ptr, int64_t idx, uint32_t mask, int bit) {
    return ((mask >> bit) & 1u)
               ? static_cast<const int64_t*>(ptr)[idx]
               : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}
}  // namespace

// Direct BF16-output lossless c12 GEMM for GY == 1 (grid = (gx, 1), block = 256, 1 <= M <= 8).
// Identical MMA & 8-warp FP32 reduction order to gemv_mma2_c12 with GY == 1; writes BF16 RNE directly.
extern "C" __global__ void __launch_bounds__(256, 4) gemv_mma2_c12_bf16(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    const bf16* __restrict__ x, bf16* __restrict__ y, int N, int K, int M) {
    __shared__ float4 partial[8][32];
    C12Fragments weights{reinterpret_cast<const uint2*>(mant), reinterpret_cast<const uint32_t*>(expn),
                         esc_off, esc_idx, esc_val, (uint32_t)e0 * 0x00010001u, 0, 0};
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KB = K / 16;
    const int width = (KB + 7) / 8;
    const int start = min(KB, warp * width);
    const int count = min(KB - start, width);
    const int tiles = (N + 15) / 16, stride = gridDim.x;
    for (int tile = blockIdx.x; tile < tiles; tile += stride) {
        weights.set_tile(tile);
        partial[warp][lane] = dense_slice<8, false>(weights, x, tile, KB, M, start, count, 0);
        __syncthreads();
        if (warp == 0 && tile * 16 + (lane >> 2) < N) {
            float4 d = {};
#pragma unroll
            for (int w = 0; w < 8; ++w) d = add4(d, partial[w][lane]);
            c12_store_bf16_dense(y, d, tile, N, M);
        }
        if (tile + stride < tiles) __syncthreads();
    }
}

// Fused lossless c12 lm_head GEMM + BF16-rounded greedy argmax (grid = (gx, 1), block = 256, 1 <= M <= 8).
// cta_keys has [gridDim.x * 8] uint64 scratch; arrivals is one zero-initialized uint32 reset by the last CTA.
extern "C" __global__ void __launch_bounds__(256, 4) gemv_mma2_c12_argmax(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    const bf16* __restrict__ x, uint64_t* __restrict__ cta_keys, uint32_t* __restrict__ arrivals,
    int64_t* __restrict__ out_tokens, int N, int K, int M, int vocab_limit) {
    __shared__ float4 partial[8][32];
    __shared__ int s_is_last;
    C12Fragments weights{reinterpret_cast<const uint2*>(mant), reinterpret_cast<const uint32_t*>(expn),
                         esc_off, esc_idx, esc_val, (uint32_t)e0 * 0x00010001u, 0, 0};
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KB = K / 16;
    const int width = (KB + 7) / 8;
    const int start = min(KB, warp * width);
    const int count = min(KB - start, width);
    const int vlim = vocab_limit < N ? vocab_limit : N;
    const int active_tiles = (vlim + 15) / 16, stride = gridDim.x;
    const int tok0 = (lane & 3) * 2, tok1 = tok0 + 1;
    uint64_t best0 = 0ull, best1 = 0ull;
    for (int tile = blockIdx.x; tile < active_tiles; tile += stride) {
        weights.set_tile(tile);
        partial[warp][lane] = dense_slice<8, false>(weights, x, tile, KB, M, start, count, 0);
        __syncthreads();
        const int r0 = tile * 16 + (lane >> 2);
        if (warp == 0 && r0 < vlim) {
            float4 d = {};
#pragma unroll
            for (int w = 0; w < 8; ++w) d = add4(d, partial[w][lane]);
            const int r1 = r0 + 8;
            if (tok0 < M) {
                const uint64_t k0 = c12_argmax_key(d.x, r0);
                if (k0 > best0) best0 = k0;
                if (r1 < vlim) {
                    const uint64_t k1 = c12_argmax_key(d.z, r1);
                    if (k1 > best0) best0 = k1;
                }
            }
            if (tok1 < M) {
                const uint64_t k0 = c12_argmax_key(d.y, r0);
                if (k0 > best1) best1 = k0;
                if (r1 < vlim) {
                    const uint64_t k1 = c12_argmax_key(d.w, r1);
                    if (k1 > best1) best1 = k1;
                }
            }
        }
        if (tile + stride < active_tiles) __syncthreads();
    }
    if (warp == 0) {
#pragma unroll
        for (int offset = 16; offset >= 4; offset >>= 1) {
            const uint64_t o0 = static_cast<uint64_t>(
                __shfl_xor_sync(full_warp, static_cast<unsigned long long>(best0), offset));
            const uint64_t o1 = static_cast<uint64_t>(
                __shfl_xor_sync(full_warp, static_cast<unsigned long long>(best1), offset));
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (lane < 4) {
            uint64_t* slot = cta_keys + (size_t)blockIdx.x * 8;
            if (tok0 < M) slot[tok0] = best0;
            if (tok1 < M) slot[tok1] = best1;
            __threadfence();
        }
        __syncwarp(full_warp);
        if (lane == 0) {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arrived(*arrivals);
            s_is_last = (arrived.fetch_add(1u, cuda::memory_order_acq_rel) == gridDim.x - 1u) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    if (warp < M) {
        uint64_t best = 0ull;
        for (int c = lane; c < (int)gridDim.x; c += 32) {
            const uint64_t k = c12_load_u64_cg(cta_keys + (size_t)c * 8 + warp);
            if (k > best) best = k;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint64_t o = static_cast<uint64_t>(
                __shfl_xor_sync(full_warp, static_cast<unsigned long long>(best), offset));
            if (o > best) best = o;
        }
        if (lane == 0) {
            out_tokens[warp] = static_cast<int64_t>(0xffffffffu - static_cast<uint32_t>(best & 0xffffffffull));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arrived(*arrivals);
        arrived.store(0u, cuda::memory_order_release);
    }
}

// Single-warp greedy verification (plain & speculative) consuming target_argmax[M] directly.
// Grid (1, 1, 1), block (32, 1, 1). i64_mask bits: 0=idx_mapping, 1=cu_num_logits, 2=logits_indices,
// 3=input_ids, 4=positions, 5=prefill_len, 6=seq_lens.
extern "C" __global__ void c12_greedy_verify_v2(
    const int64_t* __restrict__ target_argmax,
    const void* __restrict__ idx_mapping,
    const void* __restrict__ cu_num_logits,
    const void* __restrict__ logits_indices,
    const void* __restrict__ input_ids,
    const void* __restrict__ positions,
    const void* __restrict__ prefill_len,
    const void* __restrict__ seq_lens,
    int64_t* __restrict__ sampled,
    int32_t* __restrict__ num_sampled,
    int32_t* __restrict__ num_rejected,
    int num_reqs,
    int sampled_stride,
    int i64_mask) {
    const int req_idx = threadIdx.x;
    if (req_idx >= num_reqs) return;
    const uint32_t mask = static_cast<uint32_t>(i64_mask);
    const int64_t req_state_idx = c12_load_int(idx_mapping, req_idx, mask, 0);
    if (req_state_idx < 0) {
        num_sampled[req_idx] = 0;
        num_rejected[req_idx] = 0;
        return;
    }
    const int64_t start_idx = c12_load_int(cu_num_logits, req_idx, mask, 1);
    const int64_t end_idx = c12_load_int(cu_num_logits, req_idx + 1, mask, 1);
    const int64_t req_num_logits = end_idx - start_idx;
    if (req_num_logits <= 0) {
        num_sampled[req_idx] = 0;
        num_rejected[req_idx] = 0;
        return;
    }
    const int64_t p_len = c12_load_int(prefill_len, req_state_idx, mask, 5);
    int64_t n_samp = 0;
    for (int64_t i = 0; i < req_num_logits; ++i) {
        const int64_t targ = target_argmax[start_idx + i];
        sampled[(size_t)req_idx * sampled_stride + i] = targ;
        n_samp = i + 1;
        if (i + 1 >= req_num_logits) break;
        const int64_t next_token_idx = c12_load_int(logits_indices, start_idx + i + 1, mask, 2);
        int64_t draft_tok = c12_load_int(input_ids, next_token_idx, mask, 3);
        const int64_t pos_next = c12_load_int(positions, next_token_idx, mask, 4);
        if ((pos_next - (i + 1)) < p_len) draft_tok = -1;
        if (draft_tok < 0 || targ != draft_tok) break;
    }
    const int64_t s_len = c12_load_int(seq_lens, req_idx, mask, 6);
    if (s_len < p_len) {
        num_sampled[req_idx] = 0;
        num_rejected[req_idx] = 0;
    } else {
        num_sampled[req_idx] = static_cast<int32_t>(n_samp);
        num_rejected[req_idx] = static_cast<int32_t>(req_num_logits - n_samp);
    }
}

// Test-only debug path (vm/test_c12_head.py): writes the c12-decoded BF16 bits of every weight, in
// permute_mma_v2 order, using exactly the C12Fragments load/set_tile/decode the c12 GEMMs use (same
// fragment index it = (tile * KB + kb) * 32 + lane as dense_slice). Pure integer path: no MMA, so the
// sign of zero, subnormals, inf and NaN payloads are dumped as decoded. Any grid, block 256.
extern "C" __global__ void c12_decode_dump(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    uint4* __restrict__ out, int N, int K) {
    const int KB = K / 16;
    const size_t total = (size_t)((N + 15) / 16) * KB * 32;
    for (size_t it = blockIdx.x * (size_t)blockDim.x + threadIdx.x; it < total; it += (size_t)gridDim.x * blockDim.x) {
        const int lane = (int)(it % 32);
        const size_t tj = it / 32;
        const int kb = (int)(tj % KB);
        const int tile = (int)(tj / KB);
        C12Fragments weights{reinterpret_cast<const uint2*>(mant), reinterpret_cast<const uint32_t*>(expn),
                             esc_off, esc_idx, esc_val, (uint32_t)e0 * 0x00010001u, 0, 0};
        weights.set_tile(tile);
        out[it] = weights.decode(weights.load(it), kb, lane);
    }
}
#endif  // FI_DENSE_HELPERS_ONLY
