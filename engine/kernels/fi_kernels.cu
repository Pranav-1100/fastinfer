// fastinfer kernels v0: the first measurable pieces of a strict-BF16, C=1 decode engine for Qwen4-35B-A3B.
// Targets: sm_80 (A100) and sm_120a (RTX PRO 6000). FP32 accumulation everywhere, fixed reduction order, no float atomics
// (bitwise-repeatable). Weights are streamed with 16-byte non-coherent loads that do not allocate in L1.
//
//   bw_read            : measured read bandwidth (calibration, the real ceiling)
//   gemv_bf16_mX       : y[M,N] = x[M,K] . W[N,K]^T, M = 1..5 (dense projections, shared expert, router)
//   lmhead_argmax_mX   : per-row (max, argmax) over N=248320 without writing logits, + argmax_reduce
//   moe_gate_up_mX     : weight-major routed experts, gate+up+SwiGLU for the union of selected experts
//   moe_down_mX        : weight-major down projection, writes per-(row, slot) partials (no atomics)
//   moe_combine        : fixed-order sum of the 8 slots per row
//   ref_*              : naive reference kernels (one thread per output, sequential K) for correctness checks
//   fill_bf16          : deterministic pseudo-random fill on device (no host transfer of GBs)
#include <cuda_bf16.h>
#include <stdint.h>

#define WARP 32

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void bf16x8_to_f32(const uint4& v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Batch-invariant dot step: explicit FMA chain in a fixed order, so the bits of row m never depend on M or on the
// template instantiation (no compiler contraction choices). This is what makes speculative verify bitwise == decode.
__device__ __forceinline__ float dot8(float acc, const float* w, const float4& a, const float4& b) {
    acc = __fmaf_rn(w[0], a.x, acc); acc = __fmaf_rn(w[1], a.y, acc); acc = __fmaf_rn(w[2], a.z, acc);
    acc = __fmaf_rn(w[3], a.w, acc); acc = __fmaf_rn(w[4], b.x, acc); acc = __fmaf_rn(w[5], b.y, acc);
    acc = __fmaf_rn(w[6], b.z, acc); acc = __fmaf_rn(w[7], b.w, acc);
    return acc;
}

// ---------------------------------------------------------------- fill + bandwidth
extern "C" __global__ void fill_bf16(__nv_bfloat16* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        float u = ((h & 0xffffff) / 16777216.0f) * 2.f - 1.f;
        p[i] = __float2bfloat16_rn(u * scale);
    }
}

extern "C" __global__ void bw_read(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = ldg_stream(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;  // practically never; keeps the loads alive
}

// ---------------------------------------------------------------- small-M GEMV
// Block = 256 threads (8 warps). Each warp computes ROWS consecutive output rows. x is staged in shared memory as fp32.
// Each lane covers 8 consecutive K elements per 256-element chunk; all loads for one row chunk are issued before the FMAs.
template <int M, int ROWS>
__device__ void gemv_impl(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
                          int N, int K) {
    extern __shared__ float xs[];  // [M][K]
    for (int i = threadIdx.x; i < M * K; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int row0 = (blockIdx.x * (blockDim.x / WARP) + warp) * ROWS;
    float acc[ROWS][M];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = 0.f;
    for (int k0 = lane * 8; k0 < K; k0 += 256 * 4) {
        uint4 wv[ROWS][4];
#pragma unroll
        for (int r = 0; r < ROWS; r++)
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int k = k0 + u * 256, row = row0 + r;
                wv[r][u] = (row < N && k < K) ? ldg_stream(reinterpret_cast<const uint4*>(W + (size_t)row * K + k))
                                              : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int k = k0 + u * 256;
            if (k >= K) break;
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                float wf[8];
                bf16x8_to_f32(wv[r][u], wf);
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const float4 a = *reinterpret_cast<const float4*>(&xs[m * K + k]);
                    const float4 b = *reinterpret_cast<const float4*>(&xs[m * K + k + 4]);
                    acc[r][m] = dot8(acc[r][m], wf, a, b);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++)
#pragma unroll
        for (int m = 0; m < M; m++) {
            float s = warp_sum(acc[r][m]);
            if (lane == 0 && row0 + r < N) y[(size_t)m * N + row0 + r] = s;
        }
}

#define GEMV_ENTRY(MM)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256) gemv_bf16_m##MM(const __nv_bfloat16* W, const __nv_bfloat16* x, \
                                                                      float* y, int N, int K) {                     \
        gemv_impl<MM, 2>(W, x, y, N, K);                                                                             \
    }
GEMV_ENTRY(1)
GEMV_ENTRY(2)
GEMV_ENTRY(3)
GEMV_ENTRY(4)
GEMV_ENTRY(5)
// v1 variant: one row per warp -> twice the blocks (fills all SMs for N = 2048 on 188-SM G4). Same per-(row,m) FMA order.
#define GEMV_R1_ENTRY(MM)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256) gemv_r1_bf16_m##MM(const __nv_bfloat16* W, const __nv_bfloat16* x, \
                                                                         float* y, int N, int K) {                     \
        gemv_impl<MM, 1>(W, x, y, N, K);                                                                                \
    }
GEMV_R1_ENTRY(1)
GEMV_R1_ENTRY(2)
GEMV_R1_ENTRY(3)
GEMV_R1_ENTRY(4)
GEMV_R1_ENTRY(5)

extern "C" __global__ void ref_gemv(const __nv_bfloat16* W, const __nv_bfloat16* x, float* y, int M, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N, n = idx % N;
    double s = 0.0;  // fp64 reference: the "true" value both orders are compared against
    for (int k = 0; k < K; k++) s += (double)__bfloat162float(W[(size_t)n * K + k]) * __bfloat162float(x[m * K + k]);
    y[idx] = (float)s;
}

// ---------------------------------------------------------------- lm_head + argmax (no logits write)
// Each block handles a contiguous row range; per row computes M dots, keeps (max, idx) per m; block writes one partial.
template <int M>
__device__ void lmhead_impl(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* pval,
                            int* pidx, int N, int K, int rows_per_block) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < M * K; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, nw = blockDim.x / WARP;
    float best[M]; int bidx[M];
#pragma unroll
    for (int m = 0; m < M; m++) { best[m] = -INFINITY; bidx[m] = 0x7fffffff; }
    const int r_begin = blockIdx.x * rows_per_block, r_end = min(N, r_begin + rows_per_block);
    for (int row = r_begin + warp; row < r_end; row += nw) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        uint4 wv[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {  // K = 2048 -> 8 x 256 per lane-chunk
            int k = lane * 8 + u * 256;
            wv[u] = k < K ? ldg_stream(reinterpret_cast<const uint4*>(W + (size_t)row * K + k)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int k = lane * 8 + u * 256;
            if (k >= K) break;
            float wf[8];
            bf16x8_to_f32(wv[u], wf);
#pragma unroll
            for (int m = 0; m < M; m++) {
                const float4 a = *reinterpret_cast<const float4*>(&xs[m * K + k]);
                const float4 b = *reinterpret_cast<const float4*>(&xs[m * K + k + 4]);
                acc[m] = dot8(acc[m], wf, a, b);
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float s = bf16_round(warp_sum(acc[m]));  // logits are bf16 in the reference engine
            if (s > best[m] || (s == best[m] && row < bidx[m])) { best[m] = s; bidx[m] = row; }
        }
    }
    __shared__ float sv[32][M];
    __shared__ int si[32][M];
    if (lane == 0)
#pragma unroll
        for (int m = 0; m < M; m++) { sv[warp][m] = best[m]; si[warp][m] = bidx[m]; }
    __syncthreads();
    if (threadIdx.x < M) {
        int m = threadIdx.x; float bv = -INFINITY; int bi = 0x7fffffff;
        for (int w = 0; w < nw; w++)
            if (sv[w][m] > bv || (sv[w][m] == bv && si[w][m] < bi)) { bv = sv[w][m]; bi = si[w][m]; }
        pval[blockIdx.x * M + m] = bv; pidx[blockIdx.x * M + m] = bi;
    }
}
#define LMH_ENTRY(MM)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                         \
        lmhead_argmax_m##MM(const __nv_bfloat16* W, const __nv_bfloat16* x, float* pv, int* pi, int N, int K, \
                            int rpb) {                                                                        \
        lmhead_impl<MM>(W, x, pv, pi, N, K, rpb);                                                             \
    }
LMH_ENTRY(1)
LMH_ENTRY(2)
LMH_ENTRY(3)
LMH_ENTRY(4)
LMH_ENTRY(5)

// v1: each warp streams TWO rows per iteration (16 x 16 B loads in flight per lane). Per-row FMA order is unchanged
// (same dot8 chain, same warp_sum), so results are bit-identical to v0; only the load schedule differs.
template <int M>
__device__ void lmhead2_impl(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* pval,
                             int* pidx, int N, int K, int rows_per_block) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < M * K; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, nw = blockDim.x / WARP;
    float best[M]; int bidx[M];
#pragma unroll
    for (int m = 0; m < M; m++) { best[m] = -INFINITY; bidx[m] = 0x7fffffff; }
    const int r_begin = blockIdx.x * rows_per_block, r_end = min(N, r_begin + rows_per_block);
    for (int row = r_begin + 2 * warp; row < r_end; row += 2 * nw) {
        const bool two = row + 1 < r_end;
        uint4 wv[2][8];
#pragma unroll
        for (int q = 0; q < 2; q++)
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int k = lane * 8 + u * 256;
                wv[q][u] = (k < K && (q == 0 || two))
                               ? ldg_stream(reinterpret_cast<const uint4*>(W + (size_t)(row + q) * K + k))
                               : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
        for (int q = 0; q < 2; q++) {
            if (q == 1 && !two) break;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = 0.f;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int k = lane * 8 + u * 256;
                if (k >= K) break;
                float wf[8];
                bf16x8_to_f32(wv[q][u], wf);
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const float4 a = *reinterpret_cast<const float4*>(&xs[m * K + k]);
                    const float4 b = *reinterpret_cast<const float4*>(&xs[m * K + k + 4]);
                    acc[m] = dot8(acc[m], wf, a, b);
                }
            }
#pragma unroll
            for (int m = 0; m < M; m++) {
                float s = bf16_round(warp_sum(acc[m]));
                int r = row + q;
                if (s > best[m] || (s == best[m] && r < bidx[m])) { best[m] = s; bidx[m] = r; }
            }
        }
    }
    __shared__ float sv[32][M];
    __shared__ int si[32][M];
    if (lane == 0)
#pragma unroll
        for (int m = 0; m < M; m++) { sv[warp][m] = best[m]; si[warp][m] = bidx[m]; }
    __syncthreads();
    if (threadIdx.x < M) {
        int m = threadIdx.x; float bv = -INFINITY; int bi = 0x7fffffff;
        for (int w = 0; w < nw; w++)
            if (sv[w][m] > bv || (sv[w][m] == bv && si[w][m] < bi)) { bv = sv[w][m]; bi = si[w][m]; }
        pval[blockIdx.x * M + m] = bv; pidx[blockIdx.x * M + m] = bi;
    }
}
#define LMH2_ENTRY(MM)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                          \
        lmhead2_argmax_m##MM(const __nv_bfloat16* W, const __nv_bfloat16* x, float* pv, int* pi, int N, int K, \
                             int rpb) {                                                                        \
        lmhead2_impl<MM>(W, x, pv, pi, N, K, rpb);                                                             \
    }
LMH2_ENTRY(1)
LMH2_ENTRY(2)
LMH2_ENTRY(3)
LMH2_ENTRY(4)
LMH2_ENTRY(5)

extern "C" __global__ void argmax_reduce(const float* pv, const int* pi, int nblocks, int M, int* out) {
    int m = threadIdx.x;
    if (m >= M) return;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int b = 0; b < nblocks; b++) {
        float v = pv[b * M + m]; int i = pi[b * M + m];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    out[m] = bi;
}

// ---------------------------------------------------------------- weight-major MoE (routed experts)
// Shapes (Qwen4): H = 2048, I = 512. gate_up [E][2I][H] (rows 0..I-1 gate, I..2I-1 up); down [E][H][I].
// Inputs: x [M][H] bf16 (already normed), union list uexp[nu] (expert ids), umask[nu] (bit m set if row m uses it).
// gate_up: grid (nu, I / (8 warps * 2 rows)); each warp computes 2 intermediate units j: gate row j and up row I+j, for every
// row m in the mask. h[u][m][j] = bf16( silu(bf16(g)) * bf16(up) ) mirroring vLLM's bf16 intermediate cache.
template <int M>
__device__ void moe_gate_up_impl(const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ x,
                                 const int* __restrict__ uexp, const uint32_t* __restrict__ umask,
                                 __nv_bfloat16* __restrict__ h, int H, int I) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < M * H; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int u = blockIdx.x, e = uexp[u]; const uint32_t mask = umask[u];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int j0 = (blockIdx.y * (blockDim.x / WARP) + warp) * 2;
    const __nv_bfloat16* base = gu + (size_t)e * 2 * I * H;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
        const int j = j0 + jj;
        if (j >= I) break;
        float ag[M], au[M];
#pragma unroll
        for (int m = 0; m < M; m++) { ag[m] = 0.f; au[m] = 0.f; }
        uint4 gv[8], uv[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int k = lane * 8 + c * 256;
            gv[c] = ldg_stream(reinterpret_cast<const uint4*>(base + (size_t)j * H + k));
            uv[c] = ldg_stream(reinterpret_cast<const uint4*>(base + (size_t)(I + j) * H + k));
        }
#pragma unroll
        for (int c = 0; c < 8; c++) {
            int k = lane * 8 + c * 256;
            float gf[8], uf[8];
            bf16x8_to_f32(gv[c], gf); bf16x8_to_f32(uv[c], uf);
#pragma unroll
            for (int m = 0; m < M; m++) {
                if (!(mask >> m & 1)) continue;
                const float* xr = &xs[m * H + k];
#pragma unroll
                for (int t = 0; t < 8; t++) { ag[m] = __fmaf_rn(gf[t], xr[t], ag[m]); au[m] = __fmaf_rn(uf[t], xr[t], au[m]); }
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            if (!(mask >> m & 1)) continue;
            float g = bf16_round(warp_sum(ag[m])), up = bf16_round(warp_sum(au[m]));
            if (lane == 0) h[((size_t)u * M + m) * I + j] = __float2bfloat16_rn(g / (1.f + __expf(-g)) * up);
        }
    }
}

// down: grid (nu, H / (8 warps * 4 rows)); out row o of expert e: dot(down[e][o][:I], h[u][m][:I]).
// Writes part[m][slot][o] = bf16( w[m][slot] * bf16(dot) ) where slot = position of e in row m's top-k list.
template <int M>
__device__ void moe_down_impl(const __nv_bfloat16* __restrict__ dw, const __nv_bfloat16* __restrict__ h,
                              const int* __restrict__ uexp, const uint32_t* __restrict__ umask,
                              const int* __restrict__ topk_ids, const float* __restrict__ topk_w, float* __restrict__ part,
                              int H, int I, int TOPK) {
    const int u = blockIdx.x, e = uexp[u]; const uint32_t mask = umask[u];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int o0 = (blockIdx.y * (blockDim.x / WARP) + warp) * 4;
    const __nv_bfloat16* base = dw + (size_t)e * H * I;
    // I = 512 -> one row is 1 KB = 2 x (32 lanes x 16 B)
    float hf[M][16];
#pragma unroll
    for (int m = 0; m < M; m++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint4 v = (mask >> m & 1) ? *reinterpret_cast<const uint4*>(h + ((size_t)u * M + m) * I + lane * 8 + c * 256)
                                      : make_uint4(0, 0, 0, 0);
            bf16x8_to_f32(v, &hf[m][c * 8]);
        }
    uint4 wv[4][2];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++)
            wv[r][c] = ldg_stream(reinterpret_cast<const uint4*>(base + (size_t)(o0 + r) * I + lane * 8 + c * 256));
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float wf[8];
            bf16x8_to_f32(wv[r][c], wf);
#pragma unroll
            for (int m = 0; m < M; m++)
#pragma unroll
                for (int t = 0; t < 8; t++) acc[m] = __fmaf_rn(wf[t], hf[m][c * 8 + t], acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            if (!(mask >> m & 1)) continue;
            float s = warp_sum(acc[m]);  // fp32 dot; vLLM multiplies the routing weight in the epilogue, then rounds once
            if (lane == 0) {
                int slot = 0;
                for (int t = 0; t < TOPK; t++) if (topk_ids[m * TOPK + t] == e) slot = t;
                part[((size_t)m * TOPK + slot) * H + o0 + r] = bf16_round(topk_w[m * TOPK + slot] * s);
            }
        }
    }
}

#define MOE_ENTRY(MM)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                    \
        moe_gate_up_m##MM(const __nv_bfloat16* gu, const __nv_bfloat16* x, const int* uexp, const uint32_t* umask,       \
                          __nv_bfloat16* h, int H, int I) {                                                              \
        moe_gate_up_impl<MM>(gu, x, uexp, umask, h, H, I);                                                               \
    }                                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                    \
        moe_down_m##MM(const __nv_bfloat16* dw, const __nv_bfloat16* h, const int* uexp, const uint32_t* umask,          \
                       const int* ids, const float* w, float* part, int H, int I, int TOPK) {                            \
        moe_down_impl<MM>(dw, h, uexp, umask, ids, w, part, H, I, TOPK);                                                 \
    }
MOE_ENTRY(1)
MOE_ENTRY(2)
MOE_ENTRY(3)
MOE_ENTRY(4)
MOE_ENTRY(5)

// fixed-order combine: out[m][o] = sum_slot part[m][slot][o] (fp32, slot order 0..TOPK-1)
extern "C" __global__ void moe_combine(const float* part, float* out, int M, int H, int TOPK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * H) return;
    int m = i / H, o = i % H;
    float s = 0.f;
    for (int t = 0; t < TOPK; t++) s += part[((size_t)m * TOPK + t) * H + o];
    out[i] = s;
}

// reference MoE: one thread per (m, o), loops over the row's top-k experts in slot order, fp64 inner products,
// same bf16 rounding points as the fast path.
extern "C" __global__ void ref_moe(const __nv_bfloat16* gu, const __nv_bfloat16* dw, const __nv_bfloat16* x,
                                   const int* ids, const float* w, float* out, int M, int H, int I, int TOPK,
                                   int ochk) {  // checks output columns o < ochk only (fp64 reference is slow)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * ochk) return;
    int m = i / ochk, o = i % ochk;
    float total = 0.f;
    for (int t = 0; t < TOPK; t++) {
        int e = ids[m * TOPK + t];
        const __nv_bfloat16* g = gu + (size_t)e * 2 * I * H;
        const __nv_bfloat16* d = dw + (size_t)e * H * I;
        double acc = 0.0;
        for (int j = 0; j < I; j++) {
            double sg = 0, su = 0;
            for (int k = 0; k < H; k++) {
                double xv = __bfloat162float(x[m * H + k]);
                sg += (double)__bfloat162float(g[(size_t)j * H + k]) * xv;
                su += (double)__bfloat162float(g[(size_t)(I + j) * H + k]) * xv;
            }
            float gg = bf16_round((float)sg), uu = bf16_round((float)su);
            float hj = __bfloat162float(__float2bfloat16_rn(gg / (1.f + expf(-gg)) * uu));
            acc += (double)__bfloat162float(d[(size_t)o * I + j]) * hj;
        }
        total += bf16_round(w[m * TOPK + t] * (float)acc);
    }
    out[m * ochk + o] = total;
}

// ================================================================ v2: tensor-core small-M GEMV (A100 + sm_120)
// mma.sync.m16n8k16 bf16 -> fp32, "swap-AB": 16 weight rows are the MMA M dimension, tokens (padded to 8) are N.
// Each output element D[row][tok] depends only on W[row] and x[tok] (tensor-core dot order is fixed by hardware), so one
// kernel serves M = 1..8 with bit-identical rows at every M (batch-invariant), and the k-split reduction is fixed-order.
//
// Weights are pre-permuted ONCE (lossless) into fragment order: for row-tile R (16 rows), k16-block j, lane l (g=l>>2,
// t=l&3) the lane's 16 bytes are { W[g][2t], W[g][2t+1], W[g+8][2t], W[g+8][2t+1], W[g][2t+8], W[g][2t+9],
// W[g+8][2t+8], W[g+8][2t+9] } (rows relative to R*16, cols relative to j*16) = exactly its A-fragment registers a0..a3.
// So a warp loads 512 contiguous bytes per k16 step, no shared memory, no ldmatrix.
extern "C" __global__ void permute_mma(const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Wp, int N, int K) {
    const size_t total = (size_t)(N / 16) * (K / 16) * 32;  // (tile, kblock, lane) items, 8 bf16 each
    for (size_t it = blockIdx.x * (size_t)blockDim.x + threadIdx.x; it < total; it += (size_t)gridDim.x * blockDim.x) {
        const int lane = it % 32; const size_t tj = it / 32;
        const int j = tj % (K / 16); const size_t R = tj / (K / 16);
        const int g = lane >> 2, t = lane & 3;
        const size_t r0 = R * 16 + g, r1 = r0 + 8; const int c0 = j * 16 + 2 * t, c1 = c0 + 8;
        __nv_bfloat16* o = Wp + it * 8;
        o[0] = W[r0 * K + c0]; o[1] = W[r0 * K + c0 + 1]; o[2] = W[r1 * K + c0]; o[3] = W[r1 * K + c0 + 1];
        o[4] = W[r0 * K + c1]; o[5] = W[r0 * K + c1 + 1]; o[6] = W[r1 * K + c1]; o[7] = W[r1 * K + c1 + 1];
    }
}

__device__ __forceinline__ void mma_bf16_16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Block = 8 warps = one 16-row tile x 8 k-slices (warp w handles k16-blocks [w*KB/8, (w+1)*KB/8)). grid.y = GY splits K
// further across blocks (partials -> ypart[gy][tok][row], reduced in order by gemv_mma_reduce). GY = 1 writes y directly.
// x is staged in shared memory as bf16 [8][K] with zero rows for tok >= M.
extern "C" __global__ void __launch_bounds__(256) gemv_mma(const __nv_bfloat16* __restrict__ Wp,
                                                          const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
                                                          int N, int K, int M) {
    extern __shared__ __nv_bfloat16 xs16[];  // [8][K + 8]: +16 B row pad -> the 8 token rows land in different banks
    const int KP = K + 8;
    for (int i = threadIdx.x; i < 8 * K; i += blockDim.x) {
        int m = i / K;
        xs16[m * KP + (i % K)] = m < M ? x[(size_t)m * K + (i % K)] : __float2bfloat16_rn(0.f);
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    const int R = blockIdx.x, GY = gridDim.y, gy = blockIdx.y;
    // K-blocks are split over 8*GY warps with ceil division; the last warps take fewer (or zero) blocks, so no K tile is
    // ever dropped when K/16 is not a multiple of 8*GY. The split depends only on (K, GY), never on M (batch-invariant).
    const int KB = K / 16, nsplit = 8 * GY, kb_per = (KB + nsplit - 1) / nsplit;
    const int kb0 = min(KB, (gy * 8 + warp) * kb_per), kb_end = min(KB, kb0 + kb_per);
    const uint4* base = reinterpret_cast<const uint4*>(Wp) + ((size_t)R * KB) * 32 + lane;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const int kb_n = kb_end - kb0;
    for (int j0 = 0; j0 < kb_n; j0 += 8) {
        uint4 a[8];
#pragma unroll
        for (int u = 0; u < 8; u++) a[u] = (j0 + u < kb_n) ? ldg_stream(base + (size_t)(kb0 + j0 + u) * 32) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (j0 + u >= kb_n) break;
            const int kc = (kb0 + j0 + u) * 16 + 2 * t;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs16[g * KP + kc]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs16[g * KP + kc + 8]);
            mma_bf16_16816(d, a[u], b0, b1);
        }
    }
    __shared__ float red[8][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = d[q];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < 8; w++)
#pragma unroll
            for (int q = 0; q < 4; q++) s[q] += red[w][lane][q];
        // D layout: s0,s1 -> (row g, tok 2t, 2t+1); s2,s3 -> (row g+8, tok 2t, 2t+1)
        const int row0 = R * 16 + g, row1 = row0 + 8, tk0 = 2 * t, tk1 = 2 * t + 1;
        float* out = y + (size_t)gy * 8 * N;  // GY>1: partial slab per gy, padded to 8 tokens
        const bool ok0 = row0 < N, ok1 = row1 < N;  // N need not be a multiple of 16 (weights zero-padded by the loader)
        const int mlim = (GY == 1) ? M : 8;
        if (tk0 < mlim) { if (ok0) out[(size_t)tk0 * N + row0] = s[0]; if (ok1) out[(size_t)tk0 * N + row1] = s[2]; }
        if (tk1 < mlim) { if (ok0) out[(size_t)tk1 * N + row0] = s[1]; if (ok1) out[(size_t)tk1 * N + row1] = s[3]; }
    }
}

// y[tok][row] = sum_{gy=0..GY-1} ypart[gy][tok][row]  (fixed order)
extern "C" __global__ void gemv_mma_reduce(const float* ypart, float* y, int N, int M, int GY) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    int m = i / N, n = i % N;
    float s = 0.f;
    for (int gy = 0; gy < GY; gy++) s += ypart[(size_t)gy * 8 * N + (size_t)m * N + n];
    y[i] = s;
}

// argmax over bf16-rounded logits y[M][N] (lowest index wins ties): one block per token row, 1024 threads, fixed order
extern "C" __global__ void argmax_rows(const float* y, int N, int* out) {
    const int m = blockIdx.x;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = bf16_round(y[(size_t)m * N + n]);
        if (v > bv || (v == bv && n < bi)) { bv = v; bi = n; }
    }
    __shared__ float sv[1024]; __shared__ int si[1024];
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float v2 = sv[threadIdx.x + s]; int i2 = si[threadIdx.x + s];
            if (v2 > sv[threadIdx.x] || (v2 == sv[threadIdx.x] && i2 < si[threadIdx.x])) { sv[threadIdx.x] = v2; si[threadIdx.x] = i2; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[m] = si[0];
}

// ================================================================ v3: fused hyper-connection (HC) sublayer, 2 launches
// Spec (docs/ARCH_QWEN4.md 3.1), per token row m, 4 streams of 2048:
//   Xn[s] = bf16(v*r + (v*r)*w[s]),  r = rsqrt(sum(v^2)/2048 + 1e-6), v = f32(X[s])
//   low = bf16(Xn . Wd^T) [256];  inj = bf16(Xn . Wi^T) [4];  u = bf16(silu(f32(low)/4))
//   g = u . Wu^T (fp32) [8192];  y[d] = bf16( (((s0 + s1) + s2) + s3) / 4 ),  s_q = sigmoid(g[q*2048+d]) * f32(Xn[q][d])
// K1 hc_norm_down: grid (32 k-slices of 256, 4 row-groups of 65 outputs). Each block recomputes its stream's RMS, writes
//   its slice of Xn, and writes fixed-slot partial dots part[slice][m][260] (rows 0..255 = Wd, 256..259 = Wi). No atomics.
// K2 hc_up_mix: every block reduces the 32 partials in slice order (deterministic), forms u, then computes 4 g rows per
//   output d and the stream mix. Block (0) also writes inj. Per-row work is independent of M (batch-invariant).
#define HC_N 4
#define HC_H 2048
#define HC_K 8192
#define HC_LOW 256
#define HC_OUT 260
#define HC_SLICES 32

extern "C" __global__ void __launch_bounds__(256) hc_norm_down(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ wn, const __nv_bfloat16* __restrict__ Wd,
    const __nv_bfloat16* __restrict__ Wi, __nv_bfloat16* __restrict__ Xn, float* __restrict__ part, int M) {
    const int slice = blockIdx.x, k0 = slice * 256, stream = k0 / HC_H;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    __shared__ float rs[8];
    __shared__ float xs[8][256];  // normalised slice per row (as the bf16-rounded value, widened)
    // 1. per-row RMS of this stream (fixed order: lane-strided then warp_sum), warp m handles row m (M <= 8)
    if (warp < M) {
        float acc = 0.f;
        const __nv_bfloat16* xr = X + (size_t)warp * HC_K + stream * HC_H;
        for (int i = lane; i < HC_H; i += WARP) { float v = __bfloat162float(xr[i]); acc = __fmaf_rn(v, v, acc); }
        acc = warp_sum(acc);
        if (lane == 0) rs[warp] = rsqrtf(acc / HC_H + 1e-6f);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < M * 256; i += blockDim.x) {
        int m = i / 256, kk = i % 256;
        float v = __bfloat162float(X[(size_t)m * HC_K + k0 + kk]);
        float vr = v * rs[m];
        float o = bf16_round(vr + vr * __bfloat162float(wn[k0 + kk]));
        xs[m][kk] = o;
        if (blockIdx.y == 0) Xn[(size_t)m * HC_K + k0 + kk] = __float2bfloat16_rn(o);
    }
    __syncthreads();
    // 2. partial dots over this 256-wide k-slice: lane covers 8 consecutive k (one 16 B load per output row)
    const int rows_per_y = (HC_OUT + gridDim.y - 1) / gridDim.y;
    const int r_begin = blockIdx.y * rows_per_y, r_end = min(HC_OUT, r_begin + rows_per_y);
    for (int r = r_begin + warp; r < r_end; r += 8) {
        const __nv_bfloat16* wrow = (r < HC_LOW) ? Wd + (size_t)r * HC_K : Wi + (size_t)(r - HC_LOW) * HC_K;
        uint4 wv = ldg_stream(reinterpret_cast<const uint4*>(wrow + k0 + lane * 8));
        float wf[8]; bf16x8_to_f32(wv, wf);
        for (int m = 0; m < M; m++) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[m][lane * 8]);
            const float4 b = *reinterpret_cast<const float4*>(&xs[m][lane * 8 + 4]);
            float s = warp_sum(dot8(0.f, wf, a, b));
            if (lane == 0) part[((size_t)slice * 8 + m) * HC_OUT + r] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) hc_up_mix(
    const float* __restrict__ part, const __nv_bfloat16* __restrict__ Wu, const __nv_bfloat16* __restrict__ Xn,
    __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ inj, int M) {
    __shared__ float us[8][HC_LOW];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    // 1. deterministic reduction of the 32 slice partials -> low (bf16) -> u = bf16(silu(low/4)); inj by block 0
    for (int i = threadIdx.x; i < M * HC_OUT; i += blockDim.x) {
        int m = i / HC_OUT, r = i % HC_OUT;
        float s = 0.f;
        for (int sl = 0; sl < HC_SLICES; sl++) s += part[((size_t)sl * 8 + m) * HC_OUT + r];
        float b = bf16_round(s);
        if (r < HC_LOW) { float z = b / HC_N; us[m][r] = bf16_round(z / (1.f + expf(-z))); }
        else if (blockIdx.x == 0) inj[m * HC_N + (r - HC_LOW)] = __float2bfloat16_rn(b);
    }
    __syncthreads();
    // 2. each warp: 2 outputs d; for each, 4 rows of Wu (one per stream), 512 B each = one 16 B load per lane
    for (int dd = 0; dd < 2; dd++) {
        const int d = (blockIdx.x * 8 + warp) * 2 + dd;
        if (d >= HC_H) break;
        uint4 wv[HC_N];
#pragma unroll
        for (int q = 0; q < HC_N; q++) wv[q] = ldg_stream(reinterpret_cast<const uint4*>(Wu + (size_t)(q * HC_H + d) * HC_LOW + lane * 8));
        for (int m = 0; m < M; m++) {
            const float4 a = *reinterpret_cast<const float4*>(&us[m][lane * 8]);
            const float4 b = *reinterpret_cast<const float4*>(&us[m][lane * 8 + 4]);
            float sq[HC_N];
#pragma unroll
            for (int q = 0; q < HC_N; q++) {
                float wf[8]; bf16x8_to_f32(wv[q], wf);
                float g = warp_sum(dot8(0.f, wf, a, b));
                sq[q] = (1.f / (1.f + expf(-g))) * __bfloat162float(Xn[(size_t)m * HC_K + q * HC_H + d]);
            }
            if (lane == 0) y[(size_t)m * HC_H + d] = __float2bfloat16_rn((((sq[0] + sq[1]) + sq[2]) + sq[3]) / HC_N);
        }
    }
}

// HC_COMBINE: R'[s] = bf16( f32(R[s]) + f32(B) * 2*sigmoid(f32(inj[s])/4) ), B fp32 [M][2048] (MoE output form) or bf16
extern "C" __global__ void hc_combine(const __nv_bfloat16* __restrict__ R, const float* __restrict__ B,
                                      const __nv_bfloat16* __restrict__ inj, __nv_bfloat16* __restrict__ Rout, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * HC_K) return;
    int m = i / HC_K, s = (i % HC_K) / HC_H, d = i % HC_H;
    float a = 2.f / (1.f + expf(-__bfloat162float(inj[m * HC_N + s]) / HC_N));
    Rout[i] = __float2bfloat16_rn(__bfloat162float(R[i]) + B[(size_t)m * HC_H + d] * a);
}

// ================================================================ v4: Gated DeltaNet decode (30 layers), spec 3.4
// gdn_conv: causal depthwise conv (kernel 4) + SiLU over 8192 channels for M sequential tokens.
//   state Sc[c][0..2] = raw qkv at p-3..p-1 (bf16). u[m][c] = bf16(silu(w0*S0 + w1*S1 + w2*S2 + w3*qkv[m][c])) (fp32).
//   Reads Sc_in, writes Sc_out after all M tokens (so a rejected speculative suffix can be rolled back by replay).
extern "C" __global__ void gdn_conv(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ w,
                                    const __nv_bfloat16* __restrict__ Sc_in, __nv_bfloat16* __restrict__ Sc_out,
                                    __nv_bfloat16* __restrict__ u, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float w0 = __bfloat162float(w[c * 4]), w1 = __bfloat162float(w[c * 4 + 1]), w2 = __bfloat162float(w[c * 4 + 2]),
          w3 = __bfloat162float(w[c * 4 + 3]);
    __nv_bfloat16 s0 = Sc_in[c * 3], s1 = Sc_in[c * 3 + 1], s2 = Sc_in[c * 3 + 2];
    for (int m = 0; m < M; m++) {
        __nv_bfloat16 xin = qkv[(size_t)m * 8192 + c];
        float acc = w0 * __bfloat162float(s0);
        acc = __fmaf_rn(w1, __bfloat162float(s1), acc);
        acc = __fmaf_rn(w2, __bfloat162float(s2), acc);
        acc = __fmaf_rn(w3, __bfloat162float(xin), acc);
        u[(size_t)m * 8192 + c] = __float2bfloat16_rn(acc / (1.f + expf(-acc)));
        s0 = s1; s1 = s2; s2 = xin;
    }
    Sc_out[c * 3] = s0; Sc_out[c * 3 + 1] = s1; Sc_out[c * 3 + 2] = s2;
}

// gdn_recur: grid = 32 V-heads, block = 256 threads (8 warps); warp w owns state rows vi = w*16 .. w*16+15.
// Per token m (sequential): q,k of K-head h = hv/2 are L2-normalised (q also * 128^-0.5); gl = -exp(A_log)*softplus(a+dt);
// be = sigmoid(b); for each row: S *= exp(gl); dv = (v - S.k)*be; S += dv*k; o = bf16(S.q). Then RMSNormGated:
// n = bf16( of * rsqrt(mean(of^2)+1e-6) * norm_w * sigmoid(z) ). State: fp32 [32][128 (v)][128 (k)], in -> out.
extern "C" __global__ void __launch_bounds__(256) gdn_recur(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w, const float* __restrict__ S_in, float* __restrict__ S_out,
    __nv_bfloat16* __restrict__ n_out, int M) {
    const int hv = blockIdx.x, h = hv / 2;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    __shared__ float qs[128], ks[128], os_[128], red[8];
    // each lane keeps 4 consecutive k-columns of each of its warp's 16 rows in registers: S[16][4]
    float S[16][4];
    const float* Sb = S_in + (size_t)hv * 128 * 128;
#pragma unroll
    for (int r = 0; r < 16; r++) {
        float4 v4 = *reinterpret_cast<const float4*>(Sb + (size_t)(warp * 16 + r) * 128 + lane * 4);
        S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
    }
    const float Alog = __bfloat162float(A_log[hv]), dtb = __bfloat162float(dt_bias[hv]);
    for (int m = 0; m < M; m++) {
        const __nv_bfloat16* um = u + (size_t)m * 8192;
        // L2 norms of q[h], k[h] (warp 0: q, warp 1: k), fixed order
        if (warp < 2) {
            const __nv_bfloat16* src = um + (warp == 0 ? 0 : 2048) + h * 128;
            float v[4], ss = 0.f;
#pragma unroll
            for (int t = 0; t < 4; t++) { v[t] = __bfloat162float(src[lane * 4 + t]); ss = __fmaf_rn(v[t], v[t], ss); }
            ss = warp_sum(ss);
            float sc = rsqrtf(ss + 1e-6f) * (warp == 0 ? rsqrtf(128.f) : 1.f);
#pragma unroll
            for (int t = 0; t < 4; t++) (warp == 0 ? qs : ks)[lane * 4 + t] = v[t] * sc;
        }
        __syncthreads();
        float s = __bfloat162float(a[(size_t)m * 32 + hv]) + dtb;
        float sp = s <= 20.f ? log1pf(expf(s)) : s;
        float decay = expf(-expf(Alog) * sp);
        float be = 1.f / (1.f + expf(-__bfloat162float(b[(size_t)m * 32 + hv])));
        float kk[4], qq[4];
#pragma unroll
        for (int t = 0; t < 4; t++) { kk[t] = ks[lane * 4 + t]; qq[t] = qs[lane * 4 + t]; }
#pragma unroll
        for (int r = 0; r < 16; r++) {
            const int vi = warp * 16 + r;
            float sk = 0.f;
#pragma unroll
            for (int t = 0; t < 4; t++) { S[r][t] *= decay; sk = __fmaf_rn(S[r][t], kk[t], sk); }
            sk = warp_sum(sk);
            float dv = (__bfloat162float(um[4096 + hv * 128 + vi]) - sk) * be;
            float o = 0.f;
#pragma unroll
            for (int t = 0; t < 4; t++) { S[r][t] = __fmaf_rn(dv, kk[t], S[r][t]); o = __fmaf_rn(S[r][t], qq[t], o); }
            o = warp_sum(o);
            if (lane == 0) os_[vi] = bf16_round(o);
        }
        __syncthreads();
        // RMSNormGated over the head's 128 outputs (warp 0), fixed order
        if (warp == 0) {
            float ss = 0.f;
#pragma unroll
            for (int t = 0; t < 4; t++) { float v = os_[lane * 4 + t]; ss = __fmaf_rn(v, v, ss); }
            ss = warp_sum(ss);
            float r = rsqrtf(ss / 128.f + 1e-6f);
#pragma unroll
            for (int t = 0; t < 4; t++) {
                int d = lane * 4 + t;
                float zg = 1.f / (1.f + expf(-__bfloat162float(z[(size_t)m * 4096 + hv * 128 + d])));
                n_out[(size_t)m * 4096 + hv * 128 + d] =
                    __float2bfloat16_rn(os_[d] * r * __bfloat162float(norm_w[d]) * zg);
            }
        }
        __syncthreads();
    }
    float* So = S_out + (size_t)hv * 128 * 128;
#pragma unroll
    for (int r = 0; r < 16; r++)
        *reinterpret_cast<float4*>(So + (size_t)(warp * 16 + r) * 128 + lane * 4) = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
}

// ================================================================ v5: MoE router + top-8 + union build (one block)
// rl[m][256] bf16 router logits (from a gemv). pr = softmax(f32(rl)) (fp32, max-subtracted, fixed-order sum);
// top-8 by value, ties -> lower expert id (matches torch.topk on distinct values; deterministic on ties);
// w = val / sum(val) (fp32, slot order). Then builds the weight-major work list: uexp[nu], umask[nu] (bit m = row m uses
// it), in first-appearance order over (m, slot) - the same order the bench used. Single block of 256 threads, M <= 8.
extern "C" __global__ void __launch_bounds__(256) moe_router_topk(const __nv_bfloat16* __restrict__ rl, int M,
                                                                  int* __restrict__ topk_ids, float* __restrict__ topk_w,
                                                                  int* __restrict__ uexp, uint32_t* __restrict__ umask,
                                                                  int* __restrict__ nu_out) {
    __shared__ float pr[8][256];
    __shared__ float red[8];
    __shared__ int ids_s[8][8];
    const int e = threadIdx.x, warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    for (int m = 0; m < M; m++) {
        float v = __bfloat162float(rl[m * 256 + e]);
        // max
        float mx = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[warp] = mx;
        __syncthreads();
        mx = red[0];
        for (int w = 1; w < 8; w++) mx = fmaxf(mx, red[w]);
        __syncthreads();
        float ex = expf(v - mx);
        float s = warp_sum(ex);
        if (lane == 0) red[warp] = s;
        __syncthreads();
        float tot = 0.f;
        for (int w = 0; w < 8; w++) tot += red[w];
        pr[m][e] = ex / tot;
        __syncthreads();
    }
    if (threadIdx.x < M) {  // one thread per row: 8 passes of argmax with lower-id tie-break (256 x 8, trivial)
        const int m = threadIdx.x;
        float vals[8]; int ids[8]; uint32_t taken[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float sum = 0.f;
        for (int k = 0; k < 8; k++) {
            float bv = -1.f; int bi = 0;
            for (int x = 0; x < 256; x++) {
                if (taken[x >> 5] >> (x & 31) & 1) continue;
                if (pr[m][x] > bv) { bv = pr[m][x]; bi = x; }
            }
            taken[bi >> 5] |= 1u << (bi & 31);
            vals[k] = bv; ids[k] = bi; sum += bv;
        }
        for (int k = 0; k < 8; k++) { topk_ids[m * 8 + k] = ids[k]; topk_w[m * 8 + k] = vals[k] / sum; ids_s[m][k] = ids[k]; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {  // union in first-appearance order (deterministic)
        int nu = 0;
        for (int m = 0; m < M; m++)
            for (int k = 0; k < 8; k++) {
                int x = ids_s[m][k], p = -1;
                for (int q = 0; q < nu; q++) if (uexp[q] == x) { p = q; break; }
                if (p < 0) { uexp[nu] = x; umask[nu] = 1u << m; nu++; } else umask[p] |= 1u << m;
            }
        *nu_out = nu;
    }
}

// device-sized variants: grid.x = 8*M (max union), blocks beyond the router-computed union size exit immediately
#define MOE_DYN_ENTRY(MM)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256)                                                                   \
        moe_gate_up_dyn_m##MM(const __nv_bfloat16* gu, const __nv_bfloat16* x, const int* uexp, const uint32_t* umask,  \
                              const int* nu, __nv_bfloat16* h, int H, int I) {                                          \
        if ((int)blockIdx.x >= *nu) return;                                                                             \
        moe_gate_up_impl<MM>(gu, x, uexp, umask, h, H, I);                                                              \
    }                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                   \
        moe_down_dyn_m##MM(const __nv_bfloat16* dw, const __nv_bfloat16* h, const int* uexp, const uint32_t* umask,     \
                           const int* nu, const int* ids, const float* w, float* part, int H, int I, int TOPK) {        \
        if ((int)blockIdx.x >= *nu) return;                                                                             \
        moe_down_impl<MM>(dw, h, uexp, umask, ids, w, part, H, I, TOPK);                                                \
    }
MOE_DYN_ENTRY(1)
MOE_DYN_ENTRY(2)
MOE_DYN_ENTRY(3)
MOE_DYN_ENTRY(4)
MOE_DYN_ENTRY(5)

// ================================================================ v6: lossless 12-bit weights ("c12") fused into gemv_mma
// Measured on real Qwen4 weights (10 Dec): 99.93-99.97% of BF16 weights have an exponent inside a 15-value window, so each
// weight = 1 byte (sign<<7 | 7-bit mantissa) + 4-bit exponent offset (0..14; 15 = escape). Escaped weights (5-26 per
// 16-row tile) keep their exact BF16 value in a per-tile list. The kernel rebuilds the EXACT BF16 fragment in registers and
// runs the identical mma sequence as gemv_mma, so its output is bitwise identical while reading 12/16 of the bytes.
// Planes follow the mma fragment order of permute_mma: item it = (tile, kblock, lane) -> mant[it*8 .. +8], expn[it*4 .. +4].
// Escapes: tile R owns esc_idx/esc_val[esc_off[R] .. esc_off[R+1]), esc_idx = index of the weight within the tile's
// (kblocks x 32 lanes x 8) fragment-ordered block.
__device__ __forceinline__ uint32_t c12_decode_pair(uint32_t mant2, uint32_t e2, int e0, int base_idx,
                                                    const uint32_t* __restrict__ eidx, const uint16_t* __restrict__ eval,
                                                    int ne) {
    uint32_t out = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint32_t m = (mant2 >> (8 * h)) & 0xff, e = (e2 >> (4 * h)) & 0xf;
        uint32_t v;
        if (e != 15u) {
            v = ((m & 0x80u) << 8) | ((uint32_t)(e0 + (int)e) << 7) | (m & 0x7fu);
        } else {  // rare: exact BF16 from the tile's escape list
            v = 0;
            for (int q = 0; q < ne; q++) if (eidx[q] == (uint32_t)(base_idx + h)) { v = eval[q]; break; }
        }
        out |= v << (16 * h);
    }
    return out;
}

extern "C" __global__ void __launch_bounds__(256) gemv_mma_c12(
    const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn, const int* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_idx, const uint16_t* __restrict__ esc_val, int e0,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int N, int K, int M) {
    extern __shared__ __nv_bfloat16 xs16[];
    const int KP = K + 8;
    for (int i = threadIdx.x; i < 8 * K; i += blockDim.x) {
        int m = i / K;
        xs16[m * KP + (i % K)] = m < M ? x[(size_t)m * K + (i % K)] : __float2bfloat16_rn(0.f);
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP, g = lane >> 2, t = lane & 3;
    const int R = blockIdx.x, GY = gridDim.y, gy = blockIdx.y;
    const int KB = K / 16, nsplit = 8 * GY, kb_per = (KB + nsplit - 1) / nsplit;
    const int kb0 = min(KB, (gy * 8 + warp) * kb_per), kb_end = min(KB, kb0 + kb_per), kb_n = kb_end - kb0;
    const int eb = esc_off[R], ne = esc_off[R + 1] - eb;
    const uint32_t* eidx = esc_idx + eb; const uint16_t* eval = esc_val + eb;
    const size_t tile_item0 = (size_t)R * KB * 32;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j0 = 0; j0 < kb_n; j0 += 8) {
        uint2 mv[8]; uint32_t ev[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (j0 + u < kb_n) {
                const size_t it = tile_item0 + (size_t)(kb0 + j0 + u) * 32 + lane;
                mv[u] = __ldg(reinterpret_cast<const uint2*>(mant) + it);
                ev[u] = __ldg(reinterpret_cast<const uint32_t*>(expn) + it);
            } else { mv[u] = make_uint2(0, 0); ev[u] = 0; }
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (j0 + u >= kb_n) break;
            const int local = ((kb0 + j0 + u) * 32 + lane) * 8;  // weight index inside this tile's block
            uint4 a;
            a.x = c12_decode_pair(mv[u].x & 0xffff, ev[u] & 0xff, e0, local + 0, eidx, eval, ne);
            a.y = c12_decode_pair(mv[u].x >> 16, (ev[u] >> 8) & 0xff, e0, local + 2, eidx, eval, ne);
            a.z = c12_decode_pair(mv[u].y & 0xffff, (ev[u] >> 16) & 0xff, e0, local + 4, eidx, eval, ne);
            a.w = c12_decode_pair(mv[u].y >> 16, ev[u] >> 24, e0, local + 6, eidx, eval, ne);
            const int kc = (kb0 + j0 + u) * 16 + 2 * t;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs16[g * KP + kc]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs16[g * KP + kc + 8]);
            mma_bf16_16816(d, a, b0, b1);
        }
    }
    __shared__ float red[8][32][4];
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][lane][q] = d[q];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < 8; w++)
#pragma unroll
            for (int q = 0; q < 4; q++) s[q] += red[w][lane][q];
        const int row0 = R * 16 + g, row1 = row0 + 8, tk0 = 2 * t, tk1 = 2 * t + 1;
        float* out = y + (size_t)gy * 8 * N;
        const bool ok0 = row0 < N, ok1 = row1 < N;
        const int mlim = (GY == 1) ? M : 8;
        if (tk0 < mlim) { if (ok0) out[(size_t)tk0 * N + row0] = s[0]; if (ok1) out[(size_t)tk0 * N + row1] = s[2]; }
        if (tk1 < mlim) { if (ok0) out[(size_t)tk1 * N + row0] = s[1]; if (ok1) out[(size_t)tk1 * N + row1] = s[3]; }
    }
}
