// Dense QSA decode (ARCH_QWEN4.md §3.5), for positions 0..2050.
// Compile as a standalone cubin for sm_80 or sm_120a, without --use_fast_math.
// Each row uses the same work and FP32 reduction order at every batch size.
#include <cuda_bf16.h>
#include <math_constants.h>

namespace {
constexpr int D = 256;
constexpr int Q_HEADS = 16;
constexpr int KV_HEADS = 2;
constexpr int WARP = 32;
constexpr int TILE = 32;
constexpr int MAX_SPLITS = (2051 + TILE - 1) / TILE;
constexpr int ATTN_THREADS = 128;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}
}  // namespace

// Grid (18, M), block (32). q2 is [M][16][2][256], kk/vv are [M][2][256].
// Norm weights are BF16[256]. Output q/gate are [M][16][256]; cache rows are
// [2][256]. The caller supplies capacity for p0+M rows and launches in stream order.
extern "C" __global__ void __launch_bounds__(WARP) qsa_prep(
    const __nv_bfloat16* __restrict__ q2, const __nv_bfloat16* __restrict__ kk,
    const __nv_bfloat16* __restrict__ vv, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, int p0,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Kc, __nv_bfloat16* __restrict__ Vc) {
    const int h = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    const int pos = p0 + m;
    const bool is_query = h < Q_HEADS;
    const int query = m * Q_HEADS + h;
    const int kv = m * KV_HEADS + h - Q_HEADS;
    const int cache = pos * KV_HEADS + h - Q_HEADS;
    const __nv_bfloat16* src = is_query ? q2 + query * 2 * D : kk + kv * D;
    const __nv_bfloat16* norm = is_query ? q_norm : k_norm;
    __nv_bfloat16* dst = is_query ? q_out + query * D : Kc + cache * D;

    float x[D / WARP], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / WARP; ++i) {
        x[i] = __bfloat162float(src[i * WARP + lane]);
        ss = __fmaf_rn(x[i], x[i], ss);
    }
    const float r = rsqrtf(warp_sum(ss) * (1.f / D) + 1e-6f);
#pragma unroll
    for (int i = 0; i < D / WARP; ++i) {
        const int d = i * WARP + lane;
        x[i] = bf16_round((x[i] * r) * (1.f + __bfloat162float(norm[d])));
    }

    // vLLM form (ARCH_QWEN4 6.7): inv_freq = 1 / base^(2i/64), computed in fp32, then theta = pos * inv_freq
    const float theta = float(pos) * (1.f / powf(1e7f, float(lane) / 32.f));
    const float c = bf16_round(cosf(theta)), s = bf16_round(sinf(theta));
    // Ref.rope uses separate FP32 products and a separate FP32 add/subtract.
    dst[lane] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x[0], c), __fmul_rn(x[1], s)));
    dst[WARP + lane] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x[1], c), __fmul_rn(x[0], s)));
#pragma unroll
    for (int i = 2; i < D / WARP; ++i) dst[i * WARP + lane] = __float2bfloat16_rn(x[i]);

    const __nv_bfloat16* copy_src = is_query ? src + D : vv + kv * D;
    __nv_bfloat16* copy_dst = is_query ? gate + query * D : Vc + cache * D;
#pragma unroll
    for (int i = 0; i < D / WARP; ++i) {
        const int d = i * WARP + lane;
        copy_dst[d] = copy_src[d];
    }
}

// Grid (16, S, M), block (128). S = ceil((p0+M)/32).
// For a row of length L, split s covers [32*s, min(32*(s+1), L)).
// The grid can have more splits than the row needs. Empty splits leave scratch
// unwritten and merge skips them. stats is FP32[M][16][S][2] (max, sum);
// acc is FP32[M][16][S][256], the unnormalized sum in the split's max frame.
extern "C" __global__ void __launch_bounds__(ATTN_THREADS) qsa_attn_split(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ Kc,
    const __nv_bfloat16* __restrict__ Vc, int p0,
    float* __restrict__ stats, float* __restrict__ acc) {
    const int h = blockIdx.x, split = blockIdx.y, m = blockIdx.z;
    const int first = split * TILE;
    const int count = min(TILE, p0 + m + 1 - first);
    if (count <= 0) return;

    __shared__ float scores[TILE];
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int kv_head = h / (Q_HEADS / KV_HEADS);
    const int query = m * Q_HEADS + h;
    const int part = query * gridDim.y + split;
    float qf[D / WARP];
#pragma unroll
    for (int i = 0; i < D / WARP; ++i) qf[i] = __bfloat162float(q[query * D + i * WARP + lane]);

    // One warp per dot. Each lane consumes the same channels in the same order.
    for (int t = warp; t < count; t += ATTN_THREADS / WARP) {
        const __nv_bfloat16* k = Kc + ((first + t) * KV_HEADS + kv_head) * D;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < D / WARP; ++i) {
            dot = __fmaf_rn(qf[i], __bfloat162float(k[i * WARP + lane]), dot);
        }
        const float score = warp_sum(dot) * (1.f / 16.f);
        if (lane == 0) scores[t] = score;
    }
    __syncthreads();

    if (warp == 0) {
        const float score = lane < count ? scores[lane] : -CUDART_INF_F;
        const float mx = warp_max(score);
        const float weight = expf(score - mx);
        const float total = warp_sum(weight);
        scores[lane] = weight;
        if (lane == 0) {
            stats[2 * part] = mx;
            stats[2 * part + 1] = total;
        }
    }
    __syncthreads();

    float a0 = 0.f, a1 = 0.f;
    for (int t = 0; t < count; ++t) {
        const __nv_bfloat16* v = Vc + ((first + t) * KV_HEADS + kv_head) * D + tid;
        a0 = __fmaf_rn(scores[t], __bfloat162float(v[0]), a0);
        a1 = __fmaf_rn(scores[t], __bfloat162float(v[ATTN_THREADS]), a1);
    }
    acc[part * D + tid] = a0;
    acc[part * D + tid + ATTN_THREADS] = a1;
}

// Grid (16, M), block (256). S is the scratch stride from qsa_attn_split.
// Rescale each partial to the row max, sum in ascending split order, and round
// to BF16 both before and after multiplying by the FP32 sigmoid of the gate.
extern "C" __global__ void __launch_bounds__(D) qsa_merge(
    const float* __restrict__ stats, const float* __restrict__ acc,
    const __nv_bfloat16* __restrict__ gate, int p0, int S,
    __nv_bfloat16* __restrict__ out) {
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    const int query = m * Q_HEADS + h;
    const int splits = (p0 + m + TILE) / TILE;
    const float* row_stats = stats + query * S * 2;
    const float* row_acc = acc + query * S * D;
    __shared__ float row_max, row_sum, scale[MAX_SPLITS];

    if (d == 0) {
        float mx = row_stats[0];
        for (int s = 1; s < splits; ++s) mx = fmaxf(mx, row_stats[2 * s]);
        row_max = mx;
    }
    __syncthreads();
    if (d < splits) scale[d] = expf(row_stats[2 * d] - row_max);
    __syncthreads();
    if (d == 0) {
        float total = 0.f;
        for (int s = 0; s < splits; ++s) total = __fmaf_rn(scale[s], row_stats[2 * s + 1], total);
        row_sum = total;
    }
    __syncthreads();

    float value = 0.f;
    for (int s = 0; s < splits; ++s) value = __fmaf_rn(scale[s], row_acc[s * D + d], value);
    const float sigmoid = 1.f / (1.f + expf(-__bfloat162float(gate[query * D + d])));
    out[query * D + d] = __float2bfloat16_rn(bf16_round(__fdiv_rn(value, row_sum)) * sigmoid);
}
