// fi_route.cu: fused Qwen4 MoE routing for 1 <= M <= 8 (FI_MOE_ROUTE_FI, vm/patch_vllm_moe_route_fi.py).
// Compile with -O3 -cubin and WITHOUT --use_fast_math (and without -ftz=true / -prec-div=false): the top-8 softmax
// must use the same IEEE expf / division / denormal behaviour as vLLM's topk_softmax_kernels.cu, which vLLM builds
// with the plain torch NVCC flags.
//
// fi_route_fused_v1 (one launch, grid 33 x 256 threads):
//   phase 1, all CTAs: one warp per weight row. Rows 0..255 are the router gate [256, 2048], row 256 is the
//     shared-expert gate [1, 2048]. The M activation rows are staged once per CTA in 32 KiB of shared memory.
//     Each lane holds 8 uint4 (64 bf16) of its row and computes, for every token
//     m < M, a fixed FP32 FMA chain (dot8, uint4 index c*32+lane, c = 0..7) followed by a fixed XOR-tree warp sum.
//     The result is rounded once to BF16 (RNE), like the stock BF16-out GEMM, and written to logits[m][row] or
//     sgate[m]. The arithmetic of a (row, token) pair never depends on M: batch-invariant per row.
//   hand-off: every CTA fences its writes and thread 0 arrives on an int32 counter with atom.acq_rel.gpu
//     (integer atomic only). The last CTA to arrive has acquired every producer's release before its CTA barrier,
//     runs phase 2 and resets the counter to 0. No spinning. The host gives each captured invocation its own
//     counter and each (layer, stream) its own eager counter.
//   phase 2, last CTA: warp m < M runs a copy of vLLM's topkGating<8,256,4,16,32,int,bf16,SOFTMAX,
//     FULL_WARP_SELECT=true,PADDED=false> (the instantiation in the run16 profile) on the BF16 logits of row m:
//     same lane-to-expert layout (lane l owns experts 8l..8l+7), same fmaxf / expf / sum butterfly order, same
//     NaN/Inf clamp, same redux.sync top-k with lowest-expert tie-breaking, same selected_sum order and the same
//     weight = score * (1.f / max(sum, eps-rule)) arithmetic, and the same is_padding -> id -1 rule. Then threads
//     0..63 build the expert union (first-appearance order over [row][slot], per-expert row bitmask, count) that
//     moe_gate_up_dyn_v2 / moe_down_dyn_v2 in fi_kernels_v2.cu consume.
//
// fi_route_topk_v1 (one launch, grid 1 x 256 threads): phase 2 only, on logits produced by the stock router GEMM.
//   Given the same BF16 logits it returns topk_ids / topk_weights bit-identical to vLLM's topk_softmax, plus the
//   union, in one launch instead of topkGating + moe_union_from_ids_v2.
//
// Scratch / ABI (all device pointers, row-major, contiguous):
//   x [M][x_stride] bf16 (16 B aligned rows), w_router [256][2048] bf16, w_sgate [2048] bf16 or null,
//   is_padding [M] uint8 (torch.bool) or null, logits [M][256] bf16, sgate [M] bf16 (ignored when w_sgate is null),
//   ids [M][8] int32, weights [M][8] fp32, experts [8M] int32, masks [8M] uint32, count [1] int32,
//   counter [1] uint32 (zero before the first launch; the kernel leaves it zero).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kHidden = 2048;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kMaxRows = 8;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kWeightRows = kExperts + 1;  // router rows + shared-expert gate row
constexpr int kGemvCtas = (kWeightRows + kWarps - 1) / kWarps;  // 33
static_assert(kHidden == 8 * 32 * 8, "one warp owns a 2048-wide row as 8 uint4 per lane");
static_assert(kExperts == 32 * 8, "lane l owns experts 8l..8l+7, one 16-byte load, as in topkGating");

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// bf16 x bf16 products are exact in FP32, so each FMA equals one FP32 add of the exact product.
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

// Device-scope acquire-release arrival on the hand-off counter (PTX ISA >= 6.0, sm_70+).
__device__ __forceinline__ unsigned arrive_acq_rel(unsigned int* counter) {
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
    return prev;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFullWarp, v, o));
    return v;
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t word) {
    __nv_bfloat162 pair;
    *reinterpret_cast<uint32_t*>(&pair) = word;
    return __bfloat1622float2(pair);  // .x = lower address element, .y = upper, as in topkGating
}

// One warp routes one row. Mirrors topkGating<VPT=8, 256, 4, 16, 32, int, bf16, SOFTMAX, true, false> with
// routed_scaling_factor = 1.0 (topk_softmax always passes 1.0). Writes ids/weights for the row and the ids into
// `selected` (shared memory, 8 entries) for the union.
__device__ __forceinline__ void route_row(const bf16* __restrict__ row_logits, bool pad_row, int renormalize,
                                          int* __restrict__ ids_row, float* __restrict__ weights_row,
                                          int* __restrict__ selected) {
    const int lane = threadIdx.x & 31;
    const uint4 packed = __ldcg(reinterpret_cast<const uint4*>(row_logits) + lane);
    float row_chunk[8];
    {
        const float2 a = bf16x2_to_float2(packed.x), b = bf16x2_to_float2(packed.y);
        const float2 c = bf16x2_to_float2(packed.z), d = bf16x2_to_float2(packed.w);
        row_chunk[0] = a.x; row_chunk[1] = a.y; row_chunk[2] = b.x; row_chunk[3] = b.y;
        row_chunk[4] = c.x; row_chunk[5] = c.y; row_chunk[6] = d.x; row_chunk[7] = d.y;
    }

    // Softmax, statement for statement as in topkGating (max() on floats is fmaxf).
    float thread_max = row_chunk[0];
#pragma unroll
    for (int ii = 1; ii < 8; ++ii) thread_max = fmaxf(thread_max, row_chunk[ii]);
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) thread_max = fmaxf(thread_max, __shfl_xor_sync(kFullWarp, thread_max, mask));
    float row_sum = 0.f;
#pragma unroll
    for (int ii = 0; ii < 8; ++ii) {
        row_chunk[ii] = expf(row_chunk[ii] - thread_max);
        row_sum += row_chunk[ii];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) row_sum += __shfl_xor_sync(kFullWarp, row_sum, mask);
    const float reciprocal_row_sum = 1.f / row_sum;
#pragma unroll
    for (int ii = 0; ii < 8; ++ii) row_chunk[ii] = row_chunk[ii] * reciprocal_row_sum;
    // NaN/Inf -> 0, so a degenerate row selects experts 0..7 with weight 0 (stock behaviour).
#pragma unroll
    for (int ii = 0; ii < 8; ++ii)
        if (isnan(row_chunk[ii]) || isinf(row_chunk[ii])) row_chunk[ii] = 0.f;

    // selectTopkFullWarp: scores are >= +0, so bits + 1 order like the values and keep +0 above "selected" (0).
    uint32_t keys[8];
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) keys[slot] = __float_as_uint(row_chunk[slot]) + 1u;
    uint32_t best_key = 0u, best_expert = 0u;
    int best_slot = 0;
    auto scan_lane = [&]() {
        best_key = keys[0];
        best_slot = 0;
#pragma unroll
        for (int slot = 1; slot < 8; ++slot) {
            if (keys[slot] > best_key) {  // strict: ties keep the lowest expert of this lane
                best_key = keys[slot];
                best_slot = slot;
            }
        }
        best_expert = (uint32_t)(lane * 8 + best_slot);
    };
    scan_lane();
    float my_score = 0.f, selected_sum = 0.f;
    int my_expert = 0;
    for (int k_idx = 0; k_idx < kTopK; ++k_idx) {
        const uint32_t max_key = __reduce_max_sync(kFullWarp, best_key);
        const uint32_t expert = __reduce_min_sync(kFullWarp, best_key == max_key ? best_expert : 0xffffffffu);
        const float score = __uint_as_float(max_key - 1u);
        selected_sum += score;
        if (lane == k_idx) {
            my_score = score;
            my_expert = (int)expert;
        }
        if (best_expert == expert) {
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) keys[slot] = slot == best_slot ? 0u : keys[slot];
            scan_lane();
        }
    }
    if (lane < kTopK) {
        float scale = 1.0f;  // (float)routed_scaling_factor, always 1.0 from topk_softmax
        if (renormalize) {
            const float denom = selected_sum > 0.f ? selected_sum : 1.f;
            scale /= denom;
        }
        const int id = pad_row ? -1 : my_expert;
        weights_row[lane] = my_score * scale;
        ids_row[lane] = id;
        selected[lane] = id;
    }
}

// Expert union over the first rows*8 entries of `selected` ([row][slot]), skipping ids outside [0, 256).
// Same result as moe_union_from_ids_v2's serial loop: experts in first-appearance order, masks = OR of 1 << row
// over every occurrence, count = number of distinct experts. Threads 0..63 (warps 0 and 1) do the work.
__device__ __forceinline__ void build_union(const int* __restrict__ selected, int rows, int* __restrict__ experts,
                                            uint32_t* __restrict__ masks, int* __restrict__ count,
                                            unsigned* __restrict__ ballots) {
    const int t = threadIdx.x;
    const int n = rows * kTopK;
    bool first = false;
    uint32_t mask = 0u;
    int e = -1;
    if (t < 2 * 32) {
        if (t < n) e = selected[t];
        const bool valid = t < n && e >= 0 && e < kExperts;
        first = valid;
        if (valid) {
            for (int j = 0; j < n; ++j) {
                if (selected[j] == e) {
                    if (j < t) first = false;
                    mask |= 1u << (j / kTopK);
                }
            }
        }
        const unsigned b = __ballot_sync(kFullWarp, first);
        if ((t & 31) == 0) ballots[t >> 5] = b;
    }
    __syncthreads();
    if (t < 2 * 32 && first) {
        const unsigned below = (t & 31) ? (0xffffffffu >> (32 - (t & 31))) : 0u;
        const int rank = __popc(ballots[t >> 5] & below) + (t >= 32 ? __popc(ballots[0]) : 0);
        experts[rank] = e;
        masks[rank] = mask;
    }
    if (t == 0) *count = __popc(ballots[0]) + __popc(ballots[1]);
}

__device__ __forceinline__ void route_and_union(const bf16* __restrict__ logits, int logits_stride,
                                                const uint8_t* __restrict__ is_padding, int rows, int renormalize,
                                                int* __restrict__ ids, float* __restrict__ weights,
                                                int* __restrict__ experts, uint32_t* __restrict__ masks,
                                                int* __restrict__ count) {
    __shared__ int selected[kMaxRows * kTopK];
    __shared__ unsigned ballots[2];
    const int warp = threadIdx.x >> 5;
    if (warp < rows) {
        const bool pad_row = is_padding != nullptr && is_padding[warp] != 0;
        route_row(logits + (size_t)warp * logits_stride, pad_row, renormalize, ids + warp * kTopK,
                  weights + warp * kTopK, selected + warp * kTopK);
    }
    __syncthreads();
    build_union(selected, rows, experts, masks, count, ballots);
}
}  // namespace

// Grid (33), block 256. See the header for the ABI. `counter` must be a zeroed int32 owned by this (layer, stream).
extern "C" __global__ void __launch_bounds__(256) fi_route_fused_v1(
    const bf16* __restrict__ x, int x_stride, const bf16* __restrict__ w_router, const bf16* __restrict__ w_sgate,
    const uint8_t* __restrict__ is_padding, int M, int renormalize, bf16* __restrict__ logits,
    bf16* __restrict__ sgate, int* __restrict__ ids, float* __restrict__ weights, int* __restrict__ experts,
    uint32_t* __restrict__ masks, int* __restrict__ count, unsigned int* __restrict__ counter) {
    const int rows = M < kMaxRows ? (M > 0 ? M : 0) : kMaxRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = blockIdx.x * kWarps + warp;
    const bf16* wrow = r < kExperts ? w_router + (size_t)r * kHidden
                                    : (r == kExperts && w_sgate != nullptr ? w_sgate : nullptr);
    // Issue this warp's whole weight row first (4 KiB in flight per warp), then stage the M activation rows in
    // shared memory with all 256 threads so the per-token loop never waits on L2. Arithmetic is unchanged.
    __shared__ uint4 xs[kMaxRows * (kHidden / 8)];  // 32 KiB at M = 8
    uint4 w[8];
    if (wrow != nullptr) {
        const uint4* base = reinterpret_cast<const uint4*>(wrow) + lane;
#pragma unroll
        for (int c = 0; c < 8; ++c) w[c] = ldg_stream(base + c * 32);
    }
    for (int i = threadIdx.x; i < rows * (kHidden / 8); i += kThreads) {
        const int m = i / (kHidden / 8), v = i % (kHidden / 8);
        xs[i] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * x_stride) + v);
    }
    __syncthreads();
    if (wrow != nullptr) {
        for (int m = 0; m < rows; ++m) {
            const uint4* src = xs + m * (kHidden / 8) + lane;
            float sum = 0.f;
#pragma unroll
            for (int c = 0; c < 8; ++c) sum = dot8(sum, w[c], src[c * 32]);
            sum = warp_sum(sum);
            if (lane == 0) {
                if (r < kExperts) logits[m * kExperts + r] = __float2bfloat16_rn(sum);
                else sgate[m] = __float2bfloat16_rn(sum);
            }
        }
    }

    // Grid-wide hand-off without spinning: the last CTA to arrive owns phase 2.
    // Producer side: every writer fences (gpu scope) and the CTA barrier orders all writes before thread 0's
    // arrival. Arrival is one atom.add.acq_rel.gpu: its release half publishes this CTA's logits (cumulative over
    // the barrier), its acquire half (in the last CTA) observes every other CTA's release. The acquire happens
    // BEFORE the second barrier, so every warp of the last CTA is ordered after it (bar.sync is morally strong at
    // CTA scope), and the extra __threadfence after the barrier keeps the classic threadFenceReduction pattern too.
    __shared__ int is_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) is_last = arrive_acq_rel(counter) == gridDim.x - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    route_and_union(logits, kExperts, is_padding, rows, renormalize, ids, weights, experts, masks, count);
    // Reset for the next launch that uses this counter (stream-ordered, or a fresh per-capture counter).
    if (threadIdx.x == 0) atomicExch(counter, 0u);
}

// Grid (1), block 256. Exact mode: logits come from the stock router GEMM ([M][logits_stride] bf16, 16 B rows).
extern "C" __global__ void __launch_bounds__(256) fi_route_topk_v1(
    const bf16* __restrict__ logits, int logits_stride, const uint8_t* __restrict__ is_padding, int M,
    int renormalize, int* __restrict__ ids, float* __restrict__ weights, int* __restrict__ experts,
    uint32_t* __restrict__ masks, int* __restrict__ count) {
    const int rows = M < kMaxRows ? (M > 0 ? M : 0) : kMaxRows;
    route_and_union(logits, logits_stride, is_padding, rows, renormalize, ids, weights, experts, masks, count);
}

// Launch constants for the host side (documented here, checked by vm/test_moe_route_fi.py).
// fi_route_fused_v1: grid kGemvCtas = 33, block kThreads = 256. fi_route_topk_v1: grid 1, block 256.
static_assert(kGemvCtas == 33 && kThreads == 256, "host launch shapes in patch_vllm_moe_route_fi.py");
