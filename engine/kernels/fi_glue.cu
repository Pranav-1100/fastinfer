// Compile with the same flags as fi_kernels_v2.cu, including precise math.
// Share the fragment loads, MMA instructions and tiny projection reduction.
#define FI_DENSE_HELPERS_ONLY
#include "fi_kernels_v2.cu"
#include <cuda/atomic>

namespace {
struct ProjectionOutput {
    float* raw;
    bf16* rounded;
    float* widened;
};

__device__ __forceinline__ float4 load_partial(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void store_value(ProjectionOutput out, size_t i, float value) {
    if (out.raw) out.raw[i] = value;
    if (out.rounded || out.widened) {
        const bf16 rounded = __float2bfloat16_rn(value);
        if (out.rounded) out.rounded[i] = rounded;
        if (out.widened) out.widened[i] = __bfloat162float(rounded);
    }
}

template <class Fragments>
__device__ __forceinline__ void project(Fragments weights, const bf16* x, ProjectionOutput out,
                                        float4* scratch, unsigned* arrivals, int N, int K, int M) {
    __shared__ float4 partial[8][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KB = K / 16, splits = gridDim.y, split = blockIdx.y;
    const int width = (KB + 8 * splits - 1) / (8 * splits);
    const int start = min(KB, (split * 8 + warp) * width);
    const int count = min(KB - start, width);
    const int tiles = (N + 15) / 16;
    const int token_pairs = (M + 1) / 2;
    const int pair = lane & 3;
    const bool active = pair < token_pairs;
    const int scratch_stride = token_pairs * 8;
    const int scratch_lane = (lane >> 2) * token_pairs + pair;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        weights.set_tile(tile);
        partial[warp][lane] = dense_slice<8, false>(weights, x, tile, KB, M, start, count, 0);
        __syncthreads();
        if (warp == 0) {
            float4 value = {};
#pragma unroll
            for (int w = 0; w < 8; ++w) value = add4(value, partial[w][lane]);

            bool write = true;
            if (splits > 1) {
                float4* base = scratch + (size_t)tile * splits * scratch_stride;
                if (active) base[split * scratch_stride + scratch_lane] = value;
                __syncwarp();
                int last = 0;
                if (lane == 0) {
                    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(arrivals[tile]);
                    last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == splits - 1;
                    if (last) arrived.store(0, cuda::memory_order_relaxed);
                }
                write = __shfl_sync(full_warp, last, 0) != 0;
                // The acquire on lane 0 must precede every lane's reads. Counter
                // reuse is ordered by the stream, after the entire grid exits.
                if (write) {
                    __syncwarp();
                    if (active) {
                        value = {};
                        for (int gy = 0; gy < splits; ++gy) {
                            value = add4(value, load_partial(base + gy * scratch_stride + scratch_lane));
                        }
                    }
                }
            }
            if (write && tile * 16 + (lane >> 2) < N) store_dense(out, value, tile, N, M);
        }
        if (tile + gridDim.x < tiles) __syncthreads();
    }
}
}  // namespace

// Streaming grid/block match gemv_mma2. Scratch is [ceil(N/16)][GY][8*ceil(M/2)]
// float4s. One zero-initialized arrival counter per tile, reset by the winner.
extern "C" __global__ void __launch_bounds__(256, 4) glue_gemv(
    const bf16* Wp, const bf16* x, float* raw, bf16* rounded, float* widened,
    float4* scratch, unsigned* arrivals, int N, int K, int M) {
    project(Bf16Fragments{reinterpret_cast<const uint4*>(Wp)}, x, {raw, rounded, widened},
            scratch, arrivals, N, K, M);
}

extern "C" __global__ void __launch_bounds__(256, 4) glue_gemv_c12(
    const uint2* mant, const uint32_t* expn, const int* offsets,
    const uint32_t* indices, const uint16_t* values, int e0,
    const bf16* x, float* raw, bf16* rounded, float* widened,
    float4* scratch, unsigned* arrivals, int N, int K, int M) {
    project(C12Fragments{mant, expn, offsets, indices, values, (uint32_t)e0 * 0x00010001u, 0, 0},
            x, {raw, rounded, widened}, scratch, arrivals, N, K, M);
}

extern "C" __global__ void __launch_bounds__(512, 2) glue_gemv_tiny(
    const bf16* Wp, const bf16* x, float* raw, bf16* rounded, float* widened,
    int N, int K, int M, int GY) {
    dense_tiny(Bf16Fragments{reinterpret_cast<const uint4*>(Wp)}, x,
               ProjectionOutput{raw, rounded, widened}, N, K, M, GY);
}

extern "C" __global__ void __launch_bounds__(512, 2) glue_gemv_c12_tiny(
    const uint2* mant, const uint32_t* expn, const int* offsets,
    const uint32_t* indices, const uint16_t* values, int e0,
    const bf16* x, float* raw, bf16* rounded, float* widened,
    int N, int K, int M, int GY) {
    dense_tiny(C12Fragments{mant, expn, offsets, indices, values, (uint32_t)e0 * 0x00010001u, 0, 0},
               x, ProjectionOutput{raw, rounded, widened}, N, K, M, GY);
}

extern "C" __global__ void glue_shared_activation(
    const bf16* gate_up, bf16* out, int stride, int inner) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= inner) return;
    const bf16* row = gate_up + blockIdx.y * stride;
    const float gate = __bfloat162float(row[d]), up = __bfloat162float(row[d + inner]);
    const float silu = gate / (1.f + expf(-gate));
    out[blockIdx.y * inner + d] = __float2bfloat16_rn(__fmul_rn(silu, up));
}

extern "C" __global__ void glue_shared_routed_blend(
    const float* routed, const bf16* down, const bf16* gate, float* out, int hidden) {
    __shared__ float scale;
    if (threadIdx.x == 0) scale = 1.f / (1.f + expf(-__bfloat162float(gate[blockIdx.y])));
    __syncthreads();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const int i = blockIdx.y * hidden + d;
    // ATen stores the multiply before the add and rounds routed through BF16.
    const float scaled = __fmul_rn(scale, __bfloat162float(down[i]));
    out[i] = __fadd_rn(bf16_round(routed[i]), scaled);
}
