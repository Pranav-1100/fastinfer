// SM120 W8A16 skinny GEMM. Weight rows are the original vLLM FP8 storage.
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

struct WeightUnit {
    uint4 low, high;
};

__device__ __forceinline__ uint4 load_weight(const uint8_t* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 load_x(const __nv_bfloat16* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ unsigned unpack(uint16_t bytes) {
    unsigned result;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(bytes));
#else
    asm("{ .reg .b32 packed; .reg .b16 lo, hi; .reg .f32 x, y;\n"
        "cvt.rn.f16x2.e4m3x2 packed, %1;\n"
        "mov.b32 {lo,hi}, packed;\n"
        "cvt.f32.f16 x, lo; cvt.f32.f16 y, hi;\n"
        "cvt.rn.bf16x2.f32 %0, y, x; }"
        : "=r"(result) : "h"(bytes));
#endif
    return result;
}

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int Q>
__device__ __forceinline__ unsigned word(uint4 v) {
    if constexpr (Q == 0) return v.x;
    if constexpr (Q == 1) return v.y;
    if constexpr (Q == 2) return v.z;
    return v.w;
}

template<int Q, int T>
__device__ __forceinline__ void consume(const WeightUnit& w, uint4 b0, uint4 b1,
                                        uint4 b2, uint4 b3, float (&d)[T / 8][4]) {
    const unsigned lo = word<Q>(w.low), hi = word<Q>(w.high);
    const unsigned a0 = unpack(lo), a1 = unpack(hi);
    const unsigned a2 = unpack(lo >> 16), a3 = unpack(hi >> 16);
    if constexpr (Q < 2) {
        mma(d[0], a0, a1, a2, a3, word<2 * Q>(b0), word<2 * Q + 1>(b0));
        if constexpr (T == 16)
            mma(d[1], a0, a1, a2, a3, word<2 * Q>(b2), word<2 * Q + 1>(b2));
    } else {
        mma(d[0], a0, a1, a2, a3, word<2 * (Q - 2)>(b1), word<2 * (Q - 2) + 1>(b1));
        if constexpr (T == 16)
            mma(d[1], a0, a1, a2, a3, word<2 * (Q - 2)>(b3), word<2 * (Q - 2) + 1>(b3));
    }
}

template<int Units>
__device__ __forceinline__ void prefetch(WeightUnit (&batch)[Units],
                                        const uint8_t* w, int k) {
#pragma unroll
    for (int u = 0; u < Units; ++u) {
        batch[u].low = load_weight(w + u * 64);
        batch[u].high = load_weight(w + u * 64 + 8LL * k);
    }
}

template<int T, int Units>
__device__ __forceinline__ void consume_batch(const WeightUnit (&batch)[Units],
                                              const __nv_bfloat16* x, int g, int m,
                                              int ldx, float (&d)[T / 8][4]) {
#pragma unroll
    for (int u = 0; u < Units; ++u) {
        uint4 b0{}, b1{}, b2{}, b3{};
        if (g < m) {
            b0 = load_x(x + u * 64 + static_cast<int64_t>(g) * ldx);
            b1 = load_x(x + u * 64 + static_cast<int64_t>(g) * ldx + 8);
        }
        if constexpr (T == 16) {
            if (g + 8 < m) {
                b2 = load_x(x + u * 64 + static_cast<int64_t>(g + 8) * ldx);
                b3 = load_x(x + u * 64 + static_cast<int64_t>(g + 8) * ldx + 8);
            }
        }
        consume<0, T>(batch[u], b0, b1, b2, b3, d);
        consume<1, T>(batch[u], b0, b1, b2, b3, d);
        consume<2, T>(batch[u], b0, b1, b2, b3, d);
        consume<3, T>(batch[u], b0, b1, b2, b3, d);
    }
}

__device__ __forceinline__ float load_partial(const float* ptr) {
    float result;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(result) : "l"(ptr) : "memory");
    return result;
}

enum Epilogue { Linear, HcDown, HcUp };

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

template<Epilogue E>
__device__ __forceinline__ void store_output(
    float value, const float* scale, __nv_bfloat16* y, int ldy, int token, int row,
    const __nv_bfloat16* normalized, __nv_bfloat16* injection) {
    value *= scale[row];
    if constexpr (E == HcUp) {
        // FP8 rows are packed as [hidden, stream], so each four-lane group
        // owns one mixed output. Keep the gate and the sum in FP32.
        const int hidden = row / 4, stream = row % 4;
        const float weighted = sigmoid(value) *
            __bfloat162float(normalized[token * 8192 + stream * 2048 + hidden]);
        const unsigned mask = 0xfu << (threadIdx.x % 32 & ~3);
        const float s1 = __shfl_sync(mask, weighted, 1, 4);
        const float s2 = __shfl_sync(mask, weighted, 2, 4);
        const float s3 = __shfl_sync(mask, weighted, 3, 4);
        if (stream == 0)
            y[token * ldy + hidden] = __float2bfloat16_rn((weighted + s1 + s2 + s3) * 0.25f);
    } else if constexpr (E == HcDown) {
        if (row < 256) {
            value *= 0.25f;
            y[token * ldy + row] = __float2bfloat16_rn(value * sigmoid(value));
        } else if (row < 260) {
            injection[token * 4 + row - 256] = __float2bfloat16_rn(value);
        }
    } else {
        y[static_cast<int64_t>(token) * ldy + row] = __float2bfloat16_rn(value);
    }
}

template<int KW, int T, Epilogue E = Linear, int FixedSplits = 0>
__device__ __forceinline__ void skinny(
    const uint8_t* w, const float* scale, const __nv_bfloat16* x, __nv_bfloat16* y,
    float* ws, unsigned* counters, int n, int k, int m, int ldx, int ldy, int runtime_splits,
    const __nv_bfloat16* normalized = nullptr, __nv_bfloat16* injection = nullptr) {
    constexpr int Tiles = 4 / KW;
    const int splits = FixedSplits ? FixedSplits : runtime_splits;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, c = lane % 4, split = blockIdx.y;
    const int first_tile = blockIdx.x * Tiles;
    const int row = 16 * (first_tile + warp / KW) + g;
    const int warp_k = k / splits / KW;
    const int start = (split * KW + warp % KW) * warp_k + c * 16;
    const uint8_t* weight = w + static_cast<int64_t>(row) * k + start;
    x += start;
    float acc[T / 8][4]{};

    if (warp_k < 256) {
        if (warp_k == 64) {
            WeightUnit batch[1];
            prefetch(batch, weight, k);
            consume_batch<T>(batch, x, g, m, ldx, acc);
        } else {
            WeightUnit batch[2];
            prefetch(batch, weight, k);
            consume_batch<T>(batch, x, g, m, ldx, acc);
        }
    } else {
        WeightUnit first[4], second[4];
        prefetch(first, weight, k);
        int offset = 0;
        // Both batches are issued before consuming the first. Alternate buffers
        // with fixed indices so ptxas can keep their contents in registers.
        for (; offset + 256 < warp_k; offset += 512) {
            prefetch(second, weight + offset + 256, k);
            consume_batch<T>(first, x + offset, g, m, ldx, acc);
            if (offset + 512 < warp_k)
                prefetch(first, weight + offset + 512, k);
            consume_batch<T>(second, x + offset + 256, g, m, ldx, acc);
        }
        if (offset < warp_k)
            consume_batch<T>(first, x + offset, g, m, ldx, acc);
    }

    // MMA stores use tokens 2*c and 2*c+1. A stride of 20 puts each
    // c value's eight row lanes in a different eight-bank range.
    __shared__ float tile[4][T][20];
    __shared__ bool last[Tiles];
#pragma unroll
    for (int t = 0; t < T / 8; ++t) {
        tile[warp][8 * t + 2 * c][g] = acc[t][0];
        tile[warp][8 * t + 2 * c + 1][g] = acc[t][1];
        tile[warp][8 * t + 2 * c][g + 8] = acc[t][2];
        tile[warp][8 * t + 2 * c + 1][g + 8] = acc[t][3];
    }
    if constexpr (KW == 4) __syncthreads();
    else __syncwarp();

    // Use contiguous rows for stores. KW1 assigns one tile to each warp.
    const int store_tile = KW == 1 ? warp : 0;
    const int item = KW == 1 ? lane : threadIdx.x;
    const int step = KW == 1 ? 32 : 128;
    const int output_row = 16 * (first_tile + store_tile) + item % 16;
    for (int i = item; i < 16 * m; i += step) {
        const int token = i / 16, r = i % 16;
        float value = tile[store_tile][token][r];
        if constexpr (KW == 4) {
#pragma unroll
            for (int j = 1; j < 4; ++j) value += tile[j][token][r];
        }
        if (splits == 1) {
            store_output<E>(value, scale, y, ldy, token, output_row, normalized, injection);
        } else {
            ws[(split * 16 + token) * static_cast<int64_t>(n) + output_row] = value;
        }
    }
    if (splits == 1) return;

    // Publish every writer's stores before incrementing the counter. The
    // acquire/release RMW chain also makes the prior CTAs visible to the winner.
    __threadfence();
    __syncthreads();
    if (item == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(counters + first_tile + store_tile) : "memory");
        last[store_tile] = old == static_cast<unsigned>(splits - 1);
    }
    __syncthreads();
    if (last[store_tile]) {
        __threadfence();
        for (int i = item; i < 16 * m; i += step) {
            const int token = i / 16;
            const float* partial = ws + token * static_cast<int64_t>(n) + output_row;
            float value = load_partial(partial);
            for (int s = 1; s < splits; ++s)
                value += load_partial(partial + s * 16LL * n);
            store_output<E>(value, scale, y, ldy, token, output_row, normalized, injection);
        }
    }
    __syncthreads();
    if (item == 0 && last[store_tile]) atomicExch(counters + first_tile + store_tile, 0u);
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}

}  // namespace

// One CTA per token and branch. Initialize this invocation's split-K counters
// here so separate graphs or streams can never race on a module-owned arena.
extern "C" __global__ void __launch_bounds__(128, 4) fi_k32_hc_norm(
    const __nv_bfloat16* residual, const __nv_bfloat16* block,
    const __nv_bfloat16* previous_injection, const __nv_bfloat16* shared,
    const __nv_bfloat16* gate, const __nv_bfloat16* norm,
    __nv_bfloat16* combined, __nv_bfloat16* normalized, unsigned* counters,
    int ldr, int ldb, int ldi, int lds, int norm_stride, int counter_count, float eps) {
    const int stream = blockIdx.x % 4, token = blockIdx.x / 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int branch = stream * 2048;
    if (blockIdx.x == 0 && threadIdx.x < counter_count)
        counters[threadIdx.x] = 0;

    const float inj = previous_injection ?
        2.0f * sigmoid(__bfloat162float(previous_injection[token * ldi + stream]) * 0.25f) : 1.0f;
    const float shared_gate = gate ? sigmoid(__bfloat162float(gate[token])) : 0.0f;

    __nv_bfloat16 values[16];
    float squares = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int h = i * 128 + threadIdx.x;
        float v = __bfloat162float(residual[token * ldr + branch + h]);
        if (block) {
            float b = __bfloat162float(block[token * ldb + h]);
            if (shared)
                b = fmaf(shared_gate, __bfloat162float(shared[token * lds + h]), b);
            v = fmaf(b, inj, v);
        }
        values[i] = __float2bfloat16_rn(v);
        if (block)
            combined[token * 8192 + branch + h] = values[i];
        v = __bfloat162float(values[i]);
        squares = fmaf(v, v, squares);
    }

    __shared__ float sums[4];
    __shared__ float inv_rms;
    squares = warp_sum(squares);
    if (lane == 0) sums[warp] = squares;
    __syncthreads();
    if (threadIdx.x == 0)
        inv_rms = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / 2048.0f + eps);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int h = i * 128 + threadIdx.x;
        const float v = __bfloat162float(values[i]) * inv_rms;
        const float w = __bfloat162float(norm[stream * norm_stride + h]);
        normalized[token * 8192 + branch + h] = __float2bfloat16_rn(fmaf(v, w, v));
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) fi_k32_hc_down(
    const uint8_t* w, const float* scale, const __nv_bfloat16* x,
    __nv_bfloat16* latent, __nv_bfloat16* injection, float* ws, unsigned* counters,
    int n, int m, int) {
    skinny<4, 8, HcDown, 8>(w, scale, x, latent, ws, counters,
                            n, 8192, m, 8192, 256, 8, nullptr, injection);
}

extern "C" __global__ void __launch_bounds__(128, 4) fi_k32_hc_up(
    const uint8_t* w, const float* scale, const __nv_bfloat16* latent,
    const __nv_bfloat16* normalized, __nv_bfloat16* mixed, int m) {
    skinny<4, 8, HcUp, 1>(w, scale, latent, mixed, nullptr, nullptr,
                          8192, 256, m, 256, 2048, 1, normalized);
}

#define FI_WQ_ENTRY(KW, T)                                                        \
extern "C" __global__ void __launch_bounds__(128, 4) fi_wq_e4m3_kw##KW##_t##T(    \
    const uint8_t* w, const float* scale, const __nv_bfloat16* x, __nv_bfloat16* y, \
    float* ws, unsigned* counters, int n, int k, int m, int ldx, int ldy, int s) {   \
    skinny<KW, T>(w, scale, x, y, ws, counters, n, k, m, ldx, ldy, s);              \
}

FI_WQ_ENTRY(4, 8)
FI_WQ_ENTRY(4, 16)
FI_WQ_ENTRY(1, 8)
FI_WQ_ENTRY(1, 16)

extern "C" __global__ void fi_wq_e4m3_probe(uint32_t* output) {
    const unsigned code = threadIdx.x + 128 * blockIdx.x;
    output[code] = unpack(static_cast<uint16_t>((code << 8) | (code ^ 0x5A)));
}
