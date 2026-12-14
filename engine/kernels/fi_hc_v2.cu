// Decode HC for Qwen4-35B-A3B, M=1..8, sm_80 and sm_120[a]. Build with the
// same default FP math flags as fi_kernels.cu (nvcc -O3, no --use_fast_math).
//
// Two launches per steady-state HC: (1) previous HC's combine + this HC's
// RMS, down, inject and SiLU; (2) up + stream mix. The sublayer produces B
// after the mix, so its combine runs at the start of the following HC.
// At entry, pass nullptr for B, previous_inj and combined. At a consumer
// such as PLE that needs the residual early, use the existing hc_combine.
// The final mixer can pass nullptr for Wi and inj.
//
// All buffers, including previous_inj and inj, must be disjoint. Projection
// weights are contiguous BF16 with 16-byte alignment. Use independent scratch
// for concurrent invocations. Zero arrivals[8] once before first use; the
// last CTA of each group resets it inside the kernel, including under replay.
#include <cuda/atomic>
#include <cuda_bf16.h>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxRows = 8;
constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 256;
constexpr int kSlice = 256;
constexpr int kSlices = kWidth / kSlice;
constexpr int kDownGroups = 8;
constexpr int kDownRows = kRank / kDownGroups;
constexpr int kPartialStride = kDownRows + kStreams;

__device__ __forceinline__ uint4 load_weight(const __nv_bfloat16* ptr) {
    uint4 packed;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(packed.x), "=r"(packed.y), "=r"(packed.z), "=r"(packed.w) : "l"(ptr));
    return packed;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float dot_slice(uint4 w, const float4& a, const float4& b) {
    float sum = __fmaf_rn(__uint_as_float(w.x << 16), a.x, 0.f);
    sum = __fmaf_rn(__uint_as_float(w.x & 0xffff0000u), a.y, sum);
    sum = __fmaf_rn(__uint_as_float(w.y << 16), a.z, sum);
    sum = __fmaf_rn(__uint_as_float(w.y & 0xffff0000u), a.w, sum);
    sum = __fmaf_rn(__uint_as_float(w.z << 16), b.x, sum);
    sum = __fmaf_rn(__uint_as_float(w.z & 0xffff0000u), b.y, sum);
    sum = __fmaf_rn(__uint_as_float(w.w << 16), b.z, sum);
    sum = __fmaf_rn(__uint_as_float(w.w & 0xffff0000u), b.w, sum);
    return warp_sum(sum);
}

__device__ __forceinline__ __nv_bfloat16 combine(__nv_bfloat16 residual, float block_out, float gate) {
    // The legacy combine contracts the multiply-add with the default nvcc flags.
    return __float2bfloat16_rn(__fmaf_rn(block_out, gate, __bfloat162float(residual)));
}

}  // namespace

// grid=(32,8), block=(256,). partial is float[8][32][M][36], u is float[M][256].
// R, combined and Xn are BF16[M][8192], B is FP32[M][2048]. The two injection
// buffers are BF16[M][4]. combined may also be null when only Xn is needed.
extern "C" __global__ void __launch_bounds__(kThreads) hc_combine_norm_down_v2(
    const __nv_bfloat16* __restrict__ R, const float* __restrict__ B,
    const __nv_bfloat16* __restrict__ previous_inj, const __nv_bfloat16* __restrict__ wn,
    const __nv_bfloat16* __restrict__ Wd, const __nv_bfloat16* __restrict__ Wi,
    __nv_bfloat16* __restrict__ combined, __nv_bfloat16* __restrict__ Xn,
    float* __restrict__ partial, unsigned int* __restrict__ arrivals, float* __restrict__ u,
    __nv_bfloat16* __restrict__ inj, int M) {
    const int slice = blockIdx.x;
    const int group = blockIdx.y;
    const int k0 = slice * kSlice;
    const int stream = k0 / kHidden;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int rows = kDownRows + (group == kDownGroups - 1 && Wi != nullptr ? kStreams : 0);
    __shared__ float rms[kMaxRows], gates[kMaxRows];
    __shared__ __align__(16) float normalized[kMaxRows][kSlice];
    __shared__ bool last;

    // Keep one legacy lane-strided FMA chain per lane. Each warp owns one
    // token row. Compute the pending combine's gate once per row and stream.
    if (warp < M) {
        const auto* residual = R + warp * kWidth + stream * kHidden;
        float sum = 0.f;
        if (B != nullptr) {
            const float* block_out = B + warp * kHidden;
            float gate = 0.f;
            if (lane == 0) {
                gate = 2.f / (1.f + expf(-__bfloat162float(previous_inj[warp * kStreams + stream]) / kStreams));
                gates[warp] = gate;
            }
            gate = __shfl_sync(0xffffffffu, gate, 0);
#pragma unroll 8
            for (int chunk = 0; chunk < kHidden / kWarp; ++chunk) {
                const int i = lane + chunk * kWarp;
                float v = __bfloat162float(combine(residual[i], block_out[i], gate));
                sum = __fmaf_rn(v, v, sum);
            }
        } else {
#pragma unroll 8
            for (int chunk = 0; chunk < kHidden / kWarp; ++chunk) {
                const int i = lane + chunk * kWarp;
                float v = __bfloat162float(residual[i]);
                sum = __fmaf_rn(v, v, sum);
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) rms[warp] = rsqrtf(sum / kHidden + 1e-6f);
    }
    __syncthreads();

    const int k = k0 + threadIdx.x;
    const float norm_weight = __bfloat162float(wn[k]);
    for (int m = 0; m < M; ++m) {
        const int index = m * kWidth + k;
        __nv_bfloat16 residual = R[index];
        if (B != nullptr) {
            residual = combine(residual, B[m * kHidden + k % kHidden], gates[m]);
            if (group == 0 && combined != nullptr) combined[index] = residual;
        }
        float vr = __bfloat162float(residual) * rms[m];
        float xn = round_bf16(vr + vr * norm_weight);
        normalized[m][threadIdx.x] = xn;
        if (group == 0) Xn[index] = __float2bfloat16_rn(xn);
    }
    __syncthreads();

    const int group_base = group * kSlices * M * kPartialStride;
    const int slice_base = group_base + slice * M * kPartialStride;
    for (int r = warp; r < rows; r += kWarps) {
        const auto* wrow = r < kDownRows ? Wd + (group * kDownRows + r) * kWidth
                                        : Wi + (r - kDownRows) * kWidth;
        const uint4 w = load_weight(wrow + k0 + lane * 8);
        for (int m = 0; m < M; ++m) {
            const auto* x = reinterpret_cast<const float4*>(normalized[m]) + lane * 2;
            float sum = dot_slice(w, x[0], x[1]);
            if (lane == 0) partial[slice_base + m * kPartialStride + r] = sum;
        }
    }

    // Publish all of this CTA's partials before signalling. The last arrival
    // acquires all earlier arrivals through the device-scope RMW chain. There
    // is no spinning, and no residency requirement on the other slice CTAs.
    __syncthreads();
    if (threadIdx.x == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> arrived(arrivals[group]);
        last = arrived.fetch_add(1, cuda::memory_order_acq_rel) == kSlices - 1;
        if (last) arrived.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (!last) return;

    for (int i = threadIdx.x; i < M * rows; i += kThreads) {
        const int m = i / rows;
        const int r = i % rows;
        const float* p = partial + group_base + m * kPartialStride + r;
        float sum = 0.f;
#pragma unroll 8
        for (int sl = 0; sl < kSlices; ++sl) sum += p[sl * M * kPartialStride];
        float low = round_bf16(sum);
        if (r < kDownRows) {
            float z = low / kStreams;
            u[m * kRank + group * kDownRows + r] = round_bf16(z / (1.f + expf(-z)));
        } else {
            inj[m * kStreams + r - kDownRows] = __float2bfloat16_rn(low);
        }
    }
}

// grid=(256,), block=(256,). Every CTA stages u once and every warp owns one
// output column. The four up rows reuse the same u, and the Wu loads are
// shared across M. Keep the legacy mix expression and its FP contraction.
extern "C" __global__ void __launch_bounds__(kThreads) hc_up_mix_v2(
    const float* __restrict__ u, const __nv_bfloat16* __restrict__ Wu,
    const __nv_bfloat16* __restrict__ Xn, __nv_bfloat16* __restrict__ y, int M) {
    __shared__ float4 up_input[kMaxRows * kRank / 4];
    const auto* u4 = reinterpret_cast<const float4*>(u);
    for (int i = threadIdx.x; i < M * kRank / 4; i += kThreads) up_input[i] = u4[i];
    __syncthreads();

    const int d = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    uint4 w[kStreams];
#pragma unroll
    for (int q = 0; q < kStreams; ++q) {
        w[q] = load_weight(Wu + (q * kHidden + d) * kRank + lane * 8);
    }
    for (int m = 0; m < M; ++m) {
        const float4 a = up_input[m * kRank / 4 + lane * 2];
        const float4 b = up_input[m * kRank / 4 + lane * 2 + 1];
        float sq[kStreams];
#pragma unroll
        for (int q = 0; q < kStreams; ++q) {
            float g = dot_slice(w[q], a, b);
            sq[q] = (1.f / (1.f + expf(-g))) * __bfloat162float(Xn[m * kWidth + q * kHidden + d]);
        }
        if (lane == 0) y[m * kHidden + d] = __float2bfloat16_rn((((sq[0] + sq[1]) + sq[2]) + sq[3]) / kStreams);
    }
}
