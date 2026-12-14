// Lossless 12-bit ("c12") weight-major MoE expert kernels for the strict-BF16 Qwen4 engine.
// Targets: sm_80 (A100) and sm_120a (RTX PRO 6000). FP32 accumulation, fixed FMA order (__fmaf_rn), no float atomics.
//
// Row-major expert c12 planes (NOT mma fragment order):
//   gate_up: [E][2*I][H] (I=512, H=2048) -> mant uint8[E][2*I][H], expn uint8[E][2*I][H/2]
//   down   : [E][H][I]   (H=2048, I=512) -> mant uint8[E][H][I],   expn uint8[E][H][I/2]
// Each weight = 1 mantissa byte (sign<<7 | mant7) + 4-bit exponent offset (e - e0[expert]) in 0..14 (15 = escape).
// Escapes are stored per expert row-block (tile_rows consecutive rows):
//   tile index = e * tiles_per_e + (row / tile_rows), where tiles_per_e = (rows + tile_rows - 1) / tile_rows
//   local index inside tile = (row % tile_rows) * K + col
// Each 16-byte BF16 load of 8 consecutive weights becomes an 8-byte mantissa load + 4-byte exponent load, decoded to
// the exact BF16 bits in registers, followed by the identical FMA order, warp_sum, and rounding points as
// moe_gate_up_impl / moe_down_impl in fi_kernels.cu.
#include <cuda_bf16.h>
#include <stdint.h>

#define WARP 32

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

// Decode 8 consecutive row-major c12 weights (8 mantissa bytes + 8 exponent nibbles) into exact FP32-widened BF16.
// Fast path executes branchless bit-packing; escape list is searched ONLY when a nibble equals 15.
__device__ __forceinline__ void c12_decode_8(uint2 mv, uint32_t ev, int e0, int local_base,
                                             const uint32_t* __restrict__ eidx, const uint16_t* __restrict__ eval,
                                             int ne, float* f) {
    const uint32_t mw[2] = {mv.x, mv.y};
    // SWAR check: bit 4*i of has15 is 1 iff nibble i of ev is 0xf (15).
    const uint32_t t0 = ev & (ev >> 1);
    const uint32_t has15 = t0 & (t0 >> 2) & 0x11111111u;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t m = (mw[i >> 2] >> (8 * (i & 3))) & 0xffu;
        const uint32_t e = (ev >> (4 * i)) & 0xfu;
        const uint32_t fbits = ((m & 0x80u) << 24) | ((uint32_t)(e0 + (int)e) << 23) | ((m & 0x7fu) << 16);
        f[i] = __uint_as_float(fbits);
    }
    if (has15 != 0u) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if ((has15 >> (4 * i)) & 1u) {
                uint32_t v = 0;
                const uint32_t target = (uint32_t)(local_base + i);
                for (int q = 0; q < ne; q++) {
                    if (__ldg(eidx + q) == target) {
                        v = __ldg(eval + q);
                        break;
                    }
                }
                f[i] = __uint_as_float(v << 16);
            }
        }
    }
}

// Weight-major MoE gate_up + SwiGLU from c12 planes.
// Bitwise identical to moe_gate_up_impl in fi_kernels.cu.
template <int M>
__device__ void moe_gate_up_c12_impl(const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn,
                                     const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
                                     const uint16_t* __restrict__ esc_val, const int* __restrict__ e0_arr,
                                     int tile_rows, const __nv_bfloat16* __restrict__ x,
                                     const int* __restrict__ uexp, const uint32_t* __restrict__ umask,
                                     __nv_bfloat16* __restrict__ h, int H, int I) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < M * H; i += blockDim.x) xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int u = blockIdx.x, e = uexp[u];
    const uint32_t mask = umask[u];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int j0 = (blockIdx.y * (blockDim.x / WARP) + warp) * 2;
    const int e0 = __ldg(e0_arr + e);
    const int tiles_per_e = (2 * I + tile_rows - 1) / tile_rows;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
        const int j = j0 + jj;
        if (j >= I) break;
        const size_t g_row_off = ((size_t)e * (2 * I) + j) * H;
        const size_t u_row_off = ((size_t)e * (2 * I) + (I + j)) * H;
        uint2 gmv[8], umv[8];
        uint32_t gev[8], uev[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
            const int k = lane * 8 + c * 256;
            const size_t go = g_row_off + k;
            const size_t uo = u_row_off + k;
            gmv[c] = ldg_stream_u64(reinterpret_cast<const uint2*>(mant + go));
            gev[c] = ldg_stream_u32(reinterpret_cast<const uint32_t*>(expn + (go >> 1)));
            umv[c] = ldg_stream_u64(reinterpret_cast<const uint2*>(mant + uo));
            uev[c] = ldg_stream_u32(reinterpret_cast<const uint32_t*>(expn + (uo >> 1)));
        }
        const int tg = e * tiles_per_e + j / tile_rows;
        const int tu = e * tiles_per_e + (I + j) / tile_rows;
        const int g_eb = __ldg(esc_off + tg), g_ne = __ldg(esc_off + tg + 1) - g_eb;
        const int u_eb = __ldg(esc_off + tu), u_ne = __ldg(esc_off + tu + 1) - u_eb;
        const uint32_t* g_eidx = esc_idx + g_eb;
        const uint16_t* g_eval = esc_val + g_eb;
        const uint32_t* u_eidx = esc_idx + u_eb;
        const uint16_t* u_eval = esc_val + u_eb;
        const int g_local_row = (j % tile_rows) * H;
        const int u_local_row = ((I + j) % tile_rows) * H;
        float ag[M], au[M];
#pragma unroll
        for (int m = 0; m < M; m++) { ag[m] = 0.f; au[m] = 0.f; }
#pragma unroll
        for (int c = 0; c < 8; c++) {
            const int k = lane * 8 + c * 256;
            float gf[8], uf[8];
            c12_decode_8(gmv[c], gev[c], e0, g_local_row + k, g_eidx, g_eval, g_ne, gf);
            c12_decode_8(umv[c], uev[c], e0, u_local_row + k, u_eidx, u_eval, u_ne, uf);
#pragma unroll
            for (int m = 0; m < M; m++) {
                if (!(mask >> m & 1)) continue;
                const float* xr = &xs[m * H + k];
#pragma unroll
                for (int t = 0; t < 8; t++) {
                    ag[m] = __fmaf_rn(gf[t], xr[t], ag[m]);
                    au[m] = __fmaf_rn(uf[t], xr[t], au[m]);
                }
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

// Weight-major MoE down projection from c12 planes.
// Bitwise identical to moe_down_impl in fi_kernels.cu.
template <int M>
__device__ void moe_down_c12_impl(const uint8_t* __restrict__ mant, const uint8_t* __restrict__ expn,
                                  const int* __restrict__ esc_off, const uint32_t* __restrict__ esc_idx,
                                  const uint16_t* __restrict__ esc_val, const int* __restrict__ e0_arr,
                                  int tile_rows, const __nv_bfloat16* __restrict__ h,
                                  const int* __restrict__ uexp, const uint32_t* __restrict__ umask,
                                  const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                                  float* __restrict__ part, int H, int I, int TOPK) {
    const int u = blockIdx.x, e = uexp[u];
    const uint32_t mask = umask[u];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int o0 = (blockIdx.y * (blockDim.x / WARP) + warp) * 4;
    // I = 512 -> one row is 2 x (32 lanes x 8 weights)
    float hf[M][16];
#pragma unroll
    for (int m = 0; m < M; m++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint4 v = (mask >> m & 1) ? *reinterpret_cast<const uint4*>(h + ((size_t)u * M + m) * I + lane * 8 + c * 256)
                                      : make_uint4(0, 0, 0, 0);
            bf16x8_to_f32(v, &hf[m][c * 8]);
        }
    uint2 mv[4][2];
    uint32_t ev[4][2];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int row = o0 + r;
        const size_t row_off = ((size_t)e * H + row) * I;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int k = lane * 8 + c * 256;
            if (row < H) {
                const size_t off = row_off + k;
                mv[r][c] = ldg_stream_u64(reinterpret_cast<const uint2*>(mant + off));
                ev[r][c] = ldg_stream_u32(reinterpret_cast<const uint32_t*>(expn + (off >> 1)));
            } else {
                mv[r][c] = make_uint2(0, 0);
                ev[r][c] = 0;
            }
        }
    }
    const int e0 = __ldg(e0_arr + e);
    const int tiles_per_e = (H + tile_rows - 1) / tile_rows;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int row = o0 + r;
        if (row >= H) break;
        const int td = e * tiles_per_e + row / tile_rows;
        const int eb = __ldg(esc_off + td), ne = __ldg(esc_off + td + 1) - eb;
        const uint32_t* eidx = esc_idx + eb;
        const uint16_t* eval = esc_val + eb;
        const int local_row = (row % tile_rows) * I;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float wf[8];
            c12_decode_8(mv[r][c], ev[r][c], e0, local_row + lane * 8 + c * 256, eidx, eval, ne, wf);
#pragma unroll
            for (int m = 0; m < M; m++)
#pragma unroll
                for (int t = 0; t < 8; t++) acc[m] = __fmaf_rn(wf[t], hf[m][c * 8 + t], acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            if (!(mask >> m & 1)) continue;
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                int slot = 0;
                for (int t = 0; t < TOPK; t++) if (topk_ids[m * TOPK + t] == e) slot = t;
                part[((size_t)m * TOPK + slot) * H + row] = bf16_round(topk_w[m * TOPK + slot] * s);
            }
        }
    }
}

#define MOE_C12_DYN_ENTRY(MM)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) moe_gate_up_c12_dyn_m##MM(                                       \
        const uint8_t* mant, const uint8_t* expn, const int* esc_off, const uint32_t* esc_idx,                         \
        const uint16_t* esc_val, const int* e0_arr, int tile_rows, const __nv_bfloat16* x, const int* uexp,            \
        const uint32_t* umask, const int* nu, __nv_bfloat16* h, int H, int I) {                                        \
        if ((int)blockIdx.x >= *nu) return;                                                                            \
        moe_gate_up_c12_impl<MM>(mant, expn, esc_off, esc_idx, esc_val, e0_arr, tile_rows, x, uexp, umask, h, H, I);   \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) moe_down_c12_dyn_m##MM(                                          \
        const uint8_t* mant, const uint8_t* expn, const int* esc_off, const uint32_t* esc_idx,                         \
        const uint16_t* esc_val, const int* e0_arr, int tile_rows, const __nv_bfloat16* h, const int* uexp,            \
        const uint32_t* umask, const int* nu, const int* ids, const float* w, float* part, int H, int I, int TOPK) {   \
        if ((int)blockIdx.x >= *nu) return;                                                                            \
        moe_down_c12_impl<MM>(mant, expn, esc_off, esc_idx, esc_val, e0_arr, tile_rows, h, uexp, umask, ids, w, part,  \
                              H, I, TOPK);                                                                             \
    }

MOE_C12_DYN_ENTRY(1)
MOE_C12_DYN_ENTRY(2)
MOE_C12_DYN_ENTRY(3)
MOE_C12_DYN_ENTRY(4)
MOE_C12_DYN_ENTRY(5)
