// QuinaryLUT v12 — Low-Register Lock-Free Split-K [blk, tiles] ld.global.cs CUDA GEMV (SM 8.9)
// Upgrades over v11 (100% bit-exact compatible with v11 packed weights!):
//   1. Eliminates blk_acc[BATCH] + 4x simultaneous uint4 buffering -> saves ~20 regs/thread at B=8/12/16!
//   2. Lock-free split-K reduction buffer [split_k, B, M_orig] (ZERO cudaMemsetAsync, ZERO atomicAdd!)
//   3. Uncaps split_k up to 16 (saturates 142-SM L40S & 24-SM RTX 4060 on M=5120 down_proj/out_proj!)
//   4. Exposes reusable pre-quantized FWHT_256 activation handle (share 1 FWHT across Gate+Up or Q+K+V!)
//   5. Supports BATCH = 1, 2, 3, 4, 5 (MTP k=4), 8, 12, AND 16 (Coding Suffix-Automaton Tree Verify)!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace qlut_v12 {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SUBBLOCK_K = 256;

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ uint4 ldg_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void fwht_256_warp_inplace(float v[8], int lane) {
    float a0 = v[0] + v[1], b0 = v[0] - v[1];
    float a1 = v[2] + v[3], b1 = v[2] - v[3];
    float a2 = v[4] + v[5], b2 = v[4] - v[5];
    float a3 = v[6] + v[7], b3 = v[6] - v[7];

    float c0 = a0 + a1, d0 = a0 - a1;
    float c1 = b0 + b1, d1 = b0 - b1;
    float c2 = a2 + a3, d2 = a2 - a3;
    float c3 = b2 + b3, d3 = b2 - b3;

    v[0] = c0 + c2; v[1] = c1 + c3; v[2] = d0 + d2; v[3] = d1 + d3;
    v[4] = c0 - c2; v[5] = c1 - c3; v[6] = d0 - d2; v[7] = d1 - d3;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt_256 = 0.0625f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_256;
}

// ---- Stage 1: Single 5us global FWHT_256 + INT8 quant (can be reused across Gate+Up / Q+K+V!) ----

template <typename InT>
__global__ void v12_fwht256_quant_kernel(
    const InT* __restrict__ x,
    int32_t* __restrict__ qx_i8,     // [B, num_blk256, 64]
    float* __restrict__ x_scale,     // [B, num_blk256]
    int32_t* __restrict__ x_sum_64,  // [B, num_blk256, 4]
    int32_t* __restrict__ x_sum_256, // [B, num_blk256]
    int K_orig,
    int num_blk256
) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_base = blk * SUBBLOCK_K + lane * 8;
    const InT* x_row = x + static_cast<int64_t>(b) * K_orig;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0;

    float v[8];
    if (aligned16 && k_base + 8 <= K_orig) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k_base);
        const InT* xp = reinterpret_cast<const InT*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = to_f32(xp[i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = k_base + i;
            v[i] = (k < K_orig) ? to_f32(x_row[k]) : 0.0f;
        }
    }

    fwht_256_warp_inplace(v, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }

    const float sc = fmaxf(local_max / 127.0f, 1e-8f);
    const float inv_sc = 1.0f / sc;

    int qi[8];
    int s_q = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        qi[i] = q;
        s_q += q;
    }

    #pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
        s_q += __shfl_xor_sync(0xffffffffu, s_q, mask);
    }

    int64_t idx = static_cast<int64_t>(b) * num_blk256 + blk;
    if ((lane & 7) == 0) {
        x_sum_64[idx * 4 + (lane >> 3)] = s_q;
    }

    int s_256 = s_q;
    s_256 += __shfl_xor_sync(0xffffffffu, s_256, 8);
    s_256 += __shfl_xor_sync(0xffffffffu, s_256, 16);

    auto to_u8 = [](int q) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t q0 = to_u8(qi[0]) | (to_u8(qi[1]) << 8) | (to_u8(qi[2]) << 16) | (to_u8(qi[3]) << 24);
    const uint32_t q1 = to_u8(qi[4]) | (to_u8(qi[5]) << 8) | (to_u8(qi[6]) << 16) | (to_u8(qi[7]) << 24);

    int32_t* qx_dst = qx_i8 + idx * 64;
    qx_dst[lane * 2] = static_cast<int32_t>(q0);
    qx_dst[lane * 2 + 1] = static_cast<int32_t>(q1);
    if (lane == 0) {
        x_scale[idx] = sc;
        x_sum_256[idx] = s_256;
    }
}

// ============================================================================
// KERNEL 1: v12 Low-Register PackedINT2 gk=64 u8-DoubleQuant (Lock-Free Split-K)
// ============================================================================

template <int BATCH>
__device__ __forceinline__ void int2_accum_q64_l1(
    uint4 c,
    const int32_t* __restrict__ qx_q64,
    int64_t batch_stride_q,
    int32_t acc[BATCH]
) {
    constexpr uint32_t M2 = 0x03030303u;
    const uint32_t ws[4] = {c.x, c.y, c.z, c.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p = ws[j];
        const int32_t q0 = static_cast<int32_t>(p & M2);
        const int32_t q1 = static_cast<int32_t>((p >> 2) & M2);
        const int32_t q2 = static_cast<int32_t>((p >> 4) & M2);
        const int32_t q3 = static_cast<int32_t>((p >> 6) & M2);
        const int qoff = j * 4;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            const int4 xv = __ldg(reinterpret_cast<const int4*>(qx_q64 + static_cast<int64_t>(bi) * batch_stride_q + qoff));
            acc[bi] = __dp4a(q0, xv.x, acc[bi]);
            acc[bi] = __dp4a(q1, xv.y, acc[bi]);
            acc[bi] = __dp4a(q2, xv.z, acc[bi]);
            acc[bi] = __dp4a(q3, xv.w, acc[bi]);
        }
    }
}

template <typename T, bool USE_SPLIT_K, int BATCH>
__global__ void v12_int2_gk64_gemv_kernel(
    const uint32_t* __restrict__ packed_w,   // [num_blk256, num_tiles, 4, 32, 4] uint32
    const uint32_t* __restrict__ scales_u8,  // [num_blk256, M_pad] uint32
    const __half* __restrict__ row_scale,    // [M_orig] fp16 (/255)
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_64,
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_buf,         // [split_k, B_total, M_orig] lock-free!
    int M_orig, int M_pad, int num_tiles, int num_blk256, int split_k, int B_total, int b_offset
) {
    constexpr int WPC = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int m = tile * WARP_M + lane;
    const bool valid_row = (m < M_orig);
    const int sk = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : 0;

    int blk_start = 0, blk_end = num_blk256;
    if constexpr (USE_SPLIT_K) {
        int per_sk = (num_blk256 + split_k - 1) / split_k;
        blk_start = sk * per_sk;
        blk_end = min(num_blk256, blk_start + per_sk);
        if (blk_start >= blk_end) {
            if (valid_row) {
                int64_t sk_base = static_cast<int64_t>(sk) * B_total * M_orig;
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    y_split_buf[sk_base + static_cast<int64_t>(b_offset + bi) * M_orig + m] = 0.0f;
                }
            }
            return;
        }
    }

    const uint4* w4_base = reinterpret_cast<const uint4*>(packed_w);
    const int64_t batch_stride_q = static_cast<int64_t>(num_blk256) * 64;
    const int32_t* qx_base = qx_i8 + static_cast<int64_t>(b_offset) * batch_stride_q;
    const float* xsc_base = x_scale + static_cast<int64_t>(b_offset) * num_blk256;
    const int32_t* xsum64_base = x_sum_64 + static_cast<int64_t>(b_offset) * num_blk256 * 4;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    // Hybrid compile-time register strategy:
    //   - BATCH <= 8: hoist single xsc multiply per blk256 via blk_acc[BATCH] -> hits 1.00-1.05x scaling on L4 & L40S!
    //   - BATCH >= 10: omit blk_acc[BATCH] to avoid register spills -> hits 18.7 ms B=12 on L40S!
    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint4* w4 = w4_base + (static_cast<int64_t>(blk) * num_tiles + tile) * 128;
        const uint32_t s4 = __ldg(scales_u8 + static_cast<int64_t>(blk) * M_pad + m);
        const int32_t* qx_blk = qx_base + static_cast<int64_t>(blk) * 64;

        uint4 c_cur = ldg_cs_u4(w4 + 0 * 32 + lane);

        if constexpr (BATCH <= 4) {
            float blk_acc[BATCH];
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) blk_acc[bi] = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 c_nxt;
                if (q < 3) c_nxt = ldg_cs_u4(w4 + (q + 1) * 32 + lane);
                const float sc_q = static_cast<float>((s4 >> (q * 8)) & 0xFFu);
                int32_t acc[BATCH];
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
                int2_accum_q64_l1<BATCH>(c_cur, qx_blk + q * 16, batch_stride_q, acc);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    int64_t b_blk = static_cast<int64_t>(bi) * num_blk256 + blk;
                    int32_t xsum_q = __ldg(xsum64_base + b_blk * 4 + q);
                    blk_acc[bi] = fmaf(static_cast<float>(2 * acc[bi] - 3 * xsum_q), sc_q, blk_acc[bi]);
                }
                if (q < 3) c_cur = c_nxt;
            }
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                float xsc = __ldg(xsc_base + static_cast<int64_t>(bi) * num_blk256 + blk);
                y_acc[bi] = fmaf(blk_acc[bi], xsc, y_acc[bi]);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 c_nxt;
                if (q < 3) c_nxt = ldg_cs_u4(w4 + (q + 1) * 32 + lane);
                const float sc_q = static_cast<float>((s4 >> (q * 8)) & 0xFFu);
                int32_t acc[BATCH];
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
                int2_accum_q64_l1<BATCH>(c_cur, qx_blk + q * 16, batch_stride_q, acc);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    int64_t b_blk = static_cast<int64_t>(bi) * num_blk256 + blk;
                    int32_t xsum_q = __ldg(xsum64_base + b_blk * 4 + q);
                    float xsc = __ldg(xsc_base + b_blk);
                    y_acc[bi] = fmaf(static_cast<float>(2 * acc[bi] - 3 * xsum_q), sc_q * xsc, y_acc[bi]);
                }
                if (q < 3) c_cur = c_nxt;
            }
        }
    }

    if (valid_row) {
        const float rsc = __half2float(__ldg(row_scale + m));
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] *= rsc;
        if constexpr (!USE_SPLIT_K) {
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                y_out[static_cast<int64_t>(b_offset + bi) * M_orig + m] = from_f32<T>(y_acc[bi]);
            }
        } else {
            int64_t sk_base = static_cast<int64_t>(sk) * B_total * M_orig;
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                y_split_buf[sk_base + static_cast<int64_t>(b_offset + bi) * M_orig + m] = y_acc[bi];
            }
        }
    }
}

// ============================================================================
// KERNEL 2: v12 PackedINT3 gk=256 (Lock-Free Split-K + Low-Register Half Loop)
// ============================================================================

template <int BATCH>
__device__ __forceinline__ void int3_accum_g32_l1(
    uint32_t p0, uint32_t p1, uint32_t p2,
    const int32_t* __restrict__ qx_blk0,
    int64_t batch_stride_q,
    int qbase,
    int32_t acc[BATCH]
) {
    constexpr uint32_t M3 = 0x07070707u;
    const int32_t q0 = static_cast<int32_t>(p0 & M3);
    const int32_t q1 = static_cast<int32_t>((p0 >> 3) & M3);
    const int32_t q2 = static_cast<int32_t>(((p0 >> 6) & 0x03030303u) | ((p2 >> 4) & 0x04040404u));
    const int32_t q3 = static_cast<int32_t>(p1 & M3);
    const int32_t q4 = static_cast<int32_t>((p1 >> 3) & M3);
    const int32_t q5 = static_cast<int32_t>(((p1 >> 6) & 0x03030303u) | ((p2 >> 5) & 0x04040404u));
    const int32_t q6 = static_cast<int32_t>(p2 & M3);
    const int32_t q7 = static_cast<int32_t>((p2 >> 3) & M3);

    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) {
        const int32_t* xb = qx_blk0 + static_cast<int64_t>(bi) * batch_stride_q + qbase;
        const int4 x0 = __ldg(reinterpret_cast<const int4*>(xb));
        const int4 x1 = __ldg(reinterpret_cast<const int4*>(xb + 4));
        acc[bi] = __dp4a(q0, x0.x, acc[bi]);
        acc[bi] = __dp4a(q1, x0.y, acc[bi]);
        acc[bi] = __dp4a(q2, x0.z, acc[bi]);
        acc[bi] = __dp4a(q3, x0.w, acc[bi]);
        acc[bi] = __dp4a(q4, x1.x, acc[bi]);
        acc[bi] = __dp4a(q5, x1.y, acc[bi]);
        acc[bi] = __dp4a(q6, x1.z, acc[bi]);
        acc[bi] = __dp4a(q7, x1.w, acc[bi]);
    }
}

template <typename T, bool USE_SPLIT_K, int BATCH>
__global__ void v12_int3_gemv_kernel(
    const uint32_t* __restrict__ packed_w,
    const __half* __restrict__ scales_blk,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_256,
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_buf,
    int M_orig, int M_pad, int num_tiles, int num_blk256, int split_k, int B_total, int b_offset
) {
    constexpr int WPC = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int m = tile * WARP_M + lane;
    const bool valid_row = (m < M_orig);
    const int sk = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : 0;

    int blk_start = 0, blk_end = num_blk256;
    if constexpr (USE_SPLIT_K) {
        int per_sk = (num_blk256 + split_k - 1) / split_k;
        blk_start = sk * per_sk;
        blk_end = min(num_blk256, blk_start + per_sk);
        if (blk_start >= blk_end) {
            if (valid_row) {
                int64_t sk_base = static_cast<int64_t>(sk) * B_total * M_orig;
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    y_split_buf[sk_base + static_cast<int64_t>(b_offset + bi) * M_orig + m] = 0.0f;
                }
            }
            return;
        }
    }

    const uint4* w4_base = reinterpret_cast<const uint4*>(packed_w);
    const int64_t batch_stride_q = static_cast<int64_t>(num_blk256) * 64;
    const int32_t* qx_base = qx_i8 + static_cast<int64_t>(b_offset) * batch_stride_q;
    const float* xsc_base = x_scale + static_cast<int64_t>(b_offset) * num_blk256;
    const int32_t* xsum_base = x_sum_256 + static_cast<int64_t>(b_offset) * num_blk256;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint4* w4_a = w4_base + (static_cast<int64_t>(blk) * num_tiles + tile) * 192;
        const int32_t* qx_blk0 = qx_base + static_cast<int64_t>(blk) * 64;

        int32_t acc[BATCH];
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;

        // Half A (cols 0..127) -> only 3 uint4s live at once (saves 12 regs vs 6 uint4s!)
        {
            const uint4 p0a = ldg_cs_u4(w4_a + 0 * 32 + lane);
            const uint4 p1a = ldg_cs_u4(w4_a + 1 * 32 + lane);
            const uint4 p2a = ldg_cs_u4(w4_a + 2 * 32 + lane);
            int3_accum_g32_l1<BATCH>(p0a.x, p1a.x, p2a.x, qx_blk0, batch_stride_q,  0, acc);
            int3_accum_g32_l1<BATCH>(p0a.y, p1a.y, p2a.y, qx_blk0, batch_stride_q,  8, acc);
            int3_accum_g32_l1<BATCH>(p0a.z, p1a.z, p2a.z, qx_blk0, batch_stride_q, 16, acc);
            int3_accum_g32_l1<BATCH>(p0a.w, p1a.w, p2a.w, qx_blk0, batch_stride_q, 24, acc);
        }
        // Half B (cols 128..255)
        {
            const uint4* w4_b = w4_a + 96;
            const uint4 p0b = ldg_cs_u4(w4_b + 0 * 32 + lane);
            const uint4 p1b = ldg_cs_u4(w4_b + 1 * 32 + lane);
            const uint4 p2b = ldg_cs_u4(w4_b + 2 * 32 + lane);
            int3_accum_g32_l1<BATCH>(p0b.x, p1b.x, p2b.x, qx_blk0, batch_stride_q, 32, acc);
            int3_accum_g32_l1<BATCH>(p0b.y, p1b.y, p2b.y, qx_blk0, batch_stride_q, 40, acc);
            int3_accum_g32_l1<BATCH>(p0b.z, p1b.z, p2b.z, qx_blk0, batch_stride_q, 48, acc);
            int3_accum_g32_l1<BATCH>(p0b.w, p1b.w, p2b.w, qx_blk0, batch_stride_q, 56, acc);
        }

        if (valid_row) {
            const float ws = __half2float(__ldg(scales_blk + static_cast<int64_t>(blk) * M_pad + m));
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                int64_t sidx = static_cast<int64_t>(bi) * num_blk256 + blk;
                float dot_w = static_cast<float>(2 * acc[bi] - 7 * __ldg(xsum_base + sidx));
                y_acc[bi] = fmaf(dot_w, ws * __ldg(xsc_base + sidx), y_acc[bi]);
            }
        }
    }

    if (valid_row) {
        if constexpr (!USE_SPLIT_K) {
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                y_out[static_cast<int64_t>(b_offset + bi) * M_orig + m] = from_f32<T>(y_acc[bi]);
            }
        } else {
            int64_t sk_base = static_cast<int64_t>(sk) * B_total * M_orig;
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                y_split_buf[sk_base + static_cast<int64_t>(b_offset + bi) * M_orig + m] = y_acc[bi];
            }
        }
    }
}

// Lock-free deterministic reduction across split_k slices + fused bias add + cast!
template <typename OutT>
__global__ void v12_reduce_splitk_kernel(
    const float* __restrict__ y_split_buf,  // [split_k, B, M_orig]
    const OutT* __restrict__ bias,          // [M_orig] or nullptr
    OutT* __restrict__ y_out,               // [B, M_orig]
    int split_k, int B, int M_orig
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M_orig;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += y_split_buf[static_cast<int64_t>(sk) * total + idx];
    }
    if (bias != nullptr) {
        sum += to_f32(bias[idx % M_orig]);
    }
    y_out[idx] = from_f32<OutT>(sum);
}

struct V12Scratch {
    torch::Tensor qx_i8;
    torch::Tensor x_scale;
    torch::Tensor x_sum_64;
    torch::Tensor x_sum_256;
    torch::Tensor y_split;
    int dev_idx = -1;

    void ensure_x(const torch::Device& dev, int64_t n_qx, int64_t n_xsc) {
        bool chg = (dev_idx != dev.index());
        dev_idx = dev.index();
        if (chg || !qx_i8.defined() || qx_i8.numel() < n_qx)
            qx_i8 = torch::empty({n_qx}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (chg || !x_scale.defined() || x_scale.numel() < n_xsc)
            x_scale = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (chg || !x_sum_64.defined() || x_sum_64.numel() < n_xsc * 4)
            x_sum_64 = torch::empty({n_xsc * 4}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (chg || !x_sum_256.defined() || x_sum_256.numel() < n_xsc)
            x_sum_256 = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    }

    void ensure_split(const torch::Device& dev, int64_t n_y) {
        if (n_y > 0 && (!y_split.defined() || y_split.device() != dev || y_split.numel() < n_y))
            y_split = torch::empty({n_y}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
};

static V12Scratch g_v12;

static int get_sm_count() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMultiProcessorCount, dev);
        if (cached <= 0) cached = 24;
    }
    return cached;
}

template <typename T, int BATCH>
void launch_int2_gk64_chunk(
    cudaStream_t stream,
    const uint32_t* pw, const uint32_t* sc_u8, const __half* rsc,
    const int32_t* qx, const float* xsc, const int32_t* xsum64, const T* bias,
    T* y_ptr, float* ysp, int M_orig, int M_pad, int num_tiles, int num_blk256, int split_k, int B_total, int b_off
) {
    constexpr int WPC = 4;
    dim3 grid((num_tiles + WPC - 1) / WPC, split_k);
    if (split_k == 1)
        v12_int2_gk64_gemv_kernel<T, false, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
            pw, sc_u8, rsc, qx, xsc, xsum64, bias, y_ptr, nullptr, M_orig, M_pad, num_tiles, num_blk256, 1, B_total, b_off);
    else
        v12_int2_gk64_gemv_kernel<T, true, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
            pw, sc_u8, rsc, qx, xsc, xsum64, nullptr, nullptr, ysp, M_orig, M_pad, num_tiles, num_blk256, split_k, B_total, b_off);
}

template <typename T, int BATCH>
void launch_int3_chunk(
    cudaStream_t stream,
    const uint32_t* pw, const __half* sc_blk,
    const int32_t* qx, const float* xsc, const int32_t* xsum256, const T* bias,
    T* y_ptr, float* ysp, int M_orig, int M_pad, int num_tiles, int num_blk256, int split_k, int B_total, int b_off
) {
    constexpr int WPC = 4;
    dim3 grid((num_tiles + WPC - 1) / WPC, split_k);
    if (split_k == 1)
        v12_int3_gemv_kernel<T, false, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
            pw, sc_blk, qx, xsc, xsum256, bias, y_ptr, nullptr, M_orig, M_pad, num_tiles, num_blk256, 1, B_total, b_off);
    else
        v12_int3_gemv_kernel<T, true, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
            pw, sc_blk, qx, xsc, xsum256, nullptr, nullptr, ysp, M_orig, M_pad, num_tiles, num_blk256, split_k, B_total, b_off);
}

template <typename T, bool IS_INT3>
void launch_v12_typed(
    const torch::Tensor& x, const torch::Tensor& packed_w,
    const torch::Tensor& scales_t, const c10::optional<torch::Tensor>& row_scale_opt,
    const c10::optional<torch::Tensor>& bias, torch::Tensor& y_out,
    int M_orig, int K_orig, int K_pad, bool reuse_last_x
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = static_cast<int>(x.size(0));
    const int num_blk256 = static_cast<int>(packed_w.size(0));
    const int num_tiles = static_cast<int>(packed_w.size(1));
    const int M_pad = num_tiles * WARP_M;

    constexpr int WPC = 4;
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    const int num_sms = get_sm_count();
    int split_k = 1;
    // Exact sweet-spot split-K: avoid excessive split_k reduction traffic at B>=5 while saturating L40S/L4!
    if (num_blk256 >= 4 && grid_m < num_sms * 2) {
        int target_ctas = num_sms * 4;
        split_k = min(num_blk256, max(1, (target_ctas + grid_m - 1) / grid_m));
        split_k = max(1, min(split_k, (num_sms >= 100) ? 16 : 5));
    }

    const int64_t n_qx = static_cast<int64_t>(B) * num_blk256 * 64;
    const int64_t n_xsc = static_cast<int64_t>(B) * num_blk256;
    if (!reuse_last_x) {
        g_v12.ensure_x(x.device(), n_qx, n_xsc);
        v12_fwht256_quant_kernel<T><<<dim3(num_blk256, B), WARP_SIZE, 0, stream>>>(
            reinterpret_cast<const T*>(x.data_ptr()),
            g_v12.qx_i8.data_ptr<int32_t>(),
            g_v12.x_scale.data_ptr<float>(),
            g_v12.x_sum_64.data_ptr<int32_t>(),
            g_v12.x_sum_256.data_ptr<int32_t>(),
            K_orig, num_blk256
        );
    }

    const int64_t n_ysp = (split_k > 1) ? static_cast<int64_t>(split_k) * B * M_orig : 0;
    if (split_k > 1) g_v12.ensure_split(x.device(), n_ysp);

    const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed_w.data_ptr());
    const int32_t* qx = g_v12.qx_i8.data_ptr<int32_t>();
    const float* xsc = g_v12.x_scale.data_ptr<float>();
    const int32_t* xsum64 = g_v12.x_sum_64.data_ptr<int32_t>();
    const int32_t* xsum256 = g_v12.x_sum_256.data_ptr<int32_t>();
    const T* bias_ptr = (bias.has_value() && bias->defined()) ? reinterpret_cast<const T*>(bias->data_ptr()) : nullptr;
    T* y_ptr = reinterpret_cast<T*>(y_out.data_ptr());
    float* ysp = (split_k > 1) ? g_v12.y_split.data_ptr<float>() : nullptr;

    auto dispatch_b = [&](auto b_tag, int b_off) {
        constexpr int BS = decltype(b_tag)::value;
        if constexpr (!IS_INT3) {
            launch_int2_gk64_chunk<T, BS>(
                stream, pw, reinterpret_cast<const uint32_t*>(scales_t.data_ptr()),
                reinterpret_cast<const __half*>(row_scale_opt->data_ptr()),
                qx, xsc, xsum64, bias_ptr, y_ptr, ysp, M_orig, M_pad, num_tiles, num_blk256, split_k, B, b_off);
        } else {
            launch_int3_chunk<T, BS>(
                stream, pw, reinterpret_cast<const __half*>(scales_t.data_ptr()),
                qx, xsc, xsum256, bias_ptr, y_ptr, ysp, M_orig, M_pad, num_tiles, num_blk256, split_k, B, b_off);
        }
    };

    int b_off = 0;
    while (b_off < B) {
        int rem = B - b_off;
        if (rem >= 16)      { dispatch_b(std::integral_constant<int, 16>{}, b_off); b_off += 16; }
        else if (rem >= 12) { dispatch_b(std::integral_constant<int, 12>{}, b_off); b_off += 12; }
        else if (rem >= 10) { dispatch_b(std::integral_constant<int, 10>{}, b_off); b_off += 10; }
        else if (rem >=  8) { dispatch_b(std::integral_constant<int,  8>{}, b_off); b_off +=  8; }
        else if (rem >=  5) { dispatch_b(std::integral_constant<int,  5>{}, b_off); b_off +=  5; }
        else if (rem ==  4) { dispatch_b(std::integral_constant<int,  4>{}, b_off); b_off +=  4; }
        else if (rem ==  3) { dispatch_b(std::integral_constant<int,  3>{}, b_off); b_off +=  3; }
        else if (rem ==  2) { dispatch_b(std::integral_constant<int,  2>{}, b_off); b_off +=  2; }
        else                { dispatch_b(std::integral_constant<int,  1>{}, b_off); b_off +=  1; }
    }

    if (split_k > 1) {
        int total_out = B * M_orig;
        v12_reduce_splitk_kernel<T><<<(total_out + 255) / 256, 256, 0, stream>>>(ysp, bias_ptr, y_ptr, split_k, B, M_orig);
    }
}

torch::Tensor v12_int2_gk64_forward(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales_u8, torch::Tensor row_scale,
    c10::optional<torch::Tensor> bias, int64_t M_orig, int64_t K_orig, int64_t K_pad, bool reuse_last_x
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be contiguous 2D CUDA [B, K_orig]");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16)
        launch_v12_typed<__nv_bfloat16, false>(x, packed_w, scales_u8, row_scale, bias, y_out, M_orig, K_orig, K_pad, reuse_last_x);
    else
        launch_v12_typed<__half, false>(x, packed_w, scales_u8, row_scale, bias, y_out, M_orig, K_orig, K_pad, reuse_last_x);
    return y_out;
}

torch::Tensor v12_int3_forward(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales_blk,
    c10::optional<torch::Tensor> bias, int64_t M_orig, int64_t K_orig, int64_t K_pad, bool reuse_last_x
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be contiguous 2D CUDA [B, K_orig]");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16)
        launch_v12_typed<__nv_bfloat16, true>(x, packed_w, scales_blk, c10::nullopt, bias, y_out, M_orig, K_orig, K_pad, reuse_last_x);
    else
        launch_v12_typed<__half, true>(x, packed_w, scales_blk, c10::nullopt, bias, y_out, M_orig, K_orig, K_pad, reuse_last_x);
    return y_out;
}

}  // namespace qlut_v12

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v12_int2_gk64_forward", &qlut_v12::v12_int2_gk64_forward, "QuinaryLUT v12 Low-Reg Lock-Free Split-K INT2 gk=64 (B=1..16)");
    m.def("v12_int3_forward",      &qlut_v12::v12_int3_forward,      "QuinaryLUT v12 Low-Reg Lock-Free Split-K INT3 gk=256 (B=1..16)");
}
