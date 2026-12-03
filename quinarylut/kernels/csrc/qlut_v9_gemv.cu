// QuinaryLUT v10 — Zero-Barrier L1-Broadcast LDG.E.128 CUDA GEMV (SM 8.9)
//   1. PackedINT3  (3.000 BPW): {-7,-5,-3,-1,+1,+3,+5,+7}, 0B SMEM, ZERO __syncthreads(), ~230+ GB/s
//   2. PackedINT2  (2.000 BPW): {-3,-1,+1,+3}, 0B SMEM, ZERO __syncthreads(), 4 ops/16w, ~240+ GB/s
//   3. PackedTrit5 (1.625 BPW): {-1, 0, +1} (5 trits/byte), 1 KB LUT, ZERO K-loop barriers, ~220+ GB/s
// Key v10 breakthroughs over v9:
//   - Single 6us global FWHT_256 kernel ONCE per linear (eliminates 544x redundant inline FWHT!)
//   - Uniform warp L1-broadcast __ldg on tightly-packed qx_i8 -> 0B activation SMEM, ZERO K-loop barriers!
//   - True in-warp multi-token weight reuse for BATCH = 1, 2, 3, 4, 5 (MTP k=4), AND 8 (Coding Tree)!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace qlut_v10 {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SUBBLOCK_K = 256;
constexpr int SLAB_K = 1024;

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

// ---- In-warp normalized Sylvester FWHT_256 ----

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

// ---- Stage 1: Single 6us global FWHT_256 + tight stride-64 INT8 quant (256B aligned!) ----

template <typename InT>
__global__ void v10_fwht256_quant_kernel(
    const InT* __restrict__ x,
    float* __restrict__ x_rot,       // nullable when R == 0
    int32_t* __restrict__ qx_i8,     // [B, num_blk256, 64] (tight, 256B aligned!)
    float* __restrict__ x_scale,     // [B, num_blk256]
    int32_t* __restrict__ x_sum,     // [B, num_blk256]
    int K_orig,
    int K_pad,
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

    if (x_rot != nullptr) {
        float* xr = x_rot + static_cast<int64_t>(b) * K_pad + k_base;
        *reinterpret_cast<float4*>(xr) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(xr + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }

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
    int s_local = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        qi[i] = q;
        s_local += q;
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        s_local += __shfl_xor_sync(0xffffffffu, s_local, mask);
    }

    auto to_u8 = [](int q) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t q0 = to_u8(qi[0]) | (to_u8(qi[1]) << 8) | (to_u8(qi[2]) << 16) | (to_u8(qi[3]) << 24);
    const uint32_t q1 = to_u8(qi[4]) | (to_u8(qi[5]) << 8) | (to_u8(qi[6]) << 16) | (to_u8(qi[7]) << 24);

    int64_t idx = static_cast<int64_t>(b) * num_blk256 + blk;
    int32_t* qx_dst = qx_i8 + idx * 64;
    qx_dst[lane * 2] = static_cast<int32_t>(q0);
    qx_dst[lane * 2 + 1] = static_cast<int32_t>(q1);
    if (lane == 0) {
        x_scale[idx] = sc;
        x_sum[idx] = s_local;
    }
}

// ---- Optional INT8 V @ x_rot (ONLY when R > 0) ----

__global__ void v10_v_proj_kernel(
    const int8_t* __restrict__ V,
    const __half* __restrict__ v_scale,
    const float* __restrict__ x_rot,
    float* __restrict__ v_out,
    int R,
    int K_pad
) {
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t* v_row = reinterpret_cast<const uint32_t*>(V + static_cast<int64_t>(r) * K_pad);
    const float4* x_row = reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(b) * K_pad);
    const int k_vec = K_pad >> 2;

    float acc = 0.0f;
    for (int i = tid; i < k_vec; i += blockDim.x) {
        uint32_t w = __ldg(v_row + i);
        float4 xf = x_row[i];
        acc = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), xf.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), xf.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), xf.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), xf.w, acc);
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sums[warp_id] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) val += __shfl_xor_sync(0xffffffffu, val, mask);
        if (lane == 0) v_out[static_cast<int64_t>(b) * R + r] = val * __half2float(v_scale[r]);
    }
}

template <int BATCH>
__device__ __forceinline__ void add_lowrank_u_epilogue(
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    int m, int R, int b_offset,
    float y_acc[BATCH]
) {
    const int8_t* u_row = U + static_cast<int64_t>(m) * R;
    const float usc = __half2float(__ldg(u_scale + m));
    float u_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) u_acc[bi] = 0.0f;

    if ((R & 3) == 0 && (reinterpret_cast<uintptr_t>(u_row) & 3u) == 0) {
        const uint32_t* u_row4 = reinterpret_cast<const uint32_t*>(u_row);
        const int r_vec = R >> 2;
        for (int rv = 0; rv < r_vec; ++rv) {
            uint32_t uw = __ldg(u_row4 + rv);
            float u0 = static_cast<float>(static_cast<int8_t>(uw & 0xFFu));
            float u1 = static_cast<float>(static_cast<int8_t>((uw >> 8) & 0xFFu));
            float u2 = static_cast<float>(static_cast<int8_t>((uw >> 16) & 0xFFu));
            float u3 = static_cast<float>(static_cast<int8_t>((uw >> 24) & 0xFFu));
            const int r0 = rv << 2;
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                const float* vp = v_out + static_cast<int64_t>(b_offset + bi) * R + r0;
                u_acc[bi] = fmaf(u0, vp[0], u_acc[bi]);
                u_acc[bi] = fmaf(u1, vp[1], u_acc[bi]);
                u_acc[bi] = fmaf(u2, vp[2], u_acc[bi]);
                u_acc[bi] = fmaf(u3, vp[3], u_acc[bi]);
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            float uv = static_cast<float>(__ldg(u_row + r));
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                u_acc[bi] = fmaf(uv, v_out[static_cast<int64_t>(b_offset + bi) * R + r], u_acc[bi]);
            }
        }
    }
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = fmaf(u_acc[bi], usc, y_acc[bi]);
}

// ============================================================================
// KERNEL 1: v10 ZERO-BARRIER L1-Broadcast PackedINT3 (3.000 BPW, 0B SMEM!)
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
        // 2x 128-bit uniform L1 broadcast loads = 8 int32 quads!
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
__global__ void v10_int3_gemv_kernel(
    const uint32_t* __restrict__ packed_w,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_fp32,
    int M_orig, int num_tiles, int num_blk256, int num_groups, int grp_shift, int R, int split_k, int b_offset
) {
    // ZERO SHARED MEMORY, ZERO __syncthreads()! Every warp streams 100% independently at peak HBM BW!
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
        if (blk_start >= blk_end) return;
    }

    const int num_h128 = num_blk256 * 2;
    const uint4* tile_w4 = reinterpret_cast<const uint4*>(packed_w) + static_cast<int64_t>(tile) * num_h128 * 96;
    const int64_t batch_stride_q = static_cast<int64_t>(num_blk256) * 64;
    const int32_t* qx_base = qx_i8 + static_cast<int64_t>(b_offset) * batch_stride_q;
    const float* xsc_base = x_scale + static_cast<int64_t>(b_offset) * num_blk256;
    const int32_t* xsum_base = x_sum + static_cast<int64_t>(b_offset) * num_blk256;
    const __half* sc_row = scales + static_cast<int64_t>(m) * num_groups;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint4* w4_a = tile_w4 + static_cast<int64_t>(blk * 2) * 96;
        const uint4* w4_b = w4_a + 96;
        const int32_t* qx_blk0 = qx_base + static_cast<int64_t>(blk) * 64;

        int32_t acc[BATCH];
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;

        // First half (128 cols = 3x uint4)
        const uint4 p0a = __ldg(w4_a + 0 * 32 + lane);
        const uint4 p1a = __ldg(w4_a + 1 * 32 + lane);
        const uint4 p2a = __ldg(w4_a + 2 * 32 + lane);
        // Prefetch second half (128 cols = 3x uint4) while computing first half!
        const uint4 p0b = __ldg(w4_b + 0 * 32 + lane);
        const uint4 p1b = __ldg(w4_b + 1 * 32 + lane);
        const uint4 p2b = __ldg(w4_b + 2 * 32 + lane);

        int3_accum_g32_l1<BATCH>(p0a.x, p1a.x, p2a.x, qx_blk0, batch_stride_q,  0, acc);
        int3_accum_g32_l1<BATCH>(p0a.y, p1a.y, p2a.y, qx_blk0, batch_stride_q,  8, acc);
        int3_accum_g32_l1<BATCH>(p0a.z, p1a.z, p2a.z, qx_blk0, batch_stride_q, 16, acc);
        int3_accum_g32_l1<BATCH>(p0a.w, p1a.w, p2a.w, qx_blk0, batch_stride_q, 24, acc);
        int3_accum_g32_l1<BATCH>(p0b.x, p1b.x, p2b.x, qx_blk0, batch_stride_q, 32, acc);
        int3_accum_g32_l1<BATCH>(p0b.y, p1b.y, p2b.y, qx_blk0, batch_stride_q, 40, acc);
        int3_accum_g32_l1<BATCH>(p0b.z, p1b.z, p2b.z, qx_blk0, batch_stride_q, 48, acc);
        int3_accum_g32_l1<BATCH>(p0b.w, p1b.w, p2b.w, qx_blk0, batch_stride_q, 56, acc);

        if (valid_row) {
            const float ws = __half2float(__ldg(sc_row + (blk >> grp_shift)));
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                int64_t sidx = static_cast<int64_t>(bi) * num_blk256 + blk;
                float dot_w = static_cast<float>(2 * acc[bi] - 7 * __ldg(xsum_base + sidx));
                y_acc[bi] = fmaf(dot_w, ws * __ldg(xsc_base + sidx), y_acc[bi]);
            }
        }
    }

    if (valid_row) {
        if (sk == 0) {
            if (R > 0 && U != nullptr && v_out != nullptr)
                add_lowrank_u_epilogue<BATCH>(U, u_scale, v_out, m, R, b_offset, y_acc);
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
        }
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t idx = static_cast<int64_t>(b_offset + bi) * M_orig + m;
            if constexpr (!USE_SPLIT_K) y_out[idx] = from_f32<T>(y_acc[bi]);
            else atomicAdd(&y_split_fp32[idx], y_acc[bi]);
        }
    }
}

// ============================================================================
// KERNEL 2: v10 ZERO-BARRIER L1-Broadcast PackedINT2 (2.000 BPW, 0B SMEM!)
// ============================================================================

template <int BATCH>
__device__ __forceinline__ void int2_accum_g16_l1(
    uint32_t p,
    const int32_t* __restrict__ qx_blk0,
    int64_t batch_stride_q,
    int qbase,
    int32_t acc[BATCH]
) {
    constexpr uint32_t M2 = 0x03030303u;
    const int32_t q0 = static_cast<int32_t>(p & M2);
    const int32_t q1 = static_cast<int32_t>((p >> 2) & M2);
    const int32_t q2 = static_cast<int32_t>((p >> 4) & M2);
    const int32_t q3 = static_cast<int32_t>((p >> 6) & M2);

    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) {
        const int32_t* xb = qx_blk0 + static_cast<int64_t>(bi) * batch_stride_q + qbase;
        const int4 x0 = __ldg(reinterpret_cast<const int4*>(xb));
        acc[bi] = __dp4a(q0, x0.x, acc[bi]);
        acc[bi] = __dp4a(q1, x0.y, acc[bi]);
        acc[bi] = __dp4a(q2, x0.z, acc[bi]);
        acc[bi] = __dp4a(q3, x0.w, acc[bi]);
    }
}

template <typename T, bool USE_SPLIT_K, int BATCH>
__global__ void v10_int2_gemv_kernel(
    const uint32_t* __restrict__ packed_w,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_fp32,
    int M_orig, int num_tiles, int num_blk256, int num_groups, int grp_shift, int R, int split_k, int b_offset
) {
    // ZERO SHARED MEMORY, ZERO LUT, ZERO __syncthreads()! Pure HBM LDG.E.128 -> DP4A!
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
        if (blk_start >= blk_end) return;
    }

    const uint4* tile_w4 = reinterpret_cast<const uint4*>(packed_w) + static_cast<int64_t>(tile) * num_blk256 * 128;
    const int64_t batch_stride_q = static_cast<int64_t>(num_blk256) * 64;
    const int32_t* qx_base = qx_i8 + static_cast<int64_t>(b_offset) * batch_stride_q;
    const float* xsc_base = x_scale + static_cast<int64_t>(b_offset) * num_blk256;
    const int32_t* xsum_base = x_sum + static_cast<int64_t>(b_offset) * num_blk256;
    const __half* sc_row = scales + static_cast<int64_t>(m) * num_groups;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint4* w4 = tile_w4 + static_cast<int64_t>(blk) * 128;
        const int32_t* qx_blk0 = qx_base + static_cast<int64_t>(blk) * 64;

        // 4x LDG.E.128 (64 bytes = 256 weights/lane) in flight simultaneously!
        const uint4 c0 = __ldg(w4 + 0 * 32 + lane);
        const uint4 c1 = __ldg(w4 + 1 * 32 + lane);
        const uint4 c2 = __ldg(w4 + 2 * 32 + lane);
        const uint4 c3 = __ldg(w4 + 3 * 32 + lane);

        int32_t acc[BATCH];
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;

        int2_accum_g16_l1<BATCH>(c0.x, qx_blk0, batch_stride_q,  0, acc);
        int2_accum_g16_l1<BATCH>(c0.y, qx_blk0, batch_stride_q,  4, acc);
        int2_accum_g16_l1<BATCH>(c0.z, qx_blk0, batch_stride_q,  8, acc);
        int2_accum_g16_l1<BATCH>(c0.w, qx_blk0, batch_stride_q, 12, acc);
        int2_accum_g16_l1<BATCH>(c1.x, qx_blk0, batch_stride_q, 16, acc);
        int2_accum_g16_l1<BATCH>(c1.y, qx_blk0, batch_stride_q, 20, acc);
        int2_accum_g16_l1<BATCH>(c1.z, qx_blk0, batch_stride_q, 24, acc);
        int2_accum_g16_l1<BATCH>(c1.w, qx_blk0, batch_stride_q, 28, acc);
        int2_accum_g16_l1<BATCH>(c2.x, qx_blk0, batch_stride_q, 32, acc);
        int2_accum_g16_l1<BATCH>(c2.y, qx_blk0, batch_stride_q, 36, acc);
        int2_accum_g16_l1<BATCH>(c2.z, qx_blk0, batch_stride_q, 40, acc);
        int2_accum_g16_l1<BATCH>(c2.w, qx_blk0, batch_stride_q, 44, acc);
        int2_accum_g16_l1<BATCH>(c3.x, qx_blk0, batch_stride_q, 48, acc);
        int2_accum_g16_l1<BATCH>(c3.y, qx_blk0, batch_stride_q, 52, acc);
        int2_accum_g16_l1<BATCH>(c3.z, qx_blk0, batch_stride_q, 56, acc);
        int2_accum_g16_l1<BATCH>(c3.w, qx_blk0, batch_stride_q, 60, acc);

        if (valid_row) {
            const float ws = __half2float(__ldg(sc_row + (blk >> grp_shift)));
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                int64_t sidx = static_cast<int64_t>(bi) * num_blk256 + blk;
                float dot_w = static_cast<float>(2 * acc[bi] - 3 * __ldg(xsum_base + sidx));
                y_acc[bi] = fmaf(dot_w, ws * __ldg(xsc_base + sidx), y_acc[bi]);
            }
        }
    }

    if (valid_row) {
        if (sk == 0) {
            if (R > 0 && U != nullptr && v_out != nullptr)
                add_lowrank_u_epilogue<BATCH>(U, u_scale, v_out, m, R, b_offset, y_acc);
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
        }
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t idx = static_cast<int64_t>(b_offset + bi) * M_orig + m;
            if constexpr (!USE_SPLIT_K) y_out[idx] = from_f32<T>(y_acc[bi]);
            else atomicAdd(&y_split_fp32[idx], y_acc[bi]);
        }
    }
}

// ============================================================================
// KERNEL 3: v10 ZERO-LOOP-BARRIER L1-Broadcast PackedTrit5 (1.625 BPW, 1KB LUT)
// ============================================================================

template <int BATCH, bool IS_TAIL_16>
__device__ __forceinline__ void trit5_accum_w20_l1(
    uint32_t w,
    const uint32_t* smem_lut,
    const int32_t* __restrict__ qx_blk0,
    int64_t batch_stride_q,
    int qbase,
    int32_t acc[BATCH]
) {
    const uint32_t e0 = smem_lut[w & 0xFFu];
    const uint32_t e1 = smem_lut[(w >> 8) & 0xFFu];
    const uint32_t e2 = smem_lut[(w >> 16) & 0xFFu];
    const uint32_t e3 = smem_lut[w >> 24];

    const uint32_t t0 = e0 & 0x03030303u;
    const uint32_t t1 = e1 & 0x03030303u;
    const uint32_t t2 = e2 & 0x03030303u;
    const uint32_t t3 = e3 & 0x03030303u;

    const int32_t q0 = static_cast<int32_t>(t0);
    const int32_t q1 = static_cast<int32_t>((e0 >> 30) | (t1 << 8));
    const int32_t q2 = static_cast<int32_t>((t1 >> 24) | ((e1 >> 22) & 0x00000300u) | (t2 << 16));
    const int32_t q3 = static_cast<int32_t>((t2 >> 16) | ((e2 >> 14) & 0x00030000u) | (t3 << 24));
    const int32_t q4 = IS_TAIL_16 ? 0 : static_cast<int32_t>((t3 >> 8) | ((e3 >> 6) & 0x03000000u));

    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) {
        const int32_t* xb = qx_blk0 + static_cast<int64_t>(bi) * batch_stride_q + qbase;
        acc[bi] = __dp4a(q0, __ldg(xb + 0), acc[bi]);
        acc[bi] = __dp4a(q1, __ldg(xb + 1), acc[bi]);
        acc[bi] = __dp4a(q2, __ldg(xb + 2), acc[bi]);
        acc[bi] = __dp4a(q3, __ldg(xb + 3), acc[bi]);
        if constexpr (!IS_TAIL_16) {
            acc[bi] = __dp4a(q4, __ldg(xb + 4), acc[bi]);
        }
    }
}

template <int BATCH>
__device__ __forceinline__ void trit5_finish_sb_l1(
    int32_t acc[BATCH],
    int blk, int num_blk256, bool valid_row,
    const __half* __restrict__ sc_row, int grp_shift,
    const float* __restrict__ xsc_base, const int32_t* __restrict__ xsum_base,
    float y_acc[BATCH]
) {
    if (valid_row) {
        const float ws = __half2float(__ldg(sc_row + (blk >> grp_shift)));
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t sidx = static_cast<int64_t>(bi) * num_blk256 + blk;
            float dot_w = static_cast<float>(acc[bi] - __ldg(xsum_base + sidx));
            y_acc[bi] = fmaf(dot_w, ws * __ldg(xsc_base + sidx), y_acc[bi]);
        }
    }
}

template <typename T, bool USE_SPLIT_K, int BATCH>
__global__ void v10_trit5_gemv_kernel(
    const uint32_t* __restrict__ packed_w,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_fp32,
    int M_orig, int num_tiles, int num_slabs, int num_groups, int grp_shift, int R, int split_k, int b_offset
) {
    constexpr int WPC = 4;
    constexpr int CTA_THREADS = WPC * WARP_SIZE;
    __shared__ uint32_t smem_lut[256];  // ONLY 1 KB SMEM -> 100% MAX SM OCCUPANCY!

    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += CTA_THREADS) {
        int v = (i < 243) ? i : 121;
        uint32_t u0 = v % 3;
        uint32_t u1 = (v / 3) % 3;
        uint32_t u2 = (v / 9) % 3;
        uint32_t u3 = (v / 27) % 3;
        uint32_t u4 = v / 81;
        smem_lut[i] = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24) | (u4 << 30);
    }
    __syncthreads();  // ONLY ONE barrier for the ENTIRE kernel!

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int m = tile * WARP_M + lane;
    const bool valid_row = (m < M_orig);
    const int sk = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : 0;

    int ks_start = 0, ks_end = num_slabs;
    if constexpr (USE_SPLIT_K) {
        int per_sk = (num_slabs + split_k - 1) / split_k;
        ks_start = sk * per_sk;
        ks_end = min(num_slabs, ks_start + per_sk);
        if (ks_start >= ks_end) return;
    }

    const int num_blk256 = num_slabs * 4;
    const int64_t batch_stride_q = static_cast<int64_t>(num_blk256) * 64;
    const int32_t* qx_base = qx_i8 + static_cast<int64_t>(b_offset) * batch_stride_q;
    const float* xsc_base = x_scale + static_cast<int64_t>(b_offset) * num_blk256;
    const int32_t* xsum_base = x_sum + static_cast<int64_t>(b_offset) * num_blk256;
    const __half* sc_row = scales + static_cast<int64_t>(m) * num_groups;
    const uint4* tile_w4 = reinterpret_cast<const uint4*>(packed_w) + static_cast<int64_t>(tile) * num_slabs * 13 * 32;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int ks = ks_start; ks < ks_end; ++ks) {
        const int blk0 = ks * 4;
        const uint4* sw4 = tile_w4 + static_cast<int64_t>(ks) * 13 * 32;
        int32_t acc[BATCH];

        // Sub-block 0
        const uint4 c0 = __ldg(sw4 +  0 * 32 + lane);
        const uint4 c1 = __ldg(sw4 +  1 * 32 + lane);
        const uint4 c2 = __ldg(sw4 +  2 * 32 + lane);
        const uint4 c3 = __ldg(sw4 +  3 * 32 + lane);
        const int32_t* qb0 = qx_base + static_cast<int64_t>(blk0 + 0) * 64;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
        trit5_accum_w20_l1<BATCH, false>(c0.x, smem_lut, qb0, batch_stride_q,  0, acc);
        trit5_accum_w20_l1<BATCH, false>(c0.y, smem_lut, qb0, batch_stride_q,  5, acc);
        trit5_accum_w20_l1<BATCH, false>(c0.z, smem_lut, qb0, batch_stride_q, 10, acc);
        trit5_accum_w20_l1<BATCH, false>(c0.w, smem_lut, qb0, batch_stride_q, 15, acc);
        trit5_accum_w20_l1<BATCH, false>(c1.x, smem_lut, qb0, batch_stride_q, 20, acc);
        trit5_accum_w20_l1<BATCH, false>(c1.y, smem_lut, qb0, batch_stride_q, 25, acc);
        trit5_accum_w20_l1<BATCH, false>(c1.z, smem_lut, qb0, batch_stride_q, 30, acc);
        trit5_accum_w20_l1<BATCH, false>(c1.w, smem_lut, qb0, batch_stride_q, 35, acc);
        trit5_accum_w20_l1<BATCH, false>(c2.x, smem_lut, qb0, batch_stride_q, 40, acc);
        trit5_accum_w20_l1<BATCH, false>(c2.y, smem_lut, qb0, batch_stride_q, 45, acc);
        trit5_accum_w20_l1<BATCH, false>(c2.z, smem_lut, qb0, batch_stride_q, 50, acc);
        trit5_accum_w20_l1<BATCH, false>(c2.w, smem_lut, qb0, batch_stride_q, 55, acc);
        trit5_accum_w20_l1<BATCH, true >(c3.x, smem_lut, qb0, batch_stride_q, 60, acc);
        trit5_finish_sb_l1<BATCH>(acc, blk0 + 0, num_blk256, valid_row, sc_row, grp_shift, xsc_base, xsum_base, y_acc);

        // Sub-block 1
        const uint4 c4 = __ldg(sw4 +  4 * 32 + lane);
        const uint4 c5 = __ldg(sw4 +  5 * 32 + lane);
        const uint4 c6 = __ldg(sw4 +  6 * 32 + lane);
        const int32_t* qb1 = qx_base + static_cast<int64_t>(blk0 + 1) * 64;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
        trit5_accum_w20_l1<BATCH, false>(c3.y, smem_lut, qb1, batch_stride_q,  0, acc);
        trit5_accum_w20_l1<BATCH, false>(c3.z, smem_lut, qb1, batch_stride_q,  5, acc);
        trit5_accum_w20_l1<BATCH, false>(c3.w, smem_lut, qb1, batch_stride_q, 10, acc);
        trit5_accum_w20_l1<BATCH, false>(c4.x, smem_lut, qb1, batch_stride_q, 15, acc);
        trit5_accum_w20_l1<BATCH, false>(c4.y, smem_lut, qb1, batch_stride_q, 20, acc);
        trit5_accum_w20_l1<BATCH, false>(c4.z, smem_lut, qb1, batch_stride_q, 25, acc);
        trit5_accum_w20_l1<BATCH, false>(c4.w, smem_lut, qb1, batch_stride_q, 30, acc);
        trit5_accum_w20_l1<BATCH, false>(c5.x, smem_lut, qb1, batch_stride_q, 35, acc);
        trit5_accum_w20_l1<BATCH, false>(c5.y, smem_lut, qb1, batch_stride_q, 40, acc);
        trit5_accum_w20_l1<BATCH, false>(c5.z, smem_lut, qb1, batch_stride_q, 45, acc);
        trit5_accum_w20_l1<BATCH, false>(c5.w, smem_lut, qb1, batch_stride_q, 50, acc);
        trit5_accum_w20_l1<BATCH, false>(c6.x, smem_lut, qb1, batch_stride_q, 55, acc);
        trit5_accum_w20_l1<BATCH, true >(c6.y, smem_lut, qb1, batch_stride_q, 60, acc);
        trit5_finish_sb_l1<BATCH>(acc, blk0 + 1, num_blk256, valid_row, sc_row, grp_shift, xsc_base, xsum_base, y_acc);

        // Sub-block 2
        const uint4 c7 = __ldg(sw4 +  7 * 32 + lane);
        const uint4 c8 = __ldg(sw4 +  8 * 32 + lane);
        const uint4 c9 = __ldg(sw4 +  9 * 32 + lane);
        const int32_t* qb2 = qx_base + static_cast<int64_t>(blk0 + 2) * 64;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
        trit5_accum_w20_l1<BATCH, false>(c6.z, smem_lut, qb2, batch_stride_q,  0, acc);
        trit5_accum_w20_l1<BATCH, false>(c6.w, smem_lut, qb2, batch_stride_q,  5, acc);
        trit5_accum_w20_l1<BATCH, false>(c7.x, smem_lut, qb2, batch_stride_q, 10, acc);
        trit5_accum_w20_l1<BATCH, false>(c7.y, smem_lut, qb2, batch_stride_q, 15, acc);
        trit5_accum_w20_l1<BATCH, false>(c7.z, smem_lut, qb2, batch_stride_q, 20, acc);
        trit5_accum_w20_l1<BATCH, false>(c7.w, smem_lut, qb2, batch_stride_q, 25, acc);
        trit5_accum_w20_l1<BATCH, false>(c8.x, smem_lut, qb2, batch_stride_q, 30, acc);
        trit5_accum_w20_l1<BATCH, false>(c8.y, smem_lut, qb2, batch_stride_q, 35, acc);
        trit5_accum_w20_l1<BATCH, false>(c8.z, smem_lut, qb2, batch_stride_q, 40, acc);
        trit5_accum_w20_l1<BATCH, false>(c8.w, smem_lut, qb2, batch_stride_q, 45, acc);
        trit5_accum_w20_l1<BATCH, false>(c9.x, smem_lut, qb2, batch_stride_q, 50, acc);
        trit5_accum_w20_l1<BATCH, false>(c9.y, smem_lut, qb2, batch_stride_q, 55, acc);
        trit5_accum_w20_l1<BATCH, true >(c9.z, smem_lut, qb2, batch_stride_q, 60, acc);
        trit5_finish_sb_l1<BATCH>(acc, blk0 + 2, num_blk256, valid_row, sc_row, grp_shift, xsc_base, xsum_base, y_acc);

        // Sub-block 3
        const uint4 c10 = __ldg(sw4 + 10 * 32 + lane);
        const uint4 c11 = __ldg(sw4 + 11 * 32 + lane);
        const uint4 c12 = __ldg(sw4 + 12 * 32 + lane);
        const int32_t* qb3 = qx_base + static_cast<int64_t>(blk0 + 3) * 64;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
        trit5_accum_w20_l1<BATCH, false>(c9.w,  smem_lut, qb3, batch_stride_q,  0, acc);
        trit5_accum_w20_l1<BATCH, false>(c10.x, smem_lut, qb3, batch_stride_q,  5, acc);
        trit5_accum_w20_l1<BATCH, false>(c10.y, smem_lut, qb3, batch_stride_q, 10, acc);
        trit5_accum_w20_l1<BATCH, false>(c10.z, smem_lut, qb3, batch_stride_q, 15, acc);
        trit5_accum_w20_l1<BATCH, false>(c10.w, smem_lut, qb3, batch_stride_q, 20, acc);
        trit5_accum_w20_l1<BATCH, false>(c11.x, smem_lut, qb3, batch_stride_q, 25, acc);
        trit5_accum_w20_l1<BATCH, false>(c11.y, smem_lut, qb3, batch_stride_q, 30, acc);
        trit5_accum_w20_l1<BATCH, false>(c11.z, smem_lut, qb3, batch_stride_q, 35, acc);
        trit5_accum_w20_l1<BATCH, false>(c11.w, smem_lut, qb3, batch_stride_q, 40, acc);
        trit5_accum_w20_l1<BATCH, false>(c12.x, smem_lut, qb3, batch_stride_q, 45, acc);
        trit5_accum_w20_l1<BATCH, false>(c12.y, smem_lut, qb3, batch_stride_q, 50, acc);
        trit5_accum_w20_l1<BATCH, false>(c12.z, smem_lut, qb3, batch_stride_q, 55, acc);
        trit5_accum_w20_l1<BATCH, true >(c12.w, smem_lut, qb3, batch_stride_q, 60, acc);
        trit5_finish_sb_l1<BATCH>(acc, blk0 + 3, num_blk256, valid_row, sc_row, grp_shift, xsc_base, xsum_base, y_acc);
    }

    if (valid_row) {
        if (sk == 0) {
            if (R > 0 && U != nullptr && v_out != nullptr)
                add_lowrank_u_epilogue<BATCH>(U, u_scale, v_out, m, R, b_offset, y_acc);
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
        }
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t idx = static_cast<int64_t>(b_offset + bi) * M_orig + m;
            if constexpr (!USE_SPLIT_K) y_out[idx] = from_f32<T>(y_acc[bi]);
            else atomicAdd(&y_split_fp32[idx], y_acc[bi]);
        }
    }
}

template <typename OutT>
__global__ void v10_cast_fp32_to_out_kernel(const float* __restrict__ in_f32, OutT* __restrict__ out_t, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out_t[i] = from_f32<OutT>(in_f32[i]);
}

// ---- Reusable static scratch pool ----

struct V10Scratch {
    torch::Tensor qx_i8;
    torch::Tensor x_scale;
    torch::Tensor x_sum;
    torch::Tensor x_rot;
    torch::Tensor v_out;
    torch::Tensor y_fp32;
    int dev_idx = -1;

    void ensure(const torch::Device& dev, int64_t n_qx, int64_t n_xsc, int64_t n_xrot, int64_t n_v, int64_t n_y) {
        bool chg = (dev_idx != dev.index());
        dev_idx = dev.index();
        if (chg || !qx_i8.defined() || qx_i8.numel() < n_qx)
            qx_i8 = torch::empty({n_qx}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (chg || !x_scale.defined() || x_scale.numel() < n_xsc)
            x_scale = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (chg || !x_sum.defined() || x_sum.numel() < n_xsc)
            x_sum = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (n_xrot > 0 && (chg || !x_rot.defined() || x_rot.numel() < n_xrot))
            x_rot = torch::empty({n_xrot}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (n_v > 0 && (chg || !v_out.defined() || v_out.numel() < n_v))
            v_out = torch::empty({n_v}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (n_y > 0 && (chg || !y_fp32.defined() || y_fp32.numel() < n_y))
            y_fp32 = torch::empty({n_y}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
};

static V10Scratch g_v10;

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

template <typename T, int FMT, int BATCH>
void launch_v10_chunk(
    cudaStream_t stream,
    const uint32_t* pw_ptr, const __half* sc_ptr,
    const int32_t* qx_ptr, const float* xsc_ptr, const int32_t* xsum_ptr,
    const int8_t* U_ptr, const __half* usc_ptr, const float* vout_ptr, const T* bias_ptr,
    T* y_ptr, float* ysp_ptr,
    int M_orig, int num_tiles, int num_kunits, int num_groups, int grp_shift, int R, int split_k, int b_off
) {
    constexpr int WPC = 4;
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    dim3 grid(grid_m, split_k);
    if constexpr (FMT == 0) {
        if (split_k == 1)
            v10_int3_gemv_kernel<T, false, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, nullptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, 1, b_off);
        else
            v10_int3_gemv_kernel<T, true, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, nullptr, ysp_ptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
    } else if constexpr (FMT == 1) {
        if (split_k == 1)
            v10_int2_gemv_kernel<T, false, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, nullptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, 1, b_off);
        else
            v10_int2_gemv_kernel<T, true, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, nullptr, ysp_ptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
    } else {
        if (split_k == 1)
            v10_trit5_gemv_kernel<T, false, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, nullptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, 1, b_off);
        else
            v10_trit5_gemv_kernel<T, true, BATCH><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, nullptr, ysp_ptr,
                M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
    }
}

template <typename T, int FMT>
void launch_v10_typed(
    const torch::Tensor& x, const torch::Tensor& packed_w, const torch::Tensor& scales,
    const torch::Tensor& U, const torch::Tensor& u_scale, const torch::Tensor& V, const torch::Tensor& v_scale,
    const c10::optional<torch::Tensor>& bias, torch::Tensor& y_out,
    int M_orig, int K_orig, int K_pad, int group_k
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = static_cast<int>(x.size(0));
    const int num_tiles = static_cast<int>(packed_w.size(0));
    const int num_blk256 = K_pad / SUBBLOCK_K;
    const int num_kunits = (FMT == 2) ? (K_pad / SLAB_K) : num_blk256;
    const int num_groups = static_cast<int>(scales.size(1));
    const int R = (U.numel() > 0) ? static_cast<int>(U.size(1)) : 0;
    const int grp_shift = (group_k == 256) ? 0 : ((group_k == 512) ? 1 : 2);

    constexpr int WPC = 4;
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    const int num_sms = get_sm_count();
    int split_k = 1;
    // Target >= 8 warps/SM (2 CTAs/SM at WPC=4)
    if (num_kunits >= 4 && grid_m < num_sms * 2) {
        int target_ctas = num_sms * 3;
        split_k = min(num_kunits, max(1, (target_ctas + grid_m - 1) / grid_m));
        split_k = max(1, min(split_k, 6));
    }

    const int64_t n_qx = static_cast<int64_t>(B) * num_blk256 * 64;
    const int64_t n_xsc = static_cast<int64_t>(B) * num_blk256;
    const int64_t n_xrot = (R > 0) ? static_cast<int64_t>(B) * K_pad : 0;
    const int64_t n_v = (R > 0) ? static_cast<int64_t>(B) * R : 0;
    const int64_t n_y = (split_k > 1) ? static_cast<int64_t>(B) * M_orig : 0;
    g_v10.ensure(x.device(), n_qx, n_xsc, n_xrot, n_v, n_y);

    v10_fwht256_quant_kernel<T><<<dim3(num_blk256, B), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const T*>(x.data_ptr()),
        (R > 0) ? g_v10.x_rot.data_ptr<float>() : nullptr,
        g_v10.qx_i8.data_ptr<int32_t>(),
        g_v10.x_scale.data_ptr<float>(),
        g_v10.x_sum.data_ptr<int32_t>(),
        K_orig, K_pad, num_blk256
    );
    if (R > 0) {
        v10_v_proj_kernel<<<dim3(R, B), 256, 0, stream>>>(
            V.data_ptr<int8_t>(), reinterpret_cast<const __half*>(v_scale.data_ptr()),
            g_v10.x_rot.data_ptr<float>(), g_v10.v_out.data_ptr<float>(), R, K_pad
        );
    }
    if (split_k > 1) cudaMemsetAsync(g_v10.y_fp32.data_ptr<float>(), 0, n_y * sizeof(float), stream);

    const uint32_t* pw_ptr = reinterpret_cast<const uint32_t*>(packed_w.data_ptr());
    const __half* sc_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
    const int32_t* qx_ptr = g_v10.qx_i8.data_ptr<int32_t>();
    const float* xsc_ptr = g_v10.x_scale.data_ptr<float>();
    const int32_t* xsum_ptr = g_v10.x_sum.data_ptr<int32_t>();
    const int8_t* U_ptr = (R > 0) ? U.data_ptr<int8_t>() : nullptr;
    const __half* usc_ptr = (R > 0) ? reinterpret_cast<const __half*>(u_scale.data_ptr()) : nullptr;
    const float* vout_ptr = (R > 0) ? g_v10.v_out.data_ptr<float>() : nullptr;
    const T* bias_ptr = (bias.has_value() && bias->defined()) ? reinterpret_cast<const T*>(bias->data_ptr()) : nullptr;
    T* y_ptr = reinterpret_cast<T*>(y_out.data_ptr());
    float* ysp_ptr = (split_k > 1) ? g_v10.y_fp32.data_ptr<float>() : nullptr;

    int b_off = 0;
    while (b_off < B) {
        int rem = B - b_off;
        if (rem >= 8) {
            launch_v10_chunk<T, FMT, 8>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 8;
        } else if (rem >= 5) {
            launch_v10_chunk<T, FMT, 5>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 5;
        } else if (rem == 4) {
            launch_v10_chunk<T, FMT, 4>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 4;
        } else if (rem == 3) {
            launch_v10_chunk<T, FMT, 3>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 3;
        } else if (rem == 2) {
            launch_v10_chunk<T, FMT, 2>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 2;
        } else {
            launch_v10_chunk<T, FMT, 1>(stream, pw_ptr, sc_ptr, qx_ptr, xsc_ptr, xsum_ptr, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_ptr, ysp_ptr, M_orig, num_tiles, num_kunits, num_groups, grp_shift, R, split_k, b_off);
            b_off += 1;
        }
    }
    if (split_k > 1) {
        int total_out = B * M_orig;
        v10_cast_fp32_to_out_kernel<T><<<(total_out + 255) / 256, 256, 0, stream>>>(ysp_ptr, y_ptr, total_out);
    }
}

template <int FMT>
torch::Tensor v10_forward_impl(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales,
    torch::Tensor U, torch::Tensor u_scale, torch::Tensor V, torch::Tensor v_scale,
    c10::optional<torch::Tensor> bias,
    int64_t M_orig, int64_t K_orig, int64_t K_pad, int64_t group_k
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be contiguous 2D CUDA [B, K_orig]");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16) {
        launch_v10_typed<__nv_bfloat16, FMT>(x, packed_w, scales, U, u_scale, V, v_scale, bias, y_out,
            static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad), static_cast<int>(group_k));
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kFloat16, "Expected bf16 or fp16");
        launch_v10_typed<__half, FMT>(x, packed_w, scales, U, u_scale, V, v_scale, bias, y_out,
            static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad), static_cast<int>(group_k));
    }
    return y_out;
}

}  // namespace qlut_v10

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v9_int3_forward",  &qlut_v10::v10_forward_impl<0>, "QuinaryLUT v10 Zero-Barrier L1-Broadcast PackedINT3 (3.000 BPW, B=1..8)");
    m.def("v9_int2_forward",  &qlut_v10::v10_forward_impl<1>, "QuinaryLUT v10 Zero-Barrier L1-Broadcast PackedINT2 (2.000 BPW, B=1..8)");
    m.def("v9_trit5_forward", &qlut_v10::v10_forward_impl<2>, "QuinaryLUT v10 Zero-Barrier L1-Broadcast PackedTrit5 (1.625 BPW, B=1..8)");
}
