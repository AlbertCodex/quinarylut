// QuinaryLUT v13 — Zero-Centered int8x2 QTIP-HYB Bitshift Trellis CUDA GEMV (__dp4a!)
// Breakthrough over v12 (SymINT2) & v13-fp16 (__hfma2):
//   - Exact 2.000 BPW trellis codes (+ 0.0625 BPW gk=256 fp16 = 2.0625 BPW, -6% smaller than v11/v12!)
//   - Signed int8x2 codebook in SMEM (1-2 KB!) -> pairs 2 lookups into ONE 4-way __dp4a(w4, x4, acc)!
//   - 2x instruction throughput & 2x less L1 traffic vs __hfma2, ZERO x_sum correction vs v12 SymINT2!
//   - Lock-Free Split-K up to 16 (L40S) / 5 (L4/4060), supports BATCH = 1..16 + reuse_last_x!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace qlut_v13 {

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

// Stage 1: Fast FWHT_256 + symmetric INT8 quant (NO x_sum needed since codebook is signed zero-centered!)
template <typename InT>
__global__ void v13_fwht256_i8_kernel(
    const InT* __restrict__ x,
    int32_t* __restrict__ qx_i8,   // [B, num_blk256, 64] int32 (each int32 = 4 int8!)
    float* __restrict__ x_scale,   // [B, num_blk256] float32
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

    auto to_u8 = [&](float fv) -> uint32_t {
        int q = max(-127, min(127, __float2int_rn(fv * inv_sc)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t q0 = to_u8(v[0]) | (to_u8(v[1]) << 8) | (to_u8(v[2]) << 16) | (to_u8(v[3]) << 24);
    const uint32_t q1 = to_u8(v[4]) | (to_u8(v[5]) << 8) | (to_u8(v[6]) << 16) | (to_u8(v[7]) << 24);

    const int64_t idx = static_cast<int64_t>(b) * num_blk256 + blk;
    int32_t* dst = qx_i8 + idx * 64;
    dst[lane * 2]     = static_cast<int32_t>(q0);
    dst[lane * 2 + 1] = static_cast<int32_t>(q1);
    if (lane == 0) {
        x_scale[idx] = sc;
    }
}

// Decode 1 uint32 word (8 nibbles MSB-first = 16 weights = 4 packed __dp4a quads!)
// 2-stage (2+2 quads) keeps only 2 live weight regs -> ZERO register spills at B=8/12!
template <int BATCH, int Q_SHIFT>
__device__ __forceinline__ void qtip_dp4a_word16(
    uint32_t word,
    uint32_t& carry,
    const uint32_t* __restrict__ s_cb,  // [1 << Q_BITS], each holds packed int8x2 in low 16 bits!
    const int32_t* __restrict__ qx_w,   // points to 4 int32s (16 int8s) for batch 0
    int64_t batch_stride_q,
    int32_t acc[BATCH]
) {
    const uint32_t u0 = ((carry << 4) | (word >> 28)) & 0xFFFu;
    const uint32_t u1 = ((carry << 8) | (word >> 24)) & 0xFFFu;
    const uint32_t u2 = (word >> 20) & 0xFFFu;
    const uint32_t u3 = (word >> 16) & 0xFFFu;
    const int32_t w01 = static_cast<int32_t>(s_cb[(u0 * 0x9E3779B1u) >> Q_SHIFT] | (s_cb[(u1 * 0x9E3779B1u) >> Q_SHIFT] << 16));
    const int32_t w23 = static_cast<int32_t>(s_cb[(u2 * 0x9E3779B1u) >> Q_SHIFT] | (s_cb[(u3 * 0x9E3779B1u) >> Q_SHIFT] << 16));
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) {
        const int2 x01 = __ldg(reinterpret_cast<const int2*>(qx_w + static_cast<int64_t>(bi) * batch_stride_q));
        int32_t a = acc[bi];
        a = __dp4a(w01, x01.x, a);
        a = __dp4a(w23, x01.y, a);
        acc[bi] = a;
    }

    const uint32_t u4 = (word >> 12) & 0xFFFu;
    const uint32_t u5 = (word >>  8) & 0xFFFu;
    const uint32_t u6 = (word >>  4) & 0xFFFu;
    const uint32_t u7 = word & 0xFFFu;
    carry = word & 0xFFu;
    const int32_t w45 = static_cast<int32_t>(s_cb[(u4 * 0x9E3779B1u) >> Q_SHIFT] | (s_cb[(u5 * 0x9E3779B1u) >> Q_SHIFT] << 16));
    const int32_t w67 = static_cast<int32_t>(s_cb[(u6 * 0x9E3779B1u) >> Q_SHIFT] | (s_cb[(u7 * 0x9E3779B1u) >> Q_SHIFT] << 16));
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) {
        const int2 x23 = __ldg(reinterpret_cast<const int2*>(qx_w + static_cast<int64_t>(bi) * batch_stride_q + 2));
        int32_t a = acc[bi];
        a = __dp4a(w45, x23.x, a);
        a = __dp4a(w67, x23.y, a);
        acc[bi] = a;
    }
}

template <typename T, bool USE_SPLIT_K, bool GK64_U8, int BATCH, int Q_BITS>
__global__ void v13_qtip_dp4a_gemv_kernel(
    const uint32_t* __restrict__ packed_w,   // [num_blk256, num_tiles, 4, 32, 4] uint32
    const void* __restrict__ scales_ptr,     // gk=256: [num_blk256, M_pad] fp16 | gk=64: [num_blk256, M_pad] uint32
    const __half* __restrict__ row_scale,    // gk=64 only: [M_orig] fp16
    const uint32_t* __restrict__ cb_u32,     // [1 << Q_BITS] uint32 (packed int8x2 in low 16 bits!)
    float cb_scale,                          // float scalar (cb_max / 127.0)
    const int32_t* __restrict__ qx_i8,       // [B_total, num_blk256, 64] int32
    const float* __restrict__ x_scale,       // [B_total, num_blk256] float32
    const T* __restrict__ bias,
    T* __restrict__ y_out,
    float* __restrict__ y_split_buf,
    int M_orig, int M_pad, int num_tiles, int num_blk256, int split_k, int B_total, int b_offset
) {
    constexpr int WPC = 4;
    constexpr int CB_SIZE = 1 << Q_BITS;
    constexpr int Q_SHIFT = 32 - Q_BITS;

    __shared__ uint32_t s_cb[CB_SIZE];
    for (int i = threadIdx.x; i < CB_SIZE; i += WPC * WARP_SIZE) {
        s_cb[i] = cb_u32[i];
    }
    __syncthreads();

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

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int blk = blk_start; blk < blk_end; ++blk) {
        const uint4* w4 = w4_base + (static_cast<int64_t>(blk) * num_tiles + tile) * 128;
        const int32_t* qx_blk = qx_base + static_cast<int64_t>(blk) * 64;
        uint32_t carry = 0u;

        if constexpr (!GK64_U8) {
            int32_t acc[BATCH];
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 c_cur = ldg_cs_u4(w4 + q * 32 + lane);
                const int32_t* qx_q = qx_blk + q * 16;
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.x, carry, s_cb, qx_q +  0, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.y, carry, s_cb, qx_q +  4, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.z, carry, s_cb, qx_q +  8, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.w, carry, s_cb, qx_q + 12, batch_stride_q, acc);
            }

            if (valid_row) {
                const __half* sc_f16 = reinterpret_cast<const __half*>(scales_ptr);
                const float ws = __half2float(__ldg(sc_f16 + static_cast<int64_t>(blk) * M_pad + m));
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    float xsc = __ldg(xsc_base + static_cast<int64_t>(bi) * num_blk256 + blk);
                    y_acc[bi] = fmaf(static_cast<float>(acc[bi]), ws * xsc, y_acc[bi]);
                }
            }
        } else {
            const uint32_t* sc_u8 = reinterpret_cast<const uint32_t*>(scales_ptr);
            const uint32_t s4 = __ldg(sc_u8 + static_cast<int64_t>(blk) * M_pad + m);
            uint4 c_cur = ldg_cs_u4(w4 + 0 * 32 + lane);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 c_nxt;
                if (q < 3) c_nxt = ldg_cs_u4(w4 + (q + 1) * 32 + lane);
                int32_t acc[BATCH];
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;
                const int32_t* qx_q = qx_blk + q * 16;
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.x, carry, s_cb, qx_q +  0, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.y, carry, s_cb, qx_q +  4, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.z, carry, s_cb, qx_q +  8, batch_stride_q, acc);
                qtip_dp4a_word16<BATCH, Q_SHIFT>(c_cur.w, carry, s_cb, qx_q + 12, batch_stride_q, acc);
                const float sc_q = static_cast<float>((s4 >> (q * 8)) & 0xFFu);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    float xsc = __ldg(xsc_base + static_cast<int64_t>(bi) * num_blk256 + blk);
                    y_acc[bi] = fmaf(static_cast<float>(acc[bi]), sc_q * xsc, y_acc[bi]);
                }
                if (q < 3) c_cur = c_nxt;
            }
        }
    }

    if (valid_row) {
        const float final_mult = GK64_U8 ? (__half2float(__ldg(row_scale + m)) * cb_scale) : cb_scale;
        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] *= final_mult;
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

template <typename OutT>
__global__ void v13_reduce_splitk_kernel(
    const float* __restrict__ y_split_buf,
    const OutT* __restrict__ bias,
    OutT* __restrict__ y_out,
    int split_k, int B, int M_orig
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M_orig;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) sum += y_split_buf[static_cast<int64_t>(sk) * total + idx];
    if (bias != nullptr) sum += to_f32(bias[idx % M_orig]);
    y_out[idx] = from_f32<OutT>(sum);
}

struct V13Scratch {
    torch::Tensor qx_i8;
    torch::Tensor x_scale;
    torch::Tensor y_split;
    int dev_idx = -1;

    void ensure_x(const torch::Device& dev, int64_t n_qx, int64_t n_xsc) {
        bool chg = (dev_idx != dev.index());
        dev_idx = dev.index();
        if (chg || !qx_i8.defined() || qx_i8.numel() < n_qx)
            qx_i8 = torch::empty({n_qx}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (chg || !x_scale.defined() || x_scale.numel() < n_xsc)
            x_scale = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }

    void ensure_split(const torch::Device& dev, int64_t n_y) {
        if (n_y > 0 && (!y_split.defined() || y_split.device() != dev || y_split.numel() < n_y))
            y_split = torch::empty({n_y}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
};
static V13Scratch g_v13;

static int get_sm_count_v13() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMultiProcessorCount, dev);
        if (cached <= 0) cached = 24;
    }
    return cached;
}

template <typename T, bool GK64_U8, int Q_BITS>
void launch_v13_qtip_typed(
    const torch::Tensor& x,
    const torch::Tensor& packed_w,
    const torch::Tensor& scales_t,
    const c10::optional<torch::Tensor>& row_scale_opt,
    const torch::Tensor& cb_u32,
    float cb_scale,
    const c10::optional<torch::Tensor>& bias,
    torch::Tensor& y_out,
    int M_orig, int K_orig, bool reuse_last_x
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = static_cast<int>(x.size(0));
    const int num_blk256 = static_cast<int>(packed_w.size(0));
    const int num_tiles = static_cast<int>(packed_w.size(1));
    const int M_pad = num_tiles * WARP_M;

    constexpr int WPC = 4;
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    const int num_sms = get_sm_count_v13();
    int split_k = 1;
    if (num_blk256 >= 4 && grid_m < num_sms * 2) {
        int target_ctas = num_sms * 4;
        split_k = min(num_blk256, max(1, (target_ctas + grid_m - 1) / grid_m));
        split_k = max(1, min(split_k, (num_sms >= 100) ? 16 : 5));
    }

    const int64_t n_qx = static_cast<int64_t>(B) * num_blk256 * 64;
    const int64_t n_xsc = static_cast<int64_t>(B) * num_blk256;
    if (!reuse_last_x) {
        g_v13.ensure_x(x.device(), n_qx, n_xsc);
        v13_fwht256_i8_kernel<T><<<dim3(num_blk256, B), WARP_SIZE, 0, stream>>>(
            reinterpret_cast<const T*>(x.data_ptr()),
            g_v13.qx_i8.data_ptr<int32_t>(),
            g_v13.x_scale.data_ptr<float>(),
            K_orig, num_blk256
        );
    }

    const int64_t n_ysp = (split_k > 1) ? static_cast<int64_t>(split_k) * B * M_orig : 0;
    if (split_k > 1) g_v13.ensure_split(x.device(), n_ysp);

    const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed_w.data_ptr());
    const void* sc_ptr = scales_t.data_ptr();
    const __half* rsc = (GK64_U8 && row_scale_opt.has_value() && row_scale_opt->defined())
        ? reinterpret_cast<const __half*>(row_scale_opt->data_ptr()) : nullptr;
    const uint32_t* cb_ptr = reinterpret_cast<const uint32_t*>(cb_u32.data_ptr());
    const int32_t* qx_ptr = g_v13.qx_i8.data_ptr<int32_t>();
    const float* xsc = g_v13.x_scale.data_ptr<float>();
    const T* bias_ptr = (bias.has_value() && bias->defined()) ? reinterpret_cast<const T*>(bias->data_ptr()) : nullptr;
    T* y_ptr = reinterpret_cast<T*>(y_out.data_ptr());
    float* ysp = (split_k > 1) ? g_v13.y_split.data_ptr<float>() : nullptr;

    auto dispatch = [&](auto b_tag, int b_off) {
        constexpr int BS = decltype(b_tag)::value;
        dim3 grid(grid_m, split_k);
        if (split_k == 1)
            v13_qtip_dp4a_gemv_kernel<T, false, GK64_U8, BS, Q_BITS><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw, sc_ptr, rsc, cb_ptr, cb_scale, qx_ptr, xsc, bias_ptr, y_ptr, nullptr, M_orig, M_pad, num_tiles, num_blk256, 1, B, b_off);
        else
            v13_qtip_dp4a_gemv_kernel<T, true, GK64_U8, BS, Q_BITS><<<grid, WPC * WARP_SIZE, 0, stream>>>(
                pw, sc_ptr, rsc, cb_ptr, cb_scale, qx_ptr, xsc, nullptr, nullptr, ysp, M_orig, M_pad, num_tiles, num_blk256, split_k, B, b_off);
    };

    int b_off = 0;
    while (b_off < B) {
        int rem = B - b_off;
        if (rem >= 16)      { dispatch(std::integral_constant<int, 16>{}, b_off); b_off += 16; }
        else if (rem >= 12) { dispatch(std::integral_constant<int, 12>{}, b_off); b_off += 12; }
        else if (rem >= 10) { dispatch(std::integral_constant<int, 10>{}, b_off); b_off += 10; }
        else if (rem >=  8) { dispatch(std::integral_constant<int,  8>{}, b_off); b_off +=  8; }
        else if (rem >=  5) { dispatch(std::integral_constant<int,  5>{}, b_off); b_off +=  5; }
        else if (rem ==  4) { dispatch(std::integral_constant<int,  4>{}, b_off); b_off +=  4; }
        else if (rem ==  3) { dispatch(std::integral_constant<int,  3>{}, b_off); b_off +=  3; }
        else if (rem ==  2) { dispatch(std::integral_constant<int,  2>{}, b_off); b_off +=  2; }
        else                { dispatch(std::integral_constant<int,  1>{}, b_off); b_off +=  1; }
    }

    if (split_k > 1) {
        int total_out = B * M_orig;
        v13_reduce_splitk_kernel<T><<<(total_out + 255) / 256, 256, 0, stream>>>(ysp, bias_ptr, y_ptr, split_k, B, M_orig);
    }
}

torch::Tensor v13_qtip_gk256_forward(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales_f16, torch::Tensor cb_u32, double cb_scale,
    c10::optional<torch::Tensor> bias, int64_t M_orig, int64_t K_orig, bool reuse_last_x
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [B, K] CUDA");
    const int cb_n = static_cast<int>(cb_u32.size(0));
    TORCH_CHECK(cb_n == 512 || cb_n == 1024, "cb_u32 must have length 512 or 1024");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16) {
        if (cb_n == 512) launch_v13_qtip_typed<__nv_bfloat16, false, 9>(x, packed_w, scales_f16, c10::nullopt, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
        else             launch_v13_qtip_typed<__nv_bfloat16, false, 10>(x, packed_w, scales_f16, c10::nullopt, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
    } else {
        if (cb_n == 512) launch_v13_qtip_typed<__half, false, 9>(x, packed_w, scales_f16, c10::nullopt, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
        else             launch_v13_qtip_typed<__half, false, 10>(x, packed_w, scales_f16, c10::nullopt, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
    }
    return y_out;
}

torch::Tensor v13_qtip_gk64_forward(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales_u8, torch::Tensor row_scale, torch::Tensor cb_u32, double cb_scale,
    c10::optional<torch::Tensor> bias, int64_t M_orig, int64_t K_orig, bool reuse_last_x
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be [B, K] CUDA");
    const int cb_n = static_cast<int>(cb_u32.size(0));
    TORCH_CHECK(cb_n == 512 || cb_n == 1024, "cb_u32 must have length 512 or 1024");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16) {
        if (cb_n == 512) launch_v13_qtip_typed<__nv_bfloat16, true, 9>(x, packed_w, scales_u8, row_scale, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
        else             launch_v13_qtip_typed<__nv_bfloat16, true, 10>(x, packed_w, scales_u8, row_scale, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
    } else {
        if (cb_n == 512) launch_v13_qtip_typed<__half, true, 9>(x, packed_w, scales_u8, row_scale, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
        else             launch_v13_qtip_typed<__half, true, 10>(x, packed_w, scales_u8, row_scale, cb_u32, static_cast<float>(cb_scale), bias, y_out, M_orig, K_orig, reuse_last_x);
    }
    return y_out;
}

}  // namespace qlut_v13

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v13_qtip_gk256_forward", &qlut_v13::v13_qtip_gk256_forward, "QuinaryLUT v13 int8x2 __dp4a QTIP-HYB (2.0625 BPW) CUDA GEMV");
    m.def("v13_qtip_gk64_forward",  &qlut_v13::v13_qtip_gk64_forward,  "QuinaryLUT v13 int8x2 __dp4a QTIP-HYB (gk=64 u8) CUDA GEMV");
}
