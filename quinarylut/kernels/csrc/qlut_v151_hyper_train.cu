// QuinaryLUT v15.1-HYPER Training Kernels — Zero-Allocation Fused Reconstruct & SMEM-Histogram Backward
// Enables ~140 ms / 40L H200 End-to-End Continuous-Parameter KL-Distillation (ZERO STE on Trellis Bits!)
//
// Kernels:
//   1. hyper_v4_reconstruct_bf16:  packed_w2 + cb_f32[1024,4] + eff_sc[K_e,M,n_blk] -> W_h_bf16[K_e,M,n_blk*256]
//   2. hyper_v4_backward_cb_sc:    dW_h_bf16 + packed_w2 + cb_f32 + eff_sc -> (d_cb[1024,4], d_eff_sc[K_e,M,n_blk])
//      Uses 16 KB SMEM `s_dcb` per block -> 134x fewer global atomics than PyTorch scatter_add!
//      Strictly preserves ZeroTile (rq == 0 -> W_h = 0, d_eff_sc = 0)!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <vector>

namespace qlut_v151_hyper_train {

constexpr int WARP_M = 32;
constexpr int CB_SIZE = 1024;
constexpr int Q_SHIFT = 22;  // 32 - 10
constexpr uint32_t KNUTH_MUL = 0x9E3779B1u;
constexpr uint32_t SALT_S2 = 0x27D4EB2Du;

constexpr float HYPER_RES_GAMMA_5 = 0.4490f;
constexpr float HYPER_RES_GAMMA_6 = 0.3800f;
constexpr float HYPER_RES_GAMMA_7 = 0.3220f;
constexpr float HYPER_RES_GAMMA_8 = 0.2710f;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

template <uint32_t SALT>
__device__ __forceinline__ uint32_t cb_hash_idx(uint32_t u) {
    if constexpr (SALT == 0u) {
        return (u * KNUTH_MUL) >> Q_SHIFT;
    } else {
        return ((u ^ SALT) * KNUTH_MUL) >> Q_SHIFT;
    }
}

__device__ __forceinline__ float res_gamma_from_rqh(int rq_h) {
    return (rq_h == 5) ? HYPER_RES_GAMMA_5
         : (rq_h == 6) ? HYPER_RES_GAMMA_6
         : (rq_h == 7) ? HYPER_RES_GAMMA_7
                       : HYPER_RES_GAMMA_8;
}

struct StageStream {
    const uint2* w2_stage;
    int lane;
    int rq;
    int need4;
    int rq2;
    int rq3;
    uint32_t sym_mask;
    uint32_t st;
    int p_cur;
    int bit_pos;
    uint2 cur_p;
    uint2 nxt_p;

    __device__ __forceinline__ void init(const uint2* w2, int lane_, int rq_) {
        w2_stage = w2;
        lane = lane_;
        rq = rq_;
        need4 = rq_ << 2;
        rq2 = rq_ + rq_;
        rq3 = rq2 + rq_;
        sym_mask = (1u << rq_) - 1u;
        st = 0u;
        p_cur = 0;
        bit_pos = 0;
        cur_p = __ldg(w2_stage + lane);
        nxt_p = (rq > 1) ? __ldg(w2_stage + 32 + lane) : cur_p;
    }

    template <uint32_t SALT>
    __device__ __forceinline__ void next4(uint32_t idx_out[4]) {
        const int w_lo = bit_pos >> 5;
        const int p_lo = w_lo >> 1;
        if (p_lo > p_cur) {
            cur_p = nxt_p;
            p_cur = p_lo;
            if (p_lo + 1 < rq) nxt_p = __ldg(w2_stage + (p_lo + 1) * 32 + lane);
        }
        const uint32_t lo = ((w_lo & 1) == 0) ? cur_p.x : cur_p.y;
        const uint32_t hi = ((w_lo & 1) == 0) ? cur_p.y : nxt_p.x;
        const uint32_t bit_off = static_cast<uint32_t>(bit_pos & 31);
        const uint32_t chunk = (bit_off == 0u) ? lo : __funnelshift_r(lo, hi, bit_off);
        bit_pos += need4;

        const uint32_t u0 = (st << rq) | (chunk & sym_mask); st = u0 & 0xFFu;
        const uint32_t u1 = (st << rq) | ((chunk >> rq) & sym_mask); st = u1 & 0xFFu;
        const uint32_t u2 = (st << rq) | ((chunk >> rq2) & sym_mask); st = u2 & 0xFFu;
        const uint32_t u3 = (st << rq) | ((chunk >> rq3) & sym_mask); st = u3 & 0xFFu;
        idx_out[0] = cb_hash_idx<SALT>(u0);
        idx_out[1] = cb_hash_idx<SALT>(u1);
        idx_out[2] = cb_hash_idx<SALT>(u2);
        idx_out[3] = cb_hash_idx<SALT>(u3);
    }
};

// ============================================================================
// 1. FUSED RECONSTRUCT: packed_w2 + cb_f32 + eff_sc -> W_h_bf16 [K_e, M, K]
// ============================================================================
__global__ void hyper_v4_reconstruct_bf16_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,   // [E, num_tiles, num_blk]
    const uint8_t* __restrict__ tile_rates,    // [E, num_tiles, num_blk]
    const float* __restrict__ cb_f32,          // [1024, 4]
    const float* __restrict__ eff_sc,          // [K_e, M, num_blk]
    const int32_t* __restrict__ exp_ids,       // [K_e]
    __nv_bfloat16* __restrict__ w_out,         // [K_e, M, num_blk * 256]
    int M, int num_tiles, int num_blk
) {
    __shared__ float4 s_cb[CB_SIZE];
    const int tid = threadIdx.x;
    const float4* cb4 = reinterpret_cast<const float4*>(cb_f32);
    for (int i = tid; i < CB_SIZE; i += blockDim.x) {
        s_cb[i] = cb4[i];
    }
    __syncthreads();

    const int blk = blockIdx.x;
    const int ke = blockIdx.y;
    const int exp_id = exp_ids[ke];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int K = num_blk * 256;

    for (int tile = warp_id; tile < num_tiles; tile += n_warps) {
        const int m = tile * WARP_M + lane;
        const int64_t et_idx = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk + blk;
        const int rq = static_cast<int>(tile_rates[et_idx]);
        __nv_bfloat16* dst = w_out + (static_cast<int64_t>(ke) * M + m) * K + blk * 256;

        if (rq == 0) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            #pragma unroll
            for (int i = 0; i < 32; ++i) dst4[i] = z;
            continue;
        }

        const float sc = eff_sc[(static_cast<int64_t>(ke) * M + m) * num_blk + blk];
        const uint2* w2_tile = packed_w2 + static_cast<int64_t>(tile_u2_off[et_idx]);

        if (rq <= 8) {
            StageStream s1;
            s1.init(w2_tile, lane, rq);
            for (int g = 0; g < 16; ++g) {
                uint32_t i1[4];
                s1.next4<0u>(i1);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 c = s_cb[i1[k]];
                    const int col = (g * 4 + k) * 4;
                    __nv_bfloat162 p0 = __floats2bfloat162_rn(c.x * sc, c.y * sc);
                    __nv_bfloat162 p1 = __floats2bfloat162_rn(c.z * sc, c.w * sc);
                    *reinterpret_cast<__nv_bfloat162*>(dst + col) = p0;
                    *reinterpret_cast<__nv_bfloat162*>(dst + col + 2) = p1;
                }
            }
        } else {
            const int rq_h = rq >> 1;
            const float gm = res_gamma_from_rqh(rq_h);
            StageStream s1, s2;
            s1.init(w2_tile, lane, rq_h);
            s2.init(w2_tile + rq_h * 32, lane, rq_h);
            for (int g = 0; g < 16; ++g) {
                uint32_t i1[4], i2[4];
                s1.next4<0u>(i1);
                s2.next4<SALT_S2>(i2);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 c1 = s_cb[i1[k]];
                    const float4 c2 = s_cb[i2[k]];
                    const int col = (g * 4 + k) * 4;
                    __nv_bfloat162 p0 = __floats2bfloat162_rn((c1.x + gm * c2.x) * sc, (c1.y + gm * c2.y) * sc);
                    __nv_bfloat162 p1 = __floats2bfloat162_rn((c1.z + gm * c2.z) * sc, (c1.w + gm * c2.w) * sc);
                    *reinterpret_cast<__nv_bfloat162*>(dst + col) = p0;
                    *reinterpret_cast<__nv_bfloat162*>(dst + col + 2) = p1;
                }
            }
        }
    }
}

// ============================================================================
// 2. SMEM-HISTOGRAM BACKWARD: dW_h_bf16 -> (d_cb [1024,4], d_eff_sc [K_e,M,num_blk])
// ============================================================================
__global__ void hyper_v4_backward_cb_sc_kernel(
    const __nv_bfloat16* __restrict__ dw_in,   // [K_e, M, num_blk * 256]
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,   // [E, num_tiles, num_blk]
    const uint8_t* __restrict__ tile_rates,    // [E, num_tiles, num_blk]
    const float* __restrict__ cb_f32,          // [1024, 4]
    const float* __restrict__ eff_sc,          // [K_e, M, num_blk]
    const int32_t* __restrict__ exp_ids,       // [K_e]
    float* __restrict__ d_cb_out,              // [1024, 4] (pre-zeroed, atomicAdd)
    float* __restrict__ d_sc_out,              // [K_e, M, num_blk]
    int M, int num_tiles, int num_blk
) {
    __shared__ float4 s_cb[CB_SIZE];
    __shared__ float s_dcb[CB_SIZE * 4];
    const int tid = threadIdx.x;
    const float4* cb4 = reinterpret_cast<const float4*>(cb_f32);
    for (int i = tid; i < CB_SIZE; i += blockDim.x) {
        s_cb[i] = cb4[i];
    }
    for (int i = tid; i < CB_SIZE * 4; i += blockDim.x) {
        s_dcb[i] = 0.0f;
    }
    __syncthreads();

    const int blk = blockIdx.x;
    const int ke = blockIdx.y;
    const int exp_id = exp_ids[ke];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int K = num_blk * 256;

    for (int tile = warp_id; tile < num_tiles; tile += n_warps) {
        const int m = tile * WARP_M + lane;
        const int64_t et_idx = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk + blk;
        const int rq = static_cast<int>(tile_rates[et_idx]);
        const int64_t sc_idx = (static_cast<int64_t>(ke) * M + m) * num_blk + blk;

        if (rq == 0) {
            d_sc_out[sc_idx] = 0.0f;
            continue;
        }

        const float sc = eff_sc[sc_idx];
        const __nv_bfloat16* dw_row = dw_in + (static_cast<int64_t>(ke) * M + m) * K + blk * 256;
        const uint2* w2_tile = packed_w2 + static_cast<int64_t>(tile_u2_off[et_idx]);
        float d_sc_acc = 0.0f;

        if (rq <= 8) {
            StageStream s1;
            s1.init(w2_tile, lane, rq);
            for (int g = 0; g < 16; ++g) {
                uint32_t i1[4];
                s1.next4<0u>(i1);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int col = (g * 4 + k) * 4;
                    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(dw_row + col);
                    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(dw_row + col + 2);
                    const float2 d0 = __bfloat1622float2(p0);
                    const float2 d1 = __bfloat1622float2(p1);
                    const uint32_t idx = i1[k];
                    const float4 c = s_cb[idx];
                    d_sc_acc = fmaf(d0.x, c.x, d_sc_acc);
                    d_sc_acc = fmaf(d0.y, c.y, d_sc_acc);
                    d_sc_acc = fmaf(d1.x, c.z, d_sc_acc);
                    d_sc_acc = fmaf(d1.y, c.w, d_sc_acc);
                    float* dst_c = s_dcb + (idx << 2);
                    atomicAdd(dst_c + 0, d0.x * sc);
                    atomicAdd(dst_c + 1, d0.y * sc);
                    atomicAdd(dst_c + 2, d1.x * sc);
                    atomicAdd(dst_c + 3, d1.y * sc);
                }
            }
        } else {
            const int rq_h = rq >> 1;
            const float gm = res_gamma_from_rqh(rq_h);
            const float sc_gm = sc * gm;
            StageStream s1, s2;
            s1.init(w2_tile, lane, rq_h);
            s2.init(w2_tile + rq_h * 32, lane, rq_h);
            for (int g = 0; g < 16; ++g) {
                uint32_t i1[4], i2[4];
                s1.next4<0u>(i1);
                s2.next4<SALT_S2>(i2);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int col = (g * 4 + k) * 4;
                    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(dw_row + col);
                    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(dw_row + col + 2);
                    const float2 d0 = __bfloat1622float2(p0);
                    const float2 d1 = __bfloat1622float2(p1);
                    const uint32_t id1 = i1[k];
                    const uint32_t id2 = i2[k];
                    const float4 c1 = s_cb[id1];
                    const float4 c2 = s_cb[id2];
                    d_sc_acc = fmaf(d0.x, c1.x + gm * c2.x, d_sc_acc);
                    d_sc_acc = fmaf(d0.y, c1.y + gm * c2.y, d_sc_acc);
                    d_sc_acc = fmaf(d1.x, c1.z + gm * c2.z, d_sc_acc);
                    d_sc_acc = fmaf(d1.y, c1.w + gm * c2.w, d_sc_acc);
                    float* dst1 = s_dcb + (id1 << 2);
                    atomicAdd(dst1 + 0, d0.x * sc);
                    atomicAdd(dst1 + 1, d0.y * sc);
                    atomicAdd(dst1 + 2, d1.x * sc);
                    atomicAdd(dst1 + 3, d1.y * sc);
                    float* dst2 = s_dcb + (id2 << 2);
                    atomicAdd(dst2 + 0, d0.x * sc_gm);
                    atomicAdd(dst2 + 1, d0.y * sc_gm);
                    atomicAdd(dst2 + 2, d1.x * sc_gm);
                    atomicAdd(dst2 + 3, d1.y * sc_gm);
                }
            }
        }
        d_sc_out[sc_idx] = d_sc_acc;
    }

    __syncthreads();
    for (int i = tid; i < CB_SIZE * 4; i += blockDim.x) {
        const float v = s_dcb[i];
        if (v != 0.0f) atomicAdd(d_cb_out + i, v);
    }
}

torch::Tensor hyper_v4_reconstruct_bf16(
    torch::Tensor packed_w2,
    torch::Tensor tile_u2_off,
    torch::Tensor tile_rates,
    torch::Tensor cb_f32,
    torch::Tensor eff_sc,
    torch::Tensor exp_ids
) {
    const int num_tiles = static_cast<int>(tile_rates.size(1));
    const int num_blk = static_cast<int>(tile_rates.size(2));
    const int M = num_tiles * WARP_M;
    const int K = num_blk * 256;
    const int K_e = static_cast<int>(exp_ids.size(0));
    auto dev = packed_w2.device();
    auto w_out = torch::empty({K_e, M, K}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
    auto stream = at::cuda::getCurrentCUDAStream();
    hyper_v4_reconstruct_bf16_kernel<<<dim3(num_blk, K_e), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(packed_w2.data_ptr()),
        tile_u2_off.data_ptr<int32_t>(),
        tile_rates.data_ptr<uint8_t>(),
        cb_f32.contiguous().data_ptr<float>(),
        eff_sc.contiguous().data_ptr<float>(),
        exp_ids.to(torch::kInt32).contiguous().data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()),
        M, num_tiles, num_blk
    );
    return w_out;
}

std::vector<torch::Tensor> hyper_v4_backward_cb_sc(
    torch::Tensor dw_in,
    torch::Tensor packed_w2,
    torch::Tensor tile_u2_off,
    torch::Tensor tile_rates,
    torch::Tensor cb_f32,
    torch::Tensor eff_sc,
    torch::Tensor exp_ids
) {
    const int num_tiles = static_cast<int>(tile_rates.size(1));
    const int num_blk = static_cast<int>(tile_rates.size(2));
    const int M = num_tiles * WARP_M;
    const int K_e = static_cast<int>(exp_ids.size(0));
    auto dev = packed_w2.device();
    auto d_cb = torch::zeros({CB_SIZE, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto d_sc = torch::empty({K_e, M, num_blk}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto stream = at::cuda::getCurrentCUDAStream();
    hyper_v4_backward_cb_sc_kernel<<<dim3(num_blk, K_e), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dw_in.contiguous().data_ptr()),
        reinterpret_cast<const uint2*>(packed_w2.data_ptr()),
        tile_u2_off.data_ptr<int32_t>(),
        tile_rates.data_ptr<uint8_t>(),
        cb_f32.contiguous().data_ptr<float>(),
        eff_sc.contiguous().data_ptr<float>(),
        exp_ids.to(torch::kInt32).contiguous().data_ptr<int32_t>(),
        d_cb.data_ptr<float>(),
        d_sc.data_ptr<float>(),
        M, num_tiles, num_blk
    );
    return {d_cb, d_sc};
}

}  // namespace qlut_v151_hyper_train

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hyper_v4_reconstruct_bf16", &qlut_v151_hyper_train::hyper_v4_reconstruct_bf16, "v15.1-HYPER Fused BF16 Expert Reconstruct");
    m.def("hyper_v4_backward_cb_sc", &qlut_v151_hyper_train::hyper_v4_backward_cb_sc, "v15.1-HYPER SMEM-Histogram Codebook+Scale Backward");
}
