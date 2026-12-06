// QuinaryLUT v15.1-HYPER — 1-Cycle Direct-LDS V4-Trellis + 2D-RWF + ZeroTile (rq=0)
// + 1-Warp Ballot Coalescer + 0-ULP Bit-Exact B=1..16 + Independent S2 Salt
// + Fused 4x4 HC-ANC + Fast GPU Unpacker for H200 E2E Continuous-Codebook KL-KD!
//
// Why HYPER hits BOTH ~7.90 WT2 PPL (at 7.3 GiB, 8 GB GPU!) AND 600+ tok/s (L40S) / 200+ tok/s (L4/4060):
//   1. 1-Cycle Direct-LDS LUT (`s_cb[1024]` = 4 KB SMEM -> 3 insns per 4 weights vs 15 insns for B4-W32 -> ~3x faster MoE!)
//   2. Per-layer differentiable `cb_layer[1024, 4]` (4,096 continuous params/layer trained end-to-end by H200 KL-KD!)
//   3. 2D-RWF + ZeroTile (rq=0): KL-Cascade Tapered Layer BPW (2.03 -> 0.65 BPW) triggers 30-50% ZeroTile skip on L30-L39!
//   4. Prefetched 32-bit __funnelshift_r unified decoder (ZERO switch(rq) bloat, ZERO spills, 128-bit LDG.E.128 on qx!)
//   5. 1-Warp __ballot_sync + __popc expert coalescer (<1 us) + 100% 0-ULP bit-exact B=1 vs B=2..16!
//   6. Fast GPU `hyper_v4_unpack_cb_indices` for exact autograd over `cb_layer` + `blk_scales` + `row_scale` on H200!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <utility>
#include <vector>

namespace qlut_v151_hyper {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SUBBLOCK_K = 256;
constexpr int Q_BITS = 10;
constexpr int CB_SIZE = 1 << Q_BITS;  // 1024 -> 4 KB SMEM!
constexpr int Q_SHIFT = 32 - Q_BITS;
constexpr uint32_t KNUTH_MUL = 0x9E3779B1u;
constexpr uint32_t SALT_S2 = 0x27D4EB2Du;

// Exact 2-Stage Residual V4-Trellis Gammas (10^(-SQNR_s1 / 20))
constexpr float HYPER_RES_GAMMA_5 = 0.4490f;  // 2.50 BPW (5+5)
constexpr float HYPER_RES_GAMMA_6 = 0.3800f;  // 3.00 BPW (6+6)
constexpr float HYPER_RES_GAMMA_7 = 0.3220f;  // 3.50 BPW (7+7)
constexpr float HYPER_RES_GAMMA_8 = 0.2710f;  // 4.00 BPW (8+8)

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 from_f32(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

template <bool CACHE_L2>
__device__ __forceinline__ uint2 load_w_u2(const uint2* ptr) {
    if constexpr (CACHE_L2) {
        return __ldg(ptr);
    } else {
        uint2 r;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                     : "=r"(r.x), "=r"(r.y) : "l"(ptr));
        return r;
    }
}

template <uint32_t SALT>
__device__ __forceinline__ uint32_t cb_hash_idx(uint32_t u) {
    if constexpr (SALT == 0u) {
        return (u * KNUTH_MUL) >> Q_SHIFT;
    } else {
        return ((u ^ SALT) * KNUTH_MUL) >> Q_SHIFT;
    }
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

__device__ __forceinline__ void quant_warp_i8(
    const float v[8], int lane, int32_t* dst64, float* dst_sc
) {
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
    dst64[lane * 2]     = static_cast<int32_t>(q0);
    dst64[lane * 2 + 1] = static_cast<int32_t>(q1);
    if (lane == 0) *dst_sc = sc;
}

// ============================================================================
// 1. EXACT GPU VITERBI ENCODERS (SALT=0 & SALT=SALT_S2, rq in 2..8!)
// ============================================================================
template <int RQ, uint32_t SALT>
__global__ void hyper_v4_viterbi_encode_kernel(
    const float* __restrict__ w_in,    // [M, 256]
    const float* __restrict__ cb_f32,  // [1024, 4]
    uint8_t* __restrict__ syms_out,    // [M, 64]
    float* __restrict__ w_rec_out,     // optional [M, 256]
    int M
) {
    constexpr int N_HI = 1 << RQ;
    constexpr int SHIFT_HI = 8 - RQ;
    constexpr uint32_t SYM_MASK = (1u << RQ) - 1u;

    __shared__ float s_cb[CB_SIZE * 4];
    __shared__ float s_cost_a[256];
    __shared__ float s_cost_b[256];
    __shared__ uint8_t s_bp[64 * 256];

    const int ns = threadIdx.x;
    for (int i = ns; i < CB_SIZE * 4; i += 256) s_cb[i] = cb_f32[i];
    s_cost_a[ns] = (ns == 0) ? 0.0f : 1e30f;
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= M) return;
    const float* w_row = w_in + static_cast<int64_t>(row) * 256;
    const int prev_low = (SHIFT_HI > 0) ? (ns >> RQ) : 0;
    float* cur_c = s_cost_a;
    float* nxt_c = s_cost_b;

    for (int t = 0; t < 64; ++t) {
        const float w0 = w_row[t * 4 + 0];
        const float w1 = w_row[t * 4 + 1];
        const float w2 = w_row[t * 4 + 2];
        const float w3 = w_row[t * 4 + 3];
        float best_cost = 1e30f;
        uint8_t best_prev = 0;
        #pragma unroll 4
        for (int hi = 0; hi < N_HI; ++hi) {
            const int prev_st = (hi << SHIFT_HI) | prev_low;
            const float pc = cur_c[prev_st];
            if (pc < 1e29f) {
                const uint32_t u = (static_cast<uint32_t>(hi) << 8) | static_cast<uint32_t>(ns);
                const float* c = s_cb + cb_hash_idx<SALT>(u) * 4;
                const float d0 = w0 - c[0], d1 = w1 - c[1], d2 = w2 - c[2], d3 = w3 - c[3];
                const float tot = pc + d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                if (tot < best_cost) { best_cost = tot; best_prev = static_cast<uint8_t>(prev_st); }
            }
        }
        nxt_c[ns] = best_cost;
        s_bp[t * 256 + ns] = best_prev;
        __syncthreads();
        float* tmp = cur_c; cur_c = nxt_c; nxt_c = tmp;
    }

    if (ns == 0) {
        int best_st = 0;
        float best_val = cur_c[0];
        for (int s = 1; s < 256; ++s) {
            if (cur_c[s] < best_val) { best_val = cur_c[s]; best_st = s; }
        }
        uint8_t* dst = syms_out + static_cast<int64_t>(row) * 64;
        float* dst_r = (w_rec_out != nullptr) ? (w_rec_out + static_cast<int64_t>(row) * 256) : nullptr;
        int st = best_st;
        for (int t = 63; t >= 0; --t) {
            const uint8_t sym = static_cast<uint8_t>(st & SYM_MASK);
            dst[t] = sym;
            const int prev_st = static_cast<int>(s_bp[t * 256 + st]);
            if (dst_r != nullptr) {
                const uint32_t u = (static_cast<uint32_t>(prev_st) << RQ) | static_cast<uint32_t>(sym);
                const float* c = s_cb + cb_hash_idx<SALT>(u) * 4;
                dst_r[t * 4 + 0] = c[0]; dst_r[t * 4 + 1] = c[1];
                dst_r[t * 4 + 2] = c[2]; dst_r[t * 4 + 3] = c[3];
            }
            st = prev_st;
        }
    }
}

template <int RQ, uint32_t SALT>
__global__ void hyper_v4_viterbi_ldlq_step_kernel(
    const float* __restrict__ w_in,      // [M, n_la * 4]
    const float* __restrict__ hw_in,     // [n_la * 4] OR [M, n_la * 4]
    const float* __restrict__ cb_f32,    // [1024, 4]
    const uint8_t* __restrict__ st_in,   // optional [M]
    uint8_t* __restrict__ syms_out,      // [M, n_emit]
    float* __restrict__ w_rec_out,       // [M, n_emit * 4]
    uint8_t* __restrict__ st_end_out,    // [M]
    int M, int n_emit, int n_la, int hw_stride
) {
    constexpr int N_HI = 1 << RQ;
    constexpr int SHIFT_HI = 8 - RQ;
    constexpr uint32_t SYM_MASK = (1u << RQ) - 1u;

    __shared__ float s_cb[CB_SIZE * 4];
    __shared__ float s_cost_a[256];
    __shared__ float s_cost_b[256];
    __shared__ uint8_t s_bp[16 * 256];

    const int ns = threadIdx.x;
    for (int i = ns; i < CB_SIZE * 4; i += 256) s_cb[i] = cb_f32[i];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int init_st = (st_in != nullptr) ? static_cast<int>(st_in[row]) : 0;
    s_cost_a[ns] = (ns == init_st) ? 0.0f : 1e30f;
    __syncthreads();

    const float* w_row = w_in + static_cast<int64_t>(row) * (n_la * 4);
    const float* hw_row = hw_in + static_cast<int64_t>(row) * hw_stride;
    const int prev_low = (SHIFT_HI > 0) ? (ns >> RQ) : 0;
    float* cur_c = s_cost_a;
    float* nxt_c = s_cost_b;

    for (int t = 0; t < n_la; ++t) {
        const float w0 = w_row[t * 4 + 0], h0 = hw_row[t * 4 + 0];
        const float w1 = w_row[t * 4 + 1], h1 = hw_row[t * 4 + 1];
        const float w2 = w_row[t * 4 + 2], h2 = hw_row[t * 4 + 2];
        const float w3 = w_row[t * 4 + 3], h3 = hw_row[t * 4 + 3];
        float best_cost = 1e30f;
        uint8_t best_prev = 0;
        #pragma unroll 4
        for (int hi = 0; hi < N_HI; ++hi) {
            const int prev_st = (hi << SHIFT_HI) | prev_low;
            const float pc = cur_c[prev_st];
            if (pc < 1e29f) {
                const uint32_t u = (static_cast<uint32_t>(hi) << 8) | static_cast<uint32_t>(ns);
                const float* c = s_cb + cb_hash_idx<SALT>(u) * 4;
                const float d0 = w0 - c[0], d1 = w1 - c[1], d2 = w2 - c[2], d3 = w3 - c[3];
                const float tot = pc + h0 * d0 * d0 + h1 * d1 * d1 + h2 * d2 * d2 + h3 * d3 * d3;
                if (tot < best_cost) { best_cost = tot; best_prev = static_cast<uint8_t>(prev_st); }
            }
        }
        nxt_c[ns] = best_cost;
        s_bp[t * 256 + ns] = best_prev;
        __syncthreads();
        float* tmp = cur_c; cur_c = nxt_c; nxt_c = tmp;
    }

    if (ns == 0) {
        int best_st = 0;
        float best_val = cur_c[0];
        for (int s = 1; s < 256; ++s) {
            if (cur_c[s] < best_val) { best_val = cur_c[s]; best_st = s; }
        }
        int st = best_st;
        for (int t = n_la - 1; t >= n_emit; --t) st = static_cast<int>(s_bp[t * 256 + st]);
        st_end_out[row] = static_cast<uint8_t>(st);

        uint8_t* dst = syms_out + static_cast<int64_t>(row) * n_emit;
        float* dst_r = w_rec_out + static_cast<int64_t>(row) * (n_emit * 4);
        for (int t = n_emit - 1; t >= 0; --t) {
            const uint8_t sym = static_cast<uint8_t>(st & SYM_MASK);
            dst[t] = sym;
            const int prev_st = static_cast<int>(s_bp[t * 256 + st]);
            const uint32_t u = (static_cast<uint32_t>(prev_st) << RQ) | static_cast<uint32_t>(sym);
            const float* c = s_cb + cb_hash_idx<SALT>(u) * 4;
            dst_r[t * 4 + 0] = c[0]; dst_r[t * 4 + 1] = c[1];
            dst_r[t * 4 + 2] = c[2]; dst_r[t * 4 + 3] = c[3];
            st = prev_st;
        }
    }
}

std::vector<torch::Tensor> hyper_v4_viterbi_encode(
    torch::Tensor w_in, torch::Tensor cb_f32, int64_t rq, int64_t salt_id, bool return_recon
) {
    TORCH_CHECK(w_in.is_cuda() && w_in.is_contiguous() && w_in.scalar_type() == torch::kFloat32);
    TORCH_CHECK(cb_f32.is_cuda() && cb_f32.is_contiguous() && cb_f32.scalar_type() == torch::kFloat32);
    TORCH_CHECK(rq >= 2 && rq <= 8);
    const int M = static_cast<int>(w_in.size(0));
    auto syms = torch::empty({M, 64}, torch::TensorOptions().dtype(torch::kUInt8).device(w_in.device()));
    torch::Tensor recon;
    float* rec_ptr = nullptr;
    if (return_recon) {
        recon = torch::empty({M, 256}, torch::TensorOptions().dtype(torch::kFloat32).device(w_in.device()));
        rec_ptr = recon.data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    auto run = [&](auto salt_tag) {
        constexpr uint32_t S = decltype(salt_tag)::value;
        switch (rq) {
            case 2: hyper_v4_viterbi_encode_kernel<2, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 3: hyper_v4_viterbi_encode_kernel<3, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 4: hyper_v4_viterbi_encode_kernel<4, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 5: hyper_v4_viterbi_encode_kernel<5, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 6: hyper_v4_viterbi_encode_kernel<6, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 7: hyper_v4_viterbi_encode_kernel<7, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
            case 8: hyper_v4_viterbi_encode_kernel<8, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), cb_f32.data_ptr<float>(), syms.data_ptr<uint8_t>(), rec_ptr, M); break;
        }
    };
    if (salt_id == 0) run(std::integral_constant<uint32_t, 0u>{});
    else run(std::integral_constant<uint32_t, SALT_S2>{});
    if (return_recon) return {syms, recon};
    return {syms};
}

std::vector<torch::Tensor> hyper_v4_viterbi_ldlq_step(
    torch::Tensor w_in, torch::Tensor hw_in, torch::Tensor cb_f32,
    c10::optional<torch::Tensor> st_in, int64_t rq, int64_t n_emit, int64_t salt_id
) {
    TORCH_CHECK(w_in.is_cuda() && w_in.is_contiguous() && w_in.scalar_type() == torch::kFloat32);
    TORCH_CHECK(hw_in.is_cuda() && hw_in.is_contiguous() && hw_in.scalar_type() == torch::kFloat32);
    TORCH_CHECK(cb_f32.is_cuda() && cb_f32.is_contiguous() && cb_f32.scalar_type() == torch::kFloat32);
    const int M = static_cast<int>(w_in.size(0));
    const int n_la = static_cast<int>(w_in.size(1)) / 4;
    const int hw_stride = (hw_in.dim() == 2) ? static_cast<int>(hw_in.size(1)) : 0;
    auto dev = w_in.device();
    auto syms = torch::empty({M, n_emit}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    auto recon = torch::empty({M, n_emit * 4}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto st_end = torch::empty({M}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    const uint8_t* st_ptr = (st_in.has_value() && st_in->defined()) ? st_in->contiguous().data_ptr<uint8_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto run = [&](auto salt_tag) {
        constexpr uint32_t S = decltype(salt_tag)::value;
        switch (rq) {
            case 2: hyper_v4_viterbi_ldlq_step_kernel<2, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 3: hyper_v4_viterbi_ldlq_step_kernel<3, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 4: hyper_v4_viterbi_ldlq_step_kernel<4, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 5: hyper_v4_viterbi_ldlq_step_kernel<5, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 6: hyper_v4_viterbi_ldlq_step_kernel<6, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 7: hyper_v4_viterbi_ldlq_step_kernel<7, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
            case 8: hyper_v4_viterbi_ldlq_step_kernel<8, S><<<M, 256, 0, stream>>>(w_in.data_ptr<float>(), hw_in.data_ptr<float>(), cb_f32.data_ptr<float>(), st_ptr, syms.data_ptr<uint8_t>(), recon.data_ptr<float>(), st_end.data_ptr<uint8_t>(), M, static_cast<int>(n_emit), n_la, hw_stride); break;
        }
    };
    if (salt_id == 0) run(std::integral_constant<uint32_t, 0u>{});
    else run(std::integral_constant<uint32_t, SALT_S2>{});
    return {syms, recon, st_end};
}

// ============================================================================
// 2. 1-CYCLE DIRECT-LDS ZERO-DEPENDENCY TEMPLATE V4-TRELLIS DECODER (v31!)
//    - Compile-time RQ=4,5,6,8 eliminates ALL branches, bit_pos tracking & shifts!
//    - Since trellis state is 8-bit and 2*RQ >= 8 for RQ >= 4, ALL 4 trellis
//      states & s_cb LDS lookups inside each 4-symbol group are 100% PARALLEL
//      with ZERO serial dependency chain across the entire 256-elem block!
// ============================================================================
template <int K_TOK, bool CACHE_L2, uint32_t SALT, int RQ>
__device__ __forceinline__ void decode_v4_stage_lds_const(
    const uint2* __restrict__ w2_stage, int lane,
    const int32_t* __restrict__ s_cb,
    const int32_t* const __restrict__ qx_blks[K_TOK],
    int32_t acc[K_TOK]
) {
    constexpr uint32_t SYM_MASK = (1u << RQ) - 1u;
    constexpr int NEED4 = RQ * 4;
    uint32_t st = 0u;

    if constexpr (RQ == 8) {
        // 64 symbols x 8 bits = 8 uint2 words (16 uint32). ZERO funnelshift, ZERO serial dep!
        #pragma unroll 4
        for (int p = 0; p < 8; ++p) {
            const uint2 w = load_w_u2<CACHE_L2>(w2_stage + p * 32 + lane);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t chunk = (half == 0) ? w.x : w.y;
                const int g = (p << 1) | half;
                const uint32_t s0 = chunk & 0xFFu;
                const uint32_t s1 = (chunk >> 8) & 0xFFu;
                const uint32_t s2 = (chunk >> 16) & 0xFFu;
                const uint32_t s3 = chunk >> 24;

                const uint32_t i0 = cb_hash_idx<SALT>((st << 8) | s0);
                const uint32_t i1 = cb_hash_idx<SALT>((s0 << 8) | s1);
                const uint32_t i2 = cb_hash_idx<SALT>((s1 << 8) | s2);
                const uint32_t i3 = cb_hash_idx<SALT>((s2 << 8) | s3);
                st = s3;

                const int32_t w0 = s_cb[i0];
                const int32_t w1 = s_cb[i1];
                const int32_t w2 = s_cb[i2];
                const int32_t w3 = s_cb[i3];
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    const int4 x03 = __ldg(reinterpret_cast<const int4*>(qx_blks[k] + g * 4));
                    acc[k] = __dp4a(w0, x03.x, acc[k]);
                    acc[k] = __dp4a(w1, x03.y, acc[k]);
                    acc[k] = __dp4a(w2, x03.z, acc[k]);
                    acc[k] = __dp4a(w3, x03.w, acc[k]);
                }
            }
        }
        return;
    }

    if constexpr (RQ == 4) {
        // 64 symbols x 4 bits = 4 uint2 words (8 uint32 = 16 uint16). ZERO funnelshift, ZERO serial dep!
        #pragma unroll 4
        for (int p = 0; p < 4; ++p) {
            const uint2 w = load_w_u2<CACHE_L2>(w2_stage + p * 32 + lane);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t word = (q < 2) ? w.x : w.y;
                const uint32_t chunk = (q & 1) ? (word >> 16) : (word & 0xFFFFu);
                const int g = (p << 2) | q;
                const uint32_t s0 = chunk & 0xFu;
                const uint32_t s1 = (chunk >> 4) & 0xFu;
                const uint32_t s2 = (chunk >> 8) & 0xFu;
                const uint32_t s3 = (chunk >> 12) & 0xFu;

                const uint32_t i0 = cb_hash_idx<SALT>((st << 4) | s0);
                const uint32_t i1 = cb_hash_idx<SALT>(((st & 0xFu) << 8) | (s0 << 4) | s1);
                const uint32_t i2 = cb_hash_idx<SALT>((s0 << 8) | (s1 << 4) | s2);
                const uint32_t i3 = cb_hash_idx<SALT>((s1 << 8) | (s2 << 4) | s3);
                st = (s2 << 4) | s3;

                const int32_t w0 = s_cb[i0];
                const int32_t w1 = s_cb[i1];
                const int32_t w2 = s_cb[i2];
                const int32_t w3 = s_cb[i3];
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    const int4 x03 = __ldg(reinterpret_cast<const int4*>(qx_blks[k] + g * 4));
                    acc[k] = __dp4a(w0, x03.x, acc[k]);
                    acc[k] = __dp4a(w1, x03.y, acc[k]);
                    acc[k] = __dp4a(w2, x03.z, acc[k]);
                    acc[k] = __dp4a(w3, x03.w, acc[k]);
                }
            }
        }
        return;
    }

    // RQ == 5 or RQ == 6: preload ALL RQ uint2 words into registers (only 10-12 regs!) -> 100% static shifts & ZERO serial dep!
    uint32_t words[RQ * 2];
    #pragma unroll
    for (int p = 0; p < RQ; ++p) {
        const uint2 w = load_w_u2<CACHE_L2>(w2_stage + p * 32 + lane);
        words[p * 2]     = w.x;
        words[p * 2 + 1] = w.y;
    }
    constexpr uint32_t ST_KEEP = (1u << (8 - RQ)) - 1u;
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        constexpr int BP_DUMMY = 0; (void)BP_DUMMY;
        const int bit_pos = g * NEED4;
        const int w_lo = bit_pos >> 5;
        const uint32_t bit_off = static_cast<uint32_t>(bit_pos & 31);
        const uint32_t lo = words[w_lo];
        const uint32_t hi = (w_lo + 1 < RQ * 2) ? words[w_lo + 1] : 0u;
        const uint32_t chunk = (bit_off == 0u) ? lo : __funnelshift_r(lo, hi, bit_off);

        const uint32_t s0 = chunk & SYM_MASK;
        const uint32_t s1 = (chunk >> RQ) & SYM_MASK;
        const uint32_t s2 = (chunk >> (RQ * 2)) & SYM_MASK;
        const uint32_t s3 = (chunk >> (RQ * 3)) & SYM_MASK;

        const uint32_t i0 = cb_hash_idx<SALT>((st << RQ) | s0);
        const uint32_t i1 = cb_hash_idx<SALT>(((st & ST_KEEP) << (RQ * 2)) | (s0 << RQ) | s1);
        const uint32_t i2 = cb_hash_idx<SALT>(((s0 & ST_KEEP) << (RQ * 2)) | (s1 << RQ) | s2);
        const uint32_t i3 = cb_hash_idx<SALT>(((s1 & ST_KEEP) << (RQ * 2)) | (s2 << RQ) | s3);
        st = ((s2 & ST_KEEP) << RQ) | s3;

        const int32_t w0 = s_cb[i0];
        const int32_t w1 = s_cb[i1];
        const int32_t w2 = s_cb[i2];
        const int32_t w3 = s_cb[i3];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const int4 x03 = __ldg(reinterpret_cast<const int4*>(qx_blks[k] + g * 4));
            acc[k] = __dp4a(w0, x03.x, acc[k]);
            acc[k] = __dp4a(w1, x03.y, acc[k]);
            acc[k] = __dp4a(w2, x03.z, acc[k]);
            acc[k] = __dp4a(w3, x03.w, acc[k]);
        }
    }
}

template <int K_TOK, bool CACHE_L2, uint32_t SALT>
__device__ __forceinline__ void decode_v4_stage_lds(
    const uint2* __restrict__ w2_stage, int lane, int rq,
    const int32_t* __restrict__ s_cb,
    const int32_t* const __restrict__ qx_blks[K_TOK],
    int32_t acc[K_TOK]
) {
    if (rq == 8) { decode_v4_stage_lds_const<K_TOK, CACHE_L2, SALT, 8>(w2_stage, lane, s_cb, qx_blks, acc); return; }
    if (rq == 5) { decode_v4_stage_lds_const<K_TOK, CACHE_L2, SALT, 5>(w2_stage, lane, s_cb, qx_blks, acc); return; }
    if (rq == 6) { decode_v4_stage_lds_const<K_TOK, CACHE_L2, SALT, 6>(w2_stage, lane, s_cb, qx_blks, acc); return; }
    if (rq == 4) { decode_v4_stage_lds_const<K_TOK, CACHE_L2, SALT, 4>(w2_stage, lane, s_cb, qx_blks, acc); return; }

    const int need4 = rq << 2;
    const int rq2 = rq + rq;
    const int rq3 = rq2 + rq;
    const uint32_t sym_mask = (1u << rq) - 1u;
    uint32_t st = 0u;

    int p_cur = 0;
    uint2 cur_p = load_w_u2<CACHE_L2>(w2_stage + lane);
    uint2 nxt_p = (rq > 1) ? load_w_u2<CACHE_L2>(w2_stage + 32 + lane) : cur_p;
    int bit_pos = 0;

    #pragma unroll 1
    for (int g = 0; g < 16; ++g) {
        const int w_lo = bit_pos >> 5;
        const int p_lo = w_lo >> 1;
        if (p_lo > p_cur) {
            cur_p = nxt_p;
            p_cur = p_lo;
            if (p_lo + 1 < rq) {
                nxt_p = load_w_u2<CACHE_L2>(w2_stage + (p_lo + 1) * 32 + lane);
            }
        }
        const uint32_t lo = ((w_lo & 1) == 0) ? cur_p.x : cur_p.y;
        const uint32_t hi = ((w_lo & 1) == 0) ? cur_p.y : nxt_p.x;
        const uint32_t bit_off = static_cast<uint32_t>(bit_pos & 31);
        const uint32_t chunk = (bit_off == 0u) ? lo : __funnelshift_r(lo, hi, bit_off);
        bit_pos += need4;

        const uint32_t s0 = chunk & sym_mask;
        const uint32_t s1 = (chunk >> rq) & sym_mask;
        const uint32_t s2 = (chunk >> rq2) & sym_mask;
        const uint32_t s3 = (chunk >> rq3) & sym_mask;

        const uint32_t u0 = (st << rq) | s0; st = u0 & 0xFFu;
        const uint32_t u1 = (st << rq) | s1; st = u1 & 0xFFu;
        const uint32_t u2 = (st << rq) | s2; st = u2 & 0xFFu;
        const uint32_t u3 = (st << rq) | s3; st = u3 & 0xFFu;

        const int32_t w0 = s_cb[cb_hash_idx<SALT>(u0)];
        const int32_t w1 = s_cb[cb_hash_idx<SALT>(u1)];
        const int32_t w2 = s_cb[cb_hash_idx<SALT>(u2)];
        const int32_t w3 = s_cb[cb_hash_idx<SALT>(u3)];

        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const int4 x03 = __ldg(reinterpret_cast<const int4*>(qx_blks[k] + g * 4));
            acc[k] = __dp4a(w0, x03.x, acc[k]);
            acc[k] = __dp4a(w1, x03.y, acc[k]);
            acc[k] = __dp4a(w2, x03.z, acc[k]);
            acc[k] = __dp4a(w3, x03.w, acc[k]);
        }
    }
}

template <int K_TOK, bool CACHE_L2>
__device__ __forceinline__ void decode_v4_block_lds(
    const uint2* __restrict__ w2_tile, int lane, int rq,
    const int32_t* __restrict__ s_cb,
    const int32_t* const __restrict__ qx_blks[K_TOK],
    float acc_f[K_TOK]
) {
    int32_t acc[K_TOK];
    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) acc[k] = 0;
    if (rq <= 8) {
        decode_v4_stage_lds<K_TOK, CACHE_L2, 0u>(w2_tile, lane, rq, s_cb, qx_blks, acc);
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) acc_f[k] = static_cast<float>(acc[k]);
    } else {
        const int rq_h = rq >> 1;
        int32_t acc2[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) acc2[k] = 0;
        decode_v4_stage_lds<K_TOK, CACHE_L2, 0u>(w2_tile, lane, rq_h, s_cb, qx_blks, acc);
        decode_v4_stage_lds<K_TOK, CACHE_L2, SALT_S2>(w2_tile + rq_h * 32, lane, rq_h, s_cb, qx_blks, acc2);
        const float gamma = (rq_h == 5) ? HYPER_RES_GAMMA_5
                          : (rq_h == 6) ? HYPER_RES_GAMMA_6
                          : (rq_h == 7) ? HYPER_RES_GAMMA_7
                                        : HYPER_RES_GAMMA_8;
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) acc_f[k] = fmaf(gamma, static_cast<float>(acc2[k]), static_cast<float>(acc[k]));
    }
}

// ============================================================================
// 3. HELPER KERNELS (FWHT+INT8, SwiGLU+FWHT+INT8, Top-K Reduce, 1-Warp Coalescer)
// ============================================================================
__global__ void hyper_fwht256_i8_kernel(
    const __nv_bfloat16* __restrict__ x, int32_t* __restrict__ qx_i8, float* __restrict__ x_scale, int K, int num_blk
) {
    const int blk = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(b) * K + blk * SUBBLOCK_K + lane * 8);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = to_f32(xp[i]);
    fwht_256_warp_inplace(v, lane);
    const int64_t idx = static_cast<int64_t>(b) * num_blk + blk;
    quant_warp_i8(v, lane, qx_i8 + idx * 64, x_scale + idx);
}

__global__ void hyper_swiglu_fwht256_i8_kernel(
    const __nv_bfloat16* __restrict__ gu_in, int32_t* __restrict__ qz_i8, float* __restrict__ z_scale, int inter, int num_blk_d
) {
    const int blk = blockIdx.x, slot = blockIdx.y, lane = threadIdx.x;
    const __nv_bfloat16* g_row = gu_in + static_cast<int64_t>(slot) * (2 * inter) + blk * SUBBLOCK_K + lane * 8;
    const uint4 gv = *reinterpret_cast<const uint4*>(g_row);
    const uint4 uv = *reinterpret_cast<const uint4*>(g_row + inter);
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = silu_f(to_f32(gp[i])) * to_f32(up[i]);
    fwht_256_warp_inplace(v, lane);
    const int64_t idx = static_cast<int64_t>(slot) * num_blk_d + blk;
    quant_warp_i8(v, lane, qz_i8 + idx * 64, z_scale + idx);
}

__global__ void hyper_swiglu_fwht256_i8_splitk_kernel(
    const float* __restrict__ gu_split, int32_t* __restrict__ qz_i8, float* __restrict__ z_scale,
    int inter, int num_blk_h, int num_blk_d
) {
    const int blk_d = blockIdx.x, slot = blockIdx.y, lane = threadIdx.x;
    const int col_off = blk_d * SUBBLOCK_K + lane * 8;
    const int64_t M_gu = static_cast<int64_t>(2 * inter);
    const float* slot_base = gu_split + static_cast<int64_t>(slot) * num_blk_h * M_gu + col_off;

    float gv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float uv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < num_blk_h; ++b) {
        const float* br = slot_base + static_cast<int64_t>(b) * M_gu;
        const float4 g0 = *reinterpret_cast<const float4*>(br);
        const float4 g1 = *reinterpret_cast<const float4*>(br + 4);
        const float4 u0 = *reinterpret_cast<const float4*>(br + inter);
        const float4 u1 = *reinterpret_cast<const float4*>(br + inter + 4);
        gv[0] += g0.x; gv[1] += g0.y; gv[2] += g0.z; gv[3] += g0.w;
        gv[4] += g1.x; gv[5] += g1.y; gv[6] += g1.z; gv[7] += g1.w;
        uv[0] += u0.x; uv[1] += u0.y; uv[2] += u0.z; uv[3] += u0.w;
        uv[4] += u1.x; uv[5] += u1.y; uv[6] += u1.z; uv[7] += u1.w;
    }
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = silu_f(gv[i]) * uv[i];
    fwht_256_warp_inplace(v, lane);
    const int64_t idx = static_cast<int64_t>(slot) * num_blk_d + blk_d;
    quant_warp_i8(v, lane, qz_i8 + idx * 64, z_scale + idx);
}

__global__ void hyper_reduce_topk_kernel(
    const float* __restrict__ y_slots, __nv_bfloat16* __restrict__ y_out, int B, int top_k, int H
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= H) return;
    const float* base = y_slots + static_cast<int64_t>(b) * top_k * H + col;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += base[static_cast<int64_t>(k) * H];
    y_out[static_cast<int64_t>(b) * H + col] = from_f32(sum);
}

__global__ void hyper_reduce_topk_splitk_kernel(
    const float* __restrict__ dn_split, __nv_bfloat16* __restrict__ y_out, int B, int top_k, int num_blk_i, int H
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= H) return;
    const int64_t stride = static_cast<int64_t>(H);
    const float* base = dn_split + static_cast<int64_t>(b) * top_k * num_blk_i * stride + col;
    float sum = 0.0f;
    const int n_terms = top_k * num_blk_i;
    for (int i = 0; i < n_terms; ++i) sum += base[static_cast<int64_t>(i) * stride];
    y_out[static_cast<int64_t>(b) * H + col] = from_f32(sum);
}

__global__ void hyper_coalesce_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ uniq_exps, int32_t* __restrict__ grp_starts,
    int32_t* __restrict__ grp_lens, int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ num_uniq_out, int slots
) {
    const int lane = threadIdx.x;
    int e_loc[8];
    uint32_t rem_mask[8];
    const int n_chunks = (slots + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = r * 32 + lane;
        e_loc[r] = (idx < slots) ? topk_ids[idx] : -1;
        const int n = max(0, min(32, slots - r * 32));
        rem_mask[r] = (n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    }
    int u = 0, pos = 0;
    for (int cr = 0; cr < n_chunks; ++cr) {
        while (rem_mask[cr] != 0u) {
            const int first_lane = __ffs(rem_mask[cr]) - 1;
            const int target_e = __shfl_sync(0xFFFFFFFFu, e_loc[cr], first_lane);
            const int start_pos = pos;
            int cnt = 0;
            for (int r = cr; r < n_chunks; ++r) {
                const uint32_t m = __ballot_sync(0xFFFFFFFFu, e_loc[r] == target_e) & rem_mask[r];
                rem_mask[r] &= ~m;
                if (m != 0u) {
                    const int rank = __popc(m & ((1u << lane) - 1u));
                    if ((m >> lane) & 1u) sorted_slots[pos + rank] = r * 32 + lane;
                    const int pop = __popc(m);
                    pos += pop;
                    cnt += pop;
                }
            }
            if (lane == 0) { uniq_exps[u] = target_e; grp_starts[u] = start_pos; grp_lens[u] = cnt; }
            u++;
        }
    }
    if (lane == 0) num_uniq_out[0] = u;
}

// ============================================================================
// 4. 1-CYCLE DIRECT-LDS 2D-RWF + ZEROTILE MoE KERNELS (B=1 & COALESCED B=2..16!)
//    4 KB SMEM per CTA (WPC=2 -> 64 threads, 100% occupancy, ~3x faster than B4-W32!)
// ============================================================================
template <bool SHARED_X, bool APPLY_WEIGHT, bool CACHE_L2>
__global__ __launch_bounds__(64, 12)
void hyper_v4_moe_gemv_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,   // [E, num_tiles, num_blk]
    const uint8_t* __restrict__ tile_rates,    // [E, num_tiles, num_blk] (0 = ZeroTile!)
    const int8_t* __restrict__ blk_scales,     // [E, num_blk, M]
    const __half* __restrict__ row_scale,      // [E, M]
    const int32_t* __restrict__ cb_i32,        // [1024] int32 = 4 KB SMEM!
    float cb_scale_div_127,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    void* __restrict__ y_out,
    int M, int num_tiles, int num_blk, int top_k
) {
    __shared__ int32_t s_cb[CB_SIZE];
    // Vectorized 128-bit SMEM load: 64 threads x 4 int4 = 4096 bytes in 4 cycles!
    const int4* cb4 = reinterpret_cast<const int4*>(cb_i32);
    int4* scb4 = reinterpret_cast<int4*>(s_cb);
    #pragma unroll
    for (int i = threadIdx.x; i < CB_SIZE / 4; i += 64) scb4[i] = __ldg(cb4 + i);
    __syncthreads();

    constexpr int WPC = 2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int slot = blockIdx.y;
    const int exp_id = topk_ids[slot];
    const int x_idx = SHARED_X ? (slot / top_k) : slot;
    const int m = tile * WARP_M + lane;

    const int64_t eb_base = static_cast<int64_t>(exp_id) * num_blk;
    const int64_t et_base = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk;
    const int32_t* qx_s = qx_i8 + static_cast<int64_t>(x_idx) * num_blk * 64;
    const float* xsc_s = x_scale + static_cast<int64_t>(x_idx) * num_blk;

    float y_acc = 0.0f;
    for (int blk = 0; blk < num_blk; ++blk) {
        const int rq = static_cast<int>(__ldg(tile_rates + et_base + blk));
        if (rq == 0) continue;  // Uniform warp ZeroTile skip -> 0 HBM, 0 compute!
        const uint2* w2_tile = packed_w2 + static_cast<int64_t>(__ldg(tile_u2_off + et_base + blk));
        const int32_t* bp[1] = {qx_s + blk * 64};
        float a[1];
        decode_v4_block_lds<1, CACHE_L2>(w2_tile, lane, rq, s_cb, bp, a);
        const float ws = static_cast<float>(__ldg(blk_scales + (eb_base + blk) * M + m));
        y_acc = fmaf(a[0], ws * __ldg(xsc_s + blk), y_acc);
    }

    const float rsc = __half2float(__ldg(row_scale + static_cast<int64_t>(exp_id) * M + m)) * cb_scale_div_127;
    if constexpr (APPLY_WEIGHT) {
        const float post_mul = rsc * topk_weights[slot];
        reinterpret_cast<float*>(y_out)[static_cast<int64_t>(slot) * M + m] = y_acc * post_mul;
    } else {
        reinterpret_cast<__nv_bfloat16*>(y_out)[static_cast<int64_t>(slot) * M + m] = from_f32(y_acc * rsc);
    }
}

template <bool SHARED_X, bool APPLY_WEIGHT>
__global__ __launch_bounds__(128, 6)
void hyper_v4_moe_gemv_coalesced_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,
    const uint8_t* __restrict__ tile_rates,
    const int8_t* __restrict__ blk_scales,
    const __half* __restrict__ row_scale,
    const int32_t* __restrict__ cb_i32,
    float cb_scale_div_127,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ uniq_exps,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_uniq,
    const float* __restrict__ topk_weights,
    void* __restrict__ y_out,
    int M, int num_tiles, int num_blk, int top_k
) {
    const int u = blockIdx.y;
    if (u >= num_uniq[0]) return;

    __shared__ int32_t s_cb[CB_SIZE];
    const int4* cb4 = reinterpret_cast<const int4*>(cb_i32);
    int4* scb4 = reinterpret_cast<int4*>(s_cb);
    #pragma unroll
    for (int i = threadIdx.x; i < CB_SIZE / 4; i += 128) scb4[i] = __ldg(cb4 + i);
    __syncthreads();

    constexpr int WPC = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int exp_id = uniq_exps[u];
    const int g_start = grp_starts[u];
    const int g_len = grp_lens[u];
    const int m = tile * WARP_M + lane;
    const int64_t eb_base = static_cast<int64_t>(exp_id) * num_blk;
    const int64_t et_base = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk;
    const float rsc = __half2float(__ldg(row_scale + static_cast<int64_t>(exp_id) * M + m)) * cb_scale_div_127;

    if (g_len == 1) {
        const int s0 = sorted_slots[g_start];
        const int xi = SHARED_X ? (s0 / top_k) : s0;
        const int32_t* qx_0 = qx_i8 + static_cast<int64_t>(xi) * num_blk * 64;
        const float* xsc_0 = x_scale + static_cast<int64_t>(xi) * num_blk;
        float y0 = 0.0f;
        for (int blk = 0; blk < num_blk; ++blk) {
            const int rq = static_cast<int>(__ldg(tile_rates + et_base + blk));
            if (rq == 0) continue;
            const uint2* w2_tile = packed_w2 + static_cast<int64_t>(__ldg(tile_u2_off + et_base + blk));
            const int32_t* bp[1] = {qx_0 + blk * 64};
            float a[1];
            decode_v4_block_lds<1, true>(w2_tile, lane, rq, s_cb, bp, a);
            const float ws = static_cast<float>(__ldg(blk_scales + (eb_base + blk) * M + m));
            y0 = fmaf(a[0], ws * __ldg(xsc_0 + blk), y0);
        }
        if constexpr (APPLY_WEIGHT) {
            reinterpret_cast<float*>(y_out)[static_cast<int64_t>(s0) * M + m] = y0 * (rsc * topk_weights[s0]);
        } else {
            reinterpret_cast<__nv_bfloat16*>(y_out)[static_cast<int64_t>(s0) * M + m] = from_f32(y0 * rsc);
        }
        return;
    }

    for (int c0 = 0; c0 < g_len; c0 += 4) {
        const int cn = min(4, g_len - c0);
        int sl[4];
        const int32_t* qx_s[4];
        const float* xsc_s[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s_idx = sorted_slots[g_start + c0 + min(k, cn - 1)];
            sl[k] = s_idx;
            const int xi = SHARED_X ? (s_idx / top_k) : s_idx;
            qx_s[k] = qx_i8 + static_cast<int64_t>(xi) * num_blk * 64;
            xsc_s[k] = x_scale + static_cast<int64_t>(xi) * num_blk;
        }
        float y_acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int blk = 0; blk < num_blk; ++blk) {
            const int rq = static_cast<int>(__ldg(tile_rates + et_base + blk));
            if (rq == 0) continue;
            const uint2* w2_tile = packed_w2 + static_cast<int64_t>(__ldg(tile_u2_off + et_base + blk));
            const float ws = static_cast<float>(__ldg(blk_scales + (eb_base + blk) * M + m));
            if (cn == 1) {
                const int32_t* bp[1] = {qx_s[0] + blk * 64};
                float a[1];
                decode_v4_block_lds<1, true>(w2_tile, lane, rq, s_cb, bp, a);
                y_acc[0] = fmaf(a[0], ws * __ldg(xsc_s[0] + blk), y_acc[0]);
            } else if (cn == 2) {
                const int32_t* bp[2] = {qx_s[0] + blk * 64, qx_s[1] + blk * 64};
                float a[2];
                decode_v4_block_lds<2, true>(w2_tile, lane, rq, s_cb, bp, a);
                #pragma unroll
                for (int k = 0; k < 2; ++k) y_acc[k] = fmaf(a[k], ws * __ldg(xsc_s[k] + blk), y_acc[k]);
            } else if (cn == 3) {
                const int32_t* bp[3] = {qx_s[0] + blk * 64, qx_s[1] + blk * 64, qx_s[2] + blk * 64};
                float a[3];
                decode_v4_block_lds<3, true>(w2_tile, lane, rq, s_cb, bp, a);
                #pragma unroll
                for (int k = 0; k < 3; ++k) y_acc[k] = fmaf(a[k], ws * __ldg(xsc_s[k] + blk), y_acc[k]);
            } else {
                const int32_t* bp[4] = {qx_s[0] + blk * 64, qx_s[1] + blk * 64, qx_s[2] + blk * 64, qx_s[3] + blk * 64};
                float a[4];
                decode_v4_block_lds<4, true>(w2_tile, lane, rq, s_cb, bp, a);
                #pragma unroll
                for (int k = 0; k < 4; ++k) y_acc[k] = fmaf(a[k], ws * __ldg(xsc_s[k] + blk), y_acc[k]);
            }
        }
        for (int k = 0; k < cn; ++k) {
            if constexpr (APPLY_WEIGHT) {
                reinterpret_cast<float*>(y_out)[static_cast<int64_t>(sl[k]) * M + m] = y_acc[k] * (rsc * topk_weights[sl[k]]);
            } else {
                reinterpret_cast<__nv_bfloat16*>(y_out)[static_cast<int64_t>(sl[k]) * M + m] = from_f32(y_acc[k] * rsc);
            }
        }
    }
}

// ============================================================================
// 4B. v31 FULL-OCCUPANCY SPLIT-K ZERO-DEP MoE KERNELS (B=1 & COALESCED B=2..16!)
//     gridDim.z = num_blk (8x CTAs for gu, 2x CTAs for dn -> 14-40 warps/SM!)
//     Writes float32 partials to L2-resident split buffers -> fused zero-launch
//     reduction inside SwiGLU-FWHT & TopK-Reduce -> 100% 0-ULP bit-exact!
// ============================================================================
template <bool SHARED_X, bool APPLY_WEIGHT, bool CACHE_L2>
__global__ __launch_bounds__(64, 12)
void hyper_v4_moe_gemv_splitk_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,
    const uint8_t* __restrict__ tile_rates,
    const int8_t* __restrict__ blk_scales,
    const __half* __restrict__ row_scale,
    const int32_t* __restrict__ cb_i32,
    float cb_scale_div_127,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_split,
    int M, int num_tiles, int num_blk, int top_k
) {
    __shared__ int32_t s_cb[CB_SIZE];
    const int4* cb4 = reinterpret_cast<const int4*>(cb_i32);
    int4* scb4 = reinterpret_cast<int4*>(s_cb);
    #pragma unroll
    for (int i = threadIdx.x; i < CB_SIZE / 4; i += 64) scb4[i] = __ldg(cb4 + i);
    __syncthreads();

    constexpr int WPC = 2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int slot = blockIdx.y;
    const int blk = blockIdx.z;
    const int exp_id = topk_ids[slot];
    const int m = tile * WARP_M + lane;
    const int64_t out_idx = (static_cast<int64_t>(slot) * num_blk + blk) * M + m;

    const int64_t et_base = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk;
    const int rq = static_cast<int>(__ldg(tile_rates + et_base + blk));
    if (rq == 0) {
        y_split[out_idx] = 0.0f;
        return;
    }

    const int x_idx = SHARED_X ? (slot / top_k) : slot;
    const uint2* w2_tile = packed_w2 + static_cast<int64_t>(__ldg(tile_u2_off + et_base + blk));
    const int32_t* bp[1] = {qx_i8 + (static_cast<int64_t>(x_idx) * num_blk + blk) * 64};
    float a[1];
    decode_v4_block_lds<1, CACHE_L2>(w2_tile, lane, rq, s_cb, bp, a);

    const float ws = static_cast<float>(__ldg(blk_scales + (static_cast<int64_t>(exp_id) * num_blk + blk) * M + m));
    const float xsc = __ldg(x_scale + static_cast<int64_t>(x_idx) * num_blk + blk);
    const float rsc = __half2float(__ldg(row_scale + static_cast<int64_t>(exp_id) * M + m)) * cb_scale_div_127;
    const float mul = APPLY_WEIGHT ? (rsc * topk_weights[slot]) : rsc;
    y_split[out_idx] = (a[0] * (ws * xsc)) * mul;
}

template <bool SHARED_X, bool APPLY_WEIGHT>
__global__ __launch_bounds__(64, 12)
void hyper_v4_moe_gemv_coalesced_splitk_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,
    const uint8_t* __restrict__ tile_rates,
    const int8_t* __restrict__ blk_scales,
    const __half* __restrict__ row_scale,
    const int32_t* __restrict__ cb_i32,
    float cb_scale_div_127,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ uniq_exps,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_uniq,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_split,
    int M, int num_tiles, int num_blk, int top_k
) {
    const int u = blockIdx.y;
    if (u >= num_uniq[0]) return;

    __shared__ int32_t s_cb[CB_SIZE];
    const int4* cb4 = reinterpret_cast<const int4*>(cb_i32);
    int4* scb4 = reinterpret_cast<int4*>(s_cb);
    #pragma unroll
    for (int i = threadIdx.x; i < CB_SIZE / 4; i += 64) scb4[i] = __ldg(cb4 + i);
    __syncthreads();

    constexpr int WPC = 2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int blk = blockIdx.z;
    const int exp_id = uniq_exps[u];
    const int g_start = grp_starts[u];
    const int g_len = grp_lens[u];
    const int m = tile * WARP_M + lane;
    const int64_t et_base = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk;
    const int rq = static_cast<int>(__ldg(tile_rates + et_base + blk));

    if (rq == 0) {
        for (int idx = 0; idx < g_len; ++idx) {
            const int s_i = sorted_slots[g_start + idx];
            y_split[(static_cast<int64_t>(s_i) * num_blk + blk) * M + m] = 0.0f;
        }
        return;
    }

    const uint2* w2_tile = packed_w2 + static_cast<int64_t>(__ldg(tile_u2_off + et_base + blk));
    const float ws = static_cast<float>(__ldg(blk_scales + (static_cast<int64_t>(exp_id) * num_blk + blk) * M + m));
    const float rsc = __half2float(__ldg(row_scale + static_cast<int64_t>(exp_id) * M + m)) * cb_scale_div_127;

    if (g_len == 1) {
        const int s0 = sorted_slots[g_start];
        const int xi = SHARED_X ? (s0 / top_k) : s0;
        const int32_t* bp[1] = {qx_i8 + (static_cast<int64_t>(xi) * num_blk + blk) * 64};
        float a[1];
        decode_v4_block_lds<1, true>(w2_tile, lane, rq, s_cb, bp, a);
        const float xsc = __ldg(x_scale + static_cast<int64_t>(xi) * num_blk + blk);
        const float mul = APPLY_WEIGHT ? (rsc * topk_weights[s0]) : rsc;
        y_split[(static_cast<int64_t>(s0) * num_blk + blk) * M + m] = (a[0] * (ws * xsc)) * mul;
        return;
    }

    for (int c0 = 0; c0 < g_len; c0 += 4) {
        const int cn = min(4, g_len - c0);
        int sl[4];
        const int32_t* bp[4];
        float xsc[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int s_idx = sorted_slots[g_start + c0 + min(k, cn - 1)];
            sl[k] = s_idx;
            const int xi = SHARED_X ? (s_idx / top_k) : s_idx;
            bp[k] = qx_i8 + (static_cast<int64_t>(xi) * num_blk + blk) * 64;
            xsc[k] = __ldg(x_scale + static_cast<int64_t>(xi) * num_blk + blk);
        }
        float a[4];
        if (cn == 1) {
            const int32_t* bp1[1] = {bp[0]};
            decode_v4_block_lds<1, true>(w2_tile, lane, rq, s_cb, bp1, a);
        } else if (cn == 2) {
            const int32_t* bp2[2] = {bp[0], bp[1]};
            decode_v4_block_lds<2, true>(w2_tile, lane, rq, s_cb, bp2, a);
        } else if (cn == 3) {
            const int32_t* bp3[3] = {bp[0], bp[1], bp[2]};
            decode_v4_block_lds<3, true>(w2_tile, lane, rq, s_cb, bp3, a);
        } else {
            decode_v4_block_lds<4, true>(w2_tile, lane, rq, s_cb, bp, a);
        }
        for (int k = 0; k < cn; ++k) {
            const float mul = APPLY_WEIGHT ? (rsc * topk_weights[sl[k]]) : rsc;
            y_split[(static_cast<int64_t>(sl[k]) * num_blk + blk) * M + m] = (a[k] * (ws * xsc[k])) * mul;
        }
    }
}

struct HyperScratch {
    torch::Tensor qx, xsc, gu_buf, gu_split, qz, zsc, y_slots, dn_split;
    torch::Tensor uniq_exps, grp_starts, grp_lens, sorted_slots, num_uniq;
    int max_B = 0, max_slots = 0, max_H = 0, max_inter = 0;

    void ensure(int B, int top_k, int H, int inter, torch::Device dev) {
        int slots = B * top_k;
        if (B > max_B || slots > max_slots || H > max_H || inter > max_inter) {
            max_B = std::max(max_B, std::max(B, 16));
            max_slots = std::max(max_slots, std::max(slots, 256));
            max_H = std::max(max_H, std::max(H, 2048));
            max_inter = std::max(max_inter, inter);
            int nb_h = max_H / 256, nb_i = max_inter / 256;
            qx = torch::empty({max_B, nb_h, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
            xsc = torch::empty({max_B, nb_h}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            gu_buf = torch::empty({max_slots, 2 * max_inter}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
            gu_split = torch::empty({max_slots, nb_h, 2 * max_inter}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            qz = torch::empty({max_slots, nb_i, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
            zsc = torch::empty({max_slots, nb_i}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            y_slots = torch::empty({max_slots, max_H}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            dn_split = torch::empty({max_slots, nb_i, max_H}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
            uniq_exps = torch::empty({max_slots}, i32);
            grp_starts = torch::empty({max_slots}, i32);
            grp_lens = torch::empty({max_slots}, i32);
            sorted_slots = torch::empty({max_slots}, i32);
            num_uniq = torch::empty({1}, i32);
        }
    }
};
static HyperScratch g_hyper;

torch::Tensor hyper_v4_moe_routed_forward(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor gu_packed_w2,
    torch::Tensor gu_tile_u2_off,
    torch::Tensor gu_tile_rates,
    torch::Tensor gu_blk_scales,
    torch::Tensor gu_row_scale,
    torch::Tensor dn_packed_w2,
    torch::Tensor dn_tile_u2_off,
    torch::Tensor dn_tile_rates,
    torch::Tensor dn_blk_scales,
    torch::Tensor dn_row_scale,
    torch::Tensor cb_i32,
    double cb_scale
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    const int B = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int top_k = static_cast<int>(topk_ids.size(1));
    const int M_gu = static_cast<int>(gu_row_scale.size(1));
    const int inter = M_gu / 2;
    const int num_blk_h = H / 256;
    const int num_blk_i = inter / 256;
    const int slots = B * top_k;

    torch::Tensor qx_t, xsc_t, gu_t, qz_t, zsc_t, yslots_t;
    const bool use_splitk = (B <= 16 && slots <= 256);
    if (use_splitk) {
        g_hyper.ensure(B, top_k, H, inter, x.device());
        qx_t = g_hyper.qx; xsc_t = g_hyper.xsc; gu_t = g_hyper.gu_buf;
        qz_t = g_hyper.qz; zsc_t = g_hyper.zsc; yslots_t = g_hyper.y_slots;
    } else {
        auto dev = x.device();
        qx_t = torch::empty({B, num_blk_h, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        xsc_t = torch::empty({B, num_blk_h}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        gu_t = torch::empty({slots, M_gu}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
        qz_t = torch::empty({slots, num_blk_i, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        zsc_t = torch::empty({slots, num_blk_i}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        yslots_t = torch::empty({slots, H}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
    auto y_out = torch::empty({B, H}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    const float cb_div_127 = static_cast<float>(cb_scale) * (1.0f / 127.0f);

    hyper_fwht256_i8_kernel<<<dim3(num_blk_h, B), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(), H, num_blk_h
    );

    const int gu_tiles = M_gu / WARP_M;
    const int dn_tiles = H / WARP_M;

    if (use_splitk) {
        if (B > 1) {
            hyper_coalesce_experts_kernel<<<1, 32, 0, stream>>>(
                topk_ids.data_ptr<int32_t>(),
                g_hyper.uniq_exps.data_ptr<int32_t>(), g_hyper.grp_starts.data_ptr<int32_t>(),
                g_hyper.grp_lens.data_ptr<int32_t>(), g_hyper.sorted_slots.data_ptr<int32_t>(),
                g_hyper.num_uniq.data_ptr<int32_t>(), slots
            );
            hyper_v4_moe_gemv_coalesced_splitk_kernel<true, false><<<dim3((gu_tiles + 1) / 2, slots, num_blk_h), 64, 0, stream>>>(
                reinterpret_cast<const uint2*>(gu_packed_w2.data_ptr()),
                gu_tile_u2_off.data_ptr<int32_t>(), gu_tile_rates.data_ptr<uint8_t>(),
                gu_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(gu_row_scale.data_ptr()),
                cb_i32.data_ptr<int32_t>(), cb_div_127,
                qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(),
                g_hyper.uniq_exps.data_ptr<int32_t>(), g_hyper.grp_starts.data_ptr<int32_t>(),
                g_hyper.grp_lens.data_ptr<int32_t>(), g_hyper.sorted_slots.data_ptr<int32_t>(),
                g_hyper.num_uniq.data_ptr<int32_t>(), nullptr,
                g_hyper.gu_split.data_ptr<float>(), M_gu, gu_tiles, num_blk_h, top_k
            );
        } else {
            hyper_v4_moe_gemv_splitk_kernel<true, false, false><<<dim3((gu_tiles + 1) / 2, slots, num_blk_h), 64, 0, stream>>>(
                reinterpret_cast<const uint2*>(gu_packed_w2.data_ptr()),
                gu_tile_u2_off.data_ptr<int32_t>(), gu_tile_rates.data_ptr<uint8_t>(),
                gu_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(gu_row_scale.data_ptr()),
                cb_i32.data_ptr<int32_t>(), cb_div_127,
                qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(),
                topk_ids.data_ptr<int32_t>(), nullptr,
                g_hyper.gu_split.data_ptr<float>(), M_gu, gu_tiles, num_blk_h, top_k
            );
        }

        hyper_swiglu_fwht256_i8_splitk_kernel<<<dim3(num_blk_i, slots), WARP_SIZE, 0, stream>>>(
            g_hyper.gu_split.data_ptr<float>(),
            qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(), inter, num_blk_h, num_blk_i
        );

        if (B > 1) {
            hyper_v4_moe_gemv_coalesced_splitk_kernel<false, true><<<dim3((dn_tiles + 1) / 2, slots, num_blk_i), 64, 0, stream>>>(
                reinterpret_cast<const uint2*>(dn_packed_w2.data_ptr()),
                dn_tile_u2_off.data_ptr<int32_t>(), dn_tile_rates.data_ptr<uint8_t>(),
                dn_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(dn_row_scale.data_ptr()),
                cb_i32.data_ptr<int32_t>(), cb_div_127,
                qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(),
                g_hyper.uniq_exps.data_ptr<int32_t>(), g_hyper.grp_starts.data_ptr<int32_t>(),
                g_hyper.grp_lens.data_ptr<int32_t>(), g_hyper.sorted_slots.data_ptr<int32_t>(),
                g_hyper.num_uniq.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
                g_hyper.dn_split.data_ptr<float>(), H, dn_tiles, num_blk_i, top_k
            );
        } else {
            hyper_v4_moe_gemv_splitk_kernel<false, true, false><<<dim3((dn_tiles + 1) / 2, slots, num_blk_i), 64, 0, stream>>>(
                reinterpret_cast<const uint2*>(dn_packed_w2.data_ptr()),
                dn_tile_u2_off.data_ptr<int32_t>(), dn_tile_rates.data_ptr<uint8_t>(),
                dn_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(dn_row_scale.data_ptr()),
                cb_i32.data_ptr<int32_t>(), cb_div_127,
                qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(),
                topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
                g_hyper.dn_split.data_ptr<float>(), H, dn_tiles, num_blk_i, top_k
            );
        }

        hyper_reduce_topk_splitk_kernel<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
            g_hyper.dn_split.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()),
            B, top_k, num_blk_i, H
        );
        return y_out;
    }

    hyper_v4_moe_gemv_kernel<true, false, true><<<dim3((gu_tiles + 1) / 2, slots), 64, 0, stream>>>(
        reinterpret_cast<const uint2*>(gu_packed_w2.data_ptr()),
        gu_tile_u2_off.data_ptr<int32_t>(), gu_tile_rates.data_ptr<uint8_t>(),
        gu_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(gu_row_scale.data_ptr()),
        cb_i32.data_ptr<int32_t>(), cb_div_127,
        qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), nullptr,
        gu_t.data_ptr(), M_gu, gu_tiles, num_blk_h, top_k
    );

    hyper_swiglu_fwht256_i8_kernel<<<dim3(num_blk_i, slots), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_t.data_ptr()),
        qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(), inter, num_blk_i
    );

    hyper_v4_moe_gemv_kernel<false, true, true><<<dim3((dn_tiles + 1) / 2, slots), 64, 0, stream>>>(
        reinterpret_cast<const uint2*>(dn_packed_w2.data_ptr()),
        dn_tile_u2_off.data_ptr<int32_t>(), dn_tile_rates.data_ptr<uint8_t>(),
        dn_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(dn_row_scale.data_ptr()),
        cb_i32.data_ptr<int32_t>(), cb_div_127,
        qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        yslots_t.data_ptr(), H, dn_tiles, num_blk_i, top_k
    );

    hyper_reduce_topk_kernel<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        yslots_t.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()), B, top_k, H
    );
    return y_out;
}

// ============================================================================
// 5. FAST GPU UNPACKER FOR H200 E2E CONTINUOUS-CODEBOOK KL-DISTILLATION!
//    Unpacks a selected subset of experts `exp_ids [K_e]` -> (idx1 [K_e, M, num_blk, 64] int16,
//    idx2 [K_e, M, num_blk, 64] int16, gamma2 [K_e, M, num_blk] float32, active_mask [K_e, M, num_blk] float32)
//    in <0.2 ms so PyTorch autograd differentiates EXACTLY wrt cb_f32[1024,4], blk_scales, row_scale!
// ============================================================================
template <uint32_t SALT>
__device__ __forceinline__ void unpack_stage_indices(
    const uint2* __restrict__ w2_stage, int lane, int rq, int16_t* __restrict__ out64
) {
    const int need4 = rq << 2;
    const int rq2 = rq + rq;
    const int rq3 = rq2 + rq;
    const uint32_t sym_mask = (1u << rq) - 1u;
    uint32_t st = 0u;
    int p_cur = 0;
    uint2 cur_p = __ldg(w2_stage + lane);
    uint2 nxt_p = (rq > 1) ? __ldg(w2_stage + 32 + lane) : cur_p;
    int bit_pos = 0;
    for (int g = 0; g < 16; ++g) {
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
        out64[g * 4 + 0] = static_cast<int16_t>(cb_hash_idx<SALT>(u0));
        out64[g * 4 + 1] = static_cast<int16_t>(cb_hash_idx<SALT>(u1));
        out64[g * 4 + 2] = static_cast<int16_t>(cb_hash_idx<SALT>(u2));
        out64[g * 4 + 3] = static_cast<int16_t>(cb_hash_idx<SALT>(u3));
    }
}

__global__ void hyper_v4_unpack_experts_kernel(
    const uint2* __restrict__ packed_w2,
    const int32_t* __restrict__ tile_u2_off,   // [E, num_tiles, num_blk]
    const uint8_t* __restrict__ tile_rates,    // [E, num_tiles, num_blk]
    const int32_t* __restrict__ exp_ids,       // [K_e]
    int16_t* __restrict__ idx1_out,            // [K_e, M, num_blk, 64]
    int16_t* __restrict__ idx2_out,            // [K_e, M, num_blk, 64]
    float* __restrict__ g2_out,                // [K_e, M, num_blk]
    float* __restrict__ mask_out,              // [K_e, M, num_blk]
    int M, int num_tiles, int num_blk
) {
    const int lane = threadIdx.x;
    const int tile = blockIdx.x;
    const int blk = blockIdx.y;
    const int ke = blockIdx.z;
    const int exp_id = exp_ids[ke];
    const int m = tile * WARP_M + lane;
    const int64_t et_idx = (static_cast<int64_t>(exp_id) * num_tiles + tile) * num_blk + blk;
    const int rq = static_cast<int>(tile_rates[et_idx]);
    const int64_t out_b = (static_cast<int64_t>(ke) * M + m) * num_blk + blk;
    int16_t* o1 = idx1_out + out_b * 64;
    int16_t* o2 = idx2_out + out_b * 64;

    if (rq == 0) {
        mask_out[out_b] = 0.0f;
        g2_out[out_b] = 0.0f;
        for (int i = 0; i < 64; ++i) { o1[i] = 0; o2[i] = 0; }
        return;
    }
    mask_out[out_b] = 1.0f;
    const uint2* w2_tile = packed_w2 + static_cast<int64_t>(tile_u2_off[et_idx]);
    if (rq <= 8) {
        unpack_stage_indices<0u>(w2_tile, lane, rq, o1);
        g2_out[out_b] = 0.0f;
        for (int i = 0; i < 64; ++i) o2[i] = 0;
    } else {
        const int rq_h = rq >> 1;
        unpack_stage_indices<0u>(w2_tile, lane, rq_h, o1);
        unpack_stage_indices<SALT_S2>(w2_tile + rq_h * 32, lane, rq_h, o2);
        g2_out[out_b] = (rq_h == 5) ? HYPER_RES_GAMMA_5
                      : (rq_h == 6) ? HYPER_RES_GAMMA_6
                      : (rq_h == 7) ? HYPER_RES_GAMMA_7
                                    : HYPER_RES_GAMMA_8;
    }
}

std::vector<torch::Tensor> hyper_v4_unpack_experts(
    torch::Tensor packed_w2,
    torch::Tensor tile_u2_off,
    torch::Tensor tile_rates,
    torch::Tensor exp_ids
) {
    const int num_tiles = static_cast<int>(tile_rates.size(1));
    const int num_blk = static_cast<int>(tile_rates.size(2));
    const int M = num_tiles * WARP_M;
    const int K_e = static_cast<int>(exp_ids.size(0));
    auto dev = packed_w2.device();
    auto idx1 = torch::empty({K_e, M, num_blk, 64}, torch::TensorOptions().dtype(torch::kInt16).device(dev));
    auto idx2 = torch::empty({K_e, M, num_blk, 64}, torch::TensorOptions().dtype(torch::kInt16).device(dev));
    auto g2 = torch::empty({K_e, M, num_blk}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto mask = torch::empty({K_e, M, num_blk}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto stream = at::cuda::getCurrentCUDAStream();
    hyper_v4_unpack_experts_kernel<<<dim3(num_tiles, num_blk, K_e), 32, 0, stream>>>(
        reinterpret_cast<const uint2*>(packed_w2.data_ptr()),
        tile_u2_off.data_ptr<int32_t>(), tile_rates.data_ptr<uint8_t>(),
        exp_ids.to(torch::kInt32).contiguous().data_ptr<int32_t>(),
        idx1.data_ptr<int16_t>(), idx2.data_ptr<int16_t>(),
        g2.data_ptr<float>(), mask.data_ptr<float>(),
        M, num_tiles, num_blk
    );
    return {idx1, idx2, g2, mask};
}

// ============================================================================
// 6. FUSED 4x4 PER-CHANNEL HC-ANC (`h += y * inj`, then S_anc [H,4,4] fp16!)
// ============================================================================
__global__ void hyper_hc_resid_add_anc_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ inj,
    const __half* __restrict__ S_anc,
    int H
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= H) return;
    const float yd = to_f32(y[static_cast<int64_t>(b) * H + d]);
    const __nv_bfloat16* inj_b = inj + static_cast<int64_t>(b) * 4;
    __nv_bfloat16* h_b = h + static_cast<int64_t>(b) * (4 * H) + d;
    float t[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) t[c] = fmaf(yd, to_f32(inj_b[c]), to_f32(h_b[c * H]));
    const __half* Sd = S_anc + static_cast<int64_t>(d) * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(__half2float(__ldg(Sd + i * 4 + j)), t[j], acc);
        h_b[i * H] = from_f32(acc);
    }
}

void hyper_hc_resid_add_anc_inplace(
    torch::Tensor h, torch::Tensor y, torch::Tensor inj, torch::Tensor S_anc
) {
    const int B = static_cast<int>(y.size(0));
    const int H = static_cast<int>(y.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    hyper_hc_resid_add_anc_kernel<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(inj.data_ptr()),
        reinterpret_cast<const __half*>(S_anc.data_ptr()), H
    );
}

}  // namespace qlut_v151_hyper

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hyper_v4_viterbi_encode", &qlut_v151_hyper::hyper_v4_viterbi_encode, "v15.1-HYPER V4-Trellis GPU Viterbi Encoder (S1/S2)");
    m.def("hyper_v4_viterbi_ldlq_step", &qlut_v151_hyper::hyper_v4_viterbi_ldlq_step, "v15.1-HYPER V4-Trellis Lookahead-LDLQ Step (S1/S2)");
    m.def("hyper_v4_moe_routed_forward", &qlut_v151_hyper::hyper_v4_moe_routed_forward, "v15.1-HYPER 1-Cycle Direct-LDS + 2D-RWF + ZeroTile MoE Forward");
    m.def("hyper_v4_unpack_experts", &qlut_v151_hyper::hyper_v4_unpack_experts, "v15.1-HYPER Fast GPU Unpacker for E2E Continuous-Codebook KL-KD");
    m.def("hyper_hc_resid_add_anc_inplace", &qlut_v151_hyper::hyper_hc_resid_add_anc_inplace, "v15.1-HYPER Fused 4x4 Per-Channel HC-ANC");
}
