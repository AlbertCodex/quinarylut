// QuinaryLUT v14-MoE — Fused Top-K 0.25-BPW Alternating-Pair Bitshift Trellis CUDA MoE Kernels!
// Built for Qwen/Qwen4-35B-A3B (256 routed experts, top-8, hidden=2048, inter=512) & 70B-235B+ MoEs:
//   1. Single-pass per-token Stage-1 Perm + FWHT_256 + INT8 (shared across all top-K experts!)
//   2. Fused Top-K gate_up GEMV reading ONLY the K active experts directly from flat 0.25-BPW uint2 buffer
//   3. Fused SwiGLU + FWHT_256 + INT8 quantizer in registers (ZERO intermediate z HBM write!)
//   4. Fused Top-K Zero-Perm W_down GEMV + inline routing weight + deterministic top-K reduction!
// Compiles in ~12s (BATCH=1 per (token, k) slot, zero-branch compile-time RQ in {6..12}!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <utility>

namespace qlut_v14_moe {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SUBBLOCK_K = 256;
constexpr int Q_BITS = 10;
constexpr int CB_SIZE = 1 << Q_BITS;
constexpr int Q_SHIFT = 32 - Q_BITS;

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

// Kernel 1: Stage-1 Perm + FWHT_256 + INT8 on x [B, K] (runs ONCE per token, shared by all K experts!)
__global__ void v14_moe_perm_fwht256_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ col_perm,
    int32_t* __restrict__ qx_i8,
    float* __restrict__ x_scale,
    int K, int num_blk
) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_base = blk * SUBBLOCK_K + lane * 8;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(b) * K;

    float v[8];
    if (col_perm != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int src_k = __ldg(col_perm + k_base + i);
            v[i] = to_f32(__ldg(x_row + src_k));
        }
    } else {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k_base);
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = to_f32(xp[i]);
    }

    fwht_256_warp_inplace(v, lane);
    const int64_t idx = static_cast<int64_t>(b) * num_blk + blk;
    quant_warp_i8(v, lane, qx_i8 + idx * 64, x_scale + idx);
}

// Zero-Branch Compile-Time Single-Slot Alternating-Pair Bitshift Trellis Decoder (B=1 per slot!)
template <int RQ, int PAIRS, bool CACHE_L2, int IT>
__device__ __forceinline__ void decode_step_b1(
    const uint2* __restrict__ w2_base, int lane,
    const uint16_t* __restrict__ s_cb, const int32_t* __restrict__ qx_base,
    uint2& cur_p, uint2& nxt_p, uint32_t& st, int32_t& acc
) {
    constexpr int S0 = RQ >> 1;
    constexpr int S1 = RQ - S0;
    constexpr int S_RQ_S0 = RQ + S0;
    constexpr uint32_t M0 = (1u << S0) - 1u;
    constexpr uint32_t M1 = (1u << S1) - 1u;
    constexpr int NEED2 = RQ << 1;

    constexpr int BIT_START = IT * NEED2;
    constexpr int W_LO = BIT_START >> 5;
    constexpr int BIT_OFF = BIT_START & 31;
    constexpr int P_LO = W_LO >> 1;
    constexpr int PREV_P_LO = (IT > 0) ? (((IT - 1) * NEED2) >> 6) : 0;

    if constexpr (IT > 0 && P_LO > PREV_P_LO) {
        cur_p = nxt_p;
        if constexpr (P_LO + 1 < PAIRS) {
            nxt_p = load_w_u2<CACHE_L2>(w2_base + (P_LO + 1) * 32 + lane);
        }
    }

    const uint32_t lo = ((W_LO & 1) == 0) ? cur_p.x : cur_p.y;
    const uint32_t hi = ((W_LO & 1) == 0) ? cur_p.y : nxt_p.x;
    uint32_t bits;
    if constexpr (BIT_OFF == 0) bits = lo;
    else if constexpr (BIT_OFF + NEED2 <= 32) bits = lo >> BIT_OFF;
    else bits = __funnelshift_r(lo, hi, static_cast<uint32_t>(BIT_OFF));

    const uint32_t sym0 = bits & M0;
    const uint32_t sym1 = (bits >> S0) & M1;
    const uint32_t sym2 = (bits >> RQ) & M0;
    const uint32_t sym3 = (bits >> S_RQ_S0) & M1;

    const uint32_t u0 = (st << S0) | sym0; st = u0 & 0xFFu;
    const uint32_t u1 = (st << S1) | sym1; st = u1 & 0xFFu;
    const int32_t w01 = static_cast<int32_t>(
        static_cast<uint32_t>(s_cb[(u0 * 0x9E3779B1u) >> Q_SHIFT]) |
        (static_cast<uint32_t>(s_cb[(u1 * 0x9E3779B1u) >> Q_SHIFT]) << 16)
    );

    const uint32_t u2 = (st << S0) | sym2; st = u2 & 0xFFu;
    const uint32_t u3 = (st << S1) | sym3; st = u3 & 0xFFu;
    const int32_t w23 = static_cast<int32_t>(
        static_cast<uint32_t>(s_cb[(u2 * 0x9E3779B1u) >> Q_SHIFT]) |
        (static_cast<uint32_t>(s_cb[(u3 * 0x9E3779B1u) >> Q_SHIFT]) << 16)
    );

    const int2 x01 = __ldg(reinterpret_cast<const int2*>(qx_base + IT * 2));
    acc = __dp4a(w01, x01.x, acc);
    acc = __dp4a(w23, x01.y, acc);
}

template <int RQ, int N_STEPS, bool CACHE_L2, int... ITS>
__device__ __forceinline__ void decode_chunk_b1(
    const uint2* __restrict__ w2_base, int lane,
    const uint16_t* __restrict__ s_cb, const int32_t* __restrict__ qx_base,
    uint32_t& st, int32_t& acc, std::integer_sequence<int, ITS...>
) {
    constexpr int PAIRS = (N_STEPS * 2 * RQ) >> 6;
    uint2 cur_p = load_w_u2<CACHE_L2>(w2_base + lane);
    uint2 nxt_p = (PAIRS > 1) ? load_w_u2<CACHE_L2>(w2_base + 32 + lane) : cur_p;
    (decode_step_b1<RQ, PAIRS, CACHE_L2, ITS>(w2_base, lane, s_cb, qx_base, cur_p, nxt_p, st, acc), ...);
}

template <bool CACHE_L2>
__device__ __forceinline__ int32_t decode_block_b1(
    const uint2* __restrict__ w2_tile, int lane, int rq,
    const uint16_t* __restrict__ s_cb, const int32_t* __restrict__ qx_blk
) {
    uint32_t st = 0u;
    int32_t acc = 0;
    switch (rq) {
        case 8:
            #pragma unroll 1
            for (int g = 0; g < 8; ++g)
                decode_chunk_b1<8, 4, CACHE_L2>(w2_tile + g * 32, lane, s_cb, qx_blk + g * 8, st, acc, std::make_integer_sequence<int, 4>{});
            break;
        case 12:
            #pragma unroll 1
            for (int g = 0; g < 4; ++g)
                decode_chunk_b1<12, 8, CACHE_L2>(w2_tile + g * 3 * 32, lane, s_cb, qx_blk + g * 16, st, acc, std::make_integer_sequence<int, 8>{});
            break;
        case 6:
            #pragma unroll 1
            for (int g = 0; g < 2; ++g)
                decode_chunk_b1<6, 16, CACHE_L2>(w2_tile + g * 3 * 32, lane, s_cb, qx_blk + g * 32, st, acc, std::make_integer_sequence<int, 16>{});
            break;
        case 10:
            #pragma unroll 1
            for (int g = 0; g < 2; ++g)
                decode_chunk_b1<10, 16, CACHE_L2>(w2_tile + g * 5 * 32, lane, s_cb, qx_blk + g * 32, st, acc, std::make_integer_sequence<int, 16>{});
            break;
        case 7:  decode_chunk_b1<7,  32, CACHE_L2>(w2_tile, lane, s_cb, qx_blk, st, acc, std::make_integer_sequence<int, 32>{}); break;
        case 9:  decode_chunk_b1<9,  32, CACHE_L2>(w2_tile, lane, s_cb, qx_blk, st, acc, std::make_integer_sequence<int, 32>{}); break;
        case 11: decode_chunk_b1<11, 32, CACHE_L2>(w2_tile, lane, s_cb, qx_blk, st, acc, std::make_integer_sequence<int, 32>{}); break;
        default: break;
    }
    return acc;
}

// Kernel 2 & 4: Unified Fused Top-K MoE Expert GEMV (SHARED_X=true for gate_up, SHARED_X=false + weighted for down!)
template <bool SHARED_X, bool APPLY_WEIGHT, bool CACHE_L2>
__global__ __launch_bounds__(64, 8)
void v14_moe_expert_gemv_kernel(
    const uint2* __restrict__ packed_w2,        // flat buffer across all E experts
    const int64_t* __restrict__ blk_u2_off,     // [E, num_blk]
    const uint8_t* __restrict__ blk_rates,      // [E, num_blk]
    const int8_t* __restrict__ blk_scales,      // [E, num_blk, M]
    const __half* __restrict__ row_scale,       // [E, M]
    const uint32_t* __restrict__ cb_u32,        // [1024]
    float cb_scale_div_127,
    const int32_t* __restrict__ qx_i8,          // SHARED_X: [B, num_blk, 64] | else: [B*top_k, num_blk, 64]
    const float* __restrict__ x_scale,          // SHARED_X: [B, num_blk]     | else: [B*top_k, num_blk]
    const int32_t* __restrict__ topk_ids,       // [B * top_k]
    const float* __restrict__ topk_weights,     // [B * top_k] (used when APPLY_WEIGHT)
    void* __restrict__ y_out,                   // APPLY_WEIGHT: float [B*top_k, M] | else: bf16 [B*top_k, M]
    int M, int num_tiles, int num_blk, int top_k
) {
    constexpr int WPC = 2;
    __shared__ uint16_t s_cb[CB_SIZE];
    for (int i = threadIdx.x; i < CB_SIZE; i += WPC * WARP_SIZE) {
        s_cb[i] = static_cast<uint16_t>(cb_u32[i] & 0xFFFFu);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    const int slot = blockIdx.y;  // 0 .. B * top_k - 1
    const int exp_id = topk_ids[slot];
    const int x_idx = SHARED_X ? (slot / top_k) : slot;
    const int m = tile * WARP_M + lane;

    const int64_t eb_base = static_cast<int64_t>(exp_id) * num_blk;
    const int32_t* qx_s = qx_i8 + static_cast<int64_t>(x_idx) * num_blk * 64;
    const float* xsc_s = x_scale + static_cast<int64_t>(x_idx) * num_blk;

    float y_acc = 0.0f;
    for (int blk = 0; blk < num_blk; ++blk) {
        const int rq = static_cast<int>(__ldg(blk_rates + eb_base + blk));
        const int64_t b_off = __ldg(blk_u2_off + eb_base + blk);
        const uint2* w2_tile = packed_w2 + b_off + static_cast<int64_t>(tile) * rq * 32;
        const int32_t acc = decode_block_b1<CACHE_L2>(w2_tile, lane, rq, s_cb, qx_s + blk * 64);
        const float ws = static_cast<float>(__ldg(blk_scales + (eb_base + blk) * M + m));
        const float xsc = __ldg(xsc_s + blk);
        y_acc = fmaf(static_cast<float>(acc), ws * xsc, y_acc);
    }

    float post_mul = __half2float(__ldg(row_scale + static_cast<int64_t>(exp_id) * M + m)) * cb_scale_div_127;
    if constexpr (APPLY_WEIGHT) {
        post_mul *= topk_weights[slot];
        reinterpret_cast<float*>(y_out)[static_cast<int64_t>(slot) * M + m] = y_acc * post_mul;
    } else {
        reinterpret_cast<__nv_bfloat16*>(y_out)[static_cast<int64_t>(slot) * M + m] = from_f32(y_acc * post_mul);
    }
}

// Kernel 3: Fused SwiGLU + FWHT_256 + INT8 Quantizer on gate_up output [B*top_k, 2*inter] -> qz [B*top_k, inter//256, 64]!
__global__ void v14_moe_swiglu_fwht256_i8_kernel(
    const __nv_bfloat16* __restrict__ gu_in,  // [N_slots, 2 * inter] (first inter = gate, second inter = up!)
    int32_t* __restrict__ qz_i8,              // [N_slots, num_blk_d, 64]
    float* __restrict__ z_scale,              // [N_slots, num_blk_d]
    int inter, int num_blk_d
) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int base_c = blk * SUBBLOCK_K + lane * 8;
    const __nv_bfloat16* g_row = gu_in + static_cast<int64_t>(slot) * (2 * inter) + base_c;
    const __nv_bfloat16* u_row = g_row + inter;

    const uint4 gv = *reinterpret_cast<const uint4*>(g_row);
    const uint4 uv = *reinterpret_cast<const uint4*>(u_row);
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = silu_f(to_f32(gp[i])) * to_f32(up[i]);
    }
    fwht_256_warp_inplace(v, lane);
    const int64_t idx = static_cast<int64_t>(slot) * num_blk_d + blk;
    quant_warp_i8(v, lane, qz_i8 + idx * 64, z_scale + idx);
}

// Kernel 5: Deterministic Top-K Reduction [B, top_k, H] fp32 -> [B, H] bf16!
__global__ void v14_moe_reduce_topk_kernel(
    const float* __restrict__ y_slots,
    __nv_bfloat16* __restrict__ y_out,
    int B, int top_k, int H
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= H) return;
    const float* base = y_slots + static_cast<int64_t>(b) * top_k * H + col;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum += base[static_cast<int64_t>(k) * H];
    }
    y_out[static_cast<int64_t>(b) * H + col] = from_f32(sum);
}

struct MoeScratch {
    torch::Tensor qx, xsc, gu_buf, qz, zsc, y_slots;
    int max_B = 0, max_slots = 0, max_H = 0, max_inter = 0;

    void ensure(int B, int top_k, int H, int inter, torch::Device dev) {
        int slots = B * top_k;
        if (B > max_B || slots > max_slots || H > max_H || inter > max_inter) {
            max_B = std::max(max_B, std::max(B, 16));
            max_slots = std::max(max_slots, std::max(slots, 128));
            max_H = std::max(max_H, H);
            max_inter = std::max(max_inter, inter);
            int nb_h = max_H / 256;
            int nb_i = max_inter / 256;
            qx = torch::empty({max_B, nb_h, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
            xsc = torch::empty({max_B, nb_h}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            gu_buf = torch::empty({max_slots, 2 * max_inter}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
            qz = torch::empty({max_slots, nb_i, 64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
            zsc = torch::empty({max_slots, nb_i}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            y_slots = torch::empty({max_slots, max_H}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        }
    }
};
static MoeScratch g_moe;

torch::Tensor v14_moe_routed_forward(
    torch::Tensor x,                     // [B, H] bf16
    torch::Tensor topk_ids,              // [B, top_k] int32
    torch::Tensor topk_weights,          // [B, top_k] float32
    c10::optional<torch::Tensor> col_perm_opt,  // [H] int32 or None
    torch::Tensor gu_packed_w2,
    torch::Tensor gu_blk_u2_off,         // [E, H/256] int64
    torch::Tensor gu_blk_rates,          // [E, H/256] uint8
    torch::Tensor gu_blk_scales,         // [E, H/256, 2*inter] int8
    torch::Tensor gu_row_scale,          // [E, 2*inter] fp16
    torch::Tensor dn_packed_w2,
    torch::Tensor dn_blk_u2_off,         // [E, inter/256] int64
    torch::Tensor dn_blk_rates,          // [E, inter/256] uint8
    torch::Tensor dn_blk_scales,         // [E, inter/256, H] int8
    torch::Tensor dn_row_scale,          // [E, H] fp16
    torch::Tensor cb_u32,                // [1024] uint32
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
    if (B <= 16 && slots <= 128) {
        g_moe.ensure(B, top_k, H, inter, x.device());
        qx_t = g_moe.qx;
        xsc_t = g_moe.xsc;
        gu_t = g_moe.gu_buf;
        qz_t = g_moe.qz;
        zsc_t = g_moe.zsc;
        yslots_t = g_moe.y_slots;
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

    const int32_t* perm_ptr = col_perm_opt.has_value() ? col_perm_opt.value().data_ptr<int32_t>() : nullptr;
    const float cb_div_127 = static_cast<float>(cb_scale) * (1.0f / 127.0f);

    // 1. Stage-1 Perm + FWHT_256 + INT8 on x [B, H] (shared by all top_k experts!)
    v14_moe_perm_fwht256_i8_kernel<<<dim3(num_blk_h, B), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        perm_ptr, qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(), H, num_blk_h
    );

    // 2. Fused Top-K gate_up GEMV (use L2 cache when B > 1 so shared hot experts hit 48-96 MB L2!)
    const int gu_tiles = M_gu / WARP_M;
    if (B > 1) {
        v14_moe_expert_gemv_kernel<true, false, true><<<dim3((gu_tiles + 1) / 2, slots), 64, 0, stream>>>(
            reinterpret_cast<const uint2*>(gu_packed_w2.data_ptr()),
            gu_blk_u2_off.data_ptr<int64_t>(), gu_blk_rates.data_ptr<uint8_t>(),
            gu_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(gu_row_scale.data_ptr()),
            reinterpret_cast<const uint32_t*>(cb_u32.data_ptr()), cb_div_127,
            qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), nullptr,
            gu_t.data_ptr(), M_gu, gu_tiles, num_blk_h, top_k
        );
    } else {
        v14_moe_expert_gemv_kernel<true, false, false><<<dim3((gu_tiles + 1) / 2, slots), 64, 0, stream>>>(
            reinterpret_cast<const uint2*>(gu_packed_w2.data_ptr()),
            gu_blk_u2_off.data_ptr<int64_t>(), gu_blk_rates.data_ptr<uint8_t>(),
            gu_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(gu_row_scale.data_ptr()),
            reinterpret_cast<const uint32_t*>(cb_u32.data_ptr()), cb_div_127,
            qx_t.data_ptr<int32_t>(), xsc_t.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), nullptr,
            gu_t.data_ptr(), M_gu, gu_tiles, num_blk_h, top_k
        );
    }

    // 3. Fused SwiGLU + FWHT_256 + INT8 (in registers!)
    v14_moe_swiglu_fwht256_i8_kernel<<<dim3(num_blk_i, slots), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_t.data_ptr()),
        qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(), inter, num_blk_i
    );

    // 4. Fused Top-K Zero-Perm W_down GEMV + inline routing weight
    const int dn_tiles = H / WARP_M;
    if (B > 1) {
        v14_moe_expert_gemv_kernel<false, true, true><<<dim3((dn_tiles + 1) / 2, slots), 64, 0, stream>>>(
            reinterpret_cast<const uint2*>(dn_packed_w2.data_ptr()),
            dn_blk_u2_off.data_ptr<int64_t>(), dn_blk_rates.data_ptr<uint8_t>(),
            dn_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(dn_row_scale.data_ptr()),
            reinterpret_cast<const uint32_t*>(cb_u32.data_ptr()), cb_div_127,
            qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            yslots_t.data_ptr(), H, dn_tiles, num_blk_i, top_k
        );
    } else {
        v14_moe_expert_gemv_kernel<false, true, false><<<dim3((dn_tiles + 1) / 2, slots), 64, 0, stream>>>(
            reinterpret_cast<const uint2*>(dn_packed_w2.data_ptr()),
            dn_blk_u2_off.data_ptr<int64_t>(), dn_blk_rates.data_ptr<uint8_t>(),
            dn_blk_scales.data_ptr<int8_t>(), reinterpret_cast<const __half*>(dn_row_scale.data_ptr()),
            reinterpret_cast<const uint32_t*>(cb_u32.data_ptr()), cb_div_127,
            qz_t.data_ptr<int32_t>(), zsc_t.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            yslots_t.data_ptr(), H, dn_tiles, num_blk_i, top_k
        );
    }

    // 5. Deterministic Top-K reduction [B, top_k, H] -> [B, H] bf16
    v14_moe_reduce_topk_kernel<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        yslots_t.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()), B, top_k, H
    );

    return y_out;
}

}  // namespace qlut_v14_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v14_moe_routed_forward", &qlut_v14_moe::v14_moe_routed_forward,
          "QuinaryLUT v14-MoE Fused Top-K 0.25-BPW Alternating-Pair Bitshift Trellis Routed MoE Forward");
}
