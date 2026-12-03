// QuinaryLUT v8 — Shifted-Ternary Single-LDS 4-Way ILP (32-bit Refill + 3-Sym Unroll)
//               + Zero-Huffman uint4 LDG.E.128 Warp-Striped PackedINT3 (3.000 BPW, 1024-col Slab)
//               + Multi-Token Weight-Reuse (BATCH = 1..5 for Qwen3.8-27B Native MTP k=4) (SM 8.9)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace qlut {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SLAB_K = 1024;
constexpr int SUBBLOCK_K = 256;
constexpr int SUBBLOCKS_PER_SLAB = SLAB_K / SUBBLOCK_K;  // 4
constexpr int QUADS_PER_SUBBLOCK_PAD = 66;               // 64 active + 2 zero-pad for quinary3
constexpr int QUADS_PER_SLAB_PAD = SUBBLOCKS_PER_SLAB * QUADS_PER_SUBBLOCK_PAD;  // 264

constexpr int align16(int x) { return (x + 15) & ~15; }

// ---- Type conversion helpers ----

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

// ---- Single-LDS Super-LUT builders ----

// Shifted ternary4: t in {-1, 0, +1} -> u = t + 1 in {0, 1, 2}.
// Digit map from huffman.py: 0->t=0 (u=1), 1->t=+1 (u=2), 2->t=-1 (u=0).
// Packs [u0:2, ..., u3:2] in byte lanes 0..3 AND clen (1..10) in bits 28..31 -> ONE LDS.32 per symbol!
__device__ __forceinline__ uint32_t build_shifted_ternary4_super(int sym, uint32_t clen) {
    constexpr uint32_t d2u[3] = {1u, 2u, 0u};
    int d0 = sym % 3;
    int d1 = (sym / 3) % 3;
    int d2 = (sym / 9) % 3;
    int d3 = sym / 27;
    return d2u[d0] | (d2u[d1] << 8) | (d2u[d2] << 16) | (d2u[d3] << 24) | (clen << 28);
}

__device__ __forceinline__ uint32_t build_quinary3_super(int sym, uint32_t clen, int m_int, int k_int) {
    const uint32_t d2b[5] = {
        0x00u,
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(m_int))),
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-m_int))),
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(k_int))),
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(-k_int))),
    };
    int d0 = sym % 5;
    int d1 = (sym / 5) % 5;
    int d2 = sym / 25;
    return d2b[d0] | (d2b[d1] << 8) | (d2b[d2] << 16) | (clen << 24);
}

// ---- cp.async helpers ----

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void issue_slab_copy_warp(
    uint8_t* smem_dst, const uint8_t* gmem_src, uint32_t nbytes, int lane
) {
    const uint32_t nvec = nbytes >> 4;
    for (uint32_t i = lane; i < nvec; i += WARP_SIZE) {
        cp_async_16(smem_dst + (i << 4), gmem_src + (i << 4));
    }
}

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

// ---- Shared-memory 64-bit LSB-first Huffman bit-buffer ----

struct BitStreamSmem {
    uint32_t word_idx;
    uint32_t lo;
    uint32_t hi;
    int bits;

    __device__ __forceinline__ void init(const uint32_t* smem_slab_u32, uint32_t byte_off) {
        word_idx = byte_off >> 2;
        uint32_t misalign_bits = (byte_off & 3u) << 3;
        uint32_t w0 = smem_slab_u32[word_idx];
        uint32_t w1 = smem_slab_u32[word_idx + 1];
        word_idx += 2;
        uint64_t bb = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
        bb >>= misalign_bits;
        lo = static_cast<uint32_t>(bb);
        hi = static_cast<uint32_t>(bb >> 32);
        bits = 64 - static_cast<int>(misalign_bits);
    }

    __device__ __forceinline__ void maybe_refill(const uint32_t* smem_slab_u32) {
        // Invariant: bits >= 2 before refill; when bits < 32, hi == 0 and upper (32 - bits) of lo are 0.
        if (bits < 32) {
            uint32_t w = smem_slab_u32[word_idx++];
            lo |= (w << bits);
            hi = (w >> (32 - bits));
            bits += 32;
        }
    }

    __device__ __forceinline__ void advance(uint32_t len) {
        lo = __funnelshift_r(lo, hi, len);
        hi >>= len;
        bits -= static_cast<int>(len);
    }
};

// ---- Stage 1A: FWHT_256 + per-256-block INT8 quant + exact block sum x_sum ----

template <typename InT>
__global__ void qlut_fwht256_quant_kernel(
    const InT* __restrict__ x,
    float* __restrict__ x_rot,
    int32_t* __restrict__ qx_i8,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,    // [B, num_blk256]: exact sum of 256 int8 activations
    int K_orig,
    int K_pad,
    int num_blk256
) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;

    const int k_base = blk * SUBBLOCK_K + lane * 8;
    const InT* x_row = x + static_cast<int64_t>(b) * K_orig;

    float v[8];
    if (k_base + 8 <= K_orig) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = to_f32(x_row[k_base + i]);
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

    auto to_u8 = [](int q) -> uint32_t { return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))); };
    const uint32_t q0 = to_u8(qi[0]) | (to_u8(qi[1]) << 8) | (to_u8(qi[2]) << 16) | (to_u8(qi[3]) << 24);
    const uint32_t q1 = to_u8(qi[4]) | (to_u8(qi[5]) << 8) | (to_u8(qi[6]) << 16) | (to_u8(qi[7]) << 24);

    int32_t* qx_blk = qx_i8 + (static_cast<int64_t>(b) * num_blk256 + blk) * QUADS_PER_SUBBLOCK_PAD;
    qx_blk[lane * 2] = static_cast<int32_t>(q0);
    qx_blk[lane * 2 + 1] = static_cast<int32_t>(q1);
    if (lane == 0) {
        qx_blk[64] = 0;
        qx_blk[65] = 0;
        int64_t idx = static_cast<int64_t>(b) * num_blk256 + blk;
        x_scale[idx] = sc;
        x_sum[idx] = s_local;
    }
}

// ---- Stage 1B: INT8 V @ x_rot ----

__global__ void qlut_v_proj_kernel(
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

// ---- Stage 2A: v6 Shifted-Ternary Single-LDS & Quinary3 Single-LDS 4-Way ILP (Double-Buffered!) ----

template <typename OutT, bool IS_QUINARY, int WARPS_PER_CTA, bool USE_SPLIT_K, int BATCH>
__global__ void qlut_gemv_v6_kernel(
    const uint8_t* __restrict__ bitstream,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_offs,
    const uint16_t* __restrict__ dec_lut,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qx_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const OutT* __restrict__ bias,
    OutT* __restrict__ y_out,
    float* __restrict__ y_split_fp32,
    int M_orig,
    int num_tiles,
    int num_slabs,
    int num_groups,
    int grp_shift,
    int R,
    int slab_stride,
    int m_int,
    int k_int,
    float scale_mult,
    int split_k,
    int b_offset
) {
    extern __shared__ uint8_t smem[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * WARP_SIZE;

    const int tile = blockIdx.x * WARPS_PER_CTA + warp_id;
    const int sk = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : 0;

    const bool valid_tile = (tile < num_tiles);
    const int m = tile * WARP_M + lane;
    const bool valid_row = valid_tile && (m < M_orig);

    // ONLY ONE 4 KB Super-LUT for BOTH ternary4 AND quinary3! (smem_len DELETED!)
    constexpr int OFF_LUT0 = 0;
    constexpr int OFF_QX = 4096;
    constexpr int QX_BYTES = align16(BATCH * QUADS_PER_SLAB_PAD * 4);
    constexpr int OFF_XSC = OFF_QX + QX_BYTES;
    constexpr int XSC_BYTES = align16(BATCH * SUBBLOCKS_PER_SLAB * 4);
    constexpr int OFF_XSUM = OFF_XSC + XSC_BYTES;
    constexpr int XSUM_BYTES = align16(BATCH * SUBBLOCKS_PER_SLAB * 4);
    constexpr int OFF_SLABS = OFF_XSUM + XSUM_BYTES;

    uint32_t* smem_lut0 = reinterpret_cast<uint32_t*>(smem + OFF_LUT0);
    int32_t*  smem_qx   = reinterpret_cast<int32_t*>(smem + OFF_QX);
    float*    smem_xsc  = reinterpret_cast<float*>(smem + OFF_XSC);
    int32_t*  smem_xsum = reinterpret_cast<int32_t*>(smem + OFF_XSUM);
    uint8_t*  warp_slab = smem + OFF_SLABS + warp_id * slab_stride;

    int ks_start = 0;
    int ks_end = num_slabs;
    if constexpr (USE_SPLIT_K) {
        int slabs_per_sk = (num_slabs + split_k - 1) / split_k;
        ks_start = sk * slabs_per_sk;
        ks_end = min(num_slabs, ks_start + slabs_per_sk);
        if (ks_start >= ks_end) return;
    }

    // 1. Build 4 KB Single-LDS Super-LUT once per CTA
    for (int i = tid; i < 1024; i += CTA_THREADS) {
        uint16_t e = __ldg(dec_lut + i);
        uint32_t clen = static_cast<uint32_t>(e >> 7);
        int sym = static_cast<int>(e & 0x7Fu);
        if constexpr (!IS_QUINARY) {
            smem_lut0[i] = build_shifted_ternary4_super(sym, clen);
        } else {
            smem_lut0[i] = build_quinary3_super(sym, clen, m_int, k_int);
        }
    }

    const int num_blk256 = num_slabs * SUBBLOCKS_PER_SLAB;
    const uint32_t* tile_slab_offs = valid_tile ? (slab_offsets + static_cast<int64_t>(tile) * (num_slabs + 1)) : nullptr;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    for (int ks = ks_start; ks < ks_end; ++ks) {
        // High-occupancy single-buffer cp.async (2x-3x more active warps/SM than double-buf!)
        if (valid_tile) {
            uint32_t s0 = tile_slab_offs[ks];
            uint32_t s1 = tile_slab_offs[ks + 1];
            issue_slab_copy_warp(warp_slab, bitstream + s0, s1 - s0, lane);
        }
        cp_async_commit();

        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            const int b = b_offset + bi;
            const int32_t* qx_b = qx_i8 + static_cast<int64_t>(b) * num_blk256 * QUADS_PER_SUBBLOCK_PAD;
            const uint4* qx_src4 = reinterpret_cast<const uint4*>(qx_b + ks * QUADS_PER_SLAB_PAD);
            uint4* qx_dst4 = reinterpret_cast<uint4*>(smem_qx + bi * QUADS_PER_SLAB_PAD);
            for (int i = tid; i < (QUADS_PER_SLAB_PAD >> 2); i += CTA_THREADS) {
                qx_dst4[i] = __ldg(qx_src4 + i);
            }
            if (tid < SUBBLOCKS_PER_SLAB) {
                int64_t idx = static_cast<int64_t>(b) * num_blk256 + ks * SUBBLOCKS_PER_SLAB + tid;
                smem_xsc[bi * SUBBLOCKS_PER_SLAB + tid] = __ldg(x_scale + idx) * scale_mult;
                if constexpr (!IS_QUINARY) {
                    smem_xsum[bi * SUBBLOCKS_PER_SLAB + tid] = __ldg(x_sum + idx);
                }
            }
        }

        cp_async_wait<0>();
        if constexpr (WARPS_PER_CTA > 1) {
            __syncthreads();
        } else {
            __syncwarp();
        }

        if (valid_tile) {
            const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(warp_slab);
            const ushort4* t_offs4 = reinterpret_cast<const ushort4*>(
                thread_offs + (static_cast<int64_t>(tile) * num_slabs + ks) * 128
            );
            const ushort4 offs = __ldg(t_offs4 + lane);

            BitStreamSmem bs0, bs1, bs2, bs3;
            bs0.init(slab_u32, static_cast<uint32_t>(offs.x));
            bs1.init(slab_u32, static_cast<uint32_t>(offs.y));
            bs2.init(slab_u32, static_cast<uint32_t>(offs.z));
            bs3.init(slab_u32, static_cast<uint32_t>(offs.w));

            int32_t acc0[BATCH], acc1[BATCH], acc2[BATCH], acc3[BATCH];
            #pragma unroll
            for (int bi = 0; bi < BATCH; ++bi) {
                acc0[bi] = 0; acc1[bi] = 0; acc2[bi] = 0; acc3[bi] = 0;
            }

            const int32_t* qx0 = smem_qx + 0 * QUADS_PER_SUBBLOCK_PAD;
            const int32_t* qx1 = smem_qx + 1 * QUADS_PER_SUBBLOCK_PAD;
            const int32_t* qx2 = smem_qx + 2 * QUADS_PER_SUBBLOCK_PAD;
            const int32_t* qx3 = smem_qx + 3 * QUADS_PER_SUBBLOCK_PAD;

            if constexpr (!IS_QUINARY) {
                // v8 Shifted-Ternary Single-LDS 4-Way ILP with 3-symbol refill amortization (22 vs 32 refills!)
                #pragma unroll 1
                for (int q = 0; q < 63; q += 3) {
                    bs0.maybe_refill(slab_u32);
                    bs1.maybe_refill(slab_u32);
                    bs2.maybe_refill(slab_u32);
                    bs3.maybe_refill(slab_u32);

                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        uint32_t e0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(e0 >> 28);
                        uint32_t e1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(e1 >> 28);
                        uint32_t e2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(e2 >> 28);
                        uint32_t e3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(e3 >> 28);
                        int32_t w0 = static_cast<int32_t>(e0 & 0x03030303u);
                        int32_t w1 = static_cast<int32_t>(e1 & 0x03030303u);
                        int32_t w2 = static_cast<int32_t>(e2 & 0x03030303u);
                        int32_t w3 = static_cast<int32_t>(e3 & 0x03030303u);

                        #pragma unroll
                        for (int bi = 0; bi < BATCH; ++bi) {
                            int off = bi * QUADS_PER_SLAB_PAD + q + s;
                            acc0[bi] = __dp4a(w0, qx0[off], acc0[bi]);
                            acc1[bi] = __dp4a(w1, qx1[off], acc1[bi]);
                            acc2[bi] = __dp4a(w2, qx2[off], acc2[bi]);
                            acc3[bi] = __dp4a(w3, qx3[off], acc3[bi]);
                        }
                    }
                }
                // Tail quad q = 63
                bs0.maybe_refill(slab_u32);
                bs1.maybe_refill(slab_u32);
                bs2.maybe_refill(slab_u32);
                bs3.maybe_refill(slab_u32);
                {
                    uint32_t e0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(e0 >> 28);
                    uint32_t e1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(e1 >> 28);
                    uint32_t e2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(e2 >> 28);
                    uint32_t e3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(e3 >> 28);
                    int32_t w0 = static_cast<int32_t>(e0 & 0x03030303u);
                    int32_t w1 = static_cast<int32_t>(e1 & 0x03030303u);
                    int32_t w2 = static_cast<int32_t>(e2 & 0x03030303u);
                    int32_t w3 = static_cast<int32_t>(e3 & 0x03030303u);
                    #pragma unroll
                    for (int bi = 0; bi < BATCH; ++bi) {
                        int off = bi * QUADS_PER_SLAB_PAD + 63;
                        acc0[bi] = __dp4a(w0, qx0[off], acc0[bi]);
                        acc1[bi] = __dp4a(w1, qx1[off], acc1[bi]);
                        acc2[bi] = __dp4a(w2, qx2[off], acc2[bi]);
                        acc3[bi] = __dp4a(w3, qx3[off], acc3[bi]);
                    }
                }
            } else {
                #pragma unroll 2
                for (int grp = 0; grp < 22; ++grp) {
                    const int qb_idx = grp * 3;
                    bs0.maybe_refill(slab_u32);
                    bs1.maybe_refill(slab_u32);
                    bs2.maybe_refill(slab_u32);
                    bs3.maybe_refill(slab_u32);

                    uint32_t p0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(p0 >> 24);
                    uint32_t p1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(p1 >> 24);
                    uint32_t p2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(p2 >> 24);
                    uint32_t p3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(p3 >> 24);

                    uint32_t q0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(q0 >> 24);
                    uint32_t q1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(q1 >> 24);
                    uint32_t q2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(q2 >> 24);
                    uint32_t q3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(q3 >> 24);

                    int32_t d0 = static_cast<int32_t>((p0 & 0x00FFFFFFu) | (q0 << 24));
                    int32_t d1 = static_cast<int32_t>((p1 & 0x00FFFFFFu) | (q1 << 24));
                    int32_t d2 = static_cast<int32_t>((p2 & 0x00FFFFFFu) | (q2 << 24));
                    int32_t d3 = static_cast<int32_t>((p3 & 0x00FFFFFFu) | (q3 << 24));
                    #pragma unroll
                    for (int bi = 0; bi < BATCH; ++bi) {
                        int off = bi * QUADS_PER_SLAB_PAD + qb_idx;
                        acc0[bi] = __dp4a(d0, qx0[off], acc0[bi]);
                        acc1[bi] = __dp4a(d1, qx1[off], acc1[bi]);
                        acc2[bi] = __dp4a(d2, qx2[off], acc2[bi]);
                        acc3[bi] = __dp4a(d3, qx3[off], acc3[bi]);
                    }

                    bs0.maybe_refill(slab_u32);
                    bs1.maybe_refill(slab_u32);
                    bs2.maybe_refill(slab_u32);
                    bs3.maybe_refill(slab_u32);

                    p0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(p0 >> 24);
                    p1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(p1 >> 24);
                    p2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(p2 >> 24);
                    p3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(p3 >> 24);

                    d0 = static_cast<int32_t>(((q0 >> 8) & 0x0000FFFFu) | (p0 << 16));
                    d1 = static_cast<int32_t>(((q1 >> 8) & 0x0000FFFFu) | (p1 << 16));
                    d2 = static_cast<int32_t>(((q2 >> 8) & 0x0000FFFFu) | (p2 << 16));
                    d3 = static_cast<int32_t>(((q3 >> 8) & 0x0000FFFFu) | (p3 << 16));
                    #pragma unroll
                    for (int bi = 0; bi < BATCH; ++bi) {
                        int off = bi * QUADS_PER_SLAB_PAD + qb_idx + 1;
                        acc0[bi] = __dp4a(d0, qx0[off], acc0[bi]);
                        acc1[bi] = __dp4a(d1, qx1[off], acc1[bi]);
                        acc2[bi] = __dp4a(d2, qx2[off], acc2[bi]);
                        acc3[bi] = __dp4a(d3, qx3[off], acc3[bi]);
                    }

                    q0 = smem_lut0[bs0.lo & 0x3FFu]; bs0.advance(q0 >> 24);
                    q1 = smem_lut0[bs1.lo & 0x3FFu]; bs1.advance(q1 >> 24);
                    q2 = smem_lut0[bs2.lo & 0x3FFu]; bs2.advance(q2 >> 24);
                    q3 = smem_lut0[bs3.lo & 0x3FFu]; bs3.advance(q3 >> 24);

                    d0 = static_cast<int32_t>(((p0 >> 16) & 0x000000FFu) | (q0 << 8));
                    d1 = static_cast<int32_t>(((p1 >> 16) & 0x000000FFu) | (q1 << 8));
                    d2 = static_cast<int32_t>(((p2 >> 16) & 0x000000FFu) | (q2 << 8));
                    d3 = static_cast<int32_t>(((p3 >> 16) & 0x000000FFu) | (q3 << 8));
                    #pragma unroll
                    for (int bi = 0; bi < BATCH; ++bi) {
                        int off = bi * QUADS_PER_SLAB_PAD + qb_idx + 2;
                        acc0[bi] = __dp4a(d0, qx0[off], acc0[bi]);
                        acc1[bi] = __dp4a(d1, qx1[off], acc1[bi]);
                        acc2[bi] = __dp4a(d2, qx2[off], acc2[bi]);
                        acc3[bi] = __dp4a(d3, qx3[off], acc3[bi]);
                    }
                }
            }

            if (valid_row) {
                const int blk0 = ks * SUBBLOCKS_PER_SLAB;
                const __half* sc_row = scales + static_cast<int64_t>(m) * num_groups;
                const float ws0 = __half2float(__ldg(sc_row + ((blk0 + 0) >> grp_shift)));
                const float ws1 = __half2float(__ldg(sc_row + ((blk0 + 1) >> grp_shift)));
                const float ws2 = __half2float(__ldg(sc_row + ((blk0 + 2) >> grp_shift)));
                const float ws3 = __half2float(__ldg(sc_row + ((blk0 + 3) >> grp_shift)));
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    const float* xsc = smem_xsc + bi * SUBBLOCKS_PER_SLAB;
                    if constexpr (!IS_QUINARY) {
                        const int32_t* xs = smem_xsum + bi * SUBBLOCKS_PER_SLAB;
                        acc0[bi] -= xs[0];
                        acc1[bi] -= xs[1];
                        acc2[bi] -= xs[2];
                        acc3[bi] -= xs[3];
                    }
                    y_acc[bi] = fmaf(static_cast<float>(acc0[bi]), ws0 * xsc[0], y_acc[bi]);
                    y_acc[bi] = fmaf(static_cast<float>(acc1[bi]), ws1 * xsc[1], y_acc[bi]);
                    y_acc[bi] = fmaf(static_cast<float>(acc2[bi]), ws2 * xsc[2], y_acc[bi]);
                    y_acc[bi] = fmaf(static_cast<float>(acc3[bi]), ws3 * xsc[3], y_acc[bi]);
                }
            }
        }
        if (ks + 1 < ks_end) {
            if constexpr (WARPS_PER_CTA > 1) {
                __syncthreads();
            } else {
                __syncwarp();
            }
        }
    }

    if (valid_row) {
        if (sk == 0) {
            if (R > 0 && U != nullptr && v_out != nullptr) {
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
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
        }

        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t idx = static_cast<int64_t>(b_offset + bi) * M_orig + m;
            if constexpr (!USE_SPLIT_K) {
                y_out[idx] = from_f32<OutT>(y_acc[bi]);
            } else {
                atomicAdd(&y_split_fp32[idx], y_acc[bi]);
            }
        }
    }
}

// ---- Stage 2B: v8 Zero-Huffman uint4 LDG.E.128 Warp-Striped PackedINT3 (3.000 BPW, 1024-col Slab) ----
// 3x uint4 = 128 weights/lane (6x uint4 in-flight = 256 weights/lane), 4x fewer barriers, ~240+ GB/s!

template <int BATCH>
__device__ __forceinline__ void int3_accum_g32(
    uint32_t p0, uint32_t p1, uint32_t p2,
    const int32_t* smem_qx_base,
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
        const int32_t* xb = smem_qx_base + bi * 256 + qbase;
        acc[bi] = __dp4a(q0, xb[0], acc[bi]);
        acc[bi] = __dp4a(q1, xb[1], acc[bi]);
        acc[bi] = __dp4a(q2, xb[2], acc[bi]);
        acc[bi] = __dp4a(q3, xb[3], acc[bi]);
        acc[bi] = __dp4a(q4, xb[4], acc[bi]);
        acc[bi] = __dp4a(q5, xb[5], acc[bi]);
        acc[bi] = __dp4a(q6, xb[6], acc[bi]);
        acc[bi] = __dp4a(q7, xb[7], acc[bi]);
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

template <typename OutT, int WARPS_PER_CTA, bool USE_SPLIT_K, int BATCH>
__global__ void qlut_int3_gemv_kernel(
    const uint32_t* __restrict__ packed_w,  // [num_tiles, num_h128, 3, 32, 4] uint32 == uint4[num_tiles, num_h128, 3, 32]
    const __half* __restrict__ scales,      // [M_orig, num_groups]
    const int32_t* __restrict__ qx_i8,      // [B, num_blk256 * 66]
    const float* __restrict__ x_scale,      // [B, num_blk256]
    const int32_t* __restrict__ x_sum,      // [B, num_blk256]
    const int8_t* __restrict__ U,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const OutT* __restrict__ bias,
    OutT* __restrict__ y_out,
    float* __restrict__ y_split_fp32,
    int M_orig,
    int num_tiles,
    int num_blk256,
    int num_groups,
    int grp_shift,
    int R,
    int split_k,
    int b_offset
) {
    // 1024-col slab shared activation cache (1 KB for B=1 .. 5 KB for B=5 -> 100% MAX SM OCCUPANCY!)
    __shared__ int32_t smem_qx[BATCH * 256];
    __shared__ float   smem_xsc[BATCH * 4];
    __shared__ int32_t smem_xsum[BATCH * 4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * WARP_SIZE;  // 64 when WPC=2

    const int tile = blockIdx.x * WARPS_PER_CTA + warp_id;
    const int sk = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : 0;

    const bool valid_tile = (tile < num_tiles);
    const int m = tile * WARP_M + lane;
    const bool valid_row = valid_tile && (m < M_orig);

    int blk_start = 0;
    int blk_end = num_blk256;
    if constexpr (USE_SPLIT_K) {
        int per_sk = (num_blk256 + split_k - 1) / split_k;
        blk_start = sk * per_sk;
        blk_end = min(num_blk256, blk_start + per_sk);
        if (blk_start >= blk_end) return;
    }

    const int num_h128 = num_blk256 * 2;
    const uint4* tile_w4 = valid_tile
        ? (reinterpret_cast<const uint4*>(packed_w) + static_cast<int64_t>(tile) * num_h128 * 96)
        : nullptr;

    float y_acc[BATCH];
    #pragma unroll
    for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] = 0.0f;

    // Process 4 blocks (1024 columns) per CTA barrier -> 4x fewer __syncthreads()!
    for (int blk0 = blk_start; blk0 < blk_end; blk0 += 4) {
        const int n_blks = min(4, blk_end - blk0);

        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            const int b = b_offset + bi;
            #pragma unroll
            for (int bl = 0; bl < 4; ++bl) {
                if (bl < n_blks) {
                    const int blk = blk0 + bl;
                    const int32_t* qx_src = qx_i8 + (static_cast<int64_t>(b) * num_blk256 + blk) * QUADS_PER_SUBBLOCK_PAD;
                    for (int i = tid; i < 64; i += CTA_THREADS) {
                        smem_qx[bi * 256 + bl * 64 + i] = __ldg(qx_src + i);
                    }
                }
            }
            if (tid < n_blks) {
                int64_t idx = static_cast<int64_t>(b) * num_blk256 + (blk0 + tid);
                smem_xsc[bi * 4 + tid] = __ldg(x_scale + idx);
                smem_xsum[bi * 4 + tid] = __ldg(x_sum + idx);
            }
        }
        __syncthreads();

        if (valid_tile) {
            for (int bl = 0; bl < n_blks; ++bl) {
                const int blk = blk0 + bl;
                // Issue ALL SIX LDG.E.128 (256 weights/lane = 3,072B/warp) in flight simultaneously!
                const uint4* w4_a = tile_w4 + static_cast<int64_t>(blk * 2) * 96;
                const uint4* w4_b = w4_a + 96;

                const uint4 p0a = __ldg(w4_a + 0 * 32 + lane);
                const uint4 p1a = __ldg(w4_a + 1 * 32 + lane);
                const uint4 p2a = __ldg(w4_a + 2 * 32 + lane);
                const uint4 p0b = __ldg(w4_b + 0 * 32 + lane);
                const uint4 p1b = __ldg(w4_b + 1 * 32 + lane);
                const uint4 p2b = __ldg(w4_b + 2 * 32 + lane);

                int32_t acc[BATCH];
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) acc[bi] = 0;

                const int base_q = bl * 64;
                int3_accum_g32<BATCH>(p0a.x, p1a.x, p2a.x, smem_qx, base_q +  0, acc);
                int3_accum_g32<BATCH>(p0a.y, p1a.y, p2a.y, smem_qx, base_q +  8, acc);
                int3_accum_g32<BATCH>(p0a.z, p1a.z, p2a.z, smem_qx, base_q + 16, acc);
                int3_accum_g32<BATCH>(p0a.w, p1a.w, p2a.w, smem_qx, base_q + 24, acc);
                int3_accum_g32<BATCH>(p0b.x, p1b.x, p2b.x, smem_qx, base_q + 32, acc);
                int3_accum_g32<BATCH>(p0b.y, p1b.y, p2b.y, smem_qx, base_q + 40, acc);
                int3_accum_g32<BATCH>(p0b.z, p1b.z, p2b.z, smem_qx, base_q + 48, acc);
                int3_accum_g32<BATCH>(p0b.w, p1b.w, p2b.w, smem_qx, base_q + 56, acc);

                if (valid_row) {
                    const float ws = __half2float(__ldg(scales + static_cast<int64_t>(m) * num_groups + (blk >> grp_shift)));
                    #pragma unroll
                    for (int bi = 0; bi < BATCH; ++bi) {
                        // Exact symmetric 8-level: sum (2*u - 7) * qx = 2*acc - 7*xsum
                        float dot_w = static_cast<float>(2 * acc[bi] - 7 * smem_xsum[bi * 4 + bl]);
                        y_acc[bi] = fmaf(dot_w, ws * smem_xsc[bi * 4 + bl], y_acc[bi]);
                    }
                }
            }
        }
        if (blk0 + 4 < blk_end) __syncthreads();
    }

    if (valid_row) {
        if (sk == 0) {
            if (R > 0 && U != nullptr && v_out != nullptr) {
                add_lowrank_u_epilogue<BATCH>(U, u_scale, v_out, m, R, b_offset, y_acc);
            }
            if (bias != nullptr) {
                float bv = to_f32(bias[m]);
                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) y_acc[bi] += bv;
            }
        }

        #pragma unroll
        for (int bi = 0; bi < BATCH; ++bi) {
            int64_t idx = static_cast<int64_t>(b_offset + bi) * M_orig + m;
            if constexpr (!USE_SPLIT_K) {
                y_out[idx] = from_f32<OutT>(y_acc[bi]);
            } else {
                atomicAdd(&y_split_fp32[idx], y_acc[bi]);
            }
        }
    }
}

template <typename OutT>
__global__ void qlut_cast_fp32_to_out_kernel(const float* __restrict__ in_f32, OutT* __restrict__ out_t, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out_t[i] = from_f32<OutT>(in_f32[i]);
}

// ---- Reusable static GPU scratch workspace ----

struct ScratchPool {
    torch::Tensor qx_i8;
    torch::Tensor x_scale;
    torch::Tensor x_sum;
    torch::Tensor x_rot;
    torch::Tensor v_out;
    torch::Tensor y_fp32;
    int device_index = -1;

    void ensure(const torch::Device& dev, int64_t n_qx, int64_t n_xsc, int64_t n_xrot, int64_t n_vout, int64_t n_y) {
        bool dev_changed = (device_index != dev.index());
        device_index = dev.index();
        if (dev_changed || !qx_i8.defined() || qx_i8.numel() < n_qx)
            qx_i8 = torch::empty({n_qx}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (dev_changed || !x_scale.defined() || x_scale.numel() < n_xsc)
            x_scale = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (dev_changed || !x_sum.defined() || x_sum.numel() < n_xsc)
            x_sum = torch::empty({n_xsc}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        if (n_xrot > 0 && (dev_changed || !x_rot.defined() || x_rot.numel() < n_xrot))
            x_rot = torch::empty({n_xrot}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (n_vout > 0 && (dev_changed || !v_out.defined() || v_out.numel() < n_vout))
            v_out = torch::empty({n_vout}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (n_y > 0 && (dev_changed || !y_fp32.defined() || y_fp32.numel() < n_y))
            y_fp32 = torch::empty({n_y}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
};

static ScratchPool g_scratch;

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

static int get_max_optin_smem() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (cached <= 0) cached = 49152;
    }
    return cached;
}

// ---- Dispatch for Huffman GEMV v6 ----

template <typename T, bool IS_QUINARY, int WPC, int BATCH>
void launch_huff_chunk(
    cudaStream_t stream,
    const torch::Tensor& bitstream,
    const torch::Tensor& slab_offsets,
    const torch::Tensor& thread_offs,
    const torch::Tensor& dec_lut,
    const torch::Tensor& scales,
    const int8_t* U_ptr,
    const __half* usc_ptr,
    const float* vout_ptr,
    const T* bias_ptr,
    torch::Tensor& y_out,
    int M_orig, int num_tiles, int num_slabs, int num_groups, int grp_shift, int R,
    int slab_stride, int smem_bytes, int m_int, int k_int, float scale_mult, int split_k, int b_offset
) {
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    if (split_k == 1) {
        static int c_max = 48 * 1024;
        if (smem_bytes > c_max) {
            cudaFuncSetAttribute(qlut_gemv_v6_kernel<T, IS_QUINARY, WPC, false, BATCH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            c_max = smem_bytes;
        }
        qlut_gemv_v6_kernel<T, IS_QUINARY, WPC, false, BATCH><<<dim3(grid_m, 1), WPC * WARP_SIZE, smem_bytes, stream>>>(
            bitstream.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr()),
            reinterpret_cast<const uint16_t*>(thread_offs.data_ptr()),
            reinterpret_cast<const uint16_t*>(dec_lut.data_ptr()),
            reinterpret_cast<const __half*>(scales.data_ptr()),
            g_scratch.qx_i8.data_ptr<int32_t>(),
            g_scratch.x_scale.data_ptr<float>(),
            g_scratch.x_sum.data_ptr<int32_t>(),
            U_ptr, usc_ptr, vout_ptr, bias_ptr,
            reinterpret_cast<T*>(y_out.data_ptr()), nullptr,
            M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, 1, b_offset
        );
    } else {
        static int c_max_s = 48 * 1024;
        if (smem_bytes > c_max_s) {
            cudaFuncSetAttribute(qlut_gemv_v6_kernel<T, IS_QUINARY, WPC, true, BATCH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            c_max_s = smem_bytes;
        }
        qlut_gemv_v6_kernel<T, IS_QUINARY, WPC, true, BATCH><<<dim3(grid_m, split_k), WPC * WARP_SIZE, smem_bytes, stream>>>(
            bitstream.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr()),
            reinterpret_cast<const uint16_t*>(thread_offs.data_ptr()),
            reinterpret_cast<const uint16_t*>(dec_lut.data_ptr()),
            reinterpret_cast<const __half*>(scales.data_ptr()),
            g_scratch.qx_i8.data_ptr<int32_t>(),
            g_scratch.x_scale.data_ptr<float>(),
            g_scratch.x_sum.data_ptr<int32_t>(),
            U_ptr, usc_ptr, vout_ptr, bias_ptr,
            nullptr, g_scratch.y_fp32.data_ptr<float>(),
            M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_offset
        );
    }
}

template <typename T, bool IS_QUINARY, int BATCH>
void dispatch_huff_wpc(
    cudaStream_t stream,
    const torch::Tensor& bitstream, const torch::Tensor& slab_offsets,
    const torch::Tensor& thread_offs, const torch::Tensor& dec_lut, const torch::Tensor& scales,
    const int8_t* U_ptr, const __half* usc_ptr, const float* vout_ptr, const T* bias_ptr,
    torch::Tensor& y_out,
    int M_orig, int num_tiles, int num_slabs, int num_groups, int grp_shift, int R,
    int slab_stride, int m_int, int k_int, float scale_mult, int split_k, int b_offset
) {
    constexpr int BASE_SMEM = 4096
        + align16(BATCH * QUADS_PER_SLAB_PAD * 4)
        + 2 * align16(BATCH * SUBBLOCKS_PER_SLAB * 4);
    // Single-buffered slabs -> WPC=4 fits in <=36 KB -> 12-16 active warps/SM!
    const int smem_4w = BASE_SMEM + 4 * slab_stride;
    const int smem_2w = BASE_SMEM + 2 * slab_stride;
    const int smem_1w = BASE_SMEM + 1 * slab_stride;
    const int max_optin = get_max_optin_smem();

    if (smem_4w <= 36 * 1024 && num_tiles >= 64) {
        launch_huff_chunk<T, IS_QUINARY, 4, BATCH>(
            stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
            U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
            M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, smem_4w,
            m_int, k_int, scale_mult, split_k, b_offset
        );
    } else if (smem_2w <= min(max_optin, 44 * 1024)) {
        launch_huff_chunk<T, IS_QUINARY, 2, BATCH>(
            stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
            U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
            M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, smem_2w,
            m_int, k_int, scale_mult, split_k, b_offset
        );
    } else {
        launch_huff_chunk<T, IS_QUINARY, 1, BATCH>(
            stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
            U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
            M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, smem_1w,
            m_int, k_int, scale_mult, split_k, b_offset
        );
    }
}

template <typename T, bool IS_QUINARY>
void launch_huff_typed(
    const torch::Tensor& x, const torch::Tensor& bitstream, const torch::Tensor& slab_offsets,
    const torch::Tensor& thread_offs, const torch::Tensor& dec_lut, const torch::Tensor& scales,
    const torch::Tensor& U, const torch::Tensor& u_scale, const torch::Tensor& V, const torch::Tensor& v_scale,
    const c10::optional<torch::Tensor>& bias, torch::Tensor& y_out,
    int M_orig, int K_orig, int K_pad, int group_k, int max_slab_bytes,
    int m_int, int k_int, float scale_mult
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = static_cast<int>(x.size(0));
    const int num_tiles = static_cast<int>(slab_offsets.size(0));
    const int num_slabs = static_cast<int>(slab_offsets.size(1)) - 1;
    const int num_blk256 = K_pad / SUBBLOCK_K;
    const int num_groups = static_cast<int>(scales.size(1));
    const int R = (U.numel() > 0) ? static_cast<int>(U.size(1)) : 0;
    const int grp_shift = (group_k == 256) ? 0 : ((group_k == 512) ? 1 : 2);
    const int slab_stride = align16(max_slab_bytes);

    const int approx_wpc = (slab_stride <= 7200 && num_tiles >= 64) ? 4 : 2;
    const int grid_m = (num_tiles + approx_wpc - 1) / approx_wpc;
    const int num_sms = get_sm_count();
    int split_k = 1;
    if (num_slabs >= 4 && grid_m < num_sms * 2) {
        int target_ctas = num_sms * 3;
        split_k = min(num_slabs, max(1, (target_ctas + grid_m - 1) / grid_m));
        split_k = min(split_k, 4);
    }

    const int64_t n_qx = static_cast<int64_t>(B) * num_blk256 * QUADS_PER_SUBBLOCK_PAD;
    const int64_t n_xsc = static_cast<int64_t>(B) * num_blk256;
    const int64_t n_xrot = (R > 0) ? static_cast<int64_t>(B) * K_pad : 0;
    const int64_t n_vout = (R > 0) ? static_cast<int64_t>(B) * R : 0;
    const int64_t n_y = (split_k > 1) ? static_cast<int64_t>(B) * M_orig : 0;
    g_scratch.ensure(x.device(), n_qx, n_xsc, n_xrot, n_vout, n_y);

    qlut_fwht256_quant_kernel<T><<<dim3(num_blk256, B), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const T*>(x.data_ptr()),
        (R > 0) ? g_scratch.x_rot.data_ptr<float>() : nullptr,
        g_scratch.qx_i8.data_ptr<int32_t>(),
        g_scratch.x_scale.data_ptr<float>(),
        g_scratch.x_sum.data_ptr<int32_t>(),
        K_orig, K_pad, num_blk256
    );
    if (R > 0) {
        qlut_v_proj_kernel<<<dim3(R, B), 256, 0, stream>>>(
            V.data_ptr<int8_t>(), reinterpret_cast<const __half*>(v_scale.data_ptr()),
            g_scratch.x_rot.data_ptr<float>(), g_scratch.v_out.data_ptr<float>(), R, K_pad
        );
    }
    if (split_k > 1) cudaMemsetAsync(g_scratch.y_fp32.data_ptr<float>(), 0, n_y * sizeof(float), stream);

    const int8_t* U_ptr = (R > 0) ? U.data_ptr<int8_t>() : nullptr;
    const __half* usc_ptr = (R > 0) ? reinterpret_cast<const __half*>(u_scale.data_ptr()) : nullptr;
    const float* vout_ptr = (R > 0) ? g_scratch.v_out.data_ptr<float>() : nullptr;
    const T* bias_ptr = (bias.has_value() && bias->defined()) ? reinterpret_cast<const T*>(bias->data_ptr()) : nullptr;

    int b_off = 0;
    while (b_off < B) {
        int rem = B - b_off;
        if (rem >= 5) {
            dispatch_huff_wpc<T, IS_QUINARY, 5>(
                stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
                U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
                M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_off
            );
            b_off += 5;
        } else if (rem == 4) {
            dispatch_huff_wpc<T, IS_QUINARY, 4>(
                stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
                U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
                M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_off
            );
            b_off += 4;
        } else if (rem == 3) {
            dispatch_huff_wpc<T, IS_QUINARY, 3>(
                stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
                U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
                M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_off
            );
            b_off += 3;
        } else if (rem == 2) {
            dispatch_huff_wpc<T, IS_QUINARY, 2>(
                stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
                U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
                M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_off
            );
            b_off += 2;
        } else {
            dispatch_huff_wpc<T, IS_QUINARY, 1>(
                stream, bitstream, slab_offsets, thread_offs, dec_lut, scales,
                U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out,
                M_orig, num_tiles, num_slabs, num_groups, grp_shift, R, slab_stride, m_int, k_int, scale_mult, split_k, b_off
            );
            b_off += 1;
        }
    }
    if (split_k > 1) {
        int total_out = B * M_orig;
        qlut_cast_fp32_to_out_kernel<T><<<(total_out + 255) / 256, 256, 0, stream>>>(
            g_scratch.y_fp32.data_ptr<float>(), reinterpret_cast<T*>(y_out.data_ptr()), total_out
        );
    }
}

// ---- Dispatch for v8 Zero-Huffman uint4 Warp-Striped PackedINT3 ----

template <typename T, int BATCH>
void launch_int3_chunk(
    cudaStream_t stream,
    const torch::Tensor& packed_w, const torch::Tensor& scales,
    const int8_t* U_ptr, const __half* usc_ptr, const float* vout_ptr, const T* bias_ptr,
    torch::Tensor& y_out,
    int M_orig, int num_tiles, int num_blk256, int num_groups, int grp_shift, int R, int split_k, int b_offset
) {
    constexpr int WPC = 2;  // 64 threads/CTA: 100% active qx load, 2x CTAs, halves barrier skew!
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    if (split_k == 1) {
        qlut_int3_gemv_kernel<T, WPC, false, BATCH><<<dim3(grid_m, 1), WPC * WARP_SIZE, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(packed_w.data_ptr()),
            reinterpret_cast<const __half*>(scales.data_ptr()),
            g_scratch.qx_i8.data_ptr<int32_t>(),
            g_scratch.x_scale.data_ptr<float>(),
            g_scratch.x_sum.data_ptr<int32_t>(),
            U_ptr, usc_ptr, vout_ptr, bias_ptr,
            reinterpret_cast<T*>(y_out.data_ptr()), nullptr,
            M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, 1, b_offset
        );
    } else {
        qlut_int3_gemv_kernel<T, WPC, true, BATCH><<<dim3(grid_m, split_k), WPC * WARP_SIZE, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(packed_w.data_ptr()),
            reinterpret_cast<const __half*>(scales.data_ptr()),
            g_scratch.qx_i8.data_ptr<int32_t>(),
            g_scratch.x_scale.data_ptr<float>(),
            g_scratch.x_sum.data_ptr<int32_t>(),
            U_ptr, usc_ptr, vout_ptr, bias_ptr,
            nullptr, g_scratch.y_fp32.data_ptr<float>(),
            M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_offset
        );
    }
}

template <typename T>
void launch_int3_typed(
    const torch::Tensor& x, const torch::Tensor& packed_w, const torch::Tensor& scales,
    const torch::Tensor& U, const torch::Tensor& u_scale, const torch::Tensor& V, const torch::Tensor& v_scale,
    const c10::optional<torch::Tensor>& bias, torch::Tensor& y_out,
    int M_orig, int K_orig, int K_pad, int group_k
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = static_cast<int>(x.size(0));
    const int num_tiles = static_cast<int>(packed_w.size(0));
    const int num_blk256 = K_pad / SUBBLOCK_K;
    const int num_groups = static_cast<int>(scales.size(1));
    const int R = (U.numel() > 0) ? static_cast<int>(U.size(1)) : 0;
    const int grp_shift = (group_k == 256) ? 0 : ((group_k == 512) ? 1 : 2);

    constexpr int WPC = 2;
    const int grid_m = (num_tiles + WPC - 1) / WPC;
    const int num_sms = get_sm_count();
    int split_k = 1;
    // Target >= 8 warps/SM (4 CTAs/SM at WPC=2) across RTX 4060 (24 SMs), L4 (58 SMs), and L40S (142 SMs)
    if (num_blk256 >= 8 && grid_m < num_sms * 4) {
        int target_ctas = num_sms * 5;
        split_k = min(num_blk256 / 4, max(1, (target_ctas + grid_m - 1) / grid_m));
        split_k = max(1, min(split_k, 6));
    }

    const int64_t n_qx = static_cast<int64_t>(B) * num_blk256 * QUADS_PER_SUBBLOCK_PAD;
    const int64_t n_xsc = static_cast<int64_t>(B) * num_blk256;
    const int64_t n_xrot = (R > 0) ? static_cast<int64_t>(B) * K_pad : 0;
    const int64_t n_vout = (R > 0) ? static_cast<int64_t>(B) * R : 0;
    const int64_t n_y = (split_k > 1) ? static_cast<int64_t>(B) * M_orig : 0;
    g_scratch.ensure(x.device(), n_qx, n_xsc, n_xrot, n_vout, n_y);

    qlut_fwht256_quant_kernel<T><<<dim3(num_blk256, B), WARP_SIZE, 0, stream>>>(
        reinterpret_cast<const T*>(x.data_ptr()),
        (R > 0) ? g_scratch.x_rot.data_ptr<float>() : nullptr,
        g_scratch.qx_i8.data_ptr<int32_t>(),
        g_scratch.x_scale.data_ptr<float>(),
        g_scratch.x_sum.data_ptr<int32_t>(),
        K_orig, K_pad, num_blk256
    );
    if (R > 0) {
        qlut_v_proj_kernel<<<dim3(R, B), 256, 0, stream>>>(
            V.data_ptr<int8_t>(), reinterpret_cast<const __half*>(v_scale.data_ptr()),
            g_scratch.x_rot.data_ptr<float>(), g_scratch.v_out.data_ptr<float>(), R, K_pad
        );
    }
    if (split_k > 1) cudaMemsetAsync(g_scratch.y_fp32.data_ptr<float>(), 0, n_y * sizeof(float), stream);

    const int8_t* U_ptr = (R > 0) ? U.data_ptr<int8_t>() : nullptr;
    const __half* usc_ptr = (R > 0) ? reinterpret_cast<const __half*>(u_scale.data_ptr()) : nullptr;
    const float* vout_ptr = (R > 0) ? g_scratch.v_out.data_ptr<float>() : nullptr;
    const T* bias_ptr = (bias.has_value() && bias->defined()) ? reinterpret_cast<const T*>(bias->data_ptr()) : nullptr;

    int b_off = 0;
    while (b_off < B) {
        int rem = B - b_off;
        if (rem >= 5) {
            launch_int3_chunk<T, 5>(stream, packed_w, scales, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out, M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_off);
            b_off += 5;
        } else if (rem == 4) {
            launch_int3_chunk<T, 4>(stream, packed_w, scales, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out, M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_off);
            b_off += 4;
        } else if (rem == 3) {
            launch_int3_chunk<T, 3>(stream, packed_w, scales, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out, M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_off);
            b_off += 3;
        } else if (rem == 2) {
            launch_int3_chunk<T, 2>(stream, packed_w, scales, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out, M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_off);
            b_off += 2;
        } else {
            launch_int3_chunk<T, 1>(stream, packed_w, scales, U_ptr, usc_ptr, vout_ptr, bias_ptr, y_out, M_orig, num_tiles, num_blk256, num_groups, grp_shift, R, split_k, b_off);
            b_off += 1;
        }
    }
    if (split_k > 1) {
        int total_out = B * M_orig;
        qlut_cast_fp32_to_out_kernel<T><<<(total_out + 255) / 256, 256, 0, stream>>>(
            g_scratch.y_fp32.data_ptr<float>(), reinterpret_cast<T*>(y_out.data_ptr()), total_out
        );
    }
}

torch::Tensor qlut_gemv_forward(
    torch::Tensor x, torch::Tensor bitstream, torch::Tensor slab_offsets,
    torch::Tensor thread_offs, torch::Tensor dec_lut, torch::Tensor scales,
    torch::Tensor U, torch::Tensor u_scale, torch::Tensor V, torch::Tensor v_scale,
    c10::optional<torch::Tensor> bias,
    int64_t M_orig, int64_t K_orig, int64_t K_pad, int64_t group_k, int64_t max_slab_bytes,
    bool is_quinary, int64_t m_int, int64_t k_int, double scale_mult
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be contiguous 2D CUDA [B, K_orig]");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    auto disp = [&](auto tag) {
        using T = decltype(tag);
        if (is_quinary) {
            launch_huff_typed<T, true>(
                x, bitstream, slab_offsets, thread_offs, dec_lut, scales, U, u_scale, V, v_scale, bias, y_out,
                static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad),
                static_cast<int>(group_k), static_cast<int>(max_slab_bytes),
                static_cast<int>(m_int), static_cast<int>(k_int), static_cast<float>(scale_mult)
            );
        } else {
            launch_huff_typed<T, false>(
                x, bitstream, slab_offsets, thread_offs, dec_lut, scales, U, u_scale, V, v_scale, bias, y_out,
                static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad),
                static_cast<int>(group_k), static_cast<int>(max_slab_bytes), 1, 2, 1.0f
            );
        }
    };
    if (x.scalar_type() == torch::kBFloat16) disp(__nv_bfloat16{});
    else { TORCH_CHECK(x.scalar_type() == torch::kFloat16, "Expected bf16 or fp16"); disp(__half{}); }
    return y_out;
}

torch::Tensor qlut_int3_gemv_forward(
    torch::Tensor x, torch::Tensor packed_w, torch::Tensor scales,
    torch::Tensor U, torch::Tensor u_scale, torch::Tensor V, torch::Tensor v_scale,
    c10::optional<torch::Tensor> bias,
    int64_t M_orig, int64_t K_orig, int64_t K_pad, int64_t group_k
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "x must be contiguous 2D CUDA [B, K_orig]");
    auto y_out = torch::empty({x.size(0), M_orig}, x.options());
    if (x.scalar_type() == torch::kBFloat16) {
        launch_int3_typed<__nv_bfloat16>(
            x, packed_w, scales, U, u_scale, V, v_scale, bias, y_out,
            static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad), static_cast<int>(group_k)
        );
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kFloat16, "Expected bf16 or fp16");
        launch_int3_typed<__half>(
            x, packed_w, scales, U, u_scale, V, v_scale, bias, y_out,
            static_cast<int>(M_orig), static_cast<int>(K_orig), static_cast<int>(K_pad), static_cast<int>(group_k)
        );
    }
    return y_out;
}

}  // namespace qlut

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qlut_gemv_forward", &qlut::qlut_gemv_forward, "QuinaryLUT v8 Shifted-Ternary Single-LDS & Quinary3 GEMV (B=1..5)");
    m.def("qlut_int3_gemv_forward", &qlut::qlut_int3_gemv_forward, "QuinaryLUT v8 Zero-Huffman uint4 PackedINT3 GEMV (B=1..5)");
}
