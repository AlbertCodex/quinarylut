"""QuinaryLUT v14b: Shannon Reverse Water-Filling vs Global Hadamard (SpinQuant) + H-SVD + GPQ!

Clean, leak-free, 0-training PPL shootout on full 28-layer Qwen/Qwen3-1.7B (Modal L40S, ~3 min, ~$0.10):
  - Unified Multi-Rate Bitshift Trellis: s_bits in {3, 4, 5, 6} -> {1.5, 2.0, 2.5, 3.0} BPW on {3,4,5,6}*uint4!
  - Diverse leak-free calibration: 32x512 WikiText-2 TRAIN + 16x512 MBPP/CodeAlpaca TRAIN (0 overlap with eval!)
  - Evaluated on BOTH unseen WikiText-2 TEST (32x512) AND unseen HumanEval Code (16x512)!

Tests:
  S0_v13_Uniform_2.062:     Baseline v13 (Right H_256, uniform 2.0625 BPW, Q=9)
  S1_GlobalH_Uniform_2.062: Full K-dim Global Hadamard (SpinQuant/QuaRot style, 2.0625 BPW)
  S2_ShannonRWF_Same_2.062: Exact Shannon Reverse Water-Filling over H_kk-permuted H_256 blocks (EXACT 2.0625 BPW!)
  S3_ShannonRWF_Shrink_181: Exact Shannon RWF with -12.5% SHRINK (1.8125 BPW -> saves ~750 MB on 27B!)
  S4_ShannonRWF_Q10_2.062:  Shannon RWF (2.0625 BPW) + Q=10 (1024-entry = 2 KB int8x2 SMEM LUT)
  S5_ShannonRWF_GPQ_2.062:  Shannon RWF (2.0625 BPW) + Nullspace-Safe Student-Aware GPQ (diverse calib!)
  S6_ShannonRWF_HSVD16:     Shannon RWF (2.0625 BPW) + exact H^(1/2)-weighted Rank-16 SVD (+0.03 BPW!)
  S7_HolyGrail_Shrink_188:  Shannon RWF (1.81 BPW) + Q=10 + GPQ + H-SVD16 (~1.88 BPW, ~9% SMALLER than v13!)
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-scout-v14b-shannon")

_MULTI_RATE_VITERBI_4_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int N_STATES = 256;

__device__ __forceinline__ uint32_t qtip_hash(uint32_t u, int q_shift) {
    if (q_shift == 0) return u;
    return (u * 0x9E3779B1u) >> q_shift;
}

template <int S_BITS>
__global__ void qtip_viterbi_mr4_kernel(
    const float* __restrict__ X,
    const float* __restrict__ h_w,
    const float* __restrict__ cb,
    const uint8_t* __restrict__ init_st,
    uint8_t* __restrict__ out_sym,
    int16_t* __restrict__ out_idx,
    float* __restrict__ out_q,
    uint8_t* __restrict__ out_end_st,
    int M, int n_steps, int emit_steps, int cb_size, int q_shift
) {
    constexpr int N_BRANCH = 1 << S_BITS;
    constexpr int REM_BITS = 8 - S_BITS;
    constexpr int SYM_MASK = N_BRANCH - 1;

    extern __shared__ uint8_t smem[];
    float* s_cb = reinterpret_cast<float*>(smem);
    float* s_cost = s_cb + cb_size * 2;
    float* s_next_cost = s_cost + N_STATES;
    uint8_t* s_bp = reinterpret_cast<uint8_t*>(s_next_cost + N_STATES);

    const int tid = threadIdx.x;
    for (int i = tid; i < cb_size * 2; i += N_STATES) {
        s_cb[i] = cb[i];
    }

    const int m = blockIdx.x;
    if (m >= M) return;

    const int st0 = (init_st != nullptr) ? static_cast<int>(init_st[m]) : 0;
    s_cost[tid] = (tid == st0) ? 0.0f : 1e30f;
    __syncthreads();

    const float* x_row = X + static_cast<int64_t>(m) * (2 * n_steps);
    const int s_hi = tid >> S_BITS;

    for (int t = 0; t < n_steps; ++t) {
        const float x0 = x_row[2 * t];
        const float x1 = x_row[2 * t + 1];
        const float w0 = h_w[2 * t];
        const float w1 = h_w[2 * t + 1];

        float best_c = 1e30f;
        int best_p = 0;

        #pragma unroll 4
        for (int p = 0; p < N_BRANCH; ++p) {
            const int s_prev = (p << REM_BITS) | s_hi;
            const float prev_c = s_cost[s_prev];
            if (prev_c >= 1e29f) continue;
            const uint32_t u = static_cast<uint32_t>((p << 8) | tid);
            const uint32_t idx = qtip_hash(u, q_shift);
            const float d0 = x0 - s_cb[idx * 2];
            const float d1 = x1 - s_cb[idx * 2 + 1];
            const float c = prev_c + w0 * d0 * d0 + w1 * d1 * d1;
            if (c < best_c) {
                best_c = c;
                best_p = p;
            }
        }
        s_next_cost[tid] = best_c;
        s_bp[t * N_STATES + tid] = static_cast<uint8_t>(best_p);
        __syncthreads();
        s_cost[tid] = s_next_cost[tid];
        __syncthreads();
    }

    __shared__ float red_val[N_STATES];
    __shared__ int red_idx[N_STATES];
    red_val[tid] = s_cost[tid];
    red_idx[tid] = tid;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off) {
            if (red_val[tid + off] < red_val[tid]) {
                red_val[tid] = red_val[tid + off];
                red_idx[tid] = red_idx[tid + off];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int s_cur = red_idx[0];
        uint8_t* sym_row = out_sym + static_cast<int64_t>(m) * emit_steps;
        int16_t* idx_row = out_idx + static_cast<int64_t>(m) * emit_steps;
        float* q_row = out_q + static_cast<int64_t>(m) * (2 * emit_steps);

        for (int t = n_steps - 1; t >= 0; --t) {
            if (t == emit_steps - 1 && out_end_st != nullptr) {
                out_end_st[m] = static_cast<uint8_t>(s_cur);
            }
            const int p = static_cast<int>(s_bp[t * N_STATES + s_cur]);
            const uint32_t u = static_cast<uint32_t>((p << 8) | s_cur);
            if (t < emit_steps) {
                const uint32_t idx = qtip_hash(u, q_shift);
                sym_row[t] = static_cast<uint8_t>(s_cur & SYM_MASK);
                idx_row[t] = static_cast<int16_t>(idx);
                q_row[2 * t] = s_cb[idx * 2];
                q_row[2 * t + 1] = s_cb[idx * 2 + 1];
            }
            s_cur = (p << REM_BITS) | (s_cur >> S_BITS);
        }
    }
}

} // namespace

std::vector<torch::Tensor> qtip_viterbi_mr4(
    torch::Tensor X,
    torch::Tensor h_w,
    torch::Tensor cb,
    c10::optional<torch::Tensor> init_st_opt,
    int64_t emit_steps,
    int64_t q_shift,
    int64_t s_bits
) {
    const int M = static_cast<int>(X.size(0));
    const int n_steps = static_cast<int>(X.size(1)) / 2;
    const int cb_size = static_cast<int>(cb.size(0));

    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto opts_i16 = torch::TensorOptions().dtype(torch::kInt16).device(X.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());

    auto out_sym = torch::empty({M, emit_steps}, opts_u8);
    auto out_idx = torch::empty({M, emit_steps}, opts_i16);
    auto out_q = torch::empty({M, 2 * emit_steps}, opts_f32);
    auto out_end_st = torch::empty({M}, opts_u8);

    const uint8_t* init_ptr = init_st_opt.has_value() ? init_st_opt.value().data_ptr<uint8_t>() : nullptr;
    const size_t smem_bytes = static_cast<size_t>(cb_size * 2 + 2 * N_STATES) * sizeof(float)
                              + static_cast<size_t>(n_steps * N_STATES);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        fn<<<M, N_STATES, smem_bytes, stream>>>(
            X.data_ptr<float>(), h_w.data_ptr<float>(), cb.data_ptr<float>(), init_ptr,
            out_sym.data_ptr<uint8_t>(), out_idx.data_ptr<int16_t>(), out_q.data_ptr<float>(),
            out_end_st.data_ptr<uint8_t>(), M, n_steps, static_cast<int>(emit_steps), cb_size, static_cast<int>(q_shift)
        );
    };
    if (s_bits == 3) launch(qtip_viterbi_mr4_kernel<3>);
    else if (s_bits == 4) launch(qtip_viterbi_mr4_kernel<4>);
    else if (s_bits == 5) launch(qtip_viterbi_mr4_kernel<5>);
    else if (s_bits == 6) launch(qtip_viterbi_mr4_kernel<6>);
    else TORCH_CHECK(false, "s_bits must be 3, 4, 5, or 6");

    return {out_sym, out_idx, out_q, out_end_st};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_viterbi_mr4", &qtip_viterbi_mr4, "4-rate Bitshift Trellis Viterbi (1.5 / 2.0 / 2.5 / 3.0 BPW)");
}
"""


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def run_shannon_scout() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.masking_utils import create_causal_mask

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14b Shannon Reverse Water-Filling Shootout", flush=True)

    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_mr4_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    mr_ext = load_inline(
        name="qtip_viterbi_mr4_v1",
        cpp_sources="",
        cuda_sources=_MULTI_RATE_VITERBI_4_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )
    VOLUME.commit()

    # Train universal Gaussian codebooks for Q=9 (1 KB SMEM) & Q=10 (2 KB SMEM) across s_bits in {3,4,5,6}!
    cbs: dict[tuple[int, int], torch.Tensor] = {}
    cb_rms: dict[tuple[int, int], float] = {}
    gen = torch.Generator(device=device).manual_seed(77)
    G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
    G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
    ones_h = torch.ones((256,), dtype=torch.float32, device=device)

    print("\n=== GAUSSIAN SQNR: Q=9 (1 KB SMEM) vs Q=10 (2 KB SMEM) across 1.5 / 2.0 / 2.5 / 3.0 BPW ===", flush=True)
    sq_table: dict[str, float] = {}
    for q_bits in (9, 10):
        cb_sz = 1 << q_bits
        q_sh = 32 - q_bits
        for sb in (3, 4, 5, 6):
            cb = torch.randn((cb_sz, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
            for it in range(14):
                _, idx, _, _ = mr_ext.qtip_viterbi_mr4(G_tr, ones_h, cb.contiguous(), None, 128, q_sh, sb)
                if it < 13:
                    fi = idx.reshape(-1).long()
                    cnt = torch.zeros((cb_sz,), dtype=torch.float32, device=device)
                    sums = torch.zeros((cb_sz, 2), dtype=torch.float32, device=device)
                    cnt.scatter_add_(0, fi, torch.ones_like(fi, dtype=torch.float32))
                    sums.scatter_add_(0, fi.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
                    v = cnt > 4.0
                    cb[v] = sums[v] / cnt[v].unsqueeze(1)
            _, _, qv, _ = mr_ext.qtip_viterbi_mr4(G_val, ones_h, cb.contiguous(), None, 128, q_sh, sb)
            sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - qv) ** 2).mean()), 1e-12))
            cbs[(q_bits, sb)] = cb.to(torch.float16).float().contiguous()
            cb_rms[(q_bits, sb)] = float(cbs[(q_bits, sb)].pow(2).mean().sqrt().clamp_min(1e-5).item())
            sq_table[f"Q{q_bits}_{sb/2:.1f}bpw"] = round(sq, 2)
            print(f"  Q={q_bits:2d} ({cb_sz*2//1024} KB SMEM) | {sb/2:.1f} BPW ({sb}*uint4): Val SQNR = {sq:.2f} dB", flush=True)

    # Global orthogonal Walsh-Hadamard (for exact SpinQuant / QuaRot comparison on K = 2048 or 6144!)
    _orth_cache: dict[int, torch.Tensor] = {}

    def get_global_orth(K: int) -> torch.Tensor:
        if K in _orth_cache:
            return _orth_cache[K]
        # Exact power-of-2 Sylvester Hadamard if pow2, else exact QR orthogonal matrix (SpinQuant ideal!)
        if (K & (K - 1)) == 0:
            H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            while H.shape[0] < K:
                H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
            H = H / math.sqrt(K)
            # Random sign flip for true randomized Hadamard
            g = torch.Generator(device=device).manual_seed(123 + K)
            sgn = torch.where(torch.randint(0, 2, (K,), device=device, generator=g) == 0, -1.0, 1.0)
            H = H * sgn.unsqueeze(1)
            _orth_cache[K] = H
        else:
            # Exact Kronecker product: H_256 (x) Q_{K//256} (exact orthogonal, fast, zero bias!)
            n_b = K // 256
            g = torch.Generator(device=device).manual_seed(123 + K)
            A = torch.randn((n_b, n_b), dtype=torch.float32, device=device, generator=g)
            Q_b, _ = torch.linalg.qr(A)
            H256 = get_global_orth(256)
            _orth_cache[K] = torch.kron(Q_b.contiguous(), H256.contiguous()).contiguous()
        return _orth_cache[K]

    def shannon_rwf_block_rates(h_diag_sorted: torch.Tensor, target_s_avg: float) -> dict[int, int]:
        """Exact Shannon Reverse Water-Filling over 256-col blocks!
        Given descending H_kk sorted columns, allocates s_bits in {3,4,5,6} (1.5/2.0/2.5/3.0 BPW)
        per 256-col block to maximize geometric-mean SQNR subject to mean(s_bits) == target_s_avg!
        """
        n_blk = h_diag_sorted.numel() // 256
        # Block energy = mean H_kk inside each 256-col bucket
        lam = h_diag_sorted[: n_blk * 256].reshape(n_blk, 256).mean(dim=1).clamp_min(1e-12)
        log_lam = torch.log2(lam)
        # Continuous Shannon optimal s_bits = 2 * R_g* = target_s_avg + (log2(lam_g) - mean(log2(lam)))
        # Note: R_g* = R_avg + 0.5 * (log2(lam_g) - mean(log2(lam))), and s_bits = 2 * R_g* !
        s_cont = target_s_avg + (log_lam - log_lam.mean())
        s_int = torch.round(s_cont).clamp(3, 6).to(torch.int64).tolist()
        # Exact budget matching (greedy adjustment by largest fractional gain/loss!)
        target_sum = int(round(target_s_avg * n_blk))
        cur_sum = sum(s_int)
        s_cont_l = s_cont.tolist()
        while cur_sum < target_sum:
            best_i = max((i for i in range(n_blk) if s_int[i] < 6), key=lambda i: s_cont_l[i] - s_int[i], default=-1)
            if best_i < 0:
                break
            s_int[best_i] += 1
            cur_sum += 1
        while cur_sum > target_sum:
            best_i = min((i for i in range(n_blk) if s_int[i] > 3), key=lambda i: s_cont_l[i] - s_int[i], default=-1)
            if best_i < 0:
                break
            s_int[best_i] -= 1
            cur_sum -= 1
        return {bi: s_int[bi] for bi in range(n_blk)}

    @torch.inference_mode()
    def quantize_linear_v14(
        W_orig: torch.Tensor,
        H_orig: torch.Tensor,
        *,
        q_bits: int = 9,
        mode: str = "uniform",       # "uniform" | "global_h" | "shannon_rwf"
        target_s_avg: float = 4.0,   # 4.0 -> 2.00 BPW, 3.5 -> 1.75 BPW!
        hsvd_rank: int = 0,          # optional H^(1/2)-weighted micro-SVD rank (e.g. 16)!
        target_W: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        W_work = (target_W if target_W is not None else W_orig).to(device=device, dtype=torch.float32)
        H_work = H_orig.to(device=device, dtype=torch.float32)
        M, K = W_work.shape
        extra_bits = 0.0

        # Optional H^(1/2)-weighted Rank-r Micro-SVD BEFORE Trellis!
        W_lr = None
        if hsvd_rank > 0:
            H_sym = 0.5 * (H_work + H_work.T)
            lam_h = 0.01 * float(H_sym.diagonal().mean().clamp_min(1e-8))
            L_h = torch.linalg.cholesky(H_sym + lam_h * torch.eye(K, device=device))  # H = L L^T
            # W_metric = W @ L  (so ||(W_hat - W) L||_F^2 = tr((W_hat - W) H (W_hat - W)^T)!)
            W_met = W_work @ L_h
            U_s, S_s, Vh_s = torch.svd_lowrank(W_met, q=min(hsvd_rank + 8, min(M, K) - 1), niter=3)
            U_r = (U_s[:, :hsvd_rank] * S_s[:hsvd_rank].unsqueeze(0)).to(torch.float16).float()
            # Map V back to original weight space: V_r = L^{-T} V_s -> solve L^T V_r^T = V_s^T
            V_r = torch.linalg.solve_triangular(L_h.T, Vh_s[:, :hsvd_rank], upper=True).T.to(torch.float16).float()  # [r, K]
            W_lr = U_r @ V_r
            W_work = W_work - W_lr
            extra_bits += hsvd_rank * (M + K) * 16.0  # FP16 U_r + V_r

        col_perm = None
        blk_rates: dict[int, int] = {}
        Q_glob = None
        if mode == "shannon_rwf":
            col_perm = torch.argsort(H_work.diagonal(), descending=True)
            W_work = W_work[:, col_perm]
            H_work = H_work[col_perm][:, col_perm]
            blk_rates = shannon_rwf_block_rates(H_work.diagonal(), target_s_avg)
            W_h = block_hadamard_transform(W_work)
            H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T
        elif mode == "global_h":
            Q_glob = get_global_orth(K)
            W_h = W_work @ Q_glob
            H_h = Q_glob.T @ H_work @ Q_glob
            blk_rates = {bi: int(round(target_s_avg)) for bi in range(K // 256)}
        else:
            W_h = block_hadamard_transform(W_work)
            H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T
            blk_rates = {bi: int(round(target_s_avg)) for bi in range(K // 256)}

        hf = prepare_full_hessian_factors(H_h, damp_frac=0.01)
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))

        n_blk = K // 256
        q_sh = 32 - q_bits
        W_s = W_h.clone()
        Q_norm = torch.empty_like(W_h)
        sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
        total_w_bits = 0.0

        for b_idx in range(n_blk):
            sb_use = blk_rates[b_idx]
            total_w_bits += M * 256 * (sb_use / 2.0)
            cb_use = cbs[(q_bits, sb_use)]
            c_blk = b_idx * 256
            blk1 = c_blk + 256
            sc_b = (W_h[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms[(q_bits, sb_use)]).clamp_min(1e-7)
            sc[:, b_idx] = sc_b.squeeze(1)
            inv_sc_b = (1.0 / sc_b).contiguous()
            st_cur: torch.Tensor | None = None
            for c0 in range(c_blk, blk1, 16):
                c1 = min(blk1, c0 + 16)
                c_la = min(blk1, c1 + 8)
                X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()
                _, _, q_sub, st_end = mr_ext.qtip_viterbi_mr4(
                    X_in, hw_in, cb_use, st_cur, (c1 - c0) // 2, q_sh, sb_use
                )
                st_cur = st_end
                Q_norm[:, c0:c1] = q_sub
                if c1 < K:
                    E_sub = W_s[:, c0:c1] - q_sub * sc_b
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

        # Closed-form Full-Hessian scale refit
        out_sc = sc.clone()
        row_bs = 1024
        for m0 in range(0, M, row_bs):
            m1 = min(M, m0 + row_bs)
            bm = m1 - m0
            Q3 = Q_norm[m0:m1].reshape(bm, n_blk, 256)
            Tm = W_h[m0:m1]
            A = torch.empty((bm, n_blk, n_blk), dtype=torch.float32, device=device)
            rhs = torch.empty((bm, n_blk), dtype=torch.float32, device=device)
            for g1 in range(n_blk):
                c0 = g1 * 256
                QH = Q3[:, g1, :] @ H_d[c0 : c0 + 256, :]
                rhs[:, g1] = (QH * Tm).sum(dim=1)
                A[:, g1, :] = (QH.reshape(bm, n_blk, 256) * Q3).sum(dim=2)
            A = 0.5 * (A + A.transpose(1, 2))
            dm = A.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).clamp_min(1e-6)
            eye = torch.eye(n_blk, device=device).unsqueeze(0)
            try:
                sol = torch.linalg.solve(A + 1e-4 * dm.unsqueeze(2) * eye, rhs.unsqueeze(2)).squeeze(2)
                ok = torch.isfinite(sol).all(dim=1) & (sol.abs().amax(dim=1) < 10.0 * sc[m0:m1].amax(dim=1))
                out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol.to(torch.float16).float(), sc[m0:m1])
            except Exception:
                pass

        Q_deq_h = Q_norm * out_sc.repeat_interleave(256, dim=1)
        if Q_glob is not None:
            W_rec = Q_deq_h @ Q_glob.T
        else:
            W_rec = block_hadamard_transform(Q_deq_h)
        if col_perm is not None:
            inv_p = torch.argsort(col_perm)
            W_rec = W_rec[:, inv_p]
        if W_lr is not None:
            W_rec = W_rec + W_lr

        eff_bpw = (total_w_bits + M * n_blk * 16.0 + extra_bits) / (M * K)
        return W_rec, eff_bpw

    # Load Qwen3-1.7B + strict leak-free DIVERSE calibration (WikiText-2 TRAIN + MBPP TRAIN!) + unseen Eval!
    m_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(m_id)
    base_model = AutoModelForCausalLM.from_pretrained(m_id, dtype=torch.bfloat16, device_map="cpu")

    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")

    def make_chunks(text: str, n: int, seq: int) -> torch.Tensor:
        ids = tok(text, add_special_tokens=False).input_ids
        while len(ids) < n * seq:
            ids = ids + ids
        return torch.tensor(ids[: n * seq], dtype=torch.long).reshape(n, seq)

    cal_wt = make_chunks("\n\n".join(x for x in wt_tr["text"] if x.strip()), 32, 512)
    cal_code = make_chunks("\n\n".join(r["prompt"] + "\n" + r["code"] for r in mbpp_ds), 16, 512)
    cal_mix = torch.cat([cal_wt, cal_code], dim=0)  # 48x512 DIVERSE leak-free calib!
    eval_wt = make_chunks("\n\n".join(x for x in wt_te["text"] if x.strip()), 32, 512)
    eval_he = make_chunks("\n\n".join(r["prompt"] + r["canonical_solution"] for r in he_ds), 16, 512)

    @torch.inference_mode()
    def eval_ppl(model: nn.Module) -> tuple[float, float]:
        model.to(device).eval()
        out = []
        for ch in (eval_wt, eval_he):
            nll, ntok = 0.0, 0
            for i in range(0, len(ch), 8):
                x = ch[i : i + 8].to(device)
                logits = model(x).logits[:, :-1, :].float()
                nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item())
                ntok += x[:, 1:].numel()
            out.append(math.exp(nll / ntok))
        model.cpu()
        torch.cuda.empty_cache()
        return out[0], out[1]

    wt_bf, he_bf = eval_ppl(base_model)
    print(f"\n=== FULL 28-LAYER QWEN3-1.7B 0-TRAINING SHOOTOUT (Diverse Calib: 32 Wiki-TR + 16 MBPP-TR) ===", flush=True)
    print(f"  [BF16 Reference            ] AvgBPW=16.000 | WikiText-2={wt_bf:6.3f} | HumanEval Code={he_bf:5.3f}", flush=True)

    def run_variant(
        name: str,
        *,
        q_bits: int = 9,
        mode: str = "uniform",
        target_s_avg: float = 4.0,
        gpq: bool = False,
        hsvd_rank: int = 0,
    ) -> dict[str, Any]:
        tv = time.perf_counter()
        m = copy.deepcopy(base_model).to(device).eval()
        with torch.inference_mode():
            H_tea = m.model.embed_tokens(cal_mix.to(device))
            H_stu = H_tea.clone()
            pos = torch.arange(512, device=device).unsqueeze(0)
            pe = m.model.rotary_emb(H_tea[:1], pos)
            cm = create_causal_mask(config=m.config, inputs_embeds=H_tea[:8], attention_mask=None, cache=None, position_ids=pos.expand(8, -1))

        tot_bits = 0.0
        tot_params = 0
        sample_rates = None
        for li, layer in enumerate(m.model.layers):
            xa_t, xa_s, xm_t, xm_s = [], [], [], []

            def _pass(H_in, ra, rm):
                ol = []
                ha = layer.self_attn.q_proj.register_forward_pre_hook(lambda mod, i: ra.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                hm = layer.mlp.gate_proj.register_forward_pre_hook(lambda mod, i: rm.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                with torch.inference_mode():
                    for b0 in range(0, len(H_in), 8):
                        yb = layer(H_in[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                        ol.append((yb[0] if isinstance(yb, tuple) else yb).detach())
                ha.remove()
                hm.remove()
                return torch.cat(ol, dim=0)

            H_tea_next = _pass(H_tea, xa_t, xm_t) if gpq else None
            _ = _pass(H_stu, xa_s, xm_s)
            Xa_s = torch.cat(xa_s, dim=0)
            Xa_t = torch.cat(xa_t, dim=0) if gpq else Xa_s

            with torch.inference_mode():
                Ha_s = (Xa_s.T @ Xa_s) / Xa_s.shape[0]
                if gpq:
                    Ca_e = ((Xa_t - Xa_s).T @ Xa_s) / Xa_s.shape[0]
                    dPa = torch.linalg.solve(Ha_s + 0.05 * float(Ha_s.diagonal().mean()) * torch.eye(Ha_s.shape[0], device=device), Ca_e.T).T
                else:
                    dPa = None

                # Quantize Q/K/V/O
                for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj):
                    W0 = proj.weight.detach().float()
                    if proj is layer.self_attn.o_proj:
                        xo_s = []
                        ho = proj.register_forward_pre_hook(lambda mod, i: xo_s.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                        for b0 in range(0, len(H_stu), 8):
                            _ = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                        ho.remove()
                        Xo = torch.cat(xo_s, dim=0)
                        Ho = (Xo.T @ Xo) / Xo.shape[0]
                        Wq, bpw_p = quantize_linear_v14(W0, Ho, q_bits=q_bits, mode=mode, target_s_avg=target_s_avg, hsvd_rank=hsvd_rank)
                    else:
                        Wt = (W0 + W0 @ dPa) if dPa is not None else None
                        Wq, bpw_p = quantize_linear_v14(W0, Ha_s, q_bits=q_bits, mode=mode, target_s_avg=target_s_avg, hsvd_rank=hsvd_rank, target_W=Wt)
                    proj.weight.data.copy_(Wq.to(torch.bfloat16))
                    tot_bits += bpw_p * W0.numel()
                    tot_params += W0.numel()

                # Capture exact MLP input after quantized attn
                xm_now = []
                hm2 = layer.mlp.gate_proj.register_forward_pre_hook(lambda mod, i: xm_now.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                for b0 in range(0, len(H_stu), 8):
                    _ = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                hm2.remove()
                Xm_s = torch.cat(xm_now, dim=0)
                Xm_t = torch.cat(xm_t, dim=0) if gpq else Xm_s
                Hm_s = (Xm_s.T @ Xm_s) / Xm_s.shape[0]
                if li == 10 and mode == "shannon_rwf":
                    sample_rates = list(shannon_rwf_block_rates(torch.sort(Hm_s.diagonal(), descending=True).values, target_s_avg).values())

                if gpq:
                    Cm_e = ((Xm_t - Xm_s).T @ Xm_s) / Xm_s.shape[0]
                    dPm = torch.linalg.solve(Hm_s + 0.05 * float(Hm_s.diagonal().mean()) * torch.eye(Hm_s.shape[0], device=device), Cm_e.T).T
                else:
                    dPm = None

                Wg0 = layer.mlp.gate_proj.weight.detach().float()
                Wu0 = layer.mlp.up_proj.weight.detach().float()
                Wd0 = layer.mlp.down_proj.weight.detach().float()

                Wg_q, bg = quantize_linear_v14(Wg0, Hm_s, q_bits=q_bits, mode=mode, target_s_avg=target_s_avg, hsvd_rank=hsvd_rank, target_W=(Wg0 + Wg0 @ dPm) if dPm is not None else None)
                Wu_q, bu = quantize_linear_v14(Wu0, Hm_s, q_bits=q_bits, mode=mode, target_s_avg=target_s_avg, hsvd_rank=hsvd_rank, target_W=(Wu0 + Wu0 @ dPm) if dPm is not None else None)
                layer.mlp.gate_proj.weight.data.copy_(Wg_q.to(torch.bfloat16))
                layer.mlp.up_proj.weight.data.copy_(Wu_q.to(torch.bfloat16))

                # Quantize W_down with exact quantized hidden z_hat!
                z_hat = F.silu(Xm_s @ Wg_q.T) * (Xm_s @ Wu_q.T)
                Hz = (z_hat.T @ z_hat) / z_hat.shape[0]
                if gpq:
                    z_t = F.silu(Xm_t @ Wg0.T) * (Xm_t @ Wu0.T)
                    rhs_d = (Wd0 @ (((z_t - z_hat).T @ z_hat) / z_hat.shape[0])).T
                    lam_d = 0.05 * float(Hz.diagonal().mean())
                    Wd_tgt = Wd0 + torch.linalg.solve(Hz + lam_d * torch.eye(Hz.shape[0], device=device), rhs_d).T
                else:
                    Wd_tgt = None
                Wd_q, bd = quantize_linear_v14(Wd0, Hz, q_bits=q_bits, mode=mode, target_s_avg=target_s_avg, hsvd_rank=hsvd_rank, target_W=Wd_tgt)
                layer.mlp.down_proj.weight.data.copy_(Wd_q.to(torch.bfloat16))

                tot_bits += bg * Wg0.numel() + bu * Wu0.numel() + bd * Wd0.numel()
                tot_params += Wg0.numel() + Wu0.numel() + Wd0.numel()

                ns = []
                for b0 in range(0, len(H_stu), 8):
                    yb = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                    ns.append((yb[0] if isinstance(yb, tuple) else yb).detach())
                H_stu = torch.cat(ns, dim=0)
                if H_tea_next is not None:
                    H_tea = H_tea_next

        avg_bpw = tot_bits / tot_params
        wt_p, he_p = eval_ppl(m)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        r_str = f" | L10_rates={sample_rates}" if sample_rates else ""
        print(f"  [{name:26s}] AvgBPW={avg_bpw:.3f} | WikiText-2={wt_p:6.3f} | HumanEval Code={he_p:5.3f} | {time.perf_counter()-tv:.1f}s{r_str}", flush=True)
        return {"bpw": round(avg_bpw, 4), "wiki_ppl": round(wt_p, 3), "code_ppl": round(he_p, 3), "L10_rates": sample_rates}

    results = {"bf16": {"wiki_ppl": round(wt_bf, 3), "code_ppl": round(he_bf, 3)}}
    results["S0_v13_Uniform_2.062"]     = run_variant("S0_v13_Uniform_2.062",     q_bits=9,  mode="uniform",     target_s_avg=4.0)
    results["S1_GlobalH_Uniform_2.062"] = run_variant("S1_GlobalH_Uniform_2.062", q_bits=9,  mode="global_h",    target_s_avg=4.0)
    results["S2_ShannonRWF_Same_2.062"] = run_variant("S2_ShannonRWF_Same_2.062", q_bits=9,  mode="shannon_rwf", target_s_avg=4.0)
    results["S3_ShannonRWF_Shrink_181"] = run_variant("S3_ShannonRWF_Shrink_181", q_bits=9,  mode="shannon_rwf", target_s_avg=3.5)
    results["S4_ShannonRWF_Q10_2.062"]  = run_variant("S4_ShannonRWF_Q10_2.062",  q_bits=10, mode="shannon_rwf", target_s_avg=4.0)
    results["S5_ShannonRWF_GPQ_2.062"]  = run_variant("S5_ShannonRWF_GPQ_2.062",  q_bits=9,  mode="shannon_rwf", target_s_avg=4.0, gpq=True)
    results["S6_ShannonRWF_HSVD16"]     = run_variant("S6_ShannonRWF_HSVD16",     q_bits=9,  mode="shannon_rwf", target_s_avg=4.0, hsvd_rank=16)
    results["S7_HolyGrail_Shrink_188"]  = run_variant("S7_HolyGrail_Shrink_188",  q_bits=10, mode="shannon_rwf", target_s_avg=3.5, gpq=True, hsvd_rank=16)

    dt = time.perf_counter() - t0
    sp = _record_spend("scout_v14b_shannon", "L40S", dt)
    out = {"sq_table": sq_table, "results": results, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "scout_v14b_shannon.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE] v14b Shannon RWF Shootout in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_shannon_scout.remote()
    print(json.dumps(res, indent=2))
