"""v13 PPL<=8.0 + Shrink Breakthrough Ablation on Qwen3-1.7B (Modal L40S, ~3 min, ~$0.06).

Tests the exact physics needed to slash Qwen/Qwen3.8-27B PPL from 10.89 -> <= 8.0 while
shrinking weights from 6.32 GiB -> ~5.5-5.7 GiB (faster HBM-bound TPS too!):
  0. Gaussian N(0,1) SQNR verification of QTIP-HYB (L=12, V=2, k=2, 2.000 BPW) + Viterbi-EM codebook
  1. V0_v11_ref:        SymINT2 gk=64 u8 + CD4 (2.128 BPW MLP), INT3 Attn (25.475 baseline)
  2. V1_QTIP_R_2062:    QTIP-HYB (L=12, Q=10, 4KB SMEM LUT), Right-H256, bw=16 LDLQ, gk=256 fp16 (2.0625 BPW)
  3. V2_QTIP_2S_2004:   QTIP-HYB (L=12, Q=10), Two-Sided H256^L @ W @ H256^R, per-row fp16 ONLY (2.004 BPW!)
  4. V3_QTIP_2S_2062:   QTIP-HYB (L=12, Q=10), Two-Sided H256, gk=256 fp16 + Full-H Viterbi-CD (2.0625 BPW)
  5. V4_QTIP_BlockTune: Winner + 40-step L40S Block-Wise tuning (scales + norms + QTIP-LUT vs BF16 output)
                        -> evaluated on BOTH WikiText-2 TEST and held-out HumanEval Python Code-PPL!
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-ablate-v13-ppl8")

_QTIP_VITERBI_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int N_STATES = 256; // L=12, k*V=4 -> 2^(12-4) = 256 states (1 thread = 1 state!)

__device__ __forceinline__ uint32_t qtip_hash(uint32_t u, int q_shift) {
    if (q_shift == 0) return u; // Q=12 direct 4096-entry lookup
    return (u * 0x9E3779B1u) >> q_shift;
}

// One block (256 threads) = 1 row m, processes `n_steps` pairs (2*n_steps cols <= 256)
// and emits ONLY the first `emit_steps` pairs + final state after `emit_steps`!
// This supports BOTH full-block (n_steps=128, emit_steps=128) AND bw=16 LDLQ with lookahead (n_steps=12, emit_steps=8)!
__global__ void qtip_viterbi_l12_kernel(
    const float* __restrict__ X,          // [M, 2*n_steps] normalized target (divided by scale!)
    const float* __restrict__ h_w,        // [2*n_steps] positive weights (diag Hessian)
    const float* __restrict__ cb,         // [cb_size, 2] 2D codebook
    const uint8_t* __restrict__ init_st,  // [M] initial state (nullable -> 0)
    uint8_t* __restrict__ out_nib,        // [M, emit_steps] emitted 4-bit nibbles in 0..15
    int16_t* __restrict__ out_idx,        // [M, emit_steps] codebook index in 0..cb_size-1
    float* __restrict__ out_q,            // [M, 2*emit_steps] normalized quantized values
    uint8_t* __restrict__ out_end_st,     // [M] state right after emit_steps (nullable)
    int M, int n_steps, int emit_steps, int cb_size, int q_shift
) {
    extern __shared__ uint8_t smem[];
    // Layout in dynamic SMEM:
    //   float s_cb[cb_size * 2]
    //   float s_cost[256]
    //   float s_next_cost[256]
    //   uint8_t s_bp[n_steps * 256]   (max 128 * 256 = 32 KB)
    float* s_cb = reinterpret_cast<float*>(smem);
    float* s_cost = s_cb + cb_size * 2;
    float* s_next_cost = s_cost + N_STATES;
    uint8_t* s_bp = reinterpret_cast<uint8_t*>(s_next_cost + N_STATES);

    const int tid = threadIdx.x; // == s_next in 0..255
    for (int i = tid; i < cb_size * 2; i += N_STATES) {
        s_cb[i] = cb[i];
    }

    const int m = blockIdx.x;
    if (m >= M) return;

    const int st0 = (init_st != nullptr) ? static_cast<int>(init_st[m]) : 0;
    s_cost[tid] = (tid == st0) ? 0.0f : 1e30f;
    __syncthreads();

    const float* x_row = X + static_cast<int64_t>(m) * (2 * n_steps);
    const int s_hi = tid >> 4; // low 4 bits of s_prev!

    for (int t = 0; t < n_steps; ++t) {
        const float x0 = x_row[2 * t];
        const float x1 = x_row[2 * t + 1];
        const float w0 = h_w[2 * t];
        const float w1 = h_w[2 * t + 1];

        float best_c = 1e30f;
        int best_p = 0;

        #pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            const int s_prev = (p << 4) | s_hi;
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

    // Parallel reduction in SMEM to find best ending state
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
        uint8_t* nib_row = out_nib + static_cast<int64_t>(m) * emit_steps;
        int16_t* idx_row = out_idx + static_cast<int64_t>(m) * emit_steps;
        float* q_row = out_q + static_cast<int64_t>(m) * (2 * emit_steps);

        for (int t = n_steps - 1; t >= 0; --t) {
            if (t == emit_steps - 1 && out_end_st != nullptr) {
                out_end_st[m] = static_cast<uint8_t>(s_cur);
            }
            const int p = static_cast<int>(s_bp[t * N_STATES + s_cur]);
            if (t < emit_steps) {
                const uint32_t u = static_cast<uint32_t>((p << 8) | s_cur);
                const uint32_t idx = qtip_hash(u, q_shift);
                nib_row[t] = static_cast<uint8_t>(s_cur & 0xF);
                idx_row[t] = static_cast<int16_t>(idx);
                q_row[2 * t] = s_cb[idx * 2];
                q_row[2 * t + 1] = s_cb[idx * 2 + 1];
            }
            s_cur = (p << 4) | (s_cur >> 4);
        }
    }
}

std::vector<torch::Tensor> qtip_viterbi_l12(
    torch::Tensor X,
    torch::Tensor h_w,
    torch::Tensor cb,
    c10::optional<torch::Tensor> init_st,
    int64_t emit_steps,
    int64_t q_shift
) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() && X.dim() == 2, "X must be contiguous CUDA [M, 2*n_steps]");
    const int M = static_cast<int>(X.size(0));
    const int n_steps = static_cast<int>(X.size(1)) / 2;
    const int cb_size = static_cast<int>(cb.size(0));
    TORCH_CHECK(emit_steps >= 1 && emit_steps <= n_steps && n_steps <= 128, "invalid step counts");

    auto dev = X.device();
    auto out_nib = torch::empty({M, emit_steps}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    auto out_idx = torch::empty({M, emit_steps}, torch::TensorOptions().dtype(torch::kInt16).device(dev));
    auto out_q   = torch::empty({M, emit_steps * 2}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto out_end = torch::empty({M}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));

    const size_t smem_bytes = static_cast<size_t>(cb_size * 2 + 2 * N_STATES) * sizeof(float)
                            + static_cast<size_t>(n_steps * N_STATES) * sizeof(uint8_t);
    cudaFuncSetAttribute(qtip_viterbi_l12_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));

    const uint8_t* init_ptr = (init_st.has_value() && init_st->defined()) ? init_st->data_ptr<uint8_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    qtip_viterbi_l12_kernel<<<M, N_STATES, smem_bytes, stream>>>(
        X.data_ptr<float>(),
        h_w.data_ptr<float>(),
        cb.data_ptr<float>(),
        init_ptr,
        out_nib.data_ptr<uint8_t>(),
        out_idx.data_ptr<int16_t>(),
        out_q.data_ptr<float>(),
        out_end.data_ptr<uint8_t>(),
        M, n_steps, static_cast<int>(emit_steps), cb_size, static_cast<int>(q_shift)
    );
    return {out_nib, out_idx, out_q, out_end};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_viterbi_l12", &qtip_viterbi_l12, "QTIP-HYB L=12 GPU Viterbi Trellis Encoder");
}
"""


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=24576,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_ablate_v13_ppl8() -> dict[str, Any]:
    from pathlib import Path
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")

    # 1. Compile / load QTIP Viterbi CUDA kernel
    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_l12_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    viterbi_ext = load_inline(
        name="qtip_viterbi_l12_v1",
        cpp_sources="",
        cuda_sources=_QTIP_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )
    print(f"[CUDA] Loaded qtip_viterbi_l12 ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Train & verify optimal Gaussian QTIP-HYB codebooks for Q=9 (512, 2KB), Q=10 (1024, 4KB), Q=12 (4096, 16KB)
    def train_gaussian_qtip_cb(Q: int, iters: int = 12) -> tuple[torch.Tensor, float]:
        cb_size = 1 << Q
        q_shift = 0 if Q == 12 else (32 - Q)
        gen = torch.Generator(device=device).manual_seed(42 + Q)
        cb = torch.randn((cb_size, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
        G = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
        ones_h = torch.ones((256,), dtype=torch.float32, device=device)
        best_sq = 0.0
        for it in range(iters):
            nib, idx, q_out, _ = viterbi_ext.qtip_viterbi_l12(G, ones_h, cb.contiguous(), None, 128, q_shift)
            sq = 10.0 * math.log10(float((G**2).mean()) / max(float(((G - q_out) ** 2).mean()), 1e-12))
            best_sq = sq
            if it < iters - 1:
                flat_idx = idx.reshape(-1).long()
                flat_g = G.reshape(-1, 2)
                cnt = torch.zeros((cb_size,), dtype=torch.float32, device=device)
                sums = torch.zeros((cb_size, 2), dtype=torch.float32, device=device)
                cnt.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
                sums.scatter_add_(0, flat_idx.unsqueeze(1).expand(-1, 2), flat_g)
                valid = cnt > 4.0
                cb[valid] = sums[valid] / cnt[valid].unsqueeze(1)
        # Verify forward bit-exact decoder match!
        nib_c = nib[:16].cpu().numpy()
        idx_c = idx[:16].cpu().numpy()
        for r in range(16):
            st = 0
            for t in range(128):
                b = int(nib_c[r, t])
                u = ((st << 4) | b) & 0xFFF
                h_idx = u if q_shift == 0 else ((u * 0x9E3779B1) & 0xFFFFFFFF) >> q_shift
                assert h_idx == int(idx_c[r, t]), f"Decoder mismatch at r={r}, t={t}: {h_idx} vs {idx_c[r, t]}"
                st = u & 0xFF
        # Verify on held-out Gaussian
        G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
        _, _, q_val, _ = viterbi_ext.qtip_viterbi_l12(G_val, ones_h, cb.contiguous(), None, 128, q_shift)
        val_sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - q_val) ** 2).mean()), 1e-12))
        print(f"[GAUSSIAN QTIP L=12 Q={Q:2d} ({cb_size:4d} entries, {cb_size*4/1024:.1f}KB fp16)] Train={best_sq:.2f} dB | Val={val_sq:.2f} dB (vs Scalar-2b 9.08 dB -> +{val_sq-9.08:.2f} dB!) [BIT-EXACT OK]", flush=True)
        return cb.contiguous(), val_sq

    cb_q9, sq9 = train_gaussian_qtip_cb(9, iters=12)
    cb_q10, sq10 = train_gaussian_qtip_cb(10, iters=12)
    cb_q12, sq12 = train_gaussian_qtip_cb(12, iters=10)
    # Use Q=10 (4 KB SMEM, tiny & high-SQNR!) as our primary QTIP-HYB codebook
    CB_MAIN = cb_q10
    Q_MAIN = 10
    Q_SHIFT = 32 - Q_MAIN

    # 3. Load Qwen3-1.7B + Calibration (64x512 WikiText-train) + TWO Eval Splits (WikiText-2 TEST & HumanEval Code-PPL!)
    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    base_model.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_ids = tok("\n\n".join(t for t in ds_tr["text"] if t), add_special_tokens=False).input_ids
    calib = torch.tensor([tr_ids[i * 512 : (i + 1) * 512] for i in range(64)], dtype=torch.long)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in ds_te["text"] if t), add_special_tokens=False).input_ids
    test_wiki = torch.tensor([te_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    ds_code = load_dataset("openai/openai_humaneval", split="test")
    code_txt = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_code)
    code_ids = tok(code_txt, add_special_tokens=False).input_ids
    n_code = min(32, len(code_ids) // 512)
    test_code = torch.tensor([code_ids[i * 512 : (i + 1) * 512] for i in range(n_code)], dtype=torch.long)

    @torch.no_grad()
    def eval_ppl(m: nn.Module, chunks: torch.Tensor) -> float:
        nll = 0.0
        ntok = 0
        for i0 in range(0, len(chunks), 4):
            inp = chunks[i0 : i0 + 4].to(device)
            logits = m(input_ids=inp).logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            ntok += int(tgt.numel())
        return math.exp(nll / ntok)

    ppl_bf16_wiki = eval_ppl(base_model, test_wiki)
    ppl_bf16_code = eval_ppl(base_model, test_code)
    print(f"[BF16] Qwen3-1.7B | WikiText-2 PPL = {ppl_bf16_wiki:.3f} | Code-PPL (HumanEval) = {ppl_bf16_code:.3f}", flush=True)

    # Helper: Two-sided or Right-only Hadamard
    def had_rot(W: torch.Tensor, two_sided: bool) -> torch.Tensor:
        Wr = block_hadamard_transform(W, H_BLOCK)
        if two_sided:
            Wr = block_hadamard_transform(Wr.t().contiguous(), H_BLOCK).t().contiguous()
        return Wr

    def had_unrot(Wr: torch.Tensor, two_sided: bool) -> torch.Tensor:
        W = block_hadamard_transform(Wr, H_BLOCK)
        if two_sided:
            W = block_hadamard_transform(W.t().contiguous(), H_BLOCK).t().contiguous()
        return W

    def quant_double_u8_pos(sc_f: torch.Tensor) -> torch.Tensor:
        sc_pos = sc_f.clamp(min=0.0)
        row_max = sc_pos.amax(dim=-1, keepdim=True).clamp_min(1e-7)
        q_u8 = torch.round(sc_pos / row_max * 255.0).clamp(0.0, 255.0)
        row_sc_f16 = (row_max[:, 0] / 255.0).to(torch.float16).float()
        return q_u8 * row_sc_f16.unsqueeze(1)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        M, K = target.shape
        G = K // group_k
        if G == 1:
            # Closed-form per-row optimal scale: s_m = (Q_m H T_m^T) / (Q_m H Q_m^T)
            QH = Q_val @ H_d
            num = (QH * target).sum(dim=1, keepdim=True)
            den = (QH * Q_val).sum(dim=1, keepdim=True).clamp_min(1e-9)
            a_sol = (num / den).clamp(1e-7, 65504.0)
            return torch.where(torch.isfinite(a_sol), a_sol, cur_sc)
        out_sc = cur_sc.clone()
        row_bs = 1024 if G <= 128 else 512
        for m0 in range(0, M, row_bs):
            m1 = min(M, m0 + row_bs)
            bm = m1 - m0
            Q_3 = Q_val[m0:m1].reshape(bm, G, group_k)
            T_m = target[m0:m1]
            A = torch.empty((bm, G, G), dtype=torch.float32, device=target.device)
            b = torch.empty((bm, G), dtype=torch.float32, device=target.device)
            for g1 in range(G):
                c0 = g1 * group_k
                QH = Q_3[:, g1, :] @ H_d[c0 : c0 + group_k, :]
                b[:, g1] = (QH * T_m).sum(dim=1)
                A[:, g1, :] = (QH.reshape(bm, G, group_k) * Q_3).sum(dim=2)
            A = 0.5 * (A + A.transpose(1, 2))
            diag_A = torch.diagonal(A, dim1=1, dim2=2)
            A_reg = A + torch.diag_embed(diag_A * 1e-5 + 1e-7)
            try:
                a_sol = torch.linalg.solve(A_reg, b.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0)
                ao = cur_sc[m0:m1]
                obj_n = (a_sol * torch.bmm(A, a_sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * a_sol).sum(1)
                obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * ao).sum(1)
                out_sc[m0:m1] = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), a_sol, ao)
            except RuntimeError:
                pass
        return out_sc

    def full_h_cd_sym(W_f: torch.Tensor, U_c: torch.Tensor, sc_f: torch.Tensor, H_d: torch.Tensor, gk: int, bits: int, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
        K = W_f.shape[1]
        max_u = (1 << bits) - 1
        sc = sc_f.clone()
        U = U_c.clone()
        W_q = (2.0 * U.float() - float(max_u)) * sc.repeat_interleave(gk, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(rounds):
            sc_c = sc.contiguous()
            for _ in range(2):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=gk, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - float(max_u)
            sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, gk)
            W_q = Q_val * sc.repeat_interleave(gk, dim=1)
            R = (W_q - W_f) @ H_d
        return U, sc

    def quantize_qtip_ldlq(
        W_rot: torch.Tensor,
        hf: Any,
        cb: torch.Tensor,
        q_shift: int,
        group_k: int,  # 256 or K (per-row)
        ldlq_bw: int = 16,
        viterbi_cd_rounds: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """QTIP-HYB (L=12, V=2, k=2, 2.00 BPW) with exact Block-LDLQ + independent blk256 trellis!
        Returns (W_hat_rot [M, K], idx_map [M, K//2] int16, scales [M, K//group_k] fp16->fp32).
        """
        M, K = W_rot.shape
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        # Inverse-variance diagonal weights inside each sub-block: 1 / U_g[j, j]^2
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))
        h_diag = torch.diagonal(H_d).clamp_min(1e-8)

        # Initial RMS scale matching codebook std
        cb_rms = float(cb.pow(2).mean().sqrt().item())
        G = K // group_k
        sc = (W_rot.reshape(M, G, group_k).pow(2).mean(dim=-1).sqrt() / max(cb_rms, 1e-5)).clamp_min(1e-7)  # [M, G]

        W_work = W_rot.clone()
        Q_norm = torch.empty_like(W_rot)
        idx_map = torch.empty((M, K // 2), dtype=torch.int16, device=device)

        # Independent blk256 trellis blocks (so inference split-K is 100% parallel!),
        # WITH continuous fine-grained bw=16 Lookahead-LDLQ inside each blk256!
        la_cols = 8  # 4-step lookahead
        for blk0 in range(0, K, 256):
            blk1 = min(K, blk0 + 256)
            st_cur: torch.Tensor | None = None  # resets to 0 at each blk256 boundary!
            for c0 in range(blk0, blk1, ldlq_bw):
                c1 = min(blk1, c0 + ldlq_bw)
                c_la = min(blk1, c1 + la_cols)
                emit_steps = (c1 - c0) // 2
                # Scale by group scale (all cols in c0..c_la share the same group_k>=256 scale!)
                g_idx = c0 // group_k
                inv_sc = (1.0 / sc[:, g_idx : g_idx + 1]).contiguous()
                X_in = (W_work[:, c0:c_la] * inv_sc).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()

                _, idx_sub, q_sub, st_end = viterbi_ext.qtip_viterbi_l12(
                    X_in, hw_in, cb, st_cur, emit_steps, q_shift
                )
                st_cur = st_end
                idx_map[:, c0 // 2 : c1 // 2] = idx_sub
                Q_norm[:, c0:c1] = q_sub
                Q_scaled = q_sub * sc[:, g_idx : g_idx + 1]
                # Exact Block-LDLQ Schur complement propagation!
                if c1 < K:
                    E_sub = W_work[:, c0:c1] - Q_scaled
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_work[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

        # Full-Hessian closed-form optimal scale refit!
        sc = refit_full_hessian_scales(W_rot, Q_norm, sc, H_d, group_k)

        # Optional Full-Hessian Proximal Viterbi Coordinate Descent across blk256 blocks!
        for _ in range(viterbi_cd_rounds):
            W_q = Q_norm * sc.repeat_interleave(group_k, dim=1)
            R = (W_q - W_rot) @ H_d  # exact gradient [M, K]
            for blk0 in range(0, K, 256):
                blk1 = min(K, blk0 + 256)
                g_idx = blk0 // group_k
                # Damped proximal step using local block Lipschitz bound
                H_bb = H_d[blk0:blk1, blk0:blk1]
                d_b = h_diag[blk0:blk1]
                inv_d = 1.0 / d_b
                # Normalized spectral radius of D^{-1/2} H_bb D^{-1/2} via 4 power iterations
                sd_inv = d_b.rsqrt()
                M_n = H_bb * sd_inv.unsqueeze(0) * sd_inv.unsqueeze(1)
                v = torch.ones((blk1 - blk0, 1), device=device)
                for _ in range(5):
                    v = M_n @ v
                    v = v / v.norm().clamp_min(1e-8)
                lam_max = float((v.t() @ (M_n @ v)).item())
                step = 1.0 / max(lam_max, 1.0)
                W_old = W_q[:, blk0:blk1]
                target_b = W_old - step * (R[:, blk0:blk1] * inv_d.unsqueeze(0))
                X_in = (target_b / sc[:, g_idx : g_idx + 1]).contiguous()
                _, idx_b, q_b, _ = viterbi_ext.qtip_viterbi_l12(X_in, d_b.contiguous(), cb, None, (blk1 - blk0) // 2, q_shift)
                W_new = q_b * sc[:, g_idx : g_idx + 1]
                Delta = W_new - W_old
                # Monotonic exact quadratic check per row!
                d_obj = 0.5 * ((Delta @ H_bb) * Delta).sum(dim=1) + (R[:, blk0:blk1] * Delta).sum(dim=1)
                accept = d_obj < 0.0
                if accept.any():
                    idx_map[accept, blk0 // 2 : blk1 // 2] = idx_b[accept]
                    Q_norm[accept, blk0:blk1] = q_b[accept]
                    Delta_acc = torch.where(accept.unsqueeze(1), Delta, torch.zeros_like(Delta))
                    W_q[:, blk0:blk1] = W_old + Delta_acc
                    R.addmm_(Delta_acc, H_d[blk0:blk1, :])
            sc = refit_full_hessian_scales(W_rot, Q_norm, sc, H_d, group_k)

        sc_f16 = sc.clamp(1e-7, 65504.0).to(torch.float16).float()
        W_hat_rot = Q_norm * sc_f16.repeat_interleave(group_k, dim=1)
        return W_hat_rot, idx_map, sc_f16

    n_layers = len(base_model.model.layers)
    pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(4, -1)
    with torch.no_grad():
        h_init = base_model.model.embed_tokens(calib.to(device)).cpu()
        pos_emb = base_model.model.rotary_emb(h_init[:4].to(device), pos_ids)

    # Precompute TRUE BF16 trajectory for block-wise teacher-forcing!
    bf16_layer_outs: list[torch.Tensor] = []
    with torch.no_grad():
        h_cur = h_init.clone()
        for li in range(n_layers):
            layer = base_model.model.layers[li]
            h_nxt = torch.empty_like(h_cur)
            for i0 in range(0, len(calib), 4):
                out = layer(h_cur[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                h_nxt[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())
            bf16_layer_outs.append(h_nxt)
            h_cur = h_nxt

    def run_variant(
        name: str,
        use_qtip: bool = True,
        two_sided: bool = False,
        qtip_per_row: bool = False,
        viterbi_cd_rounds: int = 0,
        block_tune_steps: int = 0,
        attn_q_qtip: bool = False,
    ) -> dict[str, Any]:
        ts = time.perf_counter()
        base_model.load_state_dict(base_sd)
        base_model.eval()
        h_q = h_init.clone()
        wsq_by_role: dict[str, list[float]] = {"gate": [], "up": [], "down": []}
        tot_bits = 0.0
        tot_params = 0

        for li in range(n_layers):
            layer = base_model.model.layers[li]
            is_edge = (li == 0) or (li == n_layers - 1)
            subspaces = [
                ("attn_in",  layer.self_attn.q_proj, [("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj)]),
                ("attn_out", layer.self_attn.o_proj, [("o", layer.self_attn.o_proj)]),
                ("mlp_in",   layer.mlp.gate_proj,    [("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj)]),
                ("mlp_down", layer.mlp.down_proj,    [("down", layer.mlp.down_proj)]),
            ]

            cap: dict[str, list[torch.Tensor]] = {s[0]: [] for s in subspaces}
            hooks = []
            for sname, anchor, _ in subspaces:
                def _mk(sn: str):
                    def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                        x = inp[0].detach()
                        cap[sn].append(x.reshape(-1, x.shape[-1]).cpu())
                    return _hk
                hooks.append(anchor.register_forward_pre_hook(_mk(sname)))
            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    _ = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
            for hk in hooks:
                hk.remove()

            # Store quantized artifacts per module if we do block-wise tuning!
            q_artifacts: dict[nn.Linear, dict[str, Any]] = {}

            for sname, _, mods in subspaces:
                K = mods[0][1].in_features
                H_q = torch.zeros((K, K), dtype=torch.float64, device=device)
                nt = 0
                for x_c in cap[sname]:
                    xr = block_hadamard_transform(x_c.to(device=device, dtype=torch.float32), H_BLOCK)
                    H_q.addmm_(xr.t().double(), xr.double())
                    nt += int(xr.shape[0])
                H_q /= max(1, nt)
                hf = prepare_full_hessian_factors(H_q.float(), damp_frac=0.01)
                H_d = hf.get_H_d(device)
                L_chol = hf.L_chol.to(device=device, dtype=torch.float32)

                for rname, mod in mods:
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    n_p = int(W_orig.numel())
                    tot_params += n_p

                    use_int3 = (sname.startswith("attn") and not (attn_q_qtip and rname == "q")) or is_edge
                    if use_int3:
                        W_rot = block_hadamard_transform(W_orig, H_BLOCK)
                        ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 256, 3, 1)
                        sc_f16 = sc_f.clamp(0.0, 65504.0).to(torch.float16).float()
                        W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f16.repeat_interleave(256, dim=1)
                        W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                        tot_bits += n_p * 3.0625
                        if block_tune_steps > 0:
                            q_artifacts[mod] = {"type": "int3", "Q": (2.0 * U_c.float() - 7.0), "sc": sc_f16.clone(), "gk": 256, "ts": False}
                    elif not use_qtip:
                        W_rot = block_hadamard_transform(W_orig, H_BLOCK)
                        ires = quantize_linear_int2(W_rot, hf, group_k=64, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 64, 2, 2)
                        sc_dq = quant_double_u8_pos(sc_f)
                        W_hat_rot = (2.0 * U_c.float() - 3.0) * sc_dq.repeat_interleave(64, dim=1)
                        W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                        tot_bits += n_p * 2.128
                    else:
                        W_rot = had_rot(W_orig, two_sided)
                        gk = K if qtip_per_row else 256
                        W_hat_rot, idx_map, sc_f16 = quantize_qtip_ldlq(
                            W_rot, hf, CB_MAIN, Q_SHIFT, group_k=gk, ldlq_bw=16, viterbi_cd_rounds=viterbi_cd_rounds
                        )
                        W_hat = had_unrot(W_hat_rot, two_sided)
                        # Exact BPW = 2.000 codes + scale overhead + 4KB codebook overhead
                        tot_bits += n_p * (2.0 + 16.0 / gk) + (1 << Q_MAIN) * 32.0
                        if block_tune_steps > 0:
                            q_artifacts[mod] = {"type": "qtip", "idx": idx_map.long(), "sc": sc_f16.clone(), "gk": gk, "ts": two_sided}

                    if rname in wsq_by_role and not is_edge:
                        # Compute exact weighted SQNR in input space
                        err_r = block_hadamard_transform(W_orig - W_hat, H_BLOCK)
                        w_r = block_hadamard_transform(W_orig, H_BLOCK)
                        wsq = 10.0 * math.log10(float(((w_r @ L_chol) ** 2).mean().item()) / max(float(((err_r @ L_chol) ** 2).mean().item()), 1e-12))
                        wsq_by_role[rname].append(wsq)

                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))

            # Optional Block-Wise QuIP#/PV-Tuning: optimize ONLY continuous scales + QTIP-LUT + LayerNorms!
            if block_tune_steps > 0:
                params: list[torch.nn.Parameter] = []
                # One shared trainable QTIP codebook per transformer layer (only 1024*2 = 2048 floats!)
                layer_cb = nn.Parameter(CB_MAIN.clone())
                params.append(layer_cb)
                for n_p_mod in (layer.input_layernorm, layer.post_attention_layernorm):
                    n_p_mod.weight.requires_grad_(True)
                    params.append(n_p_mod.weight)
                sc_params: list[tuple[nn.Linear, dict[str, Any], nn.Parameter]] = []
                for mod, art in q_artifacts.items():
                    mod.weight.requires_grad_(False)
                    sp = nn.Parameter(art["sc"].clone())
                    params.append(sp)
                    sc_params.append((mod, art, sp))

                opt = torch.optim.Adam(params, lr=2.5e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=block_tune_steps, eta_min=1e-4)
                y_tgt_all = bf16_layer_outs[li]  # [64, 512, D] true BF16 teacher output!
                # Patch linear forward temporarily using pre-rotated input x -> ZERO backward through H_256 on W!
                orig_fwds: dict[nn.Linear, Any] = {}
                for mod, art, sp in sc_params:
                    orig_fwds[mod] = mod.forward
                    if art["type"] == "qtip":
                        idx_t = art["idx"]
                        gk_t = art["gk"]
                        ts_t = art["ts"]
                        def _mk_qtip_fwd(idx_l=idx_t, sp_l=sp, gk_l=gk_t, ts_l=ts_t, cb_l=layer_cb):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                x2 = x.reshape(-1, orig_sh[-1]).float()
                                xr = block_hadamard_transform(x2, H_BLOCK)
                                M_l = idx_l.shape[0]
                                K_l = idx_l.shape[1] * 2
                                W_r = cb_l[idx_l].reshape(M_l, K_l) * sp_l.repeat_interleave(gk_l, dim=1)
                                y = F.linear(xr, W_r)
                                if ts_l:
                                    y = block_hadamard_transform(y, H_BLOCK)
                                return y.to(x.dtype).reshape(*orig_sh[:-1], M_l)
                            return _fwd
                        mod.forward = _mk_qtip_fwd()  # type: ignore[method-assign]
                    else:
                        Q_t = art["Q"]
                        gk_t = art["gk"]
                        def _mk_i3_fwd(Q_l=Q_t, sp_l=sp, gk_l=gk_t):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                x2 = x.reshape(-1, orig_sh[-1]).float()
                                xr = block_hadamard_transform(x2, H_BLOCK)
                                W_r = Q_l * sp_l.repeat_interleave(gk_l, dim=1)
                                return F.linear(xr, W_r).to(x.dtype).reshape(*orig_sh[:-1], Q_l.shape[0])
                            return _fwd
                        mod.forward = _mk_i3_fwd()  # type: ignore[method-assign]

                for step in range(block_tune_steps):
                    b_idx = torch.randint(0, len(calib), (4,))
                    x_b = h_q[b_idx].to(device)
                    y_t = y_tgt_all[b_idx].to(device)
                    opt.zero_grad(set_to_none=True)
                    out = layer(x_b, position_ids=pos_ids, position_embeddings=pos_emb)
                    y_p = out[0] if isinstance(out, tuple) else out
                    loss = F.mse_loss(y_p.float(), y_t.float())
                    loss.backward()
                    opt.step()
                    sched.step()

                # Restore standard forward & materialize fp16-quantized refined weights!
                with torch.no_grad():
                    cb_f16 = layer_cb.detach().to(torch.float16).float()
                    for mod, art, sp in sc_params:
                        mod.forward = orig_fwds[mod]  # type: ignore[method-assign]
                        sc_f16 = sp.detach().clamp(1e-7, 65504.0).to(torch.float16).float()
                        if art["type"] == "qtip":
                            M_l = art["idx"].shape[0]
                            K_l = art["idx"].shape[1] * 2
                            W_r = cb_f16[art["idx"]].reshape(M_l, K_l) * sc_f16.repeat_interleave(art["gk"], dim=1)
                            mod.weight.copy_(had_unrot(W_r, art["ts"]).to(torch.bfloat16))
                        else:
                            W_r = art["Q"] * sc_f16.repeat_interleave(art["gk"], dim=1)
                            mod.weight.copy_(block_hadamard_transform(W_r, H_BLOCK).to(torch.bfloat16))
                    for n_p_mod in (layer.input_layernorm, layer.post_attention_layernorm):
                        n_p_mod.weight.requires_grad_(False)

            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    out = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                    h_q[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())

        ppl_wiki = eval_ppl(base_model, test_wiki)
        ppl_code = eval_ppl(base_model, test_code)
        avg_bpw = tot_bits / max(1, tot_params)
        dt_v = time.perf_counter() - ts
        print(
            f"[RESULT] {name:28s} | BPW={avg_bpw:.3f} | WikiPPL={ppl_wiki:6.3f} | CodePPL={ppl_code:5.3f} | "
            f"gate={np.mean(wsq_by_role['gate']):5.2f} up={np.mean(wsq_by_role['up']):5.2f} dn={np.mean(wsq_by_role['down']):5.2f} dB | {dt_v:.1f}s",
            flush=True,
        )
        return {
            "name": name, "bpw": round(avg_bpw, 4), "wiki_ppl": round(ppl_wiki, 3), "code_ppl": round(ppl_code, 3),
            "gate_db": round(float(np.mean(wsq_by_role["gate"])), 2),
            "up_db": round(float(np.mean(wsq_by_role["up"])), 2),
            "dn_db": round(float(np.mean(wsq_by_role["down"])), 2),
            "sec": round(dt_v, 1),
        }

    results = [
        run_variant("V0_v11_ref (SymINT2)",     use_qtip=False, two_sided=False),
        run_variant("V1_QTIP_R_gk256 (0-tr)",   use_qtip=True,  two_sided=False, qtip_per_row=False, viterbi_cd_rounds=0),
        run_variant("V2_QTIP_2S_row (2.004!)",  use_qtip=True,  two_sided=True,  qtip_per_row=True,  viterbi_cd_rounds=0, attn_q_qtip=True),
        run_variant("V3_QTIP_2S_gk256+VCD",     use_qtip=True,  two_sided=True,  qtip_per_row=False, viterbi_cd_rounds=1, attn_q_qtip=True),
        run_variant("V4_QTIP_2S_gk256+BTune40", use_qtip=True,  two_sided=True,  qtip_per_row=False, viterbi_cd_rounds=1, block_tune_steps=40, attn_q_qtip=True),
        run_variant("V5_QTIP_2S_row+BTune40",   use_qtip=True,  two_sided=True,  qtip_per_row=True,  viterbi_cd_rounds=1, block_tune_steps=40, attn_q_qtip=True),
    ]
    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_v13_ppl8_l40s", "L40S", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {
        "bf16_wiki_ppl": round(ppl_bf16_wiki, 3),
        "bf16_code_ppl": round(ppl_bf16_code, 3),
        "gaussian_sqnr_db": {"Q9": round(sq9, 2), "Q10": round(sq10, 2), "Q12": round(sq12, 2)},
        "results": results,
        "seconds": round(dt, 1),
        "spend": sp,
    }


@app.local_entrypoint()
def main() -> None:
    res = run_ablate_v13_ppl8.remote()
    print(f"\n=== v13 PPL<=8 + SHRINK ABLATION ON Qwen3-1.7B (BF16 Wiki={res['bf16_wiki_ppl']} | Code={res['bf16_code_ppl']}) ===")
    print(f"  Gaussian QTIP L=12 SQNR: {res['gaussian_sqnr_db']} dB (Scalar-2b = 9.08 dB)")
    for r in res["results"]:
        print(
            f"  {r['name']:28s} | BPW={r['bpw']:.3f} | Wiki={r['wiki_ppl']:6.3f} | Code={r['code_ppl']:5.3f} | "
            f"gate={r['gate_db']} up={r['up_db']} dn={r['dn_db']} dB | {r['sec']}s"
        )
    print(f"  Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
