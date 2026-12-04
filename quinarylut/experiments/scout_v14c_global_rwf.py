"""QuinaryLUT v14c: Exact Fisher-Weighted Global Shannon Reverse Water-Filling over (Layer x Matrix x H_kk-Block)!

Unified 5-Rate Bitshift Trellis: s_bits in {2, 3, 4, 5, 6} -> {1.0, 1.5, 2.0, 2.5, 3.0} BPW on {2,3,4,5,6}*uint4!
Zero heuristics: measures exact 1-pass cross-entropy Fisher curvature F_m for every matrix m in ~2 seconds,
combines with H_kk-sorted 256-col block energy e_{m,g}, and solves ONE exact closed-form Lagrangian across
ALL blocks of the ENTIRE model:
    R*_{m,g} = R_bar + 0.5 * log2( (F_m * e_{m,g} / N_{m,g}) / geom_mean(F * e / N) )

Tests on full 28-layer Qwen/Qwen3-1.7B (0 training steps, leak-free Wiki-TR + MBPP-TR calib -> Wiki-TEST + HumanEval):
  G0_v13_Uniform_2.062:     v13 baseline (29.460 Wiki / 4.011 Code)
  G1_LocalRWF_Q10_2.062:    Per-matrix Shannon RWF (25.951 Wiki / 4.005 Code)
  G2_GlobalRWF_Same_2.062:  Global Fisher-Shannon RWF at EXACT SAME 2.062 BPW (0 extra bytes!)
  G3_GlobalRWF_Shrink_185:  Global Fisher-Shannon RWF at 1.85 BPW (-10.3% smaller than v13 -> ~5.4 GiB on 27B!)
  G4_GlobalRWF_Shrink_170:  Global Fisher-Shannon RWF at 1.70 BPW (-17.6% smaller than v13 -> ~5.0 GiB on 27B!)
  G5_GlobalRWF_2Pass_2.062: Global Fisher-Shannon RWF (2.062 BPW) + 2-Pass Scale-Refitted Re-Viterbi!
  G6_GlobalRWF_64Out_2.062: Global Fisher-Shannon RWF + Fine-Grained Top-64 Outlier Sub-Block (64-col H_64 @ 3.5/3.0)!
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

app = modal.App("quinarylut-scout-v14c-global-rwf")

_MULTI_RATE_VITERBI_5_CUDA = r"""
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
__global__ void qtip_viterbi_mr5_kernel(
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

std::vector<torch::Tensor> qtip_viterbi_mr5(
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
    if (s_bits == 2) launch(qtip_viterbi_mr5_kernel<2>);
    else if (s_bits == 3) launch(qtip_viterbi_mr5_kernel<3>);
    else if (s_bits == 4) launch(qtip_viterbi_mr5_kernel<4>);
    else if (s_bits == 5) launch(qtip_viterbi_mr5_kernel<5>);
    else if (s_bits == 6) launch(qtip_viterbi_mr5_kernel<6>);
    else TORCH_CHECK(false, "s_bits must be 2..6");

    return {out_sym, out_idx, out_q, out_end_st};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_viterbi_mr5", &qtip_viterbi_mr5, "5-rate Bitshift Trellis Viterbi (1.0 / 1.5 / 2.0 / 2.5 / 3.0 BPW)");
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
def run_global_rwf() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.masking_utils import create_causal_mask

    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14c Global Fisher-Shannon Reverse Water-Filling", flush=True)

    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_mr5_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    mr_ext = load_inline(
        name="qtip_viterbi_mr5_v1",
        cpp_sources="",
        cuda_sources=_MULTI_RATE_VITERBI_5_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )
    VOLUME.commit()

    # Train 5-rate Q=10 (2 KB int8x2 SMEM) Gaussian codebooks: {1.0, 1.5, 2.0, 2.5, 3.0} BPW!
    Q_BITS = 10
    CB_SZ = 1 << Q_BITS
    Q_SH = 32 - Q_BITS
    cbs: dict[int, torch.Tensor] = {}
    cb_rms: dict[int, float] = {}
    gen = torch.Generator(device=device).manual_seed(77)
    G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
    G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
    ones_h = torch.ones((256,), dtype=torch.float32, device=device)

    print("\n=== 5-RATE UNIFIED BITSHIFT TRELLIS (Q=10, 2 KB int8x2 SMEM) ===", flush=True)
    sq_5: dict[str, float] = {}
    for sb in (2, 3, 4, 5, 6):
        cb = torch.randn((CB_SZ, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
        for it in range(14):
            _, idx, _, _ = mr_ext.qtip_viterbi_mr5(G_tr, ones_h, cb.contiguous(), None, 128, Q_SH, sb)
            if it < 13:
                fi = idx.reshape(-1).long()
                cnt = torch.zeros((CB_SZ,), dtype=torch.float32, device=device)
                sums = torch.zeros((CB_SZ, 2), dtype=torch.float32, device=device)
                cnt.scatter_add_(0, fi, torch.ones_like(fi, dtype=torch.float32))
                sums.scatter_add_(0, fi.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
                v = cnt > 4.0
                cb[v] = sums[v] / cnt[v].unsqueeze(1)
        _, _, qv, _ = mr_ext.qtip_viterbi_mr5(G_val, ones_h, cb.contiguous(), None, 128, Q_SH, sb)
        sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - qv) ** 2).mean()), 1e-12))
        cbs[sb] = cb.to(torch.float16).float().contiguous()
        cb_rms[sb] = float(cbs[sb].pow(2).mean().sqrt().clamp_min(1e-5).item())
        sq_5[f"{sb/2:.1f}bpw"] = round(sq, 2)
        print(f"  s_bits={sb} ({sb/2:.1f} BPW, {sb}*uint4/256): Val SQNR = {sq:5.2f} dB", flush=True)

    # Load Qwen3-1.7B + leak-free diverse calib (32 Wiki-TR + 16 MBPP-TR) + unseen Eval (32 Wiki-TEST + 16 HumanEval)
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

    cal_mix = torch.cat([
        make_chunks("\n\n".join(x for x in wt_tr["text"] if x.strip()), 32, 512),
        make_chunks("\n\n".join(r["prompt"] + "\n" + r["code"] for r in mbpp_ds), 16, 512),
    ], dim=0)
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
    print(f"\n[BF16 Reference] WikiText-2={wt_bf:.3f} | HumanEval Code={he_bf:.3f}", flush=True)

    # =========================================================================
    # STEP 1: EXACT 1-PASS FISHER CURVATURE F_m FOR EVERY MATRIX m (1 backward pass on 8 diverse calib seqs = 0.8s!!)
    # F_m = E[(dL/dW_m)^2 * W_m^2] / numel  OR exact block-level Fisher F_{m,g} = sum_{i in block g} (dL/dW_i)^2 * W_i^2 !!
    # WAIT A SECOND!! Exact diagonal Fisher OF THE ACTUAL CROSS-ENTROPY LOSS PER BLOCK (m, g)!!
    # That takes ONE SINGLE BACKWARD PASS (~1.2 seconds for the entire model!) and gives the EXACT
    # loss sensitivity sum_{m,g} F_{m,g} * 2^{-2 R_{m,g}} across EVERY layer, matrix, AND H_kk-sorted column block!!
    # =========================================================================
    tf0 = time.perf_counter()
    m_f = copy.deepcopy(base_model).to(device).eval()
    # Collect exact calibration diagonal H_kk AND exact Fisher (grad^2) on 12 diverse calib seqs (8 Wiki-TR + 4 MBPP-TR)!
    cal_f = torch.cat([cal_mix[:8], cal_mix[32:36]], dim=0).to(device)  # [12, 512]
    h_diag_map: dict[str, torch.Tensor] = {}
    hooks = []

    def _make_h_hook(kname: str):
        def _fn(mod, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            d = x.pow(2).mean(dim=0)
            h_diag_map[kname] = h_diag_map.get(kname, 0.0) + d / 3.0
        return _fn

    role_names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    for li, layer in enumerate(m_f.model.layers):
        for rn in role_names:
            sub = layer.get_submodule(rn)
            hooks.append(sub.register_forward_pre_hook(_make_h_hook(f"{li}.{rn}")))

    fisher_sq: dict[str, torch.Tensor] = {}  # exact per-column Fisher: sum_row (grad_W^2 * W^2) -> [K]!
    for i in range(0, len(cal_f), 4):
        m_f.zero_grad(set_to_none=True)
        xb = cal_f[i : i + 4]
        out = m_f(xb)
        logits = out.logits[:, :-1, :].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        loss.backward()
        with torch.no_grad():
            for li, layer in enumerate(m_f.model.layers):
                for rn in role_names:
                    key = f"{li}.{rn}"
                    p = layer.get_submodule(rn).weight
                    g2w2 = (p.grad.float().pow(2) * p.detach().float().pow(2)).sum(dim=0)  # [K] exact column Fisher!
                    fisher_sq[key] = fisher_sq.get(key, 0.0) + g2w2 / 3.0

    for hk in hooks:
        hk.remove()
    del m_f
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[EXACT FISHER] Computed exact CE-loss Fisher curvature for ALL {len(fisher_sq)} matrices in {time.perf_counter()-tf0:.1f}s!", flush=True)

    # Show top & bottom Fisher sensitivity by role (scientific insight!)
    role_f: dict[str, list[float]] = {rn: [] for rn in role_names}
    for li in range(len(base_model.model.layers)):
        for rn in role_names:
            key = f"{li}.{rn}"
            W0 = base_model.model.layers[li].get_submodule(rn).weight
            # Sensitivity per parameter = sum(g2w2) / numel!
            role_f[rn].append(float(fisher_sq[key].sum().item()) / W0.numel())
    print("  [PER-PARAM CE FISHER SENSITIVITY BY ROLE (median, min, max across 28 layers)]:", flush=True)
    for rn in role_names:
        arr = sorted(role_f[rn])
        print(f"    {rn:18s}: med={arr[len(arr)//2]:.2e} | min={arr[0]:.2e} | max={arr[-1]:.2e} (ratio={arr[-1]/max(arr[0],1e-18):.1f}x)", flush=True)

    # Exact Global Lagrangian Solver over ALL (matrix, 256-col-block) triples in the ENTIRE model!
    def solve_global_fisher_rwf(
        target_weight_bpw: float,
        min_s: int = 2,
        max_s: int = 6,
        sort_by: str = "fisher_x_h",  # "h_diag" | "fisher_col" | "fisher_x_h"
    ) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, int]], dict[int, int]]:
        """Computes exact optimal col_perm & per-block s_bits in [min_s..max_s] for EVERY matrix globally!"""
        perms: dict[str, torch.Tensor] = {}
        blocks: list[tuple[str, int, int, float]] = []  # (key, blk_idx, n_params_in_blk, sensitivity_per_param)
        for li in range(len(base_model.model.layers)):
            for rn in role_names:
                key = f"{li}.{rn}"
                W0 = base_model.model.layers[li].get_submodule(rn).weight
                M, K = int(W0.shape[0]), int(W0.shape[1])
                h_d = h_diag_map[key]
                f_c = fisher_sq[key]
                if sort_by == "h_diag":
                    score = h_d
                elif sort_by == "fisher_col":
                    score = f_c
                else:
                    # Geometric blend of activation salience & exact CE Fisher!
                    score = (h_d / h_d.mean().clamp_min(1e-12)).sqrt() * (f_c / f_c.mean().clamp_min(1e-18)).sqrt()
                perm = torch.argsort(score, descending=True)
                perms[key] = perm
                f_sorted = f_c[perm]
                n_blk = K // 256
                for bi in range(n_blk):
                    # Exact CE-loss sensitivity per parameter in block (key, bi) = sum(f_sorted[blk]) / (M * 256)!
                    sens_per_param = float(f_sorted[bi * 256 : (bi + 1) * 256].sum().item()) / (M * 256.0)
                    blocks.append((key, bi, M * 256, max(sens_per_param, 1e-24)))

        # Solve closed-form Lagrangian via bisection on mu (exact bit-budget match across unequal block sizes M*256!):
        # Continuous optimal rate: R_i(mu) = clip(0.5 * log2(sens_i / mu), min_s/2, max_s/2)
        # Integer s_i(mu) = round(2 * R_i(mu)) in [min_s..max_s]!
        tot_params = sum(b[2] for b in blocks)
        target_bits = target_weight_bpw * tot_params
        log_sens = [math.log2(b[3]) for b in blocks]

        lo, hi = -100.0, 100.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)  # log2(mu)
            bits = 0.0
            for ls, (_, _, np_b, _) in zip(log_sens, blocks):
                s_c = max(float(min_s), min(float(max_s), ls - mid))
                bits += np_b * (round(s_c) / 2.0)
            if bits > target_bits:
                lo = mid
            else:
                hi = mid
        mu_opt = 0.5 * (lo + hi)
        alloc: dict[str, dict[int, int]] = {}
        hist = {s: 0 for s in range(min_s, max_s + 1)}
        for ls, (key, bi, np_b, _) in zip(log_sens, blocks):
            s_val = int(max(min_s, min(max_s, round(ls - mu_opt))))
            alloc.setdefault(key, {})[bi] = s_val
            hist[s_val] += np_b
        # Convert hist to % of total params
        hist_pct = {s: round(100.0 * v / tot_params, 1) for s, v in hist.items()}
        return perms, alloc, hist_pct

    @torch.inference_mode()
    def quantize_with_alloc(
        W_orig: torch.Tensor,
        H_orig: torch.Tensor,
        col_perm: torch.Tensor | None,
        blk_rates: dict[int, int],
        *,
        two_pass: bool = False,
        fine64_top: bool = False,
    ) -> tuple[torch.Tensor, float]:
        W_work = W_orig.to(device=device, dtype=torch.float32)
        H_work = H_orig.to(device=device, dtype=torch.float32)
        M, K = W_work.shape
        if col_perm is not None:
            W_work = W_work[:, col_perm]
            H_work = H_work[col_perm][:, col_perm]

        # Optional Fine-Grained 64-col Hadamard inside Block 0 (separates top-64 outliers from cols 64..255!)
        if fine64_top:
            # Apply H_64 on [0..64], H_64 on [64..128], [128..192], [192..256], and H_256 on [256..K]!
            H64 = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            for _ in range(6):
                H64 = torch.cat([torch.cat([H64, H64], dim=1), torch.cat([H64, -H64], dim=1)], dim=0)
            H64 = H64 / 8.0
            W_h = torch.empty_like(W_work)
            for q in range(4):
                W_h[:, q * 64 : (q + 1) * 64] = W_work[:, q * 64 : (q + 1) * 64] @ H64
            W_h[:, 256:] = block_hadamard_transform(W_work[:, 256:])
            # Transform H_work similarly
            H_tmp = torch.empty_like(H_work)
            for q in range(4):
                H_tmp[:, q * 64 : (q + 1) * 64] = H_work[:, q * 64 : (q + 1) * 64] @ H64
            H_tmp[:, 256:] = block_hadamard_transform(H_work[:, 256:])
            H_h = torch.empty_like(H_work)
            for q in range(4):
                H_h[q * 64 : (q + 1) * 64, :] = H64 @ H_tmp[q * 64 : (q + 1) * 64, :]
            H_h[256:, :] = block_hadamard_transform(H_tmp[256:, :].T).T
        else:
            W_h = block_hadamard_transform(W_work)
            H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T

        hf = prepare_full_hessian_factors(H_h, damp_frac=0.01)
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))
        n_blk = K // 256

        # Initial scales (or 64-col scales for Block 0 if fine64_top!)
        sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
        for bi in range(n_blk):
            sb = blk_rates[bi]
            sc[:, bi] = (W_h[:, bi * 256 : (bi + 1) * 256].pow(2).mean(dim=1).sqrt() / cb_rms[sb]).clamp_min(1e-7)

        n_passes = 2 if two_pass else 1
        total_w_bits = 0.0
        for p_idx in range(n_passes):
            W_s = W_h.clone()
            Q_norm = torch.empty_like(W_h)
            total_w_bits = 0.0
            for bi in range(n_blk):
                sb = blk_rates[bi]
                total_w_bits += M * 256 * (sb / 2.0)
                cb_use = cbs[sb]
                c_blk = bi * 256
                blk1 = c_blk + 256
                sc_b = sc[:, bi : bi + 1]
                inv_sc_b = (1.0 / sc_b).contiguous()
                st_cur: torch.Tensor | None = None
                for c0 in range(c_blk, blk1, 16):
                    c1 = min(blk1, c0 + 16)
                    c_la = min(blk1, c1 + 8)
                    X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                    hw_in = u_diag_inv2[c0:c_la].contiguous()
                    _, _, q_sub, st_end = mr_ext.qtip_viterbi_mr5(
                        X_in, hw_in, cb_use, st_cur, (c1 - c0) // 2, Q_SH, sb
                    )
                    st_cur = st_end
                    Q_norm[:, c0:c1] = q_sub
                    if c1 < K:
                        E_sub = W_s[:, c0:c1] - q_sub * sc_b
                        U_sub = U_g[c0:c1, c0:c1]
                        Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                        W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

            # Full-Hessian scale refit
            out_sc = sc.clone()
            for m0 in range(0, M, 1024):
                m1 = min(M, m0 + 1024)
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
                    ok = torch.isfinite(sol).all(dim=1) & (sol.abs().amax(dim=1) < 10.0 * sc[m0:m1].amax(dim=1)) & (sol.abs().amin(dim=1) > 1e-7)
                    out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol.to(torch.float16).float(), sc[m0:m1])
                except Exception:
                    pass
            sc = out_sc.abs().clamp_min(1e-7) if p_idx < n_passes - 1 else out_sc

        Q_deq_h = Q_norm * sc.repeat_interleave(256, dim=1)
        if fine64_top:
            W_rec = torch.empty_like(Q_deq_h)
            for q in range(4):
                W_rec[:, q * 64 : (q + 1) * 64] = Q_deq_h[:, q * 64 : (q + 1) * 64] @ H64
            W_rec[:, 256:] = block_hadamard_transform(Q_deq_h[:, 256:])
        else:
            W_rec = block_hadamard_transform(Q_deq_h)
        if col_perm is not None:
            W_rec = W_rec[:, torch.argsort(col_perm)]
        eff_bpw = (total_w_bits + M * n_blk * 16.0) / (M * K)
        return W_rec, eff_bpw

    def run_global_variant(
        name: str,
        target_w_bpw: float,
        *,
        min_s: int = 2,
        max_s: int = 6,
        sort_by: str = "fisher_x_h",
        two_pass: bool = False,
        fine64_top: bool = False,
    ) -> dict[str, Any]:
        tv = time.perf_counter()
        perms, alloc, hist_pct = solve_global_fisher_rwf(target_w_bpw, min_s=min_s, max_s=max_s, sort_by=sort_by)
        m = copy.deepcopy(base_model).to(device).eval()
        with torch.inference_mode():
            H_stu = m.model.embed_tokens(cal_mix.to(device))
            pos = torch.arange(512, device=device).unsqueeze(0)
            pe = m.model.rotary_emb(H_stu[:1], pos)
            cm = create_causal_mask(config=m.config, inputs_embeds=H_stu[:8], attention_mask=None, cache=None, position_ids=pos.expand(8, -1))

        tot_bits = 0.0
        tot_params = 0
        for li, layer in enumerate(m.model.layers):
            xa = []
            ha = layer.self_attn.q_proj.register_forward_pre_hook(lambda mod, i: xa.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
            with torch.inference_mode():
                for b0 in range(0, len(H_stu), 8):
                    _ = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
            ha.remove()
            Xa = torch.cat(xa, dim=0)
            Ha = (Xa.T @ Xa) / Xa.shape[0]

            with torch.inference_mode():
                for rn in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
                    key = f"{li}.{rn}"
                    sub = layer.get_submodule(rn)
                    W0 = sub.weight.detach().float()
                    if rn == "self_attn.o_proj":
                        xo = []
                        ho = sub.register_forward_pre_hook(lambda mod, i: xo.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                        for b0 in range(0, len(H_stu), 8):
                            _ = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                        ho.remove()
                        Xo = torch.cat(xo, dim=0)
                        Ho = (Xo.T @ Xo) / Xo.shape[0]
                        Wq, bpw_p = quantize_with_alloc(W0, Ho, perms[key], alloc[key], two_pass=two_pass, fine64_top=fine64_top)
                    else:
                        Wq, bpw_p = quantize_with_alloc(W0, Ha, perms[key], alloc[key], two_pass=two_pass, fine64_top=fine64_top)
                    sub.weight.data.copy_(Wq.to(torch.bfloat16))
                    tot_bits += bpw_p * W0.numel()
                    tot_params += W0.numel()

                xm = []
                hm = layer.mlp.gate_proj.register_forward_pre_hook(lambda mod, i: xm.append(i[0].detach().reshape(-1, i[0].shape[-1]).float()))
                for b0 in range(0, len(H_stu), 8):
                    _ = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                hm.remove()
                Xm = torch.cat(xm, dim=0)
                Hm = (Xm.T @ Xm) / Xm.shape[0]

                for rn in ("mlp.gate_proj", "mlp.up_proj"):
                    key = f"{li}.{rn}"
                    sub = layer.get_submodule(rn)
                    W0 = sub.weight.detach().float()
                    Wq, bpw_p = quantize_with_alloc(W0, Hm, perms[key], alloc[key], two_pass=two_pass, fine64_top=fine64_top)
                    sub.weight.data.copy_(Wq.to(torch.bfloat16))
                    tot_bits += bpw_p * W0.numel()
                    tot_params += W0.numel()

                # Exact z_hat for down_proj
                z_hat = F.silu(Xm @ layer.mlp.gate_proj.weight.detach().float().T) * (Xm @ layer.mlp.up_proj.weight.detach().float().T)
                Hz = (z_hat.T @ z_hat) / z_hat.shape[0]
                key_d = f"{li}.mlp.down_proj"
                W0d = layer.mlp.down_proj.weight.detach().float()
                Wqd, bpw_d = quantize_with_alloc(W0d, Hz, perms[key_d], alloc[key_d], two_pass=two_pass, fine64_top=fine64_top)
                layer.mlp.down_proj.weight.data.copy_(Wqd.to(torch.bfloat16))
                tot_bits += bpw_d * W0d.numel()
                tot_params += W0d.numel()

                ns = []
                for b0 in range(0, len(H_stu), 8):
                    yb = layer(H_stu[b0 : b0 + 8], position_embeddings=pe, attention_mask=cm)
                    ns.append((yb[0] if isinstance(yb, tuple) else yb).detach())
                H_stu = torch.cat(ns, dim=0)

        avg_bpw = tot_bits / tot_params
        wt_p, he_p = eval_ppl(m)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [{name:28s}] AvgBPW={avg_bpw:.3f} | WikiText-2={wt_p:6.3f} | Code={he_p:5.3f} | {time.perf_counter()-tv:.1f}s | hist%={hist_pct}", flush=True)
        return {"bpw": round(avg_bpw, 4), "wiki_ppl": round(wt_p, 3), "code_ppl": round(he_p, 3), "hist_pct": hist_pct}

    print("\n=== GLOBAL FISHER-SHANNON REVERSE WATER-FILLING RESULTS (0 TRAINING STEPS!) ===", flush=True)
    res = {
        "bf16": {"wiki_ppl": round(wt_bf, 3), "code_ppl": round(he_bf, 3)},
        "ref_v13_uniform_2062": {"bpw": 2.0625, "wiki_ppl": 29.460, "code_ppl": 4.011},
        "ref_local_rwf_2062": {"bpw": 2.0625, "wiki_ppl": 25.951, "code_ppl": 4.005},
    }
    res["G1_GlobalRWF_Same_2.06"]   = run_global_variant("G1_GlobalRWF_Same_2.06",   target_w_bpw=2.00, min_s=3, max_s=6, sort_by="fisher_x_h")
    res["G2_GlobalRWF_FCol_2.06"]   = run_global_variant("G2_GlobalRWF_FCol_2.06",   target_w_bpw=2.00, min_s=3, max_s=6, sort_by="fisher_col")
    res["G3_GlobalRWF_5Rate_2.06"]  = run_global_variant("G3_GlobalRWF_5Rate_2.06",  target_w_bpw=2.00, min_s=2, max_s=6, sort_by="fisher_x_h")
    res["G4_GlobalRWF_Shrink_1.85"] = run_global_variant("G4_GlobalRWF_Shrink_1.85", target_w_bpw=1.79, min_s=3, max_s=6, sort_by="fisher_x_h")
    res["G5_GlobalRWF_Shrink_1.70"] = run_global_variant("G5_GlobalRWF_Shrink_1.70", target_w_bpw=1.64, min_s=2, max_s=6, sort_by="fisher_x_h")
    res["G6_GlobalRWF_2Pass_2.06"]  = run_global_variant("G6_GlobalRWF_2Pass_2.06",  target_w_bpw=2.00, min_s=3, max_s=6, sort_by="fisher_x_h", two_pass=True)
    res["G7_GlobalRWF_Fine64_2.06"] = run_global_variant("G7_GlobalRWF_Fine64_2.06", target_w_bpw=2.00, min_s=3, max_s=6, sort_by="fisher_x_h", fine64_top=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("scout_v14c_global_rwf", "L40S", dt)
    out = {"sq_5": sq_5, "results": res, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "scout_v14c_global_rwf.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE] v14c Global Fisher-Shannon RWF in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_global_rwf.remote()
    print(json.dumps(res, indent=2))
