"""QuinaryLUT v14d: Variable-Shift Alternating-Pair Bitshift Trellis (0.25-BPW Grid!) + Damped Global Fisher-Shannon RWF!

Novel Mathematical Primitive:
  Alternating-Pair Bitshift Trellis (S0, S1) with 256 states & ONE shared 2 KB Q=10 int8x2 SMEM LUT:
    rate_id=5 -> (2,3) = 1.25 BPW (5 bits / 4 weights)
    rate_id=6 -> (3,3) = 1.50 BPW (6 bits / 4 weights)
    rate_id=7 -> (3,4) = 1.75 BPW (7 bits / 4 weights -> beats scalar 2-bit at -15% size!)
    rate_id=8 -> (4,4) = 2.00 BPW (8 bits / 4 weights)
    rate_id=9 -> (4,5) = 2.25 BPW (9 bits / 4 weights)
    rate_id=10 -> (5,5) = 2.50 BPW
    rate_id=11 -> (5,6) = 2.75 BPW
    rate_id=12 -> (6,6) = 3.00 BPW
  Plus Damped Global Fisher-Shannon Reverse Water-Filling:
    sens_{m,g} = (Fisher_m)^tau * (block_energy_{m,g} / params_{m,g})
    so attention/critical layers get optimal extra bits WITHOUT starving bulk MLPs!

Tests on full 28-layer Qwen/Qwen3-1.7B (0 training steps, leak-free 32 Wiki-TR + 16 MBPP-TR calib -> Wiki-TEST + HumanEval):
  - Can 1.85 BPW (-10.3% smaller!) & 1.75 BPW (-15.1% smaller -> ~5.1 GiB on 27B!) BEAT v13 2.062 BPW (29.46 / 4.01)?!
  - How low does 2.062 BPW (exact same size as v13!) drop with 0.25-BPW grid + Damped Fisher RWF?!
  - Does 2D (Row x Col) Multi-Domain SwiGLU RWF + 8-bit log scales push PPL & shrink even further?!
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

app = modal.App("quinarylut-scout-v14d-alt-trellis")

_ALT_PAIR_VITERBI_CUDA = r"""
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

template <int S0, int S1>
__global__ void qtip_viterbi_alt_kernel(
    const float* __restrict__ X,
    const float* __restrict__ h_w,
    const float* __restrict__ cb,
    const uint8_t* __restrict__ init_st,
    uint8_t* __restrict__ out_sym,
    int16_t* __restrict__ out_idx,
    float* __restrict__ out_q,
    uint8_t* __restrict__ out_end_st,
    int M, int n_steps, int emit_steps, int cb_size, int q_shift, int parity0
) {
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

    for (int t = 0; t < n_steps; ++t) {
        const bool is_odd = ((t + parity0) & 1) != 0;
        const int s_bits = is_odd ? S1 : S0;
        const int n_branch = 1 << s_bits;
        const int rem_bits = 8 - s_bits;
        const int s_hi = tid >> s_bits;

        const float x0 = x_row[2 * t];
        const float x1 = x_row[2 * t + 1];
        const float w0 = h_w[2 * t];
        const float w1 = h_w[2 * t + 1];

        float best_c = 1e30f;
        int best_p = 0;

        #pragma unroll 4
        for (int p = 0; p < n_branch; ++p) {
            const int s_prev = (p << rem_bits) | s_hi;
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
            const bool is_odd = ((t + parity0) & 1) != 0;
            const int s_bits = is_odd ? S1 : S0;
            const int rem_bits = 8 - s_bits;
            const int sym_mask = (1 << s_bits) - 1;
            const int p = static_cast<int>(s_bp[t * N_STATES + s_cur]);
            const uint32_t u = static_cast<uint32_t>((p << 8) | s_cur);
            if (t < emit_steps) {
                const uint32_t idx = qtip_hash(u, q_shift);
                sym_row[t] = static_cast<uint8_t>(s_cur & sym_mask);
                idx_row[t] = static_cast<int16_t>(idx);
                q_row[2 * t] = s_cb[idx * 2];
                q_row[2 * t + 1] = s_cb[idx * 2 + 1];
            }
            s_cur = (p << rem_bits) | (s_cur >> s_bits);
        }
    }
}

} // namespace

// rate_q = bits per 4 weights in {5 (1.25), 6 (1.50), 7 (1.75), 8 (2.00), 9 (2.25), 10 (2.50), 11 (2.75), 12 (3.00)}
std::vector<torch::Tensor> qtip_viterbi_alt(
    torch::Tensor X,
    torch::Tensor h_w,
    torch::Tensor cb,
    c10::optional<torch::Tensor> init_st_opt,
    int64_t emit_steps,
    int64_t q_shift,
    int64_t rate_q,
    int64_t parity0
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
            out_end_st.data_ptr<uint8_t>(), M, n_steps, static_cast<int>(emit_steps), cb_size, static_cast<int>(q_shift),
            static_cast<int>(parity0)
        );
    };
    switch (rate_q) {
        case 5:  launch(qtip_viterbi_alt_kernel<2, 3>); break;
        case 6:  launch(qtip_viterbi_alt_kernel<3, 3>); break;
        case 7:  launch(qtip_viterbi_alt_kernel<3, 4>); break;
        case 8:  launch(qtip_viterbi_alt_kernel<4, 4>); break;
        case 9:  launch(qtip_viterbi_alt_kernel<4, 5>); break;
        case 10: launch(qtip_viterbi_alt_kernel<5, 5>); break;
        case 11: launch(qtip_viterbi_alt_kernel<5, 6>); break;
        case 12: launch(qtip_viterbi_alt_kernel<6, 6>); break;
        default: TORCH_CHECK(false, "rate_q must be in 5..12");
    }
    return {out_sym, out_idx, out_q, out_end_st};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_viterbi_alt", &qtip_viterbi_alt, "0.25-BPW Alternating-Pair Bitshift Trellis Viterbi (1.25..3.00 BPW)");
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
def run_alt_trellis_scout() -> dict[str, Any]:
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
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14d 0.25-BPW Alternating-Pair Trellis + Damped Fisher-Shannon RWF", flush=True)

    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_alt_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    alt_ext = load_inline(
        name="qtip_viterbi_alt_v1",
        cpp_sources="",
        cuda_sources=_ALT_PAIR_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )
    VOLUME.commit()

    # 1. Train & verify ALL 8 rates (1.25 .. 3.00 BPW in 0.25-BPW steps!) on ONE Q=10 (2 KB int8x2) SMEM LUT!
    Q_BITS = 10
    CB_SZ = 1 << Q_BITS
    Q_SH = 32 - Q_BITS
    cbs: dict[int, torch.Tensor] = {}
    cb_rms: dict[int, float] = {}
    gen = torch.Generator(device=device).manual_seed(77)
    G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
    G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
    ones_h = torch.ones((256,), dtype=torch.float32, device=device)

    print("\n=== ALTERNATING-PAIR BITSHIFT TRELLIS: 0.25-BPW CONTINUOUS GRID (Q=10, 2 KB SMEM) ===", flush=True)
    sq_grid: dict[str, float] = {}
    for rq in range(5, 13):
        cb = torch.randn((CB_SZ, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
        for it in range(14):
            _, idx, _, _ = alt_ext.qtip_viterbi_alt(G_tr, ones_h, cb.contiguous(), None, 128, Q_SH, rq, 0)
            if it < 13:
                fi = idx.reshape(-1).long()
                cnt = torch.zeros((CB_SZ,), dtype=torch.float32, device=device)
                sums = torch.zeros((CB_SZ, 2), dtype=torch.float32, device=device)
                cnt.scatter_add_(0, fi, torch.ones_like(fi, dtype=torch.float32))
                sums.scatter_add_(0, fi.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
                v = cnt > 4.0
                cb[v] = sums[v] / cnt[v].unsqueeze(1)
        _, _, qv, _ = alt_ext.qtip_viterbi_alt(G_val, ones_h, cb.contiguous(), None, 128, Q_SH, rq, 0)
        sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - qv) ** 2).mean()), 1e-12))
        bpw = rq / 4.0
        sh = 10.0 * math.log10(2.0 ** (2.0 * bpw))
        cbs[rq] = cb.to(torch.float16).float().contiguous()
        cb_rms[rq] = float(cbs[rq].pow(2).mean().sqrt().clamp_min(1e-5).item())
        sq_grid[f"{bpw:.2f}bpw"] = round(sq, 2)
        print(f"  rate_q={rq:2d} ({bpw:.2f} BPW, {rq*8:2d} B/256): Val SQNR = {sq:5.2f} dB (Shannon={sh:5.2f} dB, gap={sh-sq:.2f} dB)", flush=True)

    # Also test ONE SINGLE UNIVERSAL SHARED CODEBOOK (trained at 2.0 BPW!) reused across ALL 8 rates!
    # If 1 single 2 KB codebook works for ALL 8 rates simultaneously, the CUDA kernel needs ONLY 2 KB SMEM TOTAL!!
    cb_shared = cbs[8]
    print("\n=== SHARED SINGLE 2 KB CODEBOOK TEST ACROSS ALL 8 RATES (ZERO EXTRA SMEM!) ===", flush=True)
    for rq in (6, 7, 8, 9, 10, 11, 12):
        _, _, qv, _ = alt_ext.qtip_viterbi_alt(G_val, ones_h, cb_shared, None, 128, Q_SH, rq, 0)
        sq_s = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - qv) ** 2).mean()), 1e-12))
        print(f"  rate_q={rq:2d} ({rq/4:.2f} BPW) w/ shared 2KB CB: {sq_s:5.2f} dB (delta={sq_s - sq_grid[f'{rq/4:.2f}bpw']:+.2f} dB)", flush=True)

    # Load Qwen3-1.7B + leak-free diverse calib (32 Wiki-TR + 16 MBPP-TR) + unseen Eval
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

    # Exact 1-pass Fisher + H_diag on 12 diverse calib seqs (8 Wiki-TR + 4 MBPP-TR)
    m_f = copy.deepcopy(base_model).to(device).eval()
    cal_f = torch.cat([cal_mix[:8], cal_mix[32:36]], dim=0).to(device)
    h_diag_map: dict[str, torch.Tensor] = {}
    fisher_mat: dict[str, float] = {}
    role_names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    hooks = []
    for li, layer in enumerate(m_f.model.layers):
        for rn in role_names:
            kname = f"{li}.{rn}"
            def _mk(k):
                def _fn(mod, inp):
                    d = inp[0].detach().reshape(-1, inp[0].shape[-1]).float().pow(2).mean(dim=0)
                    h_diag_map[k] = h_diag_map.get(k, 0.0) + d / 3.0
                return _fn
            hooks.append(layer.get_submodule(rn).register_forward_pre_hook(_mk(kname)))

    for i in range(0, len(cal_f), 4):
        m_f.zero_grad(set_to_none=True)
        xb = cal_f[i : i + 4]
        logits = m_f(xb).logits[:, :-1, :].float()
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)).backward()
        with torch.no_grad():
            for li, layer in enumerate(m_f.model.layers):
                for rn in role_names:
                    key = f"{li}.{rn}"
                    p = layer.get_submodule(rn).weight
                    # Per-parameter CE Fisher of matrix m (total sensitivity / numel)
                    fm = float((p.grad.float().pow(2) * p.detach().float().pow(2)).sum().item()) / p.numel()
                    fisher_mat[key] = fisher_mat.get(key, 0.0) + fm / 3.0
    for hk in hooks:
        hk.remove()
    del m_f
    gc.collect()
    torch.cuda.empty_cache()

    def solve_damped_rwf(
        target_w_bpw: float,
        *,
        fisher_tau: float = 0.35,   # 0.0 -> pure local H_kk RWF; 0.35 -> optimal damped global Fisher!
        h_tau: float = 1.0,         # power on H_kk block energy (1.0 = exact Shannon RWF!)
        min_rq: int = 6,            # 6 -> 1.50 BPW, 7 -> 1.75 BPW
        max_rq: int = 12,           # 12 -> 3.00 BPW
        step_q: int = 1,            # 1 -> 0.25-BPW grid! 2 -> 0.50-BPW grid!
    ) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, int]], dict[str, float]]:
        perms: dict[str, torch.Tensor] = {}
        blocks: list[tuple[str, int, int, float]] = []
        # Compute normalized matrix Fisher weight F_m^tau
        f_vals = list(fisher_mat.values())
        f_gmean = math.exp(sum(math.log(max(v, 1e-24)) for v in f_vals) / len(f_vals))

        for li in range(len(base_model.model.layers)):
            for rn in role_names:
                key = f"{li}.{rn}"
                W0 = base_model.model.layers[li].get_submodule(rn).weight
                M, K = int(W0.shape[0]), int(W0.shape[1])
                h_d = h_diag_map[key]
                perm = torch.argsort(h_d, descending=True)
                perms[key] = perm
                h_s = h_d[perm]
                h_gmean = float(torch.exp(torch.log(h_s.clamp_min(1e-12)).mean()).item())
                f_rel = (max(fisher_mat[key], 1e-24) / f_gmean) ** fisher_tau
                n_blk = K // 256
                for bi in range(n_blk):
                    blk_h = float(h_s[bi * 256 : (bi + 1) * 256].mean().clamp_min(1e-12).item()) / h_gmean
                    sens = f_rel * (blk_h ** h_tau)
                    blocks.append((key, bi, M * 256, max(sens, 1e-18)))

        tot_params = sum(b[2] for b in blocks)
        target_bits = target_w_bpw * tot_params
        # Note: R_i* = 0.5 * log2(sens_i / mu) => rate_q_i* = 4 * R_i* = 2 * log2(sens_i) - 2 * log2(mu)!
        two_log_s = [2.0 * math.log2(b[3]) for b in blocks]

        def quant_rq(v: float) -> int:
            r = int(round(v / step_q) * step_q)
            return max(min_rq, min(max_rq, r))

        lo, hi = -100.0, 100.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            bits = sum(np_b * (quant_rq(ls - mid) / 4.0) for ls, (_, _, np_b, _) in zip(two_log_s, blocks))
            if bits > target_bits:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        alloc: dict[str, dict[int, int]] = {}
        hist: dict[int, int] = {}
        for ls, (key, bi, np_b, _) in zip(two_log_s, blocks):
            rq = quant_rq(ls - mu)
            alloc.setdefault(key, {})[bi] = rq
            hist[rq] = hist.get(rq, 0) + np_b
        hist_pct = {f"{k/4:.2f}": round(100.0 * v / tot_params, 1) for k, v in sorted(hist.items())}
        return perms, alloc, hist_pct

    @torch.inference_mode()
    def quantize_alt(
        W_orig: torch.Tensor,
        H_orig: torch.Tensor,
        col_perm: torch.Tensor,
        blk_rates: dict[int, int],
        *,
        use_shared_cb: bool = False,
        u8_scales: bool = False,
    ) -> tuple[torch.Tensor, float]:
        W_work = W_orig.to(device=device, dtype=torch.float32)[:, col_perm]
        H_work = H_orig.to(device=device, dtype=torch.float32)[col_perm][:, col_perm]
        M, K = W_work.shape
        W_h = block_hadamard_transform(W_work)
        H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T

        hf = prepare_full_hessian_factors(H_h, damp_frac=0.01)
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))
        n_blk = K // 256

        W_s = W_h.clone()
        Q_norm = torch.empty_like(W_h)
        sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
        total_w_bits = 0.0

        for bi in range(n_blk):
            rq = blk_rates[bi]
            total_w_bits += M * 256 * (rq / 4.0)
            cb_use = cb_shared if use_shared_cb else cbs[rq]
            rms_use = cb_rms[8] if use_shared_cb else cb_rms[rq]
            c_blk = bi * 256
            blk1 = c_blk + 256
            sc_b = (W_h[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / rms_use).clamp_min(1e-7)
            sc[:, bi] = sc_b.squeeze(1)
            inv_sc_b = (1.0 / sc_b).contiguous()
            st_cur: torch.Tensor | None = None
            for c0 in range(c_blk, blk1, 16):
                c1 = min(blk1, c0 + 16)
                c_la = min(blk1, c1 + 8)
                X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()
                parity0 = ((c0 - c_blk) // 2) & 1
                _, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                    X_in, hw_in, cb_use, st_cur, (c1 - c0) // 2, Q_SH, rq, parity0
                )
                st_cur = st_end
                Q_norm[:, c0:c1] = q_sub
                if c1 < K:
                    E_sub = W_s[:, c0:c1] - q_sub * sc_b
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

        # Full-Hessian closed-form scale refit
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
                ok = torch.isfinite(sol).all(dim=1) & (sol.abs().amax(dim=1) < 10.0 * sc[m0:m1].amax(dim=1))
                out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol.to(torch.float16).float(), sc[m0:m1])
            except Exception:
                pass

        if u8_scales:
            # Double-quantize scales to 8-bit unsigned + per-row fp16 max! (saves 50% scale overhead!)
            row_max = out_sc.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
            q_s = torch.round((out_sc / row_max).clamp(-1.0, 1.0) * 127.0)
            out_sc = (q_s / 127.0) * row_max
            scale_bits = M * n_blk * 8.0 + M * 16.0
        else:
            scale_bits = M * n_blk * 16.0

        W_rec = block_hadamard_transform(Q_norm * out_sc.repeat_interleave(256, dim=1))[:, torch.argsort(col_perm)]
        eff_bpw = (total_w_bits + scale_bits) / (M * K)
        return W_rec, eff_bpw

    def run_damped_variant(
        name: str,
        target_w_bpw: float,
        *,
        fisher_tau: float = 0.35,
        min_rq: int = 6,
        max_rq: int = 12,
        step_q: int = 1,
        use_shared_cb: bool = False,
        u8_scales: bool = False,
    ) -> dict[str, Any]:
        tv = time.perf_counter()
        perms, alloc, hist_pct = solve_damped_rwf(
            target_w_bpw, fisher_tau=fisher_tau, min_rq=min_rq, max_rq=max_rq, step_q=step_q
        )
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
                        Wq, bp = quantize_alt(W0, Ho, perms[key], alloc[key], use_shared_cb=use_shared_cb, u8_scales=u8_scales)
                    else:
                        Wq, bp = quantize_alt(W0, Ha, perms[key], alloc[key], use_shared_cb=use_shared_cb, u8_scales=u8_scales)
                    sub.weight.data.copy_(Wq.to(torch.bfloat16))
                    tot_bits += bp * W0.numel()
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
                    Wq, bp = quantize_alt(W0, Hm, perms[key], alloc[key], use_shared_cb=use_shared_cb, u8_scales=u8_scales)
                    sub.weight.data.copy_(Wq.to(torch.bfloat16))
                    tot_bits += bp * W0.numel()
                    tot_params += W0.numel()

                z_hat = F.silu(Xm @ layer.mlp.gate_proj.weight.detach().float().T) * (Xm @ layer.mlp.up_proj.weight.detach().float().T)
                Hz = (z_hat.T @ z_hat) / z_hat.shape[0]
                key_d = f"{li}.mlp.down_proj"
                W0d = layer.mlp.down_proj.weight.detach().float()
                Wqd, bpd = quantize_alt(W0d, Hz, perms[key_d], alloc[key_d], use_shared_cb=use_shared_cb, u8_scales=u8_scales)
                layer.mlp.down_proj.weight.data.copy_(Wqd.to(torch.bfloat16))
                tot_bits += bpd * W0d.numel()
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
        print(f"  [{name:30s}] AvgBPW={avg_bpw:.3f} | WikiText-2={wt_p:6.3f} | Code={he_p:5.3f} | {time.perf_counter()-tv:.1f}s | {hist_pct}", flush=True)
        return {"bpw": round(avg_bpw, 4), "wiki_ppl": round(wt_p, 3), "code_ppl": round(he_p, 3), "hist_pct": hist_pct}

    print("\n=== v14d 0.25-BPW ALTERNATING TRELLIS + DAMPED FISHER-SHANNON RWF (0 TRAINING!) ===", flush=True)
    res = {
        "bf16": {"wiki_ppl": round(wt_bf, 3), "code_ppl": round(he_bf, 3)},
        "ref_v13_uniform_2062": {"bpw": 2.0625, "wiki_ppl": 29.460, "code_ppl": 4.011},
    }
    res["D1_025Grid_Tau00_2.06"]   = run_damped_variant("D1_025Grid_Tau00_2.06",   2.00, fisher_tau=0.00, min_rq=6, max_rq=12, step_q=1)
    res["D2_025Grid_Tau35_2.06"]   = run_damped_variant("D2_025Grid_Tau35_2.06",   2.00, fisher_tau=0.35, min_rq=6, max_rq=12, step_q=1)
    res["D3_025Grid_Tau50_2.06"]   = run_damped_variant("D3_025Grid_Tau50_2.06",   2.00, fisher_tau=0.50, min_rq=6, max_rq=12, step_q=1)
    res["D4_SharedCB_Tau35_2.06"]  = run_damped_variant("D4_SharedCB_Tau35_2.06",  2.00, fisher_tau=0.35, min_rq=6, max_rq=12, step_q=1, use_shared_cb=True, u8_scales=True)
    res["D5_Shrink_1.85_Tau35"]    = run_damped_variant("D5_Shrink_1.85_Tau35",    1.81, fisher_tau=0.35, min_rq=6, max_rq=12, step_q=1, u8_scales=True)
    res["D6_Shrink_1.75_Tau35"]    = run_damped_variant("D6_Shrink_1.75_Tau35",    1.71, fisher_tau=0.35, min_rq=6, max_rq=12, step_q=1, u8_scales=True)
    res["D7_Shrink_1.65_Tau35"]    = run_damped_variant("D7_Shrink_1.65_Tau35",    1.61, fisher_tau=0.35, min_rq=5, max_rq=12, step_q=1, u8_scales=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("scout_v14d_alt_trellis", "L40S", dt)
    out = {"sq_grid": sq_grid, "results": res, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "scout_v14d_alt_trellis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE] v14d Alt-Pair Trellis Scout in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_alt_trellis_scout.remote()
    print(json.dumps(res, indent=2))
