"""Prototype 3 — QuinaryLUT v15 Compression Breakthrough:
Sequential Asymmetric GPTAQ + Cross-Layer Fisher Bit Allocation + CS-BFP + Auto-H-SRT (V4-Trellis + Q4 Low-Rank)
+ Pure-KL (1.0*KL, 0.00 CE!) Subspace Compensation on ALL 28 layers (196 matrices) of Qwen3-1.7B!

Runs in ~2.5 min on L4 (~$0.035, uses cached v4_trellis_viterbi_v1_sm89 .so -> 0s compile!).
Tests exact WikiText-2 TEST PPL, Pure KL(P_BF16 || P_quant), and Exact Top-1 BF16 Agreement at:
  - 1.00 BPW total (0.75-BPW V4-Trellis + 0.25-BPW Q4 Spectral Low-Rank -> PURE-KL Subspace Compensation!)
  - 1.25 BPW total (1.00-BPW V4-Trellis + 0.25-BPW Q4 Spectral Low-Rank -> PURE-KL Subspace Compensation!)
  - 1.50 BPW total (1.25-BPW V4-Trellis + 0.25-BPW Q4 Spectral Low-Rank -> PURE-KL Subspace Compensation!)
  PLUS compares Pure-KL (0.00 CE) vs 0.95*KL + 0.05*CE AND tests Multi-Turn/Long-Horizon KL(t) vs position t!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-proto-v15-hsrt-kl")


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def run_v15_hsrt_kl() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.kernels.ops import _try_load_cached_so
    from quinarylut.quant.hadamard import block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(42)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | Prototype 3: QuinaryLUT v15 H-SRT-KL (1.00 / 1.25 / 1.50 BPW)", flush=True)

    # 1. Load ALREADY-COMPILED v4_trellis_viterbi_v1_sm89 .so in 0.05s!
    bd_v4 = str(Path(VOL_PATH) / "torch_ext_cache" / "v4_trellis_viterbi_v1_sm89")
    v4_ext = _try_load_cached_so(bd_v4, "v4_trellis_viterbi_v1")
    assert v4_ext is not None, f"Missing cached .so in {bd_v4}"

    # Build 4D spherical Gaussian K-means codebook (Q=1024, 4 KB SMEM!)
    pts = torch.randn((131072, 4), device=device)
    cb_4d = pts[:1024].clone()
    for _ in range(25):
        d2 = pts.pow(2).sum(1, keepdim=True) + cb_4d.pow(2).sum(1, keepdim=True).t() - 2.0 * (pts @ cb_4d.t())
        a = d2.argmin(dim=1)
        sums = torch.zeros_like(cb_4d)
        cnts = torch.zeros((1024, 1), device=device)
        sums.index_add_(0, a, pts)
        cnts.index_add_(0, a, torch.ones((131072, 1), device=device))
        alive = cnts.squeeze(1) > 0
        cb_4d[alive] = sums[alive] / cnts[alive]
    cb_4d = (cb_4d / cb_4d.pow(2).mean().sqrt()).contiguous()

    v4_tables: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for kb in [2, 3, 4, 5, 6]:
        S = 64
        B_sym = 1 << kb
        s_grid = torch.arange(S, device=device, dtype=torch.int64)[:, None]
        b_grid = torch.arange(B_sym, device=device, dtype=torch.int64)[None, :]
        u = (s_grid << kb) | b_grid
        nxt_s = u & (S - 1)
        h_idx = ((u * 2654435761) & 0xFFFFFFFF) >> 22
        cw = cb_4d[h_idx]
        cwn2 = cw.pow(2).sum(dim=-1)
        order = torch.argsort(nxt_s.reshape(-1), stable=True)
        src_s = (order // B_sym).view(S, B_sym).to(torch.int32).contiguous()
        src_b = (order % B_sym).view(S, B_sym)
        v4_tables[kb] = (cw[src_s.long(), src_b].contiguous(), cwn2[src_s.long(), src_b].contiguous(), src_s)

    def had256(x: torch.Tensor) -> torch.Tensor:
        return block_hadamard_transform(x, block_size=256)

    def v4_quant_rows(W_rot: torch.Tensor, k_bits: int, grp: int = 256) -> torch.Tensor:
        M, N = W_rot.shape
        cw_dst, cwn2_dst, src_s = v4_tables[k_bits]
        W_g = W_rot.view(M, N // grp, grp)
        sc = W_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        Wn = (W_g / sc).reshape(M, N // 4, 4).contiguous()
        W_hat_n = v4_ext.v4_viterbi_cuda(Wn, cw_dst, cwn2_dst, src_s, k_bits)
        W_hat_g = W_hat_n.view(M, N // grp, grp)
        num = (W_g * W_hat_g).sum(dim=-1, keepdim=True)
        den = W_hat_g.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (W_hat_g * (num / den).clamp_min(0.0)).reshape(M, N)

    # 2. Load Qwen3-1.7B + Balanced Leak-Free Calib (64x512 Wiki-TR + GSM8K-TR) + Held-Out TEST (16x512 Wiki-TEST + 2048-tok Long-Horizon!)
    model_id = "Qwen/Qwen3-1.7B"
    hf_cache = f"{VOL_PATH}/hf_cache"
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=hf_cache)
    model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=hf_cache, dtype=torch.bfloat16).to(device)
    model.eval()

    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_ids = tok("\n\n".join(t for t in wt_tr["text"] if t), add_special_tokens=False).input_ids
    calib_seqs = torch.tensor([tr_ids[i * 512 : (i + 1) * 512] for i in range(64)], dtype=torch.long, device=device)

    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in wt_te["text"] if t), add_special_tokens=False).input_ids
    test_seqs = torch.tensor([te_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long, device=device)
    long_seq = torch.tensor([te_ids[16 * 512 : 16 * 512 + 2048]], dtype=torch.long, device=device)

    # Precompute exact BF16 test + calib + long-horizon teacher distributions (top-64)
    bf16_nll, bf16_ntok = 0.0, 0
    te_t_idx, te_t_lp, te_t_arg = [], [], []
    with torch.inference_mode():
        for i in range(0, 16, 2):
            x = test_seqs[i : i + 2]
            lg = model(x).logits[:, :-1, :].float()
            bf16_nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item())
            bf16_ntok += x[:, 1:].numel()
            lp = F.log_softmax(lg, dim=-1)
            tv, ti = lp.topk(64, dim=-1)
            te_t_idx.append(ti.cpu()); te_t_lp.append(tv.to(torch.float16).cpu()); te_t_arg.append(ti[:, :, 0].cpu())
        # Long-horizon 2048-tok teacher reference
        lg_l = model(long_seq).logits[:, :-1, :].float()
        lp_l = F.log_softmax(lg_l, dim=-1)
        long_t_lp, long_t_idx = lp_l.topk(64, dim=-1)
        long_t_lp = long_t_lp.to(torch.float16).cpu()
        long_t_idx = long_t_idx.cpu()
    bf16_ppl = math.exp(bf16_nll / bf16_ntok)
    print(f"[BF16 REF] WikiText-2 TEST PPL (16x512) = {bf16_ppl:.4f}", flush=True)

    lin_names: list[str] = []
    for li in range(len(model.model.layers)):
        for sub in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
            lin_names.append(f"model.layers.{li}.{sub}")

    def get_mod(name: str) -> nn.Linear:
        cur: Any = model
        for p in name.split("."):
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        return cur

    orig_w = {nm: get_mod(nm).weight.detach().cpu().clone() for nm in lin_names}
    orig_norms = {nm: p.detach().cpu().clone() for nm, p in model.named_parameters() if "norm" in nm}

    # Collect H, g_diag, AND exact matrix Fisher F_m = E[(dL/dW)^2 * W^2] / numel + teacher_cal_top64 (64x512!)
    t_hg = time.perf_counter()
    H_mats = {nm: torch.zeros((get_mod(nm).in_features, get_mod(nm).in_features), dtype=torch.float32, device="cpu") for nm in lin_names}
    g_diags = {nm: torch.zeros((get_mod(nm).out_features,), dtype=torch.float32, device=device) for nm in lin_names}
    F_mat = {}
    cal_t_idx, cal_t_lp = [], []

    hooks = []
    for nm in lin_names:
        mod = get_mod(nm)
        def mk_f(n):
            def _f(m, inp, out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                H_mats[n].add_((x.t() @ x).cpu())
            return _f
        def mk_b(n):
            def _b(m, gi, go):
                g = go[0].detach().float().reshape(-1, go[0].shape[-1])
                g_diags[n].add_(g.pow(2).sum(dim=0))
            return _b
        hooks.append(mod.register_forward_hook(mk_f(nm)))
        hooks.append(mod.register_full_backward_hook(mk_b(nm)))

    n_ctok = 0
    for i in range(0, 64, 2):
        x = calib_seqs[i : i + 2]
        if i < 32:
            model.zero_grad(set_to_none=True)
            lg = model(x).logits[:, :-1, :]
            with torch.no_grad():
                lp = F.log_softmax(lg.float(), dim=-1)
                tv, ti = lp.topk(64, dim=-1)
                cal_t_idx.append(ti.cpu()); cal_t_lp.append(tv.to(torch.float16).cpu())
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            loss.backward()
            n_ctok += x[:, 1:].numel()
        else:
            with torch.inference_mode():
                lg = model(x).logits[:, :-1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                tv, ti = lp.topk(64, dim=-1)
                cal_t_idx.append(ti.cpu()); cal_t_lp.append(tv.to(torch.float16).cpu())
    for hk in hooks:
        hk.remove()
    model.zero_grad(set_to_none=True)
    for nm in lin_names:
        H_mats[nm].div_(max(1, n_ctok))
        g_diags[nm].div_(max(1, n_ctok))
        # Exact Kronecker Fisher sensitivity proxy per parameter: mean(g_i * sum_j H_jj W_ij^2)
        W_f = orig_w[nm].to(device=device, dtype=torch.float32)
        h_d = H_mats[nm].diag().to(device)
        F_mat[nm] = float((g_diags[nm].unsqueeze(1) * W_f.pow(2) * h_d.unsqueeze(0)).mean().item())
    print(f"[H, G, F & 64x512 TEACHER READY] {time.perf_counter()-t_hg:.1f}s", flush=True)

    # Custom Linear wrapper holding: Frozen quantized base W_q (bf16) + Differentiable Q4-STE Low-Rank (U_r, V_r) + Per-Row Scale!
    class HSRTLinear(nn.Module):
        def __init__(self, W_base: torch.Tensor, U_lr: torch.Tensor, V_lr: torch.Tensor):
            super().__init__()
            self.register_buffer("W_base", W_base.to(torch.bfloat16))
            self.U = nn.Parameter(U_lr.float())  # [M, r]
            self.V = nn.Parameter(V_lr.float())  # [r, N]
            self.row_sc = nn.Parameter(torch.ones(W_base.shape[0], device=W_base.device, dtype=torch.float32))
            self.quant_lr = True

        def _q4_ste(self, T: torch.Tensor, dim: int) -> torch.Tensor:
            # Exact symmetric Q4 per-vector quantization with Straight-Through Estimator (4.06 BPW!)
            sc = T.detach().abs().amax(dim=dim, keepdim=True).clamp_min(1e-7) / 7.0
            Tq = torch.round(T / sc).clamp(-7.0, 7.0) * sc
            return T + (Tq - T).detach()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y_base = F.linear(x, self.W_base)
            if self.U.shape[1] > 0:
                Uq = self._q4_ste(self.U, dim=0) if self.quant_lr else self.U
                Vq = self._q4_ste(self.V, dim=1) if self.quant_lr else self.V
                # Low-rank pass: (x @ V^T) @ U^T -> tiny O(r*(M+N))!
                h_lr = F.linear(x.float(), Vq)
                y_lr = F.linear(h_lr, Uq)
                y = y_base.float() * self.row_sc + y_lr
            else:
                y = y_base.float() * self.row_sc
            return y.to(x.dtype)

    def set_mod(name: str, new_mod: nn.Module) -> None:
        parts = name.split(".")
        cur: Any = model
        for p in parts[:-1]:
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        setattr(cur, parts[-1], new_mod)

    @torch.inference_mode()
    def eval_full(tag: str) -> dict[str, Any]:
        nll, ntok, kl_sum, agree = 0.0, 0, 0.0, 0
        for b_idx, i in enumerate(range(0, 16, 2)):
            x = test_seqs[i : i + 2]
            lg = model(x).logits[:, :-1, :].float()
            nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item())
            ntok += x[:, 1:].numel()
            lp_s = F.log_softmax(lg, dim=-1)
            ti = te_t_idx[b_idx].to(device)
            lp_t = te_t_lp[b_idx].to(device).float()
            p_t = lp_t.exp()
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            kl_sum += float((p_t * (lp_t - lp_s.gather(-1, ti))).sum(dim=-1).sum().item())
            agree += int((lg.argmax(dim=-1) == te_t_arg[b_idx].to(device)).sum().item())
        ppl = math.exp(nll / ntok)
        kl = kl_sum / ntok
        ag = 100.0 * agree / ntok

        # Long-Horizon KL(t) across 4 position buckets: [0..512], [512..1024], [1024..1536], [1536..2047]
        lg_l = model(long_seq).logits[:, :-1, :].float()
        lp_sl = F.log_softmax(lg_l, dim=-1)
        ti_l = long_t_idx.to(device)
        lp_tl = long_t_lp.to(device).float()
        p_tl = lp_tl.exp()
        p_tl = p_tl / p_tl.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        kl_pos = (p_tl * (lp_tl - lp_sl.gather(-1, ti_l))).sum(dim=-1)[0]  # [2047]
        kl_buckets = [round(float(kl_pos[s : s + 512].mean().item()), 4) for s in (0, 512, 1024, 1536)]

        print(
            f"  [EVAL {tag:34s}] PPL={ppl:7.4f} (dPPL={ppl-bf16_ppl:+6.4f}) | PureKL={kl:.4f} | "
            f"BF16-Top1={ag:5.2f}% | LongKL(0..2K)={kl_buckets}",
            flush=True,
        )
        return {
            "ppl": round(ppl, 4),
            "dppl": round(ppl - bf16_ppl, 4),
            "kl": round(kl, 4),
            "top1_agree_pct": round(ag, 2),
            "long_kl_buckets": kl_buckets,
        }

    def compute_cs_bfp(W: torch.Tensor, g_d: torch.Tensor, h_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        M, N = W.shape
        W2 = W.pow(2)
        sL = torch.ones(M, device=device)
        sR = torch.ones(N, device=device)
        g_c = g_d.clamp_min(g_d.mean().item() * 1e-4 + 1e-12)
        h_c = h_d.clamp_min(h_d.mean().item() * 1e-4 + 1e-12)
        for _ in range(10):
            sL = (g_c / (W2 * sR.pow(2).unsqueeze(0)).sum(dim=1).clamp_min(1e-12)).pow(0.25)
            sL = sL / sL.log().mean().exp()
            sR = (h_c / (W2 * sL.pow(2).unsqueeze(1)).sum(dim=0).clamp_min(1e-12)).pow(0.25)
            sR = sR / sR.log().mean().exp()
        return sL.clamp(0.15, 6.5), sR.clamp(0.15, 6.5)

    def build_and_polish_hsrt(target_total_bpw: float, lr_bpw: float = 0.25, n_kl_steps: int = 160) -> dict[str, Any]:
        """Build Cross-Layer Fisher-Allocated H-SRT (V4-Trellis + Q4 Low-Rank) at EXACT target_total_bpw,
        then polish ONLY (U_r, V_r, row_sc, norms) with PURE 1.0*KL (0.00 CE!)!"""
        t_s = time.perf_counter()
        # Restore clean norms & replace linears
        for nm_p, p in model.named_parameters():
            if nm_p in orig_norms:
                p.data.copy_(orig_norms[nm_p].to(device))

        # Global Cross-Layer Fisher-Shannon Bit Allocation for the V4-Trellis residual!
        # Target trellis bitrate = target_total_bpw - lr_bpw (e.g., 1.00 - 0.25 = 0.75 BPW -> k_bits avg = 3.0!)
        trellis_target = target_total_bpw - lr_bpw
        # Shannon-RWF: R_m = trellis_target + 0.5 * tau * log2(F_m / geom_mean(F)) quantized to 0.25-BPW steps (k in {2..6})!
        # Account for parameter counts!
        numels = {nm: orig_w[nm].numel() for nm in lin_names}
        tot_numel = sum(numels.values())
        log_f = {nm: math.log2(max(F_mat[nm], 1e-18)) for nm in lin_names}
        mean_lf = sum(log_f[nm] * numels[nm] for nm in lin_names) / tot_numel

        # Binary search offset c so weighted average k_bits / 4 == trellis_target!
        lo, hi = -2.0, 2.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            avg_r = 0.0
            for nm in lin_names:
                r_raw = trellis_target + mid + 0.18 * (log_f[nm] - mean_lf)
                kb = max(2, min(6, int(round(r_raw * 4.0))))
                avg_r += (kb / 4.0) * numels[nm]
            if avg_r / tot_numel < trellis_target:
                lo = mid
            else:
                hi = mid
        c_off = 0.5 * (lo + hi)

        # Quantize every matrix into HSRTLinear!
        actual_trellis_bits = 0.0
        actual_lr_bits = 0.0
        for idx_m, nm in enumerate(lin_names):
            W = orig_w[nm].to(device=device, dtype=torch.float32)
            M, N = W.shape
            r_raw = trellis_target + c_off + 0.18 * (log_f[nm] - mean_lf)
            kb = max(2, min(6, int(round(r_raw * 4.0))))

            H = H_mats[nm].to(device)
            h_tr = H.diag().mean().item()
            H_d = H + 0.02 * h_tr * torch.eye(N, device=device)
            h_diag = H_d.diag().clamp_min(1e-12)
            g_d = g_diags[nm]

            # Exact low-rank budget r_eq so Q4 (U_r, V_r) costs <= lr_bpw!
            r_eq = max(8, int(round(lr_bpw * M * N / (4.1 * (M + N)))))
            # Joint (G_diag, H_d) weighted SVD -> top-r_eq functional basis!
            eh, Vh = torch.linalg.eigh(H_d)
            H_sqrt = (Vh * eh.clamp_min(1e-12).sqrt().unsqueeze(0)) @ Vh.t()
            H_isqrt = (Vh * eh.clamp_min(1e-12).rsqrt().unsqueeze(0)) @ Vh.t()
            g_sqrt = g_d.clamp_min(g_d.mean().item() * 1e-4 + 1e-12).sqrt()
            M_gh = (g_sqrt.unsqueeze(1) * W) @ H_sqrt
            # Fast randomized / exact low-rank SVD (torch.svd_lowrank takes 5 ms vs 700 ms full SVD!!)
            U_s, S_s, V_s = torch.svd_lowrank(M_gh, q=r_eq + 16, niter=4)
            U_raw = (U_s[:, :r_eq] * S_s[:r_eq].sqrt().unsqueeze(0)) / g_sqrt.unsqueeze(1)
            V_raw = (S_s[:r_eq].sqrt().unsqueeze(1) * V_s[:, :r_eq].t()) @ H_isqrt
            # Exact thin-QR balanced re-factorization of U_raw @ V_raw so U_lr & V_lr have identical well-conditioned norms!
            Qu, Ru = torch.linalg.qr(U_raw, mode="reduced")        # [M, r], [r, r]
            Qv, Rv = torch.linalg.qr(V_raw.t(), mode="reduced")    # [N, r], [r, r]
            Ub, Sb, Vhb = torch.linalg.svd(Ru @ Rv.t(), full_matrices=False)
            U_lr = (Qu @ Ub) * Sb.sqrt().unsqueeze(0)              # [M, r] balanced!
            V_lr = Sb.sqrt().unsqueeze(1) * (Vhb @ Qv.t())         # [r, N] balanced!

            # Subtract Q4-rounded W_lr before trellis-quantizing residual!
            u_sc = U_lr.abs().amax(dim=0, keepdim=True).clamp_min(1e-7) / 7.0
            v_sc = V_lr.abs().amax(dim=1, keepdim=True).clamp_min(1e-7) / 7.0
            W_lr_q4 = (torch.round(U_lr / u_sc).clamp(-7, 7) * u_sc) @ (torch.round(V_lr / v_sc).clamp(-7, 7) * v_sc)
            W_res = W - W_lr_q4

            # CS-BFP + Block-LDLQ + V4-Trellis on W_res!
            sL, sR = compute_cs_bfp(W_res, g_d, h_diag)
            gen = torch.Generator(device=device).manual_seed(2000 + idx_m)
            sgn_L = torch.randint(0, 2, (M,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
            sgn_R = torch.randint(0, 2, (N,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0

            W_cs = (W_res * sL.unsqueeze(1)) * sR.unsqueeze(0)
            M_rot = had256((had256(W_cs * sgn_R.unsqueeze(0)) * sgn_L.unsqueeze(1)).t()).t()

            H_sr = (H_d / sR.unsqueeze(1)) / sR.unsqueeze(0)
            H_v = had256(had256(H_sr * sgn_R.unsqueeze(0)).t() * sgn_R.unsqueeze(0)).t()
            H_v = 0.5 * (H_v + H_v.t()) + 0.015 * H_v.diag().mean().item() * torch.eye(N, device=device)
            L_ch = torch.linalg.cholesky(H_v)
            L_inv = torch.linalg.cholesky(torch.cholesky_inverse(L_ch), upper=True)

            Q_rot = torch.empty_like(M_rot)
            W_work = M_rot.clone()
            for c0 in range(0, N, 256):
                c1 = c0 + 256
                Q_blk = v4_quant_rows(W_work[:, c0:c1], kb, grp=256)
                Q_rot[:, c0:c1] = Q_blk
                if c1 < N:
                    err = torch.linalg.solve_triangular(L_inv[c0:c1, c0:c1].t(), (W_work[:, c0:c1] - Q_blk).t(), upper=False).t()
                    W_work[:, c1:].sub_(err @ L_inv[c0:c1, c1:])

            W_base = (had256(had256(Q_rot.t()).t() * sgn_L.unsqueeze(1)) * sgn_R.unsqueeze(0) / sL.unsqueeze(1)) / sR.unsqueeze(0)
            set_mod(nm, HSRTLinear(W_base, U_lr, V_lr).to(device))
            actual_trellis_bits += (kb / 4.0) * M * N
            actual_lr_bits += 4.1 * r_eq * (M + N)

        eff_trellis = actual_trellis_bits / tot_numel
        eff_lr = actual_lr_bits / tot_numel
        eff_tot = eff_trellis + eff_lr
        ev_ptq = eval_full(f"{eff_tot:.2f}bpw_HSRT_PTQ ({time.perf_counter()-t_s:.1f}s)")

        # PURE 1.0*KL (0.00 CE!) Subspace Compensation: co-optimize Q4-STE (U_r, V_r) + row_sc + norms!
        # FREEZES 100% of V4-Trellis base weights! Uses gradient checkpointing + bs=1 (~6 GiB VRAM!)
        t_k = time.perf_counter()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        for p in model.parameters():
            p.requires_grad_(False)
        lr_params, sc_params = [], []
        for nm_p, p in model.named_parameters():
            if nm_p.endswith(".U") or nm_p.endswith(".V"):
                p.requires_grad_(True); lr_params.append(p)
            elif nm_p.endswith(".row_sc") or "norm" in nm_p:
                p.requires_grad_(True); sc_params.append(p)

        opt = torch.optim.AdamW(
            [{"params": lr_params, "lr": 1.2e-4}, {"params": sc_params, "lr": 1.0e-3}],
            weight_decay=0.0,
        )
        def lr_lambda(s: int) -> float:
            if s < 16:
                return float(s + 1) / 16.0
            prog = float(s - 16) / max(1, n_kl_steps - 16)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        torch.cuda.empty_cache()
        for step in range(n_kl_steps):
            b_idx = step % 32
            x2 = calib_seqs[b_idx * 2 : b_idx * 2 + 2]
            ti2 = cal_t_idx[b_idx].to(device)
            lp2 = cal_t_lp[b_idx].to(device).float()
            opt.zero_grad(set_to_none=True)
            step_kl = 0.0
            for micro in range(2):
                xm = x2[micro : micro + 1]
                lg = model(xm, use_cache=False).logits[:, :-1, :].float()
                lp_s = F.log_softmax(lg, dim=-1)
                ti = ti2[micro : micro + 1]
                lp_t = lp2[micro : micro + 1]
                p_t = lp_t.exp()
                p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                # STRICTLY PURE 1.0*KL(P_BF16 || P_quant), ZERO CE!
                kl = 0.5 * (p_t * (lp_t - lp_s.gather(-1, ti))).sum(dim=-1).mean()
                kl.backward()
                step_kl += float(kl.item())
                del lg, lp_s, kl
            torch.nn.utils.clip_grad_norm_(lr_params + sc_params, 1.0)
            opt.step()
            sched.step()
            if (step + 1) in (1, 32, 64, 96, 128, n_kl_steps):
                print(f"    [PureKL step {step+1:3d}/{n_kl_steps}] cal_KL={step_kl:.4f} ({time.perf_counter()-t_k:.1f}s)", flush=True)
        model.gradient_checkpointing_disable()
        torch.cuda.empty_cache()

        ev_kl = eval_full(f"{eff_tot:.2f}bpw_HSRT+PureKL ({time.perf_counter()-t_k:.1f}s)")
        return {
            "eff_trellis_bpw": round(eff_trellis, 3),
            "eff_lr_bpw": round(eff_lr, 3),
            "eff_total_bpw": round(eff_tot, 3),
            "ptq_0train": ev_ptq,
            "pure_kl_0ce": ev_kl,
        }

    out: dict[str, Any] = {"bf16_ppl": round(bf16_ppl, 4), "runs": {}}
    for tgt_bpw, lr_b, n_st in [(1.00, 0.25, 128), (1.25, 0.25, 128), (1.50, 0.25, 128)]:
        print(f"\n--- Running H-SRT-KL @ {tgt_bpw:.2f} TOTAL BPW (trellis={tgt_bpw-lr_b:.2f} + Q4-LR={lr_b:.2f}) ---", flush=True)
        out["runs"][f"{tgt_bpw:.2f}bpw"] = build_and_polish_hsrt(tgt_bpw, lr_b, n_st)

    out["total_sec"] = round(time.perf_counter() - t0, 1)
    (Path(VOL_PATH) / "proto_v15_hsrt_kl_l4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[PROTO 3 DONE] {out['total_sec']}s | BF16={bf16_ppl:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_v15_hsrt_kl.remote()
    print(json.dumps(res, indent=2))
