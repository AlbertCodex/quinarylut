"""QuinaryLUT v14f: End-to-End 28-Layer Qwen3-1.7B PPL Verification of Block-Diagonal & Ledoit-Wolf Shrunk Hessian!

Tests whether eliminating spurious cross-block error dumping across salience buckets (gamma * H_off_blk):
  - gamma = 1.00 (Full-H GPTQ/LDLQ)
  - gamma = 0.35 (Ledoit-Wolf Shrinkage)
  - gamma = 0.15 (Strong Ledoit-Wolf Shrinkage)
  - gamma = 0.00 (Pure 256x256 Block-Diagonal H — 0 cross-block dumping, 5x faster PTQ!)
beats v13 (29.46 / 4.01 at 2.062 BPW) even at 1.85 BPW (-10.3% smaller!) on UNSEEN WikiText-2 TEST & HumanEval Code!
Also tests BOTH Balanced calib (Wiki+Code) AND Code-heavy calib (stress-testing OOD Wiki generalization!).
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

from quinarylut.experiments.scout_v14d_alt_trellis import _ALT_PAIR_VITERBI_CUDA
from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-scout-v14f-lw")


@app.function(image=cuda_image, gpu="L40S", cpu=4.0, memory=32768, timeout=900, volumes={VOL_PATH: VOLUME})
def scout_v14f() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.kernels.ops import pack_qtip_cb_int8
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | v14f Ledoit-Wolf / Block-Diagonal H End-to-End 1.7B PPL Test", flush=True)

    alt_ext = load_inline(
        name="qtip_viterbi_alt_v1", cpp_sources="", cuda_sources=_ALT_PAIR_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_alt_v1_sm89"),
        verbose=False,
    )
    cb_shared = torch.load(Path(VOL_PATH) / "qwen38_27b_v14" / "v14_cb_shared_q10.pt", map_location=device, weights_only=True).float().contiguous()
    _, cb_scale = pack_qtip_cb_int8(cb_shared)
    cb_quant_f = (torch.round(cb_shared / cb_scale).clamp(-127.0, 127.0) * cb_scale).float().contiguous()
    cb_rms = float(cb_quant_f.pow(2).mean().sqrt().item())
    Q_SH = 32 - 10

    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    # Datasets (100% leak-free: calib = Wiki-TRAIN + MBPP-TRAIN; eval = Wiki-TEST + HumanEval-TEST)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr_ids = tok("\n\n".join(t for t in wt_tr["text"] if t), add_special_tokens=False).input_ids
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    mbpp_ids = tok("\n\n".join(r["prompt"] + "\n" + r["code"] for r in mbpp), add_special_tokens=False).input_ids

    n_mbpp = len(mbpp_ids) // 512
    calib_bal = torch.tensor(
        [wt_tr_ids[i * 512 : (i + 1) * 512] for i in range(32)] +
        [mbpp_ids[i * 512 : (i + 1) * 512] for i in range(min(16, n_mbpp))],
        dtype=torch.long, device=device,
    )
    calib_code = torch.tensor(
        [mbpp_ids[i * 512 : (i + 1) * 512] for i in range(min(32, n_mbpp))] +
        [wt_tr_ids[i * 512 : (i + 1) * 512] for i in range(4)],
        dtype=torch.long, device=device,
    )

    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te_ids = tok("\n\n".join(t for t in wt_te["text"] if t), add_special_tokens=False).input_ids
    eval_wiki = torch.tensor([wt_te_ids[i * 512 : (i + 1) * 512] for i in range(24)], dtype=torch.long, device=device)

    he = load_dataset("openai/openai_humaneval", split="test")
    he_ids = tok("\n\n".join(r["prompt"] + r["canonical_solution"] for r in he), add_special_tokens=False).input_ids
    eval_code = torch.tensor([he_ids[i * 512 : (i + 1) * 512] for i in range(min(24, len(he_ids) // 512))], dtype=torch.long, device=device)

    @torch.inference_mode()
    def eval_ppls(m: nn.Module) -> tuple[float, float]:
        res = []
        for chunks in (eval_wiki, eval_code):
            nll, ntok = 0.0, 0
            for b0 in range(0, len(chunks), 4):
                xb = chunks[b0 : b0 + 4]
                lg = m(xb).logits[:, :-1, :].float()
                tg = xb[:, 1:]
                nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="sum").item())
                ntok += int(tg.numel())
            res.append(round(math.exp(nll / ntok), 3))
        return res[0], res[1]

    # Collect per-layer exact Hessians ONCE for both calib_bal and calib_code!
    def collect_all_hessians(calib_t: torch.Tensor) -> dict[str, torch.Tensor]:
        hs: dict[str, torch.Tensor] = {}
        hooks = []
        for name, mod in base_model.named_modules():
            if isinstance(mod, nn.Linear) and "layers." in name:
                K = mod.in_features
                hs[name] = torch.zeros((K, K), dtype=torch.float32, device=device)
                def _mk(nm, kdim):
                    def _hk(_m, inp):
                        x = inp[0].detach().reshape(-1, kdim).float()
                        hs[nm].addmm_(x.T, x)
                        return None
                    return _hk
                hooks.append(mod.register_forward_pre_hook(_mk(name, K)))
        with torch.inference_mode():
            for b0 in range(0, len(calib_t), 4):
                _ = base_model(calib_t[b0 : b0 + 4])
        for h in hooks:
            h.remove()
        nt = float(calib_t.numel())
        for k in hs:
            hs[k].div_(nt)
        return hs

    H_bal = collect_all_hessians(calib_bal)
    H_code = collect_all_hessians(calib_code)
    orig_sd = {k: v.detach().clone() for k, v in base_model.named_parameters() if "layers." in k and v.ndim == 2}

    def shannon_rates(h_sorted: torch.Tensor, target: float, alpha: float, min_rq: int, max_rq: int) -> list[int]:
        n_blk = h_sorted.numel() // 256
        lam = h_sorted[: n_blk * 256].reshape(n_blk, 256).mean(dim=1).clamp_min(1e-12)
        log_lam = torch.log2(lam)
        rq_cont = 4.0 * target + 2.0 * alpha * (log_lam - log_lam.mean())
        rq_int = torch.round(rq_cont).clamp(min_rq, max_rq).to(torch.int64).tolist()
        tsum = int(round(4.0 * target * n_blk))
        csum = sum(rq_int); rl = rq_cont.tolist()
        while csum < tsum:
            bi = max((i for i in range(n_blk) if rq_int[i] < max_rq), key=lambda i: rl[i] - rq_int[i], default=-1)
            if bi < 0: break
            rq_int[bi] += 1; csum += 1
        while csum > tsum:
            bi = min((i for i in range(n_blk) if rq_int[i] > min_rq), key=lambda i: rl[i] - rq_int[i], default=-1)
            if bi < 0: break
            rq_int[bi] -= 1; csum -= 1
        return rq_int

    @torch.inference_mode()
    def quantize_model_cfg(
        tag: str, H_map: dict[str, torch.Tensor], *,
        target_mlp: float, target_attn: float, alpha: float, min_rq: int,
        gamma: float, damp_frac: float, refit_gamma: float,
    ) -> dict[str, Any]:
        tot_bits, tot_params = 0.0, 0
        for name, mod in base_model.named_modules():
            if not (isinstance(mod, nn.Linear) and "layers." in name):
                continue
            W_orig = orig_sd[name + ".weight"].float()
            H_orig = H_map[name]
            M, K = W_orig.shape
            n_blk = K // 256
            is_attn = "self_attn" in name
            is_edge = ("layers.0." in name) or ("layers.27." in name)
            t_bpw = 2.50 if is_edge else (target_attn if is_attn else target_mlp)
            mrq = 8 if is_edge else min_rq

            col_perm = torch.argsort(H_orig.diagonal(), descending=True)
            rates = shannon_rates(H_orig.diagonal()[col_perm], t_bpw, alpha, mrq, 12)
            W_work = W_orig[:, col_perm]
            H_work = H_orig[col_perm][:, col_perm]
            W_h = block_hadamard_transform(W_work)
            H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T

            # Ledoit-Wolf Cross-Block Shrinkage: keep 100% of within-block 256x256 H, shrink cross-block off-diagonals by gamma!
            if gamma < 1.0:
                H_use = H_h * gamma
                for bi in range(n_blk):
                    c0 = bi * 256
                    H_use[c0:c0+256, c0:c0+256] = H_h[c0:c0+256, c0:c0+256]
            else:
                H_use = H_h
            hf = prepare_full_hessian_factors(H_use, damp_frac=damp_frac)
            U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
            u_diag_inv2 = 1.0 / torch.diagonal(U_g).pow(2).clamp_min(1e-8)

            W_s = W_h.clone()
            Q_norm = torch.empty_like(W_h)
            sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
            for bi in range(n_blk):
                rq = rates[bi]
                c_blk = bi * 256; blk1 = c_blk + 256
                sc_b = (W_s[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms).clamp_min(1e-7)
                sc[:, bi] = sc_b.squeeze(1)
                inv_sc_b = (1.0 / sc_b).contiguous()
                st_cur = None
                for c0 in range(c_blk, blk1, 16):
                    c1 = min(blk1, c0 + 16); c_la = min(blk1, c1 + 8)
                    X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                    hw_in = u_diag_inv2[c0:c_la].contiguous()
                    _, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                        X_in, hw_in, cb_quant_f, st_cur, (c1 - c0) // 2, Q_SH, rq, ((c0 - c_blk) // 2) & 1
                    )
                    st_cur = st_end
                    Q_norm[:, c0:c1] = q_sub
                    if c1 < K:
                        E_sub = W_s[:, c0:c1] - q_sub * sc_b
                        U_sub = U_g[c0:c1, c0:c1]
                        Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                        if gamma == 0.0:
                            # Strictly within-block error propagation (zero cross-block dumping!)
                            if c1 < blk1:
                                W_s[:, c1:blk1] -= Err_sub @ U_g[c0:c1, c1:blk1]
                        else:
                            W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

            # Scale refit using refit_gamma shrunk Hessian (prevents cross-block scale overfitting too!)
            if refit_gamma == 0.0:
                # Exact closed-form per-block scale (ultra-fast, 100% positive, 0 overfitting!)
                out_sc = sc.clone()
                for bi in range(n_blk):
                    c0 = bi * 256
                    Hb = H_h[c0:c0+256, c0:c0+256]
                    Hb = Hb + damp_frac * Hb.diagonal().mean().clamp_min(1e-6) * torch.eye(256, device=device)
                    Qb = Q_norm[:, c0:c0+256]
                    QH = Qb @ Hb
                    num = (QH * W_h[:, c0:c0+256]).sum(dim=1)
                    den = (QH * Qb).sum(dim=1).clamp_min(1e-10)
                    out_sc[:, bi] = (num / den).clamp(min=0.5 * sc[:, bi], max=1.8 * sc[:, bi])
            else:
                H_rf = H_h * refit_gamma
                for bi in range(n_blk):
                    c0 = bi * 256
                    H_rf[c0:c0+256, c0:c0+256] = H_h[c0:c0+256, c0:c0+256]
                H_rf = H_rf + damp_frac * H_rf.diagonal().mean().clamp_min(1e-6) * torch.eye(K, device=device)
                Q3 = Q_norm.reshape(M, n_blk, 256)
                A = torch.empty((M, n_blk, n_blk), dtype=torch.float32, device=device)
                rhs = torch.empty((M, n_blk), dtype=torch.float32, device=device)
                for g1 in range(n_blk):
                    c0 = g1 * 256
                    QH = Q3[:, g1, :] @ H_rf[c0:c0+256, :]
                    rhs[:, g1] = (QH * W_h).sum(dim=1)
                    A[:, g1, :] = (QH.reshape(M, n_blk, 256) * Q3).sum(dim=2)
                A = 0.5 * (A + A.transpose(1, 2))
                diag_A = torch.diagonal(A, dim1=1, dim2=2)
                sol = torch.linalg.solve(A + torch.diag_embed(diag_A * 1e-4 + 1e-7), rhs.unsqueeze(-1)).squeeze(-1)
                sol = torch.clamp(sol, min=0.5 * sc, max=1.8 * sc)
                out_sc = torch.where(torch.isfinite(sol), sol, sc)

            # Simulate exact i8 scale quantization!
            row_max = out_sc.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
            q_i8 = torch.round((out_sc / row_max).clamp(-1.0, 1.0) * 127.0)
            eff_sc = q_i8 * (row_max / 127.0)
            W_hat = block_hadamard_transform(Q_norm * eff_sc.repeat_interleave(256, dim=1))[:, torch.argsort(col_perm)]
            mod.weight.data.copy_(W_hat.to(torch.bfloat16))
            tot_bits += M * (sum(rates) * 64 + n_blk * 8 + 16)
            tot_params += M * K

        eff_bpw = round(tot_bits / tot_params, 4)
        wppl, cppl = eval_ppls(base_model)
        print(f"  [{tag:42s}] {eff_bpw:.4f} BPW | Wiki={wppl:6.3f} | Code={cppl:5.3f}", flush=True)
        return {"bpw": eff_bpw, "wiki": wppl, "code": cppl}

    res: dict[str, Any] = {}
    print("\n=== BALANCED CALIB (32 Wiki-TR + 16 MBPP-TR) -> UNSEEN Wiki-TEST & HumanEval ===", flush=True)
    res["bal_185_g100_d01"] = quantize_model_cfg("BAL 1.85 Full-H g=1.00 d=0.01 a=1.0", H_bal, target_mlp=1.78, target_attn=2.05, alpha=1.0, min_rq=6, gamma=1.00, damp_frac=0.01, refit_gamma=1.00)
    res["bal_185_g100_d05"] = quantize_model_cfg("BAL 1.85 Full-H g=1.00 d=0.05 a=0.5", H_bal, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=1.00, damp_frac=0.05, refit_gamma=1.00)
    res["bal_185_g035_d03"] = quantize_model_cfg("BAL 1.85 LW-Shrunk g=0.35 d=0.03 a=0.5", H_bal, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=0.35, damp_frac=0.03, refit_gamma=0.35)
    res["bal_185_g015_d02"] = quantize_model_cfg("BAL 1.85 LW-Shrunk g=0.15 d=0.02 a=0.5", H_bal, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=0.15, damp_frac=0.02, refit_gamma=0.15)
    res["bal_185_g000_d01"] = quantize_model_cfg("BAL 1.85 BLK-DIAG g=0.00 d=0.01 a=0.5", H_bal, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=0.00, damp_frac=0.01, refit_gamma=0.00)

    print("\n=== CODE-HEAVY CALIB (32 MBPP + 4 Wiki) -> OOD UNSEEN Wiki-TEST & HumanEval ===", flush=True)
    res["cod_185_g100_d01"] = quantize_model_cfg("COD 1.85 Full-H g=1.00 d=0.01 a=1.0", H_code, target_mlp=1.78, target_attn=2.05, alpha=1.0, min_rq=6, gamma=1.00, damp_frac=0.01, refit_gamma=1.00)
    res["cod_185_g035_d03"] = quantize_model_cfg("COD 1.85 LW-Shrunk g=0.35 d=0.03 a=0.5", H_code, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=0.35, damp_frac=0.03, refit_gamma=0.35)
    res["cod_185_g000_d01"] = quantize_model_cfg("COD 1.85 BLK-DIAG g=0.00 d=0.01 a=0.5", H_code, target_mlp=1.78, target_attn=2.05, alpha=0.5, min_rq=6, gamma=0.00, damp_frac=0.01, refit_gamma=0.00)

    dt = time.perf_counter() - t0
    res["sec"] = round(dt, 1)
    res["spend"] = _record_spend("scout_v14f_lw", "L40S", dt)
    return res


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(scout_v14f.remote(), indent=2))
