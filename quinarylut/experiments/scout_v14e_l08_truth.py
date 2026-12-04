"""Fast 35-second L40S ($0.02) scientific root-cause test on REAL Qwen/Qwen3.8-27B Layer 08!
Measures exact SQNR on:
  - Calibration Hessian (H_code: Coding+Math)
  - UNSEEN WikiText-2 TEST Hessian (H_wiki: true generalization!)
  - Isotropic Gaussian x (I)
Compares:
  0. Currently saved v14 layer_08.pt (diagnosed!)
  1. Fix refit (positive clamp + obj check + bounded ratio) + sc_b from W_s
  2. Stronger damp_frac=0.05 + Damped RWF (alpha=0.5)
  3. Block-Diagonal 256x256 H (ZERO cross-block error dumping from huge blocks into quiet blocks!)
  4. Unsorted (v13-style uniform 2.00 BPW QTIP) baseline for exact apples-to-apples!
  5. fp16 scales vs i8 scales!
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.experiments.scout_v14d_alt_trellis import _ALT_PAIR_VITERBI_CUDA
from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-scout-v14e-l08")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V14_DIR = f"{VOL_PATH}/qwen38_27b_v14"
CALIB_CACHE = f"{VOL_PATH}/calib_qwen38_coding_96x512.pt"


@app.function(image=cuda_image, gpu="L40S", cpu=4.0, memory=32768, timeout=600, volumes={VOL_PATH: VOLUME})
def scout_l08_truth() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from quinarylut.kernels.ops import pack_qtip_cb_int8, pack_v14_alt_matrix, v14_alt_trellis_gemv
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | L08 Root-Cause Scientific Ablation", flush=True)

    # 1. Inspect currently saved layer_08.pt scales for negative/exploding values!
    sv8 = torch.load(Path(V14_DIR) / "layer_08.pt", map_location="cpu", weights_only=False)
    for name, p in sv8["quant"].items():
        bs = p["blk_scales"].float()
        neg_frac = float((bs < 0).float().mean().item())
        zero_frac = float((bs == 0).float().mean().item())
        med_abs = float(bs.abs().median().item())
        print(
            f"[SAVED L08 {name:8s}] M={p['M']} K={p['K']} | neg_i8={neg_frac*100:.2f}% | zero_i8={zero_frac*100:.2f}% | "
            f"med_|i8|={med_abs:.1f}/127 | row_sc min/med/max={p['row_scale'].float().min():.4g}/{p['row_scale'].float().median():.4g}/{p['row_scale'].float().max():.4g}",
            flush=True,
        )

    # Load Viterbi + shared CB
    alt_ext = load_inline(
        name="qtip_viterbi_alt_v1", cpp_sources="", cuda_sources=_ALT_PAIR_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_alt_v1_sm89"),
        verbose=False,
    )
    cb_shared = torch.load(Path(V14_DIR) / "v14_cb_shared_q10.pt", map_location=device, weights_only=True).float().contiguous()
    cb_u32, cb_scale = pack_qtip_cb_int8(cb_shared)
    cb_quant_f = (torch.round(cb_shared / cb_scale).clamp(-127.0, 127.0) * cb_scale).float().contiguous()
    cb_rms = float(cb_quant_f.pow(2).mean().sqrt().item())
    Q_SH = 32 - 10

    # Collect REAL BF16 activations at L08 for BOTH calib (Code+Math) AND UNSEEN WikiText-2 TEST!
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_data["weight_map"]
    prefix_base = "model.language_model.layers." if "model.language_model.layers.0.mlp.gate_proj.weight" in wmap else "model.layers."

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out = {}
        for sh, sks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in sks:
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    calib_ids = torch.load(CALIB_CACHE, map_location="cpu", weights_only=True)[:16]  # 16x512
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
    wiki_ids = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)

    emb_key = "model.language_model.embed_tokens.weight"
    emb_w = load_keys([emb_key])[emb_key]
    H_c = F.embedding(calib_ids, emb_w).to(torch.bfloat16)
    H_w = F.embedding(wiki_ids, emb_w).to(torch.bfloat16)
    del emb_w

    rot = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    pos_1d = torch.arange(512, device=device, dtype=torch.long)
    mrope_pos = pos_1d.view(1, 1, -1).expand(3, 8, -1)
    dummy = torch.zeros((8, 512, 5120), device=device, dtype=torch.bfloat16)
    pos_emb = rot(dummy, mrope_pos)
    cmask_4d = create_causal_mask(config=text_cfg, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos_1d.unsqueeze(0).expand(8, -1))

    # Propagate through BF16 layers 0..7 to get EXACT L08 inputs!
    with torch.inference_mode():
        for li in range(8):
            pfx = f"{prefix_base}{li}."
            sd = load_keys([k for k in wmap if k.startswith(pfx)], strip=pfx)
            with torch.device("meta"):
                layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
            layer.load_state_dict(sd, strict=True, assign=True)
            layer = layer.to(device=device, dtype=torch.bfloat16).eval()
            is_fa = text_cfg.layer_types[li] == "full_attention"
            nc, nw = [], []
            for b0 in range(0, 16, 8):
                yc = layer(H_c[b0:b0+8].to(device), position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
                yw = layer(H_w[b0:b0+8].to(device), position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
                nc.append((yc[0] if isinstance(yc, tuple) else yc).cpu())
                nw.append((yw[0] if isinstance(yw, tuple) else yw).cpu())
            H_c, H_w = torch.cat(nc, dim=0), torch.cat(nw, dim=0)
            del layer, sd

    # Load BF16 L08 and collect EXACT calib & UNSEEN wiki Hessians for gate_proj (5120) and down_proj (17408)!
    pfx = f"{prefix_base}8."
    sd8 = load_keys([k for k in wmap if k.startswith(pfx)], strip=pfx)
    with torch.device("meta"):
        l8 = Qwen3_5DecoderLayer(text_cfg, layer_idx=8)
    l8.load_state_dict(sd8, strict=True, assign=True)
    l8 = l8.to(device=device, dtype=torch.bfloat16).eval()
    del sd8

    def collect_h(H_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Hm = torch.zeros((5120, 5120), dtype=torch.float32, device=device)
        Hz = torch.zeros((17408, 17408), dtype=torch.float32, device=device)
        def _hk(buf, d):
            def _f(_m, inp):
                x = inp[0].detach().reshape(-1, d).float()
                buf.addmm_(x.T, x)
                return None
            return _f
        h1 = l8.mlp.gate_proj.register_forward_pre_hook(_hk(Hm, 5120))
        h2 = l8.mlp.down_proj.register_forward_pre_hook(_hk(Hz, 17408))
        with torch.inference_mode():
            for b0 in range(0, 16, 8):
                _ = l8(H_in[b0:b0+8].to(device), position_embeddings=pos_emb, attention_mask=None)
        h1.remove(); h2.remove()
        return Hm / (16 * 512), Hz / (16 * 512)

    Hm_c, Hz_c = collect_h(H_c)
    Hm_w, Hz_w = collect_h(H_w)

    W_gu = torch.cat([l8.mlp.gate_proj.weight.detach(), l8.mlp.up_proj.weight.detach()], dim=0).float()
    W_dn = l8.mlp.down_proj.weight.detach().float()

    def eval_sqnr(W_orig: torch.Tensor, W_hat: torch.Tensor, H_eval: torch.Tensor | None) -> float:
        diff = W_hat - W_orig
        if H_eval is None:
            num = float(W_orig.pow(2).sum().item())
            err = float(diff.pow(2).sum().item())
        else:
            num = float((W_orig @ H_eval * W_orig).sum().item())
            err = float((diff @ H_eval * diff).sum().item())
        return round(10.0 * math.log10(max(num, 1e-12) / max(err, 1e-12)), 2)

    # Evaluate SAVED layer_08.pt directly via real CUDA kernel!
    # Reconstruct W_hat via kernel on identity or random probes? Even faster: compare on real X_code, X_wiki, X_iso!
    def eval_saved_pack(pack: dict[str, Any], W_true: torch.Tensor, H_c_m: torch.Tensor, H_w_m: torch.Tensor, perm_rows: torch.Tensor | None = None) -> dict[str, float]:
        Wt = W_true[perm_rows] if perm_rows is not None else W_true
        M, K = Wt.shape
        # Evaluate on 256 eigenvectors / random Gaussian projections weighted by H^{1/2}
        # Even simpler: run kernel on Cholesky(H_c_m).T? Just sample 64 rows from N(0, H)!
        gen = torch.Generator(device=device).manual_seed(9)
        Z = torch.randn((64, K), dtype=torch.float32, device=device, generator=gen)
        def _sq(X_f: torch.Tensor) -> float:
            y_ref = F.linear(X_f, Wt)
            y_got = v14_alt_trellis_gemv(
                X_f.to(torch.bfloat16), pack["packed_w2"].to(device), pack["blk_u2_off"].to(device),
                pack["blk_rates"].to(device), pack["blk_scales"].to(device), cb_u32, cb_scale,
                col_perm=pack["col_perm"].to(device) if pack["col_perm"] is not None else None,
                row_scale=pack["row_scale"].to(device), M_orig=M, K_orig=K,
            ).float()
            return round(10.0 * math.log10(float(y_ref.pow(2).mean()) / max(float((y_ref - y_got).pow(2).mean()), 1e-12)), 2)
        Lc = torch.linalg.cholesky(H_c_m + 1e-5 * H_c_m.diagonal().mean() * torch.eye(K, device=device))
        Lw = torch.linalg.cholesky(H_w_m + 1e-5 * H_w_m.diagonal().mean() * torch.eye(K, device=device))
        return {"calib": _sq(Z @ Lc.T), "UNSEEN_wiki": _sq(Z @ Lw.T), "iso": _sq(Z)}

    # Check saved L08 gate_up and down!
    # Note: saved gate_up has rows ordered by perm_d from quantize_27b_v14 (not exact Hz_c here since 16 vs 96 seqs), so test in_qkv (no row_perm!)
    W_dqkv = l8.linear_attn.in_proj_qkv.weight.detach().float()
    Ha_c = torch.zeros((5120, 5120), dtype=torch.float32, device=device)
    Ha_w = torch.zeros((5120, 5120), dtype=torch.float32, device=device)
    def _hk2(buf):
        def _f(_m, inp):
            x = inp[0].detach().reshape(-1, 5120).float(); buf.addmm_(x.T, x); return None
        return _f
    h1 = l8.linear_attn.in_proj_qkv.register_forward_pre_hook(_hk2(Ha_c))
    with torch.inference_mode():
        for b0 in range(0, 16, 8): _ = l8(H_c[b0:b0+8].to(device), position_embeddings=pos_emb)
    h1.remove(); Ha_c /= (16*512)
    h2 = l8.linear_attn.in_proj_qkv.register_forward_pre_hook(_hk2(Ha_w))
    with torch.inference_mode():
        for b0 in range(0, 16, 8): _ = l8(H_w[b0:b0+8].to(device), position_embeddings=pos_emb)
    h2.remove(); Ha_w /= (16*512)

    sv_dqkv = eval_saved_pack(sv8["quant"]["in_qkv"], W_dqkv, Ha_c, Ha_w)
    print(f"[SAVED L08 in_qkv REAL KERNEL] {sv_dqkv}", flush=True)

    # Now ablate quantize_matrix_v14 variants on W_dn (5120x17408 -> the hardest 68-block matrix!) AND W_gu (gate_proj 17408x5120)!
    def make_rates(h_sorted: torch.Tensor, target: float, alpha: float, min_rq: int, max_rq: int) -> list[int]:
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
    def test_variant(
        tag: str, W_orig: torch.Tensor, H_cal: torch.Tensor, H_wik: torch.Tensor,
        *, sort_cols: bool, target_bpw: float, alpha: float, min_rq: int,
        damp_frac: float, blk_diag_h: bool, safe_refit: bool, sc_from_ws: bool, i8_sc: bool,
    ) -> dict[str, Any]:
        M, K = W_orig.shape
        n_blk = K // 256
        col_perm = torch.argsort(H_cal.diagonal(), descending=True) if sort_cols else torch.arange(K, device=device)
        rates = make_rates(H_cal.diagonal()[col_perm], target_bpw, alpha, min_rq, 12) if sort_cols else [int(round(4 * target_bpw))] * n_blk
        W_work = W_orig[:, col_perm]
        H_work = H_cal[col_perm][:, col_perm]
        W_h = block_hadamard_transform(W_work)
        H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T

        if blk_diag_h:
            # Zero out cross-block off-diagonals -> ZERO error dumping across salience buckets!
            H_bd = torch.zeros_like(H_h)
            for bi in range(n_blk):
                c0 = bi * 256
                H_bd[c0:c0+256, c0:c0+256] = H_h[c0:c0+256, c0:c0+256]
            hf = prepare_full_hessian_factors(H_bd, damp_frac=damp_frac)
        else:
            hf = prepare_full_hessian_factors(H_h, damp_frac=damp_frac)
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / torch.diagonal(U_g).pow(2).clamp_min(1e-8)

        W_s = W_h.clone()
        Q_norm = torch.empty_like(W_h)
        sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
        blk_syms = []
        for bi in range(n_blk):
            rq = rates[bi]
            c_blk = bi * 256; blk1 = c_blk + 256
            src_sc = W_s if sc_from_ws else W_h
            sc_b = (src_sc[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms).clamp_min(1e-7)
            sc[:, bi] = sc_b.squeeze(1)
            inv_sc_b = (1.0 / sc_b).contiguous()
            st_cur = None
            sym_b = torch.empty((M, 128), dtype=torch.uint8, device=device)
            for c0 in range(c_blk, blk1, 16):
                c1 = min(blk1, c0 + 16); c_la = min(blk1, c1 + 8)
                X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()
                sym_sub, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                    X_in, hw_in, cb_quant_f, st_cur, (c1 - c0) // 2, Q_SH, rq, ((c0 - c_blk) // 2) & 1
                )
                st_cur = st_end
                sym_b[:, (c0 - c_blk) // 2 : (c1 - c_blk) // 2] = sym_sub
                Q_norm[:, c0:c1] = q_sub
                if c1 < K:
                    E_sub = W_s[:, c0:c1] - q_sub * sc_b
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]
            blk_syms.append(sym_b)

        # Scale refit
        out_sc = sc.clone()
        H_ref = H_d  # refit against H_d
        row_bs = 1024 if n_blk <= 32 else 512
        for m0 in range(0, M, row_bs):
            m1 = min(M, m0 + row_bs); bm = m1 - m0
            Q3 = Q_norm[m0:m1].reshape(bm, n_blk, 256)
            Tm = W_h[m0:m1]
            A = torch.empty((bm, n_blk, n_blk), dtype=torch.float32, device=device)
            rhs = torch.empty((bm, n_blk), dtype=torch.float32, device=device)
            for g1 in range(n_blk):
                c0 = g1 * 256
                QH = Q3[:, g1, :] @ H_ref[c0:c0+256, :]
                rhs[:, g1] = (QH * Tm).sum(dim=1)
                A[:, g1, :] = (QH.reshape(bm, n_blk, 256) * Q3).sum(dim=2)
            A = 0.5 * (A + A.transpose(1, 2))
            if safe_refit:
                diag_A = torch.diagonal(A, dim1=1, dim2=2)
                A_reg = A + torch.diag_embed(diag_A * 1e-4 + 1e-7)
                sol = torch.linalg.solve(A_reg, rhs.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0)
                ao = sc[m0:m1]
                # Clamp per-block scale to [0.5x, 1.8x] of initial RMS scale so i8 row_max NEVER blows up!
                sol = torch.clamp(sol, min=0.5 * ao, max=1.8 * ao)
                obj_n = (sol * torch.bmm(A, sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * sol).sum(1)
                obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * ao).sum(1)
                out_sc[m0:m1] = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), sol, ao)
            else:
                dm = A.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).clamp_min(1e-6)
                sol = torch.linalg.solve(A + 1e-4 * dm.unsqueeze(2) * torch.eye(n_blk, device=device).unsqueeze(0), rhs.unsqueeze(2)).squeeze(2)
                ok = torch.isfinite(sol).all(dim=1) & (sol.abs().amax(dim=1) < 10.0 * sc[m0:m1].amax(dim=1))
                out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol, sc[m0:m1])

        packed = pack_v14_alt_matrix(blk_syms, rates, out_sc, cb_scale, i8_scales=i8_sc)
        if i8_sc:
            eff_sc = packed["blk_scales"][:, :M].t().float() * (packed["row_scale"].float().unsqueeze(1) * (1.0 / 127.0))
        else:
            eff_sc = packed["blk_scales"][:, :M].t().float()
        W_hat = block_hadamard_transform(Q_norm * eff_sc.repeat_interleave(256, dim=1))[:, torch.argsort(col_perm)]
        res = {
            "calib": eval_sqnr(W_orig, W_hat, H_cal),
            "UNSEEN_wiki": eval_sqnr(W_orig, W_hat, H_wik),
            "iso": eval_sqnr(W_orig, W_hat, None),
        }
        print(f"  [{tag:36s}] calib={res['calib']:5.2f} dB | UNSEEN_wiki={res['UNSEEN_wiki']:5.2f} dB | iso={res['iso']:5.2f} dB", flush=True)
        return res

    print("\n=== ABLATION ON L08 W_down (5120 x 17408, 68 blocks) ===", flush=True)
    r_dn = {}
    r_dn["v13_unif_2.00_f16"]    = test_variant("v13_unif_2.00_f16 (baseline)",   W_dn, Hz_c, Hz_w, sort_cols=False, target_bpw=2.00, alpha=0.0, min_rq=8, damp_frac=0.01, blk_diag_h=False, safe_refit=True,  sc_from_ws=False, i8_sc=False)
    r_dn["v14_cur_1.82_buggy"]   = test_variant("v14_cur_1.82 (buggy refit)",     W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.82, alpha=1.0, min_rq=6, damp_frac=0.01, blk_diag_h=False, safe_refit=False, sc_from_ws=False, i8_sc=True)
    r_dn["v14_safe_refit_1.82"]  = test_variant("v14_1.82 safe_refit+sc_ws",      W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.82, alpha=1.0, min_rq=6, damp_frac=0.01, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_dn["v14_d05_a05_1.82"]     = test_variant("v14_1.82 damp05+a0.5+safe",      W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.82, alpha=0.5, min_rq=6, damp_frac=0.05, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_dn["v14_blkdiag_1.82"]     = test_variant("v14_1.82 BLK_DIAG_H+a0.5+safe",  W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.82, alpha=0.5, min_rq=6, damp_frac=0.01, blk_diag_h=True,  safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_dn["v14_safe_f16_1.82"]    = test_variant("v14_1.82 damp05+a0.5+f16sc",     W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.82, alpha=0.5, min_rq=6, damp_frac=0.05, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=False)
    r_dn["v14_safe_1.90_a05"]    = test_variant("v14_1.90 damp05+a0.5+min7+i8",   W_dn, Hz_c, Hz_w, sort_cols=True,  target_bpw=1.90, alpha=0.5, min_rq=7, damp_frac=0.05, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=True)

    print("\n=== ABLATION ON L08 W_gate (17408 x 5120, 20 blocks) ===", flush=True)
    W_g = l8.mlp.gate_proj.weight.detach().float()
    r_g = {}
    r_g["v13_unif_2.00_f16"]     = test_variant("v13_unif_2.00_f16 (baseline)",   W_g, Hm_c, Hm_w, sort_cols=False, target_bpw=2.00, alpha=0.0, min_rq=8, damp_frac=0.01, blk_diag_h=False, safe_refit=True,  sc_from_ws=False, i8_sc=False)
    r_g["v14_cur_1.80_buggy"]    = test_variant("v14_cur_1.80 (buggy refit)",     W_g, Hm_c, Hm_w, sort_cols=True,  target_bpw=1.80, alpha=1.0, min_rq=6, damp_frac=0.01, blk_diag_h=False, safe_refit=False, sc_from_ws=False, i8_sc=True)
    r_g["v14_safe_refit_1.80"]   = test_variant("v14_1.80 safe_refit+sc_ws",      W_g, Hm_c, Hm_w, sort_cols=True,  target_bpw=1.80, alpha=1.0, min_rq=6, damp_frac=0.01, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_g["v14_d05_a05_1.80"]      = test_variant("v14_1.80 damp05+a0.5+safe",      W_g, Hm_c, Hm_w, sort_cols=True,  target_bpw=1.80, alpha=0.5, min_rq=6, damp_frac=0.05, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_g["v14_blkdiag_1.80"]      = test_variant("v14_1.80 BLK_DIAG_H+a0.5+safe",  W_g, Hm_c, Hm_w, sort_cols=True,  target_bpw=1.80, alpha=0.5, min_rq=6, damp_frac=0.01, blk_diag_h=True,  safe_refit=True,  sc_from_ws=True,  i8_sc=True)
    r_g["v14_safe_f16_1.80"]     = test_variant("v14_1.80 damp05+a0.5+f16sc",     W_g, Hm_c, Hm_w, sort_cols=True,  target_bpw=1.80, alpha=0.5, min_rq=6, damp_frac=0.05, blk_diag_h=False, safe_refit=True,  sc_from_ws=True,  i8_sc=False)

    dt = time.perf_counter() - t0
    sp = _record_spend("scout_v14e_l08", "L40S", dt)
    return {"saved_in_qkv": sv_dqkv, "W_down": r_dn, "W_gate": r_g, "sec": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(scout_l08_truth.remote(), indent=2))
