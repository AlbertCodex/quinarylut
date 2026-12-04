"""Stage 11: QuinaryLUT v14 — Full 64-Layer 0.25-BPW Alternating-Pair Trellis + Shannon RWF PTQ for Qwen/Qwen3.8-27B!

Breakthroughs over v13 (6.12 GiB, 9.495 0-train PPL):
  1. ONE unified 0.25-BPW Alternating-Pair Bitshift Trellis across ALL 400 matrices (no PackedINT3 needed!):
     rate_q in {6 (1.50), 7 (1.75), 8 (2.00), 9 (2.25), 10 (2.50), 11 (2.75), 12 (3.00) BPW}
     sharing ONE single Q=10 (2 KB int8x2) SMEM codebook!
  2. Exact Shannon Reverse Water-Filling per matrix over H_kk-sorted 256-col blocks:
     - Top outlier blocks get 2.75-3.00 BPW (15.5-17.0 dB, +2.4 dB over scalar INT3!)
     - Quiet tail blocks smoothly step down to 1.50-1.75 BPW (8.3-9.7 dB!)
  3. Zero-Perm W_down Fusion: W_down's column permutation is folded offline into W_gate & W_up's row order
     so W_down runs Stage-1 FWHT_256 with ZERO runtime permutation (100% vectorized uint4 loads!).
  4. Compact int8 block scales + fp16 row scales (50% less scale memory!)
  5. Saves ALREADY-PACKED GPU-ready uint2 tensors -> engine cold-load drops from 276s -> ~12s!
  6. Target total quantized weight footprint: ~5.35 GiB (1.89 BPW avg -> -770 MiB smaller than v13!),
     enabling ~6.0-6.2 GiB total RTX 4060 VRAM with ~1.8-2.0 GiB FREE for ~58K in-VRAM Q4 KV cache!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.experiments.scout_v14d_alt_trellis import _ALT_PAIR_VITERBI_CUDA
from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-quantize-27b-v14")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
OUT_DIR = f"{VOL_PATH}/qwen38_27b_v14"
CALIB_CACHE = f"{VOL_PATH}/calib_qwen38_coding_96x512.pt"


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def quantize_27b_v14(start_layer: int = 0, max_layers: int = 64) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import pack_qtip_cb_int8, pack_v14_alt_matrix
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14 0.25-BPW Shannon-RWF 27B PTQ", flush=True)

    # 1. Load cached CUDA Alternating-Pair Multi-Rate Viterbi encoder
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

    # 2. Load or train ONE universal shared Q=10 (1024-entry = 2 KB int8x2 SMEM) Gaussian codebook!
    Q_BITS = 10
    CB_SZ = 1 << Q_BITS
    Q_SH = 32 - Q_BITS
    cb_path = out_dir / "v14_cb_shared_q10.pt"
    if cb_path.exists():
        cb_shared = torch.load(cb_path, map_location=device, weights_only=True).float().contiguous()
        print(f"[CB] Loaded cached shared Q=10 (2 KB) codebook from {cb_path.name}", flush=True)
    else:
        gen = torch.Generator(device=device).manual_seed(77)
        G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
        G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
        ones_h = torch.ones((256,), dtype=torch.float32, device=device)
        cb_shared = torch.randn((CB_SZ, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
        for it in range(16):
            _, idx, _, _ = alt_ext.qtip_viterbi_alt(G_tr, ones_h, cb_shared.contiguous(), None, 128, Q_SH, 8, 0)
            if it < 15:
                fi = idx.reshape(-1).long()
                cnt = torch.zeros((CB_SZ,), dtype=torch.float32, device=device)
                sums = torch.zeros((CB_SZ, 2), dtype=torch.float32, device=device)
                cnt.scatter_add_(0, fi, torch.ones_like(fi, dtype=torch.float32))
                sums.scatter_add_(0, fi.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
                v = cnt > 4.0
                cb_shared[v] = sums[v] / cnt[v].unsqueeze(1)
        _, _, qv, _ = alt_ext.qtip_viterbi_alt(G_val, ones_h, cb_shared.contiguous(), None, 128, Q_SH, 8, 0)
        sq20 = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - qv) ** 2).mean()), 1e-12))
        cb_shared = cb_shared.to(torch.float16).float().contiguous()
        torch.save(cb_shared.to(torch.float16).cpu(), cb_path)
        print(f"[CB] Trained universal shared Q=10 codebook: 2.0-BPW Val SQNR = {sq20:.2f} dB", flush=True)

    cb_u32, cb_scale = pack_qtip_cb_int8(cb_shared)
    # Use the EXACT int8-quantized codebook during Viterbi so offline encode == online int8x2 __dp4a decode BIT-EXACTLY!
    cb_quant_f = (torch.round(cb_shared / cb_scale).clamp(-127.0, 127.0) * cb_scale).float().contiguous()
    cb_rms = float(cb_quant_f.pow(2).mean().sqrt().clamp_min(1e-5).item())

    calib_ids = torch.load(CALIB_CACHE, map_location="cpu", weights_only=True)
    N_SEQ, SEQ_LEN = int(calib_ids.shape[0]), int(calib_ids.shape[1])
    print(f"[CALIB] Loaded {N_SEQ}x{SEQ_LEN} diverse Coding+Math+Eng calibration", flush=True)

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    end_layer = min(n_layers, start_layer + max_layers)
    layer_types: list[str] = list(text_cfg.layer_types)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    prefix_base = "model.language_model.layers." if "model.language_model.layers.0.mlp.gate_proj.weight" in wmap else "model.layers."

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, sks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in sks:
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    def shannon_rwf_rates(h_diag_sorted: torch.Tensor, target_w_bpw: float, min_rq: int = 6, max_rq: int = 12) -> list[int]:
        """Exact Shannon Reverse Water-Filling on 0.25-BPW grid {min_rq..max_rq} across 256-col blocks."""
        n_blk = h_diag_sorted.numel() // 256
        lam = h_diag_sorted[: n_blk * 256].reshape(n_blk, 256).mean(dim=1).clamp_min(1e-12)
        log_lam = torch.log2(lam)
        # R_g* = target_w_bpw + 0.5*(log2(lam_g) - mean) => rq_g* = 4*R_g* = 4*target_w_bpw + 2*(log_lam - mean)
        rq_cont = 4.0 * target_w_bpw + 2.0 * (log_lam - log_lam.mean())
        rq_int = torch.round(rq_cont).clamp(min_rq, max_rq).to(torch.int64).tolist()
        target_sum = int(round(4.0 * target_w_bpw * n_blk))
        cur_sum = sum(rq_int)
        rq_l = rq_cont.tolist()
        while cur_sum < target_sum:
            bi = max((i for i in range(n_blk) if rq_int[i] < max_rq), key=lambda i: rq_l[i] - rq_int[i], default=-1)
            if bi < 0:
                break
            rq_int[bi] += 1
            cur_sum += 1
        while cur_sum > target_sum:
            bi = min((i for i in range(n_blk) if rq_int[i] > min_rq), key=lambda i: rq_l[i] - rq_int[i], default=-1)
            if bi < 0:
                break
            rq_int[bi] -= 1
            cur_sum -= 1
        return rq_int

    @torch.inference_mode()
    def quantize_matrix_v14(
        W_orig: torch.Tensor,
        H_orig: torch.Tensor,
        col_perm: torch.Tensor,
        blk_rates: list[int],
        *,
        row_perm_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any], float, float]:
        """Quantize [M, K] with Shannon RWF Alternating-Pair Trellis + Full-H refit + i8 scales.
        Returns (W_deq in ORIGINAL row/col space for exact forward propagation, packed GPU-ready dict on CPU, sqnr_dB, eff_bpw).
        """
        W_f = W_orig.to(device=device, dtype=torch.float32)
        if row_perm_out is not None:
            W_f = W_f[row_perm_out]
        W_work = W_f[:, col_perm]
        H_work = H_orig.to(device=device, dtype=torch.float32)[col_perm][:, col_perm]
        M, K = W_work.shape
        n_blk = K // 256

        W_h = block_hadamard_transform(W_work)
        H_h = block_hadamard_transform(block_hadamard_transform(H_work).T).T
        hf = prepare_full_hessian_factors(H_h, damp_frac=0.01)
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))

        W_s = W_h.clone()
        Q_norm = torch.empty_like(W_h)
        sc = torch.empty((M, n_blk), dtype=torch.float32, device=device)
        blk_syms: list[torch.Tensor] = []

        for bi in range(n_blk):
            rq = int(blk_rates[bi])
            c_blk = bi * 256
            blk1 = c_blk + 256
            sc_b = (W_h[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms).clamp_min(1e-7)
            sc[:, bi] = sc_b.squeeze(1)
            inv_sc_b = (1.0 / sc_b).contiguous()
            st_cur: torch.Tensor | None = None
            sym_b = torch.empty((M, 128), dtype=torch.uint8, device=device)
            for c0 in range(c_blk, blk1, 16):
                c1 = min(blk1, c0 + 16)
                c_la = min(blk1, c1 + 8)
                X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()
                parity0 = ((c0 - c_blk) // 2) & 1
                sym_sub, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                    X_in, hw_in, cb_quant_f, st_cur, (c1 - c0) // 2, Q_SH, rq, parity0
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

        # Closed-form Full-Hessian scale refit
        out_sc = sc.clone()
        row_bs = 1024 if n_blk <= 32 else 512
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
                out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol, sc[m0:m1])
            except Exception:
                pass

        # Pack immediately into GPU-ready int8-scale uint2 layout!
        packed = pack_v14_alt_matrix(blk_syms, blk_rates, out_sc, cb_scale, i8_scales=True)
        # Reconstruct exact effective dequantized matrix (matching int8 scale rounding + fp16 row_max!) for error propagation
        eff_sc = packed["blk_scales"][:, :M].t().float() * (packed["row_scale"].float().unsqueeze(1) * (1.0 / 127.0))
        W_hat_h = Q_norm * eff_sc.repeat_interleave(256, dim=1)
        # Exact H-weighted SQNR (dB)
        diff_h = W_hat_h - W_h
        num_e = float((W_h @ H_d * W_h).sum().item())
        err_e = float((diff_h @ H_d * diff_h).sum().item())
        sqnr = 10.0 * math.log10(max(num_e, 1e-12) / max(err_e, 1e-12))

        W_rec = block_hadamard_transform(W_hat_h)[:, torch.argsort(col_perm)]
        if row_perm_out is not None:
            W_rec = W_rec[torch.argsort(row_perm_out)]

        tot_bytes = packed["packed_w2"].numel() * 4 + packed["blk_scales"].numel() + packed["row_scale"].numel() * 2
        eff_bpw = tot_bytes * 8.0 / (M * K)
        cpu_pack = {
            "M": M,
            "K": K,
            "packed_w2": packed["packed_w2"].cpu(),
            "blk_u2_off": packed["blk_u2_off"].cpu(),
            "blk_rates": packed["blk_rates"].cpu(),
            "blk_scales": packed["blk_scales"].cpu(),
            "row_scale": packed["row_scale"].cpu(),
            "col_perm": col_perm.to(torch.int32).cpu(),
            "sqnr": round(sqnr, 2),
            "eff_bpw": round(eff_bpw, 4),
            "bytes": tot_bytes,
        }
        return W_rec, cpu_pack, sqnr, eff_bpw

    # 3. Initial hidden states (or resume from cached H_state if start_layer > 0)
    h_cache_path = out_dir / f"h_state_L{start_layer:02d}.pt"
    if start_layer == 0 or not h_cache_path.exists():
        emb_key = "model.language_model.embed_tokens.weight"
        if emb_key not in wmap:
            emb_key = "model.embed_tokens.weight"
        emb_w = load_keys([emb_key])[emb_key]
        H_states = F.embedding(calib_ids, emb_w).to(torch.bfloat16)  # [96, 512, 5120] on CPU
        del emb_w
        start_layer = 0
    else:
        H_states = torch.load(h_cache_path, map_location="cpu", weights_only=True)
        print(f"[RESUME] Loaded cached hidden states at L{start_layer:02d}", flush=True)

    rot = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    pos_ids = torch.arange(SEQ_LEN, device=device).unsqueeze(0)
    pos_emb = rot(torch.zeros((1, SEQ_LEN, int(text_cfg.hidden_size)), device=device, dtype=torch.bfloat16), pos_ids)
    dummy_in = torch.zeros((8, SEQ_LEN, int(text_cfg.hidden_size)), device=device, dtype=torch.bfloat16)
    cmask_4d = create_causal_mask(
        config=text_cfg, inputs_embeds=dummy_in, attention_mask=None, cache=None, position_ids=pos_ids.expand(8, -1)
    )

    stats_path = out_dir / "ptq_stats_v14.json"
    all_stats: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    total_quant_bytes = 0

    def _make_h_hook(H_buf: torch.Tensor, dim: int):
        def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, dim).float()
            H_buf.addmm_(x.T, x)
            return None
        return _hook

    for li in range(start_layer, end_layer):
        tl = time.perf_counter()
        ltype = layer_types[li]
        pfx = f"{prefix_base}{li}."
        lkeys = [k for k in wmap if k.startswith(pfx)]
        sd = load_keys(lkeys, strip=pfx)

        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(sd, strict=True, assign=True)
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()
        del sd

        # Step A: Collect Attention / DeltaNet input Hessian Ha [5120, 5120] & Ho [6144, 6144]
        is_fa = (ltype == "full_attention")
        Ha = torch.zeros((5120, 5120), dtype=torch.float32, device=device)
        Ho = torch.zeros((6144, 6144), dtype=torch.float32, device=device)
        n_tok_tot = float(N_SEQ * SEQ_LEN)

        if is_fa:
            ha_h = layer.self_attn.q_proj.register_forward_pre_hook(_make_h_hook(Ha, 5120))
            ho_h = layer.self_attn.o_proj.register_forward_pre_hook(_make_h_hook(Ho, 6144))
        else:
            ha_h = layer.linear_attn.in_proj_qkv.register_forward_pre_hook(_make_h_hook(Ha, 5120))
            ho_h = layer.linear_attn.out_proj.register_forward_pre_hook(_make_h_hook(Ho, 6144))

        with torch.inference_mode():
            for b0 in range(0, N_SEQ, 8):
                xb = H_states[b0 : b0 + 8].to(device)
                _ = layer(xb, position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
        ha_h.remove()
        ho_h.remove()
        Ha.div_(n_tok_tot)
        Ho.div_(n_tok_tot)

        quant_packs: dict[str, Any] = {}
        layer_sqnrs: dict[str, float] = {}
        layer_bpws: dict[str, float] = {}

        # Quantize Attention / DeltaNet projections with Shannon RWF!
        perm_a = torch.argsort(Ha.diagonal(), descending=True)

        if is_fa:
            # Fuse q_proj (12288) + k_proj (1024) + v_proj (1024) -> [14336, 5120]
            fa_bpw = 2.50 if li in (3, n_layers - 1) else 2.35
            W_qkv = torch.cat([
                layer.self_attn.q_proj.weight.detach(),
                layer.self_attn.k_proj.weight.detach(),
                layer.self_attn.v_proj.weight.detach(),
            ], dim=0)
            r_qkv = shannon_rwf_rates(Ha.diagonal()[perm_a], target_w_bpw=fa_bpw, min_rq=8, max_rq=12)
            Wqkv_rec, p_qkv, sq_qkv, bp_qkv = quantize_matrix_v14(W_qkv, Ha, perm_a, r_qkv)
            layer.self_attn.q_proj.weight.data.copy_(Wqkv_rec[:12288].to(torch.bfloat16))
            layer.self_attn.k_proj.weight.data.copy_(Wqkv_rec[12288:13312].to(torch.bfloat16))
            layer.self_attn.v_proj.weight.data.copy_(Wqkv_rec[13312:14336].to(torch.bfloat16))
            quant_packs["qkv"] = p_qkv
            layer_sqnrs["qkv"] = round(sq_qkv, 2); layer_bpws["qkv"] = round(bp_qkv, 3)

            # Re-measure Ho after quantized QKV for exact error-propagated o_proj!
            Ho.zero_()
            ho_h2 = layer.self_attn.o_proj.register_forward_pre_hook(_make_h_hook(Ho, 6144))
            with torch.inference_mode():
                for b0 in range(0, N_SEQ, 8):
                    _ = layer(H_states[b0 : b0 + 8].to(device), position_embeddings=pos_emb, attention_mask=cmask_4d)
            ho_h2.remove()
            Ho.div_(n_tok_tot)
            perm_o = torch.argsort(Ho.diagonal(), descending=True)

            r_o = shannon_rwf_rates(Ho.diagonal()[perm_o], target_w_bpw=fa_bpw, min_rq=8, max_rq=12)
            Wo_rec, p_o, sq_o, bp_o = quantize_matrix_v14(layer.self_attn.o_proj.weight.detach(), Ho, perm_o, r_o)
            layer.self_attn.o_proj.weight.data.copy_(Wo_rec.to(torch.bfloat16))
            quant_packs["o_proj"] = p_o
            layer_sqnrs["o_proj"] = round(sq_o, 2); layer_bpws["o_proj"] = round(bp_o, 3)
        else:
            # DeltaNet: in_proj_qkv (10240) + in_proj_z (6144) share EXACT perm_a!
            # Edge DeltaNet layers (L00, L01, L02, L61, L62) get extra precision; mid get 1.80 / 1.65!
            is_edge_dn = li in (0, 1, 2, 61, 62)
            r_dqkv = shannon_rwf_rates(Ha.diagonal()[perm_a], target_w_bpw=2.25 if is_edge_dn else 1.80, min_rq=6, max_rq=12)
            r_dz = shannon_rwf_rates(Ha.diagonal()[perm_a], target_w_bpw=1.85 if li in (0, 1, 62) else 1.65, min_rq=6, max_rq=11)
            Wq_rec, p_dqkv, sq_dqkv, bp_dqkv = quantize_matrix_v14(layer.linear_attn.in_proj_qkv.weight.detach(), Ha, perm_a, r_dqkv)
            Wz_rec, p_dz, sq_dz, bp_dz = quantize_matrix_v14(layer.linear_attn.in_proj_z.weight.detach(), Ha, perm_a, r_dz)
            layer.linear_attn.in_proj_qkv.weight.data.copy_(Wq_rec.to(torch.bfloat16))
            layer.linear_attn.in_proj_z.weight.data.copy_(Wz_rec.to(torch.bfloat16))
            quant_packs["in_qkv"] = p_dqkv
            quant_packs["in_z"] = p_dz
            layer_sqnrs["in_qkv"] = round(sq_dqkv, 2); layer_bpws["in_qkv"] = round(bp_dqkv, 3)
            layer_sqnrs["in_z"] = round(sq_dz, 2); layer_bpws["in_z"] = round(bp_dz, 3)

            # Re-measure Ho after quantized qkv/z!
            Ho.zero_()
            ho_h2 = layer.linear_attn.out_proj.register_forward_pre_hook(_make_h_hook(Ho, 6144))
            with torch.inference_mode():
                for b0 in range(0, N_SEQ, 8):
                    _ = layer(H_states[b0 : b0 + 8].to(device), position_embeddings=pos_emb, attention_mask=None)
            ho_h2.remove()
            Ho.div_(n_tok_tot)
            perm_o = torch.argsort(Ho.diagonal(), descending=True)

            r_do = shannon_rwf_rates(Ho.diagonal()[perm_o], target_w_bpw=2.25 if li in (0, 1, 62) else 2.00, min_rq=6, max_rq=12)
            Wdo_rec, p_do, sq_do, bp_do = quantize_matrix_v14(layer.linear_attn.out_proj.weight.detach(), Ho, perm_o, r_do)
            layer.linear_attn.out_proj.weight.data.copy_(Wdo_rec.to(torch.bfloat16))
            quant_packs["out_proj"] = p_do
            layer_sqnrs["out_proj"] = round(sq_do, 2); layer_bpws["out_proj"] = round(bp_do, 3)

        del Ha, Ho

        # Step B: Collect BOTH Hm [5120, 5120] and pre-quant Hz [17408, 17408] in ONE pass AFTER quantized Attention/DeltaNet!
        Hm = torch.zeros((5120, 5120), dtype=torch.float32, device=device)
        Hz = torch.zeros((17408, 17408), dtype=torch.float32, device=device)
        hm_h = layer.mlp.gate_proj.register_forward_pre_hook(_make_h_hook(Hm, 5120))
        hz_h = layer.mlp.down_proj.register_forward_pre_hook(_make_h_hook(Hz, 17408))
        with torch.inference_mode():
            for b0 in range(0, N_SEQ, 8):
                _ = layer(H_states[b0 : b0 + 8].to(device), position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
        hm_h.remove()
        hz_h.remove()
        Hm.div_(n_tok_tot)
        Hz.div_(n_tok_tot)

        # Zero-Perm W_down Trick: perm_d sorts the 17,408 intermediate neurons by Hz_kk descending!
        # We permute the rows of gate_proj & up_proj by perm_d AND columns of down_proj by perm_d OFFLINE!
        # At runtime: z = SiLU(g) * u is ALREADY sorted by perm_d -> W_down needs col_perm = None (pure uint4 Stage-1!!)!
        perm_d = torch.argsort(Hz.diagonal(), descending=True)
        perm_m = torch.argsort(Hm.diagonal(), descending=True)
        if li in (0, n_layers - 1):
            gu_bpw, dn_bpw, mlp_min_rq = 2.50, 2.50, 8
        elif li in (1, n_layers - 2):
            gu_bpw, dn_bpw, mlp_min_rq = 2.15, 2.15, 7
        elif li in (2, n_layers - 3):
            gu_bpw, dn_bpw, mlp_min_rq = 1.95, 1.95, 6
        else:
            gu_bpw, dn_bpw, mlp_min_rq = 1.80, 1.82, 6
        r_gu = shannon_rwf_rates(Hm.diagonal()[perm_m], target_w_bpw=gu_bpw, min_rq=mlp_min_rq, max_rq=12)

        # Stack perm_d-reordered gate_proj (17408) + up_proj (17408) into fused [34816, 5120]!
        Wg_ord = layer.mlp.gate_proj.weight.detach()[perm_d]
        Wu_ord = layer.mlp.up_proj.weight.detach()[perm_d]
        W_gu_ord = torch.cat([Wg_ord, Wu_ord], dim=0)
        Wgu_rec_ord, p_gu, sq_gu, bp_gu = quantize_matrix_v14(W_gu_ord, Hm, perm_m, r_gu)
        # Put back in original neuron order on the HF layer just for clean forward propagation,
        # while the saved `p_gu` & `p_dn` live permanently in the fused Zero-Perm `perm_d` order!
        inv_d = torch.argsort(perm_d)
        layer.mlp.gate_proj.weight.data.copy_(Wgu_rec_ord[:17408][inv_d].to(torch.bfloat16))
        layer.mlp.up_proj.weight.data.copy_(Wgu_rec_ord[17408:][inv_d].to(torch.bfloat16))
        quant_packs["gate_up"] = p_gu
        layer_sqnrs["gate_up"] = round(sq_gu, 2); layer_bpws["gate_up"] = round(bp_gu, 3)

        # Re-measure exact Hz AFTER quantized GateUp (error-propagated!)
        Hz.zero_()
        hz_h2 = layer.mlp.down_proj.register_forward_pre_hook(_make_h_hook(Hz, 17408))
        with torch.inference_mode():
            for b0 in range(0, N_SEQ, 8):
                _ = layer(H_states[b0 : b0 + 8].to(device), position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
        hz_h2.remove()
        Hz.div_(n_tok_tot)

        r_dn = shannon_rwf_rates(Hz.diagonal()[perm_d], target_w_bpw=dn_bpw, min_rq=mlp_min_rq, max_rq=12)
        Wdn_rec, p_dn, sq_dn, bp_dn = quantize_matrix_v14(layer.mlp.down_proj.weight.detach(), Hz, perm_d, r_dn)
        # Mark W_down col_perm = None in saved pack since gate_up already outputs in perm_d order!
        p_dn["col_perm"] = None
        layer.mlp.down_proj.weight.data.copy_(Wdn_rec.to(torch.bfloat16))
        quant_packs["down"] = p_dn
        layer_sqnrs["down"] = round(sq_dn, 2); layer_bpws["down"] = round(bp_dn, 3)

        del Hm, Hz

        # Step C: Propagate hidden states through the FULLY QUANTIZED layer!
        new_H = []
        with torch.inference_mode():
            for b0 in range(0, N_SEQ, 8):
                xb = H_states[b0 : b0 + 8].to(device)
                yb = layer(xb, position_embeddings=pos_emb, attention_mask=cmask_4d if is_fa else None)
                new_H.append((yb[0] if isinstance(yb, tuple) else yb).cpu())
        H_states = torch.cat(new_H, dim=0)

        # Save all non-quantized auxiliary weights (RMSNorms, conv1d, A_log, dt_bias, w_ab, qk_norms)
        aux: dict[str, torch.Tensor] = {
            "in_norm": layer.input_layernorm.weight.detach().cpu(),
            "post_norm": layer.post_attention_layernorm.weight.detach().cpu(),
        }
        if is_fa:
            aux["q_norm"] = layer.self_attn.q_norm.weight.detach().cpu()
            aux["k_norm"] = layer.self_attn.k_norm.weight.detach().cpu()
        else:
            dn = layer.linear_attn
            aux["conv_w"] = dn.conv1d.weight.detach().cpu()
            aux["A_log"] = dn.A_log.detach().cpu()
            aux["dt_bias"] = dn.dt_bias.detach().cpu()
            aux["gnorm_w"] = dn.norm.weight.detach().cpu()
            aux["in_proj_a"] = dn.in_proj_a.weight.detach().cpu()
            aux["in_proj_b"] = dn.in_proj_b.weight.detach().cpu()

        layer_bytes = sum(p["bytes"] for p in quant_packs.values())
        total_quant_bytes += layer_bytes
        torch.save(
            {"layer_idx": li, "layer_type": ltype, "quant": quant_packs, "aux": aux},
            out_dir / f"layer_{li:02d}.pt",
        )
        all_stats[f"L{li:02d}"] = {
            "type": ltype, "sqnr": layer_sqnrs, "bpw": layer_bpws, "mb": round(layer_bytes / (1024**2), 2),
        }
        print(
            f"[L{li:02d}/{n_layers-1} {ltype[:4]}] {time.perf_counter()-tl:4.1f}s | {layer_bytes/(1024**2):5.1f} MiB | "
            f"SQNR={layer_sqnrs} | BPW={layer_bpws}",
            flush=True,
        )

        # Periodic commit & resume checkpoint every 8 layers
        if (li + 1) % 8 == 0 or li == end_layer - 1:
            stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
            VOLUME.commit()

        del layer, quant_packs, aux
        gc.collect()
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    sp = _record_spend("quantize_27b_v14", "L40S", dt)
    tot_gib = total_quant_bytes / (1024.0 ** 3)
    worst_sq = min(min(v["sqnr"].values()) for v in all_stats.values())
    print(
        f"\n[DONE v14 27B PTQ] {end_layer-start_layer} layers in {dt/60:.1f}m | Total QuantW = {tot_gib:.3f} GiB "
        f"(vs v13 6.117 GiB -> {tot_gib-6.117:+.3f} GiB!!) | Global Worst SQNR = {worst_sq:.2f} dB | est=${sp['est_usd']:.4f}",
        flush=True,
    )
    return {"tot_gib": round(tot_gib, 3), "worst_sqnr": worst_sq, "sec": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main(start_layer: int = 0, max_layers: int = 64) -> None:
    res = quantize_27b_v14.remote(start_layer=start_layer, max_layers=max_layers)
    print(json.dumps(res, indent=2))
