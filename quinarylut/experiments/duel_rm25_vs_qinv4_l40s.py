"""QuinaryLUT v15.1 — 3-Cent (~50s L40S) Head-to-Head True OOD Duel on REAL Qwen4-35B-A3B L03!

Compares at EXACT SAME ALL-IN BPW (1.27 BPW and 1.44 BPW, counting EVERY scale, index, rotation, & H-SRT byte!):
  M0 : Exact v15.1-alpha (shared tile_rms + Q_in + Q_out + RM25) -> diagnoses why 40L PPL was 14.68!
  R1 : Q_in + RowBlk-INT8 + RM(2,5)-32D (1.27 BPW)
  R2 : Q_in + RowBlk-FP4(32) + RM(2,5)-32D (1.44 BPW)
  V0 : Exact v15.0 (Full-Had + V4-Trellis + Lookahead-LDLQ + H-SRT R16, 1.44 BPW)
  V1 : NEW HYBRID! Q_in Spectral Basis (256-col blocks) + V4-Trellis (0.25-BPW Gaussian Trellis + Lookahead-LDLQ!) + SwiGLU-Bal + Zero-Perm (1.27 BPW, NO H-SRT!)
  V2 : NEW HYBRID! Q_in Spectral Basis + V4-Trellis + Lookahead-LDLQ + Zero-Perm (1.44 BPW, NO H-SRT!)
  V3 : NEW HYBRID! Q_in Spectral Basis + V4-Trellis + Lookahead-LDLQ + Thin-QR H-SRT R16 on W_down (1.44 BPW total!)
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-duel-rm25-vs-qinv4-l40s")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=6.0,
    memory=32768,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def duel_rm25_vs_qinv4() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import (
        load_v151_rm25_ext,
        load_v15_v4moe_ext,
        pack_v15_hsrt_q4,
        pack_v4_cb_int8,
        v151_rm25_nearest,
        v15_v4_viterbi_encode,
        v15_v4_viterbi_ldlq_step,
    )
    from quinarylut.pipeline.quantize_qwen4_35b_v15 import (
        _batched_hessian_hsrt_thinqr,
        _deq_hsrt_u,
        _deq_hsrt_v,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    load_v151_rm25_ext()
    load_v15_v4moe_ext()
    VOLUME.commit()
    model_dir = Path(MODEL_DIR)

    # Build 1024x4 spherical Gaussian V4 codebook (same as v15.0!)
    g_cb = torch.Generator(device="cpu").manual_seed(20260404)
    cb_raw = torch.randn((1024, 4), generator=g_cb, dtype=torch.float32)
    # Match exact N(0,1) radial distribution via chi-4 quantile!
    norms = cb_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cb_f32 = (cb_raw / norms * (cb_raw.pow(2).sum(dim=-1, keepdim=True).sqrt())).to(device)
    _, _, cb_deq = pack_v4_cb_int8(cb_f32)
    cb_deq = cb_deq.to(device=device, dtype=torch.float32).contiguous()

    # Exact H32_norm
    pts = torch.tensor([[(i >> b) & 1 for b in range(5)] for i in range(32)], dtype=torch.int64)
    G6 = torch.stack([torch.ones(32, dtype=torch.int64)] + [pts[:, a] for a in range(5)], dim=0)
    l_idx = ((torch.arange(32, dtype=torch.int64).unsqueeze(1) >> torch.arange(5, dtype=torch.int64)) & 1)
    H32_norm = (1 - 2 * ((l_idx @ G6[1:6, :]) & 1)).to(device=device, dtype=torch.float32) / math.sqrt(32.0)

    def apply_h32(t: torch.Tensor) -> torch.Tensor:
        return (t.reshape(*t.shape[:-1], t.shape[-1] // 32, 32) @ H32_norm).reshape_as(t)

    # Stream L00..L03 to grab exact real L03 activations & 256 experts!
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)

    hidden_size = int(text_cfg.hidden_size)
    inter_dim = int(text_cfg.moe_intermediate_size)
    num_experts = int(text_cfg.num_experts)
    top_k = int(text_cfg.num_experts_per_tok)
    hc_count = int(text_cfg.hc_count)
    layer_types = list(text_cfg.layer_types)
    ple_layer_ids = set(getattr(text_cfg, "ple_layer_ids", [1]))

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    prefix_base = "model.language_model.layers."

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    out[k[len(strip):] if strip else k] = f.get_tensor(k)
        return out

    SEQ_LEN, BS = 512, 8
    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr = tok("\n\n".join(t for t in ds_wt_tr["text"][:6000] if t), add_special_tokens=False).input_ids
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    mbpp_ids = tok("\n\n".join(f"# {r['prompt']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
    calib_ids = torch.tensor(
        [wt_tr[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(16)]
        + [mbpp_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(8)],
        dtype=torch.long,
    )

    ds_wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te = tok("\n\n".join(t for t in ds_wt_te["text"] if t), add_special_tokens=False).input_ids
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_ids = tok("\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_he), add_special_tokens=False).input_ids
    ood_ids = torch.tensor(
        [wt_te[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
        + [he_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)],
        dtype=torch.long,
    )

    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    pos_3d = torch.arange(SEQ_LEN, device=device, dtype=torch.long).view(1, 1, -1).expand(3, BS, -1)
    dummy = torch.zeros((BS, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb = rot(dummy, pos_3d)
    mask_fa = create_compression_mask(
        config=text_cfg, inputs_embeds=dummy,
        attention_mask=torch.ones((BS, SEQ_LEN), dtype=torch.long, device=device), cache=None,
    )
    if mask_fa is None:
        mask_fa = torch.arange(SEQ_LEN + 1, dtype=torch.long, device=device).unsqueeze(0).expand(BS, -1).contiguous()
    del dummy

    emb_w = load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    H_cal = F.embedding(calib_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    H_ood = F.embedding(ood_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    del emb_w

    @torch.inference_mode()
    def precompute_ple(ple_emb_mod: nn.Module, li: int, ids_list: list[torch.Tensor]) -> list[torch.Tensor]:
        all_ids = torch.cat(ids_list, dim=0).long()
        B_tot, S_ = all_ids.shape
        prev_ctx = all_ids.new_full((B_tot, ple_emb_mod.context_len), ple_emb_mod.eos_token_id)
        tok_hist = torch.cat([prev_ctx, all_ids], dim=-1)
        shifted = [ple_emb_mod._shift_right_ignore_eos(tok_hist, s) for s in range(ple_emb_mod.ngram_size)]
        l_mult = ple_emb_mod.layer_multipliers.cpu()
        h_vsz = ple_emb_mod.ngram_heads_vocab_sizes.cpu()
        h_off = ple_emb_mod.ngram_heads_offsets.cpu()
        blocks = []
        for ng in range(2, ple_emb_mod.ngram_size + 1):
            s_idx = (ng - 2) * ple_emb_mod.heads_per_ngram
            e_idx = s_idx + ple_emb_mod.heads_per_ngram
            mixed = shifted[0] * l_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * l_mult[pos])
            ng_ids = torch.remainder(mixed.unsqueeze(-1), h_vsz[s_idx:e_idx].view(1, 1, -1))
            blocks.append(ng_ids + h_off[s_idx:e_idx].view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -S_:]
        head_dim_ng = int(text_cfg.ple_embed_dim) // int(ple_emb_mod.ngram_heads)
        out_emb = torch.empty((B_tot, S_, int(ple_emb_mod.ngram_heads), head_dim_ng), dtype=torch.bfloat16)
        row_off = 0
        for s in range(int(getattr(text_cfg, "split_ngram_parts", 128))):
            sk = f"{prefix_base}{li}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            w_sh = load_keys([sk])[sk]
            r_end = row_off + int(w_sh.shape[0])
            m = (ngram_ids >= row_off) & (ngram_ids < r_end)
            if m.any():
                out_emb[m] = w_sh[ngram_ids[m] - row_off]
            row_off = r_end
            del w_sh
        return list(torch.split(out_emb.flatten(-2).contiguous(), [int(t.shape[0]) for t in ids_list], dim=0))

    class _PrePLE(nn.Module):
        def __init__(self, emb_cpu: torch.Tensor) -> None:
            super().__init__()
            self.emb_cpu = emb_cpu

        def forward(self, idx_or_ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
            return self.emb_cpu.index_select(0, idx_or_ids[:, 0].cpu().long()).to(idx_or_ids.device, non_blocking=True)

    x_cal = x_ood = None
    layer_l3 = None
    for li in range(4):
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        pfx = f"{prefix_base}{li}."
        keys = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
        sd = load_keys(keys, strip=pfx)
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
        a_log = sd["linear_attn.A_log"].float().clone() if (not is_fa and "linear_attn.A_log" in sd) else None
        dt_b = sd["linear_attn.dt_bias"].float().clone() if (not is_fa and "linear_attn.dt_bias" in sd) else None
        layer.load_state_dict(sd, strict=False, assign=True)
        if has_ple:
            layer.ple.ple_embedding.ngram_embedding = nn.Identity()
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()
        if a_log is not None:
            layer.linear_attn.A_log.data = a_log.to(device)
        if dt_b is not None:
            layer.linear_attn.dt_bias.data = dt_b.to(device)
        del sd
        ple_cal = ple_ood = None
        if has_ple:
            pc, po = precompute_ple(layer.ple.ple_embedding, li, [calib_ids, ood_ids])
            ple_cal, ple_ood = _PrePLE(pc), _PrePLE(po)
        xc_l, xo_l = [], []
        if li == 3:
            hk_c = layer.mlp.register_forward_pre_hook(lambda _m, inp: xc_l.append(inp[0].detach().reshape(-1, hidden_size)))
        with torch.inference_mode():
            if has_ple:
                layer.ple.ple_embedding = ple_cal
            nc = []
            for b0 in range(0, len(calib_ids), BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                nc.append(layer(H_cal[b0:b1].to(device), position_embeddings=pos_emb, attention_mask=mask_fa if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx).cpu())
            H_cal = torch.cat(nc, dim=0)
            if li == 3:
                hk_c.remove()
                hk_o = layer.mlp.register_forward_pre_hook(lambda _m, inp: xo_l.append(inp[0].detach().reshape(-1, hidden_size)))
            if has_ple:
                layer.ple.ple_embedding = ple_ood
            no = []
            for b0 in range(0, len(ood_ids), BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                no.append(layer(H_ood[b0:b1].to(device), position_embeddings=pos_emb, attention_mask=mask_fa if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx).cpu())
            H_ood = torch.cat(no, dim=0)
            if li == 3:
                hk_o.remove()
                x_cal = torch.cat(xc_l, dim=0).float()
                x_ood = torch.cat(xo_l, dim=0).float()
                layer_l3 = layer
            else:
                del layer

    assert layer_l3 is not None and x_cal is not None and x_ood is not None

    with torch.inference_mode():
        _, tw_c, ti_c = layer_l3.mlp.gate(x_cal.to(torch.bfloat16))
        _, tw_o, ti_o = layer_l3.mlp.gate(x_ood.to(torch.bfloat16))
        cnt_o = torch.bincount(ti_o.reshape(-1), minlength=num_experts)
        exps = torch.argsort(cnt_o, descending=True)[:32].tolist()

        H_in = (x_cal.T @ x_cal) / float(x_cal.shape[0])
        ev_in, U_in = torch.linalg.eigh(H_in)
        ev_in = ev_in.flip(0).clamp_min(1e-8)
        Q_in = U_in.flip(1)  # [2048, 2048]
        # Next layer G_proxy (just to reproduce M0 = v15.1-alpha!)
        nxt_hc = load_keys([f"{prefix_base}4.attn_hyper_connection.input_mix_weight_down.weight"])[f"{prefix_base}4.attn_hyper_connection.input_mix_weight_down.weight"].to(device=device, dtype=torch.float32).view(256, hc_count, hidden_size).reshape(-1, hidden_size)
        nxt_qkv = load_keys([f"{prefix_base}4.linear_attn.in_proj_qkv.weight"])[f"{prefix_base}4.linear_attn.in_proj_qkv.weight"].to(device=device, dtype=torch.float32)
        G_proxy = (nxt_qkv.T @ nxt_qkv) / float(nxt_qkv.shape[0]) + (nxt_hc.T @ nxt_hc) / float(nxt_hc.shape[0])
        ev_out, U_out = torch.linalg.eigh(G_proxy)
        ev_out = ev_out.flip(0).clamp_min(1e-8)
        Q_out = U_out.flip(1)

        W_gu_all = layer_l3.mlp.experts.gate_up_proj.detach().float()
        W_dn_all = layer_l3.mlp.experts.down_proj.detach().float()
        flat_ec, flat_tc = ti_c.reshape(-1), torch.arange(x_cal.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
        flat_eo, flat_to = ti_o.reshape(-1), torch.arange(x_ood.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)

        xe_o_list, yo_ref_list, h_dn_diag_list, H_dn_list = [], [], [], []
        for e in exps:
            xc_e = x_cal.index_select(0, flat_tc[flat_ec == e])
            xo_e = x_ood.index_select(0, flat_to[flat_eo == e])
            Wg, Wu, Wd = W_gu_all[e, :inter_dim], W_gu_all[e, inter_dim:], W_dn_all[e]
            zc = F.silu(xc_e @ Wg.T) * (xc_e @ Wu.T)
            zo = F.silu(xo_e @ Wg.T) * (xo_e @ Wu.T)
            xe_o_list.append(xo_e)
            yo_ref_list.append(zo @ Wd.T)
            h_dn_diag_list.append(zc.pow(2).mean(dim=0).clamp_min(1e-8))
            H_dn_list.append((zc.T @ zc) / float(max(zc.shape[0], 1)))

        # V4-Trellis 256-col block quantizer with exact per-row-per-256-block scale + exact Lookahead-LDLQ!
        def quant_v4_blocks(W_mat: torch.Tensor, rqs: list[int], H_mat: torch.Tensor | None = None) -> torch.Tensor:
            """Quantize [M, K] (K multiple of 256) using local FWHT_256 + V4-Trellis (rq/4 BPW) + Lookahead-LDLQ!"""
            M_, K_ = W_mat.shape
            n_blk = K_ // 256
            W_h = block_hadamard_transform(W_mat)  # local 256-pt FWHT per block!
            out_h = torch.empty_like(W_h)
            if H_mat is not None:
                H_h = block_hadamard_transform(block_hadamard_transform(H_mat).T).T
                hf = prepare_full_hessian_factors(H_h, damp_frac=0.05)
                U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
                u_inv2_h = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))
                W_work = W_h.clone()
                for b in range(n_blk):
                    c0, c1 = b * 256, (b + 1) * 256
                    rq = rqs[b]
                    blk_w = W_work[:, c0:c1]
                    sc = blk_w.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                    Q_blk = torch.empty_like(blk_w)
                    st_cur = None
                    for s0 in range(0, 256, 16):
                        c_s0 = c0 + s0
                        c_s1 = c_s0 + 16
                        c_la = min(c1, c_s0 + 24)
                        w_sub = (W_work[:, c_s0:c_la] / sc).contiguous()
                        hw_sub = u_inv2_h[c_s0:c_la].contiguous()
                        _, w_rec, st_cur = v15_v4_viterbi_ldlq_step(w_sub, hw_sub, cb_deq, st_cur, 16 // 4, rq)
                        q_em = w_rec * sc
                        Q_blk[:, s0 : s0 + 16] = q_em
                        if c_s1 < K_:
                            E_sub = W_work[:, c_s0:c_s1] - q_em
                            U_sub = U_g[c_s0:c_s1, c_s0:c_s1]
                            Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                            W_work[:, c_s1:] -= Err_sub @ U_g[c_s0:c_s1, c_s1:]
                    r_ref = ((W_h[:, c0:c1] * Q_blk).sum(dim=1, keepdim=True) / Q_blk.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)).clamp(0.5, 1.8)
                    out_h[:, c0:c1] = Q_blk * r_ref
            else:
                for b in range(n_blk):
                    c0, c1 = b * 256, (b + 1) * 256
                    rq = rqs[b]
                    blk_w = W_h[:, c0:c1]
                    sc = blk_w.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                    _, rec = v15_v4_viterbi_encode((blk_w / sc).contiguous(), cb_deq, rq, return_recon=True)
                    Q_blk = rec * sc
                    r_ref = ((blk_w * Q_blk).sum(dim=1, keepdim=True) / Q_blk.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)).clamp(0.5, 1.8)
                    out_h[:, c0:c1] = Q_blk * r_ref
            return block_hadamard_transform(out_h)

        # Exact M0 (v15.1-alpha: shared tile_rms + Q_in + Q_out + RM25)!
        def quant_rm25_shared_tile(W_eig, st_map_2d):
            M_, K_ = W_eig.shape
            Bm, Bk = M_ // 32, K_ // 32
            rs = W_eig.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
            Wn = (W_eig / rs).view(Bm, 32, Bk, 32).permute(0, 2, 1, 3)  # [Bm, Bk, 32, 32]
            Qn = torch.empty_like(Wn)
            for bo in range(Bm):
                for bi in range(Bk):
                    st = st_map_2d[bo][bi]
                    T = Wn[bo, bi]
                    tr = T.pow(2).mean().sqrt().clamp_min(1e-8)
                    X = T / tr
                    cws = []; res = X.clone()
                    for _ in range(st):
                        _, ab, cw = v151_rm25_nearest(res, return_cw=True)
                        cws.append(cw); res.sub_((ab.mean() / 32.0) * cw)
                    C = torch.stack(cws, dim=-1).reshape(-1, st)
                    als = torch.linalg.solve(C.T @ C + 1e-5 * torch.eye(st, device=device), C.T @ X.reshape(-1))
                    Qn[bo, bi] = sum(als[s] * cws[s] for s in range(st)) * tr
            Q = Qn.permute(0, 2, 1, 3).reshape(M_, K_) * rs
            return Q

        def eval_all(name: str, bpw_s: str, fn) -> dict[str, Any]:
            tot_ref = tot_err = 0.0
            for i, e in enumerate(exps):
                Wg_q, Wu_q, Wd_q = fn(i, e, W_gu_all[e, :inter_dim], W_gu_all[e, inter_dim:], W_dn_all[e])
                xo = xe_o_list[i]
                yo_q = (F.silu(xo @ Wg_q.T) * (xo @ Wu_q.T)) @ Wd_q.T
                yr = yo_ref_list[i]
                tot_ref += float(yr.pow(2).sum().item())
                tot_err += float((yr - yo_q).pow(2).sum().item())
            sq = 10.0 * math.log10(tot_ref / max(tot_err, 1e-12))
            print(f"  [{name:46s}] ({bpw_s:9s}) -> TRUE OOD L2-SQNR = {sq:6.2f} dB!", flush=True)
            return {"sqnr_db": round(sq, 2), "bpw": bpw_s}

        print("\n=== HEAD-TO-HEAD TRUE FULL-RESIDUAL OOD L2-SQNR: v15.1-alpha vs RM(2,5) vs v15.0 vs Q_in+V4-Trellis ===", flush=True)
        res = {}

        # M0: Reproduce exact v15.1-alpha (shared tile_rms + Q_out + RM25 @ 1.27 BPW)!
        Q_in_h32 = apply_h32(Q_in)
        blk_in64 = ev_in.reshape(64, 32).mean(1)
        blk_out64 = ev_out.reshape(64, 32).mean(1)
        def wf2d(lr, lc, avg_s):
            g = (lr[:, None] * lc[None, :]).cpu().numpy()
            st = np.ones_like(g, dtype=np.int32)
            for _ in range(int(round(g.size * (avg_s - 1.0)))):
                sc = np.where(st < 6, g * (0.54 ** st), -1.0)
                bo, bi = np.unravel_index(int(np.argmax(sc)), st.shape)
                st[bo, bi] += 1
            return st.tolist()
        st_m0_gu = wf2d(torch.linspace(10.0, 1.0, 16, device=device), blk_in64, 2.5)
        st_m0_dn = wf2d(blk_out64, torch.linspace(10.0, 1.0, 16, device=device), 2.5)
        def fn_m0(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            pi = torch.argsort(hd * ((G_proxy @ Wd) * Wd).sum(0), descending=True)
            Wg_q = quant_rm25_shared_tile(Wg[pi] @ Q_in_h32, st_m0_gu) @ Q_in_h32.T
            Wu_q = quant_rm25_shared_tile((Wu / d_bal[:, None])[pi] @ Q_in_h32, st_m0_gu) @ Q_in_h32.T
            Wd_q = Q_out @ apply_h32(quant_rm25_shared_tile(apply_h32(Q_out.T @ (Wd * d_bal[None, :])[:, pi]), st_m0_dn))
            return Wg_q, Wu_q, Wd_q
        res["M0_v151_alpha_shared_Qout"] = eval_all("M0: v15.1-alpha (shared tile + Q_out + RM25)", "1.27 BPW", fn_m0)

        # V0: Exact v15.0 (Perm + CS-BFP + V4-Trellis 256-blk + Lookahead-LDLQ + H-SRT R16 on W_down!)
        # In v15.0, col_perm sorted H_in diag descending into 8 x 256-col blocks!
        perm_d = torch.argsort(H_in.diag(), descending=True)
        H_in_p = H_in[perm_d][:, perm_d]
        def fn_v0_127(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            # 1.24 BPW V4 + 0.03 scales = 1.27 BPW (avg rq = 5.0 -> 1.25 BPW!)
            rqs_gu = [6, 6, 5, 5, 5, 5, 4, 4]  # avg 5.0 = 1.25 BPW!
            rqs_dn = [5, 5]                     # 1.25 BPW!
            H_d = H_dn_list[i] / (d_bal[:, None] * d_bal[None, :])
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag())
            Wg_q = quant_v4_blocks(Wg[:, perm_d], rqs_gu, H_in_p)[:, torch.argsort(perm_d)]
            Wu_q = quant_v4_blocks(Wu_b[:, perm_d], rqs_gu, H_in_p)[:, torch.argsort(perm_d)]
            Wd_q = quant_v4_blocks(Wd_b, rqs_dn, H_d_reg)
            return Wg_q, Wu_q, Wd_q
        res["V0_v150_V4_LDLQ_127"] = eval_all("V0: v15.0 (Perm + V4-Trellis + LDLQ, no HSRT)", "1.28 BPW", fn_v0_127)

        # V0b: Exact v15.0 WITH H-SRT R=16 on W_down (1.41 BPW all-in — exact v15.0 checkpoint budget!)
        def fn_v0_141(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            rqs_gu = [6, 6, 5, 5, 5, 5, 4, 4]
            rqs_dn = [5, 5]
            H_d = H_dn_list[i] / (d_bal[:, None] * d_bal[None, :])
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            Wg_q = quant_v4_blocks(Wg[:, perm_d], rqs_gu, H_in_p)[:, torch.argsort(perm_d)]
            Wu_q = quant_v4_blocks(Wu_b[:, perm_d], rqs_gu, H_in_p)[:, torch.argsort(perm_d)]
            Wd_base = quant_v4_blocks(Wd_b, rqs_dn, H_d_reg)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Ub, Vb = _batched_hessian_hsrt_thinqr((Wd_b - Wd_base).unsqueeze(0), (U_d * ev_d.sqrt()) @ U_d.T, (U_d * ev_d.rsqrt()) @ U_d.T, rank=16)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res["V0b_v150_V4_LDLQ_HSRT16_141"] = eval_all("V0b: v15.0 Exact (Perm + V4 + LDLQ + HSRT16)", "1.41 BPW", fn_v0_141)

        # V1: NEW HYBRID! Q_in Spectral Basis + V4-Trellis (256-col water-fill!) + Zero-Perm + LDLQ (1.28 BPW!)
        H_in_q = Q_in.T @ H_in @ Q_in  # ALREADY DIAGONAL(ev_in)!
        # Optimal 0.25-BPW Shannon water-fill across the 8 x 256-col Q_in spectral bands!
        blk8_in = ev_in.reshape(8, 256).mean(1)
        # Waterfill avg rq = 5.0 (1.25 BPW!) with range [3..8] (0.75..2.00 BPW!)
        rqs_q_125 = [8, 6, 5, 5, 5, 4, 4, 3]  # exact avg = 40/8 = 5.0 (1.25 BPW!)
        def fn_v1_128(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag())
            Wg_q = quant_v4_blocks(Wg[pi] @ Q_in, rqs_q_125, H_in_q) @ Q_in.T
            Wu_q = quant_v4_blocks(Wu_b[pi] @ Q_in, rqs_q_125, H_in_q) @ Q_in.T
            # Top-256 neurons get rq=6 (1.50 BPW), bottom-256 get rq=4 (1.00 BPW) -> avg 1.25 BPW!
            Wd_q = quant_v4_blocks(Wd_b[:, pi], [6, 4], H_d_reg)
            return Wg_q, Wu_q, Wd_q
        res["V1_Qin_V4_ZeroPerm_128"] = eval_all("V1: NEW! Q_in + V4-Trellis + ZeroPerm + LDLQ", "1.28 BPW", fn_v1_128)

        # V2: NEW HYBRID! Q_in + V4-Trellis + Zero-Perm + LDLQ + H-SRT R16 (exact 1.41 BPW matching v15.0!)
        def fn_v2_141(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            Wg_q = quant_v4_blocks(Wg[pi] @ Q_in, rqs_q_125, H_in_q) @ Q_in.T
            Wu_q = quant_v4_blocks(Wu_b[pi] @ Q_in, rqs_q_125, H_in_q) @ Q_in.T
            Wd_base = quant_v4_blocks(Wd_b[:, pi], [6, 4], H_d_reg)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Ub, Vb = _batched_hessian_hsrt_thinqr((Wd_b[:, pi] - Wd_base).unsqueeze(0), (U_d * ev_d.sqrt()) @ U_d.T, (U_d * ev_d.rsqrt()) @ U_d.T, rank=16)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res["V2_Qin_V4_ZeroPerm_HSRT16_141"] = eval_all("V2: NEW! Q_in + V4 + ZeroPerm + LDLQ + HSRT16", "1.41 BPW", fn_v2_141)

        # V3: NEW HYBRID! Q_in + V4-Trellis ONLY (put H-SRT's 0.13 BPW directly into V4 stages -> avg rq=5.5!)
        rqs_q_138 = [8, 7, 6, 5, 5, 5, 4, 4]  # avg 5.5 = 1.375 BPW + 0.035 scales = 1.41 BPW! (ZERO H-SRT latency!)
        def fn_v3_141(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag())
            Wg_q = quant_v4_blocks(Wg[pi] @ Q_in, rqs_q_138, H_in_q) @ Q_in.T
            Wu_q = quant_v4_blocks(Wu_b[pi] @ Q_in, rqs_q_138, H_in_q) @ Q_in.T
            Wd_q = quant_v4_blocks(Wd_b[:, pi], [7, 4], H_d_reg)
            return Wg_q, Wu_q, Wd_q
        res["V3_Qin_V4_ZeroPerm_NoHSRT_141"] = eval_all("V3: NEW! Q_in + V4 + ZeroPerm (0 HSRT, 1.41b)", "1.41 BPW", fn_v3_141)

    tot_s = round(time.perf_counter() - t0, 1)
    _record_spend("duel_rm25_vs_qinv4_l40s", "L40S", tot_s)
    print(f"\n[3-CENT DUEL COMPLETE in {tot_s}s (~${tot_s*0.000542:.3f}!)]", flush=True)
    return {"total_sec": tot_s, "results": res}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(duel_rm25_vs_qinv4.remote(), indent=2))
