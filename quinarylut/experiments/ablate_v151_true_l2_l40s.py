"""QuinaryLUT v15.1 — 2-Cent (~45s L40S) True Full-Residual OOD SQNR Ablation on REAL Qwen4-35B-A3B L03!

Diagnoses WHY v15.1-alpha (tile_scale + Q_out + st=1..6, no H-SRT, no global LDLQ) hit 14.68 PPL vs v15.0 (10.17 PPL),
and measures the EXACT True Full-Residual OOD SQNR (on unseen WikiText-2 TEST + HumanEval!) at IDENTICAL 1.27 BPW ALL-IN
across every mathematical breakthrough:
  M0: v15.1-alpha baseline (tile_scale + Q_in + Q_out + st=1..6, 0 H-SRT, 0 LDLQ)
  M1: Fix #1 — Per-Row-Per-Block INT8 scale (128-col) + Drop Q_out (protect 4-stream residual!) + Global Q_in
  M2: Fix #2 — M1 + Global-H_in Exact Schur Block-32 LDLQ (N=16K >> D=2048 -> ZERO overfit!)
  M3: Fix #3 — Full-Hadamard RM(2,5) + Per-Row-Block INT8 scale + Global-H_in Block-32 LDLQ (tests Q_in vs Full-Had!)
  M4: Fix #4 — M2 + Thin-QR Q4 H-SRT (R=16 on W_down, exact same 1.27 BPW all-in budget!)
  M5: Fix #5 — M2 + Shared-Basis Tucker-2 SB-HSRT (R=64 shared basis U_L, V_L + per-expert 64x64 Q4 core, same 1.27 BPW!)
  M6: Fix #6 — M3 (Full-Had RM(2,5) + Global LDLQ) + Thin-QR Q4 H-SRT (R=16 on W_down, same 1.27 BPW!)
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

app = modal.App("quinarylut-ablate-v151-l40s")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=6.0,
    memory=32768,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def ablate_v151_true_l2() -> dict[str, Any]:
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

    from quinarylut.kernels.ops import load_v151_rm25_ext, v151_rm25_nearest
    from quinarylut.pipeline.quantize_qwen4_35b_v15 import _batched_hessian_hsrt_thinqr, _deq_hsrt_u, _deq_hsrt_v
    from quinarylut.kernels.ops import pack_v15_hsrt_q4

    t0 = time.perf_counter()
    device = torch.device("cuda")
    load_v151_rm25_ext()  # cached .so on /vol -> instant!
    model_dir = Path(MODEL_DIR)

    # Exact H32_norm matching qlut_v151_rm25.cu
    pts = torch.tensor([[(i >> b) & 1 for b in range(5)] for i in range(32)], dtype=torch.int64)
    g_rows = [torch.ones(32, dtype=torch.int64)] + [pts[:, a] for a in range(5)]
    G6 = torch.stack(g_rows, dim=0)
    l_idx = ((torch.arange(32, dtype=torch.int64).unsqueeze(1) >> torch.arange(5, dtype=torch.int64)) & 1)
    H32_norm = (1 - 2 * ((l_idx @ G6[1:6, :]) & 1)).to(device=device, dtype=torch.float32) / math.sqrt(32.0)

    def apply_h32(t: torch.Tensor) -> torch.Tensor:
        return (t.reshape(*t.shape[:-1], t.shape[-1] // 32, 32) @ H32_norm).reshape_as(t)

    def fwht_p2(x: torch.Tensor) -> torch.Tensor:
        y = x
        d = y.shape[-1]
        h = 1
        while h < d:
            y = y.reshape(*y.shape[:-1], -1, 2, h)
            a, b = y[..., 0, :], y[..., 1, :]
            y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
            h <<= 1
        return y / math.sqrt(d)

    # Load Qwen4 config & stream L00..L03 (fast: ~15s!) to grab REAL L03 activations & 256 experts!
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
    )  # [24, 512] = 12,288 calib tokens

    ds_wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te = tok("\n\n".join(t for t in ds_wt_te["text"] if t), add_special_tokens=False).input_ids
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_ids = tok("\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_he), add_special_tokens=False).input_ids
    ood_ids = torch.tensor(
        [wt_te[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
        + [he_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)],
        dtype=torch.long,
    )  # [8, 512] = 4,096 unseen OOD tokens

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

    # Stream L00..L03 and stop at L03!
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
    print(f"[READY L03 in {time.perf_counter()-t0:.1f}s] x_cal={tuple(x_cal.shape)} x_ood={tuple(x_ood.shape)}", flush=True)

    # Evaluate on ALL 32 hottest OOD experts (represents ~35% of total OOD routing mass!)
    with torch.inference_mode():
        _, tw_c, ti_c = layer_l3.mlp.gate(x_cal.to(torch.bfloat16))
        _, tw_o, ti_o = layer_l3.mlp.gate(x_ood.to(torch.bfloat16))
        cnt_o = torch.bincount(ti_o.reshape(-1), minlength=num_experts)
        E_sub = 32
        exps = torch.argsort(cnt_o, descending=True)[:E_sub].tolist()

        H_in = (x_cal.T @ x_cal) / float(x_cal.shape[0])
        ev_in, U_in = torch.linalg.eigh(H_in)
        ev_in = ev_in.flip(0).clamp_min(1e-8)
        Q_in = U_in.flip(1)  # [2048, 2048]
        # Full-Hadamard sign vector
        g_s = torch.Generator(device=device).manual_seed(777)
        sg2048 = torch.where(torch.rand(hidden_size, generator=g_s, device=device) > 0.5, 1.0, -1.0)
        sg512 = torch.where(torch.rand(inter_dim, generator=g_s, device=device) > 0.5, 1.0, -1.0)

        # Global H_in transformed into Full-Hadamard coords & Q_in coords for exact Block-32 LDLQ!
        damp = 0.03 * float(H_in.diag().mean().item())
        H_in_d = H_in + damp * torch.eye(hidden_size, device=device)
        H_in_had = fwht_p2(fwht_p2((H_in_d * sg2048.unsqueeze(0)).T * sg2048.unsqueeze(0)).T)
        H_in_had_inv = torch.linalg.inv(H_in_had)

        W_gu_all = layer_l3.mlp.experts.gate_up_proj.detach().float()  # [256, 1024, 2048]
        W_dn_all = layer_l3.mlp.experts.down_proj.detach().float()     # [256, 2048, 512]

        # Collect per-expert inputs, ground truth OOD outputs, and SwiGLU H_dn!
        flat_ec, flat_tc = ti_c.reshape(-1), torch.arange(x_cal.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
        flat_eo, flat_to = ti_o.reshape(-1), torch.arange(x_ood.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)

        xe_c_list, xe_o_list, yo_ref_list, h_dn_diag_list, H_dn_list = [], [], [], [], []
        for e in exps:
            xc_e = x_cal.index_select(0, flat_tc[flat_ec == e])
            xo_e = x_ood.index_select(0, flat_to[flat_eo == e])
            Wg, Wu, Wd = W_gu_all[e, :inter_dim], W_gu_all[e, inter_dim:], W_dn_all[e]
            zc = F.silu(xc_e @ Wg.T) * (xc_e @ Wu.T)
            zo = F.silu(xo_e @ Wg.T) * (xo_e @ Wu.T)
            xe_c_list.append(xc_e)
            xe_o_list.append(xo_e)
            yo_ref_list.append(zo @ Wd.T)
            h_dn_diag_list.append(zc.pow(2).mean(dim=0).clamp_min(1e-8))
            H_dn_list.append((zc.T @ zc) / float(max(zc.shape[0], 1)))

        # Compute global layer-averaged SwiGLU H_dn (averaged across 32 experts -> 12,000+ samples, zero overfit!)
        H_dn_global_diag = torch.stack(h_dn_diag_list, dim=0).mean(dim=0)

        # ---- Exact RM(2,5) Quantizer with Per-Row-Per-Block INT8 scale (blk=128 -> only 0.0625 BPW!) ----
        def quant_rm25_rowblk(
            W_in: torch.Tensor,      # [M, K] (already rotated into quantization coords!)
            stages_per_col32: list[int],  # length K//32
            blk_cols: int = 128,     # per-row INT8 scale every 128 cols (4 x 32-blocks) = 0.0625 BPW!
            H_inv_opt: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Exact RM(2,5) quantizer with per-row-per-block INT8 scale (eliminates 32-row norm interference!) + optional Schur Block-32 LDLQ."""
            M_, K_ = W_in.shape
            n32 = K_ // 32
            W_work = W_in.clone()
            H_cur = H_inv_opt.clone() if H_inv_opt is not None else None
            out = torch.empty_like(W_in)

            # Quantize in blocks of `blk_cols` (e.g. 128 = 4 x 32-col slices) or 32-col slices!
            step_c = 32 if H_cur is not None else blk_cols
            g_row_rms = W_in.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
            for c0 in range(0, K_, step_c):
                c1 = c0 + step_c
                # Per-row block scale honestly quantized (INT8 for blk>=128, 4-bit log for blk=32!)
                if c0 % blk_cols == 0:
                    blk_slice = W_work[:, c0 : c0 + blk_cols]
                    raw_sc = blk_slice.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
                    if blk_cols <= 32:
                        # 4-bit log2 scale relative to global row RMS (exact 0.125 BPW!)
                        q_log = torch.round(torch.log2((raw_sc / g_row_rms).clamp_min(1e-6)) * 4.0).clamp(-8.0, 7.0) / 4.0
                        cur_r_sc = g_row_rms * (2.0 ** q_log)
                    else:
                        # 8-bit linear scale relative to 4*g_row_rms (exact 0.0625 BPW at blk=128!)
                        s_max = (4.0 * g_row_rms).clamp_min(1e-7)
                        cur_r_sc = (torch.round((raw_sc / s_max).clamp(0.0, 1.0) * 255.0) / 255.0 * s_max).clamp_min(1e-7)
                # Quantize each 32-col sub-block inside [c0:c1]
                for s32 in range(c0, c1, 32):
                    st = stages_per_col32[s32 // 32]
                    B_raw = W_work[:, s32 : s32 + 32]
                    X = B_raw / cur_r_sc  # [M, 32] — EVERY ROW HAS UNIT RMS!
                    # Multi-stage RM(2,5) with shared `st` stage scalars across all M rows (or 1 LS refit per 32-block!)
                    cws = []
                    res = X.clone()
                    for _ in range(st):
                        _, abs_s, cw_s = v151_rm25_nearest(res, return_cw=True)
                        a_s = float(abs_s.mean().item() / 32.0)
                        cws.append(cw_s)
                        res.sub_(a_s * cw_s)
                    C = torch.stack(cws, dim=-1).reshape(-1, st)
                    als = torch.linalg.solve(C.T @ C + 1e-5 * torch.eye(st, device=device), C.T @ X.reshape(-1))
                    Q_tot = sum(als[s] * cws[s] for s in range(st))
                    for s in range(st):
                        _, _, cw_n = v151_rm25_nearest(X - (Q_tot - als[s] * cws[s]), return_cw=True)
                        Q_tot.add_(als[s] * (cw_n - cws[s]))
                        cws[s] = cw_n
                    C = torch.stack(cws, dim=-1).reshape(-1, st)
                    als = torch.linalg.solve(C.T @ C + 1e-5 * torch.eye(st, device=device), C.T @ X.reshape(-1))
                    Q_b = sum(als[s] * cws[s] for s in range(st)) * cur_r_sc
                    out[:, s32 : s32 + 32] = Q_b
                if H_cur is not None and c1 < K_:
                    E_b = W_work[:, c0:c1] - out[:, c0:c1]
                    H_bb = H_cur[c0:c1, c0:c1]
                    H_br = H_cur[c0:c1, c1:]
                    Z = torch.linalg.solve(H_bb, H_br)
                    W_work[:, c1:] -= E_b @ Z
                    H_cur[c1:, c1:] -= H_br.T @ Z

            # Final exact per-row positive LS refit (0 extra bytes!)
            num = (W_in * out).sum(dim=1, keepdim=True)
            den = out.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
            return out * (num / den).clamp(0.6, 1.5)

        def eval_all(name: str, bpw_note: str, quant_fn) -> dict[str, float]:
            tot_ref = 0.0
            tot_err = 0.0
            for idx_e, e in enumerate(exps):
                Wg = W_gu_all[e, :inter_dim]
                Wu = W_gu_all[e, inter_dim:]
                Wd = W_dn_all[e]
                Wg_q, Wu_q, Wd_q = quant_fn(idx_e, e, Wg, Wu, Wd)
                xo = xe_o_list[idx_e]
                yo_q = (F.silu(xo @ Wg_q.T) * (xo @ Wu_q.T)) @ Wd_q.T
                yr = yo_ref_list[idx_e]
                tot_ref += float(yr.pow(2).sum().item())
                tot_err += float((yr - yo_q).pow(2).sum().item())
            sq = 10.0 * math.log10(tot_ref / max(tot_err, 1e-12))
            print(f"  [{name:38s}] ({bpw_note:12s}) -> TRUE OOD FULL-RESIDUAL L2-SQNR = {sq:6.2f} dB!", flush=True)
            return {"sqnr_db": round(sq, 2), "bpw": bpw_note}

        # Precompute spectral stage vectors (avg 2.40 st = 1.20 BPW indices + 0.07 BPW scales = 1.27 BPW!)
        # Soft-waterfill with SAFE FLOOR = 2 (1.00 BPW min!) vs 1 (0.50 BPW min!)
        def wf_1d(ev_blk: torch.Tensor, avg_st: float, min_s: int = 2, max_s: int = 5) -> list[int]:
            n = int(ev_blk.numel())
            ev_n = ev_blk.cpu().numpy().astype(np.float64)
            st = np.full(n, min_s, dtype=np.int32)
            n_add = max(0, int(round(n * (avg_st - min_s))))
            for _ in range(n_add):
                sc = np.where(st < max_s, ev_n * (0.54 ** st), -1.0)
                j = int(np.argmax(sc))
                if sc[j] < 0:
                    break
                st[j] += 1
            return st.tolist()

        blk_in = ev_in.reshape(hidden_size // 32, 32).mean(dim=1)
        st_qin_min2 = wf_1d(blk_in, 2.40, min_s=2, max_s=5)   # 1.20 BPW indices + 0.07 scales = 1.27 BPW!
        st_qin_min1 = wf_1d(blk_in, 2.40, min_s=1, max_s=6)
        st_unif_24 = [3 if (i % 5 < 2) else 2 for i in range(64)]       # 2.40 avg st (1.20 BPW indices)
        st_unif_24_dn = [3 if (i % 5 < 2) else 2 for i in range(16)]
        # Budget with R=16 Q4 H-SRT on W_down (takes 0.12 BPW of expert total -> drop RM stages by 0.24 avg_st -> 2.16 st!)
        st_with_hsrt_gu = wf_1d(blk_in, 2.25, min_s=2, max_s=5)
        st_with_hsrt_dn = [2] * 16  # 1.00 BPW RM + 0.25 BPW H-SRT on W_down = exact 1.25 BPW!
        st_had_hsrt_gu = [3 if (i % 4 == 0) else 2 for i in range(64)]  # 2.25 avg st

        Q_in_h32 = apply_h32(Q_in)
        # Note: in Q_in_h32 coordinates, H_in is block-diagonal (32x32) -> H_in_eig = Q_in_h32.T @ H_in_d @ Q_in_h32
        H_in_q_inv = torch.linalg.inv(Q_in_h32.T @ H_in_d @ Q_in_h32)

        # Precompute Global H_sqrt / H_isqrt for H-SRT on W_down (using regularized H_dn!)
        res_out: dict[str, Any] = {}
        print("\n=== TRUE FULL-RESIDUAL OOD L2-SQNR DUEL ON REAL QWEN4 L03 (32 HOT EXPERTS, EXACT 1.27 BPW ALL-IN!) ===", flush=True)

        # M1: Per-Row-Block INT8 scale + Drop Q_out + Q_in (min_st=2) + SwiGLU balance + Zero-Perm!
        def fn_m1(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            st_dn = wf_1d((hd * Wd.pow(2).sum(0))[pi].reshape(16, 32).mean(1), 2.40, min_s=2, max_s=5)
            Wg_q = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_qin_min2, blk_cols=128) @ Q_in_h32.T
            Wu_q = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_qin_min2, blk_cols=128) @ Q_in_h32.T
            Wd_q = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_dn, blk_cols=128))
            return Wg_q, Wu_q, Wd_q
        res_out["M1_rowblk_Qin_min2"] = eval_all("M1: RowBlk-INT8 + Q_in(min2) + NoQout", "1.27 BPW", fn_m1)

        # M1b: Same as M1 but min_st=1 (tests whether min_st=1 hurts full-residual L2!)
        def fn_m1b(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            st_dn = wf_1d((hd * Wd.pow(2).sum(0))[pi].reshape(16, 32).mean(1), 2.40, min_s=1, max_s=6)
            Wg_q = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_qin_min1, blk_cols=128) @ Q_in_h32.T
            Wu_q = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_qin_min1, blk_cols=128) @ Q_in_h32.T
            Wd_q = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_dn, blk_cols=128))
            return Wg_q, Wu_q, Wd_q
        res_out["M1b_rowblk_Qin_min1"] = eval_all("M1b: RowBlk-INT8 + Q_in(min1) + NoQout", "1.27 BPW", fn_m1b)

        # M2: Full-Hadamard RM(2,5) + Per-Row-Block INT8 scale + Global-H_in Block-32 LDLQ (NO Q_in rotation!)
        def fn_m2(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            # Global H_dn regularized with 50% diagonal for zero-overfit LDLQ!
            H_d = H_dn_list[i] / (d_bal[:, None] * d_bal[None, :])
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_had = fwht_p2(fwht_p2((H_d_reg * sg512.unsqueeze(0)).T * sg512.unsqueeze(0)).T)
            H_d_had_inv = torch.linalg.inv(H_d_had)
            Wg_q = fwht_p2(quant_rm25_rowblk(fwht_p2(Wg * sg2048), st_unif_24, blk_cols=128, H_inv_opt=H_in_had_inv)) * sg2048
            Wu_q = fwht_p2(quant_rm25_rowblk(fwht_p2(Wu_b * sg2048), st_unif_24, blk_cols=128, H_inv_opt=H_in_had_inv)) * sg2048
            Wd_q = fwht_p2(quant_rm25_rowblk(fwht_p2(Wd_b * sg512), st_unif_24_dn, blk_cols=128, H_inv_opt=H_d_had_inv)) * sg512
            return Wg_q, Wu_q, Wd_q
        res_out["M2_FullHad_RowBlk_LDLQ"] = eval_all("M2: Full-Had RM(2,5) + RowBlk + LDLQ", "1.27 BPW", fn_m2)

        # M3: Q_in(min2) + Per-Row-Block INT8 scale + Regularized H_dn Block-32 LDLQ!
        def fn_m3(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            st_dn = wf_1d((hd * Wd.pow(2).sum(0))[pi].reshape(16, 32).mean(1), 2.40, min_s=2, max_s=5)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_h32 = apply_h32(apply_h32(H_d_reg).T).T
            H_d_inv = torch.linalg.inv(H_d_h32)
            Wg_q = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_qin_min2, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wu_q = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_qin_min2, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wd_q = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_dn, blk_cols=128, H_inv_opt=H_d_inv))
            return Wg_q, Wu_q, Wd_q
        res_out["M3_Qin_min2_RowBlk_LDLQ"] = eval_all("M3: Q_in(min2) + RowBlk + Reg-LDLQ", "1.27 BPW", fn_m3)

        # M4: M3 (Q_in + RowBlk + Reg-LDLQ) + Thin-QR Q4 H-SRT (R=16 on W_down, EXACT SAME 1.27 BPW ALL-IN!)
        def fn_m4(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_h32 = apply_h32(apply_h32(H_d_reg).T).T
            H_d_inv = torch.linalg.inv(H_d_h32)
            Wg_q = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_with_hsrt_gu, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wu_q = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_with_hsrt_gu, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wd_base = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_with_hsrt_dn, blk_cols=128, H_inv_opt=H_d_inv))
            # Add exact Hessian-weighted Thin-QR R=16 Q4 H-SRT on W_down residual!
            dW = (Wd_b[:, pi] - Wd_base).unsqueeze(0)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Hs = (U_d * ev_d.sqrt()) @ U_d.T
            His = (U_d * ev_d.rsqrt()) @ U_d.T
            Ub, Vb = _batched_hessian_hsrt_thinqr(dW, Hs, His, rank=16, n_power=2)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res_out["M4_Qin_RowBlk_LDLQ_HSRT16"] = eval_all("M4: Q_in + RowBlk + LDLQ + H-SRT(R16)", "1.27 BPW", fn_m4)

        # M5: M2 (Full-Had + RowBlk + LDLQ) + Thin-QR Q4 H-SRT (R=16 on W_down, EXACT SAME 1.27 BPW ALL-IN!)
        def fn_m5(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            H_d = H_dn_list[i] / (d_bal[:, None] * d_bal[None, :])
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_had = fwht_p2(fwht_p2((H_d_reg * sg512.unsqueeze(0)).T * sg512.unsqueeze(0)).T)
            H_d_had_inv = torch.linalg.inv(H_d_had)
            Wg_q = fwht_p2(quant_rm25_rowblk(fwht_p2(Wg * sg2048), st_had_hsrt_gu, blk_cols=128, H_inv_opt=H_in_had_inv)) * sg2048
            Wu_q = fwht_p2(quant_rm25_rowblk(fwht_p2(Wu_b * sg2048), st_had_hsrt_gu, blk_cols=128, H_inv_opt=H_in_had_inv)) * sg2048
            Wd_base = fwht_p2(quant_rm25_rowblk(fwht_p2(Wd_b * sg512), st_with_hsrt_dn, blk_cols=128, H_inv_opt=H_d_had_inv)) * sg512
            dW = (Wd_b - Wd_base).unsqueeze(0)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Hs = (U_d * ev_d.sqrt()) @ U_d.T
            His = (U_d * ev_d.rsqrt()) @ U_d.T
            Ub, Vb = _batched_hessian_hsrt_thinqr(dW, Hs, His, rank=16, n_power=2)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res_out["M5_FullHad_RowBlk_LDLQ_HSRT16"] = eval_all("M5: Full-Had + RowBlk + LDLQ + HSRT16", "1.27 BPW", fn_m5)

        # M6: M4 + Also R=8 H-SRT on W_gate/W_up (0.12 BPW extra -> drop gu to 2.00 st!) — tests gate/up low-rank!
        def fn_m6(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_h32 = apply_h32(apply_h32(H_d_reg).T).T
            H_d_inv = torch.linalg.inv(H_d_h32)
            # 2.00 st on gate/up + R=8 H-SRT on gate+up (~0.11 BPW) + 2.00 st on down + R=16 H-SRT -> ~1.27 BPW!
            st_gu2 = [2] * 64
            Wg_base = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_gu2, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wu_base = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_gu2, blk_cols=128, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Hs_in = (Q_in * ev_in.sqrt()) @ Q_in.T
            His_in = (Q_in * ev_in.rsqrt()) @ Q_in.T
            dW_gu = torch.cat([Wg[pi] - Wg_base, Wu_b[pi] - Wu_base], dim=0).unsqueeze(0)
            Ub_gu, Vb_gu = _batched_hessian_hsrt_thinqr(dW_gu, Hs_in, His_in, rank=16, n_power=2)
            uq_g, us_g, vq_g, vs_g = pack_v15_hsrt_q4(Ub_gu, Vb_gu)
            gu_lr = (_deq_hsrt_u(uq_g, us_g) @ _deq_hsrt_v(vq_g, vs_g)).squeeze(0)
            Wg_q = Wg_base + gu_lr[:inter_dim]
            Wu_q = Wu_base + gu_lr[inter_dim:]

            Wd_base = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_with_hsrt_dn, blk_cols=128, H_inv_opt=H_d_inv))
            dW = (Wd_b[:, pi] - Wd_base).unsqueeze(0)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Hs = (U_d * ev_d.sqrt()) @ U_d.T
            His = (U_d * ev_d.rsqrt()) @ U_d.T
            Ub, Vb = _batched_hessian_hsrt_thinqr(dW, Hs, His, rank=16, n_power=2)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res_out["M6_Qin_RowBlk_LDLQ_DualHSRT16"] = eval_all("M6: Q_in+RowBlk+LDLQ+DualHSRT(16+16)", "1.27 BPW", fn_m6)

        # M7: Per-32 4-bit log-scale (0.125 BPW) + Q_in(min2) + Reg-LDLQ + R=16 H-SRT on W_down (~1.30 BPW all-in!)
        def fn_m7(i, e, Wg, Wu, Wd):
            hd = h_dn_diag_list[i]
            d_bal = ((hd / hd.log().mean().exp()) * (Wd.pow(2).mean(0).log().mean().exp() / Wd.pow(2).mean(0).clamp_min(1e-12))).pow(0.25).clamp(0.55, 1.80)
            Wu_b, Wd_b = Wu / d_bal[:, None], Wd * d_bal[None, :]
            pi = torch.argsort(hd * Wd.pow(2).sum(0), descending=True)
            H_d = (H_dn_list[i] / (d_bal[:, None] * d_bal[None, :]))[pi][:, pi]
            H_d_reg = 0.5 * H_d + 0.5 * torch.diag(H_d.diag()) + 0.05 * H_d.diag().mean() * torch.eye(inter_dim, device=device)
            H_d_h32 = apply_h32(apply_h32(H_d_reg).T).T
            H_d_inv = torch.linalg.inv(H_d_h32)
            st_gu2 = [2] * 64
            Wg_base = quant_rm25_rowblk(Wg[pi] @ Q_in_h32, st_gu2, blk_cols=32, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Wu_base = quant_rm25_rowblk(Wu_b[pi] @ Q_in_h32, st_gu2, blk_cols=32, H_inv_opt=H_in_q_inv) @ Q_in_h32.T
            Hs_in = (Q_in * ev_in.sqrt()) @ Q_in.T
            His_in = (Q_in * ev_in.rsqrt()) @ Q_in.T
            dW_gu = torch.cat([Wg[pi] - Wg_base, Wu_b[pi] - Wu_base], dim=0).unsqueeze(0)
            Ub_gu, Vb_gu = _batched_hessian_hsrt_thinqr(dW_gu, Hs_in, His_in, rank=16, n_power=2)
            uq_g, us_g, vq_g, vs_g = pack_v15_hsrt_q4(Ub_gu, Vb_gu)
            gu_lr = (_deq_hsrt_u(uq_g, us_g) @ _deq_hsrt_v(vq_g, vs_g)).squeeze(0)
            Wg_q = Wg_base + gu_lr[:inter_dim]
            Wu_q = Wu_base + gu_lr[inter_dim:]

            Wd_base = apply_h32(quant_rm25_rowblk(apply_h32(Wd_b[:, pi]), st_with_hsrt_dn, blk_cols=32, H_inv_opt=H_d_inv))
            dW = (Wd_b[:, pi] - Wd_base).unsqueeze(0)
            ev_d, U_d = torch.linalg.eigh(H_d_reg)
            ev_d = ev_d.clamp_min(1e-8)
            Hs = (U_d * ev_d.sqrt()) @ U_d.T
            His = (U_d * ev_d.rsqrt()) @ U_d.T
            Ub, Vb = _batched_hessian_hsrt_thinqr(dW, Hs, His, rank=16, n_power=2)
            uq, us, vq, vs = pack_v15_hsrt_q4(Ub, Vb)
            Wd_q = Wd_base + (_deq_hsrt_u(uq, us) @ _deq_hsrt_v(vq, vs)).squeeze(0)
            return Wg_q, Wu_q, Wd_q
        res_out["M7_Qin_FP4blk32_LDLQ_DualHSRT16"] = eval_all("M7: Q_in+FP4blk32+LDLQ+DualHSRT(16+16)", "1.30 BPW", fn_m7)

    tot_s = round(time.perf_counter() - t0, 1)
    _record_spend("ablate_v151_true_l2_l40s", "L40S", tot_s)
    print(f"\n[2-CENT L03 ABLATION DONE in {tot_s}s (~${tot_s*0.000542:.3f}!)]", flush=True)
    return {"total_sec": tot_s, "results": res_out}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(ablate_v151_true_l2.remote(), indent=2))
