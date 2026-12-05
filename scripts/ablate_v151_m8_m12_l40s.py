"""QuinaryLUT v15.1-ULTRA — Fast L00..L05 OOD Ablation of NEW Pure-Math 0-Train Breakthroughs (M8-M12)!

Tests 5 brand-new ZERO-byte, ZERO-FLOP, ZERO-training pure-math upgrades ON TOP of M1..M7 (at 1.44 BPW):
  - B0  : M1..M7 Baseline (DN Q4-GPTQ + SC-TP(x_q) + h_e_blk + Hybrid Q3/Q4+V4 + Single-Lambda CL-CLEF)
  - +M8 : Exact Pre-MLP H_mid Closed-Loop Recovery (into DN out_proj BEFORE Q4-GPTQ & QSA o_proj W8!) + Multi-Lambda sh_down CL-CLEF
  - +M9 : Exact Val-Gated Router Gate Calibration (RG-Q: dW_gate aligning x_mlp_q routing -> x_mlp_bf16 routing, 0 B, 0 FLOPs!)
  - +M10: End-to-End SC-TP v2 (W_down* targets TRUE BF16 expert output z_bf(x_bf16) instead of z_bf(x_q), 0 B, 0 FLOPs!)
  - +M11: Fused Trajectory-Healed Q_in_T (absorbs val-gated linear healer M_heal into existing [2048,2048] W8 Q_in_T_i8, 0 B, 0 FLOPs!)
  - +M12: Reverse-Block LDLQ on W_down (quantize low-rate b=1 first & diffuse big error into high-rate b=0!)
Evaluated strictly on UNSEEN WikiText-2 TEST (32x512) cumulative 6-layer cosine & SQNR (L00..L05)!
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-ablate-v151-m8-m12")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
V15HF_DIR = f"{VOL_PATH}/qwen4_35b_v15_hf"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def run_ablation_m8_m12(n_layers: int = 6, target_bpw: float = 1.44) -> dict[str, Any]:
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
        load_v15_v4moe_ext,
        pack_v4_cb_int8,
        pack_w8a16_row,
        v15_v4_viterbi_ldlq_step,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    v15hf_dir = Path(V15HF_DIR)
    load_v15_v4moe_ext()
    print(f"[GPU] {torch.cuda.get_device_name(0)} | M8-M12 0-Train Math Ablation (L00..L{n_layers-1:02d}, {target_bpw} BPW)", flush=True)

    LL4_SCALE = 2.73256 / 127.0
    LL3_SCALE = 2.1519 / 127.0
    LL4_GRID = torch.tensor([-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127], dtype=torch.float32, device=device) * LL4_SCALE
    LL4_MIDS = 0.5 * (LL4_GRID[:-1] + LL4_GRID[1:])
    LL3_GRID = torch.tensor([-127, -79, -45, -14, 14, 45, 79, 127], dtype=torch.float32, device=device) * LL3_SCALE
    LL3_MIDS = 0.5 * (LL3_GRID[:-1] + LL3_GRID[1:])
    LL4_RMS = float(LL4_GRID.pow(2).mean().sqrt().item())
    LL3_RMS = float(LL3_GRID.pow(2).mean().sqrt().item())

    hf_idx = json.loads((v15hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with safe_open(str(v15hf_dir / hf_idx["weight_map"]["v15_cb_4d_q10"]), framework="pt", device="cpu") as f:
        cb_f32_canon = f.get_tensor("v15_cb_4d_q10").to(device=device, dtype=torch.float32).contiguous()
    _, cb_scale_canon, cb_deq_canon = pack_v4_cb_int8(cb_f32_canon)
    cb_deq_canon = cb_deq_canon.to(device=device, dtype=torch.float32).contiguous()
    c_rms_canon = float(cb_deq_canon.pow(2).mean().sqrt().item())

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

    wmap: dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    prefix_base = "model.language_model.layers."

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    SEQ_LEN, BS_CAL, N_TEST = 512, 8, 32
    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr = tok("\n\n".join(t for t in ds_wt_tr["text"][:14000] if t), add_special_tokens=False).input_ids
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_ids = tok("\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ids = tok("\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm.select(range(800))), add_special_tokens=False).input_ids
    while len(wt_tr) < 32 * SEQ_LEN:
        wt_tr = wt_tr + wt_tr
    while len(mbpp_ids) < 16 * SEQ_LEN:
        mbpp_ids = mbpp_ids + mbpp_ids
    while len(gsm_ids) < 16 * SEQ_LEN:
        gsm_ids = gsm_ids + gsm_ids

    cal_seqs = (
        [wt_tr[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(24)]
        + [mbpp_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(12)]
        + [gsm_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(12)]
        + [wt_tr[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(24, 32)]
        + [mbpp_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(12, 16)]
        + [gsm_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(12, 16)]
    )
    calib_ids = torch.tensor(cal_seqs, dtype=torch.long)
    ds_wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te = tok("\n\n".join(t for t in ds_wt_te["text"] if t), add_special_tokens=False).input_ids
    test_ids = torch.tensor([wt_te[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(N_TEST)], dtype=torch.long)

    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    pos_3d = torch.arange(SEQ_LEN, device=device, dtype=torch.long).view(1, 1, -1).expand(3, BS_CAL, -1)
    dummy = torch.zeros((BS_CAL, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
    pos_cal = rot(dummy, pos_3d)
    mask_cal = create_compression_mask(
        config=text_cfg, inputs_embeds=dummy,
        attention_mask=torch.ones((BS_CAL, SEQ_LEN), dtype=torch.long, device=device), cache=None,
    )
    if mask_cal is None:
        mask_cal = torch.arange(SEQ_LEN + 1, dtype=torch.long, device=device).unsqueeze(0).expand(BS_CAL, -1).contiguous()
    del dummy

    emb_w = load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    H0_cal = F.embedding(calib_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    H0_test = F.embedding(test_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    del emb_w

    @torch.inference_mode()
    def precompute_ple(ple_emb_mod: nn.Module, li: int, ids_list: list[torch.Tensor]) -> list[torch.Tensor]:
        all_ids = torch.cat(ids_list, dim=0).long()
        B_tot, S_ = all_ids.shape
        prev_ctx = all_ids.new_full((B_tot, ple_emb_mod.context_len), ple_emb_mod.eos_token_id)
        tok_hist = torch.cat([prev_ctx, all_ids], dim=-1)
        shifted = [ple_emb_mod._shift_right_ignore_eos(tok_hist, s) for s in range(ple_emb_mod.ngram_size)]
        l_mult, h_vsz, h_off = ple_emb_mod.layer_multipliers.cpu(), ple_emb_mod.ngram_heads_vocab_sizes.cpu(), ple_emb_mod.ngram_heads_offsets.cpu()
        blocks = []
        for ng in range(2, ple_emb_mod.ngram_size + 1):
            s_idx, e_idx = (ng - 2) * ple_emb_mod.heads_per_ngram, (ng - 1) * ple_emb_mod.heads_per_ngram
            mixed = shifted[0] * l_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * l_mult[pos])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), h_vsz[s_idx:e_idx].view(1, 1, -1)) + h_off[s_idx:e_idx].view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -S_:]
        out_emb = torch.empty((B_tot, S_, int(ple_emb_mod.ngram_heads), int(text_cfg.ple_embed_dim) // int(ple_emb_mod.ngram_heads)), dtype=torch.bfloat16)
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

    def run_layer_states(layer: nn.Module, li: int, H_in_cpu: torch.Tensor, ple_buf: _PrePLE | None) -> torch.Tensor:
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        if has_ple and ple_buf is not None:
            layer.ple.ple_embedding = ple_buf
        outs = []
        with torch.inference_mode():
            for b0 in range(0, H_in_cpu.shape[0], BS_CAL):
                b1 = b0 + BS_CAL
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                outs.append(
                    layer(
                        H_in_cpu[b0:b1].to(device), position_embeddings=pos_cal,
                        attention_mask=mask_cal if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx,
                    ).cpu()
                )
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def quant_q4_mse_gptq(w_bf16: torch.Tensor, H_in: torch.Tensor) -> torch.Tensor:
        W = w_bf16.to(device=device, dtype=torch.float32).clone()
        M_i, K_i = W.shape
        H = 0.5 * (H_in.float() + H_in.float().T)
        H_d = H / float(H.diagonal().mean().clamp_min(1e-8).item()) + 0.01 * torch.eye(K_i, device=device)
        U_g = torch.linalg.cholesky(0.5 * (torch.cholesky_inverse(torch.linalg.cholesky(H_d)) + torch.cholesky_inverse(torch.linalg.cholesky(H_d)).T), upper=True)
        h_diag = 1.0 / U_g.diagonal().pow(2).clamp_min(1e-8)
        Q = torch.empty_like(W)
        for gi in range(K_i // 128):
            g0, g1 = gi * 128, (gi + 1) * 128
            Wg, hg = W[:, g0:g1], h_diag[g0:g1].unsqueeze(0)
            amax = Wg.abs().amax(dim=1, keepdim=True).clamp_min(1e-7)
            best_e = torch.full((M_i,), 1e30, device=device)
            best_q = Wg
            for al in (0.76, 0.82, 0.87, 0.91, 0.95, 1.00):
                sc_f = (amax * al / 7.0).clamp_min(1e-7).to(torch.float16).float()
                qg = torch.clamp(torch.round(Wg / sc_f), -8.0, 7.0) * sc_f
                err = ((Wg - qg).pow(2) * hg).sum(dim=1)
                bt = err < best_e
                best_e = torch.where(bt, err, best_e)
                best_q = torch.where(bt.unsqueeze(1), qg, best_q)
            Q[:, g0:g1] = best_q
            if g1 < K_i:
                Err_g = torch.linalg.solve_triangular(U_g[g0:g1, g0:g1].t(), (Wg - best_q).t(), upper=False).t()
                W[:, g1:] -= Err_g @ U_g[g0:g1, g1:]
        return Q.to(torch.bfloat16)

    def snap_rq(x: torch.Tensor, min_rq: int) -> torch.Tensor:
        r = torch.round(x).clamp(min_rq, 8)
        r = torch.where(x >= 10.0, torch.full_like(r, 12.0), r)
        r = torch.where(x >= 14.0, torch.full_like(r, 16.0), r)
        return r

    def solve_rwf(exp_mass, h_e_blk, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=3):
        E_ = int(exp_mass.numel())
        mean_m = float(exp_mass.mean().clamp_min(1e-12).item())
        imp = ((exp_mass + 0.15 * mean_m) / (1.15 * mean_m)).clamp_min(1e-6).pow(0.45)
        gu_e = (w_gu_rms.pow(2) * h_e_blk).clamp_min(1e-12)
        gu_rel = (gu_e / float(torch.exp(torch.log(gu_e).mean()).item())).pow(0.60)
        dn_e = (w_dn_rms.pow(2) * h_dn_blk).clamp_min(1e-12)
        dn_rel = (dn_e / float(torch.exp(torch.log(dn_e).mean()).item())).pow(0.60)
        log_gu = 2.0 * torch.log2((imp.unsqueeze(1) * gu_rel).clamp_min(1e-12))
        log_dn = 2.0 * torch.log2((1.35 * imp.unsqueeze(1) * dn_rel).clamp_min(1e-12))
        target_sum = 4.0 * layer_bpw * E_ * 12
        lo, hi = -60.0, 60.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if float(snap_rq(log_gu - mid, min_rq).sum().item() + 2.0 * snap_rq(log_dn - mid, min_rq).sum().item()) > target_sum:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        return snap_rq(log_gu - mu, min_rq).to(torch.uint8), snap_rq(log_dn - mu, min_rq).to(torch.uint8)

    # Pre-load L00..L05 state dicts + PLE + exact BF16 trajectories ONCE!
    M_gu = 2 * inter_dim
    n_fit_tok = 48 * SEQ_LEN
    n_tok_tot = 64 * SEQ_LEN
    eye_i = torch.eye(inter_dim, device=device)
    eye_h = torch.eye(hidden_size, device=device)

    layer_cache = []
    H_bf_cal_cur, H_bf_tst_cur = H0_cal.clone(), H0_test.clone()
    for li in range(n_layers):
        pfx = f"{prefix_base}{li}."
        layer_keys = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
        sd = load_keys(layer_keys, strip=pfx)
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        a_log = sd["linear_attn.A_log"].float().clone() if (not is_fa and "linear_attn.A_log" in sd) else None
        dt_bias = sd["linear_attn.dt_bias"].float().clone() if (not is_fa and "linear_attn.dt_bias" in sd) else None
        layer.load_state_dict(sd, strict=False, assign=True)
        if has_ple:
            layer.ple.ple_embedding.ngram_embedding = nn.Identity()
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()
        if a_log is not None:
            layer.linear_attn.A_log.data = a_log.to(device)
        if dt_bias is not None:
            layer.linear_attn.dt_bias.data = dt_bias.to(device)
        ple_c = ple_t = None
        if has_ple:
            pc_e, pt_e = precompute_ple(layer.ple.ple_embedding, li, [calib_ids, test_ids])
            ple_c, ple_t = _PrePLE(pc_e), _PrePLE(pt_e)

        # Capture exact BF16 H_mid (input to mlp_hyper_connection!) and x_mlp_bf16!
        h_mid_bf_c, x_mlp_bf_c = [], []
        def _hk_hmid(_m, inp, _o):
            h_mid_bf_c.append(inp[0].detach().cpu())
        def _hk_xmlp(_m, inp, _o):
            x_mlp_bf_c.append(inp[0].detach().reshape(-1, hidden_size).cpu())
        h1 = layer.mlp_hyper_connection.register_forward_hook(_hk_hmid)
        h2 = layer.mlp.register_forward_hook(_hk_xmlp)
        H_bf_cal_next = run_layer_states(layer, li, H_bf_cal_cur, ple_c)
        h1.remove(); h2.remove()
        H_bf_tst_next = run_layer_states(layer, li, H_bf_tst_cur, ple_t)

        layer_cache.append({
            "li": li, "sd": sd, "is_fa": is_fa, "has_ple": has_ple,
            "a_log": a_log, "dt_bias": dt_bias, "ple_c": ple_c, "ple_t": ple_t,
            "H_bf_mid_cal": torch.cat(h_mid_bf_c, dim=0),
            "x_mlp_bf_cal": torch.cat(x_mlp_bf_c, dim=0),
            "H_bf_out_cal": H_bf_cal_next,
            "H_bf_out_tst": H_bf_tst_next,
        })
        H_bf_cal_cur, H_bf_tst_cur = H_bf_cal_next, H_bf_tst_next
        del layer
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[PRELOAD OK] Loaded L00..L{n_layers-1:02d} + exact BF16 H_mid / x_mlp / H_out in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Variants to test incrementally on L00..L05!
    variants = [
        ("B0_M1toM7",          dict(m8_hmid=False, m8_mlclef=False, m9_rgq=False, m10_sctp_bf=False, m11_qin_heal=False, m12_rev_dn=False)),
        ("V1_+M8_Hmid_MLClef", dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=False, m10_sctp_bf=False, m11_qin_heal=False, m12_rev_dn=False)),
        ("V2_+M8+M9_RGQ",      dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=True,  m10_sctp_bf=False, m11_qin_heal=False, m12_rev_dn=False)),
        ("V3_+M8+M10_SCTPv2",  dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=False, m10_sctp_bf=True,  m11_qin_heal=False, m12_rev_dn=False)),
        ("V4_+M8+M11_QinHeal", dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=False, m10_sctp_bf=False, m11_qin_heal=True,  m12_rev_dn=False)),
        ("V5_+M8+M12_RevDN",   dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=False, m10_sctp_bf=False, m11_qin_heal=False, m12_rev_dn=True)),
        ("V6_ALL_M8_to_M12",   dict(m8_hmid=True,  m8_mlclef=True,  m9_rgq=True,  m10_sctp_bf=True,  m11_qin_heal=True,  m12_rev_dn=False)),
    ]

    all_results: dict[str, Any] = {}
    for vname, flags in variants:
        tv = time.perf_counter()
        H_q_cal, H_q_tst = H0_cal.clone(), H0_test.clone()
        l_rows = []
        for lc in layer_cache:
            li, is_fa, has_ple = lc["li"], lc["is_fa"], lc["has_ple"]
            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
            sd_copy = {k: v.clone() for k, v in lc["sd"].items()}
            layer.load_state_dict(sd_copy, strict=False, assign=True)
            if has_ple:
                layer.ple.ple_embedding.ngram_embedding = nn.Identity()
            layer = layer.to(device=device, dtype=torch.bfloat16).eval()
            if lc["a_log"] is not None:
                layer.linear_attn.A_log.data = lc["a_log"].to(device)
            if lc["dt_bias"] is not None:
                layer.linear_attn.dt_bias.data = lc["dt_bias"].to(device)

            # Capture attention inputs + inj_a + H_mid_q!
            x_attn_c, core_c, attn_out_c, inj_a_c, h_mid_q_c, x_mlp_c = [], [], [], [], [], []
            def _h_xa(_m, inp, _o): x_attn_c.append(inp[0].detach().reshape(-1, hidden_size))
            def _h_co(_m, inp, _o): core_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
            def _h_ao(_m, inp, _o): attn_out_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
            def _h_ia(_m, _i, out): inj_a_c.append((2.0 * torch.sigmoid(out.detach().float() * 0.25)).reshape(-1, hc_count))
            def _h_hm(_m, inp, _o): h_mid_q_c.append(inp[0].detach().cpu())
            def _h_xm(_m, inp, _o): x_mlp_c.append(inp[0].detach().reshape(-1, hidden_size))

            hks = [
                layer.attn_hyper_connection.block_inject_weight.register_forward_hook(_h_ia),
                layer.mlp_hyper_connection.register_forward_hook(_h_hm),
                layer.mlp.register_forward_hook(_h_xm),
            ]
            if not is_fa:
                hks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(_h_xa))
                hks.append(layer.linear_attn.out_proj.register_forward_hook(_h_co))
            else:
                hks.append(layer.self_attn.o_proj.register_forward_hook(_h_ao))
            _ = run_layer_states(layer, li, H_q_cal, lc["ple_c"])
            for h in hks:
                h.remove()

            with torch.inference_mode():
                # 1. Attention Quantization + [M8] Pre-MLP Exact H_mid Recovery!
                m8_tag = "-"
                if not is_fa:
                    dn = layer.linear_attn
                    xa = torch.cat(x_attn_c, dim=0).float()
                    Ha = (xa.T @ xa) / float(xa.shape[0])
                    W_qkvz = torch.cat([dn.in_proj_qkv.weight.detach(), dn.in_proj_z.weight.detach()], dim=0)
                    W_qkvz_r = quant_q4_mse_gptq(W_qkvz, Ha)
                    qr = dn.in_proj_qkv.weight.shape[0]
                    dn.in_proj_qkv.weight.data.copy_(W_qkvz_r[:qr])
                    dn.in_proj_z.weight.data.copy_(W_qkvz_r[qr:])
                    del xa, Ha, W_qkvz, W_qkvz_r

                    # Re-capture core_c, inj_a_c, h_mid_q_c AFTER qkvz Q4-GPTQ so M8 heals BOTH upstream drift AND qkvz error!
                    core_c.clear(); inj_a_c.clear(); h_mid_q_c.clear()
                    hks2 = [
                        dn.out_proj.register_forward_hook(_h_co),
                        layer.attn_hyper_connection.block_inject_weight.register_forward_hook(_h_ia),
                        layer.mlp_hyper_connection.register_forward_hook(_h_hm),
                    ]
                    _ = run_layer_states(layer, li, H_q_cal, lc["ple_c"])
                    for h in hks2:
                        h.remove()

                    xc = torch.cat(core_c, dim=0).float()
                    if flags["m8_hmid"] and li > 0:
                        inj_a = torch.cat(inj_a_c, dim=0)
                        E_mid = (lc["H_bf_mid_cal"] - torch.cat(h_mid_q_c, dim=0)).reshape(n_tok_tot, hc_count, hidden_size)
                        w2 = inj_a[:n_fit_tok].pow(2).sum(1)
                        xc_f = xc[:n_fit_tok]
                        Hm = ((xc_f * w2.unsqueeze(1)).T @ xc_f) / float(n_fit_tok)
                        rhs = torch.zeros((xc_f.shape[1], hidden_size), device=device)
                        for ts in range(0, n_fit_tok, 2048):
                            te = min(n_fit_tok, ts + 2048)
                            rhs.addmm_(xc_f[ts:te].T, (E_mid[ts:te].to(device, dtype=torch.float32) * inj_a[ts:te].unsqueeze(-1)).sum(1))
                        rhs /= float(n_fit_tok)
                        dm = float(Hm.diag().mean().clamp_min(1e-6).item())
                        eye_c = torch.eye(Hm.shape[0], device=device)
                        ev0 = sum(float(E_mid[ts : min(n_tok_tot, ts + 2048)].to(device, dtype=torch.float32).pow(2).sum().item())
                                  for ts in range(n_fit_tok, n_tok_tot, 2048))
                        best_ev, best_dW = ev0 * 0.995, None
                        for lm in (0.08, 0.25, 0.70, 2.00, 6.00):
                            dW = torch.linalg.solve(Hm + (lm * dm) * eye_c, rhs).T
                            ev = 0.0
                            for ts in range(n_fit_tok, n_tok_tot, 2048):
                                te = min(n_tok_tot, ts + 2048)
                                ec = E_mid[ts:te].to(device, dtype=torch.float32)
                                dy = (xc[ts:te] @ dW.T).unsqueeze(1) * inj_a[ts:te].unsqueeze(-1)
                                ev += float((ec - dy).pow(2).sum().item())
                            if ev < best_ev:
                                best_ev, best_dW = ev, dW
                        if best_dW is not None:
                            dn.out_proj.weight.data.add_(best_dW.to(torch.bfloat16))
                            m8_tag = f"DN+{10*math.log10(ev0/max(best_ev,1e-12)):.2f}"
                        del inj_a, E_mid, Hm, rhs

                    Hc = (xc.T @ xc) / float(xc.shape[0])
                    dn.out_proj.weight.data.copy_(quant_q4_mse_gptq(dn.out_proj.weight.detach(), Hc))
                    del xc, Hc
                else:
                    # QSA layer: optional Pre-MLP Exact H_mid Recovery into W8A16 o_proj!
                    if flags["m8_hmid"] and li > 0:
                        ao = torch.cat(attn_out_c, dim=0).float()
                        inj_a = torch.cat(inj_a_c, dim=0)
                        E_mid = (lc["H_bf_mid_cal"] - torch.cat(h_mid_q_c, dim=0)).reshape(n_tok_tot, hc_count, hidden_size)
                        w2 = inj_a[:n_fit_tok].pow(2).sum(1)
                        ao_f = ao[:n_fit_tok]
                        Hm = ((ao_f * w2.unsqueeze(1)).T @ ao_f) / float(n_fit_tok)
                        rhs = torch.zeros((ao_f.shape[1], hidden_size), device=device)
                        for ts in range(0, n_fit_tok, 2048):
                            te = min(n_fit_tok, ts + 2048)
                            rhs.addmm_(ao_f[ts:te].T, (E_mid[ts:te].to(device, dtype=torch.float32) * inj_a[ts:te].unsqueeze(-1)).sum(1))
                        rhs /= float(n_fit_tok)
                        dm = float(Hm.diag().mean().clamp_min(1e-6).item())
                        eye_c = torch.eye(Hm.shape[0], device=device)
                        ev0 = sum(float(E_mid[ts : min(n_tok_tot, ts + 2048)].to(device, dtype=torch.float32).pow(2).sum().item())
                                  for ts in range(n_fit_tok, n_tok_tot, 2048))
                        best_ev, best_dW = ev0 * 0.995, None
                        for lm in (0.08, 0.25, 0.70, 2.00, 6.00):
                            dW = torch.linalg.solve(Hm + (lm * dm) * eye_c, rhs).T
                            ev = 0.0
                            for ts in range(n_fit_tok, n_tok_tot, 2048):
                                te = min(n_tok_tot, ts + 2048)
                                ec = E_mid[ts:te].to(device, dtype=torch.float32)
                                dy = (ao[ts:te] @ dW.T).unsqueeze(1) * inj_a[ts:te].unsqueeze(-1)
                                ev += float((ec - dy).pow(2).sum().item())
                            if ev < best_ev:
                                best_ev, best_dW = ev, dW
                        if best_dW is not None:
                            layer.self_attn.o_proj.weight.data.add_(best_dW.to(torch.bfloat16))
                            m8_tag = f"OA+{10*math.log10(ev0/max(best_ev,1e-12)):.2f}"
                        del ao, inj_a, E_mid, Hm, rhs

                # Re-capture exact post-attention x_mlp!
                x_mlp_c.clear()
                hk_xm = layer.mlp.register_forward_hook(_h_xm)
                _ = run_layer_states(layer, li, H_q_cal, lc["ple_c"])
                hk_xm.remove()
                x_mlp = torch.cat(x_mlp_c, dim=0)
                xf = x_mlp.float()
                x_bf_f = lc["x_mlp_bf_cal"].to(device=device, dtype=torch.float32)
                del x_mlp_c, x_attn_c, core_c, attn_out_c, inj_a_c, h_mid_q_c

                # [M9] Exact Val-Gated Router Gate Calibration (RG-Q)!
                rgq_tag = "-"
                if flags["m9_rgq"] and li > 0:
                    Wg = layer.mlp.gate.weight.detach().float()
                    L_bf_v = x_bf_f[n_fit_tok:] @ Wg.T
                    L_q_v = xf[n_fit_tok:] @ Wg.T
                    ev0 = float((L_bf_v - L_q_v).pow(2).sum().item())
                    top_bf_v = torch.topk(L_bf_v, top_k, dim=-1).indices
                    def _ovlp(Lg):
                        tq = torch.topk(Lg, top_k, dim=-1).indices
                        return float((tq.unsqueeze(-1) == top_bf_v.unsqueeze(-2)).any(-1).float().mean().item())
                    ov0 = _ovlp(L_q_v)
                    xf_f = xf[:n_fit_tok]
                    Hx = (xf_f.T @ xf_f) / float(n_fit_tok)
                    Cx = (xf_f.T @ (x_bf_f[:n_fit_tok] - xf_f)) / float(n_fit_tok)
                    dxm = float(Hx.diag().mean().clamp_min(1e-6).item())
                    best_ev, best_Wg = ev0 * 0.99, None
                    for lm in (0.3, 1.0, 3.0, 10.0):
                        P_x = torch.linalg.solve(Hx + (lm * dxm) * eye_h, Cx)  # [2048, 2048]: xf @ P_x ~ x_bf - xf
                        Wg_c = Wg + Wg @ P_x.T
                        Lc = xf[n_fit_tok:] @ Wg_c.T
                        ev = float((L_bf_v - Lc).pow(2).sum().item())
                        if ev < best_ev and _ovlp(Lc) >= ov0:
                            best_ev, best_Wg = ev, Wg_c
                    if best_Wg is not None:
                        layer.mlp.gate.weight.data.copy_(best_Wg.to(torch.bfloat16))
                        rgq_tag = f"+{(_ovlp(xf[n_fit_tok:] @ best_Wg.T)-ov0)*100:.1f}%"
                    del Hx, Cx

                # [M11] Fused Trajectory-Healed Q_in_T!
                M_heal = eye_h
                qin_tag = "-"
                if flags["m11_qin_heal"] and li > 0:
                    xf_f, xf_v = xf[:n_fit_tok], xf[n_fit_tok:]
                    xb_f, xb_v = x_bf_f[:n_fit_tok], x_bf_f[n_fit_tok:]
                    Hx = (xf_f.T @ xf_f) / float(n_fit_tok)
                    Cx = (xf_f.T @ (xb_f - xf_f)) / float(n_fit_tok)
                    dxm = float(Hx.diag().mean().clamp_min(1e-6).item())
                    ev0 = float((xb_v - xf_v).pow(2).sum().item())
                    best_ev, best_M = ev0 * 0.99, None
                    for lm in (0.3, 1.0, 3.0, 10.0):
                        P_x = torch.linalg.solve(Hx + (lm * dxm) * eye_h, Cx)
                        Mc = eye_h + P_x.T  # x_healed = x @ Mc.T
                        ev = float((xb_v - xf_v @ Mc.T).pow(2).sum().item())
                        if ev < best_ev:
                            best_ev, best_M = ev, Mc
                    if best_M is not None:
                        M_heal = best_M
                        qin_tag = f"+{10*math.log10(ev0/max(best_ev,1e-12)):.2f}dB"
                    del Hx, Cx

                x_eff = xf @ M_heal.T  # equals xf if M_heal == I!
                H_in = (x_eff.T @ x_eff) / float(n_tok_tot)
                ev_in, U_in = torch.linalg.eigh(H_in)
                ev_in = ev_in.flip(0).clamp_min(1e-8)
                Q_in = U_in.flip(1)

                _, topk_w, topk_ids = layer.mlp.gate(x_mlp)
                flat_e = topk_ids.reshape(-1)
                flat_tok = torch.arange(n_tok_tot, device=device).unsqueeze(1).expand(n_tok_tot, top_k).reshape(-1)
                mass_e = torch.zeros((num_experts,), dtype=torch.float32, device=device)
                mass_e.scatter_add_(0, flat_e.long(), topk_w.float().reshape(-1).pow(2))
                sort_idx = torch.argsort(flat_e)
                sorted_tok = flat_tok.index_select(0, sort_idx)
                counts = torch.bincount(flat_e, minlength=num_experts)
                starts = torch.zeros(num_experts + 1, dtype=torch.long, device=device)
                starts[1:] = torch.cumsum(counts, dim=0)

                W_gu_all = layer.mlp.experts.gate_up_proj.detach().float()
                W_dn_all = layer.mlp.experts.down_proj.detach().float()
                W_g_all, W_u_all = W_gu_all[:, :inter_dim, :], W_gu_all[:, inter_dim:, :]

                H_dn_diag = torch.ones((num_experts, inter_dim), dtype=torch.float32, device=device)
                for e in range(num_experts):
                    s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                    if s1 > s0:
                        gu_e = F.linear(x_eff.index_select(0, sorted_tok[s0:s1]).to(torch.bfloat16), layer.mlp.experts.gate_up_proj[e])
                        g_e, u_e = gu_e.chunk(2, dim=-1)
                        H_dn_diag[e] = (F.silu(g_e) * u_e).float().pow(2).mean(dim=0).clamp_min(1e-8)

                w_dn_c2 = W_dn_all.pow(2).mean(dim=1).clamp_min(1e-12)
                d_bal = ((H_dn_diag / torch.exp(torch.log(H_dn_diag).mean(1, keepdim=True)))
                         * (torch.exp(torch.log(w_dn_c2).mean(1, keepdim=True)) / w_dn_c2)).pow(0.25).clamp(0.55, 1.80)
                H_dn_diag_pre = H_dn_diag / d_bal.pow(2)
                pi_n = torch.argsort(H_dn_diag * w_dn_c2, dim=1, descending=True)
                ar_e = torch.arange(num_experts, device=device).unsqueeze(1)
                W_gu_s = torch.cat([W_g_all[ar_e, pi_n], (W_u_all / d_bal.unsqueeze(-1))[ar_e, pi_n]], dim=1)
                W_dn_s = (W_dn_all * d_bal.unsqueeze(1)).gather(2, pi_n.unsqueeze(1).expand(-1, hidden_size, -1))
                W_gu_orig_bf16 = W_gu_s.to(torch.bfloat16)
                del W_gu_all, W_g_all, W_u_all, W_dn_all

                W_gram = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
                for e0 in range(0, num_experts, 64):
                    wc = W_gu_s[e0 : e0 + 64].reshape(-1, hidden_size)
                    W_gram.addmm_(wc.T, wc)
                W_gram /= float(num_experts * M_gu)
                w_q_col2 = ((W_gram @ Q_in) * Q_in).sum(dim=0).clamp_min(1e-12)
                del W_gram

                ev_b, wq_b = ev_in.view(8, 256), w_q_col2.view(8, 256)
                d_q = ((ev_b / torch.exp(torch.log(ev_b).mean(1, keepdim=True)))
                       * (torch.exp(torch.log(wq_b).mean(1, keepdim=True)) / wq_b)).pow(0.25).clamp(0.30, 3.50).reshape(hidden_size)
                # Fuse M_heal into Q_in_T_pre (0 extra bytes, 0 extra FLOPs!)
                Q_in_T_pre = ((Q_in * (1.0 / d_q).unsqueeze(0)).T @ M_heal).contiguous()
                qin_i8, qin_sc = pack_w8a16_row(Q_in_T_pre, device)
                Q_in_T_w8 = qin_i8.float() * qin_sc.float().unsqueeze(-1)
                Q_in_pre = (Q_in * d_q.unsqueeze(0)).contiguous()

                H_in_pre = Q_in_T_w8 @ ((xf.T @ xf) / float(n_tok_tot)) @ Q_in_T_w8.T
                H_in_h = block_hadamard_transform(block_hadamard_transform(H_in_pre).T).T
                H_in_h = 0.5 * (H_in_h + H_in_h.T)
                H_in_n = H_in_h / float(H_in_h.diagonal().mean().clamp_min(1e-8).item())
                blk_d_in = H_in_n.diagonal().view(8, 256).mean(dim=1).clamp_min(1e-5)
                H_d_in = H_in_n + torch.diag((0.015 * blk_d_in).repeat_interleave(256))
                U_g_in = torch.linalg.cholesky(0.5 * (torch.cholesky_inverse(torch.linalg.cholesky(H_d_in)) + torch.cholesky_inverse(torch.linalg.cholesky(H_d_in)).T), upper=True)
                u_inv2_in = 1.0 / U_g_in.diagonal().pow(2).clamp_min(1e-8)

                h_m_blk = H_in_pre.diagonal().reshape(8, 256).mean(dim=1).clamp_min(1e-12)
                x_pre_all = (xf @ Q_in_T_w8.T).view(n_tok_tot, 8, 256).pow(2).mean(dim=2)
                h_e_blk = torch.empty((num_experts, 8), dtype=torch.float32, device=device)
                for e in range(num_experts):
                    s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                    n_e = s1 - s0
                    if n_e > 0:
                        w_eb = float(n_e) / float(n_e + 64.0)
                        h_e_blk[e] = (w_eb * x_pre_all.index_select(0, sorted_tok[s0:s1]).mean(0) + (1.0 - w_eb) * h_m_blk).clamp_min(1e-12)
                    else:
                        h_e_blk[e] = h_m_blk
                del x_pre_all

                h_dn_blk = torch.gather(H_dn_diag_pre, 1, pi_n).reshape(num_experts, 2, 256).mean(dim=2).clamp_min(1e-12)
                w_gu_rms = torch.empty((num_experts, 8), dtype=torch.float32, device=device)
                for e0 in range(0, num_experts, 64):
                    e1 = min(num_experts, e0 + 64)
                    w_gu_rms[e0:e1] = torch.matmul(W_gu_s[e0:e1], Q_in_pre).view(e1 - e0, M_gu, 8, 256).pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-6)
                w_dn_rms = W_dn_s.view(num_experts, hidden_size, 2, 256).pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-6)

                is_edge = li in (0, 1)
                layer_bpw = target_bpw + (0.22 if is_edge else -0.22 * 4.0 / 36.0)
                gu_rates, dn_rates = solve_rwf(mass_e, h_e_blk, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=(4 if is_edge else 3))

                # Fast 1-pass W_gu (Hybrid Q3/Q4+V4)
                W_gu_rec = torch.empty_like(W_gu_s)
                for e0 in range(0, num_experts, 32):
                    e1 = min(num_experts, e0 + 32)
                    ce = e1 - e0
                    W_h = block_hadamard_transform(torch.matmul(W_gu_s[e0:e1], Q_in_pre).reshape(ce * M_gu, hidden_size))
                    W_s = W_h.clone()
                    Q_norm = torch.empty_like(W_h)
                    sc_c = torch.empty((ce * M_gu, 8), dtype=torch.float32, device=device)
                    rates_c = gu_rates[e0:e1]
                    for b in range(8):
                        c0, c1 = b * 256, (b + 1) * 256
                        r_b = rates_c[:, b]
                        uniq_rqs = [int(r) for r in torch.unique(r_b).tolist()]
                        sc_b = torch.empty((ce * M_gu, 1), dtype=torch.float32, device=device)
                        rows_by_rq = {}
                        for rq in uniq_rqs:
                            ei = torch.nonzero(r_b == rq, as_tuple=False).squeeze(-1)
                            r_idx = (ei.unsqueeze(1) * M_gu + torch.arange(M_gu, device=device).unsqueeze(0)).reshape(-1)
                            rows_by_rq[rq] = r_idx
                            rms_u = LL4_RMS if rq == 16 else (LL3_RMS if rq == 12 else c_rms_canon)
                            sc_b.index_copy_(0, r_idx, (W_s.index_select(0, r_idx)[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / rms_u).clamp_min(1e-7))
                        sc_c[:, b] = sc_b.squeeze(1)
                        inv_sc_b = (1.0 / sc_b).contiguous()
                        st_by_rq = {rq: None for rq in uniq_rqs if rq <= 8}
                        for s0 in range(0, 256, 16):
                            cs0, cs1 = c0 + s0, c0 + s0 + 16
                            c_la = min(c1, cs0 + 24)
                            hw_in = u_inv2_in[cs0:c_la].contiguous()
                            q_step = torch.empty((ce * M_gu, 16), dtype=torch.float32, device=device)
                            for rq in uniq_rqs:
                                r_idx = rows_by_rq[rq]
                                if rq == 16:
                                    q_step.index_copy_(0, r_idx, LL4_GRID[torch.bucketize(W_s.index_select(0, r_idx)[:, cs0:cs1] * inv_sc_b.index_select(0, r_idx), LL4_MIDS)])
                                elif rq == 12:
                                    q_step.index_copy_(0, r_idx, LL3_GRID[torch.bucketize(W_s.index_select(0, r_idx)[:, cs0:cs1] * inv_sc_b.index_select(0, r_idx), LL3_MIDS)])
                                else:
                                    X_in = (W_s.index_select(0, r_idx)[:, cs0:c_la] * inv_sc_b.index_select(0, r_idx)).contiguous()
                                    _, q_sub, st_end = v15_v4_viterbi_ldlq_step(X_in, hw_in, cb_deq_canon, st_by_rq[rq], 4, rq)
                                    st_by_rq[rq] = st_end
                                    q_step.index_copy_(0, r_idx, q_sub)
                            Q_norm[:, cs0:cs1] = q_step
                            if cs1 < hidden_size:
                                Err_sub = torch.linalg.solve_triangular(U_g_in[cs0:cs1, cs0:cs1].t(), (W_s[:, cs0:cs1] - q_step * sc_b).t(), upper=False).t()
                                W_s[:, cs1:] -= Err_sub @ U_g_in[cs0:cs1, cs1:]

                    out_sc = sc_c.clone()
                    for m0 in range(0, ce * M_gu, 2048):
                        m1 = min(ce * M_gu, m0 + 2048)
                        bm = m1 - m0
                        Q3, Tm = Q_norm[m0:m1].reshape(bm, 8, 256), W_h[m0:m1]
                        A = torch.empty((bm, 8, 8), device=device)
                        rhs = torch.empty((bm, 8), device=device)
                        for g1 in range(8):
                            QH = Q3[:, g1, :] @ H_d_in[g1 * 256 : (g1 + 1) * 256, :]
                            rhs[:, g1] = (QH * Tm).sum(1)
                            A[:, g1, :] = (QH.reshape(bm, 8, 256) * Q3).sum(2)
                        A = 0.5 * (A + A.transpose(1, 2))
                        try:
                            ao = sc_c[m0:m1]
                            sol = torch.linalg.solve(A + torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2) * 1e-4 + 1e-7), rhs.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0).clamp(0.5 * ao, 1.8 * ao)
                            ok = ((sol * torch.bmm(A, sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * sol).sum(1)
                                  < (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * ao).sum(1))
                            out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol, ao)
                        except Exception:
                            pass

                    out_sc_3 = out_sc.view(ce, M_gu, 8)
                    sc_pk = torch.where((rates_c == 12).unsqueeze(1), out_sc_3 * (LL3_SCALE / cb_scale_canon), out_sc_3)
                    sc_pk = torch.where((rates_c == 16).unsqueeze(1), sc_pk * (LL4_SCALE / cb_scale_canon), sc_pk)
                    rmax = sc_pk.abs().amax(dim=2, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                    eff_pk = torch.round((sc_pk / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                    eff_true = torch.where((rates_c == 12).unsqueeze(1), eff_pk * (cb_scale_canon / LL3_SCALE), eff_pk)
                    eff_true = torch.where((rates_c == 16).unsqueeze(1), eff_true * (cb_scale_canon / LL4_SCALE), eff_true)
                    W_rec_c = torch.matmul(block_hadamard_transform((Q_norm.view(ce, M_gu, 8, 256) * eff_true.unsqueeze(-1)).reshape(ce, M_gu, hidden_size)), Q_in_T_w8)
                    W_gu_rec[e0:e1] = W_rec_c
                layer.mlp.experts.gate_up_proj.data.copy_(W_gu_rec.to(torch.bfloat16))

                # [M2 / M10] Multi-Lambda SC-TP (local x_q vs end-to-end true x_bf16!)
                H_dn_had_all = torch.empty((num_experts, inter_dim, inter_dim), device=device)
                for e in range(num_experts):
                    s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                    n_e = s1 - s0
                    if n_e > 0:
                        tok_e = sorted_tok[s0:s1]
                        xe = x_mlp.index_select(0, tok_e)
                        g_e, u_e = F.linear(xe, layer.mlp.experts.gate_up_proj[e]).chunk(2, dim=-1)
                        z_q = (F.silu(g_e) * u_e).float()
                        if n_e >= 64:
                            if flags["m10_sctp_bf"]:
                                xe_tgt = x_bf_f.index_select(0, tok_e).to(torch.bfloat16)
                            elif flags["m11_qin_heal"]:
                                xe_tgt = x_eff.index_select(0, tok_e).to(torch.bfloat16)
                            else:
                                xe_tgt = xe
                            gb, ub = F.linear(xe_tgt, W_gu_orig_bf16[e]).chunk(2, dim=-1)
                            z_bf = (F.silu(gb) * ub).float()
                            m_fit = tok_e < n_fit_tok
                            m_val = ~m_fit
                            if int(m_fit.sum().item()) >= 48 and int(m_val.sum().item()) >= 16:
                                zq_f, zbf_f, zq_v, zbf_v = z_q[m_fit], z_bf[m_fit], z_q[m_val], z_bf[m_val]
                                nf = float(zq_f.shape[0])
                                Hq = (zq_f.T @ zq_f) / nf
                                C_cr = ((zbf_f - zq_f).T @ zq_f) / nf
                                d_hm = float(Hq.diagonal().mean().clamp_min(1e-6).item())
                                y_bf_v = zbf_v @ W_dn_s[e].T
                                best_ev = float((y_bf_v - zq_v @ W_dn_s[e].T).pow(2).sum().item()) * 0.995
                                best_W = None
                                for lm in (0.12, 0.30, 0.70, 1.80, 5.00):
                                    P = torch.linalg.solve(Hq + (lm * d_hm) * eye_i, C_cr.T).T
                                    Wc = W_dn_s[e] + W_dn_s[e] @ P
                                    ev = float((y_bf_v - zq_v @ Wc.T).pow(2).sum().item())
                                    if ev < best_ev:
                                        best_ev, best_W = ev, Wc
                                if best_W is not None:
                                    W_dn_s[e] = best_W
                        He = (z_q.T @ z_q) / float(n_e)
                        alpha = min(0.75, float(n_e) / float(n_e + 256))
                        He_shr = alpha * He + (1.0 - alpha) * torch.diag(He.diagonal())
                        He_h = block_hadamard_transform(block_hadamard_transform(He_shr / He_shr.diagonal().mean().clamp_min(1e-6)).T).T
                        He_h = 0.5 * (He_h + He_h.T)
                        blk_d_dn = He_h.diagonal().view(2, 256).mean(dim=1).clamp_min(1e-5)
                        H_dn_had_all[e] = He_h + torch.diag((0.02 * blk_d_dn).repeat_interleave(256))
                    else:
                        H_dn_had_all[e] = eye_i

                # [M12] Optional Reverse-Block LDLQ on W_down (quantize b=1 first, diffuse into higher-rate b=0!)
                if flags["m12_rev_dn"]:
                    perm_dn = torch.cat([torch.arange(256, 512, device=device), torch.arange(0, 256, device=device)])
                    H_ord = H_dn_had_all[:, perm_dn, :][:, :, perm_dn]
                else:
                    perm_dn = None
                    H_ord = H_dn_had_all
                L_dn = torch.linalg.cholesky(H_ord)
                U_dn_all = torch.linalg.cholesky(torch.cholesky_inverse(L_dn), upper=True)
                u_inv2_dn = 1.0 / U_dn_all.diagonal(dim1=1, dim2=2).pow(2).clamp_min(1e-8)

                W_dn_rec = torch.empty_like(W_dn_s)
                for e in range(num_experts):
                    W_e_h = block_hadamard_transform(W_dn_s[e])
                    U_g, u_i2, H_d = U_dn_all[e], u_inv2_dn[e], H_dn_had_all[e]
                    W_s = W_e_h[:, perm_dn].clone() if perm_dn is not None else W_e_h.clone()
                    Q_ord = torch.empty_like(W_s)
                    sc_e = torch.empty((hidden_size, 2), device=device)
                    blk_order = (1, 0) if perm_dn is not None else (0, 1)
                    for pos_b, orig_b in enumerate(blk_order):
                        rq_i = int(dn_rates[e, orig_b].item())
                        c0, c1 = pos_b * 256, (pos_b + 1) * 256
                        rms_u = LL4_RMS if rq_i == 16 else (LL3_RMS if rq_i == 12 else c_rms_canon)
                        sc_b = (W_s[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / rms_u).clamp_min(1e-7)
                        sc_e[:, orig_b] = sc_b.squeeze(1)
                        inv_sc_b = (1.0 / sc_b).contiguous()
                        st_cur = None
                        for s_i in range(0, 256, 16):
                            cs0, cs1 = c0 + s_i, c0 + s_i + 16
                            if rq_i == 16:
                                q_sub = LL4_GRID[torch.bucketize(W_s[:, cs0:cs1] * inv_sc_b, LL4_MIDS)]
                            elif rq_i == 12:
                                q_sub = LL3_GRID[torch.bucketize(W_s[:, cs0:cs1] * inv_sc_b, LL3_MIDS)]
                            else:
                                c_la = min(c1, cs0 + 24)
                                _, q_sub, st_cur = v15_v4_viterbi_ldlq_step(
                                    (W_s[:, cs0:c_la] * inv_sc_b).contiguous(), u_i2[cs0:c_la].contiguous(), cb_deq_canon, st_cur, 4, rq_i
                                )
                            Q_ord[:, cs0:cs1] = q_sub
                            if cs1 < inter_dim:
                                Err_sub = torch.linalg.solve_triangular(U_g[cs0:cs1, cs0:cs1].t(), (W_s[:, cs0:cs1] - q_sub * sc_b).t(), upper=False).t()
                                W_s[:, cs1:] -= Err_sub @ U_g[cs0:cs1, cs1:]
                    Q_norm = Q_ord[:, perm_dn] if perm_dn is not None else Q_ord
                    Q0, Q1 = Q_norm[:, :256], Q_norm[:, 256:]
                    QH0, QH1 = Q0 @ H_d[:256, :], Q1 @ H_d[256:, :]
                    a00, a11 = (QH0[:, :256] * Q0).sum(1), (QH1[:, 256:] * Q1).sum(1)
                    a01 = 0.5 * ((QH0[:, 256:] * Q1).sum(1) + (QH1[:, :256] * Q0).sum(1))
                    r0, r1 = (QH0 * W_e_h).sum(1), (QH1 * W_e_h).sum(1)
                    a00_r, a11_r = a00 * (1.0 + 1e-4) + 1e-7, a11 * (1.0 + 1e-4) + 1e-7
                    det = (a00_r * a11_r - a01 * a01).clamp_min(1e-12)
                    s0n = ((a11_r * r0 - a01 * r1) / det).clamp(0.5 * sc_e[:, 0], 1.8 * sc_e[:, 0])
                    s1n = ((a00_r * r1 - a01 * r0) / det).clamp(0.5 * sc_e[:, 1], 1.8 * sc_e[:, 1])
                    ok = (a00 * s0n * s0n + 2 * a01 * s0n * s1n + a11 * s1n * s1n - 2 * (r0 * s0n + r1 * s1n)
                          < a00 * sc_e[:, 0].pow(2) + 2 * a01 * sc_e[:, 0] * sc_e[:, 1] + a11 * sc_e[:, 1].pow(2) - 2 * (r0 * sc_e[:, 0] + r1 * sc_e[:, 1]))
                    sc_e[:, 0] = torch.where(ok, s0n, sc_e[:, 0])
                    sc_e[:, 1] = torch.where(ok, s1n, sc_e[:, 1])
                    sc_pk = sc_e.clone()
                    for b in range(2):
                        rqi = int(dn_rates[e, b].item())
                        if rqi == 12: sc_pk[:, b] *= (LL3_SCALE / cb_scale_canon)
                        elif rqi == 16: sc_pk[:, b] *= (LL4_SCALE / cb_scale_canon)
                    rmax = sc_pk.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                    eff_pk = torch.round((sc_pk / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                    eff_true = eff_pk.clone()
                    for b in range(2):
                        rqi = int(dn_rates[e, b].item())
                        if rqi == 12: eff_true[:, b] *= (cb_scale_canon / LL3_SCALE)
                        elif rqi == 16: eff_true[:, b] *= (cb_scale_canon / LL4_SCALE)
                    W_dn_rec[e] = block_hadamard_transform(Q_norm * eff_true.repeat_interleave(256, dim=1))
                layer.mlp.experts.down_proj.data.copy_(W_dn_rec.to(torch.bfloat16))

                # [M4 / M8] CL-CLEF-Q on sh_down (single-lambda vs multi-lambda!)
                inj_m_c = []
                def _h_im(_m, _i, out): inj_m_c.append((2.0 * torch.sigmoid(out.detach().float() * 0.25)).reshape(-1, hc_count))
                hk_im = layer.mlp_hyper_connection.block_inject_weight.register_forward_hook(_h_im)
                H_q_cur = run_layer_states(layer, li, H_q_cal, lc["ple_c"])
                hk_im.remove()
                inj_m = torch.cat(inj_m_c, dim=0)
                E_traj = (lc["H_bf_out_cal"] - H_q_cur).reshape(n_tok_tot, hc_count, hidden_size)
                sh, sh_gs = layer.mlp.shared_expert, layer.mlp.shared_expert_gate.weight.detach()
                a_all = torch.cat([
                    (torch.sigmoid(F.linear(x_mlp[ts : ts + 2048], sh_gs))
                     * (F.silu(F.linear(x_mlp[ts : ts + 2048], sh.gate_proj.weight)) * F.linear(x_mlp[ts : ts + 2048], sh.up_proj.weight))).float()
                    for ts in range(0, n_tok_tot, 2048)
                ], dim=0)
                w2_f = inj_m[:n_fit_tok].pow(2).sum(1)
                a_f = a_all[:n_fit_tok]
                H_sh = ((a_f * w2_f.unsqueeze(1)).T @ a_f) / float(n_fit_tok)
                rhs_sh = torch.zeros((a_f.shape[1], hidden_size), device=device)
                for ts in range(0, n_fit_tok, 2048):
                    te = min(n_fit_tok, ts + 2048)
                    rhs_sh.addmm_(a_f[ts:te].T, (E_traj[ts:te].to(device, dtype=torch.float32) * inj_m[ts:te].unsqueeze(-1)).sum(1))
                rhs_sh /= float(n_fit_tok)
                d_sh = float(H_sh.diag().mean().clamp_min(1e-6).item())
                eye_sh = torch.eye(H_sh.shape[0], device=device)
                ev0 = sum(float(E_traj[ts : min(n_tok_tot, ts + 2048)].to(device, dtype=torch.float32).pow(2).sum().item())
                          for ts in range(n_fit_tok, n_tok_tot, 2048))
                lams = (0.04, 0.12, 0.30, 0.80, 2.00) if flags["m8_mlclef"] else (0.25,)
                best_ev, best_dW = ev0 * 0.995, None
                for lm in lams:
                    dW = torch.linalg.solve(H_sh + (lm * d_sh) * eye_sh, rhs_sh).T
                    ev = 0.0
                    for ts in range(n_fit_tok, n_tok_tot, 2048):
                        te = min(n_tok_tot, ts + 2048)
                        ec = E_traj[ts:te].to(device, dtype=torch.float32)
                        dy = (a_all[ts:te] @ dW.T).unsqueeze(1) * inj_m[ts:te].unsqueeze(-1)
                        ev += float((ec - dy).pow(2).sum().item())
                    if ev < best_ev:
                        best_ev, best_dW = ev, dW
                if best_dW is not None:
                    layer.mlp.shared_expert.down_proj.weight.data.add_(best_dW.to(torch.bfloat16))
                del inj_m, E_traj, a_all, H_q_cur

            H_q_cal = run_layer_states(layer, li, H_q_cal, lc["ple_c"])
            H_q_tst = run_layer_states(layer, li, H_q_tst, lc["ple_t"])
            ref_t = lc["H_bf_out_tst"].float().reshape(-1, hidden_size)
            q_t = H_q_tst.float().reshape(-1, hidden_size)
            cos_l = float(F.cosine_similarity(ref_t, q_t, dim=-1).mean().item())
            sq_l = 10.0 * math.log10(float(ref_t.pow(2).sum().item()) / max(float((ref_t - q_t).pow(2).sum().item()), 1e-12))
            l_rows.append({"li": li, "cos": round(cos_l, 5), "sqnr": round(sq_l, 3), "m8": m8_tag, "rgq": rgq_tag, "qin": qin_tag})
            del layer, sd_copy
            gc.collect()
            torch.cuda.empty_cache()

        fin = l_rows[-1]
        all_results[vname] = {"l05_cos": fin["cos"], "l05_sqnr": fin["sqnr"], "sec": round(time.perf_counter() - tv, 1), "layers": l_rows}
        print(
            f"[{vname:20s}] L00={l_rows[0]['sqnr']:.2f} | L01={l_rows[1]['sqnr']:.2f} | L02={l_rows[2]['sqnr']:.2f} | "
            f"L03={l_rows[3]['sqnr']:.2f} | L04={l_rows[4]['sqnr']:.2f} | L05={fin['sqnr']:.3f} dB (cos={fin['cos']:.5f}) | {all_results[vname]['sec']}s",
            flush=True,
        )

    tot_sec = round(time.perf_counter() - t0, 1)
    _record_spend("ablate_v151_m8_m12", "L40S", tot_sec)
    print("\n" + "=" * 84, flush=True)
    print(f"[M8-M12 ABLATION SUMMARY ({tot_sec}s, ~${tot_sec*0.000542:.3f} L40S, UNSEEN WT2-TEST L05)]", flush=True)
    b0_sq = all_results["B0_M1toM7"]["l05_sqnr"]
    for vn, r in all_results.items():
        print(f"  {vn:22s}: L05 SQNR = {r['l05_sqnr']:6.3f} dB ({r['l05_sqnr']-b0_sq:+.3f} dB) | cos = {r['l05_cos']:.5f}", flush=True)
    print("=" * 84, flush=True)
    return all_results


@app.local_entrypoint()
def main() -> None:
    res = run_ablation_m8_m12.remote()
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "layers"} for k, v in res.items()}, indent=2))
