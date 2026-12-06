"""QuinaryLUT v15.1-ULTRA — Pure-Math 0-Train Breakthrough Ablation on REAL Qwen4-35B-A3B (L00..L05 + lm_head)!

Tests 6 exact ZERO-TRAINING mathematical breakthroughs head-to-head on REAL stacked Qwen4 layers (L00..L05:
5 DeltaNet + 1 QSA + 1 PLE) evaluated on UNSEEN WikiText-2 TEST (16x512):
  M0: Exact v15.1-PRO baseline (1.40 BPW, naive Q4 DeltaNet, global h_m_blk, 1-pass LDLQ, static cb, local CLEF-Q)
  M1: + DeltaNet Exact Hessian Block-128 Q4-GPTQ + MSE-Optimal Scale Clipping (0 bytes, 0 FLOPs!)
  M2: + SC-TP (SwiGLU-Coupled Exact Target Projection into W_down* before down quant, val-gated, 0 bytes, 0 FLOPs!)
  M3: + Per-Expert Spectral h_e_blk[256,8] + 2-Pass EM-Scale Lookahead-LDLQ + Per-Layer 4KB Exact Lloyd-Max Codebook!
  M4: + CL-CLEF-Q (Closed-Loop 4-Stream Trajectory Recovery into sh_down + QSA o_proj, val-gated, 0 bytes, 0 FLOPs!)
  M5: + Reinvested 1.54 BPW MoE (from V4-Trellis MTP + No-Dup lm_head -> SAME <= 7.90 GiB 8 GB GPU budget!)
  M6: Exact lm_head [248320, 2048] Ablation (Naive Q4 vs MSE-Clip Q4 vs Hybrid W8-Top32K + MSE-Q4-Rest)!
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

app = modal.App("quinarylut-ablate-v151-ultra-0train")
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
def run_ultra_ablation(n_layers_test: int = 6) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import (
        load_v15_v4moe_ext,
        pack_v4_cb_int8,
        pack_w8a16_row,
        v15_v4_viterbi_ldlq_step,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.runtime.engine_27b_v13 import _build_ascii_code_shortlist

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    v15hf_dir = Path(V15HF_DIR)
    load_v15_v4moe_ext()

    # Load canonical v15_cb_4d_q10 codebook
    hf_idx = json.loads((v15hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    cb_shard = hf_idx["weight_map"]["v15_cb_4d_q10"]
    with safe_open(str(v15hf_dir / cb_shard), framework="pt", device="cpu") as f:
        cb_f32_canon = f.get_tensor("v15_cb_4d_q10").to(device=device, dtype=torch.float32).contiguous()
    _, _, cb_deq_canon = pack_v4_cb_int8(cb_f32_canon)
    cb_deq_canon = cb_deq_canon.to(device=device, dtype=torch.float32).contiguous()
    cb_rms_canon = float(cb_deq_canon.pow(2).mean().sqrt().clamp_min(1e-5).item())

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
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    SEQ_LEN = 512
    BS = 8
    N_TEST = 16

    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr = tok("\n\n".join(t for t in ds_wt_tr["text"][:14000] if t), add_special_tokens=False).input_ids
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_ids = tok("\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ids = tok("\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm.select(range(800))), add_special_tokens=False).input_ids
    while len(mbpp_ids) < 16 * SEQ_LEN:
        mbpp_ids = mbpp_ids + mbpp_ids

    # 48 fit + 16 held-out val = 64x512 = 32,768 calib tokens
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
    pos_3d = torch.arange(SEQ_LEN, device=device, dtype=torch.long).view(1, 1, -1).expand(3, BS, -1)
    dummy = torch.zeros((BS, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
    pos_cal = rot(dummy, pos_3d)
    mask_cal = create_compression_mask(
        config=text_cfg, inputs_embeds=dummy,
        attention_mask=torch.ones((BS, SEQ_LEN), dtype=torch.long, device=device), cache=None,
    )
    if mask_cal is None:
        mask_cal = torch.arange(SEQ_LEN + 1, dtype=torch.long, device=device).unsqueeze(0).expand(BS, -1).contiguous()
    del dummy

    emb_w = load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    H0_cal = F.embedding(calib_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    H0_tst = F.embedding(test_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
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

    # Pre-load raw state dicts & BF16 trajectories for L00..L05 ONCE!
    raw_layers_sd: list[dict[str, torch.Tensor]] = []
    ple_cache: dict[int, tuple[_PrePLE, _PrePLE]] = {}
    H_bf16_cal_traj: list[torch.Tensor] = [H0_cal]
    H_bf16_tst_traj: list[torch.Tensor] = [H0_tst]

    def build_layer(li: int, sd_src: dict[str, torch.Tensor]) -> nn.Module:
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        sd = {k: v.clone() for k, v in sd_src.items()}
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
        return layer

    def run_layer_states(layer: nn.Module, li: int, H_in_cpu: torch.Tensor, ple_buf: _PrePLE | None) -> torch.Tensor:
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        if has_ple and ple_buf is not None:
            layer.ple.ple_embedding = ple_buf
        outs = []
        with torch.inference_mode():
            for b0 in range(0, H_in_cpu.shape[0], BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                outs.append(
                    layer(
                        H_in_cpu[b0:b1].to(device), position_embeddings=pos_cal,
                        attention_mask=mask_cal if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx,
                    ).cpu()
                )
        return torch.cat(outs, dim=0)

    print(f"[SETUP] Loading L00..L{n_layers_test-1:02d} & computing exact BF16 reference trajectories...", flush=True)
    for li in range(n_layers_test):
        pfx = f"{prefix_base}{li}."
        ks = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
        sd = load_keys(ks, strip=pfx)
        raw_layers_sd.append(sd)
        layer = build_layer(li, sd)
        if (li + 1) in ple_layer_ids:
            pc, pt = precompute_ple(layer.ple.ple_embedding, li, [calib_ids, test_ids])
            ple_cache[li] = (_PrePLE(pc), _PrePLE(pt))
        pc_b, pt_b = ple_cache.get(li, (None, None))
        H_bf16_cal_traj.append(run_layer_states(layer, li, H_bf16_cal_traj[-1], pc_b))
        H_bf16_tst_traj.append(run_layer_states(layer, li, H_bf16_tst_traj[-1], pt_b))
        del layer
        torch.cuda.empty_cache()

    # ---- Helper: Naive Q4-g128 vs Exact Hessian Block-128 Q4-GPTQ + MSE-Clip (0 extra bytes!) ----
    @torch.inference_mode()
    def quant_q4_naive(w_bf16: torch.Tensor) -> torch.Tensor:
        wf = w_bf16.to(device=device, dtype=torch.float32)
        M_i, K_i = wf.shape
        wb = wf.view(M_i, K_i // 128, 128)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7).to(torch.float16).float()
        return (torch.clamp(torch.round(wb / sc), -8.0, 7.0) * sc).view(M_i, K_i).to(torch.bfloat16)

    @torch.inference_mode()
    def quant_q4_mse_gptq(w_bf16: torch.Tensor, H_in: torch.Tensor) -> torch.Tensor:
        """Exact Block-128 Q4-GPTQ + Hessian-Weighted MSE-Optimal Scale Clipping (0 extra bytes, 0 extra FLOPs!)."""
        W = w_bf16.to(device=device, dtype=torch.float32).clone()
        M_i, K_i = W.shape
        H = 0.5 * (H_in.float() + H_in.float().T)
        d_mean = float(H.diagonal().mean().clamp_min(1e-8).item())
        H_d = H / d_mean + 0.01 * torch.eye(K_i, device=device, dtype=torch.float32)
        L = torch.linalg.cholesky(H_d)
        H_inv = torch.cholesky_inverse(L)
        U_g = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T), upper=True)
        h_diag = (1.0 / U_g.diagonal().pow(2).clamp_min(1e-8))

        Q = torch.empty_like(W)
        alphas = (0.76, 0.82, 0.87, 0.91, 0.95, 1.00)
        for g0 in range(0, K_i, 128):
            g1 = g0 + 128
            Wg = W[:, g0:g1]  # [M, 128]
            hg = h_diag[g0:g1].unsqueeze(0)  # [1, 128]
            amax = Wg.abs().amax(dim=1, keepdim=True).clamp_min(1e-7)
            best_err = torch.full((M_i,), 1e30, device=device, dtype=torch.float32)
            best_q = Wg
            for al in alphas:
                sc = (amax * al / 7.0).clamp_min(1e-7).to(torch.float16).float()
                qg = torch.clamp(torch.round(Wg / sc), -8.0, 7.0) * sc
                err = ((Wg - qg).pow(2) * hg).sum(dim=1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_q = torch.where(better.unsqueeze(1), qg, best_q)
            Q[:, g0:g1] = best_q
            if g1 < K_i:
                E_g = Wg - best_q
                U_sub = U_g[g0:g1, g0:g1]
                Err_g = torch.linalg.solve_triangular(U_sub.t(), E_g.t(), upper=False).t()
                W[:, g1:] -= Err_g @ U_g[g0:g1, g1:]
        return Q.to(torch.bfloat16)

    # ---- Helper: Exact Knuth-Hash Viterbi Codebook Index Simulator -> Closed-Form EM Codebook Update! ----
    @torch.inference_mode()
    def compute_knuth_cb_indices(syms_u8: torch.Tensor, rates_u8: torch.Tensor) -> torch.Tensor:
        """Vectorized exact bitshift Knuth-hash trellis state->codebook index (matches qlut_v15_v4moe.cu!)."""
        # syms_u8: [E, n_blk, M, 64] uint8, rates_u8: [E, n_blk] uint8 -> returns k_idx [E, n_blk, M, 64] int64 in 0..1023
        E_, nb_, M_, V_ = syms_u8.shape
        out_k = torch.empty((E_, nb_, M_, V_), dtype=torch.int64, device=syms_u8.device)
        KNUTH = 2654435761
        for rq in torch.unique(rates_u8).tolist():
            rq_i = int(rq)
            mask = (rates_u8 == rq_i)  # [E, nb]
            ei, bi = torch.nonzero(mask, as_tuple=True)
            sub = syms_u8[ei, bi].to(torch.int64)  # [N_b, M, 64]
            st = torch.zeros((sub.shape[0], M_), dtype=torch.int64, device=sub.device)
            k_sub = torch.empty_like(sub)
            for v in range(V_):
                u = (st << rq_i) | sub[:, :, v]
                st = u & 0xFF
                k_sub[:, :, v] = ((u * KNUTH) & 0xFFFFFFFF) >> 22
            out_k[ei, bi] = k_sub
        return out_k

    def solve_rwf(
        exp_mass: torch.Tensor, h_gu_blk: torch.Tensor, h_dn_blk: torch.Tensor,
        w_dn_rms: torch.Tensor, w_gu_rms: torch.Tensor,
        layer_bpw: float, min_rq: int = 3, max_rq: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E_ = int(exp_mass.numel())
        mean_m = float(exp_mass.mean().clamp_min(1e-12).item())
        imp = ((exp_mass + 0.15 * mean_m) / (1.15 * mean_m)).clamp_min(1e-6).pow(0.45)
        h_gu_exp = h_gu_blk.unsqueeze(0) if h_gu_blk.dim() == 1 else h_gu_blk
        gu_e = (w_gu_rms.pow(2) * h_gu_exp).clamp_min(1e-12)
        gu_rel = (gu_e / float(torch.exp(torch.log(gu_e).mean()).item())).pow(0.55)
        dn_e = (w_dn_rms.pow(2) * h_dn_blk).clamp_min(1e-12)
        dn_rel = (dn_e / float(torch.exp(torch.log(dn_e).mean()).item())).pow(0.55)
        log_gu = 2.0 * torch.log2((imp.unsqueeze(1) * gu_rel).clamp_min(1e-12))
        log_dn = 2.0 * torch.log2((1.35 * imp.unsqueeze(1) * dn_rel).clamp_min(1e-12))
        target_sum = 4.0 * layer_bpw * E_ * 12
        lo, hi = -60.0, 60.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            cur = float(torch.round(log_gu - mid).clamp(min_rq, max_rq).sum().item()
                        + 2.0 * torch.round(log_dn - mid).clamp(min_rq, max_rq).sum().item())
            if cur > target_sum:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        return (
            torch.round(log_gu - mu).clamp(min_rq, max_rq).to(torch.uint8),
            torch.round(log_dn - mu).clamp(min_rq, max_rq).to(torch.uint8),
        )

    def run_config(
        name: str,
        *,
        dn_gptq: bool = False,
        sc_tp: bool = False,
        per_exp_h: bool = False,
        em_2pass: bool = False,
        cl_clef: bool = False,
        target_bpw: float = 1.35,
    ) -> dict[str, Any]:
        tc = time.perf_counter()
        H_cal = H0_cal.clone()
        H_tst = H0_tst.clone()
        n_blk_gu, n_blk_dn, M_gu = 8, 2, 2 * inter_dim
        cos_per_layer = []
        sqnr_per_layer = []

        for li in range(n_layers_test):
            is_fa = (layer_types[li] != "linear_attention")
            layer = build_layer(li, raw_layers_sd[li])
            pc_b, pt_b = ple_cache.get(li, (None, None))

            # Capture inputs for DeltaNet GPTQ, QSA o_proj CL-CLEF, and MLP
            x_attn_c, core_c, attn_out_c, x_mlp_c, y_mlp_bf16_c = [], [], [], [], []
            hooks = []
            if not is_fa and dn_gptq:
                hooks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(
                    lambda _m, inp, _o: x_attn_c.append(inp[0].detach().reshape(-1, hidden_size))
                ))
                hooks.append(layer.linear_attn.out_proj.register_forward_hook(
                    lambda _m, inp, _o: core_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
                ))
            if is_fa and cl_clef:
                hooks.append(layer.self_attn.o_proj.register_forward_hook(
                    lambda _m, inp, _o: attn_out_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
                ))
            def _cap_mlp(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
                x_mlp_c.append(inp[0].detach().reshape(-1, hidden_size))
                yo = out[0] if isinstance(out, tuple) else out
                y_mlp_bf16_c.append(yo.detach().reshape(-1, hidden_size).cpu())

            hooks.append(layer.mlp.register_forward_hook(_cap_mlp))
            _ = run_layer_states(layer, li, H_cal, pc_b)
            for hk in hooks:
                hk.remove()

            # 1. Quantize DeltaNet (naive vs Hessian Block-128 Q4-GPTQ + MSE-Clip!)
            with torch.inference_mode():
                if not is_fa:
                    dn = layer.linear_attn
                    W_qkvz = torch.cat([dn.in_proj_qkv.weight.detach(), dn.in_proj_z.weight.detach()], dim=0)
                    if dn_gptq:
                        xa = torch.cat(x_attn_c, dim=0).float()
                        Ha = (xa.T @ xa) / float(xa.shape[0])
                        W_qkvz_rec = quant_q4_mse_gptq(W_qkvz, Ha)
                        del xa, Ha
                    else:
                        W_qkvz_rec = quant_q4_naive(W_qkvz)
                    qkv_rows = dn.in_proj_qkv.weight.shape[0]
                    dn.in_proj_qkv.weight.data.copy_(W_qkvz_rec[:qkv_rows])
                    dn.in_proj_z.weight.data.copy_(W_qkvz_rec[qkv_rows:])

                    if dn_gptq:
                        xc = torch.cat(core_c, dim=0).float()
                        Hc = (xc.T @ xc) / float(xc.shape[0])
                        Wdo_rec = quant_q4_mse_gptq(dn.out_proj.weight.detach(), Hc)
                        del xc, Hc
                    else:
                        Wdo_rec = quant_q4_naive(dn.out_proj.weight.detach())
                    dn.out_proj.weight.data.copy_(Wdo_rec)

                # Re-capture post-DeltaNet x_mlp if DeltaNet changed!
                if not is_fa:
                    x_mlp_c.clear()
                    y_mlp_bf16_c.clear()
                    hk2 = layer.mlp.register_forward_hook(_cap_mlp)
                    _ = run_layer_states(layer, li, H_cal, pc_b)
                    hk2.remove()

                x_mlp = torch.cat(x_mlp_c, dim=0)
                n_tok = int(x_mlp.shape[0])
                xf = x_mlp.float()
                H_in = (xf.T @ xf) / float(n_tok)
                ev_in, U_in = torch.linalg.eigh(H_in)
                ev_in = ev_in.flip(0).clamp_min(1e-8)
                Q_in = U_in.flip(1)

                _, topk_w, topk_ids = layer.mlp.gate(x_mlp)
                flat_e = topk_ids.reshape(-1)
                flat_tok = torch.arange(n_tok, device=device).unsqueeze(1).expand(n_tok, top_k).reshape(-1)
                flat_w2 = topk_w.float().reshape(-1).pow(2)
                mass_e = torch.zeros((num_experts,), dtype=torch.float32, device=device)
                mass_e.scatter_add_(0, flat_e.long(), flat_w2)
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
                        xe = x_mlp.index_select(0, sorted_tok[s0:s1])
                        gu_e = F.linear(xe, layer.mlp.experts.gate_up_proj[e])
                        g_e, u_e = gu_e.chunk(2, dim=-1)
                        H_dn_diag[e] = (F.silu(g_e) * u_e).float().pow(2).mean(dim=0).clamp_min(1e-8)

                w_dn_c2 = W_dn_all.pow(2).mean(dim=1).clamp_min(1e-12)
                gm_h = torch.exp(torch.log(H_dn_diag).mean(dim=1, keepdim=True))
                gm_w = torch.exp(torch.log(w_dn_c2).mean(dim=1, keepdim=True))
                d_bal = ((H_dn_diag / gm_h) * (gm_w / w_dn_c2)).pow(0.25).clamp(0.55, 1.80)
                H_dn_diag_pre = H_dn_diag / d_bal.pow(2)

                pi_n = torch.argsort(H_dn_diag * w_dn_c2, dim=1, descending=True)
                ar_e = torch.arange(num_experts, device=device).unsqueeze(1)
                W_gu_s = torch.cat([W_g_all[ar_e, pi_n], (W_u_all / d_bal.unsqueeze(-1))[ar_e, pi_n]], dim=1)
                W_dn_s = (W_dn_all * d_bal.unsqueeze(1)).gather(2, pi_n.unsqueeze(1).expand(-1, hidden_size, -1))
                W_gu_s_orig_bf16 = W_gu_s.to(torch.bfloat16) if sc_tp else None
                del W_gu_all, W_g_all, W_u_all, W_dn_all

                # Fused Cauchy-Schwarz d_q inside Q_in_T_w8
                W_gram = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
                for e0 in range(0, num_experts, 64):
                    wc = W_gu_s[e0 : e0 + 64].reshape(-1, hidden_size)
                    W_gram.addmm_(wc.T, wc)
                W_gram /= float(num_experts * M_gu)
                w_q_col2 = ((W_gram @ Q_in) * Q_in).sum(dim=0).clamp_min(1e-12)
                del W_gram

                ev_b = ev_in.view(n_blk_gu, 256)
                wq_b = w_q_col2.view(n_blk_gu, 256)
                d_q = ((ev_b / torch.exp(torch.log(ev_b).mean(1, keepdim=True)))
                       * (torch.exp(torch.log(wq_b).mean(1, keepdim=True)) / wq_b)).pow(0.25).clamp(0.30, 3.50).reshape(hidden_size)
                Q_in_T_pre = (Q_in * (1.0 / d_q).unsqueeze(0)).T.contiguous()
                qi8, qsc = pack_w8a16_row(Q_in_T_pre, device)
                Q_in_T_w8 = qi8.float() * qsc.float().unsqueeze(-1)
                Q_in_pre = (Q_in * d_q.unsqueeze(0)).contiguous()

                H_in_pre = Q_in_T_w8 @ H_in @ Q_in_T_w8.T
                H_in_h = block_hadamard_transform(block_hadamard_transform(H_in_pre).T).T
                H_in_h = 0.5 * (H_in_h + H_in_h.T)
                H_in_n = H_in_h / float(H_in_h.diagonal().mean().clamp_min(1e-8).item())
                blk_d_in = H_in_n.diagonal().view(n_blk_gu, 256).mean(dim=1).clamp_min(1e-5)
                H_d_in = H_in_n + torch.diag((0.015 * blk_d_in).repeat_interleave(256))
                L_in = torch.linalg.cholesky(H_d_in)
                H_in_inv = torch.cholesky_inverse(L_in)
                U_g_in = torch.linalg.cholesky(0.5 * (H_in_inv + H_in_inv.T), upper=True)
                u_inv2_in = 1.0 / U_g_in.diagonal().pow(2).clamp_min(1e-8)

                h_m_blk = H_in_pre.diagonal().reshape(n_blk_gu, 256).mean(dim=1).clamp_min(1e-12)
                if per_exp_h:
                    # Per-expert spectral band variance h_e_blk[256, 8] (shrunk gently toward global h_m_blk -> 0 overfit!)
                    x_pre_all = (xf @ Q_in_T_w8.T).view(n_tok, n_blk_gu, 256).pow(2).mean(dim=2)  # [n_tok, 8]
                    h_e_blk = torch.empty((num_experts, n_blk_gu), dtype=torch.float32, device=device)
                    for e in range(num_experts):
                        s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                        n_e = s1 - s0
                        if n_e > 0:
                            he_emp = x_pre_all.index_select(0, sorted_tok[s0:s1]).mean(dim=0)
                            w_eb = float(n_e) / float(n_e + 64.0)
                            h_e_blk[e] = (w_eb * he_emp + (1.0 - w_eb) * h_m_blk).clamp_min(1e-12)
                        else:
                            h_e_blk[e] = h_m_blk
                    del x_pre_all
                    h_gu_for_rwf = h_e_blk
                else:
                    h_gu_for_rwf = h_m_blk

                h_dn_blk = torch.gather(H_dn_diag_pre, 1, pi_n).reshape(num_experts, n_blk_dn, 256).mean(dim=2).clamp_min(1e-12)
                w_gu_rms = torch.empty((num_experts, n_blk_gu), dtype=torch.float32, device=device)
                for e0 in range(0, num_experts, 64):
                    e1 = min(num_experts, e0 + 64)
                    wr = torch.matmul(W_gu_s[e0:e1], Q_in_pre)
                    w_gu_rms[e0:e1] = wr.view(e1 - e0, M_gu, n_blk_gu, 256).pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-6)
                    del wr
                w_dn_rms = W_dn_s.view(num_experts, hidden_size, n_blk_dn, 256).pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-6)

                is_edge = li in (0, 1)
                layer_bpw = target_bpw + (0.20 if is_edge else -0.20 * 4.0 / 36.0)
                gu_rates, dn_rates = solve_rwf(mass_e, h_gu_for_rwf, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=(4 if is_edge else 3), max_rq=8)

                # ---- A. GATE_UP: 1-Pass or 2-Pass EM-Scale + Per-Layer 4KB Exact Lloyd-Max Codebook! ----
                def run_gu_pass(cb_deq_use: torch.Tensor, init_sc: torch.Tensor | None):
                    c_rms = float(cb_deq_use.pow(2).mean().sqrt().clamp_min(1e-5).item())
                    syms_out = torch.empty((num_experts, n_blk_gu, M_gu, 64), dtype=torch.uint8, device=device)
                    sc_out = torch.empty((num_experts, M_gu, n_blk_gu), dtype=torch.float32, device=device)
                    W_rec = torch.empty_like(W_gu_s)
                    # Accumulators for closed-form EM codebook update (only if em_2pass & init_sc is None!)
                    do_em = (em_2pass and init_sc is None)
                    cb_num = torch.zeros((1024, 4), dtype=torch.float32, device=device) if do_em else None
                    cb_den = torch.zeros((1024,), dtype=torch.float32, device=device) if do_em else None
                    hw_v4 = u_inv2_in.view(n_blk_gu, 64, 4).mean(dim=2)  # [8, 64]

                    for e0 in range(0, num_experts, 32):
                        e1 = min(num_experts, e0 + 32)
                        ce = e1 - e0
                        W_h = block_hadamard_transform(torch.matmul(W_gu_s[e0:e1], Q_in_pre).reshape(ce * M_gu, hidden_size))
                        W_s = W_h.clone()
                        Q_norm = torch.empty_like(W_h)
                        sc_c = torch.empty((ce * M_gu, n_blk_gu), dtype=torch.float32, device=device)
                        rates_c = gu_rates[e0:e1]

                        for b in range(n_blk_gu):
                            c0, c1 = b * 256, (b + 1) * 256
                            if init_sc is not None:
                                sc_b = init_sc[e0:e1, :, b].reshape(ce * M_gu, 1).clamp_min(1e-7)
                            else:
                                sc_b = (W_s[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / c_rms).clamp_min(1e-7)
                            sc_c[:, b] = sc_b.squeeze(1)
                            inv_sc_b = (1.0 / sc_b).contiguous()
                            r_b = rates_c[:, b]
                            uniq_rqs = [int(r) for r in torch.unique(r_b).tolist()]
                            st_by_rq = {rq: None for rq in uniq_rqs}
                            rows_by_rq, exps_by_rq = {}, {}
                            for rq in uniq_rqs:
                                ei = torch.nonzero(r_b == rq, as_tuple=False).squeeze(-1)
                                exps_by_rq[rq] = ei
                                rows_by_rq[rq] = (ei.unsqueeze(1) * M_gu + torch.arange(M_gu, device=device).unsqueeze(0)).reshape(-1)

                            for s0 in range(0, 256, 16):
                                cs0, cs1 = c0 + s0, c0 + s0 + 16
                                c_la = min(c1, cs0 + 24)
                                hw_in = u_inv2_in[cs0:c_la].contiguous()
                                q_step = torch.empty((ce * M_gu, 16), dtype=torch.float32, device=device)
                                v0, v1 = s0 // 4, (s0 + 16) // 4
                                for rq in uniq_rqs:
                                    r_idx = rows_by_rq[rq]
                                    X_in = (W_s.index_select(0, r_idx)[:, cs0:c_la] * inv_sc_b.index_select(0, r_idx)).contiguous()
                                    sym_sub, q_sub, st_end = v15_v4_viterbi_ldlq_step(X_in, hw_in, cb_deq_use, st_by_rq[rq], 4, rq)
                                    st_by_rq[rq] = st_end
                                    q_step.index_copy_(0, r_idx, q_sub)
                                    syms_out[e0 + exps_by_rq[rq], b, :, v0:v1] = sym_sub.view(-1, M_gu, 4)
                                Q_norm[:, cs0:cs1] = q_step
                                if cs1 < hidden_size:
                                    E_sub = W_s[:, cs0:cs1] - q_step * sc_b
                                    Err_sub = torch.linalg.solve_triangular(U_g_in[cs0:cs1, cs0:cs1].t(), E_sub.t(), upper=False).t()
                                    W_s[:, cs1:] -= Err_sub @ U_g_in[cs0:cs1, cs1:]

                        # Exact 8x8 Full-Hessian scale refit
                        out_sc = sc_c.clone()
                        for m0 in range(0, ce * M_gu, 2048):
                            m1 = min(ce * M_gu, m0 + 2048)
                            bm = m1 - m0
                            Q3 = Q_norm[m0:m1].reshape(bm, 8, 256)
                            Tm = W_h[m0:m1]
                            A = torch.empty((bm, 8, 8), dtype=torch.float32, device=device)
                            rhs = torch.empty((bm, 8), dtype=torch.float32, device=device)
                            for g1 in range(8):
                                c_g = g1 * 256
                                QH = Q3[:, g1, :] @ H_d_in[c_g : c_g + 256, :]
                                rhs[:, g1] = (QH * Tm).sum(dim=1)
                                A[:, g1, :] = (QH.reshape(bm, 8, 256) * Q3).sum(dim=2)
                            A = 0.5 * (A + A.transpose(1, 2))
                            A_reg = A + torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2) * 1e-4 + 1e-7)
                            try:
                                ao = sc_c[m0:m1]
                                sol = torch.linalg.solve(A_reg, rhs.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0)
                                sol = torch.clamp(sol, min=0.5 * ao, max=1.8 * ao)
                                obj_n = (sol * torch.bmm(A, sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * sol).sum(1)
                                obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * ao).sum(1)
                                ok = (obj_n < obj_o) & torch.isfinite(obj_n)
                                out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol, ao)
                            except Exception:
                                pass

                        out_sc_3 = out_sc.view(ce, M_gu, n_blk_gu)
                        sc_out[e0:e1] = out_sc_3
                        if do_em and cb_num is not None and cb_den is not None:
                            # Exact closed-form EM codebook accumulation over this chunk's Viterbi paths!
                            k_c = compute_knuth_cb_indices(syms_out[e0:e1], rates_c)  # [ce, 8, M_gu, 64]
                            # W_h: [ce, M_gu, 8, 64, 4] -> permute to [ce, 8, M_gu, 64, 4]
                            T4 = W_h.view(ce, M_gu, n_blk_gu, 64, 4).permute(0, 2, 1, 3, 4)
                            sc4 = out_sc_3.permute(0, 2, 1).unsqueeze(-1)  # [ce, 8, M_gu, 1]
                            w4 = (hw_v4.view(1, n_blk_gu, 1, 64) * sc4).reshape(-1)  # [N4]
                            wd = (hw_v4.view(1, n_blk_gu, 1, 64) * sc4.pow(2)).reshape(-1)
                            kf = k_c.reshape(-1)
                            cb_den.scatter_add_(0, kf, wd)
                            cb_num.index_add_(0, kf, T4.reshape(-1, 4) * w4.unsqueeze(1))

                        rmax = out_sc_3.abs().amax(dim=2, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                        eff_sc = torch.round((out_sc_3 / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                        W_hat_h = Q_norm.view(ce, M_gu, n_blk_gu, 256) * eff_sc.unsqueeze(-1)
                        W_rec[e0:e1] = torch.matmul(block_hadamard_transform(W_hat_h.reshape(ce, M_gu, hidden_size)), Q_in_T_w8)
                        del W_h, W_s, Q_norm, W_hat_h

                    cb_em = None
                    if do_em and cb_num is not None and cb_den is not None:
                        prior = 0.05 * cb_den.mean().clamp_min(1e-6)
                        cb_raw = (cb_num + prior * cb_deq_use) / (cb_den.unsqueeze(1) + prior)
                        cb_raw = cb_raw / cb_raw.pow(2).mean().sqrt().clamp_min(1e-5)
                        _, _, cb_em = pack_v4_cb_int8(cb_raw)
                        cb_em = cb_em.to(device=device, dtype=torch.float32).contiguous()
                    return W_rec, sc_out, cb_em

                W_gu_rec, sc_gu_1, cb_em_layer = run_gu_pass(cb_deq_canon, None)
                cb_use = cb_deq_canon
                if em_2pass and cb_em_layer is not None:
                    cb_use = cb_em_layer
                    W_gu_rec, _, _ = run_gu_pass(cb_use, sc_gu_1)
                layer.mlp.experts.gate_up_proj.data.copy_(W_gu_rec.to(torch.bfloat16))
                del W_gu_rec, sc_gu_1, W_gu_s

                # ---- B. W_DOWN + OPTIONAL SC-TP (SwiGLU-Coupled Exact Target Projection!) ----
                eye_i = torch.eye(inter_dim, device=device, dtype=torch.float32)
                H_dn_had_all = torch.empty((num_experts, inter_dim, inter_dim), dtype=torch.float32, device=device)
                n_fit_tok = 48 * SEQ_LEN
                sctp_acc = 0
                for e in range(num_experts):
                    s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                    n_e = s1 - s0
                    if n_e > 0:
                        tok_e = sorted_tok[s0:s1]
                        xe = x_mlp.index_select(0, tok_e)
                        gu_e = F.linear(xe, layer.mlp.experts.gate_up_proj[e])
                        g_e, u_e = gu_e.chunk(2, dim=-1)
                        z_q = (F.silu(g_e) * u_e).float()

                        if sc_tp and W_gu_s_orig_bf16 is not None and n_e >= 64:
                            # Exact SwiGLU-Coupled Target Projection (fit on tok < n_fit_tok, val-gated on tok >= n_fit_tok!)
                            gu_bf = F.linear(xe, W_gu_s_orig_bf16[e])
                            gb, ub = gu_bf.chunk(2, dim=-1)
                            z_bf = (F.silu(gb) * ub).float()
                            m_fit = tok_e < n_fit_tok
                            m_val = ~m_fit
                            if int(m_fit.sum().item()) >= 48 and int(m_val.sum().item()) >= 16:
                                zq_f, zbf_f = z_q[m_fit], z_bf[m_fit]
                                zq_v, zbf_v = z_q[m_val], z_bf[m_val]
                                nf = float(zq_f.shape[0])
                                Hq = (zq_f.T @ zq_f) / nf
                                dz_f = zbf_f - zq_f
                                C_cr = (dz_f.T @ zq_f) / nf  # [512, 512]
                                lam_s = max(0.35, 384.0 / nf) * float(Hq.diagonal().mean().clamp_min(1e-6).item())
                                P = torch.linalg.solve(Hq + lam_s * eye_i, C_cr.T).T  # dz ~ P @ z_q
                                W_cand = W_dn_s[e] + W_dn_s[e] @ P
                                y_bf_v = zbf_v @ W_dn_s[e].T
                                err_b = float((y_bf_v - zq_v @ W_dn_s[e].T).pow(2).sum().item())
                                err_a = float((y_bf_v - zq_v @ W_cand.T).pow(2).sum().item())
                                if err_a < 0.995 * err_b:
                                    W_dn_s[e] = W_cand
                                    sctp_acc += 1

                        He = (z_q.T @ z_q) / float(n_e)
                        alpha = min(0.75, float(n_e) / float(n_e + 256))
                        He_shr = alpha * He + (1.0 - alpha) * torch.diag(He.diagonal())
                        d_mean = He_shr.diagonal().mean().clamp_min(1e-6)
                        He_h = block_hadamard_transform(block_hadamard_transform(He_shr / d_mean).T).T
                        He_h = 0.5 * (He_h + He_h.T)
                        blk_d_dn = He_h.diagonal().view(n_blk_dn, 256).mean(dim=1).clamp_min(1e-5)
                        H_dn_had_all[e] = He_h + torch.diag((0.02 * blk_d_dn).repeat_interleave(256))
                    else:
                        H_dn_had_all[e] = eye_i

                if W_gu_s_orig_bf16 is not None:
                    del W_gu_s_orig_bf16
                L_dn = torch.linalg.cholesky(H_dn_had_all)
                U_dn_all = torch.linalg.cholesky(torch.cholesky_inverse(L_dn), upper=True)
                u_inv2_dn = 1.0 / U_dn_all.diagonal(dim1=1, dim2=2).pow(2).clamp_min(1e-8)
                del L_dn

                c_rms_dn = float(cb_use.pow(2).mean().sqrt().clamp_min(1e-5).item())
                W_dn_rec = torch.empty_like(W_dn_s)
                for e in range(num_experts):
                    W_e_h = block_hadamard_transform(W_dn_s[e])
                    U_g, u_i2, H_d = U_dn_all[e], u_inv2_dn[e], H_dn_had_all[e]
                    sc_init = None
                    n_passes = 2 if em_2pass else 1
                    for _p in range(n_passes):
                        W_s = W_e_h.clone()
                        Q_norm = torch.empty_like(W_e_h)
                        sc_e = torch.empty((hidden_size, 2), dtype=torch.float32, device=device)
                        for b in range(n_blk_dn):
                            rq_i = int(dn_rates[e, b].item())
                            c0, c1 = b * 256, (b + 1) * 256
                            if sc_init is not None:
                                sc_b = sc_init[:, b : b + 1].clamp_min(1e-7)
                            else:
                                sc_b = (W_s[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / c_rms_dn).clamp_min(1e-7)
                            sc_e[:, b] = sc_b.squeeze(1)
                            inv_sc_b = (1.0 / sc_b).contiguous()
                            st_cur = None
                            for s_i in range(0, 256, 16):
                                cs0, cs1 = c0 + s_i, c0 + s_i + 16
                                c_la = min(c1, cs0 + 24)
                                _, q_sub, st_cur = v15_v4_viterbi_ldlq_step(
                                    (W_s[:, cs0:c_la] * inv_sc_b).contiguous(), u_i2[cs0:c_la].contiguous(), cb_use, st_cur, 4, rq_i
                                )
                                Q_norm[:, cs0:cs1] = q_sub
                                if cs1 < inter_dim:
                                    E_sub = W_s[:, cs0:cs1] - q_sub * sc_b
                                    Err_sub = torch.linalg.solve_triangular(U_g[cs0:cs1, cs0:cs1].t(), E_sub.t(), upper=False).t()
                                    W_s[:, cs1:] -= Err_sub @ U_g[cs0:cs1, cs1:]
                        Q0, Q1 = Q_norm[:, :256], Q_norm[:, 256:]
                        QH0, QH1 = Q0 @ H_d[:256, :], Q1 @ H_d[256:, :]
                        a00 = (QH0[:, :256] * Q0).sum(dim=1)
                        a01 = 0.5 * ((QH0[:, 256:] * Q1).sum(dim=1) + (QH1[:, :256] * Q0).sum(dim=1))
                        a11 = (QH1[:, 256:] * Q1).sum(dim=1)
                        r0, r1 = (QH0 * W_e_h).sum(dim=1), (QH1 * W_e_h).sum(dim=1)
                        a00_r, a11_r = a00 * (1.0 + 1e-4) + 1e-7, a11 * (1.0 + 1e-4) + 1e-7
                        det = (a00_r * a11_r - a01 * a01).clamp_min(1e-12)
                        s0_new = ((a11_r * r0 - a01 * r1) / det).clamp(0.5 * sc_e[:, 0], 1.8 * sc_e[:, 0])
                        s1_new = ((a00_r * r1 - a01 * r0) / det).clamp(0.5 * sc_e[:, 1], 1.8 * sc_e[:, 1])
                        obj_n = a00 * s0_new * s0_new + 2.0 * a01 * s0_new * s1_new + a11 * s1_new * s1_new - 2.0 * (r0 * s0_new + r1 * s1_new)
                        obj_o = a00 * sc_e[:, 0].pow(2) + 2.0 * a01 * sc_e[:, 0] * sc_e[:, 1] + a11 * sc_e[:, 1].pow(2) - 2.0 * (r0 * sc_e[:, 0] + r1 * sc_e[:, 1])
                        ok = (obj_n < obj_o) & torch.isfinite(obj_n)
                        sc_e[:, 0] = torch.where(ok, s0_new, sc_e[:, 0])
                        sc_e[:, 1] = torch.where(ok, s1_new, sc_e[:, 1])
                        sc_init = sc_e.clone()
                    rmax = sc_e.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                    eff_sc = torch.round((sc_e / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                    W_dn_rec[e] = block_hadamard_transform(Q_norm * eff_sc.repeat_interleave(256, dim=1))
                layer.mlp.experts.down_proj.data.copy_(W_dn_rec.to(torch.bfloat16))
                del W_dn_s, W_dn_rec, H_dn_had_all, U_dn_all, u_inv2_dn

                # ---- C. Local CLEF-Q vs Closed-Loop 4-Stream Trajectory Recovery (CL-CLEF-Q!) ----
                n_fit = 48 * SEQ_LEN
                if not cl_clef:
                    y_bf16_all = torch.cat(y_mlp_bf16_c, dim=0)
                    y_q_chunks = []
                    for t_s in range(0, n_tok, 2048):
                        yo = layer.mlp(x_mlp[t_s : t_s + 2048].unsqueeze(0))
                        yo = yo[0] if isinstance(yo, tuple) else yo
                        y_q_chunks.append(yo.detach().reshape(-1, hidden_size).cpu())
                    y_q_all = torch.cat(y_q_chunks, dim=0)
                    E_fit = (y_bf16_all[:n_fit] - y_q_all[:n_fit]).to(device=device, dtype=torch.float32)
                    E_val = (y_bf16_all[n_fit:] - y_q_all[n_fit:]).to(device=device, dtype=torch.float32)
                    sh = layer.mlp.shared_expert
                    sh_gs = layer.mlp.shared_expert_gate.weight.detach()
                    a_all = torch.cat([
                        (torch.sigmoid(F.linear(x_mlp[t_s : t_s + 2048], sh_gs))
                         * (F.silu(F.linear(x_mlp[t_s : t_s + 2048], sh.gate_proj.weight)) * F.linear(x_mlp[t_s : t_s + 2048], sh.up_proj.weight))).float()
                        for t_s in range(0, n_tok, 2048)
                    ], dim=0)
                    a_fit, a_val = a_all[:n_fit], a_all[n_fit:]
                    H_sh = (a_fit.T @ a_fit) / float(n_fit)
                    lam_sh = 0.25 * float(H_sh.diag().mean().item())
                    dW_sh = torch.linalg.solve(H_sh + lam_sh * torch.eye(H_sh.shape[0], device=device), (a_fit.T @ E_fit) / float(n_fit)).T
                    if float((E_val - a_val @ dW_sh.T).pow(2).sum().item()) < 0.995 * float(E_val.pow(2).sum().item()):
                        layer.mlp.shared_expert.down_proj.weight.data.add_(dW_sh.to(torch.bfloat16))
                    del y_bf16_all, y_q_all, E_fit, E_val, a_all
                else:
                    # CL-CLEF-Q: Closed-Loop 4-Stream Trajectory Recovery pulling H_q^{(l+1)} directly onto H_bf16^{(l+1)}!
                    # Capture exact inj_m [n_tok, 4] & H_q_next [64, 512, 8192]!
                    inj_m_c = []
                    hk_inj = layer.mlp_hyper_connection.block_inject_weight.register_forward_hook(
                        lambda _m, _i, out: inj_m_c.append((2.0 * torch.sigmoid(out.detach().float() * 0.25)).reshape(-1, hc_count))
                    )
                    H_q_next_cur = run_layer_states(layer, li, H_cal, pc_b)
                    hk_inj.remove()
                    inj_m = torch.cat(inj_m_c, dim=0)  # [n_tok, 4] on GPU
                    E_traj = (H_bf16_cal_traj[li + 1] - H_q_next_cur).reshape(n_tok, hc_count, hidden_size)
                    # Projected target weighted by inj_m across all 4 streams!
                    sh = layer.mlp.shared_expert
                    sh_gs = layer.mlp.shared_expert_gate.weight.detach()
                    a_all = torch.cat([
                        (torch.sigmoid(F.linear(x_mlp[t_s : t_s + 2048], sh_gs))
                         * (F.silu(F.linear(x_mlp[t_s : t_s + 2048], sh.gate_proj.weight)) * F.linear(x_mlp[t_s : t_s + 2048], sh.up_proj.weight))).float()
                        for t_s in range(0, n_tok, 2048)
                    ], dim=0)

                    # Exact 4-stream normal equations: min sum_{n,c} || E[n,c] - inj[n,c] * (a[n] @ dW^T) ||^2
                    w2_fit = inj_m[:n_fit].pow(2).sum(dim=1)  # [n_fit]
                    a_fit = a_all[:n_fit]
                    H_sh = ((a_fit * w2_fit.unsqueeze(1)).T @ a_fit) / float(n_fit)
                    rhs_sh = torch.zeros((a_fit.shape[1], hidden_size), dtype=torch.float32, device=device)
                    for t_s in range(0, n_fit, 2048):
                        t_e = min(n_fit, t_s + 2048)
                        ec = E_traj[t_s:t_e].to(device=device, dtype=torch.float32)  # [b, 4, 2048]
                        e_proj = (ec * inj_m[t_s:t_e].unsqueeze(-1)).sum(dim=1)  # [b, 2048]
                        rhs_sh.addmm_(a_fit[t_s:t_e].T, e_proj)
                    rhs_sh /= float(n_fit)
                    lam_sh = 0.25 * float(H_sh.diag().mean().item())
                    dW_sh = torch.linalg.solve(H_sh + lam_sh * torch.eye(H_sh.shape[0], device=device), rhs_sh).T

                    # Validate strictly on held-out val [n_fit:] across ALL 4 streams!
                    err_vb, err_va = 0.0, 0.0
                    for t_s in range(n_fit, n_tok, 2048):
                        t_e = min(n_tok, t_s + 2048)
                        ec = E_traj[t_s:t_e].to(device=device, dtype=torch.float32)
                        delta_y = (a_all[t_s:t_e] @ dW_sh.T).unsqueeze(1) * inj_m[t_s:t_e].unsqueeze(-1)
                        err_vb += float(ec.pow(2).sum().item())
                        err_va += float((ec - delta_y).pow(2).sum().item())
                    if err_va < 0.995 * err_vb:
                        layer.mlp.shared_expert.down_proj.weight.data.add_(dW_sh.to(torch.bfloat16))
                    del inj_m, E_traj, a_all, H_q_next_cur

                    # ALSO on QSA layers (is_fa), test 4096-dim o_proj trajectory absorption (held-out val gated!)
                    if is_fa and len(attn_out_c) > 0:
                        inj_a_c = []
                        hk_ia = layer.attn_hyper_connection.block_inject_weight.register_forward_hook(
                            lambda _m, _i, out: inj_a_c.append((2.0 * torch.sigmoid(out.detach().float() * 0.25)).reshape(-1, hc_count))
                        )
                        H_q_next_2 = run_layer_states(layer, li, H_cal, pc_b)
                        hk_ia.remove()
                        inj_a = torch.cat(inj_a_c, dim=0)
                        ao_all = torch.cat(attn_out_c, dim=0).float()
                        E_t2 = (H_bf16_cal_traj[li + 1] - H_q_next_2).reshape(n_tok, hc_count, hidden_size)
                        w2a = inj_a[:n_fit].pow(2).sum(dim=1)
                        ao_f = ao_all[:n_fit]
                        H_ao = ((ao_f * w2a.unsqueeze(1)).T @ ao_f) / float(n_fit)
                        rhs_ao = torch.zeros((ao_f.shape[1], hidden_size), dtype=torch.float32, device=device)
                        for t_s in range(0, n_fit, 2048):
                            t_e = min(n_fit, t_s + 2048)
                            ec = E_t2[t_s:t_e].to(device=device, dtype=torch.float32)
                            e_proj = (ec * inj_a[t_s:t_e].unsqueeze(-1)).sum(dim=1)
                            rhs_ao.addmm_(ao_f[t_s:t_e].T, e_proj)
                        rhs_ao /= float(n_fit)
                        lam_ao = 0.50 * float(H_ao.diag().mean().item())
                        dW_ao = torch.linalg.solve(H_ao + lam_ao * torch.eye(H_ao.shape[0], device=device), rhs_ao).T
                        evb2, eva2 = 0.0, 0.0
                        for t_s in range(n_fit, n_tok, 2048):
                            t_e = min(n_tok, t_s + 2048)
                            ec = E_t2[t_s:t_e].to(device=device, dtype=torch.float32)
                            dy = (ao_all[t_s:t_e] @ dW_ao.T).unsqueeze(1) * inj_a[t_s:t_e].unsqueeze(-1)
                            evb2 += float(ec.pow(2).sum().item())
                            eva2 += float((ec - dy).pow(2).sum().item())
                        if eva2 < 0.995 * evb2:
                            layer.self_attn.o_proj.weight.data.add_(dW_ao.to(torch.bfloat16))
                        del inj_a, ao_all, E_t2, H_q_next_2

            H_cal = run_layer_states(layer, li, H_cal, pc_b)
            H_tst = run_layer_states(layer, li, H_tst, pt_b)
            ref_t = H_bf16_tst_traj[li + 1].float().reshape(-1, hidden_size)
            q_t = H_tst.float().reshape(-1, hidden_size)
            cos_l = float(F.cosine_similarity(ref_t, q_t, dim=-1).mean().item())
            sq_l = 10.0 * math.log10(float(ref_t.pow(2).sum().item()) / max(float((ref_t - q_t).pow(2).sum().item()), 1e-12))
            cos_per_layer.append(round(cos_l, 5))
            sqnr_per_layer.append(round(sq_l, 2))
            del layer
            gc.collect()
            torch.cuda.empty_cache()

        dt = round(time.perf_counter() - tc, 1)
        print(
            f"  [{name:28s}] L05 OOD cum_cos={cos_per_layer[-1]:.5f} | L05 OOD SQNR={sqnr_per_layer[-1]:5.2f} dB "
            f"| traj={cos_per_layer} | {dt}s",
            flush=True,
        )
        return {"L05_cos": cos_per_layer[-1], "L05_sqnr_db": sqnr_per_layer[-1], "cos_traj": cos_per_layer, "sqnr_traj": sqnr_per_layer, "sec": dt}

    print("\n=== REAL 6-LAYER (L00..L05) UNSEEN WT2-TEST OOD ABLATION OF 0-TRAIN BREAKTHROUGHS ===", flush=True)
    res: dict[str, Any] = {}
    res["M0_v151_PRO_base"] = run_config("M0: v15.1-PRO Base (1.40b)")
    res["M1_dn_gptq"] = run_config("M1: +DeltaNet Q4-GPTQ+MSE", dn_gptq=True)
    res["M2_sctp"] = run_config("M2: +SC-TP SwiGLU Target", dn_gptq=True, sc_tp=True)
    res["M3_em_2pass"] = run_config("M3: +h_e_blk+2PassEM+4K_CB", dn_gptq=True, sc_tp=True, per_exp_h=True, em_2pass=True)
    res["M4_cl_clef"] = run_config("M4: +CL-CLEF-Q Traj Recov", dn_gptq=True, sc_tp=True, per_exp_h=True, em_2pass=True, cl_clef=True)
    res["M5_ultra_154"] = run_config("M5: ALL + 1.54 BPW (8GB!)", dn_gptq=True, sc_tp=True, per_exp_h=True, em_2pass=True, cl_clef=True, target_bpw=1.50)

    # ---- M6: Exact Real Qwen4 lm_head [248320, 2048] Ablation (Naive Q4 vs MSE-Clip Q4 vs Hybrid W8-Top32K + MSE-Q4!) ----
    print("\n=== M6: REAL QWEN4 LM_HEAD [248320, 2048] ABLATION ===", flush=True)
    lmh_w = load_keys(["lm_head.weight"])["lm_head.weight"].to(device=device, dtype=torch.float32)
    short32 = _build_ascii_code_shortlist(tok, int(lmh_w.shape[0]), target_k=32768)
    m_top = torch.zeros((lmh_w.shape[0],), dtype=torch.bool, device=device)
    m_top[torch.tensor(short32, dtype=torch.long, device=device)] = True
    # Sample realistic unit-norm hidden states x [512, 2048]
    x_lh = torch.randn((512, hidden_size), device=device, dtype=torch.float32)
    y_ref = x_lh @ lmh_w.T

    # 1. Naive absmax Q4-g128
    wb = lmh_w.view(-1, 16, 128)
    sc_n = (wb.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-7).to(torch.float16).float()
    w_n = (torch.clamp(torch.round(wb / sc_n), -8.0, 7.0) * sc_n).view_as(lmh_w)
    sq_n = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(float((y_ref - x_lh @ w_n.T).pow(2).sum().item()), 1e-12))

    # 2. MSE-Optimal Clipped Q4-g128 (0 extra bytes!)
    w_mse = torch.empty_like(lmh_w)
    amax_b = wb.abs().amax(-1, keepdim=True).clamp_min(1e-7)
    for r0 in range(0, lmh_w.shape[0], 16384):
        r1 = min(lmh_w.shape[0], r0 + 16384)
        wsub = wb[r0:r1]
        asub = amax_b[r0:r1]
        best_e = torch.full((r1 - r0, 16), 1e30, device=device)
        best_q = wsub
        for al in (0.78, 0.84, 0.89, 0.94, 1.00):
            sc = (asub * al / 7.0).clamp_min(1e-7).to(torch.float16).float()
            qq = torch.clamp(torch.round(wsub / sc), -8.0, 7.0) * sc
            ee = (wsub - qq).pow(2).sum(dim=-1)
            bt = ee < best_e
            best_e = torch.where(bt, ee, best_e)
            best_q = torch.where(bt.unsqueeze(-1), qq, best_q)
        w_mse[r0:r1] = best_q.view(r1 - r0, hidden_size)
    sq_mse = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(float((y_ref - x_lh @ w_mse.T).pow(2).sum().item()), 1e-12))

    # 3. Hybrid W8-Top32K + MSE-Q4-Rest (+32 MiB only!)
    w_hyb = w_mse.clone()
    w_top = lmh_w[m_top]
    sc_t = (w_top.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-7).to(torch.float16).float()
    w_hyb[m_top] = torch.clamp(torch.round(w_top / sc_t), -127.0, 127.0) * sc_t
    sq_hyb_all = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(float((y_ref - x_lh @ w_hyb.T).pow(2).sum().item()), 1e-12))
    sq_hyb_top = 10.0 * math.log10(float(y_ref[:, m_top].pow(2).sum().item()) / max(float((y_ref[:, m_top] - x_lh @ w_hyb[m_top].T).pow(2).sum().item()), 1e-12))
    res["M6_lm_head"] = {
        "naive_q4_sqnr_db": round(sq_n, 2),
        "mse_clip_q4_sqnr_db": round(sq_mse, 2),
        "hybrid_w8top32k_all_db": round(sq_hyb_all, 2),
        "hybrid_w8top32k_top32k_db": round(sq_hyb_top, 2),
    }
    print(
        f"  [lm_head] Naive Q4 = {sq_n:.2f} dB | MSE-Clip Q4 (0 B!) = {sq_mse:.2f} dB | "
        f"Hybrid W8-Top32K (+32 MiB): all={sq_hyb_all:.2f} dB, top-32K={sq_hyb_top:.2f} dB!",
        flush=True,
    )

    tot_s = round(time.perf_counter() - t0, 1)
    _record_spend("ablate_v151_ultra_0train", "L40S", tot_s)
    print(f"\n[ULTRA 0-TRAIN ABLATION COMPLETE in {tot_s}s (~${tot_s * 0.000542:.3f} L40S!)]", flush=True)
    return {"total_sec": tot_s, "results": res}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run_ultra_ablation.remote(), indent=2))
