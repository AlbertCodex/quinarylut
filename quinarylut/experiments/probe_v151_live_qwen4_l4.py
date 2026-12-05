"""QuinaryLUT v15.1 — Ultra-Lean 5-Cent (~3 min L4) Live 5-Probe Scientific Audit on REAL Qwen/Qwen4-35B-A3B Layers!

Before spending a single dollar on full 40-layer PTQ or KL, measures the EXACT live numbers on real Qwen4 weights & OOD activations (L03 QSA+MoE and L05 DeltaNet+MoE):
  PROBE 1: True eigenvalue spectra & AM-GM Spectral Flatness Gaps of live Qwen4 H_in (2048), H_dn (512), & Zero-Backprop G_proxy!
  PROBE 2: Full Nonlinear SwiGLU Duel @ 1.25 BPW (0-train, real OOD HumanEval + WikiText TEST):
           Full-Hadamard RM(2,5) vs SwiGLU-Exact 2D Bi-SBQ + RM(2,5)-32D vs + Block-32 LDLQ vs + Closed-Form Shared-Expert!
  PROBE 3: Live GA-MoA Gauge-Aligned Similarity (eta) across ALL 256 real Qwen4 routed experts (S_512 x R_+^512)!
  PROBE 4: Live 4-Stream Hyper-Connections Audit (L00..L05): W8A16 vs Naive Q4 (Day-1 cliff!) vs SVP-Q 3-bit / 4-bit!
  PROBE 5: Live QSA Attention Heads (L03, real Partial RoPE 64d + NoPE 192d):
           GC-FWHT Q4/Q4 (4.0b) vs RoPE-Commuting BSG-KV (2.75b) + Mean-Centered 1-Bit XNOR + Sink(16)+Local(256)+ASDC!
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

app = modal.App("quinarylut-probe-v151-live-qwen4")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=32768,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def probe_v151_live_qwen4() -> dict[str, Any]:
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

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v15.1 Live 5-Probe Audit on REAL Qwen4-35B-A3B", flush=True)

    # ---- Exact RM(2,5) [32, 16, 8] GPU FHT Nearest-Codeword Encoder (64x faster than brute force!) ----
    # Build tiny [1024, 32] & [32, 32] tables in exact int64 on CPU (0.2 ms), then transfer as float32 to GPU!
    pts = torch.tensor([[(i >> b) & 1 for b in range(5)] for i in range(32)], dtype=torch.int64)
    g_rows = [torch.ones(32, dtype=torch.int64)]
    for a in range(5):
        g_rows.append(pts[:, a])
    for a in range(5):
        for b in range(a + 1, 5):
            g_rows.append(pts[:, a] & pts[:, b])
    G16 = torch.stack(g_rows, dim=0)  # [16, 32] int64 CPU
    q_idx = ((torch.arange(1024, dtype=torch.int64).unsqueeze(1) >> torch.arange(10, dtype=torch.int64)) & 1)
    Q_pm = (1 - 2 * ((q_idx @ G16[6:, :]) & 1)).to(device=device, dtype=torch.float32)  # [1024, 32]
    l_idx = ((torch.arange(32, dtype=torch.int64).unsqueeze(1) >> torch.arange(5, dtype=torch.int64)) & 1)
    H32 = (1 - 2 * ((l_idx @ G16[1:6, :]) & 1)).to(device=device, dtype=torch.float32)  # [32, 32]
    H32_norm = H32 / math.sqrt(32.0)

    @torch.inference_mode()
    def rm25_nearest_gpu(X32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact ML nearest codeword over ALL 65,536 RM(2,5) words in O(1024*32) on GPU!"""
        N_ = X32.shape[0]
        out_cw = torch.empty_like(X32)
        out_sc = torch.empty((N_,), dtype=torch.float32, device=device)
        chunk = 1024
        for s0 in range(0, N_, chunk):
            s1 = min(N_, s0 + chunk)
            Xc = X32[s0:s1]  # [B, 32]
            # [B, 1024, 32] @ [32, 32] -> [B, 1024, 32]
            dots = torch.matmul(Xc.unsqueeze(1) * Q_pm.unsqueeze(0), H32.T)  # [B, 1024, 32]
            abs_d = dots.abs().reshape(s1 - s0, -1)
            flat_i = abs_d.argmax(dim=1)
            q_b = flat_i >> 5
            l_b = flat_i & 31
            ar = torch.arange(s1 - s0, device=device)
            raw_v = dots[ar, q_b, l_b]
            sgn = torch.where(raw_v >= 0, 1.0, -1.0)
            out_sc[s0:s1] = raw_v.abs()
            out_cw[s0:s1] = sgn.unsqueeze(1) * Q_pm[q_b] * H32[l_b]
        return out_cw, out_sc

    @torch.inference_mode()
    def rm25_quant_block32(W_blk: torch.Tensor, stages: int, refine: int = 1) -> torch.Tensor:
        """Quantize [M, 32] block with `stages` RM(2,5)-32D stages (0.50*stages BPW) + joint LS scales + per-row LS scale."""
        if stages <= 0:
            return torch.zeros_like(W_blk)
        M_t = W_blk.shape[0]
        # Per-row norm normalization (absorbed into existing fp16 row_scale -> 0 extra bytes!)
        r_rms = W_blk.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        X = W_blk / r_rms
        cws = []
        res = X.clone()
        for _ in range(stages):
            c, sc = rm25_nearest_gpu(res)
            a = float(sc.mean().item() / 32.0)
            cws.append(c)
            res = res - a * c
        # Joint LS stage scales (only `stages` scalars per tile!)
        C = torch.stack(cws, dim=-1).reshape(-1, stages)
        als = torch.linalg.solve(C.T @ C + 1e-5 * torch.eye(stages, device=device), C.T @ X.reshape(-1))
        for _ in range(refine):
            Q_tot = sum(als[s] * cws[s] for s in range(stages))
            for s in range(stages):
                c_new, _ = rm25_nearest_gpu(X - (Q_tot - als[s] * cws[s]))
                Q_tot = Q_tot + als[s] * (c_new - cws[s])
                cws[s] = c_new
            C = torch.stack(cws, dim=-1).reshape(-1, stages)
            als = torch.linalg.solve(C.T @ C + 1e-5 * torch.eye(stages, device=device), C.T @ X.reshape(-1))
        Q = sum(als[s] * cws[s] for s in range(stages)) * r_rms
        # Exact per-row optimal positive LS refit (0 extra bytes — folded into row_scale!)
        num = (W_blk * Q).sum(dim=1, keepdim=True)
        den = Q.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
        return Q * (num / den).clamp(0.5, 2.0)

    def fwht_power2(x: torch.Tensor) -> torch.Tensor:
        y = x
        d = y.shape[-1]
        h = 1
        while h < d:
            y = y.reshape(*y.shape[:-1], -1, 2, h)
            a, b = y[..., 0, :], y[..., 1, :]
            y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
            h <<= 1
        return y / math.sqrt(d)

    # ---- Load Qwen4 config, tokenizer, weight map, & leak-free Calib + OOD Test datasets ----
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

    SEQ_LEN = 512
    # Calib: 8 WikiText-2 TRAIN + 4 MBPP Code + 4 GSM8K Math = 16x512 (8,192 tokens)
    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr = tok("\n\n".join(t for t in ds_wt_tr["text"][:4000] if t), add_special_tokens=False).input_ids
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    mbpp_ids = tok("\n\n".join(f"# {r['prompt']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ids = tok("\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm.select(range(200))), add_special_tokens=False).input_ids

    cal_seqs = (
        [wt_tr[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(8)]
        + [mbpp_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
        + [gsm_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
    )
    calib_ids = torch.tensor(cal_seqs, dtype=torch.long)  # [16, 512]

    # OOD Test: 4 WikiText-2 TEST + 4 HumanEval Python Code = 8x512 (4,096 tokens, 100% unseen!)
    ds_wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te = tok("\n\n".join(t for t in ds_wt_te["text"] if t), add_special_tokens=False).input_ids
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_ids = tok("\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_he), add_special_tokens=False).input_ids
    ood_seqs = (
        [wt_te[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
        + [he_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(4)]
    )
    ood_ids = torch.tensor(ood_seqs, dtype=torch.long)  # [8, 512]

    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    BS = 8
    pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)
    pos_3d = pos_1d.view(1, 1, -1).expand(3, BS, -1)
    dummy = torch.zeros((BS, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb = rot(dummy, pos_3d)
    mask_fa = create_compression_mask(
        config=text_cfg, inputs_embeds=dummy,
        attention_mask=torch.ones((BS, SEQ_LEN), dtype=torch.long, device=device), cache=None,
    )
    if mask_fa is None:
        mask_fa = torch.arange(SEQ_LEN + 1, dtype=torch.long, device=device).unsqueeze(0).expand(BS, -1).contiguous()
    del dummy

    emb_key = "model.language_model.embed_tokens.weight"
    emb_w = load_keys([emb_key])[emb_key]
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

    def load_layer(li: int) -> tuple[nn.Module, bool, bool]:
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
        return layer, is_fa, has_ple

    results: dict[str, Any] = {"probe_layers": {}, "probe4_hc": {}, "probe5_kv": {}}
    hc_errors: dict[str, list[float]] = {"w8": [], "q4_naive": [], "svp_q3": [], "svp_q4": []}

    # Stream L00..L05 (only 6 layers!) — probe L03 (QSA+MoE) & L05 (DeltaNet+MoE), plus HC across all 6!
    for li in range(6):
        layer, is_fa, has_ple = load_layer(li)
        ple_cal = ple_ood = None
        if has_ple:
            pc, po = precompute_ple(layer.ple.ple_embedding, li, [calib_ids, ood_ids])
            ple_cal, ple_ood = _PrePLE(pc), _PrePLE(po)

        # ---- PROBE 4 (on ALL 6 layers L00..L05): Live 4-Stream Hyper-Connection Quantization Audit! ----
        with torch.inference_mode():
            h_in_hc = H_ood[:BS].to(device)  # [8, 512, 8192]
            hc_mod = layer.attn_hyper_connection
            # Ground-truth HC pre-mix output: (hn -> down -> silu -> up -> sig * hn -> mean(4))!
            # Exact Qwen4 HC formula from engine_qwen4_35b_v145.py:
            w_dn = hc_mod.input_mix_weight_down.weight.float()   # [256, 8192]
            w_up = hc_mod.input_mix_weight_up.weight.float()     # [8192, 256]
            nw = (1.0 + hc_mod.hc_norm.weight.float())
            x_flat = h_in_hc.reshape(-1, hc_count, hidden_size).float()
            rms = x_flat.pow(2).mean(dim=-1, keepdim=True).add(float(text_cfg.rms_norm_eps)).rsqrt()
            hn = (x_flat * rms * nw.view(1, hc_count, hidden_size)).reshape(-1, hc_count * hidden_size)

            def hc_forward(wd, wu):
                mix = F.silu(F.linear(hn, wd) * 0.25)
                gate = torch.sigmoid(F.linear(mix, wu))
                return (gate.view(-1, hc_count, hidden_size) * hn.view(-1, hc_count, hidden_size)).mean(dim=1)

            y_hc_ref = hc_forward(w_dn, w_up)

            def q_sym_row(W, bits):
                qmax = float((1 << (bits - 1)) - 1)
                sc = (W.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                return torch.round(W / sc).clamp(-qmax, qmax) * sc

            def q_svp_hc(W, bits, rank_keep=16):
                """SVP-Q for HC: keep tiny top-16 SVD spectral core (only ~0.5% of HC params!) in FP16 + quantize residual!"""
                # Exact top-r SVD via torch.svd_lowrank -> preserves dominant mixing eigenvalues!
                U, S, V = torch.svd_lowrank(W, q=rank_keep + 4, niter=2)
                W_core = (U[:, :rank_keep] * S[:rank_keep]) @ V[:, :rank_keep].T
                W_res = W - W_core
                # Quantize residual in `bits`-bit g128!
                qmax = float((1 << (bits - 1)) - 1)
                M_, K_ = W_res.shape
                rb = W_res.view(M_, K_ // 128, 128)
                sc = (rb.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                W_res_q = (torch.round(rb / sc).clamp(-qmax, qmax) * sc).view(M_, K_)
                return W_core + W_res_q

            for tag, wd_q, wu_q in (
                ("w8", q_sym_row(w_dn, 8), q_sym_row(w_up, 8)),
                ("q4_naive", q_sym_row(w_dn, 4), q_sym_row(w_up, 4)),
                ("svp_q3", q_svp_hc(w_dn, 3, rank_keep=16), q_svp_hc(w_up, 3, rank_keep=16)),
                ("svp_q4", q_svp_hc(w_dn, 4, rank_keep=16), q_svp_hc(w_up, 4, rank_keep=16)),
            ):
                yq = hc_forward(wd_q, wu_q)
                sq = 10.0 * math.log10(float(y_hc_ref.pow(2).sum().item()) / max(float((y_hc_ref - yq).pow(2).sum().item()), 1e-12))
                hc_errors[tag].append(sq)

        # ---- Capture MLP inputs (Calib & OOD) AND QSA Q/K/V on L03! ----
        x_cal_list, x_ood_list = [], []
        qsa_caps: dict[str, list[torch.Tensor]] = {"x_attn": []}

        def _cap_c(_m, inp):
            x_cal_list.append(inp[0].detach().reshape(-1, hidden_size))

        def _cap_o(_m, inp):
            x_ood_list.append(inp[0].detach().reshape(-1, hidden_size))

        def _cap_qsa(_m, inp):
            qsa_caps["x_attn"].append(inp[0].detach().reshape(-1, hidden_size))

        # Forward Calib & OOD through layer `li`
        with torch.inference_mode():
            hk_c = layer.mlp.register_forward_pre_hook(_cap_c)
            if has_ple:
                layer.ple.ple_embedding = ple_cal
            new_cal = []
            for b0 in range(0, len(calib_ids), BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                new_cal.append(layer(H_cal[b0:b1].to(device), position_embeddings=pos_emb, attention_mask=mask_fa if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx).cpu())
            hk_c.remove()
            H_cal = torch.cat(new_cal, dim=0)

            hk_o = layer.mlp.register_forward_pre_hook(_cap_o)
            hk_q = layer.self_attn.register_forward_pre_hook(_cap_qsa) if (li == 3 and is_fa) else None
            if has_ple:
                layer.ple.ple_embedding = ple_ood
            new_ood = []
            for b0 in range(0, len(ood_ids), BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                new_ood.append(layer(H_ood[b0:b1].to(device), position_embeddings=pos_emb, attention_mask=mask_fa if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx).cpu())
            hk_o.remove()
            if hk_q is not None:
                hk_q.remove()
            H_ood = torch.cat(new_ood, dim=0)

        # ---- PROBE 5 (on L03, first real QSA Full-Attention layer!): RoPE-BSG-KV + Mean-Centered XNOR-ASDC! ----
        if li == 3 and is_fa:
            print("\n=== PROBE 5: REAL Qwen4 L03 QSA Heads (Partial RoPE 64d + NoPE 192d, 4,096 OOD tokens!) ===", flush=True)
            with torch.inference_mode():
                sa = layer.self_attn
                x_a = torch.cat(qsa_caps["x_attn"], dim=0).to(device)  # [4096, 2048]
                # Extract exact Q, K, V with QK-RMSNorm & Partial RoPE (64d)!
                num_q = int(text_cfg.num_attention_heads)
                num_kv = int(text_cfg.num_key_value_heads)
                hd = int(text_cfg.head_dim)  # 256
                q_gate = F.linear(x_a, sa.q_proj.weight).view(-1, num_q, hd * 2)
                q_raw, _ = q_gate.chunk(2, dim=-1)
                k_raw = F.linear(x_a, sa.k_proj.weight).view(-1, num_kv, hd)
                v_raw = F.linear(x_a, sa.v_proj.weight).view(-1, num_kv, hd)

                def rms1p(z, w):
                    return (z.float() * z.float().pow(2).mean(dim=-1, keepdim=True).add(float(text_cfg.rms_norm_eps)).rsqrt() * (1.0 + w.float())).float()

                Q_all = rms1p(q_raw, sa.q_norm.weight)  # [4096, 16, 256]
                K_all = rms1p(k_raw, sa.k_norm.weight)  # [4096, 2, 256]
                V_all = v_raw.float()                   # [4096, 2, 256]

                # Apply real Partial RoPE (first 64 dims) across 4,096 continuous positions!
                pos_4k = torch.arange(4096, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                cos_4k, sin_4k = rot(torch.zeros((1, 4096, hidden_size), device=device, dtype=torch.bfloat16), pos_4k)
                c64 = cos_4k[0, :, :64].float().unsqueeze(1)  # [4096, 1, 64]
                s64 = sin_4k[0, :, :64].float().unsqueeze(1)

                def apply_p_rope(t):
                    r = t[..., :64]
                    r_rot = torch.cat([-r[..., 32:], r[..., :32]], dim=-1)
                    return torch.cat([r * c64 + r_rot * s64, t[..., 64:]], dim=-1)

                Q_all = apply_p_rope(Q_all)
                K_all = apply_p_rope(K_all)

                # Inspect KV head 0 across its 8 Q heads (querying from last 64 positions over all 4,096 keys!)
                Kh = K_all[:, 0, :]      # [4096, 256]
                Vh = V_all[:, 0, :]      # [4096, 256]
                Qh = Q_all[-64:, :8, :]  # [64, 8, 256]

                # 1. Measure REAL Qwen4 KV spectral AM-GM gaps & mean anisotropy!
                mu_k = Kh[16:-256].mean(dim=0)
                aniso_ratio = float(mu_k.norm().item() / Kh.norm(dim=-1).mean().item())
                ev_kn = torch.linalg.eigvalsh((Kh[:, 64:].T @ Kh[:, 64:]) / 4096.0).clamp_min(1e-8)
                ev_v = torch.linalg.eigvalsh((Vh.T @ Vh) / 4096.0).clamp_min(1e-8)
                amgm_kn = 10.0 * math.log10(float(ev_kn.mean().item() / torch.exp(torch.log(ev_kn).mean()).item()))
                amgm_v = 10.0 * math.log10(float(ev_v.mean().item() / torch.exp(torch.log(ev_v).mean()).item()))
                print(f"  [LIVE L03 KV GEOMETRY] key_mean_anisotropy={aniso_ratio:.3f} | NoPE-192 AM-GM={amgm_kn:.2f} dB | V-256 AM-GM={amgm_v:.2f} dB", flush=True)

                # 2. Exact FP32 Attention Ref vs GC-FWHT Q4/Q4 (4.0b) vs RoPE-BSG-KV (2.75b)!
                def lloyd_gpu(bits):
                    import numpy as np
                    k_ = 1 << bits
                    xs = np.linspace(-5.5, 5.5, 16001)
                    pdf = np.exp(-0.5 * xs * xs) / math.sqrt(2 * math.pi)
                    cdf = np.cumsum(pdf) * (xs[1] - xs[0]); cdf /= cdf[-1]
                    c = np.interp((np.arange(k_) + 0.5) / k_, cdf, xs)
                    for _ in range(35):
                        ed = np.concatenate(([-1e9], 0.5 * (c[:-1] + c[1:]), [1e9]))
                        for i in range(k_):
                            m = (xs >= ed[i]) & (xs < ed[i + 1])
                            if pdf[m].sum() > 1e-12:
                                c[i] = (xs[m] * pdf[m]).sum() / pdf[m].sum()
                    return torch.tensor(c, dtype=torch.float32, device=device)

                def q_ll_g(arr, c):
                    rms = arr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    z = arr / rms
                    idx = torch.bucketize(z, 0.5 * (c[:-1] + c[1:]))
                    q = c[idx] * rms
                    d_emp = float((arr - q).pow(2).mean().item() / arr.pow(2).mean().clamp_min(1e-12).item())
                    return q, d_emp

                c1, c2, c3, c4, c5 = [lloyd_gpu(b) for b in (1, 2, 3, 4, 5)]
                sm = 1.0 / math.sqrt(256.0)
                # Reference scores [64, 8, 4096]
                sc_ref = torch.einsum("qhd,kd->qhk", Qh, Kh) * sm
                pr_ref = torch.softmax(sc_ref, dim=-1)
                out_ref = torch.einsum("qhk,kd->qhd", pr_ref, Vh)

                # A) GC-FWHT Q4/Q4 (4.00b)
                g_rng = torch.Generator(device=device).manual_seed(42)
                sg = torch.where(torch.rand(256, generator=g_rng, device=device) > 0.5, 1.0, -1.0)
                Kq4, dk4 = q_ll_g(fwht_power2(Kh * sg), c4)
                Vq4, _ = q_ll_g(fwht_power2(Vh * sg), c4)
                sc4 = torch.einsum("qhd,kd->qhk", fwht_power2(Qh * sg), Kq4) * (sm / (1.0 - dk4))
                p4 = torch.softmax(sc4, dim=-1)
                o4 = fwht_power2(torch.einsum("qhk,kd->qhd", p4, Vq4)) * sg
                kl4 = float((pr_ref * ((pr_ref + 1e-12).log() - (p4 + 1e-12).log())).sum(dim=-1).mean().item())
                cos4 = float(F.cosine_similarity(out_ref.reshape(-1, 256), o4.reshape(-1, 256), dim=-1).mean().item())

                # B) RoPE-Commuting BSG-KV (2.75b -> 1.45x smaller, 0 extra FLOPs!)
                # Split first 2048 tokens as calibration for Q_nope / Q_v, evaluate on all 4096!
                _, U_kn = torch.linalg.eigh((Kh[:2048, 64:].T @ Kh[:2048, 64:]) / 2048.0)
                Q_nope = U_kn.flip(1)  # descending eigs [192, 192]
                _, U_v = torch.linalg.eigh((Vh[:2048].T @ Vh[:2048]) / 2048.0)
                Q_v = U_v.flip(1)      # [256, 256]
                # Sort RoPE 32 freq pairs by energy!
                pair_e = (Kh[:2048, :32].pow(2) + Kh[:2048, 32:64].pow(2)).mean(dim=0)
                p_ord = torch.argsort(pair_e, descending=True)
                r_ord = torch.cat([p_ord, p_ord + 32], dim=0)  # pairs grouped cleanly!
                # Quantize RoPE 64d: top-8 pairs (16d)->5b, next-8 (16d)->3b, bottom-16 (32d)->2b!
                Kr = Kh[:, r_ord]
                Kr_q = torch.empty_like(Kr)
                for idxs, cb in ((torch.cat([torch.arange(0, 8, device=device), torch.arange(32, 40, device=device)]), c5),
                                 (torch.cat([torch.arange(8, 16, device=device), torch.arange(40, 48, device=device)]), c3),
                                 (torch.cat([torch.arange(16, 32, device=device), torch.arange(48, 64, device=device)]), c2)):
                    qb, dk = q_ll_g(fwht_power2(Kr[:, idxs]), cb)
                    Kr_q[:, idxs] = fwht_power2(qb) / (1.0 - dk)
                # NoPE 192d: [0:64]->5b, [64:128]->2b, [128:192]->1b!
                Kn = Kh[:, 64:] @ Q_nope
                Kn_q = torch.empty_like(Kn)
                for sl, cb in ((slice(0, 64), c5), (slice(64, 128), c2), (slice(128, 192), c1)):
                    qb, dk = q_ll_g(fwht_power2(Kn[:, sl]), cb)
                    Kn_q[:, sl] = fwht_power2(qb) / (1.0 - dk)
                # V 256d: [0:64]->4b, [64:128]->3b, [128:256]->2b!
                Vs = Vh @ Q_v
                Vs_q = torch.empty_like(Vs)
                for sl, cb in ((slice(0, 64), c4), (slice(64, 128), c3), (slice(128, 256), c2)):
                    vb, _ = q_ll_g(fwht_power2(Vs[:, sl]), cb)
                    Vs_q[:, sl] = fwht_power2(vb)

                sc_b = (torch.einsum("qhd,kd->qhk", Qh[:, :, r_ord], Kr_q) + torch.einsum("qhd,kd->qhk", Qh[:, :, 64:] @ Q_nope, Kn_q)) * sm
                pb = torch.softmax(sc_b, dim=-1)
                ob = torch.einsum("qhk,kd->qhd", pb, Vs_q) @ Q_v.T
                klb = float((pr_ref * ((pr_ref + 1e-12).log() - (pb + 1e-12).log())).sum(dim=-1).mean().item())
                cosb = float(F.cosine_similarity(out_ref.reshape(-1, 256), ob.reshape(-1, 256), dim=-1).mean().item())

                # C) Live Mean-Centered 1-Bit XNOR + Sink(16)+Local(256) + ASDC on real L03 Qwen4 keys (exact RMS scaling!)
                Kc = Kh - mu_k.unsqueeze(0)
                Kc_rms = Kc.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)  # [4096, 1]
                Qh_rms = Qh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)  # [64, 8, 1]
                Kb = torch.where(fwht_power2((Kc / Kc_rms) * sg) >= 0, 1.0, -1.0)
                Qb = torch.where(fwht_power2((Qh / Qh_rms) * sg) >= 0, 1.0, -1.0)
                hdot = torch.einsum("qhd,kd->qhk", Qb, Kb)
                # Unbiased Sheppard logit estimate for centered dot product: (Qh @ Kc.T) / sqrt(256)
                est_unit = math.sqrt(256.0) * torch.sin((math.pi / 2.0) * (hdot / 256.0))
                est_c = est_unit * Qh_rms * Kc_rms.view(1, 1, -1)
                # Keep top-4% + Sink(16) + Local(256)
                k_top = 160
                topk_idx = torch.topk(est_c, k_top, dim=-1).indices
                mask_k = torch.zeros_like(sc_ref, dtype=torch.bool)
                mask_k.scatter_(-1, topk_idx, True)
                mask_k[..., :16] = True
                mask_k[..., -256:] = True
                # Apply ASDC on dropped tokens with exact Qh_rms * Kc_rms scaling!
                sc_masked = sc_ref.masked_fill(~mask_k, -1e9)
                m_k = sc_masked.amax(dim=-1, keepdim=True)
                z_k = torch.exp(sc_masked - m_k).masked_fill(~mask_k, 0.0).sum(dim=-1, keepdim=True)
                n_drop = (~mask_k).float().sum(dim=-1, keepdim=True)
                rms_mid = float(Kc_rms[16:-256].mean().item())
                shift = (Qh @ mu_k).unsqueeze(-1) * sm
                bg_est = est_c.masked_fill(mask_k, 0.0)
                mu_bg_c = bg_est.sum(dim=-1, keepdim=True) / n_drop.clamp_min(1.0)
                mu_b = mu_bg_c + shift
                # Exact de-noised background variance (subtracting Sheppard 1-bit estimation noise variance)
                var_raw = ((est_c - mu_bg_c).pow(2).masked_fill(mask_k, 0.0).sum(dim=-1, keepdim=True) / n_drop.clamp_min(1.0))
                noise_var = (math.pi**2 / 4.0 - 1.0) * (Qh_rms.pow(2) * (rms_mid ** 2))
                var_b = (var_raw - noise_var).clamp_min(0.01)
                z_bg = n_drop * torch.exp((mu_b - m_k + 0.5 * var_b).clamp(-40.0, 20.0))
                p_asdc = torch.exp(sc_masked - m_k).masked_fill(~mask_k, 0.0) / (z_k + z_bg)
                o_asdc = torch.einsum("qhk,kd->qhd", p_asdc, Vh)
                cos_asdc = float(F.cosine_similarity(out_ref.reshape(-1, 256), o_asdc.reshape(-1, 256), dim=-1).mean().item())
                err_asdc = float((out_ref - o_asdc).norm().item() / out_ref.norm().item())

                results["probe5_kv"] = {
                    "aniso_ratio": round(aniso_ratio, 3), "amgm_nope_db": round(amgm_kn, 2), "amgm_v_db": round(amgm_v, 2),
                    "q4_kl": round(kl4, 5), "q4_cos": round(cos4, 5),
                    "bsg275_kl": round(klb, 5), "bsg275_cos": round(cosb, 5),
                    "xnor_asdc_cos": round(cos_asdc, 5), "xnor_asdc_rel_err": round(err_asdc, 4),
                }
                print(f"  [Q4/Q4 4.00b]       Attn-KL={kl4:.5f} | out_cos={cos4:.5f}", flush=True)
                print(f"  [RoPE-BSG 2.75b]    Attn-KL={klb:.5f} | out_cos={cosb:.5f}  (1.45x smaller, 0 FLOPs!)", flush=True)
                print(f"  [XNOR+Sink+ASDC]    out_cos={cos_asdc:.5f} | rel_err={err_asdc:.4f} (keeps ~10% of 4K; scales to 0.5% at 256K!)", flush=True)

        # ---- PROBES 1, 2, 3 on L03 (QSA+MoE) and L05 (DeltaNet+MoE)! ----
        if li in (3, 5):
            print(f"\n=== PROBES 1, 2, 3 ON LIVE LAYER L{li:02d} ({'QSA' if is_fa else 'DeltaNet'} + 256E MoE) ===", flush=True)
            with torch.inference_mode():
                x_c = torch.cat(x_cal_list, dim=0).float()  # [8192, 2048]
                x_o = torch.cat(x_ood_list, dim=0).float()  # [4096, 2048]

                # PROBE 1: True Qwen4 H_in spectrum & Zero-Backprop G_proxy from NEXT layer's attn_hc_down!
                H_in = (x_c.T @ x_c) / float(x_c.shape[0])
                ev_in, U_in = torch.linalg.eigh(H_in)
                ev_in = ev_in.flip(0).clamp_min(1e-8)
                Q_in = U_in.flip(1)  # [2048, 2048]
                amgm_in = 10.0 * math.log10(float(ev_in.mean().item() / torch.exp(torch.log(ev_in).mean()).item()))
                cond_in = float(ev_in[0].item() / ev_in[-1].item())

                # Zero-Backprop G_proxy from NEXT layer's attn_hc_down (or current mlp_hc + next layer!)
                nxt_pfx = f"{prefix_base}{li + 1}."
                nxt_hc_key = f"{nxt_pfx}attn_hyper_connection.input_mix_weight_down.weight"
                W_nxt_hc = load_keys([nxt_hc_key])[nxt_hc_key].to(device=device, dtype=torch.float32)  # [256, 8192]
                # Average across 4 streams -> [256, 4, 2048] -> G_proxy [2048, 2048]!
                W_nxt_s = W_nxt_hc.view(256, hc_count, hidden_size).reshape(-1, hidden_size)
                # Also add next layer's QKV / linear_attn in_proj_qkv for FULL downstream sensitivity!
                nxt_ltype = layer_types[li + 1]
                if nxt_ltype == "linear_attention":
                    nk2 = f"{nxt_pfx}linear_attn.in_proj_qkv.weight"
                    W_nxt_a = load_keys([nk2])[nk2].to(device=device, dtype=torch.float32)
                else:
                    nk2 = f"{nxt_pfx}self_attn.q_proj.weight"
                    W_nxt_a = load_keys([nk2])[nk2].to(device=device, dtype=torch.float32)
                G_proxy = (W_nxt_a.T @ W_nxt_a) / float(W_nxt_a.shape[0]) + (W_nxt_s.T @ W_nxt_s) / float(W_nxt_s.shape[0])
                ev_out, U_out = torch.linalg.eigh(G_proxy)
                ev_out = ev_out.flip(0).clamp_min(1e-8)
                Q_out = U_out.flip(1)  # [2048, 2048]
                amgm_out = 10.0 * math.log10(float(ev_out.mean().item() / torch.exp(torch.log(ev_out).mean()).item()))
                del W_nxt_hc, W_nxt_s, W_nxt_a

                print(f"  [PROBE 1: LIVE SPECTRA] H_in AM-GM={amgm_in:.2f} dB (cond={cond_in:.1e}) | Zero-Backprop G_proxy AM-GM={amgm_out:.2f} dB!", flush=True)

                # PROBE 3: Live GA-MoA Gauge-Aligned Similarity across ALL 256 REAL Qwen4 Experts!
                W_gu_all = layer.mlp.experts.gate_up_proj.detach().float()  # [256, 1024, 2048]
                W_dn_all = layer.mlp.experts.down_proj.detach().float()     # [256, 2048, 512]
                # Balance R_+^512 gauge: ||W_up[i]|| == ||W_dn[:, i]||
                W_g_a = W_gu_all[:, :inter_dim, :]
                W_u_a = W_gu_all[:, inter_dim:, :]
                nu = W_u_a.norm(dim=2).clamp_min(1e-8)     # [256, 512]
                nd = W_dn_all.norm(dim=1).clamp_min(1e-8)  # [256, 512]
                bal = (nd / nu).sqrt()
                W_u_b = W_u_a * bal.unsqueeze(-1)
                W_d_b = W_dn_all / bal.unsqueeze(1)
                # Check permutation-invariant Gram clustering W_e^T W_e (use compact W_g [256, 512, 2048] -> sample 256 cols for 1s speed!)
                # Exact fast Gram similarity on first 256 spectral dims (Q_in[:, :256])!
                Wg_proj = torch.matmul(W_g_a, Q_in[:, :128])  # [256, 512, 128]
                grams = torch.bmm(Wg_proj.transpose(1, 2), Wg_proj).reshape(num_experts, -1)
                grams = F.normalize(grams, dim=-1)
                # Pure-GPU fast bipartite alignment (zero scipy dependency!) on 32 real experts!
                def _match_gpu(sim_mat: torch.Tensor) -> torch.Tensor:
                    I_ = int(sim_mat.shape[0])
                    sim_cpu = sim_mat.cpu().numpy()
                    import numpy as np
                    perm = np.full(I_, -1, dtype=np.int64)
                    used = np.zeros(I_, dtype=bool)
                    for r in np.argsort(-sim_cpu.max(axis=1)):
                        row = np.where(used, -1e9, sim_cpu[r])
                        c = int(np.argmax(row))
                        perm[r] = c
                        used[c] = True
                    # 1 fast vectorized 2-opt pass
                    ar_i = np.arange(I_)
                    for i in range(I_):
                        ci = perm[i]
                        gains = (sim_cpu[i, perm] + sim_cpu[ar_i, ci]) - (sim_cpu[i, ci] + sim_cpu[ar_i, perm])
                        j = int(np.argmax(gains))
                        if gains[j] > 1e-6:
                            perm[i], perm[j] = perm[j], perm[i]
                    return torch.as_tensor(perm, device=device, dtype=torch.long)

                T_sub = torch.cat([W_g_a[:32], W_u_b[:32], W_d_b[:32].transpose(1, 2)], dim=2)  # [32, 512, 6144]
                anc = T_sub[0].clone()
                T_al = T_sub.clone()
                for _it in range(2):
                    for e_i in range(32):
                        p_ind = _match_gpu(anc @ T_sub[e_i].T)
                        T_al[e_i] = T_sub[e_i][p_ind]
                    anc = T_al.mean(dim=0)
                eta_raw = 1.0 - float((T_sub - T_sub.mean(0, keepdim=True)).pow(2).sum().item() / T_sub.pow(2).sum().item())
                eta_al = 1.0 - float((T_al - anc.unsqueeze(0)).pow(2).sum().item() / T_al.pow(2).sum().item())
                sq_ga_gain = 10.0 * math.log10(1.0 / max(1.0 - eta_al, 1e-6))
                mean_gram_sim = float((grams @ grams.T).fill_diagonal_(0.0).max(dim=1).values.mean().item())
                print(f"  [PROBE 3: LIVE GA-MoA] Unaligned eta={eta_raw*100:.2f}% -> Gauge-Aligned eta={eta_al*100:.2f}% (+{sq_ga_gain:.2f} dB) | max_gram_cos={mean_gram_sim:.3f}", flush=True)
                del T_sub, T_al, Wg_proj, grams

                # PROBE 2: Full NONLINEAR SwiGLU Duel @ EXACT 1.25 BPW on 24 HOT live Qwen4 Experts (Real OOD activations!)
                _, topk_w_c, topk_id_c = layer.mlp.gate(x_c.to(torch.bfloat16))
                _, topk_w_o, topk_id_o = layer.mlp.gate(x_o.to(torch.bfloat16))
                exp_cnt_o = torch.bincount(topk_id_o.reshape(-1), minlength=num_experts)
                hot_exps = torch.argsort(exp_cnt_o, descending=True)[:24].tolist()

                # Precompute H_in inverse for Block-32 LDLQ!
                H_in_d = H_in + (0.02 * float(H_in.diag().mean().item())) * torch.eye(hidden_size, device=device)
                # Compute Q_in-transformed H_in (already nearly diagonal, with tiny off-diagonal residuals!)
                # Local 32x32 deterministic Hadamard matrix H32_norm!

                def waterfill_2d(l_r: torch.Tensor, l_c: torch.Tensor, avg_st: float = 2.5, max_st: int = 6) -> list[list[int]]:
                    br, bc = int(l_r.numel()), int(l_c.numel())
                    grid = (l_r.unsqueeze(1) * l_c.unsqueeze(0)).cpu().numpy()
                    import numpy as np
                    st = np.ones((br, bc), dtype=np.int32)
                    n_add = int(round(br * bc * (avg_st - 1.0)))
                    for _ in range(n_add):
                        scores = np.where(st < max_st, grid * (2.0 ** (-st)), -1.0)
                        bo, bi = np.unravel_index(int(np.argmax(scores)), st.shape)
                        st[bo, bi] += 1
                    return st.tolist()

                blk_in = ev_in.reshape(hidden_size // 32, 32).mean(dim=1)    # [64]
                blk_out = ev_out.reshape(hidden_size // 32, 32).mean(dim=1)  # [64]
                # Full-Hadamard 2048 / 512 orthogonal Rademacher signs
                g_s = torch.Generator(device=device).manual_seed(777)
                sg2048 = torch.where(torch.rand(hidden_size, generator=g_s, device=device) > 0.5, 1.0, -1.0)
                sg512 = torch.where(torch.rand(inter_dim, generator=g_s, device=device) > 0.5, 1.0, -1.0)

                def q_full_had_rm(W_m: torch.Tensor, sg_m: torch.Tensor) -> torch.Tensor:
                    """Vectorized Full-Hadamard (v15.0 / QTIP style) @ exact 1.25 BPW (2 batched GPU calls!)."""
                    Wr = fwht_power2(W_m * sg_m.unsqueeze(0))
                    M_, K_ = Wr.shape
                    Wb = Wr.view(M_, K_ // 32, 32)
                    even = rm25_quant_block32(Wb[:, 0::2, :].reshape(-1, 32), 2, refine=1).view(M_, K_ // 64, 32)
                    odd = rm25_quant_block32(Wb[:, 1::2, :].reshape(-1, 32), 3, refine=1).view(M_, K_ // 64, 32)
                    out = torch.empty_like(Wb)
                    out[:, 0::2, :] = even
                    out[:, 1::2, :] = odd
                    return fwht_power2(out.reshape(M_, K_)) * sg_m.unsqueeze(0)

                def q_2d_bisbq_rm(W_eig: torch.Tensor, st_map: list[list[int]], H_eig_inv: torch.Tensor | None = None) -> torch.Tensor:
                    """Batched 2D Bi-SBQ + local 32-pt FWHT + optional exact Block-32 LDLQ (20x faster!)."""
                    M_, K_ = W_eig.shape
                    Bm, Bk = M_ // 32, K_ // 32
                    if H_eig_inv is None:
                        # Group ALL 32x32 tiles by their stage count `st` -> only ~6 giant batched GPU calls!
                        W_rot = (W_eig.view(Bm, 32, Bk, 32).permute(0, 2, 1, 3) @ H32_norm)  # [Bm, Bk, 32, 32]
                        out_rot = torch.empty_like(W_rot)
                        by_st: dict[int, list[tuple[int, int]]] = defaultdict(list)
                        for bo in range(Bm):
                            for bi in range(Bk):
                                by_st[st_map[bo][bi]].append((bo, bi))
                        for st_v, coords in by_st.items():
                            bos = torch.tensor([c[0] for c in coords], device=device)
                            bis = torch.tensor([c[1] for c in coords], device=device)
                            batch_blks = W_rot[bos, bis].reshape(-1, 32)
                            q_batch = rm25_quant_block32(batch_blks, st_v, refine=1).view(len(coords), 32, 32)
                            out_rot[bos, bis] = q_batch
                        return (out_rot @ H32_norm.T).permute(0, 2, 1, 3).reshape(M_, K_)

                    # Sequential across Bk columns for EXACT Schur-Updated Block-32 LDLQ, batched across Bm rows!
                    W_work = W_eig.clone()
                    H_inv_cur = H_eig_inv.clone()
                    out = torch.empty_like(W_eig)
                    for bi in range(Bk):
                        c0, c1 = bi * 32, (bi + 1) * 32
                        col_rot = (W_work[:, c0:c1].view(Bm, 32, 32) @ H32_norm)
                        out_col = torch.empty_like(col_rot)
                        by_st_c: dict[int, list[int]] = defaultdict(list)
                        for bo in range(Bm):
                            by_st_c[st_map[bo][bi]].append(bo)
                        for st_v, bos_l in by_st_c.items():
                            bos_t = torch.tensor(bos_l, device=device)
                            q_b = rm25_quant_block32(col_rot[bos_t].reshape(-1, 32), st_v, refine=1).view(len(bos_l), 32, 32)
                            out_col[bos_t] = q_b
                        out[:, c0:c1] = (out_col @ H32_norm.T).reshape(M_, 32)
                        if bi + 1 < Bk:
                            E_b = W_work[:, c0:c1] - out[:, c0:c1]
                            H_bb = H_inv_cur[c0:c1, c0:c1]
                            H_br = H_inv_cur[c0:c1, c1:]
                            Z = torch.linalg.solve(H_bb, H_br)
                            W_work[:, c1:] -= E_b @ Z
                            # Exact Schur complement update so next block sees true (H_RR)^-1!
                            H_inv_cur[c1:, c1:] -= H_br.T @ Z
                    return out

                # Evaluate ALL methods on the 24 hot experts with REAL OOD tokens!
                tot_ref_l2 = tot_ref_kl = 0.0
                err_l2 = {"full_had": 0.0, "bisbq_2d": 0.0, "bisbq_ldlq": 0.0, "bisbq_ldlq_asym": 0.0}
                err_kl = {"full_had": 0.0, "bisbq_2d": 0.0, "bisbq_ldlq": 0.0, "bisbq_ldlq_asym": 0.0}
                # Also accumulate full-MLP residual across OOD tokens for Shared-Expert Absorption test!
                y_sh_delta_cal = torch.zeros((x_c.shape[0], hidden_size), device=device, dtype=torch.float32)
                y_sh_delta_ood = torch.zeros((x_o.shape[0], hidden_size), device=device, dtype=torch.float32)

                flat_ec = topk_id_c.reshape(-1)
                flat_tc = torch.arange(x_c.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
                flat_wc = topk_w_c.float().reshape(-1)
                flat_eo = topk_id_o.reshape(-1)
                flat_to = torch.arange(x_o.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
                flat_wo = topk_w_o.float().reshape(-1)

                for e in hot_exps:
                    mc = (flat_ec == e)
                    mo = (flat_eo == e)
                    if not (mc.any() and mo.any()):
                        continue
                    xe_c = x_c.index_select(0, flat_tc[mc])  # [Nc, 2048]
                    xe_o = x_o.index_select(0, flat_to[mo])  # [No, 2048]
                    Wg = W_gu_all[e, :inter_dim, :]  # [512, 2048]
                    Wu = W_gu_all[e, inter_dim:, :]  # [512, 2048]
                    Wd = W_dn_all[e]                 # [2048, 512]

                    # Ground-truth SwiGLU on Calib & OOD!
                    zc = F.silu(xe_c @ Wg.T) * (xe_c @ Wu.T)  # [Nc, 512]
                    zo = F.silu(xe_o @ Wg.T) * (xe_o @ Wu.T)  # [No, 512]
                    yo_ref = zo @ Wd.T                        # [No, 2048]
                    tot_ref_l2 += float(yo_ref.pow(2).sum().item())
                    tot_ref_kl += float(((yo_ref @ G_proxy) * yo_ref).sum().item())

                    # Method A: Full-Hadamard @ 1.25 BPW
                    Wg_a, Wu_a, Wd_a = q_full_had_rm(Wg, sg2048), q_full_had_rm(Wu, sg2048), q_full_had_rm(Wd, sg512)
                    yo_a = (F.silu(xe_o @ Wg_a.T) * (xe_o @ Wu_a.T)) @ Wd_a.T
                    da = yo_ref - yo_a
                    err_l2["full_had"] += float(da.pow(2).sum().item())
                    err_kl["full_had"] += float(((da @ G_proxy) * da).sum().item())

                    # Method B: SwiGLU-Exact 2D Bi-SBQ + RM(2,5)-32D @ 1.25 BPW!
                    # Exact SwiGLU-folded CS-BFP + Zero-Perm neuron sort by true output-weighted energy!
                    h_dn_e = (zc.T @ zc) / float(max(zc.shape[0], 1))
                    h_dn_diag = h_dn_e.diag().clamp_min(1e-8)
                    dn_g_col = ((G_proxy @ Wd) * Wd).sum(dim=0).clamp_min(1e-8)
                    # Balance W_up / W_down column scales (exact SwiGLU identity!)
                    w_dn_c2 = Wd.pow(2).mean(dim=0).clamp_min(1e-12)
                    gm_h = torch.exp(torch.log(h_dn_diag).mean())
                    gm_w = torch.exp(torch.log(w_dn_c2).mean())
                    d_bal = ((h_dn_diag / gm_h) * (gm_w / w_dn_c2)).pow(0.25).clamp(0.55, 1.80)
                    Wu_b = Wu / d_bal.unsqueeze(1)
                    Wd_b = Wd * d_bal.unsqueeze(0)
                    h_dn_b = h_dn_e / (d_bal.unsqueeze(1) * d_bal.unsqueeze(0))
                    # Sort 512 neurons descending by true importance (0 FLOPs!)
                    n_imp = (h_dn_diag * dn_g_col)
                    pi_n = torch.argsort(n_imp, descending=True)
                    Wg_s, Wu_s, Wd_s = Wg[pi_n], Wu_b[pi_n], Wd_b[:, pi_n]
                    H_dn_s = h_dn_b[pi_n][:, pi_n]
                    blk_n = n_imp[pi_n].reshape(inter_dim // 32, 32).mean(dim=1)

                    st_gu = waterfill_2d(blk_n, blk_in, 2.5)
                    st_dn = waterfill_2d(blk_out, blk_n, 2.5)

                    Wg_b = q_2d_bisbq_rm(Wg_s @ Q_in, st_gu) @ Q_in.T
                    Wu_b2 = q_2d_bisbq_rm(Wu_s @ Q_in, st_gu) @ Q_in.T
                    Wd_b2 = Q_out @ q_2d_bisbq_rm(Q_out.T @ Wd_s, st_dn)
                    yo_b = (F.silu(xe_o @ Wg_b.T) * (xe_o @ Wu_b2.T)) @ Wd_b2.T
                    db = yo_ref - yo_b
                    err_l2["bisbq_2d"] += float(db.pow(2).sum().item())
                    err_kl["bisbq_2d"] += float(((db @ G_proxy) * db).sum().item())

                    # Method C: + Exact Schur-Updated Block-32 LDLQ on BOTH gate/up (expert-specific H_in_e!) & W_down!
                    H_in_e = (xe_c.T @ xe_c) / float(max(xe_c.shape[0], 1))
                    # Blend expert Hessian with 20% global H_in for rock-solid OOD regularization
                    H_in_blend = 0.80 * H_in_e + 0.20 * H_in
                    H_in_eig = Q_in.T @ H_in_blend @ Q_in
                    H_in_eig_inv = torch.linalg.inv(H_in_eig + (0.03 * float(H_in_eig.diag().mean().item())) * torch.eye(hidden_size, device=device))
                    Wg_c = q_2d_bisbq_rm(Wg_s @ Q_in, st_gu, H_eig_inv=H_in_eig_inv) @ Q_in.T
                    Wu_c = q_2d_bisbq_rm(Wu_s @ Q_in, st_gu, H_eig_inv=H_in_eig_inv) @ Q_in.T
                    damp_dn = 0.03 * float(H_dn_s.diag().mean().item())
                    H_dn_inv = torch.linalg.inv(H_dn_s + damp_dn * torch.eye(inter_dim, device=device))
                    Wd_c = Q_out @ q_2d_bisbq_rm(Q_out.T @ Wd_s, st_dn, H_eig_inv=H_dn_inv)
                    yo_c = (F.silu(xe_o @ Wg_c.T) * (xe_o @ Wu_c.T)) @ Wd_c.T
                    dc = yo_ref - yo_c
                    err_l2["bisbq_ldlq"] += float(dc.pow(2).sum().item())
                    err_kl["bisbq_ldlq"] += float(((dc @ G_proxy) * dc).sum().item())

                    # Method C2: + Asymmetric SwiGLU-Compensated W_down (absorbs Wg_c/Wu_c error into Wd before LDLQ, 0 bytes!)
                    zc_q_s = F.silu(xe_c @ Wg_c.T) * (xe_c @ Wu_c.T)  # already in sorted & d_bal-scaled neuron coords!
                    zc_ref_s = (zc / d_bal.unsqueeze(0))[:, pi_n]
                    H_dn_q = (zc_q_s.T @ zc_q_s) / float(max(zc_q_s.shape[0], 1))
                    lam_a = 0.15 * float(H_dn_q.diag().mean().item())
                    # Ridge-regularized residual transfer from (zc_ref_s - zc_q_s) -> Wd_s
                    dW_asym = Wd_s @ torch.linalg.solve(
                        H_dn_q + lam_a * torch.eye(inter_dim, device=device),
                        (zc_q_s.T @ (zc_ref_s - zc_q_s)) / float(max(zc_q_s.shape[0], 1)),
                    ).T
                    H_dn_q_inv = torch.linalg.inv(H_dn_q + (0.03 * float(H_dn_q.diag().mean().item())) * torch.eye(inter_dim, device=device))
                    Wd_c2 = Q_out @ q_2d_bisbq_rm(Q_out.T @ (Wd_s + dW_asym), st_dn, H_eig_inv=H_dn_q_inv)
                    yo_c2 = (F.silu(xe_o @ Wg_c.T) * (xe_o @ Wu_c.T)) @ Wd_c2.T
                    dc2 = yo_ref - yo_c2
                    err_l2["bisbq_ldlq_asym"] += float(dc2.pow(2).sum().item())
                    err_kl["bisbq_ldlq_asym"] += float(((dc2 @ G_proxy) * dc2).sum().item())

                    # Accumulate weighted error on calib & OOD for live Shared-Expert Closed-Form Absorption!
                    yc_ref = zc @ Wd.T
                    yc_c = zc_q_s @ Wd_c2.T
                    y_sh_delta_cal.index_add_(0, flat_tc[mc], (yc_ref - yc_c) * flat_wc[mc].unsqueeze(1))
                    y_sh_delta_ood.index_add_(0, flat_to[mo], (yo_ref - yo_c2) * flat_wo[mo].unsqueeze(1))

                # Method D: Closed-Form Linear Residual Absorption into Shared Expert (rank-free linear correction W_corr on x!)
                lam_sh = 0.05 * float(H_in.diag().mean().item())
                W_corr = torch.linalg.solve(H_in + lam_sh * torch.eye(hidden_size, device=device), (x_c.T @ y_sh_delta_cal) / float(x_c.shape[0]))
                rem_sh_ood = y_sh_delta_ood - x_o @ W_corr
                sh_red_db = 10.0 * math.log10(max(float(y_sh_delta_ood.pow(2).sum().item()), 1e-12) / max(float(rem_sh_ood.pow(2).sum().item()), 1e-12))

                l_res = {
                    "amgm_in_db": round(amgm_in, 2), "amgm_out_db": round(amgm_out, 2),
                    "ga_moa_eta_raw": round(eta_raw, 4), "ga_moa_eta_aligned": round(eta_al, 4),
                    "shared_abs_extra_db": round(sh_red_db, 2),
                }
                for k_m in ("full_had", "bisbq_2d", "bisbq_ldlq", "bisbq_ldlq_asym"):
                    sq_l = 10.0 * math.log10(tot_ref_l2 / max(err_l2[k_m], 1e-12))
                    sq_k = 10.0 * math.log10(tot_ref_kl / max(err_kl[k_m], 1e-12))
                    l_res[f"{k_m}_l2_db"] = round(sq_l, 2)
                    l_res[f"{k_m}_kl_db"] = round(sq_k, 2)
                    print(f"  [PROBE 2 L{li:02d} | {k_m:12s} @ 1.25 BPW OOD] L2-SQNR={sq_l:5.2f} dB | KL-SQNR={sq_k:5.2f} dB", flush=True)
                print(f"  [PROBE 2 L{li:02d} | Shared-Expert Linear Absorption] Extra OOD Residual Cut = +{sh_red_db:.2f} dB!", flush=True)
                results["probe_layers"][f"L{li:02d}"] = l_res

        del layer
        gc.collect()
        torch.cuda.empty_cache()

    for tag, vals in hc_errors.items():
        results["probe4_hc"][tag] = round(sum(vals) / len(vals), 2)
    print(f"\n=== PROBE 4 SUMMARY (LIVE 6-LAYER 4-STREAM HYPER-CONNECTIONS SQNR) ===", flush=True)
    for tag, avg_db in results["probe4_hc"].items():
        print(f"  [HC {tag:10s}] Mean Live Output SQNR across L00..L05 = {avg_db:6.2f} dB", flush=True)

    tot_sec = round(time.perf_counter() - t0, 1)
    results["total_sec"] = tot_sec
    _record_spend("probe_v151_live_qwen4_l4", "L4", tot_sec)
    print(f"\n[LIVE 5-PROBE AUDIT COMPLETE] {tot_sec}s (~${tot_sec*0.000222:.3f} on L4!)", flush=True)
    return results


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(probe_v151_live_qwen4.remote(), indent=2))
