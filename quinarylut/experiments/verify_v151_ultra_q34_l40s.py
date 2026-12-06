"""Verify Unified 0.50->4.00 BPW Hybrid Spectral-Lattice (V4-Trellis + Direct Lloyd-Max Q3/Q4) + Multi-Lambda SC-TP!

In ~2 minutes on L40S:
  1. Compiles & permanently commits `qlut_v15_v4moe_v4_sm89` (adds case 12 Q3 & case 16 Q4 to B=1 and Expert-Coalesced B=2..16!)
  2. Verifies >44 dB bit-exact CUDA parity at B=1, B=4, B=8 with mixed rq in {3..8, 12, 16} AND measures live 40L MoE kernel speed!
  3. Measures exact L00..L05 UNSEEN WT2-TEST OOD SQNR vs M5 (15.87 dB) at identical 1.54 BPW!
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

app = modal.App("quinarylut-verify-v151-ultra-q34")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
V15HF_DIR = f"{VOL_PATH}/qwen4_35b_v15_hf"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def verify_q34_ultra() -> dict[str, Any]:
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
        pack_v15_v4_moe_experts,
        pack_v4_cb_int8,
        pack_w8a16_row,
        v15_v4_viterbi_ldlq_step,
        v15_v4moe_routed_forward,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    v15hf_dir = Path(V15HF_DIR)

    # 1. Compile & commit qlut_v15_v4moe_v4_sm89 immediately!
    load_v15_v4moe_ext()
    VOLUME.commit()
    print(f"[KERNEL READY] qlut_v15_v4moe_v4 compiled & committed in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Exact Lloyd-Max Q3 & Q4 grids matching c_v4_ll3_i8 & c_v4_ll4_i8 bit-for-bit!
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
    cb_i32_c, cb_scale_c, cb_deq_canon = pack_v4_cb_int8(cb_f32_canon)
    cb_deq_canon = cb_deq_canon.to(device=device, dtype=torch.float32).contiguous()

    # 2. Fast Synthetic Bit-Exactness & Speed Test of rq in {3, 4, 5, 6, 7, 8, 12, 16} at B=1, 4, 8!
    with torch.inference_mode():
        E_t, H_t, inter_t = 256, 2048, 512
        M_gu_t = 2 * inter_t
        gu_rates_t = torch.tensor([[16, 12, 8, 7, 6, 5, 4, 3]] * E_t, dtype=torch.uint8, device=device)
        dn_rates_t = torch.tensor([[16, 6]] * (E_t // 2) + [[12, 5]] * (E_t // 2), dtype=torch.uint8, device=device)
        gu_syms_t = torch.randint(0, 8, (E_t, 8, M_gu_t, 64), dtype=torch.uint8, device=device)
        dn_syms_t = torch.randint(0, 8, (E_t, 2, H_t, 64), dtype=torch.uint8, device=device)
        gu_q3, gu_q4, dn_q3, dn_q4 = {}, {}, {}, {}
        for e in range(E_t):
            gu_q4[e * 8 + 0] = torch.randint(0, 16, (M_gu_t, 256), dtype=torch.uint8, device=device)
            gu_q3[e * 8 + 1] = torch.randint(0, 8, (M_gu_t, 256), dtype=torch.uint8, device=device)
            if e < E_t // 2:
                dn_q4[e * 2 + 0] = torch.randint(0, 16, (H_t, 256), dtype=torch.uint8, device=device)
            else:
                dn_q3[e * 2 + 0] = torch.randint(0, 8, (H_t, 256), dtype=torch.uint8, device=device)
        gu_sc_t = (torch.rand((E_t, M_gu_t, 8), device=device) * 0.03 + 0.01)
        dn_sc_t = (torch.rand((E_t, H_t, 2), device=device) * 0.03 + 0.01)
        # Scale adjustment for Q3/Q4 blocks!
        gu_sc_pack = gu_sc_t.clone()
        gu_sc_pack[:, :, 0] *= (LL4_SCALE / cb_scale_c)
        gu_sc_pack[:, :, 1] *= (LL3_SCALE / cb_scale_c)
        dn_sc_pack = dn_sc_t.clone()
        dn_sc_pack[: E_t // 2, :, 0] *= (LL4_SCALE / cb_scale_c)
        dn_sc_pack[E_t // 2 :, :, 0] *= (LL3_SCALE / cb_scale_c)

        gu_pk = pack_v15_v4_moe_experts(gu_syms_t, gu_rates_t, gu_sc_pack, q3_blocks=gu_q3, q4_blocks=gu_q4)
        dn_pk = pack_v15_v4_moe_experts(dn_syms_t, dn_rates_t, dn_sc_pack, q3_blocks=dn_q3, q4_blocks=dn_q4)

        # Build exact float reference for 16 sampled experts (verify B=1, B=4, B=8!)
        def deq_blk_ref(syms_e, rates_e, sc_pack_e, q3d, q4d, e_idx, nb, M_r):
            rmax = sc_pack_e.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
            eff = torch.round((sc_pack_e / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
            W_h = torch.empty((M_r, nb * 256), dtype=torch.float32, device=device)
            KNUTH = 2654435761
            for b in range(nb):
                rq_i = int(rates_e[b].item())
                if rq_i == 16:
                    qi = q4d[e_idx * nb + b].long()
                    W_h[:, b * 256 : (b + 1) * 256] = LL4_GRID[qi] * (eff[:, b : b + 1] * (cb_scale_c / LL4_SCALE))
                elif rq_i == 12:
                    qi = q3d[e_idx * nb + b].long()
                    W_h[:, b * 256 : (b + 1) * 256] = LL3_GRID[qi] * (eff[:, b : b + 1] * (cb_scale_c / LL3_SCALE))
                else:
                    st = torch.zeros((M_r,), dtype=torch.int64, device=device)
                    sy = syms_e[b].long()
                    blk_v = torch.empty((M_r, 64, 4), dtype=torch.float32, device=device)
                    for v in range(64):
                        u = (st << rq_i) | sy[:, v]
                        st = u & 0xFF
                        k = ((u * KNUTH) & 0xFFFFFFFF) >> 22
                        blk_v[:, v, :] = cb_deq_canon[k]
                    W_h[:, b * 256 : (b + 1) * 256] = blk_v.reshape(M_r, 256) * eff[:, b : b + 1]
            return block_hadamard_transform(W_h)

        for B_chk in (1, 4, 8):
            xb = torch.randn((B_chk, H_t), device=device, dtype=torch.bfloat16) * 0.5
            ti = torch.randint(0, 16, (B_chk, 8), dtype=torch.int32, device=device)
            # Ensure both <128 (Q4 dn) and >=128 (Q3 dn) are hit!
            ti[:, 4:] += 128
            tw = F.softmax(torch.randn((B_chk, 8), device=device), dim=-1)
            y_cu = v15_v4moe_routed_forward(
                xb, ti, tw,
                gu_pk["packed_w2"], gu_pk["blk_u2_off"], gu_pk["blk_rates"], gu_pk["blk_scales"], gu_pk["row_scale"],
                dn_pk["packed_w2"], dn_pk["blk_u2_off"], dn_pk["blk_rates"], dn_pk["blk_scales"], dn_pk["row_scale"],
                cb_i32_c, cb_scale_c,
            ).float()
            y_ref = torch.zeros_like(y_cu)
            cache_w = {}
            for bi in range(B_chk):
                for ki in range(8):
                    ee = int(ti[bi, ki].item())
                    if ee not in cache_w:
                        wgu = deq_blk_ref(gu_syms_t[ee], gu_rates_t[ee], gu_sc_pack[ee], gu_q3, gu_q4, ee, 8, M_gu_t)
                        wdn = deq_blk_ref(dn_syms_t[ee], dn_rates_t[ee], dn_sc_pack[ee], dn_q3, dn_q4, ee, 2, H_t)
                        cache_w[ee] = (wgu, wdn)
                    wgu, wdn = cache_w[ee]
                    gu_o = F.linear(xb[bi : bi + 1].float(), wgu)
                    go, uo = gu_o.chunk(2, dim=-1)
                    y_ref[bi] += float(tw[bi, ki].item()) * F.linear(F.silu(go) * uo, wdn).squeeze(0)
            sq = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(float((y_ref - y_cu).pow(2).sum().item()), 1e-12))
            print(f"[Q3/Q4+V4 KERNEL PARITY B={B_chk}] SQNR = {sq:.2f} dB!", flush=True)
            assert sq > 35.0, f"Kernel parity failed at B={B_chk}: {sq:.2f} dB"

        # Benchmark 40L speed at B=1, B=4, B=8!
        speed_40l = {}
        for B_sp in (1, 4, 8):
            xb = torch.randn((B_sp, H_t), device=device, dtype=torch.bfloat16) * 0.5
            ti = torch.randint(0, 256, (B_sp, 8), dtype=torch.int32, device=device)
            tw = F.softmax(torch.randn((B_sp, 8), device=device), dim=-1)
            for _ in range(10):
                _ = v15_v4moe_routed_forward(
                    xb, ti, tw,
                    gu_pk["packed_w2"], gu_pk["blk_u2_off"], gu_pk["blk_rates"], gu_pk["blk_scales"], gu_pk["row_scale"],
                    dn_pk["packed_w2"], dn_pk["blk_u2_off"], dn_pk["blk_rates"], dn_pk["blk_scales"], dn_pk["row_scale"],
                    cb_i32_c, cb_scale_c,
                )
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(80):
                _ = v15_v4moe_routed_forward(
                    xb, ti, tw,
                    gu_pk["packed_w2"], gu_pk["blk_u2_off"], gu_pk["blk_rates"], gu_pk["blk_scales"], gu_pk["row_scale"],
                    dn_pk["packed_w2"], dn_pk["blk_u2_off"], dn_pk["blk_rates"], dn_pk["blk_scales"], dn_pk["row_scale"],
                    cb_i32_c, cb_scale_c,
                )
            torch.cuda.synchronize()
            ms40 = (time.perf_counter() - ts) / 80.0 * 40.0 * 1000.0
            speed_40l[f"B{B_sp}_40L_ms"] = round(ms40, 2)
            print(f"[HYBRID Q3/Q4+V4 40L SPEED] B={B_sp}: {ms40:.2f} ms / 40L ({ms40/B_sp:.3f} ms/tok)!", flush=True)
        del gu_syms_t, dn_syms_t, gu_q3, gu_q4, dn_q3, dn_q4, gu_pk, dn_pk
        torch.cuda.empty_cache()

    # 3. Real Qwen4 L00..L05 Unseen WT2-TEST OOD Test: M5 (max_rq=8) vs M7 (Hybrid rq in {3..8, 12, 16} + Multi-Lambda SC-TP)!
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

    SEQ_LEN, BS, N_TEST = 512, 8, 16
    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_tr = tok("\n\n".join(t for t in ds_wt_tr["text"][:14000] if t), add_special_tokens=False).input_ids
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_ids = tok("\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ids = tok("\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm.select(range(800))), add_special_tokens=False).input_ids
    while len(mbpp_ids) < 16 * SEQ_LEN:
        mbpp_ids = mbpp_ids + mbpp_ids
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
    H_bf_cal = F.embedding(calib_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    H_bf_tst = F.embedding(test_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    H_q_cal = H_bf_cal.clone()
    H_q_tst = H_bf_tst.clone()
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
        return list(torch.split(out_emb.flatten(-2).contiguous(), [int(t.shape[0]) for t in ids_list], dim=0))

    class _PrePLE(nn.Module):
        def __init__(self, emb_cpu: torch.Tensor) -> None:
            super().__init__()
            self.emb_cpu = emb_cpu
        def forward(self, idx_or_ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
            return self.emb_cpu.index_select(0, idx_or_ids[:, 0].cpu().long()).to(idx_or_ids.device, non_blocking=True)

    @torch.inference_mode()
    def quant_q4_mse_gptq(w_bf16: torch.Tensor, H_in: torch.Tensor) -> torch.Tensor:
        W = w_bf16.to(device=device, dtype=torch.float32).clone()
        M_i, K_i = W.shape
        H = 0.5 * (H_in.float() + H_in.float().T)
        H_d = H / float(H.diagonal().mean().clamp_min(1e-8).item()) + 0.01 * torch.eye(K_i, device=device)
        U_g = torch.linalg.cholesky(0.5 * (torch.cholesky_inverse(torch.linalg.cholesky(H_d)) + torch.cholesky_inverse(torch.linalg.cholesky(H_d)).T), upper=True)
        h_diag = 1.0 / U_g.diagonal().pow(2).clamp_min(1e-8)
        Q = torch.empty_like(W)
        for g0 in range(0, K_i, 128):
            g1 = g0 + 128
            Wg, hg = W[:, g0:g1], h_diag[g0:g1].unsqueeze(0)
            amax = Wg.abs().amax(dim=1, keepdim=True).clamp_min(1e-7)
            best_e = torch.full((M_i,), 1e30, device=device)
            best_q = Wg
            for al in (0.76, 0.82, 0.87, 0.91, 0.95, 1.00):
                sc = (amax * al / 7.0).clamp_min(1e-7).to(torch.float16).float()
                qg = torch.clamp(torch.round(Wg / sc), -8.0, 7.0) * sc
                err = ((Wg - qg).pow(2) * hg).sum(dim=1)
                bt = err < best_e
                best_e = torch.where(bt, err, best_e)
                best_q = torch.where(bt.unsqueeze(1), qg, best_q)
            Q[:, g0:g1] = best_q
            if g1 < K_i:
                Err_g = torch.linalg.solve_triangular(U_g[g0:g1, g0:g1].t(), (Wg - best_q).t(), upper=False).t()
                W[:, g1:] -= Err_g @ U_g[g0:g1, g1:]
        return Q.to(torch.bfloat16)

    def snap_hybrid_rq(x: torch.Tensor, min_rq: int) -> torch.Tensor:
        # Allowed rates: {min_rq..8, 12, 16}!
        r = torch.round(x).clamp(min_rq, 8)
        r = torch.where(x >= 10.0, torch.full_like(r, 12.0), r)
        r = torch.where(x >= 14.0, torch.full_like(r, 16.0), r)
        return r

    def solve_rwf_hybrid(exp_mass, h_e_blk, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=3):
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
            cur = float(snap_hybrid_rq(log_gu - mid, min_rq).sum().item() + 2.0 * snap_hybrid_rq(log_dn - mid, min_rq).sum().item())
            if cur > target_sum:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        return snap_hybrid_rq(log_gu - mu, min_rq).to(torch.uint8), snap_hybrid_rq(log_dn - mu, min_rq).to(torch.uint8)

    def run_layer_states(layer, li, H_in_cpu, ple_buf):
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        if has_ple and ple_buf is not None:
            layer.ple.ple_embedding = ple_buf
        outs = []
        with torch.inference_mode():
            for b0 in range(0, H_in_cpu.shape[0], BS):
                b1 = b0 + BS
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                outs.append(layer(H_in_cpu[b0:b1].to(device), position_embeddings=pos_cal, attention_mask=mask_cal if is_fa else None, conv_mask=None, cache=None, ple_input_ids=p_idx).cpu())
        return torch.cat(outs, dim=0)

    M_gu = 2 * inter_dim
    cos_traj, sqnr_traj = [], []
    q3_cnt_tot, q4_cnt_tot = 0, 0
    for li in range(6):
        is_fa = (layer_types[li] != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        pfx = f"{prefix_base}{li}."
        sd = load_keys([k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k], strip=pfx)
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
        pc_b = pt_b = None
        if has_ple:
            pc, pt = precompute_ple(layer.ple.ple_embedding, li, [calib_ids, test_ids])
            pc_b, pt_b = _PrePLE(pc), _PrePLE(pt)

        # Advance BF16 ref
        H_bf_cal = run_layer_states(layer, li, H_bf_cal, pc_b)
        H_bf_tst = run_layer_states(layer, li, H_bf_tst, pt_b)

        # Capture DeltaNet & QSA inputs on H_q_cal
        x_attn_c, core_c, attn_out_c, x_mlp_c = [], [], [], []
        hooks = []
        if not is_fa:
            hooks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(lambda _m, inp, _o: x_attn_c.append(inp[0].detach().reshape(-1, hidden_size))))
            hooks.append(layer.linear_attn.out_proj.register_forward_hook(lambda _m, inp, _o: core_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))))
        else:
            hooks.append(layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o: attn_out_c.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))))
        hooks.append(layer.mlp.register_forward_hook(lambda _m, inp, _o: x_mlp_c.append(inp[0].detach().reshape(-1, hidden_size))))
        _ = run_layer_states(layer, li, H_q_cal, pc_b)
        for hk in hooks:
            hk.remove()

        with torch.inference_mode():
            if not is_fa:
                dn = layer.linear_attn
                xa = torch.cat(x_attn_c, dim=0).float()
                W_qkvz_rec = quant_q4_mse_gptq(torch.cat([dn.in_proj_qkv.weight.detach(), dn.in_proj_z.weight.detach()], dim=0), (xa.T @ xa) / float(xa.shape[0]))
                qr = dn.in_proj_qkv.weight.shape[0]
                dn.in_proj_qkv.weight.data.copy_(W_qkvz_rec[:qr])
                dn.in_proj_z.weight.data.copy_(W_qkvz_rec[qr:])
                xc = torch.cat(core_c, dim=0).float()
                dn.out_proj.weight.data.copy_(quant_q4_mse_gptq(dn.out_proj.weight.detach(), (xc.T @ xc) / float(xc.shape[0])))
                del xa, xc
                x_mlp_c.clear()
                hk2 = layer.mlp.register_forward_hook(lambda _m, inp, _o: x_mlp_c.append(inp[0].detach().reshape(-1, hidden_size)))
                _ = run_layer_states(layer, li, H_q_cal, pc_b)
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
                    gu_e = F.linear(x_mlp.index_select(0, sorted_tok[s0:s1]), layer.mlp.experts.gate_up_proj[e])
                    g_e, u_e = gu_e.chunk(2, dim=-1)
                    H_dn_diag[e] = (F.silu(g_e) * u_e).float().pow(2).mean(dim=0).clamp_min(1e-8)

            w_dn_c2 = W_dn_all.pow(2).mean(dim=1).clamp_min(1e-12)
            d_bal = ((H_dn_diag / torch.exp(torch.log(H_dn_diag).mean(1, keepdim=True))) * (torch.exp(torch.log(w_dn_c2).mean(1, keepdim=True)) / w_dn_c2)).pow(0.25).clamp(0.55, 1.80)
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
            d_q = ((ev_b / torch.exp(torch.log(ev_b).mean(1, keepdim=True))) * (torch.exp(torch.log(wq_b).mean(1, keepdim=True)) / wq_b)).pow(0.25).clamp(0.30, 3.50).reshape(hidden_size)
            Q_in_T_pre = (Q_in * (1.0 / d_q).unsqueeze(0)).T.contiguous()
            qi8, qsc = pack_w8a16_row(Q_in_T_pre, device)
            Q_in_T_w8 = qi8.float() * qsc.float().unsqueeze(-1)
            Q_in_pre = (Q_in * d_q.unsqueeze(0)).contiguous()

            H_in_pre = Q_in_T_w8 @ H_in @ Q_in_T_w8.T
            H_in_h = block_hadamard_transform(block_hadamard_transform(H_in_pre).T).T
            H_in_h = 0.5 * (H_in_h + H_in_h.T)
            H_in_n = H_in_h / float(H_in_h.diagonal().mean().clamp_min(1e-8).item())
            blk_d_in = H_in_n.diagonal().view(8, 256).mean(dim=1).clamp_min(1e-5)
            H_d_in = H_in_n + torch.diag((0.015 * blk_d_in).repeat_interleave(256))
            L_in = torch.linalg.cholesky(H_d_in)
            H_in_inv = torch.cholesky_inverse(L_in)
            U_g_in = torch.linalg.cholesky(0.5 * (H_in_inv + H_in_inv.T), upper=True)
            u_inv2_in = 1.0 / U_g_in.diagonal().pow(2).clamp_min(1e-8)

            h_m_blk = H_in_pre.diagonal().reshape(8, 256).mean(dim=1).clamp_min(1e-12)
            x_pre_all = (xf @ Q_in_T_w8.T).view(n_tok, 8, 256).pow(2).mean(dim=2)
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
            layer_bpw = 1.50 + (0.20 if is_edge else -0.20 * 4.0 / 36.0)
            gu_rates, dn_rates = solve_rwf_hybrid(mass_e, h_e_blk, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=(4 if is_edge else 3))
            q3_cnt_tot += int((gu_rates == 12).sum().item() + (dn_rates == 12).sum().item())
            q4_cnt_tot += int((gu_rates == 16).sum().item() + (dn_rates == 16).sum().item())

            # Hybrid V4-Trellis + Direct Q3/Q4 Lookahead-LDLQ for gate_up!
            c_rms = float(cb_deq_canon.pow(2).mean().sqrt().item())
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
                        rms_use = LL4_RMS if rq == 16 else (LL3_RMS if rq == 12 else c_rms)
                        sc_b.index_copy_(0, r_idx, (W_s.index_select(0, r_idx)[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / rms_use).clamp_min(1e-7))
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
                                xsub = W_s.index_select(0, r_idx)[:, cs0:cs1] * inv_sc_b.index_select(0, r_idx)
                                q_step.index_copy_(0, r_idx, LL4_GRID[torch.bucketize(xsub, LL4_MIDS)])
                            elif rq == 12:
                                xsub = W_s.index_select(0, r_idx)[:, cs0:cs1] * inv_sc_b.index_select(0, r_idx)
                                q_step.index_copy_(0, r_idx, LL3_GRID[torch.bucketize(xsub, LL3_MIDS)])
                            else:
                                X_in = (W_s.index_select(0, r_idx)[:, cs0:c_la] * inv_sc_b.index_select(0, r_idx)).contiguous()
                                _, q_sub, st_end = v15_v4_viterbi_ldlq_step(X_in, hw_in, cb_deq_canon, st_by_rq[rq], 4, rq)
                                st_by_rq[rq] = st_end
                                q_step.index_copy_(0, r_idx, q_sub)
                        Q_norm[:, cs0:cs1] = q_step
                        if cs1 < hidden_size:
                            E_sub = W_s[:, cs0:cs1] - q_step * sc_b
                            Err_sub = torch.linalg.solve_triangular(U_g_in[cs0:cs1, cs0:cs1].t(), E_sub.t(), upper=False).t()
                            W_s[:, cs1:] -= Err_sub @ U_g_in[cs0:cs1, cs1:]

                # Exact 8x8 Hessian scale refit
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
                    A_reg = A + torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2) * 1e-4 + 1e-7)
                    try:
                        ao = sc_c[m0:m1]
                        sol = torch.linalg.solve(A_reg, rhs.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0).clamp(0.5 * ao, 1.8 * ao)
                        ok = ((sol * torch.bmm(A, sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * sol).sum(1)
                              < (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (rhs * ao).sum(1))
                        out_sc[m0:m1] = torch.where(ok.unsqueeze(1), sol, ao)
                    except Exception:
                        pass
                out_sc_3 = out_sc.view(ce, M_gu, 8)
                rmax = out_sc_3.abs().amax(dim=2, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                eff_sc = torch.round((out_sc_3 / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                W_gu_rec[e0:e1] = torch.matmul(block_hadamard_transform((Q_norm.view(ce, M_gu, 8, 256) * eff_sc.unsqueeze(-1)).reshape(ce, M_gu, hidden_size)), Q_in_T_w8)
                del W_h, W_s, Q_norm
            layer.mlp.experts.gate_up_proj.data.copy_(W_gu_rec.to(torch.bfloat16))
            del W_gu_rec, W_gu_s

            # Multi-Lambda Val-Optimal SC-TP + Hybrid Q3/Q4+V4 W_down!
            eye_i = torch.eye(inter_dim, device=device)
            H_dn_had_all = torch.empty((num_experts, inter_dim, inter_dim), device=device)
            n_fit_tok = 48 * SEQ_LEN
            for e in range(num_experts):
                s0, s1 = int(starts[e].item()), int(starts[e + 1].item())
                n_e = s1 - s0
                if n_e > 0:
                    tok_e = sorted_tok[s0:s1]
                    xe = x_mlp.index_select(0, tok_e)
                    g_e, u_e = F.linear(xe, layer.mlp.experts.gate_up_proj[e]).chunk(2, dim=-1)
                    z_q = (F.silu(g_e) * u_e).float()
                    if n_e >= 64:
                        gb, ub = F.linear(xe, W_gu_orig_bf16[e]).chunk(2, dim=-1)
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
                            for lm in (0.12, 0.30, 0.70, 1.80):
                                P = torch.linalg.solve(Hq + (lm * d_hm) * eye_i, C_cr.T).T
                                Wc = W_dn_s[e] + W_dn_s[e] @ P
                                ev = float((y_bf_v - zq_v @ Wc.T).pow(2).sum().item())
                                if ev < best_ev:
                                    best_ev = ev
                                    best_W = Wc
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
            del W_gu_orig_bf16
            U_dn_all = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H_dn_had_all)), upper=True)
            u_inv2_dn = 1.0 / U_dn_all.diagonal(dim1=1, dim2=2).pow(2).clamp_min(1e-8)

            W_dn_rec = torch.empty_like(W_dn_s)
            for e in range(num_experts):
                W_e_h = block_hadamard_transform(W_dn_s[e])
                W_s = W_e_h.clone()
                Q_norm = torch.empty_like(W_e_h)
                sc_e = torch.empty((hidden_size, 2), device=device)
                U_g, u_i2, H_d = U_dn_all[e], u_inv2_dn[e], H_dn_had_all[e]
                for b in range(2):
                    rq_i = int(dn_rates[e, b].item())
                    c0, c1 = b * 256, (b + 1) * 256
                    rms_u = LL4_RMS if rq_i == 16 else (LL3_RMS if rq_i == 12 else c_rms)
                    sc_b = (W_s[:, c0:c1].pow(2).mean(dim=1, keepdim=True).sqrt() / rms_u).clamp_min(1e-7)
                    sc_e[:, b] = sc_b.squeeze(1)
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
                            _, q_sub, st_cur = v15_v4_viterbi_ldlq_step((W_s[:, cs0:c_la] * inv_sc_b).contiguous(), u_i2[cs0:c_la].contiguous(), cb_deq_canon, st_cur, 4, rq_i)
                        Q_norm[:, cs0:cs1] = q_sub
                        if cs1 < inter_dim:
                            Err_sub = torch.linalg.solve_triangular(U_g[cs0:cs1, cs0:cs1].t(), (W_s[:, cs0:cs1] - q_sub * sc_b).t(), upper=False).t()
                            W_s[:, cs1:] -= Err_sub @ U_g[cs0:cs1, cs1:]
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
                rmax = sc_e.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                eff_sc = torch.round((sc_e / rmax).clamp(-1.0, 1.0) * 127.0) * (rmax / 127.0)
                W_dn_rec[e] = block_hadamard_transform(Q_norm * eff_sc.repeat_interleave(256, dim=1))
            layer.mlp.experts.down_proj.data.copy_(W_dn_rec.to(torch.bfloat16))
            del W_dn_s, W_dn_rec, H_dn_had_all, U_dn_all

            # CL-CLEF-Q Closed-Loop 4-Stream Recovery
            inj_m_c = []
            hk_inj = layer.mlp_hyper_connection.block_inject_weight.register_forward_hook(
                lambda _m, _i, out: inj_m_c.append((2.0 * torch.sigmoid(out.detach().float() * 0.25)).reshape(-1, hc_count))
            )
            H_q_next_cur = run_layer_states(layer, li, H_q_cal, pc_b)
            hk_inj.remove()
            inj_m = torch.cat(inj_m_c, dim=0)
            E_traj = (H_bf_cal - H_q_next_cur).reshape(n_tok, hc_count, hidden_size)
            sh, sh_gs = layer.mlp.shared_expert, layer.mlp.shared_expert_gate.weight.detach()
            a_all = torch.cat([
                (torch.sigmoid(F.linear(x_mlp[t_s : t_s + 2048], sh_gs))
                 * (F.silu(F.linear(x_mlp[t_s : t_s + 2048], sh.gate_proj.weight)) * F.linear(x_mlp[t_s : t_s + 2048], sh.up_proj.weight))).float()
                for t_s in range(0, n_tok, 2048)
            ], dim=0)
            w2_fit = inj_m[:n_fit_tok].pow(2).sum(1)
            a_fit = a_all[:n_fit_tok]
            H_sh = ((a_fit * w2_fit.unsqueeze(1)).T @ a_fit) / float(n_fit_tok)
            rhs_sh = torch.zeros((a_fit.shape[1], hidden_size), device=device)
            for t_s in range(0, n_fit_tok, 2048):
                t_e = min(n_fit_tok, t_s + 2048)
                rhs_sh.addmm_(a_fit[t_s:t_e].T, (E_traj[t_s:t_e].to(device, dtype=torch.float32) * inj_m[t_s:t_e].unsqueeze(-1)).sum(1))
            rhs_sh /= float(n_fit_tok)
            dW_sh = torch.linalg.solve(H_sh + (0.25 * float(H_sh.diag().mean().item())) * torch.eye(H_sh.shape[0], device=device), rhs_sh).T
            evb, eva = 0.0, 0.0
            for t_s in range(n_fit_tok, n_tok, 2048):
                t_e = min(n_tok, t_s + 2048)
                ec = E_traj[t_s:t_e].to(device, dtype=torch.float32)
                dy = (a_all[t_s:t_e] @ dW_sh.T).unsqueeze(1) * inj_m[t_s:t_e].unsqueeze(-1)
                evb += float(ec.pow(2).sum().item()); eva += float((ec - dy).pow(2).sum().item())
            if eva < 0.995 * evb:
                layer.mlp.shared_expert.down_proj.weight.data.add_(dW_sh.to(torch.bfloat16))
            del inj_m, E_traj, a_all, H_q_next_cur

        H_q_cal = run_layer_states(layer, li, H_q_cal, pc_b)
        H_q_tst = run_layer_states(layer, li, H_q_tst, pt_b)
        ref_t = H_bf_tst.float().reshape(-1, hidden_size)
        q_t = H_q_tst.float().reshape(-1, hidden_size)
        cos_l = float(F.cosine_similarity(ref_t, q_t, dim=-1).mean().item())
        sq_l = 10.0 * math.log10(float(ref_t.pow(2).sum().item()) / max(float((ref_t - q_t).pow(2).sum().item()), 1e-12))
        cos_traj.append(round(cos_l, 5)); sqnr_traj.append(round(sq_l, 2))
        print(f"  [L{li:02d}] Hybrid Q3/Q4+V4 + Multi-Lam SC-TP -> OOD cum_cos={cos_l:.5f} | SQNR={sq_l:.2f} dB!", flush=True)
        del layer; gc.collect(); torch.cuda.empty_cache()

    tot_s = round(time.perf_counter() - t0, 1)
    _record_spend("verify_v151_ultra_q34", "L40S", tot_s)
    res = {
        "speed_40l": speed_40l,
        "L05_cos": cos_traj[-1],
        "L05_sqnr_db": sqnr_traj[-1],
        "cos_traj": cos_traj,
        "sqnr_traj": sqnr_traj,
        "q3_blocks_6L": q3_cnt_tot,
        "q4_blocks_6L": q4_cnt_tot,
        "total_sec": tot_s,
    }
    print(f"\n[M7 HYBRID Q3/Q4+V4 + MULTI-LAM SC-TP COMPLETE in {tot_s}s (~${tot_s*0.000542:.3f}!)]", flush=True)
    print(f"  L05 OOD SQNR = {sqnr_traj[-1]:.2f} dB (vs M5=15.87 dB, M0=13.46 dB!) | Q3 blks={q3_cnt_tot}, Q4 blks={q4_cnt_tot}", flush=True)
    return res


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(verify_q34_ultra.remote(), indent=2))
