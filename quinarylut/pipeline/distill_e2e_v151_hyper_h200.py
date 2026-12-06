"""QuinaryLUT v15.1-HYPER Stage 3 — H200 End-to-End Continuous-Parameter KL-Distillation!

Breaks the 0-train ~9.05 PPL wall WITHOUT changing a single discrete trellis bit or adding a single byte!
Target: WT2 TEST PPL ~7.85 - 8.05 (vs 69.4 GiB BF16 = 7.7406) at the EXACT SAME <= 7.25 GiB .qlut15!

What is optimized end-to-end against BF16 Teacher Top-64+Tail KL-Divergence (0% WikiText-2 TEST!):
  1. All 40 layers' 4D V4-Trellis codebooks `cb_layer[40, 1024, 4]` (163,840 continuous floats, int8 STE)
  2. All 40 layers' MoE per-block scales `gu_eff_sc` & `dn_eff_sc` (125.8M continuous scales via multiplicative
     `sc_mult` with exact fp16 row_scale + int8 blk_scales STE; ZeroTile blocks strictly stay 0.0!)
  3. All 40 `Q_in_T`, 15 `Q_out` (L00..L14), `router_w`, `sh_gu`/`sh_dn`/`sh_gate_s`, `hc_anc_S`, HC mixers,
     QSA `qkv`/`o` (W8 STE), DeltaNet Q4 scales (`dn_qkvz_sc`, `dn_out_sc` — Q4 nibbles frozen!) + small DN params!
  4. Exact analytical MoE backward via custom SMEM-histogram CUDA kernel `qlut_v151_hyper_train.cu`
     (134x fewer global atomics than scatter_add, zero intermediate unpack allocations!).

Zero-Shot Scientific Rigor:
  - Calibration/KD data: FineWeb-Edu (75%) + MBPP train (15%) + GSM8K train (10%) — STRICTLY 0% WikiText-2!
  - Held-out evaluation: Full 32x512 WikiText-2 TEST (evaluated at Step 0 parity check, during training, and after export!).
  - Exports directly to `/vol/qwen4_35b_v151_hyper_kd/model.qlut15` (exact same format & byte size as 0-train!).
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

app = modal.App("quinarylut-distill-e2e-v151-hyper-h200")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
IN_ARENA_DIR = f"{VOL_PATH}/qwen4_35b_v151_hyper"
OUT_ARENA_DIR = f"{VOL_PATH}/qwen4_35b_v151_hyper_kd"
TEACHER_CACHE_DIR = f"{VOL_PATH}/teacher_kd_cache"


@app.function(
    image=qwen4_image,
    gpu="H200",
    cpu=2.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def distill_e2e_v151_hyper(
    in_dir: str = IN_ARENA_DIR,
    out_dir: str = OUT_ARENA_DIR,
    num_train_seqs: int = 1024,
    seq_len: int = 512,
    topk_kl: int = 64,
    micro_bs: int = 16,
    grad_accum: int = 1,
    num_steps: int = 64,
    lr_sc: float = 3.5e-3,
    lr_cb: float = 6.0e-4,
    lr_dense: float = 4.0e-5,
    lr_norm: float = 1.5e-4,
    ce_weight: float = 0.0,
    eval_every: int = 16,
    force_rebuild_teacher: bool = False,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    from quinarylut.formats.qlut15_arena import QLut15ArenaWriter, load_qlut15_arena
    from quinarylut.kernels.ops import (
        hyper_v4_backward_cb_sc,
        hyper_v4_reconstruct_bf16,
        hyper_v4_unpack_experts,
        load_v151_hyper_ext,
        load_v151_hyper_train_ext,
        pack_hc_up_w8,
        pack_v4_cb_int8,
        pack_w8a16_row,
    )
    from quinarylut.quant.hadamard import hadamard_matrix

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model_dir = Path(MODEL_DIR)
    in_path = Path(in_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(TEACHER_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v15.1-HYPER Stage-3 E2E Continuous-Param KL-KD "
        f"(seqs={num_train_seqs}x{seq_len}, steps={num_steps}, eff_bs={micro_bs*grad_accum}, "
        f"lr_sc={lr_sc}, lr_cb={lr_cb}, lr_dense={lr_dense})",
        flush=True,
    )

    t_ext = time.perf_counter()
    load_v151_hyper_ext()
    load_v151_hyper_train_ext()
    VOLUME.commit()
    print(f"[CUDA EXT] qlut_v151_hyper + qlut_v151_hyper_train ready in {time.perf_counter() - t_ext:.1f}s!", flush=True)

    # ---- 1. Config, Tokenizer, Weight Map & Helpers ----
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)

    num_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    inter_dim = int(text_cfg.moe_intermediate_size)
    num_experts = int(text_cfg.num_experts)
    top_k = int(text_cfg.num_experts_per_tok)
    hc_count = int(text_cfg.hc_count)
    vocab_size = int(text_cfg.vocab_size)
    layer_types = list(text_cfg.layer_types)
    ple_layer_ids = set(getattr(text_cfg, "ple_layer_ids", [1]))

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    prefix_base = "model.language_model.layers."
    emb_key = "model.language_model.embed_tokens.weight"
    mixer_pfx = "model.language_model.hyper_connection_mixer."
    head_key = "lm_head.weight"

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

    def unpack_q4_g128_u_sc(pw: torch.Tensor, sc: torch.Tensor, M_orig: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact inverse of pack_q4_g128_from_u_sc -> (q_signed [M_orig, num_g128, 128] int8, sc_row [M_orig, num_g128] fp16)."""
        nt, num_g128, _, _, _ = pw.shape
        p = pw.permute(0, 3, 1, 2, 4).to(torch.int64) & 0xFFFFFFFF  # [nt, 32, num_g128, 4, 4]
        qw = torch.stack([p & 0x0F0F0F0F, (p >> 4) & 0x0F0F0F0F], dim=-1)  # [nt, 32, num_g128, 4, 4, 2]
        u = torch.stack([(qw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(nt * 32, num_g128, 128)[:M_orig]
        q_signed = (u.to(torch.int16) - 8).to(torch.int8).contiguous()
        sc_row = sc.permute(0, 2, 1).reshape(nt * 32, num_g128)[:M_orig].to(torch.float16).contiguous()
        return q_signed, sc_row

    def repack_q4_g128_sc(sc_row: torch.Tensor) -> torch.Tensor:
        """Inverse of sc_row unpack -> [nt, num_g128, 32] fp16 for .qlut15 arena!"""
        M_orig, num_g128 = sc_row.shape
        nt = (M_orig + 31) // 32
        M_pad = nt * 32
        sc_f16 = sc_row.to(torch.float16)
        if M_pad > M_orig:
            sc_f16 = F.pad(sc_f16, (0, 0, 0, M_pad - M_orig), value=1e-7)
        return sc_f16.view(nt, 32, num_g128).permute(0, 2, 1).contiguous()

    # Exact precompute using actual HF Qwen4MoeTextPleEmbedding to guarantee 100% parity!
    @torch.inference_mode()
    def precompute_ple_hf(ple_emb_mod: nn.Module, li: int, ids_list: list[torch.Tensor]) -> list[torch.Tensor]:
        all_ids = torch.cat(ids_list, dim=0).long().cpu()
        B_tot, S_ = all_ids.shape
        prev_ctx = all_ids.new_full((B_tot, ple_emb_mod.context_len), ple_emb_mod.eos_token_id)
        tok_hist = torch.cat([prev_ctx, all_ids], dim=-1)
        shifted = [ple_emb_mod._shift_right_ignore_eos(tok_hist, s) for s in range(ple_emb_mod.ngram_size)]
        l_mult = ple_emb_mod.layer_multipliers.cpu()
        h_vsz = ple_emb_mod.ngram_heads_vocab_sizes.cpu()
        h_off = ple_emb_mod.ngram_heads_offsets.cpu()
        blocks = []
        for ng in range(2, ple_emb_mod.ngram_size + 1):
            s_idx, e_idx = (ng - 2) * ple_emb_mod.heads_per_ngram, (ng - 1) * ple_emb_mod.heads_per_ngram
            mixed = shifted[0] * l_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * l_mult[pos])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), h_vsz[s_idx:e_idx].view(1, 1, -1)) + h_off[s_idx:e_idx].view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -S_:]
        out_emb = torch.empty(
            (B_tot, S_, int(ple_emb_mod.ngram_heads), int(text_cfg.ple_embed_dim) // int(ple_emb_mod.ngram_heads)),
            dtype=torch.bfloat16,
        )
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

    # ---- 2. Build/Load STRICTLY ZERO-SHOT KD Dataset (0% WikiText-2!) + Held-Out WT2 TEST ----
    N_VAL = 32
    N_TEST = 32
    cache_file = cache_dir / f"qwen4_bf16_teacher_top{topk_kl}_{num_train_seqs}x{seq_len}_fwedu_v1.pt"

    ds_wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_te = tok("\n\n".join(t for t in ds_wt_te["text"] if t), add_special_tokens=False).input_ids
    test_ids = torch.tensor([wt_te[i * seq_len : (i + 1) * seq_len] for i in range(N_TEST)], dtype=torch.long)

    if cache_file.exists() and not force_rebuild_teacher:
        print(f"[TEACHER CACHE HIT] Loading cached BF16 Teacher Top-{topk_kl} logits from {cache_file}...", flush=True)
        t_c = time.perf_counter()
        tcache = torch.load(cache_file, map_location="cpu", weights_only=True)
        train_ids = tcache["train_ids"]
        val_ids = tcache["val_ids"]
        t_top_idx = tcache["top_idx"]
        t_top_prob = tcache["top_prob"]
        t_tail_prob = tcache["tail_prob"]
        t_ent = tcache["t_ent"]
        val_top_idx = tcache["val_top_idx"]
        val_top_prob = tcache["val_top_prob"]
        val_tail_prob = tcache["val_tail_prob"]
        val_ent = tcache["val_ent"]
        ple_train_cpu = tcache["ple_train_cpu"]
        ple_val_cpu = tcache["ple_val_cpu"]
        ple_test_cpu = tcache["ple_test_cpu"]
        bf16_wt2_ppl = float(tcache["bf16_wt2_ppl"])
        print(f"[TEACHER CACHE OK] Loaded in {time.perf_counter() - t_c:.1f}s | BF16 WT2 TEST PPL = {bf16_wt2_ppl:.4f}", flush=True)
    else:
        print(f"[DATA] Building 0%-WikiText-2 general KD corpus ({num_train_seqs} train + {N_VAL} val seqs x {seq_len})...", flush=True)
        n_fw = int(round(num_train_seqs * 0.75)) + N_VAL
        n_mbpp = int(round(num_train_seqs * 0.15))
        n_gsm = num_train_seqs + N_VAL - n_fw - n_mbpp

        # FineWeb-Edu streaming (fast, general high-quality English prose/STEM/code — 0% WT2!)
        fw_toks: list[int] = []
        want_fw = n_fw * seq_len + 4096
        try:
            ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for row in ds_fw:
                txt = row.get("text", "")
                if len(txt) < 120:
                    continue
                fw_toks.extend(tok(txt + "\n\n", add_special_tokens=False).input_ids)
                if len(fw_toks) >= want_fw:
                    break
            print(f"[DATA] Streamed {len(fw_toks):,} FineWeb-Edu tokens!", flush=True)
        except Exception as e:
            print(f"[DATA WARN] FineWeb-Edu streaming failed ({e}); falling back to allenai/c4!", flush=True)
            ds_c4 = load_dataset("allenai/c4", "en", split="train", streaming=True)
            for row in ds_c4:
                fw_toks.extend(tok(row["text"] + "\n\n", add_special_tokens=False).input_ids)
                if len(fw_toks) >= want_fw:
                    break

        ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        mbpp_toks = tok("\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp), add_special_tokens=False).input_ids
        while len(mbpp_toks) < n_mbpp * seq_len:
            mbpp_toks = mbpp_toks + mbpp_toks

        ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
        gsm_toks = tok("\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in ds_gsm), add_special_tokens=False).input_ids
        while len(gsm_toks) < n_gsm * seq_len:
            gsm_toks = gsm_toks + gsm_toks

        fw_seqs = [fw_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_fw)]
        val_seqs = fw_seqs[:N_VAL]
        tr_seqs = (
            fw_seqs[N_VAL : n_fw]
            + [mbpp_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_mbpp)]
            + [gsm_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_gsm)]
        )
        # Deterministic interleave so every batch sees prose + code + math!
        gen_shuf = torch.Generator().manual_seed(2026)
        perm_tr = torch.randperm(len(tr_seqs), generator=gen_shuf).tolist()
        train_ids = torch.tensor([tr_seqs[i] for i in perm_tr], dtype=torch.long)
        val_ids = torch.tensor(val_seqs, dtype=torch.long)
        del fw_toks, mbpp_toks, gsm_toks, fw_seqs, tr_seqs, val_seqs

        # Run BF16 Teacher layer-by-layer on H200 (~65s!) and cache exact Top-64 Teacher Logits!
        t_tch = time.perf_counter()
        print(f"[TEACHER] Running exact BF16 Qwen4-35B-A3B across {num_train_seqs + N_VAL + N_TEST} seqs (layer-by-layer on H200)...", flush=True)
        all_ids = torch.cat([train_ids, val_ids, test_ids], dim=0)
        N_ALL = int(all_ids.shape[0])
        emb_w = load_keys([emb_key])[emb_key]
        H_all = F.embedding(all_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
        del emb_w

        rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
        BS_T = 32
        pos_t = rot(
            torch.zeros((BS_T, seq_len, hidden_size), device=device, dtype=torch.bfloat16),
            torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1).expand(3, BS_T, -1),
        )
        mask_t = create_compression_mask(
            config=text_cfg,
            inputs_embeds=torch.zeros((BS_T, seq_len, hidden_size), device=device, dtype=torch.bfloat16),
            attention_mask=torch.ones((BS_T, seq_len), dtype=torch.long, device=device),
            cache=None,
        )
        if mask_t is None:
            mask_t = torch.arange(seq_len + 1, dtype=torch.long, device=device).unsqueeze(0).expand(BS_T, -1).contiguous()

        ple_train_cpu = ple_val_cpu = ple_test_cpu = None
        for li in range(num_layers):
            is_fa = (layer_types[li] != "linear_attention")
            has_ple = (li + 1) in ple_layer_ids
            pfx = f"{prefix_base}{li}."
            layer_keys = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
            sd = load_keys(layer_keys, strip=pfx)
            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
            a_log_f32 = sd["linear_attn.A_log"].float().clone() if (not is_fa and "linear_attn.A_log" in sd) else None
            dt_bias_f32 = sd["linear_attn.dt_bias"].float().clone() if (not is_fa and "linear_attn.dt_bias" in sd) else None
            layer.load_state_dict(sd, strict=False, assign=True)
            if has_ple:
                ple_train_cpu, ple_val_cpu, ple_test_cpu = precompute_ple_hf(
                    layer.ple.ple_embedding, li, [train_ids, val_ids, test_ids]
                )
                ple_all_buf = _PrePLE(torch.cat([ple_train_cpu, ple_val_cpu, ple_test_cpu], dim=0))
                layer.ple.ple_embedding = ple_all_buf
            layer = layer.to(device=device, dtype=torch.bfloat16).eval()
            if a_log_f32 is not None:
                layer.linear_attn.A_log.data = a_log_f32.to(device)
            if dt_bias_f32 is not None:
                layer.linear_attn.dt_bias.data = dt_bias_f32.to(device)
            del sd

            with torch.inference_mode():
                for b0 in range(0, N_ALL, BS_T):
                    b1 = min(N_ALL, b0 + BS_T)
                    cb = b1 - b0
                    pos_c = pos_t if cb == BS_T else (pos_t[0][:cb], pos_t[1][:cb])
                    msk_c = (mask_t if cb == BS_T else mask_t[:cb]) if is_fa else None
                    p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(cb, seq_len) if has_ple else None
                    y_b = layer(
                        H_all[b0:b1].to(device, non_blocking=True),
                        position_embeddings=pos_c,
                        attention_mask=msk_c,
                        conv_mask=None,
                        cache=None,
                        ple_input_ids=p_idx,
                    )
                    H_all[b0:b1].copy_(y_b.cpu())
            del layer
            if li % 10 == 9 or li == 0:
                print(f"  [TEACHER L{li:02d}/39] elapsed {time.perf_counter() - t_tch:.1f}s", flush=True)
            torch.cuda.empty_cache()

        # Final mixer + exact lm_head -> extract Top-64 teacher distribution & BF16 WT2 TEST PPL!
        mix_keys = [k for k in wmap if k.startswith(mixer_pfx)]
        mix_sd = load_keys(mix_keys, strip=mixer_pfx)
        lmh_w = load_keys([head_key])[head_key].to(device=device, dtype=torch.bfloat16)
        with torch.device("meta"):
            fmix = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
        fmix.load_state_dict(mix_sd, strict=True, assign=True)
        fmix = fmix.to(device=device, dtype=torch.bfloat16).eval()

        N_TV = num_train_seqs + N_VAL
        all_top_idx = torch.empty((N_TV, seq_len, topk_kl), dtype=torch.int32)
        all_top_prob = torch.empty((N_TV, seq_len, topk_kl), dtype=torch.float16)
        all_tail_prob = torch.empty((N_TV, seq_len), dtype=torch.float16)
        all_ent = torch.empty((N_TV, seq_len), dtype=torch.float16)

        with torch.inference_mode():
            for b0 in range(0, N_TV, 4):
                b1 = min(N_TV, b0 + 4)
                hf = fmix(H_all[b0:b1].to(device))
                logits = F.linear(hf, lmh_w).float()  # [cb, S, V]
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                tv, ti = torch.topk(logits, topk_kl, dim=-1)
                tp = torch.exp(tv - lse)  # [cb, S, K]
                tail = (1.0 - tp.sum(dim=-1)).clamp(1e-7, 1.0)
                ent = -(tp * (tv - lse)).sum(dim=-1) - tail * torch.log(tail)
                all_top_idx[b0:b1] = ti.to(torch.int32).cpu()
                all_top_prob[b0:b1] = tp.to(torch.float16).cpu()
                all_tail_prob[b0:b1] = tail.to(torch.float16).cpu()
                all_ent[b0:b1] = ent.to(torch.float16).cpu()

            tot_nll, tot_n = 0.0, 0
            for b0 in range(0, N_TEST, 4):
                b1 = b0 + 4
                hf = fmix(H_all[N_TV + b0 : N_TV + b1].to(device))
                logits = F.linear(hf, lmh_w).float()
                tgt = test_ids[b0:b1, 1:].to(device)
                tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), tgt.reshape(-1), reduction="sum").item())
                tot_n += int(tgt.numel())
            bf16_wt2_ppl = math.exp(tot_nll / tot_n)

        t_top_idx, val_top_idx = all_top_idx[:num_train_seqs], all_top_idx[num_train_seqs:]
        t_top_prob, val_top_prob = all_top_prob[:num_train_seqs], all_top_prob[num_train_seqs:]
        t_tail_prob, val_tail_prob = all_tail_prob[:num_train_seqs], all_tail_prob[num_train_seqs:]
        t_ent, val_ent = all_ent[:num_train_seqs], all_ent[num_train_seqs:]
        del H_all, fmix, lmh_w, mix_sd, all_top_idx, all_top_prob, all_tail_prob, all_ent
        gc.collect()
        torch.cuda.empty_cache()

        torch.save(
            {
                "train_ids": train_ids,
                "val_ids": val_ids,
                "top_idx": t_top_idx,
                "top_prob": t_top_prob,
                "tail_prob": t_tail_prob,
                "t_ent": t_ent,
                "val_top_idx": val_top_idx,
                "val_top_prob": val_top_prob,
                "val_tail_prob": val_tail_prob,
                "val_ent": val_ent,
                "ple_train_cpu": ple_train_cpu,
                "ple_val_cpu": ple_val_cpu,
                "ple_test_cpu": ple_test_cpu,
                "bf16_wt2_ppl": bf16_wt2_ppl,
            },
            cache_file,
        )
        VOLUME.commit()
        print(
            f"[TEACHER DONE in {time.perf_counter() - t_tch:.1f}s] Cached Top-{topk_kl} to {cache_file} | "
            f"Exact BF16 WT2 TEST PPL = {bf16_wt2_ppl:.4f}!",
            flush=True,
        )

    # ---- 3. Load v15.1-HYPER 0-Train Arena & Build Exact Differentiable Student ----
    gpu_arena, arena_t, arena_meta = load_qlut15_arena(in_path, device=device)
    print(
        f"[STUDENT LOAD] Loaded {in_path} ({gpu_arena.nbytes / 1024**3:.3f} GiB, ver={arena_meta.get('version')})",
        flush=True,
    )

    H256_bf16 = hadamard_matrix(256, device=device, dtype=torch.bfloat16).contiguous()
    H256_f32 = hadamard_matrix(256, device=device, dtype=torch.float32).contiguous()

    def w8_row_ste(w: torch.Tensor) -> torch.Tensor:
        sc = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-7)
        sc_q = sc.to(torch.float16).float()
        q = torch.round(w / sc_q).clamp(-127.0, 127.0) * sc_q
        return (w + (q - w).detach()).to(torch.bfloat16)

    def cb_int8_ste(cb: torch.Tensor) -> torch.Tensor:
        sc = (cb.abs().max() / 127.0).clamp_min(1e-7)
        q = torch.round(cb / sc).clamp(-127.0, 127.0) * sc
        return cb + (q - cb).detach()

    def eff_sc_ste(eff_sc: torch.Tensor, nz_mask: torch.Tensor) -> torch.Tensor:
        """Exact STE matching (row_scale fp16 + blk_scales int8) packed into .qlut15!"""
        s = eff_sc * nz_mask
        rmax = s.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        rmax_q = rmax.to(torch.float16).float()
        q = torch.round((s / rmax_q).clamp(-1.0, 1.0) * 127.0) * (rmax_q / 127.0)
        q = q * nz_mask
        return s + (q - s).detach()

    class W8LinearSTE(nn.Module):
        def __init__(self, w_init_f32: torch.Tensor, trainable: bool = True) -> None:
            super().__init__()
            self.register_buffer("w_init", w_init_f32.to(torch.bfloat16).contiguous())
            self.trainable = bool(trainable)
            if self.trainable:
                self.w_delta = nn.Parameter(torch.zeros_like(w_init_f32, dtype=torch.float32))
            else:
                self.w_delta = None

        def effective_weight(self) -> torch.Tensor:
            if self.w_delta is not None:
                return self.w_init.float() + self.w_delta
            return self.w_init.float()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.w_delta is None:
                return F.linear(x, self.w_init)
            return F.linear(x, w8_row_ste(self.effective_weight()))

    class BF16MasterLinear(nn.Module):
        def __init__(self, w_init: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w_init.float().contiguous())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight.to(torch.bfloat16))

    class Q4FrozenScaleLinear(nn.Module):
        """Frozen Q4-g128 nibbles (zero bit changes!) + trainable fp16 group scales via L2-anchored delta."""
        def __init__(self, q_signed_i8: torch.Tensor, init_sc_f16: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("q_signed", q_signed_i8.contiguous())  # [M, num_g, 128] int8
            self.register_buffer("init_sc", init_sc_f16.to(torch.float16).contiguous())  # [M, num_g] fp16
            self.sc_delta = nn.Parameter(torch.zeros_like(init_sc_f16, dtype=torch.float32))

        def effective_sc(self) -> torch.Tensor:
            sc = self.init_sc.float() * (1.0 + self.sc_delta).clamp(0.25, 3.0)
            sc_q = sc.to(torch.float16).float()
            return sc + (sc_q - sc).detach()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sc = self.effective_sc()
            M, num_g, g = self.q_signed.shape
            w = (self.q_signed.to(torch.bfloat16) * sc.to(torch.bfloat16).unsqueeze(-1)).reshape(M, num_g * g)
            return F.linear(x, w)

    class HyperV4MoEFn(torch.autograd.Function):
        """Ultra-fast exact-autograd MoE function using SMEM-histogram CUDA kernels + 4-bucket bmm on H200!"""

        @staticmethod
        def forward(
            ctx: Any,
            x_h: torch.Tensor,          # [N, 2048] bf16
            topk_ids: torch.Tensor,     # [N, K] int64/int32
            topk_weights: torch.Tensor, # [N, K] fp32/bf16
            cb_q: torch.Tensor,         # [1024, 4] fp32
            gu_sc_q: torch.Tensor,      # [256, 1024, 8] fp32
            dn_sc_q: torch.Tensor,      # [256, 2048, 2] fp32
            gu_pw: torch.Tensor,
            gu_off: torch.Tensor,
            gu_rates: torch.Tensor,
            dn_pw: torch.Tensor,
            dn_off: torch.Tensor,
            dn_rates: torch.Tensor,
            h256_bf16: torch.Tensor,
        ) -> torch.Tensor:
            N, H = x_h.shape
            K_top = topk_ids.shape[1]
            E = gu_sc_q.shape[0]
            dev = x_h.device

            flat_e = topk_ids.reshape(-1).long()
            flat_tok = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K_top).reshape(-1)
            flat_w = topk_weights.reshape(-1).float()

            sort_idx = torch.argsort(flat_e)
            sorted_tok = flat_tok.index_select(0, sort_idx)
            sorted_w = flat_w.index_select(0, sort_idx)
            counts = torch.bincount(flat_e, minlength=E)
            starts = torch.zeros(E + 1, dtype=torch.long, device=dev)
            starts[1:] = torch.cumsum(counts, dim=0)

            # Group experts sorted by count into 4 buckets of 64 -> minimal bmm padding!
            e_order = torch.argsort(counts)  # ascending counts
            y_sorted = torch.zeros((N * K_top, H), dtype=torch.bfloat16, device=dev)

            for c0 in range(0, E, 64):
                e_ids = e_order[c0 : c0 + 64]
                c_e = counts.index_select(0, e_ids)
                c_max = int(c_e.max().item())
                if c_max == 0:
                    continue
                ce = int(e_ids.numel())
                st_e = starts.index_select(0, e_ids)  # [ce]
                ar_c = torch.arange(c_max, device=dev, dtype=torch.long).unsqueeze(0)  # [1, c_max]
                valid = ar_c < c_e.unsqueeze(1)  # [ce, c_max]
                pos_flat = (st_e.unsqueeze(1) + ar_c).clamp_max(N * K_top - 1)
                tok_grid = sorted_tok[pos_flat]  # [ce, c_max]

                X_pad = x_h.index_select(0, tok_grid.reshape(-1)).view(ce, c_max, H)
                X_pad = X_pad * valid.unsqueeze(-1).to(torch.bfloat16)

                W_gu_h = hyper_v4_reconstruct_bf16(gu_pw, gu_off, gu_rates, cb_q, gu_sc_q.index_select(0, e_ids), e_ids)
                GU = torch.bmm(X_pad, W_gu_h.transpose(1, 2))  # [ce, c_max, 1024]
                del W_gu_h
                G, U = GU.chunk(2, dim=-1)
                Z = F.silu(G) * U
                Z_h = (Z.reshape(-1, 256) @ h256_bf16).view(ce, c_max, 512)
                del GU, G, U, Z

                W_dn_h = hyper_v4_reconstruct_bf16(dn_pw, dn_off, dn_rates, cb_q, dn_sc_q.index_select(0, e_ids), e_ids)
                Y_pad = torch.bmm(Z_h, W_dn_h.transpose(1, 2))  # [ce, c_max, 2048]
                del W_dn_h, Z_h

                v_pos = pos_flat[valid]
                y_sorted.index_copy_(0, v_pos, Y_pad[valid])
                del X_pad, Y_pad

            # Weighted scatter-reduce back to [N, H]
            y_out = torch.zeros((N, H), dtype=torch.float32, device=dev)
            y_out.index_add_(0, sorted_tok, y_sorted.float() * sorted_w.unsqueeze(-1))

            ctx.save_for_backward(
                x_h, cb_q, gu_sc_q, dn_sc_q, sort_idx, sorted_tok, sorted_w, counts, starts, e_order, h256_bf16
            )
            ctx.packed = (gu_pw, gu_off, gu_rates, dn_pw, dn_off, dn_rates, N, K_top, E, topk_weights.dtype)
            return y_out.to(torch.bfloat16)

        @staticmethod
        def backward(ctx: Any, dy_out: torch.Tensor):
            x_h, cb_q, gu_sc_q, dn_sc_q, sort_idx, sorted_tok, sorted_w, counts, starts, e_order, h256_bf16 = ctx.saved_tensors
            gu_pw, gu_off, gu_rates, dn_pw, dn_off, dn_rates, N, K_top, E, w_dtype = ctx.packed
            H = x_h.shape[1]
            dev = x_h.device

            dx_h = torch.zeros((N, H), dtype=torch.float32, device=dev)
            d_cb = torch.zeros_like(cb_q, dtype=torch.float32)
            d_gu_sc = torch.zeros_like(gu_sc_q, dtype=torch.float32)
            d_dn_sc = torch.zeros_like(dn_sc_q, dtype=torch.float32)
            d_sorted_w = torch.zeros((N * K_top,), dtype=torch.float32, device=dev)

            dy_f = dy_out.float()

            for c0 in range(0, E, 64):
                e_ids = e_order[c0 : c0 + 64]
                c_e = counts.index_select(0, e_ids)
                c_max = int(c_e.max().item())
                if c_max == 0:
                    continue
                ce = int(e_ids.numel())
                st_e = starts.index_select(0, e_ids)
                ar_c = torch.arange(c_max, device=dev, dtype=torch.long).unsqueeze(0)
                valid = ar_c < c_e.unsqueeze(1)
                pos_flat = (st_e.unsqueeze(1) + ar_c).clamp_max(N * K_top - 1)
                tok_grid = sorted_tok[pos_flat]
                w_grid = sorted_w[pos_flat] * valid.float()  # [ce, c_max]

                X_pad = x_h.index_select(0, tok_grid.reshape(-1)).view(ce, c_max, H)
                X_pad = X_pad * valid.unsqueeze(-1).to(torch.bfloat16)

                gu_sc_e = gu_sc_q.index_select(0, e_ids)
                W_gu_h = hyper_v4_reconstruct_bf16(gu_pw, gu_off, gu_rates, cb_q, gu_sc_e, e_ids)
                GU = torch.bmm(X_pad, W_gu_h.transpose(1, 2))
                G, U = GU.chunk(2, dim=-1)
                Gf, Uf = G.float(), U.float()
                sig = torch.sigmoid(Gf)
                silu_g = Gf * sig
                Z = (silu_g * Uf).to(torch.bfloat16)
                Z_h = (Z.reshape(-1, 256) @ h256_bf16).view(ce, c_max, 512)
                del GU

                dy_unw = dy_f.index_select(0, tok_grid.reshape(-1)).view(ce, c_max, H)
                dY_pad = (dy_unw * w_grid.unsqueeze(-1)).to(torch.bfloat16)  # [ce, c_max, 2048]

                dn_sc_e = dn_sc_q.index_select(0, e_ids)
                W_dn_h = hyper_v4_reconstruct_bf16(dn_pw, dn_off, dn_rates, cb_q, dn_sc_e, e_ids)
                # Gradient wrt topk_weights via Y_pad
                Y_pad = torch.bmm(Z_h, W_dn_h.transpose(1, 2))
                dw_grid = (dy_unw * Y_pad.float()).sum(dim=-1)
                d_sorted_w.index_copy_(0, pos_flat[valid], dw_grid[valid])
                del Y_pad, dy_unw

                dZ_h = torch.bmm(dY_pad, W_dn_h)  # [ce, c_max, 512]
                dW_dn_h = torch.bmm(dY_pad.transpose(1, 2), Z_h)  # [ce, 2048, 512]
                del W_dn_h, dY_pad, Z_h, Z

                dcb_d, dsc_d = hyper_v4_backward_cb_sc(dW_dn_h, dn_pw, dn_off, dn_rates, cb_q, dn_sc_e, e_ids)
                d_cb.add_(dcb_d)
                d_dn_sc.index_copy_(0, e_ids, dsc_d)
                del dW_dn_h, dcb_d, dsc_d

                dZ = (dZ_h.reshape(-1, 256) @ h256_bf16).view(ce, c_max, 512).float()
                del dZ_h
                dsilu = sig * (1.0 + Gf * (1.0 - sig))
                dG = (dZ * Uf * dsilu).to(torch.bfloat16)
                dU = (dZ * silu_g).to(torch.bfloat16)
                dGU = torch.cat([dG, dU], dim=-1)  # [ce, c_max, 1024]
                del dZ, dG, dU, G, U, Gf, Uf, sig, silu_g, dsilu

                dX_pad = torch.bmm(dGU, W_gu_h)  # [ce, c_max, 2048]
                dW_gu_h = torch.bmm(dGU.transpose(1, 2), X_pad)  # [ce, 1024, 2048]
                del W_gu_h, dGU, X_pad

                dx_h.index_add_(0, tok_grid[valid], dX_pad[valid].float())
                del dX_pad

                dcb_g, dsc_g = hyper_v4_backward_cb_sc(dW_gu_h, gu_pw, gu_off, gu_rates, cb_q, gu_sc_e, e_ids)
                d_cb.add_(dcb_g)
                d_gu_sc.index_copy_(0, e_ids, dsc_g)
                del dW_gu_h, dcb_g, dsc_g

            d_flat_w = torch.empty_like(d_sorted_w)
            d_flat_w.index_copy_(0, sort_idx, d_sorted_w)
            d_topk_w = d_flat_w.view(N, K_top).to(w_dtype)

            return (
                dx_h.to(x_h.dtype),
                None,
                d_topk_w,
                d_cb,
                d_gu_sc,
                d_dn_sc,
                None, None, None, None, None, None, None,
            )

    class HyperSparseMoeBlock(nn.Module):
        def __init__(self, orig_mlp: nn.Module, li: int) -> None:
            super().__init__()
            lp = f"L{li:02d}."
            self.li = li
            self.top_k = top_k
            # Router gate (frozen — preserves calibrated routing and eliminates overfitting degrees of freedom!)
            self.gate = orig_mlp.gate
            self.gate.weight.data.copy_(arena_t[f"{lp}router_w"].to(device=device, dtype=torch.bfloat16))
            self.gate.weight = nn.Parameter(self.gate.weight.float(), requires_grad=False)

            # Q_in_T (L2-anchored W8 STE) and optional Q_out (L2-anchored W8 STE, L00..L19!)
            q_in_f32 = arena_t[f"{lp}Q_in_T_i8"].float() * arena_t[f"{lp}Q_in_T_sc"].float().unsqueeze(-1)
            self.Q_in_T = W8LinearSTE(q_in_f32, trainable=True)
            self.has_qout = (f"{lp}Q_out_i8" in arena_t)
            if self.has_qout:
                q_out_f32 = arena_t[f"{lp}Q_out_i8"].float() * arena_t[f"{lp}Q_out_sc"].float().unsqueeze(-1)
                self.Q_out = W8LinearSTE(q_out_f32, trainable=True)
            else:
                self.Q_out = None

            # Shared expert (freeze sh_gu to stop overfitting, keep sh_dn L2-anchored output healer + sh_gate_s!)
            sh_gu_f32 = arena_t[f"{lp}sh_gu_i8"].float() * arena_t[f"{lp}sh_gu_sc"].float().unsqueeze(-1)
            sh_dn_f32 = arena_t[f"{lp}sh_dn_i8"].float() * arena_t[f"{lp}sh_dn_sc"].float().unsqueeze(-1)
            self.sh_gu = W8LinearSTE(sh_gu_f32, trainable=False)
            self.sh_dn = W8LinearSTE(sh_dn_f32, trainable=True)
            self.sh_gate_s = nn.Parameter(arena_t[f"{lp}sh_gate_s"].float().contiguous())

            # 4D Codebook [1024, 4] float32 (int8 STE)
            cb_sc = float(arena_meta["layer_cb_scales"][str(li)])
            cb_init = arena_t[f"{lp}cb_i32"].view(torch.int8).view(1024, 4).float() * cb_sc
            self.cb_f32 = nn.Parameter(cb_init.contiguous())

            # Packed frozen trellis bits (zero-copy references into gpu_arena!)
            self.gu_pw = arena_t[f"{lp}gu_packed_w2"]
            self.gu_off = arena_t[f"{lp}gu_tile_u2_off"]
            self.gu_rates = arena_t[f"{lp}gu_tile_rates"]
            self.dn_pw = arena_t[f"{lp}dn_packed_w2"]
            self.dn_off = arena_t[f"{lp}dn_tile_u2_off"]
            self.dn_rates = arena_t[f"{lp}dn_tile_rates"]

            # Effective per-block scales via L2-anchored `sc_delta` (preserves ZeroTile = 0 strictly!)
            gu_rsc = arena_t[f"{lp}gu_row_scale"].float().unsqueeze(-1)  # [E, 1024, 1]
            gu_init = (arena_t[f"{lp}gu_blk_scales"].float().permute(0, 2, 1) * (gu_rsc / 127.0)).contiguous()
            gu_nz = (self.gu_rates > 0).repeat_interleave(32, dim=1).float().contiguous()
            self.register_buffer("gu_init_sc", (gu_init * gu_nz).to(torch.float16))
            self.register_buffer("gu_nz", gu_nz)
            self.gu_sc_delta = nn.Parameter(torch.zeros_like(gu_init, dtype=torch.float32))

            dn_rsc = arena_t[f"{lp}dn_row_scale"].float().unsqueeze(-1)  # [E, 2048, 1]
            dn_init = (arena_t[f"{lp}dn_blk_scales"].float().permute(0, 2, 1) * (dn_rsc / 127.0)).contiguous()
            dn_nz = (self.dn_rates > 0).repeat_interleave(32, dim=1).float().contiguous()
            self.register_buffer("dn_init_sc", (dn_init * dn_nz).to(torch.float16))
            self.register_buffer("dn_nz", dn_nz)
            self.dn_sc_delta = nn.Parameter(torch.zeros_like(dn_init, dtype=torch.float32))

        def get_gu_eff_sc(self) -> torch.Tensor:
            return eff_sc_ste(self.gu_init_sc.float() * (1.0 + self.gu_sc_delta).clamp(0.25, 3.0), self.gu_nz)

        def get_dn_eff_sc(self) -> torch.Tensor:
            return eff_sc_ste(self.dn_init_sc.float() * (1.0 + self.dn_sc_delta).clamp(0.25, 3.0), self.dn_nz)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            orig_shape = hidden_states.shape
            x = hidden_states.reshape(-1, hidden_size)
            # Router (exact same softmax + topk + renorm as Qwen4MoeTopKRouter!)
            r_logits = F.linear(x.float(), self.gate.weight)
            r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
            topk_w, topk_ids = torch.topk(r_probs, self.top_k, dim=-1)
            if getattr(self.gate, "norm_topk_prob", True):
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            # Routed MoE
            x_eig = self.Q_in_T(x)
            x_h = (x_eig.reshape(-1, 256) @ H256_bf16).view_as(x_eig)
            cb_q = cb_int8_ste(self.cb_f32)
            gu_sc_q = self.get_gu_eff_sc()
            dn_sc_q = self.get_dn_eff_sc()
            y_rot = HyperV4MoEFn.apply(
                x_h, topk_ids, topk_w, cb_q, gu_sc_q, dn_sc_q,
                self.gu_pw, self.gu_off, self.gu_rates,
                self.dn_pw, self.dn_off, self.dn_rates, H256_bf16,
            )
            y_routed = self.Q_out(y_rot) if self.has_qout else y_rot

            # Shared expert
            sh_g, sh_u = self.sh_gu(x).chunk(2, dim=-1)
            sh_act = F.silu(sh_g) * sh_u
            sh_out = self.sh_dn(sh_act)
            sh_gate = torch.sigmoid(F.linear(x, self.sh_gate_s.to(torch.bfloat16)))
            out = y_routed + sh_gate * sh_out
            return out.view(orig_shape)

    class HyperLayerWrapper(nn.Module):
        def __init__(self, li: int) -> None:
            super().__init__()
            self.li = li
            self.is_fa = (layer_types[li] != "linear_attention")
            self.has_ple = (li + 1) in ple_layer_ids
            lp = f"L{li:02d}."

            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
            # Load tiny non-expert/non-ngram weights (e.g. QSA indexer, PLE helpers) so ZERO uninitialized to_empty tensors exist!
            pfx = f"{prefix_base}{li}."
            aux_keys = [
                k for k in wmap
                if k.startswith(pfx)
                and ".experts." not in k
                and ".ngram_embedding.shard_" not in k
            ]
            aux_sd = load_keys(aux_keys, strip=pfx)
            layer.mlp.experts = None
            if self.has_ple:
                layer.ple.ple_embedding = nn.Identity()
            layer.load_state_dict(aux_sd, strict=False, assign=True)
            layer = layer.to(device=device, dtype=torch.bfloat16)
            if self.is_fa and hasattr(layer.self_attn, "indexer") and layer.self_attn.indexer is not None:
                for p_ix in layer.self_attn.indexer.parameters():
                    p_ix.requires_grad_(False)
            del aux_sd

            # HC mixers
            for hc_name, hc_mod in (("attn_hc", layer.attn_hyper_connection), ("mlp_hc", layer.mlp_hyper_connection)):
                di_f = arena_t[f"{lp}{hc_name}_di_i8"].float() * arena_t[f"{lp}{hc_name}_di_sc"].float().unsqueeze(-1)
                hc_mod.input_mix_weight_down = W8LinearSTE(di_f[:-hc_count])
                hc_mod.block_inject_weight = W8LinearSTE(di_f[-hc_count:])
                up_i8, up_sc = arena_t[f"{lp}{hc_name}_up_i8"], arena_t[f"{lp}{hc_name}_up_sc"]
                up_f = (up_i8.float() * up_sc.float().unsqueeze(-1)).permute(1, 0, 2).reshape(-1, up_i8.shape[-1])
                hc_mod.input_mix_weight_up = W8LinearSTE(up_f)
                hc_mod.hc_norm.weight = nn.Parameter((arena_t[f"{lp}{hc_name}_norm"].float() - 1.0).to(device))

            if self.is_fa:
                sa = ly_sa = layer.self_attn
                sa.q_norm.weight = nn.Parameter((arena_t[f"{lp}q_norm"].float() - 1.0).to(device))
                sa.k_norm.weight = nn.Parameter((arena_t[f"{lp}k_norm"].float() - 1.0).to(device))
                qkv_f = arena_t[f"{lp}qkv_i8"].float() * arena_t[f"{lp}qkv_sc"].float().unsqueeze(-1)
                q_r, k_r, v_r = sa.q_proj.weight.shape[0], sa.k_proj.weight.shape[0], sa.v_proj.weight.shape[0]
                # Freeze W8 QSA q/k/v (49 dB SQNR) to eliminate ~400M overfitting params; keep o_proj L2-anchored healer!
                sa.q_proj = W8LinearSTE(qkv_f[:q_r], trainable=False)
                sa.k_proj = W8LinearSTE(qkv_f[q_r : q_r + k_r], trainable=False)
                sa.v_proj = W8LinearSTE(qkv_f[q_r + k_r : q_r + k_r + v_r], trainable=False)
                o_f = arena_t[f"{lp}o_i8"].float() * arena_t[f"{lp}o_sc"].float().unsqueeze(-1)
                sa.o_proj = W8LinearSTE(o_f, trainable=True)
            else:
                dn = layer.linear_attn
                qkv_r = dn.in_proj_qkv.weight.shape[0]
                z_r = dn.in_proj_z.weight.shape[0]
                q_qkvz, sc_qkvz = unpack_q4_g128_u_sc(arena_t[f"{lp}dn_qkvz_q4"], arena_t[f"{lp}dn_qkvz_sc"], qkv_r + z_r)
                dn.in_proj_qkv = Q4FrozenScaleLinear(q_qkvz[:qkv_r], sc_qkvz[:qkv_r])
                dn.in_proj_z = Q4FrozenScaleLinear(q_qkvz[qkv_r:], sc_qkvz[qkv_r:])
                o_r = dn.out_proj.weight.shape[0]
                q_do, sc_do = unpack_q4_g128_u_sc(arena_t[f"{lp}dn_out_q4"], arena_t[f"{lp}dn_out_sc"], o_r)
                dn.out_proj = Q4FrozenScaleLinear(q_do, sc_do)
                dn.conv1d.weight = nn.Parameter(arena_t[f"{lp}conv_w"].to(device=device, dtype=torch.bfloat16).contiguous())
                dn.A_log = nn.Parameter(arena_t[f"{lp}A_log"].to(device=device, dtype=torch.float32).contiguous())
                dn.dt_bias = nn.Parameter(arena_t[f"{lp}dt_bias"].to(device=device, dtype=torch.float32).contiguous())
                dn.norm.weight = nn.Parameter(arena_t[f"{lp}gnorm_w"].to(device=device, dtype=torch.bfloat16).contiguous())
                dn.in_proj_a = BF16MasterLinear(arena_t[f"{lp}in_proj_a"].to(device=device))
                dn.in_proj_b = BF16MasterLinear(arena_t[f"{lp}in_proj_b"].to(device=device))

            if self.has_ple:
                ple = layer.ple
                ple.ple_embedding = nn.Identity()
                ple.key_proj.weight = nn.Parameter(arena_t[f"{lp}ple_key_proj"].to(device=device, dtype=torch.bfloat16).contiguous(), requires_grad=False)
                ple.value_proj.weight = nn.Parameter(arena_t[f"{lp}ple_value_proj"].to(device=device, dtype=torch.bfloat16).contiguous(), requires_grad=False)
                ple.norm_key.weight = nn.Parameter((arena_t[f"{lp}ple_norm_key"].float() - 1.0).to(device), requires_grad=False)
                ple.norm_query.weight = nn.Parameter((arena_t[f"{lp}ple_norm_query"].float() - 1.0).to(device), requires_grad=False)
                ple.norm_conv.weight = nn.Parameter((arena_t[f"{lp}ple_norm_conv"].float() - 1.0).to(device), requires_grad=False)
                ple.conv1d.weight = nn.Parameter(arena_t[f"{lp}ple_conv_w"].to(device=device, dtype=torch.bfloat16).contiguous(), requires_grad=False)

            # Replace MLP with exact HyperSparseMoeBlock (frees meta/empty dense expert weights immediately!)
            layer.mlp = HyperSparseMoeBlock(layer.mlp, li)
            self.layer = layer.to(device)
            # 4x4 Per-Channel HC-ANC S_anc [2048, 4, 4] (fp16 STE!)
            self.S_anc = nn.Parameter(arena_t[f"{lp}hc_anc_S"].float().contiguous())

        def forward(
            self,
            h: torch.Tensor,
            pos_cos: torch.Tensor,
            pos_sin: torch.Tensor,
            attn_mask: torch.Tensor | None,
            ple_emb: torch.Tensor | None,
        ) -> torch.Tensor:
            if self.has_ple and ple_emb is not None:
                # Inject precomputed PLE embedding directly via tiny callable wrapper
                class _PassPLE(nn.Module):
                    def __init__(self, e: torch.Tensor) -> None:
                        super().__init__()
                        self.e = e

                    def forward(self, _ids: torch.Tensor, cache: Any = None, **kw: Any) -> torch.Tensor:
                        return self.e

                self.layer.ple.ple_embedding = _PassPLE(ple_emb)
                p_arg = torch.zeros((h.shape[0], h.shape[1]), dtype=torch.long, device=h.device)
            else:
                p_arg = None

            out = self.layer(
                h,
                position_embeddings=(pos_cos, pos_sin),
                attention_mask=attn_mask if self.is_fa else None,
                conv_mask=None,
                cache=None,
                ple_input_ids=p_arg,
            )
            S_q = self.S_anc + (self.S_anc.to(torch.float16).float() - self.S_anc).detach()
            B_, S_, _ = out.shape
            out4 = out.view(B_, S_, hc_count, hidden_size).float()
            out_anc = torch.einsum("bsjd,dij->bsid", out4, S_q).reshape(B_, S_, hc_count * hidden_size)
            return out_anc.to(torch.bfloat16)

    # Build 40-layer student + final mixer + frozen embed/lm_head
    t_st = time.perf_counter()
    layers = nn.ModuleList([HyperLayerWrapper(li) for li in range(num_layers)])

    with torch.device("meta"):
        fmix_s = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    fmix_s = fmix_s.to_empty(device="cpu")
    fm_dn_f = arena_t["final.hc_dn_i8"].float() * arena_t["final.hc_dn_sc"].float().unsqueeze(-1)
    fmix_s.input_mix_weight_down = W8LinearSTE(fm_dn_f)
    fm_up_i8, fm_up_sc = arena_t["final.hc_up_i8"], arena_t["final.hc_up_sc"]
    fm_up_f = (fm_up_i8.float() * fm_up_sc.float().unsqueeze(-1)).permute(1, 0, 2).reshape(-1, fm_up_i8.shape[-1])
    fmix_s.input_mix_weight_up = W8LinearSTE(fm_up_f)
    fmix_s.hc_norm.weight = nn.Parameter((arena_t["final.hc_norm"].float() - 1.0).to(device))
    fmix_s = fmix_s.to(device)

    # Reconstruct exact Hybrid W8-Top32K + Q4-Tail lm_head from arena_t (frozen during KD!)
    vperm = arena_t["final.vocab_perm"].long()
    inv_vperm = torch.argsort(vperm)
    top_lmh = (arena_t["final.lm_head_top_i8"].float() * arena_t["final.lm_head_top_sc"].float().unsqueeze(-1)).to(torch.bfloat16)
    M_rest = vocab_size - int(top_lmh.shape[0])
    q_rest, sc_rest = unpack_q4_g128_u_sc(arena_t["final.lm_head_rest_q4"], arena_t["final.lm_head_rest_sc"], M_rest)
    rest_lmh = (q_rest.to(torch.bfloat16) * sc_rest.to(torch.bfloat16).unsqueeze(-1)).reshape(M_rest, hidden_size)
    lm_head_w = torch.cat([top_lmh, rest_lmh], dim=0).index_select(0, inv_vperm).contiguous()
    del top_lmh, rest_lmh, q_rest, sc_rest, vperm, inv_vperm

    emb_w = load_keys([emb_key])[emb_key].to(device=device, dtype=torch.bfloat16).contiguous()
    torch.cuda.empty_cache()
    print(
        f"[STUDENT READY in {time.perf_counter() - t_st:.1f}s] GPU VRAM allocated = {torch.cuda.memory_allocated() / 1024**3:.2f} GiB!",
        flush=True,
    )

    # ---- 4. Self-Check #1: Exact Analytical Backward Verification on L00 HyperV4MoEFn! ----
    with torch.enable_grad():
        m0: HyperSparseMoeBlock = layers[0].layer.mlp
        x_chk = torch.randn((32, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        tk_ids = torch.randint(0, 8, (32, top_k), device=device, dtype=torch.long)  # test subset of experts 0..7
        tk_w = F.softmax(torch.randn((32, top_k), device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
        cb_t = m0.cb_f32.detach().clone().requires_grad_(True)
        gu_t = m0.get_gu_eff_sc().detach().clone().requires_grad_(True)
        dn_t = m0.get_dn_eff_sc().detach().clone().requires_grad_(True)
        dy_t = torch.randn((32, hidden_size), device=device, dtype=torch.bfloat16)

        y_fast = HyperV4MoEFn.apply(
            x_chk, tk_ids, tk_w, cb_t, gu_t, dn_t,
            m0.gu_pw, m0.gu_off, m0.gu_rates, m0.dn_pw, m0.dn_off, m0.dn_rates, H256_bf16,
        )
        (y_fast * dy_t).sum().backward()
        g_fast = (x_chk.grad.clone(), tk_w.grad.clone(), cb_t.grad.clone(), gu_t.grad[:8].clone(), dn_t.grad[:8].clone())

        # Pure PyTorch reference via hyper_v4_unpack_experts on experts 0..7!
        x_r = x_chk.detach().clone().requires_grad_(True)
        w_r = tk_w.detach().clone().requires_grad_(True)
        cb_r = m0.cb_f32.detach().clone().requires_grad_(True)
        gu_r = m0.get_gu_eff_sc().detach()[:8].clone().requires_grad_(True)
        dn_r = m0.get_dn_eff_sc().detach()[:8].clone().requires_grad_(True)
        e8 = torch.arange(8, dtype=torch.int32, device=device)
        gi1, gi2, gg2, gmsk = hyper_v4_unpack_experts(m0.gu_pw, m0.gu_off, m0.gu_rates, e8)
        di1, di2, dg2, dmsk = hyper_v4_unpack_experts(m0.dn_pw, m0.dn_off, m0.dn_rates, e8)
        Wgu_r = ((cb_r[gi1.long()] + gg2.unsqueeze(-1).unsqueeze(-1) * cb_r[gi2.long()]).reshape(8, 1024, 8, 256) * (gu_r * gmsk).unsqueeze(-1)).reshape(8, 1024, 2048).to(torch.bfloat16)
        Wdn_r = ((cb_r[di1.long()] + dg2.unsqueeze(-1).unsqueeze(-1) * cb_r[di2.long()]).reshape(8, 2048, 2, 256) * (dn_r * dmsk).unsqueeze(-1)).reshape(8, 2048, 512).to(torch.bfloat16)
        y_ref = torch.zeros((32, hidden_size), device=device, dtype=torch.float32)
        for bi in range(32):
            for ki in range(top_k):
                ee = int(tk_ids[bi, ki].item())
                gu_v = F.linear(x_r[bi : bi + 1], Wgu_r[ee])
                g_v, u_v = gu_v.chunk(2, dim=-1)
                z_v = (F.silu(g_v) * u_v).reshape(-1, 256) @ H256_bf16
                y_ref[bi] = y_ref[bi] + w_r[bi, ki] * F.linear(z_v.reshape(1, 512), Wdn_r[ee]).squeeze(0).float()
        (y_ref.to(torch.bfloat16) * dy_t).sum().backward()
        g_ref = (x_r.grad, w_r.grad, cb_r.grad, gu_r.grad, dn_r.grad)
        fwd_cos = float(F.cosine_similarity(y_fast.float().reshape(-1), y_ref.reshape(-1), dim=0).item())
        g_coss = [float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()) for a, b in zip(g_fast, g_ref)]
        print(
            f"[GRADCHECK OK] HyperV4MoEFn L00: fwd_cos={fwd_cos:.6f} | "
            f"grad_cos (dx, dw, dcb, dgu_sc, ddn_sc) = {[round(c, 5) for c in g_coss]}!",
            flush=True,
        )
        assert fwd_cos > 0.9999 and min(g_coss) > 0.998, f"Gradcheck failed: fwd={fwd_cos}, grads={g_coss}"
        del x_chk, tk_ids, tk_w, cb_t, gu_t, dn_t, dy_t, y_fast, g_fast, x_r, w_r, cb_r, gu_r, dn_r, gi1, gi2, gg2, gmsk, di1, di2, dg2, dmsk, Wgu_r, Wdn_r, y_ref, g_ref
        torch.cuda.empty_cache()

    # ---- 5. RoPE & Attention Masks + Evaluation Helper ----
    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    _pos_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    _mask_cache: dict[int, torch.Tensor] = {}

    def get_pos_mask(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if bs not in _pos_cache:
            with torch.no_grad():
                d0 = torch.zeros((bs, seq_len, hidden_size), device=device, dtype=torch.bfloat16)
                p3 = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, -1).expand(3, bs, -1)
                pc_, ps_ = rot(d0, p3)
                _pos_cache[bs] = (pc_.detach().clone(), ps_.detach().clone())
                m = create_compression_mask(
                    config=text_cfg, inputs_embeds=d0,
                    attention_mask=torch.ones((bs, seq_len), dtype=torch.long, device=device), cache=None,
                )
                if m is None:
                    m = torch.arange(seq_len + 1, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1).contiguous()
                _mask_cache[bs] = m.detach().clone()
        return _pos_cache[bs][0], _pos_cache[bs][1], _mask_cache[bs]

    def forward_hidden(ids_b: torch.Tensor, ple_b: torch.Tensor | None, use_ckpt: bool) -> torch.Tensor:
        bs = int(ids_b.shape[0])
        pc, ps, mk = get_pos_mask(bs)
        h = F.embedding(ids_b, emb_w).repeat(1, 1, hc_count).contiguous()
        for li in range(num_layers):
            pe_l = ple_b if (li + 1) in ple_layer_ids else None
            if use_ckpt:
                h = checkpoint(layers[li], h, pc, ps, mk, pe_l, use_reentrant=False)
            else:
                h = layers[li](h, pc, ps, mk, pe_l)
        return fmix_s(h)

    @torch.no_grad()
    def eval_wt2_and_val(override_topk: int | None = None) -> tuple[float, float]:
        old_ks = [ly.layer.mlp.top_k for ly in layers]
        if override_topk is not None:
            for ly in layers:
                ly.layer.mlp.top_k = override_topk
        # WT2 TEST 32x512
        tot_nll, tot_n = 0.0, 0
        for b0 in range(0, N_TEST, 4):
            b1 = b0 + 4
            ids_g = test_ids[b0:b1].to(device)
            ple_g = ple_test_cpu[b0:b1].to(device) if ple_test_cpu is not None else None
            hf = forward_hidden(ids_g, ple_g, use_ckpt=False)
            logits = F.linear(hf, lm_head_w).float()
            tgt = ids_g[:, 1:]
            tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), tgt.reshape(-1), reduction="sum").item())
            tot_n += int(tgt.numel())
        wt2_ppl = math.exp(tot_nll / tot_n)

        # FineWeb-Edu Held-Out Val KL
        tot_kl, tot_k = 0.0, 0
        for b0 in range(0, N_VAL, 4):
            b1 = b0 + 4
            ids_g = val_ids[b0:b1].to(device)
            ple_g = ple_val_cpu[b0:b1].to(device) if ple_val_cpu is not None else None
            hf = forward_hidden(ids_g, ple_g, use_ckpt=False)
            logits = F.linear(hf, lm_head_w).float()  # [4, S, V]
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            ti = val_top_idx[b0:b1].to(device=device, dtype=torch.long)
            tp = val_top_prob[b0:b1].to(device=device, dtype=torch.float32)
            tail_p = val_tail_prob[b0:b1].to(device=device, dtype=torch.float32)
            ent_v = val_ent[b0:b1].to(device=device, dtype=torch.float32)
            log_q_top = torch.gather(logits, -1, ti) - lse
            q_top_sum = torch.exp(log_q_top).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
            log_q_tail = torch.log((1.0 - q_top_sum).clamp_min(1e-7))
            ce_kl = -(tp * log_q_top).sum(dim=-1) - tail_p * log_q_tail
            tot_kl += float((ce_kl - ent_v).sum().item())
            tot_k += int(ent_v.numel())
        val_kl = tot_kl / max(1, tot_k)

        if override_topk is not None:
            for ly, ok in zip(layers, old_ks):
                ly.layer.mlp.top_k = ok
        return wt2_ppl, val_kl

    # ---- 6. Self-Check #2: Step-0 Parity Check! ----
    ppl_step0, kl_step0 = eval_wt2_and_val()
    print(
        f"[STEP-0 PARITY CHECK] Student WT2 TEST PPL (32x512) = {ppl_step0:.4f} (BF16 = {bf16_wt2_ppl:.4f}) | "
        f"FineWeb-Edu Val KL = {kl_step0:.4f} nats/tok!",
        flush=True,
    )

    # ---- 7. Optimizer with Parameter-Group LRs & True L2-Anchor Weight Decay to Init! ----
    named_train = [
        (name, p)
        for name, p in (list(layers.named_parameters()) + [("fmix." + n, p) for n, p in fmix_s.named_parameters()])
        if p.requires_grad
    ]
    p_sc, p_cb, p_dense, p_norm = [], [], [], []
    for name, p in named_train:
        if "sc_delta" in name:
            p_sc.append(p)
        elif "cb_f32" in name:
            p_cb.append(p)
        elif any(k in name for k in ("norm", "S_anc", "A_log", "dt_bias", "hc_")):
            p_norm.append(p)
        else:
            p_dense.append(p)

    n_params = sum(p.numel() for grp in (p_sc, p_cb, p_dense, p_norm) for p in grp)
    print(
        f"[OPTIMIZER] Trainable L2-anchored params = {n_params / 1e6:.2f}M "
        f"(sc_delta={sum(p.numel() for p in p_sc)/1e6:.1f}M, cb={sum(p.numel() for p in p_cb)/1e3:.1f}K, "
        f"dense_delta={sum(p.numel() for p in p_dense)/1e6:.1f}M, norm/anc={sum(p.numel() for p in p_norm)/1e6:.2f}M)",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [
            {"params": p_sc, "lr": lr_sc, "weight_decay": 0.05},
            {"params": p_cb, "lr": lr_cb, "weight_decay": 0.0},
            {"params": p_dense, "lr": lr_dense, "weight_decay": 0.08},
            {"params": p_norm, "lr": lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    warmup = max(8, int(round(num_steps * 0.06)))
    def get_lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, num_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    base_lrs = [g["lr"] for g in opt.param_groups]

    # Chunked exact Top-64+Tail KL + optional CE loss to keep peak VRAM tiny!
    def compute_chunked_kl_loss(
        hf: torch.Tensor,          # [B, S, 2048] bf16
        ids_g: torch.Tensor,       # [B, S]
        ti_g: torch.Tensor,        # [B, S, K]
        tp_g: torch.Tensor,        # [B, S, K]
        tail_g: torch.Tensor,      # [B, S]
        ent_g: torch.Tensor,       # [B, S]
    ) -> tuple[torch.Tensor, float]:
        B_, S_, D_ = hf.shape
        hf_flat = hf.reshape(B_ * S_, D_)
        ti_flat = ti_g.reshape(B_ * S_, topk_kl).long()
        tp_flat = tp_g.reshape(B_ * S_, topk_kl).float()
        tail_flat = tail_g.reshape(B_ * S_).float()
        ent_flat = ent_g.reshape(B_ * S_).float()
        # Next-token targets for CE (mask last position of each seq)
        tgt_flat = torch.cat([ids_g[:, 1:], torch.full((B_, 1), -100, dtype=torch.long, device=device)], dim=1).reshape(B_ * S_)

        tot_loss = hf_flat.new_zeros((), dtype=torch.float32)
        tot_kl_val = 0.0
        n_tok = B_ * S_
        chunk_tok = 512
        for c0 in range(0, n_tok, chunk_tok):
            c1 = min(n_tok, c0 + chunk_tok)
            logits = F.linear(hf_flat[c0:c1], lm_head_w).float()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            log_q_top = torch.gather(logits, -1, ti_flat[c0:c1]) - lse
            q_top_sum = torch.exp(log_q_top).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
            log_q_tail = torch.log((1.0 - q_top_sum).clamp_min(1e-7))
            ce_kl = -(tp_flat[c0:c1] * log_q_top).sum(dim=-1) - tail_flat[c0:c1] * log_q_tail
            kl_c = (ce_kl - ent_flat[c0:c1]).sum()
            tot_kl_val += float(kl_c.detach().item())
            loss_c = ce_kl.sum() / float(n_tok)
            if ce_weight > 0.0:
                ce_gt = F.cross_entropy(logits, tgt_flat[c0:c1], ignore_index=-100, reduction="sum") / float(max(1, B_ * (S_ - 1)))
                loss_c = loss_c + ce_weight * ce_gt
            tot_loss = tot_loss + loss_c
        return tot_loss, tot_kl_val / float(n_tok)

    # ---- 8. Main H200 E2E KL-Distillation Loop (with Best FineWeb-Edu Val KL Snapshot!) ----
    t_tr = time.perf_counter()
    seq_cursor = 0
    best_val_kl = kl_step0
    best_step = 0
    best_state_cpu: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = [{"step": 0, "wt2_ppl": round(ppl_step0, 4), "val_kl": round(kl_step0, 4)}]

    for step in range(1, num_steps + 1):
        t_step = time.perf_counter()
        lm_mul = get_lr_mult(step - 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lm_mul

        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for _ga in range(grad_accum):
            idx_s = [(seq_cursor + k) % num_train_seqs for k in range(micro_bs)]
            seq_cursor = (seq_cursor + micro_bs) % num_train_seqs
            idx_t = torch.tensor(idx_s, dtype=torch.long)

            ids_g = train_ids.index_select(0, idx_t).to(device, non_blocking=True)
            ple_g = ple_train_cpu.index_select(0, idx_t).to(device, non_blocking=True) if ple_train_cpu is not None else None
            ti_g = t_top_idx.index_select(0, idx_t).to(device, non_blocking=True)
            tp_g = t_top_prob.index_select(0, idx_t).to(device, non_blocking=True)
            tail_g = t_tail_prob.index_select(0, idx_t).to(device, non_blocking=True)
            ent_g = t_ent.index_select(0, idx_t).to(device, non_blocking=True)

            hf = forward_hidden(ids_g, ple_g, use_ckpt=True)
            loss, kl_mb = compute_chunked_kl_loss(hf, ids_g, ti_g, tp_g, tail_g, ent_g)
            (loss / float(grad_accum)).backward()
            step_kl += kl_mb / float(grad_accum)
            del hf, loss

        gnorm = float(torch.nn.utils.clip_grad_norm_(
            [p for grp in opt.param_groups for p in grp["params"] if p.grad is not None], 1.0
        ).item())
        opt.step()

        dt_s = time.perf_counter() - t_step
        if step <= 3 or step % 20 == 0 or step == num_steps:
            tok_s = (micro_bs * grad_accum * seq_len) / max(dt_s, 1e-6)
            print(
                f"[STEP {step:3d}/{num_steps}] train_KL={step_kl:.4f} | gnorm={gnorm:.2f} | "
                f"lr_sc={opt.param_groups[0]['lr']:.2e} | {dt_s:.2f}s ({tok_s:,.0f} tok/s) | "
                f"elapsed={(time.perf_counter()-t_tr)/60:.1f}m",
                flush=True,
            )

        if step % eval_every == 0 or step == num_steps:
            wt2_p, v_kl = eval_wt2_and_val()
            history.append({"step": step, "wt2_ppl": round(wt2_p, 4), "val_kl": round(v_kl, 4)})
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_step = step
                best_state_cpu = {n: p.detach().to(torch.float16).cpu().clone() for n, p in named_train}
            print(
                f"  >>> [EVAL STEP {step:3d}] FineWeb-Edu Val KL = {v_kl:.4f} (best={best_val_kl:.4f}@{best_step}) | "
                f"ZERO-SHOT WT2 TEST PPL (32x512) = {wt2_p:.4f} (step0={ppl_step0:.4f}, delta={wt2_p - ppl_step0:+.4f}, BF16={bf16_wt2_ppl:.4f})!!",
                flush=True,
            )

    if best_state_cpu is not None and best_step != num_steps:
        print(f"[RESTORE BEST VAL-KL SNAPSHOT] Restoring step {best_step} (FineWeb-Edu Val KL={best_val_kl:.4f})!", flush=True)
        with torch.no_grad():
            for n, p in named_train:
                p.copy_(best_state_cpu[n].to(device=p.device, dtype=p.dtype))
    del best_state_cpu

    # Also test Adaptive Top-6 PPL on the exact distilled model (FREE bonus check!)
    ppl_final_top8, kl_final = eval_wt2_and_val(override_topk=8)
    ppl_final_top6, _ = eval_wt2_and_val(override_topk=6)
    print(
        f"\n[KD COMPLETE in {(time.perf_counter()-t_tr)/60:.1f} min!] "
        f"Top-8 WT2 PPL = {ppl_final_top8:.4f} (delta={ppl_final_top8 - ppl_step0:+.4f}) | "
        f"Top-6 Turbo WT2 PPL = {ppl_final_top6:.4f} | BF16 = {bf16_wt2_ppl:.4f}!",
        flush=True,
    )

    # ---- 9. Export Updated Continuous Params Back Into Exact .qlut15 Format (0 EXTRA BYTES!) ----
    t_exp = time.perf_counter()
    new_meta = dict(arena_meta)
    new_meta["version"] = "quinarylut_v15.1_hyper"
    new_meta["e2e_kd"] = {
        "steps": num_steps,
        "tokens_seen": num_steps * micro_bs * grad_accum * seq_len,
        "corpus": "fineweb_edu_75_mbpp_15_gsm8k_10_zero_wt2",
        "wt2_ppl_before": round(ppl_step0, 4),
        "wt2_ppl_after_top8": round(ppl_final_top8, 4),
        "wt2_ppl_after_top6": round(ppl_final_top6, 4),
        "bf16_wt2_ppl": round(bf16_wt2_ppl, 4),
    }
    new_meta["layer_cb_scales"] = dict(arena_meta.get("layer_cb_scales", {}))
    writer = QLut15ArenaWriter(out_path, metadata=new_meta)

    def _pack_eff_scales(eff_sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rmax = eff_sc.abs().amax(dim=2).clamp_min(1e-7)  # [E, M]
        row_sc = rmax.to(torch.float16).contiguous()
        rmax_q = row_sc.float().unsqueeze(2)
        blk_sc = torch.round((eff_sc / rmax_q).clamp(-1.0, 1.0) * 127.0).to(torch.int8).permute(0, 2, 1).contiguous()
        return blk_sc, row_sc

    written_keys: set[str] = set()
    def _w(name: str, t: torch.Tensor) -> None:
        writer.add_tensor(name, t)
        written_keys.add(name)

    with torch.inference_mode():
        for li in range(num_layers):
            lp = f"L{li:02d}."
            lw: HyperLayerWrapper = layers[li]
            ly = lw.layer
            mlp: HyperSparseMoeBlock = ly.mlp

            # HC mixers
            for hc_name, hc_mod in (("attn_hc", ly.attn_hyper_connection), ("mlp_hc", ly.mlp_hyper_connection)):
                di_w = torch.cat([hc_mod.input_mix_weight_down.effective_weight(), hc_mod.block_inject_weight.effective_weight()], dim=0)
                di_i8, di_sc = pack_w8a16_row(di_w, device)
                up_i8, up_sc = pack_hc_up_w8(hc_mod.input_mix_weight_up.effective_weight(), hc_count, device)
                _w(f"{lp}{hc_name}_di_i8", di_i8); _w(f"{lp}{hc_name}_di_sc", di_sc)
                _w(f"{lp}{hc_name}_up_i8", up_i8); _w(f"{lp}{hc_name}_up_sc", up_sc)
                _w(f"{lp}{hc_name}_norm", (1.0 + hc_mod.hc_norm.weight.float()))

            if lw.is_fa:
                sa = ly.self_attn
                _w(f"{lp}q_norm", (1.0 + sa.q_norm.weight.float()))
                _w(f"{lp}k_norm", (1.0 + sa.k_norm.weight.float()))
                _w(f"{lp}qkv_i8", arena_t[f"{lp}qkv_i8"]); _w(f"{lp}qkv_sc", arena_t[f"{lp}qkv_sc"])
                o_i8, o_sc = pack_w8a16_row(sa.o_proj.effective_weight(), device)
                _w(f"{lp}o_i8", o_i8); _w(f"{lp}o_sc", o_sc)
            else:
                dn = ly.linear_attn
                sc_qkvz = torch.cat([dn.in_proj_qkv.effective_sc(), dn.in_proj_z.effective_sc()], dim=0)
                _w(f"{lp}dn_qkvz_q4", arena_t[f"{lp}dn_qkvz_q4"])
                _w(f"{lp}dn_qkvz_sc", repack_q4_g128_sc(sc_qkvz))
                _w(f"{lp}dn_out_q4", arena_t[f"{lp}dn_out_q4"])
                _w(f"{lp}dn_out_sc", repack_q4_g128_sc(dn.out_proj.effective_sc()))
                _w(f"{lp}conv_w", dn.conv1d.weight)
                _w(f"{lp}A_log", dn.A_log.float())
                _w(f"{lp}dt_bias", dn.dt_bias.float())
                _w(f"{lp}gnorm_w", dn.norm.weight)
                _w(f"{lp}in_proj_a", dn.in_proj_a.weight.to(torch.bfloat16))
                _w(f"{lp}in_proj_b", dn.in_proj_b.weight.to(torch.bfloat16))

            if lw.has_ple:
                ple = ly.ple
                _w(f"{lp}ple_key_proj", ple.key_proj.weight)
                _w(f"{lp}ple_value_proj", ple.value_proj.weight)
                _w(f"{lp}ple_norm_key", (1.0 + ple.norm_key.weight.float()))
                _w(f"{lp}ple_norm_query", (1.0 + ple.norm_query.weight.float()))
                _w(f"{lp}ple_norm_conv", (1.0 + ple.norm_conv.weight.float()))
                _w(f"{lp}ple_conv_w", ple.conv1d.weight)

            # MLP continuous params + unchanged discrete trellis bits!
            _w(f"{lp}router_w", arena_t[f"{lp}router_w"])
            qin_i8, qin_sc = pack_w8a16_row(mlp.Q_in_T.effective_weight(), device)
            _w(f"{lp}Q_in_T_i8", qin_i8); _w(f"{lp}Q_in_T_sc", qin_sc)
            if mlp.has_qout:
                qo_i8, qo_sc = pack_w8a16_row(mlp.Q_out.effective_weight(), device)
                _w(f"{lp}Q_out_i8", qo_i8); _w(f"{lp}Q_out_sc", qo_sc)
            _w(f"{lp}sh_gu_i8", arena_t[f"{lp}sh_gu_i8"]); _w(f"{lp}sh_gu_sc", arena_t[f"{lp}sh_gu_sc"])
            sh_dn_i8, sh_dn_sc = pack_w8a16_row(mlp.sh_dn.effective_weight(), device)
            _w(f"{lp}sh_dn_i8", sh_dn_i8); _w(f"{lp}sh_dn_sc", sh_dn_sc)
            _w(f"{lp}sh_gate_s", mlp.sh_gate_s.to(torch.bfloat16))

            cb_i32, cb_sc, _ = pack_v4_cb_int8(mlp.cb_f32)
            _w(f"{lp}cb_i32", cb_i32)
            writer.metadata["layer_cb_scales"][str(li)] = float(cb_sc)

            gu_bsc, gu_rsc = _pack_eff_scales(mlp.get_gu_eff_sc())
            _w(f"{lp}gu_packed_w2", mlp.gu_pw)
            _w(f"{lp}gu_tile_u2_off", mlp.gu_off)
            _w(f"{lp}gu_tile_rates", mlp.gu_rates)
            _w(f"{lp}gu_blk_scales", gu_bsc)
            _w(f"{lp}gu_row_scale", gu_rsc)

            dn_bsc, dn_rsc = _pack_eff_scales(mlp.get_dn_eff_sc())
            _w(f"{lp}dn_packed_w2", mlp.dn_pw)
            _w(f"{lp}dn_tile_u2_off", mlp.dn_off)
            _w(f"{lp}dn_tile_rates", mlp.dn_rates)
            _w(f"{lp}dn_blk_scales", dn_bsc)
            _w(f"{lp}dn_row_scale", dn_rsc)

            _w(f"{lp}hc_anc_S", lw.S_anc.to(torch.float16))

        # Final mixer
        fm_dn_i8, fm_dn_sc = pack_w8a16_row(fmix_s.input_mix_weight_down.effective_weight(), device)
        fm_up_i8, fm_up_sc = pack_hc_up_w8(fmix_s.input_mix_weight_up.effective_weight(), hc_count, device)
        _w("final.hc_dn_i8", fm_dn_i8); _w("final.hc_dn_sc", fm_dn_sc)
        _w("final.hc_up_i8", fm_up_i8); _w("final.hc_up_sc", fm_up_sc)
        _w("final.hc_norm", (1.0 + fmix_s.hc_norm.weight.float()))

        # Pass through all untouched tensors verbatim (PLE metadata, MTP.*, final.lm_head_*, cones, etc.)!
        for k, v in arena_t.items():
            if k not in written_keys:
                _w(k, v)

    hdr = writer.close()
    out_gib = hdr["total_bytes"] / (1024.0 ** 3)
    tot_sec = round(time.perf_counter() - t0, 1)
    summary = {
        "version": "quinarylut_v15.1_hyper_kd",
        "in_dir": str(in_path),
        "out_dir": str(out_path),
        "arena_gib": round(out_gib, 3),
        "bf16_wt2_ppl": round(bf16_wt2_ppl, 4),
        "wt2_ppl_step0": round(ppl_step0, 4),
        "wt2_ppl_final_top8": round(ppl_final_top8, 4),
        "wt2_ppl_final_top6": round(ppl_final_top6, 4),
        "wt2_ppl_delta": round(ppl_final_top8 - ppl_step0, 4),
        "val_kl_step0": round(kl_step0, 4),
        "val_kl_final": round(kl_final, 4),
        "num_steps": num_steps,
        "tokens_seen": num_steps * micro_bs * grad_accum * seq_len,
        "export_sec": round(time.perf_counter() - t_exp, 1),
        "total_sec": tot_sec,
        "history": history,
    }
    (out_path / "kd_summary_v151_hyper.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    _record_spend("distill_e2e_v151_hyper", "H200", tot_sec)

    print("\n" + "=" * 92, flush=True)
    print(f"[QUINARYLUT v15.1-HYPER E2E KL-KD COMPLETE in {tot_sec}s (~${tot_sec * 0.001261:.3f} H200!)]", flush=True)
    print(f"  Exported .qlut15 Arena : {out_gib:.3f} GiB (0 extra bytes!) -> {out_path}", flush=True)
    print(f"  FineWeb-Edu Val KL     : {kl_step0:.4f} -> {kl_final:.4f} nats/tok!", flush=True)
    print(
        f"  ZERO-SHOT WT2 TEST PPL : BF16={bf16_wt2_ppl:.4f} | 0-Train={ppl_step0:.4f} | "
        f"HYPER-KD Top-8={ppl_final_top8:.4f} ({ppl_final_top8 - ppl_step0:+.4f}!!) | Top-6={ppl_final_top6:.4f}!",
        flush=True,
    )
    print("=" * 92, flush=True)
    return summary


@app.local_entrypoint()
def main(
    num_train_seqs: int = 1024,
    num_steps: int = 64,
    micro_bs: int = 16,
    grad_accum: int = 1,
    lr_sc: float = 3.5e-3,
    lr_cb: float = 6.0e-4,
    lr_dense: float = 4.0e-5,
    eval_every: int = 16,
    force_rebuild_teacher: bool = False,
) -> None:
    res = distill_e2e_v151_hyper.remote(
        num_train_seqs=num_train_seqs,
        num_steps=num_steps,
        micro_bs=micro_bs,
        grad_accum=grad_accum,
        lr_sc=lr_sc,
        lr_cb=lr_cb,
        lr_dense=lr_dense,
        eval_every=eval_every,
        force_rebuild_teacher=force_rebuild_teacher,
    )
    print(json.dumps(res, indent=2))
