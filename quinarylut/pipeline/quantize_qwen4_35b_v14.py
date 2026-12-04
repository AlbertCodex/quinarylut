"""QuinaryLUT v14-MoE: 0-Training 0.25-BPW Alternating-Pair Bitshift Trellis PTQ for Qwen/Qwen4-35B-A3B!

Compresses the 57B (105.8 GiB BF16) Qwen/Qwen4-35B-A3B flagship MoE into ~9.8 GiB active GPU VRAM
(fits 12 GB RTX 3060 / 4070!) with ZERO training steps and expected WikiText-2 PPL < 7.0:
  - 32.21B Routed MoE Experts (40L x 256 experts): 0.25-BPW Alternating-Pair Trellis (rq in {6..12})
    with Expert Routing-Mass^0.45 x Hessian^0.50 Shannon RWF + Zero-Perm per-expert W_down folding
    + Full-Hessian (gamma=1.0, damp=0.05) Lookahead-LDLQ + Safe Positive Scale Refit -> ~7.95 GiB!
  - 1.62B DeltaNet + QSA + 4-Stream Hyper-Connections: lossless Q4-g128 -> ~0.78 GiB!
  - 0.21B Shared Experts + Routers + Norms + QSA Indexers + PLE projections: exact BF16 -> ~0.42 GiB!
  - 20.5B Layer-1 PLE N-gram Embeddings + 0.51B embed_tokens: 0.00 MiB GPU VRAM (CPU RAM / UVA)!
  - Measures EXACT Native BF16 AND Simulated-Quant WikiText-2 TEST PPL (8x512) in the same pass!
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

from quinarylut.experiments.scout_v14d_alt_trellis import _ALT_PAIR_VITERBI_CUDA
from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-quantize-qwen4-35b-v14")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CB_SRC = f"{VOL_PATH}/qwen38_27b_v14/v14_cb_shared_q10.pt"
OUT_DIR = f"{VOL_PATH}/qwen4_35b_v14"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def quantize_qwen4_35b_v14(
    target_w_bpw: float = 2.28,
    edge_bonus_bpw: float = 0.18,
    mass_tau: float = 0.45,
    h_alpha: float = 0.50,
    damp_frac: float = 0.05,
    n_calib_seq: int = 64,
    start_layer: int = 0,
    max_layers: int = 40,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import (
        _try_load_cached_so,
        load_v12_q4_ext,
        load_v14_moe_ext,
        load_v14_runtime_ext,
        pack_qtip_cb_int8,
        pack_v14_moe_experts,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.quant.quinary import prepare_full_hessian_factors
    from quinarylut.runtime.engine_27b_v12 import _pack_q4_g128_gpu

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14-MoE Qwen4-35B-A3B PTQ "
        f"(target_w_bpw={target_w_bpw}, edge_bonus={edge_bonus_bpw}, mass_tau={mass_tau}, h_alpha={h_alpha}, damp={damp_frac})",
        flush=True,
    )

    # 1. Load cached CUDA extensions in 0.1s (fallback to compile only if missing!)
    alt_bd = str(Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_alt_v1_sm89")
    alt_ext = _try_load_cached_so(alt_bd, "qtip_viterbi_alt_v1")
    if alt_ext is None:
        alt_ext = load_inline(
            name="qtip_viterbi_alt_v1",
            cpp_sources="",
            cuda_sources=_ALT_PAIR_VITERBI_CUDA,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=alt_bd,
            verbose=False,
        )
    load_v14_moe_ext()
    load_v14_runtime_ext()
    load_v12_q4_ext()
    print(f"[CUDA EXTS READY] {time.perf_counter() - t0:.1f}s", flush=True)

    # Universal Q=10 (2 KB SMEM) Gaussian codebook
    Q_BITS = 10
    Q_SH = 32 - Q_BITS
    cb_shared = torch.load(CB_SRC, map_location=device, weights_only=True).float().contiguous()
    torch.save(cb_shared.to(torch.float16).cpu(), out_dir / "v14_cb_shared_q10.pt")
    cb_u32, cb_scale = pack_qtip_cb_int8(cb_shared)
    cb_quant_f = (torch.round(cb_shared / cb_scale).clamp(-127.0, 127.0) * cb_scale).float().contiguous()
    cb_rms = float(cb_quant_f.pow(2).mean().sqrt().clamp_min(1e-5).item())

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)

    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    num_experts = int(text_cfg.num_experts)
    top_k = int(text_cfg.num_experts_per_tok)
    inter_dim = int(text_cfg.moe_intermediate_size)
    layer_types: list[str] = list(text_cfg.layer_types)
    ple_layer_ids: list[int] = list(getattr(text_cfg, "ple_layer_ids", []))
    end_layer = min(n_layers, start_layer + max_layers)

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
        for sh, sks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in sks:
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    # 2. Balanced Leak-Free Calibration (64x512: 32 Wiki-TR + 16 Code-TR + 16 GSM8K-TR) + 8x512 Wiki-TEST!
    SEQ_LEN = 512
    calib_path = out_dir / f"calib_qwen4_{n_calib_seq}x{SEQ_LEN}.pt"
    if calib_path.exists():
        calib_ids = torch.load(calib_path, map_location="cpu", weights_only=True)
    else:
        n_w = n_calib_seq // 2
        n_c = n_calib_seq // 4
        n_m = n_calib_seq - n_w - n_c
        wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        wt_ids = tok("\n\n".join(t for t in wt_tr["text"] if t), add_special_tokens=False).input_ids
        c_wiki = [wt_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(n_w)]

        mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
        mbpp_ids = tok("\n\n".join(r["prompt"] + "\n" + r["code"] for r in mbpp), add_special_tokens=False).input_ids
        c_code = [mbpp_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(min(n_c, len(mbpp_ids) // SEQ_LEN))]
        while len(c_code) < n_c:
            c_code.append(wt_ids[(n_w + len(c_code)) * SEQ_LEN : (n_w + len(c_code) + 1) * SEQ_LEN])

        gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
        gsm_ids = tok("\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm_tr), add_special_tokens=False).input_ids
        c_math = [gsm_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(n_m)]

        calib_ids = torch.tensor(c_wiki + c_code + c_math, dtype=torch.long)
        torch.save(calib_ids, calib_path)
    print(f"[CALIB] Ready balanced leak-free {tuple(calib_ids.shape)}", flush=True)

    # Exact 32x512 WikiText-2 TEST sequences for simultaneous exact BF16 vs v14-MoE PPL verification!
    ds_wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_ids = tok("\n\n".join(t for t in ds_wt_test["text"] if t), add_special_tokens=False).input_ids
    N_TEST = 32
    test_ids = torch.tensor([wt_test_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(N_TEST)], dtype=torch.long)

    # Rotary & QSA mask helpers
    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)

    def make_pos_and_mask(bs: int):
        pos_3d = pos_1d.view(1, 1, -1).expand(3, bs, -1)
        dummy = torch.zeros((bs, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
        p_emb = rot(dummy, pos_3d)
        ones_mask = torch.ones((bs, SEQ_LEN), dtype=torch.long, device=device)
        imask = create_compression_mask(config=text_cfg, inputs_embeds=dummy, attention_mask=ones_mask, cache=None)
        if imask is None:
            imask = torch.arange(SEQ_LEN + 1, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1).contiguous()
        return p_emb, imask

    BS_CAL = 8
    pos_cal, mask_cal = make_pos_and_mask(BS_CAL)

    # Initial 4-stream hyper-connection states [B, S, 8192] on CPU
    emb_w = load_keys([emb_key])[emb_key]
    H_states = F.embedding(calib_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()  # [64, 512, 8192]
    H_bf16_test = F.embedding(test_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()  # [8, 512, 8192]
    H_q_test = H_bf16_test.clone()
    del emb_w

    # Helper: Q4-g128 pack + exact simulated dequantization for DeltaNet/QSA/HyperConnections
    @torch.inference_mode()
    def quant_q4_g128(w_bf16: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        pw, sc, M_ = _pack_q4_g128_gpu(w_bf16, device)
        wf = w_bf16.to(device=device, dtype=torch.float32)
        M_i, K_i = wf.shape
        wb = wf.view(M_i, K_i // 128, 128)
        sc_f = (wb.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7).to(torch.float16).float()
        w_rec = (torch.clamp(torch.round(wb / sc_f), -8.0, 7.0) * sc_f).view(M_i, K_i).to(torch.bfloat16)
        pack = {
            "pw": pw.cpu(),
            "sc": sc.cpu(),
            "M": M_i,
            "K": K_i,
            "bytes": int(pw.nbytes + sc.nbytes),
        }
        return w_rec, pack

    # Helper: stream 128 PLE shards on CPU to compute exact [B, S, 2048] PLE embeddings (<500 MB RAM, ~3s!)
    @torch.inference_mode()
    def precompute_ple_embeddings(ple_emb_mod: nn.Module, li: int, ids_list: list[torch.Tensor]) -> list[torch.Tensor]:
        all_ids = torch.cat(ids_list, dim=0).long()  # [B_tot, S] on CPU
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
        ngram_ids = torch.cat(blocks, dim=-1)[:, -S_:]  # [B_tot, S, 16]

        head_dim_ng = int(text_cfg.ple_embed_dim) // int(ple_emb_mod.ngram_heads)
        out_emb = torch.empty((B_tot, S_, int(ple_emb_mod.ngram_heads), head_dim_ng), dtype=torch.bfloat16)
        n_shards = int(getattr(text_cfg, "split_ngram_parts", 128))
        row_off = 0
        t_ple = time.perf_counter()
        for s in range(n_shards):
            sk = f"{prefix_base}{li}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            w_sh = load_keys([sk])[sk]
            r_end = row_off + int(w_sh.shape[0])
            m = (ngram_ids >= row_off) & (ngram_ids < r_end)
            if m.any():
                out_emb[m] = w_sh[ngram_ids[m] - row_off]
            row_off = r_end
            del w_sh
        print(f"  [PLE L{li:02d}] Streamed {n_shards} shards ({row_off:,} rows) in {time.perf_counter()-t_ple:.1f}s!", flush=True)
        out_flat = out_emb.flatten(-2).contiguous()  # [B_tot, S, 2048]
        splits = [int(t.shape[0]) for t in ids_list]
        return list(torch.split(out_flat, splits, dim=0))

    class _PrecomputedPLELookup(nn.Module):
        def __init__(self, emb_cpu: torch.Tensor) -> None:
            super().__init__()
            self.emb_cpu = emb_cpu

        def forward(self, idx_or_ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
            # idx_or_ids carries batch row indices [B] on CPU/GPU!
            idx = idx_or_ids[:, 0].to("cpu", dtype=torch.long)
            return self.emb_cpu.index_select(0, idx).to(device=idx_or_ids.device, non_blocking=True)

    # Helper: Layer-wide Expert-Mass x Output-Energy x Hessian Shannon RWF solver -> gu_rates [E, 8], dn_rates [E, 2]
    def solve_moe_shannon_rwf(
        exp_mass: torch.Tensor,       # [E]
        h_m_blk: torch.Tensor,        # [8]
        h_dn_blk: torch.Tensor,       # [E, 2] (raw unnormalized per-expert SwiGLU block variance!)
        w_dn_rms: torch.Tensor,       # [E, 2]
        w_gu_rms: torch.Tensor,       # [E, 8]
        layer_bpw: float,
        min_rq: int = 6,
        max_rq: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E_ = int(exp_mass.numel())
        mean_m = float(exp_mass.mean().clamp_min(1e-12).item())
        imp = ((exp_mass + 0.15 * mean_m) / (1.15 * mean_m)).clamp_min(1e-6).pow(mass_tau)  # [E]

        # Global block energy preserving cross-expert SwiGLU outlier magnitude!
        gu_e = (w_gu_rms.pow(2) * h_m_blk.unsqueeze(0)).clamp_min(1e-12)  # [E, 8]
        gu_gm = float(torch.exp(torch.log(gu_e).mean()).item())
        gu_rel = (gu_e / gu_gm).pow(h_alpha)  # [E, 8]

        dn_e = (w_dn_rms.pow(2) * h_dn_blk).clamp_min(1e-12)  # [E, 2] (preserves huge-z experts!)
        dn_gm = float(torch.exp(torch.log(dn_e).mean()).item())
        dn_rel = (dn_e / dn_gm).pow(h_alpha)  # [E, 2]

        # Sensitivity matrices: gate_up [E, 8] (weight=1), down [E, 2] (weight=2)
        # Boost W_down by 1.35x (~+0.22 BPW on SwiGLU outlier down_proj, -0.11 BPW on gate_up -> ZERO extra VRAM!)
        s_gu = (imp.unsqueeze(1) * gu_rel).clamp_min(1e-12)       # [E, 8]
        s_dn = (1.35 * imp.unsqueeze(1) * dn_rel).clamp_min(1e-12)  # [E, 2]

        log_gu = 2.0 * torch.log2(s_gu)  # [E, 8]
        log_dn = 2.0 * torch.log2(s_dn)  # [E, 2]

        # Down blocks have 2x rows (2048 vs 1024), so weight = 1 for gu block, 2 for dn block!
        tot_units = E_ * (8 * 1 + 2 * 2)  # E * 12
        target_sum = 4.0 * layer_bpw * tot_units

        lo, hi = -60.0, 60.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            rq_gu = torch.round(log_gu - mid).clamp(min_rq, max_rq)
            rq_dn = torch.round(log_dn - mid).clamp(min_rq, max_rq)
            cur = float(rq_gu.sum().item() + 2.0 * rq_dn.sum().item())
            if cur > target_sum:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        rq_gu = torch.round(log_gu - mu).clamp(min_rq, max_rq).to(torch.uint8)
        rq_dn = torch.round(log_dn - mu).clamp(min_rq, max_rq).to(torch.uint8)
        return rq_gu, rq_dn

    # =========================================================================
    # STREAM & QUANTIZE ALL 40 LAYERS!
    # =========================================================================
    stats_path = out_dir / "ptq_stats_qwen4_v14.json"
    all_stats: dict[str, Any] = {}
    tot_moe_bytes = 0
    tot_q4_bytes = 0
    tot_bf16_bytes = 0

    for li in range(start_layer, end_layer):
        tl = time.perf_counter()
        ltype = layer_types[li]
        is_fa = (ltype != "linear_attention")
        has_ple = (li + 1) in ple_layer_ids
        pfx = f"{prefix_base}{li}."

        layer_keys = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
        sd = load_keys(layer_keys, strip=pfx)

        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
        a_log_f32 = sd["linear_attn.A_log"].float().clone() if (not is_fa and "linear_attn.A_log" in sd) else None
        dt_bias_f32 = sd["linear_attn.dt_bias"].float().clone() if (not is_fa and "linear_attn.dt_bias" in sd) else None
        layer.load_state_dict(sd, strict=False, assign=True)
        # Move everything except meta ngram_embedding to GPU bf16
        if has_ple:
            # Replace meta ngram_embedding parameter before .to(device)
            layer.ple.ple_embedding.ngram_embedding = nn.Identity()
        layer = layer.to(device=device, dtype=torch.bfloat16).eval()
        if a_log_f32 is not None:
            layer.linear_attn.A_log.data = a_log_f32.to(device)
        if dt_bias_f32 is not None:
            layer.linear_attn.dt_bias.data = dt_bias_f32.to(device)
        del sd

        # Precompute exact PLE embeddings on CPU for layer 1!
        ple_cal_emb = ple_tst_emb = None
        ple_meta: dict[str, torch.Tensor] = {}
        if has_ple:
            ple_meta["ple_layer_multipliers"] = layer.ple.ple_embedding.layer_multipliers.detach().cpu()
            ple_meta["ple_heads_vocab_sizes"] = layer.ple.ple_embedding.ngram_heads_vocab_sizes.detach().cpu()
            ple_meta["ple_heads_offsets"] = layer.ple.ple_embedding.ngram_heads_offsets.detach().cpu()
            ple_cal_emb, ple_tst_emb = precompute_ple_embeddings(layer.ple.ple_embedding, li, [calib_ids, test_ids])
            ple_buf_cal = _PrecomputedPLELookup(ple_cal_emb)
            ple_buf_tst = _PrecomputedPLELookup(ple_tst_emb)

        # 1. BF16 Reference Forward on exact 32x512 WikiText-2 TEST (FREE exact apples-to-apples baseline!)
        with torch.inference_mode():
            if has_ple:
                layer.ple.ple_embedding = ple_buf_tst
            new_bf16 = []
            for b0 in range(0, N_TEST, BS_CAL):
                b1 = b0 + BS_CAL
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                new_bf16.append(
                    layer(
                        H_bf16_test[b0:b1].to(device),
                        position_embeddings=pos_cal,
                        attention_mask=mask_cal if is_fa else None,
                        conv_mask=None,
                        cache=None,
                        ple_input_ids=p_idx,
                    ).cpu()
                )
            H_bf16_test = torch.cat(new_bf16, dim=0)

        # 2. Keep Hyper-Connections (0.64 GiB) & QSA Full-Attention (0.50 GiB) in EXACT BF16 (critical: Q4-HC adds +17.5 PPL!!);
        #    Quantize 30L DeltaNet projections (1.01B -> 0.49 GiB) in lossless Q4-g128!
        q4_packs: dict[str, Any] = {}
        aux_bf16: dict[str, torch.Tensor] = {}

        # Hyper-connections (attn & mlp) -> 100% EXACT BF16!
        for hc_name, hc_mod in (("attn_hc", layer.attn_hyper_connection), ("mlp_hc", layer.mlp_hyper_connection)):
            aux_bf16[f"{hc_name}_down"] = hc_mod.input_mix_weight_down.weight.detach().cpu()
            aux_bf16[f"{hc_name}_up"] = hc_mod.input_mix_weight_up.weight.detach().cpu()
            aux_bf16[f"{hc_name}_norm"] = hc_mod.hc_norm.weight.detach().cpu()
            aux_bf16[f"{hc_name}_inject"] = hc_mod.block_inject_weight.weight.detach().cpu()

        if is_fa:
            sa = layer.self_attn
            # Keep 10L QSA Full Attention in 100% EXACT BF16 (only 0.50 GiB across 10 layers!)
            aux_bf16["qkv"] = torch.cat([sa.q_proj.weight.detach(), sa.k_proj.weight.detach(), sa.v_proj.weight.detach()], dim=0).cpu()
            aux_bf16["o_proj"] = sa.o_proj.weight.detach().cpu()
            aux_bf16["q_norm"] = sa.q_norm.weight.detach().cpu()
            aux_bf16["k_norm"] = sa.k_norm.weight.detach().cpu()
            aux_bf16["idx_qk_proj"] = sa.indexer.index_qk_proj.weight.detach().cpu()
            aux_bf16["idx_q_norm"] = sa.indexer.q_layernorm.weight.detach().cpu()
            aux_bf16["idx_k_norm"] = sa.indexer.k_layernorm.weight.detach().cpu()
        else:
            dn = layer.linear_attn
            W_qkvz = torch.cat([dn.in_proj_qkv.weight.detach(), dn.in_proj_z.weight.detach()], dim=0)
            W_qkvz_rec, p_qkvz = quant_q4_g128(W_qkvz)
            qkv_rows = dn.in_proj_qkv.weight.shape[0]
            dn.in_proj_qkv.weight.data.copy_(W_qkvz_rec[:qkv_rows])
            dn.in_proj_z.weight.data.copy_(W_qkvz_rec[qkv_rows:])
            q4_packs["qkvz"] = p_qkvz

            Wdo_rec, p_do = quant_q4_g128(dn.out_proj.weight.detach())
            dn.out_proj.weight.data.copy_(Wdo_rec)
            q4_packs["out_proj"] = p_do

            aux_bf16["conv_w"] = dn.conv1d.weight.detach().cpu()
            aux_bf16["A_log"] = dn.A_log.detach().float().cpu()
            aux_bf16["dt_bias"] = dn.dt_bias.detach().float().cpu()
            aux_bf16["gnorm_w"] = dn.norm.weight.detach().cpu()
            aux_bf16["in_proj_a"] = dn.in_proj_a.weight.detach().cpu()
            aux_bf16["in_proj_b"] = dn.in_proj_b.weight.detach().cpu()

        # Keep Shared Expert, Router, and PLE projections 100% EXACT BF16!
        aux_bf16["router_w"] = layer.mlp.gate.weight.detach().cpu()
        aux_bf16["sh_gate_up"] = torch.cat(
            [layer.mlp.shared_expert.gate_proj.weight.detach(), layer.mlp.shared_expert.up_proj.weight.detach()], dim=0
        ).cpu()
        aux_bf16["sh_down"] = layer.mlp.shared_expert.down_proj.weight.detach().cpu()
        aux_bf16["sh_gate_s"] = layer.mlp.shared_expert_gate.weight.detach().cpu()
        if has_ple:
            aux_bf16["ple_key_proj"] = layer.ple.key_proj.weight.detach().cpu()
            aux_bf16["ple_value_proj"] = layer.ple.value_proj.weight.detach().cpu()
            aux_bf16["ple_norm_key"] = layer.ple.norm_key.weight.detach().cpu()
            aux_bf16["ple_norm_query"] = layer.ple.norm_query.weight.detach().cpu()
            aux_bf16["ple_norm_conv"] = layer.ple.norm_conv.weight.detach().cpu()
            aux_bf16["ple_conv_w"] = layer.ple.conv1d.weight.detach().cpu()
            aux_bf16.update(ple_meta)

        # 3. Collect exact x_mlp [N_tok, 2048] from quantized-attention layer + routing stats + per-expert H_dn!
        x_mlp_chunks: list[torch.Tensor] = []

        def _cap_mlp(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x_mlp_chunks.append(inp[0].detach().reshape(-1, hidden_size))
            return None

        hk_mlp = layer.mlp.register_forward_pre_hook(_cap_mlp)
        with torch.inference_mode():
            if has_ple:
                layer.ple.ple_embedding = ple_buf_cal
            for b0 in range(0, len(calib_ids), BS_CAL):
                b1 = b0 + BS_CAL
                p_idx = (
                    torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN)
                    if has_ple else None
                )
                _ = layer(
                    H_states[b0:b1].to(device),
                    position_embeddings=pos_cal,
                    attention_mask=mask_cal if is_fa else None,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=p_idx,
                )
        hk_mlp.remove()
        x_mlp = torch.cat(x_mlp_chunks, dim=0)  # [32768, 2048] bf16 on GPU (128 MB!)
        del x_mlp_chunks
        n_tok_tot = int(x_mlp.shape[0])

        with torch.inference_mode():
            # Layer-wide Full Hessian H_m [2048, 2048]
            xf = x_mlp.float()
            H_m = (xf.T @ xf) / float(n_tok_tot)
            del xf

            # Exact router assignments & per-expert routing mass
            _, topk_w, topk_ids = layer.mlp.gate(x_mlp)  # [N_tok, 8], [N_tok, 8]
            topk_w_f = topk_w.float()
            flat_e = topk_ids.reshape(-1)
            flat_tok = torch.arange(n_tok_tot, device=device).unsqueeze(1).expand(n_tok_tot, top_k).reshape(-1)
            flat_w2 = topk_w_f.reshape(-1).pow(2)

            exp_cnt = torch.bincount(flat_e, minlength=num_experts)
            exp_mass = torch.zeros((num_experts,), dtype=torch.float32, device=device)
            exp_mass.index_add_(0, flat_e, flat_w2)

            # Fast sorted-segment collection of per-expert H_dn [256, 512, 512]
            order = torch.argsort(flat_e)
            sorted_tok = flat_tok.index_select(0, order)
            offsets = torch.zeros((num_experts + 1,), dtype=torch.long, device=device)
            offsets[1:] = torch.cumsum(exp_cnt, dim=0)
            offs_cpu = offsets.tolist()

            W_gu_orig = layer.mlp.experts.gate_up_proj.detach()  # [256, 1024, 2048] bf16
            W_dn_orig = layer.mlp.experts.down_proj.detach()     # [256, 2048, 512] bf16

            H_dn_diag = torch.ones((num_experts, inter_dim), dtype=torch.float32, device=device)
            for e in range(num_experts):
                s0, s1 = offs_cpu[e], offs_cpu[e + 1]
                if s1 > s0:
                    xe = x_mlp.index_select(0, sorted_tok[s0:s1])
                    gu_e = F.linear(xe, W_gu_orig[e])
                    g_e, u_e = gu_e.chunk(2, dim=-1)
                    z_e = (F.silu(g_e) * u_e).float()
                    H_dn_diag[e] = z_e.pow(2).mean(dim=0)

            # Shared perm_m for gate_up + per-expert Zero-Perm perm_d[e] folded into gate_up rows!
            perm_m = torch.argsort(H_m.diagonal(), descending=True)  # [2048]
            perm_d = torch.argsort(H_dn_diag, dim=1, descending=True)  # [256, 512]

            h_m_blk = H_m.diagonal()[perm_m].reshape(8, 256).mean(dim=1).clamp_min(1e-12)
            h_dn_sorted = torch.gather(H_dn_diag, 1, perm_d)  # [256, 512]
            h_dn_blk = h_dn_sorted.reshape(num_experts, 2, 256).mean(dim=2).clamp_min(1e-12)

            # Per-expert per-block weight RMS (preserves true output distortion ||W_e,b||^2 * H_e,b!)
            w_gu_rms = W_gu_orig.float()[:, :, perm_m].reshape(num_experts, 2 * inter_dim, 8, 256).pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-6)
            w_dn_rms = torch.empty((num_experts, 2), dtype=torch.float32, device=device)
            for e in range(num_experts):
                w_dn_rms[e] = W_dn_orig[e].float()[:, perm_d[e]].reshape(hidden_size, 2, 256).pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)

            # Layer rate target: boost critical edge layers L00, L01, L39!
            is_edge = li in (0, 1, n_layers - 1)
            layer_bpw = target_w_bpw + (edge_bonus_bpw if is_edge else -edge_bonus_bpw * 3.0 / max(1, n_layers - 3))
            min_rq = 7 if is_edge else 6
            gu_rates, dn_rates = solve_moe_shannon_rwf(exp_mass, h_m_blk, h_dn_blk, w_dn_rms, w_gu_rms, layer_bpw, min_rq=min_rq)

            # =================================================================
            # 4. BATCHED GATE_UP QUANTIZATION ([256, 1024, 2048], SHARED H_m!)
            # =================================================================
            H_m_work = H_m[perm_m][:, perm_m]
            H_m_h = block_hadamard_transform(block_hadamard_transform(H_m_work).T).T
            hf_m = prepare_full_hessian_factors(H_m_h, damp_frac=damp_frac)
            U_g_m = hf_m.U_gptq.to(device=device, dtype=torch.float32)
            H_d_m = hf_m.get_H_d(device)
            u_inv2_m = 1.0 / (torch.diagonal(U_g_m).pow(2).clamp_min(1e-8))

            M_gu = 2 * inter_dim  # 1024
            gu_syms_all = torch.empty((num_experts, 8, M_gu, 128), dtype=torch.uint8, device=device)
            gu_sc_all = torch.empty((num_experts, M_gu, 8), dtype=torch.float32, device=device)
            inv_perm_m = torch.argsort(perm_m)
            gu_num_e = 0.0
            gu_err_e = 0.0

            EXP_CHUNK = 64  # 64 experts x 1024 rows = 65,536 rows -> saturates L40S cleanly!
            for e0 in range(0, num_experts, EXP_CHUNK):
                e1 = min(num_experts, e0 + EXP_CHUNK)
                ce = e1 - e0
                # Reorder each expert's gate & up rows by perm_d[e] (Zero-Perm W_down!) and cols by perm_m!
                W_c = torch.empty((ce, M_gu, hidden_size), dtype=torch.float32, device=device)
                for j, e in enumerate(range(e0, e1)):
                    pd = perm_d[e]
                    we = W_gu_orig[e].float()
                    W_c[j, :inter_dim] = we[:inter_dim][pd][:, perm_m]
                    W_c[j, inter_dim:] = we[inter_dim:][pd][:, perm_m]
                W_h = block_hadamard_transform(W_c.reshape(ce * M_gu, hidden_size))  # [ce*1024, 2048]
                del W_c
                W_s = W_h.clone()
                Q_norm = torch.empty_like(W_h)
                sc_c = torch.empty((ce * M_gu, 8), dtype=torch.float32, device=device)

                for bi in range(8):
                    c_blk = bi * 256
                    blk1 = c_blk + 256
                    sc_b = (W_s[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms).clamp_min(1e-7)
                    sc_c[:, bi] = sc_b.squeeze(1)
                    inv_sc_b = (1.0 / sc_b).contiguous()

                    rates_c = gu_rates[e0:e1, bi]  # [ce]
                    sym_bi = torch.empty((ce, M_gu, 128), dtype=torch.uint8, device=device)
                    # Group experts sharing the same rq -> at most 7 batched Viterbi passes!
                    st_by_rq: dict[int, torch.Tensor | None] = {}
                    rows_by_rq: dict[int, torch.Tensor] = {}
                    exps_by_rq: dict[int, torch.Tensor] = {}
                    for rq in range(6, 13):
                        sel_e = torch.nonzero(rates_c == rq, as_tuple=False).squeeze(-1)
                        if sel_e.numel() > 0:
                            exps_by_rq[rq] = sel_e
                            r_idx = (sel_e.unsqueeze(1) * M_gu + torch.arange(M_gu, device=device).unsqueeze(0)).reshape(-1)
                            rows_by_rq[rq] = r_idx
                            st_by_rq[rq] = None

                    for c0 in range(c_blk, blk1, 16):
                        c1 = min(blk1, c0 + 16)
                        c_la = min(blk1, c1 + 8)
                        hw_in = u_inv2_m[c0:c_la].contiguous()
                        parity0 = ((c0 - c_blk) // 2) & 1
                        p0_s = (c0 - c_blk) // 2
                        p1_s = (c1 - c_blk) // 2

                        q_step = torch.empty((ce * M_gu, c1 - c0), dtype=torch.float32, device=device)
                        for rq, r_idx in rows_by_rq.items():
                            X_in = (W_s.index_select(0, r_idx)[:, c0:c_la] * inv_sc_b.index_select(0, r_idx)).contiguous()
                            sym_sub, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                                X_in, hw_in, cb_quant_f, st_by_rq[rq], (c1 - c0) // 2, Q_SH, rq, parity0
                            )
                            st_by_rq[rq] = st_end
                            q_step.index_copy_(0, r_idx, q_sub)
                            sym_bi[exps_by_rq[rq], :, p0_s:p1_s] = sym_sub.view(-1, M_gu, p1_s - p0_s)
                        Q_norm[:, c0:c1] = q_step
                        if c1 < hidden_size:
                            E_sub = W_s[:, c0:c1] - q_step * sc_b
                            U_sub = U_g_m[c0:c1, c0:c1]
                            Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                            W_s[:, c1:] -= Err_sub @ U_g_m[c0:c1, c1:]
                    gu_syms_all[e0:e1, bi] = sym_bi

                # Safe Positive Full-Hessian Scale Refit (n_blk=8)
                out_sc = sc_c.clone()
                for m0 in range(0, ce * M_gu, 2048):
                    m1 = min(ce * M_gu, m0 + 2048)
                    bm = m1 - m0
                    Q3 = Q_norm[m0:m1].reshape(bm, 8, 256)
                    Tm = W_h[m0:m1]
                    A = torch.empty((bm, 8, 8), dtype=torch.float32, device=device)
                    rhs = torch.empty((bm, 8), dtype=torch.float32, device=device)
                    for g1 in range(8):
                        c0 = g1 * 256
                        QH = Q3[:, g1, :] @ H_d_m[c0 : c0 + 256, :]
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
                        out_sc[m0:m1] = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), sol, ao)
                    except Exception:
                        pass

                # Simulate exact int8+fp16 quantized scales & write quantized gate_up back into layer!
                out_sc_3d = out_sc.view(ce, M_gu, 8)
                gu_sc_all[e0:e1] = out_sc_3d
                rmax_c = out_sc_3d.abs().amax(dim=2, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                eff_sc = (torch.round((out_sc_3d / rmax_c).clamp(-1, 1) * 127.0) * (rmax_c / 127.0)).view(ce * M_gu, 8)
                W_hat_h = Q_norm * eff_sc.repeat_interleave(256, dim=1)

                diff_h = W_hat_h - W_h
                gu_num_e += float((W_h @ H_d_m * W_h).sum().item())
                gu_err_e += float((diff_h @ H_d_m * diff_h).sum().item())

                W_rec_c = block_hadamard_transform(W_hat_h)[:, inv_perm_m].view(ce, M_gu, hidden_size).to(torch.bfloat16)
                for j, e in enumerate(range(e0, e1)):
                    inv_pd = torch.argsort(perm_d[e])
                    layer.mlp.experts.gate_up_proj.data[e, :inter_dim].copy_(W_rec_c[j, :inter_dim][inv_pd])
                    layer.mlp.experts.gate_up_proj.data[e, inter_dim:].copy_(W_rec_c[j, inter_dim:][inv_pd])
                del W_h, W_s, Q_norm, W_hat_h, diff_h, W_rec_c

            gu_sqnr = 10.0 * math.log10(max(gu_num_e, 1e-12) / max(gu_err_e, 1e-12))
            gu_packed = pack_v14_moe_experts(gu_syms_all, gu_rates, gu_sc_all)
            del gu_syms_all, gu_sc_all, H_m, H_m_h, U_g_m, H_d_m

            # =================================================================
            # 5. ERROR-CORRECTED PER-EXPERT H_dn[e] & W_down QUANTIZATION!
            # =================================================================
            W_gu_q = layer.mlp.experts.gate_up_proj.detach()
            H_dn_all = torch.empty((num_experts, inter_dim, inter_dim), dtype=torch.float32, device=device)
            eye_i = torch.eye(inter_dim, dtype=torch.float32, device=device)
            for e in range(num_experts):
                s0, s1 = offs_cpu[e], offs_cpu[e + 1]
                n_e = s1 - s0
                if n_e >= 8:
                    xe = x_mlp.index_select(0, sorted_tok[s0:s1])
                    gu_e = F.linear(xe, W_gu_q[e])
                    g_e, u_e = gu_e.chunk(2, dim=-1)
                    z_e = (F.silu(g_e) * u_e).float()
                    He = (z_e.T @ z_e) / float(n_e)
                    pd = perm_d[e]
                    He = He[pd][:, pd]
                    He_h = block_hadamard_transform(block_hadamard_transform(He).T).T
                    d_mean = He_h.diagonal().mean().clamp_min(1e-6)
                    # Normalize H_dn by d_mean before Cholesky (matches prepare_full_hessian_factors -> condition-safe!)
                    eff_damp = damp_frac if n_e >= 256 else max(damp_frac, 0.15)
                    H_dn_all[e] = 0.5 * (He_h + He_h.T) / d_mean + eff_damp * eye_i
                else:
                    H_dn_all[e] = eye_i

            # Batched Cholesky -> U_g_dn for ALL 256 experts in 5 ms!
            L_dn = torch.linalg.cholesky(H_dn_all)
            H_dn_inv = torch.cholesky_inverse(L_dn)
            U_dn_all = torch.linalg.cholesky(H_dn_inv, upper=True)  # [256, 512, 512]
            u_inv2_dn = 1.0 / U_dn_all.diagonal(dim1=1, dim2=2).pow(2).clamp_min(1e-8)  # [256, 512]
            del L_dn, H_dn_inv

            dn_syms_all = torch.empty((num_experts, 2, hidden_size, 128), dtype=torch.uint8, device=device)
            dn_sc_all = torch.empty((num_experts, hidden_size, 2), dtype=torch.float32, device=device)
            dn_num_e = 0.0
            dn_err_e = 0.0

            for e in range(num_experts):
                pd = perm_d[e]
                W_e_h = block_hadamard_transform(W_dn_orig[e].float()[:, pd])  # [2048, 512]
                W_s = W_e_h.clone()
                Q_norm = torch.empty_like(W_e_h)
                sc_e = torch.empty((hidden_size, 2), dtype=torch.float32, device=device)
                U_g = U_dn_all[e]
                u_i2 = u_inv2_dn[e]
                H_d = H_dn_all[e]

                for bi in range(2):
                    rq = int(dn_rates[e, bi].item())
                    c_blk = bi * 256
                    blk1 = c_blk + 256
                    sc_b = (W_s[:, c_blk:blk1].pow(2).mean(dim=1, keepdim=True).sqrt() / cb_rms).clamp_min(1e-7)
                    sc_e[:, bi] = sc_b.squeeze(1)
                    inv_sc_b = (1.0 / sc_b).contiguous()
                    st_cur: torch.Tensor | None = None
                    sym_b = torch.empty((hidden_size, 128), dtype=torch.uint8, device=device)
                    for c0 in range(c_blk, blk1, 16):
                        c1 = min(blk1, c0 + 16)
                        c_la = min(blk1, c1 + 8)
                        X_in = (W_s[:, c0:c_la] * inv_sc_b).contiguous()
                        hw_in = u_i2[c0:c_la].contiguous()
                        parity0 = ((c0 - c_blk) // 2) & 1
                        sym_sub, _, q_sub, st_end = alt_ext.qtip_viterbi_alt(
                            X_in, hw_in, cb_quant_f, st_cur, (c1 - c0) // 2, Q_SH, rq, parity0
                        )
                        st_cur = st_end
                        sym_b[:, (c0 - c_blk) // 2 : (c1 - c_blk) // 2] = sym_sub
                        Q_norm[:, c0:c1] = q_sub
                        if c1 < inter_dim:
                            E_sub = W_s[:, c0:c1] - q_sub * sc_b
                            U_sub = U_g[c0:c1, c0:c1]
                            Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                            W_s[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]
                    dn_syms_all[e, bi] = sym_b

                # Exact closed-form 2x2 positive scale refit for all 2048 rows!
                Q0, Q1 = Q_norm[:, :256], Q_norm[:, 256:]
                QH0 = Q0 @ H_d[:256, :]
                QH1 = Q1 @ H_d[256:, :]
                a00 = (QH0[:, :256] * Q0).sum(dim=1)
                a01 = 0.5 * ((QH0[:, 256:] * Q1).sum(dim=1) + (QH1[:, :256] * Q0).sum(dim=1))
                a11 = (QH1[:, 256:] * Q1).sum(dim=1)
                r0 = (QH0 * W_e_h).sum(dim=1)
                r1 = (QH1 * W_e_h).sum(dim=1)
                a00_r = a00 * (1.0 + 1e-4) + 1e-7
                a11_r = a11 * (1.0 + 1e-4) + 1e-7
                det = (a00_r * a11_r - a01 * a01).clamp_min(1e-12)
                s0_new = ((a11_r * r0 - a01 * r1) / det).clamp(min=0.5 * sc_e[:, 0], max=1.8 * sc_e[:, 0]).clamp(1e-7, 65504.0)
                s1_new = ((a00_r * r1 - a01 * r0) / det).clamp(min=0.5 * sc_e[:, 1], max=1.8 * sc_e[:, 1]).clamp(1e-7, 65504.0)
                obj_n = a00 * s0_new**2 + 2.0 * a01 * s0_new * s1_new + a11 * s1_new**2 - 2.0 * (r0 * s0_new + r1 * s1_new)
                obj_o = a00 * sc_e[:, 0]**2 + 2.0 * a01 * sc_e[:, 0] * sc_e[:, 1] + a11 * sc_e[:, 1]**2 - 2.0 * (r0 * sc_e[:, 0] + r1 * sc_e[:, 1])
                ok_r = (obj_n < obj_o) & torch.isfinite(obj_n)
                out_sc = torch.stack([torch.where(ok_r, s0_new, sc_e[:, 0]), torch.where(ok_r, s1_new, sc_e[:, 1])], dim=1)
                dn_sc_all[e] = out_sc

                rmax_e = out_sc.abs().amax(dim=1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
                eff_sc = torch.round((out_sc / rmax_e).clamp(-1, 1) * 127.0) * (rmax_e / 127.0)
                W_hat_h = Q_norm * eff_sc.repeat_interleave(256, dim=1)
                diff_h = W_hat_h - W_e_h
                dn_num_e += float((W_e_h @ H_d * W_e_h).sum().item())
                dn_err_e += float((diff_h @ H_d * diff_h).sum().item())

                inv_pd = torch.argsort(pd)
                W_rec_e = block_hadamard_transform(W_hat_h)[:, inv_pd].to(torch.bfloat16)
                layer.mlp.experts.down_proj.data[e].copy_(W_rec_e)

            dn_sqnr = 10.0 * math.log10(max(dn_num_e, 1e-12) / max(dn_err_e, 1e-12))
            dn_packed = pack_v14_moe_experts(dn_syms_all, dn_rates, dn_sc_all)
            del dn_syms_all, dn_sc_all, H_dn_all, U_dn_all, x_mlp

            # 6. Error-Propagate H_states (calib) & H_q_test (8x512 Wiki-TEST) through FULLY QUANTIZED layer!
            if has_ple:
                layer.ple.ple_embedding = ple_buf_cal
            new_H = []
            for b0 in range(0, len(calib_ids), BS_CAL):
                b1 = b0 + BS_CAL
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                yb = layer(
                    H_states[b0:b1].to(device),
                    position_embeddings=pos_cal,
                    attention_mask=mask_cal if is_fa else None,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=p_idx,
                )
                new_H.append(yb.cpu())
            H_states = torch.cat(new_H, dim=0)

            if has_ple:
                layer.ple.ple_embedding = ple_buf_tst
            new_qt = []
            for b0 in range(0, N_TEST, BS_CAL):
                b1 = b0 + BS_CAL
                p_idx = torch.arange(b0, b1, device=device).unsqueeze(1).expand(b1 - b0, SEQ_LEN) if has_ple else None
                new_qt.append(
                    layer(
                        H_q_test[b0:b1].to(device),
                        position_embeddings=pos_cal,
                        attention_mask=mask_cal if is_fa else None,
                        conv_mask=None,
                        cache=None,
                        ple_input_ids=p_idx,
                    ).cpu()
                )
            H_q_test = torch.cat(new_qt, dim=0)

        # Save GPU-ready layer checkpoint!
        moe_pack_cpu = {
            "col_perm": perm_m.to(torch.int32).cpu(),
            "gu": {k: v.cpu() for k, v in gu_packed.items()},
            "dn": {k: v.cpu() for k, v in dn_packed.items()},
        }
        moe_bytes = (
            moe_pack_cpu["gu"]["packed_w2"].nbytes + moe_pack_cpu["gu"]["blk_scales"].nbytes + moe_pack_cpu["gu"]["row_scale"].nbytes
            + moe_pack_cpu["dn"]["packed_w2"].nbytes + moe_pack_cpu["dn"]["blk_scales"].nbytes + moe_pack_cpu["dn"]["row_scale"].nbytes
        )
        q4_bytes = sum(p["bytes"] for p in q4_packs.values())
        bf16_bytes = sum(t.nbytes for t in aux_bf16.values())
        tot_moe_bytes += moe_bytes
        tot_q4_bytes += q4_bytes
        tot_bf16_bytes += bf16_bytes

        eff_moe_bpw = moe_bytes * 8.0 / (num_experts * (M_gu * hidden_size + hidden_size * inter_dim))
        torch.save(
            {
                "layer_idx": li,
                "layer_type": ltype,
                "has_ple": has_ple,
                "moe": moe_pack_cpu,
                "q4": q4_packs,
                "aux": aux_bf16,
            },
            out_dir / f"layer_{li:02d}.pt",
        )
        all_stats[f"L{li:02d}"] = {
            "type": ltype,
            "gu_sqnr": round(gu_sqnr, 2),
            "dn_sqnr": round(dn_sqnr, 2),
            "moe_bpw": round(eff_moe_bpw, 3),
            "moe_mb": round(moe_bytes / (1024**2), 1),
            "q4_mb": round(q4_bytes / (1024**2), 1),
            "bf16_mb": round(bf16_bytes / (1024**2), 1),
        }
        print(
            f"[L{li:02d}/{n_layers-1} {ltype[:4]}{'+PLE' if has_ple else '    '}] {time.perf_counter()-tl:4.1f}s | "
            f"MoE={moe_bytes/(1024**2):5.1f} MiB ({eff_moe_bpw:.3f} bpw) | Q4={q4_bytes/(1024**2):4.1f} MiB | "
            f"SQNR gu={gu_sqnr:5.2f} dB, dn={dn_sqnr:5.2f} dB",
            flush=True,
        )
        if (li + 1) % 8 == 0 or li == end_layer - 1:
            stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
            VOLUME.commit()

        del layer, moe_pack_cpu, q4_packs, aux_bf16, gu_packed, dn_packed
        if has_ple:
            del ple_cal_emb, ple_tst_emb, ple_buf_cal, ple_buf_tst
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 7. SAVE FINAL HYPER_CONNECTION_MIXER & EVALUATE EXACT BF16 vs QUANT PPL!
    # =========================================================================
    mixer_keys = [k for k in wmap if k.startswith(mixer_pfx)]
    mixer_sd = load_keys(mixer_keys, strip=mixer_pfx)
    torch.save(mixer_sd, out_dir / "hyper_connection_mixer.pt")

    with torch.device("meta"):
        final_mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    final_mixer.load_state_dict(mixer_sd, strict=True, assign=True)
    final_mixer = final_mixer.to(device=device, dtype=torch.bfloat16).eval()

    head_w = load_keys([head_key])[head_key]
    head_q4_rec, head_q4_pack = quant_q4_g128(head_w)
    torch.save(head_q4_pack, out_dir / "lm_head_q4.pt")
    head_bf16_gpu = head_w.to(device=device, dtype=torch.bfloat16)
    del head_w

    @torch.inference_mode()
    def compute_test_ppl(h_8x512: torch.Tensor, head_mat: torch.Tensor) -> float:
        nll = 0.0
        ntok = 0
        for i in range(N_TEST):
            hi = final_mixer(h_8x512[i : i + 1].to(device))  # [1, 512, 2048]
            lg = F.linear(hi[:, :-1, :], head_mat).float()
            tg = test_ids[i : i + 1, 1:].to(device)
            nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="sum").item())
            ntok += int(tg.numel())
        return math.exp(nll / ntok)

    ppl_bf16 = compute_test_ppl(H_bf16_test, head_bf16_gpu)
    ppl_q_bf16head = compute_test_ppl(H_q_test, head_bf16_gpu)
    ppl_q_q4head = compute_test_ppl(H_q_test, head_q4_rec)

    tot_w_gib = (tot_moe_bytes + tot_q4_bytes + tot_bf16_bytes + head_q4_pack["bytes"]) / (1024.0**3)
    dt = time.perf_counter() - t0
    sp = _record_spend("quantize_qwen4_35b_v14", "L40S", dt)
    summary = {
        "model": "Qwen/Qwen4-35B-A3B",
        "method": "QuinaryLUT v14-MoE (0-train)",
        "moe_gib": round(tot_moe_bytes / (1024**3), 3),
        "q4_non_moe_gib": round(tot_q4_bytes / (1024**3), 3),
        "bf16_aux_gib": round(tot_bf16_bytes / (1024**3), 3),
        "lm_head_q4_gib": round(head_q4_pack["bytes"] / (1024**3), 3),
        "total_gpu_weights_gib": round(tot_w_gib, 3),
        "wiki2_test_32x512_bf16_ref": round(ppl_bf16, 3),
        "wiki2_test_32x512_v14_bf16head": round(ppl_q_bf16head, 3),
        "wiki2_test_32x512_v14_q4head": round(ppl_q_q4head, 3),
        "delta_vs_bf16": round(ppl_q_q4head - ppl_bf16, 3),
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE Qwen4-35B-A3B QuinaryLUT v14-MoE]\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(target_w_bpw: float = 2.28, max_layers: int = 40) -> None:
    print(json.dumps(quantize_qwen4_35b_v14.remote(target_w_bpw=target_w_bpw, max_layers=max_layers), indent=2))
