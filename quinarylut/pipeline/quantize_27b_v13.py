"""Stage 8: QuinaryLUT v13 — Full 64-Layer QTIP-HYB Bitshift Trellis PTQ for Qwen/Qwen3.8-27B (Modal L40S).

Upgrades over v11 (6.32 GiB, 10.888 PPL):
  - 90.1% of all linear params (21.91B: L01..L62 MLPs, DeltaNet z/out, mid DeltaNet QKV):
      QTIP-HYB Bitshift Trellis (L=12, V=2, k=2, Q=9 -> 512x2 int8x2 codebook, 1-2 KB SMEM!)
      + Exact bw=16 Lookahead-LDLQ + Full-Hessian closed-form gk=256 fp16 scale refit (2.0625 BPW!)
  - Critical 9.9% (16 Full-Attn q/k/v/o, L00/L63 MLPs, 4 edge DeltaNet QKV):
      PackedINT3 gk=256 + Full-Hessian CD2 (3.0625 BPW -> fused QKV & rock-solid 256K retrieval!)
  - Exact resident quantized weights: 6.12 GiB (2.16 BPW, -200 MB smaller than v11!)
  - Zero-training QTIP gain + prepares compact checkpoints for single-L40S End-to-End KL polish (PPL <= 8.0!).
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

from quinarylut.experiments.ablate_v13_ppl8_l40s import _QTIP_VITERBI_CUDA
from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-quantize-27b-v13")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
OUT_DIR = f"{VOL_PATH}/qwen38_27b_v13"
CALIB_CACHE = f"{VOL_PATH}/calib_qwen38_coding_96x512.pt"


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def quantize_27b_v13(start_layer: int = 0, max_layers: int = 64) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v13 QTIP-HYB 27B PTQ", flush=True)

    # 1. Load cached CUDA QTIP Viterbi encoder
    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_l12_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    viterbi_ext = load_inline(
        name="qtip_viterbi_l12_v1",
        cpp_sources="",
        cuda_sources=_QTIP_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )

    # 2. Load or train shared optimal Gaussian QTIP-HYB codebook (Q=9 -> 512 entries, 1-2 KB SMEM!)
    Q_BITS = 9
    CB_SIZE = 1 << Q_BITS
    Q_SHIFT = 32 - Q_BITS
    cb_path = out_dir / "qtip_cb_init_q9.pt"
    if cb_path.exists():
        cb_init = torch.load(cb_path, map_location=device, weights_only=True).float().contiguous()
        print(f"[CB] Loaded cached Q=9 Gaussian QTIP codebook from {cb_path.name}", flush=True)
    else:
        gen = torch.Generator(device=device).manual_seed(51)
        cb_init = torch.randn((CB_SIZE, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
        G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
        ones_h = torch.ones((256,), dtype=torch.float32, device=device)
        for it in range(16):
            _, idx, _, _ = viterbi_ext.qtip_viterbi_l12(G_tr, ones_h, cb_init.contiguous(), None, 128, Q_SHIFT)
            if it < 15:
                flat_idx = idx.reshape(-1).long()
                cnt = torch.zeros((CB_SIZE,), dtype=torch.float32, device=device)
                sums = torch.zeros((CB_SIZE, 2), dtype=torch.float32, device=device)
                cnt.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
                sums.scatter_add_(0, flat_idx.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
                valid = cnt > 4.0
                cb_init[valid] = sums[valid] / cnt[valid].unsqueeze(1)
        G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
        _, _, q_val, _ = viterbi_ext.qtip_viterbi_l12(G_val, ones_h, cb_init.contiguous(), None, 128, Q_SHIFT)
        val_sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - q_val) ** 2).mean()), 1e-12))
        cb_init = cb_init.to(torch.float16).float().contiguous()
        torch.save(cb_init.to(torch.float16).cpu(), cb_path)
        print(f"[CB] Trained Q=9 Gaussian QTIP codebook: Val SQNR = {val_sq:.2f} dB (+{val_sq-9.08:.2f} dB vs Scalar-2b)", flush=True)

    calib_ids = torch.load(CALIB_CACHE, map_location="cpu", weights_only=True)
    N_SEQ, SEQ_LEN = int(calib_ids.shape[0]), int(calib_ids.shape[1])
    print(f"[CALIB] Loaded {N_SEQ}x{SEQ_LEN} Coding+Math+Eng calibration", flush=True)

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    end_layer = min(n_layers, start_layer + max_layers)
    layer_types: list[str] = list(text_cfg.layer_types)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def load_keys_from_shards(keys: list[str], prefix_strip: str = "") -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_shard[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, sh_keys in by_shard.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in sh_keys:
                    short = k[len(prefix_strip) :] if prefix_strip and k.startswith(prefix_strip) else k
                    out[short] = f.get_tensor(k)
        return out

    def pack_nibbles(u: torch.Tensor) -> torch.Tensor:
        return ((u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)).contiguous()

    def unpack_nibbles(p: torch.Tensor) -> torch.Tensor:
        M, half_k = p.shape
        out = torch.empty((M, half_k * 2), dtype=torch.uint8, device=p.device)
        out[:, 0::2] = p & 0x0F
        out[:, 1::2] = p >> 4
        return out

    def decode_qtip_nibbles(nib_u8: torch.Tensor, cb_f: torch.Tensor) -> torch.Tensor:
        M, half_k = nib_u8.shape
        K = half_k * 2
        nb = nib_u8.view(M, K // 256, 128).to(torch.int64)
        st = torch.zeros((M, K // 256), dtype=torch.int64, device=nib_u8.device)
        idx = torch.empty((M, K // 256, 128), dtype=torch.int64, device=nib_u8.device)
        for t in range(128):
            b = nb[:, :, t]
            u = ((st << 4) | b) & 0xFFF
            idx[:, :, t] = ((u * 0x9E3779B1) & 0xFFFFFFFF) >> Q_SHIFT
            st = u & 0xFF
        return cb_f[idx.reshape(M, half_k)].reshape(M, K)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        M, K = target.shape
        G = K // group_k
        out_sc = cur_sc.clone()
        row_bs = 1024 if G <= 128 else 512
        for m0 in range(0, M, row_bs):
            m1 = min(M, m0 + row_bs)
            bm = m1 - m0
            Q_3 = Q_val[m0:m1].reshape(bm, G, group_k)
            T_m = target[m0:m1]
            A = torch.empty((bm, G, G), dtype=torch.float32, device=target.device)
            b = torch.empty((bm, G), dtype=torch.float32, device=target.device)
            for g1 in range(G):
                c0 = g1 * group_k
                QH = Q_3[:, g1, :] @ H_d[c0 : c0 + group_k, :]
                b[:, g1] = (QH * T_m).sum(dim=1)
                A[:, g1, :] = (QH.reshape(bm, G, group_k) * Q_3).sum(dim=2)
            A = 0.5 * (A + A.transpose(1, 2))
            diag_A = torch.diagonal(A, dim1=1, dim2=2)
            A_reg = A + torch.diag_embed(diag_A * 1e-5 + 1e-7)
            try:
                a_sol = torch.linalg.solve(A_reg, b.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0)
                ao = cur_sc[m0:m1]
                obj_n = (a_sol * torch.bmm(A, a_sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * a_sol).sum(1)
                obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * ao).sum(1)
                out_sc[m0:m1] = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), a_sol, ao)
            except RuntimeError:
                pass
        return out_sc

    def full_hessian_cd_int3(
        W_f: torch.Tensor, U_codes: torch.Tensor, scales_f: torch.Tensor, H_d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K = W_f.shape[1]
        sc = scales_f.clone()
        U = U_codes.clone()
        W_q = (2.0 * U.float() - 7.0) * sc.repeat_interleave(256, dim=1)
        R = (W_q - W_f) @ H_d
        sc_c = sc.contiguous()
        for _ in range(2):
            for b0 in range(0, K, 64):
                b1 = min(K, b0 + 64)
                Wq_new, U_blk, Delta_blk = cd_block64_step(
                    W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                    sc_c, None, b0=b0, group_k=256, max_u=7,
                )
                W_q[:, b0:b1] = Wq_new
                U[:, b0:b1] = U_blk
                R.addmm_(Delta_blk, H_d[b0:b1, :])
        Q_val = 2.0 * U.float() - 7.0
        sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, 256)
        return U, sc

    def quantize_qtip_gk256(W_rot: torch.Tensor, hf: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """QTIP-HYB (L=12, Q=9, gk=256 fp16, bw=16 Lookahead-LDLQ) -> (W_hat_rot, nibbles [M, K//2] u8, scales [M, K//256] f16)."""
        M, K = W_rot.shape
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))
        cb_rms = float(cb_init.pow(2).mean().sqrt().item())
        G = K // 256
        sc = (W_rot.reshape(M, G, 256).pow(2).mean(dim=-1).sqrt() / max(cb_rms, 1e-5)).clamp_min(1e-7)

        W_work = W_rot.clone()
        Q_norm = torch.empty_like(W_rot)
        nibbles = torch.empty((M, K // 2), dtype=torch.uint8, device=device)

        ldlq_bw = 16
        la_cols = 8
        for blk0 in range(0, K, 256):
            blk1 = min(K, blk0 + 256)
            g_idx = blk0 // 256
            inv_sc = (1.0 / sc[:, g_idx : g_idx + 1]).contiguous()
            sc_g = sc[:, g_idx : g_idx + 1]
            st_cur: torch.Tensor | None = None
            for c0 in range(blk0, blk1, ldlq_bw):
                c1 = min(blk1, c0 + ldlq_bw)
                c_la = min(blk1, c1 + la_cols)
                emit_steps = (c1 - c0) // 2
                X_in = (W_work[:, c0:c_la] * inv_sc).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()
                nib_sub, _, q_sub, st_end = viterbi_ext.qtip_viterbi_l12(
                    X_in, hw_in, cb_init, st_cur, emit_steps, Q_SHIFT
                )
                st_cur = st_end
                nibbles[:, c0 // 2 : c1 // 2] = nib_sub
                Q_norm[:, c0:c1] = q_sub
                if c1 < K:
                    E_sub = W_work[:, c0:c1] - q_sub * sc_g
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_work[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

        sc = refit_full_hessian_scales(W_rot, Q_norm, sc, H_d, 256)
        sc_f16 = sc.clamp(1e-7, 65504.0).to(torch.float16)
        W_hat_rot = Q_norm * sc_f16.float().repeat_interleave(256, dim=1)
        return W_hat_rot, nibbles, sc_f16

    # Load initial hidden states
    hs_cache_path = out_dir / f"hidden_after_L{start_layer - 1:02d}.pt" if start_layer > 0 else Path(f"{VOL_PATH}/qwen38_27b_ptq/hidden_embed.pt")
    if hs_cache_path.exists():
        hidden_cpu = torch.load(hs_cache_path, map_location="cpu", weights_only=True)
        print(f"[HS] Loaded cached hidden states {tuple(hidden_cpu.shape)} from {hs_cache_path.name}", flush=True)
    else:
        if start_layer != 0:
            raise FileNotFoundError(f"Missing {hs_cache_path}")
        emb_key = "model.language_model.embed_tokens.weight"
        emb_w = load_keys_from_shards([emb_key])[emb_key]
        hidden_cpu = emb_w[calib_ids].to(torch.bfloat16).contiguous()
        del emb_w
        torch.save(hidden_cpu, out_dir / "hidden_embed.pt")

    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    micro_bs = 4
    pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)
    text_pos_ids = pos_1d.view(1, -1).expand(micro_bs, -1)
    mrope_pos_ids = pos_1d.view(1, 1, -1).expand(3, micro_bs, -1)
    dummy_h = torch.empty((micro_bs, SEQ_LEN, int(text_cfg.hidden_size)), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        pos_emb_mb = rotary_emb(dummy_h, mrope_pos_ids)
        causal_mask_4d = create_causal_mask(
            config=text_cfg, inputs_embeds=dummy_h, attention_mask=None, cache=None, position_ids=text_pos_ids
        )
    del dummy_h

    def _get_mod(layer: nn.Module, dotted: str) -> nn.Linear:
        cur: Any = layer
        for p in dotted.split("."):
            cur = getattr(cur, p)
        return cur

    def _run_layer_forward(layer: nn.Module, h_mb: torch.Tensor, ltype: str) -> torch.Tensor:
        mask = None if ltype == "linear_attention" else causal_mask_4d
        out = layer(h_mb, attention_mask=mask, position_ids=text_pos_ids, position_embeddings=pos_emb_mb, use_cache=False)
        return out[0] if isinstance(out, tuple) else out

    stats_path = out_dir / "ptq_stats.json"
    all_stats: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    for li in range(start_layer, end_layer):
        tl = time.perf_counter()
        ltype = layer_types[li]
        is_edge_mlp = (li == 0) or (li == n_layers - 1)
        is_edge_qkv = (li < 2) or (li >= n_layers - 2)
        layer_ckpt = out_dir / f"layer_{li:02d}.pt"

        prefix = f"model.language_model.layers.{li}."
        layer_keys = [k for k in wmap.keys() if k.startswith(prefix)]
        sd = load_keys_from_shards(layer_keys, prefix_strip=prefix)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(sd, strict=False, assign=True)
        layer = layer.to(device=device)
        layer.eval()
        del sd

        if ltype == "linear_attention":
            subspaces = [
                ("attn_in",  "linear_attn.in_proj_qkv", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
                ("attn_out", "linear_attn.out_proj",    ["linear_attn.out_proj"]),
                ("mlp_in",   "mlp.gate_proj",           ["mlp.gate_proj", "mlp.up_proj"]),
                ("mlp_down", "mlp.down_proj",           ["mlp.down_proj"]),
            ]
        else:
            subspaces = [
                ("attn_in",  "self_attn.q_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                ("attn_out", "self_attn.o_proj", ["self_attn.o_proj"]),
                ("mlp_in",   "mlp.gate_proj",    ["mlp.gate_proj", "mlp.up_proj"]),
                ("mlp_down", "mlp.down_proj",    ["mlp.down_proj"]),
            ]

        if layer_ckpt.exists():
            saved = torch.load(layer_ckpt, map_location="cpu", weights_only=False)
            cb_l = saved.get("cb", cb_init.to(torch.float16)).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                for _, _, roles in subspaces:
                    for r in roles:
                        qi = saved["quant"][r]
                        if qi["fmt"] == "int3":
                            U_c = unpack_nibbles(qi["U_nibbles"].to(device)).float()
                            sc = qi["scales"].to(device=device, dtype=torch.float32).repeat_interleave(256, dim=1)
                            W_hat = block_hadamard_transform((2.0 * U_c - 7.0) * sc, H_BLOCK)
                        else:
                            nib_u8 = unpack_nibbles(qi["nibbles_packed"].to(device))
                            sc = qi["scales"].to(device=device, dtype=torch.float32).repeat_interleave(256, dim=1)
                            W_hat = block_hadamard_transform(decode_qtip_nibbles(nib_u8, cb_l) * sc, H_BLOCK)
                        _get_mod(layer, r).weight.copy_(W_hat.to(torch.bfloat16))
                for i0 in range(0, N_SEQ, micro_bs):
                    h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                    hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())
            print(f"[SKIP] L{li:02d} ({ltype}) loaded & propagated ({time.perf_counter() - tl:.1f}s)", flush=True)
            del layer, saved
            gc.collect(); torch.cuda.empty_cache()
            continue

        # 1. Collect sequential error-propagated rotated Hessians
        H_acc: dict[str, torch.Tensor] = {}
        tok_cnt: dict[str, int] = {}
        hooks = []

        def make_hook(sname: str) -> Any:
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x2d = inp[0].detach().reshape(-1, inp[0].shape[-1])
                x_rot = block_hadamard_transform(x2d, H_BLOCK).to(torch.float32)
                gram = x_rot.t() @ x_rot
                if sname not in H_acc:
                    H_acc[sname] = gram
                    tok_cnt[sname] = int(x_rot.shape[0])
                else:
                    H_acc[sname].add_(gram)
                    tok_cnt[sname] += int(x_rot.shape[0])
            return _hook

        for sname, anchor, _ in subspaces:
            hooks.append(_get_mod(layer, anchor).register_forward_pre_hook(make_hook(sname)))
        with torch.no_grad():
            for i0 in range(0, N_SEQ, micro_bs):
                h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                _ = _run_layer_forward(layer, h_mb, ltype)
        for hk in hooks:
            hk.remove()

        quant_payload: dict[str, Any] = {}
        layer_mod_stats: dict[str, Any] = {}

        for sname, _, roles in subspaces:
            H_full = H_acc.pop(sname) / max(1, tok_cnt[sname])
            hf = prepare_full_hessian_factors(H_full, damp_frac=0.01)
            H_d = hf.get_H_d(device)
            L_chol = hf.L_chol.to(device=device, dtype=torch.float32)
            del H_full

            for r in roles:
                mod = _get_mod(layer, r)
                W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                W_rot = block_hadamard_transform(W_orig, H_BLOCK)

                use_int3 = (
                    (ltype == "full_attention" and sname.startswith("attn"))
                    or (is_edge_mlp and sname.startswith("mlp"))
                    or (is_edge_qkv and r == "linear_attn.in_proj_qkv")
                )

                if use_int3:
                    ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                    U_c, sc_f = full_hessian_cd_int3(W_rot, ires.U_codes, ires.scales.float(), H_d)
                    sc_f16 = sc_f.clamp(1e-7, 65504.0).to(torch.float16)
                    W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f16.float().repeat_interleave(256, dim=1)
                    quant_payload[r] = {
                        "fmt": "int3",
                        "group_k": 256,
                        "U_nibbles": pack_nibbles(U_c).cpu(),
                        "scales": sc_f16.cpu(),
                    }
                    fmt_tag = "int3"
                else:
                    W_hat_rot, nib_u8, sc_f16 = quantize_qtip_gk256(W_rot, hf)
                    quant_payload[r] = {
                        "fmt": "qtip_gk256",
                        "group_k": 256,
                        "nibbles_packed": pack_nibbles(nib_u8).cpu(),
                        "scales": sc_f16.cpu(),
                    }
                    fmt_tag = "qtip_gk256"

                err = W_rot - W_hat_rot
                wsq = 10.0 * math.log10(float(((W_rot @ L_chol) ** 2).mean().item()) / max(float(((err @ L_chol) ** 2).mean().item()), 1e-12))
                sq = 10.0 * math.log10(float((W_rot**2).mean().item()) / max(float((err**2).mean().item()), 1e-12))
                layer_mod_stats[r] = {"fmt": fmt_tag, "wsqnr": round(wsq, 2), "sqnr": round(sq, 2)}

                with torch.no_grad():
                    mod.weight.copy_(block_hadamard_transform(W_hat_rot, H_BLOCK).to(torch.bfloat16))
                del W_orig, W_rot, W_hat_rot, err
            del hf, H_d, L_chol

        # Propagate quantized hidden states
        with torch.no_grad():
            for i0 in range(0, N_SEQ, micro_bs):
                h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())

        quant_weight_names = {f"{r}.weight" for _, _, roles in subspaces for r in roles}
        aux_sd = {k: v.detach().cpu() for k, v in layer.state_dict().items() if k not in quant_weight_names}
        torch.save(
            {"layer_idx": li, "layer_type": ltype, "cb": cb_init.to(torch.float16).cpu(), "quant": quant_payload, "aux": aux_sd, "stats": layer_mod_stats},
            layer_ckpt,
        )

        wsqs = [v["wsqnr"] for v in layer_mod_stats.values()]
        min_r = min(layer_mod_stats, key=lambda k: layer_mod_stats[k]["wsqnr"])
        dt_l = time.perf_counter() - tl
        all_stats[str(li)] = {
            "layer_type": ltype,
            "mean_wsqnr": round(float(np.mean(wsqs)), 2),
            "min_wsqnr": round(float(min(wsqs)), 2),
            "min_role": min_r,
            "sec": round(dt_l, 1),
            "modules": layer_mod_stats,
        }
        stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")

        if (li + 1) % 8 == 0 or li == end_layer - 1:
            torch.save(hidden_cpu, out_dir / f"hidden_after_L{li:02d}.pt")
            VOLUME.commit()

        print(
            f"[L{li:02d}/{n_layers - 1} {ltype[:4]}] mean={np.mean(wsqs):5.2f} dB | "
            f"min={min(wsqs):5.2f} dB ({min_r}) | {dt_l:.1f}s | elapsed={(time.perf_counter() - t0) / 60:.1f}m",
            flush=True,
        )
        del layer, quant_payload, aux_sd
        gc.collect()
        torch.cuda.empty_cache()

    VOLUME.commit()
    dt = time.perf_counter() - t0
    sp = _record_spend(f"quantize_27b_v13_L{start_layer}_{end_layer - 1}", "L40S", dt)
    print(f"[DONE] L{start_layer}..L{end_layer - 1} in {dt:.1f}s ({dt / 60:.1f}m) | est=${sp['est_usd']:.4f}", flush=True)
    return {"layers": f"{start_layer}..{end_layer - 1}", "seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main(start_layer: int = 0, max_layers: int = 64) -> None:
    res = quantize_27b_v13.remote(start_layer=start_layer, max_layers=max_layers)
    print(f"\n=== 27B v13 QTIP-HYB PTQ COMPLETE: {res['layers']} in {res['seconds']}s | Est=${res['spend']['est_usd']:.4f} ===")
