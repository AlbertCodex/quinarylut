"""Stage 7B: Full-Hessian CD4 + SymINT2 (gk=64 u8) + PackedINT3 (gk=256) PTQ for Qwen/Qwen3.8-27B (v11).

Recipe (100% Zero-Huffman, Zero-LUT, R=0, Sequential Error-Propagated, ~6.30 GiB weights -> fits RTX 4060 8 GB + 256K ShadowKV!):
  - 16 Full-Attention layers (q, k, v, o): PackedINT3 (gk=256, FullH-CD2) -> 24-28 dB for rock-solid 256K retrieval!
  - 2 Edge MLPs (L00, L63) + Edge DeltaNet QKV (L00..L05, L58..L63): PackedINT3 (gk=256, FullH-CD2)
  - 62 Bulk MLPs (L01..L62) + Mid DeltaNet QKV + All DeltaNet z/out: SymINT2 (gk=64, u8 0..255 double-quant, FullH-CD4) -> ~15.5-17.5 dB!

Saves compact 4-bit nibble-packed resumable checkpoints to /vol/qwen38_27b_v11/layer_XX.pt (2x faster I/O!).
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-quantize-27b-v11")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
OUT_DIR = f"{VOL_PATH}/qwen38_27b_v11"
CALIB_CACHE = f"{VOL_PATH}/calib_qwen38_coding_96x512.pt"


def _quantize_27b_v11_body(
    start_layer: int = 0,
    max_layers: int = 64,
    cd_rounds_int2: int = 2,
    cd_sweeps_per_round: int = 2,
    gpu_tag: str = "L4",
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    def quant_double_u8_pos(sc_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unsigned 8-bit double quantization (0..255, 2x precision!) matching v11 CUDA kernel bit-for-bit."""
        sc_pos = sc_f.clamp(min=0.0)
        row_max = sc_pos.amax(dim=-1, keepdim=True).clamp_min(1e-7)  # [M, 1]
        q_u8 = torch.round(sc_pos / row_max * 255.0).clamp(0.0, 255.0).to(torch.uint8)
        row_sc_f16 = (row_max[:, 0] / 255.0).to(torch.float16)
        sc_dq = q_u8.float() * row_sc_f16.float().unsqueeze(1)
        return sc_dq, q_u8, row_sc_f16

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

    def full_hessian_cd_sym(
        W_f: torch.Tensor, U_codes: torch.Tensor, scales_f: torch.Tensor, H_d: torch.Tensor,
        group_k: int, n_bits: int, n_rounds: int, sweeps_per_round: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = W_f.shape
        max_u = (1 << n_bits) - 1
        sc = scales_f.clone()
        U = U_codes.clone()
        W_q = (2.0 * U.float() - float(max_u)) * sc.repeat_interleave(group_k, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(n_rounds):
            sc_c = sc.contiguous()
            for _ in range(sweeps_per_round):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=group_k, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - float(max_u)
            sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, group_k)
            W_q = Q_val * sc.repeat_interleave(group_k, dim=1)
            R = (W_q - W_f) @ H_d
        return U, sc

    def pack_nibbles(u: torch.Tensor) -> torch.Tensor:
        return ((u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)).contiguous()

    def unpack_nibbles(p: torch.Tensor) -> torch.Tensor:
        M, half_k = p.shape
        out = torch.empty((M, half_k * 2), dtype=torch.uint8, device=p.device)
        out[:, 0::2] = p & 0x0F
        out[:, 1::2] = p >> 4
        return out

    # Step 1: Load or compute initial hidden states
    hs_cache_path = out_dir / f"hidden_after_L{start_layer - 1:02d}.pt" if start_layer > 0 else Path(f"{VOL_PATH}/qwen38_27b_ptq/hidden_embed.pt")
    if hs_cache_path.exists():
        hidden_cpu = torch.load(hs_cache_path, map_location="cpu", weights_only=True)
        print(f"[HS] Loaded cached hidden states {tuple(hidden_cpu.shape)} from {hs_cache_path.name}", flush=True)
    else:
        if start_layer != 0:
            raise FileNotFoundError(f"Missing {hs_cache_path} to resume from layer {start_layer}")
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
        is_edge_qkv = (li < 6) or (li >= n_layers - 6)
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
            with torch.no_grad():
                for _, _, roles in subspaces:
                    for r in roles:
                        qi = saved["quant"][r]
                        U_c = unpack_nibbles(qi["U_nibbles"].to(device)).float()
                        if qi["fmt"] == "int3":
                            sc = qi["scales"].to(device=device, dtype=torch.float32).repeat_interleave(256, dim=1)
                            W_hat = block_hadamard_transform((2.0 * U_c - 7.0) * sc, H_BLOCK)
                        else:
                            sc_dq = qi["scales_u8"].to(device=device, dtype=torch.float32) * qi["row_scale"].to(device=device, dtype=torch.float32).unsqueeze(1)
                            W_hat = block_hadamard_transform((2.0 * U_c - 3.0) * sc_dq.repeat_interleave(64, dim=1), H_BLOCK)
                        _get_mod(layer, r).weight.copy_(W_hat.to(torch.bfloat16))
                for i0 in range(0, N_SEQ, micro_bs):
                    h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                    hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())
            print(f"[SKIP] L{li:02d} ({ltype}) loaded & propagated ({time.perf_counter() - tl:.1f}s)", flush=True)
            del layer, saved
            gc.collect(); torch.cuda.empty_cache()
            continue

        # 1. Collect exact sequential error-propagated rotated Hessians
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

        # 2. Quantize every projection with Full-H CD4 (R=0 Zero-LUT!)
        quant_payload: dict[str, Any] = {}
        layer_mod_stats: dict[str, Any] = {}

        for sname, _, roles in subspaces:
            H_full = H_acc.pop(sname) / max(1, tok_cnt[sname])
            hf = prepare_full_hessian_factors(H_full, damp_frac=0.01)
            H_d = hf.get_H_d(device)
            L_chol = hf.L_chol.to(device=device, dtype=torch.float32)
            del H_full
            torch.cuda.empty_cache()

            for r in roles:
                mod = _get_mod(layer, r)
                W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                W_rot = block_hadamard_transform(W_orig, H_BLOCK)

                is_full_attn = (ltype == "full_attention") and sname.startswith("attn")
                is_edge_delta_qkv = (r == "linear_attn.in_proj_qkv") and is_edge_qkv
                use_int3 = is_full_attn or is_edge_delta_qkv or (sname.startswith("mlp") and is_edge_mlp)

                if use_int3:
                    ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                    U_c, sc_f = full_hessian_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 256, 3, 1, 2)
                    sc_f16 = sc_f.clamp(0.0, 65504.0).to(torch.float16)
                    W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f16.float().repeat_interleave(256, dim=1)
                    quant_payload[r] = {
                        "fmt": "int3",
                        "U_nibbles": pack_nibbles(U_c).cpu(),
                        "scales": sc_f16.cpu(),
                        "group_k": 256,
                    }
                    fmt_tag = "int3"
                else:
                    ires = quantize_linear_int2(W_rot, hf, group_k=64, rank=0, n_iters=1)
                    U_c, sc_f = full_hessian_cd_sym(
                        W_rot, ires.U_codes, ires.scales.float(), H_d, 64, 2, cd_rounds_int2, cd_sweeps_per_round
                    )
                    sc_dq, sc_u8, row_sc_f16 = quant_double_u8_pos(sc_f)
                    W_hat_rot = (2.0 * U_c.float() - 3.0) * sc_dq.repeat_interleave(64, dim=1)
                    quant_payload[r] = {
                        "fmt": "int2_gk64",
                        "U_nibbles": pack_nibbles(U_c).cpu(),
                        "scales_u8": sc_u8.cpu(),
                        "row_scale": row_sc_f16.cpu(),
                        "group_k": 64,
                    }
                    fmt_tag = "int2_gk64"

                err = W_rot - W_hat_rot
                wL, eL = W_rot @ L_chol, err @ L_chol
                wsqnr = 10.0 * math.log10(max(float((wL * wL).mean().item()), 1e-12) / max(float((eL * eL).mean().item()), 1e-12))
                sqnr = 10.0 * math.log10(max(float((W_rot * W_rot).mean().item()), 1e-12) / max(float((err * err).mean().item()), 1e-12))
                layer_mod_stats[r] = {"fmt": fmt_tag, "wsqnr": round(wsqnr, 2), "sqnr": round(sqnr, 2)}

                W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                with torch.no_grad():
                    mod.weight.copy_(W_hat.to(torch.bfloat16))
                del W_orig, W_rot, W_hat_rot, W_hat, err, wL, eL

            del hf, H_d, L_chol
            torch.cuda.empty_cache()

        # 3. Propagate hidden_cpu through QUANTIZED layer `li`
        with torch.no_grad():
            for i0 in range(0, N_SEQ, micro_bs):
                h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())

        # 4. Save checkpoint + stats
        quant_weight_keys = {f"{r}.weight" for _, _, roles in subspaces for r in roles}
        aux_state = {k: v.detach().cpu() for k, v in layer.state_dict().items() if k not in quant_weight_keys}
        torch.save({"layer_idx": li, "layer_type": ltype, "quant": quant_payload, "aux": aux_state}, layer_ckpt)

        wsqnrs = [v["wsqnr"] for v in layer_mod_stats.values()]
        min_m = min(layer_mod_stats.items(), key=lambda kv: kv[1]["wsqnr"])
        all_stats[str(li)] = {
            "layer_type": ltype,
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": min_m[1]["wsqnr"],
            "min_role": min_m[0],
            "sec": round(time.perf_counter() - tl, 1),
            "modules": layer_mod_stats,
        }
        stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"[v11 L{li:02d}/{n_layers - 1:02d}] {ltype:16s} | mean_wSQNR={all_stats[str(li)]['mean_wsqnr']:5.2f} dB "
            f"(min={min_m[1]['wsqnr']:5.2f} {min_m[0]}) | peakVRAM={peak_gb:.2f} GB | {all_stats[str(li)]['sec']}s",
            flush=True,
        )
        del layer, quant_payload, aux_state
        gc.collect(); torch.cuda.empty_cache()

        if ((li + 1) % 8 == 0) or (li + 1 == end_layer):
            torch.save(hidden_cpu, out_dir / f"hidden_after_L{li:02d}.pt")
            VOLUME.commit()

    dt = time.perf_counter() - t0
    sp = _record_spend(f"quantize_qwen38_27b_v11_{gpu_tag.lower()}_L{start_layer}_{end_layer - 1}", gpu_tag, dt)
    print(f"[DONE v11 {gpu_tag}] L{start_layer:02d}..L{end_layer - 1:02d} in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"start_layer": start_layer, "end_layer": end_layer, "gpu": gpu_tag, "seconds": round(dt, 1), "spend": sp}


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def run_quantize_27b_v11(
    start_layer: int = 0,
    max_layers: int = 64,
    cd_rounds_int2: int = 2,
    cd_sweeps_per_round: int = 2,
) -> dict[str, Any]:
    return _quantize_27b_v11_body(start_layer, max_layers, cd_rounds_int2, cd_sweeps_per_round, gpu_tag="L4")


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=2.0,
    memory=16384,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def run_quantize_27b_v11_l40s(
    start_layer: int = 0,
    max_layers: int = 64,
    cd_rounds_int2: int = 2,
    cd_sweeps_per_round: int = 2,
) -> dict[str, Any]:
    return _quantize_27b_v11_body(start_layer, max_layers, cd_rounds_int2, cd_sweeps_per_round, gpu_tag="L40S")


@app.local_entrypoint()
def main(start_layer: int = 0, max_layers: int = 64, gpu: str = "L4") -> None:
    fn = run_quantize_27b_v11_l40s if gpu.upper() == "L40S" else run_quantize_27b_v11
    res = fn.remote(start_layer=start_layer, max_layers=max_layers)
    print(f"\n=== QWEN3.8-27B v11 PTQ COMPLETE [{res['gpu']}] (L{res['start_layer']:02d}..L{res['end_layer'] - 1:02d}) ===")
    print(f"  Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
