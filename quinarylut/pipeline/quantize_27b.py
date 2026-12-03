"""Stage 5B: Layer-Streaming Coding+Math+English Full-Hessian Hybrid PTQ for Qwen/Qwen3.8-27B on Modal L4.

Streams ONE transformer layer at a time (~6.5 GB peak VRAM -> runs on $0.80/hr L4!):
- Calibration: 96 x 512 tokens (36 Coding + 30 GSM8K-CoT train + 30 FineWeb-Edu, zero eval leakage)
- Sequential error-propagated Hessians (layer i+1 sees quantized layer i's outputs!)
- RTX 4060 Max-Quality Hybrid Recipe (~5.5 GB total 27B weights -> ~6.8 GB total VRAM on 8 GB RTX 4060):
    * 100% Attention & DeltaNet (7.24B) + Edge MLPs (L0, L1, L62, L63): PackedINT3 (3.0 BPW, gk=256, R=32)
    * Bulk MLPs (L2..L61): Shifted-Ternary4 (p0=0.78, gk=1024, R=32) + Auto-Promote worst (<10.0 dB) to PackedINT3
    * Exact Full-Hessian Closed-Form Scale Refit + CUDA Block-64 GPTQ on every layer!
- Saves resumable per-layer checkpoints to /vol/qwen38_27b_ptq/layer_XX.pt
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

app = modal.App("quinarylut-quantize-27b")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
OUT_DIR = f"{VOL_PATH}/qwen38_27b_ptq"
CALIB_CACHE = f"{VOL_PATH}/calib_qwen38_coding_96x512.pt"


def _build_or_load_calib(tokenizer: Any, seq_len: int = 512) -> Any:
    import torch
    from datasets import load_dataset

    p = Path(CALIB_CACHE)
    if p.exists():
        ids = torch.load(p, map_location="cpu", weights_only=True)
        print(f"[CALIB] Loaded cached coding+math+eng calibration {tuple(ids.shape)}", flush=True)
        return ids

    print("[CALIB] Building leak-free 96x512 Coding + Math/CoT + FineWeb-Edu calibration set...", flush=True)

    def pack_texts(texts: list[str], n_seqs: int) -> torch.Tensor:
        buf: list[int] = []
        seqs: list[list[int]] = []
        for t in texts:
            if not t or len(t) < 80:
                continue
            buf.extend(tokenizer(t, add_special_tokens=False).input_ids)
            while len(buf) >= seq_len and len(seqs) < n_seqs:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(seqs) >= n_seqs:
                break
        if len(seqs) < n_seqs:
            raise RuntimeError(f"Only got {len(seqs)}/{n_seqs} sequences")
        return torch.tensor(seqs, dtype=torch.long)

    # 1. 36 sequences of multi-language & Python coding instructions (Evol-Instruct-Code + Python-18k)
    code_texts: list[str] = []
    ds_evol = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
    for row in ds_evol:
        ins = str(row.get("instruction", "")).strip()
        out = str(row.get("output", "")).strip()
        code_texts.append(f"<|im_start|>user\n{ins}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>\n")
        if len(code_texts) >= 180:
            break
    ds_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    for row in ds_py:
        ins = str(row.get("instruction", "")).strip()
        out = str(row.get("output", "")).strip()
        code_texts.append(f"<|im_start|>user\n{ins}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>\n")
        if len(code_texts) >= 320:
            break
    code_ids = pack_texts(code_texts, 36)

    # 2. 30 sequences of GSM8K train CoT reasoning (strictly train split!)
    gsm_texts: list[str] = []
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    for row in ds_gsm:
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if "####" in a:
            rat, ans = a.rsplit("####", 1)
            body = f"<think>\n{rat.strip()}\n</think>\n\n#### {ans.strip()}"
        else:
            body = a
        gsm_texts.append(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{body}<|im_end|>\n")
        if len(gsm_texts) >= 260:
            break
    gsm_ids = pack_texts(gsm_texts, 30)

    # 3. 30 sequences of general technical English (FineWeb-Edu, zero overlap with WikiText-2 test!)
    fw_texts: list[str] = []
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for row in ds_fw:
        txt = str(row.get("text", "")).strip()
        if len(txt) >= 300:
            fw_texts.append(txt)
        if len(fw_texts) >= 120:
            break
    fw_ids = pack_texts(fw_texts, 30)

    all_ids = torch.cat([code_ids, gsm_ids, fw_ids], dim=0).contiguous()
    torch.save(all_ids, p)
    VOLUME.commit()
    print(f"[CALIB] Saved {tuple(all_ids.shape)} (36 code + 30 math/CoT + 30 FineWeb-Edu)", flush=True)
    return all_ids


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def run_quantize_27b(
    start_layer: int = 0,
    max_layers: int = 64,
    mlp_p0: float = 0.75,
    promote_wsqnr: float = 8.8,
    max_promotions: int = 14,
    rank: int = 32,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import (
        _index_to_level_value,
        dequantize_uv,
        prepare_full_hessian_factors,
        quantize_linear_layer,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    calib_ids = _build_or_load_calib(tokenizer, seq_len=512)
    N_SEQ, SEQ_LEN = int(calib_ids.shape[0]), int(calib_ids.shape[1])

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

    # Step 1: Compute or load initial hidden states entering `start_layer`
    hs_cache_path = out_dir / f"hidden_after_L{start_layer - 1:02d}.pt" if start_layer > 0 else out_dir / "hidden_embed.pt"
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
        torch.save(hidden_cpu, hs_cache_path)
        print(f"[HS] Embedded {tuple(hidden_cpu.shape)} ({hidden_cpu.nbytes / 1e6:.1f} MB)", flush=True)

    # Precompute MRoPE rotary embeddings & causal mask for microbatch forward (bs=4)
    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    micro_bs = 4
    pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)
    text_pos_ids = pos_1d.view(1, -1).expand(micro_bs, -1)
    mrope_pos_ids = pos_1d.view(1, 1, -1).expand(3, micro_bs, -1)
    dummy_h = torch.empty((micro_bs, SEQ_LEN, int(text_cfg.hidden_size)), dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        pos_emb_mb = rotary_emb(dummy_h, mrope_pos_ids)
        causal_mask_4d = create_causal_mask(
            config=text_cfg,
            inputs_embeds=dummy_h,
            attention_mask=None,
            cache=None,
            position_ids=text_pos_ids,
        )
    del dummy_h

    def _get_mod(layer: nn.Module, dotted: str) -> nn.Linear:
        cur: Any = layer
        for p in dotted.split("."):
            cur = getattr(cur, p)
        return cur

    def _run_layer_forward(layer: nn.Module, h_mb: torch.Tensor, ltype: str) -> torch.Tensor:
        mask = None if ltype == "linear_attention" else causal_mask_4d
        out = layer(
            h_mb,
            attention_mask=mask,
            position_ids=text_pos_ids,
            position_embeddings=pos_emb_mb,
            use_cache=False,
        )
        return out[0] if isinstance(out, tuple) else out

    # Track stats across layers
    stats_path = out_dir / "ptq_stats.json"
    all_stats: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    promoted_so_far = sum(
        1 for lrec in all_stats.values() for mrec in lrec.get("modules", {}).values() if mrec.get("promoted")
    )

    for li in range(start_layer, end_layer):
        tl = time.perf_counter()
        ltype = layer_types[li]
        is_edge = (li < 2) or (li >= n_layers - 2)
        layer_ckpt = out_dir / f"layer_{li:02d}.pt"

        # Instantiate single decoder layer on meta device & assign BF16 weights directly from shards
        prefix = f"model.language_model.layers.{li}."
        layer_keys = [k for k in wmap.keys() if k.startswith(prefix)]
        sd = load_keys_from_shards(layer_keys, prefix_strip=prefix)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            print(f"[WARN] L{li:02d} load_state_dict missing={missing} unexpected={unexpected}", flush=True)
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
            # Already quantized: load W_hat directly into layer and advance hidden_cpu!
            saved = torch.load(layer_ckpt, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for _, _, roles in subspaces:
                    for r in roles:
                        qinfo = saved["quant"][r]
                        U_dq, V_dq = dequantize_uv(
                            qinfo["U"].to(device), qinfo["V"].to(device),
                            qinfo["u_scale"].to(device), qinfo["v_scale"].to(device),
                        )
                        sc = qinfo["scales"].to(device=device, dtype=torch.float32).repeat_interleave(qinfo["group_k"], dim=1)
                        if qinfo["fmt"] == "int3":
                            Q_val = 2.0 * qinfo["U_codes"].to(device=device, dtype=torch.float32) - 7.0
                        else:
                            Q_val = _index_to_level_value(qinfo["Q_idx"].to(device), 2.0)
                        W_hat = block_hadamard_transform(Q_val * sc + U_dq @ V_dq, H_BLOCK)
                        _get_mod(layer, r).weight.copy_(W_hat.to(torch.bfloat16))
            with torch.no_grad():
                for i0 in range(0, N_SEQ, micro_bs):
                    h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                    hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())
            print(f"[SKIP] L{li:02d} ({ltype}) loaded from checkpoint & propagated ({time.perf_counter() - tl:.1f}s)", flush=True)
            del layer, saved
            gc.collect()
            torch.cuda.empty_cache()
            continue

        # 1. Collect exact Full Rotated Hessians for all 4 subspaces on GPU
        H_acc: dict[str, torch.Tensor] = {}
        tok_cnt: dict[str, int] = {}
        hooks = []

        def make_hook(sname: str) -> Any:
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach()
                x2d = x.reshape(-1, x.shape[-1])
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

        # 2. Quantize every role one subspace at a time (keeps peak VRAM ~6.5 GB even for 17408x17408!)
        quant_payload: dict[str, Any] = {}
        layer_mod_stats: dict[str, Any] = {}

        for sname, _, roles in subspaces:
            H_full = H_acc.pop(sname) / max(1, tok_cnt[sname])
            hf = prepare_full_hessian_factors(H_full, damp_frac=0.01)
            del H_full
            torch.cuda.empty_cache()

            for r in roles:
                mod = _get_mod(layer, r)
                W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                W_rot = block_hadamard_transform(W_orig, H_BLOCK)
                is_attn = sname in ("attn_in", "attn_out")

                use_int3 = is_attn or is_edge
                promoted = False

                if not use_int3:
                    qres = quantize_linear_layer(
                        W_rot, hf, mode="ternary", target_p0=mlp_p0, target_p2=0.0,
                        ratio=2.0, group_k=1024, rank=rank, n_iters=2, gptq_block_size=64, refit_scales=True,
                    )
                    if qres.weighted_sqnr_db < promote_wsqnr and promoted_so_far < max_promotions:
                        use_int3 = True
                        promoted = True
                        promoted_so_far += 1
                    else:
                        U_dq, V_dq = dequantize_uv(qres.U, qres.V, qres.u_scale, qres.v_scale)
                        W_hat_rot = (
                            _index_to_level_value(qres.Q_idx, 2.0)
                            * qres.scales.to(torch.float32).repeat_interleave(qres.group_k, dim=1)
                            + U_dq @ V_dq
                        )
                        quant_payload[r] = {
                            "fmt": "ternary4",
                            "Q_idx": qres.Q_idx.cpu(),
                            "scales": qres.scales.cpu(),
                            "U": qres.U.cpu(),
                            "V": qres.V.cpu(),
                            "u_scale": qres.u_scale.cpu() if qres.u_scale is not None else None,
                            "v_scale": qres.v_scale.cpu() if qres.v_scale is not None else None,
                            "group_k": qres.group_k,
                            "rank": qres.rank,
                        }
                        layer_mod_stats[r] = {
                            "fmt": "ternary4",
                            "wsqnr": round(qres.weighted_sqnr_db, 2),
                            "sqnr": round(qres.sqnr_db, 2),
                            "ent_bpw": round(qres.entropy_bpw, 4),
                            "p0": round(qres.p0, 3),
                            "promoted": False,
                        }

                if use_int3:
                    ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=rank, n_iters=2)
                    U_dq, V_dq = dequantize_uv(ires.U, ires.V, ires.u_scale, ires.v_scale)
                    W_hat_rot = (
                        (2.0 * ires.U_codes.to(torch.float32) - 7.0)
                        * ires.scales.to(torch.float32).repeat_interleave(ires.group_k, dim=1)
                        + U_dq @ V_dq
                    )
                    quant_payload[r] = {
                        "fmt": "int3",
                        "U_codes": ires.U_codes.cpu(),
                        "scales": ires.scales.cpu(),
                        "U": ires.U.cpu(),
                        "V": ires.V.cpu(),
                        "u_scale": ires.u_scale.cpu(),
                        "v_scale": ires.v_scale.cpu(),
                        "group_k": ires.group_k,
                        "rank": ires.rank,
                    }
                    layer_mod_stats[r] = {
                        "fmt": "int3",
                        "wsqnr": round(ires.weighted_sqnr_db, 2),
                        "sqnr": round(ires.sqnr_db, 2),
                        "ent_bpw": 3.0000,
                        "promoted": promoted,
                    }

                W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                with torch.no_grad():
                    mod.weight.copy_(W_hat.to(torch.bfloat16))
                del W_orig, W_rot, W_hat_rot, W_hat

            del hf
            torch.cuda.empty_cache()

        # 3. Propagate hidden_cpu through QUANTIZED layer `li` (sequential error compensation!)
        with torch.no_grad():
            for i0 in range(0, N_SEQ, micro_bs):
                h_mb = hidden_cpu[i0 : i0 + micro_bs].to(device)
                hidden_cpu[i0 : i0 + micro_bs].copy_(_run_layer_forward(layer, h_mb, ltype).cpu())

        # 4. Save non-quantized small tensors (norms, conv1d, A_log, dt_bias, in_proj_a/b) + quant payload
        quant_weight_keys = {f"{r}.weight" for _, _, roles in subspaces for r in roles}
        aux_state = {
            k: v.detach().cpu() for k, v in layer.state_dict().items() if k not in quant_weight_keys
        }
        torch.save({"layer_idx": li, "layer_type": ltype, "quant": quant_payload, "aux": aux_state}, layer_ckpt)

        wsqnrs = [v["wsqnr"] for v in layer_mod_stats.values()]
        min_m = min(layer_mod_stats.items(), key=lambda kv: kv[1]["wsqnr"])
        all_stats[str(li)] = {
            "layer_type": ltype,
            "is_edge": is_edge,
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": min_m[1]["wsqnr"],
            "min_role": min_m[0],
            "sec": round(time.perf_counter() - tl, 1),
            "modules": layer_mod_stats,
        }
        stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"[L{li:02d}/{n_layers - 1:02d}] {ltype:16s} | mean_wSQNR={all_stats[str(li)]['mean_wsqnr']:5.2f} dB "
            f"(min={min_m[1]['wsqnr']:5.2f} {min_m[0]}) | promo_tot={promoted_so_far} | "
            f"peakVRAM={peak_gb:.2f} GB | {all_stats[str(li)]['sec']}s",
            flush=True,
        )

        del layer, quant_payload, aux_state
        gc.collect()
        torch.cuda.empty_cache()

        if ((li + 1) % 8 == 0) or (li + 1 == end_layer):
            # Save resumable hidden states checkpoint & commit Modal Volume!
            torch.save(hidden_cpu, out_dir / f"hidden_after_L{li:02d}.pt")
            VOLUME.commit()

    dt = time.perf_counter() - t0
    sp = _record_spend(f"quantize_qwen38_27b_L{start_layer}_{end_layer - 1}", "L4", dt)
    print(f"[DONE] L{start_layer:02d}..L{end_layer - 1:02d} in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {
        "start_layer": start_layer,
        "end_layer": end_layer,
        "promoted_total": promoted_so_far,
        "seconds": round(dt, 1),
        "spend": sp,
        "layers": {str(i): all_stats[str(i)] for i in range(start_layer, end_layer)},
    }


@app.local_entrypoint()
def main(start_layer: int = 0, max_layers: int = 4) -> None:
    res = run_quantize_27b.remote(start_layer=start_layer, max_layers=max_layers)
    print(f"\n=== QWEN3.8-27B PTQ SUMMARY (L{res['start_layer']:02d}..L{res['end_layer'] - 1:02d}) ===")
    for k, v in res["layers"].items():
        print(f"  L{int(k):02d} ({v['layer_type']:16s}) | mean_wSQNR={v['mean_wsqnr']:5.2f} dB | min={v['min_wsqnr']:5.2f} ({v['min_role']}) | {v['sec']}s")
    print(f"  Total time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
