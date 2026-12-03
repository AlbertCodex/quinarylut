"""Single-pass L40S Apples-to-Apples WikiText-2 PPL Benchmark for Qwen/Qwen3.8-27B Baselines:
  1. Full BF16 (50.96 GiB VRAM)
  2. Standard INT4 group-128 (4.125 BPW, ~15.1 GiB VRAM — OOM on RTX 4060 8 GB)
  3. Standard INT3 group-64  (3.250 BPW, ~11.1 GiB VRAM — OOM on RTX 4060 8 GB)
  4. Standard INT2 group-64  (2.250 BPW, ~7.3 GiB VRAM — same bit-budget class as QuinaryLUT v11)

Loads each of the 64 safetensors layers ONCE into L40S GPU and propagates 4 hidden-state buffers
across the EXACT same 32 x 512 WikiText-2 test split used by eval_27b_v11.py (~90s total, ~$0.05!).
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-eval-27b-baselines")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
OUT_JSON = f"{VOL_PATH}/qwen38_27b_v11/baselines_ppl_27b.json"


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_eval_27b_baselines(n_ppl_chunks: int = 32) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    layer_types: list[str] = list(text_cfg.layer_types)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    short = k[len(strip) :] if strip and k.startswith(strip) else k
                    out[short] = f.get_tensor(k)
        return out

    # Exact same WikiText-2 test split as eval_27b_v11.py
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(t for t in ds["text"] if t)
    tok_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    chunks = torch.tensor([tok_ids[i * 512 : (i + 1) * 512] for i in range(n_ppl_chunks)], dtype=torch.long)

    emb_key = "model.language_model.embed_tokens.weight" if "model.language_model.embed_tokens.weight" in wmap else "model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight" if "model.language_model.norm.weight" in wmap else "model.norm.weight"
    head_key = "lm_head.weight" if "lm_head.weight" in wmap else emb_key

    emb_w = load_keys([emb_key])[emb_key].to(torch.bfloat16)
    h_init = F.embedding(chunks, emb_w).contiguous()  # [32, 512, 5120] CPU (~160 MB)
    del emb_w

    modes = [
        ("bf16", 0, 0),
        ("rtn_int4_g128", 4, 128),
        ("rtn_int3_g64", 3, 64),
        ("rtn_int2_g64", 2, 64),
    ]
    h_states: dict[str, torch.Tensor] = {name: h_init.clone() for name, _, _ in modes}
    del h_init

    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    micro_bs = 4
    pos_1d = torch.arange(512, device=device, dtype=torch.long)
    text_pos_ids = pos_1d.view(1, -1).expand(micro_bs, -1)
    mrope_pos_ids = pos_1d.view(1, 1, -1).expand(3, micro_bs, -1)
    dummy_h = torch.empty((micro_bs, 512, int(text_cfg.hidden_size)), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        pos_emb_mb = rotary_emb(dummy_h, mrope_pos_ids)
        causal_mask_4d = create_causal_mask(
            config=text_cfg, inputs_embeds=dummy_h, attention_mask=None, cache=None, position_ids=text_pos_ids
        )
    del dummy_h

    def _get_mod(root: nn.Module, dotted: str) -> nn.Linear:
        cur: Any = root
        for p in dotted.split("."):
            cur = getattr(cur, p)
        return cur

    def quant_asym_rtn(w: torch.Tensor, bits: int, group_k: int) -> torch.Tensor:
        M, K = w.shape
        wf = w.float().view(M, K // group_k, group_k)
        wmin = wf.amin(dim=-1, keepdim=True)
        wmax = wf.amax(dim=-1, keepdim=True)
        qmax = float((1 << bits) - 1)
        scale = ((wmax - wmin) / qmax).clamp_min(1e-7)
        q = torch.round((wf - wmin) / scale).clamp(0.0, qmax)
        return (q * scale + wmin).view(M, K).to(torch.bfloat16)

    for li in range(n_layers):
        tl = time.perf_counter()
        ltype = layer_types[li]
        prefix = f"model.language_model.layers.{li}."
        layer_keys = [k for k in wmap.keys() if k.startswith(prefix)]
        sd = load_keys(layer_keys, strip=prefix)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(sd, strict=False, assign=True)
        layer = layer.to(device=device)
        layer.eval()
        del sd

        if ltype == "linear_attention":
            roles = [
                "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ]
        else:
            roles = [
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ]
        orig_w = {r: _get_mod(layer, r).weight.detach().clone() for r in roles}
        mask = None if ltype == "linear_attention" else causal_mask_4d

        with torch.inference_mode():
            for name, bits, gk in modes:
                if bits > 0:
                    for r in roles:
                        _get_mod(layer, r).weight.copy_(quant_asym_rtn(orig_w[r], bits, gk))
                else:
                    for r in roles:
                        _get_mod(layer, r).weight.copy_(orig_w[r])
                h_buf = h_states[name]
                for i0 in range(0, n_ppl_chunks, micro_bs):
                    h_mb = h_buf[i0 : i0 + micro_bs].to(device)
                    out = layer(h_mb, attention_mask=mask, position_ids=text_pos_ids, position_embeddings=pos_emb_mb, use_cache=False)
                    h_buf[i0 : i0 + micro_bs].copy_((out[0] if isinstance(out, tuple) else out).cpu())

        del orig_w, layer
        if (li + 1) % 8 == 0 or li == n_layers - 1:
            print(f"[BASELINES L{li:02d}/{n_layers - 1:02d}] done ({time.perf_counter() - tl:.1f}s/layer, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    # Final norm + BF16 lm_head PPL for all 4 baselines!
    final_norm = Qwen3_5RMSNorm(int(text_cfg.hidden_size), eps=float(text_cfg.rms_norm_eps)).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        final_norm.weight.copy_(load_keys([norm_key])[norm_key].to(device=device, dtype=torch.bfloat16))
    lm_head_bf16 = load_keys([head_key])[head_key].to(device=device, dtype=torch.bfloat16).contiguous()

    ppls: dict[str, float] = {}
    targets_all = chunks[:, 1:].reshape(-1)
    n_toks = int(targets_all.numel())
    with torch.inference_mode():
        for name, _, _ in modes:
            nll = 0.0
            h_buf = h_states[name]
            for i0 in range(0, n_ppl_chunks, 2):
                h_mb = final_norm(h_buf[i0 : i0 + 2].to(device))
                h_shift = h_mb[:, :-1, :].reshape(-1, h_mb.shape[-1]).contiguous()
                t_mb = chunks[i0 : i0 + 2, 1:].reshape(-1)
                for j0 in range(0, h_shift.shape[0], 256):
                    logits = F.linear(h_shift[j0 : j0 + 256], lm_head_bf16).float()
                    tc = t_mb[j0 : j0 + 256].to(device=device, dtype=torch.long)
                    nll += float(F.cross_entropy(logits, tc, reduction="sum").item())
            ppls[name] = round(math.exp(nll / n_toks), 3)
            print(f"[BASELINE PPL] {name:16s} | WikiText-2 ({n_ppl_chunks}x512) = {ppls[name]:.3f}", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("eval_27b_baselines_l40s", "L40S", dt)
    out = {"n_ppl_chunks": n_ppl_chunks, "ppls": ppls, "seconds": round(dt, 1), "spend": sp}
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] All 4 Qwen3.8-27B baselines in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main(n_ppl_chunks: int = 32) -> None:
    res = run_eval_27b_baselines.remote(n_ppl_chunks=n_ppl_chunks)
    print("\n=== QWEN3.8-27B EXACT BASELINES (WikiText-2 Test 32x512) ===")
    for k, v in res["ppls"].items():
        print(f"  {k:16s}: {v}")
    print(f"  Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
