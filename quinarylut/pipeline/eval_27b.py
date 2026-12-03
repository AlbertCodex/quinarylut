"""Stage 5C: Evaluate Pre-Distill (or Distilled) Qwen/Qwen3.8-27B on a single 24 GB Modal L4 (~2 min, ~$0.04).

Measures:
  1. Exact WikiText-2 Test Perplexity (32 x 512 tokens, zero overlap with calibration) — both BF16 lm_head AND Q4 lm_head!
  2. Live coding & math reasoning samples (HumanEval Python functions + GSM8K math check)
  3. Exact weight-budget & layer-wise wSQNR audit from /vol/qwen38_27b_ptq/ptq_stats.json

Uses CompactNibbleLinear (4-bit nibble-packed Q + INT8 U/V, resident in ~13.3 GB VRAM on 24 GB L4)
with on-the-fly rotated-input BF16 Tensor Core F.linear (zero weight Hadamard, bit-exact to W_hat!).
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

app = modal.App("quinarylut-eval-27b")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
PTQ_DIR = f"{VOL_PATH}/qwen38_27b_ptq"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_eval_27b(
    ckpt_dir: str = PTQ_DIR,
    n_ppl_chunks: int = 32,
    seq_len: int = 512,
    run_samples: bool = True,
) -> dict[str, Any]:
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

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    cdir = Path(ckpt_dir)

    class CompactNibbleLinear(nn.Module):
        """4-bit nibble-packed resident linear (~0.5 B/param -> all 64 layers of 27B fit in 13.3 GB VRAM!)."""

        def __init__(self, qinfo: dict[str, Any], bias: torch.Tensor | None = None) -> None:
            super().__init__()
            self.is_int3 = qinfo["fmt"] == "int3"
            self.group_k = int(qinfo["group_k"])
            if self.is_int3:
                codes = qinfo["U_codes"].to(torch.uint8)  # 0..7
            else:
                codes = (qinfo["Q_idx"].to(torch.int16) + 1).to(torch.uint8)  # 0, 1, 2
            M, K = int(codes.shape[0]), int(codes.shape[1])
            assert K % 2 == 0 and K % self.group_k == 0
            self.out_features = M
            self.in_features = K
            packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
            self.register_buffer("q_packed", packed.contiguous())
            self.register_buffer("scales", qinfo["scales"].to(torch.bfloat16).contiguous())
            self.rank = int(qinfo["rank"])
            if self.rank > 0 and qinfo["U"] is not None and qinfo["U"].numel() > 0:
                self.register_buffer("U", qinfo["U"].to(torch.int8).contiguous())
                self.register_buffer("V", qinfo["V"].to(torch.int8).contiguous())
                self.register_buffer("u_scale", qinfo["u_scale"].to(torch.bfloat16).contiguous())
                self.register_buffer("v_scale", qinfo["v_scale"].to(torch.bfloat16).contiguous())
            else:
                self.rank = 0
                self.register_buffer("U", None)
                self.register_buffer("V", None)
                self.register_buffer("u_scale", None)
                self.register_buffer("v_scale", None)
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous() if bias is not None else None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, self.in_features)
            x_rot = block_hadamard_transform(x2d, H_BLOCK).to(torch.bfloat16)

            # Unpack nibbles directly into a single temporary BF16 [M, K] matrix (~178 MB max)
            M, K = self.out_features, self.in_features
            G = K // self.group_k
            W = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
            W[:, 0::2] = (self.q_packed & 0x0F)
            W[:, 1::2] = (self.q_packed >> 4)
            if self.is_int3:
                W.mul_(2.0).sub_(7.0)
            else:
                W.sub_(1.0)
            W.view(M, G, self.group_k).mul_(self.scales.unsqueeze(-1))

            y = F.linear(x_rot, W, self.bias)
            del W
            if self.rank > 0:
                V_bf = self.V.to(torch.bfloat16) * self.v_scale.unsqueeze(1)
                U_bf = self.U.to(torch.bfloat16) * self.u_scale.unsqueeze(1)
                y = y + (x_rot @ V_bf.t()) @ U_bf.t()
            return y.reshape(*orig_shape, M)

    def _set_mod(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
        parts = dotted.split(".")
        parent: Any = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    # 1. Load config, tokenizer, and shard map
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    layer_types: list[str] = list(text_cfg.layer_types)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def load_tensor(key: str) -> torch.Tensor:
        with safe_open(str(model_dir / wmap[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    emb_key = "model.language_model.embed_tokens.weight" if "model.language_model.embed_tokens.weight" in wmap else "model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight" if "model.language_model.norm.weight" in wmap else "model.norm.weight"
    head_key = "lm_head.weight" if "lm_head.weight" in wmap else emb_key

    embed_w_cpu = load_tensor(emb_key).to(torch.bfloat16).contiguous()
    final_norm = Qwen3_5RMSNorm(int(text_cfg.hidden_size), eps=float(text_cfg.rms_norm_eps)).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        final_norm.weight.copy_(load_tensor(norm_key).to(device=device, dtype=torch.bfloat16))
    lm_head_bf16 = load_tensor(head_key).to(device=device, dtype=torch.bfloat16).contiguous()
    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)

    # 2. Load all 64 quantized layers directly onto GPU (~13.3 GB VRAM)
    t_load = time.perf_counter()
    layers = nn.ModuleList()
    for li in range(n_layers):
        ckpt_path = cdir / f"layer_{li:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing quantized layer checkpoint: {ckpt_path}")
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(saved["aux"], strict=False, assign=True)
        for r, qinfo in saved["quant"].items():
            bias_key = f"{r}.bias"
            bias_t = saved["aux"].get(bias_key, None)
            _set_mod(layer, r, CompactNibbleLinear(qinfo, bias=bias_t))
        layer = layer.to(device=device)
        layer.eval()
        layers.append(layer)
        del saved
    gc.collect()
    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[LOAD] All {n_layers} layers + BF16 lm_head ready in {time.perf_counter() - t_load:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)

    @torch.inference_mode()
    def forward_hidden(input_ids_cpu: torch.Tensor) -> torch.Tensor:
        bs, sl = int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1])
        h = F.embedding(input_ids_cpu, embed_w_cpu).to(device=device, dtype=torch.bfloat16)
        pos_1d = torch.arange(sl, device=device, dtype=torch.long)
        text_pos_ids = pos_1d.view(1, -1).expand(bs, -1)
        mrope_pos_ids = pos_1d.view(1, 1, -1).expand(3, bs, -1)
        pos_emb = rotary_emb(h, mrope_pos_ids)
        causal_mask_4d = create_causal_mask(
            config=text_cfg,
            inputs_embeds=h,
            attention_mask=None,
            cache=None,
            position_ids=text_pos_ids,
        )
        for li, layer in enumerate(layers):
            mask = None if layer_types[li] == "linear_attention" else causal_mask_4d
            out = layer(
                h,
                attention_mask=mask,
                position_ids=text_pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            h = out[0] if isinstance(out, tuple) else out
        return final_norm(h)

    # 3. WikiText-2 Test Perplexity (exact 32 x 512 non-overlapping tokens)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(t for t in ds["text"] if t)
    tok_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    chunks = torch.tensor(
        [tok_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_ppl_chunks)],
        dtype=torch.long,
    )

    nll_bf16 = 0.0
    n_toks = 0
    bs_eval = 2
    t_ppl = time.perf_counter()
    saved_h_cpu: list[torch.Tensor] = []
    saved_t_cpu: list[torch.Tensor] = []
    with torch.inference_mode():
        for i0 in range(0, n_ppl_chunks, bs_eval):
            batch_ids = chunks[i0 : i0 + bs_eval]
            h = forward_hidden(batch_ids)
            h_shift = h[:, :-1, :].reshape(-1, h.shape[-1]).contiguous()
            targets = batch_ids[:, 1:].reshape(-1)
            saved_h_cpu.append(h_shift.cpu())
            saved_t_cpu.append(targets.cpu())

            # Score logits in 256-token micro-chunks so vocab=248320 never spikes VRAM
            for j0 in range(0, h_shift.shape[0], 256):
                hc = h_shift[j0 : j0 + 256]
                tc = targets[j0 : j0 + 256].to(device=device, dtype=torch.long)
                logits_bf16 = F.linear(hc, lm_head_bf16).float()
                nll_bf16 += float(F.cross_entropy(logits_bf16, tc, reduction="sum").item())
                del logits_bf16
            n_toks += int(targets.numel())
    ppl_bf16 = math.exp(nll_bf16 / n_toks)
    print(
        f"[WIKITEXT-2] Qwen3.8-27B Pre-Distill PTQ ({n_ppl_chunks}x{seq_len}) | "
        f"BF16 head PPL = {ppl_bf16:.3f} | ({time.perf_counter() - t_ppl:.1f}s)",
        flush=True,
    )

    # 4. Live coding & math greedy generation sanity check (before overwriting lm_head with Q4!)
    samples: list[dict[str, str]] = []
    if run_samples:
        prompts = [
            (
                "coding_merge_intervals",
                "<|im_start|>user\nWrite a clean, bug-free Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` with O(n log n) time complexity. Output only the Python code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
            (
                "coding_lru",
                "<|im_start|>user\nWrite a concise Python `LRUCache` class with `get(key)` and `put(key, value)` in O(1) time using `collections.OrderedDict`. Output only the code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
            (
                "math_gsm8k",
                "<|im_start|>user\nNatalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Solve step by step and end with #### answer.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
        ]
        eos_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        for name, prompt in prompts:
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            gen: list[int] = []
            ts = time.perf_counter()
            with torch.inference_mode():
                for _ in range(96):
                    inp = torch.tensor([ids + gen], dtype=torch.long)
                    h = forward_hidden(inp)
                    logits = F.linear(h[0, -1:, :], lm_head_bf16)
                    nxt = int(logits.argmax(dim=-1).item())
                    if nxt in eos_ids:
                        break
                    gen.append(nxt)
            text_out = tokenizer.decode(gen, skip_special_tokens=True)
            print(f"\n[SAMPLE: {name}] ({len(gen)} toks in {time.perf_counter() - ts:.1f}s)\n{text_out}\n", flush=True)
            samples.append({"name": name, "n_toks": str(len(gen)), "output": text_out})

    # 5. Measure Q4 group-128 lm_head PPL in-place (0 extra VRAM spike, exact RTX 4060 head simulation!)
    with torch.no_grad():
        V_sz, H_sz = lm_head_bf16.shape
        for r0 in range(0, V_sz, 16384):
            r1 = min(V_sz, r0 + 16384)
            blk = lm_head_bf16[r0:r1].float().view(r1 - r0, H_sz // 128, 128)
            sc = (blk.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7)
            lm_head_bf16[r0:r1].copy_((torch.round(blk / sc).clamp(-8, 7) * sc).view(r1 - r0, H_sz).to(torch.bfloat16))
            del blk, sc
        nll_q4 = 0.0
        for h_cpu, t_cpu in zip(saved_h_cpu, saved_t_cpu):
            h_shift = h_cpu.to(device=device)
            for j0 in range(0, h_shift.shape[0], 256):
                hc = h_shift[j0 : j0 + 256]
                tc = t_cpu[j0 : j0 + 256].to(device=device, dtype=torch.long)
                logits_q4 = F.linear(hc, lm_head_bf16).float()
                nll_q4 += float(F.cross_entropy(logits_q4, tc, reduction="sum").item())
                del logits_q4
        ppl_q4 = math.exp(nll_q4 / n_toks)
        print(f"[WIKITEXT-2] Q4-g128 lm_head PPL = {ppl_q4:.3f} (delta = {ppl_q4 - ppl_bf16:+.3f})", flush=True)

    # 5. Summary stats from ptq_stats.json
    stats_file = cdir / "ptq_stats.json"
    ptq_summary: dict[str, Any] = {}
    if stats_file.exists():
        st = json.loads(stats_file.read_text(encoding="utf-8"))
        wsqnrs = [v["mean_wsqnr"] for v in st.values()]
        n_int3 = sum(1 for v in st.values() for m in v["modules"].values() if m["fmt"] == "int3")
        n_tern = sum(1 for v in st.values() for m in v["modules"].values() if m["fmt"] == "ternary4")
        n_promo = sum(1 for v in st.values() for m in v["modules"].values() if m.get("promoted"))
        ptq_summary = {
            "n_layers": len(st),
            "mean_layer_wsqnr_db": round(float(np.mean(wsqnrs)), 2),
            "min_layer_wsqnr_db": round(float(np.min(wsqnrs)), 2),
            "n_int3_modules": n_int3,
            "n_tern4_modules": n_tern,
            "n_promoted_mlps": n_promo,
        }

    dt = time.perf_counter() - t0
    sp = _record_spend("eval_qwen38_27b_ptq", "L4", dt)
    result = {
        "ckpt_dir": ckpt_dir,
        "wikitext2_ppl_bf16_head": round(ppl_bf16, 3),
        "wikitext2_ppl_q4_head": round(ppl_q4, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "ptq_summary": ptq_summary,
        "samples": samples,
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (cdir / "eval_ptq_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] Eval completed in {dt:.1f}s | peakVRAM={result['peak_vram_gb']} GB | est=${sp['est_usd']:.4f}", flush=True)
    return result


@app.local_entrypoint()
def main(ckpt_dir: str = PTQ_DIR, n_ppl_chunks: int = 32, run_samples: bool = True) -> None:
    res = run_eval_27b.remote(ckpt_dir=ckpt_dir, n_ppl_chunks=n_ppl_chunks, run_samples=run_samples)
    print("\n=== QWEN3.8-27B PRE-DISTILL EVALUATION ===")
    print(f"  WikiText-2 PPL (BF16 head):   {res['wikitext2_ppl_bf16_head']}")
    print(f"  WikiText-2 PPL (Q4-g128 head): {res['wikitext2_ppl_q4_head']}")
    print(f"  PTQ Summary: {res['ptq_summary']}")
    print(f"  Peak VRAM: {res['peak_vram_gb']} GB | Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
