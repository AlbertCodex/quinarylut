"""Stage 7C: Fast Cached Evaluation of Qwen/Qwen3.8-27B v11 on a single 24 GB Modal L4 (~3 min, ~$0.06).

Measures:
  1. Exact WikiText-2 Test PPL (32 x 512) — BOTH BF16 lm_head AND Q4-g128 lm_head!
  2. Real executable HumanEval coding pass@1 (10 real Python tasks with unit-test execution!)
  3. Real GSM8K test-split accuracy (10 math reasoning problems — compare directly vs EntroLUT 1/20 = 5%!)

Uses compact 4-bit nibble-packed resident weights (~12.4 GB VRAM on 24 GB L4, loads 2x faster!)
and native Qwen3_5DynamicCache for fast autoregressive decode!
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-eval-27b-v11")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V11_DIR = f"{VOL_PATH}/qwen38_27b_v11"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_eval_27b_v11(
    ckpt_dir: str = V11_DIR,
    n_ppl_chunks: int = 32,
    n_humaneval: int = 10,
    n_gsm8k: int = 10,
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
        Qwen3_5DynamicCache,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    cdir = Path(ckpt_dir)

    class CompactV11Linear(nn.Module):
        """Bit-exact resident evaluator for v11 SymINT2 (gk=64 u8) & PackedINT3 (gk=256 fp16) (~12.4 GB total 27B!)."""

        def __init__(self, qinfo: dict[str, Any], bias: torch.Tensor | None = None) -> None:
            super().__init__()
            self.is_int3 = qinfo["fmt"] == "int3"
            self.group_k = int(qinfo["group_k"])
            u_nib = qinfo["U_nibbles"].contiguous()
            M, half_k = int(u_nib.shape[0]), int(u_nib.shape[1])
            self.out_features = M
            self.in_features = half_k * 2
            self.register_buffer("u_nibbles", u_nib)
            if self.is_int3:
                self.register_buffer("scales_bf16", qinfo["scales"].to(torch.bfloat16).contiguous())
                self.register_buffer("scales_u8", None)
                self.register_buffer("row_scale", None)
            else:
                self.register_buffer("scales_bf16", None)
                self.register_buffer("scales_u8", qinfo["scales_u8"].contiguous())
                self.register_buffer("row_scale", qinfo["row_scale"].to(torch.bfloat16).contiguous())
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous() if bias is not None else None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, self.in_features)
            x_rot = block_hadamard_transform(x2d, H_BLOCK).to(torch.bfloat16)

            M, K = self.out_features, self.in_features
            G = K // self.group_k
            W = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
            W[:, 0::2] = (self.u_nibbles & 0x0F)
            W[:, 1::2] = (self.u_nibbles >> 4)
            if self.is_int3:
                W.mul_(2.0).sub_(7.0)
                W.view(M, G, self.group_k).mul_(self.scales_bf16.unsqueeze(-1))
            else:
                W.mul_(2.0).sub_(3.0)
                sc = self.scales_u8.to(torch.bfloat16) * self.row_scale.unsqueeze(1)
                W.view(M, G, self.group_k).mul_(sc.unsqueeze(-1))
            y = F.linear(x_rot, W, self.bias)
            del W
            return y.reshape(*orig_shape, M)

    def _set_mod(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
        parts = dotted.split(".")
        parent: Any = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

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

    t_load = time.perf_counter()
    layers = nn.ModuleList()
    for li in range(n_layers):
        ckpt_path = cdir / f"layer_{li:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing v11 checkpoint: {ckpt_path}")
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(saved["aux"], strict=False, assign=True)
        for r, qinfo in saved["quant"].items():
            bias_t = saved["aux"].get(f"{r}.bias", None)
            _set_mod(layer, r, CompactV11Linear(qinfo, bias=bias_t))
        layer = layer.to(device=device)
        layer.eval()
        layers.append(layer)
        del saved
    gc.collect()
    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    layer_sig_params = set(inspect.signature(layers[0].forward).parameters.keys())
    cache_kw = "past_key_values" if "past_key_values" in layer_sig_params else "past_key_value"
    print(f"[LOAD] All {n_layers} v11 layers + BF16 lm_head ready in {time.perf_counter() - t_load:.1f}s | VRAM={vram_gb:.2f} GB | cache_kw={cache_kw}", flush=True)

    @torch.inference_mode()
    def forward_prefill(input_ids_cpu: torch.Tensor, cache: Any = None) -> torch.Tensor:
        bs, sl = int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1])
        h = F.embedding(input_ids_cpu, embed_w_cpu).to(device=device, dtype=torch.bfloat16)
        pos_1d = torch.arange(sl, device=device, dtype=torch.long)
        text_pos_ids = pos_1d.view(1, -1).expand(bs, -1)
        mrope_pos_ids = pos_1d.view(1, 1, -1).expand(3, bs, -1)
        pos_emb = rotary_emb(h, mrope_pos_ids)
        causal_mask_4d = create_causal_mask(
            config=text_cfg, inputs_embeds=h, attention_mask=None, cache=cache, position_ids=text_pos_ids
        )
        for li, layer in enumerate(layers):
            mask = None if layer_types[li] == "linear_attention" else causal_mask_4d
            kw: dict[str, Any] = {
                "attention_mask": mask,
                "position_ids": text_pos_ids,
                "position_embeddings": pos_emb,
                "use_cache": cache is not None,
            }
            if cache is not None:
                kw[cache_kw] = cache
                if "cache_position" in layer_sig_params:
                    kw["cache_position"] = pos_1d
            out = layer(h, **kw)
            h = out[0] if isinstance(out, tuple) else out
        return final_norm(h)

    @torch.inference_mode()
    def forward_decode_1tok(tok_id: int, pos_idx: int, cache: Any) -> torch.Tensor:
        inp = torch.tensor([[tok_id]], dtype=torch.long)
        h = F.embedding(inp, embed_w_cpu).to(device=device, dtype=torch.bfloat16)
        pos_1d = torch.tensor([pos_idx], device=device, dtype=torch.long)
        text_pos_ids = pos_1d.view(1, 1)
        mrope_pos_ids = pos_1d.view(1, 1, 1).expand(3, 1, 1)
        pos_emb = rotary_emb(h, mrope_pos_ids)
        for li, layer in enumerate(layers):
            kw: dict[str, Any] = {
                "attention_mask": None,
                "position_ids": text_pos_ids,
                "position_embeddings": pos_emb,
                "use_cache": True,
                cache_kw: cache,
            }
            if "cache_position" in layer_sig_params:
                kw["cache_position"] = pos_1d
            out = layer(h, **kw)
            h = out[0] if isinstance(out, tuple) else out
        return final_norm(h)

    @torch.inference_mode()
    def generate_cached(prompt: str, max_new_tokens: int = 256) -> tuple[str, float]:
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        eos_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        cache = Qwen3_5DynamicCache(config=text_cfg)
        ts = time.perf_counter()
        h = forward_prefill(torch.tensor([ids], dtype=torch.long), cache=cache)
        nxt = int(F.linear(h[0, -1:, :], lm_head_bf16).argmax(dim=-1).item())
        gen: list[int] = []
        pos = len(ids)
        while nxt not in eos_ids and len(gen) < max_new_tokens:
            gen.append(nxt)
            h = forward_decode_1tok(nxt, pos, cache)
            pos += 1
            nxt = int(F.linear(h[0, -1:, :], lm_head_bf16).argmax(dim=-1).item())
        dt_s = time.perf_counter() - ts
        del cache
        return tokenizer.decode(gen, skip_special_tokens=True), dt_s

    # ---- 1. WikiText-2 Test PPL (32 x 512) ----
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(t for t in ds["text"] if t)
    tok_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    chunks = torch.tensor([tok_ids[i * 512 : (i + 1) * 512] for i in range(n_ppl_chunks)], dtype=torch.long)

    nll_bf16 = 0.0
    n_toks = 0
    saved_h_cpu: list[torch.Tensor] = []
    saved_t_cpu: list[torch.Tensor] = []
    t_ppl = time.perf_counter()
    with torch.inference_mode():
        for i0 in range(0, n_ppl_chunks, 2):
            batch_ids = chunks[i0 : i0 + 2]
            h = forward_prefill(batch_ids, cache=None)
            h_shift = h[:, :-1, :].reshape(-1, h.shape[-1]).contiguous()
            targets = batch_ids[:, 1:].reshape(-1)
            saved_h_cpu.append(h_shift.cpu())
            saved_t_cpu.append(targets.cpu())
            for j0 in range(0, h_shift.shape[0], 256):
                hc = h_shift[j0 : j0 + 256]
                tc = targets[j0 : j0 + 256].to(device=device, dtype=torch.long)
                logits = F.linear(hc, lm_head_bf16).float()
                nll_bf16 += float(F.cross_entropy(logits, tc, reduction="sum").item())
                del logits
            n_toks += int(targets.numel())
    ppl_bf16 = math.exp(nll_bf16 / n_toks)
    print(f"[WIKITEXT-2 v11] Qwen3.8-27B Pre-Distill PTQ ({n_ppl_chunks}x512) | BF16 head PPL = {ppl_bf16:.3f} ({time.perf_counter() - t_ppl:.1f}s)", flush=True)

    # ---- 2. Real Executable HumanEval Coding Benchmark (pass@1 with unit tests!) ----
    he_passed = 0
    he_records: list[dict[str, Any]] = []
    if n_humaneval > 0:
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        for idx in range(min(n_humaneval, len(ds_he))):
            row = ds_he[idx]
            task_id = row["task_id"]
            prompt_code = row["prompt"]
            entry = row["entry_point"]
            test_code = row["test"]
            chat_prompt = (
                f"<|im_start|>user\nComplete the following Python function cleanly and accurately. "
                f"Output ONLY the complete Python code inside a ```python block, no explanation.\n\n```python\n{prompt_code}```<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n</think>\n```python\n"
            )
            out_txt, dt_gen = generate_cached(chat_prompt, max_new_tokens=220)
            code_body = out_txt.split("```")[0]
            # Combine prompt header if model only generated the function body
            full_prog = code_body if f"def {entry}" in code_body else (prompt_code + "\n" + code_body)
            ok = False
            err_msg = ""
            try:
                ns: dict[str, Any] = {}
                exec(full_prog + "\n\n" + test_code + f"\ncheck({entry})\n", ns, ns)
                ok = True
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
            if ok:
                he_passed += 1
            print(f"[HUMANEVAL {idx+1:2d}/{n_humaneval}] {task_id:14s} ({entry:22s}) | {'PASS' if ok else 'FAIL'} ({dt_gen:.1f}s) {err_msg[:80]}", flush=True)
            he_records.append({"task_id": task_id, "entry": entry, "passed": ok, "sec": round(dt_gen, 1), "err": err_msg[:120]})

    # ---- 3. Real GSM8K Test Accuracy (compare vs EntroLUT 1/20 = 5% post-distill!) ----
    gsm_passed = 0
    gsm_records: list[dict[str, Any]] = []
    if n_gsm8k > 0:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        for idx in range(min(n_gsm8k, len(ds_gsm))):
            row = ds_gsm[idx]
            q = row["question"].strip()
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            chat_prompt = (
                f"<|im_start|>user\n{q}\nSolve concisely step by step and end with `#### <number>`.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n</think>\n"
            )
            out_txt, dt_gen = generate_cached(chat_prompt, max_new_tokens=220)
            m = re.findall(r"####\s*([-+]?[\d,\.]+)", out_txt)
            if not m:
                m = re.findall(r"([-+]?\d+(?:\.\d+)?)", out_txt)
            pred = m[-1].replace(",", "").rstrip(".") if m else ""
            ok = False
            try:
                ok = abs(float(pred) - float(gold)) < 1e-3
            except Exception:
                ok = (pred == gold)
            if ok:
                gsm_passed += 1
            print(f"[GSM8K {idx+1:2d}/{n_gsm8k}] gold={gold:8s} pred={pred:8s} | {'PASS' if ok else 'FAIL'} ({dt_gen:.1f}s)", flush=True)
            gsm_records.append({"idx": idx, "gold": gold, "pred": pred, "passed": ok, "sec": round(dt_gen, 1)})

    # ---- 4. Q4 group-128 lm_head PPL check (exact RTX 4060 Q4 head impact!) ----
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
        print(f"[WIKITEXT-2 v11] Q4-g128 lm_head PPL = {ppl_q4:.3f} (delta = {ppl_q4 - ppl_bf16:+.3f})", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("eval_qwen38_27b_v11", "L4", dt)
    result = {
        "ckpt_dir": ckpt_dir,
        "wikitext2_ppl_bf16_head": round(ppl_bf16, 3),
        "wikitext2_ppl_q4_head": round(ppl_q4, 3),
        "humaneval_pass": f"{he_passed}/{n_humaneval}",
        "gsm8k_pass": f"{gsm_passed}/{n_gsm8k}",
        "humaneval_records": he_records,
        "gsm8k_records": gsm_records,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (cdir / "eval_v11_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] v11 Eval in {dt:.1f}s | PPL={ppl_bf16:.3f} (Q4={ppl_q4:.3f}) | HumanEval={he_passed}/{n_humaneval} | GSM8K={gsm_passed}/{n_gsm8k} | est=${sp['est_usd']:.4f}", flush=True)
    return result


@app.local_entrypoint()
def main(ckpt_dir: str = V11_DIR, n_ppl_chunks: int = 32, n_humaneval: int = 10, n_gsm8k: int = 10) -> None:
    res = run_eval_27b_v11.remote(ckpt_dir=ckpt_dir, n_ppl_chunks=n_ppl_chunks, n_humaneval=n_humaneval, n_gsm8k=n_gsm8k)
    print(
        f"\n=== QWEN3.8-27B v11 PRE-DISTILL EVALUATION ===\n"
        f"  WikiText-2 PPL (BF16 head):    {res['wikitext2_ppl_bf16_head']}\n"
        f"  WikiText-2 PPL (Q4-g128 head): {res['wikitext2_ppl_q4_head']}\n"
        f"  HumanEval pass@1 (no think):   {res['humaneval_pass']}\n"
        f"  GSM8K Accuracy   (no think):   {res['gsm8k_pass']}\n"
        f"  Peak VRAM: {res['peak_vram_gb']} GB | Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}"
    )
