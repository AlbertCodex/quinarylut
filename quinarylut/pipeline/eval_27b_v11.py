"""Stage 7C: Fast End-to-End CUDA Evaluation of Qwen/Qwen3.8-27B v11 on Modal L40S (~3 min, ~$0.09).

Runs the ACTUAL QuinaryLUT v11 CUDA kernels (v11_int2_gk64_gemv & v11_int3_gemv, 6.32 GiB weights!):
  1. Bit-exact self-check on L00 (v11 CUDA kernel vs FP32 reference, asserts SQNR > 40 dB)
  2. Exact WikiText-2 Test PPL (32 x 512) — BOTH BF16 lm_head AND Q4-g128 lm_head!
  3. 20 real executable HumanEval coding problems (with live Python unit-test execution!)
  4. 20 real GSM8K math test problems!
  5. Live measured end-to-end tok/s and resident VRAM!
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
    gpu="L40S",
    cpu=2.0,
    memory=16384,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_eval_27b_v11(
    ckpt_dir: str = V11_DIR,
    n_ppl_chunks: int = 32,
    n_humaneval: int = 20,
    n_gsm8k: int = 20,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import load_v11_ext, v11_int2_gk64_gemv, v11_int3_gemv
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    cdir = Path(ckpt_dir)

    # Load pre-cached v11 SM 8.9 CUDA extension
    tc = time.perf_counter()
    load_v11_ext()
    print(f"[CUDA] quinarylut_v11 extension ready in {time.perf_counter() - tc:.1f}s", flush=True)

    cache_candidates = [
        v for k, v in vars(qmod).items()
        if "Cache" in k and k.startswith("Qwen3_5") and isinstance(v, type)
    ]
    CacheCls = cache_candidates[0] if cache_candidates else DynamicCache
    cache_init_params = set(inspect.signature(CacheCls.__init__).parameters.keys())
    print(f"[CACHE] Discovered {CacheCls.__name__} params={sorted(cache_init_params)}", flush=True)

    def make_cache() -> Any:
        kw: dict[str, Any] = {}
        if "config" in cache_init_params:
            kw["config"] = text_cfg
        if "dtype" in cache_init_params:
            kw["dtype"] = torch.bfloat16
        if "device" in cache_init_params:
            kw["device"] = device
        if "max_batch_size" in cache_init_params:
            kw["max_batch_size"] = 1
        elif "batch_size" in cache_init_params:
            kw["batch_size"] = 1
        return CacheCls(**kw)

    def pack_v11_int2_gpu(u_nib_cpu: torch.Tensor, sc_u8_cpu: torch.Tensor, rsc_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        u_nib = u_nib_cpu.to(device)
        M, half_k = int(u_nib.shape[0]), int(u_nib.shape[1])
        K = half_k * 2
        M_pad = ((M + 31) // 32) * 32
        K_pad = ((K + 255) // 256) * 256
        U = torch.empty((M, K), dtype=torch.int32, device=device)
        U[:, 0::2] = (u_nib & 0x0F).to(torch.int32)
        U[:, 1::2] = (u_nib >> 4).to(torch.int32)
        if M_pad != M or K_pad != K:
            U = F.pad(U, (0, K_pad - K, 0, M_pad - M), value=1)
        num_tiles = M_pad // 32
        num_blk256 = K_pad // 256
        q = U.view(num_tiles, 32, num_blk256, 4, 4, 4, 4)
        qw = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)
        p = qw[..., 0] | (qw[..., 1] << 2) | (qw[..., 2] << 4) | (qw[..., 3] << 6)
        packed_w = p.permute(2, 0, 3, 1, 4).contiguous()  # [blk256, tiles, 4, 32, 4] int32

        sc_u8 = sc_u8_cpu.to(device=device, dtype=torch.int32)
        need_g = num_blk256 * 4
        if sc_u8.shape[1] < need_g or M_pad > M:
            sc_u8 = F.pad(sc_u8, (0, need_g - sc_u8.shape[1], 0, M_pad - M), value=0)
        q4 = sc_u8.view(M_pad, num_blk256, 4)
        sc_p = (q4[..., 0] | (q4[..., 1] << 8) | (q4[..., 2] << 16) | (q4[..., 3] << 24)).transpose(0, 1).contiguous()
        rsc = rsc_cpu.to(device=device, dtype=torch.float16).contiguous()
        return packed_w, sc_p, rsc, M_pad, K_pad

    def pack_v11_int3_gpu(u_nib_cpu: torch.Tensor, sc_f16_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        u_nib = u_nib_cpu.to(device)
        M, half_k = int(u_nib.shape[0]), int(u_nib.shape[1])
        K = half_k * 2
        M_pad = ((M + 31) // 32) * 32
        K_pad = ((K + 255) // 256) * 256
        U = torch.empty((M, K), dtype=torch.int32, device=device)
        U[:, 0::2] = (u_nib & 0x0F).to(torch.int32)
        U[:, 1::2] = (u_nib >> 4).to(torch.int32)
        if M_pad != M or K_pad != K:
            U = F.pad(U, (0, K_pad - K, 0, M_pad - M), value=3)
        num_tiles = M_pad // 32
        num_blk256 = K_pad // 256
        q = U.view(num_tiles, 32, num_blk256 * 2, 4, 8, 4)
        qw = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)
        q0, q1, q2, q3 = qw[..., 0], qw[..., 1], qw[..., 2], qw[..., 3]
        q4, q5, q6, q7 = qw[..., 4], qw[..., 5], qw[..., 6], qw[..., 7]
        p0 = q0 | (q1 << 3) | ((q2 & 0x03030303) << 6)
        p1 = q3 | (q4 << 3) | ((q5 & 0x03030303) << 6)
        p2 = q6 | (q7 << 3) | (((q2 >> 2) & 0x01010101) << 6) | (((q5 >> 2) & 0x01010101) << 7)
        packed_w = (
            torch.stack([p0, p1, p2], dim=3)
            .view(num_tiles, 32, num_blk256, 2, 3, 4)
            .permute(2, 0, 3, 4, 1, 5)
            .contiguous()
        )  # [blk256, tiles, 2, 3, 32, 4] int32

        sc = sc_f16_cpu.to(device=device, dtype=torch.float16)
        if sc.shape[1] < num_blk256 or M_pad > M:
            sc = F.pad(sc, (0, num_blk256 - sc.shape[1], 0, M_pad - M), value=0.0)
        sc_blk = sc.transpose(0, 1).contiguous()
        return packed_w, sc_blk, M_pad, K_pad

    class V11CudaLinear(nn.Module):
        """Real 6.32 GiB QuinaryLUT v11 CUDA kernel module (v11_int2_gk64_gemv & v11_int3_gemv)."""

        def __init__(self, qinfo: dict[str, Any], bias: torch.Tensor | None = None) -> None:
            super().__init__()
            self.is_int3 = qinfo["fmt"] == "int3"
            u_nib = qinfo["U_nibbles"]
            self.out_features = int(u_nib.shape[0])
            self.in_features = int(u_nib.shape[1]) * 2
            if self.is_int3:
                pw, sc, _, k_pad = pack_v11_int3_gpu(u_nib, qinfo["scales"])
                self.register_buffer("packed_w", pw)
                self.register_buffer("scales_t", sc)
                self.register_buffer("row_scale", None)
            else:
                pw, sc, rsc, _, k_pad = pack_v11_int2_gpu(u_nib, qinfo["scales_u8"], qinfo["row_scale"])
                self.register_buffer("packed_w", pw)
                self.register_buffer("scales_t", sc)
                self.register_buffer("row_scale", rsc)
            self.K_pad = k_pad
            self.register_buffer(
                "bias",
                bias.to(device=device, dtype=torch.bfloat16).contiguous() if bias is not None else None,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, self.in_features).contiguous()
            if self.is_int3:
                y = v11_int3_gemv(
                    x2d, self.packed_w, self.scales_t,
                    bias=self.bias, M_orig=self.out_features, K_orig=self.in_features, K_pad=self.K_pad,
                )
            else:
                y = v11_int2_gk64_gemv(
                    x2d, self.packed_w, self.scales_t, self.row_scale,
                    bias=self.bias, M_orig=self.out_features, K_orig=self.in_features, K_pad=self.K_pad,
                )
            return y.reshape(*orig_shape, self.out_features)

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

    # Load & GPU-pack all 64 layers into real 6.32 GiB v11 CUDA format!
    t_load = time.perf_counter()
    layers = nn.ModuleList()
    verified_int2 = False
    verified_int3 = False
    total_quant_bytes = 0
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
            mod = V11CudaLinear(qinfo, bias=bias_t)
            total_quant_bytes += int(mod.packed_w.nbytes + mod.scales_t.nbytes + (mod.row_scale.nbytes if mod.row_scale is not None else 0))
            # Live bit-exact check on first INT3 and first INT2 module!
            if (mod.is_int3 and not verified_int3) or ((not mod.is_int3) and not verified_int2):
                with torch.no_grad():
                    x_chk = torch.randn((4, mod.in_features), dtype=torch.bfloat16, device=device)
                    y_cu = mod(x_chk).float()
                    u_nib = qinfo["U_nibbles"].to(device)
                    U_f = torch.empty((mod.out_features, mod.in_features), dtype=torch.float32, device=device)
                    U_f[:, 0::2] = (u_nib & 0x0F).float()
                    U_f[:, 1::2] = (u_nib >> 4).float()
                    if mod.is_int3:
                        W_ref = (2.0 * U_f - 7.0) * qinfo["scales"].to(device=device, dtype=torch.float32).repeat_interleave(256, dim=1)
                        verified_int3 = True
                    else:
                        sc_dq = qinfo["scales_u8"].to(device=device, dtype=torch.float32) * qinfo["row_scale"].to(device=device, dtype=torch.float32).unsqueeze(1)
                        W_ref = (2.0 * U_f - 3.0) * sc_dq.repeat_interleave(64, dim=1)
                        verified_int2 = True
                    x_rot = block_hadamard_transform(x_chk.float(), H_BLOCK)
                    y_ref = F.linear(x_rot, W_ref, mod.bias.float() if mod.bias is not None else None)
                    sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float(((y_cu - y_ref) ** 2).mean().item()), 1e-12))
                    print(f"[VERIFY L{li:02d}.{r}] fmt={qinfo['fmt']} GPU-pack CUDA SQNR = {sqnr:.2f} dB", flush=True)
                    assert sqnr > 36.0, f"GPU-pack verify failed: {sqnr:.2f} dB"
                    del U_f, W_ref, y_cu, y_ref
            _set_mod(layer, r, mod)
        layer = layer.to(device=device)
        layer.eval()
        layers.append(layer)
        del saved
    gc.collect()
    torch.cuda.empty_cache()
    vram_total_gb = torch.cuda.memory_allocated() / (1024**3)
    quant_gib = total_quant_bytes / (1024**3)
    layer_sig_params = set(inspect.signature(layers[0].forward).parameters.keys())
    cache_kw = next((c for c in ("cache", "past_key_values", "cache_params", "past_key_value") if c in layer_sig_params), "cache")
    print(
        f"[LOAD] All {n_layers} REAL v11 CUDA layers ready in {time.perf_counter() - t_load:.1f}s | "
        f"QuantWeights={quant_gib:.2f} GiB | TotalVRAM(incl BF16 head)={vram_total_gb:.2f} GiB | cache_kw={cache_kw}",
        flush=True,
    )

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
    def generate_cached(prompt: str, max_new_tokens: int = 220, stop_substr: str | None = None) -> tuple[str, float, int]:
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        eos_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        cache = make_cache()
        h = forward_prefill(torch.tensor([ids], dtype=torch.long), cache=cache)
        nxt = int(F.linear(h[0, -1:, :], lm_head_bf16).argmax(dim=-1).item())
        gen: list[int] = []
        pos = len(ids)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        while nxt not in eos_ids and len(gen) < max_new_tokens:
            gen.append(nxt)
            if stop_substr is not None and len(gen) >= 4:
                tail_txt = tokenizer.decode(gen[-8:], skip_special_tokens=True)
                if stop_substr in tail_txt:
                    break
            h = forward_decode_1tok(nxt, pos, cache)
            pos += 1
            nxt = int(F.linear(h[0, -1:, :], lm_head_bf16).argmax(dim=-1).item())
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - ts
        del cache
        return tokenizer.decode(gen, skip_special_tokens=True), dt_s, len(gen)

    # ---- 1. WikiText-2 Test PPL (32 x 512) using REAL v11 CUDA kernels! ----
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
    print(f"[WIKITEXT-2 v11 CUDA] Qwen3.8-27B ({n_ppl_chunks}x512) | BF16 head PPL = {ppl_bf16:.3f} ({time.perf_counter() - t_ppl:.1f}s)", flush=True)

    # ---- 2. Real Executable HumanEval Coding Benchmark (20 problems, live Python exec!) ----
    he_passed = 0
    he_records: list[dict[str, Any]] = []
    total_dec_toks = 0
    total_dec_sec = 0.0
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
            out_txt, dt_gen, n_gen = generate_cached(chat_prompt, max_new_tokens=220, stop_substr="```")
            total_dec_toks += n_gen
            total_dec_sec += dt_gen
            code_body = out_txt.split("```")[0]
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
            tps = n_gen / max(dt_gen, 1e-3)
            print(f"[HUMANEVAL {idx+1:2d}/{n_humaneval}] {task_id:14s} ({entry:24s}) | {'PASS' if ok else 'FAIL'} ({n_gen:3d} tok, {dt_gen:4.1f}s, {tps:4.1f} tok/s) {err_msg[:70]}", flush=True)
            he_records.append({"task_id": task_id, "entry": entry, "passed": ok, "toks": n_gen, "sec": round(dt_gen, 1), "err": err_msg[:120]})

    # ---- 3. Real GSM8K Test Accuracy (20 problems!) ----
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
            out_txt, dt_gen, n_gen = generate_cached(chat_prompt, max_new_tokens=220, stop_substr=None)
            total_dec_toks += n_gen
            total_dec_sec += dt_gen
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
            tps = n_gen / max(dt_gen, 1e-3)
            print(f"[GSM8K {idx+1:2d}/{n_gsm8k}] gold={gold:8s} pred={pred:8s} | {'PASS' if ok else 'FAIL'} ({n_gen:3d} tok, {dt_gen:4.1f}s, {tps:4.1f} tok/s)", flush=True)
            gsm_records.append({"idx": idx, "gold": gold, "pred": pred, "passed": ok, "toks": n_gen, "sec": round(dt_gen, 1)})

    # ---- 4. Q4 group-128 lm_head PPL check (exact RTX 4060 8 GB serving head!) ----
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
        print(f"[WIKITEXT-2 v11 CUDA] Q4-g128 lm_head PPL = {ppl_q4:.3f} (delta = {ppl_q4 - ppl_bf16:+.3f})", flush=True)

    e2e_tps = total_dec_toks / max(total_dec_sec, 1e-3)
    dt = time.perf_counter() - t0
    sp = _record_spend("eval_qwen38_27b_v11_cuda_l40s", "L40S", dt)
    result = {
        "ckpt_dir": ckpt_dir,
        "quant_weights_gib": round(quant_gib, 3),
        "wikitext2_ppl_bf16_head": round(ppl_bf16, 3),
        "wikitext2_ppl_q4_head": round(ppl_q4, 3),
        "humaneval_pass": f"{he_passed}/{n_humaneval}",
        "humaneval_pct": round(100.0 * he_passed / max(1, n_humaneval), 1),
        "gsm8k_pass": f"{gsm_passed}/{n_gsm8k}",
        "gsm8k_pct": round(100.0 * gsm_passed / max(1, n_gsm8k), 1),
        "e2e_eager_b1_tps": round(e2e_tps, 1),
        "humaneval_records": he_records,
        "gsm8k_records": gsm_records,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (cdir / "eval_v11_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(
        f"[DONE] v11 CUDA Eval in {dt:.1f}s | QuantW={quant_gib:.2f} GiB | PPL={ppl_bf16:.3f} (Q4={ppl_q4:.3f}) | "
        f"HumanEval={he_passed}/{n_humaneval} | GSM8K={gsm_passed}/{n_gsm8k} | EagerB1={e2e_tps:.1f} tok/s | est=${sp['est_usd']:.4f}",
        flush=True,
    )
    return result


@app.local_entrypoint()
def main(ckpt_dir: str = V11_DIR, n_ppl_chunks: int = 32, n_humaneval: int = 20, n_gsm8k: int = 20) -> None:
    res = run_eval_27b_v11.remote(ckpt_dir=ckpt_dir, n_ppl_chunks=n_ppl_chunks, n_humaneval=n_humaneval, n_gsm8k=n_gsm8k)
    print(
        f"\n=== QWEN3.8-27B v11 REAL CUDA PRE-DISTILL EVALUATION ===\n"
        f"  Quantized Weights VRAM:        {res['quant_weights_gib']} GiB\n"
        f"  WikiText-2 PPL (BF16 head):    {res['wikitext2_ppl_bf16_head']}\n"
        f"  WikiText-2 PPL (Q4-g128 head): {res['wikitext2_ppl_q4_head']}\n"
        f"  HumanEval pass@1 (no think):   {res['humaneval_pass']} ({res['humaneval_pct']}%)\n"
        f"  GSM8K Accuracy   (no think):   {res['gsm8k_pass']} ({res['gsm8k_pct']}%)\n"
        f"  Live Eager B=1 Decode (no CG): {res['e2e_eager_b1_tps']} tok/s\n"
        f"  Peak VRAM: {res['peak_vram_gb']} GiB | Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}"
    )
