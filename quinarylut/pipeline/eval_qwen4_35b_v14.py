"""Comprehensive Real-CUDA Evaluation of QuinaryLUT v14-MoE on Qwen/Qwen4-35B-A3B (L4 & L40S, 0 Training Steps!).

Measures 100% LIVE on our standalone V14EngineQwen4 CUDA runtime:
  1. Exact Active GPU VRAM footprint (target 8-12 GiB -> fits RTX 3060 / 4070 12 GB!) & max Q4-KV context!
  2. Live 40-Layer CUDA-Graph B=1 throughput (tok/s & median ms/step) with Zero-VRAM UVA embed + CPU PLE!
  3. Real-CUDA 32x512 Multi-Domain Perplexity (WikiText-2 TEST, HumanEval Code-PPL, GSM8K Math-PPL) + Q4-KV A/B!
  4. Live Executable HumanEval (30 tasks) & Live GSM8K (30 tasks)!
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-eval-qwen4-35b-v14")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14"


def _format_user_prompt(tok: Any, user_msg: str, assistant_prefix: str = "") -> list[int]:
    try:
        s = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok(s + assistant_prefix, add_special_tokens=False).input_ids
    except Exception:
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{assistant_prefix}"
        return tok(s, add_special_tokens=False).input_ids


def _eval_qwen4_body(
    gpu_tag: str,
    ckpt_dir: str | None = None,
    use_q4_kv: bool = True,
    ple_mode: str = "bf16",
    run_quality: bool = True,
    n_humaneval: int = 30,
    n_gsm8k: int = 30,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    from quinarylut.runtime.engine_qwen4_35b_v14 import V14EngineQwen4

    t0 = time.perf_counter()
    use_dir = ckpt_dir or CKPT_DIR
    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14-MoE Qwen4-35B-A3B Eval "
        f"(ckpt={Path(use_dir).name}, q4_kv={use_q4_kv}, ple_mode={ple_mode}, embed_on_gpu=False UVA)",
        flush=True,
    )

    eng = V14EngineQwen4(
        MODEL_DIR,
        use_dir,
        max_seq_len=2048,
        use_q4_kv=use_q4_kv,
        ple_mode=ple_mode,
        embed_on_gpu=False,
    )
    tok = eng.tokenizer

    alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024**3)
    res_gib = torch.cuda.memory_reserved(eng.device) / (1024**3)
    # 10 QSA layers x 2 KV heads x 256 dim: Q4-FWHT = 5.08 KB/tok; BF16 = 20.0 KB/tok!
    kv_kb_per_tok = 5.078125 if use_q4_kv else 20.0
    base_no_kv_gib = alloc_gib - (2048 * kv_kb_per_tok / (1024**2))
    free_12g_gib = max(0.0, 12.00 - 0.35 - base_no_kv_gib)
    max_12g_ctx = int(free_12g_gib * (1024**2) / kv_kb_per_tok)
    vram_summary = {
        "moe_w_gib": round(eng.moe_bytes / (1024**3), 3),
        "q4_w_gib": round(eng.q4_bytes / (1024**3), 3),
        "bf16_w_gib": round(eng.bf16_bytes / (1024**3), 3),
        "total_weights_gib": round((eng.moe_bytes + eng.q4_bytes + eng.bf16_bytes) / (1024**3), 3),
        "allocated_gib": round(alloc_gib, 3),
        "reserved_gib": round(res_gib, 3),
        "kv_kb_per_tok": round(kv_kb_per_tok, 2),
        "rtx12gb_free_kv_gib": round(free_12g_gib, 3),
        "rtx12gb_max_in_vram_tokens": max_12g_ctx,
    }
    print(f"[VRAM 12GB GPU BUDGET] {vram_summary}", flush=True)

    # =========================================================================
    # 1. LIVE 40-LAYER CUDA-GRAPH B=1 SPEED BENCHMARK!
    # =========================================================================
    coding_user = (
        "Refactor this Python LRU Cache class to be thread-safe with `threading.RLock`, "
        "add type annotations, a `peek(key)` method, and a `stats()` method returning hits/misses/size:\n\n"
        "```python\n"
        "from collections import OrderedDict\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.cache = OrderedDict()\n\n"
        "    def get(self, key):\n"
        "        if key not in self.cache:\n"
        "            return -1\n"
        "        self.cache.move_to_end(key)\n"
        "        return self.cache[key]\n\n"
        "    def put(self, key, value):\n"
        "        if key in self.cache:\n"
        "            self.cache.move_to_end(key)\n"
        "        self.cache[key] = value\n"
        "        if len(self.cache) > self.capacity:\n"
        "            self.cache.popitem(last=False)\n"
        "```\nOutput ONLY the refactored code."
    )
    prompt_ids = _format_user_prompt(tok, coding_user, "```python\n")

    _ = eng.generate_b1_graphed(prompt_ids, max_new_tokens=16)
    gen_b1, dt_b1 = eng.generate_b1_graphed(prompt_ids, max_new_tokens=160)
    tps_b1 = len(gen_b1) / max(dt_b1, 1e-6)
    sample_out = tok.decode(gen_b1[:60], skip_special_tokens=True)
    print(f"\n[LIVE B=1 CUDA-GRAPH {gpu_tag}] {len(gen_b1)} tok in {dt_b1:.3f}s -> {tps_b1:6.1f} tok/s", flush=True)
    print(f"[SAMPLE PREVIEW] {sample_out[:240]!r}", flush=True)

    # Pure GPU 40-layer CUDA-Graph step timing (median of 41 steps at pos=128)
    eng.capture_graph_b1()
    for _ in range(5):
        eng.step_b1_graphed(100, 128)
    torch.cuda.synchronize()
    ts_l = []
    for _ in range(41):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        eng.step_b1_graphed(100, 128)
        e1.record()
        torch.cuda.synchronize()
        ts_l.append(e0.elapsed_time(e1))
    ts_l.sort()
    step_ms_b1 = round(ts_l[len(ts_l) // 2], 2)
    print(f"[FULL 40-LAYER CUDA-GRAPH STEP {gpu_tag} B=1] {step_ms_b1:.2f} ms ({1000.0/max(step_ms_b1,1e-4):.1f} tok/s kernel ceiling)", flush=True)

    post_alloc = torch.cuda.memory_allocated(eng.device) / (1024**3)
    post_res = torch.cuda.memory_reserved(eng.device) / (1024**3)
    vram_summary["post_graph_alloc_gib"] = round(post_alloc, 3)
    vram_summary["post_graph_reserved_gib"] = round(post_res, 3)
    print(f"[POST-CUDA-GRAPH VRAM] alloc={post_alloc:.3f} GiB | reserved={post_res:.3f} GiB", flush=True)

    speed_results = {"b1_live_tps": round(tps_b1, 1), "b1_step_ms": step_ms_b1, "gen_len": len(gen_b1)}

    # =========================================================================
    # 2. MULTI-DOMAIN PERPLEXITY (EXACT 32x512 SPLITS!)
    # =========================================================================
    ppl_results: dict[str, float] = {}
    he_res: dict[str, Any] = {}
    gsm_res: dict[str, Any] = {}

    if run_quality:
        @torch.inference_mode()
        def eval_split_ppl(name: str, chunks: torch.Tensor) -> float:
            ts = time.perf_counter()
            nll = 0.0
            ntok = 0
            for i in range(len(chunks)):
                seq = chunks[i].tolist()
                logits = eng.eval_logits_sequence(seq)[:-1]
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=eng.device)
                nll += float(F.cross_entropy(logits, tgt, reduction="sum").item())
                ntok += int(tgt.numel())
            ppl = math.exp(nll / ntok)
            print(f"[REAL-CUDA PPL Qwen4 v14-MoE] {name:20s} = {ppl:6.3f} ({len(chunks)}x512 in {time.perf_counter()-ts:.1f}s)", flush=True)
            return round(ppl, 3)

        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
        wt_chunks = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

        # Evaluate BOTH Q4-g128 lm_head AND exact BF16 lm_head on the EXACT same live-CUDA 32x512 hidden states!
        from safetensors import safe_open
        idx_m = json.loads((Path(MODEL_DIR) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        with safe_open(str(Path(MODEL_DIR) / idx_m["lm_head.weight"]), framework="pt", device="cpu") as f:
            bf16_head = f.get_tensor("lm_head.weight").to(device=eng.device, dtype=torch.bfloat16)

        ts_wt = time.perf_counter()
        nll_q4, nll_bf16, ntok_wt = 0.0, 0.0, 0
        for i in range(len(wt_chunks)):
            seq = wt_chunks[i].tolist()
            h_seq = eng.eval_hidden_sequence(seq)[:-1]
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=eng.device)
            lg_q4 = torch.cat([eng.lm_head(h_seq[s0 : s0 + 12]).float() for s0 in range(0, h_seq.shape[0], 12)], dim=0)
            lg_bf = F.linear(h_seq, bf16_head).float()
            nll_q4 += float(F.cross_entropy(lg_q4, tgt, reduction="sum").item())
            nll_bf16 += float(F.cross_entropy(lg_bf, tgt, reduction="sum").item())
            ntok_wt += int(tgt.numel())
        del bf16_head
        torch.cuda.empty_cache()
        ppl_wt_q4 = round(math.exp(nll_q4 / ntok_wt), 3)
        ppl_wt_bf16 = round(math.exp(nll_bf16 / ntok_wt), 3)
        ppl_results["wikitext2_test_32x512"] = ppl_wt_q4
        ppl_results["wikitext2_test_32x512_bf16head"] = ppl_wt_bf16
        print(
            f"[REAL-CUDA PPL Qwen4 v14-MoE] WikiText-2 TEST 32x512: Q4-head={ppl_wt_q4:.3f} | BF16-head={ppl_wt_bf16:.3f} "
            f"({time.perf_counter()-ts_wt:.1f}s)",
            flush=True,
        )

        # 8x512 exact A/B Q4-KV vs BF16-KV (also directly comparable to PTQ summary's 8x512 BF16 ref!)
        ppl_q4_8 = eval_split_ppl("Wiki-8ch Q4-KV", wt_chunks[:8])
        ppl_results["wikitext2_test_8x512_q4kv"] = ppl_q4_8
        if use_q4_kv:
            from quinarylut.kernels.ops import load_v12_deltanet_ext
            load_v12_deltanet_ext()
            eng.k_cache = torch.zeros((len(eng.full_attn_indices), eng.num_kv_heads, eng.max_seq_len, eng.head_dim), dtype=torch.bfloat16, device=eng.device)
            eng.v_cache = torch.zeros((len(eng.full_attn_indices), eng.num_kv_heads, eng.max_seq_len, eng.head_dim), dtype=torch.bfloat16, device=eng.device)
            eng.use_q4_kv = False
            ppl_bf16_8 = eval_split_ppl("Wiki-8ch BF16-KV", wt_chunks[:8])
            eng.use_q4_kv = True
            del eng.k_cache, eng.v_cache
            eng.k_cache = eng.v_cache = None
            torch.cuda.empty_cache()
            ppl_results["wikitext2_test_8x512_bf16kv"] = ppl_bf16_8
            ppl_results["q4_kv_ab_delta"] = round(ppl_q4_8 - ppl_bf16_8, 4)

        ds_he = load_dataset("openai/openai_humaneval", split="test")
        he_txt = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_he)
        he_ids = tok(he_txt, add_special_tokens=False).input_ids
        n_he_ch = min(32, len(he_ids) // 512)
        ppl_results["humaneval_code"] = eval_split_ppl(
            "HumanEval Code-PPL", torch.tensor([he_ids[i * 512 : (i + 1) * 512] for i in range(n_he_ch)], dtype=torch.long)
        )

        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        gsm_txt = "\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_gsm)
        gsm_ids = tok(gsm_txt, add_special_tokens=False).input_ids
        ppl_results["gsm8k_math"] = eval_split_ppl(
            "GSM8K Math-PPL", torch.tensor([gsm_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)
        )

        # =====================================================================
        # 3. LIVE EXECUTABLE HUMANEVAL (30 tasks)
        # =====================================================================
        he_pass = 0
        he_trunc = 0
        t_he = time.perf_counter()
        for idx in range(min(n_humaneval, len(ds_he))):
            row = ds_he[idx]
            u_msg = (
                "Complete the following Python function. Output ONLY the completed Python code inside a ```python``` block.\n\n"
                f"```python\n{row['prompt']}```"
            )
            pids = _format_user_prompt(tok, u_msg, f"```python\n{row['prompt']}")
            gids, _ = eng.generate_b1_graphed(pids, max_new_tokens=512)
            if len(gids) >= 512:
                he_trunc += 1
            comp = tok.decode(gids, skip_special_tokens=True)
            if "```" in comp:
                comp = comp.split("```")[0]
            code_full = row["prompt"] + comp + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
            ok = False
            try:
                ns: dict[str, Any] = {}
                exec(compile(code_full, f"he_{idx}", "exec"), ns)
                ok = True
            except Exception:
                ok = False
            he_pass += int(ok)
        he_res = {
            "passed": he_pass, "total": n_humaneval,
            "pass_at_1": round(100.0 * he_pass / max(1, n_humaneval), 1),
            "truncated": he_trunc, "sec": round(time.perf_counter() - t_he, 1),
        }
        print(f"[HUMANEVAL LIVE Qwen4 v14-MoE] {he_pass}/{n_humaneval} ({he_res['pass_at_1']}%) | trunc={he_trunc} | {he_res['sec']}s", flush=True)

        # =====================================================================
        # 4. LIVE GSM8K (30 tasks)
        # =====================================================================
        gsm_pass = 0
        gsm_trunc = 0
        t_gsm = time.perf_counter()

        def _extract_num(s: str) -> str | None:
            m = re.search(r"####\s*(-?[\d,\.]+)", s)
            if m:
                return m.group(1).replace(",", "").rstrip(".")
            nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
            return nums[-1].replace(",", "").rstrip(".") if nums else None

        for idx in range(min(n_gsm8k, len(ds_gsm))):
            row = ds_gsm[idx]
            gold = _extract_num(row["answer"])
            u_msg = f"Solve this math problem step by step concisely and end with `#### <number>`.\n\n{row['question']}"
            pids = _format_user_prompt(tok, u_msg, "")
            gids, _ = eng.generate_b1_graphed(pids, max_new_tokens=512)
            if len(gids) >= 512:
                gsm_trunc += 1
            pred = _extract_num(tok.decode(gids, skip_special_tokens=True))
            ok = False
            if gold is not None and pred is not None:
                try:
                    ok = abs(float(gold) - float(pred)) < 1e-4
                except ValueError:
                    ok = gold == pred
            gsm_pass += int(ok)
        gsm_res = {
            "passed": gsm_pass, "total": n_gsm8k,
            "accuracy": round(100.0 * gsm_pass / max(1, n_gsm8k), 1),
            "truncated": gsm_trunc, "sec": round(time.perf_counter() - t_gsm, 1),
        }
        print(f"[GSM8K LIVE Qwen4 v14-MoE] {gsm_pass}/{n_gsm8k} ({gsm_res['accuracy']}%) | trunc={gsm_trunc} | {gsm_res['sec']}s", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend(f"eval_qwen4_v14_{gpu_tag.lower()}", gpu_tag, dt)
    out = {
        "model": "Qwen/Qwen4-35B-A3B",
        "method": "QuinaryLUT v14-MoE (0-train)",
        "gpu": torch.cuda.get_device_name(0),
        "use_q4_kv": use_q4_kv,
        "ple_mode": ple_mode,
        "vram": vram_summary,
        "speed": speed_results,
        "ppl": ppl_results,
        "humaneval": he_res,
        "gsm8k": gsm_res,
        "seconds": round(dt, 1),
        "spend": sp,
    }
    out_file = Path(use_dir) / f"eval_qwen4_v14_{gpu_tag.lower()}_{'full' if run_quality else 'speed'}.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    return out


@app.function(image=qwen4_image, gpu="L4", cpu=8.0, memory=65536, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l4(ckpt_dir: str | None = None, use_q4_kv: bool = True, ple_mode: str = "bf16", run_quality: bool = True) -> dict[str, Any]:
    return _eval_qwen4_body("L4", ckpt_dir=ckpt_dir, use_q4_kv=use_q4_kv, ple_mode=ple_mode, run_quality=run_quality)


@app.function(image=qwen4_image, gpu="L40S", cpu=8.0, memory=65536, timeout=1200, volumes={VOL_PATH: VOLUME})
def eval_l40s(ckpt_dir: str | None = None, use_q4_kv: bool = True, ple_mode: str = "bf16", run_quality: bool = False) -> dict[str, Any]:
    return _eval_qwen4_body("L40S", ckpt_dir=ckpt_dir, use_q4_kv=use_q4_kv, ple_mode=ple_mode, run_quality=run_quality)


@app.local_entrypoint()
def main(gpu: str = "L4", ckpt_dir: str = "", use_q4_kv: bool = True, ple_mode: str = "bf16", run_quality: bool = True) -> None:
    fn = eval_l40s if gpu.upper() == "L40S" else eval_l4
    res = fn.remote(ckpt_dir=ckpt_dir or None, use_q4_kv=use_q4_kv, ple_mode=ple_mode, run_quality=run_quality)
    print(json.dumps(res, indent=2))
