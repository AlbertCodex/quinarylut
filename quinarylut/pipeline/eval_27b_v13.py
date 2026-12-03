"""Stage 10: Comprehensive Real-CUDA Evaluation of QuinaryLUT v13 on Qwen/Qwen3.8-27B (L40S & L4).

Evaluates 100% LIVE on our real-CUDA V13Engine27B (6.12 GiB QTIP-HYB int8x2 __dp4a + Fused DeltaNet + Zero-Copy GQA):
  1. Multi-Domain Perplexity (exact 32x512 splits):
       - WikiText-2 TEST (exact apples-to-apples vs BF16 7.024, INT4 7.245, INT3 8.098, v11 10.888, INT2 664.5)
       - HumanEval Python Code-PPL
       - GSM8K Math-PPL
  2. Live Wall-Clock Speed & 100%_EXACT_vs_B1 Verification:
       - Pure B=1 CUDA Graph
       - Fused Native MTP (B=5, B=8, B=10, B=12) with 24K ASCII/Code Shortlist
       - Hybrid Native MTP + Zero-Cost Coding PLD (B=8, B=12) on code refactoring!
  3. Real Executable Benchmarks (max_new_tokens=512, NO <think>, real Python unit-test exec):
       - HumanEval (30 tasks)
       - GSM8K (30 tasks)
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-eval-27b-v13")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V13_DIR = f"{VOL_PATH}/qwen38_27b_v13"
V13_PV_DIR = f"{VOL_PATH}/qwen38_27b_v13_pv"
OVERLAY_PATH = f"{VOL_PATH}/qwen38_27b_v13/kl_polish_overlay.pt"


def _eval_v13_body(
    gpu_tag: str,
    use_pv: bool = True,
    use_overlay: bool = False,
    run_quality: bool = True,
    mtp_mlp_int2: bool = False,
    n_humaneval: int = 30,
    n_gsm8k: int = 30,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from quinarylut.runtime.engine_27b_v12 import _qwen35_rmsnorm
    from quinarylut.runtime.engine_27b_v13 import V13Engine27B

    t0 = time.perf_counter()
    ckpt_dir = V13_PV_DIR if (use_pv and (Path(V13_PV_DIR) / "layer_63.pt").exists()) else V13_DIR
    ov = OVERLAY_PATH if (ckpt_dir == V13_DIR and use_overlay and Path(OVERLAY_PATH).exists()) else None
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v13 Eval (ckpt={Path(ckpt_dir).name}, overlay={ov is not None})", flush=True)

    eng = V13Engine27B(
        MODEL_DIR,
        ckpt_dir,
        overlay_path=ov,
        max_seq_len=2048,
        quantize_lm_head_q4=True,
        load_native_mtp=True,
        mtp_mlp_int2=mtp_mlp_int2,
        mtp_shortlist_k=49152,
    )
    tok = eng.tokenizer

    # =========================================================================
    # 1. LIVE SPEED BENCHMARK (B=1, Pure Native MTP, Hybrid MTP+PLD)
    # =========================================================================
    coding_prompt = (
        "<|im_start|>user\nRefactor this Python LRU Cache class to be thread-safe with `threading.RLock`, "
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
        "```\nOutput ONLY the refactored code.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n```python\n"
    )
    prompt_ids = tok(coding_prompt, add_special_tokens=False).input_ids

    _ = eng.generate_b1_graphed(prompt_ids, max_new_tokens=16)
    gen_b1, dt_b1 = eng.generate_b1_graphed(prompt_ids, max_new_tokens=160)
    tps_b1 = len(gen_b1) / max(dt_b1, 1e-6)
    print(f"\n[LIVE B=1 CUDA-GRAPH {gpu_tag}] {len(gen_b1)} tok in {dt_b1:.3f}s -> {tps_b1:6.1f} tok/s", flush=True)

    # Micro-time full 64-layer CUDA Graph steps
    step_ms: dict[int, float] = {}
    for B in (1, 5, 8, 12):
        eng.capture_graph(B)
        toks_b = [100] * B
        for _ in range(4):
            eng.step_graphed(toks_b, 128)
        torch.cuda.synchronize()
        ts_l = []
        for _ in range(21):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            eng.step_graphed(toks_b, 128)
            e1.record()
            torch.cuda.synchronize()
            ts_l.append(e0.elapsed_time(e1))
        ts_l.sort()
        step_ms[B] = round(ts_l[len(ts_l) // 2], 2)
        print(f"[FULL 64-LAYER CUDA-GRAPH STEP {gpu_tag} B={B:2d}] {step_ms[B]:5.2f} ms", flush=True)

    speed_results: dict[str, Any] = {"b1_tps": round(tps_b1, 1), "step_ms": step_ms, "spec": {}}
    if eng.embed_on_gpu:
        for dk, pld_flag in ((4, False), (7, False), (9, False), (11, False), (7, True), (11, True)):
            tag = f"{'HYB' if pld_flag else 'MTP'}_B{dk+1}"
            _ = eng.generate_fused_mtp_graphed(prompt_ids, max_new_tokens=16, draft_k=dk, use_pld_fastpath=pld_flag)
            gen_sp, dt_sp, st = eng.generate_fused_mtp_graphed(prompt_ids, max_new_tokens=160, draft_k=dk, use_pld_fastpath=pld_flag)
            exact = gen_sp[: len(gen_b1)] == gen_b1[: len(gen_sp)]
            tps_sp = len(gen_sp) / max(dt_sp, 1e-6)
            ms_st = dt_sp * 1000.0 / max(1, st["steps"])
            print(
                f"[LIVE {tag:10s} {gpu_tag}] {tps_sp:6.1f} tok/s | avg={st['avg_tok_per_step']:4.2f} tok/step | "
                f"{ms_st:5.2f} ms/step | pld_steps={st['pld_steps']} | 100%_EXACT={exact}",
                flush=True,
            )
            speed_results["spec"][tag] = {"tps": round(tps_sp, 1), "ms_per_step": round(ms_st, 2), "exact": exact, **st}

    # =========================================================================
    # 2. MULTI-DOMAIN PERPLEXITY (WikiText-2 TEST, HumanEval Code, GSM8K Math)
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
                eng.reset_cache()
                n = len(seq)
                pos = 0
                hs = []
                while pos < n:
                    ch = seq[pos : min(n, pos + 12)]
                    T = len(ch)
                    h_in = eng._embed(torch.tensor(ch, dtype=torch.long))
                    pos_t = torch.arange(pos, pos + T, dtype=torch.long, device=eng.device)
                    hs.append(eng._forward_step_body(h_in, pos_t))
                    pos += T
                full_h = torch.cat(hs, dim=0)
                nh = _qwen35_rmsnorm(full_h[:-1], eng.final_norm_w, eng.eps)
                logits = eng._lm_head_logits(nh).float()
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=eng.device)
                nll += float(F.cross_entropy(logits, tgt, reduction="sum").item())
                ntok += int(tgt.numel())
            ppl = math.exp(nll / ntok)
            print(f"[REAL-CUDA PPL] {name:20s} = {ppl:6.3f} ({len(chunks)}x512 in {time.perf_counter()-ts:.1f}s)", flush=True)
            return round(ppl, 3)

        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
        ppl_results["wikitext2_test"] = eval_split_ppl(
            "WikiText-2 TEST", torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)
        )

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
        # 3. LIVE EXECUTABLE HUMANEVAL (max_new_tokens=512, real Python exec!)
        # =====================================================================
        he_pass = 0
        he_trunc = 0
        t_he = time.perf_counter()
        for idx in range(min(n_humaneval, len(ds_he))):
            row = ds_he[idx]
            prompt = (
                f"<|im_start|>user\nComplete the following Python function. Output ONLY the completed Python code inside a ```python``` block.\n\n"
                f"```python\n{row['prompt']}```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n```python\n{row['prompt']}"
            )
            pids = tok(prompt, add_special_tokens=False).input_ids
            if eng.embed_on_gpu:
                gids, _, _ = eng.generate_fused_mtp_graphed(pids, max_new_tokens=512, draft_k=7, use_pld_fastpath=True)
            else:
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
        print(f"[HUMANEVAL LIVE] {he_pass}/{n_humaneval} ({he_res['pass_at_1']}%) | trunc={he_trunc} | {he_res['sec']}s", flush=True)

        # =====================================================================
        # 4. LIVE GSM8K (max_new_tokens=512, exact final numeric match!)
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
            prompt = (
                f"<|im_start|>user\nSolve this math problem step by step concisely and end with `#### <number>`.\n\n"
                f"{row['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            )
            pids = tok(prompt, add_special_tokens=False).input_ids
            if eng.embed_on_gpu:
                gids, _, _ = eng.generate_fused_mtp_graphed(pids, max_new_tokens=512, draft_k=7, use_pld_fastpath=False)
            else:
                gids, _ = eng.generate_b1_graphed(pids, max_new_tokens=512)
            if len(gids) >= 512:
                gsm_trunc += 1
            pred = _extract_num(tok.decode(gids, skip_special_tokens=True))
            ok = (gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4)
            gsm_pass += int(ok)
        gsm_res = {
            "passed": gsm_pass, "total": n_gsm8k,
            "acc": round(100.0 * gsm_pass / max(1, n_gsm8k), 1),
            "truncated": gsm_trunc, "sec": round(time.perf_counter() - t_gsm, 1),
        }
        print(f"[GSM8K LIVE] {gsm_pass}/{n_gsm8k} ({gsm_res['acc']}%) | trunc={gsm_trunc} | {gsm_res['sec']}s", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend(f"eval_27b_v13_{gpu_tag.lower()}", gpu_tag, dt)
    out = {
        "gpu": gpu_tag,
        "use_overlay": bool(ov is not None),
        "quant_gib": round(eng.quant_bytes / (1024**3), 3),
        "speed": speed_results,
        "ppl": ppl_results,
        "humaneval": he_res,
        "gsm8k": gsm_res,
        "seconds": round(dt, 1),
        "spend": sp,
    }
    res_path = Path(V13_DIR) / f"eval_v13_{gpu_tag.lower()}_{'kl' if ov else '0tr'}.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.function(image=cuda_image, gpu="L40S", cpu=4.0, memory=24576, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l40s(use_pv: bool = True, use_overlay: bool = True, run_quality: bool = True, mtp_mlp_int2: bool = False) -> dict[str, Any]:
    return _eval_v13_body("L40S", use_pv=use_pv, use_overlay=use_overlay, run_quality=run_quality, mtp_mlp_int2=mtp_mlp_int2)


@app.function(image=cuda_image, gpu="L4", cpu=4.0, memory=24576, timeout=1200, volumes={VOL_PATH: VOLUME})
def eval_l4(use_pv: bool = True, use_overlay: bool = True, run_quality: bool = False, mtp_mlp_int2: bool = False) -> dict[str, Any]:
    return _eval_v13_body("L4", use_pv=use_pv, use_overlay=use_overlay, run_quality=run_quality, mtp_mlp_int2=mtp_mlp_int2)


@app.local_entrypoint()
def main(gpu: str = "L40S", use_pv: bool = True, use_overlay: bool = True, run_quality: bool = True, mtp_mlp_int2: bool = False) -> None:
    fn = eval_l40s if gpu.upper() == "L40S" else eval_l4
    res = fn.remote(use_pv=use_pv, use_overlay=use_overlay, run_quality=run_quality, mtp_mlp_int2=mtp_mlp_int2)
    print(json.dumps(res, indent=2))
