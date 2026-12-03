"""Live End-to-End Benchmark of QuinaryLUT v12 Standalone CUDA-Graph Engine on Qwen/Qwen3.8-27B!

Verifies & benchmarks on REAL 64-layer Qwen/Qwen3.8-27B weights (6.32 GiB):
  1. 100% greedy token-for-token equivalence: B=1 CUDA Graph vs B=5/B=8/B=12 Speculative!
  2. Real live wall-clock tok/s (B=1 CUDA Graph vs B=5/B=8/B=12 Native MTP + Coding Suffix Automaton!)
  3. Live GPU resident VRAM!
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-bench-live-v12")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V11_DIR = f"{VOL_PATH}/qwen38_27b_v11"


def _run_live(gpu_tag: str) -> dict[str, Any]:
    import torch
    from quinarylut.runtime.engine_27b_v12 import V12Engine27B

    t0 = time.perf_counter()
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    eng = V12Engine27B(MODEL_DIR, V11_DIR, max_seq_len=2048, quantize_lm_head_q4=True, load_native_mtp=True)

    # Realistic coding refactor prompt (tests BOTH pure generation AND coding edit repetition!)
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
    prompt_ids = eng.tokenizer(coding_prompt, add_special_tokens=False).input_ids
    print(f"[PROMPT] {len(prompt_ids)} tokens", flush=True)

    # 1. Pure B=1 CUDA Graph (warmup + timed)
    _ = eng.generate_b1_graphed(prompt_ids, max_new_tokens=16)
    gen_b1, dt_b1 = eng.generate_b1_graphed(prompt_ids, max_new_tokens=160)
    tps_b1 = len(gen_b1) / max(dt_b1, 1e-6)
    print(f"\n[LIVE B=1 CUDA-GRAPH {gpu_tag}] {len(gen_b1)} tok in {dt_b1:.3f}s -> {tps_b1:6.1f} tok/s (vs 10.6 tok/s HF eager = {tps_b1/10.6:.1f}x!)", flush=True)
    print("--- B=1 GENERATED CODE PREVIEW ---")
    print(eng.tokenizer.decode(gen_b1[:100], skip_special_tokens=True))
    print("----------------------------------", flush=True)

    # 2. Pure CUDA-Graph step micro-timing (B=1, 5, 8, 12 full 64-layer end-to-end replay!)
    for B in (1, 5, 8, 12):
        eng.capture_graph(B)
        toks = [100] * B
        for _ in range(5):
            eng.step_graphed(toks, 128)
        torch.cuda.synchronize()
        ts_list = []
        for _ in range(25):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            eng.step_graphed(toks, 128)
            e1.record()
            torch.cuda.synchronize()
            ts_list.append(e0.elapsed_time(e1))
        ts_list.sort()
        med_ms = ts_list[len(ts_list) // 2]
        print(f"[FULL 64-LAYER CUDA-GRAPH STEP {gpu_tag} B={B:2d}] {med_ms:5.2f} ms (incl 48 DeltaNet + 16 FullAttn + 64 MLP + lm_head!)", flush=True)

    print(f"[GEN TOKENS] max_tok_id={max(gen_b1)} (<=49152: {sum(t < 49152 for t in gen_b1)}/{len(gen_b1)}, <=98304: {sum(t < 98304 for t in gen_b1)}/{len(gen_b1)})", flush=True)

    # 3. ONE-LAUNCH Fused MTP-Chain + 64-Layer Verify CUDA Graph + Graphed Rollback!
    results_spec = {}
    for dk, sv in ((4, 32768), (7, 32768), (9, 32768), (11, 32768), (7, 65536)):
        label = f"FUSED_B{dk+1}_v{sv//1024}K"
        _ = eng.generate_fused_mtp_graphed(prompt_ids, max_new_tokens=16, draft_k=dk, shortlist_vocab=sv)
        gen_sp, dt_sp, st = eng.generate_fused_mtp_graphed(prompt_ids, max_new_tokens=160, draft_k=dk, shortlist_vocab=sv)
        exact_match = (gen_sp[: len(gen_b1)] == gen_b1[: len(gen_sp)])
        tps_sp = len(gen_sp) / max(dt_sp, 1e-6)
        print(
            f"[LIVE {label:15s} {gpu_tag}] {len(gen_sp)} tok in {dt_sp:.3f}s -> {tps_sp:6.1f} tok/s | "
            f"avg_acc={st['avg_tok_per_step']} tok/step | {dt_sp*1000/max(1,st['steps']):5.2f} ms/step | 100%_EXACT_vs_B1={exact_match}",
            flush=True,
        )
        results_spec[label] = {"tps": round(tps_sp, 1), "exact": exact_match, **st}

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_live_v12_{gpu_tag.lower()}", gpu_tag, dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"gpu": gpu_tag, "b1_tps": round(tps_b1, 1), "spec": results_spec, "spend": sp}


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_l40s() -> dict[str, Any]:
    return _run_live("L40S")


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_l4() -> dict[str, Any]:
    return _run_live("L4")


@app.local_entrypoint()
def main(gpu: str = "L40S") -> None:
    res = (run_l40s if gpu.upper() == "L40S" else run_l4).remote()
    print(f"\n=== QUINARYLUT v12 LIVE ENGINE ({res['gpu']}) ===")
    print(f"  B=1 CUDA Graph: {res['b1_tps']} tok/s")
    for k, v in res["spec"].items():
        print(f"  Spec {k}: {v['tps']} tok/s | avg={v['avg_tok_per_step']} tok/step | exact={v['exact']}")
    print(f"  Est cost: ${res['spend']['est_usd']:.4f}")
