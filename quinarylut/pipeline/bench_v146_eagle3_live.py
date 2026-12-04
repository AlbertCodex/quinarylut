"""QuinaryLUT v14.6 — Live CUDA-Graphed EAGLE-3 MTP + GC-FWHT-Q4 + Suffix-PLD Verification & Speed Benchmark!

Verifies 100% greedy bit-exactness (B=1 == Native MTP == EAGLE-3 v14.6 == EAGLE-3+PLD at dk=2..5)
and measures real end-to-end live `tok/s` on L4 (dev) and L40S (final) across math, coding, prose,
code refactoring, and 32K long-context NIAH!
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-bench-v146-live")


def _run_bench_impl(run_32k: bool = True, ckpt_name: str = "qwen4_35b_v14_kl") -> dict[str, Any]:
    import torch

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] {gpu_name} | QuinaryLUT Live EAGLE-3 + GC-FWHT-Q4 Benchmark ({ckpt_name})", flush=True)

    ckpt_dir = Path(f"{VOL_PATH}/{ckpt_name}")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")

    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=36864 if run_32k else 4096,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        load_native_mtp=True,
        eagle3_adapter_path="auto",
        mtp_shortlist_k=65536,
        ple_mode="mmap",
        device="cuda",
    )
    tok = eng.tokenizer
    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    assert eng.eagle3_enabled, "Expected eagle3_mtp_v146.pt to load!"

    def fmt_chat(prompt: str) -> list[int]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return ids if isinstance(ids, list) else list(ids["input_ids"])

    # Strictly held-out prompts (never in EAGLE-3 training set!)
    prompts = {
        "math": fmt_chat(
            "Solve step by step. Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
            "List every factor pair and compute the sum of all valid n."
        ),
        "coding": fmt_chat(
            "Write a clean Python implementation of a Red-Black Tree with insert, search, and in-order traversal, "
            "including left/right rotations and fixup."
        ),
        "prose": fmt_chat(
            "Explain how speculative decoding, KV-cache quantization, and hybrid DeltaNet-Attention architectures "
            "combine to accelerate long-context LLM inference on memory-bandwidth-bound GPUs."
        ),
        "refactor": fmt_chat(
            "Refactor the following Python class to add async batching, exponential backoff retries, and structured metrics, "
            "keeping every existing method signature and field name intact:\n\n"
            "```python\n"
            "class StorageClient:\n"
            "    def __init__(self, endpoint: str, timeout_s: float = 5.0, max_retries: int = 3):\n"
            "        self.endpoint = endpoint\n"
            "        self.timeout_s = timeout_s\n"
            "        self.max_retries = max_retries\n"
            "        self.stats = {'reads': 0, 'writes': 0, 'errors': 0}\n\n"
            "    def get_record(self, namespace: str, key: str) -> bytes | None:\n"
            "        self.stats['reads'] += 1\n"
            "        return self._fetch(namespace, key)\n\n"
            "    def put_record(self, namespace: str, key: str, payload: bytes) -> bool:\n"
            "        self.stats['writes'] += 1\n"
            "        return self._store(namespace, key, payload)\n"
            "```\n"
        ),
    }

    MAX_NEW = 220
    results: dict[str, Any] = {
        "gpu": gpu_name,
        "alloc_gib": round(alloc_gib, 3),
        "eagle3_mib": round(eng.eagle3_bytes / (1024**2), 2),
        "exact_checks": {},
        "benchmarks": {},
    }

    # 1. Generate B=1 exact ground-truth references
    print("\n--- [1] B=1 CUDA-Graph Exact Ground Truth ---", flush=True)
    refs: dict[str, list[int]] = {}
    b1_speeds: dict[str, float] = {}
    for name, pids in prompts.items():
        gen_b1, dt_b1 = eng.generate_b1_graphed(pids, max_new_tokens=MAX_NEW, reset=True)
        tok_s = round(max(len(gen_b1) - 1, 1) / max(dt_b1, 1e-6), 1)
        refs[name] = gen_b1
        b1_speeds[name] = tok_s
        print(f"  [B=1 | {name:8s}] {len(gen_b1):3d} tok | {tok_s:6.1f} tok/s", flush=True)
    results["b1_tok_s"] = b1_speeds

    # 2. A/B Sweep: Native v14.5 vs EAGLE-3 v14.6 across dk = 2, 3, 4, 5 (+ PLD on dk=4)
    configs = [
        ("Native_dk2", False, 2, False),
        ("EAGLE3_dk2", True, 2, False),
        ("EAGLE3_dk3", True, 3, False),
        ("EAGLE3_dk4", True, 4, False),
        ("EAGLE3_dk5", True, 5, False),
        ("EAGLE3_dk4_PLD4", True, 4, True),
    ]

    all_exact = True
    for cname, use_e3, dk, use_pld in configs:
        eng.set_eagle3_enabled(use_e3)
        eng.capture_mtp_graphs(draft_k=dk)
        print(f"\n--- [2] {cname} (eagle3={use_e3}, dk={dk}, pld={use_pld}) ---", flush=True)
        cfg_res: dict[str, Any] = {}
        speeds = []
        accs = []
        for name, pids in prompts.items():
            gen, dt, info = eng.generate_mtp_graphed(
                pids, max_new_tokens=MAX_NEW, draft_k=dk, reset=True,
                use_pld=use_pld, pld_min_ngram=4,
            )
            exact = (gen == refs[name])
            if not exact:
                all_exact = False
                first_diff = next((i for i, (a, b) in enumerate(zip(gen, refs[name])) if a != b), min(len(gen), len(refs[name])))
                print(f"  [MISMATCH!!] {cname} | {name} first_diff={first_diff} len={len(gen)} vs {len(refs[name])}", flush=True)
            cfg_res[name] = {
                "exact": exact,
                "tok_s": info["tok_s"],
                "avg_acc": info["avg_tok_per_step"],
                "step_ms": info["step_ms"],
                "pld_steps": info["pld_steps"],
            }
            speeds.append(info["tok_s"])
            accs.append(info["avg_tok_per_step"])
            print(
                f"  [{cname:15s} | {name:8s}] exact={exact} | {info['tok_s']:6.1f} tok/s | "
                f"acc={info['avg_tok_per_step']:.2f} | step={info['step_ms']:5.2f}ms | pld={info['pld_steps']}",
                flush=True,
            )
        mean_spd = round(sum(speeds) / len(speeds), 1)
        mean_acc = round(sum(accs) / len(accs), 2)
        mc_spd = round((cfg_res["math"]["tok_s"] + cfg_res["coding"]["tok_s"]) / 2.0, 1)
        cfg_res["mean_tok_s"] = mean_spd
        cfg_res["mean_math_coding_tok_s"] = mc_spd
        cfg_res["mean_acc"] = mean_acc
        results["benchmarks"][cname] = cfg_res
        print(f"  ==> {cname:15s} MEAN={mean_spd:.1f} tok/s (math+coding={mc_spd:.1f} tok/s, avg_acc={mean_acc:.2f})", flush=True)

    results["all_100pct_bit_exact"] = all_exact

    # 3. 32K Long-Context NIAH + EAGLE-3 v14.6 Split-KV Speed!
    if run_32k:
        print("\n--- [3] 32K Long-Context NIAH + EAGLE-3 v14.6 + GC-FWHT-Q4 (splitkv=32 + V-skip, dk=3) ---", flush=True)
        eng.set_eagle3_enabled(True)
        eng.splitkv_splits = 32
        eng._g_verify.clear()
        eng._g_mtp_chain.clear()
        eng.capture_mtp_graphs(draft_k=3)

        filler = (
            "The distributed telemetry collector records packet latency histograms, ring-buffer occupancy, "
            "and checkpoint serialization overhead across worker nodes during nightly verification runs. "
        )
        needle = "\nCRITICAL SYSTEM PASSKEY: The launch verification code for Orion-9 is 7482916.\n"
        f_ids = tok(filler, add_special_tokens=False).input_ids
        n_ids = tok(needle, add_special_tokens=False).input_ids
        half = (32000 - len(n_ids) - 80) // (2 * len(f_ids))
        body_ids = f_ids * half + n_ids + f_ids * half
        q_ids = tok(
            "\n\nBased strictly on the text above, what is the launch verification code for Orion-9? "
            "Explain where it appears and verify each digit.",
            add_special_tokens=False,
        ).input_ids
        p32_ids = body_ids + q_ids
        gen32, dt32, info32 = eng.generate_mtp_graphed(p32_ids, max_new_tokens=96, draft_k=3, reset=True, use_pld=False)
        txt32 = tok.decode(gen32, skip_special_tokens=True)
        hit32 = "7482916" in txt32
        results["niah_32k"] = {
            "ctx_len": len(p32_ids),
            "hit": hit32,
            "tok_s": info32["tok_s"],
            "avg_acc": info32["avg_tok_per_step"],
            "step_ms": info32["step_ms"],
            "reply_head": txt32[:180],
        }
        print(
            f"  [32K NIAH | ctx={len(p32_ids):,}] HIT={hit32} | {info32['tok_s']:.1f} tok/s | "
            f"acc={info32['avg_tok_per_step']:.2f} | step={info32['step_ms']:.2f}ms",
            flush=True,
        )

    results["total_sec"] = round(time.perf_counter() - t0, 1)
    if "L40S" in gpu_name:
        (ckpt_dir / "bench_v15_l40s.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        VOLUME.commit()
    print(f"\n[DONE] all_bit_exact={all_exact} | total={results['total_sec']:.1f}s", flush=True)
    return results


@app.function(image=qwen4_image, gpu="L4", cpu=6.0, memory=49152, timeout=900, volumes={VOL_PATH: VOLUME})
def bench_l4(run_32k: bool = True, ckpt_name: str = "qwen4_35b_v14_kl") -> dict[str, Any]:
    return _run_bench_impl(run_32k=run_32k, ckpt_name=ckpt_name)


@app.function(image=qwen4_image, gpu="L40S", cpu=6.0, memory=49152, timeout=900, volumes={VOL_PATH: VOLUME})
def bench_l40s(run_32k: bool = True, ckpt_name: str = "qwen4_35b_v14_kl") -> dict[str, Any]:
    return _run_bench_impl(run_32k=run_32k, ckpt_name=ckpt_name)


@app.local_entrypoint()
def main(gpu: str = "l4", run_32k: bool = True, ckpt_name: str = "qwen4_35b_v14_kl") -> None:
    if gpu.lower() == "l40s":
        res = bench_l40s.remote(run_32k=run_32k, ckpt_name=ckpt_name)
    else:
        res = bench_l4.remote(run_32k=run_32k, ckpt_name=ckpt_name)
    print(json.dumps(res, indent=2))
