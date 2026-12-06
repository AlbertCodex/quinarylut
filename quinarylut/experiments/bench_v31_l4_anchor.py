"""Fast 60-second NVIDIA L4 (300 GB/s, 12 GB class) 0-ULP Speed Anchor for 57B v24-OMEGA + v31 Split-K Zero-Dep CUDA + v24-Native EAGLE-3!"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-v31-l4-anchor")


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=4.0,
    memory=65536,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def bench_v31_l4(ckpt_name: str = "qwen4_35b_v24_omega") -> dict[str, Any]:
    import torch

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_dir = Path(f"{VOL_PATH}/{ckpt_name}")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    print(f"[v31 L4 ANCHOR] GPU={gpu_name} | ckpt={ckpt_name}", flush=True)

    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=65536,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=16384,
        device="cuda",
    )
    tok = eng.tokenizer

    def fmt_chat(msg: str) -> list[int]:
        p = tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        return p if isinstance(p, list) else list(p["input_ids"])

    speed_prompts = [
        ("code_rbtree", fmt_chat("Write a clean, complete Python Red-Black Tree with insert, rotate_left, rotate_right, and search.")),
        ("math_proof", fmt_chat("Prove step by step that the sum of cubes 1^3 + ... + n^3 equals (n(n+1)/2)^2, and give a Python verifier.")),
        ("repo_edit", fmt_chat(
            "Refactor the following Python class to add thread-safe locking and LRU eviction, keeping the exact method names:\n"
            "```python\nclass Cache:\n    def __init__(self, cap=128):\n        self.cap = cap\n        self.store = {}\n"
            "    def get(self, key):\n        return self.store.get(key, None)\n"
            "    def put(self, key, val):\n        self.store[key] = val\n```\n"
        )),
    ]
    eng.capture_graph_b1()
    eng.capture_mtp_graphs(draft_k=3)
    eng.capture_mtp_graphs(draft_k=5)

    alloc_gib = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"\n=== [v31 Split-K CUDA + v24-Native EAGLE-3 | {gpu_name} | VRAM={alloc_gib:.3f} GiB @ 64K] ===", flush=True)
    speed_modes: dict[str, Any] = {}
    b1_refs: dict[str, list[int]] = {}
    b1_tps, b1_ms = [], []
    for pname, pids in speed_prompts:
        gb1, dtb1 = eng.generate_b1_graphed(pids, max_new_tokens=200, reset=True)
        b1_refs[pname] = gb1
        ng = max(len(gb1) - 1, 1)
        b1_tps.append(ng / max(dtb1, 1e-6))
        b1_ms.append(1000.0 * dtb1 / ng)
    speed_modes["B1_CUDA_Graph"] = {
        "avg_tok_s": round(sum(b1_tps) / len(b1_tps), 1),
        "peak_tok_s": round(max(b1_tps), 1),
        "avg_acc": 1.0,
        "avg_step_ms": round(sum(b1_ms) / len(b1_ms), 2),
        "exact": True,
    }
    print(f"  [B1_CUDA_Graph      ] avg = {speed_modes['B1_CUDA_Graph']['avg_tok_s']:6.1f} tok/s | step={speed_modes['B1_CUDA_Graph']['avg_step_ms']:.2f} ms", flush=True)

    for label, dk, use_pld in [
        ("EAGLE3_dk3", 3, False),
        ("EAGLE3_dk3_PLD", 3, True),
        ("EAGLE3_dk5", 5, False),
        ("EAGLE3_dk5_PLD", 5, True),
    ]:
        tps_l, acc_l, ms_l, per_p = [], [], [], {}
        all_ex = True
        for pname, pids in speed_prompts:
            go, _, inf = eng.generate_mtp_graphed(pids, max_new_tokens=200, draft_k=dk, reset=True, use_pld=use_pld)
            all_ex = all_ex and (go == b1_refs[pname])
            tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
            per_p[pname] = inf["tok_s"]
        speed_modes[label] = {
            "avg_tok_s": round(sum(tps_l) / len(tps_l), 1),
            "peak_tok_s": round(max(tps_l), 1),
            "avg_acc": round(sum(acc_l) / len(acc_l), 2),
            "avg_step_ms": round(sum(ms_l) / len(ms_l), 2),
            "exact": all_ex,
            "per_prompt_tok_s": per_p,
        }
        print(
            f"  [{label:19s}] avg = {speed_modes[label]['avg_tok_s']:6.1f} tok/s (peak {speed_modes[label]['peak_tok_s']:6.1f}) | "
            f"acc={speed_modes[label]['avg_acc']:.2f} | step={speed_modes[label]['avg_step_ms']:.2f} ms | exact={all_ex}",
            flush=True,
        )

    eng.set_active_top_k(6)
    for t6_lbl, t6_dk in (("Top6_EAGLE3_dk3_PLD", 3), ("Top6_EAGLE3_dk5_PLD", 5)):
        tps_l, acc_l, ms_l = [], [], []
        for pname, pids in speed_prompts:
            _, _, inf = eng.generate_mtp_graphed(pids, max_new_tokens=200, draft_k=t6_dk, reset=True, use_pld=True)
            tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
        speed_modes[t6_lbl] = {
            "avg_tok_s": round(sum(tps_l) / len(tps_l), 1),
            "peak_tok_s": round(max(tps_l), 1),
            "avg_acc": round(sum(acc_l) / len(acc_l), 2),
            "avg_step_ms": round(sum(ms_l) / len(ms_l), 2),
            "exact": False,
        }
        print(
            f"  [{t6_lbl:19s}] avg = {speed_modes[t6_lbl]['avg_tok_s']:6.1f} tok/s (peak {speed_modes[t6_lbl]['peak_tok_s']:6.1f}) | "
            f"acc={speed_modes[t6_lbl]['avg_acc']:.2f} | step={speed_modes[t6_lbl]['avg_step_ms']:.2f} ms",
            flush=True,
        )
    eng.set_active_top_k(8)

    out = {
        "gpu": gpu_name,
        "ckpt": ckpt_name,
        "vram_allocated_gib": round(alloc_gib, 3),
        "speed": speed_modes,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    (ckpt_dir / "v31_speed_l4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE in {out['total_sec']:.1f}s] Saved /vol/{ckpt_name}/v31_speed_l4.json!", flush=True)
    return out


@app.local_entrypoint()
def main(ckpt_name: str = "qwen4_35b_v24_omega"):
    res = bench_v31_l4.remote(ckpt_name=ckpt_name)
    print(json.dumps(res, indent=2))
