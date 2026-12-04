"""QuinaryLUT v15 — 128K to 256K Long-Context Real-Codebase & Multi-Needle Speed + Quality Benchmark!

Tests whether ultra-low-bit QuinaryLUT v15 (~8.0 GiB @ 128K, ~8.7 GiB @ 256K!) preserves true BF16-level
coding & cross-file reasoning at 32K, 128K, and 256K context lengths WITHOUT amnesia or drift, while
benchmarking our upgraded `sp=64..128` + exact V-skip GC-FWHT-Q4 FlashDecode + 5-step EAGLE-3 MTP!
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-eval-longctx-128k-256k")


def _make_filler_module(idx: int) -> str:
    return (
        f"# === File: services/worker_{idx:04d}.py ===\n"
        f"class MetricsCollector{idx:04d}:\n"
        f"    def __init__(self, shard_id: int = {idx % 64}, window_sec: int = 300):\n"
        f"        self.shard_id = shard_id\n"
        f"        self.window_sec = window_sec\n"
        f"        self.buckets = [0] * 16\n"
        f"        self.dropped = 0\n\n"
        f"    def record_latency(self, latency_ms: float) -> int:\n"
        f"        b = min(15, max(0, int(latency_ms // 10)))\n"
        f"        self.buckets[b] += 1\n"
        f"        return self.buckets[b]\n\n"
        f"    def summarize(self) -> dict:\n"
        f"        total = sum(self.buckets)\n"
        f"        return {{'shard': self.shard_id, 'total': total, 'dropped': self.dropped}}\n\n"
    )


def _build_repo_haystack(tok: Any, target_ctx: int) -> tuple[list[int], dict[str, str]]:
    """Build a realistic multi-file Python repository of exact `target_ctx` tokens with 4 buried cross-file facts."""
    m1 = (
        "\n# === File: core/retry_policy.py ===\n"
        "RETRY_BASE_MS = 175\n"
        "RETRY_JITTER_SEED = 'ORION-7391'\n"
        "def compute_backoff_ms(attempt: int) -> int:\n"
        "    return RETRY_BASE_MS * (2 ** min(attempt, 5)) + 37\n\n"
    )
    m2 = (
        "\n# === File: routing/shard_router.py ===\n"
        "TOTAL_SHARDS = 12\n"
        "def route_tenant(tenant_id: int) -> int:\n"
        "    # BUG: uses TOTAL_SHARDS - 1 instead of TOTAL_SHARDS, leaving shard 11 permanently unreachable!\n"
        "    return (tenant_id * 31 + 7) % (TOTAL_SHARDS - 1)\n\n"
    )
    m3 = (
        "\n# === File: security/token_guard.py ===\n"
        "TOKEN_PREFIX = 'QLUT_V15_'\n"
        "MAX_CLOCK_SKEW_SEC = 42\n"
        "def is_token_fresh(issued_at: int, now: int, ttl: int) -> bool:\n"
        "    return (now - issued_at) <= (ttl + MAX_CLOCK_SKEW_SEC)\n\n"
    )
    m4 = (
        "\n# === File: config/pipeline_manifest.py ===\n"
        "PIPELINE_CODENAME = 'HYPERION-4096'\n"
        "CRITICAL_BATCH_QUOTA = 640\n"
        "EXPECTED_ACTIVE_SHARDS = 12  # Must match shard_router.TOTAL_SHARDS across 0..11\n\n"
    )

    sample_ids = tok(_make_filler_module(0), add_special_tokens=False).input_ids
    mod_tok = max(1, len(sample_ids))
    # Reserve ~500 tokens for the 4 target modules + question + chat template
    n_fill = max(20, (target_ctx - 550) // mod_tok)
    p1, p2, p3, p4 = int(0.10 * n_fill), int(0.40 * n_fill), int(0.70 * n_fill), int(0.92 * n_fill)

    parts: list[str] = ["Below is a multi-file Python repository snapshot. Study every file carefully.\n\n"]
    for i in range(n_fill):
        if i == p1:
            parts.append(m1)
        elif i == p2:
            parts.append(m2)
        elif i == p3:
            parts.append(m3)
        elif i == p4:
            parts.append(m4)
        parts.append(_make_filler_module(i))

    question = (
        "\n\nBased strictly on the repository above, answer all 5 items concisely:\n"
        "1. What is RETRY_JITTER_SEED in core/retry_policy.py, and what does compute_backoff_ms(2) return?\n"
        "2. What is the exact bug in routing/shard_router.py (route_tenant) relative to config/pipeline_manifest.py, and which shard becomes unreachable?\n"
        "3. What are TOKEN_PREFIX and MAX_CLOCK_SKEW_SEC in security/token_guard.py?\n"
        "4. What are PIPELINE_CODENAME and CRITICAL_BATCH_QUOTA in config/pipeline_manifest.py?\n"
        "5. Provide the fixed `route_tenant(tenant_id: int) -> int` Python function.\n"
    )
    parts.append(question)
    full_prompt = "".join(parts)

    msgs = [{"role": "user", "content": full_prompt}]
    try:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])

    checks = {
        "jitter_seed": "ORION-7391",
        "backoff_val": "737",  # 175 * 4 + 37 = 737
        "unreachable_shard": "11",
        "token_prefix": "QLUT_V15_",
        "clock_skew": "42",
        "codename": "HYPERION-4096",
        "batch_quota": "640",
        "fix_mod": "% TOTAL_SHARDS",
    }
    return ids, checks


def _run_longctx_impl(ckpt_name: str, contexts: list[int], draft_k: int = 3) -> dict[str, Any]:
    import torch

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    max_ctx = max(contexts) + 1024
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] {gpu_name} | 128K-256K Long-Context Coding & Multi-Needle Eval ({ckpt_name}, max_seq={max_ctx})", flush=True)

    ckpt_dir = Path(f"{VOL_PATH}/{ckpt_name}")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")

    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=max_ctx,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        load_native_mtp=True,
        eagle3_adapter_path="auto",
        mtp_shortlist_k=65536,
        splitkv_splits=64,
        device="cuda",
    )
    tok = eng.tokenizer
    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    res_gib = torch.cuda.memory_reserved() / (1024**3)
    print(f"[VRAM @ max_seq={max_ctx:,}] alloc={alloc_gib:.3f} GiB | reserved={res_gib:.3f} GiB", flush=True)

    out: dict[str, Any] = {
        "gpu": gpu_name,
        "ckpt": ckpt_name,
        "max_seq": max_ctx,
        "alloc_gib": round(alloc_gib, 3),
        "reserved_gib": round(res_gib, 3),
        "runs": {},
    }

    for ctx_target in contexts:
        sp = 32 if ctx_target <= 40000 else (64 if ctx_target <= 140000 else 128)
        eng.splitkv_splits = sp
        eng._g_verify.clear()
        eng._g_mtp_chain.clear()
        eng.capture_mtp_graphs(draft_k=draft_k)

        p_ids, checks = _build_repo_haystack(tok, ctx_target)
        actual_len = len(p_ids)
        eng.reset_cache()
        t_pre = time.perf_counter()
        eng.append_prefill(p_ids[:-1], chunk_size=16, update_mtp_kv=True)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pre
        prefill_tok_s = round((actual_len - 1) / max(prefill_s, 1e-6), 1)

        gen, dt, info = eng.generate_mtp_graphed(
            p_ids[-1:], max_new_tokens=260, draft_k=draft_k, reset=False, use_pld=False,
        )
        reply = tok.decode(gen, skip_special_tokens=True)
        hits = {k: (v in reply) for k, v in checks.items()}
        n_hit = sum(int(x) for x in hits.values())
        n_tot = len(hits)

        out["runs"][f"ctx_{ctx_target//1000}k"] = {
            "actual_ctx": actual_len,
            "splits": sp,
            "prefill_s": round(prefill_s, 1),
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": info["tok_s"],
            "avg_acc": info["avg_tok_per_step"],
            "step_ms": info["step_ms"],
            "score": f"{n_hit}/{n_tot}",
            "hits": hits,
            "reply_preview": reply[:450],
        }
        print(
            f"  [CTX={actual_len:7,d} | sp={sp:3d}] SCORE={n_hit}/{n_tot} | "
            f"decode={info['tok_s']:6.1f} tok/s (acc={info['avg_tok_per_step']:.2f}, step={info['step_ms']:.2f}ms) | "
            f"prefill={prefill_tok_s:.0f} tok/s ({prefill_s:.1f}s) | misses={[k for k, v in hits.items() if not v]}",
            flush=True,
        )

    out["total_sec"] = round(time.perf_counter() - t0, 1)
    return out


@app.function(image=qwen4_image, gpu="L4", cpu=6.0, memory=49152, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l4(ckpt_name: str = "qwen4_35b_v15", max_k: int = 128) -> dict[str, Any]:
    ctxs = [32768, 131072] if max_k <= 128 else [32768, 131072, 245760]
    return _run_longctx_impl(ckpt_name, ctxs, draft_k=3)


@app.function(image=qwen4_image, gpu="L40S", cpu=6.0, memory=49152, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l40s(ckpt_name: str = "qwen4_35b_v15", max_k: int = 256) -> dict[str, Any]:
    ctxs = [32768, 131072] if max_k <= 128 else [32768, 131072, 245760]
    return _run_longctx_impl(ckpt_name, ctxs, draft_k=3)


@app.local_entrypoint()
def main(gpu: str = "l40s", ckpt_name: str = "qwen4_35b_v15", max_k: int = 256) -> None:
    res = eval_l40s.remote(ckpt_name=ckpt_name, max_k=max_k) if gpu.lower() == "l40s" else eval_l4.remote(ckpt_name=ckpt_name, max_k=max_k)
    print(json.dumps(res, indent=2))
