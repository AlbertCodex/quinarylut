#!/usr/bin/env python3
"""QuinaryLUT v16 Stable (12 GB Class) & v15.1-HYPER (8 GB Class) — Local Consumer GPU Runner.

Runs 57B `Qwen/Qwen4-35B-A3B` (`.qlut15` single-arena, ALL 256 routed experts on-GPU,
ZERO CPU expert offload!) on consumer NVIDIA GPUs (RTX 4060 8 GB, RTX 3060/4070 12 GB,
RTX 4090 24 GB, L4 / L40S / H200) with `Split-K Zero-Dep` CUDA and zero-RAM `ple_mode="mmap"`.

Quickstart — 12 GB+ GPUs (QuinaryLUT v16 Stable, 10.55 GiB, 0-TRAIN):
    python run_local.py \\
        --hf-ckpt-repo  albert1041/Qwen4-35B-A3B-QuinaryLUT-v16 \\
        --model-dir     /path/to/Qwen4-35B-A3B \\
        --ple-mode      mmap \\
        --max-seq       65536 \\
        --mode          eagle3 --draft-k 3

Quickstart — 8 GB GPUs (QuinaryLUT v15.1-HYPER, 7.38 GiB):
    python run_local.py \\
        --hf-ckpt-repo  albert1041/Qwen4-35B-A3B-QuinaryLUT-v15 \\
        --model-dir     /path/to/Qwen4-35B-A3B \\
        --ple-mode      mmap \\
        --max-seq       16384 \\
        --mode          eagle3 --draft-k 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _auto_pick_ple_mode(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import psutil
        ram_gib = psutil.virtual_memory().total / (1024.0 ** 3)
        if ram_gib >= 56.0:
            return "bf16"
        if ram_gib >= 28.0:
            return "int8"
        return "mmap"
    except Exception:
        return "mmap"


def _resolve_dir(local_dir: str | None, hf_repo: str | None, label: str) -> Path:
    if local_dir:
        p = Path(local_dir).expanduser().resolve()
        if p.exists():
            return p
    if hf_repo:
        from huggingface_hub import snapshot_download
        print(f"[HF] Downloading {label} from {hf_repo} ...", flush=True)
        dl = snapshot_download(repo_id=hf_repo)
        return Path(dl)
    raise SystemExit(
        f"Missing {label}: pass --{'ckpt-dir' if label == 'checkpoint' else 'model-dir'} "
        f"(or --hf-ckpt-repo for automatic HuggingFace download)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="QuinaryLUT v15.1-HYPER Local Consumer GPU Runner")
    ap.add_argument("--model-dir", type=str, default=None, help="Path to base Qwen/Qwen4-35B-A3B directory (tokenizer + PLE safetensors)")
    ap.add_argument("--ckpt-dir", type=str, default=None, help="Path to QuinaryLUT .qlut15 checkpoint directory")
    ap.add_argument("--hf-ckpt-repo", type=str, default=None, help="Optional HF repo to auto-download .qlut15 (e.g. albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)")
    ap.add_argument("--ple-mode", type=str, default="auto", choices=["auto", "mmap", "int8", "bf16"],
                    help="20.5B Layer-1 PLE RAM mode: mmap (0 GiB RAM, 16 GB PCs), int8 (19.3 GiB, 32 GB PCs), bf16 (38.2 GiB, 64 GB PCs)")
    ap.add_argument("--mode", type=str, default="eagle3", choices=["eagle3", "dflash", "b1"],
                    help="Decode engine: eagle3 (Native V4-MTP + EAGLE-3, fastest 100% exact), dflash (experimental 2-pass), or b1")
    ap.add_argument("--draft-k", type=int, default=3, help="Draft length: 3 or 5 for eagle3; 7 for dflash")
    ap.add_argument("--pld", action="store_true", default=True, help="Enable exact lossless Suffix-PLD prompt-lookup acceleration")
    ap.add_argument("--no-pld", dest="pld", action="store_false", help="Disable Suffix-PLD")
    ap.add_argument("--top-k", type=int, default=8, choices=[6, 8], help="Active routed MoE experts per token (8=exact default, 6=Turbo)")
    ap.add_argument("--max-seq", type=int, default=32768, help="Max KV context length (use 8192-16384 for strict 8 GB VRAM, 32768-131072 for 12-24 GB+)")
    ap.add_argument("--xnor-kv", action="store_true", default=True, help="Enable XNOR-ASDC long-context sparse attention")
    ap.add_argument("--no-xnor-kv", dest="xnor_kv", action="store_false")
    ap.add_argument("--max-new-tokens", type=int, default=512, help="Maximum tokens to generate per turn")
    ap.add_argument("--prompt", type=str, default=None, help="Single prompt (non-interactive); omit for interactive chat")
    ap.add_argument("--bench", action="store_true", help="Run a quick local speed + 0-ULP bit-exactness verification")
    args = ap.parse_args()

    import torch
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required to run QuinaryLUT CUDA kernels.")

    ckpt_dir = _resolve_dir(args.ckpt_dir, args.hf_ckpt_repo, "checkpoint")
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else ckpt_dir
    ple_mode = _auto_pick_ple_mode(args.ple_mode)

    gpu_name = torch.cuda.get_device_name(0)
    vram_tot = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    print(f"[QUINARYLUT v15.1-HYPER] GPU={gpu_name} ({vram_tot:.1f} GiB) | ple_mode={ple_mode} | max_seq={args.max_seq}", flush=True)

    t0 = time.perf_counter()
    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=args.max_seq,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        use_xnor_kv=args.xnor_kv,
        xnor_chunks=64,
        load_native_mtp=True,
        eagle3_adapter_path="auto",
        dflash_path="auto",
        mtp_shortlist_k=16384,
        max_spec_b=16,
        splitkv_splits=1 if args.max_seq <= 16384 else 32,
        ple_mode=ple_mode,
        device="cuda",
    )
    if args.top_k != 8 and eng.is_v151_hyper:
        eng.set_active_top_k(args.top_k)

    dt_load = time.perf_counter() - t0
    alloc_gib = torch.cuda.memory_allocated() / (1024.0 ** 3)
    print(
        f"[READY in {dt_load:.2f}s] Active VRAM = {alloc_gib:.3f} GiB | "
        f"DFlash={'ON' if eng.dflash is not None else 'OFF'} | active_top_k={eng.active_top_k}",
        flush=True,
    )

    tok = eng.tokenizer

    def fmt_chat(user_text: str) -> list[int]:
        msgs = [{"role": "user", "content": user_text}]
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return ids if isinstance(ids, list) else list(ids["input_ids"])

    def run_once(pids: list[int]) -> tuple[str, dict]:
        if args.mode == "dflash" and eng.dflash is not None:
            dk = args.draft_k if args.draft_k in (7, 11) else 7
            gen, dt, info = eng.generate_dflash_graphed(
                pids, max_new_tokens=args.max_new_tokens, draft_k=dk, refine=True,
                hybrid_mtp1=False, reset=True, use_pld=args.pld,
            )
            return tok.decode(gen, skip_special_tokens=True), info
        if args.mode == "eagle3":
            dk = min(max(args.draft_k, 1), 5)
            gen, dt, info = eng.generate_mtp_graphed(
                pids, max_new_tokens=args.max_new_tokens, draft_k=dk, reset=True, use_pld=args.pld,
            )
            return tok.decode(gen, skip_special_tokens=True), info
        gen, dt = eng.generate_b1_graphed(pids, max_new_tokens=args.max_new_tokens, reset=True)
        tps = max(len(gen) - 1, 1) / max(dt, 1e-6)
        return tok.decode(gen, skip_special_tokens=True), {"tok_s": round(tps, 1), "avg_tok_per_step": 1.0, "step_ms": round(1000.0 * dt / max(len(gen) - 1, 1), 2)}

    if args.bench:
        pids = fmt_chat("Write a clean Python Red-Black Tree with insert, rotate_left, rotate_right, and search.")
        gb1, dtb1 = eng.generate_b1_graphed(pids, max_new_tokens=192, reset=True)
        b1_tps = max(len(gb1) - 1, 1) / max(dtb1, 1e-6)
        print(f"  [B=1 CUDA Graph] {b1_tps:6.1f} tok/s", flush=True)
        gm, _, im = eng.generate_mtp_graphed(pids, max_new_tokens=192, draft_k=5, reset=True, use_pld=True)
        print(f"  [EAGLE-3 dk5+PLD] {im['tok_s']:6.1f} tok/s | acc={im['avg_tok_per_step']:.2f} | exact={gm == gb1}", flush=True)
        if eng.dflash is not None:
            gd, _, idf = eng.generate_dflash_graphed(pids, max_new_tokens=192, draft_k=7, refine=True, reset=True, use_pld=True)
            print(f"  [HyperDFlash k7 ] {idf['tok_s']:6.1f} tok/s | acc={idf['avg_tok_per_step']:.2f} | exact={gd == gb1}", flush=True)
        return

    if args.prompt:
        text, info = run_once(fmt_chat(args.prompt))
        print(text)
        print(f"\n[{info['tok_s']:.1f} tok/s | acc={info.get('avg_tok_per_step', 1.0):.2f} | step={info.get('step_ms', 0.0):.2f} ms]", file=sys.stderr)
        return

    print("\nInteractive QuinaryLUT v15.1-HYPER Chat (type 'exit' or Ctrl+C to quit)\n")
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        ans, info = run_once(fmt_chat(q))
        print(f"\nQwen4-v15.1-HYPER> {ans}\n")
        print(f"  [{info['tok_s']:.1f} tok/s | acc={info.get('avg_tok_per_step', 1.0):.2f} | step={info.get('step_ms', 0.0):.2f} ms]\n")


if __name__ == "__main__":
    main()
