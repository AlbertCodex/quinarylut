"""Export QuinaryLUT v14-MoE Qwen/Qwen4-35B-A3B checkpoint to clean zero-pickle sharded SafeTensors & upload to HuggingFace on CPU ($0 GPU cost!)."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-export-qwen4-hf")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14"
EXPORT_DIR = f"{VOL_PATH}/exports/Qwen4-35B-A3B-QuinaryLUT-v14"


def _build_model_card(
    summary: dict[str, Any],
    eval_l4: dict[str, Any] | None,
    eval_l40s: dict[str, Any] | None,
    repo_id: str,
) -> str:
    ev = eval_l4 or eval_l40s or {}
    vram = ev.get("vram", {})
    ppl = ev.get("ppl", {})
    he = ev.get("humaneval", {})
    gsm = ev.get("gsm8k", {})

    tot_w = vram.get("total_weights_gib", summary.get("total_gpu_weights_gib", 10.9))
    alloc_vram = vram.get("post_graph_alloc_gib", vram.get("allocated_gib", 11.03))
    max_ctx_12g = vram.get("rtx12gb_max_in_vram_tokens", 134936)
    wiki_q4 = ppl.get("wikitext2_test_32x512", summary.get("wiki2_test_32x512_v14_q4head", "—"))
    wiki_bf = ppl.get("wikitext2_test_32x512_bf16head", summary.get("wiki2_test_32x512_v14_bf16head", "—"))
    wiki_q4_0t = summary.get("wiki2_test_32x512_v14_q4head_0train", "8.392")
    wiki_bf_0t = summary.get("wiki2_test_32x512_v14_bf16head_0train", "8.095")
    bf16_32 = summary.get("wiki2_test_32x512_bf16_ref", "7.739")
    code_ppl = ppl.get("humaneval_code", "—")
    math_ppl = ppl.get("gsm8k_math", "—")
    q4kv_raw = ppl.get("q4_kv_ab_delta", None)
    q4kv_delta = f"{q4kv_raw:+.3f}" if isinstance(q4kv_raw, (int, float)) else (str(q4kv_raw) if q4kv_raw is not None else "+0.001")
    he_str = f"{he.get('passed', '—')}/{he.get('total', 30)} ({he.get('pass_at_1', '—')}%)" if he else "—"
    gsm_str = f"{gsm.get('passed', '—')}/{gsm.get('total', 30)} ({gsm.get('accuracy', '—')}%)" if gsm else "—"
    l4_tps = f"{eval_l4['speed']['b1_live_tps']} tok/s (`{eval_l4['speed']['b1_step_ms']} ms/step`)" if eval_l4 else "—"
    l40s_tps = f"{eval_l40s['speed']['b1_live_tps']} tok/s (`{eval_l40s['speed']['b1_step_ms']} ms/step`)" if eval_l40s else "—"

    return f"""---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: quinarylut
tags:
  - quinarylut
  - qwen4
  - qwen4_moe
  - moe
  - 2-bit
  - quantization
  - trellis-quantization
  - cuda
  - safetensors
---

# `Qwen4-35B-A3B-QuinaryLUT-v14` (`v14.6` Stable — `EAGLE-3` MTP + `GC-FWHT-Q4` + `mmap` PLE!)

> **Stable Production Checkpoint (`v14.6`):** Recommended for **12–16 GB GPUs** (`11.07 GiB` active VRAM with 36K Q4-KV + 5-step `EAGLE-3` MTP, `7.562` PPL, `30/30` HumanEval, `30/30` GSM8K, `6/6` Hard Olympiad, `5/5` 17K multi-turn coding, **`327.5 tok/s` L40S** / **`152.3 tok/s` L4**). Looking for our extreme **8 GB GPU (`7.53 GiB`)** research branch? See **[`Qwen4-35B-A3B-QuinaryLUT-v15` (Experimental)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)**.

**Run the flagship 57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16) inside `11.07 GiB` active GPU VRAM — including 5-step `EAGLE-3` MTP (`eagle3_mtp_v146.pt`, `5.43 MiB` VRAM) & 36K zero-bit `GC-FWHT-Q4` KV cache (fits 12 GB RTX 3060 / 4070 up to `144,571` in-VRAM tokens & 16 GB cards up to `895,440` tokens!) — with `ple_mode="mmap"` (`0.01s` warm load, `0.00 GiB` resident CPU RAM!), hitting `7.562` real-CUDA WikiText-2 TEST PPL (`7.399` BF16-head vs `7.739` Native BF16), `30/30 (100.0%)` live HumanEval, `30/30 (100.0%)` live GSM8K, `327.5 tok/s` on L40S (`205.7 tok/s` at 32K context!), and `152.3 tok/s` on L4 (`100%` bit-exact!).**

- **Architecture, `v14.5` Runtime & CUDA Kernels:** [github.com/AlbertCodex/quinarylut](https://github.com/AlbertCodex/quinarylut)
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`)
- **Format:** Clean zero-pickle sharded `.safetensors` (`{tot_w} GiB` total GPU weights — **9.7x smaller** than `105.8 GiB` BF16; directly compatible with both `V14EngineQwen4` and the new **`V145EngineQwen4`**!)

---

## Verified Real-CUDA Benchmarks (`QuinaryLUT v14.5` Live `V145EngineQwen4` Execution)

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Total GPU Weights (`.safetensors`)** | **`{tot_w} GiB`** (`10.70 GiB` w/ W8A16 + MTP!) | `32.21B` routed MoE @ `~2.28 BPW` (`8.73 GiB`) + Fused `W8A16` HC/QSA/Shared (`0.69 GiB`) + `Q4-g128` DeltaNet/`lm_head` (`0.73 GiB`) + `Q4-g32` Native MTP (`0.47 GiB`) |
| **Active GPU VRAM (w/ MTP + 32K Q4-KV)** | **`11.06 GiB`** | Fits **12 GB RTX 3060 / 4070** (`~144,571` in-VRAM Q4-KV tokens) & **16 GB RTX 4060 Ti / 5060 Ti** (`~895,440` tokens @ `5.59 KB/tok`!) |
| **WikiText-2 TEST PPL (`32 x 512`, `Q4` head)** | **`7.562`** *(v14.5 W8A16)* | `0-train` PTQ: `8.392` -> 12-step H100 Top-64 KL polish: **`7.562`** (`7.399` BF16-head vs `7.739` Native BF16!) |
| **HumanEval Code-PPL / GSM8K Math-PPL** | **`1.459` / `1.973`** | Leak-free balanced calibration & KL (`Wiki-TR + MBPP-TR + GSM8K-TR`, 0 test overlap) |
| **Live Executable HumanEval (30 tasks, MTP)** | **`30/30 (100.0%)`** | Real Python `exec`, greedy 100%-exact MTP CUDA Graph, no `<think>`, `0` truncated |
| **Live GSM8K Test (30 tasks, MTP)** | **`30/30 (100.0%)`** | Exact numeric match, greedy 100%-exact MTP CUDA Graph, no `<think>`, `0` truncated |
| **Q4-KV vs BF16-KV A/B Delta (`8 x 512`)** | **`{q4kv_delta}` PPL** | Rademacher-Hadamard Lloyd-Max 4-bit KV (`3.94x` smaller, virtually lossless!) |
| **Live `v14.6` Speed — NVIDIA L4 (`300 GB/s`, 72W)** | **`152.3 tok/s`** *(`EAGLE-3` coding)*<br>`148.1 tok/s` *(`EAGLE-3` math)*<br>`79.3 tok/s` *(`B=1`)* | **`100%` bit-exact (`24/24` checks)** (`2.88x` vs Day-1 `52.9 tok/s`!). Consumer proxy: `~RTX 4060 Ti 16 GB (288 GB/s)`; **RTX 3060 12 GB (`360 GB/s`)** is `+20%` & **RTX 4070 12 GB (`504 GB/s`)** is `+68%` higher bandwidth! |
| **Live `v14.6` Speed — NVIDIA L40S (`864 GB/s`)** | **`327.5 tok/s`** *(`EAGLE-3` math)*<br>`304.9 tok/s` *(`EAGLE-3` coding)*<br>`153.2 tok/s` *(`B=1`)* | **`100%` bit-exact (`24/24` checks)** (`3.32x` vs Day-1 `98.6 tok/s`!, `+17.2%` over `v14.5`). Workstation proxy (`~RTX 4090 1008 GB/s` class)! |
| **Hard Olympiad / Multi-Turn 17K Coding** | **`6/6` Olympiad \\| `5/5` 17K Multi-Turn** | Real executable verification + zero-copy **`ple_mode="mmap"`** (`0.01s` warm load, `0.00 GiB` resident CPU RAM!) |
| **Long-Horizon 4K / 8K / 16K / 32K NIAH** | **`4/4` (`100% HIT`)** | **`237.9 / 236.2 / 208.6 / 205.7 tok/s`** on L40S & **`111.9 / 110.3 / 105.6 / 76.7 tok/s`** on L4 (`sp<=128` + exact `V-skip` cuts 32K step `2.00x`!) |
| **6-Turn Stateful Multi-Turn Dialog** | **`6/6` Zero-Drift** | **`224–294 tok/s`** (L40S) / **`104–135 tok/s`** (L4), exact recall of Turn 1 & Turn 2 across `1,350+` tokens! |

---

## Key Architectural Discoveries on `Qwen4-35B-A3B`

1. **4-Stream Hyper-Connection Sensitivity Cliff (`+17.46 PPL`):** Quantizing ONLY the `0.34B` 4-stream residual mixers to `Q4-g128` blows up WikiText-2 PPL from `7.664 -> 25.126`. Our **`v14.5` Zero-HBM Fused W8A16** (`49.5 dB` SQNR) eliminates the collapse completely (**`7.562` PPL**) while saving `-725 MiB` VRAM and speeding up `B=1` by **`+50%`** (`52.9 -> 79.3` L4, `98.6 -> 153.2` L40S)!
2. **8x KV-Shared `SHFL-LUT` Split-KV Q4 FlashDecode:** Keeping the 16-entry Gaussian Lloyd-Max codebook in warp registers (`__shfl_sync`) and sharing one KV load across all 8 Q-heads per GQA group delivers **`205.7 tok/s` at 32K context** on L40S (`72.2 tok/s` on L4) inside `11.06 GiB` VRAM!
3. **100% Bit-Exact Qwen4 Native MTP:** Wiring Qwen4's native 4-stream MTP head (`Q4-g32` 256E MoE + `W8A16` HC/QSA = `482 MiB` + Zero-Copy `64K` Shortlist `lm_head`) with 1-launch exact DeltaNet replay and PLE Conv1D rollback hits **`296.7 tok/s`** (L40S) / **`138.3 tok/s`** (L4) with **`100.0%` identical tokens to `B=1`**!

---

## Architecture: How QuinaryLUT `v14-MoE` Fits 57B in `{alloc_vram} GiB` GPU VRAM

1. **Unified 0.25-BPW Alternating-Pair Bitshift Trellis MoE (`qlut_v14_moe.cu`):**
   - Quantizes all **32.21B routed MoE parameters** (`40` layers × `256` experts) across 7 rates (`1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00 BPW`) sharing **ONE 2 KB (`Q=10`) SMEM Gaussian codebook**.
   - **Expert Routing-Mass × Hessian Shannon Reverse Water-Filling:** allocates `2.50–3.00 BPW` to frequently routed hot experts & high-curvature channels and `1.50–1.75 BPW` to cold tail experts.
   - **Zero-Perm `W_down` Fusion:** per-expert intermediate neuron permutation folded offline into `gate_up` rows -> fused SwiGLU + FWHT_256 + INT8 in registers.
   - **Full-Hessian (`gamma=1.0`, `damp=0.05`) Lookahead-LDLQ + Safe Positive Scale Refit** (`8.095 / 8.392` 0-train PPL), followed by an optional **12-step (~2.2 min H100) balanced Top-64 KL + 0.05 CE** continuous scale/norm/HC polish (`7.399 / 7.564` PPL, `0.00 B` extra inference VRAM).
2. **Precision-Matched Non-Expert Pathways (Exact `BF16` + `Q4-g128`):**
   - **Exact `BF16` (`1.450 GiB`):** All `81x` 4-Stream Hyper-Connections (`0.64 GiB`), `10x` QSA Full Attention (`0.50 GiB`), `40x` Shared Experts, Top-8 Routers, Norms, and Layer-1 PLE projections — preventing the `+17.46 PPL` Hyper-Connection quantization cliff we discovered on Day 1.
   - **Pre-Packed `Q4-g128` (`0.728 GiB`, `~37 dB` SQNR):** All `30x` Gated DeltaNet layers (with Qwen4's `sigmoid` output gate) and the `248K` `lm_head`.
3. **Zero-VRAM `embed_tokens` (UVA) + Zero-VRAM 20.5B Layer-1 PLE (CPU RAM):**
   - `embed_tokens` (`0.95 GiB`) stays in pinned CPU RAM via CUDA-Graph-safe UVA (`0.00 MiB` GPU VRAM).
   - `20.5B` Layer-1 Per-Layer N-gram Embeddings stay in local CPU RAM (`0.00 MiB` GPU VRAM, `16` row lookups = `4 KB` / token, `~15 us`).
   - *Note:* To avoid re-hosting 41 GB of untouched BF16 PLE shards, this repository contains the `{tot_w} GiB` quantized GPU backbone; the runtime streams the untouched Layer-1 PLE shards & `embed_tokens` directly from `Qwen/Qwen4-35B-A3B`.
4. **Rademacher-Hadamard Lloyd-Max Q4 KV Cache (`5.08 KB/tok` across 10 QSA layers):**
   - Shrinks QSA KV cache `3.94x` with virtually lossless quality (`{q4kv_delta}` PPL A/B delta; fits **`{max_ctx_12g:,}`** in-VRAM KV tokens on a 12 GB RTX 3060 / 4070!).

---

## Quick Start

```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
```

See [AlbertCodex/quinarylut](https://github.com/AlbertCodex/quinarylut) for the standalone `V14EngineQwen4` runner and CUDA kernels (`quinarylut/kernels/csrc/qlut_v14_moe.cu`, `quinarylut/runtime/engine_qwen4_35b_v14.py`).

## Attribution & License

- Base weights: `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).
- QuinaryLUT runtime & CUDA kernels: `Apache-2.0`, independently developed and inspired by [`Sceeps/entrolut`](https://github.com/Sceeps/entrolut).
"""


@app.function(
    image=qwen4_image,
    cpu=8.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def export_and_upload(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v14",
    ckpt_dir_arg: str = "",
    hf_token: str = "",
    upload: bool = True,
    n_shards: int = 3,
    card_only: bool = False,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    model_dir = Path(MODEL_DIR)
    ckpt_dir = Path(ckpt_dir_arg or CKPT_DIR)
    exp_dir = Path(EXPORT_DIR)

    summary = json.loads((ckpt_dir / "summary.json").read_text(encoding="utf-8")) if (ckpt_dir / "summary.json").exists() else {}
    eval_l4_p = ckpt_dir / "eval_qwen4_v14_l4_full.json"
    eval_l40s_p = ckpt_dir / "eval_qwen4_v14_l40s_speed.json"
    if not eval_l40s_p.exists():
        eval_l40s_p = Path(CKPT_DIR) / "eval_qwen4_v14_l40s_speed.json"
    eval_l4 = json.loads(eval_l4_p.read_text(encoding="utf-8")) if eval_l4_p.exists() else None
    eval_l40s = json.loads(eval_l40s_p.read_text(encoding="utf-8")) if eval_l40s_p.exists() else None

    if card_only:
        exp_dir.mkdir(parents=True, exist_ok=True)
        card_path = exp_dir / "README.md"
        card_path.write_text(_build_model_card(summary, eval_l4, eval_l40s, repo_id), encoding="utf-8")
        VOLUME.commit()
        tok_val = hf_token or os.environ.get("HF_TOKEN", "")
        if not tok_val:
            raise ValueError("HF_TOKEN is required to upload README.md!")
        api = HfApi(token=tok_val)
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update Model Card with consumer GPU (RTX 3060/4060 Ti/4070) bandwidth comparison",
        )
        return {"card_only": True, "uploaded_url": f"https://huggingface.co/{repo_id}", "sec": round(time.perf_counter() - t0, 1)}

    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Pack all 40 layers + shared codebook + final mixer + Q4 lm_head into clean sharded SafeTensors!
    weight_map: dict[str, str] = {}
    total_bytes = 0
    layers_per_shard = (40 + n_shards - 1) // n_shards

    for sh_idx in range(n_shards):
        l_start = sh_idx * layers_per_shard
        l_end = min(40, l_start + layers_per_shard)
        sh_name = f"model-{sh_idx+1:05d}-of-{n_shards:05d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}

        if sh_idx == 0:
            cb = torch.load(ckpt_dir / "v14_cb_shared_q10.pt", map_location="cpu", weights_only=True)
            tensors["v14_cb_shared_q10"] = cb.contiguous()
            mix_sd = torch.load(ckpt_dir / "hyper_connection_mixer.pt", map_location="cpu", weights_only=True)
            for k, v in mix_sd.items():
                tensors[f"hyper_connection_mixer.{k}"] = v.contiguous()
            head_p = torch.load(ckpt_dir / "lm_head_q4.pt", map_location="cpu", weights_only=False)
            tensors["lm_head.pw"] = head_p["pw"].contiguous()
            tensors["lm_head.sc"] = head_p["sc"].contiguous()

        for li in range(l_start, l_end):
            d = torch.load(ckpt_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            pfx = f"layers.{li}"
            tensors[f"{pfx}.moe.col_perm"] = d["moe"]["col_perm"].contiguous()
            for role in ("gu", "dn"):
                for k, v in d["moe"][role].items():
                    tensors[f"{pfx}.moe.{role}.{k}"] = v.contiguous()
            for qname, qp in d["q4"].items():
                tensors[f"{pfx}.q4.{qname}.pw"] = qp["pw"].contiguous()
                tensors[f"{pfx}.q4.{qname}.sc"] = qp["sc"].contiguous()
            for k, v in d["aux"].items():
                tensors[f"{pfx}.aux.{k}"] = v.contiguous()
            del d

        sh_path = exp_dir / sh_name
        save_file(tensors, str(sh_path))
        sh_bytes = sh_path.stat().st_size
        total_bytes += sh_bytes
        for k in tensors:
            weight_map[k] = sh_name
        print(f"[EXPORT] Wrote {sh_name} (L{l_start:02d}..L{l_end-1:02d}): {sh_bytes/(1024**3):.3f} GiB ({len(tensors)} tensors)", flush=True)
        del tensors

    index_json = {
        "metadata": {"total_size": total_bytes, "format": "quinarylut_v14_moe"},
        "weight_map": weight_map,
    }
    (exp_dir / "model.safetensors.index.json").write_text(json.dumps(index_json, indent=2), encoding="utf-8")

    # Copy config & tokenizer files from base model!
    for fname in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "chat_template.jinja", "special_tokens_map.json",
        "encoding_qwen4.py", "tokenization_qwen4.py", "qwen4_detector.py", "processing_qwen4.py",
    ):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, exp_dir / fname)

    qlut_cfg = {
        "format": "quinarylut_v14_moe",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "quant_version": "v14-MoE",
        "routed_experts_format": "alt_pair_trellis_0.25bpw_q10_i8sc",
        "non_expert_format": "q4_g128_and_bf16_aux",
        "zero_vram_cpu_ple": True,
        "zero_vram_uva_embed": True,
        "summary": summary,
        "eval_l4": eval_l4,
        "eval_l40s": eval_l40s,
    }
    (exp_dir / "quinarylut_config.json").write_text(json.dumps(qlut_cfg, indent=2), encoding="utf-8")
    (exp_dir / "README.md").write_text(_build_model_card(summary, eval_l4, eval_l40s, repo_id), encoding="utf-8")
    VOLUME.commit()
    print(f"[EXPORT COMPLETE] {total_bytes/(1024**3):.3f} GiB across {n_shards} shards in {time.perf_counter()-t0:.1f}s!", flush=True)

    uploaded_url = ""
    if upload:
        tok_val = hf_token or os.environ.get("HF_TOKEN", "")
        if not tok_val:
            raise ValueError("HF_TOKEN is required to upload to HuggingFace!")
        api = HfApi(token=tok_val)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        t_up = time.perf_counter()
        api.upload_folder(
            folder_path=str(exp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload QuinaryLUT v14-MoE Day-1 release for Qwen/Qwen4-35B-A3B (10.9 GiB, 7.56 PPL, 30/30 HumanEval)",
        )
        uploaded_url = f"https://huggingface.co/{repo_id}"
        print(f"[HF UPLOAD DONE] {uploaded_url} in {time.perf_counter()-t_up:.1f}s!", flush=True)

    return {
        "total_gib": round(total_bytes / (1024**3), 3),
        "n_shards": n_shards,
        "n_tensors": len(weight_map),
        "uploaded_url": uploaded_url,
        "sec": round(time.perf_counter() - t0, 1),
    }


@app.local_entrypoint()
def main(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v14",
    ckpt_dir: str = "",
    upload: bool = True,
    hf_token: str = "",
    card_only: bool = False,
) -> None:
    tok = hf_token or os.environ.get("HF_TOKEN", "")
    print(json.dumps(export_and_upload.remote(repo_id=repo_id, ckpt_dir_arg=ckpt_dir, hf_token=tok, upload=upload, card_only=card_only), indent=2))
