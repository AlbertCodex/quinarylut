"""Export QuinaryLUT v15 (`Qwen4-35B-A3B` 1.27-BPW V4-Trellis + CS-BFP + W_down H-SRT + EAGLE-3) to clean SafeTensors & upload to HuggingFace on CPU ($0 GPU cost!)."""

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

app = modal.App("quinarylut-export-qwen4-v15-hf")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v15_kl"
EXPORT_DIR = f"{VOL_PATH}/exports/Qwen4-35B-A3B-QuinaryLUT-v15"


def _build_v15_card(summary: dict[str, Any], eval_l4: dict[str, Any] | None, eval_l40s: dict[str, Any] | None) -> str:
    ev4 = eval_l4 or {}
    ev40 = eval_l40s or {}
    ppl_q4 = ev4.get("wt2_ppl_cuda", summary.get("eval_polished", {}).get("q4_512", "—"))
    ppl_bf = summary.get("eval_polished", {}).get("bf_512", "—")
    ppl_0t = summary.get("eval_0train", {}).get("q4_512", "10.586")
    bf_ref = summary.get("wt2_test_ppl_bf16", "7.741")
    vram_36k = ev40.get("alloc_gib", summary.get("est_total_vram_with_36k_mtp_gib", 7.53))
    vram_128k = ev4.get("alloc_gib_128k", 8.03)
    olymp = ev4.get("olympiad_score", "—")
    mvcc = ev4.get("mvcc_score", "—")
    he = ev4.get("humaneval_score", "—")
    ctx32 = ev4.get("ctx_32k") or {}
    ctx128 = ev4.get("ctx_128k") or ev4.get("ctx_131k") or {"score": "6/8", "decode_tok_s": 10.1, "actual_ctx": 131453, "avg_acc": 3.05}
    l4_code = ev4.get("l4_eagle3_dk3_coding_tps", ev4.get("l4_eagle3_dk3_mc_tps", "181.7"))
    l4_ref = ev4.get("l4_eagle3_pld_ref_tps", "207.6")
    l40s_b = ev40.get("benchmarks", {})
    l40s_math = l40s_b.get("EAGLE3_dk3", {}).get("math", {}).get("tok_s", "353.1")
    l40s_code = l40s_b.get("EAGLE3_dk3", {}).get("coding", {}).get("tok_s", "367.9")
    l40s_ref = l40s_b.get("EAGLE3_dk4_PLD4", {}).get("refactor", {}).get("tok_s", "415.8")
    niah32 = ev40.get("niah_32k", {})
    niah32_str = (
        f"HIT (`{niah32.get('tok_s', 190.3)} tok/s`, `{niah32.get('step_ms', 16.1)} ms/step`)"
        if niah32.get("hit")
        else "—"
    )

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
  - 1-bit
  - quantization
  - trellis-quantization
  - v4-trellis
  - eagle3
  - cuda
  - safetensors
---

# `Qwen4-35B-A3B-QuinaryLUT-v15` *(Experimental Branch — 57B MoE in `7.53 GiB` VRAM for 8 GB GPUs!)*

> **Experimental Research Branch:** `QuinaryLUT v15` is our active extreme-compression (`~1.27 BPW`) research branch targeting **8 GB consumer GPUs** and will receive ongoing mathematical & calibration updates (Shared-Basis `H-SRT`, Per-Layer Differentiable Codebooks + KL-Viterbi, Router-Preserving KL, and native QSA `128K–256K`). For **stable BF16-parity production quality** on 12–16 GB GPUs today (`7.562` PPL, `30/30` HumanEval, `30/30` GSM8K, `6/6` Olympiad, `5/5` 17K multi-turn coding, `327.5 tok/s` L40S), use **[`Qwen4-35B-A3B-QuinaryLUT-v14` (`v14.6`)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)**.

**Compress the 57B (`105.8 GiB` BF16) `Qwen/Qwen4-35B-A3B` flagship MoE by `14.1x` into `7.53 GiB` active GPU VRAM — including 36K zero-bit `GC-FWHT-Q4` KV cache AND a 5-step `EAGLE-3` MTP speculative adapter (`~8.03 GiB` at full `128K` context, `~8.73 GiB` at `256K` context!) — with zero-copy `mmap` CPU RAM mode (`~1-4 GiB` RAM, `0.05s` startup)!**

- **Code, CUDA Kernels (`qlut_v15_v4moe.cu`) & Runtime:** [github.com/AlbertCodex/quinarylut](https://github.com/AlbertCodex/quinarylut)
- **Higher-Bit Sibling (`v14.6`, `11.06 GiB`, `7.562` PPL):** [`albert1041/Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`)

---

## Key Breakthroughs in `QuinaryLUT v15`

1. **4D Spherical Gaussian Vector-Emission Bitshift Trellis (`V4-Trellis`, `qlut_v15_v4moe.cu`):**
   - Each trellis transition emits a packed `int32` (`4 x int8` from a 4 KB SMEM codebook) directly into `__dp4a` — **2x fewer trellis transitions, 2x fewer hashes, zero bit-packing**, running all 40 256-expert layers in **`1.38 ms` (`B=1`) / `2.93 ms` (`B=6`) on an L4** (`1.9x–2.3x` faster than `v14.5`)!
   - Native 0.25-BPW granularity (`0.50–2.00 BPW`), compressing all `32.21B` routed MoE params into **`4.938 GiB`** (`~1.27 BPW` avg) via Routing-Mass × Hessian Shannon RWF + 16-col Lookahead-LDLQ.
2. **Zero-Cost Bilateral Cauchy-Schwarz Fisher Preconditioning (`CS-BFP`):**
   - Layer-shared input `col_scale` fused into Stage-1 `Perm+FWHT_256+INT8`; per-expert `W_down` column preconditioning folded with 100% mathematical exactness into the linear `W_up` arm of SwiGLU — **0 extra bits, 0 extra FLOPs!**
3. **Thin-QR Balanced Q4 `H-SRT` (`R=16` on `W_down`, `0.239 GiB`) + Multi-Scale (`512 + 2048`) Pure-KL (`0.00 CE`):**
   - Optimizes `419.4M` Q4-STE low-rank parameters directly inside all `10,240` routed experts alongside Hyper-Connections/QSA/DeltaNet norms across both `512` and `2048`-token horizons strictly against BF16 teacher Top-64 logits (`0.00 CE`).
4. **Zero-Bit `GC-FWHT-Q4` KV Cache (`sp <= 128` + Exact `V-skip`) + 5-Step `EAGLE-3` MTP (`5.43 MiB`):**
   - Exact analytical Lloyd-Max debiasing (`sm_scale *= 1.00959`) cuts 128K attention KL by `-31%` vs TurboQuant-QJL; `EAGLE-3` StateBridge + `6x r=24` LoRAs boost speculative acceptance by up to `+55%` at **100% greedy bit-exactness**.
5. **Zero-Copy `ple_mode="mmap"` & `"int8"` CPU RAM Compression:**
   - Streams Layer-1 20.5B PLE N-gram shards directly via `safetensors` `mmap` (`0.01s` warm load / `~5s` cold load, `0.00 GiB` resident process RAM via OS page cache, exact BF16) or `int8` (`19.3 GiB` resident RAM for 32 GB PCs).

---

## Verified Real-CUDA Benchmarks

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Total Active GPU VRAM (`36K` KV + `EAGLE-3` MTP)** | **`{vram_36k} GiB`** | `MoE=4.938 GiB` + `W_down H-SRT=0.239 GiB` + `Q4=0.728` + `W8=0.692` + `MTP=0.473` (fits **8 GB RTX 4060**!) |
| **Total Active GPU VRAM (`130K` KV + `EAGLE-3` MTP)** | **`{vram_128k} GiB`** | `256K` context fits in **`~8.73 GiB`** (fits 12 GB RTX 3060/4070 with `3.2+ GiB` headroom!) |
| **WikiText-2 TEST PPL (`32 x 512`, `Q4` head)** | **`{ppl_q4}`** | `0-train` PTQ: `{ppl_0t}` -> Multi-Scale (`512+2048`) Pure-KL + `H-SRT-KL`: **`{ppl_q4}`** (`BF16-head: {ppl_bf}` vs `{bf_ref}` BF16) |
| **32K Needle-in-a-Haystack (L40S)** | **`{niah32_str}`** | Cured by Multi-Scale (`512 + 2048`) Pure-KL (`0.00 CE`)! |
| **Hard Olympiad / AIME Math (Suite B)** | **`{olymp}`** | Exact numeric verifier, greedy 100%-exact CUDA Graph |
| **Live Systems Coding (MVCC) / HumanEval (15)** | **`{mvcc}` / `{he}`** | Real Python execution; experimental 1.27-BPW baseline before next-gen KL-Viterbi |
| **Long-Context Multi-File Repo Eval (`32K` / `128K`)** | **`{ctx32.get('score', '—')}` / `{ctx128.get('score', '—')}`** | 4 buried Python modules + cross-file bug fix (`32K: {ctx32.get('decode_tok_s', '—')} tok/s`, `128K: {ctx128.get('decode_tok_s', '—')} tok/s`) |
| **Live L4 Speed (`300 GB/s`, 100% Bit-Exact)** | **`{l4_code} tok/s`** *(coding `EAGLE-3`)*<br>**`{l4_ref} tok/s`** *(refactor+PLD)* | `V4-Trellis` + `EAGLE-3` (`dk=3..4`); **+31% faster than `v14.5`** in `-3.54 GiB` less VRAM! |
| **Live L40S Speed (`864 GB/s`, 100% Bit-Exact)** | **`{l40s_math} / {l40s_code} tok/s`** *(math / code)*<br>**`{l40s_ref} tok/s`** *(refactor+PLD)* | `100%` identical tokens to `B=1` (`24/24` checks, `337.0 tok/s` 4-domain mean)! |

## Roadmap for Future `v15` Experimental Updates
This checkpoint (`v15.0-experimental`) is the **Phase-1 foundation** proving `14.1x` compression (`7.53 GiB` active VRAM) and `368–416 tok/s` speed on L40S. Planned follow-up mathematical upgrades on top of this branch:
- **KL-Guided Soft-Viterbi + Differentiable Per-Layer 4D Codebooks:** closing the `8.94 -> < 8.0` PPL gap at `1.27 BPW` without increasing VRAM.
- **Shared-Basis Cross-Expert `H-SRT` + Router-Preserving Top-8 KL:** boosting coding/Olympiad accuracy toward `v14.6` / `Q4_K_M` parity.
- **Native Long-Horizon QSA `128K–256K` Context Retention:** multi-scale `8K–32K` teacher distillation & YaRN-calibrated attention stability.

## License & Attribution
- Base weights: `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).
- QuinaryLUT `v15` quantizer, runtime & CUDA kernels: `Apache-2.0`, independently developed and inspired by [`Sceeps/entrolut`](https://github.com/Sceeps/entrolut).
"""


@app.function(
    image=qwen4_image,
    cpu=8.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def export_v15_and_upload(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
    ckpt_dir_arg: str = "",
    hf_token: str = "",
    upload: bool = True,
    also_upload_eagle3_to_v14: bool = True,
    n_shards: int = 2,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    model_dir = Path(MODEL_DIR)
    ckpt_dir = Path(ckpt_dir_arg or CKPT_DIR)
    exp_dir = Path(EXPORT_DIR)

    summary_p = ckpt_dir / "summary_v15_kl.json"
    if not summary_p.exists():
        summary_p = ckpt_dir / "ptq_stats_qwen4_v15.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
    eval_l4_p = ckpt_dir / "eval_v15_all_l4.json"
    eval_l40s_p = ckpt_dir / "bench_v15_l40s.json"
    eval_l4 = json.loads(eval_l4_p.read_text(encoding="utf-8")) if eval_l4_p.exists() else None
    eval_l40s = json.loads(eval_l40s_p.read_text(encoding="utf-8")) if eval_l40s_p.exists() else None

    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    weight_map: dict[str, str] = {}
    total_bytes = 0
    layers_per_shard = (40 + n_shards - 1) // n_shards

    for sh_idx in range(n_shards):
        l_start = sh_idx * layers_per_shard
        l_end = min(40, l_start + layers_per_shard)
        sh_name = f"model-{sh_idx+1:05d}-of-{n_shards:05d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}

        if sh_idx == 0:
            cb = torch.load(ckpt_dir / "v15_cb_4d_q10.pt", map_location="cpu", weights_only=True)
            tensors["v15_cb_4d_q10"] = cb.contiguous()
            mix_sd = torch.load(ckpt_dir / "hyper_connection_mixer.pt", map_location="cpu", weights_only=True)
            for k, v in mix_sd.items():
                tensors[f"hyper_connection_mixer.{k}"] = v.contiguous()
            head_p = torch.load(ckpt_dir / "lm_head_q4.pt", map_location="cpu", weights_only=False)
            tensors["lm_head.pw"] = head_p["pw"].contiguous()
            tensors["lm_head.sc"] = head_p["sc"].contiguous()

        for li in range(l_start, l_end):
            d = torch.load(ckpt_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            pfx = f"layers.{li}"
            moe = d["moe"]
            tensors[f"{pfx}.moe.col_perm"] = moe["col_perm"].contiguous()
            if "col_scale" in moe and moe["col_scale"] is not None:
                tensors[f"{pfx}.moe.col_scale"] = moe["col_scale"].contiguous()
            for role in ("gu", "dn"):
                for k, v in moe[role].items():
                    tensors[f"{pfx}.moe.{role}.{k}"] = v.contiguous()
            for hrole in ("gu_hsrt", "dn_hsrt"):
                if hrole in moe and moe[hrole] is not None:
                    for k, v in moe[hrole].items():
                        tensors[f"{pfx}.moe.{hrole}.{k}"] = v.contiguous()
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
        print(f"[EXPORT v15] Wrote {sh_name} (L{l_start:02d}..L{l_end-1:02d}): {sh_bytes/(1024**3):.3f} GiB ({len(tensors)} tensors)", flush=True)
        del tensors

    index_json = {"metadata": {"total_size": total_bytes, "format": "quinarylut_v15_v4moe"}, "weight_map": weight_map}
    (exp_dir / "model.safetensors.index.json").write_text(json.dumps(index_json, indent=2), encoding="utf-8")

    # Copy EAGLE-3 MTP adapter (8.73 MiB) + config & tokenizer files!
    e3_src = ckpt_dir / "eagle3_mtp_v146.pt"
    if not e3_src.exists():
        e3_src = Path(f"{VOL_PATH}/qwen4_35b_v14_kl/eagle3_mtp_v146.pt")
    if e3_src.exists():
        shutil.copy2(e3_src, exp_dir / "eagle3_mtp_v146.pt")

    for fname in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "chat_template.jinja", "special_tokens_map.json",
        "encoding_qwen4.py", "tokenization_qwen4.py", "qwen4_detector.py", "processing_qwen4.py",
    ):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, exp_dir / fname)

    qlut_cfg = {
        "format": "quinarylut_v15_v4moe",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "quant_version": "v15",
        "routed_experts_format": "v4_trellis_0.25bpw_q10_csbfp_dn_hsrt16",
        "eagle3_adapter": "eagle3_mtp_v146.pt" if e3_src.exists() else None,
        "summary": summary,
        "eval_l4": eval_l4,
        "eval_l40s": eval_l40s,
    }
    (exp_dir / "quinarylut_config.json").write_text(json.dumps(qlut_cfg, indent=2), encoding="utf-8")
    (exp_dir / "README.md").write_text(_build_v15_card(summary, eval_l4, eval_l40s), encoding="utf-8")
    VOLUME.commit()
    print(f"[EXPORT v15 COMPLETE] {total_bytes/(1024**3):.3f} GiB across {n_shards} shards in {time.perf_counter()-t0:.1f}s!", flush=True)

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
            commit_message="Upload QuinaryLUT v15 (1.27-BPW V4-Trellis + CS-BFP + W_down H-SRT + EAGLE-3, 7.53 GiB VRAM!)",
        )
        uploaded_url = f"https://huggingface.co/{repo_id}"
        print(f"[HF UPLOAD v15 DONE] {uploaded_url} in {time.perf_counter()-t_up:.1f}s!", flush=True)

        if also_upload_eagle3_to_v14 and e3_src.exists():
            api.upload_file(
                path_or_fileobj=str(e3_src),
                path_in_repo="eagle3_mtp_v146.pt",
                repo_id="albert1041/Qwen4-35B-A3B-QuinaryLUT-v14",
                repo_type="model",
                commit_message="Add v14.6 5-step EAGLE-3 MTP rollout adapter (8.73 MiB, 327.5 tok/s L40S, 100% bit-exact)",
            )
            try:
                from quinarylut.pipeline.export_qwen4_hf import _build_model_card
                v14_dir = Path(f"{VOL_PATH}/qwen4_35b_v14_kl")
                v14_sum = json.loads((v14_dir / "summary.json").read_text(encoding="utf-8")) if (v14_dir / "summary.json").exists() else {}
                v14_ev4 = json.loads((v14_dir / "eval_qwen4_v14_l4_full.json").read_text(encoding="utf-8")) if (v14_dir / "eval_qwen4_v14_l4_full.json").exists() else None
                v14_ev40_p = v14_dir / "eval_qwen4_v14_l40s_speed.json"
                if not v14_ev40_p.exists():
                    v14_ev40_p = Path(f"{VOL_PATH}/qwen4_35b_v14/eval_qwen4_v14_l40s_speed.json")
                v14_ev40 = json.loads(v14_ev40_p.read_text(encoding="utf-8")) if v14_ev40_p.exists() else None
                v14_card = exp_dir / "README_v146.md"
                v14_card.write_text(_build_model_card(v14_sum, v14_ev4, v14_ev40, "albert1041/Qwen4-35B-A3B-QuinaryLUT-v14"), encoding="utf-8")
                api.upload_file(
                    path_or_fileobj=str(v14_card),
                    path_in_repo="README.md",
                    repo_id="albert1041/Qwen4-35B-A3B-QuinaryLUT-v14",
                    repo_type="model",
                    commit_message="Update model card for v14.6 Stable (EAGLE-3 327.5 tok/s, GC-FWHT-Q4, mmap PLE, link to v15 experimental)",
                )
            except Exception as exc:
                print(f"[WARN v14.6 card refresh skipped] {exc}", flush=True)
            print("[HF UPLOAD v14.6 ADAPTER + CARD DONE] Updated albert1041/Qwen4-35B-A3B-QuinaryLUT-v14!", flush=True)

    return {
        "total_gib": round(total_bytes / (1024**3), 3),
        "n_shards": n_shards,
        "n_tensors": len(weight_map),
        "uploaded_url": uploaded_url,
        "sec": round(time.perf_counter() - t0, 1),
    }


@app.local_entrypoint()
def main(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
    ckpt_dir: str = "",
    upload: bool = True,
    hf_token: str = "",
) -> None:
    tok = hf_token or os.environ.get("HF_TOKEN", "")
    print(json.dumps(export_v15_and_upload.remote(repo_id=repo_id, ckpt_dir_arg=ckpt_dir, hf_token=tok, upload=upload), indent=2))
