"""10-second CPU-only ($0.0001) inspection of Qwen/Qwen4-35B-A3B config, tensor map, and /vol free space."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, cuda_image

app = modal.App("quinarylut-inspect-qwen4")


@app.function(image=cuda_image, cpu=2.0, memory=4096, timeout=300, volumes={VOL_PATH: VOLUME})
def inspect_qwen4() -> dict[str, Any]:
    import transformers
    from huggingface_hub import HfApi, hf_hub_download

    du = shutil.disk_usage(VOL_PATH)
    print(f"[/vol DISK] total={du.total/(1024**3):.1f} GiB | used={du.used/(1024**3):.1f} GiB | free={du.free/(1024**3):.1f} GiB", flush=True)
    print(f"[TRANSFORMERS] installed={transformers.__version__}", flush=True)

    api = HfApi()
    # Search exact Qwen4 repos on HF
    models = list(api.list_models(author="Qwen", search="Qwen4", limit=20))
    repo_ids = [m.id for m in models]
    print(f"[HF QWEN4 REPOS] {repo_ids}", flush=True)

    target = "Qwen/Qwen4-35B-A3B" if "Qwen/Qwen4-35B-A3B" in repo_ids else (repo_ids[0] if repo_ids else "Qwen/Qwen4-35B-A3B")
    files = api.list_repo_files(target)
    print(f"[TARGET] {target} | {len(files)} files | sample={files[:15]}", flush=True)

    cfg_path = hf_hub_download(target, "config.json")
    cfg = json.loads(open(cfg_path, encoding="utf-8").read())
    print(f"[CONFIG.JSON]\n{json.dumps(cfg, indent=2)[:4000]}", flush=True)

    idx_file = next((f for f in files if f.endswith("safetensors.index.json")), None)
    key_summary: dict[str, Any] = {}
    if idx_file:
        idx_path = hf_hub_download(target, idx_file)
        idx = json.loads(open(idx_path, encoding="utf-8").read())
        wmap = idx["weight_map"]
        meta = idx.get("metadata", {})
        print(f"[INDEX META] {meta} | num_keys={len(wmap)} | num_shards={len(set(wmap.values()))}", flush=True)
        # Group keys by layer-stripped pattern
        pats: dict[str, int] = defaultdict(int)
        sample_l0, sample_l2, sample_l3, sample_other = [], [], [], []
        for k in sorted(wmap.keys()):
            if ".layers.0." in k:
                sample_l0.append(k)
            elif ".layers.2." in k:
                sample_l2.append(k)
            elif ".layers.3." in k:
                sample_l3.append(k)
            elif ".layers." not in k:
                sample_other.append(k)
            # Strip layer index
            parts = k.split(".")
            for i, p in enumerate(parts):
                if p.isdigit():
                    parts[i] = "*"
            pats[".".join(parts)] += 1
        print(f"[NON-LAYER KEYS ({len(sample_other)})] {sample_other[:40]}", flush=True)
        print(f"[LAYER 0 KEYS ({len(sample_l0)})] {sample_l0[:30]}", flush=True)
        print(f"[LAYER 2 KEYS ({len(sample_l2)})] {sample_l2[:30]}", flush=True)
        print(f"[LAYER 3 KEYS ({len(sample_l3)})] {sample_l3[:30]}", flush=True)
        print(f"[KEY PATTERNS]\n{json.dumps(dict(sorted(pats.items())), indent=2)[:3000]}", flush=True)
        key_summary = {"meta": meta, "num_keys": len(wmap), "num_shards": len(set(wmap.values())), "patterns": dict(pats)}

    # Check if current transformers supports this model_type!
    mtype = cfg.get("model_type", "")
    t_mtype = cfg.get("text_config", {}).get("model_type", "")
    has_support = False
    try:
        from transformers import AutoConfig
        _ = AutoConfig.from_pretrained(target)
        has_support = True
    except Exception as e:
        print(f"[AUTOCONFIG CHECK] NEEDS NEWER TRANSFORMERS: {e}", flush=True)

    return {
        "vol_free_gib": round(du.free / (1024**3), 1),
        "transformers_ver": transformers.__version__,
        "repos": repo_ids,
        "target": target,
        "model_type": mtype,
        "text_model_type": t_mtype,
        "has_support": has_support,
        "key_summary": key_summary,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(inspect_qwen4.remote(), indent=2))
