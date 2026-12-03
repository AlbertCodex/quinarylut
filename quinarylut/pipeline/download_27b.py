"""Stage 5A: CPU-only ($0.00 GPU) download & architecture inventory of Qwen/Qwen3.5-27B to Modal Volume."""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, cuda_image

app = modal.App("quinarylut-download-27b")
MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"


@app.function(
    image=cuda_image,
    gpu=None,
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def download_and_inspect(model_id: str = MODEL_ID, local_dir: str = MODEL_DIR) -> dict[str, Any]:
    import shutil
    import transformers
    from huggingface_hub import snapshot_download

    old_dir = Path(f"{VOL_PATH}/models/Qwen3.5-27B")
    if old_dir.exists() and str(old_dir) != local_dir:
        print(f"[CLEAN] Removing superseded {old_dir}...", flush=True)
        shutil.rmtree(old_dir, ignore_errors=True)
        VOLUME.commit()

    t0 = time.perf_counter()
    print(f"[INFO] transformers={transformers.__version__} | downloading {model_id} -> {local_dir} (CPU-only)", flush=True)
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
        max_workers=8,
    )
    VOLUME.commit()
    dt_dl = time.perf_counter() - t0
    print(f"[DONE-DL] Downloaded in {dt_dl:.1f}s", flush=True)

    # Zero-copy safetensors header inventory
    cfg_path = Path(local_dir) / "config.json"
    idx_path = Path(local_dir) / "model.safetensors.index.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]
    shards = sorted(set(wmap.values()))

    headers: dict[str, dict[str, Any]] = {}
    total_disk_bytes = 0
    for sh in shards:
        p = Path(local_dir) / sh
        total_disk_bytes += p.stat().st_size
        with p.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            headers[sh] = json.loads(f.read(hlen).decode("utf-8"))

    role_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "params": 0, "shapes": set()})
    for key, sh in wmap.items():
        meta = headers[sh][key]
        shape = tuple(int(d) for d in meta["shape"])
        n = math.prod(shape) if shape else 1
        if ".visual." in key or key.startswith("model.visual"):
            cat = "visual"
        elif key.startswith("mtp."):
            cat = "mtp"
        elif "embed_tokens" in key:
            cat = "embed_tokens"
        elif "lm_head" in key:
            cat = "lm_head"
        elif ".mlp." in key and len(shape) == 2:
            cat = "mlp_2d"
        elif ("self_attn" in key or "linear_attn" in key) and len(shape) == 2:
            cat = "attn_2d"
        elif len(shape) == 2:
            cat = "other_2d"
        else:
            cat = "1d_norms_conv"
        role_stats[cat]["count"] += 1
        role_stats[cat]["params"] += n
        if len(role_stats[cat]["shapes"]) < 8:
            role_stats[cat]["shapes"].add(str(shape))

    text_cfg = cfg.get("text_config", cfg)
    summary = {
        "model_id": model_id,
        "local_dir": local_dir,
        "transformers_version": str(transformers.__version__),
        "architectures": cfg.get("architectures", []),
        "model_type": cfg.get("model_type"),
        "num_layers": int(text_cfg.get("num_hidden_layers", 0)),
        "hidden_size": int(text_cfg.get("hidden_size", 0)),
        "intermediate_size": int(text_cfg.get("intermediate_size", 0)),
        "vocab_size": int(text_cfg.get("vocab_size", 0)),
        "layer_types_count": {
            lt: text_cfg.get("layer_types", []).count(lt) for lt in sorted(set(text_cfg.get("layer_types", [])))
        },
        "num_shards": len(shards),
        "total_disk_gb": round(total_disk_bytes / (1024**3), 2),
        "download_sec": round(dt_dl, 1),
        "categories": {
            k: {"count": v["count"], "params_B": round(v["params"] / 1e9, 3), "sample_shapes": sorted(v["shapes"])}
            for k, v in sorted(role_stats.items())
        },
    }
    (Path(local_dir) / "qlut_inventory.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    res = download_and_inspect.remote()
    print(f"\n[READY] {res['model_id']} ({res['total_disk_gb']} GB, {res['num_layers']} layers) cached in {res['download_sec']}s!")
