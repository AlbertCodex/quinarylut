"""Ultra-cheap CPU-only ($0 GPU!) bootstrap for a fresh Modal workspace:
Downloads Qwen/Qwen4-35B-A3B base weights + our published v15.0 / EAGLE-3 checkpoint onto quinarylut-vol.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-bootstrap-cpu")


@app.function(
    image=qwen4_image,
    cpu=8.0,
    memory=16384,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def bootstrap_vol(hf_token: str = "") -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    tok = hf_token or os.environ.get("HF_TOKEN") or None

    base_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    base_dir.mkdir(parents=True, exist_ok=True)
    t_b = time.perf_counter()
    print("[BOOTSTRAP] Downloading Qwen/Qwen4-35B-A3B -> /vol/models/Qwen4-35B-A3B ...", flush=True)
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B",
        local_dir=str(base_dir),
        token=tok,
        max_workers=8,
    )
    dt_base = round(time.perf_counter() - t_b, 1)
    print(f"[BOOTSTRAP] Base Qwen4-35B-A3B ready in {dt_base}s!", flush=True)

    # Also pull our published v15.0 checkpoint + eagle3_mtp_v146.pt (7.4 GiB, ~15s!)
    v15_dir = Path(f"{VOL_PATH}/qwen4_35b_v15_hf")
    v15_dir.mkdir(parents=True, exist_ok=True)
    t_v = time.perf_counter()
    print("[BOOTSTRAP] Downloading albert1041/Qwen4-35B-A3B-QuinaryLUT-v15 -> /vol/qwen4_35b_v15_hf ...", flush=True)
    snapshot_download(
        repo_id="albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
        local_dir=str(v15_dir),
        token=tok,
        max_workers=8,
    )
    dt_v15 = round(time.perf_counter() - t_v, 1)
    print(f"[BOOTSTRAP] v15.0 + EAGLE-3 ready in {dt_v15}s!", flush=True)

    VOLUME.commit()
    tot = round(time.perf_counter() - t0, 1)
    print(f"[BOOTSTRAP COMPLETE] Total CPU time = {tot}s ($0 GPU!)", flush=True)
    return {"base_sec": dt_base, "v15_sec": dt_v15, "total_sec": tot}


@app.local_entrypoint()
def main(hf_token: str = "") -> None:
    import json
    print(json.dumps(bootstrap_vol.remote(hf_token=hf_token), indent=2))
