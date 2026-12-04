"""Download Qwen/Qwen4-35B-A3B onto /vol/models/Qwen4-35B-A3B on CPU ($0 GPU cost) & dump exact modeling_qwen4_moe specs."""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-download-qwen4")
MODEL_ID = "Qwen/Qwen4-35B-A3B"
LOCAL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"


@app.function(
    image=qwen4_image,
    cpu=8.0,
    memory=16384,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def download_and_inspect() -> dict[str, Any]:
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    t0 = time.perf_counter()
    print(f"[TRANSFORMERS] {transformers.__version__}", flush=True)
    dst = Path(LOCAL_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    idx_file = dst / "model.safetensors.index.json"
    need_dl = not idx_file.exists()
    if not need_dl:
        wmap_chk = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        missing = [s for s in set(wmap_chk.values()) if not (dst / s).exists()]
        need_dl = len(missing) > 0
        print(f"[CACHE CHECK] index exists, missing shards={len(missing)}", flush=True)

    if need_dl:
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(dst),
            max_workers=16,
        )
        VOLUME.commit()
    dt = time.perf_counter() - t0
    print(f"[READY] {MODEL_ID} at {dst} in {dt:.1f}s | py_files={[p.name for p in sorted(dst.glob('*.py'))]}", flush=True)

    cfg = AutoConfig.from_pretrained(str(dst), local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(str(dst), local_files_only=True, trust_remote_code=True)
    print(f"[CONFIG OK] {type(cfg).__name__} | vocab={len(tok)} | eos={tok.eos_token_id}", flush=True)

    # Inspect modeling module (transformers native OR repo dynamic module) & dump FULL key classes!
    mod_file = ""
    mq4 = None
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as mq4
    except Exception:
        try:
            from transformers import AutoModelForCausalLM
            # Fallback: inspect repo .py files directly
            for pyf in sorted(dst.glob("*.py")):
                if "modeling" in pyf.name:
                    mod_file = str(pyf)
        except Exception:
            pass
    if mq4 is not None:
        mod_file = inspect.getfile(mq4)
        src_full = Path(mod_file).read_text(encoding="utf-8")
        Path(f"{VOL_PATH}/modeling_qwen4_moe_ref.py").write_text(src_full, encoding="utf-8")
        classes = [name for name, obj in inspect.getmembers(mq4, inspect.isclass) if obj.__module__ == mq4.__name__]
        print(f"[MODELING FILE] {mod_file} ({len(src_full.splitlines())} lines)\n[CLASSES] {classes}", flush=True)
        for cname in classes:
            if any(k in cname for k in ("DecoderLayer", "Moe", "Experts", "HyperConnection", "Ple", "PLE", "Ngram", "Attention", "DeltaNet", "TextModel", "Rotary", "RMSNorm", "Mtp", "MTP")):
                cls = getattr(mq4, cname)
                src = inspect.getsource(cls)
                print(f"\n=== CLASS {cname} ({len(src.splitlines())} lines) ===\n{src}", flush=True)
    elif mod_file:
        src_full = Path(mod_file).read_text(encoding="utf-8")
        Path(f"{VOL_PATH}/modeling_qwen4_moe_ref.py").write_text(src_full, encoding="utf-8")
        print(f"[REPO MODELING FILE] {mod_file} ({len(src_full.splitlines())} lines)", flush=True)
        print(src_full[:25000], flush=True)

    # Check exact shapes of all non-PLE layer 0, 2, 3 tensors!
    from safetensors import safe_open
    idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    shapes = {}
    sample_keys = [
        k for k in sorted(wmap.keys())
        if any(p in k for p in (".layers.0.", ".layers.2.ple.", ".layers.3.self_attn.", "hyper_connection_mixer", "embed_tokens", "lm_head", "mtp."))
        and ("shard_" not in k or "shard_0." in k)
    ]
    by_sh: dict[str, list[str]] = {}
    for k in sample_keys:
        by_sh.setdefault(wmap[k], []).append(k)
    for sh, ks in by_sh.items():
        with safe_open(str(dst / sh), framework="pt", device="cpu") as f:
            for k in ks:
                sl = f.get_slice(k)
                shapes[k] = list(sl.get_shape())
    print(f"\n[EXACT TENSOR SHAPES]\n{json.dumps(shapes, indent=2)}", flush=True)
    VOLUME.commit()
    return {"sec": round(dt, 1), "transformers": transformers.__version__, "mod_file": mod_file, "n_shapes": len(shapes)}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(download_and_inspect.remote(), indent=2))
