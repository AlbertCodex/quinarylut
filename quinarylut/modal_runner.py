"""Reusable Modal runner with dynamic `--gpu` selection and spend tracking."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

APP_NAME = "quinarylut-lab"
VOLUME_NAME = "quinarylut-vol"
VOL_PATH = "/vol"
HF_CACHE_DIR = f"{VOL_PATH}/hf_cache"
SPEND_LOG_PATH = f"{VOL_PATH}/spend_log.jsonl"

GPU_USD_PER_SEC: dict[str, float] = {
    "CPU": 0.0,
    "T4": 0.000164,
    "L4": 0.000222,
    "A10G": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
    "H200": 0.001261,
}

app = modal.App(APP_NAME)
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("ninja-build", "build-essential")
    .pip_install(
        "torch==2.6.0",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install(
        "transformers>=4.49.0",
        "accelerate>=1.4.0",
        "safetensors>=0.4.5",
        "datasets>=3.3.0",
        "huggingface_hub>=0.29.0",
        "hf-transfer>=0.1.9",
        "numpy>=1.26.0",
        "pytest>=8.0.0",
        "ninja>=1.11.1",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            "HF_DATASETS_CACHE": HF_CACHE_DIR,
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "8.0;8.9;9.0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("quinarylut")
    .add_local_dir(
        Path(__file__).resolve().parent / "kernels" / "csrc",
        remote_path="/root/quinarylut/kernels/csrc",
    )
)

_qwen4_base_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("ninja-build", "build-essential", "git")
    .pip_install(
        "torch==2.6.0",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install(
        "git+https://github.com/huggingface/transformers.git",
        "accelerate>=1.4.0",
        "safetensors>=0.4.5",
        "datasets>=3.3.0",
        "huggingface_hub>=0.29.0",
        "hf-transfer>=0.1.9",
        "hf-xet>=1.0.0",
        "numpy>=1.26.0",
        "ninja>=1.11.1",
    )
    .pip_install("tiktoken", "xgrammar", "einops")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            "HF_DATASETS_CACHE": HF_CACHE_DIR,
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "8.0;8.9;9.0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

qwen4_image = (
    _qwen4_base_image
    .add_local_python_source("quinarylut")
    .add_local_dir(
        Path(__file__).resolve().parent / "kernels" / "csrc",
        remote_path="/root/quinarylut/kernels/csrc",
    )
)

qwen4_serve_image = (
    _qwen4_base_image
    .pip_install("fastapi[standard]>=0.115.0")
    .add_local_python_source("quinarylut")
    .add_local_dir(
        Path(__file__).resolve().parent / "kernels" / "csrc",
        remote_path="/root/quinarylut/kernels/csrc",
    )
)


def _record_spend(task: str, gpu: str, seconds: float) -> dict[str, Any]:
    rate = GPU_USD_PER_SEC.get(gpu, 0.0)
    est_usd = round(seconds * rate, 6)
    rec = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": task,
        "gpu": gpu,
        "seconds": round(seconds, 2),
        "est_usd": est_usd,
    }
    p = Path(SPEND_LOG_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    VOLUME.commit()
    return rec


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def smoke_test(gpu_label: str = "L4") -> dict[str, Any]:
    """Verify PyTorch, CUDA, nvcc, and SM capabilities inside the Modal container."""
    import torch

    t0 = time.perf_counter()
    nvcc_ver = subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
    props = torch.cuda.get_device_properties(0)

    # Quick BF16 matmul sanity benchmark
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    tm0 = time.perf_counter()
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()
    mm_ms = (time.perf_counter() - tm0) * 100.0

    elapsed = time.perf_counter() - t0
    spend = _record_spend("smoke_test", gpu_label, elapsed)
    info = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "nvcc": str(nvcc_ver),
        "gpu_name": str(props.name),
        "sm": f"{props.major}.{props.minor}",
        "sms": int(props.multi_processor_count),
        "vram_gib": round(props.total_memory / (1024**3), 2),
        "bf16_4k_matmul_ms": round(mm_ms, 3),
        "spend": spend,
    }
    print(json.dumps(info, indent=2), flush=True)
    return info


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    """Run smoke test on the requested Modal GPU (`L4`, `L40S`, `A100-80GB`, etc.)."""
    res = smoke_test.with_options(gpu=gpu).remote(gpu_label=gpu)
    print("\n[OK] Modal GPU ready:", res["gpu_name"], f"({res['vram_gib']} GiB, SM {res['sm']}, {res['sms']} SMs)")
