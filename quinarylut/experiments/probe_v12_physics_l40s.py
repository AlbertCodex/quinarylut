"""30-second ($0.015) L40S Physics & Architecture Probe for v12:
  1. Print exact Qwen3_5GatedDeltaNet & Qwen3_5RMSNormGated source code (for 100% bit-exact CUDA DeltaNet step!)
  2. Measure true L40S GDDR6 uint4 streaming roofline (for 47.4 MB & 23.7 MB buffers!)
  3. Measure real Qwen/Qwen3.8-27B TEAL union-of-batch active fraction for B=1, B=5, B=8, B=12 (consecutive coding tokens!)
  4. Compare Left-Hadamard (H_256 @ W_down -> enables 100% exact column-skipping TEAL!) vs Right-Hadamard (W_down @ H_256) SQNR!
"""

from __future__ import annotations

import inspect
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-probe-v12-physics")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
PTQ_DIR = f"{VOL_PATH}/qwen38_27b_ptq"


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=2.0,
    memory=16384,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def run_probe() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qmod

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")

    # 1. Dump exact torch_recurrent_gated_delta_rule & causal_conv1d_update from modeling_qwen3_5.py!
    src_text = Path(qmod.__file__).read_text(encoding="utf-8")
    for pat in ("def torch_recurrent_gated_delta_rule", "def causal_conv1d_update", "def l2norm"):
        pos = src_text.find(pat)
        if pos >= 0:
            print(f"\n--- {pat} ---", flush=True)
            print(src_text[pos : pos + 2400], flush=True)

    # 2. Measure true L40S GDDR6 roofline (raw copy / read bandwidth with 128 MiB L2 flush!)
    l2_flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=device)
    for mb in (47.42, 23.69):
        n_f4 = int(mb * 1e6 // 16)
        buf = torch.randn((n_f4, 4), dtype=torch.float32, device=device)
        out_s = torch.zeros((1,), dtype=torch.float32, device=device)
        for _ in range(5):
            _ = buf.sum()
        torch.cuda.synchronize()
        ts = []
        for _ in range(30):
            l2_flush.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            out_s = buf.sum()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        med_us = float(np.median(ts))
        print(f"[L40S ROOFLINE] {mb:5.2f} MB read-only sum: {med_us:6.1f} us -> {(mb * 1e6 / 1e9) / (med_us / 1e6):6.1f} GB/s", flush=True)
        del buf

    # 3. Measure real Qwen3.8-27B TEAL union-of-batch sparsity (B=1, 5, 8, 12) AND Left- vs Right-Hadamard SQNR on down_proj!
    model_dir = Path(MODEL_DIR)
    ptq_dir = Path(PTQ_DIR)
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def load_keys(keys: list[str], strip: str) -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    out[k[len(strip) :]] = f.get_tensor(k)
        return out

    for li in (8, 24, 48):
        hs_path = ptq_dir / f"hidden_after_L{li - 1:02d}.pt"
        if not hs_path.exists():
            continue
        h = torch.load(hs_path, map_location="cpu", weights_only=True)[:4].to(device=device, dtype=torch.bfloat16)  # [4, 512, 5120]
        prefix = f"model.language_model.layers.{li}."
        sd = load_keys([k for k in wmap if k.startswith(prefix) and (".mlp." in k or "post_attention_layernorm" in k)], prefix)

        with torch.no_grad():
            norm_w = sd["post_attention_layernorm.weight"].to(device=device, dtype=torch.float32)
            hf = h.reshape(-1, h.shape[-1]).float()
            rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(text_cfg.rms_norm_eps))
            x_mlp = (hf * rms * (1.0 + norm_w)).to(torch.bfloat16)
            w_gate = sd["mlp.gate_proj.weight"].to(device=device, dtype=torch.bfloat16)
            w_up   = sd["mlp.up_proj.weight"].to(device=device, dtype=torch.bfloat16)
            w_down = sd["mlp.down_proj.weight"].to(device=device, dtype=torch.bfloat16)

            g = F.silu(F.linear(x_mlp, w_gate)).float()
            u = F.linear(x_mlp, w_up).float()
            inter = g * u  # [2048, 17408] = 4 seqs x 512 tokens
            inter_seq = inter.view(4, 512, -1)
            g_seq = g.view(4, 512, -1)

            # Weight-norm-weighted importance for gate-only skipping!
            w_up_n = w_up.float().norm(dim=1)      # [17408]
            w_dn_n = w_down.float().norm(dim=0)    # [17408]
            imp_g = g_seq.abs() * (w_up_n * w_dn_n).view(1, 1, -1)
            imp_i = inter_seq.abs() * w_dn_n.view(1, 1, -1)

            # Compute 50% B=1 threshold on seq 0..1, test union active fraction on seq 2..3!
            tau_i50 = torch.quantile(imp_i[:2].reshape(-1)[::4], 0.50)
            tau_i60 = torch.quantile(imp_i[:2].reshape(-1)[::4], 0.60)
            tau_g50 = torch.quantile(imp_g[:2].reshape(-1)[::4], 0.50)

            y_ref = F.linear(inter_seq[2:].reshape(-1, 17408).to(torch.bfloat16), w_down).float()
            m_g50 = (imp_g[2:] > tau_g50).reshape(-1, 17408).to(torch.bfloat16)
            y_g50 = F.linear(inter_seq[2:].reshape(-1, 17408).to(torch.bfloat16) * m_g50, w_down).float()
            sqnr_gw = 10.0 * math.log10(float((y_ref**2).mean()) / max(float(((y_g50 - y_ref)**2).mean()), 1e-12))

            m_i60 = (imp_i[2:] > tau_i60).reshape(-1, 17408).to(torch.bfloat16)
            y_i60 = F.linear(inter_seq[2:].reshape(-1, 17408).to(torch.bfloat16) * m_i60, w_down).float()
            sqnr_iw60 = 10.0 * math.log10(float((y_ref**2).mean()) / max(float(((y_i60 - y_ref)**2).mean()), 1e-12))

            # Consecutive B-token union active fraction!
            union_50 = {}
            union_60 = {}
            for B in (1, 5, 8, 12):
                n_blk = 512 // B
                sl = imp_i[2:, : n_blk * B, :].view(2, n_blk, B, -1)
                act50 = (sl > tau_i50).any(dim=2).float().mean().item()
                act60 = (sl > tau_i60).any(dim=2).float().mean().item()
                union_50[B] = round(act50 * 100.0, 1)
                union_60[B] = round(act60 * 100.0, 1)

            # Compare Left-Hadamard (H_256 @ W_down, 100% column-skippable!) vs Right-Hadamard (W_down @ H_256) RTN INT2 gk=64 SQNR!
            W_f = w_down.float()
            # Right-Hadamard (along K=17408)
            W_r = block_hadamard_transform(W_f, H_BLOCK)
            sc_r = (W_r.view(5120, -1, 64).abs().amax(dim=-1, keepdim=True) / 3.0).clamp_min(1e-7)
            Q_r = (torch.round((W_r.view(5120, -1, 64) / sc_r + 3.0) * 0.5).clamp(0, 3) * 2.0 - 3.0) * sc_r
            W_r_hat = block_hadamard_transform(Q_r.view(5120, 17408), H_BLOCK)
            yr_hat = F.linear(inter_seq[2:].reshape(-1, 17408), W_r_hat)
            sq_right = 10.0 * math.log10(float((y_ref**2).mean()) / max(float(((yr_hat - y_ref)**2).mean()), 1e-12))

            # Left-Hadamard (along M=5120, quantize columns in groups of 64 rows -> 100% EXACT column skipping!)
            W_l = block_hadamard_transform(W_f.t(), H_BLOCK).t()  # H_256 @ W_down
            W_lt = W_l.t().contiguous()  # [17408, 5120]
            sc_l = (W_lt.view(17408, -1, 64).abs().amax(dim=-1, keepdim=True) / 3.0).clamp_min(1e-7)
            Q_l = (torch.round((W_lt.view(17408, -1, 64) / sc_l + 3.0) * 0.5).clamp(0, 3) * 2.0 - 3.0) * sc_l
            W_l_hat = block_hadamard_transform(Q_l.view(17408, 5120), H_BLOCK).t()
            yl_hat = F.linear(inter_seq[2:].reshape(-1, 17408), W_l_hat)
            sq_left = 10.0 * math.log10(float((y_ref**2).mean()) / max(float(((yl_hat - y_ref)**2).mean()), 1e-12))

            print(
                f"[TEAL+LH L{li:02d}] norm-w gate50={sqnr_gw:5.1f}dB | norm-w down60={sqnr_iw60:5.1f}dB | "
                f"union_active@50%={union_50} | @60%={union_60} | RightH_INT2={sq_right:5.2f}dB vs LeftH_INT2={sq_left:5.2f}dB",
                flush=True,
            )

    dt = time.perf_counter() - t0
    sp = _record_spend("probe_v12_physics_l40s", "L40S", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    run_probe.remote()
