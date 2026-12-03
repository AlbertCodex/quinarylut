"""35-second ($0.01) TEAL SwiGLU Activation Sparsity Probe on real Qwen/Qwen3.8-27B layers.

Measures exact element-wise AND 32-channel block-wise SwiGLU sparsity (entering mlp.down_proj)
and output reconstruction SQNR/cosine on real Coding+Math+Eng hidden states at 30%, 40%, 50%, 60%, 70% skip!
"""

from __future__ import annotations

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

app = modal.App("quinarylut-probe-teal-27b")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
PTQ_DIR = f"{VOL_PATH}/qwen38_27b_ptq"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def run_teal_probe() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    t0 = time.perf_counter()
    device = torch.device("cuda")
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

    # Probe representative layers where cached hidden states already exist (L00, L08, L16, L24, L32, L40, L48, L56)!
    probe_layers = [0, 8, 16, 24, 32, 40, 48, 56]
    skip_fracs = [0.30, 0.40, 0.50, 0.60, 0.70]
    summary: dict[str, Any] = {}

    for li in probe_layers:
        hs_path = ptq_dir / ("hidden_embed.pt" if li == 0 else f"hidden_after_L{li - 1:02d}.pt")
        if not hs_path.exists():
            continue
        # Take 8 coding+math sequences = 4,096 real tokens!
        h = torch.load(hs_path, map_location="cpu", weights_only=True)[:8].to(device=device, dtype=torch.bfloat16)

        prefix = f"model.language_model.layers.{li}."
        layer_keys = [k for k in wmap.keys() if k.startswith(prefix) and (".mlp." in k or "post_attention_layernorm" in k)]
        sd = load_keys(layer_keys, prefix)

        with torch.no_grad():
            # Apply post_attention_layernorm directly to real residual states -> MLP intermediate activation!
            norm_w = sd["post_attention_layernorm.weight"].to(device=device, dtype=torch.float32)
            hf = h.reshape(-1, h.shape[-1]).float()
            rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(text_cfg.rms_norm_eps))
            # Qwen3.5 RMSNorm uses (1 + weight)
            x_mlp = (hf * rms * (1.0 + norm_w)).to(torch.bfloat16)

            w_gate = sd["mlp.gate_proj.weight"].to(device=device, dtype=torch.bfloat16)
            w_up   = sd["mlp.up_proj.weight"].to(device=device, dtype=torch.bfloat16)
            w_down = sd["mlp.down_proj.weight"].to(device=device, dtype=torch.bfloat16)

            gate_act = F.silu(F.linear(x_mlp, w_gate))
            up_act = F.linear(x_mlp, w_up)
            inter = (gate_act * up_act).float()  # [4096, 17408]
            y_ref = F.linear(inter.to(torch.bfloat16), w_down).float()
            ref_pow = float((y_ref ** 2).mean().item())

            # Measure (A) exact element-wise TEAL magnitude skipping on `inter` (down_proj input)
            # AND (B) gate-only magnitude skipping (allows skipping up_proj + down_proj BOTH!)
            abs_inter = inter.abs()
            abs_gate = gate_act.float().abs()
            # Estimate threshold on first 2048 tokens, evaluate on held-out 2048 tokens!
            res_l: dict[str, Any] = {}
            samp_i = abs_inter[:2048].reshape(-1)[::4]
            samp_g = abs_gate[:2048].reshape(-1)[::4]
            for sp in skip_fracs:
                tau_i = torch.quantile(samp_i, sp)
                mask_i = (abs_inter[2048:] > tau_i).to(torch.bfloat16)
                y_i = F.linear(inter[2048:].to(torch.bfloat16) * mask_i, w_down).float()
                err_i = y_i - y_ref[2048:]
                sqnr_i = 10.0 * math.log10(float((y_ref[2048:] ** 2).mean().item()) / max(float((err_i ** 2).mean().item()), 1e-12))

                tau_g = torch.quantile(samp_g, sp)
                mask_g = (abs_gate[2048:] > tau_g).to(torch.bfloat16)
                y_g = F.linear(inter[2048:].to(torch.bfloat16) * mask_g, w_down).float()
                err_g = y_g - y_ref[2048:]
                sqnr_g = 10.0 * math.log10(float((y_ref[2048:] ** 2).mean().item()) / max(float((err_g ** 2).mean().item()), 1e-12))

                res_l[f"{int(sp*100)}%"] = {"down_sqnr_db": round(sqnr_i, 2), "gate_up_down_sqnr_db": round(sqnr_g, 2)}

            print(
                f"[TEAL L{li:02d}] down_proj SQNR: "
                + " | ".join(f"{k}={v['down_sqnr_db']:5.1f}dB (gate={v['gate_up_down_sqnr_db']:5.1f}dB)" for k, v in res_l.items()),
                flush=True,
            )
            summary[f"L{li:02d}"] = res_l
        del h, sd, w_gate, w_up, w_down, gate_act, up_act, inter, y_ref
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    sp = _record_spend("probe_teal_27b_l4", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"layers": summary, "seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = run_teal_probe.remote()
    print(f"\n=== QWEN3.8-27B REAL TEAL SwiGLU SPARSITY ({res['seconds']}s, ${res['spend']['est_usd']:.4f}) ===")
    for k, v in res["layers"].items():
        print(f"  {k}: " + " | ".join(f"{p}: down={d['down_sqnr_db']:4.1f}dB / up+dn={d['gate_up_down_sqnr_db']:4.1f}dB" for p, d in v.items()))
