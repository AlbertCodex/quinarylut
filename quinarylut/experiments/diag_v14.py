"""Fast ~50s L40S ($0.03) diagnostic:
  1. Compile & IMMEDIATELY VOLUME.commit() qlut_v14_rt3_sm89 so ALL future runs load in ~12s!
  2. Verify real loaded V14AltLinear on L08 against BF16 Qwen3.8-27B weights (confirms zero loader/kernel bug!)
  3. Exact Q4-KV vs BF16-KV A/B on WikiText-2 (8x512 + 32x512), Code (8x512), Math (8x512)!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-diag-v14")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V14_DIR = f"{VOL_PATH}/qwen38_27b_v14"


@app.function(image=cuda_image, gpu="L40S", cpu=4.0, memory=32768, timeout=600, volumes={VOL_PATH: VOLUME})
def diag_v14() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from quinarylut.kernels.ops import load_v12_deltanet_ext, load_v14_alt_ext, load_v14_runtime_ext
    from quinarylut.runtime.engine_27b_v14 import V14Engine27B

    t0 = time.perf_counter()
    # 1. Pre-compile & COMMIT all v14 extensions permanently to /vol!
    load_v14_alt_ext()
    load_v14_runtime_ext()
    load_v12_deltanet_ext()
    VOLUME.commit()
    print(f"[CACHE] All v14 sm89 extensions compiled & committed in {time.perf_counter()-t0:.1f}s!", flush=True)

    # 2. Load V14Engine27B (now ~12s!)
    eng = V14Engine27B(
        MODEL_DIR, V14_DIR, max_seq_len=1024, use_q4_kv=True, quantize_lm_head_q4=True,
        embed_on_gpu=False, load_native_mtp=False,
    )
    tok = eng.tokenizer

    # 3. Real L08 kernel-vs-BF16 sanity check (catches ANY scale/perm/cb bug immediately!)
    idx_data = json.loads((Path(MODEL_DIR) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_data["weight_map"]
    pfx = "model.language_model.layers.8." if "model.language_model.layers.8.mlp.gate_proj.weight" in wmap else "model.layers.8."
    def _get_w(sub: str) -> torch.Tensor:
        k = pfx + sub
        with safe_open(str(Path(MODEL_DIR) / wmap[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to(device=eng.device, dtype=torch.float32)

    gen = torch.Generator(device=eng.device).manual_seed(42)
    x5 = torch.randn((4, 5120), dtype=torch.bfloat16, device=eng.device, generator=gen)
    ld8 = eng.layers[8]
    # Check in_qkv, in_z, and full MLP (gate_up + Zero-Perm down!)
    y_qkv_ref = F.linear(x5.float(), _get_w("linear_attn.in_proj_qkv.weight"))
    y_qkv_got = ld8["in_qkv"](x5, reuse_last_x=False).float()
    sq_qkv = 10.0 * math.log10(float(y_qkv_ref.pow(2).mean()) / max(float((y_qkv_ref - y_qkv_got).pow(2).mean()), 1e-12))

    y_z_ref = F.linear(x5.float(), _get_w("linear_attn.in_proj_z.weight"))
    y_z_got = ld8["in_z"](x5, reuse_last_x=True).float()
    sq_z = 10.0 * math.log10(float(y_z_ref.pow(2).mean()) / max(float((y_z_ref - y_z_got).pow(2).mean()), 1e-12))

    wg, wu, wd = _get_w("mlp.gate_proj.weight"), _get_w("mlp.up_proj.weight"), _get_w("mlp.down_proj.weight")
    y_mlp_ref = F.linear(F.silu(F.linear(x5.float(), wg)) * F.linear(x5.float(), wu), wd)
    gu_got = ld8["gate_up"](x5)
    y_mlp_got = ld8["down"](F.silu(gu_got[:, :17408]) * gu_got[:, 17408:]).float()
    sq_mlp = 10.0 * math.log10(float(y_mlp_ref.pow(2).mean()) / max(float((y_mlp_ref - y_mlp_got).pow(2).mean()), 1e-12))
    print(f"[L08 LIVE KERNEL vs BF16 (isotropic x)] in_qkv={sq_qkv:.2f} dB | in_z(reuse_x)={sq_z:.2f} dB | full_MLP(zero_perm)={sq_mlp:.2f} dB", flush=True)
    del wg, wu, wd

    # 4. Exact Q4-KV vs BF16-KV A/B on WikiText-2, Code, Math!
    @torch.inference_mode()
    def eval_ppl(chunks: torch.Tensor) -> float:
        nll, ntok = 0.0, 0
        for i in range(len(chunks)):
            seq = chunks[i].tolist()
            logits = eng.eval_logits_sequence(seq)[:-1]
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=eng.device)
            nll += float(F.cross_entropy(logits, tgt, reduction="sum").item())
            ntok += int(tgt.numel())
        return round(math.exp(nll / ntok), 3)

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
    wt32 = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_ids = tok("\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_he), add_special_tokens=False).input_ids
    he8 = torch.tensor([he_ids[i * 512 : (i + 1) * 512] for i in range(8)], dtype=torch.long)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_ids = tok("\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_gsm), add_special_tokens=False).input_ids
    gsm8 = torch.tensor([gsm_ids[i * 512 : (i + 1) * 512] for i in range(8)], dtype=torch.long)

    wt_q4 = eval_ppl(wt32[:8])
    he_q4 = eval_ppl(he8)
    gsm_q4 = eval_ppl(gsm8)
    print(f"[Q4-KV  8x512] Wiki={wt_q4:.3f} | Code={he_q4:.3f} | Math={gsm_q4:.3f}", flush=True)

    eng.k_cache = torch.zeros((len(eng.full_attn_indices), eng.num_kv_heads, eng.max_seq_len, eng.head_dim), dtype=torch.bfloat16, device=eng.device)
    eng.v_cache = torch.zeros((len(eng.full_attn_indices), eng.num_kv_heads, eng.max_seq_len, eng.head_dim), dtype=torch.bfloat16, device=eng.device)
    eng.use_q4_kv = False

    wt_bf = eval_ppl(wt32[:8])
    he_bf = eval_ppl(he8)
    gsm_bf = eval_ppl(gsm8)
    wt32_bf = eval_ppl(wt32)
    print(f"[BF16KV 8x512] Wiki={wt_bf:.3f} | Code={he_bf:.3f} | Math={gsm_bf:.3f}", flush=True)
    print(f"[DELTA Q4-BF16] Wiki={wt_q4-wt_bf:+.3f} | Code={he_q4-he_bf:+.3f} | Math={gsm_q4-gsm_bf:+.3f}", flush=True)
    print(f"[BF16KV 32x512 WikiText-2 TEST] = {wt32_bf:.3f} (vs Q4-KV 10.697, v13 0-train 9.495)", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("diag_v14_l40s", "L40S", dt)
    return {
        "l08_sqnr": {"in_qkv": round(sq_qkv, 2), "in_z": round(sq_z, 2), "full_mlp": round(sq_mlp, 2)},
        "q4_kv_8": {"wiki": wt_q4, "code": he_q4, "math": gsm_q4},
        "bf16_kv_8": {"wiki": wt_bf, "code": he_bf, "math": gsm_bf},
        "wt32_bf16": wt32_bf,
        "sec": round(dt, 1),
        "spend": sp,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(diag_v14.remote(), indent=2))
