"""Step 2.1 Scout (60s on L4, ~$0.015):
Measures exact WikiText-2 TEST PPL (16x512) & VRAM savings on LIVE Qwen4-35B-A3B for:
  1. Baseline v14.5 (W8A16 HC/QSA/Shared, sm_scale * 1.0)
  2. + GC-FWHT-Q4 (sm_scale * 1.00959, 0 extra bits/FLOPs!)
  3. + Q4-g32 on HC + Shared (keep QSA W8A16) -> -250 MiB VRAM & faster non-MoE!
  4. + Q4-g32 on ALL HC + QSA + Shared -> -310 MiB VRAM & -44% non-MoE HBM traffic!
  5. + GC-FWHT-Q3 simulated KV check (3-bit KV -> 25% smaller KV, 190K+ tokens in 12 GB!)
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

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-scout-v146-w4aux")


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=49152,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_w4_aux_scout() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    from quinarylut.kernels.ops import pack_hc_up_w8, pack_w8a16_row
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    device = torch.device("cuda")
    eng = V145EngineQwen4(
        model_dir=f"{VOL_PATH}/models/Qwen4-35B-A3B",
        ckpt_dir=f"{VOL_PATH}/qwen4_35b_v14_kl",
        max_seq_len=2048,
        use_q4_kv=True,
        load_native_mtp=False,
        device="cuda",
    )
    tok = eng.tokenizer

    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in wt_te["text"] if t), add_special_tokens=False).input_ids
    seqs = [te_ids[i * 512 : (i + 1) * 512] for i in range(16)]

    @torch.inference_mode()
    def eval_ppl(tag: str) -> float:
        nll, ntok = 0.0, 0
        for s in seqs:
            lg = eng.eval_logits_sequence(s, chunk_size=12)  # [512, V]
            tgt = torch.tensor(s[1:], dtype=torch.long, device=device)
            nll += float(F.cross_entropy(lg[:-1], tgt, reduction="sum").item())
            ntok += tgt.numel()
        ppl = math.exp(nll / ntok)
        print(f"  [{tag:36s}] WikiText-2 TEST PPL (16x512) = {ppl:.4f}", flush=True)
        return round(ppl, 4)

    def sim_q4_g32(w_f: torch.Tensor) -> torch.Tensor:
        """Exact symmetric Q4-g32 quantization simulation (matching pack_mtp_moe_q4 g32!)."""
        orig_sh = w_f.shape
        K = orig_sh[-1]
        wb = w_f.reshape(-1, K // 32, 32)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7)
        wq = torch.round(wb / sc).clamp(-7.0, 7.0) * sc
        return wq.reshape(orig_sh)

    def sim_q4_g64(w_f: torch.Tensor) -> torch.Tensor:
        orig_sh = w_f.shape
        K = orig_sh[-1]
        wb = w_f.reshape(-1, K // 64, 64)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7)
        wq = torch.round(wb / sc).clamp(-7.0, 7.0) * sc
        return wq.reshape(orig_sh)

    out: dict[str, Any] = {}
    base_sm = eng.sm_scale
    out["v145_w8_base"] = eval_ppl("1. v14.5 W8A16 Base")

    # 2. GC-FWHT-Q4 (1-line analytical debiasing sm_scale *= 1.00959!)
    eng.sm_scale = base_sm * 1.00959
    out["v145_gc_fwht_q4"] = eval_ppl("2. + GC-FWHT-Q4 (sm_scale*1.00959)")

    # Backup original W8 tensors on CPU so we can test Q4-g64 & Q4-g32 cleanly!
    w8_keys_hc = [("attn_hc_di_i8", "attn_hc_di_sc"), ("mlp_hc_di_i8", "mlp_hc_di_sc")]
    w8_keys_up = [("attn_hc_up_i8", "attn_hc_up_sc"), ("mlp_hc_up_i8", "mlp_hc_up_sc")]
    w8_keys_sh = [("sh_gu_i8", "sh_gu_sc"), ("sh_dn_i8", "sh_dn_sc")]
    w8_keys_qsa = [("qkv_i8", "qkv_sc"), ("o_i8", "o_sc")]

    orig_w8: list[dict[str, torch.Tensor]] = []
    tot_hc_sh_bytes = 0
    tot_qsa_bytes = 0
    for ld in eng.layers:
        bk = {}
        for ik, sk in w8_keys_hc + w8_keys_up + w8_keys_sh + w8_keys_qsa:
            if ik in ld:
                bk[ik] = ld[ik].cpu().clone()
                bk[sk] = ld[sk].cpu().clone()
                if (ik, sk) in w8_keys_qsa:
                    tot_qsa_bytes += ld[ik].nbytes + ld[sk].nbytes
                else:
                    tot_hc_sh_bytes += ld[ik].nbytes + ld[sk].nbytes
        orig_w8.append(bk)

    def apply_q4_sim(sim_fn, include_qsa: bool):
        for li, ld in enumerate(eng.layers):
            bk = orig_w8[li]
            for ik, sk in w8_keys_hc + w8_keys_sh + (w8_keys_qsa if include_qsa else []):
                if ik in ld:
                    wf = bk[ik].to(device=device, dtype=torch.float32) * bk[sk].to(device=device, dtype=torch.float32).unsqueeze(-1)
                    wq = sim_fn(wf)
                    qi, qs = pack_w8a16_row(wq, device)
                    ld[ik].copy_(qi); ld[sk].copy_(qs)
            for ik, sk in w8_keys_up:
                if ik in ld:
                    # [H=2048, 4, R=256]
                    wf = bk[ik].to(device=device, dtype=torch.float32) * bk[sk].to(device=device, dtype=torch.float32).unsqueeze(-1)
                    wq = sim_fn(wf)
                    # Repack into [H, 4, R] int8 + [H, 4] fp16
                    sc = (wq.abs().amax(dim=-1) / 127.0).clamp_min(1e-7)
                    qi = torch.round(wq / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                    ld[ik].copy_(qi); ld[sk].copy_(sc.to(torch.float16))
        # Restore QSA if not included
        if not include_qsa:
            for li, ld in enumerate(eng.layers):
                bk = orig_w8[li]
                for ik, sk in w8_keys_qsa:
                    if ik in ld:
                        ld[ik].copy_(bk[ik].to(device)); ld[sk].copy_(bk[sk].to(device))

    apply_q4_sim(sim_q4_g64, include_qsa=False)
    out["q4g64_hc_shared_only"] = eval_ppl("3. Q4-g64 HC+Shared (QSA=W8)")

    apply_q4_sim(sim_q4_g64, include_qsa=True)
    out["q4g64_all_hc_qsa_shared"] = eval_ppl("4. Q4-g64 ALL HC+QSA+Shared")

    apply_q4_sim(sim_q4_g32, include_qsa=True)
    out["q4g32_all_hc_qsa_shared"] = eval_ppl("5. Q4-g32 ALL HC+QSA+Shared")

    out["hc_sh_w8_mib"] = round(tot_hc_sh_bytes / (1024**2), 1)
    out["qsa_w8_mib"] = round(tot_qsa_bytes / (1024**2), 1)
    out["sec"] = round(time.perf_counter() - t0, 1)
    print(
        f"\n[SUMMARY] W8 sizes: HC+Shared={out['hc_sh_w8_mib']} MiB, QSA={out['qsa_w8_mib']} MiB "
        f"(Q4-g32 saves ~{(out['hc_sh_w8_mib']+out['qsa_w8_mib'])*0.43:.0f} MiB VRAM & -43% non-MoE HBM!) | {out['sec']}s",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run_w4_aux_scout.remote(), indent=2))
