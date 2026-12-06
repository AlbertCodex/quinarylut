"""30-second L40S check:
1. Bit-exact parity of qlut_v151_titan_v5 vs v2 (MoE + Dense + 32x512 WT2 PPL)!
2. Exact 2048-dim OOD eigenvalue curve of Qwen4-35B-A3B (where does the 35-40 dB AM/GM live?!)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-check-v5-eig")


@app.function(image=qwen4_image, gpu="L40S", cpu=8.0, memory=65536, timeout=300, volumes={VOL_PATH: VOLUME})
def check_v5_and_eigs() -> None:
    import importlib.util
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    def load_so(tag: str):
        p = Path(f"/vol/torch_ext_cache/qlut_v151_titan_{tag}_sm89/quinarylut_v151_titan_{tag}_sm89.so")
        spec = importlib.util.spec_from_file_location(p.stem, str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    m_v2 = load_so("v2")
    m_v5 = load_so("v5")
    ckpt_dir = Path(f"{VOL_PATH}/qwen4_35b_v151_titan")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=2048,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        use_xnor_kv=False,
        load_native_mtp=False,
        eagle3_adapter_path=None,
        max_spec_b=8,
        splitkv_splits=1,
        ple_mode="bf16",
        device="cuda",
    )

    with torch.inference_mode():
        # 1. Exact v2 vs v5 comparison on L00 & L10 (B=1, B=6, B=16)!
        for li in (0, 10):
            ld = eng.layers[li]
            for B in (1, 6, 16):
                x = torch.randn((B, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
                tk_ids = torch.randint(0, 256, (B, 8), dtype=torch.int32, device="cuda")
                tk_w = torch.softmax(torch.randn((B, 8), dtype=torch.float32, device="cuda"), dim=-1)
                y2 = m_v2.titan_b4_moe_routed_forward(
                    x, tk_ids, tk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"], ld["gu_cb"], ld["gu_cb_sc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"], ld["dn_cb"], ld["dn_cb_sc"],
                )
                y5 = m_v5.titan_b4_moe_routed_forward(
                    x, tk_ids, tk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"], ld["gu_cb"], ld["gu_cb_sc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"], ld["dn_cb"], ld["dn_cb_sc"],
                )
                md = float((y2 - y5).abs().max().item())
                print(f"[v2 vs v5 MoE   L{li:02d} B={B:2d}] max_abs_diff = {md:.8f}", flush=True)

                dn_q = ld["qkvz"]
                d2 = m_v2.titan_b4_dense_gemv(x, dn_q.pw, dn_q.sc, dn_q.rsc, dn_q.cb, dn_q.cb_sc)
                d5 = m_v5.titan_b4_dense_gemv(x, dn_q.pw, dn_q.sc, dn_q.rsc, dn_q.cb, dn_q.cb_sc)
                mdd = float((d2 - d5).abs().max().item())
                print(f"[v2 vs v5 Dense L{li:02d} B={B:2d}] max_abs_diff = {mdd:.8f}", flush=True)

        # 2. Check FULL 32x512 WT2 PPL breakdown by 8-seq quarters + capture L00/L15/L30 x_mlp!
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_ids = eng.tokenizer("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
        x_cap = {0: [], 15: [], 30: []}
        orig_dp = eng._dense_proj
        def hook_dp(x2d, ld, name):
            if name == "Q_in_T" and ld["idx"] in x_cap:
                x_cap[ld["idx"]].append(x2d.detach().cpu())
            return orig_dp(x2d, ld, name)
        eng._dense_proj = hook_dp

        q_nll = [0.0, 0.0, 0.0, 0.0]
        q_nt = [0, 0, 0, 0]
        for i in range(32):
            seq = wt_ids[i * 512 : (i + 1) * 512]
            lg = eng.eval_logits_sequence(seq, chunk_size=16)[:-1]
            tgt = torch.tensor(seq[1:], dtype=torch.long, device="cuda")
            nll = float(F.cross_entropy(lg, tgt, reduction="sum").item())
            q = i // 8
            q_nll[q] += nll
            q_nt[q] += len(seq) - 1
        eng._dense_proj = orig_dp

        tot_ppl = math.exp(sum(q_nll) / sum(q_nt))
        q_ppls = [round(math.exp(q_nll[q] / q_nt[q]), 4) for q in range(4)]
        print(f"\n[WT2 32x512 PPL ON v5] TOTAL = {tot_ppl:.4f} | Quarters [0..7, 8..15, 16..23, 24..31] = {q_ppls}", flush=True)

        # 3. Inspect EXACT 2048-dim OOD eigenvalue profile (split 24 train / 8 OOD test)!
        print("\n[EXACT 2048-DIM OOD EIGENVALUE SPECTRUM (WHERE DOES 35-40 dB LIVE?!)]", flush=True)
        for li in (0, 15, 30):
            X = torch.cat(x_cap[li], dim=0).float()  # [16384, 2048]
            X_tr = X[:12288].cuda()
            X_va = X[12288:].cuda()
            H_tr = (X_tr.T @ X_tr) / float(X_tr.shape[0])
            H_va = (X_va.T @ X_va) / float(X_va.shape[0])
            _, Q = torch.linalg.eigh(H_tr)
            Q = Q.flip(1)
            e_va = torch.einsum("ij,jk,ik->i", Q.T, H_va, Q).clamp_min(1e-12)
            # Check RWF AM/GM gain for block sizes: 256 (8 blk), 64 (32 blk), 32 (64 blk), 16 (128 blk), 1 (2048 dim)
            gains = {}
            for bs in (256, 128, 64, 32, 16, 1):
                be = e_va.view(2048 // bs, bs).mean(dim=1)
                gains[f"bs{bs}"] = round(10.0 * math.log10(float(be.mean().item()) / float(be.log().mean().exp().item())), 2)
            # Check energy in top-k dims and bottom-k dims!
            tot_e = float(e_va.sum().item())
            top_e = {k: round(float(e_va[:k].sum().item()) / tot_e * 100.0, 2) for k in (1, 4, 16, 32, 64, 128, 256)}
            bot_e = {k: round(float(e_va[-k:].sum().item()) / tot_e * 100.0, 4) for k in (64, 128, 256, 512)}
            e_pts = {k: round(float(e_va[k].item()), 6) for k in (0, 1, 4, 16, 64, 256, 1024, 1792, 1920, 2000, 2032, 2047)}
            print(f"  [L{li:02d}] RWF dB by block_size: {gains}", flush=True)
            print(f"        Top-k E%: {top_e} | Bot-k E%: {bot_e}", flush=True)
            print(f"        Eig values: {e_pts}", flush=True)


@app.local_entrypoint()
def main() -> None:
    check_v5_and_eigs.remote()
