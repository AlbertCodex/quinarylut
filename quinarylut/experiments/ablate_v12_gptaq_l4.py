"""v12 PTQ Breakthrough Ablation on Qwen3-1.7B (Modal L4, ~90s, ~$0.02):
Tests ZERO-EXTRA-BIT, ZERO-RUNTIME-OVERHEAD math upgrades over v11 (33.215 PPL, BF16 = 19.800):
  1. v11 Baseline: Seq Error-Propagated SymINT2 (gk=64 u8) + Full-H CD4 (R=0)
  2. v12-A (GPTAQ Asymmetric Residual Compensation): W* = W (X_bf16^T X_q) H_q^{-1} before GPTQ + Full-H CD4!
  3. v12-B (GPTAQ + Zero-Cost SwiGLU Diagonal Smooth): absorb d_j = (||x_j|| / ||w_j||)^alpha into up_proj <-> down_proj!
  4. v12-C (GPTAQ + Smooth + Sensitivity-Driven Bit Allocation at SAME or LOWER BPW!)
"""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-ablate-v12-gptaq")


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_ablate_v12() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
    base_model.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # Same calib + eval sets as ablate_ptq_frontier_l4.py!
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_ids = tok("\n\n".join(t for t in ds_tr["text"] if t), add_special_tokens=False).input_ids
    calib = torch.tensor([tr_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in ds_te["text"] if t), add_special_tokens=False).input_ids
    test_chunks = torch.tensor([te_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    @torch.no_grad()
    def eval_ppl(m: nn.Module) -> float:
        nll = 0.0
        ntok = 0
        for i0 in range(0, len(test_chunks), 4):
            inp = test_chunks[i0 : i0 + 4].to(device)
            logits = m(input_ids=inp).logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            ntok += int(tgt.numel())
        return math.exp(nll / ntok)

    ppl_bf16 = eval_ppl(base_model)
    print(f"[BF16] Qwen3-1.7B WikiText-2 PPL = {ppl_bf16:.3f}", flush=True)

    def quant_double_u8_pos(sc_f: torch.Tensor) -> torch.Tensor:
        sc_pos = sc_f.clamp(min=0.0)
        row_max = sc_pos.amax(dim=-1, keepdim=True).clamp_min(1e-7)
        q_u8 = torch.round(sc_pos / row_max * 255.0).clamp(0.0, 255.0)
        row_sc_f16 = (row_max[:, 0] / 255.0).to(torch.float16).float()
        return q_u8 * row_sc_f16.unsqueeze(1)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        M, K = target.shape
        G = K // group_k
        out_sc = cur_sc.clone()
        row_bs = 1024 if G <= 128 else 512
        for m0 in range(0, M, row_bs):
            m1 = min(M, m0 + row_bs)
            bm = m1 - m0
            Q_3 = Q_val[m0:m1].reshape(bm, G, group_k)
            T_m = target[m0:m1]
            A = torch.empty((bm, G, G), dtype=torch.float32, device=target.device)
            b = torch.empty((bm, G), dtype=torch.float32, device=target.device)
            for g1 in range(G):
                c0 = g1 * group_k
                QH = Q_3[:, g1, :] @ H_d[c0 : c0 + group_k, :]
                b[:, g1] = (QH * T_m).sum(dim=1)
                A[:, g1, :] = (QH.reshape(bm, G, group_k) * Q_3).sum(dim=2)
            A = 0.5 * (A + A.transpose(1, 2))
            diag_A = torch.diagonal(A, dim1=1, dim2=2)
            A_reg = A + torch.diag_embed(diag_A * 1e-5 + 1e-7)
            try:
                a_sol = torch.linalg.solve(A_reg, b.unsqueeze(-1)).squeeze(-1).clamp(1e-7, 65504.0)
                ao = cur_sc[m0:m1]
                obj_n = (a_sol * torch.bmm(A, a_sol.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * a_sol).sum(1)
                obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * ao).sum(1)
                out_sc[m0:m1] = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), a_sol, ao)
            except RuntimeError:
                pass
        return out_sc

    def full_h_cd(W_f: torch.Tensor, U_c: torch.Tensor, sc_f: torch.Tensor, H_d: torch.Tensor, gk: int, bits: int, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
        K = W_f.shape[1]
        max_u = (1 << bits) - 1
        sc = sc_f.clone()
        U = U_c.clone()
        W_q = (2.0 * U.float() - float(max_u)) * sc.repeat_interleave(gk, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(rounds):
            sc_c = sc.contiguous()
            for _ in range(2):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=gk, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - float(max_u)
            sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, gk)
            W_q = Q_val * sc.repeat_interleave(gk, dim=1)
            R = (W_q - W_f) @ H_d
        return U, sc

    # Precompute BF16 reference layer-input hidden states for ALL 28 layers (takes 2s!)
    n_layers = len(base_model.model.layers)
    pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(4, -1)
    with torch.no_grad():
        h_bf16_init = base_model.model.embed_tokens(calib.to(device)).cpu()
        pos_emb = base_model.model.rotary_emb(h_bf16_init[:4].to(device), pos_ids)

    def run_variant(
        name: str,
        use_gptaq: bool = False,
        gptaq_alpha: float = 1.0,
        use_swiglu_smooth: bool = False,
        smooth_alpha: float = 0.25,
        use_gptaq_damp: float = 0.02,
        mlp_gk: int = 64,
    ) -> dict[str, Any]:
        ts = time.perf_counter()
        base_model.load_state_dict(base_sd)
        base_model.eval()
        h_bf16 = h_bf16_init.clone()
        h_q = h_bf16_init.clone()
        mlp_wsqnrs: list[float] = []

        for li in range(n_layers):
            layer = base_model.model.layers[li]
            is_edge = (li == 0) or (li == n_layers - 1)
            subspaces = [
                ("attn_in",  layer.self_attn.q_proj, [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]),
                ("attn_out", layer.self_attn.o_proj, [layer.self_attn.o_proj]),
                ("mlp_in",   layer.mlp.gate_proj,    [layer.mlp.gate_proj, layer.mlp.up_proj]),
                ("mlp_down", layer.mlp.down_proj,    [layer.mlp.down_proj]),
            ]

            # 1. Capture BF16 inputs (from clean h_bf16) AND Quantized inputs (from h_q) on the SAME layer before quantizing!
            cap_bf16: dict[str, list[torch.Tensor]] = {s[0]: [] for s in subspaces}
            cap_q: dict[str, list[torch.Tensor]] = {s[0]: [] for s in subspaces}
            cur_store = [cap_bf16]
            hooks = []
            for sname, anchor, _ in subspaces:
                def _mk(sn: str):
                    def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                        x = inp[0].detach()
                        cur_store[0][sn].append(x.reshape(-1, x.shape[-1]).cpu())
                    return _hk
                hooks.append(anchor.register_forward_pre_hook(_mk(sname)))

            with torch.no_grad():
                # Clean BF16 pass (also advances h_bf16 to next layer!)
                cur_store[0] = cap_bf16
                h_bf16_next = torch.empty_like(h_bf16)
                for i0 in range(0, len(calib), 4):
                    out = layer(h_bf16[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                    h_bf16_next[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())
                # Quantized-input pass
                cur_store[0] = cap_q
                for i0 in range(0, len(calib), 4):
                    _ = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
            for hk in hooks:
                hk.remove()

            # Optional ZERO-COST SwiGLU diagonal smooth between up_proj (rows) and down_proj (cols)!
            # Mathematically EXACT: (silu(gate) * (up * d)) @ (down / d) == (silu(gate) * up) @ down!
            if use_swiglu_smooth:
                with torch.no_grad():
                    x_dn = torch.cat(cap_q["mlp_down"], dim=0).to(device=device, dtype=torch.float32)
                    x_rms = x_dn.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)  # [inter]
                    w_dn_rms = layer.mlp.down_proj.weight.detach().float().pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
                    # d > 1 shrinks x_dn (by dividing x_dn by d -> multiplying W_up by 1/d, W_down by d)
                    d_scale = (x_rms / w_dn_rms).pow(smooth_alpha).clamp(0.25, 4.0)
                    layer.mlp.up_proj.weight.copy_((layer.mlp.up_proj.weight.float() / d_scale.unsqueeze(1)).to(torch.bfloat16))
                    layer.mlp.down_proj.weight.copy_((layer.mlp.down_proj.weight.float() * d_scale.unsqueeze(0)).to(torch.bfloat16))
                    # Update captured mlp_down activations accordingly (exact scaling!)
                    inv_d_cpu = (1.0 / d_scale).cpu().to(torch.bfloat16)
                    cap_q["mlp_down"] = [t * inv_d_cpu for t in cap_q["mlp_down"]]
                    cap_bf16["mlp_down"] = [t * inv_d_cpu for t in cap_bf16["mlp_down"]]
                    del x_dn

            # 2. Quantize every subspace with optional GPTAQ closed-form asymmetric residual target W*!
            for sname, _, mods in subspaces:
                K = mods[0].in_features
                H_q = torch.zeros((K, K), dtype=torch.float64, device=device)
                G_cross = torch.zeros((K, K), dtype=torch.float64, device=device) if use_gptaq else None
                nt = 0
                for xq_c, xb_c in zip(cap_q[sname], cap_bf16[sname]):
                    xq_rot = block_hadamard_transform(xq_c.to(device=device, dtype=torch.float32), H_BLOCK)
                    H_q.addmm_(xq_rot.t().double(), xq_rot.double())
                    if use_gptaq and G_cross is not None:
                        xb_rot = block_hadamard_transform(xb_c.to(device=device, dtype=torch.float32), H_BLOCK)
                        # G_cross = X_bf16^T X_q  ->  W* = W (X_bf16^T X_q) H_q^{-1}
                        G_cross.addmm_(xb_rot.t().double(), xq_rot.double())
                    nt += int(xq_rot.shape[0])
                H_q /= max(1, nt)
                hf = prepare_full_hessian_factors(H_q.float(), damp_frac=0.01)
                H_d = hf.get_H_d(device)
                L_chol = hf.L_chol.to(device=device, dtype=torch.float32)

                # Closed-form GPTAQ projection matrix P = (X_bf16^T X_q + damp*I) (X_q^T X_q + damp*I)^{-1}
                P_gptaq = None
                if use_gptaq and G_cross is not None and li > 0:
                    G_cross /= max(1, nt)
                    diag_mean = float(torch.diagonal(H_q).mean().item())
                    lam = max(use_gptaq_damp * diag_mean, 1e-6)
                    eye_k = torch.eye(K, dtype=torch.float64, device=device)
                    # Regularize toward identity: (G_cross + lam*I) (H_q + lam*I)^{-1} = I + (G_cross - H_q)(H_q + lam*I)^{-1}
                    diff_GH = (G_cross - H_q) * float(gptaq_alpha)
                    H_reg = H_q + lam * eye_k
                    # Solve H_reg^T X^T = diff_GH^T -> X = diff_GH @ H_reg^{-1}
                    delta_P = torch.linalg.solve(H_reg, diff_GH.t()).t()
                    P_gptaq = (eye_k + delta_P).float()

                for mod in mods:
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    W_rot = block_hadamard_transform(W_orig, H_BLOCK)
                    W_target = (W_rot @ P_gptaq) if P_gptaq is not None else W_rot

                    use_int3 = sname.startswith("attn") or is_edge
                    if use_int3:
                        ires = quantize_linear_int3(W_target, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd(W_target, ires.U_codes, ires.scales.float(), H_d, 256, 3, 1)
                        W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f.clamp(0.0, 65504.0).to(torch.float16).float().repeat_interleave(256, dim=1)
                    else:
                        ires = quantize_linear_int2(W_target, hf, group_k=mlp_gk, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd(W_target, ires.U_codes, ires.scales.float(), H_d, mlp_gk, 2, 2)
                        sc_dq = quant_double_u8_pos(sc_f)
                        W_hat_rot = (2.0 * U_c.float() - 3.0) * sc_dq.repeat_interleave(mlp_gk, dim=1)
                        err = W_target - W_hat_rot
                        wsq = 10.0 * math.log10(float(((W_target @ L_chol) ** 2).mean().item()) / max(float(((err @ L_chol) ** 2).mean().item()), 1e-12))
                        mlp_wsqnrs.append(wsq)

                    with torch.no_grad():
                        mod.weight.copy_(block_hadamard_transform(W_hat_rot, H_BLOCK).to(torch.bfloat16))

            # 3. Propagate h_q through QUANTIZED layer & advance h_bf16
            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    out = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                    h_q[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())
            h_bf16 = h_bf16_next

        ppl = eval_ppl(base_model)
        dt_v = time.perf_counter() - ts
        print(f"[RESULT] {name:38s} | PPL = {ppl:6.3f} (vs BF16 {ppl_bf16:.3f}) | mlp_wSQNR={np.mean(mlp_wsqnrs):.2f} dB | {dt_v:.1f}s", flush=True)
        return {"name": name, "ppl": round(ppl, 3), "mlp_wsqnr": round(float(np.mean(mlp_wsqnrs)), 2), "sec": round(dt_v, 1)}

    results = [
        run_variant("v11_baseline (Seq INT2 gk64 CD4)", use_gptaq=False),
        run_variant("v12A_GPTAQ (alpha=1.0 damp=0.05)", use_gptaq=True, gptaq_alpha=1.0, use_gptaq_damp=0.05),
        run_variant("v12B_GPTAQ (alpha=0.5 damp=0.05)", use_gptaq=True, gptaq_alpha=0.5, use_gptaq_damp=0.05),
        run_variant("v12C_GPTAQ+SwiGLUSmooth(a=0.25)", use_gptaq=True, gptaq_alpha=0.5, use_swiglu_smooth=True, smooth_alpha=0.25, use_gptaq_damp=0.05),
    ]
    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_v12_gptaq_l4", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"bf16_ppl": round(ppl_bf16, 3), "results": results, "seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = run_ablate_v12.remote()
    print(f"\n=== v12 GPTAQ + SMOOTH ABLATION ON Qwen3-1.7B (BF16 = {res['bf16_ppl']}) ===")
    for r in res["results"]:
        print(f"  {r['name']:40s} | PPL = {r['ppl']:6.3f} | mlp_wSQNR = {r['mlp_wsqnr']:.2f} dB | {r['sec']}s")
    print(f"  Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
