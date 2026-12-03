"""Ultra-fast 30s L4 diagnostic (~$0.007): isolate damping, SVD nullspace blowup, and Quinary vs Ternary."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-rootcause")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def rootcause() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.quinary import (
        _entropy_from_indices,
        _index_to_level_value,
        compute_full_hessian_svd,
        dequantize_uv,
        prepare_full_hessian_factors,
        quantize_uv_int8,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    joined = "\n\n".join(t for t in ds_test["text"] if t.strip())
    eval_ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0][: 16 * 512].view(16, 512)

    @torch.no_grad()
    def eval_ppl(mdl: nn.Module) -> float:
        nll, toks = 0.0, 0
        for i in range(16):
            inp = eval_ids[i : i + 1].to(device)
            logits = mdl(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction="sum")
            nll += float(loss.item())
            toks += int(inp[:, 1:].numel())
        return math.exp(nll / toks)

    bf16_ppl = eval_ppl(model)
    print(f"[REF] BF16 PPL = {bf16_ppl:.4f}", flush=True)

    layers = model.model.layers
    n_layers = len(layers)
    subspace_names = [
        ("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        ("attn_out", ["self_attn.o_proj"]),
        ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"]),
        ("mlp_down", ["mlp.down_proj"]),
    ]

    def _get_mod(layer: nn.Module, dotted: str) -> nn.Linear:
        cur: Any = layer
        for p in dotted.split("."):
            cur = getattr(cur, p)
        return cur

    orig_w = {(li, r): _get_mod(layers[li], r).weight.detach().cpu().clone() for li in range(n_layers) for _, rs in subspace_names for r in rs}
    h_cache_path = Path(VOL_PATH) / f"hessians_{MODEL_ID.replace('/', '_')}_c64.pt"
    h_factors_cpu = torch.load(h_cache_path, map_location="cpu", weights_only=False)

    # Check conditioning of cached L_chol (from damp=0.01) on L0 & L13
    for li, sn in [(0, "attn_in"), (13, "mlp_down"), (27, "attn_in")]:
        L_c, U_g, hd, df = h_factors_cpu[(li, sn)]
        H_rec = L_c @ L_c.t()
        eigs = torch.linalg.eigvalsh(H_rec.to(device))
        print(f"  [COND] L{li}.{sn}: min_eig={eigs[0].item():.5f} max_eig={eigs[-1].item():.2f} cond={eigs[-1].item()/max(eigs[0].item(),1e-9):.1f}", flush=True)

    # Fast vectorized Lloyd-Max / Quantile Quinary & Ternary test (NO GPTQ, ~6s per config!)
    # Tests:
    # A) Unweighted (no Hessian!) Ternary vs Quinary (checks if Hessian nullspace caused the PPL explosion!)
    # B) Diagonal Hessian weighted Ternary vs Quinary
    # C) Higher damping Full-H SVD (damp=0.25) vs rank=0
    def run_fast(label: str, mode: str, ratio: float, p0_tgt: float, p2_tgt: float, gk: int, rank: int, svd_mode: str):
        t1 = time.perf_counter()
        sqnrs, wsqnrs, ents = [], [], []
        for li in range(n_layers):
            for sname, roles in subspace_names:
                L_c, _, hd, _ = h_factors_cpu[(li, sname)]
                L_orig = L_c.to(device)
                # Re-damp H cleanly if needed: H_d = L_orig @ L_orig.T + extra_damp * I
                if svd_mode == "full_d025":
                    H_d = L_orig @ L_orig.t()
                    H_d.diagonal().add_(0.25)
                    L_use = torch.linalg.cholesky(H_d)
                else:
                    L_use = L_orig
                h_d = hd.to(device)
                h_norm = (h_d / h_d.mean().clamp_min(1e-12)) + 0.05
                h_norm = h_norm / h_norm.mean()

                for r in roles:
                    mod = _get_mod(layers[li], r)
                    W_orig = orig_w[(li, r)].to(device=device, dtype=torch.float32)
                    M, K_raw = W_orig.shape
                    W_p, _ = pad_to_multiple(W_orig, H_BLOCK)
                    W_rot = block_hadamard_transform(W_p, H_BLOCK)
                    K = W_p.shape[1]
                    G = K // gk

                    # Optional SVD init (unweighted or diag or damped full-H)
                    if rank > 0:
                        if svd_mode == "unweighted":
                            U_f, S_f, Vh_f = torch.linalg.svd(W_rot, full_matrices=False)
                            s_sq = S_f[:rank].sqrt()
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f[:, :rank] * s_sq, Vh_f[:rank] * s_sq.unsqueeze(1))
                        elif svd_mode == "diag":
                            hs = h_norm.sqrt()
                            U_f, S_f, Vh_f = torch.linalg.svd(W_rot * hs, full_matrices=False)
                            s_sq = S_f[:rank].sqrt()
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f[:, :rank] * s_sq, (Vh_f[:rank] / hs) * s_sq.unsqueeze(1))
                        else:
                            U_f, V_f = compute_full_hessian_svd(W_rot, L_use, rank=rank, niter=2)
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f, V_f)
                        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
                        UV = U_dq @ V_dq
                    else:
                        UV = torch.zeros_like(W_rot)

                    tgt = (W_rot - UV).reshape(M, G, gk)
                    abs_t = tgt.abs()
                    # Per-group clean quantile assignment (zero death spiral!)
                    # Threshold tau01 at quantile p0_tgt, tau12 at quantile (1 - p2_tgt)
                    flat_s = abs_t.reshape(-1)
                    step = max(1, flat_s.numel() // 262_144)
                    samp = flat_s[::step]
                    # Compute per-group normalized magnitude |w| / rms_g for fair global quantile
                    rms_g = tgt.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    norm_abs = abs_t / rms_g
                    ns = norm_abs.reshape(-1)[::step]
                    k01 = max(1, min(ns.numel(), int(round(p0_tgt * (ns.numel() - 1))) + 1))
                    t01 = float(torch.kthvalue(ns, k01).values.item())

                    is_nz = norm_abs > t01
                    if mode == "ternary":
                        q_abs = is_nz.to(torch.int8)
                    else:
                        k12 = max(1, min(ns.numel(), int(round((1.0 - p2_tgt) * (ns.numel() - 1))) + 1))
                        t12 = float(torch.kthvalue(ns, k12).values.item())
                        is_2 = norm_abs > max(t12, t01)
                        q_abs = torch.where(is_2, torch.tensor(2, dtype=torch.int8, device=device), is_nz.to(torch.int8))

                    Q_g = torch.where(tgt >= 0.0, q_abs, -q_abs)
                    qv = _index_to_level_value(Q_g, ratio)
                    # Closed-form optimal per-group scale (unweighted or diag-weighted)
                    if svd_mode == "unweighted":
                        num = (tgt * qv).sum(dim=-1)
                        den = (qv * qv).sum(dim=-1)
                    else:
                        hw = h_norm.reshape(1, G, gk)
                        num = (hw * tgt * qv).sum(dim=-1)
                        den = (hw * qv * qv).sum(dim=-1)
                    alpha = (num / den.clamp_min(1e-12)).clamp(0.0, 65504.0).to(torch.float16)

                    # One SVD refit on residual
                    W_q = (qv * alpha.float().unsqueeze(-1)).reshape(M, K)
                    if rank > 0:
                        res = W_rot - W_q
                        if svd_mode == "unweighted":
                            U_f, S_f, Vh_f = torch.linalg.svd(res, full_matrices=False)
                            s_sq = S_f[:rank].sqrt()
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f[:, :rank] * s_sq, Vh_f[:rank] * s_sq.unsqueeze(1))
                        elif svd_mode == "diag":
                            hs = h_norm.sqrt()
                            U_f, S_f, Vh_f = torch.linalg.svd(res * hs, full_matrices=False)
                            s_sq = S_f[:rank].sqrt()
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f[:, :rank] * s_sq, (Vh_f[:rank] / hs) * s_sq.unsqueeze(1))
                        else:
                            U_f, V_f = compute_full_hessian_svd(res, L_use, rank=rank, niter=2)
                            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f, V_f)
                        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
                        UV = U_dq @ V_dq

                    W_hat_rot = W_q + UV
                    err = W_rot - W_hat_rot
                    sqnrs.append(10.0 * math.log10(float(W_rot.pow(2).mean().item()) / max(float(err.pow(2).mean().item()), 1e-12)))
                    wL, eL = W_rot @ L_orig, err @ L_orig
                    wsqnrs.append(10.0 * math.log10(float(wL.pow(2).mean().item()) / max(float(eL.pow(2).mean().item()), 1e-12)))
                    ent, _, _ = _entropy_from_indices(Q_g, mode)  # type: ignore[arg-type]
                    ents.append(ent)

                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)[:, :K_raw]
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
        ppl = eval_ppl(model)
        print(
            f"[RC] {label:34s} | PPL={ppl:9.3f} | ent={np.mean(ents):.3f} | "
            f"SQNR={np.mean(sqnrs):.2f} dB | wSQNR={np.mean(wsqnrs):.2f} dB ({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    run_fast("A1_Unweighted_Tern_p0=0.70_r0", "ternary", 2.0, 0.70, 0.0, 256, 0, "unweighted")
    run_fast("A2_Unweighted_Quin_p0=0.68_p2=0.07_r0", "quinary", 2.25, 0.68, 0.07, 256, 0, "unweighted")
    run_fast("A3_Unweighted_Quin_p0=0.50_p2=0.14_r0", "quinary", 2.25, 0.50, 0.14, 256, 0, "unweighted")
    run_fast("B1_DiagH_Quin_p0=0.68_p2=0.07_r16", "quinary", 2.25, 0.68, 0.07, 256, 16, "diag")
    run_fast("C1_FullH_d025_Quin_p0=0.68_p2=0.07_r16", "quinary", 2.25, 0.68, 0.07, 256, 16, "full_d025")
    run_fast("C2_FullH_d001_Quin_p0=0.68_p2=0.07_r16", "quinary", 2.25, 0.68, 0.07, 256, 16, "full_d001")

    dt = time.perf_counter() - t0
    sp = _record_spend("rootcause_qwen3_1.7b", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    print(rootcause.remote())
