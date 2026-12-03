"""Fast 15-second L4 diagnostic (~$0.003) to pinpoint why PPL spiked and test fixed Quinary init."""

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

app = modal.App("quinarylut-diag")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def diagnose() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.quinary import (
        HessianFactors,
        _index_to_level_value,
        dequantize_uv,
        quantize_linear_layer,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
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
    print(f"[DIAG] BF16 PPL (16x512) = {bf16_ppl:.4f}", flush=True)

    # Check Hadamard roundtrip identity on full model (should equal BF16 PPL!)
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

    h_cache_path = Path(VOL_PATH) / f"hessians_{MODEL_ID.replace('/', '_')}_c64.pt"
    h_factors_cpu = torch.load(h_cache_path, map_location="cpu", weights_only=False)

    orig_w = {(li, r): _get_mod(layers[li], r).weight.detach().cpu().clone() for li in range(n_layers) for _, rs in subspace_names for r in rs}

    # Test 1: Fast vectorized ECSQ WITHOUT GPTQ (n_iters=2, run_gptq=False -> ~12 seconds total!)
    # Compare Ternary (e=1.0) vs Quinary with FIXED scale init vs with GPTQ
    from quinarylut.quant import quinary as qmod

    for label, mode, ent, ratio, use_gptq, alpha_mul in [
        ("NoGPTQ_Ternary_e1.0", "ternary", 1.0, 2.0, False, 1.5),
        ("NoGPTQ_Quinary_r2.0_e1.0_a0.70", "quinary", 1.0, 2.0, False, 0.70),
        ("NoGPTQ_Quinary_r2.25_e1.0_a0.70", "quinary", 1.0, 2.25, False, 0.70),
        ("NoGPTQ_Quinary_r2.25_e1.35_a0.65", "quinary", 1.35, 2.25, False, 0.65),
        ("NoGPTQ_Quinary_r2.25_e1.60_a0.60", "quinary", 1.60, 2.25, False, 0.60),
    ]:
        t1 = time.perf_counter()
        worst: list[tuple[float, str, float, float]] = []
        wsqnrs, p0s, p2s, ents = [], [], [], []
        for li in range(n_layers):
            for sname, roles in subspace_names:
                L_c, U_g, hd, df = h_factors_cpu[(li, sname)]
                hf_gpu = HessianFactors(L_c.to(device), U_g.to(device), hd.to(device), df)
                for r in roles:
                    mod = _get_mod(layers[li], r)
                    W_orig = orig_w[(li, r)].to(device=device, dtype=torch.float32)
                    M, K_raw = W_orig.shape
                    W_p, _ = pad_to_multiple(W_orig, H_BLOCK)
                    W_rot = block_hadamard_transform(W_p, H_BLOCK)

                    # Fast 2-iter alternating SVD + vectorized ECSQ with custom alpha_mul
                    U_f, V_f = qmod.compute_full_hessian_svd(W_rot, hf_gpu.L_chol, rank=16)
                    U_q, V_q, u_sc, v_sc = qmod.quantize_uv_int8(U_f, V_f)
                    U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
                    UV = U_dq @ V_dq

                    curv = 1.0 / torch.diag(hf_gpu.U_gptq).clamp_min(1e-12).pow(2)
                    eff_gk = 1024 if (W_p.shape[1] % 1024 == 0) else 512

                    for it in range(2):
                        tgt = W_rot - UV
                        # Custom alpha init check
                        W_g = tgt.reshape(M, W_p.shape[1] // eff_gk, eff_gk)
                        abs_W = W_g.abs()
                        C_norm = curv.reshape(1, W_p.shape[1] // eff_gk, eff_gk) / curv.mean().clamp_min(1e-12)
                        rms = torch.sqrt((W_g * W_g * C_norm).sum(dim=-1) / C_norm.sum(dim=-1).clamp_min(1e-12))
                        alpha = (rms * alpha_mul).clamp(1e-6, 65504.0)

                        # Quick quantile-seeded binary search for lam on 256K sample
                        row_step = max(1, (M * W_p.shape[1]) // 262_144)
                        abs_Ws = abs_W[::row_step]
                        db1 = 2.6 if mode == "quinary" else 3.0
                        db2 = 1.4 if mode == "quinary" else 1e9

                        for _ in range(3):
                            a_s = alpha[::row_step].unsqueeze(-1)
                            # Evaluate at lam
                            def _ent_at(lv: float):
                                b01 = C_norm * a_s * (2.0 * abs_Ws - a_s)
                                nz = b01 > (lv * db1)
                                n_s = float(abs_Ws.numel())
                                if mode == "ternary":
                                    nnz = float(nz.sum().item())
                                    p0_ = max(0.0, (n_s - nnz) / n_s)
                                    p1_ = nnz / (2.0 * n_s)
                                    h_ = -(p0_ * math.log2(p0_) if p0_ > 0 else 0.0) - (2 * p1_ * math.log2(p1_) if p1_ > 0 else 0.0)
                                    return h_, p0_, p1_, 0.0
                                b12 = C_norm * a_s * (ratio - 1.0) * (2.0 * abs_Ws - (ratio + 1.0) * a_s)
                                b02 = C_norm * a_s * ratio * (2.0 * abs_Ws - ratio * a_s)
                                i2 = (nz & (b12 > lv * db2)) | ((~nz) & (b02 > lv * (db1 + db2)))
                                n2 = float(i2.sum().item())
                                n1 = float((nz & (~i2)).sum().item())
                                p0_ = max(0.0, (n_s - n1 - n2) / n_s)
                                p1_ = n1 / (2.0 * n_s)
                                p2_ = n2 / (2.0 * n_s)
                                h_ = 0.0
                                if p0_ > 0: h_ -= p0_ * math.log2(p0_)
                                if p1_ > 0: h_ -= 2.0 * p1_ * math.log2(p1_)
                                if p2_ > 0: h_ -= 2.0 * p2_ * math.log2(p2_)
                                return h_, p0_, p1_, p2_

                            h0, p0b, p1b, p2b = _ent_at(0.0)
                            if h0 <= ent:
                                lam = 0.0
                            else:
                                lo, hi = 0.0, 1e-4
                                for _ in range(18):
                                    hh, p0b, p1b, p2b = _ent_at(hi)
                                    if hh <= ent: break
                                    hi *= 3.0
                                for _ in range(9):
                                    md = 0.5 * (lo + hi)
                                    hm, p0m, p1m, p2m = _ent_at(md)
                                    if hm > ent: lo = md
                                    else: hi = md; p0b, p1b, p2b = p0m, p1m, p2m
                                lam = hi
                            db1 = max(0.1, -math.log2(max(p1b, 1e-6)) - (-math.log2(max(p0b, 1e-6))))
                            if mode == "quinary":
                                db2 = max(0.1, -math.log2(max(p2b, 1e-6)) - (-math.log2(max(p1b, 1e-6))))
                            q_g = qmod._quantize_ecsq_vectorized(W_g, abs_W, C_norm, alpha, mode=mode, ratio=ratio, lam=lam, db1=db1, db2=db2)
                            qv = _index_to_level_value(q_g, ratio)
                            num = (C_norm * W_g * qv).sum(dim=-1)
                            den = (C_norm * qv * qv).sum(dim=-1)
                            alpha = torch.where(den > 1e-12, (num / den.clamp_min(1e-12)).clamp(1e-6, 65504.0), alpha)

                        Q_idx = q_g.reshape(M, W_p.shape[1])
                        scales_fp16 = alpha.to(torch.float16)
                        W_q = _index_to_level_value(Q_idx, ratio) * scales_fp16.float().repeat_interleave(eff_gk, dim=1)
                        U_f, V_f = qmod.compute_full_hessian_svd(W_rot - W_q, hf_gpu.L_chol, rank=16, seed=it)
                        U_q, V_q, u_sc, v_sc = qmod.quantize_uv_int8(U_f, V_f)
                        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
                        UV = U_dq @ V_dq

                    W_hat_rot = W_q + UV
                    err = W_rot - W_hat_rot
                    wL = W_rot @ hf_gpu.L_chol
                    eL = err @ hf_gpu.L_chol
                    ws = 10.0 * math.log10(float((wL * wL).mean().item()) / max(float((eL * eL).mean().item()), 1e-12))
                    e_act, p0_act, p2_act = qmod._entropy_from_indices(Q_idx, mode)
                    wsqnrs.append(ws); p0s.append(p0_act); p2s.append(p2_act); ents.append(e_act)
                    worst.append((ws, f"L{li}.{r}", float(W_orig.abs().max().item()), float(W_hat_rot.abs().max().item())))

                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)[:, :K_raw]
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                del hf_gpu

        ppl = eval_ppl(model)
        worst.sort()
        print(
            f"[DIAG] {label:34s} | PPL={ppl:8.4f} | ent={np.mean(ents):.3f} | "
            f"wSQNR={np.mean(wsqnrs):.2f} dB (min={worst[0][0]:.2f} @ {worst[0][1]}) | "
            f"p0={np.mean(p0s):.3f} p2={np.mean(p2s):.3f} | {time.perf_counter()-t1:.1f}s",
            flush=True,
        )
        print("   worst 3:", [(round(x[0], 2), x[1], round(x[2], 3), round(x[3], 3)) for x in worst[:3]], flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("diag_qwen3_1.7b", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"bf16_ppl": bf16_ppl, "seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = diagnose.remote()
    print(res)
