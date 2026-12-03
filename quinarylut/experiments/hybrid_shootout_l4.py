"""Head-to-head matched-BPW test (~$0.04 on L4): Pure Ternary Mixed-BPW vs Hybrid Ternary4+Quinary3 + Auto-Sensitivity."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-hybrid-shootout")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_hybrid_shootout() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.huffman import build_codebook
    from quinarylut.quant.quinary import (
        HessianFactors,
        _index_to_level_value,
        dequantize_uv,
        quantize_linear_layer,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    joined = "\n\n".join(t for t in ds_test["text"] if t.strip())
    eval_ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0][: 32 * 512].view(32, 512)

    @torch.no_grad()
    def eval_ppl(mdl: nn.Module) -> float:
        nll, toks = 0.0, 0
        for i in range(32):
            inp = eval_ids[i : i + 1].to(device)
            logits = mdl(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction="sum")
            nll += float(loss.item())
            toks += int(inp[:, 1:].numel())
        return math.exp(nll / toks)

    def gpu_huffman_bits(Q_idx: torch.Tensor, mode: str) -> float:
        M, K = Q_idx.shape
        if mode == "ternary":
            pad = (-K) % 4
            q = torch.nn.functional.pad(Q_idx, (0, pad)) if pad else Q_idx
            u = (q.to(torch.int32) + 1).reshape(-1, 4)
            sym = u[:, 0] * 27 + u[:, 1] * 9 + u[:, 2] * 3 + u[:, 3]
            counts = torch.bincount(sym, minlength=81).cpu().numpy()
            cb = build_codebook(counts, mode="ternary4", l_max=10)
        else:
            pad = (-K) % 3
            q = torch.nn.functional.pad(Q_idx, (0, pad)) if pad else Q_idx
            u = (q.to(torch.int32) + 2).reshape(-1, 3)
            sym = u[:, 0] * 25 + u[:, 1] * 5 + u[:, 2]
            counts = torch.bincount(sym, minlength=125).cpu().numpy()
            cb = build_codebook(counts, mode="quinary3", l_max=10)
        return float(np.sum(counts * cb.code_lens.astype(np.int64)))

    bf16_ppl = eval_ppl(model)
    print(f"[REF] BF16 WikiText-2 PPL (32x512) = {bf16_ppl:.4f}", flush=True)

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

    def run_cfg(
        name: str,
        *,
        attn_mode: str,
        attn_ratio: float,
        attn_p0: float,
        attn_p2: float,
        attn_gk: int,
        edge_mode: str,
        edge_ratio: float,
        edge_p0: float,
        edge_p2: float,
        edge_gk: int,
        mlp_p0: float,
        mlp_gk: int,
        auto_promote_wsqnr: float = 0.0,
    ) -> dict[str, Any]:
        tc = time.perf_counter()
        tot_w = 0
        tot_stream_bits = 0.0
        tot_scale_bits = 0.0
        tot_ent_bits = 0.0
        wsqnrs, sqnrs = [], []
        worst = []
        promoted = 0

        for li in range(n_layers):
            is_edge = (li < 2) or (li >= n_layers - 2)
            for sname, roles in subspace_names:
                L_c, U_g, hd, df = h_factors_cpu[(li, sname)]
                hf_gpu = HessianFactors(L_c.to(device), U_g.to(device), hd.to(device), df)
                for r in roles:
                    mod = _get_mod(layers[li], r)
                    W_orig = orig_w[(li, r)].to(device=device, dtype=torch.float32)
                    M, K_raw = W_orig.shape
                    W_p, _ = pad_to_multiple(W_orig, H_BLOCK)
                    W_rot = block_hadamard_transform(W_p, H_BLOCK)

                    is_attn = r.startswith("self_attn.")
                    if is_attn:
                        mode, ratio, p0, p2, gk = attn_mode, attn_ratio, attn_p0, attn_p2, attn_gk
                    elif is_edge:
                        mode, ratio, p0, p2, gk = edge_mode, edge_ratio, edge_p0, edge_p2, edge_gk
                    else:
                        mode, ratio, p0, p2, gk = "ternary", 2.0, mlp_p0, 0.0, mlp_gk

                    qres = quantize_linear_layer(
                        W_rot,
                        hf_gpu,
                        mode=mode,  # type: ignore[arg-type]
                        target_p0=p0,
                        target_p2=p2,
                        ratio=ratio,
                        group_k=gk,
                        rank=16,
                        n_iters=2,
                        gptq_block_size=64,
                        refit_scales=True,
                    )

                    # Auto-sensitivity promotion: if a bulk ternary MLP layer collapses below threshold, upgrade to quinary3!
                    if (
                        auto_promote_wsqnr > 0.0
                        and mode == "ternary"
                        and qres.weighted_sqnr_db < auto_promote_wsqnr
                    ):
                        promoted += 1
                        qres = quantize_linear_layer(
                            W_rot,
                            hf_gpu,
                            mode="quinary",
                            target_p0=0.45,
                            target_p2=0.18,
                            ratio=attn_ratio,
                            group_k=256,
                            rank=16,
                            n_iters=2,
                            gptq_block_size=64,
                            refit_scales=True,
                        )
                        mode = "quinary"

                    raw_bits = gpu_huffman_bits(qres.Q_idx, mode)
                    n_w = M * W_p.shape[1]
                    tot_w += n_w
                    tot_stream_bits += raw_bits
                    tot_scale_bits += float(qres.scales.numel() * 16)
                    tot_ent_bits += qres.entropy_bpw * n_w
                    wsqnrs.append(qres.weighted_sqnr_db)
                    sqnrs.append(qres.sqnr_db)
                    worst.append((qres.weighted_sqnr_db, f"L{li}.{r}"))

                    U_dq, V_dq = dequantize_uv(qres.U, qres.V, qres.u_scale, qres.v_scale)
                    W_hat_rot = (
                        _index_to_level_value(qres.Q_idx, qres.ratio)
                        * qres.scales.to(torch.float32).repeat_interleave(qres.group_k, dim=1)
                        + U_dq @ V_dq
                    )
                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)[:, :K_raw]
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                del hf_gpu

        ppl = eval_ppl(model)
        huff_bpw = tot_stream_bits / tot_w
        scale_bpw = tot_scale_bits / tot_w
        # Honest 27B total BPW: exact stream + exact scales + 0.045 (2-way ILP meta) + 0.074 (rank-32 INT8 SVD)
        proj_27b = huff_bpw + scale_bpw + 0.045 + 0.074
        worst.sort()
        rec = {
            "name": name,
            "ppl": round(ppl, 4),
            "huff_bpw": round(huff_bpw, 4),
            "scale_bpw": round(scale_bpw, 4),
            "proj_27b_bpw": round(proj_27b, 4),
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": round(worst[0][0], 2),
            "min_layer": worst[0][1],
            "mean_sqnr": round(float(np.mean(sqnrs)), 2),
            "promoted": promoted,
            "sec": round(time.perf_counter() - tc, 1),
        }
        print(
            f"[HYBRID] {name:30s} | PPL={ppl:8.3f} | huff={huff_bpw:.4f} | sc={scale_bpw:.4f} | "
            f"proj27B={proj_27b:.4f} BPW | wSQNR={rec['mean_wsqnr']:.2f} (min={rec['min_wsqnr']:.2f} {rec['min_layer']}) | "
            f"promo={promoted} ({rec['sec']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    rows = [
        # 1. Pure Ternary4 Mixed-BPW ceiling (Attn at p0=0.20, near max ternary capacity 1.585 BPW)
        run_cfg(
            "B_Ternary4_Mix_Ceiling",
            attn_mode="ternary", attn_ratio=2.0, attn_p0=0.20, attn_p2=0.0, attn_gk=256,
            edge_mode="ternary", edge_ratio=2.0, edge_p0=0.55, edge_p2=0.0, edge_gk=512,
            mlp_p0=0.78, mlp_gk=1024,
        ),
        # 2. Hybrid Ternary4-MLP + Quinary3-Attn (r=2.00 = {-2,-1,0,+1,+2}) at matched ~1.25 BPW
        run_cfg(
            "C_Hybrid_TernMLP_Quin_r2.00",
            attn_mode="quinary", attn_ratio=2.00, attn_p0=0.40, attn_p2=0.20, attn_gk=256,
            edge_mode="quinary", edge_ratio=2.00, edge_p0=0.60, edge_p2=0.10, edge_gk=512,
            mlp_p0=0.78, mlp_gk=1024,
        ),
        # 3. Hybrid Ternary4-MLP + Quinary3-Attn (r=2.25 = {-9,-4,0,+4,+9}) at matched ~1.25 BPW
        run_cfg(
            "D_Hybrid_TernMLP_Quin_r2.25",
            attn_mode="quinary", attn_ratio=2.25, attn_p0=0.40, attn_p2=0.20, attn_gk=256,
            edge_mode="quinary", edge_ratio=2.25, edge_p0=0.60, edge_p2=0.10, edge_gk=512,
            mlp_p0=0.78, mlp_gk=1024,
        ),
        # 4. Hybrid + Auto-Sensitivity promotion of worst MLP layers (< 10.5 dB wSQNR -> quinary3)
        run_cfg(
            "E_Hybrid_AutoSens_r2.00",
            attn_mode="quinary", attn_ratio=2.00, attn_p0=0.40, attn_p2=0.20, attn_gk=256,
            edge_mode="quinary", edge_ratio=2.00, edge_p0=0.60, edge_p2=0.10, edge_gk=512,
            mlp_p0=0.78, mlp_gk=1024,
            auto_promote_wsqnr=10.5,
        ),
    ]

    dt = time.perf_counter() - t0
    sp = _record_spend("hybrid_shootout_qwen3_1.7b", "L4", dt)
    payload = {"bf16_ppl": round(bf16_ppl, 4), "rows": rows, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "hybrid_shootout_qwen3_1.7b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_hybrid_shootout.remote()
    print("\n=== HYBRID TERNARY4 + QUINARY3 SHOOTOUT (Qwen3-1.7B, pre-distillation) ===")
    print(f"  0_BF16_Baseline                | PPL={res['bf16_ppl']:8.4f} | 16.0000 BPW")
    for r in res["rows"]:
        print(
            f"  {r['name']:30s} | PPL={r['ppl']:8.3f} | huff={r['huff_bpw']:.4f} | "
            f"proj27B={r['proj_27b_bpw']:.4f} BPW | wSQNR={r['mean_wsqnr']:.2f} dB (min={r['min_wsqnr']:.2f}) | promo={r['promoted']}"
        )
    print(f"\nTotal L4 time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
