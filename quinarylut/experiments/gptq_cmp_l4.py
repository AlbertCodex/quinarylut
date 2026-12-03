"""Fast GPTQ comparison (~$0.03 on L4): Ternary vs Fixed Quinary + group_k + dampening check."""

from __future__ import annotations

import gc
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-gptq-cmp")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_gptq_compare() -> dict[str, Any]:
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
    print(f"[REF] BF16 PPL (16x512) = {bf16_ppl:.4f}", flush=True)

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

    # Sanity check: Hadamard roundtrip MUST equal BF16 PPL exactly!
    orig_w = {(li, r): _get_mod(layers[li], r).weight.detach().cpu().clone() for li in range(n_layers) for _, rs in subspace_names for r in rs}
    for li in range(n_layers):
        for _, rs in subspace_names:
            for r in rs:
                m = _get_mod(layers[li], r)
                w = orig_w[(li, r)].to(device=device, dtype=torch.float32)
                w_rt = block_hadamard_transform(block_hadamard_transform(w, H_BLOCK), H_BLOCK)
                with torch.no_grad():
                    m.weight.copy_(w_rt.to(torch.bfloat16))
    rt_ppl = eval_ppl(model)
    print(f"[SANITY] Hadamard H(H(W)) PPL = {rt_ppl:.4f} (diff={abs(rt_ppl - bf16_ppl):.5f})", flush=True)

    h_cache_path = Path(VOL_PATH) / f"hessians_{MODEL_ID.replace('/', '_')}_c64.pt"
    h_factors_cpu = torch.load(h_cache_path, map_location="cpu", weights_only=False)

    # Test 5 key configs WITH Full-H GPTQ (n_iters=2 -> ~55s/config!)
    # Compare:
    # 1) Ternary 1.00 (gk=1024)
    # 2) Quinary r=2.0 e=1.00 (gk=1024, fixed alpha init!)
    # 3) Quinary r=2.25 e=1.00 (gk=256!)
    # 4) Quinary r=2.25 MixedBPW (mlp=1.05, attn=1.45, gk=256)
    # 5) Quinary r=2.25 MixedBPW (mlp=1.25, attn=1.65, gk=256) -- ~1.5 BPW sweet spot!
    tests = [
        ("T1_Ternary_e1.00_gk1024", "ternary", 2.0, 1.00, 1.00, 1024),
        ("Q1_Quinary_r2.00_e1.00_gk1024", "quinary", 2.0, 1.00, 1.00, 1024),
        ("Q2_Quinary_r2.25_e1.00_gk256", "quinary", 2.25, 1.00, 1.00, 256),
        ("Q3_Quinary_Mix_1.05_1.45_gk256", "quinary", 2.25, 1.05, 1.45, 256),
        ("Q4_Quinary_Mix_1.25_1.65_gk256", "quinary", 2.25, 1.25, 1.65, 256),
    ]

    summary = []
    for name, mode, ratio, mlp_e, attn_e, gk in tests:
        tc = time.perf_counter()
        ents, wsqnrs, sqnrs, p0s, p2s = [], [], [], [], []
        worst = []
        tot_w = 0
        tot_ent_bits = 0.0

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

                    tgt_e = attn_e if r.startswith("self_attn.") else mlp_e
                    if "Mix" in name and is_edge:
                        tgt_e += 0.15

                    qres = quantize_linear_layer(
                        W_rot,
                        hf_gpu,
                        mode=mode,  # type: ignore[arg-type]
                        target_entropy=tgt_e,
                        ratio=ratio,
                        group_k=gk,
                        rank=16,
                        n_iters=2,
                    )
                    n_w = M * W_p.shape[1]
                    tot_w += n_w
                    tot_ent_bits += qres.entropy_bpw * n_w
                    ents.append(qres.entropy_bpw)
                    wsqnrs.append(qres.weighted_sqnr_db)
                    sqnrs.append(qres.sqnr_db)
                    p0s.append(qres.p0)
                    p2s.append(qres.p2)
                    worst.append((qres.weighted_sqnr_db, f"L{li}.{r}", qres.sqnr_db))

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
        avg_ent = tot_ent_bits / tot_w
        # Projected 27B total BPW = entropy + ~0.04 Huffman/slab + scales (16/gk) + 0.074 rank-32 INT8 SVD
        proj_27b = avg_ent + 0.045 + (16.0 / gk) + 0.074
        worst.sort()
        row = {
            "name": name,
            "ppl": round(ppl, 4),
            "avg_ent": round(avg_ent, 4),
            "proj_27b_bpw": round(proj_27b, 4),
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": round(worst[0][0], 2),
            "min_layer": worst[0][1],
            "mean_sqnr": round(float(np.mean(sqnrs)), 2),
            "p0": round(float(np.mean(p0s)), 3),
            "p2": round(float(np.mean(p2s)), 3),
            "sec": round(time.perf_counter() - tc, 1),
        }
        summary.append(row)
        print(
            f"[GPTQ] {name:30s} | PPL={ppl:8.3f} | ent={avg_ent:.3f} | proj27B={proj_27b:.3f} BPW | "
            f"wSQNR={row['mean_wsqnr']:.2f} (min={row['min_wsqnr']:.2f} {row['min_layer']}) | "
            f"SQNR={row['mean_sqnr']:.2f} | p0={row['p0']:.3f} p2={row['p2']:.3f} ({row['sec']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    sp = _record_spend("gptq_cmp_qwen3_1.7b", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"bf16_ppl": bf16_ppl, "rt_ppl": rt_ppl, "summary": summary, "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = run_gptq_compare.remote()
    print("\n=== FINAL COMPARISON ===")
    print(f"BF16 baseline PPL: {res['bf16_ppl']:.4f} | Hadamard sanity: {res['rt_ppl']:.4f}")
    for r in res["summary"]:
        print(
            f"  {r['name']:30s} | PPL={r['ppl']:8.3f} | ent={r['avg_ent']:.3f} | "
            f"proj27B={r['proj_27b_bpw']:.3f} BPW | wSQNR={r['mean_wsqnr']:.2f} dB | p0={r['p0']:.3f} p2={r['p2']:.3f}"
        )
    print(f"Spend: ${res['spend']['est_usd']:.4f}")
