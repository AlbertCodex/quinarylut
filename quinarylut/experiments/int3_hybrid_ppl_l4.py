"""Fast (~$0.02 on L4) pre-distill quality proof of Ternary4-MLP + PackedINT3-Attn/Edge on Qwen3-1.7B."""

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

app = modal.App("quinarylut-int3-ppl")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_int3_ppl() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import (
        HessianFactors,
        _index_to_level_value,
        dequantize_uv,
        quantize_linear_layer,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    os.environ["HF_HUB_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False, local_files_only=True
    )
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
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction="sum")
            nll += float(loss.item())
            toks += int(inp[:, 1:].numel())
        return math.exp(nll / toks)

    bf16_ppl = eval_ppl(model)
    print(f"[REF] BF16 WikiText-2 Test PPL = {bf16_ppl:.4f}", flush=True)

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
    h_factors_cpu = torch.load(Path(VOL_PATH) / f"hessians_{MODEL_ID.replace('/', '_')}_c64.pt", map_location="cpu", weights_only=False)

    def test_hybrid(name: str, *, promote_wsqnr: float = 0.0, mlp_p0: float = 0.78) -> dict[str, Any]:
        tc = time.perf_counter()
        wsqnrs, worst = [], []
        n_int3, n_tern = 0, 0
        w_int3, w_tern = 0, 0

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

                    use_int3 = is_attn or is_edge
                    if not use_int3:
                        qres = quantize_linear_layer(
                            W_rot, hf_gpu, mode="ternary", target_p0=mlp_p0, target_p2=0.0,
                            ratio=2.0, group_k=1024, rank=16, n_iters=2, gptq_block_size=64, refit_scales=True,
                        )
                        if promote_wsqnr > 0.0 and qres.weighted_sqnr_db < promote_wsqnr:
                            use_int3 = True
                        else:
                            n_tern += 1
                            w_tern += M * K_raw
                            wsqnrs.append(qres.weighted_sqnr_db)
                            worst.append((qres.weighted_sqnr_db, f"L{li}.{r}"))
                            U_dq, V_dq = dequantize_uv(qres.U, qres.V, qres.u_scale, qres.v_scale)
                            W_hat_rot = (
                                _index_to_level_value(qres.Q_idx, 2.0)
                                * qres.scales.to(torch.float32).repeat_interleave(qres.group_k, dim=1)
                                + U_dq @ V_dq
                            )

                    if use_int3:
                        ires = quantize_linear_int3(W_rot, hf_gpu, group_k=256, rank=16, n_iters=2)
                        n_int3 += 1
                        w_int3 += M * K_raw
                        wsqnrs.append(ires.weighted_sqnr_db)
                        worst.append((ires.weighted_sqnr_db, f"L{li}.{r}"))
                        U_dq, V_dq = dequantize_uv(ires.U, ires.V, ires.u_scale, ires.v_scale)
                        W_hat_rot = (
                            (2.0 * ires.U_codes.float() - 7.0)
                            * ires.scales.to(torch.float32).repeat_interleave(ires.group_k, dim=1)
                            + U_dq @ V_dq
                        )

                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)[:, :K_raw]
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                del hf_gpu

        ppl = eval_ppl(model)
        worst.sort()
        frac_int3 = w_int3 / float(w_int3 + w_tern)
        rec = {
            "name": name,
            "ppl": round(ppl, 4),
            "frac_int3": round(frac_int3, 3),
            "n_int3": n_int3,
            "n_tern": n_tern,
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": round(worst[0][0], 2),
            "min_layer": worst[0][1],
            "sec": round(time.perf_counter() - tc, 1),
        }
        print(
            f"[INT3-HYBRID] {name:30s} | PPL={ppl:7.3f} | int3_w={frac_int3*100:4.1f}% ({n_int3} layers) | "
            f"wSQNR={rec['mean_wsqnr']:.2f} (min={rec['min_wsqnr']:.2f} {rec['min_layer']}) ({rec['sec']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    rows = [
        test_hybrid("A_Tern4MLP_INT3AttnEdge", promote_wsqnr=0.0, mlp_p0=0.78),
        test_hybrid("B_Tern4MLP_INT3AttnEdge_Auto9.5", promote_wsqnr=9.5, mlp_p0=0.78),
    ]
    dt = time.perf_counter() - t0
    sp = _record_spend("int3_hybrid_ppl_l4", "L4", dt)
    payload = {"bf16_ppl": round(bf16_ppl, 4), "rows": rows, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "int3_hybrid_ppl_l4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_int3_ppl.remote()
    print(f"\n=== TERNARY4-MLP + PACKED-INT3-ATTN PPL (Qwen3-1.7B, PRE-DISTILL!) ===")
    print(f"  0_BF16_Baseline                | PPL={res['bf16_ppl']:7.4f}")
    for r in res["rows"]:
        print(
            f"  {r['name']:30s} | PPL={r['ppl']:7.3f} | wSQNR={r['mean_wsqnr']:.2f} dB (min={r['min_wsqnr']:.2f} {r['min_layer']})"
        )
    print(f"  Est cost: ${res['spend']['est_usd']:.4f}")
