"""Fast CUDA-accelerated Ternary vs Adaptive QuinaryLUT shootout on Modal L4 (~$0.02)."""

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

app = modal.App("quinarylut-shootout")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_shootout() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import gptq_block64_step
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

    # 1. Verify CUDA Block-64 GPTQ kernel matches CPU reference to <1e-4 before running
    tc_comp = time.perf_counter()
    torch.manual_seed(42)
    M_t, bw_t = 256, 64
    W_t = torch.randn((M_t, bw_t), device=device)
    U_t = torch.triu(torch.randn((bw_t, bw_t), device=device) * 0.05)
    U_t.fill_diagonal_(1.0)
    sc_t = torch.rand((M_t, 2), device=device) * 0.2 + 0.05
    t01_t = torch.rand((M_t, bw_t), device=device) * 0.5 + 0.1
    t12_t = t01_t + torch.rand((M_t, bw_t), device=device) * 0.5 + 0.1
    invd_t = 1.0 / torch.diag(U_t)
    for is_q in (False, True):
        Q_gpu, E_gpu = gptq_block64_step(
            W_t, U_t, sc_t, t01_t, t12_t if is_q else None, invd_t, 0, 32, 2.25
        )
        Q_cpu, E_cpu = gptq_block64_step(
            W_t.cpu(), U_t.cpu(), sc_t.cpu(), t01_t.cpu(), t12_t.cpu() if is_q else None, invd_t.cpu(), 0, 32, 2.25
        )
        max_q_diff = int((Q_gpu.cpu() - Q_cpu).abs().max().item())
        max_e_diff = float((E_gpu.cpu() - E_cpu).abs().max().item())
        assert max_q_diff == 0 and max_e_diff < 1e-4, f"CUDA GPTQ mismatch: q={max_q_diff}, e={max_e_diff}"
    print(f"[CHECK] CUDA Block-64 GPTQ kernel verified exact (compile/load: {time.perf_counter() - tc_comp:.1f}s)", flush=True)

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

    # (name, mode, ratio, mlp_p0, mlp_p2, attn_p0, attn_p2, gk, refit)
    configs = [
        ("1_EntroLUT_Tern_NoRefit",     "ternary", 2.00, 0.75, 0.00, 0.75, 0.00, 1024, False),
        ("2_Ternary_FullHRefit",        "ternary", 2.00, 0.75, 0.00, 0.75, 0.00, 1024, True),
        ("3_Quinary_r2.25_SameBit",     "quinary", 2.25, 0.78, 0.04, 0.78, 0.04, 1024, True),
        ("4_Quinary_r2.25_Mix_1.25BPW", "quinary", 2.25, 0.78, 0.04, 0.50, 0.16,  256, True),
        ("5_Quinary_r2.50_Mix_1.25BPW", "quinary", 2.50, 0.78, 0.04, 0.50, 0.16,  256, True),
        ("6_Quinary_r2.25_Mix_1.50BPW", "quinary", 2.25, 0.68, 0.07, 0.40, 0.22,  256, True),
    ]

    rows = []
    for name, mode, ratio, mlp_p0, mlp_p2, attn_p0, attn_p2, gk, refit in configs:
        tc = time.perf_counter()
        tot_w = 0
        tot_stream_bits = 0.0
        tot_ent_bits = 0.0
        wsqnrs, sqnrs, p0s, p2s = [], [], [], []
        worst = []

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
                    p0 = attn_p0 if is_attn else mlp_p0
                    p2 = attn_p2 if is_attn else mlp_p2
                    if "Mix" in name and is_edge and not is_attn:
                        p0 = max(0.50, p0 - 0.10)
                        p2 = min(0.16, p2 + 0.04)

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
                        refit_scales=refit,
                    )

                    raw_bits = gpu_huffman_bits(qres.Q_idx, mode)
                    n_w = M * W_p.shape[1]
                    tot_w += n_w
                    tot_stream_bits += raw_bits
                    tot_ent_bits += qres.entropy_bpw * n_w
                    wsqnrs.append(qres.weighted_sqnr_db)
                    sqnrs.append(qres.sqnr_db)
                    p0s.append(qres.p0)
                    p2s.append(qres.p2)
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
        avg_ent = tot_ent_bits / tot_w
        proj_27b = huff_bpw + 0.045 + (16.0 / gk) + 0.074
        worst.sort()
        rec = {
            "name": name,
            "ppl": round(ppl, 4),
            "ent_bpw": round(avg_ent, 4),
            "huff_bpw": round(huff_bpw, 4),
            "proj_27b_bpw": round(proj_27b, 4),
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "min_wsqnr": round(worst[0][0], 2),
            "min_layer": worst[0][1],
            "mean_sqnr": round(float(np.mean(sqnrs)), 2),
            "p0": round(float(np.mean(p0s)), 3),
            "p2": round(float(np.mean(p2s)), 3),
            "sec": round(time.perf_counter() - tc, 1),
        }
        rows.append(rec)
        print(
            f"[SHOOTOUT] {name:28s} | PPL={ppl:8.3f} | huff={huff_bpw:.4f} | proj27B={proj_27b:.4f} BPW | "
            f"wSQNR={rec['mean_wsqnr']:.2f} (min={rec['min_wsqnr']:.2f} {rec['min_layer']}) | "
            f"SQNR={rec['mean_sqnr']:.2f} | p0={rec['p0']:.3f} p2={rec['p2']:.3f} ({rec['sec']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    sp = _record_spend("shootout_qwen3_1.7b_cuda", "L4", dt)
    payload = {"bf16_ppl": round(bf16_ppl, 4), "rows": rows, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "shootout_qwen3_1.7b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_shootout.remote()
    print("\n=== SHOOTOUT SUMMARY (Qwen3-1.7B, pre-distillation) ===")
    print(f"  0_BF16_Baseline              | PPL={res['bf16_ppl']:8.4f} | 16.0000 BPW")
    for r in res["rows"]:
        print(
            f"  {r['name']:28s} | PPL={r['ppl']:8.3f} | huff={r['huff_bpw']:.4f} | "
            f"proj27B={r['proj_27b_bpw']:.4f} BPW | wSQNR={r['mean_wsqnr']:.2f} dB (min={r['min_wsqnr']:.2f}) | {r['sec']}s"
        )
    print(f"\nTotal L4 time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
