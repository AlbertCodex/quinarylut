"""Stage 6A: 60-second ($0.02) Quality Ablation for QuinaryLUT v9 Zero-Huffman Formats on Qwen3-1.7B.

Compares exact pre-distillation WikiText-2 Test PPL (32x512) for:
  - BF16 Reference (19.78)
  - A: PackedTrit5 (1.625 BPW, dense optimal ternary p0~0.38, R=32) MLP + PackedINT3 (3.0 BPW, R=0) Attn/Edge
  - B: PackedTrit5 (1.625 BPW, R=0 PURE 1-LAUNCH!) MLP + PackedINT2 (2.0 BPW, R=0) Attn-Out + PackedINT3 (R=0) QKV/Edge
  - C: PackedINT2 (2.000 BPW, {-3,-1,+1,+3}, R=0 PURE 1-LAUNCH!) MLP + PackedINT2/INT3 (R=0) Attn/Edge
  - D: PackedINT2 (2.000 BPW, R=32) MLP + PackedINT3 (3.0 BPW, R=0) Attn/Edge
"""

from __future__ import annotations

import copy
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

app = modal.App("quinarylut-ablate-v9")


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_ablate_v9() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2, quantize_linear_trit5
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import dequantize_uv, prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_id = "Qwen/Qwen3-1.7B"
    os.environ["HF_HUB_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        local_files_only=True,
    )
    base_model.eval()
    orig_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # Load cached FineWeb-Edu calibration (64 x 512)
    calib_all = torch.load(f"{VOL_PATH}/fineweb_edu_Qwen_Qwen3-1.7B_s512_n672.pt", map_location="cpu", weights_only=True)
    calib_ids = calib_all[:64].to(device)

    # Load WikiText-2 Test (32 x 512)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(t for t in ds["text"] if t)
    tok_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    eval_chunks = torch.tensor([tok_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long, device=device)

    @torch.inference_mode()
    def eval_ppl(m: nn.Module) -> float:
        nll = 0.0
        ntok = 0
        for i in range(0, 32, 4):
            ids = eval_chunks[i : i + 4]
            logits = m(ids).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item())
            ntok += int(targets.numel())
        return math.exp(nll / ntok)

    # Pre-collect exact BF16 rotated Hessians once across all 28 layers (fast parallel ablation!)
    n_layers = len(base_model.model.layers)
    H_cache: dict[tuple[int, str], torch.Tensor] = {}
    tok_cnt: dict[tuple[int, str], int] = {}
    hooks = []

    def mk_hook(li: int, sname: str) -> Any:
        def _hk(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x2d = inp[0].detach().reshape(-1, inp[0].shape[-1])
            xr = block_hadamard_transform(x2d, H_BLOCK).to(torch.float32)
            g = xr.t() @ xr
            key = (li, sname)
            if key not in H_cache:
                H_cache[key] = g.cpu()
                tok_cnt[key] = int(xr.shape[0])
            else:
                H_cache[key].add_(g.cpu())
                tok_cnt[key] += int(xr.shape[0])
        return _hk

    for li, layer in enumerate(base_model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk_hook(li, "attn_in")))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_hook(li, "attn_out")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_hook(li, "mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk_hook(li, "mlp_down")))

    with torch.inference_mode():
        for i in range(0, 64, 4):
            _ = base_model(calib_ids[i : i + 4])
    for hk in hooks:
        hk.remove()
    for k in list(H_cache.keys()):
        H_cache[k] = H_cache[k] / max(1, tok_cnt[k])

    ppl_bf16 = eval_ppl(base_model)
    print(f"[REF] BF16 WikiText-2 PPL = {ppl_bf16:.3f} (Hessians cached in {time.perf_counter() - t0:.1f}s)", flush=True)

    configs = [
        # (name, mlp_fmt, mlp_gk, mlp_rank, attn_qkv_fmt, attn_out_fmt, attn_rank, edge_fmt)
        ("A_Trit5_R32_INT3_R0",    "trit5", 256, 32, "int3", "int3",  0, "int3"),
        ("B_Trit5_R0_INT2o_R0",    "trit5", 256,  0, "int3", "int2",  0, "int3"),
        ("C_Trit5_R32_INT2o_R0",   "trit5", 256, 32, "int3", "int2",  0, "int3"),
        ("D_INT2_R0_ALL_PURE1L",   "int2",  256,  0, "int3", "int2",  0, "int3"),
        ("E_INT2_R32_INT3_R0",     "int2",  256, 32, "int3", "int3",  0, "int3"),
    ]

    results: list[dict[str, Any]] = [{"name": "BF16_Ref", "ppl": round(ppl_bf16, 3), "mean_wsqnr": 99.0}]

    for name, mlp_fmt, mlp_gk, mlp_rank, qkv_fmt, out_fmt, attn_rank, edge_fmt in configs:
        tc = time.perf_counter()
        # Restore exact BF16 weights
        base_model.load_state_dict(orig_sd, strict=True)
        wsqnrs: list[float] = []
        mlp_wsqnrs: list[float] = []
        p0s: list[float] = []

        for li, layer in enumerate(base_model.model.layers):
            is_edge = (li < 2) or (li >= n_layers - 2)
            groups = [
                ("attn_in",  [("self_attn.q_proj", qkv_fmt), ("self_attn.k_proj", qkv_fmt), ("self_attn.v_proj", qkv_fmt)]),
                ("attn_out", [("self_attn.o_proj", out_fmt)]),
                ("mlp_in",   [("mlp.gate_proj", mlp_fmt), ("mlp.up_proj", mlp_fmt)]),
                ("mlp_down", [("mlp.down_proj", mlp_fmt)]),
            ]
            for sname, roles in groups:
                hf = prepare_full_hessian_factors(H_cache[(li, sname)].to(device), damp_frac=0.01)
                for dotted, fmt in roles:
                    is_mlp = sname.startswith("mlp")
                    actual_fmt = edge_fmt if is_edge else fmt
                    rk = attn_rank if (not is_mlp or is_edge) else mlp_rank
                    gk = 256 if actual_fmt in ("int3", "int2") else mlp_gk

                    mod = layer
                    for part in dotted.split("."):
                        mod = getattr(mod, part)
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    W_rot = block_hadamard_transform(W_orig, H_BLOCK)

                    if actual_fmt == "int3":
                        res = quantize_linear_int3(W_rot, hf, group_k=gk, rank=rk, n_iters=2)
                        U_dq, V_dq = dequantize_uv(res.U, res.V, res.u_scale, res.v_scale)
                        W_hat_rot = (2.0 * res.U_codes.float() - 7.0) * res.scales.float().repeat_interleave(gk, dim=1)
                        if rk > 0:
                            W_hat_rot = W_hat_rot + U_dq @ V_dq
                    elif actual_fmt == "int2":
                        res = quantize_linear_int2(W_rot, hf, group_k=gk, rank=rk, n_iters=2)
                        U_dq, V_dq = dequantize_uv(res.U, res.V, res.u_scale, res.v_scale)
                        W_hat_rot = (2.0 * res.U_codes.float() - 3.0) * res.scales.float().repeat_interleave(gk, dim=1)
                        if rk > 0:
                            W_hat_rot = W_hat_rot + U_dq @ V_dq
                    else:
                        res = quantize_linear_trit5(W_rot, hf, group_k=gk, rank=rk, n_iters=2)
                        U_dq, V_dq = dequantize_uv(res.U, res.V, res.u_scale, res.v_scale)
                        W_hat_rot = res.Q_idx.float() * res.scales.float().repeat_interleave(gk, dim=1)
                        if rk > 0:
                            W_hat_rot = W_hat_rot + U_dq @ V_dq
                        p0s.append(res.p0)

                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                    wsqnrs.append(res.weighted_sqnr_db)
                    if is_mlp and not is_edge:
                        mlp_wsqnrs.append(res.weighted_sqnr_db)
                del hf

        ppl = eval_ppl(base_model)
        rec = {
            "name": name,
            "ppl": round(ppl, 3),
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "mlp_wsqnr": round(float(np.mean(mlp_wsqnrs)), 2),
            "trit5_p0": round(float(np.mean(p0s)), 3) if p0s else None,
            "sec": round(time.perf_counter() - tc, 1),
        }
        results.append(rec)
        print(
            f"[V9] {name:24s} | PPL={ppl:7.3f} (BF16={ppl_bf16:.2f}) | "
            f"mean_wSQNR={rec['mean_wsqnr']:5.2f} dB | mlp_wSQNR={rec['mlp_wsqnr']:5.2f} dB | "
            f"p0={rec['trit5_p0']} | {rec['sec']}s",
            flush=True,
        )

    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_v9_zero_huffman", "L4", dt)
    payload = {"results": results, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "ablate_v9_l4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_ablate_v9.remote()
    print("\n=== QUINARYLUT v9 ZERO-HUFFMAN QUALITY ABLATION (Qwen3-1.7B, 0 distill steps) ===")
    for r in res["results"]:
        print(
            f"  {r['name']:24s} | WikiText-2 PPL = {r['ppl']:7.3f} | "
            f"mean_wSQNR = {r['mean_wsqnr']:5.2f} dB | mlp_wSQNR = {r.get('mlp_wsqnr', '-')} | p0 = {r.get('trit5_p0', '-')}"
        )
    print(f"  Total: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
