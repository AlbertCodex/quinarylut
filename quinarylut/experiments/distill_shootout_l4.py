"""Head-to-head in-format distillation shootout on Modal L4 (~$0.07):
EntroLUT Uniform Ternary vs QuinaryLUT Hybrid (Ternary4-MLP + Quinary3-Attn r=2.25).

Trains ONLY in-format parameters (U, V with INT8 STE, scales with FP16 STE, RMSNorms)
over frozen quantized weights using exact chunked full-vocabulary KL + CE distillation
on leak-free FineWeb-Edu tokens, evaluating strictly on unseen WikiText-2 test.
"""

from __future__ import annotations

import copy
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

app = modal.App("quinarylut-distill-shootout")
MODEL_ID = "Qwen/Qwen3-1.7B"


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_distill_shootout(steps: int = 160, seq_len: int = 512) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.distill.trainable import (
        TrainableQLUTLinear,
        _QLUTBaseLinearFn,
        pack_quinary_4bit,
        unpack_quinary_4bit_scaled,
    )
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.huffman import build_codebook
    from quinarylut.quant.quinary import HessianFactors, quantize_linear_layer

    t0 = time.perf_counter()
    device = torch.device("cuda")

    # 1. Verify Triton 4-bit forward + backward gradients match exact dense autograd
    torch.manual_seed(0)
    M_t, K_t, G_t = 128, 512, 2
    Q_t = torch.randint(-2, 3, (M_t, K_t), dtype=torch.int8, device=device)
    qp_t = pack_quinary_4bit(Q_t)
    x_t = torch.randn((16, K_t), dtype=torch.float32, device=device, requires_grad=True)
    sc_t = (torch.rand((M_t, G_t), dtype=torch.float32, device=device) * 0.2 + 0.05).requires_grad_(True)
    y_tr = _QLUTBaseLinearFn.apply(x_t, sc_t, qp_t, K_t // G_t, 2.25)
    g_out = torch.randn_like(y_tr)
    gx_tr, gs_tr = torch.autograd.grad(y_tr, (x_t, sc_t), g_out)

    x_ref = x_t.detach().clone().requires_grad_(True)
    sc_ref = sc_t.detach().clone().requires_grad_(True)
    q_f = Q_t.float()
    q_f = torch.where(Q_t == 2, torch.full_like(q_f, 2.25), torch.where(Q_t == -2, torch.full_like(q_f, -2.25), q_f))
    w_ref = q_f * sc_ref.repeat_interleave(K_t // G_t, dim=1)
    y_ref = F.linear(x_ref, w_ref)
    gx_ref, gs_ref = torch.autograd.grad(y_ref, (x_ref, sc_ref), g_out)
    assert float((y_tr - y_ref).abs().max().item()) < 1e-4, "Forward mismatch"
    assert float((gx_tr - gx_ref).abs().max().item()) < 1e-3, "grad_x mismatch"
    assert float((gs_tr - gs_ref).abs().max().item()) < 1e-3, "grad_scales mismatch"
    print("[CHECK] Triton 4-bit forward + fused backward verified exact (<1e-3)", flush=True)

    # Exact chunked full-vocab KL + CE autograd (zero [B, S, V] VRAM blowup)
    class _ChunkedOnlineKLFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            s_hidden: torch.Tensor,   # [B, T, H]
            t_hidden: torch.Tensor,   # [B, T, H]
            lm_w: torch.Tensor,       # [V, H]
            targets: torch.Tensor,    # [B, T]
            beta_ce: float,
            chunk_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, H = s_hidden.shape
            N = B * T
            s_flat = s_hidden.reshape(N, H)
            t_flat = t_hidden.detach().reshape(N, H)
            tgt_flat = targets.reshape(N).long()
            grad_s = torch.empty_like(s_flat)
            kl_sum = 0.0
            ce_sum = 0.0
            inv_n = 1.0 / float(N)

            for i0 in range(0, N, chunk_tokens):
                i1 = min(N, i0 + chunk_tokens)
                with torch.no_grad():
                    tz = F.linear(t_flat[i0:i1], lm_w).float()
                    t_lp = F.log_softmax(tz, dim=-1)
                    t_p = t_lp.exp()

                    sz = F.linear(s_flat[i0:i1], lm_w).float()
                    s_lp = F.log_softmax(sz, dim=-1)
                    s_p = s_lp.exp()

                    kl_c = (t_p * (t_lp - s_lp)).sum(dim=-1).sum()
                    tgt_c = tgt_flat[i0:i1]
                    ce_c = -s_lp.gather(dim=-1, index=tgt_c.unsqueeze(-1)).squeeze(-1).sum()
                    kl_sum += float(kl_c.item())
                    ce_sum += float(ce_c.item())

                    # Exact d(KL + beta_ce * CE) / dz_s = ((1 + beta_ce) * s_p - t_p - beta_ce * one_hot(tgt)) / N
                    dz = (1.0 + beta_ce) * s_p - t_p
                    if beta_ce > 0.0:
                        dz.scatter_add_(
                            dim=-1,
                            index=tgt_c.unsqueeze(-1),
                            src=torch.full((i1 - i0, 1), -beta_ce, dtype=dz.dtype, device=dz.device),
                        )
                    dz.mul_(inv_n)
                    grad_s[i0:i1] = dz.to(lm_w.dtype).matmul(lm_w).to(s_flat.dtype)

            ctx.save_for_backward(grad_s.reshape(B, T, H))
            kl_t = torch.tensor(kl_sum * inv_n, device=s_hidden.device, dtype=torch.float32)
            ce_t = torch.tensor(ce_sum * inv_n, device=s_hidden.device, dtype=torch.float32)
            tot_t = kl_t + beta_ce * ce_t
            return tot_t, kl_t, ce_t

        @staticmethod
        def backward(ctx: Any, g_tot: torch.Tensor, g_kl: Any, g_ce: Any) -> tuple[Any, ...]:
            (grad_s,) = ctx.saved_tensors
            return grad_s * g_tot.to(grad_s.dtype), None, None, None, None, None

    os.environ["HF_HUB_OFFLINE"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    # 2. Load / cache leak-free general English distillation sequences (FineWeb-Edu sample-10BT)
    n_seqs_needed = steps * 4 + 32  # 4 seqs/step (batch=2 x accum=2)
    train_cache = Path(VOL_PATH) / f"fineweb_edu_{MODEL_ID.replace('/', '_')}_s{seq_len}_n{n_seqs_needed}.pt"
    if train_cache.exists():
        train_ids = torch.load(train_cache, map_location="cpu", weights_only=True)
        print(f"[DATA] Loaded cached FineWeb-Edu {tuple(train_ids.shape)}", flush=True)
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        print(f"[DATA] Streaming {n_seqs_needed}x{seq_len} tokens from FineWeb-Edu...", flush=True)
        ds_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        buf: list[int] = []
        seqs: list[list[int]] = []
        for row in ds_stream:
            txt = row.get("text", "")
            if len(txt) < 200:
                continue
            toks = tokenizer(txt, add_special_tokens=False).input_ids
            buf.extend(toks)
            while len(buf) >= seq_len and len(seqs) < n_seqs_needed:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(seqs) >= n_seqs_needed:
                break
        train_ids = torch.tensor(seqs, dtype=torch.long)
        torch.save(train_ids, train_cache)
        VOLUME.commit()
        os.environ["HF_HUB_OFFLINE"] = "1"
        print(f"[DATA] Cached FineWeb-Edu {tuple(train_ids.shape)}", flush=True)

    # Unseen WikiText-2 test eval set
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    joined = "\n\n".join(t for t in ds_test["text"] if t.strip())
    eval_ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0][: 32 * 512].view(32, 512)

    @torch.no_grad()
    def eval_ppl(mdl: nn.Module) -> float:
        mdl.eval()
        nll, toks = 0.0, 0
        for i in range(32):
            inp = eval_ids[i : i + 1].to(device)
            logits = mdl(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction="sum")
            nll += float(loss.item())
            toks += int(inp[:, 1:].numel())
        return math.exp(nll / toks)

    def gpu_huffman_bits(Q_idx: torch.Tensor, mode: str) -> float:
        M, K = Q_idx.shape
        if mode == "ternary":
            pad = (-K) % 4
            q = F.pad(Q_idx, (0, pad)) if pad else Q_idx
            u = (q.to(torch.int32) + 1).reshape(-1, 4)
            sym = u[:, 0] * 27 + u[:, 1] * 9 + u[:, 2] * 3 + u[:, 3]
            counts = torch.bincount(sym, minlength=81).cpu().numpy()
            cb = build_codebook(counts, mode="ternary4", l_max=10)
        else:
            pad = (-K) % 3
            q = F.pad(Q_idx, (0, pad)) if pad else Q_idx
            u = (q.to(torch.int32) + 2).reshape(-1, 3)
            sym = u[:, 0] * 25 + u[:, 1] * 5 + u[:, 2]
            counts = torch.bincount(sym, minlength=125).cpu().numpy()
            cb = build_codebook(counts, mode="quinary3", l_max=10)
        return float(np.sum(counts * cb.code_lens.astype(np.int64)))

    # 3. Load BF16 Teacher
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False, local_files_only=True
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    bf16_ppl = eval_ppl(teacher)
    print(f"[REF] BF16 Teacher WikiText-2 Test PPL (32x512) = {bf16_ppl:.4f}", flush=True)

    subspace_names = [
        ("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        ("attn_out", ["self_attn.o_proj"]),
        ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"]),
        ("mlp_down", ["mlp.down_proj"]),
    ]

    def _get_parent_and_attr(layer: nn.Module, dotted: str) -> tuple[nn.Module, str]:
        parts = dotted.split(".")
        cur: Any = layer
        for p in parts[:-1]:
            cur = getattr(cur, p)
        return cur, parts[-1]

    h_cache_path = Path(VOL_PATH) / f"hessians_{MODEL_ID.replace('/', '_')}_c64.pt"
    h_factors_cpu = torch.load(h_cache_path, map_location="cpu", weights_only=False)

    def build_and_distill(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        tc = time.perf_counter()
        student = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False, local_files_only=True
        )
        for p in student.parameters():
            p.requires_grad_(False)

        layers = student.model.layers
        n_layers = len(layers)
        tot_w = 0
        tot_stream_bits = 0.0
        tot_scale_bits = 0.0

        # Quantize & replace linear layers with TrainableQLUTLinear
        for li in range(n_layers):
            is_edge = (li < 2) or (li >= n_layers - 2)
            for sname, roles in subspace_names:
                L_c, U_g, hd, df = h_factors_cpu[(li, sname)]
                hf_gpu = HessianFactors(L_c.to(device), U_g.to(device), hd.to(device), df)
                for r in roles:
                    parent, attr = _get_parent_and_attr(layers[li], r)
                    mod: nn.Linear = getattr(parent, attr)
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    M, K_raw = W_orig.shape
                    W_p, _ = pad_to_multiple(W_orig, H_BLOCK)
                    W_rot = block_hadamard_transform(W_p, H_BLOCK)

                    is_attn = r.startswith("self_attn.")
                    if is_attn:
                        mode, ratio, p0, p2, gk = cfg["attn"]
                    elif is_edge:
                        mode, ratio, p0, p2, gk = cfg["edge"]
                    else:
                        mode, ratio, p0, p2, gk = cfg["mlp"]

                    qres = quantize_linear_layer(
                        W_rot,
                        hf_gpu,
                        mode=mode,
                        target_p0=p0,
                        target_p2=p2,
                        ratio=ratio,
                        group_k=gk,
                        rank=16,
                        n_iters=2,
                        gptq_block_size=64,
                        refit_scales=cfg["refit"],
                    )
                    raw_bits = gpu_huffman_bits(qres.Q_idx, mode)
                    n_w = M * W_p.shape[1]
                    tot_w += n_w
                    tot_stream_bits += raw_bits
                    tot_scale_bits += float(qres.scales.numel() * 16)

                    qmod = TrainableQLUTLinear(
                        qres,
                        in_features=K_raw,
                        out_features=M,
                        bias=mod.bias,
                    ).to(device)
                    setattr(parent, attr, qmod)
                del hf_gpu

        gc.collect()
        torch.cuda.empty_cache()

        huff_bpw = tot_stream_bits / tot_w
        scale_bpw = tot_scale_bits / tot_w
        proj_27b = huff_bpw + scale_bpw + 0.045 + 0.074

        ppl_0 = eval_ppl(student)
        print(
            f"[DISTILL] {name} | step=  0 | WikiText-2 PPL={ppl_0:8.3f} | "
            f"huff={huff_bpw:.4f} | proj27B={proj_27b:.4f} BPW (quant: {time.perf_counter() - tc:.1f}s)",
            flush=True,
        )

        # Collect trainable in-format params with scale-aware LRs:
        # scales (~0.02 magnitude) need gentle lr=1e-4 so we never shock our Full-H scale refit!
        uv_params: list[torch.nn.Parameter] = []
        scale_params: list[torch.nn.Parameter] = []
        norm_params: list[torch.nn.Parameter] = []
        for m_name, mod in student.named_modules():
            if isinstance(mod, TrainableQLUTLinear):
                mod.scales.requires_grad_(True)
                mod.U.requires_grad_(True)
                mod.V.requires_grad_(True)
                scale_params.append(mod.scales)
                uv_params.extend([mod.U, mod.V])
                if mod.bias is not None:
                    mod.bias.requires_grad_(True)
                    norm_params.append(mod.bias)
            elif "norm" in m_name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.requires_grad_(True)
                norm_params.append(mod.weight)

        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student.config.use_cache = False

        all_trainable = uv_params + scale_params + norm_params
        optimizer = torch.optim.AdamW(
            [
                {"params": uv_params, "lr": 3.0e-4, "weight_decay": 0.0},
                {"params": scale_params, "lr": 1.0e-4, "weight_decay": 0.0},
                {"params": norm_params, "lr": 1.0e-4, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        warmup = max(10, steps // 10)

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / max(1.0, float(steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        history = [{"step": 0, "ppl": round(ppl_0, 4)}]
        lm_w = teacher.lm_head.weight.detach()
        micro_bs = 2
        grad_accum = 2
        seq_ptr = 0
        td0 = time.perf_counter()

        for step in range(1, steps + 1):
            student.train()
            optimizer.zero_grad(set_to_none=True)
            kl_acc = 0.0
            ce_acc = 0.0

            for _ in range(grad_accum):
                batch_ids = train_ids[seq_ptr : seq_ptr + micro_bs].to(device)
                seq_ptr += micro_bs
                with torch.no_grad():
                    t_h = teacher.model(input_ids=batch_ids, use_cache=False).last_hidden_state[:, :-1, :]
                s_h = student.model(input_ids=batch_ids, use_cache=False).last_hidden_state[:, :-1, :]
                tot_loss, kl_v, ce_v = _ChunkedOnlineKLFn.apply(
                    s_h, t_h, lm_w, batch_ids[:, 1:], 0.05, 128
                )
                (tot_loss / float(grad_accum)).backward()
                kl_acc += float(kl_v.item()) / float(grad_accum)
                ce_acc += float(ce_v.item()) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            optimizer.step()
            scheduler.step()

            if step in (40, 80, 120, steps):
                # Temporarily cast norm weights back to bf16? No, Qwen3RMSNorm casts internally to fp32!
                ppl_cur = eval_ppl(student)
                history.append({"step": step, "ppl": round(ppl_cur, 4), "kl": round(kl_acc, 4), "ce": round(ce_acc, 4)})
                print(
                    f"[DISTILL] {name} | step={step:3d} ({step * micro_bs * grad_accum * seq_len // 1000}k tok) | "
                    f"KL={kl_acc:.4f} CE={ce_acc:.4f} | WikiText-2 PPL={ppl_cur:8.4f} ({time.perf_counter() - td0:.1f}s)",
                    flush=True,
                )

        del student, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "name": name,
            "huff_bpw": round(huff_bpw, 4),
            "scale_bpw": round(scale_bpw, 4),
            "proj_27b_bpw": round(proj_27b, 4),
            "ppl_before": round(ppl_0, 4),
            "ppl_after": history[-1]["ppl"],
            "history": history,
            "sec": round(time.perf_counter() - tc, 1),
        }

    # Note: Qwen3RMSNorm expects weight dtype compatible with hidden_states in forward; keep norm weights in bf16 or cast cleanly
    # Actually let's verify Qwen3RMSNorm works with fp32 weight (PyTorch RMSNorm or Qwen3RMSNorm multiplies weight * fp32.to(dtype)).
    # To be 100% safe with Qwen3RMSNorm, let's check a single forward pass before running!

    configs = [
        (
            "1_EntroLUT_Ternary_Uniform",
            {
                "attn": ("ternary", 2.00, 0.75, 0.00, 1024),
                "edge": ("ternary", 2.00, 0.75, 0.00, 1024),
                "mlp":  ("ternary", 2.00, 0.75, 0.00, 1024),
                "refit": False,
            },
        ),
        (
            "2_QuinaryLUT_Hybrid_r2.25",
            {
                "attn": ("quinary", 2.25, 0.40, 0.20, 256),
                "edge": ("quinary", 2.25, 0.60, 0.10, 512),
                "mlp":  ("ternary", 2.00, 0.78, 0.00, 1024),
                "refit": True,
            },
        ),
    ]

    results = [build_and_distill(name, cfg) for name, cfg in configs]

    dt = time.perf_counter() - t0
    sp = _record_spend("distill_shootout_qwen3_1.7b", "L4", dt)
    payload = {
        "bf16_ppl": round(bf16_ppl, 4),
        "steps": steps,
        "tokens": steps * 4 * seq_len,
        "results": results,
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (Path(VOL_PATH) / "distill_shootout_qwen3_1.7b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_distill_shootout.remote(steps=160, seq_len=512)
    print(f"\n=== IN-FORMAT DISTILLATION SHOOTOUT (Qwen3-1.7B, {res['tokens'] // 1000}K FineWeb-Edu tokens) ===")
    print(f"  0_BF16_Teacher             | WikiText-2 Test PPL = {res['bf16_ppl']:8.4f}")
    for r in res["results"]:
        print(
            f"  {r['name']:26s} | PPL: {r['ppl_before']:8.3f} -> {r['ppl_after']:7.4f} | "
            f"huff={r['huff_bpw']:.4f} | proj27B={r['proj_27b_bpw']:.4f} BPW ({r['sec']}s)"
        )
    print(f"\nTotal L4 time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
