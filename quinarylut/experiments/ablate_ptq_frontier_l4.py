"""Stage 6D: TRUE Zero-Training PTQ Frontier on Qwen3-1.7B (Modal L4, ~2 min, ~$0.03, cached CUDA CD!).

Fixes the diagonal-refit bug from 6C by using EXACT FULL-HESSIAN Closed-Form Scale (+ Zero) Refit
with monotonic row guard inside Block-64 Hessian Coordinate Descent, AND tests Per-Layer Mini-Block Alignment!

Variants (all 100% Zero-Huffman, Zero-LUT, R=0 PackedINT2 MLPs + PackedINT3 QKV/Edge):
  0. BF16 Reference (19.800)
  1. SymINT2  gk=256 + FullH-CD4 (2.06 BPW)  [compare directly vs 37.302 without CD!]
  2. SymINT2  gk=64  FP8 + FullH-CD4 (2.125 BPW -> 6.2 GiB on 27B!)
  3. AsymINT2 gk=64  FP8 + FullH-CD4 (2.250 BPW -> 6.5 GiB on 27B!)
  4. AsymINT2 gk=32  FP8 + FullH-CD4 (2.500 BPW)
  5. Variant 2 (SymINT2 gk=64, 2.125 BPW) + Per-Layer Mini-Block Alignment (40 Adam steps on scales+RMSNorm, no A100!)
"""

from __future__ import annotations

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

app = modal.App("quinarylut-ptq-frontier-v2")


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_ptq_frontier_v2() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import cd_block64_step, gptq_asym_int2_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import HessianFactors, prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_id = "Qwen/Qwen3-1.7B"
    os.environ["HF_HUB_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False, local_files_only=True
    )
    model.eval()
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    calib_all = torch.load(f"{VOL_PATH}/fineweb_edu_Qwen_Qwen3-1.7B_s512_n672.pt", map_location="cpu", weights_only=True)
    calib_ids = calib_all[:64].to(device)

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

    n_layers = len(model.model.layers)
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

    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk_hook(li, "attn_in")))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_hook(li, "attn_out")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_hook(li, "mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk_hook(li, "mlp_down")))

    with torch.inference_mode():
        for i in range(0, 64, 4):
            _ = model(calib_ids[i : i + 4])
    for hk in hooks:
        hk.remove()
    for k in list(H_cache.keys()):
        H_cache[k] = H_cache[k] / max(1, tok_cnt[k])

    ppl_bf16 = eval_ppl(model)
    print(f"[REF] BF16 WikiText-2 PPL = {ppl_bf16:.3f}", flush=True)

    def quant_double_fp8(t: torch.Tensor) -> torch.Tensor:
        row_max = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        q = torch.round(t / row_max * 127.0).clamp(-127, 127)
        return q * (row_max / 127.0)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        """Row-chunked Exact Full-Hessian Closed-Form Scale Refit with monotonic row guard (works for any G!)."""
        M, K = target.shape
        G = K // group_k
        out_sc = cur_sc.clone()
        row_bs = 1024 if G <= 96 else 256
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

    def refit_full_hessian_zeros(
        target_minus_u: torch.Tensor, cur_zp: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        """Exact Full-Hessian Zero-Point Refit in ONE shared [G, G] solve (<0.2 ms for ALL M rows!)."""
        M, K = target_minus_u.shape
        G = K // group_k
        # H_gg[g1, g2] = sum_{i in g1, j in g2} H_d[i, j] (shared across all M rows!)
        H_g = H_d.reshape(G, group_k, G, group_k)
        A_zp = H_g.sum(dim=(1, 3))  # [G, G]
        A_zp = 0.5 * (A_zp + A_zp.t())
        A_reg = A_zp + torch.diag(torch.diag(A_zp) * 1e-5 + 1e-7)
        # b_zp[m, g] = sum_{j in g} (target_minus_u @ H_d)[m, j]
        b_zp = (target_minus_u @ H_d).reshape(M, G, group_k).sum(dim=2)  # [M, G]
        try:
            z_sol = torch.linalg.solve(A_reg, b_zp.t()).t()  # [M, G]
            obj_n = (z_sol * (z_sol @ A_zp)).sum(1) - 2.0 * (b_zp * z_sol).sum(1)
            obj_o = (cur_zp * (cur_zp @ A_zp)).sum(1) - 2.0 * (b_zp * cur_zp).sum(1)
            return torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), z_sol, cur_zp)
        except RuntimeError:
            return cur_zp

    def full_hessian_cd_refine(
        W_f: torch.Tensor,
        U_codes: torch.Tensor,
        scales_f: torch.Tensor,
        zeros_f: torch.Tensor | None,
        H_d: torch.Tensor,
        group_k: int,
        n_bits: int,
        n_rounds: int = 2,
        sweeps_per_round: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """100% Monotonic Exact Full-Hessian CD + Full-Hessian Scale/Zero Refit!"""
        M, K = W_f.shape
        max_u = (1 << n_bits) - 1
        sc = scales_f.clone()
        zp = zeros_f.clone() if zeros_f is not None else None
        U = U_codes.clone()

        def make_wq(u_t: torch.Tensor, sc_t: torch.Tensor, z_t: torch.Tensor | None) -> torch.Tensor:
            sc_exp = sc_t.repeat_interleave(group_k, dim=1)
            if z_t is None:
                return (2.0 * u_t.float() - float(max_u)) * sc_exp
            return u_t.float() * sc_exp + z_t.repeat_interleave(group_k, dim=1)

        W_q = make_wq(U, sc, zp)
        R = (W_q - W_f) @ H_d

        for _ in range(n_rounds):
            sc_c = sc.contiguous()
            zp_c = zp.contiguous() if zp is not None else None
            for _ in range(sweeps_per_round):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, zp_c, b0=b0, group_k=group_k, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])

            # EXACT Full-Hessian Closed-Form Refit (NEVER diagonal overwrite!)
            if zp is None:
                Q_val = 2.0 * U.float() - float(max_u)
                sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, group_k)
            else:
                U_f = U.float()
                sc = refit_full_hessian_scales(W_f - zp.repeat_interleave(group_k, dim=1), U_f, sc, H_d, group_k)
                zp = refit_full_hessian_zeros(W_f - U_f * sc.repeat_interleave(group_k, dim=1), zp, H_d, group_k)
            W_q = make_wq(U, sc, zp)
            R = (W_q - W_f) @ H_d

        return U, sc, zp

    def quantize_asym_int2_fullh(
        W_rot: torch.Tensor, hf: HessianFactors, group_k: int = 64, double_quant: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        M, K = W_rot.shape
        W_f = W_rot.to(torch.float32)
        L_chol = hf.L_chol.to(device=device, dtype=torch.float32)
        U_gptq = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag = torch.diag(U_gptq).clamp_min(1e-12)
        curv = 1.0 / (u_diag * u_diag)
        curv = curv / curv.mean().clamp_min(1e-12)
        G = K // group_k

        W_g = W_f.reshape(M, G, group_k)
        C_g = curv.reshape(1, G, group_k)
        w_min, w_max = W_g.amin(-1), W_g.amax(-1)
        w_mid = 0.5 * (w_min + w_max)
        w_half = (0.5 * (w_max - w_min)).clamp_min(1e-7)

        best_err = torch.full((M, G), float("inf"), device=device)
        best_sc = (2.0 * w_half / 3.0).clamp_min(1e-7)
        best_zp = w_min
        for s_idx in range(9):
            shrink = 0.55 + 0.45 * (s_idx / 8.0)
            zp_try = w_mid - shrink * w_half
            sc_try = (2.0 * shrink * w_half / 3.0).clamp_min(1e-7)
            u_try = torch.round((W_g - zp_try.unsqueeze(-1)) / sc_try.unsqueeze(-1)).clamp(0.0, 3.0)
            err_try = (C_g * (W_g - (u_try * sc_try.unsqueeze(-1) + zp_try.unsqueeze(-1))).pow(2)).sum(-1)
            better = err_try < best_err
            best_err = torch.where(better, err_try, best_err)
            best_sc = torch.where(better, sc_try, best_sc)
            best_zp = torch.where(better, zp_try, best_zp)

        W_work = W_f.clone()
        U_codes = torch.empty((M, K), dtype=torch.uint8, device=device)
        inv_d_all = 1.0 / u_diag
        sc_c, zp_c = best_sc.contiguous(), best_zp.contiguous()
        for b0 in range(0, K, 64):
            b1 = min(K, b0 + 64)
            U_blk, Err = gptq_asym_int2_block64_step(
                W_work[:, b0:b1], U_gptq[b0:b1, b0:b1], sc_c, zp_c, inv_d_all[b0:b1], b0, group_k
            )
            U_codes[:, b0:b1] = U_blk
            if b1 < K:
                W_work[:, b1:].addmm_(Err, U_gptq[b0:b1, b1:], beta=1.0, alpha=-1.0)

        U_codes, sc_ref, zp_ref = full_hessian_cd_refine(
            W_f, U_codes, best_sc, best_zp, H_d, group_k=group_k, n_bits=2, n_rounds=2, sweeps_per_round=2
        )
        assert zp_ref is not None
        sc_q = quant_double_fp8(sc_ref) if double_quant else sc_ref.to(torch.float16).float()
        zp_q = quant_double_fp8(zp_ref) if double_quant else zp_ref.to(torch.float16).float()
        W_hat = U_codes.float() * sc_q.repeat_interleave(group_k, dim=1) + zp_q.repeat_interleave(group_k, dim=1)
        wL, eL = W_f @ L_chol, (W_f - W_hat) @ L_chol
        wsqnr = 10.0 * math.log10(max(float((wL * wL).mean().item()), 1e-12) / max(float((eL * eL).mean().item()), 1e-12))
        return W_hat, U_codes, sc_q, zp_q, wsqnr

    def run_variant(
        name: str, mode: str, group_k: int, double_quant: bool = True, do_layer_align: bool = False
    ) -> dict[str, Any]:
        tc = time.perf_counter()
        model.load_state_dict(orig_sd, strict=True)
        wsqnrs: list[float] = []
        mlp_wsqnrs: list[float] = []

        # For sequential per-layer Mini-Block Alignment, stream hidden states through BF16 teacher vs Quantized layer!
        if do_layer_align:
            with torch.inference_mode():
                emb = model.model.embed_tokens(calib_ids[:32])  # [32, 512, 2048]
                pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(32, -1)
                pos_emb_all = model.model.rotary_emb(emb, pos_ids)
                from transformers.masking_utils import create_causal_mask
                causal_mask = create_causal_mask(
                    config=model.config, inputs_embeds=emb, attention_mask=None, cache=None, position_ids=pos_ids
                )
            h_q = emb.clone()
            h_t = emb.clone()

        for li, layer in enumerate(model.model.layers):
            is_edge = (li < 2) or (li >= n_layers - 2)

            if do_layer_align:
                # Compute BF16 teacher target output for layer `li` on 32 sequences
                with torch.inference_mode():
                    t_out = torch.empty_like(h_t)
                    for i0 in range(0, 32, 4):
                        pe = (pos_emb_all[0][i0:i0+4], pos_emb_all[1][i0:i0+4])
                        cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                        o = layer(h_t[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                        t_out[i0:i0+4] = o[0] if isinstance(o, tuple) else o

            groups = [
                ("attn_in",  ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                ("attn_out", ["self_attn.o_proj"]),
                ("mlp_in",   ["mlp.gate_proj", "mlp.up_proj"]),
                ("mlp_down", ["mlp.down_proj"]),
            ]
            # Store discrete rotated Q_val + learnable scales for layer alignment!
            layer_q_meta: dict[str, tuple[torch.Tensor, nn.Parameter, int]] = {}

            for sname, roles in groups:
                hf = prepare_full_hessian_factors(H_cache[(li, sname)].to(device), damp_frac=0.01)
                H_d = hf.get_H_d(device)
                L_chol = hf.L_chol.to(device=device, dtype=torch.float32)
                for dotted in roles:
                    is_mlp = sname.startswith("mlp")
                    is_qkv = sname == "attn_in"
                    use_int3 = is_edge or is_qkv
                    mod = layer
                    for part in dotted.split("."):
                        mod = getattr(mod, part)
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    W_rot = block_hadamard_transform(W_orig, H_BLOCK)

                    if use_int3:
                        res = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f, _ = full_hessian_cd_refine(
                            W_rot, res.U_codes, res.scales.float(), None, H_d, group_k=256, n_bits=3, n_rounds=1, sweeps_per_round=2
                        )
                        sc_q = sc_f.to(torch.float16).float()
                        Q_val = 2.0 * U_c.float() - 7.0
                        W_hat_rot = Q_val * sc_q.repeat_interleave(256, dim=1)
                        gk_used = 256
                    elif mode == "sym_int2":
                        res = quantize_linear_int2(W_rot, hf, group_k=group_k, rank=0, n_iters=1)
                        U_c, sc_f, _ = full_hessian_cd_refine(
                            W_rot, res.U_codes, res.scales.float(), None, H_d, group_k=group_k, n_bits=2, n_rounds=2, sweeps_per_round=2
                        )
                        sc_q = quant_double_fp8(sc_f) if (double_quant and group_k < 256) else sc_f.to(torch.float16).float()
                        Q_val = 2.0 * U_c.float() - 3.0
                        W_hat_rot = Q_val * sc_q.repeat_interleave(group_k, dim=1)
                        gk_used = group_k
                    else:
                        W_hat_rot, U_c, sc_q, zp_q, _ = quantize_asym_int2_fullh(
                            W_rot, hf, group_k=group_k, double_quant=double_quant
                        )
                        Q_val = U_c.float()
                        gk_used = group_k

                    wL, eL = W_rot @ L_chol, (W_rot - W_hat_rot) @ L_chol
                    wsqnr = 10.0 * math.log10(max(float((wL * wL).mean().item()), 1e-12) / max(float((eL * eL).mean().item()), 1e-12))
                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                    if do_layer_align:
                        # Optimize per-group scales directly through SiLU/Attention against BF16 teacher output!
                        layer_q_meta[dotted] = (Q_val.to(torch.bfloat16), nn.Parameter(sc_q.clone().to(torch.float32)), gk_used)
                    wsqnrs.append(wsqnr)
                    if is_mlp and not is_edge:
                        mlp_wsqnrs.append(wsqnr)
                del hf

            if do_layer_align:
                # 32 Adam steps on ONLY layer scales + RMSNorms against BF16 layer output (~1.5s/layer!)
                norm_params = [layer.input_layernorm.weight, layer.post_attention_layernorm.weight]
                for p in layer.parameters():
                    p.requires_grad_(False)
                for p in norm_params:
                    p.requires_grad_(True)
                sc_params = [v[1] for v in layer_q_meta.values()]
                opt = torch.optim.Adam([{"params": sc_params, "lr": 1.5e-4}, {"params": norm_params, "lr": 2e-4}])

                # Temporarily wrap linear forwards to use Q_val * sc_param on rotated x!
                orig_fwds: dict[str, Any] = {}
                for dotted, (Qv_bf, sc_p, gku) in layer_q_meta.items():
                    mod = layer
                    for part in dotted.split("."):
                        mod = getattr(mod, part)
                    orig_fwds[dotted] = mod.forward
                    def mk_fwd(qv: torch.Tensor, sp: nn.Parameter, gk_i: int, b_t: Any) -> Any:
                        def _f(x_in: torch.Tensor) -> torch.Tensor:
                            xr = block_hadamard_transform(x_in, H_BLOCK).to(torch.bfloat16)
                            w_cur = (qv * sp.to(torch.bfloat16).repeat_interleave(gk_i, dim=1))
                            return F.linear(xr, w_cur, b_t)
                        return _f
                    mod.forward = mk_fwd(Qv_bf, sc_p, gku, mod.bias)  # type: ignore[method-assign]

                for step in range(32):
                    i0 = (step * 4) % 32
                    pe = (pos_emb_all[0][i0:i0+4], pos_emb_all[1][i0:i0+4])
                    cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                    opt.zero_grad(set_to_none=True)
                    o = layer(h_q[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                    pred = o[0] if isinstance(o, tuple) else o
                    loss = F.mse_loss(pred.float(), t_out[i0:i0+4].float())
                    loss.backward()
                    opt.step()

                # Restore standard forwards with updated quantized scales baked into W_hat!
                with torch.no_grad():
                    for dotted, (Qv_bf, sc_p, gku) in layer_q_meta.items():
                        mod = layer
                        for part in dotted.split("."):
                            mod = getattr(mod, part)
                        mod.forward = orig_fwds[dotted]  # type: ignore[method-assign]
                        sc_final = quant_double_fp8(sc_p.detach()) if (double_quant and gku < 256) else sc_p.detach().to(torch.float16).float()
                        W_hat = block_hadamard_transform(Qv_bf.float() * sc_final.repeat_interleave(gku, dim=1), H_BLOCK)
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                    # Propagate quantized hidden states
                    h_q_next = torch.empty_like(h_q)
                    for i0 in range(0, 32, 4):
                        pe = (pos_emb_all[0][i0:i0+4], pos_emb_all[1][i0:i0+4])
                        cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                        o = layer(h_q[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                        h_q_next[i0:i0+4] = o[0] if isinstance(o, tuple) else o
                    h_q = h_q_next
                    h_t = t_out
                del layer_q_meta, opt

        ppl = eval_ppl(model)
        rec = {
            "name": name, "ppl": round(ppl, 3),
            "mean_wsqnr": round(float(np.mean(wsqnrs)), 2),
            "mlp_wsqnr": round(float(np.mean(mlp_wsqnrs)), 2),
            "sec": round(time.perf_counter() - tc, 1),
        }
        print(
            f"[FRONTIER-v2] {name:30s} | PPL={ppl:7.3f} (BF16={ppl_bf16:.2f}) | "
            f"mean_wSQNR={rec['mean_wsqnr']:5.2f} dB | mlp_wSQNR={rec['mlp_wsqnr']:5.2f} dB | {rec['sec']}s",
            flush=True,
        )
        return rec

    results = [
        {"name": "BF16_Ref", "ppl": round(ppl_bf16, 3), "mean_wsqnr": 99.0, "mlp_wsqnr": 99.0},
        run_variant("1_SymINT2_gk256_FullH_CD4",      "sym_int2",  256, double_quant=False, do_layer_align=False),
        run_variant("2_SymINT2_gk64_FP8_FullH_CD4",   "sym_int2",   64, double_quant=True,  do_layer_align=False),
        run_variant("3_AsymINT2_gk64_FP8_FullH_CD4",  "asym_int2",  64, double_quant=True,  do_layer_align=False),
        run_variant("4_AsymINT2_gk32_FP8_FullH_CD4",  "asym_int2",  32, double_quant=True,  do_layer_align=False),
        run_variant("5_SymINT2_gk64_CD4_LayerAlign",  "sym_int2",   64, double_quant=True,  do_layer_align=True),
    ]

    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_ptq_frontier_v2_l4", "L4", dt)
    payload = {"results": results, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "ablate_ptq_frontier_v2_l4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_ptq_frontier_v2.remote()
    print("\n=== TRUE ZERO-TRAINING PTQ FRONTIER v2 (Qwen3-1.7B, R=0 Zero-LUT PackedINT2!) ===")
    for r in res["results"]:
        print(
            f"  {r['name']:30s} | WikiText-2 PPL = {r['ppl']:7.3f} | "
            f"mean_wSQNR = {r['mean_wsqnr']:5.2f} dB | mlp_wSQNR = {r['mlp_wsqnr']:5.2f} dB"
        )
    print(f"  Total: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
