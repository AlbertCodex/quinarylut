"""Stage 6E: 90-second ($0.025) Per-Layer Mini-Block Alignment (BRECQ/OmniQuant-style, NO A100!) on Qwen3-1.7B.

Tests:
  1. SymINT2 gk=64 FP8 (2.128 BPW -> 6.2 GiB on 27B) + FullH-CD4 + Per-Layer scales/RMSNorm Align (48 steps)
  2. SymINT2 gk=32 FP8 (2.253 BPW -> 6.5 GiB on 27B) + FullH-CD4 + Per-Layer scales/RMSNorm Align (48 steps)
  3. SymINT2 gk=256    (2.062 BPW -> 6.0 GiB on 27B) + FullH-CD4 + Per-Layer scales/RMSNorm Align (48 steps)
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

app = modal.App("quinarylut-layer-align")


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_layer_align() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.masking_utils import create_causal_mask

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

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

    @torch.no_grad()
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

    ppl_bf16 = eval_ppl(model)
    print(f"[REF] BF16 WikiText-2 PPL = {ppl_bf16:.3f}", flush=True)

    def quant_double_fp8(t: torch.Tensor) -> torch.Tensor:
        row_max = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        q = torch.round(t / row_max * 127.0).clamp(-127, 127)
        return q * (row_max / 127.0)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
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

    def full_hessian_cd_sym(
        W_f: torch.Tensor, U_codes: torch.Tensor, scales_f: torch.Tensor, H_d: torch.Tensor,
        group_k: int, n_bits: int, n_rounds: int = 2, sweeps_per_round: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = W_f.shape
        max_u = (1 << n_bits) - 1
        sc = scales_f.clone()
        U = U_codes.clone()
        W_q = (2.0 * U.float() - float(max_u)) * sc.repeat_interleave(group_k, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(n_rounds):
            sc_c = sc.contiguous()
            for _ in range(sweeps_per_round):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=group_k, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - float(max_u)
            sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, group_k)
            W_q = Q_val * sc.repeat_interleave(group_k, dim=1)
            R = (W_q - W_f) @ H_d
        return U, sc

    n_layers = len(model.model.layers)

    def run_seq_align(name: str, group_k: int, double_quant: bool, align_steps: int) -> dict[str, Any]:
        tc = time.perf_counter()
        model.load_state_dict(orig_sd, strict=True)
        model.eval()

        # Sequential error-propagated PTQ + Per-Layer Mini-Block Alignment on 32 x 512 tokens!
        with torch.no_grad():
            h_q = model.model.embed_tokens(calib_ids[:32]).detach().clone()
            h_t = h_q.clone()
            pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(32, -1)
            pe_cos, pe_sin = model.model.rotary_emb(h_q, pos_ids)
            pe_cos, pe_sin = pe_cos.detach().clone(), pe_sin.detach().clone()
            causal_mask = create_causal_mask(
                config=model.config, inputs_embeds=h_q, attention_mask=None, cache=None, position_ids=pos_ids
            )
            if causal_mask is not None:
                causal_mask = causal_mask.detach().clone()

        for li, layer in enumerate(model.model.layers):
            is_edge = (li < 2) or (li >= n_layers - 2)
            # 1. Exact BF16 teacher output & sequential error-propagated Hessians from h_q!
            H_acc: dict[str, torch.Tensor] = {}
            tok_cnt: dict[str, int] = {}
            hooks = []

            def mk_hk(sn: str) -> Any:
                def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    x2d = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    xr = block_hadamard_transform(x2d, H_BLOCK).to(torch.float32)
                    g = xr.t() @ xr
                    if sn not in H_acc:
                        H_acc[sn] = g
                        tok_cnt[sn] = int(xr.shape[0])
                    else:
                        H_acc[sn].add_(g)
                        tok_cnt[sn] += int(xr.shape[0])
                return _hk

            hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk_hk("attn_in")))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_hk("attn_out")))
            hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_hk("mlp_in")))
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk_hk("mlp_down")))

            with torch.no_grad():
                t_out = torch.empty_like(h_t)
                for i0 in range(0, 32, 4):
                    pe = (pe_cos[i0:i0+4], pe_sin[i0:i0+4])
                    cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                    # Teacher output from clean h_t (and collect Hessians on h_q!)
                    ot = layer(h_t[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                    t_out[i0:i0+4] = ot[0] if isinstance(ot, tuple) else ot
            for hk in hooks:
                hk.remove()
            # Re-collect Hessians strictly on h_q if li > 0 (so GPTQ compensates prior layers' error!)
            if li > 0:
                H_acc.clear(); tok_cnt.clear(); hooks.clear()
                hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk_hk("attn_in")))
                hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_hk("attn_out")))
                hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_hk("mlp_in")))
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk_hk("mlp_down")))
                with torch.no_grad():
                    for i0 in range(0, 32, 4):
                        pe = (pe_cos[i0:i0+4], pe_sin[i0:i0+4])
                        cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                        _ = layer(h_q[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                for hk in hooks:
                    hk.remove()

            # 2. Quantize layer with FullH-CD4
            groups = [
                ("attn_in",  ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                ("attn_out", ["self_attn.o_proj"]),
                ("mlp_in",   ["mlp.gate_proj", "mlp.up_proj"]),
                ("mlp_down", ["mlp.down_proj"]),
            ]
            q_meta: dict[str, tuple[torch.Tensor, nn.Parameter, int]] = {}
            for sname, roles in groups:
                hf = prepare_full_hessian_factors(H_acc[sname] / max(1, tok_cnt[sname]), damp_frac=0.01)
                H_d = hf.get_H_d(device)
                for dotted in roles:
                    use_int3 = is_edge or (sname == "attn_in")
                    mod = layer
                    for part in dotted.split("."):
                        mod = getattr(mod, part)
                    W_rot = block_hadamard_transform(mod.weight.detach().to(torch.float32), H_BLOCK)
                    if use_int3:
                        res = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f = full_hessian_cd_sym(W_rot, res.U_codes, res.scales.float(), H_d, 256, 3, 1, 2)
                        sc_q = sc_f.to(torch.float16).float()
                        Qv = 2.0 * U_c.float() - 7.0
                        gku = 256
                    else:
                        res = quantize_linear_int2(W_rot, hf, group_k=group_k, rank=0, n_iters=1)
                        U_c, sc_f = full_hessian_cd_sym(W_rot, res.U_codes, res.scales.float(), H_d, group_k, 2, 2, 2)
                        sc_q = quant_double_fp8(sc_f) if (double_quant and group_k < 256) else sc_f.to(torch.float16).float()
                        Qv = 2.0 * U_c.float() - 3.0
                        gku = group_k
                    W_hat = block_hadamard_transform(Qv * sc_q.repeat_interleave(gku, dim=1), H_BLOCK)
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                    q_meta[dotted] = (Qv.to(torch.bfloat16), nn.Parameter(sc_q.detach().clone()), gku)
                del hf

            # 3. Optional Per-Layer Mini-Block Alignment (scales + RMSNorms against BF16 teacher output!)
            if align_steps > 0:
                norm_params = [layer.input_layernorm.weight, layer.post_attention_layernorm.weight]
                for p in layer.parameters():
                    p.requires_grad_(False)
                for p in norm_params:
                    p.requires_grad_(True)
                sc_params = [v[1] for v in q_meta.values()]
                opt = torch.optim.Adam([{"params": sc_params, "lr": 1.5e-4}, {"params": norm_params, "lr": 1.5e-4}])

                orig_fwds: dict[str, Any] = {}
                for dotted, (Qv_bf, sc_p, gku) in q_meta.items():
                    mod = layer
                    for part in dotted.split("."):
                        mod = getattr(mod, part)
                    orig_fwds[dotted] = mod.forward
                    def mk_fwd(qv: torch.Tensor, sp: nn.Parameter, gk_i: int, b_t: Any) -> Any:
                        def _f(x_in: torch.Tensor) -> torch.Tensor:
                            xr = block_hadamard_transform(x_in, H_BLOCK).to(torch.bfloat16)
                            w_cur = qv * sp.to(torch.bfloat16).repeat_interleave(gk_i, dim=1)
                            return F.linear(xr, w_cur, b_t)
                        return _f
                    mod.forward = mk_fwd(Qv_bf, sc_p, gku, mod.bias)  # type: ignore[method-assign]

                for step in range(align_steps):
                    i0 = (step * 4) % 32
                    pe = (pe_cos[i0:i0+4], pe_sin[i0:i0+4])
                    cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                    opt.zero_grad(set_to_none=True)
                    o = layer(h_q[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                    pred = o[0] if isinstance(o, tuple) else o
                    loss = F.mse_loss(pred.float(), t_out[i0:i0+4].float())
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    for dotted, (Qv_bf, sc_p, gku) in q_meta.items():
                        mod = layer
                        for part in dotted.split("."):
                            mod = getattr(mod, part)
                        mod.forward = orig_fwds[dotted]  # type: ignore[method-assign]
                        sc_fin = quant_double_fp8(sc_p.detach()) if (double_quant and gku < 256) else sc_p.detach().to(torch.float16).float()
                        W_hat = block_hadamard_transform(Qv_bf.float() * sc_fin.repeat_interleave(gku, dim=1), H_BLOCK)
                        mod.weight.copy_(W_hat.to(torch.bfloat16))
                    for p in norm_params:
                        p.requires_grad_(False)
                del opt

            # Propagate h_q through quantized (and aligned) layer `li`
            with torch.no_grad():
                h_q_next = torch.empty_like(h_q)
                for i0 in range(0, 32, 4):
                    pe = (pe_cos[i0:i0+4], pe_sin[i0:i0+4])
                    cm = causal_mask[i0:i0+4] if causal_mask is not None else None
                    o = layer(h_q[i0:i0+4], attention_mask=cm, position_ids=pos_ids[i0:i0+4], position_embeddings=pe, use_cache=False)
                    h_q_next[i0:i0+4] = o[0] if isinstance(o, tuple) else o
                h_q = h_q_next
                h_t = t_out
            del q_meta

        ppl = eval_ppl(model)
        rec = {"name": name, "ppl": round(ppl, 3), "sec": round(time.perf_counter() - tc, 1)}
        print(f"[ALIGN] {name:34s} | WikiText-2 PPL = {ppl:7.3f} (BF16={ppl_bf16:.2f}) | {rec['sec']}s", flush=True)
        return rec

    results = [
        {"name": "BF16_Ref", "ppl": round(ppl_bf16, 3), "sec": 0.0},
        run_seq_align("1_Seq_SymINT2_gk64_NO_Align",   group_k=64,  double_quant=True,  align_steps=0),
        run_seq_align("2_Seq_SymINT2_gk64_Align48",    group_k=64,  double_quant=True,  align_steps=48),
        run_seq_align("3_Seq_SymINT2_gk32_NO_Align",   group_k=32,  double_quant=True,  align_steps=0),
        run_seq_align("4_Seq_SymINT2_gk32_Align48",    group_k=32,  double_quant=True,  align_steps=48),
    ]

    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_layer_align_l4", "L4", dt)
    payload = {"results": results, "seconds": round(dt, 1), "spend": sp}
    (Path(VOL_PATH) / "ablate_layer_align_l4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.local_entrypoint()
def main() -> None:
    res = run_layer_align.remote()
    print("\n=== SEQUENTIAL FULL-H CD + PER-LAYER MINI-BLOCK ALIGNMENT (Qwen3-1.7B, NO A100!) ===")
    for r in res["results"]:
        print(f"  {r['name']:34s} | WikiText-2 PPL = {r['ppl']:7.3f} | {r['sec']}s")
    print(f"  Total: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
