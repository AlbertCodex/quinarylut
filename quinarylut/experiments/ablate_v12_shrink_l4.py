"""v12 Shrink + PPL Breakthrough Ablation on Qwen3-1.7B (Modal L4, ~3 min, ~$0.04).

Tests 4 ZERO-OVERFIT, O(K) upgrades over v11 (25.824 PPL, BF16 = 19.800):
  1. v11_ref:        SymINT2 gk=64 u8 + CD4 on all MLPs (2.128 BPW MLP), INT3 on Attn
  2. v12_smooth:     v11 + O(K) SwiGLU Smooth (up_proj <-> down_proj) + RMSNorm Smooth (0 extra bytes!)
  3. v12_smooth_cd6: v12_smooth + 3 rounds of Full-H CD (6 sweeps) on MLPs (0 extra bytes!)
  4. v12_shrink_trit5: PackedTrit5 (1.750 BPW, gk=64 u8 + Full-H CD4) on high-SQNR gate_proj + SymINT2 gk=64 on up/down
                       -> tests shrinking MLP size by -13% (-0.42 GiB on 27B) with Smooth!
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-ablate-v12-shrink")


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=2.0,
    memory=16384,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_ablate_v12_shrink() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import quantize_linear_int2, quantize_linear_trit5
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    base_model.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_ids = tok("\n\n".join(t for t in ds_tr["text"] if t), add_special_tokens=False).input_ids
    calib = torch.tensor([tr_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in ds_te["text"] if t), add_special_tokens=False).input_ids
    test_chunks = torch.tensor([te_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    @torch.no_grad()
    def eval_ppl(m: nn.Module) -> float:
        nll = 0.0
        ntok = 0
        for i0 in range(0, len(test_chunks), 4):
            inp = test_chunks[i0 : i0 + 4].to(device)
            logits = m(input_ids=inp).logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            ntok += int(tgt.numel())
        return math.exp(nll / ntok)

    ppl_bf16 = eval_ppl(base_model)
    print(f"[BF16] Qwen3-1.7B WikiText-2 PPL = {ppl_bf16:.3f}", flush=True)

    def quant_double_u8_pos(sc_f: torch.Tensor) -> torch.Tensor:
        sc_pos = sc_f.clamp(min=0.0)
        row_max = sc_pos.amax(dim=-1, keepdim=True).clamp_min(1e-7)
        q_u8 = torch.round(sc_pos / row_max * 255.0).clamp(0.0, 255.0)
        row_sc_f16 = (row_max[:, 0] / 255.0).to(torch.float16).float()
        return q_u8 * row_sc_f16.unsqueeze(1)

    def refit_full_hessian_scales(
        target: torch.Tensor, Q_val: torch.Tensor, cur_sc: torch.Tensor, H_d: torch.Tensor, group_k: int
    ) -> torch.Tensor:
        M, K = target.shape
        G = K // group_k
        out_sc = cur_sc.clone()
        row_bs = 1024 if G <= 128 else 512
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

    def full_h_cd_sym(W_f: torch.Tensor, U_c: torch.Tensor, sc_f: torch.Tensor, H_d: torch.Tensor, gk: int, bits: int, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
        K = W_f.shape[1]
        max_u = (1 << bits) - 1
        sc = sc_f.clone()
        U = U_c.clone()
        W_q = (2.0 * U.float() - float(max_u)) * sc.repeat_interleave(gk, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(rounds):
            sc_c = sc.contiguous()
            for _ in range(2):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=gk, max_u=max_u,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - float(max_u)
            sc = refit_full_hessian_scales(W_f, Q_val, sc, H_d, gk)
            W_q = Q_val * sc.repeat_interleave(gk, dim=1)
            R = (W_q - W_f) @ H_d
        return U, sc

    def full_h_cd_trit(W_f: torch.Tensor, Q_idx: torch.Tensor, sc_f: torch.Tensor, H_d: torch.Tensor, gk: int, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-Hessian CD for ternary {-1, 0, +1} via exact shifted U = Q_idx + 1 in {0, 1, 2} (max_u=2, step=1 -> 2x scale trick!)."""
        # Note: cd_block64_step evaluates (2*u - max_u)*s; for max_u=2 -> {-2, 0, +2} * (sc/2) == {-1, 0, +1} * sc!
        K = W_f.shape[1]
        U = (Q_idx + 1).to(torch.uint8).contiguous()
        sc_half = (sc_f * 0.5).clone()
        W_q = (2.0 * U.float() - 2.0) * sc_half.repeat_interleave(gk, dim=1)
        R = (W_q - W_f) @ H_d
        for _ in range(rounds):
            sc_c = sc_half.contiguous()
            for _ in range(2):
                for b0 in range(0, K, 64):
                    b1 = min(K, b0 + 64)
                    Wq_new, U_blk, Delta_blk = cd_block64_step(
                        W_q[:, b0:b1], R[:, b0:b1], H_d[b0:b1, b0:b1],
                        sc_c, None, b0=b0, group_k=gk, max_u=2,
                    )
                    W_q[:, b0:b1] = Wq_new
                    U[:, b0:b1] = U_blk
                    R.addmm_(Delta_blk, H_d[b0:b1, :])
            Q_val = 2.0 * U.float() - 2.0
            sc_half = refit_full_hessian_scales(W_f, Q_val, sc_half, H_d, gk)
            W_q = Q_val * sc_half.repeat_interleave(gk, dim=1)
            R = (W_q - W_f) @ H_d
        return (U.to(torch.int8) - 1), (sc_half * 2.0)

    n_layers = len(base_model.model.layers)
    pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(4, -1)
    with torch.no_grad():
        h_init = base_model.model.embed_tokens(calib.to(device)).cpu()
        pos_emb = base_model.model.rotary_emb(h_init[:4].to(device), pos_ids)

    def run_variant(
        name: str,
        use_swiglu_smooth: bool = False,
        use_norm_smooth: bool = False,
        cd_rounds: int = 2,
        gate_trit5: bool = False,
        attn_q_int2: bool = False,
    ) -> dict[str, Any]:
        ts = time.perf_counter()
        base_model.load_state_dict(base_sd)
        base_model.eval()
        h_q = h_init.clone()
        wsq_by_role: dict[str, list[float]] = {"gate": [], "up": [], "down": []}
        tot_bits = 0.0
        tot_params = 0

        for li in range(n_layers):
            layer = base_model.model.layers[li]
            is_edge = (li == 0) or (li == n_layers - 1)
            subspaces = [
                ("attn_in",  layer.self_attn.q_proj, [("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj)]),
                ("attn_out", layer.self_attn.o_proj, [("o", layer.self_attn.o_proj)]),
                ("mlp_in",   layer.mlp.gate_proj,    [("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj)]),
                ("mlp_down", layer.mlp.down_proj,    [("down", layer.mlp.down_proj)]),
            ]

            cap: dict[str, list[torch.Tensor]] = {s[0]: [] for s in subspaces}
            hooks = []
            for sname, anchor, _ in subspaces:
                def _mk(sn: str):
                    def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                        x = inp[0].detach()
                        cap[sn].append(x.reshape(-1, x.shape[-1]).cpu())
                    return _hk
                hooks.append(anchor.register_forward_pre_hook(_mk(sname)))
            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    _ = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
            for hk in hooks:
                hk.remove()

            # Zero-cost O(K) RMSNorm -> MLP Smooth (absorbed into post_attention_layernorm.weight!)
            if use_norm_smooth:
                with torch.no_grad():
                    x_m = torch.cat(cap["mlp_in"], dim=0).to(device=device, dtype=torch.float32)
                    x_rms = x_m.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
                    w_rms = torch.cat([layer.mlp.gate_proj.weight.detach(), layer.mlp.up_proj.weight.detach()], dim=0).float().pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
                    s_n = (x_rms / w_rms).pow(0.35).clamp(0.35, 3.0)
                    layer.post_attention_layernorm.weight.copy_((layer.post_attention_layernorm.weight.float() / s_n).to(torch.bfloat16))
                    layer.mlp.gate_proj.weight.copy_((layer.mlp.gate_proj.weight.float() * s_n.unsqueeze(0)).to(torch.bfloat16))
                    layer.mlp.up_proj.weight.copy_((layer.mlp.up_proj.weight.float() * s_n.unsqueeze(0)).to(torch.bfloat16))
                    inv_sn_cpu = (1.0 / s_n).cpu().to(torch.bfloat16)
                    cap["mlp_in"] = [t * inv_sn_cpu for t in cap["mlp_in"]]
                    del x_m

            # Zero-cost O(K) SwiGLU Smooth: up_proj[j] /= d_j, down_proj[:, j] *= d_j!
            if use_swiglu_smooth:
                with torch.no_grad():
                    x_dn = torch.cat(cap["mlp_down"], dim=0).to(device=device, dtype=torch.float32)
                    x_rms = x_dn.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
                    w_dn_rms = layer.mlp.down_proj.weight.detach().float().pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
                    w_up_rms = layer.mlp.up_proj.weight.detach().float().pow(2).mean(dim=1).sqrt().clamp_min(1e-5)
                    # Balance BOTH up_proj row norms and down_proj col activations!
                    d_s = (x_rms * w_up_rms / w_dn_rms.clamp_min(1e-5)).pow(0.25).clamp(0.35, 3.0)
                    layer.mlp.up_proj.weight.copy_((layer.mlp.up_proj.weight.float() / d_s.unsqueeze(1)).to(torch.bfloat16))
                    layer.mlp.down_proj.weight.copy_((layer.mlp.down_proj.weight.float() * d_s.unsqueeze(0)).to(torch.bfloat16))
                    inv_ds_cpu = (1.0 / d_s).cpu().to(torch.bfloat16)
                    cap["mlp_down"] = [t * inv_ds_cpu for t in cap["mlp_down"]]
                    del x_dn

            for sname, _, mods in subspaces:
                K = mods[0][1].in_features
                H_q = torch.zeros((K, K), dtype=torch.float64, device=device)
                nt = 0
                for x_c in cap[sname]:
                    xr = block_hadamard_transform(x_c.to(device=device, dtype=torch.float32), H_BLOCK)
                    H_q.addmm_(xr.t().double(), xr.double())
                    nt += int(xr.shape[0])
                H_q /= max(1, nt)
                hf = prepare_full_hessian_factors(H_q.float(), damp_frac=0.01)
                H_d = hf.get_H_d(device)
                L_chol = hf.L_chol.to(device=device, dtype=torch.float32)

                for rname, mod in mods:
                    W_orig = mod.weight.detach().to(device=device, dtype=torch.float32)
                    W_rot = block_hadamard_transform(W_orig, H_BLOCK)
                    n_p = int(W_orig.numel())
                    tot_params += n_p

                    use_int3 = (sname.startswith("attn") and not (attn_q_int2 and rname == "q")) or is_edge
                    use_trit5 = (not use_int3) and gate_trit5 and (rname == "gate")

                    if use_int3:
                        ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 256, 3, 1)
                        W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f.clamp(0.0, 65504.0).to(torch.float16).float().repeat_interleave(256, dim=1)
                        tot_bits += n_p * 3.0625
                    elif use_trit5:
                        tres = quantize_linear_trit5(W_rot, hf, group_k=64, rank=0, n_iters=1)
                        Q_t, sc_f = full_h_cd_trit(W_rot, tres.Q_idx, tres.scales.float(), H_d, 64, cd_rounds)
                        sc_dq = quant_double_u8_pos(sc_f)
                        W_hat_rot = Q_t.float() * sc_dq.repeat_interleave(64, dim=1)
                        tot_bits += n_p * 1.753
                    else:
                        ires = quantize_linear_int2(W_rot, hf, group_k=64, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 64, 2, cd_rounds)
                        sc_dq = quant_double_u8_pos(sc_f)
                        W_hat_rot = (2.0 * U_c.float() - 3.0) * sc_dq.repeat_interleave(64, dim=1)
                        tot_bits += n_p * 2.128

                    if rname in wsq_by_role and not is_edge:
                        err = W_rot - W_hat_rot
                        wsq = 10.0 * math.log10(float(((W_rot @ L_chol) ** 2).mean().item()) / max(float(((err @ L_chol) ** 2).mean().item()), 1e-12))
                        wsq_by_role[rname].append(wsq)

                    with torch.no_grad():
                        mod.weight.copy_(block_hadamard_transform(W_hat_rot, H_BLOCK).to(torch.bfloat16))

            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    out = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                    h_q[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())

        ppl = eval_ppl(base_model)
        avg_bpw = tot_bits / max(1, tot_params)
        dt_v = time.perf_counter() - ts
        print(
            f"[RESULT] {name:30s} | BPW={avg_bpw:.3f} | PPL={ppl:6.3f} | "
            f"gate={np.mean(wsq_by_role['gate']):5.2f} up={np.mean(wsq_by_role['up']):5.2f} dn={np.mean(wsq_by_role['down']):5.2f} dB | {dt_v:.1f}s",
            flush=True,
        )
        return {
            "name": name, "bpw": round(avg_bpw, 4), "ppl": round(ppl, 3),
            "gate_db": round(float(np.mean(wsq_by_role["gate"])), 2),
            "up_db": round(float(np.mean(wsq_by_role["up"])), 2),
            "dn_db": round(float(np.mean(wsq_by_role["down"])), 2),
            "sec": round(dt_v, 1),
        }

    results = [
        run_variant("v11_ref (2.29 BPW)",       use_swiglu_smooth=False, use_norm_smooth=False, cd_rounds=2),
        run_variant("v12A_Smooth (Norm+SwiGLU)", use_swiglu_smooth=True,  use_norm_smooth=True,  cd_rounds=2),
        run_variant("v12B_Smooth+Q_INT2 (trim)", use_swiglu_smooth=True,  use_norm_smooth=True,  cd_rounds=3, attn_q_int2=True),
        run_variant("v12C_Smooth+GateTrit5",     use_swiglu_smooth=True,  use_norm_smooth=True,  cd_rounds=3, gate_trit5=True, attn_q_int2=True),
    ]
    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_v12_shrink_l40s", "L40S", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"bf16_ppl": round(ppl_bf16, 3), "results": results, "seconds": round(dt, 1), "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = run_ablate_v12_shrink.remote()
    print(f"\n=== v12 SHRINK + SMOOTH ABLATION ON Qwen3-1.7B (BF16 = {res['bf16_ppl']}) ===")
    for r in res["results"]:
        print(f"  {r['name']:30s} | BPW={r['bpw']:.3f} | PPL={r['ppl']:6.3f} | gate={r['gate_db']} up={r['up_db']} dn={r['dn_db']} dB")
    print(f"  Time: {res['seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
