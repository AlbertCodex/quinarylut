"""v13b PPL<=8.0 Breakthrough Ablation on Qwen3-1.7B (Modal L40S, ~3 min, ~$0.05).

Builds on v13 findings (QTIP-HYB L=12 Q=9/10 hits +2.14 dB Gaussian, V1 Right-H256 dropped
WikiPPL 24.13->23.14 & CodePPL 7.37->5.40 at 0 training steps and SMALLER BPW!):
  1. V1_QTIP_gk256_bw4:     Right-H256 QTIP-HYB (Q=9, 2KB SMEM!), gk=256 fp16 (2.0625 BPW), fine bw=4 LDLQ (0-tr)
  2. V2_QTIP_gk64u8_bw4:    Right-H256 QTIP-HYB (Q=9, 2KB SMEM!), gk=64 u8 (2.128 BPW), fine bw=4 LDLQ (0-tr)
  3. V3_QTIP_gk256_BTune:   V1 + FIXED scale-invariant log-scale + QTIP-LUT + RMSNorm Block-Wise Tuning (L40S ~$0.30/27B)
  4. V4_QTIP_gk64u8_BTune:  V2 + FIXED Block-Wise Tuning!
  5. V5_QTIP_gk256_BT+KL:   V3 + fast 80-step end-to-end KL polish of ONLY scales + QTIP-LUT + RMSNorms (0 code changes!)

Evaluated on BOTH WikiText-2 TEST and held-out HumanEval Python Code-PPL (zero leakage!).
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

app = modal.App("quinarylut-ablate-v13b-ppl8")

# Reuse exact same QTIP Viterbi CUDA kernel cached on /vol/torch_ext_cache/qtip_viterbi_l12_v1_sm89!
from quinarylut.experiments.ablate_v13_ppl8_l40s import _QTIP_VITERBI_CUDA


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=24576,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_ablate_v13b() -> dict[str, Any]:
    from pathlib import Path
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.gptq_cuda import cd_block64_step
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int3 import quantize_linear_int3
    from quinarylut.quant.quinary import prepare_full_hessian_factors

    t0 = time.perf_counter()
    device = torch.device("cuda")

    build_dir = Path(VOL_PATH) / "torch_ext_cache" / "qtip_viterbi_l12_v1_sm89"
    build_dir.mkdir(parents=True, exist_ok=True)
    viterbi_ext = load_inline(
        name="qtip_viterbi_l12_v1",
        cpp_sources="",
        cuda_sources=_QTIP_VITERBI_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=False,
    )

    # Train optimal Q=9 (512 entries = ONLY 2.0 KB fp16 SMEM -> fits 4+ blocks/SM with 92 KB L1 free!)
    Q_MAIN = 9
    CB_SIZE = 1 << Q_MAIN
    Q_SHIFT = 32 - Q_MAIN
    gen = torch.Generator(device=device).manual_seed(51)
    cb = torch.randn((CB_SIZE, 2), dtype=torch.float32, device=device, generator=gen) * 0.9
    G_tr = torch.randn((4096, 256), dtype=torch.float32, device=device, generator=gen)
    ones_h = torch.ones((256,), dtype=torch.float32, device=device)
    for it in range(14):
        _, idx, q_out, _ = viterbi_ext.qtip_viterbi_l12(G_tr, ones_h, cb.contiguous(), None, 128, Q_SHIFT)
        if it < 13:
            flat_idx = idx.reshape(-1).long()
            cnt = torch.zeros((CB_SIZE,), dtype=torch.float32, device=device)
            sums = torch.zeros((CB_SIZE, 2), dtype=torch.float32, device=device)
            cnt.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
            sums.scatter_add_(0, flat_idx.unsqueeze(1).expand(-1, 2), G_tr.reshape(-1, 2))
            valid = cnt > 4.0
            cb[valid] = sums[valid] / cnt[valid].unsqueeze(1)
    G_val = torch.randn((2048, 256), dtype=torch.float32, device=device, generator=gen)
    _, _, q_val, _ = viterbi_ext.qtip_viterbi_l12(G_val, ones_h, cb.contiguous(), None, 128, Q_SHIFT)
    val_sq = 10.0 * math.log10(float((G_val**2).mean()) / max(float(((G_val - q_val) ** 2).mean()), 1e-12))
    print(f"[QTIP-HYB L=12 Q=9 (512x2 = 2.0 KB fp16 SMEM)] Val SQNR = {val_sq:.2f} dB (+{val_sq-9.08:.2f} dB vs Scalar-2b)", flush=True)
    CB_MAIN = cb.contiguous()

    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    base_model.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # 80x512 calib (64 train + 16 val for strict monotonic block-tune gating!)
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    tr_ids = tok("\n\n".join(t for t in ds_tr["text"] if t), add_special_tokens=False).input_ids
    calib = torch.tensor([tr_ids[i * 512 : (i + 1) * 512] for i in range(80)], dtype=torch.long)

    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in ds_te["text"] if t), add_special_tokens=False).input_ids
    test_wiki = torch.tensor([te_ids[i * 512 : (i + 1) * 512] for i in range(32)], dtype=torch.long)

    ds_code = load_dataset("openai/openai_humaneval", split="test")
    code_txt = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in ds_code)
    code_ids = tok(code_txt, add_special_tokens=False).input_ids
    test_code = torch.tensor([code_ids[i * 512 : (i + 1) * 512] for i in range(min(32, len(code_ids) // 512))], dtype=torch.long)

    @torch.no_grad()
    def eval_ppl(m: nn.Module, chunks: torch.Tensor) -> float:
        nll = 0.0
        ntok = 0
        for i0 in range(0, len(chunks), 4):
            inp = chunks[i0 : i0 + 4].to(device)
            logits = m(input_ids=inp).logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            ntok += int(tgt.numel())
        return math.exp(nll / ntok)

    ppl_bf16_wiki = eval_ppl(base_model, test_wiki)
    ppl_bf16_code = eval_ppl(base_model, test_code)
    print(f"[BF16] Qwen3-1.7B | WikiText-2 = {ppl_bf16_wiki:.3f} | Code-PPL = {ppl_bf16_code:.3f}", flush=True)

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

    def quantize_qtip_fine_ldlq(
        W_rot: torch.Tensor,
        hf: Any,
        cb_t: torch.Tensor,
        q_shift: int,
        group_k: int,       # 64 (u8) or 256 (fp16)
        ldlq_bw: int = 4,   # Fine 4-col (2-pair) LDLQ with 12-col Viterbi lookahead!
        use_u8_sc: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = W_rot.shape
        U_g = hf.U_gptq.to(device=device, dtype=torch.float32)
        H_d = hf.get_H_d(device)
        u_diag_inv2 = 1.0 / (torch.diagonal(U_g).pow(2).clamp_min(1e-8))

        cb_rms = float(cb_t.pow(2).mean().sqrt().item())
        G = K // group_k
        sc = (W_rot.reshape(M, G, group_k).pow(2).mean(dim=-1).sqrt() / max(cb_rms, 1e-5)).clamp_min(1e-7)
        inv_sc_full = (1.0 / sc).repeat_interleave(group_k, dim=1)
        sc_full = sc.repeat_interleave(group_k, dim=1)

        W_work = W_rot.clone()
        Q_norm = torch.empty_like(W_rot)
        idx_map = torch.empty((M, K // 2), dtype=torch.int16, device=device)

        la_cols = 12  # 6-step lookahead inside blk256
        for blk0 in range(0, K, 256):
            blk1 = min(K, blk0 + 256)
            st_cur: torch.Tensor | None = None
            for c0 in range(blk0, blk1, ldlq_bw):
                c1 = min(blk1, c0 + ldlq_bw)
                c_la = min(blk1, c1 + la_cols)
                emit_steps = (c1 - c0) // 2
                X_in = (W_work[:, c0:c_la] * inv_sc_full[:, c0:c_la]).contiguous()
                hw_in = u_diag_inv2[c0:c_la].contiguous()

                _, idx_sub, q_sub, st_end = viterbi_ext.qtip_viterbi_l12(
                    X_in, hw_in, cb_t, st_cur, emit_steps, q_shift
                )
                st_cur = st_end
                idx_map[:, c0 // 2 : c1 // 2] = idx_sub
                Q_norm[:, c0:c1] = q_sub
                Q_scaled = q_sub * sc_full[:, c0:c1]
                if c1 < K:
                    E_sub = W_work[:, c0:c1] - Q_scaled
                    U_sub = U_g[c0:c1, c0:c1]
                    Err_sub = torch.linalg.solve_triangular(U_sub.t(), E_sub.t(), upper=False).t()
                    W_work[:, c1:] -= Err_sub @ U_g[c0:c1, c1:]

        # Exact Full-Hessian optimal scale refit!
        sc = refit_full_hessian_scales(W_rot, Q_norm, sc, H_d, group_k)
        sc_q = quant_double_u8_pos(sc) if use_u8_sc else sc.clamp(1e-7, 65504.0).to(torch.float16).float()
        W_hat_rot = Q_norm * sc_q.repeat_interleave(group_k, dim=1)
        return W_hat_rot, idx_map, sc_q

    n_layers = len(base_model.model.layers)
    pos_ids = torch.arange(512, device=device).unsqueeze(0).expand(4, -1)
    with torch.no_grad():
        h_init = base_model.model.embed_tokens(calib.to(device)).cpu()
        pos_emb = base_model.model.rotary_emb(h_init[:4].to(device), pos_ids)

    # Precompute TRUE BF16 trajectory (64 train + 16 val!)
    bf16_layer_outs: list[torch.Tensor] = []
    with torch.no_grad():
        h_cur = h_init.clone()
        for li in range(n_layers):
            layer = base_model.model.layers[li]
            h_nxt = torch.empty_like(h_cur)
            for i0 in range(0, len(calib), 4):
                out = layer(h_cur[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                h_nxt[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())
            bf16_layer_outs.append(h_nxt)
            h_cur = h_nxt
        # Teacher logits for optional light E2E KL polish (top-32 log-probs to save RAM!)
        bf16_final_h = h_cur  # [80, 512, D]

    def run_variant(
        name: str,
        group_k: int = 256,
        use_u8_sc: bool = False,
        ldlq_bw: int = 4,
        block_tune_steps: int = 0,
        e2e_kl_steps: int = 0,
    ) -> dict[str, Any]:
        ts = time.perf_counter()
        base_model.load_state_dict(base_sd)
        base_model.eval()
        h_q = h_init.clone()
        wsq_by_role: dict[str, list[float]] = {"gate": [], "up": [], "down": []}
        tot_bits = 0.0
        tot_params = 0
        # Save per-layer artifacts if we also test fast E2E KL polish
        all_layer_arts: list[dict[str, Any]] = []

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
                for i0 in range(0, 64, 4):  # Calibrate Hessians strictly on train 64!
                    _ = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
            for hk in hooks:
                hk.remove()

            q_artifacts: dict[nn.Linear, dict[str, Any]] = {}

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

                    use_int3 = sname.startswith("attn") or is_edge
                    if use_int3:
                        ires = quantize_linear_int3(W_rot, hf, group_k=256, rank=0, n_iters=1)
                        U_c, sc_f = full_h_cd_sym(W_rot, ires.U_codes, ires.scales.float(), H_d, 256, 3, 1)
                        sc_f16 = sc_f.clamp(1e-7, 65504.0).to(torch.float16).float()
                        W_hat_rot = (2.0 * U_c.float() - 7.0) * sc_f16.repeat_interleave(256, dim=1)
                        tot_bits += n_p * 3.0625
                        if block_tune_steps > 0 or e2e_kl_steps > 0:
                            q_artifacts[mod] = {"type": "int3", "Q": (2.0 * U_c.float() - 7.0), "sc0": sc_f16.clone(), "gk": 256, "u8": False}
                    else:
                        W_hat_rot, idx_map, sc_q = quantize_qtip_fine_ldlq(
                            W_rot, hf, CB_MAIN, Q_SHIFT, group_k=group_k, ldlq_bw=ldlq_bw, use_u8_sc=use_u8_sc
                        )
                        bpw = 2.128 if use_u8_sc else (2.0 + 16.0 / group_k)
                        tot_bits += n_p * bpw + CB_SIZE * 32.0
                        if block_tune_steps > 0 or e2e_kl_steps > 0:
                            q_artifacts[mod] = {"type": "qtip", "idx": idx_map.long(), "sc0": sc_q.clone(), "gk": group_k, "u8": use_u8_sc}

                    if rname in wsq_by_role and not is_edge:
                        err = W_rot - W_hat_rot
                        wsq = 10.0 * math.log10(float(((W_rot @ L_chol) ** 2).mean().item()) / max(float(((err @ L_chol) ** 2).mean().item()), 1e-12))
                        wsq_by_role[rname].append(wsq)

                    with torch.no_grad():
                        mod.weight.copy_(block_hadamard_transform(W_hat_rot, H_BLOCK).to(torch.bfloat16))

            # FIXED Scale-Invariant Block-Wise Tuning (log_mult + QTIP-LUT + Norms + strict val-MSE gate!)
            if block_tune_steps > 0:
                y_tgt_all = bf16_layer_outs[li]
                # Measure exact baseline val MSE on held-out seqs 64..79!
                @torch.no_grad()
                def _val_rel_mse() -> float:
                    num, den = 0.0, 0.0
                    for i0 in range(64, 80, 4):
                        out = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                        yp = (out[0] if isinstance(out, tuple) else out).float()
                        yt = y_tgt_all[i0 : i0 + 4].to(device).float()
                        num += float(((yp - yt) ** 2).sum().item())
                        den += float((yt ** 2).sum().item())
                    return num / max(den, 1e-12)

                mse_before = _val_rel_mse()
                norm_backups = {
                    n_m: n_m.weight.detach().clone()
                    for n_m in (layer.input_layernorm, layer.post_attention_layernorm)
                }

                layer_cb = nn.Parameter(CB_MAIN.clone())
                norm_params = []
                for n_m in norm_backups:
                    n_m.weight.requires_grad_(True)
                    norm_params.append(n_m.weight)

                log_sc_params: list[tuple[nn.Linear, dict[str, Any], nn.Parameter]] = []
                for mod, art in q_artifacts.items():
                    mod.weight.requires_grad_(False)
                    lm = nn.Parameter(torch.zeros_like(art["sc0"]))  # exp(0) == 1.0000 EXACT start!
                    log_sc_params.append((mod, art, lm))

                opt = torch.optim.AdamW([
                    {"params": [layer_cb], "lr": 4e-3},
                    {"params": [x[2] for x in log_sc_params], "lr": 4e-3},
                    {"params": norm_params, "lr": 1.5e-3},
                ], weight_decay=0.0)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=block_tune_steps, eta_min=2e-4)

                orig_fwds: dict[nn.Linear, Any] = {}
                for mod, art, lm in log_sc_params:
                    orig_fwds[mod] = mod.forward
                    sc0_t = art["sc0"]
                    gk_t = art["gk"]
                    if art["type"] == "qtip":
                        idx_t = art["idx"]
                        def _mk_q(idx_l=idx_t, sc0_l=sc0_t, lm_l=lm, gk_l=gk_t, cb_l=layer_cb):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                xr = block_hadamard_transform(x.reshape(-1, orig_sh[-1]).float(), H_BLOCK)
                                sc_eff = sc0_l * torch.exp(lm_l.clamp(-0.6, 0.6))
                                W_r = cb_l[idx_l].reshape(idx_l.shape[0], idx_l.shape[1] * 2) * sc_eff.repeat_interleave(gk_l, dim=1)
                                return F.linear(xr, W_r).to(x.dtype).reshape(*orig_sh[:-1], idx_l.shape[0])
                            return _fwd
                        mod.forward = _mk_q()  # type: ignore[method-assign]
                    else:
                        Q_t = art["Q"]
                        def _mk_i3(Q_l=Q_t, sc0_l=sc0_t, lm_l=lm, gk_l=gk_t):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                xr = block_hadamard_transform(x.reshape(-1, orig_sh[-1]).float(), H_BLOCK)
                                sc_eff = sc0_l * torch.exp(lm_l.clamp(-0.6, 0.6))
                                W_r = Q_l * sc_eff.repeat_interleave(gk_l, dim=1)
                                return F.linear(xr, W_r).to(x.dtype).reshape(*orig_sh[:-1], Q_l.shape[0])
                            return _fwd
                        mod.forward = _mk_i3()  # type: ignore[method-assign]

                for _ in range(block_tune_steps):
                    b_idx = torch.randint(0, 64, (4,))
                    x_b = h_q[b_idx].to(device)
                    y_t = y_tgt_all[b_idx].to(device).float()
                    opt.zero_grad(set_to_none=True)
                    out = layer(x_b, position_ids=pos_ids, position_embeddings=pos_emb)
                    y_p = (out[0] if isinstance(out, tuple) else out).float()
                    loss = ((y_p - y_t) ** 2).mean() / (y_t ** 2).mean().clamp_min(1e-6)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [layer_cb, *norm_params, *(x[2] for x in log_sc_params)], 1.0
                    )
                    opt.step()
                    sched.step()

                # Materialize exact quantized scales + fp16 codebook and gate by held-out val MSE!
                with torch.no_grad():
                    cb_f16 = layer_cb.detach().to(torch.float16).float()
                    w_backups = {}
                    for mod, art, lm in log_sc_params:
                        mod.forward = orig_fwds[mod]  # type: ignore[method-assign]
                        w_backups[mod] = mod.weight.detach().clone()
                        sc_new = art["sc0"] * torch.exp(lm.detach().clamp(-0.6, 0.6))
                        sc_q = quant_double_u8_pos(sc_new) if art["u8"] else sc_new.clamp(1e-7, 65504.0).to(torch.float16).float()
                        art["sc_tuned"] = sc_q
                        if art["type"] == "qtip":
                            W_r = cb_f16[art["idx"]].reshape(art["idx"].shape[0], art["idx"].shape[1] * 2) * sc_q.repeat_interleave(art["gk"], dim=1)
                        else:
                            W_r = art["Q"] * sc_q.repeat_interleave(art["gk"], dim=1)
                        mod.weight.copy_(block_hadamard_transform(W_r, H_BLOCK).to(torch.bfloat16))
                    mse_after = _val_rel_mse()
                    if mse_after >= mse_before:
                        for mod, wb in w_backups.items():
                            mod.weight.copy_(wb)
                        for n_m, nb in norm_backups.items():
                            n_m.weight.copy_(nb)
                    if li in (0, 14, 27):
                        print(f"    [BTune L{li:02d}] val_rel_mse: {mse_before:.5f} -> {mse_after:.5f} ({'KEEP' if mse_after < mse_before else 'REVERT'})", flush=True)
                    for n_m in norm_backups:
                        n_m.weight.requires_grad_(False)
                if e2e_kl_steps > 0:
                    all_layer_arts.append({"layer": layer, "cb": cb_f16.clone(), "arts": q_artifacts})

            with torch.no_grad():
                for i0 in range(0, len(calib), 4):
                    out = layer(h_q[i0 : i0 + 4].to(device), position_ids=pos_ids, position_embeddings=pos_emb)
                    h_q[i0 : i0 + 4].copy_((out[0] if isinstance(out, tuple) else out).cpu())

        # Optional ultra-light End-to-End KL polish of ONLY continuous scales + QTIP-LUT + Norms!
        if e2e_kl_steps > 0:
            # Compute teacher logits on 64 train seqs via cached bf16_final_h + base_model.model.norm + lm_head
            with torch.no_grad():
                w_fn = base_sd["model.norm.weight"].to(device=device, dtype=torch.bfloat16)
                w_lm = base_sd["lm_head.weight"].to(device=device, dtype=torch.bfloat16)
                eps_fn = base_model.model.norm.variance_epsilon
            e2e_params = []
            orig_e2e_fwds = {}
            e2e_mods = []
            for p in base_model.parameters():
                p.requires_grad_(False)
            for la in all_layer_arts:
                lay = la["layer"]
                cb_p = nn.Parameter(la["cb"].clone())
                e2e_params.append({"params": [cb_p], "lr": 1.5e-3})
                for nm in (lay.input_layernorm, lay.post_attention_layernorm):
                    nm.weight.requires_grad_(True)
                    e2e_params.append({"params": [nm.weight], "lr": 5e-4})
                for mod, art in la["arts"].items():
                    sc0_l = art.get("sc_tuned", art["sc0"]).clone()
                    lm_p = nn.Parameter(torch.zeros_like(sc0_l))
                    e2e_params.append({"params": [lm_p], "lr": 1.5e-3})
                    orig_e2e_fwds[mod] = mod.forward
                    e2e_mods.append((mod, art, sc0_l, lm_p, cb_p))
                    if art["type"] == "qtip":
                        def _mk_eq(idx_l=art["idx"], sc0_t=sc0_l, lm_t=lm_p, gk_l=art["gk"], cb_t=cb_p):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                xr = block_hadamard_transform(x.reshape(-1, orig_sh[-1]).float(), H_BLOCK)
                                sc_e = sc0_t * torch.exp(lm_t.clamp(-0.5, 0.5))
                                W_r = cb_t[idx_l].reshape(idx_l.shape[0], idx_l.shape[1] * 2) * sc_e.repeat_interleave(gk_l, dim=1)
                                return F.linear(xr, W_r).to(x.dtype).reshape(*orig_sh[:-1], idx_l.shape[0])
                            return _fwd
                        mod.forward = _mk_eq()  # type: ignore[method-assign]
                    else:
                        def _mk_ei3(Q_l=art["Q"], sc0_t=sc0_l, lm_t=lm_p, gk_l=art["gk"]):
                            def _fwd(x: torch.Tensor) -> torch.Tensor:
                                orig_sh = x.shape
                                xr = block_hadamard_transform(x.reshape(-1, orig_sh[-1]).float(), H_BLOCK)
                                sc_e = sc0_t * torch.exp(lm_t.clamp(-0.5, 0.5))
                                W_r = Q_l * sc_e.repeat_interleave(gk_l, dim=1)
                                return F.linear(xr, W_r).to(x.dtype).reshape(*orig_sh[:-1], Q_l.shape[0])
                            return _fwd
                        mod.forward = _mk_ei3()  # type: ignore[method-assign]
            base_model.model.norm.weight.requires_grad_(True)
            e2e_params.append({"params": [base_model.model.norm.weight], "lr": 5e-4})
            opt_e = torch.optim.AdamW(e2e_params, weight_decay=0.0)
            sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=e2e_kl_steps, eta_min=1e-4)
            for st in range(e2e_kl_steps):
                bi = torch.randint(0, 64, (2,))
                inp_b = calib[bi].to(device)
                with torch.no_grad():
                    hb = bf16_final_h[bi].to(device).float()
                    hb = (hb * torch.rsqrt(hb.pow(2).mean(dim=-1, keepdim=True) + eps_fn)).to(torch.bfloat16) * w_fn
                    t_logits = F.linear(hb, w_lm).float()
                    t_probs = F.softmax(t_logits, dim=-1)
                opt_e.zero_grad(set_to_none=True)
                s_logits = base_model(input_ids=inp_b).logits.float()
                loss = F.kl_div(F.log_softmax(s_logits, dim=-1), t_probs, reduction="batchmean") / s_logits.shape[1]
                loss.backward()
                opt_e.step()
                sch_e.step()
            with torch.no_grad():
                for mod, art, sc0_l, lm_p, cb_p in e2e_mods:
                    mod.forward = orig_e2e_fwds[mod]  # type: ignore[method-assign]
                    sc_n = sc0_l * torch.exp(lm_p.detach().clamp(-0.5, 0.5))
                    sc_q = quant_double_u8_pos(sc_n) if art["u8"] else sc_n.clamp(1e-7, 65504.0).to(torch.float16).float()
                    cb_f16 = cb_p.detach().to(torch.float16).float()
                    if art["type"] == "qtip":
                        W_r = cb_f16[art["idx"]].reshape(art["idx"].shape[0], art["idx"].shape[1] * 2) * sc_q.repeat_interleave(art["gk"], dim=1)
                    else:
                        W_r = art["Q"] * sc_q.repeat_interleave(art["gk"], dim=1)
                    mod.weight.copy_(block_hadamard_transform(W_r, H_BLOCK).to(torch.bfloat16))
            for p in base_model.parameters():
                p.requires_grad_(False)

        ppl_wiki = eval_ppl(base_model, test_wiki)
        ppl_code = eval_ppl(base_model, test_code)
        avg_bpw = tot_bits / max(1, tot_params)
        dt_v = time.perf_counter() - ts
        print(
            f"[RESULT] {name:28s} | BPW={avg_bpw:.3f} | WikiPPL={ppl_wiki:6.3f} | CodePPL={ppl_code:5.3f} | "
            f"gate={np.mean(wsq_by_role['gate']):5.2f} up={np.mean(wsq_by_role['up']):5.2f} dn={np.mean(wsq_by_role['down']):5.2f} dB | {dt_v:.1f}s",
            flush=True,
        )
        return {
            "name": name, "bpw": round(avg_bpw, 4), "wiki_ppl": round(ppl_wiki, 3), "code_ppl": round(ppl_code, 3),
            "gate_db": round(float(np.mean(wsq_by_role["gate"])), 2),
            "up_db": round(float(np.mean(wsq_by_role["up"])), 2),
            "dn_db": round(float(np.mean(wsq_by_role["down"])), 2),
            "sec": round(dt_v, 1),
        }

    results = [
        run_variant("V1_QTIP_Q9_gk256_bw4 (0-tr)",  group_k=256, use_u8_sc=False, ldlq_bw=4, block_tune_steps=0),
        run_variant("V2_QTIP_Q9_gk64u8_bw4 (0-tr)", group_k=64,  use_u8_sc=True,  ldlq_bw=4, block_tune_steps=0),
        run_variant("V3_QTIP_Q9_gk256+BTune60",     group_k=256, use_u8_sc=False, ldlq_bw=4, block_tune_steps=60),
        run_variant("V4_QTIP_Q9_gk64u8+BTune60",    group_k=64,  use_u8_sc=True,  ldlq_bw=4, block_tune_steps=60),
        run_variant("V5_QTIP_Q9_gk256+BT60+KL80",   group_k=256, use_u8_sc=False, ldlq_bw=4, block_tune_steps=60, e2e_kl_steps=80),
    ]
    dt = time.perf_counter() - t0
    sp = _record_spend("ablate_v13b_ppl8_l40s", "L40S", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"bf16_wiki": round(ppl_bf16_wiki, 3), "bf16_code": round(ppl_bf16_code, 3), "results": results, "spend": sp}


@app.local_entrypoint()
def main() -> None:
    res = run_ablate_v13b.remote()
    print(f"\n=== v13b PPL<=8 ABLATION ON Qwen3-1.7B (BF16 Wiki={res['bf16_wiki']} | Code={res['bf16_code']} | v11=24.13/7.37) ===")
    for r in res["results"]:
        print(
            f"  {r['name']:28s} | BPW={r['bpw']:.3f} | Wiki={r['wiki_ppl']:6.3f} | Code={r['code_ppl']:5.3f} | "
            f"gate={r['gate_db']} up={r['up_db']} dn={r['dn_db']} dB | {r['sec']}s"
        )
    print(f"  Est cost: ${res['spend']['est_usd']:.4f}")
