"""QuinaryLUT Research Frontier Probe — Parts C & D (Ultra-Frugal L4, ~85s, ~$0.018):
  Part C: Real Qwen4-35B-A3B (V145EngineQwen4) Hyper-TPS & Thinking Dynamics:
          - Unique-Expert overlap U(B) across all 40 layers for B=1..16 (proves Unique-MoE speedup ceiling!)
          - Rolling Suffix-Automaton hit rate on real <think> math & coding traces (384 tok each!)
          - Native MTP multi-step drift cos(h_mtp, h_main), norm ratio, & Top-1/Top-2/Top-4 Branching Tree Oracle!
  Part D: Real Qwen4 QSA Post-RoPE Q/K/V Audit:
          - Unrotated Q4 vs v14.5 FWHT+Q4 vs TurboQuant-4 (Q3+QJL) vs TurboQuant-3 (Q2+QJL) vs TurboQuant-2!
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-probe-part-cd")


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=49152,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_part_cd() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.ops import (
        v14_deltanet_step_trace,
        v14_gqa_q4_decode,
        v14_moe_routed_forward,
        v145_bf16_gemv_exact,
        v145_grouped_rmsnorm,
        v145_hc_down_inj_w8,
        v145_hc_resid_add_inplace,
        v145_hc_up_mix_w8,
        v145_mtp_moe_q4_forward,
        v145_qsa_prep_qkv_q4write,
        v145_router_topk8_bf16,
        v145_shared_expert_w8_add,
        v145_w8a16_gemv,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t_all = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(42)

    def had256(x: torch.Tensor) -> torch.Tensor:
        return block_hadamard_transform(x, block_size=256)

    def lloyd_max_levels(bits: int) -> tuple[torch.Tensor, torch.Tensor]:
        if bits == 1:
            c = torch.tensor([-0.79788456, 0.79788456], device=device)
        elif bits == 2:
            c = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], device=device)
        elif bits == 3:
            c = torch.tensor(
                [-2.1519457, -1.3439092, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439092, 2.1519457],
                device=device,
            )
        elif bits == 4:
            c = torch.tensor(
                [
                    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
                    0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
                ],
                device=device,
            )
        else:
            raise ValueError(bits)
        return c, 0.5 * (c[:-1] + c[1:])

    def quant_lloyd(x_norm: torch.Tensor, bits: int) -> torch.Tensor:
        c, bounds = lloyd_max_levels(bits)
        return c[torch.bucketize(x_norm, bounds)]

    eng = V145EngineQwen4(
        model_dir=f"{VOL_PATH}/models/Qwen4-35B-A3B",
        ckpt_dir=f"{VOL_PATH}/qwen4_35b_v14_kl",
        max_seq_len=4096,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=65536,
        device="cuda",
    )
    tok4 = eng.tokenizer

    def mtp_step_with_logits(prev_h4: torch.Tensor, tok_ids: torch.Tensor, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = eng.mtp
        assert m is not None
        T = int(prev_h4.shape[0])
        en = v145_grouped_rmsnorm(eng._embed(tok_ids), m["pre_emb_norm"], eng.hidden_size, eng.eps)
        hn4 = v145_grouped_rmsnorm(prev_h4, m["pre_hid_norm"], eng.hidden_size, eng.eps)
        fe = v145_w8a16_gemv(en, m["fc_e_i8"], m["fc_e_sc"]).unsqueeze(1)
        fh = v145_w8a16_gemv(hn4.view(T * eng.hc_count, eng.hidden_size), m["fc_h_i8"], m["fc_h_sc"]).view(T, eng.hc_count, eng.hidden_size)
        h = (fh + fe).flatten(-2).contiguous()

        hn = v145_grouped_rmsnorm(h, m["attn_hc_norm"], eng.hidden_size, eng.eps)
        mix, inj_a = v145_hc_down_inj_w8(hn, m["attn_hc_di_i8"], m["attn_hc_di_sc"], rank=eng.hc_lowrank, hc_count=eng.hc_count)
        x_a = v145_hc_up_mix_w8(mix, hn, m["attn_hc_up_i8"], m["attn_hc_up_sc"])

        qkv = v145_w8a16_gemv(x_a, m["qkv_i8"], m["qkv_sc"])
        q_out, gate_out = v145_qsa_prep_qkv_q4write(
            qkv, m["q_norm"], m["k_norm"], eng.cos_table, eng.sin_table, pos_ids,
            m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
            num_q=eng.num_q_heads, num_kv=eng.num_kv_heads, eps=eng.eps,
        )
        attn_out = v14_gqa_q4_decode(
            q_out, gate_out.reshape(T, -1), m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
            pos_ids, sm_scale=eng.sm_scale,
        )
        y_a = v145_w8a16_gemv(attn_out, m["o_i8"], m["o_sc"])
        v145_hc_resid_add_inplace(h, y_a, inj_a)

        hn = v145_grouped_rmsnorm(h, m["mlp_hc_norm"], eng.hidden_size, eng.eps)
        mix, inj_m = v145_hc_down_inj_w8(hn, m["mlp_hc_di_i8"], m["mlp_hc_di_sc"], rank=eng.hc_lowrank, hc_count=eng.hc_count)
        x_m = v145_hc_up_mix_w8(mix, hn, m["mlp_hc_up_i8"], m["mlp_hc_up_sc"])

        topk_ids, topk_w = v145_router_topk8_bf16(x_m, m["router_w"], eng.norm_topk_prob)
        y_r = v145_mtp_moe_q4_forward(x_m, topk_ids, topk_w, m["gu_q4"], m["gu_sc"], m["dn_q4"], m["dn_sc"])
        y_m = v145_shared_expert_w8_add(x_m, y_r, m["sh_gu_i8"], m["sh_gu_sc"], m["sh_dn_i8"], m["sh_dn_sc"], m["sh_gate_s"])
        v145_hc_resid_add_inplace(h, y_m, inj_m)

        hn_f = v145_grouped_rmsnorm(h, m["fin_norm"], eng.hidden_size, eng.eps)
        mf = F.silu(v145_w8a16_gemv(hn_f, m["fin_dn_i8"], m["fin_dn_sc"]) * 0.25)
        h_fin = v145_hc_up_mix_w8(mf, hn_f, m["fin_up_i8"], m["fin_up_sc"])
        logits_sl = eng._lm_head_logits_perm(h_fin, max_rows=eng.mtp_shortlist_k)[0].float()
        return h, logits_sl

    prompts = {
        "math_think": (
            "Solve step by step. Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
            "Check every factor pair carefully, verify each candidate, and give the final sum."
        ),
        "coding": (
            "Write a clean Python implementation of a Red-Black Tree with insert, search, and in-order traversal, "
            "including left/right rotation helpers and full docstrings."
        ),
    }

    part_c: dict[str, Any] = {}
    part_d: dict[str, Any] = {}

    for dom, p_txt in prompts.items():
        msgs = [{"role": "user", "content": p_txt}]
        try:
            p_ids = tok4.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=(dom == "math_think")
            )
        except TypeError:
            p_ids = tok4.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])

        # 1. Generate 384 exact tokens (recording h4 at every step!)
        N_GEN = 384
        eng.reset_cache()
        h4_cur, first_tok = eng.prefill(p_ids, chunk_size=12, update_mtp_kv=True)
        gen_toks = [first_tok]
        gen_h4 = [h4_cur.clone()]
        pos = len(p_ids)
        for _ in range(N_GEN - 1):
            t_in = torch.tensor([gen_toks[-1]], dtype=torch.long, device=device)
            p_in = torch.tensor([pos], dtype=torch.long, device=device)
            pe = eng.cpu_ple.step_batch_pinned([gen_toks[-1]]).to(device) if eng.cpu_ple is not None else None
            h4_nxt = eng._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            nxt_tok = int(eng._lm_head_argmax(eng._final_mix(h4_nxt), shortlist=False).item())
            gen_toks.append(nxt_tok)
            gen_h4.append(h4_nxt.clone())
            pos += 1

        # 2. Rolling Suffix-Automaton / N-gram Oracle (both standalone AND per-step hit rate!)
        def suffix_propose(h_list: list[int], idx_map: dict, max_draft: int = 8) -> list[int]:
            if len(h_list) < 3:
                return []
            cands = idx_map.get((h_list[-3], h_list[-2], h_list[-1]))
            if not cands:
                return []
            best_pos, best_back = -1, 0
            for cp in cands[-24:]:
                if cp + 1 >= len(h_list):
                    continue
                bl = 3
                while bl < 12 and cp - bl >= 0 and len(h_list) - 1 - bl >= 0 and h_list[cp - bl] == h_list[len(h_list) - 1 - bl]:
                    bl += 1
                if bl >= best_back:
                    best_back = bl
                    best_pos = cp
            if best_pos < 0:
                return []
            return h_list[best_pos + 1 : best_pos + 1 + max_draft]

        hist = list(p_ids)
        ng3: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for idx in range(2, len(hist)):
            ng3[(hist[idx - 2], hist[idx - 1], hist[idx])].append(idx)
        suf_hits = 0
        suf_acc_all = []
        for i in range(len(gen_toks)):
            prop = suffix_propose(hist, ng3, max_draft=8)
            if prop:
                suf_hits += 1
                ml = 0
                while ml < len(prop) and i + ml < len(gen_toks) and prop[ml] == gen_toks[i + ml]:
                    ml += 1
                suf_acc_all.append(ml)
            hist.append(gen_toks[i])
            if len(hist) >= 3:
                ng3[(hist[-3], hist[-2], hist[-1])].append(len(hist) - 1)

        sim_steps_suf, sim_toks_suf, i_sim = 0, 0, 0
        hist_sim = list(p_ids)
        ng3_sim: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for idx in range(2, len(hist_sim)):
            ng3_sim[(hist_sim[idx - 2], hist_sim[idx - 1], hist_sim[idx])].append(idx)
        while i_sim < len(gen_toks):
            prop = suffix_propose(hist_sim, ng3_sim, max_draft=8)
            ml = 0
            while ml < len(prop) and i_sim + ml < len(gen_toks) and prop[ml] == gen_toks[i_sim + ml]:
                ml += 1
            adv = min(len(gen_toks) - i_sim, 1 + ml)
            for k_a in range(adv):
                hist_sim.append(gen_toks[i_sim + k_a])
                if len(hist_sim) >= 3:
                    ng3_sim[(hist_sim[-3], hist_sim[-2], hist_sim[-1])].append(len(hist_sim) - 1)
            i_sim += adv
            sim_steps_suf += 1
            sim_toks_suf += adv

        # 3. Native MTP Multi-Step Drift cos(h_mtp, h_main), norm_ratio, Top-1/Top-2/Top-4 & EVICT confidence!
        eng.reset_cache()
        eng.prefill(p_ids, chunk_size=12, update_mtp_kv=True)
        mtp_cos = defaultdict(list)
        mtp_nr = defaultdict(list)
        mtp_p1_hit = defaultdict(list)
        mtp_p1_miss = defaultdict(list)
        mtp_top2_ora = [0] * 6
        mtp_top4_ora = [0] * 6
        mtp_chain_acc = [0] * 6
        n_probes = 0
        pos_m = len(p_ids)

        for step_i in range(len(gen_toks) - 7):
            if step_i % 10 == 0:
                hc = gen_h4[step_i]
                tc = torch.tensor([gen_toks[step_i]], dtype=torch.long, device=device)
                alive = True
                for j in range(6):
                    p_j = torch.tensor([pos_m - 1 + j], dtype=torch.long, device=device)
                    hc_next, logits_sl = mtp_step_with_logits(hc, tc, p_j)

                    h_gt = gen_h4[step_i + j + 1].float()
                    h_pr = hc_next.float()
                    mtp_cos[j].append(float(F.cosine_similarity(h_pr, h_gt, dim=-1).item()))
                    mtp_nr[j].append(float((h_pr.norm() / h_gt.norm().clamp_min(1e-8)).item()))

                    probs_sl = F.softmax(logits_sl, dim=-1)
                    top4 = probs_sl.topk(4)
                    top4_tok = eng.vocab_perm.index_select(0, top4.indices).tolist()
                    p1_val = float(top4.values[0].item())
                    gt_tok = gen_toks[step_i + j + 1]

                    hit1 = (top4_tok[0] == gt_tok)
                    if hit1:
                        mtp_p1_hit[j].append(p1_val)
                    else:
                        mtp_p1_miss[j].append(p1_val)
                    if gt_tok in top4_tok[:2]:
                        mtp_top2_ora[j] += 1
                    if gt_tok in top4_tok[:4]:
                        mtp_top4_ora[j] += 1
                    if alive and hit1:
                        mtp_chain_acc[j] += 1
                    else:
                        alive = False

                    hc = hc_next
                    tc = torch.tensor([top4_tok[0]], dtype=torch.long, device=device)
                n_probes += 1

            eng._mtp_forward_step(
                gen_h4[step_i],
                torch.tensor([gen_toks[step_i]], dtype=torch.long, device=device),
                torch.tensor([pos_m - 1], dtype=torch.long, device=device),
                kv_only=True,
            )
            pos_m += 1

        # 4. Replay gen_toks in chunks of 16 -> capture exact Router Top-8 IDs (all 40L!) + real Q/K/V (Part D!)
        eng.reset_cache()
        eng.prefill(p_ids, chunk_size=12, update_mtp_kv=False)
        layer_eids = [[] for _ in range(eng.n_layers)]
        capture_qkv = (dom == "math_think")
        q_bufs = defaultdict(list)
        k_bufs = defaultdict(list)
        v_bufs = defaultdict(list)

        ple_gen = eng.cpu_ple.step_seq(gen_toks) if eng.cpu_ple is not None else None
        for s0 in range(0, len(gen_toks), 16):
            s1 = min(len(gen_toks), s0 + 16)
            t_in = torch.tensor(gen_toks[s0:s1], dtype=torch.long, device=device)
            p_in = torch.arange(len(p_ids) + s0, len(p_ids) + s1, dtype=torch.long, device=device)
            pe = ple_gen[s0:s1].to(device) if ple_gen is not None else None
            B = t_in.shape[0]
            h = eng._embed(t_in).repeat(1, eng.hc_count)
            for li, ld in enumerate(eng.layers):
                if ld["has_ple"] and pe is not None:
                    h = h + eng._ple_forward(h, pe, ld, record_trace=False)
                hn = v145_grouped_rmsnorm(h, ld["attn_hc_norm"], eng.hidden_size, eng.eps)
                mix, inj_a = v145_hc_down_inj_w8(hn, ld["attn_hc_di_i8"], ld["attn_hc_di_sc"], rank=eng.hc_lowrank, hc_count=eng.hc_count)
                x_attn = v145_hc_up_mix_w8(mix, hn, ld["attn_hc_up_i8"], ld["attn_hc_up_sc"])

                if ld["type"] == "linear_attention":
                    di = ld["dn_idx"]
                    qkvz = ld["qkvz"](x_attn)
                    ab = v145_bf16_gemv_exact(x_attn, ld["w_ab"])
                    core = v14_deltanet_step_trace(
                        qkvz[:, :8192], qkvz[:, 8192:], ab[:, : eng.dn_v_heads], ab[:, eng.dn_v_heads :],
                        eng.conv_states[di], ld["conv_w"], ld["A_log"], ld["dt_bias"],
                        eng.rec_states[di], ld["gnorm_w"],
                        num_k_heads=eng.dn_k_heads, num_v_heads=eng.dn_v_heads,
                        eps=eng.eps, use_sigmoid_gate=True,
                    )
                    y_attn = ld["out_proj"](core)
                else:
                    fi = ld["fa_idx"]
                    qkv = v145_w8a16_gemv(x_attn, ld["qkv_i8"], ld["qkv_sc"])
                    q_out, gate_out = v145_qsa_prep_qkv_q4write(
                        qkv, ld["q_norm"], ld["k_norm"], eng.cos_table, eng.sin_table, p_in,
                        eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi],
                        num_q=eng.num_q_heads, num_kv=eng.num_kv_heads, eps=eng.eps,
                    )
                    if capture_qkv and fi in (0, 4, 9):
                        q_bufs[fi].append(q_out.float().cpu())
                        k_raw = qkv[:, eng.num_q_heads * 512 : eng.num_q_heads * 512 + eng.num_kv_heads * 256].view(B, eng.num_kv_heads, 256).float()
                        v_raw = qkv[:, eng.num_q_heads * 512 + eng.num_kv_heads * 256 :].view(B, eng.num_kv_heads, 256).float()
                        k_rms = k_raw.pow(2).mean(dim=-1, keepdim=True).add(eng.eps).rsqrt()
                        k_n = k_raw * k_rms * ld["k_norm"].view(1, 1, 256)
                        cs = eng.cos_table.index_select(0, p_in).float().unsqueeze(1)
                        sn = eng.sin_table.index_select(0, p_in).float().unsqueeze(1)
                        k0 = k_n[:, :, :32]; k1 = k_n[:, :, 32:64]
                        kr0 = k0 * cs[:, :, :32] - k1 * sn[:, :, :32]
                        kr1 = k1 * cs[:, :, 32:64] + k0 * sn[:, :, 32:64]
                        k_bufs[fi].append(torch.cat([kr0, kr1, k_n[:, :, 64:]], dim=-1).cpu())
                        v_bufs[fi].append(v_raw.cpu())
                    attn_out = v14_gqa_q4_decode(
                        q_out, gate_out.reshape(B, -1), eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi],
                        p_in, sm_scale=eng.sm_scale,
                    )
                    y_attn = v145_w8a16_gemv(attn_out, ld["o_i8"], ld["o_sc"])
                v145_hc_resid_add_inplace(h, y_attn, inj_a)

                hn = v145_grouped_rmsnorm(h, ld["mlp_hc_norm"], eng.hidden_size, eng.eps)
                mix, inj_m = v145_hc_down_inj_w8(hn, ld["mlp_hc_di_i8"], ld["mlp_hc_di_sc"], rank=eng.hc_lowrank, hc_count=eng.hc_count)
                x_mlp = v145_hc_up_mix_w8(mix, hn, ld["mlp_hc_up_i8"], ld["mlp_hc_up_sc"])

                topk_ids, topk_w = v145_router_topk8_bf16(x_mlp, ld["router_w"], eng.norm_topk_prob)
                layer_eids[li].append(topk_ids.cpu())
                y_routed = v14_moe_routed_forward(
                    x_mlp, topk_ids, topk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                    eng.cb_u32, eng.cb_scale, col_perm=ld["col_perm"],
                )
                y_mlp = v145_shared_expert_w8_add(
                    x_mlp, y_routed, ld["sh_gu_i8"], ld["sh_gu_sc"], ld["sh_dn_i8"], ld["sh_dn_sc"], ld["sh_gate_s"]
                )
                v145_hc_resid_add_inplace(h, y_mlp, inj_m)

        eids_t = torch.stack([torch.cat(layer_eids[li], dim=0) for li in range(eng.n_layers)], dim=1)  # [T, 40, 8]
        u_stats = {}
        for B_win in [1, 2, 3, 4, 6, 8, 12, 16]:
            u_counts = []
            for t0 in range(0, eids_t.shape[0] - B_win + 1, max(1, B_win // 2)):
                win = eids_t[t0 : t0 + B_win]
                for li in range(eng.n_layers):
                    u_counts.append(int(torch.unique(win[:, li, :]).numel()))
            mean_u = float(np.mean(u_counts))
            u_stats[f"B{B_win}"] = {
                "unique_experts": round(mean_u, 2),
                "raw_slots": B_win * 8,
                "dedup_speedup_x": round((B_win * 8) / max(mean_u, 1e-6), 2),
                "vs_b1_cost_x": round(mean_u / 8.0, 2),
            }

        mtp_rec = {
            "n_probes": n_probes,
            "cos_h_mtp_vs_main": [round(float(np.mean(mtp_cos[j])), 4) for j in range(6)],
            "norm_ratio": [round(float(np.mean(mtp_nr[j])), 4) for j in range(6)],
            "p1_when_hit": [round(float(np.mean(mtp_p1_hit[j])) if mtp_p1_hit[j] else 0.0, 3) for j in range(4)],
            "p1_when_miss": [round(float(np.mean(mtp_p1_miss[j])) if mtp_p1_miss[j] else 0.0, 3) for j in range(4)],
            "chain_joint_acc": [round(mtp_chain_acc[j] / max(1, n_probes), 3) for j in range(6)],
            "top2_oracle_acc": [round(mtp_top2_ora[j] / max(1, n_probes), 3) for j in range(6)],
            "top4_oracle_acc": [round(mtp_top4_ora[j] / max(1, n_probes), 3) for j in range(6)],
            "mean_chain_acc_tok": round(1.0 + sum(mtp_chain_acc) / max(1, n_probes), 2),
        }
        suf_rec = {
            "trigger_rate": round(suf_hits / max(1, len(gen_toks)), 3),
            "mean_acc_if_trig": round(float(np.mean(suf_acc_all)) if suf_acc_all else 0.0, 2),
            "max_match": int(max(suf_acc_all)) if suf_acc_all else 0,
            "standalone_tok_per_step": round(sim_toks_suf / max(1, sim_steps_suf), 2),
            "sample_text": tok4.decode(gen_toks[:100], skip_special_tokens=False),
        }
        part_c[dom] = {"unique_experts": u_stats, "mtp_drift": mtp_rec, "suffix_trie": suf_rec}
        print(f"\n[{dom}] Sample head: {suf_rec['sample_text'][:180]!r}", flush=True)
        print(f"[{dom}] Unique-MoE U(B) (out of B*8 slots):", flush=True)
        for bk, bv in u_stats.items():
            print(f"  {bk:3s}: U={bv['unique_experts']:5.2f} / {bv['raw_slots']:3d} -> dedup={bv['dedup_speedup_x']:.2f}x (MoE HBM vs B=1: {bv['vs_b1_cost_x']:.2f}x)", flush=True)
        print(f"[{dom}] MTP Drift cos(h_mtp, h_main): {mtp_rec['cos_h_mtp_vs_main']} | norm_ratio={mtp_rec['norm_ratio']}", flush=True)
        print(f"[{dom}] MTP Chain j=0..5: {mtp_rec['chain_joint_acc']} (avg={mtp_rec['mean_chain_acc_tok']}) | Top2={mtp_rec['top2_oracle_acc']} | Top4={mtp_rec['top4_oracle_acc']}", flush=True)
        print(f"[{dom}] MTP Confidence (EVICT): p1_hit={mtp_rec['p1_when_hit']} vs p1_miss={mtp_rec['p1_when_miss']}", flush=True)
        print(f"[{dom}] Suffix-Trie: trig={suf_rec['trigger_rate']:.1%} | acc_if_trig={suf_rec['mean_acc_if_trig']:.2f} | max={suf_rec['max_match']} | standalone={suf_rec['standalone_tok_per_step']:.2f} tok/step", flush=True)

        if capture_qkv:
            print("\n" + "=" * 78 + "\n[PART D] Real Qwen4 QSA Post-RoPE KV: v14.5 FWHT+Q4 vs TurboQuant-QJL (4b/3b/2b)\n" + "=" * 78, flush=True)
            D = 256
            radem = (torch.randint(0, 2, (D,), device=device, dtype=torch.float32) * 2.0 - 1.0)
            radem_jl = (torch.randint(0, 2, (D,), device=device, dtype=torch.float32) * 2.0 - 1.0)

            def qjl_proj(x: torch.Tensor) -> torch.Tensor:
                return had256(x * radem_jl)

            for fi in (0, 4, 9):
                Q_all = torch.cat(q_bufs[fi], dim=0).to(device)
                K_all = torch.cat(k_bufs[fi], dim=0).to(device)
                V_all = torch.cat(v_bufs[fi], dim=0).to(device)
                T_kv = Q_all.shape[0]
                Q_sub = Q_all[-96:]
                sm_sc = 1.0 / math.sqrt(256.0)
                exact_scores = torch.einsum("qhd,khd->hqk", Q_sub, K_all.repeat_interleave(8, dim=1)) * sm_sc
                q_pos = torch.arange(T_kv - 96, T_kv, device=device)[:, None]
                k_pos = torch.arange(T_kv, device=device)[None, :]
                cmask = k_pos > q_pos
                exact_sm = exact_scores.masked_fill(cmask.unsqueeze(0), -1e9)
                exact_p = F.softmax(exact_sm, dim=-1)
                exact_o = torch.einsum("hqk,khd->qhd", exact_p, V_all.repeat_interleave(8, dim=1))

                def eval_kv(mode: str, bits: int) -> dict[str, Any]:
                    if mode == "unrot":
                        k_rms = K_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        K_hat = quant_lloyd(K_all / k_rms, bits) * k_rms
                        v_rms = V_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        V_hat = quant_lloyd(V_all / v_rms, bits) * v_rms
                        scores = torch.einsum("qhd,khd->hqk", Q_sub, K_hat.repeat_interleave(8, dim=1)) * sm_sc
                    elif mode == "fwht":
                        Qr = had256(Q_sub * radem)
                        Kr = had256(K_all * radem)
                        Vr = had256(V_all * radem)
                        k_rms = Kr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Kr_hat = quant_lloyd(Kr / k_rms, bits) * k_rms
                        v_rms = Vr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        V_hat = had256(quant_lloyd(Vr / v_rms, bits) * v_rms) * radem
                        scores = torch.einsum("qhd,khd->hqk", Qr, Kr_hat.repeat_interleave(8, dim=1)) * sm_sc
                    elif mode == "turboquant":
                        Qr = had256(Q_sub * radem)
                        Kr = had256(K_all * radem)
                        Vr = had256(V_all * radem)
                        k_rms = Kr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Kr_mse = quant_lloyd(Kr / k_rms, bits - 1) * k_rms
                        r_k = Kr - Kr_mse
                        r_norm = r_k.norm(dim=-1, keepdim=True).clamp_min(1e-7)
                        s_r = torch.sign(qjl_proj(r_k))
                        s_r[s_r == 0] = 1.0
                        q_jl = qjl_proj(Qr)
                        v_rms = Vr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        V_hat = had256(quant_lloyd(Vr / v_rms, bits) * v_rms) * radem
                        dot_mse = torch.einsum("qhd,khd->hqk", Qr, Kr_mse.repeat_interleave(8, dim=1))
                        dot_qjl = (
                            math.sqrt(math.pi / 2.0) / math.sqrt(float(D))
                            * torch.einsum("qhd,khd->hqk", q_jl, (s_r * r_norm).repeat_interleave(8, dim=1))
                        )
                        scores = (dot_mse + dot_qjl) * sm_sc
                    else:
                        raise ValueError(mode)

                    valid = ~cmask.unsqueeze(0).expand_as(scores)
                    diff_s = (scores - exact_scores)[valid]
                    rmse_s = float(diff_s.pow(2).mean().sqrt().item())
                    top_mask = exact_sm > torch.quantile(exact_scores[valid], 0.95)
                    top_bias = float((scores - exact_scores)[top_mask].mean().item())
                    p_hat = F.softmax(scores.masked_fill(cmask.unsqueeze(0), -1e9), dim=-1)
                    kl_attn = float((exact_p * (exact_p.clamp_min(1e-9).log() - p_hat.clamp_min(1e-9).log())).sum(dim=-1).mean().item())
                    o_hat = torch.einsum("hqk,khd->qhd", p_hat, V_hat.repeat_interleave(8, dim=1))
                    o_sqnr = float(10.0 * math.log10(exact_o.pow(2).sum().item() / max((o_hat - exact_o).pow(2).sum().item(), 1e-18)))
                    return {
                        "bits": bits,
                        "score_rmse": round(rmse_s, 4),
                        "top5_bias": round(top_bias, 4),
                        "attn_kl": round(kl_attn, 5),
                        "out_sqnr_db": round(o_sqnr, 2),
                    }

                l_kv = {}
                for sname, smode, sbits in [
                    ("unrot_Q4", "unrot", 4),
                    ("v145_FWHT_Q4", "fwht", 4),
                    ("TurboQuant_4b", "turboquant", 4),
                    ("v145_FWHT_Q3", "fwht", 3),
                    ("TurboQuant_3b", "turboquant", 3),
                    ("TurboQuant_2b", "turboquant", 2),
                ]:
                    l_kv[sname] = eval_kv(smode, sbits)
                part_d[f"QSA_L{fi}"] = l_kv
                print(f"  [QSA #{fi}]", flush=True)
                for sn, sv in l_kv.items():
                    print(
                        f"    {sn:14s} ({sv['bits']}b) | score_RMSE={sv['score_rmse']:.4f} | top5%_bias={sv['top5_bias']:+.4f} "
                        f"| AttnKL={sv['attn_kl']:.5f} | OutSQNR={sv['out_sqnr_db']:.2f}dB",
                        flush=True,
                    )

    out = {"part_c": part_c, "part_d": part_d, "sec": round(time.perf_counter() - t_all, 1)}
    (Path(VOL_PATH) / "probe_part_cd_l4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    _record_spend("L4", time.perf_counter() - t_all, "probe_part_cd_l4")
    print(f"\n[PART C & D DONE] {out['sec']}s", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_part_cd.remote()
    print(f"DONE in {res['sec']}s")
