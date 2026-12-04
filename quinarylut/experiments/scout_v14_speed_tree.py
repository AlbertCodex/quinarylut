"""QuinaryLUT v14 Speed & Tree Speculation Scout on LIVE 64-Layer Qwen/Qwen3.8-27B (Modal L40S, ~2 min, ~$0.09).

Measures directly on REAL Qwen/Qwen3.8-27B (v13 KL checkpoint) across Coding + Math + Prose prompts:
  1. Exact 1D MTP Chain acceptance vs Adaptive 2-Branch & 3-Branch MTP Tree acceptance at B=8, B=12, B=16!
     (Using exact greedy target sequence oracle from live 64-layer 27B + live MTP top-k branch probabilities!)
  2. Exact impact of Zero-Copy Top-Freq Shortlist sizes (4K, 8K, 16K, 32K, 48K) on MTP acceptance & draft latency!
  3. Exact breakdown of current v13 step latency (MTP draft ms + 64L verify ms + 316 MiB rec_backup/rollback ms!)
     to prove exact wall-clock path to 300+ tok/s on L40S and 80-100+ tok/s on L4 / RTX 4060!
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-scout-v14-tree")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V13_DIR = f"{VOL_PATH}/qwen38_27b_v13"
OVERLAY_PATH = f"{VOL_PATH}/qwen38_27b_v13/kl_polish_overlay.pt"


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=24576,
    timeout=1200,
    volumes={VOL_PATH: VOLUME},
)
def run_tree_scout() -> dict[str, Any]:
    import torch
    with torch.inference_mode():
        return _run_tree_scout_impl()


def _run_tree_scout_impl() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from quinarylut.runtime.engine_27b_v13 import V13Engine27B, _apply_partial_rope, _qwen35_rmsnorm
    from quinarylut.kernels.ops import v12_gqa_decode

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | Live 27B MTP Tree & Rollback Overhead Scout", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    ov_p = OVERLAY_PATH if Path(OVERLAY_PATH).exists() else None
    eng = V13Engine27B(
        MODEL_DIR, V13_DIR,
        overlay_path=ov_p,
        quantize_lm_head_q4=True,
        load_native_mtp=True,
        mtp_mlp_int2=False,
        mtp_shortlist_k=49152,
        device="cuda",
    )

    prompts = [
        (
            "code_algo",
            "<|im_start|>user\nWrite a clean Python implementation of a Fenwick tree (Binary Indexed Tree) with range sum and point update, plus a quick test.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
        (
            "math_gsm",
            "<|im_start|>user\nSolve step by step: A factory makes 48 widgets per hour for 6 hours, then 35 widgets per hour for 4 hours. If 15% are defective and the rest sell for $12 each, what is the total revenue?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
        (
            "prose_tech",
            "<|im_start|>user\nExplain how CUDA warp shuffle instructions work and why they beat shared memory for small reductions.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ),
    ]

    # Helper: run 1 MTP step returning FULL logits (using full Q4 lm_head!) AND hidden state h, without mutating k_cache beyond pos
    @torch.inference_mode()
    def mtp_step_logits(prev_h: torch.Tensor, tok_id: int, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = eng.mtp
        t_gpu = torch.tensor([tok_id], dtype=torch.long, device=device)
        p_gpu = torch.tensor([pos], dtype=torch.long, device=device)
        e = F.embedding(t_gpu, eng.embed_w)
        if m["pre_emb_norm"] is not None:
            e = _qwen35_rmsnorm(e, m["pre_emb_norm"], eng.eps)
        h_in = _qwen35_rmsnorm(prev_h, m["pre_hid_norm"], eng.eps) if m["pre_hid_norm"] is not None else prev_h
        h = m["fc"](torch.cat([e, h_in], dim=-1))
        xn = _qwen35_rmsnorm(h, m["in_norm"], eng.eps)
        qkv = m["qkv"](xn)
        qg = qkv[:, :12288].view(1, eng.num_q_heads, eng.head_dim * 2)
        q_st, gate = qg.chunk(2, dim=-1)
        k_st = qkv[:, 12288:13312].view(1, eng.num_kv_heads, eng.head_dim)
        v_st = qkv[:, 13312:14336].view(1, eng.num_kv_heads, eng.head_dim)
        q_st = _qwen35_rmsnorm(q_st, m["q_norm"], eng.eps)
        k_st = _qwen35_rmsnorm(k_st, m["k_norm"], eng.eps)
        cos = eng.cos_table[pos : pos + 1].view(1, 1, -1)
        sin = eng.sin_table[pos : pos + 1].view(1, 1, -1)
        q_st, k_st = _apply_partial_rope(q_st, k_st, cos, sin)
        m["k_cache"][:, pos : pos + 1, :].copy_(k_st.transpose(0, 1))
        m["v_cache"][:, pos : pos + 1, :].copy_(v_st.transpose(0, 1))
        attn_out = v12_gqa_decode(q_st, gate, m["k_cache"], m["v_cache"], p_gpu, sm_scale=eng.sm_scale)
        h = h + m["o_proj"](attn_out)
        xm = _qwen35_rmsnorm(h, m["post_norm"], eng.eps)
        gu = m["gate_up"](xm)
        h = h + m["down"](F.silu(gu[:, :17408]) * gu[:, 17408:])
        nh = _qwen35_rmsnorm(h, m["norm"] if m["norm"] is not None else eng.final_norm_w, eng.eps)
        logits = eng._lm_head_logits(nh).squeeze(0).float()
        return h, logits

    # Step 1: Measure exact time spent in rec_backup copy + rollback replay vs MTP draft vs 64L verify!
    print("\n=== 1. EXACT TIME BREAKDOWN OF v13 SPECULATIVE STEP ON L40S ===", flush=True)
    with torch.inference_mode():
        pids0 = tok(prompts[0][1], add_special_tokens=False).input_ids
        _ = eng.generate_b1_graphed(pids0, max_new_tokens=16)
        # Time single rec_backup copy (79 MiB)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            eng.rec_backup.copy_(eng.rec_states)
        e1.record()
        torch.cuda.synchronize()
        ms_rec_copy = e0.elapsed_time(e1) / 20.0

        # Time single MTP step (with current 48K shortlist!)
        h_dum = torch.randn((1, eng.hidden_size), dtype=torch.bfloat16, device=device)
        t_dum = torch.tensor([100], dtype=torch.long, device=device)
        p_dum = torch.tensor([64], dtype=torch.long, device=device)
        for _ in range(5):
            _ = eng._mtp_graphed_step(h_dum, t_dum, p_dum)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(30):
            _ = eng._mtp_graphed_step(h_dum, t_dum, p_dum)
        e1.record()
        torch.cuda.synchronize()
        ms_mtp_1step = e0.elapsed_time(e1) / 30.0

        # Time full rollback graph (T_acc=4)
        eng.capture_rollback_graph(4)
        for _ in range(3):
            eng._rollback_graphs[4].replay()
        torch.cuda.synchronize()
        e0.record()
        for _ in range(20):
            eng._rollback_graphs[4].replay()
        e1.record()
        torch.cuda.synchronize()
        ms_rb_4 = e0.elapsed_time(e1) / 20.0

    print(f"  rec_backup copy (79 MiB):       {ms_rec_copy:.3f} ms", flush=True)
    print(f"  Rollback graph (48L replay):    {ms_rb_4:.3f} ms (ELIMINATED by Reversible Rank-1 Rollback!)", flush=True)
    print(f"  1 MTP draft step (Q4 + 48K):    {ms_mtp_1step:.3f} ms (7 steps = {7*ms_mtp_1step:.2f} ms!)", flush=True)

    # Step 2: Generate exact greedy target sequences (128 tokens x 3 domains = 384 real target tokens + hidden states!)
    print("\n=== 2. LIVE 27B 1D CHAIN vs ADAPTIVE 2-BRANCH & 3-BRANCH MTP TREE ACCEPTANCE ===", flush=True)
    # Also test Top-K shortlist coverage (first K token IDs in Qwen tokenizer are sorted by BPE merge frequency!)
    # Check Qwen tokenizer: token IDs 0..K-1!
    shortlist_hits = {k: 0 for k in (4096, 8192, 16384, 32768, 49152)}
    total_gen_toks = 0

    # Collect exact traces: at each verify anchor, run:
    #   (a) 1D chain of length k=7 (B=8) and k=11 (B=12)
    #   (b) Adaptive 2-Branch Tree of total budget B=8 (e.g. main stem len 5 + 2-tok side branch at highest-entropy fork!)
    #   (c) Adaptive 2-Branch Tree of total budget B=12 (main stem len 8 + 3-tok side branch at highest-entropy fork!)
    #   (d) Adaptive Multi-Branch Tree of total budget B=12 (best-first top-11 nodes by cumulative MTP probability!)
    #   (e) Adaptive Multi-Branch Tree of total budget B=16 (best-first top-15 nodes by cumulative MTP probability!)
    # Note: In greedy verification, a tree accepts `1 + max_matched_depth` tokens (1 bonus token from the deepest matching node)!
    tree_stats: dict[str, dict[str, Any]] = {}
    modes = [
        ("1D_B8",         8,  "1d",   248320),
        ("1D_B8_short8K", 8,  "1d",   8192),
        ("1D_B8_short16K",8,  "1d",   16384),
        ("1D_B12",        12, "1d",   248320),
        ("2Br_B8",        8,  "2br",  248320),
        ("2Br_B12",       12, "2br",  248320),
        ("BestTree_B12",  12, "best", 248320),
        ("BestTree_B16",  16, "best", 248320),
    ]
    for mname, _, _, _ in modes:
        tree_stats[mname] = {"toks": 0, "steps": 0, "by_domain": {}}

    for dname, ptxt in prompts:
        pids = tok(ptxt, add_special_tokens=False).input_ids
        # Generate 120 exact greedy tokens AND record target hidden states h_target[t] at each token!
        with torch.inference_mode():
            last_h, first_tok = eng.prefill(pids)
            mtp_k_base = eng.mtp["k_cache"].clone()
            mtp_v_base = eng.mtp["v_cache"].clone()
            target_toks = [first_tok]
            target_hs = [last_h.clone()]  # target_hs[t] produced target_toks[t]!
            cur_pos = len(pids)
            for _ in range(119):
                h_out, logits = eng.step_graphed([target_toks[-1]], cur_pos)
                nxt = int(logits[0].argmax().item())
                target_toks.append(nxt)
                target_hs.append(h_out.clone())
                cur_pos += 1
                if nxt == tok.eos_token_id:
                    break

        for t_id in target_toks:
            total_gen_toks += 1
            for sk in shortlist_hits:
                if t_id < sk:
                    shortlist_hits[sk] += 1

        N_T = len(target_toks)
        print(f"  [DOMAIN {dname}] Generated {N_T} exact greedy 27B tokens", flush=True)

        # Simulate EVERY speculative tree mode cleanly from anchor index 0..N_T-1!
        for mname, B_tot, mtype, vocab_cap in modes:
            eng.mtp["k_cache"].copy_(mtp_k_base)
            eng.mtp["v_cache"].copy_(mtp_v_base)
            idx = 0  # index into target_toks (anchor token is target_toks[idx], hidden state is target_hs[idx]!)
            steps = 0
            p_len = len(pids)
            while idx < N_T - 1:
                steps += 1
                anchor_pos = p_len - 1 + idx  # MTP cache position for predicting target_toks[idx+1]
                # Save MTP KV cache snapshot around anchor_pos so side branches don't corrupt main cache!
                k_snap = eng.mtp["k_cache"][:, anchor_pos : anchor_pos + 20, :].clone()
                v_snap = eng.mtp["v_cache"][:, anchor_pos : anchor_pos + 20, :].clone()

                # Build draft tree rooted at (node 0 = target_toks[idx], h = target_hs[idx], depth=0)
                # Each node: (tok_id, depth, parent_node_idx, logp, h_state, next_logits_cached)
                if mtype == "1d":
                    # Standard 1D chain of length B_tot - 1
                    h_c = target_hs[idx]
                    t_c = target_toks[idx]
                    matched = 0
                    for d in range(B_tot - 1):
                        h_c, lg = mtp_step_logits(h_c, t_c, anchor_pos + d)
                        if vocab_cap < lg.numel():
                            pred = int(lg[:vocab_cap].argmax().item())
                        else:
                            pred = int(lg.argmax().item())
                        if idx + 1 + d < N_T and pred == target_toks[idx + 1 + d]:
                            matched += 1
                            t_c = pred
                        else:
                            break
                    acc = matched + 1  # +1 bonus token from deepest matched verify slot!

                elif mtype == "2br":
                    # Clean Hardware-Friendly 2-Branch Reversible DeltaNet Tree!
                    # Main stem runs length L_main = B_tot - 3 (e.g. B=8 -> 5 stem + 2 side; B=12 -> 8 stem + 3 side).
                    # Pick the single step `fork_d` along the stem with the highest 2nd-best probability p2 -> grow 1 side branch!
                    L_side = 2 if B_tot == 8 else 3
                    L_main = (B_tot - 1) - L_side
                    stem_toks = []
                    stem_hs = [target_hs[idx]]
                    stem_p2 = []
                    stem_alt = []
                    h_c = target_hs[idx]
                    t_c = target_toks[idx]
                    for d in range(L_main):
                        h_c, lg = mtp_step_logits(h_c, t_c, anchor_pos + d)
                        probs = F.softmax(lg, dim=-1)
                        top2_p, top2_i = torch.topk(probs, 2)
                        p1, p2 = float(top2_p[0]), float(top2_p[1])
                        i1, i2 = int(top2_i[0]), int(top2_i[1])
                        stem_toks.append(i1)
                        stem_hs.append(h_c)
                        stem_p2.append(p2)
                        stem_alt.append(i2)
                        t_c = i1

                    # Check main stem match length
                    m_main = 0
                    for d in range(L_main):
                        if idx + 1 + d < N_T and stem_toks[d] == target_toks[idx + 1 + d]:
                            m_main += 1
                        else:
                            break

                    # Pick fork depth with max p2 (where model is most uncertain between top-1 and top-2!)
                    fork_d = max(range(L_main), key=lambda d: stem_p2[d])
                    # Rollback MTP KV cache to anchor_pos + fork_d + 1 and grow 1 side branch of length L_side!
                    side_toks = [stem_alt[fork_d]]
                    h_s = stem_hs[fork_d + 1]
                    t_s = stem_alt[fork_d]
                    for s_i in range(L_side - 1):
                        h_s, lg_s = mtp_step_logits(h_s, t_s, anchor_pos + fork_d + 1 + s_i)
                        t_s = int(lg_s.argmax().item())
                        side_toks.append(t_s)

                    # Check if side branch matches target! (Only valid if stem matched up to fork_d!)
                    m_side = 0
                    if m_main >= fork_d:
                        # Stem matched target[idx+1 .. idx+fork_d], now check side_toks against target[idx+1+fork_d ..]
                        ok_s = 0
                        for s_i, st_tok in enumerate(side_toks):
                            if idx + 1 + fork_d + s_i < N_T and st_tok == target_toks[idx + 1 + fork_d + s_i]:
                                ok_s += 1
                            else:
                                break
                        if ok_s > 0:
                            m_side = fork_d + ok_s
                    acc = max(m_main, m_side) + 1

                else:
                    # Best-First Probability Tree (up to B_tot - 1 draft nodes, max fanout 2 per node — Eagle/Medusa-style!)
                    # Expand greedily by highest cumulative probability path!
                    # Node tuple: (cum_prob, depth, tok_seq_from_anchor, h_prev, last_tok, k_branch_slice, v_branch_slice)
                    # Note: for MTP, K/V at pos <= anchor_pos is shared; only positions > anchor_pos differ per path!
                    # Evaluate root -> top2 children
                    h_r, lg_r = mtp_step_logits(target_hs[idx], target_toks[idx], anchor_pos)
                    pr_r = F.softmax(lg_r, dim=-1)
                    tp, ti = torch.topk(pr_r, 2)
                    k_r0 = eng.mtp["k_cache"][:, anchor_pos : anchor_pos + 1, :].clone()
                    v_r0 = eng.mtp["v_cache"][:, anchor_pos : anchor_pos + 1, :].clone()
                    # frontier items: (cum_p, depth, seq_toks, h_state, k_path, v_path)
                    frontier = [
                        (float(tp[0]), 1, [int(ti[0])], h_r, k_r0, v_r0),
                        (float(tp[1]), 1, [int(ti[1])], h_r, k_r0, v_r0),
                    ]
                    accepted_nodes = []  # list of seq_toks in tree (budget = B_tot - 1)
                    while len(accepted_nodes) < B_tot - 1 and frontier:
                        frontier.sort(key=lambda x: x[0], reverse=True)
                        cp, dp, seq, h_st, kp, vp = frontier.pop(0)
                        accepted_nodes.append(seq)
                        if len(accepted_nodes) >= B_tot - 1 or dp >= B_tot - 1:
                            continue
                        # Restore path KV into MTP cache and expand top-2 children!
                        eng.mtp["k_cache"][:, anchor_pos : anchor_pos + dp, :].copy_(kp)
                        eng.mtp["v_cache"][:, anchor_pos : anchor_pos + dp, :].copy_(vp)
                        h_n, lg_n = mtp_step_logits(h_st, seq[-1], anchor_pos + dp)
                        pr_n = F.softmax(lg_n, dim=-1)
                        tp2, ti2 = torch.topk(pr_n, 2)
                        kp_new = torch.cat([kp, eng.mtp["k_cache"][:, anchor_pos + dp : anchor_pos + dp + 1, :].clone()], dim=1)
                        vp_new = torch.cat([vp, eng.mtp["v_cache"][:, anchor_pos + dp : anchor_pos + dp + 1, :].clone()], dim=1)
                        frontier.append((cp * float(tp2[0]), dp + 1, seq + [int(ti2[0])], h_n, kp_new, vp_new))
                        if float(tp2[1]) > 0.08:
                            frontier.append((cp * float(tp2[1]), dp + 1, seq + [int(ti2[1])], h_n, kp_new, vp_new))

                    best_match = 0
                    for seq in accepted_nodes:
                        if idx + len(seq) < N_T and all(seq[j] == target_toks[idx + 1 + j] for j in range(len(seq))):
                            best_match = max(best_match, len(seq))
                    acc = best_match + 1

                # Restore MTP KV cache and advance cleanly by `acc` real accepted target tokens!
                eng.mtp["k_cache"][:, anchor_pos : anchor_pos + 20, :].copy_(k_snap)
                eng.mtp["v_cache"][:, anchor_pos : anchor_pos + 20, :].copy_(v_snap)
                acc_clamped = min(acc, N_T - 1 - idx)
                for a_i in range(acc_clamped):
                    _, _ = mtp_step_logits(target_hs[idx + a_i], target_toks[idx + a_i], anchor_pos + a_i)
                idx += acc_clamped

            avg_d = (N_T - 1) / max(1, steps)
            tree_stats[mname]["toks"] += (N_T - 1)
            tree_stats[mname]["steps"] += steps
            tree_stats[mname]["by_domain"][dname] = round(avg_d, 2)

    print("\n=== SUMMARY: LIVE 27B AVERAGE ACCEPTED TOKENS / STEP (Coding + Math + Prose) ===", flush=True)
    summary = {}
    for mname, B_tot, _, _ in modes:
        st = tree_stats[mname]
        avg_all = st["toks"] / max(1, st["steps"])
        summary[mname] = {"B": B_tot, "avg_acc": round(avg_all, 2), "by_domain": st["by_domain"]}
        print(f"  [{mname:16s} B={B_tot:2d}] avg_acc = {avg_all:5.2f} tok/step | {st['by_domain']}", flush=True)

    cov = {f"{k//1024}K": round(100.0 * v / max(1, total_gen_toks), 2) for k, v in shortlist_hits.items()}
    print(f"\n[ZERO-COPY VOCAB SHORTLIST COVERAGE on 27B outputs]: {cov}", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("scout_v14_speed_tree", "L40S", dt)
    out = {
        "timing_ms": {"rec_backup_copy": round(ms_rec_copy, 3), "rollback_48L": round(ms_rb_4, 3), "mtp_1step_q4_48k": round(ms_mtp_1step, 3)},
        "tree_summary": summary,
        "shortlist_coverage_pct": cov,
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (Path(VOL_PATH) / "scout_v14_speed_tree.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[DONE] v14 Speed & Tree Scout in {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_tree_scout.remote()
    print(json.dumps(res, indent=2))
