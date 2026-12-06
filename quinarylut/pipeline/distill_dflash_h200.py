"""QuinaryLUT v15.1-HYPER Stage 4 — H200 On-Policy 2-Pass HyperDFlash Distillation!

Generates 100% ON-POLICY greedy trajectories from the exact deployed `V145EngineQwen4` (`v15.1-HYPER-KD`),
trains `HyperDFlashDrafter` (~26M params = 52 MiB BF16, 2-Pass Parallel Block Diffusion, K=1..12) in ~4 min on H200,
and immediately benchmarks real CUDA-Graphed `generate_dflash_graphed` tok/s & acceptance!
"""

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

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-distill-dflash-h200")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
DEFAULT_CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v151_hyper_kd"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=2.0,
    memory=49152,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def distill_dflash_h200(
    ckpt_dir: str = DEFAULT_CKPT_DIR,
    n_onpolicy_prompts: int = 160,
    gen_len: int = 192,
    n_steps: int = 2400,
    batch_size: int = 128,
    max_k: int = 12,
    ctx_win: int = 32,
    d_model: int = 768,
    lr: float = 8.0e-4,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    from quinarylut.runtime.dflash_drafter import HyperDFlashDrafter
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    ckpt_path = Path(ckpt_dir)
    model_path = Path(MODEL_DIR)
    gpu_name = torch.cuda.get_device_name(0)

    e3_dst = ckpt_path / "eagle3_mtp_v146.pt"
    e3_src = Path(f"{VOL_PATH}/qwen4_35b_v15_hf/eagle3_mtp_v146.pt")
    e3_arg = str(e3_dst) if e3_dst.exists() else (str(e3_src) if e3_src.exists() else "auto")

    print(
        f"[GPU] {gpu_name} | QuinaryLUT v24/v15.1 Stage-4 HyperDFlash Distillation "
        f"(ckpt={ckpt_path}, onpolicy={n_onpolicy_prompts}x{gen_len}, steps={n_steps}, max_k={max_k})",
        flush=True,
    )

    eng = V145EngineQwen4(
        model_dir=model_path,
        ckpt_dir=ckpt_path,
        max_seq_len=2048,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        use_xnor_kv=False,
        load_native_mtp=True,
        eagle3_adapter_path=e3_arg,
        dflash_path=None,
        mtp_shortlist_k=16384,
        max_spec_b=16,
        splitkv_splits=1,
        ple_mode="bf16",
        device="cuda",
    )
    tok = eng.tokenizer

    def fmt_chat_ids(prompt: str) -> list[int]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return ids if isinstance(ids, list) else list(ids["input_ids"])

    # Build inverse mapping from real vocab ID -> shortlist row index (0..16383, or -1 if outside Top-16K!)
    top_k_vocab = int(eng.lm_head.top_i8.shape[0])
    vperm = eng.vocab_perm.to(device=device, dtype=torch.long)  # [248320]
    vocab_to_short = torch.full((eng.vocab_size,), -1, dtype=torch.long, device=device)
    vocab_to_short[vperm[:top_k_vocab]] = torch.arange(top_k_vocab, dtype=torch.long, device=device)
    lmh_top_w = (eng.lm_head.top_i8.float() * eng.lm_head.top_sc.float().unsqueeze(-1)).to(torch.bfloat16).contiguous()
    print(f"[DFLASH LM_HEAD] Exact Top-{top_k_vocab} W8 shortlist matrix ready ({lmh_top_w.nbytes/1024**2:.1f} MiB)!", flush=True)

    # ---- 1. Build Diverse Prompt Suite (Code + Math + Prose/Reasoning, 0% WT2 TEST!) ----
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    prompts: list[str] = []
    n_code = n_onpolicy_prompts // 3
    n_math = n_onpolicy_prompts // 3
    n_prose = n_onpolicy_prompts - n_code - n_math

    for i in range(n_code):
        r = ds_mbpp[i % len(ds_mbpp)]
        prompts.append(f"Write a clean, optimal Python function to solve the following task.\nTask: {r['text']}\n\n```python\n")
    for i in range(n_math):
        r = ds_gsm[i % len(ds_gsm)]
        prompts.append(f"Solve step by step and give the final numerical answer.\nQuestion: {r['question']}\nSolution:\n")
    try:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        got_p = 0
        for row in ds_fw:
            txt = row.get("text", "").strip()
            if len(txt) < 300:
                continue
            words = txt.split()
            prompts.append(" ".join(words[:45]))
            got_p += 1
            if got_p >= n_prose:
                break
    except Exception:
        for i in range(n_prose):
            r = ds_mbpp[(n_code + i) % len(ds_mbpp)]
            prompts.append(f"Explain the algorithm and write Python code for: {r['text']}\n")

    # ---- 2. Generate 100% ON-POLICY Greedy Trajectories + Extract Exact h4 States! ----
    t_col = time.perf_counter()
    traj_h4: list[torch.Tensor] = []   # each [L, 8192] bf16 on CPU
    traj_tok: list[torch.Tensor] = []  # each [L] long on CPU
    traj_gen_start: list[int] = []     # start index of completion inside [0..L-1]

    @torch.inference_mode()
    def extract_h4_sequence(full_ids: list[int]) -> torch.Tensor:
        """Exact chunked B=16 forward collecting exact h4 [L, 8192] for every token in full_ids!"""
        eng.reset_cache()
        L = len(full_ids)
        h4_all = torch.empty((L, eng.hc_hidden), dtype=torch.bfloat16, device="cpu")
        for s0 in range(0, L, 16):
            s1 = min(L, s0 + 16)
            chunk = full_ids[s0:s1]
            t_ids = torch.tensor(chunk, dtype=torch.long, device=device)
            p_ids = torch.arange(s0, s1, dtype=torch.long, device=device)
            ple_c = eng.cpu_ple.step_batch_pinned(chunk).to(device, non_blocking=True) if eng.cpu_ple is not None else None
            h4_c = eng._forward_chunk_h4(t_ids, p_ids, ple_c, record_trace=False)
            h4_all[s0:s1].copy_(h4_c.cpu())
        return h4_all

    tot_onpolicy_toks = 0
    for pi, prm in enumerate(prompts):
        # 60% Qwen4 Chat-Templated (exact production / Alibaba-Pro distribution!) + 40% raw continuation!
        p_ids = (fmt_chat_ids(prm) if (pi % 5) < 3 else tok.encode(prm, add_special_tokens=False))[:180]
        if len(p_ids) < 8:
            continue
        gen_ids, _, info = eng.generate_mtp_graphed(p_ids, max_new_tokens=gen_len, draft_k=4, reset=True, use_pld=True)
        if len(gen_ids) < max_k + 8:
            continue
        full_ids = p_ids + gen_ids
        h4_seq = extract_h4_sequence(full_ids)
        traj_h4.append(h4_seq)
        traj_tok.append(torch.tensor(full_ids, dtype=torch.long))
        traj_gen_start.append(len(p_ids) - 1)  # index of last prompt token -> predicts gen_ids[0..K-1]!
        tot_onpolicy_toks += len(gen_ids)
        if (pi + 1) % 32 == 0 or pi == 0:
            print(
                f"  [COLLECT {pi+1:3d}/{len(prompts)}] on-policy toks={tot_onpolicy_toks:,} | "
                f"last gen={len(gen_ids)} tok @ {info['tok_s']:.1f} tok/s (acc={info['avg_tok_per_step']}) | "
                f"elapsed={time.perf_counter()-t_col:.1f}s",
                flush=True,
            )

    print(
        f"[ON-POLICY DATA READY in {time.perf_counter()-t_col:.1f}s] {len(traj_h4)} trajectories, "
        f"{tot_onpolicy_toks:,} exact greedy completion tokens!",
        flush=True,
    )

    # Split: 90% train trajectories, 10% held-out validation trajectories!
    n_tot_t = len(traj_h4)
    n_val_t = max(8, n_tot_t // 10)
    n_tr_t = n_tot_t - n_val_t

    # Build flat sample index tables (traj_idx, pos_t) where pos_t + max_k < len(seq)
    tr_samples: list[tuple[int, int]] = []
    for ti in range(n_tr_t):
        L = int(traj_tok[ti].shape[0])
        s0 = max(1, traj_gen_start[ti])
        for pos in range(s0, L - max_k):
            tr_samples.append((ti, pos))
    va_samples: list[tuple[int, int]] = []
    for ti in range(n_tr_t, n_tot_t):
        L = int(traj_tok[ti].shape[0])
        s0 = max(1, traj_gen_start[ti])
        for pos in range(s0, L - max_k):
            va_samples.append((ti, pos))
    print(f"[SAMPLES] Train windows = {len(tr_samples):,} | Held-out Val windows = {len(va_samples):,}", flush=True)

    # Keep all trajectory h4 & tok tensors on H200 GPU (only ~0.8 GiB on 141 GiB H200 -> 100x faster batch gather!)
    gpu_h4 = [t.to(device) for t in traj_h4]
    gpu_tok = [t.to(device) for t in traj_tok]
    del traj_h4, traj_tok

    # Pre-materialize GPU embedding table slice for fast batch lookup during training!
    emb_gpu = eng.embed_w.to(device=device, dtype=torch.bfloat16) if eng.embed_w.device.type != "cuda" else eng.embed_w
    # Release engine weights? Keep eng alive for final live CUDA-Graph benchmark at the end (H200 has 141 GiB!).

    def sample_batch(sample_list: list[tuple[int, int]], idxs: list[int]):
        B_ = len(idxs)
        h4_win = torch.zeros((B_, ctx_win, eng.hc_hidden), dtype=torch.bfloat16, device=device)
        tok_win = torch.zeros((B_, ctx_win), dtype=torch.long, device=device)
        ctx_mask = torch.full((B_, 1, 1, ctx_win), -1e4, dtype=torch.bfloat16, device=device)
        cur_h4 = torch.empty((B_, eng.hc_hidden), dtype=torch.bfloat16, device=device)
        cur_tok = torch.empty((B_,), dtype=torch.long, device=device)
        tgt_tok = torch.empty((B_, max_k), dtype=torch.long, device=device)
        for bi, si in enumerate(idxs):
            ti, pos = sample_list[si]
            # Context window ends at pos (inclusive): [pos - ctx_win + 1 .. pos]
            w_start = max(0, pos - ctx_win + 1)
            w_len = pos - w_start + 1
            h4_win[bi, ctx_win - w_len :] = gpu_h4[ti][w_start : pos + 1]
            tok_win[bi, ctx_win - w_len :] = gpu_tok[ti][w_start : pos + 1]
            ctx_mask[bi, 0, 0, ctx_win - w_len :] = 0.0
            cur_h4[bi] = gpu_h4[ti][pos]
            cur_tok[bi] = gpu_tok[ti][pos]
            tgt_tok[bi] = gpu_tok[ti][pos + 1 : pos + 1 + max_k]
        return h4_win, tok_win, ctx_mask, cur_h4, cur_tok, tgt_tok

    # ---- 3. Train 3-Layer L2-Resident (66 MiB < 96 MiB L40S L2!) Pos-Aware 2-Pass HyperDFlashDrafter! ----
    dflash = HyperDFlashDrafter(
        hc_hidden=eng.hc_hidden,
        hidden_size=eng.hidden_size,
        d_model=d_model,
        n_layers=3,
        n_heads=8,
        d_ff=d_model * 2,
        max_k=max_k,
        ctx_win=ctx_win,
    ).to(device=device, dtype=torch.float32)

    n_df_params = sum(p.numel() for p in dflash.parameters())
    print(f"[HYPER DFLASH MODEL] {n_df_params / 1e6:.2f}M params ({n_df_params * 2 / 1024**2:.1f} MiB BF16)", flush=True)

    opt = torch.optim.AdamW(dflash.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    pos_weights = torch.tensor([0.88 ** j for j in range(max_k)], dtype=torch.float32, device=device)
    pos_weights = pos_weights / pos_weights.sum()

    def eval_dflash_val() -> dict[str, Any]:
        dflash.eval()
        n_ev = min(1024, len(va_samples))
        step_ev = max(1, len(va_samples) // n_ev)
        ev_idxs = list(range(0, len(va_samples), step_ev))[:n_ev]
        p1_hits = torch.zeros((max_k,), dtype=torch.float32, device=device)
        p2_hits = torch.zeros((max_k,), dtype=torch.float32, device=device)
        p1_acc_sum = 0.0
        p2_acc_sum = 0.0
        tot = 0
        with torch.inference_mode():
            for b0 in range(0, len(ev_idxs), 128):
                sub = ev_idxs[b0 : b0 + 128]
                h4_w, tok_w, cmask, ch4, ctok, ttok = sample_batch(va_samples, sub)
                B_ = len(sub)
                emb_w = F.embedding(tok_w, emb_gpu)
                ctx_f = dflash.encode_ctx(h4_w.float(), emb_w.float())
                c_cur = ctx_f[:, -1, :]
                # Pass 1
                h1 = dflash.forward_slots(c_cur, ctx_f, max_k, shifted_draft_emb=None, ctx_mask=cmask.float())
                lg1 = F.linear(h1.to(torch.bfloat16), lmh_top_w)  # [B, K, 32768]
                pr1_short = lg1.argmax(dim=-1)
                pr1_tok = vperm[pr1_short]
                m1 = (pr1_tok == ttok)
                p1_hits += m1.float().sum(dim=0)
                # Expected accepted tokens per step (1 + longest prefix match)
                p1_pref = torch.cumprod(m1.long(), dim=-1).sum(dim=-1).float() + 1.0
                p1_acc_sum += float(p1_pref.sum().item())

                # Pass 2 (true inference self-conditioning using pr1_tok!)
                sh_tok = torch.cat([ctok.unsqueeze(1), pr1_tok[:, :-1]], dim=1)
                sh_emb = F.embedding(sh_tok, emb_gpu).float()
                h2 = dflash.forward_slots(c_cur, ctx_f, max_k, shifted_draft_emb=sh_emb, ctx_mask=cmask.float())
                lg2 = F.linear(h2.to(torch.bfloat16), lmh_top_w)
                pr2_tok = vperm[lg2.argmax(dim=-1)]
                m2 = (pr2_tok == ttok)
                p2_hits += m2.float().sum(dim=0)
                p2_pref = torch.cumprod(m2.long(), dim=-1).sum(dim=-1).float() + 1.0
                p2_acc_sum += float(p2_pref.sum().item())
                tot += B_
        dflash.train()
        return {
            "p1_acc_k12": round(p1_acc_sum / max(1, tot), 2),
            "p2_acc_k12": round(p2_acc_sum / max(1, tot), 2),
            "p1_top4_pct": [round(100.0 * float(p1_hits[j].item()) / max(1, tot), 1) for j in range(4)],
            "p2_top4_pct": [round(100.0 * float(p2_hits[j].item()) / max(1, tot), 1) for j in range(4)],
            "p2_j4_j7_pct": [round(100.0 * float(p2_hits[j].item()) / max(1, tot), 1) for j in range(4, min(8, max_k))],
        }

    t_tr = time.perf_counter()
    rng = torch.Generator().manual_seed(2026)
    warmup = max(50, n_steps // 15)
    dflash.train()

    for step in range(1, n_steps + 1):
        if step <= warmup:
            lr_m = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, n_steps - warmup))
            lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_m

        idxs = torch.randint(0, len(tr_samples), (batch_size,), generator=rng).tolist()
        h4_w, tok_w, cmask, ch4, ctok, ttok = sample_batch(tr_samples, idxs)
        tgt_short = vocab_to_short[ttok]  # [B, K], -1 if outside Top-32K

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb_w = F.embedding(tok_w, emb_gpu)
            ctx_f = dflash.encode_ctx(h4_w, emb_w)
            c_cur = ctx_f[:, -1, :]

            # Pass 1
            h1 = dflash.forward_slots(c_cur, ctx_f, max_k, shifted_draft_emb=None, ctx_mask=cmask)
            lg1 = F.linear(h1, lmh_top_w).float()
            loss1 = 0.0
            for j in range(max_k):
                loss1 = loss1 + pos_weights[j] * F.cross_entropy(lg1[:, j, :], tgt_short[:, j], ignore_index=-1)

            # Pass 2: 50% teacher-forced shifted targets + 50% Pass-1 argmax self-conditioning!
            with torch.no_grad():
                pr1_tok = vperm[lg1.argmax(dim=-1)]
                use_pred = (torch.rand((batch_size, 1), device=device) < 0.5)
                cond_prev = torch.where(use_pred, pr1_tok[:, :-1], ttok[:, :-1])
                sh_tok = torch.cat([ctok.unsqueeze(1), cond_prev], dim=1)
                sh_emb = F.embedding(sh_tok, emb_gpu)

            h2 = dflash.forward_slots(c_cur, ctx_f, max_k, shifted_draft_emb=sh_emb, ctx_mask=cmask)
            lg2 = F.linear(h2, lmh_top_w).float()
            loss2 = 0.0
            for j in range(max_k):
                loss2 = loss2 + pos_weights[j] * F.cross_entropy(lg2[:, j, :], tgt_short[:, j], ignore_index=-1)

            loss = 0.45 * loss1 + 0.55 * loss2

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dflash.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 400 == 0 or step == n_steps:
            ev = eval_dflash_val()
            print(
                f"[DFLASH STEP {step:4d}/{n_steps}] loss={float(loss.item()):.3f} (L1={float(loss1.item()):.3f}, L2={float(loss2.item()):.3f}) | "
                f"Val acc(K={max_k}): P1={ev['p1_acc_k12']:.2f} -> P2={ev['p2_acc_k12']:.2f} tok/step | "
                f"P2 j0..3={ev['p2_top4_pct']} j4..7={ev['p2_j4_j7_pct']} | {time.perf_counter()-t_tr:.1f}s",
                flush=True,
            )

    # Save checkpoint directly into ckpt_dir!
    out_file = ckpt_path / "dflash_v151_hyper.pt"
    val_final = eval_dflash_val()
    dflash.save_checkpoint(out_file, extra={"val_metrics": val_final, "n_steps": n_steps})
    VOLUME.commit()
    print(f"[SAVED] {out_file} ({out_file.stat().st_size / 1024**2:.1f} MiB)!", flush=True)

    # ---- 4. Live L40S CUDA-Graphed Speed Showdown on Exact Alibaba-Pro 3-Prompt Chat Suite (0-ULP Bit-Exact!) ----
    del gpu_h4, gpu_tok
    if eng.embed_w.device.type != "cuda":
        del emb_gpu
    torch.cuda.empty_cache()

    eng.dflash = dflash.to(device=device, dtype=torch.bfloat16).eval()
    speed_prompts = [
        ("code_rbtree", fmt_chat_ids("Write a clean, complete Python Red-Black Tree with insert, rotate_left, rotate_right, and search.")),
        ("math_proof", fmt_chat_ids("Prove step by step that the sum of cubes 1^3 + ... + n^3 equals (n(n+1)/2)^2, and give a Python verifier.")),
        ("repo_edit", fmt_chat_ids(
            "Refactor the following Python class to add thread-safe locking and LRU eviction, keeping the exact method names:\n"
            "```python\nclass Cache:\n    def __init__(self, cap=128):\n        self.cap = cap\n        self.store = {}\n"
            "    def get(self, key):\n        return self.store.get(key, None)\n"
            "    def put(self, key, val):\n        self.store[key] = val\n```\n"
        )),
    ]
    b1_refs: dict[str, list[int]] = {}
    b1_tps_l, b1_ms_l = [], []
    for pname, pids in speed_prompts:
        gb1, dtb1 = eng.generate_b1_graphed(pids, max_new_tokens=200, reset=True)
        b1_refs[pname] = gb1
        ng = max(len(gb1) - 1, 1)
        b1_tps_l.append(ng / max(dtb1, 1e-6))
        b1_ms_l.append(1000.0 * dtb1 / ng)
    b1_tps = round(sum(b1_tps_l) / len(b1_tps_l), 1)
    print(f"  [LIVE B1_CUDA_Graph          ] avg = {b1_tps:6.1f} tok/s | step={sum(b1_ms_l)/len(b1_ms_l):.2f} ms (exact reference)", flush=True)

    bench_res: dict[str, Any] = {
        "b1_graphed": {"avg_tok_s": b1_tps, "peak_tok_s": round(max(b1_tps_l), 1), "avg_acc": 1.0, "exact_vs_b1": True},
    }
    for label, fn in (
        ("eagle3_dk3_pld", lambda p: eng.generate_mtp_graphed(p, max_new_tokens=200, draft_k=3, reset=True, use_pld=True)),
        ("eagle3_dk4_pld", lambda p: eng.generate_mtp_graphed(p, max_new_tokens=200, draft_k=4, reset=True, use_pld=True)),
        ("eagle3_dk5_pld", lambda p: eng.generate_mtp_graphed(p, max_new_tokens=200, draft_k=5, reset=True, use_pld=True)),
        ("dflash_k4_2pass_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=4, refine=True, hybrid_mtp1=False, reset=True, use_pld=True)),
        ("dflash_k5_2pass_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=5, refine=True, hybrid_mtp1=False, reset=True, use_pld=True)),
        ("dflash_k7_2pass_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=7, refine=True, hybrid_mtp1=False, reset=True, use_pld=True)),
        ("hybrid_mtp1_dflash4_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=4, refine=True, hybrid_mtp1=True, reset=True, use_pld=True)),
        ("hybrid_mtp1_dflash5_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=5, refine=True, hybrid_mtp1=True, reset=True, use_pld=True)),
        ("hybrid_mtp1_dflash7_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=7, refine=True, hybrid_mtp1=True, reset=True, use_pld=True)),
        ("dflash_k11_2pass_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=11, refine=True, hybrid_mtp1=False, reset=True, use_pld=True)),
    ):
        tps_l, acc_l, ms_l = [], [], []
        all_ex = True
        per_p = {}
        for pname, pids in speed_prompts:
            go, _, inf = fn(pids)
            ex = (go == b1_refs[pname])
            all_ex = all_ex and ex
            tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
            per_p[pname] = inf["tok_s"]
        avg_tps = round(sum(tps_l) / len(tps_l), 1)
        pk_tps = round(max(tps_l), 1)
        avg_acc = round(sum(acc_l) / len(acc_l), 2)
        avg_ms = round(sum(ms_l) / len(ms_l), 2)
        bench_res[label] = {
            "avg_tok_s": avg_tps, "peak_tok_s": pk_tps, "avg_acc": avg_acc, "avg_step_ms": avg_ms,
            "exact_vs_b1": all_ex, "per_prompt_tok_s": per_p,
        }
        print(
            f"  [LIVE {label:24s}] avg = {avg_tps:6.1f} tok/s (peak {pk_tps:6.1f}) | acc = {avg_acc:.2f} tok/step | "
            f"step = {avg_ms:.2f} ms | exact_vs_b1={all_ex}",
            flush=True,
        )

    # Check exact parity vs B=1 across all modes (warn cleanly if DeltaNet 0.015f threshold ever drifted, rather than losing checkpoint!)
    mismatches = [k_b for k_b, v_b in bench_res.items() if not v_b["exact_vs_b1"]]
    if mismatches:
        print(f"[PARITY WARN] Modes differing from B=1: {mismatches} (check DeltaNet need_fb threshold!)", flush=True)
    else:
        print("[PARITY OK] ALL DFlash, Hybrid & MTP modes 100% BIT-EXACT GREEDY IDENTICAL to B=1!!", flush=True)

    # Also measure Top-6 MoE Turbo + HyperDFlash (reported strictly separately as non-bit-exact Turbo mode!)
    if eng.is_v151_hyper:
        eng.set_active_top_k(6)
        for t6_lbl, t6_fn in (
            ("top6_dflash_k5_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=5, refine=True, hybrid_mtp1=False, reset=True, use_pld=True)),
            ("top6_hybrid_mtp1_dflash5_pld", lambda p: eng.generate_dflash_graphed(p, max_new_tokens=200, draft_k=5, refine=True, hybrid_mtp1=True, reset=True, use_pld=True)),
        ):
            tps_l, acc_l, ms_l = [], [], []
            for pname, pids in speed_prompts:
                _, _, inf = t6_fn(pids)
                tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
            bench_res[t6_lbl] = {
                "avg_tok_s": round(sum(tps_l) / len(tps_l), 1), "peak_tok_s": round(max(tps_l), 1),
                "avg_acc": round(sum(acc_l) / len(acc_l), 2), "avg_step_ms": round(sum(ms_l) / len(ms_l), 2),
                "exact_vs_b1": False,
            }
            print(
                f"  [LIVE {t6_lbl:28s}] avg = {bench_res[t6_lbl]['avg_tok_s']:6.1f} tok/s (peak {bench_res[t6_lbl]['peak_tok_s']:6.1f}) | "
                f"acc = {bench_res[t6_lbl]['avg_acc']:.2f} tok/step | step = {bench_res[t6_lbl]['avg_step_ms']:.2f} ms (Top-6 Turbo)",
                flush=True,
            )
        eng.set_active_top_k(8)

    tot_sec = round(time.perf_counter() - t0, 1)
    _record_spend("distill_dflash_l40s", "L40S", tot_sec)
    res = {
        "gpu": gpu_name,
        "ckpt_dir": str(ckpt_path),
        "dflash_file": str(out_file),
        "val_metrics": val_final,
        "exact_all_vs_b1": (len(mismatches) == 0),
        "live_bench": {
            k: {"avg_tok_s": v["avg_tok_s"], "avg_acc": v["avg_acc"], "exact_vs_b1": v["exact_vs_b1"]}
            for k, v in bench_res.items()
        },
        "tot_sec": tot_sec,
    }
    (ckpt_path / "dflash_summary_v151_hyper.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    VOLUME.commit()
    return res


@app.local_entrypoint()
def main(
    ckpt_dir: str = DEFAULT_CKPT_DIR,
    n_onpolicy_prompts: int = 160,
    n_steps: int = 2400,
) -> None:
    res = distill_dflash_h200.remote(
        ckpt_dir=ckpt_dir,
        n_onpolicy_prompts=n_onpolicy_prompts,
        n_steps=n_steps,
    )
    print(json.dumps(res, indent=2))
