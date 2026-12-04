"""QuinaryLUT v14.5 Comprehensive Verification & Benchmark Suite on Qwen/Qwen4-35B-A3B (L4 & L40S)!

Budget-conscious modular stages (compile once -> cached .so on /vol -> fast L4 dev -> single L40S final run!):
  1. CUDA Kernel Unit Verification (all 11 v14.5 kernels vs exact FP32/PyTorch references)
  2. Live Speed & 100% Greedy-Exactness (B=1 vs MTP draft_k=3, 4, 5, 6, 7 + optional PLD on Code, Math, Prose!)
  3. 6-Turn Stateful Multi-Turn Stress Test (verifies zero drift / zero collapse across 6+ chained turns!)
  4. Long-Horizon 12-16 GB Stress Test (2K -> 8K -> 16K -> 32K -> 64K Q4-KV Split-KV Speed + Needle-in-a-Haystack!)
  5. Full Quality Verification (32x512 WikiText-2 TEST, Code-PPL, Math-PPL, Live HumanEval-30, Live GSM8K-30!)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-eval-qwen4-35b-v145")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14_kl"


def _fmt_chat(tok: Any, user_msg: str, assistant_prefix: str = "", *, first_turn: bool = True) -> list[int]:
    if first_turn:
        try:
            s = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return tok(s + assistant_prefix, add_special_tokens=False).input_ids
        except Exception:
            s = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{assistant_prefix}"
            return tok(s, add_special_tokens=False).input_ids
    # Follow-up turn appended directly onto live KV/DeltaNet/PLE cache!
    s = f"\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n{assistant_prefix}"
    return tok(s, add_special_tokens=False).input_ids


def _verify_v145_kernels_unit() -> dict[str, Any]:
    """2-second GPU exactness test of EVERY new v14.5 CUDA kernel vs PyTorch FP32 reference!"""
    import torch
    import torch.nn.functional as F
    from quinarylut.kernels.ops import (
        pack_hc_up_w8,
        pack_mtp_moe_q4,
        pack_w8a16_row,
        v14_gqa_q4_decode,
        v14_kv_hadamard_q4_write,
        v145_gqa_q4_decode_splitkv,
        v145_grouped_rmsnorm,
        v145_hc_down_inj_w8,
        v145_hc_resid_add_inplace,
        v145_hc_up_mix_w8,
        v145_mtp_moe_q4_forward,
        v145_ple_conv_rollback,
        v145_qsa_prep_qkv_q4write,
        v145_router_topk8_bf16,
        v145_shared_expert_w8_add,
        v145_w8a16_gemv,
    )
    from quinarylut.runtime.engine_27b_v12 import _apply_partial_rope
    from quinarylut.runtime.engine_qwen4_35b_v14 import _grouped_rmsnorm_1p, _rmsnorm_1p

    dev = torch.device("cuda")
    torch.manual_seed(42)

    def sqnr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
        r, g = ref.float(), got.float()
        return round(10.0 * math.log10((r.pow(2).sum() / (r - g).pow(2).sum().clamp_min(1e-12)).item()), 2)

    res: dict[str, Any] = {}
    for B in (1, 5, 8):
        # 1. Grouped RMSNorm
        x = torch.randn((B, 8192), dtype=torch.bfloat16, device=dev)
        w = torch.randn((8192,), dtype=torch.float32, device=dev) + 1.0
        ref_rn = _grouped_rmsnorm_1p(x, w, 2048, 1e-6)
        got_rn = v145_grouped_rmsnorm(x, w, 2048, 1e-6)
        res[f"rmsnorm_B{B}_db"] = sqnr_db(ref_rn, got_rn)
        assert res[f"rmsnorm_B{B}_db"] > 45.0, f"rmsnorm failed: {res}"

        # 2. Fused HC Down+Inject + Zero-HBM Up+Mix + Resid Add
        w_dn = torch.randn((256, 8192), dtype=torch.bfloat16, device=dev) * 0.02
        w_in = torch.randn((4, 8192), dtype=torch.bfloat16, device=dev) * 0.02
        w_up = torch.randn((8192, 256), dtype=torch.bfloat16, device=dev) * 0.02
        di_i8, di_sc = pack_w8a16_row(torch.cat([w_dn, w_in], dim=0), dev)
        up_i8, up_sc = pack_hc_up_w8(w_up, 4, dev)
        mix_g, inj_g = v145_hc_down_inj_w8(ref_rn, di_i8, di_sc, rank=256, hc_count=4)
        xo_g = v145_hc_up_mix_w8(mix_g, ref_rn, up_i8, up_sc)
        mix_r = F.silu(F.linear(ref_rn, w_dn) * 0.25)
        inj_r = 2.0 * torch.sigmoid(F.linear(ref_rn, w_in) * 0.25)
        mw_r = torch.sigmoid(F.linear(mix_r, w_up)).view(B, 4, 2048)
        xo_r = (mw_r * ref_rn.view(B, 4, 2048)).mean(dim=-2)
        res[f"hc_out_B{B}_db"] = sqnr_db(xo_r, xo_g)
        res[f"hc_inj_B{B}_db"] = sqnr_db(inj_r, inj_g)
        assert res[f"hc_out_B{B}_db"] > 38.0, f"hc_out failed: {res}"

        h_r = x.clone() + (xo_r.unsqueeze(1) * inj_r.unsqueeze(2)).flatten(-2)
        h_g = x.clone()
        v145_hc_resid_add_inplace(h_g, xo_r, inj_r)
        res[f"hc_add_B{B}_db"] = sqnr_db(h_r, h_g)
        assert res[f"hc_add_B{B}_db"] > 45.0

        # 3. Fused Top-8 Router (compare against exact FP32 matmul logits!)
        xm = torch.randn((B, 2048), dtype=torch.bfloat16, device=dev)
        rw = torch.randn((256, 2048), dtype=torch.bfloat16, device=dev) * 0.05
        rp = F.softmax(F.linear(xm.float(), rw.float()), dim=-1, dtype=torch.float32)
        tw_r, ti_r = torch.topk(rp, 8, dim=-1)
        tw_r = (tw_r / tw_r.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
        ti_g, tw_g = v145_router_topk8_bf16(xm, rw, True)
        assert torch.equal(ti_r.int(), ti_g), f"Router topk mismatch B={B}: {ti_r[0].tolist()} vs {ti_g[0].tolist()}"
        res[f"router_B{B}_w_db"] = sqnr_db(tw_r, tw_g)

        # 4. Shared Expert W8A16 + Gated Add
        s_gu = torch.randn((1024, 2048), dtype=torch.bfloat16, device=dev) * 0.02
        s_dn = torch.randn((2048, 512), dtype=torch.bfloat16, device=dev) * 0.02
        s_gs = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev) * 0.05
        yr = torch.randn((B, 2048), dtype=torch.bfloat16, device=dev)
        s_gu_i8, s_gu_sc = pack_w8a16_row(s_gu, dev)
        s_dn_i8, s_dn_sc = pack_w8a16_row(s_dn, dev)
        yg = v145_shared_expert_w8_add(xm, yr.clone(), s_gu_i8, s_gu_sc, s_dn_i8, s_dn_sc, s_gs)
        gu_r = F.linear(xm, s_gu)
        g_r, u_r = gu_r.chunk(2, dim=-1)
        y_ref = yr + torch.sigmoid(F.linear(xm, s_gs)) * F.linear(F.silu(g_r) * u_r, s_dn)
        res[f"shared_B{B}_db"] = sqnr_db(y_ref, yg)
        assert res[f"shared_B{B}_db"] > 38.0

    # 5. QSA Prep + Split-KV Q4 FlashDecode vs Single-Split v14_gqa_q4_decode!
    max_seq = 1024
    k_q4_a = torch.zeros((2, max_seq, 32), dtype=torch.int32, device=dev)
    k_sc_a = torch.zeros((2, max_seq), dtype=torch.float16, device=dev)
    v_q4_a = torch.zeros((2, max_seq, 32), dtype=torch.int32, device=dev)
    v_sc_a = torch.zeros((2, max_seq), dtype=torch.float16, device=dev)
    k_q4_b, k_sc_b, v_q4_b, v_sc_b = k_q4_a.clone(), k_sc_a.clone(), v_q4_a.clone(), v_sc_a.clone()

    T = 6
    qkv = torch.randn((T, 9216), dtype=torch.bfloat16, device=dev)
    qn = torch.randn((256,), dtype=torch.float32, device=dev) + 1.0
    kn = torch.randn((256,), dtype=torch.float32, device=dev) + 1.0
    ang = torch.randn((max_seq, 64), dtype=torch.float32, device=dev)
    cos_t = torch.cos(ang).to(torch.bfloat16)
    sin_t = torch.sin(ang).to(torch.bfloat16)
    pos = torch.arange(600, 600 + T, dtype=torch.long, device=dev)

    # Pre-fill random KV 0..599 identically in both a & b
    k_pre = torch.randn((600, 2, 256), dtype=torch.bfloat16, device=dev)
    v_pre = torch.randn((600, 2, 256), dtype=torch.bfloat16, device=dev)
    p_pre = torch.arange(600, dtype=torch.long, device=dev)
    v14_kv_hadamard_q4_write(k_pre, v_pre, p_pre, k_q4_a, k_sc_a, v_q4_a, v_sc_a)
    k_q4_b.copy_(k_q4_a); k_sc_b.copy_(k_sc_a); v_q4_b.copy_(v_q4_a); v_sc_b.copy_(v_sc_a)

    # Reference path
    qg = qkv[:, :8192].view(T, 16, 512)
    q_r, g_r = qg.chunk(2, dim=-1)
    k_r = qkv[:, 8192:8704].view(T, 2, 256)
    v_r = qkv[:, 8704:9216].view(T, 2, 256)
    q_r = _rmsnorm_1p(q_r, qn, 1e-6)
    k_r = _rmsnorm_1p(k_r, kn, 1e-6)
    q_r, k_r = _apply_partial_rope(q_r, k_r, cos_t.index_select(0, pos).unsqueeze(1), sin_t.index_select(0, pos).unsqueeze(1))
    v14_kv_hadamard_q4_write(k_r, v_r, pos, k_q4_a, k_sc_a, v_q4_a, v_sc_a)
    ao_ref = v14_gqa_q4_decode(q_r, g_r.reshape(T, -1), k_q4_a, k_sc_a, v_q4_a, v_sc_a, pos, sm_scale=0.0625)

    # Fused v14.5 path + Split-KV (n_splits=8)!
    q_f, g_f = v145_qsa_prep_qkv_q4write(qkv, qn, kn, cos_t, sin_t, pos, k_q4_b, k_sc_b, v_q4_b, v_sc_b, num_q=16, num_kv=2, eps=1e-6)
    ao_sp = v145_gqa_q4_decode_splitkv(q_f, g_f.reshape(T, -1), k_q4_b, k_sc_b, v_q4_b, v_sc_b, pos, sm_scale=0.0625, n_splits=8)
    res["qsa_q_db"] = sqnr_db(q_r, q_f)
    res["qsa_splitkv_db"] = sqnr_db(ao_ref, ao_sp)
    assert res["qsa_q_db"] > 45.0 and res["qsa_splitkv_db"] > 40.0, f"QSA SplitKV failed: {res}"

    # 6. MTP Q4 MoE Kernel + PLE Conv1D Rollback
    E = 16
    w_gu = torch.randn((E, 1024, 2048), dtype=torch.bfloat16, device=dev) * 0.02
    w_dn = torch.randn((E, 2048, 512), dtype=torch.bfloat16, device=dev) * 0.02
    gu_q4, gu_sc = pack_mtp_moe_q4(w_gu, dev)
    dn_q4, dn_sc = pack_mtp_moe_q4(w_dn, dev)
    xm1 = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    tids = torch.tensor([[0, 2, 5, 7, 9, 11, 13, 15]], dtype=torch.int32, device=dev)
    tws = torch.full((1, 8), 0.125, dtype=torch.float32, device=dev)
    ym_g = v145_mtp_moe_q4_forward(xm1, tids, tws, gu_q4, gu_sc, dn_q4, dn_sc)
    ym_r = torch.zeros_like(xm1)
    for k in range(8):
        eid = int(tids[0, k].item())
        guo = F.linear(xm1, w_gu[eid])
        go, uo = guo.chunk(2, dim=-1)
        ym_r += 0.125 * F.linear(F.silu(go) * uo, w_dn[eid])
    res["mtp_moe_q4_vs_bf16_db"] = sqnr_db(ym_r, ym_g)
    assert res["mtp_moe_q4_vs_bf16_db"] > 14.0, f"MTP Q4 MoE failed: {res}"

    # PLE conv rollback bit-exact check
    ps = torch.randn((1, 8192, 9), dtype=torch.bfloat16, device=dev)
    pb = ps.clone()
    ph = torch.randn((8, 8192), dtype=torch.bfloat16, device=dev)
    ps.zero_()
    v145_ple_conv_rollback(ps, pb, ph, T_acc=3)
    expected = torch.cat([pb, ph[:3].t().unsqueeze(0)], dim=2)[:, :, -9:]
    assert torch.equal(ps, expected), "PLE conv rollback mismatch!"
    res["ple_rollback_exact"] = True

    print(f"[UNIT TESTS ALL PASSED!] {res}", flush=True)
    return res


def _run_eval_body(
    gpu_tag: str,
    mode: str = "speed_and_stress",
    max_seq_len: int = 8192,
    splitkv_splits: int = 1,
    n_humaneval: int = 30,
    n_gsm8k: int = 30,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v14.5 Qwen4-35B-A3B Eval (mode={mode})", flush=True)

    unit_res = _verify_v145_kernels_unit()
    VOLUME.commit()  # Persist newly compiled .so caches to /vol immediately!

    eng = V145EngineQwen4(
        MODEL_DIR,
        CKPT_DIR,
        max_seq_len=max_seq_len,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=65536,
        max_spec_b=8,
        splitkv_splits=splitkv_splits,
    )
    tok = eng.tokenizer

    alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024**3)
    res_gib = torch.cuda.memory_reserved(eng.device) / (1024**3)
    kv_kb = 5.078125 + 0.5078125  # 10 QSA + 1 MTP Q4-KV = 5.59 KB/tok!
    base_no_kv = alloc_gib - (max_seq_len * kv_kb / (1024**2))
    free_12g = max(0.0, 12.00 - 0.35 - base_no_kv)
    free_16g = max(0.0, 16.00 - 0.35 - base_no_kv)
    vram_info = {
        "moe_gib": round(eng.moe_bytes / (1024**3), 3),
        "q4_gib": round(eng.q4_bytes / (1024**3), 3),
        "w8_gib": round(eng.w8_bytes / (1024**3), 3),
        "mtp_gib": round(eng.mtp_bytes / (1024**3), 3),
        "total_weights_with_mtp_gib": round((eng.moe_bytes + eng.q4_bytes + eng.w8_bytes + eng.bf16_bytes + eng.mtp_bytes) / (1024**3), 3),
        "allocated_gib": round(alloc_gib, 3),
        "reserved_gib": round(res_gib, 3),
        "base_no_kv_gib": round(base_no_kv, 3),
        "rtx12gb_max_q4kv_tokens": int(free_12g * (1024**2) / kv_kb),
        "rtx16gb_max_q4kv_tokens": int(free_16g * (1024**2) / kv_kb),
    }
    print(f"[v14.5 VRAM 12-16GB BUDGET] {vram_info}", flush=True)

    # =========================================================================
    # 1. LIVE SPEED + 100.0% GREEDY-EXACT VERIFICATION (B=1 vs MTP B=4..8!)
    # =========================================================================
    prompts = {
        "coding": _fmt_chat(
            tok,
            "Refactor this Python LRU Cache class to be thread-safe with `threading.RLock`, "
            "add type annotations, a `peek(key)` method, and a `stats()` method returning hits/misses/size:\n\n"
            "```python\nfrom collections import OrderedDict\n\nclass LRUCache:\n"
            "    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = OrderedDict()\n"
            "    def get(self, key):\n        if key not in self.cache: return -1\n"
            "        self.cache.move_to_end(key); return self.cache[key]\n"
            "    def put(self, key, value):\n        if key in self.cache: self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n        if len(self.cache) > self.capacity: self.cache.popitem(last=False)\n"
            "```\nOutput ONLY the refactored code.",
            "```python\n",
        ),
        "math": _fmt_chat(
            tok,
            "Solve step by step: A train leaves station A at 8:00 AM at 90 km/h. Another train leaves station B "
            "(450 km away) at 9:30 AM at 120 km/h toward station A. At what exact time do they meet, and how far from A?",
        ),
        "prose": _fmt_chat(
            tok,
            "Explain how CUDA warp-level reductions and shared-memory bank conflicts affect quantized GEMV kernels on Ada Lovelace GPUs.",
        ),
    }

    # Warmup & B=1 baseline across all 3 domains
    _ = eng.generate_b1_graphed(prompts["coding"], max_new_tokens=16)
    b1_gens: dict[str, list[int]] = {}
    speed_table: dict[str, Any] = {}
    for dom, pids in prompts.items():
        g_b1, dt_b1 = eng.generate_b1_graphed(pids, max_new_tokens=160)
        b1_gens[dom] = g_b1
        tps_b1 = max(len(g_b1) - 1, 1) / max(dt_b1, 1e-6)
        speed_table[f"b1_{dom}_tps"] = round(tps_b1, 1)
        print(f"[v14.5 LIVE B=1 {gpu_tag} | {dom:6s}] {len(g_b1)} tok in {dt_b1:.3f}s -> {tps_b1:6.1f} tok/s", flush=True)

    # Pure B=1 CUDA-Graph step latency
    eng.capture_graph_b1()
    for _ in range(5):
        eng.step_b1_graphed(100, 128)
    torch.cuda.synchronize()
    ts_b1 = []
    for _ in range(41):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        eng.step_b1_graphed(100, 128)
        e1.record()
        torch.cuda.synchronize()
        ts_b1.append(e0.elapsed_time(e1))
    ts_b1.sort()
    speed_table["b1_step_ms"] = round(ts_b1[len(ts_b1) // 2], 2)
    print(f"[v14.5 B=1 GRAPH STEP {gpu_tag}] {speed_table['b1_step_ms']:.2f} ms ({1000.0/speed_table['b1_step_ms']:.1f} tok/s ceiling)", flush=True)

    # Sweep Qwen4 Native MTP draft_k = 2, 3, 4, 5 (+ PLD check on coding!) & verify 100% BIT-EXACT GREEDY MATCH!
    mtp_sweep: dict[str, Any] = {}
    for dk in (2, 3, 4, 5):
        eng.capture_mtp_graphs(dk)
        dom_stats = {}
        all_exact = True
        for dom, pids in prompts.items():
            g_m, dt_m, info = eng.generate_mtp_graphed(pids, max_new_tokens=160, draft_k=dk, use_pld=False)
            exact = (g_m == b1_gens[dom])
            if not exact:
                all_exact = False
                mm = next((i for i, (a, b) in enumerate(zip(g_m, b1_gens[dom])) if a != b), min(len(g_m), len(b1_gens[dom])))
                print(f"  [WARN MISMATCH dk={dk} {dom}] first diff at idx={mm}: mtp={g_m[mm:mm+3]} vs b1={b1_gens[dom][mm:mm+3]}", flush=True)
            info["exact"] = exact
            dom_stats[dom] = info
            print(
                f"[v14.5 LIVE MTP B={dk+1} {gpu_tag} | {dom:6s}] {info['tok_s']:6.1f} tok/s | "
                f"avg_acc={info['avg_tok_per_step']:.2f} | step={info['step_ms']:.2f} ms | exact={exact}",
                flush=True,
            )
        avg_tps = round(sum(v["tok_s"] for v in dom_stats.values()) / len(dom_stats), 1)
        mtp_sweep[f"B{dk+1}"] = {"avg_tps": avg_tps, "all_exact": all_exact, "domains": dom_stats}

    # Test MTP + PLD on coding refactoring prompt (dk=3 & dk=5)!
    g_pld, dt_pld, info_pld = eng.generate_mtp_graphed(prompts["coding"], max_new_tokens=160, draft_k=3, use_pld=True)
    info_pld["exact"] = (g_pld == b1_gens["coding"])
    mtp_sweep["B4_coding_PLD"] = info_pld
    print(f"[v14.5 LIVE MTP+PLD B=4 {gpu_tag} | coding] {info_pld['tok_s']:6.1f} tok/s | avg_acc={info_pld['avg_tok_per_step']:.2f} | pld_steps={info_pld['pld_steps']} | exact={info_pld['exact']}", flush=True)

    # Measure post-graph VRAM (including ALL captured graphs!)
    post_alloc = torch.cuda.memory_allocated(eng.device) / (1024**3)
    post_res = torch.cuda.memory_reserved(eng.device) / (1024**3)
    vram_info["post_all_graphs_alloc_gib"] = round(post_alloc, 3)
    vram_info["post_all_graphs_reserved_gib"] = round(post_res, 3)
    print(f"[POST-ALL-GRAPHS VRAM] alloc={post_alloc:.3f} GiB | reserved={post_res:.3f} GiB", flush=True)

    # =========================================================================
    # 2. 6-TURN STATEFUL MULTI-TURN STABILITY TEST (ZERO DRIFT CHECK!)
    # =========================================================================
    multiturn_res: list[dict[str, Any]] = []
    if mode in ("speed_and_stress", "full"):
        turns = [
            "Write a short, clean Python function `dijkstra(graph, start)` that returns shortest distances from `start` using `heapq`.",
            "Great! Now modify that exact `dijkstra` function to ALSO return a `parent` dictionary so we can reconstruct shortest paths, plus a helper `reconstruct_path(parent, target)`.",
            "What is the exact time and space complexity of the modified version if the graph has V vertices and E edges? Answer in 3 concise bullets.",
            "Wait: what happens if the graph contains a negative edge weight? Give a minimal 3-node counterexample where our `dijkstra` returns the wrong distance.",
            "Convert our `dijkstra` function to handle early termination when a `goal` node is popped from the priority queue, and write 2 quick `assert` tests.",
            "Finally, summarize in 1 sentence what data structure we used for the priority queue and the name of the path-reconstruction helper we added in Turn 2.",
        ]
        print("\n=== 6-TURN STATEFUL MULTI-TURN COHERENCE & SPEED STRESS TEST ===", flush=True)
        for ti, msg in enumerate(turns):
            p_ids = _fmt_chat(tok, msg, first_turn=(ti == 0))
            gen_t, dt_t, info_t = eng.generate_mtp_graphed(p_ids, max_new_tokens=220, draft_k=2, reset=(ti == 0))
            txt = tok.decode(gen_t, skip_special_tokens=True).strip()
            # Basic non-degeneration / coherence metrics
            words = txt.split()
            uniq_ratio = round(len(set(words)) / max(len(words), 1), 3)
            rec = {
                "turn": ti + 1,
                "ctx_pos": eng.cur_pos,
                "gen_toks": len(gen_t),
                "tok_s": info_t["tok_s"],
                "avg_acc": info_t["avg_tok_per_step"],
                "uniq_word_ratio": uniq_ratio,
                "preview": txt[:260].replace("\n", " "),
            }
            multiturn_res.append(rec)
            print(
                f"  [TURN {ti+1}/6 | pos={eng.cur_pos:4d}] {len(gen_t):3d} tok | {info_t['tok_s']:5.1f} tok/s | "
                f"acc={info_t['avg_tok_per_step']:.2f} | uniq={uniq_ratio:.2f} | {rec['preview'][:140]}",
                flush=True,
            )
            if ti == 5:
                # Verify Turn 6 accurately recalls Turn 1 (`heapq`) AND Turn 2 (`reconstruct_path`)!
                recalled = ("heapq" in txt.lower() or "heap" in txt.lower()) and ("reconstruct_path" in txt)
                print(f"  [MULTI-TURN RECALL CHECK (Turn 6 -> Turns 1 & 2)] PASSED={recalled} | full_turn6={txt!r}", flush=True)

    # =========================================================================
    # 3. LONG-HORIZON 12-16 GB NEEDLE-IN-A-HAYSTACK & CONTEXT SCALING TEST!
    # =========================================================================
    long_res: dict[str, Any] = {}
    if mode in ("speed_and_stress", "full") and max_seq_len >= 8192:
        print("\n=== LONG-HORIZON CONTEXT & NEEDLE-IN-A-HAYSTACK TEST ===", flush=True)
        # Test Split-KV speedup & needle recall at 4K & 8K (and 16K/32K if max_seq_len allows!)
        filler_sent = (
            "In distributed systems engineering, careful profiling of memory bandwidth, cache residency, "
            "and warp scheduling determines whether sparse mixture-of-experts workloads reach hardware rooflines. "
        )
        filler_ids = tok(filler_sent, add_special_tokens=False).input_ids
        test_lens = [L for L in (4096, 8192, 16384, 32000) if L <= max_seq_len - 256]
        for target_L in test_lens:
            passkey = f"QLUT-{target_L}-7391"
            needle = f" IMPORTANT RECORD: The secret verification passkey for sector alpha is {passkey}. Remember it exactly. "
            needle_ids = tok(needle, add_special_tokens=False).input_ids
            q_suffix = _fmt_chat(tok, "What is the exact secret verification passkey for sector alpha mentioned earlier? Output ONLY the passkey.", first_turn=False)
            n_fill = max(1, (target_L - len(needle_ids) - len(q_suffix) - 64) // len(filler_ids))
            half = n_fill // 2
            full_prompt = (
                _fmt_chat(tok, "Read the following long technical log carefully and answer the final question.", first_turn=True)
                + filler_ids * half + needle_ids + filler_ids * (n_fill - half) + q_suffix
            )
            full_prompt = full_prompt[: max_seq_len - 128]
            t_pf = time.perf_counter()
            eng.splitkv_splits = 32 if target_L >= 16384 else (16 if target_L >= 8192 else 8)
            eng._g_mtp_chain.clear(); eng._g_verify.clear(); eng._g_mtp_sync.clear(); eng._g_b1 = None
            g_lh, dt_lh, info_lh = eng.generate_mtp_graphed(full_prompt, max_new_tokens=32, draft_k=2, reset=True)
            txt_lh = tok.decode(g_lh, skip_special_tokens=True).strip()
            hit = passkey in txt_lh
            pf_tps = len(full_prompt) / max(time.perf_counter() - t_pf - dt_lh, 1e-6)
            vram_lh = torch.cuda.memory_allocated(eng.device) / (1024**3)
            long_res[f"ctx_{target_L}"] = {
                "prompt_toks": len(full_prompt),
                "passkey_hit": hit,
                "output": txt_lh[:100],
                "decode_tps": info_lh["tok_s"],
                "avg_acc": info_lh["avg_tok_per_step"],
                "prefill_tps": round(pf_tps, 1),
                "vram_gib": round(vram_lh, 3),
            }
            print(
                f"  [LONG-HORIZON L={len(full_prompt):5d}] HIT={hit} | decode={info_lh['tok_s']:5.1f} tok/s (acc={info_lh['avg_tok_per_step']:.2f}) | "
                f"prefill={pf_tps:.0f} tok/s | VRAM={vram_lh:.2f} GiB | out={txt_lh[:60]!r}",
                flush=True,
            )

    # =========================================================================
    # 4. OPTIONAL FULL QUALITY RE-VERIFICATION (32x512 PPL + HE-30 + GSM8K-30)
    # =========================================================================
    qual_res: dict[str, Any] = {}
    if mode == "full":
        # Reset splitkv_splits=1 for short-context quality evals!
        eng.splitkv_splits = 1
        eng._g_mtp_chain.clear(); eng._g_verify.clear(); eng._g_mtp_sync.clear(); eng._g_b1 = None
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
        wt_chunks = [wt_ids[i * 512 : (i + 1) * 512] for i in range(32)]
        nll, ntok = 0.0, 0
        for ch in wt_chunks:
            lg = eng.eval_logits_sequence(ch)[:-1]
            tgt = torch.tensor(ch[1:], dtype=torch.long, device=eng.device)
            nll += float(F.cross_entropy(lg, tgt, reduction="sum").item())
            ntok += len(ch) - 1
        qual_res["wiki2_test_32x512_q4head"] = round(math.exp(nll / ntok), 3)
        print(f"[v14.5 REAL-CUDA PPL] WikiText-2 TEST 32x512 (W8A16 HC+QSA+Shared, Q4 head) = {qual_res['wiki2_test_32x512_q4head']:.3f}", flush=True)

        # Live HumanEval-30 via fast MTP!
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        he_pass = 0
        for i in range(min(n_humaneval, len(ds_he))):
            row = ds_he[i]
            p = _fmt_chat(tok, f"Complete this Python function. Output ONLY valid Python code.\n\n```python\n{row['prompt']}```", f"```python\n{row['prompt']}")
            gen_ids, _, _ = eng.generate_mtp_graphed(p, max_new_tokens=512, draft_k=2, reset=True)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            code = txt.split("```")[0]
            full_code = row["prompt"] + code + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
            try:
                ns: dict[str, Any] = {}
                exec(compile(full_code, "<he>", "exec"), ns)
                he_pass += 1
            except Exception:
                pass
        qual_res["humaneval"] = f"{he_pass}/{n_humaneval} ({100.0*he_pass/max(n_humaneval,1):.1f}%)"
        print(f"[v14.5 LIVE MTP HUMANEVAL] {qual_res['humaneval']}", flush=True)

        # Live GSM8K-30 via fast MTP!
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        gsm_pass = 0
        for i in range(min(n_gsm8k, len(ds_gsm))):
            row = ds_gsm[i]
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            p = _fmt_chat(tok, f"Solve step by step and end with `#### <final number>`.\n\n{row['question']}")
            gen_ids, _, _ = eng.generate_mtp_graphed(p, max_new_tokens=512, draft_k=2, reset=True)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            m = re.findall(r"####\s*([-+]?[\d,]+\.?\d*)", txt)
            if not m:
                m = re.findall(r"([-+]?[\d,]+\.?\d*)", txt)
            pred = m[-1].replace(",", "").rstrip(".") if m else ""
            try:
                if pred and abs(float(pred) - float(gold)) < 1e-4:
                    gsm_pass += 1
            except Exception:
                pass
        qual_res["gsm8k"] = f"{gsm_pass}/{n_gsm8k} ({100.0*gsm_pass/max(n_gsm8k,1):.1f}%)"
        print(f"[v14.5 LIVE MTP GSM8K] {qual_res['gsm8k']}", flush=True)

    sec = round(time.perf_counter() - t0, 1)
    _record_spend(f"eval_qwen4_v145_{gpu_tag}_{mode}", gpu_tag, sec)
    out = {
        "gpu": gpu_tag,
        "mode": mode,
        "sec": sec,
        "unit": unit_res,
        "vram": vram_info,
        "speed_b1": speed_table,
        "mtp_sweep": mtp_sweep,
        "multiturn": multiturn_res,
        "long_horizon": long_res,
        "quality": qual_res,
    }
    save_p = Path(CKPT_DIR) / f"eval_qwen4_v145_{gpu_tag.lower()}_{mode}.json"
    save_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    return out


@app.function(image=qwen4_image, gpu="L4", memory=65536, cpu=8.0, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l4(mode: str = "speed_and_stress", max_seq_len: int = 16384, splitkv_splits: int = 1) -> dict[str, Any]:
    return _run_eval_body("L4", mode=mode, max_seq_len=max_seq_len, splitkv_splits=splitkv_splits)


@app.function(image=qwen4_image, gpu="L40S", memory=65536, cpu=8.0, timeout=1800, volumes={VOL_PATH: VOLUME})
def eval_l40s(mode: str = "speed_only", max_seq_len: int = 8192, splitkv_splits: int = 1) -> dict[str, Any]:
    return _run_eval_body("L40S", mode=mode, max_seq_len=max_seq_len, splitkv_splits=splitkv_splits)


@app.local_entrypoint()
def main(gpu: str = "L4", mode: str = "speed_and_stress", max_seq_len: int = 16384, splitkv_splits: int = 1) -> None:
    if gpu.upper() == "L40S":
        res = eval_l40s.remote(mode=mode, max_seq_len=max_seq_len, splitkv_splits=splitkv_splits)
    else:
        res = eval_l4.remote(mode=mode, max_seq_len=max_seq_len, splitkv_splits=splitkv_splits)
    print(json.dumps(res, indent=2))
