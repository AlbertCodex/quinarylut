"""Exact microsecond CUDA-kernel & subsystem profiler for 57B Qwen4-35B-A3B v24-OMEGA on NVIDIA L40S (~45s, ~$0.03!)."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-profile-v24-omega-l40s")


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=4.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def profile_v24_omega(ckpt_name: str = "qwen4_35b_v24_omega") -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    print(f"[PROFILE] GPU={torch.cuda.get_device_name(0)} | ckpt={ckpt_name}", flush=True)
    eng = V145EngineQwen4(
        model_dir=Path(f"{VOL_PATH}/models/Qwen4-35B-A3B"),
        ckpt_dir=Path(f"{VOL_PATH}/{ckpt_name}"),
        max_seq_len=4096,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=16384,
        device="cuda",
    )
    eng.capture_graph_b1()
    eng.capture_mtp_graphs(draft_k=3)
    eng.reset_cache()

    tok_b1 = torch.full((1,), 100, dtype=torch.long, device="cuda")
    pos_b1 = torch.tensor([64], dtype=torch.long, device="cuda")
    ple_b1 = torch.zeros((1, eng.hidden_size), dtype=torch.bfloat16, device="cuda")

    tok_b4 = torch.full((4,), 100, dtype=torch.long, device="cuda")
    pos_b4 = torch.arange(64, 68, dtype=torch.long, device="cuda")
    ple_b4 = torch.zeros((4, eng.hidden_size), dtype=torch.bfloat16, device="cuda")

    def bench_fn(fn, iters=30):
        with torch.inference_mode():
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

    # 1. Whole CUDA Graph timings
    g_b1 = eng._g_b1["graph"]
    g_mtp3 = eng._g_mtp_chain[3]["graph"]
    g_ver4 = eng._g_verify[4]["graph"]
    g_sync3 = eng._g_mtp_sync[3]["graph"]

    t_b1_graph = bench_fn(lambda: g_b1.replay())
    t_mtp3_graph = bench_fn(lambda: g_mtp3.replay())
    t_ver4_graph = bench_fn(lambda: g_ver4.replay())
    t_sync3_graph = bench_fn(lambda: g_sync3.replay())
    print(f"\n[CUDA GRAPH TOTALS]", flush=True)
    print(f"  B=1 Full Graph      : {t_b1_graph:6.3f} ms ({1000.0/t_b1_graph:6.1f} tok/s)", flush=True)
    print(f"  MTP dk=3 Draft Graph: {t_mtp3_graph:6.3f} ms", flush=True)
    print(f"  Verify B=4 Graph    : {t_ver4_graph:6.3f} ms", flush=True)
    print(f"  MTP Sync n=3 Graph  : {t_sync3_graph:6.3f} ms", flush=True)
    print(f"  Sum(MTP3+Ver4+Sync3): {t_mtp3_graph + t_ver4_graph + t_sync3_graph:6.3f} ms", flush=True)

    # 2. Exact CUDA-kernel breakdown via torch.profiler (eager vs graphed) for B=1 and B=4!
    for label, tok_in, pos_in, ple_in, rec in [
        ("B=1 Forward + LM_Head", tok_b1, pos_b1, ple_b1, False),
        ("B=4 Verify + LM_Head", tok_b4, pos_b4, ple_b4, True),
    ]:
        with torch.inference_mode():
            for _ in range(2):
                h4 = eng._forward_chunk_h4(tok_in, pos_in, ple_in, record_trace=rec)
                _ = eng._lm_head_argmax(eng._final_mix(h4), shortlist=False)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
                h4 = eng._forward_chunk_h4(tok_in, pos_in, ple_in, record_trace=rec)
                _ = eng._lm_head_argmax(eng._final_mix(h4), shortlist=False)
                torch.cuda.synchronize()
        print(f"\n================ {label} (TOP 22 CUDA KERNELS BY SELF GPU TIME) ================", flush=True)
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22), flush=True)

        # Also count total CUDA kernel launches and total pure GPU kernel time!
        tot_calls = sum(e.count for e in prof.key_averages() if e.self_device_time_total > 0)
        tot_gpu_ms = sum(e.self_device_time_total for e in prof.key_averages()) / 1000.0
        print(f"  >>> TOTAL CUDA KERNEL LAUNCHES = {tot_calls} | PURE GPU KERNEL SUM = {tot_gpu_ms:.3f} ms <<<", flush=True)

    # 3. Also profile MTP dk=3 chain!
    with torch.inference_mode():
        h4_s = torch.zeros((1, eng.hc_hidden), dtype=torch.bfloat16, device="cuda")
        t_s = torch.full((1,), 100, dtype=torch.long, device="cuda")
        p_s = torch.arange(3, dtype=torch.long, device="cuda")
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof_m:
            hc, tc = h4_s, t_s
            for j in range(3):
                emb_c = eng._embed(tc)
                hm_o, tc_next = eng._mtp_forward_step(hc, tc, p_s[j : j + 1], kv_only=False, apply_lora=(j >= 1), pre_emb=emb_c)
                if j + 1 < 3:
                    hc = eng._eagle3_bridge_state(hm_o, hc, emb_c)
                    tc = tc_next
            torch.cuda.synchronize()
        print(f"\n================ MTP dk=3 DRAFT CHAIN (TOP 15 CUDA KERNELS) ================", flush=True)
        print(prof_m.key_averages().table(sort_by="self_cuda_time_total", row_limit=15), flush=True)
        tot_m_calls = sum(e.count for e in prof_m.key_averages() if e.self_device_time_total > 0)
        tot_m_ms = sum(e.self_device_time_total for e in prof_m.key_averages()) / 1000.0
        print(f"  >>> MTP dk=3 LAUNCHES = {tot_m_calls} | PURE GPU KERNEL SUM = {tot_m_ms:.3f} ms <<<", flush=True)

    # 4. LIVE END-TO-END 0-ULP BIT-EXACTNESS & SPEED TEST (same 3 prompts as Alibaba-Pro!)
    print(f"\n================ LIVE 0-ULP BIT-EXACT SPEED TEST (v31 SPLIT-K ZERO-DEP MoE) ================", flush=True)
    tok = eng.tokenizer
    prompts = [
        ("code_rbtree", "Write a clean, well-documented Python implementation of a Red-Black Tree with insert, search, and in-order traversal."),
        ("math_proof", "Prove carefully that for all positive integers n, 1^3 + 2^3 + ... + n^3 = (n(n+1)/2)^2, and apply it to compute the sum for n=20."),
        ("repo_edit", "Implement a thread-safe LRU cache in Python with O(1) get and put using a doubly linked list, dict, and RLock, including TTL expiration."),
    ]
    eng.capture_mtp_graphs(draft_k=5)
    b1_outs = {}
    b1_tps = []
    for name, txt in prompts:
        msgs = [{"role": "user", "content": txt}]
        p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])
        out_ids, dt_s = eng.generate_b1_graphed(p_ids, max_new_tokens=200, reset=True)
        b1_outs[name] = out_ids
        b1_tps.append(len(out_ids) / max(dt_s, 1e-6))
    print(f"  [LIVE B1_CUDA_Graph       ] avg = {sum(b1_tps)/len(b1_tps):6.1f} tok/s | per={[round(x,1) for x in b1_tps]}", flush=True)

    for mode_name, dk, use_pld, top_k in [
        ("EAGLE3_dk3_PLD", 3, True, 8),
        ("EAGLE3_dk5_PLD", 5, True, 8),
        ("Top6_EAGLE3_dk3_PLD", 3, True, 6),
    ]:
        eng.set_active_top_k(top_k)
        tps_l, acc_l, ms_l = [], [], []
        all_ex = True
        for name, txt in prompts:
            msgs = [{"role": "user", "content": txt}]
            p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if not isinstance(p_ids, list):
                p_ids = list(p_ids["input_ids"])
            out_ids, dt_s, st = eng.generate_mtp_graphed(p_ids, max_new_tokens=200, draft_k=dk, use_pld=use_pld, reset=True)
            if top_k == 8 and out_ids != b1_outs[name]:
                all_ex = False
            tps_l.append(float(st.get("tok_s", len(out_ids) / max(dt_s, 1e-6))))
            acc_l.append(float(st.get("avg_acc", st.get("avg_accepted", 1.0))))
            ms_l.append(float(st.get("ms_per_step", st.get("avg_step_ms", 0.0))))
        eng.set_active_top_k(8)
        ex_s = f" | exact={all_ex}" if top_k == 8 else " | Top-6 Turbo"
        print(
            f"  [LIVE {mode_name:<20s}] avg = {sum(tps_l)/len(tps_l):6.1f} tok/s (peak {max(tps_l):6.1f}) | "
            f"acc={sum(acc_l)/len(acc_l):.2f} | step={sum(ms_l)/len(ms_l):5.2f} ms{ex_s}",
            flush=True,
        )

    VOLUME.commit()
    print(f"\n[DONE in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"b1_ms": t_b1_graph, "mtp3_ms": t_mtp3_graph, "ver4_ms": t_ver4_graph, "sync3_ms": t_sync3_graph}


@app.local_entrypoint()
def main(ckpt_name: str = "qwen4_35b_v24_omega"):
    res = profile_v24_omega.remote(ckpt_name=ckpt_name)
    print(res)
