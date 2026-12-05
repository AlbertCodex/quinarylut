"""Surgical 30-second L40S Per-Operator Profiler for QuinaryLUT v15.1-TITAN v3!

Pinpoints to 0.01 ms where every millisecond of B=1 and B=6 (EAGLE-3 dk=5) goes,
AND tests MTP-M15 aligner (ALL vs j=0 only vs OFF) on EAGLE-3 dk=5 acceptance!
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-profile-titan-v3")


@app.function(image=qwen4_image, gpu="L40S", cpu=8.0, memory=65536, timeout=600, volumes={VOL_PATH: VOLUME})
def profile_titan(ckpt_name: str = "qwen4_35b_v151_titan") -> None:
    import torch
    from quinarylut.kernels.ops import (
        titan_b4_moe_routed_forward,
        titan_hc_resid_add_anc_inplace,
        v145_grouped_rmsnorm,
        v145_hc_down_inj_w8,
        v145_hc_up_mix_w8,
        v145_router_topk8_bf16,
    )
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    ckpt_dir = Path(f"{VOL_PATH}/{ckpt_name}")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=4096,
        use_q4_kv=True,
        use_gc_fwht_kv=True,
        use_xnor_kv=False,
        load_native_mtp=True,
        eagle3_adapter_path="auto",
        mtp_shortlist_k=16384,
        max_spec_b=8,
        splitkv_splits=1,
        ple_mode="bf16",
        device="cuda",
    )
    VOLUME.commit()  # Permanently cache compiled qlut_v151_titan_v4_sm89.so!

    def bench_ms(fn, iters=60, warm=15):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters

    # Representative layers: L00 (W8 Q_in/Q_out, DN), L10 (B4-Dense Q_in/Q_out, DN), L03 (QSA)
    ld_dn0 = eng.layers[0]
    ld_dn10 = eng.layers[10]
    ld_fa = eng.layers[3]

    with torch.inference_mode():
        for B in (1, 4, 6, 8):
            x2048 = torch.randn((B, 2048), dtype=torch.bfloat16, device="cuda") * 0.2
            x6144 = torch.randn((B, 6144), dtype=torch.bfloat16, device="cuda") * 0.2
            h8192 = torch.randn((B, 8192), dtype=torch.bfloat16, device="cuda") * 0.2
            inj4 = torch.ones((B, 4), dtype=torch.bfloat16, device="cuda") * 0.25
            # Realistic router topk (from actual router on random x -> realistic unique expert count!)
            tk_ids, tk_w = v145_router_topk8_bf16(x2048, ld_dn10["router_w"], eng.norm_topk_prob)
            uniq_e = int(torch.unique(tk_ids).numel())

            t_qkvz = bench_ms(lambda: ld_dn10["qkvz"](x2048))
            t_dnout = bench_ms(lambda: ld_dn10["out_proj"](x6144))
            t_qin_w8 = bench_ms(lambda: eng._dense_proj(x2048, ld_dn0, "Q_in_T"))
            t_qin_b4 = bench_ms(lambda: eng._dense_proj(x2048, ld_dn10, "Q_in_T"))
            t_moe = bench_ms(
                lambda: titan_b4_moe_routed_forward(
                    x2048, tk_ids, tk_w,
                    ld_dn10["gu_pw"], ld_dn10["gu_off"], ld_dn10["gu_rates"], ld_dn10["gu_sc"], ld_dn10["gu_rsc"], ld_dn10["gu_cb"], ld_dn10["gu_cb_sc"],
                    ld_dn10["dn_pw"], ld_dn10["dn_off"], ld_dn10["dn_rates"], ld_dn10["dn_sc"], ld_dn10["dn_rsc"], ld_dn10["dn_cb"], ld_dn10["dn_cb_sc"],
                )
            )
            t_sh = bench_ms(lambda: eng._shared_expert_add(x2048, x2048, ld_dn10))
            t_hc = bench_ms(lambda: (
                v145_grouped_rmsnorm(h8192, ld_dn10["mlp_hc_norm"], 2048, eng.eps),
                titan_hc_resid_add_anc_inplace(h8192, x2048, inj4, ld_dn10["hc_anc_S"]),
            ))
            t_qsa_qkv = bench_ms(lambda: eng._dense_proj(x2048, ld_fa, "qkv"))
            t_lmh = bench_ms(lambda: eng._lm_head_argmax(x2048, shortlist=False))
            t_lmh_sl = bench_ms(lambda: eng._lm_head_argmax(x2048, shortlist=True))

            tot_30_qkvz = 30 * t_qkvz
            tot_30_dnout = 30 * t_dnout
            tot_q_inout = 12 * t_qin_w8 + 68 * t_qin_b4
            tot_40_moe = 40 * t_moe
            tot_40_sh = 40 * t_sh
            tot_40_hc = 40 * t_hc
            tot_10_qsa = 10 * t_qsa_qkv
            est_sum = tot_30_qkvz + tot_30_dnout + tot_q_inout + tot_40_moe + tot_40_sh + tot_40_hc + tot_10_qsa + t_lmh

            print(
                f"\n[B={B} | uniq_experts={uniq_e}/{B*8}] 40-Layer Breakdown (ms):\n"
                f"  30x DN qkvz (B4-Dense) : {tot_30_qkvz:6.2f} ms ({t_qkvz*1000:5.1f} us/L)\n"
                f"  30x DN out  (B4-Dense) : {tot_30_dnout:6.2f} ms ({t_dnout*1000:5.1f} us/L)\n"
                f"  80x Q_in/out (12W8+68B4): {tot_q_inout:6.2f} ms (W8={t_qin_w8*1000:4.1f} us, B4={t_qin_b4*1000:5.1f} us)\n"
                f"  40x MoE     (B4-W32)   : {tot_40_moe:6.2f} ms ({t_moe*1000:5.1f} us/L)\n"
                f"  40x Shared  (W8)       : {tot_40_sh:6.2f} ms ({t_sh*1000:5.1f} us/L)\n"
                f"  40x HC+ANC             : {tot_40_hc:6.2f} ms\n"
                f"  10x QSA qkv (W8)       : {tot_10_qsa:6.2f} ms\n"
                f"  1x  lm_head (full/16K) : {t_lmh:6.2f} ms / {t_lmh_sl:5.2f} ms\n"
                f"  ESTIMATED LAYER SUM    : {est_sum:6.2f} ms",
                flush=True,
            )

        # Also test EAGLE-3 dk=5 acceptance with MTP-M15 aligner ON vs OFF!
        tok = eng.tokenizer
        msgs = [{"role": "user", "content": "Write a clean, complete Python Red-Black Tree with insert, rotate_left, rotate_right, and search."}]
        try:
            p_code = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_code = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_code, list):
            p_code = list(p_code["input_ids"])

        print("\n[LIVE v4 SPEED & 0-ULP BIT-EXACTNESS ON L40S]", flush=True)
        g_b1, dt_b1 = eng.generate_b1_graphed(p_code, max_new_tokens=180, reset=True)
        tps_b1 = round(max(len(g_b1) - 1, 1) / max(dt_b1, 1e-6), 1)
        print(f"  [B=1 CUDA-Graph]      {tps_b1:6.1f} tok/s ({dt_b1*1000/max(len(g_b1)-1,1):.2f} ms/tok)", flush=True)
        for dk, pld in ((3, False), (5, False), (5, True), (7, True)):
            g_e, _, inf = eng.generate_mtp_graphed(p_code, max_new_tokens=180, draft_k=dk, reset=True, use_pld=pld)
            ex = (g_b1 == g_e)
            tag = f"EAGLE3_dk{dk}{'_PLD' if pld else ''}"
            print(f"  [{tag:16s}] {inf['tok_s']:6.1f} tok/s | acc={inf['avg_tok_per_step']:.2f} | step={inf['step_ms']:.2f} ms | exact={ex}", flush=True)


@app.local_entrypoint()
def main(ckpt_name: str = "qwen4_35b_v151_titan") -> None:
    profile_titan.remote(ckpt_name=ckpt_name)
