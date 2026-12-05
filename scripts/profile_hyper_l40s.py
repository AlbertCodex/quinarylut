"""Surgical 30-second L40S Per-Operator Profiler for QuinaryLUT v15.1-HYPER!

Pinpoints to 0.01 ms where every millisecond of B=1, B=4, B=6, B=9, B=13 goes (including DeltaNet recurrence,
40x 1-Cycle Direct-LDS MoE at Top-8 vs Top-6, Q_in_T / Q_out, Shared Expert, HC+ANC, QSA, lm_head, and 1x MTP step!).
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-profile-hyper-l40s")


@app.function(image=qwen4_image, gpu="L40S", cpu=8.0, memory=65536, timeout=600, volumes={VOL_PATH: VOLUME})
def profile_hyper(ckpt_name: str = "qwen4_35b_v151_hyper") -> None:
    import torch
    from quinarylut.kernels.ops import (
        hyper_hc_resid_add_anc_inplace,
        hyper_v4_moe_routed_forward,
        v145_grouped_rmsnorm,
        v145_hc_down_inj_w8,
        v145_hc_up_mix_w8,
        v145_router_topk8_bf16,
        v14_deltanet_step_trace,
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
        dflash_path=None,
        mtp_shortlist_k=16384,
        max_spec_b=16,
        splitkv_splits=1,
        ple_mode="bf16",
        device="cuda",
    )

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

    # Measure early (L02, ~2.0 BPW, 0% ZT), mid (L20, ~1.37 BPW, 5% ZT), late (L36, ~0.86 BPW, 30% ZT) + QSA (L03)
    ld0, ld20, ld36, ld_fa = eng.layers[2], eng.layers[20], eng.layers[36], eng.layers[3]

    with torch.inference_mode():
        for B in (1, 4, 6, 9, 13):
            x2048 = torch.randn((B, 2048), dtype=torch.bfloat16, device="cuda") * 0.2
            x6144 = torch.randn((B, 6144), dtype=torch.bfloat16, device="cuda") * 0.2
            h8192 = torch.randn((B, 8192), dtype=torch.bfloat16, device="cuda") * 0.2
            inj4 = torch.ones((B, 4), dtype=torch.bfloat16, device="cuda") * 0.25
            tk_ids, tk_w = v145_router_topk8_bf16(x2048, ld20["router_w"], eng.norm_topk_prob)
            tk6_ids = tk_ids[:, :6].contiguous()
            tk6_w = (tk_w[:, :6] / tk_w[:, :6].sum(dim=-1, keepdim=True)).contiguous()
            uniq8 = int(torch.unique(tk_ids).numel())
            uniq6 = int(torch.unique(tk6_ids).numel())

            t_qkvz = bench_ms(lambda: ld20["qkvz"](x2048))
            t_dnout = bench_ms(lambda: ld20["out_proj"](x6144))
            qkvz_out = ld20["qkvz"](x2048)
            ab_out = torch.randn((B, 2 * eng.dn_v_heads), dtype=torch.bfloat16, device="cuda") * 0.1
            t_dnrec = bench_ms(
                lambda: v14_deltanet_step_trace(
                    qkvz_out[:, :8192], qkvz_out[:, 8192:], ab_out[:, : eng.dn_v_heads], ab_out[:, eng.dn_v_heads :],
                    eng.conv_states[0], ld20["conv_w"], ld20["A_log"], ld20["dt_bias"],
                    eng.rec_states[0], ld20["gnorm_w"],
                    conv_backup_layer=eng.conv_backup[0] if B > 1 else None,
                    conv_hist_layer=eng.conv_hist[0] if B > 1 else None,
                    rb_k_layer=eng.rb_k[0] if B > 1 else None,
                    rb_delta_layer=eng.rb_delta[0] if B > 1 else None,
                    rb_decay_layer=eng.rb_decay[0] if B > 1 else None,
                    rb_fb_states=eng.rb_fb_states if B > 1 else None,
                    rb_fb_slot_layer=eng.rb_fb_slot[0] if B > 1 else None,
                    rb_fb_counter=eng.rb_fb_counter if B > 1 else None,
                    reset_fb_counter=(B > 1),
                    num_k_heads=eng.dn_k_heads, num_v_heads=eng.dn_v_heads,
                    eps=eng.eps, use_sigmoid_gate=True,
                )
            )
            t_qin = bench_ms(lambda: eng._dense_proj(x2048, ld0, "Q_in_T"))
            t_moe_early = bench_ms(lambda: hyper_v4_moe_routed_forward(
                x2048, tk_ids, tk_w,
                ld0["gu_pw"], ld0["gu_off"], ld0["gu_rates"], ld0["gu_sc"], ld0["gu_rsc"],
                ld0["dn_pw"], ld0["dn_off"], ld0["dn_rates"], ld0["dn_sc"], ld0["dn_rsc"],
                ld0["cb_i32"], ld0["cb_scale"],
            ))
            t_moe_mid = bench_ms(lambda: hyper_v4_moe_routed_forward(
                x2048, tk_ids, tk_w,
                ld20["gu_pw"], ld20["gu_off"], ld20["gu_rates"], ld20["gu_sc"], ld20["gu_rsc"],
                ld20["dn_pw"], ld20["dn_off"], ld20["dn_rates"], ld20["dn_sc"], ld20["dn_rsc"],
                ld20["cb_i32"], ld20["cb_scale"],
            ))
            t_moe_late = bench_ms(lambda: hyper_v4_moe_routed_forward(
                x2048, tk_ids, tk_w,
                ld36["gu_pw"], ld36["gu_off"], ld36["gu_rates"], ld36["gu_sc"], ld36["gu_rsc"],
                ld36["dn_pw"], ld36["dn_off"], ld36["dn_rates"], ld36["dn_sc"], ld36["dn_rsc"],
                ld36["cb_i32"], ld36["cb_scale"],
            ))
            t_moe_mid6 = bench_ms(lambda: hyper_v4_moe_routed_forward(
                x2048, tk6_ids, tk6_w,
                ld20["gu_pw"], ld20["gu_off"], ld20["gu_rates"], ld20["gu_sc"], ld20["gu_rsc"],
                ld20["dn_pw"], ld20["dn_off"], ld20["dn_rates"], ld20["dn_sc"], ld20["dn_rsc"],
                ld20["cb_i32"], ld20["cb_scale"],
            ))
            t_sh = bench_ms(lambda: eng._shared_expert_add(x2048, x2048, ld20))
            t_hc = bench_ms(lambda: (
                v145_grouped_rmsnorm(h8192, ld20["mlp_hc_norm"], 2048, eng.eps),
                v145_hc_down_inj_w8(h8192, ld20["mlp_hc_di_i8"], ld20["mlp_hc_di_sc"], rank=eng.hc_lowrank, hc_count=eng.hc_count),
                hyper_hc_resid_add_anc_inplace(h8192, x2048, inj4, ld20["hc_anc_S"]),
            ))
            t_qsa_qkv = bench_ms(lambda: eng._dense_proj(x2048, ld_fa, "qkv"))
            t_lmh = bench_ms(lambda: eng._lm_head_argmax(x2048, shortlist=False))
            t_lmh_sl = bench_ms(lambda: eng._lm_head_argmax(x2048, shortlist=True))

            # Full 40L forward inside CUDA graph (exact real total!)
            tok_v = torch.full((B,), 100, dtype=torch.long, device="cuda")
            pos_v = torch.arange(1, 1 + B, dtype=torch.long, device="cuda")
            ple_v = torch.zeros((B, 2048), dtype=torch.bfloat16, device="cuda")
            eng.reset_cache()
            for _ in range(3):
                _ = eng._lm_head_argmax(eng._final_mix(eng._forward_chunk_h4(tok_v, pos_v, ple_v, record_trace=(B > 1))), shortlist=False)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h4g = eng._forward_chunk_h4(tok_v, pos_v, ple_v, record_trace=(B > 1))
                _ = eng._lm_head_argmax(eng._final_mix(h4g), shortlist=False)
            t_full_graph = bench_ms(lambda: g.replay(), iters=40, warm=10)

            tot_moe8 = 15 * t_moe_early + 15 * t_moe_mid + 10 * t_moe_late
            tot_moe6 = tot_moe8 * (t_moe_mid6 / max(t_moe_mid, 1e-6))
            print(
                f"\n[B={B:2d} | uniq8={uniq8:3d} uniq6={uniq6:3d}] FULL GRAPH = {t_full_graph:6.2f} ms!\n"
                f"  40x MoE Top-8 (1-Cyc LDS): {tot_moe8:5.2f} ms (L02={t_moe_early*1000:4.0f}us, L20={t_moe_mid*1000:4.0f}us, L36={t_moe_late*1000:4.0f}us)\n"
                f"  40x MoE Top-6 (TURBO!)   : {tot_moe6:5.2f} ms (L20={t_moe_mid6*1000:4.0f}us)\n"
                f"  30x DN qkvz + out (Q4)   : {30*(t_qkvz+t_dnout):5.2f} ms (qkvz={t_qkvz*1000:4.0f}us, out={t_dnout*1000:4.0f}us)\n"
                f"  30x DN Recurrence+Conv   : {30*t_dnrec:5.2f} ms ({t_dnrec*1000:4.0f}us/L)\n"
                f"  55x Q_in(40)+Q_out(15) W8: {55*t_qin:5.2f} ms ({t_qin*1000:4.1f}us/op)\n"
                f"  40x Shared Expert (W8)   : {40*t_sh:5.2f} ms ({t_sh*1000:4.1f}us/L)\n"
                f"  80x HC + 40x ANC         : {80*t_hc:5.2f} ms\n"
                f"  10x QSA qkv (W8)         : {10*t_qsa_qkv:5.2f} ms\n"
                f"  1x  lm_head (full / 16K) : {t_lmh:5.2f} ms / {t_lmh_sl:4.2f} ms",
                flush=True,
            )

        # Also measure 1 native MTP step time!
        h4_m = torch.zeros((1, eng.hc_hidden), dtype=torch.bfloat16, device="cuda")
        t_m = torch.full((1,), 100, dtype=torch.long, device="cuda")
        p_m = torch.zeros((1,), dtype=torch.long, device="cuda")
        t_mtp1 = bench_ms(lambda: eng._mtp_forward_step(h4_m, t_m, p_m, kv_only=False, apply_lora=True))
        print(f"\n[1x NATIVE MTP STEP (2-BPW LDS + 16K shortlist)] = {t_mtp1:.3f} ms (5 steps = {5*t_mtp1:.2f} ms!)", flush=True)


@app.local_entrypoint()
def main() -> None:
    profile_hyper.remote()
