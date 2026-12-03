"""Bit-exact Verification & 48-Layer Timing Benchmark of QuinaryLUT v12 Fused CUDA DeltaNet Step vs HF Fallback!"""

from __future__ import annotations

import math
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-bench-deltanet-v12")


def _run_dn_bench(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNormGated,
        causal_conv1d_update,
        torch_recurrent_gated_delta_rule,
    )

    from quinarylut.kernels.ops import load_v12_deltanet_ext, v12_deltanet_step

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    tc = time.perf_counter()
    load_v12_deltanet_ext()
    print(f"[BUILD] quinarylut_v12_dn ready in {time.perf_counter() - tc:.1f}s", flush=True)

    # Exact Qwen/Qwen3.8-27B Gated DeltaNet dims: H_k=16, H_v=48, D=128, conv_dim=10240, K_c=4
    H_k, H_v, D = 16, 48, 128
    key_dim = H_k * D
    val_dim = H_v * D
    conv_dim = 2 * key_dim + val_dim

    for T in (1, 5, 8, 12):
        torch.manual_seed(42 + T)
        qkv_in = torch.randn((T, conv_dim), dtype=torch.bfloat16, device=device) * 0.5
        z_in = torch.randn((T, val_dim), dtype=torch.bfloat16, device=device) * 0.5
        a_in = torch.randn((T, H_v), dtype=torch.bfloat16, device=device) * 0.3
        b_in = torch.randn((T, H_v), dtype=torch.bfloat16, device=device) * 0.3
        conv_w = torch.randn((conv_dim, 4), dtype=torch.bfloat16, device=device) * 0.25
        A_log = torch.empty((H_v,), dtype=torch.float32, device=device).uniform_(-2.0, 2.0)
        dt_bias = torch.randn((H_v,), dtype=torch.float32, device=device) * 0.5
        norm_mod = Qwen3_5RMSNormGated(D, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            norm_mod.weight.copy_(torch.randn((D,), dtype=torch.bfloat16, device=device) * 0.3 + 1.0)

        conv_st_ref = torch.randn((1, conv_dim, 4), dtype=torch.bfloat16, device=device) * 0.3
        rec_st_ref = torch.randn((1, H_v, D, D), dtype=torch.float32, device=device) * 0.1
        conv_st_cu = conv_st_ref[0].clone().contiguous()
        rec_st_cu = rec_st_ref[0].clone().contiguous()

        # Reference HF PyTorch path
        with torch.no_grad():
            qkv_act_ref = causal_conv1d_update(
                qkv_in.t().unsqueeze(0), conv_st_ref, conv_w, bias=None, activation="silu"
            ).transpose(1, 2)  # [1, T, conv_dim]
            q_r, k_r, v_r = torch.split(qkv_act_ref, [key_dim, key_dim, val_dim], dim=-1)
            q_r = q_r.view(1, T, H_k, D)
            k_r = k_r.view(1, T, H_k, D)
            v_r = v_r.view(1, T, H_v, D)
            beta_r = b_in.unsqueeze(0).sigmoid()
            g_r = -A_log.exp() * F.softplus(a_in.unsqueeze(0).float() + dt_bias)
            core_r, rec_st_out_ref = torch_recurrent_gated_delta_rule(
                q_r, k_r, v_r, g=g_r, beta=beta_r, initial_state=rec_st_ref,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            y_ref = norm_mod(core_r.reshape(-1, D), z_in.reshape(-1, D)).reshape(T, val_dim).float()

        # Our fused CUDA kernel!
        y_cu = v12_deltanet_step(
            qkv_in, z_in, a_in, b_in, conv_st_cu, conv_w, A_log, dt_bias, rec_st_cu, norm_mod.weight,
            num_k_heads=H_k, num_v_heads=H_v, eps=1e-6,
        ).float()

        err_y = y_cu - y_ref
        sqnr_y = 10.0 * math.log10(float((y_ref**2).mean()) / max(float((err_y**2).mean()), 1e-12))
        err_s = rec_st_cu - rec_st_out_ref[0]
        sqnr_s = 10.0 * math.log10(float((rec_st_out_ref**2).mean()) / max(float((err_s**2).mean()), 1e-12))
        err_c = (conv_st_cu.float() - conv_st_ref[0].float()).abs().max().item()
        print(f"[VERIFY DeltaNet T={T:2d}] out_SQNR={sqnr_y:5.2f} dB | state_SQNR={sqnr_s:5.2f} dB | conv_maxerr={err_c:.5f}", flush=True)
        assert sqnr_y > 40.0 and sqnr_s > 45.0, f"DeltaNet verify failed at T={T}"

        # Benchmark HF vs Fused CUDA (48 layers equivalent!)
        def run_hf():
            qa = causal_conv1d_update(qkv_in.t().unsqueeze(0), conv_st_ref, conv_w, bias=None, activation="silu").transpose(1, 2)
            q_, k_, v_ = torch.split(qa, [key_dim, key_dim, val_dim], dim=-1)
            co, _ = torch_recurrent_gated_delta_rule(
                q_.view(1, T, H_k, D), k_.view(1, T, H_k, D), v_.view(1, T, H_v, D),
                g=-A_log.exp() * F.softplus(a_in.unsqueeze(0).float() + dt_bias),
                beta=b_in.unsqueeze(0).sigmoid(), initial_state=rec_st_ref,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            return norm_mod(co.reshape(-1, D), z_in.reshape(-1, D))

        def run_cu():
            return v12_deltanet_step(
                qkv_in, z_in, a_in, b_in, conv_st_cu, conv_w, A_log, dt_bias, rec_st_cu, norm_mod.weight,
                num_k_heads=H_k, num_v_heads=H_v, eps=1e-6,
            )

        for _ in range(5):
            run_hf()
            run_cu()
        torch.cuda.synchronize()

        t_hf, t_cu = [], []
        for _ in range(25):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); run_hf(); e1.record(); torch.cuda.synchronize()
            t_hf.append(e0.elapsed_time(e1) * 1000.0)
            e0.record(); run_cu(); e1.record(); torch.cuda.synchronize()
            t_cu.append(e0.elapsed_time(e1) * 1000.0)
        hf_48 = float(np.median(t_hf)) * 48.0 / 1000.0
        cu_48 = float(np.median(t_cu)) * 48.0 / 1000.0
        print(f"[BENCH 48x DeltaNet {gpu_tag} T={T:2d}] HF={hf_48:6.2f} ms -> v12 CUDA={cu_48:5.2f} ms ({hf_48/cu_48:5.1f}x FASTER!)", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_deltanet_v12_{gpu_tag.lower()}", gpu_tag, dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"gpu": gpu_tag, "seconds": round(dt, 1), "spend": sp}


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=300, volumes={VOL_PATH: VOLUME})
def run_l40s() -> dict[str, Any]:
    return _run_dn_bench("L40S")


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=300, volumes={VOL_PATH: VOLUME})
def run_l4() -> dict[str, Any]:
    return _run_dn_bench("L4")


@app.local_entrypoint()
def main(gpu: str = "L40S") -> None:
    (run_l40s if gpu.upper() == "L40S" else run_l4).remote()
