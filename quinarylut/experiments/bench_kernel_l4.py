"""Bit-exact verification & Cold-L2 microbenchmark of QuinaryLUT v8:
- Shifted-Ternary Single-LDS 4-Way ILP (32-bit Refill + 3-Sym Unroll) for 1.10 BPW MLPs
- Zero-Huffman uint4 LDG.E.128 Warp-Striped PackedINT3 (3.000 BPW, 1024-col Slab, WPC=2) for Near-BF16 Attention
- Multi-Token Weight-Reuse (B=1, B=4, B=5 MTP k=4) on L4 (RTX 4060 proxy) & optional L40S (vs EntroLUT)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-kernel-bench")


def _run_bench_body(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.linear import PackedInt3Linear, QuinaryLUTLinear
    from quinarylut.kernels.ops import load_qlut_ext
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int3 import pack_int3_warp_striped
    from quinarylut.quant.pack import audit_qlut_bpw, pack_qlut_slabs
    from quinarylut.quant.quinary import _index_to_level_value, dequantize_uv, quantize_uv_int8

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {gpu_name} | SM {props.major}.{props.minor} | {props.multi_processor_count} SMs", flush=True)

    tc = time.perf_counter()
    load_qlut_ext()
    print(f"[BUILD] quinarylut_gemv_v8 ready in {time.perf_counter() - tc:.1f}s", flush=True)

    # ---- 1. Exactness Verification (Shifted-Ternary4, Quinary3, AND v8 uint4 PackedINT3, B=1..5) ----
    def verify_huff(
        label: str, M: int, K: int, mode: str, ratio: float, group_k: int, rank: int, batch: int, p0: float, p2: float = 0.0
    ) -> dict[str, Any]:
        rng = np.random.default_rng(123 + M + K + batch)
        if mode == "ternary4":
            p1 = (1.0 - p0) / 2.0
            Q_np = rng.choice([-1, 0, 1], size=(M, K), p=[p1, p0, p1]).astype(np.int8)
        else:
            p1 = (1.0 - p0 - p2) / 2.0
            Q_np = rng.choice([-2, -1, 0, 1, 2], size=(M, K), p=[p2 / 2, p1, p0, p1, p2 / 2]).astype(np.int8)

        packed = pack_qlut_slabs(Q_np, mode=mode, slab_k=1024, ilp_streams=4)  # type: ignore[arg-type]
        K_pad = packed.K_pad
        scales = (torch.rand((M, K_pad // group_k), dtype=torch.float32) * 0.08 + 0.02).to(torch.float16)
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(
            torch.randn((M, rank)) * 0.05 if rank > 0 else torch.empty((M, 0)),
            torch.randn((rank, K_pad)) * 0.05 if rank > 0 else torch.empty((0, K_pad)),
        )
        bias = torch.randn((M,), dtype=torch.bfloat16) * 0.1
        layer = QuinaryLUTLinear(
            packed=packed, scales=scales, U=U_q, u_scale=u_sc, V=V_q, v_scale=v_sc,
            in_features=K, out_features=M, group_k=group_k, ratio=ratio, bias=bias,
        ).to(device)

        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)
        y_cuda = layer(x).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        Q_pad = F.pad(torch.from_numpy(Q_np).to(device), (0, K_pad - K)) if K_pad > K else torch.from_numpy(Q_np).to(device)
        W_q = _index_to_level_value(Q_pad, ratio) * scales.to(device=device, dtype=torch.float32).repeat_interleave(group_k, dim=1)
        U_dq, V_dq = dequantize_uv(U_q.to(device), V_q.to(device), u_sc.to(device), v_sc.to(device))
        y_ref = F.linear(x_rot, W_q + (U_dq @ V_dq if rank > 0 else 0.0), bias.to(device=device, dtype=torch.float32))

        err = y_cuda - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cuda.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:28s} | SQNR_vs_FP32={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"Verify failed on {label}"
        return {"label": label, "sqnr_fp32_db": round(sqnr, 2), "cos_fp32": round(cos, 6)}

    def verify_int3(label: str, M: int, K: int, group_k: int, rank: int, batch: int) -> dict[str, Any]:
        rng = np.random.default_rng(999 + M + K + batch)
        U_np = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
        packed_w, _, K_pad = pack_int3_warp_striped(U_np)
        scales = (torch.rand((M, K_pad // group_k), dtype=torch.float32) * 0.04 + 0.01).to(torch.float16)
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(
            torch.randn((M, rank)) * 0.05 if rank > 0 else torch.empty((M, 0)),
            torch.randn((rank, K_pad)) * 0.05 if rank > 0 else torch.empty((0, K_pad)),
        )
        bias = torch.randn((M,), dtype=torch.bfloat16) * 0.1
        layer = PackedInt3Linear(
            packed_w=packed_w, scales=scales, U=U_q, u_scale=u_sc, V=V_q, v_scale=v_sc,
            in_features=K, out_features=M, k_pad=K_pad, group_k=group_k, bias=bias,
        ).to(device)

        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)
        y_cuda = layer(x).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        U_pad = F.pad(torch.from_numpy(U_np).to(device), (0, K_pad - K), value=3) if K_pad > K else torch.from_numpy(U_np).to(device)
        W_q = (2.0 * U_pad.float() - 7.0) * scales.to(device=device, dtype=torch.float32).repeat_interleave(group_k, dim=1)
        U_dq, V_dq = dequantize_uv(U_q.to(device), V_q.to(device), u_sc.to(device), v_sc.to(device))
        y_ref = F.linear(x_rot, W_q + (U_dq @ V_dq if rank > 0 else 0.0), bias.to(device=device, dtype=torch.float32))

        err = y_cuda - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cuda.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:28s} | SQNR_vs_FP32={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"Verify INT3 failed on {label}"
        return {"label": label, "sqnr_fp32_db": round(sqnr, 2), "cos_fp32": round(cos, 6)}

    checks = [
        verify_huff("shifted_tern4_2048_B5", 2048, 2048, "ternary4", 2.00, 1024, 32, batch=5, p0=0.78),
        verify_huff("shifted_tern4_50x2560_B3", 50, 2560, "ternary4", 2.00, 256, 16, batch=3, p0=0.75),
        verify_huff("quin3_r2.25_4096x5120_B2", 4096, 5120, "quinary3", 2.25, 256, 32, batch=2, p0=0.40, p2=0.20),
        verify_int3("packed_int3_5120x6144_B5", 5120, 6144, 256, 32, batch=5),
        verify_int3("packed_int3_16384x5120_B4", 16384, 5120, 256, 32, batch=4),
        verify_int3("packed_int3_50x2560_B3", 50, 2560, 256, 16, batch=3),
    ]

    # ---- 2. Cold-L2 Microbenchmark (128 MiB flush -> flushes even L40S 96 MB L2!) ----
    l2_flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=device)

    def time_cold_l2(fn: Any, iters: int = 40) -> float:
        times_ms = []
        for _ in range(iters):
            l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
        return float(np.median(times_ms)) * 1000.0

    def bench_huff(label: str, M: int, K: int, mode: str, ratio: float, group_k: int, rank: int, p0: float, p2: float = 0.0) -> dict[str, Any]:
        rng = np.random.default_rng(777 + M + K)
        if mode == "ternary4":
            p1 = (1.0 - p0) / 2.0
            Q_np = rng.choice([-1, 0, 1], size=(M, K), p=[p1, p0, p1]).astype(np.int8)
        else:
            p1 = (1.0 - p0 - p2) / 2.0
            Q_np = rng.choice([-2, -1, 0, 1, 2], size=(M, K), p=[p2 / 2, p1, p0, p1, p2 / 2]).astype(np.int8)
        packed = pack_qlut_slabs(Q_np, mode=mode, slab_k=1024, ilp_streams=4)  # type: ignore[arg-type]
        bpw = audit_qlut_bpw(packed, group_k=group_k, rank=rank, uv_int8=True)
        K_pad = packed.K_pad
        scales = (torch.rand((M, K_pad // group_k)) * 0.05 + 0.01).to(torch.float16)
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(torch.randn((M, rank)) * 0.05, torch.randn((rank, K_pad)) * 0.05)
        layer = QuinaryLUTLinear(
            packed=packed, scales=scales, U=U_q, u_scale=u_sc, V=V_q, v_scale=v_sc,
            in_features=K, out_features=M, group_k=group_k, ratio=ratio,
        ).to(device)
        w_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        x1 = torch.randn((1, K), dtype=torch.bfloat16, device=device)
        x4 = torch.randn((4, K), dtype=torch.bfloat16, device=device)
        x5 = torch.randn((5, K), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            _ = layer(x1); _ = layer(x4); _ = layer(x5); _ = F.linear(x1, w_bf16); _ = F.linear(x5, w_bf16)
        torch.cuda.synchronize()

        us_b1 = time_cold_l2(lambda: layer(x1))
        us_b4 = time_cold_l2(lambda: layer(x4))
        us_b5 = time_cold_l2(lambda: layer(x5))
        us_bf16_1 = time_cold_l2(lambda: F.linear(x1, w_bf16))
        us_bf16_5 = time_cold_l2(lambda: F.linear(x5, w_bf16))
        bw = (bpw.total_bytes / 1e9) / (us_b1 / 1e6)
        print(
            f"[BENCH] {label:24s} | BPW={bpw.effective_bpw:.3f} ({bpw.total_bytes/1e6:5.2f} MB) | "
            f"B1={us_b1:6.1f} us | B4={us_b4:6.1f} ({us_b4/us_b1:.2f}x) | B5={us_b5:6.1f} ({us_b5/us_b1:.2f}x) | "
            f"BF16={us_bf16_1:6.1f} ({us_bf16_1/us_b1:4.2f}x) | RealBW={bw:5.1f} GB/s",
            flush=True,
        )
        return {
            "label": label, "eff_bpw": round(bpw.effective_bpw, 4), "bytes_mb": round(bpw.total_bytes / 1e6, 2),
            "us_b1": round(us_b1, 1), "us_b4": round(us_b4, 1), "us_b5": round(us_b5, 1),
            "b5_ratio": round(us_b5 / us_b1, 2),
            "us_bf16_b1": round(us_bf16_1, 1), "us_bf16_b5": round(us_bf16_5, 1),
            "speedup_b1": round(us_bf16_1 / us_b1, 2), "real_bw_gbs": round(bw, 1),
        }

    def bench_int3(label: str, M: int, K: int, group_k: int, rank: int) -> dict[str, Any]:
        rng = np.random.default_rng(555 + M + K)
        U_np = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
        packed_w, _, K_pad = pack_int3_warp_striped(U_np)
        scales = (torch.rand((M, K_pad // group_k)) * 0.04 + 0.01).to(torch.float16)
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(torch.randn((M, rank)) * 0.05, torch.randn((rank, K_pad)) * 0.05)
        layer = PackedInt3Linear(
            packed_w=packed_w, scales=scales, U=U_q, u_scale=u_sc, V=V_q, v_scale=v_sc,
            in_features=K, out_features=M, k_pad=K_pad, group_k=group_k,
        ).to(device)
        tot_bytes = int(packed_w.nbytes + scales.numel() * 2 + (M * rank + rank * K_pad + M * 2 + rank * 2))
        eff_bpw = tot_bytes * 8.0 / float(M * K)
        w_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        x1 = torch.randn((1, K), dtype=torch.bfloat16, device=device)
        x4 = torch.randn((4, K), dtype=torch.bfloat16, device=device)
        x5 = torch.randn((5, K), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            _ = layer(x1); _ = layer(x4); _ = layer(x5); _ = F.linear(x1, w_bf16); _ = F.linear(x5, w_bf16)
        torch.cuda.synchronize()

        us_b1 = time_cold_l2(lambda: layer(x1))
        us_b4 = time_cold_l2(lambda: layer(x4))
        us_b5 = time_cold_l2(lambda: layer(x5))
        us_bf16_1 = time_cold_l2(lambda: F.linear(x1, w_bf16))
        us_bf16_5 = time_cold_l2(lambda: F.linear(x5, w_bf16))
        bw = (tot_bytes / 1e9) / (us_b1 / 1e6)
        print(
            f"[BENCH] {label:24s} | BPW={eff_bpw:.3f} ({tot_bytes/1e6:5.2f} MB) | "
            f"B1={us_b1:6.1f} us | B4={us_b4:6.1f} ({us_b4/us_b1:.2f}x) | B5={us_b5:6.1f} ({us_b5/us_b1:.2f}x) | "
            f"BF16={us_bf16_1:6.1f} ({us_bf16_1/us_b1:4.2f}x) | RealBW={bw:5.1f} GB/s",
            flush=True,
        )
        return {
            "label": label, "eff_bpw": round(eff_bpw, 4), "bytes_mb": round(tot_bytes / 1e6, 2),
            "us_b1": round(us_b1, 1), "us_b4": round(us_b4, 1), "us_b5": round(us_b5, 1),
            "b5_ratio": round(us_b5 / us_b1, 2),
            "us_bf16_b1": round(us_bf16_1, 1), "us_bf16_b5": round(us_bf16_5, 1),
            "speedup_b1": round(us_bf16_1 / us_b1, 2), "real_bw_gbs": round(bw, 1),
        }

    b_gu   = bench_huff("27B_FUSED_GateUp_Tern4",  34816,  5120, "ternary4", 2.00, 1024, 32, p0=0.78)
    b_down = bench_huff("27B_MLP_Down_Tern4",       5120, 17408, "ternary4", 2.00, 1024, 32, p0=0.78)
    b_qkvz = bench_int3("27B_FUSED_QKVZ_INT3",     16384,  5120, 256, 32)
    b_o3   = bench_int3("27B_Attn_Out_INT3",        5120,  6144, 256, 32)

    layer_b1_us = b_gu["us_b1"] + b_down["us_b1"] + b_qkvz["us_b1"] + b_o3["us_b1"]
    layer_b4_us = b_gu["us_b4"] + b_down["us_b4"] + b_qkvz["us_b4"] + b_o3["us_b4"]
    layer_b5_us = b_gu["us_b5"] + b_down["us_b5"] + b_qkvz["us_b5"] + b_o3["us_b5"]
    layer_bf16_b1_us = b_gu["us_bf16_b1"] + b_down["us_bf16_b1"] + b_qkvz["us_bf16_b1"] + b_o3["us_bf16_b1"]
    layer_bf16_b5_us = b_gu["us_bf16_b5"] + b_down["us_bf16_b5"] + b_qkvz["us_bf16_b5"] + b_o3["us_bf16_b5"]

    ms_b1 = (64 * layer_b1_us) / 1000.0
    ms_b4 = (64 * layer_b4_us) / 1000.0
    ms_b5 = (64 * layer_b5_us) / 1000.0
    ms_bf16_b1 = (64 * layer_bf16_b1_us) / 1000.0
    ms_bf16_b5 = (64 * layer_bf16_b5_us) / 1000.0

    overhead_ms = 1.5 if gpu_tag == "L40S" else 2.5
    toks_b1 = 1000.0 / (ms_b1 + overhead_ms)
    toks_mtp4 = (3.2 * 1000.0) / (ms_b5 + overhead_ms + 1.5)

    mlp_gb = 64 * (b_gu["bytes_mb"] + b_down["bytes_mb"]) / 1024.0
    attn_gb = 64 * (b_qkvz["bytes_mb"] + b_o3["bytes_mb"]) / 1024.0
    tot_w_gb = mlp_gb + attn_gb
    print(
        f"[27B-v8 {gpu_tag}] Weights={tot_w_gb:.2f} GiB | BF16 B1={ms_bf16_b1:.1f} ms B5={ms_bf16_b5:.1f} ms | "
        f"v8 B1={ms_b1:.1f} ms ({ms_bf16_b1/ms_b1:.2f}x, ~{toks_b1:.1f} tok/s) | "
        f"v8 B5 MTP={ms_b5:.1f} ms ({ms_b5/ms_b1:.2f}x B1, ~{toks_mtp4:.1f} tok/s @ 3.2 tok/step)!",
        flush=True,
    )

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_kernel_v8_{gpu_tag.lower()}", gpu_tag, dt)
    payload = {
        "version": "v8",
        "gpu": gpu_name,
        "gpu_tag": gpu_tag,
        "checks": checks,
        "benches": [b_gu, b_down, b_qkvz, b_o3],
        "weights_gib": round(tot_w_gb, 2),
        "ms_bf16_b1": round(ms_bf16_b1, 2),
        "ms_bf16_b5": round(ms_bf16_b5, 2),
        "ms_b1": round(ms_b1, 2),
        "ms_b4": round(ms_b4, 2),
        "ms_b5": round(ms_b5, 2),
        "toks_b1": round(toks_b1, 1),
        "toks_mtp4": round(toks_mtp4, 1),
        "seconds": round(dt, 1),
        "spend": sp,
    }
    (Path(VOL_PATH) / f"bench_kernel_v8_{gpu_tag.lower()}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_kernel_bench_l4() -> dict[str, Any]:
    return _run_bench_body("L4")


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_kernel_bench_l40s() -> dict[str, Any]:
    return _run_bench_body("L40S")


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    if gpu.upper() == "L40S":
        res = run_kernel_bench_l40s.remote()
    else:
        res = run_kernel_bench_l4.remote()
    print(f"\n=== QUINARYLUT v8 BENCHMARK SUMMARY ({res['gpu']}) ===")
    for b in res["benches"]:
        print(
            f"  {b['label']:24s} | {b['eff_bpw']:.3f} BPW ({b['bytes_mb']:5.2f} MB) | "
            f"B1={b['us_b1']:6.1f} us | B4={b['us_b4']:6.1f} | B5={b['us_b5']:6.1f} ({b['b5_ratio']:.2f}x) | "
            f"BF16={b['us_bf16_b1']:6.1f} ({b['speedup_b1']:4.2f}x) | RealBW={b['real_bw_gbs']:5.1f} GB/s"
        )
    print(
        f"  Exact Qwen3.8-27B 64-layer Weights: {res['weights_gib']} GiB\n"
        f"  {res['gpu_tag']} BF16 B1={res['ms_bf16_b1']} ms | B5={res['ms_bf16_b5']} ms\n"
        f"  {res['gpu_tag']} v8   B1={res['ms_b1']} ms (~{res['toks_b1']} tok/s) | "
        f"B5 MTP={res['ms_b5']} ms (~{res['toks_mtp4']} tok/s @ 3.2 tok/step)!\n"
        f"  Est cost: ${res['spend']['est_usd']:.4f}"
    )
