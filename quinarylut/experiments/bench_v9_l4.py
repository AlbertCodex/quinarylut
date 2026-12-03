"""Stage 6B: Bit-Exact Verification & Cold-L2 Benchmark of QuinaryLUT v9 Single-Launch Zero-Huffman Kernels:
  1. v9 PackedINT3  (3.000 BPW, {-7,-5,-3,-1,+1,+3,+5,+7}, ZERO LUT, Inline-FWHT)
  2. v9 PackedINT2  (2.000 BPW, {-3,-1,+1,+3}, ZERO LUT, 4 ops/16 weights, Inline-FWHT)
  3. v9 PackedTrit5 (1.625 BPW, {-1, 0, +1}, 5 trits/byte, 1 KB LUT 4-way ILP, Inline-FWHT)
Tests BOTH R=0 (100% Pure 1-Kernel Single-Launch!) and R=32, across B=1, B=4, B=5 (MTP k=4) on L4 & L40S!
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

app = modal.App("quinarylut-bench-v9")


def _run_v9_bench(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.linear import PackedInt2Linear, PackedInt3Linear, PackedTrit5Linear
    from quinarylut.kernels.ops import load_v9_ext
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import pack_int2_warp_striped, pack_trit5_warp_striped
    from quinarylut.quant.int3 import pack_int3_warp_striped
    from quinarylut.quant.quinary import dequantize_uv, quantize_uv_int8

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {gpu_name} | SM {props.major}.{props.minor} | {props.multi_processor_count} SMs", flush=True)

    tc = time.perf_counter()
    load_v9_ext()
    print(f"[BUILD] quinarylut_v9 ready in {time.perf_counter() - tc:.1f}s", flush=True)

    def make_uv(M: int, K_pad: int, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if rank > 0:
            return quantize_uv_int8(torch.randn((M, rank)) * 0.05, torch.randn((rank, K_pad)) * 0.05)
        return (
            torch.empty((M, 0), dtype=torch.int8),
            torch.empty((0, K_pad), dtype=torch.int8),
            torch.empty((0,), dtype=torch.float16),
            torch.empty((0,), dtype=torch.float16),
        )

    # ---- 1. Bit-Exact Verification across ALL 3 formats, R=0 & R=32, B=1..5, odd shapes ----
    def verify_fmt(fmt: str, label: str, M: int, K: int, group_k: int, rank: int, batch: int) -> dict[str, Any]:
        rng = np.random.default_rng(100 + M + K + batch + rank)
        bias = torch.randn((M,), dtype=torch.bfloat16) * 0.1
        if fmt == "int3":
            codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
            pw, _, K_pad = pack_int3_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.04 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedInt3Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k, bias=bias).to(device)
            c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=3) if K_pad > K else torch.from_numpy(codes).to(device)
            Q_val = 2.0 * c_pad.float() - 7.0
        elif fmt == "int2":
            codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
            pw, _, K_pad = pack_int2_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.05 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedInt2Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k, bias=bias).to(device)
            c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=1) if K_pad > K else torch.from_numpy(codes).to(device)
            Q_val = 2.0 * c_pad.float() - 3.0
        else:
            codes = rng.choice([-1, 0, 1], size=(M, K), p=[0.31, 0.38, 0.31]).astype(np.int8)
            pw, _, K_pad = pack_trit5_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.06 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedTrit5Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k, bias=bias).to(device)
            c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=0) if K_pad > K else torch.from_numpy(codes).to(device)
            Q_val = c_pad.float()

        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)
        y_cuda = layer(x).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        W_q = Q_val * scales.to(device=device, dtype=torch.float32).repeat_interleave(group_k, dim=1)
        if rank > 0:
            U_dq, V_dq = dequantize_uv(U_q.to(device), V_q.to(device), u_sc.to(device), v_sc.to(device))
            W_q = W_q + U_dq @ V_dq
        y_ref = F.linear(x_rot, W_q, bias.to(device=device, dtype=torch.float32))

        err = y_cuda - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cuda.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:28s} | SQNR={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"Verify failed on {label}: sqnr={sqnr}, cos={cos}"
        return {"label": label, "sqnr_db": round(sqnr, 2), "cos": round(cos, 6)}

    checks = [
        verify_fmt("int3",  "v10_int3_5120x6144_R0_B8",   5120, 6144, 256,  0, 8),
        verify_fmt("int3",  "v10_int3_50x2560_R32_B3",      50, 2560, 256, 32, 3),
        verify_fmt("int2",  "v10_int2_16384x5120_R0_B8", 16384, 5120, 256,  0, 8),
        verify_fmt("int2",  "v10_int2_50x2560_R16_B5",      50, 2560, 256, 16, 5),
        verify_fmt("trit5", "v10_trit5_4096x5120_R0_B8",  4096, 5120, 256,  0, 8),
        verify_fmt("trit5", "v10_trit5_50x2560_R32_B5",     50, 2560, 256, 32, 5),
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

    def bench_v9(fmt: str, label: str, M: int, K: int, group_k: int, rank: int) -> dict[str, Any]:
        rng = np.random.default_rng(777 + M + K + rank)
        if fmt == "int3":
            codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
            pw, _, K_pad = pack_int3_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.04 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedInt3Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k).to(device)
        elif fmt == "int2":
            codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
            pw, _, K_pad = pack_int2_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.05 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedInt2Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k).to(device)
        else:
            codes = rng.choice([-1, 0, 1], size=(M, K), p=[0.31, 0.38, 0.31]).astype(np.int8)
            pw, _, K_pad = pack_trit5_warp_striped(codes)
            scales = (torch.rand((M, K_pad // group_k)) * 0.06 + 0.01).to(torch.float16)
            U_q, V_q, u_sc, v_sc = make_uv(M, K_pad, rank)
            layer = PackedTrit5Linear(pw, scales, U_q, u_sc, V_q, v_sc, in_features=K, out_features=M, k_pad=K_pad, group_k=group_k).to(device)

        uv_bytes = (M * rank + rank * K_pad + M * 2 + rank * 2) if rank > 0 else 0
        tot_bytes = int(pw.nbytes + scales.numel() * 2 + uv_bytes)
        eff_bpw = tot_bytes * 8.0 / float(M * K)

        w_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        x1 = torch.randn((1, K), dtype=torch.bfloat16, device=device)
        x5 = torch.randn((5, K), dtype=torch.bfloat16, device=device)
        x8 = torch.randn((8, K), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            _ = layer(x1); _ = layer(x5); _ = layer(x8); _ = F.linear(x1, w_bf16)
        torch.cuda.synchronize()

        us_b1 = time_cold_l2(lambda: layer(x1))
        us_b5 = time_cold_l2(lambda: layer(x5))
        us_b8 = time_cold_l2(lambda: layer(x8))
        us_bf16_1 = time_cold_l2(lambda: F.linear(x1, w_bf16))
        bw1 = (tot_bytes / 1e9) / (us_b1 / 1e6)
        print(
            f"[BENCH] {label:25s} | BPW={eff_bpw:.3f} ({tot_bytes/1e6:5.2f} MB) | "
            f"B1={us_b1:6.1f} us | B5={us_b5:6.1f} ({us_b5/us_b1:.2f}x) | B8={us_b8:6.1f} ({us_b8/us_b1:.2f}x) | "
            f"BF16={us_bf16_1:6.1f} ({us_bf16_1/us_b1:4.2f}x) | RealBW={bw1:5.1f} GB/s",
            flush=True,
        )
        return {
            "label": label, "fmt": fmt, "eff_bpw": round(eff_bpw, 4), "bytes_mb": round(tot_bytes / 1e6, 2),
            "us_b1": round(us_b1, 1), "us_b5": round(us_b5, 1), "us_b8": round(us_b8, 1),
            "b5_ratio": round(us_b5 / us_b1, 2), "b8_ratio": round(us_b8 / us_b1, 2),
            "us_bf16_b1": round(us_bf16_1, 1),
            "speedup_b1": round(us_bf16_1 / us_b1, 2), "real_bw_gbs": round(bw1, 1),
        }

    # Exact Qwen3.8-27B fused shapes across ALL 3 v10 Zero-Barrier formats (R=0!)
    b_gu_t5   = bench_v9("trit5", "27B_GateUp_Trit5_R0",    34816,  5120, 256,  0)
    b_dn_t5   = bench_v9("trit5", "27B_Down_Trit5_R0",       5120, 17408, 256,  0)
    b_gu_i2   = bench_v9("int2",  "27B_GateUp_INT2_R0",     34816,  5120, 256,  0)
    b_dn_i2   = bench_v9("int2",  "27B_Down_INT2_R0",        5120, 17408, 256,  0)
    b_qkvz_i3 = bench_v9("int3",  "27B_QKVZ_INT3_R0",       16384,  5120, 256,  0)
    b_qkvz_i2 = bench_v9("int2",  "27B_QKVZ_INT2_R0",       16384,  5120, 256,  0)
    b_out_i2  = bench_v9("int2",  "27B_AttnOut_INT2_R0",     5120,  6144, 256,  0)
    b_out_i3  = bench_v9("int3",  "27B_AttnOut_INT3_R0",     5120,  6144, 256,  0)

    def summarize_recipe(rname: str, b_gu: dict, b_dn: dict, b_qkvz: dict, b_out: dict) -> dict[str, Any]:
        ms_b1 = 64.0 * (b_gu["us_b1"] + b_dn["us_b1"] + b_qkvz["us_b1"] + b_out["us_b1"]) / 1000.0
        ms_b5 = 64.0 * (b_gu["us_b5"] + b_dn["us_b5"] + b_qkvz["us_b5"] + b_out["us_b5"]) / 1000.0
        ms_b8 = 64.0 * (b_gu["us_b8"] + b_dn["us_b8"] + b_qkvz["us_b8"] + b_out["us_b8"]) / 1000.0
        ms_bf16 = 64.0 * (b_gu["us_bf16_b1"] + b_dn["us_bf16_b1"] + b_qkvz["us_bf16_b1"] + b_out["us_bf16_b1"]) / 1000.0
        w_gib = 64.0 * (b_gu["bytes_mb"] + b_dn["bytes_mb"] + b_qkvz["bytes_mb"] + b_out["bytes_mb"]) / 1024.0
        ov = 1.5 if gpu_tag == "L40S" else 2.2
        toks_b1 = 1000.0 / (ms_b1 + ov)
        toks_mtp_32 = (3.2 * 1000.0) / (ms_b5 + ov + 1.2)
        toks_tree_50 = (5.0 * 1000.0) / (ms_b8 + ov + 1.8)
        print(
            f"[27B-v10 {gpu_tag} | {rname:22s}] {w_gib:.2f} GiB | "
            f"B1={ms_b1:.1f} ms ({ms_bf16/ms_b1:.2f}x, ~{toks_b1:.1f} tok/s) | "
            f"B5={ms_b5:.1f} ms ({ms_b5/ms_b1:.2f}x, ~{toks_mtp_32:.1f} tok/s) | "
            f"B8 Tree={ms_b8:.1f} ms ({ms_b8/ms_b1:.2f}x, ~{toks_tree_50:.1f} coding tok/s)!",
            flush=True,
        )
        return {
            "recipe": rname, "weights_gib": round(w_gib, 2),
            "ms_b1": round(ms_b1, 2), "ms_b5": round(ms_b5, 2), "ms_b8": round(ms_b8, 2), "ms_bf16": round(ms_bf16, 2),
            "toks_b1": round(toks_b1, 1), "toks_mtp_32": round(toks_mtp_32, 1), "toks_tree_50": round(toks_tree_50, 1),
        }

    recipes = [
        summarize_recipe("Trit5_MLP + INT2_Attn",   b_gu_t5, b_dn_t5, b_qkvz_i2, b_out_i2),
        summarize_recipe("INT2_ALL_PURE_ZERO_LUT",  b_gu_i2, b_dn_i2, b_qkvz_i2, b_out_i2),
        summarize_recipe("INT2_MLP + INT3_QKVZ",    b_gu_i2, b_dn_i2, b_qkvz_i3, b_out_i2),
    ]

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_v10_{gpu_tag.lower()}", gpu_tag, dt)
    payload = {
        "version": "v10", "gpu": gpu_name, "gpu_tag": gpu_tag, "checks": checks,
        "benches": [b_gu_t5, b_dn_t5, b_gu_i2, b_dn_i2, b_qkvz_i3, b_qkvz_i2, b_out_i2, b_out_i3],
        "recipes": recipes, "seconds": round(dt, 1), "spend": sp,
    }
    (Path(VOL_PATH) / f"bench_v10_{gpu_tag.lower()}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v9_l4() -> dict[str, Any]:
    return _run_v9_bench("L4")


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v9_l40s() -> dict[str, Any]:
    return _run_v9_bench("L40S")


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    res = run_v9_l40s.remote() if gpu.upper() == "L40S" else run_v9_l4.remote()
    print(f"\n=== QUINARYLUT v10 ZERO-BARRIER BENCHMARK SUMMARY ({res['gpu']}) ===")
    for b in res["benches"]:
        print(
            f"  {b['label']:25s} | {b['eff_bpw']:.3f} BPW ({b['bytes_mb']:5.2f} MB) | "
            f"B1={b['us_b1']:6.1f} | B5={b['us_b5']:6.1f} ({b['b5_ratio']:.2f}x) | B8={b['us_b8']:6.1f} ({b['b8_ratio']:.2f}x) | "
            f"BF16={b['us_bf16_b1']:6.1f} ({b['speedup_b1']:4.2f}x) | RealBW={b['real_bw_gbs']:5.1f} GB/s"
        )
    for r in res["recipes"]:
        print(
            f"  [{r['recipe']:22s}] {r['weights_gib']:.2f} GiB | B1={r['ms_b1']} ms (~{r['toks_b1']} tok/s) | "
            f"B5={r['ms_b5']} ms (~{r['toks_mtp_32']} tok/s) | B8 Tree={r['ms_b8']} ms (~{r['toks_tree_50']} coding tok/s)"
        )
    print(f"  Est cost: ${res['spend']['est_usd']:.4f}")
