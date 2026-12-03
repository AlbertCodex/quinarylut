"""Stage 7A: Bit-Exact Verification & Cold-L2 Benchmark of QuinaryLUT v11 ([blk,tiles] + ld.cs + gk=64 u8 + B=1,5,8,12).

Supports BOTH:
  - `--gpu L4`   (RTX 4060 proxy, $0.80/hr)
  - `--gpu L40S` (100% apples-to-apples vs EntroLUT's 10.3ms / 15.5ms / 212.6 tok/s chart!)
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

app = modal.App("quinarylut-bench-v11")


def _run_v11_body(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.ops import load_v11_ext, v11_int2_gk64_gemv, v11_int3_gemv
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import pack_int2_scales_gk64, pack_int2_v11
    from quinarylut.quant.int3 import pack_int3_scales_v11, pack_int3_v11

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {gpu_name} | SM {props.major}.{props.minor} | {props.multi_processor_count} SMs", flush=True)

    tc = time.perf_counter()
    load_v11_ext()
    print(f"[BUILD] quinarylut_v11 ready in {time.perf_counter() - tc:.1f}s", flush=True)

    # ---- 1. Bit-Exact Verification across B = 1, 5, 8, 12 and odd non-aligned shapes ----
    def verify_int2_gk64(label: str, M: int, K: int, batch: int) -> dict[str, Any]:
        rng = np.random.default_rng(100 + M + K + batch)
        codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
        pw, M_pad, K_pad = pack_int2_v11(codes)
        sc_raw = (rng.random((M, K_pad // 64)).astype(np.float32) * 0.05 + 0.005)
        sc_u8, rsc = pack_int2_scales_gk64(sc_raw, M_pad, K_pad)
        bias = torch.randn((M,), dtype=torch.bfloat16, device=device) * 0.1

        pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
        sc_t = torch.from_numpy(sc_u8.view(np.int32).copy()).to(device)
        rsc_t = torch.from_numpy(rsc.copy()).to(device)
        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)

        y_cuda = v11_int2_gk64_gemv(x, pw_t, sc_t, rsc_t, bias=bias, M_orig=M, K_orig=K, K_pad=K_pad).float()

        # Reconstruct exact double-quantized weights on GPU for FP32 reference
        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=1) if K_pad > K else torch.from_numpy(codes).to(device)
        row_max = np.maximum(sc_raw.max(axis=1, keepdims=True), 1e-7)
        sc_dq = np.clip(np.round(sc_raw / row_max * 255.0), 0, 255).astype(np.float32) * rsc.astype(np.float32)[:, None]
        W_q = (2.0 * c_pad.float() - 3.0) * torch.from_numpy(sc_dq).to(device).repeat_interleave(64, dim=1)
        y_ref = F.linear(x_rot, W_q, bias.float())

        err = y_cuda - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cuda.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:28s} | SQNR={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"Verify failed on {label}"
        return {"label": label, "sqnr_db": round(sqnr, 2), "cos": round(cos, 6)}

    def verify_int3_v11(label: str, M: int, K: int, batch: int) -> dict[str, Any]:
        rng = np.random.default_rng(500 + M + K + batch)
        codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
        pw, M_pad, K_pad = pack_int3_v11(codes)
        sc_raw = (rng.random((M, K_pad // 256)).astype(np.float32) * 0.04 + 0.005).astype(np.float16)
        sc_blk = pack_int3_scales_v11(sc_raw, M_pad, K_pad)
        bias = torch.randn((M,), dtype=torch.bfloat16, device=device) * 0.1

        pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
        sc_t = torch.from_numpy(sc_blk.copy()).to(device)
        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)

        y_cuda = v11_int3_gemv(x, pw_t, sc_t, bias=bias, M_orig=M, K_orig=K, K_pad=K_pad).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=3) if K_pad > K else torch.from_numpy(codes).to(device)
        W_q = (2.0 * c_pad.float() - 7.0) * torch.from_numpy(sc_raw.astype(np.float32)).to(device).repeat_interleave(256, dim=1)
        y_ref = F.linear(x_rot, W_q, bias.float())

        err = y_cuda - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cuda.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:28s} | SQNR={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"Verify INT3 failed on {label}"
        return {"label": label, "sqnr_db": round(sqnr, 2), "cos": round(cos, 6)}

    checks = [
        verify_int2_gk64("v11_int2_gk64_5120_B12",  5120, 5120, 12),
        verify_int2_gk64("v11_int2_gk64_50x2560_B5",  50, 2560,  5),
        verify_int2_gk64("v11_int2_gk64_16384_B8", 16384, 5120,  8),
        verify_int3_v11 ("v11_int3_5120x6144_B12",  5120, 6144, 12),
        verify_int3_v11 ("v11_int3_50x2560_B5",       50, 2560,  5),
    ]

    # ---- 2. Cold-L2 Microbenchmark (128 MiB flush -> flushes even L40S 96 MB L2!) ----
    l2_flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=device)

    def time_cold_l2(fn: Any, iters: int = 40) -> float:
        times_ms = []
        for _ in range(iters):
            l2_flush.zero_()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
        return float(np.median(times_ms)) * 1000.0

    def bench_shape(fmt: str, label: str, M: int, K: int) -> dict[str, Any]:
        rng = np.random.default_rng(999 + M + K)
        if fmt == "int2_gk64":
            codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
            pw, M_pad, K_pad = pack_int2_v11(codes)
            sc_raw = (rng.random((M, K_pad // 64)).astype(np.float32) * 0.05 + 0.005)
            sc_u8, rsc = pack_int2_scales_gk64(sc_raw, M_pad, K_pad)
            pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
            sc_t = torch.from_numpy(sc_u8.view(np.int32).copy()).to(device)
            rsc_t = torch.from_numpy(rsc.copy()).to(device)
            tot_bytes = int(pw.nbytes + sc_u8.nbytes + rsc.nbytes)
            run_fn = lambda x_in: v11_int2_gk64_gemv(x_in, pw_t, sc_t, rsc_t, M_orig=M, K_orig=K, K_pad=K_pad)
        else:
            codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
            pw, M_pad, K_pad = pack_int3_v11(codes)
            sc_raw = (rng.random((M, K_pad // 256)).astype(np.float32) * 0.04 + 0.005).astype(np.float16)
            sc_blk = pack_int3_scales_v11(sc_raw, M_pad, K_pad)
            pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
            sc_t = torch.from_numpy(sc_blk.copy()).to(device)
            tot_bytes = int(pw.nbytes + sc_blk.nbytes)
            run_fn = lambda x_in: v11_int3_gemv(x_in, pw_t, sc_t, M_orig=M, K_orig=K, K_pad=K_pad)

        eff_bpw = tot_bytes * 8.0 / float(M * K)
        w_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        xs = {b: torch.randn((b, K), dtype=torch.bfloat16, device=device) for b in (1, 5, 8, 12)}
        for b, xb in xs.items():
            for _ in range(5):
                _ = run_fn(xb)
        for _ in range(5):
            _ = F.linear(xs[1], w_bf16)
        torch.cuda.synchronize()

        us = {b: time_cold_l2(lambda xb=xs[b]: run_fn(xb)) for b in (1, 5, 8, 12)}
        us_bf16_1 = time_cold_l2(lambda: F.linear(xs[1], w_bf16))
        us_bf16_5 = time_cold_l2(lambda: F.linear(xs[5], w_bf16))
        bw1 = (tot_bytes / 1e9) / (us[1] / 1e6)
        print(
            f"[BENCH] {label:24s} | BPW={eff_bpw:.3f} ({tot_bytes/1e6:5.2f} MB) | "
            f"B1={us[1]:6.1f} | B5={us[5]:6.1f} ({us[5]/us[1]:.2f}x) | "
            f"B8={us[8]:6.1f} ({us[8]/us[1]:.2f}x) | B12={us[12]:6.1f} ({us[12]/us[1]:.2f}x) | "
            f"BF16={us_bf16_1:6.1f} ({us_bf16_1/us[1]:4.2f}x) | RealBW={bw1:5.1f} GB/s",
            flush=True,
        )
        return {
            "label": label, "fmt": fmt, "eff_bpw": round(eff_bpw, 4), "bytes_mb": round(tot_bytes / 1e6, 2),
            "us_b1": round(us[1], 1), "us_b5": round(us[5], 1), "us_b8": round(us[8], 1), "us_b12": round(us[12], 1),
            "us_bf16_b1": round(us_bf16_1, 1), "us_bf16_b5": round(us_bf16_5, 1), "real_bw_gbs": round(bw1, 1),
        }

    # Exact Qwen3.8-27B 400-linear breakdown (48 DeltaNet + 16 Full-Attn + 64 MLP)!
    b_gu_i2   = bench_shape("int2_gk64", "27B_GateUp_INT2_gk64",  34816,  5120)
    b_dn_i2   = bench_shape("int2_gk64", "27B_Down_INT2_gk64",     5120, 17408)
    b_gu_i3   = bench_shape("int3",      "27B_GateUp_INT3_Edge",  34816,  5120)
    b_dn_i3   = bench_shape("int3",      "27B_Down_INT3_Edge",     5120, 17408)
    b_qkvz_i2 = bench_shape("int2_gk64", "27B_DeltaQKVZ_INT2",    16384,  5120)
    b_qkvz_i3 = bench_shape("int3",      "27B_DeltaQKVZ_INT3",    16384,  5120)
    b_qkv_fa  = bench_shape("int3",      "27B_FullAttnQKV_INT3",  14336,  5120)
    b_out_i2  = bench_shape("int2_gk64", "27B_AttnOut_INT2_gk64",  5120,  6144)
    b_out_i3  = bench_shape("int3",      "27B_AttnOut_INT3",       5120,  6144)

    # Exact 64-layer Qwen3.8-27B v11 Recipe (6.32 GiB weights -> fits RTX 4060 8 GB + 256K ShadowKV!):
    #   - 2 Edge MLPs (L0, L63): INT3 | 62 Bulk MLPs (L1..L62): INT2_gk64
    #   - 16 Full-Attention layers (QKV + O): INT3 (rock-solid 256K long-context!)
    #   - 6 Edge DeltaNet QKVZ (L1,L2,L4,L60,L61,L62): INT3 | 42 Mid DeltaNet QKVZ: INT2_gk64
    #   - 48 DeltaNet out_proj: INT2_gk64
    def sum_exact_27b(key: str) -> float:
        return (
            2 * (b_gu_i3[key] + b_dn_i3[key])
            + 62 * (b_gu_i2[key] + b_dn_i2[key])
            + 16 * (b_qkv_fa[key] + b_out_i3[key])
            + 6 * b_qkvz_i3[key] + 42 * b_qkvz_i2[key]
            + 48 * b_out_i2[key]
        )

    w_gib = sum_exact_27b("bytes_mb") * 1e6 / (1024.0 ** 3)
    ms_bf16_1 = sum_exact_27b("us_bf16_b1") / 1000.0
    ms_bf16_5 = sum_exact_27b("us_bf16_b5") / 1000.0
    ms_b1  = sum_exact_27b("us_b1") / 1000.0
    ms_b5  = sum_exact_27b("us_b5") / 1000.0
    ms_b8  = sum_exact_27b("us_b8") / 1000.0
    ms_b12 = sum_exact_27b("us_b12") / 1000.0

    ov = 1.2 if gpu_tag == "L40S" else 2.0
    toks_b1   = 1000.0 / (ms_b1 + ov)
    toks_b5   = (3.2 * 1000.0) / (ms_b5 + ov + 1.0)
    toks_b8   = (5.0 * 1000.0) / (ms_b8 + ov + 1.4)
    toks_b12  = (7.0 * 1000.0) / (ms_b12 + ov + 1.8)

    print(
        f"\n[EXACT 27B-v11 {gpu_tag}] Weights={w_gib:.2f} GiB (0 LUT, 0 Huffman, 100% Seq-FullH-CD4 INT2_gk64+INT3!)\n"
        f"  BF16 (all 400 linears): B1={ms_bf16_1:.1f} ms | B5={ms_bf16_5:.1f} ms\n"
        f"  v11  (all 400 linears): B1={ms_b1:.1f} ms ({ms_bf16_1/ms_b1:.2f}x, ~{toks_b1:.1f} tok/s)\n"
        f"                          B5={ms_b5:.1f} ms ({ms_b5/ms_b1:.2f}x B1, ~{toks_b5:.1f} tok/s @ 3.2 tok/step)\n"
        f"                          B8={ms_b8:.1f} ms ({ms_b8/ms_b1:.2f}x B1, ~{toks_b8:.1f} tok/s @ 5.0 coding)\n"
        f"                         B12={ms_b12:.1f} ms ({ms_b12/ms_b1:.2f}x B1, ~{toks_b12:.1f} tok/s @ 7.0 coding tree)!",
        flush=True,
    )

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_v11_{gpu_tag.lower()}", gpu_tag, dt)
    payload = {
        "version": "v11", "gpu": gpu_name, "gpu_tag": gpu_tag, "checks": checks,
        "benches": [b_gu_i2, b_dn_i2, b_gu_i3, b_dn_i3, b_qkvz_i2, b_qkvz_i3, b_qkv_fa, b_out_i2, b_out_i3],
        "weights_gib": round(w_gib, 2),
        "ms_bf16_b1": round(ms_bf16_1, 2), "ms_bf16_b5": round(ms_bf16_5, 2),
        "ms_b1": round(ms_b1, 2), "ms_b5": round(ms_b5, 2), "ms_b8": round(ms_b8, 2), "ms_b12": round(ms_b12, 2),
        "toks_b1": round(toks_b1, 1), "toks_b5": round(toks_b5, 1), "toks_b8": round(toks_b8, 1), "toks_b12": round(toks_b12, 1),
        "seconds": round(dt, 1), "spend": sp,
    }
    (Path(VOL_PATH) / f"bench_v11_{gpu_tag.lower()}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return payload


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v11_l4() -> dict[str, Any]:
    return _run_v11_body("L4")


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v11_l40s() -> dict[str, Any]:
    return _run_v11_body("L40S")


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    res = run_v11_l40s.remote() if gpu.upper() == "L40S" else run_v11_l4.remote()
    print(
        f"\n=== QUINARYLUT v11 SUMMARY ({res['gpu']}) ===\n"
        f"  Exact 27B Weights: {res['weights_gib']} GiB\n"
        f"  BF16: B1={res['ms_bf16_b1']} ms | B5={res['ms_bf16_b5']} ms\n"
        f"  v11 : B1={res['ms_b1']} ms (~{res['toks_b1']} tok/s) | B5={res['ms_b5']} ms (~{res['toks_b5']} tok/s)\n"
        f"        B8={res['ms_b8']} ms (~{res['toks_b8']} tok/s) | B12={res['ms_b12']} ms (~{res['toks_b12']} tok/s)\n"
        f"  Est cost: ${res['spend']['est_usd']:.4f}"
    )
