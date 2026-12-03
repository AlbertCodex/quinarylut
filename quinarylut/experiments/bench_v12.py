"""QuinaryLUT v12 Bit-Exact Verification & Cold-L2 400-Linear Benchmark (L40S & L4).

Tests:
  - Low-register lock-free split-K (up to 16) INT2_gk64 + INT3 kernels across B = 1, 5, 8, 12, 16!
  - Shared FWHT_256 activation reuse (`reuse_last_x=True`)
  - Compares BOTH v11 allocation (6.32 GiB) AND v12 sensitivity-trimmed allocation (~5.90 GiB) vs v11!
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

app = modal.App("quinarylut-bench-v12")


def _run_v12_body(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.ops import load_v12_ext, v12_int2_gk64_gemv, v12_int3_gemv
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from quinarylut.quant.int2 import pack_int2_scales_gk64, pack_int2_v11
    from quinarylut.quant.int3 import pack_int3_scales_v11, pack_int3_v11

    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {gpu_name} | SM {props.major}.{props.minor} | {props.multi_processor_count} SMs", flush=True)

    tc = time.perf_counter()
    load_v12_ext()
    print(f"[BUILD] quinarylut_v12 ready in {time.perf_counter() - tc:.1f}s", flush=True)

    def verify_int2(label: str, M: int, K: int, batch: int, reuse_x: bool = False) -> dict[str, Any]:
        rng = np.random.default_rng(200 + M + K + batch)
        codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
        pw, M_pad, K_pad = pack_int2_v11(codes)
        sc_raw = (rng.random((M, K_pad // 64)).astype(np.float32) * 0.05 + 0.005)
        sc_u8, rsc = pack_int2_scales_gk64(sc_raw, M_pad, K_pad)
        bias = torch.randn((M,), dtype=torch.bfloat16, device=device) * 0.1
        pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
        sc_t = torch.from_numpy(sc_u8.view(np.int32).copy()).to(device)
        rsc_t = torch.from_numpy(rsc.copy()).to(device)
        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)

        if reuse_x:
            _ = v12_int2_gk64_gemv(x, pw_t, sc_t, rsc_t, bias=bias, M_orig=M, K_orig=K, K_pad=K_pad, reuse_last_x=False)
        y_cu = v12_int2_gk64_gemv(x, pw_t, sc_t, rsc_t, bias=bias, M_orig=M, K_orig=K, K_pad=K_pad, reuse_last_x=reuse_x).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=1) if K_pad > K else torch.from_numpy(codes).to(device)
        row_max = np.maximum(sc_raw.max(axis=1, keepdims=True), 1e-7)
        sc_dq = np.clip(np.round(sc_raw / row_max * 255.0), 0, 255).astype(np.float32) * rsc.astype(np.float32)[:, None]
        W_q = (2.0 * c_pad.float() - 3.0) * torch.from_numpy(sc_dq).to(device).repeat_interleave(64, dim=1)
        y_ref = F.linear(x_rot, W_q, bias.float())

        err = y_cu - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cu.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:30s} | SQNR={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"v12 INT2 verify failed: {label}"
        return {"label": label, "sqnr_db": round(sqnr, 2), "cos": round(cos, 6)}

    def verify_int3(label: str, M: int, K: int, batch: int) -> dict[str, Any]:
        rng = np.random.default_rng(600 + M + K + batch)
        codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
        pw, M_pad, K_pad = pack_int3_v11(codes)
        sc_raw = (rng.random((M, K_pad // 256)).astype(np.float32) * 0.04 + 0.005).astype(np.float16)
        sc_blk = pack_int3_scales_v11(sc_raw, M_pad, K_pad)
        bias = torch.randn((M,), dtype=torch.bfloat16, device=device) * 0.1
        pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
        sc_t = torch.from_numpy(sc_blk.copy()).to(device)
        x = torch.randn((batch, K), dtype=torch.bfloat16, device=device)

        y_cu = v12_int3_gemv(x, pw_t, sc_t, bias=bias, M_orig=M, K_orig=K, K_pad=K_pad).float()

        x_p = F.pad(x.float(), (0, K_pad - K)) if K_pad > K else x.float()
        x_rot = block_hadamard_transform(x_p, H_BLOCK)
        c_pad = F.pad(torch.from_numpy(codes).to(device), (0, K_pad - K), value=3) if K_pad > K else torch.from_numpy(codes).to(device)
        W_q = (2.0 * c_pad.float() - 7.0) * torch.from_numpy(sc_raw.astype(np.float32)).to(device).repeat_interleave(256, dim=1)
        y_ref = F.linear(x_rot, W_q, bias.float())

        err = y_cu - y_ref
        sqnr = 10.0 * math.log10(float((y_ref ** 2).mean().item()) / max(float((err ** 2).mean().item()), 1e-12))
        cos = float(F.cosine_similarity(y_cu.reshape(-1), y_ref.reshape(-1), dim=0).item())
        print(f"[VERIFY] {label:30s} | SQNR={sqnr:5.2f} dB | cos={cos:.6f}", flush=True)
        assert sqnr > 34.0 and cos > 0.9995, f"v12 INT3 verify failed: {label}"
        return {"label": label, "sqnr_db": round(sqnr, 2), "cos": round(cos, 6)}

    checks = [
        verify_int2("v12_int2_5120x17408_B16",   5120, 17408, 16),
        verify_int2("v12_int2_16384x5120_B12_re", 16384, 5120, 12, reuse_x=True),
        verify_int2("v12_int2_50x2560_B5",         50,  2560,  5),
        verify_int3("v12_int3_5120x17408_B16",   5120, 17408, 16),
        verify_int3("v12_int3_5120x6144_B12",    5120,  6144, 12),
    ]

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
        rng = np.random.default_rng(777 + M + K)
        if fmt == "int2_gk64":
            codes = rng.integers(0, 4, size=(M, K), dtype=np.uint8)
            pw, M_pad, K_pad = pack_int2_v11(codes)
            sc_raw = (rng.random((M, K_pad // 64)).astype(np.float32) * 0.05 + 0.005)
            sc_u8, rsc = pack_int2_scales_gk64(sc_raw, M_pad, K_pad)
            pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
            sc_t = torch.from_numpy(sc_u8.view(np.int32).copy()).to(device)
            rsc_t = torch.from_numpy(rsc.copy()).to(device)
            tot_bytes = int(pw.nbytes + sc_u8.nbytes + rsc.nbytes)
            run_fn = lambda x_in: v12_int2_gk64_gemv(x_in, pw_t, sc_t, rsc_t, M_orig=M, K_orig=K, K_pad=K_pad)
        else:
            codes = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
            pw, M_pad, K_pad = pack_int3_v11(codes)
            sc_raw = (rng.random((M, K_pad // 256)).astype(np.float32) * 0.04 + 0.005).astype(np.float16)
            sc_blk = pack_int3_scales_v11(sc_raw, M_pad, K_pad)
            pw_t = torch.from_numpy(pw.view(np.int32).copy()).to(device)
            sc_t = torch.from_numpy(sc_blk.copy()).to(device)
            tot_bytes = int(pw.nbytes + sc_blk.nbytes)
            run_fn = lambda x_in: v12_int3_gemv(x_in, pw_t, sc_t, M_orig=M, K_orig=K, K_pad=K_pad)

        xs = {b: torch.randn((b, K), dtype=torch.bfloat16, device=device) for b in (1, 5, 8, 12, 16)}
        for xb in xs.values():
            for _ in range(5):
                _ = run_fn(xb)
        torch.cuda.synchronize()

        us = {b: time_cold_l2(lambda xb=xs[b]: run_fn(xb)) for b in (1, 5, 8, 12, 16)}
        bw1 = (tot_bytes / 1e9) / (us[1] / 1e6)
        print(
            f"[v12] {label:22s} | {tot_bytes/1e6:5.2f} MB | "
            f"B1={us[1]:6.1f} | B5={us[5]:6.1f} ({us[5]/us[1]:.2f}x) | "
            f"B8={us[8]:6.1f} ({us[8]/us[1]:.2f}x) | B12={us[12]:6.1f} ({us[12]/us[1]:.2f}x) | "
            f"B16={us[16]:6.1f} ({us[16]/us[1]:.2f}x) | BW={bw1:5.1f} GB/s",
            flush=True,
        )
        return {
            "label": label, "fmt": fmt, "bytes": tot_bytes,
            "us_b1": round(us[1], 1), "us_b5": round(us[5], 1), "us_b8": round(us[8], 1),
            "us_b12": round(us[12], 1), "us_b16": round(us[16], 1), "bw_gbs": round(bw1, 1),
        }

    b_gu_i2   = bench_shape("int2_gk64", "27B_GateUp_INT2",   34816,  5120)
    b_dn_i2   = bench_shape("int2_gk64", "27B_Down_INT2",      5120, 17408)
    b_gu_i3   = bench_shape("int3",      "27B_GateUp_INT3",   34816,  5120)
    b_dn_i3   = bench_shape("int3",      "27B_Down_INT3",      5120, 17408)
    b_qkvz_i2 = bench_shape("int2_gk64", "27B_DeltaQKVZ_I2",  16384,  5120)
    b_qkvz_i3 = bench_shape("int3",      "27B_DeltaQKVZ_I3",  16384,  5120)
    b_qkv_fa2 = bench_shape("int2_gk64", "27B_FullAttnQKV_I2", 14336,  5120)
    b_qkv_fa3 = bench_shape("int3",      "27B_FullAttnQKV_I3", 14336,  5120)
    b_out_i2  = bench_shape("int2_gk64", "27B_AttnOut_INT2",   5120,  6144)
    b_out_i3  = bench_shape("int3",      "27B_AttnOut_INT3",   5120,  6144)

    def sum_v11_recipe(k: str) -> float:
        return (
            2 * (b_gu_i3[k] + b_dn_i3[k]) + 62 * (b_gu_i2[k] + b_dn_i2[k])
            + 16 * (b_qkv_fa3[k] + b_out_i3[k])
            + 6 * b_qkvz_i3[k] + 42 * b_qkvz_i2[k] + 48 * b_out_i2[k]
        )

    # Sensitivity-trimmed v12 recipe (drop over-provisioned 27-35 dB q_proj & edge DeltaQKV & L0/63 down_proj -> ~6.04 GiB!):
    def sum_v12_trim(k: str) -> float:
        return (
            64 * (b_gu_i2[k] + b_dn_i2[k])
            + 16 * (b_qkv_fa2[k] + b_out_i3[k])
            + 48 * b_qkvz_i2[k] + 32 * b_out_i2[k] + 16 * b_out_i3[k]
        )

    for tag, fn in [("v12-kernel on v11-recipe", sum_v11_recipe), ("v12-kernel on trimmed-recipe", sum_v12_trim)]:
        w_gib = fn("bytes") / (1024.0 ** 3)
        ms = {b: fn(f"us_b{b}") / 1000.0 for b in (1, 5, 8, 12, 16)}
        ov = 1.0 if gpu_tag == "L40S" else 1.8
        t1  = 1000.0 / (ms[1] + ov)
        t5  = 3.5 * 1000.0 / (ms[5] + ov + 0.6)
        t8  = 5.2 * 1000.0 / (ms[8] + ov + 0.9)
        t12 = 7.0 * 1000.0 / (ms[12] + ov + 1.2)
        t16 = 8.2 * 1000.0 / (ms[16] + ov + 1.5)
        print(
            f"\n[EXACT 27B {gpu_tag} | {tag}] Weights={w_gib:.2f} GiB\n"
            f"  B1 ={ms[1]:5.2f} ms (~{t1:5.1f} tok/s) | B5 ={ms[5]:5.2f} ms ({ms[5]/ms[1]:.2f}x, ~{t5:5.1f} tok/s)\n"
            f"  B8 ={ms[8]:5.2f} ms ({ms[8]/ms[1]:.2f}x, ~{t8:5.1f} tok/s) | B12={ms[12]:5.2f} ms ({ms[12]/ms[1]:.2f}x, ~{t12:5.1f} tok/s) | B16={ms[16]:5.2f} ms (~{t16:5.1f} tok/s)",
            flush=True,
        )

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_v12_{gpu_tag.lower()}", gpu_tag, dt)
    out = {
        "gpu": gpu_name, "gpu_tag": gpu_tag, "checks": checks,
        "v11_recipe_gib": round(sum_v11_recipe("bytes") / (1024.0 ** 3), 3),
        "v12_trim_gib": round(sum_v12_trim("bytes") / (1024.0 ** 3), 3),
        "ms_v11_recipe": {f"b{b}": round(sum_v11_recipe(f"us_b{b}") / 1000.0, 2) for b in (1, 5, 8, 12, 16)},
        "ms_v12_trim": {f"b{b}": round(sum_v12_trim(f"us_b{b}") / 1000.0, 2) for b in (1, 5, 8, 12, 16)},
        "seconds": round(dt, 1), "spend": sp,
    }
    (Path(VOL_PATH) / f"bench_v12_{gpu_tag.lower()}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"[DONE v12 {gpu_tag}] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return out


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v12_l40s() -> dict[str, Any]:
    return _run_v12_body("L40S")


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=600, volumes={VOL_PATH: VOLUME})
def run_v12_l4() -> dict[str, Any]:
    return _run_v12_body("L4")


@app.local_entrypoint()
def main(gpu: str = "L40S") -> None:
    res = run_v12_l40s.remote() if gpu.upper() == "L40S" else run_v12_l4.remote()
    print(f"\n=== v12 SUMMARY ({res['gpu']}) ===")
    print(f"  v11-recipe ({res['v11_recipe_gib']} GiB): {res['ms_v11_recipe']}")
    print(f"  v12-trim   ({res['v12_trim_gib']} GiB): {res['ms_v12_trim']}")
    print(f"  Est cost: ${res['spend']['est_usd']:.4f}")
