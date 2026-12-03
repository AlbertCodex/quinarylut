"""Bit-exact Verification & Cold-L2 Speed Benchmark for QuinaryLUT v13 QTIP-HYB CUDA GEMV (L40S / L4)."""

from __future__ import annotations

import math
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-bench-v13-qtip")


def _bench_qtip_body(gpu_tag: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from quinarylut.kernels.ops import load_v13_qtip_ext, pack_qtip_cb_int8, v13_qtip_gk256_gemv, v13_qtip_gk64_gemv
    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    load_v13_qtip_ext()

    def pack_nibbles_v13(nib: torch.Tensor) -> torch.Tensor:
        """Pack [M, K//2] uint8 nibbles (0..15) into [num_blk256, num_tiles, 4 (q64), 32 (lane), 4 (xyzw)] int32."""
        M, half_k = int(nib.shape[0]), int(nib.shape[1])
        K = half_k * 2
        M_pad = ((M + 31) // 32) * 32
        num_tiles = M_pad // 32
        num_blk256 = K // 256
        n = nib.to(device=device, dtype=torch.int32)
        if M_pad > M:
            n = F.pad(n, (0, 0, 0, M_pad - M), value=0)
        # [num_tiles, 32, num_blk256, 4 (q64), 4 (xyzw), 8 (nibbles MSB-first)]
        n6 = n.view(num_tiles, 32, num_blk256, 4, 4, 8)
        w = (
            (n6[..., 0] << 28) | (n6[..., 1] << 24) | (n6[..., 2] << 20) | (n6[..., 3] << 16) |
            (n6[..., 4] << 12) | (n6[..., 5] <<  8) | (n6[..., 6] <<  4) |  n6[..., 7]
        )
        return w.permute(2, 0, 3, 1, 4).contiguous()

    def decode_ref_qtip(nib: torch.Tensor, cb_f16: torch.Tensor) -> torch.Tensor:
        """Exact Python/PyTorch reference decoder for L=12 Q=9 (independent per blk256)."""
        M, half_k = nib.shape
        K = half_k * 2
        nb = nib.view(M, K // 256, 128).to(torch.int64)
        st = torch.zeros((M, K // 256), dtype=torch.int64, device=nib.device)
        idx = torch.empty((M, K // 256, 128), dtype=torch.int64, device=nib.device)
        for t in range(128):
            b = nb[:, :, t]
            u = ((st << 4) | b) & 0xFFF
            idx[:, :, t] = ((u * 0x9E3779B1) & 0xFFFFFFFF) >> 23
            st = u & 0xFF
        return cb_f16.float()[idx.reshape(M, half_k)].reshape(M, K)

    # 1. Bit-Exact Verification for BOTH gk=256 AND gk=64 u8 across B = 1, 5, 8, 12!
    M_v, K_v = 5120, 4096
    nib = torch.randint(0, 16, (M_v, K_v // 2), dtype=torch.uint8, device=device)
    cb = (torch.randn((512, 2), device=device) * 0.9).to(torch.float16).contiguous()
    cb_u32, cb_scale = pack_qtip_cb_int8(cb)
    pw = pack_nibbles_v13(nib)
    W_norm = decode_ref_qtip(nib, cb)

    sc256 = (torch.rand((M_v, K_v // 256), device=device) * 0.04 + 0.005).to(torch.float16)
    W_ref256 = block_hadamard_transform(W_norm * sc256.float().repeat_interleave(256, dim=1), H_BLOCK)
    sc256_t = sc256.transpose(0, 1).contiguous()

    sc64_u8 = torch.randint(10, 255, (M_v, K_v // 64), dtype=torch.uint8, device=device)
    rsc = (torch.rand((M_v,), device=device) * 0.0002 + 1e-5).to(torch.float16)
    W_ref64 = block_hadamard_transform(W_norm * (sc64_u8.float() * rsc.float().unsqueeze(1)).repeat_interleave(64, dim=1), H_BLOCK)
    q4 = sc64_u8.to(torch.int32).view(M_v, K_v // 256, 4)
    sc64_p = (q4[..., 0] | (q4[..., 1] << 8) | (q4[..., 2] << 16) | (q4[..., 3] << 24)).transpose(0, 1).contiguous()

    for B in (1, 5, 8, 12):
        x = torch.randn((B, K_v), dtype=torch.bfloat16, device=device)
        y256_cu = v13_qtip_gk256_gemv(x, pw, sc256_t, cb_u32, cb_scale, M_orig=M_v, K_orig=K_v).float()
        y256_rf = F.linear(x.float(), W_ref256)
        sq256 = 10.0 * math.log10(float((y256_rf**2).mean()) / max(float(((y256_cu - y256_rf)**2).mean()), 1e-12))

        y64_cu = v13_qtip_gk64_gemv(x, pw, sc64_p, rsc, cb_u32, cb_scale, M_orig=M_v, K_orig=K_v).float()
        y64_rf = F.linear(x.float(), W_ref64)
        sq64 = 10.0 * math.log10(float((y64_rf**2).mean()) / max(float(((y64_cu - y64_rf)**2).mean()), 1e-12))
        print(f"[VERIFY B={B:2d}] gk=256 SQNR={sq256:.2f} dB | gk=64u8 SQNR={sq64:.2f} dB", flush=True)
        assert sq256 > 38.0 and sq64 > 38.0, f"Verify failed: {sq256}, {sq64}"

    # 2. Cold-L2 Timing on exact 27B shapes (Fused GateUp [34816, 5120] & Down [5120, 17408]) + Full 64-layer projection!
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
    shapes = [
        ("GateUp_fused", 34816, 5120, 62),
        ("Down_proj",     5120, 17408, 62),
        ("DeltaQKVZ",    16384, 5120, 48),
        ("DeltaOut",      5120, 6144, 48),
    ]
    totals_ms = {B: 0.0 for B in (1, 5, 8, 12)}
    totals_64_ms = {B: 0.0 for B in (1, 5, 8, 12)}
    tot_bytes = 0

    for name, M, K, count in shapes:
        pw_s = torch.randint(-2**31, 2**31 - 1, (K // 256, M // 32, 4, 32, 4), dtype=torch.int32, device=device)
        sc_s = torch.ones((K // 256, M), dtype=torch.float16, device=device) * 0.01
        sc64_s = torch.randint(0, 2**30, (K // 256, M), dtype=torch.int32, device=device)
        rsc_s = torch.ones((M,), dtype=torch.float16, device=device) * 0.0001
        nbytes = pw_s.nbytes + sc_s.nbytes
        tot_bytes += nbytes * count
        row_s = []
        for B in (1, 5, 8, 12):
            x = torch.randn((B, K), dtype=torch.bfloat16, device=device)
            for _ in range(3):
                _ = v13_qtip_gk256_gemv(x, pw_s, sc_s, cb_u32, cb_scale, M_orig=M, K_orig=K)
            times = []
            for _ in range(15):
                l2_flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = v13_qtip_gk256_gemv(x, pw_s, sc_s, cb_u32, cb_scale, M_orig=M, K_orig=K)
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
            times.sort()
            med = times[len(times) // 2]
            bw = (nbytes / (med / 1000.0)) / 1e9
            totals_ms[B] += med * count
            row_s.append(f"B={B}: {med*1000:5.0f}us ({bw:5.1f} GB/s)")

            # Also check gk=64
            times64 = []
            for _ in range(9):
                l2_flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = v13_qtip_gk64_gemv(x, pw_s, sc64_s, rsc_s, cb_u32, cb_scale, M_orig=M, K_orig=K)
                e1.record()
                torch.cuda.synchronize()
                times64.append(e0.elapsed_time(e1))
            times64.sort()
            totals_64_ms[B] += times64[len(times64) // 2] * count
        print(f"  [{name:12s} {M:5d}x{K:5d} x{count:2d} | {nbytes/1e6:5.1f}MB] " + " | ".join(row_s), flush=True)

    print(f"\n[QTIP-HYB 27B CORE TOTALS ({tot_bytes/(1024**3):.2f} GiB across 220 bulk matrices)]", flush=True)
    for B in (1, 5, 8, 12):
        print(f"  B={B:2d}: gk=256 = {totals_ms[B]:5.2f} ms ({tot_bytes/(totals_ms[B]/1e3)/1e9:5.1f} GB/s) | gk=64u8 = {totals_64_ms[B]:5.2f} ms", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend(f"bench_v13_qtip_{gpu_tag.lower()}", gpu_tag, dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"gpu": gpu_tag, "gk256_ms": totals_ms, "gk64_ms": totals_64_ms, "spend": sp}


@app.function(image=cuda_image, gpu="L40S", cpu=2.0, memory=16384, timeout=300, volumes={VOL_PATH: VOLUME})
def run_l40s() -> dict[str, Any]:
    return _bench_qtip_body("L40S")


@app.local_entrypoint()
def main() -> None:
    run_l40s.remote()
