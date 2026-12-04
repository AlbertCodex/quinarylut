"""Compile, verify bit-exactness (>42 dB across all 7 rates), and benchmark qlut_v14_moe.cu on L40S."""

from __future__ import annotations

import json
import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, cuda_image

app = modal.App("quinarylut-bench-v14-moe")


@app.function(
    image=cuda_image,
    gpu="L40S",
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def run_verify_and_bench() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from quinarylut.kernels.ops import (
        load_v14_moe_ext,
        pack_qtip_cb_int8,
        pack_v14_alt_block,
        v14_moe_routed_forward,
    )
    from quinarylut.quant.hadamard import block_hadamard_transform

    t0 = time.perf_counter()
    load_v14_moe_ext()
    VOLUME.commit()
    t_compile = time.perf_counter() - t0
    print(f"[COMPILED & COMMITTED qlut_v14_moe1] {t_compile:.1f}s", flush=True)

    dev = torch.device("cuda")
    torch.manual_seed(42)

    # Load universal Q=10 shared codebook
    cb_d = torch.load(f"{VOL_PATH}/qwen38_27b_v14/v14_cb_shared_q10.pt", map_location="cpu", weights_only=True)
    cb_f32 = (cb_d["cb_f32"] if isinstance(cb_d, dict) else cb_d).to(dev).float()
    cb_u32, cb_scale = pack_qtip_cb_int8(cb_f32)
    cb_u32 = cb_u32.to(dev)
    cb_q = torch.round(cb_f32 / cb_scale).clamp(-127.0, 127.0) * cb_scale  # exact int8-quantized CB

    E, H, inter, top_k = 256, 2048, 512, 8
    M_gu = 2 * inter
    nb_h, nb_i = H // 256, inter // 256

    def decode_syms_ref(syms_u8: torch.Tensor, rq: int) -> torch.Tensor:
        """Exact reference decode of [M, 128] alternating-pair symbols -> [M, 256] float32."""
        M = syms_u8.shape[0]
        s0 = rq // 2
        s1 = rq - s0
        m0 = (1 << s0) - 1
        m1 = (1 << s1) - 1
        st = torch.zeros(M, dtype=torch.int64, device=dev)
        out = torch.empty((M, 256), dtype=torch.float32, device=dev)
        for p in range(128):
            s = s0 if (p & 1) == 0 else s1
            m = m0 if (p & 1) == 0 else m1
            sym = syms_u8[:, p].to(torch.int64) & m
            u = (st << s) | sym
            st = u & 0xFF
            idx = ((u * 0x9E3779B1) & 0xFFFFFFFF) >> 22
            out[:, 2 * p : 2 * p + 2] = cb_q[idx]
        return out

    def make_packed_experts(E_: int, M_: int, K_: int, active_set: set[int]) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        nb = K_ // 256
        rates_pool = [6, 7, 8, 9, 10, 11, 12]
        blk_rates = torch.empty((E_, nb), dtype=torch.uint8, device=dev)
        blk_u2_off = torch.empty((E_, nb), dtype=torch.int64, device=dev)
        blk_scales = torch.empty((E_, nb, M_), dtype=torch.int8, device=dev)
        row_scale = torch.empty((E_, M_), dtype=torch.float16, device=dev)
        chunks = []
        ref_w: dict[int, torch.Tensor] = {}
        cur_u2 = 0
        num_tiles = M_ // 32

        # Pack exact symbols for active experts + fast random packed data for inactive experts (for realistic memory footprint)
        for e in range(E_):
            r_list = [rates_pool[(e * 3 + b) % len(rates_pool)] for b in range(nb)]
            blk_rates[e] = torch.tensor(r_list, dtype=torch.uint8, device=dev)
            sc_f = torch.rand((M_, nb), device=dev) * 0.08 + 0.01
            rmax = sc_f.amax(dim=1).clamp_min(1e-7)
            row_scale[e] = rmax.to(torch.float16)
            sc_i8 = torch.round((sc_f / rmax.unsqueeze(1)).clamp(-1, 1) * 127.0).to(torch.int8)
            blk_scales[e] = sc_i8.t().contiguous()
            if e in active_set:
                W_rot = torch.empty((M_, K_), dtype=torch.float32, device=dev)
                for b in range(nb):
                    rq = r_list[b]
                    s0, s1 = rq // 2, rq - (rq // 2)
                    syms = torch.empty((M_, 128), dtype=torch.uint8, device=dev)
                    syms[:, 0::2] = torch.randint(0, 1 << s0, (M_, 64), dtype=torch.uint8, device=dev)
                    syms[:, 1::2] = torch.randint(0, 1 << s1, (M_, 64), dtype=torch.uint8, device=dev)
                    blk_u2_off[e, b] = cur_u2
                    p = pack_v14_alt_block(syms, rq)
                    chunks.append(p.reshape(-1, 2))
                    cur_u2 += num_tiles * rq * 32
                    # Exact dequant with fp16 row_scale + int8 blk_scale
                    eff_sc = (sc_i8[:, b].float() * (row_scale[e].float() / 127.0)).unsqueeze(1)
                    W_rot[:, b * 256 : (b + 1) * 256] = decode_syms_ref(syms, rq) * eff_sc
                ref_w[e] = W_rot
            else:
                for b in range(nb):
                    rq = r_list[b]
                    blk_u2_off[e, b] = cur_u2
                    cur_u2 += num_tiles * rq * 32
                tot_u2 = sum(num_tiles * rq * 32 for rq in r_list)
                chunks.append(torch.randint(-2**31, 2**31 - 1, (tot_u2, 2), dtype=torch.int32, device=dev))
        packed_w2 = torch.cat(chunks, dim=0).contiguous()
        return {
            "packed_w2": packed_w2, "blk_u2_off": blk_u2_off,
            "blk_rates": blk_rates, "blk_scales": blk_scales, "row_scale": row_scale,
        }, ref_w

    active_ids = [0, 1, 2, 3, 4, 5, 6, 7, 13, 42, 99, 128, 200, 255]
    active_set = set(active_ids)
    gu, ref_gu = make_packed_experts(E, M_gu, H, active_set)
    dn, ref_dn = make_packed_experts(E, H, inter, active_set)

    # Test correctness across B=1, B=4, B=32 (both static g_moe and dynamic prefill path!) with col_perm!
    col_perm = torch.randperm(H, dtype=torch.int32, device=dev)
    sqnrs = {}
    for B_test in (1, 4, 32):
        x = torch.randn((B_test, H), dtype=torch.bfloat16, device=dev) * 0.5
        # Pick top_k from active_ids
        topk_ids = torch.tensor([[active_ids[(b * 3 + k) % len(active_ids)] for k in range(top_k)] for b in range(B_test)], dtype=torch.int32, device=dev)
        topk_w = F.softmax(torch.randn((B_test, top_k), device=dev), dim=-1).float()

        y_cuda = v14_moe_routed_forward(
            x, topk_ids, topk_w,
            gu["packed_w2"], gu["blk_u2_off"], gu["blk_rates"], gu["blk_scales"], gu["row_scale"],
            dn["packed_w2"], dn["blk_u2_off"], dn["blk_rates"], dn["blk_scales"], dn["row_scale"],
            cb_u32, cb_scale, col_perm=col_perm,
        )

        # PyTorch exact reference in rotated domain!
        x_rot = block_hadamard_transform(x.float()[:, col_perm.long()])
        y_ref = torch.zeros((B_test, H), dtype=torch.float32, device=dev)
        for b in range(B_test):
            for k in range(top_k):
                eid = int(topk_ids[b, k].item())
                w = float(topk_w[b, k].item())
                gu_out = (x_rot[b : b + 1] @ ref_gu[eid].t()).to(torch.bfloat16).float()
                g, u = gu_out[:, :inter], gu_out[:, inter:]
                z = F.silu(g) * u
                z_rot = block_hadamard_transform(z)
                dn_out = z_rot @ ref_dn[eid].t()
                y_ref[b] += w * dn_out[0]
        err = (y_cuda.float() - y_ref).pow(2).mean().item()
        sig = y_ref.pow(2).mean().item()
        sqnr = 10.0 * float(torch.log10(torch.tensor(sig / max(err, 1e-12))).item())
        sqnrs[f"B{B_test}"] = round(sqnr, 2)
        print(f"[VERIFY B={B_test}] SQNR = {sqnr:.2f} dB (max_abs={float((y_cuda.float() - y_ref).abs().max()):.4f})", flush=True)

    # Cold-L2 benchmark for 1 layer and extrapolated 40 layers at B=1!
    x1 = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    ids1 = torch.randint(0, E, (1, top_k), dtype=torch.int32, device=dev)
    w1 = torch.full((1, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    for _ in range(10):
        v14_moe_routed_forward(
            x1, ids1, w1,
            gu["packed_w2"], gu["blk_u2_off"], gu["blk_rates"], gu["blk_scales"], gu["row_scale"],
            dn["packed_w2"], dn["blk_u2_off"], dn["blk_rates"], dn["blk_scales"], dn["row_scale"],
            cb_u32, cb_scale, col_perm=col_perm,
        )
    torch.cuda.synchronize()
    times_us = []
    for it in range(60):
        l2_flush.zero_()
        ids_cur = torch.randint(0, E, (1, top_k), dtype=torch.int32, device=dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        v14_moe_routed_forward(
            x1, ids_cur, w1,
            gu["packed_w2"], gu["blk_u2_off"], gu["blk_rates"], gu["blk_scales"], gu["row_scale"],
            dn["packed_w2"], dn["blk_u2_off"], dn["blk_rates"], dn["blk_scales"], dn["row_scale"],
            cb_u32, cb_scale, col_perm=col_perm,
        )
        e1.record()
        torch.cuda.synchronize()
        times_us.append(e0.elapsed_time(e1) * 1000.0)
    med_us = sorted(times_us)[len(times_us) // 2]
    layer40_ms = med_us * 40.0 / 1000.0
    layer_bytes = (gu["packed_w2"].numel() * 4 + dn["packed_w2"].numel() * 4) / (1024**2)
    print(f"[BENCH L40S B=1 Top-8 Cold-L2] 1-layer={med_us:.1f} us -> 40-layers={layer40_ms:.2f} ms | 256-exp weight={layer_bytes:.1f} MiB/layer ({layer_bytes*40/1024:.2f} GiB total)", flush=True)
    return {"compile_s": round(t_compile, 1), "sqnr_db": sqnrs, "l40s_1layer_us": round(med_us, 1), "l40s_40layer_ms": round(layer40_ms, 2)}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run_verify_and_bench.remote(), indent=2))
