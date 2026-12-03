"""Zero-Huffman 3.000 BPW Symmetric 8-Level INT3 ({-7,-5,-3,-1,+1,+3,+5,+7}) packer & Full-H quantizer.

Layout: warp-striped `[M_pad // 32, K_pad // 32, 3, 32]` uint32_t (100% coalesced 128B loads).
Every 3 uint32_t words pack 32 3-bit unsigned codes `u in {0..7}` (= 8 exact __dp4a quads)
unpacking in just 15 bitwise ops with ZERO LUT and ZERO shared memory bank conflicts!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from quinarylut.quant.huffman import WARP_M

try:
    import torch
    from quinarylut.quant.quinary import (
        HessianFactors,
        compute_full_hessian_svd,
        dequantize_uv,
        quantize_uv_int8,
    )
except ImportError:
    torch = None  # type: ignore[assignment]
    HessianFactors = Any  # type: ignore[assignment,misc]


def pack_int3_warp_striped(U_codes: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pack uint8 codes `u in {0..7}` `[M, K]` into uint4-aligned warp-striped `[M_pad//32, K_pad//128, 3, 32, 4]`.

    Each 128-col half = 4 consecutive 32-col groups packed as 4 contiguous uint32 (= 1 uint4 per plane per lane),
    enabling 100% coalesced 512B warp LDG.E.128 vector loads (3x uint4 = 128 weights/lane = 3.0000 BPW!).

    Within each 32-weight group (8 quads q0..q7, each quad = 4 consecutive columns in byte lanes 0..3):
      p0 = q0 | (q1 << 3) | ((q2 & 3) << 6)
      p1 = q3 | (q4 << 3) | ((q5 & 3) << 6)
      p2 = q6 | (q7 << 3) | (((q2 >> 2) & 1) << 6) | (((q5 >> 2) & 1) << 7)
    """
    if U_codes.ndim != 2:
        raise ValueError(f"Expected 2D [M, K], got {U_codes.shape}")
    M, K = U_codes.shape
    M_pad = ((M + WARP_M - 1) // WARP_M) * WARP_M
    K_pad = ((K + 255) // 256) * 256
    if M_pad != M or K_pad != K:
        U = np.pad(U_codes, ((0, M_pad - M), (0, K_pad - K)), constant_values=3).astype(np.uint8)
    else:
        U = np.ascontiguousarray(U_codes, dtype=np.uint8)

    num_tiles = M_pad // WARP_M
    num_h128 = K_pad // 128
    # Reshape to [num_tiles, 32 (lane), num_h128, 4 (g_in_h), 8 (quad), 4 (byte)]
    q = U.reshape(num_tiles, WARP_M, num_h128, 4, 8, 4).astype(np.uint32)
    # Pack each quad's 4 bytes into lanes 0, 8, 16, 24 of a uint32
    qw = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)  # [tiles, 32, h128, 4, 8]

    q0, q1, q2, q3 = qw[..., 0], qw[..., 1], qw[..., 2], qw[..., 3]
    q4, q5, q6, q7 = qw[..., 4], qw[..., 5], qw[..., 6], qw[..., 7]

    p0 = q0 | (q1 << 3) | ((q2 & 0x03030303) << 6)
    p1 = q3 | (q4 << 3) | ((q5 & 0x03030303) << 6)
    p2 = q6 | (q7 << 3) | (((q2 >> 2) & 0x01010101) << 6) | (((q5 >> 2) & 0x01010101) << 7)

    # Stack planes and transpose to [num_tiles, num_h128, 3 (plane), 32 (lane), 4 (uint4 lanes)]
    packed = np.stack([p0, p1, p2], axis=3).transpose(0, 2, 3, 1, 4)
    return np.ascontiguousarray(packed, dtype=np.uint32), M_pad, K_pad


def pack_int3_v11(U_codes: np.ndarray) -> tuple[np.ndarray, int, int]:
    """v11 Sequential GDDR6 layout: [K_pad//256, M_pad//32, 2 (half), 3 (plane), 32 (lane), 4 (xyzw)] uint32."""
    p_old, M_pad, K_pad = pack_int3_warp_striped(U_codes)  # [tiles, num_h128, 3, 32, 4]
    num_tiles = M_pad // WARP_M
    num_blk256 = K_pad // 256
    p5 = p_old.reshape(num_tiles, num_blk256, 2, 3, WARP_M, 4)
    return np.ascontiguousarray(p5.transpose(1, 0, 2, 3, 4, 5)), M_pad, K_pad


def pack_int3_scales_v11(scales_f16: np.ndarray, M_pad: int, K_pad: int) -> np.ndarray:
    """Transpose FP16 [M, num_blk256] scales into coalesced [num_blk256, M_pad] fp16."""
    M, G = scales_f16.shape
    num_blk256 = K_pad // 256
    sc = scales_f16.astype(np.float16)
    if G < num_blk256:
        sc = np.pad(sc, ((0, 0), (0, num_blk256 - G)), constant_values=0.0)
    if M_pad > M:
        sc = np.pad(sc, ((0, M_pad - M), (0, 0)), constant_values=0.0)
    return np.ascontiguousarray(sc.transpose(1, 0), dtype=np.float16)


def unpack_int3_warp_striped(packed: np.ndarray, M: int, K: int) -> np.ndarray:
    """Bit-exact CPU reference unpacker matching the v8 uint4 CUDA 15-op unpack."""
    num_tiles, num_h128, _, _, _ = packed.shape
    # [tiles, h128, 3, 32, 4] -> [tiles, 32, h128, 4, 3]
    p = packed.transpose(0, 3, 1, 4, 2)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    m3 = np.uint32(0x07070707)
    q0 = p0 & m3
    q1 = (p0 >> 3) & m3
    q2 = ((p0 >> 6) & 0x03030303) | ((p2 >> 4) & 0x04040404)
    q3 = p1 & m3
    q4 = (p1 >> 3) & m3
    q5 = ((p1 >> 6) & 0x03030303) | ((p2 >> 5) & 0x04040404)
    q6 = p2 & m3
    q7 = (p2 >> 3) & m3

    qw = np.stack([q0, q1, q2, q3, q4, q5, q6, q7], axis=-1)  # [tiles, 32, h128, 4, 8]
    b0 = (qw & 0xFF).astype(np.uint8)
    b1 = ((qw >> 8) & 0xFF).astype(np.uint8)
    b2 = ((qw >> 16) & 0xFF).astype(np.uint8)
    b3 = ((qw >> 24) & 0xFF).astype(np.uint8)
    out = np.stack([b0, b1, b2, b3], axis=-1).reshape(num_tiles * WARP_M, num_h128 * 128)
    return np.ascontiguousarray(out[:M, :K])


@dataclass
class Int3QuantResult:
    U_codes: torch.Tensor        # [M, K] uint8 in {0..7}, representing (2*u - 7) in {-7,-5,-3,-1,+1,+3,+5,+7}
    scales: torch.Tensor         # [M, K // group_k] float16 (actual multiplier for 2*u - 7)
    U: torch.Tensor              # [M, R] int8
    V: torch.Tensor              # [R, K] int8
    u_scale: torch.Tensor        # [M] float16
    v_scale: torch.Tensor        # [R] float16
    group_k: int
    rank: int
    sqnr_db: float
    weighted_sqnr_db: float


def quantize_linear_int3(
    W_rot: torch.Tensor,
    h_factors: HessianFactors,
    *,
    group_k: int = 256,
    rank: int = 32,
    n_iters: int = 2,
    clip_grid_steps: int = 9,
) -> Int3QuantResult:
    """Full-Hessian SVD + Curvature-Optimal Symmetric 8-Level INT3 ({-7,-5,-3,-1,+1,+3,+5,+7}) + Full-H Scale Refit."""
    M, K = W_rot.shape
    device = W_rot.device
    W_f = W_rot.to(torch.float32)
    L_chol = h_factors.L_chol.to(device=device, dtype=torch.float32)
    U_gptq = h_factors.U_gptq.to(device=device, dtype=torch.float32)
    H_d = h_factors.get_H_d(device)
    u_diag = torch.diag(U_gptq).clamp_min(1e-12)
    curv = 1.0 / (u_diag * u_diag)
    curv_norm = curv / curv.mean().clamp_min(1e-12)
    G = K // group_k

    # Initial Full-H INT8 SVD
    if rank > 0:
        U_f, V_f = compute_full_hessian_svd(W_f, L_chol, rank=rank, niter=2)
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f, V_f)
        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
        UV = U_dq @ V_dq
    else:
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(
            torch.empty((M, 0), device=device), torch.empty((0, K), device=device)
        )
        UV = torch.zeros_like(W_f)

    U_codes = torch.zeros((M, K), dtype=torch.uint8, device=device)
    scales_fp16 = torch.ones((M, G), dtype=torch.float16, device=device)

    for it in range(n_iters):
        target = W_f - UV
        W_g = target.reshape(M, G, group_k)
        C_g = curv_norm.reshape(1, G, group_k)

        # Find optimal clipping scale per group minimizing curvature-weighted MSE on {-7,-5,-3,-1,+1,+3,+5,+7}
        w_max = W_g.abs().amax(dim=-1).clamp_min(1e-7)  # [M, G]
        best_err = torch.full((M, G), float("inf"), device=device)
        best_sc = w_max / 7.0
        for s_idx in range(clip_grid_steps):
            shrink = 0.65 + 0.35 * (s_idx / max(1, clip_grid_steps - 1))
            sc_try = (w_max * shrink / 7.0).clamp(1e-7, 65504.0)
            # Mid-riser quantization: q = 2*u - 7, u = clamp(floor(w/(2*sc) + 4), 0, 7)
            u_try = torch.floor(W_g / (2.0 * sc_try.unsqueeze(-1)) + 4.0).clamp(0.0, 7.0)
            q_try = 2.0 * u_try - 7.0
            err_try = (C_g * (W_g - q_try * sc_try.unsqueeze(-1)).pow(2)).sum(dim=-1)
            better = err_try < best_err
            best_err = torch.where(better, err_try, best_err)
            best_sc = torch.where(better, sc_try, best_sc)

        # Refine scale & codes via 2 alternating closed-form curvature-LS steps
        sc = best_sc
        for _ in range(2):
            u_f = torch.floor(W_g / (2.0 * sc.unsqueeze(-1)) + 4.0).clamp(0.0, 7.0)
            q_f = 2.0 * u_f - 7.0
            num = (C_g * W_g * q_f).sum(dim=-1)
            den = (C_g * q_f * q_f).sum(dim=-1).clamp_min(1e-12)
            sc = (num / den).clamp(1e-7, 65504.0)

        # Block-64 CUDA GPTQ error feedback on symmetric 8-level grid
        from quinarylut.quant.gptq_cuda import gptq_int3_block64_step

        W_work = target.clone()
        U_out = torch.empty((M, K), dtype=torch.uint8, device=device)
        inv_d_all = 1.0 / u_diag
        sc_cont = sc.contiguous()
        for b0 in range(0, K, 64):
            b1 = min(K, b0 + 64)
            U_blk_codes, Err = gptq_int3_block64_step(
                W_work[:, b0:b1],
                U_gptq[b0:b1, b0:b1],
                sc_cont,
                inv_d_all[b0:b1],
                b0,
                group_k,
            )
            U_out[:, b0:b1] = U_blk_codes
            if b1 < K:
                W_work[:, b1:].addmm_(Err, U_gptq[b0:b1, b1:], beta=1.0, alpha=-1.0)

        U_codes = U_out
        scales_fp16 = sc.clamp(0.0, 65504.0).to(torch.float16)

        # Exact Full-Hessian Closed-Form Scale Refit with monotonic row guard!
        Q_val = 2.0 * U_codes.to(torch.float32) - 7.0
        Q_3 = Q_val.reshape(M, G, group_k)
        A = torch.empty((M, G, G), dtype=torch.float32, device=device)
        b = torch.empty((M, G), dtype=torch.float32, device=device)
        for g1 in range(G):
            c0 = g1 * group_k
            QH = Q_3[:, g1, :] @ H_d[c0 : c0 + group_k, :]
            b[:, g1] = (QH * target).sum(dim=1)
            A[:, g1, :] = (QH.reshape(M, G, group_k) * Q_3).sum(dim=2)
        A = 0.5 * (A + A.transpose(1, 2))
        diag_A = torch.diagonal(A, dim1=1, dim2=2)
        A_reg = A + torch.diag_embed(diag_A * 1e-5 + 1e-7)
        try:
            a_sol = torch.linalg.solve(A_reg, b.unsqueeze(-1)).squeeze(-1).clamp(0.0, 65504.0).to(torch.float16)
            af, ao = a_sol.to(torch.float32), scales_fp16.to(torch.float32)
            obj_n = (af * torch.bmm(A, af.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * af).sum(1)
            obj_o = (ao * torch.bmm(A, ao.unsqueeze(-1)).squeeze(-1)).sum(1) - 2.0 * (b * ao).sum(1)
            scales_fp16 = torch.where(((obj_n < obj_o) & torch.isfinite(obj_n)).unsqueeze(1), a_sol, scales_fp16)
        except RuntimeError:
            pass

        W_q = Q_val * scales_fp16.to(torch.float32).repeat_interleave(group_k, dim=1)
        if rank > 0:
            U_f, V_f = compute_full_hessian_svd(W_f - W_q, L_chol, rank=rank, niter=2, seed=it + 1)
            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f, V_f)
            U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
            UV = U_dq @ V_dq

    W_hat = (2.0 * U_codes.to(torch.float32) - 7.0) * scales_fp16.to(torch.float32).repeat_interleave(group_k, dim=1) + UV
    err = W_f - W_hat
    sqnr = 10.0 * math.log10(max(float((W_f * W_f).mean().item()), 1e-12) / max(float((err * err).mean().item()), 1e-12))
    wL, eL = W_f @ L_chol, err @ L_chol
    wsqnr = 10.0 * math.log10(max(float((wL * wL).mean().item()), 1e-12) / max(float((eL * eL).mean().item()), 1e-12))
    return Int3QuantResult(
        U_codes=U_codes,
        scales=scales_fp16.contiguous(),
        U=U_q,
        V=V_q,
        u_scale=u_sc,
        v_scale=v_sc,
        group_k=group_k,
        rank=rank,
        sqnr_db=sqnr,
        weighted_sqnr_db=wsqnr,
    )
