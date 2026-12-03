"""Full-Hessian Cholesky SVD + Per-Block Adaptive Block-128 GPTQ for Ternary & Quinary weights.

Key design (validated on Modal L4):
- 5-level ratio-tuned integer alphabet `{-k, -m, 0, +m, +k}` (e.g. `{-2,-1,0,+1,+2}` or
  `{-9,-4,0,+4,+9}` for ratio=2.25, `{-5,-2,0,+2,+5}` for ratio=2.50) -> single CUDA `__dp4a`.
- Per-block adaptive OBS-curvature quantile locking `(p0, p2)` inside Block-128 GPTQ:
  prevents GPTQ error feedback from exploding `p2` or collapsing `p0`, and eliminates
  ECSQ dead-codebook collapse on outer levels `+-2`.
- Closed-form post-GPTQ per-group scale refit + final Full-Hessian INT8 SVD residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from quinarylut.quant.gptq_cuda import gptq_block64_step

QuantMode = Literal["ternary", "quinary"]


@dataclass
class HessianFactors:
    L_chol: torch.Tensor   # Lower-triangular: L_chol @ L_chol.T == H_d
    U_gptq: torch.Tensor   # Upper-triangular: U_gptq.T @ U_gptq == H_d^{-1}
    h_diag: torch.Tensor   # [K] diagonal of original H
    damp_frac: float
    H_d: torch.Tensor | None = None  # Lazily cached L_chol @ L_chol.T

    def get_H_d(self, device: torch.device) -> torch.Tensor:
        if self.H_d is None or self.H_d.device != device:
            L = self.L_chol.to(device=device, dtype=torch.float32)
            self.H_d = L @ L.t()
        return self.H_d


@dataclass
class QuantResult:
    Q_idx: torch.Tensor          # [M, K] int8 canonical indices in {-2,-1,0,+1,+2}
    scales: torch.Tensor         # [M, K // group_k] float16
    U: torch.Tensor              # [M, R] int8
    V: torch.Tensor              # [R, K] int8
    u_scale: torch.Tensor | None # [M] float16
    v_scale: torch.Tensor | None # [R] float16
    mode: QuantMode
    ratio: float
    group_k: int
    rank: int
    entropy_bpw: float
    p0: float
    p2: float
    sqnr_db: float
    weighted_sqnr_db: float


def quantize_uv_int8(
    U: torch.Tensor,
    V: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row INT8 U + per-rank INT8 V (~39 dB SVD compression)."""
    M, R = U.shape
    _, K = V.shape
    device = U.device
    if R == 0:
        return (
            torch.empty((M, 0), dtype=torch.int8, device=device),
            torch.empty((0, K), dtype=torch.int8, device=device),
            torch.empty((M,), dtype=torch.float16, device=device),
            torch.empty((0,), dtype=torch.float16, device=device),
        )
    U_f = U.to(torch.float32)
    V_f = V.to(torch.float32)
    u_sc = (U_f.abs().amax(dim=1) / 127.0).clamp(1e-7, 65504.0).to(torch.float16)
    v_sc = (V_f.abs().amax(dim=1) / 127.0).clamp(1e-7, 65504.0).to(torch.float16)
    U_q = torch.round(U_f / u_sc.to(torch.float32).unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    V_q = torch.round(V_f / v_sc.to(torch.float32).unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return U_q, V_q, u_sc.contiguous(), v_sc.contiguous()


def dequantize_uv(
    U: torch.Tensor,
    V: torch.Tensor,
    u_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    U_f = U.to(torch.float32)
    V_f = V.to(torch.float32)
    if u_scale is not None and U.shape[1] > 0:
        U_f = U_f * u_scale.to(device=U.device, dtype=torch.float32).unsqueeze(1)
    if v_scale is not None and V.shape[0] > 0:
        V_f = V_f * v_scale.to(device=V.device, dtype=torch.float32).unsqueeze(1)
    return U_f, V_f


def prepare_full_hessian_factors(
    H_full: torch.Tensor,
    *,
    damp_frac: float = 0.01,
) -> HessianFactors:
    K = H_full.shape[0]
    device = H_full.device
    H_sym = 0.5 * (H_full.to(torch.float32) + H_full.to(torch.float32).t())
    h_diag = torch.diag(H_sym).clamp_min(0.0).clone()
    mean_diag = float(h_diag.mean().item())
    if mean_diag <= 0.0:
        eye = torch.eye(K, dtype=torch.float32, device=device)
        return HessianFactors(eye, eye, torch.ones(K, device=device), 1.0)

    H_norm = H_sym / mean_diag
    diag_idx = torch.arange(K, device=device)
    for df in (damp_frac, max(damp_frac * 5.0, 0.05), 0.10, 0.25, 0.50):
        H_d = H_norm.clone()
        H_d[diag_idx, diag_idx] += df
        try:
            L = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L)
            H_inv = 0.5 * (H_inv + H_inv.t())
            U_g = torch.linalg.cholesky(H_inv, upper=True)
            return HessianFactors(L_chol=L, U_gptq=U_g, h_diag=h_diag, damp_frac=df)
        except RuntimeError:
            continue

    eye = torch.eye(K, dtype=torch.float32, device=device)
    return HessianFactors(eye, eye, h_diag, 1.0)


def compute_full_hessian_svd(
    residual: torch.Tensor,
    L_chol: torch.Tensor,
    rank: int,
    *,
    niter: int = 2,
    oversample: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute full-Hessian weighted rank-R SVD minimizing ||(E - U V) L_chol||_F."""
    M, K = residual.shape
    device = residual.device
    if rank <= 0:
        return (
            torch.empty((M, 0), dtype=torch.float32, device=device),
            torch.empty((0, K), dtype=torch.float32, device=device),
        )
    eff_rank = min(rank, M, K)
    E_f = residual.to(torch.float32)
    L_f = L_chol.to(device=device, dtype=torch.float32)
    E_H = E_f @ L_f

    if (min(M, K) <= 2 * eff_rank + 32) or (M * K <= 262_144):
        U_full, S_full, Vh_full = torch.linalg.svd(E_H, full_matrices=False)
        U_r, S_r, Vh_r = U_full[:, :eff_rank], S_full[:eff_rank], Vh_full[:eff_rank, :]
    else:
        q = min(eff_rank + oversample, M, K)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        omega = torch.randn((K, q), generator=gen, dtype=torch.float32).to(device)
        Q, _ = torch.linalg.qr(E_H @ omega, mode="reduced")
        for _ in range(niter):
            Z, _ = torch.linalg.qr(E_H.T @ Q, mode="reduced")
            Q, _ = torch.linalg.qr(E_H @ Z, mode="reduced")
        Ub, S_b, Vh_b = torch.linalg.svd(Q.T @ E_H, full_matrices=False)
        U_r, S_r, Vh_r = Q @ Ub[:, :eff_rank], S_b[:eff_rank], Vh_b[:eff_rank, :]

    V_raw = torch.linalg.solve_triangular(L_f.t(), Vh_r.t(), upper=True).t()
    s_sqrt = torch.sqrt(S_r.clamp_min(0.0))
    U_f = U_r * s_sqrt.unsqueeze(0)
    V_f = V_raw * s_sqrt.unsqueeze(1)

    u_max = U_f.abs().amax(dim=0).clamp_min(1e-12)
    v_max = V_f.abs().amax(dim=1).clamp_min(1e-12)
    bal = torch.sqrt(v_max / u_max)
    U_f = U_f * bal.unsqueeze(0)
    V_f = V_f / bal.unsqueeze(1)

    if eff_rank < rank:
        U_pad = torch.zeros((M, rank), dtype=torch.float32, device=device)
        V_pad = torch.zeros((rank, K), dtype=torch.float32, device=device)
        U_pad[:, :eff_rank] = U_f
        V_pad[:eff_rank, :] = V_f
        return U_pad, V_pad
    return U_f, V_f


def _index_to_level_value(Q_idx: torch.Tensor, ratio: float) -> torch.Tensor:
    q = Q_idx.to(torch.float32)
    if abs(ratio - 2.0) < 1e-6:
        return q
    out = q.clone()
    out[Q_idx == 2] = ratio
    out[Q_idx == -2] = -ratio
    return out


def _safe_quantile(x_flat: torch.Tensor, q: float, max_samples: int = 524_288) -> float:
    n = x_flat.numel()
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(x_flat.min().item())
    if q >= 1.0:
        return float(x_flat.max().item())
    sample = x_flat[:: max(1, n // max_samples)] if n > max_samples else x_flat
    k = max(1, min(sample.numel(), int(round(q * (sample.numel() - 1))) + 1))
    return float(torch.kthvalue(sample, k).values.item())


def _entropy_from_indices(Q_idx: torch.Tensor, mode: QuantMode) -> tuple[float, float, float]:
    n = float(Q_idx.numel())
    if n == 0:
        return 0.0, 1.0, 0.0
    c0 = float((Q_idx == 0).sum().item())
    c1p = float((Q_idx == 1).sum().item())
    if mode == "ternary":
        c1m = max(0.0, n - c0 - c1p)
        probs = (c0 / n, c1p / n, c1m / n)
        p2 = 0.0
    else:
        c1m = float((Q_idx == -1).sum().item())
        c2p = float((Q_idx == 2).sum().item())
        c2m = max(0.0, n - c0 - c1p - c1m - c2p)
        probs = (c0 / n, c1p / n, c1m / n, c2p / n, c2m / n)
        p2 = (c2p + c2m) / n
    ent = -sum(p * math.log2(p) for p in probs if p > 0.0)
    return ent, c0 / n, p2


def _init_scales_adaptive(
    target: torch.Tensor,
    curv_norm: torch.Tensor,
    *,
    mode: QuantMode,
    ratio: float,
    group_k: int,
    target_p0: float,
    target_p2: float,
    inner_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Iterative OBS-curvature-weighted scale & level solver with exact (p0, p2) locking."""
    M, K = target.shape
    G = K // group_k
    W_g = target.reshape(M, G, group_k)
    abs_W = W_g.abs()
    C_g = curv_norm.reshape(1, G, group_k)

    # Start with per-group curvature-weighted magnitude quantile for clean initial scale
    # Benefit score proxy: sqrt(curv) * |w|
    score = torch.sqrt(C_g) * abs_W
    s_th01 = _safe_quantile(score.reshape(-1), target_p0)
    is_nz = score > s_th01
    if mode == "quinary" and target_p2 > 0.0:
        s_th12 = max(s_th01, _safe_quantile(score.reshape(-1), 1.0 - target_p2))
        is_2 = score > s_th12
        q_abs = torch.where(is_2, torch.tensor(2, dtype=torch.int8, device=target.device), is_nz.to(torch.int8))
    else:
        q_abs = is_nz.to(torch.int8)

    Q_g = torch.where(W_g >= 0.0, q_abs, -q_abs)
    qv = _index_to_level_value(Q_g, ratio)
    num = (C_g * W_g * qv).sum(dim=-1)
    den = (C_g * qv * qv).sum(dim=-1)
    alpha = torch.where(den > 1e-12, (num / den.clamp_min(1e-12)).clamp(1e-6, 65504.0), torch.zeros_like(num))

    # Refine (Q_g, alpha) jointly using exact OBS curvature benefit of 0->1 and 1->ratio
    for _ in range(inner_iters):
        a3 = alpha.unsqueeze(-1)
        ben01 = C_g * a3 * (2.0 * abs_W - a3)
        lam01 = max(0.0, _safe_quantile(ben01.reshape(-1), target_p0))
        is_nz = (ben01 > lam01) & (a3 > 0.0)

        if mode == "quinary" and target_p2 > 0.0:
            ben12 = C_g * a3 * (ratio - 1.0) * (2.0 * abs_W - (ratio + 1.0) * a3)
            lam12 = max(0.0, _safe_quantile(ben12.reshape(-1), 1.0 - target_p2))
            is_2 = is_nz & (ben12 > lam12)
            q_abs = torch.where(is_2, torch.tensor(2, dtype=torch.int8, device=target.device), is_nz.to(torch.int8))
        else:
            q_abs = is_nz.to(torch.int8)

        Q_g = torch.where(W_g >= 0.0, q_abs, -q_abs)
        qv = _index_to_level_value(Q_g, ratio)
        num = (C_g * W_g * qv).sum(dim=-1)
        den = (C_g * qv * qv).sum(dim=-1)
        alpha = torch.where(den > 1e-12, (num / den.clamp_min(1e-12)).clamp(1e-6, 65504.0), alpha)

    return Q_g.reshape(M, K).contiguous(), alpha.clamp(0.0, 65504.0).to(torch.float16).contiguous()


def refit_scales_full_hessian(
    target: torch.Tensor,
    Q_idx: torch.Tensor,
    old_scales: torch.Tensor,
    H_d: torch.Tensor,
    *,
    ratio: float,
    group_k: int,
) -> torch.Tensor:
    """Closed-form exact Full-Hessian per-group scale refit with monotonic row guard.

    Solves min_{a_m >= 0} (t_m - sum_g a_{m,g} q_{m,g})^T H_d (t_m - sum_g a_{m,g} q_{m,g})
    simultaneously across all rows m in O(1) GPU milliseconds, keeping old_scales on any row
    where FP16 quantization or clamping would not improve the exact quadratic objective.
    """
    M, K = target.shape
    G = K // group_k
    device = target.device

    Q_val = _index_to_level_value(Q_idx, ratio)
    Q_3 = Q_val.reshape(M, G, group_k)
    A = torch.empty((M, G, G), dtype=torch.float32, device=device)
    b = torch.empty((M, G), dtype=torch.float32, device=device)

    for g1 in range(G):
        c0 = g1 * group_k
        c1 = c0 + group_k
        QH = Q_3[:, g1, :] @ H_d[c0:c1, :]  # [M, K]
        b[:, g1] = (QH * target).sum(dim=1)
        A[:, g1, :] = (QH.reshape(M, G, group_k) * Q_3).sum(dim=2)

    A = 0.5 * (A + A.transpose(1, 2))
    diag_A = torch.diagonal(A, dim1=1, dim2=2)
    zero_grp = diag_A <= 1e-12
    mask_nz = (~zero_grp).to(torch.float32)

    A_reg = A * (mask_nz.unsqueeze(2) * mask_nz.unsqueeze(1)) + torch.diag_embed(
        torch.where(zero_grp, torch.ones_like(diag_A), diag_A * 1e-5 + 1e-7)
    )
    b_reg = b * mask_nz

    try:
        a_sol = torch.linalg.solve(A_reg, b_reg.unsqueeze(-1)).squeeze(-1)
    except RuntimeError:
        return old_scales

    a_new_fp16 = a_sol.clamp(0.0, 65504.0).to(torch.float16)
    a_new_f = a_new_fp16.to(torch.float32)
    a_old_f = old_scales.to(torch.float32)

    # Exact quadratic objective delta using already-computed A and b (zero extra GEMMs!)
    obj_new = (a_new_f * torch.bmm(A, a_new_f.unsqueeze(-1)).squeeze(-1)).sum(dim=1) - 2.0 * (b * a_new_f).sum(dim=1)
    obj_old = (a_old_f * torch.bmm(A, a_old_f.unsqueeze(-1)).squeeze(-1)).sum(dim=1) - 2.0 * (b * a_old_f).sum(dim=1)
    better = (obj_new < obj_old) & torch.isfinite(obj_new)
    return torch.where(better.unsqueeze(1), a_new_fp16, old_scales).contiguous()


def _adaptive_gptq_step(
    target: torch.Tensor,
    U_gptq: torch.Tensor,
    *,
    mode: QuantMode,
    ratio: float,
    group_k: int,
    target_p0: float,
    target_p2: float,
    block_size: int = 64,
    run_gptq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-block adaptive OBS-curvature Block-64 CUDA GPTQ for Ternary or Quinary."""
    M, K = target.shape
    device = target.device
    U_g = U_gptq.to(device=device, dtype=torch.float32)
    u_diag = torch.diag(U_g).clamp_min(1e-12)
    inv_d_all = 1.0 / u_diag
    curv = inv_d_all * inv_d_all
    curv_norm = curv / curv.mean().clamp_min(1e-12)

    Q_init, scales_fp16 = _init_scales_adaptive(
        target, curv_norm, mode=mode, ratio=ratio, group_k=group_k,
        target_p0=target_p0, target_p2=target_p2, inner_iters=3,
    )
    if not run_gptq:
        return Q_init, scales_fp16

    scales_f = scales_fp16.to(torch.float32).contiguous()
    W_work = target.clone()
    Q_out = torch.zeros((M, K), dtype=torch.int8, device=device)

    for b0 in range(0, K, block_size):
        b1 = min(K, b0 + block_size)
        bw = b1 - b0
        W_blk = W_work[:, b0:b1].contiguous()
        U_blk = U_g[b0:b1, b0:b1]
        c_blk = curv_norm[b0:b1]

        g_start, g_end = b0 // group_k, (b1 - 1) // group_k
        if g_start == g_end:
            a_blk = scales_f[:, g_start : g_start + 1]
        else:
            a_blk = scales_f[:, torch.arange(b0, b1, device=device) // group_k]

        # Recompute adaptive OBS thresholds ON THIS POST-FEEDBACK BLOCK so (p0, p2) NEVER drift!
        abs_blk = W_blk.abs()
        ben01_blk = c_blk.unsqueeze(0) * a_blk * (2.0 * abs_blk - a_blk)
        lam01_blk = max(0.0, _safe_quantile(ben01_blk.reshape(-1), target_p0))
        ac_blk = (a_blk * c_blk.unsqueeze(0)).clamp_min(1e-30)
        tau01_blk = torch.where(
            a_blk > 0.0,
            0.5 * (a_blk + lam01_blk / ac_blk),
            torch.full_like(W_blk, float("inf")),
        )

        if mode == "quinary" and target_p2 > 0.0:
            ben12_blk = c_blk.unsqueeze(0) * a_blk * (ratio - 1.0) * (2.0 * abs_blk - (ratio + 1.0) * a_blk)
            lam12_blk = max(0.0, _safe_quantile(ben12_blk.reshape(-1), 1.0 - target_p2))
            tau12_blk = torch.where(
                a_blk > 0.0,
                0.5 * ((ratio + 1.0) * a_blk + lam12_blk / ((ratio - 1.0) * ac_blk)),
                torch.full_like(W_blk, float("inf")),
            )
            tau12_blk = torch.maximum(tau12_blk, tau01_blk)
        else:
            tau12_blk = None

        Q_blk, Err = gptq_block64_step(
            W_blk=W_blk,
            U_blk=U_blk,
            scales_f=scales_f,
            tau01_blk=tau01_blk,
            tau12_blk=tau12_blk,
            inv_d_blk=inv_d_all[b0:b1],
            b0=b0,
            group_k=group_k,
            ratio=ratio,
        )

        Q_out[:, b0:b1] = Q_blk
        if b1 < K:
            W_work[:, b1:].addmm_(Err, U_g[b0:b1, b1:], beta=1.0, alpha=-1.0)

    return Q_out.contiguous(), scales_fp16.contiguous()


def quantize_linear_layer(
    W_rot: torch.Tensor,
    h_factors: HessianFactors,
    *,
    mode: QuantMode = "quinary",
    target_p0: float = 0.78,
    target_p2: float = 0.04,
    ratio: float = 2.25,
    group_k: int = 1024,
    rank: int = 32,
    n_iters: int = 2,
    gptq_block_size: int = 64,
    refit_scales: bool = True,
) -> QuantResult:
    """Alternating Full-Hessian INT8 SVD + Fused Block-64 CUDA GPTQ + Full-H Scale Refit."""
    M, K = W_rot.shape
    device = W_rot.device
    W_f = W_rot.to(torch.float32)
    L_chol = h_factors.L_chol.to(device=device, dtype=torch.float32)
    U_gptq = h_factors.U_gptq.to(device=device, dtype=torch.float32)
    H_d = h_factors.get_H_d(device) if refit_scales else None
    eff_group_k = group_k if (K % group_k == 0) else (512 if K % 512 == 0 else 256)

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

    Q_idx = torch.zeros((M, K), dtype=torch.int8, device=device)
    scales_fp16 = torch.ones((M, K // eff_group_k), dtype=torch.float16, device=device)

    for it in range(n_iters):
        target = W_f - UV
        Q_idx, scales_fp16 = _adaptive_gptq_step(
            target,
            U_gptq,
            mode=mode,
            ratio=ratio,
            group_k=eff_group_k,
            target_p0=target_p0,
            target_p2=target_p2 if mode == "quinary" else 0.0,
            block_size=gptq_block_size,
            run_gptq=True,
        )
        if refit_scales and H_d is not None:
            scales_fp16 = refit_scales_full_hessian(
                target,
                Q_idx,
                scales_fp16,
                H_d,
                ratio=ratio,
                group_k=eff_group_k,
            )
        W_q = _index_to_level_value(Q_idx, ratio) * scales_fp16.to(torch.float32).repeat_interleave(eff_group_k, dim=1)
        if rank > 0:
            U_f, V_f = compute_full_hessian_svd(W_f - W_q, L_chol, rank=rank, niter=2, seed=it + 1)
            U_q, V_q, u_sc, v_sc = quantize_uv_int8(U_f, V_f)
            U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
            UV = U_dq @ V_dq

    W_hat = (
        _index_to_level_value(Q_idx, ratio)
        * scales_fp16.to(torch.float32).repeat_interleave(eff_group_k, dim=1)
        + UV
    )
    err = W_f - W_hat
    sqnr = 10.0 * math.log10(max(float((W_f * W_f).mean().item()), 1e-12) / max(float((err * err).mean().item()), 1e-12))
    wL, eL = W_f @ L_chol, err @ L_chol
    wsqnr = 10.0 * math.log10(max(float((wL * wL).mean().item()), 1e-12) / max(float((eL * eL).mean().item()), 1e-12))
    ent, p0, p2 = _entropy_from_indices(Q_idx, mode)

    return QuantResult(
        Q_idx=Q_idx,
        scales=scales_fp16,
        U=U_q,
        V=V_q,
        u_scale=u_sc,
        v_scale=v_sc,
        mode=mode,
        ratio=ratio,
        group_k=eff_group_k,
        rank=rank,
        entropy_bpw=ent,
        p0=p0,
        p2=p2,
        sqnr_db=sqnr,
        weighted_sqnr_db=wsqnr,
    )
