"""Trainable in-format wrapper over frozen Ternary/Quinary weights using fused 4-bit Triton kernels.

Supports both 3-level ternary and 5-level ratio-tuned quinary weights (`{-r, -1, 0, +1, +r}`)
with:
- Compact 4-bit nibble packing (`uint8[M, K_pad // 2]` = 0.5 bytes/weight -> 13.5 GB for 27B)
- Memory-efficient custom autograd (materializes BF16 weight tile only inside forward/backward)
- Exact INT8 STE on `U, V` (per-row U, per-rank V) and FP16 STE on `scales`
- Automatic padding for arbitrary `K` (model-agnostic)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
from quinarylut.quant.quinary import QuantResult, dequantize_uv, quantize_uv_int8

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpack_4bit_scaled_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        M,
        K,
        K2,
        G,
        group_k,
        ratio,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        byte_idx = offs_k >> 1
        shift = (offs_k & 1) << 2
        p = tl.load(packed_ptr + pid_m * K2 + byte_idx, mask=mask, other=0x22).to(tl.int32)
        u = (p >> shift) & 0x07
        q = tl.where(u == 0, -ratio, tl.where(u == 4, ratio, (u - 2).to(tl.float32)))
        grp = offs_k // group_k
        sc = tl.load(scales_ptr + pid_m * G + grp, mask=mask, other=0.0).to(tl.float32)
        val = q * sc
        tl.store(out_ptr + pid_m * K + offs_k, val.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_grad_scales_overwrite_wq_kernel(
        gw_ptr,
        packed_ptr,
        scales_ptr,
        grad_scales_ptr,
        K2,
        G,
        group_k,
        ratio,
        OVERWRITE_WQ: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        sc = tl.load(scales_ptr + pid_m * G + pid_g).to(tl.float32)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        base_k = pid_g * group_k
        K = G * group_k
        for k0 in range(0, group_k, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < group_k
            k_abs = base_k + offs
            p = tl.load(packed_ptr + pid_m * K2 + (k_abs >> 1), mask=mask, other=0x22).to(tl.int32)
            u = (p >> ((k_abs & 1) << 2)) & 0x07
            q = tl.where(u == 0, -ratio, tl.where(u == 4, ratio, (u - 2).to(tl.float32)))
            gw = tl.load(gw_ptr + pid_m * K + k_abs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, gw * q, 0.0)
            if OVERWRITE_WQ:
                tl.store(gw_ptr + pid_m * K + k_abs, (q * sc).to(gw_ptr.dtype.element_ty), mask=mask)
        tl.store(grad_scales_ptr + pid_m * G + pid_g, tl.sum(acc, axis=0))


def pack_quinary_4bit(Q_idx: torch.Tensor) -> torch.Tensor:
    """Pack canonical `Q_idx in {-2,-1,0,+1,+2}` `[M, K]` (even K) into `uint8[M, K//2]`."""
    M, K = int(Q_idx.shape[0]), int(Q_idx.shape[1])
    if K % 2 != 0:
        raise ValueError(f"K={K} must be even for 4-bit packing")
    u = (Q_idx.to(torch.int16) + 2).clamp(0, 4).to(torch.uint8).reshape(M, K // 2, 2)
    return (u[:, :, 0] | (u[:, :, 1] << 4)).contiguous()


def unpack_quinary_4bit_scaled(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_k: int,
    ratio: float,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused 1-pass unpack + group scale: `W_q = diag_group(scales) * level(Q_idx, ratio)`."""
    M, K2 = int(q_packed.shape[0]), int(q_packed.shape[1])
    K = K2 * 2
    G = int(scales.shape[1])
    if _HAS_TRITON and q_packed.is_cuda and dtype in (torch.bfloat16, torch.float16, torch.float32):
        out = torch.empty((M, K), dtype=dtype, device=q_packed.device)
        block_k = 1024
        grid = (M, triton.cdiv(K, block_k))
        _unpack_4bit_scaled_kernel[grid](
            q_packed,
            scales.contiguous(),
            out,
            M,
            K,
            K2,
            G,
            group_k,
            float(ratio),
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    u0 = (q_packed & 0x07).to(torch.int16)
    u1 = ((q_packed >> 4) & 0x07).to(torch.int16)
    u = torch.stack([u0, u1], dim=-1).reshape(M, K)
    q = (u - 2).to(torch.float32)
    if abs(ratio - 2.0) > 1e-6:
        q = torch.where(u == 0, torch.full_like(q, -float(ratio)), q)
        q = torch.where(u == 4, torch.full_like(q, float(ratio)), q)
    w = q.reshape(M, G, group_k) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(M, K).to(dtype)


def fake_quantize_uv_int8_ste(U: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-through estimator matching exact runtime per-row INT8 U + per-rank INT8 V."""
    if U.shape[1] == 0:
        return U, V
    with torch.no_grad():
        U_q, V_q, u_sc, v_sc = quantize_uv_int8(U.detach(), V.detach())
        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc)
        U_dq = U_dq.to(U.dtype)
        V_dq = V_dq.to(V.dtype)
    return U + (U_dq - U).detach(), V + (V_dq - V).detach()


def fake_quantize_fp16_ste(scales: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator for non-negative FP16 group scales."""
    with torch.no_grad():
        s_q = scales.detach().clamp(0.0, 65504.0).to(torch.float16).to(scales.dtype)
    return scales + (s_q - scales).detach()


class _QLUTBaseLinearFn(torch.autograd.Function):
    """Memory-efficient matmul `y = x_rot @ (scales * Q_val)^T` without keeping `W_q` saved."""

    @staticmethod
    def forward(
        ctx: Any,
        x_rot: torch.Tensor,     # [N, K_pad] bf16/fp16/fp32
        scales: torch.Tensor,    # [M, G] fp32 (already STE'd)
        q_packed: torch.Tensor,  # [M, K_pad // 2] uint8 (frozen)
        group_k: int,
        ratio: float,
    ) -> torch.Tensor:
        w_q = unpack_quinary_4bit_scaled(q_packed, scales, group_k=group_k, ratio=ratio, dtype=x_rot.dtype)
        y = F.linear(x_rot, w_q)
        ctx.save_for_backward(x_rot, scales, q_packed)
        ctx.group_k = group_k
        ctx.ratio = float(ratio)
        return y

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_rot, scales, q_packed = ctx.saved_tensors
        group_k = ctx.group_k
        ratio = ctx.ratio
        need_x = ctx.needs_input_grad[0]
        need_s = ctx.needs_input_grad[1]
        M, G = int(scales.shape[0]), int(scales.shape[1])
        K2 = int(q_packed.shape[1])

        grad_x = None
        grad_scales = None

        if need_s and _HAS_TRITON and q_packed.is_cuda:
            # Compute grad_W = grad_y^T @ x_rot, fuse grad_scales + overwrite with W_q for grad_x!
            grad_w = grad_y.t().matmul(x_rot).contiguous()  # [M, K_pad]
            grad_scales = torch.empty((M, G), dtype=torch.float32, device=scales.device)
            block_k = min(512, group_k)
            _fused_grad_scales_overwrite_wq_kernel[(M, G)](
                grad_w,
                q_packed,
                scales.contiguous(),
                grad_scales,
                K2,
                G,
                group_k,
                ratio,
                OVERWRITE_WQ=need_x,
                BLOCK_K=block_k,
                num_warps=4,
            )
            if need_x:
                grad_x = grad_y.matmul(grad_w)
            grad_scales = grad_scales.to(scales.dtype)
        else:
            if need_s:
                grad_w = grad_y.t().matmul(x_rot).to(torch.float32)
                ones = torch.ones_like(scales)
                q_val = unpack_quinary_4bit_scaled(q_packed, ones, group_k=group_k, ratio=ratio, dtype=torch.float32)
                grad_scales = (grad_w * q_val).reshape(M, G, group_k).sum(dim=-1).to(scales.dtype)
            if need_x:
                w_q = unpack_quinary_4bit_scaled(q_packed, scales, group_k=group_k, ratio=ratio, dtype=x_rot.dtype)
                grad_x = grad_y.matmul(w_q)

        return grad_x, grad_scales, None, None, None


class TrainableQLUTLinear(nn.Module):
    """Drop-in trainable in-format QuinaryLUT / TernaryLUT linear layer for distillation."""

    def __init__(
        self,
        qres: QuantResult,
        *,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_pad = int(qres.Q_idx.shape[1])
        self.group_k = int(qres.group_k)
        self.ratio = float(qres.ratio)
        self.mode = qres.mode
        self.rank = int(qres.rank)

        self.register_buffer("q_packed", pack_quinary_4bit(qres.Q_idx.detach()))
        self.scales = nn.Parameter(qres.scales.detach().to(torch.float32).clone())

        U_f, V_f = dequantize_uv(qres.U.detach(), qres.V.detach(), qres.u_scale, qres.v_scale)
        self.U = nn.Parameter(U_f.to(torch.float32).clone())
        self.V = nn.Parameter(V_f.to(torch.float32).clone())

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().to(torch.float32).clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        if self.k_pad > self.in_features:
            x_2d = F.pad(x_2d, (0, self.k_pad - self.in_features))
        x_rot = block_hadamard_transform(x_2d, H_BLOCK)

        scales_ste = fake_quantize_fp16_ste(self.scales)
        y = _QLUTBaseLinearFn.apply(x_rot, scales_ste, self.q_packed, self.group_k, self.ratio)

        if self.rank > 0:
            U_ste, V_ste = fake_quantize_uv_int8_ste(self.U, self.V)
            vx = F.linear(x_rot, V_ste.to(x_rot.dtype))
            y = y + F.linear(vx, U_ste.to(x_rot.dtype))

        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*orig_shape, self.out_features)
