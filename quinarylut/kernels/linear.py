"""Drop-in PyTorch `QuinaryLUTLinear` module for inference (decode GEMV + prefill fallback)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quinarylut.kernels.ops import qlut_gemv, qlut_int3_gemv, v9_int2_gemv, v9_int3_gemv, v9_trit5_gemv
from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform
from quinarylut.quant.int2 import (
    Int2QuantResult,
    Trit5QuantResult,
    pack_int2_warp_striped,
    pack_trit5_warp_striped,
)
from quinarylut.quant.int3 import Int3QuantResult, pack_int3_warp_striped
from quinarylut.quant.pack import PackedQLUT, pack_qlut_slabs
from quinarylut.quant.quinary import QuantResult, _index_to_level_value, dequantize_uv


class QuinaryLUTLinear(nn.Module):
    """Inference-ready Hybrid Ternary4 / Quinary3 linear layer backed by 2-way ILP CUDA GEMV."""

    def __init__(
        self,
        packed: PackedQLUT,
        scales: torch.Tensor,
        U: torch.Tensor,
        u_scale: torch.Tensor,
        V: torch.Tensor,
        v_scale: torch.Tensor,
        *,
        in_features: int,
        out_features: int,
        group_k: int,
        ratio: float = 2.25,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_pad = int(packed.K_pad)
        self.group_k = int(group_k)
        self.ratio = float(ratio)
        self.is_quinary = packed.mode == "quinary3"
        self.ilp_streams = int(packed.ilp_streams)
        self.max_slab_bytes = int(packed.max_slab_bytes)
        self.rank = int(U.shape[1]) if U.ndim == 2 else 0

        # Pad scales & V to K_pad so non-1024-aligned K never reads out of bounds
        need_groups = self.k_pad // self.group_k
        sc_fp16 = scales.detach().to(torch.float16).contiguous()
        if sc_fp16.shape[1] < need_groups:
            sc_fp16 = F.pad(sc_fp16, (0, need_groups - sc_fp16.shape[1]))

        V_i8 = V.detach().to(torch.int8).contiguous()
        if self.rank > 0 and V_i8.shape[1] < self.k_pad:
            V_i8 = F.pad(V_i8, (0, self.k_pad - V_i8.shape[1]))

        self.register_buffer("bitstream", torch.from_numpy(packed.bitstream_data.copy()))
        self.register_buffer("slab_offsets", torch.from_numpy(packed.slab_offsets.view(np.int32).copy()))
        self.register_buffer("thread_offs", torch.from_numpy(packed.thread_byte_offsets.view(np.int16).copy()))
        self.register_buffer("dec_lut", torch.from_numpy(packed.dec_lut.view(np.int16).copy()))
        self.register_buffer("scales", sc_fp16)
        self.register_buffer("U", U.detach().to(torch.int8).contiguous())
        self.register_buffer("u_scale", u_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("V", V_i8)
        self.register_buffer("v_scale", v_scale.detach().to(torch.float16).contiguous())

        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_quant_result(
        cls,
        qres: QuantResult,
        *,
        in_features: int,
        bias: torch.Tensor | None = None,
        slab_k: int = 1024,
    ) -> "QuinaryLUTLinear":
        alph = "quinary3" if qres.mode == "quinary" else "ternary4"
        packed = pack_qlut_slabs(
            qres.Q_idx.detach().cpu().numpy(),
            mode=alph,
            slab_k=slab_k,
            ilp_streams=4,
        )
        return cls(
            packed=packed,
            scales=qres.scales,
            U=qres.U,
            u_scale=qres.u_scale if qres.u_scale is not None else torch.empty((0,), dtype=torch.float16),
            V=qres.V,
            v_scale=qres.v_scale if qres.v_scale is not None else torch.empty((0,), dtype=torch.float16),
            in_features=in_features,
            out_features=qres.Q_idx.shape[0],
            group_k=qres.group_k,
            ratio=qres.ratio,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).contiguous()
        y = qlut_gemv(
            x_2d,
            self.bitstream,
            self.slab_offsets,
            self.thread_offs,
            self.dec_lut,
            self.scales,
            self.U,
            self.u_scale,
            self.V,
            self.v_scale,
            bias=self.bias,
            M_orig=self.out_features,
            K_orig=self.in_features,
            K_pad=self.k_pad,
            group_k=self.group_k,
            max_slab_bytes=self.max_slab_bytes,
            is_quinary=self.is_quinary,
            ratio=self.ratio,
        )
        return y.reshape(*orig_shape, self.out_features)


class PackedInt3Linear(nn.Module):
    """Zero-Huffman Warp-Striped 3.000 BPW Symmetric 8-Level INT3 linear layer (~240+ GB/s HBM peak)."""

    def __init__(
        self,
        packed_w: np.ndarray,
        scales: torch.Tensor,
        U: torch.Tensor,
        u_scale: torch.Tensor,
        V: torch.Tensor,
        v_scale: torch.Tensor,
        *,
        in_features: int,
        out_features: int,
        k_pad: int,
        group_k: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_pad = int(k_pad)
        self.group_k = int(group_k)
        self.rank = int(U.shape[1]) if U.ndim == 2 else 0

        need_groups = self.k_pad // self.group_k
        sc_fp16 = scales.detach().to(torch.float16).contiguous()
        if sc_fp16.shape[1] < need_groups:
            sc_fp16 = F.pad(sc_fp16, (0, need_groups - sc_fp16.shape[1]))

        V_i8 = V.detach().to(torch.int8).contiguous()
        if self.rank > 0 and V_i8.shape[1] < self.k_pad:
            V_i8 = F.pad(V_i8, (0, self.k_pad - V_i8.shape[1]))

        self.register_buffer("packed_w", torch.from_numpy(packed_w.view(np.int32).copy()))
        self.register_buffer("scales", sc_fp16)
        self.register_buffer("U", U.detach().to(torch.int8).contiguous())
        self.register_buffer("u_scale", u_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("V", V_i8)
        self.register_buffer("v_scale", v_scale.detach().to(torch.float16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_int3_result(
        cls,
        qres: Int3QuantResult,
        *,
        in_features: int,
        bias: torch.Tensor | None = None,
    ) -> "PackedInt3Linear":
        packed_w, _, k_pad = pack_int3_warp_striped(qres.U_codes.detach().cpu().numpy())
        return cls(
            packed_w=packed_w,
            scales=qres.scales,
            U=qres.U,
            u_scale=qres.u_scale,
            V=qres.V,
            v_scale=qres.v_scale,
            in_features=in_features,
            out_features=qres.U_codes.shape[0],
            k_pad=k_pad,
            group_k=qres.group_k,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).contiguous()
        y = v9_int3_gemv(
            x_2d,
            self.packed_w,
            self.scales,
            self.U,
            self.u_scale,
            self.V,
            self.v_scale,
            bias=self.bias,
            M_orig=self.out_features,
            K_orig=self.in_features,
            K_pad=self.k_pad,
            group_k=self.group_k,
        )
        return y.reshape(*orig_shape, self.out_features)


class PackedInt2Linear(nn.Module):
    """v9 Single-Launch Zero-LUT Warp-Striped PackedINT2 (2.000 BPW, {-3,-1,+1,+3}, 4 ops/16 weights)."""

    def __init__(
        self,
        packed_w: np.ndarray,
        scales: torch.Tensor,
        U: torch.Tensor,
        u_scale: torch.Tensor,
        V: torch.Tensor,
        v_scale: torch.Tensor,
        *,
        in_features: int,
        out_features: int,
        k_pad: int,
        group_k: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_pad = int(k_pad)
        self.group_k = int(group_k)
        self.rank = int(U.shape[1]) if U.ndim == 2 else 0

        need_groups = self.k_pad // self.group_k
        sc_fp16 = scales.detach().to(torch.float16).contiguous()
        if sc_fp16.shape[1] < need_groups:
            sc_fp16 = F.pad(sc_fp16, (0, need_groups - sc_fp16.shape[1]))

        V_i8 = V.detach().to(torch.int8).contiguous()
        if self.rank > 0 and V_i8.shape[1] < self.k_pad:
            V_i8 = F.pad(V_i8, (0, self.k_pad - V_i8.shape[1]))

        self.register_buffer("packed_w", torch.from_numpy(packed_w.view(np.int32).copy()))
        self.register_buffer("scales", sc_fp16)
        self.register_buffer("U", U.detach().to(torch.int8).contiguous())
        self.register_buffer("u_scale", u_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("V", V_i8)
        self.register_buffer("v_scale", v_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("bias", bias.detach().contiguous() if bias is not None else None)

    @classmethod
    def from_int2_result(
        cls, qres: Int2QuantResult, *, in_features: int, bias: torch.Tensor | None = None
    ) -> "PackedInt2Linear":
        packed_w, _, k_pad = pack_int2_warp_striped(qres.U_codes.detach().cpu().numpy())
        return cls(
            packed_w=packed_w, scales=qres.scales, U=qres.U, u_scale=qres.u_scale,
            V=qres.V, v_scale=qres.v_scale, in_features=in_features,
            out_features=qres.U_codes.shape[0], k_pad=k_pad, group_k=qres.group_k, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).contiguous()
        y = v9_int2_gemv(
            x_2d, self.packed_w, self.scales, self.U, self.u_scale, self.V, self.v_scale,
            bias=self.bias, M_orig=self.out_features, K_orig=self.in_features,
            K_pad=self.k_pad, group_k=self.group_k,
        )
        return y.reshape(*orig_shape, self.out_features)


class PackedTrit5Linear(nn.Module):
    """v9 Single-Launch Dense Ternary PackedTrit5 (1.625 BPW, 5 trits/byte, 1 KB LUT 4-way ILP)."""

    def __init__(
        self,
        packed_w: np.ndarray,
        scales: torch.Tensor,
        U: torch.Tensor,
        u_scale: torch.Tensor,
        V: torch.Tensor,
        v_scale: torch.Tensor,
        *,
        in_features: int,
        out_features: int,
        k_pad: int,
        group_k: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_pad = int(k_pad)
        self.group_k = int(group_k)
        self.rank = int(U.shape[1]) if U.ndim == 2 else 0

        need_groups = self.k_pad // self.group_k
        sc_fp16 = scales.detach().to(torch.float16).contiguous()
        if sc_fp16.shape[1] < need_groups:
            sc_fp16 = F.pad(sc_fp16, (0, need_groups - sc_fp16.shape[1]))

        V_i8 = V.detach().to(torch.int8).contiguous()
        if self.rank > 0 and V_i8.shape[1] < self.k_pad:
            V_i8 = F.pad(V_i8, (0, self.k_pad - V_i8.shape[1]))

        self.register_buffer("packed_w", torch.from_numpy(packed_w.view(np.int32).copy()))
        self.register_buffer("scales", sc_fp16)
        self.register_buffer("U", U.detach().to(torch.int8).contiguous())
        self.register_buffer("u_scale", u_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("V", V_i8)
        self.register_buffer("v_scale", v_scale.detach().to(torch.float16).contiguous())
        self.register_buffer("bias", bias.detach().contiguous() if bias is not None else None)

    @classmethod
    def from_trit5_result(
        cls, qres: Trit5QuantResult, *, in_features: int, bias: torch.Tensor | None = None
    ) -> "PackedTrit5Linear":
        packed_w, _, k_pad = pack_trit5_warp_striped(qres.Q_idx.detach().cpu().numpy())
        return cls(
            packed_w=packed_w, scales=qres.scales, U=qres.U, u_scale=qres.u_scale,
            V=qres.V, v_scale=qres.v_scale, in_features=in_features,
            out_features=qres.Q_idx.shape[0], k_pad=k_pad, group_k=qres.group_k, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).contiguous()
        y = v9_trit5_gemv(
            x_2d, self.packed_w, self.scales, self.U, self.u_scale, self.V, self.v_scale,
            bias=self.bias, M_orig=self.out_features, K_orig=self.in_features,
            K_pad=self.k_pad, group_k=self.group_k,
        )
        return y.reshape(*orig_shape, self.out_features)
