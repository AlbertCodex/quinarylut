"""CUDA extension loader and Python op wrapper for QuinaryLUT 2-way ILP GEMV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

_EXT: Any = None
_EXT_V9: Any = None
_EXT_V11: Any = None


def ratio_to_int_params(ratio: float) -> tuple[int, int, float]:
    """Map continuous quinary ratio `r` to exact single-`__dp4a` integer triple `(m_int, k_int, scale_mult)`.

    - r = 2.00 -> {-2, -1, 0, +1, +2} * 1.00
    - r = 2.25 -> {-9, -4, 0, +4, +9} * 0.25
    - r = 2.50 -> {-5, -2, 0, +2, +5} * 0.50
    """
    if abs(ratio - 2.00) < 1e-3:
        return 1, 2, 1.0
    if abs(ratio - 2.25) < 1e-3:
        return 4, 9, 0.25
    if abs(ratio - 2.50) < 1e-3:
        return 2, 5, 0.5
    # Fallback: rationalize to denominator 4 (int8-safe for r <= 31)
    k_int = int(round(ratio * 4.0))
    return 4, k_int, 0.25


def load_qlut_ext() -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_gemv.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_gemv_v8_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    _EXT = load(
        name=f"quinarylut_gemv_v8_{sm_tag}",
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT


def qlut_gemv(
    x: torch.Tensor,
    bitstream: torch.Tensor,
    slab_offsets: torch.Tensor,
    thread_offs: torch.Tensor,
    dec_lut: torch.Tensor,
    scales: torch.Tensor,
    U: torch.Tensor,
    u_scale: torch.Tensor,
    V: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    M_orig: int,
    K_orig: int,
    K_pad: int,
    group_k: int,
    max_slab_bytes: int,
    is_quinary: bool,
    ratio: float = 2.25,
) -> torch.Tensor:
    """Execute v5 4-Way ILP Super-LUT + Multi-Token Weight-Reuse Hybrid Ternary4 / Quinary3 CUDA GEMV."""
    ext = load_qlut_ext()
    m_int, k_int, scale_mult = ratio_to_int_params(ratio) if is_quinary else (1, 2, 1.0)
    return ext.qlut_gemv_forward(
        x.contiguous(),
        bitstream,
        slab_offsets,
        thread_offs,
        dec_lut,
        scales,
        U,
        u_scale,
        V,
        v_scale,
        bias,
        int(M_orig),
        int(K_orig),
        int(K_pad),
        int(group_k),
        int(max_slab_bytes),
        bool(is_quinary),
        int(m_int),
        int(k_int),
        float(scale_mult),
    )


def qlut_int3_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    U: torch.Tensor,
    u_scale: torch.Tensor,
    V: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    M_orig: int,
    K_orig: int,
    K_pad: int,
    group_k: int,
) -> torch.Tensor:
    """Execute Zero-Huffman Warp-Striped PackedINT3 (3.000 BPW, {-7,-5,-3,-1,+1,+3,+5,+7}) CUDA GEMV."""
    ext = load_qlut_ext()
    return ext.qlut_int3_gemv_forward(
        x.contiguous(),
        packed_w,
        scales,
        U,
        u_scale,
        V,
        v_scale,
        bias,
        int(M_orig),
        int(K_orig),
        int(K_pad),
        int(group_k),
    )


def load_v9_ext() -> Any:
    global _EXT_V9
    if _EXT_V9 is not None:
        return _EXT_V9
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v9_gemv.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v10_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    _EXT_V9 = load(
        name=f"quinarylut_v10_{sm_tag}",
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V9


def v9_int3_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
    U: torch.Tensor, u_scale: torch.Tensor, V: torch.Tensor, v_scale: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int, group_k: int,
) -> torch.Tensor:
    return load_v9_ext().v9_int3_forward(
        x.contiguous(), packed_w, scales, U, u_scale, V, v_scale, bias,
        int(M_orig), int(K_orig), int(K_pad), int(group_k),
    )


def v9_int2_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
    U: torch.Tensor, u_scale: torch.Tensor, V: torch.Tensor, v_scale: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int, group_k: int,
) -> torch.Tensor:
    return load_v9_ext().v9_int2_forward(
        x.contiguous(), packed_w, scales, U, u_scale, V, v_scale, bias,
        int(M_orig), int(K_orig), int(K_pad), int(group_k),
    )


def v9_trit5_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor,
    U: torch.Tensor, u_scale: torch.Tensor, V: torch.Tensor, v_scale: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int, group_k: int,
) -> torch.Tensor:
    return load_v9_ext().v9_trit5_forward(
        x.contiguous(), packed_w, scales, U, u_scale, V, v_scale, bias,
        int(M_orig), int(K_orig), int(K_pad), int(group_k),
    )


def load_v11_ext() -> Any:
    global _EXT_V11
    if _EXT_V11 is not None:
        return _EXT_V11
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v11_gemv.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v11_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    _EXT_V11 = load(
        name=f"quinarylut_v11_{sm_tag}",
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V11


def v11_int2_gk64_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_u8: torch.Tensor, row_scale: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int,
) -> torch.Tensor:
    return load_v11_ext().v11_int2_gk64_forward(
        x.contiguous(), packed_w, scales_u8, row_scale, bias, int(M_orig), int(K_orig), int(K_pad),
    )


def v11_int3_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_blk: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int,
) -> torch.Tensor:
    return load_v11_ext().v11_int3_forward(
        x.contiguous(), packed_w, scales_blk, bias, int(M_orig), int(K_orig), int(K_pad),
    )
