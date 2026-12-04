"""CUDA extension loader and Python op wrapper for QuinaryLUT 2-way ILP GEMV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

_EXT: Any = None
_EXT_V9: Any = None
_EXT_V11: Any = None
_EXT_V12: Any = None
_EXT_V12_DN: Any = None
_EXT_V12_Q4: Any = None
_EXT_V13_QTIP: Any = None
_EXT_V14_ALT: Any = None
_EXT_V14_RT: Any = None
_EXT_V14_MOE: Any = None
_EXT_V145_Q4: Any = None
_EXT_V15_V4MOE: Any = None


def _try_load_cached_so(build_dir: str | None, name: str) -> Any | None:
    """Fast-load already-compiled .so from persistent /vol cache without triggering ninja mtime rebuilds."""
    if not build_dir:
        return None
    so_path = Path(build_dir) / f"{name}.so"
    if not so_path.exists():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def load_v12_ext() -> Any:
    global _EXT_V12
    if _EXT_V12 is not None:
        return _EXT_V12
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v12_gemv.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v12_3_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    _EXT_V12 = load(
        name=f"quinarylut_v12_3_{sm_tag}",
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V12


def v12_int2_gk64_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_u8: torch.Tensor, row_scale: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int, reuse_last_x: bool = False,
) -> torch.Tensor:
    return load_v12_ext().v12_int2_gk64_forward(
        x.contiguous(), packed_w, scales_u8, row_scale, bias,
        int(M_orig), int(K_orig), int(K_pad), bool(reuse_last_x),
    )


def v12_int3_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_blk: torch.Tensor,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, K_pad: int, reuse_last_x: bool = False,
) -> torch.Tensor:
    return load_v12_ext().v12_int3_forward(
        x.contiguous(), packed_w, scales_blk, bias,
        int(M_orig), int(K_orig), int(K_pad), bool(reuse_last_x),
    )


def load_v12_deltanet_ext() -> Any:
    global _EXT_V12_DN
    if _EXT_V12_DN is not None:
        return _EXT_V12_DN
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v12_deltanet.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v12_dn2_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v12_dn2_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V12_DN = cached
        return _EXT_V12_DN

    _EXT_V12_DN = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V12_DN


def v12_deltanet_step(
    qkv_in: torch.Tensor, z_in: torch.Tensor, a_in: torch.Tensor, b_in: torch.Tensor,
    conv_state: torch.Tensor, conv_w: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor,
    rec_state: torch.Tensor, norm_w: torch.Tensor,
    *, num_k_heads: int = 16, num_v_heads: int = 48, eps: float = 1e-6,
) -> torch.Tensor:
    return load_v12_deltanet_ext().v12_deltanet_step_forward(
        qkv_in.contiguous(), z_in.contiguous(), a_in.contiguous(), b_in.contiguous(),
        conv_state, conv_w.contiguous(), A_log.contiguous(), dt_bias.contiguous(),
        rec_state, norm_w.contiguous(), int(num_k_heads), int(num_v_heads), float(eps),
    )


def v12_gqa_decode(
    q_in: torch.Tensor, gate_in: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    pos_ids: torch.Tensor, *, sm_scale: float = 0.0625,
) -> torch.Tensor:
    return load_v12_deltanet_ext().v12_gqa_decode_forward(
        q_in.contiguous(), gate_in.contiguous(), k_cache, v_cache, pos_ids.contiguous(), float(sm_scale),
    )


def load_v12_q4_ext() -> Any:
    global _EXT_V12_Q4
    if _EXT_V12_Q4 is not None:
        return _EXT_V12_Q4
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v12_q4head.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v12_q4_3_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v12_q4_3_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V12_Q4 = cached
        return _EXT_V12_Q4

    _EXT_V12_Q4 = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V12_Q4


def v12_q4_g128_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_g128: torch.Tensor, *, M_orig: int
) -> torch.Tensor:
    return load_v12_q4_ext().v12_q4_g128_forward(
        x.contiguous(), packed_w, scales_g128, int(M_orig),
    )


def load_v13_qtip_ext() -> Any:
    global _EXT_V13_QTIP
    if _EXT_V13_QTIP is not None:
        return _EXT_V13_QTIP
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v13_qtip.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v13_dp4a2_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    _EXT_V13_QTIP = load(
        name=f"quinarylut_v13_dp4a2_{sm_tag}",
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V13_QTIP


def pack_qtip_cb_int8(cb_f32: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Pack [N, 2] float codebook into uint32 [N] (signed int8x2 in low 16 bits) + scalar cb_scale."""
    cb_f = cb_f32.float()
    cb_scale = float(cb_f.abs().amax().clamp_min(1e-7).item()) / 127.0
    q = torch.round(cb_f / cb_scale).clamp(-127.0, 127.0).to(torch.int8).to(torch.uint8).to(torch.int32)
    cb_u32 = (q[:, 0] | (q[:, 1] << 8)).contiguous()
    return cb_u32, cb_scale


def v13_qtip_gk256_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_f16: torch.Tensor, cb_u32: torch.Tensor, cb_scale: float,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, reuse_last_x: bool = False,
) -> torch.Tensor:
    return load_v13_qtip_ext().v13_qtip_gk256_forward(
        x.contiguous(), packed_w, scales_f16, cb_u32, float(cb_scale), bias, int(M_orig), int(K_orig), bool(reuse_last_x),
    )


def v13_qtip_gk64_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales_u8: torch.Tensor, row_scale: torch.Tensor, cb_u32: torch.Tensor, cb_scale: float,
    *, bias: torch.Tensor | None = None, M_orig: int, K_orig: int, reuse_last_x: bool = False,
) -> torch.Tensor:
    return load_v13_qtip_ext().v13_qtip_gk64_forward(
        x.contiguous(), packed_w, scales_u8, row_scale, cb_u32, float(cb_scale), bias, int(M_orig), int(K_orig), bool(reuse_last_x),
    )


def load_v14_alt_ext() -> Any:
    global _EXT_V14_ALT
    if _EXT_V14_ALT is not None:
        return _EXT_V14_ALT
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v14_alt.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v14_alt8_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v14_alt8_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V14_ALT = cached
        return _EXT_V14_ALT

    _EXT_V14_ALT = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V14_ALT


def pack_v14_alt_block(syms_u8: torch.Tensor, rate_q: int) -> torch.Tensor:
    """Pack [M, 128] uint8 alternating-pair symbols for one 256-col block into [num_tiles, rate_q, 32, 2] int32 (= uint2)."""
    M, n_pairs = syms_u8.shape
    assert n_pairs == 128, f"Expected 128 pairs (256 cols), got {n_pairs}"
    M_pad = ((M + 31) // 32) * 32
    dev = syms_u8.device
    if M_pad > M:
        s = torch.zeros((M_pad, 128), dtype=torch.int64, device=dev)
        s[:M] = syms_u8.to(torch.int64)
    else:
        s = syms_u8.to(torch.int64)

    s0 = rate_q // 2
    s1 = rate_q - s0
    m0 = (1 << s0) - 1
    m1 = (1 << s1) - 1
    quads = (s[:, 0::2] & m0) | ((s[:, 1::2] & m1) << s0)  # [M_pad, 64]

    n_u32 = 2 * rate_q
    words = torch.zeros((M_pad, n_u32), dtype=torch.int64, device=dev)
    for q in range(64):
        bp = q * rate_q
        wi = bp >> 5
        bo = bp & 31
        qv = quads[:, q]
        words[:, wi] |= (qv << bo) & 0xFFFFFFFF
        if bo + rate_q > 32:
            words[:, wi + 1] |= (qv >> (32 - bo)) & 0xFFFFFFFF

    num_tiles = M_pad // 32
    packed = words.to(torch.uint32).view(num_tiles, 32, rate_q, 2).permute(0, 2, 1, 3).contiguous()
    return packed.view(torch.int32)  # [num_tiles, rate_q, 32, 2] int32 (exact uint2 layout!)


def pack_v14_alt_matrix(
    blk_syms: list[torch.Tensor],
    blk_rates: list[int],
    scales_f32: torch.Tensor,
    cb_scale: float,
    *,
    i8_scales: bool = True,
) -> dict[str, Any]:
    """Pack an entire multi-rate matrix for v14_alt_trellis_gemv."""
    M, n_blk = scales_f32.shape
    M_pad = ((M + 31) // 32) * 32
    dev = scales_f32.device
    num_tiles = M_pad // 32

    chunks = []
    offs = []
    cur_u2 = 0
    for b in range(n_blk):
        rq = int(blk_rates[b])
        offs.append(cur_u2)
        p = pack_v14_alt_block(blk_syms[b], rq)
        chunks.append(p.reshape(-1, 2))
        cur_u2 += num_tiles * rq * 32

    packed_w2 = torch.cat(chunks, dim=0).contiguous()  # [total_u2, 2] int32 == uint2[total_u2]
    blk_u2_off = torch.tensor(offs, dtype=torch.int64, device=dev)
    blk_rates_t = torch.tensor(blk_rates, dtype=torch.uint8, device=dev)

    sc_pad = torch.zeros((n_blk, M_pad), dtype=torch.float32, device=dev)
    sc_pad[:, :M] = scales_f32.t()
    if i8_scales:
        row_max = scales_f32.abs().amax(dim=1).clamp_min(1e-7)  # [M]
        q_i8 = torch.round((sc_pad[:, :M] / row_max.unsqueeze(0)).clamp(-1.0, 1.0) * 127.0).to(torch.int8)
        sc_i8 = torch.zeros((n_blk, M_pad), dtype=torch.int8, device=dev)
        sc_i8[:, :M] = q_i8
        # Keep raw row_max in fp16 (avoids fp16 subnormal underflow!); kernel multiplies by (cb_scale / 127.0) in fp32!
        row_scale_f16 = row_max.to(torch.float16).contiguous()
        blk_scales = sc_i8.contiguous()
    else:
        blk_scales = sc_pad.to(torch.float16).contiguous()
        row_scale_f16 = None

    return {
        "packed_w2": packed_w2,
        "blk_u2_off": blk_u2_off,
        "blk_rates": blk_rates_t,
        "blk_scales": blk_scales,
        "row_scale": row_scale_f16,
    }


def v14_alt_trellis_gemv(
    x: torch.Tensor,
    packed_w2: torch.Tensor,
    blk_u2_off: torch.Tensor,
    blk_rates: torch.Tensor,
    blk_scales: torch.Tensor,
    cb_u32: torch.Tensor,
    cb_scale: float,
    *,
    col_perm: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    M_orig: int,
    K_orig: int,
    reuse_last_x: bool = False,
) -> torch.Tensor:
    return load_v14_alt_ext().v14_alt_trellis_gemv(
        x.contiguous(), col_perm, packed_w2, blk_u2_off, blk_rates, blk_scales,
        row_scale, cb_u32, float(cb_scale), bias, int(M_orig), int(K_orig), bool(reuse_last_x),
    )


def load_v14_runtime_ext() -> Any:
    global _EXT_V14_RT
    if _EXT_V14_RT is not None:
        return _EXT_V14_RT
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v14_runtime.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v14_rt5_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v14_rt5_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V14_RT = cached
        return _EXT_V14_RT

    _EXT_V14_RT = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V14_RT


def v14_deltanet_step_trace(
    qkv_in: torch.Tensor, z_in: torch.Tensor, a_in: torch.Tensor, b_in: torch.Tensor,
    conv_state: torch.Tensor, conv_w: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor,
    rec_state: torch.Tensor, norm_w: torch.Tensor,
    *,
    conv_backup_layer: torch.Tensor | None = None,
    conv_hist_layer: torch.Tensor | None = None,
    rb_k_layer: torch.Tensor | None = None,
    rb_delta_layer: torch.Tensor | None = None,
    rb_decay_layer: torch.Tensor | None = None,
    rb_fb_states: torch.Tensor | None = None,
    rb_fb_slot_layer: torch.Tensor | None = None,
    rb_fb_counter: torch.Tensor | None = None,
    reset_fb_counter: bool = False,
    num_k_heads: int = 16, num_v_heads: int = 48, eps: float = 1e-6,
    use_sigmoid_gate: bool = False,
) -> torch.Tensor:
    return load_v14_runtime_ext().v14_deltanet_step_trace(
        qkv_in.contiguous(), z_in.contiguous(), a_in.contiguous(), b_in.contiguous(),
        conv_state, conv_w.contiguous(), A_log.contiguous(), dt_bias.contiguous(),
        rec_state, norm_w.contiguous(),
        conv_backup_layer, conv_hist_layer, rb_k_layer, rb_delta_layer, rb_decay_layer,
        rb_fb_states, rb_fb_slot_layer, rb_fb_counter, bool(reset_fb_counter),
        int(num_k_heads), int(num_v_heads), float(eps), bool(use_sigmoid_gate),
    )


def v14_deltanet_rollback_all(
    conv_states: torch.Tensor,
    conv_backup: torch.Tensor,
    conv_hist: torch.Tensor,
    rec_states: torch.Tensor,
    rb_k: torch.Tensor,
    rb_delta: torch.Tensor,
    rb_decay: torch.Tensor,
    rb_fb_states: torch.Tensor,
    rb_fb_slot: torch.Tensor,
    *,
    T_total: int,
    T_acc: int,
) -> None:
    load_v14_runtime_ext().v14_deltanet_rollback_all(
        conv_states, conv_backup, conv_hist, rec_states,
        rb_k, rb_delta, rb_decay, rb_fb_states, rb_fb_slot,
        int(T_total), int(T_acc),
    )


def v14_kv_hadamard_q4_write(
    k_in: torch.Tensor, v_in: torch.Tensor, pos_ids: torch.Tensor,
    k_q4: torch.Tensor, k_sc: torch.Tensor, v_q4: torch.Tensor, v_sc: torch.Tensor,
) -> None:
    load_v14_runtime_ext().v14_kv_hadamard_q4_write(
        k_in.contiguous(), v_in.contiguous(), pos_ids.contiguous(),
        k_q4, k_sc, v_q4, v_sc,
    )


def v14_gqa_q4_decode(
    q_in: torch.Tensor, gate_in: torch.Tensor,
    k_q4: torch.Tensor, k_sc: torch.Tensor,
    v_q4: torch.Tensor, v_sc: torch.Tensor,
    pos_ids: torch.Tensor, *, sm_scale: float = 0.0625,
) -> torch.Tensor:
    return load_v14_runtime_ext().v14_gqa_q4_decode_forward(
        q_in.contiguous(), gate_in.contiguous(), k_q4, k_sc, v_q4, v_sc, pos_ids.contiguous(), float(sm_scale),
    )


def v14_uva_embed_lookup(tok_ids: torch.Tensor, embed_w: torch.Tensor) -> torch.Tensor:
    return load_v14_runtime_ext().v14_uva_embed_lookup(tok_ids.contiguous(), embed_w)


def load_v14_moe_ext() -> Any:
    global _EXT_V14_MOE
    if _EXT_V14_MOE is not None:
        return _EXT_V14_MOE
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v14_moe.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v14_moe2_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v14_moe2_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V14_MOE = cached
        return _EXT_V14_MOE

    _EXT_V14_MOE = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V14_MOE


def pack_v14_moe_experts(
    syms_u8: torch.Tensor,      # [E, n_blk, M, 128] uint8
    blk_rates: torch.Tensor,    # [E, n_blk] uint8 (values in 6..12)
    scales_f32: torch.Tensor,   # [E, M, n_blk] float32
) -> dict[str, torch.Tensor]:
    """Vectorized GPU packer for E MoE experts -> flat uint2 layout for v14_moe_routed_forward."""
    E, n_blk, M, n_pairs = syms_u8.shape
    assert M % 32 == 0 and n_pairs == 128, f"Expected M%32==0 and 128 pairs, got {M}, {n_pairs}"
    dev = syms_u8.device
    num_tiles = M // 32
    rates_i64 = blk_rates.to(torch.int64).reshape(-1)  # [E * n_blk]
    u2_per_blk = rates_i64 * (num_tiles * 32)
    tot_u2 = int(u2_per_blk.sum().item())
    offs_flat = torch.zeros_like(u2_per_blk)
    if u2_per_blk.numel() > 1:
        offs_flat[1:] = torch.cumsum(u2_per_blk[:-1], dim=0)

    packed_w2 = torch.empty((tot_u2, 2), dtype=torch.int32, device=dev)
    syms_flat = syms_u8.reshape(E * n_blk, M, 128)
    for rq in range(6, 13):
        idx = torch.nonzero(rates_i64 == rq, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        n_sel = int(idx.numel())
        p_all = pack_v14_alt_block(syms_flat.index_select(0, idx).reshape(n_sel * M, 128), rq)
        blk_len = num_tiles * rq * 32
        p_all = p_all.reshape(n_sel, blk_len, 2)
        starts = offs_flat.index_select(0, idx).unsqueeze(1)  # [n_sel, 1]
        dst_idx = (starts + torch.arange(blk_len, device=dev, dtype=torch.int64).unsqueeze(0)).reshape(-1)
        packed_w2.index_copy_(0, dst_idx, p_all.reshape(-1, 2))

    row_max = scales_f32.abs().amax(dim=2).clamp_min(1e-7)  # [E, M]
    row_scale = row_max.to(torch.float16).contiguous()
    blk_scales = (
        torch.round((scales_f32 / row_max.unsqueeze(2)).clamp(-1.0, 1.0) * 127.0)
        .to(torch.int8)
        .permute(0, 2, 1)
        .contiguous()
    )  # [E, n_blk, M]
    return {
        "packed_w2": packed_w2.contiguous(),
        "blk_u2_off": offs_flat.reshape(E, n_blk).contiguous(),
        "blk_rates": blk_rates.to(torch.uint8).contiguous(),
        "blk_scales": blk_scales,
        "row_scale": row_scale,
    }


def v14_moe_routed_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gu_packed_w2: torch.Tensor,
    gu_blk_u2_off: torch.Tensor,
    gu_blk_rates: torch.Tensor,
    gu_blk_scales: torch.Tensor,
    gu_row_scale: torch.Tensor,
    dn_packed_w2: torch.Tensor,
    dn_blk_u2_off: torch.Tensor,
    dn_blk_rates: torch.Tensor,
    dn_blk_scales: torch.Tensor,
    dn_row_scale: torch.Tensor,
    cb_u32: torch.Tensor,
    cb_scale: float,
    *,
    col_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    return load_v14_moe_ext().v14_moe_routed_forward(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        col_perm,
        gu_packed_w2, gu_blk_u2_off, gu_blk_rates, gu_blk_scales, gu_row_scale,
        dn_packed_w2, dn_blk_u2_off, dn_blk_rates, dn_blk_scales, dn_row_scale,
        cb_u32, float(cb_scale),
    )


def load_v145_qwen4_ext() -> Any:
    global _EXT_V145_Q4
    if _EXT_V145_Q4 is not None:
        return _EXT_V145_Q4
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v145_qwen4_ops.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v145_q4_4_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v145_q4_4_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V145_Q4 = cached
        return _EXT_V145_Q4

    _EXT_V145_Q4 = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V145_Q4


def pack_w8a16_row(w: torch.Tensor, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 packer -> (w_i8 [M, K] int8, w_sc [M] fp16) (~36-49 dB SQNR, 2x smaller!)."""
    wf = w.to(device=device, dtype=torch.float32) if device is not None else w.float()
    sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-7)
    qi = torch.round(wf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return qi, sc.to(torch.float16).contiguous()


def pack_hc_up_w8(w_up: torch.Tensor, hc_count: int = 4, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Hyper-Connection up [4*H, R] -> permuted [H, 4, R] int8 + [H, 4] fp16 for zero-HBM fused mix!"""
    wf = w_up.to(device=device, dtype=torch.float32) if device is not None else w_up.float()
    M, R = wf.shape
    H = M // hc_count
    sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-7)
    qi = torch.round(wf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    qi_p = qi.view(hc_count, H, R).permute(1, 0, 2).contiguous()
    sc_p = sc.view(hc_count, H).permute(1, 0).to(torch.float16).contiguous()
    return qi_p, sc_p


def pack_mtp_moe_q4(w_e: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast chunked GPU packer for MTP 256-expert [E, M, K] -> Q4-g32 (w_q4 [E, M, K//2] uint8, w_sc [E, M, K//32] fp16)."""
    E, M, K = int(w_e.shape[0]), int(w_e.shape[1]), int(w_e.shape[2])
    assert K % 128 == 0
    num_g = K // 32
    q4_out = torch.empty((E, M, K // 2), dtype=torch.uint8, device=device)
    sc_out = torch.empty((E, M, num_g), dtype=torch.float16, device=device)
    chunk = 32
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        wf = w_e[e0:e1].to(device=device, dtype=torch.float32)
        wb = wf.view(e1 - e0, M, num_g, 32)
        sc = (wb.abs().amax(dim=-1) * 0.90 / 7.0).clamp_min(1e-7)
        u = torch.clamp(torch.round(wb / sc.unsqueeze(-1)) + 8.0, 0.0, 15.0).to(torch.uint8).view(e1 - e0, M, K)
        q4_out[e0:e1].copy_(u[..., 0::2] | (u[..., 1::2] << 4))
        sc_out[e0:e1].copy_(sc.to(torch.float16))
        del wf, wb, sc, u
    return q4_out.contiguous(), sc_out.contiguous()


def v145_grouped_rmsnorm(x: torch.Tensor, w1p: torch.Tensor, group_size: int = 2048, eps: float = 1e-6) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_grouped_rmsnorm(x.contiguous(), w1p, int(group_size), float(eps))


def v145_w8a16_gemv(x: torch.Tensor, w_i8: torch.Tensor, w_sc: torch.Tensor) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_w8a16_gemv(x.contiguous(), w_i8, w_sc)


def v145_hc_down_inj_w8(
    hn: torch.Tensor, w_di_i8: torch.Tensor, w_di_sc: torch.Tensor, *, rank: int = 256, hc_count: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    res = load_v145_qwen4_ext().v145_hc_down_inj_w8(hn.contiguous(), w_di_i8, w_di_sc, int(rank), int(hc_count))
    return res[0], res[1]


def v145_hc_up_mix_w8(
    mix: torch.Tensor, hn: torch.Tensor, w_up_i8: torch.Tensor, w_up_sc: torch.Tensor
) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_hc_up_mix_w8(mix.contiguous(), hn.contiguous(), w_up_i8, w_up_sc)


def v145_hc_resid_add_inplace(h: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> None:
    load_v145_qwen4_ext().v145_hc_resid_add_inplace(h, y.contiguous(), inj.contiguous())


def v145_bf16_gemv_exact(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_bf16_gemv_exact(x.contiguous(), w.contiguous())


def v145_shared_expert_w8_add(
    x: torch.Tensor, y_routed: torch.Tensor,
    sh_gu_i8: torch.Tensor, sh_gu_sc: torch.Tensor,
    sh_dn_i8: torch.Tensor, sh_dn_sc: torch.Tensor,
    sh_gate_s_w: torch.Tensor,
) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_shared_expert_w8_add(
        x.contiguous(), y_routed, sh_gu_i8, sh_gu_sc, sh_dn_i8, sh_dn_sc, sh_gate_s_w
    )


def v145_router_topk8_bf16(x: torch.Tensor, router_w: torch.Tensor, norm_topk_prob: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    res = load_v145_qwen4_ext().v145_router_topk8_bf16(x.contiguous(), router_w, bool(norm_topk_prob))
    return res[0], res[1]


def v145_qsa_prep_qkv_q4write(
    qkv: torch.Tensor, q_norm_1p: torch.Tensor, k_norm_1p: torch.Tensor,
    cos_tab: torch.Tensor, sin_tab: torch.Tensor, pos_ids: torch.Tensor,
    k_q4: torch.Tensor, k_sc: torch.Tensor, v_q4: torch.Tensor, v_sc: torch.Tensor,
    *, num_q: int = 16, num_kv: int = 2, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    res = load_v145_qwen4_ext().v145_qsa_prep_qkv_q4write(
        qkv.contiguous(), q_norm_1p, k_norm_1p, cos_tab, sin_tab, pos_ids.contiguous(),
        k_q4, k_sc, v_q4, v_sc, int(num_q), int(num_kv), float(eps),
    )
    return res[0], res[1]


def v145_gqa_q4_decode_splitkv(
    q_in: torch.Tensor, gate_in: torch.Tensor,
    k_q4: torch.Tensor, k_sc: torch.Tensor, v_q4: torch.Tensor, v_sc: torch.Tensor,
    pos_ids: torch.Tensor, *, sm_scale: float = 0.0625, n_splits: int = 8,
) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_gqa_q4_decode_splitkv(
        q_in.contiguous(), gate_in.contiguous(), k_q4, k_sc, v_q4, v_sc,
        pos_ids.contiguous(), float(sm_scale), int(n_splits),
    )


def v145_mtp_moe_q4_forward(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor,
    gu_q4: torch.Tensor, gu_sc: torch.Tensor, dn_q4: torch.Tensor, dn_sc: torch.Tensor,
) -> torch.Tensor:
    return load_v145_qwen4_ext().v145_mtp_moe_q4_forward(
        x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_w.to(torch.float32).contiguous(),
        gu_q4, gu_sc, dn_q4, dn_sc,
    )


def v145_ple_conv_rollback(
    ple_state: torch.Tensor, ple_backup: torch.Tensor, ple_hist: torch.Tensor, *, T_acc: int
) -> None:
    load_v145_qwen4_ext().v145_ple_conv_rollback(ple_state, ple_backup, ple_hist, int(T_acc))


# =============================================================================
# QuinaryLUT v15: 4D Vector-Emission Bitshift Trellis (V4-Trellis) + H-SRT MoE
# =============================================================================
def load_v15_v4moe_ext() -> Any:
    global _EXT_V15_V4MOE
    if _EXT_V15_V4MOE is not None:
        return _EXT_V15_V4MOE
    import os
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    sm_tag = f"sm{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    src_path = Path(__file__).resolve().parent / "csrc" / "qlut_v15_v4moe.cu"
    build_dir: str | None = None
    if Path("/vol").exists():
        bd = Path(f"/vol/torch_ext_cache/qlut_v15_v4moe_v2_{sm_tag}")
        bd.mkdir(parents=True, exist_ok=True)
        build_dir = str(bd)

    ext_name = f"quinarylut_v15_v4moe_v2_{sm_tag}"
    cached = _try_load_cached_so(build_dir, ext_name)
    if cached is not None:
        _EXT_V15_V4MOE = cached
        return _EXT_V15_V4MOE

    _EXT_V15_V4MOE = load(
        name=ext_name,
        sources=[str(src_path)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT_V15_V4MOE


def pack_v4_cb_int8(cb_f32: torch.Tensor) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Pack [1024, 4] float32 4D codebook -> (cb_i32 [1024] int32, cb_scale float, cb_deq [1024, 4] float32)."""
    cf = cb_f32.float().contiguous()
    assert cf.shape == (1024, 4), f"Expected [1024, 4], got {tuple(cf.shape)}"
    cb_scale = float(cf.abs().max().clamp_min(1e-7).item()) / 127.0
    qi = torch.round(cf / cb_scale).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    cb_deq = (qi.float() * cb_scale).contiguous()
    cb_i32 = qi.view(torch.int32).reshape(1024).contiguous()
    return cb_i32, cb_scale, cb_deq


def pack_v15_v4_block(syms_u8: torch.Tensor, rq: int) -> torch.Tensor:
    """Vectorized GPU bit-packer for V4-Trellis: syms_u8 [M, 64] uint8 -> [M//32, rq, 32, 2] int32 (uint2)."""
    assert 2 <= rq <= 8, f"rq must be in 2..8, got {rq}"
    M, n_vec = syms_u8.shape
    assert M % 32 == 0 and n_vec == 64
    dev = syms_u8.device
    n_u32 = 2 * rq  # 64 * rq bits = 2*rq uint32 = rq uint2
    words = torch.zeros((M, n_u32), dtype=torch.int64, device=dev)
    s64 = syms_u8.to(torch.int64)
    for t in range(64):
        bit_pos = t * rq
        w_idx = bit_pos >> 5
        sh = bit_pos & 31
        sv = s64[:, t]
        words[:, w_idx] |= (sv << sh) & 0xFFFFFFFF
        if sh + rq > 32:
            words[:, w_idx + 1] |= sv >> (32 - sh)
    # Reshape [M//32, 32, rq, 2] -> permute [M//32, rq, 32, 2] (warp-coalesced uint2!)
    return words.to(torch.uint32).view(torch.int32).view(M // 32, 32, rq, 2).permute(0, 2, 1, 3).contiguous()


def pack_v15_v4_moe_experts(
    syms_u8: torch.Tensor,      # [E, n_blk, M, 64] uint8
    blk_rates: torch.Tensor,    # [E, n_blk] uint8 (values in 2..8)
    scales_f32: torch.Tensor,   # [E, M, n_blk] float32
) -> dict[str, torch.Tensor]:
    """Vectorized GPU packer for E V4-Trellis MoE experts -> flat uint2 layout for v15_v4moe_routed_forward."""
    E, n_blk, M, n_vec = syms_u8.shape
    assert M % 32 == 0 and n_vec == 64
    dev = syms_u8.device
    num_tiles = M // 32
    rates_i64 = blk_rates.to(torch.int64).reshape(-1)
    u2_per_blk = rates_i64 * (num_tiles * 32)
    tot_u2 = int(u2_per_blk.sum().item())
    offs_flat = torch.zeros_like(u2_per_blk)
    if u2_per_blk.numel() > 1:
        offs_flat[1:] = torch.cumsum(u2_per_blk[:-1], dim=0)

    packed_w2 = torch.empty((tot_u2, 2), dtype=torch.int32, device=dev)
    syms_flat = syms_u8.reshape(E * n_blk, M, 64)
    for rq in range(2, 9):
        idx = torch.nonzero(rates_i64 == rq, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        n_sel = int(idx.numel())
        p_all = pack_v15_v4_block(syms_flat.index_select(0, idx).reshape(n_sel * M, 64), rq)
        blk_len = num_tiles * rq * 32
        p_all = p_all.reshape(n_sel, blk_len, 2)
        starts = offs_flat.index_select(0, idx).unsqueeze(1)
        dst_idx = (starts + torch.arange(blk_len, device=dev, dtype=torch.int64).unsqueeze(0)).reshape(-1)
        packed_w2.index_copy_(0, dst_idx, p_all.reshape(-1, 2))

    row_max = scales_f32.abs().amax(dim=2).clamp_min(1e-7)  # [E, M]
    row_scale = row_max.to(torch.float16).contiguous()
    blk_scales = (
        torch.round((scales_f32 / row_max.unsqueeze(2)).clamp(-1.0, 1.0) * 127.0)
        .to(torch.int8)
        .permute(0, 2, 1)
        .contiguous()
    )
    return {
        "packed_w2": packed_w2.contiguous(),
        "blk_u2_off": offs_flat.reshape(E, n_blk).contiguous(),
        "blk_rates": blk_rates.to(torch.uint8).contiguous(),
        "blk_scales": blk_scales,
        "row_scale": row_scale,
    }


def pack_v15_hsrt_q4(
    U_f32: torch.Tensor,   # [E, M, R]
    V_f32: torch.Tensor,   # [E, R, K]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack Thin-QR H-SRT low-rank factors into Q4-per-row U & Q4-g32 V for v15_v4moe_routed_forward."""
    E, M, R = U_f32.shape
    _, R2, K = V_f32.shape
    assert R == R2 and R % 2 == 0 and K % 32 == 0
    uf = U_f32.float()
    u_sc = (uf.abs().amax(dim=-1) / 7.0).clamp_min(1e-7)  # [E, M]
    uq = torch.clamp(torch.round(uf / u_sc.unsqueeze(-1)) + 8.0, 0.0, 15.0).to(torch.uint8)
    u_q4 = (uq[..., 0::2] | (uq[..., 1::2] << 4)).contiguous()

    vf = V_f32.float().view(E, R, K // 32, 32)
    v_sc = (vf.abs().amax(dim=-1) / 7.0).clamp_min(1e-7)  # [E, R, K//32]
    vq = torch.clamp(torch.round(vf / v_sc.unsqueeze(-1)) + 8.0, 0.0, 15.0).to(torch.uint8).view(E, R, K)
    v_q4 = (vq[..., 0::2] | (vq[..., 1::2] << 4)).contiguous()
    return u_q4, u_sc.to(torch.float16).contiguous(), v_q4, v_sc.to(torch.float16).contiguous()


def v15_v4_viterbi_encode(
    w_in: torch.Tensor, cb_f32: torch.Tensor, rq: int, *, return_recon: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    res = load_v15_v4moe_ext().v15_v4_viterbi_encode(
        w_in.float().contiguous(), cb_f32.float().contiguous(), int(rq), bool(return_recon)
    )
    if return_recon:
        return res[0], res[1]
    return res[0]


def v15_v4_viterbi_ldlq_step(
    w_in: torch.Tensor,
    hw_in: torch.Tensor,
    cb_f32: torch.Tensor,
    st_in: torch.Tensor | None,
    n_emit: int,
    rq: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = load_v15_v4moe_ext().v15_v4_viterbi_ldlq_step(
        w_in.float().contiguous(),
        hw_in.float().contiguous(),
        cb_f32.float().contiguous(),
        st_in,
        int(n_emit),
        int(rq),
    )
    return res[0], res[1], res[2]


def v15_v4moe_routed_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gu_packed_w2: torch.Tensor,
    gu_blk_u2_off: torch.Tensor,
    gu_blk_rates: torch.Tensor,
    gu_blk_scales: torch.Tensor,
    gu_row_scale: torch.Tensor,
    dn_packed_w2: torch.Tensor,
    dn_blk_u2_off: torch.Tensor,
    dn_blk_rates: torch.Tensor,
    dn_blk_scales: torch.Tensor,
    dn_row_scale: torch.Tensor,
    cb_i32: torch.Tensor,
    cb_scale: float,
    *,
    col_perm: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    gu_U_q4: torch.Tensor | None = None,
    gu_U_sc: torch.Tensor | None = None,
    gu_V_q4: torch.Tensor | None = None,
    gu_V_sc: torch.Tensor | None = None,
    dn_U_q4: torch.Tensor | None = None,
    dn_U_sc: torch.Tensor | None = None,
    dn_V_q4: torch.Tensor | None = None,
    dn_V_sc: torch.Tensor | None = None,
) -> torch.Tensor:
    return load_v15_v4moe_ext().v15_v4moe_routed_forward(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        col_perm,
        col_scale,
        gu_packed_w2, gu_blk_u2_off, gu_blk_rates, gu_blk_scales, gu_row_scale,
        dn_packed_w2, dn_blk_u2_off, dn_blk_rates, dn_blk_scales, dn_row_scale,
        cb_i32, float(cb_scale),
        gu_U_q4, gu_U_sc, gu_V_q4, gu_V_sc,
        dn_U_q4, dn_U_sc, dn_V_q4, dn_V_sc,
    )
