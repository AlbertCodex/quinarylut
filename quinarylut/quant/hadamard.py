"""Normalized Sylvester block Walsh-Hadamard transform with automatic boundary padding."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

H_BLOCK: int = 256
_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def hadamard_matrix(
    block_size: int = H_BLOCK,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return cached normalized Sylvester Walsh-Hadamard matrix [block_size, block_size]."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (block_size, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    h = torch.ones((1, 1), dtype=torch.float32)
    cur = 1
    while cur < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        cur <<= 1
    h = (h * (1.0 / math.sqrt(block_size))).to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    """Right-pad last dimension of `x` with zeros to a multiple of `multiple`."""
    K = x.shape[-1]
    rem = K % multiple
    if rem == 0:
        return x, K
    pad = multiple - rem
    out = torch.nn.functional.pad(x, (0, pad), value=0.0)
    return out, K


def block_hadamard_transform(x: torch.Tensor, block_size: int = H_BLOCK) -> torch.Tensor:
    """Orthogonal normalized block FWHT along the last dimension (`H == H^T`, `H @ H == I`).

    Automatically handles `K % block_size == 0` via fast BLAS GEMM; if `K` is not divisible
    by `block_size`, callers should pad first via `pad_to_multiple` so both W and x match.
    """
    K = x.shape[-1]
    if K % block_size != 0:
        raise ValueError(f"Last dim K={K} must be divisible by block_size={block_size}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    h = hadamard_matrix(block_size, device=x.device, dtype=work_dtype)
    y = x.to(work_dtype).reshape(-1, block_size) @ h
    return y.reshape(orig_shape).to(orig_dtype)
