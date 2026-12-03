"""Slab-interleaved .qlut packer (256-col sub-block aligned 2-way ILP) & exact effective BPW audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from quinarylut.quant.huffman import (
    L_MAX,
    LUT_SIZE,
    SLAB_ALIGN_BYTES,
    SLAB_GUARD_BYTES,
    WARP_M,
    AlphabetMode,
    Codebook,
    build_codebook,
    symbols_to_weights,
    weights_to_symbols,
)

SUBBLOCK_K: int = 256  # Matches H_BLOCK=256 and min group_k=256


@dataclass
class PackedQLUT:
    bitstream_data: np.ndarray       # 1D uint8 (16B-aligned slabs)
    slab_offsets: np.ndarray         # [M_pad//32, K_pad//slab_k + 1] uint32
    thread_byte_offsets: np.ndarray  # [M_pad//32, K_pad//slab_k, 32 * ilp_streams] uint16
    dec_lut: np.ndarray              # [1024] uint16
    codebook: Codebook
    M: int
    K: int
    M_pad: int
    K_pad: int
    slab_k: int
    ilp_streams: int                 # 1 (single-stream) or 2 (2-way ILP)
    syms_per_subblock: int           # 64 for ternary4, 88 for quinary3 (multiple of 4 -> exact __dp4a!)
    syms_per_substream: int          # (slab_k // 256 // ilp_streams) * syms_per_subblock
    max_slab_bytes: int
    mode: AlphabetMode


@dataclass(frozen=True)
class BPWAudit:
    M: int
    K: int
    total_bytes: int
    effective_bpw: float
    bitstream_bpw: float
    metadata_bpw: float
    scales_bpw: float
    svd_bpw: float


def syms_per_subblock_for_mode(mode: AlphabetMode) -> int:
    """Symbols per 256-column sub-block, padded to multiple of 4 for exact __dp4a alignment.

    - ternary4: 256 / 4 = 64 symbols (0 padding, 64 int32 quads)
    - quinary3: ceil(256 / 3) = 86 -> padded to 88 symbols (22 x 4 syms = 66 int32 quads)
    """
    if mode == "ternary4":
        return 64
    if mode == "quinary3":
        return 88
    raise ValueError(f"Unknown mode={mode!r}")


def pack_qlut_slabs(
    Q_idx: np.ndarray,
    *,
    mode: AlphabetMode = "quinary3",
    slab_k: int = 1024,
    ilp_streams: Literal[1, 2, 4] = 4,
    l_max: int = L_MAX,
) -> PackedQLUT:
    """Pack int8 quantized matrix [M, K] into 16B-aligned slabs with 256-col sub-block alignment.

    Each `slab_k=1024` slab consists of 4 independent 256-col sub-blocks (matching `H_BLOCK=256`
    and supporting `group_k in {256, 512, 1024}` with zero boundary straddling):
    - In `ilp_streams=2`: Stream A encodes sub-blocks (0, 1) [k=0..511], Stream B encodes
      sub-blocks (2, 3) [k=512..1023], allowing a CUDA warp lane to decode both streams
      simultaneously in registers with exact 4-byte `__dp4a` alignment.
    """
    if Q_idx.ndim != 2:
        raise ValueError(f"Expected 2D [M, K], got {Q_idx.shape}")
    if slab_k % (SUBBLOCK_K * ilp_streams) != 0:
        raise ValueError(f"slab_k={slab_k} must be divisible by {SUBBLOCK_K * ilp_streams}")

    M_orig, K_orig = Q_idx.shape
    M_pad = ((M_orig + WARP_M - 1) // WARP_M) * WARP_M
    K_pad = ((K_orig + slab_k - 1) // slab_k) * slab_k

    if M_pad != M_orig or K_pad != K_orig:
        Q_pad = np.pad(Q_idx, ((0, M_pad - M_orig), (0, K_pad - K_orig)), constant_values=0)
    else:
        Q_pad = np.ascontiguousarray(Q_idx)

    num_tiles = M_pad // WARP_M
    num_slabs = K_pad // slab_k
    subblocks_per_slab = slab_k // SUBBLOCK_K
    syms_blk = syms_per_subblock_for_mode(mode)
    syms_per_slab = subblocks_per_slab * syms_blk
    syms_per_sub = syms_per_slab // ilp_streams

    # Symbolize each 256-col sub-block independently (zero symbol straddling across 256 boundaries!)
    # Zero symbol ID is 0 for both ternary4 (0,0,0,0 -> 0) and quinary3 (0,0,0 -> 0)
    all_syms = np.zeros((num_tiles, num_slabs, WARP_M, subblocks_per_slab, syms_blk), dtype=np.uint8)

    for ks in range(num_slabs):
        for sb in range(subblocks_per_slab):
            c0 = ks * slab_k + sb * SUBBLOCK_K
            sub_q = Q_pad[:, c0 : c0 + SUBBLOCK_K]
            s_sub, _ = weights_to_symbols(sub_q, mode=mode)
            all_syms[:, ks, :, sb, : s_sub.shape[1]] = s_sub.reshape(num_tiles, WARP_M, -1)

    all_syms_flat = all_syms.reshape(num_tiles, num_slabs, WARP_M, syms_per_slab)

    n_alphabet = 81 if mode == "ternary4" else 125
    counts = np.bincount(all_syms_flat.ravel(), minlength=n_alphabet)
    cb = build_codebook(counts, mode=mode, l_max=l_max)

    lens_lut = cb.code_lens
    codes_lut = cb.lsb_codes

    slab_offsets = np.zeros((num_tiles, num_slabs + 1), dtype=np.uint32)
    thread_offs = np.zeros((num_tiles, num_slabs, WARP_M * ilp_streams), dtype=np.uint16)
    out_bytes = bytearray()
    max_slab = 0

    for t in range(num_tiles):
        for ks in range(num_slabs):
            slab_start = len(out_bytes)
            slab_offsets[t, ks] = slab_start
            slab_buf = bytearray()

            for lane in range(WARP_M):
                row_syms = all_syms_flat[t, ks, lane]
                for st in range(ilp_streams):
                    thread_offs[t, ks, lane * ilp_streams + st] = len(slab_buf)
                    sub = row_syms[st * syms_per_sub : (st + 1) * syms_per_sub]
                    acc = 0
                    bits = 0
                    for sym in sub:
                        s_i = int(sym)
                        acc |= int(codes_lut[s_i]) << bits
                        bits += int(lens_lut[s_i])
                        while bits >= 8:
                            slab_buf.append(acc & 0xFF)
                            acc >>= 8
                            bits -= 8
                    if bits > 0:
                        slab_buf.append(acc & 0xFF)

            slab_buf.extend(b"\x00" * SLAB_GUARD_BYTES)
            pad16 = (SLAB_ALIGN_BYTES - (len(slab_buf) % SLAB_ALIGN_BYTES)) % SLAB_ALIGN_BYTES
            if pad16:
                slab_buf.extend(b"\x00" * pad16)
            if len(slab_buf) > max_slab:
                max_slab = len(slab_buf)
            out_bytes.extend(slab_buf)

        slab_offsets[t, num_slabs] = len(out_bytes)

    return PackedQLUT(
        bitstream_data=np.frombuffer(out_bytes, dtype=np.uint8).copy(),
        slab_offsets=slab_offsets,
        thread_byte_offsets=thread_offs,
        dec_lut=cb.dec_lut.copy(),
        codebook=cb,
        M=M_orig,
        K=K_orig,
        M_pad=M_pad,
        K_pad=K_pad,
        slab_k=slab_k,
        ilp_streams=ilp_streams,
        syms_per_subblock=syms_blk,
        syms_per_substream=syms_per_sub,
        max_slab_bytes=max_slab,
        mode=mode,
    )


def decode_qlut_slabs(packed: PackedQLUT) -> np.ndarray:
    """Bit-exact CPU reference decoder for 256-col sub-block aligned 1-way & 2-way ILP slabs."""
    num_tiles, num_slabs = packed.slab_offsets.shape[0], packed.slab_offsets.shape[1] - 1
    ilp = packed.ilp_streams
    syms_sub = packed.syms_per_substream
    syms_blk = packed.syms_per_subblock
    subblocks_per_slab = packed.slab_k // SUBBLOCK_K
    syms_slab = syms_sub * ilp
    lut = packed.dec_lut
    raw = packed.bitstream_data

    all_syms = np.empty((num_tiles, num_slabs, WARP_M, syms_slab), dtype=np.uint8)
    for t in range(num_tiles):
        for ks in range(num_slabs):
            s0 = int(packed.slab_offsets[t, ks])
            s1 = int(packed.slab_offsets[t, ks + 1])
            slab_view = raw[s0:s1]
            for lane in range(WARP_M):
                for st in range(ilp):
                    pos = int(packed.thread_byte_offsets[t, ks, lane * ilp + st])
                    acc = 0
                    bits = 0
                    base_c = st * syms_sub
                    for c in range(syms_sub):
                        while bits < L_MAX and pos < len(slab_view):
                            acc |= int(slab_view[pos]) << bits
                            pos += 1
                            bits += 8
                        e = int(lut[acc & (LUT_SIZE - 1)])
                        clen = e >> 7
                        all_syms[t, ks, lane, base_c + c] = e & 0x7F
                        acc >>= clen
                        bits -= clen

    M_pad = num_tiles * WARP_M
    all_sb = all_syms.transpose(0, 2, 1, 3).reshape(M_pad, num_slabs, subblocks_per_slab, syms_blk)
    out = np.empty((M_pad, packed.K_pad), dtype=np.int8)
    for ks in range(num_slabs):
        for sb in range(subblocks_per_slab):
            w_sub = symbols_to_weights(all_sb[:, ks, sb, :], mode=packed.mode, orig_k=SUBBLOCK_K)
            c0 = ks * packed.slab_k + sb * SUBBLOCK_K
            out[:, c0 : c0 + SUBBLOCK_K] = w_sub
    return np.ascontiguousarray(out[: packed.M, : packed.K])


def audit_qlut_bpw(
    packed: PackedQLUT,
    *,
    group_k: int,
    rank: int,
    uv_int8: bool = True,
) -> BPWAudit:
    """Honest effective BPW counting EVERY buffer (bitstream, offsets, LUT, scales, INT8 SVD)."""
    M, K = packed.M, packed.K
    n_w = M * K
    b_stream = int(packed.bitstream_data.nbytes)
    b_meta = int(
        packed.slab_offsets.nbytes
        + packed.thread_byte_offsets.nbytes
        + packed.dec_lut.nbytes
    )
    n_groups = (K + group_k - 1) // group_k
    b_scales = M * n_groups * 2  # fp16
    if rank > 0:
        if uv_int8:
            b_svd = (M * rank) + (rank * K) + (M * 2) + (rank * 2)
        else:
            b_svd = ((M * rank) + (rank * K)) * 2
    else:
        b_svd = 0
    tot = b_stream + b_meta + b_scales + b_svd
    inv = 8.0 / float(n_w)
    return BPWAudit(
        M=M,
        K=K,
        total_bytes=tot,
        effective_bpw=tot * inv,
        bitstream_bpw=b_stream * inv,
        metadata_bpw=b_meta * inv,
        scales_bpw=b_scales * inv,
        svd_bpw=b_svd * inv,
    )
