"""5-level quinary (5^3 = 125) and 3-level ternary (3^4 = 81) Package-Merge Huffman coding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

L_MAX: int = 10
LUT_SIZE: int = 1 << L_MAX  # 1024
WARP_M: int = 32
SLAB_ALIGN_BYTES: int = 16
SLAB_GUARD_BYTES: int = 16

AlphabetMode = Literal["ternary4", "quinary3"]

# Digit mappings:
# - ternary4: 0->0, 1->+1, 2->-1 (base 3, group=4 -> 81 symbols)
# - quinary3: 0->0, 1->+1, 2->-1, 3->+2, 4->-2 (base 5, group=3 -> 125 symbols)
TERNARY_DIGIT_VALUES = np.array([0, 1, -1], dtype=np.int8)
QUINARY_DIGIT_VALUES = np.array([0, 1, -1, 2, -2], dtype=np.int8)


def _build_sym_table(base: int, group: int, digit_values: np.ndarray) -> np.ndarray:
    num_syms = base ** group
    syms = np.arange(num_syms, dtype=np.int32)
    cols = []
    cur = syms
    for _ in range(group):
        cols.append(digit_values[cur % base])
        cur = cur // base
    return np.stack(cols, axis=1).astype(np.int8)


TERNARY4_TABLE: np.ndarray = _build_sym_table(3, 4, TERNARY_DIGIT_VALUES)  # [81, 4]
QUINARY3_TABLE: np.ndarray = _build_sym_table(5, 3, QUINARY_DIGIT_VALUES)  # [125, 3]


@dataclass
class Codebook:
    """Canonical LSB-first length-limited Huffman codebook (L_max <= 10, <= 127 symbols)."""

    mode: AlphabetMode
    code_lens: np.ndarray      # [num_syms] uint8
    lsb_codes: np.ndarray      # [num_syms] uint16
    dec_lut: np.ndarray        # [1024] uint16: (code_len << 7) | sym_id
    entropy_bits_per_sym: float
    avg_bits_per_sym: float
    effective_weight_bpw: float


def _reverse_bits(code: int, length: int) -> int:
    rev = 0
    for _ in range(length):
        rev = (rev << 1) | (code & 1)
        code >>= 1
    return rev


def package_merge_code_lengths(counts: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """Exact Package-Merge algorithm for length-limited prefix codes."""
    counts_i64 = np.asarray(counts, dtype=np.int64).reshape(-1)
    n_total = counts_i64.size
    if np.any(counts_i64 < 0):
        raise ValueError("Counts must be non-negative")

    active = [i for i in range(n_total) if counts_i64[i] > 0]
    n_active = len(active)
    lens = np.zeros(n_total, dtype=np.uint8)

    if n_active == 0:
        lens[0] = 1
        if n_total > 1:
            lens[1] = 1
        return lens
    if n_active == 1:
        s0 = active[0]
        lens[s0] = 1
        lens[1 if s0 == 0 else 0] = 1
        return lens
    if n_active > (1 << l_max):
        raise ValueError(f"Cannot pack {n_active} active symbols into l_max={l_max}")

    base_items: list[tuple[int, list[int]]] = sorted(
        [(int(counts_i64[s]), [s]) for s in active],
        key=lambda x: (x[0], x[1][0]),
    )
    current = list(base_items)
    for _ in range(1, l_max):
        packages = [
            (current[2 * j][0] + current[2 * j + 1][0], current[2 * j][1] + current[2 * j + 1][1])
            for j in range(len(current) // 2)
        ]
        merged: list[tuple[int, list[int]]] = []
        i = j = 0
        nb, npkg = len(base_items), len(packages)
        while i < nb and j < npkg:
            if base_items[i][0] <= packages[j][0]:
                merged.append(base_items[i])
                i += 1
            else:
                merged.append(packages[j])
                j += 1
        if i < nb:
            merged.extend(base_items[i:])
        if j < npkg:
            merged.extend(packages[j:])
        current = merged

    for _w, syms in current[: 2 * n_active - 2]:
        for s in syms:
            lens[s] += 1

    kraft = sum(1 << (l_max - int(lens[s])) for s in active)
    assert kraft == (1 << l_max), f"Kraft equality violated: {kraft} != {1 << l_max}"
    return lens


def build_codebook(counts: np.ndarray, mode: AlphabetMode, l_max: int = L_MAX) -> Codebook:
    """Build canonical LSB-first Huffman codebook & 2 KB dec_lut[1024]."""
    counts_i64 = np.asarray(counts, dtype=np.int64).reshape(-1)
    n_syms = counts_i64.size
    group = 4 if mode == "ternary4" else 3
    expected_syms = 81 if mode == "ternary4" else 125
    if n_syms != expected_syms:
        raise ValueError(f"Mode {mode} expects {expected_syms} symbols, got {n_syms}")

    lens = package_merge_code_lengths(counts_i64, l_max=l_max)
    lut_size = 1 << l_max
    active_sorted = sorted((int(lens[s]), s) for s in range(n_syms) if lens[s] > 0)

    lsb_codes = np.zeros(n_syms, dtype=np.uint16)
    dec_lut = np.zeros(lut_size, dtype=np.uint16)
    filled = np.zeros(lut_size, dtype=np.bool_)

    code = 0
    prev_len = 0
    for length, sym in active_sorted:
        code <<= length - prev_len
        lsb = _reverse_bits(code, length)
        lsb_codes[sym] = np.uint16(lsb)
        entry = np.uint16((length << 7) | sym)
        idx = np.arange(lsb, lut_size, 1 << length, dtype=np.int32)
        assert not np.any(filled[idx]), f"Collision for sym={sym}"
        dec_lut[idx] = entry
        filled[idx] = True
        code += 1
        prev_len = length

    assert bool(np.all(filled)), "Incomplete prefix tree"

    total = int(counts_i64.sum())
    if total > 0:
        nz = counts_i64[counts_i64 > 0]
        p = nz / float(total)
        entropy = float(-np.sum(p * np.log2(p)))
        avg_bits = float(np.sum(counts_i64 * lens.astype(np.int64)) / float(total))
    else:
        entropy, avg_bits = 0.0, 1.0

    return Codebook(
        mode=mode,
        code_lens=lens,
        lsb_codes=lsb_codes,
        dec_lut=dec_lut,
        entropy_bits_per_sym=entropy,
        avg_bits_per_sym=avg_bits,
        effective_weight_bpw=avg_bits / float(group),
    )


def weights_to_symbols(Q: np.ndarray, mode: AlphabetMode) -> tuple[np.ndarray, int]:
    """Encode 2D int8 quantized matrix [M, K] into symbol IDs [M, N_syms] + padded K."""
    if Q.ndim != 2:
        raise ValueError(f"Expected 2D array, got {Q.shape}")
    M, K = Q.shape
    group = 4 if mode == "ternary4" else 3
    base = 3 if mode == "ternary4" else 5
    rem = K % group
    pad_k = (group - rem) % group
    if pad_k > 0:
        Q_pad = np.pad(Q, ((0, 0), (0, pad_k)), mode="constant", constant_values=0)
    else:
        Q_pad = Q
    K_eff = Q_pad.shape[1]
    n_syms = K_eff // group

    if mode == "ternary4":
        # 0->0, +1->1, -1->2
        d = np.where(Q_pad < 0, 2, Q_pad).astype(np.uint8)
    else:
        # 0->0, +1->1, -1->2, +2->3, -2->4
        d = np.zeros_like(Q_pad, dtype=np.uint8)
        d[Q_pad == 1] = 1
        d[Q_pad == -1] = 2
        d[Q_pad == 2] = 3
        d[Q_pad == -2] = 4

    dg = d.reshape(M, n_syms, group)
    syms = np.zeros((M, n_syms), dtype=np.uint8)
    mult = 1
    for g in range(group):
        syms += dg[:, :, g] * mult
        mult *= base
    return syms, K


def symbols_to_weights(syms: np.ndarray, mode: AlphabetMode, orig_k: int) -> np.ndarray:
    """Decode [M, N_syms] symbol IDs back to [M, orig_k] int8."""
    table = TERNARY4_TABLE if mode == "ternary4" else QUINARY3_TABLE
    M, _ = syms.shape
    out = table[syms].reshape(M, -1)
    return np.ascontiguousarray(out[:, :orig_k])


def pack_streams(syms: np.ndarray, codebook: Codebook) -> tuple[bytes, np.ndarray]:
    """Pack [N_streams, N_syms] into LSB-first byte stream + per-stream byte offsets."""
    n_streams, n_syms = syms.shape
    lens = codebook.code_lens[syms]
    codes = codebook.lsb_codes[syms]

    buf = bytearray()
    offsets = np.zeros(n_streams + 1, dtype=np.uint32)
    for r in range(n_streams):
        offsets[r] = len(buf)
        acc = 0
        bits = 0
        row_codes = codes[r]
        row_lens = lens[r]
        for c in range(n_syms):
            acc |= int(row_codes[c]) << bits
            bits += int(row_lens[c])
            while bits >= 8:
                buf.append(acc & 0xFF)
                acc >>= 8
                bits -= 8
        if bits > 0:
            buf.append(acc & 0xFF)
    offsets[n_streams] = len(buf)
    # Guard bytes for safe 64-bit unaligned reads
    buf.extend(b"\x00" * SLAB_GUARD_BYTES)
    return bytes(buf), offsets


def decode_streams(
    bitstream: bytes,
    offsets: np.ndarray,
    dec_lut: np.ndarray,
    n_syms_per_stream: int,
    mode: AlphabetMode,
    orig_k: int,
) -> np.ndarray:
    """Reference LSB-first branchless LUT decoder matching GPU bit-for-bit."""
    n_streams = len(offsets) - 1
    syms = np.empty((n_streams, n_syms_per_stream), dtype=np.uint8)
    raw = memoryview(bitstream)
    for r in range(n_streams):
        pos = int(offsets[r])
        acc = 0
        bits = 0
        for c in range(n_syms_per_stream):
            while bits < L_MAX and pos < len(raw):
                acc |= raw[pos] << bits
                pos += 1
                bits += 8
            entry = int(dec_lut[acc & (LUT_SIZE - 1)])
            clen = entry >> 7
            sym = entry & 0x7F
            syms[r, c] = sym
            acc >>= clen
            bits -= clen
    return symbols_to_weights(syms, mode=mode, orig_k=orig_k)
