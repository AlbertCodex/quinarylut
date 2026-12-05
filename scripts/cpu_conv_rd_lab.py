"""Local CPU Lab Part 3:
  Testing Convolutional-Shift State Mixing (`CS-V4`: st_next = ((st << s) ^ sym) & (S-1))
  + Rate-Distortion Optimal Radius Scaling (sqrt(1 - D)) + 256-State Trellis vs Old Shift-V4!
"""

from __future__ import annotations

import math
import time
import numpy as np

from cpu_frontier_lab import build_spherical_4d_codebook, sqnr_db

RNG = np.random.default_rng(1337)


def v4_viterbi_conv(
    W: np.ndarray,
    cb: np.ndarray,
    rq: int,
    *,
    state_mode: str = "shift",   # "shift" | "xor2" | "xor1" | "crc"
    n_states: int = 128,
) -> float:
    M = W.shape[0]
    C = cb.shape[0]
    c_bits = int(round(math.log2(C)))
    shift_idx = 32 - c_bits
    K_br = 1 << rq
    KNUTH = np.uint64(2654435761)
    mask_s = np.uint64(n_states - 1)

    st_grid = np.broadcast_to(np.arange(n_states, dtype=np.uint64)[:, None], (n_states, K_br))
    sym_grid = np.broadcast_to(np.arange(K_br, dtype=np.uint64)[None, :], (n_states, K_br))
    u = (st_grid << np.uint64(rq)) | sym_grid
    if state_mode == "shift":
        next_st = (u & mask_s).astype(np.int32)
    elif state_mode == "xor2":
        next_st = (((st_grid << np.uint64(2)) ^ sym_grid) & mask_s).astype(np.int32)
    elif state_mode == "xor1":
        next_st = (((st_grid << np.uint64(1)) ^ sym_grid) & mask_s).astype(np.int32)
    else:  # "crc": nonlinear LFSR mix!
        next_st = ((((st_grid << np.uint64(2)) ^ (st_grid >> np.uint64(5)) ^ sym_grid) * np.uint64(167)) & mask_s).astype(np.int32)

    h = (u * KNUTH) & np.uint64(0xFFFFFFFF)
    idx = (h >> np.uint64(shift_idx)).astype(np.int32)
    emit = cb[idx].copy()
    # Octahedral 16x sign symmetry (4 free bits!)
    sb = ((h >> np.uint64(shift_idx - 4)) & np.uint64(15)).astype(np.int32)
    for d in range(4):
        emit[((sb >> d) & 1) != 0, d] *= -1.0
    emit_n2 = np.sum(emit * emit, axis=-1)

    # Check in-degree distribution!
    counts = np.bincount(next_st.reshape(-1), minlength=n_states)
    max_in = int(counts.max())
    in_prev = np.zeros((n_states, max_in), dtype=np.int32)
    in_sym = np.zeros((n_states, max_in), dtype=np.int32)
    in_emit = np.zeros((n_states, max_in, 4), dtype=np.float32)
    in_en2 = np.full((n_states, max_in), 1e18, dtype=np.float32)
    cur_c = np.zeros(n_states, dtype=np.int32)
    for s in range(n_states):
        for k in range(K_br):
            d = next_st[s, k]
            j = cur_c[d]
            in_prev[d, j] = s; in_sym[d, j] = k
            in_emit[d, j] = emit[s, k]; in_en2[d, j] = emit_n2[s, k]
            cur_c[d] += 1

    # Optimal Rate-Distortion target scaling: optimal reproduction variance = 1 - D(R)!
    sh_d = 2.0 ** (-2.0 * (rq / 4.0))
    rd_scale = math.sqrt(max(0.25, 1.0 - sh_d))
    in_emit_s = in_emit * rd_scale
    in_en2_s = np.where(in_en2 < 1e17, in_en2 * (rd_scale * rd_scale), 1e18)

    sc = np.maximum(np.sqrt(np.mean(W * W, axis=1, keepdims=True)), 1e-7)
    Wn = (W / sc).reshape(M, 64, 4)
    cost = np.full((M, n_states), 1e18, dtype=np.float32)
    cost[:, 0] = 0.0
    back_prev = np.empty((64, M, n_states), dtype=np.int16)
    back_sym = np.empty((64, M, n_states), dtype=np.int16)

    in_emit_f = in_emit_s.reshape(n_states * max_in, 4).T
    in_en2_f = in_en2_s[None, :, :]
    ar_s = np.arange(n_states)[None, :]
    for t in range(64):
        dots = (Wn[:, t, :] @ in_emit_f).reshape(M, n_states, max_in)
        tot_c = cost[:, in_prev] + (in_en2_f - 2.0 * dots)
        best_j = np.argmin(tot_c, axis=-1)
        best_c = np.take_along_axis(tot_c, best_j[:, :, None], axis=-1).squeeze(-1)
        cost = best_c - best_c.min(axis=-1, keepdims=True)
        back_prev[t] = in_prev[ar_s, best_j]
        back_sym[t] = in_sym[ar_s, best_j]

    cur_s = np.argmin(cost, axis=-1)
    Q_out = np.empty((M, 64, 4), dtype=np.float32)
    ar_m = np.arange(M)
    for t in range(63, -1, -1):
        ps = back_prev[t, ar_m, cur_s]; sy = back_sym[t, ar_m, cur_s]
        Q_out[:, t, :] = emit[ps, sy]
        cur_s = ps
    Qf = Q_out.reshape(M, 256)
    al = np.sum(Qf * W, axis=1, keepdims=True) / np.maximum(np.sum(Qf * Qf, axis=1, keepdims=True), 1e-8)
    return sqnr_db(W, Qf * al)


def main() -> None:
    t0 = time.perf_counter()
    W = RNG.standard_normal((64, 256)).astype(np.float32)
    cb_oct = build_spherical_4d_codebook(1024, positive_orthant=True, seed=2)
    print("=" * 88)
    print("PART 3: CONVOLUTIONAL-SHIFT STATE MIXING + OPTIMAL RD-RADIUS SCALING (128 STATES)")
    print("=" * 88)
    for rq in (4, 5, 6, 7):
        sh = 6.0206 * (rq / 4.0)
        s_sh = v4_viterbi_conv(W, cb_oct, rq, state_mode="shift", n_states=128)
        s_x2 = v4_viterbi_conv(W, cb_oct, rq, state_mode="xor2", n_states=128)
        s_x1 = v4_viterbi_conv(W, cb_oct, rq, state_mode="xor1", n_states=128)
        s_cr = v4_viterbi_conv(W, cb_oct, rq, state_mode="crc", n_states=128)
        print(
            f"  rq={rq} ({rq/4:.2f} BPW, Shannon={sh:5.2f}) | "
            f"Shift+RD={s_sh:5.2f} | XOR2+RD={s_x2:5.2f} ({s_x2-s_sh:+.2f}) | "
            f"XOR1+RD={s_x1:5.2f} ({s_x1-s_sh:+.2f}) | CRC+RD={s_cr:5.2f} ({s_cr-s_sh:+.2f}, gap={sh-max(s_sh,s_x2,s_x1,s_cr):.2f}dB!)"
        )
    print(f"[DONE in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
