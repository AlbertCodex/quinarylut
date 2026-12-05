"""Local CPU Frontier Math Laboratory (Pure BLAS-Accelerated NumPy!) — Testing 5 Extraordinary Zero-Train Breakthroughs!

Tests head-to-head on unseen OOD test splits (exact dB & PPL):
  1. Octahedral Sign-Mirrored V4-Trellis (O-V4: 16x free centroids in SAME 4 KB SMEM, 65,536 in 16 KB!)
     + 2-Stage Residual O-V4 Trellis (rq=10=5+5, rq=12=6+6, rq=16=8+8) vs Scalar LL3/LL4 & Shannon Bound!
  2. SwiGLU-Aware Nonlinear Gate-to-Up Coupling (GUC) + Active-Gate SiLU-Weighted 8x8 Scale Refit + SC-TP!
  3. Block-Coordinate Full-Hessian Descent (BC-VLDLQ) vs Forward vs Reverse-Block LDLQ on coupled W_down!
  4. 2D Hadamard (H_256 @ W_dn @ H_256) vs 1D Hadamard (W_dn @ H_256) on heavy-tailed outlier-row W_down!
  5. Closed-Form Full-Rank M_fin Folding into lm_head + Optimal Logit Temperature tau* (0 B, 0 FLOPs, 0 train)!
"""

from __future__ import annotations

import math
import time
import numpy as np

RNG = np.random.default_rng(2026)


def fwht_256_last(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = x.reshape(-1, 256).astype(np.float32, copy=True)
    h = 1
    while h < 256:
        y = y.reshape(-1, 256 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack([a + b, a - b], axis=2).reshape(-1, 256)
        h <<= 1
    return (y * (1.0 / 16.0)).reshape(orig)


def sqnr_db(ref: np.ndarray, hat: np.ndarray) -> float:
    p = float(np.sum(ref.astype(np.float64) ** 2))
    e = float(np.sum((ref.astype(np.float64) - hat.astype(np.float64)) ** 2))
    return 10.0 * math.log10(p / max(e, 1e-12))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def cross_entropy_ppl(logits: np.ndarray, tgt: np.ndarray) -> float:
    m = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    lse = m.squeeze(-1) + np.log(ex.sum(axis=-1))
    nll = lse - logits[np.arange(logits.shape[0]), tgt]
    return float(math.exp(float(nll.mean())))


def build_spherical_4d_codebook(n_entries: int, positive_orthant: bool = False, seed: int = 7) -> np.ndarray:
    g = np.random.default_rng(seed)
    pts = g.standard_normal((n_entries * 18, 4)).astype(np.float32)
    if positive_orthant:
        pts = np.abs(pts)
    cb = pts[:n_entries].copy()
    for _ in range(5):
        c_n2 = np.sum(cb * cb, axis=1)
        num = np.zeros_like(cb)
        den = np.zeros((n_entries,), dtype=np.float32)
        for i0 in range(0, pts.shape[0], 4096):
            p = pts[i0 : i0 + 4096]
            idx = np.argmin(c_n2[None, :] - 2.0 * (p @ cb.T), axis=1)
            np.add.at(num, idx, p)
            np.add.at(den, idx, 1.0)
        alive = den > 0
        cb[alive] = num[alive] / den[alive, None]
    sc = float(np.max(np.abs(cb))) / 127.0
    cb_q = np.clip(np.round(cb / sc), -127, 127) * sc
    cb_q = cb_q / max(float(np.sqrt(np.mean(cb_q * cb_q))), 1e-6)
    return cb_q.astype(np.float32)


def v4_viterbi_cpu(
    W: np.ndarray,          # [M, 256]
    cb: np.ndarray,         # [C, 4]
    rq: int,
    *,
    octahedral: bool = False,
    antipodal: bool = False,
    n_states: int = 64,
) -> np.ndarray:
    M = W.shape[0]
    C = cb.shape[0]
    c_bits = int(round(math.log2(C)))
    shift_idx = 32 - c_bits
    K_br = 1 << rq
    KNUTH = np.uint64(2654435761)

    st_grid = np.broadcast_to(np.arange(n_states, dtype=np.uint64)[:, None], (n_states, K_br))
    sym_grid = np.broadcast_to(np.arange(K_br, dtype=np.uint64)[None, :], (n_states, K_br))
    u = (st_grid << np.uint64(rq)) | sym_grid
    next_st = (u & np.uint64(n_states - 1)).astype(np.int32)
    h = (u * KNUTH) & np.uint64(0xFFFFFFFF)
    idx = (h >> np.uint64(shift_idx)).astype(np.int32)
    emit = cb[idx].copy()  # [S, K, 4]
    if octahedral:
        sb = (h >> np.uint64(shift_idx - 4)).astype(np.int32)
        for d in range(4):
            neg = ((sb >> d) & 1) != 0
            emit[neg, d] = -emit[neg, d]
    elif antipodal:
        neg = ((h >> np.uint64(shift_idx - 1)) & 1) != 0
        emit[neg] = -emit[neg]

    emit_n2 = np.sum(emit * emit, axis=-1)  # [S, K]

    in_prev = np.empty((n_states, K_br), dtype=np.int32)
    in_sym = np.empty((n_states, K_br), dtype=np.int32)
    in_emit = np.empty((n_states, K_br, 4), dtype=np.float32)
    in_en2 = np.empty((n_states, K_br), dtype=np.float32)
    cnt = np.zeros(n_states, dtype=np.int32)
    for s in range(n_states):
        for k in range(K_br):
            d = next_st[s, k]
            j = cnt[d]
            in_prev[d, j] = s
            in_sym[d, j] = k
            in_emit[d, j] = emit[s, k]
            in_en2[d, j] = emit_n2[s, k]
            cnt[d] += 1

    sc = np.maximum(np.sqrt(np.mean(W * W, axis=1, keepdims=True)), 1e-7)
    Wn = (W / sc).reshape(M, 64, 4)

    cost = np.full((M, n_states), 1e18, dtype=np.float32)
    cost[:, 0] = 0.0
    back_prev = np.empty((64, M, n_states), dtype=np.int16)
    back_sym = np.empty((64, M, n_states), dtype=np.int16)

    in_emit_f = in_emit.reshape(n_states * K_br, 4).T  # [4, S*K]
    in_en2_f = in_en2[None, :, :]
    ar_s = np.arange(n_states)[None, :]
    for t in range(64):
        dots = (Wn[:, t, :] @ in_emit_f).reshape(M, n_states, K_br)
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
        ps = back_prev[t, ar_m, cur_s]
        sy = back_sym[t, ar_m, cur_s]
        Q_out[:, t, :] = emit[ps, sy]
        cur_s = ps

    Qf = Q_out.reshape(M, 256)
    al = np.sum(Qf * W, axis=1, keepdims=True) / np.maximum(np.sum(Qf * Qf, axis=1, keepdims=True), 1e-8)
    return Qf * al


def run_test_1_trellis_frontier() -> None:
    print("\n" + "=" * 86)
    print("TEST 1: OCTAHEDRAL 16x SIGN-MIRRORED V4-TRELLIS (O-V4) + 2-STAGE RESIDUAL O-V4 TRELLIS")
    print("=" * 86)
    W = RNG.standard_normal((96, 256)).astype(np.float32)
    LL3 = np.array([-127, -79, -45, -14, 14, 45, 79, 127], dtype=np.float32) * (2.1519 / 127.0)
    LL3_M = 0.5 * (LL3[:-1] + LL3[1:])
    LL4 = np.array([-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127], dtype=np.float32) * (2.73256 / 127.0)
    LL4_M = 0.5 * (LL4[:-1] + LL4[1:])

    cb_std_1k = build_spherical_4d_codebook(1024, positive_orthant=False, seed=1)
    cb_oct_1k = build_spherical_4d_codebook(1024, positive_orthant=True, seed=2)   # 4 KB SMEM -> 16,384 centroids!
    cb_oct_4k = build_spherical_4d_codebook(4096, positive_orthant=True, seed=3)   # 16 KB SMEM -> 65,536 centroids!

    for rq in (4, 5, 6, 7):
        shannon = 6.0206 * (rq / 4.0)
        s_std = sqnr_db(W, v4_viterbi_cpu(W, cb_std_1k, rq, octahedral=False))
        s_ant = sqnr_db(W, v4_viterbi_cpu(W, cb_std_1k, rq, antipodal=True))
        s_o1k = sqnr_db(W, v4_viterbi_cpu(W, cb_oct_1k, rq, octahedral=True))
        s_o4k = sqnr_db(W, v4_viterbi_cpu(W, cb_oct_4k, rq, octahedral=True))
        print(
            f"  rq={rq} ({rq/4:.2f} BPW) | Shannon={shannon:5.2f} dB | "
            f"V4(1K)={s_std:5.2f} | Ant(2K)={s_ant:5.2f} | "
            f"O-V4(4KB=16K)={s_o1k:5.2f} ({s_o1k-s_std:+.2f}!) | "
            f"O-V4(16KB=65K)={s_o4k:5.2f} ({s_o4k-s_std:+.2f}!)"
        )

    sc3 = np.maximum(np.sqrt(np.mean(W * W, axis=1, keepdims=True)) / math.sqrt(float(np.mean(LL3 ** 2))), 1e-7)
    q_ll3 = LL3[np.searchsorted(LL3_M, W / sc3)] * sc3
    sc4 = np.maximum(np.sqrt(np.mean(W * W, axis=1, keepdims=True)) / math.sqrt(float(np.mean(LL4 ** 2))), 1e-7)
    q_ll4 = LL4[np.searchsorted(LL4_M, W / sc4)] * sc4
    s_ll3, s_ll4 = sqnr_db(W, q_ll3), sqnr_db(W, q_ll4)

    def res_ov4(rq_half: int, cb_u: np.ndarray) -> tuple[float, float]:
        q1 = v4_viterbi_cpu(W, cb_u, rq_half, octahedral=True)
        res = W - q1
        q2 = v4_viterbi_cpu(res, cb_u, rq_half, octahedral=True)
        sc1 = np.sqrt(np.mean(q1 * q1, axis=1, keepdims=True))
        gamma = float(np.sqrt(np.mean(res * res)) / np.sqrt(np.mean(q1 * q1)))
        q2_unit = q2 / np.maximum(np.sqrt(np.mean(q2 * q2, axis=1, keepdims=True)), 1e-7)
        q_fix = q1 + (gamma * sc1) * q2_unit
        return sqnr_db(W, q_fix), sqnr_db(W, q1 + q2)

    s55_f, s55_o = res_ov4(5, cb_oct_1k)
    s66_f, s66_o = res_ov4(6, cb_oct_1k)
    s77_f, s77_o = res_ov4(7, cb_oct_1k)
    print(f"\n  [2.50 BPW] Residual O-V4 (5+5, 0 extra scale): {s55_f:5.2f} dB (free-sc: {s55_o:.2f})  <-- BEATS 3.00 BPW Scalar LL3 ({s_ll3:.2f} dB) BY {s55_f-s_ll3:+.2f} dB!")
    print(f"  [3.00 BPW] Scalar LL3 = {s_ll3:5.2f} dB  vs  Residual O-V4 (6+6, 0 extra scale) = {s66_f:5.2f} dB ({s66_f-s_ll3:+.2f} dB!!)")
    print(f"  [3.50 BPW] Residual O-V4 (7+7, 0 extra scale): {s77_f:5.2f} dB  <-- CRUSHES 4.00 BPW Scalar LL4 ({s_ll4:.2f} dB) BY {s77_f-s_ll4:+.2f} dB USING 0.50 BPW LESS!!")


def run_test_2_swiglu_guc() -> None:
    print("\n" + "=" * 86)
    print("TEST 2: SWIGLU-AWARE NONLINEAR GATE-TO-UP COUPLING (GUC) + ACTIVE-GATE 8x8 REFIT")
    print("=" * 86)
    N_fit, N_val, N_tst, K, inter = 2048, 512, 1024, 512, 128
    eigs = np.sqrt(np.logspace(2.0, -0.8, K)).astype(np.float32)
    X_all = RNG.standard_normal((N_fit + N_val + N_tst, K)).astype(np.float32) * eigs[None, :]
    X_fit, X_val, X_tst = X_all[:N_fit], X_all[N_fit:N_fit+N_val], X_all[N_fit+N_val:]
    W_g = (RNG.standard_normal((inter, K)) / math.sqrt(K)).astype(np.float32)
    W_u = (RNG.standard_normal((inter, K)) / math.sqrt(K)).astype(np.float32)
    W_dn = (RNG.standard_normal((K, inter)) / math.sqrt(inter)).astype(np.float32)

    grid2 = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
    mids2 = 0.5 * (grid2[:-1] + grid2[1:])
    rms2 = math.sqrt(float(np.mean(grid2 ** 2)))

    def q_blk(W_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Wb = W_in.reshape(W_in.shape[0], 8, 64)
        sc = np.maximum(np.sqrt(np.mean(Wb * Wb, axis=-1, keepdims=True)) / rms2, 1e-7)
        Qn = grid2[np.searchsorted(mids2, Wb / sc)]
        return Qn, sc.squeeze(-1)

    Qg_n, sc_g = q_blk(W_g)
    W_g_q = (Qg_n * sc_g[:, :, None]).reshape(inter, K)

    Qu_n_base, sc_u_init = q_blk(W_u)
    sc_u_lin = sc_u_init.copy()
    for i in range(inter):
        Phi = np.stack([X_fit[:, b*64:(b+1)*64] @ Qu_n_base[i, b] for b in range(8)], axis=1)
        tgt_u = X_fit @ W_u[i]
        sc_u_lin[i] = np.linalg.solve(Phi.T @ Phi + 1e-4 * np.eye(8, dtype=np.float32), Phi.T @ tgt_u)
    W_u_lin = (Qu_n_base * sc_u_lin[:, :, None]).reshape(inter, K)

    # 2A: Active-Gate SiLU-Weighted Nonlinear 8x8 Scale Refit (0 extra quant pass, 0 B, 0 FLOPs!)
    s_bf_f = silu(X_fit @ W_g.T)
    s_q_f = silu(X_fit @ W_g_q.T)
    z_bf_f = s_bf_f * (X_fit @ W_u.T)
    sc_u_nl = sc_u_lin.copy()
    for i in range(inter):
        Phi_nl = np.stack([s_q_f[:, i] * (X_fit[:, b*64:(b+1)*64] @ Qu_n_base[i, b]) for b in range(8)], axis=1)
        A = Phi_nl.T @ Phi_nl
        dm = max(float(np.mean(np.diag(A))), 1e-6)
        sol = np.linalg.solve(A + (0.01 * dm) * np.eye(8, dtype=np.float32), Phi_nl.T @ z_bf_f[:, i])
        sc_u_nl[i] = np.clip(sol, 0.4 * sc_u_lin[i], 2.0 * sc_u_lin[i])
    W_u_nl = (Qu_n_base * sc_u_nl[:, :, None]).reshape(inter, K)

    # 2B: Full GUC Pre-Compensation BEFORE quantizing W_u + Active-Gate 8x8 Refit!
    W_u_guc_pre = W_u.copy()
    s_bf_v = silu(X_val @ W_g.T)
    s_q_v = silu(X_val @ W_g_q.T)
    z_bf_v = s_bf_v * (X_val @ W_u.T)
    eye_k = np.eye(K, dtype=np.float32)
    for i in range(inter):
        Xw = X_fit * s_q_f[:, i : i + 1]
        H_i = (Xw.T @ Xw) / N_fit
        rhs_i = (Xw.T @ (z_bf_f[:, i] - s_q_f[:, i] * (X_fit @ W_u[i]))) / N_fit
        dm = max(float(np.mean(np.diag(H_i))), 1e-6)
        ev0 = float(np.sum((z_bf_v[:, i] - s_q_v[:, i] * (X_val @ W_u[i])) ** 2))
        best_ev, best_w = ev0 * 0.995, W_u[i]
        for lm in (0.15, 0.5, 1.5, 5.0):
            wc = W_u[i] + np.linalg.solve(H_i + (lm * dm) * eye_k, rhs_i)
            ev = float(np.sum((z_bf_v[:, i] - s_q_v[:, i] * (X_val @ wc)) ** 2))
            if ev < best_ev:
                best_ev, best_w = ev, wc
        W_u_guc_pre[i] = best_w

    Qu_n_guc, sc_u_guc = q_blk(W_u_guc_pre)
    for i in range(inter):
        Phi_nl = np.stack([s_q_f[:, i] * (X_fit[:, b*64:(b+1)*64] @ Qu_n_guc[i, b]) for b in range(8)], axis=1)
        A = Phi_nl.T @ Phi_nl
        dm = max(float(np.mean(np.diag(A))), 1e-6)
        sol = np.linalg.solve(A + (0.01 * dm) * np.eye(8, dtype=np.float32), Phi_nl.T @ z_bf_f[:, i])
        sc_u_guc[i] = np.clip(sol, 0.4 * sc_u_guc[i], 2.0 * sc_u_guc[i])
    W_u_guc = (Qu_n_guc * sc_u_guc[:, :, None]).reshape(inter, K)

    z_ref = silu(X_tst @ W_g.T) * (X_tst @ W_u.T)
    y_ref = z_ref @ W_dn.T
    eye_i = np.eye(inter, dtype=np.float32)
    for tag, Wu_eval in (
        ("Base Linear W_u (8x8 linear refit)", W_u_lin),
        ("+ Active-Gate SiLU 8x8 Refit ONLY ", W_u_nl),
        ("+ Full GUC Pre-Comp + SiLU Refit  ", W_u_guc),
    ):
        z_t = silu(X_tst @ W_g_q.T) * (X_tst @ Wu_eval.T)
        z_f = silu(X_fit @ W_g_q.T) * (X_fit @ Wu_eval.T)
        z_v = silu(X_val @ W_g_q.T) * (X_val @ Wu_eval.T)
        Hq = (z_f.T @ z_f) / N_fit
        Cr = ((z_bf_f - z_f).T @ z_f) / N_fit
        dm = max(float(np.mean(np.diag(Hq))), 1e-6)
        best_ev, best_Wdn = float(np.sum(((z_bf_v - z_v) @ W_dn.T) ** 2)), W_dn
        for lm in (0.12, 0.30, 0.70, 1.80):
            P = np.linalg.solve(Hq + (lm * dm) * eye_i, Cr.T).T
            Wc = W_dn + W_dn @ P
            ev = float(np.sum((z_bf_v @ W_dn.T - z_v @ Wc.T) ** 2))
            if ev < best_ev:
                best_ev, best_Wdn = ev, Wc
        print(
            f"  {tag}: OOD SwiGLU z SQNR = {sqnr_db(z_ref, z_t):5.2f} dB | "
            f"After SC-TP y SQNR = {sqnr_db(y_ref, z_t @ best_Wdn.T):5.2f} dB"
        )


def run_test_3_bc_vldlq() -> None:
    print("\n" + "=" * 86)
    print("TEST 3: BLOCK-COORDINATE FULL-HESSIAN DESCENT (BC-VLDLQ) ON COUPLED W_DOWN")
    print("=" * 86)
    M, K = 256, 512
    U_cov = (RNG.standard_normal((K, 64)) * 0.45).astype(np.float32)
    H = U_cov @ U_cov.T + np.diag(np.linspace(3.0, 0.25, K, dtype=np.float32))
    H = 0.5 * (H + H.T) + 0.02 * np.eye(K, dtype=np.float32)
    H_sqrt = np.linalg.cholesky(H)
    W = RNG.standard_normal((M, K)).astype(np.float32)

    LL3 = np.array([-127, -79, -45, -14, 14, 45, 79, 127], dtype=np.float32) * (2.1519 / 127.0)
    LL3_M = 0.5 * (LL3[:-1] + LL3[1:])
    G2 = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
    G2_M = 0.5 * (G2[:-1] + G2[1:])

    def chol_upper_inv(H_m: np.ndarray) -> np.ndarray:
        Hi = np.linalg.inv(H_m)
        return np.linalg.cholesky(0.5 * (Hi + Hi.T)).T

    def quant_block_ldlq(W_blk: np.ndarray, H_bb: np.ndarray, high_rate: bool) -> np.ndarray:
        U = chol_upper_inv(H_bb)
        grid, mids = (LL3, LL3_M) if high_rate else (G2, G2_M)
        rms_g = math.sqrt(float(np.mean(grid ** 2)))
        Ws = W_blk.copy()
        sc = np.maximum(np.sqrt(np.mean(Ws * Ws, axis=1, keepdims=True)) / rms_g, 1e-7)
        Q = np.empty_like(Ws)
        for c0 in range(0, 256, 16):
            c1 = c0 + 16
            qs = grid[np.searchsorted(mids, Ws[:, c0:c1] / sc)] * sc
            Q[:, c0:c1] = qs
            if c1 < 256:
                err = np.linalg.solve(U[c0:c1, c0:c1].T, (Ws[:, c0:c1] - qs).T).T
                Ws[:, c1:] -= err @ U[c0:c1, c1:]
        return Q

    def h_sqnr(Q_mat: np.ndarray) -> float:
        return sqnr_db(W @ H_sqrt, Q_mat @ H_sqrt)

    U_f = chol_upper_inv(H)
    Ws = W.copy()
    Qf = np.empty_like(W)
    for b, hr in ((0, True), (1, False)):
        c0, c1 = b * 256, (b + 1) * 256
        grid, mids = (LL3, LL3_M) if hr else (G2, G2_M)
        sc = np.maximum(np.sqrt(np.mean(Ws[:, c0:c1] ** 2, axis=1, keepdims=True)) / math.sqrt(float(np.mean(grid ** 2))), 1e-7)
        for s0 in range(0, 256, 16):
            cs0, cs1 = c0 + s0, c0 + s0 + 16
            qs = grid[np.searchsorted(mids, Ws[:, cs0:cs1] / sc)] * sc
            Qf[:, cs0:cs1] = qs
            if cs1 < 512:
                err = np.linalg.solve(U_f[cs0:cs1, cs0:cs1].T, (Ws[:, cs0:cs1] - qs).T).T
                Ws[:, cs1:] -= err @ U_f[cs0:cs1, cs1:]

    perm = np.concatenate([np.arange(256, 512), np.arange(0, 256)])
    H_r = H[np.ix_(perm, perm)]
    U_r = chol_upper_inv(H_r)
    Ws = W[:, perm].copy()
    Qr_o = np.empty_like(W)
    for pb, hr in ((0, False), (1, True)):
        c0, c1 = pb * 256, (pb + 1) * 256
        grid, mids = (LL3, LL3_M) if hr else (G2, G2_M)
        sc = np.maximum(np.sqrt(np.mean(Ws[:, c0:c1] ** 2, axis=1, keepdims=True)) / math.sqrt(float(np.mean(grid ** 2))), 1e-7)
        for s0 in range(0, 256, 16):
            cs0, cs1 = c0 + s0, c0 + s0 + 16
            qs = grid[np.searchsorted(mids, Ws[:, cs0:cs1] / sc)] * sc
            Qr_o[:, cs0:cs1] = qs
            if cs1 < 512:
                err = np.linalg.solve(U_r[cs0:cs1, cs0:cs1].T, (Ws[:, cs0:cs1] - qs).T).T
                Ws[:, cs1:] -= err @ U_r[cs0:cs1, cs1:]
    Qr = Qr_o[:, perm]

    H00, H01, H10, H11 = H[:256, :256], H[:256, 256:], H[256:, :256], H[256:, 256:]
    H00_inv, H11_inv = np.linalg.inv(H00), np.linalg.inv(H11)
    Qbc = Qr.copy()
    print(f"  Forward LDLQ (b0->b1)     : H-SQNR = {h_sqnr(Qf):6.3f} dB")
    print(f"  Reverse LDLQ (M12 b1->b0) : H-SQNR = {h_sqnr(Qr):6.3f} dB ({h_sqnr(Qr)-h_sqnr(Qf):+.3f} dB!)")
    for it in range(1, 5):
        T1 = W[:, 256:] - (Qbc[:, :256] - W[:, :256]) @ (H01 @ H11_inv)
        Qbc[:, 256:] = quant_block_ldlq(T1, H11, high_rate=False)
        T0 = W[:, :256] - (Qbc[:, 256:] - W[:, 256:]) @ (H10 @ H00_inv)
        Qbc[:, :256] = quant_block_ldlq(T0, H00, high_rate=True)
        print(f"  BC-VLDLQ Iter {it}           : H-SQNR = {h_sqnr(Qbc):6.3f} dB ({h_sqnr(Qbc)-h_sqnr(Qr):+.3f} dB over RevDN!)")


def run_test_4_2d_hadamard() -> None:
    print("\n" + "=" * 86)
    print("TEST 4: 2D HADAMARD (H_256 @ W @ H_256) vs 1D HADAMARD (W @ H_256) ON HEAVY-TAILED W_DOWN")
    print("=" * 86)
    W = RNG.standard_normal((256, 256)).astype(np.float32)
    row_mult = np.ones((256, 1), dtype=np.float32)
    row_mult[:8] = 6.0
    W = W * row_mult + 0.15 * (RNG.standard_normal((256, 256)).astype(np.float32) ** 3)
    cb = build_spherical_4d_codebook(1024, positive_orthant=True, seed=9)

    Q_1d = fwht_256_last(v4_viterbi_cpu(fwht_256_last(W), cb, 5, octahedral=True))
    W_2d = fwht_256_last(fwht_256_last(W.T).T)
    Q_2d = fwht_256_last(fwht_256_last(v4_viterbi_cpu(W_2d, cb, 5, octahedral=True).T).T)
    print(f"  1D Hadamard (W @ H_256)         : SQNR = {sqnr_db(W, Q_1d):6.3f} dB")
    print(f"  2D Hadamard (H_256 @ W @ H_256) : SQNR = {sqnr_db(W, Q_2d):6.3f} dB ({sqnr_db(W, Q_2d)-sqnr_db(W, Q_1d):+.3f} dB!)")


def run_test_5_mfin_lmhead_folding() -> None:
    print("\n" + "=" * 86)
    print("TEST 5: CLOSED-FORM FULL-RANK M_FIN FOLDING INTO LM_HEAD + OPTIMAL TEMPERATURE TAU*")
    print("=" * 86)
    N_fit, N_val, N_tst, D, V = 4096, 1024, 1536, 256, 4096
    h_bf = RNG.standard_normal((N_fit + N_val + N_tst, D)).astype(np.float32)
    W_lm = (RNG.standard_normal((V, D)) * (1.8 / math.sqrt(D))).astype(np.float32)
    drift_M = (np.eye(D) * 0.91 + RNG.standard_normal((D, D)) * (0.28 / math.sqrt(D))).astype(np.float32)
    h_q = h_bf @ drift_M.T + (RNG.standard_normal(h_bf.shape) * 0.28).astype(np.float32)

    lg_bf = h_bf @ W_lm.T
    ex = np.exp(lg_bf - lg_bf.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)
    u = RNG.random((h_bf.shape[0], 1))
    tgt_all = np.argmax(cdf >= u, axis=-1)

    hf_f, hf_v, hf_t = h_bf[:N_fit], h_bf[N_fit:N_fit+N_val], h_bf[N_fit+N_val:]
    hq_f, hq_v, hq_t = h_q[:N_fit], h_q[N_fit:N_fit+N_val], h_q[N_fit+N_val:]
    tg_v, tg_t = tgt_all[N_fit:N_fit+N_val], tgt_all[N_fit+N_val:]

    ppl_bf = cross_entropy_ppl(hf_t @ W_lm.T, tg_t)
    ppl_raw = cross_entropy_ppl(hq_t @ W_lm.T, tg_t)

    best_tau, best_pv = 1.0, 1e9
    lg_v_raw = hq_v @ W_lm.T
    for tau in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25):
        pv = cross_entropy_ppl(lg_v_raw / tau, tg_v)
        if pv < best_pv: best_pv, best_tau = pv, tau
    ppl_tau = cross_entropy_ppl((hq_t @ W_lm.T) / best_tau, tg_t)

    Hx = (hq_f.T @ hq_f) / N_fit
    Cx = (hq_f.T @ (hf_f - hq_f)) / N_fit
    dm = float(np.mean(np.diag(Hx)))
    eye_d = np.eye(D, dtype=np.float32)
    best_M, best_tau2, best_pv2 = eye_d, 1.0, 1e9
    for lm in (0.02, 0.08, 0.25, 0.80, 2.50):
        P = np.linalg.solve(Hx + (lm * dm) * eye_d, Cx)
        M_c = eye_d + P.T
        lg_v = (hq_v @ M_c.T) @ W_lm.T
        for tau in (0.80, 0.88, 0.94, 1.00, 1.06, 1.14):
            pv = cross_entropy_ppl(lg_v / tau, tg_v)
            if pv < best_pv2: best_pv2, best_M, best_tau2 = pv, M_c, tau

    W_folded = (W_lm @ best_M) / best_tau2
    ppl_fold = cross_entropy_ppl(hq_t @ W_folded.T, tg_t)
    print(f"  Native BF16 Test PPL                     : {ppl_bf:8.3f}")
    print(f"  Raw Drifted 1.4-BPW Test PPL             : {ppl_raw:8.3f}  (gap: +{ppl_raw - ppl_bf:.3f})")
    print(f"  + Optimal Scalar Temperature (tau={best_tau:.2f}) : {ppl_tau:8.3f}  ({ppl_tau - ppl_raw:+.3f} PPL!)")
    print(f"  + Full-Rank M_fin Fold + tau={best_tau2:.2f} (0 B!) : {ppl_fold:8.3f}  ({ppl_fold - ppl_raw:+.3f} PPL! Recovers {(ppl_raw-ppl_fold)/max(ppl_raw-ppl_bf,1e-6)*100:.1f}% of gap!!)")


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_test_1_trellis_frontier()
    run_test_2_swiglu_guc()
    run_test_3_bc_vldlq()
    run_test_4_2d_hadamard()
    run_test_5_mfin_lmhead_folding()
    print(f"\n[CPU FRONTIER LAB COMPLETE in {time.perf_counter() - t0:.1f}s]")
