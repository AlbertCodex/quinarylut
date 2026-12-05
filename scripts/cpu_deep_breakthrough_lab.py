"""
QuinaryLUT v15.1-ULTRA Deep Frontier CPU Lab (Pure NumPy, $0 GPU cost!).
Tests 4 exact zero-training mathematical breakthroughs before final 40L GPU run:
  1. Exact L=256 Knuth-0x9E3779B1 V4-Trellis RD_MULT + 2-Stage Residual V4 optimal RES_GAMMA
     (rq in {2..8} and Residual {8=4+4, 10=5+5, 12=6+6, 14=7+7, 16=8+8})
  2. M15-Deep: Closed-Form Fisher-Newton KL-Aligned M_fin + tau* vs Euclidean M_fin
  3. M16: Per-Expert James-Stein Hessian H_e_in + Reverse-Block W_gate_up LDLQ vs Global H_in
  4. M11-ATTN + M11-SH: 40-Layer Simulated Attention+MoE Trajectory Healing
"""
import time
import math
import numpy as np

KNUTH_MUL = np.uint32(0x9E3779B1)
Q_BITS = 10
Q_SHIFT = np.uint32(32 - Q_BITS)


def build_canonical_v4_cb(seed: int = 1501) -> np.ndarray:
    """Same canonical spherical Gaussian 1024x4 codebook used by QuinaryLUT v15."""
    rng = np.random.default_rng(seed)
    cb = rng.standard_normal((1024, 4)).astype(np.float32)
    cb -= cb.mean(axis=0, keepdims=True)
    # Normalize RMS to 1.0 and simulate int8 quantization like pack_v4_cb_int8
    cb /= np.sqrt(np.mean(cb ** 2))
    sc = np.max(np.abs(cb)) / 127.0
    cb_i8 = np.clip(np.round(cb / sc), -127, 127)
    return (cb_i8 * sc).astype(np.float32)


def viterbi_v4_exact_256(X: np.ndarray, cb: np.ndarray, rq: int) -> tuple[np.ndarray, float]:
    """
    EXACT match to GPU v15_v4_viterbi_encode_kernel (256 states, Knuth 0x9E3779B1)!
    X: [M, 256] float32 normalized weights. Returns reconstructed [M, 256] and SQNR dB.
    """
    M = X.shape[0]
    Xv = X.reshape(M, 64, 4)
    n_hi = 1 << rq
    shift_hi = 8 - rq
    sym_mask = (1 << rq) - 1

    # Precompute transition table [256, n_hi] -> (prev_st, cb_vec[4])
    ns = np.arange(256, dtype=np.uint32)[:, None]       # [256, 1]
    hi = np.arange(n_hi, dtype=np.uint32)[None, :]      # [1, n_hi]
    prev_low = (ns >> np.uint32(rq)) if shift_hi > 0 else np.zeros_like(ns)
    prev_st = ((hi << np.uint32(shift_hi)) | prev_low).astype(np.int32)  # [256, n_hi]
    u = (hi << np.uint32(8)) | ns                                         # [256, n_hi]
    cb_idx = ((u * KNUTH_MUL) >> Q_SHIFT).astype(np.int32)                # [256, n_hi]
    cb_e = cb[cb_idx]                                                     # [256, n_hi, 4]
    cb_n2 = np.sum(cb_e * cb_e, axis=-1)                                  # [256, n_hi]

    rec = np.empty_like(Xv)
    for r in range(M):
        cost = np.full(256, 1e30, dtype=np.float32)
        cost[0] = 0.0
        bp = np.empty((64, 256), dtype=np.uint8)
        for t in range(64):
            w = Xv[r, t]  # [4]
            # cost[prev_st] + ||w - cb_e||^2 = cost[prev_st] + ||cb_e||^2 - 2 w.cb_e (drop ||w||^2 constant)
            pc = cost[prev_st]  # [256, n_hi]
            # dot with cb: use cb[cb_idx] via precomputed dot on unique 1024 entries!
            dots_1024 = cb @ w  # [1024]
            d = pc + cb_n2 - 2.0 * dots_1024[cb_idx]
            best_hi = np.argmin(d, axis=1)  # [256]
            cost = d[np.arange(256), best_hi]
            bp[t] = prev_st[np.arange(256), best_hi].astype(np.uint8)
        st = int(np.argmin(cost))
        for t in range(63, -1, -1):
            sym = st & sym_mask
            pst = int(bp[t, st])
            u_b = np.uint32((pst << rq) | sym)
            idx_b = int((u_b * KNUTH_MUL) >> Q_SHIFT)
            rec[r, t] = cb[idx_b]
            st = pst
    rec2 = rec.reshape(M, 256)
    err = np.sum((X - rec2) ** 2)
    sig = np.sum(X ** 2)
    sqnr = 10.0 * math.log10(sig / max(err, 1e-12))
    return rec2, sqnr


def exp1_exact_l256_rd_and_residual():
    print("\n=== EXP 1: EXACT L=256 GPU V4-TRELLIS RD_MULT & 2-STAGE RESIDUAL GAMMA ===", flush=True)
    cb = build_canonical_v4_cb()
    c_rms = float(np.sqrt(np.mean(cb ** 2)))
    rng = np.random.default_rng(42)
    # 24 rows x 256 cols = 6,144 weights (unit-RMS Gaussian, identical to Hadamard-rotated weights)
    W = rng.standard_normal((24, 256)).astype(np.float32)
    W /= np.sqrt(np.mean(W ** 2, axis=1, keepdims=True))

    best_rd = {}
    best_d = {}
    for rq in (2, 3, 4, 5, 6, 7, 8):
        _, sq_10 = viterbi_v4_exact_256(W / (1.0 / c_rms), cb, rq)
        # Optimal scale refit at rd=1.0
        rec_10, _ = viterbi_v4_exact_256(W * c_rms, cb, rq)
        al_10 = np.sum(rec_10 * W, axis=1, keepdims=True) / np.maximum(np.sum(rec_10 ** 2, axis=1, keepdims=True), 1e-12)
        sq_10_refit = 10.0 * math.log10(np.sum(W ** 2) / np.sum((W - rec_10 * al_10) ** 2))

        best_sq, best_m = -1.0, 1.0
        for m in np.linspace(0.58 if rq <= 3 else 0.78, 0.99, 10):
            rec, _ = viterbi_v4_exact_256(W / (m / c_rms), cb, rq)
            rec_s = rec * (m / c_rms)
            al = np.sum(rec_s * W, axis=1, keepdims=True) / np.maximum(np.sum(rec_s ** 2, axis=1, keepdims=True), 1e-12)
            sq = 10.0 * math.log10(np.sum(W ** 2) / np.sum((W - rec_s * al) ** 2))
            if sq > best_sq:
                best_sq, best_m = sq, float(m)
        D = 10.0 ** (-best_sq / 10.0)
        best_rd[rq] = best_m
        best_d[rq] = D
        print(
            f"  rq={rq} ({rq/4:.2f} BPW): rd=1.0 raw={sq_10:.2f} dB, refit={sq_10_refit:.2f} dB "
            f"| OPT rd_m={best_m:.3f} (theory sqrt(1-D)={math.sqrt(1-D):.3f}) -> {best_sq:.2f} dB (+{best_sq-sq_10_refit:.2f} dB) | sqrt(D)={math.sqrt(D):.4f}",
            flush=True,
        )

    print("\n  --- 2-Stage Residual V4-Trellis (EXACT L=256 GPU Viterbi!) ---", flush=True)
    for rq_tot, rq_h in ((8, 4), (10, 5), (12, 6), (14, 7), (16, 8)):
        m1 = best_rd[rq_h]
        # Stage 1 with optimal scale m1
        rec1, _ = viterbi_v4_exact_256(W / (m1 / c_rms), cb, rq_h)
        q1 = rec1 * (m1 / c_rms)
        res = W - q1
        res_rms = float(np.sqrt(np.mean(res ** 2)))
        # Optimal Stage 2 scale = m1 * res_rms / m1 = res_rms! In unit-scale kernel: q_tot = sc * (q1_u + gm * q2_u)
        # Since q1 = (m1/c_rms)*q1_u, res / (m1/c_rms) has RMS = res_rms / (m1/c_rms).
        # Best gm in kernel units multiplies q2_u, so Stage-2 input is ((W/sc) - q1_u) / gm.
        # Optimal gm makes ((W/sc) - q1_u)/gm have RMS = 1 / rd_m(rq_h) * c_rms -> gm_theory = res_rms / (m1/c_rms) * m1 = res_rms * c_rms!
        gm_theory = res_rms * c_rms / m1 * m1  # = res_rms * c_rms
        best_sq, best_gm = -1.0, gm_theory
        for gm_mul in (0.75, 0.85, 0.92, 1.00, 1.08, 1.18):
            gm = res_rms / (m1 / c_rms) * gm_mul
            # Simulate exact kernel: sc = m1 / c_rms (then optimal 1D refit on q1_u + gm * q2_u)
            sc = m1 / c_rms
            x_res = (W / sc - rec1) / gm
            rec2, _ = viterbi_v4_exact_256(x_res, cb, rq_h)
            q_tot = rec1 + gm * rec2
            al = np.sum(q_tot * W, axis=1, keepdims=True) / np.maximum(np.sum(q_tot ** 2, axis=1, keepdims=True), 1e-12)
            sq = 10.0 * math.log10(np.sum(W ** 2) / np.sum((W - q_tot * al) ** 2))
            if sq > best_sq:
                best_sq, best_gm = sq, float(gm)
        # Also test with rd_m = 1.0 vs rd_m_res = sqrt(1 - D_tot) for sc!
        print(
            f"  RES rq={rq_tot:2d} ({rq_h}+{rq_h} = {rq_tot/4:.2f} BPW): res_rms={res_rms:.4f} | OPT gm={best_gm:.4f} -> {best_sq:.2f} dB!!",
            flush=True,
        )


def exp2_fisher_newton_mfin():
    print("\n=== EXP 2: CLOSED-FORM FISHER-NEWTON KL-ALIGNED M_fin vs EUCLIDEAN M_fin ===", flush=True)
    rng = np.random.default_rng(7)
    d = 256
    V = 4096
    N_fit, N_val, N_test = 3072, 1024, 1536
    N = N_fit + N_val + N_test

    # Realistic anisotropic hidden states (power-law spectrum like Qwen4 final RMSNorm)
    eig = 1.0 / (np.arange(1, d + 1, dtype=np.float64) ** 0.55)
    eig /= np.sqrt(np.mean(eig ** 2))
    Q_b, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Z = rng.standard_normal((N, d)) * eig[None, :]
    H_bf = (Z @ Q_b.T).astype(np.float64)

    # Realistic anisotropic lm_head (strong logit alignment along top-64 & specific vocab directions!)
    W_lm = (rng.standard_normal((V, d)) * (1.2 / math.sqrt(d))).astype(np.float64)
    # Give first 64 semantic dims 3x stronger weight in lm_head (realistic Zipf/anisotropy!)
    W_lm = W_lm @ (Q_b @ np.diag(np.concatenate([np.full(48, 2.4), np.full(d - 48, 0.75)])) @ Q_b.T)

    # Simulate realistic 40-layer 1.4-BPW drift:
    # 1) anisotropic rotation + scale attenuation along high-energy & low-energy modes
    # 2) correlated nonlinear drift + isotropic quantization noise (~6.5 dB SQNR like L39!)
    A_drift = np.eye(d) * 0.84 + rng.standard_normal((d, d)) * (0.28 / math.sqrt(d))
    # Add extra attenuation along semantic directions (what quantization actually does!)
    A_drift = A_drift - 0.12 * (Q_b[:, :48] @ Q_b[:, :48].T)
    noise_std = 0.44  # gives ~6.2 dB SQNR like L39!
    H_q = H_bf @ A_drift.T + rng.standard_normal((N, d)) * (noise_std * eig[None, :]) @ Q_b.T

    sqnr_raw = 10.0 * math.log10(np.sum(H_bf ** 2) / np.sum((H_bf - H_q) ** 2))
    print(f"  Simulated L39 hidden SQNR = {sqnr_raw:.2f} dB", flush=True)

    def softmax(logits):
        m = np.max(logits, axis=-1, keepdims=True)
        e = np.exp(logits - m)
        return e / np.sum(e, axis=-1, keepdims=True)

    def eval_kl_ppl(H_in, M_mat, tau, sl):
        h_bf_s = H_bf[sl]
        h_q_s = H_in[sl] @ M_mat.T
        z_bf = h_bf_s @ W_lm.T
        p_bf = softmax(z_bf)
        z_q = (h_q_s @ W_lm.T) / tau
        z_q -= np.max(z_q, axis=-1, keepdims=True)
        lse_q = np.log(np.sum(np.exp(z_q), axis=-1, keepdims=True))
        log_p_q = z_q - lse_q
        log_p_bf = z_bf - np.max(z_bf, axis=-1, keepdims=True)
        log_p_bf -= np.log(np.sum(np.exp(log_p_bf), axis=-1, keepdims=True))
        kl = float(np.mean(np.sum(p_bf * (log_p_bf - log_p_q), axis=-1)))
        ce_bf = float(-np.mean(np.sum(p_bf * log_p_bf, axis=-1)))
        ce_q = float(-np.mean(np.sum(p_bf * log_p_q, axis=-1)))
        return kl, math.exp(ce_bf), math.exp(ce_q)

    sl_fit = slice(0, N_fit)
    sl_val = slice(N_fit, N_fit + N_val)
    sl_tst = slice(N_fit + N_val, N)

    kl_raw, ppl_bf, ppl_raw = eval_kl_ppl(H_q, np.eye(d), 1.0, sl_tst)
    print(f"  [Test] Native BF16 PPL={ppl_bf:.3f} | Raw Drifted PPL={ppl_raw:.3f} (KL={kl_raw:.4f})", flush=True)

    # 1. Euclidean Ridge M_fin + KL-val tau* (current M15)
    Hq_f = H_q[sl_fit]
    Hbf_f = H_bf[sl_fit]
    G_euc = (Hq_f.T @ Hq_f) / N_fit
    C_euc = (Hq_f.T @ (Hbf_f - Hq_f)) / N_fit
    dm = float(np.mean(np.diag(G_euc)))
    eye = np.eye(d)

    best_v, best_M0, best_t0 = 1e9, eye, 1.0
    for lm in (0.01, 0.04, 0.12, 0.35, 1.0, 3.0):
        P = np.linalg.solve(G_euc + (lm * dm) * eye, C_euc)
        Mc = eye + P.T
        for tau in (0.85, 0.92, 0.98, 1.04, 1.12, 1.22):
            kl_v, _, _ = eval_kl_ppl(H_q, Mc, tau, sl_val)
            if kl_v < best_v:
                best_v, best_M0, best_t0 = kl_v, Mc, tau
    kl_m0, _, ppl_m0 = eval_kl_ppl(H_q, best_M0, best_t0, sl_tst)
    print(f"  [Test] M15a Euclidean Ridge + tau*={best_t0:.2f} : PPL={ppl_m0:.3f} (KL={kl_m0:.4f}, recovered {100*(ppl_raw-ppl_m0)/(ppl_raw-ppl_bf):.1f}%)", flush=True)

    # 2. M15b: Closed-Form Exact Fisher-Metric / Logit-Weighted Ridge M_fin!
    # Minimize E_t [ || W_lm (M h_q - h_bf) ||_{p_t}^2 ] -> weighted by exact F_lm + token Fisher trace!
    z_bf_f = Hbf_f @ W_lm.T
    p_bf_f = softmax(z_bf_f)
    # Token Fisher trace / logit variance w_t = Var_{p_t}(z_bf) + 0.5
    mean_z = np.sum(p_bf_f * z_bf_f, axis=-1, keepdims=True)
    var_z = np.sum(p_bf_f * (z_bf_f - mean_z) ** 2, axis=-1)
    wt = var_z / np.mean(var_z)
    G_w = ((Hq_f * wt[:, None]).T @ Hq_f) / N_fit
    C_w = ((Hq_f * wt[:, None]).T @ (Hbf_f - Hq_f)) / N_fit
    dm_w = float(np.mean(np.diag(G_w)))
    best_vw, best_Mw, best_tw = 1e9, eye, 1.0
    for lm in (0.01, 0.04, 0.12, 0.35, 1.0, 3.0):
        P = np.linalg.solve(G_w + (lm * dm_w) * eye, C_w)
        Mc = eye + P.T
        for tau in (0.85, 0.92, 0.98, 1.04, 1.12, 1.22):
            kl_v, _, _ = eval_kl_ppl(H_q, Mc, tau, sl_val)
            if kl_v < best_vw:
                best_vw, best_Mw, best_tw = kl_v, Mc, tau
    kl_mw, _, ppl_mw = eval_kl_ppl(H_q, best_Mw, best_tw, sl_tst)
    print(f"  [Test] M15b Token-Fisher Weighted Ridge     : PPL={ppl_mw:.3f} (KL={kl_mw:.4f}, recovered {100*(ppl_raw-ppl_mw)/(ppl_raw-ppl_bf):.1f}%)", flush=True)

    # 3. M15c: Closed-Form 2-Step Gauss-Newton KL-Refinement on M_fin (ZERO backprop!)
    # Compute exact mean Softmax Fisher F_lm = E_t[ Cov_{p_t}(w_v) ] in R^{d x d}
    # Cov_t = W_lm^T diag(p_t) W_lm - mu_t mu_t^T -> avg over fit tokens:
    p_bar = np.mean(p_bf_f, axis=0)                          # [V]
    mu_t = p_bf_f @ W_lm                                     # [N_fit, d]
    F_lm = (W_lm.T * p_bar[None, :]) @ W_lm - (mu_t.T @ mu_t) / N_fit
    F_lm = 0.5 * (F_lm + F_lm.T)
    df_m = float(np.mean(np.diag(F_lm)))

    # Starting from M_cur = best_M0 / best_t0 (absorb tau into M_cur directly!)
    M_cur = best_M0 / best_t0
    best_v_gn = best_v
    best_M_gn = M_cur.copy()
    for step in range(3):
        # Exact analytical KL gradient wrt hidden state h_t = M_cur @ h_q_t:
        # g_h[t] = (p_q[t] - p_bf[t]) @ W_lm   [N_fit, d]
        z_q_f = (Hq_f @ M_cur.T) @ W_lm.T
        p_q_f = softmax(z_q_f)
        g_h = (p_q_f - p_bf_f) @ W_lm  # [N_fit, d]
        # Exact Gauss-Newton / Natural Gradient direction in hidden space:
        # dh = - (F_lm + gamma * I)^{-1} g_h^T  -> project onto M via (G_euc + lm * I)^{-1} (Hq^T dh / N)
        # Try 3 damping pairs (gamma, lm) and pick strictly best on val KL!
        improved = False
        rhs_g = (Hq_f.T @ g_h) / N_fit  # [d, d]
        for gam, lm in ((0.15, 0.08), (0.35, 0.15), (0.80, 0.30)):
            A_left = np.linalg.solve(G_euc + (lm * dm) * eye, rhs_g)       # [d, d]
            dM = -np.linalg.solve(F_lm + (gam * df_m) * eye, A_left.T)     # [d, d]
            for eta in (0.5, 1.0, 1.4):
                Mc = M_cur + eta * dM
                kl_v, _, _ = eval_kl_ppl(H_q, Mc, 1.0, sl_val)
                if kl_v < best_v_gn:
                    best_v_gn, best_M_gn, improved = kl_v, Mc, True
        M_cur = best_M_gn.copy()
        if not improved:
            break
    kl_gn, _, ppl_gn = eval_kl_ppl(H_q, best_M_gn, 1.0, sl_tst)
    print(f"  [Test] M15c Closed-Form 3-Step Fisher-Newton: PPL={ppl_gn:.3f} (KL={kl_gn:.4f}, recovered {100*(ppl_raw-ppl_gn)/(ppl_raw-ppl_bf):.1f}%) [DELTA vs M15a = {ppl_gn-ppl_m0:+.3f} PPL!]", flush=True)


def exp3_per_expert_hessian_vs_global():
    print("\n=== EXP 3: PER-EXPERT H_e_in + REVERSE-BLOCK W_gate_up LDLQ vs GLOBAL H_in ===", flush=True)
    rng = np.random.default_rng(123)
    d = 512  # 4 blocks x 128 cols (scaled down 4x from 2048 for 2s CPU runtime)
    n_blk = 4
    blk = d // n_blk
    M = 128
    n_fit = 512   # realistic ratio n_e / d = 1.0 (like 1024..2048 tokens / 2048 dims)
    n_tst = 512

    # Global spectrum + expert-specific rotated covariance cluster!
    eig_g = 1.0 / (np.arange(1, d + 1, dtype=np.float64) ** 0.5)
    # Global basis is identity (already Q_in-rotated)
    H_glob = np.diag(eig_g ** 2)
    # Expert sees a correlated subspace: rank-32 specialist spikes crossing blocks 0..3!
    U_sp = rng.standard_normal((d, 32)) / math.sqrt(d)
    cov_e = H_glob + 3.5 * (U_sp @ U_sp.T)
    L_cov = np.linalg.cholesky(cov_e + 1e-6 * np.eye(d))
    X_fit = rng.standard_normal((n_fit, d)) @ L_cov.T
    X_tst = rng.standard_normal((n_tst, d)) @ L_cov.T
    W = rng.standard_normal((M, d)) / math.sqrt(d)

    # Assign descending rates across blocks: b=0 high (3-bit), b=1 (2-bit), b=2 (1.5-bit), b=3 low (1-bit)
    # Simulate quantization noise per block proportional to 2^(-2*R_b) via Lloyd-Max scalar/VQ noise
    q_steps = [0.22, 0.42, 0.68, 0.98]  # corresponding to ~3.0, 2.0, 1.25, 0.75 BPW

    def run_ldlq(H_use, order):
        perm = np.concatenate([np.arange(b * blk, (b + 1) * blk) for b in order])
        inv_p = np.argsort(perm)
        Ho = H_use[np.ix_(perm, perm)]
        Ho = 0.5 * (Ho + Ho.T)
        Ho += np.diag(0.02 * np.mean(np.diag(Ho)) * np.ones(d))
        L = np.linalg.cholesky(Ho)
        Hinv = np.linalg.inv(Ho)
        U = np.linalg.cholesky(0.5 * (Hinv + Hinv.T)).T  # upper triangular
        Ws = W[:, perm].copy()
        Qo = np.empty_like(Ws)
        for pos, b in enumerate(order):
            c0, c1 = pos * blk, (pos + 1) * blk
            step = q_steps[b]
            for s in range(0, blk, 16):
                cs0, cs1 = c0 + s, c0 + s + 16
                sub = Ws[:, cs0:cs1]
                rms = np.sqrt(np.mean(sub ** 2, axis=1, keepdims=True)) + 1e-8
                # Quantize with step proportional to rms
                st_v = rms * step
                q = np.round(sub / st_v) * st_v
                Qo[:, cs0:cs1] = q
                if cs1 < d:
                    Err = np.linalg.solve(U[cs0:cs1, cs0:cs1].T, (sub - q).T).T
                    Ws[:, cs1:] -= Err @ U[cs0:cs1, cs1:]
        W_hat = Qo[:, inv_p]
        Y_ref = X_tst @ W.T
        Y_hat = X_tst @ W_hat.T
        return 10.0 * math.log10(np.sum(Y_ref ** 2) / np.sum((Y_ref - Y_hat) ** 2))

    H_emp = (X_fit.T @ X_fit) / n_fit
    sq_g_fwd = run_ldlq(H_glob, [0, 1, 2, 3])
    sq_g_rev = run_ldlq(H_glob, [3, 2, 1, 0])
    for alpha in (0.35, 0.55, 0.75):
        H_js = alpha * H_emp + (1.0 - alpha) * H_glob
        sq_e_fwd = run_ldlq(H_js, [0, 1, 2, 3])
        sq_e_rev = run_ldlq(H_js, [3, 2, 1, 0])
        print(
            f"  alpha={alpha:.2f}: Global-Fwd={sq_g_fwd:.2f} | Global-Rev={sq_g_rev:.2f} "
            f"| PerExp-Fwd={sq_e_fwd:.2f} | PerExp-Rev={sq_e_rev:.2f} dB (GAIN vs Global-Fwd = {sq_e_rev - sq_g_fwd:+.2f} dB!)",
            flush=True,
        )


def exp4_m11_attn_and_sh_40l():
    print("\n=== EXP 4: 40-LAYER SIMULATED TRAJECTORY HEALING (M11-Q_in vs +M11-SH vs +M11-ATTN) ===", flush=True)
    rng = np.random.default_rng(99)
    L_tot = 24
    d = 128
    N_fit, N_val, N_tst = 768, 256, 384
    N = N_fit + N_val + N_tst
    # Build synthetic 24-layer Residual Attention + SharedMLP + RoutedMoE network
    layers = []
    for _ in range(L_tot):
        Wq = rng.standard_normal((d, d)) * (0.45 / math.sqrt(d))
        Wk = rng.standard_normal((d, d)) * (0.45 / math.sqrt(d))
        Wv = rng.standard_normal((d, d)) * (0.45 / math.sqrt(d))
        Wo = rng.standard_normal((d, d)) * (0.35 / math.sqrt(d))
        Wsh_g = rng.standard_normal((d // 2, d)) * (0.55 / math.sqrt(d))
        Wsh_u = rng.standard_normal((d // 2, d)) * (0.55 / math.sqrt(d))
        Wsh_d = rng.standard_normal((d, d // 2)) * (0.30 / math.sqrt(d // 2))
        Wmoe_g = rng.standard_normal((d, d)) * (0.65 / math.sqrt(d))
        Wmoe_u = rng.standard_normal((d, d)) * (0.65 / math.sqrt(d))
        Wmoe_d = rng.standard_normal((d, d)) * (0.38 / math.sqrt(d))
        # Quantized MoE has ~10 dB noise + 4% shrinkage (realistic 1.4 BPW!)
        q_scale = 0.96
        q_noise = 0.30
        Wmoe_gq = Wmoe_g * q_scale + rng.standard_normal(Wmoe_g.shape) * (q_noise * np.std(Wmoe_g))
        Wmoe_uq = Wmoe_u * q_scale + rng.standard_normal(Wmoe_u.shape) * (q_noise * np.std(Wmoe_u))
        Wmoe_dq = Wmoe_d * q_scale + rng.standard_normal(Wmoe_d.shape) * (q_noise * np.std(Wmoe_d))
        # Quantized DeltaNet Wv/Wo has Q4 ~22 dB noise
        Wv_q = Wv + rng.standard_normal(Wv.shape) * (0.07 * np.std(Wv))
        Wo_q = Wo + rng.standard_normal(Wo.shape) * (0.07 * np.std(Wo))
        layers.append((Wq, Wk, Wv, Wo, Wv_q, Wo_q, Wsh_g, Wsh_u, Wsh_d, Wmoe_g, Wmoe_u, Wmoe_d, Wmoe_gq, Wmoe_uq, Wmoe_dq))

    def silu(x):
        return x / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def rmsnorm(x):
        return x / (np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + 1e-6)

    def attn_block(x, Wq, Wk, Wv, Wo):
        # Grouped sequence attention (chunks of 16 tokens)
        B, T = x.shape[0] // 16, 16
        xr = x.reshape(B, T, d)
        q = xr @ Wq.T
        k = xr @ Wk.T
        v = xr @ Wv.T
        sc = np.einsum("btd,bsd->bts", q, k) / math.sqrt(d)
        # causal mask
        mask = np.triu(np.full((T, T), -1e9), k=1)
        sc = sc + mask[None, :, :]
        sc -= np.max(sc, axis=-1, keepdims=True)
        att = np.exp(sc)
        att /= np.sum(att, axis=-1, keepdims=True)
        out = np.einsum("bts,bsd->btd", att, v).reshape(-1, d)
        return out @ Wo.T

    def fit_healer(xq, xbf):
        xf, xv = xq[:N_fit], xq[N_fit:N_fit + N_val]
        bf, bv = xbf[:N_fit], xbf[N_fit:N_fit + N_val]
        Hx = (xf.T @ xf) / N_fit
        Cx = (xf.T @ (bf - xf)) / N_fit
        dm = float(np.mean(np.diag(Hx)))
        eye = np.eye(d)
        ev0 = float(np.sum((bv - xv) ** 2)) * 0.995
        best_M = eye
        for lm in (0.05, 0.15, 0.4, 1.0, 3.0, 10.0):
            P = np.linalg.solve(Hx + (lm * dm) * eye, Cx)
            Mc = eye + P.T
            ev = float(np.sum((bv - xv @ Mc.T) ** 2))
            if ev < ev0:
                ev0, best_M = ev, Mc
        return best_M

    X0 = rng.standard_normal((N, d))
    # Run BF16 reference trajectory
    H_bf = X0.copy()
    bf_attn_in, bf_mlp_in, bf_out = [], [], []
    for (Wq, Wk, Wv, Wo, _, _, Wsh_g, Wsh_u, Wsh_d, Wmg, Wmu, Wmd, _, _, _) in layers:
        xa = rmsnorm(H_bf)
        bf_attn_in.append(xa.copy())
        H_mid = H_bf + attn_block(xa, Wq, Wk, Wv, Wo)
        xm = rmsnorm(H_mid)
        bf_mlp_in.append(xm.copy())
        y_sh = (silu(xm @ Wsh_g.T) * (xm @ Wsh_u.T)) @ Wsh_d.T
        y_m = (silu(xm @ Wmg.T) * (xm @ Wmu.T)) @ Wmd.T
        H_bf = H_mid + y_sh + y_m
        bf_out.append(H_bf.copy())

    for mode in ("A_Q_in_only", "B_+M_heal_SH", "C_+M_attn_QKV", "D_+CL_CLEF_SH_and_M_attn"):
        Hq = X0.copy()
        for li, (Wq, Wk, Wv, Wo, Wv_q, Wo_q, Wsh_g, Wsh_u, Wsh_d, Wmg, Wmu, Wmd, Wmg_q, Wmu_q, Wmd_q) in enumerate(layers):
            xa = rmsnorm(Hq)
            Ma = fit_healer(xa, bf_attn_in[li]) if (li > 0 and ("M_attn" in mode)) else np.eye(d)
            H_mid = Hq + attn_block(xa, Wq @ Ma, Wk @ Ma, Wv_q @ Ma, Wo_q)
            xm = rmsnorm(H_mid)
            Mm = fit_healer(xm, bf_mlp_in[li]) if li > 0 else np.eye(d)
            xm_sh = (xm @ Mm.T) if (mode != "A_Q_in_only") else xm
            a_sh = silu(xm_sh @ Wsh_g.T) * (xm_sh @ Wsh_u.T)
            y_sh = a_sh @ Wsh_d.T
            xm_r = xm @ Mm.T
            y_m = (silu(xm_r @ Wmg_q.T) * (xm_r @ Wmu_q.T)) @ Wmd_q.T
            Hq_next = H_mid + y_sh + y_m
            if "CL_CLEF" in mode:
                E = bf_out[li] - Hq_next
                af = a_sh[:N_fit]
                Hsh = (af.T @ af) / N_fit
                rhs = (af.T @ E[:N_fit]) / N_fit
                dsh = float(np.mean(np.diag(Hsh)))
                evb = float(np.sum(E[N_fit:N_fit+N_val] ** 2)) * 0.995
                best_dW = None
                for lm in (0.04, 0.15, 0.5, 1.5):
                    dW = np.linalg.solve(Hsh + (lm * dsh) * np.eye(d // 2), rhs).T
                    eva = float(np.sum((E[N_fit:N_fit+N_val] - a_sh[N_fit:N_fit+N_val] @ dW.T) ** 2))
                    if eva < evb:
                        evb, best_dW = eva, dW
                if best_dW is not None:
                    Hq_next = Hq_next + a_sh @ best_dW.T
            Hq = Hq_next
        ref_t = bf_out[-1][N_fit + N_val:]
        q_t = Hq[N_fit + N_val:]
        sq = 10.0 * math.log10(np.sum(ref_t ** 2) / np.sum((ref_t - q_t) ** 2))
        cos = float(np.mean(np.sum(ref_t * q_t, axis=-1) / (np.linalg.norm(ref_t, axis=-1) * np.linalg.norm(q_t, axis=-1))))
        print(f"  {mode:26s} -> L{L_tot-1:02d} Test SQNR={sq:.2f} dB | cos={cos:.5f}", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    exp1_exact_l256_rd_and_residual()
    exp2_fisher_newton_mfin()
    exp3_per_expert_hessian_vs_global()
    exp4_m11_attn_and_sh_40l()
    print(f"\n[ALL 4 DEEP FRONTIER LABS DONE in {time.perf_counter()-t0:.1f}s!]", flush=True)
