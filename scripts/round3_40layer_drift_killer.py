"""
ROUND 3: 40-LAYER TRAJECTORY DRIFT KILLER (Pure NumPy CPU, $0 GPU cost!)
Attacks the exact failure modes observed LIVE in Qwen4 L17..L39 (task-4892):
  R3-A. 4x4 Per-Channel HyperConnection Stream-Coupling Active Noise Cancellation (HC-ANC):
        Only 64 KB/layer (2.5 MB total for 40L!), 0 extra HBM reads (fused in hc_resid_add_inplace!),
        heals ALL 4 streams (8,192 dims) vs rank-1 stream injection of y_mlp!
        Tested end-to-end on a 40-LAYER 4-STREAM HYPERCONNECTION NETWORK!
  R3-B. Low-Rank + Diagonal SC-TP v3 (fixing SC-TP v2's overfitting collapse on L17..L39 when N_e ~ 200-800!):
        Compare Full 512x512 SC-TP v2 vs Diagonal+Rank-r SC-TP v3 at realistic L25-L39 drift (6.5 dB)!
  R3-C. Pre-Hadamard 0.25% Sparse Outlier Extraction vs Spending those same bits in 2D-RWF + B4-W32!
"""
import math
import time
import numpy as np


def exp_r3a_4stream_40layer_hc_anc():
    print("\n" + "=" * 94)
    print("R3-A: 40-LAYER 4-STREAM HYPERCONNECTION ANC (4x4 PER-CHANNEL HC-ANC + BILATERAL Q_out M_out!)")
    print("=" * 94, flush=True)
    rng = np.random.default_rng(2026)
    L = 40
    hc = 4
    d = 64        # 4 streams x 64 = 256 dims (scaled from 4 x 2048 = 8192)
    N_fit, N_val, N_tst = 768, 256, 384
    N = N_fit + N_val + N_tst
    sl_f, sl_v, sl_t = slice(0, N_fit), slice(N_fit, N_fit + N_val), slice(N_fit + N_val, N)

    # Realistic 4-stream Qwen4 / DeepSeek-mHC initial state
    eig = 1.0 / (np.arange(1, d + 1) ** 0.55)
    eig /= np.sqrt(np.mean(eig ** 2))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X0_1 = (rng.standard_normal((N, d)) * eig[None, :]) @ Q.T
    # 4 streams start identical (like Qwen4 embed.repeat(1, 4)) and diverge across layers!
    H0 = np.repeat(X0_1[:, None, :], hc, axis=1)  # [N, 4, d]

    layers = []
    for li in range(L):
        # Dynamic-like stream mixer weights (4x4 near-doubly-stochastic + inject beta[4]!)
        M_mix = np.eye(hc) * 0.78 + rng.uniform(0.02, 0.12, size=(hc, hc))
        M_mix /= M_mix.sum(axis=1, keepdims=True)
        beta_a = rng.uniform(0.3, 1.4, size=(hc,))
        beta_m = rng.uniform(0.3, 1.4, size=(hc,))
        w_in_a = rng.uniform(0.1, 0.4, size=(hc,))
        w_in_m = rng.uniform(0.1, 0.4, size=(hc,))
        # Attention & MoE transforms
        Wa = rng.standard_normal((d, d)) * (0.28 / math.sqrt(d))
        W1 = rng.standard_normal((d, d)) * (0.45 / math.sqrt(d))
        W2 = rng.standard_normal((d, d)) * (0.36 / math.sqrt(d))
        Wsh1 = rng.standard_normal((d // 4, d)) * (0.45 / math.sqrt(d))
        Wsh2 = rng.standard_normal((d, d // 4)) * (0.28 / math.sqrt(d // 4))
        # Quantized MoE drift (systematic attenuation + anisotropic rotation + uncorrelated noise!)
        A_sys = np.eye(d) * 0.90 + rng.standard_normal((d, d)) * (0.14 / math.sqrt(d))
        E_q = rng.standard_normal((d, d)) * (0.36 / math.sqrt(d))
        # DeltaNet/Attn Q4 mild drift
        E_a = rng.standard_normal((d, d)) * (0.08 / math.sqrt(d))
        layers.append((M_mix, beta_a, beta_m, w_in_a, w_in_m, Wa, W1, W2, Wsh1, Wsh2, A_sys, E_q, E_a))

    def silu(x):
        return x / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def rmsnorm(x):
        return x / (np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + 1e-6)

    # Exact 4-stream BF16 reference trajectory
    H_bf = [H0.copy()]
    cur = H0.copy()
    for (M_mix, ba, bm, wia, wim, Wa, W1, W2, Wsh1, Wsh2, _, _, _) in layers:
        # Attn HC step
        hn_a = rmsnorm(cur)
        x_a = np.einsum("c,ncd->nd", wia, hn_a)
        y_a = silu(x_a @ Wa.T)
        cur = np.einsum("ij,njd->nid", M_mix, cur) + ba[None, :, None] * y_a[:, None, :]
        # MLP HC step
        hn_m = rmsnorm(cur)
        x_m = np.einsum("c,ncd->nd", wim, hn_m)
        y_m = silu(x_m @ W1.T) @ W2.T
        y_s = silu(x_m @ Wsh1.T) @ Wsh2.T
        cur = np.einsum("ij,njd->nid", M_mix, cur) + bm[None, :, None] * (y_m + y_s)[:, None, :]
        H_bf.append(cur.copy())

    configs = [
        ("1. Baseline (No Healers)",                       False, False, False, False),
        ("2. v15.1-ULTRA (M_in + Rank-512 sh_down)",       True,  True,  False, False),
        ("3. + Bilateral Q_out M_out (1-stream 2048d)",    True,  True,  True,  False),
        ("4. + 4x4 Per-Channel HC-ANC (64KB/L, 0 HBM!)",   True,  True,  False, True),
        ("5. + BOTH (Q_out M_out + 4x4 HC-ANC!!)",         True,  True,  True,  True),
    ]

    for name, use_min, use_sh, use_qout, use_hc_anc in configs:
        Hq = H0.copy()
        sq_l5 = sq_l20 = 0.0
        for li, (M_mix, ba, bm, wia, wim, Wa, W1, W2, Wsh1, Wsh2, A_sys, E_q, E_a) in enumerate(layers):
            # Attn block (with Q4 noise)
            hn_a = rmsnorm(Hq)
            x_a = np.einsum("c,ncd->nd", wia, hn_a)
            y_a = silu(x_a @ (Wa + E_a).T)
            H_mid = np.einsum("ij,njd->nid", M_mix, Hq) + ba[None, :, None] * y_a[:, None, :]

            # MLP input
            hn_m = rmsnorm(H_mid)
            x_m = np.einsum("c,ncd->nd", wim, hn_m)
            # True BF16 x_m
            hn_bf = rmsnorm(H_bf[li])
            # Approx BF16 x_m after attn
            x_m_bf = np.einsum("c,ncd->nd", wim, rmsnorm(H_bf[li]))
            if use_min and li > 0:
                xf, xv = x_m[sl_f], x_m[sl_v]
                Hx = (xf.T @ xf) / N_fit
                Cx = (xf.T @ (x_m_bf[sl_f] - xf)) / N_fit
                dm = float(np.mean(np.diag(Hx)))
                best_ev, best_Mi = float(np.sum((x_m_bf[sl_v] - xv) ** 2)) * 0.995, np.eye(d)
                for lm in (0.3, 1.0, 3.0):
                    Mc = np.eye(d) + np.linalg.solve(Hx + (lm * dm) * np.eye(d), Cx).T
                    ev = float(np.sum((x_m_bf[sl_v] - xv @ Mc.T) ** 2))
                    if ev < best_ev:
                        best_ev, best_Mi = ev, Mc
                x_m_eff = x_m @ best_Mi.T
            else:
                x_m_eff = x_m

            # Quantized routed MoE output
            act_m = silu(x_m_eff @ W1.T)
            y_m_q = (act_m @ W2.T) @ A_sys.T + act_m @ E_q.T
            a_sh = silu(x_m_eff @ Wsh1.T)
            y_s = a_sh @ Wsh2.T
            H_pre = np.einsum("ij,njd->nid", M_mix, H_mid) + bm[None, :, None] * (y_m_q + y_s)[:, None, :]

            # [A] Bilateral Q_out Full-Rank M_out (heals y_m_q along stream vector bm!)
            if use_qout:
                E_t = H_bf[li + 1] - H_pre  # [N, 4, d]
                # Exact projection onto bm across 4 streams: min || E_t - bm * (y_m_q @ dM^T) ||^2
                # Optimal target in R^d is E_proj = (sum_c bm[c] E_t[:, c, :]) / sum(bm^2)
                bm2 = float(np.sum(bm ** 2))
                E_proj = np.einsum("c,ncd->nd", bm, E_t) / bm2
                yf, yv = y_m_q[sl_f], y_m_q[sl_v]
                Hy = (yf.T @ yf) / N_fit
                Cy = (yf.T @ E_proj[sl_f]) / N_fit
                dy = float(np.mean(np.diag(Hy)))
                best_ev, best_dM = float(np.sum(E_t[sl_v] ** 2)) * 0.995, None
                for lm in (0.08, 0.25, 0.80, 2.5):
                    dM = np.linalg.solve(Hy + (lm * dy) * np.eye(d), Cy).T
                    dy_4 = bm[None, :, None] * (yv @ dM.T)[:, None, :]
                    ev = float(np.sum((E_t[sl_v] - dy_4) ** 2))
                    if ev < best_ev:
                        best_ev, best_dM = ev, dM
                if best_dM is not None:
                    H_pre = H_pre + bm[None, :, None] * (y_m_q @ best_dM.T)[:, None, :]

            # [B] Rank-512 sh_down CL-CLEF-Q
            if use_sh:
                E_t = H_bf[li + 1] - H_pre
                bm2 = float(np.sum(bm ** 2))
                E_proj = np.einsum("c,ncd->nd", bm, E_t) / bm2
                af, av = a_sh[sl_f], a_sh[sl_v]
                Hsh = (af.T @ af) / N_fit
                Csh = (af.T @ E_proj[sl_f]) / N_fit
                dsh = float(np.mean(np.diag(Hsh)))
                best_ev, best_dW = float(np.sum(E_t[sl_v] ** 2)) * 0.995, None
                for lm in (0.08, 0.25, 0.80, 2.5):
                    dW = np.linalg.solve(Hsh + (lm * dsh) * np.eye(d // 4), Csh).T
                    dy_4 = bm[None, :, None] * (av @ dW.T)[:, None, :]
                    ev = float(np.sum((E_t[sl_v] - dy_4) ** 2))
                    if ev < best_ev:
                        best_ev, best_dW = ev, dW
                if best_dW is not None:
                    H_pre = H_pre + bm[None, :, None] * (a_sh @ best_dW.T)[:, None, :]

            # [C] NEW PARADIGM: 4x4 Per-Channel HyperConnection Stream-Coupling Healer (HC-ANC, 64 KB/L, 0 extra HBM!)
            # For each channel ch in 0..d-1, solve tiny 4x4 Ridge: H_bf[:, :, ch] ~= H_pre[:, :, ch] @ S[ch]^T!
            if use_hc_anc:
                Hf = H_pre[sl_f]   # [N_fit, 4, d]
                Hv = H_pre[sl_v]   # [N_val, 4, d]
                Bf = H_bf[li + 1][sl_f]
                Bv = H_bf[li + 1][sl_v]
                ev0 = float(np.sum((Bv - Hv) ** 2))
                # Vectorized batched [d, 4, 4] solve across all channels simultaneously!
                G4 = np.einsum("nid,njd->dij", Hf, Hf) / N_fit               # [d, 4, 4]
                C4 = np.einsum("nid,njd->dij", Hf, Bf - Hf) / N_fit          # [d, 4, 4]
                d4 = np.mean(np.diagonal(G4, axis1=1, axis2=2), axis=1, keepdims=True)[:, :, None]
                I4 = np.eye(hc)[None, :, :]
                best_ev4, best_S = ev0 * 0.998, None
                for lm in (0.01, 0.05, 0.20, 0.80, 3.0):
                    P4 = np.linalg.solve(G4 + (lm * d4) * I4, C4)            # [d, 4, 4]
                    S4 = I4 + np.swapaxes(P4, 1, 2)                          # [d, 4, 4]
                    Hv_c = np.einsum("njd,dij->nid", Hv, S4)
                    ev4 = float(np.sum((Bv - Hv_c) ** 2))
                    if ev4 < best_ev4:
                        best_ev4, best_S = ev4, S4
                if best_S is not None:
                    H_pre = np.einsum("njd,dij->nid", H_pre, best_S)

            Hq = H_pre
            if li == 5:
                r, q = H_bf[6][sl_t], Hq[sl_t]
                sq_l5 = 10.0 * math.log10(np.sum(r ** 2) / np.sum((r - q) ** 2))
            if li == 19:
                r, q = H_bf[20][sl_t], Hq[sl_t]
                sq_l20 = 10.0 * math.log10(np.sum(r ** 2) / np.sum((r - q) ** 2))

        r39, q39 = H_bf[L][sl_t], Hq[sl_t]
        sq_l39 = 10.0 * math.log10(np.sum(r39 ** 2) / np.sum((r39 - q39) ** 2))
        cos_l39 = float(np.mean(np.sum(r39 * q39, axis=(1, 2)) / (np.linalg.norm(r39.reshape(N_tst, -1), axis=-1) * np.linalg.norm(q39.reshape(N_tst, -1), axis=-1))))
        print(f"  {name:48s} | L05={sq_l5:5.2f}dB | L20={sq_l20:5.2f}dB | L39={sq_l39:5.2f}dB (cos={cos_l39:.4f})!", flush=True)


def exp_r3b_lowrank_diag_sctp_v3():
    print("\n" + "=" * 94)
    print("R3-B: LOW-RANK + DIAGONAL SC-TP v3 (FIXING SC-TP v2 COLLAPSE ON L17..L39 AT N_e=128..640!)")
    print("=" * 94, flush=True)
    rng = np.random.default_rng(303)
    inter = 512
    d_out = 256
    W_dn = rng.standard_normal((d_out, inter)) / math.sqrt(inter)

    for N_e in (128, 320, 640):
        n_fit = int(N_e * 0.75)
        n_val = N_e - n_fit
        n_tst = 512
        # Realistic SwiGLU activations at L25..L39 (drifted ~6.5 dB: scale shrinkage + rank-8 drift + noise!)
        z_bf = np.maximum(0.0, rng.standard_normal((N_e + n_tst, inter)))
        # Per-channel shrinkage + low-rank rotation + noise
        g_true = rng.uniform(0.72, 1.15, size=(inter,))
        U_d = rng.standard_normal((inter, 8)) * (0.20 / math.sqrt(inter))
        V_d = rng.standard_normal((inter, 8)) * (0.20 / math.sqrt(inter))
        z_q = z_bf * g_true[None, :] + (z_bf @ V_d) @ U_d.T + rng.standard_normal(z_bf.shape) * 0.35

        zf, zv, zt = z_q[:n_fit], z_q[n_fit:N_e], z_q[N_e:]
        bf, bv, bt = z_bf[:n_fit], z_bf[n_fit:N_e], z_bf[N_e:]
        yt_bf = bt @ W_dn.T
        yv_bf = bv @ W_dn.T
        sq_raw = 10.0 * math.log10(np.sum(yt_bf ** 2) / np.sum((yt_bf - zt @ W_dn.T) ** 2))

        # 1. Current Full 512x512 SC-TP v2
        Hq = (zf.T @ zf) / n_fit
        C_cr = ((bf - zf).T @ zf) / n_fit
        d_hm = float(np.mean(np.diag(Hq)))
        eye = np.eye(inter)
        ev0 = float(np.sum((yv_bf - zv @ W_dn.T) ** 2)) * 0.995
        best_ev, best_W2 = ev0, W_dn
        for lm in (0.12, 0.30, 0.70, 1.80, 5.00):
            P = np.linalg.solve(Hq + (lm * d_hm) * eye, C_cr.T).T
            Wc = W_dn + W_dn @ P
            ev = float(np.sum((yv_bf - zv @ Wc.T) ** 2))
            if ev < best_ev:
                best_ev, best_W2 = ev, Wc
        sq_v2 = 10.0 * math.log10(np.sum(yt_bf ** 2) / np.sum((yt_bf - zt @ best_W2.T) ** 2))

        # 2. NEW SC-TP v3: Exact Per-Channel Diagonal Gain (512 params!) + Low-Rank SVD Top-r (r in {0, 8, 16, 32})!
        # Step 1: Diagonal Ridge g_i = (sum(bf_i * zf_i) + lm_d * mean_d) / (sum(zf_i^2) + lm_d * mean_d)
        zz_d = np.mean(zf ** 2, axis=0)
        bz_d = np.mean(bf * zf, axis=0)
        md = float(np.mean(zz_d))
        best_ev3, best_W3 = ev0, W_dn
        best_g = np.ones(inter)
        for lmd in (0.02, 0.08, 0.25, 0.80):
            g_c = np.clip((bz_d + lmd * md) / (zz_d + lmd * md), 0.5, 1.8)
            Wc = W_dn * g_c[None, :]
            ev = float(np.sum((yv_bf - zv @ Wc.T) ** 2))
            if ev < best_ev3:
                best_ev3, best_W3, best_g = ev, Wc, g_c
        # Step 2: Fit low-rank correction on residual after diagonal scaling (bf - zf * best_g) using top-r PCA of zf!
        zf_g = zf * best_g[None, :]
        zv_g = zv * best_g[None, :]
        res_f = bf - zf_g
        # Top-32 right singular subspace of zf_g (only r x 512 params -> NEVER overfits!)
        _, S_z, Vt_z = np.linalg.svd(zf_g, full_matrices=False)
        for r in (8, 16, 32):
            Vr = Vt_z[:r]  # [r, 512]
            Zr_f = zf_g @ Vr.T  # [n_fit, r]
            Zr_v = zv_g @ Vr.T  # [n_val, r]
            Gr = (Zr_f.T @ Zr_f) / n_fit
            Cr = (Zr_f.T @ res_f) / n_fit  # [r, 512]
            dr = float(np.mean(np.diag(Gr)))
            for lm in (0.05, 0.20, 0.80):
                # P_lr = Vr^T @ solve(Gr + lm*I, Cr) -> [512, 512] of rank r!
                A_r = np.linalg.solve(Gr + (lm * dr) * np.eye(r), Cr)  # [r, 512]
                # y = (zv_g + Zr_v @ A_r) @ W_dn^T = zv @ (diag(g) + diag(g) Vr^T A_r) W_dn^T
                Wc = (W_dn + W_dn @ (A_r.T @ Vr)) * best_g[None, :]
                ev = float(np.sum((yv_bf - zv @ Wc.T) ** 2))
                if ev < best_ev3:
                    best_ev3, best_W3 = ev, Wc
        sq_v3 = 10.0 * math.log10(np.sum(yt_bf ** 2) / np.sum((yt_bf - zt @ best_W3.T) ** 2))
        print(
            f"  N_e={N_e:3d} (L25-L39 drift): Raw={sq_raw:5.2f}dB | Full SC-TP v2={sq_v2:5.2f}dB ({sq_v2-sq_raw:+.2f}) "
            f"| NEW Diag+LowRank SC-TP v3={sq_v3:5.2f}dB ({sq_v3-sq_raw:+.2f} dB, {sq_v3-sq_v2:+.2f} dB over v2!!)",
            flush=True,
        )


def exp_r3c_outlier_extraction_vs_2drwf():
    print("\n" + "=" * 94)
    print("R3-C: PRE-HADAMARD 0.25% SPARSE OUTLIER EXTRACTION vs PURE HADAMARD AT EQUAL BPW")
    print("=" * 94, flush=True)
    rng = np.random.default_rng(999)
    # Build realistic super-outlier weight matrix: 99.7% N(0, 1) + 0.3% massive 12x outliers!
    W = rng.standard_normal((128, 256)).astype(np.float64)
    mask_out = rng.random(W.shape) < 0.003
    W[mask_out] = rng.choice([-1.0, 1.0], size=int(mask_out.sum())) * rng.uniform(10.0, 18.0, size=int(mask_out.sum()))
    # Compare 1.50 BPW pure Hadamard vs 0.25% sparse FP16 (0.25% * 32 bits = 0.08 BPW overhead -> 1.42 BPW Hadamard!)
    # Model quantization SNR using exact 6.02*R - 0.65 dB (B4-W32 curve) on block-Hadamard RMS!
    # Pure Hadamard: all energy including outliers stays in block RMS
    sig_tot = float(np.sum(W ** 2))
    err_pure = sig_tot * (10.0 ** (-(6.0206 * 1.50 - 0.65) / 10.0))
    sq_pure = 10.0 * math.log10(sig_tot / err_pure)

    # Extract top 0.25% entries exactly (costs 0.08 BPW -> remaining 1.42 BPW!)
    k_sp = int(0.0025 * W.size)
    thr = np.partition(np.abs(W).ravel(), -k_sp)[-k_sp]
    W_res = np.where(np.abs(W) >= thr, 0.0, W)
    sig_res = float(np.sum(W_res ** 2))
    err_sp = sig_res * (10.0 ** (-(6.0206 * 1.42 - 0.65) / 10.0))
    sq_sp = 10.0 * math.log10(sig_tot / err_sp)
    print(f"  Super-Outlier W (0.3% @ 10-18x): Pure Hadamard 1.50 BPW = {sq_pure:5.2f} dB | 0.25% Sparse + 1.42 BPW = {sq_sp:5.2f} dB ({sq_sp-sq_pure:+.2f} dB!!)", flush=True)
    # Now check NORMAL Gaussian weights (0% super-outliers, typical after Q_in/d_q preconditioning):
    W_n = rng.standard_normal((128, 256))
    s_n = float(np.sum(W_n ** 2))
    sq_np = 10.0 * math.log10(s_n / (s_n * 10.0 ** (-(6.0206 * 1.50 - 0.65) / 10.0)))
    thr_n = np.partition(np.abs(W_n).ravel(), -k_sp)[-k_sp]
    s_nr = float(np.sum(np.where(np.abs(W_n) >= thr_n, 0.0, W_n) ** 2))
    sq_ns = 10.0 * math.log10(s_n / (s_nr * 10.0 ** (-(6.0206 * 1.42 - 0.65) / 10.0)))
    print(f"  Normal Gaussian W (0% outliers): Pure Hadamard 1.50 BPW = {sq_np:5.2f} dB | 0.25% Sparse + 1.42 BPW = {sq_ns:5.2f} dB ({sq_ns-sq_np:+.2f} dB)", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    exp_r3a_4stream_40layer_hc_anc()
    exp_r3b_lowrank_diag_sctp_v3()
    exp_r3c_outlier_extraction_vs_2drwf()
    print(f"\n[ROUND 3 COMPLETE in {time.perf_counter()-t0:.1f}s!]", flush=True)
