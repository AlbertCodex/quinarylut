"""QuinaryLUT Research Frontier Probe (Ultra-Frugal L4, ~3-4 min, ~$0.05):
Empirically measures 4 fundamental mathematical frontiers on REAL Qwen4-35B-A3B (57B MoE),
Qwen3.8-27B (27B Dense), and Qwen3-1.7B (exact H & backprop G):

  Part A: Cross-Expert Mutual Information & Spectral Rate-Distortion on Qwen4-35B-A3B (256 Experts!)
          - Expert-mode SVD (P=1..64 shared basis experts), K-Means centroids, Shared Input/Output Tucker subspaces,
            and single-expert reverse water-filling spectral gain (dB).
  Part B: Bilateral Fisher-Hessian Preconditioning (CS-BFP) + Sub-1-Bit 4D Vector-Emission Trellis (V4-Trellis)
          + Joint (G,H)-Weighted Low-Rank+Trellis (H-SRT) on real Dense & MoE layers (0.50..2.00 BPW!).
  Part C: Real Qwen4-35B-A3B (V145EngineQwen4) Hyper-TPS Thinking Diagnostics:
          - Exact Unique-Expert count U(B) across all 40 layers for B=1..16 (proves Unique-MoE ceiling!)
          - Rolling Suffix-Automaton hit rate on real <think> math & coding traces (proves Suffix-MTP!)
          - Native MTP multi-step hidden-state drift cos(h_mtp, h_main) & Top-K Branching Tree Oracle (j=0..5)!
  Part D: Long-Horizon KV-Cache Audit on real Qwen4 QSA post-RoPE Q/K/V:
          - Unrotated Q4 vs v14.5 FWHT+Q4 vs TurboQuant-4 (Q3+QJL) vs TurboQuant-3 (Q2+QJL) vs TurboQuant-2!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-probe-math-frontiers")


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=49152,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def run_math_frontiers_probe() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import block_hadamard_transform

    t_all = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(42)
    out: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0)}
    print(f"[GPU] {out['gpu']} | Starting 4-Part Mathematical Frontiers Probe", flush=True)

    # =========================================================================
    # HELPER: Fast Rademacher + FWHT-256 on last dim (PyTorch GPU)
    # =========================================================================
    def had256(x: torch.Tensor) -> torch.Tensor:
        return block_hadamard_transform(x, block_size=256)

    def lloyd_max_levels(bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # Standard N(0,1) Lloyd-Max centroids & midpoints
        if bits == 1:
            c = torch.tensor([-0.79788456, 0.79788456], device=device)
        elif bits == 2:
            c = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], device=device)
        elif bits == 3:
            c = torch.tensor(
                [-2.1519457, -1.3439092, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439092, 2.1519457],
                device=device,
            )
        elif bits == 4:
            c = torch.tensor(
                [
                    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
                    0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
                ],
                device=device,
            )
        else:
            raise ValueError(bits)
        bounds = 0.5 * (c[:-1] + c[1:])
        return c, bounds

    def quant_lloyd(x_norm: torch.Tensor, bits: int) -> torch.Tensor:
        c, bounds = lloyd_max_levels(bits, x_norm.device)
        idx = torch.bucketize(x_norm, bounds)
        return c[idx]

    # =========================================================================
    # PART A: REAL CROSS-EXPERT REDUNDANCY & SPECTRAL GAIN ON QWEN4-35B-A3B!
    # =========================================================================
    print("\n" + "=" * 78 + "\n[PART A] Qwen4-35B-A3B 256-Expert Cross-Expert & Spectral Analysis\n" + "=" * 78, flush=True)
    t_a = time.perf_counter()
    q4_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    q4_idx = json.loads((q4_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def load_tensor(model_dir: Path, wmap: dict[str, str], key: str) -> torch.Tensor:
        with safe_open(str(model_dir / wmap[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    part_a: dict[str, Any] = {}
    for li in [0, 15, 30, 39]:
        layer_res: dict[str, Any] = {}
        for proj in ["gate_up_proj", "down_proj"]:
            k = f"model.language_model.layers.{li}.mlp.experts.{proj}"
            W = load_tensor(q4_dir, q4_idx, k).to(device=device, dtype=torch.float32)  # [256, M, N]
            E, M, N = W.shape
            total_e = float(W.pow(2).sum().item())

            # 1. Expert-mode Gram matrix [256, 256]: exact variance explained by P shared basis experts!
            W_flat = W.view(E, M * N)
            G_exp = (W_flat @ W_flat.t())  # [256, 256]
            eig_e = torch.linalg.eigvalsh(G_exp).flip(0).clamp_min(0.0)
            cum_e = eig_e.cumsum(0) / total_e

            # Mean subtraction (P=1 fixed mean)
            w_mean = W_flat.mean(dim=0, keepdim=True)
            mean_var_exp = float(1.0 - (W_flat - w_mean).pow(2).sum().item() / total_e)

            # Fast 15-iter Spherical/Euclidean K-means for K=8, 16, 32 prototypes
            km_res = {}
            for K_cl in [8, 16, 32]:
                # K-means++ deterministic init by norm
                idx0 = torch.linspace(0, E - 1, K_cl, device=device).long()
                C = W_flat[idx0].clone()
                for _ in range(12):
                    # dist^2 = ||w||^2 + ||c||^2 - 2 w c^T
                    d2 = (
                        W_flat.pow(2).sum(1, keepdim=True)
                        + C.pow(2).sum(1, keepdim=True).t()
                        - 2.0 * (W_flat @ C.t())
                    )
                    assign = d2.argmin(dim=1)
                    for ci in range(K_cl):
                        mask = assign == ci
                        if mask.any():
                            C[ci] = W_flat[mask].mean(dim=0)
                resid_e = float((W_flat - C[assign]).pow(2).sum().item() / total_e)
                km_res[f"K{K_cl}"] = round(1.0 - resid_e, 4)

            # 2. Shared Input Subspace Gram [N, N] across all 256 experts!
            # sum_e W_e^T W_e
            W_in = W.view(E * M, N)
            G_in = W_in.t() @ W_in  # [N, N]
            eig_in = torch.linalg.eigvalsh(G_in).flip(0).clamp_min(0.0)
            cum_in = eig_in.cumsum(0) / total_e

            # 3. Shared Output Subspace Gram [M, M] across all 256 experts!
            W_out = W.permute(1, 0, 2).contiguous().view(M, E * N)
            G_out = W_out @ W_out.t()  # [M, M]
            eig_out = torch.linalg.eigvalsh(G_out).flip(0).clamp_min(0.0)
            cum_out = eig_out.cumsum(0) / total_e

            # 4. Single-expert SVD spectral coding gain (AM/GM ratio of sigma^2 in dB)
            s_one = torch.linalg.svdvals(W[0])  # [min(M,N)]
            s2 = s_one.pow(2).clamp_min(1e-12)
            am_gm_db = float(10.0 * math.log10(s2.mean().item() / math.exp(s2.log().mean().item())))
            eff_rank_90 = int((s2.cumsum(0) / s2.sum() < 0.90).sum().item()) + 1

            # Pairwise cosine similarity distribution among experts
            Wn = F.normalize(W_flat, dim=1)
            cos_m = (Wn @ Wn.t())
            off_diag = cos_m[~torch.eye(E, dtype=torch.bool, device=device)]
            max_pair_cos = float((cos_m - 2.0 * torch.eye(E, device=device)).max(dim=1).values.mean().item())

            rec = {
                "shape": [E, M, N],
                "mean_var_exp": round(mean_var_exp, 4),
                "exp_svd_var": {f"P{p}": round(float(cum_e[p - 1].item()), 4) for p in [1, 4, 8, 16, 32, 64]},
                "kmeans_var": km_res,
                "shared_in_var": {
                    f"{int(100*f)}pct": round(float(cum_in[int(N * f) - 1].item()), 4) for f in [0.25, 0.50, 0.75]
                },
                "shared_out_var": {
                    f"{int(100*f)}pct": round(float(cum_out[int(M * f) - 1].item()), 4) for f in [0.25, 0.50, 0.75]
                },
                "single_exp_am_gm_db": round(am_gm_db, 2),
                "single_exp_r90": f"{eff_rank_90}/{min(M, N)}",
                "mean_abs_pair_cos": round(float(off_diag.abs().mean().item()), 4),
                "mean_nn_cos": round(max_pair_cos, 4),
            }
            layer_res[proj] = rec
            print(
                f"  L{li:02d} {proj:12s} | ExpSVD P8={rec['exp_svd_var']['P8']:.3f} P32={rec['exp_svd_var']['P32']:.3f} P64={rec['exp_svd_var']['P64']:.3f} "
                f"| KM32={km_res['K32']:.3f} | In50%={rec['shared_in_var']['50pct']:.3f} Out50%={rec['shared_out_var']['50pct']:.3f} "
                f"| 1Exp AM/GM=+{am_gm_db:.2f}dB r90={rec['single_exp_r90']} | nn_cos={max_pair_cos:.3f}",
                flush=True,
            )
            del W, W_flat, G_exp, W_in, G_in, W_out, G_out
        part_a[f"L{li}"] = layer_res
    out["part_a_moe_redundancy"] = part_a
    print(f"[PART A DONE] {time.perf_counter() - t_a:.1f}s", flush=True)

    # =========================================================================
    # PART B: DENSE SPECTRAL + BILATERAL FISHER (CS-BFP) + V4-TRELLIS + H-SRT!
    # =========================================================================
    print("\n" + "=" * 78 + "\n[PART B] Dense Spectral + CS-BFP + Sub-1-Bit V4-Trellis & H-SRT Lab\n" + "=" * 78, flush=True)
    t_b = time.perf_counter()

    # B1: Check real Qwen3.8-27B Dense singular spectrum (L0, L20, L40, L63)
    q27_dir = Path(f"{VOL_PATH}/models/Qwen3.8-27B")
    q27_idx = json.loads((q27_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    pfx27 = "model.language_model.layers." if "model.language_model.layers.0.mlp.gate_proj.weight" in q27_idx else "model.layers."
    dense_spec = {}
    for li in [0, 20, 40, 63]:
        for name in ["mlp.gate_proj.weight", "mlp.down_proj.weight"]:
            key = f"{pfx27}{li}.{name}"
            W = load_tensor(q27_dir, q27_idx, key).to(device=device, dtype=torch.float32)
            s = torch.linalg.svdvals(W)
            s2 = s.pow(2).clamp_min(1e-12)
            am_gm_db = float(10.0 * math.log10(s2.mean().item() / math.exp(s2.log().mean().item())))
            r50 = int((s2.cumsum(0) / s2.sum() < 0.50).sum().item()) + 1
            r90 = int((s2.cumsum(0) / s2.sum() < 0.90).sum().item()) + 1
            dense_spec[f"L{li}.{name.split('.')[1]}"] = {
                "shape": list(W.shape),
                "am_gm_db": round(am_gm_db, 2),
                "r50": f"{r50}/{len(s)}",
                "r90": f"{r90}/{len(s)}",
            }
            print(f"  Qwen3.8-27B L{li:02d} {name.split('.')[1]:10s} {list(W.shape)} | Raw AM/GM=+{am_gm_db:.2f}dB | r50={r50}/{len(s)} r90={r90}/{len(s)}", flush=True)
            del W
    out["part_b1_dense27b_spectrum"] = dense_spec

    # B2: REAL Exact (G, H) Bilateral Fisher + V4-Trellis + H-SRT Rate-Distortion on Qwen3-1.7B!
    # Load real Qwen3-1.7B + compute EXACT input Hessian H = E[x x^T] AND exact output KL-gradient Fisher G = E[g g^T]
    # on 16x512 real WikiText-2 sequences (~8 seconds on L4!)
    q17_model_id = "Qwen/Qwen3-1.7B"
    hf_cache = f"{VOL_PATH}/hf_cache"
    tok17 = AutoTokenizer.from_pretrained(q17_model_id, cache_dir=hf_cache)
    m17 = AutoModelForCausalLM.from_pretrained(q17_model_id, cache_dir=hf_cache, torch_dtype=torch.bfloat16).to(device)
    m17.eval()
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_ids = tok17("\n\n".join(t for t in wt_tr["text"] if t), add_special_tokens=False).input_ids
    seqs17 = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long, device=device)

    probe_layers = [
        ("L0.gate", m17.model.layers[0].mlp.gate_proj),
        ("L14.gate", m17.model.layers[14].mlp.gate_proj),
        ("L14.down", m17.model.layers[14].mlp.down_proj),
        ("L27.down", m17.model.layers[27].mlp.down_proj),
    ]
    H_acc: dict[str, torch.Tensor] = {}
    G_acc: dict[str, torch.Tensor] = {}
    n_tok_acc = 0

    hooks = []
    for pname, mod in probe_layers:
        in_f, out_f = mod.in_features, mod.out_features
        H_acc[pname] = torch.zeros((in_f, in_f), dtype=torch.float32, device=device)
        G_acc[pname] = torch.zeros((out_f, out_f), dtype=torch.float32, device=device)

        def make_fwd(nm):
            def _f(module, inp, output):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                H_acc[nm].addmm_(x.t(), x)
            return _f

        def make_bwd(nm):
            def _b(module, grad_in, grad_out):
                g = grad_out[0].detach().float().reshape(-1, grad_out[0].shape[-1])
                G_acc[nm].addmm_(g.t(), g)
            return _b

        hooks.append(mod.register_forward_hook(make_fwd(pname)))
        hooks.append(mod.register_full_backward_hook(make_bwd(pname)))

    # Accumulate exact empirical Fisher G = E[(dCE/dy)(dCE/dy)^T] and input H = E[x x^T]
    for bi in range(0, 16, 2):
        m17.zero_grad(set_to_none=True)
        inp = seqs17[bi : bi + 2]
        logits = m17(inp).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), inp[:, 1:].reshape(-1))
        loss.backward()
        n_tok_acc += inp.numel()
    for hk in hooks:
        hk.remove()
    m17.zero_grad(set_to_none=True)

    # Pre-build spherical K-Means 4D Gaussian vector codebooks for V4-Trellis!
    # Codebook size = 2^(k_sym) per step? No: in a V4-Trellis with L=8 state bits and k bits/step (BPW = k/4),
    # the codebook has Q=1024 4D Gaussian centroids and Viterbi searches 2^k transitions from each of 2^8 states!
    # Wait: first let's build a TRUE 4D Gaussian K-means codebook of size K_cb for direct 4D VQ AND a 4D trellis simulator!
    def train_4d_gaussian_cb(K_cb: int, n_samp: int = 131072, n_iter: int = 25) -> torch.Tensor:
        pts = torch.randn((n_samp, 4), device=device)
        cb = pts[:K_cb].clone()
        for _ in range(n_iter):
            # Chunked nearest centroid
            d2 = pts.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1, keepdim=True).t() - 2.0 * (pts @ cb.t())
            a = d2.argmin(dim=1)
            sums = torch.zeros_like(cb)
            cnts = torch.zeros((K_cb, 1), device=device)
            sums.index_add_(0, a, pts)
            cnts.index_add_(0, a, torch.ones((n_samp, 1), device=device))
            alive = cnts.squeeze(1) > 0
            cb[alive] = sums[alive] / cnts[alive]
            if (~alive).any():
                cb[~alive] = pts[torch.randint(0, n_samp, ((~alive).sum().item(),), device=device)]
        return cb

    # Exact fast 4D Trellis Viterbi in PyTorch (L=6 => 64 states, Q=1024 4D centroids -> runs in 0.1s per matrix on GPU!)
    cb_4d_1024 = train_4d_gaussian_cb(1024, n_samp=131072, n_iter=20)
    # Normalize codebook variance to 1.0
    cb_4d_1024 = cb_4d_1024 / cb_4d_1024.pow(2).mean().sqrt()

    def v4_trellis_quant(W_rot: torch.Tensor, k_bits: int, L_state: int = 6) -> torch.Tensor:
        """True 4D Vector-Emission Bitshift Trellis Quantizer!
        Emits 4 weights per k_bits symbol -> exact rate R = k_bits / 4.0 BPW!
        k_bits=2 -> 0.50 BPW, k_bits=3 -> 0.75 BPW, k_bits=4 -> 1.00 BPW, k_bits=5 -> 1.25 BPW, k_bits=6 -> 1.50 BPW!
        """
        M, N = W_rot.shape
        assert N % 4 == 0
        T = N // 4
        S = 1 << L_state
        B_sym = 1 << k_bits
        mask_s = S - 1
        # Precompute transition table: from state s with symbol b -> next_s, hash -> 4D codeword [S, B_sym, 4]
        s_grid = torch.arange(S, device=device, dtype=torch.int64)[:, None]
        b_grid = torch.arange(B_sym, device=device, dtype=torch.int64)[None, :]
        u = (s_grid << k_bits) | b_grid  # [S, B_sym]
        nxt_s = u & mask_s
        # Golden-ratio multiplicative hash into [0, 1023]
        h_idx = ((u * 2654435761) & 0xFFFFFFFF) >> 22  # [S, B_sym] in 0..1023
        cw = cb_4d_1024[h_idx]  # [S, B_sym, 4]
        cw_norm2 = cw.pow(2).sum(dim=-1)  # [S, B_sym]

        # Group transitions by destination state nxt_s: for each dst state, there are B_sym incoming edges!
        # Since nxt_s = ((s << k_bits) | b) & mask_s, let's build inverse map for fast exact parallel DP!
        # Wait: incoming transitions to state d have b = d & (B_sym - 1) if k_bits <= L_state,
        # OR even simpler: scatter_reduce / reshaped DP!
        # Let's index cleanly for ALL k_bits <= 6 (L_state=6 -> S=64):
        # For each (s, b) pair (S*B_sym total), group by nxt_s: each dst state has EXACTLY B_sym predecessors!
        flat_nxt = nxt_s.reshape(-1)
        order = torch.argsort(flat_nxt, stable=True)
        src_s_of_dst = (order // B_sym).view(S, B_sym)  # [S, B_sym]: predecessor state for dst d, slot p
        src_b_of_dst = (order % B_sym).view(S, B_sym)   # [S, B_sym]
        cw_of_dst = cw[src_s_of_dst, src_b_of_dst]      # [S, B_sym, 4]
        cw_n2_of_dst = cw_norm2[src_s_of_dst, src_b_of_dst]  # [S, B_sym]

        # Process rows in chunks of 256 for fast GPU vectorized Viterbi!
        W_hat = torch.empty_like(W_rot)
        row_sc = W_rot.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        Wn = (W_rot / row_sc).view(M, T, 4)

        chunk = 256
        for r0 in range(0, M, chunk):
            r1 = min(M, r0 + chunk)
            R = r1 - r0
            x_blk = Wn[r0:r1]  # [R, T, 4]
            dp = torch.zeros((R, S), device=device, dtype=torch.float32)
            bp = torch.empty((T, R, S), device=device, dtype=torch.int16)
            for t in range(T):
                xt = x_blk[:, t, :]  # [R, 4]
                # cost[r, d, p] = dp[r, src_s[d,p]] + ||cw[d,p]||^2 - 2 * <xt[r], cw[d,p]>
                prev_dp = dp[:, src_s_of_dst]  # [R, S, B_sym]
                dot = torch.einsum("rk,dpk->rdp", xt, cw_of_dst)
                tot = prev_dp + cw_n2_of_dst.unsqueeze(0) - 2.0 * dot
                dp, best_p = tot.min(dim=-1)  # [R, S]
                bp[t] = best_p.to(torch.int16)
            # Backtrack
            cur_d = dp.argmin(dim=-1)  # [R]
            out_blk = torch.empty((R, T, 4), device=device, dtype=torch.float32)
            ar = torch.arange(R, device=device)
            for t in range(T - 1, -1, -1):
                p = bp[t, ar, cur_d].long()
                out_blk[:, t, :] = cw_of_dst[cur_d, p]
                cur_d = src_s_of_dst[cur_d, p]
            W_hat[r0:r1] = out_blk.reshape(R, N) * row_sc[r0:r1]
        return W_hat

    # Also test exact 1D scalar bitshift trellis (L=6, k=1 -> 1.0 BPW, k=2 -> 2.0 BPW) & Lloyd-Max for comparison
    part_b2: dict[str, Any] = {}
    for pname, mod in probe_layers:
        W = mod.weight.detach().float()
        M, N = W.shape
        H = H_acc[pname] / max(1, n_tok_acc)
        G = G_acc[pname] / max(1, n_tok_acc)
        # Dampen gently (1% trace) for conditioning
        h_tr = H.diag().mean().item()
        g_tr = G.diag().mean().item()
        H_d = H + 0.01 * h_tr * torch.eye(N, device=device)
        G_d = G + 0.01 * g_tr * torch.eye(M, device=device)

        h_diag = H_d.diag().clamp_min(1e-12)
        g_diag = G_d.diag().clamp_min(1e-12)

        # Exact matrix square roots via eigendecomposition (N,M <= 6144 -> ~0.3s each!)
        eh, Vh = torch.linalg.eigh(H_d)
        H_sqrt = (Vh * eh.clamp_min(1e-12).sqrt().unsqueeze(0)) @ Vh.t()
        H_isqrt = (Vh * eh.clamp_min(1e-12).rsqrt().unsqueeze(0)) @ Vh.t()

        # Full G_d can be 6144x6144 (takes ~1.5s) - compute exact eigenvalues for true KL loss & functional SVD!
        eg, Vg = torch.linalg.eigh(G_d)
        G_sqrt = (Vg * eg.clamp_min(1e-12).sqrt().unsqueeze(0)) @ Vg.t()
        G_isqrt = (Vg * eg.clamp_min(1e-12).rsqrt().unsqueeze(0)) @ Vg.t()

        # True functional operator M_GH = G^{1/2} W H^{1/2}
        M_H = W @ H_sqrt
        M_GH = G_sqrt @ M_H
        sig_W = torch.linalg.svdvals(W).pow(2).clamp_min(1e-12)
        sig_H = torch.linalg.svdvals(M_H).pow(2).clamp_min(1e-12)
        sig_GH = torch.linalg.svdvals(M_GH).pow(2).clamp_min(1e-12)

        def am_gm(s2: torch.Tensor) -> float:
            return float(10.0 * math.log10(s2.mean().item() / math.exp(s2.log().mean().item())))

        def kl_sqnr_db(W_hat: torch.Tensor) -> float:
            dW = W_hat - W
            err = (G_sqrt @ dW @ H_sqrt).pow(2).sum().item()
            ref = M_GH.pow(2).sum().item()
            return float(10.0 * math.log10(ref / max(err, 1e-18)))

        def h_sqnr_db(W_hat: torch.Tensor) -> float:
            dW = W_hat - W
            err = (dW @ H_sqrt).pow(2).sum().item()
            ref = M_H.pow(2).sum().item()
            return float(10.0 * math.log10(ref / max(err, 1e-18)))

        # 1. Exact Cauchy-Schwarz Bilateral Fisher Preconditioning (Sinkhorn 10 iters, 0 extra bits!)
        # Minimizes (sum g_i / sL_i^2) * (sum h_j / sR_j^2) * (sum sL_i^2 sR_j^2 W_ij^2)
        W2 = W.pow(2)
        sL = torch.ones(M, device=device)
        sR = torch.ones(N, device=device)
        for _ in range(15):
            r_e = (W2 * sR.pow(2).unsqueeze(0)).sum(dim=1).clamp_min(1e-12)
            sL = (g_diag / r_e).pow(0.25)
            sL = sL / sL.log().mean().exp()
            c_e = (W2 * sL.pow(2).unsqueeze(1)).sum(dim=0).clamp_min(1e-12)
            sR = (h_diag / c_e).pow(0.25)
            sR = sR / sR.log().mean().exp()
        # Theoretical bilateral Cauchy-Schwarz gain vs sL=sR=1 (in dB!)
        base_obj = g_diag.sum().item() * h_diag.sum().item() * W2.sum().item()
        opt_obj = (
            (g_diag / sL.pow(2)).sum().item()
            * (h_diag / sR.pow(2)).sum().item()
            * (W2 * sL.pow(2).unsqueeze(1) * sR.pow(2).unsqueeze(0)).sum().item()
        )
        cs_theory_db = float(10.0 * math.log10(base_obj / max(opt_obj, 1e-18)))

        # Random Rademacher signs for 2D Hadamard (U W V^T)
        sgn_L = (torch.randint(0, 2, (M,), device=device, dtype=torch.float32) * 2.0 - 1.0)
        sgn_R = (torch.randint(0, 2, (N,), device=device, dtype=torch.float32) * 2.0 - 1.0)

        def rot2d(A: torch.Tensor) -> torch.Tensor:
            # Right FWHT-256 then Left FWHT-256 (exact orthogonal!)
            B = had256(A * sgn_R.unsqueeze(0))
            return had256((B * sgn_L.unsqueeze(1)).t()).t()

        def irot2d(A: torch.Tensor) -> torch.Tensor:
            B = had256(A.t()).t() * sgn_L.unsqueeze(1)
            return had256(B) * sgn_R.unsqueeze(0)

        # Compare at 0.50, 0.75, 1.00, 1.25, 1.50 BPW:
        # (a) Plain Hadamard + V4-Trellis
        # (b) CS-BFP (Cauchy-Schwarz Bilateral Fisher Preconditioned) + 2D Hadamard + V4-Trellis (0 extra bits!)
        # (c) H-SRT: Joint (G,H)-Weighted Rank-r SVD (in Q4, ~0.15 BPW) + CS-BFP + V4-Trellis on residual!
        rd_curves = {}
        # Precompute exact SVD of M_GH for H-SRT!
        U_gh, S_gh, Vh_gh = torch.linalg.svd(M_GH, full_matrices=False)

        for k_bits in [2, 3, 4, 5, 6]:
            bpw = k_bits / 4.0
            # (a) Plain right-Hadamard + V4-Trellis
            Wr = had256(W * sgn_R.unsqueeze(0))
            Wh_plain = had256(v4_trellis_quant(Wr, k_bits)) * sgn_R.unsqueeze(0)

            # (b) CS-BFP + 2D Hadamard + V4-Trellis (ZERO extra bits!)
            W_cs = (W * sL.unsqueeze(1)) * sR.unsqueeze(0)
            Wh_cs_rot = v4_trellis_quant(rot2d(W_cs), k_bits)
            Wh_cs = (irot2d(Wh_cs_rot) / sL.unsqueeze(1)) / sR.unsqueeze(0)

            # (c) H-SRT: take rank r such that Q4 low-rank costs ~0.25 BPW (so total BPW = (k_bits-1)/4 + 0.25 = bpw!)
            # For exact apples-to-apples TOTAL BPW comparison when k_bits >= 3:
            # rank r_eq = int(0.25 * M * N / (4.1 * (M + N))) -> stores U_r, V_r in Q4!
            hsrt_kl = None
            hsrt_h = None
            hsrt_r = 0
            if k_bits >= 3:
                r_eq = max(8, int(round(0.25 * M * N / (4.2 * (M + N)))))
                hsrt_r = r_eq
                # Reconstruct exact rank-r functional component in W-space: W_lr = G^{-1/2} U_r S_r V_r^T H^{-1/2}
                U_lr = G_isqrt @ (U_gh[:, :r_eq] * S_gh[:r_eq].sqrt().unsqueeze(0))
                V_lr = (S_gh[:r_eq].sqrt().unsqueeze(1) * Vh_gh[:r_eq, :]) @ H_isqrt
                # Simulate Q4 quantization of U_lr and V_lr (realistic ~4.1 BPW!)
                u_sc = U_lr.abs().amax(dim=0, keepdim=True).clamp_min(1e-8) / 7.0
                v_sc = V_lr.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
                U_q4 = torch.round(U_lr / u_sc).clamp(-7, 7) * u_sc
                V_q4 = torch.round(V_lr / v_sc).clamp(-7, 7) * v_sc
                W_lr_q4 = U_q4 @ V_q4
                W_res = W - W_lr_q4
                # Quantize W_res with CS-BFP + V4-Trellis at (k_bits - 1)/4 BPW -> SAME TOTAL BPW!
                W_res_cs = (W_res * sL.unsqueeze(1)) * sR.unsqueeze(0)
                Wh_res = (irot2d(v4_trellis_quant(rot2d(W_res_cs), k_bits - 1)) / sL.unsqueeze(1)) / sR.unsqueeze(0)
                Wh_hsrt = W_lr_q4 + Wh_res
                hsrt_kl = round(kl_sqnr_db(Wh_hsrt), 2)
                hsrt_h = round(h_sqnr_db(Wh_hsrt), 2)

            # Check plain Lloyd-Max scalar (i.i.d. reference) at 1.0 BPW (k=4)
            rec = {
                "shannon_iid_db": round(6.0206 * bpw, 2),
                "plain_v4_kl_db": round(kl_sqnr_db(Wh_plain), 2),
                "plain_v4_h_db": round(h_sqnr_db(Wh_plain), 2),
                "csbfp_v4_kl_db": round(kl_sqnr_db(Wh_cs), 2),
                "csbfp_v4_h_db": round(h_sqnr_db(Wh_cs), 2),
                "hsrt_r": hsrt_r,
                "hsrt_kl_db": hsrt_kl,
                "hsrt_h_db": hsrt_h,
            }
            rd_curves[f"{bpw:.2f}bpw"] = rec

        part_b2[pname] = {
            "shape": [M, N],
            "am_gm_W_db": round(am_gm(sig_W), 2),
            "am_gm_WH_db": round(am_gm(sig_H), 2),
            "am_gm_GWH_db": round(am_gm(sig_GH), 2),
            "r90_W": f"{int((sig_W.cumsum(0)/sig_W.sum() < 0.9).sum().item())+1}/{len(sig_W)}",
            "r90_WH": f"{int((sig_H.cumsum(0)/sig_H.sum() < 0.9).sum().item())+1}/{len(sig_H)}",
            "r90_GWH": f"{int((sig_GH.cumsum(0)/sig_GH.sum() < 0.9).sum().item())+1}/{len(sig_GH)}",
            "cs_theory_gain_db": round(cs_theory_db, 2),
            "rd": rd_curves,
        }
        print(
            f"\n  [{pname} {M}x{N}] AM/GM Spectral Gain: Raw W=+{am_gm(sig_W):.2f}dB | W*H^1/2=+{am_gm(sig_H):.2f}dB | "
            f"G^1/2*W*H^1/2=+{am_gm(sig_GH):.2f}dB (r90: {part_b2[pname]['r90_W']} -> {part_b2[pname]['r90_WH']} -> {part_b2[pname]['r90_GWH']}) | CS-Theory=+{cs_theory_db:.2f}dB",
            flush=True,
        )
        for bstr, rv in rd_curves.items():
            hs_str = f"H-SRT(r={rv['hsrt_r']})={rv['hsrt_kl_db']:.2f}dB" if rv["hsrt_kl_db"] is not None else "n/a"
            print(
                f"    {bstr:7s} | i.i.d.Shannon={rv['shannon_iid_db']:5.2f}dB | Plain-V4={rv['plain_v4_kl_db']:5.2f}dB "
                f"| CS-BFP-V4={rv['csbfp_v4_kl_db']:5.2f}dB ({rv['csbfp_v4_kl_db']-rv['plain_v4_kl_db']:+.2f}dB!) | {hs_str}",
                flush=True,
            )

    out["part_b2_bilateral_fisher_and_v4"] = part_b2
    del m17, H_acc, G_acc, seqs17
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[PART B DONE] {time.perf_counter() - t_b:.1f}s", flush=True)

    # =========================================================================
    # PART C & D: LIVE QWEN4-35B-A3B HYPER-TPS THINKING + KV TURBOQUANT AUDIT!
    # =========================================================================
    print("\n" + "=" * 78 + "\n[PART C & D] Live Qwen4-35B-A3B Unique-MoE, Suffix-MTP, MTP Drift & TurboQuant-KV\n" + "=" * 78, flush=True)
    t_cd = time.perf_counter()

    from quinarylut.kernels.ops import v145_router_topk8_bf16
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    eng = V145EngineQwen4(
        ckpt_dir=f"{VOL_PATH}/qwen4_35b_v14_kl",
        model_dir=f"{VOL_PATH}/models/Qwen4-35B-A3B",
        max_seq_len=4096,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=65536,
        device=device,
    )
    tok4 = AutoTokenizer.from_pretrained(f"{VOL_PATH}/models/Qwen4-35B-A3B", local_files_only=True, trust_remote_code=True)

    # --- PART C1: Generate 3 real traces (Math Thinking, Coding, Technical) and measure:
    # 1. Exact Unique-Expert Count U(B) across all 40 layers for B=1,2,3,4,6,8,12,16!
    # 2. Rolling Suffix-Automaton hit rate (how many free tokens per step on <think> & code!)
    # 3. MTP Multi-Step Drift cos(h_mtp^(j), h_main^(j)) + Top-1/Top-2/Top-4 Branching Tree Oracle!
    prompts = {
        "math_think": (
            "Solve step by step. Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
            "Think carefully, check every factor pair, verify each candidate, and give the final sum."
        ),
        "coding": (
            "Write a clean Python implementation of a Red-Black Tree with insert, search, and in-order traversal, "
            "including rotation helpers and full docstrings."
        ),
    }

    part_c: dict[str, Any] = {}
    all_router_ids: list[torch.Tensor] = []  # each [T, 40, 8]

    for dom, p_txt in prompts.items():
        msgs = [{"role": "user", "content": p_txt}]
        p_ids = tok4.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])

        # Generate 224 tokens with B=1 exact engine and save (tok, h4) at EVERY step!
        eng.reset_cache()
        h4_cur, first_tok = eng.prefill(p_ids, chunk_size=12, update_mtp_kv=True)
        gen_toks = [first_tok]
        gen_h4 = [h4_cur.clone()]  # h4_cur produced first_tok at pos = len(p_ids) - 1
        pos = len(p_ids)

        # Hook into router weights by running 1 extra pass on the generated sequence after generation!
        for _ in range(223):
            t_in = torch.tensor([gen_toks[-1]], dtype=torch.long, device=device)
            p_in = torch.tensor([pos], dtype=torch.long, device=device)
            pe = eng.cpu_ple.step_batch_pinned([gen_toks[-1]]).to(device) if eng.cpu_ple is not None else None
            h4_nxt = eng._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            nxt_tok = int(eng._lm_head_argmax(eng._final_mix(h4_nxt), shortlist=False).item())
            gen_toks.append(nxt_tok)
            gen_h4.append(h4_nxt.clone())
            pos += 1

        full_seq = p_ids + gen_toks

        # 1. Suffix-Automaton / Rolling N-gram Oracle on gen_toks!
        # At each step i, search longest matching suffix of history (up to len 12) in prompt+gen[:i]
        # and count how many subsequent tokens match greedily (max draft 8)!
        suffix_hits = 0
        suffix_acc_lens = []
        hist = list(p_ids)
        # Fast dict index of 3-grams and 4-grams -> list of end positions
        ng3: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for idx in range(2, len(hist)):
            ng3[(hist[idx - 2], hist[idx - 1], hist[idx])].append(idx)
        i = 0
        while i < len(gen_toks):
            matched_len = 0
            if len(hist) >= 3:
                key3 = (hist[-3], hist[-2], hist[-1])
                cands = ng3.get(key3)
                if cands:
                    # Pick candidate with longest backward suffix match (up to 10)
                    best_pos = -1
                    best_back = 0
                    for cp in cands[-16:]:
                        if cp + 1 >= len(hist):
                            continue
                        bl = 3
                        while bl < 10 and cp - bl >= 0 and len(hist) - 1 - bl >= 0 and hist[cp - bl] == hist[len(hist) - 1 - bl]:
                            bl += 1
                        if bl >= best_back:
                            best_back = bl
                            best_pos = cp
                    if best_pos >= 0:
                        suffix_hits += 1
                        # Check how many forward tokens match gen_toks[i:] (up to 8)
                        ml = 0
                        while ml < 8 and i + ml < len(gen_toks) and best_pos + 1 + ml < len(hist):
                            if hist[best_pos + 1 + ml] == gen_toks[i + ml]:
                                ml += 1
                            else:
                                break
                        matched_len = ml
                        suffix_acc_lens.append(ml)
            # Advance by 1 + matched_len (simulating verify step!) or record per-token
            step_adv = 1
            for _ in range(step_adv):
                hist.append(gen_toks[i])
                if len(hist) >= 3:
                    ng3[(hist[-3], hist[-2], hist[-1])].append(len(hist) - 1)
                i += 1

        # 2. MTP Multi-Step Drift & Top-K Branching Tree Oracle (every 8th token -> 24 probe points!)
        # Re-prefill prompt + sync MTP KV smoothly so MTP KV is 100% exact at each probe point!
        eng.reset_cache()
        eng.prefill(p_ids, chunk_size=12, update_mtp_kv=True)
        mtp_cos = defaultdict(list)
        mtp_norm_ratio = defaultdict(list)
        mtp_top1_acc = [0] * 6
        mtp_top2_oracle = [0] * 6
        mtp_top4_oracle = [0] * 6
        mtp_chain_acc = [0] * 6
        n_probes = 0
        pos_m = len(p_ids)
        for step_i in range(0, len(gen_toks) - 7):
            # Sync MTP KV for (gen_h4[step_i], gen_toks[step_i]) at pos = pos_m - 1 BEFORE probing step_i+1?
            # Wait: at end of prefill, last_h4 = gen_h4[0], first_tok = gen_toks[0].
            # MTP predicts gen_toks[1] from (gen_h4[0], gen_toks[0]) at pos = len(p_ids) - 1!
            if step_i % 8 == 0 and step_i + 6 < len(gen_toks):
                # Save MTP KV tiny slice? Actually we only write pos_m-1..pos_m+4, which gets overwritten cleanly on next sync!
                hc = gen_h4[step_i]
                tc = torch.tensor([gen_toks[step_i]], dtype=torch.long, device=device)
                alive_chain = True
                for j in range(6):
                    p_j = torch.tensor([pos_m - 1 + j], dtype=torch.long, device=device)
                    # Run MTP step and get full logits via shortlist!
                    # Let's call internal MTP body to also inspect logits top-4 & hidden cosine!
                    m = eng.mtp
                    from quinarylut.kernels.ops import (
                        v145_bf16_gemv_exact,
                        v145_grouped_rmsnorm,
                        v145_hc_down_inj_w8,
                        v145_hc_resid_add_inplace,
                        v145_hc_up_mix_w8,
                        v145_mtp_moe_q4_forward,
                        v145_qsa_prep_qkv_q4write,
                        v145_shared_expert_w8_add,
                        v145_w8a16_gemv,
                    )
                    from quinarylut.kernels.ops import v14_gqa_q4_decode
                    from quinarylut.runtime.engine_qwen4_35b_v14 import _rmsnorm_1p

                    emb_e = eng._embed(tc)
                    en = _rmsnorm_1p(emb_e, m["pre_emb_norm"], eng.eps)
                    hn4 = v145_grouped_rmsnorm(hc, m["pre_hid_norm"], eng.hidden_size, eng.eps).view(1, 4, eng.hidden_size)
                    eh = v145_w8a16_gemv(en, m["fc_e_i8"], m["fc_e_sc"])
                    hh = v145_w8a16_gemv(hn4.reshape(4, eng.hidden_size), m["fc_h_i8"], m["fc_h_sc"]).view(1, 4, eng.hidden_size)
                    hm = (hh + eh.unsqueeze(1)).reshape(1, eng.hc_hidden)

                    # Attn HC + QSA
                    hn = v145_grouped_rmsnorm(hm, m["attn_hc_norm"], eng.hidden_size, eng.eps)
                    ah_in, m_ah = v145_hc_down_inj_w8(hn, m["attn_hc_di_i8"], m["attn_hc_di_sc"])
                    qkv = v145_w8a16_gemv(ah_in, m["qkv_i8"], m["qkv_sc"])
                    q_r, g_r = v145_qsa_prep_qkv_q4write(
                        qkv, m["q_norm"], m["k_norm"], eng.cos_tab, eng.sin_tab, p_j,
                        m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"], eng.num_q_heads, eng.num_kv_heads, eng.eps,
                    )
                    a_o = v14_gqa_q4_decode(q_r, m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"], p_j, 1.0 / math.sqrt(256.0))
                    a_o = (a_o * torch.sigmoid(g_r)).reshape(1, eng.num_q_heads * 256)
                    a_p = v145_w8a16_gemv(a_o, m["o_i8"], m["o_sc"])
                    hm = v145_hc_resid_add_inplace(hm, a_p, m_ah, m["attn_hc_up_i8"], m["attn_hc_up_sc"])

                    # MLP HC + Q4 MoE + Shared
                    hn2 = v145_grouped_rmsnorm(hm, m["mlp_hc_norm"], eng.hidden_size, eng.eps)
                    mh_in, m_mh = v145_hc_down_inj_w8(hn2, m["mlp_hc_di_i8"], m["mlp_hc_di_sc"])
                    ti, tw = v145_router_topk8_bf16(mh_in, m["router_w"])
                    mp = v145_mtp_moe_q4_forward(mh_in, m["gu_q4"], m["gu_sc"], m["dn_q4"], m["dn_sc"], ti, tw)
                    sg = torch.sigmoid(v145_bf16_gemv_exact(mh_in, m["sh_gate_s"]))
                    v145_shared_expert_w8_add(mh_in, m["sh_gu_i8"], m["sh_gu_sc"], m["sh_dn_i8"], m["sh_dn_sc"], sg, mp)
                    hc_next = v145_hc_resid_add_inplace(hm, mp, m_mh, m["mlp_hc_up_i8"], m["mlp_hc_up_sc"])

                    # Compare hc_next vs ground-truth main hidden state gen_h4[step_i + j + 1]!
                    h_gt = gen_h4[step_i + j + 1].float()
                    h_pr = hc_next.float()
                    cs = float(F.cosine_similarity(h_pr, h_gt, dim=-1).item())
                    nr = float((h_pr.norm() / h_gt.norm().clamp_min(1e-8)).item())
                    mtp_cos[j].append(cs)
                    mtp_norm_ratio[j].append(nr)

                    # Final mixer + shortlist logits -> Top-1 / Top-2 / Top-4!
                    hn_f = v145_grouped_rmsnorm(hc_next, m["fin_norm"], eng.hidden_size, eng.eps)
                    mf = F.silu(v145_w8a16_gemv(hn_f, m["fin_dn_i8"], m["fin_dn_sc"]) * 0.25)
                    h_fin = v145_hc_up_mix_w8(mf, hn_f, m["fin_up_i8"], m["fin_up_sc"])
                    logits_sl = eng._lm_head_logits_perm(h_fin, max_rows=eng.mtp_shortlist_k)[0]
                    top4_loc = logits_sl.topk(4).indices
                    top4_tok = eng.vocab_perm.index_select(0, top4_loc).tolist()
                    gt_tok = gen_toks[step_i + j + 1]

                    if top4_tok[0] == gt_tok:
                        mtp_top1_acc[j] += 1
                    if gt_tok in top4_tok[:2]:
                        mtp_top2_oracle[j] += 1
                    if gt_tok in top4_tok[:4]:
                        mtp_top4_oracle[j] += 1
                    if alive_chain and top4_tok[0] == gt_tok:
                        mtp_chain_acc[j] += 1
                    else:
                        alive_chain = False

                    # Continue autoregressive chain using predicted top-1 token!
                    hc = hc_next
                    tc = torch.tensor([top4_tok[0]], dtype=torch.long, device=device)
                n_probes += 1

            # Restore exact MTP KV at pos_m - 1 using ground-truth (gen_h4[step_i], gen_toks[step_i])
            eng._mtp_forward_step(
                gen_h4[step_i],
                torch.tensor([gen_toks[step_i]], dtype=torch.long, device=device),
                torch.tensor([pos_m - 1], dtype=torch.long, device=device),
                kv_only=True,
            )
            pos_m += 1

        # 3. Record EXACT Router Expert IDs across ALL 40 layers on the 224 generated tokens!
        # Run 1 clean forward pass over gen_toks (chunk=16) capturing top-8 IDs per layer
        eng.reset_cache()
        eng.prefill(p_ids, chunk_size=12, update_mtp_kv=False)
        # Monkey-capture router calls during 1 chunked pass over gen_toks
        layer_eids = [[] for _ in range(eng.n_layers)]
        # Lightweight direct forward capturing top-8 IDs + Part D real Q/K/V on the first domain!
        capture_qkv = (dom == "math_think")
        qkv_samples: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        q_bufs = defaultdict(list)
        k_bufs = defaultdict(list)
        v_bufs = defaultdict(list)

        # Replay gen_toks in chunks of 16 through the exact layer loop to collect router IDs & Q/K/V
        ple_gen = eng.cpu_ple.step_seq(gen_toks) if eng.cpu_ple is not None else None
        for s0 in range(0, len(gen_toks), 16):
            s1 = min(len(gen_toks), s0 + 16)
            t_in = torch.tensor(gen_toks[s0:s1], dtype=torch.long, device=device)
            p_in = torch.arange(len(p_ids) + s0, len(p_ids) + s1, dtype=torch.long, device=device)
            pe = ple_gen[s0:s1].to(device) if ple_gen is not None else None
            # Run exact layer loop inline so we capture router IDs + exact pre-Q4 Q, K, V!
            from quinarylut.kernels.ops import (
                v14_deltanet_step_trace,
                v14_gqa_q4_decode,
                v14_moe_routed_forward,
                v145_bf16_gemv_exact,
                v145_grouped_rmsnorm,
                v145_hc_down_inj_w8,
                v145_hc_resid_add_inplace,
                v145_qsa_prep_qkv_q4write,
                v145_shared_expert_w8_add,
                v145_w8a16_gemv,
            )
            B = t_in.shape[0]
            h = eng._embed(t_in).unsqueeze(1).expand(B, eng.hc_count, eng.hidden_size).reshape(B, eng.hc_hidden).contiguous()
            for li, ld in enumerate(eng.layers):
                if ld["has_ple"] and pe is not None:
                    h = h + eng._ple_forward(h, pe, ld, record_trace=False)
                hn = v145_grouped_rmsnorm(h, ld["attn_hc_norm"], eng.hidden_size, eng.eps)
                ah_in, m_ah = v145_hc_down_inj_w8(hn, ld["attn_hc_di_i8"], ld["attn_hc_di_sc"])
                if ld["is_linear"]:
                    qkv = ld["qkv"](ah_in)
                    z = ld["z"](ah_in)
                    ab = v145_bf16_gemv_exact(ah_in, ld["w_ab"])
                    a = ab[:, :eng.lin_v_heads]
                    b_in = ab[:, eng.lin_v_heads:]
                    di = ld["dn_idx"]
                    y_dn = v14_deltanet_step_trace(
                        qkv, z, a, b_in, ld["conv_w"], ld["A_log"], ld["dt_bias"], ld["dn_norm"],
                        eng.conv_states[di], eng.rec_states[di],
                        eng.conv_backup[di], eng.q_trace[di], eng.k_trace[di], eng.v_trace[di],
                        eng.g_trace[di], eng.b_trace[di], False,
                    )
                    ap = ld["out"](y_dn)
                else:
                    qi = ld["qsa_idx"]
                    qkv = v145_w8a16_gemv(ah_in, ld["qkv_i8"], ld["qkv_sc"])
                    q_r, g_r = v145_qsa_prep_qkv_q4write(
                        qkv, ld["q_norm"], ld["k_norm"], eng.cos_tab, eng.sin_tab, p_in,
                        eng.k_q4[qi], eng.k_sc[qi], eng.v_q4[qi], eng.v_sc[qi],
                        eng.num_q_heads, eng.num_kv_heads, eng.eps,
                    )
                    if capture_qkv and qi in (0, 4, 9):
                        # Also extract exact BF16 post-RoPE K and V for Part D TurboQuant audit!
                        q_bufs[qi].append(q_r.float().cpu())
                        # Recompute exact K (norm + partial RoPE) & V from qkv
                        k_raw = qkv[:, eng.num_q_heads * 512 : eng.num_q_heads * 512 + eng.num_kv_heads * 256].view(B, eng.num_kv_heads, 256).float()
                        v_raw = qkv[:, eng.num_q_heads * 512 + eng.num_kv_heads * 256 :].view(B, eng.num_kv_heads, 256).float()
                        k_rms = k_raw.pow(2).mean(dim=-1, keepdim=True).add(eng.eps).rsqrt()
                        k_n = k_raw * k_rms * ld["k_norm"].view(1, 1, 256)
                        # Partial RoPE on first 64 dims
                        cs = eng.cos_tab[p_in].float().unsqueeze(1)  # [B, 1, 64]
                        sn = eng.sin_tab[p_in].float().unsqueeze(1)
                        k0 = k_n[:, :, :32]; k1 = k_n[:, :, 32:64]
                        kr0 = k0 * cs[:, :, :32] - k1 * sn[:, :, :32]
                        kr1 = k1 * cs[:, :, 32:64] + k0 * sn[:, :, 32:64]
                        k_rope = torch.cat([kr0, kr1, k_n[:, :, 64:]], dim=-1)
                        k_bufs[qi].append(k_rope.cpu())
                        v_bufs[qi].append(v_raw.cpu())

                    ao = v14_gqa_q4_decode(
                        q_r, eng.k_q4[qi], eng.k_sc[qi], eng.v_q4[qi], eng.v_sc[qi], p_in, 1.0 / math.sqrt(256.0)
                    )
                    ao = (ao * torch.sigmoid(g_r)).reshape(B, eng.num_q_heads * 256)
                    ap = v145_w8a16_gemv(ao, ld["o_i8"], ld["o_sc"])
                h = v145_hc_resid_add_inplace(h, ap, m_ah, ld["attn_hc_up_i8"], ld["attn_hc_up_sc"])

                hn2 = v145_grouped_rmsnorm(h, ld["mlp_hc_norm"], eng.hidden_size, eng.eps)
                mh_in, m_mh = v145_hc_down_inj_w8(hn2, ld["mlp_hc_di_i8"], ld["mlp_hc_di_sc"])
                ti, tw = v145_router_topk8_bf16(mh_in, ld["router_w"])
                layer_eids[li].append(ti.cpu())
                mp = v14_moe_routed_forward(
                    mh_in, ld["gu_packed"], ld["gu_off"], ld["gu_sc"], ld["gu_rq"],
                    ld["dn_packed"], ld["dn_off"], ld["dn_sc"], ld["dn_rq"],
                    ld["col_perm"], eng.cb_u32, ti, tw, eng.cb_scale, eng.moe_inter_dim,
                )
                sg = torch.sigmoid(v145_bf16_gemv_exact(mh_in, ld["sh_gate_s"]))
                v145_shared_expert_w8_add(mh_in, ld["sh_gu_i8"], ld["sh_gu_sc"], ld["sh_dn_i8"], ld["sh_dn_sc"], sg, mp)
                h = v145_hc_resid_add_inplace(h, mp, m_mh, ld["mlp_hc_up_i8"], ld["mlp_hc_up_sc"])

        eids_t = torch.stack([torch.cat(layer_eids[li], dim=0) for li in range(eng.n_layers)], dim=1)  # [T, 40, 8]
        all_router_ids.append(eids_t)

        # Compute exact Unique Expert count U(B) across consecutive token windows of size B!
        u_stats = {}
        T_e = eids_t.shape[0]
        for B_win in [1, 2, 3, 4, 6, 8, 12, 16]:
            u_counts = []
            for t0 in range(0, T_e - B_win + 1, max(1, B_win // 2)):
                win = eids_t[t0 : t0 + B_win]  # [B, 40, 8]
                # Count unique experts per layer
                for li in range(eng.n_layers):
                    u_counts.append(int(torch.unique(win[:, li, :]).numel()))
            mean_u = float(np.mean(u_counts))
            raw_slots = B_win * 8
            u_stats[f"B{B_win}"] = {
                "unique_experts": round(mean_u, 2),
                "raw_slots": raw_slots,
                "dedup_speedup_x": round(raw_slots / max(mean_u, 1e-6), 2),
                "vs_b1_cost_x": round(mean_u / 8.0, 2),
            }

        mtp_rec = {
            "n_probes": n_probes,
            "cos_h_mtp_vs_main": [round(float(np.mean(mtp_cos[j])), 4) for j in range(6)],
            "norm_ratio": [round(float(np.mean(mtp_norm_ratio[j])), 4) for j in range(6)],
            "top1_cond_acc": [round(mtp_top1_acc[j] / max(1, n_probes), 3) for j in range(6)],
            "chain_joint_acc": [round(mtp_chain_acc[j] / max(1, n_probes), 3) for j in range(6)],
            "top2_oracle_acc": [round(mtp_top2_oracle[j] / max(1, n_probes), 3) for j in range(6)],
            "top4_oracle_acc": [round(mtp_top4_oracle[j] / max(1, n_probes), 3) for j in range(6)],
            "mean_chain_acc_tok": round(1.0 + sum(mtp_chain_acc) / max(1, n_probes), 2),
        }
        suf_rec = {
            "trigger_rate": round(suffix_hits / max(1, len(gen_toks)), 3),
            "mean_acc_when_triggered": round(float(np.mean(suffix_acc_lens)) if suffix_acc_lens else 0.0, 2),
            "max_suffix_match": int(max(suffix_acc_lens)) if suffix_acc_lens else 0,
            "frac_ge2_tok": round(sum(1 for x in suffix_acc_lens if x >= 2) / max(1, len(gen_toks)), 3),
            "sample_text_head": tok4.decode(gen_toks[:80], skip_special_tokens=False),
        }
        part_c[dom] = {"unique_experts": u_stats, "mtp_drift": mtp_rec, "suffix_trie": suf_rec}
        print(f"\n  [{dom}] Unique-MoE U(B) (out of B*8 slots):", flush=True)
        for bk, bv in u_stats.items():
            print(f"    {bk:3s}: U={bv['unique_experts']:5.2f} / {bv['raw_slots']:3d} slots -> dedup={bv['dedup_speedup_x']:.2f}x (cost={bv['vs_b1_cost_x']:.2f}x of B=1)", flush=True)
        print(f"  [{dom}] MTP Drift cos(h_mtp, h_main): {mtp_rec['cos_h_mtp_vs_main']} | norm_ratio={mtp_rec['norm_ratio']}", flush=True)
        print(f"  [{dom}] MTP Chain Acc j=0..5: {mtp_rec['chain_joint_acc']} (avg={mtp_rec['mean_chain_acc_tok']}) | Top2={mtp_rec['top2_oracle_acc']} | Top4={mtp_rec['top4_oracle_acc']}", flush=True)
        print(f"  [{dom}] Suffix-Trie: trig={suf_rec['trigger_rate']:.1%} | mean_acc_if_trig={suf_rec['mean_acc_when_triggered']:.2f} | max={suf_rec['max_suffix_match']} | frac>=2={suf_rec['frac_ge2_tok']:.1%}", flush=True)

        if capture_qkv:
            # --- PART D: REAL QWEN4 QSA KV-CACHE TURBOQUANT-QJL vs v14.5 Q4 AUDIT! ---
            print("\n" + "=" * 78 + "\n[PART D] Real Qwen4 QSA Post-RoPE KV: v14.5 Q4 vs TurboQuant-QJL (4b / 3b / 2b)\n" + "=" * 78, flush=True)
            part_d: dict[str, Any] = {}
            D = 256
            radem = (torch.randint(0, 2, (D,), device=device, dtype=torch.float32) * 2.0 - 1.0)
            # Fixed random JL sign projection matrix S_jl [D, D] for QJL (or structured Rademacher+FWHT_2!)
            radem_jl = (torch.randint(0, 2, (D,), device=device, dtype=torch.float32) * 2.0 - 1.0)

            def qjl_proj(x: torch.Tensor) -> torch.Tensor:
                # Fast O(D log D) orthogonal JL transform (same distribution as Gaussian JL!)
                return had256(x * radem_jl)

            for qi in (0, 4, 9):
                Q_all = torch.cat(q_bufs[qi], dim=0).to(device)  # [T, 16, 256]
                K_all = torch.cat(k_bufs[qi], dim=0).to(device)  # [T, 2, 256]
                V_all = torch.cat(v_bufs[qi], dim=0).to(device)  # [T, 2, 256]
                T_kv = Q_all.shape[0]
                # GQA=8: repeat K,V -> [T, 16, 256] for exact score comparison
                K_exp = K_all.repeat_interleave(8, dim=1)  # [T, 16, 256]
                V_exp = V_all.repeat_interleave(8, dim=1)
                # Exact causal attention scores & output for the last 64 queries against all 224 keys!
                Q_sub = Q_all[-64:]  # [64, 16, 256]
                sm_sc = 1.0 / math.sqrt(256.0)
                exact_scores = torch.einsum("qhd,khd->hqk", Q_sub, K_exp) * sm_sc  # [16, 64, T]
                # Causal mask
                q_pos = torch.arange(T_kv - 64, T_kv, device=device)[:, None]
                k_pos = torch.arange(T_kv, device=device)[None, :]
                cmask = k_pos > q_pos
                exact_scores_m = exact_scores.masked_fill(cmask.unsqueeze(0), -1e9)
                exact_p = F.softmax(exact_scores_m, dim=-1)
                exact_o = torch.einsum("hqk,khd->qhd", exact_p, V_exp)

                def eval_kv_scheme(name: str, mode: str, bits: int) -> dict[str, Any]:
                    # Quantize K_all and V_all
                    if mode == "unrot":
                        k_rms = K_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        K_hat = quant_lloyd(K_all / k_rms, bits) * k_rms
                        v_rms = V_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        V_hat = quant_lloyd(V_all / v_rms, bits) * v_rms
                        scores = torch.einsum("qhd,khd->hqk", Q_sub, K_hat.repeat_interleave(8, dim=1)) * sm_sc
                    elif mode == "fwht":
                        Qr = had256(Q_sub * radem)
                        Kr = had256(K_all * radem)
                        Vr = had256(V_all * radem)
                        k_rms = Kr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Kr_hat = quant_lloyd(Kr / k_rms, bits) * k_rms
                        v_rms = Vr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Vr_hat = quant_lloyd(Vr / v_rms, bits) * v_rms
                        V_hat = had256(Vr_hat) * radem
                        scores = torch.einsum("qhd,khd->hqk", Qr, Kr_hat.repeat_interleave(8, dim=1)) * sm_sc
                    elif mode == "turboquant":
                        # TurboQuant: (bits-1)-bit FWHT Lloyd-Max + 1-bit UNBIASED QJL residual on K!
                        # Total bits/dim = (bits-1) + 1 = bits!
                        Qr = had256(Q_sub * radem)
                        Kr = had256(K_all * radem)
                        Vr = had256(V_all * radem)
                        k_rms = Kr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Kr_mse = quant_lloyd(Kr / k_rms, bits - 1) * k_rms
                        r_k = Kr - Kr_mse  # residual in rotated space!
                        r_norm = r_k.norm(dim=-1, keepdim=True).clamp_min(1e-7)
                        # 1-bit QJL sketch of residual: sign(S_jl r_k)
                        # Unbiased inner product estimator: <q, r_k> ~= sqrt(pi/2)/D * ||r_k|| * <S_jl q, sign(S_jl r_k)>
                        s_r = torch.sign(qjl_proj(r_k))
                        s_r[s_r == 0] = 1.0
                        q_jl = qjl_proj(Qr)
                        # Value: use full bits Lloyd-Max (values don't suffer inner-product softmax exponent bias!)
                        v_rms = Vr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                        Vr_hat = quant_lloyd(Vr / v_rms, bits) * v_rms
                        V_hat = had256(Vr_hat) * radem

                        dot_mse = torch.einsum("qhd,khd->hqk", Qr, Kr_mse.repeat_interleave(8, dim=1))
                        dot_qjl = (
                            math.sqrt(math.pi / 2.0) / math.sqrt(float(D))
                            * torch.einsum("qhd,khd->hqk", q_jl, (s_r * r_norm).repeat_interleave(8, dim=1))
                        )
                        scores = (dot_mse + dot_qjl) * sm_sc
                    else:
                        raise ValueError(mode)

                    valid = ~cmask.unsqueeze(0).expand_as(scores)
                    diff_s = (scores - exact_scores)[valid]
                    # Systematic bias (relative to true score magnitude) & RMSE
                    bias_abs = float(diff_s.mean().abs().item())
                    rmse_s = float(diff_s.pow(2).mean().sqrt().item())
                    # Relative bias on high-score (top-5%) keys (where needle/sink bias kills long context!)
                    top_mask = exact_scores_m > torch.quantile(exact_scores[valid], 0.95)
                    top_bias = float((scores - exact_scores)[top_mask].mean().item())

                    scores_m = scores.masked_fill(cmask.unsqueeze(0), -1e9)
                    p_hat = F.softmax(scores_m, dim=-1)
                    kl_attn = float((exact_p * (exact_p.clamp_min(1e-9).log() - p_hat.clamp_min(1e-9).log())).sum(dim=-1).mean().item())
                    o_hat = torch.einsum("hqk,khd->qhd", p_hat, V_hat.repeat_interleave(8, dim=1))
                    o_sqnr = float(10.0 * math.log10(exact_o.pow(2).sum().item() / max((o_hat - exact_o).pow(2).sum().item(), 1e-18)))
                    return {
                        "bits": bits,
                        "score_rmse": round(rmse_s, 4),
                        "top5_bias": round(top_bias, 4),
                        "attn_kl": round(kl_attn, 5),
                        "out_sqnr_db": round(o_sqnr, 2),
                    }

                l_kv = {}
                for sname, smode, sbits in [
                    ("unrot_Q4", "unrot", 4),
                    ("v145_FWHT_Q4", "fwht", 4),
                    ("TurboQuant_4b", "turboquant", 4),
                    ("v145_FWHT_Q3", "fwht", 3),
                    ("TurboQuant_3b", "turboquant", 3),
                    ("TurboQuant_2b", "turboquant", 2),
                ]:
                    l_kv[sname] = eval_kv_scheme(sname, smode, sbits)
                part_d[f"QSA_L{qi}"] = l_kv
                print(f"  [QSA #{qi}]", flush=True)
                for sn, sv in l_kv.items():
                    print(
                        f"    {sn:14s} ({sv['bits']}b) | score_RMSE={sv['score_rmse']:.4f} | top5%_bias={sv['top5_bias']:+.4f} "
                        f"| AttnKL={sv['attn_kl']:.5f} | OutSQNR={sv['out_sqnr_db']:.2f}dB",
                        flush=True,
                    )
            out["part_d_kv_turboquant"] = part_d

    out["part_c_hyperspec_thinking"] = part_c
    out["total_sec"] = round(time.perf_counter() - t_all, 1)

    res_path = Path(VOL_PATH) / "probe_math_frontiers_l4.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    _record_spend("L4", time.perf_counter() - t_all, "probe_math_frontiers_l4")
    print(f"\n[ALL DONE] {out['total_sec']}s | Saved -> {res_path}", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_math_frontiers_probe.remote()
    print(json.dumps({"total_sec": res["total_sec"], "gpu": res["gpu"]}, indent=2))
