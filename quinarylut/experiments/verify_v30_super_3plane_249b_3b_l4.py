"""
QuinaryLUT v30 — `SUPER-3PLANE-2.49b` (PURE 0-TRAIN! NEAR-FP16 ATTENTION 3.0b + 2.5b RESIDUAL STREAM @ <2.50 BPW!)
===================================================================================================================
THE CLEANEST BIT-ALLOCATION BREAKTHROUGH AT FLAGSHIP ~2.49 BPW (100% PURE 0-TRAIN, ZERO TRAINING!):
  In `v24-GOLD` (2.5007 BPW -> 0.4374 KL, 90.2% BF16), `PCA-128` + `OutPCA80` spent 0.403 BPW on low-rank
  projections — where tail ranks 49..128 cost ~0.22 BPW for tiny marginal Hessian capture!
  Meanwhile, `v28` proved that dropping `up_proj` below 2.0b hurts SwiGLU — so EVERY matrix must stay >= 2.0b!

  `v30-SUPER-3PLANE` keeps ALL 36 layers' `gate_proj` & `up_proj` at FULL `2.0b` (11.5 dB, ZERO drop!),
  trims ONLY the flat tail PCA ranks (`PCA-128 -> PCA-48 / PCA-32`, keeping 100% of massive activation sinks!),
  and reinvests the freed ~0.22 BPW directly into ZERO-OVERHEAD 3-PLANE RESIDUAL TRELLIS (`2.5b ~14.1dB, 3.0b ~16.8dB!`):
    * Config A (`super_2495_pca48`, 2.4950 BPW): q=3.0b (16.8dB!), o=2.5b (14.1dB!), down=2.5b (14.1dB!), g/u=2.0b, kv=INT8, PCA-48, OutPCA48!
    * Config B (`super_2485_pca32`, 2.4850 BPW): q=3.0b (16.8dB!), o=3.0b (16.8dB! FULL NEAR-FP16 ATTN!), down=2.5b (14.1dB!), g/u=2.0b, kv=INT8, PCA-32, OutPCA48!

  Uses exact `v24-GOLD` champion LDLQ engine (`b_step=16`, 2-pass H256_A->P->H256_B Hadamard, NF4 PCA, 11-grp Ridge refit)!
"""
import gc
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import modal

app = modal.App("quinarylut-v30-super-3plane-249b-3b")
vol = modal.Volume.from_name("quinarylut-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46.0,<4.50.0",
        "datasets>=3.0.0",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "ninja",
    )
    .env({"USE_KERNELS": "0", "TOKENIZERS_PARALLELISM": "false"})
)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void vit_1b_k(const float* __restrict__ X, const float* __restrict__ lut4,
                         uint8_t* __restrict__ bp, float* __restrict__ Q, int Ts) {
    const int row = blockIdx.x, ns = threadIdx.x;
    const float* xr = X + (size_t)row * (Ts * 4);
    float* qr = Q + (size_t)row * (Ts * 4);
    uint8_t* bpr = bp + (size_t)row * Ts * 256;
    __shared__ float c[2][256];
    int cur = 0; c[0][ns] = (ns == 0) ? 0.0f : 1e30f; __syncthreads();
    int base_p = ns >> 4;
    for (int t = 0; t < Ts; ++t) {
        int nxt = cur ^ 1;
        float x0=xr[4*t], x1=xr[4*t+1], x2=xr[4*t+2], x3=xr[4*t+3];
        float best_d = 1e35f; int best_m = 0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            int pred = base_p | (m << 4), ed = (m << 8) | ns;
            const float* w = lut4 + ed * 4;
            float e0=x0-w[0], e1=x1-w[1], e2=x2-w[2], e3=x3-w[3];
            float d = c[cur][pred] + e0*e0 + e1*e1 + e2*e2 + e3*e3;
            if (d < best_d) { best_d = d; best_m = m; }
        }
        c[nxt][ns] = best_d; bpr[(size_t)t * 256 + ns] = (uint8_t)best_m;
        cur = nxt; __syncthreads();
    }
    __shared__ float mv[256]; __shared__ int mi[256];
    mv[ns] = c[cur][ns]; mi[ns] = ns; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (ns < st && mv[ns+st] < mv[ns]) { mv[ns] = mv[ns+st]; mi[ns] = mi[ns+st]; }
        __syncthreads();
    }
    if (ns == 0) {
        int st = mi[0];
        for (int t = Ts - 1; t >= 0; --t) {
            int m = (int)bpr[(size_t)t * 256 + st], ed = (m << 8) | st;
            const float* w = lut4 + ed * 4;
            qr[4*t]=w[0]; qr[4*t+1]=w[1]; qr[4*t+2]=w[2]; qr[4*t+3]=w[3];
            st = (st >> 4) | (m << 4);
        }
    }
}

__global__ void vit_05b_k(const float* __restrict__ X, const float* __restrict__ lut4,
                          uint8_t* __restrict__ bp, float* __restrict__ Q, int Ts) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* xr = X + (size_t)row * (Ts * 4);
    float* qr = Q + (size_t)row * (Ts * 4);
    uint8_t* bpr = bp + (size_t)row * Ts * 1024;
    __shared__ float c[2][1024];
    int cur = 0;
    for (int k = 0; k < 4; ++k) { int s = tid*4 + k; c[0][s] = (s == 0) ? 0.0f : 1e30f; }
    __syncthreads();
    for (int t = 0; t < Ts; ++t) {
        int nxt = cur ^ 1;
        float x0=xr[4*t], x1=xr[4*t+1], x2=xr[4*t+2], x3=xr[4*t+3];
        for (int k = 0; k < 4; ++k) {
            int ns = tid*4 + k, base_p = ns >> 2;
            float best_d = 1e35f; int best_m = 0;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int pred = base_p | (m << 8), ed = (m << 10) | ns;
                const float* w = lut4 + ed * 4;
                float e0=x0-w[0], e1=x1-w[1], e2=x2-w[2], e3=x3-w[3];
                float d = c[cur][pred] + e0*e0 + e1*e1 + e2*e2 + e3*e3;
                if (d < best_d) { best_d = d; best_m = m; }
            }
            c[nxt][ns] = best_d; bpr[(size_t)t * 1024 + ns] = (uint8_t)best_m;
        }
        cur = nxt; __syncthreads();
    }
    __shared__ float mv[256]; __shared__ int mi[256];
    float bv = 1e35f; int bi = 0;
    for (int k = 0; k < 4; ++k) { int s = tid*4 + k; if (c[cur][s] < bv) { bv = c[cur][s]; bi = s; } }
    mv[tid] = bv; mi[tid] = bi; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && mv[tid+st] < mv[tid]) { mv[tid] = mv[tid+st]; mi[tid] = mi[tid+st]; }
        __syncthreads();
    }
    if (tid == 0) {
        int st = mi[0];
        for (int t = Ts - 1; t >= 0; --t) {
            int m = (int)bpr[(size_t)t * 1024 + st], ed = (m << 10) | st;
            const float* w = lut4 + ed * 4;
            qr[4*t]=w[0]; qr[4*t+1]=w[1]; qr[4*t+2]=w[2]; qr[4*t+3]=w[3];
            st = (st >> 2) | (m << 8);
        }
    }
}

__global__ void vit_joint_2b_k(
    const float* __restrict__ X,
    const int8_t* __restrict__ l1_i8, float sc1,
    const int8_t* __restrict__ l2_i8, float sc2,
    uint8_t* __restrict__ bp_m1, float* __restrict__ Q1, int Ts
) {
    const int row = blockIdx.x, ns1 = threadIdx.x;
    __shared__ int8_t s_l1[16384]; __shared__ int8_t s_l2[16384];
    __shared__ float c[2][256]; __shared__ uint8_t b_s2[2][256];
    const int32_t* g1 = reinterpret_cast<const int32_t*>(l1_i8);
    const int32_t* g2 = reinterpret_cast<const int32_t*>(l2_i8);
    int32_t* d1 = reinterpret_cast<int32_t*>(s_l1); int32_t* d2 = reinterpret_cast<int32_t*>(s_l2);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { int idx = k * 256 + ns1; d1[idx] = g1[idx]; d2[idx] = g2[idx]; }
    int cur = 0; c[0][ns1] = (ns1 == 0) ? 0.0f : 1e30f; b_s2[0][ns1] = 0; __syncthreads();
    const float* xr = X + (size_t)row * (Ts * 4);
    uint8_t* bpm1 = bp_m1 + (size_t)row * Ts * 256;
    int base_p1 = ns1 >> 4;
    for (int t = 0; t < Ts; ++t) {
        int nxt = cur ^ 1;
        float x0=xr[4*t], x1=xr[4*t+1], x2=xr[4*t+2], x3=xr[4*t+3];
        float best_d = 1e35f; int best_m1 = 0, best_ed2 = 0;
        for (int m1 = 0; m1 < 16; ++m1) {
            int pred1 = base_p1 | (m1 << 4);
            float pc = c[cur][pred1]; if (pc > 1e20f) continue;
            int ed1 = (m1 << 8) | ns1; const int8_t* w1 = s_l1 + (ed1 << 2);
            float r0=x0-(float)w1[0]*sc1, r1=x1-(float)w1[1]*sc1, r2=x2-(float)w1[2]*sc1, r3=x3-(float)w1[3]*sc1;
            int base_ed2 = ((int)b_s2[cur][pred1]) << 4;
            const int8_t* w2_base = s_l2 + (base_ed2 << 2);
            #pragma unroll 4
            for (int n4 = 0; n4 < 16; ++n4) {
                const int8_t* w2 = w2_base + (n4 << 2);
                float e0=r0-(float)w2[0]*sc2, e1=r1-(float)w2[1]*sc2, e2=r2-(float)w2[2]*sc2, e3=r3-(float)w2[3]*sc2;
                float d = pc + e0*e0 + e1*e1 + e2*e2 + e3*e3;
                if (d < best_d) { best_d = d; best_m1 = m1; best_ed2 = base_ed2 | n4; }
            }
        }
        c[nxt][ns1] = best_d; b_s2[nxt][ns1] = (uint8_t)(best_ed2 & 0xFF);
        bpm1[(size_t)t * 256 + ns1] = (uint8_t)best_m1;
        cur = nxt; __syncthreads();
    }
    __shared__ float mv[256]; __shared__ int mi[256];
    mv[ns1] = c[cur][ns1]; mi[ns1] = ns1; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (ns1 < st && mv[ns1+st] < mv[ns1]) { mv[ns1] = mv[ns1+st]; mi[ns1] = mi[ns1+st]; }
        __syncthreads();
    }
    if (ns1 == 0) {
        int st1 = mi[0]; float* q1r = Q1 + (size_t)row * (Ts * 4);
        for (int t = Ts - 1; t >= 0; --t) {
            int m1 = (int)bpm1[(size_t)t * 256 + st1], ed1 = (m1 << 8) | st1;
            const int8_t* w1 = s_l1 + (ed1 << 2);
            q1r[4*t]=(float)w1[0]*sc1; q1r[4*t+1]=(float)w1[1]*sc1; q1r[4*t+2]=(float)w1[2]*sc1; q1r[4*t+3]=(float)w1[3]*sc1;
            st1 = (st1 >> 4) | (m1 << 4);
        }
    }
}

torch::Tensor v_1b(torch::Tensor X, torch::Tensor lut4) {
    auto Xc = X.contiguous(), lc = lut4.contiguous(); int B = Xc.size(0), T = Xc.size(1), Ts = T / 4;
    auto Q = torch::empty_like(Xc);
    int mb = std::max(1, (int)(256LL*1024*1024 / ((int64_t)Ts * 256)));
    auto bp = torch::empty({std::min(B, mb), Ts, 256}, torch::TensorOptions().dtype(torch::kUInt8).device(Xc.device()));
    for (int b0 = 0; b0 < B; b0 += mb) {
        int cb = std::min(mb, B - b0);
        vit_1b_k<<<cb, 256>>>(Xc.data_ptr<float>()+(size_t)b0*T, lc.data_ptr<float>(), bp.data_ptr<uint8_t>(),
            Q.data_ptr<float>()+(size_t)b0*T, Ts);
    }
    return Q;
}

torch::Tensor v_05b(torch::Tensor X, torch::Tensor lut4) {
    auto Xc = X.contiguous(), lc = lut4.contiguous(); int B = Xc.size(0), T = Xc.size(1), Ts = T / 4;
    auto Q = torch::empty_like(Xc);
    int mb = std::max(1, (int)(256LL*1024*1024 / ((int64_t)Ts * 1024)));
    auto bp = torch::empty({std::min(B, mb), Ts, 1024}, torch::TensorOptions().dtype(torch::kUInt8).device(Xc.device()));
    for (int b0 = 0; b0 < B; b0 += mb) {
        int cb = std::min(mb, B - b0);
        vit_05b_k<<<cb, 256>>>(Xc.data_ptr<float>()+(size_t)b0*T, lc.data_ptr<float>(), bp.data_ptr<uint8_t>(),
            Q.data_ptr<float>()+(size_t)b0*T, Ts);
    }
    return Q;
}

torch::Tensor v_j2_p1(torch::Tensor X, torch::Tensor l1, float sc1, torch::Tensor l2, float sc2) {
    auto Xc = X.contiguous(), c1 = l1.contiguous(), c2 = l2.contiguous(); int B = Xc.size(0), T = Xc.size(1), Ts = T / 4;
    auto Q1 = torch::empty_like(Xc);
    int mb = std::max(1, (int)(256LL*1024*1024 / ((int64_t)Ts * 256)));
    auto bp = torch::empty({std::min(B, mb), Ts, 256}, torch::TensorOptions().dtype(torch::kUInt8).device(Xc.device()));
    for (int b0 = 0; b0 < B; b0 += mb) {
        int cb = std::min(mb, B - b0);
        vit_joint_2b_k<<<cb, 256>>>(Xc.data_ptr<float>()+(size_t)b0*T, c1.data_ptr<int8_t>(), sc1, c2.data_ptr<int8_t>(), sc2,
            bp.data_ptr<uint8_t>(), Q1.data_ptr<float>()+(size_t)b0*T, Ts);
    }
    return Q1;
}
"""

CPP_DECL = """
torch::Tensor v_1b(torch::Tensor X, torch::Tensor lut4);
torch::Tensor v_05b(torch::Tensor X, torch::Tensor lut4);
torch::Tensor v_j2_p1(torch::Tensor X, torch::Tensor l1, float sc1, torch::Tensor l2, float sc2);
"""


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=2400)
def run_v30_super_3plane(cfg_name: str):
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42); np.random.seed(42)
    dev = torch.device("cuda"); t0_all = time.time()

    ext = load_inline(
        name="v30_s3p_ext", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
        functions=["v_1b", "v_05b", "v_j2_p1"],
        extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False,
    )

    cb20 = torch.load("/vol/v20_coupled_dp4a_codebooks.pt", map_location="cpu", weights_only=False)
    b4_1 = cb20["c2w_1"].to(dev).contiguous(); b4_s1 = float(cb20["c2w_s1"])
    b4_2 = cb20["c2w_2"].to(dev).contiguous(); b4_s2 = float(cb20["c2w_s2"]); b4_2f = (b4_2.float() * b4_s2).contiguous()
    c15_2f = (cb20["c15_2"].to(dev, dtype=torch.float32) * float(cb20["c15_s2"])).contiguous()
    l10_f = (cb20["v18_p1_i8"].to(dev, dtype=torch.float32) * float(cb20["v18_sc1"])).contiguous()

    # Calibrate unit-Gaussian 0.5b codebook & EXACT 3-Plane residual scales sig20!
    l05_raw = c15_2f / c15_2f.pow(2).mean().sqrt().clamp_min(1e-6)
    with torch.no_grad():
        Xt = torch.randn((1024, 256), device=dev)
        Qt05 = ext.v_05b(Xt, l05_raw)
        al05 = float((Qt05 * Xt).sum() / Qt05.pow(2).sum().clamp_min(1e-12))
        sc05 = float((l05_raw * al05).abs().max()) / 127.0
        l05_f = (torch.clamp(torch.round((l05_raw * al05) / sc05), -127, 127) * sc05).contiguous()

        q1 = ext.v_j2_p1(Xt, b4_1, b4_s1, b4_2, b4_s2)
        q20 = q1 + ext.v_1b(Xt - q1, b4_2f)
        res20 = Xt - q20
        sig20 = float(res20.pow(2).mean().sqrt().item())
        sq20 = 10.0 * math.log10(float(Xt.pow(2).sum() / res20.pow(2).sum().clamp_min(1e-12)))
        q25 = q20 + ext.v_05b(res20 / sig20, l05_f) * sig20
        sq25 = 10.0 * math.log10(float(Xt.pow(2).sum() / (Xt - q25).pow(2).sum().clamp_min(1e-12)))
        q30 = q20 + ext.v_1b(res20 / sig20, l10_f) * sig20
        sq30 = 10.0 * math.log10(float(Xt.pow(2).sum() / (Xt - q30).pow(2).sum().clamp_min(1e-12)))
    print(f"[{cfg_name}] 3-Plane Trellis (sig20={sig20:.4f}): 2.0b={sq20:.2f}dB | 2.5b={sq25:.2f}dB | 3.0b={sq30:.2f}dB ({time.time()-t0_all:.1f}s)", flush=True)

    LOCAL_DIR = "/vol/qwen25_3b_instruct"
    cache = torch.load("/vol/v155_3b_teacher_cache.pt", map_location="cpu", weights_only=False)
    uc = torch.load("/vol/v155_3b_unpacked_bos_cache.pt", map_location="cpu", weights_only=False)
    val_seqs, calib_seqs = cache["val_seqs"], cache["calib_seqs"]
    va_tidx, va_tp, va_tail = cache["va_tidx"], cache["va_tp"], cache["va_tail"]
    n_layers, d_model, d_ff = cache["n_layers"], cache["d_model"], cache["d_ff"]
    u_seqs, u_mask = uc["u_seqs"], uc["u_mask"]
    tok = AutoTokenizer.from_pretrained(LOCAL_DIR)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    if cfg_name == "super_2495_pca48":
        label = "v30-Super3P_2.495b_PCA48"
        q_r, o_r, g_r, u_r, d_r = 3.0, 2.5, 2.0, 2.0, 2.5
        r_in_8, r_in_4 = 16, 32     # PCA-48 (16@INT8 + 32@NF4)
        r_out_8, r_out_4 = 16, 32   # OutPCA48 (16@INT8 + 32@NF4)
    else:
        label = "v30-Super3P_2.485b_PCA32"
        q_r, o_r, g_r, u_r, d_r = 3.0, 3.0, 2.0, 2.0, 2.5
        r_in_8, r_in_4 = 16, 16     # PCA-32 (16@INT8 + 16@NF4)
        r_out_8, r_out_4 = 16, 32   # OutPCA48 (16@INT8 + 32@NF4)
    r_in_tot = r_in_8 + r_in_4; r_out_tot = r_out_8 + r_out_4

    tot_w = 2*d_model*d_model + 2*256*d_model + 2*d_ff*d_model + d_model*d_ff
    n_s4_in = max(1, r_in_4 // 32)  # 1 FP16 scale per 16/32 NF4 block
    bits = (
        d_model*d_model*(q_r + o_r) + d_ff*d_model*(g_r + u_r) + d_model*d_ff*d_r
        + (2*d_model + 2*d_ff)*(16 + r_in_8*8 + r_in_4*4 + n_s4_in*16) + 3*(d_model*r_in_tot*8 + r_in_tot*16)
        + 2*256*d_model*8.008
        + d_model*math.ceil(d_ff/1024)*16 + d_model*r_out_tot*8 + r_out_tot*16
        + r_out_8*d_ff*8 + r_out_8*(d_ff//128)*16 + r_out_4*d_ff*4 + r_out_4*(d_ff//128)*16
    )
    t_bpw = bits / tot_w
    print(f"\n{'='*108}\nBUILDING {label} | STRICT HONEST TOTAL = {t_bpw:.4f} BPW (q={q_r}b o={o_r}b d={d_r}b g/u=2.0b kv=INT8 PCA-{r_in_tot} OutPCA{r_out_tot}, 0-TRAIN!)\n{'='*108}", flush=True)

    # Exact v24-GOLD 2-Pass Hadamard Transforms (H256_A -> P -> H256_B)
    def build_had(n, seed):
        H = np.array([[1.0]], dtype=np.float32)
        while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(n)
        return torch.tensor(np.random.default_rng(seed).choice([-1.0, 1.0], size=n).astype(np.float32)[:, None] * H, device=dev)

    H16 = build_had(16, 101); H32 = build_had(32, 202)
    H256_A = build_had(256, 303); H256_B = build_had(256, 404); H256_M = build_had(256, 505)
    H2048 = build_had(2048, 707); H2048_M = build_had(2048, 808)
    _nb_d = d_ff // 256; _idx_d = torch.arange(d_ff, device=dev)
    _p2_d = ((_idx_d % _nb_d) * 256 + (_idx_d // _nb_d)).contiguous()
    _p2_d_inv = torch.argsort(_p2_d).contiguous()

    def rot_2p(W):
        orig_sh = W.shape; X = W.reshape(-1, d_ff)
        Y = (X.view(-1, _nb_d, 256) @ H256_A).reshape(-1, d_ff)
        return (Y[:, _p2_d].view(-1, _nb_d, 256) @ H256_B).reshape(orig_sh)
    def unrot_2p(W):
        orig_sh = W.shape; X = W.reshape(-1, d_ff)
        Y = (X.view(-1, _nb_d, 256) @ H256_B.t()).reshape(-1, d_ff)
        return (Y[:, _p2_d_inv].view(-1, _nb_d, 256) @ H256_A.t()).reshape(orig_sh)
    def rot_H_2p(H_in): return rot_2p(rot_2p(H_in).t()).t()
    def rot_rows(W, H_M): M, K = W.shape; b = H_M.shape[0]; return (H_M @ W.view(M//b, b, K)).reshape(M, K)
    def unrot_rows(W, H_M): M, K = W.shape; b = H_M.shape[0]; return (H_M.t() @ W.view(M//b, b, K)).reshape(M, K)

    NF4_LVLS = torch.tensor([
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
         0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
         0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
    ], device=dev, dtype=torch.float32)

    def q_nf4_rows(X):
        s = X.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        idx = ((X / s).unsqueeze(-1) - NF4_LVLS).abs().argmin(-1)
        return NF4_LVLS[idx] * s

    def q_pca_nf4(L):
        X8, X4 = L[:, :r_in_8], L[:, r_in_8:r_in_tot]
        c8 = torch.sqrt((X8*X8).mean(0, keepdim=True)+1e-12); r8 = (X8/c8) @ H16
        s8 = r8.abs().amax(1, keepdim=True).clamp_min(1e-8)/127.0
        q8 = ((torch.clamp(torch.round(r8/s8),-127,127)*s8) @ H16.t()) * c8
        c4 = torch.sqrt((X4*X4).mean(0, keepdim=True)+1e-12)
        H4m = H16 if r_in_4 == 16 else H32
        r4 = (X4/c4) @ H4m
        q4 = (q_nf4_rows(r4) @ H4m.t()) * c4
        return torch.cat([q8, q4], dim=1)

    def q_outpca_nf4(Bs):
        X8 = Bs[:r_out_8].view(r_out_8, d_ff // 128, 128)
        s8 = X8.abs().amax(2, keepdim=True).clamp_min(1e-8) / 127.0
        q8 = (torch.clamp(torch.round(X8 / s8), -127, 127) * s8).reshape(r_out_8, d_ff)
        X4 = Bs[r_out_8:r_out_tot].view(r_out_4, d_ff // 128, 128)
        q4 = q_nf4_rows(X4).reshape(r_out_4, d_ff)
        return torch.cat([q8, q4], dim=0)

    def q_U_col_i8(U):
        sc = U.abs().amax(0, keepdim=True).clamp_min(1e-8) / 127.0
        return torch.clamp(torch.round(U / sc), -127, 127) * sc
    def q_int8_row(W):
        s = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0
        return torch.clamp(torch.round(W / s), -127, 127) * s

    def cholesky_U(H_mat):
        prev = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
        H32_m = 0.5 * (H_mat.float() + H_mat.float().t()); K = H32_m.shape[0]
        damp = max(0.01 * float(torch.diagonal(H32_m).clamp_min(1e-8).mean()), 1e-5)
        H32_m.diagonal().add_(damp); H_rev = H32_m.flip(0, 1).contiguous(); del H32_m
        L_r = None
        for mult in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0):
            try: L_r = torch.linalg.cholesky(H_rev); break
            except RuntimeError: H_rev.diagonal().add_(damp * mult)
        del H_rev
        if L_r is None:
            torch.backends.cuda.matmul.allow_tf32 = prev; return torch.eye(K, device=dev)
        U = torch.linalg.solve_triangular(L_r, torch.eye(K, device=dev), upper=False).flip(0, 1).contiguous()
        del L_r; torch.backends.cuda.matmul.allow_tf32 = prev
        return U

    def q_3plane(Bn, rate):
        X = Bn.t().contiguous()
        q1 = ext.v_j2_p1(X, b4_1, b4_s1, b4_2, b4_s2)
        q20 = q1 + ext.v_1b(X - q1, b4_2f)
        if rate == 2.0: return q20.t()
        r = (X - q20) / sig20
        if rate == 2.5: return (q20 + ext.v_05b(r, l05_f) * sig20).t()
        return (q20 + ext.v_1b(r, l10_f) * sig20).t()

    def ldlq_q(W_rot, H_rot, H_M, rate, g_size=2048, b_step=16):
        M, K = W_rot.shape; W0 = rot_rows(W_rot, H_M); U = cholesky_U(H_rot)
        Ww = W0.clone(); Q0 = torch.empty_like(Ww); sc_list = []
        for g0 in range(0, K, g_size):
            g1 = min(g0 + g_size, K); glen = g1 - g0
            sc = torch.sqrt((Ww[:, g0:g1]**2).mean(1, keepdim=True) + 1e-12)
            sc_list.append((g0, g1, sc))
            Err_g = torch.zeros((M, glen), device=dev)
            for lb in range(0, glen, b_step):
                b0 = g0 + lb; b1 = min(b0 + b_step, g1)
                B = Ww[:, b0:b1]; Bn = B / sc.clamp_min(1e-8)
                Qn = q_3plane(Bn, rate)
                Qb = Qn * sc; Q0[:, b0:b1] = Qb
                err = torch.linalg.solve_triangular(U[b0:b1, b0:b1].t(), (B - Qb).t(), upper=False).t()
                Err_g[:, lb:lb+(b1-b0)] = err
                if b1 < g1: Ww[:, b1:g1].addmm_(err, U[b0:b1, b1:g1], beta=1.0, alpha=-1.0)
            if g1 < K: Ww[:, g1:].addmm_(Err_g, U[g0:g1, g1:], beta=1.0, alpha=-1.0)
        del U, Ww
        return W0, Q0, sc_list

    def refit_multi_group_scales(W0, Q0, sc_groups, H_rot, lam_ridge=0.10):
        M = W0.shape[0]; G_n = len(sc_groups)
        H = 0.5 * (H_rot + H_rot.t()).clone()
        H.diagonal().add_(lam_ridge * float(torch.diagonal(H).clamp_min(1e-8).mean()))
        A = torch.zeros((M, G_n, G_n), device=dev); rhs = torch.zeros((M, G_n), device=dev)
        for i, (s1, e1, _) in enumerate(sc_groups):
            QH = Q0[:, s1:e1] @ H[s1:e1, :]; rhs[:, i] = (QH * W0).sum(1)
            for j, (s2, e2, _) in enumerate(sc_groups): A[:, i, j] = (QH[:, s2:e2] * Q0[:, s2:e2]).sum(1)
        del H
        A = 0.5 * (A + A.transpose(1, 2))
        eye_g = torch.eye(G_n, device=dev).unsqueeze(0)
        d_reg = 1e-4 * A.diagonal(dim1=1, dim2=2).clamp_min(1e-8).mean(1, keepdim=True).unsqueeze(-1)
        alpha = torch.linalg.solve(A + d_reg * eye_g, rhs.unsqueeze(-1)).squeeze(-1).clamp(0.70, 1.35)
        Q_out = Q0.clone()
        for i, (s1, e1, _) in enumerate(sc_groups): Q_out[:, s1:e1].mul_(alpha[:, i:i+1])
        return Q_out

    # Collect Multi-Domain CS-BFP h_rms
    N_WIKI_CAL, N_CM_CAL = 16, 32
    W_SEQ_LEN, U_SEQ_LEN = calib_seqs.shape[1], u_seqs.shape[1]
    pos_w = torch.arange(W_SEQ_LEN, device=dev).unsqueeze(0)
    pos_u = torch.arange(U_SEQ_LEN, device=dev).unsqueeze(0)
    h_rms_multi, n_order_multi = {}, {}
    with torch.no_grad():
        ref_m = AutoModelForCausalLM.from_pretrained(LOCAL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        ref_m.eval()
        hw = [ref_m.model.embed_tokens(calib_seqs[i:i+4].to(dev)).cpu() for i in range(0, N_WIKI_CAL, 4)]
        hu = [ref_m.model.embed_tokens(u_seqs[i:i+4].to(dev)).cpu() for i in range(0, N_CM_CAL, 4)]
        um = [u_mask[i:i+4].to(dev) for i in range(0, N_CM_CAL, 4)]
        c_tri = torch.triu(torch.full((U_SEQ_LEN, U_SEQ_LEN), -1e4, dtype=torch.bfloat16, device=dev), diagonal=1)[None, None, :, :]
        amu = [torch.minimum((1.0 - am[:, None, None, :].to(torch.bfloat16)) * (-1e4), c_tri) for am in um]
        cos_w, sin_w = ref_m.model.rotary_emb(hw[0].to(dev), pos_w)
        cos_u, sin_u = ref_m.model.rotary_emb(hu[0].to(dev), pos_u)
        for li, layer in enumerate(ref_m.model.layers):
            hrw = torch.zeros(d_ff, dtype=torch.float64, device=dev); hrc = torch.zeros_like(hrw); ntw, ntc = 0, 0
            for bi in range(len(hw)):
                xb = hw[bi].to(dev)
                rm = xb + layer.self_attn(hidden_states=layer.input_layernorm(xb), attention_mask=None, position_embeddings=(cos_w, sin_w))[0]
                xm = layer.post_attention_layernorm(rm)
                h = (F.silu(layer.mlp.gate_proj(xm)) * layer.mlp.up_proj(xm)).reshape(-1, d_ff).float()
                hrw.add_((h*h).sum(0).to(torch.float64)); ntw += h.shape[0]
                hw[bi] = (rm + layer.mlp.down_proj(h.to(torch.bfloat16).view(*rm.shape[:-1], d_ff))).cpu()
            for bi in range(len(hu)):
                xb = hu[bi].to(dev); msk = um[bi].reshape(-1).bool()
                rm = xb + layer.self_attn(hidden_states=layer.input_layernorm(xb), attention_mask=amu[bi], position_embeddings=(cos_u, sin_u))[0]
                xm = layer.post_attention_layernorm(rm); hf = F.silu(layer.mlp.gate_proj(xm)) * layer.mlp.up_proj(xm)
                h = hf.reshape(-1, d_ff)[msk].float(); hrc.add_((h*h).sum(0).to(torch.float64)); ntc += h.shape[0]
                hu[bi] = (rm + layer.mlp.down_proj(hf)).cpu()
            h_rms = torch.sqrt(0.45*(hrw/max(ntw,1)) + 0.55*(hrc/max(ntc,1)) + 1e-12).float()
            h_rms_multi[li] = h_rms.cpu()
            Wd = layer.mlp.down_proj.weight.detach().float()
            n_order_multi[li] = torch.argsort((Wd*Wd).sum(0) * (h_rms*h_rms), descending=True).cpu()
        del ref_m, hw, hu; gc.collect(); torch.cuda.empty_cache()

    # PURE 0-TRAIN 36-LAYER QUANTIZATION (`b_step=16`!)
    t_q0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(LOCAL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.eval()
    with torch.no_grad():
        hw_q = [model.model.embed_tokens(calib_seqs[i:i+4].to(dev)).cpu() for i in range(0, N_WIKI_CAL, 4)]
        hu_q = [model.model.embed_tokens(u_seqs[i:i+4].to(dev)).cpu() for i in range(0, N_CM_CAL, 4)]
        hw_bf = [t.clone() for t in hw_q]; hu_bf = [t.clone() for t in hu_q]
        cos_w, sin_w = model.model.rotary_emb(hw_q[0].to(dev), pos_w)
        cos_u, sin_u = model.model.rotary_emb(hu_q[0].to(dev), pos_u)
        um_gpu = [u_mask[i:i+4].to(dev) for i in range(0, N_CM_CAL, 4)]
        c_tri = torch.triu(torch.full((U_SEQ_LEN, U_SEQ_LEN), -1e4, dtype=torch.bfloat16, device=dev), diagonal=1)[None, None, :, :]
        attn_m_u = [torch.minimum((1.0 - am[:, None, None, :].to(torch.bfloat16)) * (-1e4), c_tri) for am in um_gpu]

        def fit_H_QEP(xwq, xuq, xwb, xub):
            Hw = torch.zeros((d_model, d_model), dtype=torch.float64, device=dev); Hc = torch.zeros_like(Hw)
            Cw = torch.zeros_like(Hw); Cc = torch.zeros_like(Hw); ntw, ntc = 0, 0
            for xq, xb in zip(xwq, xwb):
                xq64, xb64 = xq.to(dev, dtype=torch.float64), xb.to(dev, dtype=torch.float64)
                Hw.addmm_(xq64.t(), xq64); Cw.addmm_(xb64.t(), xq64); ntw += xq64.shape[0]
            for xq, xb in zip(xuq, xub):
                xq64, xb64 = xq.to(dev, dtype=torch.float64), xb.to(dev, dtype=torch.float64)
                Hc.addmm_(xq64.t(), xq64); Cc.addmm_(xb64.t(), xq64); ntc += xq64.shape[0]
            Hw /= max(ntw, 1); Cw /= max(ntw, 1); Hc /= max(ntc, 1); Cc /= max(ntc, 1)
            trw = float(torch.trace(Hw)); trc = float(torch.trace(Hc))
            Hm = (0.45*(Hw/trw) + 0.55*(Hc/trc)) * trw
            Cm = (0.45*(Cw/trw) + 0.55*(Cc/trc)) * trw
            lam = 0.35 * float(torch.diagonal(Hm).mean())
            P = torch.linalg.solve(Hm + lam*torch.eye(d_model, dtype=torch.float64, device=dev), (Cm - Hm).t()).t().float()
            return Hm, P

        def quant_2048_mat(W_tgt, H_m, H_M, rate):
            _, V = torch.linalg.eigh(0.5*(H_m + H_m.t()))
            Ur_fp = V.flip(1)[:, :r_in_tot].float(); Ur = q_U_col_i8(Ur_fp)
            H32_m = H_m.float()
            Hp = H32_m - (H32_m@Ur_fp)@Ur_fp.t() - Ur_fp@(Ur_fp.t()@H32_m) + Ur_fp@(Ur_fp.t()@H32_m@Ur_fp)@Ur_fp.t()
            Hpr = (H2048.double().t() @ Hp.double() @ H2048.double()).float()
            Wp = W_tgt - (W_tgt @ Ur_fp) @ Ur_fp.t()
            _, Q0, _ = ldlq_q(Wp @ H2048, Hpr, H_M, rate=rate, g_size=2048, b_step=16)
            Qb = unrot_rows(Q0, H_M) @ H2048.t(); del Q0
            QbH = Qb @ Hp
            ao = ((Wp * QbH).sum(1, keepdim=True) / (Qb * QbH).sum(1, keepdim=True).clamp_min(1e-12)).clamp(0.7, 1.3)
            Qb_sc = Qb * ao
            L_abs = q_pca_nf4((W_tgt - Qb_sc) @ Ur)
            return Qb_sc + L_abs @ Ur.t()

        for li, layer in enumerate(model.model.layers):
            tl = time.time()
            xq_wb, xo_wb, xm_wb, g_wb, u_wb, y_wb = [], [], [], [], [], []
            xq_ub, xo_ub, xm_ub, g_ub, u_ub, y_ub = [], [], [], [], [], []
            hw_bn, hu_bn = [], []
            o_cap = [None]
            hk_o = layer.self_attn.o_proj.register_forward_hook(lambda m, i, o: o_cap.__setitem__(0, i[0].detach()))
            for bi in range(len(hw_bf)):
                xb = hw_bf[bi].to(dev); x1 = layer.input_layernorm(xb)
                xq_wb.append(x1.reshape(-1, d_model).float().cpu())
                ao = layer.self_attn(hidden_states=x1, attention_mask=None, position_embeddings=(cos_w, sin_w))[0]
                xo_wb.append(o_cap[0].reshape(-1, d_model).float().cpu())
                rm = xb + ao; xm = layer.post_attention_layernorm(rm)
                xm_wb.append(xm.reshape(-1, d_model).float().cpu())
                gb = layer.mlp.gate_proj(xm).reshape(-1, d_ff).float(); ub = layer.mlp.up_proj(xm).reshape(-1, d_ff).float()
                g_wb.append(gb.cpu()); u_wb.append(ub.cpu())
                ym = layer.mlp.down_proj((F.silu(gb)*ub).to(torch.bfloat16).view(*rm.shape[:-1], d_ff))
                y_wb.append(ym.reshape(-1, d_model).float().cpu()); hw_bn.append((rm + ym).cpu())
            for bi in range(len(hu_bf)):
                xb = hu_bf[bi].to(dev); msk = um_gpu[bi].reshape(-1).bool(); x1 = layer.input_layernorm(xb)
                xq_ub.append(x1.reshape(-1, d_model)[msk].float().cpu())
                ao = layer.self_attn(hidden_states=x1, attention_mask=attn_m_u[bi], position_embeddings=(cos_u, sin_u))[0]
                xo_ub.append(o_cap[0].reshape(-1, d_model)[msk].float().cpu())
                rm = xb + ao; xm = layer.post_attention_layernorm(rm)
                xm_ub.append(xm.reshape(-1, d_model)[msk].float().cpu())
                gb = layer.mlp.gate_proj(xm).reshape(-1, d_ff)[msk].float(); ub = layer.mlp.up_proj(xm).reshape(-1, d_ff)[msk].float()
                g_ub.append(gb.cpu()); u_ub.append(ub.cpu())
                ym = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(xm))*layer.mlp.up_proj(xm))
                y_ub.append(ym.reshape(-1, d_model)[msk].float().cpu()); hu_bn.append((rm + ym).cpu())
            hk_o.remove()

            # A) Attention (NEAR-FP16 3.0b q_proj, 2.5b/3.0b o_proj, INT8 k/v!)
            xq_wq = [layer.input_layernorm(t.to(dev)).reshape(-1, d_model).float().cpu() for t in hw_q]
            xq_uq = [layer.input_layernorm(hu_q[bi].to(dev)).reshape(-1, d_model)[um_gpu[bi].reshape(-1).bool()].float().cpu() for bi in range(len(hu_q))]
            H_qkv, P_qkv = fit_H_QEP(xq_wq, xq_uq, xq_wb, xq_ub)
            for attr in ("k_proj", "v_proj"):
                lin = getattr(layer.self_attn, attr); Wr = lin.weight.detach().float()
                lin.weight.data.copy_(q_int8_row(Wr + 0.25*(Wr @ P_qkv)).to(torch.bfloat16))
            Wq_raw = layer.self_attn.q_proj.weight.detach().float()
            layer.self_attn.q_proj.weight.data.copy_(quant_2048_mat(Wq_raw + 0.25*(Wq_raw @ P_qkv), H_qkv, H2048_M, q_r).to(torch.bfloat16))

            xo_wq, xo_uq = [], []
            hk_o2 = layer.self_attn.o_proj.register_forward_hook(lambda m, i, o: o_cap.__setitem__(0, i[0].detach()))
            for bi in range(len(hw_q)):
                layer.self_attn(hidden_states=layer.input_layernorm(hw_q[bi].to(dev)), attention_mask=None, position_embeddings=(cos_w, sin_w))
                xo_wq.append(o_cap[0].reshape(-1, d_model).float().cpu())
            for bi in range(len(hu_q)):
                msk = um_gpu[bi].reshape(-1).bool()
                layer.self_attn(hidden_states=layer.input_layernorm(hu_q[bi].to(dev)), attention_mask=attn_m_u[bi], position_embeddings=(cos_u, sin_u))
                xo_uq.append(o_cap[0].reshape(-1, d_model)[msk].float().cpu())
            hk_o2.remove()
            H_o, P_o = fit_H_QEP(xo_wq, xo_uq, xo_wb, xo_ub)
            Wo_raw = layer.self_attn.o_proj.weight.detach().float()
            layer.self_attn.o_proj.weight.data.copy_(quant_2048_mat(Wo_raw + 0.25*(Wo_raw @ P_o), H_o, H2048_M, o_r).to(torch.bfloat16))

            # B) MLP gate/up (FULL 2.0b ZERO DROP!)
            rm_wq, rm_uq, xm_wq, xm_uq = [], [], [], []
            for bi in range(len(hw_q)):
                xq = hw_q[bi].to(dev)
                rm = xq + layer.self_attn(hidden_states=layer.input_layernorm(xq), attention_mask=None, position_embeddings=(cos_w, sin_w))[0]
                rm_wq.append(rm.cpu()); xm_wq.append(layer.post_attention_layernorm(rm).reshape(-1, d_model).float().cpu())
            for bi in range(len(hu_q)):
                xq = hu_q[bi].to(dev); msk = um_gpu[bi].reshape(-1).bool()
                rm = xq + layer.self_attn(hidden_states=layer.input_layernorm(xq), attention_mask=attn_m_u[bi], position_embeddings=(cos_u, sin_u))[0]
                rm_uq.append(rm.cpu()); xm_uq.append(layer.post_attention_layernorm(rm).reshape(-1, d_model)[msk].float().cpu())
            H_m, P_m = fit_H_QEP(xm_wq, xm_uq, xm_wb, xm_ub)

            Wg_raw = layer.mlp.gate_proj.weight.detach().float()
            Wu_raw = layer.mlp.up_proj.weight.detach().float()
            Wd_raw = layer.mlp.down_proj.weight.detach().float()
            n_ord = n_order_multi[li].to(dev)
            Wg_raw = Wg_raw[n_ord]; Wu_raw = Wu_raw[n_ord]; Wd_raw = Wd_raw[:, n_ord]
            h_rms = h_rms_multi[li].to(dev)[n_ord]
            wd_rms = torch.sqrt((Wd_raw**2).mean(0) + 1e-12)
            s_cs = torch.sqrt((h_rms / wd_rms.clamp_min(1e-6)).clamp(0.05, 20.0))
            Wu_bal = Wu_raw / s_cs.unsqueeze(1); Wd_bal = Wd_raw * s_cs.unsqueeze(0)

            Wg_f = quant_2048_mat(Wg_raw + 0.25*(Wg_raw @ P_m), H_m, H256_M, g_r)
            Wu_f = quant_2048_mat(Wu_bal + 0.25*(Wu_bal @ P_m), H_m, H256_M, u_r)

            ng = torch.zeros(d_ff, dtype=torch.float64, device=dev); dg = torch.zeros_like(ng)
            nu = torch.zeros_like(ng); du = torch.zeros_like(ng)
            for xml, gbl, ubl in [(xm_wq, g_wb, u_wb), (xm_uq, g_ub, u_ub)]:
                for xmc, gbc, ubc in zip(xml, gbl, ubl):
                    xmg = xmc.to(dev); gb = gbc.to(dev)[:, n_ord]; ub = (ubc.to(dev)[:, n_ord]) / s_cs.unsqueeze(0)
                    gq = xmg @ Wg_f.t(); uq = xmg @ Wu_f.t()
                    sig = torch.sigmoid(gb); sg = gb * sig; sdp = sig * (1.0 + gb*(1.0 - sig))
                    wg = (sdp * ub)**2 + 1e-4; wu = (sg**2) + 1e-4
                    ng.add_((wg*gb*gq).sum(0).to(torch.float64)); dg.add_((wg*gq*gq).sum(0).to(torch.float64))
                    nu.add_((wu*ub*uq).sum(0).to(torch.float64)); du.add_((wu*uq*uq).sum(0).to(torch.float64))
            gg = (ng / dg.clamp_min(1e-8)).clamp(0.65, 1.45).float()
            gu = (nu / du.clamp_min(1e-8)).clamp(0.65, 1.45).float()
            layer.mlp.gate_proj.weight.data.copy_((Wg_f * gg.unsqueeze(1)).to(torch.bfloat16))
            layer.mlp.up_proj.weight.data.copy_((Wu_f * gu.unsqueeze(1)).to(torch.bfloat16))
            del Wg_f, Wu_f

            # C) W_down: 2.5b 3-PLANE (14.1dB!) + OutPCA48-NF4 + 11-Grp Ridge Refit!
            Hd_w = torch.zeros((d_ff, d_ff), device=dev); Hd_c = torch.zeros((d_ff, d_ff), device=dev)
            hq_wc, hq_uc, hq_uf = [], [], []; ntw_d, ntc_d = 0, 0
            for bi in range(len(rm_wq)):
                xm = layer.post_attention_layernorm(rm_wq[bi].to(dev))
                hq = (F.silu(layer.mlp.gate_proj(xm)) * layer.mlp.up_proj(xm)).reshape(-1, d_ff).float()
                hq_wc.append(hq.cpu()); Hd_w.addmm_(hq.t(), hq); ntw_d += hq.shape[0]
            for bi in range(len(rm_uq)):
                xm = layer.post_attention_layernorm(rm_uq[bi].to(dev)); msk = um_gpu[bi].reshape(-1).bool()
                hf = F.silu(layer.mlp.gate_proj(xm)) * layer.mlp.up_proj(xm); hq_uf.append(hf.cpu())
                hq = hf.reshape(-1, d_ff)[msk].float(); hq_uc.append(hq.cpu())
                Hd_c.addmm_(hq.t(), hq); ntc_d += hq.shape[0]
            Hd_w /= max(ntw_d, 1); Hd_c /= max(ntc_d, 1)
            tw = float(torch.trace(Hd_w)); tc = float(torch.trace(Hd_c))
            Hdm = (0.45*(Hd_w/tw) + 0.55*(Hd_c/tc)) * tw
            del Hd_w, Hd_c

            prev = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
            G_ey = Wd_bal.double() @ Hdm.double() @ Wd_bal.double().t()
            _, V_ey = torch.linalg.eigh(0.5*(G_ey + G_ey.t()))
            V_o = V_ey.flip(1)[:, :r_out_tot].float(); V_q = q_U_col_i8(V_o)
            del G_ey, V_ey
            Hdm_2p = rot_H_2p(Hdm); del Hdm; torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = prev

            W0_d, Q0_d, sc_list_d = ldlq_q(rot_2p(Wd_bal - V_o @ (V_o.t() @ Wd_bal)), Hdm_2p, H2048_M, rate=d_r, g_size=1024, b_step=16)
            Q0_d = refit_multi_group_scales(W0_d, Q0_d, sc_list_d, Hdm_2p, lam_ridge=0.10)
            del W0_d, Hdm_2p; torch.cuda.empty_cache()
            Wdq_b = unrot_2p(unrot_rows(Q0_d, H2048_M)); del Q0_d
            E_d = Wd_bal - Wdq_b
            G_vq = V_q.t() @ V_q; G_vq = 0.5*(G_vq + G_vq.t()); G_vq.diagonal().add_(1e-6)
            Bs_q = q_outpca_nf4(rot_2p(torch.linalg.solve(G_vq, V_q.t() @ E_d)))
            Wdq_f = Wdq_b + V_q @ unrot_2p(Bs_q)

            no = torch.zeros(d_model, dtype=torch.float64, device=dev); do = torch.zeros_like(no)
            for hql, ybl in [(hq_wc, y_wb), (hq_uc, y_ub)]:
                for hqc, ybc in zip(hql, ybl):
                    yq = hqc.to(dev) @ Wdq_f.t(); yb = ybc.to(dev)
                    no.add_((yb * yq).sum(0).to(torch.float64)); do.add_((yq * yq).sum(0).to(torch.float64))
            go = (no / do.clamp_min(1e-8)).clamp(0.65, 1.45).float()
            layer.mlp.down_proj.weight.data.copy_((Wdq_f * go.unsqueeze(1)).to(torch.bfloat16))
            del Wdq_b, Wdq_f, Bs_q, V_o, V_q

            for bi in range(len(hw_q)):
                rm = rm_wq[bi].to(dev)
                hw_q[bi] = (rm + layer.mlp.down_proj(hq_wc[bi].to(dev).to(torch.bfloat16).view(*rm.shape[:-1], d_ff))).cpu()
            for bi in range(len(hu_q)):
                hu_q[bi] = (rm_uq[bi].to(dev) + layer.mlp.down_proj(hq_uf[bi].to(dev))).cpu()
            hw_bf, hu_bf = hw_bn, hu_bn
            if li in (0, 5, 11, 17, 23, 29, n_layers - 1):
                print(f"    [{label}] L{li:02d}/35 done in {time.time()-tl:.1f}s (tot {time.time()-t_q0:.1f}s)", flush=True)

    # LIVE EVALUATION (Val KL + Top1 + REAL LIVE HumanEval-30 & GSM8K-30!)
    @torch.no_grad()
    def eval_val():
        model.eval(); ft, t1t, n = 0.0, 0.0, 0
        for i in range(0, len(val_seqs), 4):
            lg = model(val_seqs[i:i+4].to(dev), use_cache=False).logits.float()
            logp = F.log_softmax(lg, dim=-1); tidx = va_tidx[i:i+4].to(dev).long()
            tp = va_tp[i:i+4].to(dev).float().clamp_min(1e-9); tail = va_tail[i:i+4].to(dev).float().clamp_min(1e-9)
            ltop = torch.gather(logp, -1, tidx)
            ltail = torch.log((1.0 - ltop.exp().sum(-1).clamp(0.0, 1.0 - 1e-7)).clamp_min(1e-7))
            fkl = (tp*(torch.log(tp)-ltop)).sum(-1) + tail*(torch.log(tail)-ltail)
            ft += float(fkl.mean()) * len(lg); t1t += float((lg.argmax(-1) == tidx[..., 0]).float().mean()) * 100.0 * len(lg); n += len(lg)
        return ft / n, t1t / n

    he_items = list(load_dataset("openai/openai_humaneval", split="test"))[:30]
    gsm_items = list(load_dataset("openai/gsm8k", "main", split="test"))[:30]

    def check_he(prompt, gen, test_code, entry):
        m = re.search(r"```(?:python)?\n(.*?)```", gen, re.DOTALL)
        code = m.group(1) if m else gen
        full = (code if f"def {entry}" in code else prompt + "\n" + code) + "\n" + test_code + f"\ncheck({entry})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(full); path = f.name
        try: return subprocess.run([sys.executable, path], capture_output=True, timeout=4).returncode == 0
        except Exception: return False
        finally:
            if os.path.exists(path): os.remove(path)

    def ext_num(t):
        m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", t)
        raw = m.group(1) if m else (re.findall(r"[-+]?\d[\d,]*\.?\d*", t)[-1] if re.findall(r"[-+]?\d[\d,]*\.?\d*", t) else None)
        if raw is None: return None
        try:
            v = float(raw.replace("$","").replace(",","").strip().rstrip("."))
            return int(round(v)) if abs(v-round(v)) < 1e-6 else round(v, 4)
        except Exception: return None

    kl0, t10 = eval_val()
    print(f"\n  [v30 SUPER-3PLANE 0-TRAIN] {label} ({t_bpw:.4f} BPW): Val KL={kl0:.4f} | Top1={t10:.1f}%", flush=True)
    t_h = time.time(); tok.padding_side = "left"
    he_p = [tok.apply_chat_template([{"role":"system","content":"You are a helpful Python coding assistant. Provide the complete Python function inside a ```python code block."}, {"role":"user","content":f"Complete the following Python function:\n\n```python\n{it['prompt']}\n```"}], tokenize=False, add_generation_prompt=True) for it in he_items]
    he_ok = 0
    for i in range(0, 30, 15):
        enc = tok(he_p[i:i+15], return_tensors="pt", padding=True).to(dev)
        out = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        for j, dec in enumerate(tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            if check_he(he_items[i+j]["prompt"], dec, he_items[i+j]["test"], he_items[i+j]["entry_point"]): he_ok += 1
    gsm_p = [tok.apply_chat_template([{"role":"system","content":"Solve the math problem step by step and end your answer with `#### <final number>`."}, {"role":"user","content":it["question"]}], tokenize=False, add_generation_prompt=True) for it in gsm_items]
    gsm_g = [ext_num(it["answer"]) for it in gsm_items]
    gsm_ok = 0
    for i in range(0, 30, 15):
        enc = tok(gsm_p[i:i+15], return_tensors="pt", padding=True).to(dev)
        out = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        for j, dec in enumerate(tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            pr = ext_num(dec)
            if pr is not None and gsm_g[i+j] is not None and abs(pr - gsm_g[i+j]) < 1e-3: gsm_ok += 1
    print(f"    -> [LIVE HUMAN | {label}] HumanEval: {he_ok}/30 ({he_ok/30*100:.1f}%) | GSM8K: {gsm_ok}/30 ({gsm_ok/30*100:.1f}%) | ({time.time()-t_h:.1f}s)", flush=True)
    return {"label": label, "bpw": t_bpw, "kl": kl0, "top1": t10, "he": he_ok, "gsm": gsm_ok, "sec": time.time()-t0_all}


@app.local_entrypoint()
def main():
    h1 = run_v30_super_3plane.spawn("super_2495_pca48")
    h2 = run_v30_super_3plane.spawn("super_2485_pca32")
    res = [h1.get(), h2.get()]
    print("\n" + "="*114)
    print("QuinaryLUT v30 `SUPER-3PLANE-2.49b` (0-TRAIN!) FINAL 36L LIVE SCOREBOARD (BF16 Ref: HE=28/30 [93.3%] | GSM8K=23/30 [76.7%])")
    print("  [REF v24-GOLD 2.5007b 0-TRAIN] KL=0.4374 Top1= 78.5% HE=24/30 GSM8K=22/30 ( 90.2% BF16)")
    print("="*114)
    for r in res:
        pct = (r["he"] + r["gsm"]) / 51.0 * 100.0
        print(f"  {r['label']:32s} | {r['bpw']:.4f}b | 0-TRAIN: KL={r['kl']:.4f} Top1={r['top1']:5.1f}% HE={r['he']:2d}/30 GSM8K={r['gsm']:2d}/30 ({pct:5.1f}% BF16) | {r['sec']:.0f}s")
