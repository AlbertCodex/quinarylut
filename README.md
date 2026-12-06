<div align="center">

# QuinaryLUT `v16 Stable` *(12 GB Class)* & `v15.1-HYPER` *(8 GB Class)*

**57B `Qwen/Qwen4-35B-A3B` · `Split-K Zero-Dep` V4-Trellis CUDA (`3.60×` Faster MoE) · `0-ULP` Exact `EAGLE-3` (`330.2 tok/s` L40S / `150.3 tok/s` L4) · `14.2×` `0-MULT` 128K KV CUDA Kernel · Zero-Copy `mmap` PLE**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_%7C_SM_9.0_Split--K-76B900.svg?logo=nvidia&logoColor=white)](quinarylut/kernels/csrc/qlut_v151_hyper.cu)
[![HF v16 Stable](https://img.shields.io/badge/🤗_v16_Stable_(12_GB)-Qwen4--35B_(10.55_GiB)-10B981.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v16)
[![HF v15.1-HYPER](https://img.shields.io/badge/🤗_v15.1--HYPER_(8_GB)-Qwen4--35B_(7.38_GiB)-2563EB.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)
[![HF Qwen3.8-27B](https://img.shields.io/badge/🤗_Dense-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![MoE Kernel](https://img.shields.io/badge/MoE_gate__up-3.60×_Faster_(0.556_ms_L40S)-0EA5E9.svg)](#split-k-zero-dep-v4-trellis-moe-cuda-kernel-architecture)
[![128K KV Kernel](https://img.shields.io/badge/128K_ROME--ADC_KV-14.2×_Smaller_%7C_1.77×_Faster-7C3AED.svg)](#zero-multiply-o1-random-access-128k-kv-cache-cuda-kernel)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*A from-scratch sub-2.5-bit trellis quantization architecture, zero-Python CUDA-Graph runtime, and OpenAI-compatible serving stack with **two distinct GPU weight classes** for **57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16)**:*

- **12 GB Consumer GPU Class — [`QuinaryLUT v16 Stable`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v16) (`10.55 GiB`, `2.27 BPW` MoE, 100% Pure `0-TRAIN`):** Direct production successor to `v14.6`. Fits all **256 routed experts + Native `2-BPW` V4-Trellis MTP + `EAGLE-3`** on **12 GB GPUs** (`11.17 GiB` @ 64K / `11.53 GiB` @ 131K, **0% CPU expert offload**, `3.9s` cold `.qlut15` load), delivering **`330.2 tok/s` (`peak 341.4`, `0-ULP` exact)** on L40S and **`150.3 tok/s`** on L4. *(Full human evaluation suite on the [HuggingFace Model Card](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v16): `54/54` across 6 suites + `2/4` LiveCodeBench-Hard.)*
- **8 GB Consumer GPU Class — [`QuinaryLUT v15.1-HYPER`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15) (`7.38 GiB`, `1.39 BPW` MoE):** Dedicated ultra-light tier for **8 GB GPUs** (RTX 4060 / 5060 8 GB, `7.55 GiB` @ 4K / `7.94 GiB` @ 64K, **0% CPU expert offload**). Shares the exact `.qlut15` format and automatically inherits the `v16 Split-K Zero-Dep` CUDA speedup with zero re-quantization.

</div>

> **GPU Tier Selection (Separate Weight Classes):**
> - **12 GB+ GPUs (`RTX 3060 12 GB` / `RTX 4070` / `RTX 4090` / `L4` / `L40S`):** Choose **`QuinaryLUT v16 Stable`** ([`Qwen4-35B-A3B-QuinaryLUT-v16`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v16)) — `10.55 GiB`, pure `0-TRAIN`, production flagship replacing `v14.6`.
> - **8 GB GPUs (`RTX 4060 8 GB` / `RTX 5060 8 GB`):** Choose **`QuinaryLUT v15.1-HYPER`** ([`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)) — `7.38 GiB`, dedicated 8 GB tier.
> - **Foundation & Attribution:** QuinaryLUT is an independent open-source quantization architecture & CUDA runtime inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**.

<p align="center">
  <img src="assets/quinarylut_v16_stable_57b.png" alt="QuinaryLUT v16 Stable 57B Benchmarks and Split-K Zero-Dep CUDA Speedup" width="100%"/>
</p>

---

## Hardware Weight-Class Matrix (`Qwen/Qwen4-35B-A3B`, 57B MoE)

| Architectural Spec | Native `BF16` | **`QuinaryLUT v16 Stable` (12 GB Tier)** | **`QuinaryLUT v15.1-HYPER` (8 GB Tier)** |
| :--- | :---: | :---: | :---: |
| **Target Consumer GPU** | `2× H100 80 GB` | **12–24 GB** *(RTX 3060 12 GB / 4070 / 4090 / L4)* | **8 GB** *(RTX 4060 8 GB / RTX 5060 8 GB)* |
| **Role & Lineage** | Reference | **Production Flagship** *(replaces `v14.6`)* | **Ultra-Light 8 GB Research Tier** |
| **Calibration / Training** | — | **100% Pure `0-TRAIN`** *(Closed-Form PTQ)* | 1-Epoch L2-Anchored KL Distillation |
| **Routed MoE Format (`32.21B`)** | `BF16` (`64.4 GiB`) | **`2.2718 BPW` `V4-Trellis` (`8.52 GiB`)** | **`1.39 BPW` `V4-Trellis` + KL-Cascade (`5.21 GiB`)** |
| **Single-Arena `.qlut15` Size** | `105.80 GiB` | **`10.545 GiB`** *(`10.0×` compression, `3.9s` L40S load)* | **`7.38 GiB`** *(`14.3×` compression, `6.8s` load)* |
| **Active VRAM (`4K` / `64K` / `131K`)** | `105.80 GiB` | **`11.17 GiB` *(64K L4)* / `11.53 GiB` *(131K L40S)*** | **`7.55 GiB` *(4K)* / `7.94 GiB` *(64K)* / `8.37 GiB` *(131K)*** |
| **Host CPU RAM (`ple_mode="mmap"`)** | `~110 GiB` | **`0.00 GiB` resident** *(NVMe page cache)* | **`0.00 GiB` resident** *(16 GB RAM PCs)* |
| **CUDA MoE Kernel** | cuBLAS | **`Split-K Zero-Dep V4-Trellis` (`0-ULP` Exact)** | **`Split-K Zero-Dep V4-Trellis` (`0-ULP` Exact)** |
| **Speculative Decode (`5.43 MiB` `EAGLE-3`)** | — | **`330.2 tok/s` L40S \| `150.3 tok/s` L4** *(`0-ULP`)* | `303.8+ tok/s` L40S \| `151.6 tok/s` L4 *(`0-ULP`)* |
| **HuggingFace Weights & Human Evals** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | **[`Qwen4-35B-A3B-QuinaryLUT-v16`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v16)** | [`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15) |

---

## `Split-K Zero-Dep` V4-Trellis MoE CUDA Kernel Architecture

Microsecond CUDA profiling ([`profile_v24_omega_l40s.py`](quinarylut/experiments/profile_v24_omega_l40s.py)) identified two hardware stalls in legacy [`qlut_v151_hyper.cu`](quinarylut/kernels/csrc/qlut_v151_hyper.cu):

1. **SM Warp Starvation (`3.7%` Occupancy on `MoE gate_up`):** `128` CTAs × `2` warps = `256` warps across `142` L40S SMs (`1.8` warps/SM), serializing all `num_blk = 8` K-blocks inside one warp (`2.001 ms` vs `0.21 ms` HBM roofline).
2. **False Intra-Group Serial Trellis Dependencies:** Because the trellis state register is **8 bits**, for every rate `RQ >= 4` (`2 * RQ >= 8`, covering `RQ = 4, 5, 6, 8`), the state after two symbols depends **exclusively on the last 2 symbols**, never on `st`.

### Kernel Redesign (`qlut_v151_hyper.cu`, `v31` ABI — 100% Compatible with All `.qlut15` Checkpoints)
- **Compile-Time Zero-Dependency Unrolled Decoders (`decode_v4_stage_lds_const<RQ=4,5,6,8>`):** Removes 100% of dynamic bit-offset branches, variable shifts, and intra-group serial state chains — all 4 `s_cb` LDS lookups execute in parallel.
- **Full-Occupancy `Split-K` (`gridDim.z = num_blk`: `8×` CTAs on `gate_up`, `2×` on `down`):** Raises occupancy from `1.8 -> 14.4–40` warps/SM with **zero extra kernel launches** and **zero atomics**, fusing exact ascending-order FP32 Split-K reduction directly into `hyper_swiglu_fwht256_i8_splitk_kernel` and `hyper_reduce_topk_splitk_kernel` -> **`100.000% 0-ULP` bit-exact** between `B=1` and `B=2..16`.

### Real NVIDIA L40S & L4 Kernel Micro-Benchmarks (`v16 Stable`, `10.55 GiB`)

| Measured CUDA Kernel / Full-Graph Metric | Pre-Split-K Legacy CUDA | **`v16 Split-K Zero-Dep CUDA`** | Speedup |
| :--- | :---: | :---: | :---: |
| **`MoE gate_up` (`B=1`, all 40 layers, L40S)** | `2.001 ms` (`50.0 µs/L`) | **`0.556 ms` (`13.9 µs/L`)** | **`3.60×` faster** |
| **`MoE gate_up` (`B=4` Verify, all 40 layers, L40S)** | `2.436 ms` (`60.9 µs/L`) | **`0.716 ms` (`17.9 µs/L`)** | **`3.40×` faster** |
| **`MoE down` (`B=1` / `B=4` Verify, all 40 layers, L40S)** | `0.607 ms` / `0.766 ms` | **`0.385 ms` / `0.506 ms`** | **`1.57×` / `1.51×`** |
| **Full 57B CUDA Graph (`B=1`, L40S)** | `7.437 ms` | **`5.794 ms`** *(`-1.643 ms`)* | **`+28.4%`** |
| **Full 57B Verify CUDA Graph (`B=4`, L40S)** | `8.799 ms` | **`6.803 ms`** *(`-1.996 ms`)* | **`+29.3%`** |
| **Fixed Launch / Compute Floor `t_fixed` (`B=1` / `EAGLE3_dk3`)** | `4.31 ms` / `4.65 ms` | **`2.70 ms` / `3.33 ms`** | **`-37.4%` / `-28.4%`** |
| **Live L40S `EAGLE3_dk3_PLD` (`0-ULP exact=True`)** | `262.3 tok/s` *(peak `275.1`)* | **`330.2 tok/s`** *(peak `341.4`)* | **`+25.9%`** |
| **Live L40S `EAGLE3_dk5_PLD` (`0-ULP exact=True`)** | `231.1 tok/s` | **`307.0 tok/s`** *(peak `318.6`)* | **`+32.8%`** |
| **Live L40S `Top-6 Turbo` (`dk3` / `dk5` peak)** | `280.9 tok/s` *(peak `297.6`)* | **`335.4 tok/s`** *(peak `366.2`)* | **`+19.4%`** |
| **Live L4 `EAGLE3_dk3_PLD` (`0-ULP exact=True`, `11.17 GiB` @ 64K)** | `137.2 tok/s` | **`150.3 tok/s`** *(peak `154.0`)* | **`+9.5%`** |

### Exact 2-Point Hardware-Calibrated Roofline (`T(BW) = t_0 + B_eff / BW`)

Calibrated directly from measured **NVIDIA L4 (`300 GB/s`)** and **NVIDIA L40S (`864 GB/s`)** step latencies via [`scripts/compute_roofline_tps.py`](scripts/compute_roofline_tps.py) (`EAGLE3_dk3_PLD`: `B_eff = 4,821 MB/step`, `t_0 = 3.33 ms`, `acc = 2.94`; `B=1`: `B_eff = 3,052 MB/step`, `t_0 = 2.70 ms`):

| Target GPU (`VRAM Class`) | Memory BW | `B=1` Graph (`0-ULP`) | **`EAGLE3_dk3_PLD` (`0-ULP` Exact)** | `Top-6` Turbo | Source |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA L4** (`12 GB class`) | `300 GB/s` | **`77.7 tok/s`** | **`150.3 tok/s`** *(peak `154.0`)* | **`155.8 tok/s`** *(peak `167.6`)* | **Measured** |
| **RTX 3060 12 GB** *(fits on-GPU!)* | `360 GB/s` | `89.5 tok/s` | **`175.8 tok/s`** | `183.4 tok/s` | 2-Pt Roofline |
| **RTX 4070 / 4070S 12 GB** *(fits on-GPU!)* | `504 GB/s` | `114.2 tok/s` | **`228.0 tok/s`** | `235.6 tok/s` | 2-Pt Roofline |
| **RTX 4070 Ti Super 16 GB** | `672 GB/s` | `138.1 tok/s` | **`279.9 tok/s`** | `286.8 tok/s` | 2-Pt Roofline |
| **NVIDIA L40S** (`48 GB`) | `864 GB/s` | **`160.6 tok/s`** | **`330.2 tok/s`** *(peak `341.4`)* | **`335.4 tok/s`** *(peak `366.2`)* | **Measured** |
| **RTX 4090 24 GB** | `1,008 GB/s` | `174.7 tok/s` | **`362.4 tok/s`** | `366.2 tok/s` | 2-Pt Roofline |
| **RTX 5090 32 GB** *(Ada `t_0`)* | `1,792 GB/s` | `227.2 tok/s` | **`488.3 tok/s`** | `483.3 tok/s` | 2-Pt Roofline |
| **NVIDIA H200 141 GB** *(Ada `t_0`)* | `4,800 GB/s` | `300.0 tok/s` | **`678.3 tok/s`** | `665.2 tok/s` | 2-Pt Roofline |

- **`v16`-Native `5.43 MiB` `EAGLE-3` Rollout Adapter ([`train_eagle3_v24_omega_l40s.py`](quinarylut/pipeline/train_eagle3_v24_omega_l40s.py)):** Held-out coding acceptance improved from `2.68 / 2.76` (native MTP `dk3/5`) to **`3.33 / 4.21 tok/step`** (`j0=95.2%, j1=84.1%, j2=54.0%`); held-out math improved from `2.51 / 2.65` to **`2.98 / 3.81 tok/step`**.
- **Closed-Form `0-TRAIN` Quantizer (`quantize_qwen4_35b_v24_omega.py`):** `SC-TP v3` (`3,490/10,240` experts), `RGQ` (`36/40` layers), `Qin-Heal` (`38/40` layers), `Attn-Heal` (`39/40` layers), and `M15 tau* = 1.07` (`L39 cos = 0.8979`).

---

## Zero-Multiply `O(1)` Random-Access 128K KV-Cache CUDA Kernel & 3B Frontiers

<p align="center">
  <img src="assets/quinarylut_v16_research_frontiers.png" alt="3B Extreme-Bitrate Frontier and L4 CUDA v28.3 ROME-ADC 128K Zero-Multiply KV Kernel" width="100%"/>
</p>

### 1. Real Silicon CUDA Kernel: `v28.3 SMEM-CBV GQA-4×2 ROME-ADC-FlashDecode-128K`

Compiled and CUDA-Graphed on **72W NVIDIA L4** ([`bench_v28_rome_adc_flashdecode_128k_l4.py`](quinarylut/experiments/bench_v28_rome_adc_flashdecode_128k_l4.py)): executes **100% Zero-Multiply `QK^T`** (`0-MULT`, `0-TRELLIS`, `0-BEAM`, `O(1)` random-access) + 2-FMA analytical `ROME` (eliminating `66.4%` Pre-RoPE `K` energy at 0 bytes) + **100% Dense `AV` over ALL 131,072 tokens** (`42.5 KB` SMEM -> `2 CTAs/SM`, `0` atomics, `max_rel_err = 7.58e-06` vs FP32):

| Context (`10L` 57B Attention, Cold HBM on L4) | PyTorch FP16 SDPA | **`v28.3 ROME-ADC (100% Dense)`** | Speedup | VRAM Compression | Exactness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`32K` (`32,768` tokens)** | `1.552 ms` (`320.0 MB`) | **`0.999 ms` (`22.5 MB`)** | **`1.55×` faster** | **`14.2×` smaller** | `7.58e-06` |
| **`128K` (`131,072` tokens)** | `5.450 ms` (`1,280.0 MB`) | **`3.074 ms` (`90.0 MB`)** | **`1.77×` faster** | **`14.2×` smaller** | `7.58e-06` |

Algorithmic KV Pareto on 36L `Qwen2.5-3B-Instruct` ([`diag_v28_rome_multishell_adc_kv_l4.py`](quinarylut/experiments/diag_v28_rome_multishell_adc_kv_l4.py)): `v28a ROME-MultiShell` hits **`7.5×` (`KL 0.1904, 87.0% Top-1, 5/5 NIAH`)** and `v28b ROME-MultiShell-Q` hits **`11.9×` (`KL 0.6479, 70.9% Top-1, 5/5 NIAH`)** — first-ever zero-multiply, zero-trellis, zero-beam `11.9×` KV with `5/5` NIAH.

### 2. Extreme-Bitrate Architectural Laws (`Qwen2.5-3B-Instruct`, `1.50–2.50 BPW`)

| Architecture & Mode | Honest Total BPW | `Wiki KL` / `Top-1` | Live `HumanEval-30` | Live `GSM8K-30` | Live `%` of BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v30 Super-3Plane PCA-48` (`0-TRAIN`)** | **`2.4902b`** | **`0.3870` / `80.1%`** | **`24/30`** | **`22/30`** | **`90.2%`** |
| `v30 Super-3Plane PCA-32` (`0-TRAIN`, rank threshold) | `2.4855b` | `0.4008` / `79.9%` | `22/30` | `18/30` | `78.4%` |
| **`v29 On-Policy Sub-2-Bit` (`DLUT-QAT`)** | **`1.9993b`** | **`0.6058` / `72.3%`** | **`17/30`** | **`14/30`** | **`60.8%`** |
| `v24-GOLD 3-Tier Sub-2-Bit` (`0-TRAIN`) | `1.9939b` | `1.0962` / `66.2%` | `14/30` | `14/30` | `54.9%` |
| `v26 Off-Policy Sub-2-Bit` (`DLUT-QAT`, old) | `1.9939b` | `0.7584` / `69.5%` | `14/30` | `10/30` | `47.1%` |
| **`v29 On-Policy Sub-BitNet` (`<1.58b`, `0-Pretrain`)** | **`1.5446b`** | **`0.8573` / `66.8%`** | **`3/30`** | **`9/30`** | **`23.5%`** |

1. **Residual-Stream Protection (`v27`):** `q_proj`, `o_proj`, and `down_proj` must stay `>= 2.0 BPW` in dense models to preserve autoregressive reasoning.
2. **Intra-Layer 3-Tier Super-Neurons (`v28`):** Protecting top super-neurons inside every layer beats inter-layer Fisher matrix dropping by `2.15×` (`54.9%` vs `25.5%` at `1.99b`).
3. **Hessian Ranks `33..48` Phase Transition (`v30`):** Ranks `33..48` carry `+11.8%` live coding+math for only `0.005 BPW`; pairing `PCA-48` with 3-Plane Residual Trellis sets the `< 2.50 BPW` `0-TRAIN` record (`80.1%` Top-1, `90.2%` BF16).
4. **On-Policy Assistant-Masked Distillation (`v29`):** Generating 100% on-policy teacher completions masked strictly to assistant tokens eliminates off-policy formatting regression and flips `< 2.00 BPW` distillation into a `+5.9%` live gain over `0-TRAIN` (`+13.7%` over off-policy `v26`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph HOST["Zero-VRAM Host Memory (0.00 MiB GPU VRAM)"]
        EMB["Pinned-CPU UVA embed_tokens (0.95 GiB | CUDA-Graph Safe | ~10 us)"]
        PLE["Zero-Copy mmap / INT8 / BF16 20.5B Layer-1 PLE (mmap: 0.00 GiB RAM)"]
    end

    subgraph TRELLIS["Split-K Zero-Dep V4-Trellis MoE Core (3.60x Faster gate_up)"]
        V16["v16 Stable (12 GB Tier): 2.27 BPW 0-TRAIN V4-Trellis (10.55 GiB, 3.9s Arena)"]
        V151["v15.1-HYPER (8 GB Tier): 1.39 BPW KL-Cascade V4-Trellis (7.38 GiB, 6.8s Arena)"]
    end

    subgraph FUSED["Fused W8A16 + Long-Context CUDA Stack"]
        HC["Zero-HBM Fused W8A16 4-Stream Hyper-Connections + 4x4 Per-Channel HC-ANC"]
        DN["30x Fused Gated DeltaNet + Exact 1-Launch Rollback (100% 0-ULP Bit-Exact)"]
        QSA["XNOR-ASDC + GC-FWHT-Q4 Split-KV (128K Ready) | v28.3 14.2x 0-MULT ROME-ADC"]
    end

    subgraph SPEC["100% 0-ULP Bit-Exact Speculative Decoding + OpenAI API"]
        MTP["Native 2-BPW V4-MTP + v16-Native 5.43 MiB EAGLE-3 + Stateful Suffix-PLD"]
        VERIFY["Hybrid W8-Top32K + Q4 lm_head Verify Graph (150.3 L4 / 330.2 L40S / 362 RTX 4090)"]
        API["OpenAI Streaming API: off / low / high / xhigh Thinking + Native XML Tool Calls"]
    end

    EMB --> FUSED
    PLE --> FUSED
    V16 <--> FUSED
    V151 <--> FUSED
    FUSED --> MTP
    MTP --> VERIFY
    VERIFY --> API
```

---

## Quickstart & Consumer PC Guide (`8–12 GB GPU + 16 GB RAM`)

### 1. Local GPU CLI (`run_local.py`)
```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
python -m unittest discover -s tests -v

# 12 GB+ GPUs (RTX 3060 12 GB / RTX 4070 / RTX 4090): QuinaryLUT v16 Stable (10.55 GiB, 0-TRAIN)
python run_local.py \
  --hf-ckpt-repo albert1041/Qwen4-35B-A3B-QuinaryLUT-v16 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --ple-mode mmap \
  --max-seq 65536 \
  --mode eagle3 --draft-k 3

# 8 GB GPUs (RTX 4060 8 GB / RTX 5060 8 GB): QuinaryLUT v15.1-HYPER (7.38 GiB)
python run_local.py \
  --hf-ckpt-repo albert1041/Qwen4-35B-A3B-QuinaryLUT-v15 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --ple-mode mmap \
  --max-seq 16384 \
  --mode eagle3 --draft-k 3
```

### 2. Serverless OpenAI-Compatible API on Modal L4 (`OpenCode` Ready)
[`quinarylut/serve/modal_l4_openai.py`](quinarylut/serve/modal_l4_openai.py) deploys `QuinaryLUT v16 Stable` on an auto-sleeping NVIDIA L4 (`scaledown_window=300` -> `$0` when idle) with SSE streaming, all 4 native Qwen4 thinking modes (`off`, `low`, `high`, `xhigh`), native XML `<tool_call>` parsing, and automatic prefix KV reuse:

```bash
modal secret create quinarylut-serve-secret QUINARYLUT_API_KEY="sk-your-secret-key"
modal deploy quinarylut/serve/modal_l4_openai.py
```

### 3. Low-RAM Consumer PC Matrix (SSD-Backed Layer-1 PLE)

| Consumer Hardware Target | Engine Flag (`ple_mode`) | Active VRAM (`v16 Stable` / `v15.1-HYPER`) | Required CPU RAM | PLE Fidelity |
| :--- | :---: | :---: | :---: | :--- |
| **12 GB GPU + 16 GB RAM + NVMe SSD** *(RTX 3060 / 4070)* | `mmap` *(Recommended)* | **`11.17 GiB`** (`v16 Stable` @ 64K) | **`~1.5–2.5 GiB`** | **Exact BF16** (`0.00 GiB` resident PLE) |
| **8 GB GPU + 16 GB RAM + NVMe SSD** *(RTX 4060 / 5060)* | `mmap` *(Recommended)* | **`7.55–7.94 GiB`** (`v15.1-HYPER`) | **`~1.5–2.5 GiB`** | **Exact BF16** (`0.00 GiB` resident PLE) |
| **12–24 GB GPU + 32 GB RAM** | `int8` | `11.17 GiB` / `7.94 GiB` | `~21 GiB` | Zero disk I/O during generation |
| **12–24 GB GPU + 64+ GB RAM** | `bf16` | `11.17 GiB` / `7.94 GiB` | `~40 GiB` | Exact BF16 resident in RAM |

---

## Dense 27B Track: `Qwen/Qwen3.8-27B`

| `Qwen/Qwen3.8-27B` Format | Weight Size | Active VRAM | Fits 8 GB GPU? | Live HumanEval / GSM8K | Live MTP Speed (`0-ULP`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16`** | `50.96 GiB` | `50.96 GiB` | No | Reference | — |
| **`QuinaryLUT v14.2` (`0-train` Fisher RWF)** | **`5.42 GiB`** | **`6.48 GiB`** | **Yes (77K KV)** | **`30/30` \| `29/30`** | **`71.1 tok/s`** *(L4)* |
| **`QuinaryLUT v13 + KL`** ([HF Weights](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)) | `6.12 GiB` | `7.55 GiB` | **Yes** | **`30/30` \| `29/30`** | **`176.1 tok/s`** *(L40S)* \| **`63.2`** *(L4)* |

---

## Release History (`v11` → `v16 Stable`)

- **`v16.0-stable`** *(Production 12 GB Flagship — replaces `v14.6`)* — Pure `0-TRAIN` `10.55 GiB` (`2.27 BPW` MoE, `SC-TP v3 + RGQ + Qin-Heal + Attn-Heal + M15`), **`Split-K Zero-Dep V4-Trellis` CUDA (`3.60×` faster `MoE gate_up`, `330.2 tok/s` L40S / `150.3 tok/s` L4, `0-ULP` exact)**, `v16`-native `5.43 MiB` `EAGLE-3`, compiled **`14.2×` `0-MULT` `v28.3 ROME-ADC` 128K KV CUDA kernel**, 3B extreme-bitrate laws (`v30 PCA-48` & `v29 On-Policy DLUT-QAT`), and Modal L4 OpenAI streaming server with all Qwen4 thinking modes & tool calling.
- **[`v15.1-hyper`](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.1-hyper)** *(8 GB GPU Track)* — `7.38 GiB` (`1.39 BPW` MoE), `1-Cycle Direct-LDS V4-Trellis`, Soft KL-Cascade, Bilateral `Q_out`, `XNOR-ASDC` 128K, `.safetensors` mirror & `22.98 GiB` `llama.cpp` `Q2_K` GGUF.
- **[`v14.6`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.6)** *(Previous 12 GB Stable)* — 5-step `EAGLE-3` MTP adapter, `GC-FWHT-Q4` KV + exact `V-skip`, `Suffix-PLD`, and zero-copy `ple_mode="mmap"`.
- **[`v13.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v13.0) / `v14.2`** — Dense 27B `Qwen3.8-27B` in `5.42–6.12 GiB` (`30/30` HE, `29/30` GSM8K, `176.1 tok/s` L40S).
- **[`v11.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v11.0)** — Zero-Huffman `98.1%` HBM SOL `INT2/INT3` kernels, `256K` ShadowKV, and lossless SpecTree foundation.

---

## Acknowledgements & License

- Inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)** for extreme sub-2-bit compression, Hadamard preconditioning, and GPU kernel design.
- Licensed under the [Apache License 2.0](LICENSE).
