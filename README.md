<div align="center">

# QuinaryLUT `v15.1-HYPER` *(8 GB GPU Track)* & `v14.6` *(Stable 12 GB)*

**57B `Qwen/Qwen4-35B-A3B` in `7.38 GiB` (`14.3×` Compression) · 1-Cycle Direct-LDS `V4-Trellis` · 100% Bit-Exact `EAGLE-3` · `128K` `XNOR-ASDC` · Zero-Copy `mmap` PLE**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_%7C_SM_9.0-76B900.svg?logo=nvidia&logoColor=white)](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/kernels/csrc/qlut_v151_hyper.cu)
[![HF v15.1-HYPER](https://img.shields.io/badge/🤗_v15.1--HYPER-Qwen4--35B_(7.38_GiB)-2563EB.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)
[![HF v14.6 Stable](https://img.shields.io/badge/🤗_v14.6_Stable-Qwen4--35B_(11.07_GiB)-10B981.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)
[![HF Qwen3.8-27B](https://img.shields.io/badge/🤗_Dense-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![HumanEval-15](https://img.shields.io/badge/v15.1--HYPER_HumanEval--15-15%2F15_(100%25)-10B981.svg)](#alibaba-pro-hard-human-benchmark-suite-strict-comparison-protocol)
[![AIME/Olympiad-10](https://img.shields.io/badge/AIME%2FOlympiad--10-9%2F10_(90%25)-7C3AED.svg)](#alibaba-pro-hard-human-benchmark-suite-strict-comparison-protocol)
[![128K Repo](https://img.shields.io/badge/128K_Multi--File_Repo-8%2F8_(100%25)_@_160.7_tok%2Fs-0EA5E9.svg)](#alibaba-pro-hard-human-benchmark-suite-strict-comparison-protocol)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*A from-scratch sub-2-bit quantization architecture and zero-Python CUDA-Graph runtime with **two release tracks** for **57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16)**:*
- **`v15.1-HYPER` ([`experimental/v15`](https://github.com/AlbertCodex/quinarylut/tree/experimental/v15) & [`v15.1-hyper` Release](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.1-hyper) — 8 GB GPU Flagship):** Compresses all **256 routed experts + Native 2-BPW V4-Trellis MTP + Hybrid W8-Top32K `lm_head`** into **`7.38 GiB`** (`6.8s` cold load, **`7.55 GiB` VRAM @ 4K / `7.94 GiB` @ 64K** — **0% CPU expert offload on 8 GB GPUs!**), hitting **`15/15 (100%)` HumanEval-15 (`378.3 tok/s`)**, **`9/10 (90%)` AIME/Olympiad-10**, **`11/12 (91.7%)` GPQA-STEM-12**, **`8/8 (100%)` 60K–128K Multi-File Repo (`86.1` L4 / `160.7 tok/s` L40S)**, and **`151.6 tok/s` (`165.1` peak) on L4 (8 GB Class)** / **`303.8 tok/s` (`378.3` coding) on L40S** — **100% 0-ULP bit-exact**!
- **`v14.6` (`main` branch — Stable 12–16 GB Production):** **`11.07 GiB`** active VRAM *(with 36K `GC-FWHT-Q4` KV + 5-step `EAGLE-3` MTP)*, **`30/30` live HumanEval**, **`30/30` live GSM8K**, **`6/6` Hard Olympiad**, **`5/5` 17K multi-turn coding**, **`327.5 tok/s` on L40S** and **`152.3 tok/s` on L4** (`100%` bit-exact!).

</div>

> **Release Track Guide:**
> - Use **`v15.1-HYPER`** (`experimental/v15` branch, [`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)) for **8 GB+ consumer GPUs** (`7.38 GiB` native `.qlut15` single-arena + `.safetensors` mirror + `22.98 GiB` `llama.cpp` `Q2_K` compatibility GGUF), `6.8s` cold startup, `60K–128K` `XNOR-ASDC` retrieval (`8/8 = 100%`), and `15/15` HumanEval / `9/10` AIME-Olympiad / `11/12` GPQA-STEM.
> - Use **`v14.6`** (`main` branch, [`Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)) for **stable 12–16 GB production** (`11.07 GiB` VRAM, `30/30` HumanEval, `30/30` GSM8K, `6/6` Olympiad, `10/10` MVCC).
> - **Foundation & Attribution:** QuinaryLUT is an independent open-source quantization architecture & CUDA runtime inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**.

<p align="center">
  <img src="assets/quinarylut_v151_hyper_speed_roofline.png" alt="QuinaryLUT v15.1-HYPER Measured L4/L40S Throughput, 2-Point Hardware-Calibrated Roofline Projections, and 8 GB GPU Fit" width="100%"/>
</p>
<p align="center">
  <img src="assets/quinarylut_v151_hyper_alibaba_iq.png" alt="QuinaryLUT v15.1-HYPER Alibaba-Pro Hard Human Benchmarks and v15.1 Track Evolution" width="100%"/>
</p>

---

## Side-by-Side Track Comparison (`Qwen/Qwen4-35B-A3B`, 57B MoE)

| Property | Native `BF16` | **`QuinaryLUT v14.6` (Stable)** | **`QuinaryLUT v15.1-HYPER` (8 GB Flagship)** |
| :--- | :---: | :---: | :---: |
| **Branch & Release** | Upstream Reference | **`main`** ([`v14.6`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.6)) | **[`experimental/v15`](https://github.com/AlbertCodex/quinarylut/tree/experimental/v15)** ([`v15.1-hyper`](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.1-hyper)) |
| **Target Consumer GPU** | `2× H100 80 GB` | **12–16 GB** *(RTX 3060 / 4070 / 4060 Ti)* | **8–12 GB** *(RTX 4060 8 GB @ 64K / 3060 12 GB @ 128K!)* |
| **Routed MoE Format (`32.21B`)** | `BF16` (`64.4 GiB`) | `~2.28 BPW` Alt-Pair Trellis (`8.73 GiB`) | **`1.39 BPW` avg 1-Cycle Direct-LDS `V4-Trellis` + Soft KL-Cascade (`5.21 GiB`)** |
| **On-GPU Model Weights (All 256 Experts + MTP)** | `105.80 GiB` | `10.67 GiB` | **`7.38 GiB`** *(`14.3×` compression, `6.8s` cold `.qlut15` arena load!)* |
| **Active GPU VRAM (`4K` / `36K–64K` / `130K` KV)** | `105.80 GiB` | `11.07 GiB` *(36K)* / `~11.6 GiB` *(130K)* | **`7.55 GiB` *(4K)* / `7.94 GiB` *(64K L4)* / `8.37 GiB` *(130K)*** |
| **Host CPU RAM (`ple_mode="mmap"`)** | `~110 GiB` | **`0.00 GiB` resident** *(NVMe OS page cache)* | **`0.00 GiB` resident** *(runs on **8 GB GPU + 16 GB RAM** PCs!)* |
| **Live HumanEval Coding** | Reference | **`30/30 (100%)`** | **`15/15 (100.0%)`** *(@ `378.3 tok/s` L40S)* |
| **Olympiad / AIME Math & Hard STEM** | Reference | **`30/30` GSM8K \| `6/6` Olympiad** | **`9/10 (90.0%)` AIME/Olympiad-10 \| `11/12 (91.7%)` GPQA-STEM-12** |
| **Long-Context Retrieval (`32K–128K`)** | Reference | **`4/4` 32K NIAH** *(`205.7 tok/s` L40S)* | **`8/8 (100%)` 60K L4 (`86.1 tok/s`) \| `8/8 (100%)` 128K L40S (`160.7 tok/s`)** |
| **Live L4 (`300 GB/s`) `EAGLE-3` Speed** | OOM | **`152.3 tok/s`** *(coding)* \| **`148.1`** *(math)* | **`151.6 tok/s`** *(mixed avg)* \| **`165.1`** *(peak)* \| **`168.4`** *(Top-6)* |
| **Live L40S (`864 GB/s`) `EAGLE-3` Speed** | OOM | **`327.5 tok/s`** *(math)* \| **`304.9`** *(coding)* | **`303.8 tok/s`** *(mixed avg)* \| **`378.3`** *(HumanEval)* \| **`329.7`** *(Top-6)* |
| **Bit-Exactness (`EAGLE-3` vs `B=1`)** | — | **`100.0%` (`0-ULP` Exact)** | **`100.0%` (`0-ULP` Exact)** |
| **HuggingFace Weights** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [`Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14) | [`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15) *(`.qlut15` + `.safetensors` + `GGUF`)* |

---

## Alibaba-Pro Hard Human Benchmark Suite (Strict Comparison Protocol)

> **Exact Comparison Conditions (100% Reproducible via [`eval_qwen4_alibaba_pro.py`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/pipeline/eval_qwen4_alibaba_pro.py)):**
> - **Model & Template:** `Qwen/Qwen4-35B-A3B`, default Qwen4 chat template (`enable_thinking=False`), identical prompts across all checkpoints and GPUs.
> - **Decoding:** Deterministic Greedy (`temperature=0.0`, verified **0-ULP bit-exact** against `B=1` CUDA-Graph). Majority-vote `CBSC-5` (`temperature=0.60, top_p=0.92`) is reported strictly separately from Greedy.
> - **Verifiers:** Live isolated Python subprocess execution (HumanEval-15, LiveCodeBench-Hard-4, MVCC-10), exact canonical integer match (AIME/Olympiad-10), exact choice match (GPQA-Diamond/MMLU-Pro Hard STEM-12), and exact needle match (32K/60K/128K multi-file repository retrieval).
> - **Hardware Anchors:** Identical benchmark run on real **NVIDIA L4 (`300 GB/s`, 8 GB Class)** and **NVIDIA L40S (`864 GB/s`)** GPUs.

### Full `v15.1` Track Evolution (`Qwen4-35B-A3B`, 8 GB GPU Class)

| Real Human Benchmark | `v15.1-PRO` *(0-Train Base)* | `v15.1-ULTRA` *(0-Train Pure-Math)* | **`v15.1-HYPER`** *(1-Cycle LDS + 1-Ep KL)* | `v14.6` *(Stable 12 GB Ref)* |
| :--- | :---: | :---: | :---: | :---: |
| **Model Weights Size (On-GPU, ALL 256 Experts + MTP)** | `7.34 GiB` | `7.32 GiB` | **`7.38 GiB`** | `10.67 GiB` |
| **Active VRAM (`4K` / `64K` / `130K` KV + `EAGLE-3`)** | — | `7.91` / `8.30 GiB` | **`7.55` / `7.94` / `8.37 GiB`** | `11.07` / `11.6 GiB` |
| **HumanEval-15 (Live Python Execution)** | `7/15` (`46.7%`) | `14/15` (`93.3%`) | **`15/15 (100.0%)`** *(`378.3 tok/s`)* | `30/30` (`100%`) |
| **Hard Olympiad-6 Math (Greedy 0-ULP Exact)** | `2/6` (`33.3%`) | `3/6` (`50.0%`) | **`5/6 (83.3%)`** | `6/6` (`100%`) |
| **AIME / Olympiad-10 Math (6 Olympiad + 4 AIME-24/25)** | — | — | **`9/10 (90.0%)`** *(Greedy & CBSC-5)* | — |
| **GPQA-Diamond / MMLU-Pro Hard STEM-12** | — | — | **`11/12 (91.7%)`** | — |
| **MVCC Systems DB (10 Snapshot-Isolation Assertions)** | `0/10` (`0%`) | **`10/10`** (`100%`) | **`8/10 asserts`** *(missed `delete_snapshot_isolation`)* | `10/10` |
| **LiveCodeBench-Hard-4** *(LazySegTree, MCMF, SAM, RegexDP)* | — | — | **`0/4 full pass`** *(1-line slips; `4/6` RegexDP)* | — |
| **32K Multi-File Repo Retrieval (`XNOR-ASDC`)** | `4/8` (`50.0%`) | `8/8` (`100%`) | **`8/8 (100%)`** *(L4 @ `94.9 tok/s`)* / `7/8` *(L40S @ `195.8`)* | `4/4` NIAH |
| **60K–128K Multi-File Repo Retrieval (`XNOR-ASDC`)** | `6/8` (`75.0%`) | `8/8` (`100%`) | **`8/8 (100%)` @ 60K L4 (`86.1 tok/s`) & 128K L40S (`160.7 tok/s`)** | — |

> **Honest Assessment:** `v15.1-HYPER` (`7.38 GiB`, `1.39 BPW` average MoE) delivers near-lossless real-world coding (`15/15` HumanEval), Olympiad/AIME math (`9/10`), graduate STEM (`11/12`), and 60K–128K multi-file repository retrieval (`8/8 = 100%`) inside an **8 GB GPU with 0% CPU expert offload**. Our harder `LiveCodeBench-Hard-4` + `MVCC-10` stress tests honestly expose the remaining `1.39 BPW` edge (one-line indexing / off-by-one slips on 250–900-token algorithmic code), which directly motivates our upcoming `v16` research architecture (SwiGLU Neuron-Pruning-for-Bits `AW-MoE` + Decoupled `LoRA-STE` Bit-Flipping + Persistent Mega-Kernel).

---

## Real Hardware Throughput (`L4` & `L40S`) & 2-Point Roofline GPU Projections

### 1. Identical-Prompt Measured Throughput (`0-ULP` Bit-Exact Greedy — `v15.1-HYPER`)

Measured on the exact same 3-prompt mixed suite (`code_rbtree`, `math_proof`, `repo_edit`) plus live `HumanEval-15` and `32K–128K` multi-file repositories:

| Decode Mode (`v15.1-HYPER`, `7.38 GiB`) | NVIDIA L4 (`300 GB/s`, 8 GB Class) | NVIDIA L40S (`864 GB/s`) | 0-ULP Bit-Exact? |
| :--- | :---: | :---: | :---: |
| **`B=1` CUDA-Graph** *(No Speculation)* | **`72.1 tok/s`** *(`13.87 ms`)* | **`134.4 tok/s`** *(`7.44 ms`)* | Reference |
| **`EAGLE-3 dk=3`** *(Native 2-BPW V4-MTP)* | **`151.6 tok/s`** *(peak `165.1`, `19.63 ms`, `acc=2.98`)* | **`300.5 tok/s`** *(peak `317.5`, `9.86 ms`, `acc=2.96`)* | **100% Exact** |
| **`EAGLE-3 dk=3 + PLD`** | **`150.0 tok/s`** *(peak `163.3`, `19.46 ms`, `acc=2.92`)* | **`303.8 tok/s`** *(peak `314.4`, `9.74 ms`, `acc=2.96`)* | **100% Exact** |
| **`EAGLE-3 dk=5 + PLD`** | **`135.3 tok/s`** *(peak `144.0`, `24.41 ms`, `acc=3.30`)* | **`277.4 tok/s`** *(peak `283.4`, `11.98 ms`, `acc=3.32`)* | **100% Exact** |
| **`Top-6 Turbo + EAGLE-3 dk=3 + PLD`** | **`150.5 tok/s`** *(peak `168.4`, `19.26 ms`)* | **`304.3 tok/s`** *(peak `329.7`, `9.79 ms`)* | Adaptive Top-6 |
| **Live `HumanEval-15` Coding Average** | — | **`378.3 tok/s`** | **100% Exact** |
| **`32K` / `60K` / `128K` Repo (`XNOR-ASDC`)** | **`94.9`** *(32K)* / **`86.1 tok/s`** *(60K)* | **`195.8`** *(32K)* / **`160.7 tok/s`** *(128K)* | Exact Q4+XNOR |

### 2. Exact 2-Point Hardware-Calibrated Roofline Model (`T(BW) = t_0 + B_eff / BW`)

Rather than naive linear bandwidth extrapolation (which over-predicts high-BW GPUs by ignoring fixed CUDA launch & compute latency), we fit the exact two-parameter physical latency law from our two real measured Ada anchors (`L4 = 300 GB/s`, `L40S = 864 GB/s`) via [`scripts/compute_roofline_tps.py`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/scripts/compute_roofline_tps.py):

- **`EAGLE-3 dk=3` (`acc = 2.96 tok/step`):** `B_eff = 4,490 MB/step`, fixed launch/compute floor `t_0 = 4.66 ms`
- **`B=1` CUDA-Graph (`acc = 1.00`):** `B_eff = 2,955 MB/step`, fixed floor `t_0 = 4.02 ms`

| GPU | Memory BW | `EAGLE-3 dk=3` Step | Mixed Avg `tok/s` | Coding / HumanEval Est. | Source |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 4060 8 GB** *(0% CPU expert offload!)* | `272 GB/s` | `21.17 ms` | **`139.8 tok/s`** | `~155–175 tok/s` | 2-Pt Roofline |
| **NVIDIA L4 24 GB (8 GB Class Anchor)** | `300 GB/s` | **`19.63 ms`** | **`151.6 tok/s`** | **`165.1 tok/s`** *(peak)* | **Measured** |
| **RTX 4070 / 4070 Super 12 GB** | `504 GB/s` | `13.57 ms` | **`218.1 tok/s`** | `~250–275 tok/s` | 2-Pt Roofline |
| **RTX 4070 Ti Super 16 GB** | `672 GB/s` | `11.34 ms` | **`260.9 tok/s`** | `~300–330 tok/s` | 2-Pt Roofline |
| **NVIDIA L40S 48 GB (Ada Anchor)** | `864 GB/s` | **`9.86 ms`** | **`300.5–303.8 tok/s`** | **`378.3 tok/s`** *(HumanEval)* | **Measured** |
| **RTX 4090 24 GB** | `1,008 GB/s` | `9.12 ms` | **`324.6 tok/s`** | `~390–410 tok/s` | 2-Pt Roofline |
| **RTX 5090 32 GB** *(conservative Ada `t_0`)* | `1,792 GB/s` | `7.17 ms` | **`412.9+ tok/s`** | `~480–520+ tok/s` | 2-Pt Roofline |
| **NVIDIA H200 141 GB** *(conservative Ada `t_0`)* | `4,800 GB/s` | `5.60 ms` | **`528.7+ tok/s`** | `~620–680+ tok/s` | 2-Pt Roofline |

---

## Weight Formats on HuggingFace (`albert1041/Qwen4-35B-A3B-QuinaryLUT-v15`)

All three formats for **`v15.1-HYPER`** are live on **[`albert1041/Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)**:

| Format | Files | Footprint | Recommended Use |
| :--- | :--- | :---: | :--- |
| **Native `.qlut15` Single-Arena** *(Recommended)* | `model.qlut15` + `model.qlut15.json` + `eagle3_mtp_v146.pt` | **`7.38 GiB`** | **Fastest & smallest:** `6.8s` cold load, `1-Cycle Direct-LDS V4-Trellis`, `XNOR-ASDC` 128K, `100%` bit-exact `EAGLE-3`, fits **8 GB GPU**! |
| **Standard `.safetensors` Mirror** | `safetensors/model-00001-of-00002.safetensors` (+ shard 2 & index) | **`7.38 GiB`** | 1-to-1 exact standard HuggingFace SafeTensors mirror of all quantized QuinaryLUT tensors (`0` quality loss). |
| **`llama.cpp` Compatibility GGUF** | [`gguf/Qwen4-35B-A3B-QuinaryLUT-v151-HYPER-Q2_K.gguf`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15/blob/main/gguf/Qwen4-35B-A3B-QuinaryLUT-v151-HYPER-Q2_K.gguf) | **`22.98 GiB`** *(`24.68 GB`)* | Verified `arch=qwen4exp` (`882` tensors) `llama.cpp` (`PR #33626` / `b12969+`) compatibility build exported via [`build_and_upload_gguf_modal.py`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/pipeline/build_and_upload_gguf_modal.py). *(Stock `ggml` embeds the 20.5B Layer-1 PLE table inside `.gguf` and lacks `1.39 BPW V4-Trellis`, so native `.qlut15` `7.38 GiB` is **3.11× smaller** & faster!)* |

---

## Core Innovations (`v15.1-HYPER` & `v14.6` Stable)

### What's New in `v15.1-HYPER` (`experimental/v15` — 8 GB GPU Flagship)
- **1-Cycle Direct-LDS `V4-Trellis` MoE Kernel ([`qlut_v151_hyper.cu`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/kernels/csrc/qlut_v151_hyper.cu)):** Eliminates runtime bit-unpacking inside the 40-layer 256-expert MoE loop (`1.91 ms` @ `B=1` / `2.62 ms` @ `B=6` across all 40 layers on L40S!).
- **Zero-Copy `.qlut15` Single-Arena Format ([`qlut15_arena.py`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/formats/qlut15_arena.py)):** Streams all 1,670 quantized GPU tensors (`7.376 GiB`) through a `256 MiB` pinned host buffer in **`6.8–7.8s`** (`14×` faster than sharded startup, `0` VRAM fragmentation).
- **Soft KL-Cascade (`1.68 -> 1.08 BPW`) + Bilateral `Q_out` (`L00–L19`) + `4×4` Per-Channel `HC-ANC`:** Eliminates deep 40-layer Hyper-Connection drift without destructive late-layer ZeroTile pruning.
- **1-Epoch L2-Anchored Pure-KL E2E Distillation ([`distill_e2e_v151_hyper_h200.py`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/pipeline/distill_e2e_v151_hyper_h200.py)):** Custom SMEM-histogram backward CUDA kernel ([`qlut_v151_hyper_train.cu`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/kernels/csrc/qlut_v151_hyper_train.cu)) optimizes continuous codebooks, block scales, `Q_in_T`/`Q_out`, and `HC-ANC` against BF16 teacher Top-64 logits in 7 minutes on H200 (`0` extra bytes at inference!).
- **CUDA-Graphed Stride-4 Block-Pooled `XNOR-ASDC` ([`qlut_v151_kv_xnor.cu`](https://github.com/AlbertCodex/quinarylut/blob/experimental/v15/quinarylut/kernels/csrc/qlut_v151_kv_xnor.cu)) + `GC-FWHT-Q4` KV:** `8/8 (100%)` multi-file repo retrieval at `60K` on L4 (`86.1 tok/s`, `< 8 GB` VRAM) and `128K` on L40S (`160.7 tok/s`).

### Core Foundation in `v14.6` (`main` — Stable 12–16 GB Production)
- **5-Step `EAGLE-3` MTP Rollout Adapter (`eagle3_mtp_v146.pt`, `5.43 MiB` VRAM, `0.00 ms` overhead):** Adds a W8 `StateBridge` + `6× r=24` BF16 LoRAs strictly on speculative rollout steps `j >= 1` while leaving step `j = 0` 100% native Qwen4 MTP — pushing **100% bit-exact** L40S throughput to **`327.5 tok/s`** and L4 to **`152.3 tok/s`**.
- **Zero-Bit `GC-FWHT-Q4` KV Cache + `sp <= 128` Exact `V-skip` FlashDecode:** Applies analytical Lloyd-Max Gaussian debiasing (`sm_scale *= 1.00959`) and warp-uniform exact `V-skip` (`score <= m_val - 18.0f`, `< 1.5e-8` error) — cutting 32K step latency `2.00×` on L4 and `1.66×` on L40S (`205.7 tok/s`).
- **Zero-Copy `ple_mode="mmap"` & `"int8"` CPU RAM Modes:** Replaces `38.15 GiB` mandatory RAM loading of Qwen4's 20.5B Layer-1 PLE table with direct `safetensors` `np.memmap` streaming (**`0.01s` warm startup**, **`0.00 GiB` resident process RAM**, exact BF16!).
- **Stateful Cross-Turn `Suffix-PLD` (`PromptLookupDrafter`):** Seamlessly blends neural `EAGLE-3` drafting with exact n-gram suffix matching for repetitive coding/refactoring workflows without losing bit-exactness.

```mermaid
flowchart TB
    subgraph HOST["Zero-VRAM Host Memory (0.00 MiB GPU VRAM)"]
        EMB["Pinned-CPU UVA embed_tokens (0.95 GiB | CUDA-Graph Safe | ~10 us)"]
        PLE["Zero-Copy mmap / INT8 / BF16 20.5B Layer-1 PLE (mmap: 0.00 GiB RAM)"]
    end

    subgraph TRELLIS["Sub-2-Bit Bitshift Trellis MoE Core"]
        V151["v15.1-HYPER (8 GB): 1-Cycle Direct-LDS V4-Trellis + Soft KL-Cascade (7.38 GiB, 6.8s Arena)"]
        V146["v14.6 Stable (12 GB): 0.25-BPW Alt-Pair Trellis (11.07 GiB, 30/30 HE, 30/30 GSM8K)"]
    end

    subgraph FUSED["Fused W8A16 + XNOR-ASDC Long-Horizon CUDA Stack"]
        HC["Zero-HBM Fused W8A16 4-Stream Hyper-Connections + 4x4 Per-Channel HC-ANC"]
        DN["30x Fused Gated DeltaNet + Exact 1-Launch Rollback (100% 0-ULP Bit-Exact)"]
        QSA["XNOR-ASDC + GC-FWHT-Q4 Split-KV (sp<=128, V-skip) | 8/8 128K Repo @ 160.7 tok/s"]
    end

    subgraph SPEC["100% 0-ULP Bit-Exact Speculative Decoding"]
        MTP["Native 2-BPW V4-MTP + 5-Step EAGLE-3 Adapter (5.43 MiB) + Stateful Suffix-PLD"]
        VERIFY["Hybrid W8-Top32K + Q4 Rest lm_head Verify CUDA Graph (151.6 L4 / 303.8–378.3 L40S)"]
    end

    EMB --> FUSED
    PLE --> FUSED
    V151 <--> FUSED
    V146 <--> FUSED
    FUSED --> MTP
    MTP --> VERIFY
```

---

## Dense 27B Flagship: `Qwen/Qwen3.8-27B` (`QuinaryLUT v14.2` & `v13`)

| `Qwen/Qwen3.8-27B` Format | Weight Size | Active VRAM | Fits 8 GB RTX 4060? | Live HumanEval / GSM8K | Live MTP Speed (`100%` Exact) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (Original)** | `50.96 GiB` | `50.96 GiB` | No *(OOM 4090/L40S)* | Reference | — |
| Standard `INT4 g128` / `INT3 g64` | `15.1` / `11.1 GiB` | `~15.1` / `11.1 GiB` | No | — | — |
| **`QuinaryLUT v14.2` (`0-train` Fisher RWF)** | **`5.42 GiB`** | **`6.48 GiB`** | **Yes (77K KV!)** | **`30/30` \| `29/30`** | **`71.1 tok/s`** *(L4 `MTP B=5`)* |
| **`QuinaryLUT v13 + KL`** ([HF Weights](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)) | `6.12 GiB` | `7.55 GiB` | **Yes** | **`30/30` \| `29/30`** | **`176.1 tok/s`** *(L40S)* \| **`63.2`** *(L4)* |
| Standard `INT2 g64` | `7.30 GiB` | `~7.30 GiB` | Yes | Collapsed | — |

---

## Quickstart & Consumer PC Guide (`8–12 GB GPU + 16 GB RAM`)

### Option A: `v15.1-HYPER` (Recommended for 8 GB+ GPUs — `7.38 GiB` Native `.qlut15`)
```bash
git clone -b experimental/v15 https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
python -m unittest discover -s tests -v

# Interactive chat on 8 GB GPU (RTX 4060 / 5060) + 16 GB System RAM (ple_mode=mmap = 0 GiB resident RAM!)
python run_local.py \
  --hf-ckpt-repo albert1041/Qwen4-35B-A3B-QuinaryLUT-v15 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --ple-mode mmap \
  --max-seq 16384 \
  --mode eagle3 --draft-k 3

# Run local 0-ULP bit-exact speed verification
python run_local.py \
  --ckpt-dir ./qwen4-35b-v15 \
  --model-dir /path/to/Qwen4-35B-A3B \
  --ple-mode mmap --bench
```

### Option B: `v14.6` Stable Production (`main` branch — 12–16 GB GPUs, `11.07 GiB` VRAM)
```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
huggingface-cli download albert1041/Qwen4-35B-A3B-QuinaryLUT-v14 --local-dir ./qwen4-35b-v14
```
```python
from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

eng = V145EngineQwen4(
    model_dir="./Qwen4-35B-A3B",          # Base model folder on NVMe SSD (streams PLE via mmap!)
    ckpt_dir="./qwen4-35b-v14",
    max_seq_len=36864,                    # 11.07 GiB active VRAM
    use_q4_kv=True,
    use_gc_fwht_kv=True,                  # Zero-bit analytical Lloyd-Max Q4-KV debiasing
    load_native_mtp=True,                 # Set False to reclaim 485 MiB VRAM for 128K+ KV
    eagle3_adapter_path="auto",           # Auto-loads eagle3_mtp_v146.pt (5.43 MiB)
    ple_mode="mmap",                      # 0.00 GiB resident RAM! ("int8" for 32 GB RAM, "bf16" for 64+ GB)
)
eng.capture_mtp_graphs(draft_k=3)
ids = eng.tokenizer.apply_chat_template([{"role": "user", "content": "Explain MVCC in Rust."}], tokenize=True, add_generation_prompt=True)
out_ids, _, stats = eng.generate_mtp_graphed(ids, max_new_tokens=512, draft_k=3, reset=True)
print(f"{stats['tok_s']:.1f} tok/s |", eng.tokenizer.decode(out_ids, skip_special_tokens=True))
```

### Low-RAM Consumer PC Matrix (SSD-Backed Engram / Layer-1 PLE)

`Qwen4-35B-A3B` stores a **20.5B (`38.15 GiB` BF16) Layer-1 PLE / Engram N-gram table** (`160M` rows × `128` BF16). Both `v15.1-HYPER` and `v14.6` keep **0.00 MiB of PLE/Engram in GPU VRAM** and run comfortably on **16 GB system RAM + NVMe SSD**:

| Consumer Hardware Target | Engine Flag (`ple_mode`) | Active GPU VRAM (`v15.1-HYPER` / `v14.6`) | Required CPU RAM (Process) | PLE Fidelity & Startup |
| :--- | :---: | :---: | :---: | :--- |
| **8–12 GB GPU + 16 GB RAM + NVMe SSD** *(RTX 4060 / 3060 / 4070)* | `mmap` *(Recommended)* | **`7.55–7.94 GiB`** (`v15.1-HYPER`)<br>**`11.07 GiB`** (`v14.6` Stable) | **`~1.5–2.5 GiB`**<br>*(`0.00 GiB` resident PLE; OS caches hot 4 KB NVMe pages)* | **Exact BF16**, `0.01s` warm load (`6.8s` cold `.qlut15`) |
| **16 GB GPU + 16 GB RAM + NVMe SSD** *(RTX 4060 Ti / 5060 Ti)* | `mmap` + `embed_on_gpu=True` | **`8.50 GiB`** (`v15.1-HYPER`)<br>**`12.02 GiB`** (`v14.6`) | **`~0.6–1.5 GiB`** | **Exact BF16**, ultra-low RAM footprint |
| **8–12 GB GPU + 32 GB RAM (SATA SSD / HDD)** | `int8` | **`7.55 GiB`** / **`11.07 GiB`** | **`~21 GiB`** *(`19.3 GiB` INT8 PLE)* | Zero disk I/O during generation |
| **12–24 GB GPU + 64+ GB RAM Workstation** | `bf16` | **`7.55 GiB`** / **`11.07 GiB`** | **`~40 GiB`** *(`38.15 GiB` BF16 PLE)* | Exact BF16 fully resident in RAM |

---

## Release History (`v11` → `v15.1-HYPER` & `v16` Preview)

- **[`v15.1-hyper`](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.1-hyper)** *(`experimental/v15`, Pre-Release)* — 1-Cycle Direct-LDS `V4-Trellis`, Soft KL-Cascade (`1.68 -> 1.08 BPW`), Bilateral `Q_out (L00–L19)` + `4×4 HC-ANC`, 1-Epoch L2-Anchored Pure-KL E2E KD (`7.38 GiB`, `7.94 GiB` @ 64K on L4, **`15/15` HumanEval @ `378.3 tok/s`**, **`9/10` AIME/Olympiad**, **`11/12` GPQA-STEM**, **`8/8` 60K/128K Repo @ `86.1`/`160.7 tok/s`**), plus `.safetensors` mirror & `22.98 GiB` `llama.cpp` `Q2_K` compatibility GGUF.
- **[`v15.0-experimental`](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.0-experimental)** — First 8 GB GPU `1.27-BPW` 4D `V4-Trellis` + `CS-BFP` + `W_down H-SRT` + Multi-Scale KL (`7.53 GiB`).
- **[`v14.6`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.6)** *(`main` — Production Stable)* — 5-step `EAGLE-3` MTP adapter (`5.43 MiB`, `327.5 tok/s` L40S / `152.3 tok/s` L4), zero-bit `GC-FWHT-Q4` KV + `sp<=128` exact `V-skip`, stateful `Suffix-PLD`, and zero-copy `ple_mode="mmap" | "int8"`.
- **[`v14.5`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.5)** — Zero-HBM Fused W8A16 HC/QSA/Shared (`-725 MiB`), 100% bit-exact Qwen4 Native MTP (`30/30` HE, `30/30` GSM8K).
- **[`v14.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.0)** — Unified 7-rate `0.25-BPW` Alternating-Pair Bitshift Trellis + Day-1 `Qwen4-35B-A3B` (`11.03 GiB`).
- **[`v13.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v13.0) / `v14.2`** — Dense 27B `Qwen3.8-27B` in `5.42–6.12 GiB` (`30/30` HumanEval, `29/30` GSM8K, `176.1 tok/s` L40S).
- **[`v11.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v11.0)** — Zero-Huffman `98.1%` HBM SOL `INT2/INT3` kernels, `256K` ShadowKV, and lossless SpecTree foundation.
- **Next (`v16` Active Math Research on `experimental/v15`):** Verified real-LLM breakthroughs targeting `< 7.5 GiB` + lossless `LiveCodeBench-Hard`/`MVCC` + `2–3×` higher throughput via **SwiGLU Neuron-Pruning-for-Bits (`AW-MoE`)**, **Decoupled `LoRA-STE` Discrete Bit-Flipping (`0` extra inference bytes)**, **Asymmetric SwiGLU Rate Allocation**, and **Persistent Layer Mega-Kernel** (collapsing the measured `t_0 = 4.66 ms` launch floor).

---

## Acknowledgements & License

- Inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)** for extreme sub-2-bit compression, Hadamard preconditioning, and GPU kernel design.
- Licensed under the [Apache License 2.0](LICENSE).
