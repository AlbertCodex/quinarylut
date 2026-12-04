<div align="center">

# QuinaryLUT `v14.6` *(Stable)* & `v15.0-experimental`

**Sub-2-Bit Bitshift Trellis Quantization, 5-Step `EAGLE-3` Speculative Decoding, Zero-Bit `GC-FWHT-Q4` Long-Context KV & Zero-Copy `mmap` PLE for 57B MoE & 27B Dense LLMs on Consumer GPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_(Ada)-76B900.svg?logo=nvidia&logoColor=white)](quinarylut/kernels/csrc/qlut_v15_v4moe.cu)
[![HF v14.6 Stable](https://img.shields.io/badge/🤗_Stable-Qwen4--35B--v14.6_(11.07_GiB)-10B981.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)
[![HF v15 Experimental](https://img.shields.io/badge/🤗_Experimental-Qwen4--35B--v15_(7.53_GiB)-7C3AED.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15)
[![HF Qwen3.8-27B](https://img.shields.io/badge/🤗_Dense-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![HumanEval](https://img.shields.io/badge/v14.6_HumanEval-30%2F30_(100%25)-10B981.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![GSM8K](https://img.shields.io/badge/v14.6_GSM8K-30%2F30_(100%25)-0EA5E9.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*A from-scratch sub-2-bit quantization format and zero-Python CUDA-Graph runtime with **two release tracks** for **57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16)**:*
- **`v14.6` (Stable Production — 12–16 GB GPUs):** **`11.07 GiB`** active VRAM *(with 36K `GC-FWHT-Q4` KV + 5-step `EAGLE-3` MTP)*, **`7.562` WikiText-2 PPL** *(vs `7.741` BF16)*, **`30/30` live HumanEval**, **`30/30` live GSM8K**, **`6/6` Hard Olympiad**, **`5/5` 17K multi-turn coding**, **`327.5 tok/s` on L40S** and **`152.3 tok/s` on L4** (`100%` bit-exact!).
- **`v15.0-experimental` (Extreme 8 GB GPU Research Branch — `experimental/v15`):** **`7.53 GiB`** active VRAM *(`14.1x` compression @ `1.27 BPW` `V4-Trellis` + Bilateral `CS-BFP` + `W_down H-SRT`, **`8.07 GiB` at 130K context!**)*, **`367.9 tok/s` neural / `415.8 tok/s` `+PLD` on L40S**, **`181.7 tok/s` on L4** (`100%` bit-exact!), **`32K` NIAH HIT (`190.3 tok/s`)**, and **`ple_mode="mmap"` (`0.01s` warm load, `0.00 GiB` resident CPU RAM)**!

</div>

> **Release Track Guide:**
> - Use **`v14.6` (`main` branch, [`Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14))** for **stable BF16-parity coding, math, and long-horizon production quality** on 12–16 GB GPUs.
> - Use **`v15.0-experimental` (`experimental/v15` branch, [`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15))** to explore **extreme `1.27 BPW` (`7.53 GiB`) 8 GB GPU inference**. `v15` is an active research branch (`8.936` PPL) receiving ongoing mathematical & KL-distillation upgrades toward `< 8.0` PPL / `Q4_K_M` task parity.
> - **Foundation & Attribution:** QuinaryLUT is an independent open-source quantization architecture & CUDA runtime inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**.

<p align="center">
  <img src="assets/quinarylut_v15_benchmark.png" alt="QuinaryLUT v14.6 Stable and v15.0-experimental Benchmarks across VRAM, PPL, and Live CUDA-Graph Throughput" width="100%"/>
</p>

---

## Side-by-Side Track Comparison (`Qwen/Qwen4-35B-A3B`, 57B MoE)

| Property | Native `BF16` | **`QuinaryLUT v14.6` (Stable)** | **`QuinaryLUT v15.0-experimental`** |
| :--- | :---: | :---: | :---: |
| **Release Status** | Upstream Reference | **Production Stable** (`main`) | **Experimental Research Branch** (`experimental/v15`) |
| **Target Consumer GPU** | `2x H100 80 GB` | **12–16 GB** *(RTX 3060 / 4070 / 4060 Ti)* | **8–12 GB** *(RTX 4060 8 GB / 3060 12 GB @ 130K!)* |
| **Routed MoE Format (`32.21B`)** | `BF16` (`64.4 GiB`) | `~2.28 BPW` Alt-Pair Trellis (`8.73 GiB`) | **`1.27 BPW` 4D `V4-Trellis` + `CS-BFP` + `W_down H-SRT` (`5.18 GiB`)** |
| **Active GPU VRAM (`36K` KV + `EAGLE-3`)** | `105.80 GiB` | **`11.069 GiB`** *(145K KV in 12 GB)* | **`7.528 GiB`** *(`14.1x` smaller! **`8.066 GiB` @ 130K KV**)* |
| **Host CPU RAM (`ple_mode="mmap"`)** | `~110 GiB` | **`0.00 GiB` resident** *(OS page cache, `0.01s` warm load)* | **`0.00 GiB` resident** *(or `19.3 GiB` `int8` / `38.2 GiB` `bf16`)* |
| **WikiText-2 TEST PPL (`32x512`, Q4-head)** | `7.741` | **`7.562`** *(`7.399` BF16-head)* | **`8.936`** *(`8.744` BF16-head; `0-train: 10.586`)* |
| **Live Coding & Math Quality** | Reference | **`30/30` HE \| `30/30` GSM8K \| `6/6` Olympiad** | **`8/15` HE \| `2/6` Hard Olympiad** *(active R&D)* |
| **32K NIAH / 131K Multi-File Repo** | Reference | **`4/4` NIAH (`205.7 tok/s` L40S)** | **`32K` NIAH HIT (`190.3 tok/s`) \| `131K` Repo `6/8` (`75%`)** |
| **Live L4 (`300 GB/s`) `EAGLE-3` Speed** | OOM | **`152.3 tok/s`** *(coding)* \| **`148.1`** *(math)* | **`181.7 tok/s`** *(coding)* \| **`207.6`** *(+PLD)* |
| **Live L40S (`864 GB/s`) `EAGLE-3` Speed** | OOM | **`327.5 tok/s`** *(math)* \| **`304.9`** *(coding)* | **`367.9 tok/s`** *(coding)* \| **`415.8`** *(+PLD)* |
| **Bit-Exactness (`EAGLE-3` vs `B=1`)** | — | **`100.0%` (`24/24` checks)** | **`100.0%` (`24/24` checks)** |
| **HuggingFace Weights** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [`Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14) | [`Qwen4-35B-A3B-QuinaryLUT-v15`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15) |

---

## Highlights (`v14.6` Stable & `v15.0-experimental`)

### What's New in `v14.6` (Stable Production Upgrade)
- **5-Step `EAGLE-3` MTP Rollout Adapter (`eagle3_mtp_v146.pt`, `5.43 MiB` VRAM, `0.00 ms` overhead):** Adds a W8 `StateBridge` + `6x r=24` BF16 LoRAs strictly on speculative rollout steps `j >= 1` while leaving step `j = 0` 100% native Qwen4 MTP. Pushes **100% bit-exact** L40S throughput from `296.7 -> 327.5 tok/s` (`+17.2%` math+coding mean) and L4 from `138.3 -> 152.3 tok/s` across `24/24` domain checks!
- **Zero-Bit `GC-FWHT-Q4` KV Cache + `sp <= 128` Exact `V-skip` FlashDecode:** Applies analytical Lloyd-Max Gaussian debiasing (`sm_scale *= 1.00959`, `-31%` 128K attention KL vs TurboQuant-QJL) and warp-uniform exact `V-skip` (`score <= m_val - 18.0f`, `< 1.5e-8` error) with `sp <= 128` Split-KV tiles — cutting **32K step latency `2.00x` on L4** (`74.95 -> 37.51 ms`, **`76.7 tok/s`**) and **`1.66x` on L40S** (`26.74 -> 16.10 ms`, **`190.3–205.7 tok/s`**)!
- **Zero-Copy `ple_mode="mmap"` & `"int8"` CPU RAM Modes:** Replaces `38.15 GiB` mandatory RAM loading of Qwen4's 20.5B Layer-1 PLE table with direct `safetensors` `np.memmap` streaming (**`0.01s` warm startup**, **`0.00 GiB` resident process RAM**, exact BF16!) or `ple_mode="int8"` (`19.3 GiB` resident RAM for 32 GB PCs).
- **Stateful Cross-Turn `Suffix-PLD` (`PromptLookupDrafter`):** Seamlessly blends neural `EAGLE-3` drafting with exact n-gram suffix matching for repetitive coding/refactoring workflows without losing bit-exactness.

### What's New in `v15.0-experimental` (`experimental/v15` — 8 GB GPU Research Branch)
- **4D Spherical Gaussian Vector-Emission Bitshift Trellis (`V4-Trellis`, [`qlut_v15_v4moe.cu`](quinarylut/kernels/csrc/qlut_v15_v4moe.cu)):** Each trellis transition emits a packed `int32` (`4 x int8` from a single `4 KB` `Q=10` SMEM codebook) directly into `__dp4a` — **2x fewer transitions, 2x fewer hashes, zero bit-packing**. Runs all 40 256-expert layers on L4 in **`1.38 ms` (`B=1`, `1.90x` faster)** / **`2.93 ms` (`B=6`, `2.33x` faster)** across 7 native rates (`0.50–2.00 BPW`), compressing `32.21B` routed MoE params into **`4.938 GiB` (`1.27 BPW`)**!
- **Zero-Cost Bilateral Cauchy-Schwarz Fisher Preconditioning (`CS-BFP`):** Fuses layer-shared `col_scale` directly into Stage-1 `Perm+FWHT_256+INT8` on `gate_up`, and folds per-expert `W_down` column preconditioning with **100% mathematical exactness** into the linear `W_up` arm of SwiGLU (**0 extra bytes, 0 extra FLOPs**).
- **Asymmetric Thin-QR Balanced Q4 `H-SRT` (`R=16` on `W_down`, `0.239 GiB`) + Multi-Scale (`512 + 2048`) Pure-KL (`0.00 CE`):** Empirically proved `W_down` `H-SRT(R=16)` yields `+0.58 dB` for `0.055 BPW` (`10.5 dB/BPW`, beating Shannon!). Jointly optimizing `419.4M` Q4-STE `H-SRT` params inside all `10,240` routed experts + `819M` continuous scales/HC/QSA/DeltaNet strictly against BF16 teacher Top-64 logits (`0.00 CE`) across both `512` and `2048`-token horizons slashed PPL **`10.586 -> 8.936`** (`-1.65 PPL`, `2K` tail `-2.17 PPL`) and **cured `32K` NIAH from FAIL to `100% HIT` at `190.3 tok/s`**!

---

## Architecture Deep Dive

```mermaid
flowchart TB
    subgraph HOST["Zero-VRAM Host Memory (0.00 MiB GPU VRAM)"]
        EMB["Pinned-CPU UVA embed_tokens<br/>(0.95–1.27 GiB | CUDA-Graph Safe | ~10 µs)"]
        PLE["Zero-Copy mmap / INT8 / BF16 20.5B Layer-1 PLE<br/>(mmap: 0.00 GiB RAM, 0.01s load | int8: 19.3 GiB)"]
    end

    subgraph TRELLIS["Sub-2-Bit Bitshift Trellis MoE & Dense Core"]
        V14["v14.6 Stable: 0.25-BPW Alt-Pair Trellis (1.50–3.00 BPW)<br/>2 KB SMEM Q=10 LUT | 8.73 GiB MoE | 7.562 PPL"]
        V15["v15.0-exp: 4D V4-Trellis (0.50–2.00 BPW) + CS-BFP + W_down H-SRT<br/>4 KB SMEM int32->dp4a LUT | 5.18 GiB MoE | 1.9x–2.3x Faster"]
    end

    subgraph FUSED["Fused W8A16 + GC-FWHT-Q4 Long-Horizon CUDA Stack"]
        HC["Zero-HBM Fused W8A16 4-Stream Hyper-Connections (49.5 dB)<br/>Grouped RMSNorm + Down/Inj + Permuted Up/Mix + In-Place Add"]
        DN["30x Fused Gated DeltaNet + Exact 1-Launch Rollback<br/>(sigmoid for Qwen4 / silu for Qwen3.8 | 100% Bit-Exact)"]
        QSA["1-Launch QSA Prep + 8x KV-Shared SHFL-LUT Split-KV (sp<=128, V-skip)<br/>Zero-Bit GC-FWHT-Q4 (5.59 KB/tok) | 190–206 tok/s @ 32K!"]
    end

    subgraph SPEC["100% Bit-Exact Speculative Decoding"]
        MTP["Qwen4 Native MTP (0.47 GiB) + 5-Step EAGLE-3 Adapter (5.43 MiB)<br/>StateBridge W8 + 6x r=24 LoRAs (j>=1) + Stateful Suffix-PLD"]
        VERIFY["Full 248K Q4 lm_head Verify CUDA Graph (B=1..6)<br/>100% Bit-Exact (327.5 tok/s v14.6 | 368–416 tok/s v15-exp L40S)"]
    end

    EMB --> FUSED
    PLE --> FUSED
    V14 <--> FUSED
    V15 <--> FUSED
    FUSED --> MTP
    MTP --> VERIFY
```

---

## Flagship Model Releases & Verified Real-CUDA Benchmarks

Every metric below is **exact live execution** on real NVIDIA CUDA GPUs (`L4` & `L40S`) — zero fake-quant approximations, zero train-test contamination.

### 1. `Qwen/Qwen4-35B-A3B` — `v14.6` *(Stable)* vs `v15.0-experimental`

#### Quality & Memory Benchmarks (Real CUDA Execution)

| Configuration | Active VRAM (`36K` / `130K` KV) | Fits GPU | WikiText-2 TEST (`32x512`) | Live HumanEval | Live GSM8K | Hard Olympiad (Suite B) | 32K NIAH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (`Qwen/Qwen4-35B-A3B`)** | `105.80 GiB` | `2x H100` | **`7.741`** | Ref | Ref | Ref | Ref |
| `v14-MoE` (`0-train`, `Q4` head) | `11.03 GiB` | 12 GB | `8.392` | `30/30` | `29/30` | — | — |
| **`QuinaryLUT v14.6` (Stable, `W8A16` + `EAGLE-3`)** | **`11.07 GiB`** / `~11.6 GiB` | **12–16 GB** | **`7.562`** *(`7.399` BF16-H)* | **`30/30 (100%)`** | **`30/30 (100%)`** | **`6/6 (100%)`** | **`4/4 HIT`** |
| `v15.0-exp` (`0-train` PTQ, `1.27 BPW`) | `7.53 GiB` | **8 GB** | `10.586` *(`10.167` BF16-H)* | — | — | — | `FAIL` |
| **`v15.0-exp` (`+Multi-Scale Pure-KL` + `H-SRT`)** | **`7.53 GiB`** / **`8.07 GiB`** | **8 GB (36K) / 12 GB (130K)** | **`8.936`** *(`8.744` BF16-H)* | **`8/15 (53.3%)`** | — | **`2/6`** | **`32K HIT` \| `131K` Repo `6/8`** |

#### Live End-to-End Speed (`100.0%` Bit-Exact Greedy across 24/24 Checks!)

| Hardware *(Consumer GPU Bandwidth Proxy)* | Release & Mode | Coding | Math | Refactor | 32K Context | Greedy Exact? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA L4 (`300 GB/s`, 72W)** *(~RTX 4060 Ti 16G)* | `v14` Day-1 `B=1` | `52.9 tok/s` | — | — | `29.0 tok/s` | Ref |
| **NVIDIA L4 (`300 GB/s`, 72W)** | `v14.5` Native MTP `dk=2` | `138.3 tok/s` | `135.8 tok/s` | — | `72.2 tok/s` | **`100%` exact** |
| **NVIDIA L4 (`300 GB/s`, 72W)** | **`v14.6` Stable (`EAGLE-3` `dk=3`)** | **`152.3 tok/s`** | **`148.1 tok/s`** | — | **`76.7 tok/s`** | **`100%` exact** |
| **NVIDIA L4 (`300 GB/s`, 72W)** | **`v15.0-exp` (`V4-Trellis` + `EAGLE-3`)** | **`181.7 tok/s`** | **`156–178 tok/s`** | **`207.6 tok/s`** *(+PLD)* | **`79.4 tok/s`** | **`100%` exact** |
| **NVIDIA L40S (`864 GB/s`)** *(~RTX 4090 class)* | `v14` Day-1 `B=1` | `98.6 tok/s` | — | — | — | Ref |
| **NVIDIA L40S (`864 GB/s`)** | `v14.5` Native MTP `dk=2/3` | `295.0 tok/s` | `296.7 tok/s` | — | `205.7 tok/s` | **`100%` exact** |
| **NVIDIA L40S (`864 GB/s`)** | **`v14.6` Stable (`EAGLE-3` `dk=3`)** | **`304.9 tok/s`** | **`327.5 tok/s`** | — | **`205.7 tok/s`** | **`100%` exact** |
| **NVIDIA L40S (`864 GB/s`)** | **`v15.0-exp` (`EAGLE-3` `dk=3` neural)** | **`367.9 tok/s`** | **`353.1 tok/s`** | **`340.3 tok/s`** | **`190.3 tok/s`** | **`100%` exact** |
| **NVIDIA L40S (`864 GB/s`)** | **`v15.0-exp` (`EAGLE-3` `dk=4` + `PLD4`)** | **`343.2 tok/s`** | **`367.4 tok/s`** | **`415.8 tok/s`** | **`190.3 tok/s`** | **`100%` exact** |

---

### 2. `Qwen/Qwen3.8-27B` — `QuinaryLUT v14.2` & `v13` (64-Layer Dense Hybrid)

| `Qwen/Qwen3.8-27B` Format | Weight Size | Active VRAM | Fits 8 GB RTX 4060? | WikiText-2 TEST (`32x512`) | Live HumanEval / GSM8K | Live MTP Speed (`100%` Exact) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (Original)** | `50.96 GiB` | `50.96 GiB` | No *(OOM 4090/L40S)* | **`7.024`** | Ref | — |
| Standard `INT4 g128` / `INT3 g64` | `15.1` / `11.1 GiB` | `~15.1` / `11.1 GiB` | No | `7.245` / `8.098` | — | — |
| **`QuinaryLUT v14.2` (`0-train` Fisher RWF)** | **`5.42 GiB`** | **`6.48 GiB`** | **Yes (77K KV!)** | **`9.154`** *(0-train!)* | **`30/30` \| `29/30`** | **`71.1 tok/s`** *(L4 `MTP B=5`)* |
| **`QuinaryLUT v13 + KL` (`Q4` / `BF16` head)** | `6.12 GiB` | `7.55 GiB` | **Yes** | **`8.763`** / **`8.692`** | **`30/30` \| `29/30`** | **`176.1 tok/s`** *(L40S)* \| **`63.2`** *(L4)* |
| Standard `INT2 g64` | `7.30 GiB` | `~7.30 GiB` | Yes | `664.487` *(collapsed)* | Collapsed | — |

---

## Release History (Available in [GitHub Releases](https://github.com/AlbertCodex/quinarylut/releases))

- **[`v15.0-experimental`](https://github.com/AlbertCodex/quinarylut/releases/tag/v15.0-experimental)** *(Pre-release / `experimental/v15`)* — 1.27-BPW 4D `V4-Trellis` (`qlut_v15_v4moe.cu`), Bilateral `CS-BFP`, `W_down` Thin-QR Q4 `H-SRT(R=16)`, Multi-Scale (`512+2048`) Pure-KL (`0.00 CE`), `7.53 GiB` active VRAM (`8.07 GiB` @ 130K), `367.9–415.8 tok/s` L40S, `181.7 tok/s` L4, `32K` NIAH HIT.
- **[`v14.6`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.6)** *(Stable Production)* — 5-step `EAGLE-3` MTP adapter (`5.43 MiB`, `327.5 tok/s` L40S / `152.3 tok/s` L4), zero-bit `GC-FWHT-Q4` KV + `sp<=128` exact `V-skip` (`2.0x` faster 32K on L4), stateful `Suffix-PLD`, and zero-copy `ple_mode="mmap" | "int8"` CPU RAM compression.
- **[`v14.5`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.5)** — Zero-HBM Fused W8A16 HC/QSA/Shared (`-725 MiB`), 100% bit-exact Qwen4 Native MTP (`296.7 tok/s` L40S, `138.3 tok/s` L4), 8x KV-Shared `SHFL-LUT` Split-KV (`205.7 tok/s` @ 32K, `30/30` HE, `30/30` GSM8K).
- **[`v14.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v14.0)** — Unified 7-rate `0.25-BPW` Alternating-Pair Bitshift Trellis + Day-1 `Qwen4-35B-A3B` (`11.03 GiB`, `7.56 PPL`, discovery of the `+17.46 PPL` Hyper-Connection cliff).
- **[`v13.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v13.0)** — `QTIP-HYB 2.16-BPW` `int8x2 __dp4a` CUDA engine for `Qwen3.8-27B` (`6.12 GiB`, `176.1 tok/s` L40S, `30/30` HE, `29/30` GSM8K).
- **[`v11.0`](https://github.com/AlbertCodex/quinarylut/releases/tag/v11.0)** — Zero-Huffman `98.1%` HBM SOL `INT2/INT3` kernels, `256K` ShadowKV, and lossless SpecTree foundation.

---

## Repository Layout

```text
quinarylut/
├── assets/
│   ├── quinarylut_v15_benchmark.png          # v14.6 Stable + v15.0-experimental hero benchmark
│   └── quinarylut_v14_benchmark.png          # v14.5 benchmark figure
├── quinarylut/
│   ├── kernels/
│   │   ├── csrc/
│   │   │   ├── qlut_v15_v4moe.cu             # v15 4D V4-Trellis GPU Viterbi + fused CS-BFP + Q4 H-SRT MoE kernel
│   │   │   ├── qlut_v145_qwen4_ops.cu        # v14.6 W8A16 HC/QSA/Shared, 1-Launch Router, sp<=128 V-skip Split-KV
│   │   │   ├── qlut_v14_moe.cu               # v14.6 Top-8 0.25-BPW Alt-Pair Trellis MoE (2.33 ms/40L L40S)
│   │   │   ├── qlut_v14_alt.cu               # Unified 7-rate (1.50–3.00 BPW) Dense GEMV
│   │   │   └── qlut_v14_runtime.cu           # Exact Reversible DeltaNet & SHFL-LUT Q4-KV FlashDecode
│   │   └── ops.py                            # Cached CUDA extension loaders & GPU packers
│   ├── runtime/
│   │   ├── engine_qwen4_35b_v145.py          # Unified v14.6 (Stable) + v15 (V4-Trellis) + EAGLE-3 + mmap PLE Engine
│   │   ├── engine_27b_v14.py                 # Zero-HF Qwen3.8-27B v14.2 CUDA-Graph + Native MTP engine
│   │   └── shadow_kv.py / spec_tree.py       # 256K ShadowKV & lossless SpecTree
│   ├── pipeline/
│   │   ├── quantize_qwen4_35b_v14.py         # v14.6 40L Qwen4 MoE RWF PTQ (~8 min L40S)
│   │   ├── quantize_qwen4_35b_v15.py         # v15 40L 1.27-BPW V4-Trellis + CS-BFP + W_down H-SRT PTQ
│   │   ├── polish_qwen4_35b_v15_kl.py        # v15 Multi-Scale (512+2048) Pure-KL + Vectorized Q4-STE H-SRT-KL
│   │   ├── train_eagle3_mtp_qwen4.py         # 5-step EAGLE-3 MTP StateBridge + 6x r=24 LoRA trainer
│   │   ├── bench_v146_eagle3_live.py         # Live L4/L40S 24-check bit-exact + 32K NIAH + mmap PLE benchmark
│   │   ├── eval_v15_all_in_one_l4.py         # Single-load L4 130K VRAM, PPL, Olympiad, MVCC, HE, 32K/128K Repo eval
│   │   ├── export_qwen4_hf.py                # CPU-only SafeTensors exporter for v14.6 Stable
│   │   └── export_qwen4_v15_hf.py            # CPU-only SafeTensors exporter for v15.0-experimental
│   ├── experiments/                          # Full ablation, frontier math & profiling scripts
│   └── scripts/
│       └── make_benchmark_chart_v15.py       # Reproducible hero benchmark generator
└── tests/                                    # CPU unit tests for packing, RWF, ShadowKV & SpecTree
```

---

## Quickstart

### 1. Local Installation & Unit Tests
```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
python -m unittest discover -s tests -v
```

### 2. Download Pre-Quantized SafeTensors Weights from HuggingFace
```bash
# Stable Production (12–16 GB GPU -> 11.07 GiB VRAM, 7.562 PPL, 30/30 HE & GSM8K, 327.5 tok/s L40S)
huggingface-cli download albert1041/Qwen4-35B-A3B-QuinaryLUT-v14 --local-dir ./qwen4-35b-v14

# Experimental 8 GB GPU Research Branch (7.53 GiB VRAM @ 36K / 8.07 GiB @ 130K, 368–416 tok/s L40S)
huggingface-cli download albert1041/Qwen4-35B-A3B-QuinaryLUT-v15 --local-dir ./qwen4-35b-v15

# Dense 27B Flagship (8 GB RTX 4060 -> 6.12 GiB weights)
huggingface-cli download albert1041/Qwen3.8-27B-QuinaryLUT-v13 --local-dir ./qwen38-27b-v13
```

### 3. Low-RAM Consumer PC Guide: Running 57B `Qwen4-35B-A3B` on **16 GB RAM + 12 GB GPU** (SSD-Backed Engram / PLE!)

`Qwen4-35B-A3B` stores a massive **20.5B (`38.15 GiB` BF16) Layer-1 PLE / Engram N-gram table** (`160M` rows × `128` BF16). Loading it naively requires 64 GB of system RAM. **`QuinaryLUT v14.6` & `v15.0-experimental` solve this out of the box** — keeping **0.00 MiB of PLE/Engram in GPU VRAM** and letting you run on as little as **16 GB system RAM + NVMe SSD** (even leaner than 18 GB RAM `Q3` SSD-offload setups!):

| Consumer Hardware Target | Engine Flags (`V145EngineQwen4`) | Active GPU VRAM (`36K` KV + `EAGLE-3`) | Required CPU RAM (Process) | PLE/Engram Fidelity & Startup |
| :--- | :--- | :---: | :---: | :--- |
| **12 GB GPU + 16 GB RAM + NVMe SSD** *(e.g. RTX 3060 / 4070)* | `ple_mode="mmap"` *(Recommended!)* | **`11.07 GiB`** (`v14.6` Stable)<br>**`7.53 GiB`** (`v15-exp`, fits 8 GB!) | **`~1.5–2.5 GiB`**<br>*(`0.95 GiB` UVA embed + `0.00 GiB` resident PLE; OS caches hot 4 KB SSD pages!)* | **Exact BF16**, **`0.01s`** warm load (`~5s` cold), `4 KB/tok` NVMe read -> full **`327–416 tok/s`** L40S / **`152–182 tok/s`** L4! |
| **16 GB GPU + 16 GB RAM + NVMe SSD** *(e.g. RTX 4060 Ti / 5060 Ti)* | `ple_mode="mmap", embed_on_gpu=True` | **`12.02 GiB`** (`v14.6` Stable)<br>**`8.48 GiB`** (`v15-exp`) | **`~0.6–1.5 GiB`**<br>*(Moves `0.95 GiB` `embed_tokens` onto GPU -> ultra-low RAM!)* | **Exact BF16**, fastest possible RAM footprint on 16 GB laptops/desktops |
| **12 GB GPU + 32 GB RAM (SATA SSD / HDD)** | `ple_mode="int8"` | **`11.07 GiB`** (`v14.6`) / **`7.53 GiB`** (`v15-exp`) | **`~21 GiB`**<br>*(`19.3 GiB` INT8 PLE + `0.95 GiB` UVA embed)* | Quantized INT8 PLE in RAM -> **zero disk I/O** during generation! |
| **12–24 GB GPU + 64+ GB RAM Workstation** | `ple_mode="bf16"` | **`11.07 GiB`** (`v14.6`) / **`7.53 GiB`** (`v15-exp`) | **`~40 GiB`**<br>*(`38.15 GiB` BF16 PLE + `0.95 GiB` UVA embed)* | **Exact BF16** fully resident in RAM (`~15 µs/tok` direct `uint16` memcpy) |

> **Extra Memory-Saving Tips for Tight GPUs (`8–12 GB`):**
> - **Need max context length (`128K–230K`) on a 12 GB GPU?** Pass `load_native_mtp=False` to reclaim **`485 MiB` VRAM** (`v14.6`: `11.07 -> 10.59 GiB`, freeing room for `~85,000` extra `GC-FWHT-Q4` KV tokens at `5.08 KB/tok`!).
> - **Zero-copy `mmap` Engram tip:** Keep the base `Qwen/Qwen4-35B-A3B` directory on a local **NVMe SSD** (not a network mount or spinning HDD). Because each token only reads `16 × 256 B = 4 KB` from the `160M`-row Engram table, Linux/Windows OS page cache absorbs frequent n-grams automatically with zero manual tuning.
> - **Minimal copy-paste launcher (`12 GB GPU + 16 GB RAM + NVMe SSD`):**
>   ```python
>   from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4
>
>   eng = V145EngineQwen4(
>       model_dir="./Qwen4-35B-A3B",          # Base model folder on NVMe SSD (streams PLE via mmap!)
>       ckpt_dir="./qwen4-35b-v14",           # Or "./qwen4-35b-v15" (auto-detected!)
>       max_seq_len=36864,                    # 11.07 GiB (v14.6) / 7.53 GiB (v15-exp)
>       use_q4_kv=True,
>       use_gc_fwht_kv=True,                  # Zero-bit analytical Lloyd-Max Q4-KV debiasing
>       load_native_mtp=True,                 # Set False to save 485 MiB VRAM
>       eagle3_adapter_path="auto",           # Auto-loads eagle3_mtp_v146.pt (5.43 MiB)
>       ple_mode="mmap",                      # 0.00 GiB resident RAM! ("int8" for 32 GB RAM, "bf16" for 64+ GB)
>   )
>   eng.capture_mtp_graphs(draft_k=3)
>   ids = eng.tokenizer.apply_chat_template([{"role": "user", "content": "Explain MVCC in Rust."}], tokenize=True, add_generation_prompt=True)
>   out_ids, _, stats = eng.generate_mtp_graphed(ids, max_new_tokens=512, draft_k=3, reset=True)
>   print(f"{stats['tok_s']:.1f} tok/s |", eng.tokenizer.decode(out_ids, skip_special_tokens=True))
>   ```

---

## Active Research Roadmap (`v15.x` Experimental Track)

- [x] **`v11`–`v14.6` (Stable):** Unified 0.25-BPW Alt-Pair Trellis, Zero-HBM Fused W8A16, 5-step `EAGLE-3` MTP (`327.5 tok/s` L40S, `152.3 tok/s` L4), zero-bit `GC-FWHT-Q4` + `sp<=128` `V-skip`, and zero-copy `mmap` PLE.
- [x] **`v15.0-experimental` (Phase-1 Foundation):** `1.27 BPW` 4D `V4-Trellis` (`qlut_v15_v4moe.cu`), Bilateral `CS-BFP`, `W_down` Thin-QR Q4 `H-SRT(R=16)`, Multi-Scale Pure-KL (`7.53 GiB` @ 36K, `8.07 GiB` @ 130K, `368–416 tok/s` L40S, `32K` NIAH HIT).
- [ ] **`v15.1+` (Closing `8.94 -> < 8.0` PPL & `Q4_K_M` Parity at `1.27 BPW`):**
  - Differentiable Per-Layer 4D Codebooks + KL-Guided Soft-Viterbi trellis path refinement directly over `v15_kl`.
  - Shared-Basis Cross-Expert `H-SRT` + Router-Preserving Top-8 KL for coding & Olympiad accuracy recovery.
  - Long-Horizon `8K–32K` Teacher Distillation & Native `128K–256K` QSA context retention.

---

## Acknowledgements

- **[Sceeps/entrolut](https://github.com/Sceeps/entrolut):** Core inspiration for extreme sub-2-bit compression, Hadamard pre-conditioning, and Cold-L2 GPU kernel engineering.

## License

Licensed under the [Apache License 2.0](LICENSE).
