<div align="center">

# QuinaryLUT v14

**Unified 0.25-BPW Alternating-Pair Bitshift Trellis Quantization & Zero-Overhead CUDA Inference Architecture for Extreme Sub-2.5-Bit Dense & MoE LLMs on Consumer GPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_(Ada)-76B900.svg?logo=nvidia&logoColor=white)](quinarylut/kernels/csrc/qlut_v14_moe.cu)
[![HF Qwen4-35B](https://img.shields.io/badge/🤗_Day--1-Qwen4--35B--A3B--v14_(10.9_GiB)-10B981.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)
[![HF Qwen3.8-27B](https://img.shields.io/badge/🤗_Weights-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![HumanEval](https://img.shields.io/badge/HumanEval_Live-30%2F30_(100%25)-10B981.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![GSM8K](https://img.shields.io/badge/GSM8K_Live-29%2F30_(96.7%25)-0EA5E9.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*A from-scratch sub-2.5-bit quantization format and zero-Python CUDA-Graph runtime that shrinks **57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16) into `11.03 GiB` VRAM** (fits **RTX 3060 / 4070 12 GB** with **`134,936`** in-VRAM Q4-KV tokens, **`7.564` / `7.399` WikiText-2 PPL** vs `7.739` BF16, **`100%` live HumanEval**, **`96.7%` live GSM8K**) — and **27B `Qwen/Qwen3.8-27B` (`50.96 GiB` BF16) into `6.48 GiB` VRAM** (fits **RTX 4060 8 GB** with **`77,275`** in-VRAM Q4-KV tokens and **`71.1–176.1 tok/s`** lossless Native MTP speculation).*

</div>

> **Foundation & Attribution:** QuinaryLUT is an independent open-source quantization architecture & CUDA runtime inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**. Its extreme sub-2-bit compression research sparked this from-scratch stack: unified 0.25-BPW Alternating-Pair Bitshift Trellis GEMV/MoE kernels, Expert-Mass × Hessian Shannon Reverse Water-Filling, Reversible Rank-1 Fused Gated DeltaNet, Rademacher-Hadamard Lloyd-Max Q4 KV Cache, and Zero-VRAM UVA/CPU-PLE execution.

<p align="center">
  <img src="assets/quinarylut_v14_benchmark.png" alt="QuinaryLUT v14 Architecture Benchmarks across Qwen4-35B-A3B (v14-MoE) and Qwen3.8-27B (v14.2)" width="100%"/>
</p>

---

## Highlights (`v14` Architecture & Day-1 `Qwen4-35B-A3B` Release)

- **Day-1 `Qwen/Qwen4-35B-A3B` SafeTensors Release (`9.7x` Compression):** **[`albert1041/Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)** packs the entire 57B model (`35B` 256-expert MoE + `20.5B` Layer-1 PLE + `2B` MTP, `105.8 GiB` BF16) into **`10.90 GiB`** sharded `.safetensors` / **`11.03 GiB`** active GPU VRAM (fits **12 GB RTX 3060 / 4070** with **`134,936`** in-VRAM Q4-KV tokens!).
- **Near-BF16 / Below-BF16 Real-CUDA Quality:** On exact `32 x 512` WikiText-2 TEST (`Native BF16 = 7.739`), `QuinaryLUT v14-MoE` hits **`8.095`** (`BF16` head) / **`8.392`** (`Q4` head) with **zero training**, and **`7.399`** (`BF16` head) / **`7.564`** (`Q4` head) after a **12-step (~2.2 min H100)** leak-free balanced Top-64 KL + 0.05 CE continuous scale/norm/HC polish (`0.00 B` extra inference VRAM!) — simultaneously improving **Code-PPL (`1.459`)**, **Math-PPL (`1.973`)**, **live HumanEval (`30/30 = 100.0%`)**, and **live GSM8K (`29/30 = 96.7%`)**.
- **One Unified Architecture for Both Dense & Sparse MoE:** Every quantized matrix — whether a `27B` dense MLP or a `256`-expert MoE routed weight — shares **ONE 2 KB (`Q=10`) SMEM Gaussian codebook** across **7 continuous 0.25-BPW rates (`1.50`–`3.00 BPW`)**, executing with zero Huffman decoding, zero warp divergence, and pure `int8x2 __dp4a` tensor-like throughput.
- **2.33 ms Across All 40 256-Expert MoE Layers:** Our custom fused Top-8 MoE CUDA kernel ([`qlut_v14_moe.cu`](quinarylut/kernels/csrc/qlut_v14_moe.cu)) fuses Zero-Perm `W_gate_up`, register-level `SwiGLU + FWHT_256 + INT8`, and `W_down` into **`58.2 µs/layer`** (`2.33 ms` total across all 40 layers on L40S cold-L2, `38.0 dB` SwiGLU SQNR).
- **Major Day-1 Architectural Discovery on `Qwen4-35B-A3B`:** Ablating every Qwen4 submodule proved that quantizing *only* the `0.34B` **4-Stream Hyper-Connections** to `Q4-g128` triggers a **`+17.46 PPL` collapse** (`7.664 -> 25.126`). Protecting Hyper-Connections (`0.64 GiB`) & QSA (`0.50 GiB`) in exact BF16 while crushing all `32.21B` routed MoE experts to `~2.28 BPW` unlocks extreme compression *without* quality collapse.

---

## QuinaryLUT v14 Architecture Deep Dive

Instead of treating low-bit quantization as a post-hoc wrapper around generic `INT4/INT2` kernels, **QuinaryLUT v14** co-designs the **information theory**, **bitstream layout**, **SMEM/register CUDA execution**, and **host-GPU memory hierarchy** as a single unified engine.

### End-to-End Execution Pipeline (Dense & Hybrid MoE)

```mermaid
flowchart TB
    subgraph HOST["Zero-VRAM Host Memory (0.00 MiB GPU VRAM)"]
        EMB["Pinned-CPU UVA embed_tokens<br/>(0.95–1.27 GiB | CUDA-Graph Safe | ~10 µs)"]
        PLE["RAM-Resident 20.5B Layer-1 PLE<br/>(41 GiB N-gram Table | 16 rows = 4 KB/tok | ~15 µs)"]
    end

    subgraph TRELLIS["Unified 0.25-BPW Alternating-Pair Bitshift Trellis Core"]
        RWF["Offline: Expert-Mass × Hessian / Global Fisher RWF<br/>Allocates 7 Rates: 1.50 / 1.75 / 2.00 / 2.25 / 2.50 / 2.75 / 3.00 BPW"]
        CB["Shared 2 KB SMEM Gaussian Codebook (Q=10, 1024 × int8x2)<br/>1 Table Serves ALL 7 Rates & ALL Dense + MoE Layers"]
        FWHT["Online: Fused FWHT_256 + Per-Group INT8 Activations"]
        DP4A["Zero-Branch constexpr RQ Kernel (qlut_v14_alt.cu / qlut_v14_moe.cu)<br/>ld.global.cs Stream + int8x2 __dp4a + Zero-Perm Fused SwiGLU"]
    end

    subgraph HYBRID["Precision-Matched Hybrid Sequence & Residual Stack"]
        DN["Fused Gated DeltaNet + 1-Launch Rank-1 Rollback<br/>(sigmoid for Qwen4 / silu for Qwen3.8 | -137 MiB VRAM)"]
        QSA["Zero-Copy Attention + Rademacher-Hadamard Q4 KV Cache<br/>(3.94x smaller | 5.08 KB/tok -> 135K tok in 12 GB VRAM)"]
        HC["Exact BF16 4-Stream Hyper-Connections & Shared Experts<br/>(Prevents Qwen4 +17.46 PPL Residual-Highway Collapse)"]
    end

    EMB --> HYBRID
    PLE --> HYBRID
    RWF --> DP4A
    CB --> DP4A
    FWHT --> DP4A
    HYBRID <--> DP4A
    HYBRID --> HEAD["Zero-Copy Freq-Sorted Q4 lm_head + Native MTP CUDA Graph"]
```

---

### Architectural Innovations & Exact Measured Impact

Every architectural pillar in `v14` was validated through controlled ablations and real-CUDA end-to-end benchmarks:

| Architectural Feature | Engineering Mechanism | Exact Verified Impact |
| :--- | :--- | :--- |
| **1. Unified 0.25-BPW Alternating-Pair Bitshift Trellis**<br>[`qlut_v14_alt.cu`](quinarylut/kernels/csrc/qlut_v14_alt.cu) | Quantizes 4-weight blocks as alternating pairs `(RQ_lo, RQ_hi)` with `RQ ∈ {6..12}` bits per pair (`1.50`–`3.00 BPW` in exact `0.25-BPW` steps). Every rate reads the **exact same `2 KB` (`Q=10`) SMEM Gaussian LUT** via bit-shift indexing (`s_{t+1} = ((s_t << b) | c) & 1023`), with `constexpr` template specialization eliminating runtime branches. | **Zero Huffman overhead**, **zero SMEM bank conflicts**, `+2.1–2.8 dB` Gaussian SQNR over scalar 2-bit; shrinks `Qwen3.8-27B` by **`-715 MiB`** (`6.12 -> 5.42 GiB`) while *improving* 0-train PPL **`9.495 -> 9.154`**! |
| **2. Fused Top-8 MoE CUDA Pipeline + Zero-Perm `W_down`**<br>[`qlut_v14_moe.cu`](quinarylut/kernels/csrc/qlut_v14_moe.cu) | Folds each expert's offline intermediate neuron permutation directly into `W_gate_up` rows, eliminating runtime gather/scatter. Runs `W_gate_up` -> register `SwiGLU + FWHT_256 + INT8` -> `W_down` dynamically across Top-8 selected experts from 256 experts in shared `v14` storage. | **`58.2 µs/layer` = `2.33 ms` across all 40 256-expert layers** on L40S cold-L2; **`38.0 dB` end-to-end SwiGLU SQNR** across `B=1,4,32` and all 7 rates! |
| **3. Expert-Mass × Output-Energy & Global Fisher Shannon RWF**<br>[`quantize_qwen4_35b_v14.py`](quinarylut/pipeline/quantize_qwen4_35b_v14.py)<br>[`quantize_27b_v14_fisher.py`](quinarylut/pipeline/quantize_27b_v14_fisher.py) | Replaces uniform bitwidths with closed-form Shannon Reverse Water-Filling using routing probability $p_e^{0.45}$, cross-expert Hessian output energy $\|W_{e,b}\|^2 H_{e,b}$, `1.35x` `W_down` priority, and Full-Hessian (`gamma=1.0`, `damp=0.05`) Lookahead-LDLQ + positive scale refit. | **`+5.6 to +7.1 dB` `W_down` SQNR gain** on `Qwen4-35B-A3B` at **zero extra bytes** (`15.6–19.8 dB` across all 40 MoE layers); **`-0.341` 0-train PPL** on `Qwen3.8-27B` while cutting 715 MiB! |
| **4. Qwen4 4-Stream Hyper-Connection Protection**<br>[`diag_qwen4_ppl.py`](quinarylut/experiments/diag_qwen4_ppl.py) | Component sensitivity sweep isolating every projection family on `Qwen4-35B-A3B`: discovered the 81× 4-stream residual mixers (`0.34B` params) suffer catastrophic quantization error (`rel_L2 = 0.74`) under `Q4-g128` RTN. | Prevents a **`+17.46 PPL` collapse** (`25.126 -> 8.095` 0-train, **`7.399 / 7.564`** after 12-step KL) for just `0.64 GiB` exact BF16 (`1.45 GiB` total BF16 aux)! |
| **5. Zero-VRAM UVA Embed + RAM-Resident 20.5B CPU PLE**<br>[`engine_qwen4_35b_v14.py`](quinarylut/runtime/engine_qwen4_35b_v14.py) | Keeps `embed_tokens` in pinned CPU RAM accessed directly inside CUDA Graphs via UVA (`0.00 MiB` GPU VRAM), and materializes `Qwen4`'s `41 GB` 20.5B Layer-1 PLE N-gram table in local CPU RAM (`.clone().contiguous()`, eliminating mmap FUSE page faults). | Saves **`~42 GiB`** of GPU VRAM (`0.00 MiB` on GPU!); `.clone()` RAM materialization boosted live `B=1` throughput **`57.5 -> 98.6 tok/s`** (+71%) on L40S and **`38.9 -> 52.9 tok/s`** on L4! |
| **6. Rademacher-Hadamard Lloyd-Max Q4 KV Cache**<br>[`qlut_v14_runtime.cu`](quinarylut/kernels/csrc/qlut_v14_runtime.cu) | Applies fast in-register Rademacher sign-flip + FWHT rotation to KV heads before optimal 4-bit Gaussian Lloyd-Max quantization with per-head scales, dequantizing on the fly inside Zero-Copy FlashDecode. | **`3.94x` KV compression** (`5.08 KB/tok` on Qwen4 -> **`134,936`** in-VRAM tokens on 12 GB RTX 3060/4070; **`77,275`** on 8 GB RTX 4060 for 27B) at **`-0.037` to `+0.001` PPL** A/B delta! |
| **7. 1-Launch Reversible Rank-1 Gated DeltaNet**<br>[`qlut_v14_runtime.cu`](quinarylut/kernels/csrc/qlut_v14_runtime.cu) | Unified fused CUDA recurrent DeltaNet supporting both Qwen4 (`sigmoid` gate) and Qwen3.8 (`silu` gate). Records tiny rank-1 scalar rollback traces for speculative MTP verification instead of snapshotting full recurrent state matrices. | **`59x` faster** than Python fallback; **`-137 MiB` VRAM** saved & **`0.56 ms`** exact rollback on speculative rejects (`100%` greedy-exact MTP!). |
| **8. Fast Balanced Top-64 KL Scale/Norm/HC Polish**<br>[`polish_qwen4_35b_kl.py`](quinarylut/pipeline/polish_qwen4_35b_kl.py) | Keeps all `32.21B` quantized trellis codes frozen and optimizes only native continuous parameters (`row_scale` multipliers folded back into `fp16` `row_scale`, norms, routers, BF16 HC/QSA/shared) against BF16 teacher Top-64 logits on a balanced `Wiki-TR + MBPP-TR + GSM8K-TR` mix (0 test overlap). | **`0.00 bytes` extra inference VRAM**, **`~2.2 min`** (12 steps on 1x H100, `$0.46`); drops Qwen4 PPL **`8.392 -> 7.564`** (`Q4` head) / **`8.095 -> 7.399`** (`BF16` head) while simultaneously improving Code-PPL & Math-PPL! |

---

### Inside the Bitstream: How One 2 KB Codebook Powers All 7 Rates (`1.50`–`3.00 BPW`)

Every 256-weight input group is pre-conditioned by an orthogonal **Block-256 Fast Walsh-Hadamard Transform (`FWHT_256`)**, transforming heavy-tailed weights into near-i.i.d. Gaussians. Consecutive 4-weight blocks are encoded as an **alternating bitshift pair** `(b_even, b_odd)` whose sum `RQ = b_even + b_odd ∈ {6, 7, 8, 9, 10, 11, 12}` directly selects the exact bit-rate in **0.25-BPW** increments:

```text
Rate (BPW)  │ RQ (bits/4w) │ Pair (b_even, b_odd) │ Shared SMEM LUT │ Tile Layout (per 256 weights)
────────────┼──────────────┼──────────────────────┼─────────────────┼──────────────────────────────────────────────
 1.50 BPW   │   6 bits     │       (3, 3)         │  SAME 2 KB LUT  │  6 × uint64 bitstream + uint8 micro-scales
 1.75 BPW   │   7 bits     │       (4, 3)         │  SAME 2 KB LUT  │  7 × uint64 bitstream + uint8 micro-scales
 2.00 BPW   │   8 bits     │       (4, 4)         │  SAME 2 KB LUT  │  8 × uint64 bitstream + uint8 micro-scales
 2.25 BPW   │   9 bits     │       (5, 4)         │  SAME 2 KB LUT  │  9 × uint64 bitstream + uint8 micro-scales
 2.50 BPW   │  10 bits     │       (5, 5)         │  SAME 2 KB LUT  │ 10 × uint64 bitstream + uint8 micro-scales
 2.75 BPW   │  11 bits     │       (6, 5)         │  SAME 2 KB LUT  │ 11 × uint64 bitstream + uint8 micro-scales
 3.00 BPW   │  12 bits     │       (6, 6)         │  SAME 2 KB LUT  │ 12 × uint64 bitstream + uint8 micro-scales

Inner-loop decode (zero branches, 100% register-resident, 2 weights per 1 SMEM read):
  state = ((state << b_even) | bits_even) & 1023;  int16 w01 = smem_cb_q10[state];  // 2× int8 packed
  state = ((state << b_odd ) | bits_odd ) & 1023;  int16 w23 = smem_cb_q10[state];  // 2× int8 packed
  acc   = __dp4a(pack_i8x4(w01, w23), x_i8x4, acc);                                 // 4 MACs in 1 instruction!
```

### Consumer GPU VRAM Architecture (`12 GB` for 57B MoE / `8 GB` for 27B Dense)

| Memory Component | `Qwen4-35B-A3B` (`v14-MoE`, 57B) | `Qwen3.8-27B` (`v14.2`, 27B) |
| :--- | :---: | :---: |
| **Quantized Trellis Weights** | **`8.726 GiB`** (`32.21B` routed MoE @ `~2.28 BPW`) | **`5.420 GiB`** (`24.33B` dense @ `~1.85 BPW`) |
| **`Q4-g128` Non-Expert & `lm_head`** | `0.728 GiB` (`30x` DeltaNet + `248K` `lm_head`) | `~0.85 GiB` (`Q4 lm_head` + `Q4 MTP` + shortlist) |
| **Exact `BF16` Sensitive Pathways** | `1.450 GiB` (`81x` Hyper-Connections, `10x` QSA, Shared) | `~0.10 GiB` (Norms, DeltaNet scalars) |
| **`embed_tokens` + `20.5B` Layer-1 PLE** | **`0.000 GiB` GPU** *(UVA Pinned RAM + Local CPU RAM)* | **`0.000 GiB` GPU** *(UVA Pinned RAM)* |
| **Post-CUDA-Graph Active GPU VRAM** | **`11.026 GiB`** *(fits **RTX 3060 / 4070 12 GB**!)* | **`6.484 GiB`** *(fits **RTX 4060 8 GB**!)* |
| **In-VRAM Q4-KV Capacity (Consumer Card)** | **`134,936 tokens`** *(inside 12 GB @ `5.08 KB/tok`)* | **`77,275 tokens`** *(inside 8 GB @ Q4-KV)* |

---

## Flagship Model Releases & Verified Real-CUDA Benchmarks

Every number below is **exact live execution** on real NVIDIA CUDA GPUs (`L4` & `L40S`) — zero fake-quant approximations, zero train-test contamination.

### 1. `Qwen/Qwen4-35B-A3B` — `QuinaryLUT v14-MoE` (Day-1 Release)

- **HuggingFace SafeTensors:** [`albert1041/Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14) (`10.904 GiB`, 3 clean `.safetensors` shards)
- **Evaluator:** [`eval_qwen4_35b_v14.py`](quinarylut/pipeline/eval_qwen4_35b_v14.py) running standalone [`V14EngineQwen4`](quinarylut/runtime/engine_qwen4_35b_v14.py)

| Configuration | Active VRAM | Fits 12 GB GPU? | WikiText-2 TEST (`32x512`) | Code-PPL (HE) | Math-PPL (GSM) | Live HumanEval (30) | Live GSM8K (30) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (`Qwen/Qwen4-35B-A3B`)** | `105.80 GiB` | No *(needs 2x H100)* | **`7.739`** | — | — | — | — |
| **`QuinaryLUT v14-MoE` (`0-train` PTQ, `BF16` head)** | `11.75 GiB` | Tight | `8.095` *(+0.356)* | — | — | — | — |
| **`QuinaryLUT v14-MoE` (`0-train` PTQ, `Q4` head)** | **`11.03 GiB`** | **Yes (135K KV!)** | `8.392` | `1.491` | `2.103` | **`30/30 (100.0%)`** | **`29/30 (96.7%)`** |
| **`QuinaryLUT v14-MoE + 12-Step KL` (`Q4` head)** | **`11.03 GiB`** | **Yes (135K KV!)** | **`7.564`** | **`1.459`** | **`1.973`** | **`30/30 (100.0%)`** | **`29/30 (96.7%)`** |
| **`QuinaryLUT v14-MoE + 12-Step KL` (`BF16` head)** | `11.75 GiB` | Tight | **`7.399`** | — | — | — | — |

*Transparency note on `7.564 / 7.399` vs Native BF16 `7.739`:* Our 12-step H100 polish (`~2.2 min`, `0.00 B` extra VRAM) optimizes `0.95 × Top-64 BF16-Teacher KL + 0.05 × CE` on a balanced leak-free training mix (`50% WikiText-2 TRAIN + 25% MBPP TRAIN + 25% GSM8K TRAIN`, zero test overlap). The `0.05 CE` term provides slight Wiki formatting alignment on top of true quantization recovery, while independently improving out-of-distribution Code-PPL (`1.491 -> 1.459`) and Math-PPL (`2.103 -> 1.973`) and maintaining `30/30` live HumanEval and `29/30` live GSM8K (`0` truncated). Q4-KV vs BF16-KV A/B delta (`8x512`): **`-0.037 PPL`** (virtually lossless `3.94x` KV compression).

#### Live End-to-End `Qwen4-35B-A3B` Speed (`B=1` CUDA Graph, Day-1 Build)

| Hardware | Mode | Step Latency | Live End-to-End Speed | Kernel Ceiling (`96–98%` Efficiency) |
| :--- | :--- | :---: | :---: | :---: |
| **NVIDIA L4 (24 GB, `300 GB/s`, 72W)** | `V14EngineQwen4` `B=1` CUDA Graph | `18.45 ms` | **`52.9 tok/s`** | `54.2 tok/s` (`97.6%` eff. — `~RTX 4060 Ti 16 GB` `288 GB/s`; **RTX 3060 12 GB** `360 GB/s` is `+20%` & **RTX 4070 12 GB** `504 GB/s` is `+68%` higher bandwidth!) |
| **NVIDIA L40S (48 GB, `864 GB/s`)** | `V14EngineQwen4` `B=1` CUDA Graph | `9.76 ms` | **`98.6 tok/s`** | `102.5 tok/s` (`96.2%` eff. — `~RTX 4090` `1008 GB/s` class) |
| **MoE Kernel Only (L40S Cold-L2)** | `qlut_v14_moe.cu` (`40L × 256E Top-8`) | **`2.33 ms`** | **`58.2 µs / layer`** | `38.0 dB` end-to-end SwiGLU SQNR |

> [!NOTE]
> **Why Day-1 `Qwen4-35B-A3B` TPS is `52.9` (L4) / `98.6` (L40S) — and What Ships in `v14.5` (Next 2–3 Days):**
> Our custom fused Top-8 MoE kernel (`qlut_v14_moe.cu`) already runs all 40 256-expert layers in just **`2.33 ms`** on L40S! Current Day-1 `B=1` throughput is intentionally bandwidth-bound by keeping the `1.45 GiB` of 4-Stream Hyper-Connections, QSA, and Shared Experts in eager `BF16` (`~5.1 ms/tok` on L40S) to guarantee Day-1 quality with zero speculative head yet.
>
> Within the next couple of days, **`QuinaryLUT v14.5`** will ship:
> 1. **Qwen4 Native MTP Speculative Decoding** (`100%` greedy-exact) -> targeting **`250–350+ tok/s`** on L40S and **`110–150+ tok/s`** on L4 / RTX 4070!
> 2. **Fused Lossless `INT8` (`~47 dB`) Hyper-Connections & QSA** -> **`-0.75 GiB` lower VRAM** (`~10.2 GiB` active!) and **`+60–80%` faster `B=1`** decode!
> 3. **Long-Horizon Engine Optimizations for 12–16 GB Consumer GPUs** -> paged Q4-KV + CPU ShadowKV offload tuned for sustained `135K–300K+` agentic coding & reasoning sessions inside 12–16 GB VRAM!

---

### 2. `Qwen/Qwen3.8-27B` — `QuinaryLUT v14.2` & `v13` (64-Layer Dense Hybrid)

All WikiText-2 perplexities measured on the **exact same `32 x 512` test split** ([`eval_27b_baselines.py`](quinarylut/pipeline/eval_27b_baselines.py), [`eval_27b_v13.py`](quinarylut/pipeline/eval_27b_v13.py), [`eval_27b_v14.py`](quinarylut/pipeline/eval_27b_v14.py)):

| `Qwen/Qwen3.8-27B` Format | Weight Size | Active VRAM | Fits 8 GB RTX 4060? | WikiText-2 TEST (`32x512`) | Live HumanEval / GSM8K | Live MTP Speed (`100%` Exact) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (Original)** | `50.96 GiB` | `50.96 GiB` | No *(OOM 4090/L40S)* | **`7.024`** | Reference | — |
| Standard `INT4 g128` / `INT3 g64` | `15.1` / `11.1 GiB` | `~15.1` / `11.1 GiB` | No | `7.245` / `8.098` | — | — |
| **`QuinaryLUT v14.2` (`0-train` Fisher RWF)** | **`5.42 GiB`** | **`6.48 GiB`** | **Yes (77K KV!)** | **`9.154`** *(0-train!)* | **`30/30` \| `29/30`** | **`71.1 tok/s`** *(L4 `MTP B=5`)* |
| **`QuinaryLUT v13 + KL` (`Q4` / `BF16` head)** | `6.12 GiB` | `7.55 GiB` | **Yes** | **`8.763`** / **`8.692`** | **`30/30` \| `29/30`** | **`176.1 tok/s`** *(L40S)* \| **`63.2`** *(L4)* |
| `QuinaryLUT v13` (`0-train` PTQ) | `6.12 GiB` | `7.55 GiB` | Yes | `9.495` | — | `176.1 tok/s` *(L40S)* |
| Standard `INT2 g64` | `7.30 GiB` | `~7.30 GiB` | Yes | `664.487` *(collapsed)* | Collapsed | — |

---

## Repository Layout

```text
quinarylut/
├── assets/
│   ├── quinarylut_v14_benchmark.png          # 3-panel v14 hero benchmark (Qwen4-35B-A3B + Qwen3.8-27B)
│   └── quinarylut_v13_benchmark.png          # Legacy v13 benchmark figure
├── quinarylut/
│   ├── kernels/
│   │   ├── csrc/
│   │   │   ├── qlut_v14_moe.cu               # Fused Top-8 0.25-BPW Alternating-Pair Trellis MoE (2.33 ms/40L L40S)
│   │   │   ├── qlut_v14_alt.cu               # Unified 7-rate (1.50–3.00 BPW) 2 KB SMEM Q=10 Dense GEMV
│   │   │   ├── qlut_v14_runtime.cu           # Reversible Rank-1 DeltaNet (sigmoid+silu) & Rademacher Q4-KV FlashDecode
│   │   │   ├── qlut_v13_qtip.cu              # v13 QTIP-HYB int8x2 __dp4a GEMV (472 GB/s L40S)
│   │   │   ├── qlut_v12_deltanet.cu          # Fused Gated DeltaNet + Zero-Copy GQA FlashDecode
│   │   │   └── qlut_v12_q4head.cu            # Lock-free Split-K Q4-g128 GEMV (DeltaNet, lm_head, MTP)
│   │   └── ops.py                            # Direct .so cached CUDA extension loaders + GPU packers
│   ├── runtime/
│   │   ├── engine_qwen4_35b_v14.py           # Zero-HF Qwen4-35B-A3B CUDA-Graph engine (UVA Embed + CPU PLE + Q4-KV)
│   │   ├── engine_27b_v14.py                 # Zero-HF Qwen3.8-27B v14.2 CUDA-Graph + Native MTP engine (71.1 tok/s L4)
│   │   ├── engine_27b_v13.py                 # v13 64-layer CUDA-Graph + Native MTP engine (176.1 tok/s L40S)
│   │   ├── shadow_kv.py                      # 256K Hybrid ShadowKV / Quest paged KV cache
│   │   └── spec_tree.py                      # Lossless MTP + Coding Suffix-Automaton SpecTree
│   ├── pipeline/
│   │   ├── quantize_qwen4_35b_v14.py         # 40-layer Qwen4-35B-A3B Expert-Mass×Energy RWF PTQ (~8 min L40S)
│   │   ├── polish_qwen4_35b_kl.py            # Fast 12-step H100 Top-64 KL continuous scale/norm/HC polish (~2.2 min)
│   │   ├── eval_qwen4_35b_v14.py             # Real-CUDA Qwen4 speed + Wiki/Code/Math PPL + Live HumanEval & GSM8K
│   │   ├── export_qwen4_hf.py                # Zero-pickle sharded SafeTensors exporter & HF Hub uploader ($0 CPU)
│   │   ├── quantize_27b_v14_fisher.py        # 64-layer Qwen3.8-27B Global Fisher Shannon RWF PTQ (5.42 GiB)
│   │   └── eval_27b_v14.py                   # Real-CUDA Qwen3.8-27B v14.2 evaluator
│   ├── experiments/                          # Full ablation suite (MoE Cold-L2, Qwen4 HC diag, Shannon RWF, Ledoit-Wolf)
│   └── scripts/
│       └── make_benchmark_chart_v14.py       # Reproducible v14 hero benchmark figure generator
└── tests/
    ├── test_v14_alt.py                       # 0.25-BPW Alternating-Pair Trellis roundtrip & packing tests
    ├── test_runtime_cpu.py                   # ShadowKV budget/retrieval & lossless SpecTree tests
    ├── test_pack_cpu.py                      # Packer roundtrip & BPW tests
    └── test_huffman_cpu.py                   # Legacy Huffman roundtrip tests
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
# Flagship Day-1 MoE: Qwen4-35B-A3B (10.90 GiB weights -> fits 12 GB RTX 3060 / 4070!)
huggingface-cli download albert1041/Qwen4-35B-A3B-QuinaryLUT-v14 --local-dir ./qwen4-35b-v14

# Flagship Dense: Qwen3.8-27B (6.12 GiB weights -> fits 8 GB RTX 4060!)
huggingface-cli download albert1041/Qwen3.8-27B-QuinaryLUT-v13 --local-dir ./qwen38-27b-v13
```

### 3. Reproducible End-to-End Modal Pipeline (`Qwen4-35B-A3B` `v14-MoE`)
Requires [Modal](https://modal.com) configured locally:
```bash
# 1. Quantize all 40 layers (32.21B routed MoE @ ~2.28 BPW, ~8 min on L40S)
modal run quinarylut/pipeline/quantize_qwen4_35b_v14.py

# 2. Optional 12-step H100 Top-64 KL scale/norm/HC polish (~2.2 min effective, 0 extra VRAM)
modal run quinarylut/pipeline/polish_qwen4_35b_kl.py

# 3. Full Real-CUDA Speed + WikiText-2 / Code / Math PPL + Live HumanEval & GSM8K
modal run quinarylut/pipeline/eval_qwen4_35b_v14.py --gpu L4 --ckpt-dir /vol/qwen4_35b_v14_kl --run-quality
modal run quinarylut/pipeline/eval_qwen4_35b_v14.py --gpu L40S --ckpt-dir /vol/qwen4_35b_v14_kl

# 4. Cold-L2 40-layer 256-expert Fused MoE CUDA micro-benchmark (2.33 ms/40L)
modal run quinarylut/experiments/bench_v14_moe.py
```

---

## Roadmap

- [x] **`v11`–`v13`**: Zero-Huffman `ld.global.cs` GEMV (`98.1%` SOL), Fused Gated DeltaNet (`59x`), `QTIP-HYB` `int8x2 __dp4a` Bitshift Trellis (`472 GB/s`), Native MTP CUDA Graphs (**`176.1 tok/s`** L40S), `Qwen3.8-27B` SafeTensors on HuggingFace.
- [x] **`v14` (Current Release — Unified Dense + MoE Architecture):**
  - Unified 7-rate `0.25-BPW` Alternating-Pair Bitshift Trellis sharing ONE `2 KB` `Q=10` SMEM LUT (`qlut_v14_alt.cu`, `qlut_v14_moe.cu`).
  - **Day-1 `Qwen/Qwen4-35B-A3B` (`v14-MoE`)**: `105.8 GiB -> 11.03 GiB` active VRAM (`134,936` Q4-KV tokens in 12 GB!), `7.564 / 7.399` PPL (vs `7.739` BF16), `30/30` live HumanEval, `29/30` live GSM8K, `2.33 ms/40L` MoE kernel, live SafeTensors on HuggingFace.
  - **`Qwen/Qwen3.8-27B` (`v14.2`)**: `5.42 GiB` weights / `6.48 GiB` VRAM (`77,275` Q4-KV tokens in 8 GB!), `9.154` 0-train PPL, `71.1 tok/s` L4 `MTP B=5`.
- [ ] **`v14.5` (Shipping in 2–3 Days — Speed & Long-Horizon 12–16 GB Update):**
  - **Qwen4 Native MTP Speculative Decoding** (`250–350+ tok/s` L40S, `110–150+ tok/s` L4 / RTX 4070, `100%` greedy-exact).
  - **Fused Lossless `INT8` (`47 dB`) Hyper-Connections & QSA** (`-0.75 GiB` VRAM -> `~10.2 GiB` total & `+60–80%` faster `B=1`!).
  - **Long-Horizon Context Engine for 12–16 GB Cards** (paged Q4-KV + CPU ShadowKV offload for `135K–300K+` coding & reasoning horizons).
- [ ] **`v15` (70B–120B Consumer Scaling):** Extend `v14` Alternating-Pair Trellis + Fused MoE to 70B dense (`~15.5 GiB` -> RTX 4090) and 100B+ sparse MoE models.

---

## Acknowledgements

- **[Sceeps/entrolut](https://github.com/Sceeps/entrolut):** Core inspiration for extreme sub-2-bit compression, Hadamard pre-conditioning, and Cold-L2 GPU kernel engineering.

## License

Licensed under the [Apache License 2.0](LICENSE).
