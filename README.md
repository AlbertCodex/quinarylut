<div align="center">

# QuinaryLUT v14.5

**Unified 0.25-BPW Alternating-Pair Bitshift Trellis Quantization, Lossless Qwen4 Native MTP & Long-Horizon CUDA Inference Architecture for Dense & MoE LLMs on Consumer GPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_(Ada)-76B900.svg?logo=nvidia&logoColor=white)](quinarylut/kernels/csrc/qlut_v145_qwen4_ops.cu)
[![HF Qwen4-35B](https://img.shields.io/badge/🤗_Weights-Qwen4--35B--A3B--v14_(10.9_GiB)-10B981.svg)](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)
[![HF Qwen3.8-27B](https://img.shields.io/badge/🤗_Weights-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![HumanEval](https://img.shields.io/badge/HumanEval_Live-30%2F30_(100%25)-10B981.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![GSM8K](https://img.shields.io/badge/GSM8K_Live-30%2F30_(100%25)-0EA5E9.svg)](#flagship-model-releases--verified-real-cuda-benchmarks)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*A from-scratch sub-2.5-bit quantization format and zero-Python CUDA-Graph runtime that runs **57B `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16) inside `11.06 GiB` active VRAM** — **including Native MTP & 32K Q4-KV** (fits **RTX 3060 / 4070 12 GB** with **`144,571`** in-VRAM tokens & **16 GB** cards with **`895,440`** tokens!) — delivering **`296.7 tok/s`** on L40S (**`205.7 tok/s` at 32K context!**) and **`138.3 tok/s`** on L4 (`100%` bit-exact!), **`7.562` WikiText-2 PPL** (vs `7.739` BF16), **`30/30` live HumanEval**, and **`30/30` live GSM8K**.*

</div>

> **Foundation & Attribution:** QuinaryLUT is an independent open-source quantization architecture & CUDA runtime inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**. Its extreme sub-2-bit compression research sparked this from-scratch stack: unified 0.25-BPW Alternating-Pair Bitshift Trellis GEMV/MoE kernels, Fused W8A16 Zero-HBM Hyper-Connections, SHFL-LUT GQA-8x KV-Shared Split-KV Q4 FlashDecode, 100%-Exact Qwen4 Native MTP Speculation, and Zero-VRAM UVA/CPU-PLE execution.

<p align="center">
  <img src="assets/quinarylut_v14_benchmark.png" alt="QuinaryLUT v14.5 Architecture Benchmarks across Qwen4-35B-A3B and Qwen3.8-27B" width="100%"/>
</p>

---

## Highlights (`v14.5` Speed, Native MTP & Long-Horizon 12–16 GB Release)

- **`3.0x` Faster on L40S (`296.7 tok/s`) & `2.6x` Faster on L4 (`138.3 tok/s`) — `100.0%` Bit-Exact:** [`V145EngineQwen4`](quinarylut/runtime/engine_qwen4_35b_v145.py) runs directly on the existing **[`albert1041/Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14)** SafeTensors weights! Pure `B=1` jumps from `52.9 -> 79.3 tok/s` (L4) and `98.6 -> 153.2 tok/s` (L40S), and **100% bit-exact Qwen4 Native MTP** hits **`138.3 tok/s`** on L4 (`300 GB/s`, conservative proxy for RTX 3060 / 4060 Ti / 4070!) and **`296.7 tok/s`** on L40S (`exact=True` on 13/13 domain × batch checks!).
- **Long-Horizon 32K Context in `11.06 GiB` VRAM — `205.7 tok/s` (L40S) / `72.2 tok/s` (L4) & `4/4` NIAH `100% HIT`:** Our new **8x KV-Shared GQA=8 Split-KV Q4 FlashDecode** with warp-register **`__shfl_sync` Lloyd-Max LUT** eliminates constant-cache serialization and cuts KV HBM traffic `8x` — sustaining **`105.6 tok/s` at 16K** and **`72.2 tok/s` at 32K** on L4 (**`205.7 tok/s` at 32K** on L40S!) with **100% passkey recall at 4K, 8K, 16K, and 32K** inside `11.06 GiB` VRAM (fits **12 GB** cards up to **`144,571`** tokens & **16 GB** cards up to **`895,440`** tokens!).
- **Zero Quality Loss — `7.562` PPL, `30/30` Live HumanEval & `30/30` Live GSM8K:** Fused **W8A16** (`int8` weights × exact `bf16` activations, `49.5 dB` SQNR) shrinks the 81x 4-Stream Hyper-Connections, 10x QSA Attention, and 40x Shared Experts by `-725 MiB` while hitting **`7.562` real-CUDA WikiText-2 TEST PPL** (vs `7.739` Native BF16!), **`30/30 (100.0%)` live HumanEval**, **`30/30 (100.0%)` live GSM8K**, and **6/6 zero-drift stateful multi-turn coding/algorithm conversations**!
- **One Unified Architecture for Both Dense & Sparse MoE:** Every quantized matrix — whether a `27B` dense MLP (`Qwen3.8-27B` in **`6.48 GiB` VRAM** on an 8 GB RTX 4060!) or a `256`-expert MoE routed weight (`Qwen4-35B-A3B` in **`11.06 GiB`** on 12 GB cards!) — shares **ONE 2 KB (`Q=10`) SMEM Gaussian codebook** across **7 continuous 0.25-BPW rates (`1.50`–`3.00 BPW`)**.
- **Major Day-1 Architectural Discovery on `Qwen4-35B-A3B`:** Ablating every Qwen4 submodule proved that quantizing *only* the `0.34B` **4-Stream Hyper-Connections** to `Q4-g128` triggers a **`+17.46 PPL` collapse** (`7.664 -> 25.126`). Moving them to **Fused W8A16 (`49.5 dB`)** instead of 4-bit eliminates the cliff completely (`7.562` PPL) while cutting VRAM by half!

---

## QuinaryLUT v14.5 Architecture Deep Dive

Instead of treating low-bit quantization as a post-hoc wrapper around generic `INT4/INT2` kernels, **QuinaryLUT v14.5** co-designs the **information theory**, **bitstream layout**, **SMEM/register CUDA execution**, **speculative drafting**, and **host-GPU memory hierarchy** as a single unified engine.

### End-to-End Execution Pipeline (Dense & Hybrid MoE)

```mermaid
flowchart TB
    subgraph HOST["Zero-VRAM Host Memory (0.00 MiB GPU VRAM)"]
        EMB["Pinned-CPU UVA embed_tokens<br/>(0.95–1.27 GiB | CUDA-Graph Safe | ~10 µs)"]
        PLE["Fast NumPy RAM-Resident 20.5B Layer-1 PLE<br/>(38.15 GiB N-gram Table | ~15 µs/tok | Exact Rollback)"]
    end

    subgraph TRELLIS["Unified 0.25-BPW Alternating-Pair Bitshift Trellis Core"]
        RWF["Offline: Expert-Mass × Hessian / Global Fisher RWF<br/>Allocates 7 Rates: 1.50 / 1.75 / 2.00 / 2.25 / 2.50 / 2.75 / 3.00 BPW"]
        CB["Shared 2 KB SMEM Gaussian Codebook (Q=10, 1024 × int8x2)<br/>1 Table Serves ALL 7 Rates & ALL Dense + MoE Layers"]
        DP4A["Zero-Branch constexpr RQ + L2-Cached B>1 MoE Kernel<br/>qlut_v14_alt.cu & qlut_v14_moe.cu (2.33 ms / 40L L40S)"]
    end

    subgraph FUSED["v14.5 Fused W8A16 + SHFL-LUT Long-Horizon CUDA Stack"]
        HC["Zero-HBM Fused W8A16 4-Stream Hyper-Connections (49.5 dB)<br/>Grouped RMSNorm + Down/Inj + Permuted Up/Mix + In-Place Add"]
        DN["30x Fused Gated DeltaNet + Exact 1-Launch Rollback<br/>(sigmoid for Qwen4 / silu for Qwen3.8 | 100% Bit-Exact)"]
        QSA["1-Launch QSA Prep + 8x KV-Shared SHFL-LUT Split-KV Q4 FlashDecode<br/>(5.59 KB/tok -> 145K in 12 GB / 895K in 16 GB | 206 tok/s @ 32K!)"]
    end

    subgraph SPEC["100% Bit-Exact Speculative Decoding"]
        MTP["Qwen4 Native MTP (0.47 GiB: Q4-g32 256E MoE + W8A16 HC/QSA)<br/>Zero-Copy 64K Shortlist lm_head (0.07 ms) + Graphed KV Sync"]
        VERIFY["Full 248K Q4 lm_head Verify CUDA Graph (B=3/4)<br/>100% Identical Output to B=1 (138 tok/s L4 / 297 tok/s L40S!)"]
    end

    EMB --> FUSED
    PLE --> FUSED
    RWF --> DP4A
    CB --> DP4A
    FUSED <--> DP4A
    FUSED --> MTP
    MTP --> VERIFY
```

---

### Architectural Innovations & Exact Measured Impact

Every architectural pillar in `v14.5` was validated through controlled unit tests (`41–171 dB` SQNR) and real-CUDA end-to-end benchmarks:

| Architectural Feature | Engineering Mechanism | Exact Verified Impact |
| :--- | :--- | :--- |
| **1. Unified 0.25-BPW Alternating-Pair Bitshift Trellis + L2-Cached `B>1` MoE**<br>[`qlut_v14_alt.cu`](quinarylut/kernels/csrc/qlut_v14_alt.cu), [`qlut_v14_moe.cu`](quinarylut/kernels/csrc/qlut_v14_moe.cu) | Quantizes 4-weight blocks as alternating pairs (`RQ ∈ {6..12}` -> `1.50`–`3.00 BPW` in `0.25-BPW` steps) sharing **ONE `2 KB` (`Q=10`) SMEM LUT**. Zero-Perm `W_down` folds intermediate sort into `W_gate_up`; `B > 1` switches `ld.global.cs -> __ldg` so hot experts hit the `48–96 MiB` L2 cache. | **`2.33 ms` across all 40 256-expert layers** on L40S (`38.0 dB` SwiGLU SQNR); shrinks `Qwen3.8-27B` **`-715 MiB`** (`6.12 -> 5.42 GiB`) while improving 0-train PPL **`9.495 -> 9.154`**! |
| **2. Zero-HBM Fused W8A16 Hyper-Connections, QSA & Shared Experts**<br>[`qlut_v145_qwen4_ops.cu`](quinarylut/kernels/csrc/qlut_v145_qwen4_ops.cu) | Replaces `1.45 GiB` eager BF16 aux matrices & `~1,500` PyTorch micro-kernels with Lock-Free Split-K `W8A16` (`int8` weights × exact `bf16` acts, `49.5 dB` SQNR), fused `[260, 8192]` `Down+Inject`, permuted `[2048, 4, 256]` **Zero-HBM `Up+Mix`** (never writes `[B, 8192]` to HBM!), and 1-launch Top-8 Router (`124 dB`). | **`-725 MiB` VRAM**, **`+50%` faster pure `B=1`** (`52.9 -> 79.3 tok/s` L4, `98.6 -> 153.2 tok/s` L40S), and **ZERO quality loss** (`7.562` PPL vs `7.564` BF16 aux; **`30/30` HE & `30/30` GSM8K**)! |
| **3. 8x KV-Shared GQA=8 Split-KV Q4 FlashDecode with `__shfl_sync` Register LUT**<br>[`qlut_v145_qwen4_ops.cu`](quinarylut/kernels/csrc/qlut_v145_qwen4_ops.cu), [`qlut_v14_runtime.cu`](quinarylut/kernels/csrc/qlut_v14_runtime.cu) | Maps all 8 Q-heads per KV-head onto 8 warps in one CTA sharing a single coalesced Q4-KV load via `2.1 KB` SMEM (`8x` less KV HBM traffic!), and keeps the 16-entry Gaussian Lloyd-Max codebook in warp registers via **`__shfl_sync`** (zero constant-cache serialization!). | **`2.49x` faster at 32K context** on L4 (`29.0 -> 72.2 tok/s`), **`105.6 tok/s` at 16K** on L4, **`205.7 tok/s` at 32K** on L40S, **`4/4` 100% NIAH passkey recall**, fitting **`144,571` tokens in 12 GB** / **`895,440` in 16 GB**! |
| **4. 100% Bit-Exact Qwen4 Native MTP Speculative Decoding**<br>[`engine_qwen4_35b_v145.py`](quinarylut/runtime/engine_qwen4_35b_v145.py) | Wires Qwen4's native 4-stream MTP head (`fc_hidden(grouped_norm(h4)) + fc_embedding(norm(emb))` -> 1-layer QSA + `Q4-g32` 256E MoE, **`482 MiB`** total) with Zero-Copy `64K` Shortlist `Q4 lm_head`, CUDA-Graphed MTP KV sync, exact 1-launch 30L DeltaNet replay & PLE Conv1D rollback, and deterministic `v145_bf16_gemv_exact`. | **`90–93%` step-1 target match**; **`296.7 tok/s`** L40S (**`3.0x`** vs Day-1!) and **`138.3 tok/s`** L4 (**`2.6x`** vs Day-1!) with **`100.0%` bit-exact** (`exact=True` on 13/13 checks)! |
| **5. Expert-Mass × Output-Energy & Global Fisher Shannon RWF**<br>[`quantize_qwen4_35b_v14.py`](quinarylut/pipeline/quantize_qwen4_35b_v14.py) | Allocates `1.50–3.00 BPW` per expert/block using routing mass $p_e^{0.45}$, cross-expert Hessian output energy $\|W_{e,b}\|^2 H_{e,b}$, `1.35x` `W_down` priority, and Full-Hessian (`gamma=1.0`, `damp=0.05`) Lookahead-LDLQ. | **`+5.6 to +7.1 dB` `W_down` SQNR gain** at zero extra VRAM; `8.095` 0-train PPL (`+0.356` from BF16!) -> **`7.562` / `7.399`** after 12-step (`~2.2 min` H100) leak-free balanced KL polish (`0.00 B` extra VRAM). |
| **6. Zero-VRAM Host Memory (UVA Embed + Fast NumPy 20.5B CPU PLE)**<br>[`engine_qwen4_35b_v145.py`](quinarylut/runtime/engine_qwen4_35b_v145.py) | `embed_tokens` stays in pinned CPU RAM via CUDA-Graph-safe UVA (`0.00 MiB` GPU VRAM); `38.15 GiB` 20.5B Layer-1 PLE stays in local CPU RAM with direct NumPy `uint16` memcpy (`~15 µs/tok` vs `151 µs` PyTorch!). | Saves **`~40 GiB` GPU VRAM** (`0.00 MiB` on GPU!), enables **57B + Native MTP + 32K Q4-KV inside `11.06 GiB`** on 12 GB consumer cards! |

---

### Inside the Bitstream: How One 2 KB Codebook Powers All 7 Rates (`1.50`–`3.00 BPW`)

Every 256-weight input group is pre-conditioned by an orthogonal **Block-256 Fast Walsh-Hadamard Transform (`FWHT_256`)**, turning heavy-tailed weights into near-i.i.d. Gaussians. Consecutive 4-weight blocks are encoded as an **alternating bitshift pair** `(b_even, b_odd)` whose sum `RQ = b_even + b_odd ∈ {6, 7, 8, 9, 10, 11, 12}` directly selects the exact bit-rate in **0.25-BPW** increments:

```text
Rate (BPW)  │ RQ (bits/4w) │ Pair (b_even, b_odd) │ Shared SMEM LUT │ Tile Layout (per 256 weights)
────────────┼──────────────┼──────────────────────┼─────────────────┼──────────────────────────────────────────────
 1.50 BPW   │   6 bits     │       (3, 3)         │  SAME 2 KB LUT  │  6 × uint64 bitstream + int8 micro-scales
 1.75 BPW   │   7 bits     │       (4, 3)         │  SAME 2 KB LUT  │  7 × uint64 bitstream + int8 micro-scales
 2.00 BPW   │   8 bits     │       (4, 4)         │  SAME 2 KB LUT  │  8 × uint64 bitstream + int8 micro-scales
 2.25 BPW   │   9 bits     │       (5, 4)         │  SAME 2 KB LUT  │  9 × uint64 bitstream + int8 micro-scales
 2.50 BPW   │   10 bits    │       (5, 5)         │  SAME 2 KB LUT  │ 10 × uint64 bitstream + int8 micro-scales
 2.75 BPW   │   11 bits    │       (6, 5)         │  SAME 2 KB LUT  │ 11 × uint64 bitstream + int8 micro-scales
 3.00 BPW   │   12 bits    │       (6, 6)         │  SAME 2 KB LUT  │ 12 × uint64 bitstream + int8 micro-scales

Inner-loop decode (zero branches, 100% register-resident, 2 weights per 1 SMEM read):
  state = ((state << b_even) | bits_even) & 1023;  int16 w01 = smem_cb_q10[state];  // 2× int8 packed
  state = ((state << b_odd ) | bits_odd ) & 1023;  int16 w23 = smem_cb_q10[state];  // 2× int8 packed
  acc   = __dp4a(pack_i8x4(w01, w23), x_i8x4, acc);                                 // 4 MACs in 1 instruction!
```

### Consumer GPU VRAM Architecture (`12–16 GB` for 57B MoE + MTP / `8 GB` for 27B Dense)

| Memory Component | `Qwen4-35B-A3B` (`v14.5 + Native MTP`, 57B) | `Qwen3.8-27B` (`v14.2`, 27B) |
| :--- | :---: | :---: |
| **Quantized Trellis Weights** | **`8.726 GiB`** (`32.21B` routed MoE @ `~2.28 BPW`) | **`5.420 GiB`** (`24.33B` dense @ `~1.85 BPW`) |
| **`Q4-g128` Non-Expert & `lm_head`** | `0.728 GiB` (`30x` DeltaNet + Zero-Copy `64K` `lm_head`) | `~0.85 GiB` (`Q4 lm_head` + `Q4 MTP` + shortlist) |
| **Fused `W8A16` Sensitive Pathways** | **`0.692 GiB`** (`81x` HC, `10x` QSA, `40x` Shared — `-725 MiB`!) | `~0.10 GiB` (Norms, DeltaNet scalars) |
| **Native MTP Speculative Head** | **`0.471 GiB`** (`Q4-g32` 256E MoE + `W8A16` HC/QSA) | Included above |
| **`embed_tokens` + `20.5B` Layer-1 PLE** | **`0.000 GiB` GPU** *(UVA Pinned RAM + Fast NumPy CPU RAM)* | **`0.000 GiB` GPU** *(UVA Pinned RAM)* |
| **Post-All-Graphs Active VRAM (w/ 32K Q4-KV)** | **`11.060 GiB`** *(fits **RTX 3060 / 4070 12 GB**!)* | **`6.484 GiB`** *(fits **RTX 4060 8 GB**!)* |
| **Max In-VRAM Q4-KV Context (12 GB / 16 GB / 8 GB)** | **`144,571` (12 GB)** \| **`895,440` (16 GB)** | **`77,275` (8 GB RTX 4060)** |

---

## Flagship Model Releases & Verified Real-CUDA Benchmarks

Every number below is **exact live execution** on real NVIDIA CUDA GPUs (`L4` & `L40S`) — zero fake-quant approximations, zero train-test contamination.

### 1. `Qwen/Qwen4-35B-A3B` — `QuinaryLUT v14.5` (57B MoE + Native MTP + Long-Horizon)

- **HuggingFace SafeTensors:** [`albert1041/Qwen4-35B-A3B-QuinaryLUT-v14`](https://huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v14) (`10.95 GiB`, 3 clean `.safetensors` shards — directly compatible with `V145EngineQwen4`!)
- **Evaluator:** [`eval_qwen4_35b_v145.py`](quinarylut/pipeline/eval_qwen4_35b_v145.py) running standalone [`V145EngineQwen4`](quinarylut/runtime/engine_qwen4_35b_v145.py)

#### Quality Benchmarks (Real CUDA Execution)

| Configuration | Active VRAM | Fits 12 GB GPU? | WikiText-2 TEST (`32x512`) | Code-PPL (HE) | Math-PPL (GSM) | Live HumanEval (30) | Live GSM8K (30) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `BF16` (`Qwen/Qwen4-35B-A3B`)** | `105.80 GiB` | No *(needs 2x H100)* | **`7.739`** | — | — | — | — |
| `QuinaryLUT v14-MoE` (`0-train`, `BF16` head) | `11.75 GiB` | Tight | `8.095` *(+0.356)* | — | — | — | — |
| `QuinaryLUT v14-MoE` (`0-train`, `Q4` head) | `11.03 GiB` | Yes | `8.392` | `1.491` | `2.103` | `30/30 (100.0%)` | `29/30 (96.7%)` |
| `QuinaryLUT v14 + KL` (`BF16` aux, `BF16` head) | `11.75 GiB` | Tight | **`7.399`** | — | — | — | — |
| **`QuinaryLUT v14.5` (`W8A16` + MTP + `Q4` head)** | **`11.06 GiB`** *(w/ 32K KV!)* | **Yes (145K KV!)** | **`7.562`** | **`1.459`** | **`1.973`** | **`30/30 (100.0%)`** | **`30/30 (100.0%)`** |

*Transparency note:* The optional 12-step H100 polish (`~2.2 min`, `0.00 B` extra VRAM) optimizes `0.95 × Top-64 BF16-Teacher KL + 0.05 × CE` on a balanced leak-free training mix (`50% WikiText-2 TRAIN + 25% MBPP TRAIN + 25% GSM8K TRAIN`, zero test overlap). The `0.05 CE` term provides slight Wiki formatting alignment on top of true quantization recovery, while independently improving out-of-distribution Code-PPL (`1.491 -> 1.459`), Math-PPL (`2.103 -> 1.973`), and live GSM8K (`29/30 -> 30/30`). Q4-KV vs BF16-KV A/B delta (`8x512`): **`-0.037 PPL`**.

#### Live End-to-End `v14.5` Speed (`100.0%` Bit-Exact Greedy across Coding, Math & Prose!)

| Hardware *(Consumer GPU Bandwidth Equivalent)* | Mode | Coding | Math | Prose | Step Latency | Greedy Exact? | Speedup vs Day-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA L4 (`300 GB/s`, 72W)**<br>*`~RTX 4060 Ti 16 GB (288 GB/s)`; RTX 3060 12 GB (`360 GB/s`) is `+20%` & RTX 4070 12 GB (`504 GB/s`) is `+68%` higher!* | Day-1 `v14` `B=1` Graph | `52.9 tok/s` | — | — | `18.45 ms` | Reference | `1.00x` |
| **NVIDIA L4 (`300 GB/s`, 72W)** | **`v14.5` `W8A16` `B=1` Graph** | `77.5 tok/s` | `78.7 tok/s` | **`79.3 tok/s`** | **`12.63 ms`** | Reference | **`1.50x`** |
| **NVIDIA L4 (`300 GB/s`, 72W)** | **`v14.5` Native MTP `B=3` (`dk=2`)** | **`138.3 tok/s`** | **`135.8 tok/s`** | **`117.4 tok/s`** | `17.7 ms` *(acc 2.48)* | **`100%` exact** | **`2.61x`** |
| **NVIDIA L4 (`300 GB/s`, 72W)** | `v14.5` Native MTP `B=4` (`dk=3`) | `126.4 tok/s` | `123.8 tok/s` | `106.1 tok/s` | `20.4 ms` *(acc 2.61)* | **`100%` exact** | `2.39x` |
| **NVIDIA L40S (`864 GB/s`)**<br>*Workstation proxy (`~RTX 4090 1008 GB/s` class)* | Day-1 `v14` `B=1` Graph | `98.6 tok/s` | — | — | `9.76 ms` | Reference | `1.00x` |
| **NVIDIA L40S (`864 GB/s`)** | **`v14.5` `W8A16` `B=1` Graph** | `147.4 tok/s` | `152.1 tok/s` | **`153.2 tok/s`** | **`6.53 ms`** | Reference | **`1.55x`** |
| **NVIDIA L40S (`864 GB/s`)** | **`v14.5` Native MTP `B=3` (`dk=2`)** | `288.5 tok/s` | **`296.7 tok/s`** | **`256.5 tok/s`** | `8.12 ms` *(acc 2.41)* | **`100%` exact** | **`3.01x`** |
| **NVIDIA L40S (`864 GB/s`)** | **`v14.5` Native MTP `B=4` (`dk=3`)** | **`295.0 tok/s`** | `289.2 tok/s` | `253.1 tok/s` | `8.98 ms` *(acc 2.65)* | **`100%` exact** | **`2.99x`** |

#### Long-Horizon 4K–32K Needle-in-a-Haystack & 6-Turn Stateful Multi-Turn (All Inside `11.06 GiB` VRAM!)

| Long-Horizon Context | Passkey Recall (NIAH) | Active GPU VRAM | **L4 (`300 GB/s`)** Decode / Prefill | **L40S (`864 GB/s`)** Decode / Prefill |
| :--- | :---: | :---: | :---: | :---: |
| **4,067 tokens** | **`100% HIT`** (`QLUT-4096-7391`) | **`11.06 GiB`** | **`111.9`** / `332.8 tok/s` | **`237.9`** / `862.9 tok/s` |
| **8,163 tokens** | **`100% HIT`** (`QLUT-8192-7391`) | **`11.06 GiB`** | **`110.3`** / `325.2 tok/s` | **`236.2`** / `878.4 tok/s` |
| **16,356 tokens** | **`100% HIT`** (`QLUT-16384-7391`) | **`11.06 GiB`** | **`105.6`** / `295.6 tok/s` | **`208.6`** / `818.3 tok/s` |
| **31,972 tokens** | **`100% HIT`** (`QLUT-32000-7391`) | **`11.06 GiB`** | **`72.2`** / `240.3 tok/s` | **`205.7`** / `701.8 tok/s` |
| **6-Turn Stateful Coding Dialog** *(1,323–1,359 tok)* | **`6 / 6` Zero-Drift + Exact Recall** | **`11.06 GiB`** | **`103.6 – 135.4 tok/s`** | **`224.3 – 294.4 tok/s`** |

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
│   ├── quinarylut_v14_benchmark.png          # 3-panel v14.5 clean light hero benchmark
│   └── quinarylut_v13_benchmark.png          # Legacy v13 benchmark figure
├── quinarylut/
│   ├── kernels/
│   │   ├── csrc/
│   │   │   ├── qlut_v145_qwen4_ops.cu        # v14.5 Fused W8A16 HC/QSA/Shared, 1-Launch Router, SHFL-LUT GQA-8x SplitKV, Q4-g32 MTP MoE
│   │   │   ├── qlut_v14_moe.cu               # Fused Top-8 0.25-BPW Alternating-Pair Trellis MoE (L2-cached B>1, 2.33 ms/40L L40S)
│   │   │   ├── qlut_v14_alt.cu               # Unified 7-rate (1.50–3.00 BPW) 2 KB SMEM Q=10 Dense GEMV
│   │   │   ├── qlut_v14_runtime.cu           # Exact/Reversible DeltaNet (sigmoid+silu) & SHFL-LUT Q4-KV FlashDecode
│   │   │   ├── qlut_v13_qtip.cu              # v13 QTIP-HYB int8x2 __dp4a GEMV (472 GB/s L40S)
│   │   │   ├── qlut_v12_deltanet.cu          # Fused Gated DeltaNet + Zero-Copy GQA FlashDecode
│   │   │   └── qlut_v12_q4head.cu            # Lock-free Split-K Q4-g128 GEMV (B=1..12, DeltaNet & lm_head)
│   │   └── ops.py                            # Direct .so cached CUDA extension loaders + GPU W8/Q4/MoE packers
│   ├── runtime/
│   │   ├── engine_qwen4_35b_v145.py          # Flagship v14.5 W8A16 + 100%-Exact Qwen4 Native MTP + Long-Horizon Multi-Turn Engine
│   │   ├── engine_qwen4_35b_v14.py           # Day-1 v14 BF16-aux standalone Qwen4 engine
│   │   ├── engine_27b_v14.py                 # Zero-HF Qwen3.8-27B v14.2 CUDA-Graph + Native MTP engine (71.1 tok/s L4)
│   │   ├── engine_27b_v13.py                 # v13 64-layer CUDA-Graph + Native MTP engine (176.1 tok/s L40S)
│   │   ├── shadow_kv.py                      # 256K Hybrid ShadowKV / Quest paged KV cache
│   │   └── spec_tree.py                      # Lossless MTP + Coding Suffix-Automaton SpecTree
│   ├── pipeline/
│   │   ├── quantize_qwen4_35b_v14.py         # 40-layer Qwen4-35B-A3B Expert-Mass×Energy RWF PTQ (~8 min L40S)
│   │   ├── polish_qwen4_35b_kl.py            # Fast 12-step H100 Top-64 KL continuous scale/norm/HC polish (~2.2 min)
│   │   ├── eval_qwen4_35b_v145.py            # v14.5 Real-CUDA L4/L40S speed, 100%-exact MTP, 6-turn, 32K NIAH & quality suite
│   │   ├── export_qwen4_hf.py                # Zero-pickle sharded SafeTensors exporter & HF Hub uploader ($0 CPU)
│   │   └── quantize_27b_v14_fisher.py        # 64-layer Qwen3.8-27B Global Fisher Shannon RWF PTQ (5.42 GiB)
│   ├── experiments/                          # Full ablation & profiling suite
│   └── scripts/
│       └── make_benchmark_chart_v14.py       # Reproducible v14.5 hero benchmark figure generator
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
# Flagship MoE: Qwen4-35B-A3B (10.95 GiB weights -> runs on v14.5 inside 11.06 GiB VRAM with MTP + 32K Q4-KV!)
huggingface-cli download albert1041/Qwen4-35B-A3B-QuinaryLUT-v14 --local-dir ./qwen4-35b-v14

# Flagship Dense: Qwen3.8-27B (6.12 GiB weights -> fits 8 GB RTX 4060!)
huggingface-cli download albert1041/Qwen3.8-27B-QuinaryLUT-v13 --local-dir ./qwen38-27b-v13
```

### 3. Reproducible End-to-End Modal Pipeline (`Qwen4-35B-A3B` `v14.5`)
Requires [Modal](https://modal.com) configured locally:
```bash
# 1. Quantize all 40 layers (32.21B routed MoE @ ~2.28 BPW, ~8 min on L40S)
modal run quinarylut/pipeline/quantize_qwen4_35b_v14.py

# 2. Optional 12-step H100 Top-64 KL scale/norm/HC polish (~2.2 min effective, 0 extra VRAM)
modal run quinarylut/pipeline/polish_qwen4_35b_kl.py

# 3. Full v14.5 Real-CUDA Suite: Kernel unit tests + B=1 & 100%-Exact Native MTP + 6-Turn + 32K NIAH + PPL/HE/GSM8K
modal run quinarylut/pipeline/eval_qwen4_35b_v145.py --gpu L4 --mode full --max-seq-len 32768
modal run quinarylut/pipeline/eval_qwen4_35b_v145.py --gpu L40S --mode speed_and_stress --max-seq-len 32768
```

---

## Roadmap

- [x] **`v11`–`v13`**: Zero-Huffman `ld.global.cs` GEMV (`98.1%` SOL), Fused Gated DeltaNet (`59x`), `QTIP-HYB` `int8x2 __dp4a` Bitshift Trellis (`472 GB/s`), Native MTP CUDA Graphs (`176.1 tok/s` L40S), `Qwen3.8-27B` SafeTensors on HuggingFace.
- [x] **`v14`**: Unified 7-rate `0.25-BPW` Alternating-Pair Bitshift Trellis sharing ONE `2 KB` `Q=10` SMEM LUT (`qlut_v14_alt.cu`, `qlut_v14_moe.cu`), Day-1 `Qwen4-35B-A3B` SafeTensors (`10.95 GiB`), `Qwen3.8-27B v14.2` (`5.42 GiB` / `6.48 GiB` VRAM).
- [x] **`v14.5` (Current Release — Speed, Native MTP & Long-Horizon 12–16 GB):**
  - **100% Bit-Exact Qwen4 Native MTP Speculative Decoding:** **`296.7 tok/s`** on L40S (`3.0x`) & **`138.3 tok/s`** on L4 (`2.6x`), `exact=True` on 13/13 checks!
  - **Fused W8A16 Zero-HBM Hyper-Connections, QSA & Shared Experts:** `-725 MiB` VRAM, `+50%` faster `B=1` (`79.3` L4 / `153.2` L40S), **`7.562` PPL**, **`30/30` live HumanEval**, **`30/30` live GSM8K**.
  - **Long-Horizon 12–16 GB Engine:** 8x KV-Shared `SHFL-LUT` Split-KV Q4 FlashDecode -> **`205.7 tok/s` at 32K** (L40S) / **`72.2 tok/s` at 32K** (L4), `4/4` 100% NIAH passkey recall, `6/6` stateful multi-turn, up to **`145K` tokens in 12 GB / `895K` in 16 GB**!
- [ ] **`v15` (70B–120B Consumer Scaling & OpenAI-Compatible Serving):** Extend `v14.5` Alternating-Pair Trellis + Fused MoE + Native MTP to 70B dense (`~15.5 GiB` -> RTX 4090) and 100B+ sparse MoE models, plus drop-in OpenAI-compatible local server.

---

## Acknowledgements

- **[Sceeps/entrolut](https://github.com/Sceeps/entrolut):** Core inspiration for extreme sub-2-bit compression, Hadamard pre-conditioning, and Cold-L2 GPU kernel engineering.

## License

Licensed under the [Apache License 2.0](LICENSE).
