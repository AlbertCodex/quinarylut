<div align="center">

# QuinaryLUT v13

**2.16-BPW Zero-Huffman `QTIP-HYB` Bitshift Trellis CUDA Engine, Fused Gated DeltaNet & Lossless Native MTP Speculation for `Qwen/Qwen3.8-27B` on 8 GB GPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM_8.9_(Ada)-76B900.svg?logo=nvidia&logoColor=white)](quinarylut/kernels/csrc/qlut_v13_qtip.cu)
[![HuggingFace Weights](https://img.shields.io/badge/🤗_Weights-Qwen3.8--27B--v13_(6.12_GiB)-FFD21E.svg)](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)
[![HumanEval](https://img.shields.io/badge/HumanEval_Live-30%2F30_(100%25)-10B981.svg)](#live-executable-benchmarks-real-v13-cuda-q4-head-no-think)
[![GSM8K](https://img.shields.io/badge/GSM8K_Live-29%2F30_(96.7%25)-0EA5E9.svg)](#live-executable-benchmarks-real-v13-cuda-q4-head-no-think)
[![Inspired By](https://img.shields.io/badge/Inspired_By-Sceeps%2Fentrolut-475569.svg?logo=github)](https://github.com/Sceeps/entrolut)

*Run a flagship 27B coding model (`50.96 GiB` in BF16) inside **7.55 GiB VRAM** (fits **RTX 4060 8 GB**) with **`100%` live HumanEval**, **`96.7%` live GSM8K**, and **`176–189 tok/s`** end-to-end CUDA-Graph speculative decoding on L40S (`63.2 tok/s` on L4).*

</div>

> **Foundation & Attribution:** QuinaryLUT is an independent open-source engine inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**. Its extreme sub-2-bit compression work on `Qwen3.8-27B` sparked this from-scratch CUDA stack: zero-Huffman `int8x2 __dp4a` QTIP-HYB Bitshift Trellis GEMV, 59x-faster Fused Gated DeltaNet, Zero-Copy GQA FlashDecode, and Native MTP CUDA Graphs.

<p align="center">
  <img src="assets/quinarylut_v13_benchmark.png" alt="QuinaryLUT v13 (QTIP-HYB) vs Native Qwen/Qwen3.8-27B and Standard Quants" width="100%"/>
</p>

---

## Highlights (`v13` Release)

- **Ready-to-Run SafeTensors Weights on HuggingFace:** **[`albert1041/Qwen3.8-27B-QuinaryLUT-v13`](https://huggingface.co/albert1041/Qwen3.8-27B-QuinaryLUT-v13)** — 2 zero-pickle `.safetensors` shards (`6.12 GiB` total, **8.3x compression** from `50.96 GiB` BF16).
- **Fits Consumer 8 GB GPUs (`RTX 4060`):** All 400 linear layers (`24.33B` quantized params) take **`6.12 GiB`** (`2.16 BPW`). Including Q4 `lm_head`, Q4 MTP, 48K ASCII/Code shortlist, `79 MiB` DeltaNet state, and KV cache (`4060` CPU-embed mode), total active VRAM is **`7.55 GiB`**.
- **76x Lower PPL than Standard INT2 + `100%` Live Coding:** `QTIP-HYB` (`L=12, Q=9` Bitshift Trellis + Block-256 Hadamard + `bw=16` Lookahead-LDLQ) drops **0-training PTQ** WikiText-2 PPL from `v11`'s `10.888` to **`9.495`** while shrinking weights by `-200 MiB`. A 1-epoch leak-free BF16 Teacher Top-64 KL scale/norm polish (`18 min` on 1x H100) brings WikiText-2 PPL to **`8.692`** (BF16 head) / **`8.763`** (Q4 head), Code-PPL to **`2.309`**, Math-PPL to **`2.620`**, live executable **HumanEval to `30 / 30 (100.0% pass@1)`**, and live **GSM8K to `29 / 30 (96.7%)`**.
- **100% Custom Zero-HF CUDA-Graph Runtime (`16.6x` Faster than HF Eager):** Eliminates the HuggingFace Python loop completely:
  - **`qlut_v13_qtip.cu`**: Zero-centered `int8x2 __dp4a` QTIP-HYB GEMV (`1 KB` SMEM, lock-free split-K up to 16) hitting **`472 GB/s`** (`97.8%` of L40S physical roofline on `GateUp`) and **`13.48 ms`** across all 220 bulk 27B layers (`B=1`).
  - **`qlut_v12_deltanet.cu`**: Fused Gated DeltaNet recurrent step (**`59x` faster** than Python fallback: `124 ms -> 2.1 ms` across 48 layers) + **Zero-Copy Dynamic-Length GQA FlashDecode** (`49.18 dB`, eliminating `2.21 GB/step` of KV copies).
  - **Live 64-Layer Wall-Clock Throughput:** **`64.9 tok/s`** (`B=1`) -> **`176.1 tok/s`** (`MTP B=8`, **`100%` greedy-exact**) on L40S (`189.3 tok/s` with `v12 SymINT2`), and **`26.6 tok/s`** (`B=1`) -> **`63.2 tok/s`** (`MTP B=5`) on L4 (RTX 4060 proxy).

---

## Headline Quality Results on Full 64-Layer `Qwen/Qwen3.8-27B`

All WikiText-2 perplexities were measured on the **exact same `32 x 512` test split** ([`eval_27b_baselines.py`](quinarylut/pipeline/eval_27b_baselines.py) vs real CUDA evaluator [`eval_27b_v13.py`](quinarylut/pipeline/eval_27b_v13.py)):

| `Qwen/Qwen3.8-27B` Format | Avg BPW | Weight Size | Active VRAM *(4060 mode)* | Fits RTX 4060 (8 GB)? | WikiText-2 PPL *(32x512)* | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native `BF16` (Original)** | `16.00` | `50.96 GiB` | `50.96 GiB` | No *(OOM 4060/4090/L40S)* | **`7.024`** | Full-precision reference |
| Standard `INT4 g128` | `4.13` | `15.1 GiB` | `~15.1 GiB` | No *(OOM 4060)* | `7.245` | 4-bit asymmetric RTN |
| Standard `INT3 g64` | `3.25` | `11.1 GiB` | `~11.1 GiB` | No *(OOM 4060)* | `8.098` | 3-bit asymmetric RTN |
| **QuinaryLUT `v13` + KL (`BF16` head)** | **`2.16`** | **`6.12 GiB`** | `~8.6 GiB` | — | **`8.692`** | **76x lower PPL than INT2** |
| **QuinaryLUT `v13` + KL (`Q4` head)** | **`2.16`** | **`6.12 GiB`** | **`7.55 GiB`** | **Yes (fits RTX 4060!)** | **`8.763`** | **Real CUDA (`+0.071` Q4 delta)** |
| QuinaryLUT `v13` (`0-train` PTQ) | `2.16` | `6.12 GiB` | `7.55 GiB` | Yes | `9.495` | `-1.393` PPL & `-200 MiB` vs `v11` |
| QuinaryLUT `v11` (`0-train` SymINT2) | `2.23` | `6.32 GiB` | `7.22 GiB` | Yes | `10.888` | Previous zero-LUT milestone |
| Standard `INT2 g64` | `2.25` | `7.3 GiB` | `~7.3 GiB` | Yes | `664.487` | Collapsed at same bit budget |

### Live Executable Benchmarks (Real `v13` CUDA, `Q4` Head, No `<think>`)

| Benchmark | Measured Result | Details |
| :--- | :---: | :--- |
| **HumanEval (live Python `exec`, 30 tasks)** | **`30 / 30 (100.0% pass@1)`** | `0` truncated (`512`-tok cap), `28.9 s` total wall-clock on L40S |
| **GSM8K Test (exact numeric match, 30 tasks)** | **`29 / 30 (96.7% acc)`** | `0` truncated (`512`-tok cap), `56.1 s` total wall-clock on L40S |
| **Multi-Domain PPL (`32 x 512`, real CUDA)** | **`Wiki 8.763` \| `Code 2.309` \| `Math 2.620`** | Zero train-test overlap (`WikiText-2 TEST`, `HumanEval`, `GSM8K TEST`) |
| **Live GPU Resident Quantized Weights** | **`6.117 GiB`** | Bit-exact `int8x2 __dp4a` verify (`39.4 dB`); zero worst-layer collapse (`>= 13.72 dB` across all 400 linears) |

---

## Live End-to-End 64-Layer Throughput (CUDA Graphs + Native MTP)

Every throughput figure below is **real wall-clock end-to-end generation** across all **64 layers** (`48` Fused Gated DeltaNet + `16` Zero-Copy GQA Full-Attention + Q4 `lm_head` + Q4 Native MTP + `49,152` ASCII/Code shortlist, [`eval_27b_v13.py`](quinarylut/pipeline/eval_27b_v13.py)):

| Hardware | Mode | Step Latency | Avg Accepted | Live Throughput | Speedup vs HF Eager | Greedy Exact? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA L40S (48 GB)** | HF Eager `B=1` (`v11` baseline) | `~94.3 ms` | `1.00` | `10.6 tok/s` | `1.0x` | Reference |
| **NVIDIA L40S (48 GB)** | **`v13` CUDA Graph `B=1`** | **`15.08 ms`** | `1.00` | **`64.9 tok/s`** | **`6.1x`** | Reference |
| **NVIDIA L40S (48 GB)** | **`v13` Native MTP `B=5`** | `22.90 ms/st` | `3.93` | **`170.4 tok/s`** | **`16.1x`** | **`100%` exact** |
| **NVIDIA L40S (48 GB)** | **`v13` Native MTP `B=8`** | `27.53 ms/st` | `4.88` | **`176.1 tok/s`** | **`16.6x`** | **`100%` exact** |
| **NVIDIA L40S (48 GB)** | `v12` SymINT2 MTP `B=8` *(speed ref)* | `26.2 ms/st` | `4.95` | **`189.3 tok/s`** | **`17.9x`** | **`100%` exact** |
| **NVIDIA L4 (RTX 4060 proxy)** | **`v13` CUDA Graph `B=1`** | **`37.16 ms`** | `1.00` | **`26.6 tok/s`** | `2.5x` vs L40S HF | Reference |
| **NVIDIA L4 (RTX 4060 proxy)** | **`v13` Native MTP `B=5`** | `60.27 ms/st` | `3.83` | **`63.2 tok/s`** | — | — |
| **NVIDIA L4 (RTX 4060 proxy)** | **`v13` Native MTP `B=8`** | `82.73 ms/st` | `4.76` | **`56.9 tok/s`** | — | **`100%` exact** |

### Cold-L2 Kernel Micro-Benchmarks (`qlut_v13_qtip.cu`, All 220 Bulk 27B Matrices = `5.31 GiB`)

| GPU | `B=1` | `B=5` | `B=8` | `B=12` | Peak Roofline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA L40S** *(128 MiB L2 flush)* | **`13.48 ms`** (`422.8 GB/s`) | **`15.48 ms`** | **`16.22 ms`** | **`17.71 ms`** | **`472 GB/s` on `GateUp` (`97.8%` physical SOL)** |

---

## System Architecture

```mermaid
flowchart LR
    X["BF16 Hidden States [B, K]"] --> FWHT["Fused FWHT_256 + INT8 Quant"]
    W["QTIP-HYB Trellis Weights (6.12 GiB, 2.16 BPW)"] --> CS["ld.global.cs + 1 KB SMEM int8x2 LUT"]
    FWHT --> GEMV["Lock-Free Split-K int8x2 __dp4a GEMV (B=1..12)"]
    CS --> GEMV
    GEMV --> DN["48x Fused CUDA Gated DeltaNet (2.1 ms, 59x faster)"]
    GEMV --> FA["16x Zero-Copy GQA FlashDecode (49.2 dB, -2.2 GB/step)"]
    DN --> HEAD["Q4 lm_head + 48K Shortlist + Q4 Native MTP"]
    FA --> HEAD
    HEAD --> GRAPH["Full 64-Layer CUDA Graphs (176 tok/s L40S, 63 tok/s L4)"]
```

### Weight Allocation (`24.33B` Quantized Params -> `6.12 GiB`, `2.16 BPW`)

| Format | BPW | Quantization & Decoding | Layers in `Qwen/Qwen3.8-27B` |
| :--- | :---: | :--- | :--- |
| **`QTIP-HYB` (`L=12, Q=9`)** | **`2.0625`** | 2-bit Bitshift Trellis + 512-entry `int8x2` SMEM LUT + `gk=256` fp16 scales + `FWHT_256` + `bw=16` Lookahead-LDLQ (`+2.12 dB` Gaussian SQNR over scalar 2-bit) | **`90.1%` (`21.91B` params):** 62 bulk MLPs (`L01..L62`), 44 mid DeltaNet `QKVZ`, all 48 DeltaNet `out_proj` |
| **`PackedINT3`** | `3.0625` | `{-7, -5, -3, -1, +1, +3, +5, +7}`, `gk=256`, `fp16` scales | **`9.9%` (`2.42B` params):** 2 edge MLPs (`L00, L63`), all 16 Full-Attention (`QKV + O`), 4 edge DeltaNet `QKV` |

### 8 GB VRAM Serving Budget (`RTX 4060` + 16 GB RAM)

| Component | Active VRAM | Notes |
| :--- | :---: | :--- |
| Quantized Transformer Weights (`v13`) | **`6.12 GiB`** | All 400 linear projections (`QTIP-HYB` + `PackedINT3`) |
| `Q4 lm_head` + `Q4 MTP` + `48K` Shortlist | `~1.05 GiB` | `embed_tokens` stays on CPU in `4060` mode |
| `48x` Gated DeltaNet State + `16x` GQA KV Cache | `~0.38 GiB` | `79 MiB` constant `O(1)` DeltaNet state + paged KV (expandable to 256K via `ShadowKV / Quest`) |
| **Total Active Serving Footprint** | **`7.55 GiB`** | **Fits inside consumer `8 GB` RTX 4060 with headroom** |

---

## Repository Layout

```text
quinarylut/
├── assets/
│   ├── quinarylut_v13_benchmark.png          # 3-panel v13 benchmark figure
│   └── quinarylut_v11_benchmark.png          # Legacy v11 benchmark figure
├── quinarylut/
│   ├── kernels/
│   │   ├── csrc/
│   │   │   ├── qlut_v13_qtip.cu              # v13 int8x2 __dp4a QTIP-HYB Bitshift Trellis GEMV (472 GB/s L40S)
│   │   │   ├── qlut_v12_deltanet.cu          # Fused 48-layer Gated DeltaNet (59x) + Zero-Copy GQA FlashDecode
│   │   │   ├── qlut_v12_q4head.cu            # Lock-free Split-K Q4 lm_head & MTP head GEMV
│   │   │   ├── qlut_v12_gemv.cu              # v12 SymINT2 / PackedINT3 lock-free Split-K GEMV (189.3 tok/s)
│   │   │   └── qlut_v11_gemv.cu              # Legacy v11 zero-SMEM GEMV
│   │   └── ops.py                            # PyTorch CUDA JIT loaders & Python bindings
│   ├── quant/
│   │   ├── gptq_cuda.py                      # Fused CUDA Block-64 GPTQ & Full-Hessian CD kernels
│   │   ├── int2.py / int3.py / hadamard.py   # FWHT_256, SymINT2, PackedINT3 packers
│   │   └── quinary.py / huffman.py / pack.py
│   ├── runtime/
│   │   ├── engine_27b_v13.py                 # Full 64-layer Zero-HF CUDA-Graph + Native MTP v13 runtime
│   │   ├── engine_27b_v12.py                 # Full 64-layer v12 SymINT2 runtime (189.3 tok/s)
│   │   ├── shadow_kv.py                      # 256K Hybrid ShadowKV / Quest paged KV cache
│   │   └── spec_tree.py                      # Lossless MTP + Coding Suffix-Automaton SpecTree
│   ├── pipeline/
│   │   ├── quantize_27b_v13.py               # 64-layer GPU CUDA Viterbi QTIP-HYB PTQ (9.4 min on L40S)
│   │   ├── polish_27b_v13_kl_fast.py         # 1-epoch BF16 Teacher Top-64 KL scale/norm polish (18 min H100)
│   │   ├── eval_27b_v13.py                   # Real-CUDA L40S & L4 speed + Wiki/Code/Math PPL + HumanEval + GSM8K
│   │   ├── eval_27b_baselines.py             # Apples-to-apples BF16 / INT4 / INT3 / INT2 baseline evaluator
│   │   └── polish_27b_v13_pvtuning.py        # Experimental discrete PV-Tuning prototype
│   ├── experiments/                          # Complete ablation suite (QTIP trellis, DeltaNet, Cold-L2, TEAL)
│   └── scripts/
│       ├── export_hf_v13.py                  # SafeTensors shard exporter & HuggingFace Hub uploader
│       └── make_benchmark_chart.py           # Reproducible benchmark figure generator
└── tests/
    ├── test_runtime_cpu.py                   # ShadowKV budget/retrieval & lossless SpecTree tests
    ├── test_pack_cpu.py                      # Packer roundtrip & BPW tests
    └── test_huffman_cpu.py                   # Legacy Huffman roundtrip tests
```

---

## Quickstart

### 1. Local Installation & CPU Verification
```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
python -m unittest discover -s tests -v
```

### 2. Download Pre-Quantized SafeTensors (`6.12 GiB`)
```bash
huggingface-cli download albert1041/Qwen3.8-27B-QuinaryLUT-v13 --local-dir ./qwen38-27b-v13
```

### 3. Reproducible End-to-End Modal Pipeline
Requires [Modal](https://modal.com) configured locally:
```bash
# 1. Quantize all 64 layers of Qwen/Qwen3.8-27B with GPU CUDA Viterbi QTIP-HYB (~9.4 min on L40S)
modal run quinarylut/pipeline/quantize_27b_v13.py

# 2. Optional 1-epoch BF16 Teacher Top-64 KL scale/norm polish (~18 min on 1x H100)
modal run quinarylut/pipeline/polish_27b_v13_kl_fast.py

# 3. Full Real-CUDA Speed + WikiText-2 / Code / Math PPL + Live HumanEval & GSM8K
modal run quinarylut/pipeline/eval_27b_v13.py --gpu L40S --run-quality
modal run quinarylut/pipeline/eval_27b_v13.py --gpu L4

# 4. Cold-L2 220-bulk-matrix QTIP-HYB kernel micro-benchmark
modal run quinarylut/experiments/bench_v13_qtip.py
```

---

## Roadmap (`v14` — Pure-Math & Architecture Wave)

- [x] **`v11`**: Zero-Huffman `[blk, tiles]` `ld.global.cs` GEMV (`98.1%` L4 SOL), `6.32 GiB`, `10.89` PPL (`0-train`)
- [x] **`v12`**: Fused CUDA Gated DeltaNet (`59x`), Zero-Copy GQA FlashDecode (`49.2 dB`), Lock-Free Split-K CUDA Graphs (**`189.3 tok/s`** L40S `100%` exact)
- [x] **`v13`**: `QTIP-HYB` `int8x2 __dp4a` Bitshift Trellis (`472 GB/s` L40S), `6.12 GiB` (`7.55 GiB` total RTX 4060 VRAM), **`8.69/8.76` PPL**, **`30/30 (100%)` HumanEval**, **`29/30 (96.7%)` GSM8K**, **`176.1 tok/s`** L40S / **`63.2 tok/s`** L4, SafeTensors weights on HuggingFace
- [ ] **`v14` Math Shrink (`~4.5–5.0 GiB`, `0-train PPL < 8.0`):** Mixed-rate `1.5–2.5 BPW` sensitivity allocation (`1.5 BPW` on `21 dB` `in_proj_z`/`qkv` & `1.75 BPW` `gate_proj`, `2.5 BPW` on bottleneck `up_proj` & `out_proj`) + higher-dimensional `L=16` trellis / `E8` lattice shaping
- [ ] **`v14` Speed (`300+ tok/s` L40S, `100+ tok/s` RTX 4060):** `QTIP`-quantized MTP head (`~95 MiB`), `16K` top-freq shortlist, and 2-branch MTP Tree Speculation (`avg_acc 6.5–8.0 tok/step`)
- [ ] **70B Scaling:** Extend `QTIP-HYB` + Fused CUDA Graph engine to 70B flagship models (`~15.5 GiB` -> fits single RTX 4090 / 3090 24 GB)

---

## Acknowledgements

- **[Sceeps/entrolut](https://github.com/Sceeps/entrolut):** Core inspiration for extreme sub-2-bit compression of `Qwen3.8-27B`, Hadamard pre-conditioning, and Cold-L2 GPU kernel methodology.

## License

Licensed under the [Apache License 2.0](LICENSE).
