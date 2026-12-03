# QuinaryLUT v11 (WIP)

**Zero-Huffman, Zero-LUT 2.23-BPW CUDA Quantization, 256K Hybrid ShadowKV, and Lossless `B=1..12` Speculative Tree Inference for `Qwen/Qwen3.8-27B` on 8 GB Consumer GPUs**

> **Foundation & Inspiration:** QuinaryLUT is built on and directly inspired by **[Sceeps/entrolut](https://github.com/Sceeps/entrolut)**. Its extreme compression work on `Qwen3.8-27B` (sub-1-BPW ternary quantization, Hadamard transforms, and L40S Cold-L2 GEMV methodology) motivated this project's push toward higher zero-training PTQ quality, zero-LUT/zero-Huffman memory-roofline CUDA kernels, and 256K serving within an 8 GB VRAM budget.

![QuinaryLUT v11 Interim Benchmark](assets/quinarylut_v11_benchmark.png)

---

## Status (Interim Public WIP Release)

- **Kernels (`v11`):** 5/5 bit-exact verified on NVIDIA L4 and L40S (`42.06–43.01 dB` SQNR, `cos = 0.99997+`) across `B = 1, 5, 8, 12` and non-aligned shapes, reaching **`189.0 GB/s`** on L4 (**`98.1%`** of L4's `192.6 GB/s` physical `uint4` HBM roofline).
- **Pre-Distillation PTQ (`Qwen3-1.7B` controlled ablation, 0 training steps):** **`33.2` WikiText-2 PPL** (`244x` lower PPL than EntroLUT's `8,103.6` baseline at 0 distillation steps).
- **`Qwen/Qwen3.8-27B` Status:**
  - Earlier `v7` PTQ (0 distillation steps) already achieved **`28.73` WikiText-2 PPL** on `Qwen3.8-27B` (vs EntroLUT's `936.0` pre-distill / `23.21` post-`$16` distillation — `32.6x` lower pre-distill PPL).
  - Full 64-layer **`v11` PTQ of `Qwen3.8-27B`** is currently running on Modal L4 (live layers showing `13.5–21.6 dB` weight SQNR across all modules, `+6–7 dB` over `v7`). Full `v11` 27B WikiText-2 PPL, HumanEval, and GSM8K results will be published in the next update (strictly pre-distillation first, before a short final A100 polish).

---

## Target Model & Format (`Qwen/Qwen3.8-27B`)

`Qwen/Qwen3.8-27B` has **64 layers** (**48 Gated DeltaNet** `O(1)` linear-attention layers + **16 Full-Attention** layers) totaling **400 quantized linear layers** (`24.33B` quantized linear parameters).

QuinaryLUT `v11` eliminates Huffman bitstreams, shared-memory LUTs, and `__syncthreads()` barriers in favor of two hardware-aligned formats:

| Format | Bit-Width | Configuration | Assigned Layers in `Qwen3.8-27B` |
| :--- | :---: | :--- | :--- |
| **`SymINT2`** | `2.128 BPW` | Symmetric 4-level `{-3,-1,+1,+3}`, `gk=64`, double-quantized `u8` scales | 62 bulk MLPs (`L1..L62`), 42 mid DeltaNet `QKVZ`, 48 DeltaNet `out_proj` |
| **`PackedINT3`** | `3.062 BPW` | Symmetric 8-level `{-7,-5,-3,-1,+1,+3,+5,+7}`, `gk=256`, `fp16` scales | 2 edge MLPs (`L0, L63`), all 16 Full-Attention layers (`QKV + O`), 6 edge DeltaNet `QKVZ` (`L1, L2, L4, L60, L61, L62`) |

- **Exact 400-linear quantized weight size:** **`6.32 GiB`** (`6.79 GB` decimal; **`2.23 BPW`** average across `24.33B` quantized linear parameters).

### Active Serving VRAM (`Qwen3.8-27B`)

| Configuration | Active Serving VRAM | Weight Size | Fits RTX 4060 (8 GB)? |
| :--- | :---: | :---: | :---: |
| `BF16` | `50.96 GiB` | `~45.3 GiB` (linear) | No (OOM on 4060 / 4090 / L40S) |
| `INT4 NF4` | `16.72 GiB` | — | No (OOM on RTX 4060 8 GB) |
| `EntroLUT 0.84 BPW` | `6.12 GiB` | `2.37 GiB` | Yes |
| **`QuinaryLUT v11 (2.23 BPW)`** | **`7.22 GiB`** | **`6.32 GiB`** | **Yes (`0.78 GiB` free for 256K ShadowKV)** |

The `7.22 GiB` serving footprint includes `6.32 GiB` quantized linear weights + `~0.90 GiB` Q4 `lm_head` + Q4 MTP + `79 MiB` DeltaNet constant state, leaving **`0.78 GiB` VRAM** for the **256K Hybrid `ShadowKV / Quest` Paged KV Cache** (`49K` Q4 or `90K` Q2 hot tokens in VRAM + `32 MiB` Quest landmark index + `4.06 GiB` Q4 256K archive in 16 GB system RAM).

---

## Cold-L2 Kernel Benchmarks (All 400 Linear Layers of `Qwen3.8-27B`)

All measurements use a **128 MiB L2 flush** before each timed iteration to guarantee cold-L2 HBM/GDDR6 timing (flushing even L40S's 96 MB L2).

### NVIDIA L40S (`864 GB/s` — Apples-to-Apples vs `Sceeps/entrolut`)

| Method | `B=1` Decode | `B=5` MTP (`k=4`) | `B=8` Coding Tree | `B=12` Coding Tree | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cuBLAS BF16` | `76.9 ms` | `90.9 ms` | — | — | Baseline |
| `W4A16 Triton` *(EntroLUT L40S ref)* | `27.3 ms` | `63.2 ms` | — | — | Standard 4-bit reference |
| `EntroLUT 0.84 BPW` *(Sceeps/entrolut L40S ref)* | `10.3 ms` | `15.5 ms` (`1.50x B=1`) | — | — | `0.84 BPW` |
| **`QuinaryLUT v11` (measured)** | **`17.3 ms`** | **`18.1 ms` (`1.05x B=1`)** | **`20.1 ms` (`1.16x B=1`)** | **`21.8 ms` (`1.26x B=1`)** | **`4.44x` BF16 at `B=1`; `3.49x` W4A16 at `B=5`** |

- At `B=1` on L40S: `GateUp_INT3` reaches **`490.0 GB/s`** and `GateUp_INT2` reaches **`445.3 GB/s`**.
- At `B=5`, `v11` (`18.1 ms`) is only `2.6 ms` behind `EntroLUT` (`15.5 ms`) at `2.65x` the bit-width precision, and projects **`~157 tok/s`** (@ 3.2 tok/step), scaling to **`~220 tok/s`** at `B=8` (@ 5.0 tok/step) and **`~282 tok/s`** at `B=12` (@ 7.0 tok/step).

### NVIDIA L4 (`300 GB/s`, SM 8.9 — RTX 4060 `272 GB/s` Proxy)

| Method | `B=1` Decode | `B=5` MTP (`k=4`) | `B=8` Coding Tree | `B=12` Coding Tree | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cuBLAS BF16` | `203.1 ms` | `231.2 ms` | — | — | Baseline |
| **`QuinaryLUT v11` (measured)** | **`40.0 ms`** | **`41.9 ms` (`1.05x B=1`)** | **`44.2 ms` (`1.10x B=1`)** | **`48.7 ms` (`1.22x B=1`)** | **`5.07x` BF16 at `B=1`** |

- `GateUp_INT2_gk64` reaches **`189.0 GB/s`** (**`98.1%`** of L4's `192.6 GB/s` physical `uint4` HBM roofline) and shows **`1.01x`** scaling at `B=5` and `B=8`.
- Throughput projections on L4: **`~23.8 tok/s`** (`B=1`), **`~71.2 tok/s`** (`B=5` @ 3.2 tok/step), **`~105.0 tok/s`** (`B=8` @ 5.0 tok/step), **`~133.4 tok/s`** (`B=12` @ 7.0 tok/step).

*(Note: All `tok/s` figures above are projections from exact 400-layer Cold-L2 GEMV sums using measured `B=1..12` scaling and target MTP/tree acceptance rates; end-to-end 27B runtime numbers will follow once full 27B `v11` PTQ finishes.)*

---

## Pre-Distillation PTQ Quality (0 Distillation / Training Steps)

Controlled ablation on **`Qwen3-1.7B`** (WikiText-2 PPL, lower is better, `BF16 = 19.8`, **0 distillation steps**):

| Method | WikiText-2 PPL | Improvement vs EntroLUT Baseline |
| :--- | :---: | :---: |
| `EntroLUT Tern4` | `8,103.6` | `1.0x` (baseline) |
| `+ Full-H Refit` | `1,800.7` | `4.5x` |
| `v7 Tern4+INT3` | `94.4` | `86x` |
| `v9 Trit5 (R=32)` | `55.7` | `145x` |
| `v11 SymINT2 gk=256 CD4` | `35.7` | `227x` |
| **`v11 SymINT2 gk=64 FullH-CD4 (R=0)`** | **`33.2`** | **`244x`** |
| `BF16 Reference` | `19.8` | target |

---

## Architecture Overview

1. **Zero-Huffman `v11` CUDA GEMV ([`qlut_v11_gemv.cu`](quinarylut/kernels/csrc/qlut_v11_gemv.cu)):**
   - Global `FWHT_256` rotation + tight stride-64 INT8 activation quantization (`x_sum_64` and `x_sum_256` precomputed in one 6 µs pass).
   - L1-broadcast `__ldg` activations paired with coalesced `[blk, tiles]` weight layout streamed via `ld.global.cs.v4.u32`.
   - `0 B` shared memory, zero `__syncthreads()`, zero LUT lookups, zero Huffman decoding — 100% CUDA-Graph safe with in-warp multi-token weight reuse for `B = 1, 2, 3, 4, 5, 8, 12`.
2. **Sequential Error-Propagated `FullH-CD4` PTQ ([`quantize_27b_v11.py`](quinarylut/pipeline/quantize_27b_v11.py)):**
   - Block-256 Hadamard rotation (`H_256`) + Full-Hessian Coordinate Descent (`CD4` for `SymINT2 gk=64`, `CD2` for `PackedINT3 gk=256`) with sequential layer-by-layer error propagation across all 64 layers.
3. **256K Hybrid `ShadowKV / Quest` Paged KV Cache ([`shadow_kv.py`](quinarylut/runtime/shadow_kv.py)):**
   - Exploits `Qwen3.8-27B`'s hybrid architecture: 48/64 DeltaNet layers stay `O(1)` (`79 MiB` total state at any context length), while the 16 Full-Attention layers use Hadamard-rotated (`H_256`) Q4/Q2 paged KV cache in pinned system RAM (`4.06 GiB` for 256K Q4) + a `32 MiB` Quest landmark index and an LRU hot page cache in the remaining `0.78 GiB` VRAM.
4. **Lossless `MTP + Coding Suffix-Automaton SpecTree` ([`spec_tree.py`](quinarylut/runtime/spec_tree.py)):**
   - Combines neural MTP draft chains with an `O(1)` incremental N-gram / prompt-lookup suffix automaton for coding contexts, verifying `B = 5..12` candidates in a single pass with mathematically lossless greedy and Leviathan/Chen rejection sampling.
5. **Next Zero-Training Speed Lever — TEAL SwiGLU Sparsity Probe ([`probe_teal_27b_l4.py`](quinarylut/experiments/probe_teal_27b_l4.py)):**
   - Measured on real `Qwen3.8-27B` layers: `40%` `down_proj` neuron skipping preserves `20.9–36.2 dB` SQNR (`50%` preserves `17.3–31.7 dB`), offering a promising path toward `150–200+ tok/s` on RTX 4060 8 GB without retraining.

---

## Quickstart

### 1. Local CPU Verification (Packers, Huffman Legacy, ShadowKV 256K, SpecTree)

```bash
pip install -e .
python -m unittest discover -s tests -v
```

### 2. Modal GPU Benchmarks & 27B Pipeline

Requires [Modal](https://modal.com) configured locally:

```bash
# Bit-exact kernel check + Cold-L2 400-layer Qwen3.8-27B benchmark (L4 or L40S)
modal run -m quinarylut.experiments.bench_v11 --gpu L40S
modal run -m quinarylut.experiments.bench_v11 --gpu L4

# Full 64-layer Qwen3.8-27B v11 PTQ and evaluation on Modal L4
modal run -m quinarylut.pipeline.quantize_27b_v11
modal run -m quinarylut.pipeline.eval_27b_v11

# TEAL SwiGLU activation sparsity probe on real Qwen3.8-27B layers
modal run -m quinarylut.experiments.probe_teal_27b_l4
```

---

## Roadmap (WIP)

- [x] `v11` zero-barrier `[blk, tiles]` `ld.global.cs.v4.u32` CUDA GEMV (`B = 1..12`, `98.1%` L4 HBM roofline)
- [x] 256K Hybrid `ShadowKV / Quest` paged cache & lossless `MTP + Suffix-Automaton` SpecTree CPU verification
- [x] TEAL SwiGLU activation sparsity probe on `Qwen3.8-27B`
- [ ] Complete 64-layer `Qwen3.8-27B` `v11` PTQ run on Modal L4 & publish pre-distill WikiText-2 PPL, HumanEval, and GSM8K scores
- [ ] Integrate TEAL `down_proj` dynamic neuron skipping into `v11` CUDA GEMV
- [ ] Short final A100 distillation polish & end-to-end RTX 4060 8 GB serving demo

---

## Acknowledgements

- **[Sceeps/entrolut](https://github.com/Sceeps/entrolut):** Core inspiration and foundation for sub-2-bit `Qwen3.8-27B` compression, Hadamard pre-conditioning, and L40S Cold-L2 benchmarking methodology.

## License

Licensed under the [Apache License 2.0](LICENSE).
