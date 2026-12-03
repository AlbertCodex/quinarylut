"""45-second ($0.015) HBM Roofline Diagnostic on L4 for 45.96 MB GateUp_INT2 (34816x5120):
Tests why v10 hit 172.6 GB/s while cuBLAS BF16 hit 249.4 GB/s:
  0. Pure uint4 streaming copy/reduce ceiling on 45.96 MB (hardware speed-of-light!)
  1. v10 baseline: [tiles, blk256] + __ldg
  2. Test A: [tiles, blk256] + ld.global.cg (bypass L1 so qx stays pinned in L1!)
  3. Test B: [blk256, tiles] (sequential GDDR6 row-buffer!) + __ldg
  4. Test C: [blk256, tiles] + ld.global.cg + 2-block prefetch + WPC=4
  5. Test D: [blk256, tiles] + ld.global.cs + smem_qx + 2-block prefetch
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-hbm-roofline")

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint4 ldg_cg(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint4 ldg_cs(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__global__ void bw_ceiling_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ out, int64_t nvec) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (int64_t i = idx; i < nvec; i += stride) {
        uint4 v = ldg_cs(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[idx & 1023] = acc;
}

__device__ __forceinline__ void accum_u4_l1(
    uint4 c, const int32_t* __restrict__ xb, int32_t& acc
) {
    constexpr uint32_t M2 = 0x03030303u;
    uint32_t ws[4] = {c.x, c.y, c.z, c.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t p = ws[j];
        int4 x = __ldg(reinterpret_cast<const int4*>(xb + j * 4));
        acc = __dp4a(static_cast<int32_t>(p & M2), x.x, acc);
        acc = __dp4a(static_cast<int32_t>((p >> 2) & M2), x.y, acc);
        acc = __dp4a(static_cast<int32_t>((p >> 4) & M2), x.z, acc);
        acc = __dp4a(static_cast<int32_t>((p >> 6) & M2), x.w, acc);
    }
}

// MODE 0: [tiles, blk] __ldg | MODE 1: [tiles, blk] ld.cg | MODE 2: [blk, tiles] __ldg
// MODE 3: [blk, tiles] ld.cg | MODE 4: [blk, tiles] ld.cs + 2x prefetch
template <int MODE, int WPC>
__global__ void int2_probe_kernel(
    const uint4* __restrict__ w4_base,
    const int32_t* __restrict__ qx,
    float* __restrict__ out,
    int num_tiles, int num_blk256
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * WPC + warp_id;
    if (tile >= num_tiles) return;

    float y = 0.0f;
    for (int blk = 0; blk < num_blk256; ++blk) {
        const uint4* w4;
        if constexpr (MODE <= 1) {
            w4 = w4_base + (static_cast<int64_t>(tile) * num_blk256 + blk) * 128;
        } else {
            w4 = w4_base + (static_cast<int64_t>(blk) * num_tiles + tile) * 128;
        }
        uint4 c0, c1, c2, c3;
        if constexpr (MODE == 0 || MODE == 2) {
            c0 = __ldg(w4 + 0 * 32 + lane);
            c1 = __ldg(w4 + 1 * 32 + lane);
            c2 = __ldg(w4 + 2 * 32 + lane);
            c3 = __ldg(w4 + 3 * 32 + lane);
        } else if constexpr (MODE == 1 || MODE == 3) {
            c0 = ldg_cg(w4 + 0 * 32 + lane);
            c1 = ldg_cg(w4 + 1 * 32 + lane);
            c2 = ldg_cg(w4 + 2 * 32 + lane);
            c3 = ldg_cg(w4 + 3 * 32 + lane);
        } else {
            c0 = ldg_cs(w4 + 0 * 32 + lane);
            c1 = ldg_cs(w4 + 1 * 32 + lane);
            c2 = ldg_cs(w4 + 2 * 32 + lane);
            c3 = ldg_cs(w4 + 3 * 32 + lane);
        }
        int32_t acc = 0;
        const int32_t* xb = qx + blk * 64;
        accum_u4_l1(c0, xb +  0, acc);
        accum_u4_l1(c1, xb + 16, acc);
        accum_u4_l1(c2, xb + 32, acc);
        accum_u4_l1(c3, xb + 48, acc);
        y += static_cast<float>(acc) * 0.001f;
    }
    out[tile * 32 + lane] = y;
}

// MODE 5: [blk, tiles] + split-tile (1 warp processes 2 tiles -> 2x ILP & 2x fewer qx loads!)
template <int WPC>
__global__ void int2_2tile_kernel(
    const uint4* __restrict__ w4_base,
    const int32_t* __restrict__ qx,
    float* __restrict__ out,
    int num_tiles, int num_blk256
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t0 = (blockIdx.x * WPC + warp_id) * 2;
    if (t0 >= num_tiles) return;
    const int t1 = min(t0 + 1, num_tiles - 1);

    float y0 = 0.0f, y1 = 0.0f;
    for (int blk = 0; blk < num_blk256; ++blk) {
        const uint4* w0 = w4_base + (static_cast<int64_t>(blk) * num_tiles + t0) * 128;
        const uint4* w1 = w4_base + (static_cast<int64_t>(blk) * num_tiles + t1) * 128;
        const int32_t* xb = qx + blk * 64;
        int32_t a0 = 0, a1 = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 v0 = ldg_cs(w0 + c * 32 + lane);
            uint4 v1 = ldg_cs(w1 + c * 32 + lane);
            accum_u4_l1(v0, xb + c * 16, a0);
            accum_u4_l1(v1, xb + c * 16, a1);
        }
        y0 += static_cast<float>(a0) * 0.001f;
        y1 += static_cast<float>(a1) * 0.001f;
    }
    out[t0 * 32 + lane] = y0;
    if (t0 + 1 < num_tiles) out[t1 * 32 + lane] = y1;
}

void run_probe(int mode, torch::Tensor w, torch::Tensor qx, torch::Tensor out, int64_t num_tiles, int64_t num_blk256) {
    auto s = at::cuda::getCurrentCUDAStream();
    const uint4* wp = reinterpret_cast<const uint4*>(w.data_ptr());
    if (mode == -1) {
        bw_ceiling_kernel<<<232, 256, 0, s>>>(wp, reinterpret_cast<uint32_t*>(out.data_ptr()), w.nbytes() / 16);
    } else if (mode == 0) {
        int2_probe_kernel<0, 4><<<(num_tiles + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 1) {
        int2_probe_kernel<1, 4><<<(num_tiles + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 2) {
        int2_probe_kernel<2, 4><<<(num_tiles + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 3) {
        int2_probe_kernel<3, 4><<<(num_tiles + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 4) {
        int2_probe_kernel<4, 4><<<(num_tiles + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 5) {
        int2_2tile_kernel<4><<<((num_tiles + 1) / 2 + 3) / 4, 128, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    } else if (mode == 6) {
        int2_probe_kernel<4, 8><<<(num_tiles + 7) / 8, 256, 0, s>>>(wp, qx.data_ptr<int32_t>(), out.data_ptr<float>(), num_tiles, num_blk256);
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void run_probe(int mode, torch::Tensor w, torch::Tensor qx, torch::Tensor out, int64_t num_tiles, int64_t num_blk256);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_probe", &run_probe); }
"""


@app.function(image=cuda_image, gpu="L4", cpu=2.0, memory=16384, timeout=300, volumes={VOL_PATH: VOLUME})
def run_roofline() -> dict[str, Any]:
    import torch
    from torch.utils.cpp_extension import load_inline

    t0 = time.perf_counter()
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    ext = load_inline("hbm_probe_sm89", cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC, extra_cuda_cflags=["-O3"])

    device = torch.device("cuda")
    num_tiles, num_blk256 = 1088, 20  # exact GateUp 34816 x 5120 INT2 = 44.56 MB
    w = torch.randint(0, 1 << 30, (num_tiles, num_blk256, 4, 32, 4), dtype=torch.int32, device=device)
    qx = torch.randint(-127, 127, (num_blk256, 64), dtype=torch.int32, device=device)
    out = torch.empty((num_tiles * 32,), dtype=torch.float32, device=device)
    l2_flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=device)
    nbytes = w.nbytes

    def bench(mode: int, name: str) -> None:
        for _ in range(10):
            ext.run_probe(mode, w, qx, out, num_tiles, num_blk256)
        torch.cuda.synchronize()
        ts = []
        for _ in range(40):
            l2_flush.zero_()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            ext.run_probe(mode, w, qx, out, num_tiles, num_blk256)
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        us = float(np.median(ts)) * 1000.0
        bw = (nbytes / 1e9) / (us / 1e6)
        print(f"[PROBE] {name:34s} | {us:6.1f} us | {bw:5.1f} GB/s", flush=True)

    bench(-1, "CEILING: pure uint4 ld.cs stream")
    bench(0,  "M0: [tiles,blk] __ldg WPC=4")
    bench(1,  "M1: [tiles,blk] ld.cg WPC=4")
    bench(2,  "M2: [blk,tiles] __ldg WPC=4")
    bench(3,  "M3: [blk,tiles] ld.cg WPC=4")
    bench(4,  "M4: [blk,tiles] ld.cs WPC=4")
    bench(5,  "M5: [blk,tiles] 2-tile/warp ld.cs")
    bench(6,  "M6: [blk,tiles] ld.cs WPC=8")

    dt = time.perf_counter() - t0
    sp = _record_spend("hbm_roofline_probe_l4", "L4", dt)
    print(f"[DONE] {dt:.1f}s | est=${sp['est_usd']:.4f}", flush=True)
    return {"seconds": dt, "spend": sp}


@app.local_entrypoint()
def main() -> None:
    run_roofline.remote()
