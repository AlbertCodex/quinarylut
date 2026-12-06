"""QuinaryLUT v14.5 — Ultra-Fast W8A16 + 100%-Exact Qwen4 Native MTP + Long-Horizon 12-16 GB CUDA Engine!

Major speed, VRAM, and long-horizon upgrades over Day-1 V14EngineQwen4 (52.9 L4 / 98.6 L40S B=1, 11.03 GiB):
  1. Fused W8A16 Hyper-Connections (81x), QSA (10x), & Shared Experts (40x) (-725 MiB VRAM, 2x less HBM traffic, ~0.03 PPL!)
  2. 1-Launch Fused CUDA Ops (qlut_v145_qwen4_ops.cu):
     - Grouped RMSNorm(1+w), Fused HC Down+Inject, Zero-HBM HC Up+Mix, In-Place HC Residual Add
     - 1-Launch Top-8 MoE Router, 1-Launch QSA Prep (RMSNorm + Partial RoPE + Q4-KV Write)
     - Long-Horizon Split-KV Rademacher-Hadamard Q4 FlashDecode (accelerates 2K..135K+ context 4-8x!)
  3. L2-Cached B>1 Routed MoE (qlut_v14_moe.cu) + Fast NumPy ZeroVramCpuPLE (~15-20 us/tok vs 151 us!)
  4. 100% Greedy-Exact Qwen4 Native MTP Speculative Decoding:
     - 0.43 GiB total (Q4-g128 256-expert MTP MoE + W8A16 HC/QSA/FC/Shared) + Zero-Copy 32K Shortlist Q4 lm_head!
     - 1-Launch 30L Reversible Rank-1 DeltaNet Rollback + 1-Launch Exact PLE Conv1D Rollback!
     - Total Active VRAM WITH Native MTP: ~10.75 GiB (STILL fits 12 GB RTX 3060 / 4070 with ~180K+ Q4-KV tokens!)
  5. Stateful Multi-Turn Chat (`append_prefill` + `generate_mtp_graphed`) for sustained long-horizon 12-16 GB sessions!
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from quinarylut.formats.qlut15_arena import load_qlut15_arena
from quinarylut.kernels.ops import (
    load_v12_deltanet_ext,
    load_v12_q4_ext,
    load_v14_moe_ext,
    load_v14_runtime_ext,
    load_v145_qwen4_ext,
    load_v15_v4moe_ext,
    load_v151_hyper_ext,
    load_v151_kv_xnor_ext,
    load_v151_titan_ext,
    hyper_hc_resid_add_anc_inplace,
    hyper_v4_moe_routed_forward,
    pack_hc_up_w8,
    pack_mtp_moe_q4,
    pack_qtip_cb_int8,
    pack_v4_cb_int8,
    pack_w8a16_row,
    v12_gqa_decode,
    v12_q4_g128_gemv,
    v14_deltanet_rollback_all,
    v14_deltanet_step_trace,
    v14_gqa_q4_decode,
    v14_kv_hadamard_q4_write,
    v14_moe_routed_forward,
    v14_uva_embed_lookup,
    v145_bf16_gemv_exact,
    v145_gqa_q4_decode_splitkv,
    v145_grouped_rmsnorm,
    v145_hc_down_inj_w8,
    v145_hc_resid_add_inplace,
    v145_hc_up_mix_w8,
    v145_mtp_moe_q4_forward,
    v145_ple_conv_rollback,
    v145_qsa_prep_qkv_q4write,
    v145_router_topk8_bf16,
    v145_shared_expert_w8_add,
    v145_w8a16_gemv,
    titan_b4_dense_gemv,
    titan_b4_moe_routed_forward,
    titan_cone_lm_head_tail_argmax,
    titan_hc_resid_add_anc_inplace,
    v15_v4moe_routed_forward,
    v151_gqa_q4_window_decode,
    v151_gqa_q4_xnor_asdc_decode,
    v151_gqa_q4_xnor_asdc_decode_gpupos,
    v151_kv_xnor_pack,
    v151_kv_xnor_pack_from_qkv,
)
from quinarylut.runtime.engine_27b_v12 import V12Q4Linear, _apply_partial_rope
from quinarylut.runtime.engine_27b_v13 import _build_ascii_code_shortlist
from quinarylut.runtime.engine_qwen4_35b_v14 import V12Q4Prepacked, _rmsnorm_1p
from quinarylut.runtime.spec_tree import PromptLookupDrafter


class FastCpuPLE:
    """Zero-GPU-VRAM NumPy-accelerated Layer-1 PLE N-gram Table (~15-20 us/tok, exact rollback!).

    Supports 3 CPU RAM modes:
      - `ple_mode="bf16"` : 38.15 GiB resident RAM (exact BF16, zero disk I/O)
      - `ple_mode="int8"` : 19.3 GiB resident RAM (per-row symmetric INT8, ~49 dB SQNR, fits 32 GB RAM PCs!)
      - `ple_mode="mmap"` : ~1-4 GiB OS page-cache RAM + 0.05s instant load (exact BF16 zero-copy safetensors mmap!)
    """

    def __init__(
        self,
        model_dir: Path,
        wmap: dict[str, str],
        layer_idx: int,
        text_cfg: Any,
        layer_multipliers: torch.Tensor,
        heads_vocab_sizes: torch.Tensor,
        heads_offsets: torch.Tensor,
        max_batch: int = 16,
        ple_mode: str = "bf16",
    ) -> None:
        import struct
        from safetensors import safe_open

        t0 = time.perf_counter()
        self.ple_mode = str(ple_mode).lower()
        assert self.ple_mode in ("bf16", "int8", "mmap"), f"Unknown ple_mode={ple_mode}"
        self.ngram_size = int(text_cfg.ngram_size)
        self.heads_per_ngram = int(text_cfg.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_embed_dim = int(text_cfg.ple_embed_dim)
        self.head_dim = self.ple_embed_dim // self.ngram_heads
        eos = text_cfg.eos_token_id
        self.eos_id = int(eos[0] if isinstance(eos, list) else eos)
        self.n_shards = int(getattr(text_cfg, "split_ngram_parts", 128))

        self.m0, self.m1, self.m2 = [int(v) for v in layer_multipliers.tolist()[:3]]
        self.vsz = [int(v) for v in heads_vocab_sizes.tolist()]
        self.off = [int(v) for v in heads_offsets.tolist()]

        pfx = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding."
        by_file: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for s in range(self.n_shards):
            k = f"{pfx}shard_{s}.weight"
            by_file[wmap[k]].append((s, k))

        self.shards_t: list[torch.Tensor] = [torch.empty(0)] * self.n_shards
        self.shards_np: list[np.ndarray] = [np.empty(0, dtype=np.uint16)] * self.n_shards
        self.shards_sc_np: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * self.n_shards

        if self.ple_mode == "mmap":
            # Instant 0.05s zero-copy safetensors mmap (100% exact BF16, OS page-cache RAM!)
            for sh_file, pairs in by_file.items():
                sh_path = model_dir / sh_file
                with sh_path.open("rb") as fp:
                    hdr_len = struct.unpack("<Q", fp.read(8))[0]
                    hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
                data_base = 8 + hdr_len
                for s, k in pairs:
                    meta = hdr[k]
                    off0, _ = meta["data_offsets"]
                    shape = tuple(meta["shape"])
                    self.shards_np[s] = np.memmap(str(sh_path), dtype=np.uint16, mode="r", offset=data_base + off0, shape=shape)
        else:
            def _load_file(item: tuple[str, list[tuple[int, str]]]) -> None:
                sh_file, pairs = item
                with safe_open(str(model_dir / sh_file), framework="pt", device="cpu") as f:
                    for s, k in pairs:
                        t = f.get_tensor(k)
                        if self.ple_mode == "int8":
                            tf = t.float()
                            sc = (tf.abs().amax(dim=-1) / 127.0).clamp_min(1e-7)
                            qi = torch.round(tf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
                            self.shards_t[s] = qi
                            self.shards_np[s] = qi.numpy()
                            self.shards_sc_np[s] = sc.numpy()
                            del tf
                        else:
                            tc = t.clone().contiguous()
                            self.shards_t[s] = tc
                            self.shards_np[s] = tc.view(torch.uint16).numpy()

            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(_load_file, by_file.items()))

        self.shard_rows = int(self.shards_np[0].shape[0])
        self.uniform_shards = all(int(sh.shape[0]) == self.shard_rows for sh in self.shards_np[:-1])
        self.shard_starts: list[int] = []
        acc = 0
        for sh in self.shards_np:
            self.shard_starts.append(acc)
            acc += int(sh.shape[0])
        self.total_rows = acc

        if self.ple_mode == "mmap":
            ram_str = "0.00 GiB resident (zero-copy NVMe mmap, exact BF16!)"
        elif self.ple_mode == "int8":
            cpu_gb = sum(a.nbytes + b.nbytes for a, b in zip(self.shards_np, self.shards_sc_np)) / (1024**3)
            ram_str = f"{cpu_gb:.2f} GiB CPU RAM (per-row INT8, 2x smaller!)"
        else:
            cpu_gb = sum(s.nbytes for s in self.shards_t) / (1024**3)
            ram_str = f"{cpu_gb:.2f} GiB CPU RAM (exact BF16)"
        print(
            f"[FAST CPU PLE ({self.ple_mode.upper()})] {self.n_shards} shards ({self.total_rows:,} rows) in {time.perf_counter()-t0:.2f}s "
            f"-> {ram_str} / 0.00 MiB GPU VRAM!",
            flush=True,
        )
        self.prev1 = self.eos_id
        self.prev2 = self.eos_id
        self.max_batch = max_batch
        self._buf_t = torch.empty((max_batch, self.ngram_heads, self.head_dim), dtype=torch.bfloat16)
        if torch.cuda.is_available():
            self._buf_t = self._buf_t.pin_memory()
        self._buf_np = self._buf_t.view(torch.uint16).numpy()
        self._f32_buf = np.empty((max_batch, self.ngram_heads, self.head_dim), dtype=np.float32) if self.ple_mode == "int8" else None

    def reset(self) -> None:
        self.prev1 = self.eos_id
        self.prev2 = self.eos_id

    def snapshot(self) -> tuple[int, int]:
        return self.prev1, self.prev2

    def restore(self, prev1: int, prev2: int) -> None:
        self.prev1 = prev1
        self.prev2 = prev2

    def advance_ids(self, tok_ids: list[int]) -> None:
        for tid in tok_ids:
            self.prev2 = self.prev1
            self.prev1 = int(tid)

    def step_batch_pinned(self, tok_ids: list[int]) -> torch.Tensor:
        """Ultra-fast NumPy memcpy batch PLE lookup (1 <= B <= max_batch) -> pinned [B, 2048] bf16."""
        B = len(tok_ids)
        is_i8 = self.ple_mode == "int8"
        buf = self._f32_buf if is_i8 else self._buf_np
        shards = self.shards_np
        scales = self.shards_sc_np
        sr = self.shard_rows
        n_sh = self.n_shards
        hpn = self.heads_per_ngram
        vsz = self.vsz
        off = self.off
        m0, m1, m2 = self.m0, self.m1, self.m2
        eos = self.eos_id
        p1, p2 = self.prev1, self.prev2
        unif = self.uniform_shards
        starts = self.shard_starts

        for bi in range(B):
            s0 = int(tok_ids[bi])
            s1 = p1
            s2 = eos if p1 == eos else p2
            p2 = p1
            p1 = s0
            mix2 = (s0 * m0) ^ (s1 * m1)
            mix3 = mix2 ^ (s2 * m2)
            row_dst = buf[bi]
            if unif:
                for h in range(hpn):
                    g2 = (mix2 % vsz[h]) + off[h]
                    sh2 = g2 // sr
                    if sh2 >= n_sh:
                        sh2 = n_sh - 1
                    loc2 = g2 - sh2 * sr
                    row_dst[h] = (shards[sh2][loc2].astype(np.float32) * scales[sh2][loc2]) if is_i8 else shards[sh2][loc2]

                    h3 = h + hpn
                    g3 = (mix3 % vsz[h3]) + off[h3]
                    sh3 = g3 // sr
                    if sh3 >= n_sh:
                        sh3 = n_sh - 1
                    loc3 = g3 - sh3 * sr
                    row_dst[h3] = (shards[sh3][loc3].astype(np.float32) * scales[sh3][loc3]) if is_i8 else shards[sh3][loc3]
            else:
                for h in range(hpn):
                    for h_idx, mix_v in ((h, mix2), (h + hpn, mix3)):
                        gid = (mix_v % vsz[h_idx]) + off[h_idx]
                        lo, hi = 0, n_sh - 1
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            if starts[mid] <= gid:
                                lo = mid
                            else:
                                hi = mid - 1
                        loc = gid - starts[lo]
                        row_dst[h_idx] = (shards[lo][loc].astype(np.float32) * scales[lo][loc]) if is_i8 else shards[lo][loc]

        self.prev1, self.prev2 = p1, p2
        if is_i8:
            self._buf_t[:B].copy_(torch.from_numpy(self._f32_buf[:B]))
        return self._buf_t[:B].view(B, self.ple_embed_dim)

    def step_seq(self, token_ids: list[int]) -> torch.Tensor:
        S = len(token_ids)
        out = torch.empty((S, self.ple_embed_dim), dtype=torch.bfloat16)
        mb = self.max_batch
        for s0 in range(0, S, mb):
            s1 = min(S, s0 + mb)
            out[s0:s1].copy_(self.step_batch_pinned(token_ids[s0:s1]))
        return out


class TitanB4DenseLinear:
    """Zero-SMEM 4.00-BPW (rq=16) Residual B4-W32 Dense Linear wrapper (drop-in for DeltaNet Q4 -> +5 dB, 0 extra bytes!)."""

    def __init__(self, pw: torch.Tensor, sc: torch.Tensor, rsc: torch.Tensor, cb: torch.Tensor, cb_sc: float) -> None:
        self.pw = pw
        self.sc = sc
        self.rsc = rsc
        self.cb = cb
        self.cb_sc = float(cb_sc)
        self.nbytes = int(pw.nbytes + sc.nbytes + rsc.nbytes + cb.nbytes)

    def __call__(self, x2d: torch.Tensor) -> torch.Tensor:
        return titan_b4_dense_gemv(x2d.contiguous(), self.pw, self.sc, self.rsc, self.cb, self.cb_sc)


class HybridW8Q4LMHead:
    """Zero-copy Hybrid lm_head: Top-K (e.g. 32K) frequent tokens in W8A16 + Tail in MSE-Q4-g128!

    - Eliminates +0.43 PPL naive Q4 lm_head loss for only +32 MiB VRAM!
    - Zero duplicate lm_head when MTP shortlist is enabled (saves 242 MiB vs separate vocab_perm copy)!
    - Blazing 1-launch W8A16 shortlist (16K rows = 32 MiB -> ~0.04 ms L40S, ~0.11 ms L4)!
    """

    def __init__(
        self,
        top_i8: torch.Tensor,
        top_sc: torch.Tensor,
        rest_q4: V12Q4Prepacked,
        *,
        cone_centroids: torch.Tensor | None = None,
        cone_radii: torch.Tensor | None = None,
        tile_to_cone: torch.Tensor | None = None,
    ) -> None:
        self.top_i8 = top_i8
        self.top_sc = top_sc
        self.rest_q4 = rest_q4
        self.k_top = int(top_i8.shape[0])
        self.cone_centroids = cone_centroids
        self.cone_radii = cone_radii
        self.tile_to_cone = tile_to_cone
        self.use_cone = (cone_centroids is not None and cone_radii is not None and tile_to_cone is not None)
        self.nbytes = int(top_i8.nbytes + top_sc.nbytes + rest_q4.nbytes)
        if self.use_cone:
            self.nbytes += int(cone_centroids.nbytes + cone_radii.nbytes + tile_to_cone.nbytes)

    def __call__(self, x2d: torch.Tensor, max_rows: int | None = None) -> torch.Tensor:
        if max_rows is not None and max_rows <= self.k_top:
            return v145_w8a16_gemv(x2d, self.top_i8[:max_rows], self.top_sc[:max_rows])
        y_top = v145_w8a16_gemv(x2d, self.top_i8, self.top_sc)
        y_rest = self.rest_q4(x2d)
        return torch.cat([y_top, y_rest], dim=-1)

    def argmax_full(self, x2d: torch.Tensor) -> torch.Tensor:
        """Zero-concat full-vocab argmax (128-Cone Provably-Exact Cauchy-Schwarz skip when available -> 2.77x faster!)."""
        y_top = v145_w8a16_gemv(x2d, self.top_i8, self.top_sc)
        if self.use_cone:
            v_top, i_top = y_top.float().max(dim=-1)
            _, best_idx = titan_cone_lm_head_tail_argmax(
                x2d, v_top, i_top, self.rest_q4.pw, self.rest_q4.sc,
                self.cone_centroids, self.cone_radii, self.tile_to_cone,
                M_rest=self.rest_q4.M, k_top_offset=self.k_top,
            )
            return best_idx.to(torch.long)
        y_rest = self.rest_q4(x2d)
        v_top, i_top = y_top.max(dim=-1)
        v_rest, i_rest = y_rest.max(dim=-1)
        return torch.where(v_top >= v_rest, i_top, i_rest + self.k_top)


class V145EngineQwen4:
    """QuinaryLUT v14.5 Fused W8A16 + 100%-Exact Qwen4 Native MTP + Long-Horizon 12-16 GB Engine."""

    def __init__(
        self,
        model_dir: str | Path,
        ckpt_dir: str | Path,
        *,
        max_seq_len: int = 8192,
        use_q4_kv: bool = True,
        use_gc_fwht_kv: bool = True,
        use_xnor_kv: bool = False,
        xnor_chunks: int = 64,
        load_native_mtp: bool = True,
        eagle3_adapter_path: str | Path | None = "auto",
        dflash_path: str | Path | None = "auto",
        active_top_k: int = 8,
        mtp_shortlist_k: int = 65536,
        max_spec_b: int = 8,
        max_rb_fb_slots: int = 960,
        splitkv_splits: int = 1,
        embed_on_gpu: bool = False,
        ple_mode: str = "bf16",
        device: str = "cuda",
    ) -> None:
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

        t0 = time.perf_counter()
        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.max_seq_len = int(max_seq_len)
        self.use_q4_kv = bool(use_q4_kv)
        self.use_gc_fwht_kv = bool(use_gc_fwht_kv)
        self.use_xnor_kv = bool(use_xnor_kv and use_q4_kv)
        self.xnor_chunks = int(xnor_chunks)
        self.max_spec_b = int(max_spec_b)
        self.active_top_k = int(active_top_k)
        self.splitkv_splits = int(splitkv_splits)
        self._gpu_arena: torch.Tensor | None = None
        self.is_v151_arena: bool = False
        self.is_v151_titan: bool = False
        self.is_v151_hyper: bool = False

        # Load compiled CUDA extensions (cached .so -> 0.05s load!)
        load_v14_moe_ext()
        load_v14_runtime_ext()
        load_v145_qwen4_ext()
        load_v12_q4_ext()
        if self.use_xnor_kv:
            load_v151_kv_xnor_ext()
        if not use_q4_kv:
            load_v12_deltanet_ext()

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True, trust_remote_code=True)
        self.text_cfg = getattr(cfg, "text_config", cfg)
        self.n_layers = int(self.text_cfg.num_hidden_layers)
        self.hidden_size = int(self.text_cfg.hidden_size)
        self.hc_count = int(self.text_cfg.hc_count)
        self.hc_lowrank = int(getattr(self.text_cfg, "hc_lowrank", 256))
        self.hc_hidden = self.hidden_size * self.hc_count
        self.eps = float(self.text_cfg.rms_norm_eps)
        self.layer_types: list[str] = list(self.text_cfg.layer_types)
        self.num_q_heads = int(self.text_cfg.num_attention_heads)
        self.num_kv_heads = int(self.text_cfg.num_key_value_heads)
        self.head_dim = int(self.text_cfg.head_dim)
        self.sm_scale = 1.0 / math.sqrt(float(self.head_dim))
        if self.use_q4_kv and self.use_gc_fwht_kv:
            # Zero-bit Gain-Compensated FWHT-KV (exact analytical Lloyd-Max Q4 debiasing: 1 / (1 - D_4) = 1.00959)
            self.sm_scale *= 1.00959
        self.dn_k_heads = int(self.text_cfg.linear_num_key_heads)
        self.dn_v_heads = int(self.text_cfg.linear_num_value_heads)
        self.dn_head_dim = int(self.text_cfg.linear_key_head_dim)
        self.top_k = int(self.text_cfg.num_experts_per_tok)
        self.norm_topk_prob = bool(self.text_cfg.norm_topk_prob)
        self.vocab_size = int(self.text_cfg.vocab_size)
        eos = self.text_cfg.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)

        idx_data = json.loads((self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap: dict[str, str] = idx_data["weight_map"]

        def _load_model_keys(keys: list[str]) -> dict[str, torch.Tensor]:
            by_sh: dict[str, list[str]] = defaultdict(list)
            for k in keys:
                by_sh[wmap[k]].append(k)
            out: dict[str, torch.Tensor] = {}
            for sh, ks in by_sh.items():
                with safe_open(str(self.model_dir / sh), framework="pt", device="cpu") as f:
                    for k in ks:
                        out[k] = f.get_tensor(k)
            return out

        # 1. Zero-VRAM Pinned-CPU UVA embed_tokens (0.00 MiB GPU VRAM!)
        emb_key = "model.language_model.embed_tokens.weight"
        emb_cpu = _load_model_keys([emb_key])[emb_key]
        self.embed_on_gpu = bool(embed_on_gpu)
        self.embed_uva_ok = False
        if self.embed_on_gpu:
            self.embed_w = emb_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()
        else:
            self.embed_w = emb_cpu.to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
            try:
                _tt = torch.zeros((1,), dtype=torch.long, device=self.device)
                _te = v14_uva_embed_lookup(_tt, self.embed_w)
                torch.cuda.synchronize()
                assert float((_te[0].cpu().float() - self.embed_w[0].float()).abs().max().item()) == 0.0
                self.embed_uva_ok = True
                print("[UVA EMBED] Zero-VRAM Pinned-CPU CUDA-Graph lookup VERIFIED (0.00 MiB GPU VRAM!)", flush=True)
            except Exception as exc:
                print(f"[UVA EMBED] Fallback to GPU embed ({exc})", flush=True)
                self.embed_w = emb_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()
                self.embed_on_gpu = True
        del emb_cpu

        # Detect checkpoint format: .qlut15 Zero-Copy Single-Arena (v15.1 ~2.8s load!) vs .pt vs sharded HF .safetensors
        use_arena = (self.ckpt_dir / "model.qlut15").exists() and (self.ckpt_dir / "model.qlut15.json").exists()
        use_safetensors = (not use_arena) and (not (self.ckpt_dir / "layer_00.pt").exists()) and (
            self.ckpt_dir / "model.safetensors.index.json"
        ).exists()
        arena_t: dict[str, torch.Tensor] = {}
        arena_meta: dict[str, Any] = {}
        ckpt_wmap: dict[str, str] = {}
        if use_arena:
            t_ar = time.perf_counter()
            self._gpu_arena, arena_t, arena_meta = load_qlut15_arena(self.ckpt_dir, self.device)
            self.is_v15 = True
            self.is_v151_arena = True
            ver_s = arena_meta.get("version", "")
            self.is_v151_titan = (ver_s == "quinarylut_v15.1_titan")
            self.is_v151_hyper = (ver_s == "quinarylut_v15.1_hyper")
            if self.is_v151_hyper:
                load_v151_hyper_ext()
            elif self.is_v151_titan:
                load_v151_titan_ext()
            else:
                load_v15_v4moe_ext()
            ver_tag = " (v15.1-HYPER!)" if self.is_v151_hyper else (" (v15.1-TITAN!)" if self.is_v151_titan else "")
            print(
                f"[.QLUT15 ZERO-COPY ARENA{ver_tag}] "
                f"Loaded {self._gpu_arena.nbytes/(1024**3):.3f} GiB in {time.perf_counter()-t_ar:.2f}s "
                f"(0 VRAM fragmentation, pre-packed GPU-native!)",
                flush=True,
            )
        elif use_safetensors:
            ckpt_wmap = json.loads((self.ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

        def _load_ckpt_keys(keys: list[str]) -> dict[str, torch.Tensor]:
            by_f: dict[str, list[str]] = defaultdict(list)
            for k in keys:
                by_f[ckpt_wmap[k]].append(k)
            out: dict[str, torch.Tensor] = {}
            for sh_f, ks in by_f.items():
                with safe_open(str(self.ckpt_dir / sh_f), framework="pt", device="cpu") as f:
                    for k in ks:
                        out[k] = f.get_tensor(k)
            return out

        # 2. Zero-Copy Frequency-Sorted lm_head (Hybrid W8-Top32K + MSE-Q4 inside .qlut15 -> 0 dup VRAM!)
        self.mtp_shortlist_k = int(mtp_shortlist_k) if (load_native_mtp and mtp_shortlist_k > 0) else 0
        if use_arena and ("final.lm_head_top_i8" in arena_t) and ("final.vocab_perm" in arena_t):
            self.vocab_perm = arena_t["final.vocab_perm"].to(torch.long).contiguous()
            inv_vp = torch.empty((self.vocab_size,), dtype=torch.long, device=self.device)
            inv_vp[self.vocab_perm] = torch.arange(self.vocab_perm.numel(), dtype=torch.long, device=self.device)
            self.inv_vocab_perm = inv_vp.contiguous()
            rest_pw = arena_t["final.lm_head_rest_q4"]
            rest_m = int(self.vocab_perm.numel()) - int(arena_t["final.lm_head_top_i8"].shape[0])
            rest_q4 = V12Q4Prepacked({"pw": rest_pw, "sc": arena_t["final.lm_head_rest_sc"], "M": rest_m}, self.device)
            use_cone_ok = float(arena_meta.get("cone_skip_pct", 0.0)) >= 30.0
            self.lm_head: Any = HybridW8Q4LMHead(
                arena_t["final.lm_head_top_i8"], arena_t["final.lm_head_top_sc"], rest_q4,
                cone_centroids=arena_t.get("final.lm_head_cone_centroids") if use_cone_ok else None,
                cone_radii=arena_t.get("final.lm_head_cone_radii") if use_cone_ok else None,
                tile_to_cone=arena_t.get("final.lm_head_tile_to_cone") if use_cone_ok else None,
            )
            if load_native_mtp and self.mtp_shortlist_k == 0:
                self.mtp_shortlist_k = min(16384, self.lm_head.k_top)
        elif self.mtp_shortlist_k > 0:
            short_ids = _build_ascii_code_shortlist(self.tokenizer, self.vocab_size, target_k=self.mtp_shortlist_k)
            short_set = set(short_ids)
            rest_ids = [i for i in range(self.vocab_size) if i not in short_set]
            vperm_cpu = torch.tensor(short_ids + rest_ids, dtype=torch.long)
            self.vocab_perm = vperm_cpu.to(self.device).contiguous()
            self.inv_vocab_perm = torch.argsort(self.vocab_perm).contiguous()
            head_w = _load_model_keys(["lm_head.weight"])["lm_head.weight"]
            head_ord = head_w.index_select(0, vperm_cpu)
            self.lm_head = V12Q4Linear(head_ord, self.device)
            del head_w, head_ord
        else:
            self.vocab_perm = None
            self.inv_vocab_perm = None
            if use_arena:
                head_pack = {"pw": arena_t["final.lm_head_q4"], "sc": arena_t["final.lm_head_sc"], "M": self.vocab_size}
            elif use_safetensors:
                ht = _load_ckpt_keys(["lm_head.pw", "lm_head.sc"])
                head_pack = {"pw": ht["lm_head.pw"], "sc": ht["lm_head.sc"], "M": self.vocab_size}
            else:
                head_pack = torch.load(self.ckpt_dir / "lm_head_q4.pt", map_location="cpu", weights_only=False)
            self.lm_head = V12Q4Prepacked(head_pack, self.device)
            del head_pack

        # Final mixer (Fused W8A16!) + Universal Q=10 SMEM Codebook (auto-detect v15.1 arena / v15 / v14!)
        if use_arena:
            self.final_mixer = {
                "norm": arena_t["final.hc_norm"],
                "dn_i8": arena_t["final.hc_dn_i8"], "dn_sc": arena_t["final.hc_dn_sc"],
                "up_i8": arena_t["final.hc_up_i8"], "up_sc": arena_t["final.hc_up_sc"],
            }
            self.cb_i32 = arena_t.get("global.cb_i32")
            self.cb_scale = float(arena_meta.get("cb_scale", 1.0))
            self.cb_u32 = None
            fm_dn_i8, fm_dn_sc = self.final_mixer["dn_i8"], self.final_mixer["dn_sc"]
            fm_up_i8, fm_up_sc = self.final_mixer["up_i8"], self.final_mixer["up_sc"]
        else:
            self.is_v15 = (self.ckpt_dir / "v15_cb_4d_q10.pt").exists() or (
                use_safetensors and ("v15_cb_4d_q10" in ckpt_wmap)
            )
            if self.is_v15:
                load_v15_v4moe_ext()
                cb_key = "v15_cb_4d_q10"
            else:
                cb_key = "v14_cb_shared_q10"

            if use_safetensors:
                top_t = _load_ckpt_keys([cb_key] + [k for k in ckpt_wmap if k.startswith("hyper_connection_mixer.")])
                mix_sd = {k[len("hyper_connection_mixer."):]: v for k, v in top_t.items() if k.startswith("hyper_connection_mixer.")}
                cb_raw = top_t[cb_key]
                del top_t
            else:
                mix_sd = torch.load(self.ckpt_dir / "hyper_connection_mixer.pt", map_location="cpu", weights_only=True)
                cb_raw = torch.load(self.ckpt_dir / f"{cb_key}.pt", map_location="cpu", weights_only=True)

            fm_dn_i8, fm_dn_sc = pack_w8a16_row(mix_sd["input_mix_weight_down.weight"], self.device)
            fm_up_i8, fm_up_sc = pack_hc_up_w8(mix_sd["input_mix_weight_up.weight"], self.hc_count, self.device)
            self.final_mixer = {
                "norm": (1.0 + mix_sd["hc_norm.weight"].float()).to(self.device).contiguous(),
                "dn_i8": fm_dn_i8, "dn_sc": fm_dn_sc,
                "up_i8": fm_up_i8, "up_sc": fm_up_sc,
            }
            del mix_sd

            if self.is_v15:
                self.cb_i32, self.cb_scale, _ = pack_v4_cb_int8(cb_raw.to(self.device))
                self.cb_u32 = None
            else:
                self.cb_u32, self.cb_scale = pack_qtip_cb_int8(cb_raw.to(self.device))
                self.cb_i32 = None
            del cb_raw

        # 3. Partial RoPE table (supports up to max_seq_len tokens!)
        rotary = Qwen4MoeTextRotaryEmbedding(config=self.text_cfg).to(self.device)
        with torch.no_grad():
            pos_all = torch.arange(max_seq_len, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            dummy = torch.empty((1, max_seq_len, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            cos_all, sin_all = rotary(dummy, pos_all)
            self.cos_table = cos_all[0].to(torch.bfloat16).contiguous()
            self.sin_table = sin_all[0].to(torch.bfloat16).contiguous()
        del rotary, dummy

        # 4. Load all 40 layers -> pack HC (80x), QSA (10x), & Shared Experts (40x) into Fused W8A16!
        self.layers: list[dict[str, Any]] = []
        self.full_attn_indices: list[int] = []
        self.deltanet_indices: list[int] = []
        self.ple_layer_idx: int | None = None
        self.cpu_ple: FastCpuPLE | None = None
        self.moe_bytes = 0
        self.hsrt_bytes = 0
        self.q4_bytes = self.lm_head.nbytes
        self.w8_bytes = fm_dn_i8.nbytes + fm_dn_sc.nbytes + fm_up_i8.nbytes + fm_up_sc.nbytes
        self.bf16_bytes = 0
        ple_ids = list(getattr(self.text_cfg, "ple_layer_ids", []))

        for li in range(self.n_layers):
            if use_arena:
                lp = f"L{li:02d}."
                ltype = self.layer_types[li]
                has_ple = (li + 1) in ple_ids
                dense_cbs = arena_meta.get("layer_dense_cb_scales", {})

                def _load_dense(ld_d: dict[str, Any], name: str) -> None:
                    if f"{lp}{name}_b4_packed_w2" in arena_t:
                        ld_d[f"{name}_b4_pw"] = arena_t[f"{lp}{name}_b4_packed_w2"]
                        ld_d[f"{name}_b4_sc"] = arena_t[f"{lp}{name}_b4_blk_scales"]
                        ld_d[f"{name}_b4_rsc"] = arena_t[f"{lp}{name}_b4_row_scale"]
                        ld_d[f"{name}_b4_cb"] = arena_t[f"{lp}{name}_b4_cb"]
                        ld_d[f"{name}_b4_cb_sc"] = float(dense_cbs[f"{lp}{name}"])
                        self.w8_bytes += (
                            ld_d[f"{name}_b4_pw"].nbytes + ld_d[f"{name}_b4_sc"].nbytes
                            + ld_d[f"{name}_b4_rsc"].nbytes + ld_d[f"{name}_b4_cb"].nbytes
                        )
                    elif f"{lp}{name}_i8" in arena_t:
                        ld_d[f"{name}_i8"] = arena_t[f"{lp}{name}_i8"]
                        ld_d[f"{name}_sc"] = arena_t[f"{lp}{name}_sc"]
                        self.w8_bytes += ld_d[f"{name}_i8"].nbytes + ld_d[f"{name}_sc"].nbytes

                ld: dict[str, Any] = {
                    "idx": li,
                    "type": ltype,
                    "has_ple": has_ple,
                    "col_perm": None,
                    "attn_hc_norm": arena_t[f"{lp}attn_hc_norm"],
                    "attn_hc_di_i8": arena_t[f"{lp}attn_hc_di_i8"], "attn_hc_di_sc": arena_t[f"{lp}attn_hc_di_sc"],
                    "attn_hc_up_i8": arena_t[f"{lp}attn_hc_up_i8"], "attn_hc_up_sc": arena_t[f"{lp}attn_hc_up_sc"],
                    "mlp_hc_norm": arena_t[f"{lp}mlp_hc_norm"],
                    "mlp_hc_di_i8": arena_t[f"{lp}mlp_hc_di_i8"], "mlp_hc_di_sc": arena_t[f"{lp}mlp_hc_di_sc"],
                    "mlp_hc_up_i8": arena_t[f"{lp}mlp_hc_up_i8"], "mlp_hc_up_sc": arena_t[f"{lp}mlp_hc_up_sc"],
                    "router_w": arena_t[f"{lp}router_w"],
                    "sh_gate_s": arena_t[f"{lp}sh_gate_s"],
                }
                if self.is_v151_hyper:
                    ld.update({
                        "cb_i32": arena_t[f"{lp}cb_i32"],
                        "cb_scale": float(arena_meta["layer_cb_scales"][str(li)]),
                        "gu_pw": arena_t[f"{lp}gu_packed_w2"],
                        "gu_off": arena_t[f"{lp}gu_tile_u2_off"],
                        "gu_rates": arena_t[f"{lp}gu_tile_rates"],
                        "gu_sc": arena_t[f"{lp}gu_blk_scales"],
                        "gu_rsc": arena_t[f"{lp}gu_row_scale"],
                        "dn_pw": arena_t[f"{lp}dn_packed_w2"],
                        "dn_off": arena_t[f"{lp}dn_tile_u2_off"],
                        "dn_rates": arena_t[f"{lp}dn_tile_rates"],
                        "dn_sc": arena_t[f"{lp}dn_blk_scales"],
                        "dn_rsc": arena_t[f"{lp}dn_row_scale"],
                        "hc_anc_S": arena_t[f"{lp}hc_anc_S"] if f"{lp}hc_anc_S" in arena_t else None,
                    })
                    _load_dense(ld, "Q_in_T")
                    if f"{lp}Q_out_i8" in arena_t or f"{lp}Q_out_b4_packed_w2" in arena_t:
                        _load_dense(ld, "Q_out")
                    _load_dense(ld, "sh_gu")
                    _load_dense(ld, "sh_dn")
                    self.moe_bytes += (
                        ld["gu_pw"].nbytes + ld["gu_off"].nbytes + ld["gu_rates"].nbytes + ld["gu_sc"].nbytes + ld["gu_rsc"].nbytes
                        + ld["dn_pw"].nbytes + ld["dn_off"].nbytes + ld["dn_rates"].nbytes + ld["dn_sc"].nbytes + ld["dn_rsc"].nbytes
                    )
                    if ld["hc_anc_S"] is not None:
                        self.bf16_bytes += ld["hc_anc_S"].nbytes
                elif self.is_v151_titan:
                    ld.update({
                        "gu_pw": arena_t[f"{lp}gu_packed_w2"],
                        "gu_off": arena_t[f"{lp}gu_tile_u2_off"],
                        "gu_rates": arena_t[f"{lp}gu_tile_rates"],
                        "gu_sc": arena_t[f"{lp}gu_blk_scales"],
                        "gu_rsc": arena_t[f"{lp}gu_row_scale"],
                        "gu_cb": arena_t[f"{lp}gu_cb_weyl"],
                        "gu_cb_sc": float(arena_meta["layer_gu_cb_scales"][str(li)]),
                        "dn_pw": arena_t[f"{lp}dn_packed_w2"],
                        "dn_off": arena_t[f"{lp}dn_tile_u2_off"],
                        "dn_rates": arena_t[f"{lp}dn_tile_rates"],
                        "dn_sc": arena_t[f"{lp}dn_blk_scales"],
                        "dn_rsc": arena_t[f"{lp}dn_row_scale"],
                        "dn_cb": arena_t[f"{lp}dn_cb_weyl"],
                        "dn_cb_sc": float(arena_meta["layer_dn_cb_scales"][str(li)]),
                        "hc_anc_S": arena_t[f"{lp}hc_anc_S"],
                    })
                    _load_dense(ld, "Q_in_T")
                    _load_dense(ld, "Q_out")
                    _load_dense(ld, "sh_gu")
                    _load_dense(ld, "sh_dn")
                    self.moe_bytes += (
                        ld["gu_pw"].nbytes + ld["gu_off"].nbytes + ld["gu_rates"].nbytes + ld["gu_sc"].nbytes + ld["gu_rsc"].nbytes
                        + ld["dn_pw"].nbytes + ld["dn_off"].nbytes + ld["dn_rates"].nbytes + ld["dn_sc"].nbytes + ld["dn_rsc"].nbytes
                    )
                    self.bf16_bytes += ld["hc_anc_S"].nbytes
                else:
                    ld.update({
                        "cb_i32": arena_t[f"{lp}cb_i32"] if f"{lp}cb_i32" in arena_t else None,
                        "cb_scale": float(arena_meta.get("layer_cb_scales", {}).get(str(li), self.cb_scale)),
                        "Q_in_T_i8": arena_t[f"{lp}Q_in_T_i8"],
                        "Q_in_T_sc": arena_t[f"{lp}Q_in_T_sc"],
                        "gu_pw": arena_t[f"{lp}gu_packed_w2"],
                        "gu_off": arena_t[f"{lp}gu_blk_u2_off"],
                        "gu_rates": arena_t[f"{lp}gu_blk_rates"],
                        "gu_sc": arena_t[f"{lp}gu_blk_scales"],
                        "gu_rsc": arena_t[f"{lp}gu_row_scale"],
                        "dn_pw": arena_t[f"{lp}dn_packed_w2"],
                        "dn_off": arena_t[f"{lp}dn_blk_u2_off"],
                        "dn_rates": arena_t[f"{lp}dn_blk_rates"],
                        "dn_sc": arena_t[f"{lp}dn_blk_scales"],
                        "dn_rsc": arena_t[f"{lp}dn_row_scale"],
                        "sh_gu_i8": arena_t[f"{lp}sh_gu_i8"], "sh_gu_sc": arena_t[f"{lp}sh_gu_sc"],
                        "sh_dn_i8": arena_t[f"{lp}sh_dn_i8"], "sh_dn_sc": arena_t[f"{lp}sh_dn_sc"],
                    })
                    self.moe_bytes += (
                        ld["gu_pw"].nbytes + ld["gu_sc"].nbytes + ld["gu_rsc"].nbytes
                        + ld["dn_pw"].nbytes + ld["dn_sc"].nbytes + ld["dn_rsc"].nbytes
                    )
                    self.w8_bytes += (
                        ld["Q_in_T_i8"].nbytes + ld["Q_in_T_sc"].nbytes
                        + ld["sh_gu_i8"].nbytes + ld["sh_gu_sc"].nbytes
                        + ld["sh_dn_i8"].nbytes + ld["sh_dn_sc"].nbytes
                    )
                self.w8_bytes += (
                    ld["attn_hc_di_i8"].nbytes + ld["attn_hc_di_sc"].nbytes
                    + ld["attn_hc_up_i8"].nbytes + ld["attn_hc_up_sc"].nbytes
                    + ld["mlp_hc_di_i8"].nbytes + ld["mlp_hc_di_sc"].nbytes
                    + ld["mlp_hc_up_i8"].nbytes + ld["mlp_hc_up_sc"].nbytes
                )
                self.bf16_bytes += ld["router_w"].nbytes + ld["sh_gate_s"].nbytes
                if ltype == "linear_attention":
                    ld["dn_idx"] = len(self.deltanet_indices)
                    self.deltanet_indices.append(li)
                    if f"{lp}dn_qkvz_b4_packed_w2" in arena_t:
                        ld["qkvz"] = TitanB4DenseLinear(
                            arena_t[f"{lp}dn_qkvz_b4_packed_w2"], arena_t[f"{lp}dn_qkvz_b4_blk_scales"],
                            arena_t[f"{lp}dn_qkvz_b4_row_scale"], arena_t[f"{lp}dn_qkvz_b4_cb"],
                            float(dense_cbs[f"{lp}dn_qkvz"]),
                        )
                        ld["out_proj"] = TitanB4DenseLinear(
                            arena_t[f"{lp}dn_out_b4_packed_w2"], arena_t[f"{lp}dn_out_b4_blk_scales"],
                            arena_t[f"{lp}dn_out_b4_row_scale"], arena_t[f"{lp}dn_out_b4_cb"],
                            float(dense_cbs[f"{lp}dn_out"]),
                        )
                    else:
                        qkvz_pw = arena_t[f"{lp}dn_qkvz_q4"]
                        out_pw = arena_t[f"{lp}dn_out_q4"]
                        ld["qkvz"] = V12Q4Prepacked({"pw": qkvz_pw, "sc": arena_t[f"{lp}dn_qkvz_sc"], "M": int(qkvz_pw.shape[0]) * 32}, self.device)
                        ld["out_proj"] = V12Q4Prepacked({"pw": out_pw, "sc": arena_t[f"{lp}dn_out_sc"], "M": int(out_pw.shape[0]) * 32}, self.device)
                    self.q4_bytes += ld["qkvz"].nbytes + ld["out_proj"].nbytes
                    ld["w_ab"] = torch.cat([arena_t[f"{lp}in_proj_a"], arena_t[f"{lp}in_proj_b"]], dim=0).contiguous()
                    ld["conv_w"] = arena_t[f"{lp}conv_w"].squeeze(1).contiguous()
                    ld["A_log"] = arena_t[f"{lp}A_log"]
                    ld["dt_bias"] = arena_t[f"{lp}dt_bias"]
                    ld["gnorm_w"] = arena_t[f"{lp}gnorm_w"]
                    self.bf16_bytes += ld["w_ab"].nbytes + ld["conv_w"].nbytes + ld["gnorm_w"].nbytes
                else:
                    ld["fa_idx"] = len(self.full_attn_indices)
                    self.full_attn_indices.append(li)
                    _load_dense(ld, "qkv")
                    _load_dense(ld, "o")
                    ld["q_norm"], ld["k_norm"] = arena_t[f"{lp}q_norm"], arena_t[f"{lp}k_norm"]
                if has_ple:
                    self.ple_layer_idx = li
                    ld["ple_key_proj"] = arena_t[f"{lp}ple_key_proj"]
                    ld["ple_value_proj"] = arena_t[f"{lp}ple_value_proj"]
                    ld["ple_norm_key"] = arena_t[f"{lp}ple_norm_key"]
                    ld["ple_norm_query"] = arena_t[f"{lp}ple_norm_query"]
                    ld["ple_norm_conv"] = arena_t[f"{lp}ple_norm_conv"]
                    cw = arena_t[f"{lp}ple_conv_w"]
                    ld["ple_conv_w"] = cw
                    ld["ple_conv_taps"] = cw.squeeze(1).t().contiguous()
                    self.bf16_bytes += ld["ple_key_proj"].nbytes + ld["ple_value_proj"].nbytes
                    self.cpu_ple = FastCpuPLE(
                        self.model_dir, wmap, li, self.text_cfg,
                        arena_t[f"{lp}ple_layer_multipliers"].cpu(),
                        arena_t[f"{lp}ple_heads_vocab_sizes"].cpu(),
                        arena_t[f"{lp}ple_heads_offsets"].cpu(),
                        max_batch=max(16, max_spec_b),
                        ple_mode=ple_mode,
                    )
                self.layers.append(ld)
                continue

            if use_safetensors:
                lpfx = f"layers.{li}."
                lt = _load_ckpt_keys([k for k in ckpt_wmap if k.startswith(lpfx)])
                ltype = self.layer_types[li]
                has_ple = (li + 1) in ple_ids
                moe: dict[str, Any] = {"col_perm": lt[f"{lpfx}moe.col_perm"], "gu": {}, "dn": {}}
                q4: dict[str, Any] = {}
                aux: dict[str, torch.Tensor] = {}
                for k, v in lt.items():
                    rel = k[len(lpfx):]
                    if rel == "moe.col_scale":
                        moe["col_scale"] = v
                    elif rel.startswith("moe.gu_hsrt."):
                        moe.setdefault("gu_hsrt", {})[rel[len("moe.gu_hsrt."):]] = v
                    elif rel.startswith("moe.dn_hsrt."):
                        moe.setdefault("dn_hsrt", {})[rel[len("moe.dn_hsrt."):]] = v
                    elif rel.startswith("moe.gu."):
                        moe["gu"][rel[len("moe.gu."):]] = v
                    elif rel.startswith("moe.dn."):
                        moe["dn"][rel[len("moe.dn."):]] = v
                    elif rel.startswith("q4."):
                        parts = rel.split(".")
                        q4.setdefault(parts[1], {})[parts[2]] = v
                    elif rel.startswith("aux."):
                        aux[rel[len("aux."):]] = v
                for qp in q4.values():
                    qp["M"] = int(qp["pw"].shape[0]) * 32
                saved = {"layer_type": ltype, "has_ple": has_ple, "moe": moe, "q4": q4, "aux": aux}
                del lt
            else:
                saved = torch.load(self.ckpt_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)

            ltype = saved["layer_type"]
            has_ple = bool(saved["has_ple"])
            moe, q4, aux = saved["moe"], saved["q4"], saved["aux"]
            gu, dn = moe["gu"], moe["dn"]

            # Pack fused W8A16 Hyper-Connections: concat(down [256,8192], inject [4,8192]) -> [260,8192] + permuted up [2048,4,256]!
            a_di_i8, a_di_sc = pack_w8a16_row(torch.cat([aux["attn_hc_down"], aux["attn_hc_inject"]], dim=0), self.device)
            a_up_i8, a_up_sc = pack_hc_up_w8(aux["attn_hc_up"], self.hc_count, self.device)
            m_di_i8, m_di_sc = pack_w8a16_row(torch.cat([aux["mlp_hc_down"], aux["mlp_hc_inject"]], dim=0), self.device)
            m_up_i8, m_up_sc = pack_hc_up_w8(aux["mlp_hc_up"], self.hc_count, self.device)

            # Pack W8A16 Shared Expert
            sh_gu_i8, sh_gu_sc = pack_w8a16_row(aux["sh_gate_up"], self.device)
            sh_dn_i8, sh_dn_sc = pack_w8a16_row(aux["sh_down"], self.device)

            ld: dict[str, Any] = {
                "idx": li,
                "type": ltype,
                "has_ple": has_ple,
                "col_perm": moe["col_perm"].to(self.device, non_blocking=True).contiguous(),
                "gu_pw": gu["packed_w2"].to(self.device, non_blocking=True).contiguous(),
                "gu_off": gu["blk_u2_off"].to(self.device, non_blocking=True).contiguous(),
                "gu_rates": gu["blk_rates"].to(self.device, non_blocking=True).contiguous(),
                "gu_sc": gu["blk_scales"].to(self.device, non_blocking=True).contiguous(),
                "gu_rsc": gu["row_scale"].to(self.device, non_blocking=True).contiguous(),
                "dn_pw": dn["packed_w2"].to(self.device, non_blocking=True).contiguous(),
                "dn_off": dn["blk_u2_off"].to(self.device, non_blocking=True).contiguous(),
                "dn_rates": dn["blk_rates"].to(self.device, non_blocking=True).contiguous(),
                "dn_sc": dn["blk_scales"].to(self.device, non_blocking=True).contiguous(),
                "dn_rsc": dn["row_scale"].to(self.device, non_blocking=True).contiguous(),
                # Fused W8A16 Hyper-Connections
                "attn_hc_norm": (1.0 + aux["attn_hc_norm"].float()).to(self.device).contiguous(),
                "attn_hc_di_i8": a_di_i8, "attn_hc_di_sc": a_di_sc,
                "attn_hc_up_i8": a_up_i8, "attn_hc_up_sc": a_up_sc,
                "mlp_hc_norm": (1.0 + aux["mlp_hc_norm"].float()).to(self.device).contiguous(),
                "mlp_hc_di_i8": m_di_i8, "mlp_hc_di_sc": m_di_sc,
                "mlp_hc_up_i8": m_up_i8, "mlp_hc_up_sc": m_up_sc,
                # Exact BF16 router + Fused W8A16 Shared Expert
                "router_w": aux["router_w"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "sh_gu_i8": sh_gu_i8, "sh_gu_sc": sh_gu_sc,
                "sh_dn_i8": sh_dn_i8, "sh_dn_sc": sh_dn_sc,
                "sh_gate_s": aux["sh_gate_s"].to(self.device, dtype=torch.bfloat16).contiguous(),
            }
            if "col_scale" in moe and moe["col_scale"] is not None:
                ld["col_scale"] = moe["col_scale"].to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
            if "gu_hsrt" in moe and moe["gu_hsrt"] is not None:
                gh = moe["gu_hsrt"]
                ld["gu_U_q4"] = gh["U_q4"].to(self.device, non_blocking=True).contiguous()
                ld["gu_U_sc"] = gh["U_sc"].to(self.device, non_blocking=True).contiguous()
                ld["gu_V_q4"] = gh["V_q4"].to(self.device, non_blocking=True).contiguous()
                ld["gu_V_sc"] = gh["V_sc"].to(self.device, non_blocking=True).contiguous()
                self.hsrt_bytes += ld["gu_U_q4"].nbytes + ld["gu_U_sc"].nbytes + ld["gu_V_q4"].nbytes + ld["gu_V_sc"].nbytes
            if "dn_hsrt" in moe and moe["dn_hsrt"] is not None:
                dh = moe["dn_hsrt"]
                ld["dn_U_q4"] = dh["U_q4"].to(self.device, non_blocking=True).contiguous()
                ld["dn_U_sc"] = dh["U_sc"].to(self.device, non_blocking=True).contiguous()
                ld["dn_V_q4"] = dh["V_q4"].to(self.device, non_blocking=True).contiguous()
                ld["dn_V_sc"] = dh["V_sc"].to(self.device, non_blocking=True).contiguous()
                self.hsrt_bytes += ld["dn_U_q4"].nbytes + ld["dn_U_sc"].nbytes + ld["dn_V_q4"].nbytes + ld["dn_V_sc"].nbytes
            self.moe_bytes += (
                ld["gu_pw"].nbytes + ld["gu_sc"].nbytes + ld["gu_rsc"].nbytes
                + ld["dn_pw"].nbytes + ld["dn_sc"].nbytes + ld["dn_rsc"].nbytes
            )
            self.w8_bytes += (
                a_di_i8.nbytes + a_di_sc.nbytes + a_up_i8.nbytes + a_up_sc.nbytes
                + m_di_i8.nbytes + m_di_sc.nbytes + m_up_i8.nbytes + m_up_sc.nbytes
                + sh_gu_i8.nbytes + sh_gu_sc.nbytes + sh_dn_i8.nbytes + sh_dn_sc.nbytes
            )
            self.bf16_bytes += ld["router_w"].nbytes + ld["sh_gate_s"].nbytes

            if ltype == "linear_attention":
                ld["dn_idx"] = len(self.deltanet_indices)
                self.deltanet_indices.append(li)
                ld["qkvz"] = V12Q4Prepacked(q4["qkvz"], self.device)
                ld["out_proj"] = V12Q4Prepacked(q4["out_proj"], self.device)
                self.q4_bytes += ld["qkvz"].nbytes + ld["out_proj"].nbytes
                ld["w_ab"] = torch.cat([aux["in_proj_a"], aux["in_proj_b"]], dim=0).to(self.device, dtype=torch.bfloat16).contiguous()
                ld["conv_w"] = aux["conv_w"].squeeze(1).to(self.device, dtype=torch.bfloat16).contiguous()
                ld["A_log"] = aux["A_log"].to(self.device, dtype=torch.float32).contiguous()
                ld["dt_bias"] = aux["dt_bias"].to(self.device, dtype=torch.float32).contiguous()
                ld["gnorm_w"] = aux["gnorm_w"].to(self.device, dtype=torch.bfloat16).contiguous()
                self.bf16_bytes += ld["w_ab"].nbytes + ld["conv_w"].nbytes + ld["gnorm_w"].nbytes
            else:
                ld["fa_idx"] = len(self.full_attn_indices)
                self.full_attn_indices.append(li)
                qkv_i8, qkv_sc = pack_w8a16_row(aux["qkv"], self.device)
                o_i8, o_sc = pack_w8a16_row(aux["o_proj"], self.device)
                ld["qkv_i8"], ld["qkv_sc"] = qkv_i8, qkv_sc
                ld["o_i8"], ld["o_sc"] = o_i8, o_sc
                self.w8_bytes += qkv_i8.nbytes + qkv_sc.nbytes + o_i8.nbytes + o_sc.nbytes
                ld["q_norm"] = (1.0 + aux["q_norm"].float()).to(self.device).contiguous()
                ld["k_norm"] = (1.0 + aux["k_norm"].float()).to(self.device).contiguous()

            if has_ple:
                self.ple_layer_idx = li
                ld["ple_key_proj"] = aux["ple_key_proj"].to(self.device, dtype=torch.bfloat16).contiguous()
                ld["ple_value_proj"] = aux["ple_value_proj"].to(self.device, dtype=torch.bfloat16).contiguous()
                ld["ple_norm_key"] = (1.0 + aux["ple_norm_key"].float()).to(self.device).contiguous()
                ld["ple_norm_query"] = (1.0 + aux["ple_norm_query"].float()).to(self.device).contiguous()
                ld["ple_norm_conv"] = (1.0 + aux["ple_norm_conv"].float()).to(self.device).contiguous()
                cw = aux["ple_conv_w"].to(self.device, dtype=torch.bfloat16).contiguous()
                ld["ple_conv_w"] = cw
                ld["ple_conv_taps"] = cw.squeeze(1).t().contiguous()
                self.bf16_bytes += ld["ple_key_proj"].nbytes + ld["ple_value_proj"].nbytes
                self.cpu_ple = FastCpuPLE(
                    self.model_dir, wmap, li, self.text_cfg,
                    aux["ple_layer_multipliers"], aux["ple_heads_vocab_sizes"], aux["ple_heads_offsets"],
                    max_batch=max(16, max_spec_b),
                    ple_mode=ple_mode,
                )

            self.layers.append(ld)
            del saved

        # 5. Compact Runtime States + Reversible Rank-1 Rollback Buffers (DeltaNet 30L + PLE Conv1D + Q4-KV 10L!)
        n_dn = len(self.deltanet_indices)
        n_fa = len(self.full_attn_indices)
        conv_dim = 2 * self.dn_k_heads * self.dn_head_dim + self.dn_v_heads * self.dn_head_dim  # 8192
        self.conv_states = torch.zeros((n_dn, conv_dim, 3), dtype=torch.bfloat16, device=self.device)
        self.rec_states = torch.zeros((n_dn, self.dn_v_heads, 128, 128), dtype=torch.float32, device=self.device)
        self.ple_conv_state = torch.zeros((1, self.hc_hidden, 9), dtype=torch.bfloat16, device=self.device)

        if load_native_mtp:
            self.conv_backup = torch.empty_like(self.conv_states)
            self.conv_hist = torch.empty((n_dn, self.max_spec_b, conv_dim), dtype=torch.bfloat16, device=self.device)
            self.rb_k = torch.empty((n_dn, self.max_spec_b, self.dn_k_heads, 128), dtype=torch.float32, device=self.device)
            self.rb_delta = torch.empty((n_dn, self.max_spec_b, self.dn_v_heads, 128), dtype=torch.float32, device=self.device)
            self.rb_decay = torch.empty((n_dn, self.max_spec_b, self.dn_v_heads), dtype=torch.float32, device=self.device)
            self.rb_fb_states = torch.empty((max_rb_fb_slots, 128, 128), dtype=torch.float32, device=self.device)
            self.rb_fb_slot = torch.full((n_dn, self.dn_v_heads), -1, dtype=torch.int32, device=self.device)
            self.rb_fb_counter = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.ple_conv_backup = torch.empty_like(self.ple_conv_state)
            self.ple_conv_hist = torch.empty((self.max_spec_b, self.hc_hidden), dtype=torch.bfloat16, device=self.device)
        else:
            self.conv_backup = self.conv_hist = self.rb_k = self.rb_delta = self.rb_decay = None
            self.rb_fb_states = self.rb_fb_slot = self.rb_fb_counter = None
            self.ple_conv_backup = self.ple_conv_hist = None

        if self.use_q4_kv:
            self.k_q4 = torch.zeros((n_fa, self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device)
            self.k_sc = torch.zeros((n_fa, self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device)
            self.v_q4 = torch.zeros((n_fa, self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device)
            self.v_sc = torch.zeros((n_fa, self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device)
            self.k_cache = self.v_cache = None
            if self.use_xnor_kv:
                self.k_xnor = torch.zeros((n_fa, self.num_kv_heads, max_seq_len, 8), dtype=torch.int32, device=self.device)
                self.k_c_rms = torch.zeros((n_fa, self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device)
                self.mu_k = torch.zeros((n_fa, self.num_kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
                self.mu_k_cnt = [0] * n_fa
            else:
                self.k_xnor = self.k_c_rms = self.mu_k = None
                self.mu_k_cnt = []
        else:
            self.k_cache = torch.zeros((n_fa, self.num_kv_heads, max_seq_len, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.v_cache = torch.zeros((n_fa, self.num_kv_heads, max_seq_len, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.k_q4 = self.k_sc = self.v_q4 = self.v_sc = None
            self.k_xnor = self.k_c_rms = self.mu_k = None
            self.mu_k_cnt = []

        # 6. Load Qwen4 Native MTP Head (0-copy V4-Trellis 0.24 GiB inside .qlut15 OR Q4 0.47 GiB from base model!)
        self.mtp: dict[str, Any] | None = None
        self.mtp_bytes = 0
        mtp_keys = sorted([k for k in wmap if k.startswith("mtp.")])
        if load_native_mtp and use_arena and ("mtp.gu_packed_w2" in arena_t):
            mtp_is_titan = ("mtp.gu_cb_weyl" in arena_t)
            mtp_is_hyper = (not mtp_is_titan) and ("mtp.gu_tile_u2_off" in arena_t)
            self.mtp = {
                "use_v4_moe": (not mtp_is_titan) and (not mtp_is_hyper),
                "use_titan_b4_moe": mtp_is_titan,
                "use_hyper_v4_moe": mtp_is_hyper,
                "pre_emb_norm": arena_t["mtp.pre_emb_norm"],
                "pre_hid_norm": arena_t["mtp.pre_hid_norm"],
                "fc_e_i8": arena_t["mtp.fc_e_i8"], "fc_e_sc": arena_t["mtp.fc_e_sc"],
                "fc_h_i8": arena_t["mtp.fc_h_i8"], "fc_h_sc": arena_t["mtp.fc_h_sc"],
                "attn_hc_norm": arena_t["mtp.attn_hc_norm"],
                "attn_hc_di_i8": arena_t["mtp.attn_hc_di_i8"], "attn_hc_di_sc": arena_t["mtp.attn_hc_di_sc"],
                "attn_hc_up_i8": arena_t["mtp.attn_hc_up_i8"], "attn_hc_up_sc": arena_t["mtp.attn_hc_up_sc"],
                "qkv_i8": arena_t["mtp.qkv_i8"], "qkv_sc": arena_t["mtp.qkv_sc"],
                "o_i8": arena_t["mtp.o_i8"], "o_sc": arena_t["mtp.o_sc"],
                "q_norm": arena_t["mtp.q_norm"], "k_norm": arena_t["mtp.k_norm"],
                "mlp_hc_norm": arena_t["mtp.mlp_hc_norm"],
                "mlp_hc_di_i8": arena_t["mtp.mlp_hc_di_i8"], "mlp_hc_di_sc": arena_t["mtp.mlp_hc_di_sc"],
                "mlp_hc_up_i8": arena_t["mtp.mlp_hc_up_i8"], "mlp_hc_up_sc": arena_t["mtp.mlp_hc_up_sc"],
                "router_w": arena_t["mtp.router_w"],
                "gu_pw": arena_t["mtp.gu_packed_w2"],
                "gu_off": arena_t["mtp.gu_tile_u2_off" if (mtp_is_titan or mtp_is_hyper) else "mtp.gu_blk_u2_off"],
                "gu_rates": arena_t["mtp.gu_tile_rates" if (mtp_is_titan or mtp_is_hyper) else "mtp.gu_blk_rates"],
                "gu_sc": arena_t["mtp.gu_blk_scales"], "gu_rsc": arena_t["mtp.gu_row_scale"],
                "dn_pw": arena_t["mtp.dn_packed_w2"],
                "dn_off": arena_t["mtp.dn_tile_u2_off" if (mtp_is_titan or mtp_is_hyper) else "mtp.dn_blk_u2_off"],
                "dn_rates": arena_t["mtp.dn_tile_rates" if (mtp_is_titan or mtp_is_hyper) else "mtp.dn_blk_rates"],
                "dn_sc": arena_t["mtp.dn_blk_scales"], "dn_rsc": arena_t["mtp.dn_row_scale"],
                "sh_gu_i8": arena_t["mtp.sh_gu_i8"], "sh_gu_sc": arena_t["mtp.sh_gu_sc"],
                "sh_dn_i8": arena_t["mtp.sh_dn_i8"], "sh_dn_sc": arena_t["mtp.sh_dn_sc"],
                "sh_gate_s": arena_t["mtp.sh_gate_s"],
                "fin_norm": arena_t["mtp.fin_norm"],
                "fin_dn_i8": arena_t["mtp.fin_dn_i8"], "fin_dn_sc": arena_t["mtp.fin_dn_sc"],
                "fin_up_i8": arena_t["mtp.fin_up_i8"], "fin_up_sc": arena_t["mtp.fin_up_sc"],
                "fin_up_row_i8": arena_t["mtp.fin_up_row_i8"], "fin_up_row_sc": arena_t["mtp.fin_up_row_sc"],
                "k_q4": torch.zeros((self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device),
                "k_sc": torch.zeros((self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device),
                "v_q4": torch.zeros((self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device),
                "v_sc": torch.zeros((self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device),
            }
            if mtp_is_titan:
                self.mtp["gu_cb"] = arena_t["mtp.gu_cb_weyl"]
                self.mtp["gu_cb_sc"] = float(arena_meta["mtp_gu_cb_scale"])
                self.mtp["dn_cb"] = arena_t["mtp.dn_cb_weyl"]
                self.mtp["dn_cb_sc"] = float(arena_meta["mtp_dn_cb_scale"])
            elif mtp_is_hyper:
                self.mtp["cb_i32"] = arena_t["mtp.cb_i32"]
                self.mtp["cb_scale"] = float(arena_meta["mtp_cb_scale"])
            if "mtp.m15_align_i8" in arena_t:
                self.mtp["m15_align_i8"] = arena_t["mtp.m15_align_i8"]
                self.mtp["m15_align_sc"] = arena_t["mtp.m15_align_sc"]
            for k, v in self.mtp.items():
                if isinstance(v, torch.Tensor) and k not in ("k_q4", "k_sc", "v_q4", "v_sc"):
                    self.mtp_bytes += v.nbytes
            print(
                f"[QWEN4 NATIVE MTP (.QLUT15 ZERO-COPY V4-TRELLIS)] 0.0s | "
                f"{self.mtp_bytes/(1024**2):.1f} MiB VRAM (-240 MiB saved vs Q4, 0-copy {self.mtp_shortlist_k//1024}K shortlist!)",
                flush=True,
            )
        elif load_native_mtp and len(mtp_keys) >= 25:
            t_mtp = time.perf_counter()
            msd = _load_model_keys(mtp_keys)
            fc_e_i8, fc_e_sc = pack_w8a16_row(msd["mtp.fc_embedding.weight"], self.device)
            fc_h_i8, fc_h_sc = pack_w8a16_row(msd["mtp.fc_hidden.weight"], self.device)
            ma_di_i8, ma_di_sc = pack_w8a16_row(torch.cat([
                msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"],
                msd["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"],
            ], dim=0), self.device)
            ma_up_i8, ma_up_sc = pack_hc_up_w8(msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"], self.hc_count, self.device)
            mm_di_i8, mm_di_sc = pack_w8a16_row(torch.cat([
                msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"],
                msd["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"],
            ], dim=0), self.device)
            mm_up_i8, mm_up_sc = pack_hc_up_w8(msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"], self.hc_count, self.device)
            mf_dn_i8, mf_dn_sc = pack_w8a16_row(msd["mtp.hyper_connection_mixer.input_mix_weight_down.weight"], self.device)
            mf_up_i8, mf_up_sc = pack_hc_up_w8(msd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"], self.hc_count, self.device)
            mf_up_row_i8, mf_up_row_sc = pack_w8a16_row(msd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"], self.device)

            mqkv_i8, mqkv_sc = pack_w8a16_row(torch.cat([
                msd["mtp.layers.0.self_attn.q_proj.weight"],
                msd["mtp.layers.0.self_attn.k_proj.weight"],
                msd["mtp.layers.0.self_attn.v_proj.weight"],
            ], dim=0), self.device)
            mo_i8, mo_sc = pack_w8a16_row(msd["mtp.layers.0.self_attn.o_proj.weight"], self.device)

            m_gu_q4, m_gu_sc = pack_mtp_moe_q4(msd["mtp.layers.0.mlp.experts.gate_up_proj"], self.device)
            m_dn_q4, m_dn_sc = pack_mtp_moe_q4(msd["mtp.layers.0.mlp.experts.down_proj"], self.device)

            msh_gu_i8, msh_gu_sc = pack_w8a16_row(torch.cat([
                msd["mtp.layers.0.mlp.shared_expert.gate_proj.weight"],
                msd["mtp.layers.0.mlp.shared_expert.up_proj.weight"],
            ], dim=0), self.device)
            msh_dn_i8, msh_dn_sc = pack_w8a16_row(msd["mtp.layers.0.mlp.shared_expert.down_proj.weight"], self.device)

            self.mtp = {
                "pre_emb_norm": (1.0 + msd["mtp.pre_fc_norm_embedding.weight"].float()).to(self.device).contiguous(),
                "pre_hid_norm": (1.0 + msd["mtp.pre_fc_norm_hidden.weight"].float()).to(self.device).contiguous(),
                "fc_e_i8": fc_e_i8, "fc_e_sc": fc_e_sc,
                "fc_h_i8": fc_h_i8, "fc_h_sc": fc_h_sc,
                "attn_hc_norm": (1.0 + msd["mtp.layers.0.attn_hyper_connection.hc_norm.weight"].float()).to(self.device).contiguous(),
                "attn_hc_di_i8": ma_di_i8, "attn_hc_di_sc": ma_di_sc,
                "attn_hc_up_i8": ma_up_i8, "attn_hc_up_sc": ma_up_sc,
                "qkv_i8": mqkv_i8, "qkv_sc": mqkv_sc, "o_i8": mo_i8, "o_sc": mo_sc,
                "q_norm": (1.0 + msd["mtp.layers.0.self_attn.q_norm.weight"].float()).to(self.device).contiguous(),
                "k_norm": (1.0 + msd["mtp.layers.0.self_attn.k_norm.weight"].float()).to(self.device).contiguous(),
                "mlp_hc_norm": (1.0 + msd["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"].float()).to(self.device).contiguous(),
                "mlp_hc_di_i8": mm_di_i8, "mlp_hc_di_sc": mm_di_sc,
                "mlp_hc_up_i8": mm_up_i8, "mlp_hc_up_sc": mm_up_sc,
                "router_w": msd["mtp.layers.0.mlp.gate.weight"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "gu_q4": m_gu_q4, "gu_sc": m_gu_sc, "dn_q4": m_dn_q4, "dn_sc": m_dn_sc,
                "sh_gu_i8": msh_gu_i8, "sh_gu_sc": msh_gu_sc,
                "sh_dn_i8": msh_dn_i8, "sh_dn_sc": msh_dn_sc,
                "sh_gate_s": msd["mtp.layers.0.mlp.shared_expert_gate.weight"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fin_norm": (1.0 + msd["mtp.hyper_connection_mixer.hc_norm.weight"].float()).to(self.device).contiguous(),
                "fin_dn_i8": mf_dn_i8, "fin_dn_sc": mf_dn_sc,
                "fin_up_i8": mf_up_i8, "fin_up_sc": mf_up_sc,
                "fin_up_row_i8": mf_up_row_i8, "fin_up_row_sc": mf_up_row_sc,
                "k_q4": torch.zeros((self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device),
                "k_sc": torch.zeros((self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device),
                "v_q4": torch.zeros((self.num_kv_heads, max_seq_len, 32), dtype=torch.int32, device=self.device),
                "v_sc": torch.zeros((self.num_kv_heads, max_seq_len), dtype=torch.float16, device=self.device),
            }
            for k, v in self.mtp.items():
                if isinstance(v, torch.Tensor) and k not in ("k_q4", "k_sc", "v_q4", "v_sc"):
                    self.mtp_bytes += v.nbytes
            del msd
            print(
                f"[QWEN4 NATIVE MTP READY] {time.perf_counter()-t_mtp:.1f}s | "
                f"{self.mtp_bytes/(1024**2):.1f} MiB VRAM (Q4 256E MoE + W8A16 HC/QSA + 0-copy {self.mtp_shortlist_k//1024}K shortlist!)",
                flush=True,
            )

        # 6b. Optional 5-Step EAGLE-3 Multi-Step MTP Rollout Adapter (~5.5 MiB W8+BF16, active ONLY on j >= 1!)
        self.eagle3: dict[str, torch.Tensor] | None = None
        self.eagle3_enabled: bool = False
        self.eagle3_bytes: int = 0
        e3_path: Path | None = None
        if self.mtp is not None and eagle3_adapter_path:
            if str(eagle3_adapter_path) == "auto":
                for ename in ("eagle3_v2_v151_hyper.pt", "eagle3_mtp_v146.pt"):
                    cand = self.ckpt_dir / ename
                    if cand.exists():
                        e3_path = cand
                        break
            else:
                cand = Path(eagle3_adapter_path)
                if cand.exists():
                    e3_path = cand
        if e3_path is not None:
            e3_raw = torch.load(e3_path, map_location="cpu", weights_only=False)
            esd = e3_raw["state_dict"] if "state_dict" in e3_raw else e3_raw
            br_in_i8, br_in_sc = pack_w8a16_row(esd["br_in.weight"], self.device)
            br_out_i8, br_out_sc = pack_w8a16_row(esd["br_out.weight"], self.device)
            self.eagle3 = {
                "br_mix_m": esd["br_mix_m"].float().to(self.device).contiguous(),
                "br_mix_p": esd["br_mix_p"].float().to(self.device).contiguous(),
                "br_sc": esd["br_sc"].float().to(self.device).contiguous(),
                "br_bias": esd["br_bias"].float().to(self.device).contiguous(),
                "br_norm_w": esd["br_norm.weight"].float().to(self.device).contiguous(),
                "br_norm_b": esd["br_norm.bias"].float().to(self.device).contiguous(),
                "br_in_i8": br_in_i8, "br_in_sc": br_in_sc,
                "br_in_b": esd["br_in.bias"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "br_out_i8": br_out_i8, "br_out_sc": br_out_sc,
                "br_out_b": esd["br_out.bias"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fc_e_A": esd["fc_e.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fc_e_B": esd["fc_e.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fc_h_A": esd["fc_h.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fc_h_B": esd["fc_h.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "q_proj_A": esd["q_proj.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "q_proj_B": esd["q_proj.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "o_proj_A": esd["o_proj.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "o_proj_B": esd["o_proj.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fin_dn_A": esd["fin_dn.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fin_dn_B": esd["fin_dn.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fin_up_A": esd["fin_up.A"].to(self.device, dtype=torch.bfloat16).contiguous(),
                "fin_up_B": esd["fin_up.B"].to(self.device, dtype=torch.bfloat16).contiguous(),
            }
            self.eagle3_bytes = sum(t.nbytes for t in self.eagle3.values())
            self.eagle3_enabled = True
            del e3_raw, esd
            print(
                f"[EAGLE-3 MTP ADAPTER READY] {e3_path.name} -> {self.eagle3_bytes/(1024**2):.2f} MiB VRAM "
                f"(StateBridge W8 + 6x r=24 LoRAs on j>=1; GC-FWHT-KV={'ON' if self.use_gc_fwht_kv else 'OFF'})",
                flush=True,
            )

        # 6c. Optional 2-Pass Parallel Block Diffusion Drafter (`HyperDFlash` ~52 MiB BF16, 0.40ms for K=8..12!)
        self.dflash: Any = None
        self.dflash_bytes: int = 0
        df_path: Path | None = None
        if dflash_path:
            if str(dflash_path) == "auto":
                cand = self.ckpt_dir / "dflash_v151_hyper.pt"
                if cand.exists():
                    df_path = cand
            else:
                cand = Path(dflash_path)
                if cand.exists():
                    df_path = cand
        if df_path is not None:
            from quinarylut.runtime.dflash_drafter import HyperDFlashDrafter
            self.dflash, df_extra = HyperDFlashDrafter.load_checkpoint(df_path, device=self.device, dtype=torch.bfloat16)
            self.dflash_bytes = sum(p.nbytes for p in self.dflash.parameters())
            print(
                f"[HYPER DFLASH READY] {df_path.name} -> {self.dflash_bytes/(1024**2):.1f} MiB VRAM "
                f"(2-Pass Parallel Block Diffusion max_k={self.dflash.max_k}, d={self.dflash.d_model}, win={self.dflash.ctx_win})",
                flush=True,
            )

        # Graph caches + stateful multi-turn cursor
        self._g_b1: dict[str, Any] | None = None
        self._g_verify: dict[int, dict[str, Any]] = {}
        self._g_verify_xnor: dict[int, dict[str, Any]] = {}
        self._g_prefill_xnor: dict[int, dict[str, Any]] = {}
        self._g_mtp_chain: dict[int, dict[str, Any]] = {}
        self._g_mtp_sync: dict[int, dict[str, Any]] = {}
        self._g_dflash: dict[tuple[int, bool, bool], dict[str, Any]] = {}
        self._pld: PromptLookupDrafter | None = None
        self.cur_pos: int = 0
        self.last_h4: torch.Tensor | None = None

        # Pre-allocate ALL static C++ scratch buffers (g_sc, g_v12, g_xnor) for B=16 BEFORE any CUDA Graph capture
        # so later B=16 prefill / eval_logits_sequence NEVER reallocates & invalidates captured graph pointers!
        _d16 = torch.zeros((16, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        if self.full_attn_indices:
            _fa0 = self.layers[self.full_attn_indices[0]]
            _ = self._dense_proj(_d16, _fa0, "qkv")
        if self.deltanet_indices:
            _dn0 = self.layers[self.deltanet_indices[0]]
            _ = _dn0["qkvz"](_d16)
            _d16_4k = torch.zeros((16, self.dn_v_heads * self.dn_head_dim), dtype=torch.bfloat16, device=self.device)
            _ = _dn0["out_proj"](_d16_4k)
            del _d16_4k
        if isinstance(self.lm_head, HybridW8Q4LMHead) and self.lm_head.use_cone:
            _ = self.lm_head.argmax_full(_d16)
        else:
            _ = self.lm_head(_d16)
        _ = v145_router_topk8_bf16(_d16, self.layers[0]["router_w"], self.norm_topk_prob)
        del _d16
        if self.use_xnor_kv and self.k_xnor is not None:
            _q16 = torch.zeros((16, self.num_q_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
            _p16 = torch.arange(16, dtype=torch.long, device=self.device)
            _ = v151_gqa_q4_xnor_asdc_decode_gpupos(
                _q16, _q16, self.mu_k[0], self.k_xnor[0], self.k_c_rms[0],
                self.k_q4[0], self.k_sc[0], self.v_q4[0], self.v_sc[0],
                _p16, n_chunks=self.xnor_chunks, sm_scale=self.sm_scale,
            )
            del _q16, _p16

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc_gib = torch.cuda.memory_allocated(self.device) / (1024**3)
        res_gib = torch.cuda.memory_reserved(self.device) / (1024**3)
        kv_kb = (5.078125 + (0.5078125 if self.mtp is not None else 0.0)) if self.use_q4_kv else 20.0
        eng_tag = (
            "V151EngineQwen4 (Q_in + Coalesced V4-Trellis + .qlut15)"
            if self.is_v151_arena
            else ("V15EngineQwen4 (V4-Trellis+CS-BFP+H-SRT)" if self.is_v15 else "V145EngineQwen4")
        )
        hsrt_str = f" | HSRT={self.hsrt_bytes/(1024**3):.3f}" if self.hsrt_bytes > 0 else ""
        print(
            f"[{eng_tag} READY] {time.perf_counter()-t0:.1f}s | MoE={self.moe_bytes/(1024**3):.3f}{hsrt_str} | "
            f"Q4={self.q4_bytes/(1024**3):.3f} | W8={self.w8_bytes/(1024**3):.3f} | MTP={self.mtp_bytes/(1024**3):.3f} | "
            f"ALLOC VRAM={alloc_gib:.3f} GiB (res={res_gib:.3f} GiB, max_seq={max_seq_len}, KV={kv_kb:.2f} KB/tok)",
            flush=True,
        )

    def reset_cache(self) -> None:
        self.conv_states.zero_()
        self.rec_states.zero_()
        self.ple_conv_state.zero_()
        if self.cpu_ple is not None:
            self.cpu_ple.reset()
        if self.use_q4_kv:
            self.k_q4.zero_(); self.k_sc.zero_(); self.v_q4.zero_(); self.v_sc.zero_()
            if self.use_xnor_kv and self.k_xnor is not None:
                self.k_xnor.zero_(); self.k_c_rms.zero_(); self.mu_k.zero_()
                self.mu_k_cnt = [0] * len(self.full_attn_indices)
        elif self.k_cache is not None:
            self.k_cache.zero_(); self.v_cache.zero_()
        if self.mtp is not None:
            self.mtp["k_q4"].zero_(); self.mtp["k_sc"].zero_(); self.mtp["v_q4"].zero_(); self.mtp["v_sc"].zero_()
        self.cur_pos = 0
        self.last_h4 = None
        self._pld = None
        self._kv_tokens: list[int] = []

    def _embed(self, tok_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_uva_ok:
            return v14_uva_embed_lookup(tok_ids, self.embed_w)
        return F.embedding(tok_ids, self.embed_w)

    def _lm_head_logits_perm(self, h_fin: torch.Tensor, max_rows: int | None = None) -> torch.Tensor:
        if max_rows is not None and isinstance(self.lm_head, (V12Q4Linear, HybridW8Q4LMHead)):
            return self.lm_head(h_fin, max_rows=max_rows)
        return self.lm_head(h_fin)

    def _lm_head_argmax(self, h_fin: torch.Tensor, shortlist: bool = False) -> torch.Tensor:
        if shortlist and self.mtp_shortlist_k > 0:
            loc = self._lm_head_logits_perm(h_fin, max_rows=self.mtp_shortlist_k).argmax(dim=-1)
            return self.vocab_perm.index_select(0, loc)
        if isinstance(self.lm_head, HybridW8Q4LMHead):
            loc = self.lm_head.argmax_full(h_fin)
        else:
            loc = self._lm_head_logits_perm(h_fin).argmax(dim=-1)
        if self.vocab_perm is not None:
            return self.vocab_perm.index_select(0, loc)
        return loc

    def _dense_proj(self, x: torch.Tensor, ld: dict[str, Any], name: str) -> torch.Tensor:
        if f"{name}_b4_pw" in ld:
            return titan_b4_dense_gemv(x, ld[f"{name}_b4_pw"], ld[f"{name}_b4_sc"], ld[f"{name}_b4_rsc"], ld[f"{name}_b4_cb"], ld[f"{name}_b4_cb_sc"])
        return v145_w8a16_gemv(x, ld[f"{name}_i8"], ld[f"{name}_sc"])

    def _shared_expert_add(self, x: torch.Tensor, y_routed: torch.Tensor, ld: dict[str, Any]) -> torch.Tensor:
        if "sh_gu_b4_pw" in ld:
            gu = self._dense_proj(x, ld, "sh_gu")
            g, u = gu.chunk(2, dim=-1)
            z = (F.silu(g.float()) * u.float()).to(x.dtype).contiguous()
            y_sh = self._dense_proj(z, ld, "sh_dn")
            gs = torch.sigmoid(F.linear(x, ld["sh_gate_s"]).float())
            return (y_routed.float() + gs * y_sh.float()).to(x.dtype)
        return v145_shared_expert_w8_add(
            x, y_routed, ld["sh_gu_i8"], ld["sh_gu_sc"], ld["sh_dn_i8"], ld["sh_dn_sc"], ld["sh_gate_s"]
        )

    def _final_mix(self, h4: torch.Tensor) -> torch.Tensor:
        hn_f = v145_grouped_rmsnorm(h4, self.final_mixer["norm"], self.hidden_size, self.eps)
        mf = F.silu(v145_w8a16_gemv(hn_f, self.final_mixer["dn_i8"], self.final_mixer["dn_sc"]) * 0.25)
        return v145_hc_up_mix_w8(mf, hn_f, self.final_mixer["up_i8"], self.final_mixer["up_sc"])

    def _ple_forward(self, h: torch.Tensor, ple_emb: torch.Tensor, ld: dict[str, Any], *, record_trace: bool = False) -> torch.Tensor:
        B = h.shape[0]
        # Use deterministic batch-invariant v145_bf16_gemv_exact for B <= 8 so B=1 and MTP B>1 are 100% bit-identical!
        if B <= 8:
            key_p = v145_bf16_gemv_exact(ple_emb, ld["ple_key_proj"])
            val = v145_bf16_gemv_exact(ple_emb, ld["ple_value_proj"])
        else:
            key_p = F.linear(ple_emb, ld["ple_key_proj"])
            val = F.linear(ple_emb, ld["ple_value_proj"])
        key_n = v145_grouped_rmsnorm(key_p, ld["ple_norm_key"], self.hidden_size, self.eps).view(B, self.hc_count, self.hidden_size)
        q_n = v145_grouped_rmsnorm(h, ld["ple_norm_query"], self.hidden_size, self.eps).view(B, self.hc_count, self.hidden_size)
        gate = (key_n * q_n).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(self.hidden_size)))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(1)).flatten(-2)
        gv_n = v145_grouped_rmsnorm(gv, ld["ple_norm_conv"], self.hidden_size, self.eps)

        if record_trace and self.ple_conv_backup is not None and self.ple_conv_hist is not None:
            self.ple_conv_backup.copy_(self.ple_conv_state)
            self.ple_conv_hist[:B].copy_(gv_n)

        if B <= 8:
            # Exact identical tap formula for B=1 and B=2..8 -> ZERO cuDNN 1-ULP drift between B=1 and MTP!
            st = self.ple_conv_state[0]  # [8192, 9]
            taps = ld["ple_conv_taps"]   # [4, 8192]
            t0, t1, t2, t3 = taps[0], taps[1], taps[2], taps[3]
            if B == 1:
                cur = gv_n[0]
                conv_out = st[:, 0] * t0 + st[:, 3] * t1 + st[:, 6] * t2 + cur * t3
                st_shift = st[:, 1:].clone()
                st[:, :-1].copy_(st_shift)
                st[:, -1].copy_(cur)
                return gv + F.silu(conv_out).unsqueeze(0)
            outs = []
            for bi in range(B):
                cur = gv_n[bi]
                outs.append(F.silu(st[:, 0] * t0 + st[:, 3] * t1 + st[:, 6] * t2 + cur * t3))
                st_shift = st[:, 1:].clone()
                st[:, :-1].copy_(st_shift)
                st[:, -1].copy_(cur)
            return gv + torch.stack(outs, dim=0)
        x_cat = torch.cat([self.ple_conv_state, gv_n.t().unsqueeze(0)], dim=2)
        conv_out = F.conv1d(x_cat, ld["ple_conv_w"], groups=self.hc_hidden, dilation=3)
        self.ple_conv_state.copy_(x_cat[:, :, -9:])
        return gv + F.silu(conv_out[0].t())

    def _forward_chunk_h4(
        self,
        tok_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        ple_emb: torch.Tensor | None,
        *,
        record_trace: bool = False,
        n_kv_splits: int | None = None,
        xnor_seq_len: int = 0,
        xnor_use_gpupos: bool = False,
    ) -> torch.Tensor:
        """Forward B tokens (1 <= B <= 16) through all 40 layers -> 4-stream h4 [B, 8192] bf16!"""
        B = int(tok_ids.shape[0])
        h = self._embed(tok_ids).repeat(1, self.hc_count)
        sp = self.splitkv_splits if n_kv_splits is None else int(n_kv_splits)
        use_split = (sp > 1) and self.use_q4_kv

        for ld in self.layers:
            if ld["has_ple"] and ple_emb is not None:
                h = h + self._ple_forward(h, ple_emb, ld, record_trace=record_trace)

            # 1. Fused W8A16 Attention Hyper-Connection!
            hn = v145_grouped_rmsnorm(h, ld["attn_hc_norm"], self.hidden_size, self.eps)
            mix, inj_a = v145_hc_down_inj_w8(hn, ld["attn_hc_di_i8"], ld["attn_hc_di_sc"], rank=self.hc_lowrank, hc_count=self.hc_count)
            x_attn = v145_hc_up_mix_w8(mix, hn, ld["attn_hc_up_i8"], ld["attn_hc_up_sc"])

            if ld["type"] == "linear_attention":
                di = ld["dn_idx"]
                qkvz = ld["qkvz"](x_attn)
                ab = v145_bf16_gemv_exact(x_attn, ld["w_ab"])
                if record_trace and self.rb_k is not None:
                    core = v14_deltanet_step_trace(
                        qkvz[:, :8192], qkvz[:, 8192:], ab[:, : self.dn_v_heads], ab[:, self.dn_v_heads :],
                        self.conv_states[di], ld["conv_w"], ld["A_log"], ld["dt_bias"],
                        self.rec_states[di], ld["gnorm_w"],
                        conv_backup_layer=self.conv_backup[di],
                        conv_hist_layer=self.conv_hist[di],
                        rb_k_layer=self.rb_k[di],
                        rb_delta_layer=self.rb_delta[di],
                        rb_decay_layer=self.rb_decay[di],
                        rb_fb_states=self.rb_fb_states,
                        rb_fb_slot_layer=self.rb_fb_slot[di],
                        rb_fb_counter=self.rb_fb_counter,
                        reset_fb_counter=(di == 0),
                        num_k_heads=self.dn_k_heads, num_v_heads=self.dn_v_heads,
                        eps=self.eps, use_sigmoid_gate=True,
                    )
                else:
                    core = v14_deltanet_step_trace(
                        qkvz[:, :8192], qkvz[:, 8192:], ab[:, : self.dn_v_heads], ab[:, self.dn_v_heads :],
                        self.conv_states[di], ld["conv_w"], ld["A_log"], ld["dt_bias"],
                        self.rec_states[di], ld["gnorm_w"],
                        num_k_heads=self.dn_k_heads, num_v_heads=self.dn_v_heads,
                        eps=self.eps, use_sigmoid_gate=True,
                    )
                y_attn = ld["out_proj"](core)
            else:
                fi = ld["fa_idx"]
                qkv = self._dense_proj(x_attn, ld, "qkv")
                if self.use_q4_kv:
                    q_out, gate_out = v145_qsa_prep_qkv_q4write(
                        qkv, ld["q_norm"], ld["k_norm"], self.cos_table, self.sin_table, pos_ids,
                        self.k_q4[fi], self.k_sc[fi], self.v_q4[fi], self.v_sc[fi],
                        num_q=self.num_q_heads, num_kv=self.num_kv_heads, eps=self.eps,
                    )
                    if self.use_xnor_kv and self.k_xnor is not None:
                        # Update per-head mean mu_k ONLY on first 256 post-sink prefill tokens (never during CUDA Graph / decode!)
                        if (not torch.cuda.is_current_stream_capturing()) and self.mu_k_cnt[fi] < 256:
                            p_min = int(pos_ids[0].item())
                            if p_min >= 16:
                                k_off = self.num_q_heads * self.head_dim * 2
                                k_raw = qkv[:, k_off : k_off + self.num_kv_heads * self.head_dim].view(B, self.num_kv_heads, self.head_dim)
                                k_n = _rmsnorm_1p(k_raw, ld["k_norm"], self.eps)
                                cos_p = self.cos_table.index_select(0, pos_ids).unsqueeze(1)
                                sin_p = self.sin_table.index_select(0, pos_ids).unsqueeze(1)
                                _, k_rope = _apply_partial_rope(k_n, k_n, cos_p, sin_p)
                                take = min(B, 256 - self.mu_k_cnt[fi])
                                old_c = self.mu_k_cnt[fi]
                                new_c = old_c + take
                                self.mu_k[fi] = (self.mu_k[fi] * old_c + k_rope[:take].float().sum(dim=0)) / float(new_c)
                                self.mu_k_cnt[fi] = new_c
                        # Single 2-warp fused CUDA kernel (~1.5 us/layer, 0 Python ops, 100% CUDA-Graph safe!)
                        v151_kv_xnor_pack_from_qkv(
                            qkv, ld["k_norm"], self.cos_table, self.sin_table,
                            self.mu_k[fi], pos_ids, self.k_xnor[fi], self.k_c_rms[fi],
                            num_q=self.num_q_heads, num_kv=self.num_kv_heads, eps=self.eps,
                        )

                    if self.use_xnor_kv and xnor_use_gpupos and self.k_xnor is not None:
                        attn_out = v151_gqa_q4_xnor_asdc_decode_gpupos(
                            q_out, gate_out, self.mu_k[fi], self.k_xnor[fi], self.k_c_rms[fi],
                            self.k_q4[fi], self.k_sc[fi], self.v_q4[fi], self.v_sc[fi],
                            pos_ids, n_chunks=self.xnor_chunks, sm_scale=self.sm_scale,
                        ).reshape(B, -1)
                    elif self.use_xnor_kv and xnor_seq_len >= 2048 and self.k_xnor is not None:
                        # Blazing Two-Stage 1-Bit XNOR + Sink(16)+Local(256) + 2-FLOP ASDC Sparse Q4-KV (~0.3 ms for 10L @ 256K!)
                        attn_out = v151_gqa_q4_xnor_asdc_decode(
                            q_out, gate_out, self.mu_k[fi], self.k_xnor[fi], self.k_c_rms[fi],
                            self.k_q4[fi], self.k_sc[fi], self.v_q4[fi], self.v_sc[fi],
                            seq_len=xnor_seq_len, n_chunks=self.xnor_chunks, sm_scale=self.sm_scale,
                        ).reshape(B, -1)
                    elif sp > 1:
                        attn_out = v145_gqa_q4_decode_splitkv(
                            q_out, gate_out.reshape(B, -1), self.k_q4[fi], self.k_sc[fi], self.v_q4[fi], self.v_sc[fi],
                            pos_ids, sm_scale=self.sm_scale, n_splits=sp,
                        )
                    else:
                        attn_out = v14_gqa_q4_decode(
                            q_out, gate_out.reshape(B, -1), self.k_q4[fi], self.k_sc[fi], self.v_q4[fi], self.v_sc[fi],
                            pos_ids, sm_scale=self.sm_scale,
                        )
                else:
                    cos = self.cos_table.index_select(0, pos_ids)
                    sin = self.sin_table.index_select(0, pos_ids)
                    q_gate = qkv[:, : self.num_q_heads * self.head_dim * 2].view(B, self.num_q_heads, self.head_dim * 2)
                    q_raw, gate = torch.chunk(q_gate, 2, dim=-1)
                    k_raw = qkv[:, self.num_q_heads * self.head_dim * 2 : self.num_q_heads * self.head_dim * 2 + self.num_kv_heads * self.head_dim].view(B, self.num_kv_heads, self.head_dim)
                    v_raw = qkv[:, self.num_q_heads * self.head_dim * 2 + self.num_kv_heads * self.head_dim :].view(B, self.num_kv_heads, self.head_dim)
                    q = _rmsnorm_1p(q_raw, ld["q_norm"], self.eps)
                    k = _rmsnorm_1p(k_raw, ld["k_norm"], self.eps)
                    q, k = _apply_partial_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
                    self.k_cache[fi].index_copy_(1, pos_ids, k.transpose(0, 1))
                    self.v_cache[fi].index_copy_(1, pos_ids, v_raw.transpose(0, 1))
                    attn_out = v12_gqa_decode(q, gate.reshape(B, -1), self.k_cache[fi], self.v_cache[fi], pos_ids, sm_scale=self.sm_scale)
                y_attn = self._dense_proj(attn_out, ld, "o")

            v145_hc_resid_add_inplace(h, y_attn, inj_a)

            # 2. Fused W8A16 MLP Hyper-Connection + 1-Launch Router + L2-Cached MoE + Fused Shared!
            hn = v145_grouped_rmsnorm(h, ld["mlp_hc_norm"], self.hidden_size, self.eps)
            mix, inj_m = v145_hc_down_inj_w8(hn, ld["mlp_hc_di_i8"], ld["mlp_hc_di_sc"], rank=self.hc_lowrank, hc_count=self.hc_count)
            x_mlp = v145_hc_up_mix_w8(mix, hn, ld["mlp_hc_up_i8"], ld["mlp_hc_up_sc"])

            topk_ids, topk_w = v145_router_topk8_bf16(x_mlp, ld["router_w"], self.norm_topk_prob)
            if self.is_v151_hyper:
                if self.active_top_k < 8:
                    topk_ids = topk_ids[:, : self.active_top_k].contiguous()
                    tw_s = topk_w[:, : self.active_top_k]
                    topk_w = (tw_s / tw_s.sum(dim=-1, keepdim=True).clamp_min(1e-9)).contiguous()
                x_moe_in = self._dense_proj(x_mlp, ld, "Q_in_T")
                y_rot = hyper_v4_moe_routed_forward(
                    x_moe_in, topk_ids, topk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                    ld["cb_i32"], ld["cb_scale"],
                )
                y_routed = self._dense_proj(y_rot, ld, "Q_out") if ("Q_out_i8" in ld or "Q_out_b4_pw" in ld) else y_rot
                y_mlp = self._shared_expert_add(x_mlp, y_routed, ld)
                if ld.get("hc_anc_S") is not None:
                    hyper_hc_resid_add_anc_inplace(h, y_mlp, inj_m, ld["hc_anc_S"])
                else:
                    v145_hc_resid_add_inplace(h, y_mlp, inj_m)
                continue
            elif self.is_v151_titan:
                x_moe_in = self._dense_proj(x_mlp, ld, "Q_in_T")
                y_rot = titan_b4_moe_routed_forward(
                    x_moe_in, topk_ids, topk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"], ld["gu_cb"], ld["gu_cb_sc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"], ld["dn_cb"], ld["dn_cb_sc"],
                )
                y_routed = self._dense_proj(y_rot, ld, "Q_out")
                y_mlp = self._shared_expert_add(x_mlp, y_routed, ld)
                titan_hc_resid_add_anc_inplace(h, y_mlp, inj_m, ld["hc_anc_S"])
                continue
            elif self.is_v15:
                cb_use = ld["cb_i32"] if (ld.get("cb_i32") is not None) else self.cb_i32
                cb_sc_use = ld.get("cb_scale", self.cb_scale)
                if "Q_in_T_i8" in ld:
                    x_moe_in = v145_w8a16_gemv(x_mlp, ld["Q_in_T_i8"], ld["Q_in_T_sc"])
                    y_routed = v15_v4moe_routed_forward(
                        x_moe_in, topk_ids, topk_w,
                        ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                        ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                        cb_use, cb_sc_use,
                    )
                else:
                    y_routed = v15_v4moe_routed_forward(
                        x_mlp, topk_ids, topk_w,
                        ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                        ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                        self.cb_i32, self.cb_scale,
                        col_perm=ld["col_perm"], col_scale=ld.get("col_scale"),
                        gu_U_q4=ld.get("gu_U_q4"), gu_U_sc=ld.get("gu_U_sc"),
                        gu_V_q4=ld.get("gu_V_q4"), gu_V_sc=ld.get("gu_V_sc"),
                        dn_U_q4=ld.get("dn_U_q4"), dn_U_sc=ld.get("dn_U_sc"),
                        dn_V_q4=ld.get("dn_V_q4"), dn_V_sc=ld.get("dn_V_sc"),
                    )
            else:
                y_routed = v14_moe_routed_forward(
                    x_mlp, topk_ids, topk_w,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                    self.cb_u32, self.cb_scale, col_perm=ld["col_perm"],
                )
            y_mlp = v145_shared_expert_w8_add(
                x_mlp, y_routed, ld["sh_gu_i8"], ld["sh_gu_sc"], ld["sh_dn_i8"], ld["sh_dn_sc"], ld["sh_gate_s"]
            )
            v145_hc_resid_add_inplace(h, y_mlp, inj_m)

        return h

    def set_eagle3_enabled(self, enabled: bool) -> None:
        """Toggle 5-step EAGLE-3 rollout adapter on/off (clears cached MTP chain graphs on switch)."""
        new_val = bool(enabled) and (self.eagle3 is not None)
        if new_val != self.eagle3_enabled:
            self.eagle3_enabled = new_val
            self._g_mtp_chain.clear()

    def _eagle3_bridge_state(self, h_mtp: torch.Tensor, h_prev: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """CUDA-Graph-ready StateBridge mapping MTP hidden state -> true target h39 manifold (~18 us on L4!)."""
        e3 = self.eagle3
        assert e3 is not None
        T = int(h_mtp.shape[0])
        hm_f = h_mtp.float()
        hp_f = h_prev.float()
        base = (
            torch.matmul(e3["br_mix_m"], hm_f.view(T, self.hc_count, self.hidden_size))
            + torch.matmul(e3["br_mix_p"], hp_f.view(T, self.hc_count, self.hidden_size))
        ).reshape(T, self.hc_hidden) * e3["br_sc"] + e3["br_bias"]
        hm_n = F.layer_norm(hm_f, (self.hc_hidden,), e3["br_norm_w"], e3["br_norm_b"], 1e-5)
        feat = torch.cat([hm_n, emb.float()], dim=-1).to(torch.bfloat16).contiguous()
        hid = F.silu(v145_w8a16_gemv(feat, e3["br_in_i8"], e3["br_in_sc"]) + e3["br_in_b"]).contiguous()
        delta = v145_w8a16_gemv(hid, e3["br_out_i8"], e3["br_out_sc"]) + e3["br_out_b"]
        return (base + delta.float()).to(torch.bfloat16).contiguous()

    def _mtp_forward_step(
        self,
        prev_h4: torch.Tensor,     # [T, 8192] bf16
        tok_ids: torch.Tensor,     # [T] long
        pos_ids: torch.Tensor,     # [T] long
        *,
        kv_only: bool = False,
        apply_lora: bool = False,
        pre_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact Qwen4 Native MTP 1-layer step (j=0 native; j>=1 optional EAGLE-3 LoRAs!)."""
        m = self.mtp
        assert m is not None
        e3 = self.eagle3
        use_lora = bool(apply_lora and self.eagle3_enabled and e3 is not None and not kv_only)
        T = int(prev_h4.shape[0])

        # Exact verified Qwen4 MTP fusion: fc_hidden(grouped_norm(h4)) + fc_embedding(norm(emb))
        emb_t = pre_emb if pre_emb is not None else self._embed(tok_ids)
        en = v145_grouped_rmsnorm(emb_t, m["pre_emb_norm"], self.hidden_size, self.eps)                 # [T, 2048]
        hn4 = v145_grouped_rmsnorm(prev_h4, m["pre_hid_norm"], self.hidden_size, self.eps)              # [T, 8192]
        fe_raw = v145_w8a16_gemv(en, m["fc_e_i8"], m["fc_e_sc"])
        if use_lora:
            fe_raw = fe_raw + F.linear(F.linear(en, e3["fc_e_A"]), e3["fc_e_B"])
        fe = fe_raw.unsqueeze(1)                                                                        # [T, 1, 2048]
        hn4_flat = hn4.view(T * self.hc_count, self.hidden_size)
        fh_raw = v145_w8a16_gemv(hn4_flat, m["fc_h_i8"], m["fc_h_sc"])
        if use_lora:
            fh_raw = fh_raw + F.linear(F.linear(hn4_flat, e3["fc_h_A"]), e3["fc_h_B"])
        fh = fh_raw.view(T, self.hc_count, self.hidden_size)
        h = (fh + fe).flatten(-2).contiguous()  # [T, 8192]

        # Attn HC + QSA Q4-KV Write (+ Decode if not kv_only)
        hn = v145_grouped_rmsnorm(h, m["attn_hc_norm"], self.hidden_size, self.eps)
        mix, inj_a = v145_hc_down_inj_w8(hn, m["attn_hc_di_i8"], m["attn_hc_di_sc"], rank=self.hc_lowrank, hc_count=self.hc_count)
        x_a = v145_hc_up_mix_w8(mix, hn, m["attn_hc_up_i8"], m["attn_hc_up_sc"])

        qkv = v145_w8a16_gemv(x_a, m["qkv_i8"], m["qkv_sc"])
        if use_lora:
            qkv[:, : self.num_q_heads * self.head_dim * 2].add_(F.linear(F.linear(x_a, e3["q_proj_A"]), e3["q_proj_B"]))
        q_out, gate_out = v145_qsa_prep_qkv_q4write(
            qkv, m["q_norm"], m["k_norm"], self.cos_table, self.sin_table, pos_ids,
            m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
            num_q=self.num_q_heads, num_kv=self.num_kv_heads, eps=self.eps,
        )
        if kv_only:
            return None, None

        if self.use_xnor_kv:
            # O(1) constant-time Sink(16) + Local(1024) Q4-KV FlashDecode (~0.03 ms at 1K..1M context!)
            attn_out = v151_gqa_q4_window_decode(
                q_out, gate_out.reshape(T, -1), m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
                pos_ids, local_win=1024, sm_scale=self.sm_scale,
            )
        elif self.splitkv_splits > 1:
            attn_out = v145_gqa_q4_decode_splitkv(
                q_out, gate_out.reshape(T, -1), m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
                pos_ids, sm_scale=self.sm_scale, n_splits=self.splitkv_splits,
            )
        else:
            attn_out = v14_gqa_q4_decode(
                q_out, gate_out.reshape(T, -1), m["k_q4"], m["k_sc"], m["v_q4"], m["v_sc"],
                pos_ids, sm_scale=self.sm_scale,
            )
        y_a = v145_w8a16_gemv(attn_out, m["o_i8"], m["o_sc"])
        if use_lora:
            y_a = y_a + F.linear(F.linear(attn_out, e3["o_proj_A"]), e3["o_proj_B"])
        v145_hc_resid_add_inplace(h, y_a, inj_a)

        # MLP HC + Top-8 Q4 MoE + W8A16 Shared Expert
        hn = v145_grouped_rmsnorm(h, m["mlp_hc_norm"], self.hidden_size, self.eps)
        mix, inj_m = v145_hc_down_inj_w8(hn, m["mlp_hc_di_i8"], m["mlp_hc_di_sc"], rank=self.hc_lowrank, hc_count=self.hc_count)
        x_m = v145_hc_up_mix_w8(mix, hn, m["mlp_hc_up_i8"], m["mlp_hc_up_sc"])

        topk_ids, topk_w = v145_router_topk8_bf16(x_m, m["router_w"], self.norm_topk_prob)
        if m.get("use_hyper_v4_moe", False):
            y_r = hyper_v4_moe_routed_forward(
                x_m, topk_ids, topk_w,
                m["gu_pw"], m["gu_off"], m["gu_rates"], m["gu_sc"], m["gu_rsc"],
                m["dn_pw"], m["dn_off"], m["dn_rates"], m["dn_sc"], m["dn_rsc"],
                m["cb_i32"], m["cb_scale"],
            )
        elif m.get("use_titan_b4_moe", False):
            y_r = titan_b4_moe_routed_forward(
                x_m, topk_ids, topk_w,
                m["gu_pw"], m["gu_off"], m["gu_rates"], m["gu_sc"], m["gu_rsc"], m["gu_cb"], m["gu_cb_sc"],
                m["dn_pw"], m["dn_off"], m["dn_rates"], m["dn_sc"], m["dn_rsc"], m["dn_cb"], m["dn_cb_sc"],
            )
        elif m.get("use_v4_moe", False):
            y_r = v15_v4moe_routed_forward(
                x_m, topk_ids, topk_w,
                m["gu_pw"], m["gu_off"], m["gu_rates"], m["gu_sc"], m["gu_rsc"],
                m["dn_pw"], m["dn_off"], m["dn_rates"], m["dn_sc"], m["dn_rsc"],
                self.cb_i32, self.cb_scale,
            )
        else:
            y_r = v145_mtp_moe_q4_forward(x_m, topk_ids, topk_w, m["gu_q4"], m["gu_sc"], m["dn_q4"], m["dn_sc"])
        y_m = v145_shared_expert_w8_add(x_m, y_r, m["sh_gu_i8"], m["sh_gu_sc"], m["sh_dn_i8"], m["sh_dn_sc"], m["sh_gate_s"])
        v145_hc_resid_add_inplace(h, y_m, inj_m)

        # MTP final HC mixer -> Optional MTP-M15 Closed-Form Aligner -> Zero-Copy Shortlist argmax!
        hn_f = v145_grouped_rmsnorm(h, m["fin_norm"], self.hidden_size, self.eps)
        if use_lora:
            dn_out = v145_w8a16_gemv(hn_f, m["fin_dn_i8"], m["fin_dn_sc"]) + F.linear(F.linear(hn_f, e3["fin_dn_A"]), e3["fin_dn_B"])
            mf = F.silu(dn_out * 0.25).contiguous()
            up_out = v145_w8a16_gemv(mf, m["fin_up_row_i8"], m["fin_up_row_sc"]) + F.linear(F.linear(mf, e3["fin_up_A"]), e3["fin_up_B"])
            uf = torch.sigmoid(up_out).view(T, self.hc_count, self.hidden_size)
            h_fin = ((hn_f.view(T, self.hc_count, self.hidden_size) * uf).sum(dim=1) * 0.25).to(h.dtype).contiguous()
        else:
            mf = F.silu(v145_w8a16_gemv(hn_f, m["fin_dn_i8"], m["fin_dn_sc"]) * 0.25)
            h_fin = v145_hc_up_mix_w8(mf, hn_f, m["fin_up_i8"], m["fin_up_sc"])
        if "m15_align_i8" in m:
            h_fin = v145_w8a16_gemv(h_fin, m["m15_align_i8"], m["m15_align_sc"])
        tok_next = self._lm_head_argmax(h_fin, shortlist=True)
        return h, tok_next

    # =========================================================================
    # EXACT REAL-CUDA EVALUATION METHODS (PPL, HIDDEN, LOGITS)
    # =========================================================================
    @torch.inference_mode()
    def eval_hidden_sequence(self, token_ids: list[int], chunk_size: int = 12) -> torch.Tensor:
        self.reset_cache()
        S = len(token_ids)
        ple_all = self.cpu_ple.step_seq(token_ids) if self.cpu_ple is not None else None
        h_parts = []
        for s0 in range(0, S, chunk_size):
            s1 = min(S, s0 + chunk_size)
            t_in = torch.tensor(token_ids[s0:s1], dtype=torch.long, device=self.device)
            p_in = torch.arange(s0, s1, dtype=torch.long, device=self.device)
            pe = ple_all[s0:s1].to(self.device, non_blocking=True) if ple_all is not None else None
            h4 = self._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            h_parts.append(self._final_mix(h4))
        return torch.cat(h_parts, dim=0)

    @torch.inference_mode()
    def eval_logits_sequence(self, token_ids: list[int], chunk_size: int = 12) -> torch.Tensor:
        h_all = self.eval_hidden_sequence(token_ids, chunk_size=chunk_size)
        out = []
        for s0 in range(0, h_all.shape[0], chunk_size):
            lp = self._lm_head_logits_perm(h_all[s0 : s0 + chunk_size]).float()
            if self.inv_vocab_perm is not None:
                lp = lp.index_select(-1, self.inv_vocab_perm)
            out.append(lp)
        return torch.cat(out, dim=0)

    # =========================================================================
    # CUDA GRAPHS (B=1, VERIFY B=2..8, AND NATIVE MTP DRAFT CHAIN!)
    # =========================================================================
    def _save_state_snapshot(self, pos_range: tuple[int, int] | None = None) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "conv": self.conv_states.clone(),
            "rec": self.rec_states.clone(),
            "ple": self.ple_conv_state.clone(),
            "cpu_ple": self.cpu_ple.snapshot() if self.cpu_ple is not None else None,
            "pos_range": pos_range,
        }
        sl = slice(pos_range[0], pos_range[1]) if pos_range is not None else slice(None)
        if self.use_q4_kv:
            snap["kv"] = (
                self.k_q4[:, :, sl].clone(), self.k_sc[:, :, sl].clone(),
                self.v_q4[:, :, sl].clone(), self.v_sc[:, :, sl].clone(),
            )
            if self.use_xnor_kv and self.k_xnor is not None:
                snap["xnor"] = (self.k_xnor[:, :, sl].clone(), self.k_c_rms[:, :, sl].clone())
        else:
            snap["kv"] = (self.k_cache[:, :, sl].clone(), self.v_cache[:, :, sl].clone())
        if self.mtp is not None:
            snap["mtp_kv"] = (
                self.mtp["k_q4"][:, sl].clone(), self.mtp["k_sc"][:, sl].clone(),
                self.mtp["v_q4"][:, sl].clone(), self.mtp["v_sc"][:, sl].clone(),
            )
        return snap

    def _restore_state_snapshot(self, snap: dict[str, Any]) -> None:
        self.conv_states.copy_(snap["conv"])
        self.rec_states.copy_(snap["rec"])
        self.ple_conv_state.copy_(snap["ple"])
        if self.cpu_ple is not None and snap["cpu_ple"] is not None:
            self.cpu_ple.restore(*snap["cpu_ple"])
        pr = snap.get("pos_range")
        sl = slice(pr[0], pr[1]) if pr is not None else slice(None)
        if self.use_q4_kv:
            self.k_q4[:, :, sl].copy_(snap["kv"][0]); self.k_sc[:, :, sl].copy_(snap["kv"][1])
            self.v_q4[:, :, sl].copy_(snap["kv"][2]); self.v_sc[:, :, sl].copy_(snap["kv"][3])
            if "xnor" in snap and self.k_xnor is not None:
                self.k_xnor[:, :, sl].copy_(snap["xnor"][0]); self.k_c_rms[:, :, sl].copy_(snap["xnor"][1])
        else:
            self.k_cache[:, :, sl].copy_(snap["kv"][0]); self.v_cache[:, :, sl].copy_(snap["kv"][1])
        if self.mtp is not None and "mtp_kv" in snap:
            self.mtp["k_q4"][:, sl].copy_(snap["mtp_kv"][0]); self.mtp["k_sc"][:, sl].copy_(snap["mtp_kv"][1])
            self.mtp["v_q4"][:, sl].copy_(snap["mtp_kv"][2]); self.mtp["v_sc"][:, sl].copy_(snap["mtp_kv"][3])

    @torch.inference_mode()
    def capture_graph_b1(self) -> None:
        if self._g_b1 is not None:
            return
        snap = self._save_state_snapshot(pos_range=(0, 4))
        tok_in = torch.full((1,), 100, dtype=torch.long, device=self.device)
        pos_in = torch.ones((1,), dtype=torch.long, device=self.device)
        ple_in = torch.zeros((1, self.hidden_size), dtype=torch.bfloat16, device=self.device)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                h4 = self._forward_chunk_h4(tok_in, pos_in, ple_in if self.cpu_ple is not None else None, record_trace=False)
                _ = self._lm_head_argmax(self._final_mix(h4), shortlist=False)
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            h4_g = self._forward_chunk_h4(tok_in, pos_in, ple_in if self.cpu_ple is not None else None, record_trace=False)
            pred_g = self._lm_head_argmax(self._final_mix(h4_g), shortlist=False)
        torch.cuda.synchronize()
        self._g_b1 = {"graph": g, "tok_in": tok_in, "pos_in": pos_in, "ple_in": ple_in, "h4_out": h4_g, "pred": pred_g}
        self._restore_state_snapshot(snap)

    @torch.inference_mode()
    def capture_mtp_graphs(self, draft_k: int) -> None:
        B = draft_k + 1
        assert self.mtp is not None and B <= self.max_spec_b
        if draft_k in self._g_mtp_chain and B in self._g_verify:
            return
        snap = self._save_state_snapshot(pos_range=(0, max(16, B + 4)))

        if draft_k not in self._g_mtp_chain:
            h4_in = torch.zeros((1, self.hc_hidden), dtype=torch.bfloat16, device=self.device)
            tok_in = torch.full((1,), 100, dtype=torch.long, device=self.device)
            mtp_pos = torch.arange(draft_k, dtype=torch.long, device=self.device)
            draft_toks = torch.zeros((B,), dtype=torch.long, device=self.device)

            def _mtp_body():
                draft_toks[0:1].copy_(tok_in)
                hc, tc = h4_in, tok_in
                use_e3 = bool(self.eagle3_enabled and self.eagle3 is not None)
                for j in range(draft_k):
                    emb_c = self._embed(tc)
                    hm_o, tc_next = self._mtp_forward_step(
                        hc, tc, mtp_pos[j : j + 1],
                        kv_only=False, apply_lora=(use_e3 and j >= 1), pre_emb=emb_c,
                    )
                    draft_toks[j + 1 : j + 2].copy_(tc_next)
                    if j + 1 < draft_k:
                        hc = self._eagle3_bridge_state(hm_o, hc, emb_c) if use_e3 else hm_o
                        tc = tc_next

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _mtp_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _mtp_body()
            torch.cuda.synchronize()
            self._g_mtp_chain[draft_k] = {
                "graph": g, "h4_in": h4_in, "tok_in": tok_in, "mtp_pos": mtp_pos, "draft_toks": draft_toks,
            }

        if B not in self._g_verify:
            tok_v = torch.full((B,), 100, dtype=torch.long, device=self.device)
            pos_v = torch.arange(1, 1 + B, dtype=torch.long, device=self.device)
            ple_v = torch.zeros((B, self.hidden_size), dtype=torch.bfloat16, device=self.device)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    h4 = self._forward_chunk_h4(tok_v, pos_v, ple_v if self.cpu_ple is not None else None, record_trace=True)
                    _ = self._lm_head_argmax(self._final_mix(h4), shortlist=False)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h4_g = self._forward_chunk_h4(tok_v, pos_v, ple_v if self.cpu_ple is not None else None, record_trace=True)
                preds_g = self._lm_head_argmax(self._final_mix(h4_g), shortlist=False)
            torch.cuda.synchronize()
            self._g_verify[B] = {
                "graph": g, "tok_in": tok_v, "pos_in": pos_v, "ple_in": ple_v, "h4_out": h4_g, "preds": preds_g,
            }

        # Capture tiny CUDA Graphs for fast 0.08ms MTP KV sync (for n_sync = 1..draft_k+1)
        for ns in range(1, draft_k + 2):
            if ns not in self._g_mtp_sync:
                h_s = torch.zeros((ns, self.hc_hidden), dtype=torch.bfloat16, device=self.device)
                t_s = torch.full((ns,), 100, dtype=torch.long, device=self.device)
                p_s = torch.arange(ns, dtype=torch.long, device=self.device)
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._mtp_forward_step(h_s, t_s, p_s, kv_only=True)
                torch.cuda.current_stream(self.device).wait_stream(s)
                gs = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gs):
                    self._mtp_forward_step(h_s, t_s, p_s, kv_only=True)
                torch.cuda.synchronize()
                self._g_mtp_sync[ns] = {"graph": gs, "h_in": h_s, "t_in": t_s, "p_in": p_s}

        self._restore_state_snapshot(snap)

    # =========================================================================
    # PREFILL & STATEFUL MULTI-TURN APPEND PREFILL
    # =========================================================================
    @torch.inference_mode()
    def capture_xnor_prefill_graph(self, chunk_size: int = 16) -> None:
        if chunk_size in self._g_prefill_xnor:
            return
        snap = self._save_state_snapshot(pos_range=(4096, 4096 + chunk_size))
        tok_p = torch.full((chunk_size,), 100, dtype=torch.long, device=self.device)
        pos_p = torch.arange(4096, 4096 + chunk_size, dtype=torch.long, device=self.device)
        ple_p = torch.zeros((chunk_size, self.hidden_size), dtype=torch.bfloat16, device=self.device)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._forward_chunk_h4(
                    tok_p, pos_p, ple_p if self.cpu_ple is not None else None,
                    record_trace=False, xnor_use_gpupos=True,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            h4_g = self._forward_chunk_h4(
                tok_p, pos_p, ple_p if self.cpu_ple is not None else None,
                record_trace=False, xnor_use_gpupos=True,
            )
        torch.cuda.synchronize()
        self._g_prefill_xnor[chunk_size] = {
            "graph": g, "tok_in": tok_p, "pos_in": pos_p, "ple_in": ple_p, "h4_out": h4_g,
        }
        self._restore_state_snapshot(snap)

    @torch.inference_mode()
    def append_prefill(self, new_tokens: list[int], *, chunk_size: int = 12, update_mtp_kv: bool = True) -> tuple[torch.Tensor, int]:
        """Append new tokens onto live KV/DeltaNet/PLE cache (supports both turn-1 prefill & multi-turn follow-ups!)."""
        assert len(new_tokens) >= 1
        S = len(new_tokens)
        start_pos = self.cur_pos
        ple_all = self.cpu_ple.step_seq(new_tokens) if self.cpu_ple is not None else None
        tok_all_g = torch.tensor(new_tokens, dtype=torch.long, device=self.device)
        pos_off_c = torch.arange(chunk_size, dtype=torch.long, device=self.device)

        use_pf_graph = bool(self.use_xnor_kv and self.k_xnor is not None and chunk_size <= 16 and (start_pos + S) >= 32768 + chunk_size)
        if use_pf_graph:
            self.capture_xnor_prefill_graph(chunk_size)
        pfg = self._g_prefill_xnor.get(chunk_size) if use_pf_graph else None

        # If continuing from a previous turn, sync the MTP slot for (prev_last_h4, new_tokens[0]) at pos = start_pos - 1!
        if update_mtp_kv and self.mtp is not None and self.last_h4 is not None and start_pos > 0:
            p0_g = torch.tensor([start_pos - 1], dtype=torch.long, device=self.device)
            self._mtp_forward_step(self.last_h4, tok_all_g[0:1], p0_g, kv_only=True)

        h4_prev_tail: torch.Tensor | None = None
        last_h4 = None
        for s0 in range(0, S, chunk_size):
            s1 = min(S, s0 + chunk_size)
            cur_n = s1 - s0
            t_in = tok_all_g[s0:s1]
            use_xnor_pf = bool(self.use_xnor_kv and (start_pos + s0) >= 32768)
            need_mtp = (not self.use_xnor_kv) or (S <= 2048) or (s0 < 32) or (s1 >= S - 1088)

            if pfg is not None and use_xnor_pf and cur_n == chunk_size and (not need_mtp):
                pfg["tok_in"].copy_(t_in)
                pfg["pos_in"].copy_(pos_off_c + (start_pos + s0))
                if ple_all is not None:
                    pfg["ple_in"].copy_(ple_all[s0:s1], non_blocking=True)
                pfg["graph"].replay()
                h4 = pfg["h4_out"]
            else:
                p_in = pos_off_c[:cur_n] + (start_pos + s0)
                pe = ple_all[s0:s1].to(self.device, non_blocking=True) if ple_all is not None else None
                h4 = self._forward_chunk_h4(t_in, p_in, pe, record_trace=False, xnor_use_gpupos=use_xnor_pf)

            # Stream MTP KV update incrementally (when O(1) Window MTP is active, only Sink + tail 1088 tokens are needed!)
            if update_mtp_kv and self.mtp is not None and need_mtp:
                p_in_m = pos_off_c[:cur_n] + (start_pos + s0)
                if h4_prev_tail is not None:
                    p_link = torch.tensor([start_pos + s0 - 1], dtype=torch.long, device=self.device)
                    self._mtp_forward_step(h4_prev_tail, t_in[0:1], p_link, kv_only=True)
                if cur_n >= 2:
                    self._mtp_forward_step(h4[:-1], t_in[1:], p_in_m[:-1], kv_only=True)
                h4_prev_tail = h4[-1:].clone()
            elif update_mtp_kv and self.mtp is not None:
                h4_prev_tail = h4[-1:].clone()
            last_h4 = h4[-1:]

        assert last_h4 is not None
        self.cur_pos = start_pos + S
        self.last_h4 = last_h4.clone()
        if not hasattr(self, "_kv_tokens") or start_pos == 0:
            self._kv_tokens = list(new_tokens)
        elif len(self._kv_tokens) == start_pos:
            self._kv_tokens.extend(new_tokens)
        else:
            self._kv_tokens = []
        first_tok = int(self._lm_head_argmax(self._final_mix(self.last_h4), shortlist=False).item())
        return self.last_h4, first_tok

    @torch.inference_mode()
    def prefill(self, prompt_ids: list[int], *, chunk_size: int = 12, update_mtp_kv: bool = True) -> tuple[torch.Tensor, int]:
        self.reset_cache()
        return self.append_prefill(prompt_ids, chunk_size=chunk_size, update_mtp_kv=update_mtp_kv)

    # =========================================================================
    # B=1 CUDA-GRAPH GENERATION (FAST W8A16 BASELINE & EXACTNESS REFERENCE)
    # =========================================================================
    @torch.inference_mode()
    def step_b1_graphed(self, tok_id: int, pos: int) -> int:
        if self._g_b1 is None:
            self.capture_graph_b1()
        g = self._g_b1
        assert g is not None
        g["tok_in"].fill_(int(tok_id))
        g["pos_in"].fill_(int(pos))
        if self.cpu_ple is not None:
            g["ple_in"].copy_(self.cpu_ple.step_batch_pinned([int(tok_id)]), non_blocking=True)
        g["graph"].replay()
        self.last_h4 = g["h4_out"]
        self.cur_pos = pos + 1
        return int(g["pred"].item())

    @torch.inference_mode()
    def generate_b1_graphed(
        self, prompt_ids: list[int], max_new_tokens: int = 160, *, reset: bool = True
    ) -> tuple[list[int], float]:
        self.capture_graph_b1()
        if reset:
            _, cur_tok = self.prefill(prompt_ids, update_mtp_kv=False)
        else:
            _, cur_tok = self.append_prefill(prompt_ids, update_mtp_kv=False)
        gen = [cur_tok]
        torch.cuda.synchronize()
        t_gen = time.perf_counter()
        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            if self.cur_pos >= self.max_seq_len - 1:
                break
            cur_tok = self.step_b1_graphed(cur_tok, self.cur_pos)
            gen.append(cur_tok)
        torch.cuda.synchronize()
        return gen, time.perf_counter() - t_gen

    # =========================================================================
    # 100%-EXACT QWEN4 NATIVE MTP SPECULATIVE DECODING (WITH OPTIONAL PLD!)
    # =========================================================================
    @torch.inference_mode()
    def generate_mtp_graphed(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 160,
        *,
        draft_k: int = 5,
        reset: bool = True,
        use_pld: bool = False,
        pld_min_ngram: int = 5,
    ) -> tuple[list[int], float, dict[str, Any]]:
        """100% Greedy-Exact Qwen4 Native MTP Speculative Decoding with Reversible DeltaNet & PLE Rollback!"""
        B = draft_k + 1
        self.capture_mtp_graphs(draft_k)
        mg = self._g_mtp_chain[draft_k]
        vg = self._g_verify[B]

        if reset:
            last_h4, cur_tok = self.prefill(prompt_ids, update_mtp_kv=True)
        else:
            last_h4, cur_tok = self.append_prefill(prompt_ids, update_mtp_kv=True)

        gen = [cur_tok]
        pld: PromptLookupDrafter | None = None
        if use_pld:
            if reset or self._pld is None or self._pld.min_ngram != pld_min_ngram:
                self._pld = PromptLookupDrafter(min_ngram=pld_min_ngram, max_ngram=10)
            pld = self._pld
            pld.extend(prompt_ids)
            pld.extend([cur_tok])

        off_mtp = torch.arange(draft_k, dtype=torch.long, device=self.device)
        off_ver = torch.arange(B, dtype=torch.long, device=self.device)

        steps = 0
        total_acc = 0
        pld_steps = 0
        torch.cuda.synchronize()
        t_gen = time.perf_counter()

        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            pos = self.cur_pos
            if pos + B >= self.max_seq_len:
                break

            pld_drafts = pld.draft(draft_k) if pld is not None else []
            used_pld = len(pld_drafts) == draft_k

            if used_pld:
                pld_steps += 1
                draft_list = [cur_tok] + pld_drafts
                vg["tok_in"].copy_(torch.tensor(draft_list, dtype=torch.long, device=self.device))
            else:
                mg["h4_in"].copy_(last_h4)
                mg["tok_in"].fill_(cur_tok)
                mg["mtp_pos"].copy_(off_mtp + (pos - 1))
                mg["graph"].replay()
                draft_list = mg["draft_toks"].tolist()
                vg["tok_in"].copy_(mg["draft_toks"])

            # Fast NumPy Zero-VRAM CPU PLE batch lookup (~80 us for B=6!) with exact rollback snapshot!
            ple_snap = self.cpu_ple.snapshot() if self.cpu_ple is not None else None
            if self.cpu_ple is not None:
                vg["ple_in"].copy_(self.cpu_ple.step_batch_pinned(draft_list), non_blocking=True)

            vg["pos_in"].copy_(off_ver + pos)
            vg["graph"].replay()
            p_list = vg["preds"].tolist()
            h4_out = vg["h4_out"]

            drafts = draft_list[1:]
            n_match = 0
            for j in range(draft_k):
                if p_list[j] == drafts[j]:
                    n_match += 1
                else:
                    break
            raw_new = drafts[:n_match] + [int(p_list[n_match])]

            # Trim at EOS or max_new_tokens BEFORE rollback so multi-turn state stays 100% synced!
            kept: list[int] = []
            stopped = False
            for tk in raw_new:
                kept.append(tk)
                if len(gen) + len(kept) >= max_new_tokens or tk in self.eos_ids:
                    stopped = True
                    break
            T_acc = len(kept)
            n_match_eff = T_acc - 1
            next_tok = kept[-1]

            # Exact 1-launch rollback for 30L DeltaNet + PLE dilated conv1d + CPU PLE N-gram state!
            if T_acc < B:
                v14_deltanet_rollback_all(
                    self.conv_states, self.conv_backup, self.conv_hist, self.rec_states,
                    self.rb_k, self.rb_delta, self.rb_decay, self.rb_fb_states, self.rb_fb_slot,
                    T_total=B, T_acc=T_acc,
                )
                if self.ple_conv_backup is not None and self.ple_conv_hist is not None:
                    v145_ple_conv_rollback(self.ple_conv_state, self.ple_conv_backup, self.ple_conv_hist, T_acc=T_acc)
                if self.cpu_ple is not None and ple_snap is not None:
                    self.cpu_ple.restore(*ple_snap)
                    self.cpu_ple.advance_ids(draft_list[:T_acc])

            # Keep MTP KV cache 100% synced with true target h4 states (via 0.08ms CUDA Graph!)
            if used_pld:
                h_cat = torch.cat([last_h4, h4_out[:n_match_eff]], dim=0) if n_match_eff > 0 else last_h4
                t_cat = torch.tensor(draft_list[: 1 + n_match_eff], dtype=torch.long, device=self.device)
                p_cat = torch.arange(pos - 1, pos + n_match_eff, dtype=torch.long, device=self.device)
                ns = int(t_cat.shape[0])
                if ns in self._g_mtp_sync:
                    sg = self._g_mtp_sync[ns]
                    sg["h_in"].copy_(h_cat); sg["t_in"].copy_(t_cat); sg["p_in"].copy_(p_cat)
                    sg["graph"].replay()
                else:
                    self._mtp_forward_step(h_cat, t_cat, p_cat, kv_only=True)
            elif n_match_eff > 0:
                sg = self._g_mtp_sync.get(n_match_eff)
                if sg is not None:
                    sg["h_in"].copy_(h4_out[:n_match_eff])
                    sg["t_in"].copy_(mg["draft_toks"][1 : 1 + n_match_eff])
                    sg["p_in"].copy_(off_ver[:n_match_eff] + pos)
                    sg["graph"].replay()
                else:
                    t_m = torch.tensor(drafts[:n_match_eff], dtype=torch.long, device=self.device)
                    p_m = torch.arange(pos, pos + n_match_eff, dtype=torch.long, device=self.device)
                    self._mtp_forward_step(h4_out[:n_match_eff], t_m, p_m, kv_only=True)

            last_h4 = h4_out[n_match_eff : n_match_eff + 1].clone()
            self.last_h4 = last_h4
            self.cur_pos = pos + T_acc
            steps += 1
            total_acc += T_acc

            gen.extend(kept)
            if pld is not None:
                pld.extend(kept)
            cur_tok = next_tok
            if stopped:
                break

        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen
        info = {
            "steps": steps,
            "avg_tok_per_step": round(total_acc / max(steps, 1), 2),
            "pld_steps": pld_steps,
            "tok_s": round(max(len(gen) - 1, 1) / max(dt, 1e-6), 1),
            "step_ms": round(1000.0 * dt / max(steps, 1), 2),
            "draft_k": draft_k,
            "eagle3": self.eagle3_enabled,
        }
        return gen, dt, info

    @staticmethod
    def _has_rep_loop(seq: list[int], *, in_think: bool = False) -> bool:
        """Detect both exact periodic loops (period 4..80 repeated 3x) and alternating/meta-thinking loops (low 6-gram diversity)."""
        n = len(seq)
        # 1. Exact periodic repetition (any cycle of 4..80 tokens repeated 3x consecutively)
        max_l = min(80, n // 3)
        for L in range(4, max_l + 1):
            pat = seq[n - L :]
            if seq[n - 2 * L : n - L] == pat and seq[n - 3 * L : n - 2 * L] == pat:
                return True
        # 2. Alternating-sentence / low-diversity loop detector (catches "OK, let me..." / "OK, I'm going to stop...")
        win = 200 if in_think else 280
        if n >= win:
            tail = seq[n - win :]
            ngrams = {tuple(tail[i : i + 6]) for i in range(win - 5)}
            # Normal prose/code has ~150-270 unique 6-grams; alternating 2-sentence loops have ~20-45!
            thresh = 60 if in_think else 45
            if len(ngrams) < thresh:
                return True
        return False

    def _ensure_inv_vocab_perm(self, vocab_n: int) -> torch.Tensor:
        inv = getattr(self, "_inv_vocab_perm_cache", None)
        if inv is not None and getattr(self, "_inv_vocab_perm_k", -1) == vocab_n:
            return inv
        if self.vocab_perm is None:
            inv = torch.arange(vocab_n, dtype=torch.long, device=self.device)
        else:
            vp = self.vocab_perm[:vocab_n]
            vsz = int(vp.max().item()) + 1
            inv = torch.full((vsz,), -1, dtype=torch.long, device=self.device)
            inv[vp] = torch.arange(int(vp.shape[0]), dtype=torch.long, device=self.device)
        self._inv_vocab_perm_cache = inv
        self._inv_vocab_perm_k = vocab_n
        return inv

    @torch.inference_mode()
    def _sample_speculative_step(
        self,
        h4_out: torch.Tensor,
        p_greedy: list[int],
        drafts: list[int],
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        recent_toks: list[int],
        special_exempt: set[int],
        rng: torch.Generator,
    ) -> tuple[int, int]:
        """Exact FULL-VOCAB (248,320) top-k/top-p speculative sampling over B verify rows (~0.8 ms on L4).
        Includes ALL special tokens (`</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>`) and ALL Unicode/Cyrillic tokens!"""
        logits_b = self._lm_head_logits_perm(self._final_mix(h4_out), max_rows=None).float()
        full_n = int(logits_b.shape[-1])
        inv_perm = self._ensure_inv_vocab_perm(full_n)
        vsz = int(inv_perm.shape[0])

        # Apply gentle presence + frequency penalty to recent non-special tokens across the FULL vocabulary!
        if presence_penalty > 0.0 and recent_toks:
            counts: dict[int, int] = {}
            for t in recent_toks[-192:]:
                if t not in special_exempt and 0 <= t < vsz:
                    counts[t] = counts.get(t, 0) + 1
            if counts:
                pen_ids = list(counts.keys())
                # Base presence penalty + mild frequency escalation for tokens repeated 4+ times in last 192 tokens
                pen_vals = [
                    -(float(presence_penalty) + 0.08 * max(0, counts[t] - 3))
                    for t in pen_ids
                ]
                p_idx = inv_perm[torch.tensor(pen_ids, dtype=torch.long, device=self.device)]
                valid_m = p_idx >= 0
                if valid_m.any():
                    p_idx = p_idx[valid_m]
                    p_val_t = torch.tensor(pen_vals, dtype=torch.float32, device=self.device)[valid_m]
                    logits_b.index_add_(1, p_idx, p_val_t.unsqueeze(0).expand(logits_b.shape[0], -1))

        tk_k = max(1, min(int(top_k) if top_k > 0 else 40, full_n))
        inv_temp = 1.0 / max(float(temperature), 1e-4)
        draft_k = len(drafts)

        def _row_dist(row_j: int) -> tuple[torch.Tensor, torch.Tensor]:
            vals, idx_loc = torch.topk(logits_b[row_j], tk_k)
            probs = torch.softmax(vals * inv_temp, dim=-1)
            if 0.0 < top_p < 1.0:
                cdf = torch.cumsum(probs, dim=-1)
                keep = (cdf - probs) <= top_p
                keep[0] = True
                probs = torch.where(keep, probs, torch.zeros_like(probs))
                probs = probs / probs.sum().clamp_min(1e-12)
            tok_ids = self.vocab_perm.index_select(0, idx_loc) if self.vocab_perm is not None else idx_loc
            return probs, tok_ids

        n_match = 0
        for j in range(draft_k):
            probs, tok_ids = _row_dist(j)
            d_tok = int(drafts[j])
            matches = (tok_ids == d_tok).nonzero(as_tuple=False)
            if matches.numel() > 0:
                m_pos = int(matches[0].item())
                p_d = float(probs[m_pos].item())
                u = float(torch.rand((), generator=rng, device=self.device).item())
                if u < p_d:
                    n_match += 1
                    continue
                res = probs.clone()
                res[m_pos] = 0.0
                s_res = float(res.sum().item())
                if s_res > 1e-9:
                    pick = int(torch.multinomial(res / s_res, 1, generator=rng).item())
                    return n_match, int(tok_ids[pick].item())
                return n_match, d_tok
            pick = int(torch.multinomial(probs, 1, generator=rng).item())
            return n_match, int(tok_ids[pick].item())

        probs, tok_ids = _row_dist(draft_k)
        pick = int(torch.multinomial(probs, 1, generator=rng).item())
        return draft_k, int(tok_ids[pick].item())

    @torch.inference_mode()
    def stream_mtp_graphed(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 4096,
        *,
        draft_k: int = 3,
        use_pld: bool = True,
        pld_min_ngram: int = 5,
        prefill_chunk: int = 16,
        xnor_threshold: int = 32768,
        reuse_prefix: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        thinking_budget: int | None = None,
        in_think_init: bool = False,
        think_end_id: int = 248069,
        think_close_ids: tuple[int, ...] = (248069, 198),
        stop_token_ids: set[int] | None = None,
    ):
        """Real-time streaming EAGLE-3 + PLD speculative generator with lossless speculative sampling,
        hard repetition-loop circuit breaker, automatic prefix KV reuse & 128K XNOR-ASDC."""
        B = draft_k + 1
        self.capture_mtp_graphs(draft_k)
        if self.use_xnor_kv:
            self.capture_xnor_verify_graph(B)
        mg = self._g_mtp_chain[draft_k]
        vg_dense = self._g_verify[B]
        vg_xnor = self._g_verify_xnor.get(B) if self.use_xnor_kv else None

        eos_set = set(self.eos_ids)
        if stop_token_ids:
            eos_set |= set(stop_token_ids)
        special_exempt = eos_set | {think_end_id, 248068, 248058, 248059}

        use_sampling = bool(temperature > 1e-4 or presence_penalty > 0.0)
        rng = torch.Generator(device=self.device)
        rng.manual_seed(int(seed) if seed is not None else (int(time.time_ns()) & 0x7FFFFFFF))

        kv_toks: list[int] = getattr(self, "_kv_tokens", [])
        can_reuse = (
            reuse_prefix
            and len(kv_toks) >= 32
            and len(kv_toks) == self.cur_pos
            and len(prompt_ids) > len(kv_toks)
            and prompt_ids[: len(kv_toks)] == kv_toks
        )
        t_pf0 = time.perf_counter()
        if can_reuse:
            cached_prefix = len(kv_toks)
            last_h4, cur_tok = self.append_prefill(
                prompt_ids[cached_prefix:], chunk_size=prefill_chunk, update_mtp_kv=True
            )
        else:
            cached_prefix = 0
            last_h4, cur_tok = self.prefill(
                prompt_ids, chunk_size=prefill_chunk, update_mtp_kv=True
            )
        torch.cuda.synchronize()
        pf_ms = round(1000.0 * (time.perf_counter() - t_pf0), 1)

        pld: PromptLookupDrafter | None = None
        if use_pld:
            if (not can_reuse) or self._pld is None or self._pld.min_ngram != pld_min_ngram:
                self._pld = PromptLookupDrafter(min_ngram=pld_min_ngram, max_ngram=10)
                self._pld.extend(prompt_ids)
            else:
                self._pld.extend(prompt_ids[cached_prefix:])
            pld = self._pld
            pld.extend([cur_tok])

        off_mtp = torch.arange(draft_k, dtype=torch.long, device=self.device)
        off_ver = torch.arange(B, dtype=torch.long, device=self.device)

        in_think = bool(in_think_init)
        think_toks = 0
        generated_count = 1
        recent_toks: list[int] = [cur_tok]
        steps = 0
        total_acc = 0
        pld_steps = 0

        if in_think:
            if cur_tok == think_end_id:
                in_think = False
            else:
                think_toks += 1

        t_gen = time.perf_counter()
        yield [cur_tok], {
            "prefill_ms": pf_ms,
            "cached_prefix": cached_prefix,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": generated_count,
            "tok_s": 0.0,
            "avg_tok_per_step": 1.0,
            "done": (cur_tok in eos_set) or (generated_count >= max_new_tokens),
            "finish_reason": "stop" if cur_tok in eos_set else ("length" if generated_count >= max_new_tokens else None),
        }
        if cur_tok in eos_set or generated_count >= max_new_tokens:
            return

        while generated_count < max_new_tokens and cur_tok not in eos_set:
            # Hard repetition-loop detector + optional thinking_budget cap
            loop_hit = self._has_rep_loop(recent_toks, in_think=in_think)
            budget_hit = bool(in_think and thinking_budget is not None and think_toks >= thinking_budget)
            if loop_hit and not in_think:
                break
            if (in_think and loop_hit) or budget_hit:
                inject_seq = [cur_tok] + list(think_close_ids)
                if self.cur_pos + len(inject_seq) + B >= self.max_seq_len:
                    break
                last_h4, cur_tok = self.append_prefill(inject_seq, chunk_size=len(inject_seq), update_mtp_kv=True)
                if pld is not None:
                    pld.extend(list(think_close_ids) + [cur_tok])
                in_think = False
                recent_toks = [cur_tok]
                emitted_inj = list(think_close_ids) + [cur_tok]
                generated_count += len(emitted_inj)
                elapsed = max(time.perf_counter() - t_gen, 1e-6)
                done_now = (cur_tok in eos_set) or (generated_count >= max_new_tokens)
                yield emitted_inj, {
                    "prefill_ms": pf_ms,
                    "cached_prefix": cached_prefix,
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": generated_count,
                    "tok_s": round(max(generated_count - 1, 1) / elapsed, 1),
                    "avg_tok_per_step": round(total_acc / max(steps, 1), 2),
                    "done": done_now,
                    "finish_reason": "stop" if cur_tok in eos_set else ("length" if generated_count >= max_new_tokens else None),
                }
                if done_now:
                    break
                continue

            pos = self.cur_pos
            if pos + B >= self.max_seq_len:
                break

            use_xnor_step = bool(vg_xnor is not None and pos >= xnor_threshold)
            vg = vg_xnor if use_xnor_step else vg_dense

            pld_drafts = pld.draft(draft_k) if pld is not None else []
            used_pld = len(pld_drafts) == draft_k

            if used_pld:
                pld_steps += 1
                draft_list = [cur_tok] + pld_drafts
                vg["tok_in"].copy_(torch.tensor(draft_list, dtype=torch.long, device=self.device))
            else:
                mg["h4_in"].copy_(last_h4)
                mg["tok_in"].fill_(cur_tok)
                mg["mtp_pos"].copy_(off_mtp + (pos - 1))
                mg["graph"].replay()
                draft_list = mg["draft_toks"].tolist()
                vg["tok_in"].copy_(mg["draft_toks"])

            ple_snap = self.cpu_ple.snapshot() if self.cpu_ple is not None else None
            if self.cpu_ple is not None:
                vg["ple_in"].copy_(self.cpu_ple.step_batch_pinned(draft_list), non_blocking=True)

            vg["pos_in"].copy_(off_ver + pos)
            vg["graph"].replay()
            p_list = vg["preds"].tolist()
            h4_out = vg["h4_out"]

            drafts = draft_list[1:]
            if use_sampling:
                n_match, bonus_tok = self._sample_speculative_step(
                    h4_out,
                    p_list,
                    drafts,
                    temperature=max(temperature, 0.05),
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    recent_toks=recent_toks,
                    special_exempt=special_exempt,
                    rng=rng,
                )
                raw_new = drafts[:n_match] + [int(bonus_tok)]
            else:
                n_match = 0
                for j in range(draft_k):
                    if p_list[j] == drafts[j]:
                        n_match += 1
                    else:
                        break
                raw_new = drafts[:n_match] + [int(p_list[n_match])]

            kept: list[int] = []
            stopped = False
            finish_reason: str | None = None
            think_just_closed = False
            for tk in raw_new:
                kept.append(tk)
                if in_think:
                    if tk == think_end_id:
                        in_think = False
                        think_just_closed = True
                    else:
                        think_toks += 1
                if tk in eos_set:
                    stopped = True
                    finish_reason = "stop"
                    break
                if generated_count + len(kept) >= max_new_tokens:
                    stopped = True
                    finish_reason = "length"
                    break
            T_acc = len(kept)
            n_match_eff = T_acc - 1
            next_tok = kept[-1]

            if T_acc < B:
                v14_deltanet_rollback_all(
                    self.conv_states, self.conv_backup, self.conv_hist, self.rec_states,
                    self.rb_k, self.rb_delta, self.rb_decay, self.rb_fb_states, self.rb_fb_slot,
                    T_total=B, T_acc=T_acc,
                )
                if self.ple_conv_backup is not None and self.ple_conv_hist is not None:
                    v145_ple_conv_rollback(self.ple_conv_state, self.ple_conv_backup, self.ple_conv_hist, T_acc=T_acc)
                if self.cpu_ple is not None and ple_snap is not None:
                    self.cpu_ple.restore(*ple_snap)
                    self.cpu_ple.advance_ids(draft_list[:T_acc])

            if used_pld:
                h_cat = torch.cat([last_h4, h4_out[:n_match_eff]], dim=0) if n_match_eff > 0 else last_h4
                t_cat = torch.tensor(draft_list[: 1 + n_match_eff], dtype=torch.long, device=self.device)
                p_cat = torch.arange(pos - 1, pos + n_match_eff, dtype=torch.long, device=self.device)
                ns = int(t_cat.shape[0])
                if ns in self._g_mtp_sync:
                    sg = self._g_mtp_sync[ns]
                    sg["h_in"].copy_(h_cat); sg["t_in"].copy_(t_cat); sg["p_in"].copy_(p_cat)
                    sg["graph"].replay()
                else:
                    self._mtp_forward_step(h_cat, t_cat, p_cat, kv_only=True)
            elif n_match_eff > 0:
                sg = self._g_mtp_sync.get(n_match_eff)
                if sg is not None:
                    sg["h_in"].copy_(h4_out[:n_match_eff])
                    sg["t_in"].copy_(vg["tok_in"][1 : 1 + n_match_eff])
                    sg["p_in"].copy_(off_ver[:n_match_eff] + pos)
                    sg["graph"].replay()
                else:
                    t_m = torch.tensor(drafts[:n_match_eff], dtype=torch.long, device=self.device)
                    p_m = torch.arange(pos, pos + n_match_eff, dtype=torch.long, device=self.device)
                    self._mtp_forward_step(h4_out[:n_match_eff], t_m, p_m, kv_only=True)

            last_h4 = h4_out[n_match_eff : n_match_eff + 1].clone()
            self.last_h4 = last_h4
            self.cur_pos = pos + T_acc
            if len(self._kv_tokens) == pos:
                self._kv_tokens.extend(draft_list[:T_acc])
            else:
                self._kv_tokens = []
            steps += 1
            total_acc += T_acc
            generated_count += T_acc
            if think_just_closed:
                recent_toks = [tk for tk in kept if tk != think_end_id]
            else:
                recent_toks.extend(kept)
                if len(recent_toks) > 320:
                    recent_toks = recent_toks[-320:]
            if pld is not None:
                pld.extend(kept)
            cur_tok = next_tok

            elapsed = max(time.perf_counter() - t_gen, 1e-6)
            yield kept, {
                "prefill_ms": pf_ms,
                "cached_prefix": cached_prefix,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": generated_count,
                "tok_s": round(max(generated_count - 1, 1) / elapsed, 1),
                "avg_tok_per_step": round(total_acc / max(steps, 1), 2),
                "pld_steps": pld_steps,
                "xnor_active": use_xnor_step,
                "done": stopped,
                "finish_reason": finish_reason,
            }
            if stopped:
                break

    # =========================================================================
    # v15.1 LONG-CONTEXT CUDA-GRAPHED XNOR+ASDC SPECULATIVE DECODE (128K-256K @ 300+ TOK/S!)
    # =========================================================================
    @torch.inference_mode()
    def capture_xnor_verify_graph(self, B: int) -> None:
        if B in self._g_verify_xnor:
            return
        snap = self._save_state_snapshot(pos_range=(2048, 2048 + B))
        tok_v = torch.full((B,), 100, dtype=torch.long, device=self.device)
        pos_v = torch.arange(2048, 2048 + B, dtype=torch.long, device=self.device)
        ple_v = torch.zeros((B, self.hidden_size), dtype=torch.bfloat16, device=self.device)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                h4 = self._forward_chunk_h4(
                    tok_v, pos_v, ple_v if self.cpu_ple is not None else None,
                    record_trace=(B > 1), xnor_use_gpupos=True,
                )
                _ = self._lm_head_argmax(self._final_mix(h4), shortlist=False)
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            h4_g = self._forward_chunk_h4(
                tok_v, pos_v, ple_v if self.cpu_ple is not None else None,
                record_trace=(B > 1), xnor_use_gpupos=True,
            )
            preds_g = self._lm_head_argmax(self._final_mix(h4_g), shortlist=False)
        torch.cuda.synchronize()
        self._g_verify_xnor[B] = {
            "graph": g, "tok_in": tok_v, "pos_in": pos_v, "ple_in": ple_v, "h4_out": h4_g, "preds": preds_g,
        }
        self._restore_state_snapshot(snap)

    @torch.inference_mode()
    def generate_mtp_xnor(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 160,
        *,
        draft_k: int = 3,
        reset: bool = True,
        use_pld: bool = True,
        prefill_chunk: int = 32,
    ) -> tuple[list[int], float, dict[str, Any]]:
        """Blazing 32K-256K CUDA-Graphed Decode using Stride-4 Block-Pooled XNOR-ASDC + O(1) Window MTP + Coalesced V4 MoE!"""
        assert self.use_xnor_kv, "Initialize engine with use_xnor_kv=True"
        B = draft_k + 1
        if self.mtp is not None:
            self.capture_mtp_graphs(draft_k)
        self.capture_xnor_verify_graph(B)
        vgx = self._g_verify_xnor[B]

        if reset:
            last_h4, cur_tok = self.prefill(prompt_ids, chunk_size=prefill_chunk, update_mtp_kv=(self.mtp is not None))
        else:
            last_h4, cur_tok = self.append_prefill(prompt_ids, chunk_size=prefill_chunk, update_mtp_kv=(self.mtp is not None))

        gen = [cur_tok]
        pld = PromptLookupDrafter(min_ngram=5, max_ngram=10) if use_pld else None
        if pld is not None:
            pld.extend(prompt_ids)
            pld.extend([cur_tok])
        off_mtp = torch.arange(draft_k, dtype=torch.long, device=self.device)
        off_ver = torch.arange(B, dtype=torch.long, device=self.device)

        steps = 0
        total_acc = 0
        pld_steps = 0
        torch.cuda.synchronize()
        t_gen = time.perf_counter()

        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            pos = self.cur_pos
            if pos + B >= self.max_seq_len:
                break
            pld_drafts = pld.draft(draft_k) if pld is not None else []
            used_pld = (len(pld_drafts) == draft_k)
            if used_pld:
                pld_steps += 1
                draft_list = [cur_tok] + pld_drafts
                vgx["tok_in"].copy_(torch.tensor(draft_list, dtype=torch.long, device=self.device))
            elif self.mtp is not None:
                mg = self._g_mtp_chain[draft_k]
                mg["h4_in"].copy_(last_h4)
                mg["tok_in"].fill_(cur_tok)
                mg["mtp_pos"].copy_(off_mtp + (pos - 1))
                mg["graph"].replay()
                draft_list = mg["draft_toks"].tolist()
                vgx["tok_in"].copy_(mg["draft_toks"])
            else:
                draft_list = [cur_tok]
                vgx["tok_in"][:1].fill_(cur_tok)

            cur_b = len(draft_list)
            ple_snap = self.cpu_ple.snapshot() if self.cpu_ple is not None else None
            if self.cpu_ple is not None:
                vgx["ple_in"][:cur_b].copy_(self.cpu_ple.step_batch_pinned(draft_list), non_blocking=True)
            vgx["pos_in"].copy_(off_ver + pos)

            if cur_b == B:
                vgx["graph"].replay()
                p_list = vgx["preds"].tolist()
                h4_out = vgx["h4_out"]
            else:
                tok_v = torch.tensor(draft_list, dtype=torch.long, device=self.device)
                h4_out = self._forward_chunk_h4(tok_v, off_ver[:cur_b] + pos, vgx["ple_in"][:cur_b], record_trace=False, xnor_use_gpupos=True)
                p_list = self._lm_head_argmax(self._final_mix(h4_out), shortlist=False).tolist()

            if cur_b == 1:
                kept = [int(p_list[0])]
                T_acc = 1
                n_match_eff = 0
                stopped = (len(gen) + 1 >= max_new_tokens) or (kept[0] in self.eos_ids)
            else:
                drafts = draft_list[1:]
                n_match = 0
                for j in range(draft_k):
                    if p_list[j] == drafts[j]:
                        n_match += 1
                    else:
                        break
                raw_new = drafts[:n_match] + [int(p_list[n_match])]
                kept = []
                stopped = False
                for tk in raw_new:
                    kept.append(tk)
                    if len(gen) + len(kept) >= max_new_tokens or tk in self.eos_ids:
                        stopped = True
                        break
                T_acc = len(kept)
                n_match_eff = T_acc - 1
                if T_acc < cur_b:
                    v14_deltanet_rollback_all(
                        self.conv_states, self.conv_backup, self.conv_hist, self.rec_states,
                        self.rb_k, self.rb_delta, self.rb_decay, self.rb_fb_states, self.rb_fb_slot,
                        T_total=cur_b, T_acc=T_acc,
                    )
                    if self.ple_conv_backup is not None and self.ple_conv_hist is not None:
                        v145_ple_conv_rollback(self.ple_conv_state, self.ple_conv_backup, self.ple_conv_hist, T_acc=T_acc)
                    if self.cpu_ple is not None and ple_snap is not None:
                        self.cpu_ple.restore(*ple_snap)
                        self.cpu_ple.advance_ids(draft_list[:T_acc])

            if self.mtp is not None:
                if used_pld:
                    h_cat = torch.cat([last_h4, h4_out[:n_match_eff]], dim=0) if n_match_eff > 0 else last_h4
                    t_cat = torch.tensor(draft_list[: 1 + n_match_eff], dtype=torch.long, device=self.device)
                    p_cat = torch.arange(pos - 1, pos + n_match_eff, dtype=torch.long, device=self.device)
                    ns = int(t_cat.shape[0])
                    sg = self._g_mtp_sync.get(ns)
                    if sg is not None:
                        sg["h_in"].copy_(h_cat); sg["t_in"].copy_(t_cat); sg["p_in"].copy_(p_cat)
                        sg["graph"].replay()
                    else:
                        self._mtp_forward_step(h_cat, t_cat, p_cat, kv_only=True)
                elif n_match_eff > 0:
                    sg = self._g_mtp_sync.get(n_match_eff)
                    if sg is not None:
                        sg["h_in"].copy_(h4_out[:n_match_eff])
                        sg["t_in"].copy_(vgx["tok_in"][1 : 1 + n_match_eff])
                        sg["p_in"].copy_(off_ver[:n_match_eff] + pos)
                        sg["graph"].replay()
                    else:
                        t_m = vgx["tok_in"][1 : 1 + n_match_eff]
                        p_m = off_ver[:n_match_eff] + pos
                        self._mtp_forward_step(h4_out[:n_match_eff], t_m, p_m, kv_only=True)

            last_h4 = h4_out[n_match_eff : n_match_eff + 1].clone()
            self.last_h4 = last_h4
            self.cur_pos = pos + T_acc
            steps += 1
            total_acc += T_acc
            gen.extend(kept)
            if pld is not None:
                pld.extend(kept)
            cur_tok = kept[-1]
            if stopped:
                break

        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen
        return gen, dt, {
            "steps": steps, "avg_tok_per_step": round(total_acc / max(steps, 1), 2),
            "pld_steps": pld_steps, "tok_s": round(max(len(gen) - 1, 1) / max(dt, 1e-6), 1),
            "step_ms": round(1000.0 * dt / max(steps, 1), 2), "xnor_asdc": True, "xnor_graphed": True,
        }

    # =========================================================================
    # v15.1 ZERO-COST SPECULATIVE BEAM-RESCUE (ZCS-BR) FOR OLYMPIAD / CODE IQ!
    # =========================================================================
    @torch.inference_mode()
    def generate_zcs_br(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 512,
        *,
        margin_thresh: float = 0.35,
        max_rescues: int = 16,
        lookahead: int = 2,
    ) -> tuple[list[int], float, dict[str, Any]]:
        """ZCS-BR v2: Greedy decoding with exact reversible 2-step lookahead Beam-Rescue on low-margin bifurcations (<2% tokens!).

        Whenever (top1_logit - top2_logit) < margin_thresh, probes BOTH top-1 and top-2 up to `lookahead` (2) steps ahead
        using exact reversible DeltaNet/PLE rollback (0 state corruption!) and picks the higher multi-step log-prob path!
        """
        self.prefill(prompt_ids, update_mtp_kv=False)
        assert self.last_h4 is not None
        logits0 = self._lm_head_logits_perm(self._final_mix(self.last_h4))[0].float()
        top2_v, top2_i = torch.topk(logits0, 2)
        t1 = int(self.vocab_perm[top2_i[0]].item()) if self.vocab_perm is not None else int(top2_i[0].item())

        cur_tok = t1
        gen = [cur_tok]
        rescues = 0
        flips = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        def _rollback_n(n_tot: int) -> None:
            if self.rb_k is not None:
                v14_deltanet_rollback_all(
                    self.conv_states, self.conv_backup, self.conv_hist, self.rec_states,
                    self.rb_k, self.rb_delta, self.rb_decay, self.rb_fb_states, self.rb_fb_slot,
                    T_total=n_tot, T_acc=0,
                )
            if self.ple_conv_backup is not None and self.ple_conv_hist is not None:
                v145_ple_conv_rollback(self.ple_conv_state, self.ple_conv_backup, self.ple_conv_hist, T_acc=0)

        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            pos = self.cur_pos
            if pos >= self.max_seq_len - 3:
                break
            t_in = torch.tensor([cur_tok], dtype=torch.long, device=self.device)
            p_in = torch.tensor([pos], dtype=torch.long, device=self.device)
            pe = self.cpu_ple.step_batch_pinned([cur_tok]).to(self.device, non_blocking=True) if self.cpu_ple is not None else None
            h4 = self._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            self.last_h4 = h4
            self.cur_pos = pos + 1

            lg = self._lm_head_logits_perm(self._final_mix(h4))[0].float()
            lse = float(torch.logsumexp(lg, dim=-1).item())
            v2, i2 = torch.topk(lg, 2)
            cand1 = int(self.vocab_perm[i2[0]].item()) if self.vocab_perm is not None else int(i2[0].item())
            cand2 = int(self.vocab_perm[i2[1]].item()) if self.vocab_perm is not None else int(i2[1].item())
            margin = float((v2[0] - v2[1]).item())

            chosen = cand1
            if margin < margin_thresh and rescues < max_rescues and (pos + 3) < self.max_seq_len and cand1 not in self.eos_ids and cand2 not in self.eos_ids:
                rescues += 1
                lp1 = float(v2[0].item()) - lse
                lp2 = float(v2[1].item()) - lse
                best_tot = -1e30
                for c_tok, c_lp in ((cand1, lp1), (cand2, lp2)):
                    ple_snap = self.cpu_ple.snapshot() if self.cpu_ple is not None else None
                    pe_c = self.cpu_ple.step_batch_pinned([c_tok]).to(self.device, non_blocking=True) if self.cpu_ple is not None else None
                    h_c = self._forward_chunk_h4(
                        torch.tensor([c_tok], dtype=torch.long, device=self.device),
                        torch.tensor([self.cur_pos], dtype=torch.long, device=self.device),
                        pe_c, record_trace=(self.rb_k is not None),
                    )
                    lg_c = self._lm_head_logits_perm(self._final_mix(h_c))[0].float()
                    mv1, mi1 = lg_c.max(dim=-1)
                    lp_nxt = float((mv1 - torch.logsumexp(lg_c, dim=-1)).item())
                    n1_tok = int(self.vocab_perm[mi1].item()) if self.vocab_perm is not None else int(mi1.item())
                    _rollback_n(1)
                    if self.cpu_ple is not None and ple_snap is not None:
                        self.cpu_ple.restore(*ple_snap)

                    tot_lp = c_lp + lp_nxt
                    if lookahead >= 2 and n1_tok not in self.eos_ids and self.rb_k is not None:
                        pe_2 = self.cpu_ple.step_batch_pinned([c_tok, n1_tok]).to(self.device, non_blocking=True) if self.cpu_ple is not None else None
                        h_2 = self._forward_chunk_h4(
                            torch.tensor([c_tok, n1_tok], dtype=torch.long, device=self.device),
                            torch.tensor([self.cur_pos, self.cur_pos + 1], dtype=torch.long, device=self.device),
                            pe_2, record_trace=True,
                        )
                        lg_2 = self._lm_head_logits_perm(self._final_mix(h_2[1:2]))[0].float()
                        lp_nxt2 = float((lg_2.max() - torch.logsumexp(lg_2, dim=-1)).item())
                        tot_lp += 0.85 * lp_nxt2
                        _rollback_n(2)
                        if self.cpu_ple is not None and ple_snap is not None:
                            self.cpu_ple.restore(*ple_snap)

                    if tot_lp > best_tot:
                        best_tot = tot_lp
                        chosen = c_tok
                if chosen != cand1:
                    flips += 1

            cur_tok = chosen
            gen.append(cur_tok)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return gen, dt, {"rescues": rescues, "flips": flips, "lookahead": lookahead, "tok_s": round(max(len(gen) - 1, 1) / max(dt, 1e-6), 1)}

    # =========================================================================
    # v15.1-TITAN ROUND 4 IQ MULTIPLIERS: EAGLE-BEAM (L=16) & CBSC-K!
    # =========================================================================
    @torch.inference_mode()
    def generate_eagle_beam(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 1024,
        *,
        margin_thresh: float = 0.85,
        lookahead: int = 16,
        max_rescues: int = 10,
    ) -> tuple[list[int], float, dict[str, Any]]:
        """EAGLE-Beam (Round 4 Winner): Long-Horizon L=16 Lookahead ONLY on low-margin reasoning bifurcations!

        - Keeps the winning branch's 16-token state directly (never recomputes the winner!).
        - Doubles 1000-tok reasoning pass rate (+103.5% in Round 4) with < 6% amortized token overhead!
        """
        self.prefill(prompt_ids, update_mtp_kv=False)
        assert self.last_h4 is not None
        lg0 = self._lm_head_logits_perm(self._final_mix(self.last_h4), max_rows=self.lm_head.k_top if isinstance(self.lm_head, HybridW8Q4LMHead) else None)[0].float()
        _, i0 = torch.topk(lg0, 1)
        cur_tok = int(self.vocab_perm[i0[0]].item()) if self.vocab_perm is not None else int(i0[0].item())

        gen = [cur_tok]
        rescues = 0
        flips = 0
        k_probe = self.lm_head.k_top if isinstance(self.lm_head, HybridW8Q4LMHead) else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        def _step_and_logits(tok_id: int) -> tuple[torch.Tensor, torch.Tensor]:
            pos = self.cur_pos
            t_in = torch.tensor([tok_id], dtype=torch.long, device=self.device)
            p_in = torch.tensor([pos], dtype=torch.long, device=self.device)
            pe = self.cpu_ple.step_batch_pinned([tok_id]).to(self.device, non_blocking=True) if self.cpu_ple is not None else None
            h4 = self._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            self.last_h4 = h4
            self.cur_pos = pos + 1
            lg = self._lm_head_logits_perm(self._final_mix(h4), max_rows=k_probe)[0].float()
            return h4, lg

        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            if self.cur_pos >= self.max_seq_len - 2:
                break
            _, lg = _step_and_logits(cur_tok)
            v2, i2 = torch.topk(lg, 2)
            cand1 = int(self.vocab_perm[i2[0]].item()) if self.vocab_perm is not None else int(i2[0].item())
            cand2 = int(self.vocab_perm[i2[1]].item()) if self.vocab_perm is not None else int(i2[1].item())
            margin = float((v2[0] - v2[1]).item())

            if (
                margin < margin_thresh
                and rescues < max_rescues
                and (self.cur_pos + lookahead + 2) < self.max_seq_len
                and (len(gen) + lookahead + 1) <= max_new_tokens
                and cand1 not in self.eos_ids
                and cand2 not in self.eos_ids
            ):
                rescues += 1
                lse0 = float(torch.logsumexp(lg, dim=-1).item())
                lp1_0 = float(v2[0].item()) - lse0
                lp2_0 = float(v2[1].item()) - lse0
                base_pos = self.cur_pos
                snap0 = self._save_state_snapshot(pos_range=(base_pos, base_pos + lookahead + 2))
                base_h4 = self.last_h4.clone()

                def _rollout_branch(first_tok: int, first_lp: float) -> tuple[float, list[int], dict[str, Any], int, torch.Tensor]:
                    toks_b = [first_tok]
                    tot_lp = first_lp
                    tk = first_tok
                    for _ in range(lookahead - 1):
                        if tk in self.eos_ids:
                            break
                        _, lg_b = _step_and_logits(tk)
                        mv, mi = lg_b.max(dim=-1)
                        tot_lp += float((mv - torch.logsumexp(lg_b, dim=-1)).item())
                        tk = int(self.vocab_perm[mi].item()) if self.vocab_perm is not None else int(mi.item())
                        toks_b.append(tk)
                    # Mean log-prob normalized by length so shorter EOS doesn't artificially win/lose
                    score = tot_lp / float(len(toks_b))
                    end_snap = self._save_state_snapshot(pos_range=(base_pos, base_pos + lookahead + 2))
                    return score, toks_b, end_snap, self.cur_pos, self.last_h4.clone()

                s1, t1_list, snap1, pos1, h4_1 = _rollout_branch(cand1, lp1_0)
                self._restore_state_snapshot(snap0)
                self.cur_pos = base_pos
                self.last_h4 = base_h4.clone()

                s2, t2_list, snap2, pos2, h4_2 = _rollout_branch(cand2, lp2_0)
                if s2 > s1:
                    # Winner = branch 2 (state is ALREADY live at snap2 -> 0 extra work!)
                    flips += 1
                    gen.extend(t2_list)
                    cur_tok = t2_list[-1]
                else:
                    # Winner = branch 1 (restore snap1 in <0.2ms -> 0 recompute!)
                    self._restore_state_snapshot(snap1)
                    self.cur_pos = pos1
                    self.last_h4 = h4_1
                    gen.extend(t1_list)
                    cur_tok = t1_list[-1]
                continue

            cur_tok = cand1
            gen.append(cur_tok)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return gen, dt, {
            "rescues": rescues, "flips": flips, "lookahead": lookahead,
            "tok_s": round(max(len(gen) - 1, 1) / max(dt, 1e-6), 1),
        }

    @torch.inference_mode()
    def generate_cbsc(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 1024,
        *,
        num_samples: int = 5,
        temperature: float = 0.60,
        top_p: float = 0.92,
        seed: int = 2026,
    ) -> tuple[list[list[int]], float]:
        """CBSC-K (Round 4 Winner): Zero-Reprefill K-Sample Self-Consistency reusing exact prefill snapshot!"""
        self.prefill(prompt_ids, update_mtp_kv=False)
        assert self.last_h4 is not None
        base_pos = self.cur_pos
        base_h4 = self.last_h4.clone()
        snap_prefill = self._save_state_snapshot(pos_range=(base_pos, min(self.max_seq_len, base_pos + max_new_tokens + 4)))
        k_probe = self.lm_head.k_top if isinstance(self.lm_head, HybridW8Q4LMHead) else None
        gen_rng = torch.Generator(device=self.device)
        gen_rng.manual_seed(seed)

        def _sample_tok(logits_1d: torch.Tensor) -> int:
            scaled = logits_1d / max(temperature, 1e-4)
            probs = torch.softmax(scaled, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            keep = (cdf - sp) <= top_p
            keep[0] = True
            sp = torch.where(keep, sp, torch.zeros_like(sp))
            sp = sp / sp.sum().clamp_min(1e-12)
            pick = int(si[int(torch.multinomial(sp, 1, generator=gen_rng).item())].item())
            return int(self.vocab_perm[pick].item()) if self.vocab_perm is not None else pick

        lg0 = self._lm_head_logits_perm(self._final_mix(base_h4), max_rows=k_probe)[0].float()
        all_gens: list[list[int]] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        for k_i in range(num_samples):
            if k_i > 0:
                self._restore_state_snapshot(snap_prefill)
                self.cur_pos = base_pos
                self.last_h4 = base_h4.clone()
            # Sample 0 is pure greedy anchor; samples 1..K-1 use calibrated top-p diversity!
            if k_i == 0:
                _, i0 = lg0.max(dim=-1)
                cur_tok = int(self.vocab_perm[int(i0.item())].item()) if self.vocab_perm is not None else int(i0.item())
            else:
                cur_tok = _sample_tok(lg0)
            seq = [cur_tok]
            while len(seq) < max_new_tokens and cur_tok not in self.eos_ids:
                if self.cur_pos >= self.max_seq_len - 2:
                    break
                pos = self.cur_pos
                pe = self.cpu_ple.step_batch_pinned([cur_tok]).to(self.device, non_blocking=True) if self.cpu_ple is not None else None
                h4 = self._forward_chunk_h4(
                    torch.tensor([cur_tok], dtype=torch.long, device=self.device),
                    torch.tensor([pos], dtype=torch.long, device=self.device),
                    pe, record_trace=False,
                )
                self.last_h4 = h4
                self.cur_pos = pos + 1
                lg = self._lm_head_logits_perm(self._final_mix(h4), max_rows=k_probe)[0].float()
                if k_i == 0:
                    _, ix = lg.max(dim=-1)
                    cur_tok = int(self.vocab_perm[int(ix.item())].item()) if self.vocab_perm is not None else int(ix.item())
                else:
                    cur_tok = _sample_tok(lg)
                seq.append(cur_tok)
            all_gens.append(seq)

        torch.cuda.synchronize()
        return all_gens, time.perf_counter() - t0

    # =========================================================================
    # v15.1-HYPER: ADAPTIVE TOP-K & 2-PASS PARALLEL DFLASH SPECULATIVE DECODE
    # =========================================================================
    def set_active_top_k(self, k: int) -> None:
        """Switch active MoE experts per token (e.g. 8 = standard, 6 = TURBO -25% MoE bytes) and clear verify graphs."""
        k = max(1, min(8, int(k)))
        if k != self.active_top_k:
            self.active_top_k = k
            self._g_b1 = None
            self._g_verify.clear()
            self._g_verify_xnor.clear()
            self._g_prefill_xnor.clear()
            self._kv_tokens = []

    @torch.inference_mode()
    def capture_dflash_graphs(self, draft_k: int = 8, *, refine: bool = True, hybrid_mtp1: bool = False) -> None:
        B = draft_k + 1
        assert self.dflash is not None, "HyperDFlashDrafter not loaded (pass dflash_path=...)"
        assert B <= self.max_spec_b, f"draft_k+1={B} exceeds max_spec_b={self.max_spec_b}"
        assert draft_k <= self.dflash.max_k, f"draft_k={draft_k} exceeds dflash.max_k={self.dflash.max_k}"
        if hybrid_mtp1:
            assert self.mtp is not None, "hybrid_mtp1=True requires load_native_mtp=True"

        gkey = (draft_k, bool(refine), bool(hybrid_mtp1))
        if gkey in self._g_dflash and B in self._g_verify:
            return
        snap = self._save_state_snapshot(pos_range=(0, max(16, B + 4)))

        if gkey not in self._g_dflash:
            W = self.dflash.ctx_win
            D = self.dflash.d_model
            h4_in = torch.zeros((1, self.hc_hidden), dtype=torch.bfloat16, device=self.device)
            tok_in = torch.full((1,), 100, dtype=torch.long, device=self.device)
            mtp_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
            ctx_in = torch.zeros((1, W, D), dtype=torch.bfloat16, device=self.device)
            ctx_mask = torch.zeros((1, 1, 1, W), dtype=torch.bfloat16, device=self.device)
            draft_toks = torch.zeros((B,), dtype=torch.long, device=self.device)

            def _df_body():
                draft_toks[0:1].copy_(tok_in)
                emb0 = self._embed(tok_in)
                c0 = self.dflash.encode_ctx(h4_in, emb0)  # [1, D]
                h_s1 = self.dflash.forward_slots(c0, ctx_in, draft_k, shifted_draft_emb=None, ctx_mask=ctx_mask)
                d1 = self._lm_head_argmax(h_s1.squeeze(0), shortlist=True)  # [K]
                if hybrid_mtp1:
                    _, mtp_t1 = self._mtp_forward_step(h4_in, tok_in, mtp_pos, kv_only=False, apply_lora=False, pre_emb=emb0)
                    d1[0:1].copy_(mtp_t1)
                if refine:
                    sh_toks = torch.cat([tok_in, d1[:-1]], dim=0)
                    sh_emb = self._embed(sh_toks).unsqueeze(0)
                    h_s2 = self.dflash.forward_slots(c0, ctx_in, draft_k, shifted_draft_emb=sh_emb, ctx_mask=ctx_mask)
                    d2 = self._lm_head_argmax(h_s2.squeeze(0), shortlist=True)
                    if hybrid_mtp1:
                        d2[0:1].copy_(d1[0:1])
                    draft_toks[1 : 1 + draft_k].copy_(d2)
                else:
                    draft_toks[1 : 1 + draft_k].copy_(d1)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _df_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _df_body()
            torch.cuda.synchronize()
            self._g_dflash[gkey] = {
                "graph": g, "h4_in": h4_in, "tok_in": tok_in, "mtp_pos": mtp_pos,
                "ctx_in": ctx_in, "ctx_mask": ctx_mask, "draft_toks": draft_toks,
            }

        if B not in self._g_verify:
            tok_v = torch.full((B,), 100, dtype=torch.long, device=self.device)
            pos_v = torch.arange(1, 1 + B, dtype=torch.long, device=self.device)
            ple_v = torch.zeros((B, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    h4 = self._forward_chunk_h4(tok_v, pos_v, ple_v if self.cpu_ple is not None else None, record_trace=True)
                    _ = self._lm_head_argmax(self._final_mix(h4), shortlist=False)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h4_g = self._forward_chunk_h4(tok_v, pos_v, ple_v if self.cpu_ple is not None else None, record_trace=True)
                preds_g = self._lm_head_argmax(self._final_mix(h4_g), shortlist=False)
            torch.cuda.synchronize()
            self._g_verify[B] = {
                "graph": g, "tok_in": tok_v, "pos_in": pos_v, "ple_in": ple_v, "h4_out": h4_g, "preds": preds_g,
            }

        if hybrid_mtp1:
            for ns in range(1, draft_k + 2):
                if ns not in self._g_mtp_sync:
                    h_s = torch.zeros((ns, self.hc_hidden), dtype=torch.bfloat16, device=self.device)
                    t_s = torch.full((ns,), 100, dtype=torch.long, device=self.device)
                    p_s = torch.arange(ns, dtype=torch.long, device=self.device)
                    s = torch.cuda.Stream(device=self.device)
                    s.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            self._mtp_forward_step(h_s, t_s, p_s, kv_only=True)
                    torch.cuda.current_stream(self.device).wait_stream(s)
                    gs = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gs):
                        self._mtp_forward_step(h_s, t_s, p_s, kv_only=True)
                    torch.cuda.synchronize()
                    self._g_mtp_sync[ns] = {"graph": gs, "h_in": h_s, "t_in": t_s, "p_in": p_s}

        self._restore_state_snapshot(snap)

    @torch.inference_mode()
    def generate_dflash_graphed(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 160,
        *,
        draft_k: int = 8,
        refine: bool = True,
        hybrid_mtp1: bool = False,
        reset: bool = True,
        use_pld: bool = False,
        pld_min_ngram: int = 5,
    ) -> tuple[list[int], float, dict[str, Any]]:
        """100% Greedy-Exact 2-Pass Parallel HyperDFlash Speculative Decode (~0.40-0.65ms draft for K=8..12!)"""
        B = draft_k + 1
        self.capture_dflash_graphs(draft_k, refine=refine, hybrid_mtp1=hybrid_mtp1)
        dg = self._g_dflash[(draft_k, bool(refine), bool(hybrid_mtp1))]
        vg = self._g_verify[B]

        if reset:
            last_h4, cur_tok = self.prefill(prompt_ids, update_mtp_kv=hybrid_mtp1)
        else:
            last_h4, cur_tok = self.append_prefill(prompt_ids, update_mtp_kv=hybrid_mtp1)

        # Initialize rolling context window [1, W, D] with initial (last_h4, emb(cur_tok))
        W = self.dflash.ctx_win
        D = self.dflash.d_model
        ctx_buf = torch.zeros((1, W, D), dtype=torch.bfloat16, device=self.device)
        ctx_mask = torch.full((1, 1, 1, W), -1e4, dtype=torch.bfloat16, device=self.device)
        c_init = self.dflash.encode_ctx(last_h4, self._embed(torch.tensor([cur_tok], dtype=torch.long, device=self.device)))
        ctx_buf[0, W - 1] = c_init[0]
        ctx_mask[0, 0, 0, W - 1] = 0.0
        n_ctx = 1

        gen = [cur_tok]
        pld: PromptLookupDrafter | None = None
        if use_pld:
            if reset or self._pld is None or self._pld.min_ngram != pld_min_ngram:
                self._pld = PromptLookupDrafter(min_ngram=pld_min_ngram, max_ngram=10)
            pld = self._pld
            pld.extend(prompt_ids)
            pld.extend([cur_tok])

        off_ver = torch.arange(B, dtype=torch.long, device=self.device)
        steps = 0
        total_acc = 0
        pld_steps = 0
        torch.cuda.synchronize()
        t_gen = time.perf_counter()

        while len(gen) < max_new_tokens and cur_tok not in self.eos_ids:
            pos = self.cur_pos
            if pos + B >= self.max_seq_len:
                break

            pld_drafts = pld.draft(draft_k) if pld is not None else []
            used_pld = len(pld_drafts) == draft_k

            if used_pld:
                pld_steps += 1
                draft_list = [cur_tok] + pld_drafts
                vg["tok_in"].copy_(torch.tensor(draft_list, dtype=torch.long, device=self.device))
            else:
                dg["h4_in"].copy_(last_h4)
                dg["tok_in"].fill_(cur_tok)
                if hybrid_mtp1:
                    dg["mtp_pos"].fill_(pos - 1)
                dg["ctx_in"].copy_(ctx_buf)
                dg["ctx_mask"].copy_(ctx_mask)
                dg["graph"].replay()
                draft_list = dg["draft_toks"].tolist()
                vg["tok_in"].copy_(dg["draft_toks"])

            ple_snap = self.cpu_ple.snapshot() if self.cpu_ple is not None else None
            if self.cpu_ple is not None:
                vg["ple_in"].copy_(self.cpu_ple.step_batch_pinned(draft_list), non_blocking=True)

            vg["pos_in"].copy_(off_ver + pos)
            vg["graph"].replay()
            p_list = vg["preds"].tolist()
            h4_out = vg["h4_out"]

            drafts = draft_list[1:]
            n_match = 0
            for j in range(draft_k):
                if p_list[j] == drafts[j]:
                    n_match += 1
                else:
                    break
            raw_new = drafts[:n_match] + [int(p_list[n_match])]

            kept: list[int] = []
            stopped = False
            for tk in raw_new:
                kept.append(tk)
                if len(gen) + len(kept) >= max_new_tokens or tk in self.eos_ids:
                    stopped = True
                    break
            T_acc = len(kept)
            n_match_eff = T_acc - 1
            next_tok = kept[-1]

            if T_acc < B:
                v14_deltanet_rollback_all(
                    self.conv_states, self.conv_backup, self.conv_hist, self.rec_states,
                    self.rb_k, self.rb_delta, self.rb_decay, self.rb_fb_states, self.rb_fb_slot,
                    T_total=B, T_acc=T_acc,
                )
                if self.ple_conv_backup is not None and self.ple_conv_hist is not None:
                    v145_ple_conv_rollback(self.ple_conv_state, self.ple_conv_backup, self.ple_conv_hist, T_acc=T_acc)
                if self.cpu_ple is not None and ple_snap is not None:
                    self.cpu_ple.restore(*ple_snap)
                    self.cpu_ple.advance_ids(draft_list[:T_acc])

            # Sync rolling DFlash context window (~0.02 ms, zero KV management!)
            tok_acc_t = torch.tensor(kept, dtype=torch.long, device=self.device)
            c_new = self.dflash.encode_ctx(h4_out[:T_acc], self._embed(tok_acc_t))  # [T_acc, D]
            if T_acc >= W:
                ctx_buf[0].copy_(c_new[-W:])
                ctx_mask.zero_()
                n_ctx = W
            else:
                ctx_buf[0, : W - T_acc].copy_(ctx_buf[0, T_acc:].clone())
                ctx_buf[0, W - T_acc :].copy_(c_new)
                n_ctx = min(W, n_ctx + T_acc)
                ctx_mask.fill_(-1e4)
                ctx_mask[0, 0, 0, W - n_ctx :] = 0.0

            if hybrid_mtp1:
                if used_pld:
                    h_cat = torch.cat([last_h4, h4_out[:n_match_eff]], dim=0) if n_match_eff > 0 else last_h4
                    t_cat = torch.tensor(draft_list[: 1 + n_match_eff], dtype=torch.long, device=self.device)
                    p_cat = torch.arange(pos - 1, pos + n_match_eff, dtype=torch.long, device=self.device)
                    ns = int(t_cat.shape[0])
                    sg = self._g_mtp_sync.get(ns)
                    if sg is not None:
                        sg["h_in"].copy_(h_cat); sg["t_in"].copy_(t_cat); sg["p_in"].copy_(p_cat); sg["graph"].replay()
                    else:
                        self._mtp_forward_step(h_cat, t_cat, p_cat, kv_only=True)
                elif n_match_eff > 0:
                    sg = self._g_mtp_sync.get(n_match_eff)
                    if sg is not None:
                        sg["h_in"].copy_(h4_out[:n_match_eff])
                        sg["t_in"].copy_(dg["draft_toks"][1 : 1 + n_match_eff])
                        sg["p_in"].copy_(off_ver[:n_match_eff] + pos)
                        sg["graph"].replay()
                    else:
                        t_m = torch.tensor(drafts[:n_match_eff], dtype=torch.long, device=self.device)
                        p_m = torch.arange(pos, pos + n_match_eff, dtype=torch.long, device=self.device)
                        self._mtp_forward_step(h4_out[:n_match_eff], t_m, p_m, kv_only=True)

            last_h4 = h4_out[n_match_eff : n_match_eff + 1].clone()
            self.last_h4 = last_h4
            self.cur_pos = pos + T_acc
            steps += 1
            total_acc += T_acc

            gen.extend(kept)
            if pld is not None:
                pld.extend(kept)
            cur_tok = next_tok
            if stopped:
                break

        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen
        info = {
            "mode": "hybrid_mtp1_dflash" if hybrid_mtp1 else ("dflash_2pass" if refine else "dflash_1pass"),
            "steps": steps,
            "avg_tok_per_step": round(total_acc / max(steps, 1), 2),
            "pld_steps": pld_steps,
            "tok_s": round(max(len(gen) - 1, 1) / max(dt, 1e-6), 1),
            "step_ms": round(1000.0 * dt / max(steps, 1), 2),
            "draft_k": draft_k,
            "active_top_k": self.active_top_k,
        }
        return gen, dt, info
