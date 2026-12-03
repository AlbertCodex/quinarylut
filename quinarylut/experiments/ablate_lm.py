"""Ultra-economical Modal L4 ablation: Ternary (EntroLUT) vs QuinaryLUT (5-level + Ratio-Tuned + Mixed-BPW).

Run via:
  modal run quinarylut/experiments/ablate_lm.py --gpu L4
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
import numpy as np

from quinarylut.modal_runner import (
    HF_CACHE_DIR,
    VOL_PATH,
    VOLUME,
    _record_spend,
    cuda_image,
)

app = modal.App("quinarylut-ablate")
MODEL_ID = "Qwen/Qwen3-1.7B"

cpu_dl_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.29.0", "hf-transfer>=0.1.9", "datasets>=3.3.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": HF_CACHE_DIR, "HF_DATASETS_CACHE": HF_CACHE_DIR})
    .add_local_python_source("quinarylut")
)


@dataclass
class AblationConfig:
    name: str
    mode: str                 # "ternary" | "quinary"
    ratio: float              # 2.0 for {-2,-1,0,1,2}, 2.25 for {-9,-4,0,4,9}, 2.5 for {-5,-2,0,2,5}
    mlp_entropy: float        # target 1st-order entropy for MLP layers
    attn_entropy: float       # target 1st-order entropy for attention layers
    rank: int = 16
    group_k: int = 1024
    n_iters: int = 3


def _fast_exact_codebook_bpw(
    Q_idx_np: np.ndarray,
    *,
    mode: str,
    group_k: int,
    rank: int,
    slab_k: int = 1024,
    ilp_streams: int = 2,
) -> tuple[float, float]:
    """Compute exact Package-Merge L_max=10 stream BPW and total effective BPW (vectorized, fast)."""
    from quinarylut.quant.huffman import build_codebook, weights_to_symbols

    M, K = Q_idx_np.shape
    alph = "ternary4" if mode == "ternary" else "quinary3"
    n_syms_alph = 81 if mode == "ternary" else 125
    syms, _ = weights_to_symbols(Q_idx_np, mode=alph)
    counts = np.bincount(syms.ravel(), minlength=n_syms_alph)
    cb = build_codebook(counts, mode=alph, l_max=10)

    # Exact bit count + 0.5 byte average padding per substream + 16B guard/align per 32-row slab
    raw_bits = float(np.sum(counts * cb.code_lens.astype(np.int64)))
    num_tiles = (M + 31) // 32
    num_slabs = (K + slab_k - 1) // slab_k
    # Per-substream byte rounding (~4 bits avg) + 16B guard + ~8B 16B-align per slab
    stream_overhead_bits = num_tiles * num_slabs * (32 * ilp_streams * 4.0 + 24.0 * 8.0)
    stream_bpw = (raw_bits + stream_overhead_bits) / float(M * K)

    # Exact metadata bytes: slab_offsets (uint32) + thread_offs (uint16 * 32 * ilp) + dec_lut (2048B)
    b_meta = (num_tiles * (num_slabs + 1) * 4) + (num_tiles * num_slabs * 32 * ilp_streams * 2) + 2048
    n_groups = (K + group_k - 1) // group_k
    b_scales = M * n_groups * 2
    b_svd = ((M * rank) + (rank * K) + (M * 2) + (rank * 2)) if rank > 0 else 0
    total_bpw = stream_bpw + (b_meta + b_scales + b_svd) * 8.0 / float(M * K)
    return stream_bpw, total_bpw


@app.function(
    image=cpu_dl_image,
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def ensure_cached_cpu(model_id: str = MODEL_ID) -> dict[str, Any]:
    """Download model & WikiText-2 on cheap CPU container ($0 GPU spend)."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    path = snapshot_download(repo_id=model_id)
    _ = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    _ = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    VOLUME.commit()
    dt = time.perf_counter() - t0
    rec = _record_spend(f"cpu_cache_{model_id}", "CPU", dt)
    print(f"[CPU CACHE] Ready in {dt:.1f}s -> {path}", flush=True)
    return {"path": str(path), "seconds": round(dt, 2), "spend": rec}


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=900,
    volumes={VOL_PATH: VOLUME},
)
def run_ablation_gpu(
    model_id: str = MODEL_ID,
    gpu_label: str = "L4",
    calib_seqs: int = 64,
    eval_seqs: int = 32,
    seq_len: int = 512,
) -> dict[str, Any]:
    """Collect rotated full Hessians once, then run controlled Ternary vs QuinaryLUT ablations."""
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform, pad_to_multiple
    from quinarylut.quant.pack import decode_qlut_slabs, pack_qlut_slabs
    from quinarylut.quant.quinary import (
        _index_to_level_value,
        dequantize_uv,
        prepare_full_hessian_factors,
        quantize_linear_layer,
    )

    t_all = time.perf_counter()
    device = torch.device("cuda")

    print(f"[LOAD] Loading {model_id} in BF16 on {torch.cuda.get_device_name(0)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # Build train (calibration) & test (evaluation) token blocks from WikiText-2 (zero overlap!)
    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    def _pack_tokens(texts: list[str], n_seqs: int) -> torch.Tensor:
        joined = "\n\n".join(t for t in texts if t.strip())
        ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
        need = n_seqs * seq_len
        ids = ids[:need]
        return ids.view(n_seqs, seq_len)

    calib_ids = _pack_tokens(ds_train["text"], calib_seqs)
    eval_ids = _pack_tokens(ds_test["text"], eval_seqs)

    @torch.no_grad()
    def eval_ppl(mdl: nn.Module) -> float:
        total_nll = 0.0
        total_toks = 0
        for i in range(eval_seqs):
            inp = eval_ids[i : i + 1].to(device)
            out = mdl(input_ids=inp, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = inp[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
            )
            total_nll += float(loss.item())
            total_toks += int(targets.numel())
        return math.exp(total_nll / total_toks)

    t0 = time.perf_counter()
    bf16_ppl = eval_ppl(model)
    print(f"[BF16] WikiText-2 PPL ({eval_seqs}x{seq_len}) = {bf16_ppl:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Identify all decoder Linear layers & save original BF16 weights on CPU for clean resets
    layers = model.model.layers
    n_layers = len(layers)
    subspace_names = [
        ("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        ("attn_out", ["self_attn.o_proj"]),
        ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"]),
        ("mlp_down", ["mlp.down_proj"]),
    ]

    def _get_mod(layer: nn.Module, dotted: str) -> nn.Linear:
        cur: Any = layer
        for part in dotted.split("."):
            cur = getattr(cur, part)
        return cur

    # Load or collect exact Full Rotated Hessians + Cholesky factors (cached on /vol!)
    h_cache_path = Path(VOL_PATH) / f"hessians_{model_id.replace('/', '_')}_c{calib_seqs}.pt"
    if h_cache_path.exists():
        print(f"[HESSIAN] Loading cached Cholesky factors from {h_cache_path}...", flush=True)
        h_factors_cpu = torch.load(h_cache_path, map_location="cpu", weights_only=False)
    else:
        print(f"[HESSIAN] Collecting rotated full Hessians on {calib_seqs}x{seq_len} tokens...", flush=True)
        t_h = time.perf_counter()
        hessians: dict[tuple[int, str], torch.Tensor] = {}
        counts_h: dict[tuple[int, str], int] = {}
        hooks = []

        for li in range(n_layers):
            for sname, roles in subspace_names:
                rep_mod = _get_mod(layers[li], roles[0])
                K_raw = rep_mod.in_features
                K_pad = ((K_raw + H_BLOCK - 1) // H_BLOCK) * H_BLOCK
                key = (li, sname)
                hessians[key] = torch.zeros((K_pad, K_pad), dtype=torch.float32, device="cpu")
                counts_h[key] = 0

                def _make_hook(k: tuple[int, str]):
                    def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                        x_p, _ = pad_to_multiple(x, H_BLOCK)
                        x_rot = block_hadamard_transform(x_p, H_BLOCK)
                        gram = (x_rot.T @ x_rot).cpu()
                        hessians[k] += gram
                        counts_h[k] += x_rot.shape[0]
                    return _hook

                hooks.append(rep_mod.register_forward_pre_hook(_make_hook(key)))

        with torch.no_grad():
            for i in range(0, calib_seqs, 4):
                batch = calib_ids[i : i + 4].to(device)
                _ = model(input_ids=batch, use_cache=False)

        for hk in hooks:
            hk.remove()
        for k in hessians:
            hessians[k] /= max(1, counts_h[k])
        print(f"[HESSIAN] Collected {len(hessians)} full Hessians in {time.perf_counter()-t_h:.1f}s", flush=True)

        t_c = time.perf_counter()
        h_factors_cpu: dict[tuple[int, str], Any] = {}
        for k, H_mat in hessians.items():
            hf = prepare_full_hessian_factors(H_mat.to(device), damp_frac=0.01)
            h_factors_cpu[k] = (hf.L_chol.cpu(), hf.U_gptq.cpu(), hf.h_diag.cpu(), hf.damp_frac)
        del hessians
        torch.cuda.empty_cache()
        torch.save(h_factors_cpu, h_cache_path)
        VOLUME.commit()
        print(f"[HESSIAN] Precomputed & cached Cholesky factors in {time.perf_counter()-t_c:.1f}s", flush=True)

    # Backup original weights on CPU
    orig_weights: dict[tuple[int, str], torch.Tensor] = {}
    for li in range(n_layers):
        for _, roles in subspace_names:
            for r in roles:
                orig_weights[(li, r)] = _get_mod(layers[li], r).weight.detach().cpu().clone()

    # Controlled ablation grid
    configs = [
        AblationConfig("1_EntroLUT_Ternary_0.75", mode="ternary", ratio=2.0, mlp_entropy=0.72, attn_entropy=0.78, rank=16),
        AblationConfig("2_Ternary_EC_1.00", mode="ternary", ratio=2.0, mlp_entropy=1.00, attn_entropy=1.00, rank=16),
        AblationConfig("3_Quinary_Uniform_r2.00_e1.00", mode="quinary", ratio=2.0, mlp_entropy=1.00, attn_entropy=1.00, rank=16),
        AblationConfig("4_Quinary_Ratio2.25_e1.00", mode="quinary", ratio=2.25, mlp_entropy=1.00, attn_entropy=1.00, rank=16),
        AblationConfig("5_Quinary_Ratio2.50_e1.00", mode="quinary", ratio=2.50, mlp_entropy=1.00, attn_entropy=1.00, rank=16),
        AblationConfig("6_Quinary_MixedBPW_r2.25", mode="quinary", ratio=2.25, mlp_entropy=0.92, attn_entropy=1.30, rank=16),
        AblationConfig("7_Quinary_MixedBPW_r2.25_e1.15", mode="quinary", ratio=2.25, mlp_entropy=1.08, attn_entropy=1.45, rank=16),
    ]

    results: list[dict[str, Any]] = [
        {"name": "0_BF16_Baseline", "ppl": round(bf16_ppl, 4), "stream_bpw": 16.0, "eff_bpw_1.7b": 16.0, "proj_27b_bpw": 16.0}
    ]

    verified_bitexact = False
    from quinarylut.quant.quinary import HessianFactors

    for cfg in configs:
        t_cfg = time.perf_counter()
        tot_weights = 0
        tot_stream_bits = 0.0
        tot_eff_bits = 0.0
        tot_ent_bits = 0.0
        wsqnr_list: list[float] = []
        p0_list: list[float] = []
        p2_list: list[float] = []

        for li in range(n_layers):
            if li in (0, 14):
                print(f"  [{cfg.name}] layer {li}/{n_layers} ({time.perf_counter()-t_cfg:.1f}s)...", flush=True)
            # Give slight edge-layer boost in mixed-BPW configs (first 2 & last 2 layers)
            is_edge = (li < 2) or (li >= n_layers - 2)
            for sname, roles in subspace_names:
                L_c, U_g, hd, df = h_factors_cpu[(li, sname)]
                hf_gpu = HessianFactors(L_c.to(device), U_g.to(device), hd.to(device), df)

                for r in roles:
                    mod = _get_mod(layers[li], r)
                    W_orig = orig_weights[(li, r)].to(device=device, dtype=torch.float32)
                    M, K_raw = W_orig.shape
                    W_p, _ = pad_to_multiple(W_orig, H_BLOCK)
                    W_rot = block_hadamard_transform(W_p, H_BLOCK)

                    is_attn = r.startswith("self_attn.")
                    base_ent = cfg.attn_entropy if is_attn else cfg.mlp_entropy
                    if "MixedBPW" in cfg.name and is_edge:
                        base_ent += 0.12

                    qres = quantize_linear_layer(
                        W_rot,
                        hf_gpu,
                        mode=cfg.mode,  # type: ignore[arg-type]
                        target_entropy=base_ent,
                        ratio=cfg.ratio,
                        group_k=cfg.group_k,
                        rank=cfg.rank,
                        n_iters=cfg.n_iters,
                    )

                    # Bit-exactness check on one real layer with pack_qlut_slabs (2-way ILP)
                    q_np = qres.Q_idx.cpu().numpy()
                    if not verified_bitexact and cfg.mode == "quinary" and li == 0 and r == "self_attn.q_proj":
                        pk = pack_qlut_slabs(q_np, mode="quinary3", slab_k=1024, ilp_streams=2)
                        rec_np = decode_qlut_slabs(pk)
                        assert np.array_equal(q_np, rec_np), "Bit-exact roundtrip failed on real layer!"
                        verified_bitexact = True
                        print(f"[VERIFY] Bit-exact 2-way ILP quinary pack/decode verified on L0.q_proj {q_np.shape}", flush=True)

                    s_bpw, e_bpw = _fast_exact_codebook_bpw(
                        q_np, mode=cfg.mode, group_k=qres.group_k, rank=qres.rank, slab_k=1024, ilp_streams=2
                    )
                    n_w = M * W_p.shape[1]
                    tot_weights += n_w
                    tot_stream_bits += s_bpw * n_w
                    tot_eff_bits += e_bpw * n_w
                    tot_ent_bits += qres.entropy_bpw * n_w
                    wsqnr_list.append(qres.weighted_sqnr_db)
                    p0_list.append(qres.p0)
                    p2_list.append(qres.p2)

                    # Reconstruct dequantized weight in original (unrotated) space and install
                    U_dq, V_dq = dequantize_uv(qres.U, qres.V, qres.u_scale, qres.v_scale)
                    W_hat_rot = (
                        _index_to_level_value(qres.Q_idx, qres.ratio)
                        * qres.scales.to(torch.float32).repeat_interleave(qres.group_k, dim=1)
                        + U_dq @ V_dq
                    )
                    W_hat = block_hadamard_transform(W_hat_rot, H_BLOCK)[:, :K_raw]
                    with torch.no_grad():
                        mod.weight.copy_(W_hat.to(torch.bfloat16))

                del hf_gpu

        ppl = eval_ppl(model)
        avg_ent = tot_ent_bits / tot_weights
        avg_stream = tot_stream_bits / tot_weights
        avg_eff = tot_eff_bits / tot_weights
        # On 27B (17408x5120 / 5120x17408), fixed metadata + scales + rank-32 INT8 SVD = ~0.125 BPW
        proj_27b = avg_stream + 0.125
        rec = {
            "name": cfg.name,
            "mode": cfg.mode,
            "ratio": cfg.ratio,
            "ppl": round(ppl, 4),
            "ent_bpw": round(avg_ent, 4),
            "stream_bpw": round(avg_stream, 4),
            "eff_bpw_1.7b": round(avg_eff, 4),
            "proj_27b_bpw": round(proj_27b, 4),
            "mean_wsqnr_db": round(float(np.mean(wsqnr_list)), 3),
            "mean_p0": round(float(np.mean(p0_list)), 4),
            "mean_p2": round(float(np.mean(p2_list)), 4),
            "seconds": round(time.perf_counter() - t_cfg, 1),
        }
        results.append(rec)
        print(
            f"[RESULT] {cfg.name:32s} | PPL={ppl:7.4f} | stream={avg_stream:.4f} | "
            f"eff_1.7B={avg_eff:.4f} | proj_27B={proj_27b:.4f} | wSQNR={rec['mean_wsqnr_db']:.2f} dB | "
            f"p0={rec['mean_p0']:.3f} p2={rec['mean_p2']:.3f} ({rec['seconds']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_all
    spend = _record_spend("ablate_qwen3_1.7b", gpu_label, total_s)
    out_path = Path(VOL_PATH) / "ablate_qwen3_1.7b.json"
    payload = {
        "model": model_id,
        "gpu": str(torch.cuda.get_device_name(0)),
        "eval_tokens": eval_seqs * seq_len,
        "total_seconds": round(total_s, 1),
        "spend": spend,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    VOLUME.commit()
    return payload


@app.local_entrypoint()
def main(gpu: str = "L4", model_id: str = MODEL_ID) -> None:
    print(f"Step 1: Caching {model_id} on CPU ($0 GPU)...")
    ensure_cached_cpu.remote(model_id=model_id)
    print(f"\nStep 2: Running controlled ablation on {gpu}...")
    res = run_ablation_gpu.with_options(gpu=gpu).remote(model_id=model_id, gpu_label=gpu)
    print("\n=== SUMMARY TABLE ===")
    for r in res["results"]:
        print(
            f"  {r['name']:32s} | PPL={r['ppl']:8.4f} | stream={r['stream_bpw']:6.4f} | "
            f"eff_1.7B={r['eff_bpw_1.7b']:6.4f} | proj_27B={r['proj_27b_bpw']:6.4f}"
        )
    print(f"\nTotal GPU time: {res['total_seconds']}s | Est cost: ${res['spend']['est_usd']:.4f}")
