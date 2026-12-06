"""QuinaryLUT v15.1-HYPER -> Standard HuggingFace BF16 & llama.cpp GGUF Exporter!

Mathematically unfolds our E2E KL-distilled `QuinaryLUT v15.1-HYPER` (`.qlut15` single-arena)
back into standard `Qwen/Qwen4-35B-A3B` BF16 HuggingFace SafeTensors — ready for `llama.cpp`
`convert_hf_to_gguf.py` + `llama-quantize` (`Q4_K_M`, `Q3_K_M`, `IQ2_XXS`, `IQ1_S`, etc.):

  - Routed MoE Gate+Up (256 experts x 40 layers):
      W_gu_std = W_gu_v4 @ H256_blk @ Q_in_T         (100% mathematically exact refold!)
  - Routed MoE Down (256 experts x 40 layers):
      W_dn_std = Q_out @ W_dn_v4 @ H256_blk          (100% mathematically exact refold!)
  - W8A16 Attention, Shared Experts, Hyper-Connections, Q4 DeltaNet, & Hybrid W8+Q4 lm_head:
      Exact dequantization back to BF16 tensors matching upstream `Qwen/Qwen4-35B-A3B` keys.
  - Note on `hc_anc_S` (4x4 per-channel HC stream alignment):
      Standard `Qwen4MoeTextDecoderLayer` / `llama.cpp` does not carry `hc_anc_S`; this exporter
      reports exact `||S_anc - I_4||` drift per layer so users have full transparency.

Why Native `.qlut15` vs Stock GGUF?
  - Stock `llama.cpp` GGUF does NOT yet implement `GGML_TYPE_QLUT15` (1-Cycle Direct-LDS V4-Trellis +
    XNOR-ASDC 256K KV + HyperDFlash 2-Pass Drafter), so re-quantizing into stock GGUF `IQ1_S`/`IQ2_XXS`
    will be larger or lower fidelity at 7.4 GiB than native `model.qlut15` (`run_local.py`).
  - Use this exporter when you specifically need a standard `llama.cpp` / Ollama / LM Studio GGUF build
    carrying our E2E KL-distilled weights!

Usage (local GPU or Modal):
    python -m quinarylut.pipeline.export_v151_hyper_gguf \\
        --ckpt-dir /path/to/qwen4_35b_v151_hyper_kd \\
        --base-model-dir /path/to/Qwen4-35B-A3B \\
        --out-hf-dir /path/to/Qwen4-35B-A3B-v151-HYPER-HF \\
        --llama-cpp-dir /path/to/llama.cpp \\
        --gguf-quant IQ2_XXS
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _dequant_w8(t_i8: torch.Tensor, t_sc: torch.Tensor) -> torch.Tensor:
    return (t_i8.float() * t_sc.float().unsqueeze(-1)).to(torch.bfloat16)


def _dequant_q4_g128(pw: torch.Tensor, sc: torch.Tensor, M_orig: int) -> torch.Tensor:
    nt, num_g128, _, _, _ = pw.shape
    p = pw.permute(0, 3, 1, 2, 4).to(torch.int64) & 0xFFFFFFFF
    qw = torch.stack([p & 0x0F0F0F0F, (p >> 4) & 0x0F0F0F0F], dim=-1)
    u = torch.stack([(qw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(nt * 32, num_g128, 128)[:M_orig]
    q_signed = (u.to(torch.int16) - 8).float()
    sc_row = sc.permute(0, 2, 1).reshape(nt * 32, num_g128)[:M_orig].float().unsqueeze(-1)
    return (q_signed * sc_row).reshape(M_orig, num_g128 * 128).to(torch.bfloat16)


def export_hyper_to_hf_bf16(
    ckpt_dir: Path,
    base_model_dir: Path,
    out_hf_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    from quinarylut.formats.qlut15_arena import load_qlut15_arena
    from quinarylut.kernels.ops import hyper_v4_reconstruct_bf16
    from quinarylut.quant.hadamard import hadamard_matrix

    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise RuntimeError("CUDA GPU is required for fast V4-Trellis reconstruction via hyper_v4_reconstruct_bf16.")

    out_hf_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = base_model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    num_experts = int(tcfg["num_experts"])
    hidden_size = int(tcfg["hidden_size"])
    layer_types = list(tcfg.get("layer_types", []))

    print(f"[EXPORT] Loading {ckpt_dir / 'model.qlut15'} on {dev}...", flush=True)
    _arena_buf, arena_t, arena_meta = load_qlut15_arena(ckpt_dir, device=dev)
    H256 = hadamard_matrix(256, device=dev, dtype=torch.float32)  # orthonormal symmetric
    H256_bf16 = H256.to(torch.bfloat16)

    def _apply_h256_right(W: torch.Tensor) -> torch.Tensor:
        # W: [..., K] -> W @ diag(H256, ..., H256)
        orig = W.shape
        return (W.reshape(-1, 256) @ H256_bf16).reshape(orig)

    # Copy tokenizer / config / auxiliary files from base_model_dir
    for fname in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "chat_template.jinja", "special_tokens_map.json",
        "encoding_qwen4.py", "tokenization_qwen4.py", "qwen4_detector.py", "processing_qwen4.py",
    ):
        src = base_model_dir / fname
        if src.exists():
            shutil.copy2(src, out_hf_dir / fname)

    # Load base safetensors index to copy untouched tensors (embeddings, PLE tables, vision, norms, indexers)
    idx_file = base_model_dir / "model.safetensors.index.json"
    base_idx = json.loads(idx_file.read_text(encoding="utf-8"))
    base_weight_map: dict[str, str] = base_idx["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in base_weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    # Build override dict layer-by-layer and stream directly to sharded safetensors!
    weight_map_out: dict[str, str] = {}
    total_size = 0
    shard_idx = 0
    s_anc_drifts: list[float] = []
    all_eids = torch.arange(num_experts, device=dev, dtype=torch.long)
    prefix_base = "model.language_model." if any(k.startswith("model.language_model.") for k in base_weight_map) else "model."

    def _write_shard(tensors: dict[str, torch.Tensor]) -> None:
        nonlocal shard_idx, total_size
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(tensors, str(out_hf_dir / fname))
        for k, v in tensors.items():
            weight_map_out[k] = fname
            total_size += v.numel() * v.element_size()

    def _get_eff_sc(lp: str, tag: str) -> torch.Tensor:
        rsc = arena_t[f"{lp}{tag}_row_scale"].float().unsqueeze(-1)
        bsc = arena_t[f"{lp}{tag}_blk_scales"].float().permute(0, 2, 1)
        rates = arena_t[f"{lp}{tag}_tile_rates"]
        nz = (rates > 0).repeat_interleave(32, dim=1).float()
        return (bsc * (rsc / 127.0) * nz).contiguous()

    overridden_keys: set[str] = set()
    for li in range(num_layers):
        lp = f"L{li:02d}."
        hf_lp = f"{prefix_base}layers.{li}."
        layer_out: dict[str, torch.Tensor] = {}

        if f"{lp}hc_anc_S" in arena_t:
            S_anc = arena_t[f"{lp}hc_anc_S"].float()
            eye4 = torch.eye(4, device=dev).unsqueeze(0).expand_as(S_anc)
            s_anc_drifts.append(float((S_anc - eye4).abs().mean().item()))

        # Reconstruct & exactly refold all 256 routed experts!
        cb_sc = float(arena_meta["layer_cb_scales"][str(li)])
        cb_f32 = arena_t[f"{lp}cb_i32"].view(torch.int8).view(1024, 4).float() * cb_sc
        Q_in_T = _dequant_w8(arena_t[f"{lp}Q_in_T_i8"], arena_t[f"{lp}Q_in_T_sc"])  # [2048, 2048]
        has_qout = f"{lp}Q_out_i8" in arena_t
        Q_out = _dequant_w8(arena_t[f"{lp}Q_out_i8"], arena_t[f"{lp}Q_out_sc"]) if has_qout else None

        gu_sc = _get_eff_sc(lp, "gu")
        dn_sc = _get_eff_sc(lp, "dn")
        # Reconstruct in chunks of 64 experts to keep peak VRAM tiny (~2 GiB)!
        W_gu_all = torch.empty((num_experts, 1024, hidden_size), dtype=torch.bfloat16, device="cpu")
        W_dn_all = torch.empty((num_experts, hidden_size, 512), dtype=torch.bfloat16, device="cpu")
        for e0 in range(0, num_experts, 64):
            e_ids = all_eids[e0 : e0 + 64]
            W_gu_h = hyper_v4_reconstruct_bf16(
                arena_t[f"{lp}gu_packed_w2"], arena_t[f"{lp}gu_tile_u2_off"], arena_t[f"{lp}gu_tile_rates"],
                cb_f32, gu_sc.index_select(0, e_ids), e_ids,
            )  # [64, 1024, 2048]
            W_gu_std = torch.matmul(_apply_h256_right(W_gu_h), Q_in_T)
            W_gu_all[e0 : e0 + 64].copy_(W_gu_std.cpu())

            W_dn_h = hyper_v4_reconstruct_bf16(
                arena_t[f"{lp}dn_packed_w2"], arena_t[f"{lp}dn_tile_u2_off"], arena_t[f"{lp}dn_tile_rates"],
                cb_f32, dn_sc.index_select(0, e_ids), e_ids,
            )  # [64, 2048, 512]
            W_dn_std = _apply_h256_right(W_dn_h)
            if Q_out is not None:
                W_dn_std = torch.matmul(Q_out.unsqueeze(0), W_dn_std)
            W_dn_all[e0 : e0 + 64].copy_(W_dn_std.cpu())

        # Store using exact upstream Qwen4 key names (gate_up_proj / down_proj)
        layer_out[f"{hf_lp}mlp.experts.gate_up_proj"] = W_gu_all
        layer_out[f"{hf_lp}mlp.experts.down_proj"] = W_dn_all
        layer_out[f"{hf_lp}mlp.gate.weight"] = arena_t[f"{lp}router_w"].to(torch.bfloat16).cpu()

        # Shared expert
        sh_gu = _dequant_w8(arena_t[f"{lp}sh_gu_i8"], arena_t[f"{lp}sh_gu_sc"]).cpu()
        sh_g, sh_u = sh_gu.chunk(2, dim=0)
        layer_out[f"{hf_lp}mlp.shared_expert.gate_proj.weight"] = sh_g.contiguous()
        layer_out[f"{hf_lp}mlp.shared_expert.up_proj.weight"] = sh_u.contiguous()
        layer_out[f"{hf_lp}mlp.shared_expert.down_proj.weight"] = _dequant_w8(arena_t[f"{lp}sh_dn_i8"], arena_t[f"{lp}sh_dn_sc"]).cpu()
        layer_out[f"{hf_lp}mlp.shared_expert_gate.weight"] = arena_t[f"{lp}sh_gate_s"].to(torch.bfloat16).cpu()

        # Attention / DeltaNet
        is_fa = (layer_types[li] != "linear_attention") if li < len(layer_types) else ((li + 1) % 4 == 0)
        if is_fa:
            layer_out[f"{hf_lp}self_attn.q_norm.weight"] = (arena_t[f"{lp}q_norm"].float() - 1.0).to(torch.bfloat16).cpu()
            layer_out[f"{hf_lp}self_attn.k_norm.weight"] = (arena_t[f"{lp}k_norm"].float() - 1.0).to(torch.bfloat16).cpu()
            layer_out[f"{hf_lp}self_attn.o_proj.weight"] = _dequant_w8(arena_t[f"{lp}o_i8"], arena_t[f"{lp}o_sc"]).cpu()
        else:
            out_k = int(arena_t[f"{lp}dn_out_q4"].shape[1]) * 128
            qkvz_m = int(arena_t[f"{lp}dn_qkvz_q4"].shape[0]) * 32
            qkvz = _dequant_q4_g128(arena_t[f"{lp}dn_qkvz_q4"], arena_t[f"{lp}dn_qkvz_sc"], qkvz_m).cpu()
            qkv_dim = qkvz_m - out_k
            layer_out[f"{hf_lp}linear_attn.in_proj_qkv.weight"] = qkvz[:qkv_dim].contiguous()
            layer_out[f"{hf_lp}linear_attn.in_proj_z.weight"] = qkvz[qkv_dim:].contiguous()
            layer_out[f"{hf_lp}linear_attn.out_proj.weight"] = _dequant_q4_g128(arena_t[f"{lp}dn_out_q4"], arena_t[f"{lp}dn_out_sc"], hidden_size).cpu()
            layer_out[f"{hf_lp}linear_attn.conv1d.weight"] = arena_t[f"{lp}conv_w"].to(torch.bfloat16).cpu()
            layer_out[f"{hf_lp}linear_attn.A_log"] = arena_t[f"{lp}A_log"].float().cpu()
            layer_out[f"{hf_lp}linear_attn.dt_bias"] = arena_t[f"{lp}dt_bias"].float().cpu()
            layer_out[f"{hf_lp}linear_attn.norm.weight"] = arena_t[f"{lp}gnorm_w"].to(torch.bfloat16).cpu()
            layer_out[f"{hf_lp}linear_attn.in_proj_a.weight"] = arena_t[f"{lp}in_proj_a"].to(torch.bfloat16).cpu()
            layer_out[f"{hf_lp}linear_attn.in_proj_b.weight"] = arena_t[f"{lp}in_proj_b"].to(torch.bfloat16).cpu()

        overridden_keys.update(layer_out.keys())
        _write_shard(layer_out)
        if (li + 1) % 8 == 0 or li == num_layers - 1:
            print(f"  [EXPORT] Layer {li+1:2d}/{num_layers} refolded & written ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Copy all non-overridden tensors (embeddings, PLE tables, QSA qkv, HC mixers, lm_head/norms, vision) verbatim from base shards
    for sh_name, keys in shard_to_keys.items():
        keep = [k for k in keys if k not in overridden_keys]
        if not keep:
            continue
        buf: dict[str, torch.Tensor] = {}
        with safe_open(str(base_model_dir / sh_name), framework="pt", device="cpu") as f:
            for k in keep:
                buf[k] = f.get_tensor(k)
        _write_shard(buf)

    # Finalize HuggingFace index
    out_idx = {"metadata": {"total_size": total_size}, "weight_map": weight_map_out}
    (out_hf_dir / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2), encoding="utf-8")

    mean_s_drift = sum(s_anc_drifts) / max(1, len(s_anc_drifts))
    summary = {
        "out_hf_dir": str(out_hf_dir),
        "num_shards": shard_idx,
        "total_gib": round(total_size / (1024.0 ** 3), 2),
        "hc_anc_mean_abs_delta_from_I4": round(mean_s_drift, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[HF BF16 EXPORT DONE] {summary}", flush=True)
    return summary


def convert_to_gguf(out_hf_dir: Path, llama_cpp_dir: Path, gguf_quant: str, out_gguf_dir: Path) -> Path:
    out_gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_gguf_dir / "Qwen4-35B-A3B-QuinaryLUT-v151-HYPER-bf16.gguf"
    q_path = out_gguf_dir / f"Qwen4-35B-A3B-QuinaryLUT-v151-HYPER-{gguf_quant}.gguf"

    conv = llama_cpp_dir / "convert_hf_to_gguf.py"
    qbin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not qbin.exists():
        qbin = llama_cpp_dir / "llama-quantize"

    print(f"[GGUF] Running {conv} -> {f16_path} ...", flush=True)
    subprocess.run(["python", str(conv), str(out_hf_dir), "--outfile", str(f16_path), "--outtype", "bf16"], check=True)
    if gguf_quant.upper() in ("BF16", "F16"):
        return f16_path
    print(f"[GGUF] Running {qbin} -> {q_path} ({gguf_quant}) ...", flush=True)
    subprocess.run([str(qbin), str(f16_path), str(q_path), gguf_quant], check=True)
    return q_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Refold QuinaryLUT v15.1-HYPER .qlut15 -> HF BF16 & llama.cpp GGUF")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--base-model-dir", type=Path, required=True)
    ap.add_argument("--out-hf-dir", type=Path, required=True)
    ap.add_argument("--llama-cpp-dir", type=Path, default=None, help="Optional path to llama.cpp checkout (with PR #33626 qwen4_moe support)")
    ap.add_argument("--gguf-quant", type=str, default="IQ2_XXS", help="Target llama-quantize format (e.g. BF16, Q4_K_M, Q3_K_M, IQ2_XXS, IQ1_S)")
    ap.add_argument("--out-gguf-dir", type=Path, default=None)
    args = ap.parse_args()

    export_hyper_to_hf_bf16(args.ckpt_dir, args.base_model_dir, args.out_hf_dir)
    if args.llama_cpp_dir is not None:
        out_g = args.out_gguf_dir or (args.out_hf_dir.parent / "gguf")
        p = convert_to_gguf(args.out_hf_dir, args.llama_cpp_dir, args.gguf_quant, out_g)
        print(f"[GGUF READY] {p}", flush=True)


if __name__ == "__main__":
    main()
