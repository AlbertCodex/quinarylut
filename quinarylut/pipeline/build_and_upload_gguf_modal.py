"""QuinaryLUT v15.1-HYPER — Modal L4 Exact Refold + llama.cpp GGUF Builder & HuggingFace Uploader (~$0.12!).

1. Analytically refolds `/vol/qwen4_35b_v151_hyper_kd/model.qlut15` back into standard `Qwen/Qwen4-35B-A3B`
   BF16 SafeTensors inside ephemeral `/tmp/hyper_bf16_hf` (symlinking untouched base shards like 128 PLE tables!).
2. Clones `ggml-org/llama.cpp` (with merged PR #33626 `conversion/qwen4exp.py`), builds `llama-quantize`,
   converts to BF16 GGUF, and quantizes to `Q2_K` (compact, imatrix-free compatibility GGUF!).
3. Verifies the GGUF header with `gguf.GGUFReader` and uploads it directly to HuggingFace (`gguf/`).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, qwen4_image

app = modal.App("quinarylut-build-upload-gguf-l4")
BASE_MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v151_hyper_kd"


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def build_and_upload_gguf(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
    gguf_quant: str = "Q2_K",
    hf_token: str = "",
) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi
    from safetensors import safe_open
    from safetensors.torch import save_file

    from quinarylut.formats.qlut15_arena import load_qlut15_arena
    from quinarylut.kernels.ops import hyper_v4_reconstruct_bf16
    from quinarylut.quant.hadamard import hadamard_matrix

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    ckpt_dir = Path(CKPT_DIR)
    base_dir = Path(BASE_MODEL_DIR)
    hf_out = Path("/tmp/hyper_bf16_hf")
    gguf_dir = Path("/tmp/hyper_gguf")
    llama_dir = Path("/tmp/llama.cpp")
    for d in (hf_out, gguf_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    print(f"[GGUF BUILD] GPU={torch.cuda.get_device_name(0)} | ckpt={ckpt_dir} | target_quant={gguf_quant}", flush=True)

    # ---- 1. Refold .qlut15 -> Exact Standard Qwen4-35B-A3B BF16 HF Directory ----
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    num_experts = int(tcfg["num_experts"])
    hidden_size = int(tcfg["hidden_size"])
    hc_count = int(tcfg.get("hc_count", 4))
    layer_types = list(tcfg.get("layer_types", []))

    for p in base_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, hf_out / p.name)
        elif p.is_dir() and p.name == "tokenizer-compat":
            shutil.copytree(p, hf_out / p.name, dirs_exist_ok=True)

    base_idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_wmap: dict[str, str] = base_idx["weight_map"]
    prefix_base = "model.language_model." if any(k.startswith("model.language_model.") for k in base_wmap) else "model."

    _arena_buf, arena_t, arena_meta = load_qlut15_arena(ckpt_dir, device=dev)
    H256_bf16 = hadamard_matrix(256, device=dev, dtype=torch.float32).to(torch.bfloat16)

    def _dw8(i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        return (i8.float() * sc.float().unsqueeze(-1)).to(torch.bfloat16)

    def _dw8_hc_up(qi_p: torch.Tensor, sc_p: torch.Tensor) -> torch.Tensor:
        # [H, 4, R] -> [4*H, R]
        wf = (qi_p.float() * sc_p.float().unsqueeze(-1)).permute(1, 0, 2).contiguous()
        return wf.reshape(wf.shape[0] * wf.shape[1], wf.shape[2]).to(torch.bfloat16)

    def _dq4_g128(pw: torch.Tensor, sc: torch.Tensor, M_orig: int) -> torch.Tensor:
        """Exact inverse of pack_q4_g128_from_u_sc -> [M_orig, num_g128 * 128] bfloat16."""
        nt, num_g128, _, _, _ = pw.shape
        p = pw.permute(0, 3, 1, 2, 4).to(torch.int64) & 0xFFFFFFFF  # [nt, 32, num_g128, 4, 4]
        qw = torch.stack([p & 0x0F0F0F0F, (p >> 4) & 0x0F0F0F0F], dim=-1)
        u = torch.stack([(qw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(nt * 32, num_g128, 128)[:M_orig]
        q_signed = (u.to(torch.int16) - 8).float()
        sc_row = sc.permute(0, 2, 1).reshape(nt * 32, num_g128)[:M_orig].float().unsqueeze(-1)
        return (q_signed * sc_row).reshape(M_orig, num_g128 * 128).to(torch.bfloat16)

    def _apply_h256_right(W: torch.Tensor) -> torch.Tensor:
        orig = W.shape
        return (W.reshape(-1, 256) @ H256_bf16).reshape(orig)

    def _get_eff_sc(lp: str, tag: str) -> torch.Tensor:
        rsc = arena_t[f"{lp}{tag}_row_scale"].float().unsqueeze(-1)
        bsc = arena_t[f"{lp}{tag}_blk_scales"].float().permute(0, 2, 1)
        rates = arena_t[f"{lp}{tag}_tile_rates"]
        nz = (rates > 0).repeat_interleave(32, dim=1).float()
        return (bsc * (rsc / 127.0) * nz).contiguous()

    weight_map_out: dict[str, str] = {}
    overridden: set[str] = set()
    total_size = 0
    shard_id = 0
    all_eids = torch.arange(num_experts, device=dev, dtype=torch.long)

    def _write_shard(td: dict[str, torch.Tensor]) -> None:
        nonlocal shard_id, total_size
        shard_id += 1
        fname = f"refold-{shard_id:05d}.safetensors"
        save_file(td, str(hf_out / fname))
        for k, v in td.items():
            weight_map_out[k] = fname
            overridden.add(k)
            total_size += v.numel() * v.element_size()

    with torch.inference_mode():
        for li in range(num_layers):
            lp = f"L{li:02d}."
            hf_lp = f"{prefix_base}layers.{li}."
            lo: dict[str, torch.Tensor] = {}

            # Hyper-Connection mixers (attn & mlp)
            for hc_k, hf_hc in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
                di = _dw8(arena_t[f"{lp}{hc_k}_di_i8"], arena_t[f"{lp}{hc_k}_di_sc"]).cpu()
                lo[f"{hf_lp}{hf_hc}.input_mix_weight_down.weight"] = di[:-hc_count].contiguous()
                lo[f"{hf_lp}{hf_hc}.block_inject_weight.weight"] = di[-hc_count:].contiguous()
                lo[f"{hf_lp}{hf_hc}.input_mix_weight_up.weight"] = _dw8_hc_up(
                    arena_t[f"{lp}{hc_k}_up_i8"], arena_t[f"{lp}{hc_k}_up_sc"]
                ).cpu()
                lo[f"{hf_lp}{hf_hc}.hc_norm.weight"] = (arena_t[f"{lp}{hc_k}_norm"].float() - 1.0).to(torch.bfloat16).cpu()

            # Routed experts (exact mathematical refold of Q_in_T, H256, Q_out!)
            cb_sc = float(arena_meta["layer_cb_scales"][str(li)])
            cb_f32 = arena_t[f"{lp}cb_i32"].view(torch.int8).view(1024, 4).float() * cb_sc
            Q_in_T = _dw8(arena_t[f"{lp}Q_in_T_i8"], arena_t[f"{lp}Q_in_T_sc"])
            Q_out = _dw8(arena_t[f"{lp}Q_out_i8"], arena_t[f"{lp}Q_out_sc"]) if f"{lp}Q_out_i8" in arena_t else None
            gu_sc = _get_eff_sc(lp, "gu")
            dn_sc = _get_eff_sc(lp, "dn")

            W_gu_all = torch.empty((num_experts, 1024, hidden_size), dtype=torch.bfloat16, device="cpu")
            W_dn_all = torch.empty((num_experts, hidden_size, 512), dtype=torch.bfloat16, device="cpu")
            for e0 in range(0, num_experts, 64):
                eids = all_eids[e0 : e0 + 64]
                W_gu_h = hyper_v4_reconstruct_bf16(
                    arena_t[f"{lp}gu_packed_w2"], arena_t[f"{lp}gu_tile_u2_off"], arena_t[f"{lp}gu_tile_rates"],
                    cb_f32, gu_sc.index_select(0, eids), eids,
                )
                W_gu_all[e0 : e0 + 64].copy_(torch.matmul(_apply_h256_right(W_gu_h), Q_in_T).cpu())

                W_dn_h = hyper_v4_reconstruct_bf16(
                    arena_t[f"{lp}dn_packed_w2"], arena_t[f"{lp}dn_tile_u2_off"], arena_t[f"{lp}dn_tile_rates"],
                    cb_f32, dn_sc.index_select(0, eids), eids,
                )
                W_dn_std = _apply_h256_right(W_dn_h)
                if Q_out is not None:
                    W_dn_std = torch.matmul(Q_out.unsqueeze(0), W_dn_std)
                W_dn_all[e0 : e0 + 64].copy_(W_dn_std.cpu())

            lo[f"{hf_lp}mlp.experts.gate_up_proj"] = W_gu_all
            lo[f"{hf_lp}mlp.experts.down_proj"] = W_dn_all
            lo[f"{hf_lp}mlp.gate.weight"] = arena_t[f"{lp}router_w"].to(torch.bfloat16).cpu()

            sh_gu = _dw8(arena_t[f"{lp}sh_gu_i8"], arena_t[f"{lp}sh_gu_sc"]).cpu()
            sh_g, sh_u = sh_gu.chunk(2, dim=0)
            lo[f"{hf_lp}mlp.shared_expert.gate_proj.weight"] = sh_g.contiguous()
            lo[f"{hf_lp}mlp.shared_expert.up_proj.weight"] = sh_u.contiguous()
            lo[f"{hf_lp}mlp.shared_expert.down_proj.weight"] = _dw8(arena_t[f"{lp}sh_dn_i8"], arena_t[f"{lp}sh_dn_sc"]).cpu()
            lo[f"{hf_lp}mlp.shared_expert_gate.weight"] = arena_t[f"{lp}sh_gate_s"].to(torch.bfloat16).cpu()

            is_fa = (layer_types[li] != "linear_attention") if li < len(layer_types) else ((li + 1) % 4 == 0)
            if is_fa:
                lo[f"{hf_lp}self_attn.q_norm.weight"] = (arena_t[f"{lp}q_norm"].float() - 1.0).to(torch.bfloat16).cpu()
                lo[f"{hf_lp}self_attn.k_norm.weight"] = (arena_t[f"{lp}k_norm"].float() - 1.0).to(torch.bfloat16).cpu()
                lo[f"{hf_lp}self_attn.o_proj.weight"] = _dw8(arena_t[f"{lp}o_i8"], arena_t[f"{lp}o_sc"]).cpu()
            else:
                out_k = int(arena_t[f"{lp}dn_out_q4"].shape[1]) * 128
                qkvz_m = int(arena_t[f"{lp}dn_qkvz_q4"].shape[0]) * 32
                qkvz = _dq4_g128(arena_t[f"{lp}dn_qkvz_q4"], arena_t[f"{lp}dn_qkvz_sc"], qkvz_m).cpu()
                qkv_dim = qkvz_m - out_k
                lo[f"{hf_lp}linear_attn.in_proj_qkv.weight"] = qkvz[:qkv_dim].contiguous()
                lo[f"{hf_lp}linear_attn.in_proj_z.weight"] = qkvz[qkv_dim:].contiguous()
                lo[f"{hf_lp}linear_attn.out_proj.weight"] = _dq4_g128(arena_t[f"{lp}dn_out_q4"], arena_t[f"{lp}dn_out_sc"], hidden_size).cpu()
                lo[f"{hf_lp}linear_attn.conv1d.weight"] = arena_t[f"{lp}conv_w"].to(torch.bfloat16).cpu()
                lo[f"{hf_lp}linear_attn.A_log"] = arena_t[f"{lp}A_log"].float().cpu()
                lo[f"{hf_lp}linear_attn.dt_bias"] = arena_t[f"{lp}dt_bias"].float().cpu()
                lo[f"{hf_lp}linear_attn.norm.weight"] = arena_t[f"{lp}gnorm_w"].to(torch.bfloat16).cpu()
                lo[f"{hf_lp}linear_attn.in_proj_a.weight"] = arena_t[f"{lp}in_proj_a"].to(torch.bfloat16).cpu()
                lo[f"{hf_lp}linear_attn.in_proj_b.weight"] = arena_t[f"{lp}in_proj_b"].to(torch.bfloat16).cpu()

            _write_shard(lo)
            del lo, W_gu_all, W_dn_all
            if (li + 1) % 10 == 0:
                print(f"  [REFOLD] Layer {li+1:2d}/{num_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Final HC mixer + unpermuted Hybrid W8+Q4 lm_head!
        fin_d: dict[str, torch.Tensor] = {}
        fm_pfx = f"{prefix_base}hyper_connection_mixer."
        fin_d[f"{fm_pfx}input_mix_weight_down.weight"] = _dw8(arena_t["final.hc_dn_i8"], arena_t["final.hc_dn_sc"]).cpu()
        fin_d[f"{fm_pfx}input_mix_weight_up.weight"] = _dw8_hc_up(arena_t["final.hc_up_i8"], arena_t["final.hc_up_sc"]).cpu()
        fin_d[f"{fm_pfx}hc_norm.weight"] = (arena_t["final.hc_norm"].float() - 1.0).to(torch.bfloat16).cpu()

        if "final.lm_head_top_i8" in arena_t and "final.vocab_perm" in arena_t:
            vperm = arena_t["final.vocab_perm"].long().cpu()
            top_w = _dw8(arena_t["final.lm_head_top_i8"], arena_t["final.lm_head_top_sc"]).cpu()
            n_top = int(top_w.shape[0])
            n_tail = int(vperm.shape[0]) - n_top
            rq4 = arena_t["final.lm_head_rest_q4"]
            rsc = arena_t["final.lm_head_rest_sc"]
            lmh = torch.empty((vperm.shape[0], hidden_size), dtype=torch.bfloat16)
            lmh[vperm[:n_top]] = top_w
            # Chunk rest_q4 unpack to keep peak GPU RAM tiny (~0.4 GiB)
            nt_tot = int(rq4.shape[0])
            row_cur = 0
            for t0_i in range(0, nt_tot, 1024):
                t1_i = min(nt_tot, t0_i + 1024)
                m_c = min((t1_i - t0_i) * 32, n_tail - row_cur)
                chunk_w = _dq4_g128(rq4[t0_i:t1_i], rsc[t0_i:t1_i], m_c).cpu()
                lmh[vperm[n_top + row_cur : n_top + row_cur + m_c]] = chunk_w
                row_cur += m_c
            fin_d["lm_head.weight"] = lmh
        _write_shard(fin_d)
        del fin_d

    # Release GPU arena before llama.cpp conversion!
    del _arena_buf, arena_t, H256_bf16
    gc.collect()
    torch.cuda.empty_cache()

    # Symlink untouched base shards (zero copy!) or rewrite only mixed shards!
    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in base_wmap.items():
        shard_to_keys.setdefault(sh, []).append(k)

    for sh_name, keys in shard_to_keys.items():
        keep = [k for k in keys if k not in overridden]
        if not keep:
            continue
        if len(keep) == len(keys):
            os.symlink(str(base_dir / sh_name), str(hf_out / sh_name))
            for k in keep:
                weight_map_out[k] = sh_name
        else:
            buf = {}
            with safe_open(str(base_dir / sh_name), framework="pt", device="cpu") as f:
                for k in keep:
                    buf[k] = f.get_tensor(k)
            _write_shard(buf)

    (hf_out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map_out}, indent=2),
        encoding="utf-8",
    )
    print(f"[REFOLD COMPLETE in {time.perf_counter()-t0:.1f}s] HF BF16 dir ready at {hf_out}!", flush=True)

    # ---- 2. Clone llama.cpp (PR #33626 merged!) & Build llama-quantize ----
    t_lc = time.perf_counter()
    if llama_dir.exists():
        shutil.rmtree(llama_dir)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
    subprocess.run(["pip", "install", "-q", "cmake", "ninja", str(llama_dir / "gguf-py"), "mistral-common"], check=False)
    subprocess.run([
        "cmake", "-G", "Ninja", "-B", str(llama_dir / "build"), "-S", str(llama_dir),
        "-DGGML_CUDA=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_CURL=OFF",
    ], check=True)
    subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)
    print(f"[LLAMA.CPP READY in {time.perf_counter()-t_lc:.1f}s]", flush=True)

    # ---- 3. Convert HF BF16 -> BF16 GGUF -> Quantized GGUF ----
    bf16_gguf = gguf_dir / "hyper_bf16.gguf"
    final_name = f"Qwen4-35B-A3B-QuinaryLUT-v151-HYPER-{gguf_quant}.gguf"
    final_gguf = gguf_dir / final_name

    t_cv = time.perf_counter()
    subprocess.run([
        "python", str(llama_dir / "convert_hf_to_gguf.py"),
        str(hf_out), "--outfile", str(bf16_gguf), "--outtype", "bf16", "--no-mtp",
    ], check=True)
    print(f"[CONVERT BF16 GGUF in {time.perf_counter()-t_cv:.1f}s] {bf16_gguf.stat().st_size / 1024**3:.2f} GiB", flush=True)
    shutil.rmtree(hf_out, ignore_errors=True)

    qbin = llama_dir / "build" / "bin" / "llama-quantize"
    if not qbin.exists():
        qbin = llama_dir / "build" / "llama-quantize"
    t_q = time.perf_counter()
    subprocess.run([str(qbin), str(bf16_gguf), str(final_gguf), gguf_quant], check=True)
    bf16_gguf.unlink(missing_ok=True)
    gguf_gib = round(final_gguf.stat().st_size / (1024.0 ** 3), 3)
    print(f"[QUANTIZE {gguf_quant} DONE in {time.perf_counter()-t_q:.1f}s] {final_name} = {gguf_gib:.3f} GiB!", flush=True)

    # Quick GGUF integrity verification via gguf.GGUFReader!
    import gguf
    rd = gguf.GGUFReader(str(final_gguf))
    n_tensors = len(rd.tensors)
    arch_field = rd.get_field("general.architecture")
    arch_str = str(bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8", errors="ignore")) if arch_field else "unknown"
    print(f"[GGUF VERIFIED] arch={arch_str} | tensors={n_tensors} | size={gguf_gib:.3f} GiB!", flush=True)

    # ---- 4. Upload GGUF to HuggingFace ----
    tok_val = hf_token or os.environ.get("HF_TOKEN", "")
    if not tok_val:
        raise ValueError("HF_TOKEN required to upload GGUF!")
    api = HfApi(token=tok_val)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    t_up = time.perf_counter()
    api.upload_file(
        path_or_fileobj=str(final_gguf),
        path_in_repo=f"gguf/{final_name}",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Add llama.cpp compatibility GGUF ({final_name}, {gguf_gib:.2f} GiB) from QuinaryLUT v15.1-HYPER",
    )
    print(f"[HF GGUF UPLOAD DONE in {time.perf_counter()-t_up:.1f}s] https://huggingface.co/{repo_id}/blob/main/gguf/{final_name}", flush=True)

    shutil.rmtree(gguf_dir, ignore_errors=True)
    tot_s = round(time.perf_counter() - t0, 1)
    _record_spend("build_upload_gguf_l4", "L4", tot_s)
    return {
        "repo_id": repo_id,
        "gguf_file": f"gguf/{final_name}",
        "gguf_gib": gguf_gib,
        "arch": arch_str,
        "num_tensors": n_tensors,
        "total_sec": tot_s,
    }


@app.local_entrypoint()
def main(
    repo_id: str = "albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
    gguf_quant: str = "Q2_K",
) -> None:
    tok = os.environ.get("HF_TOKEN", "")
    print(json.dumps(build_and_upload_gguf.remote(repo_id=repo_id, gguf_quant=gguf_quant, hf_token=tok), indent=2))
