"""25-second Laser Diagnostic: isolate exact PPL impact of PLE, Q4-HC, Q4-Attn, and v14-MoE on Qwen/Qwen4-35B-A3B!"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-diag-qwen4")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_diag() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    from quinarylut.kernels.ops import load_v14_moe_ext, pack_qtip_cb_int8, v14_moe_routed_forward

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    ckpt_dir = Path(CKPT_DIR)
    load_v14_moe_ext()

    cb_raw = torch.load(ckpt_dir / "v14_cb_shared_q10.pt", map_location="cpu", weights_only=True)
    cb_u32, cb_scale = pack_qtip_cb_int8(cb_raw.to(device))

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)

    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    layer_types = list(text_cfg.layer_types)
    ple_layer_ids = list(getattr(text_cfg, "ple_layer_ids", []))

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_data["weight_map"]
    prefix_base = "model.language_model.layers."

    def load_keys(keys: list[str], strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, sks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in sks:
                    out[k[len(strip):] if strip and k.startswith(strip) else k] = f.get_tensor(k)
        return out

    # Check if there is any extra norm key at model.language_model top level!
    top_keys = [k for k in sorted(wmap) if ".layers." not in k and "visual." not in k and not k.startswith("mtp.")]
    print(f"[TOP-LEVEL TEXT KEYS] {top_keys}", flush=True)

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
    N_TEST, SEQ_LEN = 4, 512
    test_ids = torch.tensor([wt_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(N_TEST)], dtype=torch.long)

    rot = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    pos_3d = torch.arange(SEQ_LEN, device=device, dtype=torch.long).view(1, 1, -1).expand(3, N_TEST, -1)
    dummy = torch.zeros((N_TEST, SEQ_LEN, hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb = rot(dummy, pos_3d)
    imask = create_compression_mask(
        config=text_cfg, inputs_embeds=dummy,
        attention_mask=torch.ones((N_TEST, SEQ_LEN), dtype=torch.long, device=device), cache=None,
    )
    print(f"[IMASK] shape={tuple(imask.shape)} dtype={imask.dtype} first5={imask[0,:5].tolist()} last5={imask[0,-5:].tolist()}", flush=True)

    emb_w = load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    H0 = F.embedding(test_ids, emb_w).to(torch.bfloat16).repeat(1, 1, hc_count).contiguous()
    del emb_w

    def q4_deq(w: torch.Tensor) -> torch.Tensor:
        wf = w.to(device=device, dtype=torch.float32)
        M_, K_ = wf.shape
        wb = wf.view(M_, K_ // 128, 128)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7).to(torch.float16).float()
        return (torch.clamp(torch.round(wb / sc), -8.0, 7.0) * sc).view(M_, K_).to(torch.bfloat16)

    # Track 5 parallel hidden states across all 40 layers!
    states = {
        "bf16_ple": H0.clone(),
        "bf16_nople": H0.clone(),
        "only_q4_hc": H0.clone(),
        "only_q4_attn": H0.clone(),
        "only_v14_moe": H0.clone(),
    }

    with torch.inference_mode():
        for li in range(n_layers):
            ltype = layer_types[li]
            is_fa = ltype != "linear_attention"
            has_ple = (li + 1) in ple_layer_ids
            pfx = f"{prefix_base}{li}."
            layer_keys = [k for k in wmap if k.startswith(pfx) and ".ngram_embedding.shard_" not in k]
            sd = load_keys(layer_keys, strip=pfx)

            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=li)
            a_f32 = sd["linear_attn.A_log"].float().clone() if (not is_fa and "linear_attn.A_log" in sd) else None
            dt_f32 = sd["linear_attn.dt_bias"].float().clone() if (not is_fa and "linear_attn.dt_bias" in sd) else None
            layer.load_state_dict(sd, strict=False, assign=True)
            if has_ple:
                layer.ple.ple_embedding.ngram_embedding = nn.Identity()
            layer = layer.to(device=device, dtype=torch.bfloat16).eval()
            if a_f32 is not None:
                layer.linear_attn.A_log.data = a_f32.to(device)
            if dt_f32 is not None:
                layer.linear_attn.dt_bias.data = dt_f32.to(device)
            del sd

            ple_emb = None
            if has_ple:
                pe_mod = layer.ple.ple_embedding
                prev_ctx = test_ids.new_full((N_TEST, pe_mod.context_len), pe_mod.eos_token_id)
                tok_hist = torch.cat([prev_ctx, test_ids], dim=-1)
                shifted = [pe_mod._shift_right_ignore_eos(tok_hist, s) for s in range(pe_mod.ngram_size)]
                l_mult, h_vsz, h_off = pe_mod.layer_multipliers.cpu(), pe_mod.ngram_heads_vocab_sizes.cpu(), pe_mod.ngram_heads_offsets.cpu()
                blocks = []
                for ng in range(2, pe_mod.ngram_size + 1):
                    s_i = (ng - 2) * pe_mod.heads_per_ngram
                    e_i = s_i + pe_mod.heads_per_ngram
                    mx = shifted[0] * l_mult[0]
                    for p in range(1, ng):
                        mx = torch.bitwise_xor(mx, shifted[p] * l_mult[p])
                    blocks.append(torch.remainder(mx.unsqueeze(-1), h_vsz[s_i:e_i].view(1, 1, -1)) + h_off[s_i:e_i].view(1, 1, -1))
                ng_ids = torch.cat(blocks, dim=-1)[:, -SEQ_LEN:]
                out_e = torch.empty((N_TEST, SEQ_LEN, int(pe_mod.ngram_heads), 128), dtype=torch.bfloat16)
                row_off = 0
                for s in range(128):
                    sk = f"{prefix_base}{li}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                    w_sh = load_keys([sk])[sk]
                    r_end = row_off + int(w_sh.shape[0])
                    m = (ng_ids >= row_off) & (ng_ids < r_end)
                    if m.any():
                        out_e[m] = w_sh[ng_ids[m] - row_off]
                    row_off = r_end
                    del w_sh
                ple_emb = out_e.flatten(-2).to(device)

                class _FixedPLE(nn.Module):
                    def __init__(self, e_t): super().__init__(); self.e_t = e_t
                    def forward(self, *a, **kw): return self.e_t
                layer.ple.ple_embedding = _FixedPLE(ple_emb)

            def _run(h_cpu: torch.Tensor, use_ple: bool = True) -> torch.Tensor:
                saved_ple = layer.ple
                if has_ple and not use_ple:
                    layer.ple = None
                out = layer(
                    h_cpu.to(device), position_embeddings=pos_emb,
                    attention_mask=imask if is_fa else None, conv_mask=None, cache=None,
                    ple_input_ids=test_ids.to(device) if (has_ple and use_ple) else None,
                ).cpu()
                layer.ple = saved_ple
                return out

            # 1. Exact BF16 (with & without PLE)
            states["bf16_ple"] = _run(states["bf16_ple"], True)
            states["bf16_nople"] = _run(states["bf16_nople"], False)

            # 2. ONLY Q4 Hyper-Connections
            bak_hc = [
                layer.attn_hyper_connection.input_mix_weight_down.weight.data.clone(),
                layer.attn_hyper_connection.input_mix_weight_up.weight.data.clone(),
                layer.mlp_hyper_connection.input_mix_weight_down.weight.data.clone(),
                layer.mlp_hyper_connection.input_mix_weight_up.weight.data.clone(),
            ]
            layer.attn_hyper_connection.input_mix_weight_down.weight.data.copy_(q4_deq(bak_hc[0]))
            layer.attn_hyper_connection.input_mix_weight_up.weight.data.copy_(q4_deq(bak_hc[1]))
            layer.mlp_hyper_connection.input_mix_weight_down.weight.data.copy_(q4_deq(bak_hc[2]))
            layer.mlp_hyper_connection.input_mix_weight_up.weight.data.copy_(q4_deq(bak_hc[3]))
            states["only_q4_hc"] = _run(states["only_q4_hc"], True)
            layer.attn_hyper_connection.input_mix_weight_down.weight.data.copy_(bak_hc[0])
            layer.attn_hyper_connection.input_mix_weight_up.weight.data.copy_(bak_hc[1])
            layer.mlp_hyper_connection.input_mix_weight_down.weight.data.copy_(bak_hc[2])
            layer.mlp_hyper_connection.input_mix_weight_up.weight.data.copy_(bak_hc[3])

            # 3. ONLY Q4 Attention / DeltaNet
            if is_fa:
                bak_a = [layer.self_attn.q_proj.weight.data.clone(), layer.self_attn.k_proj.weight.data.clone(), layer.self_attn.v_proj.weight.data.clone(), layer.self_attn.o_proj.weight.data.clone()]
                layer.self_attn.q_proj.weight.data.copy_(q4_deq(bak_a[0]))
                layer.self_attn.k_proj.weight.data.copy_(q4_deq(bak_a[1]))
                layer.self_attn.v_proj.weight.data.copy_(q4_deq(bak_a[2]))
                layer.self_attn.o_proj.weight.data.copy_(q4_deq(bak_a[3]))
                states["only_q4_attn"] = _run(states["only_q4_attn"], True)
                layer.self_attn.q_proj.weight.data.copy_(bak_a[0])
                layer.self_attn.k_proj.weight.data.copy_(bak_a[1])
                layer.self_attn.v_proj.weight.data.copy_(bak_a[2])
                layer.self_attn.o_proj.weight.data.copy_(bak_a[3])
            else:
                bak_a = [layer.linear_attn.in_proj_qkv.weight.data.clone(), layer.linear_attn.in_proj_z.weight.data.clone(), layer.linear_attn.out_proj.weight.data.clone()]
                layer.linear_attn.in_proj_qkv.weight.data.copy_(q4_deq(bak_a[0]))
                layer.linear_attn.in_proj_z.weight.data.copy_(q4_deq(bak_a[1]))
                layer.linear_attn.out_proj.weight.data.copy_(q4_deq(bak_a[2]))
                states["only_q4_attn"] = _run(states["only_q4_attn"], True)
                layer.linear_attn.in_proj_qkv.weight.data.copy_(bak_a[0])
                layer.linear_attn.in_proj_z.weight.data.copy_(bak_a[1])
                layer.linear_attn.out_proj.weight.data.copy_(bak_a[2])

            # 4. ONLY v14-MoE Routed Experts (using REAL CUDA v14_moe_routed_forward on saved layer_XX.pt!)
            saved = torch.load(ckpt_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            moe = saved["moe"]
            gu, dn = moe["gu"], moe["dn"]
            cp = moe["col_perm"].to(device)
            gu_pw, gu_off, gu_rt, gu_sc, gu_rsc = gu["packed_w2"].to(device), gu["blk_u2_off"].to(device), gu["blk_rates"].to(device), gu["blk_scales"].to(device), gu["row_scale"].to(device)
            dn_pw, dn_off, dn_rt, dn_sc, dn_rsc = dn["packed_w2"].to(device), dn["blk_u2_off"].to(device), dn["blk_rates"].to(device), dn["blk_scales"].to(device), dn["row_scale"].to(device)

            class _CudaMoE(nn.Module):
                def forward(self, hs, t_idx, t_w):
                    return v14_moe_routed_forward(
                        hs.contiguous(), t_idx, t_w.float(),
                        gu_pw, gu_off, gu_rt, gu_sc, gu_rsc,
                        dn_pw, dn_off, dn_rt, dn_sc, dn_rsc,
                        cb_u32, cb_scale, col_perm=cp,
                    )
            layer.mlp.experts = _CudaMoE()
            states["only_v14_moe"] = _run(states["only_v14_moe"], True)

            if li in (0, 1, 3, 7, 15, 23, 31, 39):
                ref = states["bf16_ple"].float()
                rn = ref.norm().clamp_min(1e-6).item()
                errs = {k: round((states[k].float() - ref).norm().item() / rn, 4) for k in ("only_q4_hc", "only_q4_attn", "only_v14_moe")}
                print(f"  [L{li:02d} rel_L2 vs BF16] {errs}", flush=True)
            del layer, saved, gu_pw, dn_pw

        # Compute exact PPL for all 5 modes!
        mix_sd = load_keys([k for k in wmap if k.startswith("model.language_model.hyper_connection_mixer.")], strip="model.language_model.hyper_connection_mixer.")
        with torch.device("meta"):
            mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
        mixer.load_state_dict(mix_sd, strict=True, assign=True)
        mixer = mixer.to(device=device, dtype=torch.bfloat16).eval()
        head_w = load_keys(["lm_head.weight"])["lm_head.weight"].to(device=device, dtype=torch.bfloat16)

        ppls = {}
        for k, h_t in states.items():
            hi = mixer(h_t.to(device))
            lg = F.linear(hi[:, :-1, :], head_w).float()
            tg = test_ids[:, 1:].to(device)
            ppls[k] = round(math.exp(float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1)).item())), 3)
        print(f"\n[DIAGNOSTIC PPLs (4x512 WikiText-2 TEST) in {time.perf_counter()-t0:.1f}s]\n{json.dumps(ppls, indent=2)}", flush=True)
        return ppls


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run_diag.remote(), indent=2))
