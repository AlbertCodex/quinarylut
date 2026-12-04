"""$0.01 L4 Verification Scout for QuinaryLUT v14.5:
1. Exact 8x512 WikiText-2 TEST PPL: Baseline BF16 vs W8A16 per-row INT8 on HC (81x) + QSA (10x) + Shared (40x).
2. Exact Qwen4 Native MTP forward formula discovery + real multi-step acceptance rate (step +1..+5) on Code & Wiki!
"""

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

app = modal.App("quinarylut-scout-qwen4-v145")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14_kl"


@app.function(image=qwen4_image, gpu="L4", memory=65536, cpu=8.0, timeout=900, volumes={VOL_PATH: VOLUME})
def scout_v145() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from quinarylut.runtime.engine_27b_v12 import _apply_partial_rope
    from quinarylut.runtime.engine_qwen4_35b_v14 import V14EngineQwen4, _grouped_rmsnorm_1p, _rmsnorm_1p

    eng = V14EngineQwen4(MODEL_DIR, CKPT_DIR, max_seq_len=2048, use_q4_kv=True)
    dev = eng.device

    # ------------------------------------------------------------------
    # PART 1: Discover EXACT Qwen4 Native MTP formula & acceptance rate!
    # ------------------------------------------------------------------
    idx_data = json.loads((Path(MODEL_DIR) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]
    mtp_keys = sorted([k for k in wmap if k.startswith("mtp.")])
    by_sh: dict[str, list[str]] = defaultdict(list)
    for k in mtp_keys:
        by_sh[wmap[k]].append(k)
    msd: dict[str, torch.Tensor] = {}
    for sh, ks in by_sh.items():
        with safe_open(str(Path(MODEL_DIR) / sh), framework="pt", device="cpu") as f:
            for k in ks:
                msd[k] = f.get_tensor(k).to(dev)

    # Check weight statistics of pre_fc_norm_* to see if zero-centered (1+w) or raw (w)
    for nk in ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.hyper_connection_mixer.hc_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight"):
        t = msd[nk].float()
        print(f"  [NORM STAT] {nk:52s}: mean={t.mean().item():+.4f} std={t.std().item():.4f} min={t.min().item():+.4f} max={t.max().item():+.4f}", flush=True)

    # Capture 4-stream h [S, 8192] BEFORE final_mixer + target argmax predictions on a real coding prompt!
    code_text = (
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.cache = {}\n"
    )
    toks = eng.tokenizer.encode(code_text, add_special_tokens=False)[:96]
    S = len(toks)
    eng.reset_cache()
    ple_all = eng.cpu_ple.step_seq(toks).to(dev)

    # Run backbone chunk-by-chunk and capture 4-stream h BEFORE final_mixer AND final h [S, 2048]
    h4_list = []
    hf_list = []
    with torch.inference_mode():
        for s0 in range(0, S, 12):
            s1 = min(S, s0 + 12)
            t_in = torch.tensor(toks[s0:s1], dtype=torch.long, device=dev)
            p_in = torch.arange(s0, s1, dtype=torch.long, device=dev)
            pe = ple_all[s0:s1]
            B = s1 - s0
            h0 = eng.embed_w.index_select(0, t_in.cpu()).to(dev) if not eng.embed_on_gpu else F.embedding(t_in, eng.embed_w)
            h = h0.repeat(1, eng.hc_count)
            cos = eng.cos_table.index_select(0, p_in)
            sin = eng.sin_table.index_select(0, p_in)
            for ld in eng.layers:
                if ld["has_ple"]:
                    h = h + eng._ple_forward(h, pe, ld)
                x_attn, inj_a = eng._hc_step(h, ld["attn_hc_norm"], ld["attn_hc_down"], ld["attn_hc_up"], ld["attn_hc_inject"])
                if ld["type"] == "linear_attention":
                    from quinarylut.kernels.ops import v14_deltanet_step_trace
                    di = ld["dn_idx"]
                    qkvz = ld["qkvz"](x_attn)
                    ab = F.linear(x_attn, ld["w_ab"])
                    core = v14_deltanet_step_trace(
                        qkvz[:, :8192], qkvz[:, 8192:], ab[:, :eng.dn_v_heads], ab[:, eng.dn_v_heads:],
                        eng.conv_states[di], ld["conv_w"], ld["A_log"], ld["dt_bias"],
                        eng.rec_states[di], ld["gnorm_w"],
                        num_k_heads=eng.dn_k_heads, num_v_heads=eng.dn_v_heads, eps=eng.eps, use_sigmoid_gate=True,
                    )
                    y_attn = ld["out_proj"](core)
                else:
                    from quinarylut.kernels.ops import v14_gqa_q4_decode, v14_kv_hadamard_q4_write
                    fi = ld["fa_idx"]
                    qkv = ld["qkv"](x_attn)
                    q_gate = qkv[:, : eng.num_q_heads * eng.head_dim * 2].view(B, eng.num_q_heads, eng.head_dim * 2)
                    q_raw, gate = torch.chunk(q_gate, 2, dim=-1)
                    k_raw = qkv[:, eng.num_q_heads * eng.head_dim * 2 : eng.num_q_heads * eng.head_dim * 2 + eng.num_kv_heads * eng.head_dim].view(B, eng.num_kv_heads, eng.head_dim)
                    v_raw = qkv[:, eng.num_q_heads * eng.head_dim * 2 + eng.num_kv_heads * eng.head_dim :].view(B, eng.num_kv_heads, eng.head_dim)
                    q = _rmsnorm_1p(q_raw, ld["q_norm"], eng.eps)
                    k = _rmsnorm_1p(k_raw, ld["k_norm"], eng.eps)
                    q, k = _apply_partial_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
                    v14_kv_hadamard_q4_write(k, v_raw, p_in, eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi])
                    attn_out = v14_gqa_q4_decode(q, gate.reshape(B, -1), eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi], p_in, sm_scale=eng.sm_scale)
                    y_attn = ld["o_proj"](attn_out)
                h = h + (y_attn.unsqueeze(1) * inj_a.unsqueeze(2)).flatten(-2)
                x_mlp, inj_m = eng._hc_step(h, ld["mlp_hc_norm"], ld["mlp_hc_down"], ld["mlp_hc_up"], ld["mlp_hc_inject"])
                from quinarylut.kernels.ops import v14_moe_routed_forward
                r_probs = F.softmax(F.linear(x_mlp, ld["router_w"]), dim=-1, dtype=torch.float32)
                tw, ti = torch.topk(r_probs, eng.top_k, dim=-1)
                tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
                y_routed = v14_moe_routed_forward(
                    x_mlp, ti, tw,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                    eng.cb_u32, eng.cb_scale, col_perm=ld["col_perm"],
                )
                sh_gu = F.linear(x_mlp, ld["sh_gate_up"])
                sh_g, sh_u = sh_gu.chunk(2, dim=-1)
                y_sh = torch.sigmoid(F.linear(x_mlp, ld["sh_gate_s"])) * F.linear(F.silu(sh_g) * sh_u, ld["sh_down"])
                h = h + ((y_routed + y_sh).unsqueeze(1) * inj_m.unsqueeze(2)).flatten(-2)
            h4_list.append(h)
            hn_f = _grouped_rmsnorm_1p(h, eng.final_mixer["norm"], eng.hidden_size, eng.eps)
            mf = F.silu(F.linear(hn_f, eng.final_mixer["down"]) * 0.25)
            mw = torch.sigmoid(F.linear(mf, eng.final_mixer["up"])).view(B, eng.hc_count, eng.hidden_size)
            hf_list.append((mw * hn_f.view(B, eng.hc_count, eng.hidden_size)).mean(dim=-2))

        h4_all = torch.cat(h4_list, dim=0)  # [S, 8192]
        hf_all = torch.cat(hf_list, dim=0)  # [S, 2048]
        # Target argmax at position t predicts token t+1!
        tgt_logits = eng.lm_head(hf_all)
        tgt_pred = tgt_logits.argmax(dim=-1)  # [S], tgt_pred[t] is target's prediction for pos t+1!
        # So MTP given (h_t, embed(tok_{t+1})) at pos=t (or t+1) should predict tok_{t+2} == tgt_pred[t+1]!
        # Let's test candidate MTP fusion formulas + pos_offset in {0, 1}!

        # Pre-prepare MTP layer-0 weights in exact BF16
        def _run_mtp_layer(h_in4: torch.Tensor, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            T = h_in4.shape[0]
            # Attn HC
            hn = _grouped_rmsnorm_1p(h_in4, 1.0 + msd["mtp.layers.0.attn_hyper_connection.hc_norm.weight"].float(), eng.hidden_size, eng.eps)
            mix = F.silu(F.linear(hn, msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]) * 0.25)
            mw = torch.sigmoid(F.linear(mix, msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"])).view(T, 4, 2048)
            x_a = (mw * hn.view(T, 4, 2048)).mean(dim=-2)
            inj_a = 2.0 * torch.sigmoid(F.linear(hn, msd["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"]) * 0.25)

            # Full Attention (causal dense over T)
            q_g = F.linear(x_a, msd["mtp.layers.0.self_attn.q_proj.weight"]).view(T, 16, 512)
            q_r, gate = q_g.chunk(2, dim=-1)
            k_r = F.linear(x_a, msd["mtp.layers.0.self_attn.k_proj.weight"]).view(T, 2, 256)
            v_r = F.linear(x_a, msd["mtp.layers.0.self_attn.v_proj.weight"]).view(T, 2, 256)
            q = _rmsnorm_1p(q_r, 1.0 + msd["mtp.layers.0.self_attn.q_norm.weight"].float(), eng.eps)
            k = _rmsnorm_1p(k_r, 1.0 + msd["mtp.layers.0.self_attn.k_norm.weight"].float(), eng.eps)
            cos = eng.cos_table.index_select(0, pos_ids).unsqueeze(1)
            sin = eng.sin_table.index_select(0, pos_ids).unsqueeze(1)
            q, k = _apply_partial_rope(q, k, cos, sin)
            # Causal SDPA with GQA repeat
            qf = q.transpose(0, 1).unsqueeze(0)  # [1, 16, T, 256]
            kf = k.transpose(0, 1).repeat_interleave(8, dim=0).unsqueeze(0)
            vf = v_r.transpose(0, 1).repeat_interleave(8, dim=0).unsqueeze(0)
            ao = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True)[0].transpose(0, 1).reshape(T, -1)
            y_a = F.linear(ao * torch.sigmoid(gate.reshape(T, -1)), msd["mtp.layers.0.self_attn.o_proj.weight"])
            h = h_in4 + (y_a.unsqueeze(1) * inj_a.unsqueeze(2)).flatten(-2)

            # MLP HC
            hn = _grouped_rmsnorm_1p(h, 1.0 + msd["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"].float(), eng.hidden_size, eng.eps)
            mix = F.silu(F.linear(hn, msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"]) * 0.25)
            mw = torch.sigmoid(F.linear(mix, msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"])).view(T, 4, 2048)
            x_m = (mw * hn.view(T, 4, 2048)).mean(dim=-2)
            inj_m = 2.0 * torch.sigmoid(F.linear(hn, msd["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"]) * 0.25)

            # MoE BF16 exact
            rp = F.softmax(F.linear(x_m, msd["mtp.layers.0.mlp.gate.weight"]), dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(rp, 8, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
            gu_w = msd["mtp.layers.0.mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
            dn_w = msd["mtp.layers.0.mlp.experts.down_proj"]     # [256, 2048, 512]
            y_r = torch.zeros_like(x_m)
            for t_i in range(T):
                eids = ti[t_i]
                ew = tw[t_i]
                xt = x_m[t_i : t_i + 1]
                for ki in range(8):
                    eid = int(eids[ki].item())
                    gu_o = F.linear(xt, gu_w[eid])
                    g_o, u_o = gu_o.chunk(2, dim=-1)
                    d_o = F.linear(F.silu(g_o) * u_o, dn_w[eid])
                    y_r[t_i] += ew[ki] * d_o[0]
            sh_g = F.linear(x_m, msd["mtp.layers.0.mlp.shared_expert.gate_proj.weight"])
            sh_u = F.linear(x_m, msd["mtp.layers.0.mlp.shared_expert.up_proj.weight"])
            y_sh = torch.sigmoid(F.linear(x_m, msd["mtp.layers.0.mlp.shared_expert_gate.weight"])) * F.linear(F.silu(sh_g) * sh_u, msd["mtp.layers.0.mlp.shared_expert.down_proj.weight"])
            h = h + ((y_r + y_sh).unsqueeze(1) * inj_m.unsqueeze(2)).flatten(-2)

            # Final MTP HC mixer -> [T, 2048]
            hn_f = _grouped_rmsnorm_1p(h, 1.0 + msd["mtp.hyper_connection_mixer.hc_norm.weight"].float(), eng.hidden_size, eng.eps)
            mf = F.silu(F.linear(hn_f, msd["mtp.hyper_connection_mixer.input_mix_weight_down.weight"]) * 0.25)
            mw = torch.sigmoid(F.linear(mf, msd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])).view(T, 4, 2048)
            h_fin = (mw * hn_f.view(T, 4, 2048)).mean(dim=-2)
            return h, h_fin

        emb_next = eng.embed_w.index_select(0, torch.tensor(toks[1:], dtype=torch.long)).to(dev)  # [S-1, 2048]
        h4_prev = h4_all[:-1]  # [S-1, 8192]
        gt_next2 = torch.tensor(toks[2:], dtype=torch.long, device=dev)  # ground truth tok_{t+2}
        tgt_next2 = tgt_pred[1:-1]  # target model's greedy pred for tok_{t+2}

        w_ne = 1.0 + msd["mtp.pre_fc_norm_embedding.weight"].float()
        w_nh = 1.0 + msd["mtp.pre_fc_norm_hidden.weight"].float()
        en = _rmsnorm_1p(emb_next, w_ne, eng.eps)  # [S-1, 2048]
        hn4 = _grouped_rmsnorm_1p(h4_prev, w_nh, 2048, eng.eps).view(S - 1, 4, 2048)
        fe = F.linear(en, msd["mtp.fc_embedding.weight"]).unsqueeze(1)  # [S-1, 1, 2048]
        fh = F.linear(hn4, msd["mtp.fc_hidden.weight"])                  # [S-1, 4, 2048]

        variants = [
            ("add_pos0", (fh + fe).flatten(-2), torch.arange(0, S - 1, device=dev)),
            ("add_pos1", (fh + fe).flatten(-2), torch.arange(1, S, device=dev)),
            ("avg_pos0", (0.5 * (fh + fe)).flatten(-2), torch.arange(0, S - 1, device=dev)),
            ("add_plus_resid_pos0", (h4_prev.view(S - 1, 4, 2048) + fh + fe).flatten(-2), torch.arange(0, S - 1, device=dev)),
            # Also check if norm is raw w instead of 1+w (in case pre_fc_norm wasn't zero-centered)
            ("raw_norm_add_pos0", (
                F.linear(_grouped_rmsnorm_1p(h4_prev, msd["mtp.pre_fc_norm_hidden.weight"].float(), 2048, eng.eps).view(S - 1, 4, 2048), msd["mtp.fc_hidden.weight"])
                + F.linear(_rmsnorm_1p(emb_next, msd["mtp.pre_fc_norm_embedding.weight"].float(), eng.eps), msd["mtp.fc_embedding.weight"]).unsqueeze(1)
            ).flatten(-2), torch.arange(0, S - 1, device=dev)),
        ]
        mtp_results = {}
        for vname, h_in4, p_ids in variants:
            _, h_fin = _run_mtp_layer(h_in4, p_ids)
            preds = eng.lm_head(h_fin[:-1]).argmax(dim=-1)  # predicts tok_{t+2}
            acc_gt = float((preds == gt_next2).float().mean().item())
            acc_tgt = float((preds == tgt_next2).float().mean().item())
            mtp_results[vname] = {"acc_gt": round(acc_gt, 4), "acc_tgt": round(acc_tgt, 4)}
            print(f"[MTP FORMULA TEST] {vname:22s}: acc_vs_GT={acc_gt*100:5.1f}% | acc_vs_TARGET_GREEDY={acc_tgt*100:5.1f}%", flush=True)

    del msd
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 2: Exact 8x512 WikiText-2 TEST PPL: BF16 vs W8A16 per-row INT8!
    # ------------------------------------------------------------------
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    toks_all = eng.tokenizer.encode("\n\n".join([x for x in ds["text"] if x.strip()]), add_special_tokens=False)
    chunks = [toks_all[i * 512 : (i + 1) * 512] for i in range(8)]

    def eval_ppl_8() -> float:
        nll, cnt = 0.0, 0
        for ch in chunks:
            lg = eng.eval_logits_sequence(ch, chunk_size=12)
            tgt = torch.tensor(ch[1:], dtype=torch.long, device=dev)
            nll += float(F.cross_entropy(lg[:-1], tgt, reduction="sum").item())
            cnt += len(ch) - 1
        return math.exp(nll / cnt)

    ppl_base = eval_ppl_8()
    print(f"\n[INT8 ABLATION 8x512] Baseline BF16 HC+QSA+Shared PPL = {ppl_base:.4f}", flush=True)

    def fake_w8_row(w: torch.Tensor) -> tuple[torch.Tensor, float]:
        wf = w.float()
        sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        wq = torch.round(wf / sc).clamp(-127.0, 127.0) * sc
        sqnr = 10.0 * math.log10((wf.pow(2).sum() / (wf - wq).pow(2).sum().clamp_min(1e-12)).item())
        return wq.to(w.dtype), sqnr

    sqnrs: dict[str, list[float]] = defaultdict(list)
    for ld in eng.layers:
        for k in ("attn_hc_down", "attn_hc_up", "mlp_hc_down", "mlp_hc_up"):
            wq, s = fake_w8_row(ld[k].w)
            ld[k].w.copy_(wq)
            sqnrs["hc"].append(s)
        if ld["type"] != "linear_attention":
            for k in ("qkv", "o_proj"):
                wq, s = fake_w8_row(ld[k].w)
                ld[k].w.copy_(wq)
                sqnrs["qsa"].append(s)
        for k in ("sh_gate_up", "sh_down"):
            wq, s = fake_w8_row(ld[k])
            ld[k].copy_(wq)
            sqnrs["shared"].append(s)
    for k in ("down", "up"):
        wq, s = fake_w8_row(eng.final_mixer[k])
        eng.final_mixer[k].copy_(wq)
        sqnrs["hc"].append(s)

    ppl_i8 = eval_ppl_8()
    avg_sq = {k: round(sum(v) / len(v), 2) for k, v in sqnrs.items()}
    print(
        f"[INT8 ABLATION 8x512] W8A16 Per-Row INT8 HC+QSA+Shared PPL = {ppl_i8:.4f} (delta = {ppl_i8 - ppl_base:+.4f}) | "
        f"avg SQNR dB = {avg_sq}",
        flush=True,
    )
    return {
        "mtp_results": mtp_results,
        "ppl_base_8x512": round(ppl_base, 4),
        "ppl_w8_8x512": round(ppl_i8, 4),
        "delta_w8": round(ppl_i8 - ppl_base, 4),
        "sqnr_db": avg_sq,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(scout_v145.remote(), indent=2))
