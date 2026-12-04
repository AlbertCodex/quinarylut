"""Ultra-cheap (~$0.01!) v14.5 Reconnaissance:
1. CPU-only ($0.0001): Inspect ALL `mtp.*` tensors (shapes, dtypes, byte sizes) & QSA/MTP config in /vol/models/Qwen4-35B-A3B.
2. L4 (~$0.01): Exact per-component CUDA-Event timing of V14EngineQwen4 at B=1, B=5, B=8 + INT8 (per-row & g128) PPL check on HC/QSA/Shared!
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-profile-qwen4-v145")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14_kl"


@app.function(image=qwen4_image, cpu=2.0, memory=8192, timeout=300, volumes={VOL_PATH: VOLUME})
def inspect_mtp_cpu() -> dict[str, Any]:
    from safetensors import safe_open

    model_dir = Path(MODEL_DIR)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    interesting_cfg = {
        k: v for k, v in tcfg.items()
        if any(w in k.lower() for w in ("mtp", "qsa", "index", "hc", "hyper", "ple", "head", "hidden", "inter", "expert", "rope", "vocab", "layer"))
        and k != "layer_types"
    }
    print("[TEXT CONFIG RELEVANT]\n" + json.dumps(interesting_cfg, indent=2), flush=True)

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]
    mtp_keys = sorted([k for k in wmap if k.startswith("mtp.")])
    by_sh: dict[str, list[str]] = defaultdict(list)
    for k in mtp_keys:
        by_sh[wmap[k]].append(k)

    shapes: dict[str, tuple[list[int], str]] = {}
    total_params = 0
    total_bytes = 0
    for sh, ks in sorted(by_sh.items()):
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in ks:
                sl = f.get_slice(k)
                sh_l = list(sl.get_shape())
                dt = str(sl.get_dtype())
                n = 1
                for x in sh_l:
                    n *= x
                total_params += n
                bpe = 2 if ("BF16" in dt or "F16" in dt) else (4 if "F32" in dt else 1)
                total_bytes += n * bpe
                shapes[k] = (sh_l, dt)

    print(f"[MTP SUMMARY] {len(mtp_keys)} keys | {total_params/1e9:.3f}B params | {total_bytes/(1024**3):.3f} GiB BF16", flush=True)
    for k, (sh_l, dt) in shapes.items():
        print(f"  {k:65s}  {str(sh_l):22s}  {dt}", flush=True)

    # Also check QSA indexer keys on layer 3
    idx_keys = sorted([k for k in wmap if ".layers.3." in k and "indexer" in k])
    idx_shapes = {}
    for k in idx_keys:
        with safe_open(str(model_dir / wmap[k]), framework="pt", device="cpu") as f:
            sl = f.get_slice(k)
            idx_shapes[k] = (list(sl.get_shape()), str(sl.get_dtype()))
    print(f"[QSA INDEXER KEYS L3 ({len(idx_keys)})]\n" + json.dumps(idx_shapes, indent=2), flush=True)
    return {"n_mtp_keys": len(mtp_keys), "mtp_params_b": round(total_params / 1e9, 3), "mtp_bf16_gib": round(total_bytes / (1024**3), 3)}


@app.function(image=qwen4_image, gpu="L4", memory=65536, cpu=8.0, timeout=900, volumes={VOL_PATH: VOLUME})
def profile_l4_and_int8() -> dict[str, Any]:
    import math
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from quinarylut.kernels.ops import (
        v14_deltanet_step_trace,
        v14_gqa_q4_decode,
        v14_kv_hadamard_q4_write,
        v14_moe_routed_forward,
        v14_uva_embed_lookup,
    )
    from quinarylut.runtime.engine_27b_v12 import _apply_partial_rope
    from quinarylut.runtime.engine_qwen4_35b_v14 import V14EngineQwen4, _grouped_rmsnorm_1p, _rmsnorm_1p

    eng = V14EngineQwen4(MODEL_DIR, CKPT_DIR, max_seq_len=2048, use_q4_kv=True)

    # 1. Exact per-component CUDA-Event timing at B=1, B=5, B=8 (seq_pos=128)
    def profile_batch(B: int, n_iters: int = 12) -> dict[str, float]:
        eng.reset_cache()
        toks = torch.arange(100, 100 + B, dtype=torch.long, device=eng.device)
        pos = torch.arange(128, 128 + B, dtype=torch.long, device=eng.device)
        ple = torch.randn((B, eng.hidden_size), dtype=torch.bfloat16, device=eng.device)
        # Warmup
        for _ in range(3):
            _ = eng._forward_chunk_raw(toks, pos, ple)
        torch.cuda.synchronize()

        timers: dict[str, float] = defaultdict(float)

        def timed(name: str, fn):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = fn()
            ev1.record()
            return out, (name, ev0, ev1)

        all_evs: list[tuple[str, Any, Any]] = []
        for _ in range(n_iters):
            eng.reset_cache()
            h0, e = timed("embed", lambda: v14_uva_embed_lookup(toks, eng.embed_w))
            all_evs.append(e)
            h = h0.repeat(1, eng.hc_count)
            cos = eng.cos_table.index_select(0, pos)
            sin = eng.sin_table.index_select(0, pos)

            for ld in eng.layers:
                if ld["has_ple"]:
                    dp, e = timed("ple_gpu", lambda ld=ld, h=h: eng._ple_forward(h, ple, ld))
                    all_evs.append(e)
                    h = h + dp

                # Breakdown of attn _hc_step!
                hn, e = timed("hc_rmsnorm", lambda ld=ld, h=h: _grouped_rmsnorm_1p(h, ld["attn_hc_norm"], eng.hidden_size, eng.eps))
                all_evs.append(e)
                mix, e = timed("hc_down_bf16", lambda ld=ld, hn=hn: F.silu(ld["attn_hc_down"](hn) * 0.25))
                all_evs.append(e)
                mw, e = timed("hc_up_bf16", lambda ld=ld, mix=mix: torch.sigmoid(ld["attn_hc_up"](mix)).view(-1, eng.hc_count, eng.hidden_size))
                all_evs.append(e)
                x_attn, e = timed("hc_mix_inj", lambda ld=ld, mw=mw, hn=hn: (
                    (mw * hn.view(-1, eng.hc_count, eng.hidden_size)).mean(dim=-2),
                    2.0 * torch.sigmoid(F.linear(hn, ld["attn_hc_inject"]) * 0.25),
                ))
                all_evs.append(e)
                x_attn, inj_a = x_attn

                if ld["type"] == "linear_attention":
                    di = ld["dn_idx"]
                    qkvz, e = timed("dn_qkvz_q4", lambda ld=ld, x=x_attn: ld["qkvz"](x))
                    all_evs.append(e)
                    qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
                    ab, e = timed("dn_ab", lambda ld=ld, x=x_attn: F.linear(x, ld["w_ab"]))
                    all_evs.append(e)
                    core, e = timed("dn_core_cuda", lambda di=di, ld=ld, qkv=qkv, z=z, ab=ab: v14_deltanet_step_trace(
                        qkv, z, ab[:, :eng.dn_v_heads], ab[:, eng.dn_v_heads:],
                        eng.conv_states[di], ld["conv_w"], ld["A_log"], ld["dt_bias"],
                        eng.rec_states[di], ld["gnorm_w"],
                        num_k_heads=eng.dn_k_heads, num_v_heads=eng.dn_v_heads, eps=eng.eps, use_sigmoid_gate=True,
                    ))
                    all_evs.append(e)
                    y_attn, e = timed("dn_out_q4", lambda ld=ld, c=core: ld["out_proj"](c))
                    all_evs.append(e)
                else:
                    fi = ld["fa_idx"]
                    qkv, e = timed("qsa_qkv_bf16", lambda ld=ld, x=x_attn: ld["qkv"](x))
                    all_evs.append(e)
                    def _qsa_core(fi=fi, ld=ld, qkv=qkv):
                        q_gate = qkv[:, : eng.num_q_heads * eng.head_dim * 2].view(B, eng.num_q_heads, eng.head_dim * 2)
                        q_raw, gate = torch.chunk(q_gate, 2, dim=-1)
                        k_raw = qkv[:, eng.num_q_heads * eng.head_dim * 2 : eng.num_q_heads * eng.head_dim * 2 + eng.num_kv_heads * eng.head_dim].view(B, eng.num_kv_heads, eng.head_dim)
                        v_raw = qkv[:, eng.num_q_heads * eng.head_dim * 2 + eng.num_kv_heads * eng.head_dim :].view(B, eng.num_kv_heads, eng.head_dim)
                        q = _rmsnorm_1p(q_raw, ld["q_norm"], eng.eps)
                        k = _rmsnorm_1p(k_raw, ld["k_norm"], eng.eps)
                        q, k = _apply_partial_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
                        v14_kv_hadamard_q4_write(k, v_raw, pos, eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi])
                        return v14_gqa_q4_decode(q, gate.reshape(B, -1), eng.k_q4[fi], eng.k_sc[fi], eng.v_q4[fi], eng.v_sc[fi], pos, sm_scale=eng.sm_scale)
                    attn_out, e = timed("qsa_attn_q4kv", _qsa_core)
                    all_evs.append(e)
                    y_attn, e = timed("qsa_o_bf16", lambda ld=ld, a=attn_out: ld["o_proj"](a))
                    all_evs.append(e)

                h, e = timed("hc_resid_add", lambda h=h, y=y_attn, inj=inj_a: h + (y.unsqueeze(1) * inj.unsqueeze(2)).flatten(-2))
                all_evs.append(e)

                # Breakdown of mlp _hc_step!
                hn, e = timed("hc_rmsnorm", lambda ld=ld, h=h: _grouped_rmsnorm_1p(h, ld["mlp_hc_norm"], eng.hidden_size, eng.eps))
                all_evs.append(e)
                mix, e = timed("hc_down_bf16", lambda ld=ld, hn=hn: F.silu(ld["mlp_hc_down"](hn) * 0.25))
                all_evs.append(e)
                mw, e = timed("hc_up_bf16", lambda ld=ld, mix=mix: torch.sigmoid(ld["mlp_hc_up"](mix)).view(-1, eng.hc_count, eng.hidden_size))
                all_evs.append(e)
                x_mlp, e = timed("hc_mix_inj", lambda ld=ld, mw=mw, hn=hn: (
                    (mw * hn.view(-1, eng.hc_count, eng.hidden_size)).mean(dim=-2),
                    2.0 * torch.sigmoid(F.linear(hn, ld["mlp_hc_inject"]) * 0.25),
                ))
                all_evs.append(e)
                x_mlp, inj_m = x_mlp

                def _route(ld=ld, x=x_mlp):
                    r_probs = F.softmax(F.linear(x, ld["router_w"]), dim=-1, dtype=torch.float32)
                    tw, ti = torch.topk(r_probs, eng.top_k, dim=-1)
                    if eng.norm_topk_prob:
                        tw = tw / tw.sum(dim=-1, keepdim=True)
                    return ti, tw.to(torch.bfloat16).float()
                (topk_ids, topk_w), e = timed("moe_router", _route)
                all_evs.append(e)

                y_routed, e = timed("moe_routed_v14", lambda ld=ld, x=x_mlp, ti=topk_ids, tw=topk_w: v14_moe_routed_forward(
                    x, ti, tw,
                    ld["gu_pw"], ld["gu_off"], ld["gu_rates"], ld["gu_sc"], ld["gu_rsc"],
                    ld["dn_pw"], ld["dn_off"], ld["dn_rates"], ld["dn_sc"], ld["dn_rsc"],
                    eng.cb_u32, eng.cb_scale, col_perm=ld["col_perm"],
                ))
                all_evs.append(e)

                def _shared(ld=ld, x=x_mlp):
                    sh_gu = F.linear(x, ld["sh_gate_up"])
                    sh_g, sh_u = sh_gu.chunk(2, dim=-1)
                    y_sh = F.linear(F.silu(sh_g) * sh_u, ld["sh_down"])
                    return torch.sigmoid(F.linear(x, ld["sh_gate_s"])) * y_sh
                y_sh, e = timed("moe_shared_bf16", _shared)
                all_evs.append(e)
                y_mlp = y_routed + y_sh
                h, e = timed("hc_resid_add", lambda h=h, y=y_mlp, inj=inj_m: h + (y.unsqueeze(1) * inj.unsqueeze(2)).flatten(-2))
                all_evs.append(e)

            def _final_mix(h=h):
                hn_f = _grouped_rmsnorm_1p(h, eng.final_mixer["norm"], eng.hidden_size, eng.eps)
                mf = F.silu(F.linear(hn_f, eng.final_mixer["down"]) * 0.25)
                mw = torch.sigmoid(F.linear(mf, eng.final_mixer["up"])).view(B, eng.hc_count, eng.hidden_size)
                return (mw * hn_f.view(B, eng.hc_count, eng.hidden_size)).mean(dim=-2)
            h_f, e = timed("final_mixer", _final_mix)
            all_evs.append(e)
            lg, e = timed("lm_head_q4", lambda h_f=h_f: eng.lm_head(h_f))
            all_evs.append(e)
            _, e = timed("argmax", lambda lg=lg: lg.argmax(dim=-1))
            all_evs.append(e)

        torch.cuda.synchronize()
        for name, ev0, ev1 in all_evs:
            timers[name] += ev0.elapsed_time(ev1) / n_iters
        tot = sum(timers.values())
        print(f"\n=== L4 EXACT BREAKDOWN B={B} (sum={tot:.2f} ms -> {1000.0*B/tot:.1f} raw tok/s) ===", flush=True)
        for k, v in sorted(timers.items(), key=lambda kv: -kv[1]):
            print(f"  {k:20s}: {v:6.2f} ms  ({100.0*v/tot:5.1f}%)", flush=True)
        return {k: round(v, 3) for k, v in timers.items()}

    p1 = profile_batch(1)
    p5 = profile_batch(5)
    p8 = profile_batch(8)

    # Also measure live B=1 CPU PLE host overhead!
    t_ple0 = time.perf_counter()
    for i in range(200):
        _ = eng.cpu_ple.step_b1(100 + i)
    ple_cpu_us = (time.perf_counter() - t_ple0) * 1e6 / 200.0
    print(f"\n[CPU PLE] step_b1 avg = {ple_cpu_us:.1f} us/tok", flush=True)

    # 2. Quick 8x512 WikiText-2 TEST PPL check: Baseline vs W8A16 per-row INT8 on HC + QSA + Shared!
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    toks_all = eng.tokenizer.encode("\n\n".join([x for x in ds["text"] if x.strip()]), add_special_tokens=False)
    chunks = [toks_all[i * 512 : (i + 1) * 512] for i in range(8)]

    def eval_ppl_8() -> float:
        nll, cnt = 0.0, 0
        for ch in chunks:
            lg = eng.eval_logits_sequence(ch, chunk_size=12)
            tgt = torch.tensor(ch[1:], dtype=torch.long, device=eng.device)
            nll += float(F.cross_entropy(lg[:-1], tgt, reduction="sum").item())
            cnt += len(ch) - 1
        return math.exp(nll / cnt)

    ppl_base = eval_ppl_8()
    print(f"\n[INT8 ABLATION 8x512] Baseline BF16 HC+QSA+Shared PPL = {ppl_base:.4f}", flush=True)

    # Simulate exact W8A16 per-row symmetric INT8 on ALL HC (down/up), QSA (qkv/o_proj), Shared (sh_gate_up/sh_down)!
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
        "b1": p1, "b5": p5, "b8": p8,
        "ple_cpu_us": round(ple_cpu_us, 1),
        "ppl_base_8x512": round(ppl_base, 4),
        "ppl_w8_8x512": round(ppl_i8, 4),
        "delta_w8": round(ppl_i8 - ppl_base, 4),
        "sqnr_db": avg_sq,
    }


@app.local_entrypoint()
def main(mode: str = "both") -> None:
    if mode in ("cpu", "both"):
        print("\n--- CPU MTP INSPECT ---")
        print(json.dumps(inspect_mtp_cpu.remote(), indent=2))
    if mode in ("l4", "both"):
        print("\n--- L4 PROFILE & W8 ABLATION ---")
        print(json.dumps(profile_l4_and_int8.remote(), indent=2))
