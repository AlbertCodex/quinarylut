"""30-second (~$0.008) L4 Diagnostic for QuinaryLUT v14.5:
1. Per-position MTP acceptance rate j=0..5: BF16 MTP vs Q4 MTP, full 248K head vs 32K shortlist, pos0 vs pos1, h4 vs hfin!
2. Check rb_fb_counter max value on Qwen4 30L DeltaNet (root cause of rare exact=False!).
3. Exact sub-millisecond timing of MTP-chain graph, CPU PLE, Verify graph, Rollback, and MTP-KV-sync!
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

app = modal.App("quinarylut-diag-v145-mtp")
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v14_kl"


@app.function(image=qwen4_image, gpu="L4", memory=65536, cpu=8.0, timeout=600, volumes={VOL_PATH: VOLUME})
def diag_mtp() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from quinarylut.runtime.engine_27b_v12 import _apply_partial_rope
    from quinarylut.runtime.engine_qwen4_35b_v14 import _grouped_rmsnorm_1p, _rmsnorm_1p
    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4
    from quinarylut.pipeline.eval_qwen4_35b_v145 import _fmt_chat

    eng = V145EngineQwen4(MODEL_DIR, CKPT_DIR, max_seq_len=2048, use_q4_kv=True, load_native_mtp=True, mtp_shortlist_k=32768, max_rb_fb_slots=512)
    tok = eng.tokenizer
    dev = eng.device

    prompt = _fmt_chat(
        tok,
        "Refactor this Python LRU Cache class to be thread-safe with `threading.RLock`, "
        "add type annotations, a `peek(key)` method, and a `stats()` method:\n\n"
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
        "    def __init__(self, capacity: int): self.capacity = capacity; self.cache = OrderedDict()\n"
        "    def get(self, key):\n        if key not in self.cache: return -1\n"
        "        self.cache.move_to_end(key); return self.cache[key]\n"
        "```\nOutput ONLY the refactored code.",
        "```python\n",
    )

    # 1. Generate 80 tokens with B=1, recording exact target h4 & target tokens at every step!
    eng.capture_graph_b1()
    h4_0, t0 = eng.prefill(prompt, update_mtp_kv=True)
    b1_toks = [t0]
    b1_h4s = [h4_0.clone()]
    for _ in range(79):
        nxt = eng.step_b1_graphed(b1_toks[-1], eng.cur_pos)
        b1_toks.append(nxt)
        b1_h4s.append(eng.last_h4.clone())

    # Check how many generated tokens are in 32K shortlist!
    in_short = sum(1 for tid in b1_toks if int(eng.inv_vocab_perm[tid].item()) < 32768)
    print(f"[SHORTLIST COVERAGE] {in_short}/{len(b1_toks)} ({100.0*in_short/len(b1_toks):.1f}%) coding tokens in 32K shortlist!", flush=True)

    # 2. Measure per-step j=0..5 exact match rate of our Q4/W8 MTP!
    def measure_mtp_chain(use_shortlist: bool, pos_shift: int, reuse_hfin: bool = False) -> list[float]:
        # Re-prefill MTP KV cleanly
        eng.prefill(prompt, update_mtp_kv=True)
        # Test at 30 positions across the generated sequence!
        hits = [0] * 6
        cnt = 0
        base_pos = len(prompt)
        for step_i in range(0, 60, 2):
            cur_pos = base_pos + step_i
            # Sync MTP KV for previous steps
            if step_i > 0:
                for p_s in range(step_i - 2, step_i):
                    t_g = torch.tensor([b1_toks[p_s]], dtype=torch.long, device=dev)
                    p_g = torch.tensor([base_pos + p_s - 1 + pos_shift], dtype=torch.long, device=dev)
                    eng._mtp_forward_step(b1_h4s[p_s], t_g, p_g, kv_only=True)
            # Run 6-step autoregressive MTP draft chain
            hc = b1_h4s[step_i]
            tc = torch.tensor([b1_toks[step_i]], dtype=torch.long, device=dev)
            chain_ok = True
            for j in range(6):
                p_g = torch.tensor([cur_pos - 1 + pos_shift + j], dtype=torch.long, device=dev)
                # Temporarily toggle shortlist
                old_sl = eng.mtp_shortlist_k
                if not use_shortlist:
                    eng.mtp_shortlist_k = 0
                hc_new, tc_new = eng._mtp_forward_step(hc, tc, p_g, kv_only=False)
                eng.mtp_shortlist_k = old_sl
                pred_id = int(tc_new.item())
                if reuse_hfin:
                    # Try passing repeated final-mixed hidden instead of raw 4-stream hc_new
                    m = eng.mtp
                    from quinarylut.kernels.ops import v145_grouped_rmsnorm, v145_hc_up_mix_w8, v145_w8a16_gemv
                    hn_f = v145_grouped_rmsnorm(hc_new, m["fin_norm"], eng.hidden_size, eng.eps)
                    mf = F.silu(v145_w8a16_gemv(hn_f, m["fin_dn_i8"], m["fin_dn_sc"]) * 0.25)
                    hf = v145_hc_up_mix_w8(mf, hn_f, m["fin_up_i8"], m["fin_up_sc"])
                    hc = hf.repeat(1, 4)
                else:
                    hc = hc_new
                tc = tc_new
                if chain_ok and pred_id == b1_toks[step_i + 1 + j]:
                    hits[j] += 1
                else:
                    chain_ok = False
            cnt += 1
        rates = [round(100.0 * h / cnt, 1) for h in hits]
        exp_acc = round(1.0 + sum(h / cnt for h in hits), 2)
        print(f"  [MTP CHAIN sl={use_shortlist} pos_shift={pos_shift} hfin={reuse_hfin}] prefix_acc j=0..5: {rates} | expected_avg_acc={exp_acc}", flush=True)
        return rates

    r_q4_sl0 = measure_mtp_chain(use_shortlist=True, pos_shift=0)
    r_q4_full0 = measure_mtp_chain(use_shortlist=False, pos_shift=0)
    r_q4_pos1 = measure_mtp_chain(use_shortlist=False, pos_shift=1)
    r_q4_hfin = measure_mtp_chain(use_shortlist=False, pos_shift=0, reuse_hfin=True)

    # 3. Check exact BF16 MTP on j=0..5 (is Q4 hurting j>=1, or is Qwen4 MTP naturally 2-step?)
    idx_data = json.loads((Path(MODEL_DIR) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_data["weight_map"]
    mtp_keys = sorted([k for k in wmap if k.startswith("mtp.")])
    by_sh = defaultdict(list)
    for k in mtp_keys:
        by_sh[wmap[k]].append(k)
    msd = {}
    for sh, ks in by_sh.items():
        with safe_open(str(Path(MODEL_DIR) / sh), framework="pt", device="cpu") as f:
            for k in ks:
                msd[k] = f.get_tensor(k).to(dev)
    # Test BF16 MTP single-pass at step_i=20 for j=0..4 with exact target KV prefix
    k_bf = torch.zeros((2, 2048, 256), dtype=torch.bfloat16, device=dev)
    v_bf = torch.zeros((2, 2048, 256), dtype=torch.bfloat16, device=dev)
    def bf16_mtp_step(h4_in: torch.Tensor, tid: int, pos_i: int) -> tuple[torch.Tensor, int]:
        t_g = torch.tensor([tid], dtype=torch.long, device=dev)
        p_g = torch.tensor([pos_i], dtype=torch.long, device=dev)
        en = _rmsnorm_1p(eng._embed(t_g), 1.0 + msd["mtp.pre_fc_norm_embedding.weight"].float(), eng.eps)
        hn4 = _grouped_rmsnorm_1p(h4_in, 1.0 + msd["mtp.pre_fc_norm_hidden.weight"].float(), 2048, eng.eps).view(1, 4, 2048)
        h = (F.linear(hn4, msd["mtp.fc_hidden.weight"]) + F.linear(en, msd["mtp.fc_embedding.weight"]).unsqueeze(1)).flatten(-2)
        hn = _grouped_rmsnorm_1p(h, 1.0 + msd["mtp.layers.0.attn_hyper_connection.hc_norm.weight"].float(), 2048, eng.eps)
        mix = F.silu(F.linear(hn, msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]) * 0.25)
        mw = torch.sigmoid(F.linear(mix, msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"])).view(1, 4, 2048)
        xa = (mw * hn.view(1, 4, 2048)).mean(dim=-2)
        ia = 2.0 * torch.sigmoid(F.linear(hn, msd["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"]) * 0.25)
        qg = F.linear(xa, msd["mtp.layers.0.self_attn.q_proj.weight"]).view(1, 16, 512)
        qr, gate = qg.chunk(2, dim=-1)
        kr = F.linear(xa, msd["mtp.layers.0.self_attn.k_proj.weight"]).view(1, 2, 256)
        vr = F.linear(xa, msd["mtp.layers.0.self_attn.v_proj.weight"]).view(1, 2, 256)
        q = _rmsnorm_1p(qr, 1.0 + msd["mtp.layers.0.self_attn.q_norm.weight"].float(), eng.eps)
        k = _rmsnorm_1p(kr, 1.0 + msd["mtp.layers.0.self_attn.k_norm.weight"].float(), eng.eps)
        q, k = _apply_partial_rope(q, k, eng.cos_table[pos_i:pos_i+1].unsqueeze(1), eng.sin_table[pos_i:pos_i+1].unsqueeze(1))
        k_bf[:, pos_i] = k[0]; v_bf[:, pos_i] = vr[0]
        qf = q.transpose(0, 1).unsqueeze(0)
        kf = k_bf[:, :pos_i+1].repeat_interleave(8, dim=0).unsqueeze(0)
        vf = v_bf[:, :pos_i+1].repeat_interleave(8, dim=0).unsqueeze(0)
        ao = F.scaled_dot_product_attention(qf, kf, vf)[0].transpose(0, 1).reshape(1, -1)
        ya = F.linear(ao * torch.sigmoid(gate.reshape(1, -1)), msd["mtp.layers.0.self_attn.o_proj.weight"])
        h = h + (ya.unsqueeze(1) * ia.unsqueeze(2)).flatten(-2)
        hn = _grouped_rmsnorm_1p(h, 1.0 + msd["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"].float(), 2048, eng.eps)
        mix = F.silu(F.linear(hn, msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"]) * 0.25)
        mw = torch.sigmoid(F.linear(mix, msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"])).view(1, 4, 2048)
        xm = (mw * hn.view(1, 4, 2048)).mean(dim=-2)
        im = 2.0 * torch.sigmoid(F.linear(hn, msd["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"]) * 0.25)
        rp = F.softmax(F.linear(xm, msd["mtp.layers.0.mlp.gate.weight"]), dim=-1, dtype=torch.float32)
        tw, ti = torch.topk(rp, 8, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
        yr = torch.zeros_like(xm)
        for ki in range(8):
            eid = int(ti[0, ki].item())
            guo = F.linear(xm, msd["mtp.layers.0.mlp.experts.gate_up_proj"][eid])
            go, uo = guo.chunk(2, dim=-1)
            yr += tw[0, ki] * F.linear(F.silu(go) * uo, msd["mtp.layers.0.mlp.experts.down_proj"][eid])
        sg = F.linear(xm, msd["mtp.layers.0.mlp.shared_expert.gate_proj.weight"])
        su = F.linear(xm, msd["mtp.layers.0.mlp.shared_expert.up_proj.weight"])
        ysh = torch.sigmoid(F.linear(xm, msd["mtp.layers.0.mlp.shared_expert_gate.weight"])) * F.linear(F.silu(sg) * su, msd["mtp.layers.0.mlp.shared_expert.down_proj.weight"])
        h = h + ((yr + ysh).unsqueeze(1) * im.unsqueeze(2)).flatten(-2)
        hnf = _grouped_rmsnorm_1p(h, 1.0 + msd["mtp.hyper_connection_mixer.hc_norm.weight"].float(), 2048, eng.eps)
        mf = F.silu(F.linear(hnf, msd["mtp.hyper_connection_mixer.input_mix_weight_down.weight"]) * 0.25)
        mw = torch.sigmoid(F.linear(mf, msd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])).view(1, 4, 2048)
        hfin = (mw * hnf.view(1, 4, 2048)).mean(dim=-2)
        pred = int(eng._lm_head_argmax(hfin, shortlist=False).item())
        return h, pred

    # Prefill BF16 MTP KV with exact target h4 for prompt + first 10 gen tokens, then test j=0..5 at 15 steps
    eng.reset_cache()
    ple_p = eng.cpu_ple.step_seq(prompt).to(dev)
    h4_p = []
    for s0 in range(0, len(prompt), 12):
        s1 = min(len(prompt), s0 + 12)
        h4_p.append(eng._forward_chunk_h4(torch.tensor(prompt[s0:s1], device=dev), torch.arange(s0, s1, device=dev), ple_p[s0:s1]))
    h4_p_all = torch.cat(h4_p, dim=0)
    for i in range(len(prompt) - 1):
        bf16_mtp_step(h4_p_all[i : i + 1], prompt[i + 1], i)
    hits_bf = [0] * 6
    n_bf = 0
    base_pos = len(prompt)
    for si in range(0, 30, 2):
        if si > 0:
            for ps in range(si - 2, si):
                bf16_mtp_step(b1_h4s[ps], b1_toks[ps], base_pos + ps - 1)
        hc = b1_h4s[si]
        tid = b1_toks[si]
        ok = True
        for j in range(6):
            hc, pred = bf16_mtp_step(hc, tid, base_pos + si - 1 + j)
            tid = pred
            if ok and pred == b1_toks[si + 1 + j]:
                hits_bf[j] += 1
            else:
                ok = False
        n_bf += 1
    rates_bf = [round(100.0 * h / n_bf, 1) for h in hits_bf]
    print(f"  [BF16 EXACT MTP CHAIN] prefix_acc j=0..5: {rates_bf} | expected_avg_acc={1.0 + sum(h/n_bf for h in hits_bf):.2f}", flush=True)
    del msd

    # 4. Check rb_fb_counter & exact graphed timing breakdown for B=4, B=5, B=6!
    eng.capture_mtp_graphs(3)
    eng.capture_mtp_graphs(4)
    eng.prefill(prompt, update_mtp_kv=True)
    max_fb = 0
    for dk in (3, 4):
        B = dk + 1
        mg, vg = eng._g_mtp_chain[dk], eng._g_verify[B]
        mg["h4_in"].copy_(eng.last_h4); mg["tok_in"].fill_(b1_toks[0])
        mg["mtp_pos"].copy_(torch.arange(len(prompt) - 1, len(prompt) - 1 + dk, device=dev))
        e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        torch.cuda.synchronize()
        e0.record(); mg["graph"].replay(); e1.record()
        dl = mg["draft_toks"].tolist()
        t_c0 = time.perf_counter()
        pb = eng.cpu_ple.step_batch_pinned(dl)
        t_ple_ms = (time.perf_counter() - t_c0) * 1000.0
        vg["tok_in"].copy_(mg["draft_toks"])
        vg["ple_in"].copy_(pb, non_blocking=True)
        vg["pos_in"].copy_(torch.arange(len(prompt), len(prompt) + B, device=dev))
        e2.record(); vg["graph"].replay(); e3.record()
        torch.cuda.synchronize()
        fb_val = int(eng.rb_fb_counter.item())
        max_fb = max(max_fb, fb_val)
        print(
            f"[GRAPHED TIMING dk={dk} B={B}] mtp_chain={e0.elapsed_time(e1):.2f} ms | "
            f"cpu_ple={t_ple_ms:.3f} ms | verify_40L={e2.elapsed_time(e3):.2f} ms | rb_fb_used={fb_val}/512",
            flush=True,
        )

    return {
        "shortlist_cov": f"{in_short}/{len(b1_toks)}",
        "q4_sl0": r_q4_sl0, "q4_full0": r_q4_full0, "q4_pos1": r_q4_pos1, "q4_hfin": r_q4_hfin,
        "bf16_mtp": rates_bf, "max_rb_fb_used": max_fb,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(diag_mtp.remote(), indent=2))
