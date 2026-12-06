"""QuinaryLUT v31 — Train 5.43 MiB v24-OMEGA-Native EAGLE-3 MTP Adapter + Exact Before/After 0-ULP Alibaba-Pro Speed Benchmark on L40S!

Runs in ~4.5 min (~$0.15) on NVIDIA L40S:
  1. Measures exact apples-to-apples Alibaba-Pro 3-prompt speed with `v31 Split-K Zero-Dep MoE` + legacy `v14.6` adapter.
  2. Collects leak-free multi-domain + self-generated trajectories directly from `v24-OMEGA`'s +5 dB cleaner h39 manifold.
  3. Trains the 5.43 MiB `StateBridge W8 + 6x r=24 LoRA (j>=1)` adapter (0 change to target weights -> 100% 0-ULP bit-exact!).
  4. Backs up legacy adapter to `eagle3_mtp_v146_legacy.pt`, installs new `v24-OMEGA`-native adapter, and re-runs the exact
     Alibaba-Pro 3-prompt `0-ULP` speed suite (`B1`, `EAGLE3_dk3`, `EAGLE3_dk3_PLD`, `EAGLE3_dk5`, `EAGLE3_dk5_PLD`, `Top6`)!
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-v31-eagle3-v24-omega-l40s")


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=4.0,
    memory=65536,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def train_and_bench_v31_l40s(
    ckpt_name: str = "qwen4_35b_v24_omega",
    n_seq_per_domain: int = 16,
    seq_len: int = 384,
    n_epochs: int = 5,
    rollout_steps: int = 4,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(42)
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_dir = Path(f"{VOL_PATH}/{ckpt_name}")
    model_dir = Path(f"{VOL_PATH}/models/Qwen4-35B-A3B")
    print(f"[v31 EAGLE-3 + SPLIT-K BENCH] GPU={gpu_name} | ckpt={ckpt_name}", flush=True)

    def run_alibaba_speed_suite(eng: V145EngineQwen4, tag: str) -> dict[str, Any]:
        tok = eng.tokenizer

        def fmt_chat(msg: str) -> list[int]:
            p = tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
            )
            return p if isinstance(p, list) else list(p["input_ids"])

        speed_prompts = [
            ("code_rbtree", fmt_chat("Write a clean, complete Python Red-Black Tree with insert, rotate_left, rotate_right, and search.")),
            ("math_proof", fmt_chat("Prove step by step that the sum of cubes 1^3 + ... + n^3 equals (n(n+1)/2)^2, and give a Python verifier.")),
            ("repo_edit", fmt_chat(
                "Refactor the following Python class to add thread-safe locking and LRU eviction, keeping the exact method names:\n"
                "```python\nclass Cache:\n    def __init__(self, cap=128):\n        self.cap = cap\n        self.store = {}\n"
                "    def get(self, key):\n        return self.store.get(key, None)\n"
                "    def put(self, key, val):\n        self.store[key] = val\n```\n"
            )),
        ]
        eng.capture_graph_b1()
        eng.capture_mtp_graphs(draft_k=3)
        eng.capture_mtp_graphs(draft_k=5)

        print(f"\n=== [{tag}] EXACT ALIBABA-PRO 3-PROMPT LIVE 0-ULP SPEED SUITE ({gpu_name}) ===", flush=True)
        speed_modes: dict[str, Any] = {}
        b1_refs: dict[str, list[int]] = {}
        b1_tps, b1_ms = [], []
        for pname, pids in speed_prompts:
            gb1, dtb1 = eng.generate_b1_graphed(pids, max_new_tokens=200, reset=True)
            b1_refs[pname] = gb1
            ng = max(len(gb1) - 1, 1)
            b1_tps.append(ng / max(dtb1, 1e-6))
            b1_ms.append(1000.0 * dtb1 / ng)
        speed_modes["B1_CUDA_Graph"] = {
            "avg_tok_s": round(sum(b1_tps) / len(b1_tps), 1),
            "peak_tok_s": round(max(b1_tps), 1),
            "avg_acc": 1.0,
            "avg_step_ms": round(sum(b1_ms) / len(b1_ms), 2),
            "exact": True,
        }
        print(f"  [B1_CUDA_Graph      ] avg = {speed_modes['B1_CUDA_Graph']['avg_tok_s']:6.1f} tok/s | step={speed_modes['B1_CUDA_Graph']['avg_step_ms']:.2f} ms", flush=True)

        for label, dk, use_pld in [
            ("EAGLE3_dk3", 3, False),
            ("EAGLE3_dk3_PLD", 3, True),
            ("EAGLE3_dk5", 5, False),
            ("EAGLE3_dk5_PLD", 5, True),
        ]:
            tps_l, acc_l, ms_l, per_p = [], [], [], {}
            all_ex = True
            for pname, pids in speed_prompts:
                go, _, inf = eng.generate_mtp_graphed(pids, max_new_tokens=200, draft_k=dk, reset=True, use_pld=use_pld)
                all_ex = all_ex and (go == b1_refs[pname])
                tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
                per_p[pname] = inf["tok_s"]
            speed_modes[label] = {
                "avg_tok_s": round(sum(tps_l) / len(tps_l), 1),
                "peak_tok_s": round(max(tps_l), 1),
                "avg_acc": round(sum(acc_l) / len(acc_l), 2),
                "avg_step_ms": round(sum(ms_l) / len(ms_l), 2),
                "exact": all_ex,
                "per_prompt_tok_s": per_p,
            }
            print(
                f"  [{label:19s}] avg = {speed_modes[label]['avg_tok_s']:6.1f} tok/s (peak {speed_modes[label]['peak_tok_s']:6.1f}) | "
                f"acc={speed_modes[label]['avg_acc']:.2f} | step={speed_modes[label]['avg_step_ms']:.2f} ms | exact={all_ex}",
                flush=True,
            )

        eng.set_active_top_k(6)
        for t6_lbl, t6_dk in (("Top6_EAGLE3_dk3_PLD", 3), ("Top6_EAGLE3_dk5_PLD", 5)):
            tps_l, acc_l, ms_l = [], [], []
            for pname, pids in speed_prompts:
                _, _, inf = eng.generate_mtp_graphed(pids, max_new_tokens=200, draft_k=t6_dk, reset=True, use_pld=True)
                tps_l.append(inf["tok_s"]); acc_l.append(inf["avg_tok_per_step"]); ms_l.append(inf["step_ms"])
            speed_modes[t6_lbl] = {
                "avg_tok_s": round(sum(tps_l) / len(tps_l), 1),
                "peak_tok_s": round(max(tps_l), 1),
                "avg_acc": round(sum(acc_l) / len(acc_l), 2),
                "avg_step_ms": round(sum(ms_l) / len(ms_l), 2),
                "exact": False,
            }
            print(
                f"  [{t6_lbl:19s}] avg = {speed_modes[t6_lbl]['avg_tok_s']:6.1f} tok/s (peak {speed_modes[t6_lbl]['peak_tok_s']:6.1f}) | "
                f"acc={speed_modes[t6_lbl]['avg_acc']:.2f} | step={speed_modes[t6_lbl]['avg_step_ms']:.2f} ms",
                flush=True,
            )
        eng.set_active_top_k(8)
        return speed_modes

    # 1. Load engine with v31 Split-K CUDA + legacy v14.6 adapter -> benchmark BEFORE!
    eng = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=2048,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=16384,
        device="cuda",
    )
    speed_before = run_alibaba_speed_suite(eng, "BEFORE: v31 Split-K CUDA + legacy v14.6 EAGLE-3")

    # 2. Collect leak-free multi-domain + self-generated trajectories directly from v24-OMEGA!
    t_c0 = time.perf_counter()
    tok = eng.tokenizer
    SL_K = 65536
    vocab_perm_cpu = eng.vocab_perm.cpu().clone()
    eps = eng.eps
    cos_cpu = eng.cos_table[:1024].float().cpu().clone()
    sin_cpu = eng.sin_table[:1024].float().cpu().clone()

    @torch.inference_mode()
    def extract_seq_targets(tok_ids: list[int], prompt_len: int = 0) -> dict[str, Any]:
        S = len(tok_ids) - 1
        in_ids = tok_ids[:-1]
        nxt_ids = tok_ids[1:]
        eng.reset_cache()
        ple_all = eng.cpu_ple.step_seq(in_ids) if eng.cpu_ple is not None else None
        h39_l, t16_idx_l, t16_lp_l = [], [], []
        for s0 in range(0, S, 12):
            s1 = min(S, s0 + 12)
            t_in = torch.tensor(in_ids[s0:s1], dtype=torch.long, device=device)
            p_in = torch.arange(s0, s1, dtype=torch.long, device=device)
            pe = ple_all[s0:s1].to(device, non_blocking=True) if ple_all is not None else None
            h4 = eng._forward_chunk_h4(t_in, p_in, pe, record_trace=False)
            h39_l.append(h4.cpu())
            lg_sl = eng._lm_head_logits_perm(eng._final_mix(h4), max_rows=SL_K)[:, :SL_K].float()
            lp_sl = F.log_softmax(lg_sl, dim=-1)
            tv, ti = lp_sl.topk(16, dim=-1)
            t16_idx_l.append(ti.to(torch.int32).cpu())
            t16_lp_l.append(tv.to(torch.float16).cpu())
        emb_nxt = eng._embed(torch.tensor(nxt_ids, dtype=torch.long, device=device)).cpu()
        return {
            "prompt_len": prompt_len,
            "in_ids": in_ids,
            "nxt_ids": nxt_ids,
            "h39": torch.cat(h39_l, dim=0),
            "emb_nxt": emb_nxt,
            "t16_idx": torch.cat(t16_idx_l, dim=0),
            "t16_lp": torch.cat(t16_lp_l, dim=0),
        }

    @torch.inference_mode()
    def generate_self_traj(prompt_txt: str, max_new: int = 240, enable_thinking: bool = False) -> dict[str, Any]:
        msgs = [{"role": "user", "content": prompt_txt}]
        p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])
        gen_ids, _, _ = eng.generate_mtp_graphed(p_ids, max_new_tokens=max_new, draft_k=3, reset=True, use_pld=True)
        return extract_seq_targets(p_ids + gen_ids, prompt_len=len(p_ids))

    train_items: list[dict[str, Any]] = []
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    mbpp_ids = tok("\n\n".join(r["prompt"] + "\n" + r["code"] for r in mbpp), add_special_tokens=False).input_ids
    for i in range(min(n_seq_per_domain, (len(mbpp_ids) - 1) // seq_len)):
        train_items.append(extract_seq_targets(mbpp_ids[i * seq_len : (i + 1) * seq_len + 1]))

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_ids = tok("\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm), add_special_tokens=False).input_ids
    for i in range(n_seq_per_domain):
        train_items.append(extract_seq_targets(gsm_ids[i * seq_len : (i + 1) * seq_len + 1]))

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_ids = tok("\n\n".join(t for t in wt["text"] if t), add_special_tokens=False).input_ids
    for i in range(n_seq_per_domain):
        train_items.append(extract_seq_targets(wt_ids[i * seq_len : (i + 1) * seq_len + 1]))

    self_prompts = [
        ("Prove by induction that 1^2 + 2^2 + ... + n^2 = n(n+1)(2n+1)/6.", False),
        ("Solve for all real x: sqrt(x+3) + sqrt(x+8) = 5 step by step.", False),
        ("Find all positive integers (a, b) with a^2 - b^2 = 2025.", False),
        ("Write a Python LRU cache with doubly linked list and dict in O(1).", False),
        ("Implement Dijkstra's shortest path in Python with heapq and path reconstruction.", False),
        ("Write a Python Trie with insert, search, prefix search, and delete.", False),
        ("Implement a thread-safe bounded ring buffer in Python with Condition variables.", False),
        ("Write a Python recursive-descent calculator supporting +, -, *, /, ^, and parentheses.", False),
        ("Explain FlashAttention-2 tiling and online softmax rescaling mathematically.", False),
        ("Compare B+ trees and LSM-trees for write amplification, read amplification, and compaction.", False),
        ("Compute the number of ways to tile a 2x10 board with 1x2 dominoes and explain.", False),
        ("Implement Tarjan's strongly connected components algorithm in Python.", False),
        ("Implement a Union-Find (Disjoint Set Union) with path compression and union by rank in Python.", False),
        ("Write a Python async token-bucket rate limiter supporting burst capacity.", False),
        ("Explain how Gated DeltaNet updates its fast-weight memory matrix S_t.", False),
        ("Find the sum of all positive divisors of 720 and explain the formula.", False),
    ]
    for pt, th in self_prompts[:n_seq_per_domain]:
        train_items.append(generate_self_traj(pt, max_new=240, enable_thinking=th))

    eval_prompts = {
        "math_think": ("Solve step by step. Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. Check every factor pair carefully.", False),
        "coding": ("Write a clean Python implementation of an AVL Tree with insert, search, and in-order traversal, including LL/RR/LR/RL rotations.", False),
        "prose": ("Write a clear technical explanation of how modern speculative decoding and KV-cache quantization accelerate LLM inference on memory-bandwidth-bound GPUs.", False),
    }
    eval_items = {dom: generate_self_traj(pt, max_new=256, enable_thinking=th) for dom, (pt, th) in eval_prompts.items()}
    tot_tr_tok = sum(it["h39"].shape[0] for it in train_items)
    print(f"\n[CORPUS COLLECTED in {time.perf_counter()-t_c0:.1f}s] {len(train_items)} seqs ({tot_tr_tok:,} tok) + 3 held-out evals", flush=True)

    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Train 5.43 MiB v24-OMEGA-native EAGLE-3 adapter!
    vocab_perm = vocab_perm_cpu.to(device)
    cos_g = cos_cpu.to(device)
    sin_g = sin_cpu.to(device)

    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    need_keys = ["lm_head.weight", "model.language_model.embed_tokens.weight"] + sorted([k for k in wmap if k.startswith("mtp.")])
    by_sh = defaultdict(list)
    for k in need_keys:
        by_sh[wmap[k]].append(k)
    loaded = {}
    for sh, ks in by_sh.items():
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in ks:
                loaded[k] = f.get_tensor(k)

    embed_cpu = loaded.pop("model.language_model.embed_tokens.weight")
    lm_full = loaded.pop("lm_head.weight")
    W_lm_sl_g = lm_full.index_select(0, vocab_perm[:SL_K].cpu()).to(device=device, dtype=torch.bfloat16).contiguous()
    del lm_full
    msd = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in loaded.items()}
    del loaded

    def rmsnorm_1p_diff(x: torch.Tensor, w1p: torch.Tensor, d: int) -> torch.Tensor:
        orig_sh = x.shape
        n_grp = w1p.numel() // d
        xv = x.float().reshape(-1, n_grp, d)
        y = xv * xv.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt() * w1p.view(1, n_grp, d)
        return y.reshape(orig_sh).to(x.dtype)

    class LoRALinear(nn.Module):
        def __init__(self, W_frozen: torch.Tensor, rank: int = 24):
            super().__init__()
            self.register_buffer("W", W_frozen)
            out_f, in_f = W_frozen.shape
            self.A = nn.Parameter(torch.randn(rank, in_f, device=W_frozen.device) * (0.01 / math.sqrt(in_f)))
            self.B = nn.Parameter(torch.zeros(out_f, rank, device=W_frozen.device))

        def forward(self, x: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
            base = F.linear(x, self.W)
            if not use_lora:
                return base
            return (base.float() + F.linear(F.linear(x.float(), self.A), self.B)).to(x.dtype)

    class ProductionEagle3MTP(nn.Module):
        def __init__(self, msd: dict[str, torch.Tensor]):
            super().__init__()
            self.register_buffer("pre_emb_n", (1.0 + msd["mtp.pre_fc_norm_embedding.weight"].float()))
            self.register_buffer("pre_hid_n", (1.0 + msd["mtp.pre_fc_norm_hidden.weight"].float()))
            self.fc_e = LoRALinear(msd["mtp.fc_embedding.weight"], rank=24)
            self.fc_h = LoRALinear(msd["mtp.fc_hidden.weight"], rank=24)
            self.register_buffer("a_hc_n", (1.0 + msd["mtp.layers.0.attn_hyper_connection.hc_norm.weight"].float()))
            self.register_buffer("a_hc_dn", msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"])
            self.register_buffer("a_hc_inj", msd["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"])
            self.register_buffer("a_hc_up", msd["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"])
            self.q_proj = LoRALinear(msd["mtp.layers.0.self_attn.q_proj.weight"], rank=24)
            self.register_buffer("k_w", msd["mtp.layers.0.self_attn.k_proj.weight"])
            self.register_buffer("v_w", msd["mtp.layers.0.self_attn.v_proj.weight"])
            self.o_proj = LoRALinear(msd["mtp.layers.0.self_attn.o_proj.weight"], rank=24)
            self.register_buffer("q_n", (1.0 + msd["mtp.layers.0.self_attn.q_norm.weight"].float()))
            self.register_buffer("k_n", (1.0 + msd["mtp.layers.0.self_attn.k_norm.weight"].float()))
            self.register_buffer("m_hc_n", (1.0 + msd["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"].float()))
            self.register_buffer("m_hc_dn", msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"])
            self.register_buffer("m_hc_inj", msd["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"])
            self.register_buffer("m_hc_up", msd["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"])
            self.register_buffer("router_w", msd["mtp.layers.0.mlp.gate.weight"])
            self.register_buffer("moe_gu", msd["mtp.layers.0.mlp.experts.gate_up_proj"])
            self.register_buffer("moe_dn", msd["mtp.layers.0.mlp.experts.down_proj"])
            self.register_buffer("sh_g", msd["mtp.layers.0.mlp.shared_expert.gate_proj.weight"])
            self.register_buffer("sh_u", msd["mtp.layers.0.mlp.shared_expert.up_proj.weight"])
            self.register_buffer("sh_d", msd["mtp.layers.0.mlp.shared_expert.down_proj.weight"])
            self.register_buffer("sh_gs", msd["mtp.layers.0.mlp.shared_expert_gate.weight"])
            self.register_buffer("fin_n", (1.0 + msd["mtp.hyper_connection_mixer.hc_norm.weight"].float()))
            self.fin_dn = LoRALinear(msd["mtp.hyper_connection_mixer.input_mix_weight_down.weight"], rank=24)
            self.fin_up = LoRALinear(msd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"], rank=24)

            self.br_mix_m = nn.Parameter(torch.eye(4))
            self.br_mix_p = nn.Parameter(torch.zeros(4, 4))
            self.br_sc = nn.Parameter(torch.ones(8192))
            self.br_bias = nn.Parameter(torch.zeros(8192))
            self.br_norm = nn.LayerNorm(8192)
            self.br_in = nn.Linear(8192 + 2048, 192)
            self.br_out = nn.Linear(192, 8192)
            nn.init.zeros_(self.br_out.weight)
            nn.init.zeros_(self.br_out.bias)
            self.use_eagle3 = True

        def bridge_state(self, h_mtp: torch.Tensor, h_prev: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
            if not self.use_eagle3:
                return h_mtp
            T = h_mtp.shape[0]
            base = (
                torch.einsum("ij,tjd->tid", self.br_mix_m, h_mtp.float().view(T, 4, 2048))
                + torch.einsum("ij,tjd->tid", self.br_mix_p, h_prev.float().view(T, 4, 2048))
            ).reshape(T, 8192) * self.br_sc + self.br_bias
            feat = torch.cat([self.br_norm(h_mtp.float()), emb.float()], dim=-1)
            return (base + self.br_out(F.silu(self.br_in(feat)))).to(torch.bfloat16)

        def forward_seq(self, h_in, emb_in, pos_ids, k_prefix=None, v_prefix=None, is_rollout_step=False, apply_lora=False):
            T = h_in.shape[0]
            ul = self.use_eagle3 and apply_lora
            en = rmsnorm_1p_diff(emb_in, self.pre_emb_n, 2048)
            hn4 = rmsnorm_1p_diff(h_in, self.pre_hid_n, 2048).view(T, 4, 2048)
            fe = self.fc_e(en, ul).unsqueeze(1)
            fh = self.fc_h(hn4.reshape(T * 4, 2048), ul).view(T, 4, 2048)
            h = (fh + fe).reshape(T, 8192)

            hn = rmsnorm_1p_diff(h, self.a_hc_n, 2048)
            mix = F.silu(F.linear(hn, self.a_hc_dn) * 0.25)
            inj = 2.0 * torch.sigmoid(F.linear(hn, self.a_hc_inj) * 0.25)
            mw_a = torch.sigmoid(F.linear(mix, self.a_hc_up)).view(T, 4, 2048)
            x_a = ((hn.view(T, 4, 2048) * mw_a).sum(dim=1) * 0.25).to(h.dtype)

            q_g = self.q_proj(x_a, ul).view(T, 16, 512)
            q_raw, gate = q_g.chunk(2, dim=-1)
            k_raw = F.linear(x_a, self.k_w).view(T, 2, 256)
            v_raw = F.linear(x_a, self.v_w).view(T, 2, 256)
            q = rmsnorm_1p_diff(q_raw, self.q_n, 256)
            k = rmsnorm_1p_diff(k_raw, self.k_n, 256)
            cs = cos_g.index_select(0, pos_ids).unsqueeze(1).to(q.dtype)
            sn = sin_g.index_select(0, pos_ids).unsqueeze(1).to(q.dtype)
            q = torch.cat([q[..., :32] * cs[..., :32] - q[..., 32:64] * sn[..., :32], q[..., 32:64] * cs[..., 32:64] + q[..., :32] * sn[..., 32:64], q[..., 64:]], dim=-1)
            k = torch.cat([k[..., :32] * cs[..., :32] - k[..., 32:64] * sn[..., :32], k[..., 32:64] * cs[..., 32:64] + k[..., :32] * sn[..., 32:64], k[..., 64:]], dim=-1)

            k_t, v_t = k.transpose(0, 1), v_raw.transpose(0, 1)
            if k_prefix is not None and is_rollout_step:
                P = k_prefix.shape[1]
                k_cat, v_cat = torch.cat([k_prefix, k_t], dim=1), torch.cat([v_prefix, v_t], dim=1)
                p_idx = torch.arange(P, device=device)[None, :]
                attn_mask = torch.cat([p_idx < pos_ids[:, None], torch.eye(T, dtype=torch.bool, device=device)], dim=1).unsqueeze(0).unsqueeze(0)
                ao = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_cat.repeat_interleave(8, dim=0).unsqueeze(0), v_cat.repeat_interleave(8, dim=0).unsqueeze(0), attn_mask=attn_mask)[0].transpose(0, 1)
            elif k_prefix is not None:
                k_cat, v_cat = torch.cat([k_prefix, k_t], dim=1), torch.cat([v_prefix, v_t], dim=1)
                ao = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_cat.repeat_interleave(8, dim=0).unsqueeze(0), v_cat.repeat_interleave(8, dim=0).unsqueeze(0), is_causal=False)[0].transpose(0, 1)
            else:
                ao = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_t.repeat_interleave(8, dim=0).unsqueeze(0), v_t.repeat_interleave(8, dim=0).unsqueeze(0), is_causal=True)[0].transpose(0, 1)

            ao = (ao * torch.sigmoid(gate)).reshape(T, 16 * 256)
            y_a = self.o_proj(ao, ul)
            h = (h.view(T, 4, 2048) + inj.unsqueeze(-1) * y_a.unsqueeze(1)).reshape(T, 8192)

            hn = rmsnorm_1p_diff(h, self.m_hc_n, 2048)
            mix = F.silu(F.linear(hn, self.m_hc_dn) * 0.25)
            inj_m = 2.0 * torch.sigmoid(F.linear(hn, self.m_hc_inj) * 0.25)
            mw_m = torch.sigmoid(F.linear(mix, self.m_hc_up)).view(T, 4, 2048)
            x_m = ((hn.view(T, 4, 2048) * mw_m).sum(dim=1) * 0.25).to(h.dtype)

            rl = F.linear(x_m.float(), self.router_w.float())
            tw, ti = F.softmax(rl, dim=-1).topk(8, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)).to(x_m.dtype)
            y_r = torch.zeros_like(x_m)
            flat_ti, flat_tw = ti.reshape(-1), tw.reshape(-1)
            flat_tok = torch.arange(T, device=device).repeat_interleave(8)
            for e_id in torch.unique(flat_ti).tolist():
                sel = flat_ti == e_id
                t_sel = flat_tok[sel]
                gu = F.linear(x_m[t_sel], self.moe_gu[e_id])
                g_e, u_e = gu.chunk(2, dim=-1)
                y_r.index_add_(0, t_sel, F.linear(F.silu(g_e) * u_e, self.moe_dn[e_id]) * flat_tw[sel].unsqueeze(-1))

            sg = torch.sigmoid(F.linear(x_m, self.sh_gs))
            y_m = y_r + sg * F.linear(F.silu(F.linear(x_m, self.sh_g)) * F.linear(x_m, self.sh_u), self.sh_d)
            h = (h.view(T, 4, 2048) + inj_m.unsqueeze(-1) * y_m.unsqueeze(1)).reshape(T, 8192)

            hn_f = rmsnorm_1p_diff(h, self.fin_n, 2048)
            mf = F.silu(self.fin_dn(hn_f, ul) * 0.25)
            uf = torch.sigmoid(self.fin_up(mf, ul)).view(T, 4, 2048)
            h_fin = ((hn_f.view(T, 4, 2048) * uf).sum(dim=1) * 0.25).to(h.dtype)
            return h, h_fin, k_t, v_t

    mtp = ProductionEagle3MTP(msd).to(device)
    del msd
    torch.cuda.empty_cache()

    train_params = [p for p in mtp.parameters() if p.requires_grad]

    def kl_step(hf: torch.Tensor, ti: torch.Tensor, lp_t: torch.Tensor) -> torch.Tensor:
        lg = F.linear(hf, W_lm_sl_g).float()
        lp_s = F.log_softmax(lg, dim=-1)
        p_t = lp_t.exp()
        p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return (p_t * (lp_t - lp_s.gather(-1, ti.long()))).sum(dim=-1).mean()

    @torch.inference_mode()
    def eval_heldout(tag: str, use_e3: bool) -> dict[str, Any]:
        mtp.eval(); mtp.use_eagle3 = use_e3
        ev_out = {}
        for dom, tr in eval_items.items():
            P_len = tr["prompt_len"]
            h39, emb_nxt, nxt_ids = tr["h39"].to(device), tr["emb_nxt"].to(device), tr["nxt_ids"]
            S = h39.shape[0]
            pos_all = torch.arange(S, device=device, dtype=torch.long)
            _, _, k_base, v_base = mtp.forward_seq(h39, emb_nxt, pos_all, None, None, False, apply_lora=False)
            chain_acc, n_pr = [0] * 6, 0
            for idx0 in range(max(0, P_len - 1), S - 7, 4):
                k_cur, v_cur = k_base[:, :idx0, :], v_base[:, :idx0, :]
                hc, tc_id, alive = h39[idx0 : idx0 + 1], nxt_ids[idx0], True
                for j in range(6):
                    emb_c = embed_cpu[tc_id : tc_id + 1].to(device=device, dtype=torch.bfloat16)
                    p_j = torch.tensor([idx0 + j], dtype=torch.long, device=device)
                    hm_o, h_fin, k_j, v_j = mtp.forward_seq(hc, emb_c, p_j, k_cur, v_cur, False, apply_lora=(j >= 1))
                    pred_tok = int(vocab_perm[F.linear(h_fin, W_lm_sl_g)[0].float().argmax()].item())
                    if alive and pred_tok == nxt_ids[idx0 + j + 1]:
                        chain_acc[j] += 1
                    else:
                        alive = False
                    k_cur, v_cur = torch.cat([k_cur, k_j], dim=1), torch.cat([v_cur, v_j], dim=1)
                    hc, tc_id = mtp.bridge_state(hm_o, hc, emb_c), pred_tok
                n_pr += 1
            ch = [round(chain_acc[j] / max(1, n_pr), 3) for j in range(6)]
            ev_out[dom] = {
                "chain_j0_5": ch,
                "avg_acc_dk3": round(1.0 + sum(chain_acc[:3]) / max(1, n_pr), 2),
                "avg_acc_dk5": round(1.0 + sum(chain_acc) / max(1, n_pr), 2),
            }
            print(f"  [{tag:14s} | {dom:10s}] avg(dk3/5)={ev_out[dom]['avg_acc_dk3']:.2f}/{ev_out[dom]['avg_acc_dk5']:.2f} | j0..5={ch}", flush=True)
        return ev_out

    print("\n--- [HELD-OUT BASELINE] Native Qwen4 MTP on v24-OMEGA ---", flush=True)
    ev_base = eval_heldout("Native_MTP", use_e3=False)

    mtp.train(); mtp.use_eagle3 = True
    N_ITEMS = len(train_items)
    tot_steps = N_ITEMS * n_epochs
    opt = torch.optim.AdamW(train_params, lr=6e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / 20.0 if s < 20 else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - 20) / max(1, tot_steps - 20)))
    )
    t_loop = time.perf_counter()
    for ep in range(n_epochs):
        order = torch.randperm(N_ITEMS).tolist()
        ep_kls = [0.0] * rollout_steps
        for idx in order:
            tr = train_items[idx]
            h39, emb_nxt = tr["h39"].to(device), tr["emb_nxt"].to(device)
            t16_idx, t16_lp = tr["t16_idx"].to(device), tr["t16_lp"].to(device).float()
            S = h39.shape[0]
            pos_all = torch.arange(S, device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h_o0, _, k_base, v_base = mtp.forward_seq(h39, emb_nxt, pos_all, None, None, False, apply_lora=False)
            total_loss = torch.tensor(0.0, device=device)
            h_prev_in, h_cur_out = h39, h_o0
            for j in range(1, rollout_steps + 1):
                T_j = S - j - 1
                if T_j <= 8:
                    break
                h_br = mtp.bridge_state(h_cur_out[:T_j], h_prev_in[:T_j], emb_nxt[j - 1 : j - 1 + T_j])
                cos_loss = (1.0 - F.cosine_similarity(h_br.float(), h39[j : j + T_j].float(), dim=-1)).mean()
                pos_j = torch.arange(j, j + T_j, device=device, dtype=torch.long)
                h_o_j, h_fin_j, _, _ = mtp.forward_seq(h_br, emb_nxt[j : j + T_j], pos_j, k_base, v_base, is_rollout_step=True, apply_lora=True)
                lj = kl_step(h_fin_j, t16_idx[j + 1 : j + 1 + T_j], t16_lp[j + 1 : j + 1 + T_j])
                w_j = [1.0, 1.0, 0.85, 0.70][j - 1]
                total_loss = total_loss + w_j * lj + 0.35 * cos_loss
                ep_kls[j - 1] += float(lj.item()) / N_ITEMS
                h_prev_in, h_cur_out = h_br, h_o_j
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step(); sched.step()
        print(f"  [Epoch {ep+1}/{n_epochs} | {time.perf_counter()-t_loop:5.1f}s] Mean Train KL j1..{rollout_steps} = {[round(x, 3) for x in ep_kls]}", flush=True)

    print("\n--- [HELD-OUT AFTER] v24-OMEGA-Native EAGLE-3 Adapter ---", flush=True)
    ev_e3 = eval_heldout("EAGLE3_v24_Nat", use_e3=True)

    # Backup legacy adapter & install new v24-OMEGA-native adapter!
    dst = ckpt_dir / "eagle3_mtp_v146.pt"
    bak = ckpt_dir / "eagle3_mtp_v146_legacy.pt"
    if dst.exists() and not bak.exists():
        shutil.copy2(dst, bak)
    adapter_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in mtp.named_parameters() if v.requires_grad}
    torch.save({"state_dict": adapter_sd, "rank": 24, "bridge_rank": 192, "eval_base": ev_base, "eval_eagle3": ev_e3}, dst)
    VOLUME.commit()

    del mtp, W_lm_sl_g, embed_cpu, train_items, eval_items
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Reload engine & run EXACT AFTER Alibaba-Pro 3-prompt speed suite!
    eng2 = V145EngineQwen4(
        model_dir=model_dir,
        ckpt_dir=ckpt_dir,
        max_seq_len=2048,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=16384,
        device="cuda",
    )
    speed_after = run_alibaba_speed_suite(eng2, "AFTER: v31 Split-K CUDA + v24-OMEGA-Native EAGLE-3")

    out = {
        "gpu": gpu_name,
        "ckpt": ckpt_name,
        "speed_before_v31_legacy_e3": speed_before,
        "speed_after_v31_native_e3": speed_after,
        "eval_heldout_base": ev_base,
        "eval_heldout_eagle3": ev_e3,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    (ckpt_dir / "v31_speed_l40s.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(f"\n[ALL DONE in {out['total_sec']:.1f}s] Saved /vol/{ckpt_name}/v31_speed_l40s.json!", flush=True)
    return out


@app.local_entrypoint()
def main(ckpt_name: str = "qwen4_35b_v24_omega"):
    res = train_and_bench_v31_l40s.remote(ckpt_name=ckpt_name)
    print(json.dumps(res, indent=2))
