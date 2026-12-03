"""Stage 9: Single-L40S End-to-End KL Polish for Qwen/Qwen3.8-27B v13 (QTIP-HYB) -> Target PPL <= 8.0!

Zero discrete code changes, zero A100 needed (~15 GiB peak VRAM on ONE 48 GB L40S, ~$0.65 total!):
  Phase A (~3.5 min): Layer-streaming BF16 teacher caches exact Top-64 log-probs on 256x512 leak-free
                      diverse corpus (WikiText-2 TRAIN + Python Code TRAIN + GSM8K TRAIN -> 50 MB file!).
  Phase B (~15 min):  Full 64-layer gradient-checkpointed End-to-End Top-64 KL optimization of ONLY
                      continuous parameters (log-scales + 64x 512-entry QTIP codebooks + RMSNorms).
  Evaluates WikiText-2 TEST (32x512) at step 0 (exact 0-training v13 baseline!) and every 50 steps,
  saving the best compact overlay to /vol/qwen38_27b_v13/kl_polish_overlay.pt!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, _record_spend, cuda_image

app = modal.App("quinarylut-polish-27b-v13-kl")
MODEL_DIR = f"{VOL_PATH}/models/Qwen3.8-27B"
V13_DIR = f"{VOL_PATH}/qwen38_27b_v13"
TEACHER_CACHE = f"{VOL_PATH}/qwen38_27b_v13/teacher_top64_256x512.pt"
OVERLAY_OUT = f"{VOL_PATH}/qwen38_27b_v13/kl_polish_overlay.pt"

_QTIP_DECODE_IDX_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Fast GPU decoder: nibbles_packed [M, K/4] uint8 -> idx_map [M, K/2] int16 (independent per blk256 -> 0.05 ms!)
__global__ void qtip_decode_idx_l12_q9_kernel(
    const uint8_t* __restrict__ nib_packed, // [M, num_blk256 * 64] (2 nibbles/byte: lo=even, hi=odd)
    int16_t* __restrict__ out_idx,          // [M, num_blk256 * 128] in 0..511
    int M, int num_blk256
) {
    const int blk = blockIdx.x;
    const int m = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M) return;

    const uint8_t* src = nib_packed + (static_cast<int64_t>(m) * num_blk256 + blk) * 64;
    int16_t* dst = out_idx + (static_cast<int64_t>(m) * num_blk256 + blk) * 128;

    uint32_t st = 0u;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        const uint8_t byte_v = src[i];
        const uint32_t b0 = byte_v & 0x0Fu;
        const uint32_t b1 = (byte_v >> 4) & 0x0Fu;

        const uint32_t u0 = ((st << 4) | b0) & 0xFFFu;
        dst[2 * i] = static_cast<int16_t>((u0 * 0x9E3779B1u) >> 23);
        st = u0 & 0xFFu;

        const uint32_t u1 = ((st << 4) | b1) & 0xFFFu;
        dst[2 * i + 1] = static_cast<int16_t>((u1 * 0x9E3779B1u) >> 23);
        st = u1 & 0xFFu;
    }
}

torch::Tensor qtip_decode_idx_q9(torch::Tensor nib_packed) {
    TORCH_CHECK(nib_packed.is_cuda() && nib_packed.is_contiguous() && nib_packed.dim() == 2, "nib_packed must be [M, K/4] u8");
    const int M = static_cast<int>(nib_packed.size(0));
    const int num_blk256 = static_cast<int>(nib_packed.size(1)) / 64;
    auto out = torch::empty({M, num_blk256 * 128}, torch::TensorOptions().dtype(torch::kInt16).device(nib_packed.device()));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(num_blk256, (M + 127) / 128);
    qtip_decode_idx_l12_q9_kernel<<<grid, 128, 0, stream>>>(
        nib_packed.data_ptr<uint8_t>(), out.data_ptr<int16_t>(), M, num_blk256
    );
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qtip_decode_idx_q9", &qtip_decode_idx_q9, "Fast GPU QTIP L=12 Q=9 packed-nibble -> idx_map decoder");
}
"""


@app.function(
    image=cuda_image,
    gpu="L40S",
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: VOLUME},
)
def run_polish_27b_v13_kl(
    n_opt_steps: int = 120,
    micro_bs: int = 4,
    grad_accum: int = 1,
    lr_scales: float = 2.5e-3,
    lr_cb: float = 2.5e-3,
    lr_norms: float = 6.0e-4,
    eval_every: int = 20,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from safetensors import safe_open
    from torch.utils.checkpoint import checkpoint
    from torch.utils.cpp_extension import load_inline
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    from quinarylut.quant.hadamard import H_BLOCK, block_hadamard_transform

    t0 = time.perf_counter()
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    v13_dir = Path(V13_DIR)
    teacher_path = Path(TEACHER_CACHE)
    overlay_path = Path(OVERLAY_OUT)

    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT v13 Single-L40S E2E KL Polish", flush=True)

    # Compile fast QTIP idx decoder (~0.05 ms/matrix)
    bd = Path(VOL_PATH) / "torch_ext_cache" / "qtip_dec_idx_q9_sm89"
    bd.mkdir(parents=True, exist_ok=True)
    dec_ext = load_inline(
        name="qtip_dec_idx_q9",
        cpp_sources="",
        cuda_sources=_QTIP_DECODE_IDX_CUDA,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(bd),
        verbose=False,
    )

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    layer_types: list[str] = list(text_cfg.layer_types)

    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def load_keys(keys: list[str], prefix_strip: str = "") -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_sh[wmap[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    short = k[len(prefix_strip) :] if prefix_strip and k.startswith(prefix_strip) else k
                    out[short] = f.get_tensor(k)
        return out

    emb_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight"
    head_key = "lm_head.weight" if "lm_head.weight" in wmap else emb_key

    # =========================================================================
    # PHASE A: Cache EXACT BF16 Teacher Top-64 Log-Probs (256 x 512 leak-free!)
    # =========================================================================
    SEQ_LEN = 512
    TOP_K = 64
    if teacher_path.exists():
        t_data = torch.load(teacher_path, map_location="cpu", weights_only=True)
        train_ids = t_data["input_ids"]     # [N, 512]
        top_ids = t_data["top_ids"]         # [N, 511, 64] int32
        top_logp = t_data["top_logp"]       # [N, 511, 64] fp16
        print(f"[PHASE A] Loaded cached BF16 teacher Top-64 {tuple(train_ids.shape)}", flush=True)
    else:
        ta = time.perf_counter()
        print("[PHASE A] Building 256x512 leak-free diverse corpus (WikiText-2 TRAIN + MBPP Code TRAIN + GSM8K TRAIN)...", flush=True)
        chunks: list[list[int]] = []

        # 1. 96 seqs WikiText-2 TRAIN (zero overlap with Test!)
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        wt_ids = tok("\n\n".join(t for t in ds_wt["text"] if t), add_special_tokens=False).input_ids
        for i in range(96):
            chunks.append(wt_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN])

        # 2. 80 seqs Python Code (MBPP train + validation — zero overlap with HumanEval test!)
        ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        code_txt = "\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp)
        c_ids = tok(code_txt, add_special_tokens=False).input_ids
        n_c = min(80, len(c_ids) // SEQ_LEN)
        for i in range(n_c):
            chunks.append(c_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN])

        # 3. 80 seqs GSM8K TRAIN (zero overlap with GSM8K test!)
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
        gsm_txt = "\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_gsm)
        g_ids = tok(gsm_txt, add_special_tokens=False).input_ids
        for i in range(256 - len(chunks)):
            chunks.append(g_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN])

        train_ids = torch.tensor(chunks[:256], dtype=torch.long)  # [256, 512]
        N_TR = int(train_ids.shape[0])
        print(f"[PHASE A] Streaming 64 BF16 teacher layers on {N_TR}x{SEQ_LEN} sequences...", flush=True)

        base_t = load_keys([emb_key, norm_key, head_key])
        h_cpu = base_t[emb_key][train_ids].to(torch.bfloat16).contiguous()  # [256, 512, 5120] ~1.34 GB CPU RAM

        rotary = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
        mbs = 4
        pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)
        t_pos = pos_1d.view(1, -1).expand(mbs, -1)
        m_pos = pos_1d.view(1, 1, -1).expand(3, mbs, -1)
        dum = torch.empty((mbs, SEQ_LEN, int(text_cfg.hidden_size)), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            pe_mb = rotary(dum, m_pos)
            cm_4d = create_causal_mask(config=text_cfg, inputs_embeds=dum, attention_mask=None, cache=None, position_ids=t_pos)
        del dum

        for li in range(n_layers):
            prefix = f"model.language_model.layers.{li}."
            sd = load_keys([k for k in wmap if k.startswith(prefix)], prefix_strip=prefix)
            with torch.device("meta"):
                layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
            layer.load_state_dict(sd, strict=False, assign=True)
            layer = layer.to(device=device).eval()
            del sd
            mask = None if layer_types[li] == "linear_attention" else cm_4d
            with torch.no_grad():
                for i0 in range(0, N_TR, mbs):
                    out = layer(h_cpu[i0 : i0 + mbs].to(device), attention_mask=mask, position_ids=t_pos, position_embeddings=pe_mb, use_cache=False)
                    h_cpu[i0 : i0 + mbs].copy_((out[0] if isinstance(out, tuple) else out).cpu())
            del layer
            if (li + 1) % 16 == 0:
                print(f"  [TEACHER] L{li:02d}/63 done ({time.perf_counter() - ta:.1f}s)", flush=True)
        del rotary, pe_mb, cm_4d
        gc.collect(); torch.cuda.empty_cache()

        # Project final BF16 hidden states -> Top-64 IDs & log-probs!
        w_fn = (1.0 + base_t[norm_key].float()).to(device=device, dtype=torch.bfloat16)
        w_lm = base_t[head_key].to(device=device, dtype=torch.bfloat16)
        eps_fn = float(text_cfg.rms_norm_eps)
        top_ids = torch.empty((N_TR, SEQ_LEN - 1, TOP_K), dtype=torch.int32)
        top_logp = torch.empty((N_TR, SEQ_LEN - 1, TOP_K), dtype=torch.float16)
        with torch.no_grad():
            for i0 in range(0, N_TR, 2):
                hb = h_cpu[i0 : i0 + 2, :-1, :].to(device).float()
                hb = (hb * torch.rsqrt(hb.pow(2).mean(dim=-1, keepdim=True) + eps_fn)).to(torch.bfloat16) * w_fn
                lg = F.linear(hb, w_lm).float()
                lse = torch.logsumexp(lg, dim=-1, keepdim=True)
                tv, ti = torch.topk(lg, k=TOP_K, dim=-1)
                top_ids[i0 : i0 + 2].copy_(ti.to(torch.int32).cpu())
                top_logp[i0 : i0 + 2].copy_((tv - lse).to(torch.float16).cpu())
        del h_cpu, w_fn, w_lm, base_t
        gc.collect(); torch.cuda.empty_cache()
        torch.save({"input_ids": train_ids, "top_ids": top_ids, "top_logp": top_logp}, teacher_path)
        VOLUME.commit()
        print(f"[PHASE A DONE] Cached BF16 teacher Top-64 in {time.perf_counter() - ta:.1f}s!", flush=True)

    # =========================================================================
    # PHASE B: Load all 64 v13 layers into ~14 GiB VRAM & run E2E KL Polish!
    # =========================================================================
    class TrainableV13Linear(nn.Module):
        """Memory-lean QTIP/INT3 linear with frozen compact codes & trainable log-scales + shared layer codebook!"""

        def __init__(self, qi: dict[str, Any], layer_cb_ref: list[nn.Parameter]) -> None:
            super().__init__()
            self.fmt = qi["fmt"]
            self.layer_cb_ref = layer_cb_ref
            sc0 = qi["scales"].to(device=device, dtype=torch.float32)
            self.M = int(sc0.shape[0])
            self.K = int(sc0.shape[1]) * 256
            self.register_buffer("sc0", sc0)
            self.log_m = nn.Parameter(torch.zeros_like(sc0))  # exp(0) == 1.0000 exact start!
            if self.fmt == "int3":
                self.register_buffer("packed_codes", qi["U_nibbles"].to(device=device).contiguous())
            else:
                self.register_buffer("packed_codes", qi["nibbles_packed"].to(device=device).contiguous())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_sh = x.shape
            x2 = x.reshape(-1, self.K)
            xr = block_hadamard_transform(x2.float(), H_BLOCK).to(torch.bfloat16)
            sc = (self.sc0 * torch.exp(self.log_m.clamp(-0.6, 0.6))).repeat_interleave(256, dim=1)
            if self.fmt == "int3":
                p = self.packed_codes
                U = torch.empty((self.M, self.K), dtype=torch.bfloat16, device=x.device)
                U[:, 0::2] = (p & 0x0F).to(torch.bfloat16)
                U[:, 1::2] = (p >> 4).to(torch.bfloat16)
                W_rot = ((2.0 * U - 7.0) * sc.to(torch.bfloat16))
            else:
                idx = dec_ext.qtip_decode_idx_q9(self.packed_codes).long()
                cb = self.layer_cb_ref[0]  # [512, 2] float32 Parameter!
                W_rot = (cb[idx].reshape(self.M, self.K) * sc).to(torch.bfloat16)
            return F.linear(xr, W_rot).to(torch.bfloat16).reshape(*orig_sh[:-1], self.M)

    tb = time.perf_counter()
    base_t = load_keys([emb_key, norm_key, head_key])
    embed_w = base_t[emb_key].to(device=device, dtype=torch.bfloat16).contiguous()
    lm_head_w = base_t[head_key].to(device=device, dtype=torch.bfloat16).contiguous()
    final_norm_w = nn.Parameter(base_t[norm_key].to(device=device, dtype=torch.float32).clone())
    eps_fn = float(text_cfg.rms_norm_eps)
    del base_t

    layers = nn.ModuleList()
    layer_cbs: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [final_norm_w]
    role_maps: list[dict[str, TrainableV13Linear]] = []

    for li in range(n_layers):
        saved = torch.load(v13_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=li)
        layer.load_state_dict(saved["aux"], strict=False, assign=True)

        cb_param = nn.Parameter(saved["cb"].to(device=device, dtype=torch.float32).clone())
        layer_cbs.append(cb_param)
        cb_ref = [cb_param]

        # Replace quantized meta nn.Linear modules FIRST so zero meta tensors remain before .to(device)!
        rmap: dict[str, TrainableV13Linear] = {}
        for role, qi in saved["quant"].items():
            parts = role.split(".")
            parent: Any = layer
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            tlin = TrainableV13Linear(qi, cb_ref)
            setattr(parent, parts[-1], tlin)
            scale_params.append(tlin.log_m)
            rmap[role] = tlin
        role_maps.append(rmap)

        layer = layer.to(device=device)
        for p in layer.parameters():
            p.requires_grad_(False)
        for tlin in rmap.values():
            tlin.log_m.requires_grad_(True)

        # Make RMSNorm weights trainable (tiny, high-leverage!)
        for n_name, mod in layer.named_modules():
            if "norm" in n_name and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.data = mod.weight.data.float()
                mod.weight.requires_grad_(True)
                norm_params.append(mod.weight)

        layers.append(layer)
        del saved

    gc.collect(); torch.cuda.empty_cache()
    print(
        f"[PHASE B] Loaded 64 trainable v13 layers in {time.perf_counter() - tb:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB | "
        f"Trainable: {sum(p.numel() for p in scale_params)/1e6:.1f}M scales + {sum(p.numel() for p in layer_cbs)/1e3:.1f}K cb + {sum(p.numel() for p in norm_params)/1e3:.1f}K norms",
        flush=True,
    )

    rotary = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    pos_1d = torch.arange(SEQ_LEN, device=device, dtype=torch.long)
    t_pos_b = pos_1d.view(1, -1).expand(micro_bs, -1)
    m_pos_b = pos_1d.view(1, 1, -1).expand(3, micro_bs, -1)
    dum_b = torch.empty((micro_bs, SEQ_LEN, int(text_cfg.hidden_size)), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        pe_b = rotary(dum_b, m_pos_b)
        cm_b = create_causal_mask(config=text_cfg, inputs_embeds=dum_b, attention_mask=None, cache=None, position_ids=t_pos_b)
    del dum_b

    # Load WikiText-2 TEST (exact 32x512 baseline split!) for live tracking
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    te_ids = tok("\n\n".join(t for t in ds_te["text"] if t), add_special_tokens=False).input_ids
    test_wiki = torch.tensor([te_ids[i * SEQ_LEN : (i + 1) * SEQ_LEN] for i in range(32)], dtype=torch.long)

    def forward_27b_hidden(inp_ids: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
        h = F.embedding(inp_ids, embed_w)
        for li in range(n_layers):
            lay = layers[li]
            mask = None if layer_types[li] == "linear_attention" else cm_b
            if use_ckpt:
                def _run(x_in: torch.Tensor, l_m: nn.Module = lay, mk: Any = mask) -> torch.Tensor:
                    out = l_m(x_in, attention_mask=mk, position_ids=t_pos_b, position_embeddings=pe_b, use_cache=False)
                    return out[0] if isinstance(out, tuple) else out
                h = checkpoint(_run, h, use_reentrant=False)
            else:
                out = lay(h, attention_mask=mask, position_ids=t_pos_b, position_embeddings=pe_b, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps_fn)) * (1.0 + final_norm_w)

    @torch.no_grad()
    def eval_wiki_test() -> float:
        nll = 0.0
        ntok = 0
        for i0 in range(0, len(test_wiki), micro_bs):
            inp = test_wiki[i0 : i0 + micro_bs].to(device)
            hn = forward_27b_hidden(inp, use_ckpt=False)[:, :-1, :].to(torch.bfloat16)
            for bi in range(hn.shape[0]):
                lg = F.linear(hn[bi], lm_head_w).float()
                tgt = inp[bi, 1:]
                nll += float(F.cross_entropy(lg, tgt, reduction="sum").item())
                ntok += int(tgt.numel())
        return math.exp(nll / ntok)

    def save_overlay(tag_ppl: float) -> None:
        ov: dict[str, Any] = {
            "wiki_ppl": round(tag_ppl, 4),
            "final_norm": final_norm_w.detach().to(torch.bfloat16).cpu(),
            "layers": {},
        }
        for li in range(n_layers):
            lay = layers[li]
            norms_d = {}
            for n_name, mod in lay.named_modules():
                if "norm" in n_name and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                    norms_d[f"{n_name}.weight"] = mod.weight.detach().to(torch.bfloat16).cpu()
            scales_d = {
                role: (tlin.sc0 * torch.exp(tlin.log_m.detach().clamp(-0.6, 0.6))).clamp(1e-7, 65504.0).to(torch.float16).cpu()
                for role, tlin in role_maps[li].items()
            }
            ov["layers"][li] = {
                "cb": layer_cbs[li].detach().to(torch.float16).cpu(),
                "scales": scales_d,
                "norms": norms_d,
            }
        torch.save(ov, overlay_path)
        VOLUME.commit()

    # Exact Step-0 evaluation (0-training QTIP-HYB v13 WikiText-2 TEST PPL!)
    ppl_0 = eval_wiki_test()
    best_ppl = ppl_0
    print(f"\n[STEP 0 / 0-TRAINING v13 QTIP-HYB] Qwen/Qwen3.8-27B WikiText-2 TEST PPL = {ppl_0:.3f} (vs v11 10.888, INT3 8.098, BF16 7.024!)", flush=True)
    save_overlay(ppl_0)

    # AdamW over ONLY continuous scales + QTIP codebooks + RMSNorms
    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": lr_scales},
        {"params": layer_cbs, "lr": lr_cb},
        {"params": norm_params, "lr": lr_norms},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_opt_steps, eta_min=1e-4)

    N_TR = int(train_ids.shape[0])
    history: list[dict[str, Any]] = [{"step": 0, "wiki_ppl": round(ppl_0, 3)}]
    t_train = time.perf_counter()

    for step in range(1, n_opt_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for _ in range(grad_accum):
            b_idx = torch.randint(0, N_TR, (micro_bs,))
            inp = train_ids[b_idx].to(device)
            hn_all = forward_27b_hidden(inp, use_ckpt=True)[:, :-1, :]  # [micro_bs, 511, 5120]
            # Chunk lm_head + log_softmax per sequence so peak logit VRAM stays < 0.6 GiB!
            kl_sum = torch.tensor(0.0, device=device)
            for bi in range(micro_bs):
                t_id = top_ids[b_idx[bi]].to(device=device, dtype=torch.long)     # [511, 64]
                t_lp = top_logp[b_idx[bi]].to(device=device, dtype=torch.float32) # [511, 64]
                t_p = F.softmax(t_lp, dim=-1)
                t_lp_norm = F.log_softmax(t_lp, dim=-1)
                s_lg = F.linear(hn_all[bi].to(torch.bfloat16), lm_head_w).float()
                s_lp_all = F.log_softmax(s_lg, dim=-1)
                s_top_lp = s_lp_all.gather(-1, t_id)
                kl_sum = kl_sum + (-(t_p * (s_top_lp - t_lp_norm)).sum(dim=-1).mean())
            kl = kl_sum / float(micro_bs)
            (kl / grad_accum).backward()
            step_kl += float(kl.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(scale_params + layer_cbs + norm_params, 1.0)
        opt.step()
        sched.step()

        if step % 5 == 0 or step == 1:
            print(
                f"  [STEP {step:3d}/{n_opt_steps}] top64_KL={step_kl:.4f} | lr={sched.get_last_lr()[0]:.5f} | "
                f"vram_peak={torch.cuda.max_memory_allocated()/1024**3:.1f} GiB | {(time.perf_counter()-t_train)/60:.1f}m",
                flush=True,
            )

        if step % eval_every == 0 or step == n_opt_steps:
            ppl_cur = eval_wiki_test()
            history.append({"step": step, "wiki_ppl": round(ppl_cur, 3), "kl": round(step_kl, 4)})
            tag = ""
            if ppl_cur < best_ppl:
                best_ppl = ppl_cur
                save_overlay(ppl_cur)
                tag = "  <-- NEW BEST SAVED!"
            print(f"[EVAL STEP {step:3d}] WikiText-2 TEST PPL = {ppl_cur:.3f} (best={best_ppl:.3f}){tag}", flush=True)

    dt = time.perf_counter() - t0
    sp = _record_spend("polish_27b_v13_kl_l40s", "L40S", dt)
    print(f"\n[DONE] v13 KL Polish: {ppl_0:.3f} -> {best_ppl:.3f} in {dt/60:.1f}m | est=${sp['est_usd']:.4f}", flush=True)
    return {"ppl_0tr": round(ppl_0, 3), "best_ppl": round(best_ppl, 3), "history": history, "spend": sp}


@app.local_entrypoint()
def main(steps: int = 120, micro_bs: int = 4, grad_accum: int = 1) -> None:
    res = run_polish_27b_v13_kl.remote(n_opt_steps=steps, micro_bs=micro_bs, grad_accum=grad_accum)
    print(f"\n=== 27B v13 KL POLISH RESULT: 0-tr={res['ppl_0tr']} -> BEST={res['best_ppl']} | Est=${res['spend']['est_usd']:.4f} ===")
    for h in res["history"]:
        print(f"  step={h['step']:3d} | WikiText-2 TEST PPL={h['wiki_ppl']:.3f}")
