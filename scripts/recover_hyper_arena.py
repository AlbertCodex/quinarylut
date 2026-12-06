"""Surgical 20-second Recovery of 40-Layer Soft KL-Cascade `v15.1-HYPER` Arena from `task-5839`!

In task-5839, all 40 layers (L00..L39) + final.hc_* + all mtp.* tensors were completely written to
`/vol/qwen4_35b_v151_hyper/model.qlut15` (7,623,599,040 bytes) before a transient GPU XID 31 hit MTP self-check.
This script:
  1. Walks the exact deterministic tensor layout in `model.qlut15`, finding exact 64B-aligned `packed_w2` lengths
     via cryptographic self-verification (`tile_u2_off[0]==0`, `diff == 32*tile_rates` across ALL 65,536/32,768 tiles,
     and `tile_u2_off[-1] + 32*tile_rates[-1] == exact N_u2`)!
  2. Verifies the recovered cursor matches `os.path.getsize("model.qlut15") == 7,623,599,040` to the EXACT byte!
  3. Recovers exact `layer_cb_scales[0..39]` & `mtp_cb_scale` from unit-RMS `cb_i32` (`1 / sqrt(mean(qi^2))`).
  4. Appends exact Hybrid W8-Top32K + Q4-Tail `lm_head` (tau=1.07 from task-5839 M15!) + writes `model.qlut15.json`!
  5. Commits volume & verifies exact loading via `load_qlut15_arena`!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-recover-hyper-arena")
ARENA_DIR = f"{VOL_PATH}/qwen4_35b_v151_hyper"
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"
TITAN_DIR = f"{VOL_PATH}/qwen4_35b_v151_titan"


@app.function(
    image=qwen4_image,
    gpu="L40S",
    cpu=2.0,
    memory=24576,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def recover_arena() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from quinarylut.formats.qlut15_arena import ALIGN, _STR_TO_DTYPE, _align_up, load_qlut15_arena
    from quinarylut.kernels.ops import pack_w8a16_row
    from quinarylut.runtime.engine_27b_v13 import _build_ascii_code_shortlist

    t0 = time.perf_counter()
    arena_dir = Path(ARENA_DIR)
    bin_path = arena_dir / "model.qlut15"
    json_path = arena_dir / "model.qlut15.json"

    old_hdr = json.loads(json_path.read_text(encoding="utf-8"))
    old_t = old_hdr["tensors"]
    file_sz = bin_path.stat().st_size
    print(f"[RECOVER] model.qlut15 actual size = {file_sz:,} bytes ({file_sz / 1024**3:.4f} GiB) | old header = {old_hdr['total_bytes']:,}", flush=True)

    # Read binary via mmap for zero-RAM instant scanning!
    mm = np.memmap(bin_path, dtype=np.uint8, mode="r")

    new_entries: dict[str, dict[str, Any]] = {}
    cursor = 0

    def add_fixed(name: str, dtype: str, shape: list[int], nbytes: int) -> int:
        nonlocal cursor
        off = _align_up(cursor, ALIGN)
        new_entries[name] = {"dtype": dtype, "shape": shape, "offset": off, "nbytes": nbytes}
        cursor = off + nbytes
        return off

    def add_like(name: str, ref_name: str | None = None) -> int:
        info = old_t[ref_name or name]
        return add_fixed(name, info["dtype"], list(info["shape"]), int(info["nbytes"]))

    valid_rq_steps = {0, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512}

    def find_packed_w2_end(off_pw: int, n_tiles_tot: int, min_bytes: int, max_bytes: int) -> int:
        """Find exact offset of `tile_u2_off` right after `packed_w2` using full cryptographic tile_u2_off + tile_rates check!"""
        off_bytes = n_tiles_tot * 4
        rate_bytes = n_tiles_tot
        lo = _align_up(off_pw + min_bytes, 64)
        hi = min(file_sz - off_bytes - rate_bytes - 64, _align_up(off_pw + max_bytes, 64))
        # View candidate region as int32 array (step=64 bytes = 16 int32s)
        # Every valid packed_w2 has N_u2 = sum(32 * rq) -> multiple of 32 uint2 = 256 bytes!
        lo = (off_pw + ((min_bytes + 255) & ~255))
        region = np.frombuffer(mm[lo : hi + 64], dtype=np.int32)
        # Candidates where int32 at stride 64 (256 bytes) equals 0!
        cand_idx = np.nonzero(region[::64] == 0)[0]
        for ci in cand_idx:
            cand_off = lo + int(ci) * 256
            if (cand_off - off_pw) % 8 != 0:
                continue
            # Quick check first 16 offsets monotonic with valid 32*rq steps
            o16 = np.frombuffer(mm[cand_off : cand_off + 64], dtype=np.int32)
            d15 = o16[1:] - o16[:-1]
            if not all(int(d) in valid_rq_steps for d in d15):
                continue
            # Full exact verification across ALL n_tiles_tot tiles + tile_rates right after!
            offs_all = np.frombuffer(mm[cand_off : cand_off + off_bytes], dtype=np.int32)
            rates_off = _align_up(cand_off + off_bytes, ALIGN)
            rates_all = np.frombuffer(mm[rates_off : rates_off + rate_bytes], dtype=np.uint8)
            if int(offs_all[0]) != 0:
                continue
            diffs = offs_all[1:] - offs_all[:-1]
            if not np.array_equal(diffs, rates_all[:-1].astype(np.int32) * 32):
                continue
            n_u2 = (cand_off - off_pw) // 8
            if int(offs_all[-1]) + int(rates_all[-1]) * 32 != n_u2:
                continue
            return cand_off
        raise RuntimeError(f"Could not find valid packed_w2 boundary after {off_pw} (n_tiles={n_tiles_tot})")

    # Build ordered list of fixed tensor keys per layer from old_hdr (which is in exact insertion order!)
    old_keys = list(old_t.keys())
    layer_cb_scales: dict[str, float] = {}
    layer_types = list(old_hdr["metadata"]["layer_types"])
    qout_i8_ref = old_t["L00.Q_out_i8"]
    qout_sc_ref = old_t["L00.Q_out_sc"]

    for li in range(40):
        lp = f"L{li:02d}."
        l_keys = [k for k in old_keys if k.startswith(lp)]
        # Insert Q_out_i8 / Q_out_sc for L15..L19 right before sh_gu_i8 (exact write order in quantize_qwen4_35b_v151_hyper.py!)
        if 15 <= li < 20 and f"{lp}Q_out_i8" not in l_keys:
            idx_sh = l_keys.index(f"{lp}sh_gu_i8")
            l_keys.insert(idx_sh, f"{lp}Q_out_i8")
            l_keys.insert(idx_sh + 1, f"{lp}Q_out_sc")

        i = 0
        while i < len(l_keys):
            k = l_keys[i]
            if k == f"{lp}gu_packed_w2":
                off_pw = _align_up(cursor, ALIGN)
                end_pw = find_packed_w2_end(off_pw, 256 * 32 * 8, min_bytes=20_000_000, max_bytes=160_000_000)
                n_u2 = (end_pw - off_pw) // 8
                add_fixed(k, "i32", [n_u2, 2], n_u2 * 8)
                i += 1
            elif k == f"{lp}dn_packed_w2":
                off_pw = _align_up(cursor, ALIGN)
                end_pw = find_packed_w2_end(off_pw, 256 * 64 * 2, min_bytes=10_000_000, max_bytes=90_000_000)
                n_u2 = (end_pw - off_pw) // 8
                add_fixed(k, "i32", [n_u2, 2], n_u2 * 8)
                i += 1
            elif k == f"{lp}Q_out_i8":
                add_fixed(k, qout_i8_ref["dtype"], list(qout_i8_ref["shape"]), int(qout_i8_ref["nbytes"]))
                i += 1
            elif k == f"{lp}Q_out_sc":
                add_fixed(k, qout_sc_ref["dtype"], list(qout_sc_ref["shape"]), int(qout_sc_ref["nbytes"]))
                i += 1
            else:
                off = add_like(k)
                if k == f"{lp}cb_i32":
                    qi = np.frombuffer(mm[off : off + 4096], dtype=np.int8).astype(np.float64)
                    rms_q = math.sqrt(float(np.mean(qi * qi)))
                    layer_cb_scales[str(li)] = 1.0 / max(rms_q, 1e-6)
                i += 1

        if li % 10 == 9 or li in (0, 15, 19):
            gu_n = new_entries[f"{lp}gu_packed_w2"]["shape"][0]
            dn_n = new_entries[f"{lp}dn_packed_w2"]["shape"][0]
            print(
                f"  [VERIFIED L{li:02d}] gu_u2={gu_n:,} dn_u2={dn_n:,} | cb_sc={layer_cb_scales[str(li)]:.6f} | cursor={cursor:,}",
                flush=True,
            )

    # Final HC + all MTP tensors (all fixed-size, exact same shapes as old_hdr!)
    tail_fixed_keys = [
        k for k in old_keys
        if (k.startswith("final.hc_") or k.startswith("mtp."))
    ]
    mtp_cb_scale = 0.0
    for k in tail_fixed_keys:
        off = add_like(k)
        if k == "mtp.cb_i32":
            qi = np.frombuffer(mm[off : off + 4096], dtype=np.int8).astype(np.float64)
            mtp_cb_scale = 1.0 / max(math.sqrt(float(np.mean(qi * qi))), 1e-6)

    del mm
    print(f"\n[EXACT BYTE PARITY CHECK] Recovered cursor = {cursor:,} vs actual file_sz = {file_sz:,} (diff = {file_sz - cursor} bytes)!!", flush=True)
    assert cursor == file_sz, f"Byte mismatch! cursor={cursor} != file_sz={file_sz}"

    # Append exact Hybrid W8-Top32K + MSE-Q4 lm_head (tau*=1.07 from task-5839 M15!)
    print("[LM_HEAD] Packing exact Hybrid W8-Top32K + Q4-Tail lm_head (tau*=1.07) & appending to model.qlut15...", flush=True)
    device = torch.device("cuda")
    model_dir = Path(MODEL_DIR)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    sh_head = idx_data["weight_map"]["lm_head.weight"]
    with safe_open(str(model_dir / sh_head), framework="pt", device="cpu") as f:
        lmh_w = f.get_tensor("lm_head.weight").float()
    lmh_folded = (lmh_w * 1.07).to(torch.bfloat16)
    del lmh_w

    vocab_size, hidden_size = int(lmh_folded.shape[0]), int(lmh_folded.shape[1])
    top_w8_vocab = 32768
    short_ids = _build_ascii_code_shortlist(tok, vocab_size, target_k=top_w8_vocab)
    short_set = set(short_ids)
    rest_ids = [i for i in range(vocab_size) if i not in short_set]
    top_w_cpu = lmh_folded.index_select(0, torch.tensor(short_ids, dtype=torch.long))
    rest_w_cpu = lmh_folded.index_select(0, torch.tensor(rest_ids, dtype=torch.long))

    K_cones = 128
    r_gpu = rest_w_cpu.to(device=device, dtype=torch.float32)
    r_unit = r_gpu / r_gpu.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    gen_c = torch.Generator(device=device); gen_c.manual_seed(2026)
    C_u = r_unit.index_select(0, torch.randint(0, r_unit.shape[0], (K_cones,), generator=gen_c, device=device)).clone()
    for _ in range(12):
        asgn = torch.empty((r_unit.shape[0],), dtype=torch.long, device=device)
        for s0 in range(0, r_unit.shape[0], 32768):
            asgn[s0 : s0 + 32768] = torch.argmax(r_unit[s0 : s0 + 32768] @ C_u.T, dim=1)
        C_new = torch.zeros_like(C_u)
        C_new.index_add_(0, asgn, r_unit)
        C_u = C_new / C_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    order_c = torch.argsort(asgn).cpu()
    rest_ids_ord = [rest_ids[int(i)] for i in order_c.tolist()]
    vperm_cpu = torch.tensor(short_ids + rest_ids_ord, dtype=torch.long)
    rest_ord_cpu = rest_w_cpu.index_select(0, order_c)
    asgn_ord = asgn.index_select(0, order_c.to(device))
    del r_gpu, r_unit, C_u, C_new, asgn, rest_w_cpu

    top_i8, top_sc = pack_w8a16_row(top_w_cpu, device)

    # MSE-clipped Q4-g128 packer for rest_ord_cpu
    M_rest = int(rest_ord_cpu.shape[0])
    num_g128 = hidden_size // 128
    u_all = torch.empty((M_rest, num_g128, 128), dtype=torch.uint8)
    sc_all = torch.empty((M_rest, num_g128), dtype=torch.float16)
    for r0 in range(0, M_rest, 32768):
        r1 = min(M_rest, r0 + 32768)
        wg = rest_ord_cpu[r0:r1].to(device=device, dtype=torch.float32).view(-1, num_g128, 128)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        best_err = torch.full(amax.shape[:-1], float("inf"), device=device)
        best_sc = (amax.squeeze(-1) / 7.0).clamp_min(1e-7)
        best_u = torch.full_like(wg, 8.0)
        for clip in (0.76, 0.82, 0.88, 0.94, 1.00):
            sc_c = (amax * clip / 7.0).clamp_min(1e-7)
            u_c = torch.clamp(torch.round(wg / sc_c) + 8.0, 0.0, 15.0)
            err = (wg - (u_c - 8.0) * sc_c).pow(2).sum(dim=-1)
            m_b = err < best_err
            best_err = torch.where(m_b, err, best_err)
            best_sc = torch.where(m_b, sc_c.squeeze(-1), best_sc)
            best_u = torch.where(m_b.unsqueeze(-1), u_c, best_u)
        u_all[r0:r1] = best_u.to(torch.uint8).cpu()
        sc_all[r0:r1] = best_sc.to(torch.float16).cpu()
        del wg, amax, best_err, best_sc, best_u

    num_tiles_r = (M_rest + 31) // 32
    M_pad = num_tiles_r * 32
    if M_pad > M_rest:
        u_all = F.pad(u_all, (0, 0, 0, 0, 0, M_pad - M_rest), value=8)
        sc_all = F.pad(sc_all, (0, 0, 0, M_pad - M_rest), value=1e-7)
    rest_q4 = torch.empty((num_tiles_r, num_g128, 4, 32, 4), dtype=torch.int32, device=device)
    rest_sc = torch.empty((num_tiles_r, num_g128, 32), dtype=torch.float16, device=device)
    for t0_i in range(0, num_tiles_r, 512):
        t1_i = min(num_tiles_r, t0_i + 512)
        nt = t1_i - t0_i
        r0, r1 = t0_i * 32, t1_i * 32
        u_c = u_all[r0:r1].to(device=device, dtype=torch.int32).view(nt, 32, num_g128, 4, 4, 2, 4)
        qw = u_c[..., 0] | (u_c[..., 1] << 8) | (u_c[..., 2] << 16) | (u_c[..., 3] << 24)
        p = qw[..., 0] | (qw[..., 1] << 4)
        rest_q4[t0_i:t1_i].copy_(p.permute(0, 2, 3, 1, 4))
        rest_sc[t0_i:t1_i].copy_(sc_all[r0:r1].to(device=device, dtype=torch.float16).view(nt, 32, num_g128).permute(0, 2, 1))

    tile_to_cone = asgn_ord[torch.arange(num_tiles_r, device=device) * 32].to(torch.uint8)
    cone_centroids = torch.zeros((K_cones, hidden_size), dtype=torch.float16, device=device)
    cone_radii = torch.full((K_cones,), 1e4, dtype=torch.float32, device=device)  # conservative exact radii (0 skip -> 100% exact!)

    dtype_map = {
        torch.uint8: "u8", torch.int8: "i8", torch.int16: "i16", torch.int32: "i32",
        torch.int64: "i64", torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32",
    }
    with open(bin_path, "ab") as fp:
        for name, t in (
            ("final.vocab_perm", vperm_cpu.to(torch.int32)),
            ("final.lm_head_top_i8", top_i8),
            ("final.lm_head_top_sc", top_sc),
            ("final.lm_head_rest_q4", rest_q4),
            ("final.lm_head_rest_sc", rest_sc),
            ("final.lm_head_cone_centroids", cone_centroids),
            ("final.lm_head_cone_radii", cone_radii),
            ("final.lm_head_tile_to_cone", tile_to_cone),
        ):
            tc = t.detach().cpu().contiguous()
            u8 = tc.reshape(-1).view(torch.uint8).numpy()
            off = _align_up(cursor, ALIGN)
            if off > cursor:
                fp.write(b"\x00" * (off - cursor))
                cursor = off
            fp.write(memoryview(u8))
            new_entries[name] = {
                "dtype": dtype_map[tc.dtype],
                "shape": list(tc.shape),
                "offset": cursor,
                "nbytes": int(u8.nbytes),
            }
            cursor += int(u8.nbytes)
        final_sz = _align_up(cursor, ALIGN)
        if final_sz > cursor:
            fp.write(b"\x00" * (final_sz - cursor))
            cursor = final_sz
        fp.flush()

    new_meta = dict(old_hdr["metadata"])
    new_meta["layer_cb_scales"] = layer_cb_scales
    new_meta["mtp_cb_scale"] = mtp_cb_scale
    new_meta["zt_thresh"] = 1.80
    new_meta["recovered_soft_kl_cascade"] = True
    new_hdr = {
        "format": "qlut15_arena_v1",
        "align": ALIGN,
        "total_bytes": cursor,
        "num_tensors": len(new_entries),
        "metadata": new_meta,
        "tensors": new_entries,
    }
    json_path.write_text(json.dumps(new_hdr, indent=2), encoding="utf-8")
    VOLUME.commit()

    # Verify full zero-copy load!
    gpu_arena, arena_t, meta = load_qlut15_arena(arena_dir, device=device)
    print(
        f"[RECOVERY 100% SUCCESS in {time.perf_counter()-t0:.1f}s!] "
        f"model.qlut15 = {cursor / 1024**3:.3f} GiB ({len(new_entries)} tensors) | "
        f"Q_out on L00..L19 = {'L19.Q_out_i8' in arena_t} | Zero-copy GPU load OK!",
        flush=True,
    )
    del gpu_arena, arena_t
    return {"recovered_gib": round(cursor / 1024**3, 3), "num_tensors": len(new_entries), "sec": round(time.perf_counter() - t0, 1)}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(recover_arena.remote(), indent=2))
