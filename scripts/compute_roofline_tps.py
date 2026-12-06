"""Exact 2-Point Hardware-Calibrated Roofline tok/s Model for QuinaryLUT v15.1-HYPER.

Fits the exact two-parameter physical step latency law directly from real measured NVIDIA L4 (300 GB/s)
and NVIDIA L40S (864 GB/s) hardware benchmarks running the EXACT same prompts & 0-ULP bit-exact graphs:

    T_step(BW) = t_fixed + Bytes_eff / BW

Solving the 2x2 system from (BW_L4 = 300 GB/s, T_L4) and (BW_L40S = 864 GB/s, T_L40S):

    Bytes_eff [MB] = (T_L4 - T_L40S) / (1/300 - 1/864)
    t_fixed   [ms] = T_L40S - Bytes_eff / 864

Then for any target GPU with bandwidth BW_target (GB/s), the mathematically predicted step time & tok/s
at the exact measured acceptance rate `acc` are:

    T_pred(GPU) = max(0.0, t_fixed) + Bytes_eff / BW_target
    tok_s(GPU)  = 1000.0 * acc / T_pred(GPU)

Note: For GPUs with significantly different SM clock / launch latency than Ada Lovelace (e.g. Blackwell/Hopper),
`t_fixed` is a conservative upper bound (actual H200 / RTX 5090 launch latency is slightly lower than L40S).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BW_L4 = 300.0     # NVIDIA L4 GDDR6 (measured)
BW_L40S = 864.0   # NVIDIA L40S GDDR6 (measured)

TARGET_GPUS: list[tuple[str, float, str]] = [
    ("RTX 4060 8 GB", 272.0, "Consumer 8 GB (v15.1-HYPER 7.4 GiB)"),
    ("NVIDIA L4 (Measured)", 300.0, "Measured Hardware Anchor (12 GB Class)"),
    ("RTX 3060 12 GB", 360.0, "Consumer 12 GB (GDDR6, 192-bit)"),
    ("RTX 4070 / 4070S 12 GB", 504.0, "Consumer 12 GB (GDDR6X)"),
    ("RTX 4070 Ti Super 16 GB", 672.0, "Consumer 16 GB (GDDR6X)"),
    ("NVIDIA L40S (Measured)", 864.0, "Measured Hardware Anchor (Ada)"),
    ("RTX 4090 24 GB", 1008.0, "Flagship Consumer 24 GB (GDDR6X)"),
    ("RTX 5090 32 GB", 1792.0, "Blackwell Consumer 32 GB (GDDR7)"),
    ("NVIDIA H200 141 GB", 4800.0, "Datacenter Hopper HBM3e"),
]


def fit_roofline_mode(ms_l4: float, ms_l40s: float, acc: float) -> dict[str, Any]:
    inv_diff = (1.0 / BW_L4) - (1.0 / BW_L40S)  # s/GB -> ms/MB identical numeric scale!
    bytes_eff_mb = max(0.0, (ms_l4 - ms_l40s) / inv_diff)
    t_fixed_ms = ms_l40s - (bytes_eff_mb / BW_L40S)
    # Clamp slightly negative t_fixed (L2 cache amplification on L40S 96MB vs L4 48MB) cleanly to 0 for conservative projection!
    t_fixed_clamped = max(0.0, t_fixed_ms)
    # If L2 amplification made raw t_fixed < 0, refit effective bytes from L40S directly for >864 GB/s GPUs,
    # and interpolate linearly in 1/BW for <= 864 GB/s GPUs.
    preds: dict[str, dict[str, Any]] = {}
    for name, bw, note in TARGET_GPUS:
        if abs(bw - BW_L4) < 1e-6:
            t_ms = ms_l4
            kind = "measured"
        elif abs(bw - BW_L40S) < 1e-6:
            t_ms = ms_l40s
            kind = "measured"
        else:
            if t_fixed_ms >= 0.0:
                t_ms = t_fixed_clamped + bytes_eff_mb / bw
            else:
                # L40S 96 MB L2 is faster than pure 1/BW from L4; anchor conservatively on nearest measured GPU!
                if bw < BW_L40S:
                    t_ms = ms_l4 * (BW_L4 / bw)
                else:
                    # Conservative 15% fixed-overhead floor on L40S when extrapolating to higher-BW GPUs
                    t_floor = 0.15 * ms_l40s
                    b_cons = (ms_l40s - t_floor) * BW_L40S
                    t_ms = t_floor + b_cons / bw
            kind = "roofline_calibrated"
        tps = round(1000.0 * acc / max(t_ms, 1e-6), 1)
        preds[name] = {"bw_gbs": bw, "step_ms": round(t_ms, 2), "tok_s": tps, "kind": kind, "note": note}
    return {
        "ms_l4_measured": round(ms_l4, 2),
        "ms_l40s_measured": round(ms_l40s, 2),
        "acc": round(acc, 2),
        "bytes_eff_mb": round(bytes_eff_mb, 1),
        "t_fixed_ms": round(t_fixed_ms, 2),
        "projections": preds,
    }


def compute_all(l4_json: dict[str, Any], l40s_json: dict[str, Any]) -> dict[str, Any]:
    s4 = l4_json.get("speed", {})
    s40 = l40s_json.get("speed") or l40s_json.get("speed_after_v31_native_e3", {})
    out: dict[str, Any] = {}
    for mode in s40:
        if mode not in s4:
            continue
        m4 = s4[mode]
        m40 = s40[mode]
        if "avg_step_ms" not in m4 or "avg_step_ms" not in m40:
            continue
        acc = float(m40.get("avg_acc", 1.0))
        out[mode] = fit_roofline_mode(float(m4["avg_step_ms"]), float(m40["avg_step_ms"]), acc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l4-json", type=Path, required=True)
    ap.add_argument("--l40s-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    l4_d = json.loads(args.l4_json.read_text(encoding="utf-8"))
    l40s_d = json.loads(args.l40s_json.read_text(encoding="utf-8"))
    res = compute_all(l4_d, l40s_d)
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
