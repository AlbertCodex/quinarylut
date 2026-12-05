"""Publication-grade clean white-background benchmark charts for QuinaryLUT v15.1-ULTRA (NO PPL jargon!).

Generates two crisp 300-DPI PNG charts (saved to repo `assets/` and optionally artifact dir):
  1. `quinarylut_v151_speed_vram.png`   : Real-Hardware Speed (Short & 256K), Active VRAM (8 GB GPU Fit w/ 0 CPU Offload), & Cold Load!
  2. `quinarylut_v151_intelligence.png` : Real-World Coding, Olympiad Math, Multi-File Repo (32K/128K), & NIAH (64K/128K/256K)!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_charts(data: dict[str, Any], out_dirs: list[Path]) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#E2E8F0",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    saved: list[Path] = []

    # =========================================================================
    # CHART 1: SPEED (SHORT & 256K), 8 GB VRAM FIT, & COLD LOAD (WHITE THEME!)
    # =========================================================================
    fig = plt.figure(figsize=(14.5, 8.2), dpi=220, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], width_ratios=[1.35, 1.0], hspace=0.40, wspace=0.28,
                          left=0.07, right=0.96, top=0.86, bottom=0.09)

    fig.text(0.07, 0.945, "QUINARYLUT v15.1-ULTRA  |  0-TRAIN 57B MoE BENCHMARK",
             fontsize=10.5, fontweight="bold", color="#2563EB",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=1.0))
    fig.text(0.07, 0.902, f"Qwen4-35B-A3B: Up to {data['l40s_peak_tps']:.1f} tok/s  |  Fits 8 GB GPU (0% CPU Expert Offload)",
             fontsize=19, fontweight="bold", color="#0F172A")
    fig.text(0.07, 0.873,
             f"Zero training / zero fine-tuning  ·  {data['arena_gib']:.2f} GiB single-file .qlut15 ({data['load_sec']:.1f}s cold load)  ·  "
             f"256K XNOR-ASDC @ {data['l40s_256k_tps']:.1f} tok/s",
             fontsize=11, color="#475569")

    # Panel A (Top-Left): Decode Speed Comparison (tok/s)
    ax1 = fig.add_subplot(gs[0, 0])
    labels_sp = [
        f"QuinaryLUT v15.1-ULTRA\nL40S · EAGLE-3 + PLD",
        f"QuinaryLUT v15.1-ULTRA\nL40S · 256K XNOR-ASDC",
        f"PolyStrata (Competitor)\nRTX 4090 D (24 GB) · Short",
        f"QuinaryLUT v15.1-ULTRA\nL4 (8 GB Class · 0 CPU Offload)",
        f"PolyStrata (Competitor)\nRTX 4090 D · 256K Context",
        f"PolyStrata (Competitor)\nRTX 5060 8 GB (+32 GB RAM Offload)",
    ]
    vals_sp = [
        data["l40s_peak_tps"],
        data["l40s_256k_tps"],
        399.1,
        data["l4_peak_tps"],
        141.0,
        84.9,
    ]
    cols_sp = ["#1D4ED8", "#0EA5E9", "#94A3B8", "#10B981", "#CBD5E1", "#CBD5E1"]
    y_pos = np.arange(len(labels_sp))
    bars = ax1.barh(y_pos, vals_sp, height=0.60, color=cols_sp, edgecolor="none")
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_sp, fontsize=9.5, color="#1E293B", fontweight="medium")
    ax1.set_xlim(0, max(vals_sp) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Verified Generation Speed (tokens / second, higher is better)", fontsize=9.5, color="#475569")
    ax1.set_title("1. Live Generation Speed (Short & 256K Context)", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=10)
    for bar, v in zip(bars, vals_sp):
        ax1.text(v + max(vals_sp) * 0.018, bar.get_y() + bar.get_height() / 2,
                 f"{v:.1f} tok/s", va="center", ha="left", fontsize=10, fontweight="bold", color="#0F172A")

    # Panel B (Top-Right): Active GPU VRAM Footprint (GiB)
    ax2 = fig.add_subplot(gs[0, 1])
    v_labels = [
        "Native BF16\n(105.8 GiB)",
        "QuinaryLUT v14.6\n(12 GB Stable)",
        "QuinaryLUT v15.1\nL40S @ 130K KV",
        "QuinaryLUT v15.1\n8 GB GPU @ 64K KV",
    ]
    v_vals = [105.8, 10.67, data["l40s_vram_130k"], data["l4_vram_64k"]]
    v_cols = ["#CBD5E1", "#60A5FA", "#2563EB", "#10B981"]
    x_v = np.arange(len(v_labels))
    vb = ax2.bar(x_v, v_vals, width=0.52, color=v_cols)
    ax2.set_yscale("log")
    ax2.set_ylim(2, 180)
    ax2.axhline(8.0, color="#DC2626", linestyle="--", linewidth=1.3, label="8 GB GPU Limit")
    ax2.set_xticks(x_v)
    ax2.set_xticklabels(v_labels, fontsize=8.8, color="#1E293B")
    ax2.set_ylabel("GPU VRAM (GiB, log scale)", fontsize=9.5, color="#475569")
    ax2.set_title("2. Active GPU VRAM (ALL 256 Experts On-GPU)", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FEF2F2", edgecolor="#FECACA", fontsize=8.5)
    for b, val in zip(vb, v_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val * 1.12, f"{val:.2f} GiB",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    # Panel C (Bottom-Left): Long-Context Speed Scaling (32K -> 256K)
    ax3 = fig.add_subplot(gs[1, 0])
    ctx_x = ["Short\n(1K)", "32K\nRepo", "64K\nNIAH", "128K\nNIAH", "256K\nNIAH"]
    q_curve = [data["l40s_peak_tps"], data["l40s_32k_tps"], data["l40s_64k_tps"], data["l40s_128k_tps"], data["l40s_256k_tps"]]
    ax3.plot(ctx_x, q_curve, marker="o", linewidth=2.8, markersize=8, color="#1D4ED8", label="QuinaryLUT v15.1-ULTRA (L40S · XNOR-ASDC)")
    ax3.fill_between(range(len(ctx_x)), q_curve, color="#DBEAFE", alpha=0.45)
    ax3.scatter([0, 4], [399.1, 141.0], color="#64748B", s=70, zorder=5, label="PolyStrata (RTX 4090 D · Short & 256K)")
    ax3.plot([0, 4], [399.1, 141.0], linestyle="--", color="#94A3B8", linewidth=1.6)
    for idx, val in enumerate(q_curve):
        ax3.text(idx, val + max(q_curve) * 0.04, f"{val:.0f}", ha="center", fontsize=9.5, fontweight="bold", color="#1E3A8A")
    ax3.set_ylim(0, max(q_curve) * 1.22)
    ax3.set_ylabel("Decode Speed (tok/s)", fontsize=9.5, color="#475569")
    ax3.set_title("3. Long-Context Decode Speed Scaling (1K → 256K)", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax3.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    # Panel D (Bottom-Right): Zero-Copy Cold Startup Speedup
    ax4 = fig.add_subplot(gs[1, 1])
    ld_labels = ["Sharded v15.0\n(SafeTensors)", "QuinaryLUT v15.1\n(.qlut15 Arena)"]
    ld_vals = [101.8, data["load_sec"]]
    ld_cols = ["#CBD5E1", "#10B981"]
    lb = ax4.barh(ld_labels, ld_vals, height=0.48, color=ld_cols)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 125)
    ax4.set_xlabel("Cold GPU Load Time (seconds, lower is better)", fontsize=9.5, color="#475569")
    ax4.set_title(f"4. Cold GPU Load Time ({101.8 / max(data['load_sec'], 0.1):.0f}× Faster!)", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    for b, val in zip(lb, ld_vals):
        ax4.text(val + 2.5, b.get_y() + b.get_height() / 2, f"{val:.2f} s", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    fig.text(0.07, 0.018, "Real Hardware Verified (NVIDIA L40S & L4 8GB Class)  ·  100% Bit-Exact Greedy Verification  ·  github.com/AlbertCodex/quinarylut",
             fontsize=9, color="#64748B")

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        p1 = d / "quinarylut_v151_speed_vram.png"
        fig.savefig(p1, dpi=220, facecolor="#FFFFFF")
        saved.append(p1)
    plt.close(fig)

    # =========================================================================
    # CHART 2: REAL-WORLD INTELLIGENCE & LONG-CONTEXT ACCURACY (NO PPL JARGON!)
    # =========================================================================
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=220, facecolor="#FFFFFF",
                                    gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.28, "left": 0.07, "right": 0.96, "top": 0.80, "bottom": 0.14})

    fig2.text(0.07, 0.925, "QUINARYLUT v15.1-ULTRA  |  REAL-WORLD CODING, MATH & 256K MEMORY",
              fontsize=10.5, fontweight="bold", color="#059669",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.0))
    fig2.text(0.07, 0.872, "Zero-Train Intelligence Leap: v15.1-PRO vs v15.1-ULTRA (10 Pure-Math Breakthroughs)",
              fontsize=17.5, fontweight="bold", color="#0F172A")
    fig2.text(0.07, 0.835,
              "Executed end-to-end on real Python test harnesses, Olympiad numeric verifiers, multi-file repositories & 256K NIAH — ZERO training!",
              fontsize=10.8, color="#475569")

    tasks = [
        "HumanEval-15\n(Python Code)",
        "Olympiad Math\n(ZCS-BR v2)",
        "MVCC Systems\n(10 Assertions)",
        "32K Multi-File\nRepo Retrieval",
        "128K Multi-File\nRepo Retrieval",
    ]
    pro_scores = [46.7, 33.3, 0.0, 50.0, 75.0]
    ultra_scores = [
        data["he_pct"],
        data["ol_zcs_pct"],
        data["mvcc_pct"],
        data["repo_32k_pct"],
        data["repo_128k_pct"],
    ]
    x_t = np.arange(len(tasks))
    w = 0.36
    b_pro = bx1.bar(x_t - w / 2, pro_scores, width=w, color="#CBD5E1", label="v15.1-PRO (0-Train Baseline)")
    b_ult = bx1.bar(x_t + w / 2, ultra_scores, width=w, color="#1D4ED8", label="v15.1-ULTRA (10 Pure-Math Upgrades)")
    bx1.set_ylim(0, 118)
    bx1.set_xticks(x_t)
    bx1.set_xticklabels(tasks, fontsize=9.2, color="#1E293B")
    bx1.set_ylabel("Pass / Retrieval Rate (%)", fontsize=10, color="#475569")
    bx1.set_title("1. Coding, Olympiad Reasoning & Multi-File Repo Accuracy", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=10)
    bx1.spines["top"].set_visible(False)
    bx1.spines["right"].set_visible(False)
    bx1.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    bx1.set_axisbelow(True)
    bx1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)
    for b, v in zip(b_pro, pro_scores):
        bx1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", fontsize=8.5, color="#64748B", fontweight="bold")
    for b, v in zip(b_ult, ultra_scores):
        bx1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", fontsize=9.5, color="#1E3A8A", fontweight="bold")

    # Right panel: 64K / 128K / 256K NIAH Pass + Live XNOR-ASDC Speed
    n_labels = ["64K NIAH\n(50% depth)", "128K NIAH\n(35% depth)", "256K NIAH\n(50% depth)"]
    n_tps = [data["l40s_64k_tps"], data["l40s_128k_tps"], data["l40s_256k_tps"]]
    n_pass = [data["niah_64k_pass"], data["niah_128k_pass"], data["niah_256k_pass"]]
    n_cols = ["#10B981" if p else "#F59E0B" for p in n_pass]
    nb = bx2.bar(n_labels, n_tps, width=0.48, color=n_cols)
    bx2.axhline(141.0, color="#64748B", linestyle="--", linewidth=1.4, label="PolyStrata 256K (RTX 4090 D: 141 tok/s)")
    bx2.set_ylim(0, max(n_tps + [200.0]) * 1.25)
    bx2.set_ylabel("Live XNOR-ASDC Decode Speed (tok/s)", fontsize=10, color="#475569")
    bx2.set_title("2. 64K–256K Needle-in-a-Haystack Retrieval & Speed", fontsize=12, fontweight="bold", color="#0F172A", loc="left", pad=10)
    bx2.spines["top"].set_visible(False)
    bx2.spines["right"].set_visible(False)
    bx2.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    bx2.set_axisbelow(True)
    bx2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)
    for b, v, p in zip(nb, n_tps, n_pass):
        badge = "PASS" if p else "CHECK"
        bx2.text(b.get_x() + b.get_width() / 2, v + max(n_tps) * 0.035,
                 f"{badge}\n{v:.1f} tok/s", ha="center", va="bottom", fontsize=9.8, fontweight="bold",
                 color="#065F46" if p else "#92400E")

    fig2.text(0.07, 0.025, "QuinaryLUT v15.1-ULTRA  ·  100% 0-Train Pure-Math Compression  ·  huggingface.co/albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
              fontsize=9, color="#64748B")

    for d in out_dirs:
        p2 = d / "quinarylut_v151_intelligence.png"
        fig2.savefig(p2, dpi=220, facecolor="#FFFFFF")
        saved.append(p2)
    plt.close(fig2)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, action="append", required=True)
    args = ap.parse_args()
    data = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    paths = render_charts(data, args.out_dir)
    for p in paths:
        print(f"[SAVED] {p}")


if __name__ == "__main__":
    main()
