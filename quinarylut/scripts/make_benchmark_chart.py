"""Generate publication-grade 3-panel QuinaryLUT v11 benchmark chart."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_chart(out_path: Path, copy_to: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.8), dpi=220)
    fig.patch.set_facecolor("white")

    C_GRAY_L = "#CBD5E1"
    C_GRAY_M = "#94A3B8"
    C_SLATE = "#475569"
    C_TEAL = "#0EA5E9"
    C_BLUE = "#2563EB"
    C_BLUE_D = "#1D4ED8"
    C_EMERALD = "#10B981"
    C_ORANGE = "#D97706"
    C_RED = "#DC2626"

    # ---- Super Title ----
    fig.text(
        0.04,
        0.945,
        "QuinaryLUT v11 (WIP): Zero-Huffman 2.23-BPW CUDA Engine & 256K ShadowKV",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.04,
        0.903,
        "SymINT2 (gk=64) + PackedINT3  |  Cold L2 (128 MiB flush)  |  0-Step PTQ  |  Inspired by Sceeps/entrolut",
        fontsize=10.0,
        color="#475569",
    )

    # =========================================================================
    # PANEL 1: Active Serving VRAM (GiB) — Full 64-layer Qwen3.8-27B
    # =========================================================================
    ax = axes[0]
    ax.set_facecolor("white")
    labels1 = ["BF16", "INT4 NF4", "EntroLUT\n0.84 BPW", "QuinaryLUT v11\n2.23 BPW"]
    vals1 = [50.96, 16.72, 6.12, 7.22]
    colors1 = [C_GRAY_L, C_GRAY_M, C_SLATE, C_BLUE]
    x1 = np.arange(len(labels1))
    bars1 = ax.bar(x1, vals1, width=0.52, color=colors1, zorder=3)

    ax.axhline(24.0, color=C_ORANGE, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(
        3.38,
        24.9,
        "24 GB (RTX 4090)",
        color=C_ORANGE,
        fontsize=8.2,
        ha="right",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
    )

    ax.axhline(8.0, color=C_RED, linestyle="--", linewidth=1.35, zorder=4)
    ax.text(
        3.38,
        8.9,
        "8 GB (RTX 4060)",
        color=C_RED,
        fontsize=8.3,
        ha="right",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9),
        zorder=5,
    )

    for i, (b, v) in enumerate(zip(bars1, vals1)):
        cx = b.get_x() + b.get_width() / 2
        if i >= 2:
            ax.text(
                cx,
                v * 0.50,
                f"{v:.2f}\nGiB",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="white",
                zorder=5,
            )
        else:
            ax.text(
                cx,
                v + 1.2,
                f"{v:.2f} GiB",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#1E293B",
            )

    ax.text(0.0, 55.8, "OOM on 4060 / 4090 / L40S", ha="center", fontsize=7.4, color="#64748B")
    ax.text(1.0, 21.4, "OOM on RTX 4060", ha="center", fontsize=7.4, color="#64748B")
    ax.text(2.0, 12.6, "2.37 GiB w", ha="center", fontsize=7.5, color="#475569", fontweight="bold")
    ax.text(
        3.0,
        13.0,
        "6.32 GiB w + Q4 head\n+ 256K ShadowKV\n-> fits 4060!",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=C_BLUE,
        fontweight="bold",
        bbox=dict(facecolor="#EFF6FF", edgecolor="#BFDBFE", boxstyle="round,pad=0.3"),
        zorder=5,
    )

    ax.set_ylim(0, 62)
    ax.set_xticks(x1)
    ax.set_xticklabels(labels1, fontsize=8.3, color="#334155")
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.tick_params(axis="y", labelsize=8.4, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Active Serving VRAM (GiB)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(
        0.0,
        1.015,
        "Qwen3.8-27B (64 layers, lower is better)",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#64748B",
    )

    # =========================================================================
    # PANEL 2: All 400 Linear Layers on NVIDIA L40S (Cold L2, ms)
    # =========================================================================
    ax = axes[1]
    ax.set_facecolor("white")

    methods = ["BF16", "W4A16\nTriton", "EntroLUT\n0.84 BPW", "QuinaryLUT\nv11"]
    b1_vals = [76.9, 27.3, 10.3, 17.3]
    b5_vals = [90.9, 63.2, 15.5, 18.1]

    groups = np.arange(2)  # 0: B=1 Decode, 1: B=5 MTP (k=4)
    n_m = len(methods)
    width = 0.18
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (width + 0.02)

    m_colors = [C_GRAY_L, C_GRAY_M, C_SLATE, C_BLUE]

    for idx, (m_name, col) in enumerate(zip(methods, m_colors)):
        xs = groups + offsets[idx]
        ys = [b1_vals[idx], b5_vals[idx]]
        bars = ax.bar(xs, ys, width=width, color=col, label=m_name.replace("\n", " "), zorder=3)
        for g_i, (b, y) in enumerate(zip(bars, ys)):
            cx = b.get_x() + b.get_width() / 2
            tcol = C_BLUE if idx == 3 else "#334155"
            ax.text(
                cx,
                y + 1.6,
                f"{y:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=tcol,
            )

    # Highlight v11 B=5 scaling & speedup cleanly above the v11 B=5 bar
    v11_b5_x = groups[1] + offsets[3]
    ax.annotate(
        "1.05x B=1!\n3.49x vs W4A16",
        xy=(v11_b5_x, 24.8),
        xytext=(v11_b5_x, 39.5),
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_BLUE_D,
        bbox=dict(facecolor="#EFF6FF", edgecolor="#93C5FD", boxstyle="round,pad=0.3"),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        zorder=6,
    )

    # Compact callout box for Coding Tree B=8/B=12 & L4 proxy in open upper-left/center area
    ax.text(
        0.98,
        0.96,
        "v11 Coding Tree (L40S): B=8 20.1 ms | B=12 21.8 ms\n"
        "L4 (300 GB/s): 40.0 / 41.9 / 44.2 / 48.7 ms (98.1% HBM SOL)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        color="#1E293B",
        bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.38"),
        zorder=6,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.84),
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=7.2,
        ncol=2,
        handlelength=1.2,
        columnspacing=0.9,
    )

    ax.set_ylim(0, 122)
    ax.set_xticks(groups)
    ax.set_xticklabels(["B=1 Decode", "B=5 MTP (k=4)"], fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.4, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("All 400 Linear Layers on L40S (ms)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(
        0.0,
        1.015,
        "NVIDIA L40S (864 GB/s, Cold L2, lower is better)",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#64748B",
    )

    # =========================================================================
    # PANEL 3: Pre-Distillation Quality (WikiText-2 PPL, Qwen3-1.7B, log scale)
    # =========================================================================
    ax = axes[2]
    ax.set_facecolor("white")
    labels3 = [
        "EntroLUT\nTern4",
        "+Full-H\nRefit",
        "v7\nTern4+INT3",
        "v9\nTrit5",
        "v11 SymINT2\ngk=64 CD4",
        "BF16\nRef",
    ]
    vals3 = [8103.6, 1800.7, 94.4, 55.7, 33.2, 19.8]
    colors3 = [C_GRAY_M, C_SLATE, C_TEAL, "#3B82F6", C_BLUE_D, C_EMERALD]
    x3 = np.arange(len(labels3))
    bars3 = ax.bar(x3, vals3, width=0.55, color=colors3, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(10, 32000)

    notes3 = ["baseline", "4.5x", "86x", "145x", "244x!", "target"]
    for i, (b, v, note) in enumerate(zip(bars3, vals3, notes3)):
        lbl = f"{v:,.0f}" if v >= 1000 else f"{v:.1f}"
        col = C_EMERALD if i == 5 else (C_BLUE_D if i == 4 else (C_BLUE if i == 3 else "#1E293B"))
        cx = b.get_x() + b.get_width() / 2
        ax.text(
            cx,
            v * 1.18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=col,
        )
        ax.text(
            cx,
            v * 1.68,
            note,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#64748B" if i < 3 else col,
            fontweight="bold" if i >= 3 else "normal",
        )

    ax.set_xticks(x3)
    ax.set_xticklabels(labels3, fontsize=7.5, color="#334155")
    ax.tick_params(axis="y", labelsize=8.4, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Pre-Distillation Quality (WikiText-2 PPL)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(
        0.0,
        1.015,
        "Qwen3-1.7B, 0 distill steps, log scale (lower is better)",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#64748B",
    )

    # ---- Footer ----
    fig.text(
        0.04,
        0.025,
        "Inspired by Sceeps/entrolut (github.com/Sceeps/entrolut)  |  "
        "Interim WIP benchmark: 64-layer Qwen3.8-27B v11 PTQ currently running on L4 (27B v7 baseline: 28.7 PPL pre-distill vs EntroLUT 936).",
        fontsize=8.1,
        color="#64748B",
    )
    fig.text(
        0.97,
        0.025,
        "QuinaryLUT v11 (WIP)",
        fontsize=8.2,
        color="#0F172A",
        ha="right",
        fontweight="bold",
    )

    plt.subplots_adjust(left=0.045, right=0.975, top=0.80, bottom=0.145, wspace=0.24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, copy_to)
    print(f"[CHART] Saved to {out_path}")


if __name__ == "__main__":
    repo_png = Path(r"C:\Users\Альберт\.gemini\antigravity\scratch\quinarylut\assets\quinarylut_v11_benchmark.png")
    art_png = Path(r"C:\Users\Альберт\.gemini\antigravity\brain\2846798a-cbc2-4862-98dd-52fae770b9e8\quinarylut_v11_benchmark.png")
    make_chart(repo_png, copy_to=art_png)
