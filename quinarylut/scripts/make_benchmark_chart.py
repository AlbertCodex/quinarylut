"""Generate publication-grade 3-panel QuinaryLUT v11 vs Qwen/Qwen3.8-27B & Standard Quants benchmark chart."""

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

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.6), dpi=220)
    fig.patch.set_facecolor("white")

    C_GRAY_L = "#CBD5E1"
    C_GRAY_M = "#94A3B8"
    C_SLATE = "#475569"
    C_BLUE = "#2563EB"
    C_BLUE_D = "#1D4ED8"
    C_TEAL = "#0EA5E9"
    C_EMERALD = "#10B981"
    C_ORANGE = "#D97706"
    C_RED = "#DC2626"

    # ---- Super Title ----
    fig.text(
        0.04, 0.942,
        "QuinaryLUT v11 vs Native Qwen/Qwen3.8-27B & Standard Quants (0 Training Steps)",
        fontsize=17, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.04, 0.900,
        "2.23 BPW Zero-Huffman CUDA Engine (6.32 GiB Weights) + 256K ShadowKV  |  100% Measured on Full 64-Layer Qwen/Qwen3.8-27B  |  Inspired by Sceeps/entrolut",
        fontsize=9.4, color="#64748B",
    )

    # =========================================================================
    # PANEL 1: Active Serving VRAM (GiB) — Full 64-layer Qwen/Qwen3.8-27B
    # =========================================================================
    ax = axes[0]
    ax.set_facecolor("white")
    labels1 = ["BF16\n(Original)", "INT4 g128\n(4.13 BPW)", "INT3 g64\n(3.25 BPW)", "QuinaryLUT v11\n(2.23 BPW)"]
    vals1 = [50.96, 15.10, 11.10, 7.22]
    colors1 = [C_GRAY_L, C_GRAY_M, C_SLATE, C_BLUE]
    x1 = np.arange(len(labels1))
    bars1 = ax.bar(x1, vals1, width=0.52, color=colors1, zorder=3)

    ax.axhline(24.0, color=C_ORANGE, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(3.38, 25.0, "24 GB (RTX 4090)", color=C_ORANGE, fontsize=8.2, ha="right", fontweight="bold")

    ax.axhline(8.0, color=C_RED, linestyle="--", linewidth=1.35, zorder=4)
    ax.text(3.38, 9.0, "8 GB (RTX 4060)", color=C_RED, fontsize=8.5, ha="right", fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88))

    for i, (b, v) in enumerate(zip(bars1, vals1)):
        cx = b.get_x() + b.get_width() / 2
        if i == 3:
            ax.text(cx, v * 0.50, f"{v:.2f}\nGiB", ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color="white", zorder=5)
        else:
            ax.text(cx, v + 1.1, f"{v:.2f} GiB" if i == 0 else f"{v:.1f} GiB",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")

    ax.text(0, 55.6, "OOM on 4060 / 4090 / L40S", ha="center", fontsize=7.4, color="#64748B")
    ax.text(1, 18.8, "OOM on 4060", ha="center", fontsize=7.4, color="#64748B")
    ax.text(2, 14.8, "OOM on 4060", ha="center", fontsize=7.4, color="#64748B")
    ax.text(
        3, 17.5,
        "6.32 GiB weights\n+ Q4 head + 256K\nShadowKV\n-> fits RTX 4060!",
        ha="center", va="center", fontsize=7.4, color=C_BLUE_D, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.9),
    )

    ax.set_ylim(0, 62)
    ax.set_xticks(x1)
    ax.set_xticklabels(labels1, fontsize=8.3, color="#334155")
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.tick_params(axis="y", labelsize=8.5, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Active Serving VRAM (GiB)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(0.0, 1.015, "Qwen/Qwen3.8-27B (64 layers, lower is better)", transform=ax.transAxes, fontsize=8.3, color="#64748B")

    # =========================================================================
    # PANEL 2: Qwen/Qwen3.8-27B Quality — Exact Same 32x512 WikiText-2 Test
    # =========================================================================
    ax = axes[1]
    ax.set_facecolor("white")
    labels2 = ["BF16\n(51 GiB)", "INT4 g128\n(15.1 GiB)", "INT3 g64\n(11.1 GiB)", "QuinaryLUT\nv11 (6.3 GiB)", "Std INT2\ng64 (6.6 GiB)"]
    vals2 = [7.024, 7.245, 8.098, 10.888, 664.487]
    colors2 = [C_EMERALD, C_GRAY_M, C_SLATE, C_BLUE, C_RED]
    x2 = np.arange(len(labels2))
    bars2 = ax.bar(x2, vals2, width=0.54, color=colors2, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(4, 2400)

    notes2 = ["reference", "OOM 4060", "OOM 4060", "61x vs INT2!", "collapsed"]
    for i, (b, v, note) in enumerate(zip(bars2, vals2, notes2)):
        lbl = f"{v:.1f}" if v >= 100 else f"{v:.2f}"
        col = C_EMERALD if i == 0 else (C_BLUE_D if i == 3 else (C_RED if i == 4 else "#334155"))
        ax.text(b.get_x() + b.get_width() / 2, v * 1.16, lbl, ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=col)
        ax.text(b.get_x() + b.get_width() / 2, v * 1.62, note, ha="center", va="bottom",
                fontsize=7.2, color=col if i in (0, 3, 4) else "#64748B", fontweight="bold" if i in (3, 4) else "normal")

    # Live real-CUDA 27B benchmark callout box!
    ax.text(
        0.04, 0.94,
        "Live v11 CUDA Eval on Qwen3.8-27B (0 distill, no <think>):\n"
        "• HumanEval (live Python exec): 19/20 (95.0% pass@1!)\n"
        "• GSM8K (220-tok cap): 10/20 (50%; 8/8 non-truncated!)\n"
        "• Q4-g128 lm_head PPL: 10.99 (+0.10 vs BF16 head)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.0),
    )

    ax.set_xticks(x2)
    ax.set_xticklabels(labels2, fontsize=7.9, color="#334155")
    ax.tick_params(axis="y", labelsize=8.5, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Qwen3.8-27B Quality (WikiText-2 PPL)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(0.0, 1.015, "Exact 32x512 test split, 0 distill steps, log scale (lower is better)", transform=ax.transAxes, fontsize=8.1, color="#64748B")

    # =========================================================================
    # PANEL 3: All 400 Linear Layers Latency on Qwen3.8-27B (Cold L2, ms)
    # =========================================================================
    ax = axes[2]
    ax.set_facecolor("white")

    # Grouped bars: L40S (864 GB/s) vs L4 (300 GB/s, RTX 4060 proxy)
    # Show BF16 B1, W4A16 B1/B5 (L40S), and QuinaryLUT v11 B1 / B5 / B8 / B12!
    groups = ["L40S\nB=1", "L40S\nB=5 MTP", "L4 (4060 proxy)\nB=1", "L4 (4060 proxy)\nB=5 MTP"]
    bf16_ms = [76.9, 90.9, 203.1, 231.2]
    v11_ms  = [17.3, 18.1,  40.0,  41.9]
    x3 = np.arange(len(groups))
    w = 0.34

    b_bf = ax.bar(x3 - w / 2, bf16_ms, width=w, color=C_GRAY_L, label="Native BF16 (cuBLAS)", zorder=3)
    b_v11 = ax.bar(x3 + w / 2, v11_ms, width=w, color=C_BLUE, label="QuinaryLUT v11 CUDA", zorder=3)

    for b, v in zip(b_bf, bf16_ms):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#475569")

    speedups = ["4.4x", "5.0x\n(1.05x B1)", "5.1x", "5.5x\n(1.05x B1)"]
    for b, v, sp in zip(b_v11, v11_ms, speedups):
        cx = b.get_x() + b.get_width() / 2
        ax.text(cx, v + 3.5, f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=C_BLUE_D)
        ax.text(cx, v + 17.5, sp, ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=C_TEAL)

    ax.text(
        0.02, 0.97,
        "Coding Tree Verify (Cold L2, 400 linears):\n"
        "• L40S: B=8 20.1 ms | B=12 21.8 ms (W4A16 B=5: 63.2 ms)\n"
        "• L4 (98.1% GDDR6 SOL): B=8 44.2 ms | B=12 48.7 ms\n"
        "• Next (v12): Fused DeltaNet + CUDA Graphs + TEAL -> 200 tok/s",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.1, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.9),
    )

    ax.set_ylim(0, 330)
    ax.set_xticks(x3)
    ax.set_xticklabels(groups, fontsize=8.0, color="#334155")
    ax.set_yticks([0, 60, 120, 180, 240, 300])
    ax.tick_params(axis="y", labelsize=8.5, colors="#64748B")
    ax.yaxis.grid(True, linestyle="-", alpha=0.22, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.74), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)
    ax.set_title("All 400 Linear Layers Latency (ms)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=18)
    ax.text(0.0, 1.015, "Cold L2 (128 MiB flush), 24.33B quantized params (lower is better)", transform=ax.transAxes, fontsize=8.1, color="#64748B")

    # ---- Footer ----
    fig.text(
        0.04, 0.024,
        "All quality & latency metrics measured on full 64-layer Qwen/Qwen3.8-27B (0 distillation steps)  |  Built upon & inspired by Sceeps/entrolut (github.com/Sceeps/entrolut)",
        fontsize=8.2, color="#64748B",
    )
    fig.text(
        0.96, 0.024,
        "QuinaryLUT v11  |  Full 27B Benchmark",
        fontsize=8.3, color="#0F172A", ha="right", fontweight="bold",
    )

    plt.subplots_adjust(left=0.045, right=0.975, top=0.80, bottom=0.14, wspace=0.25)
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
