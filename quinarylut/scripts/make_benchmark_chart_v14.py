"""Generate publication-grade QuinaryLUT v14 hero benchmark chart (Qwen4-35B-A3B v14-MoE + Qwen3.8-27B v14.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_DATA = {
    "qwen4_vram_gib": 11.026,
    "qwen38_vram_gib": 6.484,
    "qwen4_0train_q4_ppl": 8.392,
    "qwen4_kl_q4_ppl": 7.564,
    "qwen4_kl_bf_ppl": 7.399,
    "qwen4_he": "30/30 (100%)",
    "qwen4_gsm": "29/30 (96.7%)",
    "qwen4_l4_tps": 52.9,
    "qwen4_l40s_tps": 98.6,
}


def make_chart(data_json: str | None, out_png: str) -> None:
    d = json.loads(Path(data_json).read_text(encoding="utf-8")) if data_json else DEFAULT_DATA

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#0B1120",
        "axes.facecolor": "#111827",
        "text.color": "#F8FAFC",
        "axes.labelcolor": "#CBD5E1",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.8), dpi=220)
    fig.patch.set_facecolor("#0B1120")

    # ------------------------------------------------------------------
    # Panel 1: Active GPU VRAM Compression
    # ------------------------------------------------------------------
    ax = axes[0]
    labels = [
        "Qwen4-35B-A3B\nBF16 (57B)",
        "Qwen4-35B-A3B\nQuinaryLUT v14-MoE",
        "Qwen3.8-27B\nBF16 (27B)",
        "Qwen3.8-27B\nQuinaryLUT v14.2",
    ]
    vals = [105.80, d["qwen4_vram_gib"], 50.96, d["qwen38_vram_gib"]]
    colors = ["#475569", "#10B981", "#475569", "#38BDF8"]
    y_pos = [3, 2, 1, 0]

    bars = ax.barh(y_pos, vals, color=colors, height=0.54, edgecolor="#0F172A", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(-0.55, 3.60)
    ax.set_xlim(0, 142)

    # Consumer GPU VRAM lines
    ax.axvline(12.0, color="#F59E0B", linestyle="--", linewidth=1.4, alpha=0.92, zorder=4)
    ax.axvline(8.0, color="#38BDF8", linestyle=":", linewidth=1.4, alpha=0.92, zorder=4)

    # Clean non-overlapping bar value labels (with compression badges!)
    val_notes = [
        ("105.8 GiB", 2.0, "#CBD5E1"),
        (f"{d['qwen4_vram_gib']:.2f} GiB  (9.6x smaller)", 4.2, "#34D399"),
        ("51.0 GiB", 2.0, "#CBD5E1"),
        (f"{d['qwen38_vram_gib']:.2f} GiB  (7.9x smaller)", 7.8, "#7DD3FC"),
    ]
    for b, v, (txt, pad, col) in zip(bars, vals, val_notes):
        ax.text(
            v + pad,
            b.get_y() + b.get_height() / 2,
            txt,
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=col,
            bbox=dict(facecolor="#111827", edgecolor="none", pad=1.2, alpha=0.85),
            zorder=5,
        )

    # Clean consumer GPU callouts positioned in empty space
    ax.annotate(
        "12 GB GPU (3060 / 4070)",
        xy=(12.0, 2.52),
        xytext=(34.0, 2.52),
        color="#FBBF24",
        fontsize=8.2,
        fontweight="bold",
        va="center",
        bbox=dict(facecolor="#0B1120", edgecolor="#F59E0B", boxstyle="round,pad=0.28", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#F59E0B", lw=1.1),
        zorder=6,
    )
    ax.annotate(
        "8 GB GPU (4060)",
        xy=(8.0, 0.50),
        xytext=(34.0, 0.50),
        color="#7DD3FC",
        fontsize=8.2,
        fontweight="bold",
        va="center",
        bbox=dict(facecolor="#0B1120", edgecolor="#38BDF8", boxstyle="round,pad=0.28", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=1.1),
        zorder=6,
    )

    ax.set_xlabel("Active GPU VRAM (GiB)", fontsize=9.8, fontweight="bold")
    ax.set_title(
        "1. Extreme GPU VRAM Compression\n(Zero-VRAM UVA Embed + CPU PLE + Q4-KV)",
        fontsize=10.8,
        fontweight="bold",
        pad=11,
    )
    ax.grid(axis="x", color="#1E293B", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel 2: Exact Real-CUDA WikiText-2 TEST PPL (32x512)
    # ------------------------------------------------------------------
    ax = axes[1]
    q_labels = [
        "Qwen4\nBF16 Ref\n(105.8G)",
        "Qwen4\nv14-MoE\n0-train",
        "Qwen4\nv14-MoE\n+KL Q4-H",
        "Qwen4\nv14-MoE\n+KL BF-H",
        "Qwen3.8\nv14.2\n0-train",
        "Qwen3.8\nv13\n0-train",
    ]
    q_vals = [
        7.739,
        d["qwen4_0train_q4_ppl"],
        d["qwen4_kl_q4_ppl"],
        d["qwen4_kl_bf_ppl"],
        9.154,
        9.495,
    ]
    q_cols = ["#64748B", "#34D399", "#10B981", "#059669", "#38BDF8", "#6366F1"]

    bars2 = ax.bar(range(len(q_labels)), q_vals, color=q_cols, width=0.58, edgecolor="#0F172A", linewidth=1.0, zorder=3)
    ax.axhline(7.739, color="#94A3B8", linestyle="--", linewidth=1.2, alpha=0.85, zorder=4)

    # Put clean pill label for BF16 ref line in upper-left empty headroom pointing to empty dashed-line span
    ax.annotate(
        "Qwen4 BF16 Ref: 7.739",
        xy=(1.55, 7.739),
        xytext=(0.12, 10.65),
        color="#E2E8F0",
        fontsize=8.3,
        fontweight="bold",
        va="center",
        bbox=dict(facecolor="#0B1120", edgecolor="#94A3B8", boxstyle="round,pad=0.28", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.0, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    for idx, (b, v) in enumerate(zip(bars2, q_vals)):
        # Place labels cleanly above bars (for bars right under 7.739 dashed line, place inside top of bar with high contrast!)
        if idx in (2, 3):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v - 0.55,
                f"{v:.3f}",
                ha="center",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(facecolor="#064E3B", edgecolor="none", boxstyle="round,pad=0.18", alpha=0.85),
                zorder=5,
            )
        else:
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.18,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#F8FAFC",
                bbox=dict(facecolor="#111827", edgecolor="none", pad=1.0, alpha=0.85),
                zorder=5,
            )

    ax.set_xticks(range(len(q_labels)))
    ax.set_xticklabels(q_labels, fontsize=8.0)
    ax.set_ylim(0, 11.7)
    ax.set_ylabel("WikiText-2 TEST PPL (32x512, lower is better)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        f"2. Real-CUDA Quality (WikiText-2 TEST)\nQwen4 Live: HE {d['qwen4_he']} | GSM8K {d['qwen4_gsm']}",
        fontsize=10.8,
        fontweight="bold",
        pad=11,
    )
    ax.grid(axis="y", color="#1E293B", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel 3: Live CUDA-Graph Throughput (tok/s)
    # ------------------------------------------------------------------
    ax = axes[2]
    t_labels = [
        "Qwen4-35B\nv14-MoE B=1\n(L4 24GB)\n[no MTP yet]",
        "Qwen4-35B\nv14-MoE B=1\n(L40S 48GB)\n[no MTP yet]",
        "Qwen3.8-27B\nv14.2 MTP B=5\n(L4 24GB)\n[100% exact]",
        "Qwen3.8-27B\nv13 MTP B=8\n(L40S 48GB)\n[100% exact]",
    ]
    t_vals = [d["qwen4_l4_tps"], d["qwen4_l40s_tps"], 71.1, 176.1]
    t_cols = ["#10B981", "#059669", "#38BDF8", "#6366F1"]

    bars3 = ax.bar(range(len(t_labels)), t_vals, color=t_cols, width=0.52, edgecolor="#0F172A", linewidth=1.0, zorder=3)
    for b, v in zip(bars3, t_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 4.5,
            f"{v:.1f}\ntok/s",
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color="#F8FAFC",
            zorder=5,
        )
    ax.set_xticks(range(len(t_labels)))
    ax.set_xticklabels(t_labels, fontsize=7.9)
    ax.set_ylim(0, 215)
    ax.set_ylabel("Live End-to-End Throughput (tok/s)", fontsize=9.8, fontweight="bold")
    ax.set_title(
        "3. Live End-to-End CUDA-Graph Speed\n(Fused Top-8 MoE 2.33 ms/40L + Fused DeltaNet)",
        fontsize=10.8,
        fontweight="bold",
        pad=11,
    )
    ax.grid(axis="y", color="#1E293B", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)

    fig.suptitle(
        "QuinaryLUT v14 — Unified 0.25-BPW Alternating-Pair Bitshift Trellis Architecture (Dense + MoE)",
        fontsize=13.5,
        fontweight="bold",
        color="#FFFFFF",
        y=0.975,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.925])
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=220, facecolor=fig.get_facecolor())
    print(f"Saved chart -> {out_png}")


if __name__ == "__main__":
    data_arg = sys.argv[1] if len(sys.argv) > 2 else None
    out_arg = sys.argv[2] if len(sys.argv) > 2 else (sys.argv[1] if len(sys.argv) > 1 else "assets/quinarylut_v14_benchmark.png")
    make_chart(data_arg, out_arg)
