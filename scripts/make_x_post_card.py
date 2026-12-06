"""Generate an ultra-clean, zero-jargon 16:9 X.com (Twitter) benchmark card for QuinaryLUT v15.1-HYPER."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def make_x_card(out_paths):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "none"

    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Palette (clean editorial light theme)
    C_INK = "#0F172A"
    C_SUB = "#475569"
    C_MUTED = "#64748B"
    C_CARD_BG = "#F8FAFC"
    C_BORDER = "#E2E8F0"
    C_BLUE = "#2563EB"       # Measured GPUs
    C_BLUE_LT = "#93C5FD"    # Estimated GPUs
    C_BLUE_4060 = "#60A5FA"  # 8 GB spotlight GPU
    C_BLUE_BG = "#EFF6FF"
    C_GREEN = "#10B981"      # Strong pass
    C_TEAL = "#0EA5E9"       # Partial pass
    C_AMBER = "#D97706"      # Experimental WIP
    C_AMBER_BG = "#FFFBEB"
    C_AMBER_BD = "#FCD34D"
    C_TRACK = "#E2E8F0"

    # =========================================================================
    # HEADER
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.55, 8.20), 3.35, 0.36,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor=C_BLUE_BG, edgecolor="#BFDBFE", linewidth=1.1,
    ))
    ax.text(
        2.225, 8.38, "EXPERIMENTAL 1.4-BIT PREVIEW",
        fontsize=10.2, fontweight="bold", color=C_BLUE,
        ha="center", va="center",
    )

    ax.add_patch(FancyBboxPatch(
        (4.05, 8.20), 4.65, 0.36,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.1,
    ))
    ax.text(
        6.375, 8.38, "7.4 GB WEIGHTS (14× SMALLER)  ·  100% ON GPU",
        fontsize=10.2, fontweight="bold", color="#047857",
        ha="center", va="center",
    )

    ax.text(
        15.45, 8.38, "QuinaryLUT v15.1-HYPER",
        fontsize=13, fontweight="bold", color=C_INK,
        ha="right", va="center",
    )

    ax.text(
        0.55, 7.66, "Running 57B Qwen4-35B-A3B inside an 8 GB GPU",
        fontsize=27, fontweight="bold", color=C_INK,
        ha="left", va="center",
    )
    ax.text(
        0.55, 7.20,
        "Full 57B model compressed from 106 GB → 7.4 GB  ·  Zero CPU offloading  ·  Up to 64K–128K context",
        fontsize=13.5, color=C_SUB, ha="left", va="center",
    )

    ax.plot([0.55, 15.45], [6.90, 6.90], color=C_BORDER, linewidth=1.2)

    # =========================================================================
    # LEFT CARD: SPEED (ONE SINGLE CLEAR NUMBER PER GPU)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.55, 1.24), 7.25, 5.42,
        boxstyle="round,pad=0.02,rounding_size=0.22",
        facecolor=C_CARD_BG, edgecolor=C_BORDER, linewidth=1.3,
    ))

    ax.text(
        0.88, 6.32, "Generation Speed (tokens / sec)",
        fontsize=17, fontweight="bold", color=C_INK, ha="left", va="center",
    )
    ax.text(
        0.88, 5.97, "One speed per GPU  ·  Same default settings on mixed prompts (code, math, text)",
        fontsize=10.4, color=C_MUTED, ha="left", va="center",
    )

    # Legend
    ax.add_patch(FancyBboxPatch(
        (0.88, 5.49), 0.24, 0.20,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=C_BLUE, edgecolor="none",
    ))
    ax.text(1.20, 5.59, "Measured on real GPU", fontsize=10, fontweight="bold", color=C_INK, va="center")

    ax.add_patch(FancyBboxPatch(
        (3.35, 5.49), 0.24, 0.20,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=C_BLUE_LT, edgecolor="none",
    ))
    ax.text(3.67, 5.59, "Estimated from L4 & L40S tests", fontsize=10, color=C_SUB, va="center")

    gpus = [
        ("RTX 5090 32 GB",  413, False, ""),
        ("RTX 4090 24 GB",  325, False, ""),
        ("NVIDIA L40S",     301, True,  "MEASURED"),
        ("RTX 4070 12 GB",  218, False, ""),
        ("NVIDIA L4",       152, True,  "MEASURED"),
        ("RTX 4060 8 GB",   140, False, "8 GB GPU"),
    ]

    bar_x0 = 2.52
    bar_max_w = 2.86
    max_tps = 435.0
    val_x = 5.54
    badge_x = 6.62
    badge_w = 0.94
    y_top = 4.98
    y_step = 0.62

    for idx, (name, tps, measured, tag) in enumerate(gpus):
        yc = y_top - idx * y_step
        bar_h = 0.35
        bar_w = (tps / max_tps) * bar_max_w

        ax.text(
            bar_x0 - 0.16, yc, name,
            fontsize=11.8, fontweight="bold" if (measured or "4060" in name) else "normal",
            color=C_INK, ha="right", va="center",
        )

        # Track
        ax.add_patch(FancyBboxPatch(
            (bar_x0, yc - bar_h / 2), bar_max_w, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor="#E9EEF5", edgecolor="none",
        ))

        # Bar
        fill_c = C_BLUE if measured else (C_BLUE_4060 if "4060" in name else C_BLUE_LT)
        ax.add_patch(FancyBboxPatch(
            (bar_x0, yc - bar_h / 2), bar_w, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=fill_c, edgecolor="none",
        ))

        # Aligned speed value column
        val_txt = f"{tps} tok/s" if measured else f"~{tps} tok/s"
        ax.text(
            val_x, yc, val_txt,
            fontsize=12, fontweight="bold",
            color=C_BLUE if measured else C_INK,
            ha="left", va="center",
        )

        # Clean aligned badge column
        if tag:
            if measured:
                bg, bd, fg = "#DBEAFE", "#93C5FD", "#1D4ED8"
            else:
                bg, bd, fg = "#DCFCE7", "#86EFAC", "#15803D"
            ax.add_patch(FancyBboxPatch(
                (badge_x, yc - 0.14), badge_w, 0.28,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=bg, edgecolor=bd, linewidth=0.9,
            ))
            ax.text(
                badge_x + badge_w / 2, yc, tag,
                fontsize=8.2, fontweight="bold", color=fg,
                ha="center", va="center",
            )

    ax.text(
        0.88, 1.49,
        "All weights stay on GPU (7.4 GB · 7.9 GB with 64K context) — no slow CPU-RAM swapping.",
        fontsize=10.1, color=C_SUB, ha="left", va="center",
    )

    # =========================================================================
    # RIGHT CARD: SHORTENED HUMAN BENCHMARK (HONEST & SIMPLE)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (8.10, 1.24), 7.35, 5.42,
        boxstyle="round,pad=0.02,rounding_size=0.22",
        facecolor=C_CARD_BG, edgecolor=C_BORDER, linewidth=1.3,
    ))

    ax.text(
        8.43, 6.32, "Mini-Benchmark Quality (Real Tasks)",
        fontsize=17, fontweight="bold", color=C_INK, ha="left", va="center",
    )
    ax.text(
        8.43, 5.97, "Shortened real-world test suite  ·  Automated code & answer checks",
        fontsize=10.4, color=C_MUTED, ha="left", va="center",
    )

    benchmarks = [
        ("Python Coding",            "HumanEval-15",             15, 15, C_GREEN, "15 / 15", "100%"),
        ("Long Context (60K–128K)",  "Multi-file repo search",    8,  8, C_GREEN, "8 / 8",   "100%"),
        ("Hard Science",             "GPQA / STEM-12",           11, 12, C_GREEN, "11 / 12", "92%"),
        ("Competition Math",         "AIME & Olympiad-10",        9, 10, C_GREEN, "9 / 10",  "90%"),
        ("Systems Coding",           "MVCC database tests",       8, 10, C_TEAL,  "8 / 10",  "80%"),
        ("Hard One-Shot Coding",     "LiveCodeBench-Hard",        0,  4, C_AMBER, "0 / 4",   "WIP"),
    ]

    q_bar_x0 = 11.15
    q_bar_w = 2.62
    q_frac_x = 13.94
    q_pct_x = 15.16
    q_y_top = 5.42
    q_y_step = 0.56

    for idx, (label, sub, got, tot, col, frac_txt, pct_txt) in enumerate(benchmarks):
        yc = q_y_top - idx * q_y_step
        bh = 0.30
        frac = got / tot

        ax.text(
            q_bar_x0 - 0.18, yc + 0.08, label,
            fontsize=11.4, fontweight="bold",
            color=C_AMBER if got == 0 else C_INK,
            ha="right", va="center",
        )
        ax.text(
            q_bar_x0 - 0.18, yc - 0.12, sub,
            fontsize=8.8, color=C_MUTED,
            ha="right", va="center",
        )

        ax.add_patch(FancyBboxPatch(
            (q_bar_x0, yc - bh / 2), q_bar_w, bh,
            boxstyle="round,pad=0.0,rounding_size=0.07",
            facecolor="#FEF3C7" if got == 0 else C_TRACK,
            edgecolor=C_AMBER_BD if got == 0 else "none",
            linewidth=1.0 if got == 0 else 0,
        ))

        if frac > 0:
            ax.add_patch(FancyBboxPatch(
                (q_bar_x0, yc - bh / 2), q_bar_w * frac, bh,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=col, edgecolor="none",
            ))
        else:
            ax.text(
                q_bar_x0 + q_bar_w / 2, yc, "Not yet passing one-shot",
                fontsize=8.8, fontweight="bold", color="#B45309",
                ha="center", va="center",
            )

        # Clean two-subcolumn score alignment
        ax.text(
            q_frac_x, yc, frac_txt,
            fontsize=11.2, fontweight="bold",
            color=C_AMBER if got == 0 else C_INK,
            ha="left", va="center",
        )
        ax.text(
            q_pct_x, yc, pct_txt,
            fontsize=10.5, fontweight="bold",
            color=C_AMBER if got == 0 else C_SUB,
            ha="right", va="center",
        )

    # Honest experimental callout box
    ax.add_patch(FancyBboxPatch(
        (8.43, 1.43), 6.73, 0.88,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=C_AMBER_BG, edgecolor=C_AMBER_BD, linewidth=1.2,
    ))
    ax.text(
        8.63, 2.05, "Honest Status: Experimental 1.4-Bit Model",
        fontsize=11, fontweight="bold", color="#92400E", ha="left", va="center",
    )
    ax.text(
        8.63, 1.71,
        "Strong on everyday coding, math, science & 128K context in 8 GB VRAM. Still fails hard\n"
        "one-shot algorithmic problems (small off-by-one bugs) — fixing this is our goal for v16.",
        fontsize=9.6, color="#78350F", ha="left", va="center", linespacing=1.32,
    )

    # =========================================================================
    # FOOTER BAR
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.55, 0.34), 14.90, 0.66,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F1F5F9", edgecolor=C_BORDER, linewidth=1.1,
    ))
    ax.text(
        0.85, 0.67,
        "PC Requirements: 8 GB+ NVIDIA GPU + 16 GB RAM (NVMe SSD)",
        fontsize=10.8, fontweight="bold", color=C_INK, ha="left", va="center",
    )
    ax.text(
        15.18, 0.67,
        "Code & Weights:  github.com/AlbertCodex/quinarylut   ·   HF: albert1041/Qwen4-35B-A3B-QuinaryLUT-v15",
        fontsize=10.5, fontweight="bold", color=C_BLUE, ha="right", va="center",
    )

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200, facecolor="#FFFFFF")
        print(f"Saved: {p} ({os.path.getsize(p) / 1024:.1f} KB)")
    plt.close(fig)


if __name__ == "__main__":
    make_x_card([
        r"C:\Users\Альберт\.gemini\antigravity\scratch\quinarylut\assets\quinarylut_v151_hyper_x_card.png",
        r"C:\Users\Альберт\.gemini\antigravity\brain\2846798a-cbc2-4862-98dd-52fae770b9e8\quinarylut_v151_hyper_x_card.png",
    ])
