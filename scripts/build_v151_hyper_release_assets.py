"""Extract exact L4 & L40S Alibaba-Pro JSONs, fit 2-point Roofline model, and render white-background charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compute_roofline_tps import compute_all
from render_v151_hyper_charts import render_hyper_charts


def extract_json(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8")
    marker = '{\n  "suite":'
    i = txt.find(marker)
    if i < 0:
        marker = '{\r\n  "suite":'
        i = txt.find(marker)
    j = txt.rfind("}") + 1
    assert i >= 0 and j > i, f"Could not find benchmark JSON in {log_path}"
    return json.loads(txt[i:j])


def main() -> None:
    brain_dir = Path(r"C:\Users\Альберт\.gemini\antigravity\brain\2846798a-cbc2-4862-98dd-52fae770b9e8")
    d40 = extract_json(brain_dir / ".system_generated" / "steps" / "6022" / "output.txt")
    d4 = extract_json(brain_dir / ".system_generated" / "tasks" / "task-6023.log")

    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "alibaba_pro_l40s.json").write_text(json.dumps(d40, indent=2), encoding="utf-8")
    (assets_dir / "alibaba_pro_l4.json").write_text(json.dumps(d4, indent=2), encoding="utf-8")

    rf = compute_all(d4, d40)
    (assets_dir / "roofline_v151_hyper.json").write_text(json.dumps(rf, indent=2), encoding="utf-8")

    sp40 = d40["speed"]
    sp4 = d4["speed"]
    lc40 = d40["long_context"]
    lc4 = d4["long_context"]
    rf_dk3 = rf["EAGLE3_dk3"]

    # Build Roofline bar list (RTX 4060 -> L4 -> RTX 4070 -> L40S -> RTX 4090 -> RTX 5090 -> H200)
    rf_bars = []
    short_names = {
        "RTX 4060 8 GB": "RTX 4060\n(272 GB/s)",
        "NVIDIA L4 (Measured)": "L4 8GB Cls\n(300 GB/s)",
        "RTX 4070 / 4070S 12 GB": "RTX 4070\n(504 GB/s)",
        "RTX 4070 Ti Super 16 GB": "RTX 4070TiS\n(672 GB/s)",
        "NVIDIA L40S (Measured)": "L40S\n(864 GB/s)",
        "RTX 4090 24 GB": "RTX 4090\n(1008 GB/s)",
        "RTX 5090 32 GB": "RTX 5090\n(1792 GB/s)",
        "NVIDIA H200 141 GB": "H200\n(4800 GB/s)",
    }
    for full_n, short_n in short_names.items():
        if full_n in rf_dk3["projections"]:
            pr = rf_dk3["projections"][full_n]
            rf_bars.append({"gpu": short_n, "tok_s": pr["tok_s"], "kind": pr["kind"]})

    # Compute Olympiad-6 greedy score from aime_olympiad_10 details (M1..M6)
    aime_det = d40["aime_olympiad_10"]["details"]
    ol6_pass = sum(1 for k in ("M1_nt_square", "M2_derange8", "M3_mod1000", "M4_recurrence", "M5_markov_die", "M6_logic_6c") if aime_det[k]["greedy"])

    chart_data = {
        "arena_gib": 7.376,
        "load_sec": 6.82,
        "l40s_best_exact_tps": sp40["EAGLE3_dk3_PLD"]["avg_tok_s"],
        "l4_best_exact_tps": sp4["EAGLE3_dk3"]["avg_tok_s"],
        "l40s_vram_gib": d40["comparison_protocol"]["vram_allocated_gib"],
        "l4_vram_gib": d4["comparison_protocol"]["vram_allocated_gib"],
        "l40s_32k_tps": lc40["ctx_32k"]["xnor_asdc_tok_s"],
        "l40s_128k_tps": lc40["ctx_128k"]["xnor_asdc_tok_s"],
        "l4_32k_tps": lc4["ctx_32k"]["xnor_asdc_tok_s"],
        "roofline_bytes_mb": rf_dk3["bytes_eff_mb"],
        "roofline_t0_ms": rf_dk3["t_fixed_ms"],
        "roofline_gpus": rf_bars,
        "measured_speed_bars": [
            {"label": "L40S · HumanEval-15 Avg\n(EAGLE-3 dk=3 + PLD, Exact)", "val": d40["coding_20"]["humaneval_avg_tok_s"], "color": "#1E3A8A"},
            {"label": "L40S · 3-Prompt Mixed Avg\n(EAGLE-3 dk=3 + PLD, Exact)", "val": sp40["EAGLE3_dk3_PLD"]["avg_tok_s"], "color": "#2563EB"},
            {"label": "L40S · 128K Repo Retrieval\n(XNOR-ASDC, 8/8 = 100%!)", "val": lc40["ctx_128k"]["xnor_asdc_tok_s"], "color": "#0EA5E9"},
            {"label": "L4 (8 GB Class) · Code Peak\n(EAGLE-3 dk=3, 0 CPU Offload)", "val": sp4["EAGLE3_dk3"]["peak_tok_s"], "color": "#059669"},
            {"label": "L4 (8 GB Class) · Mixed Avg\n(EAGLE-3 dk=3, 7.94 GiB @ 64K)", "val": sp4["EAGLE3_dk3"]["avg_tok_s"], "color": "#10B981"},
            {"label": "L40S · B=1 CUDA-Graph\n(No Speculation Baseline)", "val": sp40["B1_CUDA_Graph"]["avg_tok_s"], "color": "#64748B"},
            {"label": "L4 (8 GB Class) · B=1 Graph\n(No Speculation Baseline)", "val": sp4["B1_CUDA_Graph"]["avg_tok_s"], "color": "#94A3B8"},
        ],
        "he_pct": d40["coding_20"]["humaneval_15_pct"],
        "he_str": d40["coding_20"]["humaneval_15"],
        "ol6_greedy_pct": round(100.0 * ol6_pass / 6.0, 1),
        "aime_g_pct": d40["aime_olympiad_10"]["greedy_pct"],
        "aime_g_str": d40["aime_olympiad_10"]["greedy"],
        "aime_cb_pct": d40["aime_olympiad_10"]["cbsc5_pct"],
        "aime_cb_str": d40["aime_olympiad_10"]["cbsc5"],
        # Honest MVCC assertions: passed 8/10 assertions before delete_snapshot_isolation (debugged on L4!)
        "mvcc_pct": 80.0,
        "mvcc_str": "8/10 asserts",
        "lcb_pct": 0.0,
        "lcb_str": "0/4 full pass",
        "stem_pct": d40["gpqa_stem_12"]["pct"],
        "stem_str": d40["gpqa_stem_12"]["score"],
        "repo_32k_pct": round(100.0 * lc4["ctx_32k"]["hits"] / lc4["ctx_32k"]["total"], 1),
        "repo_128k_pct": round(100.0 * lc40["ctx_128k"]["hits"] / lc40["ctx_128k"]["total"], 1),
        "repo_128k_str": f"{lc40['ctx_128k']['hits']}/{lc40['ctx_128k']['total']}",
    }
    (assets_dir / "v151_hyper_chart_metrics.json").write_text(json.dumps(chart_data, indent=2), encoding="utf-8")

    saved = render_hyper_charts(chart_data, [assets_dir, brain_dir])
    print("ROOFLINE (EAGLE3_dk3):", json.dumps(rf_dk3, indent=2))
    print("CHARTS SAVED:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
