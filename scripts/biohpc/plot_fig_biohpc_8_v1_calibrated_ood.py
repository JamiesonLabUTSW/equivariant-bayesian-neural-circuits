"""Figure 8. Variance-stabilized subspace OOD calibration & power on optotagged mouse VISp (Wave 3 Exp 8)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp8"
OUT = ROOT / "figures/biohpc/fig_biohpc_8_v1_calibrated_ood"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"

SCORE_META = [
    ("raw_residual", "Raw count residual", SLATE, "o", "--"),
    ("poisson_z_residual", "Poisson-z residual", BLUE, "s", "-"),
    ("anscombe_residual", "Anscombe (sqrt) residual", TEAL, "D", "-"),
    ("rate_conditioned_quantile_anscombe", "Rate-cond. q95 Anscombe", GOLD, "^", "-"),
    ("anscombe_residual_centered", "Centered Anscombe", "#7C3AED", "v", ":"),
]


def load_data():
    saved = json.loads((DATA / "exp8_v1_variance_stabilized_ood_results.json").read_text())
    with (DATA / "exp8_contrast_fpr.csv").open(newline="") as f:
        cfpr = list(csv.DictReader(f))
    with (DATA / "exp8_fpr_summary.csv").open(newline="") as f:
        fpr_sum = list(csv.DictReader(f))
    return saved, cfpr, fpr_sum


def main():
    saved, cfpr, fpr_sum = load_data()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": NAVY,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Realized FPR across all 6 contrasts (full_qc, 5-session equal mean)
    ax = axes[0, 0]
    by_sc = defaultdict(list)
    for r in cfpr:
        if r["session"] == "session_macro" and r["qc"] == "full_qc" and r["contrast"] != "pooled":
            by_sc[r["score"]].append((float(r["contrast"]), float(r["fpr"]) * 100.0))
    for sc, label, col, mk, ls in SCORE_META:
        pts = sorted(by_sc[sc])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.8, label=label)
    ax.axhline(5.0, color=CRIMSON, linestyle=":", linewidth=1.3, label="Nominal 5% calibration")
    ax.set_xscale("log")
    ax.set_xticks([0.04, 0.08, 0.16, 0.32, 0.64, 1.0])
    ax.set_xticklabels(["0.04", "0.08", "0.16", "0.32", "0.64", "1.0"])
    ax.set_ylim(-0.5, 16.0)
    ax.set_xlabel("Held-out drifting grating contrast", fontsize=10, fontweight="bold")
    ax.set_ylabel("Realized false-positive rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("A. Contrast-Stratified Calibration (5 Allen VISp Sessions)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linestyle="-", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    # Panel B: Pareto frontier — Contrast Flatness (lower is better) vs Exact-Matched TPR@cal95 (higher is better)
    ax = axes[0, 1]
    flat_map = {}
    for r in fpr_sum:
        if r["session"] == "session_macro" and r["qc"] == "full_qc":
            flat_map[r["score"]] = float(r["fpr_flatness"]) * 100.0

    ood_macro = defaultdict(lambda: {"auroc": [], "tpr": []})
    for r in saved["pooled"]["ood"]:
        if r["session"] == "session_macro" and r["qc"] == "full_qc" and r["subset"] == "exact_contrast=1+spikes":
            if r["auroc"] is not None:
                ood_macro[r["score"]]["auroc"].append(float(r["auroc"]))
            if r["tpr"] is not None:
                ood_macro[r["score"]]["tpr"].append(float(r["tpr"]) * 100.0)

    pareto_scores = [
        ("raw_residual", "Raw count", SLATE, "o", (6, -12)),
        ("poisson_z_residual", "Poisson-z", BLUE, "s", (7, 4)),
        ("anscombe_residual", "Anscombe (sqrt)", TEAL, "D", (14, -14)),
        ("rate_conditioned_quantile_raw", "Rate-q95 raw", CORAL, "P", (10, -4)),
        ("rate_conditioned_quantile_anscombe", "Rate-q95 Anscombe", GOLD, "^", (-130, 8)),
        ("anscombe_residual_centered", "Centered Anscombe", "#7C3AED", "v", (7, -4)),
    ]
    for sc, label, col, mk, offset in pareto_scores:
        x = flat_map[sc]
        y = float(np.mean(ood_macro[sc]["tpr"]))
        au = float(np.mean(ood_macro[sc]["auroc"]))
        ax.scatter([x], [y], color=col, marker=mk, s=110, zorder=5, edgecolor="white", linewidth=1.1)
        ax.annotate(
            f"{label}\n(AUROC {au:.3f})",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            color=NAVY,
            fontweight="semibold",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8) if abs(offset[0]) > 40 else None,
        )
    ax.annotate("Ideal: flat & high power", xy=(4.5, 76.0), fontsize=8.5, color=TEAL, style="italic")
    ax.set_xlim(4.0, 14.2)
    ax.set_ylim(28.0, 80.0)
    ax.set_xlabel("Contrast FPR flatness: max − min across 6 contrasts (pp, lower is better)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Matched OOD TPR at calibrated 5% FPR (%)", fontsize=10, fontweight="bold")
    ax.set_title("B. Calibration–Power Pareto Frontier (exact c=1 & spike-matched)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Macro OOD AUROC across all 3 matching regimes (All, exact_spikes, exact_c=1+spikes) + scalar E/PV
    ax = axes[1, 0]
    regimes = [
        ("all", "All trials\n(n=62k)"),
        ("exact_spikes", "Exact spikes\n(n=6,237)"),
        ("exact_contrast=1+spikes", "Exact c=1+spikes\n(n=735)"),
    ]
    bar_scores = [
        ("raw_residual", "Raw count", SLATE),
        ("poisson_z_residual", "Poisson-z", BLUE),
        ("anscombe_residual", "Anscombe", TEAL),
        ("rate_conditioned_quantile_anscombe", "Rate-q95 Ans.", GOLD),
        ("scalar_epv_high", "Scalar E/PV (2 PV sess.)", CORAL),
    ]
    x_pos = np.arange(len(regimes))
    width = 0.155
    for idx, (sc, label, col) in enumerate(bar_scores):
        vals = []
        for reg, _ in regimes:
            sess_key = "tagged_PV_sessions_macro" if sc.startswith("scalar_") else "session_macro"
            rows = [
                float(r["auroc"])
                for r in saved["pooled"]["ood"]
                if r["session"] == sess_key and r["qc"] == "full_qc" and r["subset"] == reg and r["score"] == sc and r["auroc"] is not None
            ]
            vals.append(float(np.mean(rows)))
        bars = ax.bar(x_pos + (idx - 2) * width, vals, width=width * 0.92, color=col, label=label, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=NAVY)
    ax.axhline(0.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=9.2, fontweight="semibold")
    ax.set_ylim(0.40, 1.15)
    ax.set_ylabel("Macro OOD AUROC across visual classes", fontsize=10, fontweight="bold")
    ax.set_title("C. Subspace Detectors Dominate Optotagged E/PV Across All Regimes", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="upper left", ncol=3)

    # Panel D: Allen QC Robustness Audit (full_qc vs strict good_only)
    ax = axes[1, 1]
    audit_items = [
        ("Raw\n(exact spikes)", "raw_residual", "exact_spikes", "auroc"),
        ("Anscombe\n(exact spikes)", "anscombe_residual", "exact_spikes", "auroc"),
        ("Raw\n(c=1+spikes)", "raw_residual", "exact_contrast=1+spikes", "auroc"),
        ("Anscombe\n(c=1+spikes)", "anscombe_residual", "exact_contrast=1+spikes", "auroc"),
        ("Poisson-z\n(c=1+spikes)", "poisson_z_residual", "exact_contrast=1+spikes", "auroc"),
    ]
    xa = np.arange(len(audit_items))
    w2 = 0.34
    full_vals, good_vals = [], []
    for _, sc, reg, _ in audit_items:
        for qc, dst in [("full_qc", full_vals), ("good_only", good_vals)]:
            rows = [
                float(r["auroc"])
                for r in saved["pooled"]["ood"]
                if r["session"] == "session_macro" and r["qc"] == qc and r["subset"] == reg and r["score"] == sc and r["auroc"] is not None
            ]
            dst.append(float(np.mean(rows)))
    b1 = ax.bar(xa - w2 / 2, full_vals, width=w2, color=NAVY, label="Standard QC (full_qc)")
    b2 = ax.bar(xa + w2 / 2, good_vals, width=w2, color=TEAL, label="Strict Allen quality == 'good'")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=NAVY)
    ax.set_xticks(xa)
    ax.set_xticklabels([x[0] for x in audit_items], fontsize=8.6, fontweight="semibold")
    ax.set_ylim(0.80, 1.02)
    ax.set_ylabel("Macro OOD AUROC", fontsize=10, fontweight="bold")
    ax.set_title("D. Allen Unit-Quality Audit: Findings Hold Under Strict 'good' Filter", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4, loc="lower right")

    fig.suptitle(
        "Wave-3 BioHPC Exp 8 · Variance-Stabilized Subspace OOD Calibration on Real Optotagged Mouse V1 (Allen VISp)",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {OUT.with_suffix('.png')} and {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
