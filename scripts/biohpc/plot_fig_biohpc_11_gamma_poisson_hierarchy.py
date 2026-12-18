"""Figure 11. Gamma-Poisson scale-mixture OOD calibration & 8-area mouse visual hierarchy (Wave 4 Exp 11)."""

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
DATA = ROOT / "data/biohpc/exp11"
OUT = ROOT / "figures/biohpc/fig_biohpc_11_gamma_poisson_hierarchy"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
PLUM = "#7C3AED"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp11_gamma_poisson_hierarchy_results.json").read_text())
    with (DATA / "exp11_visp_nb_calibration.csv").open(newline="") as f:
        cal_rows = list(csv.DictReader(f))
    with (DATA / "exp11_visp_nb_ood.csv").open(newline="") as f:
        ood_rows = list(csv.DictReader(f))
    with (DATA / "exp11_hierarchy_summary.csv").open(newline="") as f:
        h_rows = list(csv.DictReader(f))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": NAVY,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: VISp Contrast-Stratified FPR — Raw vs Poisson-z vs NB-z Pop vs NB-z EB (good_only & full_qc)
    ax = axes[0, 0]
    by_sc = defaultdict(list)
    for r in cal_rows:
        if r["session"] == "session_macro" and r["qc"] == "full_qc" and r["contrast"] != "pooled":
            by_sc[r["score"]].append((float(r["contrast"]), float(r["fpr"]) * 100.0))
    styles = [
        ("raw_residual", "Raw count (tilt 12.3 pp)", SLATE, "o", "--"),
        ("poisson_z_residual", "Poisson-z (tilt 5.7 pp)", BLUE, "s", "-"),
        ("nb_z_pop_residual", "NB-z pop φ=0.165 (4.0 pp)", TEAL, "D", "-"),
        ("nb_z_eb_residual", "NB-z EB shrunk (4.1 pp; 4.0 good)", PLUM, "^", "-"),
        ("rate_conditioned_quantile_nb_vs", "Rate-q95 NB-asinh (9.7 pp)", GOLD, "v", ":"),
    ]
    for sc, lab, col, mk, ls in styles:
        pts = sorted(by_sc[sc])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.6, label=lab)
    ax.axhline(5.0, color=CRIMSON, linestyle=":", linewidth=1.3, label="Nominal 5% calibration")
    ax.set_xscale("log")
    ax.set_xticks([0.04, 0.08, 0.16, 0.32, 0.64, 1.0])
    ax.set_xticklabels(["0.04", "0.08", "0.16", "0.32", "0.64", "1.0"])
    ax.set_ylim(-0.5, 16.0)
    ax.set_xlabel("Held-out drifting grating contrast", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Realized false-positive rate (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. VISp Gamma–Poisson Calibration Cuts Tilt 3× (Fano=1.86, α=6.07)", fontsize=10.7, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper right")

    # Panel B: VISp Trade-off — Null Contrast Flatness vs Exact-Matched OOD AUROC & Calibrated TPR
    ax = axes[0, 1]
    flat_map = {
        r["score"]: float(r["fpr_flatness"]) * 100.0
        for r in cal_rows if r["session"] == "session_macro" and r["qc"] == "full_qc" and r["contrast"] == "pooled"
    }
    ood_acc = defaultdict(lambda: {"au": [], "tp": []})
    for r in ood_rows:
        if r["session"] == "session_macro" and r["qc"] == "full_qc" and r["subset"] == "exact_contrast=1+spikes":
            if r["auroc"]:
                ood_acc[r["score"]]["au"].append(float(r["auroc"]))
            if r["tpr"]:
                ood_acc[r["score"]]["tp"].append(float(r["tpr"]) * 100.0)
    pts_b = [
        ("nb_z_eb_residual", "NB-z EB\n(flat 4.1 pp, AUROC 0.681)", PLUM, "^", (10, -8)),
        ("poisson_z_residual", "Poisson-z\n(5.7 pp, AUROC 0.937)", BLUE, "s", (10, -4)),
        ("rate_conditioned_quantile_nb_vs", "Rate-q95 NB-asinh\n(9.7 pp, AUROC 0.953)", GOLD, "v", (-128, 6)),
        ("anscombe_residual", "Anscombe (sqrt)\n(11.0 pp, AUROC 0.971)", TEAL, "D", (-128, -26)),
        ("raw_residual", "Raw count\n(12.3 pp, AUROC 0.956)", SLATE, "o", (-112, -16)),
    ]
    for sc, lab, col, mk, off in pts_b:
        x = flat_map[sc]
        y = float(np.mean(ood_acc[sc]["tp"]))
        ax.scatter([x], [y], color=col, marker=mk, s=115, zorder=5, edgecolor="white", linewidth=1.1)
        ax.annotate(
            lab, xy=(x, y), xytext=off, textcoords="offset points",
            fontsize=7.9, color=NAVY, fontweight="semibold",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75) if abs(off[0]) > 40 else None,
        )
    ax.set_xlim(3.2, 13.8)
    ax.set_ylim(25, 82)
    ax.set_xlabel("Contrast FPR flatness: max − min across 6 contrasts (pp, lower is better)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Exact c=1 & spike-matched OOD TPR@5%FPR (%)", fontsize=9.6, fontweight="bold")
    ax.set_title("B. Quadratic Variance Standardization Flattens Null But Attenuates OOD", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: 8-Area Visual Hierarchy — Subspace OOD AUROC Climbs From Thalamus to Higher Cortex
    ax = axes[1, 0]
    full_h = sorted([r for r in h_rows if r["mode"] == "full"], key=lambda x: float(x["hierarchy_score"]))
    match_h = sorted([r for r in h_rows if r["mode"] == "matched"], key=lambda x: float(x["hierarchy_score"]))
    xs_f = [float(r["hierarchy_score"]) for r in full_h]
    ax.plot(xs_f, [float(r["anscombe_residual_exact_contrast=1+spikes_auroc"]) for r in full_h],
            color=TEAL, marker="D", linewidth=2.2, markersize=6.5, label="Anscombe c=1+spikes (full units)")
    ax.plot(xs_f, [float(r["nb_vs_residual_exact_contrast=1+spikes_auroc"]) for r in full_h],
            color=BLUE, marker="s", linewidth=2.1, markersize=6.0, linestyle="--", label="NB-asinh c=1+spikes (full, ρ=+0.786, p=0.028)")
    ax.plot([float(r["hierarchy_score"]) for r in match_h], [float(r["anscombe_residual_all_auroc"]) for r in match_h],
            color=CORAL, marker="o", linewidth=2.1, markersize=6.0, label="Anscombe all trials (N=50 matched)")
    ax.plot([float(r["hierarchy_score"]) for r in match_h], [float(r["nb_vs_residual_all_auroc"]) for r in match_h],
            color=PLUM, marker="^", linewidth=1.8, markersize=5.6, linestyle=":", label="NB-asinh all trials (N=50 matched, ρ=+0.714)")
    offsets_c = {
        "LGd": (-4, 9), "VISp": (-10, 9), "VISl": (-18, 9), "VISrl": (8, -6),
        "LP": (8, -12), "VISal": (-16, 9), "VISpm": (-10, 9), "VISam": (-26, -16),
    }
    for r in full_h:
        ar = r["area"]
        hx = float(r["hierarchy_score"])
        hy = float(r["anscombe_residual_exact_contrast=1+spikes_auroc"])
        dx, dy = offsets_c.get(ar, (4, 6))
        ax.annotate(ar, xy=(hx, hy), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.2, fontweight="bold", color=CRIMSON if ar in ("LGd", "LP") else NAVY)
    ax.set_xlim(-0.60, 0.54)
    ax.set_ylim(0.60, 1.03)
    ax.set_xlabel("Siegle et al. (2021) anatomical hierarchy score (Thalamus → Cortex)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Macro OOD AUROC across visual classes", fontsize=9.8, fontweight="bold")
    ax.set_title("C. Subspace OOD Resonance Climbs Up the 8-Area Visual Hierarchy", fontsize=10.7, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5, loc="lower right")

    # Panel D: N=50 Count-Matched Bar Comparison Across All 8 Areas (Calibration Flatness & Overdispersion)
    ax = axes[1, 1]
    areas = [r["area"] for r in match_h]
    x = np.arange(len(areas))
    w = 0.36
    raw_f = [float(r["raw_residual_fpr_flatness"]) * 100.0 for r in match_h]
    nb_f = [float(r["nb_z_eb_residual_fpr_flatness"]) * 100.0 for r in match_h]
    fano = [float(r["mean_fano"]) for r in match_h]
    b1 = ax.bar(x - w / 2, raw_f, width=w, color=SLATE, label="Raw count tilt (pp, N=50)")
    b2 = ax.bar(x + w / 2, nb_f, width=w, color=TEAL, label="NB-z EB tilt (pp, N=50)")
    for b, v in zip(b2, nb_f):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n(F={fn:.2f})" for a, fn in zip(areas, fano)], fontsize=8.0, fontweight="semibold")
    ax.set_ylim(0, 16.5)
    ax.set_ylabel("Contrast FPR flatness across 6 contrasts (pp)", fontsize=9.6, fontweight="bold")
    ax.set_title("D. Count-Matched (N=50) Tilt Collapse & Fano Factor Across 8 Areas", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Wave-4 BioHPC Exp 11 · Gamma–Poisson Calibration Trade-Off & 8-Area Visual Cortical Hierarchy (5 Allen NWB Sessions)",
        fontsize=12.6,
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
