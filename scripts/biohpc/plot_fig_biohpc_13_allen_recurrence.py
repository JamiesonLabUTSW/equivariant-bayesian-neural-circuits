"""Figure 13. 15-Session Allen Thalamocortical Step, Spike-Thinned 50 ms Time-Course & Locomotion Modulation (Wave 5 Exp 13)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp13"
OUT = ROOT / "figures/biohpc/fig_biohpc_13_allen_recurrence"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
PURPLE = "#7C3AED"
GRID = "#DCE2E7"

AREAS = ["LGd", "LP", "VISp", "VISl", "VISrl", "VISal", "VISpm", "VISam"]


def main():
    d = json.loads((DATA / "exp13_allen_recurrence_results.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": NAVY,
    })

    fig = plt.figure(figsize=(14.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25, top=0.915, bottom=0.075, left=0.07, right=0.97)

    # Panel A: 15-Session Thalamocortical Step (Full & N=30 Matched, Anscombe c=1+spikes & all)
    ax = fig.add_subplot(gs[0, 0])
    h_map = {(r["qc"], r["mode"], r["detector"], r["subset"], r["area"]): r for r in d["hierarchy"]}
    x = np.arange(len(AREAS))
    w = 0.28

    ax.axvspan(-0.5, 1.5, color="#F1F5F9", alpha=0.85, zorder=0)
    ax.axvline(1.5, color=SLATE, linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(0.5, 1.01, "Thalamus\n(LGd n=8, LP n=13)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=SLATE)
    ax.text(4.5, 1.01, "Visual Cortex (6 areas, n=10–14 sessions)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

    for off, mode, sub, col, lbl in [
        (-w, "full", "exact_contrast=1+spikes", NAVY, "Full pop · c=1+spikes (Δ=+0.190, p=0.0002)"),
        (0.0, "matched_30", "exact_contrast=1+spikes", TEAL, "N=30 matched · c=1+spikes (Δ=+0.222, p=0.0004)"),
        (w, "matched_30", "all", BLUE, "N=30 matched · all trials (Δ=+0.162, p=0.0004)"),
    ]:
        vals = [h_map[("full_qc", mode, "anscombe_residual", sub, a)]["auroc"] for a in AREAS]
        lo = [vals[i] - h_map[("full_qc", mode, "anscombe_residual", sub, a)]["ci_low"] for i, a in enumerate(AREAS)]
        hi = [h_map[("full_qc", mode, "anscombe_residual", sub, a)]["ci_high"] - vals[i] for i, a in enumerate(AREAS)]
        ax.bar(x + off, vals, width=w * 0.92, color=col, alpha=0.88, label=lbl, zorder=3)
        ax.errorbar(x + off, vals, yerr=[lo, hi], fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=2.0, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n(n={h_map[('full_qc','full','anscombe_residual','all',a)]['n_sessions']})" for a in AREAS], fontsize=8.3, fontweight="semibold")
    ax.set_ylim(0.54, 1.19)
    ax.set_ylabel("Out-of-fold Anscombe OOD AUROC", fontsize=9.5, fontweight="bold")
    ax.set_title("A. 15-Session Replication: Sharp Thalamocortical Step (p = 0.0002)", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper left")

    # Panel B: Equal-Duration 50 ms Time-Course (w0_ff -> w1_early -> w2_sust -> w3_late)
    ax = fig.add_subplot(gs[0, 1])
    tc_map = {(r["area"], r["window"], r["matching"], r["detector"], r["subset"]): r for r in d["timecourse"]}
    wins = ["w0_ff", "w1_early", "w2_sust", "w3_late"]
    win_lbls = ["30–80 ms\n(Feedforward)", "80–130 ms\n(Early Rec.)", "130–180 ms\n(Sustained)", "180–230 ms\n(Late)"]
    xw = np.arange(len(wins))

    styles = [
        ("LGd", CRIMSON, "s", "--", "LGd (Thal): peaks 30–80 ms"),
        ("LP", "#EA580C", "^", "--", "LP (Thal): peaks 30–80 ms"),
        ("VISp", NAVY, "o", "-", "VISp (V1): 0.914 at 30–80 ms"),
        ("VISl", BLUE, "o", "-", "VISl: 0.923 → 0.936"),
        ("VISal", TEAL, "D", "-", "VISal: 0.872 → 0.949 (+0.077)"),
        ("VISpm", PURPLE, "v", "-", "VISpm: 0.803 → 0.910 (+0.107)"),
        ("VISam", "#059669", "P", "-", "VISam: 0.846 → 0.954 (+0.108)"),
    ]
    for area, col, mk, ls, lbl in styles:
        ys = [tc_map[(area, wn, "unthinned", "anscombe_residual", "exact_contrast=1+spikes")]["auroc"] for wn in wins]
        ax.plot(xw, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.8, label=lbl)

    ax.axvspan(0.75, 1.25, color="#ECFDF5", alpha=0.8, zorder=0)
    ax.text(1.0, 0.975, "HVA recurrent\nintegration peak", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    ax.set_xticks(xw)
    ax.set_xticklabels(win_lbls, fontsize=8.4, fontweight="semibold")
    ax.set_ylim(0.47, 1.04)
    ax.set_ylabel("50 ms window OOD AUROC (c=1+spikes)", fontsize=9.4, fontweight="bold")
    ax.set_title("B. Equal-Duration 50 ms Wave: Thalamus Peaks Early, HVA Surges 80–130 ms", fontsize=10.1, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.1, loc="lower left", ncol=2)

    # Panel C: Exact Binomial-Thinned (0-Spike-Gap!) w1_early - w0_ff Delta AUROC
    ax = fig.add_subplot(gs[1, 0])
    wc_map = {(r["area"], r["window"], r["matching"], r["detector"], r["subset"]): r for r in d["window_contrasts"]}
    w2 = 0.34
    for off, sub, col, lbl in [
        (-w2 / 2, "all", TEAL, "All trials · binomial-thinned (0 spike gap)"),
        (w2 / 2, "exact_contrast=1+spikes", BLUE, "c=1+spikes · binomial-thinned (0 spike gap)"),
    ]:
        deltas = [wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", sub)]["delta"] for a in AREAS]
        lo = [deltas[i] - wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", sub)]["ci_low"] for i, a in enumerate(AREAS)]
        hi = [wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", sub)]["ci_high"] - deltas[i] for i, a in enumerate(AREAS)]
        pvals = [wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", sub)]["p_sign_flip"] for a in AREAS]
        ax.bar(x + off, deltas, width=w2 * 0.92, color=col, alpha=0.88, label=lbl, zorder=3)
        ax.errorbar(x + off, deltas, yerr=[lo, hi], fmt="none", ecolor="#0F172A", elinewidth=0.95, capsize=2.2, zorder=4)
        for i, (dv, pv, h_err) in enumerate(zip(deltas, pvals, hi)):
            if pv < 0.05:
                star = "***" if pv < 0.001 else ("**" if pv < 0.01 else "*")
                ax.text(x[i] + off, dv + h_err + 0.004, star, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax.axhline(0.0, color=NAVY, linewidth=1.0)
    ax.axvline(1.5, color=SLATE, linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(AREAS, fontsize=8.8, fontweight="semibold")
    ax.set_ylim(-0.10, 0.195)
    ax.set_ylabel("Spike-thinned ΔAUROC (80–130 − 30–80 ms)", fontsize=9.2, fontweight="bold")
    ax.set_title("C. Spike-Count-Matched Sharpening Survives Exact Binomial Thinning", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper left")

    # Panel D: Locomotion State (Stationary vs Running) + Inter-Area Coupling Annotation
    ax = fig.add_subplot(gs[1, 1])
    beh_map = {(r["area"], r["metric"]): r for r in d["behavior"]}
    stat_v = [beh_map[(a, "anscombe_auroc")]["mean_a"] for a in AREAS]
    run_v = [beh_map[(a, "anscombe_auroc")]["mean_b"] for a in AREAS]
    w3 = 0.34
    ax.bar(x - w3 / 2, stat_v, width=w3 * 0.92, color=SLATE, alpha=0.82, label="Stationary (|v| < 2 cm/s)", zorder=3)
    ax.bar(x + w3 / 2, run_v, width=w3 * 0.92, color=CORAL, alpha=0.90, label="Running (|v| ≥ 5 cm/s) — 6/6 cortical areas ↑", zorder=3)
    for i, (sv, rv) in enumerate(zip(stat_v, run_v)):
        diff = rv - sv
        col_t = "#0F766E" if diff > 0.015 else SLATE
        ax.text(x[i] + w3 / 2, rv + 0.008, f"{diff:+.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col_t)

    ax.axvline(1.5, color=SLATE, linestyle="--", linewidth=1.0, alpha=0.65)
    ax.text(
        0.98, 0.05,
        "Inter-area partial r with VISp (count-controlled):\n"
        "• VISp↔LGd drops: +0.108 (ff) → +0.063 (sust)\n"
        "• VISp↔VISl/al/pm rises: +0.08–0.10 → +0.13–0.15\n"
        "  (VISl c=0.08: +0.051 → +0.180, p = 0.0078)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n(n={beh_map[(a,'anscombe_auroc')]['n_sessions']})" for a in AREAS], fontsize=8.3, fontweight="semibold")
    ax.set_ylim(0.62, 1.07)
    ax.set_ylabel("Anscombe OOD AUROC (all trials)", fontsize=9.4, fontweight="bold")
    ax.set_title("D. Locomotion Sharpens All 6 Cortical Areas (J < Jc Intact) & HVA Coupling", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper left")

    fig.suptitle(
        "Wave-5 BioHPC Exp 13 · 15-Session Allen Visual Pathway (n=8 LGd): Thalamocortical Step, Spike-Thinned Recurrence & Locomotion",
        fontsize=12.1,
        fontweight="bold",
        color=NAVY,
        y=0.972,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {OUT.with_suffix('.png')} and {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
