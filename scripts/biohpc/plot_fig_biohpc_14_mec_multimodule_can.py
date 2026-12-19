"""Figure 14. Real Simultaneous Multi-Module MEC Locking, Open-Field Turn Control & 2D Grid CAN Pacing (Wave 5 Exp 14)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp14"
OUT = ROOT / "figures/biohpc/fig_biohpc_14_mec_multimodule_can"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp14_mec_multimodule_results.json").read_text())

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

    # Panel A: Simultaneous Cross-Module Phase Locking (PLV || and PLV perp) + 7 Pair Points
    ax = fig.add_subplot(gs[0, 0])
    eq_lock = {(r["state"], r["control"]): r for r in d["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "locking"}
    unit_lock = [r for r in d["cross_module"] if r["level"] == "unit" and r["measure"] == "locking" and r["state"] == "high" and r["control"] == "observed"]

    cats = [
        ("high", "observed", "Fast Foraging\n(Observed)"),
        ("running", "observed", "All Running\n(Observed)"),
        ("immobile", "observed", "Immobile\n(<2.5 cm/s)"),
        ("high", "theta_replay", "Theta-Phase\nReplay Null"),
    ]
    x = np.arange(len(cats))
    w = 0.34
    plv_par = [eq_lock[(st, ct)]["plv_parallel"] for st, ct, _ in cats]
    plv_perp = [eq_lock[(st, ct)]["plv_perp"] for st, ct, _ in cats]

    b1 = ax.bar(x - w / 2, plv_par, width=w * 0.92, color=CRIMSON, alpha=0.86, label="Cross-module PLV ∥ (8.16 Hz forward)", zorder=3)
    b2 = ax.bar(x + w / 2, plv_perp, width=w * 0.92, color=BLUE, alpha=0.88, label="Cross-module PLV ⊥ (~4.1 Hz lateral)", zorder=3)
    for b, v in zip(b1, plv_par):
        if v > 0.35:
            ax.text(b.get_x() + b.get_width() / 2, v - 0.025, f"{v:.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="white", zorder=6)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CRIMSON)
    for b, v in zip(b2, plv_perp):
        if v > 0.35:
            ax.text(b.get_x() + b.get_width() / 2, v - 0.025, f"{v:.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="white", zorder=6)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE)

    # Overlay 7 individual simultaneous pairs on Fast Foraging
    rng = np.random.default_rng(7)
    ax.scatter(np.full(len(unit_lock), -w / 2) + rng.uniform(-0.06, 0.06, len(unit_lock)),
               [r["plv_parallel"] for r in unit_lock], color="#7F1D1D", s=22, zorder=5, alpha=0.85)
    ax.scatter(np.full(len(unit_lock), +w / 2) + rng.uniform(-0.06, 0.06, len(unit_lock)),
               [r["plv_perp"] for r in unit_lock], color="#1E3A8A", s=22, zorder=5, alpha=0.85, label="7 simultaneous pairs (max 0.821)")

    ax.annotate("8.4× above\nθ-replay null", xy=(0 + w / 2, 0.611), xytext=(1.55, 0.72),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=8.0, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cats], fontsize=8.5, fontweight="semibold")
    ax.set_ylim(0, 0.94)
    ax.set_ylabel("Zero-shared-neuron cross-module PLV", fontsize=9.4, fontweight="bold")
    ax.set_title("A. Global SE(2) Sweep: Both Axes Phase-Lock Across Grid Modules", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5, loc="upper right")

    # Panel B: Clean 2-Subpanel Split — Top: Cross-Module Increment Lag (3.96x), Bottom: Cross-Module 2-Theta Rebound (3.35x)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.28, height_ratios=[1.15, 0.85])
    ax_b1 = fig.add_subplot(gs_b[0])
    inc_hi = sorted([r for r in d["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "increment" and r["state"] == "high" and r["control"] == "theta_excess"], key=lambda r: r["lag_ms"])
    lags = [r["lag_ms"] for r in inc_hi]
    par_c = [r["cov_parallel_cm2"] for r in inc_hi]
    perp_c = [r["cov_perp_cm2"] for r in inc_hi]

    ax_b1.plot(lags, par_c, color=CRIMSON, marker="o", linewidth=2.2, markersize=4.8, label="∥ excess (60 ms peak, 4.0× dip at 120 ms)")
    ax_b1.plot(lags, perp_c, color=BLUE, marker="s", linewidth=2.2, markersize=4.8, label="⊥ excess (120 ms peak = 3.96× ∥)")
    ax_b1.axvline(60, color=CRIMSON, linestyle=":", linewidth=1.0, alpha=0.6)
    ax_b1.axvline(120, color=BLUE, linestyle=":", linewidth=1.0, alpha=0.6)
    ax_b1.annotate("3.96× split\n(54.6 vs 13.8)", xy=(120, 54.6), xytext=(158, 49.0),
                   arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0), fontsize=7.6, fontweight="bold", color=BLUE)
    ax_b1.set_xlim(0, 252)
    ax_b1.set_ylim(0, 74)
    ax_b1.set_ylabel("Excess (cm²)", fontsize=8.6, fontweight="bold")
    ax_b1.set_title("B. Disjoint Modules Sharpen Two-Axis Split (3.96×) & 2θ Rebound (3.35×)", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax_b1.grid(True, color=GRID, linewidth=0.5)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0, loc="upper left")

    ax_b2 = fig.add_subplot(gs_b[1])
    cyc_hi = sorted([r for r in d["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "high" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    cyc_nu = sorted([r for r in d["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "high" and r["control"] == "theta_replay"], key=lambda r: r["lag_ms"])
    cyc_im = sorted([r for r in d["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "immobile" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    cl = [r["lag_ms"] for r in cyc_hi]
    ax_b2.plot(cl, [r["r_ab_perp"] for r in cyc_hi], color=TEAL, marker="D", linewidth=2.1, markersize=5.0, label="Fast observed (0.048→0.162 = 3.35×)")
    ax_b2.plot(cl, [r["r_ab_perp"] for r in cyc_nu], color=GOLD, linestyle="--", linewidth=1.6, label="θ-replay null (monotone)")
    ax_b2.plot(cl, [r["r_ab_perp"] for r in cyc_im], color=SLATE, linestyle=":", linewidth=1.6, label="Immobile (flat)")
    ax_b2.set_xlim(-8, 252)
    ax_b2.set_ylim(0.0, 0.42)
    ax_b2.set_xticks([0, 60, 120, 180, 240])
    ax_b2.set_xlabel("Lag Δ (ms)", fontsize=9.2, fontweight="bold")
    ax_b2.set_ylabel("r(e⊥A, e⊥B)", fontsize=8.6, fontweight="bold")
    ax_b2.grid(True, color=GRID, linewidth=0.5)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0, loc="upper right")

    # Panel C: Open-Field Future Turn-Curvature Prediction Control (Honest Refutation of Positive Same-Side Bias)
    ax = fig.add_subplot(gs[1, 0])
    tp = {(r["kind"], r["frame"], r["state"], r["control"], r["stratum"], int(r["tau_ms"])): r for r in d["turn_prediction"]}
    taus = [60, 100, 150, 200, 300, 400]

    mov_part = [tp[("consensus", "movement", "high", "observed", "all", t)]["partial_r"] for t in taus]
    mov_null = [tp[("consensus", "movement", "high", "theta_replay", "all", t)]["partial_r"] for t in taus]
    az_raw = [tp[("consensus", "azimuth", "high", "observed", "all", t)]["raw_r"] for t in taus]
    az_part = [tp[("consensus", "azimuth", "high", "observed", "all", t)]["partial_r"] for t in taus]

    ax.axhline(0.0, color=NAVY, linewidth=1.1)
    ax.plot(taus, az_raw, color=GOLD, marker="^", linestyle="--", linewidth=1.9, markersize=5.5, label="Azimuth raw r (confounded by past inertia +0.16..0.31)")
    ax.plot(taus, mov_null, color=SLATE, marker="s", linestyle=":", linewidth=1.8, markersize=5.0, label="Movement θ-replay null (≈ 0.00)")
    ax.plot(taus, az_part, color=TEAL, marker="D", linewidth=2.1, markersize=5.5, label="Azimuth partial r (past-controlled: −0.01 to −0.06)")
    ax.plot(taus, mov_part, color=CRIMSON, marker="o", linewidth=2.3, markersize=6.0, label="Movement partial r (−0.055 at 200 ms; 7/7 pairs p≤0.05)")

    ax.text(
        0.02, 0.05,
        "Falsification takeaway (open field, no binary choice):\n"
        "• No positive same-side turn bias once past curvature is controlled\n"
        "• Movement-frame partial r is consistently negative (−0.055; outer-tangent inertia)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )
    ax.set_xlim(45, 415)
    ax.set_ylim(-0.125, 0.135)
    ax.set_xlabel("Future turning horizon τ (ms after neural window)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Lateral sweep vs future turn r(e⊥, Δθ)", fontsize=9.3, fontweight="bold")
    ax.set_title("C. Behavioral Control: Open-Field Sweeps Do Not Predict Same-Side Turns", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2, loc="upper right")

    # Panel D: Biophysical 2D Toroidal E-PV-SOM Grid CAN Mechanism & 6/8/10 Hz Pacing Prediction
    ax = fig.add_subplot(gs[1, 1])
    pc = {(r["g_adapt"], float(r["theta_hz"])): r for r in d["pacing_comparison"]}
    hzs = [6.0, 8.0, 10.0]
    ad_pk = [pc[(0.078, f)]["mean_peak_hz"] for f in hzs]
    ad_sd = [pc[(0.078, f)]["sd_peak_hz"] for f in hzs]
    ad_fr = [pc[(0.078, f)]["lateral_peak_fraction"] for f in hzs]
    ab_pk = [pc[(0.0, f)]["mean_peak_hz"] for f in hzs]
    ab_sd = [pc[(0.0, f)]["sd_peak_hz"] for f in hzs]

    ax.plot([5.5, 10.5], [2.75, 5.25], color=BLUE, linestyle="--", linewidth=1.4, alpha=0.75, label="Pure subharmonic f_θ / 2 prediction")
    ax.axhline(4.0, color=GOLD, linestyle=":", linewidth=1.5, alpha=0.85, label="Fixed 4 Hz intrinsic adaptation floor")
    ax.errorbar(hzs, ad_pk, yerr=ad_sd, color=TEAL, marker="D", linewidth=2.4, markersize=7.5, capsize=4.0, label="Adaptive 2D CAN (g=0.078): reproduces all 4 Exp 10 curves")
    ax.errorbar(hzs, ab_pk, yerr=ab_sd, color=SLATE, marker="x", linestyle="-.", linewidth=1.9, markersize=7.0, capsize=3.5, label="Non-adaptive ablation (g=0): no alternation (rebound −0.058)")

    for f, pk, fr in zip(hzs, ad_pk, ad_fr):
        xoff, yoff = (0, 24) if f == 6.0 else ((18, -24) if f == 8.0 else (0, 14))
        ax.annotate(f"{pk:.2f} Hz\n(frac={fr:.2f})", xy=(f, pk), xytext=(xoff, yoff), textcoords="offset points",
                    ha="center", fontsize=7.8, fontweight="bold", color=TEAL)

    ax.text(
        0.02, 0.96,
        "Wet-lab medial-septum pacing test:\n"
        "• 8→10 Hz locks to f_θ/2 (4.00→4.97 Hz)\n"
        "• 8→6 Hz hits ~4 Hz floor & weakens 2.6×",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#6EE7B7"),
    )
    ax.set_xticks(hzs)
    ax.set_xticklabels(["6 Hz\n(Slowed θ)", "8 Hz\n(Natural θ)", "10 Hz\n(Accelerated θ)"], fontsize=8.6, fontweight="semibold")
    ax.set_xlim(5.3, 10.7)
    ax.set_ylim(-0.3, 6.5)
    ax.set_ylabel("Lateral sweep cross-spectral peak (Hz)", fontsize=9.3, fontweight="bold")
    ax.set_title("D. 2D Toroidal E–PV–SOM Grid CAN: Hybrid Subharmonic Pacing Law", fontsize=10.1, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2, loc="lower right")

    fig.suptitle(
        "Wave-5 BioHPC Exp 14 · Simultaneous Multi-Module MEC Locking (7 Pairs), Open-Field Turn Control & 2D Toroidal Grid CAN",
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
