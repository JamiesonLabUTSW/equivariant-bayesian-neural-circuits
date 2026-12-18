"""Figure 10. Two-axis Gardner MEC theta sweeps: 8.16 Hz forward sweeps & 4.1 Hz lateral alternation (Wave 4 Exp 10)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp10"
OUT = ROOT / "figures/biohpc/fig_biohpc_10_mec_heading_sweeps"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp10_mec_heading_sweeps_results.json").read_text())
    eq = d["summary"]["equal_rat"]
    fit = d["bounded_oscillator_fit"]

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

    # Panel A: Heading-Parallel vs Perpendicular Theta-Excess Lag Curves (Fast Foraging 45.4 cm/s)
    ax = axes[0, 0]
    hi_th = sorted([r for r in eq["directional_lag_curves"] if r["state"] == "high" and r["control"] == "theta_excess"], key=lambda r: r["lag_ms"])
    im_th = sorted([r for r in eq["directional_lag_curves"] if r["state"] == "immobile" and r["control"] == "theta_excess"], key=lambda r: r["lag_ms"])
    lags = [r["lag_ms"] for r in hi_th]
    ax.plot(lags, [r["cov_parallel_cm2"] for r in hi_th], color=CRIMSON, marker="o", linewidth=2.4, markersize=6, label="Parallel ∥ (fast 45 cm/s): 60 ms peak, 120 ms collapse")
    ax.plot(lags, [r["cov_perp_cm2"] for r in hi_th], color=BLUE, marker="s", linewidth=2.4, markersize=6, label="Perpendicular ⊥ (fast 45 cm/s): 100–120 ms peak (3.05× ∥)")
    ax.plot(lags, [r["cov_parallel_cm2"] for r in im_th], color=SLATE, marker="^", linewidth=1.6, markersize=4.5, linestyle="--", label="Immobile ∥ & ⊥ null (isotropic)")
    ax.plot(lags, [r["cov_perp_cm2"] for r in im_th], color="#94A3B8", marker="v", linewidth=1.4, markersize=4.2, linestyle=":")
    ax.axvline(61.3, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.65)
    ax.axvline(122.6, color=BLUE, linestyle=":", linewidth=1.2, alpha=0.65)
    ax.annotate("∥ 60 ms peak\n(24.6 cm²)", xy=(60, 24.64), xytext=(12, 28.0),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0), fontsize=8.1, color=CRIMSON, fontweight="semibold")
    ax.annotate("⊥ 100–120 ms peak\n(28.1 vs 9.0 cm² ∥)", xy=(118, 27.5), xytext=(142, 28.4),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0), fontsize=8.1, color=BLUE, fontweight="semibold")
    ax.annotate("∥ 160 ms\nrebound", xy=(160, 21.78), xytext=(186, 22.8),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0), fontsize=8.0, color=CRIMSON, fontweight="semibold")
    ax.set_xlim(5, 248)
    ax.set_ylim(0, 33.5)
    ax.set_xlabel("Lag Δ (ms)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Cross-split theta-excess covariance (cm²)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. Frequency Split: ∥ Sweeps at 8.16 Hz (60/160 ms), ⊥ Peaks at 120 ms", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5, loc="lower right")

    # Panel B: Subset-A Theta-Phase-Locked Forward Sweep & Lateral Fanning Variance
    ax = axes[0, 1]
    ph_hi = sorted([r for r in eq["theta_phase_sweeps"] if r["state"] == "high" and r["control"] == "observed"], key=lambda r: r["phase_bin"])
    ph_rep = sorted([r for r in eq["theta_phase_sweeps"] if r["state"] == "high" and r["control"] == "theta_replay"], key=lambda r: r["phase_bin"])
    ph_im = sorted([r for r in eq["theta_phase_sweeps"] if r["state"] == "immobile" and r["control"] == "observed"], key=lambda r: r["phase_bin"])
    deg = [np.degrees(r["phase_center_rad"]) for r in ph_hi]

    l1 = ax.plot(deg, [r["mean_parallel_b_cm"] for r in ph_hi], color=CRIMSON, marker="o", linewidth=2.1, markersize=5.5, label="Forward sweep e_∥ · Split B (3.74 cm p-p)")
    l2 = ax.plot(deg, [r["mean_parallel_c_cm"] for r in ph_hi], color=CORAL, marker="D", linewidth=1.9, markersize=5.0, linestyle="--", label="Forward sweep e_∥ · Split C (r_BC=0.68)")
    l3 = ax.plot(deg, [r["mean_parallel_cm"] for r in ph_rep], color=SLATE, marker="s", linewidth=1.6, markersize=4.5, linestyle=":", label="Theta-phase replay null (0.15 cm)")
    l4 = ax.plot(deg, [r["mean_parallel_cm"] for r in ph_im], color="#94A3B8", marker="^", linewidth=1.5, markersize=4.2, linestyle="-.", label="Immobile null (0.14 cm)")
    ax.axhline(0, color="#CBD5E1", linewidth=0.9)
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_ylim(-1.2, 4.4)
    ax.set_xlabel("Subset-A population theta phase (deg)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Mean decoded forward offset e_∥ (cm)", fontsize=9.8, fontweight="bold", color=CRIMSON)
    ax.tick_params(axis="y", labelcolor=CRIMSON)

    ax2 = ax.twinx()
    l5 = ax2.plot(deg, [r["shared_perp_cm2"] for r in ph_hi], color=TEAL, marker="v", linewidth=2.1, markersize=5.5, label="Shared lateral var. Cov(e_⊥B, e_⊥C) (+70%)")
    ax2.set_ylabel("Shared lateral variance (cm²)", fontsize=9.6, fontweight="bold", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_ylim(22, 58)
    ax2.spines["top"].set_visible(False)

    ax.set_title("B. 3.74 cm Forward Sweep & +70% Lateral Fanning at Theta Peak", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2, loc="upper left")

    # Panel C: Directional Velocity Autocorrelation (r_∥ vs r_⊥) + Cycle-to-Cycle Lateral Alternation Dip
    ax = axes[1, 0]
    hi_obs = sorted([r for r in eq["directional_lag_curves"] if r["state"] == "high" and r["control"] == "observed" and r.get("r_parallel") is not None], key=lambda r: r["lag_ms"])
    ds = [r["lag_ms"] for r in hi_obs]
    ax.plot(ds, [r["r_parallel"] for r in hi_obs], color=CRIMSON, marker="o", linewidth=2.3, markersize=6, label="Observed r_∥ (trough −0.062 at 60 ms → 0 at 120 ms)")
    ax.plot(ds, [r["r_perp"] for r in hi_obs], color=BLUE, marker="s", linewidth=2.3, markersize=6, label="Observed r_⊥ (deepens to −0.053 at 120 ms)")
    ax.plot(fit["signed_deltas_ms"], fit["oscillator"]["parallel"]["signed_r"], color=CORAL, linestyle="--", linewidth=1.8, label="Bounded oscillator fit r_∥ (R²=0.694)")
    ax.plot(fit["signed_deltas_ms"], fit["oscillator"]["perp"]["signed_r"], color=TEAL, linestyle="--", linewidth=1.8, label="Bounded oscillator fit r_⊥ (R²=0.792)")
    ax.axhline(0, color=NAVY, linewidth=1.0)
    ax.set_xlim(15, 126)
    ax.set_ylim(-0.075, 0.032)
    ax.set_xlabel("Adjacent step duration δ (ms)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Cross-split directional velocity correlation r", fontsize=9.8, fontweight="bold")
    ax.set_title("C. Orthogonal Reversal Timescales: ∥ Reverses at 60 ms, ⊥ at 120 ms", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4, loc="upper right")

    # Panel D: Cycle-to-Cycle Lateral Alternation (60 -> 120 dip -> 240 rebound) & Model R² Comparison
    ax = axes[1, 1]
    ca_hi = sorted([r for r in eq["cycle_alternation"] if r["state"] == "high" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    ca_run = sorted([r for r in eq["cycle_alternation"] if r["state"] == "running" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    ca_im = sorted([r for r in eq["cycle_alternation"] if r["state"] == "immobile" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    ca_rep = sorted([r for r in eq["cycle_alternation"] if r["state"] == "high" and r["control"] == "theta_replay"], key=lambda r: r["lag_ms"])

    xl = [60, 120, 240]
    ax.plot(xl, [r["r_perp"] for r in ca_hi], color=BLUE, marker="o", linewidth=2.5, markersize=7, label="Fast foraging (45 cm/s): 120 ms dip → +40% 240 ms rebound")
    ax.plot(xl, [r["r_perp"] for r in ca_run], color=TEAL, marker="D", linewidth=2.0, markersize=6, linestyle="--", label="All running (≥15 cm/s): 120 ms dip → 240 ms rebound")
    ax.plot(xl, [r["r_perp"] for r in ca_im], color=SLATE, marker="^", linewidth=1.8, markersize=5.5, linestyle=":", label="Immobile (<2.5 cm/s): monotone decay (no alternation)")
    ax.plot(xl, [r["r_perp"] for r in ca_rep], color=GOLD, marker="s", linewidth=1.7, markersize=5.2, linestyle="-.", label="Theta-phase replay null: monotone decay")
    ax.annotate("1-θ cycle dip\n(opposite side:\n+0.0529)", xy=(120, 0.0529), xytext=(78, 0.036),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=8.0, color=BLUE, fontweight="semibold")
    ax.annotate("2-θ rebound\n(same side:\n+0.0740)", xy=(240, 0.0740), xytext=(178, 0.083),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=8.0, color=BLUE, fontweight="semibold")

    # Compact model fit callout box
    ax.text(
        0.98, 0.05,
        f"Joint 2D Model Fit (SSE / R²):\n"
        f"• Bounded restoring osc.: R² = +{fit['oscillator']['r2']:.3f} (SSE 0.34)\n"
        f"• Pure diffusion:         R² = {fit['diffusion']['r2']:.2f} (SSE 2.92)\n"
        f"• Unbounded ballistic:    R² = {fit['ballistic']['r2']:.2f} (SSE 3.85)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.set_xticks([60, 120, 240])
    ax.set_xticklabels(["60 ms\n(0.5 θ)", "120 ms\n(1.0 θ)", "240 ms\n(2.0 θ)"], fontsize=9.0, fontweight="semibold")
    ax.set_xlim(42, 262)
    ax.set_ylim(0.0, 0.118)
    ax.set_ylabel("Cross-split lateral offset corr. r(e_⊥B(t), e_⊥C(t+Δ))", fontsize=9.4, fontweight="bold")
    ax.set_title("D. Cycle-to-Cycle Left–Right Alternation & Bounded Oscillator Fit", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper left")

    fig.suptitle(
        "Wave-4 BioHPC Exp 10 · Real Gardner MEC Exhibits Two-Axis Sweeps: 8.16 Hz Forward Sweeps & 4.1 Hz Left–Right Alternation",
        fontsize=12.4,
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
