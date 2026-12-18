"""Figure 9. MEC 60 ms foraging peak dissection: theta-phase replay & anti-persistent sweeps (Wave 3 Exp 9)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp9"
OUT = ROOT / "figures/biohpc/fig_biohpc_9_mec_theta_vs_momentum"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp9_mec_theta_vs_momentum_results.json").read_text())
    curves = defaultdict(list)
    for row in d["summary"]["equal_rat_curves"]:
        curves[(row["epoch"], row["state"])].append(row)
    for k in curves:
        curves[k].sort(key=lambda r: r["lag_ms"])

    eq_map = {(r["epoch"], r["state"]): r for r in d["summary"]["equal_rat"]}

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

    # Panel A: High-speed foraging — Path-only excess vs Theta-phase-conditioned excess & replay controls
    ax = axes[0, 0]
    hi = curves[("open_field_1", "high")]
    lags = [r["lag_ms"] for r in hi]
    half_T = hi[0]["total_half_period_ms"]
    ax.plot(lags, [r["excess_cm2"] for r in hi], color=NAVY, marker="o", linewidth=2.4, markersize=6, label="Path-only excess (Obs − Path replay)")
    ax.plot(lags, [r["theta_excess_cm2"] for r in hi], color=TEAL, marker="D", linewidth=2.2, markersize=5.5, linestyle="--", label="Theta-phase excess (95.5% retained at 60 ms)")
    ax.plot(lags, [r["theta_replay_cm2"] - r["replay_cm2"] for r in hi], color=CORAL, marker="s", linewidth=1.8, markersize=5, label="Independent theta-phase contribution (+1.12 cm² at 60 ms)")
    ax.axvline(half_T, color=CRIMSON, linestyle=":", linewidth=1.6, label=f"Population 1/(2 f_θ) = {half_T:.1f} ms")
    ax.axvspan(55, 65, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.annotate("60 ms peak\n(25.1 → 24.0 cm²)", xy=(60, 25.1), xytext=(11, 27.2),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1), fontsize=8.4, fontweight="semibold")
    ax.annotate("160 ms 2nd\nrebound peak", xy=(160, 18.6), xytext=(178, 19.6),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.2, color=TEAL, fontweight="semibold")
    ax.set_xlim(5, 248)
    ax.set_ylim(-2.5, 33.5)
    ax.set_xlabel("Lag Δ (ms)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Cross-split shared displacement excess (cm²)", fontsize=10, fontweight="bold")
    ax.set_title("A. Fast Foraging (45.4 cm/s): Independent Theta Replay Removes < 5%", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper right")

    # Panel B: Speed gating — High vs Mid vs Low vs Immobile vs Tracked-Zero Sleep
    ax = axes[0, 1]
    state_styles = [
        (("open_field_1", "high"), "Fast foraging (45.4 cm/s)", CRIMSON, "o", "-"),
        (("open_field_1", "mid"), "Moderate speed (14.3 cm/s)", CORAL, "s", "-"),
        (("open_field_1", "low"), "Slow speed (2.4 cm/s)", GOLD, "^", "-"),
        (("open_field_1", "immobile"), "Immobile (<2.5 cm/s)", BLUE, "D", "--"),
        (("sleep_box_1", "tracked_zero"), "Sleep box (0.0 cm/s, obs.)", SLATE, "v", ":"),
    ]
    for key, label, col, mk, ls in state_styles:
        rows = curves[key]
        xs = [r["lag_ms"] for r in rows]
        field = "observed_cm2" if key[0] == "sleep_box_1" else "excess_cm2"
        ys = [r[field] for r in rows]
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.2, label=label)
    ax.axvline(half_T, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.7)
    ax.set_xlim(5, 248)
    ax.set_ylim(0, 28.0)
    ax.set_xlabel("Lag Δ (ms)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Shared displacement excess / sleep obs. (cm²)", fontsize=10, fontweight="bold")
    ax.set_title("B. Speed-Gated Transition: Sharp 60 ms Oscillation Vanishes at Rest", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    # Panel C: Signed Adjacent-Increment Velocity Autocorrelation (Momentum > 0 vs Rebound < 0)
    ax = axes[1, 0]
    adj_styles = [
        (("open_field_1", "high"), "Fast foraging (observed)", CRIMSON, "o", "-"),
        (("open_field_1", "mid"), "Moderate speed (observed)", CORAL, "s", "-"),
        (("open_field_1", "immobile"), "Immobile (observed)", BLUE, "D", "--"),
        (("sleep_box_1", "tracked_zero"), "Sleep box (tracked zero)", SLATE, "v", ":"),
    ]
    for key, label, col, mk, ls in adj_styles:
        rows = [r for r in curves[key] if r.get("observed_residual_signed_corr") is not None]
        xs = [r["lag_ms"] for r in rows]
        ys = [r["observed_residual_signed_corr"] for r in rows]
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=5.8, label=label)
    # Plot high-speed theta-phase replay control
    hi_adj = [r for r in hi if r.get("theta_replay_residual_signed_corr") is not None]
    ax.plot(
        [r["lag_ms"] for r in hi_adj],
        [r["theta_replay_residual_signed_corr"] for r in hi_adj],
        color=TEAL, marker="^", linestyle="-.", linewidth=1.8, markersize=5.2,
        label="Fast theta-phase replay (independent null)",
    )
    ax.axhline(0.0, color=NAVY, linewidth=1.1)
    ax.axhspan(0.0, 0.022, color="#ECFDF5", alpha=0.5, zorder=0)
    ax.axhspan(-0.048, 0.0, color="#FEF2F2", alpha=0.45, zorder=0)
    ax.text(72, 0.016, "Ballistic T*G momentum zone (> 0)", fontsize=8.3, color="#065F46", fontweight="semibold")
    ax.text(72, -0.043, "Anti-persistent sweep/rebound zone (< 0)", fontsize=8.3, color="#991B1B", fontweight="semibold")
    ax.set_xlim(15, 126)
    ax.set_ylim(-0.048, 0.022)
    ax.set_xlabel("Adjacent step duration δ (ms)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Cross-split residual velocity correlation r(Δ₁, Δ₂)", fontsize=9.8, fontweight="bold")
    ax.set_title("C. Negative Velocity Autocorrelation Rules Out Unbounded Momentum", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="lower left")

    # Panel D: Summary Across Speed Strata — 240/120 ms Ratio & Peak Lag Shift
    ax = axes[1, 1]
    states = [
        ("high", "Fast\n(45 cm/s)"),
        ("mid", "Mid\n(14 cm/s)"),
        ("low", "Low\n(2.4 cm/s)"),
        ("immobile", "Immobile\n(1.0 cm/s)"),
        ("immobile_strict", "Strict immob.\n(0.7 cm/s)"),
    ]
    xs = np.arange(len(states))
    w = 0.34
    r_path = [eq_map[("open_field_1", st)]["excess_ratio240_120"] for st, _ in states]
    r_theta = [eq_map[("open_field_1", st)]["theta_excess_ratio240_120"] for st, _ in states]
    peaks = [int(eq_map[("open_field_1", st)]["excess_peak_ms"]) for st, _ in states]

    b1 = ax.bar(xs - w / 2, r_path, width=w, color=NAVY, label="Path-only excess 240/120 ratio")
    b2 = ax.bar(xs + w / 2, r_theta, width=w, color=TEAL, label="Theta-phase excess 240/120 ratio")
    for idx, (rp, rt, pk) in enumerate(zip(r_path, r_theta, peaks)):
        ax.text(idx - w / 2, rp + 0.025, f"{rp:.2f}", ha="center", va="bottom", fontsize=7.8, color=NAVY)
        ax.text(idx + w / 2, rt + 0.025, f"{rt:.2f}", ha="center", va="bottom", fontsize=7.8, color=TEAL)
        ax.text(idx, max(rp, rt) + 0.11, f"peak {pk} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CRIMSON if pk <= 80 else SLATE)
    ax.axhline(1.0, color=SLATE, linestyle="--", linewidth=1.0, label="Flat plateau (ratio = 1.0)")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in states], fontsize=8.8, fontweight="semibold")
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Excess displacement ratio (240 ms / 120 ms)", fontsize=10, fontweight="bold")
    ax.set_title("D. 240/120 Ratio & Peak Lag by Speed (3 Rats, 9 Modules)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="upper left")

    fig.suptitle(
        "Wave-3 BioHPC Exp 9 · Real Gardner MEC 60 ms Peak Is a Collective, Speed-Gated Reversing Sweep (Not Ballistic Momentum)",
        fontsize=12.8,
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
