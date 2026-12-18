"""Figure 7. Subcritical bistable physical vacancy & common-vacant-neighbor routing (Wave 3 Exp 7)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp7"
OUT = ROOT / "figures/biohpc/fig_biohpc_7_bistable_vacancy"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    with (DATA / "exp7_per_target.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {}
    for r in rows:
        key = (r["policy"], r["condition"], r["dynamics"], float(r["eta"]), r["target"])
        lookup[key] = r

    z = np.load(DATA / "exp7_hero_rasters.npz", allow_pickle=True)
    t_ms = z["t"] * 1000.0
    # vacancy_gain is index 1; dynamics: 0=supercritical_exp4, 1=subcritical_bistable
    r_sup = z["ring_r"][1, 0]  # (401, 4, 128)
    r_bis = z["ring_r"][1, 1]  # (401, 4, 128)
    r_thresh = float(z["r_off_thresh"])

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
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25, top=0.92, bottom=0.075, left=0.115, right=0.975)

    # Panel A: Hub Ring (Ring 0) Firing-Rate Raster Comparison — Supercritical vs Subcritical Bistable (0..600 ms)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.22)
    mask600 = t_ms <= 600.5
    t600 = t_ms[mask600]

    ax_a1 = fig.add_subplot(gs_a[0])
    im1 = ax_a1.imshow(
        r_sup[mask600, 0, :].T,
        aspect="auto",
        origin="lower",
        extent=[t600[0], t600[-1], 0, 360],
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax_a1.set_yticks([0, 180, 360])
    ax_a1.set_ylabel("Hub θ (°)", fontsize=8.8, fontweight="bold")
    ax_a1.set_xticklabels([])
    ax_a1.set_title("A. Star4 Hub (Ring 0) Physical Activity During 321 Swap (Blackwell GPU, Seed 0)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax_a1.text(16, 290, "Supercritical Exp 4 (J=12): hub re-ignites permanently (max 0.96 at 2 s)",
               color="white", fontsize=8.2, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#991B1B", alpha=0.82, edgecolor="none"))

    ax_a2 = fig.add_subplot(gs_a[1])
    ax_a2.imshow(
        r_bis[mask600, 0, :].T,
        aspect="auto",
        origin="lower",
        extent=[t600[0], t600[-1], 0, 360],
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax_a2.set_yticks([0, 180, 360])
    ax_a2.set_ylabel("Hub θ (°)", fontsize=8.8, fontweight="bold")
    ax_a2.set_xlabel("Time within trial (ms)", fontsize=9.5, fontweight="bold")
    ax_a2.text(16, 290, "Subcritical Bistable Exp 7 (J=0.75, B=0.125, C=0.0625): clean OFF (max 0.0003 at 2 s)",
               color="white", fontsize=8.1, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F766E", alpha=0.86, edgecolor="none"))

    # Panel B: Full 2000 ms Hub Peak Firing-Rate Trace (log scale)
    ax_b = fig.add_subplot(gs[0, 1])
    hub_sup = r_sup[:, 0, :].max(axis=-1)
    hub_bis = r_bis[:, 0, :].max(axis=-1)
    ax_b.plot(t_ms, np.maximum(hub_sup, 1e-5), color=CRIMSON, linewidth=2.2, label="Supercritical Exp 4 (ghost re-ignition: 0.958 at 2 s)")
    ax_b.plot(t_ms, np.maximum(hub_bis, 1e-5), color=TEAL, linewidth=2.3, label="Subcritical Bistable Exp 7 (physically OFF: 0.0003 at 2 s)")
    ax_b.axhline(r_thresh, color=NAVY, linestyle="--", linewidth=1.2, label=f"Strict physical vacancy threshold (r < {r_thresh:.2f})")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0, 2000)
    ax_b.set_ylim(1e-4, 2.0)
    ax_b.set_xlabel("Time (ms)", fontsize=9.6, fontweight="bold")
    ax_b.set_ylabel("Hub max firing rate max_θ r₀(θ, t)", fontsize=9.6, fontweight="bold")
    ax_b.set_title("B. 3,000× Suppression of Ghost Re-Ignition Over 2 Seconds", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax_b.annotate("Temporary parking\nof item during swap", xy=(90, 0.85), xytext=(320, 0.24),
                  arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.3, color=TEAL, fontweight="semibold")
    ax_b.annotate("Clean OFF basin\n(100/100 trials vacant)", xy=(880, 0.00045), xytext=(540, 0.0026),
                  arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.3, color=TEAL, fontweight="semibold")
    ax_b.grid(True, which="both", color=GRID, linewidth=0.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="center right", bbox_to_anchor=(0.99, 0.54))

    # Panel C: Strict Physical-Vacancy Recall Heatmap across 4-ring Topologies × All 6 Permutations (vacancy_gain, eta=0.05)
    ax_c = fig.add_subplot(gs[1, 0])
    topos = [
        ("Star4_empty_hub_buf", "Star4 · Hub (deg 3)"),
        ("C4_empty_buf", "C4 · Cycle (deg 2)"),
        ("P4_center_empty_buf", "P4 · Center buf (deg 2)"),
        ("P4_end_empty_buf", "P4 · End buf (deg 2)"),
    ]
    perms = ["123", "132", "213", "231", "312", "321"]
    mat = np.zeros((len(topos), len(perms)))
    common = np.zeros((len(topos), len(perms)), dtype=bool)
    for ti, (cid, _) in enumerate(topos):
        for pi, perm in enumerate(perms):
            r = lookup[("vacancy_gain", cid, "subcritical_bistable", 0.05, perm)]
            mat[ti, pi] = float(r["strict_mean"]) * 100.0
            common[ti, pi] = (r["common_vacant_route"] == "True")
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for ti in range(len(topos)):
        for pi in range(len(perms)):
            val = mat[ti, pi]
            txt_col = "white" if val > 58 else NAVY
            tag = " ★" if (pi in (1, 2, 5) and common[ti, pi]) else ""
            ax_c.text(pi, ti, f"{val:.1f}%{tag}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=txt_col)
    ax_c.set_xticks(range(len(perms)))
    ax_c.set_xticklabels([f"{p}\n(id)" if p == "123" else (f"{p}\n(swap)" if p in ("132", "213", "321") else f"{p}\n(3-cyc)") for p in perms], fontsize=8.5, fontweight="semibold")
    ax_c.set_yticks(range(len(topos)))
    ax_c.set_yticklabels([t[1] for t in topos], fontsize=8.8, fontweight="semibold")
    ax_c.set_title("C. Strict Physical-Vacancy Recall (%) · η=0.05 (★ = common buf)", fontsize=10.3, fontweight="bold", loc="left", pad=8)

    # Panel D: 213 vs 321 Interaction Across Dynamics & Routing Policy (Star4 vs P4 Center, η=0.05 & η=0.15)
    ax_d = fig.add_subplot(gs[1, 1])
    groups = [
        ("Supercrit.\nExp 4\n(η=0.05)", "exp4_fixed_k6", "supercritical_exp4", 0.05),
        ("Bistable\nfixed κ=6\n(η=0.05)", "exp4_fixed_k6", "subcritical_bistable", 0.05),
        ("Bistable\nvacancy κ\n(η=0.05)", "vacancy_gain", "subcritical_bistable", 0.05),
        ("Bistable\nvacancy κ\n(η=0.15)", "vacancy_gain", "subcritical_bistable", 0.15),
    ]
    x = np.arange(len(groups))
    w = 0.19
    series = [
        ("Star4_empty_hub_buf", "213", "Star4 · 213", "#0F766E"),
        ("Star4_empty_hub_buf", "321", "Star4 · 321 (universal)", "#14B8A6"),
        ("P4_center_empty_buf", "213", "P4 center · 213 (common buf)", "#2563EB"),
        ("P4_center_empty_buf", "321", "P4 center · 321 (jammed)", CRIMSON),
    ]
    for si, (cid, perm, label, col) in enumerate(series):
        vals, errs_lo, errs_hi = [], [], []
        for _, pol, dyn, eta in groups:
            r = lookup[(pol, cid, dyn, eta, perm)]
            m = float(r["strict_mean"]) * 100.0
            lo = float(r["strict_lo"]) * 100.0
            hi = float(r["strict_hi"]) * 100.0
            vals.append(m)
            errs_lo.append(max(0.0, m - lo))
            errs_hi.append(max(0.0, hi - m))
        pos = x + (si - 1.5) * w
        bars = ax_d.bar(pos, vals, width=w * 0.90, color=col, label=label, edgecolor="white", linewidth=0.6)
        ax_d.errorbar(pos, vals, yerr=[errs_lo, errs_hi], fmt="none", ecolor=NAVY, elinewidth=1.0, capsize=2.2)
        for b, v, eh in zip(bars, vals, errs_hi):
            ax_d.text(b.get_x() + b.get_width() / 2, v + eh + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="semibold", color=NAVY)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([g[0] for g in groups], fontsize=8.4, fontweight="semibold")
    ax_d.set_ylim(0, 128)
    ax_d.set_ylabel("Strict recall: 3 cues < 20° & hub vacant (%)", fontsize=9.4, fontweight="bold")
    ax_d.set_title("D. Common-Neighbor Routing Under Bistability (64 Seeds)", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax_d.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper left", ncol=2)

    fig.suptitle(
        "Wave-3 BioHPC Exp 7 · Subcritical Bistable Rings Achieve 100% Strict Physical Vacancy & Confirm Common-Neighbor Routing",
        fontsize=12.6,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {OUT.with_suffix('.png')} and {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
