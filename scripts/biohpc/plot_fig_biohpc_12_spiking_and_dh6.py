"""Figure 12. Spiking bistable phase boundaries & 6-ring DoubleHub parallel/lesion survival (Wave 4 Exp 12)."""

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
DATA = ROOT / "data/biohpc/exp12"
OUT = ROOT / "figures/biohpc/fig_biohpc_12_spiking_and_dh6"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp12_spiking_dh_results.json").read_text())
    z = np.load(DATA / "exp12_hero_rasters.npz", allow_pickle=True)
    with (DATA / "exp12_dh6_parallel_lesion.csv").open(newline="") as f:
        b_rows = list(csv.DictReader(f))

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
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28, top=0.92, bottom=0.075, left=0.075, right=0.935)

    # Panel A: Two Separated Spiking Phase Boundaries — OFF Stability (M>=4) vs Goldstone 1/sqrt(M) Phase Drift
    ax = fig.add_subplot(gs[0, 0])
    pf = d["part_a"]["preflight"]
    ms = [r["M"] for r in pf]
    off_ign = [r["off_ignition_rate"] * 100.0 for r in pf]
    rel_ok = [r["relay_strict_recall"] * 100.0 for r in pf]
    drift = [r["bump_median_drift_deg"] for r in pf]

    l1 = ax.plot(ms, off_ign, color=CRIMSON, marker="o", linewidth=2.3, markersize=6.5, label="Spontaneous OFF ignitions (%) — 0% for M ≥ 4")
    l2 = ax.plot(ms, rel_ok, color=TEAL, marker="D", linewidth=2.3, markersize=6.5, label="Strict 2 s isolated relay recall (%) — 100% at M=1024")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms], fontsize=8.8, fontweight="semibold")
    ax.set_ylim(-5, 134)
    ax.set_xlabel("Spiking neurons per orientation bin M (128×M neurons/ring, 40 Hz + 0.5 Hz bg)", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Rate / strict recall (%)", fontsize=9.6, fontweight="bold")

    ax2 = ax.twinx()
    l3 = ax2.plot(ms, drift, color=BLUE, marker="s", linestyle="--", linewidth=2.0, markersize=5.8, label="2 s median bump drift (°) ~ 1/√M")
    ax2.axhline(20.0, color=BLUE, linestyle=":", linewidth=1.2, alpha=0.7)
    ax2.text(1.15, 22.5, "20° lock threshold", fontsize=7.6, color=BLUE, fontweight="semibold")
    ax2.set_ylabel("2 s median phase drift (°)", fontsize=9.4, fontweight="bold", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax2.set_ylim(0, 88)
    ax2.spines["top"].set_visible(False)

    ax.set_title("A. Two Spiking Boundaries: OFF Barrier (M≥4) vs. Goldstone Drift (M≥256)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper center")

    # Panel B: Spiking 4-Ring Strict Vacancy Recall (Star4 vs P4_center on 213 & 321 across M=1..1024)
    ax = fig.add_subplot(gs[0, 1])
    cond_map = {}
    for c in d["part_a"]["conditions"]:
        for ti, tgt in enumerate(d["part_a"]["target_order"]):
            # Compute strict recall from saved arrays
            cued = np.array(c["by_target_seed"]["cued"][ti], dtype=bool)
            vac = np.array(c["by_target_seed"]["hub_peak"][ti], dtype=float) < 0.10
            cond_map[(c["M"], c["condition"], tgt)] = float(np.mean(cued & vac)) * 100.0
    ax.plot(ms, [cond_map[(m, "Star4_empty_hub_buf", "321")] for m in ms], color=TEAL, marker="D", linewidth=2.4, markersize=6.5, label="Star4 · 321 (98.4% at M=1024)")
    ax.plot(ms, [cond_map[(m, "Star4_empty_hub_buf", "213")] for m in ms], color="#14B8A6", marker="o", linewidth=2.0, markersize=5.8, linestyle="--", label="Star4 · 213 (98.4% at M=1024)")
    ax.plot(ms, [cond_map[(m, "P4_center_empty_buf", "213")] for m in ms], color=BLUE, marker="s", linewidth=2.2, markersize=6.0, label="P4 center · 213 common buf (89.1% at M=1024)")
    ax.plot(ms, [cond_map[(m, "P4_center_empty_buf", "321")] for m in ms], color=CRIMSON, marker="^", linewidth=2.3, markersize=6.5, label="P4 center · 321 jammed (6.2% at M=1024)")
    ax.annotate("+92.2 pp\nStar4 vs P4\non 321", xy=(1024, 98.4), xytext=(150, 88),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.2, color=TEAL, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms], fontsize=8.8, fontweight="semibold")
    ax.set_ylim(-4, 110)
    ax.set_xlabel("Spiking neurons per orientation bin M", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Strict recall: 3 cues < 20° & hub vacant (%)", fontsize=9.4, fontweight="bold")
    ax.set_title("B. Spiking Common-Neighbor Law Emerges Cleanly at M = 256–1024", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper left")

    # Panel C: Paired 6-Ring Physical Raster — DH6 Parallel Double Swap (164 ms) vs Star6 Serial (374 ms)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.25)
    t_ms = z["t"] * 1000.0
    mask500 = t_ms <= 500.5
    t500 = t_ms[mask500]
    # Hero conditions: 0=(DH6, intact), 1=(Star6, intact), 2=(DH6, hub0_lesion)
    # Plot peak firing rate of all 6 rings (0=Hub0, 1=Hub1, 2..5=Items) over 0..500 ms as crisp activity strips!
    for idx_sub, (ci, title_tag, lock_ms, col_badge) in enumerate([
        (0, "DH6 Intact (3 parallel layers): Hub 0 & Hub 1 swap simultaneously → lock 164 ms", 164.0, "#0F766E"),
        (1, "Star6 Intact (6 serial layers): Hub 0 bottlenecks both swaps → lock 374 ms (2.28× slower)", 374.0, "#991B1B"),
    ]):
        ax_sub = fig.add_subplot(gs_c[idx_sub])
        # Show max rate per ring (6 rings x time) or full 2-hub raster: show Hub 0 + Hub 1 peak traces!
        hub0 = z["ring_r"][ci, mask500, 0, :].astype(np.float32).max(axis=-1)
        hub1 = z["ring_r"][ci, mask500, 1, :].astype(np.float32).max(axis=-1)
        ax_sub.fill_between(t500, 0, hub0, color=CRIMSON if ci == 1 else TEAL, alpha=0.35, label="Hub 0 peak rate")
        ax_sub.plot(t500, hub0, color=CRIMSON if ci == 1 else TEAL, linewidth=2.0)
        ax_sub.fill_between(t500, 0, hub1, color=BLUE, alpha=0.32, label="Hub 1 peak rate")
        ax_sub.plot(t500, hub1, color=BLUE, linewidth=2.0, linestyle="--")
        ax_sub.vlines(lock_ms, 0.0, 0.96, color=NAVY, linestyle=":", linewidth=1.6)
        ax_sub.text(lock_ms + 8, 0.78, f"Lock {lock_ms:.0f} ms", fontsize=8.0, fontweight="bold", color=NAVY)
        ax_sub.text(8, 1.07, title_tag, fontsize=7.8, fontweight="bold", color=col_badge)
        ax_sub.set_xlim(0, 500)
        ax_sub.set_ylim(-0.02, 1.24)
        ax_sub.set_yticks([0.0, 0.5, 1.0])
        ax_sub.set_ylabel("Hub rate", fontsize=8.6, fontweight="bold")
        if idx_sub == 0:
            ax_sub.set_xticklabels([])
            ax_sub.set_title("C. Physical 6-Ring Double-Swap (23)(45): Parallel DH6 vs. Serial Star6", fontsize=10.3, fontweight="bold", loc="left", pad=10)
            ax_sub.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2, loc="center right")
        else:
            ax_sub.set_xlabel("Time within trial (ms)", fontsize=9.4, fontweight="bold")
        ax_sub.grid(True, color=GRID, linewidth=0.5)
        ax_sub.spines["top"].set_visible(False)
        ax_sub.spines["right"].set_visible(False)

    # Panel D: 6-Ring Summary — Parallel Double-Swap Lock Time & Single-Hub Lesion Survival (All 23 Non-Identity S4)
    ax = fig.add_subplot(gs[1, 1])
    topos = ["Star6", "DH6", "C6"]
    b_map = {(r["topology"], r["status"], r["target"]): r for r in b_rows}
    g_map = {(g["topology"], g["status"]): g for g in d["part_b"]["graphs"]}

    x = np.arange(len(topos))
    w = 0.28
    intact_rec = [g_map[(t, "intact")]["nonidentity_strict_recall"] * 100.0 for t in topos]
    lesion_rec = [g_map[(t, "hub0_lesion")]["nonidentity_strict_recall"] * 100.0 for t in topos]
    lock_ms_vals = [float(b_map[(t, "intact", "3254")]["t_converge_ms"]) for t in topos]

    b1 = ax.bar(x - w / 2, intact_rec, width=w, color=NAVY, label="Intact S₄ strict recall (%)")
    b2 = ax.bar(x + w / 2, lesion_rec, width=w, color=TEAL, label="Hub-0 lesioned S₄ recall (%)")
    for b, v in zip(b1, intact_rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)
    for b, v in zip(b2, lesion_rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CRIMSON if v < 10 else TEAL)

    ax2 = ax.twinx()
    ax2.plot(x, lock_ms_vals, color=CORAL, marker="D", markersize=8.5, linewidth=2.2, linestyle="-", label="Double-swap lock time (ms)")
    for xi, lm in zip(x, lock_ms_vals):
        xoff = 22 if xi == 0 else (18 if xi == 1 else 0)
        yoff = 6 if xi < 2 else 10
        ax2.annotate(f"{lm:.0f} ms", xy=(xi, lm), xytext=(xoff, yoff), textcoords="offset points",
                     ha="center", fontsize=8.2, fontweight="bold", color=CORAL)
    ax2.set_ylabel("Double-swap (23)(45) lock time (ms)", fontsize=9.4, fontweight="bold", color=CORAL)
    ax2.tick_params(axis="y", labelcolor=CORAL)
    ax2.set_ylim(0, 490)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(x)
    ax.set_xticklabels(["Star6\n(5 edges, ν=1)", "DoubleHub DH6\n(9 edges, ν=2)", "Cycle C6\n(6 edges, ν=3)"], fontsize=8.8, fontweight="semibold")
    ax.set_ylim(0, 142)
    ax.set_ylabel("Non-identity S₄ strict recall (%)", fontsize=9.4, fontweight="bold")
    ax.set_title("D. DH6 Achieves 2.28× Parallel Speedup & 100% Hub-Lesion Survival", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5, loc="upper right")

    fig.suptitle(
        "Wave-4 BioHPC Exp 12 · Spiking Bistable Vacancy Boundaries & 6-Ring Parallel DoubleHub Routing (Blackwell GPU, 64 Seeds)",
        fontsize=12.4,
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
