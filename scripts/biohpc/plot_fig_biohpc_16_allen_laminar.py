"""Figure 16. Depth, waveform class and movie order in Allen visual recordings."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp16"
OUT = ROOT / "figures/biohpc/fig_biohpc_16_allen_laminar"

INK, SLATE, GRID = "#1e293b", "#475569", "#dce3e9"
TEAL, BLUE, RED, GOLD = "#0f766e", "#1d4ed8", "#c85a32", "#b45309"


def canvas(title, headings):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42,
        "figure.facecolor": "white", "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#a7b5c4", "axes.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.right": False, "axes.spines.top": False, "grid.color": GRID,
        "grid.linewidth": 0.65, "xtick.color": SLATE, "ytick.color": SLATE,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
        "legend.fontsize": 9, "legend.borderaxespad": 0, "legend.borderpad": 0,
        "legend.handlelength": 1.9, "legend.columnspacing": 1.5,
    })
    fig, panels = plt.subplots(2, 2, figsize=(13, 8.2), dpi=300, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.29, h_pad=0.16, wspace=0.05, hspace=0.055,
                                rect=(0, 0, 1, 0.925))
    fig.text(0.023, 0.957, title, size=15, weight="bold", va="center")
    fig.text(0.977, 0.957, "BioHPC   /   Experiment 16", color=TEAL, size=10,
             weight="bold", ha="right", va="center")
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.921] * 2, color=GRID, lw=1))
    for p, letter, heading in zip(panels.flat, "ABCD", headings):
        p.set_axis_off()
        p.text(0, 0.956, letter, weight="bold", size=14, va="center")
        p.text(0.058, 0.956, heading, weight="bold", size=11.5, va="center")
    return fig, panels.flat


def note(panel, y, text, color=SLATE, **kwargs):
    panel.text(0.058, y, text, size=9, color=color, va="center", **kwargs)


DETECTOR = "anscombe_residual"
MATCH = "exact_contrast=1+spikes"
REGIONS = ("VISp", "HVA", "cortex")


def p_value(row):
    value = f"{row['p_sign_flip']:.2g}"
    if "e" not in value:
        return value
    base, exponent = value.split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{base}×10{power}"


def population_panel(panel, table, n, groups, labels):
    # CIs in these rows describe AUROC minus chance, not the absolute AUROC.
    rows = {(r["area"], r["subset"], r["population"]): r for r in table
            if r["kind"] == "ood" and r["detector"] == DETECTOR and r["n_units"] == n}
    depth = "L4_mid" in groups
    ax = panel.inset_axes([0.13, 0.30, 0.86, 0.425])
    centers = np.arange(len(REGIONS)) * (len(groups) + 0.45)
    positions = np.arange(len(groups)) - (len(groups) - 1) / 2
    ticks, ticklabels = [], []
    for i, (area, center) in enumerate(zip(REGIONS, centers)):
        if i:
            ax.axvline((centers[i - 1] + center) / 2, color=GRID)
        counts = [rows[area, "all", g]["n_sessions"] for g in groups]
        heading = area if depth else f"{area}  (n = {counts[0]})"
        ax.text(center, 1.045, heading, transform=ax.get_xaxis_transform(), ha="center",
                weight="bold", size=9, va="bottom")
        ticks.extend(center + positions)
        ticklabels.extend([f"{name}\n({k})" if depth else name
                           for name, k in zip(labels, counts)])
        for subset, offset, color, marker, label in [
            ("all", -0.11, TEAL, "o", "All trials"),
            (MATCH, 0.11, BLUE, "s", "c = 1 + spikes"),
        ]:
            values = [rows[area, subset, g] for g in groups]
            x = center + positions + offset
            y = [r["mean_b"] for r in values]
            # Only the last two populations share full paired session support.
            ax.plot(x[-2:], y[-2:], color=color, lw=1.6)
            for xi, yi, r in zip(x, y, values):
                lo, hi = (r["mean_a"] + r[key] for key in ("ci_low", "ci_high"))
                ax.vlines(xi, lo, hi, color=color, lw=1.15)
            ax.plot(x, y, ls="none", marker=marker, color=color, ms=5.6, mec="white", mew=0.6,
                    label=label if i == 0 else None)
    ax.set_xticks(ticks, ticklabels, fontsize=8.8)
    ax.set(xlim=(ticks[0] - 0.72, ticks[-1] + 0.72), ylim=(0.58, 0.95),
           yticks=[0.6, 0.7, 0.8, 0.9], ylabel="OOD AUROC")
    ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), loc="center left", ncol=2,
                 bbox_to_anchor=(0.058, 0.86), handlelength=1, handletextpad=0.4)
    panel.text(0.99, 0.86, "95% CIs   ·   (n sessions)" if depth else "95% session CIs",
               ha="right", va="center", color=SLATE, size=9)


def laminar(panel, d, n):
    population_panel(panel, d["laminar"], n,
                     ["L23_sup", "L4_mid", "L56_deep"], ["L2/3", "L4", "L5/6"])
    effects = {(r["area"], r["kind"], r["subset"]): r for r in d["laminar_contrasts"]
               if r["detector"] == DETECTOR and r["n_units"] == n and r["test"] == "L56_minus_L4"}
    paired = []
    for area in ("cortex", "VISp"):
        row = effects[area, "ood", MATCH]
        paired.append(f"{area} {row['delta']:+.3f} (p={p_value(row)})")
    note(panel, 0.143, "L5/6 − L4 at c=1 + spikes   " + "   ·   ".join(paired), BLUE)
    panel.add_patch(Rectangle((0.035, -0.014), 0.95, 0.118, color="#eff8f6", lw=0, clip_on=False))
    early = effects["HVA", "thinning", "all"]
    windows = d["methods"]["windows_ms"]
    times = " − ".join(f"{windows[w][0]}–{windows[w][1]}" for w in ("w1_early", "w0_ff"))
    note(panel, 0.075, f"HVA after spike thinning    {times} ms, all trials", TEAL, weight="bold")
    note(panel, 0.015, f"ΔAUROC    L5/6 {early['mean_b']:+.3f}    ·    L4 {early['mean_a']:+.3f}"
         f"    ·    Paired p = {p_value(early)}", INK)


def cell_type(panel, d, n):
    population_panel(panel, d["cell_ood"], n, ["RS", "FS"], ["RS", "FS"])
    cortex = next(r for r in d["cell_contrasts"] if r["detector"] == DETECTOR
                  and r["area"] == "cortex" and r["subset"] == MATCH
                  and r["test"] == "FS_minus_RS" and r["n_units"] == n)
    note(panel, 0.174, f"Cortex    FS − RS {cortex['delta']:+.3f} at c = 1 + spikes"
         f"    ·    p = {p_value(cortex)}", BLUE, weight="bold")
    pv = d["pv_validation"]
    note(panel, 0.112, f"Pvalb optotagging    {pv['sensitivity']:.1%} sensitivity    ·    "
         f"{pv['specificity']:.1%} specificity    ·    n = {pv['n_classified']:,}")
    laws = {r["population"]: r for r in d["contrast_laws"] if r["area"] == "cortex"}
    ratios = "    ·    ".join(f"{pop} {laws[pop]['mean_b']:.3f} ({laws[pop]['delta']:+.0%})"
                              for pop in ("RS", "FS"))
    tests = " / ".join(dict.fromkeys(p_value(laws[pop]) for pop in ("RS", "FS")))
    note(panel, 0.05, "Linear / quadratic contrast RMSE    " + ratios.replace("-", "−"), INK)
    note(panel, -0.012, f"Both cortical ratios vs. 1    p = {tests}    ·    Full waveform classes")


def stimulus(panel, d):
    rows = {(r["area"], r["target"]): r for r in d["movie_ood"]
            if r["subset"] == "all" and r["detector"] == DETECTOR}
    targets = ["dots", "gabor", "movie_intact", "movie_shuffled", "flash"]
    areas = ["LGd", "thalamus", "VISp", "HVA"]
    note(panel, 0.861, "OOD AUROC against gratings    ·    All trials, full QC populations")
    ax = panel.inset_axes([0.25, 0.143, 0.743, 0.522])
    # Draw individual vector cells so the PDF contains no rasterized heatmap.
    cmap = LinearSegmentedColormap.from_list("auroc", ["#eff6f5", "#a3d9d3", TEAL, "#084d4a"])
    for i, area in enumerate(areas):
        for j, target in enumerate(targets):
            value = rows[area, target]["mean_b"]
            color = cmap((value - 0.69) / (1 - 0.69))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, ec="white", lw=2.3))
            ax.text(j + 0.5, i + 0.5, f"{value:.3f}", ha="center", va="center",
                    weight="bold", size=10.5, color="white" if value >= 0.85 else INK)
    ax.set(xlim=(0, len(targets)), ylim=(len(areas), 0))
    ax.set_xticks(np.arange(len(targets)) + 0.5,
                  ["Dots", "Gabor", "Intact\nmovie", "Shuffled\nmovie", "Flash"])
    ax.set_yticks(np.arange(len(areas)) + 0.5,
                  [f"{area}  (n = {rows[area, targets[0]]['n_sessions']})" for area in areas])
    ax.tick_params(top=False, labeltop=True, labelbottom=False, length=0, pad=6, labelcolor=INK)
    ax.spines[:].set_visible(False)
    note(panel, 0.065, "HVA pools higher visual areas. Each session contributes equally.")
    note(panel, 0, "All panels use two-sided, unadjusted session sign-flip tests.")


def movie_order(panel, d):
    table = {(r["area"], r["test"], r["subset"]): r for r in d["movie_order"]
             if r["detector"] == DETECTOR}
    areas = ["LGd", "thalamus", "VISp", "HVA", "cortex"]
    shift = "movie_shuffled_minus_movie_intact"
    note(panel, 0.861, f"Exact spike matching    ·    Maximum count gap = {d['max_abs_movie_match_gap']}"
         "    ·    95% session CIs")
    y = np.arange(len(areas))
    for test, left, title, color in [
        (shift, 0.195, "Residual shift", TEAL),
        ("auroc_minus_chance", 0.655, "Order AUROC", BLUE),
    ]:
        ax = panel.inset_axes([left, 0.268, 0.228, 0.45])
        rows = [table[area, test, "exact_spikes"] for area in areas]
        delta = test == shift
        baseline = 0 if delta else rows[0]["mean_a"]
        ax.axvline(baseline, color=SLATE, lw=1, ls="--")
        ax.axhspan(len(areas) - 1.45, len(areas) - 0.55, color="#eff6f5", zorder=-1)
        for i, row in enumerate(rows):
            value = row["delta"] + baseline
            ax.hlines(i, row["ci_low"] + baseline, row["ci_high"] + baseline, lw=1.6, color=color)
            ax.plot(value, i, "o", color=color, ms=6, mec="white", mew=0.6)
            ax.text(1.07, i, f"{value:.3f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                    va="center", color=color, size=9.2, weight="bold")
        ax.set_title(title, weight="bold", size=9.5, pad=7)
        ax.set_yticks(y, areas if delta else [])
        ax.set_ylim(len(y) - 0.44, -0.52)
        ax.set_xticks([-0.03, -0.015, 0] if delta else [0.3, 0.4, 0.5])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", labelsize=8.4)
        ax.spines["left"].set_visible(False)
    # The JSON gives paired effects but not sign counts. Reconstruct the cortical
    # session votes from the same exact-match rows, pooling areas within session.
    sessions = defaultdict(list)
    with (DATA / "exp16_movie_intact_vs_shuffled.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["kind"] == "movie_order" and r["subset"] == "exact_spikes"
                    and r["detector"] == DETECTOR and r["area"] in d["methods"]["cortex"]
                    and r["delta_residual"]):
                sessions[r["session"]].append(float(r["delta_residual"]))
    changes = np.array([np.mean(s) for s in sessions.values()])
    cortex = table["cortex", shift, "exact_spikes"]
    if len(changes) != cortex["n_sessions"] or not np.isclose(changes.mean(), cortex["delta"]):
        raise ValueError("Movie-order session votes disagree with the cortical summary")
    note(panel, 0.127, f"Shuffling lowered residuals in {(changes < 0).sum()}/{len(changes)} cortical sessions"
         f"    ·    p = {p_value(cortex)}", TEAL, weight="bold")
    other = table["cortex", shift, "all"]["delta"]
    effects = f"Cortical Δ    Matched {cortex['delta']:.4f}    ·    All trials {other:.4f}"
    note(panel, 0.063, effects.replace("-", "−"), INK)
    note(panel, 0, "AUROC < 0.5 favors intact movies. Block differences may contribute.")


def main():
    d = json.loads((DATA / "exp16_allen_laminar_results.json").read_text())
    n, = set(d["methods"]["layer_n"]) & set(d["methods"]["cell_n"])
    fig, (a, b, c, movies) = canvas(
        f"Allen visual pathway    ·    Anscombe residuals across {d['n_sessions']} sessions",
        [f"Cortical depth proxy at matched N = {n}",
         f"Putative PV+ (FS) vs. excitatory (RS) units, N = {n}",
         "Generalization across stimulus families", "Frame-shuffled minus intact natural movies"],
    )
    laminar(a, d, n)
    cell_type(b, d, n)
    stimulus(c, d)
    movie_order(movies, d)
    # Resolve nested axes and keep identical panel positions in both backends.
    fig.canvas.draw()
    fig.canvas.draw()
    fig.set_layout_engine("none")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {OUT.name}.png and {OUT.name}.pdf")


if __name__ == "__main__":
    main()
