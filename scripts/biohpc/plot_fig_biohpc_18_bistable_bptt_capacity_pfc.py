"""Figure 18. Bistable BPTT, conductance-LIF capacity and held-out macaque PFC activity."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp18"
OUT = ROOT / "figures/biohpc/fig_biohpc_18_bistable_bptt_capacity_pfc"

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
    fig.text(0.977, 0.957, "BioHPC   /   Experiment 18", color=TEAL, size=10,
             weight="bold", ha="right", va="center")
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.921] * 2, color=GRID, lw=1))
    for p, letter, heading in zip(panels.flat, "ABCD", headings):
        p.set_axis_off()
        p.text(0, 0.956, letter, weight="bold", size=14, va="center")
        p.text(0.058, 0.956, heading, weight="bold", size=11.5, va="center")
    return fig, panels.flat


def note(panel, y, text, color=SLATE, **kwargs):
    panel.text(0.058, y, text, size=9, color=color, va="center", **kwargs)


SMOOTH = "smooth_baseline"
NMDA = "bistable_nmda_bptt"
NO_DROP = "bistable_nmda_no_dropout"
GRAPHS = [("local", "Local", TEAL), ("all", "All-to-all", BLUE)]


def records(name):
    with (DATA / f"exp18_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def lesions(panel, results, device):
    cells = {(r["graph"], r["variant"]): r for r in results["cells"] if r["N"] == 6}
    variants = [SMOOTH, NO_DROP, NMDA]
    x = np.arange(len(variants))
    ax = panel.inset_axes([0.127, 0.305, 0.86, 0.475])
    for dx, (graph, _, color) in zip([-0.17, 0.17], GRAPHS):
        scores = [cells[graph, v]["evaluation"]["dominant_lesion"]["mean"] for v in variants]
        strict = [100 * r["strict_recall"] for r in scores]
        angular = [100 * r["angular_recall"] for r in scores]
        ax.bar(x + dx, angular, width=0.295, color=color, alpha=0.10)
        ax.bar(x + dx, strict, width=0.295, color=color)
        ax.plot(x + dx, angular, "D", color=INK, ms=6, mec="white", mew=0.7)
        for xi, value in zip(x + dx, strict):
            inside = value >= 20
            ax.text(xi, value - 12 if inside else value + 9, f"{value:.1f}%",
                    color="white" if inside else color, ha="center", va="center",
                    weight="bold", size=8.7)
    ax.grid(axis="y")
    ax.set(ylabel="Lesion recall (%)", yticks=[0, 25, 50, 75, 100], ylim=(0, 107))
    ax.set_xticks(x, [f"{name}\n" + rf"$p_{{\rm drop}}={cells['local', v]['p_drop']:g}$"
                      for name, v in zip(["Smooth", "Bistable NMDA", "Bistable NMDA"], variants)])
    handles = [Patch(fc=color, label=f"{name} strict") for _, name, color in GRAPHS]
    handles.append(plt.Line2D([], [], ls="none", color=INK, marker="D", ms=5.5,
                              label="Angular recall"))
    panel.legend(handles=handles, loc="center left", bbox_to_anchor=(0.058, 0.86),
                 ncol=3, handlelength=1.25, handletextpad=0.5)
    note(panel, 0.115, f"Zero-relay BPTT    ·    {results['n_seeds']} {device} seeds"
         "    ·    All S₄ rules, dominant hub silenced", INK)
    note(panel, 0.049, "Strict recall requires angular accuracy, amplitude support and clear buffers.")


def jamming(panel, results):
    # Average rules within seed, then give each seed one vote. For K=N=3
    # there is no spare to drop. The two bistable controls are identical.
    scores = defaultdict(lambda: defaultdict(list))
    for r in records("bistable_bptt_summary"):
        if (r["status"] == "intact" and r["N"] in ("3", "4")
                and r["target"] in ("321", "231", "312")):
            task = "321" if r["target"] == "321" else "cycles"
            key = int(r["N"]), r["graph"], r["variant"], task
            scores[key][r["seed"]].append(float(r["strict_recall"]))

    def percent(n, graph, variant, task="321"):
        seeds = scores[n, graph, variant, task]
        return 100 * np.mean([np.mean(v) for v in seeds.values()])

    tasks = [(3, "321"), (3, "cycles"), (4, "321")]
    for column, (graph, label, color) in enumerate(GRAPHS):
        ax = panel.inset_axes([0.214 + 0.413 * column, 0.29, 0.365, 0.45])
        ax.axhspan(1.58, 2.42, color="#eff6f5")
        ax.text(50, 1.075, label, va="bottom", ha="center", color=color,
                transform=ax.get_xaxis_transform(), weight="bold")
        for i, (n, task) in enumerate(tasks):
            start, end = [percent(n, graph, v, task) for v in (SMOOTH, NMDA)]
            ax.hlines(i, start, end, lw=2.3, color=color, alpha=0.5)
            ax.plot(start, i, "o", color=SLATE, mfc="white", mew=1.4, ms=6)
            ax.plot(end, i, "o", color=color, ms=6.5)
            for val, dx, ha, ink in [(start, -6, "right", SLATE), (end, 6, "left", color)]:
                ax.annotate(f"{val:.1f}", (val, i), xytext=(dx, 0), textcoords="offset points",
                            ha=ha, va="center", color=ink, weight="bold", fontsize=8.5)
        labels = ["3 rings   321", "3 rings   cycles", "4 rings   321"]
        ax.set_yticks(range(3), labels if column == 0 else [""] * 3, size=8.8)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set(xlim=(-30, 135), ylim=(2.48, -0.46), xticks=[0, 50, 100])
        ax.spines["left"].set_visible(False)
    note(panel, 0.868, "Strict recall (%)    ○ Smooth baseline     ● Bistable NMDA    ·    Intact networks")
    drop = next(r["p_drop"] for r in results["cells"] if r["N"] == 4 and r["variant"] == NMDA)
    control = " / ".join(dict.fromkeys(f"{percent(4, graph, NO_DROP):.1f}%" for graph, _, _ in GRAPHS))
    note(panel, 0.141, "K = N = 3    Both graphs favor cycles (231, 312) over the outer swap (321).", INK)
    note(panel, 0.076, f"One spare ring    Training dropout p = {drop:g} for both models shown.", TEAL)
    note(panel, 0.011, f"Without dropout, four-ring NMDA recall for 321 is {control} across graphs.")


def capacity(panel, results, device):
    rates = {(r["M"], r["nu"], r["status"], r["K"]): r["strict_recall"]
             for r in results["summary"]}
    sizes = sorted(results["M"])
    loads = sorted({r["K"] for r in results["summary"]})
    note(panel, 0.862, f"NMDA strict recall (%)    ·    {results['n_seeds']} {device} seeds"
         "    ·    M neurons per bin")
    # Keep the full topology × status × load table legible, including the
    # sham on Path. Every number and cell is a vector element in the PDF.
    ax = panel.inset_axes([0.01, 0.165, 0.985, 0.618])
    ax.set_axis_off()
    ax.set(xlim=(-3.15, 6.15), ylim=(6.31, -1.36))
    for j, m in enumerate(sizes):
        x0 = j * (len(loads) + 0.15)
        ax.text(x0 + len(loads) / 2, -1.02, f"M = {m}", ha="center", va="center", weight="bold")
        for col, k in enumerate(loads):
            x = x0 + col
            ax.text(x + 0.5, -0.35, f"K = {k}", ha="center", va="center", size=8.5, color=SLATE)
            for nu, graph in enumerate(["Path", "Star", "DoubleHub"]):
                for idx, status in enumerate(["intact", "hub0_lesion"]):
                    y = nu * 2.15 + idx
                    if j == col == 0:
                        if idx == 0:
                            ax.text(-3.1, y + 1, f"{graph}\nν = {nu}", weight="bold",
                                    va="center", size=8.9)
                        key = "Intact" if not idx else "Sham" if not nu else "Hub 0 off"
                        ax.text(-0.14, y + 0.5, key, ha="right", va="center", size=8.5, color=SLATE)
                    v = rates[m, nu, status, k]
                    ablated = status == "hub0_lesion" and nu > 0
                    bg, ink = ("#edf1f6", INK)
                    if ablated:
                        bg, ink = (TEAL, "white") if v > 0 else ("#fbe9e1", RED)
                    ax.add_patch(Rectangle((x, y), 1, 1, fc=bg, ec="white", lw=1.5))
                    ax.text(x + 0.5, y + 0.5, f"{100*v:.1f}", color=ink, size=8.9, ha="center",
                            va="center", weight="bold" if ablated else "normal")
    comparison = next(r for r in records("lif_capacity_scaling")
                      if r["task"] == "disjoint_double_swap" and r["status"] == "intact"
                      and r["nu"] == "2" and r["K"] == "4" and int(r["M"]) == max(sizes))
    speedup = float(comparison["star_over_double_speedup"])
    note(panel, 0.084, f"Parallel double swap    DoubleHub locks {speedup:.2f}× faster than Star.",
         TEAL, weight="bold")
    note(panel, 0.018, f"Paired median for intact K = {comparison['K']}, M = {comparison['M']}. "
         "Path has no hub to remove.")


def pfc(panel, results):
    sessions = results["sessions"]
    paired = results["paired"]
    time = np.asarray(sessions[0]["time_s"])
    note(panel, 0.862, f"Held-out means ± SEM    ·    {results['n_sessions']} sessions, "
         f"{results['n_units']:,} units    ·    Exact sign-flip p")
    for metric, label, color, bottom, limits, ticks in [
        ("priority", "Cue priority", TEAL, 0.515, (-0.012, 0.085), [0, 0.04, 0.08]),
        ("energy", "Orthogonal\nenergy", BLUE, 0.178, (0.125, 0.223), [0.14, 0.18, 0.22]),
    ]:
        ax = panel.inset_axes([0.144, bottom, 0.458, 0.24])
        for name, left, right in [("Transform", 0.05, 0.55), ("Late", 0.65, 1.0)]:
            ax.axvspan(left, right, color="#edf2f7", zorder=-1)
            if metric == "priority":
                ax.text((left + right) / 2, 1.065, name, ha="center", size=8.4, color=SLATE,
                        transform=ax.get_xaxis_transform())
        ax.axvline(0, ls=":", lw=1, color=SLATE)
        curves = np.array([s["curves"][metric] for s in sessions])
        mean = curves.mean(axis=0)
        sem = curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
        ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.16, lw=0)
        ax.plot(time, mean, color=color, lw=2.1)
        ax.set(xlim=(time.min(), time.max()), ylim=limits, yticks=ticks)
        ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1], ["−0.25", "0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylabel(label, color=color, fontsize=8.7)
        ax.tick_params(labelsize=8, labelbottom=metric == "energy")
        if metric == "energy":
            ax.set_xlabel("Time from cue (s)", fontsize=9)

    def summary(y, text, color=INK, weight="normal"):
        panel.text(0.654, y, text, va="center", size=8.7, color=color, weight=weight)

    early = paired["priority_transform_minus_pre"]
    late = paired["priority_late_minus_pre"]
    energy = paired["transform_minus_late"]
    summary(0.77, "Priority vs. pre-cue", TEAL, "bold")
    summary(0.705, f"Transform  {early['mean']:+.3f}")
    summary(0.645, f"Late  {late['mean']:+.3f}")
    both = sum(s["summary"]["priority_transform_minus_pre"] > 0
               and s["summary"]["priority_late_minus_pre"] > 0 for s in sessions)
    priority_p = " / ".join(dict.fromkeys(f"{r['exact_p']:g}" for r in (early, late)))
    summary(0.585, f"{both}/{len(sessions)} higher, p = {priority_p}", SLATE)
    summary(0.492, "Energy change", BLUE, "bold")
    summary(0.43, f"Transform − late  {energy['mean']:+.3f}")
    summary(0.37, f"{energy['n_positive']}/{energy['n_sessions']} positive, p = {energy['exact_p']:g}", SLATE)

    null = paired["swap_vs_stay_transform"]
    diffs = [float(r["swap_vs_stay_transform"])
             for r in records("alleman_pfc_transient_subspace") if r["swap_vs_stay_transform"]]
    if len(diffs) != null["n_sessions"] or not np.isclose(np.mean(diffs), null["mean"]):
        raise ValueError("Matched PFC contrasts disagree with the session summary")
    summary(0.273, "Swap − stay, transform", GOLD, "bold")
    inset = panel.inset_axes([0.663, 0.168, 0.305, 0.07])
    inset.axvline(0, ls=":", color=SLATE, lw=1)
    inset.scatter(diffs, np.zeros(len(diffs)), color=GOLD, s=24)
    inset.set(yticks=[], xticks=[-0.03, 0, 0.03], xlim=(-0.035, 0.035))
    inset.set_xticklabels(["−0.03", "0", "+0.03"])
    inset.tick_params(labelsize=7.8, pad=2)
    inset.spines["left"].set_visible(False)
    summary(0.035, f"n = {len(diffs)} matched, p = {null['exact_p']:g}", SLATE)


def main():
    d = json.loads((DATA / "exp18_bistable_pfc_results.json").read_text())
    fig, (a, b, c, recordings) = canvas(
        "Working-memory recall, hub lesions and prefrontal cue priority",
        ["Six-ring S₄ recall after dominant-hub lesion", "Three-ring jamming and four-ring rescue",
         "Conductance-LIF capacity after Hub 0 lesion", "Alleman macaque PFC dynamics"],
    )
    lesions(a, d["part_a"], d["device"].upper())
    jamming(b, d["part_a"])
    capacity(c, d["part_b"], d["device"].upper())
    pfc(recordings, d["part_c"])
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
