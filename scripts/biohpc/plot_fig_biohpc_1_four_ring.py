"""Render the four-ring lesion figure from the archived Experiment 1 outputs."""

import csv
import json
from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp1"
OUT = ROOT / "figures/biohpc/fig_biohpc_1_four_ring_lesion"
W, H = 14.2, 8.4
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
CORAL, CRIMSON, GOLD, SLATE = "#D95F02", "#C0392B", "#E6A817", "#64748B"
LIGHT, GRID = "#F1F5F6", "#D7E0E3"
RATE = LinearSegmentedColormap.from_list("ring_rate", [NAVY, "#15696F", "#55B5A5", "#FADC73"])
RECALL = LinearSegmentedColormap.from_list("recall", ["#F7FAFA", "#B9DDD4", "#469D94", "#105D62"])
LESIONS = ["DH_lesion_leaf", "C4_lesion_any", "DH_lesion_hub", "Star_lesion_leaf", "Star_lesion_hub"]
NAMES = dict(zip(LESIONS, ["DH leaf", "C4 any", "DH hub", "Star leaf", "Star hub"]))
COLORS = dict(zip(LESIONS, [TEAL, BLUE, CORAL, "#8A6511", SLATE]))
# Order of physical ring IDs along each surviving P3. For K3 and isolated
# vertices use increasing ring ID, since neither graph defines a unique path.
ORDER = dict(zip(LESIONS, [(0, 1, 3), (1, 2, 3), (2, 1, 3), (2, 0, 3), (1, 2, 3)]))
PERMS = ["123", "213", "132", "231", "312", "321"]
PRIMARY = (0.05, 6.0)


def read_data():
    # Trusted repository archive. Only graph metadata are pickled object arrays.
    with np.load(DATA / "exp1_hero_rasters.npz", allow_pickle=True) as archive:
        rasters = {}
        for key in archive:
            label, field = key.split("__")
            rasters.setdefault(label, {})[field] = archive[key]
    report = json.loads((DATA / "exp1_four_ring_wm_results.json").read_text())
    summaries = {(c["label"], c["eta"], c["kappa_c"]): c for c in report["conditions"]}
    curves, matrix = {}, {}
    for name, table in [("recall_curves", curves), ("lesion_matrices", matrix)]:
        with (DATA / f"exp1_{name}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["label"], float(row["eta"]), float(row["kappa_c"])
                if table is curves:
                    table.setdefault(key, []).append([float(row[k]) for k in
                                                      ("time_s", "neural_recall", "ctmc_recall")])
                else:
                    target = tuple(map(int, row["target"]))
                    table.setdefault(key, {})[target] = [float(row[k]) for k in
                        ("neural_recall_2s", "ctmc_recall_2s", "median_err_deg")]

    assert summaries.keys() == curves.keys() == matrix.keys()
    for key, summary in summaries.items():
        curves[key] = np.array(curves[key]).T
        time, neural, ctmc = curves[key]
        assert np.all(np.diff(time) > 0) and (time[0], time[-1]) == (0, 2)
        expected = [summary["final_recall_mean"], summary["ctmc_final_recall_mean"]]
        np.testing.assert_allclose([neural[-1], ctmc[-1]], expected, atol=1e-7)
        rows = matrix[key]
        np.testing.assert_allclose(np.mean(list(rows.values()), axis=0)[:2], expected, atol=1e-7)
        assert len(rows) == summary["n_targets"]
        for p in summary["per_target_recall"]:
            np.testing.assert_array_equal(np.array(rows[tuple(p["target"])])[[0, 2]],
                                          [p["recall_2s"], p["median_err_deg"]])
    return rasters, summaries, curves, matrix, report["preflight"]


# All page coordinates are inches from the upper left, including the axis
# rectangles. Fixed gutters keep labels and tables aligned across the panels.
def axes(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(fig, x, y, s, size=8, color=NAVY, weight="normal", ha="left", **kw):
    return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, weight=weight,
                    ha=ha, va="center", **kw)


def box(fig, x, y, w, h, color, z=-1):
    fig.add_artist(Rectangle((x/W, 1-(y+h)/H), w/W, h/H, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=z))


def rule(fig, x1, x2, y, color=GRID):
    fig.add_artist(Line2D([x1/W, x2/W], [1-y/H]*2, transform=fig.transFigure,
                          color=color, linewidth=0.65))


def heading(fig, x, y, letter, title, subtitle):
    label(fig, x, y, letter, 16, weight="bold")
    label(fig, x + .35, y, title, 13.3, weight="bold")
    label(fig, x + .35, y + .27, subtitle, 9, SLATE)


def relay_windows(r):
    """Recover exact intervals from post-step timers (0.5-ms integration step).

    The saved samples are 10 ms apart. A nonzero countdown at a sample fixes
    the end step and thus the onset and both stage boundaries.
    """
    dt, total = .0005, 140
    steps = np.rint(r["t"] / dt).astype(int)
    windows = []
    for edge, timers in enumerate(r["relay_active"].T):
        predicted = np.zeros_like(timers)
        busy = timers > 0
        for end in np.unique(steps[busy] + timers[busy]):
            start = end - total
            mask = (steps > start) & (steps < end)
            predicted[mask] = end - steps[mask]
            windows.append((edge, np.array([start, start+40, start+110, end]) * dt))
        np.testing.assert_array_equal(predicted, timers)
    return windows


def trial_outcome(r):
    slots = np.delete(np.arange(4), int(r["lesion_slot"]))
    rates = r["ring_r"]
    assert rates.shape == (len(r["t"]), 4, 128) and not rates[:, int(r["lesion_slot"])].any()
    harmonic = rates @ np.exp(2j * np.pi * np.arange(128) / 128) / 128
    delta = np.angle(np.exp(1j * (np.angle(harmonic[:, slots]) - r["ring_phase"][:, slots])))
    np.testing.assert_allclose(delta, 0, atol=1e-5)
    phase = r["ring_phase"][-1, slots]
    dist = np.abs(np.angle(np.exp(1j * (phase[:, None] - r["init_phases"][slots]))))
    final = slots[dist.argmin(axis=1)]
    error = np.rad2deg(abs(np.angle(np.exp(1j * (phase - r["target_cues"][slots])))))
    success = np.all(error < 20) and np.all(abs(harmonic[-1, slots]) > .15)
    return "".join(map(str, final)), "".join(map(str, r["target_perm"])), success


def panel_a(fig, rasters):
    _, n_rings, n_units = rasters["C4_lesion_any"]["ring_r"].shape
    heading(fig, .28, .28, "A", "Relay activity after ring loss",
            f"Single trials  ·  {n_rings} rings × {n_units} units  ·  matched target cues (dashed)")
    stage_colors = [BLUE, CORAL, GOLD]
    y_rows = [1.10, 1.38, 1.96, 2.54]
    heights = [.22, .53, .53, .53]
    for i, (key, title, x, width) in enumerate([
        ("C4_lesion_any", "C4 lesion", .84, 4.36),
        ("Star_lesion_hub", "Star hub lesion", 5.53, 1.85),
    ]):
        r = rasters[key]
        windows = relay_windows(r)
        state, target, success = trial_outcome(r)
        label(fig, x, .81, title, 10.4, weight="bold")
        n = len(windows)
        label(fig, x, .995, f"{n} {'swap' if n == 1 else 'swaps'}  ·  {state} at 2 s  ·  cue {target}", 8.1, SLATE)
        print(f"{key}: completed transfers = {n}, final {state}, target {target}, recall {bool(success)}")
        t = r["t"]
        half_dt = (t[1] - t[0]) / 2
        bins = r["ring_r"].shape[2]
        for slot, (y, h) in enumerate(zip(y_rows, heights)):
            ax = axes(fig, x, y, width, h)
            ax.imshow(r["ring_r"][:, slot].T, origin="lower", aspect="auto",
                      interpolation="nearest", cmap=RATE, vmin=0, vmax=1,
                      extent=[t[0]-half_dt, t[-1]+half_dt, -180/bins, 360-180/bins])
            ax.set(xlim=(0, 2), ylim=(-180/bins, 360-180/bins))
            ax.set_axis_off()
            if slot == int(r["lesion_slot"]):
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#EFF1F2",
                                       hatch="////", edgecolor="#D0D6D8", lw=0))
                ax.text(.5, .5, "Silenced Ring", transform=ax.transAxes, ha="center",
                        va="center", color=CRIMSON, size=8, weight="bold",
                        bbox=dict(facecolor="#EFF1F2", edgecolor="none", pad=.4))
            else:
                cue = np.rad2deg(r["target_cues"][slot]) % 360
                ax.axhline(cue, color="white", lw=.85, ls=(0, (4, 4)))
                if i == 0:
                    ax.annotate(f"$c_{slot}$", xy=(1, cue), xycoords=("axes fraction", "data"),
                                xytext=(3, 0), textcoords="offset points", va="center", size=8)
            if i == 0:
                label(fig, x-.10, y+h/2, f"M{slot}", 9.2, weight="bold", ha="right")
        ax = axes(fig, x, 3.14, width, .25)
        edges = r["intact_edges"]
        rows = max(1, len(edges))
        ax.set(xlim=(0, 2), ylim=(rows-.5, -.5), xticks=[0, 1, 2], yticks=[])
        for j in range(rows):
            ax.axhspan(j-.42, j+.42, color=LIGHT, lw=0)
        for edge, bounds in windows:
            for start, stop, color in zip(bounds[:-1], bounds[1:], stage_colors):
                ax.broken_barh([(start, stop-start)], (edge-.42, .84), facecolor=color, lw=0)
        if len(windows) == 1:
            edge, bounds = windows[0]
            ax.annotate(f"{1000*bounds[0]:g}–{1000*bounds[-1]:g} ms", (bounds[-1], edge),
                        xytext=(4, 0), textcoords="offset points", va="center", size=7, color=NAVY)
        if len(edges):
            ax.set_yticks(np.arange(rows), ["↔".join(map(str, e)) for e in edges], fontsize=7)
            ax.tick_params(axis="y", length=0, pad=4)
        else:
            ax.text(1, 0, "No surviving relay edges", ha="center", va="center", color=SLATE, size=7.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=2, pad=2, labelsize=7.4)
    label(fig, 3.04, 3.68, "Elapsed time (s)", ha="center")
    label(fig, 6.45, 3.68, "Elapsed time (s)", ha="center")
    label(fig, .32, 3.98, "Relay", weight="bold")
    for x, s, color in zip([.88, 1.60, 2.64], ["Copy", "Overwrite", "Settle"], stage_colors):
        box(fig, x, 3.935, .12, .09, color)
        label(fig, x+.18, 3.98, s)
    label(fig, 3.57, 3.98, "Phase ↑  0–360°", color=SLATE)
    label(fig, 5.06, 3.98, "Rate", weight="bold")
    grad = axes(fig, 5.67, 3.924, 1.28, .10)
    grad.imshow(np.linspace(0, 1, 256)[None, :], cmap=RATE, aspect="auto")
    grad.set_axis_off()
    label(fig, 5.60, 3.98, "0", ha="right")
    label(fig, 7.03, 3.98, "1")


def raw_target(order, perm):
    # CSV targets index destination slots in ascending physical-ID order.
    desired = dict(zip(order, (order[int(i)-1] for i in perm)))
    return tuple(desired[slot] for slot in sorted(order))


def panel_b(fig, summaries, matrix):
    heading(fig, 7.72, .28, "B", "Recall depends on the target permutation",
            r"Neural recall at 2 s  ·  $\eta = 0.05$, $\kappa_c = 6$  ·  successes / trials")
    x, y, w, h = 9.23, 1.17, 4.66, 2.20
    for j, (name, perm) in enumerate(zip(["Id", "Adj-1", "Adj-2", "3-Cyc-A", "3-Cyc-B", "End-Swap"], PERMS)):
        cx = x+(j+.5)*w/6
        label(fig, cx, .84, name, 8.4, weight="bold", ha="center")
        label(fig, cx, 1.045, perm, 8, SLATE, ha="center")
    label(fig, 7.79, .84, "Lesion", 8.4, weight="bold")
    label(fig, 7.79, 1.045, "Ring order", 8, SLATE)
    vals = np.array([[matrix[k, *PRIMARY][raw_target(ORDER[k], p)][0] for p in PERMS] for k in LESIONS])
    ax = axes(fig, x, y, w, h)
    ax.imshow(vals, vmin=0, vmax=1, cmap=RECALL, interpolation="nearest", aspect="auto")
    ax.set_axis_off()
    for i, (k, graph) in enumerate(zip(LESIONS, ["K₃", "P₃", "P₃", "P₃", "isolated"])):
        mid = y + (i+.5)*h/5
        label(fig, 7.79, mid-.08, f"{NAMES[k]} · {graph}", 8.8, weight="bold")
        label(fig, 7.79, mid+.092, "–".join(map(str, ORDER[k])), 8.2, SLATE)
        n = summaries[k, *PRIMARY]["n_seeds"]
        for j, val in enumerate(vals[i]):
            count = round(val*n)
            np.testing.assert_allclose(count/n, val, atol=1e-7)
            percent = f"{100*count/n:.1f}".removesuffix(".0")
            color = "white" if val >= .73 else NAVY
            ax.text(j, i-.14, percent+"%", size=9, weight="bold", color=color, ha="center", va="center")
            ax.text(j, i+.22, f"{count}/{n}", size=7, color=color, ha="center", va="center")
    for border in np.arange(.5, 5):
        ax.axvline(border, color="white", lw=1)
    for border in np.arange(.5, 4):
        ax.axhline(border, color="white", lw=1)
    ax.add_patch(Rectangle((4.53, .53), .94, 2.94, fill=False, edgecolor=GOLD, lw=2))
    key = LESIONS[1]
    end = raw_target(ORDER[key], "321")
    low = matrix[key, .05, 2][end][0]
    box(fig, 7.79, 3.53, .045, .51, GOLD)
    label(fig, 7.94, 3.65, "Saddle barrier in the three-swap path endpoint exchange", 9.5, weight="bold")
    label(fig, 7.94, 3.91, rf"C4 target 321 falls from {100*low:.1f}% to {100*vals[1,-1]:.1f}% as $\kappa_c$ rises from 2 to 6. "
          rf"K$_3$ reaches {100*vals[0,-1]:g}% at $\kappa_c = 6$.", 8.4)


def panel_c(fig, summaries, curves):
    heading(fig, .28, 4.46, "C", "Time course of working-memory recall",
            r"Probability of matching all surviving cues  ·  $\eta = 0.05$, $\kappa_c = 6$")
    ax = axes(fig, .93, 5.40, 4.14, 2.36)
    for k in LESIONS:
        t, neural, ctmc = curves[k, *PRIMARY]
        ax.plot(t, neural*100, color=COLORS[k], lw=1.9)
        ax.plot(t, ctmc*100, color=COLORS[k], lw=1.15, ls=(0, (3.3, 2.5)),
                path_effects=[path_effects.withStroke(linewidth=2.6, foreground="white")])
        ax.plot(t[-1], neural[-1]*100, "o", ms=4, color=COLORS[k], clip_on=False)
    ax.set(xlim=(0, 2), ylim=(0, 103), xticks=np.linspace(0, 2, 5), yticks=range(0, 101, 25),
           xlabel="Elapsed time (s)", ylabel="Recall probability (%)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=NAVY, lw=1.9),
               Line2D([], [], color=NAVY, lw=1.15, ls=(0, (3.3, 2.5)))]
    ax.legend(handles, ["Neural rate model", "Exact CTMC (Gillespie)"], loc="lower left",
              bbox_to_anchor=(0, 1.055), ncol=2, frameon=False, borderaxespad=0, handlelength=2.5)
    x = 5.36
    label(fig, x, 5.42, "Neural recall at 2 s", 10, weight="bold")
    label(fig, x, 5.65, "Mean [bootstrap 95% CI], %", 8, SLATE)
    rank = sorted(LESIONS, key=lambda k: summaries[k, *PRIMARY]["final_recall_mean"], reverse=True)
    for i, k in enumerate(rank):
        s = summaries[k, *PRIMARY]
        y = 5.96+i*.46
        box(fig, x, y-.03, .15, .055, COLORS[k])
        label(fig, x+.23, y, NAMES[k], 9, weight="bold")
        mean, lo, hi = [100*s["final_recall_"+k] for k in ["mean", "ci_lo", "ci_hi"]]
        label(fig, x+.23, y+.20, f"{mean:.1f}  [{lo:.1f}, {hi:.1f}]", 8.6)


def panel_d(fig, summaries, preflight):
    heading(fig, 7.72, 4.46, "D", "Noise sensitivity and relay contention",
            "Two-second neural recall with bootstrap 95% intervals")
    order = ["DH_intact", "C4_intact", "Star_intact", *LESIONS]
    y, h = 5.51, 1.95
    label(fig, 7.79, 5.30, "Circuit", 8.4, weight="bold")
    for eta, xx, color, marker in [(.05, 8.98, TEAL, "o"), (.15, 10.14, CORAL, "D")]:
        fig.add_artist(Line2D([xx/W], [1-5.02/H], transform=fig.transFigure, color=color,
                              marker=marker, markersize=4, lw=0, mfc=color if eta==.05 else "white"))
        label(fig, xx+.11, 5.02, f"η = {eta:.2f}", 8.3)
    for x, kappa in [(8.95, 2), (10.86, 6)]:
        w = 1.64
        label(fig, x+w/2, 5.30, rf"$\kappa_c = {kappa}$", 9.3, weight="bold", ha="center")
        ax = axes(fig, x, y, w, h)
        ax.set(xlim=(-4, 104), ylim=(7.5, -.5), xticks=[0, 50, 100], yticks=[])
        ax.axvspan(0, 100, color="#FAFBFB", zorder=-2)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.axhline(2.5, color=GRID, lw=.8)
        ax.spines[["left", "bottom"]].set_visible(False)
        for j, k in enumerate(order):
            for eta, dy, c, marker in [(.05, -.17, TEAL, "o"), (.15, .17, CORAL, "D")]:
                s = summaries[k, eta, kappa]
                mean, lo, hi = [100*s["final_recall_"+key] for key in ["mean", "ci_lo", "ci_hi"]]
                ax.errorbar(mean, j+dy, xerr=[[mean-lo], [hi-mean]], color=c, fmt=marker,
                            ms=3.4, elinewidth=1.2, capsize=1.8,
                            mfc=c if eta==.05 else "white", mew=.9)
        ax.tick_params(axis="x", labelsize=7.5, length=2, pad=1)
    label(fig, 10.70, 7.74, "Recall probability (%)", ha="center")
    label(fig, 13.20, 5.03, r"$\eta = 0.05$, $\kappa_c = 6$", 8.3, SLATE, ha="center")
    label(fig, 12.95, 5.30, "Recall", 8.1, weight="bold", ha="center")
    label(fig, 13.63, 5.30, "Blocked¹", 8.1, weight="bold", ha="center")
    for j, k in enumerate(order):
        yy = y+(j+.5)*h/8
        name = NAMES.get(k, k.replace("_", " "))
        label(fig, 7.79, yy, name, 8.5, weight="bold" if j<3 else "normal")
        s = summaries[k, *PRIMARY]
        label(fig, 12.95, yy, f"{100*s['final_recall_mean']:.1f}%", 8.5, ha="center")
        label(fig, 13.63, yy, f"{s['mean_blocked_per_trial']:.2f}", 8.5, ha="center")
    rule(fig, 7.79, 13.93, y+3*h/8)
    label(fig, 13.93, 7.72, "¹ Blocked proposals per trial", 7.4, SLATE, ha="right")
    box(fig, 7.79, 7.92, 6.14, .32, LIGHT)
    verified = round(100*preflight["isolated_swap_100_accuracy"])
    err = preflight["isolated_swap_median_err_deg"]
    tv = [c["neutral_audit"]["tv_wall_vs_prop"] for c in summaries.values() if c["neutral_audit"]]
    label(fig, 7.91, 8.08, f"Isolated swaps   {verified}/100  ·  median error {err:.2f}°", 8.1)
    label(fig, 13.81, 8.08, f"Neutral TV(wall, proposal)   {min(tv):.3f}–{max(tv):.3f}", 8.1, ha="right")


def main():
    rasters, summaries, curves, matrix, preflight = read_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": NAVY,
                         "axes.labelcolor": NAVY, "axes.edgecolor": SLATE, "axes.linewidth": .65,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.color": SLATE,
                         "ytick.color": SLATE, "pdf.fonttype": 42, "hatch.linewidth": .5,
                         "savefig.facecolor": "white", "axes.labelpad": 6})
    fig = plt.figure(figsize=(W, H), facecolor="white")
    panel_a(fig, rasters)
    panel_b(fig, summaries, matrix)
    rule(fig, .28, 13.93, 4.19)
    panel_c(fig, summaries, curves)
    panel_d(fig, summaries, preflight)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png"]:
        fig.savefig(OUT.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
