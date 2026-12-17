"""Render the Experiment 3 figure from the archived BioHPC outputs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp3"
OUTPUT = ROOT / "figures/biohpc/fig_biohpc_3_maze_and_evidence"
WIDTH, HEIGHT = 14.4, 8.4
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
CORAL, CRIMSON, SLATE = "#D95F02", "#C0392B", "#64748B"
WALL, GOLD, GRID = "#1E293B", "#FFE2A0", "#DCE2E7"
CAPACITIES = ("full", "64_landmark")
TAUS = (8, 32, 128)
DETECTORS = (
    ("neg_log_Z", r"$-\log Z$  (trivial irrep)", TEAL),
    ("energy_T1", "Energy  (T = 1)", BLUE),
    ("bg_lr", "Background LR", BLUE),
    ("entropy", r"Entropy  $H(p(g\mid y))$", SLATE),
    ("unc_maxp", r"$1-\max_g\, p(g\mid y)$", SLATE),
    ("euclid", "Euclidean distance", SLATE),
)


def load_data():
    with (DATA / "exp3_maze_results.json").open() as f:
        results = json.load(f)
    with (DATA / "exp3_horizon_crossover.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    test_ids = {int(r["maze_id"]) for r in rows if r["split"] == "test"}
    assert test_ids == set(range(32, 64))
    groups = {}
    for cap in CAPACITIES:
        for regime in ("fixed", "geometric"):
            for tau in TAUS:
                subset = sorted(
                    (r for r in rows if r["split"] == "test" and r["capacity"] == cap
                     and r["regime"] == regime and int(r["tau"]) == tau),
                    key=lambda r: int(r["maze_id"]),
                )
                np.testing.assert_equal([int(r["maze_id"]) for r in subset], sorted(test_ids))
                key = f"{cap}__{regime}__tau{tau}"
                summary = results["horizon_summary"][key]
                assert summary["n_test_mazes"] == len(subset)
                ll = {k: np.array([float(r[k]) for r in subset])
                      for k in ("ll_ht", "ll_sr", "ll_mix", "delta_ht_minus_sr")}
                delta = ll["delta_ht_minus_sr"]
                np.testing.assert_allclose(delta, ll["ll_ht"] - ll["ll_sr"], atol=1e-14)
                for k, values in ll.items():
                    np.testing.assert_allclose(values.mean(), summary[k + "_mean"])
                np.testing.assert_allclose(delta.std(ddof=1) / np.sqrt(len(delta)),
                                           summary["delta_ht_minus_sr_se"])
                np.testing.assert_equal((delta > 0).mean(), summary["frac_mazes_ht_wins"])
                groups[cap, regime, tau] = delta
    with np.load(DATA / "exp3_hero_maze_maps.npz") as archive:
        maps = dict(archive)
    closed, opened = (maps[k].astype(bool) for k in ("wall_base", "wall_viol"))
    assert closed.shape == opened.shape == (24, 24)
    np.testing.assert_array_equal(np.argwhere(closed != opened), maps["door_cells"])
    assert not opened[tuple(maps["door_cells"].T)].any()
    assert not closed[tuple(maps["start_rc"])]
    for k in ("ht_32_map", "sr_32_map", "ht_64_map", "viol_64_map"):
        np.testing.assert_array_equal(np.isnan(maps[k]), opened if k == "viol_64_map" else closed)
        np.testing.assert_allclose(np.nansum(maps[k]), 1, atol=1e-6)
    return results, groups, maps, len({r["maze_id"] for r in rows})


# Coordinates are in page inches, measured from the upper left.
def axes(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])


def label(fig, x, y, s, size=9, color=NAVY, **kwargs):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, s, va="center", fontsize=size,
                    color=color, **kwargs)


def rule(fig, x0, x1, y):
    fig.add_artist(Line2D([x0 / WIDTH, x1 / WIDTH], [1 - y / HEIGHT] * 2,
                          transform=fig.transFigure, color=GRID, linewidth=0.8))


def heading(fig, x, y, letter, title, size):
    label(fig, x, y, letter, size, TEAL, weight="bold")
    label(fig, x + (0.39 if letter.startswith("A") else 0.32), y,
          title, size, weight="bold")


def hero_maps(fig, maps):
    locations = (0.53, 3.65, 6.77, 9.98)
    titles = ("Half-Time place code", "Discounted SR", "Opened shortcut", "Trivial-irrep surprise")
    subtitles = (r"$P^{32}(x\mid x_0)$  ·  fixed horizon",
                 r"$(1-\gamma)M_\gamma(x\mid x_0)$  ·  mean horizon 32",
                 r"$P_{\rm viol}^{64}(x\mid x_0)$  ·  fixed horizon",
                 r"$-\log Z(y)$  ·  base model, horizon 64")
    keys = ("ht_32_map", "sr_32_map", "viol_64_map", "neg_log_Z_map")
    prob_cmap = colors.LinearSegmentedColormap.from_list(
        "endpoint", ["#F4F7F7", "#CEE8E2", "#80C8BB", "#339C94", "#126960", "#063A43"])
    score_cmap = colors.LinearSegmentedColormap.from_list(
        "surprise", ["#30345C", "#53669A", "#8F93B1", "#E4B987", "#FFE590"])
    # A cube-root scale resolves low-probability tails while retaining zero.
    prob_norm = colors.PowerNorm(1 / 3, vmin=0, vmax=0.10)
    closed = maps["wall_base"].astype(bool)
    score = maps["neg_log_Z_map"][~closed]
    score_norm = colors.Normalize(np.floor(score.min()), np.ceil(score.max()))
    start_r, start_c = maps["start_rc"]
    r0, c0 = maps["door_cells"].min(axis=0)
    r1, c1 = maps["door_cells"].max(axis=0)
    images = []
    for i, (x, title, sub, key) in enumerate(zip(locations, titles, subtitles, keys)):
        heading(fig, x, 1.02, f"A{i + 1}", title, 12.1)
        label(fig, x, 1.28, sub, 9.2)
        ax = axes(fig, x, 1.47, 2.49, 2.49)
        ax.set_facecolor(WALL)
        mask = maps["wall_viol"].astype(bool) if i == 2 else closed
        img = ax.imshow(np.ma.array(maps[key], mask=mask), interpolation="nearest",
                        cmap=score_cmap if i == 3 else prob_cmap,
                        norm=score_norm if i == 3 else prob_norm)
        images.append(img)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(color=GRID, linewidth=0.55)
        ax.plot(start_c, start_r, marker="*", markersize=12, markerfacecolor=NAVY,
                markeredgecolor="white", markeredgewidth=1.1, zorder=4)
        box = Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
                        fill=False, edgecolor=CRIMSON, linewidth=1.35, linestyle=(0, (2.2, 1.4)))
        box.set_path_effects([patheffects.Stroke(linewidth=2.6, foreground=GOLD),
                              patheffects.Normal()])
        ax.add_patch(box)

    # Single key applies to all three endpoint maps.
    cb = fig.colorbar(images[2], cax=axes(fig, 9.37, 1.94, 0.068, 1.66),
                      ticks=[0, .001, .01, .05, .10])
    cb.ax.set_yticklabels(["0", "0.1", "1", "5", "10"])
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=2, pad=2, labelsize=7.2)
    label(fig, 9.37, 1.75, "P (%)", 8.1, weight="bold")
    label(fig, 9.37, 3.78, "A1–A3", 7.3, SLATE)
    for x, key in zip(locations[:2], keys[:2]):
        p0 = maps[key][start_r, start_c]
        label(fig, x, 4.16, f"Probability at start   {p0:.1%}", 9.1)
    # The producer defines the far room by columns beyond the partition.
    far = slice(c1 + 1, None)
    before, after = (np.nansum(maps[k][:, far]) for k in ("ht_64_map", "viol_64_map"))
    label(fig, locations[2], 4.09, "Far-room mass at 64 steps", 8.2, SLATE)
    label(fig, locations[2], 4.27, f"Closed {before:.3%}  →  open {after:.2%}", 9.1)
    label(fig, locations[3], 4.16, "Surprise (nats)", 9.1)
    cb = fig.colorbar(images[3], cax=axes(fig, 11.21, 4.085, 1.26, 0.070),
                      orientation="horizontal", ticks=[score_norm.vmin, score_norm.vmax])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=1, labelsize=7.3)

    # Dispersion compares the two fields in their native common unit.
    spread = [np.std(maps[k][~closed], dtype=np.float64) for k in ("neg_log_Z_map", "entropy_map")]
    label(fig, 12.71, 1.78, "Spatial SD", 10.2, weight="bold")
    label(fig, 12.71, 2.00, "Open cells · nats", 8.4, SLATE)
    mini = axes(fig, 12.72, 2.31, 1.14, 0.80)
    mini.set(xlim=(0, max(spread) * 1.06), ylim=(-0.36, 1.48))
    for i, (name, val, color) in enumerate(zip((r"$-\log Z$", "Entropy"), spread, (TEAL, SLATE))):
        y = 1 - i
        mini.barh(y, val, height=.19, color=color)
        mini.text(0, y + .18, name, va="bottom", fontsize=8.6)
        mini.text(mini.get_xlim()[1], y + .18, f"{val:.2f}", ha="right", va="bottom", fontsize=8.6)
    mini.axis("off")


def crossover(fig, results, groups):
    x = 0.53
    heading(fig, x, 4.64, "B", "Horizon crossover", 15)
    n = len(groups["full", "fixed", 8])
    label(fig, x, 4.97, f"Each dot is a held-out maze (n = {n}). Bars show paired means with 95% CIs.", 9.5)
    ax = axes(fig, 1.03, 5.52, 5.50, 1.89)
    series = [("fixed", TEAL, "#C8E5DF"), ("geometric", CORAL, "#F5D9BC")]
    handles = [Patch(facecolor=TEAL, label="Known fixed"), Patch(facecolor=CORAL, label="Unknown geometric"),
               Patch(facecolor=SLATE, label="Full state"),
               Patch(facecolor="white", hatch="////", edgecolor=SLATE, label="64-landmark")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x / WIDTH, 1 - 5.26 / HEIGHT),
               ncol=4, borderaxespad=0, frameon=False, handlelength=1.5, columnspacing=1.35,
               handletextpad=.45, fontsize=8.4)
    for it, tau in enumerate(TAUS):
        for ir, (regime, color, light) in enumerate(series):
            for ic, cap in enumerate(CAPACITIES):
                values = groups[cap, regime, tau]
                pos = it + (-.32, -.15, .10, .27)[2 * ir + ic]
                # Separate each maze cloud horizontally from its mean and CI.
                jitter = np.random.default_rng(32).uniform(-.033, .033, n)
                ax.scatter(pos + .065 + jitter, values, s=5.8, color=color,
                           alpha=.42, edgecolors="none", zorder=3)
                avg = values.mean()
                # Two-sided Student's t CI, 32 independent maze differences (31 df).
                half_ci = 2.039513446396408 * values.std(ddof=1) / np.sqrt(n)
                ax.bar(pos - .027, avg, width=.082, facecolor=light if ic else color,
                       hatch="////" if ic else None, edgecolor=color, linewidth=.7, zorder=2)
                ax.errorbar(pos - .027, avg, yerr=half_ci, fmt="none", ecolor=NAVY,
                            elinewidth=1.05, capsize=2.2, zorder=4)
    ax.axhline(0, color=NAVY, linewidth=1.05)
    ax.set(xlim=(-.48, 2.52), ylim=(-.15, .15), xticks=range(3),
           xticklabels=[f"τ = {tau}" for tau in TAUS], yticks=[-.10, -.05, 0, .05, .10])
    ax.set_ylabel("Δ log likelihood, HT − SR (nats)", fontsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=.55)
    ax.set_axisbelow(True)
    ax.text(.015, .995, "Half-Time Place Code wins ↑", transform=ax.transAxes,
            va="top", fontsize=8, color=TEAL)
    ax.text(.015, .005, "Discounted SR wins ↓", transform=ax.transAxes,
            va="bottom", fontsize=8, color=CORAL)
    fixed = [(groups[c, "fixed", t] > 0).mean() for c in CAPACITIES for t in TAUS]
    full_sr = [(groups["full", "geometric", t] < 0).mean() for t in TAUS]
    comp_sr = ", ".join(f"{(groups['64_landmark', 'geometric', t] < 0).mean():.0%}" for t in TAUS)
    label(fig, x, 7.86, f"Maze wins    Fixed HT  {min(fixed):.0%}–{max(fixed):.0%}"
          f"     ·     Geometric SR  {min(full_sr):.0%}–{max(full_sr):.0%} full  /  {comp_sr} compressed",
          8.1, SLATE)
    recon = results["recon_errors"]
    err = max(v["max_gram_inf_err"] for v in recon.values())
    r = recon["tau32"]
    label(fig, x, 8.15, f"Max Gram error  {err:.2e}     ·     64-landmark L1 at τ = 32"
          f"    HT {r['mean_ht_comp_l1']:.3f}  /  SR {r['mean_sr_comp_l1']:.3f}", 8.5,
          bbox=dict(boxstyle="round,pad=.40", facecolor="#F0F5F5", edgecolor="none"))


def detection(fig, results):
    x = 7.03
    heading(fig, x, 4.64, "C", "Distance-matched map-violation detection", 15)
    label(fig, x, 4.97, r"Unknown $C_4$ sensor rotation", 10)
    handles = [Line2D([], [], ls="", marker=m, markeredgecolor=NAVY, markerfacecolor=fc,
                      markersize=5, label=s) for m, fc, s in
               (("o", NAVY, "Full state"), ("D", "white", "64-landmark"))]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(13.94 / WIDTH, 1 - 4.97 / HEIGHT),
               ncol=2, frameon=False, borderaxespad=0, columnspacing=1, handletextpad=.2, fontsize=8.5)
    label(fig, x, 5.34, "Detector", 9.3, weight="bold")
    label(fig, 8.66, 5.34, "Maze-mean AUROC ± SE", 9.3, weight="bold")
    label(fig, 11.48, 5.34, "TPR at 5% validation FPR", 9.3, weight="bold")
    au = axes(fig, 8.69, 5.53, 1.78, 1.91)
    tp = axes(fig, 11.49, 5.53, 1.76, 1.91)
    au.set(xlim=(.43, .74), xticks=[.45, .50, .60, .70])
    tp.set(xlim=(0, .31), xticks=[0, .1, .2, .3], xticklabels=["0", "10%", "20%", "30%"])
    au.axvline(.5, color=SLATE, dashes=(2, 3), linewidth=.8)
    ood = results["ood_summary"]
    for ax in (au, tp):
        ax.set(ylim=(5.5, -.5), yticks=[])
        ax.xaxis.grid(True, linewidth=.55, color=GRID)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
    for i, (key, name, color) in enumerate(DETECTORS):
        row_y = 5.53 + (i + .5) * 1.91 / len(DETECTORS)
        label(fig, x, row_y, name, 9.4, color=color if i == 0 else NAVY,
              weight="bold" if i == 0 else "normal")
        for j, cap in enumerate(CAPACITIES):
            s = ood[cap][key]
            offset = (-.17, .17)[j]
            y = i + offset
            marker = dict(marker=("o", "D")[j], markersize=(4.6, 4.2)[j],
                          markerfacecolor=("white" if j else color), markeredgecolor=color,
                          markeredgewidth=.85)
            au.errorbar(s["auroc_maze_mean"], y, xerr=s["auroc_maze_se"], fmt="none",
                        ecolor=color, elinewidth=1, capsize=2)
            au.plot(s["auroc_maze_mean"], y, **marker)
            tpr = s["tpr_at_val_5pct_fpr"]
            tp.hlines(y, 0, tpr, color=color, alpha=.45 if j else .85, linewidth=.95)
            tp.plot(tpr, y, **marker)
            text_y = row_y + offset * 1.91 / len(DETECTORS)
            for xx, value in [(11.03, f"{s['auroc_maze_mean']:.3f}"), (13.86, f"{tpr:.1%}")]:
                label(fig, xx, text_y, value, 7.1, color if j == 0 else SLATE, ha="right")
    full = {k: ood["full"][k]["tpr_at_val_5pct_fpr"] for k, _, _ in DETECTORS}
    ratios = [full["neg_log_Z"] / full[k] for k in ("entropy", "unc_maxp", "euclid")]
    label(fig, x, 7.86, f"Full-state sensitivity gain   {ratios[0]:.1f}× vs entropy"
          f"   ·   {ratios[1]:.1f}× vs 1 − max p   ·   {ratios[2]:.1f}× vs distance", 8.6,
          color=TEAL, weight="bold")
    dev = max(ood[c]["energy_minus_neglogZ_max_dev_from_log4"] for c in CAPACITIES)
    label(fig, x, 8.15, r"Energy $(T=1) = -\log Z - \log 4$" + f"     ·     Verified max deviation  {dev:.2e}",
          8.8, bbox=dict(boxstyle="round,pad=.40", facecolor="#F0F5F5", edgecolor="none"))


def main():
    results, groups, maps, count = load_data()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9, "text.color": NAVY, "axes.labelcolor": NAVY,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "hatch.linewidth": .55, "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    label(fig, .53, .34, "Endpoint prediction and map-violation detection in reflecting mazes",
          20.5, weight="bold")
    label(fig, .53, .71,
          f"Experiment 3   /   {count} connected 24 × 24 mazes   /   Two-cell walls   /   Test maze #32 below",
          10, SLATE)
    handles = [Line2D([], [], ls="", marker="*", markerfacecolor=NAVY, markeredgecolor="white",
                      markersize=12, label="Starting cell"),
               Patch(facecolor="white", edgecolor=CRIMSON, linestyle="--", label="Shortcut door")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(13.94 / WIDTH, 1 - .71 / HEIGHT),
               ncol=2, frameon=False, handlelength=1.5, handletextpad=.45, fontsize=9)
    hero_maps(fig, maps)
    rule(fig, .53, 13.92, 4.40)
    crossover(fig, results, groups)
    detection(fig, results)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
