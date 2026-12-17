"""Plot the saved Gardner and Alleman benchmarks. Run with python3 -W error."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "biohpc"
OUTPUT = ROOT / "figures" / "biohpc" / "fig_biohpc_2_real_data_discovery"
WIDTH, HEIGHT = 14.4, 8.8
INK, NAVY, TEAL = "#182f3a", "#183f5a", "#007e79"
CORAL, SLATE, MUTED = "#c45d42", "#768796", "#506675"
GRID, RULE = "#e6ebed", "#c8d3d6"
MODELS = {
    "cayley_T1": ("Cayley (T = 1)", TEAL, "-"),
    "sinkhorn_T1": ("Sinkhorn (T = 1)", "#4265a2", "-."),
    "sinkhorn_T05": ("Sinkhorn (T = ½)", "#a65a84", "--"),
    "cue_selection_error": ("Cue-selection error", "#a77824", ":"),
}
SESSION_COLORS = ["#41364c", "#8b6157", "#514568", "#946d83", "#66645c"]


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


# Layout coordinates are inches from the top left on a fixed publication page.
def box(fig, x, y, width, height):
    return fig.add_axes([x / WIDTH, 1 - (y + height) / HEIGHT,
                         width / WIDTH, height / HEIGHT])


def label(fig, x, y, value, size=9, color=INK, **kwargs):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, value, fontsize=size, color=color,
                    va="center", **kwargs)


def rule(fig, x, y, end, color=RULE, lw=0.8, style="-"):
    fig.add_artist(Line2D([x / WIDTH, end / WIDTH], [1 - y / HEIGHT] * 2,
                          transform=fig.transFigure, color=color, lw=lw,
                          linestyle=style, solid_capstyle="butt"))


def section(fig, y, experiment, study, sample):
    label(fig, .32, y, experiment, 9.2, TEAL, weight="bold")
    label(fig, 1.66, y, study, 11.3, weight="semibold")
    label(fig, 14.04, y, sample, 9, MUTED, ha="right")
    rule(fig, .32, y + .20, 14.04)


def heading(fig, x, y, letter, title, subtitle):
    label(fig, x, y, letter, 18.5, weight="bold")
    label(fig, x + .37, y, title, 15, weight="semibold")
    label(fig, x + .37, y + .30, subtitle, 9.3, MUTED)


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_linewidth(.7)
    ax.tick_params(color=RULE, labelcolor=INK, length=3, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=.7)


def fisher_field(fig, archive):
    prefix = "rat_r_day1__spikes_mod1__"
    xx, xy, yy, mask, xmin, ymin, step = [
        archive[prefix + key] for key in
        ("I_full_xx", "I_full_xy", "I_full_yy", "interior", "xmin", "ymin", "bin_size")
    ]
    ny, nx = mask.shape
    extent = (xmin, xmin + nx * step, ymin, ymin + ny * step)
    ax = box(fig, 5.44, 1.74, 1.31, 1.31)
    ax.imshow(mask, origin="lower", extent=extent, interpolation="nearest",
              cmap=ListedColormap(["#ffffff", "#eef5f3"]), vmin=0, vmax=1)
    # Spatial arrays use [y, x]. Draw delta.T @ I @ delta = 4 in arena metres.
    for iy in range(4, ny, 5):
        for ix in range(4, nx, 5):
            if mask[iy, ix]:
                tensor = [[xx[iy, ix], xy[iy, ix]], [xy[iy, ix], yy[iy, ix]]]
                eig, vec = np.linalg.eigh(tensor)
                diam = 4 / np.sqrt(eig)
                angle = np.degrees(np.arctan2(vec[1, 0], vec[0, 0]))
                center = (xmin + (ix + .5) * step, ymin + (iy + .5) * step)
                ax.add_patch(Ellipse(center, *diam, angle=angle, lw=.58,
                                     facecolor="none", edgecolor=TEAL))
    ax.set(xlim=extent[:2], ylim=(ymin - .17, extent[3]), aspect="equal")
    ax.set_axis_off()
    bar_x, bar_y = xmin + .07, ymin - .075
    ax.plot([bar_x, bar_x + .50], [bar_y, bar_y], lw=1.5, color=INK)
    ax.text(bar_x + .55, bar_y, "50 cm", va="center", size=7, color=INK)


def panel_a(fig, summary, archive):
    ax = box(fig, 1.02, 1.52, 4.04, 2.08)
    style_axes(ax, "x")
    names = {"rat_q": "Q", "rat_r_day1": "R1", "rat_r_day2": "R2", "rat_s": "S"}
    rows = sorted(summary, key=lambda r: (list(names).index(r["recording"]), r["module"]))
    positions = np.arange(len(rows))[::-1]
    observed, replay, null = [np.array([float(row[k]) for row in rows]) for k in
                              ("obs_w_120ms", "rep_w_120ms", "null_w_120ms")]
    for i in range(1, len(rows)):
        if rows[i]["recording"] != rows[i-1]["recording"]:
            ax.axhline(positions[i] + .5, color=GRID, lw=.65)
    ax.axvline(0, color=RULE, lw=1)
    ax.hlines(positions, replay, observed, color="#afc6cb", lw=1.9)
    ax.plot(observed, positions + .07, "o", color=NAVY, ms=5.9, label="Observed")
    ax.plot(replay, positions - .07, "s", mfc="white", mec=SLATE, mew=1.3, ms=4.5,
            label="Poisson replay")
    ax.plot(null, positions, "x", color=MUTED, mew=1.1, ms=4.6, label="Block shift")
    ax.set_yticks(positions, [f"{names[r['recording']]}  M{r['module'][-1]}" for r in rows])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-.24, 6.45), ylim=(-.55, len(rows) - .48), xticks=range(7),
           xlabel="Whitened cross-covariance at 120 ms")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.012), ncol=3, handlelength=1,
              handletextpad=.35, columnspacing=1.4, borderaxespad=0)
    label(fig, 5.36, 1.46, "Local Fisher ellipses", 9.2, weight="semibold")
    label(fig, 5.36, 1.66, "Poisson metric · R day 1, M1", 8.3, MUTED)
    wins = np.sum((observed > replay) & (observed > null))
    label(fig, 5.36, 3.30, f"{wins}/{len(rows)} module-days", 12.2, NAVY, weight="bold")
    label(fig, 5.36, 3.54, "above both controls", 9.3, MUTED)
    fisher_field(fig, archive)


def normalize(curves):
    curves = np.asarray(curves, dtype=float)
    return curves / curves.mean(axis=1, keepdims=True)


def sem(curves):
    return curves.std(axis=0, ddof=1) / np.sqrt(len(curves))


def panel_b(fig, modules):
    ax = box(fig, 7.97, 1.43, 4.13, 2.17)
    style_axes(ax)
    sleep = [m["sleep_box_quiescent"] for m in modules if m["sleep_box_quiescent"]]
    active = [m["lag120ms"] for m in modules]
    q = np.arange(1, 6)
    ax.axhline(1, color=RULE, lw=1)
    obs_means = np.asarray([row["q_obs_w"] for row in active], dtype=float).mean(axis=1, keepdims=True)
    rep_curves = np.asarray([row["q_rep_w"] for row in active], dtype=float) / obs_means
    for curves, color, style in [
        (rep_curves, SLATE, ":"),
        (normalize([row["q_obs_w"] for row in sleep]), CORAL, "-"),
        (normalize([row["q_obs_w"] for row in active]), NAVY, "-"),
    ]:
        mean, err = curves.mean(axis=0), sem(curves)
        ax.fill_between(q, mean - err, mean + err, color=color, alpha=.14, lw=0)
        ax.plot(q, mean, ls=style, color=color, lw=2, marker="o", ms=3.4)

    injected = [m["injected_diffusion_calibration"]["inv_u"] for m in modules]
    endpoints = normalize([[v["q1_recovered_cm2"], v["q5_recovered_cm2"]] for v in injected])
    mean, err = endpoints.mean(axis=0), sem(endpoints)
    # The dashed chord links measured endpoints. Only endpoints have SEM estimates.
    ax.errorbar([1, 5], mean, yerr=err, fmt="D--", color=TEAL, ms=5.4, mfc="white",
                mew=1.4, lw=1.7, capsize=3.5)
    ax.set(xticks=q, xticklabels=[f"Q{i}" for i in q], xlabel="Population gain quintile",
           ylabel="Cross-covariance / module mean", xlim=(.85, 5.15))
    ax.set_yticks([0, .5, 1, 1.5, 2])
    for i, (name, color, style) in enumerate([
        (f"Foraging (n = {len(active)})", NAVY, "-"),
        (f"Sleep box (n = {len(sleep)})", CORAL, "-"),
        (f"Poisson replay / obs mean", SLATE, ":"),
        (f"Injected 1/u (n = {len(injected)})", TEAL, "--"),
    ]):
        y = 1.48 + .255 * i
        rule(fig, 12.31, y, 12.58, color, 2, style)
        label(fig, 12.67, y, name, 8.9)
    drops = [v["q1_to_q5_ratio"] for v in injected]
    recovery = [v["attenuation_ratio"] for v in injected]
    label(fig, 12.31, 2.49, f"Q1/Q5 = {min(drops):.2f}–{max(drops):.2f}×", 8.6, TEAL)
    label(fig, 12.31, 2.68, f"{min(recovery):.0%}–{max(recovery):.0%} variance recovery", 8.3, MUTED)
    label(fig, 12.31, 2.86, "Scaled to endpoint mean.", 8.3, MUTED)
    rule(fig, 12.31, 3.00, 14.03)
    ratio = np.array([m["mse_inv_u"] / m["mse_const"] for m in active])
    wins = ratio[ratio > 1]
    label(fig, 12.31, 3.22, f"{len(wins)}/{len(ratio)} module-days", 12.2, NAVY, weight="bold")
    label(fig, 12.31, 3.46, "favor constant diffusion", 9.1)
    label(fig, 12.31, 3.66, "MSE(1/u) / MSE(const)", 8.5, MUTED)
    label(fig, 12.31, 3.84, f"{wins.min():.2f}–{wins.max():.2f}× on held-out blocks", 8.5, MUTED)


def recovery_plot(fig, x, rows, key, ylabel):
    ax = box(fig, x, 5.48, 4.08, 2.22)
    style_axes(ax)
    ax.set_xscale("log")
    ax.minorticks_off()
    sizes = sorted({int(row["n_neurons"]) for row in rows})
    for model, (_, color, style) in MODELS.items():
        groups = [[float(row[key]) for row in rows
                   if row["model"] == model and int(row["n_neurons"]) == n] for n in sizes]
        mu = np.array([np.mean(g) for g in groups])
        sd = np.array([np.std(g, ddof=1) for g in groups])
        ax.fill_between(sizes, mu - sd, mu + sd, color=color, alpha=.12, lw=0)
        ax.plot(sizes, mu, color=color, ls=style, lw=1.9)
    ticks = [20, 40, 80, 150, 300, 750]
    ax.set(xticks=ticks, xticklabels=list(map(str, ticks)), xlim=(18, 820),
           xlabel="Recorded neurons, N (log scale)", ylabel=ylabel)
    return ax


def accuracy(fig, x, y, value):
    label(fig, x, y, f"{value:.1%}", 22, NAVY, weight="semibold")
    label(fig, x, y + .33, "Blind T = 1 accuracy", 9.3, weight="semibold")
    label(fig, x, y + .54, "Cayley vs. Sinkhorn at real N", 8.5, MUTED)


def panels_cd(fig, rows, real, thinning):
    stats = real["synthetic_real_sized_summary"]
    pooled = real["real_pooled"]
    sessions = real["real_per_session"]
    positives = sum(s["slope_sel_soft"] > 0 for s in sessions)
    heading(fig, .32, 4.78, "C", "Late-delay selected color predicts swaps",
            f"{positives}/{len(sessions)} positive slopes   ·   pooled z = {pooled['z_sel_soft']:.2f}"
            "   ·   report-angle mixture "
            f"ΔLL = {pooled['delta_ll_sel_angle_mix']:+.1f} nats")
    heading(fig, 7.42, 4.78, "D", "Cue evidence separates the two T = 1 models",
            "Five-fold decoding of pre-selection cue evidence in the calibrated synthetic cohorts.")
    ax = recovery_plot(fig, 1.02, rows, "slope_sel_soft", r"Late-delay $d_{\rm sel}$ slope")
    for session, color in zip(sessions, SESSION_COLORS, strict=True):
        sid = session["session_id"]
        draw = sorted((r for r in thinning if int(r["session_id"]) == sid),
                      key=lambda r: int(r["n_thinned"]))
        ax.plot([int(r["n_thinned"]) for r in draw], [float(r["slope_soft_mean"]) for r in draw],
                color=color, lw=.95, marker=".", ms=3.5, alpha=.80, zorder=3)
        # Two full sessions at N=173 have nearly coincident slopes. Nest their
        # diamonds, keeping both markers at the saved x and y coordinates.
        ax.plot(session["n_units"], session["slope_sel_soft"], marker="D",
                ms=10 if sid == 0 else 6.2, mfc="white" if sid == 0 else color,
                mec=color if sid == 0 else "white", mew=1.1, zorder=5)
    ax.set_ylim(0, .385)
    ax.set_yticks([0, .1, .2, .3])
    x = 5.36
    accuracy(fig, x, 5.68, stats["blind_acc_cayley_vs_sinkhorn_T1_slope"])
    rule(fig, x, 6.44, 6.98)
    label(fig, x, 6.67, "Macaque sessions", 9.5, weight="semibold")
    for i, (s, color) in enumerate(zip(sessions, SESSION_COLORS, strict=True)):
        sx, sy = x + .53 * (i % 3), 6.97 + .24 * (i // 3)
        fig.add_artist(Line2D([sx / WIDTH], [1 - sy / HEIGHT], marker="D", ms=5,
                              mec=color, mfc="white" if i == 0 else color, transform=fig.transFigure))
        label(fig, sx + .10, sy, f"S{s['session_id']}", 8.5, color)
    label(fig, x, 7.52, "Diamonds mark full fits.", 8.4, MUTED)
    label(fig, x, 7.70, "Lines track thinning refits.", 8.4, MUTED)

    ax = recovery_plot(fig, 7.97, rows, "slope_pre_ev_soft", r"Pre-selection $d_{\rm ev}$ slope")
    ax.axhline(0, color=RULE, lw=1, zorder=0)
    ax.set(ylim=(-.023, .153), yticks=[0, .04, .08, .12])
    x = 12.31
    accuracy(fig, x, 5.68, stats["blind_acc_cayley_vs_sinkhorn_T1_pre_ev"])
    rule(fig, x, 6.44, 14.03)
    label(fig, x, 6.67, "Temperature degeneracy", 9.5, weight="semibold")
    label(fig, x, 6.97, "Sinkhorn at T = ½ tracks", 9)
    label(fig, x, 7.17, "Cayley at T = 1 through", 9)
    label(fig, x, 7.37, f"N = {max(int(r['n_neurons']) for r in rows)} neurons.", 9)
    rule(fig, .32, 8.25, 14.04)
    n = len({r["cohort_seed"] for r in rows if r["model"] == "cayley_T1"})
    label(fig, .40, 8.52, f"Simulations   ·   mean ± 1 SD across {n} cohorts per model", 9.1,
          weight="semibold")
    for x, (name, color, style) in zip([5.31, 7.36, 9.58, 11.86], MODELS.values(), strict=True):
        rule(fig, x, 8.52, x + .38, color, 2.2, style)
        label(fig, x + .47, 8.52, name, 9.3)


def main():
    a, b = DATA / "exp2a", DATA / "exp2b"
    modules = json.loads((a / "exp2a_all_rats_results.json").read_text())["modules"]
    summary = read_csv(a / "exp2a_all_rats_summary.csv")
    real = json.loads((b / "exp2b_alleman_calibration_results.json").read_text())
    rows = read_csv(b / "exp2b_synthetic_recovery_curves.csv")
    thinning = read_csv(b / "exp2b_real_sessions_and_thinning.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2,
                         "axes.labelcolor": INK, "axes.labelsize": 10,
                         "axes.labelpad": 6, "legend.fontsize": 8.7,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    section(fig, .22, "EXPERIMENT 2A", "Gardner  /  Medial entorhinal grid modules",
            f"3 rats   ·   {len(modules)} module-days")
    heading(fig, .32, .73, "A", "Shared torus fluctuations exceed path replay",
            "Uniform-prior torus decoding with a three-way cell split and position + speed replay.")
    heading(fig, 7.42, .73, "B", "Covariance rises with gain in waking and sleep",
            "Foraging, zero-speed sleep-box replay and an injected 1/u control   ·   mean ± SEM")
    with np.load(a / "exp2a_fisher_ellipses.npz") as archive:
        panel_a(fig, summary, archive)
    panel_b(fig, modules)
    limits = [s["n_units"] for s in real["real_per_session"]]
    section(fig, 4.28, "EXPERIMENT 2B", "Alleman  /  Macaque working memory",
            f"{len(limits)} sessions   ·   {min(limits)}–{max(limits)} neurons per session")
    panels_cd(fig, rows, real, thinning)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
