"""Figure 5. Split-decoder lag curves from the four saved Experiment 5 outputs."""

import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp5"
OUT = ROOT / "figures/biohpc/fig_biohpc_5_lag_curve_triad"
W, H = 14.4, 8.6
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
CORAL, CRIMSON, GOLD, SLATE = "#D95F02", "#C0392B", "#E6A817", "#64748B"
GRID = "#DBE2E7"
MECHANISMS = ("time_clock_1/u", "precision_1/u", "underdamped_sweep_+u")
MODELS = dict(zip(MECHANISMS, ("clock", "precision", "sweep")))
TITLES = ("1. Pure clock", "2. Precision", "3. Underdamped sweep")
LAWS = ("ds = dt/u", "Σ ∝ 1/u", "Variance ∝ u")
Q_STYLE = {1: (CORAL, "o"), 5: (TEAL, "s")}


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def page_text(fig, x, y, s, size=9, color=NAVY, **kwargs):
    fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, va="center", **kwargs)


def line(fig, x0, x1, y, color=GRID, lw=.8, **kwargs):
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / H] * 2,
                          transform=fig.transFigure, color=color, lw=lw, **kwargs))


def heading(fig, x, y, letter, title, sub):
    page_text(fig, x, y, letter, 16, TEAL, weight="bold")
    page_text(fig, x + .32, y, title, 15, weight="bold")
    page_text(fig, x, y + .30, sub, 9.4, SLATE)


def chart(fig, x, y, w, h, start, ylim, ticks, ylabel=None):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set(xlim=(start - 5, 246), xticks=[start, 120, 240], ylim=ylim, yticks=ticks)
    ax.grid(axis="y", lw=.5, color=GRID)
    ax.set_axisbelow(True)
    if ylim[0] < 0:
        ax.axhline(0, lw=.75, color=SLATE)
    if ylabel:
        ax.set_ylabel(ylabel)
    return ax


def gain_curve(ax, lag, y, q, **kwargs):
    color, marker = Q_STYLE[q]
    ax.plot(lag, y, color=color, marker=marker, markersize=3.8,
            markeredgecolor=color, markerfacecolor="white" if q == 1 else color,
            markeredgewidth=1, lw=1.5, zorder=3, **kwargs)


def synthetic(fig, rows, report, lags):
    checks = {(s["nominal_hz"], s["mechanism"]): s for s in report["summary"]["synthetic_checks"]
              if s["W_ms"] == 20 and s["gain_group"] == "A_quintile"}
    rates = sorted({float(r["nominal_hz"]) for r in rows}, reverse=True)
    high, low = rates
    # The synthetic population has 60 cells per split, with nominal gain u = 1.
    counts = {rate: rate * .020 * 60 for rate in rates}
    error = report["verification"]["max_abs_error"]
    heading(fig, .45, 1.12, "A", "High counts resolve the three generators",
            f"{counts[high]:.1f} spikes/split/20 ms   ·   Exact boxcar vs. decoded gain quintiles")
    heading(fig, 7.46, 1.12, "B", "Finite counts blur model identity",
            f"{counts[low]:.2f} spikes/split/20 ms   ·   Allen-matched simulation   ·   Trained Poisson decoder")
    high_notes, low_fits = [], []
    for rate in rates:
        sparse = rate == low
        x_base = 8.06 if sparse else 1.05
        for i, mech in enumerate(MECHANISMS):
            x = x_base + i * 2.13
            ax_w = 1.66
            cx = x + ax_w / 2
            page_text(fig, cx, 1.79, TITLES[i], 10.1, ha="center", weight="bold")
            page_text(fig, cx, 2.00, LAWS[i], 8.9, SLATE, ha="center")
            if sparse:
                lim, ticks = (-.008, .048), [0, .02, .04]
            else:
                lim, ticks = [(0, .050), (0, .076), (0, .122)][i], [
                    [0, .02, .04], [0, .03, .06], [0, .05, .10]][i]
            ax = chart(fig, x, 2.19, ax_w, 1.24, 20, lim, ticks,
                       "Split covariance (rad²)" if i == 0 else None)
            by_q = {}
            for q in Q_STYLE:
                group = sorted((r for r in rows if r["mechanism"] == mech
                                and float(r["nominal_hz"]) == rate and r["control"] == "latent_spikes"
                                and r["gain_group"] == "A_quintile" and int(r["q"]) == q
                                and int(r["W_ms"]) == 20 and int(r["lag_ms"]) >= 20),
                               key=lambda r: int(r["lag_ms"]))
                np.testing.assert_array_equal(values(group, "lag_ms"), lags)
                by_q[q] = values(group, "decoded")
                if sparse:
                    gain_curve(ax, lags, values(group, "likelihood_rad2"), q)
                    if i == 1 and q == 5:
                        ax.plot(lags, by_q[q], color=NAVY, ls="--", lw=1.15)
                        trained_ratio = float(group[-1]["likelihood_rad2"]) / float(
                            group[lags.index(120)]["likelihood_rad2"])
                else:
                    ax.plot(lags, values(group, "exact"), color=Q_STYLE[q][0], lw=1.45)
                    gain_curve(ax, lags, by_q[q], q, linestyle="none")
            a, b = by_q[1], by_q[5]
            s = checks[rate, mech]
            late = b[-1] / b[lags.index(120)]
            np.testing.assert_allclose(late, s["late_q5_over_120"])
            if sparse:
                winner = MODELS[s["matched_template_scores"]["likelihood_rad2"]["winner"]]
                page_text(fig, cx, 3.98, f"Fitted as {winner}", 10,
                          CRIMSON if winner != MODELS[mech] else TEAL, ha="center", weight="bold")
                low_fits.append(winner)
                if i == 1:
                    vector_ratio = late
            else:
                assert all(s["matched_template_scores"][readout]["winner"] == mech
                           for readout in ("decoded", "likelihood_rad2"))
                if i == 0:
                    metric = f"{a[0] / a[-1]:.2f} → {b[0] / b[-1]:.2f}"
                    detail = "20/240 ms, Q1 → Q5"
                elif i == 1:
                    metric = f"{b[-1] / a[-1]:.2f}× plateau"
                    detail = "Q5/Q1 at 240 ms"
                else:
                    metric = f"{lags[np.argmax(b)]} ms peak"
                    detail = f"Q5 240/120 ms = {late:.2f}"
                high_notes.append((metric, detail))
                page_text(fig, cx, 3.98, metric, 11.1, weight="bold", ha="center")
                page_text(fig, cx, 4.20, detail, 8.7, SLATE, ha="center")
        page_text(fig, x_base + 2.96, 3.76, "Lag, h (ms)", 8.8, ha="center")
    page_text(fig, .45, 4.52, f"Lines, exact boxcar   ·   Markers, population vector   ·   Max. quadrature error {error:.1e}",
              9.0, SLATE)
    page_text(fig, 7.46, 4.21, f"Precision Q5, 240/120 ms     Poisson {trained_ratio:.3f}     ·     "
              f"Population vector (dashed) {vector_ratio:.3f}", 9.0)
    page_text(fig, 7.46, 4.52, f"The decoder recovered all three models at {counts[high]/counts[low]:.0f}× "
              f"the V1-matched count ({counts[high]:.1f} spikes/split).", 9.2, weight="bold")
    print(f"Boxcar error {error:.3g}; high-count signatures {high_notes}; "
          f"low-count Poisson fits {low_fits}; precision ratios "
          f"{trained_ratio:.6f} (Poisson), {vector_ratio:.6f} (population vector)")


def gardner(fig, rows, summary, lags):
    heading(fig, .45, 5.02, "C", "Foraging overshoot and sleep in MEC",
            "Gardner recordings   ·   9 open-field module-days   ·   3 rats, weighted equally")
    x_locs = [1.05, 4.40]
    groups = [("open_field_1", "all", "excess_cm2"), ("sleep_box_1", "tracked_zero", "observed_cm2")]
    for i, (epoch, state, field) in enumerate(groups):
        data = [r for r in rows if r["epoch"] == epoch and r["state"] == state and r["W_ms"] == "40"]
        rats = sorted({r["recording"].split("_")[1] for r in data})
        modules = {(r["recording"], r["module"]) for r in data}
        assert len(rats) == 3 and len(modules) == (9, 6)[i]
        x = x_locs[i]
        cx = x + 1.27
        page_text(fig, cx, 5.70, ("Open field · theta timescale", "Strict tracked-zero sleep box")[i],
                  10.5, ha="center", weight="bold")
        page_text(fig, cx, 5.92, ("Excess above Poisson path replay", "Observed covariance · 6 module-days")[i],
                  8.7, SLATE, ha="center")
        ax = chart(fig, x, 6.14, 2.55, 1.35, 40, (-3, 29), [0, 10, 20], "Split covariance (cm²)" if i == 0 else None)
        ax.set_xlabel("Lag, h (ms)")
        curves = {}
        for q in (1, 5, 0):
            curve = []
            for h in lags:
                cell = [r for r in data if int(r["q"]) == q and int(r["lag_ms"]) == h]
                assert len(cell) == len(modules) and {(r["recording"], r["module"]) for r in cell} == modules
                mean = np.mean([values([r for r in cell if r["recording"].split("_")[1] == rat], field).mean()
                                for rat in rats])
                saved = next(r for r in summary["gardner_equal_rat"] if (r["epoch"], r["state"], r["q"], r["lag_ms"])
                             == (epoch, state, q, h))
                np.testing.assert_allclose(mean, saved["mean"])
                curve.append(mean)
            curves[q] = np.array(curve)
            if q:
                gain_curve(ax, lags, curve, q)
            else:
                ax.plot(lags, curve, color=NAVY, lw=2.0)
        all_gain = curves[0]
        peak = np.argmax(all_gain)
        ratio = all_gain[-1] / all_gain[lags.index(120)]
        ax.plot(lags[peak], all_gain[peak], "D", ms=5.5, mfc=GOLD, mec=NAVY, mew=.7)
        page_text(fig, cx, 8.06, f"All-gain peak {lags[peak]} ms   ·   240/120 = {ratio:.3f}",
                  9.4, ha="center", weight="bold")
        print(f"MEC {epoch}/{state}: {len(modules)} module-days, {len(rats)} rats, "
              f"all-gain peak {lags[peak]} ms, 240/120 = {ratio:.6f}")
        if i == 0:
            origin = {(r["recording"], r["module"], int(r["q"])): float(r[field])
                      for r in data if int(r["lag_ms"]) == 40}
            positive = sum(origin[rec, mod, 5] > origin[rec, mod, 1] for rec, mod in modules)
            delta = curves[5][0] - curves[1][0]
            page_text(fig, .45, 8.36, f"At 40 ms, foraging Q5 exceeds Q1 in {positive}/{len(modules)} module-days "
                      f"(rat-weighted Δ = {delta:+.2f} cm²).", 9.1)
            print(f"Foraging 40 ms: {positive}/{len(modules)} positive, rat-weighted Δ {delta:+.6f} cm²")


def visp(fig, rows, summary, lags):
    heading(fig, 7.46, 5.02, "D", "Sensory-clamped mouse VISp",
            "5 Allen NWB sessions   ·   drifting_gratings_75_repeats   ·   Mean |speed| < 2 cm/s")
    data = [r for r in rows if r["state"] == "stationary_mean_abs" and r["W_ms"] == "20"
            and r["orientation_fold_cells"] == "8" and int(r["lag_ms"]) in lags]
    sessions = sorted({r["session"] for r in data})
    index = {(float(r["contrast"]), r["control"], int(r["q"]), r["session"], int(r["lag_ms"])):
             float(r["axial_rad2"]) for r in data}
    assert len(sessions) == 5 and len(index) == len(data)
    for i, contrast in enumerate((.8, .1)):
        x = 8.06 + 2.29 * i
        page_text(fig, x + .98, 5.70, f"{('High', 'Low')[i]} contrast, c = {contrast}", 10.2,
                  ha="center", weight="bold")
        ax = chart(fig, x, 6.14, 1.97, 1.35, 20, (-7, 11.5), [-5, 0, 5, 10],
                   "Axial covariance (10⁻³ rad²)" if i == 0 else None)
        ax.set_xlabel("Lag, h (ms)")
        signals = {}
        for q in (0, 1, 5):
            control = "observed" if q else "psth_replay"
            matrix = np.array([[index[contrast, control, q, s, h] for h in lags] for s in sessions])
            mean = matrix.mean(axis=0) * 1000
            if q:
                sem = matrix.std(axis=0, ddof=1) * 1000 / np.sqrt(len(sessions))
                ax.fill_between(lags, mean - sem, mean + sem, color=Q_STYLE[q][0], alpha=.15, lw=0)
                gain_curve(ax, lags, mean, q)
                signals[q] = matrix
            else:
                ax.plot(lags, mean, ls=(0, (3, 2)), color=SLATE, lw=1.3, zorder=2.8)
        if i == 0:
            dots = (signals[5] - signals[1])[:, [lags.index(h) for h in (40, 240)]]
    page_text(fig, 8.06, 5.92, "Bands, ±1 SEM across sessions   ·   Dashed, all-gain Poisson replay", 8.7, SLATE)
    # Place the inset in a dedicated strip so it cannot obscure a curve or SEM band.
    ax = fig.add_axes([12.94 / W, 1 - 7.49 / H, 1.04 / W, 1.35 / H])
    ax.set(xlim=(-.35, 1.35), ylim=(-20, 22), xticks=[0, 1], xticklabels=["40", "240"],
           yticks=[-20, 0, 20], xlabel="Lag (ms)")
    ax.axhline(0, color=SLATE, lw=.75)
    page_text(fig, 13.41, 5.70, "Q5 − Q1", 10.2, ha="center", weight="bold")
    page_text(fig, 13.41, 5.92, "c = 0.8 · 10⁻³ rad²", 8.7, SLATE, ha="center")
    for offset, pair in zip(np.linspace(-.18, .18, len(sessions)), dots):
        xp = np.array([0, 1]) + offset
        ax.plot(xp, pair * 1000, color="#B4C4D6", lw=.75)
        ax.plot(xp, pair * 1000, "o", ms=3.7, mec=BLUE, mfc="white", mew=.9)
    ax.plot([0, 1], dots.mean(axis=0) * 1000, linestyle="none", marker="_", ms=13, mew=2, color=NAVY)
    means = dots.mean(axis=0)
    for j, h in enumerate((40, 240)):
        check = next(r for r in summary["allen_comparisons"] if r["state"] == "stationary_mean_abs"
                     and r["contrast"] == .8 and r["control"] == "observed" and r["metric"] == "axial_rad2"
                     and r["effect"] == "Q5_minus_Q1" and r["lag_ms"] == h)
        np.testing.assert_allclose(means[j], check["mean"])
        np.testing.assert_allclose(dots[:, j].std(ddof=1) / np.sqrt(len(sessions)), check["se"])
    delta_240 = f"{means[1]:+.4f}".replace("-", "−")
    page_text(fig, 7.46, 8.06, f"High-contrast Δ at 40 ms   {means[0]:+.4f} rad²     ·     "
              f"at 240 ms   {delta_240} rad²", 9.6, weight="bold")
    positive = (dots > 0).sum(axis=0)
    page_text(fig, 7.46, 8.36, f"Each line pairs one session. Q5 exceeds Q1 in {positive[0]}/5 sessions "
              f"at 40 ms and {positive[1]}/5 at 240 ms.", 9.1)
    print(f"VISp paired differences (rad²) {means}, positive sessions {positive}/{len(sessions)}")


def verify_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            if box.width and box.height:
                assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), text.get_text()
                labels.append((text, box))
    for (a, aa), (b, bb) in combinations(labels, 2):
        if aa.overlaps(bb):
            raise ValueError(f"Text collision: {a.get_text()!r} and {b.get_text()!r}")
    print(f"Checked {len(labels)} visible text boxes at {fig.dpi:g} DPI; no collisions or clipping.")


def main():
    with (DATA / "exp5_lag_triad_results.json").open() as stream:
        report = json.load(stream)
    lags = [h for h in report["lags_ms"] if h >= 20]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 9,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": SLATE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 2.7, "ytick.major.size": 2.7, "axes.labelsize": 9,
        "pdf.fonttype": 42, "figure.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    })
    fig = plt.figure(figsize=(W, H), dpi=300)
    page_text(fig, .45, .33, "Spike count sets the resolution of split-decoder lag curves", 21, weight="bold")
    page_text(fig, .45, .71, "Experiment 5   /   Gain-conditioned covariance across 20–240 ms", 10, SLATE)
    for x, q in ((9.60, 1), (11.09, 5)):
        color, mark = Q_STYLE[q]
        line(fig, x, x + .28, .71, color, 1.7)
        fig.add_artist(Line2D([(x + .14) / W], [1 - .71 / H], transform=fig.transFigure,
                              marker=mark, ms=4.6, mec=color, mfc="white" if q == 1 else color))
        page_text(fig, x + .36, .71, f"Q{q}  {('low', 'high')[q == 5]} gain", 9.4)
    line(fig, 12.67, 12.95, .71, NAVY, 2)
    page_text(fig, 13.03, .71, "All gains", 9.4)
    line(fig, .45, 13.98, .91)
    synthetic(fig, read_csv("exp5_synthetic_triad.csv"), report, lags)
    line(fig, .45, 13.98, 4.78)
    gardner(fig, read_csv("exp5_gardner_mec_lag_curves.csv"), report["summary"], [h for h in lags if h >= 40])
    visp(fig, read_csv("exp5_allen_visp_lag_curves.csv"), report["summary"], lags)
    verify_layout(fig)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
