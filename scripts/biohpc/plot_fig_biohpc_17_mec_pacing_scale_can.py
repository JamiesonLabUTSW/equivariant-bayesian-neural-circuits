"""Figure 17. MEC theta stratification, scale, wall controls and spiking CAN pacing."""

from __future__ import annotations

import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp17"
OUT = ROOT / "figures/biohpc/fig_biohpc_17_mec_pacing_scale_can"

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
    fig.text(0.977, 0.957, "BioHPC   /   Experiment 17", color=TEAL, size=10,
             weight="bold", ha="right", va="center")
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.921] * 2, color=GRID, lw=1))
    for p, letter, heading in zip(panels.flat, "ABCD", headings):
        p.set_axis_off()
        p.text(0, 0.956, letter, weight="bold", size=14, va="center")
        p.text(0.058, 0.956, heading, weight="bold", size=11.5, va="center")
    return fig, panels.flat


def note(panel, y, text, color=SLATE, **kwargs):
    panel.text(0.058, y, text, size=9, color=color, va="center", **kwargs)


def records(name):
    with (DATA / f"exp17_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def key(panel, ax):
    panel.legend(*ax.get_legend_handles_labels(), loc="center left", ncol=4,
                 bbox_to_anchor=(0.058, 0.86), handletextpad=0.5)


def signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")


def stratification(panel, d):
    obs = [r for r in records("theta_freq_stratification") if r["level"] == "unit"
           and r["control"] == "observed" and r["stratifier"] == "theta"]
    fit = next(r for r in d["pacing"] if r["stratifier"] == "theta"
               and r["control"] == "observed")["equal_rat"]
    # The plotted means weight rats equally. The slope is fit within each day
    # before pooling, not to the three displayed points.
    tertiles = sorted((r for r in d["theta_tertiles"] if r["control"] == "observed"
                       and r["stratifier"] == "theta" and r["level"] == "equal_rat"),
                      key=lambda r: r["f_theta_hz"])
    theta = np.array([r["f_theta_hz"] for r in tertiles])
    ax = panel.inset_axes([0.125, 0.264, 0.853, 0.514])
    x = np.array([theta.min() - 0.19, theta.max() + 0.19])
    ax.plot(theta, [r["f_perp_hz"] for r in tertiles], "o-", color=TEAL,
            lw=2.5, ms=7, label="Cross-spectrum", zorder=4)
    ax.plot(theta, [r["acf_hz"] for r in tertiles], "s-", color=BLUE,
            lw=1.8, ms=5.5, label="Autocorrelation", zorder=4)
    ax.plot(x, x / 2, color=INK, ls="--", lw=1.45, label=r"$f_\theta/2$")
    ax.axhline(4, color=GOLD, ls=(0, (3, 2)), lw=1.5, label="Fixed 4 Hz")
    ax.set_xticks(theta, [f"{r['tertile'].split('_')[0].capitalize()}    {f:.2f} Hz"
                          for r, f in zip(tertiles, theta)])
    ax.set(xlim=x, ylim=(3.22, 4.65), xlabel=r"Natural theta frequency $f_\theta$",
           ylabel=r"Lateral frequency $f_\perp$ (Hz)")
    ax.grid(axis="y")
    key(panel, ax)
    slope = fit["slope"]
    lo, hi = slope["ci95"]
    note(panel, 0.088, f"Inconclusive slope    {signed(slope['mean'])}   "
         f"[95% CI {signed(lo)}, {signed(hi)}]    ·    ACF {signed(fit['slope_acf_hz']['mean'])}",
         TEAL, weight="bold")
    boundary = sum(r["peak_at_boundary"] == "True" for r in obs)
    note(panel, 0.018, f"Equal weighting of {slope['n_rats']} rats. "
         f"{boundary}/{len(obs)} spectral peaks fell on a search boundary.")


def scale(panel, d):
    table = {(r["axis"], r["control"]): r for r in d["scale_invariance"]
             if r["measure"] == "broadband"}
    pairs = [r for r in records("scale_invariance_cm_vs_rad") if r["level"] == "unit"
             and r["measure"] == "broadband" and r["control"] == "observed"]
    reference = table["par", "observed"]["paired"]["lambda_ratio"]["mean"]
    ax = panel.inset_axes([0.125, 0.264, 0.853, 0.514])
    ax.axhline(reference, ls="--", lw=1.4, color=GOLD,
               label=rf"Spacing $\lambda_{{\rm large}}/\lambda_{{\rm small}}$ = {reference:.2f}×")
    ax.axhline(1, ls=":", lw=1.6, color=INK, label="Equal phase amplitude")
    ax.axvline(1.75, lw=1, color=GRID)
    labels = []
    for start, axis, direction, color in [(0, "par", "Forward ∥", TEAL),
                                          (2.5, "perp", "Lateral ⊥", BLUE)]:
        x = np.array([start, start + 1])
        means = table[axis, "observed"]["paired"]
        fields = ("ratio_cm", "ratio_rad")
        for r in pairs:
            if r["axis"] == axis:
                ax.plot(x, [float(r[k]) for k in fields], "o-", ms=3.4, lw=0.9,
                        color="#a5b4c3", zorder=2)
        y = [means[k]["mean"] for k in fields]
        ax.plot(x, y, "o-", ms=7, lw=2.6, color=color, zorder=3)
        for xi, v, dx, ha in zip(x, y, [-6, 6], ["right", "left"]):
            ax.annotate(f"{v:.2f}×", (xi, v), xytext=(dx, 7), textcoords="offset points",
                        color=color, weight="bold", ha=ha, va="center", size=9,
                        bbox=dict(fc="white", ec="none", pad=1.4))
        ax.text(x.mean(), -0.22, direction, weight="bold", color=color, ha="center",
                transform=ax.get_xaxis_transform())
        labels.extend(["cm", "rad"])
    ax.set_xticks([0, 1, 2.5, 3.5], labels)
    ax.set(xlim=(-0.57, 4.07), ylim=(0.76, 2.4), ylabel="RMS ratio (large / small)",
           yticks=[1, 1.5, 2])
    key(panel, ax)
    counts = [table[axis, "theta_excess"]["valid_pairs"] for axis in ("par", "perp")]
    note(panel, 0.088, "Broadband means in color, individual pairs in gray. Phase ratios are near 1.")
    note(panel, 0.018, f"Excess variance is inconclusive    ·    {counts[0]} forward and "
         f"{counts[1]} lateral pairs usable.", GOLD)


def walls(panel, d):
    obs = [r for r in d["wall_and_lag"] if r["level"] == "equal_rat"
           and r["control"] == "observed" and r["kind"] == "consensus"]
    bias = {r["region"]: r for r in obs if r["measure"] == "wall"}
    turn = {r["region"]: r for r in obs if r["measure"] == "turn"}
    lag = [r for r in records("wall_and_lag_dissection") if r["level"] == "equal_rat"
           and r["control"] == "observed" and r["kind"] == "consensus" and r["measure"] == "omega"]

    bar = panel.inset_axes([0.125, 0.265, 0.228, 0.50])
    # The archive defines positive displacement as away from the nearest wall.
    values = [-bias[k]["away_cm"] for k in ("near_parallel", "center")]
    bar.bar([0, 1], values, color=[RED, SLATE], width=0.63)
    for i, v in enumerate(values):
        bar.text(i, v + 0.036, f"{v:.2f}", ha="center", weight="bold", size=9)
    bar.set_xticks([0, 1], ["Near\n<25 cm", "Center\n≥35 cm"], fontsize=8.6)
    bar.set(ylabel="Toward wall (cm)", ylim=(0, 1.02), xlim=(-0.56, 1.56), yticks=[0, 0.5, 1])
    bar.grid(axis="y")
    panel.text(0.24, 0.86, "Wall bias", ha="center", va="center", weight="bold")
    ax = panel.inset_axes([0.525, 0.265, 0.453, 0.50])
    ax.axhline(0, lw=0.9, color=SLATE)
    ax.axvline(0, lw=1, ls=":", color=SLATE)
    for region, style, color, label in [("all", "o-", TEAL, "All runs"),
                                        ("center", "s--", BLUE, "Center")]:
        series = sorted((int(r["tau_ms"]), float(r["partial_r"]))
                        for r in lag if r["region"] == region)
        ax.plot(*zip(*series), style, lw=1.65, ms=4, color=color, label=label)
    ax.set(xticks=[-400, -200, 0, 200, 400], xlabel="Lag (ms)",
           ylabel="Partial r with ω", ylim=(-0.05, 0.043))
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), loc="center", ncol=2,
                 bbox_to_anchor=(0.75, 0.86))
    effect = bias["near_minus_center"]
    note(panel, 0.095, f"Near wall (parallel) − center    {signed(-effect['away_cm'])} cm toward wall"
         f"    ·    Shift p = {effect['away_shift_p']:.3f}", RED, weight="bold")
    # A turn integrates the future horizon. It is not a sample on the omega curve.
    note(panel, 0.021, f"Integrated {turn['all']['tau_ms']} ms turn    Partial r = "
         f"{signed(turn['all']['partial_r'], 3)} overall and {signed(turn['center']['partial_r'], 3)} in the center.")


def spiking(panel, d):
    trials = records("spiking_2d_can_pacing")
    rows = {(r["theta_hz"], r["g_adapt"]): r for r in d["can"]}
    drive = np.array(sorted({r["theta_hz"] for r in d["can"]}))
    adapt = max(r["g_adapt"] for r in d["can"])
    ax = panel.inset_axes([0.125, 0.283, 0.853, 0.50])
    ref = np.array([drive.min() - 0.65, drive.max() + 0.65])
    ax.plot(ref, ref / 2, ls="--", lw=1.6, color=INK, label=r"$f_\theta/2$")
    ax.axhline(4, ls=":", lw=1.6, color=GOLD, label="4 Hz floor (Exp. 14)")
    for g, color, marker, label in [(adapt, TEAL, "D", "Adaptive"),
                                    (0, SLATE, "x", r"Ablated  $g_{\mathrm{adapt}}=0$")]:
        offset = 0 if g else 0.24
        # Offset the ablation slightly to reveal coincident trial frequencies.
        for f in drive:
            values = [float(r["f_perp_hz"]) for r in trials if float(r["theta_hz"]) == f
                      and float(r["g_adapt"]) == g]
            ax.scatter(f + offset + np.linspace(-0.095, 0.095, len(values)), values,
                       s=12, color=color, alpha=0.5, zorder=3)
        means = [rows[f, g]["f_perp_hz"] for f in drive]
        ax.plot(drive + offset, means, ls="-" if g else "none", lw=2.1, ms=6.8,
                marker=marker, mew=1.5, color=color, label=label, zorder=4)
        if g:
            for f, mean in zip(drive, means):
                value = Decimal(str(mean)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                ax.annotate(f"{value} Hz", (f, mean), xytext=(-6, 20),
                            ha="center" if f == drive.min() else "right",
                            textcoords="offset points", weight="bold", color=TEAL, size=9,
                            bbox=dict(fc="white", ec="none", pad=1))
    ax.set(xlim=ref, ylim=(0.8, 10.2), xticks=drive, yticks=[2, 4, 6, 8, 10],
           xlabel="Theta drive (Hz)    ·    Ablated points offset for clarity", ylabel="Lateral spectral peak (Hz)")
    ax.grid(axis="y")
    key(panel, ax)
    on, off = rows[8, adapt], rows[8, 0]
    note(panel, 0.125, f"8 Hz    ⊥ / ∥ at 120 ms    {on['perp_over_par_120']:.1f}× adaptive"
         f"    ·    {off['perp_over_par_120']:.2f}× ablated", TEAL, weight="bold")
    note(panel, 0.06, f"8 Hz rebound    r = {signed(on['r_perp_120'])} → {signed(on['r_perp_240'])}"
         f" (120 → 240 ms)    ·    Peak power {on['peak_fraction']:.0%} vs. {off['peak_fraction']:.0%}", INK)
    note(panel, -0.005, f"Dots show {len(trials)} trials. At {drive[0]:g} Hz, the adaptive peak falls below the rate-model floor.")


def main():
    d = json.loads((DATA / "exp17_mec_pacing_results.json").read_text())
    scale_info = next(r for r in d["scale_invariance"] if r["measure"] == "broadband"
                      and r["control"] == "observed")["paired"]["lambda_ratio"]
    fig, (a, b, c, model) = canvas(
        "MEC sweep frequency, grid scale and spiking dynamics",
        [f"Natural theta tertiles across {d['module_days']} module-days",
         f"Cross-module scaling in {scale_info['n_units']} pairs from {scale_info['n_rats']} rats",
         "Wall proximity and bidirectional turn lags", "Spiking 2D toroidal grid CAN with conductance LIF"],
    )
    stratification(a, d)
    scale(b, d)
    walls(c, d)
    spiking(model, d)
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
