"""Figure 14. MEC phase locking, turn controls and pacing of a toroidal rate model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp14"
OUT = ROOT / "figures/biohpc/fig_biohpc_14_mec_multimodule_can"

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
    fig, panels = plt.subplots(2, 2, figsize=(14.6, 9.0), dpi=300, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.29, h_pad=0.16, wspace=0.05, hspace=0.055,
                                rect=(0, 0, 1, 0.925))
    fig.text(0.023, 0.957, title, size=15, weight="bold", va="center")
    fig.text(0.977, 0.957, "BioHPC   /   Experiment 14", color=TEAL, size=10,
             weight="bold", ha="right", va="center")
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.921] * 2, color=GRID, lw=1))
    for p, letter, heading in zip(panels.flat, "ABCD", headings):
        p.set_axis_off()
        p.text(0, 0.956, letter, weight="bold", size=14, va="center")
        p.text(0.058, 0.956, heading, weight="bold", size=11.5, va="center")
    return fig, panels.flat


def note(panel, y, text, color=SLATE, **kwargs):
    panel.text(0.058, y, text, size=9, color=color, va="center", **kwargs)


def locking(panel, rows):
    means = {(r["state"], r["control"]): r for r in rows
             if r["level"] == "equal_rat" and r["measure"] == "locking"}
    pairs = [r for r in rows if r["level"] == "unit" and r["measure"] == "locking"
             and r["state"] == "high" and r["control"] == "observed"]
    groups = [("high", "observed"), ("running", "observed"),
              ("immobile", "observed"), ("high", "theta_replay")]
    x = np.arange(len(groups))
    ax = panel.inset_axes([0.105, 0.22, 0.88, 0.57])
    for dx, key, color, label in [
        (-0.18, "plv_parallel", RED, "Forward ∥   8.16 Hz"),
        (0.18, "plv_perp", BLUE, "Lateral ⊥   4.08 Hz"),
    ]:
        vals = [means[k][key] for k in groups]
        ax.bar(x + dx, vals, width=0.34, color=color, label=label)
        # Keep the fast-foraging means below the cloud of individual pair values.
        for i, v in enumerate(vals):
            inside = v > 0.35
            ax.text(i + dx, 0.32 if inside else v + 0.025, f"{v:.3f}",
                    ha="center", va="center" if inside else "bottom", size=8.6,
                    weight="bold", color="white" if inside else color)
        ax.scatter(dx + np.linspace(-0.11, 0.11, len(pairs)), [r[key] for r in pairs],
                   s=26, facecolor=INK, edgecolor="white", lw=0.8, zorder=4)
    ax.set_xticks(x, ["Fast foraging\nTop speed tertile", "Running\n≥15 cm/s",
                      "Immobile\n<2.5 cm/s", "Theta replay\nFast foraging"])
    ax.set(ylim=(0, 0.89), ylabel="Cross-module phase-locking value")
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", color=INK, ls="none", ms=5))
    panel.legend(handles, labels + [f"{len(pairs)} simultaneous pairs"], ncol=3,
                 loc="center left", bbox_to_anchor=(0.058, 0.855))
    gain = means[groups[0]]["plv_perp"] / means[groups[-1]]["plv_perp"]
    peak = max(r["plv_perp"] for r in pairs)
    note(panel, 0.043, f"Fast foraging    Lateral PLV was {gain:.2f}× the replay value. "
         f"Peak PLV = {peak:.3f}.", BLUE, weight="bold")


def increments(panel, rows):
    def series(measure, state, control):
        return {r["lag_ms"]: r for r in rows if r["level"] == "equal_rat"
                and r["measure"] == measure and r["state"] == state and r["control"] == control}

    inc = series("increment", "high", "theta_excess")
    obs = series("cycle", "high", "observed")
    null = series("cycle", "high", "theta_replay")
    rest = series("cycle", "immobile", "observed")
    parallel, lateral = inc[120]["cov_parallel_cm2"], inc[120]["cov_perp_cm2"]
    split = lateral / parallel
    rebound = obs[240]["r_ab_perp"] / obs[120]["r_ab_perp"]

    top = panel.inset_axes([0.105, 0.550, 0.595, 0.315])
    bottom = panel.inset_axes([0.105, 0.175, 0.595, 0.30])
    for ax in (top, bottom):
        ax.set_xlim(-6, 246)
        ax.set_xticks([0, 60, 120, 180, 240])
        ax.grid(axis="y")
        ax.axvline(120, color=SLATE, ls=":", lw=1)
    for key, color, marker, label in [
        ("cov_parallel_cm2", RED, "o", "Forward ∥"),
        ("cov_perp_cm2", BLUE, "s", "Lateral ⊥"),
    ]:
        top.plot(sorted(inc), [inc[t][key] for t in sorted(inc)], marker=marker, ms=4.4,
                 lw=1.9, color=color, label=label)
    top.set(ylim=(0, 63), ylabel="Excess (cm²)")
    top.tick_params(axis="x", labelbottom=False)
    top.legend(loc="upper left", bbox_to_anchor=(1.055, 1))
    top.text(1.055, 0.37, f"{split:.2f}× at 120 ms", transform=top.transAxes,
             weight="bold", color=BLUE, fontsize=10)
    top.text(1.055, 0.14, f"{lateral:.2f} vs. {parallel:.2f} cm²", transform=top.transAxes,
             color=SLATE, fontsize=9)

    for data, color, style, label in [(obs, TEAL, "D-", "Fast foraging"),
                                      (null, GOLD, "--", "Theta replay"),
                                      (rest, SLATE, ":", "Immobile")]:
        bottom.plot(sorted(data), [data[t]["r_ab_perp"] for t in sorted(data)], style,
                    color=color, ms=4.6, lw=1.9, label=label)
    bottom.set(ylim=(0, 0.4), ylabel="Lateral r", xlabel="Lag (ms)")
    bottom.legend(loc="upper left", bbox_to_anchor=(1.055, 1.04))
    bottom.text(1.055, 0.235, f"{rebound:.2f}× rebound", transform=bottom.transAxes,
                weight="bold", color=TEAL, fontsize=10)
    bottom.text(1.055, -0.015, f"{obs[120]['r_ab_perp']:.3f} → {obs[240]['r_ab_perp']:.3f}",
                transform=bottom.transAxes, color=SLATE, fontsize=9)


def turning(panel, rows):
    data = {(r["frame"], r["control"], r["tau_ms"]): r for r in rows
            if r["level"] == "equal_rat" and r["kind"] == "consensus"
            and r["state"] == "high" and r["stratum"] == "all"}
    lags = sorted({key[2] for key in data})
    ax = panel.inset_axes([0.105, 0.248, 0.88, 0.535])
    ax.axhline(0, color=INK, lw=0.8)
    for frame, control, metric, style, color, label in [
        ("azimuth", "observed", "raw_r", "^--", GOLD, "Azimuth, raw"),
        ("azimuth", "observed", "partial_r", "D-", TEAL, "Azimuth, partial"),
        ("movement", "observed", "partial_r", "o-", RED, "Movement, partial"),
        ("movement", "theta_replay", "partial_r", "s:", SLATE, "Replay, partial"),
    ]:
        ax.plot(lags, [data[frame, control, t][metric] for t in lags], style,
                lw=2, ms=5, color=color, label=label)
    ax.set(xticks=lags, ylim=(-0.07, 0.055), xlabel="Time after the neural window (ms)",
           ylabel="Lateral sweep vs. future turn (r)")
    ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), ncol=4, loc="center left",
                 bbox_to_anchor=(0.058, 0.855))
    with (DATA / "exp14_turn_prediction.csv").open(newline="") as f:
        tests = [float(r["partial_shift_p"]) for r in csv.DictReader(f)
                 if r["level"] == "unit" and r["kind"] == "consensus" and r["frame"] == "movement"
                 and r["state"] == "high" and r["control"] == "observed"
                 and r["stratum"] == "all" and r["tau_ms"] == "200"]
    r = data["movement", "observed", 200]["partial_r"]
    value = f"{r:+.3f}".replace("-", "−")
    note(panel, 0.075, f"Movement ≥25 cm/s    ·    At 200 ms, partial r = {value}    ·    Shift p ≤ 0.05 in "
         f"{sum(p <= 0.05 for p in tests)}/{len(tests)} pairs", RED, weight="bold")
    note(panel, 0.01, "Controlling for past turns and angular velocity removes the positive azimuth bias.")


def pacing(panel, d):
    values = {(r["g_adapt"], r["theta_hz"]): r for r in d["pacing_comparison"]}
    drive = sorted({hz for g, hz in values})
    adapt = max(g for g, hz in values)
    ax = panel.inset_axes([0.105, 0.248, 0.88, 0.535])
    x = np.array([min(drive) - 0.6, max(drive) + 0.6])
    ax.plot(x, x / 2, "--", color=BLUE, lw=1.5, label=r"$f_\theta/2$")
    ax.axhline(4, color=GOLD, ls=":", lw=1.8, label="Fixed 4 Hz")
    for g, style, color, label in [
        (adapt, "D-", TEAL, rf"Adaptation  $g_{{\mathrm{{adapt}}}}={adapt:g}$"),
        (0, "x-.", SLATE, r"Ablated  $g_{\mathrm{adapt}}=0$"),
    ]:
        ax.errorbar(drive, [values[g, f]["mean_peak_hz"] for f in drive],
                    yerr=[values[g, f]["sd_peak_hz"] for f in drive],
                    fmt=style, color=color, lw=2.1, ms=6.5, capsize=4, label=label)
    for f in drive:
        row = values[adapt, f]
        label = f"{row['mean_peak_hz']:.2f} Hz\n{row['lateral_peak_fraction']:.1%} of power"
        ax.annotate(label, (f, row["mean_peak_hz"] + row["sd_peak_hz"]),
                    xytext=(0, 16 if f == 8 else 8), textcoords="offset points", ha="center",
                    color=TEAL, weight="bold", size=9, bbox=dict(fc="white", ec="none", pad=1))
    ax.set(xticks=drive, xlim=x, ylim=(0.8, 6.65), xlabel="Theta drive (Hz)",
           ylabel="Lateral spectral peak (Hz)")
    ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), ncol=4, loc="center left",
                 bbox_to_anchor=(0.058, 0.855))
    fraction = [values[adapt, f]["lateral_peak_fraction"] for f in drive]
    note(panel, 0.075, f"At {drive[0]:g} Hz drive, the rate model stays near 4 Hz. "
         f"Peak power fraction falls {fraction[1] / fraction[0]:.1f}× vs. {drive[1]:g} Hz.",
         TEAL, weight="bold")
    # Spectral peaks use the continuous trace. Rebound uses fast-foraging windows.
    fast = [r for trial in d["can"] for r in trial["summary"]
            if r["theta_hz"] == 8 and r["state"] == "high"]
    on, off = [np.mean([r["rebound_r"] for r in fast if r["g_adapt"] == g]) for g in (adapt, 0)]
    rebound = f"8 Hz rebound    {on:+.3f} with adaptation, {off:+.3f} after ablation."
    note(panel, 0.01, f"Mean ± SD over {values[adapt, 8]['n_seeds']} seeds.    " + rebound.replace("-", "−"))


def main():
    d = json.loads((DATA / "exp14_mec_multimodule_results.json").read_text())
    fig, (a, b, c, d_panel) = canvas(
        "Grid-module synchrony, open-field turns and theta pacing in MEC",
        ["Disjoint grid modules lock on both axes", r"Increment covariance and rebound at $2T_\theta$ (240 ms)",
         "Open-field sweeps and subsequent turns", "Theta drive in a 2D toroidal E–PV rate CAN with adaptation"],
    )
    locking(a, d["cross_module"])
    increments(b, d["cross_module"])
    turning(c, d["turn_prediction"])
    pacing(d_panel, d)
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
