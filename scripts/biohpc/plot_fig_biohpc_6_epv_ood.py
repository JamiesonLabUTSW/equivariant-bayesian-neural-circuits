"""Figure 6. Render circuit and mouse VISp measurements from the six saved tables."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc"
OUTPUT = ROOT / "figures/biohpc/fig_biohpc_6_epv_manifold_ood"
W, H = 14.4, 8.6
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
CORAL, CRIMSON, GOLD, SLATE = "#D95F02", "#C0392B", "#E6A817", "#64748B"
GRAY, GRID, PAPER = "#ADB8C4", "#DCE2E7", "#FFFFFF"
MODELS = ("linear", "linear_recurrent_only", "quadratic", "ssn")
TARGETS = ("dots", "shuffled", "coherent", "flash", "blank")
SCALAR = "low_broad_E/tag_PV"
READOUTS = (
    ("epv", "Total E/PV", CORAL, "s"),
    ("harmonic_epv", "First-harmonic E/PV", BLUE, "D"),
    ("one_minus_R1", "E coherence", TEAL, "o"),
)
POPS = (
    ("broad_E", "Broad-E", NAVY, "o"),
    ("tag_PV", "PV+", TEAL, "s"),
    ("tag_SOM", "SOM+", BLUE, "D"),
    ("tag_VIP", "VIP+", GOLD, "^"),
)
SCORES = (
    ("residual", "Subspace residual", TEAL, "o"),
    ("entropy", "Decoder entropy", SLATE, "D"),
    (SCALAR, "Low tagged E/PV", CORAL, "s"),
    ("low_E", "Low raw E", GRAY, "^"),
)


def rows(exp, basename):
    with (DATA / exp / f"{exp}_{basename}.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def load_circuit():
    saved = json.loads((DATA / "exp6a/exp6a_epv_circuit_results.json").read_text())
    curves = rows("exp6a", "contrast_curves")
    roc = rows("exp6a", "ood_roc_summary")
    contrasts = sorted({float(r["contrast"]) for r in curves})
    np.testing.assert_allclose(contrasts, saved["contrasts"])
    joint = [r for r in roc if r["control"] == "joint" and r["stimulus"] == "all_ood"]
    tpr = {(r["model"], r["detector"]): float(r["tpr"]) for r in joint}
    fpr, = {float(r["val_fpr"]) for r in joint}
    # A mean- and RMS-matched plaid is a phase-shifted valid grating.
    # The best possible expected detection rate for that class is the FPR.
    projected = saved["checks"]["projected_linear_spikes"]
    nonplaid = set(projected) - {"valid", "plaid"}
    ceiling = (len(nonplaid) + fpr) / (len(nonplaid) + 1)
    hits = [projected[k]["positive_fraction"] for k in sorted(nonplaid)]
    for r in saved["aggregate_roc"]:
        if r["control"] == "joint":
            np.testing.assert_allclose(tpr[r["model"], r["detector"]], r["tpr"])
    return tpr, fpr, ceiling, np.mean(hits), contrasts[-1] / contrasts[0]


def load_mouse():
    saved = json.loads((DATA / "exp6b/exp6b_allen_epv_results.json").read_text())
    curve_rows = rows("exp6b", "contrast_curves")
    curves = {}
    for pop, *_ in POPS:
        selected = sorted((r for r in curve_rows if r["session"] == "session_macro"
                           and r["state"] == "all" and r["population"] == pop),
                          key=lambda r: float(r["contrast"]))
        x = np.array([float(r["contrast"]) for r in selected])
        assert len(np.unique(x)) == 9 and all(r["unit"] == "Hz" for r in selected)
        units, = {int(r["n_units"]) for r in selected}
        curves[pop] = x, [float(r["value"]) for r in selected], units
    for tag, group in saved["pooled"]["tagging_by_line"].items():
        assert curves[f"tag_{tag}"][2] == group["tagged"]
    fits = [(s["tagged"], r["linear_rmse"], r["quadratic_rmse"])
            for s in saved["sessions"] for r in s["scaling"]
            if r["population"] == "tag_PV" and r["span"] == "nine" and r["state"] == "all"
            and r["n_levels"] == 9]
    drift = {r["population"]: r["drift_cv"] for r in saved["pooled"]["scaling"]
             if r["state"] == "all" and r["span"] == "supra"}
    ood = {(r["target"], r["subset"], r["score"]): r for r in rows("exp6b", "ood_summary")
           if r["session"] == "session_macro" and r["reference"] == "grating"}
    return curves, fits, drift, ood


# Page coordinates are in inches from the upper left, as in the BioHPC series.
def rect(x, y, w, h):
    return x / W, 1 - (y + h) / H, w / W, h / H


def axis(fig, x, y, w, h):
    return fig.add_axes(rect(x, y, w, h))


def label(fig, x, y, content, size=9, color=NAVY, **kwargs):
    return fig.text(x / W, 1 - y / H, content, va="center", fontsize=size,
                    color=color, **kwargs)


def rule(fig, x0, x1, y):
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / H] * 2,
                          transform=fig.transFigure, linewidth=.75, color=GRID))


def box(fig, x, y, w, h, color):
    left, bottom, width, height = rect(x, y, w, h)
    fig.add_artist(Rectangle((left, bottom), width, height, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=-1))


def heading(fig, x, y, letter, title, subtitle):
    label(fig, x, y, letter, 16, TEAL, weight="bold")
    label(fig, x + .34, y, title, 13.2, weight="bold")
    label(fig, x, y + .28, subtitle, 9.2, SLATE)


def key(fig, x, y, text, color, marker, line=False):
    fig.add_artist(Line2D([x / W, (x + .21) / W], [1 - y / H] * 2,
                          transform=fig.transFigure, ls="-" if line else "none",
                          marker=marker, markevery=[1] if line else [0],
                          color=color, markeredgewidth=.65, ms=5, lw=1.3))
    label(fig, x + (.30 if line else .13), y, text, 8.6)


def grid(ax, direction):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, lw=.55)


def contrast_axis(ax, x):
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" if v != 1 else "1.0" for v in x])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Grating contrast", labelpad=5)


def circuit_panel(fig, data):
    tpr, fpr, ceiling, projected, span = data
    heading(fig, .52, 1.15, "A", "Orientation structure rescues circuit detection",
            f"Exp 6A   /   {span:g}× contrast range   /   Inputs matched in mean and RMS")
    for x, (_, name, color, marker) in zip((.61, 2.00, 4.14), READOUTS):
        key(fig, x, 1.76, name, color, marker)
    ax = axis(fig, 2.30, 1.98, 4.48, 1.83)
    ax.set(xlim=(0, 103), ylim=(4.48, -.55))
    ax.set_xticks([0, 25, 50, 75, 100])
    names = ("Linear PV (FF + rec.)", "Linear PV (rec. only)", "Quadratic PV",
             "SSN", "k = 1 projection (s = 0)")
    ax.set_yticks(range(5), names)
    ax.tick_params(axis="y", length=0, pad=7, labelcolor=NAVY)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Contrast-blind TPR at {fpr:.0%} validation FPR (%)")
    grid(ax, "x")
    ax.vlines(100 * ceiling, -.55, 3.42, ls=(0, (3, 2.5)), lw=1.0, color=CRIMSON)
    ax.axhline(3.53, lw=.6, color=GRID)
    for i, model in enumerate(MODELS):
        for dy, (score, _, color, marker) in zip((-.22, 0, .22), READOUTS):
            value = 100 * tpr[model, score]
            ax.hlines(i + dy, 0, value, color=color, alpha=.42, lw=1)
            ax.plot(value, i + dy, marker=marker, ms=5.1, color=color, ls="none")
            if i == 0:
                # Direct labels for the FF + recurrent example sit on opposite
                # sides of the two near-ceiling marks.
                dx = -5 if score == "harmonic_epv" else 8
                number = f"{value:.2f}%" if score == "epv" else f"{value:.1f}%"
                ax.annotate(number, (value, i + dy), xytext=(dx, -1),
                            textcoords="offset points", va="center",
                            ha="right" if dx < 0 else "left", color=color,
                            fontsize=8, weight="bold", bbox=dict(fc=PAPER, ec="none", pad=.5))
    ax.hlines(4, 0, 100 * projected, color=NAVY, lw=1.2)
    ax.plot(100 * projected, 4, marker="D", color=NAVY, ms=5.4)
    ax.annotate(f"{projected:.0%} · 3 classes", (100 * projected, 4),
                xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                color=NAVY, weight="bold", fontsize=8, bbox=dict(fc=PAPER, ec="none", pad=1.3))
    label(fig, .52, 4.32, f"Four-class ceiling {ceiling:.2%}", 9, CRIMSON, weight="bold")
    label(fig, 2.48, 4.32, "The matched plaid is a phase-shifted grating.", 9)
    label(fig, .52, 4.55, r"Driven circuit regime ($J < J_c$), below the persistent-attractor boundary.", 8.9, SLATE)


def rate_panel(fig, curves, fits, drift):
    x0 = 7.40
    heading(fig, x0, 1.15, "B", "Contrast responses in optotagged mouse V1",
            "Exp 6B   /   Allen VISp   /   Session means across nine drifting-grating contrasts")
    ax = axis(fig, 8.04, 2.05, 3.37, 1.93)
    for key_x, (pop, name, color, marker) in zip((x0, 9.13, 10.65, 12.34), POPS):
        x, rates, n = curves[pop]
        ax.plot(x, rates, marker=marker, color=color, lw=2 if pop == "tag_PV" else 1.6,
                ms=4.7, mec=PAPER, mew=.55)
        key(fig, key_x, 1.76, f"{name} ({n})", color, marker, line=True)
    contrast_axis(ax, x)
    ax.set(ylim=(0, 17), yticks=(0, 4, 8, 12, 16), ylabel="Mean rate per unit (Hz)")
    grid(ax, "y")
    reduction = np.mean([1 - linear / quadratic for _, linear, quadratic in fits])
    label(fig, x0, 4.55, f"Linear PV fits reduce RMSE by {reduction:.0%} on average.", 9, TEAL, weight="bold")
    box(fig, 11.72, 1.99, 2.20, 2.57, "#F3F6F7")
    left, lin, quad = 11.84, 13.10, 13.78
    label(fig, left, 2.19, "Tagged PV fit error", 10, weight="bold")
    label(fig, left, 2.41, "Held-out contrast RMSE (Hz)", 8.2, SLATE)
    for xcol, s, ha in ((left, "PV units", "left"), (lin, "Linear", "right"),
                        (quad, "Quadratic", "right")):
        label(fig, xcol, 2.69, s, 8, SLATE, ha=ha)
    for i, (n, lval, qval) in enumerate(fits):
        yy = 2.91 + i * .20
        label(fig, left, yy, f"n = {n}", 8.7)
        label(fig, lin, yy, f"{lval:.2f}", 9.1, TEAL, ha="right", weight="bold")
        label(fig, quad, yy, f"{qval:.2f}", 8.8, ha="right")
    rule(fig, left, quad, 3.29)
    label(fig, left, 3.49, "Contrast drift (CV)", 10, weight="bold")
    label(fig, left, 3.70, "Across means at c ≥ 0.08", 8.2, SLATE)
    drift_labels = (("narrow_PV", "Narrow PV proxy"), ("broad_E", "Broad-E"),
                   ("broad_E/tag_PV", "E / tagged PV"), ("projection_fraction", "Subspace norm fraction"))
    for i, (pop, name) in enumerate(drift_labels):
        yy = 3.92 + i * .17
        color = TEAL if pop == "projection_fraction" else NAVY
        label(fig, left, yy, name, 8.4, color)
        label(fig, quad, yy, f"{drift[pop]:.3f}", 8.6, color, ha="right", weight="bold")


def detection_panel(fig, ood):
    heading(fig, .52, 5.07, "C", "Grating-subspace residual leads for four of five stimuli",
            "Exp 6B   /   Held-out cross-contrast AUROC   /   Five chronological folds")
    for x, (_, name, color, marker) in zip((.60, 2.34, 3.98, 5.84), SCORES):
        key(fig, x, 5.70, name, color, marker)
    ax = axis(fig, 1.95, 6.15, 3.56, 1.55)
    ax.set(xlim=(.22, 1.02), ylim=(4.5, -.5))
    ax.set_yticks(range(5), ("Dot motion", "Shuffled movie", "Coherent movie", "Flash", "Spontaneous"))
    ax.set_xticks([.25, .50, .75, 1.0], ["0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("AUROC")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8, labelcolor=NAVY)
    ax.axvline(.5, lw=.8, ls=(0, (2.5, 3)), color=SLATE)
    for i in range(len(TARGETS) - 1):
        ax.axhline(i + .5, lw=.5, color=GRID)
    label(fig, 6.00, 6.00, "Residual", 8.2, TEAL, ha="center", weight="bold")
    label(fig, 6.72, 6.00, "Matched ★", 8.2, ha="center", weight="bold")
    for i, target in enumerate(TARGETS):
        for dy, (score, _, color, marker) in zip((-.12, -.12, .16, .16), SCORES):
            value = float(ood[target, "all", score]["auroc"])
            ax.plot(value, i + dy, ls="none", marker=marker, ms=6.7 if score == "residual" else 5.2,
                    color=color, mec=PAPER, mew=.45)
        yy = 6.15 + (i + .5) * 1.55 / 5
        label(fig, 6., yy, f"{float(ood[target, 'all', 'residual']['auroc']):.3f}",
              10, TEAL, ha="center", weight="bold")
        row = ood.get((target, "exact_contrast=1+spikes", "residual"))
        if row is None:
            label(fig, 6.72, yy, "—", 9, SLATE, ha="center")
        else:
            matched = float(row["auroc"])
            ax.plot(matched, i + .18, ls="none", marker="*", ms=11.2,
                    color=NAVY, mec=PAPER, mew=.4)
            label(fig, 6.72, yy, f"{matched:.3f}", 10, ha="center", weight="bold")
    matched_scalar = [float(ood[t, "exact_contrast=1+spikes", SCALAR]["auroc"]) for t in TARGETS[:3]]
    label(fig, .52, 8.19, "★", 12)
    label(fig, .75, 8.19, "Residual at c = 1.0 with exact spike matching."
          f"  Tagged E/PV scored {min(matched_scalar):.2f}–{max(matched_scalar):.2f}.", 8.8)
    n = ood["dots", "all", "residual"]["n_sessions_auroc"]
    npv = ood["dots", "all", SCALAR]["n_sessions_auroc"]
    label(fig, .52, 8.41, f"Equal session weights. Tagged E/PV uses {npv} PV sessions"
          f" and the other readouts use {n} sessions.", 8.5, SLATE)


def calibration_panel(fig, ood):
    # Every target shares the same held-out reference gratings.
    fpr = {}
    for (target, subset, score), row in ood.items():
        if subset.startswith("grating_c=") and score == "residual":
            c = float(subset.split("=")[1])
            val = float(row["fpr"])
            assert fpr.setdefault(c, val) == val
    x = sorted(fpr)
    rates = [100 * fpr[c] for c in x]
    overall = float(ood["dots", "all", "residual"]["fpr"])
    heading(fig, 7.40, 5.07, "D", "Residual calibration depends on contrast",
            "Exp 6B   /   Held-out grating false positives at a pooled 5% threshold")
    ax = axis(fig, 8.04, 5.95, 2.94, 1.75)
    grid(ax, "y")
    ax.set(ylabel="False-positive rate (%)", ylim=(0, 16), yticks=(0, 5, 10, 15))
    contrast_axis(ax, x)
    ax.axhline(100 * overall, color=SLATE, lw=1.05, ls=(0, (4, 2.5)))
    ax.plot(x, rates, color=TEAL, marker="o", mec=PAPER, mew=.8, ms=6.7, lw=2)
    ax.annotate(f"{rates[0]:.1f}%", (x[0], rates[0]), xytext=(7, 6),
                textcoords="offset points", color=TEAL, weight="bold")
    ax.annotate(f"{rates[-1]:.1f}%", (x[-1], rates[-1]), xytext=(-1, 13), ha="right",
                textcoords="offset points", color=TEAL, weight="bold")
    ax.text(.98, 100 * overall + .62, f"Overall {overall:.2%}", ha="right",
            color=SLATE, fontsize=8.5, transform=ax.get_yaxis_transform())
    box(fig, 11.28, 5.85, 2.64, 2.50, "#EFF6F5")
    left = 11.44
    label(fig, left, 6.10, "Circuit theory  ·  6A", 10.2, TEAL, weight="bold")
    label(fig, left, 6.48, "The first harmonic retains\norientation structure lost in\nthe population rate ratio.", 9.1,
          linespacing=1.35)
    rule(fig, left, 13.76, 6.90)
    label(fig, left, 7.14, "Optotagged V1  ·  6B", 10.2, TEAL, weight="bold")
    label(fig, left, 7.55, "Distance from the grating\nsubspace separates dots and\nmovies even at equal spike count.", 9.1,
          linespacing=1.35)
    label(fig, 7.40, 8.19, "Next test", 9.1, weight="bold")
    label(fig, 7.40, 8.41, "Stabilize Poisson count variance before thresholding.", 8.7, SLATE)


def check_text(fig):
    """Reject pairwise text intersections or clipped labels on the export canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    seen = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        bounds = artist.get_window_extent(renderer)
        if not fig.bbox.contains(*bounds.min) or not fig.bbox.contains(*bounds.max):
            raise ValueError(f"Text outside page: {artist.get_text()!r}")
        for text, previous in seen:
            if bounds.overlaps(previous):
                raise ValueError(f"Text overlap: {text!r} and {artist.get_text()!r}")
        seen.append((artist.get_text(), bounds))
    return len(seen)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 9,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 8.3, "ytick.labelsize": 8.7,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "pdf.fonttype": 42,
        "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
    })
    circuit = load_circuit()
    curves, fits, drift, ood = load_mouse()
    fig = plt.figure(figsize=(W, H), dpi=300)
    label(fig, .52, .33, "Population structure reveals unfamiliar stimuli in circuits and mouse V1",
          20.5, weight="bold")
    label(fig, 13.92, .34, "FIGURE 6", 9, TEAL, weight="bold", ha="right")
    label(fig, .52, .69, "Contrast-blind out-of-distribution detection in nonlinear E–PV circuits and optotagged primary visual cortex",
          10.4, SLATE)
    rule(fig, .52, 13.92, .88)
    circuit_panel(fig, circuit)
    rate_panel(fig, curves, fits, drift)
    rule(fig, .52, 13.92, 4.77)
    detection_panel(fig, ood)
    calibration_panel(fig, ood)
    count = check_text(fig)
    for extension in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(extension), dpi=300)
    plt.close(fig)
    print(f"Exported Figure 6. Checked {count} text bounds at 300 dpi.")


if __name__ == "__main__":
    main()
