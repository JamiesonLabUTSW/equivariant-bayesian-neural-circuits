"""Render the working-memory jamming figure from the four archived Exp 4 files."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp4"
OUT = ROOT / "figures/biohpc/fig_biohpc_4_wm_jamming_workspace"
W, H = 14.4, 8.6
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
CORAL, CRIMSON, GOLD, SLATE = "#D95F02", "#C0392B", "#E6A817", "#64748B"
GRID = "#D9E2E6"
RATE = LinearSegmentedColormap.from_list("rate", [NAVY, "#15696F", "#55B5A5", "#FADC73"])
CUE = "neural_cued_only"
HUB, UNCAL, DUMMY = "Star4_empty_hub_buf", "Star4_empty_hub_uncalibrated", "Star4_dummy_hub_buf"
CYCLE, ANNEAL = "C4_empty_buf", "P3_evidence_anneal"
MILD, JAM = "P3_jammed_kc2", "P3_jammed_kc6"
CENTER, END = "P4_center_empty_buf", "P4_end_empty_buf"
NAMES = {
    HUB: "Star4 · empty hub", UNCAL: "Star4 · uncalibrated hub", DUMMY: "Star4 · dummy hub",
    CYCLE: "C4 · cycle buffer", ANNEAL: "P3 · evidence anneal", MILD: "P3 · jammed, κ = 2",
    JAM: "P3 · jammed, κ = 6", CENTER: "P4 · central buffer", END: "P4 · end buffer",
}
SERIES = {HUB: TEAL, DUMMY: BLUE, ANNEAL: CORAL, JAM: CRIMSON, CENTER: SLATE}


def read_data():
    results = json.loads((DATA / "exp4_jamming_results.json").read_text())
    conditions = {(c["condition"], c["eta"]): c for c in results["conditions"]}
    with np.load(DATA / "exp4_hero_rasters.npz", allow_pickle=False) as archive:
        raster = dict(archive)
    with (DATA / "exp4_per_target.csv").open(newline="") as f:
        endpoints = {(r["condition"], float(r["eta"]), r["model"]):
                     np.array([float(r[k]) for k in ("mean", "lo", "hi")])
                     for r in csv.DictReader(f) if r["target"] == "321"}
    curves = {}
    with (DATA / "exp4_recall_curves.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["target"] == "321" and float(r["eta"]) == .05
                    and r["condition"] in SERIES and r["model"] in (CUE, "ctmc")):
                curves.setdefault((r["condition"], r["model"]), []).append(
                    (float(r["time_s"]), float(r["recall"])))
    for key, rows in curves.items():
        t, p = np.array(sorted(rows)).T
        np.testing.assert_allclose(t, np.linspace(0, results["T"], 41))
        np.testing.assert_allclose(p[-1], endpoints[key[0], .05, key[1]][0])
        curves[key] = t, 100 * p

    # Check both archived CIs against resampling of whole, paired phase seeds.
    n = results["n_seeds"]
    boot = results["bootstrap"]
    ix = np.random.default_rng(boot["rng_seed"]).integers(n, size=(boot["replicates"], n))
    i, j, k = (results["target_order"].index(s) for s in ("231", "312", "321"))
    for (name, eta), c in conditions.items():
        final = np.asarray(c[CUE]["final_by_target_seed"], dtype=float)
        index = (final[i] + final[j]) / 2 - final[k]
        for values, saved in [(final[k], endpoints[name, eta, CUE]),
                              (index, [c[CUE]["inversion"][s] for s in ("mean", "lo", "hi")])]:
            ci = np.quantile(values[ix].mean(axis=1), [.025, .975])
            np.testing.assert_allclose(np.r_[values.mean(), ci], saved)
    return results, conditions, endpoints, curves, raster


# Page coordinates are in inches, measured from the upper left corner.
def axes(fig, x, y, w, h):
    return fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def label(fig, x, y, s, size=9, color=NAVY, **kwargs):
    return fig.text(x/W, 1-y/H, s, va="center", fontsize=size, color=color, **kwargs)


def stroke(fig, x1, x2, y, color=GRID, lw=.7, **kwargs):
    fig.add_artist(Line2D([x1/W, x2/W], [1-y/H]*2, transform=fig.transFigure,
                          color=color, lw=lw, **kwargs))


def heading(fig, x, y, letter, title, sub):
    label(fig, x, y, letter, 15, TEAL, weight="bold")
    label(fig, x+.34, y, title, 14, weight="bold")
    label(fig, x+.34, y+.27, sub, 9, SLATE)


def graph(fig, x, y, c):
    """Draw actual experiment edges, with M0 hollow only for empty-buffer arms."""
    name = c["condition"]
    if name.startswith("Star"):
        pos = {0: (.5, .47), 1: (.09, .05), 2: (.5, .98), 3: (.91, .05)}
    elif name == CYCLE:
        pos = {0: (.24, .06), 1: (.76, .06), 2: (.76, .94), 3: (.24, .94)}
    else:
        order = [1, 2, 3] if name.startswith("P3") else (
            [1, 0, 2, 3] if name == CENTER else [0, 1, 2, 3])
        pos = dict(zip(order, zip(np.linspace(.05, .95, len(order)), [.5]*len(order))))
    ax = axes(fig, x, y-.075, .37, .15)
    for a, b in c["edges"]:
        ax.plot(*np.array([pos[a], pos[b]]).T, color=SLATE, lw=.95)
    for node, (xx, yy) in pos.items():
        color = "white" if node == 0 and c["c_empty"] is not None else NAVY
        ax.plot(xx, yy, "o", ms=3.8, mfc=color, mec=NAVY, mew=.9, clip_on=False)
    ax.set(xlim=(-.08, 1.08), ylim=(-.05, 1.05))
    ax.set_axis_off()


def interval(ax, y, vals, color, marker="o", open_marker=False):
    m, lo, hi = vals
    ax.errorbar(m, y, xerr=[[m-lo], [hi-m]], fmt=marker, color=color, ecolor=color,
                ms=3.7 if open_marker else 5, elinewidth=.85 if open_marker else 1.35,
                capsize=1.8, mec=color, mfc="white" if open_marker else color, mew=.9)


def comparisons(fig, conditions, endpoints):
    heading(fig, .42, .99, "A", "Endpoint-swap recall",
            "Swap 321  ·  three cued rings correct at 2 s  ·  η = 0.05  ·  bootstrap 95% CI")
    heading(fig, 7.38, .99, "B", "Jamming inversion index",
            "Mean recall for cycles 231 and 312 minus recall for swap 321 (percentage points)")
    label(fig, .42, 1.61, "Topology", 8.5, weight="bold")
    label(fig, 1.29, 1.61, "Open node = empty slot at release", 8, SLATE)
    label(fig, 5.0, 1.61, "Recall (%)", 8.5, weight="bold", ha="center")
    label(fig, 7.38, 1.61, "Topology", 8.5, weight="bold")
    label(fig, 10.02, 1.61, "Paired 95% CI", 8, SLATE)
    for x, eta, marker in [(11.37, .05, "o"), (12.52, .15, "D")]:
        fig.add_artist(Line2D([x/W], [1-1.61/H], transform=fig.transFigure, marker=marker,
                              ms=4.5, mec=NAVY, mfc="white" if eta == .15 else NAVY))
        label(fig, x+.12, 1.61, f"η = {eta}", 8.3)
    label(fig, 13.94, 1.61, "η = 0.05", 8, SLATE, ha="right")
    top, height = 1.76, 2.37
    a = axes(fig, 3.18, top, 3.14, height)
    b = axes(fig, 9.65, top, 3.56, height)
    for ax in (a, b):
        ax.set(ylim=(8.5, -.5), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.6)
    a.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
    b.set(xlim=(-40, 48), xticks=[-40, -20, 0, 20, 40], xticklabels=["−40", "−20", "0", "+20", "+40"])
    b.axvline(0, color=NAVY, lw=1)
    for i, (name, short) in enumerate(NAMES.items()):
        y = top + (i+.5)*height/9
        graph(fig, .44, y, conditions[name, .05])
        label(fig, .93, y, short, 9.5)
        label(fig, 7.38, y, short, 9.2)
        col = TEAL if name in (HUB, UNCAL, DUMMY, CYCLE) else CORAL if name in (CENTER, END) else SLATE
        ep = 100 * endpoints[name, .05, CUE]
        a.hlines(i, 0, ep[0], color=col, alpha=.13, lw=5)
        interval(a, i, ep, col)
        label(fig, 6.96, y, f"{ep[0]:.1f}%", 9.6, col, ha="right", weight="bold")
        for eta, offset in ((.05, -.14), (.15, .16)):
            inv = conditions[name, eta][CUE]["inversion"]
            vals = 100*np.array([inv[k] for k in ("mean", "lo", "hi")])
            col = CORAL if vals[0] > 0 else TEAL
            interval(b, i+offset, vals, col, "D" if eta == .15 else "o", eta == .15)
            if eta == .05:
                label(fig, 13.94, y, f"{vals[0]:+.1f}".replace("-", "−"), 9.6, col,
                      ha="right", weight="bold")

    hub = endpoints[HUB, .05, CUE][0]
    label(fig, .43, 4.58, f"{hub/endpoints[JAM, .05, CUE][0]:.1f}×", 17.5, TEAL, weight="bold")
    label(fig, 1.27, 4.58, "hub vs. jammed P3 (κ = 6)", 9)
    label(fig, 3.80, 4.58, f"{hub/endpoints[CENTER, .05, CUE][0]:g}×", 17.5, TEAL, weight="bold")
    edges = len(conditions[HUB, .05]["edges"])
    assert edges == len(conditions[CENTER, .05]["edges"]) == len(conditions[END, .05]["edges"])
    label(fig, 4.53, 4.58, f"hub vs. P4  ·  {edges} edges each", 9)
    label(fig, 7.38, 4.58, "−  Normal", 10, TEAL, weight="bold")
    label(fig, 8.23, 4.58, "Swapping two is easier", 9)
    label(fig, 10.89, 4.58, "+  Inverted", 10, CORAL, weight="bold")
    label(fig, 11.82, 4.58, "Moving all three is easier", 9)


def physical(fig, r, results):
    rate, t = r["ring_r"], r["t"]
    assert rate.shape == (401, 4, 128)
    # Re-read each saved checkpoint directly from the physical rates.
    angle = np.arange(128)*2*np.pi/128
    harmonic = (rate * np.exp(1j*angle)).mean(axis=-1)
    mag = 2*np.sqrt(abs(harmonic)**2 + 1e-12)
    np.testing.assert_allclose(mag, r["ring_mag"], atol=2e-7)
    frames, states = r["checkpoint_frames"], r["expected_states"]
    delta = np.angle(harmonic[frames]) - r["init_phases"][states]
    err = abs(np.rad2deg(np.angle(np.exp(1j*delta))))
    ok = np.where(states == 0, mag[frames] < .10, (mag[frames] > .15) & (err < 20))
    np.testing.assert_array_equal(ok, r["checkpoint_ok"])
    np.testing.assert_array_equal(states[-1], r["target"])
    assert ok[-1, 1:].all() and not ok[-1, 0]
    seed = r["seed_index"].item()
    heading(fig, .42, 5.05, "C", "Routing through a physical hub",
            f"Star4 empty hub  ·  target 321  ·  seed {seed}  ·  first 500 ms")
    left, width, stop = 1.05, 4.52, .5
    strip = axes(fig, left, 5.62, width, .19)
    strip.set(xlim=(0, stop), ylim=(0, 1))
    strip.set_axis_off()
    label(fig, .42, 5.716, "Relay", 8.3, weight="bold")
    starts = r["accepted_ticks"] * r["dt"]
    # The producer's timer holds both rings for 140 integration steps.
    for start, leaf in zip(starts, r["accepted_leaves"]):
        if start >= stop:
            break
        duration = 140 * r["dt"]
        strip.add_patch(Rectangle((start, .02), duration, .96, facecolor=TEAL, lw=0))
        strip.text(start+duration/2, .5, f"0 ↔ {leaf}", ha="center", va="center",
                   fontsize=7.8, color="white", weight="bold")
    at = t[frames[-1]]
    fig.add_artist(Line2D([5.70/W]*2, [1-5.64/H, 1-5.79/H], transform=fig.transFigure,
                          color=GOLD, lw=2))
    label(fig, 5.78, 5.716, f"At {1000*at:.0f} ms", 9, weight="bold")
    half_sample = (t[1]-t[0])/2
    phase_step = 360/rate.shape[-1]
    target_phase = np.rad2deg(r["init_phases"][r["target"]]) % 360
    n = np.searchsorted(t, stop, side="right")
    for ring in range(4):
        y = 5.92 + ring*.392
        ax = axes(fig, left, y, width, .366)
        ax.imshow(rate[:n, ring].T, origin="lower", interpolation="nearest",
                  extent=[-half_sample, t[n-1]+half_sample, -phase_step/2, 360-phase_step/2],
                  aspect="auto", cmap=RATE, vmin=0, vmax=1)
        ax.axvline(at, lw=.95, color=GOLD)
        if ring:
            ax.axhline(target_phase[ring], lw=1.05, color="white", ls=(0, (3, 2)))
        ax.set(xlim=(0, stop), yticks=[], xticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if ring == 3:
            ax.set(xticks=np.arange(6)/10, xticklabels=[str(i) for i in range(0, 501, 100)])
        label(fig, .42, y+.18, f"M{ring}", 10, weight="bold")
        title = "Hub occupied" if ring == 0 else f"Item {r['target'][ring]} aligned"
        label(fig, 5.78, y+.10, title, 8.8, CRIMSON if ring == 0 else TEAL, weight="bold")
        note = f"Amplitude {mag[frames[-1], 0]:.2f}" if ring == 0 else f"Error {err[-1, ring]:.1f}°"
        label(fig, 5.78, y+.26, note, 8, SLATE)

    label(fig, .42, 7.83, "Ring phase 0–360° ↑", 8.2, SLATE)
    label(fig, 3.30, 7.83, "Time (ms)", 8.6, ha="center")
    # A miniature heatmap key shares the raster's exact colormap and scale.
    label(fig, 4.33, 7.83, "Rate", 8.1)
    label(fig, 4.76, 7.83, "0", 8)
    key = axes(fig, 4.91, 7.79, .49, .08)
    key.imshow(np.linspace(0, 1, 128)[None, :], cmap=RATE, aspect="auto")
    key.set_axis_off()
    label(fig, 5.48, 7.83, "1", 8)
    label(fig, 5.78, 7.83, "Dashed = cue", 8.2, SLATE)
    # No further M3 event intervenes between vacancy and recovered bump.
    f = frames[1]
    next_event = starts[starts > t[f]][0]
    g = np.flatnonzero((t > t[f]) & (t < next_event) & (mag[:, 3] > .15))[0]
    assert mag[f, 3] < .10
    label(fig, .42, 8.12, f"M3 regrows a bump between relays · amplitude {mag[f, 3]:.3f} at"
          f" {t[f]*1000:.0f} ms → {mag[g, 3]:.3f} at {t[g]*1000:.0f} ms.", 9)
    mult = results["algebra"]["linear_euler_multiplier"]
    label(fig, .42, 8.36, f"Sec. 2.1 · OFF/BUMP boundary. The OFF state is unstable here"
          f" (linear multiplier {mult:.3f} > 1).", 8.6, SLATE)
    return at, mag[frames[-1], 0], err[-1, 1:]


def dynamics(fig, curves, endpoints):
    heading(fig, 7.38, 5.05, "D", "Endpoint-swap dynamics",
            "Target 321  ·  η = 0.05  ·  mean recall across paired phase seeds")
    for x, style, title in [(7.72, "-", "Neural rate model"),
                            (9.78, "--", "Exact continuous-time Markov chain (CTMC)")]:
        stroke(fig, x, x+.30, 5.70, NAVY, 1.65, ls=style)
        label(fig, x+.40, 5.70, title, 9)
    x, y, width, height = 7.99, 5.95, 3.89, 1.90
    ax = axes(fig, x, y, width, height)
    ax.set(xlim=(0, 2), ylim=(0, 85), xticks=[0, .5, 1, 1.5, 2], yticks=[0, 20, 40, 60, 80])
    ax.set_xlabel("Time (s)", labelpad=4)
    ax.set_ylabel("Recall (%)", labelpad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.6)
    for name, color in SERIES.items():
        for model in (CUE, "ctmc"):
            t, p = curves[name, model]
            ax.plot(t, p, ls="-" if model == CUE else (0, (3, 2)), lw=1.9 if model == CUE else 1.2,
                    color=color, zorder=3 if model == "ctmc" else 2)
    # Space labels in page coordinates while preserving their order at 2 s.
    label_y = y-.09
    for name in SERIES:
        color = SERIES[name]
        last = curves[name, CUE][1][-1]
        endpoint_y = y + height*(1-last/85)
        label_y = max(label_y+.25, endpoint_y)
        ax.plot(2, last, "o", ms=3.4, color=color, clip_on=False)
        fig.add_artist(Line2D([(x+width+.03)/W, 12.25/W], [1-endpoint_y/H, 1-label_y/H],
                              transform=fig.transFigure, lw=.85, color=color))
        label(fig, 12.33, label_y, NAMES[name], 9.2, color, weight="bold")
    hub = endpoints[HUB, .05, CUE][0]
    ctmc = endpoints[HUB, .05, "ctmc"][0]
    full = endpoints[HUB, .05, "neural"][0]
    label(fig, 7.38, 8.36, f"Empty hub at 2 s  ·  {hub:.1%} three-cue recall  ·  {full:.1%}"
          f" with vacancy required  ·  {ctmc:.1%} CTMC", 8.6, SLATE)


def check_layout(fig):
    """Check visible text (including ticks) for intersections and page clipping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        if not all(fig.bbox.contains(*corner) for corner in box.get_points()):
            raise ValueError(f"Text outside page: {artist.get_text()}")
        for other, s in boxes:
            if box.overlaps(other):
                raise ValueError(f"Overlapping text: {artist.get_text()!r}, {s!r}")
        boxes.append((box, artist.get_text()))
    return len(boxes)


def main():
    results, conditions, endpoints, curves, raster = read_data()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
    label(fig, .42, .37, "A workspace hub rescues endpoint swaps in working memory", 20, weight="bold")
    label(fig, 13.94, .27, "EXPERIMENT 4", 9.5, TEAL, weight="bold", ha="right")
    label(fig, 13.94, .51, f"{results['n_seeds']} paired phase seeds", 9, SLATE, ha="right")
    stroke(fig, .42, 13.97, .69)
    comparisons(fig, conditions, endpoints)
    stroke(fig, .42, 13.97, 4.83)
    at, amp, errors = physical(fig, raster, results)
    dynamics(fig, curves, endpoints)
    count = check_layout(fig)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), dpi=300)
    plt.close(fig)
    print(f"Verified paired intervals for {len(conditions)} arms and {len(curves)} time courses."
          f" Checked {count} text bounds at 300 dpi.")
    print(f"At {at:.3f} s: cued phase errors {errors.round(2)} degrees, hub amplitude {amp:.3f}.")


if __name__ == "__main__":
    main()
