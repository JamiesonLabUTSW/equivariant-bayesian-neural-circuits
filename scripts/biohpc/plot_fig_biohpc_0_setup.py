#!/usr/bin/env python3
"""Draw the BioHPC setup overview. Coordinates are printer's points from the top left."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc"
OUT = ROOT / "figures/biohpc/fig_biohpc_0_setup_overview"
NAVY, TEAL, BLUE = "#12263A", "#0E7C7B", "#2563EB"
ORANGE, RED, SLATE = "#D95F02", "#C0392B", "#64748B"
PAPER, CARD, BORDER = "#FFFFFF", "#F8FAFC", "#CBD5E1"
MINT, ICE, PEACH = "#E4F3F1", "#EAF0FE", "#FFF1E7"
WIDTH, HEIGHT = 1044, 460.8
TITLE = "UTSW BioHPC Validation Suite: Three Falsifiable Tests of Equivariant Bayesian Circuits"


def receipt(filename):
    return json.loads((DATA / filename).read_text())


def label(ax, x, y, s, size=8.2, color=NAVY, bold=False, align="left"):
    return ax.text(x, y, s, va="center", ha=align, color=color, fontsize=size,
                   weight="bold" if bold else "normal", zorder=8)


def card(ax, x, y, w, h, fill=CARD, edge=BORDER, radius=5, lw=0.65):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0,rounding_size={radius}",
                 facecolor=fill, edgecolor=edge, linewidth=lw))


def line(ax, points, color=BORDER, lw=0.75, style="-", z=3):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, linestyle=style,
            solid_capstyle="round", zorder=z)


def dot(ax, x, y, r, fill, edge="none", lw=0.7):
    ax.add_patch(Circle((x, y), r, fc=fill, ec=edge, lw=lw, zorder=5))


def arrow(ax, start, end, color=SLATE, scale=6, lw=0.9):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                                 shrinkA=0, shrinkB=0, color=color, lw=lw, zorder=4))


def header(ax, x, w, letter, exp, title, runtime):
    card(ax, x, 59, w, 391)
    label(ax, x+12, 78, letter, 21, NAVY, True)
    label(ax, x+37, 78, exp.upper(), 8, SLATE, True)
    label(ax, x+w-12, 78, runtime, 8, SLATE, align="right")
    label(ax, x+12, 101, title, 13.0, bold=True)


def ring(ax, x, y, phase, name):
    """The circumference has one mark per excitatory unit; colour denotes a schematic bump."""
    theta = np.arange(128) * 2*np.pi/128
    direction = np.column_stack([np.cos(theta), np.sin(theta)])
    bump = np.exp(3.4*(np.cos(theta-phase)-1))
    center = np.array([x, y])
    ends = center + direction*(16.6+3.6*bump[:, None])
    starts = center + direction*13.1
    colors = (1-bump[:, None])*np.array(to_rgb("#97C6C1")) + bump[:, None]*to_rgb(TEAL)
    dot(ax, x, y, 13.1, PAPER, BORDER, 0.45)
    ax.add_collection(LineCollection(np.stack([starts, ends], axis=1),
                                    colors=colors, linewidths=0.6, zorder=4))
    label(ax, x, y, name, 8.8, bold=True, align="center")


def topology(ax, x, graph, edges, lesion, outcome):
    y = 306
    positions = {
        "C₄": [(-15,-11), (15,-11), (15,11), (-15,11)],
        "Double-hub": [(-19,0), (19,0), (0,-14), (0,14)],
        "Star": [(0,0), (0,-15), (-19,13), (19,13)],
    }[graph]
    positions = [(x+dx, y+dy) for dx, dy in positions]
    for a, b in edges:
        cut = lesion in (a, b)
        line(ax, [positions[a], positions[b]], "#CEAD9E" if cut else TEAL,
             0.9 if cut else 1.65, "--" if cut else "-")
    for i, (cx, cy) in enumerate(positions):
        if i == lesion:
            dot(ax, cx, cy, 4.5, PAPER)
            for sign in (-1, 1):
                line(ax, [(cx-3.3, cy-3.3*sign), (cx+3.3, cy+3.3*sign)], RED, 2, z=6)
        else:
            dot(ax, cx, cy, 3.0, PAPER, TEAL if graph != "Star" else NAVY, 1.4)
    label(ax, x, 279, f"{graph} · {len(edges)} edges", 8.2, bold=True, align="center")
    label(ax, x, 333, outcome, 8, TEAL if graph != "Star" else RED, True, "center")


def draw_circuit(ax, x, w, result):
    header(ax, x, w, "A", "Experiment 1", "Four-ring cortical working memory", "GPU · 7m 01s job")
    label(ax, x+12, 123, "Nonlinear continuous attractors", 9.4, bold=True)
    label(ax, x+12, 138, r"128 E units + one fast PV pool per ring  ($\tau_P$ = 2 ms)", 8.2, SLATE)
    # A C4 circuit as a concrete example. Each edge has separate forward and reverse relays.
    p = np.array([[x+44,169], [x+119,169], [x+119,219], [x+44,219]])
    for i, j in [(0,1), (1,2), (2,3), (3,0)]:
        d = p[j]-p[i]
        d = d/np.linalg.norm(d)
        n = np.array([-d[1], d[0]])*2
        arrow(ax, p[i]+20*d+n, p[j]-20*d+n, BLUE, 5, 0.8)
        arrow(ax, p[j]-20*d-n, p[i]+20*d-n, BLUE, 5, 0.8)
    for i, (px, py) in enumerate(p):
        ring(ax, px, py, i*1.1+0.6, f"M{i}")
    label(ax, x+157, 157, r"Local swap gate  $\sigma(\Delta_{ij})$", 9.1, BLUE, True)
    for y, action, timing in [(176, "Copy", "20 ms"), (195, "Overwrite", "35 ms"),
                               (214, "Settle", "15 ms")]:
        dot(ax, x+160, y, 2.2, BLUE)
        label(ax, x+170, y, action, 8.6, bold=True)
        label(ax, x+w-15, y, timing, 8.4, align="right")
    for y in (176, 195):
        arrow(ax, (x+160,y+4), (x+160,y+14), BLUE, 4.5, 0.7)
    label(ax, x+157, 233, r"Relay hold decay  $\tau$ = 250 ms", 8, SLATE)
    line(ax, [(x+12,247), (x+w-12,247)])
    label(ax, x+12, 260, "Single-ring lesions", 9.4, bold=True)
    label(ax, x+w-12, 260, "Dashed edges lost with the silenced ring", 7.4, SLATE, align="right")
    cycle = [(0,1), (1,2), (2,3), (3,0)]
    dh = [(0,1), (0,2), (0,3), (1,2), (1,3)]
    for frac, name, edges, silenced, outcome in [
        (0.17, "C₄", cycle, 0, "P₃ path"), (0.50, "Double-hub", dh, 2, "K₃ triangle"),
        (0.83, "Star", [(0,1),(0,2),(0,3)], 0, "Isolated leaves")]:
        topology(ax, x+w*frac, name, edges, silenced, outcome)

    rows = {r["label"]: r for r in result["conditions"] if r["eta"] == 0.05 and r["kappa_c"] == 6}
    swaps = round(100*result["preflight"]["isolated_swap_100_accuracy"])
    n_orders = rows["DH_lesion_leaf"]["n_targets"]
    label(ax, x+12, 350, f"Score {n_orders} three-item orders at 2.0 s", 9.2, bold=True)
    label(ax, x+12, 363, f"All errors <20°, amplitudes >0.15   ·   {swaps}/100 isolated swaps", 8.1, SLATE)
    label(ax, x+12, 375, "P₃ end-to-end swaps test the saddle-trap hypothesis.", 8.1, SLATE)
    card(ax, x+9, 383, w-18, 58, MINT, "none", 4)
    label(ax, x+18, 394, r"Recall by lesion   ·   $\eta$ = 0.05, $\kappa_c$ = 6", 7.8, TEAL, True)
    for frac, key, title in [
        (0.16,"DH_lesion_leaf","DH leaf"), (0.39,"C4_lesion_any","C₄ ring"),
        (0.61,"DH_lesion_hub","DH hub"), (0.84,"Star_lesion_hub","Star hub")]:
        value = 100*rows[key]["final_recall_mean"]
        value_text = f"{value:.1f}".removesuffix(".0")+"%"
        label(ax, x+w*frac, 413, value_text, 14.2, RED if title == "Star hub" else NAVY, True, "center")
        label(ax, x+w*frac, 430, title, 8.2, align="center")


def arena(ax, x, y):
    """A schematic path, not a trace attributed to a recorded rat."""
    card(ax, x-24, y-11.5, 48, 23, PAPER, SLATE, 1.4)
    t = np.linspace(0, 2*np.pi, 140)
    xx = x + 14*np.sin(2.4*t+0.1) + 5*np.cos(5.8*t)
    yy = y + 6*np.cos(2.9*t) + 2.4*np.sin(5.3*t)
    line(ax, list(zip(xx, yy)), TEAL, 0.75)
    dot(ax, xx[-1], yy[-1], 1.65, TEAL)


def lattice(ax, x, y):
    pts = {(i,j): (x+(i+j/2)*10, y-j*8.66)
           for i in range(-3,4) for j in range(-1,2) if abs(i+j/2)<=2.5}
    for (i,j), p in pts.items():
        for di,dj in [(1,0), (0,1), (-1,1)]:
            if (i+di,j+dj) in pts:
                line(ax, [p, pts[i+di,j+dj]], "#A5C8C5", 0.5)
        dot(ax, *p, 1.15, TEAL)
    for dest in [(1,0), (0,1)]:
        arrow(ax, pts[0,0], pts[dest], TEAL, 5.5, 1.1)


def torus(ax, x, y):
    """Project a parametric torus and paint vector faces in depth order."""
    u, v = np.meshgrid(np.linspace(0,2*np.pi,33), np.linspace(0,2*np.pi,17), indexing="ij")
    a = (1+0.38*np.cos(v))*np.cos(u)
    b = (1+0.38*np.cos(v))*np.sin(u)
    c = 0.38*np.sin(v)
    xy = np.stack([x+21*a, y+17*(0.48*b-0.88*c)], axis=-1)
    depth = 0.88*b+0.48*c
    faces = np.stack([xy[:-1,:-1], xy[1:,:-1], xy[1:,1:], xy[:-1,1:]], axis=2)
    z = (depth[:-1,:-1]+depth[1:,:-1]+depth[1:,1:]+depth[:-1,1:])/4
    shade = np.clip(0.40+0.25*np.sin(v[:-1,:-1])-0.16*b[:-1,:-1], 0.1, 0.9)
    colors = (1-shade[...,None])*np.array(to_rgb(BLUE)) + shade[...,None]*np.ones(3)
    order = np.argsort(z.ravel())
    ax.add_collection(PolyCollection(faces.reshape(-1,4,2)[order],
                      facecolors=colors.reshape(-1,3)[order], edgecolors="#87A8EA",
                      linewidths=0.15, zorder=4))


def draw_models(ax, x, w, rats, macaque):
    header(ax, x, w, "B", "Experiment 2A / 2B", "Multi-species neural model identification", "32-CPU · 41s job")
    card(ax, x+8, 114, w-16, 171, PAPER, BORDER, 4, 0.5)
    label(ax, x+17, 127, "2A", 10, BLUE, True)
    label(ax, x+39, 127, "Gardner · rat MEC torus replay", 10.2, bold=True)
    modules = rats["modules"]
    n_rats = len({m["recording"].split("_")[1] for m in modules})
    label(ax, x+17, 142, f"{n_rats} rats (Q, R, S)   ·   {len(modules)} module-days   ·   {sum(m['n_cells'] for m in modules):,} cells", 8.2, SLATE)
    centers = [x+w*f for f in (0.18,0.49,0.81)]
    for center, draw in zip(centers, [arena,lattice,torus]):
        draw(ax, center, 164)
    for start, end in zip(centers, centers[1:]):
        arrow(ax, (start+32,164), (end-34,164))
    for cx, s in zip(centers, ["2D arena", r"Train-only lattice $B$", r"24 × 24 periodic $T^2$"]):
        label(ax, cx, 186, s, 8.3, bold=True, align="center")
    label(ax, x+17, 201, "Disjoint B and C cells decode phase without a tracking prior.", 8.1)
    label(ax, x+17, 213, "A estimates gain u relative to position and speed.", 8.1)
    for cx, name, detail in zip(centers, ["Path replay", "Power control", "Zero-speed replay"],
                                ["Position + speed Poisson", "Injected 1/u diffusion", "Quiescent sleep_box"]):
        label(ax, cx, 230, name, 8.1, ORANGE, True, "center")
        label(ax, cx, 242, detail, 7.5, align="center")
    card(ax, x+13, 251, w-26, 29, ICE, "none", 3)
    qr = [m["lag120ms"]["excess_raw_cm2"] for m in modules if m["recording"] != "rat_s"]
    s = next(m["lag120ms"]["excess_raw_cm2"] for m in modules if m["recording"] == "rat_s")
    label(ax, x+19, 260, f"Excess shared drift at 120 ms   Q/R {min(qr):+.0f} to {max(qr):+.0f} cm²   ·   S {s:+.2f} cm²", 8.0, NAVY, True)
    label(ax, x+19, 273, "Naive 1/u scaling fails across foraging and sleep.", 8.0, BLUE)

    card(ax, x+8, 290, w-16, 151, PAPER, BORDER, 4, 0.5)
    label(ax, x+17, 303, "2B", 10, BLUE, True)
    label(ax, x+39, 303, "Alleman · macaque working memory", 10.2, bold=True)
    label(ax, x+17, 317, f"Calibrated to {len(macaque['real_per_session'])} sessions   ·   synthetic mechanism recovery", 8.1, SLATE)
    for y, s in [(334,"Cayley T = 1  /  Cue-error"), (347,"Sinkhorn T = 1 or ½")]:
        label(ax, x+17, y, s, 7.6, ORANGE if y == 347 else NAVY)
    arrow(ax, (x+117,340), (x+130,340))
    label(ax, x+175, 334, "750 neurons", 8.9, TEAL, True, "center")
    label(ax, x+175, 347, "mixed selectivity", 7.8, align="center")
    arrow(ax, (x+215,340), (x+230,340))
    label(ax, x+277, 334, "5-fold decoder", 8.9, BLUE, True, "center")
    label(ax, x+277, 347, "identical pipeline", 7.8, align="center")
    line(ax, [(x+17,357), (x+w-17,357)])
    label(ax, x+17, 368, "Blind Cayley vs. Sinkhorn at T = 1 · real session sizes", 8.3, bold=True)
    synth = macaque["synthetic_real_sized_summary"]
    for frac, readout, key, detail, col in [
        (0.26,r"Late-delay $d_{\rm sel}$","slope","unresolved",SLATE),
        (0.74,r"Pre-selection $d_{\rm ev}$","pre_ev","separable",BLUE)]:
        cx = x+w*frac
        accuracy = synth[f"blind_acc_cayley_vs_sinkhorn_T1_{key}"]
        label(ax, cx, 387, readout, 8.7, bold=True, align="center")
        label(ax, cx, 402, f"{accuracy:.1%}   ·   {detail}", 9.5, col, True, "center")
    line(ax, [(x+w/2,381), (x+w/2,405)])
    card(ax, x+13, 415, w-26, 21, ICE, "none", 3)
    dll = macaque["real_pooled"]["delta_ll_sel_angle_mix"]
    label(ax, x+19, 425.5, f"Real late-delay angle mixture   ΔLL = {dll:+.1f} nats", 8.6, NAVY, True)


def maze(ax, x, y, side, maps):
    wall = maps["wall_base"].astype(bool)
    door = wall & ~maps["wall_viol"].astype(bool)
    step = side/wall.shape[0]
    ax.add_patch(Rectangle((x,y), side, side, fc=PAPER, ec=SLATE, lw=0.65))
    for i in range(1, wall.shape[0]):
        line(ax, [(x+i*step,y), (x+i*step,y+side)], "#DAE3EA", 0.25, z=1)
        line(ax, [(x,y+i*step), (x+side,y+i*step)], "#DAE3EA", 0.25, z=1)
    div = maps["door_cells"][:,1].min()
    gaps = np.where(~wall[:,div])[0]
    for r,c in np.argwhere(wall):
        color = RED if door[r,c] else NAVY
        ax.add_patch(Rectangle((x+c*step,y+r*step),step,step,fc=color,ec=color,lw=0.18,zorder=2))
    ax.add_patch(Rectangle((x+div*step,y+gaps[0]*step),2*step,len(gaps)*step,
                           fc="#CDECE7",ec="none",zorder=2))
    arrow(ax, (x+(div-1.2)*step,y+(gaps[0]+1)*step),
          (x+(div+3.2)*step,y+(gaps[0]+1)*step), TEAL, 5.2, 0.95)
    r,c = maps["start_rc"]
    cx,cy = x+(c+0.5)*step,y+(r+0.5)*step
    dot(ax, cx,cy,2.2,BLUE,PAPER,0.6)
    label(ax, cx-4,cy-5,r"$x_0$",8.7,BLUE,True,"right")


def compass(ax, x, y):
    for d in [(0,-1), (1,0), (0,1), (-1,0)]:
        arrow(ax,(x+6*d[0],y+6*d[1]),(x+15*d[0],y+15*d[1]),BLUE,5.5)
    label(ax, x, y, r"$C_4$", 8.1, BLUE, True, "center")


def draw_maze(ax, x, w, result, maps):
    header(ax, x, w, "C", "Experiment 3", "Hidden-horizon maze & radial evidence",
           f"16-CPU · {result['elapsed_s']:.0f}s analysis")
    maze(ax, x+15, 120, 119, maps)
    label(ax, x+148, 126, "24 × 24 barrier maze", 10, bold=True)
    label(ax, x+148, 142, "Two-cell-thick partition", 8.4, SLATE)
    for y, color, name in [(159,BLUE,"Starting cell"), (174,TEAL,"Main detour gap"),
                           (189,RED,"Test-only shortcut door")]:
        dot(ax, x+151, y, 2.6, color)
        label(ax, x+161, y, name, 8.4)
    compass(ax, x+163, 221)
    label(ax, x+185, 216, "Sensor rotations", 8.3, bold=True)
    label(ax, x+185, 229, "Four orientations", 8, SLATE)
    line(ax, [(x+12,248), (x+w-12,248)])
    label(ax, x+12, 261, "Horizon × capacity", 9.5, bold=True)
    label(ax, x+w-12, 261, "Winner by mean test log score", 7.8, SLATE, align="right")
    horizons = result["horizon_summary"]
    # The 64-landmark geometric result changes sign at the shortest mean horizon.
    taus = sorted(int(k.removeprefix("tau")) for k in result["recon_errors"])
    centers = [x+124, x+246]
    for cx, s in zip(centers, [r"Fixed $\tau$",r"Geometric $K$"]):
        label(ax,cx,279,s,8.7,bold=True,align="center")
    for y, cap, cap_title in [(296,"full","Full state"),(315,"64_landmark","64 landmarks")]:
        label(ax,x+12,y,cap_title,8.1,bold=True)
        for cx, regime in zip(centers, ["fixed","geometric"]):
            winners = ["Half-time" if horizons[f"{cap}__{regime}__tau{tau}"]["delta_ht_minus_sr_mean"] > 0
                       else "SR" for tau in taus]
            mixed = len(set(winners)) > 1
            if mixed:
                groups = {name: [str(t) for t,m in zip(taus,winners) if m == name]
                          for name in dict.fromkeys(winners)}
                cell = " · ".join(f"{m} {','.join(ts)}" for m,ts in groups.items())
            else:
                cell = winners[0]
            fill = CARD if mixed else MINT if cell == "Half-time" else PEACH
            length = 132 if regime == "geometric" else 85
            card(ax,cx-length/2,y-8,length,16,fill,"none",2)
            label(ax,cx,y,cell,7.9,NAVY if mixed else TEAL if cell=="Half-time" else ORANGE,True,"center")
    label(ax,x+12,333,"Mean horizons 8, 32, 128 steps   ·   SR = successor representation",7.8,SLATE)
    line(ax, [(x+12,345), (x+w-12,345)])
    label(ax,x+12,359,"Valid map vs. distance-matched door violation",9.3,bold=True)
    label(ax,x+12,375,r"Trivial-irrep evidence $-\log Z$ vs. orientation entropy $H$",8.6)
    full_rates = [r["frac_mazes_ht_wins"] if "__fixed__" in k else 1-r["frac_mazes_ht_wins"]
                  for k,r in horizons.items() if k.startswith("full__")]
    ood = result["ood_summary"]["64_landmark"]
    gain = ood["neg_log_Z"]["tpr_at_val_5pct_fpr"]/ood["entropy"]["tpr_at_val_5pct_fpr"]
    card(ax,x+9,389,w-18,52,MINT,"none",4)
    label(ax,x+17,402,f"Full-state crossover in {min(full_rates):.0%}–{max(full_rates):.0%} of test mazes",10.1,NAVY,True)
    label(ax,x+17,418,"64 landmarks retain the crossover at 32 and 128 steps.",8.2)
    label(ax,x+17,431,rf"$-\log Z$ yields {gain:.1f}× the TPR of $H$ at 5% validation FPR (64 landmarks).",7.8,TEAL)


def check_text(fig, ax):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    seen = []
    for text in ax.texts:
        box = text.get_window_extent(renderer)
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError(f"Text outside canvas: {text.get_text()}")
        for other, prev in seen:
            if box.overlaps(prev):
                raise ValueError(f"Text overlap: {other!r} and {text.get_text()!r}")
        seen.append((text.get_text(), box))


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
                         "pdf.fonttype":42, "figure.facecolor":PAPER, "savefig.facecolor":PAPER})
    fig = plt.figure(figsize=(14.5,6.4), dpi=150)
    ax = fig.add_axes((0,0,1,1), xlim=(0,WIDTH), ylim=(HEIGHT,0))
    ax.set_axis_off()
    label(ax, 14, 22, TITLE, 18, NAVY, True)
    # Hardware and wall times across UTSW BioHPC GPU and CPU compute nodes.
    label(ax, 15, 43, "UTSW BioHPC  RTX PRO 6000 Blackwell GPU     ·     512 GB / 32-CPU Node     ·     512 GB / 16-CPU Node",
          9, SLATE)
    draw_circuit(ax,14,323,receipt("exp1/exp1_four_ring_wm_results.json"))
    draw_models(ax,347,350,receipt("exp2a/exp2a_all_rats_results.json"),
                receipt("exp2b/exp2b_alleman_calibration_results.json"))
    with np.load(DATA/"exp3/exp3_hero_maze_maps.npz") as maps:
        draw_maze(ax,707,323,receipt("exp3/exp3_maze_results.json"),maps)
    check_text(fig, ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), metadata={"Title": TITLE})
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
