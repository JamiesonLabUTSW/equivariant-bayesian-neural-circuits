#!/usr/bin/env python3
"""
Generate clean, large-font, minimalist hero visuals for the conceptual 8-slide deck.
Each plot is designed for instant readability on a 16:9 slide with zero visual clutter.
"""

import csv
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures", "clean_slides")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

NAVY = "#1B365D"
BLUE = "#0072B2"
TEAL = "#008B6B"
ORANGE = "#D95F02"
SLATE = "#334155"
LIGHT = "#F8FAFC"

def load_csv(name):
    with open(os.path.join(DATA_DIR, name)) as f:
        return list(csv.DictReader(f))

# ------------------------------------------------------------------------------
# HERO 1 (Slide 3): Intuitive Orthogonal Split (Bump Height = Evidence vs Position = Posterior)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.4))
theta = np.linspace(-np.pi, np.pi, 400)
bump_hi = 2.6 * np.exp(-0.5 * ((theta - 0.65) / 0.55) ** 2) + 0.22
bump_lo = 1.25 * np.exp(-0.5 * ((theta + 0.85) / 0.55) ** 2) + 0.22

ax.fill_between(theta, 0, bump_hi, color=NAVY, alpha=0.14)
ax.plot(theta, bump_hi, color=NAVY, lw=3.2, label="High-evidence sensory cue")
ax.fill_between(theta, 0, bump_lo, color=ORANGE, alpha=0.14)
ax.plot(theta, bump_lo, color=ORANGE, lw=2.8, ls="--", label="Ambiguous / weak cue")

# Annotate Height = Model Evidence (Trivial Mode)
ax.annotate("", xy=(0.65, 2.82), xytext=(0.65, 0.22),
            arrowprops=dict(arrowstyle="<->", color=TEAL, lw=2.4))
ax.text(0.82, 1.85, "Integrated Activity\n(Uniform Mode)\n= Model Evidence",
        color=TEAL, fontsize=11.5, fontweight="bold", va="center")

# Annotate Position = Posterior Sample (Feature Modes)
ax.annotate("", xy=(0.65, 0.52), xytext=(-0.85, 0.52),
            arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2.4))
ax.text(-0.10, 0.72, "Bump Position\n(Feature Modes)\n= Posterior Belief",
        color=BLUE, fontsize=11.5, fontweight="bold", ha="center", va="bottom")

ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(0, 3.35)
ax.set_xticks([-np.pi, 0, np.pi])
ax.set_xticklabels([r"$-\pi$", "0", r"$+\pi$"])
ax.set_xlabel("Preferred Feature / Symmetry Coordinate")
ax.set_ylabel("Neural Population Activity")
ax.set_title("One Population, Two Orthogonal Signals", pad=10, color=NAVY)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
ax.grid(True, alpha=0.18)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "hero_ring_split.pdf"))
plt.close(fig)

# ------------------------------------------------------------------------------
# HERO 2 (Slide 4): All-Timescale Harmonic Clock (Clean Single Plot)
# ------------------------------------------------------------------------------
rows_h = load_csv("harmonic_clock_bimodal.csv")
zc = np.array([float(r["z_center"]) for r in rows_h])
pi_t = np.array([float(r["pi_true"]) for r in rows_h])
e_wall = np.array([float(r["emp_wall"]) for r in rows_h])
e_rew = np.array([float(r["emp_invU_reweighted"]) for r in rows_h])

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.fill_between(zc, e_wall, color=ORANGE, alpha=0.18, label="Wall-clock occupancy (fast valley crossing)")
ax.plot(zc, e_wall, color=ORANGE, lw=2.2, ls="--")
ax.plot(zc, pi_t, color=NAVY, lw=3.2, label="True bimodal posterior")
ax.scatter(zc[::2], e_rew[::2], color=TEAL, s=44, zorder=6, label="Inverse-gain-weighted samples")

ax.annotate("Lower gain increases\nlocal diffusivity", xy=(0.0, 0.11), xytext=(0.0, 0.37),
            ha="center", fontsize=11, fontweight="bold", color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.8),
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=ORANGE, lw=1.0))

ax.set_xlabel("Latent Feature Coordinate")
ax.set_ylabel("Probability Density")
ax.set_title("Self-Pacing Harmonic Clock Across Barriers", pad=10, color=NAVY)
ax.set_ylim(0, 0.80)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=9.8)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "hero_harmonic_clock.pdf"))
plt.close(fig)

# ------------------------------------------------------------------------------
# HERO 3 (Slide 5): Exact Half-Time Place Field Diffusing Around a Wall
# ------------------------------------------------------------------------------
pl = np.load(os.path.join(DATA_DIR, "place_halftime_obstacle.npz"))
m64 = pl["map_tau64"]

fig, ax = plt.subplots(figsize=(5.8, 4.5))
cmap = plt.cm.magma.copy()
cmap.set_bad(color="#CBD5E1")
im = ax.imshow(m64, origin="lower", cmap=cmap, interpolation="nearest")
ax.scatter([7], [11], color="#38BDF8", edgecolors="white", s=110, lw=2.0, zorder=6)
ax.text(7, 13.0, "Field Center", color="white", fontsize=11, fontweight="bold", ha="center")
ax.text(13.0, 11.0, "Reflecting\nWall", color="white", fontsize=11, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.32", fc="#0F172A", ec="#64748B", alpha=0.90))
ax.set_title("Exact Half-Time Place Field (Zero Optimization)", pad=10, color=NAVY)
ax.set_xlabel("Arena X")
ax.set_ylabel("Arena Y")
ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Place-Cell Activity", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "hero_place_wall.pdf"))
plt.close(fig)

# ------------------------------------------------------------------------------
# HERO 4 (Slide 6): Bayesian Cayley-Glauber vs Sinkhorn 2x Slope Signature
# ------------------------------------------------------------------------------
rows_s = load_csv("sinkhorn_vs_cayley.csv")
d_lo = np.array([float(r["d_log_odds"]) for r in rows_s])
mb = np.array([float(r["M11_bayes"]) for r in rows_s])
ms = np.array([float(r["M11_sinkhorn"]) for r in rows_s])

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(d_lo, mb, color=NAVY, lw=3.4, label="Bayesian Cayley–Glauber sampling")
ax.plot(d_lo, ms, color=ORANGE, lw=3.0, ls="--", label="Deterministic Sinkhorn normalization")
ax.axhline(0.5, color="#94A3B8", ls=":", lw=1.1)
ax.axvline(0.0, color="#94A3B8", ls=":", lw=1.1)

ax.annotate("Exact 2x steeper\nbinding sensitivity", xy=(1.0, 0.73), xytext=(1.55, 0.30),
            fontsize=11.5, fontweight="bold", color=NAVY,
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.8),
            bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec=BLUE, lw=1.0))

ax.set_xlabel("2-Slot Sensory Evidence (Log-Odds)")
ax.set_ylabel("Correct Slot Binding Probability")
ax.set_title("Falsifiable Test: Stochastic Sampling vs. Sinkhorn", pad=10, color=NAVY)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "hero_sinkhorn.pdf"))
plt.close(fig)

# ------------------------------------------------------------------------------
# HERO 5 (Slide 7): Clean 2-Panel Real Neural Data Teaser (Mouse V1 + Macaque WM)
# ------------------------------------------------------------------------------
st_dist = np.load(os.path.join(DATA_DIR, "real_steinmetz_visp_distributions.npz"))
al_rows = load_csv("real_alleman_macaque_swaps.csv")
with open(os.path.join(DATA_DIR, "real_neural_validation_summary.json")) as f:
    summ = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.6))
plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.84, bottom=0.19)

# Left: Mouse V1 Shot-Noise-Debiased Gamma Gain
ax = axes[0]
u_visp = st_dist["u_norm"]
alpha_v = summ["steinmetz_gamma_alpha"]
alpha_raw = summ.get("steinmetz_gamma_alpha_raw", alpha_v)
u_grid = np.linspace(0.1, 2.3, 250)
pdf_g = (alpha_v**alpha_v / math.gamma(alpha_v)) * (u_grid**(alpha_v - 1.0)) * np.exp(-alpha_v * u_grid)
ax.hist(u_visp, bins=18, range=(0.15, 2.25), density=True, color="#93C5FD", edgecolor=BLUE, alpha=0.65,
        label=f"Unilateral contra V1 trials (N = {len(u_visp)})")
ax.plot(u_grid, pdf_g, color=NAVY, lw=3.0, label=f"Debiased Gamma fit (shape = {alpha_v:.2f} > 1)")
ax.text(1.30, 0.50, rf"Feller finite-clock check:" + "\n" + rf"• Raw shape $= {alpha_raw:.2f}$" + "\n" + rf"• Debiased $\hat{{\alpha}} = {alpha_v:.2f} > 1$",
        fontsize=9.8, color=NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec=TEAL, lw=1.1))
ax.set_title("Mouse V1 Neuropixels (502 units, Steinmetz 2019)", color=NAVY)
ax.set_xlabel("Normalized Population Gain")
ax.set_ylabel("Density")
ax.grid(True, alpha=0.18)
ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.0)

# Right: Macaque WM Swap-Error Association
ax = axes[1]
dm = np.array([float(r["delta_whitened_nats"]) for r in al_rows])
pm = np.array([float(r["emp_p_swap"]) for r in al_rows])
pse = np.array([float(r["emp_p_swap_se"]) for r in al_rows])
b0 = summ["alleman_whitened_beta0"]
b1 = summ["alleman_whitened_beta1"]
z1 = summ["alleman_whitened_z"]
ds = np.linspace(-4.8, 2.0, 150)

ax.errorbar(dm, pm, yerr=pse, fmt="o", color=NAVY, ecolor=NAVY, ms=7.5, capsize=4, lw=1.8,
            label="Out-of-fold macaque trials (N = 1,461)")
ax.plot(ds, 1.0 / (1.0 + np.exp(-(b0 + b1 * ds))), color=BLUE, lw=3.0, label=f"Pooled logistic fit to CV scores (z = {z1:.2f})")
ax.axvline(0.0, color="#94A3B8", ls=":", lw=1.1)
ax.annotate("11.3% to 25.7% swap\nrate across sextiles", xy=(dm[-1], pm[-1]), xytext=(-3.8, 0.25),
            fontsize=10.5, fontweight="bold", color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.8),
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=ORANGE, lw=1.0))
ax.set_title("Macaque 2-Item Working Memory (774 units, Alleman 2024)", color=NAVY)
ax.set_xlabel("Held-Out Pre-Response 2-Slot Neural Evidence")
ax.set_ylabel("Behavioral Swap Error Rate")
ax.set_ylim(0.03, 0.36)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.2)

fig.savefig(os.path.join(FIG_DIR, "hero_real_data.pdf"))
plt.close(fig)
print("All 5 clean conceptual hero visuals generated in:", FIG_DIR)
