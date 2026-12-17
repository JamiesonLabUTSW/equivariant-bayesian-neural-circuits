#!/usr/bin/env python3
"""
Figure 6: Initial Multi-Species Real Electrophysiology Teaser
1. Gardner et al. (Nature 2022): 483 Rat MEC Grid Cells (Modules 1-3) Directional Fisher & 3-Way Split
2. Steinmetz et al. (Nature 2019): 502 Mouse VISp + 151 LGd Units Gamma Gain & Student-t Kurtosis
3. Alleman et al. (PNAS 2024): 1,461 Macaque 2-Item WM Trials Whitened Swap Log-Odds
"""

import csv
import json
import os
import shutil
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.7,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_PURP = "#9448BC"
C_GRAY = "#5A6577"

with open(os.path.join(DATA_DIR, "real_gardner_directional_fisher.csv")) as f:
    g_fish = list(csv.DictReader(f))
with open(os.path.join(DATA_DIR, "real_gardner_3way_split.csv")) as f:
    g_split = list(csv.DictReader(f))
with open(os.path.join(DATA_DIR, "real_steinmetz_visp_contrast.csv")) as f:
    st_con = list(csv.DictReader(f))
st_dist = np.load(os.path.join(DATA_DIR, "real_steinmetz_visp_distributions.npz"))
with open(os.path.join(DATA_DIR, "real_alleman_macaque_swaps.csv")) as f:
    al_rows = list(csv.DictReader(f))
with open(os.path.join(DATA_DIR, "real_neural_validation_summary.json")) as f:
    summ = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.3))
fig.subplots_adjust(wspace=0.28, hspace=0.35)

# ------------------------------------------------------------------------------
# Panel A: Gardner et al. (Nature 2022) 483 Grid Cells — Theorem 1 Pullback vs Held-Out Spike Fisher
# ------------------------------------------------------------------------------
ax = axes[0, 0]
mod_colors = {"Module 1": C_NAVY, "Module 2": C_BLUE, "Module 3": C_TEAL}
mod_markers = {"Module 1": "o", "Module 2": "s", "Module 3": "^"}

for mname in ["Module 1", "Module 2", "Module 3"]:
    mrows = [r for r in g_fish if r["module"] == mname]
    angs = np.array([float(r["angle_deg"]) for r in mrows])
    pull = np.array([float(r["pullback_fisher_m2"]) for r in mrows])
    emp = np.array([float(r["heldout_emp_fisher_m2"]) for r in mrows])
    nc = int(mrows[0]["n_cells"])
    aniso = float(mrows[0]["median_anisotropy_ratio"])

    ax.plot(angs, pull, color=mod_colors[mname], ls="--", lw=1.9,
            label=f"{mname} ({nc} cells) Thm 1 $4K\\|J_v d\\|^2$")
    ax.plot(angs, emp, color=mod_colors[mname], ls="-", lw=2.2, marker=mod_markers[mname], ms=6,
            label=f"{mname} held-out KL ($\\lambda_{{\\max}}/\\lambda_{{\\min}}={aniso:.2f}$)")

ax.set_xticks([0, 45, 90, 135])
ax.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$"])
ax.set_xlabel("Physical Arena Displacement Direction $d$")
ax.set_ylabel(r"Spatial Fisher Information ($\mathrm{m}^{-2}$)")
ax.set_title("A. Rat MEC Grid Modules: Theorem 1 vs. Held-Out Spikes", loc="left")
ax.set_ylim(0, 4600)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0, ncol=1)

# ------------------------------------------------------------------------------
# Panel B: Gardner Module 1 (166 Simultaneous Grid Cells) 3-Way Split Step-Increment Covariance
# ------------------------------------------------------------------------------
ax = axes[0, 1]
ug = np.array([float(r["u_gain_mean"]) for r in g_split])
svar = np.array([float(r["single_inc_var_cm2"]) for r in g_split])
ccov = np.array([float(r["cross_inc_cov_cm2"]) for r in g_split])
cse = np.array([float(r["cross_inc_se_cm2"]) for r in g_split])
scov = np.array([float(r["shuffled_inc_cov_cm2"]) for r in g_split])

ax.plot(ug, svar, color=C_BLUE, ls="--", lw=2.0, marker="^", ms=6,
        label=r"Single-subset $E[\|\delta\hat{z}_B\|^2]/2$ (shared + private)")
ax.errorbar(ug, ccov, yerr=cse, color=C_TEAL, lw=2.3, marker="o", ms=6.5, capsize=3.5,
            label=r"Disjoint-subset cross-moment $E[\delta\hat{z}_B\cdot\delta\hat{z}_C]/2$")
ax.plot(ug, scov, color=C_VERM, ls=":", lw=1.8, marker="x", ms=6.5,
        label="Global-permutation baseline ($\\approx 0$)")
ax.axhline(0.0, color="#9CA3AF", lw=0.8)
ax.set_xlabel(r"Subset-A Population Gain Quintile $u = U_A(t)/\bar{U}_A$")
ax.set_ylabel(r"120-ms Increment Second / Cross-Moment ($\mathrm{cm}^2$)")
ax.set_title("B. Real Grid Cells: Disjoint-Subset Increment Cross-Moment", loc="left")
ax.set_ylim(-3.5, 43.0)
ax.grid(True, alpha=0.18)
ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.2)
ax.annotate("Positive shared residual\n(shallow raw gain slope)",
            xy=(ug[2], ccov[2]), xytext=(0.58, 17.5),
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
            fontsize=7.8, color="#065F46", fontweight="bold")

# ------------------------------------------------------------------------------
# Panel C: Steinmetz et al. (Nature 2019) Mouse VISp Gamma Population Gain & Contrast Scaling
# ------------------------------------------------------------------------------
ax = axes[1, 0]
u_v = st_dist["u_norm"]
alpha_v = summ["steinmetz_gamma_alpha"]
alpha_raw = summ.get("steinmetz_gamma_alpha_raw", alpha_v)

bins_u = np.linspace(0.15, 2.25, 22)
ax.hist(u_v, bins=bins_u, density=True, color="#BFDBFE", edgecolor=C_BLUE, lw=0.8, alpha=0.85,
        label=f"Unilateral contra VISp $u$ ($N={len(u_v)}$)")

ug_grid = np.linspace(0.05, 2.3, 250)
log_pdf_gam = alpha_v * np.log(alpha_v) - math.lgamma(alpha_v) + (alpha_v - 1.0) * np.log(ug_grid) - alpha_v * ug_grid
ax.plot(ug_grid, np.exp(log_pdf_gam), color=C_NAVY, lw=2.4,
        label=rf"Debiased Gamma ($\hat{{\alpha}}_{{\mathrm{{lat}}}} = {alpha_v:.2f} > 1$)")

ax.text(1.25, 0.13,
        "Feller finite-clock check:\n"
        + rf"• Raw count shape $= {alpha_raw:.2f}$" + "\n"
        + rf"• Shot-debiased $\hat{{\alpha}} = {alpha_v:.2f} > 1$" + "\n"
        + "  (Tail test needs short-lag $\\delta z$)",
        fontsize=7.1, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_NAVY, lw=0.9, alpha=0.94))

# Inset: Narrow- vs broad-spiking firing across unilateral contralateral contrasts
ax_in = ax.inset_axes([0.57, 0.56, 0.40, 0.36])
cs = [float(r["contrast"])*100 for r in st_con]
er = [float(r["E_rate_Hz"]) for r in st_con]
pr = [float(r["PV_rate_Hz"]) for r in st_con]
ax_in.plot(cs, pr, color=C_VERM, marker="s", ms=4, lw=1.6, label="Narrow-spiking")
ax_in.plot(cs, er, color=C_BLUE, marker="o", ms=4, lw=1.6, label="Broad-spiking")
ax_in.set_title("Unilateral Contrast Curves (Hz)", fontsize=7.0, fontweight="bold", pad=2)
ax_in.set_xlabel("Contra Contrast (%)", fontsize=6.8, labelpad=1)
ax_in.tick_params(labelsize=6.5)
ax_in.grid(True, alpha=0.2)
ax_in.legend(loc="upper left", fontsize=6.0, frameon=True)

ax.set_xlabel(r"Normalized Evoked VISp Population Gain $u = U_E / \bar{U}_E$")
ax.set_ylabel("Empirical Density")
ax.set_title("C. Mouse V1 Neuropixels: Shot-Noise-Debiased Gamma Gain", loc="left")
ax.set_xlim(0.1, 2.35)
ax.set_ylim(0, 1.52)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

# ------------------------------------------------------------------------------
# Panel D: Alleman et al. (PNAS 2024) Macaque Retro-Cue WM Swap Log-Odds (N=1,461 Trials)
# ------------------------------------------------------------------------------
ax = axes[1, 1]
dm = np.array([float(r["delta_whitened_nats"]) for r in al_rows])
pm = np.array([float(r["emp_p_swap"]) for r in al_rows])
pse = np.array([float(r["emp_p_swap_se"]) for r in al_rows])

b0 = summ["alleman_whitened_beta0"]
b1 = summ["alleman_whitened_beta1"]
se1 = summ["alleman_whitened_se"]
z1 = summ["alleman_whitened_z"]

d_smooth = np.linspace(min(dm) - 0.5, max(dm) + 0.8, 200)
ax.errorbar(dm, pm, yerr=pse, fmt="o", color=C_NAVY, ms=6.8, lw=1.8, capsize=3.5, zorder=5,
            label=rf"Held-out Macaque trials ($N=1,461$, $z={z1:.2f}$)")
ax.plot(d_smooth, 1.0 / (1.0 + np.exp(-(b0 + b1 * d_smooth))), color=C_BLUE, lw=2.3,
        label=rf"Pooled logistic fit to CV scores ($\hat{{\beta}}_1 = {b1:.2f}\pm{se1:.2f}$)")
ax.plot(d_smooth, 1.0 / (1.0 + np.exp(-(b0 + 0.5 * d_smooth))), color=C_VERM, lw=1.6, ls="--", alpha=0.8,
        label="Reference slope $0.50$ (Sinkhorn)")
ax.plot(d_smooth, 1.0 / (1.0 + np.exp(-(b0 + 1.0 * d_smooth))), color=C_TEAL, lw=1.6, ls="-.", alpha=0.8,
        label="Reference slope $1.00$ (Cayley–Glauber)")

ax.axvline(0.0, color="#9CA3AF", lw=0.9, ls=":")
ax.annotate("11.3% to 25.7% conditional\nswap rate across sextiles",
            xy=(dm[-1], pm[-1]), xytext=(-4.0, 0.30),
            arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
            fontsize=7.8, color=C_NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_BLUE, lw=0.9))

ax.set_xlabel(r"Out-of-Fold Late-Delay Neural Score $\delta_{\mathrm{whitened}}$ (nats)")
ax.set_ylabel(r"Conditional Swap Probability $P_{\mathrm{swap}} / (P_{\mathrm{corr}}+P_{\mathrm{swap}})$")
ax.set_title("D. Macaque WM: Out-of-Fold Neural Score vs. Swap Probability", loc="left")
ax.set_ylim(0.02, 0.52)
ax.grid(True, alpha=0.18)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.2)

pdf_p = os.path.join(FIG_DIR, "fig6_real_neural_data_teaser.pdf")
png_p = os.path.join(FIG_DIR, "fig6_real_neural_data_teaser.png")
fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08)
fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved fig6_real_neural_data_teaser.pdf & .png!")
