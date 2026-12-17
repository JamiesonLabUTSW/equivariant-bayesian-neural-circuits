#!/usr/bin/env python3
"""
Empirical Validation on Three Real Multi-Species Electrophysiology Datasets:
1. Gardner et al. (Nature 2022): 483 simultaneously recorded Rat R MEC grid cells (Modules 1-3)
2. Steinmetz et al. (Nature 2019): 502 Mouse VISp + 151 LGd Neuropixels units across visual contrasts
3. Alleman et al. (PNAS 2024): 1,971 Macaque 2-item retro-cue working-memory trials (774 units)
"""

import csv
import json
import os
import pickle
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.environ.get(
    "REAL_DATA_DIR",
    os.path.join(BASE_DIR, "raw_external_data"),
)
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

rng = np.random.default_rng(20261216)

summary_stats = {}

# ==============================================================================
# PART 1: GARDNER ET AL. (NATURE 2022) RAT R DAY 1 NEUROPixels GRID CELLS (483 CELLS)
# ==============================================================================
print("[1/3] Analyzing Gardner et al. (2022) Rat R Day 1 MEC Grid Cells (483 neurons)...")
g = np.load(os.path.join(REAL_DIR, "rat_r_day1_grid_modules_1_2_3.npz"), allow_pickle=True)
t_full = g["t"]
x_full = g["x"]
y_full = g["y"]

# Valid open_field_1 intervals from rat_r_day1_sessions.txt: [7457, 14778] U [14890, 16045]
valid_of = (((t_full >= 7457.0) & (t_full <= 14778.0)) | ((t_full >= 14890.0) & (t_full <= 16045.0)))
valid_of &= np.isfinite(x_full) & np.isfinite(y_full)
t_of = t_full[valid_of]
x_of = x_full[valid_of]
y_of = y_full[valid_of]

# Bin into non-overlapping h = 0.20 s (200 ms) windows along continuous open_field_1 time
h_bin = 0.20
t_edges = np.arange(7457.0, 16045.0, h_bin)
n_bins = len(t_edges) - 1
bin_centers = 0.5 * (t_edges[:-1] + t_edges[1:])

# Map tracking x, y to 200ms bins
idx_tr = np.searchsorted(t_edges, t_of) - 1
valid_tr = (idx_tr >= 0) & (idx_tr < n_bins)
bin_cnt = np.bincount(idx_tr[valid_tr], minlength=n_bins)
bx = np.zeros(n_bins); by = np.zeros(n_bins)
np.add.at(bx, idx_tr[valid_tr], x_of[valid_tr])
np.add.at(by, idx_tr[valid_tr], y_of[valid_tr])
good_bin = bin_cnt >= 15  # at least 150ms of valid 100Hz tracking
good_gap = ~((bin_centers > 14778.0) & (bin_centers < 14890.0))
good_bin &= good_gap
bx[good_bin] /= bin_cnt[good_bin]
by[good_bin] /= bin_cnt[good_bin]

# Estimate running speed and keep active navigation (> 0.05 m/s)
spd = np.zeros(n_bins)
spd[1:] = np.hypot(bx[1:] - bx[:-1], by[1:] - by[:-1]) / h_bin
active_bin = good_bin & (spd > 0.05) & (spd < 1.2)

# Split strictly into First Half (Train) and Second Half (Held-Out Test)
mid_t = np.median(bin_centers[active_bin])
train_mask = active_bin & (bin_centers <= mid_t)
test_mask = active_bin & (bin_centers > mid_t)

# Build 2D spatial grid [-0.65, 0.65]^2 (26 x 26 = 5 cm bins, smoothed with sigma = 6 cm Gaussian kernel)
ng = 26
gx = np.linspace(-0.65, 0.65, ng)
gy = np.linspace(-0.65, 0.65, ng)
dg = gx[1] - gx[0]  # 0.052 m
GX, GY = np.meshgrid(gx, gy)  # shape (ng, ng)
sig_sm = 0.065

def fit_smooth_ratemaps(spk_mat_train, x_tr, y_tr):
    # spk_mat_train: (N_train, N_cells) spike counts per h_bin
    # Kernel density smoothing at (GX, GY)
    dx2 = (x_tr[:, None, None] - GX[None, :, :])**2 + (y_tr[:, None, None] - GY[None, :, :])**2
    W = np.exp(-0.5 * dx2 / (sig_sm**2))  # (N_train, ng, ng)
    occ = np.sum(W, axis=0) + 1e-6        # (ng, ng)
    # Weighted spike counts per cell: tensordot (N_cells, N_train) x (N_train, ng, ng)
    num = np.tensordot(spk_mat_train.T, W, axes=([1], [0]))  # (N_cells, ng, ng)
    return np.maximum(num / occ[None, :, :], 1e-4)  # expected spike count per h_bin!

gardner_mod_rows = []
mod1_counts_all = None

for mod_idx, mod_key in enumerate(["spikes_mod1", "spikes_mod2", "spikes_mod3"], start=1):
    d_mod = g[mod_key].item()
    c_keys = sorted(d_mod.keys())
    n_cells = len(c_keys)
    counts = np.zeros((n_bins, n_cells), dtype=np.float32)
    for ci, ck in enumerate(c_keys):
        st_c = np.asarray(d_mod[ck], dtype=np.float64)
        bi = np.searchsorted(t_edges, st_c) - 1
        vb = (bi >= 0) & (bi < n_bins)
        np.add.at(counts[:, ci], bi[vb], 1.0)
    if mod_idx == 1:
        mod1_counts_all = counts

    mu_maps = fit_smooth_ratemaps(counts[train_mask], bx[train_mask], by[train_mask])  # (n_cells, ng, ng)
    # Unit-norm square-root embedding v_i(x) = sqrt(mu_i(x) / sum_j mu_j(x)) and local total count K(x) = sum_j mu_j(x)
    K_map = np.sum(mu_maps, axis=0)  # (ng, ng) expected module spikes per 200ms bin
    V_map = np.sqrt(mu_maps / K_map[None, :, :])  # ||v(x)||_2 = 1 everywhere!

    # Compute pullback Fisher tensor I_pullback(x) = 4 * K(x) * J_v^T J_v on interior [3:-3, 3:-3]
    dv_dx = (V_map[:, 3:-3, 4:-2] - V_map[:, 3:-3, 2:-4]) / (2.0 * dg)
    dv_dy = (V_map[:, 4:-2, 3:-3] - V_map[:, 2:-4, 3:-3]) / (2.0 * dg)
    K_int = K_map[3:-3, 3:-3]

    I_xx = 4.0 * K_int * np.sum(dv_dx * dv_dx, axis=0)
    I_yy = 4.0 * K_int * np.sum(dv_dy * dv_dy, axis=0)
    I_xy = 4.0 * K_int * np.sum(dv_dx * dv_dy, axis=0)

    # Eigenvalue isotropy ratio lambda_max / lambda_min across interior points
    tr_I = I_xx + I_yy
    det_I = I_xx * I_yy - I_xy**2
    disc_I = np.sqrt(np.maximum(tr_I**2 - 4.0 * det_I, 0.0))
    lam_max = 0.5 * (tr_I + disc_I)
    lam_min = np.maximum(0.5 * (tr_I - disc_I), 1e-6)
    aniso_ratio = float(np.median(lam_max / lam_min))

    # Directional pullback Fisher along 4 angles: 0, 45, 90, 135 deg + Empirical Held-Out Spike Fisher!
    # On held-out test set, evaluate empirical local linear Fisher discriminability (d_mu^T Cov_test^{-1} d_mu / step^2)
    # across interior spatial cells with >= 12 held-out visits in neighboring bins!
    angles_deg = [0, 45, 90, 135]
    offsets = [(1, 0), (1, 1), (0, 1), (-1, 1)]  # grid steps (dx_idx, dy_idx) * 2 bins (~10.4 cm separation)
    # Assign test bins to nearest grid cell
    ix_te = np.argmin(np.abs(bx[test_mask, None] - gx[None, :]), axis=1)
    iy_te = np.argmin(np.abs(by[test_mask, None] - gy[None, :]), axis=1)
    cnt_te = counts[test_mask]

    for ang, (ox, oy) in zip(angles_deg, offsets):
        step_m = np.hypot(2 * ox * dg, 2 * oy * dg)
        u_vec = np.array([ox, oy], dtype=float) / np.hypot(ox, oy)
        pull_vals = []
        emp_vals = []
        for gy_i in range(4, ng - 4):
            for gx_i in range(4, ng - 4):
                m1 = (np.abs(ix_te - (gx_i - ox)) <= 1) & (np.abs(iy_te - (gy_i - oy)) <= 1)
                m2 = (np.abs(ix_te - (gx_i + ox)) <= 1) & (np.abs(iy_te - (gy_i + oy)) <= 1)
                if np.sum(m1) >= 18 and np.sum(m2) >= 18:
                    # Pullback prediction at (gy_i, gx_i)
                    iy_int, ix_int = gy_i - 3, gx_i - 3
                    I_loc = np.array([[I_xx[iy_int, ix_int], I_xy[iy_int, ix_int]],
                                      [I_xy[iy_int, ix_int], I_yy[iy_int, ix_int]]])
                    pull_vals.append(float(u_vec @ I_loc @ u_vec))

                    # Empirical held-out Poisson/KL discriminability:
                    # 2 * D_KL_Poisson(mean1 || mean2)_sym / step_m^2 = sum_i (m2_i - m1_i) log(m2_i / m1_i) / step_m^2
                    c1 = np.mean(cnt_te[m1], axis=0) + 0.05
                    c2 = np.mean(cnt_te[m2], axis=0) + 0.05
                    # Bias-corrected symmetric Poisson KL / step^2:
                    kl_sym = np.sum((c2 - c1) * np.log(c2 / c1))
                    # Subtract finite-sample null bias via split-half permutation within pooled (m1+m2)
                    pooled_idx = np.where(m1 | m2)[0]
                    perm_p = rng.permutation(pooled_idx)
                    half_n = len(pooled_idx) // 2
                    cp1 = np.mean(cnt_te[perm_p[:half_n]], axis=0) + 0.05
                    cp2 = np.mean(cnt_te[perm_p[half_n:2*half_n]], axis=0) + 0.05
                    kl_null = np.sum((cp2 - cp1) * np.log(cp2 / cp1))
                    emp_vals.append(float(max(kl_sym - kl_null, 0.0) / (step_m**2)))

        gardner_mod_rows.append({
            "module": f"Module {mod_idx}",
            "n_cells": n_cells,
            "angle_deg": ang,
            "pullback_fisher_m2": float(np.median(pull_vals)),
            "heldout_emp_fisher_m2": float(np.median(emp_vals)),
            "median_anisotropy_ratio": aniso_ratio,
            "mean_spike_count_200ms": float(np.mean(K_int)),
        })
    print(f"  Module {mod_idx} ({n_cells} cells): pullback={np.mean([r['pullback_fisher_m2'] for r in gardner_mod_rows if r['module']==f'Module {mod_idx}']):.1f} m^-2, heldout={np.mean([r['heldout_emp_fisher_m2'] for r in gardner_mod_rows if r['module']==f'Module {mod_idx}']):.1f} m^-2, anisotropy={aniso_ratio:.2f}")

with open(os.path.join(DATA_DIR, "real_gardner_directional_fisher.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gardner_mod_rows[0].keys()))
    w.writeheader()
    w.writerows(gardner_mod_rows)

# --- 1B: 3-Way Split-Population Step-Increment Test on 166 Real Simultaneous Module 1 Grid Cells ---
# Use 120 ms temporal bins: Subset A (55 cells) measures gain u(t), Subsets B (55) & C (56) decode drift-corrected increments!
h_step = 0.12
t_ed12 = np.arange(7457.0, 16045.0, h_step)
nb12 = len(t_ed12) - 1
bc12 = 0.5 * (t_ed12[:-1] + t_ed12[1:])
itr12 = np.searchsorted(t_ed12, t_of) - 1
vtr12 = (itr12 >= 0) & (itr12 < nb12)
cnt12 = np.bincount(itr12[vtr12], minlength=nb12)
bx12 = np.zeros(nb12); by12 = np.zeros(nb12)
np.add.at(bx12, itr12[vtr12], x_of[vtr12]); np.add.at(by12, itr12[vtr12], y_of[vtr12])
good12 = (cnt12 >= 9) & (~((bc12 > 14778.0) & (bc12 < 14890.0)))
bx12[good12] /= cnt12[good12]; by12[good12] /= cnt12[good12]
spd12 = np.zeros(nb12); spd12[1:] = np.hypot(bx12[1:] - bx12[:-1], by12[1:] - by12[:-1]) / h_step
act12 = good12 & (spd12 > 0.05) & (spd12 < 1.2)
mid12 = np.median(bc12[act12])
tr12 = act12 & (bc12 <= mid12)

d_m1 = g["spikes_mod1"].item()
ck_m1 = sorted(d_m1.keys())
counts12 = np.zeros((nb12, len(ck_m1)), dtype=np.float32)
for ci, ck in enumerate(ck_m1):
    bi12 = np.searchsorted(t_ed12, np.asarray(d_m1[ck], dtype=np.float64)) - 1
    vb12 = (bi12 >= 0) & (bi12 < nb12)
    np.add.at(counts12[:, ci], bi12[vb12], 1.0)

ng28 = 28
gx28 = np.linspace(-0.65, 0.65, ng28); gy28 = np.linspace(-0.65, 0.65, ng28)
GX28, GY28 = np.meshgrid(gx28, gy28)
dx2_12 = (bx12[tr12, None, None] - GX28[None])**2 + (by12[tr12, None, None] - GY28[None])**2
W12 = np.exp(-0.5 * dx2_12 / (0.06**2))
occ12 = np.sum(W12, axis=0) + 1e-6
mu_m1_12 = np.maximum(np.tensordot(counts12[tr12].T, W12, axes=([1], [0])) / occ12[None], 1e-4)

perm_c = rng.permutation(len(ck_m1))
subA, subB, subC = perm_c[:55], perm_c[55:110], perm_c[110:]
te_elig = act12 & (bc12 > mid12) & (np.abs(bx12) < 0.50) & (np.abs(by12) < 0.50)
pair_t = np.where(te_elig[:-1] & te_elig[1:])[0]
all_te = np.unique(np.concatenate([pair_t, pair_t + 1]))
map_te = {b_i: k for k, b_i in enumerate(all_te)}

def local_decode12(sub_idx):
    lmu = np.log(mu_m1_12[sub_idx]); smu = np.sum(mu_m1_12[sub_idx], axis=0)
    c_sub = counts12[all_te][:, sub_idx]
    ll = np.tensordot(c_sub, lmu, axes=([1], [0])) - smu[None]
    d2 = (bx12[all_te, None, None] - GX28[None])**2 + (by12[all_te, None, None] - GY28[None])**2
    ll = np.where(d2 <= 0.22**2, ll, -1e9)
    p = np.exp(ll - np.max(ll, axis=(1, 2), keepdims=True)); p /= np.sum(p, axis=(1, 2), keepdims=True)
    return np.sum(p * GX28[None], axis=(1, 2)), np.sum(p * GY28[None], axis=(1, 2))

xhB, yhB = local_decode12(subB)
xhC, yhC = local_decode12(subC)
i0 = np.array([map_te[b] for b in pair_t])
i1 = np.array([map_te[b + 1] for b in pair_t])
dx_true = bx12[pair_t + 1] - bx12[pair_t]; dy_true = by12[pair_t + 1] - by12[pair_t]
dzBx = (xhB[i1] - xhB[i0]) - dx_true; dzBy = (yhB[i1] - yhB[i0]) - dy_true
dzCx = (xhC[i1] - xhC[i0]) - dx_true; dzCy = (yhC[i1] - yhC[i0]) - dy_true

U_pair = 0.5 * (np.sum(counts12[pair_t][:, subA], axis=1) + np.sum(counts12[pair_t + 1][:, subA], axis=1))
u_pair = U_pair / np.mean(U_pair)
raw_alpha_m1 = float((np.mean(U_pair)**2) / np.var(U_pair))
shuf_p = rng.permutation(len(pair_t))

qs = np.quantile(u_pair, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
split_gardner_rows = []
for qi in range(5):
    mq = (u_pair >= qs[qi]) & (u_pair <= (qs[qi + 1] if qi == 4 else qs[qi + 1] - 1e-12))
    um = float(np.mean(u_pair[mq]))
    svar = float(0.5 * np.mean(dzBx[mq]**2 + dzBy[mq]**2) * 1e4)
    ccov = float(0.5 * np.mean(dzBx[mq] * dzCx[mq] + dzBy[mq] * dzCy[mq]) * 1e4)
    cse = float(0.5 * np.std(dzBx[mq] * dzCx[mq] + dzBy[mq] * dzCy[mq]) / np.sqrt(np.sum(mq)) * 1e4)
    scov = float(0.5 * np.mean(dzBx[mq] * dzCx[shuf_p][mq] + dzBy[mq] * dzCy[shuf_p][mq]) * 1e4)
    split_gardner_rows.append({
        "quintile": qi + 1, "n_pairs": int(np.sum(mq)), "u_gain_mean": um,
        "single_inc_var_cm2": svar, "cross_inc_cov_cm2": ccov,
        "cross_inc_se_cm2": cse, "shuffled_inc_cov_cm2": scov,
    })
    print(f"  Gain Q{qi+1} (u={um:.2f}, n={np.sum(mq)}): singleIncVar={svar:.2f} | sharedCrossCov={ccov:.2f} +- {cse:.2f} cm^2 | shufNull={scov:.2f}")

with open(os.path.join(DATA_DIR, "real_gardner_3way_split.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(split_gardner_rows[0].keys()))
    w.writeheader()
    w.writerows(split_gardner_rows)

summary_stats["gardner_mod1_gamma_alpha"] = raw_alpha_m1
summary_stats["gardner_n_step_pairs"] = int(len(pair_t))

# ==============================================================================
# PART 2: STEINMETZ ET AL. (NATURE 2019) MOUSE VISp + LGd MULTI-CONTRAST NEUROPIXELS
# ==============================================================================
print("\n[2/3] Analyzing Steinmetz et al. (2019) Mouse VISp + LGd Neuropixels (502 VISp neurons)...")
st = np.load(os.path.join(REAL_DIR, "steinmetz_part0.npz"), allow_pickle=True)["dat"]

# Evoked stimulus window: stim_onset = 0.50 s (bin 50 at 10ms), analyze 50..85 (50ms to 350ms post-onset = 300ms window)
# Contralateral contrast depends on hemisphere! Check which side drives VISp in each session (greater response to max contrast left vs right)
visp_sessions = [0, 2, 3, 7, 9, 11]
contrasts = [0.0, 0.25, 0.5, 1.0]
e_rates_by_c = {c: [] for c in contrasts}
pv_rates_by_c = {c: [] for c in contrasts}
lgd_rates_by_c = {c: [] for c in contrasts}
all_u_norm_visp = []
all_z_fluct_visp = []

for s_i in visp_sessions:
    s = st[s_i]
    ba = np.asarray(s["brain_area"])
    visp_m = (ba == "VISp")
    lgd_m = (ba == "LGd")
    ttp = np.asarray(s["trough_to_peak"]).ravel()
    spks = s["spks"]  # (neurons, trials, 250) @ 10ms

    # In Neuromatch Steinmetz recordings, visual stimuli on the right screen (contrast_right) are contralateral to left-hemisphere probes;
    # restrict contrast curves to unilateral contralateral presentations (contrast_left == 0) to avoid bilateral interference.
    cl = np.asarray(s["contrast_left"]).ravel()
    cr = np.asarray(s["contrast_right"]).ravel()

    # Separate narrow-spiking putative fast-spiking interneurons (ttp <= 10 samples at 30kHz ~ 0.33ms) vs broad-spiking putative E (ttp >= 16 ~ 0.53ms)
    e_m = visp_m & (ttp >= 16)
    pv_m = visp_m & (ttp <= 12)

    for c_val in contrasts:
        tr_c = (cr == c_val) & (cl == 0.0)
        if np.sum(tr_c) >= 5:
            if np.sum(e_m) >= 3:
                e_rates_by_c[c_val].append(float(np.mean(spks[e_m][:, tr_c, 55:85]) / 0.01))
            if np.sum(pv_m) >= 2:
                pv_rates_by_c[c_val].append(float(np.mean(spks[pv_m][:, tr_c, 55:85]) / 0.01))
            if np.sum(lgd_m) >= 5:
                lgd_rates_by_c[c_val].append(float(np.mean(spks[lgd_m][:, tr_c, 55:85]) / 0.01))

    # Single-trial evoked VISp population gain U_E on high-unit sessions (>= 60 VISp units), unilateral cr > 0 (cl == 0)
    if np.sum(visp_m) >= 60:
        X_ev = np.sum(spks[visp_m][:, :, 55:85], axis=2).T.astype(float)
        for c_val in [0.25, 0.5, 1.0]:
            tr_c = np.where((cr == c_val) & (cl == 0.0))[0]
            if len(tr_c) >= 15:
                Xc = X_ev[tr_c]
                Uc = np.sum(Xc, axis=1)
                if np.mean(Uc) > 10:
                    all_u_norm_visp.append(Uc / np.mean(Uc))
                    # Record 1/mean(Uc) shot-noise CV^2 contribution per trial for Poisson-debiased Gamma shape
                    all_z_fluct_visp.append(np.full(len(Uc), 1.0 / np.mean(Uc)))

u_visp_pool = np.concatenate(all_u_norm_visp)
shot_cv2_pool = np.concatenate(all_z_fluct_visp)
raw_var_u = float(np.var(u_visp_pool))
alpha_visp_raw = float(1.0 / raw_var_u)
latent_cv2 = max(raw_var_u - float(np.mean(shot_cv2_pool)), 1e-4)
alpha_visp_debiased = float(1.0 / latent_cv2)

steinmetz_contrast_rows = []
for c_val in contrasts:
    steinmetz_contrast_rows.append({
        "contrast": c_val,
        "E_rate_Hz": float(np.mean(e_rates_by_c[c_val])),
        "E_se_Hz": float(np.std(e_rates_by_c[c_val]) / np.sqrt(len(e_rates_by_c[c_val]))),
        "PV_rate_Hz": float(np.mean(pv_rates_by_c[c_val])),
        "PV_se_Hz": float(np.std(pv_rates_by_c[c_val]) / np.sqrt(len(pv_rates_by_c[c_val]))),
        "LGd_rate_Hz": float(np.mean(lgd_rates_by_c[c_val])),
    })
    print(f"  Contrast {c_val:4.2f}: LGd={np.mean(lgd_rates_by_c[c_val]):5.2f} Hz | Narrow-spiking={np.mean(pv_rates_by_c[c_val]):5.2f} Hz | Broad-spiking={np.mean(e_rates_by_c[c_val]):5.2f} Hz")

print(f"  VISp Evoked Gain (N={len(u_visp_pool)} unilateral trials): raw Gamma shape = {alpha_visp_raw:.2f}, shot-noise-debiased shape = {alpha_visp_debiased:.2f}")

with open(os.path.join(DATA_DIR, "real_steinmetz_visp_contrast.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(steinmetz_contrast_rows[0].keys()))
    w.writeheader()
    w.writerows(steinmetz_contrast_rows)

np.savez(os.path.join(DATA_DIR, "real_steinmetz_visp_distributions.npz"), u_norm=u_visp_pool, shot_cv2=shot_cv2_pool)
summary_stats["steinmetz_gamma_alpha_raw"] = alpha_visp_raw
summary_stats["steinmetz_gamma_alpha"] = alpha_visp_debiased
summary_stats["steinmetz_n_trials_pooled"] = int(len(u_visp_pool))

# ==============================================================================
# PART 3: ALLEMAN ET AL. (2024) MACAQUE 2-ITEM RETRO-CUE WORKING MEMORY SWAPS
# ==============================================================================
print("\n[3/3] Analyzing Alleman et al. (2024) Macaque 2-Item Retro-Cue WM Swap Trials (1,971 trials)...")

class PandasArrayExtractor(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pandas"):
            class PObj:
                def __new__(cls, *a, **k):
                    inst = super().__new__(cls); inst.state = None; return inst
                def __setstate__(self, st): self.state = st
            return PObj
        return super().find_class(module, name)

all_delta_lo = []
all_p_swap_rel = []

for s_idx in range(5):
    with open(os.path.join(REAL_DIR, f"alleman_postcue_{s_idx}.pkl"), "rb") as f:
        d = PandasArrayExtractor(f).load()
    spks = d["spks"]  # (N_trials, N_neurons, 27)
    uc = d["uc"]; lc = d["lc"]; ps = d["ps"]
    is_upper = np.asarray(d["cues"].state["_mgr"].state[1][0]).ravel().astype(bool)

    targ_c = np.where(is_upper, uc, lc)
    dist_c = np.where(is_upper, lc, uc)

    # Keep trials where target and distractor colors are separated by >= 45 deg and non-pure-guess (P_corr + P_swap > 0.4)
    ang_sep = np.abs(np.angle(np.exp(1j * (targ_c - dist_c))))
    valid_m = (ang_sep >= (np.pi / 4.0)) & ((ps[:, 0] + ps[:, 1]) > 0.40)

    # Final 12 post-cue delay bins; standardize strictly inside each training fold to prevent leakage!
    X_raw = np.mean(spks[:, :, -12:], axis=2)
    v_idx = np.where(valid_m)[0]
    folds = np.array_split(rng.permutation(v_idx), 5)

    for fi in range(5):
        te_i = folds[fi]
        tr_i = np.concatenate([folds[fj] for fj in range(5) if fj != fi])
        tr_corr = tr_i[ps[tr_i, 0] > 0.70]
        mu_f = np.mean(X_raw[tr_corr], axis=0)
        sd_f = np.std(X_raw[tr_corr], axis=0) + 1e-4
        X_tr_std = (X_raw[tr_corr] - mu_f) / sd_f
        X_te_std = (X_raw[te_i] - mu_f) / sd_f

        mu_x = np.mean(X_tr_std, axis=0)
        _, _, Vt = np.linalg.svd(X_tr_std - mu_x, full_matrices=False)
        k_pc = min(20, Vt.shape[0] - 2)
        Z_tr = (X_tr_std - mu_x) @ Vt[:k_pc].T
        Z_te = (X_te_std - mu_x) @ Vt[:k_pc].T

        U_tr = np.column_stack([np.cos(targ_c[tr_corr]), np.sin(targ_c[tr_corr])])
        B_enc = np.linalg.solve(U_tr.T @ U_tr + 1.0 * np.eye(2), U_tr.T @ Z_tr)
        res = Z_tr - U_tr @ B_enc
        S_emp = (res.T @ res) / len(tr_corr)
        shrink = 0.25
        Sigma = (1.0 - shrink) * S_emp + shrink * (np.trace(S_emp) / k_pc) * np.eye(k_pc)
        Sigma_inv = np.linalg.inv(Sigma)

        mu_targ = np.column_stack([np.cos(targ_c[te_i]), np.sin(targ_c[te_i])]) @ B_enc
        mu_dist = np.column_stack([np.cos(dist_c[te_i]), np.sin(dist_c[te_i])]) @ B_enc
        diff_mu = mu_dist - mu_targ
        mid_mu = 0.5 * (mu_dist + mu_targ)
        delta_te = np.sum((diff_mu @ Sigma_inv) * (Z_te - mid_mu), axis=1)
        p_swap_cond = ps[te_i, 1] / (ps[te_i, 0] + ps[te_i, 1])

        all_delta_lo.append(delta_te)
        all_p_swap_rel.append(p_swap_cond)

delta_pool = np.concatenate(all_delta_lo)
pswap_pool = np.concatenate(all_p_swap_rel)

# Fit logistic regression P_swap = logistic(beta_0 + beta_1 * delta_pool) via IRLS / Newton-Raphson!
b0, b1 = np.log(np.mean(pswap_pool) / (1.0 - np.mean(pswap_pool))), 0.0
for _ in range(30):
    eta = np.clip(b0 + b1 * delta_pool, -15, 15)
    p_hat = 1.0 / (1.0 + np.exp(-eta))
    w_irls = np.maximum(p_hat * (1.0 - p_hat), 1e-6)
    g0 = np.sum(pswap_pool - p_hat)
    g1 = np.sum((pswap_pool - p_hat) * delta_pool)
    H00 = np.sum(w_irls); H01 = np.sum(w_irls * delta_pool); H11 = np.sum(w_irls * (delta_pool**2))
    step = np.linalg.solve(np.array([[H00, H01], [H01, H11]]), np.array([g0, g1]))
    b0 += step[0]; b1 += step[1]

cov_b = np.linalg.inv(np.array([[H00, H01], [H01, H11]]))
se_b1 = float(np.sqrt(cov_b[1, 1]))
z_b1 = float(b1 / se_b1)

print(f"  Held-out Macaque Swap Trials (N={len(delta_pool)} valid separated trials across 5 sessions):")
print(f"  Calibrated neural log-odds slope beta_1 = {b1:.3f} +- {se_b1:.3f} (z = {z_b1:.2f}), intercept beta_0 = {b0:.3f}")

# Bin into 6 quantiles of delta_pool for plotting
q_edges = np.quantile(delta_pool, np.linspace(0.0, 1.0, 7))
alleman_rows = []
for qi in range(6):
    if qi < 5:
        mq = (delta_pool >= q_edges[qi]) & (delta_pool < q_edges[qi+1])
    else:
        mq = (delta_pool >= q_edges[qi]) & (delta_pool <= q_edges[qi+1])
    dm = float(np.mean(delta_pool[mq]))
    pm = float(np.mean(pswap_pool[mq]))
    pse = float(np.std(pswap_pool[mq]) / np.sqrt(np.sum(mq)))
    alleman_rows.append({
        "bin": qi + 1,
        "n_trials": int(np.sum(mq)),
        "delta_whitened_nats": dm,
        "emp_p_swap": pm,
        "emp_p_swap_se": pse,
        "fitted_pred": float(1.0 / (1.0 + np.exp(-(b0 + b1 * dm)))),
        "cayley_slope1_pred": float(1.0 / (1.0 + np.exp(-(b0 + 1.0 * dm)))),
        "sinkhorn_slope05_pred": float(1.0 / (1.0 + np.exp(-(b0 + 0.5 * dm)))),
    })
    print(f"  Bin {qi+1} (delta={dm:+.2f}, n={np.sum(mq)}): emp P_swap = {pm:.3f} +- {pse:.3f}")

with open(os.path.join(DATA_DIR, "real_alleman_macaque_swaps.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(alleman_rows[0].keys()))
    w.writeheader()
    w.writerows(alleman_rows)

summary_stats["alleman_n_trials"] = int(len(delta_pool))
summary_stats["alleman_whitened_beta0"] = float(b0)
summary_stats["alleman_whitened_beta1"] = float(b1)
summary_stats["alleman_whitened_se"] = se_b1
summary_stats["alleman_whitened_z"] = z_b1

with open(os.path.join(DATA_DIR, "real_neural_validation_summary.json"), "w") as f:
    json.dump(summary_stats, f, indent=2)

print("\nAll 3 real neural datasets analyzed and saved to:", DATA_DIR)
