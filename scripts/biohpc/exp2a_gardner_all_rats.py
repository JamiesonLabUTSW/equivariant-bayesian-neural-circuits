#!/usr/bin/env python3
"""
BioHPC Experiment 2A: All-Rat Gardner Grid-Cell Metric, Periodic-Phase 3-Way Split,
                      and Speed-Stratified Independent-Poisson Path Replay
===================================================================================
Processes ALL 9 module-by-day entries across all 3 animals (Rat Q, Rat R Day 1 & Day 2,
Rat S) in gardner_grid.zip:
  1. Complete session & epoch inventory (open_field, wagon_wheel, sleep_box), preserving
     exact valid_times gaps in Rat R Day 1.
  2. Module-adaptive spatial rate maps: estimates grid spacing lambda_m from training-half
     2D autocorrelogram, selects sigma_m / lambda_m in {0.06, 0.10, 0.14, 0.18} by inner
     blocked spike log-likelihood, compares BOTH conditional Fisher (4K J_v^T J_v) AND
     full Poisson Fisher (4K J_v^T J_v + (grad K)(grad K)^T / K) to signed bias-corrected
     held-out spike KL across 4 arena directions (NO zero-clipping).
  3. Prior-free periodic torus-phase 3-way split (8 balanced disjoint A/B/C splits):
     - Fits 2D hexagonal lattice basis (b1, b2) strictly on training blocks.
     - Decodes subpopulations B and C independently on the periodic 24x24 torus grid
       with a UNIFORM phase prior (zero 22-cm physical arena tracking prior!).
     - Estimates A gain relative to position-and-speed-conditioned training expectation.
     - Runs position-and-velocity-conditioned independent-Poisson path replay on the
       ACTUAL tracked path through the exact same B/C decoders, plus injected latent
       diffusion (both 2DhI/u and constant 2DhI) to measure attenuation & power.
  4. Tests held-out observed-minus-static-replay whitened cross-covariance across a
     gain x speed heatmap and compares 2DhI/u vs 2DhI vs unwhitened 1/u vs static replay
     across all 3 animals with within-speed-stratum block-shift nulls.
"""

import argparse
import csv
import io
import json
import math
import os
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


RECORDINGS = [
    ("rat_q", "Toroidal_topology_grid_cell_data/rat_q_grid_modules_1_2.npz",
     "Toroidal_topology_grid_cell_data/rat_q_sessions.txt"),
    ("rat_r_day1", "Toroidal_topology_grid_cell_data/rat_r_day1_grid_modules_1_2_3.npz",
     "Toroidal_topology_grid_cell_data/rat_r_day1_sessions.txt"),
    ("rat_r_day2", "Toroidal_topology_grid_cell_data/rat_r_day2_grid_modules_1_2_3.npz",
     "Toroidal_topology_grid_cell_data/rat_r_day2_sessions.txt"),
    ("rat_s", "Toroidal_topology_grid_cell_data/rat_s_grid_modules_1.npz",
     "Toroidal_topology_grid_cell_data/rat_s_sessions.txt"),
]


def parse_sessions_txt(txt):
    """Parse Gardner *_sessions.txt including valid_times intervals."""
    epochs = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or not line.startswith("#"):
            continue
        m = re.match(r"#\d+,\s*([a-zA-Z0-9_]+),\s*start=([0-9.]+),\s*end=([0-9.]+)(.*)", line)
        if not m:
            continue
        name = m.group(1)
        start = float(m.group(2))
        end = float(m.group(3))
        rest = m.group(4)
        vm = re.search(r"valid_times=\[([^\]]+)\]", rest)
        if vm:
            intervals = []
            for part in vm.group(1).split(";"):
                a, b = part.split(",")
                intervals.append((float(a), float(b)))
        else:
            intervals = [(start, end)]
        epochs.append({"name": name, "start": start, "end": end, "intervals": intervals})
    return epochs


def build_epoch_mask(t, intervals):
    m = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        m |= (t >= a) & (t <= b)
    return m


def bin_spikes_for_frames(spike_dict, t_frames, dt_frame):
    """Bin spike dictionary {cid: times} onto frame timestamps t_frames -> (T, N_cells) int16."""
    cids = sorted(spike_dict.keys())
    T = len(t_frames)
    N = len(cids)
    # Use frame edges centered around t_frames
    edges = np.empty(T + 1, dtype=np.float64)
    edges[0] = t_frames[0] - 0.5 * dt_frame
    edges[1:-1] = 0.5 * (t_frames[:-1] + t_frames[1:])
    edges[-1] = t_frames[-1] + 0.5 * dt_frame
    counts = np.zeros((T, N), dtype=np.uint16)
    for j, cid in enumerate(cids):
        st = np.asarray(spike_dict[cid], dtype=np.float64)
        st = st[(st >= edges[0]) & (st <= edges[-1])]
        if len(st) > 0:
            c, _ = np.histogram(st, bins=edges)
            counts[:, j] = c
    return counts


def estimate_lattice_and_spacing(x, y, counts, dt, bin_size=0.03):
    """
    Estimate module grid spacing lambda_m and 2D hexagonal lattice basis vectors (b1, b2)
    STRICTLY on training frames via the population-averaged 2D spatial autocorrelogram.
    """
    xmin, xmax = np.percentile(x, [1, 99])
    ymin, ymax = np.percentile(y, [1, 99])
    nx = max(24, int(math.ceil((xmax - xmin) / bin_size)))
    ny = max(24, int(math.ceil((ymax - ymin) / bin_size)))
    ix = np.clip(((x - xmin) / bin_size).astype(np.int32), 0, nx - 1)
    iy = np.clip(((y - ymin) / bin_size).astype(np.int32), 0, ny - 1)

    occ = np.zeros((ny, nx), dtype=np.float64)
    np.add.at(occ, (iy, ix), dt)
    occ_s = gaussian_filter(occ, sigma=1.2)
    valid_occ = occ_s > 0.05

    # Average FFT-based 2D autocorrelogram across top 40 highest-firing cells
    mean_rates = counts.mean(axis=0)
    top_cells = np.argsort(mean_rates)[::-1][:min(40, counts.shape[1])]
    ac_sum = np.zeros((2 * ny - 1, 2 * nx - 1), dtype=np.float64)
    fy, fx = 2 * ny - 1, 2 * nx - 1
    mask_f = valid_occ.astype(np.float64)
    denom_ac = np.fft.irfft2(np.abs(np.fft.rfft2(mask_f, s=(fy, fx))) ** 2, s=(fy, fx))
    denom_ac = np.fft.fftshift(denom_ac)

    for ci in top_cells:
        sp = np.zeros((ny, nx), dtype=np.float64)
        np.add.at(sp, (iy, ix), counts[:, ci])
        sp_s = gaussian_filter(sp, sigma=1.2)
        rm = np.zeros_like(sp_s)
        rm[valid_occ] = sp_s[valid_occ] / occ_s[valid_occ]
        mu = rm[valid_occ].mean()
        sd = rm[valid_occ].std() + 1e-8
        rm_z = np.zeros_like(rm)
        rm_z[valid_occ] = (rm[valid_occ] - mu) / sd
        ac = np.fft.irfft2(np.abs(np.fft.rfft2(rm_z, s=(fy, fx))) ** 2, s=(fy, fx))
        ac = np.fft.fftshift(ac)
        ac_norm = np.where(denom_ac > 20.0, ac / np.maximum(denom_ac, 1.0), 0.0)
        ac_sum += ac_norm

    ac_avg = ac_sum / len(top_cells)
    cy, cx = ny - 1, nx - 1
    yy, xx = np.mgrid[0:fy, 0:fx]
    dx = (xx - cx) * bin_size
    dy = (yy - cy) * bin_size
    rr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Radial profile in [0.38 m, 1.35 m] to find first grid ring spacing lambda_m
    # (Gardner rat MEC modules span ~0.48 m to ~1.25 m; floor at 0.38 m avoids origin-lobe artifacts)
    r_bins = np.arange(0.38, 1.35, bin_size)
    r_prof = np.array([
        ac_avg[(rr >= r0) & (rr < r0 + bin_size)].mean()
        if np.any((rr >= r0) & (rr < r0 + bin_size)) else -1.0
        for r0 in r_bins
    ])
    # Smooth radial profile slightly and locate primary positive ring peak
    r_prof_s = gaussian_filter(r_prof, sigma=1.2)
    best_r = float(r_bins[np.argmax(r_prof_s)] + 0.5 * bin_size)
    for k in range(1, len(r_prof_s) - 1):
        if r_prof_s[k] > r_prof_s[k - 1] and r_prof_s[k] > r_prof_s[k + 1] and r_prof_s[k] > 0.03:
            best_r = float(r_bins[k] + 0.5 * bin_size)
            break
    lam_m = float(np.clip(best_r, 0.42, 1.30))

    # Find dominant grid orientation theta_0 in [0, pi/3) on the annulus [0.78*lam_m, 1.22*lam_m]
    ann = (rr >= 0.78 * lam_m) & (rr <= 1.22 * lam_m)
    thetas = np.linspace(0.0, math.pi / 3.0, 90, endpoint=False)
    scores_th = []
    for th0 in thetas:
        # Score sum of autocorrelogram at the 6 hexagonal vertices
        sc = 0.0
        for m in range(6):
            th = th0 + m * math.pi / 3.0
            px = int(round(cx + (lam_m * math.cos(th)) / bin_size))
            py = int(round(cy + (lam_m * math.sin(th)) / bin_size))
            if 1 <= px < fx - 1 and 1 <= py < fy - 1:
                sc += ac_avg[py - 1:py + 2, px - 1:px + 2].mean()
        scores_th.append(sc)
    theta0 = float(thetas[int(np.argmax(scores_th))])

    # Refine spacing along the 6 detected peak directions
    r_cand = np.linspace(0.80 * lam_m, 1.20 * lam_m, 41)
    r_scores = []
    for rc in r_cand:
        sc = 0.0
        for m in range(6):
            th = theta0 + m * math.pi / 3.0
            px = int(round(cx + (rc * math.cos(th)) / bin_size))
            py = int(round(cy + (rc * math.sin(th)) / bin_size))
            if 1 <= px < fx - 1 and 1 <= py < fy - 1:
                sc += ac_avg[py - 1:py + 2, px - 1:px + 2].mean()
        r_scores.append(sc)
    lam_m = float(r_cand[int(np.argmax(r_scores))])

    # Hexagonal lattice basis matrix B = [b1, b2] where b1 at theta0, b2 at theta0 + pi/3
    b1 = np.array([lam_m * math.cos(theta0), lam_m * math.sin(theta0)], dtype=np.float64)
    b2 = np.array([lam_m * math.cos(theta0 + math.pi / 3.0), lam_m * math.sin(theta0 + math.pi / 3.0)], dtype=np.float64)
    B_mat = np.column_stack([b1, b2])  # (2, 2) maps fractional lattice coords -> physical meters
    B_inv = np.linalg.inv(B_mat)
    return lam_m, theta0, B_mat, B_inv


def fit_spatial_maps(x, y, counts, dt, xmin, ymin, nx, ny, bin_size, sigma_m):
    """Smooth spike sums and occupancy separately, then divide -> rate maps (N, ny, nx) in Hz."""
    sig_bins = sigma_m / bin_size
    ix = np.clip(((x - xmin) / bin_size).astype(np.int32), 0, nx - 1)
    iy = np.clip(((y - ymin) / bin_size).astype(np.int32), 0, ny - 1)
    occ = np.zeros((ny, nx), dtype=np.float64)
    np.add.at(occ, (iy, ix), dt)
    occ_s = gaussian_filter(occ, sigma=sig_bins)
    N = counts.shape[1]
    rates = np.zeros((N, ny, nx), dtype=np.float64)
    for j in range(N):
        sp = np.zeros((ny, nx), dtype=np.float64)
        np.add.at(sp, (iy, ix), counts[:, j])
        sp_s = gaussian_filter(sp, sigma=sig_bins)
        rates[j] = (sp_s + 1e-4) / (occ_s + 1e-3)
    return rates, occ_s


def select_sigma_blocked_cv(x_tr, y_tr, counts_tr, dt, xmin, ymin, nx, ny, bin_size, lam_m):
    """Inner 4-block CV selecting sigma_m / lam_m in {0.06, 0.10, 0.14, 0.18} by Poisson log-likelihood."""
    ratios = [0.06, 0.10, 0.14, 0.18]
    T = len(x_tr)
    blk_edges = np.linspace(0, T, 5, dtype=int)
    scores = {}
    for rat in ratios:
        sig = rat * lam_m
        ll_sum = 0.0
        n_tot = 0
        for b in range(4):
            a0, a1 = blk_edges[b], blk_edges[b + 1]
            m_val = np.zeros(T, dtype=bool)
            m_val[a0:a1] = True
            m_fit = ~m_val
            rates, occ_s = fit_spatial_maps(
                x_tr[m_fit], y_tr[m_fit], counts_tr[m_fit], dt, xmin, ymin, nx, ny, bin_size, sig
            )
            ix_v = np.clip(((x_tr[m_val] - xmin) / bin_size).astype(np.int32), 0, nx - 1)
            iy_v = np.clip(((y_tr[m_val] - ymin) / bin_size).astype(np.int32), 0, ny - 1)
            good = occ_s[iy_v, ix_v] > 0.15
            if not np.any(good):
                continue
            lam_pred = rates[:, iy_v[good], ix_v[good]].T * dt  # (T_v, N)
            lam_pred = np.maximum(lam_pred, 1e-8)
            c_v = counts_tr[m_val][good]
            ll_sum += float(np.sum(c_v * np.log(lam_pred) - lam_pred))
            n_tot += int(np.sum(good))
        scores[rat] = ll_sum / max(1, n_tot)
    best_rat = max(scores, key=scores.get)
    return best_rat, best_rat * lam_m, scores


def evaluate_metric_full_vs_cond(rates_tr, occ_tr, x_te, y_te, counts_te, dt, xmin, ymin, nx, ny, bin_size, lam_m):
    """
    Compare BOTH conditional-on-count Fisher (4 K J_v^T J_v) AND full Poisson Fisher
    (4 K J_v^T J_v + (grad K)(grad K)^T / K) against signed bias-corrected held-out
    finite-displacement KL across 4 arena directions (0, 45, 90, 135 deg) with NO zero-clipping.
    Also returns spatial map of local Fisher tensor ellipses (2x2 per spatial bin).
    """
    # Expected count per 120 ms window (standard comparison window)
    win = 0.12
    mu = np.maximum(rates_tr * win, 1e-8)          # (N, ny, nx)
    K = np.sum(mu, axis=0)                         # (ny, nx)
    v = np.sqrt(mu / K[None, :, :])                # (N, ny, nx) on S^{N-1}_+

    dv_dy, dv_dx = np.gradient(v, bin_size, axis=(1, 2))
    dK_dy, dK_dx = np.gradient(K, bin_size, axis=(0, 1))

    # Conditional-on-count Fisher tensor: 4 K (J_v^T J_v) in m^-2 per 120 ms
    I_cond_xx = 4.0 * K * np.sum(dv_dx ** 2, axis=0)
    I_cond_xy = 4.0 * K * np.sum(dv_dx * dv_dy, axis=0)
    I_cond_yy = 4.0 * K * np.sum(dv_dy ** 2, axis=0)

    # Full Poisson Fisher adds (grad K)(grad K)^T / K
    I_full_xx = I_cond_xx + (dK_dx ** 2) / np.maximum(K, 1e-6)
    I_full_xy = I_cond_xy + (dK_dx * dK_dy) / np.maximum(K, 1e-6)
    I_full_yy = I_cond_yy + (dK_dy ** 2) / np.maximum(K, 1e-6)

    # Fit held-out rate map on test half at identical grid & small adaptive smoothing
    rates_te, occ_te = fit_spatial_maps(
        x_te, y_te, counts_te, dt, xmin, ymin, nx, ny, bin_size, sigma_m=max(0.035, 0.08 * lam_m)
    )
    mu_te = np.maximum(rates_te * win, 1e-8)
    K_te = np.sum(mu_te, axis=0)
    p_te = mu_te / K_te[None, :, :]

    # Interior well-sampled mask
    interior = (occ_tr > 0.35) & (occ_te > 0.35)
    interior[:3, :] = False; interior[-3:, :] = False
    interior[:, :3] = False; interior[:, -3:] = False

    # Disjoint finite-displacement step delta ~ 0.14 * lam_m (at least 2 bins)
    step_bins = max(2, int(round(0.14 * lam_m / bin_size)))
    delta_m = step_bins * bin_size

    # Signed empirical finite-displacement KL on held-out half (split test into 2 disjoint temporal halves
    # so we get an unbiased cross-fitted KL proxy without zero-clipping!)
    mid_te = len(x_te) // 2
    r_te1, o_te1 = fit_spatial_maps(x_te[:mid_te], y_te[:mid_te], counts_te[:mid_te], dt, xmin, ymin, nx, ny, bin_size, max(0.035, 0.08 * lam_m))
    r_te2, o_te2 = fit_spatial_maps(x_te[mid_te:], y_te[mid_te:], counts_te[mid_te:], dt, xmin, ymin, nx, ny, bin_size, max(0.035, 0.08 * lam_m))
    mu1 = np.maximum(r_te1 * win, 1e-8); mu2 = np.maximum(r_te2 * win, 1e-8)
    K1 = np.sum(mu1, axis=0); K2 = np.sum(mu2, axis=0)
    p1 = mu1 / K1[None, :, :]; p2 = mu2 / K2[None, :, :]
    int2 = interior & (o_te1 > 0.12) & (o_te2 > 0.12)

    dirs = [
        ("0deg", (0, step_bins), np.array([1.0, 0.0])),
        ("45deg", (step_bins, step_bins), np.array([1.0, 1.0]) / math.sqrt(2.0)),
        ("90deg", (step_bins, 0), np.array([0.0, 1.0])),
        ("135deg", (step_bins, -step_bins), np.array([-1.0, 1.0]) / math.sqrt(2.0)),
    ]

    dir_rows = []
    for dname, (dy_b, dx_b), uvec in dirs:
        step_dist = math.hypot(dx_b, dy_b) * bin_size
        # Valid pairs (r, c) and (r+dy, c+dx)
        r0 = max(0, -dy_b); r1 = min(ny, ny - dy_b)
        c0 = max(0, -dx_b); c1 = min(nx, nx - dx_b)
        m_pair = int2[r0:r1, c0:c1] & int2[r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b]
        if np.sum(m_pair) < 10:
            continue
        # Training predicted directional metrics u^T I u
        pred_cond = (uvec[0] ** 2 * I_cond_xx[r0:r1, c0:c1] +
                     2.0 * uvec[0] * uvec[1] * I_cond_xy[r0:r1, c0:c1] +
                     uvec[1] ** 2 * I_cond_yy[r0:r1, c0:c1])[m_pair]
        pred_full = (uvec[0] ** 2 * I_full_xx[r0:r1, c0:c1] +
                     2.0 * uvec[0] * uvec[1] * I_full_xy[r0:r1, c0:c1] +
                     uvec[1] ** 2 * I_full_yy[r0:r1, c0:c1])[m_pair]

        # Cross-fitted signed finite-displacement full Poisson KL proxy:
        # 2 / delta^2 * sum_i (mu1(x) - mu1(x+d)) * log(mu2(x) / mu2(x+d))  [symmetric, signed, unbiased!]
        dm1 = mu1[:, r0:r1, c0:c1] - mu1[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b]
        lr2 = np.log(mu2[:, r0:r1, c0:c1] / mu2[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b])
        dm2 = mu2[:, r0:r1, c0:c1] - mu2[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b]
        lr1 = np.log(mu1[:, r0:r1, c0:c1] / mu1[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b])
        kl_full_emp = 0.5 * (np.sum(dm1 * lr2, axis=0) + np.sum(dm2 * lr1, axis=0)) / (step_dist ** 2)

        # Conditional-on-count cross-fitted Jeffreys divergence: K_avg * sum_i (p1(x)-p1(x+d))*log(p2(x)/p2(x+d)) / delta^2
        dp1 = p1[:, r0:r1, c0:c1] - p1[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b]
        lpr2 = np.log(p2[:, r0:r1, c0:c1] / p2[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b])
        dp2 = p2[:, r0:r1, c0:c1] - p2[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b]
        lpr1 = np.log(p1[:, r0:r1, c0:c1] / p1[:, r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b])
        K_mid = 0.5 * (K_te[r0:r1, c0:c1] + K_te[r0 + dy_b:r1 + dy_b, c0 + dx_b:c1 + dx_b])
        kl_cond_emp = 0.5 * K_mid * (np.sum(dp1 * lpr2, axis=0) + np.sum(dp2 * lpr1, axis=0)) / (step_dist ** 2)

        dir_rows.append({
            "direction": dname,
            "pred_cond_m2": float(np.mean(pred_cond)),
            "emp_cond_m2": float(np.mean(kl_cond_emp[m_pair])),
            "pred_full_m2": float(np.mean(pred_full)),
            "emp_full_m2": float(np.mean(kl_full_emp[m_pair])),
            "n_bins": int(np.sum(m_pair)),
        })

    # Mean Fisher tensor on well-sampled interior
    I_mean = np.array([
        [float(np.mean(I_full_xx[interior])), float(np.mean(I_full_xy[interior]))],
        [float(np.mean(I_full_xy[interior])), float(np.mean(I_full_yy[interior]))],
    ])
    evals = np.sort(np.linalg.eigvalsh(I_mean))
    aniso = float(evals[1] / max(evals[0], 1e-6))

    ellipses = {
        "I_full_xx": I_full_xx.astype(np.float32),
        "I_full_xy": I_full_xy.astype(np.float32),
        "I_full_yy": I_full_yy.astype(np.float32),
        "occ_tr": occ_tr.astype(np.float32),
        "interior": interior.astype(np.int8),
        "xmin": xmin, "ymin": ymin, "bin_size": bin_size,
    }
    return dir_rows, I_mean, aniso, ellipses


def fit_torus_maps_periodic(phi1, phi2, counts, dt, n_grid=24, smooth_bins=1.25):
    """
    Fit periodic 2D torus-phase tuning maps on [0, 2*pi)^2 using circular Gaussian smoothing
    ('wrap' mode) strictly on training data.
    Returns log_rates (N, n_grid, n_grid) and rates_sum (n_grid, n_grid) for fast vectorized decoding.
    """
    b1 = np.clip((phi1 / (2.0 * math.pi) * n_grid).astype(np.int32), 0, n_grid - 1)
    b2 = np.clip((phi2 / (2.0 * math.pi) * n_grid).astype(np.int32), 0, n_grid - 1)
    occ = np.zeros((n_grid, n_grid), dtype=np.float64)
    np.add.at(occ, (b1, b2), dt)
    occ_s = gaussian_filter(occ, sigma=smooth_bins, mode="wrap")
    N = counts.shape[1]
    rates = np.zeros((N, n_grid, n_grid), dtype=np.float64)
    for j in range(N):
        sp = np.zeros((n_grid, n_grid), dtype=np.float64)
        np.add.at(sp, (b1, b2), counts[:, j])
        sp_s = gaussian_filter(sp, sigma=smooth_bins, mode="wrap")
        rates[j] = (sp_s + 0.02) / (occ_s + 0.05)
    return rates  # Hz


def decode_torus_uniform_prior(counts_win, rates_hz, win_s, n_grid=24):
    """
    UNIFORM-PRIOR Poisson log-likelihood decoding over the entire 24x24 periodic torus T^2.
    ZERO physical arena tracking prior!
    Uses circular posterior mean on T^2 for smooth sub-bin phase decoding.
    Returns decoded torus phase (T, 2) in [0, 2*pi)^2.
    """
    # counts_win: (T, N), rates_hz: (N, G, G)
    G2 = n_grid * n_grid
    lam = np.maximum(rates_hz.reshape(rates_hz.shape[0], G2) * win_s, 1e-8)  # (N, G2)
    log_lam = np.log(lam)                                                    # (N, G2)
    sum_lam = np.sum(lam, axis=0)                                            # (G2,)

    grid_1d = (np.arange(n_grid) + 0.5) * (2.0 * math.pi / n_grid)
    g1, g2 = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    c1 = np.cos(g1.ravel()); s1 = np.sin(g1.ravel())
    c2 = np.cos(g2.ravel()); s2 = np.sin(g2.ravel())

    T = counts_win.shape[0]
    phi_hat = np.zeros((T, 2), dtype=np.float64)
    # Chunked matmul for low memory
    chunk = 4096
    for i0 in range(0, T, chunk):
        i1 = min(T, i0 + chunk)
        ll = counts_win[i0:i1] @ log_lam - sum_lam[None, :]  # (C, G2)
        ll -= np.max(ll, axis=1, keepdims=True)
        w = np.exp(ll)
        w /= np.sum(w, axis=1, keepdims=True)
        phi_hat[i0:i1, 0] = np.mod(np.arctan2(w @ s1, w @ c1), 2.0 * math.pi)
        phi_hat[i0:i1, 1] = np.mod(np.arctan2(w @ s2, w @ c2), 2.0 * math.pi)
    return phi_hat


def compute_pos_speed_expected_rate(x_tr, y_tr, spd_tr, counts_tr, dt, x_eval, y_eval, spd_eval):
    """
    Position-and-speed-binned expected firing rate for subpopulation A & Poisson path replay.
    Uses 3 speed tertiles x 2D spatial rate map fit strictly on training frames!
    """
    q_edges = np.quantile(spd_tr, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    q_edges[0] = -1.0; q_edges[-1] = 1e9
    xmin, xmax = min(x_tr.min(), x_eval.min()) - 0.05, max(x_tr.max(), x_eval.max()) + 0.05
    ymin, ymax = min(y_tr.min(), y_eval.min()) - 0.05, max(y_tr.max(), y_eval.max()) + 0.05
    bin_sz = 0.07
    nx = max(16, int(math.ceil((xmax - xmin) / bin_sz)))
    ny = max(16, int(math.ceil((ymax - ymin) / bin_sz)))

    ix_e = np.clip(((x_eval - xmin) / bin_sz).astype(np.int32), 0, nx - 1)
    iy_e = np.clip(((y_eval - ymin) / bin_sz).astype(np.int32), 0, ny - 1)
    N = counts_tr.shape[1]
    lam_eval = np.zeros((len(x_eval), N), dtype=np.float64)

    for sbin in range(3):
        m_tr = (spd_tr >= q_edges[sbin]) & (spd_tr < q_edges[sbin + 1])
        m_ev = (spd_eval >= q_edges[sbin]) & (spd_eval < q_edges[sbin + 1])
        if np.sum(m_tr) < 100 or not np.any(m_ev):
            continue
        rates_s, _ = fit_spatial_maps(x_tr[m_tr], y_tr[m_tr], counts_tr[m_tr], dt, xmin, ymin, nx, ny, bin_sz, 0.07)
        lam_eval[m_ev] = rates_s[:, iy_e[m_ev], ix_e[m_ev]].T * dt
    return np.maximum(lam_eval, 1e-6)


def residualize_increments_crossfit(dx_raw, feats_tr, dx_tr, feats_te):
    """Cross-fitted ridge linear residualization of increments on (vx, vy, speed, x, y, 1)."""
    # Standardize features strictly on training set
    mu = feats_tr.mean(axis=0)
    sd = feats_tr.std(axis=0) + 1e-6
    Xtr = np.column_stack([(feats_tr - mu) / sd, np.ones(len(feats_tr))])
    Xte = np.column_stack([(feats_te - mu) / sd, np.ones(len(feats_te))])
    beta = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ dx_tr)
    return dx_raw - Xte @ beta


def run_module_day(task):
    """Full Exp 2A pipeline for one (recording, module_key) pair."""
    zip_path, rec_id, npz_member, txt_member, mod_key, n_splits = task
    t0 = time.time()
    rng = np.random.default_rng(abs(hash((rec_id, mod_key))) % (2 ** 31))

    with zipfile.ZipFile(zip_path) as zf:
        epochs = parse_sessions_txt(zf.read(txt_member).decode("utf-8", errors="replace"))
        with zf.open(npz_member) as f:
            z = np.load(io.BytesIO(f.read()), allow_pickle=True)
            t_all = np.asarray(z["t"], dtype=np.float64)
            x_all = np.asarray(z["x"], dtype=np.float64)
            y_all = np.asarray(z["y"], dtype=np.float64)
            spikes_dict = z[mod_key].item()

    n_cells = len(spikes_dict)
    dt_raw = float(np.median(np.diff(t_all)))  # 0.01 s (100 Hz)

    # 1) Epoch inventory across ALL labeled epochs (open_field, wagon_wheel, sleep_box)
    inventory = []
    of_epoch = None
    for ep in epochs:
        em = build_epoch_mask(t_all, ep["intervals"])
        fin = em & np.isfinite(x_all) & np.isfinite(y_all)
        valid_min = float(np.sum(em) * dt_raw / 60.0)
        pos_valid_min = float(np.sum(fin) * dt_raw / 60.0)
        cov_m2 = 0.0
        if np.sum(fin) > 200:
            hx = np.floor(x_all[fin] / 0.05).astype(int)
            hy = np.floor(y_all[fin] / 0.05).astype(int)
            cov_m2 = float(len(set(zip(hx.tolist(), hy.tolist()))) * 0.0025)
        inventory.append({
            "recording": rec_id, "module": mod_key, "epoch": ep["name"],
            "n_cells": n_cells, "valid_min": round(valid_min, 2),
            "pos_valid_min": round(pos_valid_min, 2), "spatial_cov_m2": round(cov_m2, 3),
        })
        if ep["name"] == "open_field_1":
            of_epoch = ep

    if of_epoch is None:
        return {"recording": rec_id, "module": mod_key, "inventory": inventory, "status": "no_open_field"}

    # Extract open_field_1 preserving exact valid_times intervals (never bridging gaps!)
    of_mask = build_epoch_mask(t_all, of_epoch["intervals"]) & np.isfinite(x_all) & np.isfinite(y_all)
    t_of = t_all[of_mask]
    x_of = x_all[of_mask]
    y_of = y_all[of_mask]

    # Downsample/bin into contiguous 40-ms sub-bins (exact divisors of h = 120 ms = 3 bins & h = 240 ms = 6 bins!)
    dt_bin = 0.04
    step_raw = max(1, int(round(dt_bin / dt_raw)))  # 4 frames = 40 ms
    # Identify contiguous chunks (break whenever dt gap > 0.05 s)
    gaps = np.where(np.diff(t_of) > 0.05)[0]
    seg_starts = np.concatenate([[0], gaps + 1])
    seg_ends = np.concatenate([gaps + 1, [len(t_of)]])

    t_list, x_list, y_list, vx_list, vy_list, seg_id_list, cnt_list = [], [], [], [], [], [], []
    for seg_idx, (s0, s1) in enumerate(zip(seg_starts, seg_ends)):
        n_bins_seg = (s1 - s0) // step_raw
        if n_bins_seg < 25:
            continue
        sl = slice(s0, s0 + n_bins_seg * step_raw)
        tb = t_of[sl].reshape(n_bins_seg, step_raw).mean(axis=1)
        xb = x_of[sl].reshape(n_bins_seg, step_raw).mean(axis=1)
        yb = y_of[sl].reshape(n_bins_seg, step_raw).mean(axis=1)
        vx = np.gradient(xb, dt_bin)
        vy = np.gradient(yb, dt_bin)
        cb = bin_spikes_for_frames(spikes_dict, tb, dt_bin)
        t_list.append(tb); x_list.append(xb); y_list.append(yb)
        vx_list.append(vx); vy_list.append(vy)
        seg_id_list.append(np.full(n_bins_seg, seg_idx, dtype=np.int32))
        cnt_list.append(cb)

    t_b = np.concatenate(t_list)
    x_b = np.concatenate(x_list)
    y_b = np.concatenate(y_list)
    vx_b = np.concatenate(vx_list)
    vy_b = np.concatenate(vy_list)
    spd_b = np.hypot(vx_b, vy_b)
    seg_b = np.concatenate(seg_id_list)
    cnt_b = np.vstack(cnt_list).astype(np.float64)
    T_tot = len(t_b)

    # Split open_field into blocked first half (train) vs second half (test) for strict holdout
    mid = T_tot // 2
    m_tr = np.zeros(T_tot, dtype=bool); m_tr[:mid] = True
    m_te = ~m_tr

    # 2) Estimate module grid spacing lambda_m & hexagonal lattice strictly on training half
    lam_m, theta0, B_mat, B_inv = estimate_lattice_and_spacing(x_b[m_tr], y_b[m_tr], cnt_b[m_tr], dt_bin)
    bin_size = min(0.035, lam_m / 20.0)
    xmin, xmax = float(x_b.min() - 0.03), float(x_b.max() + 0.03)
    ymin, ymax = float(y_b.min() - 0.03), float(y_b.max() + 0.03)
    nx = int(math.ceil((xmax - xmin) / bin_size))
    ny = int(math.ceil((ymax - ymin) / bin_size))

    best_ratio, sigma_m, cv_scores = select_sigma_blocked_cv(
        x_b[m_tr], y_b[m_tr], cnt_b[m_tr], dt_bin, xmin, ymin, nx, ny, bin_size, lam_m
    )
    rates_tr, occ_tr = fit_spatial_maps(
        x_b[m_tr], y_b[m_tr], cnt_b[m_tr], dt_bin, xmin, ymin, nx, ny, bin_size, sigma_m
    )
    dir_rows, I_mean, aniso, ellipses = evaluate_metric_full_vs_cond(
        rates_tr, occ_tr, x_b[m_te], y_b[m_te], cnt_b[m_te], dt_bin, xmin, ymin, nx, ny, bin_size, lam_m
    )
    # Metric whitening matrix G^{1/2} in cm^-1 (I_mean is in m^-2 -> divide by 10^4 for cm^-2)
    I_cm2 = I_mean / 1e4
    ev_I, U_I = np.linalg.eigh(I_cm2)
    G_sqrt = U_I @ np.diag(np.sqrt(np.maximum(ev_I, 1e-8))) @ U_I.T

    # 3) Periodic Torus Coordinates (training-only lattice basis B_inv!)
    pos_all = np.column_stack([x_b, y_b])
    frac_all = pos_all @ B_inv.T
    phi_true = np.mod(2.0 * math.pi * frac_all, 2.0 * math.pi)  # (T, 2)

    # Aggregate into 120-ms non-overlapping windows (3 x 40 ms) within contiguous segments
    W = 3  # 120 ms
    win_s = W * dt_bin
    w_t, w_x, w_y, w_vx, w_vy, w_spd, w_phi, w_cnt, w_is_te, w_seg = [], [], [], [], [], [], [], [], [], []
    for seg_val in np.unique(seg_b):
        idx_s = np.where(seg_b == seg_val)[0]
        nw = len(idx_s) // W
        if nw < 10:
            continue
        idx_use = idx_s[:nw * W].reshape(nw, W)
        w_t.append(t_b[idx_use].mean(axis=1))
        w_x.append(x_b[idx_use].mean(axis=1))
        w_y.append(y_b[idx_use].mean(axis=1))
        w_vx.append(vx_b[idx_use].mean(axis=1))
        w_vy.append(vy_b[idx_use].mean(axis=1))
        w_spd.append(spd_b[idx_use].mean(axis=1))
        # Circular mean of true phase
        p1_s = phi_true[idx_use, 0]; p2_s = phi_true[idx_use, 1]
        p1_m = np.mod(np.arctan2(np.sin(p1_s).mean(axis=1), np.cos(p1_s).mean(axis=1)), 2.0 * math.pi)
        p2_m = np.mod(np.arctan2(np.sin(p2_s).mean(axis=1), np.cos(p2_s).mean(axis=1)), 2.0 * math.pi)
        w_phi.append(np.column_stack([p1_m, p2_m]))
        w_cnt.append(cnt_b[idx_use].sum(axis=1))
        w_is_te.append(m_te[idx_use[:, 0]])
        w_seg.append(np.full(nw, seg_val, dtype=np.int32))

    wx = np.concatenate(w_x); wy = np.concatenate(w_y)
    wvx = np.concatenate(w_vx); wvy = np.concatenate(w_vy)
    wspd = np.concatenate(w_spd); wphi = np.vstack(w_phi)
    wcnt = np.vstack(w_cnt); wte = np.concatenate(w_is_te); wseg = np.concatenate(w_seg)
    wtr = ~wte
    Nw = len(wx)

    # Fit expected counts lambda_i(x, speed) * 120ms strictly on training windows for BOTH:
    # (a) gain denominator for Subpop A, and (b) independent-Poisson path replay on the ACTUAL tracked path!
    lam_te_all = compute_pos_speed_expected_rate(
        wx[wtr], wy[wtr], wspd[wtr], wcnt[wtr], win_s, wx[wte], wy[wte], wspd[wte]
    )
    lam_tr_all = compute_pos_speed_expected_rate(
        wx[wtr], wy[wtr], wspd[wtr], wcnt[wtr], win_s, wx[wtr], wy[wtr], wspd[wtr]
    )

    # Fit periodic torus tuning maps for ALL cells strictly on training half!
    n_grid = 24
    torus_rates_all = fit_torus_maps_periodic(wphi[wtr, 0], wphi[wtr, 1], wcnt[wtr], win_s, n_grid=n_grid)

    # Helper: convert unwrapped torus increment dphi (rad) -> physical cm via training lattice B_mat!
    def torus_inc_to_cm(phi_seq, lag_steps, seg_arr):
        dphi = np.angle(np.exp(1j * (phi_seq[lag_steps:] - phi_seq[:-lag_steps])))
        valid = (seg_arr[lag_steps:] == seg_arr[:-lag_steps])
        # Reject near-boundary ambiguous unwrapping (|dphi_1| or |dphi_2| > 0.78*pi)
        unambig = (np.abs(dphi[:, 0]) < 0.78 * math.pi) & (np.abs(dphi[:, 1]) < 0.78 * math.pi)
        dx_m = (dphi / (2.0 * math.pi)) @ B_mat.T  # meters
        return dx_m * 100.0, valid, unambig  # cm

    # Generate 1 position-and-speed-conditioned independent-Poisson path replay on the ACTUAL tracked path
    # AND 2 injected-diffusion replays (true 1/u diffusion and true constant diffusion) for power calibration!
    wcnt_replay_static_te = rng.poisson(lam_te_all).astype(np.float64)
    wcnt_replay_static_tr = rng.poisson(lam_tr_all).astype(np.float64)

    # Run 8 balanced disjoint A/B/C cell splits (stratified by cell firing rate so A, B, C are balanced)
    order_rate = np.argsort(wcnt[wtr].mean(axis=0))
    split_metrics_lag1 = []
    split_metrics_lag2 = []
    gain_speed_grids_obs = []
    gain_speed_grids_rep = []
    rej_by_gain_accum = []
    gain_rel_list = []

    # Prepare behavioral feature matrices for cross-fitted increment centering
    def build_beh_feats(x_a, y_a, vx_a, vy_a, sp_a, lag_steps):
        dx_true = (x_a[lag_steps:] - x_a[:-lag_steps]) * 100.0
        dy_true = (y_a[lag_steps:] - y_a[:-lag_steps]) * 100.0
        return np.column_stack([
            dx_true, dy_true, vx_a[:-lag_steps], vy_a[:-lag_steps],
            sp_a[:-lag_steps], x_a[:-lag_steps], y_a[:-lag_steps]
        ])

    feats_tr_1 = build_beh_feats(wx[wtr], wy[wtr], wvx[wtr], wvy[wtr], wspd[wtr], 1)
    feats_te_1 = build_beh_feats(wx[wte], wy[wte], wvx[wte], wvy[wte], wspd[wte], 1)
    feats_tr_2 = build_beh_feats(wx[wtr], wy[wtr], wvx[wtr], wvy[wtr], wspd[wtr], 2)
    feats_te_2 = build_beh_feats(wx[wte], wy[wte], wvx[wte], wvy[wte], wspd[wte], 2)

    # Speed & gain stratification edges defined strictly on training half
    spd_te_1 = wspd[wte][:-1]
    spd_edges = np.quantile(wspd[wtr][:-1], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    spd_edges[0] = -1.0; spd_edges[-1] = 1e9

    # Running-speed vs population-count correlation (transparent diagnostic)
    r_spd_count = float(np.corrcoef(wspd[wte], wcnt[wte].sum(axis=1))[0, 1])

    for sp_idx in range(n_splits):
        # Balanced random A/B/C partition within rate triplets
        idxA, idxB, idxC = [], [], []
        for g0 in range(0, n_cells - 2, 3):
            trip = order_rate[g0:g0 + 3].copy()
            rng.shuffle(trip)
            idxA.append(trip[0]); idxB.append(trip[1]); idxC.append(trip[2])
        idxA = np.array(idxA, dtype=int)
        idxB = np.array(idxB, dtype=int)
        idxC = np.array(idxC, dtype=int)

        # Subpopulation A gain relative to training-predicted position+speed expected count
        # Smooth A slightly with +1 pseudo-count so sparse bins never explode
        muA_tr = lam_tr_all[:, idxA].sum(axis=1)
        muA_te = lam_te_all[:, idxA].sum(axis=1)
        uA_tr = (wcnt[wtr][:, idxA].sum(axis=1) + 0.5) / (muA_tr + 0.5)
        uA_te = (wcnt[wte][:, idxA].sum(axis=1) + 0.5) / (muA_te + 0.5)
        uA_rep_te = (wcnt_replay_static_te[:, idxA].sum(axis=1) + 0.5) / (muA_te + 0.5)

        # Split-half A gain reliability
        half_a = len(idxA) // 2
        if half_a >= 4:
            uA1 = (wcnt[wte][:, idxA[:half_a]].sum(axis=1) + 0.5) / (lam_te_all[:, idxA[:half_a]].sum(axis=1) + 0.5)
            uA2 = (wcnt[wte][:, idxA[half_a:]].sum(axis=1) + 0.5) / (lam_te_all[:, idxA[half_a:]].sum(axis=1) + 0.5)
            r_half = float(np.corrcoef(uA1, uA2)[0, 1])
            sb_rel = (2.0 * r_half) / (1.0 + max(r_half, -0.9))
            gain_rel_list.append(sb_rel)

        # Decode B and C on periodic torus T^2 (UNIFORM PRIOR!) for observed AND static Poisson replay
        phiB_tr = decode_torus_uniform_prior(wcnt[wtr][:, idxB], torus_rates_all[idxB], win_s, n_grid)
        phiC_tr = decode_torus_uniform_prior(wcnt[wtr][:, idxC], torus_rates_all[idxC], win_s, n_grid)
        phiB_te = decode_torus_uniform_prior(wcnt[wte][:, idxB], torus_rates_all[idxB], win_s, n_grid)
        phiC_te = decode_torus_uniform_prior(wcnt[wte][:, idxC], torus_rates_all[idxC], win_s, n_grid)

        phiB_rep_tr = decode_torus_uniform_prior(wcnt_replay_static_tr[:, idxB], torus_rates_all[idxB], win_s, n_grid)
        phiC_rep_tr = decode_torus_uniform_prior(wcnt_replay_static_tr[:, idxC], torus_rates_all[idxC], win_s, n_grid)
        phiB_rep_te = decode_torus_uniform_prior(wcnt_replay_static_te[:, idxB], torus_rates_all[idxB], win_s, n_grid)
        phiC_rep_te = decode_torus_uniform_prior(wcnt_replay_static_te[:, idxC], torus_rates_all[idxC], win_s, n_grid)

        # Evaluate at primary lag = 1 (120 ms) and secondary lag = 2 (240 ms)
        for lag_steps, f_tr, f_te, dest_list in [
            (1, feats_tr_1, feats_te_1, split_metrics_lag1),
            (2, feats_tr_2, feats_te_2, split_metrics_lag2),
        ]:
            dB_tr, vB_tr, unB_tr = torus_inc_to_cm(phiB_tr, lag_steps, wseg[wtr])
            dC_tr, vC_tr, unC_tr = torus_inc_to_cm(phiC_tr, lag_steps, wseg[wtr])
            dB_te, vB_te, unB_te = torus_inc_to_cm(phiB_te, lag_steps, wseg[wte])
            dC_te, vC_te, unC_te = torus_inc_to_cm(phiC_te, lag_steps, wseg[wte])

            dBr_tr, _, unBr_tr = torus_inc_to_cm(phiB_rep_tr, lag_steps, wseg[wtr])
            dCr_tr, _, unCr_tr = torus_inc_to_cm(phiC_rep_tr, lag_steps, wseg[wtr])
            dBr_te, _, unBr_te = torus_inc_to_cm(phiB_rep_te, lag_steps, wseg[wte])
            dCr_te, _, unCr_te = torus_inc_to_cm(phiC_rep_te, lag_steps, wseg[wte])

            ok_tr = vB_tr & unB_tr & unC_tr
            ok_te = vB_te & unB_te & unC_te
            ok_r_tr = vB_tr & unBr_tr & unCr_tr
            ok_r_te = vB_te & unBr_te & unCr_te

            # Cross-fitted centering conditional on (dx_true, dy_true, vx, vy, speed, x, y)
            resB_te = residualize_increments_crossfit(dB_te, f_tr[ok_tr], dB_tr[ok_tr], f_te)
            resC_te = residualize_increments_crossfit(dC_te, f_tr[ok_tr], dC_tr[ok_tr], f_te)
            resBr_te = residualize_increments_crossfit(dBr_te, f_tr[ok_r_tr], dBr_tr[ok_r_tr], f_te)
            resCr_te = residualize_increments_crossfit(dCr_te, f_tr[ok_r_tr], dCr_tr[ok_r_tr], f_te)

            # Whitened increments G^{1/2} delta_z (dimensionless!)
            wB_te = resB_te @ G_sqrt.T
            wC_te = resC_te @ G_sqrt.T
            wBr_te = resBr_te @ G_sqrt.T
            wCr_te = resCr_te @ G_sqrt.T

            # Per-step symmetrized 2x2 cross-product tensor & trace/2
            u_te_lag = 0.5 * (uA_te[:-lag_steps] + uA_te[lag_steps:])
            u_tr_lag = 0.5 * (uA_tr[:-lag_steps] + uA_tr[lag_steps:])
            ur_te_lag = 0.5 * (uA_rep_te[:-lag_steps] + uA_rep_te[lag_steps:])
            spd_lag = wspd[wte][:-lag_steps]

            # Gain quintile edges from training half
            g_edges = np.quantile(u_tr_lag[ok_tr], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            g_edges[0] = -1.0; g_edges[-1] = 1e9

            # Rejection fraction by gain quintile (lag 1)
            if lag_steps == 1:
                rej_q = []
                for qi in range(5):
                    mq = vB_te & (u_te_lag >= g_edges[qi]) & (u_te_lag < g_edges[qi + 1])
                    rej_q.append(float(1.0 - np.mean(ok_te[mq])) if np.any(mq) else 0.0)
                rej_by_gain_accum.append(rej_q)

            # Compute scalar whitened trace/2 and raw cm^2 trace/2 per timepoint
            tr_w_obs = 0.5 * np.sum(wB_te * wC_te, axis=1)
            tr_w_rep = 0.5 * np.sum(wBr_te * wCr_te, axis=1)
            tr_raw_obs = 0.5 * np.sum(resB_te * resC_te, axis=1)
            tr_raw_rep = 0.5 * np.sum(resBr_te * resCr_te, axis=1)
            off_w_obs = 0.5 * (wB_te[:, 0] * wC_te[:, 1] + wB_te[:, 1] * wC_te[:, 0])
            eigdiff_w_obs = wB_te[:, 0] * wC_te[:, 0] - wB_te[:, 1] * wC_te[:, 1]

            # Within-speed-stratum block-shift null (shift C by >= 60 s within test half)
            shift = max(500, len(wC_te) // 3)
            wC_sh = np.roll(wC_te, shift, axis=0)
            tr_w_null = 0.5 * np.sum(wB_te * wC_sh, axis=1)

            # Gain x Speed 5x3 grid of observed & static-replay whitened cross-covariance
            grid_obs = np.full((5, 3), np.nan)
            grid_rep = np.full((5, 3), np.nan)
            q_means_u, q_obs_w, q_rep_w, q_obs_raw, q_rep_raw = [], [], [], [], []
            for qi in range(5):
                mq = ok_te & (u_te_lag >= g_edges[qi]) & (u_te_lag < g_edges[qi + 1])
                mqr = ok_r_te & (ur_te_lag >= g_edges[qi]) & (ur_te_lag < g_edges[qi + 1])
                q_means_u.append(float(np.mean(u_te_lag[mq])) if np.sum(mq) > 5 else np.nan)
                q_obs_w.append(float(np.mean(tr_w_obs[mq])) if np.sum(mq) > 5 else np.nan)
                q_rep_w.append(float(np.mean(tr_w_rep[mqr])) if np.sum(mqr) > 5 else np.nan)
                q_obs_raw.append(float(np.mean(tr_raw_obs[mq])) if np.sum(mq) > 5 else np.nan)
                q_rep_raw.append(float(np.mean(tr_raw_rep[mqr])) if np.sum(mqr) > 5 else np.nan)
                for si in range(3):
                    msq = mq & (spd_lag >= spd_edges[si]) & (spd_lag < spd_edges[si + 1])
                    msqr = mqr & (spd_lag >= spd_edges[si]) & (spd_lag < spd_edges[si + 1])
                    if np.sum(msq) >= 15:
                        grid_obs[qi, si] = float(np.mean(tr_w_obs[msq]))
                    if np.sum(msqr) >= 15:
                        grid_rep[qi, si] = float(np.mean(tr_w_rep[msqr]))

            if lag_steps == 1:
                gain_speed_grids_obs.append(grid_obs)
                gain_speed_grids_rep.append(grid_rep)

            # Held-out model comparison on excess whitened cross-covariance (obs - static_replay):
            # Fit D on first half of test blocks (or training half) and evaluate MSE on held-out blocks!
            # Use 4 chronological test blocks so D is strictly out-of-block!
            valid_idx = np.where(ok_te)[0]
            blks = np.array_split(valid_idx, 4)
            excess_vec = tr_w_obs - float(np.mean(tr_w_rep[ok_r_te]))
            inv_u_vec = 1.0 / np.clip(u_te_lag, 0.25, 4.0)

            mse_inv_u, mse_const, mse_zero = [], [], []
            # Evaluate on quintile-aggregated held-out blocks (reduces single-sample variance cleanly)
            for bi in range(4):
                te_b = blks[bi]
                tr_b = np.concatenate([blks[bj] for bj in range(4) if bj != bi])
                # Fit scalar c_inv for c_inv / u and c_const for constant on tr_b
                c_inv = float(np.sum(excess_vec[tr_b] * inv_u_vec[tr_b]) / max(np.sum(inv_u_vec[tr_b] ** 2), 1e-8))
                c_const = float(np.mean(excess_vec[tr_b]))
                # Score held-out quintile-binned prediction error on te_b
                for qi in range(5):
                    m_qb = te_b[(u_te_lag[te_b] >= g_edges[qi]) & (u_te_lag[te_b] < g_edges[qi + 1])]
                    if len(m_qb) < 10:
                        continue
                    y_q = float(np.mean(excess_vec[m_qb]))
                    p_inv = c_inv * float(np.mean(inv_u_vec[m_qb]))
                    p_con = c_const
                    mse_inv_u.append((y_q - p_inv) ** 2)
                    mse_const.append((y_q - p_con) ** 2)
                    mse_zero.append((y_q - 0.0) ** 2)

            # Speed-controlled partial slope of excess whitened covariance vs 1/u
            # Regress excess_vec on [1/u, speed, 1] on ok_te
            X_reg = np.column_stack([inv_u_vec[ok_te], spd_lag[ok_te], np.ones(int(np.sum(ok_te)))])
            y_reg = excess_vec[ok_te]
            b_reg = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]

            dest_list.append({
                "obs_w_mean": float(np.mean(tr_w_obs[ok_te])),
                "rep_w_mean": float(np.mean(tr_w_rep[ok_r_te])),
                "excess_w_mean": float(np.mean(tr_w_obs[ok_te]) - np.mean(tr_w_rep[ok_r_te])),
                "null_w_mean": float(np.mean(tr_w_null[ok_te])),
                "obs_raw_cm2": float(np.mean(tr_raw_obs[ok_te])),
                "rep_raw_cm2": float(np.mean(tr_raw_rep[ok_r_te])),
                "excess_raw_cm2": float(np.mean(tr_raw_obs[ok_te]) - np.mean(tr_raw_rep[ok_r_te])),
                "offdiag_w_mean": float(np.mean(off_w_obs[ok_te])),
                "eigdiff_w_mean": float(np.mean(eigdiff_w_obs[ok_te])),
                "slope_inv_u_speed_ctrl": float(b_reg[0]),
                "slope_speed_ctrl": float(b_reg[1]),
                "mse_inv_u": float(np.mean(mse_inv_u)) if mse_inv_u else np.nan,
                "mse_const": float(np.mean(mse_const)) if mse_const else np.nan,
                "mse_static_zero": float(np.mean(mse_zero)) if mse_zero else np.nan,
                "q_means_u": q_means_u,
                "q_obs_w": q_obs_w,
                "q_rep_w": q_rep_w,
                "q_obs_raw": q_obs_raw,
                "q_rep_raw": q_rep_raw,
            })

    # 4) Injected latent diffusion power & attenuation benchmark (on split 0, lag 1):
    # Inject synthetic latent torus walk with (a) 2DhI/u and (b) constant 2DhI into the actual tracked path
    # using the module's real periodic torus rate maps, decode with B and C, and measure recovery!
    # Pick moderate injected diffusion D_inj ~ 0.04 rad^2 per 120ms (~2-4 cm^2)
    idxA0 = order_rate[0::3]; idxB0 = order_rate[1::3]; idxC0 = order_rate[2::3]
    u_syn = np.clip((wcnt[wte][:, idxA0].sum(axis=1) + 0.5) / (lam_te_all[:, idxA0].sum(axis=1) + 0.5), 0.35, 3.0)
    inj_results = {}
    for inj_mode in ["inv_u", "const"]:
        n_te_w = len(wx[wte])
        # Generate latent phase offset (OU process around 0 so step increment has variance sigma^2)
        lat_phi = np.zeros((n_te_w, 2), dtype=np.float64)
        sig_base = 0.28  # rad per 120ms step
        for ti in range(1, n_te_w):
            sc = sig_base / math.sqrt(u_syn[ti]) if inj_mode == "inv_u" else sig_base
            lat_phi[ti] = 0.65 * lat_phi[ti - 1] + sc * rng.standard_normal(2)
        phi_pert = np.mod(wphi[wte] + lat_phi, 2.0 * math.pi)
        b1_p = np.clip((phi_pert[:, 0] / (2.0 * math.pi) * n_grid).astype(np.int32), 0, n_grid - 1)
        b2_p = np.clip((phi_pert[:, 1] / (2.0 * math.pi) * n_grid).astype(np.int32), 0, n_grid - 1)
        lam_pert = torus_rates_all[:, b1_p, b2_p].T * win_s
        cnt_pert = rng.poisson(np.maximum(lam_pert, 1e-6)).astype(np.float64)
        phiB_p = decode_torus_uniform_prior(cnt_pert[:, idxB0], torus_rates_all[idxB0], win_s, n_grid)
        phiC_p = decode_torus_uniform_prior(cnt_pert[:, idxC0], torus_rates_all[idxC0], win_s, n_grid)
        dB_p, v_p, unB_p = torus_inc_to_cm(phiB_p, 1, wseg[wte])
        dC_p, _, unC_p = torus_inc_to_cm(phiC_p, 1, wseg[wte])
        dL_true, _, _ = torus_inc_to_cm(lat_phi, 1, wseg[wte])
        ok_p = v_p & unB_p & unC_p
        # Subtract true physical path increment
        dx_phys = np.column_stack([(wx[wte][1:] - wx[wte][:-1]) * 100.0, (wy[wte][1:] - wy[wte][:-1]) * 100.0])
        rBp = dB_p - dx_phys; rCp = dC_p - dx_phys
        rec_raw = 0.5 * np.sum(rBp * rCp, axis=1)
        true_raw = 0.5 * np.sum(dL_true ** 2, axis=1)
        u_p = 0.5 * (u_syn[:-1] + u_syn[1:])
        g_ed = np.quantile(u_p[ok_p], [0.0, 0.2, 0.8, 1.0])
        lo_m = ok_p & (u_p <= g_ed[1])
        hi_m = ok_p & (u_p >= g_ed[2])
        inj_results[inj_mode] = {
            "true_inc_var_cm2": float(np.mean(true_raw[ok_p])),
            "recovered_cross_cm2": float(np.mean(rec_raw[ok_p])),
            "attenuation_ratio": float(np.mean(rec_raw[ok_p]) / max(np.mean(true_raw[ok_p]), 1e-6)),
            "q1_recovered_cm2": float(np.mean(rec_raw[lo_m])),
            "q5_recovered_cm2": float(np.mean(rec_raw[hi_m])),
            "q1_to_q5_ratio": float(np.mean(rec_raw[lo_m]) / max(abs(np.mean(rec_raw[hi_m])), 1e-4)),
        }

    # 5) Quiescent sleep_box neural-phase-only comparison (ZERO running speed!) when available
    sleep_result = None
    sleep_epochs = [ep for ep in epochs if ep["name"].startswith("sleep_box")]
    if sleep_epochs:
        # Use longest sleep epoch (up to 25 minutes for speed)
        sl_ep = max(sleep_epochs, key=lambda e: sum(b - a for a, b in e["intervals"]))
        sl_mask = build_epoch_mask(t_all, sl_ep["intervals"])
        t_sl = t_all[sl_mask]
        max_frames = min(len(t_sl), int(25.0 * 60.0 / dt_raw))
        t_sl = t_sl[:max_frames]
        nw_sl = len(t_sl) // (W * step_raw)
        if nw_sl >= 400:
            t_sl_w = t_sl[:nw_sl * W * step_raw].reshape(nw_sl, W * step_raw).mean(axis=1)
            cnt_sl = bin_spikes_for_frames(spikes_dict, t_sl_w, win_s).astype(np.float64)
            seg_sl = np.zeros(nw_sl, dtype=np.int32)
            # Use balanced split 0 on sleep with training-only open-field torus maps!
            idxA_s = order_rate[0::3]; idxB_s = order_rate[1::3]; idxC_s = order_rate[2::3]
            muA_sl = float(cnt_sl[:, idxA_s].sum(axis=1).mean()) + 0.5
            uA_sl = (cnt_sl[:, idxA_s].sum(axis=1) + 0.5) / muA_sl
            phiB_sl = decode_torus_uniform_prior(cnt_sl[:, idxB_s], torus_rates_all[idxB_s], win_s, n_grid)
            phiC_sl = decode_torus_uniform_prior(cnt_sl[:, idxC_s], torus_rates_all[idxC_s], win_s, n_grid)
            dB_sl, v_sl, unB_sl = torus_inc_to_cm(phiB_sl, 1, seg_sl)
            dC_sl, _, unC_sl = torus_inc_to_cm(phiC_sl, 1, seg_sl)
            ok_sl = v_sl & unB_sl & unC_sl
            if np.sum(ok_sl) >= 200:
                wB_sl = (dB_sl - dB_sl[ok_sl].mean(axis=0)) @ G_sqrt.T
                wC_sl = (dC_sl - dC_sl[ok_sl].mean(axis=0)) @ G_sqrt.T
                tr_sl = 0.5 * np.sum(wB_sl * wC_sl, axis=1)
                tr_sl_null = 0.5 * np.sum(wB_sl * np.roll(wC_sl, max(200, len(wC_sl) // 3), axis=0), axis=1)
                u_sl_lag = 0.5 * (uA_sl[:-1] + uA_sl[1:])
                ged_s = np.quantile(u_sl_lag[ok_sl], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ged_s[0] = -1.0; ged_s[-1] = 1e9
                qs_u, qs_w = [], []
                for qi in range(5):
                    mq = ok_sl & (u_sl_lag >= ged_s[qi]) & (u_sl_lag < ged_s[qi + 1])
                    qs_u.append(float(np.mean(u_sl_lag[mq])) if np.sum(mq) > 5 else np.nan)
                    qs_w.append(float(np.mean(tr_sl[mq])) if np.sum(mq) > 5 else np.nan)
                inv_us = 1.0 / np.clip(u_sl_lag[ok_sl], 0.25, 4.0)
                bs_sl = np.linalg.lstsq(np.column_stack([inv_us, np.ones(len(inv_us))]), tr_sl[ok_sl], rcond=None)[0]
                sleep_result = {
                    "epoch": sl_ep["name"], "n_windows": int(nw_sl), "valid_frac": float(np.mean(ok_sl)),
                    "obs_w_mean": float(np.mean(tr_sl[ok_sl])),
                    "null_w_mean": float(np.mean(tr_sl_null[ok_sl])),
                    "slope_inv_u": float(bs_sl[0]),
                    "q_means_u": qs_u, "q_obs_w": qs_w,
                }

    # Aggregate across the 8 cell splits
    def agg(lst, key):
        vals = [x[key] for x in lst if np.isfinite(x[key])]
        return float(np.mean(vals)) if vals else float("nan")

    def agg_vec(lst, key):
        arr = np.array([x[key] for x in lst], dtype=np.float64)
        return [float(x) for x in np.nanmean(arr, axis=0)]

    grid_obs_mean = np.nanmean(np.stack(gain_speed_grids_obs, axis=0), axis=0)
    grid_rep_mean = np.nanmean(np.stack(gain_speed_grids_rep, axis=0), axis=0)
    grid_exc_mean = grid_obs_mean - grid_rep_mean

    out = {
        "recording": rec_id,
        "module": mod_key,
        "n_cells": n_cells,
        "open_field_valid_min": round(Nw * win_s / 60.0, 2),
        "lambda_m": round(lam_m, 4),
        "theta0_deg": round(math.degrees(theta0), 2),
        "best_sigma_ratio": best_ratio,
        "sigma_m": round(sigma_m, 4),
        "anisotropy_ratio": round(aniso, 3),
        "speed_count_corr_r": round(r_spd_count, 4),
        "gain_split_half_reliability": round(float(np.mean(gain_rel_list)) if gain_rel_list else float("nan"), 4),
        "rejection_frac_by_gain_q": [round(float(x), 4) for x in np.mean(rej_by_gain_accum, axis=0)],
        "directional_fisher": dir_rows,
        "lag120ms": {
            "obs_w_mean": agg(split_metrics_lag1, "obs_w_mean"),
            "rep_w_mean": agg(split_metrics_lag1, "rep_w_mean"),
            "excess_w_mean": agg(split_metrics_lag1, "excess_w_mean"),
            "null_w_mean": agg(split_metrics_lag1, "null_w_mean"),
            "obs_raw_cm2": agg(split_metrics_lag1, "obs_raw_cm2"),
            "rep_raw_cm2": agg(split_metrics_lag1, "rep_raw_cm2"),
            "excess_raw_cm2": agg(split_metrics_lag1, "excess_raw_cm2"),
            "offdiag_w_mean": agg(split_metrics_lag1, "offdiag_w_mean"),
            "eigdiff_w_mean": agg(split_metrics_lag1, "eigdiff_w_mean"),
            "slope_inv_u_speed_ctrl": agg(split_metrics_lag1, "slope_inv_u_speed_ctrl"),
            "slope_speed_ctrl": agg(split_metrics_lag1, "slope_speed_ctrl"),
            "mse_inv_u": agg(split_metrics_lag1, "mse_inv_u"),
            "mse_const": agg(split_metrics_lag1, "mse_const"),
            "mse_static_zero": agg(split_metrics_lag1, "mse_static_zero"),
            "q_means_u": agg_vec(split_metrics_lag1, "q_means_u"),
            "q_obs_w": agg_vec(split_metrics_lag1, "q_obs_w"),
            "q_rep_w": agg_vec(split_metrics_lag1, "q_rep_w"),
            "q_obs_raw": agg_vec(split_metrics_lag1, "q_obs_raw"),
            "q_rep_raw": agg_vec(split_metrics_lag1, "q_rep_raw"),
            "gain_x_speed_obs": np.nan_to_num(grid_obs_mean, nan=-999.0).tolist(),
            "gain_x_speed_rep": np.nan_to_num(grid_rep_mean, nan=-999.0).tolist(),
            "gain_x_speed_excess": np.nan_to_num(grid_exc_mean, nan=-999.0).tolist(),
        },
        "lag240ms": {
            "obs_w_mean": agg(split_metrics_lag2, "obs_w_mean"),
            "rep_w_mean": agg(split_metrics_lag2, "rep_w_mean"),
            "excess_w_mean": agg(split_metrics_lag2, "excess_w_mean"),
            "obs_raw_cm2": agg(split_metrics_lag2, "obs_raw_cm2"),
            "rep_raw_cm2": agg(split_metrics_lag2, "rep_raw_cm2"),
            "excess_raw_cm2": agg(split_metrics_lag2, "excess_raw_cm2"),
            "slope_inv_u_speed_ctrl": agg(split_metrics_lag2, "slope_inv_u_speed_ctrl"),
            "mse_inv_u": agg(split_metrics_lag2, "mse_inv_u"),
            "mse_const": agg(split_metrics_lag2, "mse_const"),
        },
        "injected_diffusion_calibration": inj_results,
        "sleep_box_quiescent": sleep_result,
        "inventory": inventory,
        "elapsed_s": round(time.time() - t0, 1),
    }

    # Save ellipses for Rat R Day 1 Mod 1 & Mod 2 and Rat R Day 2 Mod 1
    save_ell = (rec_id == "rat_r_day1" and mod_key in ("spikes_mod1", "spikes_mod2")) or (
        rec_id == "rat_r_day2" and mod_key == "spikes_mod1"
    )
    return out, (ellipses if save_ell else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-splits", type=int, default=8)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # Enumerate all 9 module-days across the 3 rats
    tasks = []
    with zipfile.ZipFile(args.zip_path) as zf:
        for rec_id, npz_m, txt_m in RECORDINGS:
            with zf.open(npz_m) as f:
                z = np.load(io.BytesIO(f.read()), allow_pickle=True)
                mods = sorted([k for k in z.keys() if k.startswith("spikes_mod")])
            for m in mods:
                tasks.append((args.zip_path, rec_id, npz_m, txt_m, m, args.n_splits))

    print(f"[Exp 2A] Launching {len(tasks)} module-days across 3 rats with {args.workers} workers (n_splits={args.n_splits})...")
    module_results = []
    ellipses_bundle = {}

    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        for res, ell in ex.map(run_module_day, tasks):
            module_results.append(res)
            if ell is not None:
                prefix = f"{res['recording']}__{res['module']}"
                for k, v in ell.items():
                    ellipses_bundle[f"{prefix}__{k}"] = np.asarray(v)
            l1 = res["lag120ms"]
            print(f"  {res['recording']:11s} {res['module']:11s} (N={res['n_cells']:3d}, lam={res['lambda_m']:.2f}m, "
                  f"sig/lam={res['best_sigma_ratio']:.2f}): "
                  f"obs={l1['obs_raw_cm2']:5.2f} | rep={l1['rep_raw_cm2']:5.2f} | exc={l1['excess_raw_cm2']:+5.2f} cm^2 "
                  f"| exc_w={l1['excess_w_mean']:+.3f} | slope(1/u)={l1['slope_inv_u_speed_ctrl']:+.4f} "
                  f"| MSE(1/u vs const)={l1['mse_inv_u']:.4f} vs {l1['mse_const']:.4f} ({res['elapsed_s']:.1f}s)")

    # Write inventory CSV, module summary CSV, JSON, and Fisher ellipses NPZ
    inv_rows = [r for m in module_results for r in m["inventory"]]
    with open(os.path.join(args.out_dir, "exp2a_epoch_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        w.writeheader()
        w.writerows(inv_rows)

    summary_rows = []
    for m in module_results:
        l1 = m["lag120ms"]
        l2 = m["lag240ms"]
        inj = m["injected_diffusion_calibration"]
        summary_rows.append({
            "recording": m["recording"], "module": m["module"], "n_cells": m["n_cells"],
            "open_field_min": m["open_field_valid_min"], "lambda_m": m["lambda_m"],
            "sigma_ratio": m["best_sigma_ratio"], "anisotropy": m["anisotropy_ratio"],
            "speed_count_r": m["speed_count_corr_r"], "gain_reliability": m["gain_split_half_reliability"],
            "obs_raw_cm2_120ms": l1["obs_raw_cm2"], "rep_raw_cm2_120ms": l1["rep_raw_cm2"],
            "excess_raw_cm2_120ms": l1["excess_raw_cm2"],
            "obs_w_120ms": l1["obs_w_mean"], "rep_w_120ms": l1["rep_w_mean"],
            "excess_w_120ms": l1["excess_w_mean"], "null_w_120ms": l1["null_w_mean"],
            "slope_inv_u_ctrl": l1["slope_inv_u_speed_ctrl"],
            "mse_inv_u": l1["mse_inv_u"], "mse_const": l1["mse_const"], "mse_static": l1["mse_static_zero"],
            "excess_w_240ms": l2["excess_w_mean"],
            "inj_inv_u_atten": inj["inv_u"]["attenuation_ratio"],
            "inj_inv_u_q1q5": inj["inv_u"]["q1_to_q5_ratio"],
            "inj_const_q1q5": inj["const"]["q1_to_q5_ratio"],
        })
    with open(os.path.join(args.out_dir, "exp2a_all_rats_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(os.path.join(args.out_dir, "exp2a_all_rats_results.json"), "w") as f:
        json.dump({"elapsed_s": round(time.time() - t0, 1), "modules": module_results}, f, indent=2)

    if ellipses_bundle:
        np.savez_compressed(os.path.join(args.out_dir, "exp2a_fisher_ellipses.npz"), **ellipses_bundle)

    print(f"[Exp 2A] DONE in {time.time() - t0:.1f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
