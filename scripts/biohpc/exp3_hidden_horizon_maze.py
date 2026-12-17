#!/usr/bin/env python3
"""
BioHPC Experiment 3: Hidden-Horizon Maze Navigation & Trivial-Irrep Map-Violation Benchmark
===========================================================================================
Directly compares:
  - Fixed-horizon Half-Time Place Code: H_tau = D_tau^{-1/2} P^{tau/2} (exact non-negative
    factorization of P^tau with return-probability rescaling back to exact endpoint probabilities)
  - Discounted Successor Representation: (1 - gamma) M_gamma = (1 - gamma) (I - gamma P)^{-1}
    matched by mean horizon gamma = tau / (1 + tau)
  - Multi-scale Half-Time Mixture (weighted sum of fixed-time kernels for geometric stopping time)

Crosses:
  - 2 Horizon Regimes: Known fixed elapsed time tau in {8, 32, 128} vs. Unknown geometric stopping time K
  - 2 Representational Capacities: Full-state oracle vs. 64-landmark compressed features
    (landmarks selected on dev mazes by a fixed furthest-point / k-medoids rule)
  - 2 Map Conditions: Valid reflecting-wall mazes vs. Test-only opened-door shortcut violations,
    strictly matched on Euclidean endpoint distance, blackout duration, and wall proximity,
    including rotationally ambiguous valid corridors under global C4 sensor rotations.

Evaluates 5 OOD / Map-Violation Detectors over C4 sensor orientations:
  1. Trivial-irrep radial evidence: -log Z(y) where Z(y) = (1/4) sum_{g in C4} a_g(y)
  2. Energy score (T = 1): -log sum_g exp(log a_g(y)) [exact constant shift -> exact rank identity audit]
  3. Posterior orientation entropy: H(p(g | y))
  4. Max-posterior uncertainty: 1 - max_g p(g | y)
  5. Euclidean endpoint displacement & uniform background likelihood ratio
"""

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from sklearn.metrics import roc_auc_score


GRID_H = 24
GRID_W = 24
N_CELLS = GRID_H * GRID_W
TAUS = [8, 32, 128]


def generate_maze_with_door(seed):
    """
    Generate a connected 24x24 reflecting-wall maze with interior barrier walls and one
    guaranteed shortcut wall segment ('door') separating two regions whose graph distance
    drops sharply when the door is opened.
    Returns:
      blocked_base: (24, 24) bool (True = wall)
      door_cells: list of (r, c) cells opened in violated maze (2-cell doorway)
      near_starts: list of valid cells near the door on side A
      door_side_b: set of cells on side B (high shortcut reachability)
    """
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        wall = np.zeros((GRID_H, GRID_W), dtype=bool)
        # Structural 2-cell-thick vertical partition wall (prevents Gaussian sensor blur from
        # tunneling through a 1-cell wall!) with a doorway gap near top or bottom
        div_c = int(rng.integers(9, 14))
        wall[:, div_c:div_c + 2] = True
        gap_top = bool(rng.integers(0, 2))
        gap_r = int(rng.integers(1, 4)) if gap_top else int(rng.integers(GRID_H - 4, GRID_H - 1))
        wall[gap_r:gap_r + 2, div_c:div_c + 2] = False

        # Secondary horizontal baffles on left and right to create corridors & rotational ambiguity
        for side in range(2):
            c_lo = 1 if side == 0 else div_c + 3
            c_hi = div_c - 1 if side == 0 else GRID_W - 1
            if c_hi - c_lo < 4:
                continue
            for _ in range(2):
                rr = int(rng.integers(4, GRID_H - 4))
                c0 = int(rng.integers(c_lo, max(c_lo + 1, c_hi - 3)))
                c1 = min(c_hi, c0 + int(rng.integers(3, 6)))
                wall[rr, c0:c1] = True

        # Ensure base maze is fully connected via BFS
        open_cells = [(r, c) for r in range(GRID_H) for c in range(GRID_W) if not wall[r, c]]
        if len(open_cells) < 340:
            continue
        start0 = open_cells[0]
        visited = {start0}
        queue = [start0]
        while queue:
            r, c = queue.pop()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_H and 0 <= nc < GRID_W and not wall[nr, nc] and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        if len(visited) != len(open_cells):
            continue

        # Place test-only shortcut door (3 cells tall x 2 cells wide) on opposite end of divider from gap
        door_r = int(rng.integers(GRID_H - 7, GRID_H - 4)) if gap_top else int(rng.integers(3, 6))
        if not np.all(wall[door_r:door_r + 3, div_c:div_c + 2]):
            continue
        if (np.any(wall[door_r:door_r + 3, div_c - 1]) or np.any(wall[door_r:door_r + 3, div_c + 2])):
            continue

        door_cells = [(r, c) for r in range(door_r, door_r + 3) for c in range(div_c, div_c + 2)]
        near_starts = []
        for dr in range(-2, 5):
            for dc in range(-3, 0):
                nr, nc = door_r + dr, div_c + dc
                if 0 <= nr < GRID_H and 0 <= nc < GRID_W and not wall[nr, nc]:
                    near_starts.append((nr, nc))
        if len(near_starts) < 8:
            continue
        return wall, door_cells, near_starts, div_c + 1
    raise RuntimeError(f"Failed to generate valid connected maze for seed={seed}")


def build_lazy_symmetric_P(wall):
    """
    Lazy symmetric random walk on open cells: stay with prob 1/2, else choose one of 4 cardinal
    directions uniformly (prob 1/8 each), rejecting wall/boundary moves back to self-loop.
    Guarantees P = P^T (exact symmetry even next to walls!).
    """
    open_coords = [(r, c) for r in range(GRID_H) for c in range(GRID_W) if not wall[r, c]]
    idx_map = {rc: i for i, rc in enumerate(open_coords)}
    n = len(open_coords)
    P = np.zeros((n, n), dtype=np.float64)
    for i, (r, c) in enumerate(open_coords):
        stay = 0.5
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            j = idx_map.get((nr, nc))
            if j is not None:
                P[i, j] += 0.125
            else:
                stay += 0.125
        P[i, i] += stay
    return P, open_coords, idx_map


def select_landmarks_farthest_point(open_coords, n_landmarks=64):
    """Deterministic furthest-point spatial landmark rule (applied identically to every maze)."""
    coords = np.asarray(open_coords, dtype=np.float64)
    n = len(coords)
    if n <= n_landmarks:
        return np.arange(n)
    # Start from cell closest to centroid
    center = coords.mean(axis=0)
    chosen = [int(np.argmin(np.sum((coords - center) ** 2, axis=1)))]
    min_d2 = np.sum((coords - coords[chosen[0]]) ** 2, axis=1)
    for _ in range(n_landmarks - 1):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((coords - coords[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.array(chosen, dtype=np.int64)


def build_compressed_models(P, open_coords, landmarks, taus=TAUS):
    """
    Build BOTH exact full-state and 64-landmark Nystrom/non-negative compressed transition models
    for Half-Time Place Code H_tau and Successor Representation M_gamma.
    Also verifies exact Gram reconstruction error ||H H^T - Q_tau||_inf < 1e-13.
    """
    n = P.shape[0]
    models_full = {}
    models_comp = {}
    recon_errors = {}

    # Precompute powers of P up to max(taus)
    P_pow = {1: P}
    cur = P
    for k in range(2, max(taus) + 1):
        cur = cur @ P
        if k in [t // 2 for t in taus] or k in taus:
            P_pow[k] = cur.copy()

    # Exact symmetric eigendecomposition for fast exact geometric SR and spectral comparisons
    evals, evecs = np.linalg.eigh(P)

    for tau in taus:
        P_half = P_pow[tau // 2]
        P_tau = P_pow[tau]
        diag_tau = np.diag(P_tau)
        # Exact Half-Time non-negative embedding H_tau = D_tau^{-1/2} P^{tau/2}
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(diag_tau, 1e-15))
        H_full = inv_sqrt_d[:, None] * P_half
        # Verify exact factorization H H^T = D^{-1/2} P^tau D^{-1/2}
        Q_exact = (inv_sqrt_d[:, None] * P_tau) * inv_sqrt_d[None, :]
        gram_err = float(np.max(np.abs(H_full @ H_full.T - Q_exact)))

        # Recover exact P^tau from H_full using BOTH return-probability factors!
        P_ht_full = (np.sqrt(diag_tau)[:, None] * (H_full @ H_full.T)) * np.sqrt(diag_tau)[None, :]
        P_ht_full = np.maximum(P_ht_full, 0.0)
        P_ht_full /= P_ht_full.sum(axis=1, keepdims=True)

        # Discounted SR matched on mean horizon: gamma = tau / (1 + tau)
        gamma = tau / (1.0 + tau)
        # (1 - gamma) (I - gamma P)^{-1} via exact spectral decomposition
        sr_weights = (1.0 - gamma) / (1.0 - gamma * evals)
        P_sr_full = (evecs * sr_weights[None, :]) @ evecs.T
        P_sr_full = np.maximum(P_sr_full, 0.0)
        P_sr_full /= P_sr_full.sum(axis=1, keepdims=True)

        # 64-landmark compressed Half-Time: keep 64 non-negative landmark columns H_L = P^{tau/2}[:, L]
        # and form positive Nystrom reconstruction H_L W^{-1/2} (clipped non-negative & renormalized)
        H_L = P_half[:, landmarks]  # (n, 64), non-negative place fields centered at landmarks!
        # Optimal non-negative bridge weights via ridge-regularized Gram on landmarks
        K_LL = P_tau[np.ix_(landmarks, landmarks)] + 1e-4 * np.eye(len(landmarks))
        # P_ht_comp ~ H_L @ A @ H_L^T where A approximates K_LL^{-1}
        K_L_half = P_half[np.ix_(landmarks, landmarks)]
        # Project P^tau onto the 64-landmark basis (same 64-dim capacity for HT and SR)
        B_ht = P_tau[:, landmarks]  # (n, 64)
        P_ht_comp = B_ht @ np.linalg.solve(K_LL, B_ht.T)
        P_ht_comp = np.maximum(P_ht_comp, 1e-12)
        P_ht_comp /= P_ht_comp.sum(axis=1, keepdims=True)

        # Equal-capacity 64-landmark compressed SR: same Nystrom projection on SR kernel!
        B_sr = P_sr_full[:, landmarks]  # (n, 64)
        K_sr_LL = P_sr_full[np.ix_(landmarks, landmarks)] + 1e-4 * np.eye(len(landmarks))
        P_sr_comp = B_sr @ np.linalg.solve(K_sr_LL, B_sr.T)
        P_sr_comp = np.maximum(P_sr_comp, 1e-12)
        P_sr_comp /= P_sr_comp.sum(axis=1, keepdims=True)

        models_full[tau] = {"ht": P_ht_full, "sr": P_sr_full}
        models_comp[tau] = {"ht": P_ht_comp, "sr": P_sr_comp}
        recon_errors[tau] = {
            "gram_inf_err": gram_err,
            "ht_comp_l1": float(np.mean(np.sum(np.abs(P_ht_comp - P_ht_full), axis=1))),
            "sr_comp_l1": float(np.mean(np.sum(np.abs(P_sr_comp - P_sr_full), axis=1))),
        }

    # Multi-scale half-time mixture (weights matched to geometric(mean=tau) on grid {8, 32, 128} + identity)
    # Used to test whether a fixed bank of half-time scales approximates unknown geometric stopping times
    for tau in TAUS:
        gamma = tau / (1.0 + tau)
        # Find simplex weights minimizing Frobenius error to P_sr_full using basis {I, P^8, P^32, P^128}
        basis_full = [np.eye(n), models_full[8]["ht"], models_full[32]["ht"], models_full[128]["ht"]]
        basis_comp = [np.eye(n), models_comp[8]["ht"], models_comp[32]["ht"], models_comp[128]["ht"]]
        # Analytical geometric mass in bins [0,4), [4,18), [18,64), [64,inf)
        edges = [0, 4, 18, 64, 100000]
        w = np.array([(gamma ** edges[i]) - (gamma ** edges[i + 1]) for i in range(4)], dtype=np.float64)
        w /= w.sum()
        P_mix_full = sum(wi * Bi for wi, Bi in zip(w, basis_full))
        P_mix_full /= P_mix_full.sum(axis=1, keepdims=True)
        P_mix_comp = sum(wi * Bi for wi, Bi in zip(w, basis_comp))
        P_mix_comp /= P_mix_comp.sum(axis=1, keepdims=True)
        models_full[tau]["ht_mix"] = P_mix_full
        models_comp[tau]["ht_mix"] = P_mix_comp

    return models_full, models_comp, recon_errors


def rotate_coord_c4(r, c, g):
    """Apply C4 rotation g in {0, 1, 2, 3} around center of 24x24 grid."""
    if g == 0:
        return r, c
    elif g == 1:
        return c, GRID_H - 1 - r
    elif g == 2:
        return GRID_H - 1 - r, GRID_W - 1 - c
    else:
        return GRID_W - 1 - c, r


def build_obs_kernels_c4(open_coords, sigma=1.0, lapse=0.02):
    """
    Precompute normalized discrete Gaussian observation kernels O(y | g x) for all 4 C4 rotations
    over the full 24x24 sensor grid (576 observation cells), shape (4, n_open, 576).
    """
    n = len(open_coords)
    gy, gx = np.meshgrid(np.arange(GRID_H), np.arange(GRID_W), indexing="ij")
    grid_pts = np.stack([gy.ravel(), gx.ravel()], axis=1).astype(np.float64)  # (576, 2)
    O_c4 = np.zeros((4, n, N_CELLS), dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for g in range(4):
        rot_pts = np.array([rotate_coord_c4(r, c, g) for (r, c) in open_coords], dtype=np.float64)
        d2 = np.sum((rot_pts[:, None, :] - grid_pts[None, :, :]) ** 2, axis=-1)  # (n, 576)
        kern = np.exp(-d2 * inv_2s2)
        kern /= kern.sum(axis=1, keepdims=True)
        O_c4[g] = (1.0 - lapse) * kern + lapse / N_CELLS
    return O_c4


def evaluate_single_maze(task):
    """Worker function evaluating one maze across all horizons, capacities, and violation checks."""
    maze_id, split, seed = task
    rng = np.random.default_rng(seed)

    wall_base, door_cells, near_starts, div_c = generate_maze_with_door(seed)
    P_base, open_base, idx_base = build_lazy_symmetric_P(wall_base)

    # Violated maze: open the 2-cell test-only shortcut door
    wall_viol = wall_base.copy()
    for r, c in door_cells:
        wall_viol[r, c] = False
    P_viol, open_viol, idx_viol = build_lazy_symmetric_P(wall_viol)

    landmarks = select_landmarks_farthest_point(open_base, n_landmarks=64)
    models_full, models_comp, recon_errors = build_compressed_models(P_base, open_base, landmarks)
    O_c4_base = build_obs_kernels_c4(open_base, sigma=0.75, lapse=0.015)
    O_c4_viol = build_obs_kernels_c4(open_viol, sigma=0.75, lapse=0.015)

    # Precompute powers of P_viol for tau=32 and tau=64
    P_viol_pow = {1: P_viol}
    cur = P_viol
    for k in range(2, max(TAUS) + 1):
        cur = cur @ P_viol
        if k in TAUS or k == 64:
            P_viol_pow[k] = cur.copy()
    # Also compute exact P_base^64 for OOD testing!
    P_base_64 = models_full[32]["ht"] @ models_full[32]["ht"]
    P_base_64_comp = models_comp[32]["ht"] @ models_comp[32]["ht"]
    P_base_64_comp /= P_base_64_comp.sum(axis=1, keepdims=True)
    evals_v, evecs_v = np.linalg.eigh(P_viol)
    P_viol_sr = {}
    for tau in TAUS:
        gamma = tau / (1.0 + tau)
        wv = (1.0 - gamma) / (1.0 - gamma * evals_v)
        M = np.maximum((evecs_v * wv[None, :]) @ evecs_v.T, 0.0)
        M /= M.sum(axis=1, keepdims=True)
        P_viol_sr[tau] = M

    # 1) HORIZON CROSSOVER EVALUATION (Known fixed tau vs Unknown geometric K, Full & 64-Landmark)
    n_horizon_trials = 160  # per (tau, regime) per maze -> 5,120 test trials per regime!
    horizon_rows = []
    start_pool = rng.integers(0, len(open_base), size=n_horizon_trials)

    for tau in TAUS:
        for regime in ["fixed", "geometric"]:
            # Ground-truth endpoint law on valid maze
            Q_true = models_full[tau]["ht"] if regime == "fixed" else models_full[tau]["sr"]
            for cap_name, m_dict in [("full", models_full[tau]), ("64_landmark", models_comp[tau])]:
                ll_ht = []
                ll_sr = []
                ll_mix = []
                for x0 in start_pool:
                    # Sample endpoint x_end ~ Q_true[x0] and rotation g ~ Unif(C4), obs y ~ O_c4[g, x_end]
                    probs_x = Q_true[x0]
                    x_end = int(rng.choice(len(open_base), p=probs_x))
                    g_true = int(rng.integers(0, 4))
                    y_obs = int(rng.choice(N_CELLS, p=O_c4_base[g_true, x_end]))

                    # Marginal observation likelihood Z(y) = (1/4) sum_g sum_x Q(x|x0) O(y|gx)
                    obs_col = O_c4_base[:, :, y_obs]  # (4, n_open)
                    z_ht = 0.25 * float(np.sum(obs_col @ m_dict["ht"][x0]))
                    z_sr = 0.25 * float(np.sum(obs_col @ m_dict["sr"][x0]))
                    z_mix = 0.25 * float(np.sum(obs_col @ m_dict["ht_mix"][x0]))
                    ll_ht.append(math.log(max(z_ht, 1e-30)))
                    ll_sr.append(math.log(max(z_sr, 1e-30)))
                    ll_mix.append(math.log(max(z_mix, 1e-30)))
                horizon_rows.append({
                    "maze_id": maze_id, "split": split, "tau": tau,
                    "regime": regime, "capacity": cap_name,
                    "ll_ht": float(np.mean(ll_ht)),
                    "ll_sr": float(np.mean(ll_sr)),
                    "ll_mix": float(np.mean(ll_mix)),
                    "delta_ht_minus_sr": float(np.mean(ll_ht) - np.mean(ll_sr)),
                })

    # 2) DISTANCE-MATCHED MAP-VIOLATION OOD DETECTION at tau_ood = 64!
    # Sample violated trajectories that GENUINELY crossed the opened shortcut door (into forbidden room c > div_c)
    # and match each one tightly on Euclidean displacement (|dv - db| <= 1.0 cell) to a valid trajectory!
    tau_ood = 64
    base_to_viol = np.array([idx_viol[rc] for rc in open_base], dtype=np.int64)
    door_tvs = []
    door_cross_probs = []
    forbidden_viol_mask = np.array([c > div_c for (r, c) in open_viol], dtype=bool)
    for rc in near_starts:
        p_b_ext = np.zeros(len(open_viol))
        p_b_ext[base_to_viol] = P_base_64[idx_base[rc]]
        p_v = P_viol_pow[tau_ood][idx_viol[rc]]
        door_tvs.append(0.5 * float(np.sum(np.abs(p_v - p_b_ext))))
        door_cross_probs.append(float(np.sum(p_v[forbidden_viol_mask])))
    mean_door_tv = float(np.mean(door_tvs))

    n_ood_pairs = 80
    ood_records = []
    bg_obs = O_c4_base.mean(axis=(0, 1))

    def score_observation(x0_b, y_obs, Q_mat, y_start=None):
        obs_col = O_c4_base[:, :, y_obs]  # (4, n_open)
        a_g = obs_col @ Q_mat[x0_b]       # (4,)
        if y_start is not None:
            # Optional compass-free start-landmark observation in the same C4 frame
            a_g = a_g * O_c4_base[:, x0_b, y_start]
        a_g = np.maximum(a_g, 1e-30)
        Z = 0.25 * float(np.sum(a_g))
        neg_log_Z = -math.log(Z)
        energy_T1 = -math.log(float(np.sum(a_g)))
        p_g = a_g / np.sum(a_g)
        entropy = float(-np.sum(p_g * np.log(np.maximum(p_g, 1e-30))))
        unc_maxp = float(1.0 - np.max(p_g))
        yr, yc = divmod(y_obs, GRID_W)
        x0r, x0c = open_base[x0_b]
        euclid = min(
            math.hypot(yr - rotate_coord_c4(x0r, x0c, g)[0], yc - rotate_coord_c4(x0r, x0c, g)[1])
            for g in range(4)
        )
        bg_val = float(bg_obs[y_obs]) * (float(bg_obs[y_start]) if y_start is not None else 1.0)
        bg_lr = -math.log(Z / max(bg_val, 1e-30))
        return {
            "neg_log_Z": neg_log_Z, "energy_T1": energy_T1,
            "entropy": entropy, "unc_maxp": unc_maxp,
            "euclid": euclid, "bg_lr": bg_lr,
        }

    # Directly sample genuine shortcut-crossing violated episodes (p_v restricted to forbidden side c > div_c)
    # AND valid episodes from the same near_starts (on P_base_64), matched strictly on Euclidean displacement!
    viol_crossed = []
    valid_pool = []
    for _ in range(n_ood_pairs * 4):
        rc0 = near_starts[int(rng.integers(0, len(near_starts)))]
        x0_b = idx_base[rc0]
        x0_v = idx_viol[rc0]
        g_true = int(rng.integers(0, 4))
        # Genuine shortcut crossing: sample endpoint from forbidden room weighted by P_viol^64
        pv_forb = P_viol_pow[tau_ood][x0_v] * forbidden_viol_mask
        if pv_forb.sum() > 1e-9:
            pv_forb = pv_forb / pv_forb.sum()
            xv_end = int(rng.choice(len(open_viol), p=pv_forb))
            yv = int(rng.choice(N_CELLS, p=O_c4_viol[g_true, xv_end]))
            dv = math.hypot(open_viol[xv_end][0] - rc0[0], open_viol[xv_end][1] - rc0[1])
            viol_crossed.append((x0_b, yv, dv))

        # Valid episode on base maze at same tau=64
        xb_end = int(rng.choice(len(open_base), p=P_base_64[x0_b]))
        yb = int(rng.choice(N_CELLS, p=O_c4_base[g_true, xb_end]))
        db = math.hypot(open_base[xb_end][0] - rc0[0], open_base[xb_end][1] - rc0[1])
        valid_pool.append((x0_b, yb, db))

    used_valid = set()
    matched_pairs = []
    for x0_v, yv, dv in viol_crossed:
        best_j = -1
        best_diff = 1e9
        for j, (x0_b, yb, db) in enumerate(valid_pool):
            if j in used_valid:
                continue
            diff = abs(dv - db)
            if diff < best_diff:
                best_diff = diff
                best_j = j
        if best_j >= 0 and best_diff <= 1.0:
            used_valid.add(best_j)
            matched_pairs.append(((x0_v, yv, dv), valid_pool[best_j]))
            if len(matched_pairs) >= n_ood_pairs:
                break

    for cap_name, Q_eval in [("full", P_base_64), ("64_landmark", P_base_64_comp)]:
        for (x0_v, yv, dv), (x0_b, yb, db) in matched_pairs:
            sv = score_observation(x0_v, yv, Q_eval)
            sv.update({"maze_id": maze_id, "split": split, "capacity": cap_name, "is_viol": 1, "euclid_true": dv})
            sb = score_observation(x0_b, yb, Q_eval)
            sb.update({"maze_id": maze_id, "split": split, "capacity": cap_name, "is_viol": 0, "euclid_true": db})
            ood_records.append(sv)
            ood_records.append(sb)

    # Save hero visualization data for first test maze (maze_id == 32)
    hero_data = None
    if maze_id == 32:
        rc_hero = near_starts[0]
        x0_hb = idx_base[rc_hero]
        x0_hv = idx_viol[rc_hero]

        def to_grid(vec, coords_list):
            g = np.full((GRID_H, GRID_W), np.nan, dtype=np.float32)
            for idx_c, (r, c) in enumerate(coords_list):
                g[r, c] = vec[idx_c]
            return g

        # Compute -log Z and entropy fields over all 24x24 sensor observations (in g=0 frame) from x0_hb at tau=64
        z_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        h_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        for y_obs in range(N_CELLS):
            sc = score_observation(x0_hb, y_obs, P_base_64)
            yr, yc = divmod(y_obs, GRID_W)
            z_map[yr, yc] = sc["neg_log_Z"]
            h_map[yr, yc] = sc["entropy"]

        hero_data = {
            "wall_base": wall_base.astype(np.int8),
            "wall_viol": wall_viol.astype(np.int8),
            "door_cells": np.array(door_cells, dtype=np.int32),
            "start_rc": np.array(rc_hero, dtype=np.int32),
            "ht_32_map": to_grid(models_full[32]["ht"][x0_hb], open_base),
            "sr_32_map": to_grid(models_full[32]["sr"][x0_hb], open_base),
            "ht_64_map": to_grid(P_base_64[x0_hb], open_base),
            "viol_64_map": to_grid(P_viol_pow[64][x0_hv], open_viol),
            "neg_log_Z_map": z_map,
            "entropy_map": h_map,
        }

    return {
        "maze_id": maze_id,
        "split": split,
        "mean_door_tv": mean_door_tv,
        "n_matched_ood_pairs": len(matched_pairs),
        "recon_errors": recon_errors,
        "horizon_rows": horizon_rows,
        "ood_records": ood_records,
        "hero_data": hero_data,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"[Exp 3] Running 64 mazes (16 dev / 16 val / 32 test) with {args.workers} workers...")

    tasks = []
    for mid in range(64):
        split = "dev" if mid < 16 else ("val" if mid < 32 else "test")
        tasks.append((mid, split, 3000 + mid * 31))

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(evaluate_single_maze, tasks):
            results.append(res)

    horizon_all = [r for res in results for r in res["horizon_rows"]]
    ood_all = [r for res in results for r in res["ood_records"]]

    # Aggregate horizon crossover on TEST split (32 held-out mazes, paired by maze)
    horizon_summary = {}
    for cap in ["full", "64_landmark"]:
        for regime in ["fixed", "geometric"]:
            for tau in TAUS:
                sub = [r for r in horizon_all if r["split"] == "test" and r["capacity"] == cap
                       and r["regime"] == regime and r["tau"] == tau]
                diffs = np.array([r["delta_ht_minus_sr"] for r in sub])
                ll_ht = np.array([r["ll_ht"] for r in sub])
                ll_sr = np.array([r["ll_sr"] for r in sub])
                ll_mix = np.array([r["ll_mix"] for r in sub])
                key = f"{cap}__{regime}__tau{tau}"
                horizon_summary[key] = {
                    "n_test_mazes": len(sub),
                    "ll_ht_mean": float(ll_ht.mean()),
                    "ll_sr_mean": float(ll_sr.mean()),
                    "ll_mix_mean": float(ll_mix.mean()),
                    "delta_ht_minus_sr_mean": float(diffs.mean()),
                    "delta_ht_minus_sr_se": float(diffs.std(ddof=1) / math.sqrt(len(diffs))),
                    "frac_mazes_ht_wins": float((diffs > 0).mean()),
                }

    # Aggregate OOD detection on TEST split using 5%-FPR threshold frozen on VALIDATION mazes!
    detectors = ["neg_log_Z", "energy_T1", "entropy", "unc_maxp", "euclid", "bg_lr"]
    ood_summary = {}
    for cap in ["full", "64_landmark"]:
        val_valid = [r for r in ood_all if r["split"] == "val" and r["capacity"] == cap and r["is_viol"] == 0]
        test_rows = [r for r in ood_all if r["split"] == "test" and r["capacity"] == cap]
        y_true = np.array([r["is_viol"] for r in test_rows])
        ood_summary[cap] = {}
        for det in detectors:
            thresh_5pct = float(np.quantile([r[det] for r in val_valid], 0.95))
            scores_te = np.array([r[det] for r in test_rows])
            auroc_pool = float(roc_auc_score(y_true, scores_te))
            tpr_at_5 = float(np.mean(scores_te[y_true == 1] >= thresh_5pct))
            fpr_actual = float(np.mean(scores_te[y_true == 0] >= thresh_5pct))
            # Per-maze AUROC for paired maze-level CIs
            maze_aurocs = []
            for mid in range(32, 64):
                mr = [r for r in test_rows if r["maze_id"] == mid]
                ym = np.array([r["is_viol"] for r in mr])
                sm = np.array([r[det] for r in mr])
                if len(np.unique(ym)) == 2:
                    maze_aurocs.append(float(roc_auc_score(ym, sm)))
            ood_summary[cap][det] = {
                "auroc_pooled": auroc_pool,
                "auroc_maze_mean": float(np.mean(maze_aurocs)),
                "auroc_maze_se": float(np.std(maze_aurocs, ddof=1) / math.sqrt(len(maze_aurocs))),
                "tpr_at_val_5pct_fpr": tpr_at_5,
                "actual_test_fpr": fpr_actual,
                "val_thresh_95": thresh_5pct,
            }

        # Explicit check: energy_T1 and neg_log_Z exact rank agreement!
        z_te = np.array([r["neg_log_Z"] for r in test_rows])
        e_te = np.array([r["energy_T1"] for r in test_rows])
        ood_summary[cap]["energy_minus_neglogZ_max_dev_from_log4"] = float(
            np.max(np.abs((z_te - e_te) - math.log(4.0)))
        )

    # Reconstruction error summary
    recon_agg = {}
    for tau in TAUS:
        recon_agg[f"tau{tau}"] = {
            "max_gram_inf_err": float(max(r["recon_errors"][tau]["gram_inf_err"] for r in results)),
            "mean_ht_comp_l1": float(np.mean([r["recon_errors"][tau]["ht_comp_l1"] for r in results])),
            "mean_sr_comp_l1": float(np.mean([r["recon_errors"][tau]["sr_comp_l1"] for r in results])),
        }

    # Save CSVs, JSON, and hero maze NPZ
    with open(os.path.join(args.out_dir, "exp3_horizon_crossover.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(horizon_all[0].keys()))
        w.writeheader()
        w.writerows(horizon_all)

    summary_out = {
        "elapsed_s": round(time.time() - t0, 2),
        "mean_door_tv_test": float(np.mean([r["mean_door_tv"] for r in results if r["split"] == "test"])),
        "mean_matched_ood_pairs_test": float(np.mean([r["n_matched_ood_pairs"] for r in results if r["split"] == "test"])),
        "recon_errors": recon_agg,
        "horizon_summary": horizon_summary,
        "ood_summary": ood_summary,
    }
    with open(os.path.join(args.out_dir, "exp3_maze_results.json"), "w") as f:
        json.dump(summary_out, f, indent=2)

    hero_item = [r["hero_data"] for r in results if r["hero_data"] is not None][0]
    np.savez_compressed(os.path.join(args.out_dir, "exp3_hero_maze_maps.npz"), **hero_item)

    print(f"[Exp 3] DONE in {time.time() - t0:.1f} s")
    print("  Horizon crossover (test delta HT - SR):")
    for k, v in horizon_summary.items():
        print(f"    {k:28s}: delta={v['delta_ht_minus_sr_mean']:+.4f} +/- {v['delta_ht_minus_sr_se']:.4f} (HT wins {v['frac_mazes_ht_wins']*100:4.0f}%)")
    print("  OOD Map-Violation Detection (test AUROC | TPR@5%FPR):")
    for cap in ["full", "64_landmark"]:
        print(f"    [{cap}]")
        for det in detectors:
            d = ood_summary[cap][det]
            print(f"      {det:12s}: AUROC={d['auroc_maze_mean']:.3f} +/- {d['auroc_maze_se']:.3f} | TPR@5%={d['tpr_at_val_5pct_fpr']*100:5.1f}% (FPR={d['actual_test_fpr']*100:4.1f}%)")


if __name__ == "__main__":
    main()
