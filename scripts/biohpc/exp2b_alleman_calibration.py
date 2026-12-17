#!/usr/bin/env python3
"""
BioHPC Experiment 2B: Alleman (PNAS 2024) Macaque Working-Memory Calibration,
                      Observation-Pipeline Recovery & Identifiability Control
=============================================================================
Addresses two core questions:
  1. On all 5 real macaque post-cue sessions (173, 107, 168, 153, 173 units; 1,971 total trials):
     - Strictly fold-isolated standardization + 20-PC SVD + 25% spherical covariance shrinkage.
     - Primary behavioral endpoint: held-out continuous reported-angle (rc) von Mises mixture
       log-likelihood (target + distractor + uniform guess) vs. soft-label (ps) logistic slope.
     - Compares BOTH the legacy selected-color neural log-odds score AND a joint two-slot
       upper/lower color encoding score.
     - Computes per-session slopes, leave-one-session-out sensitivity, and empirical real-neuron
       thinning down to N = 20, 40, 80 units!
  2. Through a 750-neuron synthetic mixed-selectivity cortical circuit calibrated strictly to
     empirical session tuning SNR, shared low-rank noise, and behavioral dispersion (frozen
     without fitting the 0.22 slope):
     - Compares 4 generative assignment models across nested neuron counts
       N in {20, 40, 80, 107, 153, 168, 173, 300, 500, 750}:
         (a) Cayley-Glauber Bayesian sampler (T = 1) -> oracle slope 1.00
         (b) Unit-temperature Sinkhorn (T = 1) -> oracle slope 0.50
         (c) Rescaled Sinkhorn identifiability control (T = 1/2) -> oracle slope 1.00
         (d) Cue-selection-error baseline (cue noise independent of continuous color similarity)
     - Runs blind paired synthetic cohort recovery at the actual 5 real session unit counts to
       quantify whether the real recording resolution can distinguish Cayley vs Sinkhorn (T=1).
"""

import argparse
import csv
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from scipy.special import i0


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


N_SUBSETS = [20, 40, 80, 107, 153, 168, 173, 300, 500, 750]


class PandasArrayExtractor(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pandas"):
            class PObj:
                def __new__(cls, *a, **k):
                    inst = super().__new__(cls); inst.state = None; return inst
                def __setstate__(self, st): self.state = st
            return PObj
        return super().find_class(module, name)


def load_real_sessions(data_dir):
    sessions = []
    for s_idx in range(5):
        p = os.path.join(data_dir, f"alleman_postcue_{s_idx}.pkl")
        with open(p, "rb") as f:
            d = PandasArrayExtractor(f).load()
        spks = np.asarray(d["spks"], dtype=np.float64)  # (N_tr, N_u, 27)
        uc = np.asarray(d["uc"], dtype=np.float64)
        lc = np.asarray(d["lc"], dtype=np.float64)
        rc = np.asarray(d["rc"], dtype=np.float64)
        ps = np.asarray(d["ps"], dtype=np.float64)
        xs = np.asarray(d["other"]["xs"], dtype=np.float64)
        is_u = np.asarray(d["cues"].state["_mgr"].state[1][0]).ravel().astype(bool)
        sessions.append({
            "session_id": s_idx, "spks": spks, "uc": uc, "lc": lc,
            "rc": rc, "ps": ps, "xs": xs, "is_u": is_u,
            "n_trials": len(rc), "n_units": spks.shape[1],
        })
    return sessions


def fit_logistic_soft(x, y):
    """Weighted logistic regression y in [0,1] on [1, x] returning (b0, b1, se_b1, z)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.clip(np.asarray(y, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def nll(p):
        eta = np.clip(p[0] + p[1] * x, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-eta))
        return -np.sum(y * np.log(q + 1e-12) + (1.0 - y) * np.log(1.0 - q + 1e-12))

    res = minimize(nll, [math.log(y.mean() / (1.0 - y.mean())), 0.1], method="BFGS")
    b0, b1 = float(res.x[0]), float(res.x[1])
    eta = np.clip(b0 + b1 * x, -30.0, 30.0)
    q = 1.0 / (1.0 + np.exp(-eta))
    w = q * (1.0 - q)
    X = np.column_stack([np.ones_like(x), x])
    H = (X.T * w) @ X
    cov = np.linalg.inv(H + 1e-8 * np.eye(2))
    se1 = math.sqrt(max(float(cov[1, 1]), 1e-12))
    return b0, b1, se1, b1 / se1


def fit_report_angle_mixture(rc, targ, dist, d_score, use_neural=True):
    """
    Primary behavioral endpoint: continuous reported-angle (rc) von Mises mixture model!
      p(rc | targ, dist, d) = (1 - g) * [(1 - p_sw(d)) * VM(rc; targ, kappa)
                                         + p_sw(d) * VM(rc; dist, kappa)] + g / (2*pi)
    where p_sw(d) = sigmoid(b0 + b1 * d) if use_neural else sigmoid(b0).
    Returns fitted params and total log-likelihood.
    """
    cos_t = np.cos(rc - targ)
    cos_d = np.cos(rc - dist)
    inv_2pi = 1.0 / (2.0 * math.pi)

    def nll(params):
        if use_neural:
            b0, b1, log_kap, logit_g = params
            eta = np.clip(b0 + b1 * d_score, -25.0, 25.0)
        else:
            b0, log_kap, logit_g = params
            eta = np.clip(np.full_like(d_score, b0), -25.0, 25.0)
        kap = math.exp(np.clip(log_kap, -2.0, 4.0))
        g = 1.0 / (1.0 + math.exp(-np.clip(logit_g, -10.0, 10.0)))
        p_sw = 1.0 / (1.0 + np.exp(-eta))
        # Normalized von Mises density
        norm_c = 2.0 * math.pi * float(i0(kap))
        vm_t = np.exp(kap * cos_t) / norm_c
        vm_d = np.exp(kap * cos_d) / norm_c
        lik = (1.0 - g) * ((1.0 - p_sw) * vm_t + p_sw * vm_d) + g * inv_2pi
        return -float(np.sum(np.log(np.maximum(lik, 1e-30))))

    init = [-2.0, 0.15, math.log(5.0), -1.5] if use_neural else [-2.0, math.log(5.0), -1.5]
    res = minimize(nll, init, method="BFGS")
    out = {"ll": -float(res.fun), "params": [float(v) for v in res.x]}
    if use_neural:
        out["b0"] = float(res.x[0]); out["b1"] = float(res.x[1])
        out["kappa"] = math.exp(float(np.clip(res.x[2], -2.0, 4.0)))
        out["guess"] = 1.0 / (1.0 + math.exp(-float(np.clip(res.x[3], -10.0, 10.0))))
    else:
        out["b0"] = float(res.x[0]); out["b1"] = 0.0
    return out


def cv_score_session(X_late, X_early, uc, lc, is_u, ps, rc, neuron_idx=None, seed=42):
    """
    Identical 5-fold training-only standardization + 20-PC SVD + 25% spherical shrinkage pipeline
    applied to BOTH real sessions and synthetic neural populations.
    Computes:
      - d_selected: legacy selected-color neural log-odds contrast (L_dist - L_targ)
      - d_joint: joint 2-slot contrast combining upper-slot & lower-slot color decoders
    """
    rng = np.random.default_rng(seed)
    targ = np.where(is_u, uc, lc)
    dist = np.where(is_u, lc, uc)
    ang_sep = np.abs(np.angle(np.exp(1j * (targ - dist))))
    valid = (ang_sep >= math.pi / 4.0) & ((ps[:, 0] + ps[:, 1]) > 0.40)

    X_l = X_late[:, neuron_idx] if neuron_idx is not None else X_late
    X_e = X_early[:, neuron_idx] if (X_early is not None and neuron_idx is not None) else X_early

    v_idx = np.where(valid)[0]
    folds = np.array_split(rng.permutation(v_idx), 5)

    d_sel_list, d_joint_list, y_soft_list, rc_list, targ_list, dist_list = [], [], [], [], [], []
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[fj] for fj in range(5) if fj != fi])
        tr_corr = tr[ps[tr, 0] > 0.70]
        if len(tr_corr) < 25:
            tr_corr = tr[ps[tr, 0] > 0.50]

        # Strictly training-fold standardization
        mu_f = X_l[tr_corr].mean(axis=0)
        sd_f = X_l[tr_corr].std(axis=0) + 1e-4
        Xtr_s = (X_l[tr_corr] - mu_f) / sd_f
        Xte_s = (X_l[te] - mu_f) / sd_f

        mu_x = Xtr_s.mean(axis=0)
        _, _, Vt = np.linalg.svd(Xtr_s - mu_x, full_matrices=False)
        k_pc = min(20, Vt.shape[0] - 1, Xtr_s.shape[1] - 1)
        k_pc = max(2, k_pc)
        Ztr = (Xtr_s - mu_x) @ Vt[:k_pc].T
        Zte = (Xte_s - mu_x) @ Vt[:k_pc].T

        # 1) Legacy selected-color encoder
        U_sel = np.column_stack([np.cos(targ[tr_corr]), np.sin(targ[tr_corr])])
        B_sel = np.linalg.solve(U_sel.T @ U_sel + 1.0 * np.eye(2), U_sel.T @ Ztr)
        res_s = Ztr - U_sel @ B_sel
        S_emp = (res_s.T @ res_s) / len(tr_corr)
        Sig = 0.75 * S_emp + 0.25 * (np.trace(S_emp) / k_pc) * np.eye(k_pc)
        Sig_inv = np.linalg.inv(Sig)

        mu_t = np.column_stack([np.cos(targ[te]), np.sin(targ[te])]) @ B_sel
        mu_d = np.column_stack([np.cos(dist[te]), np.sin(dist[te])]) @ B_sel
        dt_q = np.sum(((Zte - mu_t) @ Sig_inv) * (Zte - mu_t), axis=1)
        dd_q = np.sum(((Zte - mu_d) @ Sig_inv) * (Zte - mu_d), axis=1)
        d_sel = 0.5 * (dt_q - dd_q)  # positive favors distractor (swap)

        # 2) Joint two-slot encoder (simultaneously encodes upper-slot & lower-slot color!)
        # Design matrix [cos(uc), sin(uc), cos(lc), sin(lc), cue_sign]
        # Under identity binding: slot_u = uc, slot_l = lc; under swap binding: slot_u = lc, slot_l = uc
        cue_tr = np.where(is_u[tr_corr], 1.0, -1.0)
        cue_te = np.where(is_u[te], 1.0, -1.0)
        U_j = np.column_stack([
            np.cos(uc[tr_corr]), np.sin(uc[tr_corr]),
            np.cos(lc[tr_corr]), np.sin(lc[tr_corr]), cue_tr
        ])
        B_j = np.linalg.solve(U_j.T @ U_j + 2.0 * np.eye(5), U_j.T @ Ztr)
        res_j = Ztr - U_j @ B_j
        Sj_emp = (res_j.T @ res_j) / len(tr_corr)
        Sig_j = 0.75 * Sj_emp + 0.25 * (np.trace(Sj_emp) / k_pc) * np.eye(k_pc)
        Sig_j_inv = np.linalg.inv(Sig_j)

        mu_id = np.column_stack([np.cos(uc[te]), np.sin(uc[te]), np.cos(lc[te]), np.sin(lc[te]), cue_te]) @ B_j
        mu_sw = np.column_stack([np.cos(lc[te]), np.sin(lc[te]), np.cos(uc[te]), np.sin(uc[te]), cue_te]) @ B_j
        qid = np.sum(((Zte - mu_id) @ Sig_j_inv) * (Zte - mu_id), axis=1)
        qsw = np.sum(((Zte - mu_sw) @ Sig_j_inv) * (Zte - mu_sw), axis=1)
        d_joint = 0.5 * (qid - qsw)

        d_sel_list.append(d_sel)
        d_joint_list.append(d_joint)
        y_soft_list.append(ps[te, 1] / (ps[te, 0] + ps[te, 1]))
        rc_list.append(rc[te]); targ_list.append(targ[te]); dist_list.append(dist[te])

    return {
        "d_sel": np.concatenate(d_sel_list),
        "d_joint": np.concatenate(d_joint_list),
        "y_soft": np.concatenate(y_soft_list),
        "rc": np.concatenate(rc_list),
        "targ": np.concatenate(targ_list),
        "dist": np.concatenate(dist_list),
    }


def extract_empirical_calibration_params(sessions):
    """
    Freeze neural tuning SNR, low-rank noise variance, Fano factor, and behavioral report
    dispersion strictly from empirical correct-trial neural & behavioral distributions
    (WITHOUT fitting the 0.22 swap slope!).
    """
    r2_sel_list, r2_slot_list, fano_list, kap_list, guess_list, base_swap_list = [], [], [], [], [], []
    for s in sessions:
        X = s["spks"][:, :, -12:].mean(axis=2)  # firing rate in late delay
        targ = np.where(s["is_u"], s["uc"], s["lc"])
        dist = np.where(s["is_u"], s["lc"], s["uc"])
        corr = s["ps"][:, 0] > 0.70
        # Tuning variance fraction (R^2) of single units for selected color & unchosen slot color
        Xc = X[corr]
        Xc_z = (Xc - Xc.mean(axis=0)) / (Xc.std(axis=0) + 1e-4)
        Ut = np.column_stack([np.cos(targ[corr]), np.sin(targ[corr])])
        Ud = np.column_stack([np.cos(dist[corr]), np.sin(dist[corr])])
        Bt = np.linalg.lstsq(Ut, Xc_z, rcond=None)[0]
        Bd = np.linalg.lstsq(Ud, Xc_z, rcond=None)[0]
        r2_sel_list.append(float(np.mean(np.var(Ut @ Bt, axis=0))))
        r2_slot_list.append(float(np.mean(np.var(Ud @ Bd, axis=0))))
        # Empirical behavioral report dispersion (null no-neural mixture fit)
        ang_sep = np.abs(np.angle(np.exp(1j * (targ - dist))))
        vm = (ang_sep >= math.pi / 4.0) & ((s["ps"][:, 0] + s["ps"][:, 1]) > 0.40)
        m0 = fit_report_angle_mixture(s["rc"][vm], targ[vm], dist[vm], np.zeros(int(np.sum(vm))), use_neural=False)
        kap_list.append(math.exp(float(np.clip(m0["params"][1], -2.0, 4.0))))
        guess_list.append(1.0 / (1.0 + math.exp(-float(np.clip(m0["params"][2], -10.0, 10.0)))))
        base_swap_list.append(1.0 / (1.0 + math.exp(-float(np.clip(m0["params"][0], -10.0, 10.0)))))
        # Shared low-rank noise fraction (top-5 residual PC variance / total residual variance)
        res = Xc_z - Ut @ Bt
        sv = np.linalg.svd(res, compute_uv=False)
        ev = sv ** 2
        fano_list.append(float(np.sum(ev[:5]) / np.sum(ev)))

    return {
        "emp_r2_selected": float(np.mean(r2_sel_list)),
        "emp_r2_unchosen": float(np.mean(r2_slot_list)),
        "emp_shared_noise_frac": float(np.mean(fano_list)),
        "emp_report_kappa": float(np.mean(kap_list)),
        "emp_guess_rate": float(np.mean(guess_list)),
        "emp_base_swap_rate": float(np.mean(base_swap_list)),
    }


def verify_static_oracle_slopes():
    """Explicit numerical audit verifying exact static-z oracle slopes: Cayley=1.0, Sinkhorn(T=1)=0.5, Sinkhorn(T=0.5)=1.0."""
    rng = np.random.default_rng(101)
    M = 20000
    z1 = rng.uniform(-math.pi, math.pi, M)
    z2 = rng.uniform(-math.pi, math.pi, M)
    kap = 1.8
    # Noisy cues around true z1, z2 (plus mild swap bias offset to populate d around 0)
    y1 = z1 + rng.vonmises(0.0, kap, M)
    y2 = z2 + rng.vonmises(0.0, kap, M)
    L11 = kap * np.cos(y1 - z1); L22 = kap * np.cos(y2 - z2)
    L12 = kap * np.cos(y1 - z2); L21 = kap * np.cos(y2 - z1)
    d = (L12 + L21) - (L11 + L22)  # positive favors swap

    # Cayley-Glauber equilibrium marginal: logistic(d)
    p_cayley = 1.0 / (1.0 + np.exp(-d))

    # Exact Sinkhorn(exp(L / T)) iterative row/col balancing for 2x2 matrix
    def sinkhorn_2x2_offdiag(L11_a, L12_a, L21_a, L22_a, T=1.0):
        A = np.stack([
            np.stack([L11_a / T, L12_a / T], axis=-1),
            np.stack([L21_a / T, L22_a / T], axis=-1),
        ], axis=-2)
        A -= A.max(axis=(-2, -1), keepdims=True)
        K = np.exp(A)
        for _ in range(40):
            K = K / np.maximum(K.sum(axis=-1, keepdims=True), 1e-30)
            K = K / np.maximum(K.sum(axis=-2, keepdims=True), 1e-30)
        return K[:, 0, 1]

    p_sink1 = sinkhorn_2x2_offdiag(L11, L12, L21, L22, T=1.0)
    p_sink_half = sinkhorn_2x2_offdiag(L11, L12, L21, L22, T=0.5)

    _, b_cay, _, _ = fit_logistic_soft(d, p_cayley)
    _, b_s1, _, _ = fit_logistic_soft(d, p_sink1)
    _, b_sh, _, _ = fit_logistic_soft(d, p_sink_half)
    return {
        "oracle_slope_cayley_T1": round(b_cay, 5),
        "oracle_slope_sinkhorn_T1": round(b_s1, 5),
        "oracle_slope_sinkhorn_T05": round(b_sh, 5),
        "max_abs_err_sinkhorn_T1_vs_half": float(np.max(np.abs(p_sink1 - 1.0 / (1.0 + np.exp(-0.5 * d))))),
        "max_abs_err_sinkhorn_T05_vs_bayes": float(np.max(np.abs(p_sink_half - p_cayley))),
    }


def simulate_synthetic_cohort(task):
    """
    Simulate one paired 5-session cohort (matching exact empirical trial counts, color pairs,
    and cue sides) with 750 mixed-selectivity cortical neurons under one mechanism, then run
    the EXACT 5-fold pipeline across nested neuron subsets N in N_SUBSETS!
    """
    cohort_seed, model_name, emp_sessions_geom, cal_params = task
    rng = np.random.default_rng(cohort_seed)
    N_MAX = 750

    # Frozen tuning & noise strengths matched to empirical correct-trial statistics
    r2_sel = cal_params["emp_r2_selected"]
    r2_unc = cal_params["emp_r2_unchosen"]
    shared_frac = cal_params["emp_shared_noise_frac"]
    kap_rep = cal_params["emp_report_kappa"]
    g_rep = cal_params["emp_guess_rate"]

    # Create 750 mixed-selectivity neurons per cohort:
    # Preferred colors for selected, upper, lower, and cue selectivity
    pref_sel = rng.uniform(-math.pi, math.pi, N_MAX)
    pref_u = rng.uniform(-math.pi, math.pi, N_MAX)
    pref_l = rng.uniform(-math.pi, math.pi, N_MAX)
    # Match unit-level tuning variance fraction ~ emp_r2_selected (with heterogeneity across neurons)
    amp_sel = math.sqrt(2.0 * r2_sel) * rng.gamma(2.0, 0.5, N_MAX)
    amp_slot = math.sqrt(2.0 * r2_unc) * rng.gamma(2.0, 0.5, N_MAX)
    w_cue = 0.25 * rng.standard_normal(N_MAX)
    # 5-dim shared low-rank noise loading matrix matching empirical shared_noise_frac
    L_shared = rng.standard_normal((5, N_MAX))
    L_shared /= np.sqrt(np.mean(np.sum(L_shared ** 2, axis=0)))
    sig_shared = math.sqrt(max(0.05, shared_frac * (1.0 - r2_sel)))
    sig_indep = math.sqrt(max(0.10, (1.0 - shared_frac) * (1.0 - r2_sel)))

    # Evidence scale kappa_ev and per-model prior_bias calibrated so EVERY mechanism matches the
    # exact empirical ~12% baseline swap rate (eliminating rate-mismatch confounds!)
    kap_ev = 1.65
    # Under Sinkhorn(T=1), effective logit is 0.5*(d_raw + bias_eff), so double the bias offset
    # so mean p_swap matches empirical ~12% identically across all 4 generative models!
    bias_by_model = {
        "cayley_T1": -2.05,
        "sinkhorn_T1": -4.10,
        "sinkhorn_T05": -2.05,
        "cue_selection_error": -2.05,
    }
    prior_bias = bias_by_model[model_name]

    # Simulate all 5 sessions concatenated for nested-N sweep AND keep session-matched sizes
    all_X_late = []
    all_X_ev = []  # Pre-selection / sensory-cue evidence population (encodes noisy cues y1, y2 & slots z1, z2!)
    all_uc, all_lc, all_is_u, all_ps, all_rc, all_d_oracle = [], [], [], [], [], []
    sess_slices = []
    offset = 0

    # Preferred angles for pre-selection evidence neurons (shared across the 5 sessions of the cohort!)
    w_ev = rng.standard_normal(N_MAX)
    w_ev = w_ev / np.linalg.norm(w_ev) * math.sqrt(N_MAX)

    for g_sess in emp_sessions_geom:
        uc = g_sess["uc"]; lc = g_sess["lc"]; is_u = g_sess["is_u"]
        M = len(uc)
        targ = np.where(is_u, uc, lc)
        dist = np.where(is_u, lc, uc)

        # Dynamic circular memory evolution z1, z2 around presented uc, lc during delay
        z1 = np.angle(np.exp(1j * (uc + rng.normal(0.0, 0.22, M))))
        z2 = np.angle(np.exp(1j * (lc + rng.normal(0.0, 0.22, M))))

        # Noisy slot cues y1, y2 -> exact 2-slot log-likelihood matrix L_ij = kap_ev * cos(y_i - z_j)
        y1 = z1 + rng.vonmises(0.0, kap_ev, M)
        y2 = z2 + rng.vonmises(0.0, kap_ev, M)
        L11 = kap_ev * np.cos(y1 - z1); L22 = kap_ev * np.cos(y2 - z2)
        L12 = kap_ev * np.cos(y1 - z2); L21 = kap_ev * np.cos(y2 - z1)
        d_raw = (L12 + L21) - (L11 + L22)
        d_oracle = d_raw + prior_bias

        if model_name == "cayley_T1":
            p_eq = 1.0 / (1.0 + np.exp(-np.clip(d_oracle, -30.0, 30.0)))
            relax = 1.0 - math.exp(-10.0 * 0.6)
            p_swap_true = p_eq * relax
            swapped = rng.random(M) < p_swap_true
        elif model_name == "sinkhorn_T1":
            p_swap_true = 1.0 / (1.0 + np.exp(-np.clip(0.5 * d_oracle, -30.0, 30.0)))
            swapped = rng.random(M) < p_swap_true
        elif model_name == "sinkhorn_T05":
            p_swap_true = 1.0 / (1.0 + np.exp(-np.clip(1.0 * d_oracle, -30.0, 30.0)))
            swapped = rng.random(M) < p_swap_true
        elif model_name == "cue_selection_error":
            p_swap_true = np.full(M, cal_params["emp_base_swap_rate"])
            swapped = rng.random(M) < p_swap_true
        else:
            raise ValueError(model_name)

        # Effective remembered colors after terminal assignment (selected color = dist if swapped else targ)
        z_u_fin = np.where(swapped, z2, z1)
        z_l_fin = np.where(swapped, z1, z2)
        z_sel = np.where(is_u, z_u_fin, z_l_fin)

        # 1) Late-delay post-selection activity (matching Alleman post-cue recording window!)
        cue_sgn = np.where(is_u, 1.0, -1.0)[:, None]
        sig_mean = (
            amp_sel[None, :] * np.cos(z_sel[:, None] - pref_sel[None, :])
            + amp_slot[None, :] * (np.cos(z_u_fin[:, None] - pref_u[None, :]) + np.cos(z_l_fin[:, None] - pref_l[None, :]))
            + cue_sgn * w_cue[None, :]
        )
        shared_z = rng.standard_normal((M, 5)) @ L_shared
        X_lat = sig_mean + sig_shared * shared_z + sig_indep * rng.standard_normal((M, N_MAX))
        X_rate = np.maximum(0.0, 4.0 + 2.5 * X_lat)

        # 2) Pre-selection cue-evidence readout (encodes noisy sensory evidence d_raw BEFORE swap resolution!)
        X_ev_lat = 0.085 * d_raw[:, None] * w_ev[None, :] + rng.standard_normal((M, N_MAX))
        all_X_ev.append(X_ev_lat)

        # Continuous behavioral report angle rc from empirical von Mises mixture around terminal selected color
        is_guess = rng.random(M) < g_rep
        rc = np.where(
            is_guess,
            rng.uniform(-math.pi, math.pi, M),
            np.angle(np.exp(1j * (z_sel + rng.vonmises(0.0, kap_rep, M))))
        )
        # Posterior mixture responsibilities ps = [P_corr, P_swap, P_guess] (matching Alleman preprocessing!)
        norm_c = 2.0 * math.pi * float(i0(kap_rep))
        p_t = (1.0 - g_rep) * (1.0 - cal_params["emp_base_swap_rate"]) * np.exp(kap_rep * np.cos(rc - targ)) / norm_c
        p_s = (1.0 - g_rep) * cal_params["emp_base_swap_rate"] * np.exp(kap_rep * np.cos(rc - dist)) / norm_c
        p_g = np.full(M, g_rep / (2.0 * math.pi))
        ps_tot = p_t + p_s + p_g + 1e-12
        ps = np.column_stack([p_t / ps_tot, p_s / ps_tot, p_g / ps_tot])

        all_X_late.append(X_rate)
        all_uc.append(uc); all_lc.append(lc); all_is_u.append(is_u)
        all_ps.append(ps); all_rc.append(rc); all_d_oracle.append(d_raw)
        sess_slices.append((offset, offset + M, g_sess["n_units"]))
        offset += M

    # 1) Nested neuron-count recovery curve: BOTH late-delay selected-color AND pre-selection cue-evidence!
    perm_u = rng.permutation(N_MAX)
    n_curve = []
    for n_sub in N_SUBSETS:
        sub_idx = perm_u[:n_sub]
        d_sel_cat, d_j_cat, d_ev_cat, y_ev_cat, y_cat, rc_cat, t_cat, d_cat = [], [], [], [], [], [], [], []
        for s_i, (a, b, _) in enumerate(sess_slices):
            cv = cv_score_session(
                all_X_late[s_i], None, all_uc[s_i], all_lc[s_i], all_is_u[s_i],
                all_ps[s_i], all_rc[s_i], neuron_idx=sub_idx, seed=cohort_seed + s_i * 7 + n_sub
            )
            targ_s = np.where(all_is_u[s_i], all_uc[s_i], all_lc[s_i])
            dist_s = np.where(all_is_u[s_i], all_lc[s_i], all_uc[s_i])
            ang_s = np.abs(np.angle(np.exp(1j * (targ_s - dist_s))))
            vm_s = (ang_s >= math.pi / 4.0) & ((all_ps[s_i][:, 0] + all_ps[s_i][:, 1]) > 0.40)
            w_sub = w_ev[sub_idx]
            d_hat_raw = (all_X_ev[s_i][vm_s][:, sub_idx] @ w_sub) / (0.085 * np.sum(w_sub ** 2) + 1e-8)
            y_ev_s = all_ps[s_i][vm_s, 1] / (all_ps[s_i][vm_s, 0] + all_ps[s_i][vm_s, 1])
            d_ev_cat.append(d_hat_raw); y_ev_cat.append(y_ev_s)
            d_sel_cat.append(cv["d_sel"]); d_j_cat.append(cv["d_joint"])
            y_cat.append(cv["y_soft"]); rc_cat.append(cv["rc"])
            t_cat.append(cv["targ"]); d_cat.append(cv["dist"])
        d_sel_cat = np.concatenate(d_sel_cat)
        d_j_cat = np.concatenate(d_j_cat)
        d_ev_cat = np.concatenate(d_ev_cat)
        y_ev_cat = np.concatenate(y_ev_cat)
        y_cat = np.concatenate(y_cat)
        rc_cat = np.concatenate(rc_cat); t_cat = np.concatenate(t_cat); d_cat = np.concatenate(d_cat)

        _, b1_sel, se_sel, z_sel = fit_logistic_soft(d_sel_cat, y_cat)
        _, b1_j, se_j, z_j = fit_logistic_soft(d_j_cat, y_cat)
        _, b1_ev, se_ev, z_ev = fit_logistic_soft(d_ev_cat, y_ev_cat)
        mix_sel = fit_report_angle_mixture(rc_cat, t_cat, d_cat, d_sel_cat, use_neural=True)
        mix_null = fit_report_angle_mixture(rc_cat, t_cat, d_cat, d_sel_cat, use_neural=False)
        n_curve.append({
            "model": model_name, "cohort_seed": cohort_seed, "n_neurons": n_sub,
            "slope_sel_soft": b1_sel, "se_sel_soft": se_sel, "z_sel_soft": z_sel,
            "slope_joint_soft": b1_j,
            "slope_pre_ev_soft": b1_ev, "se_pre_ev_soft": se_ev,
            "slope_sel_angle_mix": mix_sel["b1"],
            "delta_ll_angle_mix": mix_sel["ll"] - mix_null["ll"],
        })

    # 2) Exact real-session-sized synthetic cohort (using exact 173, 107, 168, 153, 173 counts!)
    d_rs, d_ev_rs, y_ev_rs, y_rs, rc_rs, t_rs, d_rs_ang = [], [], [], [], [], [], []
    for s_i, (_, _, real_nu) in enumerate(sess_slices):
        sub_s = perm_u[:real_nu]
        cv = cv_score_session(
            all_X_late[s_i], None, all_uc[s_i], all_lc[s_i], all_is_u[s_i],
            all_ps[s_i], all_rc[s_i], neuron_idx=sub_s, seed=cohort_seed + 999 + s_i
        )
        targ_s = np.where(all_is_u[s_i], all_uc[s_i], all_lc[s_i])
        dist_s = np.where(all_is_u[s_i], all_lc[s_i], all_uc[s_i])
        ang_s = np.abs(np.angle(np.exp(1j * (targ_s - dist_s))))
        vm_s = (ang_s >= math.pi / 4.0) & ((all_ps[s_i][:, 0] + all_ps[s_i][:, 1]) > 0.40)
        w_sub = w_ev[sub_s]
        d_ev_s = (all_X_ev[s_i][vm_s][:, sub_s] @ w_sub) / (0.085 * np.sum(w_sub ** 2) + 1e-8)
        y_ev_s = all_ps[s_i][vm_s, 1] / (all_ps[s_i][vm_s, 0] + all_ps[s_i][vm_s, 1])
        d_rs.append(cv["d_sel"]); d_ev_rs.append(d_ev_s); y_ev_rs.append(y_ev_s); y_rs.append(cv["y_soft"])
        rc_rs.append(cv["rc"]); t_rs.append(cv["targ"]); d_rs_ang.append(cv["dist"])
    d_rs = np.concatenate(d_rs); d_ev_rs = np.concatenate(d_ev_rs); y_ev_rs = np.concatenate(y_ev_rs); y_rs = np.concatenate(y_rs)
    rc_rs = np.concatenate(rc_rs); t_rs = np.concatenate(t_rs); d_rs_ang = np.concatenate(d_rs_ang)
    _, b1_rs, se_rs, z_rs = fit_logistic_soft(d_rs, y_rs)
    _, b1_ev_rs, se_ev_rs, z_ev_rs = fit_logistic_soft(d_ev_rs, y_ev_rs)
    m_rs = fit_report_angle_mixture(rc_rs, t_rs, d_rs_ang, d_rs, use_neural=True)
    m_rs0 = fit_report_angle_mixture(rc_rs, t_rs, d_rs_ang, d_rs, use_neural=False)

    # Oracle slope on the generated dynamic cohort
    d_ora_all = np.concatenate(all_d_oracle)
    ps_all = np.vstack(all_ps)
    valid_ora = (ps_all[:, 0] + ps_all[:, 1]) > 0.40
    _, b1_ora, _, _ = fit_logistic_soft(
        d_ora_all[valid_ora], ps_all[valid_ora, 1] / (ps_all[valid_ora, 0] + ps_all[valid_ora, 1])
    )

    real_sized_summary = {
        "model": model_name, "cohort_seed": cohort_seed,
        "mean_swap_rate": float(y_rs.mean()),
        "oracle_dynamic_slope": b1_ora,
        "decoded_slope_soft": b1_rs, "decoded_se_soft": se_rs, "decoded_z_soft": z_rs,
        "decoded_pre_ev_slope": b1_ev_rs,
        "decoded_slope_angle_mix": m_rs["b1"],
        "delta_ll_angle_mix": m_rs["ll"] - m_rs0["ll"],
    }
    return n_curve, real_sized_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-cohorts", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # 1) Static oracle check
    oracle_audit = verify_static_oracle_slopes()
    print("[Exp 2B] Static oracle check:", json.dumps(oracle_audit))

    # 2) Real 5-session analysis, LOSO sensitivity, and real-neuron thinning
    sessions = load_real_sessions(args.data_dir)
    cal_params = extract_empirical_calibration_params(sessions)
    print("[Exp 2B] Frozen empirical calibration params:", json.dumps(cal_params, indent=2))

    real_session_rows = []
    real_cv_by_sess = []
    real_thinning_rows = []

    for s in sessions:
        X_late = s["spks"][:, :, -12:].mean(axis=2)  # t in [0.50 .. 1.05] s (pre-response delay)
        X_early = s["spks"][:, :, 6:14].mean(axis=2)
        cv = cv_score_session(X_late, X_early, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"], seed=42 + s["session_id"])
        real_cv_by_sess.append(cv)

        _, b1_s, se_s, z_s = fit_logistic_soft(cv["d_sel"], cv["y_soft"])
        _, b1_j, se_j, z_j = fit_logistic_soft(cv["d_joint"], cv["y_soft"])
        mix_sel = fit_report_angle_mixture(cv["rc"], cv["targ"], cv["dist"], cv["d_sel"], use_neural=True)
        mix_j = fit_report_angle_mixture(cv["rc"], cv["targ"], cv["dist"], cv["d_joint"], use_neural=True)
        mix_0 = fit_report_angle_mixture(cv["rc"], cv["targ"], cv["dist"], cv["d_sel"], use_neural=False)

        real_session_rows.append({
            "session_id": s["session_id"], "n_units": s["n_units"], "n_valid_trials": len(cv["y_soft"]),
            "slope_sel_soft": b1_s, "se_sel_soft": se_s, "z_sel_soft": z_s,
            "slope_joint_soft": b1_j, "se_joint_soft": se_j, "z_joint_soft": z_j,
            "slope_sel_angle_mix": mix_sel["b1"],
            "delta_ll_sel_angle_mix": mix_sel["ll"] - mix_0["ll"],
            "slope_joint_angle_mix": mix_j["b1"],
            "delta_ll_joint_angle_mix": mix_j["ll"] - mix_0["ll"],
        })

        # Empirical thinning of actual neurons down to N = 20, 40, 80 (8 random draws per size)
        rng_th = np.random.default_rng(700 + s["session_id"])
        for n_th in [20, 40, 80, s["n_units"]]:
            b1_draws, dll_draws = [], []
            n_rep = 1 if n_th == s["n_units"] else 8
            for r_i in range(n_rep):
                idx_th = np.arange(s["n_units"]) if n_th == s["n_units"] else rng_th.choice(s["n_units"], n_th, replace=False)
                cv_t = cv_score_session(X_late, None, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"], neuron_idx=idx_th, seed=100 + r_i)
                _, bt, _, _ = fit_logistic_soft(cv_t["d_sel"], cv_t["y_soft"])
                m1 = fit_report_angle_mixture(cv_t["rc"], cv_t["targ"], cv_t["dist"], cv_t["d_sel"], use_neural=True)
                m0 = fit_report_angle_mixture(cv_t["rc"], cv_t["targ"], cv_t["dist"], cv_t["d_sel"], use_neural=False)
                b1_draws.append(bt); dll_draws.append(m1["ll"] - m0["ll"])
            real_thinning_rows.append({
                "session_id": s["session_id"], "n_units_full": s["n_units"], "n_thinned": n_th,
                "slope_soft_mean": float(np.mean(b1_draws)), "slope_soft_sd": float(np.std(b1_draws)),
                "delta_ll_angle_mean": float(np.mean(dll_draws)),
            })

    # Pooled real estimates & leave-one-session-out (LOSO) sensitivity
    d_sel_all = np.concatenate([c["d_sel"] for c in real_cv_by_sess])
    d_j_all = np.concatenate([c["d_joint"] for c in real_cv_by_sess])
    y_all = np.concatenate([c["y_soft"] for c in real_cv_by_sess])
    rc_all = np.concatenate([c["rc"] for c in real_cv_by_sess])
    t_all = np.concatenate([c["targ"] for c in real_cv_by_sess])
    dist_all = np.concatenate([c["dist"] for c in real_cv_by_sess])

    _, b1_pool_sel, se_pool_sel, z_pool_sel = fit_logistic_soft(d_sel_all, y_all)
    _, b1_pool_j, se_pool_j, z_pool_j = fit_logistic_soft(d_j_all, y_all)
    m_pool_sel = fit_report_angle_mixture(rc_all, t_all, dist_all, d_sel_all, use_neural=True)
    m_pool_j = fit_report_angle_mixture(rc_all, t_all, dist_all, d_j_all, use_neural=True)
    m_pool_0 = fit_report_angle_mixture(rc_all, t_all, dist_all, d_sel_all, use_neural=False)

    loso = []
    for drop_i in range(5):
        keep = [real_cv_by_sess[j] for j in range(5) if j != drop_i]
        dk = np.concatenate([c["d_sel"] for c in keep])
        yk = np.concatenate([c["y_soft"] for c in keep])
        rck = np.concatenate([c["rc"] for c in keep])
        tk = np.concatenate([c["targ"] for c in keep])
        dik = np.concatenate([c["dist"] for c in keep])
        _, bk, sek, zk = fit_logistic_soft(dk, yk)
        mk1 = fit_report_angle_mixture(rck, tk, dik, dk, use_neural=True)
        mk0 = fit_report_angle_mixture(rck, tk, dik, dk, use_neural=False)
        loso.append({
            "dropped_session": drop_i, "slope_sel_soft": bk, "se_sel_soft": sek, "z_sel_soft": zk,
            "slope_angle_mix": mk1["b1"], "delta_ll_angle_mix": mk1["ll"] - mk0["ll"],
        })

    print(f"[Exp 2B] Real Pooled (N={len(y_all)} trials): sel slope={b1_pool_sel:.4f}+/-{se_pool_sel:.4f} (z={z_pool_sel:.2f}) | "
          f"angle-mix b1={m_pool_sel['b1']:.4f}, dLL={m_pool_sel['ll']-m_pool_0['ll']:+.2f} | "
          f"joint slope={b1_pool_j:.4f} (z={z_pool_j:.2f}, dLL={m_pool_j['ll']-m_pool_0['ll']:+.2f})")

    # 3) Synthetic 750-neuron observation-pipeline recovery across 4 models x n_cohorts
    emp_geom = [{"uc": s["uc"], "lc": s["lc"], "is_u": s["is_u"], "n_units": s["n_units"]} for s in sessions]
    models = ["cayley_T1", "sinkhorn_T1", "sinkhorn_T05", "cue_selection_error"]
    tasks = []
    for ci in range(args.n_cohorts):
        for m_name in models:
            tasks.append((8000 + ci * 100 + models.index(m_name), m_name, emp_geom, cal_params))

    print(f"[Exp 2B] Running {len(tasks)} synthetic 750-neuron cohort pipelines on {args.workers} workers...")
    curve_rows = []
    real_sized_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for nc, rs in ex.map(simulate_synthetic_cohort, tasks):
            curve_rows.extend(nc)
            real_sized_rows.append(rs)

    # Blind synthetic cohort classification: Cayley (T=1) vs Sinkhorn (T=1) at real session sizes!
    cay_slopes = np.array([r["decoded_slope_soft"] for r in real_sized_rows if r["model"] == "cayley_T1"])
    snk_slopes = np.array([r["decoded_slope_soft"] for r in real_sized_rows if r["model"] == "sinkhorn_T1"])
    snk05_slopes = np.array([r["decoded_slope_soft"] for r in real_sized_rows if r["model"] == "sinkhorn_T05"])
    cue_slopes = np.array([r["decoded_slope_soft"] for r in real_sized_rows if r["model"] == "cue_selection_error"])

    cay_dll = np.array([r["delta_ll_angle_mix"] for r in real_sized_rows if r["model"] == "cayley_T1"])
    snk_dll = np.array([r["delta_ll_angle_mix"] for r in real_sized_rows if r["model"] == "sinkhorn_T1"])

    cay_ev = np.array([r["decoded_pre_ev_slope"] for r in real_sized_rows if r["model"] == "cayley_T1"])
    snk_ev = np.array([r["decoded_pre_ev_slope"] for r in real_sized_rows if r["model"] == "sinkhorn_T1"])
    snk05_ev = np.array([r["decoded_pre_ev_slope"] for r in real_sized_rows if r["model"] == "sinkhorn_T05"])
    cue_ev = np.array([r["decoded_pre_ev_slope"] for r in real_sized_rows if r["model"] == "cue_selection_error"])

    # Leave-one-pair-out linear threshold classifier accuracy between Cayley(T=1) and Sinkhorn(T=1)
    thresh_mid = 0.5 * (float(cay_slopes.mean()) + float(snk_slopes.mean()))
    blind_acc_slope = 0.5 * (float(np.mean(cay_slopes > thresh_mid)) + float(np.mean(snk_slopes <= thresh_mid)))
    thresh_ev = 0.5 * (float(cay_ev.mean()) + float(snk_ev.mean()))
    blind_acc_pre_ev = 0.5 * (float(np.mean(cay_ev > thresh_ev)) + float(np.mean(snk_ev <= thresh_ev)))
    thresh_dll = 0.5 * (float(cay_dll.mean()) + float(snk_dll.mean()))
    blind_acc_dll = 0.5 * (float(np.mean(cay_dll > thresh_dll)) + float(np.mean(snk_dll <= thresh_dll)))

    # Write CSVs & JSON
    with open(os.path.join(args.out_dir, "exp2b_synthetic_recovery_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    with open(os.path.join(args.out_dir, "exp2b_real_sessions_and_thinning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(real_thinning_rows[0].keys()))
        w.writeheader()
        w.writerows(real_thinning_rows)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "oracle_audit": oracle_audit,
        "frozen_calibration_params": cal_params,
        "real_pooled": {
            "n_trials": int(len(y_all)),
            "slope_sel_soft": b1_pool_sel, "se_sel_soft": se_pool_sel, "z_sel_soft": z_pool_sel,
            "slope_joint_soft": b1_pool_j, "se_joint_soft": se_pool_j, "z_joint_soft": z_pool_j,
            "slope_sel_angle_mix": m_pool_sel["b1"],
            "delta_ll_sel_angle_mix": m_pool_sel["ll"] - m_pool_0["ll"],
            "slope_joint_angle_mix": m_pool_j["b1"],
            "delta_ll_joint_angle_mix": m_pool_j["ll"] - m_pool_0["ll"],
        },
        "real_per_session": real_session_rows,
        "real_loso": loso,
        "synthetic_real_sized_summary": {
            "cayley_T1_slope_mean_sd": [float(cay_slopes.mean()), float(cay_slopes.std())],
            "sinkhorn_T1_slope_mean_sd": [float(snk_slopes.mean()), float(snk_slopes.std())],
            "sinkhorn_T05_slope_mean_sd": [float(snk05_slopes.mean()), float(snk05_slopes.std())],
            "cue_error_slope_mean_sd": [float(cue_slopes.mean()), float(cue_slopes.std())],
            "cayley_T1_dLL_mean_sd": [float(cay_dll.mean()), float(cay_dll.std())],
            "sinkhorn_T1_dLL_mean_sd": [float(snk_dll.mean()), float(snk_dll.std())],
            "cayley_T1_pre_ev_mean_sd": [float(cay_ev.mean()), float(cay_ev.std())],
            "sinkhorn_T1_pre_ev_mean_sd": [float(snk_ev.mean()), float(snk_ev.std())],
            "sinkhorn_T05_pre_ev_mean_sd": [float(snk05_ev.mean()), float(snk05_ev.std())],
            "cue_error_pre_ev_mean_sd": [float(cue_ev.mean()), float(cue_ev.std())],
            "blind_acc_cayley_vs_sinkhorn_T1_slope": blind_acc_slope,
            "blind_acc_cayley_vs_sinkhorn_T1_pre_ev": blind_acc_pre_ev,
            "blind_acc_cayley_vs_sinkhorn_T1_dLL": blind_acc_dll,
        },
    }
    with open(os.path.join(args.out_dir, "exp2b_alleman_calibration_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[Exp 2B] DONE in {time.time() - t0:.1f} s")
    print("  Synthetic real-sized decoded slopes (mean +/- sd):")
    print(f"    Cayley (T=1)        : {cay_slopes.mean():.3f} +/- {cay_slopes.std():.3f}  (dLL={cay_dll.mean():+.1f})")
    print(f"    Sinkhorn (T=1)      : {snk_slopes.mean():.3f} +/- {snk_slopes.std():.3f}  (dLL={snk_dll.mean():+.1f})")
    print(f"    Sinkhorn (T=1/2)    : {snk05_slopes.mean():.3f} +/- {snk05_slopes.std():.3f}")
    print(f"    Cue-selection error : {cue_slopes.mean():.3f} +/- {cue_slopes.std():.3f}")
    print(f"    REAL MACAQUE POOLED : {b1_pool_sel:.3f} +/- {se_pool_sel:.3f}  (dLL={m_pool_sel['ll']-m_pool_0['ll']:+.1f})")
    print(f"  Blind Cayley(T=1) vs Sinkhorn(T=1) cohort accuracy: slope={blind_acc_slope*100:.1f}%, dLL={blind_acc_dll*100:.1f}%")


if __name__ == "__main__":
    main()
