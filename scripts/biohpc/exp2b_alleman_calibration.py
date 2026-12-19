#!/usr/bin/env python3
"""Experiment 2B. Alleman working memory calibration and cohort recovery.

Within-session five-fold neural scores feed both descriptive pooled behavior
fits and a leave-one-session-out test of the behavioral mixture. Simulations
use independent streams for rate calibration, rule development and blind
evaluation. Only the test cohorts contribute to the nested recovery curves.
"""

import argparse
import csv
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, i0
from scipy.stats import binomtest


N_SUBSETS = [20, 40, 80, 107, 153, 168, 173, 300, 500, 750]
MODELS = ("cayley_T1", "sinkhorn_T1", "sinkhorn_T05", "cue_selection_error")
READOUTS = {
    "slope": "decoded_slope_soft",
    "pre_ev": "decoded_pre_ev_slope",
    "pre_ev_supervised": "decoded_pre_ev_supervised_slope",
    "dLL": "delta_ll_angle_mix",
}
# Independent streams for the final separation-stratified protocol.
CALIBRATION_SEED = 60200
SPLIT_SEEDS = {"development": 60201, "test": 60202}
MIN_SEPARATION = math.pi / 4
MIN_NONGUESS = 0.40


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


def angle_log_likelihood(cos_t, cos_d, d_score, params):
    """Score fixed (intercept, [slope,] log kappa, guess logit) on any trials."""
    b0, log_kap, logit_g = params[0], params[-2], params[-1]
    b1 = params[1] if len(params) == 4 else 0.0
    kap = math.exp(np.clip(log_kap, -2.0, 4.0))
    g = expit(np.clip(logit_g, -10.0, 10.0))
    p_sw = expit(np.clip(b0 + b1 * d_score, -25.0, 25.0))
    norm_c = 2.0 * math.pi * float(i0(kap))
    vm_t = np.exp(kap * cos_t) / norm_c
    vm_d = np.exp(kap * cos_d) / norm_c
    lik = (1.0 - g) * ((1.0 - p_sw) * vm_t + p_sw * vm_d) + g / (2.0 * math.pi)
    return float(np.sum(np.log(np.maximum(lik, 1e-30))))


def fit_report_angle_mixture(rc, targ, dist, d_score, use_neural=True):
    """Fit a logistic target/distractor von Mises mixture plus a uniform guess."""
    cos_t, cos_d = np.cos(rc - targ), np.cos(rc - dist)

    def nll(params):
        return -angle_log_likelihood(cos_t, cos_d, d_score, params)

    init = [-2.0, 0.15, math.log(5.0), -1.5] if use_neural else [-2.0, math.log(5.0), -1.5]
    res = minimize(nll, init, method="BFGS")
    return {
        "ll": -float(res.fun), "params": res.x.tolist(),
        "b0": float(res.x[0]), "b1": float(res.x[1]) if use_neural else 0.0,
        "kappa": math.exp(float(np.clip(res.x[-2], -2.0, 4.0))),
        "guess": float(expit(np.clip(res.x[-1], -10.0, 10.0))),
    }


def circular_distance(uc, lc):
    # Avoid rounding exact pi/4 ties down by one ulp in angle(exp(i * delta)).
    delta = np.abs(uc - lc) % math.tau
    return np.minimum(delta, math.tau - delta)


def trial_mask(uc, lc, ps):
    separation = circular_distance(uc, lc)
    nonguess = (ps[:, 0] + ps[:, 1]) > MIN_NONGUESS
    return (separation >= MIN_SEPARATION) & nonguess


def trial_counts(s):
    uc, lc, ps = s["uc"], s["lc"], s["ps"]
    valid = trial_mask(uc, lc, ps)
    nonguess = (ps[:, 0] + ps[:, 1]) > MIN_NONGUESS
    legacy = (np.abs(np.angle(np.exp(1j * (uc - lc)))) >= MIN_SEPARATION) & nonguess
    separation = circular_distance(uc, lc)
    ties = (separation == MIN_SEPARATION) & nonguess
    return {
        "n_trials": len(uc),
        "n_pass_separation": int((separation >= MIN_SEPARATION).sum()),
        "n_pass_nonguess": int(nonguess.sum()),
        "n_valid_trials": int(valid.sum()),
        "n_valid_excluding_exact_ties": int((valid & ~ties).sum()),
        "exact_tie_indices": np.flatnonzero(ties).tolist(),
        "n_legacy_trig_this_platform": int(legacy.sum()),
        "legacy_disagreement_indices": np.flatnonzero(valid != legacy).tolist(),
    }


def fold_pcs(X, tr, te):
    """Fit all centering, scaling and PCA on the same training trials for each population."""
    k = min(20, len(tr) - 1, X.shape[1] - 1)
    if k < 1:
        raise ValueError("Need at least two training trials and two units per fold")
    mu = X[tr].mean(axis=0)
    sd = X[tr].std(axis=0) + 1e-4
    train = (X[tr] - mu) / sd
    center = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train - center, full_matrices=False)
    return (train - center) @ vt[:k].T, ((X[te] - mu) / sd - center) @ vt[:k].T


def ridge_prediction(train, test, train_target):
    """Unit ridge penalty on centered training PCs, unpenalized intercept."""
    mean = train_target.mean()
    weights = np.linalg.solve(train.T @ train + np.eye(train.shape[1]), train.T @ (train_target - mean))
    return mean + test @ weights


def cv_score_session(X_late, X_early, uc, lc, is_u, ps, rc, neuron_idx=None, seed=42,
                     supervised_evidence=None):
    """Score both populations on the same five folds, in identical held-out trial order."""
    rng = np.random.default_rng(seed)
    targ = np.where(is_u, uc, lc)
    dist = np.where(is_u, lc, uc)
    valid = trial_mask(uc, lc, ps)

    X_l = X_late[:, neuron_idx] if neuron_idx is not None else X_late
    X_e = X_early[:, neuron_idx] if (X_early is not None and neuron_idx is not None) else X_early

    v_idx = np.where(valid)[0]
    folds = np.array_split(rng.permutation(v_idx), 5)

    scores = {"d_sel": [], "d_joint": []}
    if X_e is not None:
        scores["d_pre_ev"] = []
        if supervised_evidence is not None:
            scores["d_pre_ev_supervised"] = []
    for fi, te in enumerate(folds):
        tr = np.concatenate([folds[fj] for fj in range(5) if fj != fi])
        tr_corr = tr[ps[tr, 0] > 0.70]
        if len(tr_corr) < 25:
            tr_corr = tr[ps[tr, 0] > 0.50]

        Ztr, Zte = fold_pcs(X_l, tr_corr, te)
        k_pc = Ztr.shape[1]
        if X_e is not None:
            Etr, Ete = fold_pcs(X_e, tr_corr, te)
            similarity = np.cos(targ[tr_corr] - dist[tr_corr])
            scores["d_pre_ev"].append(ridge_prediction(Etr, Ete, similarity))
            if supervised_evidence is not None:
                # Simulation-only positive control. No latent labels enter the cue decoder.
                scores["d_pre_ev_supervised"].append(
                    ridge_prediction(Etr, Ete, supervised_evidence[tr_corr])
                )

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

        scores["d_sel"].append(d_sel)
        scores["d_joint"].append(d_joint)

    idx = np.concatenate(folds)
    return {
        **{key: np.concatenate(values) for key, values in scores.items()},
        "trial_idx": idx,
        "y_soft": ps[idx, 1] / (ps[idx, 0] + ps[idx, 1]),
        "rc": rc[idx], "targ": targ[idx], "dist": dist[idx],
    }


def extract_empirical_calibration_params(sessions):
    """Estimate tuning and shared noise on correct trials, and behavior with no neural covariates."""
    r2_sel_list, r2_slot_list, shared_list, kap_list, guess_list, base_swap_list = [], [], [], [], [], []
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
        vm = trial_mask(s["uc"], s["lc"], s["ps"])
        m0 = fit_report_angle_mixture(s["rc"][vm], targ[vm], dist[vm], np.zeros(int(vm.sum())), use_neural=False)
        kap_list.append(m0["kappa"])
        guess_list.append(m0["guess"])
        base_swap_list.append(float(expit(np.clip(m0["b0"], -10.0, 10.0))))
        # Shared low-rank noise fraction (top-5 residual PC variance / total residual variance)
        res = Xc_z - Ut @ Bt
        sv = np.linalg.svd(res, compute_uv=False)
        ev = sv ** 2
        shared_list.append(float(np.sum(ev[:5]) / np.sum(ev)))

    return {
        "emp_r2_selected": float(np.mean(r2_sel_list)),
        "emp_r2_unchosen": float(np.mean(r2_slot_list)),
        "emp_shared_noise_frac": float(np.mean(shared_list)),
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


def draw_memory_evidence(rng, uc, lc):
    """Draw the same noisy memory and two-slot cue evidence in calibration and evaluation."""
    kap = 1.65
    z1 = uc + rng.normal(0.0, 0.22, len(uc))
    z2 = lc + rng.normal(0.0, 0.22, len(lc))
    y1 = z1 + rng.vonmises(0.0, kap, len(uc))
    y2 = z2 + rng.vonmises(0.0, kap, len(lc))
    d_raw = kap * (np.cos(y1 - z2) + np.cos(y2 - z1) - np.cos(y1 - z1) - np.cos(y2 - z2))
    return z1, z2, d_raw


def swap_probability(model, evidence, bias):
    if model == "cue_selection_error":
        return np.broadcast_to(expit(bias), evidence.shape)
    if model == "cayley_T1":
        return (1.0 - math.exp(-10.0 * 0.6)) * expit(evidence + bias)
    if model == "sinkhorn_T1":
        return expit(0.5 * (evidence + bias))
    if model == "sinkhorn_T05":
        return expit(evidence + bias)
    raise ValueError(model)


def bisect_bias(model, evidence, uniforms, target):
    """Hold the Monte Carlo noise fixed so the realized count is monotone in bias."""
    lo, hi = -40.0, 40.0
    for _ in range(50):
        bias = (lo + hi) / 2
        swaps = uniforms < swap_probability(model, evidence, bias)
        if abs(swaps.sum() - target * len(swaps)) <= 0.5:
            return bias
        if swaps.mean() < target:
            lo = bias
        else:
            hi = bias
    raise ValueError(f"Could not calibrate {model} to {target}")


def calibrated_probability(model, evidence, separated, calibration):
    # Assignment may use presented colors, never the subsequent report or its posterior.
    bias = np.where(separated, calibration["prior_bias"], calibration["prior_bias_below_cutoff"])
    return swap_probability(model, evidence, bias)


def calibrate_swap_rates(geometry, target, n_trials=500_000):
    """Match the analyzed separation stratum and the full population independently of evaluation."""
    rng = np.random.default_rng(CALIBRATION_SEED)
    uc = np.concatenate([s["uc"] for s in geometry])
    lc = np.concatenate([s["lc"] for s in geometry])
    idx = rng.integers(len(uc), size=n_trials)
    _, _, evidence = draw_memory_evidence(rng, uc[idx], lc[idx])
    separated = circular_distance(uc[idx], lc[idx]) >= MIN_SEPARATION
    if not separated.any():
        raise ValueError("No separated trials for calibration")
    uniforms = rng.random(n_trials)
    results = {}
    for model in MODELS:
        # Close colors favor swaps. Matching only the pooled rate would leave a
        # rate difference in the separated trials used for every neural fit.
        if model == "cue_selection_error":
            # The cue-only control must stay independent of color similarity.
            bias = below = bisect_bias(model, evidence, uniforms, target)
        else:
            bias = bisect_bias(model, evidence[separated], uniforms[separated], target)
            below = bias
            if not separated.all():
                below = bisect_bias(model, evidence[~separated], uniforms[~separated], target)
        calibration = {"prior_bias": bias, "prior_bias_below_cutoff": below}
        prob = calibrated_probability(model, evidence, separated, calibration)
        swaps = uniforms < prob
        if max(abs(swaps.mean() - target), abs(swaps[separated].mean() - target)) > 0.005:
            raise ValueError(f"Calibration missed swap rate target for {model}")
        results[model] = {
            **calibration, "n_trials": n_trials, "n_swaps": int(swaps.sum()),
            "realized_swap_rate": float(swaps.mean()), "mean_swap_probability": float(prob.mean()),
            "n_separated_trials": int(separated.sum()), "n_separated_swaps": int(swaps[separated].sum()),
            "separated_swap_rate": float(swaps[separated].mean()),
        }
    return results


def generate_synthetic_sessions(rng, model, geometry, cal_params, calibration):
    """Generate both neural populations. Only the generator knows the encoding weights."""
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

    w_ev = rng.standard_normal(N_MAX)
    w_ev *= math.sqrt(N_MAX) / np.linalg.norm(w_ev)
    sessions = []
    for session in geometry:
        uc, lc, is_u = session["uc"], session["lc"], session["is_u"]
        M = len(uc)
        targ = np.where(is_u, uc, lc)
        dist = np.where(is_u, lc, uc)
        z1, z2, d_raw = draw_memory_evidence(rng, uc, lc)
        separated = circular_distance(uc, lc) >= MIN_SEPARATION
        swapped = rng.random(M) < calibrated_probability(model, d_raw, separated, calibration)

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

        sessions.append({
            **session, "X_late": X_rate, "X_early": X_ev_lat, "ps": ps, "rc": rc,
            "d_raw": d_raw, "swapped": swapped, "fold_seed": int(rng.integers(2**32)),
        })
    return sessions


def pool_scores(sessions):
    return {key: np.concatenate([s[key] for s in sessions]) for key in sessions[0] if key != "trial_idx"}


def synthetic_readouts(scores):
    """Measure slopes and descriptive pooled mixture fits on out-of-fold neural scores."""
    cv = pool_scores(scores)
    y = cv["y_soft"]
    _, slope, se, z = fit_logistic_soft(cv["d_sel"], y)
    _, joint, _, _ = fit_logistic_soft(cv["d_joint"], y)
    _, cue, cue_se, _ = fit_logistic_soft(cv["d_pre_ev"], y)
    _, supervised, supervised_se, _ = fit_logistic_soft(cv["d_pre_ev_supervised"], y)
    args = cv["rc"], cv["targ"], cv["dist"], cv["d_sel"]
    mix = fit_report_angle_mixture(*args)
    null = fit_report_angle_mixture(*args, use_neural=False)
    return {
        "slope_sel_soft": slope, "se_sel_soft": se, "z_sel_soft": z,
        "slope_joint_soft": joint, "slope_pre_ev_soft": cue, "se_pre_ev_soft": cue_se,
        "slope_pre_ev_supervised_soft": supervised, "se_pre_ev_supervised_soft": supervised_se,
        "slope_sel_angle_mix": mix["b1"], "delta_ll_angle_mix": mix["ll"] - null["ll"],
    }


def simulate_synthetic_cohort(task):
    seed, model, geometry, cal_params, calibration, curve_sizes = task
    rng = np.random.default_rng(seed)
    sessions = generate_synthetic_sessions(rng, model, geometry, cal_params, calibration)
    perm = rng.permutation(750)
    curves = {size: [] for size in curve_sizes}
    matched = []
    for s in sessions:
        for size in sorted(set(curve_sizes) | {s["n_units"]}):
            cv = cv_score_session(
                s["X_late"], s["X_early"], s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"],
                neuron_idx=perm[:size], seed=s["fold_seed"], supervised_evidence=s["d_raw"],
            )
            if size in curves:
                curves[size].append(cv)
            if size == s["n_units"]:
                matched.append(cv)

    info = {"model": model, "cohort_seed": seed}
    rows = [{**info, "n_neurons": n, **synthetic_readouts(scores)} for n, scores in curves.items()]
    stats = synthetic_readouts(matched)
    y = np.concatenate([c["y_soft"] for c in matched])
    oracle = np.concatenate([s["d_raw"][c["trial_idx"]] for s, c in zip(sessions, matched)])
    swapped = np.concatenate([s["swapped"] for s in sessions])
    retained = np.concatenate([s["swapped"][c["trial_idx"]] for s, c in zip(sessions, matched)])
    return rows, {
        **info, "n_trials": len(swapped), "n_swaps": int(swapped.sum()),
        "realized_swap_rate": float(swapped.mean()), "mean_swap_rate": float(y.mean()),
        "n_retained_trials": len(retained), "n_retained_swaps": int(retained.sum()),
        "oracle_dynamic_slope": fit_logistic_soft(oracle, y)[1],
        "decoded_slope_soft": stats["slope_sel_soft"], "decoded_se_soft": stats["se_sel_soft"],
        "decoded_z_soft": stats["z_sel_soft"], "decoded_joint_slope": stats["slope_joint_soft"],
        "decoded_pre_ev_slope": stats["slope_pre_ev_soft"],
        "decoded_pre_ev_supervised_slope": stats["slope_pre_ev_supervised_soft"],
        "decoded_slope_angle_mix": stats["slope_sel_angle_mix"],
        "delta_ll_angle_mix": stats["delta_ll_angle_mix"],
    }


def paired_values(rows, key):
    """Return one row per pair, Cayley first. Pair IDs are fixed before simulation."""
    columns = []
    for model in MODELS[:2]:
        column = sorted((r["pair_id"], r[key]) for r in rows if r["model"] == model)
        if [index for index, _ in column] != list(range(len(column))):
            raise ValueError("Missing or repeated pair ID")
        columns.append([value for _, value in column])
    values = np.asarray(columns, dtype=float).T
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid cohort scores for {key}")
    return values


def fit_rule(pairs):
    cayley, sinkhorn = pairs.mean(axis=0)
    return {"threshold": float((cayley + sinkhorn) / 2), "direction": 1 if cayley >= sinkhorn else -1}


def count_correct(rule, pairs):
    predict_cayley = rule["direction"] * (pairs - rule["threshold"]) > 0
    return int(predict_cayley[:, 0].sum() + (~predict_cayley[:, 1]).sum())


def develop_rules(development):
    rules = {}
    for name, key in READOUTS.items():
        pairs = paired_values(development, key)
        if len(pairs) < 2:
            raise ValueError("Leave-one-pair-out requires at least two development pairs")
        correct = 0
        for i in range(len(pairs)):
            fold_rule = fit_rule(np.delete(pairs, i, axis=0))
            correct += count_correct(fold_rule, pairs[i:i+1])
        rules[name] = {**fit_rule(pairs), "dev_lopo_accuracy": correct / pairs.size}
    return rules


def score_blind(rules, test):
    results = {}
    for name, key in READOUTS.items():
        pairs = paired_values(test, key)
        correct = count_correct(rules[name], pairs)
        ci = binomtest(correct, pairs.size).proportion_ci(confidence_level=0.95, method="exact")
        results[name] = {
            **rules[name], "correct": correct, "total": pairs.size, "accuracy": correct / pairs.size,
            "ci95_exact": [float(ci.low), float(ci.high)],
        }
    return results


def summarize_test(test, blind):
    """Keep the public summary keys, now computed on the independent test set."""
    summary = {}
    for model in MODELS:
        prefix = "cue_error" if model == "cue_selection_error" else model
        for name, key in READOUTS.items():
            values = [r[key] for r in test if r["model"] == model]
            summary[f"{prefix}_{name}_mean_sd"] = [float(np.mean(values)), float(np.std(values))]
    for name, result in blind.items():
        summary["blind_acc_cayley_vs_sinkhorn_T1_" + name] = result["accuracy"]
    return summary


def run_synthetic(geometry, params, n_dev, n_test, workers):
    target = params["emp_base_swap_rate"]
    calibrated = calibrate_swap_rates(geometry, target)
    cohorts, curves = {}, []
    used_seeds = {CALIBRATION_SEED}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split, count in (("development", n_dev), ("test", n_test)):
            stream = np.random.SeedSequence(SPLIT_SEEDS[split])
            seeds = stream.generate_state(count * len(MODELS)).tolist()
            if len(set(seeds)) != len(seeds) or used_seeds.intersection(seeds):
                raise ValueError("Cohort seeds must be unique across all models and splits")
            used_seeds.update(seeds)
            sizes = N_SUBSETS if split == "test" else ()
            tasks = [(seed, model, geometry, params, calibrated[model], sizes)
                     for seed, model in zip(seeds, MODELS * count)]
            print(f"[Exp 2B] Simulating {count} {split} cohorts per model...", flush=True)
            cohorts[split] = []
            for i, (rows, cohort) in enumerate(executor.map(simulate_synthetic_cohort, tasks)):
                curves.extend(rows)
                cohorts[split].append({"pair_id": i // len(MODELS), **cohort})
            if split == "development":
                # Fit both sign and midpoint before generating a single test cohort.
                rules = develop_rules(cohorts[split])

    blind = score_blind(rules, cohorts["test"])
    rates, retained_rates = {}, {}
    for split, samples in cohorts.items():
        rates[split] = {}
        retained_rates[split] = {}
        for model in MODELS:
            group = [r for r in samples if r["model"] == model]
            rates[split][model] = sum(r["n_swaps"] for r in group) / sum(r["n_trials"] for r in group)
            retained_rates[split][model] = (
                sum(r["n_retained_swaps"] for r in group) / sum(r["n_retained_trials"] for r in group)
            )
    return curves, {
        "swap_calibration": {"seed": CALIBRATION_SEED, "target_rate": target, "models": calibrated},
        "realized_swap_rates": rates,
        "retained_swap_rates": retained_rates,
        "synthetic_cohorts": cohorts,
        "blind_classification": blind,
        "synthetic_real_sized_summary": summarize_test(cohorts["test"], blind),
    }


def behavioral_loso(sessions):
    """Refit both neural alternatives and the null on the other sessions, then score once."""
    rows = []
    for i, test in enumerate(sessions):
        train = pool_scores(sessions[:i] + sessions[i+1:])
        args = train["rc"], train["targ"], train["dist"]
        models = {
            "null": fit_report_angle_mixture(*args, train["d_sel"], use_neural=False),
            "sel": fit_report_angle_mixture(*args, train["d_sel"]),
            "joint": fit_report_angle_mixture(*args, train["d_joint"]),
        }
        cos_t = np.cos(test["rc"] - test["targ"])
        cos_d = np.cos(test["rc"] - test["dist"])
        ll = {}
        for name, model in models.items():
            score = test["d_joint"] if name == "joint" else test["d_sel"]
            ll[name] = angle_log_likelihood(cos_t, cos_d, score, model["params"])
        _, slope, se, z = fit_logistic_soft(train["d_sel"], train["y_soft"])
        rows.append({
            "dropped_session": i, "n_train": len(train["rc"]), "n_heldout": len(test["rc"]),
            "slope_sel_soft": slope, "se_sel_soft": se, "z_sel_soft": z,
            "slope_angle_mix": models["sel"]["b1"],
            "delta_ll_angle_mix": models["sel"]["ll"] - models["null"]["ll"],
            "train_params": {name: model["params"] for name, model in models.items()},
            "heldout_ll": ll,
            "heldout_delta_ll_sel_angle_mix": ll["sel"] - ll["null"],
            "heldout_delta_ll_joint_angle_mix": ll["joint"] - ll["null"],
        })
    return rows


def describe_methods(n_dev, n_test):
    return {
        "trial_filter": "|wrap(uc-lc)| >= pi/4 and p_C + p_S > 0.40",
        "separation_radians": MIN_SEPARATION, "nonguess_cutoff": MIN_NONGUESS,
        "neural_cv": (
            "Five folds per session, identical trials for both populations. Fit standardization and up to "
            "20 PCs separately on training trials with p_C > 0.70 (p_C > 0.50 if fewer than 25). "
            "Subsets share the fold partition within each synthetic session."
        ),
        "late_delay": (
            "Last 12 bins. Ridge encoding of target color sine and cosine (penalty 1) or upper and "
            "lower color and cue side (penalty 2), with 25% spherical residual covariance shrinkage. "
            "The contrast is log likelihood of swap minus identity."
        ),
        "pre_ev": (
            "Primary observable cue decoder. Ridge (penalty 1, free intercept) predicts cos(uc-lc) "
            "from pre-selection PCs using only training colors. Real early activity uses bins [6,14). "
            "The synthetic population encodes latent d_raw along a random axis with additive Gaussian "
            "noise. The decoder has no access to that axis."
        ),
        "pre_ev_supervised": (
            "Simulation-only control with the same regression and folds, predicting latent d_raw "
            "from pre-selection PCs using training-fold d_raw labels."
        ),
        "behavior": (
            "Soft slopes regress p_S/(p_C+p_S) on out-of-fold scores. Pooled and per-session mixture "
            "gains fit and evaluate behavior on the same out-of-fold scores. real_loso.delta_ll_angle_mix "
            "is the historical four-session training gain. Held-out gains score the omitted session with "
            "all behavioral parameters frozen, including the null. Neural scores remain within-session "
            "out-of-fold. Parameters are intercept, slope (absent for null), log kappa and guess logit. "
            "For scoring, clip log kappa to [-2,4], guess logits to [-10,10] and swap logits to [-25,25]."
        ),
        "swap_calibration": (
            "Target is the mean session null-mixture swap probability conditional on a non-guess. "
            "Bisect biases on fixed independent memory noise and uniform draws with resampled empirical "
            "color pairs. Fit a constant bias on separated pairs and a second bias below pi/4 so "
            "both the analyzed geometry and the full simulation match the target. The cue-only control "
            "uses one bias across all pairs. No report is used to choose the bias. Realized rates "
            "count terminal swaps on all generated trials before report noise, "
            "guesses and filtering. The retained rates describe terminal swaps after trial filtering. "
            "The field mean_swap_rate is the filtered soft posterior mean."
        ),
        "n_dev_cohorts": n_dev, "n_test_cohorts": n_test, "split_seeds": SPLIT_SEEDS,
        "classification": (
            "Each split uses independent cohort seeds per mechanism. Fit the midpoint and direction on "
            "development only. Predict Cayley when direction * (value - threshold) > 0, else Sinkhorn. "
            "Leave-one-pair-out refits both on development excluding the indexed pair. The blind accuracy, "
            "two-sided 95% Clopper-Pearson interval, summary statistics and curves use test cohorts only."
        ),
        "classification_fields": READOUTS,
    }


def trial_reconciliation(rows):
    return {
        "historical_legacy": 1461, "historical_exp2b": 1467,
        "n_trials": sum(s["n_trials"] for s in rows),
        "n_inclusive": sum(s["n_valid_trials"] for s in rows),
        "n_excluding_exact_ties": sum(s["n_valid_excluding_exact_ties"] for s in rows),
        "n_legacy_trig_this_platform": sum(s["n_legacy_trig_this_platform"] for s in rows),
        "explanation": (
            "Both original scripts used the same thresholds and abs(angle(exp(i * delta))). "
            "On the released sessions six non-guess separations equal pi/4 exactly. The trigonometric "
            "round trip can round those ties down one ulp, reproducing the pilot's 1461 instead of "
            "1467. Fold seeds and PCA choices occur after filtering. Exp 2B now takes the smaller of "
            "the absolute difference modulo 2*pi and its complement, retaining equality without a "
            "tolerance. Session rows report zero-based ties and local trigonometric disagreements."
        ),
    }


def real_readouts(cv):
    y = cv["y_soft"]
    _, sel, se_sel, z_sel = fit_logistic_soft(cv["d_sel"], y)
    _, joint, se_joint, z_joint = fit_logistic_soft(cv["d_joint"], y)
    args = cv["rc"], cv["targ"], cv["dist"]
    mix_sel = fit_report_angle_mixture(*args, cv["d_sel"])
    mix_joint = fit_report_angle_mixture(*args, cv["d_joint"])
    null = fit_report_angle_mixture(*args, cv["d_sel"], use_neural=False)
    return {
        "slope_sel_soft": sel, "se_sel_soft": se_sel, "z_sel_soft": z_sel,
        "slope_joint_soft": joint, "se_joint_soft": se_joint, "z_joint_soft": z_joint,
        "slope_early_cue_soft": fit_logistic_soft(cv["d_pre_ev"], y)[1],
        "slope_sel_angle_mix": mix_sel["b1"],
        "delta_ll_sel_angle_mix": mix_sel["ll"] - null["ll"],
        "slope_joint_angle_mix": mix_joint["b1"],
        "delta_ll_joint_angle_mix": mix_joint["ll"] - null["ll"],
    }


def analyze_real(sessions):
    real_session_rows = []
    real_cv_by_sess = []
    real_thinning_rows = []

    for s in sessions:
        X_late = s["spks"][:, :, -12:].mean(axis=2)
        X_early = s["spks"][:, :, 6:14].mean(axis=2)
        cv = cv_score_session(X_late, X_early, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"],
                              seed=42 + s["session_id"])
        real_cv_by_sess.append(cv)
        real_session_rows.append({
            "session_id": s["session_id"], "n_units": s["n_units"],
            **trial_counts(s), **real_readouts(cv),
        })

        rng_th = np.random.default_rng(700 + s["session_id"])
        sizes = [n for n in (20, 40, 80) if n < s["n_units"]] + [s["n_units"]]
        for n_th in sizes:
            b1_draws, dll_draws = [], []
            n_rep = 1 if n_th == s["n_units"] else 8
            for r_i in range(n_rep):
                idx = None if n_th == s["n_units"] else rng_th.choice(s["n_units"], n_th, replace=False)
                cv_t = cv_score_session(X_late, None, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"],
                                        neuron_idx=idx, seed=100 + r_i)
                b1_draws.append(fit_logistic_soft(cv_t["d_sel"], cv_t["y_soft"])[1])
                args = cv_t["rc"], cv_t["targ"], cv_t["dist"], cv_t["d_sel"]
                m1 = fit_report_angle_mixture(*args)
                m0 = fit_report_angle_mixture(*args, use_neural=False)
                dll_draws.append(m1["ll"] - m0["ll"])
            real_thinning_rows.append({
                "session_id": s["session_id"], "n_units_full": s["n_units"], "n_thinned": n_th,
                "slope_soft_mean": float(np.mean(b1_draws)), "slope_soft_sd": float(np.std(b1_draws)),
                "delta_ll_angle_mean": float(np.mean(dll_draws)),
            })

    pooled = pool_scores(real_cv_by_sess)
    loso = behavioral_loso(real_cv_by_sess)
    return real_thinning_rows, {
        "trial_reconciliation": trial_reconciliation(real_session_rows),
        "real_pooled": {
            "n_trials": len(pooled["y_soft"]), **real_readouts(pooled),
            "loso_delta_ll_sel_angle_mix": sum(r["heldout_delta_ll_sel_angle_mix"] for r in loso),
            "loso_delta_ll_joint_angle_mix": sum(r["heldout_delta_ll_joint_angle_mix"] for r in loso),
        },
        "real_per_session": real_session_rows,
        "real_loso": loso,
    }


def run_experiment(sessions, out_dir, n_dev, n_test, workers):
    os.makedirs(out_dir, exist_ok=True)
    start = time.monotonic()
    oracle = verify_static_oracle_slopes()
    params = extract_empirical_calibration_params(sessions)
    print("[Exp 2B] Frozen empirical calibration params", json.dumps(params, indent=2), flush=True)
    thinning, real = analyze_real(sessions)
    print("[Exp 2B] Real pooled", json.dumps(real["real_pooled"], indent=2), flush=True)
    geometry = [{k: s[k] for k in ("uc", "lc", "is_u", "n_units")} for s in sessions]
    curves, synthetic = run_synthetic(geometry, params, n_dev, n_test, workers)

    for filename, rows in (("exp2b_synthetic_recovery_curves.csv", curves),
                           ("exp2b_real_sessions_and_thinning.csv", thinning)):
        with open(os.path.join(out_dir, filename), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "elapsed_s": round(time.monotonic() - start, 1),
        "methods": describe_methods(n_dev, n_test),
        "oracle_audit": oracle,
        "frozen_calibration_params": params,
        **real, **synthetic,
    }
    with open(os.path.join(out_dir, "exp2b_alleman_calibration_results.json"), "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print("[Exp 2B] Realized swap rates", synthetic["realized_swap_rates"])
    print("[Exp 2B] Blind cohort classification", json.dumps(synthetic["blind_classification"], indent=2))
    print(f"[Exp 2B] Done in {summary['elapsed_s']} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-cohorts", type=int, default=24, help="Default per mechanism for each split")
    parser.add_argument("--n-dev-cohorts", type=int)
    parser.add_argument("--n-test-cohorts", type=int)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    n_dev = max(2, args.n_cohorts) if args.n_dev_cohorts is None else args.n_dev_cohorts
    n_test = args.n_cohorts if args.n_test_cohorts is None else args.n_test_cohorts
    if n_dev < 2 or n_test < 1 or args.workers < 1:
        parser.error("Need at least two development cohorts, one test cohort and one worker")
    run_experiment(load_real_sessions(args.data_dir), args.out_dir, n_dev, n_test, args.workers)


if __name__ == "__main__":
    main()
