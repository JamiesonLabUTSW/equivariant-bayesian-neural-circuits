#!/usr/bin/env python3
"""Experiment 11. Gamma-Poisson grating OOD calibration and Allen hierarchy audit.

Stage with Exp 6B and Exp 8 in scripts/ or scripts/biohpc/. Only the NWB and
benchmark driver needs the Wave 3 dependencies. The fitting code uses NumPy.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


HIERARCHY = {"LGd": -.52, "VISp": -.36, "VISl": -.09, "VISrl": -.06,
             "LP": .02, "VISal": .15, "VISpm": .23, "VISam": .44}
CONTRASTS = np.array([.08, .13, .2, .35, .6, 1.])
ANGLES = (0, 45, 90, 135)
DETECTORS = ("raw_residual", "poisson_z_residual", "nb_z_pop_residual",
             "nb_z_eb_residual", "anscombe_residual", "nb_vs_residual",
             "rate_conditioned_quantile_nb_vs")
FLATNESS = ("raw_residual", "poisson_z_residual", "nb_z_pop_residual",
            "nb_z_eb_residual", "nb_vs_residual")
POWER = ("raw_residual", "anscombe_residual", "nb_z_eb_residual", "nb_vs_residual")
SUBSETS = ("all", "exact_spikes", "exact_contrast=1+spikes")
VISUAL = ("dots", "coherent_movie", "shuffled_movie", "flashes")
NAN = float("nan")


def gamma_shape(phi):
    return 1. / phi if phi > 0 else np.inf


def fit_dispersion(k, theta, contrast):
    """Trial-weighted MoM within orientation x contrast. Inputs are fit rows only.

    For EB, the first-order influence of estimating both mean and dispersion
    is ((n-mu)^2 - v) - (1+2*phi*mu)*(n-mu), with NB variance 2*(1+phi)*v^2.
    Estimate between-unit variance around the common center by subtracting
    that sampling noise, weighting units by their MoM denominators.
    """
    means, variances, sizes = [], [], []
    for angle in ANGLES:
        for c in CONTRASTS:
            group = k[(theta == angle) & (contrast == c)]
            if len(group):
                means.append(group.mean(axis=0))
                variances.append(group.var(axis=0))
                sizes.append(len(group))
    mu, var, n = np.array(means), np.array(variances), np.array(sizes)[:, None]
    denominator = (n * mu**2).sum(0)
    numerator = (n * (var - mu)).sum(0)
    active = denominator > 0
    phi = max(0., numerator.sum() / denominator.sum()) if active.any() else 0.
    raw = np.divide(numerator, denominator, out=np.full(k.shape[1], phi), where=active)
    v = mu + phi * mu**2
    noise = np.divide(2 * (1 + phi) * (n * v**2).sum(0), denominator**2,
                      out=np.zeros_like(raw), where=active)
    tau2 = max(0., np.average((raw - phi)**2 - noise, weights=denominator)) if active.any() else 0.
    weight = np.divide(tau2, tau2 + noise, out=np.zeros_like(raw), where=active & (tau2 > 0))
    eb = phi + weight * (raw.clip(min=0) - phi)
    # Fano uses unbiased sample variance, unlike the specified plug-in MoM.
    fano = np.divide(n * var, (n - 1) * mu, out=np.full_like(mu, NAN), where=(mu > 0) & (n > 1))
    return dict(phi_pop=phi, alpha=gamma_shape(phi), phi_raw=raw.clip(min=0), phi_eb=eb,
                tau2=tau2, mean_fano=np.nanmean(fano) if np.isfinite(fano).any() else NAN,
                n_fano=int(np.isfinite(fano).sum()))


def nb_vs(k, phi):
    """A common scale cancels in the residual fraction. Use its continuous limit at zero."""
    return np.arcsinh(np.sqrt(phi * k)) if phi > 0 else np.sqrt(k.astype(float))


def nb_moments(mu, basis, phi):
    """Exact fixed-rate mean and variance of sum_i ((I-P)k)_i^2 / v_i.

    Assume independent NB marginals at fixed mu. With A=I-P, D=diag(v),
    B=A D^-1 A and b=B mu, the variance of k'B k is
      2 tr(BD BD) + sum_i [kappa4_i Bii^2 + 4 kappa3_i Bii b_i + 4 v_i b_i^2].
    Keep the noncentral terms because clipping can move mu outside span(P).
    For orthonormal basis rows U, put R=U D^-1 U', S=U D U'. Then
    tr(BD BD)=d-2r+tr(RSRS), avoiding a dense matrix per trial.
    """
    t = phi * mu
    v = mu * (1 + t)
    w = 1 / v
    r, d = basis.shape
    products = (basis[:, None, :] * basis[None, :, :]).reshape(r*r, d)
    R = (w @ products.T).reshape(len(mu), r, r)
    S = (v @ products.T).reshape(len(mu), r, r)
    RS = R @ S
    trace2 = d - 2*r + np.einsum("bij,bji->b", RS, RS)
    diag = w * (1 - 2 * (basis**2).sum(0)) + R.reshape(len(mu), r*r) @ products
    u = w * (mu - (mu @ basis.T) @ basis)
    b = u - (u @ basis.T) @ basis
    mean = np.sum(v * diag + mu * b, axis=1)
    # kappa3/v = 1+2t and kappa4/v = (1+2t)^2 + 2t(1+t).
    var = 2 * trace2 + np.sum(v * ((2*b + (1 + 2*t)*diag)**2
                                    + 2*t*(1 + t)*diag**2), axis=1)
    return mean, var


def nb_z(k, basis, phi):
    projected = (k @ basis.T) @ basis
    mu = projected.clip(min=1e-8)
    q = np.sum((k - projected)**2 / (mu + phi * mu**2), axis=1)
    mean, var = nb_moments(mu, basis, phi)
    return np.divide(q - mean, np.sqrt(var), out=np.full(len(k), NAN), where=var > 0)


def fit_basis(train, theta):
    """Exp 8 uncentered orientation templates in the chosen count space."""
    groups = [train[theta == angle] for angle in ANGLES]
    if any(not len(group) for group in groups):
        raise ValueError("Fit block missing a grating orientation")
    means = np.stack([group.mean(0) for group in groups])
    _, sv, vt = np.linalg.svd(means, full_matrices=False)
    return vt[sv > sv[0] * max(means.shape) * np.finfo(float).eps]


def norm2(x):
    return np.einsum("ij,ij->i", x, x, dtype=float)


def residual(k, basis):
    energy = norm2(k)
    fraction = np.divide(norm2(k @ basis.T), energy, out=np.full(len(k), NAN), where=energy > 0)
    return 1 - fraction.clip(0, 1)


def poisson_z(k, basis):
    """Original Exp 8 unweighted energy with exact fixed-rate Poisson moments."""
    projected = (k @ basis.T) @ basis
    mu = projected.clip(min=1e-8)
    a = np.eye(k.shape[1]) - basis.T @ basis
    b = mu @ a
    mean = np.sum(mu * (np.diag(a) + b), axis=1)
    var = 2 * np.sum(mu * (mu @ (a**2)), axis=1) + np.sum(mu * (np.diag(a) + 2*b)**2, axis=1)
    return np.divide(norm2(k - projected) - mean, np.sqrt(var),
                     out=np.full(len(k), NAN), where=var > 0)


def fit_quantile(k, theta, contrast, fold):
    """Inner blocked cross-fit refits both dispersion and NB-VS templates."""
    oof = np.full(len(k), NAN)
    for block in np.unique(fold):
        hold = fold == block
        phi = fit_dispersion(k[~hold], theta[~hold], contrast[~hold])["phi_pop"]
        basis = fit_basis(nb_vs(k[~hold], phi), theta[~hold])
        oof[hold] = residual(nb_vs(k[hold], phi), basis)
    # Unrestricted Exp 8 q95 bins, with ties kept together and constant tails.
    use = np.isfinite(oof)
    x, y = np.log1p(k[use].sum(1)), oof[use]
    if not len(x):
        return dict(log1p_spikes=[], q95=[], support=[])
    n = max(1, min(24, len(x) // 36))
    bins = np.searchsorted(np.unique(np.quantile(x, np.arange(1, n) / n)), x)
    groups = [bins == b for b in np.unique(bins)]
    return dict(log1p_spikes=[np.median(x[g]) for g in groups],
                q95=[np.quantile(y[g], .95) for g in groups], support=[g.sum() for g in groups])


def model_scores(train, theta, contrast, fold, evaluate):
    """The scoring interface receives no held-out labels."""
    fit = fit_dispersion(train, theta, contrast)
    phi = fit["phi_pop"]
    raw = fit_basis(train, theta)
    anscombe = fit_basis(2 * np.sqrt(train + 3/8), theta)
    vs = fit_basis(nb_vs(train, phi), theta)
    curve = fit_quantile(train, theta, contrast, fold)
    adjusted = residual(nb_vs(evaluate, phi), vs)
    q95 = NAN
    if curve["q95"]:
        q95 = np.interp(np.log1p(evaluate.sum(1)), curve["log1p_spikes"], curve["q95"])
    scores = dict(raw_residual=residual(evaluate, raw), poisson_z_residual=poisson_z(evaluate, raw),
                  nb_z_pop_residual=nb_z(evaluate, raw, phi),
                  nb_z_eb_residual=nb_z(evaluate, raw, fit["phi_eb"]),
                  anscombe_residual=residual(2 * np.sqrt(evaluate + 3/8), anscombe),
                  nb_vs_residual=adjusted, rate_conditioned_quantile_nb_vs=adjusted - q95)
    fit.update(ranks=dict(raw=len(raw), anscombe=len(anscombe), nb_vs=len(vs)), curve=curve)
    return scores, fit


def crossfit(x, stim, contrast, theta):
    """Chronological fifths within stimulus. Only calibration counts set the cuts."""
    valid = (stim == "grating") & np.isin(contrast, CONTRASTS)
    fold = np.full(len(x), -1)
    for label in np.unique(stim):
        rows = np.flatnonzero(valid if label == "grating" else stim == label)
        for i, part in enumerate(np.array_split(rows, 5)):
            fold[part] = i
    scores = {key: np.full(len(x), NAN) for key in DETECTORS}
    flags = {key: np.full(len(x), NAN) for key in DETECTORS}
    audit = []
    for i in range(5):
        test = fold == i
        cal = valid & (fold == (i+1) % 5)
        fit = valid & ~test & ~cal
        ix = np.flatnonzero(cal | test)
        local, details = model_scores(x[fit], theta[fit], contrast[fit], fold[fit], x[ix])
        cuts = {}
        for key, values in local.items():
            known = np.isfinite(values)
            ref = np.sort(values[known & cal[ix]])
            rank = int(np.ceil(.95 * (len(ref) + 1)))
            cut = ref[rank-1] if rank <= len(ref) else np.inf
            cuts[key] = dict(n=len(ref), rank=rank, cutoff=cut if len(ref) else None)
            hold = known & test[ix]
            scores[key][ix[hold]] = values[hold]
            if len(ref):
                flags[key][ix[hold]] = values[hold] > cut
        audit.append(dict(fold=i, calibration_fold=(i+1) % 5, n_fit=fit.sum(), n_cal=cal.sum(),
                          n_valid_test=(valid & test).sum(), thresholds=cuts, **details))
    return scores, flags, audit


@lru_cache(None)
def wave3():
    """Import legacy helpers only for NWB analysis, including mixed staging layouts."""
    here = Path(__file__).resolve().parent
    scripts = here.parent if here.name == "biohpc" else here
    for path in (scripts, scripts / "biohpc"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    import exp8_v1_variance_stabilized_ood as exp8
    if (not np.array_equal(CONTRASTS, exp8.CONTRASTS) or ANGLES != exp8.ANGLES
            or SUBSETS != exp8.SUBSETS or exp8.allen.DT != .4):
        raise ValueError("Incompatible Exp 8 grating design")
    return exp8


def area_units(electrodes, units, areas):
    """Map peak channel IDs to locations and apply the exact numerical Exp 6B QC."""
    locations = electrodes["location"].asstr()[:]
    channels = electrodes["id"][:]
    peak = units["peak_channel_id"][:]
    qc = ((units["snr"][:] > 1.5) & (units["isi_violations"][:] < .5)
          & (units["presence_ratio"][:] > .9))
    return {area: np.flatnonzero(qc & np.isin(peak, channels[locations == area])) for area in areas}


def read_session(path, sid, areas=HIERARCHY):
    """Read stimuli once and count each eligible unit once, before any subsampling."""
    import h5py
    allen = wave3().allen
    with h5py.File(path, "r") as f:
        genotype = f["general/subject/genotype"][()].decode()
        if (not genotype.startswith(allen.GENES[allen.SESSIONS[sid]] + "-")
                or str(int(f["general/session_id"][()])) != sid):
            raise ValueError(f"Unexpected session or genotype in {path}")
        invalid = f.get("intervals/invalid_times")
        invalid = [] if invalid is None else list(zip(invalid["start_time"][:], invalid["stop_time"][:]))
        t, stim, c, theta, inventory = allen.windows(f, invalid)
        g = stim == allen.GRAT
        if not np.array_equal(np.unique(c[g]), allen.CONTRAST) or set(theta[g]) != set(ANGLES):
            raise ValueError(f"Unexpected grating design in {sid}")
        u = f["units"]
        rows = area_units(f["general/extracellular_ephys/electrodes"], u, areas)
        ids, quality = u["id"][:], u["quality"].asstr()[:]
        bounds = np.r_[0, u["spike_times_index"][:]].astype(np.int64)
        spikes = u["spike_times"]
        end = t + allen.DT
        populations = {}
        for area, selected in rows.items():
            if len(selected) < 30 and area != "VISp":
                continue
            x = np.empty((len(t), len(selected)), dtype=np.int32)
            for j, row in enumerate(selected):
                x[:, j] = allen.counts(spikes[bounds[row]:bounds[row+1]], t, end)
            populations[area] = (x, ids[selected], quality[selected] == "good")
    info = dict(session=sid, inventory=inventory, qc_counts={a: len(v) for a, v in rows.items()})
    return stim, c, theta, populations, info


def matched_indices(n_units, match_n, seed, sid, area, replicate):
    """Independent of scheduling, missing areas and the number of other draws."""
    rng = np.random.default_rng([seed, int(sid), *area.encode("ascii"), replicate])
    return np.sort(rng.choice(n_units, size=match_n, replace=False))


def selections(good, sid, area, match_n, n_subsamples, seed):
    if len(good) >= 30 or area == "VISp":
        yield "full", None, np.arange(len(good))
    if area == "VISp":
        if not good.any():
            raise ValueError(f"{sid} has no good VISp units")
        yield "good_only", None, np.flatnonzero(good)
    if len(good) >= max(30, match_n):
        for i in range(n_subsamples):
            yield "matched", i, matched_indices(len(good), match_n, seed, sid, area, i)


def run_metrics(scores, flags, contrast, stim, ood):
    """Retain contrast and target curves for macro averaging before taking ranges."""
    grating = stim == "grating"
    levels = [grating & (contrast == c) for c in CONTRASTS]

    def curve(values):
        result = []
        for level in levels:
            v = values[level & np.isfinite(values)]
            result.append(v.mean() if len(v) else NAN)
        return np.array(result)

    metrics = dict(norm_fraction=curve(np.sqrt(1 - scores["raw_residual"])))
    for key in FLATNESS:
        metrics[key + "_fpr"] = curve(flags[key])
    lookup = {(r["score"], r["subset"], r["target"]): r for r in ood}
    for key in POWER:
        for subset in SUBSETS:
            for stat in ("auroc", "tpr", "fpr"):
                metrics[f"{key}_{subset}_{stat}"] = np.array(
                    [lookup[key, subset, target][stat] for target in VISUAL])
    return metrics


def analyze(job):
    data, sid, match_n, n_subsamples, seed = job
    exp8 = wave3()
    stim, c, theta, populations, info = read_session(data / f"session_{sid}.nwb", sid)
    info["runs"] = []
    visp_ood, visp_fprs = [], []
    for area, (counts, ids, good) in populations.items():
        for mode, replicate, keep in selections(good, sid, area, match_n, n_subsamples, seed):
            x = counts[:, keep]
            scores, flags, folds = crossfit(x, stim, c, theta)
            part_a = area == "VISp" and mode != "matched"
            qc = "good_only" if mode == "good_only" else "full_qc"
            evaluate = scores if part_a else {name: scores[name] for name in POWER}
            ood = exp8.benchmark(x, stim, c, evaluate, flags, sid, qc)
            if part_a:
                visp_ood.extend(ood)
                visp_fprs.extend(exp8.fpr_audit(stim, c, flags, sid, qc))
            phi = np.mean([f["phi_pop"] for f in folds])
            run = dict(area=area, mode=mode, replicate=replicate, n_units=len(keep),
                       unit_ids=ids[keep], folds=folds, phi_pop=phi, alpha=gamma_shape(phi),
                       mean_fano=np.mean([f["mean_fano"] for f in folds]),
                       curves=run_metrics(scores, flags, c, stim, ood))
            info["runs"].append(run)
    print(f"{sid} completed {len(info['runs'])} fits across {len(populations)} areas", flush=True)
    return info, visp_ood, visp_fprs


@lru_cache(None)
def permutation_indices(n):
    if n > len(HIERARCHY):
        raise ValueError("Exact test is for at most eight area estimates")
    return np.array(list(permutations(range(n))), dtype=np.intp)


def exact_spearman(x, y):
    """Two-sided randomization over area labels. Integer ranks preserve exact ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = ~np.isnan(x) & ~np.isnan(y)

    def ranks(v):
        ordered = np.sort(v)
        return ordered.searchsorted(v, "left") + ordered.searchsorted(v, "right") - len(v)

    a, b = ranks(x[valid]), ranks(y[valid])
    denom = np.sqrt((a @ a) * (b @ b))
    if not denom:
        return dict(n_areas=len(a), rho=NAN, p_exact=NAN, n_permutations=0)
    observed = a @ b
    null = b[permutation_indices(len(b))] @ a
    return dict(n_areas=len(a), rho=observed/denom, n_permutations=len(null),
                p_exact=np.mean(np.abs(null) >= abs(observed)))


def average_curves(rows):
    """Available-case means at each contrast/target, including unsupported matches."""
    result = {}
    for name in rows[0]:
        v = np.stack([row[name] for row in rows])
        n = np.isfinite(v).sum(0)
        result[name] = np.divide(np.nansum(v, axis=0), n, out=np.full(n.shape, NAN), where=n > 0)
    return result


def area_metrics(groups):
    """Average draws within session first. Sessions then contribute equally."""
    curves = average_curves([average_curves([run["curves"] for run in group]) for group in groups])

    def mean(name):
        return np.mean([np.mean([run[name] for run in group]) for group in groups])

    phi = mean("phi_pop")
    fraction = curves.pop("norm_fraction")
    drift = fraction.std() / fraction.mean() if fraction.mean() > 0 else NAN
    metrics = dict(mean_fano=mean("mean_fano"), phi_pop=phi, alpha=gamma_shape(phi),
                   norm_fraction_drift_cv=drift)
    for key in FLATNESS:
        metrics[key + "_fpr_flatness"] = np.ptp(curves.pop(key + "_fpr"))
    for name, targets in curves.items():
        metrics[name] = np.nanmean(targets) if np.isfinite(targets).any() else NAN
    return metrics


def hierarchy_summary(sessions):
    rows, correlations = [], []
    for mode in ("full", "matched"):
        by_area = {}
        for area, score in HIERARCHY.items():
            groups = []
            for session in sessions:
                if session["qc_counts"].get(area, 0) < 30:
                    continue
                runs = [r for r in session["runs"] if r["area"] == area and r["mode"] == mode]
                if runs:
                    groups.append(runs)
            if not groups:
                continue
            metrics = area_metrics(groups)
            by_area[area] = metrics
            rows.append(dict(area=area, hierarchy_score=score, mode=mode, n_sessions=len(groups),
                             n_runs=sum(map(len, groups)),
                             mean_n_units=np.mean([g[0]["n_units"] for g in groups]),
                             **metrics))
        if by_area:
            for key in next(iter(by_area.values())):
                areas = [a for a, metrics in by_area.items() if not np.isnan(metrics[key])]
                test = exact_spearman([HIERARCHY[a] for a in areas], [by_area[a][key] for a in areas])
                correlations.append(dict(mode=mode, metric=key, areas=areas, **test))
    return rows, correlations


def summarize(results):
    exp8 = wave3()
    sessions = [s for s, _, _ in results]
    ood = [r for _, rows, _ in results for r in rows]
    fprs = [r for _, _, rows in results for r in rows]
    macro_ood = exp8.allen.macro(ood, ("qc", "reference", "target", "subset", "score"),
                                 ("auroc", "fpr", "tpr", "reference_mean_spikes", "target_mean_spikes"),
                                 ("n_reference", "n_target"))
    macro_fprs = exp8.allen.macro(fprs, ("qc", "score", "contrast"), ("fpr",),
                                  ("n_reference", "false_positives"))
    fprs.extend(macro_fprs)
    flatness = exp8.flatness(fprs)
    flat = {(r["session"], r["qc"], r["score"]): r["fpr_flatness"] for r in flatness}
    estimates = {}
    for qc, mode in (("full_qc", "full"), ("good_only", "good_only")):
        for s in sessions:
            run = next(r for r in s["runs"] if r["area"] == "VISp" and r["mode"] == mode)
            estimates[s["session"], qc] = {k: run[k] for k in ("n_units", "mean_fano", "phi_pop", "alpha")}
        macro = {k: np.mean([estimates[s["session"], qc][k] for s in sessions])
                 for k in ("n_units", "mean_fano", "phi_pop")}
        estimates["session_macro", qc] = dict(**macro, alpha=gamma_shape(macro["phi_pop"]))
    for row in fprs:
        sid, qc = row["session"], row["qc"]
        row.update(estimates[sid, qc], fpr_flatness=flat[sid, qc, row["score"]])
    hierarchy, correlations = hierarchy_summary(sessions)
    tables = dict(visp_nb_calibration=fprs, visp_nb_ood=ood + macro_ood, hierarchy_summary=hierarchy)
    methods = dict(METHODS, windows=exp8.allen.METHODS["windows"])
    report = dict(methods=methods, contrasts=CONTRASTS, visual_targets=VISUAL,
                  hierarchy_scores=HIERARCHY, sessions=sessions, fpr_summary=flatness,
                  pooled=dict(contrast_fpr=macro_fprs, ood=macro_ood),
                  hierarchy_summary=hierarchy, hierarchy_correlations=correlations)
    return tables, report


METHODS = dict(
    hierarchy="Siegle et al. (Nature 2021) hierarchy scores specified for the eight-area audit.",
    qc="Peak channel location, SNR > 1.5, ISI violations < 0.5, presence > 0.9. "
       "Refit VISp with Allen quality == good. Full areas need 30 QC units.",
    cv="Exp 8 chronological fifths per stimulus. Gratings at six audited contrasts only. "
       "Test i, calibrate (i+1) mod 5, fit other three. All dispersion and template estimates "
       "use fit gratings. Inner blocked NB-VS refits provide unrestricted log(1+spikes) q95 bins.",
    dispersion="Fit means by unit and orientation x contrast. Compute phi_pop as "
               "max(0, sum((k-mu)^2-mu)/sum(mu^2)) over fit trials and units. "
               "EB shrinks unit MoM to population with estimated between-unit and NB sampling "
               "variances. Mean Fano averages unbiased sample variance / mean over unit-condition "
               "pairs with repeats and positive mean. Average folds equally. Alpha is reciprocal "
               "of reported mean phi_pop (+inf at zero).",
    detectors="Raw and Anscombe residual fractions and unweighted Poisson z as in Exp 8. "
              "NB z uses exact fixed-rate moments of sum_i residual_i^2/(mu_i+phi_i*mu_i^2), "
              "mu=max(Pk,1e-8). Moments assume independent NB counts. A common marginal phi "
              "does not establish shared trial gain. NB-VS uses asinh(sqrt(phi_pop*k)) "
              "with sqrt(k) at zero. Silent vectors have undefined norm fractions.",
    calibration="Flag scores strictly above calibration order statistic ceil(.95*(n+1)). "
                "AUROC uses out-of-fold scores. TPR is paired with realized FPR. "
                "Exact spike matching without replacement within each selection and session. "
                "Exact contrast requires both NWB labels to be one. Unsupported metrics are null.",
    aggregation="Rates and flatness in fractions. Match without replacement using NumPy seed "
                "[seed, int(session), *area ASCII bytes, replicate]. Average matched draws within "
                "session, then sessions equally by contrast and target. Flatness is max-min FPR. "
                "Drift is population SD / mean of six mean ||Pk||/||k|| values. Hierarchy power "
                "averages supported visual targets, excluding spontaneous. VISp CSV retains all "
                "Exp 8 targets. Area tests enumerate every label permutation with tied midranks "
                "and two-sided |rho| >= observed. P-values are unadjusted.")


def write_results(out, tables, report):
    clean = wave3().allen.clean
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (out / f"exp11_{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(clean(rows))
    with (out / "exp11_gamma_poisson_hierarchy_results.json").open("w") as fp:
        json.dump(clean(report), fp, indent=2, allow_nan=False, default=np.generic.item)
        fp.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("BIOHPC_WORKDIR", "."))
    ap.add_argument("--allen-dir", type=Path, default=root / "data/allen")
    ap.add_argument("--out-dir", type=Path, default=root / "results/exp11")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--match-n", type=int, default=50)
    ap.add_argument("--n-subsamples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202611)
    args = ap.parse_args()
    if min(args.workers, args.match_n, args.n_subsamples) < 1 or args.seed < 0:
        ap.error("workers, match-n and n-subsamples must be positive and seed nonnegative")
    start = time.monotonic()
    allen = wave3().allen
    jobs = [(args.allen_dir, sid, args.match_n, args.n_subsamples, args.seed) for sid in allen.SESSIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze, jobs))
    tables, report = summarize(results)
    report.update(workers=args.workers, match_n=args.match_n, n_subsamples=args.n_subsamples,
                  seed=args.seed, analysis_seconds=time.monotonic()-start)
    write_results(args.out_dir, tables, report)
    print(f"Completed {len(results)} sessions in {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
