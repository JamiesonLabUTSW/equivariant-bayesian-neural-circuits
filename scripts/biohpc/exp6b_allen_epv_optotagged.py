#!/usr/bin/env python3
"""Prediction 3B on the five staged Allen Visual Coding Neuropixels recordings.

Run on a compute node with five CPUs:
  python exp6b_allen_epv_optotagged.py --data-dir data/allen --out-dir results/exp6b
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import h5py
import numpy as np
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SESSIONS = {"829720705": "PV", "839557629": "PV", "840012044": "PV",
            "794812542": "SOM", "816200189": "VIP"}
GENES = {"PV": "Pvalb", "SOM": "Sst", "VIP": "Vip"}
CONTRAST = np.array([.01, .02, .04, .08, .13, .2, .35, .6, 1.])
DT = .4
GRAT = "grating"
TABLES = {GRAT: "drifting_gratings_contrast", "flash": "flashes", "dots": "dot_motion",
          "coherent": "natural_movie_one_more_repeats",
          "shuffled": "natural_movie_one_shuffled", "blank": "spontaneous"}
STATES = ("all", "stationary", "running", "strict_stationary", "strict_running")
NAN = float("nan")


def clean(value):
    """Produce strict JSON, preserving directional infinities separately from missing values."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "+inf" if value > 0 else "-inf"
    return value


def valid_windows(start, end, invalid):
    ok = np.ones(len(start), bool)
    for left, right in invalid:
        ok &= (end <= left) | (start >= right)
    return ok


def windows(f, invalid):
    starts, classes, contrasts, orientations = [], [], [], []
    inventory = {}
    for name, table in TABLES.items():
        g = f["intervals/" + table + "_presentations"]
        a, b = g["start_time"][:], g["stop_time"][:]
        c = g["contrast"][:] if "contrast" in g else np.full(len(a), NAN)
        if name in ("coherent", "shuffled", "blank"):
            # Join adjacent frames only within the same block and repeat.
            if name == "blank":
                boundaries = np.arange(len(a) + 1)
            else:
                split = ((np.abs(a[1:] - b[:-1]) > 1e-6)
                         | (np.diff(g["stimulus_block"][:]) != 0)
                         | (np.diff(g["frame"][:]) < 0) | (np.diff(c) != 0))
                boundaries = np.r_[0, 1 + np.flatnonzero(split), len(a)]
            tiles, levels = [], []
            for i, j in zip(boundaries[:-1], boundaries[1:]):
                t = a[i] + DT * np.arange(int(np.floor((b[j-1] - a[i]) / DT)))
                tiles.append(t)
                levels.append(np.full(len(t), c[i]))
            t, c = np.concatenate(tiles), np.concatenate(levels)
        else:
            t = a + .05
        theta = g["orientation"][:] if name == GRAT else np.full(len(t), NAN)
        ok = valid_windows(t, t + DT, invalid)
        starts.extend(t[ok])
        classes.extend([name] * ok.sum())
        contrasts.extend(c[ok])
        orientations.extend(theta[ok])
        inventory[name] = dict(presentations=len(a), windows=ok.sum(), invalid=(~ok).sum(),
                               nominal_contrasts=np.unique(c[np.isfinite(c)]).tolist())
    return (np.array(starts), np.array(classes), np.round(contrasts, 5),
            np.array(orientations), inventory)


def run_states(f, t):
    group = f["processing/running"]
    source = group["running_speed/data"]
    if source.attrs["unit"] != "cm/s":
        raise ValueError("Expected running velocity in cm/s")
    speed = source[:] * source.attrs.get("conversion", 1) + source.attrs.get("offset", 0)
    a, b = group["running_speed/timestamps"][:], group["running_speed_end_times/timestamps"][:]
    state = {s: np.zeros(len(t), bool) for s in STATES}
    state["all"][:] = True
    for i, (left, end, lo, hi) in enumerate(zip(t, t + DT, b.searchsorted(t, "right"),
                                                 a.searchsorted(t + DT))):
        weights = np.minimum(b[lo:hi], end) - np.maximum(a[lo:hi], left)
        v = speed[lo:hi]
        use = (weights > 0) & np.isfinite(v)
        w, v = weights[use], v[use]
        if w.sum() < DT / 2:
            continue
        state["stationary"][i] = np.average(abs(v), weights=w) < 2
        state["running"][i] = np.average(v, weights=w) > 5
        state["strict_stationary"][i] = np.all(abs(v) < 2)
        state["strict_running"][i] = np.all(v > 5)
    return state


def counts(st, a, b):
    return np.searchsorted(st, b) - np.searchsorted(st, a)


def read_session(path, sid, tag):
    with h5py.File(path, "r") as f:
        genotype = f["general/subject/genotype"][()].decode()
        if not genotype.startswith(GENES[tag] + "-") or str(int(f["general/session_id"][()])) != sid:
            raise ValueError(f"Unexpected session or genotype in {path}")
        invalid = f.get("intervals/invalid_times")
        invalid = [] if invalid is None else list(zip(invalid["start_time"][:], invalid["stop_time"][:]))
        t, stim, contrast, theta, inventory = windows(f, invalid)
        states = run_states(f, t)
        e = f["general/extracellular_ephys/electrodes"]
        visp = e["id"][:][e["location"].asstr()[:] == "VISp"]
        u = f["units"]
        vis = np.isin(u["peak_channel_id"][:], visp)
        snr = vis & (u["snr"][:] > 1.5)
        isi = snr & (u["isi_violations"][:] < .5)
        good = np.flatnonzero(isi & (u["presence_ratio"][:] > .9))
        quality = u["quality"].asstr()[:][good]
        qc = dict(visp=vis.sum(), after_snr=snr.sum(), after_isi=isi.sum(),
                  after_presence=len(good), passing_labeled_noise=(quality == "noise").sum())
        wf, ids = u["waveform_duration"][:][good], u["id"][:][good]
        op = f["processing/optotagging/optogenetic_stimulation"]
        short = (op["stimulus_name"].asstr()[:] == "pulse") & (op["duration"][:] <= .015)
        level = np.max(op["level"][:][short])
        pulse = op["start_time"][:]
        use = short & (op["level"][:] == level) & valid_windows(pulse - .100, pulse + .010, invalid)
        pulse = pulse[use]
        long_pulse = np.isclose(op["duration"][:][use], .010)
        x = np.empty((len(t), len(good)), dtype=np.int32)
        base, evoked = [np.empty((len(pulse), len(good)), float) for _ in range(2)]
        bounds = np.r_[0, u["spike_times_index"][:]].astype(np.int64)
        spikes = u["spike_times"]
        for j, row in enumerate(good):
            st = spikes[bounds[row]:bounds[row+1]]
            x[:, j] = counts(st, t, t + DT)
            base[:, j] = counts(st, pulse - .100, pulse - .010) / .090
            evoked[:, j] = counts(st, pulse + .001, pulse + .010) / .009
        subject = f["general/subject/subject_id"][()].decode()
    # The 5 ms pulse ends inside the evoked window. Check how many calls also
    # pass when the light remains on throughout that window (fewer repeats).
    p10 = ttest_rel(evoked[long_pulse], base[long_pulse], axis=0).pvalue
    b10, e10 = base[long_pulse].mean(0), evoked[long_pulse].mean(0)
    tag10 = (e10 >= 2 * b10) & (e10 >= 15) & (p10 < .005)
    p = ttest_rel(evoked, base, axis=0).pvalue
    base, evoked = base.mean(0), evoked.mean(0)
    tagged = (evoked >= 2 * base) & (evoked >= 15) & (p < .005)
    with np.errstate(divide="ignore", invalid="ignore"):
        fold_change = evoked / base
    broad, narrow = wf >= .45, wf < .40
    masks = {"broad_E": broad, "narrow_PV": narrow, "tag_" + tag: tagged}
    masks["broad_excluding_tag"] = broad & ~tagged
    units = [dict(id=k, quality=label, waveform_ms=w, baseline_hz=b, evoked_hz=e,
                  fold_change=r, paired_t_p=q, tagged=h, tagged_10ms_only=h10)
             for k, label, w, b, e, r, q, h, h10 in
             zip(ids, quality, wf, base, evoked, fold_change, p, tagged, tag10)]
    info = dict(session=sid, subject=subject, genotype=genotype, tag_type=tag,
                good=len(good), broad=broad.sum(), narrow=narrow.sum(), tagged=tagged.sum(),
                tagged_narrow=(tagged & narrow).sum(), tagged_broad=(tagged & broad).sum(),
                median_tag_fold=np.median(fold_change[tagged]) if tagged.any() else NAN,
                pulse_level=level, n_pulses=len(pulse), n_10ms_pulses=long_pulse.sum(),
                tagged_also_pass_10ms=(tagged & tag10).sum(), qc_flow=qc, n_invalid_intervals=len(invalid),
                inventory=inventory, units=units)
    return x, stim, contrast, theta, states, masks, info


def cv(values):
    return values.std() / values.mean() if len(values) and values.mean() > 0 else NAN


def scaling(levels, response):
    """Two equally parameterized curves, evaluated by leave-one-contrast-out prediction."""
    result = dict(n_levels=int(np.isfinite(response).sum()), mean=NAN, drift_cv=NAN,
                  log_log_slope=NAN, slope_per_contrast=NAN, linear_rmse=NAN, quadratic_rmse=NAN)
    if not np.all(np.isfinite(response)):
        return result
    result.update(mean=response.mean(), drift_cv=cv(response),
                  slope_per_contrast=np.polyfit(levels, response, 1)[0])
    if np.all(response > 0):
        result["log_log_slope"] = np.polyfit(np.log(levels), np.log(response), 1)[0]
    for power, key in ((1, "linear_rmse"), (2, "quadratic_rmse")):
        predictor = levels ** power
        pred = []
        for j, v in enumerate(predictor):
            train = np.arange(len(levels)) != j
            fit = np.polyfit(predictor[train], response[train], 1)
            pred.append(np.polyval(fit, v))
        result[key] = np.sqrt(np.mean((pred - response)**2))
    return result


def modulation(rate, condition, stationary, running):
    """State coefficient after contrast-by-orientation fixed effects; circular-shift p."""
    def effect(rest, run):
        n = np.bincount(condition, weights=rest, minlength=36)
        m = np.bincount(condition, weights=run, minlength=36)
        common = (n > 0) & (m > 0)
        w = n[common] * m[common] / (n[common] + m[common])
        if not len(w):
            return NAN, 0
        resting = np.bincount(condition, weights=rest * rate, minlength=36)[common] / n[common]
        active = np.bincount(condition, weights=run * rate, minlength=36)[common] / m[common]
        return np.average(active - resting, weights=w), common.sum()
    delta, strata = effect(stationary, running)
    p = NAN
    if np.isfinite(delta):
        null = [effect(np.roll(stationary, i), np.roll(running, i))[0]
                for i in range(len(rate))]
        null = np.array(null)
        p = np.mean(np.abs(null[np.isfinite(null)]) >= abs(delta))
    return dict(delta_hz=delta, shift_p_two_sided=p, shared_strata=strata,
                n_running=running.sum(), n_stationary=stationary.sum())


def contrast_analysis(x, c, theta, states, masks, sid):
    curves, fits, state_tests = [], [], []
    rates = {name: x[:, mask].mean(1) / DT for name, mask in masks.items() if mask.any()}
    condition = 4 * np.searchsorted(CONTRAST, c) + (theta / 45).astype(int)
    for name, rate in rates.items():
        for prefix in ("", "strict_"):
            state_tests.append(dict(population=name, state_rule=prefix + "running",
                                    **modulation(rate, condition, states[prefix+"stationary"],
                                                 states[prefix+"running"])))
    for state, eligible in states.items():
        means = {}
        for name, mask in masks.items():
            mean = []
            for k in CONTRAST:
                ind = eligible & (c == k)
                r = rates[name][ind] if name in rates else np.array([])
                value = r.mean() if len(r) else NAN
                mean.append(value)
                curves.append(dict(session=sid, state=state, population=name, contrast=k,
                                   n_units=mask.sum(), n_trials=ind.sum(), value=value,
                                   trial_cv=cv(r), unit="Hz"))
            means[name] = np.array(mean)
        for pv in ("narrow_PV", "tag_PV"):
            if pv not in means:
                continue
            for e in ("broad_E", "broad_excluding_tag"):
                if e not in means:
                    continue
                ratio = np.divide(means[e], means[pv], out=np.full(9, NAN), where=means[pv] > 0)
                name = e + "/" + pv
                means[name] = ratio
                for k, val in zip(CONTRAST, ratio):
                    curves.append(dict(session=sid, state=state, population=name, contrast=k,
                                       n_units=None, n_trials=(eligible & (c == k)).sum(),
                                       value=val, trial_cv=None, unit="ratio_of_means"))
        for name, mean in means.items():
            for label, subset in (("nine", slice(None)), ("supra", slice(3, None))):
                fits.append(dict(session=sid, state=state, population=name, span=label,
                                 **scaling(CONTRAST[subset], mean[subset])))
    return curves, fits, state_tests


def single_trial_scores(x, masks):
    # Preserve true zeros/ties and infinities. A 0/0 ratio has no direction.
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = {k: np.log(x[:, m].mean(1) / DT) if m.any() else np.full(len(x), NAN)
                for k, m in masks.items()}
        scores = {"low_E": -logs["broad_E"]}
        for pv in ("narrow_PV", "tag_PV"):
            if pv not in logs:
                continue
            for e in ("broad_E", "broad_excluding_tag"):
                if e in logs:
                    ratio = logs[e] - logs[pv]
                    scores["low_" + e + "/" + pv] = -ratio
                    scores["high_" + e + "/" + pv] = ratio
    return scores


def crossfit(x, stim, c, theta, masks):
    # For each outer fold use three contiguous fifths of gratings to fit the
    # model, one separate fifth to calibrate and the final fifth to evaluate.
    valid = (stim == GRAT) & (c >= .08)
    fold = np.full(len(x), -1)
    for name in TABLES:
        idx = np.flatnonzero(valid if name == GRAT else stim == name)
        for k, part in enumerate(np.array_split(idx, 5)):
            fold[part] = k
    scores = single_trial_scores(x, masks)
    model_keys = ("entropy", "one_minus_max_p", "residual", "low_projection_fraction",
                  "mean_template_residual", "low_orientation_specific_fraction")
    scores.update({key: np.full(len(x), NAN) for key in model_keys})
    flags = {key: np.full(len(x), NAN) for key in scores}
    folds = []
    for k in range(5):
        test, cal = fold == k, valid & (fold == (k + 1) % 5)
        fit = valid & ~test & ~cal
        ix = np.flatnonzero(test | cal)
        cal_local = cal[ix]
        decoder = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
        decoder.fit(x[fit], theta[fit])
        prob = decoder.predict_proba(x[ix])
        templates = np.stack([x[fit & (theta == angle)].mean(0) for angle in (0, 45, 90, 135)])
        _, sigma, vt = np.linalg.svd(templates, full_matrices=False)
        basis = vt[sigma > sigma[0] * max(templates.shape) * np.finfo(float).eps]
        norm2 = np.einsum("ij,ij->i", x[ix], x[ix], dtype=float)
        coordinates = x[ix] @ basis.T
        projected2 = np.einsum("ij,ij->i", coordinates, coordinates)
        fraction = np.clip(np.divide(projected2, norm2, out=np.full(len(ix), NAN),
                                     where=norm2 > 0), 0, 1)
        common = templates.mean(0)
        common /= np.linalg.norm(common)
        common_fraction = np.divide((x[ix] @ common)**2, norm2, out=np.full(len(ix), NAN),
                                    where=norm2 > 0)
        model = dict(entropy=-np.sum(prob * np.log(np.maximum(prob, 1e-300)), axis=1),
                     one_minus_max_p=1 - prob.max(1), residual=1 - fraction,
                     low_projection_fraction=-np.sqrt(fraction),
                     mean_template_residual=1 - common_fraction,
                     low_orientation_specific_fraction=-np.sqrt(np.clip(fraction-common_fraction, 0, 1)))
        detail = dict(fold=k, n_fit=fit.sum(), n_cal=cal.sum(), n_valid_test=(test & valid).sum(),
                      correct=(decoder.classes_[prob[test[ix] & valid[ix]].argmax(1)]
                               == theta[test & valid]).sum(), subspace_rank=len(basis), thresholds={})
        for key, score in scores.items():
            local = model[key] if key in model else score[ix]
            score[ix[~cal_local]] = local[~cal_local]
            reference = np.sort(local[cal_local & ~np.isnan(local)])
            if not len(reference):
                continue
            rank = int(np.ceil(.95 * (len(reference) + 1)))
            cut = reference[rank-1] if rank <= len(reference) else np.inf
            detail["thresholds"][key] = cut
            use = ~cal_local & ~np.isnan(local)
            flags[key][ix[use]] = local[use] > cut
        folds.append(detail)
    return scores, flags, folds


def match_counts(neg, pos, total, seed):
    """One-to-one sampling without replacement within exact integer-count strata."""
    rng = np.random.default_rng(seed)
    neg, pos = rng.permutation(neg), rng.permutation(pos)
    groups = defaultdict(list)
    for i in neg:
        groups[total[i]].append(i)
    pairs = [(groups[total[j]].pop(), j) for j in pos if groups[total[j]]]
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T


def benchmark(x, stim, c, states, scores, flags, sid, primary_only=False):
    rows = []
    valid = (stim == GRAT) & (c >= .08)
    total = x.sum(1)

    def evaluate(ref, target, subset, neg_mask, pos_mask, match=False):
        neg, pos = np.flatnonzero(neg_mask), np.flatnonzero(pos_mask)
        if match:
            neg, pos = match_counts(neg, pos, total, int(sid))
        for key, score in scores.items():
            a_ok, b_ok = ~np.isnan(score[neg]), ~np.isnan(score[pos])
            if match:
                a_ok = b_ok = a_ok & b_ok
            a, b = neg[a_ok], pos[b_ok]
            auc = NAN
            if len(a) and len(b):
                # Rank encoding allows sklearn AUROC to retain infinite endpoints.
                _, ranks = np.unique(np.r_[score[a], score[b]], return_inverse=True)
                auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], ranks)
            rows.append(dict(session=sid, reference=ref, target=target, subset=subset, score=key,
                             n_reference=len(a), n_target=len(b), auroc=auc,
                             fpr=flags[key][a].mean() if len(a) else NAN,
                             tpr=flags[key][b].mean() if len(b) else NAN,
                             reference_mean_spikes=total[a].mean() if len(a) else NAN,
                             target_mean_spikes=total[b].mean() if len(b) else NAN))

    for name in (*[s for s in TABLES if s != GRAT], "shuffled_vs_coherent"):
        movie_pair = name == "shuffled_vs_coherent"
        ref, target = ("coherent", "shuffled") if movie_pair else (GRAT, name)
        neg, pos = (stim == ref if movie_pair else valid), stim == target
        evaluate(ref, target, "all", neg, pos)
        evaluate(ref, target, "exact_spikes", neg, pos, True)
        if primary_only:
            continue
        for state in STATES[1:]:
            evaluate(ref, target, state, neg & states[state], pos & states[state])
        if not movie_pair:
            for k in CONTRAST[3:]:
                evaluate(ref, target, f"grating_c={k:g}", neg & (c == k), pos)
        common = np.intersect1d(c[neg], c[pos])
        common = common[np.isfinite(common)]
        # For flashes and blank there are no common nominal contrasts.
        for k in common:
            same_ref, same_target = neg & (c == k), pos & (c == k)
            evaluate(ref, target, f"exact_contrast={k:g}", same_ref, same_target)
            evaluate(ref, target, f"exact_contrast={k:g}+spikes", same_ref, same_target, True)
    return rows


def analyze(job):
    data, sid = job
    x, stim, c, theta, states, masks, info = read_session(
        data / f"session_{sid}.nwb", sid, SESSIONS[sid])
    g = stim == GRAT
    if not np.array_equal(np.unique(c[g]), CONTRAST) or set(theta[g]) != {0, 45, 90, 135}:
        raise ValueError(f"Unexpected grating design in {sid}")
    curves, fits, state_tests = contrast_analysis(
        x[g], c[g], theta[g], {k: v[g] for k, v in states.items()}, masks, sid)
    scores, flags, folds = crossfit(x, stim, c, theta, masks)
    for state in STATES:
        projection_curve = []
        for k in CONTRAST[3:]:
            use = g & (c == k) & states[state]
            values = -scores["low_projection_fraction"][use]
            values = values[np.isfinite(values)]
            value = values.mean() if len(values) else NAN
            projection_curve.append(value)
            curves.append(dict(session=sid, state=state, population="projection_fraction",
                               contrast=k, n_units=x.shape[1], n_trials=len(values),
                               value=value, trial_cv=cv(values), unit="norm_fraction"))
        fits.append(dict(session=sid, state=state, population="projection_fraction", span="supra",
                         **scaling(CONTRAST[3:], np.array(projection_curve))))
    info.update(folds=folds, orientation_accuracy=sum(i["correct"] for i in folds) /
                sum(i["n_valid_test"] for i in folds), scaling=fits, running_tests=state_tests)
    for name, mask in masks.items():
        if mask.any():
            info.setdefault("silent_pool_trials", {})[name] = {
                s: int((x[(stim == s) & (~g | (c >= .08))][:, mask].sum(1) == 0).sum())
                for s in TABLES}
    # Allen's categorical quality annotation is independent of the requested
    # numerical QC. Refit both supervised detectors and recalibrate all cutoffs.
    keep = np.array([u["quality"] == "good" for u in info["units"]])
    x_good = x[:, keep]
    good_masks = {k: v[keep] for k, v in masks.items()}
    good_scores, good_flags, _ = crossfit(x_good, stim, c, theta, good_masks)
    info["quality_good_sensitivity"] = dict(
        n_units=keep.sum(), n_tagged=good_masks["tag_"+info["tag_type"]].sum(),
        ood=benchmark(x_good, stim, c, states, good_scores, good_flags, sid, primary_only=True))
    return info, curves, benchmark(x, stim, c, states, scores, flags, sid)


def macro(rows, keys, measures, counts=()):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    result = []
    for labels, group in grouped.items():
        entry = dict(session="session_macro", **dict(zip(keys, labels)))
        for key in measures:
            vals = [r[key] for r in group if r[key] is not None and np.isfinite(r[key])]
            entry[key] = np.mean(vals) if vals else NAN
            entry["n_sessions_" + key] = len(vals)
        for key in counts:
            vals = [r[key] for r in group if r[key] is not None]
            entry[key] = sum(vals) if vals else None
        result.append(entry)
    return result


METHODS = dict(
    optotagging="Highest short-pulse level per recording. Paired two-sided t-test on pulse-wise Hz, "
    "1–10 ms vs -100 to -10 ms. Unadjusted p<0.005, evoked >=15 Hz and >=2x baseline.",
    windows="Half-open 400 ms; onset +50 ms for gratings, dots, flashes (includes flash offset). "
    "Movies tiled per contiguous repeat; blank intervals tiled separately. Invalid intervals excluded.",
    behavior="Time-weighted observed velocity over response window, >=50% sampled coverage. "
    "Stationary mean |v|<2, running mean v>5 cm/s. Strict subsets require every observed sample to pass. "
    "Running delta is fixed-effect adjusted for contrast x orientation. Two-sided circular-shift p "
    "preserves state bouts within the grating block. Single-animal effects are descriptive.",
    populations="Broad-E >=0.45 ms; narrow-PV <0.40 ms; these are waveform proxies. Primary E includes "
    "all broad units; broad_excluding_tag removes any light-responsive broad units as a sensitivity check.",
    contrasts="Raw rates in Hz per unit. Curves use the ratio of condition means. trial_cv is population "
    "rate SD/mean across trials at fixed contrast. drift_cv is population SD/mean across contrast means. "
    "Fits require all levels. log_log_slope is the unweighted log(rate) vs log(contrast) slope. "
    "RMSE compares held-out contrast means under intercept + b*c vs intercept + b*c^2. "
    "Extracellular rate scaling cannot identify synaptic pooling or membrane drive.",
    cv="Five chronological grating folds at c>=0.08. Three fit the decoder/subspace, one calibrates "
    "all thresholds and one tests. Each OOD class contributes each trial once in chronological fifths. "
    "Multinomial logistic decoder on standardized counts of all good units. The uncentered subspace "
    "spans four training orientation mean count vectors. Projection fraction is ||Pr||/||r||, "
    "negated for OOD. Residual is 1 minus its square. Mean-template control projects onto the average "
    "of the four templates; orientation-specific fraction removes that component in quadrature. "
    "Silent vectors have undefined projection. "
    "No pseudocount: positive/zero and zero/positive ratios give infinite ordered scores; 0/0 omitted.",
    metrics="AUROC uses all out-of-fold scores within session. TPR and FPR use strict exceedance of "
    "the ceil(0.95*(n_cal+1)) order statistic on held-out calibration gratings across contrasts. "
    "Movie-vs-movie FPR is the coherent-movie flag rate at the grating-calibrated threshold. "
    "Matching samples without replacement at identical total good-VISp spike count per window. "
    "Exact contrast is the NWB nominal display contrast, not retinal RMS contrast. "
    "Grating_c rows always use the same contrast-blind thresholds. Stimulus classes occupy separate "
    "time blocks; condition effects may include recording drift or behavioral context.",
    pooling="Macro rows average finite session estimates equally and sum sample counts. Each metric "
    "has its own contributor count. Repeated windows and cells within animal are not animal replicates.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(
        os.environ.get("ALLEN_NWB_DIR", "data/allen")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = ap.parse_args()
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze, [(args.data_dir, sid) for sid in SESSIONS]))
    sessions = [s for s, _, _ in results]
    curves = [r for _, rows, _ in results for r in rows]
    ood = [r for _, _, rows in results for r in rows]
    fits = [r for s in sessions for r in s["scaling"]]
    curve_pool = macro(curves, ("state","population","contrast","unit"), ("value","trial_cv"),
                       ("n_trials","n_units"))
    fit_pool = macro(fits, ("state","population","span"),
                     ("drift_cv","log_log_slope","slope_per_contrast","linear_rmse","quadratic_rmse"))
    ood_keys = ("reference","target","subset","score")
    ood_measures = ("auroc","fpr","tpr","reference_mean_spikes","target_mean_spikes")
    ood_counts = ("n_reference","n_target")
    ood_pool = macro(ood, ood_keys, ood_measures, ood_counts)
    quality_pool = macro([r for s in sessions for r in s["quality_good_sensitivity"]["ood"]],
                         ood_keys, ood_measures, ood_counts)
    pv_sessions = [s["session"] for s in sessions if s["tag_type"] == "PV" and s["tagged"]]
    paired = macro([r for r in ood if r["session"] in pv_sessions], ood_keys, ood_measures, ood_counts)
    for row in paired:
        row["session"] = "tagged_PV_sessions_macro"
    tag_pool = {tag: {k: sum(s[k] for s in sessions if s["tag_type"] == tag) for k in
                      ("good","broad","narrow","tagged","tagged_narrow","tagged_broad")}
                for tag in GENES}
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for name, rows in (("contrast_curves", curves + curve_pool), ("ood_summary", ood + ood_pool + paired)):
        path = args.out_dir / f"exp6b_{name}.csv"
        with path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(clean(rows))
    report = dict(methods=METHODS, sessions=sessions, pooled=dict(tagging_by_line=tag_pool,
                  scaling=fit_pool, ood=ood_pool, tagged_PV_comparison_sessions=pv_sessions,
                  ood_same_PV_sessions=paired, quality_good_sensitivity=quality_pool), workers=args.workers,
                  analysis_seconds=time.monotonic()-start)
    with (args.out_dir / "exp6b_allen_epv_results.json").open("w") as fp:
        json.dump(clean(report), fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(f"Completed {len(sessions)} sessions with {args.workers} workers in "
          f"{time.monotonic()-start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
