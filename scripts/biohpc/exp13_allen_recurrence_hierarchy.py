#!/usr/bin/env python3
"""Exp 13. Allen hierarchy, equal-duration OOD trajectories and behavioral state.

Stage alongside Exp 11 and its Exp 8 and 6B dependencies. All times are relative
to presentation onset (movie tile start for movies). These are observational
contrasts. Window names describe hypotheses, not identified circuit mechanisms.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Exp 11 sets single-thread BLAS limits before importing NumPy.
import exp11_v1_gamma_poisson_hierarchy as exp11
import numpy as np


HIERARCHY = exp11.HIERARCHY
CONTRASTS = exp11.CONTRASTS
TARGETS = exp11.VISUAL
THALAMUS = ("LGd", "LP")
CORTEX = tuple(a for a in HIERARCHY if a not in THALAMUS)
HIGHER = ("VISl", "VISal", "VISpm", "VISam")
COMPARISONS = {"cortex_minus_thalamus": (THALAMUS, CORTEX),
               "higher_minus_VISp": (("VISp",), HIGHER)}
WINDOWS = ("w0_ff", "w1_early", "w2_sust", "w3_late")
EDGES = np.array([30, 80, 130, 180, 230, 280]) / 1000
FULL = "full_window"
ANS, VS, EB = "anscombe_residual", "nb_vs_residual", "nb_z_eb_residual"
SHORT = (ANS, VS, EB)
DETECTORS = tuple(d for d in exp11.DETECTORS if d != "nb_z_pop_residual")
EXACT = "exact_contrast=1+spikes"
FPR_COLS = tuple(f"fpr_c{c:g}" for c in CONTRASTS)
AUC_COLS = tuple(t + "_auroc" for t in TARGETS)
NAN = float("nan")


def discover(directory, sessions=None):
    """Accept either space- or comma-separated numeric session IDs."""
    files = {p.stem[8:]: p for p in directory.glob("session_*.nwb") if p.is_file()}
    if sessions:
        requested = {s for arg in sessions for s in arg.split(",") if s}
        missing = requested.difference(files)
        if missing:
            raise ValueError(f"Missing NWB sessions {sorted(missing)}")
        files = {sid: files[sid] for sid in requested}
    if not files or not all(s.isdigit() for s in files):
        raise ValueError("Expected session_<numeric ID>.nwb files in --allen-dir")
    return [(s, files[s]) for s in sorted(files, key=int)]


@dataclass
class Trials:
    stim: np.ndarray
    contrast: np.ndarray
    theta: np.ndarray

    def __post_init__(self):
        # Exp 11 chronological fifths within each stimulus, including targets.
        self.ref = (self.stim == "grating") & np.isin(self.contrast, CONTRASTS)
        self.fold = np.full(len(self.stim), -1)
        for label in np.unique(self.stim):
            rows = np.flatnonzero(self.ref if label == "grating" else self.stim == label)
            for i, part in enumerate(np.array_split(rows, 5)):
                self.fold[part] = i

    def subset(self, mask):
        return Trials(self.stim[mask], self.contrast[mask], self.theta[mask])

    def splits(self):
        for i in range(5):
            test = self.fold == i
            cal = self.ref & (self.fold == (i + 1) % 5)
            fit = self.ref & ~cal & ~test
            yield fit, cal, test


def trial_onsets(f):
    """Keep Exp 6B's movie segmentation, remove its discrete-stimulus 50 ms lag."""
    allen = exp11.wave3().allen
    t, stim, c, theta, inventory = allen.windows(f, [])
    for label in ("grating", "flash", "dots"):
        table = allen.TABLES[label] + "_presentations"
        t[stim == label] = f["intervals/" + table + "/start_time"][:]
    invalid = f.get("intervals/invalid_times")
    intervals = [] if invalid is None else list(zip(invalid["start_time"][:], invalid["stop_time"][:]))
    valid = allen.valid_windows(t + EDGES[0], t + EDGES[-1], intervals)
    # No spontaneous targets in the visual macro. Drop unaudited gratings up front.
    use = valid & (stim != "blank") & ((stim != "grating") | np.isin(c, CONTRASTS))
    for label, item in inventory.items():
        item.update(invalid=int(((stim == label) & ~valid).sum()),
                    analyzed=int(((stim == label) & use).sum()))
    trials = Trials(stim[use], c[use], theta[use])
    if set(trials.theta[trials.ref]) != set(exp11.ANGLES):
        raise ValueError("Unexpected grating orientation design")
    return t[use], trials, inventory


def running_speed(f, onset):
    """Time-weighted mean absolute speed in the full window, with >=50% coverage."""
    missing = np.full(len(onset), NAN)
    group = f.get("processing/running")
    if group is None or "running_speed/data" not in group or "running_speed/timestamps" not in group:
        return missing, "missing_running_speed"
    source = group["running_speed/data"]
    unit = source.attrs.get("unit", "")
    if isinstance(unit, bytes):
        unit = unit.decode()
    if unit not in ("cm/s", "m/s"):
        return missing, "unknown_speed_unit"
    v = np.abs(source[:] * source.attrs.get("conversion", 1.) + source.attrs.get("offset", 0.))
    v *= 100 if unit == "m/s" else 1
    a = group["running_speed/timestamps"][:]
    if v.shape != a.shape or a.ndim != 1 or not len(a) or not np.all(np.diff(a) > 0):
        return missing, "invalid_speed_samples"
    if "running_speed_end_times/timestamps" in group:
        b = group["running_speed_end_times/timestamps"][:]
        status = "recorded_intervals"
    elif len(a) > 1:
        # Cap the inferred duration so long gaps do not masquerade as coverage.
        b = np.minimum(a + np.median(np.diff(a)), np.r_[a[1:], np.inf])
        status = "inferred_end_times"
    else:
        return missing, "missing_end_times"
    if b.shape != a.shape or not np.all((b > a) & np.isfinite(b)) or np.any(np.diff(b) < 0):
        return missing, "invalid_speed_intervals"
    left, right = onset + EDGES[0], onset + EDGES[-1]
    result = missing.copy()
    for i, (lo, hi) in enumerate(zip(b.searchsorted(left, "right"), a.searchsorted(right))):
        dt = np.minimum(b[lo:hi], right[i]) - np.maximum(a[lo:hi], left[i])
        good = (dt > 0) & np.isfinite(v[lo:hi])
        if dt[good].sum() >= .125 - 1e-10:
            result[i] = np.average(v[lo:hi][good], weights=dt[good])
    return result, status


def bin_population(spikes, bounds, selected, onset):
    """One search per unit over all trial edges. Adjacent bins are half open."""
    order = np.argsort(onset)
    edges = (onset[order, None] + EDGES).ravel()
    x = np.empty((len(selected), len(onset), 5), dtype=np.int32)
    for j, row in enumerate(selected):
        times = spikes[bounds[row]:bounds[row+1]]
        idx = np.searchsorted(times, edges).reshape(-1, len(EDGES))
        x[j, order, :4] = np.diff(idx[:, :5], axis=1)
        x[j, order, 4] = idx[:, -1] - idx[:, 0]
    return dict(zip((*WINDOWS, FULL), np.ascontiguousarray(x.transpose(2, 1, 0))))


def read_session(path, sid):
    import h5py
    allen = exp11.wave3().allen
    with h5py.File(path, "r") as f:
        if str(int(f["general/session_id"][()])) != sid:
            raise ValueError(f"Session ID mismatch for {sid}")
        if sid in allen.SESSIONS:
            genotype = f["general/subject/genotype"].asstr()[()]
            if not genotype.startswith(allen.GENES[allen.SESSIONS[sid]] + "-"):
                raise ValueError(f"Unexpected genotype for {sid}")
        onset, trials, inventory = trial_onsets(f)
        speed, source = running_speed(f, onset)
        units = f["units"]
        rows = exp11.area_units(f["general/extracellular_ephys/electrodes"], units, HIERARCHY)
        good = units["quality"].asstr()[:] == "good"
        bounds = np.r_[0, units["spike_times_index"][:]].astype(np.int64)
        spikes = units["spike_times"]
        populations = {a: (bin_population(spikes, bounds, ix, onset), good[ix])
                       for a, ix in rows.items() if len(ix) >= 20}
    info = dict(session=sid, inventory=inventory, running_speed=source,
                full_qc={a: len(ix) for a, ix in rows.items()},
                good_only={a: int(good[ix].sum()) for a, ix in rows.items()})
    return trials, populations, speed, info


def selections(good, sid, area, draws, seed):
    for qc, pool in (("full_qc", np.arange(len(good))), ("good_only", np.flatnonzero(good))):
        if len(pool) < 20:
            continue
        yield qc, "full", [pool]
        for n in ((30, 50) if qc == "full_qc" else (30,)):
            if len(pool) >= n:
                yield qc, f"matched_{n}", [
                    pool[exp11.matched_indices(len(pool), n, seed, sid, area, i)]
                    for i in range(draws)]


def short_crossfit(x, trials):
    """Exp 11's three requested scores without its unused nested quantile fits."""
    scores = {key: np.full(len(x), NAN) for key in SHORT}
    flags = {key: np.full(len(x), NAN) for key in SHORT}
    phis = []
    for fit, cal, test in trials.splits():
        k, theta = x[fit], trials.theta[fit]
        model = exp11.fit_dispersion(k, theta, trials.contrast[fit])
        phi = model["phi_pop"]
        phis.append(phi)
        take = np.flatnonzero(cal | test)
        y = x[take]
        ans = exp11.fit_basis(2 * np.sqrt(k + 3/8), theta)
        vs = exp11.fit_basis(exp11.nb_vs(k, phi), theta)
        local = {ANS: exp11.residual(2 * np.sqrt(y + 3/8), ans),
                 VS: exp11.residual(exp11.nb_vs(y, phi), vs),
                 EB: exp11.nb_z(y, exp11.fit_basis(k, theta), model["phi_eb"])}
        for key, values in local.items():
            known = np.isfinite(values)
            ref = np.sort(values[known & cal[take]])
            rank = int(np.ceil(.95 * (len(ref) + 1)))
            hold = known & test[take]
            scores[key][take[hold]] = values[hold]
            if len(ref):
                cutoff = ref[rank-1] if rank <= len(ref) else np.inf
                flags[key][take[hold]] = values[hold] > cutoff
    return scores, flags, np.mean(phis)


def thin_pair(ff, later, rng):
    """Conditional binomial thinning, exactly paired even on individual trials.

    Assign each spike in the larger window the same Bernoulli retention
    probability. Conditional on retaining m spikes, the independent binomial
    counts across units have the multivariate hypergeometric law. Sample that
    law directly with m = the smaller total. No trial can affect another.
    """
    counts = np.stack([ff, later]).astype(np.int64, copy=False)
    totals = counts.sum(2)
    small = totals.min(0)
    # Independent streams keep a changed holdout from advancing the RNG used
    # for any fit row, even when the holdout switches which window is denser.
    seeds = rng.integers(0, np.iinfo(np.int64).max, size=len(ff))
    for side, row in zip(*np.nonzero(totals > small)):
        draw = np.random.default_rng(seeds[row])
        counts[side, row] = draw.multivariate_hypergeometric(counts[side, row], small[row])
    return counts[0], counts[1]


def mean(values, axis=None):
    """Available-case mean, including empty target strata."""
    x = np.asarray(values, float)
    good = np.isfinite(x)
    n = good.sum(axis=axis)
    return np.divide(np.where(good, x, 0.).sum(axis=axis), n,
                     out=np.full(np.shape(n), NAN), where=n > 0)


def auroc(ref, target):
    """Mann-Whitney probability with half credit for tied scores."""
    if not len(ref) or not len(target):
        return NAN
    a = np.sort(ref)
    return (a.searchsorted(target) + a.searchsorted(target, "right")).mean() / (2 * len(a))


def metrics(x, trials, sid, scores, flags, subsets):
    """Exp 8 comparison sets, sharing integer-count matches across detectors."""
    exp8 = exp11.wave3()
    total = x.sum(1)
    c = trials.contrast
    curves = {key: np.array([mean(flags[key][trials.ref & (c == level)])
                             for level in CONTRASTS]) for key in scores}
    output = {}
    for subset in subsets:
        eligible = c == 1 if subset == EXACT else np.ones(len(x), bool)
        ref = np.flatnonzero(trials.ref & eligible)
        pairs = []
        for name in TARGETS:
            target = np.flatnonzero((trials.stim == exp8.TARGETS[name]) & eligible)
            if subset == "all":
                pairs.append((ref, target))
            else:
                pairs.append(exp8.allen.match_counts(ref, target, total, int(sid)))
        for key, score in scores.items():
            auc, n_ref, n_target = [], [], []
            for a, b in pairs:
                left, right = np.isfinite(score[a]), np.isfinite(score[b])
                if subset != "all":
                    left = right = left & right
                auc.append(auroc(score[a[left]], score[b[right]]))
                n_ref.append(left.sum())
                n_target.append(right.sum())
            output[key, subset] = dict(auc=np.array(auc), curve=curves[key],
                                       n_ref=np.array(n_ref), n_target=np.array(n_target))
    return output


def curve_fields(data):
    row = dict(auroc=float(mean(data["auc"])), fpr_tilt=np.ptp(data["curve"]))
    row.update(zip(AUC_COLS, data["auc"]))
    row.update(zip(FPR_COLS, data["curve"]))
    for i, target in enumerate(TARGETS):
        row[target + "_n_reference"] = data["n_ref"][i]
        row[target + "_n_target"] = data["n_target"][i]
    return row


def hierarchy_rows(x, trials, good, sid, area, draws, seed):
    """Average draws within session and save the full-fit OOF decisions for C."""
    cache = {}
    rows, pooled_flags = [], None
    for qc, mode, choices in selections(good, sid, area, draws, seed):
        runs, phis = [], []
        for ix in choices:
            # E.g. N=30 draws from a 30-unit pool are identical.
            key = tuple(ix)
            if key not in cache:
                k = np.ascontiguousarray(x[:, ix])
                scores, flags, audit = exp11.crossfit(k, trials.stim, trials.contrast, trials.theta)
                if qc == "full_qc" and mode == "full":
                    pooled_flags = flags[EB]
                scored = {d: scores[d] for d in DETECTORS}
                values = metrics(k, trials, sid, scored, flags, exp11.SUBSETS)
                cache[key] = values, np.mean([f["phi_pop"] for f in audit])
            run, phi = cache[key]
            runs.append(run)
            phis.append(phi)
        phi = np.mean(phis)
        for detector, subset in runs[0]:
            data = exp11.average_curves([r[detector, subset] for r in runs])
            rows.append(dict(session=sid, area=area, hierarchy_score=HIERARCHY[area], qc=qc,
                             mode=mode, n_units=len(choices[0]), n_draws=len(choices),
                             detector=detector, subset=subset, phi_pop=phi,
                             alpha_hat=exp11.gamma_shape(phi), **curve_fields(data)))
    return rows, pooled_flags


def paired_means(a, b):
    """Only compare visual targets supported on both sides of a contrast."""
    valid = np.isfinite(a) & np.isfinite(b)
    return float(mean(a[valid])), float(mean(b[valid]))


@dataclass
class WindowFit:
    values: dict
    rates: dict
    anscombe: np.ndarray
    total: np.ndarray


def window_fit(x, trials, sid):
    scores, flags, _ = short_crossfit(x, trials)
    values = metrics(x, trials, sid, scores, flags, ("all", EXACT))
    total = x.sum(1)
    rates = dict(reference_mean_spikes=total[trials.ref].mean(),
                 ood_mean_spikes=float(mean(total[~trials.ref])))
    return WindowFit(values, rates, scores[ANS], total)


def timecourse(bins, trials, sid, area, seed):
    raw = {w: window_fit(bins[w], trials, sid) for w in WINDOWS}
    rows = []
    base = dict(session=sid, area=area, n_units=bins[FULL].shape[1])
    for window, result in raw.items():
        for (detector, subset), data in result.values.items():
            rows.append(dict(**base, kind="window", window=window, matching="unthinned",
                             detector=detector, subset=subset, **result.rates, **curve_fields(data)))
    for i, window in enumerate(WINDOWS[1:3], 1):
        rng = np.random.default_rng([seed, int(sid), *area.encode("ascii"), 13, i])
        thinned = thin_pair(bins[WINDOWS[0]], bins[window], rng)
        for matching, ff, later in (
                ("unthinned", raw[WINDOWS[0]], raw[window]),
                ("binomial_thinned", window_fit(thinned[0], trials, sid),
                 window_fit(thinned[1], trials, sid))):
            gap = np.max(np.abs(later.total - ff.total))
            if matching == "binomial_thinned" and gap:
                raise RuntimeError("Trial-level spike-count mismatch after thinning")
            for (detector, subset), data in later.values.items():
                ref = ff.values[detector, subset]
                a, b = paired_means(ref["auc"], data["auc"])
                shared = np.isfinite(ref["auc"]) & np.isfinite(data["auc"])
                rows.append(dict(**base, kind="delta", window=window, matching=matching,
                                 detector=detector, subset=subset, **later.rates,
                                 max_abs_spike_gap=gap, n_shared_targets=shared.sum(),
                                 ff_reference_mean_spikes=ff.rates["reference_mean_spikes"],
                                 ff_ood_mean_spikes=ff.rates["ood_mean_spikes"],
                                 ff_auroc=a, auroc=b, delta_auroc=b-a,
                                 ff_fpr_tilt=np.ptp(ref["curve"]), fpr_tilt=np.ptp(data["curve"])))
    return rows, {w: (raw[w].anscombe, raw[w].total) for w in (WINDOWS[0], WINDOWS[2])}


def state_designs(trials, speed):
    """Build new chronological fifths separately within each behavioral state."""
    selected, info = {}, {}
    for state, mask in (("stationary", speed < 2), ("running", speed >= 5)):
        sub = trials.subset(mask)
        n_ref, n_ood = int(sub.ref.sum()), int((~sub.ref).sum())
        info[state] = dict(n_reference=n_ref, n_ood=n_ood)
        if n_ref < 30 or n_ood < 20:
            info[state]["status"] = "insufficient_trials"
        elif any(set(sub.theta[fit]) != set(exp11.ANGLES) for fit, _, _ in sub.splits()):
            info[state]["status"] = "missing_fit_orientation"
        else:
            selected[state] = mask, sub
            info[state].update(status="eligible", min_calibration=n_ref // 5)
    return selected, info


def behavior_rows(x, designs, sid, area, pooled_flags):
    if len(designs) != 2:
        return
    results, support = {}, {}
    for state, (mask, trials) in designs.items():
        k = x[mask]
        scores, flags, phi = short_crossfit(k, trials)
        values = metrics(k, trials, sid, scores, flags, ("all",))
        # A split-conformal 95% cutoff needs at least 19 calibration trials.
        # Do not report a spurious zero tilt when thresholds are infinite.
        tilt = np.ptp(values[EB, "all"]["curve"]) if trials.ref.sum() // 5 >= 19 else NAN
        shared = pooled_flags[mask]
        common_tilt = np.ptp([float(mean(shared[trials.ref & (trials.contrast == c)]))
                              for c in CONTRASTS])
        results[state] = {"alpha_hat": exp11.gamma_shape(phi), "nb_z_eb_fpr_tilt": common_tilt,
                          "nb_z_eb_state_refit_fpr_tilt": tilt,
                          "anscombe_auroc": values[ANS, "all"]["auc"],
                          "nb_vs_auroc": values[VS, "all"]["auc"]}
        support[state + "_n_reference"] = trials.ref.sum()
        support[state + "_n_ood"] = (~trials.ref).sum()
    for key, a in results["stationary"].items():
        b = results["running"][key]
        if key.endswith("_auroc"):
            a, b = paired_means(a, b)
        yield dict(session=sid, kind="behavior", area=area, n_units=x.shape[1],
                   metric=key, condition_a="stationary", condition_b="running",
                   value_a=a, value_b=b, delta=b-a if np.isfinite([a, b]).all() else NAN,
                   **support)


def partial_correlation(x, y, nx, ny, fold):
    """Partial r of OOF scores, within one stimulus and contrast.

    Compute partial covariance inside each held-out fifth, projecting both
    scores off an intercept and BOTH population totals. Pool the resulting
    within-fold cross products, never mixing fold-specific score offsets.
    """
    obs = np.column_stack([x, y, nx, ny])
    valid = np.isfinite(obs).all(1) & (fold >= 0)
    cross = np.zeros((2, 2))
    n = 0
    for i in range(5):
        v = obs[valid & (fold == i)]
        if len(v) < 5:
            continue
        v = v - v.mean(0)
        design = v[:, 2:]
        coef = np.linalg.lstsq(design, v[:, :2], rcond=None)[0]
        residual = v[:, :2] - design @ coef
        cross += residual.T @ residual
        n += len(v)
    denom = np.sqrt(cross[0, 0] * cross[1, 1])
    return (np.clip(cross[0, 1] / denom, -1, 1) if denom > 0 else NAN), n


def coupling_rows(residuals, trials, sid):
    """Restrict to simultaneous VISp, >=1 higher and >=1 thalamic area."""
    if ("VISp" not in residuals or not set(HIGHER).intersection(residuals)
            or not set(THALAMUS).intersection(residuals)):
        return
    for area, partner in residuals.items():
        if area == "VISp":
            continue
        for stim in np.unique(trials.stim):
            eligible = (trials.stim == stim) & np.isfinite(trials.contrast)
            for c in np.unique(trials.contrast[eligible]):
                take = eligible & (trials.contrast == c)
                pair = []
                for window in (WINDOWS[0], WINDOWS[2]):
                    x, nx = residuals["VISp"][window]
                    y, ny = partner[window]
                    pair.append(partial_correlation(x[take], y[take], nx[take], ny[take],
                                                    trials.fold[take]))
                (a, na), (b, nb) = pair
                yield dict(session=sid, kind="coupling", area=area, anchor="VISp",
                           stimulus=stim, contrast=c, metric="partial_r",
                           condition_a=WINDOWS[0], condition_b=WINDOWS[2],
                           value_a=a, value_b=b, delta=b-a, n_trials_a=na, n_trials_b=nb)


def analyze(job):
    sid, path, draws, seed = job
    start = time.monotonic()
    trials, populations, speed, info = read_session(path, sid)
    designs, info["states"] = state_designs(trials, speed)
    hierarchy, windows, behavior, residuals = [], [], [], {}
    for area, (bins, good) in populations.items():
        x = bins[FULL]
        area_rows, pooled_flags = hierarchy_rows(x, trials, good, sid, area, draws, seed)
        hierarchy.extend(area_rows)
        rows, residuals[area] = timecourse(bins, trials, sid, area, seed)
        windows.extend(rows)
        behavior.extend(behavior_rows(x, designs, sid, area, pooled_flags))
    behavior.extend(coupling_rows(residuals, trials, sid))
    info["seconds"] = time.monotonic() - start
    print(f"{sid} completed {len(populations)} areas in {info['seconds']:.2f}s", flush=True)
    return info, hierarchy, windows, behavior


def groups(rows, *keys):
    by_key = defaultdict(list)
    for row in rows:
        by_key[tuple(row.get(k) for k in keys)].append(row)
    for values, group in by_key.items():
        yield dict(zip(keys, values)), group


def columns(rows, names):
    return np.array([[r[k] for k in names] for r in rows], dtype=float)


@lru_cache(maxsize=32)
def bootstrap_weights(n, seed, repeats):
    """Each draw is a resample of n sessions, represented by multiplicities."""
    rng = np.random.default_rng([seed, n, 13])
    return rng.multinomial(n, np.full(n, 1/n), size=repeats).astype(float)


def interval(x, seed, repeats):
    """Percentile CI. Recompute the across-target macro on each session resample."""
    x = np.asarray(x, float)
    x = x.reshape(len(x), -1) if len(x) else np.empty((0, 1))
    valid = np.isfinite(x).any(1)
    x = x[valid]
    if len(x) < 2:
        return NAN, NAN
    weights = bootstrap_weights(len(x), seed, repeats)
    n = weights @ np.isfinite(x).astype(float)
    total = weights @ np.where(np.isfinite(x), x, 0.)
    averages = np.divide(total, n, out=np.full_like(total, NAN), where=n > 0)
    return np.quantile(mean(averages, axis=1), [.025, .975])


@lru_cache(maxsize=20)
def signs(n, seed):
    if n <= 16:
        bits = np.arange(2**n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)
        return 2 * (bits & 1).astype(float) - 1
    return np.random.default_rng([seed, n]).choice([-1., 1.], (65536, n))


def paired_tests(delta, seed):
    """Two-sided sign randomization of the mean and Wilcoxon signed ranks."""
    x = np.asarray(delta, float)
    x = x[np.isfinite(x) & (x != 0)]
    if not len(x):
        return 1., 1.
    a = np.abs(x)
    order = np.sort(a)
    ranks = (order.searchsorted(a) + order.searchsorted(a, "right") + 1) / 2
    values = np.column_stack([x, ranks * np.sign(x)])
    null = np.abs(signs(len(x), seed) @ values)
    observed = np.abs(values.sum(0))
    tol = 16 * np.finfo(float).eps * np.sum(np.abs(values), axis=0)
    hits = (null >= observed - tol).sum(0)
    correction = int(len(x) > 16)
    return (hits + correction) / (len(null) + correction)


def paired_summary(pairs, seed, repeats):
    pairs = np.asarray(pairs, float).reshape(-1, 2)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    a, b = pairs.T
    delta = b - a
    lo, hi = interval(delta, seed, repeats)
    p, w = paired_tests(delta, seed) if len(delta) else (NAN, NAN)
    return dict(n_sessions=len(delta), mean_a=float(mean(a)), mean_b=float(mean(b)),
                delta=float(mean(delta)), ci_low=lo, ci_high=hi, p_sign_flip=p, p_wilcoxon=w)


def power_summary(rows, seed, repeats):
    x = columns(rows, AUC_COLS)
    lo, hi = interval(x, seed, repeats)
    fpr = mean(columns(rows, FPR_COLS), axis=0)
    return dict(n_sessions=int(np.isfinite(x).any(1).sum()),
                auroc=float(mean(mean(x, axis=0))), ci_low=lo, ci_high=hi,
                fpr_tilt=np.ptp(fpr), mean_n_units=np.mean([r["n_units"] for r in rows]),
                target_support=dict(zip(TARGETS, np.isfinite(x).sum(0))))


def hierarchy_summary(rows, seed, repeats):
    area_stats, tests, comparisons = [], [], []
    keys = ("qc", "mode", "detector", "subset")
    for labels, group in groups(rows, *keys):
        stats = {}
        for area_key, area_rows in groups(group, "area"):
            area = area_key["area"]
            stats[area] = power_summary(area_rows, seed, repeats)
            phi = np.mean([r["phi_pop"] for r in area_rows])
            area_stats.append(dict(**labels, area=area, hierarchy_score=HIERARCHY[area],
                                   phi_pop=phi, alpha_hat=exp11.gamma_shape(phi), **stats[area]))
        areas = [a for a in HIERARCHY if a in stats and np.isfinite(stats[a]["auroc"])]
        test = exp11.exact_spearman([HIERARCHY[a] for a in areas],
                                    [stats[a]["auroc"] for a in areas])
        tests.append(dict(**labels, metric="auroc", areas=areas, **test))
        for name, (baseline, comparison) in COMPARISONS.items():
            pairs = []
            for _, simultaneous in groups(group, "session"):
                left = [r for r in simultaneous if r["area"] in baseline]
                right = [r for r in simultaneous if r["area"] in comparison]
                if left and right:
                    a = mean(columns(left, AUC_COLS), axis=0)
                    b = mean(columns(right, AUC_COLS), axis=0)
                    pairs.append(paired_means(a, b))
            comparisons.append(dict(**labels, contrast=name, **paired_summary(pairs, seed, repeats)))
    return area_stats, tests, comparisons


def summarize(results, seed, repeats):
    sessions, hierarchy, windows, behavior = zip(*results)
    tables = dict(hierarchy_15sess=[r for session in hierarchy for r in session],
                  ff_vs_recurrent_timecourse=[r for session in windows for r in session],
                  behavior_and_coupling=[r for session in behavior for r in session])
    areas, tests, paired = hierarchy_summary(tables["hierarchy_15sess"], seed, repeats)
    trajectory, differences = [], []
    for key, group in groups(tables["ff_vs_recurrent_timecourse"], "area", "kind", "window",
                             "matching", "detector", "subset"):
        if key["kind"] == "window":
            trajectory.append(dict(**key, **power_summary(group, seed, repeats)))
        else:
            pairs = columns(group, ("ff_auroc", "auroc"))
            differences.append(dict(**key, baseline=WINDOWS[0], metric="auroc",
                                    max_abs_spike_gap=max(r["max_abs_spike_gap"] for r in group),
                                    **paired_summary(pairs, seed, repeats)))
    states, coupling = [], []
    for key, group in groups(tables["behavior_and_coupling"], "kind", "area", "metric",
                             "condition_a", "condition_b", "stimulus", "contrast"):
        pairs = columns(group, ("value_a", "value_b"))
        out = states if key["kind"] == "behavior" else coupling
        out.append(dict(**key, **paired_summary(pairs, seed, repeats)))
    report = dict(methods=METHODS, sessions=sessions, n_sessions=len(sessions), seed=seed,
                  n_bootstrap=repeats, hierarchy_scores=HIERARCHY, contrasts=CONTRASTS,
                  visual_targets=TARGETS, hierarchy=areas, hierarchy_correlations=tests,
                  hierarchy_contrasts=paired, timecourse=trajectory,
                  window_contrasts=differences, behavior=states, coupling=coupling)
    return tables, report


METHODS = dict(
    windows_s={FULL: [EDGES[0], EDGES[-1]], **{w: EDGES[i:i+2] for i, w in enumerate(WINDOWS)}},
    trials="Half-open from stimulus onset or Exp 6B 400 ms movie tile start. Reject any full-window "
           "invalid-time overlap. Movie tiles are continuous viewing, not new stimulus onsets.",
    qc="Exp 11 numerical QC. good_only additionally requires quality == good. Full requires >=20 "
       "units. Matched draws use Exp 11 seeds and are averaged within session. B and C use full_qc/full.",
    cv=exp11.METHODS["cv"], dispersion=exp11.METHODS["dispersion"],
    detectors=exp11.METHODS["detectors"],
    calibration="Strictly exceed calibration order statistic ceil(.95*(n+1)). AUROC ranks OOF "
                "scores. Match without replacement at identical total spikes. For exact contrast, "
                "both labels must equal one. Unsupported metrics are null.",
    area_groups=dict(thalamus=THALAMUS, cortex=CORTEX, higher=HIGHER, primary=["VISp"]),
    aggregation="Mean by visual target over sessions, then across available targets. FPR tilt is "
                "max minus min of the six mean held-out contrast FPRs. All rates are fractions. "
                "Exact two-sided Spearman tests permute area labels with midranks.",
    paired="B minus A within session. Area contrasts average recorded areas on each side by target. "
           "Paired AUROCs use targets supported on both sides. CI bounds are session bootstrap "
           "percentiles (95%, >=2 sessions). Two-sided unadjusted sign flips and Wilcoxon signed "
           "ranks omit zero differences and enumerate all signs up to 16 nonzero pairs, then "
           "use 65536 seeded signs. Only finite pairs contribute.",
    matching="Raw windows are unthinned. For each later-vs-FF comparison, refit both after binomial "
             "thinning conditioned on exactly the smaller population total in each trial. This is "
             "distinct from matching grating to target at identical contrast and spike count. "
             "Mean spikes in the CSV audit the trial pool before reference-target matching.",
    behavior="Full-window time-weighted mean |velocity| in cm/s with >=50% coverage. Stationary <2, "
             "running >=5. Both need >=30 reference and >=20 OOD trials and all fit orientations. "
             "Refit alpha and AUROC within each state. nb_z_eb_fpr_tilt stratifies common OOF "
             "decisions by state. State-refit tilt additionally needs >=19 calibration gratings "
             "per fold. Tilt requires all six contrasts.",
    coupling="VISp plus at least one of VISl/VISal/VISpm/VISam and LGd or LP. Within each stimulus "
             "class, contrast and held-out fifth (>=5 trials), remove intercept and both areas' "
             "total counts from both OOF Anscombe scores. Pool residual cross products over fifths.",
    limits="Timing, locomotion and coupling are observational. Differences cannot establish recurrence."
)


# Keep schemas constant even for subsets with no eligible state or area pairs.
CURVE_FIELDS = ("auroc", "fpr_tilt", *AUC_COLS, *FPR_COLS,
                *(f"{t}_n_{role}" for t in TARGETS for role in ("reference", "target")))
CSV_FIELDS = {
    "hierarchy_15sess": ("session", "area", "hierarchy_score", "qc", "mode", "n_units", "n_draws",
                         "detector", "subset", "phi_pop", "alpha_hat", *CURVE_FIELDS),
    "ff_vs_recurrent_timecourse": (
        "session", "area", "n_units", "kind", "window", "matching", "detector", "subset",
        "reference_mean_spikes", "ood_mean_spikes", "ff_reference_mean_spikes",
        "ff_ood_mean_spikes", "max_abs_spike_gap", "n_shared_targets", "ff_auroc", "delta_auroc",
        "ff_fpr_tilt", *CURVE_FIELDS),
    "behavior_and_coupling": (
        "session", "kind", "area", "n_units", "metric", "condition_a", "condition_b",
        "value_a", "value_b", "delta", "stationary_n_reference", "stationary_n_ood",
        "running_n_reference", "running_n_ood", "anchor", "stimulus", "contrast",
        "n_trials_a", "n_trials_b"),
}


def write_results(out, tables, report):
    clean = exp11.wave3().allen.clean
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (out / f"exp13_{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS[name])
            writer.writeheader()
            writer.writerows(clean(rows))
    with (out / "exp13_allen_recurrence_results.json").open("w") as fp:
        json.dump(clean(report), fp, separators=(",", ":"), allow_nan=False, default=np.generic.item)
        fp.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("BIOHPC_WORKDIR", "."))
    ap.add_argument("--allen-dir", type=Path, default=root / "data/allen")
    ap.add_argument("--sessions", nargs="+", help="Optional numeric IDs separated by spaces or commas")
    ap.add_argument("--out-dir", type=Path, default=root / "results/exp13")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-subsamples", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=202611)
    args = ap.parse_args()
    if min(args.workers, args.n_subsamples, args.bootstrap) < 1 or args.seed < 0:
        ap.error("workers, n-subsamples and bootstrap must be positive and seed nonnegative")
    start = time.monotonic()
    try:
        files = discover(args.allen_dir, args.sessions)
    except ValueError as exc:
        ap.error(str(exc))
    jobs = [(sid, path, args.n_subsamples, args.seed) for sid, path in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze, jobs))
    tables, report = summarize(results, args.seed, args.bootstrap)
    report.update(workers=args.workers, n_subsamples=args.n_subsamples,
                  analysis_seconds=time.monotonic()-start)
    write_results(args.out_dir, tables, report)
    print(f"Completed {len(results)} sessions in {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
