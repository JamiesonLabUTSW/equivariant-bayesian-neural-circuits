#!/usr/bin/env python3
"""Exp 16. Allen visual cortex depth, waveform classes and movie order.

Stage with Exp 13 and Exp 11. NumPy suffices for the analyses, h5py reads NWBs
and scipy.stats supplies the Exp 6B paired t-test in Pvalb recordings.
Depth labels are geometric proxies over the recorded cortical contacts.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import exp13_allen_recurrence_hierarchy as e13  # sets single-thread BLAS via Exp 11
import numpy as np

e11 = e13.exp11
ANS, VS, EB = e13.SHORT
FF, EARLY, SUST = e13.WINDOWS[:3]
FULL = e13.FULL
CORTEX, THALAMUS = e13.CORTEX, e13.THALAMUS
HVA = tuple(a for a in CORTEX if a != "VISp")
LAYERS = ("L23_sup", "L4_mid", "L56_deep")
L23, L4, L56 = LAYERS
LAYER_PAIRS = {"L23_minus_L4": (L4, L23), "L56_minus_L4": (L4, L56),
               "L23_minus_L56": (L56, L23)}
LAYER_N, TYPE_N = (15, 20), (10, 15)
PV = ("829720705", "839557629", "840012044")
COHORT = ("766640955", "779839471", "771990200", "768515987", "819701982",
          "819186360", "835479236", "847657808", "778998620", "778240327",
          "794812542", "816200189", *PV)
LEVELS = np.r_[.01, .02, .04, e11.CONTRASTS]
INTACT, SHUFFLED = "movie_intact", "movie_shuffled"
TARGETS = ("dots", "flash", "gabor", INTACT)
TABLES = {"grating": "drifting_gratings_contrast", "dots": "dot_motion",
          "flash": "flashes", "gabor": "gabors", INTACT: "natural_movie_one_more_repeats",
          SHUFFLED: "natural_movie_one_shuffled"}
DV = "dorsal_ventral_ccf_coordinate"
NAN = float("nan")


def layer_labels(depth):
    labels = np.full(len(depth), "", dtype="U8")
    good = np.isfinite(depth) & (depth >= 0) & (depth <= 1)
    labels[good] = np.array(LAYERS)[np.searchsorted([1/3, 2/3], depth[good], side="right")]
    return labels


def waveform_labels(duration):
    valid = np.isfinite(duration) & (duration > 0)
    return np.where(valid, np.where(duration < .4, "FS", "RS"), "")


def probe_depth(vertical, dv):
    """Verify sign on independent shank levels, normalize CCF dorsal to ventral.

    Use *all* sampled visual cortical contacts on a probe, including contacts
    without units. Crossing an area boundary must not restart depth at zero.
    """
    depth = np.full(len(dv), NAN)
    valid = np.isfinite(vertical) & np.isfinite(dv) & (vertical >= 0) & (dv >= 0)
    levels, ix = np.unique(vertical[valid], return_inverse=True)
    audit = dict(status="insufficient_coordinates", n_contacts=len(dv),
                 n_valid=int(valid.sum()), n_levels=len(levels))
    if len(levels) < 3:
        return depth, audit
    y = dv[valid]
    means = np.bincount(ix, weights=y) / np.bincount(ix)
    if np.ptp(means) == 0:
        return depth, dict(audit, status="flat_ccf")
    if len(np.unique(y)) < 3:
        return depth, audit
    r = np.corrcoef(vertical[valid], y)[0, 1]
    audit.update(r_vertical_dv=r, dv_range=[y.min(), y.max()],
                 vertical_range=[levels[0], levels[-1]])
    if not np.isfinite(r) or abs(r) < .9 or (means[-1] - means[0]) * r <= 0:
        return depth, dict(audit, status="ambiguous_orientation")
    depth[valid] = (y - y.min()) / np.ptp(y)
    audit.update(status="verified", higher_vertical="superficial" if r < 0 else "deep",
                 reversed_from_expected=bool(r > 0))
    return depth, audit


def channel_dv(path, sid, ids):
    """Allen cache columns indexed by electrode ID, never by CSV row order."""
    values = np.full(len(ids), NAN)
    lookup = {int(channel): i for i, channel in enumerate(ids)}
    with path.open(newline="", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        fields = reader.fieldnames or []
        key = next((s for s in ("id", "ecephys_channel_id", "channel_id", "", "Unnamed: 0")
                    if s in fields), None)
        if key is None or DV not in fields:
            return values
        for row in reader:
            if row.get("ecephys_session_id") not in (None, "", sid):
                continue
            try:
                j = lookup.get(int(row[key]))
                if j is not None:
                    values[j] = float(row[DV])
            except (TypeError, ValueError):
                continue
    return values


def unit_depth(electrodes, peaks, csv_path, sid):
    ids = electrodes["id"][:]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Nonunique electrode IDs")
    cortex = np.isin(electrodes["location"].asstr()[:], CORTEX)
    vertical = electrodes["probe_vertical_position"][:]
    probes = electrodes["probe_id"][:]
    sources = {}
    if csv_path.is_file():
        sources["channels.csv"] = channel_dv(csv_path, sid, ids)
    for name in (DV, "y"):
        if name in electrodes:
            sources[name] = electrodes[name][:]
    z = electrodes["z"][:] if "z" in electrodes else None
    depth, audits = {}, []
    for probe in np.unique(probes[cortex]):
        take = cortex & (probes == probe)
        audit = dict(probe_id=int(probe), status="unverified" if sources else "no_ccf", checks={})
        if "y" in sources and z is not None:
            audit["y_duplicates_z"] = np.array_equal(sources["y"][take], z[take], equal_nan=True)
        for name, values in sources.items():
            d, check = probe_depth(vertical[take], values[take])
            audit["checks"][name] = check
            if check["status"] == "verified" and "source" not in audit:
                depth.update(zip(ids[take], d))
                audit.update(source=name, status="verified", higher_vertical=check["higher_vertical"])
        signs = {c["higher_vertical"] for c in audit["checks"].values() if c["status"] == "verified"}
        if len(signs) > 1:
            # Do not resolve a genuine sign disagreement from the expected
            # physical mounting direction alone.
            depth.update(dict.fromkeys(ids[take], NAN))
            audit.update(status="conflicting_ccf", source=None, higher_vertical=None)
        audits.append(audit)
    return np.array([depth.get(i, NAN) for i in peaks]), audits


def valid_windows(start, end, invalid):
    keep = np.isfinite(start) & np.isfinite(end) & (end > start)
    for lo, hi in invalid:
        keep &= (start >= hi) | (end <= lo)
    return keep


def movie_tiles(start, stop, contrast, block, frame, repeat=None):
    """Tile contiguous presentations without treating shuffled frame IDs as resets."""
    if not len(start):
        return start.copy(), contrast.copy()
    split = ((np.abs(start[1:] - stop[:-1]) > 1e-6) | (block[1:] != block[:-1])
             | ~np.isclose(contrast[1:], contrast[:-1], rtol=0, atol=0, equal_nan=True))
    if repeat is not None:
        split |= repeat[1:] != repeat[:-1]
    elif frame is not None:
        # A presentation counter can reset on repeat. Pixel frame identifiers
        # in shuffled order can decrease hundreds of times in one repeat.
        falls = frame[1:] < frame[:-1]
        if not np.any(falls & ~split & (frame[1:] != np.min(frame))):
            split |= falls
    bounds = np.r_[0, np.flatnonzero(split) + 1, len(start)]
    tiles, labels = [], []
    for left, right in zip(bounds, bounds[1:]):
        # Count [tile+30, tile+280) ms. Never borrow from the following block.
        span = stop[right-1] - start[left]
        n = max(0, int(np.floor((span - .030 + 1e-9) / .250))) if np.isfinite(span) else 0
        tiles.append(start[left] + np.arange(n) * .250)
        labels.append(np.full(n, contrast[left]))
    return np.concatenate(tiles), np.concatenate(labels)


def balance_movies(a, b, seed, sid):
    """Trial-count control before any spike/score access, preserving chronology."""
    n = min(a, b)
    rng = np.random.default_rng([seed, int(sid), 16])
    return tuple(np.sort(rng.choice(size, n, replace=False)) if size > n else np.arange(n)
                 for size in (a, b))


def presentations(f, invalid, sid, seed):
    tables, inventory = {}, {}
    for label, table in TABLES.items():
        g = f.get("intervals/" + table + "_presentations")
        if g is None:
            if label == "grating":
                raise ValueError(f"{sid} missing contrast gratings")
            inventory[label] = dict(status="missing", analyzed=0)
            tables[label] = (np.empty(0),) * 3
            continue
        a, b = g["start_time"][:], g["stop_time"][:]
        if np.any(np.diff(a) < 0):
            raise ValueError(f"{sid} {label} not chronological")
        n = len(a)
        c = np.round(np.asarray(g["contrast"][:], float), 5) if "contrast" in g else np.full(n, NAN)
        if label in (INTACT, SHUFFLED):
            repeat = next((g[key][:] for key in ("repeat", "repeat_id") if key in g), None)
            a, c = movie_tiles(a, b, c, g["stimulus_block"][:],
                               g["frame"][:] if "frame" in g else None, repeat)
        theta = g["orientation"][:] if label == "grating" else np.full(len(a), NAN)
        valid = valid_windows(a + .030, a + .280, invalid)
        use = valid.copy()
        if label == "grating":
            design = np.isin(theta, e11.ANGLES)
            scale = design & np.isin(c, LEVELS) & valid_windows(a + .050, a + .450, invalid)
            scaling = a[scale], c[scale]
            use &= design & np.isin(c, e11.CONTRASTS)
        tables[label] = a[use], c[use], theta[use]
        inventory[label] = dict(presentations=n, windows=len(a), invalid=int((~valid).sum()),
                                nominal_contrasts=np.unique(c[np.isfinite(c)]), valid=int(use.sum()))
    selection = balance_movies(len(tables[INTACT][0]), len(tables[SHUFFLED][0]), seed, sid)
    for label, keep in zip((INTACT, SHUFFLED), selection):
        tables[label] = tuple(x[keep] for x in tables[label])
    stim = []
    for name, (t, _, _) in tables.items():
        inventory[name]["analyzed"] = len(t)
        stim.append(np.full(len(t), name))
    t, c, theta = (np.concatenate(v) for v in zip(*tables.values()))
    trials = e13.Trials(np.concatenate(stim), c, theta)
    return t, trials, scaling, inventory


def opto_pulses(f, invalid, sid):
    """Exp 6B highest short-pulse level with both measurement intervals valid."""
    empty = np.empty(0)
    if sid not in PV:
        return empty, dict(status="outside_pvalb_cohort")
    genotype = f.get("general/subject/genotype")
    if genotype is not None and not genotype.asstr()[()].startswith("Pvalb-"):
        raise ValueError(f"Unexpected Pvalb genotype for {sid}")
    op = f.get("processing/optotagging/optogenetic_stimulation")
    if op is None or not all(k in op for k in ("start_time", "level", "duration", "stimulus_name")):
        return empty, dict(status="missing_optotagging")
    level, t = op["level"][:], op["start_time"][:]
    short = ((op["stimulus_name"].asstr()[:] == "pulse") & (op["duration"][:] <= .015)
             & np.isfinite(level))
    if not short.any():
        return empty, dict(status="no_short_pulses")
    highest = level[short].max()
    selected = t[short & (level == highest) & valid_windows(t - .100, t + .010, invalid)]
    info = dict(n_pulses=len(selected), level=highest)
    if len(selected) < 2:
        return empty, dict(info, status="insufficient_pulses")
    return selected, dict(info, status="evaluated")


def pv_tags(base, evoked):
    from scipy.stats import ttest_rel
    # Constant paired differences are common for silent or synthetic units.
    diff = evoked - base
    varies = np.ptp(diff, axis=0) > 0
    p = np.where(diff[0] == 0, 1., 0.)
    if varies.any():
        p[varies] = ttest_rel(evoked[:, varies], base[:, varies], axis=0).pvalue
    hz = evoked.mean(0)
    return (hz >= 15) & (hz >= 2 * base.mean(0)) & (p < .005)


def confusion_rates(tp, fn, tn, fp):
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, n_classified=tp+fn+tn+fp,
                sensitivity=tp/(tp+fn) if tp+fn else NAN,
                specificity=tn/(tn+fp) if tn+fp else NAN)


def tag_validation(labels, tagged):
    fs, rs = labels == "FS", labels == "RS"
    return confusion_rates(int((fs & tagged).sum()), int((rs & tagged).sum()),
                           int((rs & ~tagged).sum()), int((fs & ~tagged).sum()))


def count_windows(spikes, bounds, rows, onset, gratings, pulses):
    """Read each selected spike train once, regardless of the number of draws."""
    order = np.argsort(onset)
    edges = (onset[order, None] + e13.EDGES[[0, 1, 2, 3, -1]]).ravel()
    bins = {w: np.empty((len(rows), len(onset)), np.int32) for w in (FF, EARLY, SUST, FULL)}
    scale = np.empty((len(gratings), len(rows)), np.int32)
    base, evoked = (np.empty((len(pulses), len(rows))) for _ in range(2))
    for j, row in enumerate(rows):
        times = spikes[bounds[row]:bounds[row+1]]
        index = times.searchsorted(edges).reshape(-1, 5)
        for i, w in enumerate((FF, EARLY, SUST)):
            bins[w][j, order] = index[:, i+1] - index[:, i]
        bins[FULL][j, order] = index[:, -1] - index[:, 0]
        scale[:, j] = times.searchsorted(gratings + .450) - times.searchsorted(gratings + .050)
        if len(pulses):
            base[:, j] = (times.searchsorted(pulses - .010) - times.searchsorted(pulses - .100)) / .090
            evoked[:, j] = (times.searchsorted(pulses + .010) - times.searchsorted(pulses + .001)) / .009
    return {k: x.T for k, x in bins.items()}, scale, base, evoked


def read_session(path, sid, seed):
    import h5py
    with h5py.File(path, "r") as f:
        if str(int(f["general/session_id"][()])) != sid:
            raise ValueError(f"Session ID mismatch for {sid}")
        g = f.get("intervals/invalid_times")
        invalid = [] if g is None else list(zip(g["start_time"][:], g["stop_time"][:]))
        onset, trials, (gratings, contrast), inventory = presentations(f, invalid, sid, seed)
        pulses, opto = opto_pulses(f, invalid, sid)
        u = f["units"]
        e = f["general/extracellular_ephys/electrodes"]
        rows = e11.area_units(e, u, e11.HIERARCHY)
        depths, probes = unit_depth(e, u["peak_channel_id"][:], path.with_name("channels.csv"), sid)
        layers, types = layer_labels(depths), waveform_labels(u["waveform_duration"][:])
        bounds = np.r_[0, u["spike_times_index"][:]].astype(np.int64)
        if (len(bounds) != len(layers)+1 or np.any(np.diff(bounds) < 0)
                or bounds[-1] != len(u["spike_times"])):
            raise ValueError(f"Invalid spike index for {sid}")
        populations, yields, by_area = {}, {}, {}
        for area, ix in rows.items():
            counts = dict(n_qc=len(ix), movie_eligible=len(ix) >= 20)
            yields[area] = counts
            if area in CORTEX:
                counts.update({k: int((layers[ix] == k).sum()) for k in LAYERS})
                counts.update({k: int((types[ix] == k).sum()) for k in ("RS", "FS")})
                counts.update(unverified_depth=int((layers[ix] == "").sum()),
                              missing_duration=int((types[ix] == "").sum()))
            if not len(ix) or (area in THALAMUS and len(ix) < 20):
                continue
            use = pulses if area in CORTEX else np.empty(0)
            bins, scale, base, evoked = count_windows(u["spike_times"], bounds, ix, onset,
                                                       gratings, use)
            if len(use):
                by_area[area] = tag_validation(types[ix], pv_tags(base, evoked))
            populations[area] = bins, scale, layers[ix], types[ix]
    if len(pulses):
        opto.update(areas=by_area, **pooled_validation(by_area.values()))
    folds = [dict(n_fit=int(fit.sum()), n_cal=int(cal.sum()), n_test=int((test & trials.ref).sum()),
                  fit_angles=np.unique(trials.theta[fit])) for fit, cal, test in trials.splits()]
    info = dict(session=sid, inventory=inventory, n_invalid_intervals=len(invalid),
                contrast_trial_counts=[int((contrast == c).sum()) for c in LEVELS],
                probe_orientation=probes, units=yields, optotagging=opto, folds=folds,
                cv_status="eligible" if all(len(r["fit_angles"]) == 4 for r in folds)
                else "missing_fit_orientation")
    return trials, contrast, populations, info


def pooled_validation(records):
    records = list(records)
    return confusion_rates(*(sum(r[k] for r in records) for k in ("tp", "fn", "tn", "fp")))


def scaling(response):
    """Exp 6B leave-one-contrast-out RMSE, same two parameters for each law."""
    if not np.isfinite(response).all():
        return NAN, NAN, NAN
    errors = []
    for x in (LEVELS, LEVELS**2):
        prediction = []
        for j, value in enumerate(x):
            train = np.arange(len(x)) != j
            fit = np.polyfit(x[train], response[train], 1)
            prediction.append(np.polyval(fit, value))
        errors.append(np.sqrt(np.mean((prediction - response)**2)))
    linear, quadratic = errors
    tol = 32 * np.finfo(float).eps * max(1., np.max(np.abs(response)))
    return linear, quadratic, linear / quadratic if quadratic > tol else NAN


HZ_FIELDS = tuple(f"hz_c{c:g}" for c in LEVELS)


def contrast_rows(scale, c, types, sid, area):
    for label in ("RS", "FS"):
        ix = np.flatnonzero(types == label)
        hz = scale[:, ix].mean(1) / .4 if len(ix) else np.full(len(c), NAN)
        response = np.array([e13.mean(hz[c == level]) for level in LEVELS])
        linear, quadratic, ratio = scaling(response)
        yield dict(session=sid, area=area, kind="contrast", population=label, n_units=len(ix),
                   linear_rmse=linear, quadratic_rmse=quadratic, rmse_ratio=ratio,
                   **dict(zip(HZ_FIELDS, response)))


def matched_draws(labels, groups, n, sid, area, draws, seed):
    """Return matched groups only where a within-area comparison is possible."""
    pools = {name: np.flatnonzero(labels == name) for name in groups}
    pools = {name: pool for name, pool in pools.items() if len(pool) >= n}
    if len(pools) < 2:
        return
    for i in range(draws):
        yield {name: pool[e11.matched_indices(len(pool), n, seed, sid, area + name, i)]
               for name, pool in pools.items()}


def thin_pair(ff, later, rng):
    """Exp 13 conditional binomial law, vectorized over trials.

    Uniformly choose m of the denser window's individual spikes by random
    priority, m = smaller total. Generate priorities spike-major so changing
    even the largest held-out total leaves every other trial's stream intact.
    """
    if ff.shape != later.shape or min(ff.min(initial=0), later.min(initial=0)) < 0:
        raise ValueError("Expected paired nonnegative counts")
    a, b = ff.sum(1), later.sum(1)
    dense = np.where((a > b)[:, None], ff, later)
    cumulative = dense.cumsum(1)
    m, size = np.minimum(a, b), np.maximum(a, b)
    width = int(size.max(initial=0))
    if width == 0:
        return ff.copy(), later.copy()
    index = np.arange(width)
    priority = rng.random((width, len(ff))).T
    priority[index >= size[:, None]] = np.inf
    keep = np.empty(priority.shape, bool)
    np.put_along_axis(keep, priority.argsort(axis=1), index < m[:, None], axis=1)
    prefix = np.zeros((len(ff), width+1), dtype=np.int64)
    np.cumsum(keep, axis=1, out=prefix[:, 1:])
    thinned = np.diff(np.take_along_axis(prefix, cumulative, axis=1), axis=1, prepend=0)
    x = np.where((a > b)[:, None], thinned, ff)
    y = np.where((b > a)[:, None], thinned, later)
    if not (np.array_equal(x.sum(1), m) and np.array_equal(y.sum(1), m)):
        raise RuntimeError("Trial-level thinning mismatch")
    return x, y


def match_counts(neg, pos, total, seed):
    """Vectorized Exp 6B matching, including its LIFO order and seed convention."""
    rng = np.random.default_rng(seed)
    a, b = rng.permutation(neg)[::-1], rng.permutation(pos)
    a = a[np.argsort(total[a], kind="stable")]
    left = total[a]
    order = np.argsort(total[b], kind="stable")
    right = total[b[order]]
    offset = np.arange(len(b)) - right.searchsorted(right)
    pick = left.searchsorted(right) + offset
    ok = pick < left.searchsorted(right, "right")
    restore = np.argsort(order[ok])
    return a[pick[ok][restore]], b[order[ok][restore]]


def crossfit(x, trials, detectors=e13.SHORT):
    """Exp 13 score-only path. Calibration stays reserved, AUROC needs no cutoff."""
    scores = {key: np.full(len(x), NAN) for key in detectors}
    for fit, _, test in trials.splits():
        k, theta, hold = x[fit], trials.theta[fit], x[test]
        if ANS in scores:
            basis = e11.fit_basis(2 * np.sqrt(k + 3/8), theta)
            scores[ANS][test] = e11.residual(2 * np.sqrt(hold + 3/8), basis)
        if VS in scores or EB in scores:
            model = e11.fit_dispersion(k, theta, trials.contrast[fit])
            if VS in scores:
                phi = model["phi_pop"]
                basis = e11.fit_basis(e11.nb_vs(k, phi), theta)
                scores[VS][test] = e11.residual(e11.nb_vs(hold, phi), basis)
            if EB in scores:
                scores[EB][test] = e11.nb_z(hold, e11.fit_basis(k, theta), model["phi_eb"])
    return scores


def reference_pairs(trials, targets):
    for target in targets:
        trial = trials.stim == target
        for subset in e11.SUBSETS:
            use = trials.contrast == 1 if subset == e13.EXACT else True
            yield target, subset, np.flatnonzero(trials.ref & use), np.flatnonzero(trial & use)


def ood_rows(total, scores, pairs, sid, baseline=None):
    """Use the same trial matches for every detector and both thinned windows."""
    for target, subset, a, b in pairs:
        exact = subset != "all"
        if exact:
            a, b = match_counts(a, b, total, int(sid))
        for detector, score in scores.items():
            ok_a, ok_b = np.isfinite(score[a]), np.isfinite(score[b])
            if baseline is not None:
                ff = baseline[detector]
                ok_a &= np.isfinite(ff[a])
                ok_b &= np.isfinite(ff[b])
            if exact:
                ok_a = ok_b = ok_a & ok_b
            left, right = a[ok_a], b[ok_b]
            auc = e13.auroc(score[left], score[right])
            row = dict(target=target, subset=subset, detector=detector,
                       auroc=auc, n_reference=len(left), n_target=len(right))
            if exact and len(left):
                row["max_abs_match_gap"] = np.max(np.abs(total[left] - total[right]))
                if row["max_abs_match_gap"]:
                    raise RuntimeError("Grating-target spike mismatch")
            if baseline is not None:
                initial = e13.auroc(ff[left], ff[right])
                row.update(ff_auroc=initial, delta_auroc=auc-initial)
            yield row


def movie_pairs(trials, total, sid):
    """Both members of every movie pair are scored by the very same fit."""
    intact = np.flatnonzero(trials.stim == INTACT)
    shuffled = np.flatnonzero(trials.stim == SHUFFLED)
    if not np.array_equal(trials.fold[intact], trials.fold[shuffled]):
        raise ValueError("Balance movie counts before assigning folds")
    yield "all", intact, shuffled
    pairs = [match_counts(intact[trials.fold[intact] == i], shuffled[trials.fold[shuffled] == i],
                          total, [int(sid), i]) for i in range(5)]
    a, b = (np.concatenate(parts) for parts in zip(*pairs))
    if not np.array_equal(total[a], total[b]):
        raise RuntimeError("Movie spike mismatch")
    yield "exact_spikes", a, b


def movie_rows(x, trials, sid, area):
    scores = crossfit(x, trials)
    total = x.sum(1)
    base = dict(session=sid, area=area, n_units=x.shape[1])
    for row in ood_rows(total, scores, reference_pairs(trials, (*TARGETS, SHUFFLED)), sid):
        yield dict(**base, kind="grating_ood", reference="grating", **row)
    for subset, a, b in movie_pairs(trials, total, sid):
        for key, values in scores.items():
            good = np.isfinite(values[a]) & np.isfinite(values[b])
            left, right = a[good], b[good]
            u, v = values[left], values[right]
            gap = np.max(np.abs(total[left] - total[right])) if len(left) else NAN
            yield dict(**base, kind="movie_order", reference=INTACT, target=SHUFFLED,
                       detector=key, subset=subset, n_reference=len(u), n_target=len(v),
                       mean_intact=e13.mean(u), mean_shuffled=e13.mean(v),
                       delta_residual=e13.mean(v-u), auroc=e13.auroc(u, v),
                       mean_spikes_intact=e13.mean(total[left]),
                       mean_spikes_shuffled=e13.mean(total[right]), max_abs_match_gap=gap)


def strata(trials):
    """Keep nominally unlabeled stimuli in their own stratum."""
    for name in TABLES:
        use = trials.stim == name
        c = trials.contrast
        for value in np.unique(c[use & np.isfinite(c)]):
            yield name, value, np.flatnonzero(use & (c == value))
        missing = use & ~np.isfinite(c)
        if missing.any():
            yield name, None, np.flatnonzero(missing)


def coupling_rows(raw, trials, conditions):
    """Exp 13 within-fifth partial r on simultaneous unthinned trial rows."""
    for first, second in ((L4, L23), (L23, L56)):
        if first not in raw or second not in raw:
            continue
        for name, contrast, ix in conditions:
            corr = {}
            for w in (FF, EARLY, SUST):
                x, nx = raw[first][w]
                y, ny = raw[second][w]
                corr[w] = e13.partial_correlation(x[ix], y[ix], nx[ix], ny[ix], trials.fold[ix])
            r0, n0 = corr[FF]
            for w in (EARLY, SUST):
                r, n = corr[w]
                yield dict(kind="coupling", population=first, partner=second, detector=ANS,
                           target=name, contrast=contrast, window=w, ff_partial_r=r0,
                           partial_r=r, delta_r=r-r0, n_ff=n0, n_trials=n)


def average_draws(rows):
    """A draw with undefined timing delta contributes to neither window mean."""
    keys = ("kind", "population", "partner", "window", "detector", "target", "contrast", "subset")
    for key, group in e13.groups(rows, *keys):
        metric = {"coupling": "delta_r", "thinning": "delta_auroc", "ood": "auroc"}[key["kind"]]
        valid = [row for row in group if np.isfinite(row[metric])]
        result = {k: v for k, v in key.items() if v is not None}
        for field in dict.fromkeys(k for row in group for k in row if k not in keys):
            if field.startswith("max_abs"):
                result[field] = max(r[field] for r in group if field in r)
            else:
                source = group if field.startswith("n_") else valid
                result[field] = np.mean([r[field] for r in source]) if source else NAN
        yield dict(**result, n_draws=len(group), n_valid_draws=len(valid))


def population_rows(bins, trials, labels, sid, area, draws, seed, laminar):
    sizes, groups = (LAYER_N, LAYERS) if laminar else (TYPE_N, ("RS", "FS"))
    targets = list(reference_pairs(trials, TARGETS))
    conditions = list(strata(trials)) if laminar else []
    detectors = (ANS, VS) if laminar else e13.SHORT
    for n in sizes:
        rows = []
        for draw, pools in enumerate(matched_draws(labels, groups, n, sid, area, draws, seed)):
            raw = {}
            for name, ix in pools.items():
                x = bins[FULL][:, ix]
                scores = crossfit(x, trials, detectors)
                for row in ood_rows(x.sum(1), scores, targets, sid):
                    rows.append(dict(kind="ood", population=name, window=FULL, **row))
                if not laminar:
                    continue
                counts = {w: bins[w][:, ix] for w in (FF, EARLY, SUST)}
                raw[name] = {w: (crossfit(k, trials, (ANS,))[ANS], k.sum(1))
                             for w, k in counts.items()}
                rng = np.random.default_rng([seed, int(sid), *(area + name).encode(), n, draw, 16])
                ff, early = thin_pair(counts[FF], counts[EARLY], rng)
                total = ff.sum(1)
                gap = np.max(np.abs(total - early.sum(1)), initial=0)
                before, after = (crossfit(k, trials, detectors) for k in (ff, early))
                for row in ood_rows(total, after, targets, sid, before):
                    rows.append(dict(kind="thinning", population=name, window=EARLY,
                                     max_abs_spike_gap=gap, **row))
            if laminar:
                rows.extend(coupling_rows(raw, trials, conditions))
        for row in average_draws(rows):
            yield dict(session=sid, area=area, n_units=n, **row)


def analyze(job):
    sid, path, draws, seed = job
    start = time.monotonic()
    trials, contrast, populations, info = read_session(path, sid, seed)
    laminar, celltype, movies = [], [], []
    for area, (bins, scale, layers, types) in populations.items():
        if area in CORTEX:
            celltype.extend(contrast_rows(scale, contrast, types, sid, area))
        if info["cv_status"] != "eligible":
            continue
        if bins[FULL].shape[1] >= 20:
            movies.extend(movie_rows(bins[FULL], trials, sid, area))
        if area in CORTEX:
            laminar.extend(population_rows(bins, trials, layers, sid, area, draws, seed, True))
            celltype.extend(population_rows(bins, trials, types, sid, area, draws, seed, False))
    info["seconds"] = time.monotonic() - start
    print(f"{sid} completed {len(populations)} areas in {info['seconds']:.2f}s", flush=True)
    return info, laminar, celltype, movies


def scopes(area):
    yield area
    if area in HVA:
        yield "HVA"
    yield "cortex" if area in CORTEX else "thalamus"


def session_pairs(observations):
    """Pool only complete pairs, first over areas, then targets within session.

    Each observation is (session, area, target, baseline, comparison). Draws
    were already collapsed. Put a session in the test exactly once per scope.
    """
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sid, area, target, a, b in observations:
        for scope in scopes(area):
            values = data[scope][sid][target]
            if np.isfinite(a) and np.isfinite(b):
                values.append((a, b))
    for scope, sessions in data.items():
        pairs, support = [], defaultdict(list)
        for measurements in sessions.values():
            targets = []
            for name, values in measurements.items():
                pooled = support[name]
                if values:
                    pair = np.mean(values, axis=0)
                    pooled.append(pair)
                    targets.append(pair)
            if targets:
                pairs.append(np.mean(targets, axis=0))
        yield scope, pairs, support


def paired_rows(observations, seed, repeats, **labels):
    for area, pairs, support in session_pairs(observations):
        result = e13.paired_summary(pairs, seed, repeats)
        if len(support) > 1:
            result["targets"] = {k: [len(v), *np.mean(v, axis=0)] if v else [0, NAN, NAN]
                                 for k, v in support.items()}
        yield dict(**labels, area=area, **result)


def population_pairs(rows, baseline, comparison, metric):
    for key, group in e13.groups(rows, "session", "area", "target"):
        lookup = {r["population"]: r[metric] for r in group}
        if baseline in lookup and comparison in lookup:
            yield key["session"], key["area"], key["target"], lookup[baseline], lookup[comparison]


def population_summary(rows, comparisons, seed, repeats):
    individual, paired = [], []
    for key, group in e13.groups(rows, "kind", "n_units", "detector", "subset"):
        timing = key["kind"] == "thinning"
        metric = "delta_auroc" if timing else "auroc"
        for pop, records in e13.groups(group, "population"):
            observations = ((r["session"], r["area"], r["target"],
                             r["ff_auroc"] if timing else .5, r["auroc"]) for r in records)
            test = "w1_early_minus_w0_ff" if timing else "full_window_minus_chance"
            individual.extend(paired_rows(observations, seed, repeats, **key, **pop, test=test))
        for name, (a, b) in comparisons.items():
            obs = population_pairs(group, a, b, metric)
            paired.extend(paired_rows(obs, seed, repeats, **key, test=name, metric=metric))
    return individual, paired


def coupling_summary(rows, seed, repeats):
    for key, group in e13.groups(rows, "population", "partner", "window", "n_units"):
        for condition, records in e13.groups(group, "target", "contrast"):
            obs = ((r["session"], r["area"], r["target"], r["ff_partial_r"], r["partial_r"])
                   for r in records)
            yield from paired_rows(obs, seed, repeats, **key, **condition)
        # Pool r after residualizing within condition. Each stimulus gets one
        # vote even if it has several eligible nominal contrasts.
        obs = []
        for stim, records in e13.groups(group, "session", "area", "target"):
            values = e13.columns(records, ("ff_partial_r", "partial_r"))
            a, b = e13.paired_means(*values.T)
            obs.append((stim["session"], stim["area"], stim["target"], a, b))
        yield from paired_rows(obs, seed, repeats, **key, target="macro", contrast=None)


def movie_summary(rows, seed, repeats):
    ood, order = [], []
    for key, group in e13.groups(rows, "kind", "subset", "detector"):
        if key["kind"] == "movie_order":
            for metric in ("residual", "auroc"):
                obs = ((r["session"], r["area"], SHUFFLED,
                        r["mean_intact"] if metric == "residual" else .5,
                        r["mean_shuffled"] if metric == "residual" else r["auroc"]) for r in group)
                test = "movie_shuffled_minus_movie_intact" if metric == "residual" else "auroc_minus_chance"
                for row in paired_rows(obs, seed, repeats, **key, test=test):
                    if metric == "residual":
                        if not row["n_sessions"]:
                            row["shift"] = "unsupported"
                        elif row["p_sign_flip"] >= .05:
                            row["shift"] = "unresolved"
                        else:
                            row["shift"] = "higher" if row["delta"] > 0 else "lower"
                    order.append(row)
        else:
            for target, records in e13.groups(group, "target"):
                obs = ((r["session"], r["area"], r["target"], .5, r["auroc"]) for r in records)
                ood.extend(paired_rows(obs, seed, repeats, **key, **target, test="auroc_minus_chance"))
    return ood, order


def summarize(results, seed, repeats):
    sessions, layers, cells, movies = zip(*results)
    a, b, c = ([r for session in data for r in session] for data in (layers, cells, movies))
    tables = dict(laminar_ood_and_thinning=a, rs_vs_fs_contrast_and_ood=b, movie_intact_vs_shuffled=c)
    report = dict(methods=METHODS, sessions=sessions, n_sessions=len(sessions), seed=seed,
                  n_bootstrap=repeats, cohort_missing=sorted(set(COHORT)-{s["session"] for s in sessions}))
    report["laminar"], report["laminar_contrasts"] = population_summary(
        [r for r in a if r["kind"] != "coupling"], LAYER_PAIRS, seed, repeats)
    report["coupling"] = list(coupling_summary([r for r in a if r["kind"] == "coupling"],
                                               seed, repeats))
    report["cell_ood"], report["cell_contrasts"] = population_summary(
        [r for r in b if r["kind"] == "ood"], {"FS_minus_RS": ("RS", "FS")}, seed, repeats)
    scaling_rows = [r for r in b if r["kind"] == "contrast"]
    ratios = population_pairs(scaling_rows, "RS", "FS", "rmse_ratio")
    report["contrast_linearity"] = list(paired_rows(ratios, seed, repeats, test="FS_minus_RS",
                                                     metric="linear_over_quadratic_rmse"))
    report["contrast_laws"] = []
    for key, group in e13.groups(scaling_rows, "population"):
        obs = ((r["session"], r["area"], None, 1., r["rmse_ratio"]) for r in group)
        report["contrast_laws"].extend(paired_rows(obs, seed, repeats, **key, test="ratio_minus_one"))
    tagged = [s["optotagging"] for s in sessions if s["optotagging"]["status"] == "evaluated"]
    report["pv_validation"] = dict(n_sessions=len(tagged), **pooled_validation(tagged))
    report["movie_ood"], report["movie_order"] = movie_summary(c, seed, repeats)
    report["max_abs_spike_gap"] = max((r["max_abs_spike_gap"] for r in a if r["kind"] == "thinning"),
                                       default=None)
    report["max_abs_movie_match_gap"] = max(
        (r["max_abs_match_gap"] for r in c if r["kind"] == "movie_order"
         and r["subset"] == "exact_spikes" and r["n_target"]), default=None)
    return tables, report


METHODS = dict(
    cohort=COHORT, pvalb_sessions=PV, cortex=CORTEX, HVA=HVA, thalamus=THALAMUS,
    qc="Exp 11 peak-channel location, SNR >1.5, ISI violations <0.5, presence ratio >0.9. "
       "All QC units for movies (minimum 20). Waveform and depth failures affect only their modules.",
    depth="Join peak_channel_id to electrode id. Use the first verified dorsal-ventral source per "
          "probe in channels.csv, named NWB DV, NWB y order. Require >=3 shank levels, |Pearson r| "
          ">=0.90, >=3 DV values and consistent endpoint direction. Exclude absent and negative "
          "coordinates and probes with conflicting verified directions. "
          "d_norm=(DV-min)/(max-min) over recorded visual cortical contacts, increasing toward "
          "white matter. [0,1/3) L23_sup, [1/3,2/3) L4_mid, [2/3,1] L56_deep. These are sampled "
          "depth proxies. Histological borders and complete penetration are unknown.",
    waveform="Positive finite duration in ms. FS <0.4, RS >=0.4. Both are putative types.",
    validation="Pvalb recordings, cortical QC units. Exp 6B highest pulse level with duration <=15 ms. "
               "Paired two-sided t-test of [1,10) vs [-100,-10) ms Hz, p<0.005, evoked >=15 Hz "
               "and >=2x baseline. Positive prediction FS, reference light responsive. Specificity "
               "is relative to untagged units, which can include true PV units. Pool confusion counts.",
    scaling="Exp 6B [50,450) ms Hz per unit over each full class. Leave one of nine contrast means out "
            "in turn. Predict using intercept + b*c or intercept + b*c^2. Lower linear/quadratic RMSE "
            "ratio favors linearity. Missing levels or numerically zero denominator give null ratios.",
    contrast_levels=LEVELS, ood_contrasts=e11.CONTRASTS,
    windows_ms={FULL: [30, 280], FF: [30, 80], EARLY: [80, 130], SUST: [130, 180]},
    windows="Half-open from stimulus onset or contiguous movie tile start. Reject any full-window "
            "invalid overlap. Responses to brief stimuli may include offset or subsequent stimulation.",
    movie="Nonoverlapping 250 ms responses contained in continuous blocks. Randomly balance tile "
          "counts without replacement before folding. Direct comparisons pair within held-out fifth, "
          "chronologically for all, by integer total for exact_spikes. Positive residual delta or "
          "AUROC >0.5 indicates higher shuffled scores. AUROC uses all cross-class ranks, half ties. "
          "Shift labels use unadjusted two-sided sign flips at 0.05. Unresolved includes null "
          "effects and low power and does not imply equivalence.",
    cv="Chronological fifths by stimulus. Test i, reserve calibration (i+1) mod 5, train on remaining "
       "three grating fifths at six audited contrasts. Score-only AUROC needs no threshold.",
    detectors="Exp 11 uncentered four-orientation templates. Residual energy fraction after Anscombe "
              "or NB-VS transform, and exact fixed-rate moment NB z with EB unit dispersion.",
    dispersion=e11.METHODS["dispersion"],
    matching="Exp 8 all, exact integer spike totals without replacement, and exact spikes with both "
             "nominal contrast labels equal to 1. No inferred contrasts. For thinning refit each "
             "window after conditional binomial sampling to each trial's smaller spike total. "
             "Use shared matches and finite scores in both windows. CSV support counts average over "
             "draws. max_abs_spike_gap compares windows, max_abs_match_gap compares classes.",
    populations="Independently subsample without replacement by session, area, population and draw. "
                "Compare only jointly supported groups at fixed N. Third layer optional. "
                "Four targets for matched populations, with intact movie. Both movies for full QC.",
    layer_n=LAYER_N, cell_n=TYPE_N,
    coupling="Unthinned simultaneous Anscombe scores. Exp 13 partial r within stimulus, nominal "
             "contrast (including unknown as a stratum) and fifth, fitting intercept and both counts. "
             "Pool within-fold cross products for strata with >=5 trials per contributing fold. "
             "Compare each later window to w0_ff. Macro averages conditional r by stimulus.",
    inference="mean_a is baseline, mean_b comparison, delta=b-a. For X_minus_Y, b=X. AUROC baselines "
              "are 0.5 for chance tests. Average draws first. Require complete pairs in the same "
              "session, area and target. Average areas within target then supported targets within "
              "session. Each session gets one vote. Target arrays give [n_sessions, mean_a, mean_b]. "
              "95% percentile session bootstrap CI on delta for >=2 sessions. Two-sided unadjusted "
              "sign flips and signed ranks omit zero differences, enumerate signs up to 16 nonzero "
              "pairs, otherwise 65536 seeded signs. Unsupported statistics are null or blank.",
    limitations="Separate movie blocks may differ in state or recording drift. Order manipulation "
                "does not verify zero predictability or identical sampled pixels. Timing, waveform "
                "and correlation cannot identify a causal recurrent circuit."
)


COMMON = ("session", "area", "kind", "n_units")
DRAW_FIELDS = ("population", "n_draws", "n_valid_draws", "window")
OOD_FIELDS = ("target", "detector", "subset", "n_reference", "n_target", "auroc", "max_abs_match_gap")
CSV_FIELDS = {
    "laminar_ood_and_thinning": (*COMMON, *DRAW_FIELDS, *OOD_FIELDS, "ff_auroc", "delta_auroc",
                                 "max_abs_spike_gap", "partner", "contrast", "ff_partial_r",
                                 "partial_r", "delta_r", "n_ff", "n_trials"),
    "rs_vs_fs_contrast_and_ood": (*COMMON, *DRAW_FIELDS, *OOD_FIELDS, "linear_rmse", "quadratic_rmse",
                                  "rmse_ratio", *HZ_FIELDS),
    "movie_intact_vs_shuffled": (*COMMON, "reference", *OOD_FIELDS, "mean_intact", "mean_shuffled",
                                 "delta_residual", "mean_spikes_intact", "mean_spikes_shuffled"),
}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write_results(out, tables, report):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / f"exp16_{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS[name])
            writer.writeheader()
            writer.writerows(map(clean, rows))
    with (out / "exp16_allen_laminar_results.json").open("w") as fp:
        json.dump(clean(report), fp, separators=(",", ":"), allow_nan=False)
        fp.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("BIOHPC_WORKDIR", "."))
    ap.add_argument("--allen-dir", type=Path, default=root / "data/allen")
    ap.add_argument("--sessions", nargs="+", default=COHORT, help="Override the 15-session cohort")
    ap.add_argument("--out-dir", type=Path, default=root / "results/exp16")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-subsamples", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=202611)
    args = ap.parse_args()
    if min(args.workers, args.n_subsamples, args.bootstrap) < 1 or args.seed < 0:
        ap.error("workers, n-subsamples and bootstrap must be positive and seed nonnegative")
    start = time.monotonic()
    try:
        files = e13.discover(args.allen_dir, args.sessions)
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
