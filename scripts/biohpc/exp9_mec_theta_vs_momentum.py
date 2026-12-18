#!/usr/bin/env python3
"""Experiment 9. Theta-locked replay and signed increments in nine Gardner module-days.

Run beside exp2a_gardner_all_rats.py and exp5_lag_curve_triad.py with
--zip-path data/gardner_grid.zip --out-dir results/exp9.
Population theta is a spike-derived proxy. A band maximum alone cannot establish oscillation.
"""
import argparse
import csv
import io
import json
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import exp5_lag_curve_triad as lag
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.sparse import csr_matrix


gardner = lag.gardner
LAGS = lag.LAGS
DELTAS = (20, 40, 60, 80, 100, 120)
FIELD, SLEEP = "open_field_1", "sleep_box_1"
FS, WIDTH = 100, 4                     # 10 ms frames, 40 ms decode windows
SPAN = WIDTH + max(LAGS) // 10        # common 280 ms support including both endpoints
PHASE_BINS = 8
FILTER = butter(3, (6, 10), fs=FS, btype="bandpass", output="sos")
NFFT = 1000
FREQUENCY = np.fft.rfftfreq(NFFT, 1 / FS)


def jobs(path, seed, splits):
    for i, (recording, member, txt) in enumerate(gardner.RECORDINGS):
        for j in range(1, (2, 3, 3, 1)[i] + 1):
            yield path, recording, member, txt, f"spikes_mod{j}", seed + 100*i + j, splits


def split_field(groups):
    """Exp 5 chronological half, on the original 40 ms grid."""
    remaining = sum(map(len, groups)) // 8 * 4
    train, held = [], []
    for g in groups:
        n = min(remaining, len(g))
        if n:
            train.append(g[:n])
        if n < len(g):
            held.append(g[n:])
        remaining -= n
    return train, held


def tracked_zero(groups, xy):
    """Crop constant-position bouts to full windows on each original origin grid."""
    bouts = []
    for g in groups:
        boundaries = 1 + np.flatnonzero(np.any(np.diff(xy[g], axis=0) != 0, axis=1))
        for left, right in zip(np.r_[0, boundaries], np.r_[boundaries, len(g)]):
            start, stop = (left + 3) // 4 * 4, right // 4 * 4
            if stop - start >= SPAN:
                bouts.append(g[start:stop])
    return bouts


@dataclass
class Frames:
    xy: np.ndarray
    speed: np.ndarray
    counts: np.ndarray
    blocks: list

    @classmethod
    def load(cls, groups, t, xy, spikes):
        # Derivatives, spike edges, filters and lag endpoints must respect gaps.
        edges = np.cumsum([0] + list(map(len, groups)))
        blocks = [slice(i, j) for i, j in zip(edges[:-1], edges[1:])]
        speed = np.concatenate([np.linalg.norm(np.gradient(xy[g], .01, axis=0), axis=1)
                                for g in groups])
        counts = np.vstack([lag.micro_counts(spikes, t[g]) for g in groups])
        return cls(xy[np.concatenate(groups)], speed, counts, blocks)

    def origins(self):
        return np.concatenate([np.arange(b.start, b.stop - SPAN + 1, WIDTH) for b in self.blocks])


def theta_trace(rate, blocks):
    """Instantaneous phase and analytic-signal power on separate continuous runs."""
    phase, power = np.zeros(len(rate)), np.zeros(len(rate))
    for block in blocks:
        y = rate[block]
        filtered = sosfiltfilt(FILTER, y - y.mean(), padlen=min(21, len(y) - 1))
        analytic = hilbert(filtered)
        phase[block] = np.angle(analytic)
        power[block] = .5 * np.abs(analytic)**2
    return phase, power


def spectrum(rate, blocks):
    """Duration-weighted Welch PSD. Short bouts keep their own Hann window."""
    result = np.zeros(len(FREQUENCY))
    for b in blocks:
        n = b.stop - b.start
        _, psd = welch(rate[b], fs=FS, window="hann", nperseg=min(400, n), nfft=NFFT)
        result += n * psd
    return result / len(rate)


def spectral_summary(psd):
    band = (FREQUENCY >= 6) & (FREQUENCY <= 10)
    flank = ((FREQUENCY >= 4) & (FREQUENCY < 6)) | ((FREQUENCY > 10) & (FREQUENCY <= 12))
    peak = FREQUENCY[band][np.argmax(psd[band])] if np.any(psd[band]) else None
    half = 500 / peak if peak else None
    background = psd[flank].mean()
    return dict(peak_hz=peak, half_period_ms=half, delta_60_ms=60-half if half else None,
                band_power_hz2=psd[band].sum() * FREQUENCY[1],
                band_to_flanks=psd[band].mean()/background if background > 0 else None)


def phase_bin(phase):
    return np.floor((phase + np.pi) * PHASE_BINS / (2*np.pi)).astype(int) % PHASE_BINS


def phase_maps(pos, speed, fine, phase, cuts):
    """Training-only multiplicative modulation of the Exp 2A (position, speed) maps.

    Assign each 10 ms count its own A phase and the parent 40 ms path bin.
    Spatially smooth phase-specific spike sums and dwell times separately.
    Shrink sparse bins with 50 ms of local phase-marginal rate, then normalize
    to unit mean under the observed conditional phase occupancy.
    """
    corner = pos.min(0) - .05
    nx, ny = np.maximum(16, np.ceil((pos.max(0) + .05 - corner) / .07).astype(int))
    x, y = ((pos - corner) / .07).astype(int).T
    v = np.searchsorted(cuts, speed, side="right")
    p = phase_bin(phase)
    shape = (PHASE_BINS, ny, nx)
    maps = np.ones((3, *shape, fine.shape[1]), dtype=np.float32)
    for level in range(3):
        idx = np.flatnonzero(v == level)
        if not len(idx):
            continue
        frames = (WIDTH * idx[:, None] + np.arange(WIDTH)).ravel()
        spatial = np.repeat(y[idx] * nx + x[idx], WIDTH)
        key = p[frames] * nx * ny + spatial
        design = csr_matrix((np.ones(len(key)), (key, np.arange(len(key)))),
                            shape=(np.prod(shape), len(key)))
        # Same 7 cm Gaussian as the position/speed control.
        spikes = (design @ fine[frames]).reshape(*shape, -1)
        duration = np.bincount(key, minlength=np.prod(shape)).reshape(*shape, 1) / FS
        counts = gaussian_filter(spikes, sigma=(0, 1, 1, 0))
        dwell = gaussian_filter(duration, sigma=(0, 1, 1, 0))
        exposure = dwell.sum(0)
        marginal = counts.sum(0) / exposure.clip(min=1e-12)
        rate = (counts + .05 * marginal) / (dwell + .05)
        mean_rate = (rate * dwell).sum(0) / exposure.clip(min=1e-12)
        np.divide(rate, mean_rate, out=maps[level], where=mean_rate > 0)
    return corner, maps


def theta_expectation(base, fitted, xy, speed, phase, cuts):
    """Evaluate on the real path using only A for the held-out neural covariate."""
    corner, maps = fitted
    x, y = ((xy - corner) / .07).astype(int).T
    v = np.searchsorted(cuts, speed, side="right")
    gain = maps[v, phase_bin(phase), y.clip(0, maps.shape[2]-1), x.clip(0, maps.shape[3]-1)]
    return base * gain


def sum_window(x, start):
    result = x[start].copy()
    for offset in range(1, WIDTH):
        result += x[start + offset]
    return result


def state_masks(data, origins, cuts, sleep):
    if sleep:
        return {"tracked_zero": np.ones(len(origins), bool)}
    v = sum_window(data.speed, origins) / WIDTH
    tercile = np.searchsorted(cuts, v, side="right")
    # Also keep a stricter full-horizon check for transitions out of immobility.
    moving = np.r_[0, np.cumsum(data.speed >= .025)]
    return dict(all=np.ones(len(v), bool), low=tercile == 0, mid=tercile == 1,
                high=tercile == 2, immobile=v < .025,
                immobile_strict=moving[origins+SPAN] == moving[origins])


def mean(values):
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(valid)) if valid else None


def difference(x, y):
    return x - y if x is not None and y is not None else None


def signed_stats(b, c):
    """Centered vector correlation and trace/2 covariance of two increments."""
    x = b - b.mean(0)
    y = c - c.mean(0)
    prod = np.sum(x * y)
    den = np.sqrt(np.sum(x*x) * np.sum(y*y))
    return (prod / den if den > 0 else None), prod / (2*len(b))


def trajectory_stats(pb, pc, position, index, basis, masks):
    """All four endpoints use the same segment and origin selection at every lag.

    The two adjacent increments share a time point but always use distinct
    decoder populations. Convert each wrapped phase difference separately.
    """
    scale = basis.T * (100 / (2*np.pi))
    result = {}
    for h in LAGS:
        start, end = index[0], index[h]
        b, c = (lag.wrap(z[end] - z[start], 2*np.pi) @ scale for z in (pb, pc))
        drift = (position[end] - position[start]) * 100
        db, dc = b - drift, c - drift
        if h in DELTAS:
            last = index[2*h]
            b2, c2 = (lag.wrap(z[last] - z[end], 2*np.pi) @ scale for z in (pb, pc))
            drift2 = (position[last] - position[end]) * 100
            db2, dc2 = b2 - drift2, c2 - drift2
        for state, use in masks.items():
            if use.sum() < 2:
                continue
            stats = dict(cm2=lag.covariance(db[use], dc[use]))
            if h in DELTAS:
                bc, _ = signed_stats(b[use], c2[use])
                cb, _ = signed_stats(c[use], b2[use])
                rbc, vbc = signed_stats(db[use], dc2[use])
                rcb, vcb = signed_stats(dc[use], db2[use])
                stats.update(corr_bc=bc, corr_cb=cb, signed_corr=mean((bc, cb)),
                             residual_corr_bc=rbc, residual_corr_cb=rcb,
                             residual_signed_corr=mean((rbc, rcb)), adjacent_cm2=.5*(vbc+vcb))
            result[state, h] = stats
    return result


def control_rows(samples, maps, b, c, pos, index, basis, masks, store):
    for control, counts in samples.items():
        pb, pc = [lag.torus_decoder(counts[:, cells], maps[cells]) for cells in (b, c)]
        for key, metrics in trajectory_stats(pb, pc, pos, index, basis, masks).items():
            for name, value in metrics.items():
                store[key][f"{control}_{name}"].append(value)


def path_expectation(data, ptr, strn, ctr):
    """Preserve Exp 5's grid, chronological segments and 10 ms exposure."""
    base = np.empty(data.counts.shape, dtype=float)
    for group in data.blocks:
        base[group] = gardner.compute_pos_speed_expected_rate(
            *ptr.T, strn, ctr, .04, *data.xy[group].T, data.speed[group]) / WIDTH
    return base


def analyze_epoch(identity, data, train, maps, basis, ptr, strn, ctr, seed, splits):
    sleep = identity["epoch"] == SLEEP
    origins = data.origins()
    cuts = np.quantile(strn, [1/3, 2/3])
    masks = state_masks(data, origins, cuts, sleep)
    # 2*delta is in LAGS for every adjacent-increment test.
    offsets = (0, *LAGS)
    grid = np.unique(origins[:, None] + np.array(offsets) // 10)
    index = {h: np.searchsorted(grid, origins + h//10) for h in offsets}
    pos = sum_window(data.xy, grid) / WIDTH
    samples = dict(observed=sum_window(data.counts, grid))
    if not sleep:
        base = path_expectation(data, ptr, strn, ctr)
        # Draw once per 10 ms bin, retaining overlap and Exp 5's seeded path control.
        replay = np.random.default_rng(seed).poisson(base).astype(np.int16)
        samples["replay"] = sum_window(replay, grid)
        del replay

    rate = FS * data.counts.sum(1)
    total_phase, power = theta_trace(rate, data.blocks)
    total_psd = spectrum(rate, data.blocks)
    a_psd = []
    a_power = np.zeros(len(rate))
    phase_counts = []
    store = defaultdict(lambda: defaultdict(list))
    for split, (a, b, c) in enumerate(lag.partitions(ctr.mean(0), seed, splits)):
        rate_a = FS * data.counts[:, a].sum(1)
        phase, envelope = theta_trace(rate_a, data.blocks)
        a_psd.append(spectrum(rate_a, data.blocks))
        a_power += envelope / splits
        phase_counts.append(np.bincount(phase_bin(phase), minlength=PHASE_BINS).tolist())
        if not sleep:
            train_phase, _ = theta_trace(FS * train.counts[:, a].sum(1), train.blocks)
            fitted = phase_maps(ptr, strn, train.counts, train_phase, cuts)
            mu = theta_expectation(base, fitted, data.xy, data.speed, phase, cuts)
            rng = np.random.default_rng([seed, split, 9])
            samples["theta_replay"] = sum_window(rng.poisson(mu).astype(np.int16), grid)
            del fitted, mu
        control_rows(samples, maps, b, c, pos, index, basis, masks, store)

    psd_a = np.mean(a_psd, axis=0)
    spectra = [dict(**identity, frequency_hz=f, total_psd=p, subset_a_psd=q)
               for f, p, q in zip(FREQUENCY, total_psd, psd_a)]
    lengths = np.array([s.stop - s.start for s in data.blocks])
    meta = dict(**identity, segments=len(lengths), frames=len(rate),
                n_origins={state: int(use.sum()) for state, use in masks.items()},
                longest_welch_window_s=min(400, int(lengths.max())) / FS,
                fraction_time_in_bouts_ge_1s=float(lengths[lengths >= FS].sum() / len(rate)),
                total=spectral_summary(total_psd), subset_a=spectral_summary(psd_a),
                total_phase_counts=np.bincount(phase_bin(total_phase), minlength=PHASE_BINS).tolist(),
                subset_a_phase_counts=phase_counts)
    state_stats = {}
    for state, use in masks.items():
        s = origins[use]
        if len(s) >= 2:
            state_stats[state] = dict(pairs_per_split=len(s), speed_cm_s=sum_window(data.speed, s).mean()*100/WIDTH,
                                      theta_power_hz2=sum_window(power, s).mean()/WIDTH,
                                      subset_a_power_hz2=sum_window(a_power, s).mean()/WIDTH)
    rows = []
    for (state, h), estimates in store.items():
        r = dict(**identity, state=state, W_ms=40, lag_ms=h, splits=splits,
                 **state_stats[state], **{k: mean(v) for k, v in estimates.items()})
        if not sleep:
            for prefix in ("", "theta_"):
                r[prefix+"excess_cm2"] = r["observed_cm2"] - r[prefix+"replay_cm2"]
                if h in DELTAS:
                    r[prefix+"excess_adjacent_cm2"] = r["observed_adjacent_cm2"] - r[prefix+"replay_adjacent_cm2"]
        rows.append(r)
    return rows, spectra, meta


def analyze(job):
    archive, record, member, txt, module, seed, splits = job
    with zipfile.ZipFile(archive) as zf:
        epochs = {e["name"]: e["intervals"] for e in gardner.parse_sessions_txt(zf.read(txt).decode())}
        with np.load(io.BytesIO(zf.read(member)), allow_pickle=True) as z:
            t, xy = z["t"], np.column_stack([z["x"], z["y"]])
            sp = z[module].item()
    spikes = [np.asarray(sp[i]) for i in sorted(sp)]
    identity = dict(recording=record, rat=record.split("_")[1], module=module)
    first, held = split_field(lag.segments(t, xy, epochs[FIELD]))
    train = Frames.load(first, t, xy, spikes)
    ptr = train.xy.reshape(-1, WIDTH, 2).mean(1)
    strn = train.speed.reshape(-1, WIDTH).mean(1)
    ctr = train.counts.reshape(-1, WIDTH, len(spikes)).sum(1)
    spacing, angle, basis, inv = gardner.estimate_lattice_and_spacing(*ptr.T, ctr, .04)
    phase = 2*np.pi*((ptr @ inv.T) % 1.)
    maps = gardner.fit_torus_maps_periodic(*phase.T, ctr, .04)
    info = dict(**identity, cells=len(spikes), lattice_m=spacing, lattice_angle_rad=angle,
                train_bins=len(ptr), train_speed_cuts_cm_s=(100*np.quantile(strn, [1/3, 2/3])).tolist(),
                seed=seed, sleep_box_1_available=SLEEP in epochs, epochs={})
    groups = {FIELD: held}
    if SLEEP in epochs:
        groups[SLEEP] = tracked_zero(lag.segments(t, xy, epochs[SLEEP]), xy)
        if not groups[SLEEP]:
            info["sleep_exclusion"] = "No complete tracked-zero 280 ms spans"
    rows, psd = [], []
    for name, parts in groups.items():
        if parts:
            data = Frames.load(parts, t, xy, spikes)
            result, spectra, meta = analyze_epoch(dict(**identity, epoch=name), data, train,
                                                   maps, basis, ptr, strn, ctr, seed, splits)
            info["epochs"][name] = meta
            rows.extend(result)
            psd.extend(spectra)
            del data
    return rows, psd, info


def pooled_curves(rows):
    """Average the entire curve within each rat before equal-rat averaging."""
    base = {"recording", "module", "rat", "epoch", "state", "W_ms", "lag_ms", "splits",
            "pairs_per_split", "module_days"}
    by_rat = defaultdict(list)
    for row in rows:
        key = (row["epoch"], row["state"], row["lag_ms"], row["rat"])
        by_rat[key].append(row)

    def average(group):
        fields = sorted(set().union(*(r.keys() for r in group)) - base)
        return {f: mean(r.get(f) for r in group) for f in fields}

    rats = []
    groups = defaultdict(list)
    for (epoch, state, h, rat), group in by_rat.items():
        r = dict(rat=rat, epoch=epoch, state=state, lag_ms=h, module_days=len(group), **average(group))
        rats.append(r)
        groups[epoch, state, h].append(r)
    equal = [dict(epoch=e, state=s, lag_ms=h, n_rats=len(g),
                  module_days=sum(r["module_days"] for r in g), **average(g))
             for (e, s, h), g in groups.items()]
    return rats, equal


def curve_summaries(rows):
    """Compare peak timing, height and dip on the *averaged* lag curves."""
    curves = defaultdict(dict)
    for r in rows:
        key = (r.get("recording"), r.get("module"), r.get("rat"), r["epoch"], r["state"])
        curves[key][r["lag_ms"]] = r
    summaries = []
    for (record, module, rat, epoch, state), curve in curves.items():
        row = curve[60]
        summary = dict(recording=record, module=module, rat=rat, epoch=epoch, state=state)
        for k in ("module_days", "n_rats", "pairs_per_split", "speed_cm_s", "theta_power_hz2",
                  "subset_a_power_hz2", "total_half_period_ms", "subset_a_half_period_ms"):
            if k in row:
                summary[k] = row[k]
        controls = ("observed",) if epoch == SLEEP else (
            "observed", "replay", "theta_replay", "excess", "theta_excess")
        for name in controls:
            values = {h: curve[h][name+"_cm2"] for h in LAGS}
            peak = max(values, key=values.get)
            summary.update({name+"_peak_ms": peak, name+"_peak_cm2": values[peak],
                            name+"_60_cm2": values[60], name+"_120_cm2": values[120],
                            name+"_240_cm2": values[240], name+"_dip_cm2": values[120] - values[240],
                            name+"_ratio240_120": values[240]/values[120] if values[120] else None})
        primary = "observed" if epoch == SLEEP else "excess"
        for source in ("total", "subset_a"):
            half = row.get(source+"_half_period_ms")
            summary[source+"_peak_minus_half_ms"] = difference(summary[primary+"_peak_ms"], half)
            summary[source+"_60_minus_half_ms"] = difference(60, half)
        if epoch == FIELD:
            before, after = summary["excess_60_cm2"], summary["theta_excess_60_cm2"]
            summary.update(removed_60_cm2=before-after,
                           fraction_removed_60=(before-after)/before if before > 0 else None,
                           removed_dip_cm2=summary["excess_dip_cm2"]-summary["theta_excess_dip_cm2"],
                           ratio_change=difference(summary["theta_excess_ratio240_120"],
                                                   summary["excess_ratio240_120"]))
        summaries.append(summary)
    return summaries


METHODS = dict(
    design="Exp 5 first half of open_field_1 for the lattice, 24x24 periodic maps and replay rates. "
           "Disjoint rate-balanced A/B/C splits. Uniform prior, 40 ms windows and 40 ms origins, "
           "10 ms timing. A common 280 ms span per origin stays within one valid segment.",
    theta="Welch PSD of total and subset A spike rates at 100 Hz in held-out field and tracked-zero "
          "sleep. Average Hann spectra within bouts up to 4 s, then weight by bout duration. "
          "0.1 Hz zero-padded grid. Inspect bout duration and band/flank density ratio before "
          "interpreting a 6-10 Hz maximum. Subsecond bouts give poor frequency resolution. "
          "Zero-phase third-order Butterworth and Hilbert within each block. Origin power is "
          "mean squared analytic amplitude / 2. Population phase is a proxy without LFP validation.",
    replay="Exp 5 seeded position/speed replay plus a second independent Poisson replay conditioned "
           "on observed subset A phase. Eight phase bins, three training speed bins, 7 cm spatial "
           "Gaussian, local 50 ms shrinkage and unit occupancy-weighted mean gain. Train and held-out "
           "phase are filtered separately. Draw once per 10 ms cell and sum for overlapping windows. "
           "Replay can absorb other activity synchronized with A. Residual structure alone cannot "
           "identify momentum.",
    increments="Wrap each torus coordinate, map through the training lattice to cm. Same-interval "
               "trace/2 covariance after removing physical displacement. Excess subtracts replay. "
               "corr_bc is the centered vector correlation of first B and adjacent C increments. "
               "signed_corr averages both directions. residual fields remove physical motion first. "
               "adjacent_cm2 is the symmetric drift-corrected covariance. Disjoint B/C avoid "
               "reusing spikes. Decoder noise can attenuate correlations and window overlap can "
               "produce short-lag persistence.",
    states="Training speed terciles applied to mean speed in the origin window. Immobile <2.5 cm/s "
           "at origin, immobile_strict throughout 280 ms. Tracked-zero requires identical positions "
           "at all 28 samples. Sleep-box epochs do not identify sleep stage.",
    summary="Average splits per module-day, then module-days per rat, then rats equally. Peaks and "
            "240/120 ratios use the mean curves. Half-period summaries average module estimates. "
            "Dip is 120 minus 240. Removed is path-only excess minus phase-conditioned excess. "
            "Ratios become unstable near zero. Splits and repeated windows are not independent rats.")


def write_results(out, results, seed, splits, workers, elapsed):
    rows, spectra, inventory = [], [], []
    for data, psd, info in results:
        for r in data:
            meta = info["epochs"][r["epoch"]]
            for source in ("total", "subset_a"):
                r[source+"_half_period_ms"] = meta[source]["half_period_ms"]
        rows.extend(data)
        spectra.extend(psd)
        inventory.append(info)
    rows.sort(key=lambda r: (r["recording"], r["module"], r["epoch"], r["state"], r["lag_ms"]))
    rats, equal = pooled_curves(rows)
    summary = dict(module_days=curve_summaries(rows), rats=curve_summaries(rats),
                   equal_rat=curve_summaries(equal), rat_curves=rats, equal_rat_curves=equal)
    out.mkdir(exist_ok=True, parents=True)
    for name, table in (("gardner_mec_lag_curves", rows), ("theta_spectra", spectra),
                        ("curve_summary", summary["module_days"])):
        path = out / f"exp9_{name}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
            writer.writeheader()
            writer.writerows(table)
        tmp.replace(path)
    report = dict(methods=METHODS, seed=seed, splits=splits, workers=workers, lags_ms=LAGS,
                  signed_deltas_ms=DELTAS, inventory=inventory, summary=summary, elapsed_s=elapsed)
    path = out / "exp9_mec_theta_vs_momentum_results.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=np.generic.item) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, default=lag.ROOT/"data/gardner_grid.zip")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--seed", type=int, default=15051)
    parser.add_argument("--n-splits", type=int, default=4)
    args = parser.parse_args()
    if min(args.workers, args.n_splits) < 1:
        parser.error("--workers and --n-splits must be positive")
    start = time.monotonic()
    tasks = list(jobs(args.zip_path, args.seed, args.n_splits))
    workers = min(args.workers, len(tasks))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(analyze, tasks):
            results.append(result)
            info = result[2]
            print(info["recording"], info["module"], list(info["epochs"]), flush=True)
    elapsed = round(time.monotonic() - start, 2)
    write_results(args.out_dir, results, args.seed, args.n_splits, workers, elapsed)
    print(f"Completed {len(results)} Gardner module-days in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
