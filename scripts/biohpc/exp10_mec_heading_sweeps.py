#!/usr/bin/env python3
"""Experiment 10. Heading-resolved Gardner MEC sweeps and restoring dynamics.

Stage alongside Experiments 2A, 5 and 9 in scripts/ or scripts/biohpc/.
The geometry, estimators and analytical comparison need only NumPy. Archive
processing also uses the SciPy-based Wave 3 pipeline.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent if HERE.name == "biohpc" else HERE
ROOT = Path(os.environ.get("BIOHPC_WORKDIR", SCRIPTS.parent))
FIELD = "open_field_1"
FS, WIDTH, PHASE_BINS = 100, 4, 8
LAGS = (10, 20, 40, 60, 80, 100, 120, 160, 200, 240)
DELTAS = (20, 40, 60, 80, 100, 120)
CYCLES = (60, 120, 240)
SPAN = WIDTH + max(LAGS) // 10
AXES = ("parallel", "perp")
NULLS = ("low", "immobile")
TAU = 2 * np.pi


def wave3():
    """Keep the archive dependencies out of the numerical tests and --help."""
    for folder in (HERE, SCRIPTS, SCRIPTS / "biohpc"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    import exp2a_gardner_all_rats as gardner
    import exp5_lag_curve_triad as lag
    import exp9_mec_theta_vs_momentum as theta
    if (theta.LAGS, theta.DELTAS, theta.WIDTH, theta.FS, theta.PHASE_BINS) != (
            LAGS, DELTAS, WIDTH, FS, PHASE_BINS):
        raise ValueError("Experiment 9 timing or phase bins changed")
    return gardner, lag, theta


def wrap(x):
    return (x + np.pi) % TAU - np.pi


def true_phase(xy, inv):
    """Absolute torus coordinates used to fit the periodic maps, in radians."""
    return TAU * ((xy @ inv.T) % 1.)


def calibration(decoded, truth, basis):
    """Locate the seam opposite the training resultant, then center exactly."""
    delta = decoded - truth
    offset = np.arctan2(np.sin(delta).mean(0), np.cos(delta).mean(0))
    bias_cm = wrap(delta - offset).mean(0) @ (basis.T * (100 / TAU))
    return offset, bias_cm


def errors_cm(decoded, truth, basis, calibration_pair):
    offset, bias_cm = calibration_pair
    return wrap(decoded - truth - offset) @ (basis.T * (100 / TAU)) - bias_cm


def project(x, heading):
    """Columns are forward and left in the animal's local frame."""
    u, v = heading.T
    a, b = x.T
    return np.column_stack((a*u + b*v, b*u - a*v))


def window_mean(x, indices):
    return sum(x[indices + i] for i in range(WIDTH)) / WIDTH


def smoothed_velocity(xy, blocks):
    """Differentiate and Gaussian-smooth independently inside each tracking run."""
    t = np.arange(-12, 13)
    kernel = np.exp(-.5 * (t / 3.)**2)
    velocity = np.zeros_like(xy, dtype=float)
    for block in blocks:
        pos = xy[block]
        if len(pos) < 2:
            continue
        raw = np.gradient(pos.astype(float), 1 / FS, axis=0)
        for k in range(2):
            padded = np.pad(raw[:, k], 12, mode="edge")
            velocity[block, k] = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    return velocity


@dataclass
class Windows:
    grid: np.ndarray       # raw 10 ms frame of each complete 40 ms window
    start: np.ndarray      # indices into grid with a complete 280 ms horizon
    position: np.ndarray   # meters
    speed: np.ndarray      # m/s, Exp 9 definition
    heading: np.ndarray
    random_heading: np.ndarray
    states: dict           # indices into start, shared by splits and replays

    @classmethod
    def build(cls, xy, speed, blocks, cuts, seed):
        blocks = [b for b in blocks if b.stop - b.start >= SPAN]
        if not blocks:
            raise ValueError("No complete held-out 280 ms spans")
        grid = np.concatenate([np.arange(b.start, b.stop-WIDTH+1) for b in blocks])
        origins = np.concatenate([np.arange(b.start, b.stop-SPAN+1) for b in blocks])
        start = np.searchsorted(grid, origins)
        vel = window_mean(smoothed_velocity(xy, blocks), grid)
        norm = np.linalg.norm(vel, axis=1, keepdims=True)
        rng = np.random.default_rng([seed, 10])
        angle = rng.uniform(-np.pi, np.pi, len(grid))
        random_heading = np.column_stack((np.cos(angle), np.sin(angle)))
        heading = np.divide(vel, norm, out=random_heading.copy(), where=norm > 1e-10)
        speeds = window_mean(speed, grid)
        v = speeds[start]
        level = np.searchsorted(cuts, v, side="right")
        running = v >= .15
        masks = dict(running=running, mid=level == 1, high=level == 2,
                     running_mid=running & (level == 1), running_high=running & (level == 2),
                     low=level == 0, immobile=v < .025)
        return cls(grid, start, window_mean(xy, grid), speeds, heading, random_heading,
                   {k: np.flatnonzero(m) for k, m in masks.items() if m.sum() >= 2})


def mean(values):
    valid = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(valid)) if valid else None


def ratio(a, b):
    return float(a/b) if a is not None and b is not None and abs(b) > 1e-12 else None


def moments(x, y):
    """Population covariances, Pearson denominators and r, column by column."""
    a, b = x - x.mean(0), y - y.mean(0)
    cov = (a*b).mean(0)
    sd = np.sqrt((a*a).mean(0) * (b*b).mean(0))
    return cov, sd, [ratio(c, d) for c, d in zip(cov, sd)]


def directional_rows(pb, pc, basis, windows):
    """Use one origin frame for both increments, including the low-speed null."""
    scale = basis.T * (100 / TAU)
    w = windows

    def residuals(i, j):
        drift = 100 * (w.position[j] - w.position[i])
        return [wrap(z[j] - z[i]) @ scale - drift for z in (pb, pc)]

    rows = []
    for h in LAGS:
        i, j = w.start, w.start + h//10
        vectors = residuals(i, j)
        if h in DELTAS:
            # Wrap the second increment independently, even across a lattice seam.
            vectors.extend(residuals(j, j + h//10))
        for state, sel in w.states.items():
            u = (w.random_heading if state in NULLS else w.heading)[i[sel]]
            b, c, *later = [project(x[sel], u) for x in vectors]
            cov, _, _ = moments(b, c)
            row = dict(state=state, lag_ms=h, cov_parallel_cm2=cov[0], cov_perp_cm2=cov[1])
            if later:
                bc, sd_bc, r_bc = moments(b, later[1])
                cb, sd_cb, r_cb = moments(c, later[0])
                for k, axis in enumerate(AXES):
                    row["r_" + axis] = mean((r_bc[k], r_cb[k]))
                    row[f"adjacent_{axis}_cm2"] = .5 * (bc[k] + cb[k])
                    row[f"sd_product_{axis}_cm2"] = .5 * (sd_bc[k] + sd_cb[k])
            rows.append(row)
    return rows


def contrasts(samples):
    """Paired differences on the same split and origins, before any averaging."""
    rows = [dict(control=name, **r) for name, data in samples.items() for r in data]
    for name in ("path", "theta"):
        for obs, replay in zip(samples["observed"], samples[name + "_replay"]):
            state, h = obs["state"], obs["lag_ms"]
            if (state, h) != (replay["state"], replay["lag_ms"]):
                raise ValueError("Unpaired replay")
            row = dict(control=name + "_excess", state=state, lag_ms=h)
            for key in obs:
                if key.startswith(("cov_", "adjacent_")):
                    row[key] = obs[key] - replay[key]
                if key.startswith("r_"):
                    a, b = obs[key], replay[key]
                    row["delta_" + key] = a - b if a is not None and b is not None else None
            rows.append(row)
    return rows


def phase_bins(phase, frames):
    """Circular midpoint of the two central 10 ms samples of a 40 ms window."""
    left = phase[frames + 1]
    center = left + .5 * wrap(phase[frames + 2] - left)
    return np.floor((center + np.pi) * PHASE_BINS / TAU).astype(int) % PHASE_BINS


def sweep_rows(eb, ec, phase, windows):
    """Phase is derived from A alone. Errors are from the two disjoint decoders."""
    w = windows
    bins = phase_bins(phase, w.grid[w.start])
    phase_rows, cycles, profiles = [], [], []
    for state, sel in w.states.items():
        idx = w.start[sel]
        null = state in NULLS
        u = (w.random_heading if null else w.heading)[idx]
        b, c = project(eb[idx], u), project(ec[idx], u)
        profile = []
        state_bins = bins[sel]
        for p in range(PHASE_BINS):
            mask = state_bins == p
            n = int(mask.sum())
            row = dict(state=state, phase_bin=p, n_windows=n)
            if n:
                x, y = b[mask], c[mask]
                cov, _, _ = moments(x, y)
                mb, mc = x.mean(0), y.mean(0)
                profile.append([mb, mc])
            for k, axis in enumerate(AXES):
                row[f"mean_{axis}_b_cm"] = mb[k] if n else None
                row[f"mean_{axis}_c_cm"] = mc[k] if n else None
                row[f"shared_{axis}_cm2"] = cov[k] if n >= 2 else None
            phase_rows.append(row)
        # Compute coherence before split averaging, since cells can change roles.
        coherence = [None, None]
        if len(profile) == PHASE_BINS:
            x, y = np.asarray(profile).transpose(1, 0, 2)
            _, _, coherence = moments(x, y)
        profiles.append(dict(state=state, profile_corr_parallel=coherence[0],
                             profile_corr_perp=coherence[1]))
        for h in CYCLES:
            end = idx + h//10
            # Local left at each endpoint. A random null uses one fixed frame per pair.
            v = u if null else w.heading[end]
            b2, c2 = project(eb[end], v), project(ec[end], v)
            _, _, bc = moments(b, c2)
            _, _, cb = moments(c, b2)
            cycles.append(dict(state=state, lag_ms=h, r_perp_bc=bc[1], r_perp_cb=cb[1],
                               r_perp=mean((bc[1], cb[1]))))
    return phase_rows, cycles, profiles


# A local, fixed-heading extension of the kinetic dynamics in Theorem 4.
# The stationary noise-driven part has covariance
# exp(-gamma |t|) [cos(wd t) + gamma/wd sin(wd |t|)] per unit position variance.
# A sinusoidal input adds a cosine covariance on the parallel axis only.
FIT_DELTAS = DELTAS[1:]
DELTA_IDX = [LAGS.index(h) for h in FIT_DELTAS]
DOUBLE_IDX = [LAGS.index(2*h) for h in FIT_DELTAS]


def oscillator_curve(f0_hz, zeta):
    """Unit variance displacement curve with Exp 5's exact 40 ms boxcar.

    Vectorized over natural frequency and damping. At zero damping this gives
    the phase-averaged harmonic drive response per unit output variance.
    """
    omega0 = TAU * np.asarray(f0_hz)[..., None]
    zeta = np.asarray(zeta)[..., None]
    gamma = omega0 * zeta
    wd = omega0 * np.sqrt(1 - zeta**2)
    a = gamma - 1j * wd
    h = np.array((0, *LAGS)) / 1000
    width = WIDTH / FS

    def primitive(t):
        x = a * np.abs(t)
        return (np.expm1(-x) + x) / a**2

    smooth = (primitive(h + width) + primitive(h - width) - 2*primitive(h)) / width**2
    kernel = np.real((1 - 1j * gamma / wd) * smooth)
    return 2 * (kernel[..., :1] - kernel[..., 1:])


def adjacent_cov(curve):
    """For stationary increments, Var(d1+d2) = 2 V(h) + 2 Cov(d1,d2)."""
    return .5 * curve[..., DOUBLE_IDX] - curve[..., DELTA_IDX]


def nonnegative_fit(x, y, drive=None):
    """One or two regressor nonnegative least squares for a bank of curves."""
    xx = np.sum(x*x, axis=1)
    xy = x @ y
    scale = np.maximum(0., xy / xx)
    power = np.zeros_like(scale)
    if drive is not None:
        dd, dy, xd = drive @ drive, drive @ y, x @ drive
        # Compare the two faces of the nonnegative quadrant, then its interior.
        drive_only = max(0., dy/dd)
        face = drive_only * dy > scale * xy
        scale[face], power[face] = 0., drive_only
        det = xx*dd - xd**2
        sx, sd = xy*dd - dy*xd, dy*xx - xy*xd
        inside = (det > 1e-12 * xx * dd) & (sx > 0) & (sd > 0)
        scale[inside], power[inside] = sx[inside]/det[inside], sd[inside]/det[inside]
    return scale, power


def compare_models(cov, signed, sd_product, theta_hz):
    """Joint fit to both axes of observed high-speed V(h) and signed r(h).

    Inputs have axes in rows and LAGS or FIT_DELTAS in columns. Condition on
    measured marginal decoder SD products for all models. This keeps independent
    readout noise in the Pearson denominator without adding it to shared V.
    """
    cov, signed, sd_product = map(np.asarray, (cov, signed, sd_product))
    y = np.column_stack((cov, signed))
    if not np.isfinite(y).all() or not np.all(np.isfinite(sd_product) & (sd_product > 0)):
        return dict(status="undefined observed correlation or scale")
    if not np.any(cov):
        return dict(status="no shared displacement signal")
    # Equal fractional squared-error weight for each of four response series.
    weight = np.column_stack([np.broadcast_to(1 / np.maximum(
        np.linalg.norm(a, axis=1, keepdims=True), 1e-12), a.shape) for a in (cov, signed)])
    centered = np.column_stack([a - a.mean(1, keepdims=True) for a in (cov, signed)])
    sst = (weight * centered)**2

    def design(kernel, axis):
        return np.concatenate((kernel, adjacent_cov(kernel) / sd_product[axis]), axis=-1)

    def fit(bank, drive=None):
        pred, scales, powers = [], [], []
        for k in range(2):
            x = design(np.atleast_2d(bank), k)
            d = design(drive, k) if k == 0 and drive is not None else None
            s, p = nonnegative_fit(x * weight[k], y[k] * weight[k],
                                   d * weight[k] if d is not None else None)
            fitted = x * s[:, None]
            if d is not None:
                fitted += d * p[:, None]
            pred.append(fitted)
            scales.append(s)
            powers.append(p)
        pred = np.stack(pred, axis=1)
        errors = ((pred - y) * weight)**2
        loss = errors.sum(axis=(1, 2))
        i = int(np.argmin(loss))

        def r2(err, total):
            return float(1 - err.sum()/total.sum()) if total.sum() > 1e-20 else None

        result = dict(r2=r2(errors[i], sst), weighted_sse=loss[i])
        if drive is not None:
            result["parallel_drive_variance_cm2"] = powers[0][i]
        for k, axis in enumerate(AXES):
            split = len(LAGS)
            err, total = errors[i, k], sst[k]
            result[axis] = dict(scale=scales[k][i],
                                cov_r2=r2(err[:split], total[:split]),
                                signed_r2=r2(err[split:], total[split:]),
                                cov_cm2=pred[i, k, :split].tolist(),
                                signed_r=pred[i, k, split:].tolist())
        return i, result

    # Profile out the linear variances, search a broad grid, refine locally.
    drive = oscillator_curve(theta_hz, 0.) if theta_hz is not None else None
    f_grid = np.linspace(1., 20., 77)
    z_grid = np.linspace(.01, .99, 50)
    df, dz = .25, .02
    for _ in range(11):
        f, z = (v.ravel() for v in np.meshgrid(f_grid, z_grid))
        i, oscillator = fit(oscillator_curve(f, z), drive)
        f0, zeta = f[i], z[i]
        df, dz = df / 5, dz / 5
        f_grid = np.clip(f0 + df * np.arange(-5, 6), 1., 20.)
        z_grid = np.clip(zeta + dz * np.arange(-5, 6), .01, .99)
    oscillator.update(f0_hz=f0, zeta=zeta, gamma_per_s=TAU*f0*zeta,
                      damped_hz=f0*np.sqrt(1-zeta**2), drive_hz=theta_hz,
                      at_search_boundary=bool(f0 in (1., 20.) or zeta in (.01, .99)))
    h = np.asarray(LAGS) / 1000
    w = WIDTH / FS
    # Box-averaged Brownian motion and random constant velocity, respectively.
    diffusion = np.where(h < w, h**2/w - h**3/(3*w**2), h - w/3)
    return dict(status="ok", lags_ms=LAGS, signed_deltas_ms=FIT_DELTAS,
                oscillator=oscillator, diffusion=fit(diffusion)[1], ballistic=fit(h**2)[1])


TABLE_KEYS = dict(directional_lag_curves=("state", "control", "lag_ms"),
                  theta_phase_sweeps=("state", "control", "phase_bin"),
                  cycle_alternation=("state", "control", "lag_ms"),
                  sweep_summary=("state", "control"))
IDENTITY = ("recording", "module", "rat")


def pool_tables(tables, level):
    """Average complete split estimates, then module-days within rat, then rats."""
    output = {}
    for name, keys in TABLE_KEYS.items():
        groups = defaultdict(list)
        if level == "rats":
            keys = ("rat", *keys)
        for row in tables[name]:
            groups[tuple(row[k] for k in keys)].append(row)
        output[name] = []
        for key, group in groups.items():
            row = dict(zip(keys, key))
            metrics = set().union(*(r.keys() for r in group)) - set(keys) - set(IDENTITY)
            for m in sorted(metrics - {"module_days"}):
                row[m] = mean(r.get(m) for r in group)
            if level == "rats":
                row["module_days"] = len(group)
            elif level == "equal_rat":
                row.update(n_rats=len(group), module_days=sum(r["module_days"] for r in group))
            output[name].append(row)
    return output


def derive_summaries(tables):
    """Ratios and peak-to-trough amplitudes belong to the pooled curves."""
    def profile_key(r):
        return tuple(r.get(k) for k in (*IDENTITY, "state", "control"))

    curves = defaultdict(dict)
    for r in tables["directional_lag_curves"]:
        a, b = r["cov_parallel_cm2"], r["cov_perp_cm2"]
        r.update(anisotropy_ratio=ratio(a, b), parallel_minus_perp_cm2=a-b)
        curves[profile_key(r)][r["lag_ms"]] = r
    tables["directional_summary"] = []
    for curve in curves.values():
        at60 = curve[60]
        summary = {k: at60[k] for k in (*IDENTITY, "state", "control", "speed_cm_s",
                                        "module_days", "n_rats") if k in at60}
        for axis in AXES:
            field = f"cov_{axis}_cm2"
            peak = max(curve, key=lambda h: curve[h][field])
            summary[f"peak_{axis}_ms"] = peak
            summary[f"peak_{axis}_cm2"] = curve[peak][field]
            summary[f"{axis}_60_cm2"] = at60[field]
        summary.update(anisotropy_ratio_60=at60["anisotropy_ratio"],
                       parallel_minus_perp_60_cm2=at60["parallel_minus_perp_cm2"])
        tables["directional_summary"].append(summary)

    profiles = defaultdict(list)
    for r in tables["theta_phase_sweeps"]:
        r["phase_center_rad"] = TAU * ((r["phase_bin"] + .5) / PHASE_BINS - .5)
        for axis in AXES:
            r[f"mean_{axis}_cm"] = mean(r.get(f"mean_{axis}_{s}_cm") for s in ("b", "c"))
        profiles[profile_key(r)].append(r)
    for r in tables["sweep_summary"]:
        profile = profiles[profile_key(r)]
        for axis in AXES:
            values = [p[f"mean_{axis}_cm"] for p in profile]
            complete = len(values) == PHASE_BINS and None not in values
            r[f"peak_to_trough_{axis}_cm"] = max(values) - min(values) if complete else None


def analyze(job):
    """One Gardner module-day. Reuse the Exp 9 training and replay machinery."""
    gardner, lag, theta = wave3()
    archive, record, member, txt, module, seed, splits = job
    with zipfile.ZipFile(archive) as zf:
        sessions = gardner.parse_sessions_txt(zf.read(txt).decode())
        intervals = next(e["intervals"] for e in sessions if e["name"] == FIELD)
        with np.load(io.BytesIO(zf.read(member)), allow_pickle=True) as z:
            t, xy = z["t"], np.column_stack((z["x"], z["y"]))
            sp = z[module].item()
    spikes = [np.asarray(sp[i]) for i in sorted(sp)]
    first, held = theta.split_field(lag.segments(t, xy, intervals))
    train = theta.Frames.load(first, t, xy, spikes)
    data = theta.Frames.load(held, t, xy, spikes)
    ptr = train.xy.reshape(-1, WIDTH, 2).mean(1)
    strn = train.speed.reshape(-1, WIDTH).mean(1)
    ctr = train.counts.reshape(-1, WIDTH, len(spikes)).sum(1)
    spacing, angle, basis, inv = gardner.estimate_lattice_and_spacing(*ptr.T, ctr, .04)
    train_truth = true_phase(ptr, inv)
    maps = gardner.fit_torus_maps_periodic(*train_truth.T, ctr, .04, n_grid=24)
    cuts = np.quantile(strn, [1/3, 2/3])
    w = Windows.build(data.xy, data.speed, data.blocks, cuts, seed)
    truth = true_phase(w.position, inv)
    base = theta.path_expectation(data, ptr, strn, ctr)
    replay = np.random.default_rng(seed).poisson(base).astype(np.int16)
    samples = dict(observed=theta.sum_window(data.counts, w.grid),
                   path_replay=theta.sum_window(replay, w.grid))
    del replay
    identity = dict(recording=record, rat=record.split("_")[1], module=module)
    info = dict(**identity, seed=seed, cells=len(spikes), lattice_m=spacing,
                lattice_angle_rad=angle, basis_m=basis.tolist(), train_bins=len(ptr),
                train_speed_cuts_cm_s=(100*cuts).tolist(), held_segments=len(held),
                n_origins={s: len(sel) for s, sel in w.states.items()}, calibration=[])
    tables = {name: [] for name in TABLE_KEYS}
    psd = []
    for split, (a, b, c) in enumerate(lag.partitions(ctr.mean(0), seed, splits)):
        rate_a = FS * data.counts[:, a].sum(1)
        phase, _ = theta.theta_trace(rate_a, data.blocks)
        psd.append(theta.spectrum(rate_a, data.blocks))
        train_phase, _ = theta.theta_trace(FS * train.counts[:, a].sum(1), train.blocks)
        modulation = theta.phase_maps(ptr, strn, train.counts, train_phase, cuts)
        mu = theta.theta_expectation(base, modulation, data.xy, data.speed, phase, cuts)
        rng = np.random.default_rng([seed, split, 9])
        samples["theta_replay"] = theta.sum_window(rng.poisson(mu).astype(np.int16), w.grid)
        del mu, modulation

        biases = [calibration(lag.torus_decoder(ctr[:, cells], maps[cells]), train_truth, basis)
                  for cells in (b, c)]
        info["calibration"].append({name: dict(offset_rad=offset.tolist(), bias_cm=bias.tolist())
                                    for name, (offset, bias) in zip(("B", "C"), biases)})
        lag_samples = {}
        for control, counts in samples.items():
            decoded = [lag.torus_decoder(counts[:, cells], maps[cells]) for cells in (b, c)]
            lag_samples[control] = directional_rows(*decoded, basis, w)
            errors = [errors_cm(z, truth, basis, bias) for z, bias in zip(decoded, biases)]
            sweeps, cycles, profiles = sweep_rows(*errors, phase, w)
            for name, rows in (("theta_phase_sweeps", sweeps), ("cycle_alternation", cycles),
                               ("sweep_summary", profiles)):
                tables[name].extend(dict(control=control, **r) for r in rows)
        tables["directional_lag_curves"].extend(contrasts(lag_samples))
    info["subset_a"] = theta.spectral_summary(np.mean(psd, axis=0))
    speeds = {s: 100*w.speed[w.start[sel]].mean() for s, sel in w.states.items()}
    day = pool_tables(tables, "module_days")
    for rows in day.values():
        for r in rows:
            state = r["state"]
            r.update(identity, speed_cm_s=speeds[state], origins_per_split=len(w.states[state]),
                     subset_a_peak_hz=info["subset_a"]["peak_hz"])
    return day, info


def fit_fast_foraging(equal):
    high = {r["lag_ms"]: r for r in equal["directional_lag_curves"]
            if r["state"] == "high" and r["control"] == "observed"}
    if not all(h in high for h in LAGS):
        return dict(status="no complete observed high-speed curve")

    def series(field, lags):
        return np.array([[high[h][field.format(axis)] for h in lags] for axis in AXES], float)

    return compare_models(series("cov_{}_cm2", LAGS), series("r_{}", FIT_DELTAS),
                          series("sd_product_{}_cm2", FIT_DELTAS), high[60]["subset_a_peak_hz"])


METHODS = dict(
    design="Gardner open_field_1. Exp 5/9 chronological first half on the 40 ms grid trains "
           "lattice, 24x24 periodic maps, replay and calibration. Rate-balanced disjoint A/B/C "
           "splits. Uniform-prior circular posterior means. Held-out 40 ms windows every 10 ms "
           "(Exp 9 used 40 ms origins), common 280 ms support within one tracking segment.",
    heading="Mean velocity in the origin window after segment-local finite differences and "
            "Gaussian smoothing (30 ms SD, +/-120 ms, edge padding). Forward and left unit axes. "
            "Seeded isotropic heading per origin for low, immobile and undefined directions, "
            "shared by both decoders, all splits and controls.",
    states="Exp 9 mean unsmoothed speed at origin. running >=15 cm/s, low/mid/high use training "
           "terciles, running_mid and running_high intersect these definitions, immobile <2.5 cm/s. "
           "Later windows can change state. Groups with fewer than two origins are omitted.",
    theta="Only A provides theta. Exp 9 blockwise 6-10 Hz Butterworth and Hilbert transform, "
          "separately on each half. Circular midpoint of central two frames for eight phase bins "
          "from -pi to pi. Welch peak of the split-mean A spectrum on the held-out half. "
          "Spike-derived phase is a proxy. A band maximum alone cannot establish oscillation.",
    replay="Exp 9 position/speed maps plus independent Poisson replay with or without training "
           "phase gains (7 cm smoothing, 50 ms shrinkage) evaluated at observed A phase. Draw "
           "once per cell per 10 ms frame before summing overlapping windows. Phase replay can "
           "also absorb collective activity synchronized with A.",
    directional="Wrap each decoded increment per lattice coordinate and map to cm, subtract "
                "window-mean physical displacement, then project and center. Covariances use "
                "population normalization. Both adjacent increments use origin heading. r is "
                "mean Pearson across B then C and C then B. sd_product is the mean product "
                "of the corresponding marginal SDs. Twenty ms increments have window overlap. "
                "Excess = paired observed minus replay. delta_r is a difference of correlations. "
                "Parallel/perp is signed and unstable near zero, null for |perp| <= 1e-12.",
    errors="True radians = 2*pi*((mean_xy @ training_inverse.T) mod 1), same absolute origin "
           "as map training. For each split and decoder, subtract circular training offset "
           "before wrapping decoded minus true phase. Convert to cm with training basis and "
           "subtract remaining training mean vector. Freeze both offsets for all held-out samples.",
    sweeps="Bin B and C separately. Shared variance is within-bin centered cross-covariance. "
           "Peak-to-trough uses the eight pooled B/C means. Profile coherence is paired Pearson "
           "across bins within split, averaged afterwards. Missing bins or zero variance can "
           "make statistics undefined. Cycle lags are nominal half, one and two theta periods. "
           "Use local left at each endpoint (same random axis per null pair). Positive lag "
           "r_perp_bc pairs earlier B with later C. r_perp averages BC and CB.",
    pooling="Mean of defined split estimates per module-day, then module-days per rat, then "
            "rats equally. Counts at pooled levels are means except module_days and n_rats. "
            "Ratios, maxima over sampled lags and amplitudes are computed after pooling. "
            "Splits and overlapping windows "
            "are dependent. Descriptive estimates do not establish causation or significance.",
    oscillator="Joint descriptive fit to observed equal-rat high-tercile covariance and "
               "40-120 ms signed r on both axes. The local fixed-heading extension of Theorem 4 uses "
               "x'' + 2 gamma x' + (2 pi f0)^2 x = white noise plus a parallel sinusoidal drive "
               "at the equal-rat A peak. Common f0 in [1,20] Hz and zeta=gamma/(2 pi f0) in "
               "[.01,.99], nonnegative noise-driven variances per axis and parallel harmonic "
               "response variance in cm^2. Exact 40 ms boxcar for all kernels. Diffusion scale "
               "in cm^2/s and constant random velocity variance in cm^2/s^2. Predict signed r "
               "as (V(2h)/2 - V(h)) divided by measured mean SD product, approximating the "
               "pooled Pearson scale. Grid refinement with nonnegative least squares. Weight "
               "each series by inverse sum of squares, R2 uses within-series centered totals. "
               "In-sample scores, unequal parameter counts. Turning, torus wrapping, decoder "
               "nonlinearity and nonstationary noise may violate the model.")


def write_results(out, results, seed, splits, workers, elapsed):
    days = {k: [r for tables, _ in results for r in tables[k]] for k in TABLE_KEYS}
    rats = pool_tables(days, "rats")
    equal = pool_tables(rats, "equal_rat")
    summary = dict(module_days=days, rats=rats, equal_rat=equal)
    for tables in summary.values():
        derive_summaries(tables)
    report = dict(methods=METHODS, seed=seed, splits=splits, workers=workers, elapsed_s=elapsed,
                  epoch=FIELD, window_ms=40, step_ms=10, lags_ms=LAGS, signed_deltas_ms=DELTAS,
                  cycle_lags_ms=CYCLES, phase_bins=PHASE_BINS, inventory=[i for _, i in results],
                  summary=summary, bounded_oscillator_fit=fit_fast_foraging(equal))
    out.mkdir(parents=True, exist_ok=True)
    for table in ("directional_lag_curves", "theta_phase_sweeps"):
        rows = [dict(level=level, **r) for level, tables in summary.items() for r in tables[table]]
        path = out / f"exp10_{table}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    path = out / "exp10_mec_heading_sweeps_results.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=np.generic.item) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=ROOT / "data/gardner_grid.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/exp10")
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=202610)
    args = parser.parse_args()
    if min(args.workers, args.splits) < 1 or args.seed < 0:
        parser.error("--workers and --splits must be positive and --seed nonnegative")
    if not args.zip_path.is_file():
        parser.error(f"Missing Gardner zip file: {args.zip_path}")
    _, _, theta = wave3()
    start = time.monotonic()
    tasks = list(theta.jobs(args.zip_path, args.seed, args.splits))
    workers = min(args.workers, len(tasks))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for day, info in pool.map(analyze, tasks):
            results.append((day, info))
            print(info["recording"], info["module"], info["n_origins"], flush=True)
    elapsed = round(time.monotonic() - start, 2)
    write_results(args.out_dir, results, args.seed, args.splits, workers, elapsed)
    print(f"Completed {len(results)} Gardner module-days in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
