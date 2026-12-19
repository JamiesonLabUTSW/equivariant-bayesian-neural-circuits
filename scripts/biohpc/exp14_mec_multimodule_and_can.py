#!/usr/bin/env python3
"""Exp 14. Simultaneous Gardner modules, signed turn prediction and paced grid CAN.

Use only a trusted Gardner archive (the spike dictionaries are pickled).
Requires the same staged scripts and scientific Python environment as Exp 10.
"""
import argparse
import csv
import io
import json
import os
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import exp10_mec_heading_sweeps as mec
from exp10_mec_heading_sweeps import FS, TAU, WIDTH, AXES, mean, ratio, wrap

STATES = ("high", "running", "immobile")
CONTROLS = ("observed", "path_replay", "theta_replay")
TURN_MS = (60, 100, 150, 200, 300, 400)
CYCLE_MS = (0, 60, 120, 180, 240)
PACING = (6., 8., 10.)
REPLICATES = 3
ADAPT = .078
CAN_BASIS = .60 * np.array([[1., .5], [0., np.sqrt(.75)]])


def difference(a, b):
    return None if a is None or b is None else float(a - b)


def train_bins(train):
    return (train.xy.reshape(-1, WIDTH, 2).mean(1),
            train.speed.reshape(-1, WIDTH).mean(1),
            train.counts.reshape(-1, WIDTH, train.counts.shape[1]).sum(1))


class Torus:
    """One basis and training map per module, one frozen calibration per readout."""

    def __init__(self, ptr, ctr, w, populations, basis=None):
        gardner, lag, _ = mec.wave3()
        if basis is None:
            spacing, angle, basis, inv = gardner.estimate_lattice_and_spacing(*ptr.T, ctr, .04)
        else:
            spacing, angle, inv = np.linalg.norm(basis[:, 0]), 0., np.linalg.inv(basis)
        self.basis = basis
        self.truth = mec.true_phase(w.position, inv)
        truth = mec.true_phase(ptr, inv)
        maps = gardner.fit_torus_maps_periodic(*truth.T, ctr, .04, n_grid=24)
        self.populations = []
        self.info = dict(lattice_m=spacing, angle_rad=angle, basis_m=basis.tolist(),
                         cells=len(maps), train_bins=len(ptr), calibration=[])
        for cells in populations:
            subset = maps[cells]
            bias = mec.calibration(lag.torus_decoder(ctr[:, cells], subset), truth, basis)
            self.populations.append((cells, subset, bias))
            self.info["calibration"].append(dict(cells=len(subset), offset_rad=bias[0].tolist(),
                                                 bias_cm=bias[1].tolist()))

    def decode(self, counts):
        _, lag, _ = mec.wave3()
        for cells, maps, bias in self.populations:
            phase = lag.torus_decoder(np.ascontiguousarray(counts[:, cells]), maps)
            yield phase, mec.errors_cm(phase, self.truth, self.basis, bias)


def theta_proxy(train, held, cells):
    _, _, theta = mec.wave3()

    def rate(data):
        return FS * data.counts[:, cells].sum(1)

    trace = rate(held)
    peak = theta.spectral_summary(theta.spectrum(trace, held.blocks))["peak_hz"]
    return (theta.theta_trace(rate(train), train.blocks)[0],
            theta.theta_trace(trace, held.blocks)[0], peak)


def replay_samples(train, held, bins, cuts, grid, references, seed):
    """One count per 10 ms per cell, summed *after* drawing. No window resampling.

    Each reference is a list of (target cells, disjoint source phase) tuples.
    A two-way cross-fit permits a full-population null even without a third module.
    """
    _, _, theta = mec.wave3()
    yield "observed", theta.sum_window(held.counts, grid)
    base = theta.path_expectation(held, *bins)
    draw = np.random.default_rng(seed).poisson(base).astype(np.int16)
    yield "path_replay", theta.sum_window(draw, grid)
    ptr, strn, _ = bins
    for k, (label, folds) in enumerate(references.items()):
        rng = np.random.default_rng([seed, k, 9])
        for cells, (train_phase, phase, _) in folds:
            modulation = theta.phase_maps(ptr, strn, train.counts[:, cells], train_phase, cuts)
            mu = theta.theta_expectation(base[:, cells], modulation, held.xy, held.speed,
                                         phase, cuts)
            draw[:, cells] = rng.poisson(mu)
            del mu, modulation
        yield label, theta.sum_window(draw, grid)


def foraging(n, seed):
    """Correlated turns with soft wall avoidance, in meters at 100 Hz."""
    rng = np.random.default_rng([seed, 14])
    xy = np.zeros((n, 2))
    angle, omega = 0., 0.
    t = np.arange(n) / FS
    speed = .35 + .09*np.sin(1.3*t) + .04*np.cos(3.7*t)
    for i in range(1, n):
        x, y = xy[i-1]
        omega = .965*omega + .35*rng.normal()
        home = np.arctan2(-y, -x)
        turn = 9 * np.clip((np.hypot(x, y)-.56)/.23, 0, 1) * wrap(home-angle)
        angle += (omega + turn) / FS
        xy[i] = xy[i-1] + speed[i]/FS * np.array([np.cos(angle), np.sin(angle)])
    return xy


def simulate_can(xy, hz, g_adapt, seed, substeps=2):
    """Rate sheet on a triangular lattice. Default Euler step dt = tau_E = 5 ms.

    tau_E du/dt = -u + exp(J [(1-p) K_shift*u + p K_place] - g a + noise) / PV
    tau_S da/dt = u - a.  PV is the instantaneous spatial mean of the numerator.
    K is a sum of three cosines. Its six Fourier coefficients implement the
    recurrent convolution exactly. A displacement of the kernel implements
    velocity input. A spatial cue with theta-varying weight p limits drift.
    No lateral input, alternate-cycle counter or half-frequency term.
    """
    if substeps <= 0 or substeps % 2:
        raise ValueError("Use an even number of Euler steps per 10 ms spike bin")
    n = 32
    dt, tau_e, tau_s = 1/(FS*substeps), .005, .050
    x, y = np.mgrid[:n, :n].reshape(2, -1) * TAU/n
    modes = np.column_stack((x, y, x+y))
    c, s = np.ascontiguousarray(np.cos(modes).T), np.ascontiguousarray(np.sin(modes).T)
    waves = TAU * np.array([[1., 0.], [0., 1.], [1., 1.]]) @ np.linalg.inv(CAN_BASIS)
    v = np.diff(xy, axis=0, prepend=xy[:1]) * FS
    v[0] = v[1]
    v = np.repeat(v, substeps, axis=0)
    heading = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    pos = np.repeat(xy, substeps, axis=0)
    pos -= dt*(substeps-1-np.arange(len(pos)) % substeps)[:, None]*v
    phase = TAU * hz * dt * np.arange(len(pos))
    pin = 24*tau_e * (1 + .8*np.cos(phase + .8))
    # Isotropic input jitter, per 5 ms neural time constant, independent of pacing.
    jitter = np.random.default_rng([seed, 43]).normal(size=(len(xy)*2, 2))
    velocity = v + .95*np.cos(phase)[:, None]*heading + 1.2*np.repeat(jitter, substeps//2, axis=0)
    shift = tau_e * velocity @ waves.T
    cs, ss = np.cos(shift), np.sin(shift)
    place = pos @ waves.T
    cx, sx = pin[:, None]*np.cos(place), pin[:, None]*np.sin(place)
    u = np.exp(3*c.sum(0))
    u /= u.mean()
    a = u.copy()
    noise, spikes = (np.random.default_rng([seed, i]) for i in (41, 42))
    counts = np.empty((len(xy), n*n), np.int16)
    peaks = np.empty(len(pos))
    for i in range(len(pos)):
        re, im = (c @ u)/u.size, (s @ u)/u.size
        rc = (1-pin[i])*(re*cs[i] - im*ss[i]) + cx[i]
        rs = (1-pin[i])*(im*cs[i] + re*ss[i]) + sx[i]
        exc = np.exp(3*(rc @ c + rs @ s) - g_adapt*a + .025*noise.standard_normal(u.size))
        a += (dt/tau_s)*(u-a)
        u += (dt/tau_e)*(exc / exc.mean() - u)
        peaks[i] = u.max()
        # Septal modulation of output gain makes spike-derived theta observable.
        if i % substeps == 0:
            mu = 0.
        mu += dt * (.05 + 1.8*(1 + .55*np.cos(phase[i]))*u)
        if (i+1) % substeps == 0:
            counts[i//substeps] = spikes.poisson(mu)
    return counts, dict(min_bump_peak=peaks.min(), max_bump_peak=peaks.max(),
                        mean_rate_hz=FS*counts.mean())


def lateral_spectrum(b, c, w, hz):
    """Signed cross-power over continuous held-out foraging, with no state stitching."""
    from scipy.signal import csd
    if not np.all(np.diff(w.grid) == 1):
        raise ValueError("CAN spectral estimate requires uninterrupted windows")
    x, y = (mec.project(e, w.heading)[:, 1] for e in (b, c))
    f, bc = csd(x, y, fs=FS, nperseg=min(800, len(x)), nfft=1000)
    band = (f >= 1.5) & (f <= 12)
    peak = np.flatnonzero(band)[np.argmax(bc.real[band])]
    total = np.sqrt(x.var()*y.var())

    def fraction(center):
        power = bc.real[np.abs(f - center) <= .300001].sum() * (f[1]-f[0])
        return ratio(power, total)

    return dict(lateral_peak_hz=f[peak], lateral_peak_fraction=fraction(f[peak]),
                lateral_period_ms=1000/f[peak], half_drive_hz=hz/2,
                half_drive_fraction=fraction(hz/2), fixed_4hz_fraction=fraction(4.),
                deviation_from_half_hz=f[peak]-hz/2, deviation_from_4hz=f[peak]-4)


def can_trial(hz, g, seconds, seed, substeps=2):
    _, lag, theta = mec.wave3()
    xy = foraging(int(seconds*FS)//8*8, seed)
    counts, diagnostics = simulate_can(xy, hz, g, seed, substeps)

    def frames(idx):
        x = xy[idx]
        speed = np.linalg.norm(np.gradient(x, 1/FS, axis=0), axis=1)
        return theta.Frames(x, speed, counts[idx], [slice(0, len(x))])

    tr, te = map(frames, np.split(np.arange(len(xy)), 2))
    bins = train_bins(tr)
    ptr, strn, ctr = bins
    cuts = np.quantile(strn, [1/3, 2/3])
    w = mec.Windows.build(te.xy, te.speed, te.blocks, cuts, seed)
    w.states = {k: v for k, v in w.states.items() if k in STATES}
    a, b, c = next(lag.partitions(ctr.mean(0), seed, 1))
    ref = theta_proxy(tr, te, a)
    torus = Torus(ptr, ctr, w, (b, c), CAN_BASIS)
    samples = replay_samples(tr, te, bins, cuts, w.grid,
                             {"theta_replay": [(np.r_[b, c], ref)]}, seed)
    tables = {k: [] for k in mec.TABLE_KEYS}
    lags = {}
    for control, sample in samples:
        (pb, eb), (pc, ec) = torus.decode(sample)
        if control == "observed":
            spectrum = lateral_spectrum(eb, ec, w, hz)
        lags[control] = mec.directional_rows(pb, pc, CAN_BASIS, w)
        rows = mec.sweep_rows(eb, ec, ref[1], w)
        for table, group in zip(("theta_phase_sweeps", "cycle_alternation", "sweep_summary"), rows):
            tables[table].extend(dict(control=control, **r) for r in group)
    tables["directional_lag_curves"] = mec.contrasts(lags)
    mec.derive_summaries(tables)
    summary = []
    for state in w.states:
        def select(table, key, control="observed"):
            return {r[key]: r for r in tables[table]
                    if r["state"] == state and r["control"] == control}

        phase = select("theta_phase_sweeps", "phase_bin")
        profiles = {r["control"]: r for r in tables["sweep_summary"] if r["state"] == state}
        cycles = select("cycle_alternation", "lag_ms")
        lag120 = select("directional_lag_curves", "lag_ms")[120]
        excess = select("directional_lag_curves", "lag_ms", "theta_excess")[120]
        amps = [p["mean_parallel_cm"] for p in phase.values()]
        top = low = None
        if None not in amps:
            top = phase[np.argmax(amps)]["shared_perp_cm2"]
            low = phase[np.argmin(amps)]["shared_perp_cm2"]
        row = dict(seed=seed, theta_hz=hz, g_adapt=g, state=state, theta_proxy_hz=ref[2],
                   **spectrum,
                   forward_pp_cm=profiles["observed"]["peak_to_trough_parallel_cm"],
                   theta_replay_pp_cm=profiles["theta_replay"]["peak_to_trough_parallel_cm"],
                   fan_peak_cm2=top, fan_trough_cm2=low, fan_ratio=ratio(top, low),
                   cov_parallel_120_cm2=lag120["cov_parallel_cm2"],
                   cov_perp_120_cm2=lag120["cov_perp_cm2"],
                   excess_parallel_120_cm2=excess["cov_parallel_cm2"],
                   excess_perp_120_cm2=excess["cov_perp_cm2"],
                   rebound_r=difference(cycles[240]["r_perp"], cycles[120]["r_perp"]),
                   **{f"r_perp_{h}": cycles[h]["r_perp"] for h in mec.CYCLES},
                   **diagnostics)
        summary.append(row)
    return dict(seed=seed, theta_hz=hz, g_adapt=g, summary=summary, curves=tables,
                dt_ms=1000/(FS*substeps), population_sizes=[len(a), len(b), len(c)],
                decoder=torus.info)


def pacing_comparison(trials):
    """Use each continuous trial once. 8 Hz calibration cannot distinguish the models."""
    rows = [trial["summary"][0] for trial in trials]
    results = []
    for g in (0., ADAPT):
        for hz in PACING:
            group = [r for r in rows if (r["g_adapt"], r["theta_hz"]) == (g, hz)]
            if not group:
                continue
            peaks = np.array([r["lateral_peak_hz"] for r in group])
            results.append(dict(g_adapt=g, theta_hz=hz, n_seeds=len(group),
                                mean_peak_hz=peaks.mean(), sd_peak_hz=peaks.std(),
                                half_drive_mae_hz=np.abs(peaks-hz/2).mean(),
                                fixed_4hz_mae_hz=np.abs(peaks-4).mean(),
                                **{k: mean(r[k] for r in group) for k in (
                                    "lateral_peak_fraction", "half_drive_fraction",
                                    "fixed_4hz_fraction")}))
    return results


@dataclass
class Readout:
    phase: np.ndarray
    error: np.ndarray
    halves: tuple


def split_halves(ctr, seed):
    """Distribute adjacent ranks by training firing rate between two halves."""
    rng = np.random.default_rng(seed)
    order = np.argsort(ctr.mean(0), kind="stable")
    if len(order) < 2:
        raise ValueError("A split-half reference needs at least two cells")
    paired = rng.permuted(order[:len(order)//2*2].reshape(-1, 2), axis=1)
    return np.r_[paired[:, 0], order[paired.size:]], paired[:, 1]


def module_readouts(job):
    tr, te, bins, cuts, w, halves, references, seed = job
    torus = Torus(bins[0], bins[2], w, (slice(None), *halves))
    samples = replay_samples(tr, te, bins, cuts, w.grid, references, seed)
    results = {}
    for name, counts in samples:
        (phase, error), (_, h1), (_, h2) = torus.decode(counts)
        results[name] = Readout(phase, error, (h1, h2))
    return torus.basis, results, torus.info


def normalize(r, aa, bb):
    if r is None or aa is None or bb is None or min(aa, bb) <= 0:
        return None
    return ratio(r, np.sqrt(aa*bb))


def increment(phase, basis, w, i, j):
    """Exp 10 wraps in each module's own coordinates before comparison in cm."""
    return (wrap(phase[j] - phase[i]) @ (basis.T * (100/TAU))
            - 100*(w.position[j] - w.position[i]))


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [slice(i, j) for i, j in edges.reshape(-1, 2)]


def phase_locking(a, b, w):
    """Circular phase difference at prespecified bands, with segment-edge guard."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    local = [mec.project(z.error, w.heading) for z in (a, b)]
    random = [mec.project(z.error, w.random_heading) for z in (a, b)]
    blocks = np.split(np.arange(len(w.grid)), 1 + np.flatnonzero(np.diff(w.grid) != 1))
    estimates = {s: {} for s in w.states}
    for k, (axis, center) in enumerate(zip(AXES, (8.16, 4.08))):
        sos = butter(3, (center-.8, center+.8), fs=FS, btype="bandpass", output="sos")
        traces = np.column_stack([x[:, k] for x in (*local, *random)])
        values = np.full((len(w.grid), 2), np.nan, complex)
        for block in blocks:
            if len(block) <= 2*FS:
                continue
            z = hilbert(sosfiltfilt(sos, traces[block], axis=0), axis=0)
            z = z[FS:-FS]
            cross = z[:, ::2] * z[:, 1::2].conj()
            amplitude = np.abs(cross)
            values[block[FS:-FS]] = np.divide(cross, amplitude, where=amplitude > 1e-12,
                                               out=np.full_like(cross, np.nan))
        for state, sel in w.states.items():
            v = values[w.start[sel], int(state in mec.NULLS)]
            v = v[np.isfinite(v)]
            m = v.mean() if len(v) >= 2 else None
            estimates[state].update({f"plv_{axis}": abs(m) if m is not None else None,
                                     f"phase_cos_{axis}": m.real if m is not None else None,
                                     f"phase_sin_{axis}": m.imag if m is not None else None,
                                     f"n_band_{axis}": len(v)})
    return estimates


def cross_curves(a, b, bases, phase, w, split_source=False):
    """Only the theta-binned analysis drops the donating half of the first module."""
    rows = []
    sweeps, _, profiles = mec.sweep_rows(a.halves[1] if split_source else a.error,
                                         b.error, phase, w)
    rows.extend(dict(measure="phase", **r) for r in sweeps)
    locking = phase_locking(a, b, w)
    frames = {}
    for profile in profiles:
        state = profile["state"]
        idx = w.start[w.states[state]]
        u = (w.random_heading if state in mec.NULLS else w.heading)[idx]
        x, y = [mec.project(z.error[idx], u) for z in (a, b)]
        frames[state] = idx, u
        row = dict(measure="locking", n_windows=len(idx), **profile, **locking[state])
        within = [mec.moments(*(mec.project(h[idx], u) for h in z.halves))[2] for z in (a, b)]
        zero = mec.moments(x, y)[2]
        for k, axis in enumerate(AXES):
            aa, bb = within[0][k], within[1][k]
            row.update({f"r_{axis}": zero[k], f"r_aa_{axis}": aa, f"r_bb_{axis}": bb,
                        f"r_norm_{axis}": normalize(zero[k], aa, bb)})
        lateral = {}
        for h in CYCLE_MS:
            end = idx + h//10
            v = u if state in mec.NULLS else w.heading[end]
            x2, y2 = [mec.project(z.error[end], v) for z in (a, b)]
            ab, ba = mec.moments(x, y2)[2], mec.moments(y, x2)[2]
            cycle = dict(state=state, measure="cycle", lag_ms=h, n_windows=len(idx))
            for k, axis in enumerate(AXES):
                cycle.update({f"r_ab_{axis}": ab[k], f"r_ba_{axis}": ba[k],
                              f"r_{axis}": mean((ab[k], ba[k]))})
            lateral[h] = cycle["r_perp"]
            rows.append(cycle)
        row.update(dip_60_to_120=difference(lateral[60], lateral[120]),
                   rebound_120_to_240=difference(lateral[240], lateral[120]))
        rows.append(row)
    for h in mec.LAGS:
        i = w.start
        delta = [increment(z.phase, basis, w, i, i+h//10) for z, basis in zip((a, b), bases)]
        for state, sel in w.states.items():
            idx, u = frames[state]
            cov = mec.moments(*(mec.project(d[sel], u) for d in delta))[0]
            rows.append(dict(measure="increment", state=state, lag_ms=h, n_windows=len(idx),
                             cov_parallel_cm2=cov[0], cov_perp_cm2=cov[1]))
    return rows


def trailing_motion(xy, grid):
    """Time t is the last sample. No future coordinate contributes to the frame."""
    disp = xy[grid + WIDTH-1].astype(float) - xy[grid]
    speed = sum(np.linalg.norm(xy[grid+j] - xy[grid+j-1], axis=1)
                for j in range(1, WIDTH)) * FS/(WIDTH-1)
    angle = np.arctan2(disp[:, 1], disp[:, 0])
    angle[np.linalg.norm(disp, axis=1) < 1e-10] = np.nan
    return angle, speed


def correlation(x, y):
    if len(x) < 2:
        return None
    x, y = x-x.mean(), y-y.mean()
    return ratio(x @ y, np.linalg.norm(x)*np.linalg.norm(y))


def circular_heading(az, grid):
    """Trailing circular mean, missing if any constituent frame is missing."""
    z = mec.window_mean(np.exp(1j*az), grid)
    return np.where(np.abs(z) > 1e-8, np.angle(z), np.nan)


def azimuth_frame(train, held, train_az, held_az, w):
    """Fit units, reflection and constant camera rotation on training runs alone."""
    if train_az is None:
        return None, dict(status="no usable azimuth array")
    grid = np.concatenate([np.arange(b.start, b.stop-WIDTH+1) for b in train.blocks])
    angle, speed = trailing_motion(train.xy, grid)
    use = (speed >= .15) & np.isfinite(angle)
    finite = np.isfinite(train_az)
    info = dict(train_finite_fraction=finite.mean(),
                held_finite_fraction=np.isfinite(held_az).mean())
    if not finite.any():
        return None, dict(status="no finite training azimuth", **info)
    # Range alone confuses an unwrapped radian stream with degrees.
    info["train_abs_p99"] = np.percentile(np.abs(train_az[finite]), 99)
    use &= np.isfinite(mec.window_mean(train_az, grid))
    info["train_running_windows"] = int(use.sum())
    if use.sum() < 20:
        return None, dict(status="too few valid training windows", **info)
    x = angle[use]
    candidates = []
    for scale in (1., np.pi/180):
        y = circular_heading(train_az*scale, grid[use])
        good = np.isfinite(y)
        for sign in (1, -1):
            z = np.exp(1j*(x[good] - sign*y[good])).sum()/len(x)
            candidates.append((abs(z), scale, sign, np.angle(z), y, good))
    score, scale, sign, offset, y, good = max(candidates, key=lambda item: item[0])
    x, y = x[good], y[good]
    info.update(units="radians" if scale == 1 else "degrees",
                sign=sign, rotation_rad=offset, train_alignment=score,
                train_raw_cos_vx=correlation(np.cos(y), np.cos(x)),
                train_raw_sin_vy=correlation(np.sin(y), np.sin(x)))
    angle, speed = trailing_motion(held.xy, w.grid)
    raw = circular_heading(held_az*scale, w.grid)
    aligned = wrap(sign*raw + offset)
    use = (speed >= .15) & np.isfinite(angle) & np.isfinite(raw)
    info.update(held_running_windows=int(use.sum()),
                held_raw_cos_vx=correlation(np.cos(raw[use]), np.cos(angle[use])),
                held_raw_sin_vy=correlation(np.sin(raw[use]), np.sin(angle[use])),
                held_aligned_cos_vx=correlation(np.cos(aligned[use]), np.cos(angle[use])),
                held_alignment=np.cos(aligned[use]-angle[use]).mean() if use.any() else None)
    if info["train_alignment"] < .25 or use.sum() < 2:
        return None, dict(status="unreliable training alignment or missing held azimuth", **info)
    status = "weak held alignment" if info["held_alignment"] < .25 else "ok"
    return aligned, dict(status=status, **info)


@dataclass
class TurnFrame:
    angle: np.ndarray
    speed: np.ndarray
    blocks: list
    shifts: np.ndarray

    @classmethod
    def after_decode(cls, angle, speed, grid, seed, permutations):
        # Spike edges are 5 ms beyond the final frame center. Use the next
        # physical timestamp as t, never a timestamp in the following block.
        valid = np.r_[np.diff(grid) == 1, False]
        current = np.where(valid, np.roll(angle, -1), np.nan)
        return cls.build(current, np.roll(speed, -1), grid, seed, permutations)

    @classmethod
    def build(cls, angle, speed, grid, seed, permutations):
        """Cut at every tracking or azimuth gap. Draw in physical 10 ms time."""
        blocks = []
        for segment in np.split(np.arange(len(grid)), 1 + np.flatnonzero(np.diff(grid) != 1)):
            for run in runs(np.isfinite(angle[segment])):
                if run.stop - run.start > 2*min(TURN_MS)//10:
                    blocks.append(slice(segment[0]+run.start, segment[0]+run.stop))
        rng = np.random.default_rng([seed, 91])
        shifts = np.empty((permutations, len(blocks)), int)
        for k, block in enumerate(blocks):
            length = block.stop - block.start
            guard = min(FS, length//4)
            shifts[:, k] = rng.integers(guard, length-guard+1, size=permutations)
        return cls(angle, speed, blocks, shifts)

    def targets(self, tau_ms):
        h = tau_ms//10
        valid = np.zeros(len(self.angle), bool)
        for block in self.blocks:
            if block.stop-block.start > 2*h:
                valid[block.start+h:block.stop-h] = True
        i = np.flatnonzero(valid & (self.speed >= .15))
        a = self.angle
        # Wrapped differences are invariant to adding 2*pi at either side of a seam.
        future = wrap(a[i+h]-a[i])
        past = wrap(a[i]-a[i-h])
        omega = FS*wrap(a[i]-a[i-1])
        return i, future, past, omega


def turn_design(future, past, omega):
    v = np.column_stack((future, past, omega)).astype(float)
    v -= v.mean(0)
    norms = np.linalg.norm(v, axis=0)
    v /= np.where(norms > 1e-12, norms, 1.)
    return np.column_stack((np.ones(len(v)), v))


def shifted_moments(x, designs, blocks, shifts):
    """Refit all lags and speed masks with one gather per permutation.

    For each predictor we need only sum, inner products with the three
    standardized variables and sum of squares. Evaluate these jointly by
    matrix multiplication. Only the design is sparse in time. Circular shifts
    address the original, uncompressed timeline inside each finite run.
    """
    use = np.zeros(len(x), bool)
    for idx, _ in designs:
        use[idx] = True
    frames = np.flatnonzero(use)
    rank = np.cumsum(use)-1
    weights = np.zeros((len(frames), 4*len(designs)))
    for i, (idx, design) in enumerate(designs):
        weights[rank[idx], 4*i:4*i+4] = design
    masks = np.ascontiguousarray(weights[:, ::4])
    starts = np.array([b.start for b in blocks])
    stops = np.array([b.stop for b in blocks])
    groups = np.searchsorted(starts, frames, side="right")-1
    if (groups < 0).any() or (frames >= stops[groups]).any():
        raise ValueError("An origin falls outside its trajectory block")
    offsets = np.vstack((np.zeros(len(blocks), int), shifts))
    shape = (len(offsets), x.shape[1], len(designs))
    stats = np.zeros((*shape, 5))
    step = max(1, min(1024, 400000//(shape[0]*shape[1])))
    for i in range(0, len(frames), step):
        sel = slice(i, i+step)
        j = groups[sel]
        shifted = frames[sel] + offsets[:, j]
        shifted -= (stops[j]-starts[j]) * (shifted >= stops[j])
        z = np.take(x, shifted, axis=0)
        z = np.ascontiguousarray(z.transpose(0, 2, 1)).reshape(-1, shifted.shape[1])
        stats[:, :, :, :4] += (z @ weights[sel]).reshape(*shape, 4)
        stats[:, :, :, 4] += ((z*z) @ masks[sel]).reshape(shape)
    return np.moveaxis(stats, 2, 0)


def turn_fit(x, future, past, omega, idx=None, blocks=None, shifts=None, stats=None):
    """Pearson and two-sided shift tests. Both sides of partial r are residualized."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(future)
    if idx is None:
        idx = np.arange(n)
        blocks = [slice(0, n)]
    design = turn_design(future, past, omega)
    selected = x[idx]
    if stats is None:
        if shifts is not None:
            stats = shifted_moments(x, [(idx, design)], blocks, shifts)[0]
        else:
            sums = selected.T @ design
            ss = np.einsum("ij,ij->j", selected, selected)
            stats = np.column_stack((sums, ss))[None]
    v = design[:, 1:]
    gram = v.T @ v
    inv = np.linalg.pinv(gram[1:, 1:], rcond=1e-10)
    beta = inv @ gram[1:, 0]
    dy = v[:, 0] - v[:, 1:] @ beta
    sums, xf, xp, xo, ss = np.moveaxis(stats, 2, 0)
    xx = np.maximum(0, ss-sums**2/n)
    nuisance = np.stack((xp, xo), axis=-1)
    residual = xx - (nuisance @ inv * nuisance).sum(-1)
    residual[residual <= 1e-10*xx] = 0.

    def divide(a, b):
        return np.divide(a, b, where=b > 1e-10, out=np.full_like(a, np.nan))

    raw = divide(xf, np.sqrt(xx*gram[0, 0]))
    lagged = divide(xp, np.sqrt(xx*gram[1, 1]))
    partial = divide(xf - nuisance @ beta, np.sqrt(residual)*np.linalg.norm(dy))
    asym = raw-lagged

    def value(v):
        return float(v) if np.isfinite(v) else None

    def pvalue(v):
        if len(v) < 2 or not np.isfinite(v).all():
            return None
        return float((1 + np.count_nonzero(np.abs(v[1:]) >= abs(v[0]))) / len(v))

    rows = []
    for k, z in enumerate(selected.T):
        rows.append(dict(n_windows=n, raw_r=value(raw[0, k]), past_r=value(lagged[0, k]),
                         partial_r=value(partial[0, k]), lead_minus_lag=value(asym[0, k]),
                         raw_shift_p=pvalue(raw[:, k]),
                         partial_shift_p=pvalue(partial[:, k]), asym_shift_p=pvalue(asym[:, k]),
                         mean_abs_cm=np.abs(z).mean(),
                         sign_lock=np.mean(np.sign(z)*np.sign(future))))
    return rows


def turn_rows(frame, errors, top_cut):
    """All controls use identical origin indices, covariates and shift realizations."""
    u = np.column_stack((np.cos(frame.angle), np.sin(frame.angle)))
    lateral = np.column_stack([mec.project(e, u)[:, 1] for e in errors])
    origins = {}
    for tau in TURN_MS:
        idx, future, past, omega = frame.targets(tau)
        speeds = frame.speed[idx]
        for state, cutoff in (("running", .15), ("high", .25), ("running_high", top_cut)):
            fast = speeds >= cutoff
            if fast.sum() >= 5:
                origins[tau, state] = idx[fast], future[fast], past[fast], omega[fast]
    if not origins:
        return []
    designs = [(i, turn_design(y, p, o)) for i, y, p, o in origins.values()]
    moments = shifted_moments(lateral, designs, frame.blocks, frame.shifts)
    rows = []
    for ((tau, state), (idx, future, past, omega)), stats in zip(origins.items(), moments):
        for stratum, mask in (("all", slice(None)), ("straight", np.abs(future) < np.pi/18),
                              ("turn", np.abs(future) >= np.pi/9)):
            if len(idx[mask]) < 5:
                continue
            results = turn_fit(lateral, future[mask], past[mask], omega[mask], idx[mask],
                               stats=stats if stratum == "all" else None)
            for ref, null in zip(("path", "theta"), results[1:]):
                for key in ("raw_r", "partial_r", "lead_minus_lag"):
                    results[0][key+"_"+ref+"_excess"] = difference(results[0][key], null[key])
            for control, row in zip(CONTROLS, results):
                rows.append(dict(tau_ms=tau, state=state, stratum=stratum, control=control, **row))
    return rows


def cross_pair(samples, bases, phase, w, split_source):
    curves = {name: cross_curves(*pair, bases, phase, w, split_source)
              for name, pair in samples.items()}
    rows = [dict(control=name, **r) for name, group in curves.items() for r in group]
    for obs, null in zip(curves["observed"], curves["theta_replay"]):
        keys = {"measure", "state", "lag_ms", "phase_bin"}
        if any(obs.get(k) != null.get(k) for k in keys):
            raise ValueError("Control origin mismatch")
        rows.append(dict(control="theta_excess", **{
            k: v if k in keys or k.startswith("n_") else difference(v, null[k])
            for k, v in obs.items()}))
    return rows


def phase_references(trains, held, halves):
    """Return phase proxies by donor, and target-to-donor replay assignments."""
    if len(trains) == 3:
        proxies = {name: theta_proxy(trains[name], held[name], slice(None)) for name in trains}
        refs = {target: {name: [(slice(None), source)] for name, source in proxies.items()
                         if name != target} for target in trains}
    else:
        first = next(iter(trains))
        a, b = halves[first]
        source = theta_proxy(trains[first], held[first], a)
        other = theta_proxy(trains[first], held[first], b)
        donor = first + "_half1"
        proxies = {donor: source}
        refs = {name: {donor: [(slice(None), source)]} for name in trains}
        refs[first] = {donor: [(a, other), (b, source)]}
    return proxies, refs


def read_recording(archive, recording, member, txt, names):
    gardner, lag, theta = mec.wave3()
    trains, held = {}, {}
    with zipfile.ZipFile(archive) as zf:
        sessions = gardner.parse_sessions_txt(zf.read(txt).decode())
        intervals = next(e["intervals"] for e in sessions if e["name"] == mec.FIELD)
        with np.load(io.BytesIO(zf.read(member)), allow_pickle=True) as z:
            t, xy = z["t"], np.column_stack((z["x"], z["y"]))
            first, second = theta.split_field(lag.segments(t, xy, intervals))
            if not first or not second:
                raise ValueError(f"No complete train/test split in {recording}")
            az_train = az_test = None
            if "azimuth" in z:
                try:
                    az = np.asarray(z["azimuth"], float).ravel()
                    if len(az) == len(t):
                        az[~np.isfinite(az)] = np.nan
                        az_train, az_test = az[np.concatenate(first)], az[np.concatenate(second)]
                except (ValueError, TypeError):
                    pass
            seen = defaultdict(list)
            for name in names:
                cells = z[name].item()
                spikes = [np.asarray(cells[i]).ravel() for i in sorted(cells)]
                # Local dictionary keys may repeat between modules. Check actual trains.
                for s in spikes:
                    if len(s) > 1:
                        group = seen[len(s), s[0], s[-1]]
                        if any(np.array_equal(s, x) for donor, x in group if donor != name):
                            raise ValueError(f"Duplicate cross-module spike train in {recording}")
                        group.append((name, s))
                trains[name] = theta.Frames.load(first, t, xy, spikes)
                held[name] = theta.Frames.load(second, t, xy, spikes)
    return trains, held, az_train, az_test


def analyze_recording(archive, record, names, seed, permutations, threads):
    start = time.monotonic()
    recording = record[0]
    trains, held, train_az, test_az = read_recording(archive, *record, names)
    tr, te = trains[names[0]], held[names[0]]
    bins = {k: train_bins(v) for k, v in trains.items()}
    cuts = np.quantile(bins[names[0]][1], [1/3, 2/3])
    w = mec.Windows.build(te.xy, te.speed, te.blocks, cuts, seed)
    w.states = {k: v for k, v in w.states.items() if k in STATES}
    halves = {name: split_halves(bins[name][2], seed+i) for i, name in enumerate(names)}
    proxies, refs = phase_references(trains, held, halves)
    movement, speed = trailing_motion(te.xy, w.grid)
    head, diagnostic = azimuth_frame(tr, te, train_az, test_az, w)
    print(recording, "azimuth", diagnostic["status"], "cos-vx",
          diagnostic.get("held_raw_cos_vx"), flush=True)
    frames = {"movement": TurnFrame.after_decode(movement, speed, w.grid, seed, permutations)}
    if head is not None:
        frames["azimuth"] = TurnFrame.after_decode(head, speed, w.grid, seed, permutations)
    jobs = [(trains[k], held[k], bins[k], cuts, w, halves[k], refs[k], seed+i)
            for i, k in enumerate(names)]
    info = dict(recording=recording, azimuth=diagnostic, seed=seed,
                train_speed_cuts_cm_s=(100*cuts).tolist(), held_blocks=len(te.blocks),
                held_frames=len(te.xy), n_origins={k: len(v) for k, v in w.states.items()},
                theta_proxy_hz={k: v[2] for k, v in proxies.items()})
    cross, turns = [], []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        modules = dict(zip(names, pool.map(module_readouts, jobs)))
        info["through_decode_s"] = round(time.monotonic()-start, 3)
        del jobs, trains, held, bins
        info["modules"] = {k: v[2] for k, v in modules.items()}
        pending = []
        for group in [*combinations(names, 2), *combinations(names, 1)]:
            donor = next(k for k in proxies if k not in group)
            pair = len(group) == 2
            identity = dict(recording=recording, rat=recording.split("_")[1],
                            unit="+".join(group), theta_source=donor,
                            kind="consensus" if pair else "single")
            samples = {control: [modules[name][1][donor if control == "theta_replay" else control]
                                 for name in group] for control in CONTROLS}
            if pair:
                bases = [modules[k][0] for k in group]
                task = pool.submit(cross_pair, samples, bases, proxies[donor][1], w, len(names) == 2)
                pending.append((task, cross, dict(identity, kind="pair")))
            errors = [(.5*(zs[0].error + zs[1].error) if pair else zs[0].error)
                      for zs in samples.values()]
            for frame, values in frames.items():
                future = pool.submit(turn_rows, values, errors, cuts[1])
                pending.append((future, turns, dict(frame=frame, **identity)))
        for task, rows, label in pending:
            rows.extend(dict(**label, **r) for r in task.result())
    info["elapsed_s"] = round(time.monotonic()-start, 3)
    print(recording, "decoded in", info["through_decode_s"], "s, done in",
          info["elapsed_s"], "s", flush=True)
    return info, cross, turns


def pooled(rows, keys):
    """One estimate per unit, then equal units within rat, then equal rats."""
    skip = {"unit", "rat", "recording", "theta_source", "level", "n_units",
            "raw_shift_p", "partial_shift_p", "asym_shift_p"}
    result = [dict(level="unit", **r) for r in rows]
    for level, fields in (("rat", ("rat", *keys)), ("equal_rat", keys)):
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r.get(k) for k in fields)].append(r)
        rows = []
        for key, group in groups.items():
            out = {k: v for k, v in zip(fields, key) if v is not None}
            for k in sorted(set(group[0]) - skip - set(fields)):
                out[k] = mean(r[k] for r in group)
            if level == "rat":
                out.update(n_units=len(group))
            else:
                out.update(n_units=sum(r["n_units"] for r in group), n_rats=len(group))
            rows.append(dict(level=level, **out))
        result.extend(rows)
    return result


METHODS = dict(
    training="Exp 10 chronological first half of valid open_field_1, 40 ms bins. "
             "One fitted hexagonal lattice and 24x24 periodic rate map per real module. "
             "Separate full and rate-balanced split-half circular offsets and cm biases. "
             "Uniform-prior posterior first moments. Held windows advance every 10 ms.",
    controls="Exp 9 independent 10 ms Poisson path and phase-modulated replays, summed "
             "into overlapping 40 ms windows. theta_excess is observed minus theta_replay "
             "within pair for each metric, including differences of r and normalized r.",
    disjoint="Use full modules for errors, increments and ceiling numerator. With three "
             "modules use the remaining module for phase and theta replay (first other for "
             "a single readout). Otherwise the first module donates half 1. Phase bins and "
             "profile r use only its half 2 vs the second full module. In the full replay "
             "the donor cells themselves are simulated from half 2 phase. Split ceilings "
             "use half 1 vs half 2. r_norm = r_AB / sqrt(r_AA*r_BB) within pair, undefined "
             "for either nonpositive reliability, unclipped, without Spearman-Brown correction.",
    locking="Exp 10 states and common 280 ms support. Local left at each endpoint, "
            "one random heading per immobile origin pair. Phase-bin b/c are first/second "
            "readouts. Increment covariances use each own wrapped lattice and one origin "
            "heading. Cycle r_ab is earlier A vs later B, r averages both directions. "
            "PLV and mean phase cosine/sine use A minus B in 8.16 (parallel) and 4.08 "
            "(perp) Hz bands +/-0.8 Hz, blockwise third-order zero-phase Butterworth and "
            "Hilbert, omit 1 s edges. Phase difference is the angle of the mean unit "
            "phasor, omitted for excess. Immobile PLV uses random projections per time. "
            "Shared behavior and common theta can induce correlation.",
    turns="t is the first tracking sample 5 ms after a trailing 40 ms spike window ends. "
          "Heading uses four tracking samples ending at t and is first-to-last "
          "displacement or circular mean azimuth. No centered smoothing for prediction. "
          "Origin speed averages within-window backward distances. Running >=15, high >=25 "
          "cm/s, running_high also requires training top tercile within running. Each "
          "frame defines both the lateral projection and target angle. Missing or undefined "
          "headings break support. Angles use signed wrapped endpoint changes. Omega uses "
          "a wrapped backward 10 ms difference. Positive means left. Linear partial Pearson "
          "controls for past change and omega on both sides. Lead minus lag = raw future r "
          "minus raw past r. Excess columns subtract the indicated matched replay. "
          "Sign lock = mean sign product. Straight <10 deg, turn >=20 deg. "
          "Outcome strata are descriptive. Omit groups smaller than five. The Exp 10 replay "
          "covariates include centered speed and filtered phase, so nulls are retrospective. "
          "Temporal association alone does not imply causality.",
    azimuth="Report raw cos vs vx/speed and sin vs vy/speed Pearson r. Choose units "
            "(radians or degrees), reflection and constant offset "
            "maximizing circular alignment on training runs. Omit head frame on insufficient "
            "coverage or training alignment <0.25. Flag weak held alignment. Never impute gaps.",
    inference="Two-sided plus-one Monte Carlo p for raw r, partial r and lead minus lag, refitting "
              "after circularly shifting predictors within each uninterrupted time block "
              "by at least min(1 s, quarter-block), shared shifts across controls. Only all "
              "turn magnitudes, unit level. Uncorrected for multiple tests. Pooled estimates "
              "average defined module-days or pairs within rat, then rats equally. Pooled "
              "window counts are means. Pairs, windows and horizons are dependent.",
    can="32x32 E sheet, 5 ms E time constant, fast global divisive PV, 50 ms local inhibition. "
        "Velocity (0.95 m/s amplitude) and cue gain driven only at pacing frequency. "
        "Isotropic input jitter (1.2 m/s SD per axis every 5 ms). Same seed, trajectory and "
        "noise across ablation and pacing. Known 60 cm triangular lattice, training-only "
        "periodic maps, calibration and replay. One balanced A/B/C split, A supplies theta. "
        "Exact Exp 10 curves. Fan ratio compares shared lateral covariance at the forward "
        "maximum vs minimum. Lateral frequency maximizes real B/C cross-power over 1.5-12 Hz "
        "on the entire continuous held trace. Peak fraction integrates +/-0.3 Hz relative to "
        "geometric mean total variance. Weak maxima are not evidence for entrainment. "
        "Also report fractions at half-drive and fixed 4 Hz and seed-wise absolute frequency "
        "errors averaged within pace. The two hypotheses coincide at 8 Hz. Illustrative "
        "rate model calibrated qualitatively at 8 Hz, no fit to individual rats."
)


def write_results(out, results, can, seed, permutations, seconds, workers, elapsed):
    cross = pooled([r for _, rows, _ in results for r in rows],
                   ("kind", "measure", "state", "control", "lag_ms", "phase_bin"))
    for r in cross:
        if r["measure"] == "phase":
            r["phase_center_rad"] = TAU*((r["phase_bin"]+.5)/mec.PHASE_BINS-.5)
        if r["measure"] == "locking" and r["control"] != "theta_excess":
            for axis in AXES:
                x, y = r["phase_cos_"+axis], r["phase_sin_"+axis]
                if x is not None and y is not None and np.hypot(x, y) > 1e-12:
                    r[f"phase_difference_{axis}_rad"] = np.arctan2(y, x)
    turns = pooled([r for _, _, rows in results for r in rows],
                   ("kind", "frame", "state", "control", "tau_ms", "stratum"))
    tables = {"exp14_cross_module_curves.csv": cross,
              "exp14_turn_prediction.csv": turns,
              "exp14_can_pacing_summary.csv": [r for trial in can for r in trial["summary"]]}
    out.mkdir(parents=True, exist_ok=True)
    report = dict(methods=METHODS, seed=seed, permutations=permutations, workers=workers,
                  elapsed_s=elapsed, epoch=mec.FIELD, window_ms=40, step_ms=10,
                  can_seconds=seconds, lags_ms=mec.LAGS,
                  cycle_ms=CYCLE_MS, turn_ms=TURN_MS, inventory=[r[0] for r in results],
                  cross_module=[r for r in cross if r["level"] == "equal_rat"
                                or r["measure"] == "locking" and r["level"] == "unit"],
                  turn_prediction=[r for r in turns if r["level"] == "equal_rat"],
                  can=can, pacing_comparison=pacing_comparison(can),
                  csv_rows={name: len(rows) for name, rows in tables.items()})
    payload = json.dumps(report, allow_nan=False, default=np.generic.item, separators=(",", ":"))
    if len(payload)+1 >= 3_000_000:
        raise ValueError("Summary exceeds the 3 MB limit")
    for name, rows in tables.items():
        path = out / name
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    path = out / "exp14_mec_multimodule_results.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload + "\n")
    tmp.replace(path)


def run(archive, out, seed, permutations, seconds, workers):
    gardner, _, theta = mec.wave3()
    start = time.monotonic()
    names = defaultdict(list)
    for _, recording, _, _, name, _, _ in theta.jobs(archive, seed, 1):
        names[recording].append(name)
    # One archive read per recording. Intra-recording threads share large decoded
    # arrays. Budget extra threads for the longest recording, rat r day 1.
    limits = [1, 1, 1, 1]
    for i in range(max(0, workers-10)):
        limits[(1, 0, 1, 2, 1, 1)[i % 6]] += 1
    with ProcessPoolExecutor(max_workers=min(workers, 10)) as pool:
        recordings = [pool.submit(analyze_recording, archive, record, names[record[0]],
                                  seed+100*i+1, permutations, limits[i])
                      for i, record in enumerate(gardner.RECORDINGS)]
        simulations = [pool.submit(can_trial, hz, g, seconds, seed+i)
                       for i in range(REPLICATES) for hz in PACING for g in (0., ADAPT)]
        results = [f.result() for f in recordings]
        can = [f.result() for f in simulations]
    elapsed = round(time.monotonic()-start, 3)
    write_results(out, results, can, seed, permutations, seconds, workers, elapsed)
    print(f"Completed {sum(map(len, names.values()))} module-days and {len(can)} CAN trials "
          f"in {time.monotonic()-start:.2f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip-path", type=Path, default=mec.ROOT / "data/gardner_grid.zip")
    p.add_argument("--out-dir", type=Path, default=mec.ROOT / "results/exp14")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=202614)
    p.add_argument("--permutations", type=int, default=99)
    p.add_argument("--can-seconds", type=int, default=80)
    args = p.parse_args()
    if args.seed < 0 or min(args.workers, args.permutations) < 1 or args.can_seconds < 8:
        p.error("Use a nonnegative seed, positive workers/permutations and >=8 CAN seconds")
    if not args.zip_path.is_file():
        p.error("Missing Gardner archive. Supply --zip-path")
    run(args.zip_path, args.out_dir, args.seed, args.permutations, args.can_seconds, args.workers)


if __name__ == "__main__":
    main()
