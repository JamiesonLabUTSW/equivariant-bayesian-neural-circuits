#!/usr/bin/env python3
"""Exp 17. Gardner theta pacing, grid scale, wall deflection and a spiking torus.

Stage with Exp 2A, 5, 9, 10 and 14. Only use a trusted archive (pickled spike
dictionaries). The CPU-only spiking experiment also runs with --can-only.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path

# Exp 14 sets one BLAS thread per worker before importing NumPy.
import exp14_mec_multimodule_and_can as e14
from exp10_mec_heading_sweeps import FS, TAU, WIDTH, mean, project, ratio, wrap
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, csd, find_peaks, sosfiltfilt

mec = e14.mec
AXES = ("par", "perp")
CONTROLS = ("observed", "theta_replay")
LEVELS = ("low", "mid", "high")
LAGS = (-400, -300, -200, -150, -100, -60, 0, 60, 100, 150, 200, 300, 400)
FAST = .25
SMOOTH_S = .40
MIN_BOUT = FS
FREQ = np.fft.rfftfreq(1000, 1/FS)


def blocks_of(grid):
    edges = np.r_[0, np.flatnonzero(np.diff(grid) != 1)+1, len(grid)]
    return [slice(i, j) for i, j in zip(edges, edges[1:]) if i < j]


def instantaneous_hz(phase, blocks, smooth_s=SMOOTH_S):
    """Derivative in cycles/s. Unwrap and smooth separately on each tracking run."""
    hz = np.full(len(phase), np.nan)
    for b in blocks:
        if b.stop-b.start < 2:
            continue
        f = np.gradient(np.unwrap(phase[b])) * (FS/TAU)
        hz[b] = gaussian_filter1d(f, smooth_s*FS, mode="nearest") if smooth_s else f
    return hz


def stratify(grid, speed, hz, minimum=MIN_BOUT):
    """Define cuts before rejecting short runs. Never join across gaps or levels."""
    blocks = blocks_of(grid)
    v = np.full(len(grid), np.nan)
    for b in blocks:
        v[b] = gaussian_filter1d(speed[b], SMOOTH_S*FS, mode="nearest")
        v[b.start:b.start+min(FS, b.stop-b.start)] = np.nan
        v[max(b.start, b.stop-FS):b.stop] = np.nan
    fast = (v >= FAST) & np.isfinite(hz)
    for name, values in (("theta", hz), ("speed", v*100)):
        cuts = np.quantile(values[fast], [1/3, 2/3]) if fast.any() else (None, None)
        levels = np.ones(len(v), int)
        if fast.any():
            levels[values < cuts[0]] = 0
            levels[values > cuts[1]] = 2
        for k, label in enumerate(LEVELS):
            mask = fast & (levels == k)
            bouts = [b for b in e14.runs(mask) if b.stop-b.start >= minimum]
            yield dict(stratifier=name, tertile=label+"_"+name, lower_cut=cuts[0],
                       upper_cut=cuts[1], eligible_frames=int(mask.sum())), bouts


def band_peak(power, low, high):
    ids = np.flatnonzero((FREQ >= low) & (FREQ <= high))
    i = ids[np.argmax(power[ids])]
    return float(FREQ[i]) if power[i] > 1e-12 else None


def band_power(power, center, width=.5):
    if center is None:
        return None
    # Fractional bin overlap keeps the bandwidth identical for non-grid centers.
    df = FREQ[1]
    weight = np.clip(width + df/2 - np.abs(FREQ-center), 0., df)
    return float(power @ weight)


def bout_spectra(x, y, bouts):
    """Welch on uninterrupted bouts, duration weighted. Return signed shared PSD,
    PSD of the mean readout, and geometric mean within-bout variance.
    """
    shared = np.zeros_like(FREQ)
    average = np.zeros_like(FREQ)
    var = np.zeros(2)
    total = 0
    for b in bouts:
        n = b.stop-b.start
        args = dict(fs=FS, nperseg=min(800, n), nfft=1000)
        a, c = x[b], y[b]
        shared += n * csd(a, c, **args)[1].real
        z = .5*(a+c)
        average += n * csd(z, z, **args)[1].real
        var += n * np.array([a.var(), c.var()])
        total += n
    return shared/total, average/total, np.sqrt(var.prod())/total


def spectrum_metrics(power, variance, theta_hz, search=(2., 6.)):
    peak = band_peak(power, *search)
    result = dict(f_perp_hz=peak, f_perp_over_theta=ratio(peak, theta_hz),
                  wide_peak_hz=band_peak(power, 1.5, 12.), variance_scale_cm2=variance)
    for name, center in (("peak", peak), ("half", theta_hz/2), ("fixed4", 4.)):
        area = band_power(power, center)
        result[name+"_power_cm2"] = area
        result[name+"_fraction"] = ratio(area, variance)
    return result


def indices(bouts, trim=0):
    return np.concatenate([np.arange(b.start, b.stop-trim) for b in bouts])


def acf_period(x, bouts):
    """First-cycle positive local maximum in 170-400 ms, common lag support."""
    i = indices(bouts, 41)
    lags = np.arange(16, 42)
    r = np.array([e14.correlation(x[i], x[i+h]) for h in lags], float)
    peaks = find_peaks(r, height=0.)[0]
    return int(10*lags[peaks[r[peaks].argmax()]]) if len(peaks) else None


def bout_metrics(decoded, basis, phase_bins, w, bouts, theta_hz):
    i = indices(bouts)
    origin = indices(bouts, 24)
    (pb, eb), (pc, ec) = decoded
    b, c = (project(e, w.heading) for e in (eb, ec))
    y, z = b[:, 1], c[:, 1]
    psd, avg, variance = bout_spectra(y, z, bouts)
    row = spectrum_metrics(psd, variance, theta_hz)
    row["consensus_peak_hz"] = band_peak(avg, 2., 6.)
    row["acf_period_ms"] = acf_period(.5*(y+z), bouts)
    row["acf_hz"] = ratio(1000., row["acf_period_ms"])
    row["peak_at_boundary"] = row["f_perp_hz"] in (2., 6.)
    forward = .5*(b[i, 0]+c[i, 0])
    bins = phase_bins[i]
    if len(np.unique(bins)) == mec.PHASE_BINS:
        row["forward_pp_cm"] = np.ptp(np.bincount(bins, forward)/np.bincount(bins))
    else:
        row["forward_pp_cm"] = None
    for h in (12, 24):
        j = origin+h
        row[f"r_perp_{10*h}"] = mean((e14.correlation(y[origin], z[j]),
                                      e14.correlation(z[origin], y[j])))
    row["rebound_r"] = e14.difference(row["r_perp_240"], row["r_perp_120"])
    deltas = [project(e14.increment(p, basis, w, origin, origin+12), w.heading[origin])
              for p in (pb, pc)]
    row["par_120_cm2"], row["perp_120_cm2"] = mec.moments(*deltas)[0]
    return row, psd


def pacing_rows(w, te, phase, basis, samples):
    hz = mec.window_mean(instantaneous_hz(phase, te.blocks), w.grid)
    phase_bins = mec.phase_bins(phase, w.grid)
    rows = []
    for label, bouts in stratify(w.grid, w.speed, hz):
        n = sum(b.stop-b.start for b in bouts)
        label.update(bouts=len(bouts), frames=n, n_origins=n-24*len(bouts))
        if not n:
            rows.extend(dict(**label, control=c, f_theta_hz=None, f_perp_hz=None)
                        for c in CONTROLS)
            continue
        idx = indices(bouts)
        f = hz[idx].mean()
        label.update(f_theta_hz=f, speed_cm_s=100*w.speed[idx].mean(),
                     longest_bout_s=max(b.stop-b.start for b in bouts)/FS)
        (obs, power), (replay, null) = [bout_metrics(samples[c], basis, phase_bins, w, bouts, f)
                                        for c in CONTROLS]
        obs["excess_peak_hz"] = band_peak(power-null, 2., 6.)
        for key in ("par_120_cm2", "perp_120_cm2", "half_power_cm2", "half_fraction",
                    "fixed4_power_cm2", "peak_fraction", "forward_pp_cm", "rebound_r"):
            obs["excess_"+key] = e14.difference(obs[key], replay[key])
        obs["excess_perp_over_par_120"] = ratio(obs["excess_perp_120_cm2"],
                                                obs["excess_par_120_cm2"])
        for control, row in zip(CONTROLS, (obs, replay)):
            rows.append(dict(**label, control=control, **row))
    return rows


# B. Compare physical RMS and slopes before and after the module-specific change
# of units. Replay subtraction acts on second moments, never on SDs or ratios.
def grid_scale_cm(basis_m, spacing_m):
    basis = 100*np.asarray(basis_m)
    lengths = np.linalg.norm(basis, axis=0)
    if (spacing_m <= 0 or not np.allclose(lengths, 100*spacing_m)
            or not np.isclose(basis[:, 0] @ basis[:, 1], .5*lengths.prod())):
        raise ValueError("Inconsistent hexagonal lattice calibration")
    return float(lengths.mean())


def paired_moments(small, large):
    x = small-small.mean()
    y = large-large.mean()
    return np.array([x @ x, y @ y, x @ y])/len(x)


def scale_metrics(moments, small_cm, large_cm):
    if not 0 < small_cm <= large_cm:
        raise ValueError("Order the pair by positive grid spacing")
    sr = large_cm/small_cm
    va, vb, cov = moments
    a = np.sqrt(va) if va > 0 else None
    b = np.sqrt(vb) if vb > 0 else None
    result = dict(lambda_small_cm=small_cm, lambda_large_cm=large_cm, lambda_ratio=sr,
                  distinct_scales=bool(sr > 1+1e-8), expected_metric_rad=1/sr,
                  expected_phase_cm=sr, var_small_cm2=va, var_large_cm2=vb, cov_cm2=cov)
    for units, sx, sy in (("cm", 1., 1.), ("rad", TAU/small_cm, TAU/large_cm)):
        x = a*sx if a is not None else None
        y = b*sy if b is not None else None
        result.update({f"amp_small_{units}": x, f"amp_large_{units}": y,
                       f"ratio_{units}": ratio(y, x),
                       f"beta_{units}": ratio(cov*sx*sy, va*sx*sx) if va > 0 else None})
    cm = result["ratio_cm"]
    result["scale_exponent"] = (np.log(cm)/np.log(sr)
                                if cm and result["distinct_scales"] else None)
    result["cm_minus_metric"] = e14.difference(cm, 1.)
    result["cm_minus_phase"] = e14.difference(cm, sr)
    return result


def scale_rows(samples, scales, w):
    """Identical speed masks across modules. Filter in real time before selecting."""
    fast = w.speed >= FAST
    supported = np.zeros_like(fast)
    blocks = [b for b in blocks_of(w.grid) if b.stop-b.start > 2*FS]
    for b in blocks:
        supported[b.start+FS:b.stop-FS] = True
    rows = []
    for k, (axis, band) in enumerate(zip(AXES, ((6, 10), (3, 5)))):
        sos = butter(3, band, fs=FS, btype="bandpass", output="sos")
        traces = np.column_stack([project(err, w.heading)[:, k]
                                  for control in CONTROLS for err in samples[control]])
        for measure, use in (("broadband", fast), ("sweep_band", fast & supported)):
            if measure == "sweep_band":
                for b in blocks:
                    traces[b] = sosfiltfilt(sos, traces[b], axis=0)
            if use.sum() < 2:
                continue
            obs, null = [paired_moments(*pair) for pair in np.split(traces[use].T, 2)]
            for control, moments in zip((*CONTROLS, "theta_excess"), (obs, null, obs-null)):
                rows.append(dict(axis=axis, measure=measure, control=control,
                                 frames=int(use.sum()), **scale_metrics(moments, *scales)))
    return rows


# C. Exp 14 trailing movement frame, with t immediately after the decode.
def arena_box(xy_m):
    lo, hi = np.quantile(100*np.asarray(xy_m, float), [.001, .999], axis=0)
    if not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Degenerate open-field trajectory")
    return np.stack([lo, hi])


def wall_geometry(position_cm, heading, box):
    """Outward normal points toward the wall. Left is (-uy, ux)."""
    distances = np.column_stack((position_cm-box[0], box[1]-position_cm))
    normal = np.array([[-1., 0.], [0., -1.], [1., 0.], [0., 1.]])
    outward = normal[distances.argmin(1)]
    gap = distances.min(1)
    dot, left = project(outward, heading).T
    ambiguous = (np.isclose(distances, gap[:, None]).sum(1) > 1) | (abs(left) < 1e-10)
    side = np.where(ambiguous, 0., np.sign(left))
    return np.maximum(gap, 0.), side, np.abs(dot) <= .5


def shift_stats(distribution):
    observed, null = distribution[0], distribution[1:]
    p = (1+np.count_nonzero(abs(null) >= abs(observed)))/len(distribution)
    return dict(away_cm=observed, shift_mean_cm=null.mean(), away_shift_p=p,
                shift_lo_cm=np.quantile(null, .025), shift_hi_cm=np.quantile(null, .975))


def wall_shift_rows(frame, lateral, distance, side, parallel):
    """Shift lateral traces, never the geometry or a concatenation of fast samples."""
    supported = np.zeros(len(distance), bool)
    for b in frame.blocks:
        supported[b] = True
    valid = supported & (frame.speed >= FAST) & (abs(side) == 1)
    near, center = valid & parallel & (distance < 25), valid & (distance >= 35)
    designs, labels = [], []
    for name, mask in (("near_parallel", near), ("center_parallel", center & parallel),
                       ("center", center)):
        idx = np.flatnonzero(mask)
        if len(idx) < 5:
            continue
        # One row of weights per origin, first sum computes mean signed away.
        weights = np.zeros((len(idx), 4))
        weights[:, 0] = -side[idx]/len(idx)
        designs.append((idx, weights))
        labels.append(name)
    if not designs:
        return []
    estimates = e14.shifted_moments(lateral, designs, frame.blocks, frame.shifts)[..., 0]
    rows = []
    for k, control in enumerate(CONTROLS):
        tests = {name: (len(idx), estimates[j, :, k])
                 for j, (name, (idx, _)) in enumerate(zip(labels, designs))}
        for reference in ("center_parallel", "center"):
            if "near_parallel" in tests and reference in tests:
                n, a = tests["near_parallel"]
                m, b = tests[reference]
                tests["near_minus_"+reference] = (n+m, a-b)
        for region, (n, distribution) in tests.items():
            rows.append(dict(measure="wall", region=region, control=control, n_windows=n,
                             _distribution=distribution, **shift_stats(distribution)))
    return rows


def lag_profile(frame, lateral, distance):
    """Raw and partial omega correlations with common origins at every lag.

    Controls end one frame before the earlier endpoint. Regressing out omega(t)
    at zero lag, or a turn containing the past target, would bias the profile.
    """
    eligible = np.zeros(len(distance), bool)
    for b in frame.blocks:
        if b.stop-b.start > 101:
            eligible[b.start+61:b.stop-40] = True
    a = frame.angle

    def omega(i):
        return FS*wrap(a[i]-a[i-1])

    rows = []
    for region, mask in (("all", np.ones(len(a), bool)), ("near", distance < 25),
                         ("center", distance >= 35)):
        idx = np.flatnonzero(eligible & mask & (frame.speed >= FAST))
        if len(idx) >= 5:
            for tau in LAGS:
                j = idx+tau//10
                prev = np.minimum(idx, j)-1
                past = wrap(a[prev]-a[prev-20])
                results = e14.turn_fit(lateral, omega(j), past, omega(prev), idx)
                for c, r in zip(CONTROLS, results):
                    rows.append(dict(measure="omega", region=region, tau_ms=tau, control=c,
                                     n_windows=len(idx), raw_r=r["raw_r"], partial_r=r["partial_r"]))
        # The -0.055 reference uses a 200 ms integrated turn, not instantaneous omega.
        i, future, past, speed_turn = frame.targets(200)
        keep = mask[i] & (frame.speed[i] >= FAST)
        if keep.sum() >= 5:
            results = e14.turn_fit(lateral, future[keep], past[keep], speed_turn[keep],
                                   i[keep], frame.blocks, frame.shifts)
            for c, r in zip(CONTROLS, results):
                rows.append(dict(measure="turn", region=region, tau_ms=200, control=c, **r))
    return rows


def wall_rows(samples, frame, geometry):
    u = np.column_stack([np.cos(frame.angle), np.sin(frame.angle)])
    lateral = np.column_stack([project(np.mean(samples[c], axis=0), u)[:, 1]
                               for c in CONTROLS])
    return (wall_shift_rows(frame, lateral, *geometry)
            + lag_profile(frame, lateral, geometry[0]))


# D. Each E cell spikes. The global PV population uses Exp 15's facilitated
# recruitment and conductance filter. No sign-changing E weights or lateral cue.
SIDE = 20
DT_MS = .5
ADAPT = .010
SPEED = .25
WAVES = TAU*np.array([[1., 0.], [0., 1.], [1., 1.]]) @ np.linalg.inv(e14.CAN_BASIS)


def torus_modes():
    x, y = np.mgrid[:SIDE, :SIDE].reshape(2, -1)*TAU/SIDE
    z = np.array([x, y, x+y])
    return np.vstack([np.ones_like(x), np.cos(z), np.sin(z)])


def spike_moments(hz, g_adapt, seconds, seed, angle=0.):
    """Return DC and three complex spike harmonics per 10 ms, plus true path.

    K = 1 + 2/3 (cos x + cos y + cos(x+y)) >= 0 since 3 K is the
    squared magnitude of 1 + exp(ix) + exp(-iy). Rotate the moments to
    shift K in the heading direction. Only the cue gain and forward shift
    depend on theta. Adaptation is a local, spike-triggered K conductance.
    """
    if min(hz, seconds) <= 0 or g_adapt < 0:
        raise ValueError("Invalid pacing, duration or adaptation")
    rng = np.random.default_rng(seed)
    modes = torus_modes()
    cells = modes.shape[1]
    ticks = round(1000/(DT_MS*FS))
    frames = round(seconds*FS)
    t = np.arange(frames*ticks)*DT_MS/1000
    heading = np.array([np.cos(angle), np.sin(angle)])
    path = (SPEED*t[:, None])*heading
    phase = TAU*hz*t
    shift = (.03 + .16*np.cos(phase))[:, None] * (WAVES @ heading)/WAVES[0, 0]
    cs, ss = np.cos(shift), np.sin(shift)
    gain = .22*(1+.4*np.cos(phase+.8))
    place = path @ WAVES.T
    cue = np.column_stack([gain, (2/3)*gain[:, None]*np.cos(place),
                           (2/3)*gain[:, None]*np.sin(place)])
    # All E and K conductances are fractions of leak. AMPA and NMDA filter
    # the same real spikes in distinct buffers, each with unit DC gain.
    ampa, nmda = np.zeros((2, 7))
    fast, slow, adapt = -np.expm1(-DT_MS/np.array([5., 80., 180.]))
    pv = gaba = 0.
    w = np.zeros(cells)
    v = np.full(cells, -65.)
    threshold = rng.uniform(-50.5, -49.5, cells)
    ref = np.zeros(cells, np.int32)
    readout = np.empty((len(t), 7))
    j, leak, pulse = .030, 20./DT_MS, 1000./DT_MS
    for i in range(len(t)):
        if i % 1000 == 0:
            # Bounded memory. Same external shot noise for every pace and ablation.
            external = .8*rng.poisson(400./pulse, size=(1000, cells))
        m = j*(.84*ampa+.16*nmda)
        a, b = m[1:4], m[4:]
        p = cue[i].copy()
        p[0] += m[0]
        p[1:4] += (2/3)*(cs[i]*a-ss[i]*b)
        p[4:] += (2/3)*(cs[i]*b+ss[i]*a)
        ge = p @ modes
        # Exp 15 backward Euler, E reversal 0 mV, PV -75, adaptation -85.
        v = (leak*v-65.-75.*gaba-85.*w)/(leak+1+ge+external[i % 1000]+gaba+w)
        spike = (ref <= 0) & (v >= threshold)
        v[(ref > 0) | spike] = -65.
        ref -= 1
        ref[spike] = round(2./DT_MS)
        rate = (modes @ spike)*(pulse/cells)
        readout[i] = rate
        drive = rate[0]
        gaba += fast*(2*j*drive*(1.+.014*pv)-gaba)
        pv += fast*(drive-pv)
        ampa += fast*(rate-ampa)
        nmda += slow*(rate-nmda)
        w += adapt*(g_adapt*pulse*spike-w)
    return (readout.reshape(frames, ticks, 7).mean(1),
            path.reshape(frames, ticks, 2).mean(1))


def can_trial(hz, g_adapt, seconds, seed, angle=0.):
    """Decode actual spikes with known sheet preferences. Exclude 1 s burn-in."""
    if seconds < 3:
        raise ValueError("Use at least 3 seconds per trial")
    spikes, path = spike_moments(hz, g_adapt, seconds, seed, angle)
    grid = np.arange(FS, len(path)-WIDTH+1)
    z = mec.window_mean(spikes, grid)
    position = mec.window_mean(path, grid)
    phasor = z[:, 1:4] + 1j*z[:, 4:]
    strength = np.abs(phasor)/np.maximum(z[:, :1], 1e-12)
    phase = np.angle(phasor[:, :2])
    basis = e14.CAN_BASIS
    target = mec.true_phase(position, np.linalg.inv(basis))
    heading = np.tile([np.cos(angle), np.sin(angle)], (len(grid), 1))
    error = wrap(phase-target) @ (100*basis.T/TAU)
    x, y = project(error, heading).T
    travel = np.unwrap(phase, axis=0) @ (100*basis.T/TAU)
    velocity = np.polyfit(grid/FS, project(travel, heading), 1)[0]
    dx = (wrap(phase[12:]-phase[:-12]) @ (100*basis.T/TAU)
          - 100*(position[12:]-position[:-12]))
    par, perp = project(dx, heading[:-12]).var(0)
    args = dict(fs=FS, nperseg=min(800, len(x)), nfft=1000)
    forward = csd(x, x, **args)[1].real
    lateral = csd(y, y, **args)[1].real
    spec = spectrum_metrics(lateral, y.var(), hz, (1.5, 12.))
    r12, r24 = [e14.correlation(y[:-k], y[k:]) for k in (12, 24)]
    stable = (z[:, 0].min() > 1 and z[:, 0].max() < 100 and strength.min() > .1
              and abs(velocity[0]-100*SPEED) < 2.5 and abs(velocity[1]) < 2.5)
    return dict(seed=seed, theta_hz=hz, g_adapt=g_adapt, seconds=seconds,
                stable=bool(stable), min_rate_hz=z[:, 0].min(), mean_rate_hz=z[:, 0].mean(),
                max_rate_hz=z[:, 0].max(), min_resultant=strength.min(),
                mean_resultant=strength.mean(), velocity_par_cm_s=velocity[0],
                velocity_perp_cm_s=velocity[1], rms_tracking_cm=np.sqrt((x*x+y*y).mean()),
                f_par_hz=band_peak(forward, 1.5, 12.),
                forward_fraction=ratio(band_power(forward, hz), x.var()),
                amp_par_cm=x.std(), amp_perp_cm=y.std(), par_120_cm2=par, perp_120_cm2=perp,
                perp_over_par_120=ratio(perp, par), r_perp_120=r12, r_perp_240=r24,
                rebound_r=e14.difference(r24, r12), **spec)


def can_summary(trials):
    summaries = []
    for g, hz in product((0., ADAPT), e14.PACING):
        group = [r for r in trials if (r["g_adapt"], r["theta_hz"]) == (g, hz)]
        if not group:
            continue
        row = dict(theta_hz=hz, g_adapt=g, seeds=len(group),
                   stable_seeds=sum(r["stable"] for r in group))
        for field in ("f_par_hz", "f_perp_hz", "half_fraction", "fixed4_fraction",
                      "peak_fraction", "forward_fraction", "amp_perp_cm", "rebound_r",
                      "r_perp_120", "r_perp_240", "perp_over_par_120"):
            row[field] = mean(r[field] for r in group)
        for label, target in (("half", hz/2), ("fixed4", 4.)):
            row[label+"_mae_hz"] = mean(abs(r["f_perp_hz"]-target)
                                       for r in group if r["f_perp_hz"] is not None)
        if g and row["half_mae_hz"] is not None:
            advantage = row["fixed4_mae_hz"]-row["half_mae_hz"]
            row["closer_frequency"] = ("tie" if np.isclose(advantage, 0) else
                                       "half-theta" if advantage > 0 else "fixed 4 Hz")
            ablated = {r["seed"]: r for r in trials if r["g_adapt"] == 0 and r["theta_hz"] == hz}
            paired = [(r, ablated[r["seed"]]) for r in group if r["seed"] in ablated]
            row["paired_seeds"] = len(paired)
            for key in ("amp_perp_cm", "half_power_cm2", "perp_over_par_120", "rebound_r"):
                row["intact_minus_ablated_"+key] = mean(e14.difference(x[key], y[key])
                                                         for x, y in paired)
        summaries.append(row)
    return summaries


def replay_counts(tr, te, ptr, strn, base, cuts, folds, grid, seed):
    """Exp 14 theta replay without materializing the unused path-only draw."""
    _, _, theta = mec.wave3()
    rng = np.random.default_rng(seed)
    draw = np.empty_like(te.counts, dtype=np.int16)
    for cells, (train_phase, phase, _) in folds:
        modulation = theta.phase_maps(ptr, strn, tr.counts[:, cells], train_phase, cuts)
        mu = theta.theta_expectation(base[:, cells], modulation, te.xy, te.speed, phase, cuts)
        draw[:, cells] = rng.poisson(mu)
        del modulation, mu
    return theta.sum_window(draw, grid)


def decode_module(tr, te, bins, cuts, w, references, seed):
    _, lag, theta = mec.wave3()
    ptr, strn, ctr = bins
    a, b, c = next(lag.partitions(ctr.mean(0), seed, 1))
    ref = e14.theta_proxy(tr, te, a)
    torus = e14.Torus(ptr, ctr, w, (b, c, slice(None)))
    scale = grid_scale_cm(torus.basis, torus.info["lattice_m"])
    torus.info.update(lambda_cm=scale, subset_a_peak_hz=ref[2], seed=seed,
                      split_cells=[len(a), len(b), len(c)])
    obs = list(torus.decode(theta.sum_window(te.counts, w.grid)))
    base = theta.path_expectation(te, *bins)
    # The full modules use the exact Exp 14 donor assignments. The single-
    # module split has its own A reference and an independent random stream.
    replay = replay_counts(tr, te, ptr, strn, base, cuts, [(slice(None), ref)],
                           w.grid, [seed, 17, 9])
    null = torus.decode(replay)
    samples = dict(observed=obs[:2], theta_replay=(next(null), next(null)))
    del null, replay
    pacing = pacing_rows(w, te, ref[1], torus.basis, samples)
    del samples
    errors = {"observed": obs[2][1]}
    cells, maps, bias = torus.populations[2]
    for k, (name, folds) in enumerate(references.items()):
        counts = replay_counts(tr, te, ptr, strn, base, cuts, folds, w.grid, [seed, k, 9])
        phase = lag.torus_decoder(np.ascontiguousarray(counts[:, cells]), maps)
        errors[name] = mec.errors_cm(phase, torus.truth, torus.basis, bias)
    return torus.info, errors, pacing


def analyze_recording(archive, record, names, seed, permutations, threads):
    start = time.monotonic()
    tr, te, _, _ = e14.read_recording(archive, *record, names)
    recording = record[0]
    identity = dict(recording=recording, rat=recording.split("_")[1])
    train, held = tr[names[0]], te[names[0]]
    bins = {k: e14.train_bins(tr[k]) for k in names}
    cuts = np.quantile(bins[names[0]][1], [1/3, 2/3])
    w = mec.Windows.build(held.xy, held.speed, held.blocks, cuts, seed)
    halves = {k: e14.split_halves(bins[k][2], seed+i) for i, k in enumerate(names)}
    _, references = e14.phase_references(tr, te, halves)
    box = arena_box(np.vstack([train.xy, held.xy]))
    size = box[1]-box[0]
    info = dict(**identity, held_frames=len(held.xy), held_blocks=len(held.blocks),
                bounds_cm=box.tolist(), span_cm=size.tolist(),
                matches_150cm=bool(np.all(np.abs(size-150) <= 15)), modules={})
    angle, speed = e14.trailing_motion(held.xy, w.grid)
    frame = e14.TurnFrame.after_decode(angle, speed, w.grid, seed, permutations)
    u = np.column_stack([np.cos(frame.angle), np.sin(frame.angle)])
    # t is one sample after the last constituent of the 40 ms decode. Invalid
    # end-of-block samples have no heading and are excluded by TurnFrame.
    pos = held.xy[np.minimum(w.grid+WIDTH, len(held.xy)-1)]
    geometry = wall_geometry(100*pos, u, box)
    pacing, scales, turns, errors = [], [], [], {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        jobs = {k: pool.submit(decode_module, tr[k], te[k], bins[k], cuts, w,
                               references[k], seed+i) for i, k in enumerate(names)}
        for k, job in jobs.items():
            info["modules"][k], errors[k], rows = job.result()
            pacing.extend(dict(**identity, unit=k, **row) for row in rows)
        del jobs, tr, te, bins, references
        pending = []
        def spacing(name):
            return info["modules"][name]["lambda_cm"]

        for group in [*combinations(names, 2), *combinations(names, 1)]:
            ordered = sorted(group, key=spacing)
            donor = next(k for k in errors[ordered[0]] if k != "observed" and k not in group)
            label = dict(**identity, unit="+".join(ordered), theta_source=donor)
            samples = {c: [errors[k][donor if c == "theta_replay" else c] for k in ordered]
                       for c in CONTROLS}
            if len(group) == 2:
                small, large = ordered
                sizes = (spacing(small), spacing(large))
                pending.append((pool.submit(scale_rows, samples, sizes, w), scales,
                                dict(**label, mod_small=small, mod_large=large)))
            kind = "consensus" if len(group) == 2 else "single"
            pending.append((pool.submit(wall_rows, samples, frame, geometry), turns,
                            dict(**label, kind=kind)))
        for job, table, label in pending:
            table.extend(dict(**label, **r) for r in job.result())
    info["elapsed_s"] = round(time.monotonic()-start, 3)
    print(recording, "complete in", info["elapsed_s"], "s", flush=True)
    return info, pacing, scales, turns


def grouped(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    for key, group in groups.items():
        yield dict(zip(keys, key)), group


def pooled(rows, keys):
    """Pooled means never average p-values or null quantiles."""
    skip = {"recording", "unit", "mod_small", "mod_large", "theta_source", "rat", "level",
            "n_units", "_distribution", "shift_lo_cm", "shift_hi_cm", "distinct_scales"}
    result = [dict(level="unit", **r) for r in rows]
    for level, by in (("rat", ("rat", *keys)), ("equal_rat", keys)):
        averaged = []
        for label, group in grouped(rows, by):
            fields = set().union(*(r.keys() for r in group)) - set(by) - skip
            values = {k: mean(r.get(k) for r in group)
                      for k in sorted(fields) if not k.endswith("_shift_p")}
            row = dict(level=level, **label, **values)
            if "excess_par_120_cm2" in row:
                # Unit ratios can have arbitrarily small signed denominators.
                row["excess_perp_over_par_120"] = ratio(row["excess_perp_120_cm2"],
                                                        row["excess_par_120_cm2"])
            if "_distribution" in group[0]:
                # Preserve all sharing within a recording. A given permutation
                # uses independent recording shifts, shared across its modules.
                distribution = np.mean([r["_distribution"] for r in group], axis=0)
                row.update(_distribution=distribution, **shift_stats(distribution))
            row["n_units"] = sum(r.get("n_units", 1) for r in group)
            if level == "equal_rat":
                row["n_rats"] = len(group)
            averaged.append(row)
        result.extend(averaged)
        rows = averaged
    for r in result:
        r.pop("_distribution", None)
    return result


def interval(rows, field, paired=False, seed=0):
    """Percentile CI. Resample whole rat means or, descriptively, whole pairs."""
    clean = [r for r in rows if r.get(field) is not None and np.isfinite(r[field])]
    rats = [mean(r[field] for r in group) for _, group in grouped(clean, ("rat",))]
    values = np.asarray([r[field] for r in clean] if paired else rats)
    n = len(values)
    limits = None
    if n >= 2:
        if n <= 4:
            draws = np.asarray(list(product(range(n), repeat=n)))
        else:
            draws = np.random.default_rng([seed, 17]).integers(n, size=(10000, n))
        # Invert the empirical CDF, avoiding interpolation between the few
        # possible resamples when there are only two or three animals.
        means = np.sort(values[draws].mean(1))
        limits = [float(means[int(np.ceil(p*len(means)))-1]) for p in (.025, .975)]
    return dict(mean=mean(values), ci95=limits, n_units=len(clean), n_rats=len(rats))


def pacing_fit(group):
    """Pair the three bins within day before taking any rat means."""
    bins = {r["tertile"].split("_")[0]: r for r in group}
    if set(bins) != set(LEVELS):
        return None
    ordered = [bins[k] for k in LEVELS]
    x = np.array([r.get("f_theta_hz") for r in ordered], float)
    y = np.array([r.get("f_perp_hz") for r in ordered], float)
    if not np.isfinite([x, y]).all() or np.ptp(x) < 1e-8:
        return None
    dx = x-x.mean()
    results = dict(slope=(dx @ (y-y.mean()))/(dx @ dx),
                   theta_range_hz=np.ptp(x), half_mae_hz=np.abs(y-x/2).mean(),
                   fixed4_mae_hz=np.abs(y-4).mean(),
                   boundary_peaks=sum(r.get("peak_at_boundary", False) for r in ordered))
    for key in ("acf_hz", "consensus_peak_hz", "excess_peak_hz"):
        z = np.array([r.get(key) for r in ordered], float)
        results["slope_"+key] = (dx @ (z-z.mean()))/(dx @ dx) if np.isfinite(z).all() else None
    for field in ("peak_fraction", "half_fraction", "excess_half_fraction",
                  "half_power_cm2", "excess_half_power_cm2", "rebound_r"):
        results["high_minus_low_"+field] = e14.difference(ordered[-1].get(field),
                                                           ordered[0].get(field))
    results["excess_half_power_cm2"] = mean(r.get("excess_half_power_cm2") for r in ordered)
    return results


def pacing_verdict(stats):
    ci = stats["slope"]["ci95"]
    excess = stats["excess_half_power_cm2"]["mean"]
    if ci is None or excess is None or excess <= 0:
        return "insufficient paired data or weak shared signal"
    lo, hi = ci
    if lo <= 0 and hi >= .5:
        return "unresolved between tracking and pinning"
    if lo > 0 and lo <= .5 <= hi and stats["half_mae_hz"]["mean"] <= .5:
        return "consistent with half-theta tracking"
    if lo <= 0 <= hi < .5 and stats["fixed4_mae_hz"]["mean"] <= .5:
        return "consistent with approximately 4 Hz pinning"
    if 0 < lo <= hi < .5:
        return "intermediate slope consistent with a hybrid"
    return "inconclusive or outside both models"


def pacing_summary(rows):
    summaries = []
    for label, group in grouped(rows, ("stratifier", "control")):
        estimates = []
        for unit, three in grouped(group, ("rat", "recording", "unit")):
            fit = pacing_fit(three)
            if fit:
                estimates.append(dict(**unit, **fit))
        stats = {k: interval(estimates, k) for k in estimates[0]
                 if k not in ("rat", "recording", "unit")} if estimates else {}
        row = dict(**label, module_fits=estimates, equal_rat=stats,
                   complete_days=len(estimates),
                   boundary_peaks=sum(r["boundary_peaks"] for r in estimates))
        if label == dict(stratifier="theta", control="observed"):
            row["verdict"] = pacing_verdict(stats) if stats else "no complete days"
            delta = stats.get("high_minus_low_excess_half_fraction", {}).get("ci95")
            row["weaker_at_low_theta"] = ("supported" if delta and delta[0] > 0 else
                                          "opposite" if delta and delta[1] < 0 else "unresolved")
        summaries.append(row)
    return summaries


def scale_summary(rows, seed):
    summaries = []
    fields = ("ratio_cm", "ratio_rad", "beta_cm", "beta_rad", "lambda_ratio",
              "expected_metric_rad", "cm_minus_metric", "cm_minus_phase", "scale_exponent")
    for label, group in grouped(rows, ("axis", "measure", "control")):
        valid = [r for r in group if r["distinct_scales"] and r["ratio_cm"] is not None]
        pair = {k: interval(valid, k, paired=True, seed=seed) for k in fields}
        equal = {k: interval(valid, k) for k in fields}
        ci = pair["scale_exponent"]["ci95"]
        verdict = "unresolved"
        if ci:
            if ci[0] <= 0 <= ci[1] < 1:
                verdict = "metric-like scaling"
            elif 0 < ci[0] <= 1 <= ci[1]:
                verdict = "phase-like scaling"
            elif 0 < ci[0] <= ci[1] < 1:
                verdict = "intermediate scaling"
        summaries.append(dict(**label, eligible_pairs=len(group), valid_pairs=len(valid),
                              paired=pair, equal_rat=equal, descriptive_pattern=verdict))
    return summaries


METHODS = dict(
    design="Exp 14 chronological open_field_1 split, Exp 10 24x24 calibrated periodic decoder "
           "in 40 ms windows every 10 ms. Forward and left are positive. All tests descriptive.",
    pacing="One rate-balanced A/B/C split per day. Only A supplies Exp 9 filtered phase. "
           "Blockwise unwrapped derivative and speed smoothed with 400 ms Gaussian SD. "
           "Drop one second at edges. Tertiles of frequency and separately speed among "
           "smoothed runs >=25 cm/s before rejecting contiguous same-tertile runs <1 s. "
           "Theta cuts in Hz, speed cuts in cm/s. Report raw window speeds. Missing estimates "
           "are undefined. Common origins with 240 ms support for increments and cycle r. "
           "Forward peak-to-trough across eight phase-bin means of B/C errors. "
           "Compute pooled 120 ms ratios after pooling paired covariance differences.",
    spectra="Duration-weighted Hann Welch per bout up to 8 s, 0.1 Hz grid. For real data "
            "f_perp is the positive maximum of signed real B/C cross-power at 2-6 Hz. "
            "Also report 1.5-12 Hz and mean-readout PSD peaks. Integrate +/-0.5 Hz relative "
            "to geometric mean within-bout variance. ACF period is the strongest positive "
            "local maximum in 170-400 ms of mean B/C. Short bouts limit resolution. "
            "Flag boundary maxima. Secondary slopes repeat the fit with ACF frequency, "
            "consensus PSD or the maximum of observed minus replay cross-power.",
    replay="Exp 9 training position, speed and phase gains. Independent Poisson draws every "
           "10 ms before windowing, same origins and bins. A supplies split replay. Full "
           "pairs use Exp 14 third-module or cross-fit split-half donor assignments. "
           "Excess subtracts matched replay. Signed fractions and ratios can be unstable.",
    inference="OLS slope across three complete tertiles per day, then days within rat, "
              "then equal rats. 95% percentile bootstrap over entire rats (all resamples "
              "for <=4), plus descriptive paired bootstrap of scale estimates (10000 draws). "
              "Repeated pairs are dependent. Few rats, multiple comparisons, speed covariation "
              "and the spike-derived theta proxy preclude causal claims. Tracking or pinning "
              "requires a slope CI covering only the respective prediction, mean absolute "
              "frequency error <=0.5 Hz and positive mean half-band excess. Weakening uses "
              "the CI for high minus low replay-adjusted half-band fraction.",
    scales="Separate calibrated full modules. Centered RMS at >=25 cm/s and beta of large "
           "on small, broadband and 6-10 Hz par or 3-5 Hz perp, third-order zero-phase "
           "Butterworth per block with 1 s edge guard. Rad = 2*pi*cm/lambda. Subtract "
           "replay variances and covariance before RMS and regression. Nonpositive excess "
           "variances give undefined amplitudes. Exponent log(ratio_cm)/log(lambda_ratio) "
           "is 0 for metric and 1 for phase. RMS can include decoder noise and beta can "
           "be attenuated. Scale evidence alone cannot establish a shared sweep.",
    walls="Robust 0.1-99.9% tracked box per session, flag spans outside 150 +/-15 cm. "
          "Use Exp 14 trailing movement frame at >=25 cm/s. Consensus uses the mean of "
          "each simultaneous pair. Single modules are reported separately. "
          "Away = -sign(outward normal dot left)*perp. Exclude ties. Parallel within "
          "30 degrees, near <25 cm vs center >=35 cm, with and without center parallelism. "
          "Two-sided plus-one circular shifts within uninterrupted runs for wall contrast "
          "and Exp 14 integrated 200 ms turn. Wall p-values pool the shifted statistics "
          "before testing, with the same shifts across all units in each recording. "
          "Shift p-values uncorrected. For omega profiles use backward 10 ms angular "
          "velocity at t+lag. Partial both variables on preceding 200 ms turn and last "
          "angular velocity ending 10 ms before the earlier endpoint. Common support.",
    can="400 spiking E cells, triangular 60 cm torus, heading speed 25 cm/s. Exp 15 "
        "backward Euler 0.5 ms, 20 ms membrane, 2 ms refractory, Poisson 400 Hz, global "
        "facilitated PV pool. AMPA 5 ms (84%), NMDA 80 ms (16%), GABA 5 ms, adaptation "
        "180 ms. Constant trajectory with theta-modulated cue and kernel shift, no "
        "lateral or half-frequency input. Paired noise across drives and ablations. "
        "40 ms circular spike moments, 1 s burn-in. Stability requires 1-100 Hz window "
        "means, all three resultants >0.1, velocity components within 2.5 cm/s. Peaks "
        "over 1.5-12 Hz. Qualitative 8 Hz calibration. Compare absolute frequency errors "
        "averaged over seeds. Weak peaks do not imply locking."
)


def write_outputs(out, recordings, trials, seed, permutations, workers, elapsed):
    inventory = [r[0] for r in recordings]
    a, b, c = [[row for record in recordings for row in record[k]] for k in range(1, 4)]
    theta = pooled(a, ("stratifier", "tertile", "control"))
    scale = pooled(b, ("axis", "measure", "control"))
    wall = pooled(c, ("kind", "measure", "region", "tau_ms", "control"))
    tables = {"exp17_spiking_2d_can_pacing.csv": trials}
    if recordings:
        tables.update({"exp17_theta_freq_stratification.csv": theta,
                       "exp17_scale_invariance_cm_vs_rad.csv": scale,
                       "exp17_wall_and_lag_dissection.csv": wall})
    summary = dict(experiment=17, methods=METHODS, device="cpu", seed=seed,
                   permutations=permutations, workers=workers, elapsed_s=elapsed,
                   inventory=inventory, module_days=sum(len(r["modules"]) for r in inventory),
                   simultaneous_pairs=len({(r["recording"], r["unit"]) for r in b}),
                   pacing=pacing_summary(a), scale_invariance=scale_summary(b, seed),
                   theta_tertiles=[r for r in theta if r["level"] == "equal_rat"],
                   wall_and_lag=[r for r in wall if r["level"] == "equal_rat"],
                   can=can_summary(trials), can_trials=trials,
                   csv_rows={k: len(v) for k, v in tables.items()})
    payload = json.dumps(summary, indent=2, allow_nan=False, default=np.generic.item)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        path = out/name
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as fp:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(fp, fieldnames=fields or ["level", "recording", "unit"])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    path = out/"exp17_mec_pacing_results.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload+"\n")
    tmp.replace(path)
    return summary


def run(archive, out, seed, permutations, workers, seconds, seeds):
    start = time.monotonic()
    jobs = []
    if archive is not None:
        gardner, _, theta = mec.wave3()
        names = defaultdict(list)
        for _, recording, _, _, name, _, _ in theta.jobs(archive, seed, 1):
            names[recording].append(name)
        # Prioritize the longest day. Threads share a recording's path and counts.
        extra = max(0, workers-len(gardner.RECORDINGS))
        for i in (1, 2, 0, 3):
            record = gardner.RECORDINGS[i]
            modules = names[record[0]]
            threads = 1+min(extra, len(modules)-1)
            extra -= threads-1
            jobs.append((archive, record, modules, seed+100*i+1, permutations, threads))
    processes = workers-sum(job[-1]-1 for job in jobs)
    with ProcessPoolExecutor(max_workers=min(processes, len(jobs)+6*seeds)) as pool:
        records = [pool.submit(analyze_recording, *args) for args in jobs]
        can = [pool.submit(can_trial, hz, g, seconds, seed+i)
               for i in range(seeds) for hz in e14.PACING for g in (0., ADAPT)]
        results = [r.result() for r in records]
        trials = [r.result() for r in can]
    elapsed = round(time.monotonic()-start, 3)
    report = write_outputs(out, results, trials, seed, permutations, workers, elapsed)
    print(f"Completed {report['module_days']} module-days, {report['simultaneous_pairs']} "
          f"pairs and {len(trials)} CPU trials in {elapsed} s", flush=True)
    for fit in report["pacing"]:
        if "verdict" in fit:
            print(fit["verdict"], fit["equal_rat"].get("slope"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=mec.ROOT/"data/gardner_grid.zip")
    parser.add_argument("--out-dir", type=Path, default=mec.ROOT/"results/exp17")
    parser.add_argument("--seed", type=int, default=202617)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--can-seconds", type=int, default=16)
    parser.add_argument("--can-seeds", type=int, default=4)
    parser.add_argument("--can-only", action="store_true", help="Run D without a Gardner archive")
    args = parser.parse_args()
    if args.seed < 0 or min(args.workers, args.permutations, args.can_seeds) < 1:
        parser.error("Use a nonnegative seed and positive workers, permutations and CAN seeds")
    if args.can_seconds < 3:
        parser.error("--can-seconds must be at least 3")
    if not args.can_only and not args.zip_path.is_file():
        parser.error("Missing trusted Gardner archive. Supply --zip-path or use --can-only")
    run(None if args.can_only else args.zip_path, args.out_dir, args.seed, args.permutations,
        args.workers, args.can_seconds, args.can_seeds)


if __name__ == "__main__":
    main()
