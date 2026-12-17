#!/usr/bin/env python3
"""Experiment 5. All time windows are half-open. Run alongside exp2a_gardner_all_rats.py."""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import io
import json
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from scipy.signal import lfilter

import exp2a_gardner_all_rats as gardner


ROOT = Path(os.environ.get("BIOHPC_WORKDIR", str(Path(__file__).resolve().parents[2])))
SESSIONS = [794812542, 816200189, 829720705, 839557629, 840012044]
LAGS = (10, 20, 40, 60, 80, 100, 120, 160, 200, 240)
GAINS = np.array([.55, .75, 1., 1.25, 1.55])
MECHANISMS = ("time_clock_1/u", "precision_1/u", "underdamped_sweep_+u")


def box_cov(h, w, tau, variance, omega=0.):
    """Second difference of the even second primitive of exp(-a |t|)."""
    a = 1 / tau - 1j * omega
    weight = 1 - 1j / (omega * tau) if omega else 1.

    def primitive(t):
        x = a * abs(t)
        return (np.expm1(-x) + x) / a**2

    def smooth(t):
        return (primitive(t + w) + primitive(t - w) - 2 * primitive(t)) / w**2

    return 2 * variance * np.real(weight * (smooth(0) - smooth(h)))


def partitions(mean_rate, seed, n):
    rng = np.random.default_rng(seed)
    order = np.argsort(mean_rate, kind="stable")
    for _ in range(n):
        tri = len(order) // 3 * 3
        groups = rng.permuted(order[:tri].reshape(-1, 3), axis=1)
        extras = np.array_split(rng.permutation(order[tri:]), 3)
        yield [np.r_[g, extras[i]].astype(int) for g, i in zip(groups.T, rng.permutation(3))]


def quintile(x, rng):
    """Equal-frequency ranks. Randomize exact ties independently of B and C."""
    flat = np.asarray(x).ravel()
    rank = np.empty(len(flat), dtype=np.int32)
    rank[np.lexsort((rng.random(len(flat)), flat))] = np.arange(len(flat))
    return (1 + 5 * rank // max(1, len(flat))).reshape(x.shape)


def covariance(b, c):
    """Trace of the population cross-covariance divided by dimension."""
    return float(np.mean(b * c, dtype=np.float64) -
                 np.mean(b.mean(0, dtype=np.float64) * c.mean(0, dtype=np.float64)))


def wrap(x, period):
    return (x + period / 2) % period - period / 2


def windows(x, width):
    out = x[:len(x) - width + 1].copy()
    for j in range(1, width):
        out += x[j:j + len(out)]
    return out


def mechanism(index, u):
    variance = .025
    if index == 0:
        return .045 * u, variance, 0.
    if index == 1:
        return .045, variance / u, 0.
    return .20, variance * u, 2 * np.pi * 5.


def verify_kernels(seed):
    rng = np.random.default_rng(seed)
    errors, shot = [], []
    for w in (.02,.04):
        for ms in LAGS:
            h = ms/1000
            for m in range(3):
                for u in GAINS:
                    tau, v, omega = mechanism(m,u)
                    def r(t):
                        s = abs(t)
                        sin = np.sin(omega*s)/(omega*tau) if omega else 0.
                        return v*np.exp(-s/tau)*(np.cos(omega*s)+sin)
                    integral = quad(lambda x:2*(w-abs(x))*(r(x)-r(x+h))/w**2,
                                    -w,w,points=[0,-min(w,h)],epsabs=1e-14)[0]
                    errors.append(abs(integral-box_cov(h,w,tau,v,omega)))
            singles = min(w,h)*28
            # Left-only, shared, right-only draws per neuron and independent trial.
            left, right = rng.poisson(singles,size=(2,2,100000))
            shared = rng.poisson(28*max(w-h,0.),size=left.shape)
            inc = (right+shared)-(left+shared)
            shot.append(dict(W_ms=round(1000*w),lag_ms=ms,within_expected=2*singles,
                             within_measured=np.var(inc[0]),cross_expected=0.,
                             cross_measured=covariance(inc[0],inc[1]),cross_se=2*singles/np.sqrt(inc.shape[1])))
    if max(errors)>1e-11:
        raise ArithmeticError("Boxcar formula disagrees with triangular-kernel quadrature")
    return dict(quadrature_cases=len(errors),max_abs_error=max(errors),disjoint_count_checks=shot)


def latent_trials(rng, n, steps, tau, variance, omega):
    """Stationary Gaussian transitions exact on the 1 ms grid."""
    if not omega:
        r = np.exp(-.001 / tau)
        noise = rng.normal(size=(n, steps)) * np.sqrt(variance * (1 - r*r))
        noise[:, 0] = rng.normal(size=n) * np.sqrt(variance)
        return lfilter([1.], [1., -r], noise, axis=1)
    k = omega**2 + tau**-2
    F = expm(.001 * np.array([[0., 1.], [-k, -2/tau]]))
    P = np.diag([variance, k * variance])
    Q = P - F @ P @ F.T
    noise = rng.normal(size=(steps, n, 2)) @ np.linalg.cholesky(Q).T
    state = rng.normal(size=(n, 2)) @ np.sqrt(P)
    z = np.empty((n, steps))
    for j in range(steps):
        state = state @ F.T + noise[j]
        z[:, j] = state[:, 0]
    return z


def synthetic(task):
    index, seed, rate = task
    rng = np.random.default_rng(seed)
    n, steps = 160, 1200
    pref = np.arange(60) * 2 * np.pi / 60
    basis = np.stack([np.cos(pref), np.sin(pref)], axis=0)
    # Independent finite calibration sample for each readout. The same four maps
    # are evaluated at all test gains (the B/C likelihoods never receive A gain).
    anchors = {}
    for w in (2,4):
        phase = np.arange(4) * np.pi/2
        train_mean = .01*w*rate*(1+.8*np.cos(phase[:,None]-pref))
        for side in (1,2):
            train_windows = 36 * (85 if w == 2 else 42)
            anchors[w,side] = (rng.poisson(train_windows*train_mean)+.5)/(train_windows+.5)
    buffers = defaultdict(list)
    for u in GAINS:
        z = latent_trials(rng, n, steps, *mechanism(index, u))
        z10 = z.reshape(n, -1, 10).mean(2)
        circular = np.stack([np.cos(2*z), np.sin(2*z)], -1).reshape(n, -1, 10, 2).mean(2)
        # Uniformly spaced preferences have constant total rate at every angle.
        lam = (.01 * rate * u) * (1 + .8 * (circular @ basis))
        for name, mean in (("latent_spikes", lam), ("static_replay", .01*rate*u*(1+.8*basis[0]))):
            populations = [rng.poisson(mean, size=lam.shape).astype(np.int16)
                           for _ in range(3)]
            for w in (2, 4):
                cnt = [windows(a.swapaxes(0, 1), w).swapaxes(0, 1) for a in populations]
                gain = (cnt[0].sum(2) + .5) / (.01*w*rate*60 + .5)
                angles = [np.arctan2(v[..., 1], v[..., 0]) / 2
                          for v in (a @ basis.T for a in cnt[1:])]
                true = windows(z10.T, w).T / w if name == "latent_spikes" else np.zeros_like(gain)
                trained = []
                for side in (1,2):
                    anchor = anchors[w,side]
                    decoded = axial_decoder(anchor, np.arange(60), cnt[side], anchor[0:1], np.array([0.,1.]))
                    trained.extend([decoded[...,0], .5*decoded[...,2]])
                buffers[name, w].append((gain, *angles, true, *trained))
    rows = []
    for (name, w), blocks in buffers.items():
        gain, b, c, truth, lb, fb, lc, fc = (np.concatenate(v) for v in zip(*blocks))
        true_u = np.repeat(GAINS, n)
        # Assign A-based ranks at fixed origins, use all 10-ms origins for calibration.
        ranks = quintile(gain, rng)
        for h in LAGS:
            j = h // 10
            db, dc = [wrap(x[:, j:] - x[:, :-j], np.pi) for x in (b, c)]
            dlb, dlc = [wrap(x[:, j:] - x[:, :-j], np.pi) for x in (lb,lc)]
            dfb, dfc = [x[:, j:] - x[:, :-j] for x in (fb,fc)]
            dz = truth[:, j:] - truth[:, :-j]
            predicted = np.array([[box_cov(h/1000, w/100, *mechanism(m, u)) for u in GAINS]
                                  for m in range(3)])
            for mode, label in (("known_u", np.broadcast_to(np.repeat(np.arange(1, 6), n)[:, None], db.shape)),
                                ("A_quintile", ranks[:, :-j])):
                for q in range(1, 6):
                    mask = label == q
                    weight = mask.sum(1)
                    candidates = predicted @ weight.reshape(5,n).sum(1) / weight.sum()
                    theory = candidates[index] if name == "latent_spikes" else 0.
                    cross = covariance(db[mask], dc[mask])
                    zb = db - db[mask].mean()
                    zc = dc - dc[mask].mean()
                    # Independent trajectories are the clusters for Monte Carlo uncertainty.
                    score = ((zb*zc-cross)*mask).sum(1)
                    active = weight > 0
                    se = score[active].std(ddof=1)*np.sqrt(active.sum())/weight.sum()
                    rows.append(dict(mechanism=MECHANISMS[index], nominal_hz=rate, control=name, W_ms=10*w,
                                     lag_ms=h, gain_group=mode, q=q, true_u=np.average(true_u, weights=weight),
                                     measured_u=gain[:, :-j][mask].mean(), pairs=int(mask.sum()), exact=theory,
                                     latent=covariance(dz[mask], dz[mask]), decoded=cross, trajectory_se=se,
                                     likelihood_rad2=covariance(dlb[mask],dlc[mask]),
                                     fisher_tangent=covariance(dfb[mask],dfc[mask]),
                                     clock_prediction=candidates[0], precision_prediction=candidates[1],
                                     sweep_prediction=candidates[2],
                                     decoded_over_exact=cross/theory if theory else None))
    return "synthetic", rows, dict(mechanism=MECHANISMS[index], nominal_hz=rate, trials=n*5, seed=seed)


def numbers(values):
    out = []
    for value in values:
        try:
            out.append(float(value))
        except (ValueError, TypeError):
            out.append(np.nan)
    return np.asarray(out)


def allen_input(path):
    with h5py.File(path) as f:
        units = f["units"]
        elec = f["general/extracellular_ephys/electrodes"]
        locations = dict(zip(elec["id"][:], elec["location"].asstr()[:]))
        visp = np.array([locations.get(i) == "VISp" for i in units["peak_channel_id"][:]])
        keep = np.flatnonzero(visp & (units["snr"][:] > 1.5) & (units["isi_violations"][:] < .5)
                              & (units["presence_ratio"][:] > .9))
        g = f["intervals/drifting_gratings_75_repeats_presentations"]
        ori, con = numbers(g["orientation"][:]), numbers(g["contrast"][:])
        use = np.flatnonzero(np.isin(ori, [0, 45, 90, 135]) &
                             (np.isclose(con, .1) | np.isclose(con, .8)))
        start, stop = g["start_time"][:][use] + .25, g["stop_time"][:][use] - .05
        edges = start[:, None] + np.arange(171) * .01
        valid10 = edges[:, 1:] <= stop[:, None] + 1e-9
        counts = np.empty((len(use), 170, len(keep)), dtype=np.int16)
        ends = np.r_[0, units["spike_times_index"][:]].astype(np.int64)
        for j, unit in enumerate(keep):
            spikes = units["spike_times"][ends[unit]:ends[unit+1]]
            counts[:, :, j] = np.diff(np.searchsorted(spikes, edges), axis=1)
        run = f["processing/running/running_speed"]
        raw = run["data"]
        unit = raw.attrs["unit"]
        if isinstance(unit, bytes):
            unit = unit.decode()
        scale = {"cm/s": 1., "m/s": 100.}[unit]
        speed = abs((raw[:] * raw.attrs.get("conversion", 1.) + raw.attrs.get("offset", 0.))*scale)
        t = run["timestamps"][:]
        mean_speed = np.full(len(start), np.nan)
        max_speed = mean_speed.copy()
        for i, (a, b) in enumerate(zip(t.searchsorted(start), t.searchsorted(stop))):
            if b > a and np.all(np.isfinite(speed[a:b])):
                mean_speed[i], max_speed[i] = speed[a:b].mean(), speed[a:b].max()
        return (counts, valid10, ori[use].astype(int)//45, np.round(con[use], 1),
                use % 2, mean_speed, max_speed, keep)


def win_trials(counts):
    return counts[:, :-1] + counts[:, 1:]


def train_mean(counts, valid):
    n = valid.sum(0)
    if np.any(n == 0):
        raise ValueError("Empty training PSTH time cell")
    return np.einsum("rt,rtn->tn", valid.astype(np.float32), counts, optimize=True) / n[:, None]


def axial_decoder(anchor, cells, counts, psth, axis):
    """Periodic log-linear interpolation of four rate maps on a uniform axial grid."""
    mu = anchor[:, cells].clip(1e-6)
    log_mu = np.log(mu)
    theta = np.arange(48)*np.pi/48
    index = np.arange(48)//12
    frac = (np.arange(48)%12 / 12)[:, None]
    offset = np.exp((1-frac)*log_mu[index] + frac*log_mu[(index+1)%4]).sum(1)
    design = np.column_stack([np.cos(2*theta), np.sin(2*theta)]).astype(np.float32)
    cnt = np.ascontiguousarray(counts[:, :, cells], dtype=np.float32)
    scores = cnt @ log_mu.T.astype(np.float32)
    ll = scores[..., index]*(1-frac.ravel()) + scores[..., (index+1)%4]*frac.ravel() - offset
    v = np.exp(ll-ll.max(-1, keepdims=True)).astype(np.float32) @ design
    angle = .5*np.arctan2(v[..., 1], v[..., 0])
    # First-harmonic local linear Poisson score in common cos/sin coordinates.
    deriv = np.stack([mu[0]-mu[2], mu[1]-mu[3]], axis=1)*.5
    score = deriv / mu.mean(0)[:, None]
    mapping = (score @ np.linalg.pinv(deriv.T @ score, rcond=1e-6)).astype(np.float32)
    vec = cnt @ mapping - (psth[:, cells] @ mapping)[None]
    return np.concatenate([angle[:, :, None], vec, (vec @ axis)[:, :, None]], axis=2)


def conditional_moments(labels, b, c, u):
    """Centered angle, trace/2 of the Fisher vector, and Fisher-axis covariance."""
    n = np.bincount(labels, minlength=6)
    def sums(x):
        by = np.bincount(labels, weights=x, minlength=6)
        by[0] = by[1:].sum()
        return by
    n[0] = n[1:].sum()
    divisor = np.maximum(n, 1)
    cov = np.stack([sums(x*y)/divisor - sums(x)*sums(y)/divisor**2
                    for x, y in zip(b.T, c.T)], axis=1)
    return n, sums(u)/divisor, np.stack([cov[:, 0], cov[:, 1:3].mean(1), cov[:, 3]], axis=1)


def allen_stats(store, decoded, replay, gain, validity, rng, key):
    b, c = decoded
    rb, rc = replay
    v = validity[:, ::2]
    ranks = np.zeros(v.shape, int)
    for i in range(len(v)):
        ranks[i, v[i]] = quintile(gain[i, ::2][v[i]], rng)
    perm = rng.permutation(len(b))
    other = np.empty_like(perm)
    other[perm] = np.roll(perm, 1)
    for h in LAGS:
        j = h//10
        mask = validity[:, :-j:2] & validity[:, j::2]
        g = gain[:, :-j:2]
        q = ranks[:, :mask.shape[1]]
        def diff(z):
            d = z[:, j::2] - z[:, :-j:2]
            d[..., 0] = wrap(d[..., 0], np.pi)
            return d
        db, dc = diff(b), diff(c)
        tests = [("observed", db, dc, mask), ("psth_replay", diff(rb), diff(rc), mask)]
        if len(b) >= 2:
            tests.append(("trial_shuffle", db, dc[other], mask & mask[other]))
        for ctl, bx, cx, selected in tests:
            n, mean_u, cross = conditional_moments(q[selected], bx[selected], cx[selected], g[selected])
            store[key + (h, ctl)].append((n, mean_u, cross))


def allen(task):
    path, sid, seed = task
    rng = np.random.default_rng(seed)
    raw, valid10, ori, con, fold, speed, maxspeed, cells = allen_input(path)
    valid = valid10[:, 1:] & valid10[:, :-1]
    states = {"stationary_strict": maxspeed < 2, "stationary_mean_abs": speed < 2,
              "running_mean_abs": speed >= 2}
    counts = win_trials(raw)
    store = defaultdict(list)
    diagnostics = defaultdict(list)
    for k in (0, 1):
        tr = fold != k
        rate = raw[tr].sum(axis=(0, 1))
        for contrast in (.1, .8):
            cond = con == contrast
            train = [np.flatnonzero(tr & cond & (ori == o)) for o in range(4)]
            p10 = [train_mean(raw[t], valid10[t]) for t in train]
            pw = [train_mean(counts[t], valid[t]) for t in train]
            anchor = np.array([p[::2].mean(0) for p in pw])
            D = .5*np.stack([anchor[0]-anchor[2], anchor[1]-anchor[3]], axis=1)
            fisher = D.T @ (D/anchor.mean(0).clip(1e-6)[:, None])
            axis = np.linalg.eigh(fisher)[1][:, -1]
            for o, train_i in enumerate(train):
                test_i = np.flatnonzero(~tr & cond & (ori == o))
                both = np.r_[train_i, test_i]
                ntr = len(train_i)
                # Generate each 10-ms Poisson count once to preserve overlap.
                rp = win_trials(rng.poisson(p10[o], size=(len(both), *p10[o].shape)).astype(np.int16))
                real = counts[both]
                for a, b, c in partitions(rate, seed+k, 8):
                    den = pw[o][:, a].sum(1)
                    gain = (real[ntr:][:, :, a].sum(2)+.5)/(den+.5)
                    outputs = []
                    for sample in (real, rp):
                        dec = []
                        for subset in (b, c):
                            z = axial_decoder(anchor, subset, sample, pw[o], axis)
                            weights = valid[train_i]
                            if sample is real:
                                eligible = valid[test_i, ::2]
                                raw_angle = z[ntr:, ::2, 0][eligible]
                                correct = abs(wrap(raw_angle - o*np.pi/4, np.pi)) < np.pi/8
                                spike_count = real[ntr:, ::2][:,:,subset].sum(2)[eligible]
                                diagnostics[contrast].append((correct.mean(), spike_count.mean(),
                                                              np.mean(spike_count==0)))
                            ref = .5*np.angle((np.exp(2j*z[:ntr, :, 0])*weights).sum(0))
                            z = z[ntr:]
                            z[:, :, 0] = wrap(z[:, :, 0]-ref, np.pi)
                            dec.append(z)
                        outputs.append(dec)
                    for state, state_mask in states.items():
                        m = state_mask[test_i]
                        if np.any(m):
                            obs, rep = [[z[m] for z in pair] for pair in outputs]
                            allen_stats(store, obs, rep, gain[m], valid[test_i][m], rng,
                                        (contrast, state, o, k))
    # Equal orientation and fold weights. Splits reuse spikes and carry no replication weight.
    pooled = defaultdict(list)
    for (contrast, state, o, k, h, control), records in store.items():
        ns, us, cs = [np.asarray(v) for v in zip(*records)]
        for q in range(6):
            keep = ns[:, q] >= 2
            if np.any(keep):
                pooled[contrast, state, h, control, q].append(
                    (ns[keep, q].mean(), us[keep, q].mean(), cs[keep, q].mean(0)))
    rows = []
    for (contrast, state, h, control, q), values in pooled.items():
        ns, us, cs = [np.asarray(v) for v in zip(*values)]
        rows.append(dict(session=sid, W_ms=20, lag_ms=h, contrast=contrast, state=state,
                         control=control, q=q, mean_u=us.mean(), pairs_per_split=ns.sum(),
                         orientation_fold_cells=len(ns), axial_rad2=cs[:, 0].mean(),
                         fisher_vector=cs[:, 1].mean(), fisher_axis=cs[:, 2].mean()))
    return "allen", rows, dict(session=sid, units=len(cells), trials=len(raw),
                               valid_regular_bins=int(valid[:, ::2].sum()),
                               trials_by_state={s:int(m.sum()) for s,m in states.items()}, seed=seed,
                               decoder_validation={str(k):dict(zip(("four_way_accuracy","mean_split_count",
                                   "empty_fraction"),np.mean(v,axis=0))) for k,v in diagnostics.items()})


def segments(t, xy, intervals):
    chunks = []
    for a, b in intervals:
        ids = np.flatnonzero((t >= a+.005-1e-8) & (t <= b-.005+1e-8) & np.isfinite(xy).all(1))
        for chunk in np.split(ids, np.flatnonzero(~np.isclose(np.diff(t[ids]), .01, atol=1e-6))+1):
            if len(chunk) >= 32:
                chunks.append(chunk[:len(chunk)//4*4])
    return chunks


def micro_counts(spikes, t):
    edges = np.r_[t-.005, t[-1]+.005]
    counts = np.zeros((len(t), len(spikes)), np.int16)
    for i, st in enumerate(spikes):
        lo, hi = np.searchsorted(st, edges[[0, -1]])
        bins = np.searchsorted(edges, st[lo:hi], side="right")-1
        counts[:, i] = np.bincount(bins, minlength=len(t))
    return counts


def torus_decoder(cnt, maps):
    """Exp 2A posterior first moments, using sparse spike counts and float32 chunks."""
    lam = np.ascontiguousarray(maps.reshape(len(maps), 576)*.04, dtype=np.float32).clip(1e-8)
    loglam, total = np.log(lam), lam.sum(0)
    phase = (np.arange(24)+.5)*2*np.pi/24
    a,b = np.meshgrid(phase, phase, indexing="ij")
    design = np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], -1).reshape(576, 4).astype(np.float32)
    out = np.empty((len(cnt), 2), np.float32)
    # All zero- and one-spike observations have just 1+N possible posteriors.
    def angle(ll):
        ll -= ll.max(1, keepdims=True)
        m = np.exp(ll, out=ll) @ design
        return np.arctan2(m[:, 1::2], m[:, ::2])
    trivial = angle(np.vstack([-total, loglam-total]))
    for start in range(0, len(cnt), 4096):
        cc = cnt[start:start+4096]
        dest = out[start:start+len(cc)]
        n = cc.sum(1)
        dest[n == 0] = trivial[0]
        single = n == 1
        dest[single] = trivial[1 + cc[single].argmax(1)]
        many = n > 1
        if many.any():
            dest[many] = angle(csr_matrix(cc[many], dtype=np.float32) @ loglam - total)
    return out


def mec_stats(store, epoch, split, h, state, control, q, u, db, dc):
    # Pool sufficient statistics across contiguous segments before centering.
    for level in range(6):
        sel = slice(None) if level == 0 else q == level
        b, c = db[sel], dc[sel]
        if len(b):
            stats = np.r_[len(b), u[sel].sum(), b.sum(0), c.sum(0), np.sum(b*c)/2]
            store[epoch, split, h, state, control, level] += stats


def mec(task):
    archive, record, member, txt, mod, seed = task
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(archive) as zf:
        epochs = {e["name"]: e["intervals"] for e in gardner.parse_sessions_txt(zf.read(txt).decode())}
        with np.load(io.BytesIO(zf.read(member)), allow_pickle=True) as z:
            t, xy = z["t"], np.column_stack([z["x"], z["y"]])
            sp = z[mod].item()
    spikes = [np.asarray(sp[i]) for i in sorted(sp)]
    of = segments(t, xy, epochs["open_field_1"])
    mid = sum(map(len, of))//8*4
    train, held = [], []
    for ids in of:
        n = min(mid, len(ids))
        if n:
            train.append(ids[:n])
        if n < len(ids):
            held.append(ids[n:])
        mid -= n
    def speed(p):
        return np.linalg.norm(np.gradient(p, .01, axis=0), axis=1)
    ptr = np.concatenate([xy[g].reshape(-1,4,2).mean(1) for g in train])
    ctr = np.vstack([micro_counts(spikes, t[g]).reshape(-1,4,len(spikes)).sum(1) for g in train])
    strn = np.concatenate([speed(xy[g]).reshape(-1,4).mean(1) for g in train])
    lam, angle, basis, inv = gardner.estimate_lattice_and_spacing(*ptr.T, ctr, .04)
    phases = 2*np.pi*((ptr @ inv.T) % 1.)
    maps = gardner.fit_torus_maps_periodic(*phases.T, ctr, .04)
    epoch_groups = {"open_field_1":held}
    if "sleep_box_1" in epochs:
        epoch_groups["sleep_box_1"] = segments(t, xy, epochs["sleep_box_1"])
    store = defaultdict(lambda:np.zeros(7))
    meta = dict(recording=record, module=mod, cells=len(spikes), lattice_m=lam,
                theta_rad=angle, train_bins=len(ptr), sleep_box_1_available="sleep_box_1" in epochs,
                seed=seed, epochs={})
    for epoch, groups in epoch_groups.items():
        # Each segment contributes all regular origins. 10/20-ms offsets supply the off-grid lags.
        prepared = []
        for g in groups:
            p = xy[g]
            fine = micro_counts(spikes, t[g])
            win = windows(fine, 4)
            index = np.flatnonzero(np.arange(len(win)) % 4 != 3)
            data = win[index]
            del win
            origin = np.arange(0, len(fine)-3, 4)
            movement = np.r_[0, np.cumsum(np.any(np.diff(p, axis=0) != 0, axis=1))]
            pos = windows(p, 4)/4
            replay = expected = None
            if epoch == "open_field_1":
                # Conditional mean per 10-ms cell. Draw once and sum, including overlapping windows.
                mu = gardner.compute_pos_speed_expected_rate(*ptr.T, strn, ctr, .04, *p.T, speed(p))/4
                expected = mu.reshape(-1,4,len(spikes)).sum(1).astype(np.float32)
                replay = windows(rng.poisson(mu).astype(np.int16), 4)[index]
                del mu
            prepared.append((index, origin, movement, pos, data, replay, expected))
        meta["epochs"][epoch] = dict(origins=sum(len(v[1]) for v in prepared),
                                     segments=len(prepared))
        for split, (a,b,c) in enumerate(partitions(ctr.mean(0), seed, 4)):
            a_counts = np.concatenate([v[4][v[0].searchsorted(v[1])][:, a].sum(1) for v in prepared])
            den = (np.concatenate([v[-1][:, a].sum(1) for v in prepared])
                   if epoch == "open_field_1" else a_counts.mean())
            gain = (a_counts+.5)/(den+.5)
            ranks = quintile(gain, rng)
            still_ranks = np.zeros_like(ranks)
            if epoch == "sleep_box_1":
                zero = []
                for _, origin, movement, *rest in prepared:
                    ok = origin + max(LAGS)//10 + 3 < len(movement)
                    s = origin[ok]
                    ok[ok] = movement[s+max(LAGS)//10+3] == movement[s]
                    zero.append(ok)
                still = np.concatenate(zero)
                still_ranks[still] = quintile(gain[still], rng)
            cursor = 0
            for index, origin, movement, pos, data, replay, expected in prepared:
                u, q = gain[cursor:cursor+len(origin)], ranks[cursor:cursor+len(origin)]
                zq = still_ranks[cursor:cursor+len(origin)]
                cursor += len(origin)
                for control, sample in (("observed", data), ("path_replay", replay)):
                    if sample is None:
                        continue
                    pb, pc = [torus_decoder(sample[:, i], maps[i]) for i in (b,c)]
                    for h in LAGS:
                        j = h//10
                        s = origin[origin+max(LAGS)//10 < len(pos)]
                        ends, starts = index.searchsorted(s+j), index.searchsorted(s)
                        drift = (pos[s+j]-pos[s])*100 if epoch == "open_field_1" else 0.
                        db, dc = [wrap(y[ends]-y[starts], 2*np.pi) @ (basis.T*100/(2*np.pi)) - drift
                                  for y in (pb,pc)]
                        states = [("all", slice(None), q)]
                        if epoch == "sleep_box_1":
                            states.append(("tracked_zero", zq[:len(s)] > 0, zq))
                        for state, select, labels in states:
                            mec_stats(store, epoch, split, h, state, control, labels[:len(s)][select],
                                      u[:len(s)][select], db[select], dc[select])
    pool = defaultdict(list)
    for (epoch, split, h, state, control, q), stats in store.items():
        n, su, bx, by, cx, cy, prod = stats
        if n >= 2:
            pool[epoch, h, state, q, control].append((n, su/n, prod/n-(bx*cx+by*cy)/(2*n*n)))
    rows = []
    for (epoch, h, state, q, ctl), vals in pool.items():
        if ctl != "observed":
            continue
        n,u,obs = np.mean(vals, axis=0)
        rep = pool.get((epoch, h, state, q, "path_replay"))
        baseline = np.mean(rep, axis=0)[2] if rep else None
        rows.append(dict(recording=record,module=mod,epoch=epoch,state=state,W_ms=40,lag_ms=h,q=q,
                         splits=len(vals),mean_u=u,pairs_per_split=n,observed_cm2=obs,replay_cm2=baseline,
                         excess_cm2=obs-baseline if rep else None))
    return "gardner", rows, meta


def curve_summary(curve):
    by_h = dict(curve)
    peak = max(by_h, key=by_h.get)
    return dict(peak_sampled_ms=peak, peak_value=by_h[peak], at40=by_h[40],
                at120=by_h[120], at240=by_h[240],
                ratio240_120=by_h[240]/by_h[120] if by_h[120] else None)


def across_units(values):
    x = np.asarray(values)
    return dict(n=len(x), mean=x.mean(), minimum=x.min(), maximum=x.max(),
                se=x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else None,
                positive=int((x>0).sum()))


def real_summary(rows):
    # Each session contributes one matched difference. Only complete
    # four-orientation x two-fold comparisons enter the standardized means.
    indexed = {(r["session"],r["state"],r["contrast"],r["control"],r["q"],r["lag_ms"]): r
               for r in rows["allen"] if r["orientation_fold_cells"] == 8}
    allen_curves = defaultdict(list)
    nulls = defaultdict(dict)
    for (sid,state,c,ctl,q,h), r in indexed.items():
        if q != 0:
            continue
        for metric in ("axial_rad2","fisher_vector","fisher_axis"):
            for effect, k1, k2 in (
                    ("Q5_minus_Q1",(sid,state,c,ctl,5,h),(sid,state,c,ctl,1,h)),
                    ("high_minus_low",(sid,state,.8,ctl,0,h),(sid,state,.1,ctl,0,h))):
                if effect == "high_minus_low" and c != .8:
                    continue
                if k1 in indexed and k2 in indexed:
                    val = indexed[k1][metric] - indexed[k2][metric]
                    condition = c if effect == "Q5_minus_Q1" else "0.8-0.1"
                    allen_curves[state,condition,ctl,h,metric,effect].append(val)
            if ctl == "psth_replay":
                nulls[state,c,metric].setdefault(sid,{})[h] = r[metric]
    allen_out = [dict(state=s,contrast=c,control=ctl,lag_ms=h,metric=m,effect=e,**across_units(v))
                 for (s,c,ctl,h,m,e),v in allen_curves.items()]
    null_out = []
    for (s,c,m), by_sid in nulls.items():
        x = np.array([[v[h] for h in LAGS] for v in by_sid.values() if len(v)==len(LAGS)])
        if len(x):
            stat = abs(x.mean(0)).max()
            signs = np.array(list(product((-1,1),repeat=len(x))))
            perm = abs(signs@x/len(x)).max(1)
            null_out.append(dict(state=s,contrast=c,metric=m,sessions=len(x),max_abs_mean=stat,
                                 max_curve_signflip_p=np.mean(perm>=stat-1e-12)))
    cells = defaultdict(list)
    for r in rows["gardner"]:
        rat = r["recording"].split("_")[1]
        v = r["excess_cm2"] if r["epoch"] == "open_field_1" else r["observed_cm2"]
        cells[r["epoch"],r["state"],r["q"],r["lag_ms"],rat].append(v)
    pooled = defaultdict(list)
    for (epoch,state,q,h,rat), v in cells.items():
        pooled[epoch,state,q,h].append(np.mean(v))
        if q == 5:
            pooled[epoch,state,"Q5_minus_Q1",h].append(np.mean(v)-np.mean(cells[epoch,state,1,h,rat]))
    rats = [dict(epoch=ep,state=s,q=q,lag_ms=h,**across_units(v)) for (ep,s,q,h),v in pooled.items()]
    return dict(allen_comparisons=allen_out,allen_replay_omnibus=null_out,gardner_equal_rat=rats)


def summarize(rows):
    synthetic_checks = []
    for mech, rate in product(MECHANISMS, (28., 2.8)):
        for w in (20, 40):
            for mode in ("known_u", "A_quintile"):
                subset = [r for r in rows["synthetic"] if r["mechanism"] == mech and r["W_ms"] == w
                          and r["nominal_hz"] == rate and r["gain_group"] == mode and r["control"] == "latent_spikes"]
                if not subset:
                    continue
                obs = {(r["q"],r["lag_ms"]):r["decoded"] for r in subset}
                expected = {(r["q"],r["lag_ms"]):r["exact"] for r in subset}
                # Compare shape after a single global scale, keeping gain dependence identifiable.
                x, y = np.array(list(expected.values())), np.array(list(obs.values()))
                scale = np.dot(x,y)/np.dot(x,x)
                candidate_scores = {}
                for readout in ("decoded","likelihood_rad2","fisher_tangent"):
                    vals = np.array([r[readout] for r in subset])
                    fit = np.array([r["lag_ms"] in (10,40,80,120,200) for r in subset])
                    errors = {}
                    for m, col in zip(MECHANISMS,("clock_prediction","precision_prediction","sweep_prediction")):
                        pred = np.array([r[col] for r in subset])
                        slope = max(0.,np.dot(pred[fit], vals[fit])/np.dot(pred[fit],pred[fit]))
                        errors[m] = np.linalg.norm(vals[~fit]-slope*pred[~fit])/np.linalg.norm(vals[~fit])
                    candidate_scores[readout] = dict(winner=min(errors,key=errors.get), held_lag_errors=errors)
                checks = dict(short_q5_minus_q1=obs[5,20]-obs[1,20],
                              long_q5_over_q1=obs[5,240]/obs[1,240],
                              late_q5_over_120=obs[5,240]/obs[5,120],
                              early_fraction_q1=obs[1,20]/obs[1,240],
                              early_fraction_q5=obs[5,20]/obs[5,240],
                              q5_peak_ms=max(LAGS, key=lambda h:obs[5,h]),
                              scale=scale, relative_shape_rmse=np.linalg.norm(y-scale*x)/np.linalg.norm(y),
                              matched_template_scores=candidate_scores)
                if mech == MECHANISMS[0]:
                    passed = (checks["early_fraction_q5"] < checks["early_fraction_q1"]
                              and checks["short_q5_minus_q1"] < 0 and
                              abs(checks["long_q5_over_q1"]-expected[5,240]/expected[1,240])<.25)
                elif mech == MECHANISMS[1]:
                    passed = checks["long_q5_over_q1"] < .8 and abs(checks["early_fraction_q5"]-checks["early_fraction_q1"]) < .12
                else:
                    passed = (60 <= checks["q5_peak_ms"] <= 120 and checks["late_q5_over_120"] < 1
                              and max(obs[5,h] for h in LAGS) > max(obs[1,h] for h in LAGS))
                synthetic_checks.append(dict(mechanism=mech,nominal_hz=rate,W_ms=w,gain_group=mode,
                                             signature=bool(passed),**checks))
    curves = defaultdict(list)
    for r in rows["gardner"]:
        val = r["excess_cm2"] if r["epoch"] == "open_field_1" else r["observed_cm2"]
        curves[r["recording"],r["module"],r["epoch"],r["state"],r["q"]].append((r["lag_ms"],val))
    peaks = [dict(recording=k[0],module=k[1],epoch=k[2],state=k[3],q=k[4],**curve_summary(v))
             for k,v in curves.items() if len(v) == len(LAGS)]
    return dict(synthetic_checks=synthetic_checks,gardner_curves=peaks,**real_summary(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allen-dir", type=Path, default=ROOT/"data/allen")
    parser.add_argument("--zip-path", type=Path, default=ROOT/"data/gardner_grid.zip")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=15051)
    parser.add_argument("--arms", choices=["synthetic","allen","gardner"], nargs="+",
                        default=["synthetic","allen","gardner"])
    args = parser.parse_args()
    start = time.monotonic()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if "gardner" in args.arms:
        for i, ((rec, member, txt), n) in enumerate(zip(gardner.RECORDINGS, (2,3,3,1))):
            for j in range(1,n+1):
                jobs.append((mec,(args.zip_path,rec,member,txt,f"spikes_mod{j}",args.seed+100*i+j)))
    if "allen" in args.arms:
        jobs.extend((allen,(args.allen_dir/f"session_{sid}.nwb",sid,args.seed+sid)) for sid in SESSIONS)
    if "synthetic" in args.arms:
        for j, rate in enumerate((28., 2.8)):
            jobs.extend((synthetic,(i,args.seed+2000+500*j+i,rate)) for i in range(3))
    rows, meta = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as ex:
        futures = {ex.submit(fn, arg):arg for fn,arg in jobs}
        for fut in as_completed(futures):
            arm, data, info = fut.result()
            rows[arm].extend(data)
            meta[arm].append(info)
            print(arm,info,round(time.monotonic()-start,1),flush=True)
    names = dict(synthetic="synthetic_triad", allen="allen_visp_lag_curves", gardner="gardner_mec_lag_curves")
    for arm in args.arms:
        data = rows[arm]
        data.sort(key=lambda r:tuple(r.get(k, "") for k in
                  ("recording","module","epoch","session","mechanism","nominal_hz","W_ms","gain_group",
                   "contrast","state","control","q","lag_ms")))
        path = out/f"exp5_{names[arm]}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(path)
    verification = verify_kernels(args.seed)
    result = dict(seed=args.seed, workers=args.workers, lags_ms=LAGS, arms=args.arms, inventory=meta,
                  verification=verification,
                  summary=summarize(rows), elapsed_s=round(time.monotonic()-start,2))
    tmp = out/"exp5_lag_triad_results.json.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(out/"exp5_lag_triad_results.json")


if __name__ == "__main__":
    main()
