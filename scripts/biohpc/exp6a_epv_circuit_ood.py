#!/usr/bin/env python3
"""Driven E/PV rings, implicit contrast sensitivities, and held-out Poisson ROC.

Run with Python 3 and NumPy >=1.23. See --help for output and seed options.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


N = 128
THETA = 2 * np.pi * np.arange(N) / N
B = np.column_stack((np.ones(N), np.cos(THETA), np.sin(THETA)))
CONTRASTS = np.geomspace(0.1, 10, 8)
TRIALS = 400
EXPOSURE = 4.0  # expected counts per unit per unit stationary rate
DARK = 0.001  # spontaneous counts per observed cell per window
PANELS = ("mean", "rms", "joint")
CLASSES = ("valid", "plaid", "opposite", "harmonic3", "noise")
METRICS = ("epv", "raw_e", "entropy", "one_minus_max", "one_minus_R1",
           "harmonic_epv", "raw_harmonic_e")
MODELS = ("linear", "linear_recurrent_only", "quadratic", "ssn")
J = np.array([0.5, 0.5, 0.5])
SSN_W = np.array([[1., -1.4], [1.4, -1.2]])
SSN_KERNEL = np.array([1., 0.7, 0.7])
TOL = 1e-10


def make_inputs(rng):
    valid = 1 + np.cos(THETA)
    # A uniformly permuted histogram is exchangeable, with flat expected
    # non-DC spectrum. Each trial gets an independent spatial noise pattern.
    noise = np.stack([rng.permutation(valid) for _ in range(TRIALS)])
    raw = dict(valid=valid, plaid=(valid + np.roll(valid, N // 4)) / 2,
               opposite=np.ones(N), harmonic3=1 + np.cos(3 * THETA), noise=noise)
    result = {}
    for panel in PANELS:
        for name, original in raw.items():
            f = np.atleast_2d(original)
            if name in ("plaid", "opposite") and panel == "rms":
                f = f * np.sqrt(1.5 / np.mean(f**2))
            if panel == "joint" and name == "opposite":
                # Two narrower squared-cosine bumps, centered pi apart.
                f = np.atleast_2d(1 + np.cos(2 * THETA))
            if panel == "joint" and name == "plaid":
                f = 1 + (f - 1) * np.sqrt(2)
            if panel != "rms":
                np.testing.assert_allclose(f.mean(1), 1, atol=1e-13)
            if panel != "mean":
                np.testing.assert_allclose(np.mean(f**2, axis=1), 1.5, atol=1e-13)
            result[panel, name] = f
    np.testing.assert_allclose(result["joint", "plaid"][0], np.roll(valid, N//8), atol=1e-14)
    np.testing.assert_allclose((valid + np.roll(valid, N//2))/2, 1, atol=1e-14)
    return result


class Ring:
    """Exact finite-rank convolution. Coordinates x contain recurrent currents."""

    def __init__(self, model, baseline=1.):
        self.ssn = model == "ssn"
        self.pf = 0. if model == "linear_recurrent_only" else 1.
        self.q = 2 if model == "quadratic" or self.ssn else 1
        self.baseline = baseline
        self.pb = B if self.ssn else np.ones((1, 1))
        self.size = 3 + self.pb.shape[1]
        if self.ssn:
            self.w = np.kron(SSN_W, np.diag(SSN_KERNEL))
        else:
            self.w = np.zeros((4, 4))
            self.w[:3, :3] = np.diag(J)
            self.w[3, 0] = 1.  # w_PE

    def evaluate(self, f, c, x):
        """Return recurrence, rates, analytic moment derivatives in (x,c)."""
        fp = 0.65 * f if self.ssn else self.pf * np.maximum(f, 0).mean(1, keepdims=True)
        ue = c*f + x[:, :3] @ B.T
        up = c*fp + x[:, 3:] @ self.pb.T
        e, p = np.maximum(ue, 0), np.maximum(up, 0)
        rp = p**self.q
        dp = (up > 0) if self.q == 1 else 2*p
        den = 1. if self.ssn else self.baseline + rp
        re = e**2 / den
        de = 2*e / den
        moments = np.column_stack((re @ B/N, rp @ self.pb/len(self.pb)))
        dm = np.zeros((len(f), self.size, self.size + 1))
        dm[:, :3, :3] = (B.T/N) @ (de[:, :, None]*B)
        dm[:, 3:, 3:-1] = (self.pb.T/len(self.pb)) @ (dp[:, :, None]*self.pb)
        direct = de*f
        if not self.ssn:
            cross = -re * dp / den
            dm[:, :3, 3] = cross @ B/N
            direct = direct + cross*fp
        dm[:, :3, -1] = direct @ B/N
        dm[:, 3:, -1] = (dp*fp) @ self.pb/len(self.pb)
        return moments @ self.w.T, self.w @ dm, (ue, up, re, rp), dm

    def solve(self, f, c, x=None):
        if x is None:
            x = np.zeros((len(f), self.size))
        eye = np.eye(self.size)
        for _ in range(80):
            target, deriv, rates, dm = self.evaluate(f, c, x)
            err = target - x
            norm = np.max(abs(err), axis=1)
            a = eye - deriv[:, :, :-1]
            if norm.max() < TOL:
                break
            step = np.linalg.solve(a, err[:, :, None])[:, :, 0]
            # Per-pattern backtracking allows rectification boundaries.
            trial = x + step
            for _ in range(24):
                value = self.evaluate(f, c, trial)[0]
                bad = np.max(abs(value-trial), axis=1) > np.maximum(norm, TOL)
                if not np.any(bad):
                    break
                step[bad] *= 0.5
                trial[bad] = x[bad] + step[bad]
            x = trial
        else:
            raise RuntimeError(f"Steady-state Newton solve failed at contrast {c}")
        dx = np.linalg.solve(a, deriv[:, :, -1:])[:, :, 0]
        tangent = np.column_stack((dx, np.ones(len(f))))
        slopes = (dm @ tangent[:, :, None])[:, :, 0]
        # tau_E=1, tau_P=1/2. Orthogonal residual current modes decay at
        # their leak eigenvalues. Freeze I to test the isolated E block.
        speed = np.array([1.]*3 + [2.]*(self.size-3))
        eig = np.linalg.eigvals(-speed[None, :, None]*a).real.max(axis=1)
        eig_e = np.linalg.eigvals(-a[:, :3, :3]).real.max(axis=1)
        if np.any(eig >= 0):
            raise RuntimeError(f"Unstable equilibrium at contrast {c}")
        return x, rates, slopes, dx, (norm.max(), max(-1., eig.max()), max(-1., eig_e.max()))


def summarize(ring, f, c, rates, slopes, dx, checks):
    ue, up, re, rp = rates
    em, pm = re.mean(1), rp.mean(1)
    e1 = re @ B[:, 1:]/N
    r1 = np.linalg.norm(e1, axis=1)
    alpha = c*(slopes[:, 0]/em - slopes[:, 3]/pm)
    # Mean of per-pattern derivatives of log ratios for spatial noise.
    def avg(x):
        return float(np.mean(x))

    def harmonic_alpha(z, dz, p, dp):
        power = np.sum(z*z, axis=1)
        if np.any(power < 1e-24):
            return None
        return avg(c*(np.sum(z*dz, axis=1)/power - dp/p))

    u1 = ue @ B[:, 1:]/N
    du1 = f @ B[:, 1:]/N + dx[:, 1:3]/2
    # The k=0 current coordinate has unit normalization in both PV bases.
    dup = dx[:, 3] + (0.65*f.mean(1) if ring.ssn else ring.pf*np.maximum(f, 0).mean(1))
    due = f + dx[:, :3] @ B.T
    peak = np.argmax(ue, axis=1)
    idx = np.arange(len(f))
    return dict(mean_e=avg(em), mean_pv=avg(pm), rate_ratio=avg(em/pm),
                mean_log_rate_ratio=avg(np.log(em/pm)), alpha_rate=avg(alpha),
                harmonic_rate_ratio=avg(2*r1/pm),
                alpha_harmonic_rate=harmonic_alpha(e1, slopes[:, 1:3], pm, slopes[:, 3]),
                current_harmonic_ratio=avg(2*np.linalg.norm(u1, axis=1)/up.mean(1)),
                alpha_current_harmonic=harmonic_alpha(u1, du1, up.mean(1), dup),
                current_peak_ratio=avg(ue[idx, peak]/up.mean(1)),
                alpha_current_peak=avg(c*(due[idx, peak]/ue[idx, peak]-dup/up.mean(1))),
                residual=checks[0], max_eigen_real=checks[1], max_e_only_eigen_real=checks[2])


def poisson_templates(valid_rates):
    # Shape (contrast, Fourier bin). All orientations have the same total.
    lam = EXPOSURE * np.stack(valid_rates) + DARK
    return np.fft.rfft(np.log(lam)).conj(), lam.sum(axis=1)


def scores(rng, re, pv, decoder):
    counts = rng.poisson(np.broadcast_to(EXPOSURE*re + DARK, (TRIALS, N)))
    shifts = rng.integers(N, size=(TRIALS, 1))
    counts = np.take_along_axis(counts, (np.arange(N)-shifts) % N, axis=1)
    # Superposition of 128 independent equal-exposure PV observations.
    pc = rng.poisson(N*(EXPOSURE*pv + DARK), size=TRIALS)
    ec = counts.sum(1)
    spectrum = np.fft.rfft(counts)
    mag = abs(spectrum[:, 1])
    # Flat priors over ID contrasts and circular shifts. Marginalize c.
    log_ft, totals = decoder
    ll = np.fft.irfft(spectrum[:, None, :] * log_ft, n=N) - totals[None, :, None]
    logp = np.logaddexp.reduce(ll, axis=1)
    logp -= logp.max(1, keepdims=True)
    weights = np.exp(logp)
    z = weights.sum(1)
    entropy = np.log(z) - np.sum(weights*logp, axis=1)/z
    weights[np.arange(TRIALS), np.argmax(weights, axis=1)] = 0
    one_minus_max = weights.sum(1)/z
    loge = np.log(ec + 0.5)
    logpvr = np.log(pc + 0.5)
    logharm = np.log(2*mag + 0.5)
    return np.stack((logpvr-loge, -loge+np.log(N*EXPOSURE), entropy, one_minus_max,
                     1-mag/np.maximum(ec, 1), logpvr-logharm,
                     -logharm+np.log(N*EXPOSURE)), axis=1)


def auc(id_scores, ood_scores):
    ordered = np.sort(id_scores)
    lo = np.searchsorted(ordered, ood_scores, side="left")
    hi = np.searchsorted(ordered, ood_scores, side="right")
    return float(np.mean(lo+hi)/(2*len(ordered)))


def calibrate(scores_id, tie):
    """Lexicographic cutoff with one independent uniform mark per trial."""
    k = int(np.ceil(0.95*len(scores_id)))-1
    order = np.lexsort((tie, scores_id), axis=0)
    cols = np.arange(scores_id.shape[1])
    return scores_id[order[k], cols], tie[order[k], cols]


def positive(values, tie, cut, tie_cut):
    return (values > cut) | ((values == cut) & (tie > tie_cut))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def solve_path(ring, f):
    x = None
    path = []
    for c in CONTRASTS:
        x, rates, slopes, dx, checks = ring.solve(f, c, x)
        row = summarize(ring, f, c, rates, slopes, dx, checks)
        row.update(contrast=c, input_mean=c*f.mean(), input_mean_square=c**2*np.mean(f**2),
                   input_rectified_mean=c*np.maximum(f, 0).mean())
        path.append((row, rates[2], rates[3].mean(1)))
    return path


def reduced_can(f, c, q):
    """Implicit one-population CAN and its analytic directional derivative."""
    h = c*f.copy()
    for _ in range(500):
        a = np.maximum(h, 0)
        den = 1 + np.mean(a**q)
        rr = a**2/den
        target = c*f + B @ (J*(rr @ B/N))
        if max(abs(h-target)) < 1e-13:
            break
        h = target
    else:
        raise RuntimeError("Reduced CAN failed to converge")
    dden = q*(a>0)*a**(q-1)/N
    dr = np.diag(2*a/den) - np.outer(rr/den, dden)
    # Woodbury reduction of (I-W dr) h' = f to three coordinates.
    proj = J[:, None] * (B.T @ dr)/N
    dh = f + B @ np.linalg.solve(np.eye(3)-proj@B, proj@f)
    pool = den-1
    ratio = rr.mean()/pool
    alpha = c*((dr@dh).mean()/rr.mean() - (dden@dh)/pool)
    return ratio, alpha


def spectral_ratio(f, j=0.5):
    """Linear current resonance, half-wave E square, square-then-pool PV."""
    proj = 2*(f @ B[:, 1:]/N) @ B[:, 1:].T
    u = proj/(1-j)
    ratio = np.mean(np.maximum(u, 0)**2, axis=1)/np.mean(f**2, axis=1)
    exact = np.mean(proj**2, axis=1)/(2*(1-j)**2*np.mean(f**2, axis=1))
    np.testing.assert_allclose(ratio, exact, atol=1e-13)
    return ratio


def check_dynamics(ring, f, c):
    """Independent full-current Euler trajectory from silence, without Newton."""
    ue = np.zeros(N)
    up = np.zeros(N if ring.ssn else 1)
    kernel = 1 + (0.7 if ring.ssn else 1.)*np.cos(THETA)
    ft = np.fft.rfft(kernel)/N
    fp = 0.65*f if ring.ssn else ring.pf*np.maximum(f, 0).mean()
    for _ in range(8000):
        rp = np.maximum(up, 0)**ring.q
        re = np.maximum(ue, 0)**2
        if not ring.ssn:
            re /= 1 + rp
        ke = np.fft.irfft(ft*np.fft.rfft(re), n=N)
        if ring.ssn:
            kp = np.fft.irfft(ft*np.fft.rfft(rp), n=N)
            e_target = c*f + SSN_W[0, 0]*ke + SSN_W[0, 1]*kp
            p_target = c*fp + SSN_W[1, 0]*ke + SSN_W[1, 1]*kp
        else:
            e_target = c*f + 0.5*ke
            p_target = c*fp + re.mean()
        du, dp = e_target-ue, p_target-up
        if max(np.max(abs(du)), np.max(abs(dp))) < 1e-9:
            break
        ue += 0.02*du
        up += 0.04*dp
    _, (ref_e, ref_p, _, _), _, _, _ = ring.solve(f[None, :], c)
    err = max(np.max(abs(ref_e-ue)), np.max(abs(ref_p-up)))
    np.testing.assert_allclose(err, 0, atol=1e-7)
    return err


def projected_linear(f, c):
    """Zero-baseline q=1 circuit with fundamental-only E afferents."""
    drive = c*2*(f @ B[:, 1:]/N) @ B[:, 1:].T
    background = c*np.maximum(f, 0).mean(1)
    r = np.zeros_like(f)
    for _ in range(200):
        p = background + r.mean(1)
        u = drive + ((r @ B/N)*J) @ B.T
        target = np.maximum(u, 0)**2/p[:, None]
        if np.max(abs(target-r)) < 1e-12:
            return r.mean(1), p
        r = 0.5*(target+r)
    raise RuntimeError("Projected q=1 control did not converge")


def projected_spikes(inputs, rng, degree):
    """Same trial budget and ratio estimator on the sufficient architecture."""
    def draw(f):
        if degree == 2:
            proj = 2*(f @ B[:, 1:]/N) @ B[:, 1:].T
            er = np.mean(np.maximum(proj/0.5, 0)**2, axis=1)
            pr = np.mean(f**2, axis=1)
        else:
            er, pr = projected_linear(f, 1.)
            for c in (0.1, 10.):
                e, p = projected_linear(f, c)
                np.testing.assert_allclose(e/p, er/pr, atol=1e-10)
        values = []
        for c in CONTRASTS:
            e = rng.poisson(N*(EXPOSURE*c**degree*er + DARK), TRIALS)
            p = rng.poisson(N*(EXPOSURE*c**degree*pr + DARK), TRIALS)
            values.extend(np.log(p+0.5)-np.log(e+0.5))
        return np.array(values)[:, None]

    val = draw(inputs["joint", "valid"])
    cut, tie_cut = calibrate(val, rng.random(val.shape))
    test = {name: draw(inputs["joint", name]) for name in CLASSES}
    return {name: dict(positive_fraction=positive(v, rng.random(v.shape), cut, tie_cut).mean(),
                       auroc=auc(test["valid"][:, 0], v[:, 0])) for name, v in test.items()}


def persistent_bump(inputs):
    """A true continuous-attractor control. Probe the memory branch with DC."""
    kernel = (1 + np.cos(THETA[:, None]-THETA))**2/(1.5*N)
    weight = 2*kernel
    h = 1 + 0.8*np.cos(THETA)
    for _ in range(150):
        h = kernel @ (h*h)/np.mean(h*h)
    g = 4*np.mean(h*h)
    mass = (g + np.sqrt(g*g-4))/2
    u = 2*mass*h
    e = u*u/(1+mass*mass)
    np.testing.assert_allclose(weight@e, u, atol=1e-12)
    # A sub-grid translation also gives an exact stationary bump.
    freq = np.arange(N//2+1)
    shifted = np.fft.irfft(np.fft.rfft(u)*np.exp(-0.017j*freq), n=N)
    np.testing.assert_allclose(weight@(shifted**2/(1+mass**2)), shifted, atol=1e-12)
    de = 2*u/(1+mass*mass)
    dp = -2*mass*e/(1+mass*mass)
    jac = np.empty((N+1, N+1))
    jac[:-1, :-1] = weight*de - np.eye(N)
    jac[:-1, -1] = weight@dp
    jac[-1, :-1] = 2*de/N
    jac[-1, -1] = 2*(dp.mean()-1)
    eigen = np.sort(np.linalg.eigvals(jac).real)
    assert abs(eigen[-1]) < 1e-10 and eigen[-2] < -0.01
    responses = {}
    for name, f in (("valid", inputs["mean", "valid"][0]), ("dc", np.ones(N))):
        ue, up = u.copy(), mass
        series = []
        for c in CONTRASTS:
            for _ in range(18000):
                r = np.maximum(ue, 0)**2/(1+up**2)
                du = -ue + weight@r + c*f
                dv = -up + r.mean() + c*f.mean()
                if max(abs(dv), np.max(abs(du))) < 1e-9:
                    break
                ue += 0.04*du
                up += 0.08*dv
            else:
                raise RuntimeError("Persistent branch failed to settle")
            series.append(dict(c=c, rate_ratio=r.mean()/up**2,
                               harmonic_ratio=2*np.linalg.norm(r@B[:, 1:]/N)/up**2))
        responses[name] = series
    return dict(unforced_mass=mass, neutral_eigenvalue=eigen[-1],
                next_eigenvalue=eigen[-2], driven_from_bump=responses)


def verify(inputs):
    f = inputs["joint", "valid"]
    step = 1e-5
    worst = dynamics_error = 0.
    probes = {}
    for model in MODELS:
        ring = Ring(model)
        probes[model] = []
        for c in (0.0001, 1000.):
            _, rates, slopes, dx, checks = ring.solve(f, c)
            probes[model].append(dict(c=c, alpha=summarize(ring, f, c, rates, slopes, dx, checks)["alpha_rate"]))
        dynamics_error = max(dynamics_error, check_dynamics(ring, f[0], 10.))
        for c in CONTRASTS:
            x, rates, dm, dx, residuals = ring.solve(f, c)
            _, lo, _, _, _ = ring.solve(f, c*np.exp(-step), x)
            _, hi, _, _, _ = ring.solve(f, c*np.exp(step), x)
            analytic = c*(dm[0, 0]/rates[2].mean() - dm[0, 3]/rates[3].mean())
            fd = np.log((hi[2].mean()/hi[3].mean())/(lo[2].mean()/lo[3].mean()))/(2*step)
            worst = max(worst, abs(analytic-fd))
            np.testing.assert_allclose(analytic, fd, atol=3e-5)
            s = summarize(ring, f, c, rates, dm, dx, residuals)
            for field, idx, pool in (("alpha_current_harmonic", 0, 1),
                                     ("alpha_harmonic_rate", 2, 3)):
                def amplitude(rr):
                    return np.linalg.norm(rr[idx] @ B[:, 1:])/rr[pool].mean()
                fd_h = np.log(amplitude(hi)/amplitude(lo))/(2*step)
                np.testing.assert_allclose(s[field], fd_h, atol=3e-5)
            if model == "linear_recurrent_only":
                np.testing.assert_allclose(rates[2].mean(), rates[3].mean(), atol=TOL)
            if model == "quadratic":
                assert rates[2].mean()/rates[3].mean() <= 1/(4*c)
    # Closed-form feedforward controls, including the finite semisaturation.
    for model in ("linear", "quadratic"):
        ring = Ring(model)
        ring.w.fill(0)
        for c in CONTRASTS:
            _, (_, _, e, p), dm, _, _ = ring.solve(f, c)
            np.testing.assert_allclose(e.mean()/p.mean(), 1.5*c**(2-ring.q)/(1+c**ring.q))
            exact = 2-ring.q-ring.q*c**ring.q/(1+c**ring.q)
            np.testing.assert_allclose(c*(dm[0, 0]/e.mean()-dm[0, 3]/p.mean()), exact)
    implicit = {}
    for q in (1, 2):
        series = []
        for c in CONTRASTS:
            r, a = reduced_can(f[0], c, q)
            lo = reduced_can(f[0], c*np.exp(-step), q)[0]
            hi = reduced_can(f[0], c*np.exp(step), q)[0]
            np.testing.assert_allclose(a, np.log(hi/lo)/(2*step), atol=1e-7)
            series.append(dict(c=c, ratio=r, alpha=a))
        implicit[str(q)] = series
    homogeneous = {}
    for name in CLASSES:
        pattern = inputs["joint", name][:1]
        path = solve_path(Ring("linear", baseline=0.), pattern)
        series = [row["rate_ratio"] for row, _, _ in path]
        np.testing.assert_allclose(series, series[0], atol=1e-8)
        homogeneous[name] = series[0]
    spectral = {}
    for name, pattern in {**{s: inputs["joint", s] for s in CLASSES},
                          "dc": np.ones_like(f), "signed_plaid": inputs["mean", "plaid"]-1,
                          "signed_grating": f-1}.items():
        ratio = spectral_ratio(pattern)
        np.testing.assert_allclose(spectral_ratio(10*pattern), ratio, atol=1e-12)
        spectral[name] = dict(min=ratio.min(), mean=ratio.mean(), max=ratio.max())
    np.testing.assert_allclose(spectral["valid"]["mean"], 2/3)
    # q=2 recurrent-only: mass ratio 1/E, unlike the constant q=1 result.
    ring = Ring("quadratic")
    ring.pf = 0.
    for c in CONTRASTS:
        _, (_, _, e, p), _, _, _ = ring.solve(f, c)
        np.testing.assert_allclose(p.mean(), e.mean()**2, atol=TOL)
    # Verify the FFT likelihood against a literal rotation for every phase.
    lam = 0.1 + f[0]**2
    counts = np.arange(N) % 5
    fft_ll = np.fft.irfft(np.fft.rfft(counts)*np.fft.rfft(np.log(lam)).conj(), n=N)
    np.testing.assert_allclose(fft_ll, [counts@np.roll(np.log(lam), i) for i in range(N)])
    assert auc([1, 1], [1, 1]) == 0.5 and auc([0], [1]) == 1.
    return dict(max_alpha_fd_error=worst, max_full_ode_current_error=dynamics_error,
                reduced_can=implicit, asymptotic_probes=probes, persistent_quadratic=persistent_bump(inputs),
                zero_baseline_linear_ratio=homogeneous, projected_resonator=spectral)


def benchmark(inputs, rng):
    curves, roc, exponents = [], [], {}
    for model in MODELS:
        ring = Ring(model)
        paths, sampled = {}, {}
        refs = solve_path(ring, inputs["mean", "valid"])
        decoder = poisson_templates([re[0] for _, re, _ in refs])

        def sample(path):
            v = np.stack([scores(rng, re, pv, decoder) for _, re, pv in path])
            return v, rng.random(v.shape)

        val, val_tie = (a.reshape(-1, len(METRICS)) for a in sample(refs))
        valid = sample(refs)
        cut, tie_cut = calibrate(val, val_tie)
        val_fpr = positive(val, val_tie, cut, tie_cut).mean(0)
        np.testing.assert_array_equal(val_fpr, 0.05)
        exponents[model] = np.log(refs[-1][0]["rate_ratio"]/refs[0][0]["rate_ratio"])/np.log(100)
        for panel in PANELS:
            trials, decisions = {}, {}
            for name in CLASSES:
                f = inputs[panel, name]
                # Reuse physically identical stimuli across control panels.
                key = (name, f.tobytes())
                if name == "valid":
                    path, obs = refs, valid
                else:
                    if key not in paths:
                        paths[key] = solve_path(ring, f)
                        sampled[key] = sample(paths[key])
                    path, obs = paths[key], sampled[key]
                values, tie = obs
                hits_by_c = positive(values, tie, cut, tie_cut)
                trials[name] = values.reshape(-1, len(METRICS))
                decisions[name] = hits_by_c.reshape(-1, len(METRICS))
                for (row, _, _), hits in zip(path, hits_by_c.mean(axis=1)):
                    curves.append(dict(model=model, control=panel, stimulus=name, **row,
                                       **dict(zip(("hit_"+m for m in METRICS), hits))))
            trials["all_ood"] = np.concatenate([trials[name] for name in CLASSES[1:]])
            decisions["all_ood"] = np.concatenate([decisions[name] for name in CLASSES[1:]])
            neg = trials["valid"]
            for name in (*CLASSES[1:], "all_ood"):
                pos = trials[name]
                for i, metric in enumerate(METRICS):
                    roc.append(dict(model=model, control=panel, stimulus=name, detector=metric,
                                    threshold=cut[i], tie_threshold=tie_cut[i],
                                    n_valid=len(neg), n_ood=len(pos), val_fpr=val_fpr[i],
                                    test_fpr=decisions["valid"][:, i].mean(),
                                    tpr=decisions[name][:, i].mean(), auroc=auc(neg[:, i], pos[:, i])))
    return curves, roc, exponents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/biohpc/exp6a"))
    parser.add_argument("--seed", type=int, default=3162026)
    args = parser.parse_args()
    start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    inputs = make_inputs(rng)
    checks = verify(inputs)
    curves, roc, exponents = benchmark(inputs, rng)
    checks["projected_resonator_spikes"] = projected_spikes(inputs, rng, degree=2)
    checks["projected_linear_spikes"] = projected_spikes(inputs, rng, degree=1)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    write_csv(args.out_dir/"exp6a_contrast_curves.csv", curves)
    write_csv(args.out_dir/"exp6a_ood_roc_summary.csv", roc)
    meta = dict(seed=args.seed, numpy_version=np.__version__, N=N, contrasts=CONTRASTS.tolist(),
                trials_per_test_cell=TRIALS, independent_id_validation_per_contrast=TRIALS,
                exposure=EXPOSURE, dark_counts_per_cell=DARK, effective_pv_cells=N,
                parameters=dict(J=J.tolist(), w_PE=1, w_PF=[0, 1], divisive_k=1,
                                baseline=1, SSN_W=SSN_W.tolist(), SSN_kernel=SSN_KERNEL.tolist(),
                                ssn_pv_input_gain=0.65, tau_e=1, tau_p=0.5),
                threshold_rule="One pooled ID 95th percentile per model/detector; break threshold ties with independent uniform marks.",
                readouts="epv/raw_e use mean spikes. harmonic_epv/raw_harmonic_e use twice the first Fourier magnitude.",
                joint_opposite="two-lobed k=2 surrogate; mean and rms panels use literal DC",
                checks=checks, valid_endpoint_exponents=exponents,
                max_fixed_point_residual=max(r["residual"] for r in curves),
                max_real_jacobian_eigenvalue=max(r["max_eigen_real"] for r in curves),
                aggregate_roc=[r for r in roc if r["stimulus"]=="all_ood"],
                elapsed_seconds=time.perf_counter()-start)
    with (args.out_dir/"exp6a_epv_circuit_results.json").open("w") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(curves)} curve rows, {len(roc)} ROC rows, {meta['elapsed_seconds']:.2f} s")


if __name__ == "__main__":
    main()
