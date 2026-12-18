#!/usr/bin/env python3
"""Archive-free tests of heading, split trajectories and restoring dynamics."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import exp10_mec_heading_sweeps as mec


def lattice():
    angles = .32 + np.array([0., np.pi/3])
    return .87 * np.vstack((np.cos(angles), np.sin(angles)))


def trajectory(n, frequency=8.2):
    """Pursuit around a circle. Neither lattice axis follows the direction of travel."""
    t = np.arange(n) / 100
    xy = np.column_stack((np.sin(.45*t), -np.cos(.45*t))) + [.71, .49]
    speed = np.full(n, .45)
    w = mec.Windows.build(xy, speed, [slice(0, n)], [.03, .25], 101)
    phase = mec.wrap(2*np.pi*frequency*t + .17)
    return w, phase, t[:-3] + .015


def decode(w, forward, left, rng, noise=.03):
    """Impose body-frame errors, static phase offsets and independent decoder noise."""
    basis = lattice()
    inv = np.linalg.inv(basis)
    truth = mec.true_phase(w.position, inv)
    train = rng.uniform(0, 2*np.pi, (500, 2))
    error = forward[:, None] * w.heading + left[:, None] * w.heading[:, ::-1] * [-1, 1]
    decoded, errors = [], []
    for offset in ([3.12, -.4], [-2.1, -3.13]):
        bias = mec.calibration(mec.wrap(train + offset), train, basis)
        xy = w.position + (error + rng.normal(0, noise, error.shape)) / 100
        z = mec.wrap(mec.true_phase(xy, inv) + offset)
        decoded.append(z)
        errors.append(mec.errors_cm(z, truth, basis, bias))
    rows = mec.directional_rows(*decoded, basis, w)
    return rows, errors


def observed_tables(rows, errors, phase, w):
    sweeps, cycles, profiles = mec.sweep_rows(*errors, phase, w)
    tables = dict(directional_lag_curves=rows, theta_phase_sweeps=sweeps,
                  cycle_alternation=cycles, sweep_summary=profiles)
    for table in tables.values():
        for r in table:
            r["control"] = "observed"
    mec.derive_summaries(tables)
    return {k: [r for r in table if r["state"] == "running"] for k, table in tables.items()}


class Geometry(unittest.TestCase):
    def test_training_calibration_across_seam(self):
        basis = lattice()
        rng = np.random.default_rng(41)
        fractional = rng.uniform(-5, 5, (1000, 2))
        truth = mec.true_phase(fractional @ basis.T, np.linalg.inv(basis))
        np.testing.assert_allclose(truth, (fractional % 1) * 2*np.pi, atol=1e-12)
        # A skewed error distribution distinguishes circular from linear centering.
        offset = np.array([3.13, -3.10])
        err = rng.exponential(.19, size=truth.shape) - .19
        decoded = mec.wrap(truth + offset + err)
        bias = mec.calibration(decoded, truth, basis)
        train = mec.errors_cm(decoded, truth, basis, bias)
        np.testing.assert_allclose(train.mean(0), 0., atol=1e-12)
        shift = np.array([3.4, -1.2])
        held = mec.wrap(decoded + 2*np.pi * np.linalg.solve(basis, shift/100))
        np.testing.assert_allclose(mec.errors_cm(held, truth, basis, bias), train + shift,
                                   atol=1e-11)

    def test_gaps_states_and_random_null(self):
        blocks = [slice(0, 60), slice(60, 128), slice(128, 184)]
        speed = np.repeat([.15, .35, 0.], [60, 68, 56])
        xy = np.zeros((len(speed), 2))
        xy[:60, 0] = .0015*np.arange(60)
        xy[60:128, 1] = 2000 + .0035*np.arange(68)
        w = mec.Windows.build(xy, speed, blocks, [.07, .3], 54)
        self.assertEqual(len(w.start), len(xy) - 3*27)
        for i in w.start:
            self.assertEqual(w.grid[i+24], w.grid[i]+24)
            self.assertTrue(any(b.start <= w.grid[i] <= b.stop-28 for b in blocks))
        np.testing.assert_allclose(w.heading[w.grid < 60], np.tile([1., 0.], (57, 1)))
        np.testing.assert_allclose(w.heading[(w.grid >= 60) & (w.grid < 128)],
                                   np.tile([0., 1.], (65, 1)))
        self.assertEqual(len(w.states["running"]), 33 + 41)
        self.assertEqual(len(w.states["running_mid"]), 33)
        self.assertEqual(len(w.states["running_high"]), 41)
        self.assertEqual(len(w.states["immobile"]), 29)
        still = w.grid >= 128
        np.testing.assert_array_equal(w.heading[still], w.random_heading[still])
        np.testing.assert_allclose(np.linalg.norm(w.heading, axis=1), 1.)
        other = mec.Windows.build(xy, speed, blocks, [.07, .3], 54)
        np.testing.assert_array_equal(w.random_heading, other.random_heading)
        self.assertGreater(w.random_heading[still, 0].std(), .4)
        np.testing.assert_array_equal(mec.project(np.array([[-2., 3.]]), np.array([[0., 1.]])),
                                      [[3., 2.]])

    def test_phase_midpoint_and_drift_removal(self):
        self.assertEqual(mec.phase_bins(np.array([0, 3.1, -3.1, 0]), np.array([0]))[0], 0)
        w, _, t = trajectory(600)
        # Variable physical displacement with many phase wraps, no neural motion.
        w.position[:, 0] += .1*np.sin(t*3)
        z = mec.true_phase(w.position, np.linalg.inv(lattice()))
        rows = mec.directional_rows(mec.wrap(z+.7), mec.wrap(z-1.1), lattice(), w)
        for r in rows:
            self.assertLess(abs(r["cov_parallel_cm2"]) + abs(r["cov_perp_cm2"]), 1e-22)
            if r["lag_ms"] in mec.DELTAS:
                self.assertIsNone(r["r_parallel"])


class Sweeps(unittest.TestCase):
    def test_forward_sweep(self):
        rng = np.random.default_rng(22)
        w, phase, t = trajectory(5000)
        forward = 4*np.cos(2*np.pi*8.2*t + .17)
        rows, errors = decode(w, forward, rng.normal(0, .35, len(t)), rng)
        tables = observed_tables(rows, errors, phase, w)
        curve = {r["lag_ms"]: r for r in tables["directional_lag_curves"]}
        self.assertEqual(tuple(curve), mec.LAGS)
        self.assertEqual(tuple(h for h in curve if "r_perp" in curve[h]), mec.DELTAS)
        self.assertEqual(max(curve, key=lambda h: curve[h]["cov_parallel_cm2"]), 60)
        self.assertEqual(tables["directional_summary"][0]["peak_parallel_ms"], 60)
        self.assertGreater(curve[60]["anisotropy_ratio"], 80)
        self.assertGreater(curve[60]["parallel_minus_perp_cm2"], 30)
        self.assertLess(curve[60]["r_parallel"], -.98)
        self.assertLess(curve[60]["r_perp"], -.40)
        self.assertEqual(len(tables["theta_phase_sweeps"]), 8)
        for r in tables["theta_phase_sweeps"]:
            expected = 4*np.cos(r["phase_center_rad"]) * np.sinc(1/8)
            self.assertAlmostEqual(r["mean_parallel_cm"], expected, delta=.05)
            self.assertAlmostEqual(r["shared_perp_cm2"], .35**2, delta=.03)
        summary = tables["sweep_summary"][0]
        self.assertGreater(summary["peak_to_trough_parallel_cm"], 7.)
        self.assertLess(summary["peak_to_trough_perp_cm"], .1)
        self.assertGreater(summary["profile_corr_parallel"], .999)

    def test_lateral_alternation(self):
        w, phase, t = trajectory(4800, 1/.12)
        left = 3*np.cos(2*np.pi*t/.24)
        rows, errors = decode(w, np.zeros_like(t), left, np.random.default_rng(42))
        tables = observed_tables(rows, errors, phase, w)
        cycles = {r["lag_ms"]: r for r in tables["cycle_alternation"]}
        self.assertEqual(tuple(cycles), (60, 120, 240))
        for key in ("r_perp", "r_perp_bc", "r_perp_cb"):
            self.assertLess(abs(cycles[60][key]), .01)
            self.assertLess(cycles[120][key], -.99)
            self.assertGreater(cycles[240][key], .99)

    def test_isotropic_diffusion(self):
        rng = np.random.default_rng(77)
        w, phase, t = trajectory(64000)
        walk = rng.normal(0, .017, (len(t), 2)).cumsum(0)
        # Isotropic diffusion in space, independent of the animal's turning frame.
        forward, left = mec.project(walk, w.heading).T
        rows, errors = decode(w, forward, left, rng, noise=.003)
        tables = observed_tables(rows, errors, phase, w)
        for r in tables["directional_lag_curves"]:
            self.assertAlmostEqual(r["anisotropy_ratio"], 1., delta=.09)
            if r["lag_ms"] in mec.DELTAS:
                self.assertLess(abs(r["r_parallel"]), .05)
                self.assertLess(abs(r["r_perp"]), .05)
        for axis in mec.AXES:
            self.assertLess(tables["sweep_summary"][0][f"peak_to_trough_{axis}_cm"], .06)


class Model(unittest.TestCase):
    def test_joint_oscillator_recovery(self):
        # Independent quadrature of the triangular window, split at both cusps.
        f0, zeta, theta = 8.321, .1423, 8.1
        gamma = 2*np.pi*f0*zeta
        wd = 2*np.pi*f0*np.sqrt(1-zeta**2)
        nodes, weights = np.polynomial.legendre.leggauss(24)

        def kernel(t):
            return np.exp(-gamma*abs(t)) * (np.cos(wd*t) + gamma/wd*np.sin(wd*abs(t)))

        def integral(h, w=.04):
            value = 0.
            edges = [-w, -min(h, w), 0., w]
            for a, b in zip(edges, edges[1:]):
                x = .5*(b-a)*nodes + .5*(a+b)
                value += (b-a)*np.dot(weights, (w-abs(x)) * (kernel(x)-kernel(x+h))) / w**2
            return value

        h = np.array(mec.LAGS)/1000
        unit = np.array([integral(t) for t in h])
        drive = 2*np.sinc(.04*theta)**2 * (1-np.cos(2*np.pi*theta*h))
        np.testing.assert_allclose(mec.oscillator_curve(f0, zeta), unit, atol=1e-12, rtol=0)
        v = np.stack((12*unit + 3*drive, 5*unit))
        # Disjoint readout errors attenuate r without contributing to shared variance.
        first = v[:, [2, 3, 4, 5, 6]]
        sd = first + np.array([[70.], [110.]])
        signed = (.5 * v[:, [4, 6, 7, 8, 9]] - first) / sd
        result = mec.compare_models(v, signed, sd, theta)
        fit = result["oscillator"]
        self.assertAlmostEqual(fit["f0_hz"], f0, places=6)
        self.assertAlmostEqual(fit["zeta"], zeta, places=6)
        self.assertAlmostEqual(fit["parallel_drive_variance_cm2"], 3., places=6)
        self.assertAlmostEqual(fit["parallel"]["scale"], 12., places=6)
        self.assertAlmostEqual(fit["perp"]["scale"], 5., places=6)
        self.assertGreater(fit["r2"], .999999)
        self.assertLess(result["diffusion"]["r2"], .5)
        self.assertLess(result["ballistic"]["r2"], .5)
        # Correlations must enter the objective, not just the displayed predictions.
        wrong_sign = mec.compare_models(v, -signed, sd, theta)["oscillator"]
        self.assertLess(wrong_sign["r2"], .9)
        self.assertGreater(abs(wrong_sign["f0_hz"] - f0), .01)

    def test_diffusion_and_ballistic_controls(self):
        h, w = np.array(mec.LAGS)/1000, .04
        diffusion = h - w/3 + np.maximum(w-h, 0)**3/(3*w*w)
        for name, unit in (("diffusion", diffusion), ("ballistic", h*h)):
            cov = np.outer([10, 20], unit)
            sd = 5 + cov[:, mec.DELTA_IDX]
            result = mec.compare_models(cov, mec.adjacent_cov(cov)/sd, sd, 8.2)
            self.assertAlmostEqual(result[name]["r2"], 1., places=9)
            self.assertAlmostEqual(result[name]["perp"]["scale"], 20., places=9)
        self.assertNotEqual(mec.compare_models(cov, sd, np.zeros_like(sd), 8.)["status"], "ok")


class Pooling(unittest.TestCase):
    def test_paired_excess_and_equal_rat_before_ratios(self):
        def day(rat, module, a, b):
            samples = {}
            for name, factor in (("observed", 1.), ("path_replay", .2), ("theta_replay", .3)):
                samples[name] = [dict(state="high", lag_ms=60, cov_parallel_cm2=a*factor,
                                      cov_perp_cm2=b*factor, r_parallel=-.2*factor,
                                      adjacent_parallel_cm2=-2*factor)]
            tables = {k: [] for k in mec.TABLE_KEYS}
            tables["directional_lag_curves"] = mec.contrasts(samples)
            for r in tables["directional_lag_curves"]:
                r.update(rat=rat, recording=rat, module=module)
            return tables, dict(rat=rat, module=module)

        results = [day("a", 1, 2., 1.), day("b", 1, 12., 4.), day("b", 2, 8., 6.)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            mec.write_results(out, results, 31, 1, 1, 0.)
            report = json.loads((out / "exp10_mec_heading_sweeps_results.json").read_text())
            with (out / "exp10_directional_lag_curves.csv").open() as fp:
                rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 5*(3+2+1))
        equal = report["summary"]["equal_rat"]["directional_lag_curves"]
        curves = {r["control"]: r for r in equal}
        self.assertEqual(len(curves), 5)
        self.assertEqual(curves["observed"]["n_rats"], 2)
        self.assertEqual(curves["observed"]["module_days"], 3)
        self.assertAlmostEqual(curves["observed"]["anisotropy_ratio"], 6/3)
        self.assertAlmostEqual(curves["path_excess"]["parallel_minus_perp_cm2"], 2.4)
        self.assertAlmostEqual(curves["theta_excess"]["cov_parallel_cm2"], 4.2)
        self.assertAlmostEqual(curves["theta_excess"]["delta_r_parallel"], -.14)
        self.assertAlmostEqual(curves["theta_excess"]["adjacent_parallel_cm2"], -1.4)
        self.assertIsNone(mec.ratio(1., 0.))

    def test_pooled_sweep_and_empty_bins(self):
        w, phase, t = trajectory(1600)
        rows, errors = decode(w, np.cos(2*np.pi*8.2*t), np.sin(2*np.pi*8.2*t),
                              np.random.default_rng(23))
        tables = {k: [] for k in mec.TABLE_KEYS}
        for sign in (-1, 1):
            sweeps, _, summaries = mec.sweep_rows(*(sign*x for x in errors), phase, w)
            for name, data in (("theta_phase_sweeps", sweeps), ("sweep_summary", summaries)):
                tables[name].extend(dict(control="observed", **r) for r in data)
        pooled = mec.pool_tables(tables, "module_days")
        mec.derive_summaries(pooled)
        # Within-split coherence survives, opposite mean profiles cancel.
        for r in pooled["sweep_summary"]:
            self.assertGreater(r["profile_corr_parallel"], .99)
            self.assertEqual(r["peak_to_trough_parallel_cm"], 0.)
        empty = observed_tables(rows, errors, np.zeros_like(phase), w)
        self.assertIsNone(empty["sweep_summary"][0]["profile_corr_parallel"])
        self.assertIsNone(empty["sweep_summary"][0]["peak_to_trough_parallel_cm"])


def archive_fixture(path):
    """Minimal Gardner-shaped zip with all nine jobs and a held-out tracking gap."""
    gardner, _, _ = mec.wave3()
    rng = np.random.default_rng(501)
    t = np.arange(6000)/100 + .005
    x, y = .6 + .4*np.sin(t), .6 + .4*np.cos(1.2*t)
    x[4800:5100], y[4800:5100] = .6, .6
    sessions = "#1, open_field_1, start=0, end=60, valid_times=[0,35;36,60]\n"
    with zipfile.ZipFile(path, "w") as zf:
        for (_, member, txt), count in zip(gardner.RECORDINGS, (2, 3, 3, 1)):
            buf = io.BytesIO()
            modules = {}
            for j in range(1, count+1):
                rates = 14 + 9*np.cos(2*np.pi*8*t)
                modules[f"spikes_mod{j}"] = {i: np.repeat(t, rng.poisson(rates/100))
                                            for i in range(15)}
            np.savez(buf, t=t, x=x, y=y, **modules)
            zf.writestr(member, buf.getvalue())
            zf.writestr(txt, sessions)


# The full Wave 3 stack imports SciPy and (via the Allen reader in Exp 5) h5py.
# Keep every numerical test above available with NumPy alone.
if find_spec("scipy") and find_spec("h5py"):
    class ArchiveIntegration(unittest.TestCase):
        def test_fixed_heading_matches_exp9_trace(self):
            _, _, theta = mec.wave3()
            rng = np.random.default_rng(45)
            w, _, _ = trajectory(1800)
            w.heading[:] = [.6, .8]
            # Thin to the Exp 9 origins and deliberately use a fixed rotation.
            w.start = w.start[::4]
            w.states = {"high": np.arange(len(w.start))}
            index = {h: w.start + h//10 for h in (0, *mec.LAGS)}
            masks = {"high": np.ones(len(w.start), bool)}
            truth = mec.true_phase(w.position, np.linalg.inv(lattice()))
            pb, pc = [mec.wrap(truth + rng.normal(0, 1.2, truth.shape)) for _ in range(2)]
            reference = theta.trajectory_stats(pb, pc, w.position, index, lattice(), masks)
            for row in mec.directional_rows(pb, pc, lattice(), w):
                h = row["lag_ms"]
                avg = .5 * (row["cov_parallel_cm2"] + row["cov_perp_cm2"])
                self.assertAlmostEqual(avg, reference["high", h]["cm2"], places=9)
                if h in mec.DELTAS:
                    adjacent = .5 * (row["adjacent_parallel_cm2"] + row["adjacent_perp_cm2"])
                    self.assertAlmostEqual(adjacent, reference["high", h]["adjacent_cm2"], places=9)

        def test_training_replay_and_outputs(self):
            _, _, theta = mec.wave3()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "gardner_grid.zip"
                archive_fixture(path)
                jobs = list(theta.jobs(path, 202610, 2))
                self.assertEqual(len(jobs), 9)
                day, info = mec.analyze(jobs[0])
                self.assertEqual(info["held_segments"], 2)
                self.assertEqual(len(info["calibration"]), 2)
                self.assertEqual(info["train_bins"], 737)
                self.assertAlmostEqual(info["subset_a"]["peak_hz"], 8., delta=.15)
                self.assertIn("immobile", info["n_origins"])
                self.assertEqual(sum(info["n_origins"][s] for s in ("low", "mid", "high")),
                                 5900 - 737*4 - 2*27)
                out = Path(tmp) / "results"
                mec.write_results(out, [(day, info)], 202610, 2, 1, 1.)
                report = json.loads((out / "exp10_mec_heading_sweeps_results.json").read_text())
                with (out / "exp10_theta_phase_sweeps.csv").open() as fp:
                    phase_rows = list(csv.DictReader(fp))
            self.assertEqual(report["bounded_oscillator_fit"]["status"], "ok")
            equal = report["summary"]["equal_rat"]
            self.assertEqual(len(equal["directional_lag_curves"]), len(info["n_origins"])*5*10)
            self.assertEqual(len(phase_rows), len(info["n_origins"])*3*8*3)
            for control in ("observed", "path_replay", "theta_replay"):
                windows = sum(r["n_windows"] for r in equal["theta_phase_sweeps"]
                              if r["state"] == "running" and r["control"] == control)
                self.assertEqual(windows, info["n_origins"]["running"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
