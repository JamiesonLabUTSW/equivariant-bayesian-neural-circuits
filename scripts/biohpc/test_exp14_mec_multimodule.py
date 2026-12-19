#!/usr/bin/env python3
"""Offline tests for Exp 14 using generated spike trains, tracks and archives."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import exp14_mec_multimodule_and_can as exp
import numpy as np

mec = exp.mec


def spike_readout(xy, w, basis, shift, seed):
    """Distinct cell preferences and Poisson draws for each module."""
    _, _, theta = mec.wave3()
    rng = np.random.default_rng(seed)
    inv = np.linalg.inv(basis)
    prefs = rng.uniform(0, mec.TAU, (144, 2))
    def spikes(pos, dt):
        z = mec.true_phase(pos, inv)
        x, y = (z[:, None, :] - prefs).transpose(2, 0, 1)
        rates = .1 + 55*np.exp(1.65*(np.cos(x)+np.cos(y)+np.cos(x+y)-3))
        return rng.poisson(dt*rates).astype(np.int16)
    ptr = rng.random((6000, 2)) @ basis.T
    ctr = spikes(ptr, .04)
    halves = exp.split_halves(ctr, seed)
    torus = exp.Torus(ptr, ctr, w, (slice(None), *halves), basis)
    counts = theta.sum_window(spikes(xy + shift, .01), w.grid)
    (p, e), (_, h1), (_, h2) = torus.decode(counts)
    return exp.Readout(p, e, (h1, h2))


class ModuleLocking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = np.arange(5000)/100
        xy = np.column_stack((.34*t, np.zeros(len(t))))
        w = mec.Windows.build(xy, np.full(len(t), .34), [slice(0, len(t))], [.1, .2], 3)
        w.states = {"running": w.states["running"]}
        cls.w = w
        cls.phase = mec.wrap(mec.TAU*8.16*t)
        cls.bases = (exp.CAN_BASIS, 1.33*exp.CAN_BASIS)
        shared = .055*np.column_stack((np.sin(mec.TAU*8.16*t), np.cos(mec.TAU*4.08*t)))
        other = .055*np.column_stack((np.cos(mec.TAU*7.7*t), np.sin(mec.TAU*4.5*t)))
        cls.a = spike_readout(xy, w, cls.bases[0], shared, 10)
        cls.b = spike_readout(xy, w, cls.bases[1], shared, 41)
        independent = spike_readout(xy, w, cls.bases[1], other, 65)
        cls.rows = exp.cross_curves(cls.a, cls.b, cls.bases, cls.phase, w)
        cls.null = exp.cross_curves(cls.a, independent, cls.bases, cls.phase, w)

    def test_disjoint_locked_and_independent_spikes(self):
        hit, null = [next(r for r in group if r["measure"] == "locking")
                     for group in (self.rows, self.null)]
        for axis in mec.AXES:
            self.assertGreater(hit["r_"+axis], .65)
            self.assertLess(abs(null["r_"+axis]), .15)
            self.assertGreater(hit["plv_"+axis], .8)
            self.assertLess(null["plv_"+axis], .2)
            aa, bb = hit["r_aa_"+axis], hit["r_bb_"+axis]
            self.assertAlmostEqual(hit["r_norm_"+axis], hit["r_"+axis]/np.sqrt(aa*bb))
            self.assertGreater(hit["r_norm_"+axis], .9)
            self.assertLess(abs(null["r_norm_"+axis]), .25)

    def test_nonpositive_ceiling_and_no_clipping(self):
        self.assertIsNone(exp.normalize(.3, -.4, -.5))
        self.assertIsNone(exp.normalize(.3, .4, 0))
        self.assertIsNone(exp.normalize(None, .4, .8))
        self.assertAlmostEqual(exp.normalize(.9, .5, .5), 1.8)

    def test_own_lattices_and_symmetric_rebound(self):
        curve = {r["lag_ms"]: r for r in self.rows if r["measure"] == "cycle"}
        self.assertEqual(tuple(curve), exp.CYCLE_MS)
        for row in curve.values():
            self.assertAlmostEqual(row["r_perp"], (row["r_ab_perp"]+row["r_ba_perp"])/2)
        self.assertLess(curve[120]["r_perp"], -.6)
        self.assertGreater(curve[240]["r_perp"], .6)
        lag = {r["lag_ms"]: r for r in self.rows if r["measure"] == "increment"}
        self.assertEqual(tuple(lag), mec.LAGS)
        self.assertGreater(lag[120]["cov_perp_cm2"], 4*lag[120]["cov_parallel_cm2"])
        ref = mec.directional_rows(self.a.phase, self.a.phase, self.bases[0], self.w)
        same = exp.cross_curves(self.a, self.a, (self.bases[0],)*2, self.phase, self.w)
        for r, s in zip(ref, (r for r in same if r["measure"] == "increment")):
            self.assertAlmostEqual(r["cov_parallel_cm2"], s["cov_parallel_cm2"])
            self.assertAlmostEqual(r["cov_perp_cm2"], s["cov_perp_cm2"])

    def test_phase_donor_excluded_from_sweep(self):
        a = self.a
        altered = exp.Readout(a.phase, -a.error, (a.halves[0]*100, a.halves[1]))
        def profile(x):
            rows = exp.cross_curves(x, self.b, self.bases, self.phase, self.w, True)
            return [r for r in rows if r["measure"] == "phase"]
        self.assertEqual(profile(a), profile(altered))


class TurnStatistics(unittest.TestCase):
    def test_future_innovation_and_past_artifact(self):
        rng = np.random.default_rng(67)
        n = 10000
        past, omega, innovation, noise = rng.normal(size=(4, n))
        future = .4*past + .5*omega + innovation
        estimates = exp.turn_fit(np.column_stack((innovation + noise, past + .6*omega + noise)),
                                 future, past, omega, shifts=np.arange(200, 10000, 100)[:, None])
        prediction, artifact = estimates
        self.assertGreater(prediction["partial_r"], .65)
        self.assertGreater(prediction["lead_minus_lag"], .5)
        self.assertLess(prediction["partial_shift_p"], .02)
        self.assertLess(prediction["asym_shift_p"], .02)
        self.assertGreater(artifact["raw_r"], .25)
        self.assertLess(abs(artifact["partial_r"]), .03)
        self.assertLess(artifact["lead_minus_lag"], 0.)

    def test_path_replay_and_shift_calibration(self):
        _, _, theta = mec.wave3()
        rng = np.random.default_rng(40)
        n = 9000
        xy = rng.random((n, 2))
        speed = rng.uniform(.15, .5, n)
        rates = 10 + 20*xy[:, 0]
        counts = rng.poisson(.04*rates[:, None])
        held = theta.Frames(xy, speed, counts, [slice(0, n)])
        base = theta.path_expectation(held, xy, speed, counts)
        draws = rng.poisson(base, (n, 32)).astype(np.int16)
        past, omega, innovation = rng.normal(size=(3, n-3))
        future = .8*past + .4*omega + innovation
        replay = theta.sum_window(draws, np.arange(n-3)) + (.5*past + .3*omega)[:, None]
        results = exp.turn_fit(replay, future, past, omega,
                               shifts=rng.integers(200, n-200, (99, 1)))
        self.assertLess(max(abs(r["partial_r"]) for r in results), .05)
        self.assertLessEqual(sum(r["partial_shift_p"] <= .05 for r in results), 4)

    def test_exact_shift_refit_across_gaps(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=150)
        idx = np.r_[1:70:3, 92:149:2]
        past, omega, future = rng.normal(size=(3, len(idx)))
        blocks = [slice(0, 70), slice(90, 150)]
        shifts = rng.integers(5, 55, (30, 2))
        row = exp.turn_fit(x, future, past, omega, idx, blocks, shifts)[0]
        design = np.column_stack((np.ones(len(idx)), past, omega))
        def partial(y):
            z = np.column_stack((y[idx], future))
            residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
            return np.corrcoef(residual.T)[0, 1]
        null = []
        for shift in shifts:
            y = x.copy()
            for b, d in zip(blocks, shift):
                y[b] = np.roll(x[b], -d)
            null.append(partial(y))
        self.assertAlmostEqual(row["partial_r"], partial(x))
        self.assertAlmostEqual(row["partial_shift_p"],
                               (1 + np.sum(np.abs(null) >= abs(partial(x))))/31)

    def test_constant_and_collinear_controls(self):
        t = np.arange(300)
        y = np.cos(t)
        row = exp.turn_fit(y, y, t, t)[0]
        self.assertAlmostEqual(row["partial_r"], 1.)
        self.assertIsNone(exp.turn_fit(t, y, t, t)[0]["partial_r"])
        self.assertIsNone(exp.turn_fit(np.ones(len(t)), y, y, t)[0]["raw_r"])

    def test_batched_lags_and_speed_masks_match_individual_refits(self):
        rng = np.random.default_rng(101)
        x = rng.normal(size=(3800, 3))
        blocks = [slice(0, 1700), slice(1800, 3800)]
        x[1700:1800] = np.nan
        shifts = rng.integers(100, 1600, size=(11, 2))
        designs = []
        for stride in (1, 3, 8):
            idx = np.r_[50:1650:stride, 1900:3700:stride]
            design = exp.turn_design(*rng.normal(size=(3, len(idx))))
            designs.append((idx, design))
        estimates = exp.shifted_moments(x, designs, blocks, shifts)
        for p, offsets in enumerate(np.vstack(([0, 0], shifts))):
            shifted = x.copy()
            for b, d in zip(blocks, offsets):
                shifted[b] = np.roll(x[b], -d, axis=0)
            for k, (idx, design) in enumerate(designs):
                z = shifted[idx]
                expected = np.column_stack((z.T @ design, (z*z).sum(0)))
                np.testing.assert_allclose(estimates[k, p], expected, atol=1e-9)

    def test_no_future_heading_leak_and_no_gap_crossings(self):
        n = 400
        xy = exp.foraging(n, 101)
        grid = np.r_[0:197, 200:397]
        angle, speed = exp.trailing_motion(xy, grid)
        xy[104:] += 100
        altered = exp.trailing_motion(xy, grid)
        np.testing.assert_array_equal(angle[:101], altered[0][:101])
        np.testing.assert_array_equal(speed[:101], altered[1][:101])
        angle[311] = np.nan
        frame = exp.TurnFrame.build(angle, speed, grid, 42, 9)
        for tau in exp.TURN_MS:
            i, future, past, omega = frame.targets(tau)
            h = tau//10
            self.assertTrue(np.all(grid[i+h]-grid[i-h] == 2*h))
            self.assertTrue(np.all(abs(i-311) > h))
            self.assertTrue(np.isfinite([future, past, omega]).all())

    def test_short_initial_block_and_spike_bin_timing(self):
        grid = np.r_[0:18, 30:250]
        angle = .001*grid
        f = exp.TurnFrame.after_decode(angle, np.full(len(grid), .3), grid, 8, 19)
        self.assertEqual(f.angle[0], angle[1])
        self.assertTrue(np.isnan(f.angle[17]))
        self.assertTrue(np.isnan(f.angle[-1]))
        i, future, past, omega = f.targets(400)
        np.testing.assert_array_equal(i, np.arange(18+40, len(grid)-41))
        np.testing.assert_allclose(future, .04)

    def test_turned_vs_straight_sign_and_amplitude(self):
        n = 3000
        a = 1.3*np.sin(.025*np.arange(n))
        f = exp.TurnFrame.build(a, np.full(n, .3), np.arange(n), 22, 3)
        i, y, _, _ = f.targets(200)
        e = np.zeros((n, 2))
        e[i] = np.column_stack((-np.sin(a[i]), np.cos(a[i])))*y[:, None]
        rows = exp.turn_rows(f, [e, e, e], .22)
        strata = {r["stratum"]: r for r in rows if r["tau_ms"] == 200}
        self.assertGreater(strata["turn"]["mean_abs_cm"], strata["straight"]["mean_abs_cm"])
        self.assertEqual(strata["turn"]["sign_lock"], 1.)
        self.assertAlmostEqual(strata["all"]["raw_r"], 1.)


class Azimuth(unittest.TestCase):
    def test_clockwise_degrees_unwrapped_and_gaps(self):
        _, _, theta = mec.wave3()
        t = np.arange(1200)/100
        xy = .4*np.column_stack((np.sin(t), -np.cos(t)))
        blocks = [slice(0, len(t))]
        data = theta.Frames(xy, np.full_like(t, .4), None, blocks)
        w = mec.Windows.build(xy, data.speed, blocks, [.1, .2], 6)
        az = np.degrees((-t+.37) % mec.TAU)
        held = az.copy()
        held[500:525] = np.nan
        angle, info = exp.azimuth_frame(data, data, az, held, w)
        self.assertEqual(info["sign"], -1)
        self.assertEqual(info["units"], "degrees")
        self.assertGreater(info["held_raw_cos_vx"], .9)
        self.assertLess(info["held_raw_sin_vy"], -.9)
        self.assertGreater(info["held_aligned_cos_vx"], .999)
        self.assertEqual(np.isnan(angle).sum(), 28)
        frame = exp.TurnFrame.build(angle, w.speed, w.grid, 2, 10)
        i, future, past, omega = frame.targets(100)
        np.testing.assert_allclose(future, .1, atol=1e-10)
        np.testing.assert_allclose(past, .1, atol=1e-10)
        np.testing.assert_allclose(omega, 1, atol=1e-10)
        self.assertTrue(np.all((i < 487) | (i >= 535)))
        bad = np.full_like(az, np.nan)
        self.assertIsNone(exp.azimuth_frame(data, data, bad, bad, w)[0])
        self.assertIsNone(exp.azimuth_frame(data, data, None, None, w)[0])
        angle, info = exp.azimuth_frame(data, data, t+30, t+30, w)
        self.assertEqual(info["units"], "radians")
        np.testing.assert_allclose(mec.wrap(angle - (t[w.grid]+.015)), 0., atol=1e-10)
        random = np.random.default_rng(1).uniform(-np.pi, np.pi, len(t))
        self.assertIsNone(exp.azimuth_frame(data, data, random, random, w)[0])


class CanMechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = [exp.can_trial(hz, g, 80 if hz == 8 else 24, 202614)
                      for hz, g in ((8., exp.ADAPT), (8., 0.), (6., exp.ADAPT), (10., exp.ADAPT))]
        cls.high = [next(r for r in trial["summary"] if r["state"] == "high")
                    for trial in cls.trials]

    def test_periodic_sheet_stable_across_seams(self):
        t = np.arange(600)/100
        xy = np.column_stack((.5*t, .14*t))
        x, info = exp.simulate_can(xy, 8., exp.ADAPT, 1)
        y, _ = exp.simulate_can(xy + exp.CAN_BASIS[:, 1], 8., exp.ADAPT, 1)
        self.assertEqual(x.shape, (600, 1024))
        self.assertTrue(np.all(x >= 0))
        self.assertLess(np.abs(x-y).mean(), .001)
        self.assertGreater(info["min_bump_peak"], 3)
        self.assertLess(info["max_bump_peak"], 100)
        self.assertTrue(1 < info["mean_rate_hz"] < 3)

    def test_adaptive_signatures_vs_ablation(self):
        active, base = self.high[:2]
        self.assertGreater(active["forward_pp_cm"], active["theta_replay_pp_cm"])
        self.assertGreater(active["fan_peak_cm2"], active["fan_trough_cm2"])
        self.assertGreater(active["excess_perp_120_cm2"], active["excess_parallel_120_cm2"])
        self.assertLess(active["r_perp_120"], active["r_perp_60"])
        self.assertGreater(active["rebound_r"], .4)
        self.assertGreater(active["rebound_r"], base["rebound_r"]+.4)
        self.assertGreater(active["lateral_peak_fraction"], base["lateral_peak_fraction"]+.2)
        self.assertAlmostEqual(active["lateral_peak_hz"], 4., delta=.2)

    def test_pacing_and_exp10_curves(self):
        self.assertEqual({r["theta_hz"] for r in self.high}, set(exp.PACING))
        comparison = exp.pacing_comparison(self.trials)
        self.assertEqual(len(comparison), 4)
        for row in comparison:
            if row["theta_hz"] == 8:
                self.assertAlmostEqual(row["half_drive_fraction"], row["fixed_4hz_fraction"])
        for trial, high in zip(self.trials, self.high):
            self.assertEqual(sum(trial["population_sizes"]), 1024)
            self.assertAlmostEqual(high["theta_proxy_hz"], high["theta_hz"], delta=.2)
            self.assertTrue(np.isfinite(high["lateral_peak_hz"]))
            self.assertAlmostEqual(high["lateral_period_ms"]*high["lateral_peak_hz"], 1000)
            for table, key, expected in (("directional_lag_curves", "lag_ms", mec.LAGS),
                                         ("theta_phase_sweeps", "phase_bin", range(8)),
                                         ("cycle_alternation", "lag_ms", mec.CYCLES)):
                rows = trial["curves"][table]
                self.assertEqual({r[key] for r in rows}, set(expected))
                self.assertTrue(set(exp.CONTROLS) <= {r["control"] for r in rows})


def archive_fixture(path):
    """Generate the four file layouts with local cell IDs, tracking and azimuth gaps."""
    gardner, _, _ = mec.wave3()
    rng = np.random.default_rng(481)
    t = np.arange(4800)/100 + .005
    x, y = .6 + .4*np.sin(t), .6 - .4*np.cos(t)
    x[4000:4250], y[4000:4250] = .6, .6
    az = mec.wrap(t)
    az[3700:3800] = np.nan
    sessions = "#1, open_field_1, start=0, end=48, valid_times=[0,30;31,48]\n"
    with zipfile.ZipFile(path, "w") as zf:
        for (_, member, txt), count in zip(gardner.RECORDINGS, (2, 3, 3, 1)):
            buf = io.BytesIO()
            arrays = dict(t=t, x=x, y=y, z=np.zeros_like(t))
            if count > 1:
                arrays.update(azimuth=az)
            for j in range(1, count+1):
                rates = 12 + 8*np.cos(mec.TAU*8*t)
                arrays[f"spikes_mod{j}"] = {i: np.repeat(t, rng.poisson(rates/100))
                                           for i in range(12)}
            np.savez(buf, **arrays)
            zf.writestr(member, buf.getvalue())
            zf.writestr(txt, sessions)


class ArchiveTests(unittest.TestCase):
    def test_rat_pooling_does_not_average_p_values(self):
        group = [dict(rat=k, kind="single", raw_r=x, partial_shift_p=.1)
                 for k, x in (("q", .2), ("r", .7), ("r", .9))]
        row = exp.pooled(group, ("kind",))[-1]
        self.assertEqual(row["n_rats"], 2)
        self.assertEqual(row["n_units"], 3)
        self.assertAlmostEqual(row["raw_r"], .5)
        self.assertNotIn("partial_shift_p", row)

    def test_all_seven_pairs_and_nine_module_days(self):
        gardner, _, theta = mec.wave3()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            path = out / "synthetic.zip"
            archive_fixture(path)
            jobs = list(theta.jobs(path, 12, 1))
            results = []
            for record in gardner.RECORDINGS:
                names = [job[4] for job in jobs if job[1] == record[0]]
                results.append(exp.analyze_recording(path, record, names, 12, 3, 2))
            exp.write_results(out, results, [], 12, 3, 0, 2, 0.)
            report = out/"exp14_mec_multimodule_results.json"
            self.assertLess(report.stat().st_size, 3_000_000)
            data = json.loads(report.read_text())
            self.assertEqual(len(data["inventory"]), 4)
            self.assertEqual(sum(len(d["modules"]) for d in data["inventory"]), 9)
            self.assertTrue(all(d["held_blocks"] == 2 for d in data["inventory"]))
            self.assertIn("no usable", data["inventory"][-1]["azimuth"]["status"])
            with (out/"exp14_cross_module_curves.csv").open() as f:
                cross = [r for r in csv.DictReader(f) if r["level"] == "unit"]
            with (out/"exp14_turn_prediction.csv").open() as f:
                turns = [r for r in csv.DictReader(f) if r["level"] == "unit"]
        self.assertEqual(len({(r["recording"], r["unit"]) for r in cross}), 7)
        self.assertEqual({r["control"] for r in cross}, {*exp.CONTROLS, "theta_excess"})
        self.assertEqual({r["state"] for r in cross}, set(exp.STATES))
        for r in cross:
            self.assertNotIn(r["theta_source"], r["unit"].split("+"))
        for kind, expected in (("single", 9), ("consensus", 7)):
            self.assertEqual(len({(r["recording"], r["unit"]) for r in turns
                                  if r["kind"] == kind}), expected)
        self.assertEqual({r["frame"] for r in turns}, {"azimuth", "movement"})
        self.assertEqual({int(r["tau_ms"]) for r in turns}, set(exp.TURN_MS))
        self.assertEqual({r["control"] for r in turns}, set(exp.CONTROLS))
        metrics = {r["control"]: float(r["r_perp"]) for r in cross
                   if r["recording"] == "rat_q" and r["state"] == "running"
                   and r["measure"] == "locking"}
        self.assertAlmostEqual(metrics["observed"]-metrics["theta_replay"], metrics["theta_excess"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
