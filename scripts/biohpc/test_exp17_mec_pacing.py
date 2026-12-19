#!/usr/bin/env python3
"""Synthetic regression and end-to-end tests for Exp 17. No rat data required."""
import csv
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import exp17_mec_pacing_scale_and_spiking_can as exp
import numpy as np

FS, TAU, mec, e14 = exp.FS, exp.TAU, exp.mec, exp.e14


def synthetic_sweeps(tracking):
    """Cross theta and speed factorially, with independent seams at each gap."""
    length = 800
    blocks = [slice(k*length, (k+1)*length) for k in range(9)]
    t = np.tile(np.arange(length)/FS, 9)
    f = np.repeat([7., 8., 9.], 3*length)
    v = np.repeat([.30, .38, .46]*3, length)
    phase = mec.wrap(TAU*f*t)
    xy = np.column_stack((t*v, 0*t))
    w = mec.Windows.build(xy, v, blocks, [.2, .3], 123)
    basis = e14.CAN_BASIS
    ti = t[w.grid]+.015
    h = f[w.grid]
    lateral = (h-4)*np.sin(TAU*ti*(h/2 if tracking else 4.))
    sweep = np.column_stack([2*np.cos(TAU*ti*h), lateral])
    truth = mec.true_phase(w.position, np.linalg.inv(basis))
    rng = np.random.default_rng(114)

    def decode(signal):
        error = signal + .03*rng.normal(size=sweep.shape)
        decoded = mec.wrap(truth+TAU*error @ np.linalg.inv(100*basis).T)
        return decoded, error

    samples = dict(observed=(decode(sweep), decode(sweep)), theta_replay=(decode(0), decode(0)))
    return exp.pacing_rows(w, SimpleNamespace(blocks=blocks), phase, basis, samples)


class ThetaTest(unittest.TestCase):
    def test_derivative_unwraps_by_tracking_block(self):
        t = np.arange(501)/FS
        f = np.array([7.1, 8.3, 9.47])
        phase = mec.wrap(np.concatenate([TAU*t*hz+i for i, hz in enumerate(f)]))
        blocks = [slice(i*len(t), (i+1)*len(t)) for i in range(3)]
        est = exp.instantaneous_hz(phase, blocks)
        np.testing.assert_allclose(est, np.repeat(f, len(t)), atol=1e-9)

    def test_chirp_and_gap(self):
        t = np.arange(800)/FS
        phi = mec.wrap(TAU*(7*t+.15*t*t))
        f = exp.instantaneous_hz(phi, [slice(0, 350), slice(450, 800)], smooth_s=0)
        self.assertTrue(np.all(np.isnan(f[350:450])))
        np.testing.assert_allclose(f[455:-1], 7+.3*t[455:-1], atol=1e-9)

    def test_rejects_fragmented_and_slow_runs(self):
        grid = np.r_[0:280, 500:780, 800:1100]
        speed = np.r_[np.full(560, .4), np.full(300, .1)]
        f = np.full(len(grid), 8.)
        for _, bouts in exp.stratify(grid, speed, f):
            self.assertFalse(bouts)
        grid = np.arange(1400)
        f = np.tile(np.repeat([7., 8., 9., 8.], 50), 7)
        for label, bouts in exp.stratify(grid, np.full(len(f), .35), f):
            if label["stratifier"] == "theta":
                self.assertFalse(bouts)

    def test_no_bout_stitching_in_welch_or_lags(self):
        t = np.arange(400)/FS
        x = np.r_[np.sin(TAU*4*t)+50, np.full(20, np.nan), np.sin(TAU*4*t)-90]
        bouts = [slice(0, 400), slice(420, 820)]
        p, _, var = exp.bout_spectra(x, x, bouts)
        self.assertAlmostEqual(var, .5)
        self.assertEqual(exp.band_peak(p, 2, 6), 4)
        self.assertAlmostEqual(exp.band_power(p, 4), .5, places=3)
        ids = exp.indices(bouts, 24)
        self.assertFalse(np.any((ids >= 376) & (ids < 420)))
        self.assertEqual(len(ids), 752)

    def test_tertiles_matched_replay_and_half_theta(self):
        rows = synthetic_sweeps(True)
        self.assertEqual(len(rows), 12)
        observed = [r for r in rows if r["control"] == "observed"]
        for i, r in enumerate(observed[:3]):
            self.assertEqual(r["tertile"], exp.LEVELS[i]+"_theta")
            self.assertAlmostEqual(r["f_theta_hz"], 7+i)
            self.assertAlmostEqual(r["f_perp_over_theta"], .5)
            self.assertAlmostEqual(r["speed_cm_s"], 38.)
            self.assertGreater(r["excess_half_fraction"], .9)
            self.assertGreater(r["forward_pp_cm"], 3.4)
            self.assertGreater(r["excess_perp_over_par_120"], 2.)
            f = (7+i)/2
            rebound = np.cos(TAU*f*.24)-np.cos(TAU*f*.12)
            self.assertAlmostEqual(r["rebound_r"], rebound, delta=.02)
            self.assertLess(abs(1000/r["acf_period_ms"]-r["f_perp_hz"]), .11)
            self.assertEqual(r["bouts"], 3)
        for i, r in enumerate(observed[3:]):
            self.assertAlmostEqual(r["f_theta_hz"], 8.)
            self.assertAlmostEqual(r["speed_cm_s"], 30+8*i)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["frames"], b["frames"])
            self.assertEqual(a["n_origins"], a["frames"]-24*a["bouts"])
            self.assertAlmostEqual(a["excess_half_power_cm2"],
                                   a["half_power_cm2"]-b["half_power_cm2"])
        self.assertAlmostEqual(exp.pacing_fit(observed[:3])["slope"], .5)
        self.assertAlmostEqual(exp.pacing_fit(observed[:3])["slope_acf_hz"], .5, delta=.08)
        self.assertAlmostEqual(exp.pacing_fit(observed[:3])["slope_excess_peak_hz"], .5)
        self.assertEqual(exp.pacing_fit(observed[:3])["boundary_peaks"], 0)

    def test_intrinsic_floor_and_missing_estimates(self):
        bins = [r for r in synthetic_sweeps(False) if r["control"] == "observed"][:3]
        self.assertAlmostEqual(exp.pacing_fit(bins)["slope"], 0.)
        self.assertTrue(all(r["f_perp_hz"] == 4. for r in bins))
        self.assertIsNone(exp.pacing_fit(bins[:2]))
        self.assertIsNone(exp.pacing_fit([dict(r, f_theta_hz=8.) for r in bins]))
        self.assertIsNone(exp.band_peak(np.zeros_like(exp.FREQ), 2, 6))

    def test_rat_cluster_slope_ci_and_weakening(self):
        rows = []
        for rat, slope, days in (("a", .4, 4), ("b", .5, 1), ("c", .6, 1)):
            for i in range(days):
                for j, level in enumerate(exp.LEVELS):
                    rows.append(dict(rat=rat, recording=i, unit="A", stratifier="theta",
                                     tertile=level+"_theta", control="observed",
                                     f_theta_hz=7+j, f_perp_hz=4+(j-1)*slope,
                                     excess_half_power_cm2=1., excess_half_fraction=.1*j))
        fit = exp.pacing_summary(rows)[0]
        self.assertEqual(fit["complete_days"], 6)
        self.assertAlmostEqual(fit["equal_rat"]["slope"]["mean"], .5)
        self.assertEqual(fit["equal_rat"]["slope"]["n_rats"], 3)
        np.testing.assert_allclose(fit["equal_rat"]["slope"]["ci95"], [.4, .6])
        self.assertIn("tracking", fit["verdict"])
        self.assertEqual(fit["weaker_at_low_theta"], "supported")
        self.assertIsNone(exp.interval(rows[:1], "f_theta_hz")["ci95"])

    def test_pool_then_divide_120_ms_excess(self):
        rows = [dict(rat=r, excess_par_120_cm2=x, excess_perp_120_cm2=2.,
                     excess_perp_over_par_120=2./x) for r, x in (("a", .01), ("b", 1.99))]
        self.assertAlmostEqual(exp.pooled(rows, ())[-1]["excess_perp_over_par_120"], 2.)


class ScaleTest(unittest.TestCase):
    def setUp(self):
        t = np.arange(4000)/FS
        self.w = SimpleNamespace(grid=np.arange(len(t)), speed=t*0+.3,
                                 heading=np.column_stack([t*0+1, t*0]))
        self.small = np.column_stack([3*np.cos(TAU*8*t), 2*np.sin(TAU*4*t)])

    def test_training_basis_and_rotation(self):
        rot = np.array([[0., -1.], [1., 0.]])
        self.assertAlmostEqual(exp.grid_scale_cm(rot @ e14.CAN_BASIS, .60), 60.)
        with self.assertRaises(ValueError):
            exp.grid_scale_cm(e14.CAN_BASIS, .8)
        with self.assertRaises(ValueError):
            exp.grid_scale_cm(np.eye(2), 1.)
        with self.assertRaises(ValueError):
            exp.scale_metrics([1, 1, 1], 95., 65.)

    def test_metric_and_phase_locked_on_both_axes(self):
        for slope in (1., 1.5):
            samples = dict(observed=(self.small, self.small*slope),
                           theta_replay=(self.small*.2, self.small*.2*slope))
            rows = exp.scale_rows(samples, (60., 90.), self.w)
            self.assertEqual(len(rows), 12)
            self.assertEqual({r["axis"] for r in rows}, {"par", "perp"})
            for r in rows:
                self.assertAlmostEqual(r["ratio_cm"], slope)
                self.assertAlmostEqual(r["beta_cm"], slope)
                self.assertAlmostEqual(r["ratio_rad"], slope/1.5)
                self.assertAlmostEqual(r["beta_rad"], slope/1.5)
                self.assertAlmostEqual(r["scale_exponent"], float(slope > 1))
                self.assertAlmostEqual(r["amp_small_rad"], TAU*r["amp_small_cm"]/60)
                self.assertAlmostEqual(r["amp_large_rad"], TAU*r["amp_large_cm"]/90)

    def test_subtract_second_moments_before_division(self):
        t = np.arange(len(self.small))/FS
        noise = np.column_stack([np.sin(TAU*3*t), np.cos(TAU*7*t)])
        samples = dict(observed=(self.small+noise, self.small+3*noise),
                       theta_replay=(noise, 3*noise))
        rows = exp.scale_rows(samples, (60., 90.), self.w)
        for r in rows:
            if r["measure"] == "broadband" and r["control"] == "theta_excess":
                self.assertAlmostEqual(r["ratio_cm"], 1.)
                self.assertAlmostEqual(r["beta_cm"], 1.)
                self.assertAlmostEqual(r["var_small_cm2"], 4.5 if r["axis"] == "par" else 2.)

    def test_negative_excess_is_undefined_and_ties_are_flagged(self):
        r = exp.scale_metrics([-1., 2., .5], 60., 90.)
        self.assertIsNone(r["ratio_cm"])
        self.assertIsNone(r["amp_small_cm"])
        self.assertIsNone(r["beta_rad"])
        self.assertEqual(r["var_small_cm2"], -1.)
        tied = exp.scale_metrics([1., 1., 1.], 60., 60.)
        self.assertFalse(tied["distinct_scales"])
        self.assertIsNone(tied["scale_exponent"])

    def test_paired_and_rat_intervals(self):
        rows = [dict(axis="perp", measure="sweep_band", control="observed",
                     rat="q" if i == 0 else "r", **exp.scale_metrics([1, 1, .8], 50, 75+i))
                for i in range(7)]
        summary = exp.scale_summary(rows, 10)[0]
        self.assertEqual(summary["paired"]["ratio_cm"]["ci95"], [1., 1.])
        self.assertEqual(summary["equal_rat"]["ratio_cm"]["n_rats"], 2)
        self.assertAlmostEqual(summary["paired"]["beta_cm"]["mean"], .8)
        self.assertIn("metric", summary["descriptive_pattern"])


class WallAndLagTest(unittest.TestCase):
    def test_robust_box_and_signed_left_normal(self):
        t = np.arange(10000)/FS
        xy = .75+.75*np.column_stack([np.sin(t), np.cos(t)])
        xy[0] = [10., -10.]
        box = exp.arena_box(xy)
        np.testing.assert_allclose(box, [[0., 0.], [150., 150.]], atol=.01)
        positions = np.array([[140., 70.], [10., 70.], [70., 140.], [70., 10.],
                              [70., 10.], [140., 70.], [75., 75.]])
        headings = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.],
                             [-1., 0.], [1., 0.], [1., 0.]])
        gap, side, para = exp.wall_geometry(positions, headings, np.array([[0, 0], [150, 150]]))
        np.testing.assert_array_equal(gap, [10]*6+[75])
        np.testing.assert_array_equal(side, [-1, 1, 1, -1, 1, 0, 0])
        np.testing.assert_array_equal(para[:6], [True]*5+[False])
        with self.assertRaises(ValueError):
            exp.arena_box(np.zeros((20, 2)))

    def test_shift_away_and_toward_with_parallel_restriction(self):
        n = 3600
        rng = np.random.default_rng(376)
        side = rng.choice([-1., 1.], n)
        distance = np.tile([12., 39., 12., 27.], n//4)
        parallel = np.tile([True, True, False, True], n//4)
        frame = e14.TurnFrame.build(np.zeros(n), np.full(n, .3), np.arange(n), 23, 99)
        signal = -side*(distance < 25)
        signal[~parallel] *= -3
        traces = np.column_stack([signal, -signal])
        rows = exp.wall_shift_rows(frame, traces, distance, side, parallel)
        observed = {r["region"]: r for r in rows if r["control"] == "observed"}
        self.assertAlmostEqual(observed["near_parallel"]["away_cm"], 1.)
        self.assertAlmostEqual(observed["center_parallel"]["away_cm"], 0.)
        self.assertEqual(observed["near_minus_center"]["away_shift_p"], .01)
        self.assertAlmostEqual(rows[-1]["away_cm"], -1.)
        self.assertEqual(observed["near_parallel"]["n_windows"], n//4)

    def test_bidirectional_lags_and_no_gap_crossing(self):
        n = 6000
        rng = np.random.default_rng(4828)
        omega = rng.normal(0, 4, n)
        angle = mec.wrap(np.cumsum(omega)/FS)
        grid = np.arange(n)
        grid[n//2:] += 40
        frame = e14.TurnFrame.build(angle, np.full(n, .4), grid, 13, 9)
        traces = np.column_stack([np.roll(omega, -20), -np.roll(omega, 15)])
        regions = np.repeat([10., 60.], n//2)
        rows = exp.lag_profile(frame, traces, regions)
        for region in ("all", "near", "center"):
            curve = [r for r in rows if r["region"] == region and r["measure"] == "omega"]
            self.assertEqual(tuple(r["tau_ms"] for r in curve[::2]), exp.LAGS)
            self.assertEqual(curve[0]["n_windows"], (n//2-101)*(2 if region == "all" else 1))
            for c, lag, sign in (("observed", 200, 1.), ("theta_replay", -150, -1.)):
                hit = next(r for r in curve if r["control"] == c and r["tau_ms"] == lag)
                self.assertAlmostEqual(hit["raw_r"], sign)
                self.assertAlmostEqual(hit["partial_r"], sign)
            self.assertAlmostEqual(curve[12]["partial_r"], 0., delta=.06)
        self.assertEqual(sum(r["measure"] == "turn" for r in rows), 6)

    def test_pooled_shift_null_keeps_shared_recording_shifts(self):
        groups = [("a", [1., 0., 2., 0.]), ("a", [1., 0., 2., 0.]),
                  ("b", [1., 0., -2., 0.])]
        rows = [dict(rat=rat, _distribution=np.array(v), **exp.shift_stats(np.array(v)))
                for rat, v in groups]
        pooled = exp.pooled(rows, ())
        self.assertTrue(all("_distribution" not in r for r in pooled))
        self.assertEqual(pooled[0]["away_shift_p"], .5)
        self.assertEqual(pooled[-1]["away_shift_p"], .25)
        self.assertEqual(pooled[-1]["shift_mean_cm"], 0.)

    def test_partial_omega_controls_curvature_on_both_sides(self):
        rng = np.random.default_rng(3)
        n = 8000
        omega = rng.normal(0, 1, n)
        for j in range(1, n):
            omega[j] += .92*omega[j-1]
        angle = mec.wrap(np.cumsum(omega)/FS)
        frame = e14.TurnFrame.build(angle, np.full(n, .3), np.arange(n), 13, 3)
        x = np.roll(omega, 1)+rng.normal(0, .1, n)
        rows = exp.lag_profile(frame, np.column_stack([x, x]), np.full(n, 80.))
        zero = next(r for r in rows if r["tau_ms"] == 0)
        self.assertGreater(zero["raw_r"], .85)
        self.assertLess(abs(zero["partial_r"]), .05)


class SpikingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = {h: exp.can_trial(h, exp.ADAPT, 6, 19) for h in e14.PACING}
        cls.intact = cls.trials[8]
        cls.off = exp.can_trial(8., 0., 6, 19)

    def test_nonnegative_recurrent_kernel_and_actual_spikes(self):
        modes = exp.torus_modes()
        kernel = 1+(2/3)*(modes[1:].T @ modes[1:])
        self.assertGreaterEqual(kernel.min(), -1e-12)
        self.assertEqual(kernel.shape, (400, 400))
        self.assertAlmostEqual(kernel.max(), 3.)
        rate, path = exp.spike_moments(8., exp.ADAPT, .4, 1)
        counts = rate[:, 0]*exp.SIDE**2/FS
        np.testing.assert_allclose(counts, np.rint(counts), atol=1e-10)
        self.assertGreater(counts.max(), 0.)
        self.assertEqual(path.shape, (40, 2))
        np.testing.assert_array_equal(exp.spike_moments(8., exp.ADAPT, .4, 1)[0], rate)
        self.assertFalse(np.array_equal(exp.spike_moments(8., exp.ADAPT, .4, 2)[0], rate))

    def test_bump_stability_and_translation_through_seams(self):
        rotated = exp.can_trial(8., exp.ADAPT, 5, 112, angle=.34)
        for r in [*self.trials.values(), self.off, rotated]:
            self.assertTrue(r["stable"])
            self.assertGreater(r["min_resultant"], .1)
            self.assertGreater(r["min_rate_hz"], 1.)
            self.assertLess(r["max_rate_hz"], 100.)
            self.assertAlmostEqual(r["velocity_par_cm_s"], 25., delta=1.)
            self.assertLess(abs(r["velocity_perp_cm_s"]), 1.)
            self.assertLess(r["rms_tracking_cm"], 15.)

    def test_theta_and_subharmonic_versus_ablation(self):
        x, y = self.intact, self.off
        self.assertAlmostEqual(x["f_par_hz"], 8., delta=.2)
        self.assertAlmostEqual(x["f_perp_hz"], 4., delta=.3)
        self.assertGreater(x["forward_fraction"], .5)
        self.assertGreater(x["half_fraction"], .5)
        self.assertLess(x["r_perp_120"], -.5)
        self.assertGreater(x["r_perp_240"], .4)
        self.assertGreater(x["perp_over_par_120"], 2.)
        self.assertGreater(x["amp_perp_cm"], 5*y["amp_perp_cm"])
        self.assertGreater(x["rebound_r"], y["rebound_r"]+.8)
        self.assertGreater(x["half_power_cm2"], 10*y["half_power_cm2"])
        self.assertGreater(y["forward_fraction"], .7)

    def test_pacing_comparison_reports_both_hypotheses(self):
        rows = exp.can_summary([*self.trials.values(), self.off])
        self.assertEqual(len(rows), 4)
        eight = next(r for r in rows if r["theta_hz"] == 8 and r["g_adapt"])
        self.assertEqual(eight["closer_frequency"], "tie")
        self.assertEqual(eight["paired_seeds"], 1)
        self.assertGreater(eight["intact_minus_ablated_rebound_r"], .8)
        for r in rows:
            h = r["theta_hz"]
            self.assertEqual(r["stable_seeds"], 1)
            self.assertAlmostEqual(r["f_par_hz"], h, delta=.3)
            self.assertAlmostEqual(r["half_mae_hz"], abs(r["f_perp_hz"]-h/2))
            self.assertAlmostEqual(r["fixed4_mae_hz"], abs(r["f_perp_hz"]-4))
        with self.assertRaises(ValueError):
            exp.can_trial(8, exp.ADAPT, .2, 19)


def archive_fixture(path):
    """Four recording layouts with a true tracking gap and local cell numbering."""
    rng = np.random.default_rng(156)
    t = np.arange(12800)/FS+.005
    x = .75+.75*np.cos(.49*t)
    y = .75+.75*np.sin(.71*t)
    session = "#1, open_field_1, start=0, end=128, valid_times=[0,94;96,128]\n"
    f = np.repeat([7., 8., 9., 8.]*4, 800)
    phase = TAU*np.cumsum(f)/FS
    gardner, _, _ = mec.wave3()
    with zipfile.ZipFile(path, "w") as zf:
        for (_, member, txt), n in zip(gardner.RECORDINGS, (2, 3, 3, 1)):
            arrays = dict(t=t, x=x, y=y)
            for k in range(n):
                spacing = .55+.23*k
                source = np.column_stack([x+.02*np.cos(phase), y+.04*np.sin(.5*phase)])
                coords = source @ exp.WAVES.T*(.60/spacing)
                cells = {}
                for j in range(18):
                    a, b = rng.uniform(-np.pi, np.pi, 2)
                    field = np.cos(coords-[a, b, a+b]).sum(1)
                    rate = (10+2*field)*(1+.8*np.cos(phase))
                    cells[j] = np.repeat(t, rng.poisson(rate/FS))
                arrays[f"spikes_mod{k+1}"] = cells
            data = io.BytesIO()
            np.savez(data, **arrays)
            zf.writestr(member, data.getvalue())
            zf.writestr(txt, session)


@unittest.skipUnless(importlib.util.find_spec("h5py"), "Exp 5 archive reader imports h5py")
class ArchiveTest(unittest.TestCase):
    def test_nine_days_seven_pairs_and_output_schema(self):
        with tempfile.TemporaryDirectory() as name:
            temp = Path(name)
            archive = temp/"synthetic.zip"
            archive_fixture(archive)
            gardner, _, theta = mec.wave3()
            jobs = list(theta.jobs(archive, 2, 1))
            records = []
            for rec in gardner.RECORDINGS:
                names = [job[4] for job in jobs if job[1] == rec[0]]
                records.append(exp.analyze_recording(archive, rec, names, 12, 9, 2))
            trial = exp.can_trial(8., exp.ADAPT, 4, 2)
            out = temp/"tables"
            exp.write_outputs(out, records, [trial], 12, 9, 2, 0.)
            report = json.loads((out/"exp17_mec_pacing_results.json").read_text())
            self.assertEqual(report["module_days"], 9)
            self.assertEqual(report["simultaneous_pairs"], 7)
            self.assertTrue(all(r["matches_150cm"] for r in report["inventory"]))
            self.assertTrue(all(r["held_blocks"] == 2 for r in report["inventory"]))
            self.assertEqual(len(list(out.iterdir())), 5)

            def read(suffix):
                path = out/f"exp17_{suffix}.csv"
                with path.open() as fp:
                    rows = list(csv.DictReader(fp))
                self.assertEqual(len(rows), report["csv_rows"][path.name])
                return rows

            pacing = read("theta_freq_stratification")
            self.assertEqual(sum(r["level"] == "unit" for r in pacing), 9*2*3*2)
            self.assertEqual(sum(r["level"] == "equal_rat" for r in pacing), 12)
            self.assertTrue(any(r["f_perp_hz"] for r in pacing))
            scale = [r for r in read("scale_invariance_cm_vs_rad") if r["level"] == "unit"]
            self.assertEqual(len(scale), 7*2*2*3)
            for r in scale:
                self.assertGreaterEqual(float(r["lambda_ratio"]), 1.)
                self.assertNotIn(r["theta_source"], r["unit"].split("+"))
            wall = read("wall_and_lag_dissection")
            self.assertEqual({int(r["tau_ms"]) for r in wall if r["measure"] == "omega"},
                             set(exp.LAGS))
            self.assertTrue(any(r["away_shift_p"] for r in wall))
            self.assertTrue(any(r["away_shift_p"] for r in wall if r["level"] == "equal_rat"))
            self.assertTrue(all(not r["partial_shift_p"] for r in wall if r["level"] != "unit"))
            for kind, n in (("single", 9), ("consensus", 7)):
                self.assertEqual(len({(r["recording"], r["unit"]) for r in wall
                                      if r["kind"] == kind and r["level"] == "unit"}), n)
            self.assertEqual(len(read("spiking_2d_can_pacing")), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
