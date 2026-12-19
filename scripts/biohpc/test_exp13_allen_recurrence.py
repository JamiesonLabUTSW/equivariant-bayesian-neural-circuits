#!/usr/bin/env python3
"""Seeded Exp 13 controls and end-to-end NWB tests. Requires the Exp 11 stack."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import exp13_allen_recurrence_hierarchy as e
import h5py
import numpy as np


def synthetic(sharpen=False, repeats=12, cells=32, seed=7013):
    """Four tuning templates plus a zero-sum, orthogonal OOD component.

    In the feedforward null, only the rate changes. In the sharpening case
    the signal moves farther out of the same subspace as the rate falls.
    """
    rng = np.random.default_rng(seed)
    n = 5 * repeats * 24
    angles = np.resize(e.exp11.ANGLES, 2*n)
    stim = np.repeat(["grating", "dots", "coherent", "shuffled", "flash"],
                     [n, n//4, n//4, n//4, n//4])
    c = np.ones(2*n)
    c[:n] = np.tile(np.repeat(e.CONTRASTS, 4), 5*repeats)
    theta = np.where(stim == "grating", angles, np.nan)
    trials = e.Trials(stim, c, theta)
    units = np.arange(cells)
    tuned = .8 + .8 * (units % 4 == angles[:, None] // 45)
    off = np.where((units // 4) % 2, 1., -1.)
    amplitudes = (.06, .32, .60, .60) if sharpen else (.28,) * 4
    bins = {}
    for window, rate, amp in zip(e.WINDOWS, (4., 2., 1., 1.), amplitudes):
        mu = tuned + amp * (~trials.ref)[:, None] * off
        bins[window] = rng.poisson(rate * mu)
    bins[e.FULL] = sum(bins.values())
    return bins, trials


def effects(sharpen):
    bins, trials = synthetic(sharpen)
    rows, _ = e.timecourse(bins, trials, "42", "VISp", 171)
    return {(r["matching"], r["detector"]): r["delta_auroc"] for r in rows
            if r["kind"] == "delta" and r["window"] == "w2_sust" and r["subset"] == "all"}


class TimingControls(unittest.TestCase):
    def test_pure_feedforward(self):
        delta = effects(False)
        for detector in (e.ANS, e.VS):
            raw = delta["unthinned", detector]
            matched = delta["binomial_thinned", detector]
            print(f"Feedforward {detector} raw {raw:+.4f} thinned {matched:+.4f}", flush=True)
            self.assertLess(raw, -.05)
            self.assertAlmostEqual(matched, 0., delta=.04)

    def test_recurrent_sharpening(self):
        delta = effects(True)
        for detector in (e.ANS, e.VS):
            matched = delta["binomial_thinned", detector]
            print(f"Sharpening {detector} thinned {matched:+.4f}", flush=True)
            self.assertGreater(matched, .10)

    def test_exact_conditional_binomial(self):
        a = np.tile([1, 3, 6], (4000, 1))
        b = np.tile([2, 2, 1], (4000, 1))
        b[0] = 0
        a[1] = 0
        a[2] = b[2]
        x, y = e.thin_pair(a, b, np.random.default_rng(0))
        self.assertTrue((x <= a).all() and (y <= b).all())
        np.testing.assert_equal(x.sum(1), np.minimum(a.sum(1), b.sum(1)))
        np.testing.assert_equal(x.sum(1), y.sum(1))
        np.testing.assert_allclose(x[3:].mean(0), [.5, 1.5, 3.], atol=.04)
        np.testing.assert_equal(x[2], y[2])
        b[:1000] += 7
        after = e.thin_pair(a, b, np.random.default_rng(0))
        np.testing.assert_equal(x[1000:], after[0][1000:])
        np.testing.assert_equal(y[1000:], after[1][1000:])

    def test_fast_scores_match_exp11_in_all_windows(self):
        bins, trials = synthetic(repeats=1)
        for window in e.WINDOWS:
            x = bins[window]
            scores, flags, phi = e.short_crossfit(x, trials)
            expected, decisions, folds = e.exp11.crossfit(
                x, trials.stim, trials.contrast, trials.theta)
            self.assertAlmostEqual(phi, np.mean([r["phi_pop"] for r in folds]))
            for key in e.SHORT:
                np.testing.assert_allclose(scores[key], expected[key], atol=1e-12)
                np.testing.assert_equal(flags[key], decisions[key])

    def test_five_fold_isolation_every_window(self):
        bins, trials = synthetic(repeats=2)
        for window in e.WINDOWS:
            x = bins[window]
            scores, flags, _ = e.short_crossfit(x, trials)
            seen = np.zeros(len(x), int)
            for fit, cal, test in trials.splits():
                seen[test] += 1
                self.assertFalse(np.any(fit & (test | cal | ~trials.ref)))
                self.assertFalse(np.any(cal & (test | ~trials.ref)))
                # Corrupt all OOD, change held-out grating labels and counts,
                # and preserve one held-out grating as a sentinel.
                probe = np.flatnonzero(trials.ref & test)[0]
                xx, theta = x.copy(), trials.theta.copy()
                xx[~trials.ref | test] = 333
                xx[probe] = x[probe]
                theta[test | cal] = 90
                changed = e.Trials(trials.stim, trials.contrast, theta)
                y, f, _ = e.short_crossfit(xx, changed)
                for key in e.SHORT:
                    self.assertEqual(y[key][probe], scores[key][probe])
                    self.assertEqual(f[key][probe], flags[key][probe])
                # Calibration counts can change only the decision for this fifth.
                xx[cal] += 1000
                y, _, _ = e.short_crossfit(xx, changed)
                for key in e.SHORT:
                    self.assertEqual(y[key][probe], scores[key][probe])
            np.testing.assert_equal(seen, np.ones(len(x)))
            relabeled = trials.stim.copy()
            relabeled[~trials.ref] = relabeled[~trials.ref][::-1]
            shifted, _, _ = e.short_crossfit(x, e.Trials(relabeled, trials.contrast, trials.theta))
            for key in e.SHORT:
                np.testing.assert_equal(shifted[key][trials.ref], scores[key][trials.ref])

    def test_exp8_auroc_and_match_equivalence(self):
        bins, t = synthetic(repeats=1)
        x = bins["w2_sust"]
        scores, flags, _ = e.short_crossfit(x, t)
        measured = e.metrics(x, t, "8", scores, flags, e.exp11.SUBSETS)
        expected = e.exp11.wave3().benchmark(x, t.stim, t.contrast, scores, flags, "8", "full_qc")
        for row in expected:
            if row["target"] not in e.TARGETS:
                continue
            val = measured[row["score"], row["subset"]]
            i = e.TARGETS.index(row["target"])
            np.testing.assert_allclose(val["auc"][i], row["auroc"], atol=1e-14)
            self.assertEqual(val["n_target"][i], row["n_target"])
            self.assertEqual(val["n_ref"][i], row["n_reference"])
        self.assertEqual(e.auroc(np.array([0, 1]), np.array([0, 1])), .5)


class Inference(unittest.TestCase):
    def test_unit_counts_draws_and_qc(self):
        def selections(good, draws=8):
            return {(qc, mode): rows for qc, mode, rows in
                    e.selections(good, "143", "LGd", draws, 202611)}

        self.assertFalse(selections(np.ones(19, bool)))
        self.assertEqual(len(selections(np.ones(20, bool))), 2)
        for size in (30, 50):
            mode = "matched_" + str(size)
            self.assertNotIn(("full_qc", mode), selections(np.ones(size-1, bool)))
            for row in selections(np.ones(size, bool))["full_qc", mode]:
                np.testing.assert_equal(row, np.arange(size))
            good = np.arange(77) % 3 != 1
            draws = selections(good)["full_qc", mode]
            self.assertEqual(len(set(map(tuple, draws))), 8)
            for i, row in enumerate(draws):
                self.assertEqual(len(set(row)), size)
                np.testing.assert_equal(row, e.exp11.matched_indices(77, size, 202611, "143", "LGd", i))
            np.testing.assert_equal(draws[:2], selections(good, 2)["full_qc", mode])
            self.assertNotIn(("good_only", "matched_50"), selections(good))
            for row in selections(good)["good_only", "matched_30"]:
                self.assertEqual(len(row), 30)
                self.assertTrue(good[row].all())

    def test_exact_spearman_and_ties(self):
        scores = list(e.HIERARCHY.values())
        result = e.exp11.exact_spearman(scores, scores[::-1])
        self.assertEqual((result["rho"], result["n_permutations"]), (-1., 40320))
        self.assertAlmostEqual(result["p_exact"], 2/math.factorial(8))
        tied = e.exp11.exact_spearman(scores[:5], [1, 1, 2, 2, np.nan])
        self.assertAlmostEqual(tied["rho"], np.sqrt(.8))
        self.assertAlmostEqual(tied["p_exact"], 8/24)

    def test_paired_inference(self):
        pairs = [(0., .2)] * 8 + [(np.nan, 1.)]
        result = e.paired_summary(pairs, 1, 512)
        self.assertEqual(result["n_sessions"], 8)
        for k in ("delta", "ci_low", "ci_high"):
            self.assertAlmostEqual(result[k], .2)
        for k in ("p_sign_flip", "p_wilcoxon"):
            self.assertAlmostEqual(result[k], 2/256)
        np.testing.assert_equal(e.paired_tests([1, -1, 0], 1), [1., 1.])
        np.testing.assert_equal(e.paired_tests([0, 0], 1), [1., 1.])
        self.assertTrue(np.isnan(e.paired_summary([], 1, 64)["delta"]))
        self.assertTrue(np.isnan(e.paired_summary([(0., .2)], 1, 64)["ci_low"]))

    def test_simultaneous_contrasts_and_target_support(self):
        rows = []
        for sid, areas in (("1", {"LGd": .4, "LP": .6, "VISp": .6, "VISam": .8}),
                           ("2", {"LGd": .6, "VISp": .7, "VISl": .9}),
                           ("3", {"VISam": .1})):
            for area, value in areas.items():
                row = dict(session=sid, area=area, n_units=30, qc="full_qc", mode="full",
                           detector=e.VS, subset=e.EXACT, phi_pop=.5)
                row.update(zip(e.AUC_COLS, [value, np.nan, np.nan, np.nan]))
                row.update(zip(e.FPR_COLS, np.linspace(.01, .07, 6)))
                rows.append(row)
        areas, tests, contrasts = e.hierarchy_summary(rows, 1, 128)
        self.assertEqual(tests[0]["n_areas"], 5)
        self.assertAlmostEqual(areas[0]["fpr_tilt"], .06)
        for item in contrasts:
            self.assertEqual(item["n_sessions"], 2)
            self.assertAlmostEqual(item["delta"], .2)
        a, b = e.paired_means(np.array([.5, .8, np.nan]), np.array([.7, np.nan, .1]))
        self.assertEqual((a, b), (.5, .7))


class StateAndCoupling(unittest.TestCase):
    def test_running_minus_stationary(self):
        bins, trials = synthetic(repeats=4)
        # Alternate blocks to retain all orientations and contrasts in each state.
        speed = np.where((np.arange(len(trials.stim)) // 24) % 2, 5., 1.99)
        designs, info = e.state_designs(trials, speed)
        self.assertEqual(len(designs), 2)
        self.assertEqual(info["running"]["n_reference"], 240)
        x = bins[e.FULL].copy()
        # Alternating four-cell blocks perturb every orientation equally.
        x[(speed >= 5) & ~trials.ref] += 100 * ((np.arange(x.shape[1]) // 4) % 2)
        flags = np.zeros(len(speed))
        flags[(speed >= 5) & (trials.contrast == 1)] = 1
        rows = {r["metric"]: r for r in e.behavior_rows(x, designs, "143", "VISp", flags)}
        self.assertEqual(rows["nb_z_eb_fpr_tilt"]["delta"], 1)
        self.assertGreater(rows["anscombe_auroc"]["delta"], .01)
        self.assertGreater(rows["nb_vs_auroc"]["delta"], .01)
        self.assertIn("alpha_hat", rows)
        self.assertTrue(np.isfinite(rows["nb_z_eb_state_refit_fpr_tilt"]["delta"]))
        speed[speed < 2] = 2
        designs, _ = e.state_designs(trials, speed)
        self.assertFalse(list(e.behavior_rows(x, designs, "143", "VISp", flags)))

    def test_trial_minima_and_small_calibration(self):
        bins, trials = synthetic(repeats=2)
        speed = np.zeros(len(trials.stim))
        speed[:30] = 5
        speed[-20:] = 5
        designs, _ = e.state_designs(trials, speed)
        self.assertEqual(len(designs), 2)
        out = {r["metric"]: r for r in e.behavior_rows(
            bins[e.FULL], designs, "143", "VISp", np.zeros(len(speed)))}
        self.assertTrue(np.isnan(out["nb_z_eb_state_refit_fpr_tilt"]["delta"]))
        self.assertEqual(out["nb_z_eb_fpr_tilt"]["delta"], 0.)
        for i in (0, -1):
            altered = speed.copy()
            altered[i] = 2
            _, info = e.state_designs(trials, altered)
            self.assertEqual(info["running"]["status"], "insufficient_trials")

    def test_partial_correlation_controls_both_counts_and_fold(self):
        rng = np.random.default_rng(123)
        n = 6000
        fold = np.arange(n) % 5
        nx, ny = rng.poisson(10, (2, n))
        a, b, z = rng.normal(size=(3, n))
        x = 2*nx + ny + fold + a
        y = nx + 2*ny + fold + b
        self.assertGreater(np.corrcoef(x, y)[0, 1], .75)
        r, used = e.partial_correlation(x, y, nx, ny, fold)
        self.assertEqual(used, n)
        self.assertAlmostEqual(r, 0., delta=.04)
        shared, _ = e.partial_correlation(x+z, y+z, nx, ny, fold)
        self.assertAlmostEqual(shared, .5, delta=.04)
        self.assertTrue(np.isnan(e.partial_correlation(x*0, y, nx, ny, fold)[0]))

    def test_shared_orthogonal_spike_signal_survives_count_control(self):
        rng = np.random.default_rng(507)
        _, trials = synthetic(repeats=20)
        n = len(trials.stim)
        units = np.arange(32)
        angle = np.arange(n)[:, None] % 4
        tuned = .8 + .8 * (angle == units % 4)
        off = np.where((units // 4) % 2, 1., -1.)
        take = trials.stim == "dots"

        def fit(latent):
            # Both latent states have the same expected total spike count.
            mu = tuned + .65 * (take * latent)[:, None] * off
            k = rng.poisson(4 * mu)
            scores, _, _ = e.short_crossfit(k, trials)
            return scores[e.ANS][take], k[take].sum(1)

        factor = rng.integers(0, 2, n)
        a, count_a = fit(factor)
        for shared in (False, True):
            b, count_b = fit(factor if shared else rng.integers(0, 2, n))
            r, _ = e.partial_correlation(a, b, count_a, count_b, trials.fold[take])
            if shared:
                self.assertGreater(r, .5)
            else:
                self.assertLess(abs(r), .1)

    def test_coupling_strata_and_triad(self):
        rng = np.random.default_rng(501)
        _, trials = synthetic(repeats=10)
        n = len(trials.stim)
        latent = rng.normal(size=n)
        data = {}
        for area in ("VISp", "LGd", "VISam"):
            data[area] = {}
            for w in ("w0_ff", "w2_sust"):
                base = 1000 * trials.contrast + 100 * trials.ref
                factor = latent * (w == "w2_sust")
                total = rng.poisson(5, n)
                data[area][w] = (base + factor + total + rng.normal(size=n), total)
        rows = list(e.coupling_rows(data, trials, "8"))
        self.assertEqual(len(rows), 2 * (6 + 4))
        self.assertLess(abs(np.mean([r["value_a"] for r in rows])), .06)
        self.assertGreater(np.mean([r["value_b"] for r in rows]), .4)
        del data["LGd"]
        self.assertFalse(list(e.coupling_rows(data, trials, "8")))


def mini_nwb(path, sid, sizes, running=True):
    """Write the Allen fields used by Exp 6B, including segmented movie frames."""
    allen = e.exp11.wave3().allen
    rng = np.random.default_rng(int(sid))
    with h5py.File(path, "w") as f:
        f["general/session_id"] = str(sid)
        if sid in allen.SESSIONS:
            f["general/subject/genotype"] = allen.GENES[allen.SESSIONS[sid]] + "-test"
        start = 0
        for name, table in allen.TABLES.items():
            g = f.create_group("intervals/" + table + "_presentations")
            n = {"grating": 360, "blank": 2}.get(name, 80)
            t = start + np.arange(n, dtype=float)
            if name in ("coherent", "shuffled"):
                g["stimulus_block"] = np.repeat(np.arange(n), 2)
                g["frame"] = np.tile([0, 1], n)
                t = np.repeat(t, 2) + np.tile([0., .21], n)
            if name == "grating":
                g["orientation"] = np.resize(e.exp11.ANGLES, n)
                g["contrast"] = np.tile(np.repeat(allen.CONTRAST, 4), 10)
            elif name != "blank":
                g["contrast"] = np.full(len(t), .8 if name == "flash" else 1.)
            g["start_time"] = t
            g["stop_time"] = t + (.21 if len(t) != n else .5)
            start += n
        f["intervals/invalid_times/start_time"] = [15.035, 16.32]
        f["intervals/invalid_times/stop_time"] = [15.04, 16.4]
        if running:
            t = np.arange(start, dtype=float)
            velocity = np.where((t // 36) % 2, -10., 2.)
            v = f.create_dataset("processing/running/running_speed/data", data=velocity)
            v.attrs.update(unit="cm/s", conversion=.5)
            f["processing/running/running_speed/timestamps"] = t
            f["processing/running/running_speed_end_times/timestamps"] = t + .5
        electrodes = f.create_group("general/extracellular_ephys/electrodes")
        electrodes["id"] = np.arange(len(sizes)) + 100
        electrodes["location"] = np.array(list(sizes), dtype="S")
        u = f.create_group("units")
        count = sum(sizes.values())
        u["id"] = np.arange(count)
        u["peak_channel_id"] = np.repeat(electrodes["id"][:], list(sizes.values()))
        u["snr"] = np.full(count, 2.)
        u["isi_violations"] = np.full(count, .1)
        u["presence_ratio"] = np.ones(count)
        u["quality"] = np.where(np.arange(count) % 16, b"good", b"noise")
        spikes = []
        for _ in range(count):
            k = rng.poisson(rng.uniform(.5, 3.), start)
            times = np.repeat(np.arange(start), k) + rng.random(k.sum()) * .3
            spikes.append(np.sort(times))
        u["spike_times"] = np.concatenate(spikes)
        u["spike_times_index"] = np.cumsum([len(s) for s in spikes])


class LoaderAndCLI(unittest.TestCase):
    def test_onset_and_half_open_edges(self):
        spikes = np.r_[.02, e.EDGES, 2 + e.EDGES, 2.105]
        spikes.sort()
        bins = e.bin_population(spikes, [0, len(spikes)], [0], np.array([2., 0.]))
        np.testing.assert_equal(bins[e.FULL][:, 0], [6, 5])
        for i, w in enumerate(e.WINDOWS):
            np.testing.assert_equal(bins[w][:, 0], [1 + (i == 1), 1])

    def test_nwb_trial_inventory_qc_and_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session_42.nwb"
            mini_nwb(path, "42", {"LGd": 20, "LP": 19, "VISp": 32})
            with self.assertRaises(ValueError):
                e.read_session(path, "43")
            trials, populations, speed, info = e.read_session(path, "42")
            self.assertEqual(set(populations), {"LGd", "VISp"})
            self.assertEqual(info["full_qc"]["LP"], 19)
            self.assertEqual(info["good_only"]["VISp"], 30)
            self.assertEqual(trials.ref.sum(), 239)
            self.assertEqual(info["inventory"]["grating"]["invalid"], 1)
            self.assertEqual(info["inventory"]["coherent"]["analyzed"], 80)
            self.assertEqual(info["inventory"]["shuffled"]["analyzed"], 80)
            self.assertEqual(info["running_speed"], "recorded_intervals")
            np.testing.assert_allclose(np.unique(speed), [1., 5.])
            self.assertEqual(len(e.state_designs(trials, speed)[0]), 2)

    def test_speed_coverage_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp)/"test.nwb", "w") as f:
                t = np.array([0., 1.])
                v, status = e.running_speed(f, t)
                self.assertTrue(np.isnan(v).all())
                self.assertEqual(status, "missing_running_speed")
                g = f.create_group("processing/running/running_speed")
                g["data"] = [-.08, .02, .1, .15, .12, np.nan]
                g["data"].attrs["unit"] = "m/s"
                g["timestamps"] = [.03, .13, .23, .8, 1., 1.1]
                v, status = e.running_speed(f, t)
                self.assertEqual(status, "inferred_end_times")
                self.assertAlmostEqual(v[0], (.8 + .2 + .5)/.25)
                self.assertTrue(np.isnan(v[1]))
                g["data"].attrs["unit"] = "unknown"
                self.assertEqual(e.running_speed(f, t)[1], "unknown_speed_unit")

    def test_discovery_and_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                e.discover(root)
            for name in ("session_51.nwb", "session_7.nwb", "unrelated.nwb", "session_1.txt"):
                (root / name).touch()
            self.assertEqual([sid for sid, _ in e.discover(root)], ["7", "51"])
            self.assertEqual(e.discover(root, ["51"])[0][0], "51")
            self.assertEqual(e.discover(root, ["7,51"]), e.discover(root, ["51", "7"]))
            with self.assertRaises(ValueError):
                e.discover(root, ["42"])

    def test_empty_tables_keep_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tables, report = e.summarize([({"session": "42"}, [], [], [])], 1, 128)
            e.write_results(root, tables, report)
            for name, fields in e.CSV_FIELDS.items():
                with (root/f"exp13_{name}.csv").open() as fp:
                    self.assertEqual(list(csv.reader(fp)), [list(fields)])

    def test_multiprocess_cli_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "results"
            mini_nwb(root/"session_42.nwb", "42", {"LGd": 30, "VISp": 51, "VISam": 35})
            mini_nwb(root/"session_43.nwb", "43", {"VISp": 20}, running=False)
            cmd = [sys.executable, e.__file__, "--allen-dir", str(root), "--out-dir", str(out),
                   "--workers", "2", "--bootstrap", "128", "--n-subsamples", "2"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            print(proc.stdout.strip(), flush=True)
            summary = out/"exp13_allen_recurrence_results.json"
            self.assertLess(summary.stat().st_size, 3000000)
            report = json.loads(summary.read_text())
            self.assertEqual([s["session"] for s in report["sessions"]], ["42", "43"])
            self.assertEqual(report["sessions"][1]["running_speed"], "missing_running_speed")
            self.assertTrue(report["coupling"] and report["behavior"])
            self.assertEqual({r["n_sessions"] for r in report["behavior"]}, {0, 1})
            self.assertEqual(len(report["timecourse"]), 3*4*3*2)
            self.assertEqual(len(report["window_contrasts"]), 3*2*2*3*2)
            for row in report["window_contrasts"]:
                if row["matching"] == "binomial_thinned":
                    self.assertEqual(row["max_abs_spike_gap"], 0)
            self.assertTrue(report["hierarchy_contrasts"] and report["hierarchy_correlations"])
            self.assertEqual(len(list(out.iterdir())), 4)

            def table(label):
                with (out/f"exp13_{label}.csv").open() as fp:
                    return list(csv.DictReader(fp))

            a = table("hierarchy_15sess")
            self.assertEqual({r["detector"] for r in a}, set(e.DETECTORS))
            self.assertEqual({r["mode"] for r in a}, {"full", "matched_30", "matched_50"})
            self.assertEqual({r["qc"] for r in a}, {"good_only", "full_qc"})
            b = table("ff_vs_recurrent_timecourse")
            self.assertEqual({r["window"] for r in b}, set(e.WINDOWS))
            for row in b:
                if row["matching"] == "binomial_thinned":
                    self.assertEqual(int(row["max_abs_spike_gap"]), 0)
                    for name in ("reference_mean_spikes", "ood_mean_spikes"):
                        self.assertEqual(row[name], row["ff_" + name])
                    if row["delta_auroc"]:
                        self.assertAlmostEqual(float(row["delta_auroc"]),
                                               float(row["auroc"]) - float(row["ff_auroc"]))
            c = table("behavior_and_coupling")
            self.assertEqual({r["kind"] for r in c}, {"behavior", "coupling"})
            self.assertEqual({r["session"] for r in c}, {"42"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
