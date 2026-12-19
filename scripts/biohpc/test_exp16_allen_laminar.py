#!/usr/bin/env python3
"""CPU controls for Exp 16. No Allen files needed. NWB tests require h5py."""
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import exp16_allen_laminar_celltype_temporal as e
import numpy as np

HAS_H5 = importlib.util.find_spec("h5py") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def design(reps=2, n=80):
    g = 5 * 24 * reps
    stim = np.repeat(list(e.TABLES), [g] + [n]*5)
    theta = np.full(len(stim), np.nan)
    theta[:g] = np.resize(e.e11.ANGLES, g)
    c = np.ones(len(stim))
    c[:g] = np.tile(np.repeat(e.e11.CONTRASTS, 4), 5 * reps)
    c[stim == "flash"] = .8
    c[stim == "gabor"] = np.nan
    return e.e13.Trials(stim, c, theta)


class DepthAndTypes(unittest.TestCase):
    def test_orientation_reversed_duplicated_and_unordered(self):
        y = np.array([200., 100., 400., 300., 200., -1., np.nan])
        for sign in (-1, 1):
            d, check = e.probe_depth(500 + sign*y, y)
            self.assertEqual(check["status"], "verified")
            self.assertEqual(check["higher_vertical"], "superficial" if sign < 0 else "deep")
            self.assertEqual(check["n_levels"], 4)
            np.testing.assert_allclose(d, [1/3, 0, 1, 2/3, 1/3, np.nan, np.nan])
            np.testing.assert_equal(e.layer_labels(d), [e.L4, e.L23, e.L56, e.L56, e.L4, "", ""])

    def test_unverified_depth_never_assigned(self):
        for dv in ([1, 1, 1, 1], [0, 200, 300, 0], [np.nan, 100, 50, -1]):
            depth, audit = e.probe_depth(np.arange(4), np.array(dv))
            self.assertNotEqual(audit["status"], "verified")
            self.assertFalse(np.any(np.isfinite(depth)))
            np.testing.assert_equal(e.layer_labels(depth), [""] * 4)
        d = np.array([-.1, .3333, 1/3, .6666, 2/3, 1., 1.1])
        np.testing.assert_equal(e.layer_labels(d), ["", e.L23, e.L4, e.L4, e.L56, e.L56, ""])

    def test_channel_id_join_and_session_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "channels.csv"
            path.write_text(f"ecephys_channel_id,ecephys_session_id,{e.DV}\n"
                            "4,42,300\n38,42,100\n4,43,999\n7,42,\n")
            np.testing.assert_equal(e.channel_dv(path, "42", [38, 4, 7, 15]),
                                    [100., 300., np.nan, np.nan])

    def test_duration_boundary_and_validation(self):
        labels = e.waveform_labels(np.array([.39999, .4, .41, .2, np.nan, np.inf, -1., 0.]))
        np.testing.assert_equal(labels, ["FS", "RS", "RS", "FS", "", "", "", ""])
        rates = e.tag_validation(labels, np.array([True, False, True, False] * 2))
        self.assertEqual(rates["n_classified"], 4)
        self.assertEqual(rates["sensitivity"], .5)
        self.assertEqual(rates["specificity"], .5)
        self.assertTrue(np.isnan(e.pooled_validation([])["specificity"]))

    def test_joint_draws_reproducible_without_replacement(self):
        for groups, sizes in ((e.LAYERS, e.LAYER_N), (("RS", "FS"), e.TYPE_N)):
            labels = np.repeat(groups, 30)
            for n in sizes:
                def run(draws, ids=labels):
                    return list(e.matched_draws(ids, groups, n, "8", "VISp", draws, 33))
                self.assertFalse(run(2, labels[:30+n-1]))
                samples = run(5)
                self.assertEqual(set(samples[0]), set(groups))
                for key in groups:
                    self.assertEqual(len(set(tuple(r[key]) for r in samples)), 5)
                    for a, b in zip(samples, run(3)):
                        np.testing.assert_equal(a[key], b[key])
                        self.assertEqual(len(set(a[key])), n)
                        self.assertTrue((labels[a[key]] == key).all())

    def test_leave_one_contrast_out(self):
        x = e.LEVELS
        self.assertLess(e.scaling(2 + 3*x)[2], 1e-12)
        self.assertGreater(e.scaling(2 + x**2 + .001*x)[2], 100)
        self.assertTrue(np.isnan(e.scaling(2 + x**2)[2]))
        self.assertTrue(np.isnan(e.scaling(np.ones(len(x)))[2]))
        curve = np.arange(9, dtype=float)
        curve[3] = np.nan
        self.assertTrue(np.isnan(e.scaling(curve)).all())

    @unittest.skipUnless(HAS_SCIPY, "Exp 6B t-test needs SciPy")
    def test_optotagging_rate_p_and_fold_change(self):
        base = np.tile([0., 2., 21., 0., 0.], (40, 1))
        evoked = np.tile([60., 12., 40., 0., 0.], (40, 1))
        evoked[0, 3] = 800.
        evoked[::2, 4] = 100.
        np.testing.assert_equal(e.pv_tags(base, evoked), [True, False, False, False, True])


class ScoringAndMatching(unittest.TestCase):
    def test_out_of_fold_exp13_equivalence_and_isolation(self):
        t = design()
        x = np.random.default_rng(51).poisson(2., (len(t.stim), 16))
        x[::13] = 0
        expected, _, _ = e.e13.short_crossfit(x, t)
        scores = e.crossfit(x, t)
        seen = np.zeros(len(x), int)
        for key in e.e13.SHORT:
            np.testing.assert_allclose(scores[key], expected[key], atol=1e-12)
        for fit, cal, test in t.splits():
            seen[test] += 1
            self.assertFalse(np.any(fit & (test | cal | ~t.ref)))
            sentinel = np.flatnonzero(test & t.ref)[0]
            changed = x.copy()
            changed[~fit] = 88
            changed[sentinel] = x[sentinel]
            rerun = e.crossfit(changed, t)
            for key in scores:
                np.testing.assert_equal(scores[key][sentinel], rerun[key][sentinel])
        np.testing.assert_equal(seen, np.ones(len(x), int))

    def test_binomial_support_expectation_variance_and_trial_independence(self):
        x = np.tile([1, 3, 6], (6000, 1))
        y = np.tile([2, 2, 1], (6000, 1))
        x[0] = 0
        y[1] = 0
        x[2] = y[2]
        def thin():
            return e.thin_pair(x, y, np.random.default_rng(777))
        a, b = thin()
        self.assertTrue((a <= x).all() and (a >= 0).all() and (b <= y).all() and (b >= 0).all())
        np.testing.assert_equal(a.sum(1), np.minimum(x.sum(1), y.sum(1)))
        np.testing.assert_equal(a.sum(1), b.sum(1))
        np.testing.assert_equal(a[2], b[2])
        np.testing.assert_allclose(a[3:].mean(0), [.5, 1.5, 3], atol=.04)
        np.testing.assert_allclose(a[3:, 2].var(), 5*.6*.4*5/9, atol=.04)
        y[:100] += 15
        aa, bb = thin()
        np.testing.assert_equal(a[100:], aa[100:])
        np.testing.assert_equal(b[100:], bb[100:])
        with self.assertRaises(ValueError):
            e.thin_pair(x, -y, np.random.default_rng(3))

    def test_match_counts_identical_to_exp6b_stack(self):
        total = np.random.default_rng(30).integers(0, 23, 300)
        for n in (0, 5, 125, 200, 300):
            rng = np.random.default_rng(13)
            a, b = np.arange(n), np.arange(n, 300)
            pools = {}
            for i in rng.permutation(a):
                pools.setdefault(total[i], []).append(i)
            pairs = [(pools[total[j]].pop(), j) for j in rng.permutation(b) if pools.get(total[j])]
            left, right = e.match_counts(a, b, total, 13)
            self.assertEqual(list(zip(left, right)), pairs)
            np.testing.assert_equal(total[left], total[right])

    def test_matched_holdouts_and_empty_contrast(self):
        t = design()
        total = np.arange(len(t.stim)) % 6
        scores = {e.ANS: total.astype(float)}
        rows = list(e.ood_rows(total, scores, e.reference_pairs(t, e.TARGETS), "5"))
        for row in rows:
            if row["subset"] == "all":
                self.assertEqual(row["n_reference"], 240)
            elif row["subset"] == e.e13.EXACT and row["target"] in ("flash", "gabor"):
                self.assertEqual(row["n_reference"], 0)
                self.assertTrue(np.isnan(row["auroc"]))
            else:
                self.assertEqual(row["max_abs_match_gap"], 0)
                self.assertEqual(row["n_reference"], row["n_target"])
                self.assertEqual(row["auroc"], .5)

    def test_thinning_recovers_sharpening(self):
        t = design(reps=8, n=500)
        rng = np.random.default_rng(4)
        u = np.arange(16)
        tuning = .8 + .8*(t.theta[:, None] == 45*(u % 4))
        off = np.where((u // 4) % 2, 1., -1.)
        ff = rng.poisson(3 * tuning)
        early = rng.poisson(1.5 * (tuning + .7*(~t.ref)[:, None]*off))
        x, y = e.thin_pair(ff, early, rng)
        np.testing.assert_equal(x.sum(1), y.sum(1))
        before, after = (e.crossfit(k, t, (e.ANS, e.VS)) for k in (x, y))
        for row in e.ood_rows(x.sum(1), after, e.reference_pairs(t, ("dots",)), "4", before):
            self.assertGreater(row["delta_auroc"], .08)


class Movies(unittest.TestCase):
    def test_gaps_repeats_blocks_and_scrambled_frames(self):
        a = np.r_[np.arange(20)*.05, 2 + np.arange(20)*.05]
        block = np.repeat([0, 1, 2], [20, 10, 10])
        scrambled = np.tile([9, 3, 5, 4, 0, 8, 6, 2, 7, 1], 4)
        c = np.full(len(a), np.nan)
        t, labels = e.movie_tiles(a, a+.05, c, block, scrambled)
        np.testing.assert_allclose(t, [0., .25, .5, 2., 2.5])
        self.assertTrue(np.isnan(labels).all())
        repeats = np.repeat(np.arange(4), 10)
        for frames, repeat in ((scrambled, repeats), (np.tile(np.arange(10), 4), None)):
            t, _ = e.movie_tiles(a, a+.05, c, block, frames, repeat)
            np.testing.assert_allclose(t, [0., .5, 2., 2.5])
        t, _ = e.movie_tiles(a, a+.05, c, np.zeros(40), scrambled)
        self.assertFalse(np.any((t > .72) & (t < 2.)))

    def test_balanced_pairing_and_fold_specific_exact_counts(self):
        a, b = e.balance_movies(211, 71, 77, "42")
        self.assertEqual(len(a), len(b))
        self.assertTrue(np.all(np.diff(a) > 0))
        self.assertTrue(np.any(a >= 71))
        np.testing.assert_equal((a, b), e.balance_movies(211, 71, 77, "42"))
        t = design(n=71)
        total = np.arange(len(t.stim)) % 4
        for subset, left, right in e.movie_pairs(t, total, "42"):
            self.assertEqual(len(set(left)), len(set(right)))
            np.testing.assert_equal(t.fold[left], t.fold[right])
            if subset == "all":
                self.assertEqual(len(left), 71)
            else:
                self.assertGreater(len(left), 50)
                np.testing.assert_equal(total[left], total[right])
        total[t.stim == e.SHUFFLED] += 50
        self.assertEqual(len(list(e.movie_pairs(t, total, "42"))[1][1]), 0)

    def test_direct_movie_sign_and_no_supported_pairs(self):
        t = design(n=100)
        rng = np.random.default_rng(301)
        x = rng.multinomial(20, np.ones(20)/20, len(t.stim))
        x[t.stim == e.SHUFFLED] = [20] + [0]*19
        for row in e.movie_rows(x, t, "90", "LGd"):
            if row["kind"] == "movie_order" and row["detector"] == e.ANS:
                self.assertGreater(row["auroc"], .95)
                self.assertGreater(row["delta_residual"], 0)
                self.assertEqual(row["max_abs_match_gap"], 0)
                self.assertEqual(row["n_target"], 100)
        x[t.stim == e.SHUFFLED] *= 2
        for row in e.movie_rows(x, t, "90", "LP"):
            if row["kind"] == "movie_order" and row["subset"] == "exact_spikes":
                self.assertTrue(np.isnan(row["auroc"]))
                self.assertEqual(row["n_target"], 0)


class CouplingAndInference(unittest.TestCase):
    def test_count_and_stimulus_control_then_shared_late_signal(self):
        rng = np.random.default_rng(98)
        t = design(reps=15, n=1500)
        n = len(t.stim)
        offset = 60*np.nan_to_num(t.contrast) + 10*t.fold + 90*(t.stim == "dots")
        x, y = rng.poisson(12., (2, n))
        signal = rng.normal(size=n)
        raw = {}
        for layer, counts in zip(e.LAYERS, (x, y, y)):
            raw[layer] = {}
            for w in (e.FF, e.EARLY, e.SUST):
                scores = offset + 2*x + y + rng.normal(size=n)
                if w != e.FF:
                    scores += signal
                raw[layer][w] = scores, counts
        rows = list(e.coupling_rows(raw, t, list(e.strata(t))))
        self.assertEqual(len(rows), 2*2*(6+5))
        self.assertEqual({r["window"] for r in rows}, {e.EARLY, e.SUST})
        self.assertTrue(any(r["target"] == "gabor" and r["contrast"] is None for r in rows))
        self.assertLess(abs(np.mean([r["ff_partial_r"] for r in rows])), .04)
        self.assertAlmostEqual(np.mean([r["delta_r"] for r in rows]), .5, delta=.05)

    def test_exact_sign_flips_ties_null_missing_and_ci(self):
        pairs = [(i, i+.25) for i in range(8)] + [(np.nan, 3.)]
        stats = e.e13.paired_summary(pairs, 16, 500)
        self.assertEqual(stats["n_sessions"], 8)
        self.assertEqual(stats["p_sign_flip"], 2/256)
        self.assertEqual(stats["p_wilcoxon"], 2/256)
        for key in ("delta", "ci_low", "ci_high"):
            self.assertEqual(stats[key], .25)
        for pairs in ([(1, 1)], [(1, 2), (2, 1)]):
            self.assertEqual(e.e13.paired_summary(pairs, 2, 32)["p_sign_flip"], 1.)
        self.assertTrue(np.isnan(e.e13.paired_summary([], 1, 32)["delta"]))

    def test_session_is_replicate_and_both_sides_must_exist(self):
        rows = []
        for sid, area, target, a, b in [
                ("1", "VISl", "flash", .1, .2), ("1", "VISrl", "flash", .2, .5),
                ("1", "VISl", "dots", .2, .6), ("2", "VISal", "flash", .3, .2),
                ("2", "VISal", "dots", .4, np.nan), ("3", "VISpm", "flash", .1, None),
                ("3", "VISl", "flash", None, .3), ("4", "VISp", "dots", .4, .3)]:
            for name, value in zip((e.L4, e.L23), (a, b)):
                if value is not None:
                    rows.append(dict(session=sid, area=area, target=target, population=name,
                                     kind="ood", detector=e.ANS, subset="all", auroc=value, n_units=15))
        _, contrasts = e.population_summary(rows, e.LAYER_PAIRS, 1, 64)
        stats = next(r for r in contrasts if r["area"] == "HVA")
        self.assertEqual(stats["test"], "L23_minus_L4")
        self.assertEqual(stats["n_sessions"], 2)
        self.assertEqual(stats["targets"]["dots"][0], 1)
        self.assertAlmostEqual(stats["delta"], .1)
        self.assertAlmostEqual(next(r for r in contrasts if r["area"] == "VISp")["delta"], -.1)

    def test_common_draw_support_and_zero_gap(self):
        rows = [dict(kind="coupling", population=e.L4, partner=e.L23, target="flash",
                     window=e.EARLY, ff_partial_r=a, partial_r=b, delta_r=b-a)
                for a, b in [(1., np.nan), (.1, .2), (.2, .5)]]
        avg, = e.average_draws(rows)
        self.assertEqual(avg["n_valid_draws"], 2)
        self.assertAlmostEqual(avg["delta_r"], .2)
        self.assertAlmostEqual(avg["partial_r"] - avg["ff_partial_r"], avg["delta_r"])

    def test_movie_effect_signs_and_unsupported_stratum(self):
        for change, label in ((.1, "higher"), (-.1, "lower"), (0., "unresolved"),
                              (np.nan, "unsupported")):
            rows = [dict(session=str(sid), area="LP", kind="movie_order", subset="exact_spikes",
                         detector=e.VS, mean_intact=.4, mean_shuffled=.4+change, auroc=.5+change)
                    for sid in range(6)]
            _, results = e.movie_summary(rows, 1, 200)
            shifts = [r for r in results if "shift" in r]
            self.assertEqual({r["area"] for r in shifts}, {"LP", "thalamus"})
            self.assertEqual({r["shift"] for r in shifts}, {label})
            if np.isfinite(change):
                self.assertAlmostEqual(shifts[0]["delta"], change)

    def test_empty_outputs_keep_schema_and_nulls(self):
        info = dict(session="1", optotagging=dict(status="missing"))
        tables, report = e.summarize([(info, [], [], [])], 1, 50)
        with tempfile.TemporaryDirectory() as tmp:
            e.write_results(Path(tmp), tables, report)
            for table, fields in e.CSV_FIELDS.items():
                with (Path(tmp) / f"exp16_{table}.csv").open() as fp:
                    self.assertEqual(list(csv.reader(fp)), [list(fields)])
            self.assertIsNone(e.clean(report)["pv_validation"]["sensitivity"])
            self.assertFalse(report["movie_order"])


def mini_nwb(path, sid, area="VISp", pulse_table=False):
    """Two probes, one extra QC failure and one deliberate invalid grating."""
    import h5py
    rng = np.random.default_rng(int(sid))
    with h5py.File(path, "w") as f:
        f["general/session_id"] = sid
        if sid in e.PV:
            f["general/subject/genotype"] = "Pvalb-IRES-Cre"
        onset, events = 0., []
        for name, table in e.TABLES.items():
            g = f.create_group(f"intervals/{table}_presentations")
            if name in (e.INTACT, e.SHUFFLED):
                n = 20 if name == e.INTACT else 10
                start = onset + np.repeat(np.arange(n)*2., 30) + np.tile(np.arange(30)*.05, n)
                g["stimulus_block"] = np.repeat(np.arange(n), 30)
                frame = np.arange(30) if name == e.INTACT else rng.permutation(30)
                g["frame"] = np.tile(frame, n)
                g["contrast"] = np.ones(len(start))
                events.extend(onset + np.arange(n*8)*.25)
                duration = .05
            else:
                n = 360 if name == "grating" else 60
                start = onset + np.arange(n, dtype=float)
                events.extend(start)
                duration = .5
                if name == "grating":
                    g["contrast"] = np.tile(np.repeat(e.LEVELS, 4), 10)
                    g["orientation"] = np.resize(e.e11.ANGLES, n)
                elif name != "gabor":
                    g["contrast"] = np.full(n, .8 if name == "flash" else 1.)
            g["start_time"], g["stop_time"] = start, start+duration
            onset += 2*n
        f["intervals/invalid_times/start_time"] = [25.1]
        f["intervals/invalid_times/stop_time"] = [25.2]
        pulses = onset + np.arange(40, dtype=float)
        if pulse_table:
            op = f.create_group("processing/optotagging/optogenetic_stimulation")
            op["stimulus_name"] = np.full(40, b"pulse")
            op["level"] = np.repeat([1, 2], 20)
            op["duration"] = np.full(40, .01)
            op["start_time"] = pulses
        electrodes = f.create_group("general/extracellular_ephys/electrodes")
        ids = 200 + np.arange(86)*3
        electrodes["id"] = ids
        electrodes["probe_id"] = np.repeat([2, 9], [66, 20])
        electrodes["location"] = np.array([area]*66 + ["LGd"]*20, dtype="S")
        electrodes["probe_vertical_position"] = 3800 - np.arange(86)*20
        electrodes["y"] = 500 + np.arange(86)*19.
        u = f.create_group("units")
        u["peak_channel_id"] = np.r_[ids, ids[0]]
        u["waveform_duration"] = np.where(np.arange(87) % 3, .4, .31)
        u["snr"] = np.r_[np.full(86, 2.), 1.5]
        u["isi_violations"] = np.full(87, .1)
        u["presence_ratio"] = np.ones(87)
        spikes = []
        for j in range(87):
            times = np.repeat(events, rng.poisson(2., len(events)))
            times += rng.uniform(0, .3, len(times))
            if j % 3 == 0 and pulse_table:
                times = np.r_[times, pulses[20:] + .005]
            spikes.append(np.sort(times))
        u["spike_times"] = np.concatenate(spikes)
        u["spike_times_index"] = np.cumsum(list(map(len, spikes)))


class NWBAndCLI(unittest.TestCase):
    def test_half_open_counts(self):
        times = np.array([.03, .05, .08, .13, .18, .28, .45])
        bins, scale, _, _ = e.count_windows(times, [0, len(times)], [0], np.array([0.]),
                                             np.array([0.]), np.empty(0))
        self.assertEqual([bins[w][0, 0] for w in (e.FF, e.EARLY, e.SUST, e.FULL)], [2, 1, 1, 5])
        self.assertEqual(scale[0, 0], 5)

    @unittest.skipUnless(HAS_H5, "NWB fixture needs h5py")
    def test_two_probes_and_disagreement(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session_8.nwb"
            with h5py.File(path, "w") as f:
                f["id"] = np.arange(12) + 101
                f["location"] = np.array([b"VISp"] * 4 + [b"VISal"] * 2 + [b"VISp"] * 6)
                f["probe_id"] = np.repeat([1, 2], 6)
                f["probe_vertical_position"] = np.tile(np.arange(6)*20, 2)
                f["y"] = np.r_[np.arange(6)[::-1], np.arange(6)] * 50 + 100
                csv_path = path.with_name("channels.csv")
                peaks = np.array([101, 106, 107, 112, 999])
                depths, audits = e.unit_depth(f, peaks, csv_path, "8")
                np.testing.assert_equal(depths, [1., 0., 0., 1., np.nan])
                self.assertEqual([a["higher_vertical"] for a in audits], ["superficial", "deep"])
                f[e.DV] = np.tile(np.arange(6), 2) * 50 + 100
                depths, audits = e.unit_depth(f, peaks, csv_path, "8")
                self.assertEqual(audits[0]["status"], "conflicting_ccf")
                np.testing.assert_equal(depths, [np.nan, np.nan, 0., 1., np.nan])

    @unittest.skipUnless(HAS_H5, "NWB fixture needs h5py")
    def test_unverified_probes_and_csv_recovery(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            sid = e.PV[0]
            path = Path(tmp) / f"session_{sid}.nwb"
            mini_nwb(path, sid)
            with self.assertRaises(ValueError):
                e.read_session(path, "77", 2)
            with h5py.File(path, "r+") as f:
                electrodes = f["general/extracellular_ephys/electrodes"]
                electrodes["y"][:] = -1.
                ids = electrodes["id"][:66]
            t, c, populations, info = e.read_session(path, sid, 2)
            self.assertEqual(t.ref.sum(), 239)
            self.assertEqual(len(c), 359)
            self.assertEqual(info["inventory"][e.INTACT]["analyzed"], 50)
            self.assertEqual(info["inventory"][e.SHUFFLED]["analyzed"], 50)
            self.assertEqual(info["units"]["VISp"]["unverified_depth"], 66)
            self.assertTrue(np.all(populations["VISp"][2] == ""))
            self.assertEqual(info["optotagging"]["status"], "missing_optotagging")
            with path.with_name("channels.csv").open("w") as fp:
                fp.write(f"id,{e.DV}\n")
                for j in reversed(range(len(ids))):
                    fp.write(f"{ids[j]},{500+j*20}\n")
            _, _, populations, info = e.read_session(path, sid, 2)
            self.assertEqual(info["probe_orientation"][0]["source"], "channels.csv")
            np.testing.assert_equal(populations["VISp"][2], np.repeat(e.LAYERS, 22))

    @unittest.skipUnless(HAS_H5, "NWB fixture needs h5py")
    def test_multiprocess_outputs_and_determinism(self):
        sid = e.PV[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mini_nwb(root / f"session_{sid}.nwb", sid, pulse_table=HAS_SCIPY)
            mini_nwb(root / "session_7.nwb", "7", area="VISrl")
            paths = []
            for workers in (1, 2):
                out = root / str(workers)
                paths.append(out)
                cmd = [sys.executable, "-B", e.__file__, "--workers", str(workers),
                       "--sessions", sid, "7", "--out-dir", str(out), "--allen-dir", str(root),
                       "--n-subsamples", "1", "--bootstrap", "64"]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(list(out.iterdir())), 4)
            def table(name):
                a, b = [p / f"exp16_{name}.csv" for p in paths]
                self.assertEqual(a.read_bytes(), b.read_bytes())
                with a.open() as fp:
                    return list(csv.DictReader(fp))
            reports = []
            for p in paths:
                report = json.loads((p / "exp16_allen_laminar_results.json").read_text())
                del report["analysis_seconds"], report["workers"]
                for info in report["sessions"]:
                    del info["seconds"]
                reports.append(report)
            self.assertEqual(*reports)
            self.assertEqual(report["n_sessions"], 2)
            if HAS_SCIPY:
                self.assertEqual(report["pv_validation"]["tp"], 22)
                self.assertEqual(report["pv_validation"]["specificity"], 1.)
                self.assertEqual(report["sessions"][1]["optotagging"]["n_pulses"], 20)
            for key in ("laminar", "laminar_contrasts", "coupling", "cell_ood", "cell_contrasts",
                        "contrast_linearity", "movie_ood", "movie_order"):
                self.assertTrue(report[key])
            self.assertEqual({r["test"] for r in report["laminar_contrasts"]}, set(e.LAYER_PAIRS))
            self.assertEqual(report["max_abs_spike_gap"], 0)
            self.assertEqual(report["max_abs_movie_match_gap"], 0)
            a = table("laminar_ood_and_thinning")
            self.assertEqual({r["kind"] for r in a}, {"ood", "thinning", "coupling"})
            self.assertEqual({int(r["n_units"]) for r in a}, set(e.LAYER_N))
            for row in a:
                if row["kind"] == "thinning":
                    self.assertEqual(row["max_abs_spike_gap"], "0")
            b = table("rs_vs_fs_contrast_and_ood")
            self.assertEqual({int(r["n_units"]) for r in b if r["kind"] == "ood"}, set(e.TYPE_N))
            self.assertEqual({r["population"] for r in b}, {"FS", "RS"})
            self.assertEqual(len([r for r in b if r["rmse_ratio"]]), 4)
            c = table("movie_intact_vs_shuffled")
            self.assertEqual({r["target"] for r in c}, set(e.TARGETS) | {e.SHUFFLED})
            self.assertEqual({r["detector"] for r in c}, set(e.e13.SHORT))
            for row in c:
                if row["kind"] == "movie_order":
                    self.assertEqual(row["n_reference"], row["n_target"])
                    if row["subset"] == "exact_spikes" and int(row["n_target"]):
                        self.assertEqual(row["max_abs_match_gap"], "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
