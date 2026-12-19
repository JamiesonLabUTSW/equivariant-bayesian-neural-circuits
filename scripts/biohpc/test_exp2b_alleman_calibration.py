#!/usr/bin/env python3
"""Regression tests for the Exp 2B calibration and held-out evaluations."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import exp2b_alleman_calibration as e
import numpy as np


def cohorts(pairs):
    return [
        {"pair_id": i, "model": model, **dict.fromkeys(e.READOUTS.values(), value)}
        for i, pair in enumerate(pairs) for model, value in zip(e.MODELS[:2], pair)
    ]


def fake_sessions():
    rng = np.random.default_rng(220)
    sessions = []
    for i in range(5):
        n, units = 100 + i, 10
        uc = rng.uniform(-math.pi, math.pi, n)
        lc = uc + rng.uniform(0.9, math.pi, n)
        is_u = rng.random(n) < 0.5
        swap = rng.random(n) < 0.12
        chosen = np.where(is_u ^ swap, uc, lc)
        rc = chosen + rng.vonmises(0, 5, n)
        p_sw = np.where(swap, 0.90, 0.05)
        ps = np.column_stack([0.95 - p_sw, p_sw, np.full(n, 0.05)])
        spks = rng.normal(size=(n, units, 27))
        spks[:, 0, -12:] += np.cos(chosen)[:, None]
        spks[:, 1, -12:] += np.sin(chosen)[:, None]
        spks[:, 2, 6:14] += np.cos(uc - lc)[:, None]
        sessions.append(dict(session_id=i, n_units=units, n_trials=n, uc=uc, lc=lc,
                             is_u=is_u, ps=ps, rc=rc, spks=spks))
    return sessions


class CalibrationTests(unittest.TestCase):
    def test_frozen_rule_and_pair_exclusion(self):
        # Resubstitution gets 4/6. Each excluded pair reverses or defeats the fitted rule.
        rules = e.develop_rules(cohorts([(0, 4), (0, 4), (6, 0)]))
        for rule in rules.values():
            self.assertAlmostEqual(rule["threshold"], 7 / 3)
            self.assertEqual(rule["direction"], -1)
            self.assertEqual(rule["dev_lopo_accuracy"], 0)
        with patch.object(e, "fit_rule", side_effect=AssertionError("refit during test")):
            first = e.score_blind(rules, cohorts([(1, 5), (2, 4)]))
            reversed_labels = e.score_blind(rules, cohorts([(5, 1), (4, 2)]))
            moved = e.score_blind(rules, cohorts([(501, 505), (502, 504)]))
        for name, rule in rules.items():
            for scores in (first, reversed_labels, moved):
                self.assertEqual(scores[name]["threshold"], rule["threshold"])
                self.assertEqual(scores[name]["direction"], rule["direction"])
            self.assertEqual(first[name]["correct"], 4)
            self.assertEqual(reversed_labels[name]["correct"], 0)
            self.assertEqual(moved[name]["correct"], 2)
            np.testing.assert_allclose(first[name]["ci95_exact"], [0.025**0.25, 1])
            np.testing.assert_allclose(reversed_labels[name]["ci95_exact"], [0, 1 - 0.025**0.25])

    def test_preselection_uses_training_data_only(self):
        s = fake_sessions()[0]
        rng = np.random.default_rng(47)
        early = s["spks"][:, :, 6:14].mean(axis=2)
        late = s["spks"][:, :, -12:].mean(axis=2)
        latent = rng.normal(size=len(early))
        args = late, early, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"]
        cv = e.cv_score_session(*args, seed=47, supervised_evidence=latent)
        # Reconstruct the ridge fits from observable activity alone, with no generator axis.
        folds = np.array_split(np.random.default_rng(47).permutation(len(early)), 5)
        np.testing.assert_array_equal(cv["trial_idx"], np.concatenate(folds))
        for i, test in enumerate(folds):
            train = np.concatenate(folds[:i] + folds[i+1:])
            train = train[s["ps"][train, 0] > 0.70]
            z = (early - early[train].mean(0)) / (early[train].std(0) + 1e-4)
            z -= z[train].mean(0)
            _, _, vt = np.linalg.svd(z[train], full_matrices=False)
            pcs = z @ vt[:9].T
            held = np.isin(cv["trial_idx"], test)
            for field, label in (("d_pre_ev", np.cos(s["uc"] - s["lc"])),
                                 ("d_pre_ev_supervised", latent)):
                mean = label[train].mean()
                # Independently solve the augmented least squares problem.
                design = np.vstack([pcs[train], np.eye(9)])
                response = np.r_[label[train] - mean, np.zeros(9)]
                weights = np.linalg.lstsq(design, response, rcond=None)[0]
                np.testing.assert_allclose(cv[field][held], mean + pcs[test] @ weights, atol=1e-10)

        # Changing all latent labels must have no effect on the primary cue prediction.
        other = e.cv_score_session(*args, seed=47, supervised_evidence=-latent)
        np.testing.assert_array_equal(cv["d_pre_ev"], other["d_pre_ev"])
        np.testing.assert_allclose(cv["d_pre_ev_supervised"], -other["d_pre_ev_supervised"])
        # Neither fit may read its held-out labels.
        test = folds[0]
        latent[test] += 1000
        s["lc"][test] = s["uc"][test] + math.pi
        changed = e.cv_score_session(*args, seed=47, supervised_evidence=latent)
        for key in ("d_pre_ev", "d_pre_ev_supervised"):
            np.testing.assert_array_equal(cv[key][:len(test)], changed[key][:len(test)])

    def test_rate_bisection_generalizes_to_fresh_draws(self):
        s = fake_sessions()[0]
        s["lc"][::3] = s["uc"][::3] + 0.25
        target = 0.119222
        result = e.calibrate_swap_rates([s], target, n_trials=150_000)
        self.assertEqual(set(result), set(e.MODELS))
        self.assertEqual(result, e.calibrate_swap_rates([s], target, n_trials=150_000))
        rng = np.random.default_rng(17)
        idx = rng.integers(len(s["uc"]), size=200_000)
        _, _, d = e.draw_memory_evidence(rng, s["uc"][idx], s["lc"][idx])
        separated = idx % 3 != 0
        for model, row in result.items():
            self.assertAlmostEqual(row["realized_swap_rate"], target, delta=1 / row["n_trials"])
            self.assertAlmostEqual(row["separated_swap_rate"], target, delta=0.005)
            if model == "cue_selection_error":
                self.assertEqual(row["prior_bias"], row["prior_bias_below_cutoff"])
            swapped = rng.random(len(idx)) < e.calibrated_probability(model, d, separated, row)
            self.assertAlmostEqual(swapped.mean(), target, delta=0.005)
            self.assertAlmostEqual(swapped[separated].mean(), target, delta=0.005)
            self.assertAlmostEqual(swapped[~separated].mean(), target, delta=0.005)

    def test_exact_filter_boundaries(self):
        angle = math.pi / 4
        uc = np.zeros(6)
        lc = np.array([angle, -angle, math.tau - angle, np.nextafter(angle, 0), 1, 1])
        ps = np.tile([0.3, 0.2, 0.5], (6, 1))
        ps[-2:, 0] = [0.2, 0.199]
        np.testing.assert_array_equal(e.trial_mask(uc, lc, ps), [True, True, True, False, False, False])
        counts = e.trial_counts(dict(uc=uc, lc=lc, ps=ps))
        self.assertEqual(counts["exact_tie_indices"], [0, 1, 2])
        self.assertEqual(counts["n_valid_trials"], 3)
        self.assertEqual(counts["n_valid_excluding_exact_ties"], 0)

    def test_heldout_session_never_fits_behavior(self):
        sessions = []
        for s in fake_sessions():
            late = s["spks"][:, :, -12:].mean(axis=2)
            sessions.append(e.cv_score_session(late, None, s["uc"], s["lc"], s["is_u"], s["ps"], s["rc"]))
        before = e.behavioral_loso(sessions)[0]
        test = sessions[0]
        test["rc"] = test["dist"]
        after = e.behavioral_loso(sessions)[0]
        self.assertEqual(before["train_params"], after["train_params"])
        self.assertNotEqual(before["heldout_ll"], after["heldout_ll"])
        self.assertEqual(after["n_train"], sum(len(s["rc"]) for s in sessions[1:]))
        for name, params in after["train_params"].items():
            eta = params[0]
            if name != "null":
                eta += params[1] * test["d_" + name]
            p = 1 / (1 + np.exp(-eta))
            k = np.exp(np.clip(params[-2], -2, 4))
            g = 1 / (1 + np.exp(-np.clip(params[-1], -10, 10)))
            density = (1 - p) * np.exp(k * np.cos(test["rc"] - test["targ"])) + p * np.exp(k)
            ll = np.log(((1 - g) * density / np.i0(k) + g) / (2 * math.pi)).sum()
            self.assertAlmostEqual(after["heldout_ll"][name], ll)

    def test_end_to_end_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, "N_SUBSETS", (6, 10)):
            with contextlib.redirect_stdout(io.StringIO()):
                e.run_experiment(fake_sessions(), tmp, n_dev=3, n_test=2, workers=1)
            report = json.loads((Path(tmp) / "exp2b_alleman_calibration_results.json").read_text())
            with (Path(tmp) / "exp2b_synthetic_recovery_curves.csv").open(newline="") as f:
                curves = list(csv.DictReader(f))
            with (Path(tmp) / "exp2b_real_sessions_and_thinning.csv").open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)

        self.assertEqual(report["real_pooled"]["n_trials"], 510)
        for key in ("sel", "joint"):
            field = "delta_ll_" + key + "_angle_mix"
            self.assertAlmostEqual(report["real_pooled"]["loso_" + field],
                                   sum(s["heldout_" + field] for s in report["real_loso"]))
        self.assertIn("cos(uc-lc)", report["methods"]["pre_ev"])
        self.assertIn("d_raw", report["methods"]["pre_ev_supervised"])
        dev, test = (report["synthetic_cohorts"][k] for k in ("development", "test"))
        self.assertEqual((len(dev), len(test)), (12, 8))
        self.assertEqual(len({s["cohort_seed"] for s in dev + test} | {e.CALIBRATION_SEED}), 21)
        self.assertEqual({int(row["cohort_seed"]) for row in curves}, {s["cohort_seed"] for s in test})
        self.assertEqual(len(curves), 16)
        for row in curves:
            for field in ("slope_pre_ev_soft", "slope_pre_ev_supervised_soft"):
                self.assertTrue(math.isfinite(float(row[field])))
        for name, key in e.READOUTS.items():
            result = report["blind_classification"][name]
            means = [np.mean([r[key] for r in dev if r["model"] == m]) for m in e.MODELS[:2]]
            self.assertAlmostEqual(result["threshold"], np.mean(means))
            self.assertEqual(result["direction"], 1 if means[0] >= means[1] else -1)
            self.assertEqual(result["total"], 4)
            self.assertEqual(result["accuracy"],
                             report["synthetic_real_sized_summary"]["blind_acc_cayley_vs_sinkhorn_T1_" + name])
        for split, rates in report["realized_swap_rates"].items():
            for model in e.MODELS:
                group = [r for r in report["synthetic_cohorts"][split] if r["model"] == model]
                self.assertAlmostEqual(rates[model], np.mean([r["n_swaps"] / r["n_trials"] for r in group]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
