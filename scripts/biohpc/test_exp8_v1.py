#!/usr/bin/env python3
"""Seeded Poisson calibration tests and Exp 6B compatibility checks. No NWB needed."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import exp8_v1_variance_stabilized_ood as exp8
import numpy as np
from scipy.stats import poisson


def synthetic(repeats=125, cells=48):
    rng = np.random.default_rng(871)
    # Each chronological fifth contains every orientation and contrast.
    c = np.repeat(exp8.CONTRASTS, 4 * repeats)
    theta = np.tile(exp8.ANGLES, 6 * repeats)
    order = np.concatenate([rng.permutation(len(c)) for _ in range(5)])
    c, theta = c[order], theta[order]
    stim = np.repeat("grating", len(c))
    pref = 2 * np.pi * np.arange(cells) / cells
    angle = np.deg2rad(2 * theta[:, None]) - pref
    shape = 1 + .55 * np.cos(angle) + .15 * np.cos(2 * angle)
    gain = (1 + 6 * c ** .7) * rng.lognormal(0, .13, len(c))
    counts = rng.poisson(gain[:, None] * shape)
    # Equal expected totals, different spatial pattern. Blanks and flashes have
    # no nominal contrast of one, as in the five-session inventory.
    n = min(len(counts), 500)
    for label, level in zip(exp8.TARGETS.values(), (1., 1., 1., .8, np.nan)):
        other = rng.poisson(gain[:n, None] * (1 + .8 * np.sin(3 * pref)))
        counts = np.vstack((counts, other))
        c = np.r_[c, np.full(n, level)]
        theta = np.r_[theta, np.full(n, np.nan)]
        stim = np.concatenate((stim, np.repeat(label, n)))
    masks = dict(broad_E=np.arange(cells) % 3 != 0, tag_PV=np.arange(cells) % 3 == 0)
    return counts, stim, c, theta, masks


class Calibration(unittest.TestCase):
    def test_fixed_mean_poisson_form(self):
        # Including a noncentral lambda tests the third-cumulant cross term.
        a = np.array([[.8, -.4], [-.4, .2]])
        k = np.indices((35, 35)).reshape(2, -1).T
        q = np.sum(k * (k @ a), axis=1)
        lam = np.array([[1., 2.], [.05, 4.], [3., 1.]])
        mean, var = exp8.poisson_moments(lam, a)
        for i, rate in enumerate(lam):
            prob = poisson.pmf(k, rate).prod(1)
            self.assertAlmostEqual(mean[i], prob @ q, places=10)
            self.assertAlmostEqual(var[i], prob @ (q - mean[i])**2, places=10)

    def test_fpr_and_ood(self):
        x, stim, c, theta, masks = synthetic()
        scores, flags, folds = exp8.crossfit(x, stim, c, theta, masks)
        self.assertEqual(len(folds), 5)
        self.assertEqual(len(scores), 8)
        self.assertTrue(all(f["ranks"]["centered"] == 3 for f in folds))
        fpr = exp8.fpr_audit(stim, c, flags, "42", "full_qc")
        by_name = {r["score"]: r for r in exp8.flatness(fpr)}
        for key in ("raw_residual", "poisson_z_residual", *exp8.CONDITIONAL):
            row = by_name[key]
            print(f"{key}   c=0.08 {row['low_c_fpr']:.2%}   pooled {row['pooled_fpr']:.2%}   "
                  f"max-min {row['fpr_flatness']:.2%}", flush=True)
            self.assertAlmostEqual(row["pooled_fpr"], .05, delta=.012)
            if key == "raw_residual":
                self.assertGreater(row["low_c_fpr"], .12)
            else:
                self.assertAlmostEqual(row["low_c_fpr"], .05, delta=.022)
                self.assertLess(row["fpr_flatness"], .045)
        ood = exp8.benchmark(x, stim, c, scores, flags, "42", "full_qc")
        self.assertEqual(len(ood), 5 * 3 * len(scores))
        for row in ood:
            if row["subset"] != "all":
                self.assertEqual(row["n_reference"], row["n_target"])
                if row["n_target"]:
                    self.assertEqual(row["reference_mean_spikes"], row["target_mean_spikes"])
            if row["subset"] == exp8.SUBSETS[2] and row["target"] in ("flashes", "spontaneous"):
                self.assertTrue(np.isnan(row["auroc"]) and np.isnan(row["tpr"]))
            elif row["score"] in ("poisson_z_residual", *exp8.CONDITIONAL):
                self.assertGreater(row["auroc"], .85)
                self.assertGreater(row["tpr"], .5)
        np.testing.assert_allclose(scores["scalar_epv_low"], -scores["scalar_epv_high"])

    def test_no_outer_leakage(self):
        x, stim, c, theta, masks = synthetic(4)
        scores, _, audit = exp8.crossfit(x, stim, c, theta, masks)
        n = int((stim == "grating").sum() // 5)
        x[:n-1] += 100
        x[stim != "grating"] = 0
        c[:n] = c[:n][::-1]
        theta[:n] = 135
        mutated, _, changed = exp8.crossfit(x, stim, c, theta, masks)
        self.assertEqual(exp8.allen.clean(audit[0]), exp8.allen.clean(changed[0]))
        for key in scores:
            self.assertEqual(scores[key][n-1], mutated[key][n-1])
        # Absolute contrast within the audited set never enters fitting.
        _, _, relabeled = exp8.crossfit(x, stim, np.where(stim == "grating", .08, c), theta, masks)
        self.assertEqual(exp8.allen.clean(changed), exp8.allen.clean(relabeled))

    def test_matches_exp6b_and_refits_good_only(self):
        x, stim, c, theta, masks = synthetic(3, cells=18)
        old, decisions, _ = exp8.allen.crossfit(x, stim, c, theta, masks)
        scores, flags, audit = exp8.crossfit(x, stim, c, theta, masks)
        self.assertEqual(audit[0]["n_cal"], 72)
        for new, original in (("raw_residual", "residual"), *exp8.SCALAR.items()):
            np.testing.assert_allclose(scores[new], old[original])
            np.testing.assert_array_equal(flags[new], decisions[original])

        # Exercise both passes of the production analyzer with the same rows.
        c[:3] = exp8.allen.CONTRAST[:3]
        labels = ["noise", "unclassified"] + ["good"] * 16
        info = dict(session="829720705", units=[dict(quality=q) for q in labels])
        with patch.object(exp8.allen, "read_session", return_value=(x, stim, c, theta, {}, masks, info)):
            result = exp8.analyze((Path("."), info["session"]))
        qc = result[0]["analyses"]
        self.assertEqual(qc["full_qc"]["n_units"], 18)
        self.assertEqual(qc["good_only"]["n_units"], 16)
        self.assertNotEqual(exp8.allen.clean(qc["full_qc"]["folds"]), exp8.allen.clean(qc["good_only"]["folds"]))
        tables, report = exp8.summarize([result])
        self.assertEqual(len(tables["contrast_fpr"]), 3 * 2 * 8 * 7)
        pair = next(r for r in tables["quality_comparison"] if r["session"] == info["session"]
                    and r["score"] == "raw_residual" and r["target"] == "dots"
                    and r["subset"] == "all" and r["metric"] == "auroc")
        self.assertTrue(np.isfinite(pair["good_minus_full"]))
        self.assertEqual(pair["good_minus_full"], pair["good_only"] - pair["full_qc"])
        json.dumps(exp8.allen.clean(report), allow_nan=False)
        masks.pop("tag_PV")
        scores, flags, _ = exp8.crossfit(x, stim, c, theta, masks)
        self.assertTrue(np.isnan(scores["scalar_epv_high"]).all())
        self.assertTrue(np.isnan(flags["scalar_epv_low"]).all())
        self.assertTrue(np.isnan(flags["raw_residual"][:3]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
