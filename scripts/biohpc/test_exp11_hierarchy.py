#!/usr/bin/env python3
"""Seeded Exp 11 checks. No Allen recordings or HDF5 dependency."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import exp11_v1_gamma_poisson_hierarchy as exp11
import numpy as np


def synthetic(phi, repeats=150, cells=64, shared=False):
    """Balanced fifths with multiplicative Gamma gains of mean one."""
    rng = np.random.default_rng(202611)
    c = np.repeat(exp11.CONTRASTS, 4 * repeats)
    theta = np.tile(exp11.ANGLES, len(c) // 4)
    order = np.concatenate([rng.permutation(len(c)) for _ in range(5)])
    c, theta = c[order], theta[order]
    pref = 2 * np.pi * np.arange(cells) / cells
    angle = np.deg2rad(2 * theta[:, None]) - pref
    mu = (1 + 20 * c[:, None]) * (1 + .4 * np.cos(angle) + .12 * np.cos(2 * angle))
    if phi:
        mu *= rng.gamma(1/phi, phi, (len(mu), 1 if shared else cells))
    return rng.poisson(mu), np.repeat("grating", len(c)), c, theta


def calibration(phi):
    k, stim, c, theta = synthetic(phi)
    _, flags, folds = exp11.crossfit(k, stim, c, theta)
    estimates = np.array([f["phi_pop"] for f in folds])
    fanos = []
    for level in exp11.CONTRASTS:
        group = k[(c == level) & (theta == 0)]
        fanos.append((group.var(0, ddof=1) / group.mean(0)).mean())
    fprs = {key: np.array([flag[c == level].mean() for level in exp11.CONTRASTS])
            for key, flag in flags.items()}
    for key in ("poisson_z_residual", "nb_z_pop_residual", "nb_z_eb_residual"):
        print(f"phi={phi:g} fit={estimates.mean():.4f} {key} FPR (%) "
              f"{np.round(100*fprs[key], 2)} tilt {100*np.ptp(fprs[key]):.2f} pp", flush=True)
    return estimates, fprs, np.array(fanos)


class Calibration(unittest.TestCase):
    def test_poisson(self):
        estimates, rates, fanos = calibration(0)
        self.assertLess(estimates.max(), .01)
        np.testing.assert_allclose(fanos, 1., atol=.05)
        p, nb = rates["poisson_z_residual"], rates["nb_z_pop_residual"]
        self.assertLess(abs(np.ptp(p) - np.ptp(nb)), .02)
        self.assertLess(np.ptp(nb), .02)
        np.testing.assert_allclose(nb, .05, atol=.015)

    def test_gamma_poisson(self):
        # Independent gains test the fixed-rate moment model for the residual.
        estimates, rates, fanos = calibration(.35)
        np.testing.assert_allclose(estimates, .35, atol=.02)
        self.assertGreater(fanos[-1], 3*fanos[0])
        p = rates["poisson_z_residual"]
        self.assertGreater(p[-1] - p[0], .15)
        for key in ("nb_z_pop_residual", "nb_z_eb_residual"):
            np.testing.assert_allclose(rates[key], .05, atol=.015)
            self.assertLess(np.ptp(rates[key]), .02)

    def test_shared_gain(self):
        # A single gain for an entire trial induces the same marginal law but
        # also cross-unit covariance. Test marginal recovery independently.
        k, _, c, theta = synthetic(.35, cells=16, shared=True)
        fit = exp11.fit_dispersion(k, theta, c)
        self.assertAlmostEqual(fit["phi_pop"], .35, delta=.035)
        self.assertAlmostEqual(fit["alpha"], 1 / fit["phi_pop"])
        self.assertAlmostEqual(fit["mean_fano"], 1 + .35 * (1 + 20 * c.mean()), delta=.25)

    def test_stabilization(self):
        rng = np.random.default_rng(87)
        mu = np.array([4., 8., 16., 32., 64.])
        phi = .35
        k = rng.poisson(mu * rng.gamma(1 / phi, phi, (50000, len(mu))))
        y = exp11.nb_vs(k, phi)
        np.testing.assert_allclose(y, np.arcsinh(np.sqrt(phi * k)))
        np.testing.assert_allclose(exp11.nb_vs(k, 0), np.sqrt(k))
        raw, stabilized = k.var(0), y.var(0)
        self.assertGreater(raw.max()/raw.min(), 100.)
        self.assertLess(stabilized.max()/stabilized.min(), 1.6)

    def test_group_moments_and_shrinkage(self):
        # Unbalanced strata, two very different dispersions and a silent unit.
        k = np.array([[0, 5, 0], [10, 5, 0], [0, 5, 0], [10, 5, 0],
                      [0, 2, 0], [4, 2, 0], [0, 8, 0], [16, 8, 0]])
        theta = np.array([0]*6 + [90]*2)
        c = np.array([.08]*4 + [1.]*4)
        fit = exp11.fit_dispersion(k, theta, c)
        expected = np.repeat([[5, 5, 0], [2, 2, 0], [8, 8, 0]], [4, 2, 2], axis=0)
        phi = (((k - expected)**2 - expected).sum() / (expected**2).sum())
        self.assertAlmostEqual(fit["phi_pop"], phi)
        self.assertEqual(fit["n_fano"], 6)
        self.assertAlmostEqual(fit["mean_fano"], (20/3 + 4 + 16)/6)
        self.assertGreater(fit["tau2"], 0)
        raw, eb = fit["phi_raw"], fit["phi_eb"]
        self.assertTrue(raw[0] > eb[0] > phi > eb[1] > raw[1])
        self.assertEqual(eb[2], phi)
        no_dispersion = exp11.fit_dispersion(expected, theta, c)
        self.assertEqual(no_dispersion["phi_pop"], 0)
        self.assertTrue(np.isposinf(no_dispersion["alpha"]))

    def test_exact_fixed_rate_nb_moments(self):
        # Enumerate the joint count law by PMF recurrence, including rates
        # outside the projection subspace and unequal per-unit dispersions.
        basis = np.array([[.6, .8]])
        rates = np.array([[.5, 1.7], [3.1, .22], [.05, 4.]])
        k = np.indices((160, 160)).reshape(2, -1).T
        squared = (k - (k @ basis.T) @ basis)**2
        for phi in (0., .35, np.array([.1, .45])):
            mean, var = exp11.nb_moments(rates, basis, phi)
            for j, mu in enumerate(rates):
                prob = np.ones(len(k))
                for col, (rate, scale) in enumerate(zip(mu, np.broadcast_to(phi, mu.shape))):
                    p0 = (1+scale*rate)**(-1/scale) if scale else math.exp(-rate)
                    i = np.arange(1, 160)
                    ratio = rate * (1 + (i-1)*scale) / ((1 + scale*rate)*i)
                    prob *= np.cumprod(np.r_[p0, ratio])[k[:, col]]
                q = (squared / (mu + phi*mu**2)).sum(1)
                self.assertAlmostEqual(prob.sum(), 1., places=12)
                self.assertAlmostEqual(mean[j], prob @ q, places=10)
                self.assertAlmostEqual(var[j], prob @ (q-mean[j])**2, places=9)

    def test_fold_isolation_and_order_statistic(self):
        k, stim, c, theta = synthetic(.35, repeats=4, cells=20)
        n = len(k) // 5
        # Include unaudited gratings and a target with a different fold size.
        k = np.vstack([k, k[:50]])
        stim = np.r_[stim, np.repeat("grating", 3), np.repeat("dots", 47)]
        c = np.r_[c, [.01, .02, .04], np.ones(47)]
        theta = np.r_[theta, np.zeros(3), np.full(47, np.nan)]

        def run():
            with patch.object(exp11, "fit_basis", wraps=exp11.fit_basis) as templates:
                scores, flags, audit = exp11.crossfit(k, stim, c, theta)
            # Outer raw, Anscombe, NB-VS and three inner NB-VS fits for fold 0.
            return scores, flags, audit, [call.args for call in templates.call_args_list[:6]]

        scores, flags, audit, bases = run()
        self.assertEqual(tuple(scores), exp11.DETECTORS)
        self.assertEqual(len(audit), 5)
        for i, detail in enumerate(audit):
            self.assertEqual(detail["calibration_fold"], (i+1) % 5)
            self.assertEqual(detail["n_valid_test"], n)
            self.assertEqual(detail["n_fit"], 3*n)
            self.assertEqual(detail["n_cal"], n)
        local, _ = exp11.model_scores(k[2*n:5*n], theta[2*n:5*n], c[2*n:5*n],
                                      np.repeat([2, 3, 4], n), k[n:2*n])
        for key in scores:
            self.assertTrue(np.isnan(scores[key][5*n:5*n+3]).all())
            self.assertTrue(np.isfinite(scores[key][-47:]).all())
            rank = math.ceil(.95*(n+1))
            cut = audit[0]["thresholds"][key]
            self.assertEqual(cut["rank"], rank)
            self.assertAlmostEqual(cut["cutoff"], np.sort(local[key])[rank-1], places=10)
            np.testing.assert_array_equal(flags[key][:n], scores[key][:n] > cut["cutoff"])

        # Relabel test AND calibration within the eligible set. Corrupt all
        # targets, excluded gratings and all except one test grating.
        theta[:2*n] = np.roll(theta[:2*n], 9)
        c[:2*n] = c[:2*n][::-1]
        k[:n-1] += 100
        k[5*n:] = 0
        changed, decisions, after, inputs = run()
        np.testing.assert_equal(bases, inputs)
        np.testing.assert_equal(audit[0], after[0])
        for key in scores:
            self.assertEqual(scores[key][n-1], changed[key][n-1])
            self.assertEqual(flags[key][n-1], decisions[key][n-1])

        # Calibration counts can move cuts, but cannot change any fitted model.
        k[n:2*n, 0] += 1000
        _, _, shifted, inputs = run()
        np.testing.assert_equal(bases, inputs)
        self.assertNotEqual(shifted[0].pop("thresholds"), audit[0].pop("thresholds"))
        np.testing.assert_equal(shifted[0], audit[0])


class Hierarchy(unittest.TestCase):
    def test_area_selection_and_exact_qc(self):
        electrodes = dict(id=np.array([12, 21, 36]),
                          location=SimpleNamespace(asstr=lambda: np.array(["LP", "VISp", "other"])))
        units = dict(peak_channel_id=np.array([21, 12, 12, 12, 36, 21, 12]),
                     snr=np.array([2., 1.5, 2., 2., 3., 2., 1.6]),
                     isi_violations=np.array([.1, .1, .5, .1, .1, .49, .1]),
                     presence_ratio=np.array([1., 1., 1., .9, 1., 1., .91]))
        rows = exp11.area_units(electrodes, units, ["VISp", "LP", "LGd"])
        np.testing.assert_array_equal(rows["VISp"], [0, 5])
        np.testing.assert_array_equal(rows["LP"], [6])
        self.assertFalse(len(rows["LGd"]))

    def test_count_matching(self):
        def selections(n, area="LP", seed=202611):
            return list(exp11.selections(np.arange(n) % 3 != 0, "42", area, 50, 8, seed))

        self.assertEqual(selections(29), [])
        for n in (30, 37, 49):
            self.assertEqual(len(selections(n)), 1)
        self.assertEqual(len(selections(50)), 9)
        for _, _, units in selections(50):
            np.testing.assert_array_equal(units, np.arange(50))
        draws = selections(83)
        np.testing.assert_equal(draws, selections(83))
        self.assertEqual(len(draws), 9)
        self.assertEqual(len(set(tuple(r[2]) for r in draws[1:])), 8)
        for i, (mode, replicate, units) in enumerate(draws[1:]):
            self.assertEqual((mode, replicate), ("matched", i))
            self.assertEqual(len(units), 50)
            self.assertEqual(len(np.unique(units)), 50)
            self.assertTrue(((units >= 0) & (units < 83)).all())
        for alternative in (selections(83, "VISam"), selections(83, seed=202612)):
            self.assertFalse(np.array_equal(draws[1][2], alternative[1][2]))
        visp = selections(83, "VISp")
        self.assertEqual(visp[1][0], "good_only")
        np.testing.assert_array_equal(visp[1][2], np.flatnonzero(np.arange(83) % 3 != 0))

    def test_exact_spearman(self):
        x = np.array(list(exp11.HIERARCHY.values()))
        for direction in (-1, 1):
            result = exp11.exact_spearman(x, direction * np.arange(8))
            self.assertEqual(result["rho"], direction)
            self.assertEqual(result["n_permutations"], math.factorial(8))
            self.assertAlmostEqual(result["p_exact"], 2/math.factorial(8))
        tied = exp11.exact_spearman(x[:5], [1, 1, 2, 2, np.nan])
        self.assertEqual(tied["n_areas"], 4)
        self.assertAlmostEqual(tied["rho"], math.sqrt(.8))
        self.assertAlmostEqual(tied["p_exact"], 8/24)
        constant = exp11.exact_spearman(x, np.ones(8))
        self.assertTrue(np.isnan(constant["rho"]) and np.isnan(constant["p_exact"]))

    def test_session_weighting_and_contrast_drift(self):
        def run(phi, tilt, auroc):
            fraction = np.linspace(.4, .8, 6)
            curves = dict(norm_fraction=fraction)
            for key in exp11.FLATNESS:
                curves[key + "_fpr"] = .05 + tilt * np.linspace(-1, 1, 6)
            curves["raw_residual_exact_contrast=1+spikes_auroc"] = np.array(auroc)
            return dict(area="VISp", mode="matched", n_units=50, curves=curves,
                        mean_fano=1 + phi*10, phi_pop=phi)

        a = run(.1, .02, [.7, .6, .8, np.nan])
        b = run(.3, .02, [.9, .8, .8, np.nan])
        c = run(.4, -.02, [.8, .9, np.nan, np.nan])
        sessions = [dict(qc_counts={"VISp": 60}, runs=rows) for rows in ([a, b], [c])]
        rows, tests = exp11.hierarchy_summary(sessions)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["n_sessions"], row["n_runs"]), (2, 3))
        self.assertAlmostEqual(row["phi_pop"], .3)
        self.assertAlmostEqual(row["alpha"], 1/.3)
        self.assertAlmostEqual(row["mean_fano"], 4.)
        self.assertAlmostEqual(row["raw_residual_fpr_flatness"], 0.)
        self.assertAlmostEqual(row["norm_fraction_drift_cv"], np.linspace(.4, .8, 6).std()/.6)
        self.assertAlmostEqual(row["raw_residual_exact_contrast=1+spikes_auroc"], .8)
        self.assertTrue(all(t["n_areas"] == 1 and np.isnan(t["rho"]) for t in tests))


if __name__ == "__main__":
    unittest.main(verbosity=2)
