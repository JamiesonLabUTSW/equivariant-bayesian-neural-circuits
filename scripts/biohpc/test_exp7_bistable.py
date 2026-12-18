#!/usr/bin/env python3
"""Run the numerical checks and the entire 8-seed CPU CLI in a temporary directory."""

import csv
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import exp7_bistable_vacancy as e
import numpy as np
import torch


class RingTests(unittest.TestCase):
    def test_exact_roots_and_multipliers(self):
        theta = torch.arange(e.N, dtype=torch.float64) * (2 * math.pi / e.N)
        c, s = theta.cos(), theta.sin()
        shape = 1 + (theta - 0.317).cos()

        def step(u):
            return u + (e.recurrence(e.pv_rate(u), c, s) - u) * e.DT / e.TAU

        for amplitude, multiplier in [(0, 0.95), (2, 1.025), (8, 0.975)]:
            u = shape * amplitude
            torch.testing.assert_close(step(u), u)
            eps = 1e-6
            slope = (step(u + eps * shape) - step(u)).mean() / eps
            self.assertAlmostEqual(float(slope), multiplier, places=6)
        # Perturb the first harmonic independently from the mean.
        q = 1 - 1e-5
        perturbed = step(8 * (1 + q * c))
        ratio = 2 * (perturbed * c).mean() / perturbed.mean()
        self.assertAlmostEqual(float((ratio - 1) / (q - 1)), 1 - 2 * e.DT / (3 * e.TAU), places=5)

    def test_noiseless_relay_crosses_both_basin_boundaries(self):
        rings = e.BistableRings(torch.tensor([[0.317, 0.0]]), 0, vacant=1)
        # Exact equilibrium initial condition for the analytical relay check.
        shape = 1 + (rings.theta - 0.317).cos()
        rings.u[0, 0] = 8 * shape
        rings.start(rings.batch, 0, 1)
        for _ in range(40 + 70):
            rings.advance(rings.rates())
        q = 1 - e.DT / e.TAU
        d = math.exp(-e.DT / 0.250)
        src = 8 * q**70
        dst = 8 * (1 - 0.9**40) * (1 - q) * sum(q ** (70 - k) * d**k for k in range(1, 71))
        self.assertLess(src, 2)
        self.assertGreater(dst, 2)
        torch.testing.assert_close(rings.u[0, 0], src * shape, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(rings.u[0, 1], dst * shape, atol=2e-5, rtol=1e-5)
        for _ in range(500):
            rings.advance(rings.rates())
        self.assertLess(float(rings.u[0, 0].abs().max()), 1e-6)
        self.assertAlmostEqual(float(rings.u[0, 1].mean()), 8, places=4)

    def test_peak_vacancy_and_occupied_cues(self):
        theta = torch.arange(e.N) * (2 * math.pi / e.N)
        r = (0.5 + 0.4 * theta.cos()).repeat(6, 4, 1)
        r[:, 0] = 0
        r[1, 0] = 0.5  # zero harmonic, but not OFF
        r[2, 0, 5] = e.OFF_THRESH  # strict inequality, even at a single unit
        r[3, 2] = 0  # angle zero would match without the amplitude guard
        r[4, 3] = 0.5 + 0.4 * (theta - math.radians(21)).cos()
        r[5, 0] = 0.09
        m = e.score(r, theta.cos(), theta.sin(), torch.zeros(6, 3), True)
        np.testing.assert_array_equal(m["cued"].ravel(), [1, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(m["strict"].ravel(), [1, 0, 0, 0, 0, 1])
        self.assertNotIn(
            "strict", e.score(r[:, 1:], theta.cos(), theta.sin(), torch.zeros(6, 3), False)
        )

    def test_common_vacant_neighbor(self):
        expected = {
            e.STAR: {"132", "213", "321"},
            e.CENTER: {"213"},
            e.CYCLE: {"321"},
            e.END: set(),
            e.P3: set(),
        }
        phases = e.make_paired_initial_phases(64, "cpu").double()
        boundary = torch.tensor([[180.0, 0, 45, 90]], dtype=torch.float64).deg2rad()
        for name, targets in expected.items():
            cond = e.CONDITIONS[name]
            proof = e.route_checks(cond, torch.cat([phases, boundary]))
            self.assertEqual(set(proof["routes"]), targets)
            self.assertEqual(proof["pair_universal"], name == e.STAR)
            edges = {frozenset(edge) for edge in cond.edges}
            for target, route in proof["routes"].items():
                states = route["states"]
                self.assertEqual(states[0], [0, 1, 2, 3])
                self.assertEqual(states[-1], [0, *map(int, target)])
                self.assertEqual(len(states), 4)
                self.assertGreater(min(route["min_gains"]), 0)
                for old, new in itertools.pairwise(states):
                    self.assertEqual(sorted(new), [0, 1, 2, 3])
                    self.assertIn(frozenset(k for k in range(4) if old[k] != new[k]), edges)
        self.assertAlmostEqual(
            e.vacancy_gain(e.CONDITIONS[e.STAR]) * (0.75 - math.cos(math.pi / 4)), 1
        )

    def test_intervals(self):
        # Enumerate all resamples independently for a small paired contrast.
        differences = [-1, 0, 1, 1]
        means = sorted(sum(sample) / 4 for sample in itertools.product(differences, repeat=4))
        ci = e.paired_bootstrap(differences)
        self.assertEqual(ci["mean"], 0.25)
        for key, quantile in [("lo", 0.025), ("hi", 0.975)]:
            self.assertEqual(ci[key], means[math.ceil(len(means) * quantile) - 1])
        self.assertAlmostEqual(e.binomial(np.zeros(8))["hi"], 1 - 0.025 ** (1 / 8))
        self.assertAlmostEqual(e.binomial(np.ones(8))["lo"], 0.025 ** (1 / 8))


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory(prefix="exp7-smoke-")
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)
        subprocess.run(
            [
                sys.executable,
                "-B",
                e.__file__,
                "--smoke",
                "--device",
                "cpu",
                "--out-dir",
                str(cls.out),
            ],
            check=True,
        )
        cls.result = json.loads((cls.out / "exp7_bistable_results.json").read_text())
        cls.cells = {
            (c["policy"], c["condition"], c["dynamics"], c["eta"]): c
            for c in cls.result["conditions"]
        }

    def test_isolated_retention_and_transfer(self):
        sweep = self.result[e.BISTABLE]["deterministic_sweep"]
        self.assertEqual([r["roots"] for r in sweep], [[2, 8], [4, 4], []])
        self.assertAlmostEqual(sweep[0]["mean_u_2s"], 8)
        self.assertLess(sweep[-1]["mean_u_2s"], 1e-6)
        for eta in ("0.05", "0.15"):
            check = self.result["preflight"][e.BISTABLE][eta]
            self.assertEqual(check["trials"], 100)
            self.assertEqual(check["off_violations"], 0)
            self.assertLess(check["off_max_rate"], e.OFF_THRESH)
            self.assertEqual(check["bump_survived"], 100)
            self.assertLess(check["bump_median_drift_deg"], 5)
            self.assertGreater(check["source_vacant_throughout"], 95)
            self.assertGreater(check["move_passed_throughout"], 95)
            for time in ("70ms", "170ms", "2000ms"):
                self.assertEqual(check["move"][time]["arrived"], 100)
                self.assertEqual(check["move"][time]["passed"], 100)
            foil = self.result["preflight"][e.SUPER][eta]
            self.assertLess(foil["move"]["70ms"]["source_amp_median"], 0.10)
            self.assertGreater(foil["move"]["170ms"]["source_amp_median"], e.BUMP_THRESH)
            self.assertEqual(foil["source_vacant_throughout"], 0)

    def test_full_factorial_and_paired_statistics(self):
        self.assertEqual(self.result["device"], "cpu")
        self.assertEqual(self.result["n_seeds"], 8)
        self.assertEqual(self.result["target_order"], ["123", "132", "213", "231", "312", "321"])
        np.testing.assert_array_equal(
            self.result["initial_phases_rad"], e.make_paired_initial_phases(8, "cpu")
        )
        expected = set(
            itertools.product(
                [e.FIXED, e.CALIBRATED],
                [e.P3, e.STAR, e.CYCLE, e.CENTER, e.END],
                [e.SUPER, e.BISTABLE],
                [0.05, 0.15],
            )
        )
        self.assertEqual(set(self.cells), expected)
        with (self.out / "exp7_per_target.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(expected) * 6)
        seen = set()
        for row in rows:
            key = row["policy"], row["condition"], row["dynamics"], float(row["eta"])
            t = e.LABELS.index(row["target"])
            seen.add((key, t))
            cell = self.cells[key]
            raw = cell["by_target_seed"]
            for metric in ("cued", "strict"):
                if metric == "strict" and key[1] == e.P3:
                    self.assertEqual(row["strict_mean"], "")
                    continue
                v = np.array(raw[metric][t], int)
                self.assertEqual(v.shape, (8,))
                self.assertEqual(int(row[metric + "_successes"]), v.sum())
                self.assertLessEqual(float(row[metric + "_lo"]), v.mean())
                self.assertGreaterEqual(float(row[metric + "_hi"]), v.mean())
                if metric == "strict":
                    peak = np.array(raw["hub_peak"][t])
                    np.testing.assert_array_equal(v, (peak < e.OFF_THRESH) & raw["cued"][t])
                if key[2] == e.BISTABLE:
                    ref = self.cells[key[0], key[1], e.SUPER, key[3]]
                    paired = v - ref["by_target_seed"][metric][t]
                    self.assertEqual(
                        float(row[metric + "_minus_supercritical_mean"]), paired.mean()
                    )
                    self.assertEqual(cell["proposed"], ref["proposed"])
        self.assertEqual(len(seen), len(rows))
        self.assertEqual(len(self.result["topology_contrasts"]), 8)
        for contrast in self.result["topology_contrasts"]:
            for metric in ("strict", "cued"):
                gap = {}
                for name in (e.STAR, e.CENTER):
                    key = contrast["policy"], name, contrast["dynamics"], contrast["eta"]
                    by_target = self.cells[key]["by_target"]
                    gap[name] = by_target["321"][metric]["mean"] - by_target["213"][metric]["mean"]
                interaction = contrast[metric]["interaction_321_minus_213"]
                self.assertEqual(interaction["mean"], gap[e.STAR] - gap[e.CENTER])

    def test_star_321_strict_vacancy(self):
        for eta in e.ETAS:
            for policy in (e.FIXED, e.CALIBRATED):
                foil = self.cells[policy, e.STAR, e.SUPER, eta]["by_target"]["321"]
                self.assertEqual(foil["strict"]["successes"], 0)
                self.assertEqual(foil["hub_vacant"]["successes"], 0)
            # The fixed-k control allows repeated departures from the correct
            # state. The calibrated gate is the vacancy-retention intervention.
            cell = self.cells[e.CALIBRATED, e.STAR, e.BISTABLE, eta]["by_target"]["321"]
            self.assertGreater(cell["strict"]["mean"], 0.5)

    def test_exp4_physical_reference(self):
        phases = e.make_paired_initial_phases(8, "cpu")
        _, cued, diag = e.exp4.physical(e.CONDITIONS[e.STAR], phases, 0.05, e.TRIAL_SEED)
        cell = self.cells[e.FIXED, e.STAR, e.SUPER, 0.05]
        np.testing.assert_array_equal(cell["by_target_seed"]["cued"], cued[:, :, -1])
        self.assertEqual(diag["accepted_per_trial"], cell["accepted"] / 48)

    def test_paired_raster(self):
        with np.load(self.out / "exp7_hero_rasters.npz", allow_pickle=False) as hero:
            r = hero["ring_r"]
            self.assertEqual(r.shape, (2, 2, 401, 4, 128))
            self.assertEqual(hero["accepted_leaf_by_tick"].shape, (2, 2, 4000))
            self.assertTrue(np.isfinite(r).all())
            np.testing.assert_allclose(hero["t"], np.linspace(0, 2, 401))
            seed = int(hero["seed_index"])
            np.testing.assert_array_equal(
                hero["init_phases"], self.result["initial_phases_rad"][seed]
            )
            for p, policy in enumerate(hero["policies"]):
                for d, model in enumerate(hero["dynamics"]):
                    final = self.cells[policy, e.STAR, model, 0.05]["by_target_seed"]
                    self.assertEqual(r[p, d, -1, 0].max(), final["hub_peak"][-1][seed])
                    ph = hero["ring_phase"][p, d, -1, 1:]
                    mag = hero["ring_mag"][p, d, -1, 1:]
                    err = np.angle(np.exp(1j * (ph - hero["init_phases"][[3, 2, 1]])))
                    correct = ((abs(err) < math.radians(20)) & (mag > 0.15)).all()
                    self.assertEqual(correct, final["cued"][-1][seed])


if __name__ == "__main__":
    unittest.main(verbosity=2)
