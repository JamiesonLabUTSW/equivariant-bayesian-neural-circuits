#!/usr/bin/env python3
"""Numerical checks and an end-to-end 8-seed CPU run in a temporary directory."""

import csv
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import exp12_spiking_and_dh_parallel as e
import numpy as np
import torch


def setUpModule():
    torch.set_num_threads(1)


class SpikingTests(unittest.TestCase):
    def test_poisson_signal_and_spontaneous_counts(self):
        torch.manual_seed(713)
        size = 250_000
        for m, (r, bg) in itertools.product((1, 4, 16, 64), [(0.6, 0), (0, 0.5), (0.6, 0.5)]):
            with self.subTest(m=m, rate=r, background=bg):
                counts = e.spike_counts(torch.full((size,), float(r)), m, bg)
                expected = m * (40 * r + bg) * 0.0005
                self.assertGreater(float(counts.sum()), 0)
                self.assertTrue(torch.equal(counts, counts.round()))
                # Six standard errors using the Poisson second and fourth moments.
                self.assertAlmostEqual(
                    float(counts.mean()), expected, delta=6 * math.sqrt(expected / size)
                )
                self.assertAlmostEqual(
                    float(counts.var()),
                    expected,
                    delta=6 * math.sqrt((expected + 2 * expected**2) / size),
                )

    def test_one_draw_supplies_recurrence_and_relay(self):
        torch.manual_seed(714)
        angles = torch.tensor([[1.7, 0.0]])
        rings = e.SpikingRings(angles, 4, vacant=1)
        rings.start(rings.batch, 0, 1)
        r = rings.rates()
        torch.manual_seed(715)
        counts = torch.poisson((40 * r + 0.5) * (4 * 0.0005))
        drive = counts / (4 * 40 * 0.0005) - 0.5 / 40
        expected = rings.u + (e.e7.recurrence(drive, rings.c, rings.s) - rings.u) * 0.05
        torch.manual_seed(715)
        rings.advance(r)
        torch.testing.assert_close(rings.u, expected)
        torch.testing.assert_close(rings.rel, 0.1 * drive)

    def test_large_population_converges_to_exp7_through_exchange(self):
        torch.manual_seed(717)
        angles = torch.tensor([[0.317, 0.0], [-1.6, 0.0]])
        reference = e.e7.BistableRings(angles, eta=0, vacant=1)
        spiking = e.SpikingRings(angles, 100_000_000, vacant=1)
        for model in (reference, spiking):
            model.start(model.batch, 0, 1)
            for _ in range(140):
                model.advance(model.rates())
        torch.testing.assert_close(spiking.rates(), reference.rates(), rtol=0, atol=0.003)
        self.assertLess(float(spiking.rates()[:, 0].max()), 0.10)

    def test_large_population_controller_recovers_common_neighbor_pattern(self):
        # Positive control outside the reported grid. A broken controller
        # could otherwise look like poor recall at every finite population.
        phases = e.e7.make_paired_initial_phases(8, "cpu")
        with patch.object(e, "M_VALUES", (100_000_000,)):
            metrics, _, _ = e.spiking_permutations(phases)
        star, path = metrics["strict"][:, 0].mean(-1)
        self.assertGreater(min(star[0], star[1], path[0]), 0.5)
        self.assertLess(path[1], 0.5)

    def test_lock_needs_angular_accuracy_and_a_bump(self):
        theta = torch.arange(128) * (2 * math.pi / 128)
        r = (0.5 + 0.4 * theta.cos()).repeat(4, 4, 1)
        r[1, 2] = 0.0
        r[2, 3] = 0.5 + 0.4 * (theta - math.radians(21)).cos()
        r[3, 1] = 0.5 + 0.4 * (theta - math.radians(341)).cos()
        ok = e.item_lock(r, theta.cos(), theta.sin(), torch.zeros(4, 4))
        self.assertEqual(ok.tolist(), [True, False, False, True])


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="exp12-smoke-")
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)
        subprocess.run(
            [sys.executable, "-B", e.__file__, "--smoke", "--out-dir", str(cls.out)], check=True
        )
        cls.result = json.loads((cls.out / "exp12_spiking_dh_results.json").read_text())
        cls.a, cls.b = cls.result["part_a"], cls.result["part_b"]
        cls.cells = {(c["topology"], c["status"], c["target"]): c for c in cls.b["conditions"]}
        with (cls.out / "exp12_dh6_parallel_lesion.csv").open(newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_spiking_preflight(self):
        self.assertEqual(self.result["device"], "cpu")
        self.assertEqual(self.result["n_seeds"], 8)
        self.assertEqual(self.result["T"], 2)
        self.assertEqual(self.a["r_bg_hz"], 0.5)
        self.assertEqual(self.a["R_max_hz"], 40)
        checks = {c["M"]: c for c in self.a["preflight"]}
        self.assertEqual(set(checks), set(e.M_VALUES))
        self.assertEqual(checks[64]["off_violations"], 0)
        self.assertEqual(checks[64]["off_bump_ignitions"], 0)
        self.assertGreater(checks[64]["off_max_rate"], 0)
        self.assertLess(checks[64]["off_max_rate"], 0.1)
        self.assertEqual(checks[64]["bump_survived"], 8)
        self.assertEqual(checks[64]["source_vacant_since_70ms"], 8)
        self.assertGreater(checks[1]["off_violations"], 0)
        self.assertGreater(checks[1]["off_ignition_rate"], 0)
        self.assertGreater(checks[1]["bump_median_drift_deg"], checks[64]["bump_median_drift_deg"])
        self.assertGreater(checks[64]["relay_strict_2s"], 0)

    def test_spiking_factorial_and_contrasts(self):
        with (self.out / "exp12_spiking_summary.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        graphs = ["Star4_empty_hub_buf", "P4_center_empty_buf"]
        self.assertEqual(self.a["target_order"], ["213", "321"])
        # Each population size has one preflight and every graph/target pair.
        self.assertCountEqual(
            [int(r["M"]) for r in rows if r["test"] == "preflight"], e.M_VALUES
        )
        n_cells = len(e.M_VALUES) * len(graphs) * len(self.a["target_order"])
        self.assertEqual(len(rows), len(e.M_VALUES) + n_cells)
        self.assertEqual(self.a["policy"], "vacancy_gain")
        raw = {(c["M"], c["condition"]): c["by_target_seed"] for c in self.a["conditions"]}
        self.assertEqual(set(raw), set(itertools.product(e.M_VALUES, graphs)))
        strict = {}
        for row in rows:
            if row["test"] == "preflight":
                continue
            self.assertEqual(row["test"], "permutation")
            key = int(row["M"]), row["condition"]
            t = self.a["target_order"].index(row["target"])
            cell = raw[key]
            self.assertEqual(row["common_vacant_route"], str(key[1] == graphs[0] or t == 0))
            ok = (np.array(cell["hub_peak"][t]) < 0.1) & cell["cued"][t]
            self.assertEqual(ok.shape, (8,))
            np.testing.assert_array_equal(ok, cell["strict"][t])
            self.assertEqual(float(row["strict_recall"]), ok.mean())
            strict[key, t] = ok.astype(int)
        self.assertEqual(len(strict), n_cells)
        clean = []
        for contrast in self.a["contrasts"]:
            m = contrast["M"]
            gap = [strict[(m, graphs[0]), t] - strict[(m, graphs[1]), t] for t in (0, 1)]
            interaction = contrast["interaction_321_minus_213"]
            self.assertEqual(interaction["mean"], (gap[1] - gap[0]).mean())
            if contrast["min_common_strict"] >= 0.90 and interaction["lo"] > 0:
                clean.append(m)
        self.assertEqual(self.a["M_star"], min(clean, default=None))

    def test_all_matchings_and_targets(self):
        graphs = {(g["topology"], g["status"]): g for g in self.b["graphs"]}
        self.assertEqual(len(graphs), 6)
        self.assertEqual(len(self.cells), 6 * 24)
        self.assertEqual(len(self.rows), len(self.cells))
        for row in self.rows:
            if row["depth"]:
                self.assertEqual(float(row["scheduled_ms"]), 70 * int(row["depth"]))
        self.assertEqual(
            self.cells["C6", "intact", "5432"]["plan"],
            [[[0, 2], [1, 3]], [[0, 5], [1, 4]], [[0, 2], [1, 3]]],
        )
        for name, n_edges, nu in [("Star6", 5, 1), ("C6", 6, 3), ("DH6", 9, 2)]:
            intact = graphs[name, "intact"]
            self.assertEqual(len(intact["edges"]), n_edges)
            self.assertEqual(intact["matching_number"], nu)
            for status in ("intact", "hub0_lesion"):
                edges = graphs[name, status]["edges"]
                if status == "hub0_lesion":
                    self.assertEqual(edges, [edge for edge in intact["edges"] if 0 not in edge])
                for p in itertools.permutations("2345"):
                    cell = self.cells[name, status, "".join(p)]
                    if cell["plan"] is None:
                        self.assertEqual((name, status), ("Star6", "hub0_lesion"))
                        self.assertNotEqual(cell["task"], "identity")
                        continue
                    state = list("002345")
                    for layer in cell["plan"]:
                        self.assertEqual(len(set(itertools.chain(*layer))), 2 * len(layer))
                        for i, j in layer:
                            self.assertIn([i, j], edges)
                            state[i], state[j] = state[j], state[i]
                    self.assertEqual(state, ["0", "0", *p])

    def test_depth_and_physical_lock(self):
        intact = {
            r["topology"]: r
            for r in self.rows
            if r["status"] == "intact" and r["task"] == "disjoint_double_swap"
        }
        for name, depth in [("Star6", 6), ("DH6", 3), ("C6", 1)]:
            row = intact[name]
            self.assertEqual(row["target"], "3254")
            self.assertEqual(int(row["depth"]), depth)
            self.assertEqual(float(row["scheduled_ms"]), 70 * depth)
            self.assertEqual(int(row["strict_successes"]), 8)
            self.assertLess(float(row["t_converge_ms"]), 70 * depth)
        star, dh = [
            np.array(self.cells[name, "intact", "3254"]["t_converge_ms"])
            for name in ("Star6", "DH6")
        ]
        self.assertTrue((star > 1.8 * dh).all())
        self.assertAlmostEqual(self.b["median_star_over_dh_speedup"], np.median(star / dh))

    def test_lesion_survival_all_s4(self):
        for (name, status, target), cell in self.cells.items():
            disconnected = name == "Star6" and status == "hub0_lesion" and target != "2345"
            self.assertEqual(cell["strict"], [not disconnected] * 8)
            self.assertEqual([t is None for t in cell["t_converge_ms"]], [disconnected] * 8)
            self.assertTrue((np.array(cell["buffer_peaks"]) < 0.1).all())
            if name == "DH6" and status == "hub0_lesion":
                for layer in cell["plan"]:
                    self.assertEqual(len(layer), 1)
                    self.assertIn(1, layer[0])

    def test_paired_rasters_reproduce_last_miss_and_vacancy(self):
        with np.load(self.out / "exp12_hero_rasters.npz", allow_pickle=False) as hero:
            r = hero["ring_r"]
            self.assertEqual(r.shape, (3, 4001, 6, 128))
            np.testing.assert_allclose(hero["t"], np.linspace(0, 2, 4001))
            np.testing.assert_array_equal(hero["init_phases"], self.result["initial_phases_rad"][0])
            np.testing.assert_array_equal(r[0, 0], r[1, 0])
            np.testing.assert_array_equal(r[0, 0, 1:], r[2, 0, 1:])
            self.assertTrue((r[2, :, 0] == 0).all())
            # At the end of layer one, DH6 has both scratchpads loaded.
            np.testing.assert_array_equal(
                r[:, 140, :2].max(-1) > 0.5, [[True, True], [True, False], [False, True]]
            )
            z = r[:, :, 2:] @ (np.exp(1j * hero["theta"]) / 128)
            cues = hero["init_phases"][[1, 0, 3, 2]]
            err = abs(np.angle(z * np.exp(-1j * cues)))
            locked = ((err < math.radians(20)) & (2 * abs(z) > 0.15)).all(-1)
            for i, (name, status) in enumerate(zip(hero["topology"], hero["status"])):
                cell = self.cells[name, status, "3254"]
                t = (np.flatnonzero(~locked[i])[-1] + 1) * 0.5
                self.assertAlmostEqual(t, cell["t_converge_ms"][0])
                np.testing.assert_array_equal(r[i, -1, :2].max(-1), cell["buffer_peaks"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
