#!/usr/bin/env python3
"""CPU checks for Exp 15, including both arms of the actual CLI."""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import exp15_lif_and_bptt_hubs as e
import numpy as np
import torch


def setUpModule():
    torch.set_num_threads(1)


class ConductanceTests(unittest.TestCase):
    def test_dale_kernel_and_reversals(self):
        # Test every single-bin impulse including diametrically opposite bins.
        r = e.LIF(torch.zeros(e.BINS, 1), torch.ones(1), 1, 5.0)
        r.synapses(torch.eye(e.BINS)[:, None])
        ge, gi = r.conductances()
        self.assertGreaterEqual(float(ge.min()), 0.0)
        self.assertGreater(float(gi.min()), 0.0)
        actual = ge[:, 0] * e.BINS / (e.J * r.ae)
        torch.testing.assert_close(actual, (r.basis.T @ r.basis).clamp_min(0))
        r.gaba.zero_()
        self.assertEqual(float(r.conductances()[1].sum()), 0.0)
        v = torch.tensor([-60.0, -60.0, -60.0])
        v1, _, _ = e.lif_step(
            v, torch.zeros(3), torch.tensor([0.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 1.0]), 0.0
        )
        self.assertTrue(e.INH < v1[2] < v1[0] < v1[1] < e.EXC)

    def test_absolute_refractory_and_reset(self):
        v, ref = torch.tensor([e.RESET]), torch.zeros(1, dtype=torch.int8)
        times = []
        for t in range(80):
            v, ref, spike = e.lif_step(v, ref, 100.0, 0.0, 0.0)
            if spike.item():
                times.append(t * e.DT)
                self.assertEqual(v.item(), e.RESET)
                self.assertEqual(ref.item() * e.DT, 2.0)
            if ref.item():
                self.assertEqual(v.item(), e.RESET)
        self.assertGreater(len(times), 10)
        self.assertGreaterEqual(float(np.diff(times).min()), 2.0)
        self.assertLessEqual(float(np.diff(times).max()), 2.0 + e.DT)

    def test_conductance_impulse_decay(self):
        for tau in e.TAU.values():
            r = e.LIF(torch.zeros(1, 1), torch.ones(1), 4, tau)
            r.synapses(torch.full_like(r.hz, 100.0))
            ge, gi = (x.clone() for x in r.conductances())
            self.assertTrue((gi > 0).all())
            for _ in range(10):
                r.synapses(torch.zeros_like(r.hz))
            after_e, after_i = r.conductances()
            torch.testing.assert_close(after_e, ge * math.exp(-5 / tau))
            torch.testing.assert_close(after_i, gi * math.exp(-5 / e.GABA))

    def test_poisson_high_m_bistability_one_second(self):
        torch.manual_seed(780)
        tau = torch.tensor([5.0, 5.0, 80.0, 80.0])[:, None]
        r = e.LIF(torch.zeros(1, 4), torch.tensor([0, 1, 0, 1]), 64, tau)
        r.encode()
        amp = r.read()[1]
        off = r.hz.amax(-1)
        for _ in range(int(1000 / e.DT)):
            r.tick()
            amp = torch.minimum(amp, r.read()[1])
            off = torch.maximum(off, r.hz.amax(-1))
        self.assertTrue((amp[:, 1::2] > 40.0).all())
        self.assertTrue((off[:, ::2] < e.OFF).all())
        self.assertGreater(float(off[:, ::2].min()), 0.0)
        _, final = r.read()
        self.assertAlmostEqual(float(final[0, 1]), float(final[0, 3]), delta=3.0)

    def test_filter_variance_and_unit_dc_gain(self):
        # Independent stationary draws of a filtered Poisson spike count.
        gen = torch.Generator().manual_seed(304)
        counts = torch.poisson(torch.full((4096, 1600), 0.2), generator=gen)
        variances = []
        for tau in e.TAU.values():
            a = e.alpha(tau)
            kernel = a * (1 - a) ** torch.arange(counts.shape[1])
            self.assertAlmostEqual(float(kernel.sum()), 1.0, delta=0.0001)
            expected = 0.2 * a / (2 - a)
            var = float((counts @ kernel).var())
            self.assertAlmostEqual(var / expected, 1.0, delta=0.10)
            variances.append(var)
        self.assertGreater(variances[0] / variances[1], 13.0)

    def test_relay_gates_without_rewriting_state(self):
        r = e.LIF(torch.zeros(1, 3), torch.ones(3), 4, 80.0)
        r.hz[0, 0, :8] = 50.0
        r.e.copy_(r.hz @ r.project)
        before = [x.clone() for x in (r.v, r.e, r.pv, r.hz)]
        ge, _ = r.conductances()
        r.exchange(torch.tensor([[1, 0, 2]]))
        torch.testing.assert_close(r.conductances()[0], ge[:, [1, 0, 2]])
        for actual, old in zip((r.v, r.e, r.pv, r.hz), before):
            torch.testing.assert_close(actual, old)

    def test_terminal_recall_differs_from_continuous_conservation(self):
        rows = []
        for m in (64, 16):
            for syn in ("NMDA", "AMPA"):
                ok = np.ones(3, dtype=bool)
                high = np.full(3, 50.0)
                low = np.zeros(3)
                drift = np.full(3, 1.0 if syn == "NMDA" else 25.0)
                rows.append(
                    e.preflight_row(
                        m, syn, drift, high, high, high, low, low, ok, ok, ok & (m == 64)
                    )
                )
        critical, ratios = e.thresholds(rows, [])
        self.assertEqual(critical["NMDA"]["joint90"], 16)
        self.assertEqual(critical["NMDA"]["continuous90"], 64)
        self.assertIsNone(critical["AMPA"]["phase90"])
        self.assertEqual(ratios[0], {"M": 16, "ampa_over_nmda": 25.0})

    def test_local_evidence_with_and_without_common_neighbor(self):
        p0 = torch.tensor([[0.0, 0.0, math.pi / 2, math.pi]])
        for name, edges in e.FOUR.items():
            for label in ("213", "321"):
                phase, amp = p0.clone(), torch.tensor([[0.0, 50.0, 50.0, 50.0]])
                cue = p0[:, [0, *map(int, label)]]
                for _ in range(6):
                    peers = e.local_exchange(phase, amp, cue, torch.tensor(edges))
                    phase, amp = phase.gather(1, peers), amp.gather(1, peers)
                ok = e.locked(phase[:, 1:], amp[:, 1:], cue[:, 1:])
                self.assertEqual(ok.item(), name == "Star4" or label == "213")

    def test_six_ring_schedule_and_lesion(self):
        cells = e.plans6(tuple(e.e12.NAMED))
        self.assertEqual(len(cells), 24)
        for cell in cells:
            plan = cell["plan"]
            if plan is None:
                self.assertEqual((cell["topology"], cell["status"]), ("Star6", "hub0_lesion"))
                self.assertNotEqual(cell["target"], "2345")
                continue
            items = [0, 0, 2, 3, 4, 5]
            for layer in plan:
                used = {i for edge in layer for i in edge}
                self.assertEqual(len(used), 2 * len(layer))
                if cell["status"] == "hub0_lesion":
                    self.assertNotIn(0, used)
                for i, j in layer:
                    items[i], items[j] = items[j], items[i]
            self.assertEqual(items, [0, 0, *map(int, cell["target"])])
            if cell["target"] == "3254" and cell["status"] == "intact":
                self.assertEqual(len(plan), 3 if cell["topology"] == "DH6" else 6)


class LearnedTests(unittest.TestCase):
    def test_exact_continuous_rotation_equivariance(self):
        m = e.LearnedRings(3, 1, "all", 2).double()
        x = e.test_phases(m, 7, 19).double()
        angle = 0.35891  # not an integer shift of 32 bins
        c, s = math.cos(angle), math.sin(angle)
        rot = torch.tensor([[c, -s], [s, c]], dtype=x.dtype)
        states = m(x, trace=True)
        torch.testing.assert_close(m(x + angle, trace=True), states @ rot.T, atol=1e-12, rtol=1e-12)
        profile = e.profiles(states)
        self.assertGreaterEqual(float(profile.detach().min()), -1e-12)
        theta = torch.arange(32, dtype=x.dtype) * math.pi / 16
        torch.testing.assert_close(profile @ e.unit(theta) / 16, states)

    def test_no_rule_or_target_before_instruction(self):
        m = e.LearnedRings(3, 1, "local", 1)
        phase = e.test_phases(m, 5, 199)
        a = m(phase, trace=True)
        pre = a[: e.PRE + 1]
        torch.testing.assert_close(pre, pre[:, :, :1].expand_as(pre))
        self.assertEqual(float(pre[:, :, :, 0].detach().abs().max()), 0.0)
        with torch.no_grad():
            m.embedding.neg_()
        b = m(phase, trace=True)
        torch.testing.assert_close(pre, b[: e.PRE + 1])
        self.assertFalse(torch.allclose(a[-1], b[-1]))

    def test_final_only_bptt_gradients_and_descent(self):
        m = e.LearnedRings(3, 1, "local", 1)
        phase = e.test_phases(m, 12, 112)
        target = e.desired(phase, e.targets(3, "cpu")[1])
        losses = []
        # Fixed batch and small step. Stochastic Adam is not assumed monotone.
        for _ in range(10):
            m.zero_grad()
            loss = e.objective(m, m(phase), target, l1=0.0)
            loss.backward()
            losses.append(loss.item())
            self.assertGreater(float(m.capacity.grad.norm()), 1e-5)
            self.assertGreater(float(m.embedding.grad[:, :, 0].norm()), 1e-5)
            self.assertEqual(float(m.capacity.grad[0, 1, 3]), 0.0)
            with torch.no_grad():
                for param in m.parameters():
                    param.sub_(param.grad, alpha=0.01)
        self.assertTrue((np.diff(losses) < 0).all())

    def test_zero_silence_penalty_and_ablation(self):
        m = e.LearnedRings(3, 1, "all", 1)
        x = e.test_phases(m, 4, 95)
        goal = e.desired(x, e.targets(3, "cpu")[1])
        final = m(x)
        quiet = final.clone()
        quiet[:, :, 0] = 0
        torch.testing.assert_close(e.objective(m, final, goal), e.objective(m, quiet, goal))
        self.assertGreater(
            e.objective(m, final, goal, e.SILENCE).item(),
            e.objective(m, quiet, goal, e.SILENCE).item(),
        )

    def test_phase_only_loss_and_weak_signal_control(self):
        m = e.LearnedRings(3, 1, "all", 1)
        x = e.test_phases(m, 9, 938)
        goal = e.desired(x, e.targets(3, "cpu")[1])
        final = m(x)
        torch.testing.assert_close(e.objective(m, final, goal), e.objective(m, 0.1 * final, goal))
        weak = (0.05 * goal)[None].expand(e.PRE + e.STEPS + 1, *goal.shape)
        keys, values, times = e.scores(weak, goal, 0)
        self.assertTrue((values[..., keys.index("joint_accuracy")] == 1.0).all())
        self.assertTrue((values[..., keys.index("supported_joint_accuracy")] == 0.0).all())
        self.assertTrue((times == 0).all())
        _, scores, times = e.scores(torch.zeros_like(weak), goal, 0)
        self.assertTrue((scores[..., keys.index("mae_deg")] == 180.0).all())
        self.assertTrue((times == -1).all())

    def test_vectorized_seeds_have_independent_gradients(self):
        m = e.LearnedRings(4, 2, "all", 2)
        x = e.test_phases(m, 12, 950)
        goal = e.desired(x, e.targets(4, "cpu")[1])
        losses = e.objective(m, m(x), goal)
        losses[0].backward()
        for param in m.parameters():
            self.assertGreater(float(param.grad[0].norm()), 0.0)
            self.assertEqual(float(param.grad[1].norm()), 0.0)

    def test_dropout_distribution_and_lesion_every_step(self):
        m = e.LearnedRings(4, 2, "local", 2)
        gen = torch.Generator().manual_seed(77)
        mask = e.random_mask(m, 200, 0.25, gen)
        self.assertTrue((mask[:, :, 2:] == 1).all())
        self.assertTrue((mask.sum(2) >= 5).all())
        for i in range(2):
            self.assertAlmostEqual(float((1 - mask[:, :, i]).mean()), 0.125, delta=0.015)
        x = e.test_phases(m, 5, e.TEST_SEED)
        masks, ids = e.interventions(m, 6)
        for status, ix in (("ring0_lesion", [0, 0]), ("dominant_lesion", ids)):
            z = m(x, masks[status], trace=True)
            for seed, i in enumerate(ix):
                self.assertEqual(int(torch.count_nonzero(z[:, seed, :, i])), 0)
            self.assertGreater(int(torch.count_nonzero(z[..., 2:, :, :])), 0)

    def test_convergence_counts_relapses_and_failures(self):
        hits = torch.tensor([[1, 0, 1], [1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=torch.bool)
        self.assertEqual(e.convergence(hits).tolist(), [0, 3 * e.STEP_MS, -1])

    def test_direct_edges_and_balance(self):
        local = e.wiring(3, 0, "local")
        self.assertEqual(local.sum().item(), 4)
        self.assertFalse(local[0, 2])
        self.assertTrue(e.wiring(3, 0, "all")[0, 2])
        w = np.zeros((6, 6))
        self.assertIsNone(e.weight_metrics(w, 2)["hub_balance_index"])
        w[0, 2:], w[2:, 1] = 1.0, 0.25
        w[3, 4] = 5.0
        metrics = e.weight_metrics(w, 2)
        self.assertEqual(metrics["hub_balance_index"], 0.25)
        self.assertEqual(metrics["spoke_fraction"], 0.5)

    def test_complete_rule_sets_and_double_swap(self):
        for k, count in ((3, 6), (4, 24)):
            labels, order = e.targets(k, "cpu")
            self.assertEqual(len(set(labels)), count)
            self.assertEqual(order[0].tolist(), list(range(k)))
        self.assertEqual(order[labels.index("3254")].tolist(), [1, 0, 3, 2])


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="exp15-smoke-")
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        run = subprocess.run(
            [
                sys.executable,
                "-B",
                e.__file__,
                "--device",
                "cpu",
                "--fast",
                "--out-dir",
                str(cls.out),
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        print(run.stdout.strip().splitlines()[-1], flush=True)
        path = cls.out / "exp15_lif_bptt_results.json"
        cls.result = json.loads(path.read_text())

    def rows(self, filename):
        with (self.out / filename).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_cli_calibration_and_outputs(self):
        self.assertTrue(self.result["fast"])
        self.assertEqual(self.result["device"], "cpu")
        self.assertEqual(len(list(self.out.iterdir())), 5)
        self.assertLess((self.out / "exp15_lif_bptt_results.json").stat().st_size, 3_000_000)
        json.dumps(self.result, allow_nan=False)
        dc = self.result["part_a"]["dc_1s_M64"]
        for key in ("AMPA", "NMDA"):
            self.assertEqual(dc[key]["max_off_hz"], 0.0)
            self.assertGreater(dc[key]["min_bump_hz"], 40.0)
        self.assertAlmostEqual(dc["AMPA"]["mean_final_hz"], dc["NMDA"]["mean_final_hz"], delta=3.0)

    def test_cli_csv_coverage(self):
        a = self.rows("exp15_lif_nmda_vs_ampa.csv")
        self.assertEqual(len(a), 10)
        self.assertEqual({r["synapse"] for r in a}, set(e.TAU))
        self.assertEqual(sum(r["common_vacant_route"] == "False" for r in a), 2)
        dh = self.rows("exp15_lif_dh6_summary.csv")
        self.assertEqual(len(dh), 4)
        self.assertEqual(sum(r["reachable"] == "False" for r in dh), 1)
        b = self.rows("exp15_bptt_hub_emergence.csv")
        self.assertEqual(len(b), 828)
        self.assertEqual(len(self.result["part_b"]["cells"]), 14)
        self.assertEqual({r["graph"] for r in b}, {"local", "all"})
        for row in b:
            self.assertGreaterEqual(float(row["item_accuracy"]), float(row["joint_accuracy"]))
            if row["status"] == "dominant_lesion":
                self.assertEqual(float(row["free" + row["dominant_ring"] + "_mid"]), 0.0)
            if row["n_converged"] == "0":
                self.assertEqual(row["t_converge_ms"], "")

    def test_cli_traces(self):
        path = self.out / "exp15_hero_traces.npz"
        self.assertLess(path.stat().st_size, 2_000_000)
        with np.load(path, allow_pickle=False) as z:
            self.assertEqual(z["lif_hz"].shape, (4, 201, 6, 64))
            lesion = z["lif_status"] == "hub0_lesion"
            self.assertEqual(int(np.count_nonzero(z["lif_hz"][lesion, :, 0])), 0)
            self.assertEqual(set(z["bptt_target"]), {"123", "321", "2345", "3254"})
            for field in ("lif_hz", "bptt_xy", "bptt_amplitude"):
                self.assertEqual(z[field].dtype, np.float16)
                self.assertTrue(np.isfinite(z[field]).all())
            amp = np.linalg.norm(z["bptt_xy"].astype(np.float32), axis=-1)
            np.testing.assert_allclose(amp, z["bptt_amplitude"], atol=0.002)


if __name__ == "__main__":
    unittest.main(verbosity=2)
