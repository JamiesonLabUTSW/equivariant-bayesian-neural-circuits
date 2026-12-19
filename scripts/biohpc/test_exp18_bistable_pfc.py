#!/usr/bin/env python3
"""CPU controls for all three arms of Exp 18, including the real CLI and loader."""

import csv
import itertools
import json
import math
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import exp18_bistable_bptt_capacity_and_pfc as e
import numpy as np
import torch


def setUpModule():
    torch.set_num_threads(1)


class LearnedTests(unittest.TestCase):
    def test_exact_exp7_reduction_and_stability(self):
        r = torch.tensor([0.0, 0.20, 0.25, 0.30, 1.0, 1.8], dtype=torch.double)
        grid = torch.arange(e.e7.N, dtype=r.dtype) * (2 * math.pi / e.e7.N)
        u = 8 * r[:, None] * (1 + grid.cos())
        drive = e.e7.recurrence(e.e7.pv_rate(u), grid.cos(), grid.sin())
        z = torch.stack((r, torch.zeros_like(r)), -1)
        torch.testing.assert_close(e.bistable_gain(z)[:, 0], drive.mean(1) / 8)
        slow = z
        for _ in range(150):
            z, slow = e.nmda_step(z, slow)
        torch.testing.assert_close(
            z[:, 0], r.new_tensor([0.0, 0.0, 0.25, 1.0, 1.0, 1.0]), atol=1e-7, rtol=1e-7
        )
        self.assertEqual(z[:, 1].count_nonzero().item(), 0)

    def test_nmda_memory_survives_one_step_and_decays(self):
        z, slow = torch.zeros(2, 2), torch.eye(2)
        first, trace = e.nmda_step(z, slow)
        self.assertGreater(first.norm().item(), 0)
        self.assertAlmostEqual(e.NMDA_ALPHA, 1 - math.exp(-20 / 80))
        torch.testing.assert_close(trace, slow + e.NMDA_ALPHA * (first - slow))

    def test_identical_learned_family_no_relay_and_no_precue_information(self):
        for graph in ("local", "all"):
            base = e.e15.LearnedRings(3, 1, graph, 2)
            m = e.BistableRings(3, 1, graph, 2)
            self.assertEqual(set(dict(m.named_parameters())), {"capacity", "embedding"})
            torch.testing.assert_close(m.couplings(), base.couplings())
            x = e.e15.test_phases(m, 7, 66)
            with (
                patch.object(e.e15.LIF, "exchange", side_effect=AssertionError),
                patch.object(e, "matching_routes", side_effect=AssertionError),
                patch.object(e.e15, "desired", side_effect=AssertionError),
            ):
                out = m(x, trace=True)
            pre = out[: e.e15.PRE + 1]
            torch.testing.assert_close(pre, pre[:, :, :1].expand_as(pre))
            self.assertEqual(pre[:, :, :, 0].count_nonzero().item(), 0)
            with torch.no_grad():
                m.capacity.zero_()
                z = m(x, trace=True)
            self.assertEqual(z[:, :, :, 0].count_nonzero().item(), 0)
            # With no edges, no component orthogonal to its original phase can appear.
            initial = z[0]
            torch.testing.assert_close(z[..., 0] * initial[..., 1], z[..., 1] * initial[..., 0])

    def test_rotation_equivariance_and_persistent_single_drop(self):
        m = e.BistableRings(4, 2, "local", 2).double()
        x = e.e15.test_phases(m, 101, 431).double()
        mask = e.e15.random_mask(m, 101, 0.25, torch.Generator().manual_seed(975))
        self.assertTrue((mask[:, :, 2:] == 1).all())
        self.assertTrue((mask.sum(2) >= 5).all())
        for h in range(2):
            self.assertAlmostEqual(float((1 - mask[:, :, h]).mean()), 0.125, delta=0.02)
        a = 0.389
        rot = x.new_tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        z = m(x, mask, trace=True)
        torch.testing.assert_close(z * mask, z)
        torch.testing.assert_close(m(x + a, mask, trace=True), z @ rot.T, rtol=1e-10, atol=1e-10)

    def test_barrier_descent_and_early_gate_gradient(self):
        r = torch.tensor([0.04, 0.6, 1.0, 1.2], requires_grad=True)
        e.amplitude_barrier(r).sum().backward()
        self.assertLess(r.grad[0], r.grad[1])
        self.assertLess(r.grad[1], 0)
        self.assertEqual(r.grad[2], 0)
        self.assertGreater(r.grad[3], 0)
        m = e.BistableRings(3, 1, "local", 2)
        x = e.e15.test_phases(m, 9, 70)
        target = e.e15.desired(x, e.e15.targets(3, "cpu")[1])
        loss = e.bistable_objective(m, m(x), target)[0]
        loss.backward()
        self.assertGreater(m.embedding.grad[0, :, 0].norm(), 1e-6)
        self.assertEqual(m.capacity.grad[0, 1, 3], 0)
        with torch.no_grad():
            for p in m.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad[0].norm(), 0)
                self.assertEqual(p.grad[1].norm(), 0)
                p.sub_(p.grad, alpha=0.001)
            self.assertLess(e.bistable_objective(m, m(x), target)[0], loss)

    def test_scores_distinguish_weak_items_and_residual_hubs(self):
        goal = e.e15.unit(torch.zeros(1, 1, 3, 5, dtype=torch.double))
        z = torch.cat((torch.zeros_like(goal[:, :, :2]), goal.clone()), 2)
        z[:, :, 2, 0] *= 0.15
        z[:, :, 3, 1] *= 0.149
        z[:, :, 1, 2, 0] = 0.05  # peak exactly 0.10 must fail
        z[:, :, 4, 3] = e.e15.unit(torch.tensor(math.radians(24.0), dtype=goal.dtype))
        z[:, :, 2, 4] = 0
        stats = e.learned_scores(z, goal, 2)
        for key, expected in (
            ("angular_recall", 0.8),
            ("supported_recall", 0.6),
            ("strict_recall", 0.4),
            ("exp15_angular", 0.6),
            ("exp15_supported", 0.2),
            ("buffers_vacant_rate", 0.8),
        ):
            self.assertAlmostEqual(stats[key].item(), expected)
        self.assertEqual(e.learned_scores(goal, goal, 0)["strict_recall"], 1.0)

    def test_reference_columns_match_exp15_on_same_phases(self):
        model = e.e15.LearnedRings(4, 2, "local", 2)
        x = e.e15.test_phases(model, 19, e.e15.TEST_SEED)
        target = e.e15.desired(x, e.e15.targets(4, "cpu")[1])
        with torch.no_grad():
            masks, _ = e.e15.interventions(model, 13)
            trace = model(x, masks["dominant_lesion"], trace=True)
            keys, old, _ = e.e15.scores(trace, target, 2)
            new = e.learned_scores(trace[-1], target, 2)
        for key, original in (
            ("exp15_angular", "joint_accuracy"),
            ("exp15_supported", "supported_joint_accuracy"),
        ):
            np.testing.assert_array_equal(new[key].numpy(), old[..., keys.index(original)])


class CapacityTests(unittest.TestCase):
    def test_graph_sizes_and_hub_lesions(self):
        for k in (3, 4, 5):
            self.assertEqual(e.graph_edges(k, 0), tuple(zip(range(k - 1), range(1, k))))
            self.assertEqual(e.graph_edges(k, 0, True), e.graph_edges(k, 0))
            self.assertEqual(len(e.graph_edges(k, 1)), k)
            self.assertFalse(e.graph_edges(k, 1, True))
            self.assertEqual(len(e.graph_edges(k, 2)), 2 * k + 1)
            self.assertEqual(e.graph_edges(k, 2, True), tuple((1, j) for j in range(2, k + 2)))
        self.assertEqual(e.graph_edges(4, 2), e.e12.GRAPHS_B["DH6"])
        with self.assertRaises(ValueError):
            e.graph_edges(3, 3)

    def test_disjoint_plans_reach_every_target_on_surviving_edges(self):
        for k in (3, 4, 5):
            tasks = e.tasks(k)
            self.assertEqual("disjoint_double_swap" in tasks, k >= 4)
            self.assertTrue(all(i != j for i, j in enumerate(tasks["derangement"])))
            cells = e.capacity_design(k)
            self.assertEqual(len(cells), len(tasks) * 6)
            for c in cells:
                nu, plan = c["nu"], c["plan"]
                edges = e.graph_edges(k, nu, c["lesion_applied"])
                self.assertEqual(plan is None, nu == 1 and c["lesion_applied"])
                if plan is None:
                    continue
                self.assertLessEqual(len(plan) * e.e15.LAYER, e.e15.TICKS)
                state = [-1] * nu + list(range(k))
                for layer in plan:
                    self.assertEqual(len(set(itertools.chain(*layer))), 2 * len(layer))
                    for i, j in layer:
                        self.assertIn((i, j), edges)
                        state[i], state[j] = state[j], state[i]
                self.assertEqual(state, [-1] * nu + list(c["order"]))
                if c["task"] == "disjoint_double_swap" and nu:
                    self.assertEqual(len(plan), 3 if nu == 2 and not c["lesion_applied"] else 6)

    def test_phase_pairing_and_minimum_gap(self):
        for k in (3, 4, 5):
            p = e.paired_phases(k, 24, "cpu")
            a = np.sort(p.numpy(), axis=1)
            gaps = np.diff(np.column_stack((a, a[:, 0] + 2 * math.pi)), axis=1)
            self.assertGreaterEqual(gaps.min(), math.pi / 4 - 1e-6)
        torch.testing.assert_close(
            e.paired_phases(4, 24, "cpu"), e.e7.make_paired_initial_phases(24, "cpu")
        )

    def test_local_path_can_jam_without_blocking_adjacent_swaps(self):
        phase = torch.tensor([[0.0, math.pi / 2, math.pi]]).expand(2, -1)
        cue = torch.stack((phase[0, [1, 0, 2]], phase[1, [2, 1, 0]]))
        peers = e.local_path_peers(phase, torch.full_like(phase, 60.0), cue)
        self.assertEqual(peers[0].tolist(), [1, 0, 2])
        self.assertEqual(peers[1].tolist(), [0, 1, 2])

    def test_strict_peak_and_item_failures(self):
        phase = torch.zeros(5, 3)
        amplitude = torch.full_like(phase, 20.0)
        amplitude[1, 2] = 10.0
        phase[2, 1] = math.radians(21)
        ok = e.e15.locked(phase, amplitude, torch.zeros_like(phase))
        peaks = torch.tensor([[0.0, 9.99], [0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [0.0, 10.1]])
        strict, vacant = e.physical_vacancy(ok, peaks)
        self.assertEqual(strict.tolist(), [True, False, False, False, False])
        self.assertEqual(vacant.tolist(), [True, True, True, False, False])
        torch.testing.assert_close(e.physical_vacancy(ok, peaks[:, :0])[0], ok)

    def test_speedup_uses_paired_positive_strict_locks(self):
        cells = [c for c in e.capacity_design(4) if c["task"] == "disjoint_double_swap"]
        for c in cells:
            star = c["nu"] == 1
            c.update(
                strict=[True, True, not star, False, True],
                buffers_vacant_rate=1.0,
                lock_ms=[600.0, 500.0, 100.0, None, 0.0]
                if star
                else [300.0, 200.0, 400.0, None, 100.0],
                local_strict=[False] * 5,
            )
        row = next(r for r in e.capacity_rows(cells, 64) if r["nu"] == 2)
        self.assertEqual(row["n_paired"], 2)
        self.assertEqual(row["star_over_double_speedup"], 2.25)
        self.assertEqual(row["n_converged"], 4)
        self.assertEqual(row["conditional_survival"], 1.0)


def synthetic_session(sid=0, n=180, mode="buffer"):
    """Balanced-rate tuning with exactly orthogonal early, late and transient axes."""
    rng = np.random.default_rng(1010 + sid)
    xs = np.arange(-5, 22) * 0.05
    upper = rng.random(n) < 0.5
    uc = rng.uniform(-math.pi, math.pi, n)
    lc = uc + rng.uniform(0.9, 3.0, n)
    swap = np.arange(n) % 4 == 0
    ps = np.column_stack((np.where(swap, 0.05, 0.90), np.where(swap, 0.90, 0.05), np.full(n, 0.05)))
    basis = np.eye(18)[::2] - np.eye(18)[1::2]
    x = np.column_stack((e.harmonics(uc), e.harmonics(lc)))
    pre = 4 + x @ basis[:4]
    late = 4 + x[:, [2, 3, 0, 1]] @ basis[4:8]
    if mode == "stay":
        late = pre.copy()
    if mode == "priority":
        cued = np.where(upper, uc, lc)
        late = 4 + 2 * e.harmonics(cued) @ basis[4:6]
    t = np.clip(xs / 0.6, 0, 1)
    y = pre[:, None] + (late - pre)[:, None] * t[None, :, None]
    if mode == "buffer":
        y += 2 * swap[:, None, None] * e.windows(xs)["transform"][None, :, None] * basis[8]
    if mode == "in_span":
        y += 2 * swap[:, None, None] * e.windows(xs)["transform"][None, :, None] * basis[2]
    target, other = np.where(upper, uc, lc), np.where(upper, lc, uc)
    return {
        "session_id": sid,
        "spks": y.transpose(0, 2, 1),
        "xs": xs,
        "uc": uc,
        "lc": lc,
        "rc": np.where(swap, other, target),
        "is_u": upper,
        "ps": ps,
    }


def stage_sessions(folder):
    """Small pickle fixtures reproducing the nested cue manager read by Exp 2B."""
    for sid in range(5):
        s = synthetic_session(sid, n=90)
        manager = SimpleNamespace(state=(None, [s.pop("is_u")]))
        s["cues"] = SimpleNamespace(state={"_mgr": manager})
        s["other"] = {"xs": s.pop("xs")}
        with (folder / f"alleman_postcue_{sid}.pkl").open("wb") as f:
            pickle.dump(s, f)


class PFCTests(unittest.TestCase):
    def test_exact_windows_and_validity_mask(self):
        s = synthetic_session()
        m = e.windows(s["xs"])
        self.assertEqual([a.sum() for a in m.values()], [5, 11, 8, 10])
        s["lc"][0] = s["uc"][0] + 2 * math.pi - 0.1
        s["ps"][1] = [0.2, 0.2, 0.6]
        s["ps"][2] = [0.5, 0.5, 0]
        cv = e.crossfit(s)
        np.testing.assert_array_equal(cv["index"], np.arange(2, len(s["uc"])))
        self.assertFalse(cv["stay"][0] or cv["swap"][0])
        self.assertEqual(len(set(cv["fold"])), 5)

    def test_pure_interpolation_stay_and_in_span_swaps_are_exactly_zero(self):
        for mode in ("interpolate", "stay", "in_span"):
            s = synthetic_session(mode=mode)
            cv = e.crossfit(s)
            self.assertEqual(np.count_nonzero(cv["energy"]), 0, mode)
            self.assertTrue(all(rank == (5 if mode == "stay" else 9) for rank in cv["ranks"]))
            report, _ = e.analyze_session(s, permutations=50)
            self.assertEqual(report["summary"]["surge"], 0.0)
            self.assertEqual(report["summary"]["swap_vs_stay_transform_p"], 1.0)

    def test_true_transient_is_positive_clears_and_separates_behavior(self):
        s = synthetic_session()
        cv = e.crossfit(s)
        window = e.windows(s["xs"])["transform"]
        self.assertTrue((cv["energy"][cv["swap"]][:, window] > 0).all())
        self.assertEqual(np.count_nonzero(cv["energy"][cv["stay"]]), 0)
        self.assertEqual(np.count_nonzero(cv["energy"][:, ~window]), 0)
        report, nulls = e.analyze_session(s)
        r = report["summary"]
        self.assertGreater(r["swap_vs_stay_transform"], 0)
        self.assertGreater(r["swap_vs_stay_n_pairs"], 15)
        self.assertAlmostEqual(r["swap_vs_stay_mean_abs_gap_rate"], 0.0)
        self.assertEqual(r["energy_late"], 0)
        self.assertGreater(r["transform_minus_pre"], 0)
        self.assertLess(r["swap_vs_stay_transform_p"], 0.01)
        self.assertLess(r["surge_time_shift_p"], 0.01)
        self.assertEqual(len(nulls["swap_vs_stay_transform"]), 1000)
        second, _ = e.analyze_session(s)
        self.assertEqual(report, second)

    def test_priority_tracks_cued_color(self):
        report, _ = e.analyze_session(synthetic_session(mode="priority"), 99)
        self.assertGreater(report["summary"]["priority_late_minus_pre"], 0.5)

    def test_cue_and_switch_contrasts_use_recorded_trial_order(self):
        for label in ("lower_vs_upper", "switch_vs_repeat"):
            s = synthetic_session(mode="interpolate")
            upper = s["is_u"]
            switch = np.r_[False, upper[1:] != upper[:-1]]
            # Filtering out a preceding trial must not redefine a switch.
            s["ps"][3::9] = [0.1, 0.1, 0.8]
            active = ~upper if label == "lower_vs_upper" else switch
            pulse = active[:, None] * e.windows(s["xs"])["transform"]
            s["spks"][:, -2] += pulse
            s["spks"][:, -1] -= pulse
            cv = e.crossfit(s)
            np.testing.assert_array_equal(cv["switch"], switch[cv["index"]])
            report, _ = e.analyze_session(s, 99)
            self.assertGreater(report["summary"][label + "_surge"], 0)
            self.assertGreater(report["summary"][label + "_n_pairs"], 10)

    def test_held_out_endpoints_cannot_change_fit_or_other_test_residuals(self):
        s = synthetic_session()
        original = e.crossfit(s)
        same_fold = original["fold"] == original["fold"][0]
        same_fold[0] = False
        s["spks"][0, 17, :] += np.where(s["xs"] < 0, 100.0, 0.0)
        changed = e.crossfit(s)
        np.testing.assert_array_equal(original["energy"][same_fold], changed["energy"][same_fold])
        np.testing.assert_array_equal(original["energy"][0, 5:], changed["energy"][0, 5:])
        self.assertGreater(changed["energy"][0, 0], 0.1)
        # Primary energy conditioning is blind to both outcome and cue labels.
        s["ps"][:, [0, 1]] = s["ps"][:, [1, 0]]
        s["is_u"] = ~s["is_u"]
        np.testing.assert_array_equal(changed["energy"], e.crossfit(s)["energy"])

    def test_matching_enforces_strata_calipers_and_unique_controls(self):
        a = np.arange(8) < 4
        strata = np.array([0, 0, 1, 2, 0, 1, 2, 3])
        sep = np.array([1.0, 1.1, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0])
        rates = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0])
        i, j = e.matched_pairs(a, ~a, strata, sep, rates)
        self.assertEqual(i.tolist(), [0])
        self.assertEqual(j.tolist(), [4])
        s = synthetic_session()
        s["ps"][:] = [0.9, 0.05, 0.05]
        report, nulls = e.analyze_session(s, 17)
        self.assertIsNone(report["summary"]["swap_vs_stay_transform"])
        self.assertIsNone(nulls["swap_vs_stay_transform"])
        json.dumps(report, allow_nan=False)

    def test_five_sessions_and_exact_two_sided_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            stage_sessions(Path(folder))
            result, rows = e.run_pfc(folder)
        self.assertEqual(len(rows), 5)
        self.assertEqual(result["n_trials"], 450)
        self.assertEqual(result["n_units"], 90)
        paired = result["paired"]["swap_vs_stay_surge"]
        self.assertEqual(paired["n_sessions"], 5)
        self.assertEqual(paired["exact_p"], 2 / 32)
        self.assertAlmostEqual(paired["mean"], np.mean([r["swap_vs_stay_surge"] for r in rows]))
        self.assertLess(paired["permutation_p"], 0.01)
        json.dumps(result, allow_nan=False)


class CLITests(unittest.TestCase):
    def test_smoke_all_parts_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            stage_sessions(data)
            out = data / "results"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    e.__file__,
                    "--device",
                    "cpu",
                    "--fast",
                    "--alleman-dir",
                    str(data),
                    "--out-dir",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            main = "exp18_bistable_pfc_results.json"
            self.assertEqual({f.name for f in out.iterdir()}, {main, *e.CSV_NAMES.values()})
            result = json.loads((out / main).read_text())
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["fast"])
            self.assertEqual(result["device"], "cpu")
            self.assertEqual(set(result["seconds"]), set("ABC"))
            self.assertEqual(len(result["part_a"]["cells"]), 18)
            self.assertEqual(len(result["part_a"]["contrasts"]), 6)
            self.assertEqual(len(result["part_c"]["sessions"]), 5)
            tables = {}
            for key, filename in e.CSV_NAMES.items():
                with (out / filename).open(newline="") as f:
                    tables[key] = list(csv.DictReader(f))
            self.assertEqual(len(tables["A"]), 6 * (6 + 12 + 24 * 4))
            self.assertEqual(len(tables["B"]), 6 * (4 + 5 + 5))
            self.assertEqual(len(tables["C"]), 5)
            for row in tables["A"]:
                self.assertLessEqual(float(row["strict_recall"]), float(row["supported_recall"]))
                self.assertLessEqual(float(row["supported_recall"]), float(row["angular_recall"]))
                if row["status"] == "dominant_lesion":
                    self.assertEqual(float(row["hub" + row["dominant_hub"] + "_mid"]), 0)
            for row in tables["B"]:
                if row["topology"] == "Star_nu1" and row["status"] == "hub0_lesion":
                    self.assertEqual(row["strict_recall"], "0.0")
                    self.assertEqual(row["reachable"], "False")
            for run in result["part_b"]["runs"]:
                for cell in run["cells"]:
                    self.assertEqual(len(cell["hub_peaks_hz"][0]), cell["nu"])
                    if cell["lesion_applied"]:
                        self.assertEqual(cell["hub_peaks_hz"][0][0], 0.0)

    def test_no_silent_fallback_to_synthetic_data(self):
        with tempfile.TemporaryDirectory() as folder:
            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    e.__file__,
                    "--device",
                    "cpu",
                    "--parts",
                    "C",
                    "--alleman-dir",
                    folder,
                    "--out-dir",
                    folder,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("alleman_postcue_4.pkl", run.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
