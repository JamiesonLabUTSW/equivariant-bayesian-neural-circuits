#!/usr/bin/env python3
"""Exp 18. Learned bistable rings, spiking capacity and cross-fitted PFC energy.

Run alongside Exp 1, 2B, 4, 7, 12 and 15. The default run requires all five
trusted Alleman pickles. --fast reduces simulation sizes for CPU smoke tests.
Only the conductance experiment (B) has an exchange controller.
"""

import argparse
import heapq
import itertools
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import exp7_bistable_vacancy as e7
import exp12_spiking_and_dh_parallel as e12
import exp15_lif_and_bptt_hubs as e15
import numpy as np
import torch

# A. Exp 7 on its invariant 1+cos manifold, in units of the ON amplitude.
# Substituting A=8r gives F(8r)/8 = 6r²/(1+r+4r²). OFF and 1 attract,
# 1/4 repels. Only the *local gain* changes, never the learned edge family.
BARRIER = 0.25
NMDA_FRACTION = 0.25
NMDA_ALPHA = -math.expm1(-e15.STEP_MS / e15.TAU["NMDA"])
TEST_SEED = 28100
ANGLE = 25.0
VARIANTS = ("smooth_baseline", "bistable_nmda_bptt", "bistable_nmda_no_dropout")
RECALL = ("angular_recall", "supported_recall", "strict_recall")


def bistable_gain(h):
    r = h.norm(dim=-1, keepdim=True)
    return h * (6 * r / (1 + r + 4 * r.square()))


def nmda_step(z, slow, coupling=None, alive=None):
    """Shared fast/slow presynaptic drive with a unit-DC 80 ms exponential trace."""
    h = z.lerp(slow, NMDA_FRACTION)
    if coupling is not None:
        h = (coupling @ h.flatten(-2)).reshape_as(z)
    z = bistable_gain(h)
    if alive is not None:
        z = z * alive
    return z, slow.lerp(z, NMDA_ALPHA)


class BistableRings(e15.LearnedRings):
    """No decoded phases, target states, relay operations or scheduled writes."""

    def forward(self, phases, alive=None, trace=False):
        z = self.encode(phases)
        if alive is not None:
            z = z * alive
        slow = z
        states = [z] if trace else None
        for _ in range(e15.PRE):
            z, slow = nmda_step(z, slow, alive=alive)
            if trace:
                states.append(z)
        for w in self.couplings().unbind(2):
            z, slow = nmda_step(z, slow, w, alive)
            if trace:
                states.append(z)
        return torch.stack(states) if trace else z


def amplitude_barrier(r):
    """Attract final items to ON and penalize the wrong side of the separatrix."""
    return 0.5 * (1 - r).square() + 4 * (BARRIER - r).relu().square()


def bistable_objective(model, final, target, silence=e15.SILENCE):
    items = final[:, :, model.free :]
    r = items.norm(dim=-1)
    # A clipped cosine keeps a directional gradient even at a collapsed item.
    cosine = (items * target).sum(-1) / r.clamp_min(BARRIER)
    loss = (1 - cosine + amplitude_barrier(r)).mean((1, 2, 3))
    if model.free:
        loss = loss + silence * final[:, :, : model.free].norm(dim=-1).mean((1, 2, 3))
    return loss + e15.SPARSITY * model.strengths().sum((1, 2))


def train_bistable(model, p_drop, updates, batch):
    """Exp 15 optimizer and paired independent streams. Loss only at readout."""
    device = model.eye.device
    gen = torch.Generator(device=device).manual_seed(e15.TRAIN_SEED + 100)
    drop_gen = torch.Generator(device=device).manual_seed(e15.TRAIN_SEED + 200)
    _, order = e15.targets(model.k, device)
    opt = torch.optim.Adam(model.parameters(), lr=0.055)
    log = []
    for i in range(updates):
        if i == int(updates * 0.75):
            opt.param_groups[0]["lr"] = 0.015
        phases = torch.rand(model.seeds, batch, model.k, device=device, generator=gen) * (
            2 * math.pi
        )
        mask = e15.random_mask(model, batch, p_drop, drop_gen)
        opt.zero_grad(set_to_none=True)
        # Optimizer warmup avoids suppressing spare recruitment at initialization.
        silence = e15.SILENCE * min(1.0, i / (0.625 * updates))
        loss = bistable_objective(model, model(phases, mask), e15.desired(phases, order), silence)
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            model.capacity.clamp_(min=0)
        if i in (0, updates // 2, updates - 1):
            log.append(loss.detach())
    return torch.stack(log, -1).cpu().tolist()


def learned_scores(final, target, free):
    """Per-seed, per-rule joint hits. The exact peak of |z| + z·u is 2|z|."""
    items = final[:, :, free:]
    r = items.norm(dim=-1)
    cross = items[..., 0] * target[..., 1] - items[..., 1] * target[..., 0]
    error = torch.atan2(cross.abs(), (items * target).sum(-1)).rad2deg()
    error = torch.where(r > e15.READ_FLOOR, error, 180.0)
    angular = (error <= ANGLE).all(2)
    supported = angular & (r >= e15.MIN_SIGNAL).all(2)
    peak = 2 * final[:, :, :free].norm(dim=-1)
    vacant = (peak < e7.OFF_THRESH).all(2)
    legacy = error < e15.ANGLE
    return {
        "angular_recall": angular.float().mean(-1),
        "supported_recall": supported.float().mean(-1),
        "strict_recall": (supported & vacant).float().mean(-1),
        "buffers_vacant_rate": vacant.float().mean(-1),
        "mean_item_amplitude": r.mean((2, 3)),
        "exp15_angular": legacy.all(2).float().mean(-1),
        "exp15_supported": (legacy & (r > e15.MIN_SIGNAL)).all(2).float().mean(-1),
    }


@torch.no_grad()
def evaluate_learned(model, info, examples, losses):
    labels, order = e15.targets(model.k, model.eye.device)
    x = e15.test_phases(model, examples, TEST_SEED)
    target = e15.desired(x, order)
    masks, dominant = e15.interventions(model, min(examples, 64))
    weights = [e15.weight_metrics(w, model.free) for w in model.strengths().cpu().numpy()]
    gated = (model.couplings().abs().mean((1, 2)) * model.edges).cpu().numpy()
    for measures, w in zip(weights, gated):
        measures.update(
            {"effective_" + key: value for key, value in e15.weight_metrics(w, model.free).items()}
        )
    rows, evaluation = [], {}
    for status, mask in masks.items():
        trace = model(x, mask, trace=True)
        scores = learned_scores(trace[-1], target, model.free)
        mid = trace[e15.MID, :, :, : model.free].norm(dim=-1).mean((0, 4))
        for h in range(model.free):
            scores[f"hub{h}_mid"] = mid[..., h]
            scores[f"hub{h}_readout"] = trace[-1, :, :, h].norm(dim=-1).mean(-1)
        values = torch.stack(list(scores.values()), -1).cpu().numpy()
        per_seed = []
        for s in range(model.seeds):
            stats = dict(zip(scores, values[s].mean(0).tolist()))
            if model.free == 2:
                a, b = stats["hub0_mid"], stats["hub1_mid"]
                stats["usage_balance"] = min(a, b) / max(a, b) if max(a, b) else None
            per_seed.append(stats)
            for j, label in enumerate(labels):
                rows.append(
                    dict(
                        **info,
                        seed=e15.TRAIN_SEED + s,
                        status=status,
                        target=label,
                        n_trials=examples,
                        dominant_hub=dominant[s],
                        **weights[s],
                        **dict(zip(scores, values[s, j].tolist())),
                        usage_balance=stats.get("usage_balance"),
                    )
                )
        evaluation[status] = {
            "mean": e15.mean_fields(per_seed, list(per_seed[0])),
            "across_seed_sd": {
                key: float(np.std([r[key] for r in per_seed], ddof=1)) if model.seeds > 1 else None
                for key in RECALL
            },
            "by_target": {
                label: dict(zip(scores, values[:, j].mean(0).tolist()))
                for j, label in enumerate(labels)
            },
        }
    cell = dict(
        **info,
        dominant_hub=dominant,
        training_losses=losses,
        wiring=e15.mean_fields(weights, list(weights[0])),
        evaluation=evaluation,
    )
    if model.free == 2 and info["variant"] == VARIANTS[0]:
        # The primary comparisons above all use new test phases. Also replay
        # the reference seed and scoring function without changing selection.
        reference = e15.test_phases(model, examples, e15.TEST_SEED)
        trace = model(reference, masks["dominant_lesion"], trace=True)
        keys, scores, _ = e15.scores(trace, e15.desired(reference, order), model.free)
        cell["exp15_dominant_replay"] = {
            "test_seed": e15.TEST_SEED,
            "angular": float(scores[..., keys.index("joint_accuracy")].mean()),
            "supported": float(scores[..., keys.index("supported_joint_accuracy")].mean()),
        }
    return cell, rows


def learned_contrasts(cells):
    """Positive inversion means cycles are easier. All differences in percentage points."""
    data = {(c["graph"], c["variant"], c["N"]): c["evaluation"] for c in cells}
    contrasts = []
    for graph, variant in itertools.product(("local", "all"), VARIANTS):
        jam, spare, dual = (data[graph, variant, n] for n in (3, 4, 6))
        jammed = jam["intact"]["by_target"]
        intact = spare["intact"]["by_target"]["321"]
        lesioned = spare["dominant_lesion"]["by_target"]["321"]
        survival = dual["dominant_lesion"]["mean"]
        row = {
            "graph": graph,
            "variant": variant,
            "clearance_321": intact["buffers_vacant_rate"],
            "dominant_strict": survival["strict_recall"],
            "reaches_80": survival["strict_recall"] >= 0.80,
            "reaches_95": survival["strict_recall"] >= 0.95,
        }
        for key in RECALL:
            cycles = (jammed["231"][key] + jammed["312"][key]) / 2
            row[key] = {
                "cycles_minus_321_pp": 100 * (cycles - jammed["321"][key]),
                "rescue_321_pp": 100 * (intact[key] - jammed["321"][key]),
                "hub_silencing_drop_321_pp": 100 * (intact[key] - lesioned[key]),
                "both_hub_drop_pp": 100
                * (dual["intact"]["mean"][key] - dual["both_lesion"]["mean"][key]),
                "dominant_vs_smooth_pp": 100
                * (survival[key] - data[graph, VARIANTS[0], 6]["dominant_lesion"]["mean"][key]),
                "dominant_vs_no_dropout_pp": 100
                * (survival[key] - data[graph, VARIANTS[2], 6]["dominant_lesion"]["mean"][key]),
            }
        contrasts.append(row)
    return contrasts


def run_bptt(device, fast=False):
    seeds, updates, batch, examples = (1, 8, 6, 12) if fast else (8, 400, 24, 128)
    cells, rows = [], []
    for (k, free), graph, variant in itertools.product(
        ((3, 0), (3, 1), (4, 2)), ("local", "all"), VARIANTS
    ):
        smooth = variant == VARIANTS[0]
        drop = 0.25 if free and variant != VARIANTS[2] else 0.0
        info = {
            "K": k,
            "N": k + free,
            "graph": graph,
            "variant": variant,
            "p_drop": drop,
            "silence": e15.SILENCE if free and not smooth else 0.0,
        }
        model = (e15.LearnedRings if smooth else BistableRings)(k, free, graph, seeds).to(device)
        if smooth:
            losses = e15.train(model, drop, 0.0, updates, batch)
        else:
            losses = train_bistable(model, drop, updates, batch)
        cell, group = evaluate_learned(model, info, examples, losses)
        cells.append(cell)
        rows.extend(group)
        status = "dominant_lesion" if free else "intact"
        print(
            "A",
            graph,
            k + free,
            variant,
            status,
            "strict",
            round(cell["evaluation"][status]["mean"]["strict_recall"], 4),
            flush=True,
        )
    return {
        "n_seeds": seeds,
        "updates": updates,
        "batch": batch,
        "examples_per_rule": examples,
        "train_seed": e15.TRAIN_SEED,
        "test_seed": TEST_SEED,
        "selection_seed": e15.SELECT_SEED,
        "step_ms": e15.STEP_MS,
        "steps": e15.STEPS,
        "pre": e15.PRE,
        "knots": e15.KNOTS,
        "nmda_ms": e15.TAU["NMDA"],
        "slow_fraction": NMDA_FRACTION,
        "l1": e15.SPARSITY,
        "design": "Exp 15 embeddings and capacities. Local item path plus all spokes or all-to-all. "
        "All S3/S4 rules, identity 123/2345. At most one persistent spare dropout. "
        "No spare implies identical bistable controls. Dominant by intact mid amplitude "
        "on separate calibration trials. Usage balance is min/max of mean mid amplitudes. "
        "Hub balance index uses spoke capacities. Effective weights average absolute "
        "gated coupling across rules and time.",
        "loss": "Smooth uses Exp 15 phase-only plus L1. Bistable uses clipped cosine at r=1/4, "
        "0.5(1-r)^2 + 4 relu(1/4-r)^2 per item, same L1, mean spare amplitude "
        "penalty ramped to 0.1 over first 62.5% of optimizer steps. Final states only.",
        "scoring": "Joint <=25 deg, supported adds all amplitudes >=0.15, strict adds every "
        "spare peak <0.10. Exp15 columns use <20 deg and >0.15 without clearance. "
        "Equal rule and seed weight. Lesions cover every step.",
        "cells": cells,
        "contrasts": learned_contrasts(cells),
    }, rows


# B. Generalize the Exp 12/15 matching planner to K items and nu unlabeled vacancies.
TOPOLOGIES = ("Path_nu0", "Star_nu1", "DoubleHub_nu2")


def graph_edges(k, nu, lesion=False):
    """Logical ring order is [hubs, items]. A hub lesion on the path is a sham."""
    if k not in (3, 4, 5) or nu not in (0, 1, 2):
        raise ValueError("Expected K=3..5 and nu=0..2")
    if not nu:
        return tuple((i, i + 1) for i in range(k - 1))
    return tuple((i, j) for i in range(int(lesion), nu) for j in range(i + 1, k + nu))


def tasks(k):
    """Zero-based source indices, in destination order. Odd reversal fixes the center."""
    ids = tuple(range(k))
    orders = {"adjacent_swap": (1, 0, *ids[2:]), "endpoint_swap": (k - 1, *ids[1:-1], 0)}
    if k >= 4:
        orders["disjoint_double_swap"] = (1, 0, 3, 2, *ids[4:])
    orders.update(reversal=ids[::-1], derangement=(*ids[1:], 0))
    return orders


@lru_cache(None)
def matching_routes(k, nu, lesion):
    """Minimize depth, then exchange count, then lexicographic edge order."""
    edges = graph_edges(k, nu, lesion)
    layers = [
        layer
        for size in range(1, (k + nu) // 2 + 1)
        for layer in itertools.combinations(edges, size)
        if len({v for edge in layer for v in edge}) == 2 * size
    ]
    initial = (-1,) * nu + tuple(range(k))
    queue = [(0, 0, (), initial)]
    routes = {}
    while queue:
        depth, count, plan, state = heapq.heappop(queue)
        if state in routes:
            continue
        routes[state] = plan
        for layer in layers:
            new = list(state)
            for i, j in layer:
                new[i], new[j] = state[j], state[i]
            new = tuple(new)
            if new not in routes:
                heapq.heappush(queue, (depth + 1, count + len(layer), plan + (layer,), new))
    return routes


def capacity_design(k):
    cells = []
    for nu, status in itertools.product(range(3), e12.STATUS):
        lesion = nu > 0 and status == "hub0_lesion"
        routes = matching_routes(k, nu, lesion)
        for task, order in tasks(k).items():
            plan = routes.get((-1,) * nu + order)
            cells.append(
                {
                    "K": k,
                    "nu": nu,
                    "topology": TOPOLOGIES[nu],
                    "status": status,
                    "lesion_applied": lesion,
                    "task": task,
                    "order": order,
                    "target": "".join(str(i + 1) for i in order),
                    "plan": plan,
                }
            )
    return cells


def paired_phases(k, n, device):
    """Exp 1 random rotations, Dirichlet excess gaps and 45 degree separation."""
    rng = np.random.default_rng(e7.PHASE_SEED)
    gap = math.pi / 4
    phases = []
    for _ in range(n):
        gaps = gap + rng.dirichlet(np.ones(k)) * (2 * math.pi - k * gap)
        angles = gaps.cumsum() - gaps[0] + rng.uniform(-math.pi, math.pi)
        angles = np.angle(np.exp(1j * angles))
        rng.shuffle(angles)
        phases.append(angles)
    return torch.tensor(np.array(phases), device=device, dtype=torch.float32)


def physical_vacancy(locked, peaks):
    """Check the actual filtered peak of every buffer, including untuned activity."""
    vacant = (peaks < e15.OFF).all(-1)
    return locked & vacant, vacant


def local_path_peers(phase, amp, cue):
    """Exp 15 A2 positive local gain on a fully occupied path, no reachability oracle."""

    def score(src, dst):
        return torch.where(amp[..., src] < e15.BUMP, 0.75, (phase[..., src] - cue[..., dst]).cos())

    left, right = slice(None, -1), slice(1, None)
    gain = score(left, right) + score(right, left) - score(left, left) - score(right, right)
    best, i = gain.max(-1, keepdim=True)
    ring = torch.arange(phase.shape[-1], device=phase.device)
    return torch.where(
        best > 0, torch.where(ring == i, i + 1, torch.where(ring == i + 1, i, ring)), ring
    )


@torch.inference_mode()
def simulate_lif(phases, m, cells):
    """Pair Poisson noise within seed across tasks, graphs and lesions.

    Use two leading physical positions for batching. Permanently silence all
    padding and remove its edges. Share identical executions (including idle
    controls) but evaluate each requested target against its own cue.
    """
    n, k = phases.shape
    device = phases.device
    runs, index = {}, []
    for cell in cells:
        key = (cell["nu"], cell["lesion_applied"], cell["plan"])
        index.append(runs.setdefault(key, len(runs)))
    # A global planner can solve nonlocal swaps even with NO vacancy. Run
    # a separate local path control to measure cue jamming without the oracle.
    path_orders = list(dict.fromkeys(c["order"] for c in cells if not c["nu"]))
    local = slice(len(runs), None)
    path_index = {order: len(runs) + i for i, order in enumerate(path_orders)}
    size = len(runs) + len(path_orders)
    angles = torch.cat((phases.new_zeros(n, 2), phases), -1).expand(size, -1, -1)
    silent = np.zeros((size, k + 2), dtype=bool)
    silent[local, :2] = True
    layers = e15.TICKS // e15.LAYER
    peers = np.tile(np.arange(k + 2), (layers, size, 1))
    for (nu, lesion, plan), j in runs.items():
        # Logical hub 0 is physical position 1 when there is just one hub.
        pad = 2 - nu
        silent[j, : pad + int(lesion)] = True
        if len(plan or ()) > layers:
            raise ValueError("Plan exceeds the physical deadline")
        for t, layer in enumerate(plan or ()):
            for a, b in layer:
                peers[t, j, [a + pad, b + pad]] = [b + pad, a + pad]
    lesion = torch.tensor(silent, device=device)[:, None, :]
    occupied = torch.arange(k + 2, device=device) >= 2
    rings = e15.LIF(angles, occupied, m, e15.TAU["NMDA"], lesion)
    rings.encode()
    peers = torch.tensor(peers, device=device)[:, :, None].expand(-1, -1, n, -1).clone()
    ids = torch.tensor(index + list(path_index.values()), device=device)
    order = torch.tensor([c["order"] for c in cells] + path_orders, device=device)
    cue = phases[:, order].transpose(0, 1)
    last_miss = torch.full((len(ids), n), -1, dtype=torch.long, device=device)
    for tick in range(e15.TICKS + 1):
        phase, amp = rings.read()
        ok = e15.locked(phase[..., 2:].index_select(0, ids), amp[..., 2:].index_select(0, ids), cue)
        last_miss = torch.where(ok, last_miss, tick)
        if tick == e15.TICKS:
            break
        if tick % e15.LAYER == 0 and tick // e15.LAYER < layers:
            partner = peers[tick // e15.LAYER]
            partner[local, :, 2:] = 2 + local_path_peers(
                phase[local, :, 2:], amp[local, :, 2:], cue[len(cells) :]
            )
            rings.exchange(partner)
        if tick % e15.LAYER == e15.HOLD:
            rings.held = None
        rings.tick()
    peaks = rings.hz[..., :2, :].amax(-1).index_select(0, ids)
    success, vacant = physical_vacancy(ok, peaks)
    times = torch.where(ok, last_miss + 1, -1).cpu().numpy() * e15.DT
    success, vacant = success.cpu().numpy(), vacant.cpu().numpy()
    peaks = peaks.cpu().numpy()
    path_score = {order: success[len(cells) + j] for j, order in enumerate(path_orders)}
    for i, cell in enumerate(cells):
        cell.update(
            strict=success[i].tolist(),
            lock_ms=[float(t) if t >= 0 else None for t in times[i]],
            hub_peaks_hz=peaks[i, :, 2 - cell["nu"] :].tolist(),
            buffers_vacant_rate=float(vacant[i].mean()),
        )
        if not cell["nu"]:
            cell["local_strict"] = path_score[cell["order"]].tolist()


def capacity_rows(cells, m):
    lookup = {(c["nu"], c["status"], c["task"]): c for c in cells}
    rows = []
    for c in cells:
        nu, status, task = c["nu"], c["status"], c["task"]
        ok = np.asarray(c["strict"])
        times = np.array(c["lock_ms"], dtype=float)
        lesion = lookup[nu, "hub0_lesion", task]
        intact = np.array(lookup[nu, "intact", task]["strict"])
        plan = c["plan"]
        row = {
            key: c[key]
            for key in (
                "K",
                "nu",
                "topology",
                "status",
                "lesion_applied",
                "task",
                "target",
                "buffers_vacant_rate",
            )
        }
        row.update(
            M=m,
            n_seeds=len(ok),
            reachable=plan is not None,
            depth=len(plan) if plan is not None else None,
            **e15.recall(ok),
            n_converged=int(np.isfinite(times).sum()),
            lock_ms=e15.median(times[np.isfinite(times)]),
            strict_lock_ms=e15.median(times[ok]),
            hub0_lesion_recall=float(np.mean(lesion["strict"])) if nu else None,
            conditional_survival=float(np.mean(np.array(lesion["strict"])[intact]))
            if nu and intact.any()
            else None,
        )
        if not nu:
            row["local_path_strict_recall"] = float(np.mean(c["local_strict"]))
        if nu == 2:
            star = lookup[1, status, task]
            star_times = np.array(star["lock_ms"], dtype=float)
            paired = ok & np.asarray(star["strict"]) & (times > 0) & (star_times > 0)
            row.update(
                n_paired=int(paired.sum()),
                star_over_double_speedup=e15.median(star_times[paired] / times[paired]),
            )
        rows.append(row)
    return rows


def run_capacity(device, fast=False):
    n = 1 if fast else 24
    sizes = (4,) if fast else (32, 64)
    rows, runs, summary = [], [], []
    for k in (3, 4, 5):
        phases = paired_phases(k, n, device)
        for m in sizes:
            seed = 28000 + 100 * k + m
            torch.manual_seed(seed)
            cells = capacity_design(k)
            simulate_lif(phases, m, cells)
            group = capacity_rows(cells, m)
            rows.extend(group)
            runs.append(
                {
                    "K": k,
                    "M": m,
                    "initial_rad": phases.tolist(),
                    "poisson_seed": seed,
                    "cells": cells,
                }
            )
            for nu, status in itertools.product(range(3), e12.STATUS):
                # Endpoint swap and reversal coincide at K=3. Count them once.
                unique = {r["target"]: r for r in group if r["nu"] == nu and r["status"] == status}
                summary.append(
                    {
                        "K": k,
                        "M": m,
                        "nu": nu,
                        "status": status,
                        "n_targets": len(unique),
                        "strict_recall": float(
                            np.mean([r["strict_recall"] for r in unique.values()])
                        ),
                    }
                )
            print(
                "B",
                k,
                m,
                "intact / lesion strict by topology",
                [round(s["strict_recall"], 3) for s in summary[-6:]],
                flush=True,
            )
    return {
        "n_seeds": n,
        "M": sizes,
        "phase_seed": e7.PHASE_SEED,
        "bins": e15.BINS,
        "dt_ms": e15.DT,
        "refractory_ms": e15.REF,
        "tau_nmda_ms": e15.TAU["NMDA"],
        "deadline_ms": e15.TICKS * e15.DT,
        "hold_ms": e15.HOLD * e15.DT,
        "release_ms": e15.RELEASE * e15.DT,
        "design": "Exp 15 LIF. Same external impulses per K/M/seed. Minimum-depth matchings "
        "on surviving edges, then fewest exchanges. Disconnected targets idle. "
        "Path hub lesion is a sham. Extra local path column uses positive cue gain. "
        "Logical hubs first, targets one-based item IDs, orders zero-based.",
        "scoring": "All items <20 deg and harmonic >10 Hz. Every spare peak <10 Hz at 2 s. "
        "Lock from last joint item miss, checked every tick. Median over converged "
        "trials, strict_lock over strict successes. Speedup is median paired Star/DH "
        "ratio on positive strict locks. Conditional survival among intact successes.",
        "summary": summary,
        "rows": rows,
        "runs": runs,
    }, rows


# C. CPU-only, trial-wise cross-fitting. Outcome and cue labels are excluded
# from the primary endpoint fit so matched label permutations need no refitting.
PERMUTATIONS = 1000
FOLDS = 5


def windows(xs):
    t = np.round(np.asarray(xs, dtype=float).ravel(), 7)
    masks = {
        "pre": t < 0,
        "transform": (t >= 0.05) & (t <= 0.55),
        "late": (t >= 0.65) & (t <= 1.0),
        "fit_late": t >= 0.6,
    }
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("Time grid does not cover all pre, transformation and delay windows")
    return masks


def harmonics(theta):
    return np.column_stack((np.cos(theta), np.sin(theta)))


def fit_slots(x, y, masks):
    """Training trials only. y axes are trial, time, unit. Retain numerical rank.

    The two intercept vectors are steady mean-rate nuisance directions.
    Removing them also prevents a changing baseline from counting as routing.
    """
    fits = [
        np.linalg.lstsq(x, y[:, masks[window]].mean(1), rcond=None)[0]
        for window in ("pre", "fit_late")
    ]
    _, values, vt = np.linalg.svd(np.vstack(fits), full_matrices=False)
    basis = vt[values > values[0] * 1e-10].T
    return fits[0], fits[1], basis


def orthogonal_energy(observed, start, end, basis, xs):
    """Squared residual outside the steady span / total population energy per bin.

    Endpoints are predictions from training folds, never the test trial's
    own bin averages. Estimating endpoints from the same test bins would
    preferentially deflate the steady-state noise floor.
    """
    weight = np.clip(np.asarray(xs) / 0.60, 0, 1)[None, :, None]
    interpolation = start[:, None] + weight * (end - start)[:, None]
    residual = observed - interpolation
    perp = residual - (residual @ basis) @ basis.T
    power = np.sum(observed**2, axis=-1)
    energy = np.divide(
        np.sum(perp**2, axis=-1), power, out=np.zeros_like(power, dtype=float), where=power > 0
    )
    # Suppress only roundoff on exact, noiseless interpolation controls.
    return np.where(energy < 1e-24, 0.0, energy)


def priority_alignment(y, uc, lc, upper, ps, train, test, late):
    """Held-out alignment with late target vs distractor tuning (Exp 2B correct subset)."""
    correct = train[ps[train, 0] > 0.70]
    if len(correct) < 25:
        correct = train[ps[train, 0] > 0.50]
    if len(correct) < 6:
        return None
    target = harmonics(np.where(upper, uc, lc))
    distractor = harmonics(np.where(upper, lc, uc))
    common = np.column_stack((np.ones(len(uc)), upper.astype(float)))
    design = np.column_stack((common, target, distractor))
    reverse = np.column_stack((common, distractor, target))
    steady = y[correct][:, late].mean(1)
    coef = np.linalg.lstsq(design[correct], steady, rcond=None)[0]
    a = np.sum((y[test] - (design[test] @ coef)[:, None]) ** 2, axis=-1)
    b = np.sum((y[test] - (reverse[test] @ coef)[:, None]) ** 2, axis=-1)
    return (b - a) / np.maximum(a + b, 1e-14)


def crossfit(session):
    """Return held-out energy and separate cue-priority diagnostics for valid trials."""
    xs = np.asarray(session["xs"], dtype=float).ravel()
    masks = windows(xs)
    y = np.asarray(session["spks"], dtype=float).transpose(0, 2, 1)
    uc, lc = (np.asarray(session[k], dtype=float).ravel() for k in ("uc", "lc"))
    upper, ps = np.asarray(session["is_u"], dtype=bool).ravel(), np.asarray(session["ps"])
    if (
        y.shape[:2] != (len(uc), len(xs))
        or len(lc) != len(uc)
        or len(upper) != len(uc)
        or len(ps) != len(uc)
        or len(session["rc"]) != len(uc)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid session arrays")
    sep = np.abs(np.angle(np.exp(1j * (uc - lc))))
    # Exact Exp 2B inclusion mask. ps columns 0/1 are target/swap.
    valid = np.flatnonzero((sep >= math.pi / 4) & (ps[:, 0] + ps[:, 1] > 0.40))
    if len(valid) < 2 * FOLDS:
        raise ValueError("Too few valid trials for five folds")
    rng = np.random.default_rng(42 + session["session_id"])
    folds = np.array_split(rng.permutation(valid), FOLDS)
    design = np.column_stack((np.ones(len(uc)), harmonics(uc), harmonics(lc)))
    energy = np.empty(y.shape[:2])
    priority = np.full_like(energy, np.nan)
    fold_id = np.empty(len(y), dtype=int)
    ranks = []
    for i, test in enumerate(folds):
        train = np.concatenate(folds[:i] + folds[i + 1 :])
        pre, late, q = fit_slots(design[train], y[train], masks)
        ranks.append(q.shape[1])
        fold_id[test] = i
        energy[test] = orthogonal_energy(y[test], design[test] @ pre, design[test] @ late, q, xs)
        score = priority_alignment(y, uc, lc, upper, ps, train, test, masks["fit_late"])
        if score is not None:
            priority[test] = score
    # Previous recorded trial, before filtering. The first trial has no predecessor.
    switch = np.r_[False, upper[1:] != upper[:-1]]
    return {
        "energy": energy[valid],
        "priority": priority[valid],
        "index": valid,
        "ranks": ranks,
        "fold": fold_id[valid],
        "sep": sep[valid],
        "upper": upper[valid],
        "switch": switch[valid],
        "swap": ps[valid, 1] > 0.5,
        "stay": ps[valid, 0] > 0.5,
        "rate": y[valid][:, masks["transform"]].mean((1, 2)),
    }


def matched_pairs(a, b, strata, sep, rate):
    """Closest pairs without replacement and with explicit overlap calipers."""
    if np.any(a & b):
        raise ValueError("Overlapping trial groups")
    left, right = np.flatnonzero(a), np.flatnonzero(b)
    same = strata[left, None] == strata[None, right]
    distance = np.abs(sep[left, None] - sep[None, right]) / (math.pi / 8)
    firing = np.abs(rate[left, None] - rate[None, right]) / max(0.5 * rate.std(), 1e-12)
    i, j = np.where(same & (distance <= 1) & (firing <= 1))
    order = np.argsort(distance[i, j] ** 2 + firing[i, j] ** 2, kind="stable")
    used, pairs = set(), []
    for p in order:
        u, v = left[i[p]], right[j[p]]
        if u not in used and v not in used:
            pairs.append((u, v))
            used.update((u, v))
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T


def permutation_p(observed, null):
    return float((1 + np.sum(np.abs(null) >= abs(observed) - 1e-14)) / (1 + len(null)))


def paired_test(difference, rng, permutations):
    """Within-pair label swaps, two-sided with finite Monte Carlo correction."""
    if not len(difference):
        return None, None, None
    observed = float(np.mean(difference))
    signs = 2 * rng.integers(2, size=(permutations, len(difference)), dtype=np.int8) - 1
    null = (signs * difference).mean(1)
    return observed, permutation_p(observed, null), null


def time_shift_null(energy, masks, rng, permutations):
    """Independently circularly shift each held-out trial relative to cue onset."""
    diff = masks["transform"] / masks["transform"].sum()
    for key in ("pre", "late"):
        diff -= 0.5 * masks[key] / masks[key].sum()
    possible = energy @ np.stack([np.roll(diff, j) for j in range(len(diff))]).T
    shifts = rng.integers(len(diff), size=(permutations, len(energy)))
    null = possible[np.arange(len(energy)), shifts].mean(1)
    return permutation_p(float(possible[:, 0].mean()), null)


def analyze_session(session, permutations=PERMUTATIONS):
    cv = crossfit(session)
    sid, xs = session["session_id"], np.asarray(session["xs"]).ravel()
    masks = windows(xs)
    rng = np.random.default_rng(18000 + sid)
    energy, priority = cv["energy"], cv["priority"]
    upper, swap, stay = cv["upper"], cv["swap"], cv["stay"]
    rate, sep, fold = cv["rate"], cv["sep"], cv["fold"]
    row = {
        "session": sid,
        "n_trials": len(session["spks"]),
        "n_units": session["spks"].shape[1],
        "n_valid": len(energy),
        "n_swap": int(swap.sum()),
        "n_stay": int(stay.sum()),
        "n_upper": int(upper.sum()),
        "n_lower": int((~upper).sum()),
    }
    curves = {"energy": energy.mean(0).tolist()}
    nulls = {}
    priority_ok = np.isfinite(priority).all(1)
    row["n_priority"] = int(priority_ok.sum())
    if priority_ok.any():
        curves["priority"] = priority[priority_ok].mean(0).tolist()

    def compare(key, values):
        row[key], row[key + "_p"], nulls[key] = paired_test(values, rng, permutations)

    means = {}
    for window in ("pre", "transform", "late"):
        means[window] = energy[:, masks[window]].mean(1)
        row["energy_" + window] = float(means[window].mean())
        row["priority_" + window] = (
            float(priority[priority_ok][:, masks[window]].mean()) if priority_ok.any() else None
        )
    for left, right in (("transform", "pre"), ("transform", "late"), ("late", "pre")):
        compare(left + "_minus_" + right, means[left] - means[right])
    surge = means["transform"] - 0.5 * (means["late"] + means["pre"])
    compare("surge", surge)
    row["surge_time_shift_p"] = time_shift_null(energy, masks, rng, permutations)
    for key in ("transform", "late"):
        p = priority[priority_ok]
        compare(
            "priority_" + key + "_minus_pre", p[:, masks[key]].mean(1) - p[:, masks["pre"]].mean(1)
        )

    has_previous = cv["index"] > 0
    behavior = swap.astype(int) + 2 * stay.astype(int)
    groups = {
        "swap_vs_stay": (swap, stay, 2 * fold + upper),
        "lower_vs_upper": (~upper, upper, 4 * fold + behavior),
        "switch_vs_repeat": (
            has_previous & cv["switch"],
            has_previous & ~cv["switch"],
            8 * fold + 4 * upper + behavior,
        ),
    }
    for label, (a, b, strata) in groups.items():
        i, j = matched_pairs(a, b, strata, sep, rate)
        row[label + "_n_pairs"] = len(i)
        for key, values in (("rate", rate), ("separation_rad", sep)):
            row[label + "_mean_abs_gap_" + key] = (
                float(np.abs(values[i] - values[j]).mean()) if len(i) else None
            )
        if len(i):
            for group, ids in zip(label.split("_vs_"), (i, j)):
                curves[group] = energy[ids].mean(0).tolist()
                row[group + "_transform"] = float(means["transform"][ids].mean())
        compare(label + "_transform", means["transform"][i] - means["transform"][j])
        compare(label + "_surge", surge[i] - surge[j])
    return {
        "summary": row,
        "time_s": xs.tolist(),
        "curves": curves,
        "fold_ranks": cv["ranks"],
    }, nulls


def aggregate_sessions(reports, nulls):
    """Equal session weight. Enumerate all 2^n sign assignments, including ties."""
    rows = [s["summary"] for s in reports]
    result = {}
    for key in nulls[0]:
        valid = [i for i, r in enumerate(rows) if r[key] is not None]
        if not valid:
            result[key] = {"n_sessions": 0, "mean": None, "exact_p": None, "permutation_p": None}
            continue
        effects = np.array([rows[i][key] for i in valid])
        signs = np.array(list(itertools.product((-1, 1), repeat=len(valid))))
        exact = (signs * effects).mean(1)
        shuffled = np.mean([nulls[i][key] for i in valid], axis=0)
        mean = float(effects.mean())
        result[key] = {
            "n_sessions": len(valid),
            "mean": mean,
            "n_positive": int((effects > 0).sum()),
            "exact_p": float(np.mean(np.abs(exact) >= abs(mean) - 1e-14)),
            "permutation_p": permutation_p(mean, shuffled),
        }
    return result


def run_pfc(data_dir, permutations=PERMUTATIONS):
    # Reuse the original PandasArrayExtractor, including its nested cue state.
    from exp2b_alleman_calibration import load_real_sessions

    reports, nulls = [], []
    for session in load_real_sessions(data_dir):
        xs = session["xs"].ravel()
        expected = np.arange(-5, 22) * 0.05
        if xs.shape != expected.shape or not np.allclose(xs, expected, atol=1e-6):
            raise ValueError("Expected 27 Alleman bins from -0.25 to 1.05 s")
        session["xs"] = np.round(xs, 7)
        report, null = analyze_session(session, permutations)
        reports.append(report)
        nulls.append(null)
    rows = [r["summary"] for r in reports]
    return {
        "n_sessions": len(rows),
        "n_trials": sum(r["n_trials"] for r in rows),
        "n_units": sum(r["n_units"] for r in rows),
        "n_valid": sum(r["n_valid"] for r in rows),
        "permutations": permutations,
        "sessions": reports,
        "paired": aggregate_sessions(reports, nulls),
        "design": "Five folds seeded 42 + session. Exp 2B separation >=pi/4 and target+swap >0.40. "
        "Train-only intercept and upper/lower cos,sin fits on all valid training trials "
        "at t<0 and t>=0.60 s. Linear prediction from 0 to 0.60 s. "
        "Squared orthogonal residual / total bin energy, removing both steady means. "
        "Separate priority score fits late cued vs uncued color on training targets "
        "with p>0.70 (>0.50 if fewer than 25). Positive favors the cued assignment.",
        "contrasts": "Transform 0.05-0.55 vs pre <0 and late 0.65-1.00 s. Surge subtracts "
        "the mean of pre and late. Swap vs stay p>0.5, matched on cue and fold. "
        "Cue comparisons match behavior and fold. Switch vs previous recorded "
        "trial also matches current cue. All pairs without replacement within "
        "pi/8 separation difference and half SD of transform firing rate.",
        "inference": "Two-sided matched label swaps (seed 18000 + session) and independently "
        "time-shifted trials for surge. Paired summary gives equal session weight, "
        "exact sign-flip p and trial permutation p separately. Unadjusted. "
        "No matches means null. Orthogonal activity need not imply routing.",
    }, rows


CSV_NAMES = {
    "A": "exp18_bistable_bptt_summary.csv",
    "B": "exp18_lif_capacity_scaling.csv",
    "C": "exp18_alleman_pfc_transient_subspace.csv",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--alleman-dir", type=Path, default=Path("data"))
    parser.add_argument("--parts", nargs="+", choices=tuple(CSV_NAMES), default=list(CSV_NAMES))
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Smoke test only. One seed, eight training updates, M=4, 32 shuffles.",
    )
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(1)
    if "C" in args.parts:
        missing = [
            f"alleman_postcue_{i}.pkl"
            for i in range(5)
            if not (args.alleman_dir / f"alleman_postcue_{i}.pkl").is_file()
        ]
        if missing:
            parser.error("Missing --alleman-dir files: " + ", ".join(missing))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    result = {
        "experiment": 18,
        "fast": args.fast,
        "device": device,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "seconds": {},
    }
    # Validate real sessions before starting the longer GPU work.
    for part in ("C", "A", "B"):
        if part not in args.parts:
            continue
        t = time.monotonic()
        if part == "C":
            data, rows = run_pfc(args.alleman_dir, 32 if args.fast else PERMUTATIONS)
            for row in rows:
                print(
                    "C",
                    row["session"],
                    "surge",
                    row["surge"],
                    "swap - stay",
                    row["swap_vs_stay_transform"],
                    flush=True,
                )
            print("C paired", json.dumps(data["paired"], allow_nan=False), flush=True)
        elif part == "A":
            data, rows = run_bptt(device, args.fast)
        else:
            data, rows = run_capacity(device, args.fast)
        result["part_" + part.lower()] = data
        e12.write_csv(out / CSV_NAMES[part], rows)
        result["seconds"][part] = round(time.monotonic() - t, 3)
    result["elapsed_s"] = round(time.monotonic() - start, 3)
    (out / "exp18_bistable_pfc_results.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print("Exp 18 finished", result["seconds"], "total", result["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
