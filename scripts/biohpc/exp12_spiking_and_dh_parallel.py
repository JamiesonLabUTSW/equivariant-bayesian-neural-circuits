#!/usr/bin/env python3
"""Wave 4, Exp 12. Finite spiking populations and six-ring parallel relays.

Run beside Experiments 1, 4 and 7:
  python3 exp12_spiking_and_dh_parallel.py --device cuda --out-dir results/exp12
  python3 exp12_spiking_and_dh_parallel.py --smoke --out-dir /tmp/exp12

A uses Exp 7's local stochastic vacancy_gain controller. B isolates physical
execution of externally scheduled matchings in the low-noise rate model.
Only the planner handles item labels. All transfers use Exp 4's bidirectional
copy/overwrite/settle relays. Both experiments read out the actual rates at 2 s.
"""

import argparse
import csv
import heapq
import itertools
import json
import math
import time
from pathlib import Path

import exp7_bistable_vacancy as e7
import numpy as np
import torch

DT, TAU, N, STEPS = e7.DT, e7.TAU, e7.N, e7.STEPS
DT_MS = DT * 1000
OFF, BUMP, ANGLE = e7.OFF_THRESH, e7.BUMP_THRESH, e7.ANGLE_THRESH
RELAY_TICKS = 140  # 40 copy, 70 overwrite, 30 settle in Exp 4
M_VALUES = (1, 4, 16, 64, 256, 1024)
R_MAX, R_BG = 40.0, 0.5  # Hz per neuron
GRAPHS_A = (e7.STAR, e7.CENTER)
TARGETS_A = ("213", "321")


def spike_counts(r, m, background_hz=R_BG):
    """Superposition of independent signal and background Poisson processes."""
    return torch.poisson((R_MAX * r + background_hz) * (m * DT))


def spiking_drive(r, m, background_hz=R_BG):
    # Normalize raw counts, then balance the known tonic background with DC
    # inhibition. E[drive | r] = r even at OFF. Keep the full shot variance
    # (R_MAX*r + background_hz)/(m*DT*R_MAX**2), including negative excursions.
    counts = spike_counts(r, m, background_hz)
    return counts / (m * R_MAX * DT) - background_hz / R_MAX


class SpikingRings(e7.BistableRings):
    """One spike draw per column per tick, shared by recurrence and copying."""

    def __init__(self, angles, m, vacant):
        self.m = m
        self.encoding = True
        super().__init__(angles, eta=0, vacant=vacant)
        self.encoding = False

    def advance(self, r):
        # Exp 4 copies this same drive into outgoing synapses and selects
        # the held incoming relay instead of recurrence during overwrite.
        super().advance(spiking_drive(r, self.m))

    def integrate(self, r, source, inhibition, current=0.0):
        # The parent's 100 ms write + 50 ms settle calls integrate directly.
        if self.encoding:
            source = spiking_drive(r, self.m)
        drive = e7.recurrence(source, self.c, self.s)
        self.u.add_(drive - self.u + current, alpha=DT / TAU)


def population_sizes(n, device):
    sizes = torch.tensor(M_VALUES, device=device, dtype=torch.float32)
    return sizes.repeat_interleave(n).view(-1, 1, 1)


def preflight(n, device):
    """Independent OFF and BUMP controls plus a single 2 -> 3 exchange."""
    torch.manual_seed(e7.PREFLIGHT_SEED)
    angles = (torch.rand(n, 4, device=device) * (2 * math.pi)).repeat(len(M_VALUES), 1)
    rings = SpikingRings(angles, population_sizes(n, device), vacant=[0, 3])
    r = rings.rates()
    phase0, mag0 = e7.decode_phase_mag(r, rings.c, rings.s)
    valid = (r[:, 3].amax(-1) < OFF) & (mag0[:, 2] > BUMP)
    valid &= e7.wrap_angle(phase0[:, 2] - angles[:, 2]).abs() < ANGLE
    off_peak = r[:, 0].amax(-1)
    off_amp = mag0[:, 0]
    min_amp = mag0[:, 1]
    source_max = torch.zeros_like(off_peak)
    rings.start(rings.batch, 2, 3)
    for tick in range(1, STEPS + 1):
        rings.advance(r)
        r = rings.rates()
        phase, mag = e7.decode_phase_mag(r, rings.c, rings.s)
        off_peak = torch.maximum(off_peak, r[:, 0].amax(-1))
        off_amp = torch.maximum(off_amp, mag[:, 0])
        min_amp = torch.minimum(min_amp, mag[:, 1])
        if tick >= RELAY_TICKS:
            source_max = torch.maximum(source_max, r[:, 2].amax(-1))

    drift = e7.wrap_angle(phase[:, 1] - phase0[:, 1]).abs().rad2deg()
    arrived = (mag[:, 3] > BUMP) & (e7.wrap_angle(phase[:, 3] - angles[:, 2]).abs() < ANGLE)
    passed = valid & arrived & (r[:, 2].amax(-1) < OFF)
    rows = []
    for i, m in enumerate(M_VALUES):
        idx = slice(i * n, (i + 1) * n)
        # A brief excursion above the peak-rate cutoff can violate strict
        # vacancy without ever producing a first harmonic of BUMP strength.
        ignitions = int((off_amp[idx] > BUMP).sum())
        rows.append(
            {
                "test": "preflight",
                "M": m,
                "n_seeds": n,
                "off_violations": int((off_peak[idx] >= OFF).sum()),
                "off_bump_ignitions": ignitions,
                "off_ignition_rate": ignitions / n,
                "off_max_rate": float(off_peak[idx].max()),
                "bump_survived": int((min_amp[idx] > BUMP).sum()),
                "bump_median_drift_deg": float(drift[idx].quantile(0.5)),
                "bump_p95_drift_deg": float(drift[idx].quantile(0.95)),
                "relay_valid_start": int(valid[idx].sum()),
                "source_vacant_since_70ms": int((source_max[idx] < OFF).sum()),
                "relay_strict_2s": int(passed[idx].sum()),
                "relay_strict_recall": float(passed[idx].sum()) / n,
            }
        )
    return rows


def item_lock(r, c, s, cues):
    phase, mag = e7.decode_phase_mag(r, c, s)
    errors = e7.wrap_angle(phase - cues).abs()
    return ((errors < ANGLE) & (mag > BUMP)).all(-1)


def spiking_permutations(phases):
    """Batch axes are graph, M, target, seed. Pair proposals across graph and M."""
    torch.manual_seed(e7.TRIAL_SEED)
    device, n = phases.device, len(phases)
    conditions = [e7.CONDITIONS[g] for g in GRAPHS_A]
    batch = len(TARGETS_A) * n
    copies = len(conditions) * len(M_VALUES)
    angles = phases.repeat(copies * len(TARGETS_A), 1)
    target_idx = torch.tensor([[0, *map(int, t)] for t in TARGETS_A], device=device)
    cues = phases[:, target_idx].transpose(0, 1).reshape(-1, 4).repeat(copies, 1)
    mask = torch.tensor([False, True, True, True], device=device)
    # Both graphs have three edges in corresponding proposal order.
    schedule, proposed = e7.proposals(e7.TRIAL_SEED, batch, conditions[0].edges, device)
    offsets = torch.arange(copies, device=device).reshape(len(conditions), -1, 1) * batch
    m = population_sizes(batch, device).repeat(len(conditions), 1, 1)
    rings = SpikingRings(angles, m, vacant=0)
    accepted = torch.zeros((len(conditions), len(M_VALUES)), dtype=torch.long, device=device)
    for requests in schedule:
        r = rings.rates()
        if requests:
            phase, mag = e7.decode_phase_mag(r, rings.c, rings.s)
            for eid, trial, uniform in requests:
                ids = offsets + trial
                draws = uniform.repeat(len(M_VALUES))
                for g, cond in enumerate(conditions):
                    i, j = cond.edges[eid]
                    ok = e7.trigger(
                        rings,
                        cond,
                        phase,
                        mag,
                        cues,
                        mask,
                        ids[g].flatten(),
                        draws,
                        i,
                        j,
                        e7.CALIBRATED,
                    )
                    accepted[g] += ok.view(len(M_VALUES), -1).sum(1)
        rings.advance(r)
    r = rings.rates()
    correct = item_lock(r[:, 1:], rings.c, rings.s, cues[:, 1:])
    peak = r[:, 0].amax(-1)
    metrics = {
        "cued": correct,
        "hub_peak": peak,
        "hub_vacant": peak < OFF,
        "strict": correct & (peak < OFF),
        "in_flight": (rings.timer > 0).any(-1),
    }
    shape = (len(conditions), len(M_VALUES), len(TARGETS_A), n)
    return {k: v.view(shape).cpu().numpy() for k, v in metrics.items()}, proposed, accepted.tolist()


def run_spiking(phases):
    checks = preflight(len(phases), phases.device)
    for row in checks:
        print("A preflight", row, flush=True)
    metrics, proposed, accepted = spiking_permutations(phases)
    routes = {g: e7.route_checks(e7.CONDITIONS[g], phases)["routes"] for g in GRAPHS_A}
    cells, rows, contrasts = [], [], []
    for i, m in enumerate(M_VALUES):
        for g, graph in enumerate(GRAPHS_A):
            raw = {k: v[g, i] for k, v in metrics.items()}
            cells.append(
                {
                    "M": m,
                    "condition": graph,
                    "proposed": proposed,
                    "accepted": accepted[g][i],
                    "by_target_seed": {k: v.tolist() for k, v in raw.items()},
                }
            )
            for t, target in enumerate(TARGETS_A):
                stats = e7.binomial(raw["strict"][t])
                rows.append(
                    {
                        "test": "permutation",
                        "M": m,
                        "n_seeds": len(phases),
                        "condition": graph,
                        "policy": e7.CALIBRATED,
                        "target": target,
                        "common_vacant_route": target in routes[graph],
                        "cued_recall": float(raw["cued"][t].mean()),
                        "hub_vacant_rate": float(raw["hub_vacant"][t].mean()),
                        "strict_successes": stats["successes"],
                        "strict_recall": stats["mean"],
                        "strict_lo": stats["lo"],
                        "strict_hi": stats["hi"],
                    }
                )
        star, path = metrics["strict"][:, i].astype(int)
        gap = star - path
        interaction = e7.paired_bootstrap(gap[1] - gap[0])
        common_min = float(min(star[0].mean(), star[1].mean(), path[0].mean()))
        contrasts.append(
            {
                "M": m,
                "star_minus_center_213": e7.paired_bootstrap(gap[0]),
                "star_minus_center_321": e7.paired_bootstrap(gap[1]),
                "interaction_321_minus_213": interaction,
                "min_common_strict": common_min,
                "clean": common_min >= 0.90 and interaction["lo"] > 0,
            }
        )
        print(f"A M={m} strict 213/321 Star4 {star.sum(1)} P4_center {path.sum(1)}", flush=True)
    return {
        "preflight": checks,
        "off_criteria": "Violation if peak >=0.10 at any tick, ignition if harmonic >0.15 at any tick.",
        "target_order": TARGETS_A,
        "conditions": cells,
        "contrasts": contrasts,
        "intervals": "95% Clopper-Pearson for recall, paired seed percentile bootstrap for contrasts",
        "M_star_rule": "First tested M with >=90% strict on all three common-neighbor cells "
        "and positive lower 95% bound on the 321 minus 213 interaction. "
        "Null if unresolved on this grid.",
        "M_star": next((c["M"] for c in contrasts if c["clean"]), None),
    }, checks + rows


# The two scratchpads have indistinguishable vacancies. Targets specify
# source item IDs in destination slots 2,3,4,5, e.g. (2345) sends 2 to 3.
ITEMS = (2, 3, 4, 5)
INITIAL = (0, 0, *ITEMS)
PERMS = tuple(itertools.permutations(ITEMS))
GRAPHS_B = {
    "Star6": tuple((0, i) for i in range(1, 6)),
    "C6": ((0, 2), (2, 3), (1, 3), (1, 4), (4, 5), (0, 5)),
    "DH6": ((0, 1),) + tuple(itertools.product((0, 1), ITEMS)),
}
STATUS = ("intact", "hub0_lesion")
DOUBLE = "3254"
NAMED = {
    "2345": "identity",
    "3245": "single_swap",
    DOUBLE: "disjoint_double_swap",
    "5234": "4_cycle",
    "5432": "swap_25_34",
    "4523": "swap_24_35",
}
HERO = (("DH6", "intact"), ("Star6", "intact"), ("DH6", "hub0_lesion"))
ETA = e7.ETAS[0]


def matching_routes(edges):
    """Find minimum-depth matching schedules over at most 6!/2! arrangements.

    Minimize layer count, then total exchanges, then break ties lexicographically.
    A layer may exchange two occupied endpoints (as in Exp 7's middle step).
    No restriction to downhill/uphill cue moves or common-buffer routes.
    """
    matchings = []
    for k in range(1, 4):
        for layer in itertools.combinations(sorted(edges), k):
            if len({v for edge in layer for v in edge}) == 2 * k:
                matchings.append(layer)
    routes = {}
    queue = [(0, 0, (), INITIAL)]
    while queue:
        depth, count, plan, state = heapq.heappop(queue)
        if state in routes:
            continue
        routes[state] = plan
        for layer in matchings:
            new = list(state)
            for i, j in layer:
                new[i], new[j] = state[j], state[i]
            new = tuple(new)
            if new not in routes:
                heapq.heappush(queue, (depth + 1, count + len(layer), plan + (layer,), new))
    return routes, max(map(len, matchings), default=0)


def plan_experiment():
    """Construct plans once, independently of phases, seed and physical outcomes."""
    cells, graphs = [], []
    for status, (name, wiring) in itertools.product(STATUS, GRAPHS_B.items()):
        edges = tuple(e for e in wiring if status == "intact" or 0 not in e)
        routes, nu = matching_routes(edges)
        graphs.append(
            {
                "topology": name,
                "status": status,
                "edges": edges,
                "matching_number": nu,
                "reachable_s4": sum((0, 0, *p) in routes for p in PERMS),
            }
        )
        for perm in PERMS:
            target = "".join(map(str, perm))
            plan = routes.get((0, 0, *perm))
            cells.append(
                {
                    "topology": name,
                    "status": status,
                    "target": target,
                    "task": NAMED.get(target, "other_s4"),
                    "plan": plan,
                }
            )
    return cells, graphs


class SixRings(e7.BistableRings):
    """Paired Exp 7 dynamics, broadcasting each seed's noise across all tasks."""

    def __init__(self, phases, cells):
        self.n = len(phases)
        lesioned = [i for i, cell in enumerate(cells) if cell["status"] == "hub0_lesion"]
        self.lesioned = torch.tensor(lesioned, device=phases.device, dtype=torch.long)
        angles = torch.cat((torch.zeros_like(phases[:, :2]), phases), 1)
        super().__init__(angles.repeat(len(cells), 1), eta=ETA, vacant=[0, 1])

    def integrate(self, r, source, inhibition, current=0.0):
        drive = e7.recurrence(source, self.c, self.s)
        self.u.add_(drive - self.u + current, alpha=DT / TAU)
        u = self.u.view(-1, self.n, 6, N)
        u.add_(torch.randn_like(u[0]), alpha=self.noise)
        # Only lesioned hub 0 is silenced, including during encoding. All
        # other rings get full noise even while they are nominally vacant.
        u[self.lesioned, :, 0] = 0


def relay_schedule(cells, rings):
    """Group all trials starting the same physical edge at the same tick."""
    layers = {}
    for i, cell in enumerate(cells):
        # Unreachable targets receive no transfers. Simulate and score them
        # normally so even the disconnected control is a physical outcome.
        for depth, layer in enumerate(cell["plan"] or ()):
            starts = layers.setdefault(depth * RELAY_TICKS, {})
            trials = rings.batch[i * rings.n : (i + 1) * rings.n]
            for edge in layer:
                starts.setdefault(edge, []).append(trials)
    return {
        tick: [(edge, torch.cat(ids)) for edge, ids in starts.items()]
        for tick, starts in layers.items()
    }


def physical_s4(phases, cells):
    """Execute matchings at 70 ms intervals. Check for loss of lock every dt."""
    torch.manual_seed(e7.TRIAL_SEED)
    n, device = len(phases), phases.device
    rings = SixRings(phases, cells)
    layers = relay_schedule(cells, rings)
    last_release = max(layers, default=-RELAY_TICKS) + RELAY_TICKS
    targets = torch.tensor([[int(x) - 2 for x in cell["target"]] for cell in cells], device=device)
    cues = phases[:, targets].transpose(0, 1).reshape(-1, 4)
    last_miss = torch.full_like(rings.batch, -1)
    indices = {
        (c["topology"], c["status"]): i for i, c in enumerate(cells) if c["target"] == DOUBLE
    }
    hero = torch.tensor([indices[key] * n for key in HERO], device=device)
    frames = phases.new_empty(len(HERO), STEPS + 1, 6, N)
    for tick in range(STEPS + 1):
        r = rings.rates()
        frames[:, tick] = r.index_select(0, hero)
        locked = item_lock(r[:, 2:], rings.c, rings.s, cues)
        last_miss = torch.where(locked, last_miss, tick)
        if tick == STEPS:
            break
        for (i, j), trials in layers.get(tick, ()):
            rings.start(trials, i, j)
        if tick < last_release:
            rings.advance(r)
        else:
            # All relays have released. Continue integrating for the full
            # deadline, including noise and possible loss of phase lock.
            rings.integrate(r, r, rings.p)
    peaks = r[:, :2].amax(-1)
    strict = locked & (peaks < OFF).all(-1)
    # A last miss at the deadline means no convergence. Never infer this
    # time from the planned depth, or from the first transient hit.
    lock_tick = torch.where(locked, last_miss + 1, -1)
    return (
        strict.view(-1, n).cpu().numpy(),
        peaks.view(-1, n, 2).cpu().numpy(),
        lock_tick.view(-1, n).cpu().numpy(),
        frames.cpu().numpy(),
    )


def save_hero(path, phases, frames):
    theta = np.arange(N) * (2 * math.pi / N)
    z = frames @ (np.exp(1j * theta) / N)
    np.savez_compressed(
        path,
        ring_r=frames,
        ring_phase=np.angle(z),
        ring_mag=2 * np.abs(z),
        rate_axes=["condition", "time", "slot", "column"],
        theta=theta,
        dt=DT,
        t=np.arange(STEPS + 1) * DT,
        topology=[k[0] for k in HERO],
        status=[k[1] for k in HERO],
        target=[0, 0, *map(int, DOUBLE)],
        seed_index=0,
        init_phases=phases[0].cpu().numpy(),
        r_off_thresh=OFF,
        eta=ETA,
    )
    return {"file": path.name, "target": DOUBLE, "seed_index": 0, "conditions": HERO}


def run_parallel(phases, out):
    cells, graphs = plan_experiment()
    strict, peaks, ticks, frames = physical_s4(phases, cells)
    rows, double_ticks = [], {}
    for cell, success, peak, lock in zip(cells, strict, peaks, ticks):
        plan = cell["plan"]
        ms = [int(t) * DT_MS if t >= 0 else None for t in lock]
        cell.update(strict=success.tolist(), buffer_peaks=peak.tolist(), t_converge_ms=ms)
        summary = {k: cell[k] for k in ("topology", "status", "target", "task")}
        summary.update(
            reachable=plan is not None,
            depth=len(plan) if plan is not None else None,
            scheduled_ms=len(plan) * RELAY_TICKS * DT_MS if plan is not None else None,
            n_seeds=len(phases),
            strict_successes=int(success.sum()),
            strict_recall=float(success.mean()),
            buffers_vacant=int((peak < OFF).all(-1).sum()),
            n_converged=int((lock >= 0).sum()),
            t_converge_ms=float(np.median(lock[lock >= 0]) * DT_MS) if (lock >= 0).any() else None,
        )
        rows.append(summary)
        if cell["target"] == DOUBLE and cell["status"] == "intact":
            double_ticks[cell["topology"]] = (lock, success)
    for graph in graphs:
        group = [
            row
            for row in rows
            if (row["topology"], row["status"]) == (graph["topology"], graph["status"])
        ]
        graph["s4_strict_recall"] = float(np.mean([r["strict_recall"] for r in group]))
        graph["nonidentity_strict_recall"] = float(
            np.mean([r["strict_recall"] for r in group if r["task"] != "identity"])
        )
        print(
            "B",
            graph["topology"],
            graph["status"],
            "nonidentity strict",
            graph["nonidentity_strict_recall"],
            flush=True,
        )
    star, ok_star = double_ticks["Star6"]
    dh, ok_dh = double_ticks["DH6"]
    paired = ok_star & ok_dh & (dh > 0)
    speedup = float(np.median(star[paired] / dh[paired])) if paired.any() else None
    print("B paired Star6 / DH6 double-swap lock time ratio", speedup, flush=True)
    return {
        "eta": ETA,
        "wiring": GRAPHS_B,
        "graphs": graphs,
        "conditions": cells,
        "target_convention": "Source item IDs at slots 2,3,4,5. Cycle (2345) is 5234.",
        "controller": "Minimum depth disjoint-edge schedules, then fewest exchanges. "
        "Unreachable targets idle. Shared Gaussian noise across tasks for each seed.",
        "convergence": "First joint item lock sustained through 2 s. Null means no lock. "
        "CSV reports the median among converged seeds.",
        "double_swap_paired_strict_n": int(paired.sum()),
        "median_star_over_dh_speedup": speedup,
        "hero": save_hero(out / "exp12_hero_rasters.npz", phases, frames),
    }, rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--n-seeds", type=int, default=64)
    p.add_argument("--smoke", action="store_true", help="8 CPU seeds, full 2 s horizon")
    a = p.parse_args()
    if a.n_seeds < 1:
        p.error("--n-seeds must be positive")
    n = 8 if a.smoke else a.n_seeds
    device = "cpu" if a.smoke else a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is unavailable")
    if device == "cpu":
        torch.set_num_threads(1)
    start = time.monotonic()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    phases = e7.make_paired_initial_phases(n, device, seed=e7.PHASE_SEED)
    result = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "n_seeds": n,
        "smoke": a.smoke,
        "dt": DT,
        "tau_E": TAU,
        "T": STEPS * DT,
        "columns": N,
        "phase_seed": e7.PHASE_SEED,
        "preflight_seed": e7.PREFLIGHT_SEED,
        "trial_seed": e7.TRIAL_SEED,
        "initial_phases_rad": phases.tolist(),
        "bistable": {
            "D0": e7.D0,
            "linear": e7.LINEAR,
            "quad": e7.QUADRATIC,
            "weight": e7.WEIGHT,
            "J": 1.5 * e7.WEIGHT / e7.D0,
            "B": e7.LINEAR / e7.D0,
            "C": 1.5 * e7.QUADRATIC / e7.D0,
        },
        "relay_ms": {"copy": 20, "overwrite": 35, "settle": 15, "tau_copy": 5, "tau_hold": 250},
        "scoring": "Strict at 2 s requires all item errors <20 deg, harmonics >0.15, "
        "and peak rate <0.10 in every buffer. Score latent rates, never spike counts.",
    }
    part_a, rows = run_spiking(phases)
    part_a.update(
        M=M_VALUES,
        R_max_hz=R_MAX,
        r_bg_hz=R_BG,
        drive="Poisson(M*dt*(R_max*r+r_bg))/(M*dt*R_max) - r_bg/R_max",
        edges={g: e7.CONDITIONS[g].edges for g in GRAPHS_A},
        proposal_hz=e7.RATE,
        policy=e7.CALIBRATED,
        vacancy_gain=e7.vacancy_gain(e7.CONDITIONS[e7.STAR]),
        pairing="Common phase seeds and proposal/uniform draws across graphs and M. Independent spikes.",
    )
    result["part_a"] = part_a
    write_csv(a.out_dir / "exp12_spiking_summary.csv", rows)
    result["part_b"], rows = run_parallel(phases, a.out_dir)
    write_csv(a.out_dir / "exp12_dh6_parallel_lesion.csv", rows)
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    path = a.out_dir / "exp12_spiking_dh_results.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Exp 12 finished in {result['elapsed_s']} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
