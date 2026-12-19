#!/usr/bin/env python3
"""Exp 15. Conductance LIF vacancy tests and independent learned ring routing.

Run with --out-dir DIR [--device auto|cpu|cuda] [--fast]. Stage alongside
Experiments 1, 4, 7 and 12. Only A uses exchange controllers.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import exp7_bistable_vacancy as e7
import exp12_spiking_and_dh_parallel as e12
import numpy as np
import torch
from torch import nn

# Part A. Units are ms, mV, Hz and fractions of leak conductance.
DT, BINS, TICKS = 0.5, 64, 4000
TAU = {"AMPA": 5.0, "NMDA": 80.0}
GABA, READ, MEMBRANE = 5.0, 20.0, 20.0
LEAK, EXC, INH, THRESHOLD, RESET, REF = -65.0, 0.0, -75.0, -50.0, -65.0, 2.0
THRESHOLD_SPREAD = 0.5
EXT_RATE, EXT_G = 400.0, 0.80
J, PV_LINEAR, PV_QUAD = 0.028, 0.84, 0.014
OFF, BUMP, ANGLE = 10.0, 10.0, 20.0
M_VALUES = (1, 4, 16, 64, 256)
WRITE, SETTLE, HOLD, RELEASE = 400, 400, 520, 60  # ticks
LAYER = HOLD + RELEASE


def alpha(tau_ms):
    return -math.expm1(-DT / tau_ms)


def lif_step(v, refractory, ge, gi, external, threshold=THRESHOLD):
    """Backward Euler with frozen conductances, hard reset and dead time."""
    # tau/dt * (v' - v) = E_L - v' + gE (0 - v') + gI (E_I - v')
    ratio = MEMBRANE / DT
    candidate = (ratio * v + (LEAK + INH * gi)) / (external + (ratio + 1 + ge + gi))
    free = refractory == 0
    spikes = free & (candidate >= threshold)
    v = torch.where(free & ~spikes, candidate, RESET)
    refractory = torch.where(spikes, int(REF / DT), (refractory - 1).clamp_min_(0))
    return v, refractory, spikes


class LIF:
    """Explicit [trial, ring, bin, neuron] E cells. One PV pool per ring.

    E spikes enter a nonnegative 1+cos kernel (also during a relay) and
    excite the local PV pool. Only PV can supply the GABA conductance.
    The first three Fourier coefficients suffice for the exact convolution.
    All readouts and relay samples use a separate common 20 ms spike filter.
    """

    def __init__(self, angles, occupied, m, tau, lesion=None, dc=False):
        self.m = m
        theta = torch.arange(BINS, device=angles.device) * (2 * math.pi / BINS)
        self.basis = torch.stack((torch.ones_like(theta), theta.cos(), theta.sin()))
        self.project = self.basis.T.contiguous() / BINS
        self.v = angles.new_full((*angles.shape, BINS, m), LEAK)
        self.ref = torch.zeros_like(self.v, dtype=torch.int8)
        # Same deterministic threshold quantiles in every bin, with no
        # orientation bias. Prevent artificial within-bin DC synchrony.
        q = (torch.arange(m, device=angles.device) + 0.5) / m
        self.threshold = THRESHOLD + THRESHOLD_SPREAD * (2 * q - 1)
        self.dc = dc
        # A leading condition axis shares *external input draws* within
        # seed. Internal spike trains still follow the actual voltages.
        self.ext = angles.new_full((*angles.shape[-2:], BINS, m), EXT_RATE * DT / 1000)
        self.e = angles.new_zeros((*angles.shape, 3))
        self.pv = torch.zeros_like(angles)[..., None]
        self.gaba = torch.zeros_like(self.pv)
        self.hz = angles.new_zeros((*angles.shape, BINS))
        self.ae = -torch.expm1(-DT / tau) if torch.is_tensor(tau) else alpha(tau)
        self.alive = None if lesion is None else (~lesion)[..., None, None]
        self.cue = 0.95 * (theta - angles[..., None]).cos().relu().pow(4) * occupied[..., None]
        self.held = None

    def conductances(self):
        source = self.e if self.held is None else torch.where(*self.held, self.e)
        ge = (source @ self.basis).clamp_min_(0) * J
        return ge, self.gaba

    def synapses(self, hz):
        moments = hz @ self.project
        self.e.lerp_(moments, self.ae)
        # Recent E activity facilitates recruitment of the PV pool.
        # Filter its nonnegative *output* so even a large GABA pulse
        # decays with the specified 5 ms time constant.
        drive = moments[..., :1]
        inhibitory = 2 * J * drive * (PV_LINEAR + PV_QUAD * self.pv)
        self.gaba.lerp_(inhibitory, alpha(GABA))
        self.pv.lerp_(drive, alpha(GABA))
        self.hz.lerp_(hz, alpha(READ))

    def tick(self, write=False):
        ge, gi = self.conductances()
        if write:
            ge = ge + self.cue
        external = (self.ext if self.dc else torch.poisson(self.ext)) * EXT_G
        self.v, self.ref, spike = lif_step(
            self.v, self.ref, ge[..., None], gi[..., None], external, self.threshold
        )
        if self.alive is not None:
            spike &= self.alive
        hz = spike.sum(-1, dtype=torch.float32) * (1000 / (DT * self.m))
        self.synapses(hz)

    def encode(self):
        for t in range(WRITE + SETTLE):
            self.tick(t < WRITE)

    def read(self):
        _, x, y = (self.hz @ self.project).unbind(-1)
        return torch.atan2(y, x), 2 * torch.hypot(x, y)

    def exchange(self, peers):
        """Latch both directions simultaneously. Never swap voltages or spikes.

        Gate off self-excitation at the participating endpoints only. The
        local recurrent traces keep evolving under the incoming drive, so
        residual NMDA, spikes, PV feedback and failed erasures all count.
        """
        ring = torch.arange(peers.shape[-1], device=peers.device)
        sample = self.hz @ self.project
        incoming = sample.gather(-2, peers[..., None].expand_as(sample))
        self.held = ((peers != ring)[..., None], incoming)


def degrees(delta):
    return torch.atan2(delta.sin(), delta.cos()).abs().rad2deg()


def locked(phase, amp, target):
    return ((degrees(phase - target) < ANGLE) & (amp > BUMP)).all(-1)


def calibration(device):
    """Mean external drive control, independent of the Poisson experiments.

    At OFF the mean tonic g is 0.16, so V_infinity = -65/1.16 mV lies
    below even the lowest threshold. Small perturbations decay without
    spiking. The finite-amplitude branch is checked after cue removal.
    """
    phases = torch.tensor([[0.0, 0.0], [0.0, 0.37], [0.0, 1.23]], device=device)
    tau = phases.new_tensor(list(TAU.values())).view(2, 1, 1, 1)
    rings = LIF(phases.expand(2, -1, -1), torch.tensor([0, 1], device=device), 64, tau, dc=True)
    rings.encode()
    peak = rings.hz[..., 0, :].amax(-1)
    minimum = rings.read()[1][..., 1]
    for _ in range(int(1000 / DT)):
        rings.tick()
        peak = torch.maximum(peak, rings.hz[..., 0, :].amax(-1))
        minimum = torch.minimum(minimum, rings.read()[1][..., 1])
    final = rings.read()[1][..., 1]
    return {
        syn: {
            "max_off_hz": float(peak[i].max()),
            "min_bump_hz": float(minimum[i].min()),
            "mean_final_hz": float(final[i].mean()),
        }
        for i, syn in enumerate(TAU)
    }


def median(x):
    return float(np.median(x)) if len(x) else None


def recall(values):
    stats = e7.binomial(values)
    return {
        "strict_successes": stats["successes"],
        "strict_recall": stats["mean"],
        "strict_lo": stats["lo"],
        "strict_hi": stats["hi"],
    }


FOUR = {"Star4": ((0, 1), (0, 2), (0, 3)), "P4_center": ((0, 1), (0, 2), (2, 3))}
ROUTES = tuple(itertools.product(FOUR, ("213", "321")))


def local_exchange(phase, amp, cue, edges):
    """One best positive Exp 7 cue gain per long physical relay window.

    With the longer hold, A2 uses deterministic competition among all
    edges. No reachability oracle. Endpoints can both be occupied.
    """

    def score(site, src):
        match = (phase.gather(-1, src) - cue.gather(-1, site)).cos()
        return (site != 0) * torch.where(amp.gather(-1, src) < BUMP, 0.75, match)

    i, j = edges.expand(*phase.shape[:-1], -1, 2).unbind(-1)
    gain = score(i, j) + score(j, i) - score(i, i) - score(j, j)
    best, idx = gain.max(-1, keepdim=True)
    a, b = i.gather(-1, idx), j.gather(-1, idx)
    ring = torch.arange(4, device=phase.device)
    return torch.where(best > 0, torch.where(ring == a, b, torch.where(ring == b, a, ring)), ring)


def preflight_row(
    m, syn, drift, initial, final, min_amp, off_peak, off_amp, valid, passed, cleared
):
    survived = min_amp > BUMP
    return {
        "test": "A1",
        "synapse": syn,
        "M": m,
        "n_seeds": len(drift),
        "off_ignition_rate": float((off_amp > BUMP).mean()),
        "off_violations": int((off_peak >= OFF).sum()),
        "off_max_hz": float(off_peak.max()),
        "bump_survived": int(survived.sum()),
        "initial_harmonic_hz": float(initial.mean()),
        "final_harmonic_hz": float(final.mean()),
        "bump_median_drift_deg": median(drift[survived]),
        "bump_p95_drift_deg": float(np.percentile(drift[survived], 95)) if survived.any() else None,
        "bump_within_20_rate": float((survived & (drift < ANGLE)).mean()),
        "relay_valid_start": int(valid.sum()),
        "relay_strict_recall": float(passed.mean()),
        "source_vacant_since_release": int(cleared.sum()),
        "relay_continuous_recall": float((passed & cleared).mean()),
    }


def four_rings(phases, m):
    """A1 and A2 batched over synapse, task and seed with matched Poisson input."""
    n, device = len(phases), phases.device
    routes = ROUTES if m >= 4 else ()
    cells = 1 + len(routes)
    angles = phases.expand(2 * cells, -1, -1)
    occupied = torch.tensor([[0, 1, 1, 0]] + [[0, 1, 1, 1]] * len(routes), device=device)
    tau = phases.new_tensor(list(TAU.values())).repeat_interleave(cells).view(-1, 1, 1, 1)
    rings = LIF(angles, occupied.repeat(2, 1)[:, None], m, tau)
    rings.encode()
    p, a = rings.read()
    p0, a0 = p[::cells], a[::cells]
    valid = (rings.hz[::cells, :, 3].amax(-1) < OFF) & (a0[..., 2] > BUMP)
    valid &= degrees(p0[..., 2] - phases[:, 2]) < ANGLE
    off_peak, off_amp = rings.hz[::cells, :, 0].amax(-1), a0[..., 0]
    min_amp, source_peak = a0[..., 1], torch.zeros_like(off_peak)
    peers = torch.arange(4, device=device).expand_as(angles).clone()
    peers[::cells, :, 2:] = torch.tensor([3, 2], device=device)
    if routes:
        edges = torch.tensor([FOUR[g] for g, _ in routes], device=device)[:, None]
        index = torch.tensor([[0, *map(int, t)] for _, t in routes], device=device)
        cues = phases[:, index].transpose(0, 1)
        actions = []

    def tasks(x):
        return x.view(2, cells, n, 4)[:, 1:]

    for tick in range(TICKS):
        if tick % LAYER == 0 and tick + LAYER <= TICKS:
            if tick:
                peers[::cells, :, 2:] = torch.arange(2, 4, device=device)
            if routes:
                selected = local_exchange(tasks(p), tasks(a), cues.expand_as(tasks(p)), edges)
                tasks(peers).copy_(selected)
                actions.append(selected)
            rings.exchange(peers)
        if tick % LAYER == HOLD:
            rings.held = None
        rings.tick()
        p, a = rings.read()
        off_peak = torch.maximum(off_peak, rings.hz[::cells, :, 0].amax(-1))
        off_amp = torch.maximum(off_amp, a[::cells, :, 0])
        min_amp = torch.minimum(min_amp, a[::cells, :, 1])
        if tick + 1 >= HOLD:
            source_peak = torch.maximum(source_peak, rings.hz[::cells, :, 2].amax(-1))
    passed = valid & (a[::cells, :, 3] > BUMP)
    passed &= degrees(p[::cells, :, 3] - phases[:, 2]) < ANGLE
    passed &= rings.hz[::cells, :, 2].amax(-1) < OFF
    drift = degrees(p[::cells, :, 1] - p0[..., 1])
    checks = [
        drift,
        a0[..., 1],
        a[::cells, :, 1],
        min_amp,
        off_peak,
        off_amp,
        valid,
        passed,
        source_peak < OFF,
    ]
    rows = [
        preflight_row(m, syn, *(x[k].cpu().numpy() for x in checks)) for k, syn in enumerate(TAU)
    ]
    contrasts = []
    if routes:
        cued = locked(tasks(p)[..., 1:], tasks(a)[..., 1:], cues[..., 1:]).cpu().numpy()
        empty = (tasks(rings.hz.amax(-1))[..., 0] < OFF).cpu().numpy()
        counts = (torch.stack(actions) != torch.arange(4, device=device)).any(-1).sum(0)
        for syn, correct, vacant, moves in zip(TAU, cued, empty, counts.cpu().numpy()):
            strict = correct & vacant
            for r, (g, target) in enumerate(routes):
                spokes = {j for i, j in FOUR[g] if i == 0}
                common = {i for i, j in enumerate(target, 1) if i != int(j)} <= spokes
                rows.append(
                    dict(
                        test="A2",
                        synapse=syn,
                        M=m,
                        n_seeds=n,
                        topology=g,
                        target=target,
                        common_vacant_route=common,
                        mean_exchanges=float(moves[r].mean()),
                        cued_recall=float(correct[r].mean()),
                        hub_vacant_rate=float(vacant[r].mean()),
                        **recall(strict[r]),
                    )
                )
            s213, s321, p213, p321 = strict.astype(int)
            diff = e7.paired_bootstrap((s321 - p321) - (s213 - p213))
            contrasts.append(
                {
                    "synapse": syn,
                    "M": m,
                    "interaction": diff,
                    "min_common_strict": float(strict[:3].mean(1).min()),
                    "jammed_strict": float(p321.mean()),
                }
            )
    return rows, contrasts


def thresholds(rows, contrasts):
    checks = sorted((r for r in rows if r["test"] == "A1"), key=lambda r: r["M"])
    contrasts = sorted(contrasts, key=lambda r: r["M"])
    reductions = []
    for m in sorted({r["M"] for r in checks}):
        drifts = {r["synapse"]: r["bump_median_drift_deg"] for r in checks if r["M"] == m}
        fast, slow = drifts["AMPA"], drifts["NMDA"]
        reductions.append(
            {"M": m, "ampa_over_nmda": fast / slow if fast is not None and slow else None}
        )
    result = {}
    for syn in TAU:
        group = [r for r in checks if r["synapse"] == syn]

        def first(predicate, group=group):
            return next((r["M"] for r in group if predicate(r)), None)

        result[syn] = dict(
            median_drift_lt20=first(
                lambda r: r["bump_survived"] == r["n_seeds"] and r["bump_median_drift_deg"] < ANGLE
            ),
            phase90=first(lambda r: r["bump_within_20_rate"] >= 0.90),
            joint90=first(
                lambda r: (
                    r["bump_within_20_rate"] >= 0.90
                    and r["relay_strict_recall"] >= 0.90
                    and r["off_ignition_rate"] == 0
                )
            ),
            continuous90=first(
                lambda r: (
                    r["bump_within_20_rate"] >= 0.90
                    and r["relay_continuous_recall"] >= 0.90
                    and r["off_violations"] == 0
                )
            ),
            **{
                f"routes{pct}": next(
                    (
                        r["M"]
                        for r in contrasts
                        if r["synapse"] == syn
                        and r["min_common_strict"] >= pct / 100
                        and r["jammed_strict"] < 0.15
                    ),
                    None,
                )
                for pct in (85, 90)
            },
        )
    return result, reductions


def plans6(targets):
    """Use Exp 12's minimum-depth matchings on the actual surviving edges."""
    cells = []
    for graph, status in itertools.product(("Star6", "DH6"), e12.STATUS):
        edges = [e for e in e12.GRAPHS_B[graph] if status == "intact" or 0 not in e]
        plans, _ = e12.matching_routes(edges)
        for label in targets:
            plan = plans.get((0, 0, *map(int, label)))
            cells.append({"topology": graph, "status": status, "target": label, "plan": plan})
    return cells


def six_rings(phases, m, targets):
    cells = plans6(targets)
    n, device = len(phases), phases.device
    angles = torch.cat((torch.zeros_like(phases[:, :2]), phases), -1).expand(len(cells), -1, -1)
    lesion = torch.zeros_like(angles, dtype=torch.bool)
    lesion[:, :, 0] = torch.tensor([c["status"] != "intact" for c in cells], device=device)[:, None]
    occupied = torch.arange(6, device=device) >= 2
    rings = LIF(angles, occupied, m, TAU["NMDA"], lesion)
    rings.encode()
    labels = torch.tensor([[int(x) - 2 for x in c["target"]] for c in cells], device=device)
    cue = phases[:, labels].transpose(0, 1)
    depth = max(len(c["plan"] or ()) for c in cells)
    assert depth * LAYER <= TICKS
    peers = np.tile(np.arange(6), (depth, len(cells), 1))
    for k, cell in enumerate(cells):
        for t, layer in enumerate(cell["plan"] or ()):
            for i, j in layer:
                peers[t, k, [i, j]] = [j, i]
    peers = torch.tensor(peers, device=device).unsqueeze(2).expand(-1, -1, n, -1)
    hero = [k for k, c in enumerate(cells) if c["target"] == e12.DOUBLE]
    ids = torch.tensor(hero, device=device)
    frames = []
    last_miss = torch.full_like(angles[..., 0], -1, dtype=torch.long)
    for tick in range(TICKS + 1):
        phase, amp = rings.read()
        ok = locked(phase[..., 2:], amp[..., 2:], cue)
        last_miss = torch.where(ok, last_miss, tick)
        if tick % 20 == 0:
            frames.append(rings.hz[:, 0].index_select(0, ids))
        if tick == TICKS:
            break
        if tick % LAYER == 0 and tick // LAYER < depth:
            rings.exchange(peers[tick // LAYER])
        if tick % LAYER == HOLD:
            rings.held = None
        rings.tick()

    empty = (rings.hz[..., :2, :].amax((-1, -2)) < OFF).cpu().numpy()
    strict = ok.cpu().numpy() & empty
    lock = torch.where(ok, last_miss + 1, -1).cpu().numpy()
    rows, double = [], {}
    for cell, success, vacant, ticks in zip(cells, strict, empty, lock):
        plan = cell["plan"]
        name, status, target = cell["topology"], cell["status"], cell["target"]
        cell.update(
            strict=success.tolist(),
            t_converge_ms=[t * DT if t >= 0 else None for t in ticks.tolist()],
        )
        rows.append(
            dict(
                topology=name,
                status=status,
                target=target,
                task=e12.NAMED[target],
                M=m,
                synapse="NMDA",
                n_seeds=n,
                reachable=plan is not None,
                depth=len(plan) if plan is not None else None,
                **recall(success),
                buffers_vacant_rate=float(vacant.mean()),
                n_converged=int((ticks >= 0).sum()),
                t_converge_ms=median(ticks[ticks >= 0] * DT),
            )
        )
        if target == e12.DOUBLE and status == "intact":
            double[name] = ticks, success
    star, star_ok = double["Star6"]
    dh, dh_ok = double["DH6"]
    paired = star_ok & dh_ok & (dh > 0) & (star > 0)
    summary = []
    for name, status in itertools.product(double, e12.STATUS):
        rates = [
            r["strict_recall"]
            for r in rows
            if r["topology"] == name and r["status"] == status and r["task"] != "identity"
        ]
        summary.append(
            {"topology": name, "status": status, "nonidentity_strict_recall": float(np.mean(rates))}
        )
    traces = {
        "lif_hz": torch.stack(frames, 1).cpu().numpy().astype(np.float16),
        "lif_t_ms": np.arange(0, TICKS + 1, 20) * DT,
        "lif_initial_rad": phases[0].cpu().numpy(),
        "lif_target": e12.DOUBLE,
        "lif_topology": [cells[i]["topology"] for i in hero],
        "lif_status": [cells[i]["status"] for i in hero],
    }
    result = {
        "rows": rows,
        "conditions": cells,
        "summary": summary,
        "double_swap_paired_strict_n": int(paired.sum()),
        "median_star_over_dh_speedup": median(star[paired] / dh[paired]),
    }
    return result, traces


@torch.inference_mode()
def run_lif(device, fast):
    n = 1 if fast else 32
    phases = e7.make_paired_initial_phases(n, device)
    dc = calibration(device)
    rows, contrasts = [], []
    sizes = (4,) if fast else M_VALUES
    for m in sizes:
        torch.manual_seed(15000 + m)
        checks, effects = four_rings(phases, m)
        rows.extend(checks)
        contrasts.extend(effects)
        print(
            "A1/A2",
            m,
            "median drift (deg)",
            [r["bump_median_drift_deg"] for r in checks[:2]],
            flush=True,
        )
    critical, ratios = thresholds(rows, contrasts)
    torch.manual_seed(16000)
    parallel, traces = six_rings(
        phases, 4 if fast else 64, (e12.DOUBLE,) if fast else tuple(e12.NAMED)
    )
    print("A3 paired Star6 / DH6", parallel["median_star_over_dh_speedup"], flush=True)
    return {
        "n_seeds": n,
        "initial_phases_rad": phases.tolist(),
        "M": sizes,
        "model": {
            "bins": BINS,
            "dt_ms": DT,
            "deadline_ms": TICKS * DT,
            "tau_E_ms": TAU,
            "tau_I_ms": GABA,
            "tau_read_ms": READ,
            "tau_membrane_ms": MEMBRANE,
            "refractory_ms": REF,
            "leak_mv": LEAK,
            "excitatory_mv": EXC,
            "inhibitory_mv": INH,
            "threshold_mv": THRESHOLD,
            "threshold_half_range_mv": THRESHOLD_SPREAD,
            "reset_mv": RESET,
            "poisson_hz": EXT_RATE,
            "pulse_g": EXT_G,
            "E_gain": J,
            "pv_linear": PV_LINEAR,
            "pv_quad": PV_QUAD,
            "write_ms": WRITE * DT,
            "settle_ms": SETTLE * DT,
            "relay_hold_ms": HOLD * DT,
            "relay_release_ms": RELEASE * DT,
        },
        "design": "Paired external Poisson impulses within M and seed across kinetics and tasks. "
        "Seed 15000+M for A1/A2, 16000 for A3. Unit-DC excitatory filters. "
        "Only the time constant varies. No voltage-dependent magnesium block.",
        "scoring": "Common 20 ms spike EWMA. OFF if peak <10 Hz. Ignition if first harmonic >10 Hz. "
        "Strict requires all item errors <20 deg and harmonics >10 Hz, all buffers OFF "
        "at 2 s. Relay also requires valid source and vacant destination at start. "
        "Drift relative to post-encoding phase among continuously surviving bumps. "
        "Intervals are 95% exact binomial or paired percentile bootstrap (interaction).",
        "criteria": "First tested M passing each criterion, null if unresolved. Median requires "
        "all bumps surviving. Phase90 counts losses as failures. Joint90 also requires "
        ">=90% strict relay and zero OFF ignitions. Continuous90 further requires zero "
        "OFF peak violations and >=90% strict relay with the source OFF throughout "
        "the interval from release at 260 ms to 2 s. Routes85/90 require that minimum "
        "common recall and <15% jammed recall. Ratios use medians of absolute drift.",
        "controller": "A2 highest positive local cue gain per layer, vacancy evidence 0.75. "
        "A3 minimum-depth matchings replanned after lesion. Unreachable targets idle. "
        "Bidirectional held spike patterns replace recurrent E input during overwrite. "
        "Lock is first joint item lock sustained through deadline. Time is the median "
        "among converged trials. Speedup uses paired strict successes with positive lock times.",
        "dc_1s_M64": dc,
        "graphs": FOUR,
        "rows": rows,
        "contrasts": contrasts,
        "critical_M": critical,
        "drift_reduction": ratios,
        "A3": parallel,
    }, traces


# Part B. This circuit has no exchange operation, slot labels, vacancy bits,
# phase decoder in the feedback loop, or access to an A controller.
STEP_MS, PRE, STEPS, KNOTS = 20, 3, 10, 8
SPARSITY, SILENCE = 0.002, 0.1
READ_FLOOR, MIN_SIGNAL = 1.0e-8, 0.15
TRAIN_SEED, TEST_SEED, SELECT_SEED = 17100, 18100, 19100


def unit(angles):
    return torch.stack((angles.cos(), angles.sin()), -1)


def profiles(z, bins=32):
    """Exact synthesis of r(theta)=|z|+z_x cos(theta)+z_y sin(theta)."""
    grid = torch.arange(bins, device=z.device, dtype=z.dtype) * (2 * math.pi / bins)
    return z.norm(dim=-1, keepdim=True) + z @ unit(grid).T


def divisive(h):
    """Radial gain on first harmonic, with the unit circle invariant."""
    return h * torch.rsqrt(0.55 + 0.45 * h.square().sum(-1, keepdim=True))


def wiring(k, free, graph):
    """Rows receive, columns send. Local control limits direct item shortcuts.

    A path remains usable with all spare rings removed. All item-spare
    candidates are allowed in both masks. No designated senders or sinks.
    """
    idx = torch.arange(k + free)
    i, j = idx[:, None], idx[None, :]
    if graph == "all":
        return i != j
    if graph == "local":
        return ((i < free) ^ (j < free)) | ((i >= free) & (j >= free) & ((i - j).abs() == 1))
    raise ValueError(graph)


class LearnedRings(nn.Module):
    """Galerkin ring network with shared, nonnegative anatomical capacities.

    z is the exact continuous first Fourier mode. Applying a scalar to both
    coordinates implements a zero-shift equivariant convolution. Use a
    one-hot rule embedding into gate coefficients on a common smooth clock.
    Every edge and local retention gate has the same temporal basis. No
    scheduled writes, intermediate targets or activity-dependent switches.
    Leading axes are independent models and rule cues.
    """

    def __init__(self, k, free, graph, seeds):
        super().__init__()
        self.k, self.free, self.n, self.seeds = k, free, k + free, seeds
        self.rules = math.factorial(k)
        self.register_buffer("edges", wiring(k, free, graph).float())
        self.register_buffer("eye", torch.eye(self.n))
        clock = torch.linspace(0, KNOTS - 1, STEPS)[:, None] - torch.arange(KNOTS)
        self.register_buffer("clock", (-clock.square()).softmax(-1))
        weights, gates = [], []
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(TRAIN_SEED + seed)
            weights.append(0.42 + 0.07 * torch.randn(self.n, self.n, generator=gen))
            gates.append(0.22 * torch.randn(self.rules, KNOTS, self.n, self.n, generator=gen))
        self.capacity = nn.Parameter(torch.stack(weights).clamp_min_(0.01))
        self.embedding = nn.Parameter(torch.stack(gates) + 1.25 * self.eye)

    def strengths(self):
        return self.capacity.clamp_min(0) * self.edges

    def couplings(self):
        coeff = self.embedding.flatten(-2)
        logits = (self.clock @ coeff).unflatten(-1, (self.n, self.n))
        # Signed effective push-pull influence in the *rate* network.
        # Even negative gates commute with every rotation. L1 acts on
        # physical capacity, independent of sign and duty cycle.
        return logits.tanh() * self.strengths()[:, None, None] + logits.sigmoid() * (1.1 * self.eye)

    def encode(self, phases):
        # [seed, sample, item] -> [seed, rule, ring, sample, xy]
        z = unit(phases.transpose(1, 2))
        z = torch.cat((z.new_zeros(self.seeds, self.free, *z.shape[2:]), z), 1)
        return z[:, None].expand(-1, self.rules, -1, -1, -1)

    def forward(self, phases, alive=None, trace=False):
        z = self.encode(phases)
        if alive is not None:
            z = z * alive
        states = [z] if trace else None
        for _ in range(PRE):
            z = divisive(z)
            if trace:
                states.append(z)
        for coupling in self.couplings().unbind(2):
            # The same scalar mixing operates on all trials and both xy
            # components. Flatten only the columns of this matrix product.
            h = (coupling @ z.flatten(-2)).reshape_as(z)
            z = divisive(h)
            if alive is not None:
                z = z * alive
            if trace:
                states.append(z)
        return torch.stack(states) if trace else z


def targets(k, device):
    order = list(itertools.permutations(range(k)))
    first = 1 if k == 3 else 2
    labels = ["".join(str(i + first) for i in row) for row in order]
    return labels, torch.tensor(order, device=device)


def desired(phases, order):
    # Only the loss and post-hoc evaluator can call this.
    return unit(phases.transpose(1, 2)[:, order])


def objective(model, final, target, silence=0.0, l1=SPARSITY):
    items = final[:, :, model.free :]
    # Phase only, invariant to any positive rescaling above numerical zero.
    cosine = (items * target).sum(-1) / items.norm(dim=-1).clamp_min(READ_FLOOR)
    loss = (1 - cosine).mean((1, 2, 3)) + l1 * model.strengths().sum((1, 2))
    if silence:
        loss = loss + silence * final[:, :, : model.free].square().sum(-1).mean((1, 2, 3))
    return loss


def random_mask(model, batch, probability, gen):
    """One persistent lesion at most per trial, uniformly among spare rings."""
    if not probability:
        return None
    device = model.eye.device
    draw = torch.rand(model.seeds, model.rules, 1, batch, 1, generator=gen, device=device)
    ring = torch.arange(model.n, device=device)[None, None, :, None, None]
    drop = (draw * (model.free / probability)).floor()
    return ((draw >= probability) | (ring != drop)).float()


def train(model, p_drop, silence, updates, batch):
    device = model.eye.device
    gen = torch.Generator(device=device).manual_seed(TRAIN_SEED + 100)
    drop_gen = torch.Generator(device=device).manual_seed(TRAIN_SEED + 200)
    _, order = targets(model.k, device)
    opt = torch.optim.Adam(model.parameters(), lr=0.055)
    log = []
    for i in range(updates):
        if i == int(updates * 0.75):
            opt.param_groups[0]["lr"] = 0.015
        phases = torch.rand(model.seeds, batch, model.k, device=device, generator=gen) * (
            2 * math.pi
        )
        alive = random_mask(model, batch, p_drop, drop_gen)
        opt.zero_grad(set_to_none=True)
        final = model(phases, alive)
        losses = objective(model, final, desired(phases, order), silence)
        losses.sum().backward()
        opt.step()
        with torch.no_grad():
            model.capacity.clamp_(min=0)
        if i in (0, updates // 2, updates - 1):
            log.append(losses.detach())
    return torch.stack(log, -1).cpu().tolist()


def test_phases(model, examples, seed):
    gen = torch.Generator(device=model.eye.device).manual_seed(seed)
    x = torch.rand(1, examples, model.k, generator=gen, device=model.eye.device)
    return (x * (2 * math.pi)).expand(model.seeds, -1, -1)


MID = slice(PRE + 4, PRE + 7)


def interventions(model, examples):
    """Choose the dominant spare using a separate, intact calibration set."""
    masks = {"intact": None}
    if not model.free:
        return masks, [None] * model.seeds
    calibration = model(test_phases(model, examples, SELECT_SEED), trace=True)
    activity = calibration[MID, :, :, : model.free].norm(dim=-1).mean((0, 2, 4))
    dominant = activity.argmax(1)
    ring = torch.arange(model.n, device=activity.device)[None, None, :, None, None]
    masks["dominant_lesion"] = (ring != dominant[:, None, None, None, None]).float()
    if model.free == 2:
        masks["ring0_lesion"] = (ring != 0).float()
        masks["both_lesion"] = (ring >= 2).float()
    return masks, dominant.tolist()


def convergence(hits):
    """Sample zero is the rule onset. -1 means no lock at the deadline."""
    idx = torch.arange(len(hits), device=hits.device).view(-1, *([1] * (hits.ndim - 1)))
    last_miss = torch.where(hits, -1, idx).amax(0)
    return torch.where(hits[-1], (last_miss + 1) * STEP_MS, -1)


def scores(trace, target, free):
    items = trace[PRE:, :, :, free:]
    mag = items.norm(dim=-1)
    cross = items[..., 0] * target[..., 1] - items[..., 1] * target[..., 0]
    dot = (items * target).sum(-1)
    err = torch.atan2(cross.abs(), dot).rad2deg()
    err = torch.where(mag > READ_FLOOR, err, 180.0)
    hit = err < ANGLE
    joint = hit.all(3)
    times = convergence(joint)
    stats = {
        "mae_deg": err[-1].mean((2, 3)),
        "item_accuracy": hit[-1].float().mean((2, 3)),
        "joint_accuracy": joint[-1].float().mean(2),
        "supported_joint_accuracy": (hit[-1] & (mag[-1] > MIN_SIGNAL)).all(2).float().mean(2),
        "signal_coverage": (mag[-1] > MIN_SIGNAL).float().mean((2, 3)),
    }
    if free:
        amp = trace[:, :, :, :free].norm(dim=-1)
        for i in range(free):
            stats[f"free{i}_mid"] = amp[MID, :, :, i].mean((0, 3))
            stats[f"free{i}_peak"] = amp[PRE + 1 : -1, :, :, i].amax(0).mean(-1)
            stats[f"free{i}_readout"] = amp[-1, :, :, i].mean(-1)
        if free == 2:
            stats["simultaneous_mid"] = amp[MID].amin(3).mean((0, 3))
    values = torch.stack(list(stats.values()), -1).cpu().numpy()
    return list(stats), values, times.cpu().numpy()


def weight_metrics(w, free):
    # Spoke mass counts each directed item-spare connection once.
    spoke = w[:free, free:].sum(1) + w[free:, :free].sum(0)
    total = float(w.sum())
    result = {
        "weight_sum": total,
        "item_item_weight": float(w[free:, free:].sum()),
        "spoke_weight": float(spoke.sum()),
        "spoke_fraction": float(spoke.sum()) / total if total else None,
    }
    for i in range(free):
        result[f"w_hub{i}"] = float(spoke[i])
    if free == 2:
        result["hub_balance_index"] = float(spoke.min() / spoke.max()) if spoke.max() else None
    return result


def mean_fields(rows, keys):
    result = {}
    for key in keys:
        data = [r[key] for r in rows if r.get(key) is not None]
        if data:
            result[key] = float(np.mean(data))
    return result


def summarize_status(rows, keys, labels, seeds):
    """Aggregate trials within seed first. Keep each seed in the CSV."""
    overall = mean_fields(rows, keys)
    per_rule = {}
    for label in labels:
        group = [r for r in rows if r["target"] == label]
        per_rule[label] = mean_fields(group, keys + ["t_converge_ms"])
        per_rule[label].setdefault("t_converge_ms", None)
        per_rule[label]["seeds_converged"] = sum(r["n_converged"] > 0 for r in group)
    per_seed = [
        mean_fields(
            [r for r in rows if r["seed"] == TRAIN_SEED + s],
            ["mae_deg", "item_accuracy", "joint_accuracy"],
        )
        for s in range(seeds)
    ]
    sd = {
        key: float(np.std([r[key] for r in per_seed], ddof=1)) if seeds > 1 else None
        for key in per_seed[0]
    }
    effects = {}
    if "321" in labels:
        for metric in ("mae_deg", "joint_accuracy"):
            cycle = (per_rule["231"][metric] + per_rule["312"][metric]) / 2
            effects[f"321_minus_cycles_{metric}"] = per_rule["321"][metric] - cycle
        for name in ("free0_mid", "free0_readout"):
            if name in keys:
                effects[f"321_minus_identity_{name}"] = (
                    per_rule["321"][name] - per_rule["123"][name]
                )
    return {"mean": overall, "across_seed_sd": sd, "by_target": per_rule, "contrasts": effects}


@torch.no_grad()
def evaluate(model, info, examples, log, hero):
    free = model.free
    labels, order = targets(model.k, model.eye.device)
    x = test_phases(model, examples, TEST_SEED)
    target = desired(x, order)
    masks, dominant = interventions(model, min(64, examples))
    capacities = model.strengths().cpu().numpy()
    # Track use as well as anatomy. A learned capacity can have a closed gate.
    used = (model.couplings().abs().mean((1, 2)) * model.edges).cpu().numpy()
    seeds, weights = [], []
    for s, w in enumerate(capacities):
        measures = weight_metrics(w, free)
        measures.update(
            {"effective_" + key: value for key, value in weight_metrics(used[s], free).items()}
        )
        weights.append(measures)
        seeds.append(
            dict(
                seed=TRAIN_SEED + s,
                dominant_ring=dominant[s],
                losses=log[s],
                capacity=w.tolist(),
                mean_abs_gated=used[s].tolist(),
                **measures,
            )
        )
    rows, summaries = [], {}
    for status, mask in masks.items():
        trace = model(x, mask, trace=True)
        keys, values, times = scores(trace, target, free)
        group = []
        for s in range(model.seeds):
            for j, label in enumerate(labels):
                t = times[s, j]
                reached = t[t >= 0]
                group.append(
                    dict(
                        **info,
                        seed=TRAIN_SEED + s,
                        status=status,
                        target=label,
                        dominant_ring=dominant[s],
                        n_trials=examples,
                        **dict(zip(keys, values[s, j].tolist())),
                        n_converged=len(reached),
                        t_converge_ms=median(reached),
                        **weights[s],
                    )
                )
        summaries[status] = summarize_status(group, keys, labels, model.seeds)
        rows.extend(group)
        if free and status in ("intact", "dominant_lesion"):
            for label in ("123", "321") if free == 1 else ("2345", "3254"):
                # Fixed model seed and trial zero, including unsuccessful runs.
                mode = trace[:, 0, labels.index(label), :, 0]
                hero.append((info, status, label, dominant[0], mode.cpu().numpy()))
    return dict(
        **info, seeds=seeds, wiring=mean_fields(weights, list(weights[0])), evaluation=summaries
    ), rows


def learned_traces(hero):
    # Pack variable ring counts with zeros on the right. N disambiguates
    # padding. The first free rings are always the lowest-numbered modes.
    z = np.zeros((len(hero), PRE + STEPS + 1, 6, 2), dtype=np.float32)
    for i, (info, _, _, _, mode) in enumerate(hero):
        z[i, :, : info["N"]] = mode
    return dict(
        bptt_xy=z.astype(np.float16),
        bptt_amplitude=np.linalg.norm(z, axis=-1).astype(np.float16),
        bptt_t_ms=np.arange(-PRE, STEPS + 1) * STEP_MS,
        bptt_status=[h[1] for h in hero],
        bptt_target=[h[2] for h in hero],
        bptt_dominant=[h[3] for h in hero],
        **{"bptt_" + key: [h[0][key] for h in hero] for key in hero[0][0]},
    )


def designs():
    for k, free in ((3, 0), (3, 1), (4, 2)):
        for silence in (0.0, SILENCE) if free else (0.0,):
            for graph in ("all", "local"):
                for p_drop in (0.0, 0.25) if free == 2 else (0.0,):
                    yield {
                        "K": k,
                        "N": k + free,
                        "graph": graph,
                        "p_drop": p_drop,
                        "silence": silence,
                    }


def dropout_contrasts(cells):
    result = []
    for graph, silence in itertools.product(("all", "local"), (0.0, SILENCE)):
        pair = [c for c in cells if c["N"] == 6 and c["graph"] == graph and c["silence"] == silence]
        a, b = pair
        delta = {}
        for metric in ("hub_balance_index", "spoke_fraction", "effective_hub_balance_index"):
            if all(metric in c["wiring"] for c in pair):
                delta[metric] = b["wiring"][metric] - a["wiring"][metric]
        for status in a["evaluation"]:
            x, y = (c["evaluation"][status] for c in pair)
            delta[status + "_joint_accuracy"] = (
                y["mean"]["joint_accuracy"] - x["mean"]["joint_accuracy"]
            )
            before, after = (r["by_target"]["3254"].get("t_converge_ms") for r in (x, y))
            delta[status + "_3254_ms"] = (
                after - before if before is not None and after is not None else None
            )
        result.append({"graph": graph, "silence": silence, "dropout_minus_baseline": delta})
    return result


def run_bptt(device, fast):
    seeds, updates, batch, examples = (1, 16, 8, 12) if fast else (8, 400, 24, 128)
    rows, cells, hero = [], [], []
    for info in designs():
        k, free = info["K"], info["N"] - info["K"]
        model = LearnedRings(k, free, info["graph"], seeds).to(device)
        initial = [weight_metrics(w, free) for w in model.strengths().detach().cpu().numpy()]
        log = train(model, info["p_drop"], info["silence"], updates, batch)
        cell, group = evaluate(model, info, examples, log, hero)
        cell["initial_wiring"] = mean_fields(initial, list(initial[0]))
        rows.extend(group)
        cells.append(cell)
        print(
            "B",
            info,
            "joint",
            round(cell["evaluation"]["intact"]["mean"]["joint_accuracy"], 4),
            flush=True,
        )
    return (
        {
            "n_seeds": seeds,
            "updates": updates,
            "samples_per_rule_update": batch,
            "examples_per_rule": examples,
            "test_seed": TEST_SEED,
            "selection_seed": SELECT_SEED,
            "steps": STEPS,
            "pre_cue_steps": PRE,
            "step_ms": STEP_MS,
            "knots": KNOTS,
            "l1": SPARSITY,
            "read_floor": READ_FLOOR,
            "model": "Exact continuous first mode of nonnegative 1+cos rings. Radial divisive normalization. "
            "One-hot rule embeddings gate signed equivariant influences on a shared smooth clock. "
            "Full BPTT. 20 ms per update is a model time convention.",
            "design": "Independent uniform phases, all permutations on each batch. Identical initialization "
            "and training batches across matched controls. Separate dropout stream. Local allows "
            "a bidirectional item path and all item-spare edges, no spare-spare edges. "
            "Labels are source IDs in destination order, 123 or 2345 is identity.",
            "objective": "Final item circular loss (1-cosine of angular error) plus L1 capacity. "
            "Silence=0 has no spare loss. Ablation adds silence times mean final spare norm "
            "squared. Losses are first, middle, last training minibatches.",
            "evaluation": "Dominant spare selected by mean intact amplitude at 80-120 ms across rules "
            "on disjoint calibration phases. Lesions persist throughout. Accuracy requires "
            "<20 deg. Amplitude <=1e-8 assigned 180 deg. Supported joint accuracy additionally "
            "requires amplitude >0.15 for each item. Signal coverage reports that fraction. Joint means "
            "all items. Time is first sustained joint hit to readout, null on failure, "
            "median of converged trials within seed then mean of available seed medians. "
            "Compare time with coverage. Mid averages 80-120 ms. Peak excludes readout. "
            "Simultaneous mid is mean minimum of both spare amplitudes.",
            "wiring": "Directed item-spare weights summed both ways. Spoke fraction divides by all edges. "
            "Balance is min/max of the two spoke masses, undefined if both zero. Effective "
            "metrics use mean absolute gated weight across rules and steps. Balance alone "
            "cannot establish functional parallel routing.",
            "cells": cells,
            "dropout_contrasts": dropout_contrasts(cells),
        },
        rows,
        learned_traces(hero),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Smoke only. One seed, M=4, A3 double swap only, 16 BPTT updates.",
    )
    args = parser.parse_args()
    device, out = args.device, args.out_dir
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    a, lif = run_lif(device, args.fast)
    split = time.monotonic()
    b, rows, learned = run_bptt(device, args.fast)
    end = time.monotonic()
    e12.write_csv(out / "exp15_lif_nmda_vs_ampa.csv", a["rows"])
    e12.write_csv(out / "exp15_lif_dh6_summary.csv", a["A3"]["rows"])
    e12.write_csv(out / "exp15_bptt_hub_emergence.csv", rows)
    traces = out / "exp15_hero_traces.npz"
    np.savez_compressed(traces, **lif, **learned)
    result = {
        "experiment": 15,
        "fast": args.fast,
        "device": device,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "part_a": a,
        "part_b": b,
        "hero": {
            "file": traces.name,
            "seed_index": 0,
            "trial_index": 0,
            "lif_hz_axes": ["condition", "time", "ring", "bin"],
            "bptt_xy_axes": ["condition", "time", "ring", "x_or_y"],
            "bptt_amplitude_axes": ["condition", "time", "ring"],
            "padding": "Only first N rings valid. First N-K are uncued. Rule onset at 0 ms.",
        },
        "lif_s": round(split - start, 3),
        "bptt_s": round(end - split, 3),
        "elapsed_s": round(time.monotonic() - start, 3),
    }
    path = out / "exp15_lif_bptt_results.json"
    path.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    if path.stat().st_size >= 3_000_000 or traces.stat().st_size >= 2_000_000:
        raise RuntimeError("Experiment output exceeded size budget")
    print(f"Exp 15 finished in {result['elapsed_s']} s on {device}", flush=True)


if __name__ == "__main__":
    main()
