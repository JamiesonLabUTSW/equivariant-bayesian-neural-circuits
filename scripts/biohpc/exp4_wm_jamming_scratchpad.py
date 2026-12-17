#!/usr/bin/env python3
"""Exp 4. Run with --device cuda --out-dir DIR, or --preflight-only on CPU."""

import argparse
import csv
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from exp1_four_ring_wm_lesion import (
    decode_phase_mag,
    make_paired_initial_phases,
    ring_kernel_conv,
    wrap_angle,
)

DT = 0.0005
RATE = 20.0
TARGETS = list(itertools.permutations([1, 2, 3]))
LABELS = ["".join(map(str, p)) for p in TARGETS]
TIMES = np.arange(41) / 20
P3 = ((1, 2), (2, 3))
STAR = ((0, 1), (0, 2), (0, 3))


@dataclass(frozen=True)
class Condition:
    name: str
    edges: tuple
    k: float = 6.0
    empty: bool = False
    h: float = 0.75
    anneal: bool = False

    @property
    def slots(self):
        return (1, 2, 3) if self.edges == P3 else (0, 1, 2, 3)


CONDITIONS = (
    Condition("P3_jammed_kc6", P3),
    Condition("P3_jammed_kc2", P3, k=2.0),
    Condition("P3_evidence_anneal", P3, anneal=True),
    Condition("Star4_empty_hub_buf", STAR, empty=True),
    Condition("Star4_dummy_hub_buf", STAR),
    Condition("C4_empty_buf", ((0, 1), (1, 2), (2, 3), (3, 0)), empty=True),
    Condition("P4_center_empty_buf", ((1, 0), (0, 2), (2, 3)), empty=True),
    Condition("P4_end_empty_buf", ((0, 1), (1, 2), (2, 3)), empty=True),
    Condition("Star4_empty_hub_uncalibrated", STAR, empty=True, h=0.0),
)


def batches(phases):
    """Order is target-major, then seed. Columns always use external item IDs."""
    initial = phases.repeat(6, 1)
    cues = torch.cat([phases[:, list(t)] for t in TARGETS])
    return initial, cues


def gain_scale(cond, cosine):
    if cond.anneal:
        return torch.where(cosine.amin(dim=-1) < 0.5, 1.5, 6.0)
    return cond.k


def exact_chain(cond, phases):
    """Row generators and matrix exponentials in float64. No trajectory sampling."""
    initial, cues = batches(phases.double())
    states = list(itertools.permutations(cond.slots))
    labels = torch.tensor(states, device=phases.device)
    # [6*seeds, permutations, 3 cued sites]
    items = labels[:, -3:]
    cosine = (initial[:, items] - cues[:, None]).cos()
    scores = torch.where(items == 0, cond.h, cosine) if cond.empty else cosine
    potential = scores.sum(-1)
    beta = gain_scale(cond, cosine)
    Q = potential.new_zeros(*potential.shape, len(states))
    rows = torch.arange(len(states), device=phases.device)
    for a, b in cond.edges:
        i, j = cond.slots.index(a), cond.slots.index(b)
        order = list(range(len(cond.slots)))
        order[i], order[j] = j, i
        adjacent = [states.index(tuple(s[k] for k in order)) for s in states]
        Q[:, rows, adjacent] = (RATE / len(cond.edges)) * torch.sigmoid(
            beta * (potential[:, adjacent] - potential)
        )
    Q -= torch.diag_embed(Q.sum(-1))
    if cond.anneal:
        system = Q.transpose(1, 2).clone()
        system[:, -1] = 1.0
        rhs = torch.zeros_like(potential)
        rhs[:, -1] = 1.0
        stationary = torch.linalg.solve(system, rhs.unsqueeze(-1)).squeeze(-1)
    else:
        stationary = (cond.k * potential).softmax(dim=-1)
    step = torch.linalg.matrix_exp(0.05 * Q)
    assert (step.sum(-1) - 1).abs().max() < 1e-10 and step.min() > -1e-12
    assert (stationary[:, None] @ Q).abs().max() < 1e-9 and stationary.min() >= -1e-12
    target_idx = [
        states.index(tuple(([0] if len(cond.slots) == 4 else []) + list(t)))
        for t in TARGETS
    ]
    target_idx = torch.tensor(target_idx, device=phases.device).repeat_interleave(
        len(phases)
    )
    trial = torch.arange(len(initial), device=phases.device)
    dist = torch.zeros_like(potential)
    dist[:, states.index(cond.slots)] = 1.0
    curves = []
    for k in range(len(TIMES)):
        curves.append(dist[trial, target_idx])
        if k + 1 < len(TIMES):
            dist = (dist[:, None] @ step).squeeze(1)
    return (
        torch.stack(curves, -1).reshape(6, len(phases), -1).cpu().numpy(),
        stationary[trial, target_idx].reshape(6, -1).cpu().numpy(),
    )


class Rings:
    """Each locked source owns one outgoing 128-unit relay until its edge releases."""

    def __init__(self, angles, eta, vacant=None):
        self.device = angles.device
        self.theta = torch.linspace(0, 2 * math.pi, 129, device=self.device)[:-1]
        self.c, self.s = self.theta.cos(), self.theta.sin()
        self.u = angles.new_full((*angles.shape, 128), -2.5)
        self.p = angles.new_full((*angles.shape, 1), 0.15)
        self.noise = eta * math.sqrt(2 * DT / 0.010)
        write = 4 * (self.theta - angles[..., None]).cos()
        if vacant is not None:
            write[:, vacant] = 0
        for k in range(300):
            r = self.u.sigmoid()
            self.integrate(r, r, self.p, write if k < 200 else 0.0)
        # Prepare an actually silent initial slot at release. No subsequent clamps.
        if vacant is not None:
            self.u[:, vacant] = -20.0
            self.p[:, vacant] = 0.0
        self.rel = torch.zeros_like(self.u)
        self.timer = torch.zeros_like(angles, dtype=torch.long)
        self.peer = (
            torch.arange(angles.shape[1], device=self.device)
            .expand_as(self.timer)
            .clone()
        )
        self.batch = torch.arange(len(angles), device=self.device)

    def integrate(self, r, source, inhibition, current=0.0):
        drive = 12 * (ring_kernel_conv(source, self.c, self.s) - inhibition)
        self.u += (-self.u + drive + current) * (
            DT / 0.010
        ) + self.noise * torch.randn_like(r)
        self.p += (r.mean(-1, keepdim=True) - self.p) * (DT / 0.002)

    def start(self, trial, i, j):
        for src, dst in ((i, j), (j, i)):
            self.peer[trial, src] = dst
            self.timer[trial, src] = 140
            self.rel[trial, src] = 0

    def advance(self, r):
        timer = self.timer[..., None]
        overwrite = (timer <= 100) & (timer > 30)
        self.rel = torch.where(
            timer > 100,
            self.rel + 0.1 * (r - self.rel),
            torch.where(overwrite, self.rel * math.exp(-DT / 0.250), self.rel),
        )
        incoming = self.rel[self.batch[:, None], self.peer]
        source = torch.where(overwrite, incoming, r)
        self.integrate(
            r, source, torch.where(overwrite, source.mean(-1, keepdim=True), self.p)
        )
        self.timer.sub_(1).clamp_min_(0)

    def read(self):
        return decode_phase_mag(self.u.sigmoid(), self.c, self.s)


def transfer_check(device, eta):
    torch.manual_seed(431)
    angles = torch.rand(100, 2, device=device) * (2 * math.pi)
    rings = Rings(angles, eta, vacant=0)
    _, amps = rings.read()
    valid_start = (amps[:, 0] < 0.10) & (amps[:, 1] > 0.15)
    rings.start(rings.batch, 0, 1)
    out = {}
    for k in range(1, 341):
        rings.advance(rings.u.sigmoid())
        if k in (140, 340):
            phase, amp = rings.read()
            err = wrap_angle(phase[:, 0] - angles[:, 1]).abs().rad2deg()
            ok = valid_start & (amp[:, 1] < 0.08) & (amp[:, 0] > 0.15) & (err < 20)
            out[str(round(1000 * DT * k)) + "ms"] = {
                "passed": int(ok.sum()),
                "trials": 100,
                "source_amp_median": float(amp[:, 1].median()),
                "dest_amp_median": float(amp[:, 0].median()),
                "error_p95_deg": float(err.quantile(0.95)),
            }
    return out


def swap_gain(cond, phase, magnitude, cue, cue_mask, trial, i, j):
    """Local change in normalized cue evidence for the proposed edge."""

    def score(site, source):
        value = (phase[trial, source] - cue[trial, site]).cos()
        if cond.empty:
            value = torch.where(magnitude[trial, source] < 0.10, cond.h, value)
        return value * cue_mask[site]

    return score(i, j) + score(j, i) - score(i, i) - score(j, j)


def physical(cond, phases, eta, seed, hero_path=None):
    torch.manual_seed(seed)
    initial, cued = batches(phases)
    rings = Rings(initial[:, list(cond.slots)], eta, vacant=0 if cond.empty else None)
    # Uncued site's angle is immaterial. Its score is identically zero.
    cue = (
        torch.cat((torch.zeros_like(cued[:, :1]), cued), 1)
        if len(cond.slots) == 4
        else cued
    )
    cue_mask = torch.tensor([a != 0 for a in cond.slots], device=phases.device)
    edges = torch.tensor(
        [(cond.slots.index(a), cond.slots.index(b)) for a, b in cond.edges],
        device=phases.device,
    )
    B = len(initial)
    # Independent Bernoulli proposals per edge as in Exp 1, ordered by edge for ties.
    # Precompute sparse (tick, trial, edge) requests to avoid a GPU sync at every edge.
    rng = np.random.default_rng(seed)
    ticks, trials, edge_ids = np.nonzero(
        rng.random((4000, B, len(edges)), dtype=np.float32) < RATE * DT / len(edges)
    )
    # Process simultaneous requests per distinct edge, retaining edge priority.
    order = np.lexsort((edge_ids, ticks))
    ticks, trials, edge_ids = ticks[order], trials[order], edge_ids[order]
    groups = (
        np.split(
            np.arange(len(ticks)),
            np.flatnonzero((np.diff(ticks) != 0) | (np.diff(edge_ids) != 0)) + 1,
        )
        if len(ticks)
        else []
    )
    proposals = [[] for _ in range(4000)]
    trial_ids = torch.as_tensor(trials, device=phases.device)
    uniforms = torch.rand(len(ticks), device=phases.device)
    for g in groups:
        s = slice(g[0], g[-1] + 1)
        proposals[ticks[g[0]]].append((edge_ids[g[0]], trial_ids[s], uniforms[s]))
    local_edges = edges.tolist()
    accepted = torch.zeros((), device=phases.device, dtype=torch.long)
    if hero_path:
        # Each star trial can accept at most one edge per tick. Keep the entire
        # 321 batch until selection, including failures, at 5 ms resolution.
        events = torch.zeros((4000, B), device=phases.device, dtype=torch.int8)
        frames = []
    curves, cue_curves, vacancy_curves = [], [], []
    for tick in range(4001):
        r = rings.u.sigmoid()
        ph, mag = decode_phase_mag(r, rings.c, rings.s)
        if hero_path and tick % 10 == 0:
            frames.append(r[-len(phases) :].clone())
        if tick % 100 == 0:
            correct = (
                (wrap_angle(ph[:, -3:] - cued).abs() < math.radians(20))
                & (mag[:, -3:] > 0.15)
            ).all(-1)
            vacancy = mag < 0.10
            full = correct & vacancy[:, 0] if cond.empty else correct
            curves.append(full)
            cue_curves.append(correct)
            if cond.empty:
                vacancy_curves.append((vacancy.sum(-1) == 1).float().mean())
        if tick == 4000:
            break
        scale = gain_scale(cond, (ph[:, -3:] - cued).cos())
        for eid, trial, uniform in proposals[tick]:
            i, j = local_edges[eid]

            delta = swap_gain(cond, ph, mag, cue, cue_mask, trial, i, j)
            beta = scale[trial] if cond.anneal else scale
            ok = (
                (rings.timer[trial, i] == 0)
                & (rings.timer[trial, j] == 0)
                & (uniform < torch.sigmoid(beta * delta))
            )
            # Avoid a variable-size CUDA nonzero/synchronization in the inner loop.
            for src, dst in ((i, j), (j, i)):
                rings.timer[trial, src] = torch.where(ok, 140, rings.timer[trial, src])
                rings.peer[trial, src] = torch.where(ok, dst, rings.peer[trial, src])
                rings.rel[trial, src] = torch.where(
                    ok[:, None], 0.0, rings.rel[trial, src]
                )
            accepted += ok.sum()
            if hero_path:
                events[tick, trial] = torch.where(ok, int(eid + 1), events[tick, trial])
        rings.advance(r)

    def array(samples):
        return torch.stack(samples, -1).reshape(6, len(phases), -1).cpu().numpy()

    diagnostics = {
        "proposed_per_trial": len(ticks) / B,
        "accepted_per_trial": float(accepted) / B,
    }
    if vacancy_curves:
        diagnostics["one_vacancy_fraction_by_time"] = torch.stack(
            vacancy_curves
        ).tolist()
    if hero_path:
        diagnostics["hero"] = save_hero(
            hero_path,
            phases,
            torch.stack(frames),
            events[:, -len(phases) :],
            rings,
            eta,
        )
    return array(curves), array(cue_curves), diagnostics


def save_hero(path, phases, frames, events, rings, eta):
    """Select a completed 03,01,03 sequence. Verify all four states from rates."""
    ph, mag = decode_phase_mag(frames, rings.c, rings.s)
    ph, mag, events = (x.cpu().numpy() for x in (ph, mag, events))
    angles = phases.cpu().numpy()
    route = np.array([[0, 1, 2, 3], [3, 1, 2, 0], [1, 3, 2, 0], [0, 3, 2, 1]])
    best = None
    verified_count = 0
    for seed in range(len(phases)):
        starts = np.flatnonzero(events[:, seed])
        leaves = events[starts, seed]  # 1,2,3 coincide with leaf IDs
        for n in range(len(starts) - 2):
            if list(leaves[n : n + 3]) != [3, 1, 3] or starts[n + 2] + 140 > 4000:
                continue
            # Last sampled frame before first copy; first frame after each settle.
            ix = np.r_[starts[n] // 10, (starts[n : n + 3] + 149) // 10]
            ix = np.minimum(ix, 400)
            error = np.abs(np.angle(np.exp(1j * (ph[ix, seed] - angles[seed, route]))))
            ok = np.where(
                route == 0,
                mag[ix, seed] < 0.10,
                (mag[ix, seed] > 0.15) & (error < math.radians(20)),
            )
            verified_count += int(ok.all())
            score = int(ok.sum())
            if best is None or score > best[0]:
                best = (score, seed, starts[n : n + 3], ix, ok)
    if best is None:
        seed, starts, ix, ok = (
            0,
            np.array([], int),
            np.array([], int),
            np.zeros((0, 4), bool),
        )
    else:
        _, seed, starts, ix, ok = best
    status = (
        "verified_route"
        if verified_count
        else "attempted_route"
        if best is not None
        else "no_completed_route"
    )
    # A separate positive-control intervention schedules the three legal edges
    # at the earliest possible times. It never contributes to stochastic recall.
    torch.manual_seed(68021)
    control = Rings(phases[seed : seed + 1], eta, vacant=0)
    scripted = [control.u.sigmoid()[0]]
    for leaf in (3, 1, 3):
        control.start(control.batch, 0, leaf)
        for k in range(140):
            control.advance(control.u.sigmoid())
            if k % 10 == 9:
                scripted.append(control.u.sigmoid()[0])
    scripted = torch.stack(scripted)
    sphase, samp = decode_phase_mag(scripted[::14], rings.c, rings.s)
    delta = wrap_angle(
        sphase - phases[seed, torch.as_tensor(route, device=rings.device)]
    )
    socc = torch.as_tensor(route != 0, device=rings.device)
    sok = torch.where(socc, (samp > 0.15) & (delta.abs().rad2deg() < 20), samp < 0.10)
    np.savez_compressed(
        path,
        ring_r=frames[:, seed].cpu().numpy(),
        t=np.arange(401) * 0.005,
        ring_phase=ph[:, seed],
        ring_mag=mag[:, seed],
        init_phases=angles[seed],
        target=np.array([0, 3, 2, 1]),
        expected_states=route,
        eta=eta,
        seed_index=seed,
        accepted_ticks=np.flatnonzero(events[:, seed]),
        accepted_leaves=events[events[:, seed] != 0, seed],
        selected_start_ticks=starts,
        checkpoint_frames=ix,
        checkpoint_ok=ok,
        dt=DT,
        status=status,
        scripted_t=np.arange(43) * 0.005,
        scripted_ring_r=scripted.cpu().numpy(),
        scripted_leaves=[3, 1, 3],
        scripted_checkpoint_ok=sok.cpu().numpy(),
    )
    return {
        "status": status,
        "seed_index": seed,
        "verified_sequences": verified_count,
        "checkpoint_ok": ok.tolist(),
        "scripted_checkpoint_ok": sok.tolist(),
    }


def algebra_checks(device):
    """Small explicit witnesses for the path, ceiling, instability, and directed foil."""

    def vec(a):
        return torch.tensor(a, dtype=torch.float64, device=device)

    # Outer items separated by 45 degrees. The middle item bisects the long arc.
    phases = vec([[90, -22.5, 180, 22.5]]).deg2rad()
    x = math.cos(math.pi / 4)
    path = torch.tensor(
        [[0, 1, 2, 3], [3, 1, 2, 0], [1, 3, 2, 0], [0, 3, 2, 1]], device=device
    )
    cosine = (phases[0, path[:, 1:]] - phases[0, [3, 2, 1]]).cos()
    for h in (0.0, 0.5, 0.75, 1.0):
        scores = torch.where(path[:, 1:] == 0, h, cosine).sum(-1)
        torch.testing.assert_close(scores, vec([1 + 2 * x, 1 + x + h, 2 + h, 3]))
    # Dummy at 90 degrees, desired item 1 at -22.5 degrees.
    hd = math.cos(math.radians(112.5))
    torch.testing.assert_close(cosine.sum(-1), vec([1 + 2 * x, 1 + x + hd, 2 + hd, 3]))
    d = -2 * math.cos(math.pi / 8) - x - 1
    bound = -math.expm1(-2 * RATE / (1 + math.exp(-1.5 * d)))
    hot, _ = exact_chain(CONDITIONS[2], phases)
    buf, _ = exact_chain(CONDITIONS[3], phases)
    assert hot[-1, 0, -1] <= bound < buf[-1, 0, -1]
    warm = vec([[90, -37.5, 180, 37.5]]).deg2rad()
    d_warm = -2 * math.cos(math.radians(37.5)) - math.cos(math.radians(75)) - 1
    warm_bound = -math.expm1(-2 * RATE / (1 + math.exp(-1.5 * d_warm)))
    warm_values = [
        float(exact_chain(cond, warm)[0][-1, 0, -1]) for cond in CONDITIONS[2:5]
    ]
    assert warm_values[0] < warm_bound < warm_values[1] < warm_values[2]
    # Nearly perfect P3 alignment at equilibrium can exceed buffer alignment.
    equilateral = vec([[60, 0, 120, 240]]).deg2rad()
    _, peq = exact_chain(CONDITIONS[2], equilateral)
    _, beq = exact_chain(CONDITIONS[3], equilateral)
    assert peq[-1, 0] > beq[-1, 0]
    # Clockwise-only three-site rotation. Two disjoint parity orbits on S3.
    states = list(itertools.permutations([1, 2, 3]))
    Q = -RATE * torch.eye(6, dtype=torch.float64, device=device)
    for i, s in enumerate(states):
        Q[i, states.index(s[1:] + s[:1])] = RATE
    rot = torch.linalg.matrix_exp(2 * Q)[0]
    assert rot[-1] == 0 and ((vec([1 / 6] * 6) @ Q).abs().max() < 1e-12)
    theta = torch.arange(128, device=device, dtype=torch.float64) * 2 * math.pi / 128
    u = 1e-5 * theta.cos()
    r = u.sigmoid()
    unext = u + 0.05 * (-u + 12 * (ring_kernel_conv(r, theta.cos(), theta.sin()) - 0.5))
    multiplier = float((unext * theta.cos()).sum() / (u * theta.cos()).sum())
    assert abs(multiplier - 1.025) < 1e-9
    return {
        "linear_euler_multiplier": multiplier,
        "hot_P3_exit_bound": bound,
        "witness_321_2s_anneal": float(hot[-1, 0, -1]),
        "witness_321_2s_star": float(buf[-1, 0, -1]),
        "heated_75deg_bound": warm_bound,
        "heated_75deg_anneal_star_dummy": warm_values,
        "equilateral_stationary_anneal": float(peq[-1, 0]),
        "equilateral_stationary_star": float(beq[-1, 0]),
        "rotation_2s": rot.tolist(),
    }


def estimate(sample, boot):
    means = sample[boot].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(sample.mean()), "lo": float(lo), "hi": float(hi)}


def index(final):
    cycles = final[[LABELS.index("231"), LABELS.index("312")]]
    return cycles.mean(axis=0, dtype=np.float64) - final[LABELS.index("321")]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-seeds", type=int, default=64)
    p.add_argument("--preflight-only", action="store_true")
    a = p.parse_args()
    if a.n_seeds < 1 or (not a.preflight_only and a.out_dir is None):
        p.error("need positive --n-seeds and an --out-dir for a full run")
    device = torch.device(a.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    tic = time.monotonic()
    result = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "n_seeds": a.n_seeds,
        "phase_seed": 2026,
        "dt": DT,
        "total_rate": RATE,
        "T": 2.0,
        "algebra": algebra_checks(device),
        "preflight": {str(e): transfer_check(device, e) for e in (0.05, 0.15)},
    }
    print(json.dumps(result, indent=2), flush=True)
    for e, check in result["preflight"].items():
        if check["70ms"]["passed"] < 95:
            raise RuntimeError(f"eta={e}: immediate physical transfer failed: {check}")
    if a.preflight_only:
        return
    out = a.out_dir
    out.mkdir(exist_ok=True, parents=True)
    phases = make_paired_initial_phases(a.n_seeds, device, seed=2026)
    result["initial_phases_rad"] = phases.tolist()
    result["target_order"] = LABELS
    result["bootstrap"] = {"replicates": 2000, "rng_seed": 777, "unit": "phase seed"}
    boot = np.random.default_rng(777).integers(a.n_seeds, size=(2000, a.n_seeds))
    weights = np.stack([np.bincount(b, minlength=a.n_seeds) for b in boot]) / a.n_seeds
    result["conditions"] = []
    target_rows, curve_rows = [], []
    baseline = {}
    for cond in CONDITIONS:
        ctmc, stationary = exact_chain(cond, phases)
        for j, eta in enumerate((0.05, 0.15)):
            # Shared phase seeds and common RNG streams for same-shaped arms.
            hero = (
                out / "exp4_hero_rasters.npz"
                if cond == CONDITIONS[3] and j == 0
                else None
            )
            neu, cue_only, diagnostics = physical(cond, phases, eta, 40100 + j, hero)
            meta = {"condition": cond.name, "eta": eta}
            summary = dict(
                **meta,
                edges=cond.edges,
                kappa_cold=cond.k,
                c_empty=cond.h if cond.empty else None,
                kappa_hot=1.5 if cond.anneal else None,
                **diagnostics,
            )
            for model, curve in (
                ("neural", neu),
                ("ctmc", ctmc),
                ("neural_cued_only", cue_only),
            ):
                final = curve[:, :, -1]
                inv = index(final)
                if cond == CONDITIONS[0]:
                    baseline[model, j] = inv
                summary[model] = {
                    "recall": estimate(final.mean(0), boot),
                    "inversion": estimate(inv, boot),
                    "inversion_minus_P3_kc6": estimate(inv - baseline[model, j], boot),
                    "final_by_target_seed": final.tolist(),
                }
                by_target = dict(zip(LABELS, final.mean(axis=1), strict=True))
                np.testing.assert_allclose(
                    inv.mean(),
                    (by_target["231"] + by_target["312"]) / 2 - by_target["321"],
                    atol=1e-14,
                )
                for n, target in enumerate(LABELS):
                    lo, hi = np.quantile(weights @ curve[n], [0.025, 0.975], axis=0)
                    target_rows.append(
                        dict(
                            **meta,
                            model=model,
                            target=target,
                            **estimate(final[n], boot),
                            stationary_target=float(stationary[n].mean())
                            if model == "ctmc"
                            else "",
                        )
                    )
                    for t, when in enumerate(TIMES):
                        curve_rows.append(
                            dict(
                                **meta,
                                model=model,
                                target=target,
                                time_s=when,
                                recall=float(curve[n, :, t].mean()),
                                lo=float(lo[t]),
                                hi=float(hi[t]),
                            )
                        )
            # Angle stratification of the prespecified 321 contrast.
            acute = ((phases[:, 1] - phases[:, 3]).cos() > 0).cpu().numpy()
            summary["321_by_outer_separation"] = {
                k: {
                    "n": int(mask.sum()),
                    "neural": float(neu[-1, mask, -1].mean()),
                    "ctmc": float(ctmc[-1, mask, -1].mean()),
                }
                for k, mask in (("under_90_deg", acute), ("at_least_90_deg", ~acute))
                if mask.any()
            }
            result["conditions"].append(summary)
            print(
                cond.name,
                eta,
                "neural recall",
                summary["neural"]["recall"],
                "inversion",
                summary["neural"]["inversion"],
                flush=True,
            )
    result["elapsed_s"] = round(time.monotonic() - tic, 2)
    write_csv(out / "exp4_per_target.csv", target_rows)
    write_csv(out / "exp4_recall_curves.csv", curve_rows)
    (out / "exp4_jamming_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
