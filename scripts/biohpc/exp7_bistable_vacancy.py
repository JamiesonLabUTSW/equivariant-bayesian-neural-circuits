#!/usr/bin/env python3
"""Exp 7: paired physical OFF/BUMP vacancy and common-neighbor experiment.

Run beside exp1_four_ring_wm_lesion.py and exp4_wm_jamming_scratchpad.py:
  python3 exp7_bistable_vacancy.py --device cuda --out-dir results/exp7
  python3 exp7_bistable_vacancy.py --device cpu --smoke --out-dir /tmp/exp7
  python3 exp7_bistable_vacancy.py --preflight-only

Only local cue evidence uses decoded phases. Every transfer, including clearing,
uses the bidirectional rate relays from Exp 4. No occupancy bits or phase resets.

Each policy crosses both dynamics, five graphs, six targets and two noise
levels. exp4_fixed_k6 isolates the change in dynamics. The separate exploratory
vacancy_gain intervention tests whether a retained vacancy repeatedly leaves
the hub under fixed gain. It uses the same local rule for both models.
"""

import argparse
import csv
import itertools
import json
import math
import time
from functools import cache
from pathlib import Path

import exp4_wm_jamming_scratchpad as exp4
import numpy as np
import torch
from exp1_four_ring_wm_lesion import (
    decode_phase_mag,
    make_paired_initial_phases,
    wrap_angle,
)

DT, RATE, LABELS = exp4.DT, exp4.RATE, exp4.LABELS
N, TAU, STEPS = 128, 0.010, 4000
ETAS = (0.05, 0.15)
PHASE_SEED, TRIAL_SEED, PREFLIGHT_SEED = 2026, 40100, 431
OFF_THRESH, BUMP_THRESH, ANGLE_THRESH = 0.10, 0.15, math.radians(20)
SUPER, BISTABLE = "supercritical_exp4", "subcritical_bistable"
FIXED, CALIBRATED = "exp4_fixed_k6", "vacancy_gain"
P3, STAR, CYCLE, CENTER, END = (
    "P3_jammed_kc6",
    "Star4_empty_hub_buf",
    "C4_empty_buf",
    "P4_center_empty_buf",
    "P4_end_empty_buf",
)
CONDITIONS = {c.name: c for c in exp4.CONDITIONS if c.name in (P3, STAR, CYCLE, CENTER, END)}

# Section 2.1, with a finite ring on which the amplitude reduction is exact.
# Let x=[u]+, r=x²/(D0 + L <x> + Q <x²>) and use the effective kernel
# W(1+1.5 cos) = 1.5 W (1+cos) - 0.5 W (uniform inhibitory feedback).
# At OFF the entire recurrent map is O(||u||²), hence all Euler multipliers
# are 1-dt/tau = .95. This is local deterministic stability. Gaussian noise
# is unbounded, so survival under noise is a separate, finite-horizon test.
#
# On u=A(1+cos(theta-phi)), <x>=A, <x²>=1.5 A², <x² cos(theta-phi)>=A²
# for EVERY phi by discrete orthogonality. The kernel returns this same shape:
# tau A' = -A + J A²/(1+B A+C A²), (J,B,C)=(1.5W,L,1.5Q)/D0.
# J > B + 2 sqrt(C) gives two positive roots. At either root the RHS slope
# is (1-C A²)/(1+B A+C A²). Here A-=2 repels and A+=8 attracts.
#
# Transverse stability: nonzero harmonics above 1 receive only leak. In the
# remaining subspace u=m+R cos, q=R/m, the recurrent output ratio is
# 1.5 q/(1+q²/2), with derivative 1/3 at q=1. Rectification at a trough
# affects the squared numerator only at second order and the common PV
# denominator cancels in the ratio. Thus the shape multiplier is 1-2dt/(3tau)
# and radial multiplier .975. The bump manifold is strictly attracting
# transversely. Phase is necessarily neutral on a rotation-equivariant ring.
D0, LINEAR, QUADRATIC, WEIGHT = 48.0, 6.0, 2.0, 24.0


def pv_rate(u, linear=LINEAR):
    x = u.relu()
    sq = x.square()
    return sq / (D0 + linear * x.mean(-1, True) + QUADRATIC * sq.mean(-1, True))


def recurrence(r, c, s):
    first = (r * c).mean(-1, True) * c + (r * s).mean(-1, True) * s
    return WEIGHT * (r.mean(-1, True) + 1.5 * first)


class SupercriticalRings(exp4.Rings):
    def rates(self):
        return self.u.sigmoid()


class BistableRings(exp4.Rings):
    """Keep Exp 4's lock, relay, decay and overwrite code, change local dynamics."""

    def __init__(self, angles, eta, vacant=None, linear=LINEAR):
        self.device = angles.device
        self.linear = linear
        self.theta = torch.linspace(0, 2 * math.pi, N + 1, device=self.device)[:-1]
        self.c, self.s = self.theta.cos(), self.theta.sin()
        self.u = angles.new_zeros((*angles.shape, N))
        self.noise = eta * math.sqrt(2 * DT / TAU)
        self.p = 0.0  # unused additive pool argument in the Exp 4 relay interface
        write = 4 * (self.theta - angles[..., None]).cos()
        if vacant is not None:
            write[:, vacant] = 0
        # No clamp, even during encoding. The silent ring gets full noise.
        for k in range(300):
            r = self.rates()
            self.integrate(r, r, self.p, write if k < 200 else 0.0)
        self.rel = torch.zeros_like(self.u)
        self.timer = torch.zeros_like(angles, dtype=torch.long)
        self.peer = torch.arange(angles.shape[1], device=self.device).expand_as(self.timer).clone()
        self.batch = torch.arange(len(angles), device=self.device)

    def rates(self):
        return pv_rate(self.u, self.linear)

    def read(self):
        return decode_phase_mag(self.rates(), self.c, self.s)

    def integrate(self, r, source, inhibition, current=0.0):
        # During overwrite each ring's self-drive is actively disconnected.
        # Exact noiseless move from (8,0) on the bump manifold: after copy
        # the forward relay holds (1-.9**40) times the original rates. The
        # silent reverse relay clears the source. With q=.95, d=exp(-dt/.250),
        # the 70 overwrite steps give source amplitude 8 q**70 = .221 < 2
        # and destination 8 (1-.9**40) (1-q) sum_{k=1..70} q**(70-k) d**k
        # = 6.897 > 2. Self-recurrence thus returns each to the correct
        # basin without a forced reset or knowledge of which slot is empty.
        drive = recurrence(source, self.c, self.s)
        self.u += (drive - self.u + current) * (DT / TAU) + self.noise * torch.randn_like(r)


RINGS = {SUPER: SupercriticalRings, BISTABLE: BistableRings}


def stability_sweep():
    """Bracket the fold with deterministic free runs of the 128-unit system."""
    theta = torch.arange(N, dtype=torch.float64) * (2 * math.pi / N)
    c, s = theta.cos(), theta.sin()
    j, c2 = 1.5 * WEIGHT / D0, 1.5 * QUADRATIC / D0
    fold = D0 * (j - 2 * math.sqrt(c2))
    linear = torch.tensor([LINEAR, fold, fold + 2], dtype=torch.float64)[:, None]
    # A free run from the same bump at each L. Include the fold itself,
    # where recovery from above is slow and the root is only semistable.
    u = (8 * (1 + (theta - 0.37).cos())).expand(len(linear), -1).clone()
    for _ in range(STEPS):
        u += (recurrence(pv_rate(u, linear), c, s) - u) * (DT / TAU)
    rows = []
    for coeff, amp in zip(linear.flatten().tolist(), u.mean(-1).tolist()):
        b = coeff / D0
        gap = j - b
        roots = []
        if gap >= 2 * math.sqrt(c2):
            delta = math.sqrt(gap**2 - 4 * c2)
            roots = [(gap - delta) / (2 * c2), (gap + delta) / (2 * c2)]
        rows.append({"linear": coeff, "B": b, "roots": roots, "mean_u_2s": amp})
    return {
        "D0": D0,
        "linear": LINEAR,
        "quadratic": QUADRATIC,
        "weight": WEIGHT,
        "J": j,
        "B": LINEAR / D0,
        "C": c2,
        "linear_fold": fold,
        "off_multiplier": 1 - DT / TAU,
        "shape_multiplier": 1 - 2 * DT / (3 * TAU),
        "deterministic_sweep": rows,
    }


def isolated_checks(model, eta, device):
    """Four uncoupled slots except for a single forced 2 -> 3 relay exchange."""
    torch.manual_seed(PREFLIGHT_SEED)
    angles = torch.rand(100, 4, device=device) * (2 * math.pi)
    rings = RINGS[model](angles, eta, vacant=[0, 3])
    r = rings.rates()
    phase0, mag0 = decode_phase_mag(r, rings.c, rings.s)
    valid = (r[:, 3].amax(-1) < OFF_THRESH) & (mag0[:, 2] > BUMP_THRESH)
    valid &= wrap_angle(phase0[:, 2] - angles[:, 2]).abs() < ANGLE_THRESH
    rings.start(rings.batch, 2, 3)
    off_peak, min_amp = r[:, 0].amax(-1), mag0[:, 1]
    source_peak = torch.zeros_like(off_peak)
    arrived_throughout = valid.clone()
    checks = {}
    for tick in range(1, STEPS + 1):
        rings.advance(r)
        r = rings.rates()
        ph, amp = decode_phase_mag(r, rings.c, rings.s)
        off_peak = torch.maximum(off_peak, r[:, 0].amax(-1))
        min_amp = torch.minimum(min_amp, amp[:, 1])
        if tick < 140:
            continue
        peak = r[:, 2].amax(-1)
        source_peak = torch.maximum(source_peak, peak)
        err = wrap_angle(ph[:, 3] - angles[:, 2]).abs()
        arrived = valid & (amp[:, 3] > BUMP_THRESH) & (err < ANGLE_THRESH)
        arrived_throughout &= arrived
        if tick in (140, 340, STEPS):
            checks[f"{round(tick * DT * 1000)}ms"] = {
                "arrived": int(arrived.sum()),
                "source_vacant": int((peak < OFF_THRESH).sum()),
                "passed": int((arrived & (peak < OFF_THRESH)).sum()),
                "source_amp_median": float(amp[:, 2].quantile(0.5)),
                "source_peak_median": float(peak.quantile(0.5)),
                "error_p95_deg": float(err.rad2deg().quantile(0.95)),
            }
    drift = wrap_angle(ph[:, 1] - phase0[:, 1]).abs().rad2deg()
    conserved = valid & (source_peak < OFF_THRESH)
    return {
        "trials": len(angles),
        "off_violations": int((off_peak >= OFF_THRESH).sum()),
        "off_max_rate": float(off_peak.max()),
        "bump_survived": int((min_amp > BUMP_THRESH).sum()),
        "bump_median_drift_deg": float(drift.quantile(0.5)),
        "bump_p95_drift_deg": float(drift.quantile(0.95)),
        "move": checks,
        "source_vacant_throughout": int(conserved.sum()),
        "move_passed_throughout": int((conserved & arrived_throughout).sum()),
        "source_max_rate_since_70ms": float(source_peak.max()),
    }


def preflight(device):
    results = {}
    for model in RINGS:
        results[model] = {}
        for eta in ETAS:
            check = isolated_checks(model, eta, device)
            results[model][str(eta)] = check
            print(model, eta, json.dumps(check, allow_nan=False), flush=True)
            if model == BISTABLE and not (
                check["off_violations"] == 0
                and check["bump_survived"] == 100
                and check["bump_median_drift_deg"] < 5
                and all(m["passed"] == 100 for m in check["move"].values())
                and check["source_vacant_throughout"] > 95
                and check["move_passed_throughout"] > 95
            ):
                raise RuntimeError(f"OFF/BUMP preflight failed at eta={eta}: {check}")
    return results


def route_checks(cond, phases):
    """Certificates for a three-exchange route via a common vacant neighbor.

    For transposition (i,j), swap 0i, 0j, 0i. The middle swap is occupied
    against occupied. With x=cos(phi_i-phi_j), the four potentials are
    1+2x, 1+x+h, 2+h, 3. Thus max x <= cos(45 deg) < h=.75 < 1 makes
    each step strictly uphill. A common neighbor is necessary and sufficient
    for THIS word, and adjacency to all leaves for all three such words.
    This does not rule out direct edges, longer paths or downhill proposals.
    """
    neighbors = {a + b for a, b in cond.edges if 0 in (a, b)}
    routes = {}
    for i, j in itertools.combinations((1, 2, 3), 2):
        if not {i, j} <= neighbors:
            continue
        target = [0, 1, 2, 3]
        target[i], target[j] = j, i
        state = [0, 1, 2, 3]
        path = [state.copy()]
        for site in (i, j, i):
            state[0], state[site] = state[site], state[0]
            path.append(state.copy())
        if state != target:
            raise RuntimeError("invalid transposition")
        items = torch.tensor(path, device=phases.device)[:, 1:]
        cosine = (phases[:, items] - phases[:, None, target[1:]]).cos()
        scores = torch.where(items == 0, cond.h, cosine).sum(-1)
        x = (phases[:, i] - phases[:, j]).cos()
        expected = torch.stack(
            [1 + 2 * x, 1 + x + cond.h, torch.full_like(x, 2 + cond.h), torch.full_like(x, 3)], 1
        )
        torch.testing.assert_close(scores, expected)
        gains = scores.diff(dim=1)
        if not (gains > 0).all():
            raise RuntimeError("non-monotone common-neighbor route")
        routes["".join(map(str, target[1:]))] = {
            "states": path,
            "min_gains": gains.amin(0).tolist(),
        }
    return {"pair_universal": len(routes) == 3, "routes": routes}


def proposals(seed, batch_size, edges, device):
    """Same sparse proposal and uniform streams and tie order as Exp 4."""
    rng = np.random.default_rng(seed)
    ticks, trials, edge_ids = np.nonzero(
        rng.random((STEPS, batch_size, len(edges)), dtype=np.float32) < RATE * DT / len(edges)
    )
    code = ticks * len(edges) + edge_ids
    order = code.argsort(kind="stable")
    ids, offsets, counts = np.unique(code[order], return_index=True, return_counts=True)
    trial = torch.as_tensor(trials[order], device=device)
    uniform = torch.rand(len(ticks), device=device)
    schedule = [[] for _ in range(STEPS)]
    for key, start, count in zip(ids.tolist(), offsets.tolist(), counts.tolist()):
        tick, eid = divmod(key, len(edges))
        sub = slice(start, start + count)
        schedule[tick].append((eid, trial[sub], uniform[sub]))
    return schedule, len(ticks)


def vacancy_gain(cond):
    # Exp 4's h=.75 guarantees a positive initial gain, but at k=6 even
    # evicting a perfectly matched item into a silent hub has probability
    # sigmoid(-6*(1-h)) = .182 per proposal. A vacancy can be conserved
    # physically yet repeatedly leave the hub. In a separate paired control,
    # normalize the weakest ideal entry step h-cos(45 deg) to one logit.
    # This gives ~.003 for erroneous eviction. No target or time dependence.
    return 1 / (cond.h - math.cos(math.pi / 4))


def trigger(rings, cond, phase, mag, cue, mask, trial, uniform, i, j, policy):
    delta = exp4.swap_gain(cond, phase, mag, cue, mask, trial, i, j)
    beta = cond.k
    if policy == CALIBRATED and cond.empty:
        # Exp 4's local harmonic cue classifier is shared by both models.
        # Peak rate is reserved for the independent strict outcome measure.
        move = (mag[trial, i] < 0.10) ^ (mag[trial, j] < 0.10)
        beta = torch.where(move, vacancy_gain(cond), cond.k)
    ok = (
        (rings.timer[trial, i] == 0)
        & (rings.timer[trial, j] == 0)
        & (uniform < torch.sigmoid(beta * delta))
    )
    # Fixed-length gathers avoid CUDA synchronization for accepted indices.
    for src, dst in ((i, j), (j, i)):
        rings.timer[trial, src] = torch.where(ok, 140, rings.timer[trial, src])
        rings.peer[trial, src] = torch.where(ok, dst, rings.peer[trial, src])
        rings.rel[trial, src] = torch.where(ok[:, None], 0.0, rings.rel[trial, src])
    return ok


def score(r, c, s, cued, buffered):
    phase, mag = decode_phase_mag(r, c, s)
    errors = wrap_angle(phase[:, -3:] - cued).abs()
    correct = ((errors < ANGLE_THRESH) & (mag[:, -3:] > BUMP_THRESH)).all(-1)
    metrics = {"cued": correct}
    if buffered:
        peak = r.amax(-1)
        vacancy = peak[:, 0] < OFF_THRESH
        metrics.update(
            strict=correct & vacancy,
            hub_vacant=vacancy,
            one_vacancy=(peak < OFF_THRESH).sum(-1) == 1,
            hub_peak=peak[:, 0],
        )
    return {k: v.reshape(len(LABELS), -1).cpu().numpy() for k, v in metrics.items()}


def physical(cond, model, phases, eta, seed, policy=FIXED, capture=False):
    """One batch over all six targets and all seeds. Exact wall-clock deadline."""
    torch.manual_seed(seed)
    initial, cued = exp4.batches(phases)
    rings = RINGS[model](initial[:, list(cond.slots)], eta, vacant=0 if cond.empty else None)
    cue = torch.cat([torch.zeros_like(cued[:, :1]), cued], 1) if cond.empty else cued
    mask = torch.tensor([a != 0 for a in cond.slots], device=phases.device)
    edges = [(cond.slots.index(a), cond.slots.index(b)) for a, b in cond.edges]
    schedule, proposed = proposals(seed, len(initial), edges, phases.device)
    accepted = torch.zeros((), device=phases.device, dtype=torch.long)
    if capture:
        # Star only: at most one accepted edge per trial per tick. Record
        # all 321 seeds before selection, including incomplete transfers.
        events = torch.zeros(STEPS, len(initial), device=phases.device, dtype=torch.int8)
        frames = []
        start = LABELS.index("321") * len(phases)
        hero = slice(start, start + len(phases))
    for tick, requests in enumerate(schedule):
        r = rings.rates()
        if capture and tick % 10 == 0:
            frames.append(r[hero].clone())
        if requests:
            ph, mag = decode_phase_mag(r, rings.c, rings.s)
            for eid, trial, uniform in requests:
                i, j = edges[eid]
                ok = trigger(rings, cond, ph, mag, cue, mask, trial, uniform, i, j, policy)
                accepted += ok.sum()
                if capture:
                    events[tick, trial] = torch.where(ok, j, events[tick, trial])
        rings.advance(r)
    final = rings.rates()
    metrics = score(final, rings.c, rings.s, cued, cond.empty)
    diagnostics = {
        "proposed": proposed,
        "accepted": int(accepted),
        "in_flight_at_deadline": int((rings.timer > 0).any(-1).sum()),
    }
    raster = None
    if capture:
        frames.append(final[hero].clone())
        raster = (torch.stack(frames).cpu().numpy(), events[:, hero].cpu().numpy())
    return metrics, diagnostics, raster


@cache
def exact_lower(k, n):
    """Clopper-Pearson lower endpoint by inversion of a binomial tail."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(55):
        p = (lo + hi) / 2
        tail = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
        if tail < 0.025:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def paired_bootstrap(values):
    """Exact paired percentile bootstrap, with no Monte Carlo error.

    Form the integer contrast WITHIN each matched seed before resampling.
    The n-fold convolution of its empirical PMF is the distribution of
    the sum over all n**n ordered seed resamples, including tied outcomes.
    """
    values = np.asarray(values, dtype=np.int64)
    n, low = len(values), int(values.min())
    pmf = np.bincount(values - low) / n
    dist = np.ones(1)
    for _ in range(n):
        dist = np.convolve(dist, pmf)
    lo, hi = low + np.searchsorted(dist.cumsum(), [0.025, 0.975]) / n
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def binomial(values):
    n, k = len(values), int(values.sum())
    return {
        "successes": k,
        "n": n,
        "mean": k / n,
        "lo": exact_lower(k, n),
        "hi": 1 - exact_lower(n - k, n),
    }


OUTCOMES = ("cued", "strict", "hub_vacant", "one_vacancy")


def summarize(meta, metrics, diagnostics, reference, routes):
    """Marginal exact intervals and paired differences in the same CSV row."""
    rows = []
    estimates = {}
    for t, label in enumerate(LABELS):
        row = dict(
            **meta,
            target=label,
            n_seeds=metrics["cued"].shape[1],
            common_vacant_route=label in routes["routes"]
            if label in ("132", "213", "321")
            else None,
        )
        estimates[label] = {}
        for name in OUTCOMES:
            if name not in metrics:  # P3 has no buffer. Strict is undefined.
                estimates[label][name] = None
                continue
            values = metrics[name][t]
            stats = binomial(values)
            estimates[label][name] = stats
            for key in ("successes", "mean", "lo", "hi"):
                row[f"{name}_{key}"] = stats[key]
            if reference is not None:
                delta = paired_bootstrap(values.astype(int) - reference[name][t])
                stats["minus_supercritical"] = delta
                for key, value in delta.items():
                    row[f"{name}_minus_supercritical_{key}"] = value
        rows.append(row)
    trials = {k: v.tolist() for k, v in metrics.items()}
    return dict(**meta, **diagnostics, by_target=estimates, by_target_seed=trials), rows


def topology_contrasts(cells, policy, model, eta):
    """Paired Star vs center-path differences and their target interaction."""
    out = {"policy": policy, "dynamics": model, "eta": eta}
    a, b = LABELS.index("213"), LABELS.index("321")
    for metric in ("cued", "strict"):
        star = cells[STAR, model][metric].astype(int)
        path = cells[CENTER, model][metric].astype(int)
        gap = star - path
        out[metric] = {
            "star_minus_center_213": paired_bootstrap(gap[a]),
            "star_minus_center_321": paired_bootstrap(gap[b]),
            "star_321_minus_213": paired_bootstrap(star[b] - star[a]),
            "center_321_minus_213": paired_bootstrap(path[b] - path[a]),
            "interaction_321_minus_213": paired_bootstrap(gap[b] - gap[a]),
        }
    return out


def save_hero(path, phases, rasters, outcomes):
    """Real 321 trials at low noise, same seed for both policies and models."""
    policies = (FIXED, CALIBRATED)
    keys = list(itertools.product(policies, RINGS))
    t = LABELS.index("321")
    # Prefer a paired illustration with successful routing in both models
    # and both policies. Tie break by seed index. Never filter the benchmark.
    success = np.stack([outcomes[key]["cued" if key[1] == SUPER else "strict"][t] for key in keys])
    seed = int(success.sum(0).argmax())
    rates = np.stack([rasters[k][0][:, seed] for k in keys])
    rates = rates.reshape(2, 2, -1, 4, N)
    events = np.stack([rasters[k][1][:, seed] for k in keys]).reshape(2, 2, STEPS)
    theta = np.arange(N) * (2 * math.pi / N)
    z = (rates * np.exp(1j * theta)).mean(-1)
    np.savez_compressed(
        path,
        ring_r=rates,
        ring_phase=np.angle(z),
        ring_mag=2 * np.abs(z),
        rate_axes=["policy", "dynamics", "frame", "slot", "neuron"],
        policies=policies,
        dynamics=list(RINGS),
        condition=STAR,
        eta=ETAS[0],
        t=np.arange(0, STEPS + 1, 10) * DT,
        theta=theta,
        dt=DT,
        target=[0, 3, 2, 1],
        init_phases=phases[seed].cpu().numpy(),
        seed_index=seed,
        accepted_leaf_by_tick=events,
        r_off_thresh=OFF_THRESH,
    )
    return {
        "file": path.name,
        "seed_index": seed,
        "eta": ETAS[0],
        "target": "321",
        "selection": "First maximum of supercritical cued + bistable strict over both policies",
        "accepted_leaf_by_tick": "0 means no acceptance, 1..3 identify the leaf",
    }


def benchmark(phases, out, result):
    routes = {name: route_checks(cond, phases) for name, cond in CONDITIONS.items()}
    result.update(
        routes=routes,
        conditions=[],
        topology_contrasts=[],
        policy_contrasts=[],
        target_order=LABELS,
        initial_phases_rad=phases.tolist(),
        intervals={
            "level": 0.95,
            "marginal": "Clopper-Pearson",
            "paired": "Exact percentile bootstrap of within-phase-seed differences",
            "units": "fraction",
            "multiple_comparison_adjustment": None,
        },
    )
    rows = []
    rasters, outcomes = {}, {}
    for noise_index, eta in enumerate(ETAS):
        seed = TRIAL_SEED + noise_index
        fixed = {}
        for policy in (FIXED, CALIBRATED):
            cells = {}
            for name, cond in CONDITIONS.items():
                for model in RINGS:
                    capture = name == STAR and noise_index == 0
                    # P3 never calls the vacancy gate. Reuse its identical trials.
                    if policy == CALIBRATED and name == P3:
                        metrics, diag = fixed[name, model]
                    else:
                        metrics, diag, raster = physical(
                            cond, model, phases, eta, seed, policy, capture
                        )
                        if capture:
                            rasters[policy, model] = raster
                            outcomes[policy, model] = metrics
                    cells[name, model] = metrics
                    meta = {"policy": policy, "condition": name, "dynamics": model, "eta": eta}
                    ref = cells[name, SUPER] if model == BISTABLE else None
                    summary, per_target = summarize(meta, metrics, diag, ref, routes[name])
                    result["conditions"].append(summary)
                    rows.extend(per_target)
                    if policy == FIXED:
                        fixed[name, model] = metrics, diag
                    elif cond.empty:
                        before = fixed[name, model][0]
                        for t, label in enumerate(LABELS):
                            delta = {
                                key: paired_bootstrap(metrics[key][t].astype(int) - before[key][t])
                                for key in ("cued", "strict")
                            }
                            result["policy_contrasts"].append(
                                {
                                    "condition": name,
                                    "dynamics": model,
                                    "eta": eta,
                                    "target": label,
                                    "vacancy_gain_minus_fixed": delta,
                                }
                            )
                    print(
                        policy,
                        name,
                        model,
                        eta,
                        "cued",
                        metrics["cued"].sum(1).tolist(),
                        "strict",
                        metrics["strict"].sum(1).tolist() if cond.empty else "N/A",
                        flush=True,
                    )
            for model in RINGS:
                result["topology_contrasts"].append(topology_contrasts(cells, policy, model, eta))
    result["hero"] = save_hero(out / "exp7_hero_rasters.npz", phases, rasters, outcomes)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "exp7_per_target.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--preflight-only", action="store_true")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--n-seeds", type=int, default=64)
    count.add_argument("--smoke", action="store_true", help="8 seeds, same physics and preflight")
    a = p.parse_args()
    if a.n_seeds < 1 or (not a.preflight_only and a.out_dir is None):
        p.error("need positive --n-seeds and --out-dir unless running --preflight-only")
    n = 8 if a.smoke else a.n_seeds
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    )
    if device.type == "cpu":
        torch.set_num_threads(1)
    tic = time.monotonic()
    result = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "n_seeds": n,
        "smoke": a.smoke,
        "phase_seed": PHASE_SEED,
        "preflight_seed": PREFLIGHT_SEED,
        "noise_levels": ETAS,
        "trial_seeds": [TRIAL_SEED + i for i in range(len(ETAS))],
        "units_per_ring": N,
        "dt": DT,
        "tau_E": TAU,
        "T": STEPS * DT,
        "total_rate": RATE,
        "relay_ms": {"copy": 20, "overwrite": 35, "settle": 15, "tau_copy": 5, "tau_hold": 250},
        "edges": {k: cond.edges for k, cond in CONDITIONS.items()},
        "supercritical_exp4": {"J": 12, "tau_P": 0.002, "first_harmonic_multiplier": 1.025},
        "subcritical_bistable": stability_sweep(),
        "routing": {
            "kappa": 6,
            "h": CONDITIONS[STAR].h,
            "vacancy_gain": vacancy_gain(CONDITIONS[STAR]),
            "policies": [FIXED, CALIBRATED],
            "classifier": "harmonic amplitude < 0.10",
            "change": "vacancy_gain changes kappa only for exactly one low-amplitude endpoint",
            "P3": "same trials in both policies",
        },
        "scoring": {
            "r_off_thresh": OFF_THRESH,
            "min_harmonic": BUMP_THRESH,
            "max_error_deg": 20,
            "cued": "all three errors < 20 degrees and amplitudes > 0.15 at 2 s",
            "strict": "cued and slot 0 peak rate < r_off_thresh at 2 s. Undefined on P3",
            "one_vacancy": "exactly one ring anywhere with peak rate < r_off_thresh at 2 s",
        },
    }
    print("Deterministic stability", json.dumps(result[BISTABLE]), flush=True)
    result["preflight"] = preflight(device)
    if a.preflight_only:
        return
    a.out_dir.mkdir(exist_ok=True, parents=True)
    phases = make_paired_initial_phases(n, device, seed=PHASE_SEED)
    benchmark(phases, a.out_dir, result)
    result["elapsed_s"] = round(time.monotonic() - tic, 2)
    path = a.out_dir / "exp7_bistable_results.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Exp 7 finished in {result['elapsed_s']} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
