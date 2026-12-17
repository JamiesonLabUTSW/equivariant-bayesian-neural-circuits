#!/usr/bin/env python3
"""
BioHPC Experiment 1: Four-Ring Nonlinear Cortical Working-Memory Lesion & Repair Circuit
========================================================================================
Tests whether graph-theoretic single-motif lesion reachability (Theorem 3 / Section 2.4)
survives physical continuous-rate attractor dynamics, copying noise, relay decay, and a
2.0-second behavioral recall deadline.

Circuit architecture:
  - 4 excitatory continuous attractor rings (N = 128 rate units each, theta_k = 2*pi*k/N)
  - 1 fast pooled inhibitory interneuron pool per ring (tau_P = 2 ms)
  - 2 directional 128-unit relay populations per permitted swap edge (copy -> hold -> overwrite)
  - Local 2-slot Bayesian-Glauber logistic swap trigger Delta_ij from first-harmonic readouts
  - Every item transfer executes purely through physical ring-to-relay-to-ring rate dynamics;
    phase readouts are used strictly for local Delta_ij trigger gating and post-hoc scoring.

Graphs compared:
  - C4 (4 edges: 0-1, 1-2, 2-3, 3-0) — biconnected, 6/6 surviving 3-item orders after any lesion
  - DH (Double-Hub K4 minus (2,3), 5 edges) — biconnected, 6/6 surviving orders after hub or leaf lesion
  - Star (3 edges: 0-1, 0-2, 0-3) — center lesion collapses reachability to 1/6; leaf lesion retains 6/6

Also audits:
  - Pre-flight isolated bump stability (2.0 s) & isolated swap fidelity (>=95% over 100 trials)
  - Exact continuous-time Markov chain (CTMC) comparator with matched proposal budget & cues
  - Neutral-cue (kappa_c = 0) wall-time vs. proposal-time stationary occupancy audit (relay dead time)
"""

import argparse
import csv
import itertools
import json
import math
import os
import time
import numpy as np
import torch


GRAPHS = {
    "C4": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "DH": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)],
    "Star": [(0, 1), (0, 2), (0, 3)],
}

# Distinct lesion symmetry classes per graph (None = intact 4-item recall)
LESION_SPECS = [
    ("C4", None, "C4_intact"),
    ("DH", None, "DH_intact"),
    ("Star", None, "Star_intact"),
    ("C4", 0, "C4_lesion_any"),
    ("DH", 0, "DH_lesion_hub"),
    ("DH", 2, "DH_lesion_leaf"),
    ("Star", 0, "Star_lesion_hub"),
    ("Star", 1, "Star_lesion_leaf"),
]


def wrap_angle(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def decode_phase_mag(r, cos_th, sin_th):
    """First-harmonic phase and amplitude for tensor r of shape (..., N)."""
    c = (r * cos_th).mean(dim=-1)
    s = (r * sin_th).mean(dim=-1)
    phase = torch.atan2(s, c)
    mag = 2.0 * torch.sqrt(c * c + s * s + 1e-12)
    return phase, mag


def ring_kernel_conv(r, cos_th, sin_th):
    """Exact O(N) convolution (K r)_k / N where K_kl = 1 + cos(theta_k - theta_l)."""
    m = r.mean(dim=-1, keepdim=True)
    c = (r * cos_th).mean(dim=-1, keepdim=True)
    s = (r * sin_th).mean(dim=-1, keepdim=True)
    return m + c * cos_th + s * sin_th


def simulate_isolated_preflight(device, N=128, J=12.0, tau_E=0.010, tau_P=0.002, dt=0.0005, seed=42):
    """
    Pre-flight check 1: 2.0 s isolated bump stability at eta = 0.05 (64 trials).
    Pre-flight check 2: 100 isolated 2-slot physical rate-dynamics swap trials at eta = 0.05.
    Returns dict of verification metrics and checks >= 95% swap accuracy.
    """
    torch.manual_seed(seed)
    theta = torch.linspace(0.0, 2.0 * math.pi, N + 1, device=device)[:-1]
    cos_th = torch.cos(theta)
    sin_th = torch.sin(theta)

    # --- Check 1: 2.0 s isolated bump stability ---
    B = 64
    phi0 = torch.rand(B, device=device) * 2.0 * math.pi - math.pi
    u = torch.full((B, N), -2.5, device=device)
    p = torch.full((B, 1), 0.15, device=device)
    eta = 0.05
    noise_scale = eta * math.sqrt(2.0 * dt / tau_E)

    # 100 ms write pulse + 100 ms settle
    cue_drive = 4.0 * torch.cos(theta[None, :] - phi0[:, None])
    for step in range(400):
        I = cue_drive if step < 200 else 0.0
        r = torch.sigmoid(u)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        du = (-u + J * (kr - p) + I) * (dt / tau_E) + noise_scale * torch.randn_like(u)
        u = u + du
        p = p + (-p + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    ph_start, mag_start = decode_phase_mag(torch.sigmoid(u), cos_th, sin_th)
    # 2.0 s free retention (4000 steps)
    for step in range(4000):
        r = torch.sigmoid(u)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        du = (-u + J * (kr - p)) * (dt / tau_E) + noise_scale * torch.randn_like(u)
        u = u + du
        p = p + (-p + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    ph_end, mag_end = decode_phase_mag(torch.sigmoid(u), cos_th, sin_th)
    drift_deg = torch.rad2deg(torch.abs(wrap_angle(ph_end - ph_start)))
    bump_stable_frac = float((mag_end > 0.15).float().mean().item())

    # --- Check 2: 100 isolated physical 2-slot swaps ---
    B2 = 100
    a0 = torch.rand(B2, device=device) * 2.0 * math.pi - math.pi
    # Guarantee >= 60 deg separation between slot 0 and slot 1
    sep = (math.pi / 3.0) + torch.rand(B2, device=device) * (4.0 * math.pi / 3.0)
    a1 = wrap_angle(a0 + sep)
    u2 = torch.full((B2, 2, N), -2.5, device=device)
    p2 = torch.full((B2, 2, 1), 0.15, device=device)
    c0 = 4.0 * torch.cos(theta[None, :] - a0[:, None])
    c1 = 4.0 * torch.cos(theta[None, :] - a1[:, None])
    c_both = torch.stack([c0, c1], dim=1)

    # Encode 100 ms + 50 ms settle
    for step in range(300):
        I = c_both if step < 200 else 0.0
        r = torch.sigmoid(u2)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        u2 = u2 + (-u2 + J * (kr - p2) + I) * (dt / tau_E) + noise_scale * torch.randn_like(u2)
        p2 = p2 + (-p2 + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    # Physical 2-slot relay swap:
    # Phase A (20 ms = 40 steps): relays low-pass copy source activity (tau_copy = 5 ms)
    # Phase B (35 ms = 70 steps): relays decay (tau_hold = 250 ms) while destination rings
    #   switch recurrent drive to opposite relay through the same K & pooled inhibition
    # Phase C (15 ms = 30 steps): restore self-recurrence + 100 ms post-swap hold
    rel_01 = torch.zeros((B2, N), device=device)
    rel_10 = torch.zeros((B2, N), device=device)
    tau_copy = 0.005
    tau_hold = 0.250
    for step in range(40):
        r = torch.sigmoid(u2)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        u2 = u2 + (-u2 + J * (kr - p2)) * (dt / tau_E) + noise_scale * torch.randn_like(u2)
        p2 = p2 + (-p2 + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)
        rel_01 = rel_01 + (-rel_01 + r[:, 0, :]) * (dt / tau_copy)
        rel_10 = rel_10 + (-rel_10 + r[:, 1, :]) * (dt / tau_copy)

    for step in range(70):
        # Input gate closed; relays decay with tau_hold = 250 ms
        rel_01 = rel_01 * math.exp(-dt / tau_hold)
        rel_10 = rel_10 * math.exp(-dt / tau_hold)
        # Destination 0 driven by rel_10, destination 1 driven by rel_01 via K and pooled inhibition
        src_for_dest = torch.stack([rel_10, rel_01], dim=1)
        kr_rel = ring_kernel_conv(src_for_dest, cos_th, sin_th)
        p_rel = src_for_dest.mean(dim=-1, keepdim=True)
        # Use same J*(Kr - p) transformation (with destination fast inhibition tracking its own mean)
        r = torch.sigmoid(u2)
        # Blend own inhibition with relay pool so bump cleanly resets to relay phase without double-bump
        u2 = u2 + (-u2 + J * (kr_rel - p_rel)) * (dt / tau_E) + noise_scale * torch.randn_like(u2)
        p2 = p2 + (-p2 + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    for step in range(230):  # 15 ms settling + 100 ms retention verification
        r = torch.sigmoid(u2)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        u2 = u2 + (-u2 + J * (kr - p2)) * (dt / tau_E) + noise_scale * torch.randn_like(u2)
        p2 = p2 + (-p2 + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    ph_after, mag_after = decode_phase_mag(torch.sigmoid(u2), cos_th, sin_th)
    err0 = torch.rad2deg(torch.abs(wrap_angle(ph_after[:, 0] - a1)))
    err1 = torch.rad2deg(torch.abs(wrap_angle(ph_after[:, 1] - a0)))
    swap_ok = (err0 < 20.0) & (err1 < 20.0) & (mag_after[:, 0] > 0.15) & (mag_after[:, 1] > 0.15)

    return {
        "isolated_bump_2s_median_drift_deg": float(torch.median(drift_deg).item()),
        "isolated_bump_2s_p95_drift_deg": float(torch.quantile(drift_deg, 0.95).item()),
        "isolated_bump_2s_amp_start": float(mag_start.mean().item()),
        "isolated_bump_2s_amp_end": float(mag_end.mean().item()),
        "isolated_bump_2s_stable_frac": bump_stable_frac,
        "isolated_swap_100_accuracy": float(swap_ok.float().mean().item()),
        "isolated_swap_median_err_deg": float(torch.median(torch.maximum(err0, err1)).item()),
        "isolated_swap_p95_err_deg": float(torch.quantile(torch.maximum(err0, err1), 0.95).item()),
    }


def make_paired_initial_phases(n_seeds, device, seed=2026):
    """
    Generate paired initial 4-item phase configurations with random common rotation and
    guaranteed >= 45 deg pairwise angular separation.
    """
    rng = np.random.default_rng(seed)
    phases = np.zeros((n_seeds, 4), dtype=np.float32)
    min_sep = math.radians(45.0)
    for i in range(n_seeds):
        # Partition 2*pi into 4 gaps each >= 45 deg (total min 180 deg, remaining 180 deg Dirichlet)
        extra = rng.dirichlet(np.ones(4)) * (2.0 * math.pi - 4.0 * min_sep)
        gaps = min_sep + extra
        ang = np.cumsum(gaps) - gaps[0]
        rot = rng.uniform(-math.pi, math.pi)
        ang = np.angle(np.exp(1j * (ang + rot)))
        # Random permutation of angles across the 4 slots
        rng.shuffle(ang)
        phases[i] = ang
    return torch.tensor(phases, dtype=torch.float32, device=device)


def run_ctmc_exact_batch(intact_edges, active_slots, init_phases_np, target_perms_list,
                         kappa_c, total_rate=20.0, T=2.0, dt_eval=0.05, n_mc=64, seed=999):
    """
    Exact continuous-time Markov chain (Gillespie) comparator with instantaneous swaps,
    identical cues ell_i(z) = kappa_c * cos(z - c_i), and identical total proposal rate.
    """
    rng = np.random.default_rng(seed)
    n_targets = len(target_perms_list)
    eval_times = np.arange(0.0, T + 1e-9, dt_eval)
    n_eval = len(eval_times)
    success_by_t = np.zeros((n_targets, n_eval), dtype=np.float64)
    n_edges = len(intact_edges)
    if n_edges == 0:
        for ti, perm in enumerate(target_perms_list):
            if all(perm[idx] == active_slots[idx] for idx in range(len(active_slots))):
                success_by_t[ti, :] = 1.0
        return eval_times, success_by_t

    per_edge_rate = total_rate / n_edges
    for ti, perm in enumerate(target_perms_list):
        # perm maps each active slot position k -> which initial item index belongs there
        for s_idx in range(n_mc):
            ph = init_phases_np[s_idx % len(init_phases_np)]
            # Cue angle at active slot active_slots[k] is ph[perm[k]]
            cues = np.zeros(4)
            for k, slot in enumerate(active_slots):
                cues[slot] = ph[perm[k]]
            state = np.arange(4)  # state[slot] = item index currently in slot
            t = 0.0
            ev_ptr = 0
            while ev_ptr < n_eval:
                # Advance Gillespie until next event > eval_times[ev_ptr]
                dt_jump = rng.exponential(1.0 / total_rate)
                t_next = t + dt_jump
                is_match = all(state[active_slots[k]] == perm[k] for k in range(len(active_slots)))
                while ev_ptr < n_eval and eval_times[ev_ptr] < t_next:
                    if is_match:
                        success_by_t[ti, ev_ptr] += 1.0
                    ev_ptr += 1
                if ev_ptr >= n_eval:
                    break
                t = t_next
                u_e, v_e = intact_edges[rng.integers(0, n_edges)]
                zu = ph[state[u_e]]
                zv = ph[state[v_e]]
                delta = (kappa_c * (math.cos(zv - cues[u_e]) + math.cos(zu - cues[v_e])
                                    - math.cos(zu - cues[u_e]) - math.cos(zv - cues[v_e])))
                prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, delta))))
                if rng.random() < prob:
                    state[u_e], state[v_e] = state[v_e], state[u_e]
        success_by_t[ti] /= n_mc
    return eval_times, success_by_t


def simulate_condition_gpu(graph_name, lesion_slot, eta, kappa_c, init_phases_all,
                           device, total_rate=20.0, T=2.0, N=128, J=12.0,
                           tau_E=0.010, tau_P=0.002, dt=0.0005, seed=1234,
                           record_raster_idx=None):
    """
    Batched PyTorch simulation of all target permutations x n_seeds simultaneously on GPU.
    """
    torch.manual_seed(seed)
    all_edges = GRAPHS[graph_name]
    if lesion_slot is None:
        active_slots = [0, 1, 2, 3]
        intact_edges = list(all_edges)
    else:
        active_slots = [s for s in range(4) if s != lesion_slot]
        intact_edges = [(i, j) for (i, j) in all_edges if i != lesion_slot and j != lesion_slot]

    # All target permutations of the active slots (24 if intact, 6 if lesioned)
    target_perms = list(itertools.permutations(active_slots))
    n_targets = len(target_perms)
    n_seeds = init_phases_all.shape[0]
    B = n_targets * n_seeds

    theta = torch.linspace(0.0, 2.0 * math.pi, N + 1, device=device)[:-1]
    cos_th = torch.cos(theta)
    sin_th = torch.sin(theta)

    # Expand initial phases across targets: batch index = ti * n_seeds + si
    init_ph = init_phases_all.unsqueeze(0).expand(n_targets, n_seeds, 4).reshape(B, 4)

    # Target cue angles per active slot: target_cues[b, slot] = init_ph[b, desired_item_for_slot]
    target_cues = torch.zeros((B, 4), dtype=torch.float32, device=device)
    target_item_idx = torch.zeros((B, len(active_slots)), dtype=torch.long, device=device)
    for ti, perm in enumerate(target_perms):
        b0, b1 = ti * n_seeds, (ti + 1) * n_seeds
        for k, slot in enumerate(active_slots):
            target_cues[b0:b1, slot] = init_ph[b0:b1, perm[k]]
            target_item_idx[b0:b1, k] = perm[k]

    # Initialize 4 rings
    u = torch.full((B, 4, N), -2.5, dtype=torch.float32, device=device)
    p = torch.full((B, 4, 1), 0.15, dtype=torch.float32, device=device)
    noise_scale = eta * math.sqrt(2.0 * dt / tau_E)

    # Step 1: Encode all 4 initial items (100 ms pulse + 50 ms settling)
    write_I = 4.0 * torch.cos(theta[None, None, :] - init_ph[:, :, None])
    for step in range(300):
        I = write_I if step < 200 else 0.0
        r = torch.sigmoid(u)
        kr = ring_kernel_conv(r, cos_th, sin_th)
        u = u + (-u + J * (kr - p) + I) * (dt / tau_E) + noise_scale * torch.randn_like(u)
        p = p + (-p + r.mean(dim=-1, keepdim=True)) * (dt / tau_P)

    # Apply lesion right after encoding (clamp silenced slot strongly off)
    active_mask = torch.ones((1, 4, 1), dtype=torch.float32, device=device)
    if lesion_slot is not None:
        active_mask[0, lesion_slot, 0] = 0.0
        u[:, lesion_slot, :] = -20.0
        p[:, lesion_slot, :] = 0.0

    # Relay state per intact edge
    n_edges = len(intact_edges)
    # States for each edge e in 0..n_edges-1:
    #   edge_timer[b, e] counts down steps remaining in transfer:
    #     140..101 (40 steps = 20 ms): COPY (relays low-pass copy source rings)
    #     100..31  (70 steps = 35 ms): OVERWRITE (relays decay; dest rings driven by opposite relay)
    #      30..1   (30 steps = 15 ms): SETTLE (self-recurrence restored; slots stay busy)
    #       0: IDLE
    TOTAL_TRANSFER_STEPS = 140
    COPY_END = 100
    OVERWRITE_END = 30
    tau_copy = 0.005
    tau_hold = 0.250
    hold_decay = math.exp(-dt / tau_hold)

    if n_edges > 0:
        edge_timer = torch.zeros((B, n_edges), dtype=torch.int32, device=device)
        rel_fwd = torch.zeros((B, n_edges, N), dtype=torch.float32, device=device)  # i -> j
        rel_rev = torch.zeros((B, n_edges, N), dtype=torch.float32, device=device)  # j -> i
        slot_busy = torch.zeros((B, 4), dtype=torch.bool, device=device)
        edge_u = [e[0] for e in intact_edges]
        edge_v = [e[1] for e in intact_edges]
        p_prop_per_step = (total_rate / n_edges) * dt
    else:
        edge_timer = None

    # Counters & evaluation buffers
    n_steps = int(round(T / dt))  # 4000 steps for 2.0 s
    eval_every = int(round(0.05 / dt))  # every 50 ms -> 41 timepoints
    eval_times = [k * 0.05 for k in range(n_steps // eval_every + 1)]
    acc_curve = np.zeros((n_targets, len(eval_times)), dtype=np.float64)
    err_curve = np.zeros((n_targets, len(eval_times)), dtype=np.float64)

    attempts_total = torch.zeros(B, dtype=torch.int64, device=device)
    blocked_total = torch.zeros(B, dtype=torch.int64, device=device)
    accepted_total = torch.zeros(B, dtype=torch.int64, device=device)
    completed_total = torch.zeros(B, dtype=torch.int64, device=device)

    # Optional raster capture for hero figure (10 ms resolution = every 20 steps)
    raster_buf = None
    if record_raster_idx is not None:
        r_steps = n_steps // 20 + 1
        raster_buf = {
            "t": np.linspace(0.0, T, r_steps, dtype=np.float32),
            "ring_r": np.zeros((r_steps, 4, N), dtype=np.float32),
            "ring_phase": np.zeros((r_steps, 4), dtype=np.float32),
            "relay_active": np.zeros((r_steps, max(1, n_edges)), dtype=np.int32),
            "init_phases": init_ph[record_raster_idx].detach().cpu().numpy(),
            "target_cues": target_cues[record_raster_idx].detach().cpu().numpy(),
            "intact_edges": intact_edges,
            "lesion_slot": -1 if lesion_slot is None else lesion_slot,
            "target_perm": list(target_perms[record_raster_idx // n_seeds]),
        }

    # Neutral-cue permutation occupancy counters (for kappa_c == 0 dead-time audit)
    neutral_wall_counts = None
    neutral_prop_counts = None
    if kappa_c == 0.0 and lesion_slot is None:
        perm_to_id = {p_t: idx for idx, p_t in enumerate(itertools.permutations([0, 1, 2, 3]))}
        neutral_wall_counts = np.zeros(24, dtype=np.int64)
        neutral_prop_counts = np.zeros(24, dtype=np.int64)

    def score_batch(r_cur):
        ph, mag = decode_phase_mag(r_cur, cos_th, sin_th)
        # Max angular error across active slots
        errs = []
        amps_ok = torch.ones(B, dtype=torch.bool, device=device)
        for slot in active_slots:
            e_s = torch.rad2deg(torch.abs(wrap_angle(ph[:, slot] - target_cues[:, slot])))
            errs.append(e_s)
            amps_ok = amps_ok & (mag[:, slot] > 0.15)
        max_err = torch.stack(errs, dim=-1).max(dim=-1).values
        ok = (max_err < 20.0) & amps_ok
        return ok, max_err, ph

    # Step 0 evaluation
    r_init = torch.sigmoid(u) * active_mask
    ok0, err0, ph0 = score_batch(r_init)
    acc_curve[:, 0] = ok0.view(n_targets, n_seeds).float().mean(dim=1).cpu().numpy()
    err_curve[:, 0] = err0.view(n_targets, n_seeds).mean(dim=1).cpu().numpy()
    if raster_buf is not None:
        raster_buf["ring_r"][0] = r_init[record_raster_idx].detach().cpu().numpy()
        raster_buf["ring_phase"][0] = ph0[record_raster_idx].detach().cpu().numpy()

    # Main 2.0 s simulation loop
    ev_idx = 1
    ras_idx = 1
    for step in range(1, n_steps + 1):
        r = torch.sigmoid(u) * active_mask

        # 1) Propose swaps on intact edges
        if n_edges > 0:
            # Draw Bernoulli proposals per edge (rate * dt <= 0.0033)
            prop = torch.rand((B, n_edges), device=device) < p_prop_per_step
            if prop.any():
                ph_now, _ = decode_phase_mag(r, cos_th, sin_th)
                for e_idx, (si, sj) in enumerate(intact_edges):
                    m_p = prop[:, e_idx]
                    if not m_p.any():
                        continue
                    attempts_total += m_p.long()
                    # Check if either slot is busy
                    busy_e = slot_busy[:, si] | slot_busy[:, sj]
                    blocked_e = m_p & busy_e
                    blocked_total += blocked_e.long()
                    cand = m_p & (~busy_e)
                    if not cand.any():
                        continue
                    # Record proposal-time occupancy on neutral audit (second half of trial)
                    if neutral_prop_counts is not None and step >= n_steps // 2:
                        c_idx = torch.where(cand)[0]
                        if c_idx.numel() > 0:
                            ph_c = ph_now[c_idx]
                            init_c = init_ph[c_idx]
                            # Nearest initial item for each slot
                            diff_c = torch.abs(wrap_angle(ph_c[:, :, None] - init_c[:, None, :]))
                            assign_c = diff_c.argmin(dim=-1).cpu().numpy()
                            for row in assign_c:
                                tup = tuple(int(x) for x in row)
                                if tup in perm_to_id:
                                    neutral_prop_counts[perm_to_id[tup]] += 1

                    # Local 2-slot log-likelihood gain Delta_ij
                    if kappa_c == 0.0:
                        prob_acc = torch.full((B,), 0.5, device=device)
                    else:
                        zi = ph_now[:, si]
                        zj = ph_now[:, sj]
                        ci = target_cues[:, si]
                        cj = target_cues[:, sj]
                        delta_e = kappa_c * (
                            torch.cos(zj - ci) + torch.cos(zi - cj)
                            - torch.cos(zi - ci) - torch.cos(zj - cj)
                        )
                        prob_acc = torch.sigmoid(delta_e)

                    acc = cand & (torch.rand(B, device=device) < prob_acc)
                    if acc.any():
                        accepted_total += acc.long()
                        edge_timer[acc, e_idx] = TOTAL_TRANSFER_STEPS
                        slot_busy[acc, si] = True
                        slot_busy[acc, sj] = True
                        rel_fwd[acc, e_idx, :] = 0.0
                        rel_rev[acc, e_idx, :] = 0.0

        # 2) Compute ring drive (default: self-recurrence; overridden if in OVERWRITE phase)
        drive_src = r.clone()
        overwritten_mask = torch.zeros((B, 4), dtype=torch.bool, device=device)
        if n_edges > 0:
            active_e = edge_timer > 0
            if active_e.any():
                for e_idx, (si, sj) in enumerate(intact_edges):
                    tm = edge_timer[:, e_idx]
                    m_copy = tm > COPY_END
                    if m_copy.any():
                        rel_fwd[m_copy, e_idx, :] += (-rel_fwd[m_copy, e_idx, :] + r[m_copy, si, :]) * (dt / tau_copy)
                        rel_rev[m_copy, e_idx, :] += (-rel_rev[m_copy, e_idx, :] + r[m_copy, sj, :]) * (dt / tau_copy)
                    m_over = (tm <= COPY_END) & (tm > OVERWRITE_END)
                    if m_over.any():
                        rel_fwd[m_over, e_idx, :] *= hold_decay
                        rel_rev[m_over, e_idx, :] *= hold_decay
                        # Destination sj receives rel_fwd (copy of si); destination si receives rel_rev (copy of sj)
                        drive_src[m_over, sj, :] = rel_fwd[m_over, e_idx, :]
                        drive_src[m_over, si, :] = rel_rev[m_over, e_idx, :]
                        overwritten_mask[m_over, si] = True
                        overwritten_mask[m_over, sj] = True

        # 3) Integrate excitatory rings & fast inhibitory pools
        kr = ring_kernel_conv(drive_src, cos_th, sin_th)
        p_eff = torch.where(overwritten_mask.unsqueeze(-1), drive_src.mean(dim=-1, keepdim=True), p)
        du = (-u + J * (kr - p_eff)) * (dt / tau_E) + noise_scale * torch.randn_like(u)
        u = u + du * active_mask
        if lesion_slot is not None:
            u[:, lesion_slot, :] = -20.0
        p = p + (-p + r.mean(dim=-1, keepdim=True)) * (dt / tau_P) * active_mask

        # 4) Decrement active transfer timers & release completed slots
        if n_edges > 0:
            act_pos = edge_timer > 0
            if act_pos.any():
                edge_timer = torch.where(act_pos, edge_timer - 1, edge_timer)
                just_done = act_pos & (edge_timer == 0)
                if just_done.any():
                    for e_idx, (si, sj) in enumerate(intact_edges):
                        jd = just_done[:, e_idx]
                        if jd.any():
                            slot_busy[jd, si] = False
                            slot_busy[jd, sj] = False
                            completed_total += jd.long()

        # 5) Periodic evaluation & raster capture
        if step % eval_every == 0:
            r_eval = torch.sigmoid(u) * active_mask
            ok_e, err_e, ph_e = score_batch(r_eval)
            acc_curve[:, ev_idx] = ok_e.view(n_targets, n_seeds).float().mean(dim=1).cpu().numpy()
            err_curve[:, ev_idx] = err_e.view(n_targets, n_seeds).mean(dim=1).cpu().numpy()
            if neutral_wall_counts is not None and step >= n_steps // 2:
                diff_w = torch.abs(wrap_angle(ph_e[:, :, None] - init_ph[:, None, :]))
                assign_w = diff_w.argmin(dim=-1).cpu().numpy()
                for row in assign_w:
                    tup = tuple(int(x) for x in row)
                    if tup in perm_to_id:
                        neutral_wall_counts[perm_to_id[tup]] += 1
            ev_idx += 1

        if raster_buf is not None and step % 20 == 0:
            r_ras = torch.sigmoid(u[record_raster_idx]) * active_mask[0]
            ph_ras, _ = decode_phase_mag(r_ras, cos_th, sin_th)
            raster_buf["ring_r"][ras_idx] = r_ras.detach().cpu().numpy()
            raster_buf["ring_phase"][ras_idx] = ph_ras.detach().cpu().numpy()
            if n_edges > 0:
                raster_buf["relay_active"][ras_idx] = edge_timer[record_raster_idx].detach().cpu().numpy()
            ras_idx += 1

    # Final trial-level success vector for bootstrap CIs (n_targets, n_seeds)
    r_fin = torch.sigmoid(u) * active_mask
    ok_fin, err_fin, _ = score_batch(r_fin)
    ok_mat = ok_fin.view(n_targets, n_seeds).float().cpu().numpy()
    err_mat = err_fin.view(n_targets, n_seeds).cpu().numpy()

    # Bootstrap 95% CI over whole seeds
    rng_bs = np.random.default_rng(777)
    boot_means = []
    for _ in range(1000):
        idx = rng_bs.integers(0, n_seeds, size=n_seeds)
        boot_means.append(ok_mat[:, idx].mean())
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    # Neutral dead-time TV audit
    neutral_audit = None
    if neutral_wall_counts is not None and neutral_wall_counts.sum() > 0:
        p_wall = neutral_wall_counts / neutral_wall_counts.sum()
        p_prop = neutral_prop_counts / max(1, neutral_prop_counts.sum())
        unif = np.full(24, 1.0 / 24.0)
        neutral_audit = {
            "tv_wall_vs_uniform": float(0.5 * np.abs(p_wall - unif).sum()),
            "tv_prop_vs_uniform": float(0.5 * np.abs(p_prop - unif).sum()),
            "tv_wall_vs_prop": float(0.5 * np.abs(p_wall - p_prop).sum()),
            "wall_samples": int(neutral_wall_counts.sum()),
            "prop_samples": int(neutral_prop_counts.sum()),
        }

    summary = {
        "graph": graph_name,
        "lesion_slot": lesion_slot,
        "eta": eta,
        "kappa_c": kappa_c,
        "n_edges_intact": n_edges,
        "n_targets": n_targets,
        "n_seeds": n_seeds,
        "final_recall_mean": float(ok_mat.mean()),
        "final_recall_ci_lo": ci_lo,
        "final_recall_ci_hi": ci_hi,
        "final_err_median_deg": float(np.median(err_mat)),
        "targets_above_50pct": int((ok_mat.mean(axis=1) >= 0.50).sum()),
        "targets_above_80pct": int((ok_mat.mean(axis=1) >= 0.80).sum()),
        "mean_attempts_per_trial": float(attempts_total.float().mean().item()),
        "mean_blocked_per_trial": float(blocked_total.float().mean().item()),
        "mean_accepted_per_trial": float(accepted_total.float().mean().item()),
        "mean_completed_per_trial": float(completed_total.float().mean().item()),
        "per_target_recall": [
            {"target": list(target_perms[ti]), "recall_2s": float(ok_mat[ti].mean()),
             "median_err_deg": float(np.median(err_mat[ti]))}
            for ti in range(n_targets)
        ],
        "neutral_audit": neutral_audit,
    }
    return summary, eval_times, acc_curve, raster_buf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-seeds", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Exp 1] Running on device={device} (cuda_available={torch.cuda.is_available()}), n_seeds={args.n_seeds}")
    t0_all = time.time()

    # 1) Pre-flight validation (must pass >= 95% isolated swap fidelity)
    preflight = simulate_isolated_preflight(device=device)
    print("[Exp 1] Pre-flight validation:", json.dumps(preflight, indent=2))
    assert preflight["isolated_swap_100_accuracy"] >= 0.95, (
        f"Pre-flight swap accuracy {preflight['isolated_swap_100_accuracy']:.3f} < 0.95!"
    )

    init_phases = make_paired_initial_phases(args.n_seeds, device=device, seed=2026)
    init_phases_np = init_phases.detach().cpu().numpy()

    all_summaries = []
    recall_curve_rows = []
    lesion_matrix_rows = []
    hero_rasters = {}

    # Primary conditions: eta in {0.05, 0.15}, kappa_c in {2.0, 6.0}, plus neutral audit kappa_c = 0.0 on intact
    sweep_grid = []
    for graph_name, lesion_slot, label in LESION_SPECS:
        for eta in [0.05, 0.15]:
            for kappa_c in [2.0, 6.0]:
                sweep_grid.append((graph_name, lesion_slot, label, eta, kappa_c))
        if lesion_slot is None:
            sweep_grid.append((graph_name, None, label, 0.05, 0.0))

    # Hero raster targets (at eta=0.05, kappa_c=6.0): non-trivial 3-cycle/swap target index 3 (e.g. (2,3,1) or (3,1,2))
    hero_labels = {
        "C4_lesion_any": 3 * args.n_seeds,     # non-trivial 3-item permutation on C4 path
        "DH_lesion_hub": 3 * args.n_seeds,     # non-trivial 3-item permutation on DH after hub loss
        "Star_lesion_hub": 3 * args.n_seeds,   # unreachable target after Star center lesion
        "Star_lesion_leaf": 3 * args.n_seeds,  # reachable control after Star leaf lesion
    }

    for idx_cond, (graph_name, lesion_slot, label, eta, kappa_c) in enumerate(sweep_grid):
        t_c = time.time()
        rec_idx = None
        if label in hero_labels and eta == 0.05 and kappa_c == 6.0:
            rec_idx = hero_labels[label]

        summary, eval_times, acc_curve, raster_buf = simulate_condition_gpu(
            graph_name=graph_name,
            lesion_slot=lesion_slot,
            eta=eta,
            kappa_c=kappa_c,
            init_phases_all=init_phases,
            device=device,
            seed=10000 + idx_cond * 17,
            record_raster_idx=rec_idx,
        )
        summary["label"] = label

        # Exact CTMC comparator on same condition
        all_edges = GRAPHS[graph_name]
        active_slots = [0, 1, 2, 3] if lesion_slot is None else [s for s in range(4) if s != lesion_slot]
        intact_edges = list(all_edges) if lesion_slot is None else [
            (i, j) for (i, j) in all_edges if i != lesion_slot and j != lesion_slot
        ]
        target_perms = list(itertools.permutations(active_slots))
        _, ctmc_curve = run_ctmc_exact_batch(
            intact_edges, active_slots, init_phases_np, target_perms,
            kappa_c=kappa_c, total_rate=20.0, T=2.0, dt_eval=0.05,
            n_mc=max(64, args.n_seeds * 2), seed=50000 + idx_cond * 13,
        )
        summary["ctmc_final_recall_mean"] = float(ctmc_curve[:, -1].mean())
        summary["neural_to_ctmc_ratio"] = float(
            summary["final_recall_mean"] / max(1e-6, summary["ctmc_final_recall_mean"])
        )
        all_summaries.append(summary)

        # Save recall-vs-time curve rows (averaged over targets)
        mean_acc_t = acc_curve.mean(axis=0)
        mean_ctmc_t = ctmc_curve.mean(axis=0)
        for ti_idx, t_val in enumerate(eval_times):
            recall_curve_rows.append({
                "label": label, "graph": graph_name,
                "lesion_slot": -1 if lesion_slot is None else lesion_slot,
                "eta": eta, "kappa_c": kappa_c, "time_s": round(t_val, 3),
                "neural_recall": float(mean_acc_t[ti_idx]),
                "ctmc_recall": float(mean_ctmc_t[ti_idx]),
            })

        # Save lesion-by-target matrix rows
        for ti, entry in enumerate(summary["per_target_recall"]):
            lesion_matrix_rows.append({
                "label": label, "graph": graph_name,
                "lesion_slot": -1 if lesion_slot is None else lesion_slot,
                "eta": eta, "kappa_c": kappa_c,
                "target": "".join(str(x) for x in entry["target"]),
                "neural_recall_2s": entry["recall_2s"],
                "ctmc_recall_2s": float(ctmc_curve[ti, -1]),
                "median_err_deg": entry["median_err_deg"],
            })

        if raster_buf is not None:
            for k, v in raster_buf.items():
                if isinstance(v, np.ndarray):
                    hero_rasters[f"{label}__{k}"] = v
                else:
                    hero_rasters[f"{label}__{k}"] = np.array(v, dtype=object)

        print(f"  [{idx_cond+1:2d}/{len(sweep_grid)}] {label:18s} eta={eta:.2f} kc={kappa_c:.1f} "
              f"-> Neural={summary['final_recall_mean']*100:5.1f}% [{summary['final_recall_ci_lo']*100:4.1f},{summary['final_recall_ci_hi']*100:4.1f}] "
              f"| CTMC={summary['ctmc_final_recall_mean']*100:5.1f}% "
              f"| targets>=50%: {summary['targets_above_50pct']}/{summary['n_targets']} "
              f"| swaps={summary['mean_completed_per_trial']:.1f} (blk={summary['mean_blocked_per_trial']:.1f}) "
              f"({time.time()-t_c:.1f}s)")

    # Write outputs
    out_json = {
        "preflight": preflight,
        "device": str(device),
        "elapsed_s": round(time.time() - t0_all, 2),
        "conditions": all_summaries,
    }
    with open(os.path.join(args.out_dir, "exp1_four_ring_wm_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    with open(os.path.join(args.out_dir, "exp1_recall_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recall_curve_rows[0].keys()))
        w.writeheader()
        w.writerows(recall_curve_rows)

    with open(os.path.join(args.out_dir, "exp1_lesion_matrices.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lesion_matrix_rows[0].keys()))
        w.writeheader()
        w.writerows(lesion_matrix_rows)

    np.savez_compressed(os.path.join(args.out_dir, "exp1_hero_rasters.npz"), **hero_rasters)
    print(f"[Exp 1] DONE in {time.time() - t0_all:.1f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
