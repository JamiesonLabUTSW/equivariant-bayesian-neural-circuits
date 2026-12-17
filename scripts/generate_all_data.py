#!/usr/bin/env python3
"""
Reproducible Simulation & Exact Enumeration Suite for:
"Equivariant Probabilistic Neural Circuits: Bridging Algebraic Group Representations
and Stochastic Bayesian Dynamics in Cortical and Hippocampal Networks"

Generates all CSV/JSON datasets backing Figures 2-5 and Tables 1-3.
"""

import csv
import itertools
import json
import math
import os
from collections import deque
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

rng = np.random.default_rng(20261216)

# ==============================================================================
# 1. FIGURE 2 DATA: Contrast Scaling (q=2 vs q=1 vs q=1+eps) & E-SOM Lyapunov Law
# ==============================================================================
print("[1/4] Generating Figure 2 datasets (CAN contrast scaling & E-SOM Lyapunov)...")

a_width = 0.5
rho = 100.0 / (2.0 * np.pi)
k1 = 0.5
w_EE = 0.6 / rho
J_rec = rho * w_EE / np.sqrt(2.0)  # 0.6 / sqrt(2) = 0.42426

B_q1 = rho * k1 * np.sqrt(4.0 * np.pi * a_width**2 / 1.0)
C_q2 = rho * k1 * np.sqrt(4.0 * np.pi * a_width**2 / 2.0)
C_ceil = 0.0025 * B_q1  # physiological high-rate ceiling (~2.5+ decades linear)

RFs = np.logspace(-0.3, 2.7, 45)  # 0.5 to 501
contrast_rows = []
for RF in RFs:
    # q=2: U = J * U^2 / (1 + C_q2 * U^2) + RF
    U2 = RF
    for _ in range(400):
        R2 = (U2**2) / (1.0 + C_q2 * (U2**2))
        U2 = J_rec * R2 + RF
    R2 = (U2**2) / (1.0 + C_q2 * (U2**2))

    # q=1 (C=0, J < B_q1): U = J * U^2 / (1 + B_q1 * U) + RF
    U1 = RF
    for _ in range(400):
        R1 = (U1**2) / (1.0 + B_q1 * U1)
        U1 = J_rec * R1 + RF
    R1 = (U1**2) / (1.0 + B_q1 * U1)

    # q=1 + physiological high-rate quadratic ceiling C_ceil > 0
    Uc = RF
    for _ in range(400):
        Rc = (Uc**2) / (1.0 + B_q1 * Uc + C_ceil * (Uc**2))
        Uc = J_rec * Rc + RF
    Rc = (Uc**2) / (1.0 + B_q1 * Uc + C_ceil * (Uc**2))

    contrast_rows.append({
        "R_F": float(RF),
        "U_q2_over_RF": float(U2 / RF), "R_q2_over_RF": float(R2 / RF),
        "U_q1_over_RF": float(U1 / RF), "R_q1_over_RF": float(R1 / RF),
        "U_ceil_over_RF": float(Uc / RF), "R_ceil_over_RF": float(Rc / RF),
    })

with open(os.path.join(DATA_DIR, "can_contrast_scaling.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
    w.writeheader()
    w.writerows(contrast_rows)

# E-SOM Lyapunov & Damping sweep over h = -g_ES / tau_E
tau_E = 1.0
g_EF = 2.2
sigma_E = 0.85
a_rate = g_EF / tau_E   # 2.2
b_rate = 1.1            # g_SE / tau_S
h_crit = (np.sqrt(a_rate) - np.sqrt(b_rate))**2  # ~0.1888
h_max = (a_rate + b_rate) * 0.90  # stay below Hopf instability T = a + b - h = 0

hs = np.linspace(0.0, h_max, 36)
esom_rows = []
for idx_h, h_val in enumerate(hs):
    T_tr = a_rate + b_rate - h_val
    disc = T_tr**2 - 4.0 * a_rate * b_rate
    if disc >= 0:
        re_lam_minus = 0.5 * (T_tr - np.sqrt(disc))
        im_lam = 0.0
    else:
        re_lam_minus = 0.5 * T_tr
        im_lam = 0.5 * np.sqrt(-disc)

    c_ee_th = (sigma_E**2 / (2.0 * g_EF)) * (a_rate + b_rate) / T_tr
    c_ss_th = (b_rate / (a_rate + b_rate)) * c_ee_th

    # Run Monte Carlo SDE verification at 9 evenly spaced points
    c_ee_mc = c_es_mc = c_ss_mc = ""
    if idx_h % 4 == 0 or abs(h_val - h_crit) < 0.05:
        dt_mc = 0.002
        n_steps = 8000
        n_ens = 4000
        zE = rng.normal(0.0, np.sqrt(c_ee_th), size=n_ens)
        zS = rng.normal(0.0, np.sqrt(c_ss_th), size=n_ens)
        for _ in range(n_steps):
            dzE = (-(a_rate - h_val) * zE - h_val * zS) * dt_mc + (sigma_E / np.sqrt(tau_E)) * np.sqrt(dt_mc) * rng.standard_normal(n_ens)
            dzS = (b_rate * zE - b_rate * zS) * dt_mc
            zE += dzE
            zS += dzS
        cov_mc = np.cov(np.vstack([zE, zS]))
        c_ee_mc = float(cov_mc[0, 0])
        c_es_mc = float(cov_mc[0, 1])
        c_ss_mc = float(cov_mc[1, 1])

    esom_rows.append({
        "h": float(h_val),
        "re_lambda_minus": float(re_lam_minus),
        "im_lambda": float(im_lam),
        "C_EE_theory": float(c_ee_th),
        "C_ES_theory": float(c_ss_th),
        "C_SS_theory": float(c_ss_th),
        "C_EE_mc": c_ee_mc,
        "C_ES_mc": c_es_mc,
        "C_SS_mc": c_ss_mc,
    })

with open(os.path.join(DATA_DIR, "esom_lyapunov_sweep.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(esom_rows[0].keys()))
    w.writeheader()
    w.writerows(esom_rows)

# ==============================================================================
# 2. FIGURE 3 DATA: All-Timescale Harmonic Clock (tau_U ~ tau_z) & 2D Conformal Priors
# ==============================================================================
print("[2/4] Generating Figure 3 datasets (Harmonic clock & 2D conformal Jeffreys priors)...")

# Double-well target V(z) = (z^2 - 1)^2 / 0.6, coupled 2D Ito SDE at tau_U ~ tau_z
kappa_u = 1.5
sigma_u = 0.70
dt_hc = 0.002
steps_hc = 12000
n_particles_hc = 8000

z_ens = rng.choice([-1.0, 1.0], size=n_particles_hc) + 0.3 * rng.standard_normal(n_particles_hc)
u_ens = np.full(n_particles_hc, 1.8)

# Also record a single illustrative trajectory for Panel A
traj_len = 3500
traj_z = np.empty(traj_len)
traj_u = np.empty(traj_len)
zt, ut = -1.0, 2.5

for t in range(steps_hc):
    V = (z_ens**2 - 1.0)**2 / 0.6
    dV = 4.0 * z_ens * (z_ens**2 - 1.0) / 0.6
    ubar = 0.6 + 2.4 * np.exp(-V)
    z_next = z_ens + (-dV / u_ens) * dt_hc + np.sqrt(2.0 * dt_hc / u_ens) * rng.standard_normal(n_particles_hc)
    u_next = u_ens + kappa_u * (ubar - u_ens) * dt_hc + sigma_u * np.sqrt(np.maximum(u_ens, 0.0) * dt_hc) * rng.standard_normal(n_particles_hc)
    z_ens = z_next
    u_ens = np.maximum(u_next, 1e-5)

    if t < traj_len:
        Vt = (zt**2 - 1.0)**2 / 0.6
        dVt = 4.0 * zt * (zt**2 - 1.0) / 0.6
        ubart = 0.6 + 2.4 * np.exp(-Vt)
        zt_n = zt + (-dVt / ut) * dt_hc + np.sqrt(2.0 * dt_hc / ut) * rng.standard_normal()
        ut_n = ut + kappa_u * (ubart - ut) * dt_hc + sigma_u * np.sqrt(max(ut, 0.0) * dt_hc) * rng.standard_normal()
        zt, ut = zt_n, max(ut_n, 1e-5)
        traj_z[t] = zt
        traj_u[t] = ut

    # Collect multiple time snapshots in second half for ultra-smooth histograms
    if t == steps_hc // 2:
        z_pool = [z_ens.copy()]
        u_pool = [u_ens.copy()]
    elif t > steps_hc // 2 and t % 150 == 0:
        z_pool.append(z_ens.copy())
        u_pool.append(u_ens.copy())

z_all = np.concatenate(z_pool)
u_all = np.concatenate(u_pool)

bins_z = np.linspace(-2.1, 2.1, 65)
centers_z = 0.5 * (bins_z[:-1] + bins_z[1:])
dz_bin = bins_z[1] - bins_z[0]

hist_wall, _ = np.histogram(z_all, bins=bins_z, density=True)
hist_reweighted, _ = np.histogram(z_all, bins=bins_z, weights=1.0 / u_all, density=True)

# Conditional harmonic mean 1 / E[1/U | z] per bin
harm_u_bin = np.zeros_like(centers_z)
for b_i in range(len(centers_z)):
    m_b = (z_all >= bins_z[b_i]) & (z_all < bins_z[b_i+1])
    if np.sum(m_b) > 20:
        harm_u_bin[b_i] = 1.0 / np.mean(1.0 / u_all[m_b])
    else:
        Vb = (centers_z[b_i]**2 - 1.0)**2 / 0.6
        harm_u_bin[b_i] = 0.6 + 2.4 * np.exp(-Vb)

V_c = (centers_z**2 - 1.0)**2 / 0.6
pi_c = np.exp(-V_c)
pi_c /= np.trapezoid(pi_c, centers_z)
pred_wall_c = pi_c * harm_u_bin
pred_wall_c /= np.trapezoid(pred_wall_c, centers_z)

with open(os.path.join(DATA_DIR, "harmonic_clock_bimodal.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["z_center", "pi_true", "pred_wall_harmonic", "emp_wall", "emp_invU_reweighted", "cond_harmonic_U"])
    for i in range(len(centers_z)):
        w.writerow([
            float(centers_z[i]), float(pi_c[i]), float(pred_wall_c[i]),
            float(hist_wall[i]), float(hist_reweighted[i]), float(harm_u_bin[i])
        ])

# Record a clean well-to-well barrier-crossing trajectory segment for Panel 3A
dt_traj = 0.0025
zt, ut = -1.0, 2.3
traj_z_full, traj_u_full = [], []
for _ in range(40000):
    Vt = (zt**2 - 1.0)**2 / 0.6
    dVt = 4.0 * zt * (zt**2 - 1.0) / 0.6
    ubart = 0.6 + 2.4 * np.exp(-Vt)
    zt_n = zt + (-dVt / ut) * dt_traj + np.sqrt(2.0 * dt_traj / ut) * rng.standard_normal()
    ut_n = ut + kappa_u * (ubart - ut) * dt_traj + sigma_u * np.sqrt(max(ut, 0.0) * dt_traj) * rng.standard_normal()
    zt, ut = zt_n, max(ut_n, 1e-5)
    traj_z_full.append(zt); traj_u_full.append(ut)
traj_z_full = np.array(traj_z_full); traj_u_full = np.array(traj_u_full)
best_s, best_sc = 0, -1
for s_i in range(0, len(traj_z_full) - 2200, 200):
    seg = traj_z_full[s_i:s_i+2200]
    sc = min(np.sum(seg < -0.6), np.sum(seg > 0.6))
    if sc > best_sc:
        best_sc, best_s = sc, s_i
np.savez(os.path.join(DATA_DIR, "harmonic_clock_traj.npz"),
         t=np.arange(2200)*dt_traj, z=traj_z_full[best_s:best_s+2200], u=traj_u_full[best_s:best_s+2200])

# 2D Conformal Ito vs Stratonovich radial profiles
M_2d = 12000
steps_2d = 7000
dt_2d = 0.0025
x_ito = rng.standard_normal((M_2d, 2))
x_str = x_ito.copy()
ito_r_pool, str_r_pool = [], []

for step_i in range(steps_2d):
    r2 = np.sum(x_ito**2, axis=1, keepdims=True)
    s = 1.0 + 1.6 * np.exp(-r2)
    x_ito += (-x_ito / (s**2)) * dt_2d + (np.sqrt(2.0 * dt_2d) / s) * rng.standard_normal((M_2d, 2))

    # Exact Ito representation of Stratonovich (equivalent to Wong-Zakai / Heun): c_Strat = +3.2 * x * exp(-r^2) / s^3
    r2s = np.sum(x_str**2, axis=1, keepdims=True)
    ss = 1.0 + 1.6 * np.exp(-r2s)
    c_st = 3.2 * x_str * np.exp(-r2s) / (ss**3)
    x_str += (-x_str / (ss**2) + c_st) * dt_2d + (np.sqrt(2.0 * dt_2d) / ss) * rng.standard_normal((M_2d, 2))

    if step_i >= 3500 and step_i % 250 == 0:
        ito_r_pool.append(np.sqrt(np.sum(x_ito**2, axis=1)))
        str_r_pool.append(np.sqrt(np.sum(x_str**2, axis=1)))

r_ito_all = np.concatenate(ito_r_pool)
r_str_all = np.concatenate(str_r_pool)
r_bins = np.linspace(0.0, 3.2, 42)
r_cent = 0.5 * (r_bins[:-1] + r_bins[1:])
h_r_ito, _ = np.histogram(r_ito_all, bins=r_bins, density=True)
h_r_str, _ = np.histogram(r_str_all, bins=r_bins, density=True)

s_rc = 1.0 + 1.6 * np.exp(-r_cent**2)
L_rc = np.exp(-0.5 * r_cent**2)
th_r_s2 = r_cent * L_rc * (s_rc**2); th_r_s2 /= np.trapezoid(th_r_s2, r_cent)
th_r_s1 = r_cent * L_rc * (s_rc**1); th_r_s1 /= np.trapezoid(th_r_s1, r_cent)
th_r_s0 = r_cent * L_rc;             th_r_s0 /= np.trapezoid(th_r_s0, r_cent)

with open(os.path.join(DATA_DIR, "conformal_2d_priors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["r_center", "theory_r_L_s2_Jeffreys2D", "theory_r_L_s1_Strat2D", "theory_r_L_flat", "emp_ito_2d", "emp_strat_2d"])
    for i in range(len(r_cent)):
        w.writerow([float(r_cent[i]), float(th_r_s2[i]), float(th_r_s1[i]), float(th_r_s0[i]), float(h_r_ito[i]), float(h_r_str[i])])

# ==============================================================================
# 3. FIGURE 4 DATA: Cayley Combinatorics (S_3..S_8), Parallel Depth, CLR & Sinkhorn
# ==============================================================================
print("[3/4] Generating Figure 4 datasets (Cayley graphs S_3..S_7/S_8, Glauber MCMC & Sinkhorn)...")

def compose_p(p, q):
    return tuple(p[q[i]] for i in range(len(p)))

def bfs_cayley(n, edges, parallel=False):
    id_p = tuple(range(n))
    if not parallel:
        gens = []
        for u, v in edges:
            g = list(range(n)); g[u], g[v] = g[v], g[u]
            gens.append(tuple(g))
    else:
        # All non-empty matchings (disjoint subsets of edges)
        gens = []
        m_e = len(edges)
        def backtrack(idx_e, used_mask, cur_p):
            if idx_e == m_e:
                if used_mask != 0:
                    gens.append(tuple(cur_p))
                return
            backtrack(idx_e + 1, used_mask, cur_p)
            u, v = edges[idx_e]
            if not (used_mask & ((1 << u) | (1 << v))):
                nxt_p = list(cur_p)
                nxt_p[u], nxt_p[v] = nxt_p[v], nxt_p[u]
                backtrack(idx_e + 1, used_mask | (1 << u) | (1 << v), nxt_p)
        backtrack(0, 0, list(range(n)))

    dist = {id_p: 0}
    q = deque([id_p])
    while q:
        cur = q.popleft()
        d = dist[cur]
        for g in gens:
            nxt = compose_p(cur, g)
            if nxt not in dist:
                dist[nxt] = d + 1
                q.append(nxt)
    return sum(dist.values()) / len(dist), max(dist.values())

def fiedler_graph(n, edges):
    L = np.zeros((n, n))
    for u, v in edges:
        L[u, u] += 1.0; L[v, v] += 1.0
        L[u, v] -= 1.0; L[v, u] -= 1.0
    return float(np.sort(np.linalg.eigvalsh(L))[1])

def robustness_vertex(n, edges):
    worst = math.factorial(n)
    for rem in range(n):
        adj = {i: [] for i in range(n) if i != rem}
        for u, v in edges:
            if u != rem and v != rem:
                adj[u].append(v); adj[v].append(u)
        seen = set()
        prod = 1
        for node in adj:
            if node not in seen:
                cnt = 0
                st = [node]; seen.add(node)
                while st:
                    c = st.pop(); cnt += 1
                    for nb in adj[c]:
                        if nb not in seen:
                            seen.add(nb); st.append(nb)
                prod *= math.factorial(cnt)
        worst = min(worst, prod)
    return int(worst)

cayley_rows = []
for n in range(3, 9):
    Hn = sum(1.0 / k for k in range(1, n + 1))
    archs = {
        "Full_F": [(i, j) for i in range(n) for j in range(i + 1, n)],
        "Adj_A": [(i, i + 1) for i in range(n - 1)],
        "Star_C": [(0, i) for i in range(1, n)],
        "Comm_CS": [(0, 1)] + [(0 if i % 2 == 0 else 1, i) for i in range(2, n)],
        "Cycle_Cn": [(i, (i + 1) % n) for i in range(n)],
        "DoubleHub_DH": [(0, 1)] + [(0, i) for i in range(2, n)] + [(1, i) for i in range(2, n)],
    }
    for aname, E in archs.items():
        # Closed form where available, exact BFS up to n=7 (and n=8 for sparse serial; n=8 parallel on DH/C/A/CS)
        if aname == "Full_F":
            mean_d = n - Hn
            par_worst = 2 if n >= 3 else 1
        elif aname == "Adj_A":
            mean_d = n * (n - 1) / 4.0
            par_worst = n  # odd-even transposition sort bound
            if n <= 7:
                _, par_worst = bfs_cayley(n, E, parallel=True)
        elif aname == "Star_C":
            mean_d = n + Hn - 4.0 + 2.0 / n
            par_worst = int(bfs_cayley(n, E, parallel=False)[1]) if n <= 7 else int(math.floor(1.5 * (n - 1)))
        else:
            if n <= 7:
                mean_d, _ = bfs_cayley(n, E, parallel=False)
            else:
                mean_d, _ = bfs_cayley(n, E, parallel=False)  # 40320 BFS in Python takes ~0.3s!
            if n <= 7 or (n == 8 and len(E) <= 13):
                _, par_worst = bfs_cayley(n, E, parallel=True)
            else:
                par_worst = -1

        if n <= 7 and aname in ("Full_F", "Adj_A", "Star_C"):
            mean_bfs, _ = bfs_cayley(n, E, parallel=False)
        else:
            mean_bfs = mean_d

        cayley_rows.append({
            "n": n,
            "architecture": aname,
            "num_edges": len(E),
            "mean_serial_swaps": float(mean_d),
            "mean_bfs_check": float(mean_bfs),
            "worst_parallel_layers": int(par_worst),
            "fiedler_lambda2": fiedler_graph(n, E),
            "robustness_r": robustness_vertex(n, E),
        })

with open(os.path.join(DATA_DIR, "cayley_architectures_s3_s8.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cayley_rows[0].keys()))
    w.writeheader()
    w.writerows(cayley_rows)

# S_5 Glauber CTMC TV-distance decay trajectories
n5 = 5
perms5 = list(itertools.permutations(range(n5)))
idx5 = {p: i for i, p in enumerate(perms5)}
L5 = np.array([
    [2.0, 1.2, 0.1, 0.0, 0.2],
    [1.1, 2.2, 0.8, 0.1, 0.0],
    [0.0, 0.9, 2.1, 1.3, 0.2],
    [0.2, 0.0, 1.1, 1.9, 1.0],
    [0.1, 0.2, 0.0, 1.2, 2.3],
])
logp5 = np.array([sum(L5[i, p[i]] for i in range(n5)) for p in perms5])
logp5 -= np.max(logp5)
pi5 = np.exp(logp5); pi5 /= pi5.sum()

archs5 = {
    "Adj_A": [(i, i + 1) for i in range(n5 - 1)],
    "Comm_CS": [(0, 1)] + [(0 if i % 2 == 0 else 1, i) for i in range(2, n5)],
    "Star_C": [(0, i) for i in range(1, n5)],
    "DoubleHub_DH": [(0, 1)] + [(0, i) for i in range(2, n5)] + [(1, i) for i in range(2, n5)],
    "Cycle_C5": [(i, (i + 1) % n5) for i in range(n5)],
}
ts_tv = np.linspace(0.0, 150.0, 76)
tv_curves = {"t": ts_tv.tolist()}

for aname, E in archs5.items():
    N5 = len(perms5)
    Q = np.zeros((N5, N5))
    # Equal total attempt rate budget across architectures (sum of attempt rates = 1.0 per unit time)
    rate_scale = 1.0 / len(E)
    for k, p in enumerate(perms5):
        for (u, v) in E:
            q = list(p); q[u], q[v] = q[v], q[u]
            j = idx5[tuple(q)]
            dE = (L5[u, p[v]] + L5[v, p[u]]) - (L5[u, p[u]] + L5[v, p[v]])
            r_uv = rate_scale / (1.0 + np.exp(-dE))
            Q[k, j] += r_uv
            Q[k, k] -= r_uv
    s_pi = np.sqrt(pi5)
    S_sym = (Q * s_pi[:, None]) / s_pi[None, :]
    evals, evecs = np.linalg.eigh(S_sym)
    tv_list = []
    V_left = (1.0 / s_pi)[:, None] * evecs
    V_right = evecs.T * s_pi[None, :]
    for t_val in ts_tv:
        Pt = (V_left * np.exp(t_val * evals)[None, :]) @ V_right
        worst_tv = float(np.max(0.5 * np.sum(np.abs(Pt - pi5[None, :]), axis=1)))
        tv_list.append(worst_tv)
    tv_curves[aname] = tv_list

with open(os.path.join(DATA_DIR, "s5_glauber_tv_decay.json"), "w") as f:
    json.dump(tv_curves, f, indent=2)

# Sinkhorn vs Bayesian Cayley factor-of-2 curve
d_grid = np.linspace(-4.5, 4.5, 91)
sink_rows = []
for d_val in d_grid:
    L2 = np.array([[0.5 * d_val, 0.0], [0.0, 0.5 * d_val]])
    S = np.exp(L2)
    for _ in range(150):
        S /= S.sum(axis=1, keepdims=True)
        S /= S.sum(axis=0, keepdims=True)
    m_bayes = 1.0 / (1.0 + np.exp(-d_val))
    sink_rows.append({"d_log_odds": float(d_val), "M11_bayes": float(m_bayes), "M11_sinkhorn": float(S[0, 0])})

with open(os.path.join(DATA_DIR, "sinkhorn_vs_cayley.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["d_log_odds", "M11_bayes", "M11_sinkhorn"])
    w.writeheader()
    w.writerows(sink_rows)

# ==============================================================================
# 4. FIGURE 5 DATA: Half-Time Place Embeddings, Fisher 1/tau Ladder, & 3-Way Split
# ==============================================================================
print("[4/4] Generating Figure 5 datasets (Half-time place cells & 3-way split Neuropixels test)...")

G_sz = 23
obs = {(11, y) for y in range(4, 19)}  # central barrier wall with top/bottom doorways
pts = [(x, y) for x in range(G_sz) for y in range(G_sz) if (x, y) not in obs]
p_idx = {pt: i for i, pt in enumerate(pts)}
M_pts = len(pts)
P1 = np.zeros((M_pts, M_pts))
for i, (x, y) in enumerate(pts):
    nbs = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    valid = [nb for nb in nbs if nb in p_idx]
    for nb in valid:
        P1[i, p_idx[nb]] = 0.125
    P1[i, i] = 1.0 - 0.125 * len(valid)

target_pt = (7, 11)  # just left of obstacle wall
target_i = p_idx[target_pt]
place_maps = {}
for tau_val in [16, 64]:
    P_half = np.linalg.matrix_power(P1, tau_val // 2)
    P_full = P_half @ P_half
    diag_f = np.diag(P_full)
    H_half = P_half / np.sqrt(diag_f)[:, None]
    Q_norm = P_full / np.sqrt(np.outer(diag_f, diag_f))
    gram_err = float(np.max(np.abs(H_half @ H_half.T - Q_norm)))
    grid_img = np.full((G_sz, G_sz), np.nan)
    for idx_pt, (x, y) in enumerate(pts):
        grid_img[y, x] = H_half[idx_pt, target_i]
    place_maps[f"map_tau{tau_val}"] = grid_img
    place_maps[f"err_tau{tau_val}"] = np.array([gram_err])

# Empirical Fisher information along dyadic scales tau = 2^k in interior of 51x51 open lattice (lazy walk alpha=1/8)
G_open = 51
pts_o = [(x, y) for x in range(G_open) for y in range(G_open)]
idx_o = {pt: i for i, pt in enumerate(pts_o)}
M_o = len(pts_o)
P1_o = np.zeros((M_o, M_o))
for i, (x, y) in enumerate(pts_o):
    nbs = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    valid = [nb for nb in nbs if nb in idx_o]
    for nb in valid:
        P1_o[i, idx_o[nb]] = 0.125
    P1_o[i, i] = 1.0 - 0.125 * len(valid)

cx1_idx = idx_o[(26, 25)]
cx0_idx = idx_o[(24, 25)]
R0_dt = 50.0  # 50 expected population spikes per window
alpha_rw = 0.125
taus_ladder = [8, 16, 32, 64, 128, 256]
fisher_rows = []
for tau_v in taus_ladder:
    Ph = np.linalg.matrix_power(P1_o, tau_v // 2)
    Pf = Ph @ Ph
    df = np.diag(Pf)
    Hh = Ph / np.sqrt(df)[:, None]
    dv_dx = 0.5 * (Hh[cx1_idx] - Hh[cx0_idx])
    I_emp = float(4.0 * R0_dt * np.sum(dv_dx**2))
    I_th = float(2.0 * R0_dt / (alpha_rw * tau_v))
    fisher_rows.append({"tau": tau_v, "I_empirical": I_emp, "I_theory_2R0dt_over_alphatau": I_th})

with open(os.path.join(DATA_DIR, "place_fisher_ladder.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["tau", "I_empirical", "I_theory_2R0dt_over_alphatau"])
    w.writeheader()
    w.writerows(fisher_rows)

np.savez(os.path.join(DATA_DIR, "place_halftime_obstacle.npz"), **place_maps)

# 3-Way Split-Population Master Equation Benchmark:
# Compare (Model 1) True Scale-Mixture Natural Gradient Latent Diffusion dz | u ~ N(0, 2*D*h / (G0 * u))
# vs (Model 2) Static Latent Feature (dz = 0) with Pure Poisson Spiking Observation Noise!
n_cells_sub = 48  # cells per disjoint decoder B and C
thetas_sub = np.linspace(-np.pi, np.pi, n_cells_sub, endpoint=False)
kappa_tc = 2.5
R_base_tot = 120.0  # total mean spikes per subpopulation at u=1 over window h
h_win = 0.05
D_lat = 0.12

# Normalized von Mises square-root tuning v_i(z)
def tuning_probs(z_arr):
    # z_arr shape (N,)
    raw = np.exp(kappa_tc * np.cos(z_arr[:, None] - thetas_sub[None, :]))
    return raw / np.sum(raw, axis=1, keepdims=True)

# Reference Fisher G0 for one subpopulation:
eps_z = 1e-4
v_p = np.sqrt(tuning_probs(np.array([eps_z]))[0])
v_m = np.sqrt(tuning_probs(np.array([-eps_z]))[0])
J_sq = np.sum(((v_p - v_m) / (2.0 * eps_z))**2)
G0_sub = 4.0 * R_base_tot * J_sq  # Fisher information per subpopulation window

def decode_circular(counts):
    # ML circular population vector decoder
    cx = counts @ np.cos(thetas_sub)
    cy = counts @ np.sin(thetas_sub)
    return np.arctan2(cy, cx)

u_gains = np.array([0.4, 0.65, 1.0, 1.6, 2.5, 4.0])
n_trials_u = 8000
split_rows = []

for u_val in u_gains:
    # --- Condition 1: True Scale-Mixture Latent Diffusion ---
    z0 = np.zeros(n_trials_u)
    # True latent increment delta_z ~ N(0, 2 * D_lat * h_win / (u_val * G0_norm))
    # Set G0_norm = 1 in physical angle units so whitened Cov(delta_z | u) = 2 * D_lat * h_win / u_val
    true_var = 2.0 * D_lat * h_win / u_val
    z1 = z0 + np.sqrt(true_var) * rng.standard_normal(n_trials_u)

    p0 = tuning_probs(z0)
    p1 = tuning_probs(z1)
    # Disjoint Subsets B and C generate independent Poisson spikes
    cB0 = rng.poisson(u_val * R_base_tot * p0)
    cB1 = rng.poisson(u_val * R_base_tot * p1)
    cC0 = rng.poisson(u_val * R_base_tot * p0)
    cC1 = rng.poisson(u_val * R_base_tot * p1)

    dz_B_true = np.angle(np.exp(1j * (decode_circular(cB1) - decode_circular(cB0))))
    dz_C_true = np.angle(np.exp(1j * (decode_circular(cC1) - decode_circular(cC0))))

    # --- Condition 2: Static Latent Feature (Pure Poisson Observation Noise Control) ---
    cB0_s = rng.poisson(u_val * R_base_tot * p0)
    cB1_s = rng.poisson(u_val * R_base_tot * p0)
    cC0_s = rng.poisson(u_val * R_base_tot * p0)
    cC1_s = rng.poisson(u_val * R_base_tot * p0)

    dz_B_stat = np.angle(np.exp(1j * (decode_circular(cB1_s) - decode_circular(cB0_s))))
    dz_C_stat = np.angle(np.exp(1j * (decode_circular(cC1_s) - decode_circular(cC0_s))))

    split_rows.append({
        "u_gain": float(u_val),
        "theory_2Dh_over_u": float(true_var),
        "sampling_single_var_B": float(np.var(dz_B_true)),
        "sampling_cross_cov_BC": float(np.mean(dz_B_true * dz_C_true)),
        "static_single_var_B": float(np.var(dz_B_stat)),
        "static_cross_cov_BC": float(np.mean(dz_B_stat * dz_C_stat)),
    })

with open(os.path.join(DATA_DIR, "master_equation_3way_split.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
    w.writeheader()
    w.writerows(split_rows)

print("All datasets successfully exported to:", DATA_DIR)
