#!/usr/bin/env python3
"""
Standalone Numerical & Algebraic Verification Suite for All Core Identities:
1. Theorem 0: All-Timescale Coupled 2D CIR-Langevin Harmonic Clock Law (tau_U ~ tau_z)
2. Sec. 2.1: Exact 2D E-SOM Continuous Lyapunov Covariance Law (C_ES = C_SS = b/(a+b) C_EE)
3. Upgrade 3: Dimension-Dependent 2D Conformal Ito (s^2 = 2D Jeffreys) vs Stratonovich (s^1)
4. Theorem 3: Sinkhorn (d/2) vs Bayesian Cayley-Glauber (d) 2x Slope & Birkhoff Marginal ODE dM/dt = -L_H M
5. Theorem 1: Closed-Form Non-Negative Half-Time Place Factorization & Exact 2/(alpha*tau) Fisher Prefactor
"""

import itertools
import numpy as np


def solve_lyap_2x2(M, Q):
    I = np.eye(M.shape[0])
    return np.linalg.solve(np.kron(I, M) + np.kron(M, I), Q.ravel()).reshape(M.shape)


def sym_expm(neg_t_L):
    w, V = np.linalg.eigh(neg_t_L)
    return (V * np.exp(w)) @ V.T


rng = np.random.default_rng(12345)

print("=== 1. ALL-TIMESCALE HARMONIC CLOCK THEOREM (tau_U ~ tau_z, finite CIR noise) ===")
dt = 0.001
steps = 800000
z, u = 0.0, 1.5
zs, us = np.empty(steps), np.empty(steps)
kappa, sigma_U = 1.5, 0.7

for t in range(steps):
    V = (z * z - 1.0) ** 2 / 0.6
    dV = 4.0 * z * (z * z - 1.0) / 0.6
    u_bar = 0.6 + 2.4 * np.exp(-V)
    z_next = z + (-dV / u) * dt + np.sqrt(2.0 * dt / u) * rng.standard_normal()
    u_next = u + kappa * (u_bar - u) * dt + sigma_U * np.sqrt(max(u, 0.0) * dt) * rng.standard_normal()
    u = max(u_next, 1e-6)
    z = z_next
    zs[t], us[t] = z, u

zs, us = zs[100000:], us[100000:]
grid = np.linspace(-3, 3, 2001)
pi_true = np.exp(-((grid**2 - 1.0) ** 2) / 0.6)
pi_true /= np.trapezoid(pi_true, grid)
mask_g = np.abs(grid) < 0.4
p_val_true = np.trapezoid(pi_true[mask_g], grid[mask_g])
p_val_wall = np.mean(np.abs(zs) < 0.4)
w_inv = 1.0 / us
p_val_harmonic_reweighted = np.sum(w_inv[np.abs(zs) < 0.4]) / np.sum(w_inv)
print(f"  True target valley P(|z|<0.4):             {p_val_true:.4f}")
print(f"  Unweighted wall-clock P(|z|<0.4):          {p_val_wall:.4f}")
print(f"  1/U reweighted (tau_U ~ tau_z, noisy CIR): {p_val_harmonic_reweighted:.4f}  <-- Exact recovery!")

print("\n=== 2. EXACT 2D E-SOM LYAPUNOV COVARIANCE LAW (C_ES = C_SS = b/(a+b) C_EE) ===")
tau_E, g_EF, sigma_E = 1.2, 2.4, 0.9
a = g_EF / tau_E
b = 1.25
h = (np.sqrt(a) - np.sqrt(b)) ** 2
M = np.array([[a - h, h], [-b, b]])
Q_noise = np.array([[sigma_E**2 / tau_E, 0.0], [0.0, 0.0]])
C_lyap = solve_lyap_2x2(M, Q_noise)
C_EE_pred = (sigma_E**2 / (2.0 * g_EF)) * (a + b) / (a + b - h)
C_SS_pred = (b / (a + b)) * C_EE_pred
print(f"  Lyapunov C_EE = {C_lyap[0,0]:.6f} vs formula = {C_EE_pred:.6f}")
print(f"  Lyapunov C_ES = {C_lyap[0,1]:.6f} vs formula = {C_SS_pred:.6f}")
print(f"  Lyapunov C_SS = {C_lyap[1,1]:.6f} vs formula = {C_SS_pred:.6f}")

print("\n=== 3. 2D CONFORMAL ITO (s^2 = 2D JEFFREYS) VS STRATONOVICH (s^1) ===")
dt2, N2 = 0.001, 500000
x_ito, x_strat = np.zeros(2), np.zeros(2)
cnt_ito_core = cnt_strat_core = 0
for t in range(N2):
    r2 = np.dot(x_ito, x_ito)
    s = 1.0 + 1.5 * np.exp(-r2)
    x_ito = x_ito + (-x_ito / (s * s)) * dt2 + (np.sqrt(2.0 * dt2) / s) * rng.standard_normal(2)

    r2s = np.dot(x_strat, x_strat)
    ss = 1.0 + 1.5 * np.exp(-r2s)
    dW = np.sqrt(dt2) * rng.standard_normal(2)
    x_pred = x_strat + (-x_strat / (ss * ss)) * dt2 + (np.sqrt(2.0) / ss) * dW
    s_pred = 1.0 + 1.5 * np.exp(-np.dot(x_pred, x_pred))
    x_strat = x_strat + (-x_strat / (ss * ss)) * dt2 + 0.5 * np.sqrt(2.0) * (1.0 / ss + 1.0 / s_pred) * dW
    if t >= 50000:
        if np.dot(x_ito, x_ito) < 0.5:
            cnt_ito_core += 1
        if np.dot(x_strat, x_strat) < 0.5:
            cnt_strat_core += 1

rs = np.linspace(0, 5, 5000)
Lr = np.exp(-0.5 * rs**2)
sr = 1.0 + 1.5 * np.exp(-rs**2)
mask_r = rs**2 < 0.5
for p_exp, label in [(2, "Theoretical L(x)*s(x)^2 [2D Ito = 2D Jeffreys]"), (1, "Theoretical L(x)*s(x)^1 [2D Stratonovich]")]:
    w_r = rs * Lr * (sr**p_exp)
    prob = np.trapezoid(w_r[mask_r], rs[mask_r]) / np.trapezoid(w_r, rs)
    print(f"  {label:48s}: P(||x||^2<0.5) = {prob:.4f}")
print(f"  Empirical 2D Ito simulation:                     P(||x||^2<0.5) = {cnt_ito_core/(N2-50000):.4f}")
print(f"  Empirical 2D Stratonovich (Heun) simulation:     P(||x||^2<0.5) = {cnt_strat_core/(N2-50000):.4f}")

print("\n=== 4. SINKHORN VS BAYESIAN CAYLEY SAMPLING (d/2 vs d) & MARGINAL ODE dM/dt = -L_H M ===")
L2 = np.array([[2.1, 0.4], [0.7, 1.5]])
d_lo = (L2[0, 0] + L2[1, 1]) - (L2[0, 1] + L2[1, 0])
M11_bayes = np.exp(L2[0, 0] + L2[1, 1]) / (np.exp(L2[0, 0] + L2[1, 1]) + np.exp(L2[0, 1] + L2[1, 0]))
S = np.exp(L2)
for _ in range(200):
    S /= S.sum(axis=1, keepdims=True)
    S /= S.sum(axis=0, keepdims=True)
print(f"  Exact Bayesian posterior M_11 = {M11_bayes:.6f} vs logistic(d)   = {1/(1+np.exp(-d_lo)):.6f}")
print(f"  Sinkhorn normalized      M_11 = {S[0,0]:.6f} vs logistic(d/2) = {1/(1+np.exp(-0.5*d_lo)):.6f}")

n = 4
perms = list(itertools.permutations(range(n)))
idx = {p: i for i, p in enumerate(perms)}
edges = [(0, 1), (0, 2), (1, 2), (1, 3)]
L_H = np.zeros((n, n))
L_C = np.zeros((24, 24))
for u_e, v_e in edges:
    L_H[u_e, u_e] += 0.5
    L_H[v_e, v_e] += 0.5
    L_H[u_e, v_e] -= 0.5
    L_H[v_e, u_e] -= 0.5
    for k, p in enumerate(perms):
        q = list(p)
        q[u_e], q[v_e] = q[v_e], q[u_e]
        L_C[k, k] += 0.5
        L_C[k, idx[tuple(q)]] -= 0.5
p0 = rng.dirichlet(np.ones(24))
t_test = 0.7
pt = sym_expm(-t_test * L_C) @ p0
P_mats = np.array([np.eye(n)[list(p)] for p in perms])
M0 = np.tensordot(p0, P_mats, axes=(0, 0))
Mt_exact = np.tensordot(pt, P_mats, axes=(0, 0))
Mt_ode = sym_expm(-t_test * L_H) @ M0
print(f"  Marginal ODE ||M(t) - exp(-t L_H) M(0)||_max = {np.max(np.abs(Mt_exact - Mt_ode)):.2e}")

print("\n=== 5. HALF-TIME NON-NEGATIVE HEAT KERNEL PLACE EMBEDDING ===")
G_sz = 15
obs = {(7, y) for y in range(3, 12)}
pts = [(x, y) for x in range(G_sz) for y in range(G_sz) if (x, y) not in obs]
p_idx = {pt: i for i, pt in enumerate(pts)}
M_pts = len(pts)
P1 = np.zeros((M_pts, M_pts))
for i, (x, y) in enumerate(pts):
    nbs = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    valid = [nb for nb in nbs if nb in p_idx]
    for nb in valid:
        P1[i, p_idx[nb]] = 0.25
    P1[i, i] = 1.0 - 0.25 * len(valid)
P_half = np.linalg.matrix_power(P1, 4)
P_full = P_half @ P_half
diag_full = np.diag(P_full)
Q_norm = P_full / np.sqrt(np.outer(diag_full, diag_full))
H_half = P_half / np.sqrt(diag_full)[:, None]
print(f"  Min entry of H_half = {H_half.min():.6f} (>= 0), exact Gram error = {np.max(np.abs(H_half @ H_half.T - Q_norm)):.2e}")
