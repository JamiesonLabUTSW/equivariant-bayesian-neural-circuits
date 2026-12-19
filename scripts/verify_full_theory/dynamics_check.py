"""Check contrast, covariance, sampling clocks, AIS and noise conventions.

Run dynamics_check.py [data_directory] with the Python standard library.
The four CSVs contain released summaries. This audit does not rerun the SDEs.
"""
import argparse
import csv
from math import cos, exp, isclose, isfinite, log, pi, sqrt
from pathlib import Path


def close(x, y, tol=1e-10):
    assert isclose(x, y, rel_tol=tol, abs_tol=tol), f"{x} differs from {y} beyond {tol}"


def normalized(values):
    mass = sum(values)
    if mass <= 0 or min(values) < 0:
        raise ValueError("Expected a nonnegative measure with positive mass")
    return [x / mass for x in values]


def tv(p, q):
    assert len(p) == len(q)
    return 0.5 * sum(abs(x - y) for x, y in zip(normalized(p), normalized(q)))


def contrast_grid():
    J = 0.6 / sqrt(2)
    B0 = 25 / sqrt(pi)
    for i in range(45):
        drive = 10 ** (-0.3 + 3 * i / 44)
        row = [drive]
        for B, C in [(0, B0 / sqrt(2)), (B0, 0), (B0, 0.0025 * B0)]:
            # Solve by bracketing, independently of the original fixed-point update.
            lower, upper = drive, drive * 2
            for _ in range(60):
                u = (lower + upper) / 2
                rate = u**2 / (1 + B * u + C * u**2)
                if drive + J * rate > u:
                    lower = u
                else:
                    upper = u
            close(u, drive + J * rate)
            row.extend((u / drive, rate / drive))
        yield row


def covariance(h, a=2.2, b=1.1, q=0.85**2):
    T = a + b - h
    if T <= 0:
        raise ValueError("A stationary covariance requires positive trace")
    disc = T**2 - 4 * a * b
    rate = (T - sqrt(max(0, disc))) / 2
    frequency = sqrt(max(0, -disc)) / 2
    ee = q * (a + b) / (2 * a * T)
    es = ss = b * ee / (a + b)
    close(2 * ((a - h) * ee + h * es), q)
    close(T * es + h * ss - b * ee, 0)
    close(2 * b * (ss - es), 0)
    return rate, frequency, ee, es, ss


def reverse_paths(protocol):
    """Start at pi_T and prepend states using the equilibrium adjoint of each K_t."""
    final = protocol[-1][0]
    paths = {(x,): p for x, p in enumerate(final)}
    for target, kernel in reversed(protocol):
        # Reverse the transition at beta_t BEFORE undoing the annealing step.
        reverse = [[px * kernel[x][y] / py for x, px in enumerate(target)]
                   for y, py in enumerate(target)]
        for row in reverse:
            close(sum(row), 1, 1e-14)
        paths = {(x,) + path: mass * prob
                 for path, mass in paths.items() for x, prob in enumerate(reverse[path[0]])}
    return paths


def check_ais(cue):
    # Enumerate full trajectories so the two path laws can be compared pointwise.
    prior, likelihood = [0.75, 0.25], [0.2 * cue, 0.8 * cue]
    protocol = []
    paths = {(x,): (p, 0.0) for x, p in enumerate(prior)}
    last = 0.0
    for beta in (0.25, 0.65, 1.0):
        target = normalized([p * L**beta for p, L in zip(prior, likelihood)])
        kernel = [[0.7 * (x == y) + 0.3 * target[y] for y in range(2)] for x in range(2)]
        protocol.append((target, kernel))
        paths = {path + (y,): (mass * prob, work - (beta - last) * log(likelihood[path[-1]]))
                 for path, (mass, work) in paths.items() for y, prob in enumerate(kernel[path[-1]])}
        last = beta
    reverse = reverse_paths(protocol)
    assert len(paths) == 16 and paths.keys() == reverse.keys()
    close(sum(p for p, _ in paths.values()), 1, 1e-14)
    close(sum(reverse.values()), 1, 1e-14)

    ratio = sum(p * L for p, L in zip(prior, likelihood)) / sum(prior)
    close(sum(p * exp(-w) for p, w in paths.values()), ratio, 1e-14)
    for state, mass in enumerate(target):
        weighted = sum(p * exp(-w) for path, (p, w) in paths.items() if path[-1] == state)
        close(weighted, ratio * mass, 1e-14)

    # Crooks: log(P_F/P_R) = W - delta_F, with delta_F = -log(Z_T/Z_0).
    delta_f = -log(ratio)
    for path, (p, w) in paths.items():
        close(log(p / reverse[path]), w - delta_f, 1e-14)
    mean_work = sum(p * w for p, w in paths.values())
    kl = sum(p * log(p / reverse[path]) for path, (p, _) in paths.items())
    assert kl > 0
    close(kl, mean_work - delta_f, 1e-14)
    print(f"AIS cue {cue} over {len(paths)} paths, Z_T/Z_0 {ratio:.6f}, "
          f"mean work {mean_work:.9f}, KL {kl:.9f}")
    return log(ratio), target[1]


def read_csv(folder, name, expected_rows, width):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(s) if s else None for s in row] for row in reader]
    assert len(rows) == expected_rows and all(len(r) == width for r in rows), name
    assert all(x is None or isfinite(x) for row in rows for x in row), name
    return rows


def check_csv(folder, grid):
    for row, predicted in zip(read_csv(folder, "can_contrast_scaling", 45, 7), grid):
        for observed, expected in zip(row, predicted):
            close(observed, expected)
    errors = []
    for i, row in enumerate(read_csv(folder, "esom_lyapunov_sweep", 36, 9)):
        close(row[0], i * 2.97 / 35)
        for observed, expected in zip(row[1:6], covariance(row[0])):
            close(observed, expected)
        # Every fourth coupling and the extra sample near critical damping.
        sampled = i % 4 == 0 or i == 2
        assert all((v is not None) == sampled for v in row[6:]), f"Bad MC entries at h={row[0]}"
        if sampled:
            ee, es, ss = row[6:]
            assert ee * ss > es**2, f"Indefinite sample covariance at h={row[0]}"
            for theory, observed in zip(row[3:6], row[6:]):
                error = abs(observed / theory - 1)
                # Regression bound for these fixed Monte Carlo draws.
                assert error < .05, f"Relative covariance error {error:.2%} at h={row[0]}"
                errors.append(error)
    assert len(errors) == 30
    print(f"Maximum relative error across 10 simulated covariance matrices {max(errors):.6f}")

    rows = read_csv(folder, "harmonic_clock_bimodal", 64, 6)
    z, pi_csv, predicted, wall, corrected, gain = zip(*rows)
    for i, x in enumerate(z):
        close(x, -2.1 + (i + .5) * 4.2 / 64)
    assert min(gain) > 0
    target = [exp(-(x*x - 1)**2 / 0.6) for x in z]
    close(tv(target, pi_csv), 0)
    close(tv([p * u for p, u in zip(target, gain)], predicted), 0)
    distances = [tv(target, p) for p in (wall, corrected)]
    assert distances[1] < distances[0]
    central = [sum(normalized(p)[26:38]) for p in (target, wall, corrected)]
    for observed, reported in zip(distances + central, [0.0212, 0.0061, 0.1138, 0.0992, 0.1150]):
        close(observed, reported, 5e-5)
    print("Double-well TV (wall, inverse gain)", distances)
    print("Mass of central 12 bins (target, wall, inverse gain)", central)

    rows = read_csv(folder, "conformal_2d_priors", 41, 6)
    r, ito_csv, strat_csv, flat_csv, ito_emp, strat_emp = zip(*rows)
    for i, x in enumerate(r):
        close(x, (i + .5) * 3.2 / 41)
    ito, strat, flat = [[x * exp(-0.5*x*x) * (1 + 1.6 * exp(-x*x))**k for x in r]
                        for k in (2, 1, 0)]
    close(tv(ito, ito_csv) + tv(strat, strat_csv) + tv(flat, flat_csv), 0)
    matched = tv(ito, ito_emp), tv(strat, strat_emp)
    swapped = tv(strat, ito_emp), tv(ito, strat_emp)
    close(matched[0], 0.0051, 5e-5)
    close(matched[1], 0.0055, 5e-5)
    assert max(matched) < .006 and min(swapped) > .12, (matched, swapped)
    print("Radial TV (matched, swapped)", matched, swapped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path(__file__).resolve().parents[2] / "data")
    args = parser.parse_args()
    grid = list(contrast_grid())
    assert len(grid) == 45
    close(grid[0][2], .148, .0005)
    close(grid[-1][2], .000200, .0000005)
    close(grid[0][4], .0640, .00005)
    close(grid[-1][4], .0731, .00005)
    close(grid[-1][3] / grid[0][3] - 1, .00375, .000005)
    assert all(a[2] > b[2] and a[4] < b[4] for a, b in zip(grid, grid[1:]))
    print("Quadratic R/I endpoints", grid[0][2], grid[-1][2])
    print("Linear R/I endpoints", grid[0][4], grid[-1][4])
    print("Linear U/I relative change", grid[-1][3] / grid[0][3] - 1)
    h_crit = (sqrt(2.2) - sqrt(1.1))**2
    close(h_crit, .189, .0005)
    close(covariance(h_crit)[2], .174, .0005)
    close(covariance(h_crit)[0], sqrt(2.2 * 1.1), 1e-7)
    close(covariance(2.21625)[2], 0.5)
    assert covariance(2.21625)[1] > 0
    print("Critical coupling and E variance", h_crit, covariance(h_crit)[2])
    U = [1 + 0.6 * cos(z) for z in (0, pi)]
    for power, ratio in [(1, 4), (0, 1), (2, 16)]:
        close((U[0] / U[1])**power, ratio)
    z0, p0 = check_ais(1)
    z1, p1 = check_ais(0.3)
    close(z0, log(.35))
    close(p0, 4/7)
    close(z1 - z0, log(0.3))
    close(p1, p0)
    print("Cue log-evidence shift and unchanged posterior", z1 - z0, p1)
    check_csv(args.data, grid)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    main()
