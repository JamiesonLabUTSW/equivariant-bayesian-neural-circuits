"""Recompute geometry examples and compare with the archived Fisher ladder."""
import argparse
import csv
from math import fsum, sqrt, isclose, sin, cos, exp
from pathlib import Path


def check(a, b, tol=1e-11):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), f"{a} vs {b}"


def dot(a, b):
    assert len(a) == len(b)
    return fsum(x * y for x, y in zip(a, b))


def unit(a):
    norm = sqrt(dot(a, a))
    return [v / norm for v in a]


def path(size, start, steps, barrier=False):
    """A nearest-neighbor walk. Each blocked attempt returns to its origin."""
    v = [0.] * size**2
    v[start[1] * size + start[0]] = 1.
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    for _ in range(steps):
        z = [0.] * size**2
        for i, mass in enumerate(v):
            if mass == 0:
                continue
            y, x = divmod(i, size)
            z[i] += mass / 2
            for dx, dy in moves:
                u, w = x + dx, y + dy
                blocked = barrier and y < 4 and {x, u} == {2, 3}
                inside = 0 <= u < size and 0 <= w < size
                j = w * size + u if inside and not blocked else i
                z[j] += mass / 8
        v = z
    assert min(v) >= 0
    check(fsum(v), 1.)
    return v


def barrier_example():
    # The unique shortest detour takes seven moves. A single hold can
    # occur at six sites beside the barrier or at either end of the crossing.
    check(path(6, (2, 1), 7, True)[9], 1 / 8**7)
    for k in (3, 4):
        a, b = (2, 1), (3, 1)
        v = path(6, a, k, True)
        w = path(6, b, k, True)
        q = dot(unit(v), unit(w))
        p = path(6, a, 2*k, True)
        check(p[9], dot(v, w))
        check(q, p[9] / p[8])  # Equal return probabilities by reflection.
        check(p[9], 0 if k == 3 else (6 * 5/8 + 2 * 1/2) / 8**7)
        check(q, 0 if k == 3 else 1.42e-5, 5e-8)
        print(f"barrier 2k={2*k} normalized overlap={q:.9g}")

    # A symmetric one-step transition need not be a Gram matrix. The
    # normalized similarity exceeds the Cauchy-Schwarz bound.
    stay, switch = .25, .75
    assert switch / sqrt(stay * stay) == 3 > 1


def lattice_check(filename):
    rows = []
    for tau in [8, 16, 32, 64, 128, 256]:
        left = unit(path(51, (24, 25), tau // 2))
        right = unit(path(51, (26, 25), tau // 2))
        derivative = [(x-y)/2 for x, y in zip(right, left)]
        proxy = 4 * 50 * dot(derivative, derivative)
        continuum = 2 * 50 / (0.125 * tau)
        rows.append([tau, proxy, continuum])
        print(f"tau={tau:3}  grid={proxy:9.5f}  continuum={continuum:9.5f}")
    for row, published in zip(rows, [62.664, 39.334, 22.123, 11.751, 6.059, 3.077]):
        check(round(row[1], 3), published)
    ratios = [proxy / continuum for _, proxy, continuum in rows]
    assert all(a < b < 1 for a, b in zip(ratios, ratios[1:])) and ratios[-1] > .98
    with open(filename, newline='', encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        assert header == ["tau", "I_empirical", "I_theory_2R0dt_over_alphatau"]
        archived = list(reader)
    assert len(rows) == len(archived) == 6
    for live, saved in zip(rows, archived):
        assert len(saved) == 3, saved
        for x, y in zip(live, saved):
            check(x, float(y))


def count_check():
    """Enumerate the two-cell law, using an exponential rate for variable gain."""
    def rates(x, beta):
        K = 4 * exp(beta*x)
        return (K*cos(x)**2, K*sin(x)**2)

    def pmf(rate):
        terms = [exp(-rate)]
        for j in range(1, 80):
            terms.append(terms[-1] * rate / j)
        check(fsum(terms), 1.)
        return terms

    x, y = 0.7, 1.3
    for beta in (0., 0.3):
        step = 1e-5
        K = 4 * exp(beta*x)
        lam = rates(x, beta)
        deriv = [(a-b)/(2*step) for a, b in
                 zip(rates(x+step, beta), rates(x-step, beta))]
        first, second = map(pmf, lam)
        def score(i, j):
            return dot(deriv, (i / lam[0] - 1, j / lam[1] - 1))
        info = fsum(p*q*score(i,j)**2 for i, p in enumerate(first)
                    for j, q in enumerate(second))
        check(info, (4 + beta**2) * K, 1e-8)
        if beta == 0.:
            one_spike = fsum(sqrt(p*q) for p, q in zip(lam, rates(y, beta))) / K
            check(one_spike, cos(x-y))
            other1, other2 = map(pmf, rates(y, beta))
            aff = fsum(sqrt(p*q*other1[i]*other2[j])
                       for i, p in enumerate(first) for j, q in enumerate(second))
            check(aff, exp(-K*(1-cos(x-y))))
            print(f"count affinity={aff:.8f}")
        print(f"rate slope d(log K)/dx={beta:.1f}  Fisher={info:.8f}")


def direction_check():
    # Rotations about the first and third axes. Observation r is the third axis.
    def xrot(t, v):
        x,y,z=v
        return (x, y*cos(t)-z*sin(t), y*sin(t)+z*cos(t))

    def quarter_z(v):
        x,y,z=v
        return (-y,x,z)

    def derivative(func, h=1e-5):
        return (func(h) - func(-h)) / (2*h)

    first = (1., 0., 0.)
    space = derivative(lambda t: xrot(t, quarter_z(first))[2])
    body = derivative(lambda t: quarter_z(xrot(t, first))[2])
    check(space, 1., 1e-9)
    check(body, 0., 1e-9)
    print(f"likelihood derivatives  space={space:.6f}  body={body:.6f}")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2] / "data/place_fisher_ladder.csv")
    args = parser.parse_args()
    count_check()
    barrier_example()
    lattice_check(args.ladder)
    direction_check()
