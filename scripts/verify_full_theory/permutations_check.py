#!/usr/bin/env python3
"""Audit reordering calculations and archived rate-model outcomes.

Run permutations_check.py [repo] with Python 3.9+ and the standard library.
Compute exact paired intervals from saved predictions on each phase panel.
"""
import argparse
import csv
import json
import math
from collections import Counter, deque
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean


def check(actual, expected, tol=1e-10):
    same = actual == expected
    if not same and isinstance(expected, (float, int)):
        same = math.isclose(actual, expected, rel_tol=0, abs_tol=tol)
    assert same, f"Found {actual!r}, expected {expected!r}"


def analytic():
    # Unit-temperature Sinkhorn, then a three-slot test of doubled log weights.
    for d in (-3, 0, 2):
        s = 1 / (1 + math.exp(-d / 2))
        check((s / (1 - s)) ** 2, math.exp(d))
        doubled = 1 / (1 + math.exp(-d))
        check((doubled / (1 - doubled)) ** 2, math.exp(2*d))
        check(doubled, math.exp(d) / (1 + math.exp(d)))
        assert (s == doubled) == (d == 0)
    orders = list(permutations(range(3)))
    weights = [2 if p[0] == 0 else 1 for p in orders]
    posterior = sum(w for p, w in zip(orders, weights) if p[0] == 0) / sum(weights)
    check(posterior, .5)
    x = (9 - math.sqrt(33)) / 6
    check(x * (1 + x) / (1 - x) ** 2, 4)
    assert x - posterior > .04
    print(f"Three-slot posterior {posterior:.6f}, rescaled Sinkhorn {x:.6f}")

    # The equilateral configuration gives cosine 1 on matches, -1/2 elsewhere.
    def score(seq):
        return sum(.75 if a == '0' else 1 if a == b else -.5
                   for a, b in zip(seq[-3:], '321'))

    check(list(map(score, ('123', '213', '231', '321'))), [0, -1.5, 0, 3])
    check(score('132'), -1.5)
    check(list(map(score, ('0123', '3120', '1320', '0321'))), [0, 1.25, 2.75, 3])
    for mismatch in (-1, -.5, 0, .75, 1):
        for h in (-1, -.5, 0, .75, 1, 1.25):
            scores = [1 + 2*mismatch, 1 + mismatch + h, 2 + h, 3]
            assert (scores == sorted(scores)) == (mismatch <= h <= 1)
    for k, expected in [(2, .84998724079), (6, .004923622079)]:
        p = -math.expm1(-40 / (1 + math.exp(1.5 * k)))
        check(p, expected)
        print(f"Two-second exit bound k={k}  {p:.9f}")


def distances(n, edges, parallel):
    # A layer is any nonempty matching, including a single edge.
    moves = []
    for size in range(1, 1 + (n // 2 if parallel else 1)):
        for matching in combinations(edges, size):
            if len({i for pair in matching for i in pair}) != 2 * size:
                continue
            perm = list(range(n))
            for i, j in matching:
                perm[i], perm[j] = perm[j], perm[i]
            moves.append(perm)
    start = tuple(range(n))
    dist = {start: 0}
    queue = deque([start])
    while queue:
        order = queue.popleft()
        for move in moves:
            nxt = tuple(order[i] for i in move)
            if nxt not in dist:
                dist[nxt] = dist[order] + 1
                queue.append(nxt)
    check(len(dist), math.factorial(n))
    return dist


def survivors(n, edges, removed):
    unseen = set(range(n)) - {removed}
    total = 1
    while unseen:
        component = {unseen.pop()}
        while True:
            add = {j for i, j in edges if i in component}
            add |= {i for i, j in edges if j in component}
            add &= unseen
            if not add:
                break
            component |= add
            unseen -= add
        total *= math.factorial(len(component))
    return total


def laplacian_gap(n, edges):
    # Symmetric Jacobi rotations. Stop once off-diagonal entries are negligible.
    a = [[0.] * n for _ in range(n)]
    for i, j in edges:
        a[i][i] += 1
        a[j][j] += 1
        a[i][j] = a[j][i] = -1.
    for _ in range(100 * n * n):
        i, j = max(combinations(range(n), 2), key=lambda t: abs(a[t[0]][t[1]]))
        if abs(a[i][j]) < 1e-13:
            spectrum = sorted(a[k][k] for k in range(n))
            check(spectrum[0], 0)
            return spectrum[1]
        theta = .5 * math.atan2(2 * a[i][j], a[i][i] - a[j][j])
        c, s = math.cos(theta), math.sin(theta)
        p, b, q = a[i][i], a[i][j], a[j][j]
        a[i][i] = c*c*p + s*s*q + 2*c*s*b
        a[j][j] = s*s*p + c*c*q - 2*c*s*b
        a[i][j] = a[j][i] = 0.
        for k in range(n):
            if k not in (i, j):
                u, v = a[i][k], a[j][k]
                a[k][i] = a[i][k] = c*u + s*v
                a[k][j] = a[j][k] = -s*u + c*v
    raise ArithmeticError("Jacobi method failed to converge")


def star_distance(order):
    seen = set()
    cycles = fixed = 0
    for i in range(len(order)):
        if i in seen:
            continue
        cycles += 1
        fixed += order[i] == i
        while i not in seen:
            seen.add(i)
            i = order[i]
    return len(order) + cycles - 2 * fixed - 2 * (order[0] != 0)


def six_slots(data):
    path = [(i, i + 1) for i in range(5)]
    full = list(combinations(range(6), 2))
    graphs = {
        'Adj_A': (path, (7.500, 6, .268, 12)),
        'Star_C': ([(0, i) for i in range(1, 6)], (4.783, 7, 1., 1)),
        'Comm_CS': ([(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)], (5.772, 7, .438, 6)),
        'Cycle_Cn': (path + [(5, 0)], (5.167, 5, 1., 120)),
        'DoubleHub_DH': ([(i, j) for i, j in full if i < 2], (4.117, 4, 2., 120)),
        'Full_F': (full, (3.550, 2, 6., 120))
    }
    with (data / 'cayley_architectures_s3_s8.csv').open(newline='') as source:
        rows = {r['architecture']: r for r in csv.DictReader(source) if r['n'] == '6'}
    for name, (edges, reported) in graphs.items():
        serial = distances(6, edges, False)
        if name == 'Star_C':
            for order, d in serial.items():
                check(star_distance(order), d)
        mu = mean(serial.values())
        depth = max(distances(6, edges, True).values())
        gap = laplacian_gap(6, edges)
        r = min(survivors(6, edges, v) for v in range(6))
        check((round(mu, 3), depth, round(gap, 3), r), reported)
        print(f"{name:14} edges={len(edges):2}  mean={mu:.3f}  depth={depth}  gap={gap:.3f}  r={r}")
        keys = ('num_edges', 'mean_bfs_check', 'worst_parallel_layers',
                'fiedler_lambda2', 'robustness_r')
        for key, val in zip(keys, [len(edges), mu, depth, gap, r]):
            check(float(rows[name][key]), val)


def lesion(data):
    # Recover integer counts only after checking the archived float precision.
    result = json.loads((data / 'biohpc/exp1/exp1_four_ring_wm_results.json').read_text())
    lookup = {(r['graph'], r['lesion_slot'], r['kappa_c']): r
              for r in result['conditions'] if r['eta'] == .05}
    for key, expected in [(('Star', 0, 6), 48), (('C4', 0, 2), 205),
                          (('C4', 0, 6), 205), (('DH', 0, 6), 197), (('DH', 2, 6), 288)]:
        r = lookup[key]
        check((r['n_seeds'], r['n_targets']), (48, 6))
        counts = {}
        for row in r['per_target_recall']:
            rate = row['recall_2s']
            count = round(rate * 48)
            check(count / 48, rate, 1e-6)
            counts[tuple(row['target'])] = count
        check(len(counts), 6)
        check(sum(counts.values()), expected)
        check(r['final_recall_mean'], expected / 288, 1e-6)
        if key[0] == 'C4':
            check(counts[(3, 2, 1)], 23 if key[2] == 2 else 16)
        print(f"Lesion {key}  {expected}/288  {list(counts.values())}")


def paired(deltas, factor=1):
    """Mean and inverse-CDF limits for all n**n resamples of integer scores."""
    n = len(deltas)
    empirical = Counter(deltas)
    law = {0: 1}
    for _ in range(n):
        nxt = Counter()
        for j, count in law.items():
            for k, mult in empirical.items():
                nxt[j + k] += count * mult
        law = nxt
    total = n ** n
    check(sum(law.values()), total)
    limits = []
    for cutoff in (1, 39):  # 1/40 and 39/40
        running = 0
        for value in sorted(law):
            running += law[value]
            if 40 * running >= cutoff * total:
                limits.append(value / (n * factor))
                break
    return (mean(deltas) / factor, *limits)


def workspace(data):
    folder = data / 'biohpc/exp4'
    result = json.loads((folder / 'exp4_jamming_results.json').read_text())
    check(result['target_order'], ['123', '132', '213', '231', '312', '321'])
    check([result[k] for k in ('n_seeds', 'phase_seed', 'dt', 'T', 'total_rate')],
          [64, 2026, .0005, 2., 20.])
    check(result['algebra']['linear_euler_multiplier'], 1 + .05 * (12 * .5 * .25 - 1))
    for t, passed in [('70ms', 100), ('170ms', 0)]:
        test = result['preflight']['0.05'][t]
        check((test['passed'], test['trials']), (passed, 100))
    expected = {
        'P3_jammed_kc6': (34, 32, 18), 'P3_jammed_kc2': (38, 41, 29),
        'P3_evidence_anneal': (45, 48, 37), 'Star4_empty_hub_buf': (50, 47, 48),
        'Star4_empty_hub_uncalibrated': (43, 48, 47), 'Star4_dummy_hub_buf': (42, 38, 46),
        'C4_empty_buf': (34, 38, 46), 'P4_center_empty_buf': (10, 34, 4),
        'P4_end_empty_buf': (25, 16, 4)}
    conditions = [r for r in result['conditions'] if r['eta'] == .05]
    rows = {r['condition']: r for r in conditions}
    assert len(conditions) == len(rows) and rows.keys() == expected.keys()
    with (folder / 'exp4_per_target.csv').open(newline='') as f:
        records = [r for r in csv.DictReader(f) if float(r['eta']) == .05]
    rates = {(r['condition'], r['model'], r['target']): float(r['mean']) for r in records}
    assert len(records) == len(rates) == len(rows) * 3 * len(result['target_order'])
    endpoints = {}
    for name, counts in expected.items():
        r = rows[name]
        cue = r['neural_cued_only']
        tests = cue['final_by_target_seed']
        strict = r['neural']['final_by_target_seed']
        for model, panels in [('neural_cued_only', tests), ('neural', strict)]:
            assert len(panels) == 6
            for target, trial in zip(result['target_order'], panels):
                assert len(trial) == 64 and set(trial) <= {0, 1}
                check(sum(trial) / 64, rates[name, model, target])
        check(tuple(map(sum, tests[3:])), counts)
        a, b, c = tests[3:]
        endpoints[name] = c
        scores = [int(u) + int(v) - 2*int(w) for u, v, w in zip(a, b, c)]
        gap = mean(scores) / 2
        check(gap, cue['inversion']['mean'])
        if name == 'P3_jammed_kc6':
            check(paired(scores, 2), (.234375, .0625, .3984375))
            check(result['bootstrap']['replicates'], 2000)
            check((cue['inversion']['lo'], cue['inversion']['hi']), (.0703125, .390625))
            print("P3 bootstrap (empirical, exact)", paired(scores, 2))
        vacant = None
        if 'empty' in name:
            vacant = sum(strict[5])
            check(vacant, 0)
        print(f"{name:30} {counts}  gap={gap*100:+.1f} pp  with vacancy={vacant}")

    # A direct swap through 0 needs both endpoints adjacent to 0. The
    # comparison is cued-only. A restored vacancy is a separate endpoint.
    for name, edges, hits321 in [
            ('P4_center_empty_buf', [[1, 0], [0, 2], [2, 3]], 4),
            ('Star4_empty_hub_buf', [[0, 1], [0, 2], [0, 3]], 48)]:
        row = rows[name]
        check((row['edges'], row['c_empty'], row['kappa_cold']), (edges, .75, 6))
        hits = dict(zip(result['target_order'], map(sum, row['neural_cued_only']['final_by_target_seed'])))
        assert hits['213'] == 51 and hits['321'] == hits321, (name, hits)
        assert rates[name, 'neural_cued_only', '213'] == 51/64
        assert rates[name, 'neural_cued_only', '321'] == hits321/64
        print(f"{name}  213 = {hits['213']}/64 ({hits['213']/64:.1%}), "
              f"321 = {hits['321']}/64 ({hits['321']/64:.2%})")
    star = endpoints['Star4_empty_hub_buf']
    for other, correct in [('P3_jammed_kc6', (.46875, .296875, .625)),
                           ('Star4_dummy_hub_buf', (.03125, -.125, .1875))]:
        point_and_limits = paired([int(x)-int(y) for x, y in zip(star, endpoints[other])])
        check(point_and_limits, correct)
        print("Silent hub minus", other, point_and_limits)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path(__file__).resolve().parents[2])
    directory = parser.parse_args().repo / 'data'
    analytic()
    six_slots(directory)
    lesion(directory)
    workspace(directory)
