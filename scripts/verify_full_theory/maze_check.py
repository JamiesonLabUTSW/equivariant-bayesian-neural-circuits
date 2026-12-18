"""Audit the archived maze contrasts and detector summaries (Python 3.9+).

Run maze_check.py [repo] using only the standard library. Individual detection
trials require --recompute, which executes the repository's maze simulator
with Python 3.10+, NumPy, SciPy and scikit-learn and independently scores the trials.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

# Mean, standard error and fixed-kernel wins, in increasing order of duration.
SERIES = {
    ("full", "fixed"): [(0.03901, 0.00307, 32), (0.06736, 0.00462, 32), (0.04893, 0.00532, 31)],
    ("full", "geometric"): [(-0.03695, 0.00419, 1), (-0.06872, 0.00485, 0), (-0.06506, 0.00484, 0)],
    ("64_landmark", "fixed"): [(0.07513, 0.00450, 31), (0.03717, 0.00313, 32), (0.02352, 0.00313, 31)],
    ("64_landmark", "geometric"): [(0.05354, 0.00534, 30), (-0.01176, 0.00427, 8), (-0.04063, 0.00314, 0)],
}
# Mean AUROC, SE, cases flagged and controls flagged, with 2,560 per class.
TABLE = {
    ("full", "neg_log_Z"): (0.698, 0.022, 710, 127),
    ("full", "bg_lr"): (0.694, 0.023, 678, 127),
    ("full", "entropy"): (0.639, 0.017, 163, 114),
    ("full", "unc_maxp"): (0.631, 0.017, 86, 143),
    ("full", "euclid"): (0.462, 0.010, 76, 113),
    ("64_landmark", "neg_log_Z"): (0.698, 0.022, 691, 122),
    ("64_landmark", "bg_lr"): (0.695, 0.023, 674, 129),
    ("64_landmark", "entropy"): (0.638, 0.017, 161, 115),
    ("64_landmark", "unc_maxp"): (0.630, 0.017, 81, 141),
    ("64_landmark", "euclid"): (0.462, 0.010, 76, 113),
}
TIMES = (8, 32, 128)


def check(a, b, tol=1e-11):
    assert math.isclose(a, b, rel_tol=0, abs_tol=tol), f"{a} vs {b}, tolerance {tol}"


def se(xs):
    return stdev(xs) / math.sqrt(len(xs))


def split(mid):
    return "dev" if mid < 16 else "val" if mid < 32 else "test"


def key(r):
    return int(r["maze_id"]), r["capacity"], r["regime"], int(r["tau"])


def archive(repo):
    data = repo / "data/biohpc/exp3"
    report = json.loads((data / "exp3_maze_results.json").read_text())
    with (data / "exp3_horizon_crossover.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    rows = {key(r): r for r in records}
    expected = {(i, cap, law, t) for i in range(64) for cap, law in SERIES for t in TIMES}
    assert len(records) == len(rows) == 768 and rows.keys() == expected, "Bad maze grid"
    for (i, cap, law, t), row in rows.items():
        assert split(i) == row["split"], f"Bad split in {row}"
        for col in ("ll_ht", "ll_sr", "ll_mix"):
            assert math.isfinite(float(row[col])) and float(row[col]) <= 0, row
        check(float(row["delta_ht_minus_sr"]), float(row["ll_ht"]) - float(row["ll_sr"]))
    assert len(report["horizon_summary"]) == len(SERIES) * len(TIMES)
    for (cap, law), points in SERIES.items():
        for t, (mu, err, wins) in zip(TIMES, points):
            summary = report["horizon_summary"][f"{cap}__{law}__tau{t}"]
            check(summary["n_test_mazes"], 32)
            test = [rows[i, cap, law, t] for i in range(32, 64)]
            for col in ("ll_ht", "ll_sr", "ll_mix", "delta_ht_minus_sr"):
                check(mean(float(r[col]) for r in test), summary[col + "_mean"])
            vals = [float(r["delta_ht_minus_sr"]) for r in test]
            check(se(vals), summary["delta_ht_minus_sr_se"])
            check(mean(vals), mu, 5e-6)
            check(se(vals), err, 5e-6)
            check(sum(d > 0 for d in vals), wins)
            check(sum(d < 0 for d in vals), 32 - wins)
            check(wins / 32, summary["frac_mazes_ht_wins"])
    rec = report["recon_errors"]
    for t, ht, sr in [(8, .415, .768), (32, .024, .359), (128, .001, .139)]:
        errors = rec[f"tau{t}"]
        check(errors["mean_ht_comp_l1"], ht, .0005)
        check(errors["mean_sr_comp_l1"], sr, .0005)
        assert 0 <= errors["max_gram_inf_err"] < 3e-15, f"Gram error at tau={t}"
    check(report["mean_matched_ood_pairs_test"], 80)
    for (cap, det), (mu, err, tp, fp) in TABLE.items():
        scores = report["ood_summary"][cap]
        row = scores[det]
        check(row["auroc_maze_mean"], mu, 0.0005)
        check(row["auroc_maze_se"], err, 0.0005)
        check(row["tpr_at_val_5pct_fpr"], tp / 2560)
        check(row["actual_test_fpr"], fp / 2560)
    for cap in ("full", "64_landmark"):
        scores = report["ood_summary"][cap]
        check(scores["energy_minus_neglogZ_max_dev_from_log4"], 0, 1e-13)
        surprise, energy = scores["neg_log_Z"], scores["energy_T1"]
        check(surprise["val_thresh_95"] - energy["val_thresh_95"], math.log(4))
        for key_name in ("tpr_at_val_5pct_fpr", "actual_test_fpr"):
            check(surprise[key_name], energy[key_name])
    full = report["ood_summary"]["full"]
    lift = full["neg_log_Z"]["tpr_at_val_5pct_fpr"] / full["entropy"]["tpr_at_val_5pct_fpr"]
    check(lift, 4.4, .05)
    print(f"Full-kernel detection rate ratio (surprise / entropy) {lift:.4f}")
    return rows, report


def recompute(repo, rows, report):
    # Greedy distance matching can break ties differently with the older
    # hypot implementation. Check the actual 24-by-24 grid before simulation.
    if any(math.hypot(x, y) != math.sqrt(x*x + y*y) for x in range(24) for y in range(24)):
        raise SystemExit("Use Python 3.10+ to reproduce the maze distance ties")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    import runpy
    import numpy as np
    simulate = runpy.run_path(str(repo / "scripts/biohpc/exp3_hidden_horizon_maze.py"))["evaluate_single_maze"]
    trials = {}
    for i in range(64):
        res = simulate((i, split(i), 3000 + i * 31))
        assert {key(r) for r in res["horizon_rows"]} == {k for k in rows if k[0] == i}
        for r in res["horizon_rows"]:
            for col in ("ll_ht", "ll_sr", "ll_mix", "delta_ht_minus_sr"):
                check(r[col], float(rows[key(r)][col]))
        for cap in ("full", "64_landmark"):
            for label in (0, 1):
                seq = [r for r in res["ood_records"] if r["capacity"] == cap and r["is_viol"] == label]
                if i >= 32:
                    check(len(seq), 80)
                trials[i, cap, label] = seq
                for r in seq:
                    check(r["energy_T1"], r["neg_log_Z"] - math.log(4))
    per_maze = {}
    for cap, det in TABLE:
        ref = report["ood_summary"][cap][det]
        threshold = np.quantile([r[det] for i in range(16, 32) for r in trials[i, cap, 0]], 0.95)
        check(threshold, ref["val_thresh_95"])
        tp, fp, areas, bounds = 0, 0, [], []
        for i in range(32, 64):
            cases, controls = [np.array([r[det] for r in trials[i, cap, label]]) for label in (1, 0)]
            tp += int((cases >= threshold).sum())
            fp += int((controls >= threshold).sum())
            # Mann-Whitney comparison within maze, half credit for ties.
            gap = cases[:, None] - controls
            areas.append(float((gap > 0).mean() + 0.5 * (gap == 0).mean()))
            # Equivalent rotations can differ by a few ulps after summation.
            # Bound the rank changes possible from those comparisons only.
            scale = np.maximum(1, np.maximum(abs(cases[:, None]), abs(controls)))
            bounds.append(float((abs(gap) <= 64 * np.spacing(scale)).mean()))
        assert (tp, fp) == TABLE[cap, det][2:], (cap, det, tp, fp)
        # Centering is a contraction, so the Euclidean norm of the per-maze
        # bounds also bounds changes in SE after division by sqrt(n*(n-1)).
        n = len(areas)
        se_bound = math.sqrt(sum(b*b for b in bounds) / (n * (n-1)))
        check(mean(areas), ref["auroc_maze_mean"], min(1e-5, mean(bounds) + 1e-12))
        check(se(areas), ref["auroc_maze_se"], min(1e-5, se_bound + 1e-12))
        print(f"{cap} {det} cases {tp}, controls {fp}, "
              f"AUROC difference {mean(areas) - ref['auroc_maze_mean']:+.2g}")
        per_maze[cap, det] = areas
    for det, mu, err in (("entropy", 0.0591, 0.0161), ("bg_lr", 0.0033, 0.0026)):
        diff = [a - b for a, b in zip(per_maze["full", "neg_log_Z"], per_maze["full", det])]
        check(mean(diff), mu, 5e-5)
        check(se(diff), err, 5e-5)
        print(f"Paired AUROC difference, surprise minus {det}: {mean(diff):+.6f}, SE {se(diff):.6f}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    rows, report = archive(args.repo)
    print(f"Verified {len(rows)} archived rows, 12 horizon contrasts and {len(TABLE)} detector summaries.")
    if args.recompute:
        recompute(args.repo, rows, report)
        print("Reproduced all 64 simulated mazes and rescored individual detection trials.")
