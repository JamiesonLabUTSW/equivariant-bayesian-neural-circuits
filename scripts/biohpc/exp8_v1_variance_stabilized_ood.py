#!/usr/bin/env python3
"""Experiment 8. Contrast-blind grating OOD detection on five Allen VISp sessions.

Run beside exp6b_allen_epv_optotagged.py with --data-dir data/allen --out-dir results/exp8.
The operating point is set on calibration gratings. Always read TPR with realized test FPR.
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Exp 6B sets single-thread BLAS limits before importing numpy.
import exp6b_allen_epv_optotagged as allen
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score


CONTRASTS = allen.CONTRAST[3:]
ANGLES = (0, 45, 90, 135)
TARGETS = {"dots": "dots", "coherent_movie": "coherent", "shuffled_movie": "shuffled",
           "flashes": "flash", "spontaneous": "blank"}
SUBSETS = ("all", "exact_spikes", "exact_contrast=1+spikes")
CONDITIONAL = {"rate_conditioned_quantile_raw": "raw_residual",
               "rate_conditioned_quantile_anscombe": "anscombe_residual"}
SCALAR = {"scalar_epv_low": "low_broad_E/tag_PV", "scalar_epv_high": "high_broad_E/tag_PV"}
NAN = float("nan")


def fit_basis(k, theta, centered=False):
    """Orthonormal rows spanning the four training orientation means."""
    counts = np.array([(theta == o).sum() for o in ANGLES])
    if np.any(counts == 0):
        raise ValueError("Training block missing a grating orientation")
    means = np.stack([k[theta == o].mean(0) for o in ANGLES])
    center = np.average(means, axis=0, weights=counts) if centered else 0.
    _, sv, vt = np.linalg.svd(means - center, full_matrices=False)
    rank = int(np.sum(sv > sv[0] * max(means.shape) * np.finfo(float).eps))
    # The frequency-weighted sum of centered templates vanishes identically.
    return vt[:min(rank, len(ANGLES) - int(centered))], center


def norm2(x):
    return np.einsum("ij,ij->i", x, x, dtype=float)


def residual(x, basis):
    energy = norm2(x)
    fraction = np.divide(norm2(x @ basis.T), energy, out=np.full(len(x), NAN), where=energy > 0)
    return 1 - fraction.clip(0, 1)


def poisson_moments(lam, complement):
    """Exact fixed-mean moments of k' A k, A symmetric, independent Poisson k.

    With e=k-lam, the linear term 2(A lam)'e covaries with e'Ae via the
    third cumulant. The fourth cumulant contributes sum_i lam_i A_ii^2.
    Keep both and the noncentral terms since clipping can make A lam nonzero.
    """
    a_lam = lam @ complement
    diag = np.diag(complement)
    mean = np.sum(lam * (diag + a_lam), axis=1)
    variance = (2 * np.sum(lam * (lam @ (complement ** 2)), axis=1)
                + np.sum(lam * (diag + 2 * a_lam) ** 2, axis=1))
    return mean, variance


def poisson_z(k, basis):
    """Plug in the trial projection for the rate vector in counts per window."""
    projected = (k @ basis.T) @ basis
    a = np.eye(k.shape[1]) - basis.T @ basis
    mean, var = poisson_moments(projected.clip(min=1e-8), a)
    return np.divide(norm2(k - projected) - mean, np.sqrt(var),
                     out=np.full(len(k), NAN), where=var > 0)


def anscombe(k):
    return 2 * np.sqrt(k + 3 / 8)


def model_scores(train, orientations, evaluate, inner=False):
    raw, _ = fit_basis(train, orientations)
    y_train, y = anscombe(train), anscombe(evaluate)
    stabilized, _ = fit_basis(y_train, orientations)
    scores = dict(raw_residual=residual(evaluate, raw),
                  anscombe_residual=residual(y, stabilized))
    ranks = dict(raw=len(raw), anscombe=len(stabilized))
    if not inner:
        centered, center = fit_basis(y_train, orientations, centered=True)
        scores["anscombe_residual_centered"] = residual(y - center, centered)
        scores["poisson_z_residual"] = poisson_z(evaluate, raw)
        ranks["centered"] = len(centered)
    return scores, ranks


def quantile_curve(total, score, decreasing):
    """Binned 95th percentiles on log(1+S). Never split ties in S."""
    use = np.isfinite(score)
    x, y = np.log1p(total[use]), score[use]
    if not len(x):
        raise ValueError("No training gratings with defined residuals")
    # About 36 examples per bin on Allen, with a cap for larger datasets.
    nbins = max(1, min(24, len(x) // 36))
    edges = np.unique(np.quantile(x, np.arange(1, nbins) / nbins))
    bins = np.searchsorted(edges, x)
    knots = []
    for group in np.unique(bins):
        m = bins == group
        knots.append((np.median(x[m]), np.quantile(y[m], .95), int(m.sum())))
    centers, cuts, sizes = np.array(knots).T
    if decreasing and len(cuts) > 1:
        cuts = IsotonicRegression(increasing=False).fit_transform(centers, cuts, sample_weight=sizes)
    return dict(log1p_spikes=centers, q95=cuts, support=sizes.astype(int))


def fit_quantiles(k, theta, fold):
    """Inner blocked predictions keep template self-fit out of the quantiles."""
    oof = {key: np.full(len(k), NAN) for key in CONDITIONAL.values()}
    for block in np.unique(fold):
        hold = fold == block
        scores, _ = model_scores(k[~hold], theta[~hold], k[hold], inner=True)
        for key in oof:
            oof[key][hold] = scores[key]
    return {name: quantile_curve(k.sum(1), oof[key], key == "raw_residual")
            for name, key in CONDITIONAL.items()}


def crossfit(x, stim, contrast, theta, masks):
    """Return only out-of-fold scores and decisions, plus a fold audit."""
    valid = (stim == allen.GRAT) & np.isin(contrast, CONTRASTS)
    fold = np.full(len(x), -1)
    for label in allen.TABLES:
        rows = np.flatnonzero(valid if label == allen.GRAT else stim == label)
        for i, part in enumerate(np.array_split(rows, 5)):
            fold[part] = i
    scores, flags, audit = {}, {}, []
    for i in range(5):
        test = fold == i
        cal = valid & (fold == (i + 1) % 5)
        fit = valid & ~test & ~cal
        ix = np.flatnonzero(cal | test)
        k = x[ix]
        local, ranks = model_scores(x[fit], theta[fit], k)
        curves = fit_quantiles(x[fit], theta[fit], fold[fit])
        for name, key in CONDITIONAL.items():
            curve = curves[name]
            local[name] = local[key] - np.interp(np.log1p(k.sum(1)), curve["log1p_spikes"], curve["q95"])
        ratios = allen.single_trial_scores(k, masks)
        for name, key in SCALAR.items():
            local[name] = ratios.get(key, np.full(len(k), NAN))

        cuts = {}
        for name, values in local.items():
            if name not in scores:
                scores[name] = np.full(len(x), NAN)
                flags[name] = np.full(len(x), NAN)
            # Keep ordered +/- infinity endpoints for E/PV, omit undefined 0/0.
            known = ~np.isnan(values)
            reference = np.sort(values[known & cal[ix]])
            rank = int(np.ceil(.95 * (len(reference) + 1)))
            cut = reference[rank - 1] if rank <= len(reference) else np.inf
            cuts[name] = dict(n=len(reference), cutoff=cut if len(reference) else None)
            use = known & test[ix]
            scores[name][ix[use]] = values[use]
            if len(reference):
                flags[name][ix[use]] = values[use] > cut
        audit.append(dict(fold=i, calibration_fold=(i+1) % 5, n_fit=fit.sum(), n_cal=cal.sum(),
                          n_valid_test=(valid & test).sum(), ranks=ranks, curves=curves, thresholds=cuts))
    return scores, flags, audit


def benchmark(x, stim, contrast, scores, flags, sid, qc):
    total = x.sum(1)
    valid = (stim == allen.GRAT) & np.isin(contrast, CONTRASTS)
    rows = []
    for target, label in TARGETS.items():
        for subset in SUBSETS:
            eligible = contrast == 1 if subset == SUBSETS[2] else np.ones(len(x), bool)
            neg, pos = np.flatnonzero(valid & eligible), np.flatnonzero((stim == label) & eligible)
            if subset != "all":
                neg, pos = allen.match_counts(neg, pos, total, int(sid))
            for name, score in scores.items():
                good_a, good_b = ~np.isnan(score[neg]), ~np.isnan(score[pos])
                if subset != "all":
                    good_a = good_b = good_a & good_b
                a, b = neg[good_a], pos[good_b]
                auc = fpr = tpr = NAN
                if len(a) and len(b):
                    _, ranks = np.unique(np.r_[score[a], score[b]], return_inverse=True)
                    auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], ranks)
                    fpr, tpr = flags[name][a].mean(), flags[name][b].mean()
                rows.append(dict(session=sid, qc=qc, reference=allen.GRAT, target=target,
                                 subset=subset, score=name, n_reference=len(a), n_target=len(b),
                                 auroc=auc, fpr=fpr, tpr=tpr,
                                 reference_mean_spikes=total[a].mean() if len(a) else NAN,
                                 target_mean_spikes=total[b].mean() if len(b) else NAN))
    return rows


def fpr_audit(stim, contrast, flags, sid, qc):
    rows = []
    for name, decision in flags.items():
        valid = (stim == allen.GRAT) & np.isin(contrast, CONTRASTS) & np.isfinite(decision)
        for c in (*CONTRASTS, "pooled"):
            idx = valid if c == "pooled" else valid & (contrast == c)
            rows.append(dict(session=sid, qc=qc, score=name, contrast=c, n_reference=idx.sum(),
                             false_positives=int(decision[idx].sum()),
                             fpr=decision[idx].mean() if idx.any() else NAN))
    return rows


def flatness(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["session"], r["qc"], r["score"]), {})[r["contrast"]] = r
    summary = []
    for (sid, qc, name), group in groups.items():
        values = [group[c]["fpr"] for c in CONTRASTS]
        lo, hi = np.min(values), np.max(values)
        pooled = group["pooled"]
        summary.append(dict(session=sid, qc=qc, score=name, n_reference=pooled["n_reference"],
                            n_sessions=pooled.get("n_sessions_fpr", int(pooled["n_reference"] > 0)),
                            low_c_fpr=values[0], high_c_fpr=values[-1], pooled_fpr=pooled["fpr"],
                            max_contrast_fpr=hi, min_contrast_fpr=lo, fpr_flatness=hi-lo))
    return summary


def quality_comparison(tables):
    """Join the two independent fits on identical comparison labels."""
    paired = {}
    for table, metrics in (
            ("ood_summary", ("auroc", "fpr", "tpr")),
            ("contrast_fpr", ("fpr",)),
            ("fpr_summary", ("low_c_fpr", "high_c_fpr", "pooled_fpr", "max_contrast_fpr",
                             "min_contrast_fpr", "fpr_flatness"))):
        for r in tables[table]:
            labels = {key: r.get(key) for key in ("session", "score", "target", "subset", "contrast")}
            for metric in metrics:
                key = (table, *labels.values(), metric)
                row = paired.setdefault(key, dict(table=table, **labels, metric=metric,
                                                  full_qc=NAN, good_only=NAN))
                row[r["qc"]] = r[metric]
    for row in paired.values():
        row["good_minus_full"] = row["good_only"] - row["full_qc"]
    return list(paired.values())


def analyze(job):
    data, sid = job
    x, stim, c, theta, _, masks, info = allen.read_session(
        data / f"session_{sid}.nwb", sid, allen.SESSIONS[sid])
    g = stim == allen.GRAT
    if not np.array_equal(np.unique(c[g]), allen.CONTRAST) or set(theta[g]) != set(ANGLES):
        raise ValueError(f"Unexpected grating design in {sid}")
    good = np.array([unit["quality"] == "good" for unit in info["units"]])
    ood, fprs = [], []
    info["analyses"] = {}
    for qc, keep in (("full_qc", np.ones(len(good), bool)), ("good_only", good)):
        if not keep.any():
            raise ValueError(f"{sid}: no {qc} cells")
        counts = x[:, keep]
        pools = {name: v[keep] for name, v in masks.items()}
        scores, flags, folds = crossfit(counts, stim, c, theta, pools)
        info["analyses"][qc] = dict(n_units=keep.sum(), n_broad=pools["broad_E"].sum(),
                                     n_tag_PV=int(np.sum(pools.get("tag_PV", False))), folds=folds)
        ood.extend(benchmark(counts, stim, c, scores, flags, sid, qc))
        fprs.extend(fpr_audit(stim, c, flags, sid, qc))
    return info, ood, fprs


METHODS = dict(
    windows=allen.METHODS["windows"], optotagging=allen.METHODS["optotagging"],
    qc="VISp, SNR > 1.5, ISI violations < 0.5, presence > 0.9. Refit, recalibrate and rematch "
       "after also requiring Allen quality == good.",
    cv="Exp 6B chronological fifths by stimulus. Gratings at the six audited contrasts only. "
       "Test i, calibrate (i+1) mod 5, fit the other three. Every target window scored once.",
    detectors="Squared residual fraction in count, Anscombe and training-mean-centered Anscombe "
              "spaces with four training orientation templates each. Zero norms undefined. "
              "Poisson z uses exact independent fixed-rate moments with plug-in max(P k, 1e-8). "
              "Rate estimation and non-Poisson variability can affect calibration.",
    quantiles="Inner leave-one-fit-block-out grating residuals. Interpolate binned q95 on log(1+S), "
              "constant tails, nonincreasing isotonic fit for raw, unrestricted bins for Anscombe. "
              "The OOD score is the residual minus this curve. Calibrate its offset separately.",
    scalar="Low/high log ratio of broad_E and tagged PV mean rates. Retain infinities, omit 0/0. "
           "Unavailable without tagged PV. Paired macros restrict all scores to eligible PV sessions.",
    operating_point="AUROC ranks out-of-fold scores. TPR and realized FPR use strict exceedance of "
                    "calibration order statistic ceil(0.95*(n+1)). No test ROC threshold selection. "
                    "Match one-to-one at identical integer totals within QC and session. Contrast=1 "
                    "requires both NWB labels. Unsupported comparisons have null metrics.",
    aggregation="Equal-session means for available metrics, summed sample counts. Flatness is max "
                "minus min of six FPRs after averaging by contrast. Pooled uses all held-out gratings "
                "within session. Windows in separate stimulus blocks can reflect recording drift.")


def summarize(results):
    sessions = [s for s, _, _ in results]
    ood = [r for _, rows, _ in results for r in rows]
    fprs = [r for _, _, rows in results for r in rows]
    eligible = {qc: [s["session"] for s in sessions if s["analyses"][qc]["n_tag_PV"]]
                for qc in ("full_qc", "good_only")}
    macro_ood, macro_fprs = [], []
    for label in ("session_macro", "tagged_PV_sessions_macro"):
        def include(r):
            return label == "session_macro" or r["session"] in eligible[r["qc"]]

        for source, dest, keys, metrics, counts in (
                (ood, macro_ood, ("qc", "reference", "target", "subset", "score"),
                 ("auroc", "fpr", "tpr", "reference_mean_spikes", "target_mean_spikes"),
                 ("n_reference", "n_target")),
                (fprs, macro_fprs, ("qc", "score", "contrast"), ("fpr",),
                 ("n_reference", "false_positives"))):
            for r in allen.macro([r for r in source if include(r)], keys, metrics, counts):
                r["session"] = label
                dest.append(r)
    summary = flatness(fprs + macro_fprs)
    tables = dict(ood_summary=ood + macro_ood, contrast_fpr=fprs + macro_fprs, fpr_summary=summary)
    tables["quality_comparison"] = quality_comparison(tables)
    report = dict(methods=METHODS, sessions=sessions, tagged_PV_sessions=eligible,
                  pooled=dict(ood=macro_ood, contrast_fpr=macro_fprs), fpr_summary=summary)
    return tables, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("BIOHPC_WORKDIR", "."))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("ALLEN_NWB_DIR", root/"data/allen")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = ap.parse_args()
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze, [(args.data_dir, sid) for sid in allen.SESSIONS]))
    tables, report = summarize(results)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        path = args.out_dir / f"exp8_{name}.csv"
        with path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(allen.clean(rows))
    report.update(workers=args.workers, analysis_seconds=time.monotonic()-start)
    path = args.out_dir / "exp8_v1_variance_stabilized_ood_results.json"
    path.write_text(json.dumps(allen.clean(report), indent=2, allow_nan=False, default=np.generic.item) + "\n")
    print(f"Completed {len(results)} Allen sessions in {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
