#!/usr/bin/env python3
"""Build and verify the self-contained public Living Paper static site in docs/.

Extracts exact verified BioHPC experiment receipts (Exp 3-6B) into
docs/data/paper-bundle.js, syncs Circuit Bench v3.1 into docs/bench/, and stages
publication figures, 15 slide previews, and standalone PDFs into docs/assets/.

Usage:
  python3 scripts/build_living_paper_site.py          # build / refresh docs/
  python3 scripts/build_living_paper_site.py --check  # verify parity, assertions & hygiene
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
BIOHPC = REPO / "data" / "biohpc"
DOCS = REPO / "docs"

# Generic hygiene check (never store private identifiers in tracked source;
# optional extra regex terms can be passed via LIVING_PAPER_EXTRA_DENYLIST).
_EXTRA_DENY = os.environ.get("LIVING_PAPER_EXTRA_DENYLIST", "").strip()
FORBIDDEN_RE = re.compile(
    r"/Users/|/home/|chatgpt\.site" + (f"|{_EXTRA_DENY}" if _EXTRA_DENY else "")
)


def rnum(x, nd=4):
    if x is None:
        return None
    val = float(x)
    if not np.isfinite(val):
        return None
    return round(val, nd)


def build_exp4():
    d = json.loads((BIOHPC / "exp4" / "exp4_jamming_results.json").read_text())
    per_target = defaultdict(dict)
    with open(BIOHPC / "exp4" / "exp4_per_target.csv") as f:
        for row in csv.DictReader(f):
            key = (row["condition"], float(row["eta"]), row["model"])
            per_target[key][row["target"]] = {
                "mean": rnum(float(row["mean"]) * 100, 2),
                "lo": rnum(float(row["lo"]) * 100, 2),
                "hi": rnum(float(row["hi"]) * 100, 2),
            }

    labels = {
        "Star4_empty_hub_buf": ("Star4 · empty hub", "hub", 3),
        "Star4_empty_hub_uncalibrated": ("Star4 · uncalibrated hub", "hub", 3),
        "Star4_dummy_hub_buf": ("Star4 · dummy hub", "hub", 3),
        "C4_empty_buf": ("C4 · cycle buffer", "cycle", 4),
        "P3_evidence_anneal": ("P3 · evidence anneal", "p3", 2),
        "P3_jammed_kc2": ("P3 · jammed (κ=2)", "p3", 2),
        "P3_jammed_kc6": ("P3 · jammed (κ=6)", "p3", 2),
        "P4_center_empty_buf": ("P4 · central 1D buffer", "line", 3),
        "P4_end_empty_buf": ("P4 · end 1D buffer", "line", 3),
    }
    order = list(labels.keys())

    conditions = []
    for c in d["conditions"]:
        name = c["condition"]
        eta = float(c["eta"])
        label, group, n_edges = labels.get(name, (name, "other", len(c["edges"])))
        nc = c["neural_cued_only"]
        pt_cued = per_target[(name, eta, "neural_cued_only")]
        pt_strict = per_target[(name, eta, "neural")]
        pt_ctmc = per_target[(name, eta, "ctmc")]
        conditions.append({
            "id": name,
            "label": label,
            "group": group,
            "eta": eta,
            "edges": c["edges"],
            "nEdges": n_edges,
            "recall321": pt_cued.get("321", {}),
            "recall321Strict": pt_strict.get("321", {}),
            "recallAll": {
                "mean": rnum(nc["recall"]["mean"] * 100, 2),
                "lo": rnum(nc["recall"]["lo"] * 100, 2),
                "hi": rnum(nc["recall"]["hi"] * 100, 2),
            },
            "inversionPP": {
                "mean": rnum(nc["inversion"]["mean"] * 100, 2),
                "lo": rnum(nc["inversion"]["lo"] * 100, 2),
                "hi": rnum(nc["inversion"]["hi"] * 100, 2),
            },
            "ctmc321": pt_ctmc.get("321", {}).get("mean"),
            "targets": pt_cued,
        })
    conditions.sort(key=lambda x: (x["eta"], order.index(x["id"]) if x["id"] in order else 99))

    # Downsample real Blackwell GPU 4-ring physical raster (0..500 ms -> 101 frames x 4 rings x 64 angle bins)
    z = np.load(BIOHPC / "exp4" / "exp4_hero_rasters.npz", allow_pickle=True)
    t_all = z["t"]
    mask_500 = t_all <= 0.5005
    t_sub = t_all[mask_500]
    r_sub = z["ring_r"][mask_500]  # (101, 4, 128)
    r_64 = 0.5 * (r_sub[:, :, 0::2] + r_sub[:, :, 1::2])
    rmax = float(np.max(r_64))
    r_q = np.clip(np.round(r_64 / max(rmax, 1e-8) * 255.0), 0, 255).astype(np.uint8)
    phases_deg = np.degrees(z["ring_phase"][mask_500]) % 360.0
    # Canonical target phase lookup: init_phases indexed by target item IDs [0, 3, 2, 1]
    target_deg = np.degrees(z["init_phases"][z["target"]]) % 360.0
    init_deg = np.degrees(z["init_phases"]) % 360.0
    dt_sim = float(z["dt"])
    relays = []
    for tick, leaf in zip(z["accepted_ticks"], z["accepted_leaves"]):
        start_ms = round(float(tick) * dt_sim * 1000.0, 1)
        if start_ms < 500.0:
            relays.append({
                "startMs": start_ms,
                "endMs": round(start_ms + 140.0 * dt_sim * 1000.0, 1),
                "leaf": int(leaf),
            })
    checkpoint_ms = round(float(t_all[int(z["checkpoint_frames"][-1])]) * 1000.0, 1)

    return {
        "nSeeds": int(d["n_seeds"]),
        "hardware": "UTSW BioHPC RTX PRO 6000 Blackwell",
        "conditions": conditions,
        "heroRaster": {
            "condition": "Star4_empty_hub_buf",
            "eta": float(z["eta"]),
            "seedIndex": int(z["seed_index"]),
            "tMs": [round(float(x) * 1000, 1) for x in t_sub],
            "rmax": round(rmax, 4),
            "nAngles": 64,
            "targetDeg": [round(float(x), 2) for x in target_deg],
            "initDeg": [round(float(x), 2) for x in init_deg],
            "phasesDeg": [[round(float(v), 1) for v in row] for row in phases_deg],
            "relays": relays,
            "checkpointMs": checkpoint_ms,
            "ringQ": r_q.tolist(),
        },
    }


def build_exp6():
    # Exp 6A: 100x-contrast nonlinear E-PV/SSN rings (joint control, 4-class all_ood)
    exp6a_rows = []
    with open(BIOHPC / "exp6a" / "exp6a_ood_roc_summary.csv") as f:
        for row in csv.DictReader(f):
            if row["control"] == "joint" and row["stimulus"] == "all_ood" and row["detector"] in ("epv", "harmonic_epv", "one_minus_R1", "entropy"):
                exp6a_rows.append({
                    "model": row["model"],
                    "detector": row["detector"],
                    "tprPct": rnum(float(row["tpr"]) * 100, 2),
                    "auroc": rnum(row["auroc"], 4),
                })

    # Exp 6B: Real optotagged Allen VISp (5 sessions: 3 Pvalb, 1 Sst, 1 Vip)
    d6b = json.loads((BIOHPC / "exp6b" / "exp6b_allen_epv_results.json").read_text())
    counts = {
        "broad_E": sum(int(s.get("broad", 0)) for s in d6b["sessions"]),
        "tag_PV": sum(int(s.get("tagged", 0)) for s in d6b["sessions"] if s.get("tag_type") == "PV"),
        "tag_SOM": sum(int(s.get("tagged", 0)) for s in d6b["sessions"] if s.get("tag_type") == "SOM"),
        "tag_VIP": sum(int(s.get("tagged", 0)) for s in d6b["sessions"] if s.get("tag_type") == "VIP"),
        "sessions": len(d6b["sessions"]),
    }

    contrasts = []
    curves_by_pop = defaultdict(list)
    with open(BIOHPC / "exp6b" / "exp6b_contrast_curves.csv") as f:
        for row in csv.DictReader(f):
            if row["session"] == "session_macro" and row["state"] == "all" and row["population"] in ("broad_E", "tag_PV", "tag_SOM", "tag_VIP"):
                cval = float(row["contrast"])
                if cval not in contrasts:
                    contrasts.append(cval)
                curves_by_pop[row["population"]].append({
                    "contrast": cval,
                    "rateHz": rnum(row["value"], 3),
                    "nUnits": int(float(row["n_units"])),
                })
    contrasts.sort()
    for pop in curves_by_pop:
        curves_by_pop[pop].sort(key=lambda x: x["contrast"])

    pv_fits = []
    for s in d6b["sessions"]:
        for row in s["scaling"]:
            if row["state"] == "all" and row["population"] == "tag_PV" and row["span"] == "nine":
                if row.get("linear_rmse") is not None and np.isfinite(row["linear_rmse"]):
                    pv_fits.append({
                        "session": str(s["session"]),
                        "nPV": int(s.get("tagged", 0)),
                        "linearRmse": rnum(row["linear_rmse"], 3),
                        "quadraticRmse": rnum(row["quadratic_rmse"], 3),
                    })

    ood_6b = []
    for row in d6b["pooled"]["ood"]:
        if row["reference"] == "grating" and row["subset"] in ("all", "exact_contrast=1+spikes") and row["score"] in ("residual", "entropy", "low_broad_E/tag_PV", "low_E"):
            ood_6b.append({
                "target": row["target"],
                "subset": row["subset"],
                "score": row["score"],
                "auroc": rnum(row["auroc"], 4),
                "nSessions": int(row.get("n_sessions_auroc", 0)),
                "tprPct": rnum(row["tpr"] * 100, 2) if row.get("tpr") is not None else None,
            })

    # Same-2-PV-session fair comparison (dots, exact_contrast=1+spikes)
    same_pv = {}
    for row in d6b["pooled"].get("ood_same_PV_sessions", []):
        if row["reference"] == "grating" and row["target"] == "dots" and row["subset"] == "exact_contrast=1+spikes" and row["score"] in ("residual", "low_broad_E/tag_PV"):
            same_pv[row["score"]] = rnum(row["auroc"], 3)

    fpr_by_c = []
    for row in d6b["pooled"]["ood"]:
        if row["reference"] == "grating" and row["target"] == "dots" and row["score"] == "residual" and row["subset"].startswith("grating_c="):
            cval = float(row["subset"].split("=")[1])
            fpr_by_c.append({"contrast": cval, "fprPct": rnum(row["fpr"] * 100, 2)})
    fpr_by_c.sort(key=lambda x: x["contrast"])

    drift_cv = {}
    for row in d6b["pooled"]["scaling"]:
        if row["state"] == "all" and row["span"] == "supra" and row["population"] in ("narrow_PV", "broad_E", "broad_E/tag_PV", "projection_fraction"):
            drift_cv[row["population"]] = rnum(row["drift_cv"], 4)

    return {
        "exp6a": exp6a_rows,
        "exp6b": {
            "counts": counts,
            "contrasts": contrasts,
            "curves": dict(curves_by_pop),
            "pvFits": pv_fits,
            "ood": ood_6b,
            "samePvDotsMatched": same_pv,
            "fprByContrast": fpr_by_c,
            "driftCV": drift_cv,
        },
    }


def build_exp5():
    d5 = json.loads((BIOHPC / "exp5" / "exp5_lag_triad_results.json").read_text())
    lags = [int(x) for x in d5["lags_ms"]]

    # Synthetic triad: export exact, population-vector decoded, AND trained Poisson likelihood_rad2
    synth = {
        "high": defaultdict(lambda: {"q1Exact": [], "q5Exact": [], "q1Dec": [], "q5Dec": [], "q1Pois": [], "q5Pois": []}),
        "low": defaultdict(lambda: {"q1Exact": [], "q5Exact": [], "q1Dec": [], "q5Dec": [], "q1Pois": [], "q5Pois": []}),
    }
    tmp = defaultdict(dict)
    with open(BIOHPC / "exp5" / "exp5_synthetic_triad.csv") as f:
        for row in csv.DictReader(f):
            if row["W_ms"] == "20" and row["control"] == "latent_spikes" and row["gain_group"] == "A_quintile" and row["q"] in ("1", "5"):
                regime = "high" if float(row["nominal_hz"]) > 10 else "low"
                key = (regime, row["mechanism"], int(float(row["lag_ms"])), int(row["q"]))
                tmp[key] = (rnum(row["exact"], 5), rnum(row["decoded"], 5), rnum(row["likelihood_rad2"], 5))
    for regime in ("high", "low"):
        for mech in ("time_clock_1/u", "precision_1/u", "underdamped_sweep_+u"):
            for lag in lags:
                if lag < 20:
                    continue
                e1, d1, l1 = tmp.get((regime, mech, lag, 1), (None, None, None))
                e5, d5v, l5 = tmp.get((regime, mech, lag, 5), (None, None, None))
                synth[regime][mech]["q1Exact"].append(e1)
                synth[regime][mech]["q5Exact"].append(e5)
                synth[regime][mech]["q1Dec"].append(d1)
                synth[regime][mech]["q5Dec"].append(d5v)
                synth[regime][mech]["q1Pois"].append(l1)
                synth[regime][mech]["q5Pois"].append(l5)

    # Real Gardner MEC equal-rat curves (lags >= 40 ms): explicit open_field_1/all (excess) & sleep_box_1/tracked_zero (observed)
    mec_lags = [lag for lag in lags if lag >= 40]
    mec = {"foraging": {"q0": [], "q1": [], "q5": []}, "sleep": {"q0": [], "q1": [], "q5": []}}
    g_map = {}
    for row in d5["summary"]["gardner_equal_rat"]:
        if isinstance(row["q"], int) or str(row["q"]).isdigit():
            g_map[(row["epoch"], row["state"], int(row["q"]), int(row["lag_ms"]))] = rnum(row["mean"], 3)
    for lag in mec_lags:
        for qk, qn in [("q0", 0), ("q1", 1), ("q5", 5)]:
            mec["foraging"][qk].append(g_map.get(("open_field_1", "all", qn, lag)))
            mec["sleep"][qk].append(g_map.get(("sleep_box_1", "tracked_zero", qn, lag)))

    # Real Allen VISp stationary high-contrast (c=0.8): observed Q1/Q5 + psth_replay Q0 baseline (matching publication panel)
    v1_lags = [lag for lag in lags if lag >= 20]
    v1_acc = defaultdict(list)
    with open(BIOHPC / "exp5" / "exp5_allen_visp_lag_curves.csv") as f:
        for row in csv.DictReader(f):
            if row["W_ms"] == "20" and float(row["contrast"]) == 0.8 and row["state"] == "stationary_mean_abs" and row["control"] in ("observed", "psth_replay") and row["q"] in ("0", "1", "5"):
                v1_acc[(row["control"], int(row["q"]), int(float(row["lag_ms"])))].append(float(row["axial_rad2"]))
    visp = {"q0Replay": [], "q0Obs": [], "q1": [], "q5": []}
    for lag in v1_lags:
        for dst, ctrl, qn in [("q0Replay", "psth_replay", 0), ("q0Obs", "observed", 0), ("q1", "observed", 1), ("q5", "observed", 5)]:
            vals = v1_acc.get((ctrl, qn, lag), [])
            visp[dst].append(rnum(np.mean(vals) * 1000.0, 3) if vals else None)

    return {
        "synthLags": [l for l in lags if l >= 20],
        "mecLags": mec_lags,
        "vispLags": v1_lags,
        "synth": {k: dict(v) for k, v in synth.items()},
        "mec": mec,
        "visp": visp,
    }


def build_exp3():
    d3 = json.loads((BIOHPC / "exp3" / "exp3_maze_results.json").read_text())
    z = np.load(BIOHPC / "exp3" / "exp3_hero_maze_maps.npz")

    def pack_grid(arr, nd=4):
        return [[rnum(v, nd) for v in row] for row in arr]

    horizons = {}
    for rep in ("full", "64_landmark"):
        horizons[rep] = {}
        for mode in ("fixed", "geometric"):
            horizons[rep][mode] = []
            for tau in (8, 32, 128):
                h = d3["horizon_summary"][f"{rep}__{mode}__tau{tau}"]
                horizons[rep][mode].append({
                    "tau": tau,
                    "htWinPct": rnum(h["frac_mazes_ht_wins"] * 100, 1),
                    "deltaMean": rnum(h["delta_ht_minus_sr_mean"], 4),
                    "deltaSe": rnum(h["delta_ht_minus_sr_se"], 4),
                })

    ood = {}
    for rep in ("full", "64_landmark"):
        o = d3["ood_summary"][rep]
        ood[rep] = [
            {"id": "neg_log_Z", "label": "Trivial-irrep −log Z", "tprPct": rnum(o["neg_log_Z"]["tpr_at_val_5pct_fpr"] * 100, 1), "auroc": rnum(o["neg_log_Z"]["auroc_maze_mean"], 3)},
            {"id": "entropy", "label": "Orientation entropy", "tprPct": rnum(o["entropy"]["tpr_at_val_5pct_fpr"] * 100, 1), "auroc": rnum(o["entropy"]["auroc_maze_mean"], 3)},
            {"id": "unc_maxp", "label": "1 − max p(g|y)", "tprPct": rnum(o["unc_maxp"]["tpr_at_val_5pct_fpr"] * 100, 1), "auroc": rnum(o["unc_maxp"]["auroc_maze_mean"], 3)},
            {"id": "euclid", "label": "Euclidean distance", "tprPct": rnum(o["euclid"]["tpr_at_val_5pct_fpr"] * 100, 1), "auroc": rnum(o["euclid"]["auroc_maze_mean"], 3)},
        ]

    return {
        "horizons": horizons,
        "ood": ood,
        "maze": {
            "size": 24,
            "wallBase": z["wall_base"].astype(int).tolist(),
            "wallViol": z["wall_viol"].astype(int).tolist(),
            "doorCells": z["door_cells"].astype(int).tolist(),
            "startRC": z["start_rc"].astype(int).tolist(),
            "ht32": pack_grid(z["ht_32_map"], 4),
            "sr32": pack_grid(z["sr_32_map"], 4),
            "negLogZ": pack_grid(z["neg_log_Z_map"], 3),
            "entropy": pack_grid(z["entropy_map"], 3),
        },
    }


def build_exp7():
    d7 = json.loads((BIOHPC / "exp7" / "exp7_bistable_results.json").read_text())
    per_target = {}
    with open(BIOHPC / "exp7" / "exp7_per_target.csv") as f:
        for row in csv.DictReader(f):
            pol = row["policy"]
            cond = row["condition"]
            dyn = row["dynamics"]
            eta = str(float(row["eta"]))
            tgt = row["target"]
            if cond == "P3_jammed_kc6":
                continue
            key = f"{pol}|{dyn}|{eta}"
            per_target.setdefault(key, {}).setdefault(cond, {})[tgt] = {
                "cued": rnum(float(row["cued_mean"]) * 100.0, 2),
                "strict": rnum(float(row["strict_mean"]) * 100.0, 2) if row["strict_mean"] else None,
                "strictLo": rnum(float(row["strict_lo"]) * 100.0, 2) if row["strict_lo"] else None,
                "strictHi": rnum(float(row["strict_hi"]) * 100.0, 2) if row["strict_hi"] else None,
                "common": row["common_vacant_route"] == "True",
            }
    contrasts = {}
    for c in d7["topology_contrasts"]:
        key = f"{c['policy']}|{c['dynamics']}|{float(c['eta'])}"
        contrasts[key] = {
            "strict321Gap": rnum(c["strict"]["star_minus_center_321"]["mean"] * 100.0, 2),
            "strictInteraction": rnum(c["strict"]["interaction_321_minus_213"]["mean"] * 100.0, 2),
            "strictInteractionLo": rnum(c["strict"]["interaction_321_minus_213"]["lo"] * 100.0, 2),
            "strictInteractionHi": rnum(c["strict"]["interaction_321_minus_213"]["hi"] * 100.0, 2),
        }
    z = np.load(BIOHPC / "exp7" / "exp7_hero_rasters.npz", allow_pickle=True)
    # Downsample 401 -> 101 points (every 20 ms across 0..2000 ms) for compact bundle
    t_ms = [round(float(x) * 1000.0, 1) for x in z["t"][::4]]
    hub_sup = [rnum(float(v), 5) for v in z["ring_r"][1, 0, ::4, 0, :].max(axis=-1)]
    hub_bis = [rnum(float(v), 5) for v in z["ring_r"][1, 1, ::4, 0, :].max(axis=-1)]
    return {
        "nSeeds": int(d7["n_seeds"]),
        "hardware": "UTSW BioHPC RTX PRO 6000 Blackwell",
        "elapsedS": rnum(d7["elapsed_s"], 1),
        "rOffThresh": rnum(float(z["r_off_thresh"]), 3),
        "topologies": [
            {"id": "Star4_empty_hub_buf", "label": "Star4 · Hub (deg 3)"},
            {"id": "C4_empty_buf", "label": "C4 · Cycle (deg 2)"},
            {"id": "P4_center_empty_buf", "label": "P4 · Center buf (deg 2)"},
            {"id": "P4_end_empty_buf", "label": "P4 · End buf (deg 2)"},
        ],
        "perms": ["123", "132", "213", "231", "312", "321"],
        "matrix": per_target,
        "contrasts": contrasts,
        "hubTrace": {
            "tMs": t_ms,
            "supercritical": hub_sup,
            "bistable": hub_bis,
        },
    }


def build_exp8():
    d8 = json.loads((BIOHPC / "exp8" / "exp8_v1_variance_stabilized_ood_results.json").read_text())
    scores = [
        "raw_residual",
        "poisson_z_residual",
        "anscombe_residual",
        "rate_conditioned_quantile_raw",
        "rate_conditioned_quantile_anscombe",
        "anscombe_residual_centered",
    ]
    cfpr = {"full_qc": {}, "good_only": {}}
    with open(BIOHPC / "exp8" / "exp8_contrast_fpr.csv") as f:
        for row in csv.DictReader(f):
            if row["session"] == "session_macro" and row["contrast"] != "pooled" and row["score"] in scores:
                cfpr[row["qc"]].setdefault(row["score"], []).append(
                    (float(row["contrast"]), rnum(float(row["fpr"]) * 100.0, 2))
                )
    contrasts = sorted({pt[0] for pt in cfpr["full_qc"]["raw_residual"]})
    cfpr_clean = {
        qc: {sc: [p[1] for p in sorted(pts)] for sc, pts in mp.items()}
        for qc, mp in cfpr.items()
    }
    flat = {"full_qc": {}, "good_only": {}}
    with open(BIOHPC / "exp8" / "exp8_fpr_summary.csv") as f:
        for row in csv.DictReader(f):
            if row["session"] == "session_macro" and row["score"] in scores:
                flat[row["qc"]][row["score"]] = {
                    "lowC": rnum(float(row["low_c_fpr"]) * 100.0, 2),
                    "highC": rnum(float(row["high_c_fpr"]) * 100.0, 2),
                    "pooled": rnum(float(row["pooled_fpr"]) * 100.0, 2),
                    "flatness": rnum(float(row["fpr_flatness"]) * 100.0, 2),
                }
    macro_ood = {"full_qc": {}, "good_only": {}}
    all_scores = scores + ["scalar_epv_high"]
    for qc in ("full_qc", "good_only"):
        for subset in ("all", "exact_spikes", "exact_contrast=1+spikes"):
            sub_out = {}
            for sc in all_scores:
                sess = "tagged_PV_sessions_macro" if sc.startswith("scalar_") else "session_macro"
                rows = [
                    r for r in d8["pooled"]["ood"]
                    if r["session"] == sess and r["qc"] == qc and r["subset"] == subset and r["score"] == sc
                ]
                aurocs = [float(r["auroc"]) for r in rows if r["auroc"] is not None]
                tprs = [float(r["tpr"]) * 100.0 for r in rows if r["tpr"] is not None]
                sub_out[sc] = {
                    "auroc": rnum(np.mean(aurocs), 4) if aurocs else None,
                    "tprPct": rnum(np.mean(tprs), 2) if tprs else None,
                    "nTarget": int(sum(r["n_target"] or 0 for r in rows)),
                }
            macro_ood[qc][subset] = sub_out
    return {
        "contrasts": contrasts,
        "contrastFpr": cfpr_clean,
        "flatness": flat,
        "macroOod": macro_ood,
    }


def build_exp9():
    d9 = json.loads((BIOHPC / "exp9" / "exp9_mec_theta_vs_momentum_results.json").read_text())
    lags = [int(x) for x in d9["lags_ms"]]
    deltas = [int(x) for x in d9["signed_deltas_ms"]]
    by_state = defaultdict(list)
    for r in d9["summary"]["equal_rat_curves"]:
        by_state[f"{r['epoch']}|{r['state']}"].append(r)
    states_out = {}
    for key, rows in by_state.items():
        rows.sort(key=lambda x: x["lag_ms"])
        states_out[key] = {
            "speedCmS": rnum(rows[0]["speed_cm_s"], 2),
            "halfPeriodMs": rnum(rows[0]["total_half_period_ms"], 2),
            "obs": [rnum(r.get("observed_cm2"), 3) for r in rows],
            "excess": [rnum(r.get("excess_cm2"), 3) for r in rows],
            "thetaExcess": [rnum(r.get("theta_excess_cm2"), 3) for r in rows],
            "thetaContrib": [
                rnum(r["theta_replay_cm2"] - r["replay_cm2"], 3)
                if r.get("theta_replay_cm2") is not None and r.get("replay_cm2") is not None
                else None
                for r in rows
            ],
            "signedCorr": [rnum(r.get("observed_residual_signed_corr"), 4) for r in rows if r["lag_ms"] in deltas],
            "thetaNullCorr": [rnum(r.get("theta_replay_residual_signed_corr"), 4) for r in rows if r["lag_ms"] in deltas],
            "adjCm2": [rnum(r.get("observed_adjacent_cm2"), 3) for r in rows if r["lag_ms"] in deltas],
        }
    summary_out = {}
    for r in d9["summary"]["equal_rat"]:
        k = f"{r['epoch']}|{r['state']}"
        summary_out[k] = {
            "speedCmS": rnum(r["speed_cm_s"], 2),
            "halfPeriodMs": rnum(r["total_half_period_ms"], 2),
            "peakMs": int(r["excess_peak_ms"]) if r.get("excess_peak_ms") is not None else int(r["observed_peak_ms"]),
            "ratio240_120": rnum(r.get("excess_ratio240_120"), 3),
            "thetaRatio240_120": rnum(r.get("theta_excess_ratio240_120"), 3),
            "fracRemoved60": rnum(r.get("fraction_removed_60") * 100.0, 2) if r.get("fraction_removed_60") is not None else None,
            "excess60": rnum(r.get("excess_60_cm2"), 2),
            "thetaExcess60": rnum(r.get("theta_excess_60_cm2"), 2),
        }
    return {
        "lagsMs": lags,
        "deltasMs": deltas,
        "states": states_out,
        "summary": summary_out,
    }


def verify_scientific_invariants(bundle: dict):
    """Independent assertions preventing silent column/endpoint extraction bugs."""
    e4 = { (c["id"], c["eta"]): c for c in bundle["exp4"]["conditions"] }
    star = e4[("Star4_empty_hub_buf", 0.05)]
    p3 = e4[("P3_jammed_kc6", 0.05)]
    p4 = e4[("P4_center_empty_buf", 0.05)]
    assert abs(star["recall321"]["mean"] - 75.0) < 0.1, f"Star4 321 cued recall wrong: {star['recall321']}"
    assert abs(star["recall321Strict"]["mean"] - 0.0) < 0.1, f"Star4 strict recall wrong: {star['recall321Strict']}"
    assert abs(p3["recall321"]["mean"] - 28.12) < 0.1, f"P3 321 recall wrong: {p3['recall321']}"
    assert abs(p3["ctmc321"] - 27.09) < 0.2, f"P3 CTMC 321 wrong: {p3['ctmc321']}"
    assert abs(p4["recall321"]["mean"] - 6.25) < 0.1, f"P4 321 recall wrong: {p4['recall321']}"

    # Exp 4 raster targetDeg must be init_phases[target], NOT degrees(item IDs)!
    td = bundle["exp4"]["heroRaster"]["targetDeg"]
    assert abs(td[1] - 307.8) < 0.2 and abs(td[2] - 252.2) < 0.2 and abs(td[3] - 158.3) < 0.2, f"Raster targets wrong: {td}"
    assert abs(bundle["exp4"]["heroRaster"]["checkpointMs"] - 435.0) < 1.0

    # Exp 5 explicit MEC sleep & VISp replay
    assert bundle["exp5"]["mec"]["sleep"]["q0"][3] is not None, "Missing MEC sleep_box_1/tracked_zero"
    assert bundle["exp5"]["visp"]["q0Replay"][1] is not None, "Missing VISp psth_replay baseline"
    assert bundle["exp5"]["synth"]["low"]["precision_1/u"]["q5Pois"][0] is not None, "Missing low-count Poisson likelihood_rad2"

    # Exp 6B counts & dot-motion matched AUROC
    c6 = bundle["exp6"]["exp6b"]["counts"]
    assert (c6["broad_E"], c6["tag_PV"], c6["tag_SOM"], c6["tag_VIP"]) == (373, 32, 11, 3), f"Exp6B counts mismatch: {c6}"
    dots_m = [r for r in bundle["exp6"]["exp6b"]["ood"] if r["target"] == "dots" and r["subset"] == "exact_contrast=1+spikes" and r["score"] == "residual"][0]
    assert abs(dots_m["auroc"] - 0.986) < 0.002, f"Exp6B dots matched wrong: {dots_m}"

    # Exp 3 OOD
    z3 = bundle["exp3"]["ood"]["full"][0]
    assert abs(z3["tprPct"] - 27.7) < 0.2, f"Exp3 -log Z TPR wrong: {z3}"

    # Wave-3 Exp 7 strict bistable vacancy & common-neighbor interaction
    e7 = bundle["exp7"]
    s7_321 = e7["matrix"]["vacancy_gain|subcritical_bistable|0.05"]["Star4_empty_hub_buf"]["321"]["strict"]
    p7_213 = e7["matrix"]["vacancy_gain|subcritical_bistable|0.05"]["P4_center_empty_buf"]["213"]["strict"]
    p7_321 = e7["matrix"]["vacancy_gain|subcritical_bistable|0.05"]["P4_center_empty_buf"]["321"]["strict"]
    sup7 = e7["matrix"]["exp4_fixed_k6|supercritical_exp4|0.05"]["Star4_empty_hub_buf"]["321"]["strict"]
    assert abs(s7_321 - 100.0) < 0.1, f"Exp7 Star4 strict 321 wrong: {s7_321}"
    assert abs(p7_213 - 90.62) < 0.2 and abs(p7_321 - 6.25) < 0.2, f"Exp7 P4 213/321 wrong: {p7_213}/{p7_321}"
    assert abs(sup7 - 0.0) < 0.1, f"Exp7 supercritical strict must be 0: {sup7}"

    # Wave-3 Exp 8 calibrated V1 OOD & good_only robustness
    e8 = bundle["exp8"]
    assert abs(e8["flatness"]["full_qc"]["raw_residual"]["flatness"] - 12.33) < 0.1
    assert abs(e8["flatness"]["full_qc"]["poisson_z_residual"]["flatness"] - 5.67) < 0.1
    assert abs(e8["macroOod"]["full_qc"]["exact_contrast=1+spikes"]["anscombe_residual"]["auroc"] - 0.9714) < 0.002
    assert abs(e8["macroOod"]["good_only"]["exact_contrast=1+spikes"]["anscombe_residual"]["auroc"] - 0.9670) < 0.002

    # Wave-3 Exp 9 MEC 60 ms dissection
    e9 = bundle["exp9"]
    hi9 = e9["summary"]["open_field_1|high"]
    assert hi9["peakMs"] == 60 and abs(hi9["fracRemoved60"] - 4.47) < 0.2, f"Exp9 high summary wrong: {hi9}"
    hi9_r60 = e9["states"]["open_field_1|high"]["signedCorr"][2]  # delta = 60 ms
    assert hi9_r60 < -0.035, f"Exp9 high 60 ms velocity corr should be strongly negative: {hi9_r60}"


def sync_assets():
    bench_dst = DOCS / "bench"
    if bench_dst.exists():
        shutil.rmtree(bench_dst)
    shutil.copytree(REPO / "circuit-bench" / "dist", bench_dst)

    fig_dst = DOCS / "assets" / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for src in [
        REPO / "figures" / "fig1_unification_architecture.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_0_setup_overview.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_1_four_ring_lesion.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_2_real_data_discovery.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_3_maze_and_evidence.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_4_wm_jamming_workspace.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_5_lag_curve_triad.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_6_epv_manifold_ood.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_7_bistable_vacancy.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_8_v1_calibrated_ood.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_9_mec_theta_vs_momentum.png",
    ]:
        shutil.copy2(src, fig_dst / src.name)

    slides_dst = DOCS / "assets" / "slides"
    if slides_dst.exists():
        shutil.rmtree(slides_dst)
    shutil.copytree(REPO / "figures" / "slides_preview", slides_dst)

    pdfs_dst = DOCS / "assets" / "pdfs"
    pdfs_dst.mkdir(parents=True, exist_ok=True)
    for pdf_name in [
        "Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf",
        "Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf",
    ]:
        shutil.copy2(REPO / pdf_name, pdfs_dst / pdf_name)


def check_hygiene():
    hits = []
    for p in DOCS.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".png", ".pdf", ".jpg", ".jpeg", ".webp"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        m = FORBIDDEN_RE.search(text)
        if m:
            hits.append((str(p.relative_to(REPO)), m.group(0)))
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Verify docs/ bundle parity, scientific invariants & hygiene")
    args = ap.parse_args()

    bundle = {
        "version": "2.0",
        "exp4": build_exp4(),
        "exp6": build_exp6(),
        "exp5": build_exp5(),
        "exp3": build_exp3(),
        "exp7": build_exp7(),
        "exp8": build_exp8(),
        "exp9": build_exp9(),
    }
    verify_scientific_invariants(bundle)
    js_payload = "globalThis.PAPER_DATA = " + json.dumps(bundle, separators=(",", ":")) + ";\n"

    out_path = DOCS / "data" / "paper-bundle.js"
    if args.check:
        assert out_path.exists(), f"Missing {out_path}"
        assert out_path.read_text(encoding="utf-8") == js_payload, "docs/data/paper-bundle.js is stale; re-run build script"
        hits = check_hygiene()
        assert not hits, f"Hygiene violations found: {hits}"
        assert (DOCS / "index.html").exists(), "Missing docs/index.html"
        assert (DOCS / "bench" / "index.html").exists(), "Missing docs/bench/index.html"
        assert (DOCS / "bench" / "tasks.html").exists(), "Missing docs/bench/tasks.html"
        assert (DOCS / "bench" / "learn.html").exists(), "Missing docs/bench/learn.html"
        assert (DOCS / "bench" / "counterexamples.js").exists(), "Missing docs/bench/counterexamples.js"
        assert (DOCS / "bench" / "app.js").read_text() == (REPO / "circuit-bench" / "dist" / "app.js").read_text(), "docs/bench/app.js out of sync"
        assert (DOCS / "bench" / "plastic.js").read_text() == (REPO / "circuit-bench" / "dist" / "plastic.js").read_text(), "docs/bench/plastic.js out of sync"
        print(f"PASS Living Paper build parity, scientific invariants & hygiene ({len(js_payload)/1024:.1f} KB bundle, 0 leaks)")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(js_payload, encoding="utf-8")
    sync_assets()
    hits = check_hygiene()
    if hits:
        print("HYGIENE ERROR:", hits, file=sys.stderr)
        sys.exit(1)
    print(f"Built docs/data/paper-bundle.js ({len(js_payload)/1024:.1f} KB) + synced docs/bench/ and docs/assets/ [ALL INVARIANTS + CLEAN_HYGIENE]")


if __name__ == "__main__":
    main()
