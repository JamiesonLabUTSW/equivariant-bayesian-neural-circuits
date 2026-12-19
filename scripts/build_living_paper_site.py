#!/usr/bin/env python3
"""Build and verify the self-contained public Living Paper static site in docs/.

Extracts exact verified BioHPC experiment receipts (Exp 3-15, Waves 1-5) into
docs/data/paper-bundle.js, syncs Circuit Bench v3.2 into docs/bench/, and stages
17 publication figures, 24 slide previews, and standalone PDFs into docs/assets/.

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


def build_exp10():
    d10 = json.loads((BIOHPC / "exp10" / "exp10_mec_heading_sweeps_results.json").read_text())
    er = d10["summary"]["equal_rat"]
    lags = [int(x) for x in d10["lags_ms"]]
    deltas = [int(x) for x in d10["signed_deltas_ms"]]
    cyc_lags = [int(x) for x in d10["cycle_lags_ms"]]

    dir_idx = {}
    for r in er["directional_lag_curves"]:
        dir_idx[(r["state"], r["control"], int(r["lag_ms"]))] = r
    ph_idx = defaultdict(list)
    for r in er["theta_phase_sweeps"]:
        ph_idx[(r["state"], r["control"])].append(r)
    cyc_idx = {}
    for r in er["cycle_alternation"]:
        cyc_idx[(r["state"], r["control"], int(r["lag_ms"]))] = r
    sw_idx = {(r["state"], r["control"]): r for r in er["sweep_summary"]}

    states_out = {}
    for st in ("high", "running", "immobile"):
        ph_obs = sorted(ph_idx[(st, "observed")], key=lambda x: int(x["phase_bin"]))
        ph_null = sorted(ph_idx[(st, "theta_replay")], key=lambda x: int(x["phase_bin"]))
        sw_o = sw_idx[(st, "observed")]
        sw_n = sw_idx[(st, "theta_replay")]
        states_out[st] = {
            "speedCmS": rnum(sw_o["speed_cm_s"], 2),
            "thetaHz": rnum(sw_o["subset_a_peak_hz"], 2),
            "forwardAmpCm": rnum(sw_o["peak_to_trough_parallel_cm"], 2),
            "forwardNullAmpCm": rnum(sw_n["peak_to_trough_parallel_cm"], 2),
            "profileCorrPar": rnum(sw_o["profile_corr_parallel"], 3),
            "parThetaExcess": [rnum(dir_idx[(st, "theta_excess", l)]["cov_parallel_cm2"], 2) for l in lags],
            "perpThetaExcess": [rnum(dir_idx[(st, "theta_excess", l)]["cov_perp_cm2"], 2) for l in lags],
            "parSignedR": [rnum(dir_idx[(st, "observed", d)].get("r_parallel"), 4) for d in deltas],
            "perpSignedR": [rnum(dir_idx[(st, "observed", d)].get("r_perp"), 4) for d in deltas],
            "phaseDeg": [rnum(np.degrees(r["phase_center_rad"]), 1) for r in ph_obs],
            "phaseParB": [rnum(r["mean_parallel_b_cm"], 3) for r in ph_obs],
            "phaseParC": [rnum(r["mean_parallel_c_cm"], 3) for r in ph_obs],
            "phaseParNull": [rnum(r["mean_parallel_cm"], 3) for r in ph_null],
            "phasePerpCov": [rnum(r["shared_perp_cm2"], 2) for r in ph_obs],
            "cycleObsPerp": [rnum(cyc_idx[(st, "observed", cl)]["r_perp"], 4) for cl in cyc_lags],
            "cycleNullPerp": [rnum(cyc_idx[(st, "theta_replay", cl)]["r_perp"], 4) for cl in cyc_lags],
        }

    bof = d10["bounded_oscillator_fit"]
    return {
        "lagsMs": lags,
        "deltasMs": deltas,
        "cycleLagsMs": cyc_lags,
        "states": states_out,
        "fit": {
            "oscR2": rnum(bof["oscillator"]["r2"], 3),
            "oscSse": rnum(bof["oscillator"]["weighted_sse"], 3),
            "parSignedR2": rnum(bof["oscillator"]["parallel"]["signed_r2"], 3),
            "perpCovR2": rnum(bof["oscillator"]["perp"]["cov_r2"], 3),
            "perpSignedR2": rnum(bof["oscillator"]["perp"]["signed_r2"], 3),
            "parSignedPred": [rnum(x, 4) for x in bof["oscillator"]["parallel"]["signed_r"]],
            "perpSignedPred": [rnum(x, 4) for x in bof["oscillator"]["perp"]["signed_r"]],
            "diffR2": rnum(bof["diffusion"]["r2"], 2),
            "diffSse": rnum(bof["diffusion"]["weighted_sse"], 2),
            "ballR2": rnum(bof["ballistic"]["r2"], 2),
            "ballSse": rnum(bof["ballistic"]["weighted_sse"], 2),
        },
    }


def build_exp11():
    d11 = json.loads((BIOHPC / "exp11" / "exp11_gamma_poisson_hierarchy_results.json").read_text())
    areas_by_mode = {"full": [], "matched": []}
    for r in d11["hierarchy_summary"]:
        areas_by_mode[r["mode"]].append({
            "area": r["area"],
            "score": rnum(r["hierarchy_score"], 2),
            "nSessions": int(r["n_sessions"]),
            "meanUnits": rnum(r["mean_n_units"], 1),
            "fano": rnum(r["mean_fano"], 3),
            "phi": rnum(r["phi_pop"], 4),
            "alpha": rnum(r["alpha"], 2),
            "rawTilt": rnum(r["raw_residual_fpr_flatness"] * 100.0, 2),
            "poisTilt": rnum(r["poisson_z_residual_fpr_flatness"] * 100.0, 2),
            "nbEbTilt": rnum(r["nb_z_eb_residual_fpr_flatness"] * 100.0, 2),
            "ansAll": rnum(r["anscombe_residual_all_auroc"], 3),
            "ansC1": rnum(r["anscombe_residual_exact_contrast=1+spikes_auroc"], 3),
            "nbVsAll": rnum(r["nb_vs_residual_all_auroc"], 3),
            "nbVsC1": rnum(r["nb_vs_residual_exact_contrast=1+spikes_auroc"], 3),
            "nbEbC1": rnum(r["nb_z_eb_residual_exact_contrast=1+spikes_auroc"], 3),
        })
    for m in areas_by_mode:
        areas_by_mode[m].sort(key=lambda x: x["score"])

    spearman = {}
    for r in d11["hierarchy_correlations"]:
        if r["metric"] in (
            "nb_vs_residual_exact_contrast=1+spikes_auroc",
            "nb_vs_residual_all_auroc",
            "anscombe_residual_exact_contrast=1+spikes_auroc",
            "anscombe_residual_all_auroc",
        ):
            spearman[f"{r['mode']}|{r['metric']}"] = {
                "rho": rnum(r["rho"], 3),
                "pExact": rnum(r["p_exact"], 4),
            }

    # VISp calibration-vs-OOD Pareto table (full_qc and good_only)
    visp_cal = defaultdict(dict)
    with open(BIOHPC / "exp11" / "exp11_visp_nb_calibration.csv") as f:
        for row in csv.DictReader(f):
            if row["session"] == "session_macro" and row["contrast"] == "pooled":
                visp_cal[row["qc"]][row["score"]] = rnum(float(row["fpr_flatness"]) * 100.0, 2)
    visp_ood_acc = defaultdict(lambda: ([], []))
    with open(BIOHPC / "exp11" / "exp11_visp_nb_ood.csv") as f:
        for row in csv.DictReader(f):
            if row["session"] == "session_macro" and row["subset"] == "exact_contrast=1+spikes" and row["auroc"]:
                visp_ood_acc[(row["qc"], row["score"])][0].append(float(row["auroc"]))
                visp_ood_acc[(row["qc"], row["score"])][1].append(float(row["tpr"]) * 100.0)
    score_order = [
        ("raw_residual", "Raw count"),
        ("poisson_z_residual", "Poisson-z"),
        ("nb_z_pop_residual", "NB-z (pop)"),
        ("nb_z_eb_residual", "NB-z (EB)"),
        ("anscombe_residual", "Anscombe"),
        ("nb_vs_residual", "NB-VS (arcsinh)"),
        ("rate_conditioned_quantile_nb_vs", "Rate-q95 NB-VS"),
    ]
    visp_pareto = {}
    for qc in ("full_qc", "good_only"):
        rows_out = []
        for sc, lab in score_order:
            aus, tps = visp_ood_acc[(qc, sc)]
            rows_out.append({
                "id": sc,
                "label": lab,
                "tiltPP": visp_cal[qc].get(sc),
                "aurocC1": rnum(np.mean(aus), 4) if aus else None,
                "tprC1Pct": rnum(np.mean(tps), 1) if tps else None,
            })
        visp_pareto[qc] = rows_out

    return {
        "nAreas": 8,
        "matchN": int(d11["match_n"]),
        "areas": areas_by_mode,
        "spearman": spearman,
        "vispPareto": visp_pareto,
    }


def build_exp12():
    d12 = json.loads((BIOHPC / "exp12" / "exp12_spiking_dh_results.json").read_text())
    pf = d12["part_a"]["preflight"]
    ms = [int(r["M"]) for r in pf]
    cond_map = {}
    for c in d12["part_a"]["conditions"]:
        for ti, tgt in enumerate(d12["part_a"]["target_order"]):
            cued = np.array(c["by_target_seed"]["cued"][ti], dtype=bool)
            vac = np.array(c["by_target_seed"]["hub_peak"][ti], dtype=float) < 0.10
            cond_map[(int(c["M"]), c["condition"], tgt)] = rnum(float(np.mean(cued & vac)) * 100.0, 2)
    c1024 = [c for c in d12["part_a"]["contrasts"] if int(c["M"]) == 1024][0]

    b_rows = {}
    with open(BIOHPC / "exp12" / "exp12_dh6_parallel_lesion.csv") as f:
        for row in csv.DictReader(f):
            if row["target"] == "3254" and row["status"] == "intact":
                b_rows[row["topology"]] = rnum(float(row["t_converge_ms"]), 1)
    g_map = {(g["topology"], g["status"]): g for g in d12["part_b"]["graphs"]}
    graphs_out = []
    for topo, n_edges, nu in [("Star6", 5, 1), ("DH6", 9, 2), ("C6", 6, 3)]:
        graphs_out.append({
            "topology": topo,
            "nEdges": n_edges,
            "matchingNumber": nu,
            "intactPct": rnum(g_map[(topo, "intact")]["nonidentity_strict_recall"] * 100.0, 1),
            "lesionPct": rnum(g_map[(topo, "hub0_lesion")]["nonidentity_strict_recall"] * 100.0, 1),
            "doubleSwapMs": b_rows[topo],
        })

    # Compact 0..500 ms hub traces (~63 frames, every 2nd saved stride-8 frame = 8 ms step)
    z = np.load(BIOHPC / "exp12" / "exp12_hero_rasters.npz", allow_pickle=True)
    t_ms = z["t"] * 1000.0
    m500 = t_ms <= 500.5
    t_sub = t_ms[m500][::2]
    r_sub = z["ring_r"][:, m500, :, :][:, ::2, :, :].astype(np.float32)
    return {
        "nSeeds": int(d12["part_a"].get("n_seeds", 64)),
        "elapsedS": rnum(d12.get("elapsed_s"), 2),
        "partA": {
            "mValues": ms,
            "mStar": d12["part_a"].get("M_star"),
            "offIgnPct": [rnum(r["off_ignition_rate"] * 100.0, 1) for r in pf],
            "relayStrictPct": [rnum(r["relay_strict_recall"] * 100.0, 1) for r in pf],
            "driftDeg": [rnum(r["bump_median_drift_deg"], 2) for r in pf],
            "star321": [cond_map[(m, "Star4_empty_hub_buf", "321")] for m in ms],
            "star213": [cond_map[(m, "Star4_empty_hub_buf", "213")] for m in ms],
            "p4_213": [cond_map[(m, "P4_center_empty_buf", "213")] for m in ms],
            "p4_321": [cond_map[(m, "P4_center_empty_buf", "321")] for m in ms],
            "gap1024PP": rnum(c1024["star_minus_center_321"]["mean"] * 100.0, 2),
            "inter1024PP": rnum(c1024["interaction_321_minus_213"]["mean"] * 100.0, 2),
            "inter1024Lo": rnum(c1024["interaction_321_minus_213"]["lo"] * 100.0, 2),
            "inter1024Hi": rnum(c1024["interaction_321_minus_213"]["hi"] * 100.0, 2),
        },
        "partB": {
            "graphs": graphs_out,
            "speedupVsStar6": rnum(b_rows["Star6"] / b_rows["DH6"], 2),
            "traces": {
                "tMs": [rnum(x, 1) for x in t_sub],
                "dh6Hub0": [rnum(v, 3) for v in r_sub[0, :, 0, :].max(axis=-1)],
                "dh6Hub1": [rnum(v, 3) for v in r_sub[0, :, 1, :].max(axis=-1)],
                "star6Hub0": [rnum(v, 3) for v in r_sub[1, :, 0, :].max(axis=-1)],
                "star6Hub1": [rnum(v, 3) for v in r_sub[1, :, 1, :].max(axis=-1)],
            },
        },
    }


def build_exp13():
    d13 = json.loads((BIOHPC / "exp13" / "exp13_allen_recurrence_results.json").read_text())
    areas_ord = ["LGd", "LP", "VISp", "VISl", "VISrl", "VISal", "VISpm", "VISam"]
    h_map = {(r["qc"], r["mode"], r["detector"], r["subset"], r["area"]): r for r in d13["hierarchy"]}
    hc_map = {(r["qc"], r["mode"], r["detector"], r["subset"], r["contrast"]): r for r in d13["hierarchy_contrasts"]}
    tc_map = {(r["area"], r["window"], r["matching"], r["detector"], r["subset"]): r for r in d13["timecourse"]}
    wc_map = {(r["area"], r["window"], r["matching"], r["detector"], r["subset"]): r for r in d13["window_contrasts"]}
    beh_map = {(r["area"], r["metric"]): r for r in d13["behavior"]}

    wins = ["w0_ff", "w1_early", "w2_sust", "w3_late"]
    areas_out = []
    for a in areas_ord:
        hf = h_map[("full_qc", "full", "anscombe_residual", "exact_contrast=1+spikes", a)]
        h30c = h_map[("full_qc", "matched_30", "anscombe_residual", "exact_contrast=1+spikes", a)]
        h30a = h_map[("full_qc", "matched_30", "anscombe_residual", "all", a)]
        w_c1 = [rnum(tc_map[(a, w, "unthinned", "anscombe_residual", "exact_contrast=1+spikes")]["auroc"], 3) for w in wins]
        d_c1 = wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", "exact_contrast=1+spikes")]
        d_all = wc_map[(a, "w1_early", "binomial_thinned", "anscombe_residual", "all")]
        ba = beh_map[(a, "anscombe_auroc")]
        areas_out.append({
            "area": a,
            "nSess": int(hf["n_sessions"]),
            "fullC1": rnum(hf["auroc"], 3),
            "m30C1": rnum(h30c["auroc"], 3),
            "m30All": rnum(h30a["auroc"], 3),
            "winC1": w_c1,
            "thinDeltaC1": rnum(d_c1["delta"], 3),
            "thinPC1": rnum(d_c1["p_sign_flip"], 4),
            "thinDeltaAll": rnum(d_all["delta"], 3),
            "thinPAll": rnum(d_all["p_sign_flip"], 4),
            "statAuroc": rnum(ba["mean_a"], 3),
            "runAuroc": rnum(ba["mean_b"], 3),
            "nBeh": int(ba["n_sessions"]),
        })
    ct_f = hc_map[("full_qc", "full", "anscombe_residual", "exact_contrast=1+spikes", "cortex_minus_thalamus")]
    ct_30 = hc_map[("full_qc", "matched_30", "anscombe_residual", "exact_contrast=1+spikes", "cortex_minus_thalamus")]
    return {
        "nSessions": int(d13["n_sessions"]),
        "windows": ["30-80 ms", "80-130 ms", "130-180 ms", "180-230 ms"],
        "areas": areas_out,
        "cortexMinusThalFull": rnum(ct_f["delta"], 3),
        "cortexMinusThalFullP": rnum(ct_f["p_sign_flip"], 4),
        "cortexMinusThalM30": rnum(ct_30["delta"], 3),
        "cortexMinusThalM30P": rnum(ct_30["p_sign_flip"], 4),
    }


def build_exp14():
    d14 = json.loads((BIOHPC / "exp14" / "exp14_mec_multimodule_results.json").read_text())
    eq_lock = {(r["state"], r["control"]): r for r in d14["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "locking"}
    pairs = [
        {
            "label": f"{r['recording']} {r['unit'].replace('spikes_', '')}",
            "plvPar": rnum(r["plv_parallel"], 3),
            "plvPerp": rnum(r["plv_perp"], 3),
            "rPerp": rnum(r["r_perp"], 3),
            "reb": rnum(r["rebound_120_to_240"], 3),
        }
        for r in d14["cross_module"]
        if r["level"] == "unit" and r["measure"] == "locking" and r["state"] == "high" and r["control"] == "observed"
    ]
    inc_hi = sorted([r for r in d14["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "increment" and r["state"] == "high" and r["control"] == "theta_excess"], key=lambda r: r["lag_ms"])
    cyc_hi = sorted([r for r in d14["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "high" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    cyc_nu = sorted([r for r in d14["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "high" and r["control"] == "theta_replay"], key=lambda r: r["lag_ms"])
    cyc_im = sorted([r for r in d14["cross_module"] if r["level"] == "equal_rat" and r["measure"] == "cycle" and r["state"] == "immobile" and r["control"] == "observed"], key=lambda r: r["lag_ms"])
    tp = {(r["kind"], r["frame"], r["state"], r["control"], r["stratum"], int(r["tau_ms"])): r for r in d14["turn_prediction"]}
    taus = [60, 100, 150, 200, 300, 400]
    pc = {(r["g_adapt"], float(r["theta_hz"])): r for r in d14["pacing_comparison"]}
    return {
        "nPairs": len(pairs),
        "locking": {
            "highObs": {"plvPar": rnum(eq_lock[("high", "observed")]["plv_parallel"], 3), "plvPerp": rnum(eq_lock[("high", "observed")]["plv_perp"], 3), "rPerp": rnum(eq_lock[("high", "observed")]["r_perp"], 3)},
            "immObs": {"plvPar": rnum(eq_lock[("immobile", "observed")]["plv_parallel"], 3), "plvPerp": rnum(eq_lock[("immobile", "observed")]["plv_perp"], 3)},
            "highNull": {"plvPar": rnum(eq_lock[("high", "theta_replay")]["plv_parallel"], 3), "plvPerp": rnum(eq_lock[("high", "theta_replay")]["plv_perp"], 3)},
            "pairs": pairs,
        },
        "lagsMs": [int(r["lag_ms"]) for r in inc_hi],
        "incPar": [rnum(r["cov_parallel_cm2"], 2) for r in inc_hi],
        "incPerp": [rnum(r["cov_perp_cm2"], 2) for r in inc_hi],
        "cycLagsMs": [int(r["lag_ms"]) for r in cyc_hi],
        "cycFast": [rnum(r["r_ab_perp"], 4) for r in cyc_hi],
        "cycNull": [rnum(r["r_ab_perp"], 4) for r in cyc_nu],
        "cycImm": [rnum(r["r_ab_perp"], 4) for r in cyc_im],
        "turns": {
            "tausMs": taus,
            "movPart": [rnum(tp[("consensus", "movement", "high", "observed", "all", t)]["partial_r"], 4) for t in taus],
            "movNull": [rnum(tp[("consensus", "movement", "high", "theta_replay", "all", t)]["partial_r"], 4) for t in taus],
            "azRaw": [rnum(tp[("consensus", "azimuth", "high", "observed", "all", t)]["raw_r"], 4) for t in taus],
            "azPart": [rnum(tp[("consensus", "azimuth", "high", "observed", "all", t)]["partial_r"], 4) for t in taus],
        },
        "canPacing": {
            "hz": [6, 8, 10],
            "adaptPeakHz": [rnum(pc[(0.078, float(f))]["mean_peak_hz"], 2) for f in (6, 8, 10)],
            "adaptFrac": [rnum(pc[(0.078, float(f))]["lateral_peak_fraction"], 3) for f in (6, 8, 10)],
            "ablatePeakHz": [rnum(pc[(0.0, float(f))]["mean_peak_hz"], 2) for f in (6, 8, 10)],
        },
    }


def build_exp15():
    d15 = json.loads((BIOHPC / "exp15" / "exp15_lif_bptt_results.json").read_text())
    pa, pb = d15["part_a"], d15["part_b"]
    a1 = {(r["synapse"], r["M"]): r for r in pa["rows"] if r["test"] == "A1"}
    c2 = {(c["synapse"], c["M"]): c for c in pa["contrasts"]}
    a3_sum = {(r["topology"], r["status"]): rnum(r["nonidentity_strict_recall"] * 100.0, 1) for r in pa["A3"]["summary"]}
    a3_3254 = {(r["topology"], r["status"]): r for r in pa["A3"]["rows"] if r["target"] == "3254"}
    cells = {(c["K"], c["N"], c["graph"], c["p_drop"], c["silence"]): c for c in pb["cells"]}

    def b_cell(k):
        c = cells[k]
        inc = c["evaluation"]["intact"]
        dom = c["evaluation"].get("dominant_lesion", {}).get("mean", {})
        both = c["evaluation"].get("both_lesion", {}).get("mean", {})
        bt = inc["by_target"]
        return {
            "intactPct": rnum(inc["mean"]["joint_accuracy"] * 100.0, 1),
            "supPct": rnum(inc["mean"]["supported_joint_accuracy"] * 100.0, 1),
            "acc321": rnum(bt["321"]["joint_accuracy"] * 100.0, 1) if "321" in bt else None,
            "accCyc": rnum(0.5 * (bt["231"]["joint_accuracy"] + bt["312"]["joint_accuracy"]) * 100.0, 1) if "231" in bt else None,
            "domLesionPct": rnum(dom["joint_accuracy"] * 100.0, 1) if dom else None,
            "domSupPct": rnum(dom["supported_joint_accuracy"] * 100.0, 1) if dom else None,
            "bothLesionPct": rnum(both["joint_accuracy"] * 100.0, 1) if both else None,
            "spokePct": rnum(c["wiring"]["spoke_fraction"] * 100.0, 1),
            "balance": rnum(c["wiring"].get("hub_balance_index"), 3),
        }

    return {
        "hardware": d15.get("hardware", "A100 GPU"),
        "elapsedS": rnum(d15["elapsed_s"], 1),
        "lif": {
            "mAll": [1, 4, 16, 64, 256],
            "mA2": [4, 16, 64, 256],
            "driftAmpa": [rnum(a1[("AMPA", m)]["bump_median_drift_deg"], 2) for m in (1, 4, 16, 64, 256)],
            "driftNmda": [rnum(a1[("NMDA", m)]["bump_median_drift_deg"], 2) for m in (1, 4, 16, 64, 256)],
            "routeAmpa": [rnum(c2[("AMPA", m)]["min_common_strict"] * 100.0, 1) for m in (4, 16, 64, 256)],
            "routeNmda": [rnum(c2[("NMDA", m)]["min_common_strict"] * 100.0, 1) for m in (4, 16, 64, 256)],
            "dh6Speedup": rnum(pa["A3"]["median_star_over_dh_speedup"], 2),
            "star6Intact": a3_sum[("Star6", "intact")],
            "star6Lesion": a3_sum[("Star6", "hub0_lesion")],
            "dh6Intact": a3_sum[("DH6", "intact")],
            "dh6Lesion": a3_sum[("DH6", "hub0_lesion")],
            "star6LockMs": rnum(a3_3254[("Star6", "intact")]["t_converge_ms"], 0),
            "dh6LockMs": rnum(a3_3254[("DH6", "intact")]["t_converge_ms"], 0),
        },
        "bptt": {
            "jamAll": b_cell((3, 3, "all", 0.0, 0.0)),
            "jamLocal": b_cell((3, 3, "local", 0.0, 0.0)),
            "freeAll0": b_cell((3, 4, "all", 0.0, 0.0)),
            "freeLocal0": b_cell((3, 4, "local", 0.0, 0.0)),
            "freeLocalSil": b_cell((3, 4, "local", 0.0, 0.1)),
            "s4Local0": b_cell((4, 6, "local", 0.0, 0.0)),
            "s4LocalDrop": b_cell((4, 6, "local", 0.25, 0.0)),
            "s4All0": b_cell((4, 6, "all", 0.0, 0.0)),
            "s4AllDrop": b_cell((4, 6, "all", 0.25, 0.0)),
        },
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

    # Wave-4 Exp 10 two-axis MEC sweeps & bounded oscillator fit
    e10 = bundle["exp10"]
    hi10 = e10["states"]["high"]
    assert abs(hi10["forwardAmpCm"] - 3.74) < 0.05, f"Exp10 forwardAmp wrong: {hi10['forwardAmpCm']}"
    idx120 = e10["lagsMs"].index(120)
    assert hi10["perpThetaExcess"][idx120] > 2.8 * hi10["parThetaExcess"][idx120], "Exp10 120 ms perp/par split wrong"
    assert hi10["cycleObsPerp"][2] > hi10["cycleObsPerp"][1] * 1.35, "Exp10 240 ms lateral rebound wrong"
    assert abs(e10["fit"]["oscR2"] - 0.624) < 0.01 and e10["fit"]["diffR2"] < -2.0, f"Exp10 fit wrong: {e10['fit']}"

    # Wave-4 Exp 11 Gamma-Poisson calibration & 8-area visual hierarchy
    e11 = bundle["exp11"]
    assert len(e11["areas"]["full"]) == 8 and len(e11["areas"]["matched"]) == 8
    assert all(a["alpha"] > 3.5 for a in e11["areas"]["full"]), "All 8 visual areas must satisfy alpha > 1"
    sp_c1 = e11["spearman"]["full|nb_vs_residual_exact_contrast=1+spikes_auroc"]
    assert abs(sp_c1["rho"] - 0.786) < 0.005 and sp_c1["pExact"] < 0.03, f"Exp11 Spearman wrong: {sp_c1}"
    p_eb = [r for r in e11["vispPareto"]["full_qc"] if r["id"] == "nb_z_eb_residual"][0]
    p_ans = [r for r in e11["vispPareto"]["full_qc"] if r["id"] == "anscombe_residual"][0]
    assert abs(p_eb["tiltPP"] - 4.06) < 0.1 and abs(p_ans["aurocC1"] - 0.9714) < 0.002

    # Wave-4 Exp 12 spiking phase boundaries & 6-ring DoubleHub DH6
    e12 = bundle["exp12"]
    assert e12["partA"]["offIgnPct"][0] > 90.0 and all(v == 0.0 for v in e12["partA"]["offIgnPct"][1:])
    assert abs(e12["partA"]["star321"][-1] - 98.44) < 0.1 and abs(e12["partA"]["p4_321"][-1] - 6.25) < 0.1
    assert abs(e12["partA"]["inter1024PP"] - 82.81) < 0.1
    g12 = {g["topology"]: g for g in e12["partB"]["graphs"]}
    assert g12["Star6"]["lesionPct"] == 0.0 and g12["DH6"]["lesionPct"] == 100.0 and g12["C6"]["lesionPct"] == 100.0
    assert abs(g12["DH6"]["doubleSwapMs"] - 164.0) < 1.0 and abs(g12["Star6"]["doubleSwapMs"] - 374.0) < 1.0

    # Wave-5 Exp 13 15-session Allen recurrence & thalamocortical step
    e13 = bundle["exp13"]
    assert e13["nSessions"] == 15 and abs(e13["cortexMinusThalFull"] - 0.190) < 0.005 and e13["cortexMinusThalFullP"] < 0.001
    visam13 = [a for a in e13["areas"] if a["area"] == "VISam"][0]
    assert visam13["thinDeltaC1"] > 0.05 and visam13["thinPC1"] < 0.001 and visam13["runAuroc"] > 0.99

    # Wave-5 Exp 14 multi-module MEC locking, turn control & 2D CAN pacing
    e14 = bundle["exp14"]
    assert e14["nPairs"] == 7 and abs(e14["locking"]["highObs"]["plvPerp"] - 0.611) < 0.01
    assert e14["cycFast"][4] > 3.0 * e14["cycFast"][2], "Exp14 cross-module 240 ms rebound wrong"
    assert e14["turns"]["movPart"][3] < -0.04, "Exp14 200 ms movement partial_r should be negative"
    assert abs(e14["canPacing"]["adaptPeakHz"][2] - 4.97) < 0.15

    # Wave-5 Exp 15 conductance LIF NMDA 16x savings & zero-relay BPTT emergent hubs
    e15 = bundle["exp15"]
    assert e15["lif"]["routeNmda"][1] > 95.0 and e15["lif"]["routeAmpa"][1] < 30.0
    assert abs(e15["lif"]["dh6Speedup"] - 2.49) < 0.05 and e15["lif"]["dh6Lesion"] > 95.0 and e15["lif"]["star6Lesion"] == 0.0
    assert e15["bptt"]["jamAll"]["acc321"] < 30.0 and e15["bptt"]["freeAll0"]["acc321"] == 100.0
    assert e15["bptt"]["s4LocalDrop"]["domLesionPct"] - e15["bptt"]["s4Local0"]["domLesionPct"] > 70.0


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
        REPO / "figures" / "biohpc" / "fig_biohpc_10_mec_heading_sweeps.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_11_gamma_poisson_hierarchy.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_12_spiking_and_dh6.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_13_allen_recurrence.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_14_mec_multimodule_can.png",
        REPO / "figures" / "biohpc" / "fig_biohpc_15_lif_and_bptt_hubs.png",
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
        "version": "4.0",
        "exp4": build_exp4(),
        "exp6": build_exp6(),
        "exp5": build_exp5(),
        "exp3": build_exp3(),
        "exp7": build_exp7(),
        "exp8": build_exp8(),
        "exp9": build_exp9(),
        "exp10": build_exp10(),
        "exp11": build_exp11(),
        "exp12": build_exp12(),
        "exp13": build_exp13(),
        "exp14": build_exp14(),
        "exp15": build_exp15(),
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
