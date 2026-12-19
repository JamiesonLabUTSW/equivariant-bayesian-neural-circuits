"""Audit the pilot, Exp 2, 5 and 6 summaries without refitting raw spikes.

Run recordings_check.py [repo] with Python 3.9+ and the standard library.
"""
import argparse
import cmath
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def table(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def archive(folder, stem):
    return json.loads((folder / (stem + ".json")).read_text(encoding="utf-8"))


def rows(t, **filters):
    return [r for r in t if all(r[k] == str(v) for k, v in filters.items())]


def one(t, **filters):
    matches = rows(t, **filters)
    assert len(matches) == 1, f"Found {len(matches)} rows for {filters}, expected one"
    return matches[0]


def check(found, expected, tol=1e-6):
    assert math.isclose(found, expected, rel_tol=0, abs_tol=tol), \
        f"Observed {found}, expected {expected} ± {tol}"


def group_mean(t, col):
    return mean(float(r[col]) for r in t)


def pilot_checks(data):
    pilot = archive(data, "real_neural_validation_summary")
    rat = table(data, "real_gardner_directional_fisher")
    for i, n, y, z in [(1, 166, 2507.5, 3612.2), (2, 168, 1923.5, 2266.5), (3, 149, 863.1, 867.2)]:
        module = rows(rat, module=f"Module {i}")
        assert len(module) == 4 and all(int(r["n_cells"]) == n for r in module)
        check(group_mean(module, "pullback_fisher_m2"), y, .05)
        check(group_mean(module, "heldout_emp_fisher_m2"), z, .05)
    split = table(data, "real_gardner_3way_split")
    assert sum(int(r["n_pairs"]) for r in split) == pilot["gardner_n_step_pairs"] == 11536
    for q, expected in [(1, 10.35), (5, 8.96)]:
        check(float(one(split, quintile=q)["cross_inc_cov_cm2"]), expected, .005)
    check(pilot["steinmetz_n_trials_pooled"], 233)
    check(pilot["steinmetz_gamma_alpha_raw"], 5.860827)
    check(pilot["steinmetz_gamma_alpha"], 6.20728)
    visp = table(data, "real_steinmetz_visp_contrast")
    for contrast, broad, narrow in [(0., 2.02, 3.32), (1., 3.67, 8.10)]:
        row = one(visp, contrast=contrast)
        check(float(row["E_rate_Hz"]), broad, .005)
        check(float(row["PV_rate_Hz"]), narrow, .005)
    trials = sum(int(r["n_trials"]) for r in table(data, "real_alleman_macaque_swaps"))
    assert trials == pilot["alleman_n_trials"] == 1461
    check(pilot["alleman_whitened_beta1"], .215742)
    print("Pilots verified for three modules, 233 pooled VISp trials and 1,461 swap trials.")


def check_heldout_2b(swap, curves):
    """Recompute the held-out decisions and exact binomial tails from archived cohorts."""
    sessions = swap["real_per_session"]
    assert [r["n_trials"] for r in sessions] == [324, 381, 400, 427, 439]
    assert [r["n_valid_trials"] for r in sessions] == [242, 280, 303, 327, 315]
    assert [r["exact_tie_indices"] for r in sessions] == [[48], [18], [202], [96], [281, 417]]
    assert sum(r["n_valid_excluding_exact_ties"] for r in sessions) == 1461
    loso = swap["real_loso"]
    assert sorted(r["dropped_session"] for r in loso) == list(range(5))
    for r in loso:
        assert r["n_heldout"] == sessions[r["dropped_session"]]["n_valid_trials"]
        assert r["n_train"] + r["n_heldout"] == 1467
    for name in ("sel", "joint"):
        key = f"delta_ll_{name}_angle_mix"
        for r in loso:
            check(r["heldout_" + key], r["heldout_ll"][name] - r["heldout_ll"]["null"])
        check(swap["real_pooled"]["loso_" + key], sum(r["heldout_" + key] for r in loso))

    methods = swap["methods"]
    calibration = swap["swap_calibration"]
    check(calibration["target_rate"], swap["frozen_calibration_params"]["emp_base_swap_rate"])
    seeds = {calibration["seed"]}
    cohorts = swap["synthetic_cohorts"]
    models = ("cayley_T1", "sinkhorn_T1", "sinkhorn_T05", "cue_selection_error")
    for model in models:
        cal = calibration["models"][model]
        check(cal["realized_swap_rate"], cal["n_swaps"] / cal["n_trials"])
        check(cal["realized_swap_rate"], calibration["target_rate"], .005)
        check(cal["separated_swap_rate"], cal["n_separated_swaps"] / cal["n_separated_trials"])
        check(cal["separated_swap_rate"], calibration["target_rate"], .005)
        for split, count in (("development", methods["n_dev_cohorts"]), ("test", methods["n_test_cohorts"])):
            group = rows(cohorts[split], model=model)
            assert sorted(r["pair_id"] for r in group) == list(range(count))
            for r in group:
                assert r["cohort_seed"] not in seeds and r["n_trials"] == 1971
                seeds.add(r["cohort_seed"])
                check(r["realized_swap_rate"], r["n_swaps"] / r["n_trials"])
            check(swap["realized_swap_rates"][split][model], group_mean(group, "realized_swap_rate"))
            check(swap["retained_swap_rates"][split][model],
                  sum(r["n_retained_swaps"] for r in group) / sum(r["n_retained_trials"] for r in group))
        test_group = rows(cohorts["test"], model=model)
        curve_seeds = {int(r["cohort_seed"]) for r in rows(curves, model=model)}
        assert curve_seeds == {r["cohort_seed"] for r in test_group}
        prefix = "cue_error" if model == "cue_selection_error" else model
        check(swap["synthetic_real_sized_summary"][prefix + "_slope_mean_sd"][0],
              group_mean(test_group, "decoded_slope_soft"))

    dev = [r for r in cohorts["development"] if r["model"] in models[:2]]
    test = [r for r in cohorts["test"] if r["model"] in models[:2]]
    fields = {"slope": "decoded_slope_soft", "pre_ev": "decoded_pre_ev_slope",
              "pre_ev_supervised": "decoded_pre_ev_supervised_slope", "dLL": "delta_ll_angle_mix"}
    assert methods["classification_fields"] == fields
    for name, key in fields.items():
        result = swap["blind_classification"][name]
        means = [group_mean(rows(dev, model=model), key) for model in models[:2]]
        midpoint = mean(means)
        direction = 1 if means[0] >= means[1] else -1
        check(result["threshold"], midpoint, 1e-12)
        assert result["direction"] == direction
        correct = sum((direction * (r[key] - midpoint) > 0) == (r["model"] == models[0]) for r in test)
        n = len(test)
        assert (correct, n) == (result["correct"], result["total"])
        check(result["accuracy"], correct / n)
        check(swap["synthetic_real_sized_summary"]["blind_acc_cayley_vs_sinkhorn_T1_" + name], correct / n)
        lo, hi = result["ci95_exact"]
        assert 0 <= lo <= correct / n <= hi <= 1
        if correct:
            check(sum(math.comb(n, i) * lo**i * (1-lo)**(n-i) for i in range(correct, n+1)), .025)
        if correct < n:
            check(sum(math.comb(n, i) * hi**i * (1-hi)**(n-i) for i in range(correct+1)), .025)
        print(f"2B held-out {name} {correct}/{n}, exact 95% CI [{lo:.3f}, {hi:.3f}]")


def experiment_2(data):
    torus = table(data / "exp2a", "exp2a_all_rats_summary")
    assert len(torus) == 9 and sum(int(r["n_cells"]) for r in torus) == 1330
    targets = {"rat_q": (3.16, 2.64), "rat_r_day1": (2.10, 7.55, 6.97),
               "rat_r_day2": (1.98, 3.01, 2.05), "rat_s": (.96,)}
    ratios = []
    for recording, values in targets.items():
        for i, target in enumerate(values, 1):
            r = one(torus, recording=recording, module=f"spikes_mod{i}")
            check(float(r["excess_raw_cm2_120ms"]),
                  float(r["obs_raw_cm2_120ms"]) - float(r["rep_raw_cm2_120ms"]))
            ratios.append(float(r["mse_inv_u"]) / float(r["mse_const"]))
            check(ratios[-1], target, .005)
    assert sum(v > 1 for v in ratios) == 8
    mse = float(one(torus, recording="rat_r_day2", module="spikes_mod3")["mse_inv_u"])
    check(mse, 16.023, .0005)
    for key, low, high in (("inj_inv_u_q1q5", 1.55, 3.40), ("inj_const_q1q5", .07, 1.01),
                           ("gain_reliability", .34, .69)):
        vals = [float(r[key]) for r in torus]
        check(min(vals), low, .005)
        check(max(vals), high, .005)
    print(f"2A constant MSE wins 8/9, R2.3 inverse-gain MSE {mse:.6f}")

    swap = archive(data / "exp2b", "exp2b_alleman_calibration_results")
    sessions = swap["real_per_session"]
    assert len(sessions) == 5
    check(sum(s["n_units"] for s in sessions), 774)
    check(sum(s["n_valid_trials"] for s in sessions), 1467)
    for key, expected in [("slope_sel_soft", .211172), ("slope_joint_soft", .045452),
                          ("delta_ll_sel_angle_mix", 43.606801), ("delta_ll_joint_angle_mix", 2.449733)]:
        check(swap["real_pooled"][key], expected)
    rec = table(data / "exp2b", "exp2b_synthetic_recovery_curves")
    if "methods" in swap:
        check_heldout_2b(swap, rec)
        return

    # Preserve the original snapshot checks when auditing a v4 release.
    synthetic = swap["synthetic_real_sized_summary"]
    for suffix, expected in [("slope", 20/48), ("pre_ev", 38/48)]:
        check(synthetic["blind_acc_cayley_vs_sinkhorn_T1_" + suffix], expected)
    for model, value in [("cayley_T1", .134), ("sinkhorn_T1", .146), ("sinkhorn_T05", .136),
                         ("cue_selection_error", .207)]:
        assert len({r["cohort_seed"] for r in rows(rec, model=model)}) == 24
        name = "cue_error" if model == "cue_selection_error" else model
        check(synthetic[name + "_slope_mean_sd"][0], value, .0005)
    print("2B verified 774 units, 1,467 trials and 24 synthetic cohorts per mechanism.")


LAGS = (10, 20, 40, 60, 80, 100, 120, 160, 200, 240)
GAINS = (.55, .75, 1., 1.25, 1.55)
MODELS = {"time_clock_1/u": ("clock_prediction", lambda u: (.045*u, .025, 0)),
          "precision_1/u": ("precision_prediction", lambda u: (.045, .025/u, 0)),
          "underdamped_sweep_+u": ("sweep_prediction", lambda u: (.20, .025*u, 10*math.pi))}


def increment(h, w, tau, v, omega=0.):
    """Compare the second primitive to triangular-window quadrature in seconds."""
    a = 1/tau - 1j*omega
    b = 1 - 1j/(tau*omega) if omega else 1

    def F(t):
        z = a*abs(t)
        return v*(b*(cmath.exp(-z)-1+z)/a**2).real

    def box(t):
        return (F(t+w)+F(t-w)-2*F(t))/w**2

    def C(t):
        return v*(b*cmath.exp(-a*abs(t))).real

    if not omega:
        x = w/tau
        check(box(0)/v, 2*(x + math.expm1(-x))/x**2, 1e-12)
    # The cusps at 0 and -h fall on even grid points for both window sizes.
    m = 200
    numeric = 2 * math.fsum((4 if k % 2 else 2) * (1-abs(k)/m) *
                            (C(k*w/m)-C(h+k*w/m)) for k in range(-m+1, m)) / (3*m)
    result = 2*(box(0)-box(h))
    check(result, numeric, 1e-10)
    return result


def template_errors(samples, readout):
    """Fit one nonnegative scale on five lags. Score only the other five."""
    fit_lags = {10, 40, 80, 120, 200}
    train = [r for r in samples if int(r["lag_ms"]) in fit_lags]
    test = [r for r in samples if int(r["lag_ms"]) not in fit_lags]
    assert len(train) == len(test) == 25
    errors = {}
    for name, (col, _) in MODELS.items():
        scale = max(0, sum(float(r[col])*float(r[readout]) for r in train)
                    / sum(float(r[col])**2 for r in train))
        errors[name] = math.sqrt(sum((float(r[readout])-scale*float(r[col]))**2 for r in test)
                                 / sum(float(r[readout])**2 for r in test))
    return errors


def synthetic_checks(folder, report):
    sim = rows(table(folder, "exp5_synthetic_triad"), control="latent_spikes")
    assert tuple(report["lags_ms"]) == LAGS
    grid = {(str(q), str(h)) for q in range(1, 6) for h in LAGS}
    theory = {(name, w, q, h): increment(h/1000, w/1000, *params(u))
              for name, (_, params) in MODELS.items() for w in (20, 40)
              for q, u in enumerate(GAINS, 1) for h in LAGS}
    assert len(theory) == report["verification"]["quadrature_cases"] == 300
    assert 0 <= report["verification"]["max_abs_error"] < 1e-11
    assert len(sim) == 4 * len(theory)
    summaries = report["summary"]["synthetic_checks"]
    for mechanism, (col, _) in MODELS.items():
        for rate in (28., 2.8):
            for w in (20, 40):
                arm = rows(sim, mechanism=mechanism, nominal_hz=rate, W_ms=w)
                for group in ("known_u", "A_quintile"):
                    samples = rows(arm, gain_group=group)
                    assert len(samples) == len(grid) and {(r["q"], r["lag_ms"]) for r in samples} == grid
                    for r in samples:
                        check(float(r["exact"]), float(r[col]), 1e-12)
                        if group == "known_u":
                            q, h = int(r["q"]), int(r["lag_ms"])
                            check(float(r["true_u"]), GAINS[q-1])
                            check(float(r["exact"]), theory[mechanism, w, q, h], 1e-12)
            samples = rows(sim, mechanism=mechanism, nominal_hz=rate, W_ms=20, gain_group="A_quintile")
            summary, = [s for s in summaries if s["mechanism"] == mechanism and s["nominal_hz"] == rate
                        and s["W_ms"] == 20 and s["gain_group"] == "A_quintile"]
            early, late = (one(samples, q=5, lag_ms=h) for h in (120, 240))
            for readout, label, dip in [("decoded", "population vector", .6474),
                                        ("likelihood_rad2", "Poisson likelihood", .6828)]:
                errors = template_errors(samples, readout)
                recorded = summary["matched_template_scores"][readout]
                for model, error in errors.items():
                    check(error, recorded["held_lag_errors"][model], 1e-10)
                winner = min(errors, key=errors.get)
                assert winner == recorded["winner"]
                if rate == 28.:
                    assert winner == mechanism
                ratio = float(late[readout]) / float(early[readout])
                if readout == "decoded":
                    check(ratio, summary["late_q5_over_120"], 1e-10)
                if rate == 2.8 and mechanism == "precision_1/u":
                    assert float(late["exact"]) > float(early["exact"]) > 0
                    assert winner == "time_clock_1/u"
                    assert abs(ratio - dip) < .00005, f"{label} ratio {ratio}, expected {dip}"
                    print(f"5 low-yield precision, {label} Q5 240/120 ms = {ratio:.4f}")
                if rate == 2.8 and mechanism == "time_clock_1/u":
                    assert winner == ("time_clock_1/u" if readout == "decoded" else "underdamped_sweep_+u")
    print(f"5 verified {len(theory)} finite-window cases and 12 held-out template fits.")


def recording_checks(folder, report):
    mec = table(folder, "exp5_gardner_mec_lag_curves")
    summaries = report["summary"]["gardner_equal_rat"]
    for ep, state, col, peak, ratio in [("open_field_1", "all", "excess_cm2", 60, .767),
                                        ("sleep_box_1", "tracked_zero", "observed_cm2", 100, 1.065)]:
        subset = rows(mec, epoch=ep, state=state, W_ms=40)
        for q in (0, 1, 5):
            curve = {}
            for h in LAGS:
                by_rat = defaultdict(list)
                for r in rows(subset, q=q, lag_ms=h):
                    by_rat[r["recording"].split("_")[1]].append(float(r[col]))
                assert by_rat.keys() == {"q", "r", "s"}
                curve[h] = mean(map(mean, by_rat.values()))
                saved, = [s for s in summaries if s["epoch"] == ep and s["state"] == state
                          and s["q"] == q and s["lag_ms"] == h]
                check(curve[h], saved["mean"])
            if q == 0:
                assert max(curve, key=curve.get) == peak
                check(curve[240]/curve[120], ratio, .0005)
                print(f"5 {ep} peak {peak} ms, 240/120 ms = {curve[240]/curve[120]:.4f}")
    field = rows(mec, epoch="open_field_1", state="all", lag_ms=40)
    effects = defaultdict(list)
    for low in rows(field, q=1):
        high = one(field, q=5, recording=low["recording"], module=low["module"])
        animal = low["recording"].split("_")[1]
        effects[animal].append(float(high["excess_cm2"])-float(low["excess_cm2"]))
    assert len(rows(field, q=1)) == len(rows(field, q=5)) == 9
    assert all(v > 0 for ag in effects.values() for v in ag)
    check(mean(map(mean, effects.values())), 12.04424, 1e-5)

    vis = rows(table(folder, "exp5_allen_visp_lag_curves"), control="observed",
               state="stationary_mean_abs", orientation_fold_cells=8, lag_ms=40)
    for contrast, positives in [(.1, 1), (.8, 3)]:
        t = rows(vis, contrast=contrast)
        assert len(rows(t, q=1)) == len(rows(t, q=5)) == 5
        diffs = [float(one(t, q=5, session=r["session"])["axial_rad2"])-float(r["axial_rad2"])
                 for r in rows(t, q=1)]
        assert sum(d > 0 for d in diffs) == positives and min(diffs) < 0 < max(diffs)


def loo(samples, power):
    """Leave out each contrast in turn and predict from the fitted intercept and slope."""
    err = []
    for r in samples:
        train = [s for s in samples if s is not r]
        x = [float(s["contrast"])**power for s in train]
        y = [float(s["value"]) for s in train]
        mx, my = mean(x), mean(y)
        slope = sum((u-mx)*(v-my) for u, v in zip(x, y))/sum((u-mx)**2 for u in x)
        err.append((float(r["value"])-my-slope*(float(r["contrast"])**power-mx))**2)
    return math.sqrt(mean(err))


def experiment_6(data):
    ood = rows(table(data / "exp6a", "exp6a_ood_roc_summary"), control="joint", stimulus="all_ood")
    for model, expected in [("linear", [5.55, 73.41, 75.06]), ("linear_recurrent_only", [5.27, 74.21, 75.38]),
                            ("quadratic", [6.79, 32.33, 75.27]), ("ssn", [1.48, 69.40, 75.16])]:
        for k, value in zip(("epv", "harmonic_epv", "one_minus_R1"), expected):
            r = one(ood, model=model, detector=k)
            check(float(r["val_fpr"]), .05)
            check(100*float(r["tpr"]), value, .00501)
            assert int(r["n_valid"]) == 3200 and int(r["n_ood"]) == 12800
            assert .04 < float(r["test_fpr"]) < .065
    for i in range(128):
        theta = 2*math.pi*i/128
        check((math.cos(theta)+math.sin(theta))/math.sqrt(2), math.cos(theta-math.pi/4))

    curves = [r for r in rows(table(data / "exp6b", "exp6b_contrast_curves"), state="all")
              if r["session"].isdigit()]
    for pop, expected in [("broad_E", 373), ("tag_PV", 32), ("tag_SOM", 11), ("tag_VIP", 3)]:
        assert sum(int(r["n_units"]) for r in rows(curves, population=pop, contrast=1.0)) == expected
    pv = {r["session"] for r in rows(curves, population="tag_PV") if int(r["n_units"])}
    assert pv == {"829720705", "840012044"}
    for sid, line, square in [(829720705, .78, 1.44), (840012044, 1.27, 2.54)]:
        subset = rows(curves, session=sid, population="tag_PV")
        assert len({r["contrast"] for r in subset}) == len(subset) == 9
        check(loo(subset, 1), line, .005)
        check(loo(subset, 2), square, .005)

    b = rows(table(data / "exp6b", "exp6b_ood_summary"), reference="grating")
    for target, values in [("dots", [.528, .855, .905, .926]), ("coherent", [.450, .842, .897, .892]),
                           ("shuffled", [.411, .814, .883, .894])]:
        for index, score in enumerate(["low_broad_E/tag_PV", "mean_template_residual", "residual", "residual"]):
            t = rows(b, target=target, score=score, subset="all")
            if index == 3:
                subset = [r for r in t if r["session"].isdigit()]
                macro = one(t, session="session_macro")
                assert len(subset) == 5
            else:
                subset = [r for r in t if r["session"] in pv]
                macro = one(t, session="tagged_PV_sessions_macro")
                assert len(subset) == 2
                if target == "dots":
                    assert sum(int(r["n_reference"]) for r in subset) == 718
                    assert sum(int(r["n_target"]) for r in subset) == 840
            check(group_mean(subset, "auroc"), float(macro["auroc"]), 1e-12)
            check(group_mean(subset, "auroc"), values[index], .0005)

    # Each session has equal weight, regardless of its number of matched pairs.
    for subset, field, value, pairs in [("exact_spikes", "auroc", .959, 779),
                                        ("exact_contrast=1+spikes", "auroc", .986, 187),
                                        ("grating_c=0.08", "fpr", .133, None),
                                        ("grating_c=1", "fpr", .013, None)]:
        t = rows(b, target="dots", score="residual", subset=subset)
        samples = [r for r in t if r["session"].isdigit()]
        macro = one(t, session="session_macro")
        assert len({r["session"] for r in samples}) == len(samples) == 5
        found = group_mean(samples, field)
        check(found, float(macro[field]), 1e-12)
        assert abs(found - value) < .0005, f"{subset} {field} {found}, expected {value}"
        if pairs is not None:
            for r in samples:
                assert int(r["n_reference"]) == int(r["n_target"]) > 0
                check(float(r["reference_mean_spikes"]), float(r["target_mean_spikes"]))
            for col in ("n_reference", "n_target"):
                assert sum(int(r[col]) for r in samples) == int(macro[col]) == pairs
            print(f"6B {subset} AUROC {found:.3f} over {pairs} pairs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path(__file__).resolve().parents[2])
    data = parser.parse_args().repo / "data"
    pilot_checks(data)
    experiments = data / "biohpc"
    experiment_2(experiments)
    report = archive(experiments / "exp5", "exp5_lag_triad_results")
    synthetic_checks(experiments / "exp5", report)
    recording_checks(experiments / "exp5", report)
    experiment_6(experiments)
