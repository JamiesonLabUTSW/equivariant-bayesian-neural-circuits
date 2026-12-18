#!/usr/bin/env python3
"""Phase replay, signed motion and staged Gardner archive tests with synthetic data."""
import io
import unittest
import zipfile

import exp9_mec_theta_vs_momentum as mec
import numpy as np


def decoded_motion(z, rng):
    """Independent decoder errors, including many crossings of the torus seam."""
    pb, pc = [(z + rng.normal(0, .012, z.shape)) % (2*np.pi) for _ in range(2)]
    s = np.arange(0, len(z) - mec.SPAN + 1, 4)
    index = {h: s + h//10 for h in (0, *mec.LAGS)}
    stats = mec.trajectory_stats(pb, pc, np.zeros_like(pb), index, np.eye(2)*2*np.pi/100,
                                 {"all": np.ones(len(s), bool)})
    return {h: stats["all", h] for h in mec.LAGS}


def spike_replay(phase_locked):
    """Position-fixed synthetic torus. Only one arm couples tuning shifts to A phase."""
    rng = np.random.default_rng(551)
    n, cells = 8000, 60
    phase = 2*np.pi*8*np.arange(n)/100
    pref = 2*np.pi*np.arange(cells)/cells

    def tuning(x, y):
        return 65 * (1 + .45*np.cos(x[..., None]-pref) + .45*np.cos(y[..., None]-7*pref))

    grid = (np.arange(24)+.5)*2*np.pi/24
    maps = np.moveaxis(tuning(*np.meshgrid(grid, grid, indexing="ij")), -1, 0)

    def frames():
        if phase_locked:
            z = np.array([np.cos(phase), np.sin(phase)])
        else:
            z = mec.lag.latent_trials(rng, 2, n*10, .20, .5, 2*np.pi*5)[:, ::10]
        gain = 1 + .6*np.cos(phase) if phase_locked else np.ones(n)
        counts = rng.poisson(.01 * gain[:, None] * tuning(*z)).astype(np.int16)
        return mec.Frames(np.zeros((n, 2)), np.zeros(n), counts, [slice(0, n)])

    train, held = frames(), frames()
    identity = dict(recording="rat_q", rat="q", module="spikes_mod1", epoch=mec.FIELD)
    ctr = train.counts.reshape(-1, 4, cells).sum(1)
    rows, _, meta = mec.analyze_epoch(identity, held, train, maps, np.eye(2),
                                     train.xy[::4], train.speed[::4], ctr, 173, 2)
    return {r["lag_ms"]: r for r in rows if r["state"] == "all"}, meta


def archive_fixture(with_sleep=True):
    """In-memory NPZ member and sessions.txt with a tracking gap and short still bouts."""
    rng = np.random.default_rng(91)
    t = np.arange(7200) / 100 + .005
    xy = .6 + .5*np.column_stack((np.sin(t*1.1), np.cos(t*1.7)))
    xy[6000:] = .5
    xy[6061:6127] = .3
    xy[6507] = .1
    rates = 12 + 8*np.sin(2*np.pi*8*t)
    sp = {i: np.repeat(t, rng.poisson(rates/100)) for i in range(15)}
    npz = io.BytesIO()
    np.savez(npz, x=xy[:, 0], y=xy[:, 1], t=t, spikes_mod1=sp)
    sessions = "#1, open_field_1, start=0, end=60, valid_times=[0,35;36,60]\n"
    if with_sleep:
        sessions += "#2, sleep_box_1, start=60, end=72\n"
    recording, member, txt = mec.gardner.RECORDINGS[0]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(member, npz.getvalue())
        zf.writestr(txt, sessions)
    return archive, recording, member, txt, "spikes_mod1", 15052


class Diagnostics(unittest.TestCase):
    def test_theta_vs_underdamped_vs_diffusion(self):
        rng = np.random.default_rng(594)
        n = 30000
        phase = 2*np.pi*8*np.arange(n)/100
        theta = .28*np.column_stack((np.cos(phase), np.sin(phase)))
        # Stationary damped harmonic SDE with a velocity state, sampled every 10 ms.
        momentum = mec.lag.latent_trials(rng, 2, 10*n, .2, .04, 2*np.pi*5)[:, ::10].T
        diffusion = rng.normal(0, .04, (n, 2)).cumsum(0)
        signatures = {}
        for label, z in (("8 Hz theta", theta), ("momentum", momentum), ("diffusion", diffusion)):
            data = decoded_motion(z, rng)
            peak = max(data, key=lambda h: data[h]["cm2"])
            corr = np.array([data[h]["signed_corr"] for h in mec.DELTAS])
            signatures[label] = peak, corr
            print(f"{label}   peak {peak} ms   adjacent correlations {corr.round(3)}", flush=True)
        h, r = signatures["8 Hz theta"]
        self.assertEqual(h, 60)
        self.assertLess(r[2], -.9)
        self.assertGreater(r[4], .2)
        h, r = signatures["momentum"]
        self.assertEqual(h, 100)
        self.assertGreater(r[0], .5)
        self.assertGreater(r[1], .05)
        self.assertLess(r[4], -.5)
        h, r = signatures["diffusion"]
        self.assertEqual(h, 240)
        self.assertLess(np.max(abs(r)), .07)

    def test_population_spectrum_and_phase(self):
        t = np.arange(4000)/100
        truth = 2*np.pi*8*t
        rate = 200 + 80*np.cos(truth)
        blocks = [slice(0, 2000), slice(2000, len(t))]
        phase, power = mec.theta_trace(rate, blocks)
        summary = mec.spectral_summary(mec.spectrum(rate, blocks))
        self.assertEqual(summary["peak_hz"], 8)
        self.assertEqual(summary["half_period_ms"], 62.5)
        self.assertGreater(np.cos(phase-truth).mean(), .99)
        self.assertAlmostEqual(power.mean(), 80**2/2, delta=100)
        self.assertEqual(set(mec.phase_bin(phase)), set(range(8)))
        rate[:2000] *= 10
        after, _ = mec.theta_trace(rate, blocks)
        np.testing.assert_array_equal(after[2000:], phase[2000:])

    def test_theta_replay_selectivity(self):
        theta, spectrum = spike_replay(True)
        momentum, null = spike_replay(False)
        for key in ("total", "subset_a"):
            self.assertAlmostEqual(spectrum[key]["peak_hz"], 8, delta=.2)
            self.assertGreater(spectrum[key]["band_to_flanks"], 5)
            self.assertLess(null[key]["band_to_flanks"], 2)
        self.assertEqual(max(theta, key=lambda h: theta[h]["excess_cm2"]), 60)
        self.assertEqual(max(momentum, key=lambda h: momentum[h]["excess_cm2"]), 100)
        for label, data, h in (("theta", theta, 60), ("momentum", momentum, 100)):
            summary = mec.curve_summaries(list(data.values()))[0]
            retained = data[h]["theta_excess_cm2"] / data[h]["excess_cm2"]
            print(f"{label}   excess retained after phase replay at {h} ms {retained:.1%}", flush=True)
            if label == "theta":
                self.assertLess(abs(retained), .4)
                self.assertGreater(summary["fraction_removed_60"], .6)
            else:
                self.assertGreater(retained, .8)

    def test_speed_and_no_gap_bridging(self):
        speed = np.repeat([.01, .1, .3], 40)
        data = mec.Frames(np.zeros((120, 2)), speed, np.zeros((120, 9)),
                          [slice(0, 40), slice(40, 120)])
        origins = data.origins()
        self.assertFalse(np.any((origins < 40) & (origins + 28 > 40)))
        states = mec.state_masks(data, origins, [.05, .2], False)
        for name, v in (("low", .01), ("mid", .1), ("high", .3), ("immobile", .01)):
            np.testing.assert_array_equal(origins[states[name]], origins[speed[origins] == v])
        xy = data.xy.copy()
        xy[16:19] = 1  # Identical endpoints alone must not qualify.
        bouts = mec.tracked_zero([np.arange(len(xy))], xy)
        self.assertEqual(bouts[0][0], 20)
        self.assertTrue(all(np.all(np.diff(xy[b], axis=0) == 0) for b in bouts))

    def test_archive_and_exp5_equivalence(self):
        jobs = list(mec.jobs("gardner_grid.zip", 15051, 4))
        self.assertEqual([sum(job[1] == rec for job in jobs) for rec, *_ in mec.gardner.RECORDINGS],
                         [2, 3, 3, 1])
        job = archive_fixture()
        _, baseline, _ = mec.lag.mec(job)
        rows, psd, info = mec.analyze((*job, 4))
        self.assertEqual(len(psd), 2*len(mec.FREQUENCY))
        self.assertEqual(info["epochs"][mec.FIELD]["segments"], 2)
        self.assertGreater(info["epochs"][mec.SLEEP]["segments"], 1)
        index = {(r["epoch"], r["state"], r["lag_ms"]): r for r in rows}
        compared = 0
        for r in baseline:
            if r["q"] or (r["epoch"] == mec.SLEEP and r["state"] != "tracked_zero"):
                continue
            other = index[r["epoch"], r["state"], r["lag_ms"]]
            self.assertEqual(other["pairs_per_split"], r["pairs_per_split"])
            for key in ("observed_cm2", "replay_cm2", "excess_cm2"):
                if r[key] is not None:
                    self.assertAlmostEqual(other[key], r[key], delta=1e-4)
            self.assertEqual("observed_corr_bc" in other, r["lag_ms"] in mec.DELTAS)
            compared += 1
        self.assertEqual(compared, 20)
        _, _, no_sleep = mec.analyze((*archive_fixture(False), 1))
        self.assertFalse(no_sleep["sleep_box_1_available"])
        self.assertNotIn(mec.SLEEP, no_sleep["epochs"])

    def test_equal_rat_before_ratios(self):
        rows = [dict(epoch=mec.FIELD, state="all", rat=r, lag_ms=h, observed_cm2=value)
                for r, value in (("q", 1.), ("r", 10.), ("r", 10.), ("s", 1.))
                for h in mec.LAGS]
        rats, equal = mec.pooled_curves(rows)
        self.assertEqual(len(rats), 3*len(mec.LAGS))
        self.assertEqual(equal[0]["n_rats"], 3)
        self.assertEqual(equal[0]["observed_cm2"], 4.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
