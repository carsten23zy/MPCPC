"""Unit tests for analysis/core.py (Component 1 time-series analysis) on synthetic data."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.core import (  # noqa: E402
    allan_deviation, ar_filter, ar_fit, busy_mask, ccf, ccf_summary, detrend_linear, freq_at_fraction,
    longest_run, near_events, ols, pool_quality, shapley_r2, share_above, shift_savings, stl, to_grid, welch_psd,
    white_floor,
)


class TestSessions(unittest.TestCase):
    def test_marks_times_near_job_messages(self):
        t0 = pd.Timestamp("2026-12-08 09:00:00", tz="UTC")
        idx = pd.date_range(t0, periods=3600, freq="1s")
        ev = pd.DatetimeIndex([t0 + pd.Timedelta(seconds=s) for s in range(1000, 1600, 5)])
        m = near_events(idx, ev, within_s=120)
        self.assertEqual(int(m.sum()), (1595 + 120) - (1000 - 120) + 1)
        self.assertFalse(m[0] or m[-1])
        self.assertFalse(near_events(idx, pd.DatetimeIndex([], tz="UTC")).any())


class TestGrid(unittest.TestCase):
    def test_snaps_and_fills_short_gaps_only(self):
        t0 = pd.Timestamp("2026-12-08 09:00:00", tz="UTC")
        secs = [0, 1, 2, 3, 5, 6, 20, 21]                      # one 1 s gap, one 13 s gap
        jitter = [-0.001, 0.001, 0.0, -0.001, 0.001, 0.0, 0.0, 0.001]
        t = [t0 + pd.Timedelta(seconds=s + j) for s, j in zip(secs, jitter)]
        df = pd.DataFrame({"time": t, "x": np.arange(len(t), dtype=float)})
        g = to_grid(df, ["x"], 1.0, max_gap_s=5)
        self.assertEqual(len(g), 22)
        self.assertEqual(g.index[0], t0)
        self.assertAlmostEqual(g["x"].iloc[4], 3.5)            # filled
        self.assertTrue(g["x"].iloc[10:20].isna().all())       # long gap left open

    def test_longest_run(self):
        self.assertEqual(longest_run(np.array([1, 1, 0, 1, 1, 1, 0], bool)), (3, 6))
        self.assertEqual(longest_run(np.zeros(3, bool)), (0, 0))

    def test_detrend(self):
        x = 2.0 + 0.5 * np.arange(100)
        self.assertLess(np.abs(detrend_linear(x)).max(), 1e-9)


class TestAllan(unittest.TestCase):
    def test_white_noise_falls_as_sqrt_tau(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.1, 20000)
        taus, adev, _ = allan_deviation(x, 1.0, [1, 4, 16, 64])
        self.assertAlmostEqual(adev[0], 0.1, delta=0.005)       # sigma at tau = dt equals the SD
        np.testing.assert_allclose(adev, 0.1 / np.sqrt(taus), rtol=0.15)

    def test_drift_makes_it_rise(self):
        x = 0.001 * np.arange(5000.0)
        _, adev, _ = allan_deviation(x, 1.0, [1, 10, 100])
        self.assertTrue(np.all(np.diff(adev) > 0))
        self.assertAlmostEqual(adev[1], 0.001 * 10 / np.sqrt(2), places=6)


class TestSpectra(unittest.TestCase):
    def test_f99_of_a_slow_sine_plus_floor(self):
        rng = np.random.default_rng(1)
        t = np.arange(8192.0)
        x = np.sin(2 * np.pi * 0.01 * t) + rng.normal(0, 0.05, len(t))
        f, p = welch_psd(x, 1.0, 1024)
        fl = white_floor(f, p, 0.25)
        f99 = freq_at_fraction(f, p, 0.99, fl)
        self.assertLess(f99, 0.02)
        self.assertLess(share_above(f, p, 0.1, fl), 0.01)
        self.assertGreater(share_above(f, p, 0.1), share_above(f, p, 0.1, fl))
        self.assertAlmostEqual(np.sqrt(fl * 0.5), 0.05, delta=0.01)   # floor -> noise SD

    def test_dc_is_excluded(self):
        f = np.array([0.0, 0.1, 0.2, 0.3])
        p = np.array([100.0, 1.0, 0.0, 0.0])
        self.assertEqual(freq_at_fraction(f, p, 0.99), 0.1)


class TestXcorr(unittest.TestCase):
    def test_ar_fit_recovers_coefficient(self):
        rng = np.random.default_rng(2)
        e = rng.normal(size=20000)
        x = np.zeros_like(e)
        for i in range(1, len(x)):
            x[i] = 0.8 * x[i - 1] + e[i]
        a = ar_fit(x, 5)
        self.assertAlmostEqual(a[0], 0.8, delta=0.03)
        w = ar_filter(x, a)
        self.assertTrue(np.isnan(w[: len(a)]).all())
        r = np.corrcoef(w[len(a) + 1:], w[len(a):-1])[0, 1]
        self.assertLess(abs(r), 0.03)                           # whitened

    def test_ccf_sign_convention_and_lag(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=5000)
        y = np.r_[np.zeros(7), x[:-7]]                          # y lags x by 7 samples
        lags, r, n = ccf(x, y, 20)
        self.assertEqual(lags[np.argmax(r)], 7)
        self.assertAlmostEqual(r.max(), 1.0, delta=0.01)
        self.assertEqual(n, 5000)

    def test_first_order_path_with_delay(self):
        """White input through dead time 10 and a first-order lag tau = 20 samples."""
        rng = np.random.default_rng(4)
        x = rng.normal(size=200000)
        a = np.exp(-1 / 20)
        y = np.zeros_like(x)
        for i in range(11, len(x)):
            y[i] = a * y[i - 1] + (1 - a) * x[i - 10]
        y += rng.normal(0, 0.02, len(y))
        lags, r, n = ccf(x, y, 200)
        s = ccf_summary(lags, r, n)
        self.assertTrue(s.significant)
        self.assertEqual(s.delay_s, 10)
        self.assertEqual(s.peak_lag_s, 10)
        self.assertAlmostEqual(s.tau_s, 20, delta=3)
        self.assertGreater(s.band_sim, s.band)

    def test_noise_is_not_significant(self):
        rng = np.random.default_rng(5)
        lags, r, n = ccf(rng.normal(size=3000), rng.normal(size=3000), 300)
        self.assertFalse(ccf_summary(lags, r, n).significant)

    def test_constant_input(self):
        lags, r, n = ccf(np.ones(100), np.arange(100.0), 5)
        self.assertTrue(np.isnan(r).all())
        self.assertFalse(ccf_summary(lags, r, n).significant)


class TestStl(unittest.TestCase):
    def test_recovers_daily_cycle_and_trend(self):
        n, period = 24 * 14, 24
        t = np.arange(n)
        seas = 2.0 * np.sin(2 * np.pi * t / period)
        trend = 10 + 0.02 * t
        rng = np.random.default_rng(6)
        y = trend + seas + rng.normal(0, 0.1, n)
        y[50] += 8                                              # an outlier the robust loop ignores
        res = stl(y, period)
        np.testing.assert_allclose(res.observed, res.trend + res.seasonal + res.resid)
        core = slice(period, n - period)
        self.assertLess(np.abs(res.seasonal[core] - seas[core]).max(), 0.4)
        self.assertLess(np.abs(res.trend[core] - trend[core]).max(), 0.4)
        self.assertGreater(res.resid[50], 7.5)                 # the outlier stays in the residual
        fs, ft = res.strength()
        self.assertGreater(fs, 0.9)

    def test_needs_two_periods(self):
        with self.assertRaises(ValueError):
            stl(np.zeros(30), 24)
        with self.assertRaises(ValueError):
            stl(np.r_[np.zeros(50), np.nan], 24)


class TestRegression(unittest.TestCase):
    def test_ols_and_shapley(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=5000)
        b = 0.5 * a + rng.normal(size=5000)                     # correlated predictors
        y = 1 + 2 * a + 1 * b + rng.normal(size=5000)
        X = np.column_stack([a, b])
        coef, r2 = ols(y, X)
        np.testing.assert_allclose(coef, [1, 2, 1], atol=0.05)
        sh = shapley_r2(y, X)
        self.assertAlmostEqual(sh.sum(), r2, places=10)         # shares add up to R^2
        self.assertGreater(sh[0], sh[1])

    def test_ols_drops_nan_rows(self):
        y = np.array([1.0, 2, 3, np.nan, 5])
        x = np.array([1.0, 2, 3, 4, np.nan])
        coef, r2 = ols(y, x)
        np.testing.assert_allclose(coef, [0, 1], atol=1e-9)
        self.assertAlmostEqual(r2, 1.0)


class TestCarbon(unittest.TestCase):
    def test_shift_into_cleanest_hours(self):
        ci = np.array([100.0, 300, 200, 400])
        e = np.array([0.0, 1, 0, 1])                            # 2 kWh at 300 and 400
        s = shift_savings(e, ci, cap_kwh=1.0)
        self.assertAlmostEqual(s["actual_g"], 700)
        self.assertAlmostEqual(s["shifted_g"], 300)            # 1 kWh at 100 + 1 kWh at 200
        self.assertAlmostEqual(s["saved_g"], 400)
        np.testing.assert_allclose(s["shifted_kwh"], [1, 0, 1, 0])

    def test_cap_spreads_energy(self):
        s = shift_savings(np.array([0.0, 3.0]), np.array([100.0, 200]), cap_kwh=2.0)
        self.assertAlmostEqual(s["shifted_g"], 2 * 100 + 1 * 200)

    def test_busy_mask(self):
        p = np.r_[np.full(90, 60.0), np.full(10, 300.0)]
        busy, idle = busy_mask(p, 0.1, 30)
        self.assertEqual(idle, 60.0)
        self.assertEqual(busy.sum(), 10)
        busy, idle = busy_mask(np.r_[np.zeros(200), p], 0.1, 30)   # machine off: not idle
        self.assertEqual(idle, 60.0)
        self.assertEqual(busy.sum(), 10)


class TestQuality(unittest.TestCase):
    def test_pool_weights_by_expected(self):
        tab = pd.DataFrame({"source": ["a", "a", "b", "ev"], "messages": [90, 50, 10, 3], "expected": [100, 50, 10, 0],
                            "complete_blocks_pct": [80.0, 100.0, np.nan, np.nan], "seq_missing": [10, 0, 0, 0],
                            "seq_duplicates": [1, 2, 0, 0], "time_gaps": [3, 0, 0, 0],
                            "longest_gap_s": [30.0, 2.0, 900.0, 0.0]})
        p = pool_quality(tab)
        self.assertEqual(list(p.index), ["a", "b"])            # event topics left out
        self.assertAlmostEqual(p.loc["a", "received_pct"], 140 / 150 * 100)
        self.assertAlmostEqual(p.loc["a", "complete_blocks_pct"], (80 * 100 + 100 * 50) / 150)
        self.assertEqual(p.loc["a", "lost"], 10)
        self.assertEqual(p.loc["a", "dup"], 3)
        self.assertTrue(np.isnan(p.loc["b", "complete_blocks_pct"]))


if __name__ == "__main__":
    unittest.main()
