"""Unit tests for commissioning/comm_core.py on synthetic data (pytest or unittest)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from commissioning.comm_core import (  # noqa: E402
    Condition, Step, ambient_rise, condition_summary, drift, energy_j, fallback_check, fit_first_order,
    follow_share, go_no_go, levoit_effect, offsets_noise, peak_check, power_table, run_to_run_noise,
    release_fit, step_fits,
)

T0 = 1_796_720_000.0     # 2026-12-08, Unix s


def frame(t, **cols):
    return pd.DataFrame({"time": pd.to_datetime(np.round(np.asarray(t) * 1e9).astype("int64"), utc=True), **cols})


class OffsetNoiseTests(unittest.TestCase):
    def test_offsets_from_group_median_and_noise(self):
        rng = np.random.default_rng(1)
        n = 1800
        t = T0 + np.arange(n)
        room = 21 + 0.2 * np.arange(n) / n                  # slow common drift: not noise
        true_off = {"t_a": 0.0, "t_b": 0.25, "t_c": -0.4, "t_d": 0.1, "t_e": 0.0}
        sd = {"t_a": 0.05, "t_b": 0.05, "t_c": 0.05, "t_d": 0.15, "t_e": 0.05}
        cols = {k: room + v + rng.normal(0, sd[k], n) for k, v in true_off.items()}
        tab = offsets_noise(frame(t, **cols)).set_index("field")
        med = np.median(list(true_off.values()))
        for k, v in true_off.items():
            self.assertAlmostEqual(tab.loc[k, "offset"], v - med, delta=0.01)
        self.assertAlmostEqual(tab.loc["t_d", "noise_sd"], 0.15, delta=0.02)
        self.assertAlmostEqual(tab.loc["t_a", "noise_sd"], 0.05, delta=0.02)
        self.assertAlmostEqual(drift(frame(t, **cols)), 0.2, delta=0.05)

    def test_resolution(self):
        x = 21 + 0.125 * np.array([0, 1, 1, 2, 1, 0, 0, 3])
        tab = offsets_noise(frame(T0 + np.arange(8), t_a=x, t_b=x))
        self.assertEqual(tab["resolution"].iloc[0], 0.125)


class LagTests(unittest.TestCase):
    def test_first_order_fit(self):
        t = np.arange(0, 300, 1.0)
        y = 21 + (27 - 21) * np.exp(-np.clip(t - 3, 0, None) / 40.0)
        y = y + np.random.default_rng(2).normal(0, 0.03, len(t))
        tau, d, y0, yinf, rmse = fit_first_order(t, y)
        self.assertAlmostEqual(tau, 40.0, delta=2.0)
        self.assertAlmostEqual(d, 3.0, delta=1.0)
        self.assertAlmostEqual(y0, 27.0, delta=0.2)
        self.assertAlmostEqual(yinf, 21.0, delta=0.1)
        self.assertLess(rmse, 0.05)

    def test_step_fits_per_sensor(self):
        t = T0 + np.arange(-30, 300)
        rel = np.clip(t - T0, 0, None)
        fast = np.where(t < T0, 28.0, 21 + 7 * np.exp(-rel / 20))
        slow = np.where(t < T0, 27.0, 21 + 6 * np.exp(-rel / 60))
        flat = np.full(len(t), 21.0)
        fits = {f.field: f for f in step_fits(frame(t, t_fast=fast, t_slow=slow, t_flat=flat), T0)}
        self.assertAlmostEqual(fits["t_fast"].tau_s, 20, delta=1)
        self.assertAlmostEqual(fits["t_slow"].tau_s, 60, delta=2)
        self.assertTrue(fits["t_fast"].ok and fits["t_slow"].ok)
        self.assertFalse(fits["t_flat"].ok)                    # no step: flagged, not trusted


    def test_release_fit_skips_the_fast_start(self):
        t = T0 + np.arange(-10, 420)
        rel = np.clip(t - T0, 0, None)
        # board 7 C above its air: a 3 C fast part (finger's uneven heating, 3 s) and the 40 s lag
        y = np.where(t < T0, 29.0, 22 + 3 * np.exp(-rel / 3) + 4 * np.exp(-rel / 40))
        f = release_fit(frame(t, t_amb=y), "t_amb", T0, T0 + 420, skip_s=15)
        self.assertTrue(f.ok, f.note)
        self.assertAlmostEqual(f.tau_s, 40, delta=1.5)
        self.assertLess(f.step_c, 0)
        flat = release_fit(frame(t, t_amb=np.full(len(t), 22.0)), "t_amb", T0, T0 + 420)
        self.assertFalse(flat.ok)


class PowerMapTests(unittest.TestCase):
    def test_table_with_drift_correction(self):
        t = T0 + np.arange(0, 400)
        ws = 100 + 0.01 * (t - T0)                             # idle PC drifts +4 W over the run
        lev = np.zeros(len(t))
        steps = [Step("baseline_start", "baseline", 0, T0, T0 + 100),
                 Step("chassis_100", "chassis", 100, T0 + 100, T0 + 200),
                 Step("levoit_6", "levoit", 6, T0 + 200, T0 + 300),
                 Step("baseline_end", "baseline", 0, T0 + 300, T0 + 400)]
        ws = ws + np.where((t >= T0 + 100) & (t < T0 + 200), 3.0, 0.0)
        lev = lev + np.where((t >= T0 + 200) & (t < T0 + 300), 12.5, 0.4)
        tab = power_table(steps, frame(t, p_w=ws), frame(t, p_w=lev), settle_s=20).set_index("step")
        self.assertAlmostEqual(tab.loc["chassis_100", "ws_delta_w"], 3.0, delta=0.05)
        self.assertAlmostEqual(tab.loc["levoit_6", "ws_delta_w"], 0.0, delta=0.05)
        self.assertAlmostEqual(tab.loc["levoit_6", "levoit_delta_w"], 12.1, delta=0.01)
        self.assertEqual(tab.loc["levoit_6", "n"], 80)


class PilotTests(unittest.TestCase):
    def setUp(self):
        # Two FurMark runs off (noise), one at max: GPU 2 C cooler, intake 1.5 C cooler.
        self.t = T0 + np.arange(0, 1500)
        self.pw = frame(self.t, p_w=np.full(len(self.t), 500.0))
        self.pl = frame(self.t, p_w=np.full(len(self.t), 10.0))
        self.conds = [Condition("furmark_off_1", "furmark", 0, "", T0, T0 + 400),
                      Condition("furmark_max", "furmark", 12, "front", T0 + 500, T0 + 900),
                      Condition("furmark_off_2", "furmark", 0, "", T0 + 1000, T0 + 1400)]
        tg = np.full(len(self.t), 70.0)
        tg[(self.t >= T0 + 500) & (self.t < T0 + 900)] = 68.0
        tg[(self.t >= T0 + 1000)] = 70.2
        self.nvml = frame(self.t, t_gpu=tg, p_gpu_w=450.0, clk_gpu_mhz=2700.0)
        intake = np.where((self.t >= T0 + 500) & (self.t < T0 + 900), 23.5, 25.0)
        self.arr = frame(self.t, t_gpu_front=intake, t_amb=21.0)
        ends = [T0 + 60 * k for k in range(1, 7)] + [T0 + 500 + 60 * k for k in range(1, 7)] + \
               [T0 + 1000 + 60 * k for k in range(1, 7)]
        self.perf = frame(ends, label="furmark", run_s=60.0, frames=36000.0, fps_avg=600.0)

    def summary(self):
        return pd.DataFrame([condition_summary(c, self.perf, self.pw, self.pl, None, self.nvml, self.arr,
                                               ["t_gpu_front"]) for c in self.conds])

    def test_energy(self):
        self.assertAlmostEqual(energy_j(self.pw, self.pl, T0 + 10, T0 + 70), 510 * 60, delta=1)

    def test_condition_summary(self):
        s = self.summary().set_index("condition")
        self.assertEqual(s.loc["furmark_off_1", "runs"], 6)
        self.assertAlmostEqual(s.loc["furmark_off_1", "j_per_unit"], 510 * 60 / 36000, places=3)
        self.assertAlmostEqual(s.loc["furmark_max", "t_gpu"], 68.0)
        self.assertAlmostEqual(s.loc["furmark_max", "intake_mean"], 23.5)

    def test_effect_noise_and_verdict(self):
        s = self.summary()
        self.assertAlmostEqual(run_to_run_noise(s, "t_gpu"), 0.2 / math.sqrt(2), places=6)
        e = levoit_effect(s, "furmark", "t_gpu", "front")
        self.assertAlmostEqual(e["effect"], 68.0 - 70.1, places=6)
        self.assertTrue(e["beyond_noise"])
        ok, msg = go_no_go([e])
        self.assertTrue(ok)
        self.assertIn("GO", msg)

    def test_ambient_rise(self):
        amb = 21.0 + 0.001 * (self.t - T0)          # 1 mC/s: 0.34 C between the 60 s edges of 400 s
        arr = frame(self.t, t_amb=amb)
        self.assertAlmostEqual(ambient_rise(arr, "t_amb", T0, T0 + 400), 0.34, places=3)
        self.assertTrue(math.isnan(ambient_rise(arr, "t_missing", T0, T0 + 400)))

    def test_no_go_when_within_noise(self):
        e = {"workload": "furmark", "metric": "t_gpu", "effect": -0.1, "noise": 0.2, "ratio": 0.5,
             "beyond_noise": False}
        ok, msg = go_no_go([e])
        self.assertFalse(ok)
        self.assertTrue(msg.startswith("NO-GO"))


    def test_verdict_counts_worse_efficiency_as_cost_not_axis(self):
        th = {"workload": "furmark", "metric": "t_gpu", "effect": -2.2, "noise": 0.5, "ratio": 4.4,
              "beyond_noise": True}
        jpu = {"workload": "cinebench", "metric": "j_per_unit", "effect": 0.04, "noise": 0.01, "ratio": 4.0,
               "beyond_noise": True}
        ok, msg = go_no_go([th, jpu])
        self.assertTrue(ok)
        self.assertNotIn("evaluation axis", msg)
        self.assertIn("costs efficiency", msg)
        fps = {"workload": "furmark", "metric": "fps_avg", "effect": 5.0, "noise": 1.0, "ratio": 5.0,
               "beyond_noise": True}
        ok, msg = go_no_go([th, fps])
        self.assertIn("evaluation axis", msg)


class PeakTests(unittest.TestCase):
    def test_throttle_seconds_count_each_second_once(self):
        t = T0 + np.arange(10)
        hw = frame(t, t_cpu_pkg=100.0, thr_cpu_core_thermal=1.0, thr_cpu_pkg_thermal=1.0, thr_cpu_prochot=1.0)
        pk = peak_check(hw, frame(t, t_gpu=85.0, thr_sw_thermal=1.0, thr_hw_slowdown=1.0), {"x": (T0, T0 + 10)})
        self.assertEqual(pk["table"]["cpu_thermal_throttle_s"].iloc[0], 10)
        self.assertEqual(pk["table"]["gpu_thermal_throttle_s"].iloc[0], 10)
        self.assertIn("84 C", pk["recommendations"][1])

    def test_cpu_above_ramp_recommends_95(self):
        t = T0 + np.arange(100)
        hw = frame(t, t_cpu_pkg=np.linspace(60, 89, 100), t_cpu_core_max=np.linspace(60, 91, 100),
                   thr_cpu_core_thermal=np.where(np.arange(100) > 95, 1.0, 0.0))
        nv = frame(t, t_gpu=np.full(100, 72.0), thr_sw_thermal=0.0)
        pk = peak_check(hw, nv, {"cinebench": (T0, T0 + 100)})
        self.assertEqual(pk["cpu_peak"], 91.0)
        self.assertEqual(pk["table"]["cpu_thermal_throttle_s"].iloc[0], 4)
        self.assertIn("95 C", pk["recommendations"][0])
        self.assertIn("below T_ref", pk["recommendations"][1])

    def test_cpu_below_ramp_keeps_90(self):
        t = T0 + np.arange(10)
        pk = peak_check(frame(t, t_cpu_pkg=80.0, t_cpu_core_max=84.0), frame(t, t_gpu=80.0), {"x": (T0, T0 + 10)})
        self.assertIn("keep the 90 C", pk["recommendations"][0])
        self.assertIn("safety-ramp start", pk["recommendations"][1])


class FallbackTests(unittest.TestCase):
    def state(self, t_last, delay):
        t = T0 + np.arange(0, 120)
        stale = (t >= t_last + delay).astype(int)
        off = np.where(stale == 1, 100, 0)
        return frame(t, chassis=off, cpu=off, gpu=off, stale=stale, age=0.0)

    def test_fallback_in_time(self):
        f = fallback_check(self.state(T0 + 60, 16), T0, T0 + 60, T0 + 120)
        self.assertEqual(f.commanded_ok_pct, 100.0)
        self.assertEqual((f.t_stale_s, f.t_full_s), (16.0, 16.0))
        self.assertTrue(f.ok)

    def test_fallback_too_late_or_missing(self):
        self.assertFalse(fallback_check(self.state(T0 + 60, 40), T0, T0 + 60, T0 + 120).ok)
        never = self.state(T0 + 500, 0)
        f = fallback_check(never, T0, T0 + 60, T0 + 120)
        self.assertFalse(f.ok)
        self.assertIn("never", f.note)

    def test_varying_schedule(self):
        st = self.state(T0 + 60, 16)
        st.loc[st["stale"] == 0, "chassis"] = 30            # scheduler's own values
        self.assertTrue(fallback_check(st, T0, T0 + 60, T0 + 120, cmd=None).ok)
        self.assertFalse(fallback_check(st, T0, T0 + 60, T0 + 120, cmd=(0, 0, 0)).ok)

    def test_follow_share(self):
        cmd = frame([T0, T0 + 50], levoit=[3.0, 7.0])
        t = T0 + np.arange(0, 100)
        target = np.where(t < T0 + 52, 3.0, 7.0)              # follows within 2 s
        self.assertAlmostEqual(follow_share(cmd, "levoit", frame(t, target=target), "target", 5), 100.0)
        self.assertLess(follow_share(cmd, "levoit", frame(t, target=np.full(100, 3.0)), "target", 5), 60)


class OffsetsCliTests(unittest.TestCase):
    def test_parse_rename(self):
        from commissioning.sensor_offsets import parse_rename
        self.assertEqual(parse_rename("c0_48=amb, t_c1_48=t_lev_out"), {"t_c0_48": "t_amb", "t_c1_48": "t_lev_out"})
        self.assertEqual(parse_rename(None), {})
        with self.assertRaises(SystemExit):
            parse_rename("c0_48")
        with self.assertRaises(SystemExit):
            parse_rename("c0_48=amb,c1_48=amb")

    def test_drift_note(self):
        from commissioning.sensor_offsets import drift_note
        self.assertEqual(drift_note(0.2, 1800), "")
        self.assertIn("acceptable", drift_note(0.55, 1950))
        self.assertIn("rerun", drift_note(3.0, 600))


if __name__ == "__main__":
    unittest.main()
