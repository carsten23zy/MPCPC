"""Unit tests for hub/pollers/tapo_core.py (stdlib unittest: `python -m unittest discover tests`)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hub" / "pollers"))
from tapo_core import SeqCounter, TapoConfig, load_config, monitor_delta, plug_payload, topic  # noqa: E402

REPO_CONFIG = Path(__file__).resolve().parents[1] / "hub" / "config" / "tapo.toml"


def window(watts, start=0.0):
    return [(start + i, w) for i, w in enumerate(watts)]


class PayloadTests(unittest.TestCase):
    def test_workstation_subtracts_monitor_and_keeps_raw(self):
        m = plug_payload("workstation", 1792805616.1234, 7, 182_345, 950, 24.5)
        self.assertEqual(m, {"ts": 1792805616.123, "seq": 7, "p_plug_w": 182.345,
                             "p_monitor_w": 24.5, "p_w": 157.845, "e_today_wh": 950})

    def test_workstation_floors_at_zero(self):
        # PC off and monitor in standby: the plug reads less than the monitor estimate.
        m = plug_payload("workstation", 1.0, 1, 1_200, None, 24.5)
        self.assertEqual(m["p_w"], 0.0)
        self.assertEqual(m["p_plug_w"], 1.2)
        self.assertNotIn("e_today_wh", m)

    def test_levoit_is_raw(self):
        m = plug_payload("levoit", 1.0, 3, 23_456, 120, 24.5)
        self.assertEqual(m, {"ts": 1.0, "seq": 3, "p_w": 23.456, "e_today_wh": 120})

    def test_topic_has_three_levels(self):
        self.assertEqual(topic("levoit"), "cooling/power/levoit")
        self.assertEqual(len(topic("workstation").split("/")), 3)

    def test_seq_is_per_source(self):
        s = SeqCounter()
        self.assertEqual([s("levoit"), s("levoit"), s("workstation"), s("levoit")], [1, 2, 1, 3])


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        cfg = load_config(REPO_CONFIG)
        self.assertEqual(set(cfg.plugs), {"workstation", "levoit"})
        self.assertGreaterEqual(cfg.monitor_w, 0)

    def test_missing_plug_rejected(self):
        with self.assertRaises(ValueError):
            TapoConfig(plugs={"levoit": "1.2.3.4"})

    def test_negative_monitor_rejected(self):
        with self.assertRaises(ValueError):
            TapoConfig(plugs={"levoit": "a", "workstation": "b"}, monitor_w=-1)

    def test_timeout_must_fit_in_period(self):
        with self.assertRaises(ValueError):
            TapoConfig(plugs={"levoit": "a", "workstation": "b"}, period_s=1.0, timeout_s=1.0)

    def test_load_from_toml(self):
        text = ('[plugs.workstation]\nip = "10.0.0.2"\n[plugs.levoit]\nip = "10.0.0.3"\n'
                '[monitor]\nw = 21.5\ncalibrated = "test"\n')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.toml"
            p.write_text(text)
            cfg = load_config(p)
        self.assertEqual(cfg.plugs["workstation"], "10.0.0.2")
        self.assertEqual(cfg.monitor_w, 21.5)
        self.assertEqual(cfg.monitor_calibrated, "test")


class CalibrationTests(unittest.TestCase):
    def test_paired_delta_cancels_drift(self):
        # Idle PC drifts upward 2 W per cycle; the monitor is 25 W throughout.
        on, off = [], []
        for c in range(3):
            base = 60 + 2 * c
            on.append(window([base + 25] * 20))
            off.append(window([base] * 20))
        r = monitor_delta(on, off, settle_s=5)
        self.assertAlmostEqual(r.mean_w, 25.0)
        self.assertAlmostEqual(r.sd_w, 0.0)
        self.assertEqual(len(r.deltas_w), 3)

    def test_settle_drops_transient(self):
        # First 5 s of the on-window still show the off level (plug lag).
        on = [window([60] * 5 + [85] * 15)]
        off = [window([85] * 5 + [60] * 15)]
        self.assertAlmostEqual(monitor_delta(on, off, settle_s=5).mean_w, 25.0)
        self.assertLess(monitor_delta(on, off, settle_s=0).mean_w, 25.0)

    def test_noise_reported(self):
        r = monitor_delta([window([84, 86] * 10)], [window([59, 61] * 10)], settle_s=0)
        self.assertAlmostEqual(r.mean_w, 25.0)
        self.assertAlmostEqual(r.noise_w, 1.0)
        self.assertIn("25.00 W", r.summary())

    def test_rejects_mismatched_or_short_windows(self):
        with self.assertRaises(ValueError):
            monitor_delta([window([1, 2, 3])], [], settle_s=0)
        with self.assertRaises(ValueError):
            monitor_delta([window([1, 2])], [window([1, 2])], settle_s=5)


if __name__ == "__main__":
    unittest.main()
