"""Unit tests for workstation/scheduler/sched_core.py (stdlib unittest: `python -m unittest discover tests`)."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workstation" / "scheduler"))
from sched_core import (  # noqa: E402
    ACTUATORS, FANS, ActuatorProcess, Excitation, ExcitationConfig, excite_state, fans_cmd,
    fans_zero, levoit_cmd, load_config, simulate, summarise,
)

REPO_CONFIG = ROOT / "workstation" / "config" / "scheduler.toml"
CFG = ExcitationConfig()


class ProcessTests(unittest.TestCase):
    def test_holds_within_range_and_values_change(self):
        rng = random.Random(3)
        p = ActuatorProcess("x", (0, 10, 20), 120, 600)
        p.start(rng, 0.0)
        self.assertTrue(120 <= p.next_switch <= 600)
        switch_times = []
        for t in range(0, 50_000):
            old = p.value
            if p.advance(rng, float(t)):
                self.assertNotEqual(p.value, old)   # every switch is a real step
                switch_times.append(t)
            self.assertIn(p.value, (0, 10, 20))
        gaps = [b - a for a, b in zip(switch_times, switch_times[1:])]
        self.assertTrue(gaps)
        self.assertTrue(all(119 <= g <= 601 for g in gaps), (min(gaps), max(gaps)))

    def test_catches_up_after_a_long_gap(self):
        rng = random.Random(1)
        p = ActuatorProcess("x", (0, 10), 120, 600)
        p.start(rng, 0.0)
        p.advance(rng, 10 * 3600.0)
        self.assertGreater(p.next_switch, 10 * 3600.0)
        self.assertGreater(p.switches, 50)


class ExcitationTests(unittest.TestCase):
    def setUp(self):
        self.sps = simulate(CFG, seed=7, hours=200, dt=5.0)

    def test_values_in_their_sets(self):
        for sp in self.sps:
            self.assertIn(sp.levoit, CFG.levoit_levels)
            for f in FANS:
                self.assertIn(getattr(sp, f), CFG.offsets)
                self.assertGreaterEqual(getattr(sp, f), 0)

    def test_stock_means_everything_off(self):
        stock = [sp for sp in self.sps if sp.stock]
        self.assertTrue(stock)
        for sp in stock:
            self.assertEqual((sp.levoit, sp.chassis, sp.cpu, sp.gpu), (0, 0, 0, 0))

    def test_stock_fraction_near_target(self):
        s = summarise(self.sps, dt=5.0)
        self.assertAlmostEqual(s["stock_fraction"], CFG.stock_fraction, delta=0.03)

    def test_independent_while_excited(self):
        s = summarise(self.sps, dt=5.0)
        for k, r in s["corr_excited"].items():
            self.assertLess(abs(r), 0.1, k)

    def test_actuators_switch_at_different_times(self):
        ex = Excitation(CFG, random.Random(2), 0.0)
        starts = {p.next_switch for p in ex.procs.values()}
        self.assertEqual(len(starts), len(ACTUATORS))

    def test_starts_with_stock_and_reports_changes(self):
        ex = Excitation(CFG, random.Random(2), 0.0)
        first = ex.step(0.0)
        self.assertTrue(first.stock)
        self.assertEqual(first.changed, {"levoit", "chassis", "cpu", "gpu", "stock"})
        self.assertEqual(ex.step(1.0).changed, frozenset())

    def test_same_seed_same_schedule(self):
        a = simulate(CFG, seed=11, hours=5)
        b = simulate(CFG, seed=11, hours=5)
        c = simulate(CFG, seed=12, hours=5)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_no_stock(self):
        cfg = ExcitationConfig(stock_fraction=0.0)
        self.assertFalse(any(sp.stock for sp in simulate(cfg, seed=1, hours=10, dt=10.0)))

    def test_bad_config_rejected(self):
        for kw in ({"offsets": (-10, 0)}, {"levoit_levels": (0, 13)}, {"hold_min_s": 700},
                   {"stock_fraction": 1.0}, {"on_exit_levoit": 5}, {"offsets": (10,)}):
            with self.assertRaises(ValueError, msg=kw):
                ExcitationConfig(**kw)


class PayloadTests(unittest.TestCase):
    def sp(self):
        ex = Excitation(ExcitationConfig(start_stock=False), random.Random(5), 0.0)
        return ex.step(0.0)

    def assert_hub_rule(self, msg):
        self.assertIsInstance(msg["ts"], float)
        self.assertIsInstance(msg["seq"], int)
        strings = [k for k, v in msg.items() if isinstance(v, str)]
        self.assertEqual(strings, ["mode"])

    def test_fans_cmd_matches_plugin(self):
        sp = self.sp()
        msg = fans_cmd(1796258892.1234, 4, sp)
        self.assertEqual(set(msg), {"ts", "seq", "mode", "chassis", "cpu", "gpu"})
        self.assertEqual(msg["mode"], "excitation")
        self.assertEqual(msg["ts"], 1796258892.123)
        self.assert_hub_rule(msg)
        self.assertEqual(fans_zero(1.0, 1) | {"seq": 1},
                         {"ts": 1.0, "seq": 1, "mode": "excitation", "chassis": 0, "cpu": 0, "gpu": 0})

    def test_levoit_cmd_matches_firmware(self):
        msg = levoit_cmd(10.0, 1, 7)
        self.assertEqual(set(msg), {"ts", "seq", "mode", "level"})
        self.assert_hub_rule(msg)
        levoit_cmd(10.0, 2, -1)
        with self.assertRaises(ValueError):
            levoit_cmd(10.0, 3, 13)

    def test_state(self):
        msg = excite_state(10.0, 1, self.sp(), seed=42)
        self.assertEqual(set(msg), {"ts", "seq", "mode", "levoit", "chassis", "cpu", "gpu", "stock", "seed"})
        self.assertEqual(msg["stock"], 0)
        self.assert_hub_rule(msg)


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        cfg = load_config(REPO_CONFIG)
        self.assertEqual(cfg.mqtt.username, "workstation")
        self.assertEqual(cfg.mqtt.client_id, "ws-scheduler")
        self.assertEqual(cfg.excitation.offsets, (0, 10, 20, 30, 40, 50, 60, 70))
        self.assertEqual(cfg.excitation.levoit_levels, tuple(range(13)))
        self.assertEqual(cfg.excitation.stock_fraction, 0.2)


if __name__ == "__main__":
    unittest.main()
