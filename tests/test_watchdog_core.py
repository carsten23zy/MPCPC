"""Unit tests for hub/watchdog/watchdog_core.py (stdlib unittest: `python -m unittest discover tests`)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hub" / "watchdog"))
from watchdog_core import Event, Source, Tracker, WatchdogConfig, fmt_duration, load_config  # noqa: E402

REPO_CONFIG = Path(__file__).resolve().parents[1] / "hub" / "config" / "watchdog.toml"


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.t = Tracker(start=1000.0)
        self.t.watch("array", 120)

    def test_quiet_until_limit(self):
        self.t.seen("array", 1010)
        self.assertEqual(self.t.check(1130), [])           # 120 s exactly: not yet
        self.assertEqual(self.t.check(1131), [Event("silent", "array", 121)])

    def test_silent_reported_once(self):
        self.t.check(1200)
        self.assertEqual(self.t.check(1300), [])
        self.assertEqual(self.t.silent(), ["array"])

    def test_never_heard_counts_from_start(self):
        self.assertEqual(self.t.check(1121), [Event("silent", "array", 121)])

    def test_back_reports_outage_length(self):
        self.t.seen("array", 1000)
        self.t.check(1200)
        self.t.seen("array", 1500)
        self.assertEqual(self.t.check(1505), [Event("back", "array", 500)])
        self.assertEqual(self.t.silent(), [])
        self.assertEqual(self.t.check(1600), [])

    def test_old_or_unknown_messages_ignored(self):
        self.t.seen("array", 1100)
        self.t.seen("array", 1050)                          # older than last: no effect
        self.t.seen("other", 5000)                          # not watched
        self.assertEqual(self.t.check(1220), [])
        self.assertEqual(len(self.t.check(1221)), 1)

    def test_backup_style_limit(self):
        self.t.watch("backup", 26 * 3600)
        self.t.seen("backup", 900)                          # file written before the watchdog started
        self.assertNotIn("backup", [e.name for e in self.t.check(900 + 26 * 3600)])
        evs = self.t.check(900 + 26 * 3600 + 1)             # counts from the file's time, not start
        self.assertIn(Event("silent", "backup", 26 * 3600 + 1), evs)


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        cfg = load_config(REPO_CONFIG)
        topics = {s.topic for s in cfg.sources}
        self.assertIn("cooling/sensors/array", topics)
        self.assertNotIn("cooling/ws/nvml", topics)         # disabled
        limits = {s.topic: s.silence_s for s in cfg.sources}
        self.assertEqual(limits["cooling/sensors/array"], 120)
        self.assertEqual(limits["cooling/ext/carbon"], 1200)        # 5 min polls
        self.assertEqual(cfg.backup_max_age_h, 26)

    def test_per_source_override_and_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.toml"
            p.write_text('silence_s = 60\n[sources.a]\ntopic = "x/y/a"\nsilence_s = 5\n'
                         '[sources.b]\ntopic = "x/y/b"\n[sources.c]\ntopic = "x/y/c"\nenabled = false\n')
            cfg = load_config(p)
        self.assertEqual([(s.name, s.silence_s) for s in cfg.sources], [("a", 5.0), ("b", 60.0)])
        self.assertEqual(cfg.backup_file, "")

    def test_rejects_wildcards_and_duplicates(self):
        with self.assertRaises(ValueError):
            WatchdogConfig(sources=(Source("a", "cooling/#", 120),))
        with self.assertRaises(ValueError):
            WatchdogConfig(sources=(Source("a", "x/y/z", 120), Source("b", "x/y/z", 120)))


class FormatTests(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(fmt_duration(90), "90 s")
        self.assertEqual(fmt_duration(121), "2 min")
        self.assertEqual(fmt_duration(600), "10 min")
        self.assertEqual(fmt_duration(3 * 3600), "3.0 h")
        self.assertEqual(Event("silent", "array", 125).text(), "array silent for 2 min")


if __name__ == "__main__":
    unittest.main()
