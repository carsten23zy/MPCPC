"""Unit tests for hub/pollers/ext_core.py (stdlib unittest: `python -m unittest discover tests`)."""
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hub" / "pollers"))
from ext_core import (ExtConfig, SeqCounter, carbon_payloads, carbon_urls, load_config,  # noqa: E402
                      parse_time, weather_payload, weather_url)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "hub" / "config" / "ext.toml"
T0030 = 1796257800.0  # 2026-12-03T00:30Z

# Trimmed real replies (3 Dec 2026)
WEATHER = {"current": {"time": "2026-12-03T01:00", "interval": 900, "temperature_2m": 8.7,
                       "relative_humidity_2m": 93, "dew_point_2m": 7.6, "pressure_msl": 1029.6,
                       "cloud_cover": 100, "wind_speed_10m": 15.5, "shortwave_radiation": 0.0,
                       "is_day": 0}}
NATIONAL = {"data": [
    {"from": "2026-12-03T00:00Z", "to": "2026-12-03T00:30Z",
     "intensity": {"forecast": 234, "actual": 237, "index": "very high"}},
    {"from": "2026-12-03T00:30Z", "to": "2026-12-03T01:00Z",
     "intensity": {"forecast": 235, "actual": None, "index": "very high"}}]}
REGIONAL = {"data": [{"regionid": 13, "shortname": "London", "data": [
    {"from": "2026-12-03T00:30Z", "to": "2026-12-03T01:00Z",
     "intensity": {"forecast": 262, "index": "high"},
     "generationmix": [{"fuel": "gas", "perc": 65}, {"fuel": "wind", "perc": 19.2},
                       {"fuel": "bad fuel!", "perc": 1}]}]}]}


class TimeTests(unittest.TestCase):
    def test_both_formats_are_utc(self):
        self.assertEqual(parse_time("2026-12-03T00:30Z"), T0030)
        self.assertEqual(parse_time("2026-12-03T00:30"), T0030)


class WeatherTests(unittest.TestCase):
    def test_payload(self):
        m = weather_payload(WEATHER)
        self.assertEqual(m["ts"], T0030 + 1800)
        self.assertEqual(m["t_out_c"], 8.7)
        self.assertEqual(m["rh_out_pct"], 93)
        self.assertEqual(m["solar_w_m2"], 0.0)
        self.assertEqual(m["is_day"], 0)
        self.assertNotIn("interval", m)

    def test_missing_values_dropped_and_empty_rejected(self):
        m = weather_payload({"current": {"time": "2026-12-03T01:00", "temperature_2m": None,
                                         "cloud_cover": 50}})
        self.assertEqual(set(m), {"ts", "cloud_pct"})
        with self.assertRaises(ValueError):
            weather_payload({"current": {"time": "2026-12-03T01:00", "temperature_2m": None}})
        with self.assertRaises(ValueError):
            weather_payload({"error": True, "reason": "bad"})

    def test_url(self):
        u = weather_url(ExtConfig(latitude=51.4987, longitude=-0.1749))
        self.assertIn("latitude=51.50&longitude=-0.17&current=temperature_2m,", u)


class CarbonTests(unittest.TestCase):
    def test_national_and_regional_merge(self):
        ms = carbon_payloads(NATIONAL, REGIONAL)
        self.assertEqual([m["ts"] for m in ms], [T0030 - 1800, T0030])
        self.assertEqual(ms[0], {"ts": T0030 - 1800, "ci_forecast": 234, "ci_actual": 237, "ci_index": 4})
        self.assertEqual(ms[1], {"ts": T0030, "ci_forecast": 235, "ci_index": 4,
                                 "ci_region_forecast": 262, "ci_region_index": 3,
                                 "gen_gas_pct": 65, "gen_wind_pct": 19.2})

    def test_national_only_and_empty(self):
        self.assertEqual(len(carbon_payloads(NATIONAL, None)), 2)
        self.assertEqual(carbon_payloads({"data": []}, None), [])
        self.assertEqual(carbon_payloads({"data": [{"from": "2026-12-03T00:30Z", "intensity": {}}]}, None), [])

    def test_urls(self):
        now = datetime(2026, 12, 3, 1, 5, tzinfo=timezone.utc)
        nat, reg = carbon_urls(ExtConfig(history_h=3), now)
        self.assertEqual(nat, "https://api.carbonintensity.org.uk/intensity/2026-12-02T22:05Z/2026-12-03T01:05Z")
        self.assertEqual(reg, "https://api.carbonintensity.org.uk/regional/regionid/13")
        self.assertIsNone(carbon_urls(ExtConfig(region_id=0), now)[1])


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        cfg = load_config(REPO_CONFIG)
        self.assertEqual((cfg.period_s, cfg.region_id), (300, 13))
        self.assertTrue(cfg.weather and cfg.carbon)

    def test_validation(self):
        for bad in ({"period_s": 10}, {"timeout_s": 400}, {"latitude": 95}, {"region_id": 30},
                    {"history_h": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ExtConfig(**bad)

    def test_disable_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.toml"
            p.write_text("[weather]\nenabled = false\n")
            self.assertFalse(load_config(p).weather)

    def test_seq(self):
        s = SeqCounter()
        self.assertEqual([s("a"), s("a"), s("b")], [1, 2, 1])


if __name__ == "__main__":
    unittest.main()
