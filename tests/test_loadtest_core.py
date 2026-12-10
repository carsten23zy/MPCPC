"""Unit tests for evaluation/loadtest_core.py (pytest or unittest). No network."""
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.loadtest_core import (  # noqa: E402
    MEASUREMENT, SENSOR_KEYS, Thresholds, check_payload_shape, delete_predicate, flux_count, flux_probe,
    hub_rates, hub_script, linfit, node_topic, parse_hub_block, parse_probe_csv, parse_prom_line, payload,
    pct, phases, probe_latencies, rfc3339_to_unix, saturated, saturation_n, schedule,
)


def block(t, total, idle, avail_kb, ticks, wc, ws, pts):
    lines = [f"@ {t}", f"cpu  {total - idle} 0 0 {idle} 0 0 0 0 0 0",
             "MemTotal:  988000 kB", f"MemAvailable: {avail_kb} kB", "SwapTotal: 1000 kB", "SwapFree: 400 kB",
             "L 0.52 0.40 0.30 2/150 999"]
    lines += [f"P {p} {v} 10 {20480}" for p, v in ticks.items()]
    lines += [f'M http_api_request_duration_seconds_count{{method="POST",path="/api/v2/write",status="2XX"}} {wc}',
              f'M http_api_request_duration_seconds_count{{method="POST",path="/api/v2/write",status="4XX"}} 1',
              f'M http_api_request_duration_seconds_count{{method="POST",path="/api/v2/query",status="2XX"}} 500',
              f'M http_api_request_duration_seconds_sum{{method="POST",path="/api/v2/write",status="2XX"}} {ws}',
              f'M http_api_request_duration_seconds_sum{{method="POST",path="/api/v2/write",status="4XX"}} 0.5',
              f'M storage_writer_ok_points{{path="/var/lib/influxdb/engine"}} {pts}']
    return lines


class PayloadTests(unittest.TestCase):
    def test_firmware_shape(self):
        text = payload(1796720000.1234, 7, random.Random(0))
        d = json.loads(text)
        self.assertEqual(list(d)[:4], ["ts", "seq", "n", "ok"])
        self.assertEqual(d["ts"], 1796720000.123)                 # %.3f like the firmware
        self.assertEqual(d["n"], len(SENSOR_KEYS))
        self.assertEqual([k for k in d if k.startswith("t_")], list(SENSOR_KEYS))
        self.assertTrue(check_payload_shape(text))
        self.assertIn('"t_amb":', text)
        self.assertRegex(text, r'"t_top_front":\d+\.\d{4}[,}]')

    def test_topic_never_the_real_measurement(self):
        self.assertEqual(node_topic(7), "cooling/loadtest/lt007")
        self.assertEqual(node_topic(7).split("/")[1], MEASUREMENT)
        self.assertNotEqual(MEASUREMENT, "sensors")


class ScheduleTests(unittest.TestCase):
    def test_phases_spread_within_second(self):
        ph = phases(50, seed=3)
        self.assertEqual(len(ph), 50)
        self.assertTrue(all(0 < p < 1 for p in ph))
        gaps = sorted(ph)
        self.assertAlmostEqual(min(b - a for a, b in zip(gaps, gaps[1:])), 1 / 50, places=9)
        self.assertEqual(phases(0), [])

    def test_schedule_one_per_node_per_second_in_order(self):
        s = schedule(10, 1000.0, 5, seed=1)
        self.assertEqual(len(s), 50)
        self.assertEqual([t for t, _ in s], sorted(t for t, _ in s))
        for sec in range(5):
            nodes = [i for t, i in s if 1000 + sec <= t < 1001 + sec]
            self.assertEqual(sorted(nodes), list(range(10)))


class HubParseTests(unittest.TestCase):
    def test_parse_block(self):
        s = parse_hub_block(["junk before"] + block(100.0, 10000, 9000, 512000,
                                                    {"mosquitto": 50, "influxd": 200, "telegraf": 30}, 10, 0.05, 400))
        self.assertEqual(s.t, 100.0)
        self.assertEqual(s.cpu_total, 10000)
        self.assertEqual(s.cpu_idle, 9000)
        self.assertEqual(s.mem_avail_kb, 512000)
        self.assertEqual(s.swap_used_kb, 600)
        self.assertEqual(s.load1, 0.52)
        self.assertEqual(s.proc_ticks["influxd"], 210)
        self.assertEqual(s.proc_rss_kb["mosquitto"], 20480)

    def test_rates(self):
        ticks0 = {"mosquitto": 100, "influxd": 1000, "telegraf": 50}
        ticks1 = {"mosquitto": 150, "influxd": 1250, "telegraf": 100}
        a = parse_hub_block(block(100.0, 10000, 9000, 512000, ticks0, 10, 0.05, 400))
        b = parse_hub_block(block(105.0, 12000, 10500, 500000, ticks1, 15, 0.10, 900))
        r = hub_rates(a, b, tck=100, ncpu=4)
        self.assertAlmostEqual(r["cpu_pct"], 25.0)                # 500 busy of 2000 jiffies
        self.assertAlmostEqual(r["mosquitto_cpu_pct"], 10.0)      # 50 ticks / 100 / 5 s = 10 % of a core
        self.assertAlmostEqual(r["influxd_cpu_pct"], 50.0)
        self.assertAlmostEqual(r["mem_used_mb"], (988000 - 500000) / 1024)
        self.assertAlmostEqual(r["influx_writes_per_s"], 1.0)     # 5 writes in 5 s; query path ignored
        self.assertAlmostEqual(r["influx_write_ms"], 10.0)        # 0.05 s over 5 writes
        self.assertAlmostEqual(r["influx_points_per_s"], 100.0)

    def test_missing_process_and_metrics_are_nan(self):
        a = parse_hub_block(["@ 1", "cpu  10 0 0 90 0 0 0 0", "MemTotal: 1 kB", "MemAvailable: 1 kB"])
        b = parse_hub_block(["@ 2", "cpu  20 0 0 180 0 0 0 0", "MemTotal: 1 kB", "MemAvailable: 1 kB"])
        r = hub_rates(a, b)
        self.assertTrue(math.isnan(r["telegraf_cpu_pct"]))
        self.assertTrue(math.isnan(r["influx_write_ms"]))
        self.assertAlmostEqual(r["cpu_pct"], 10.0)

    def test_prom_line(self):
        self.assertEqual(parse_prom_line('x_total{a="b c"} 3e2'), (("x_total", '{a="b c"}'), 300.0))
        self.assertEqual(parse_prom_line("up 1"), (("up", ""), 1.0))
        self.assertIsNone(parse_prom_line("# HELP x"))

    def test_script_period(self):
        self.assertIn("sleep 2.5", hub_script(2.5))
        self.assertNotIn("__PERIOD__", hub_script(5))


class LatencyTests(unittest.TestCase):
    def test_bounds_from_polls(self):
        polls = [(10.0, 10.1, {("lt000", 9.0)}),
                 (10.5, 10.6, {("lt000", 9.0), ("lt000", 10.2)}),
                 (11.0, 11.1, {("lt000", 10.2)})]
        r = probe_latencies(polls)
        self.assertEqual(len(r), 1)                               # 9.0 was there at the first poll
        self.assertAlmostEqual(r[0]["ts"], 10.2)
        lo, hi = 10.0 - 10.2, 10.6 - 10.2                          # previous start .. this end
        self.assertAlmostEqual(r[0]["latency_s"], (lo + hi) / 2)
        self.assertAlmostEqual(r[0]["bound_s"], (hi - lo) / 2)

    def test_probe_csv(self):
        text = (",result,table,_time,device\r\n"
                ",_result,0,2026-12-08T10:00:00.123Z,lt000\r\n"
                ",_result,0,2026-12-08T10:00:01Z,lt000\r\n\r\n"
                ",result,table,_time,device\r\n"
                ",_result,1,2026-12-08T10:00:00.456789012Z,lt001\r\n")
        pts = parse_probe_csv(text)
        base = rfc3339_to_unix("2026-12-08T10:00:00Z")
        self.assertEqual(pts, {("lt000", round(base + 0.123, 3)), ("lt000", base + 1.0),
                               ("lt001", round(base + 0.457, 3))})
        self.assertEqual(base, 1796724000.0)


class StatsTests(unittest.TestCase):
    def test_pct_and_linfit(self):
        self.assertEqual(pct([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(pct([0, 10], 95), 9.5)
        self.assertTrue(math.isnan(pct([], 50)))
        a, b = linfit([0, 1, 2], [1, 3, 5])
        self.assertAlmostEqual(a, 1)
        self.assertAlmostEqual(b, 2)
        self.assertTrue(math.isnan(linfit([1], [1])[0]))

    def row(self, n, cpu, mem_used, loss=0.0, p95=0.2, avail=None):
        return {"n": n, "cpu_pct_mean": cpu, "mem_used_mb_mean": mem_used, "mem_total_mb": 965.0,
                "mem_avail_mb_min": avail if avail is not None else 965.0 - mem_used, "loss_pct": loss,
                "e2e_p95_s": p95}

    def test_measured_saturation(self):
        rows = [self.row(0, 5, 450), self.row(10, 9, 460), self.row(50, 60, 500, loss=0.5),
                self.row(100, 85, 540, p95=1.4)]
        sat = saturation_n(rows, Thresholds())
        self.assertEqual(sat["n_sat"], 100)
        self.assertTrue(sat["measured"])
        self.assertIn("CPU", sat["why"])
        self.assertIn("e2e", sat["why"])
        self.assertEqual(saturated(rows[2], Thresholds()), [])

    def test_loss_alone_saturates(self):
        rows = [self.row(0, 5, 450), self.row(50, 20, 470, loss=3.0)]
        self.assertEqual(saturation_n(rows, Thresholds())["n_sat"], 50)

    def test_extrapolated_saturation(self):
        rows = [self.row(n, 5 + 0.3 * n, 450 + 0.5 * n) for n in (0, 1, 10, 50, 100)]
        sat = saturation_n(rows, Thresholds())
        self.assertFalse(sat["measured"])
        self.assertAlmostEqual(sat["n_sat"], 250.0, places=6)     # CPU: (80 - 5) / 0.3 before memory
        self.assertIn("CPU", sat["why"])

    def test_no_trend(self):
        rows = [self.row(n, 5, 450) for n in (0, 10)]
        self.assertTrue(math.isinf(saturation_n(rows, Thresholds())["n_sat"]))


class FluxTests(unittest.TestCase):
    def test_queries_touch_only_loadtest(self):
        q = flux_count("raw", 1_000_000_000, 2_000_000_000)
        self.assertIn('r._measurement == "loadtest"', q)
        self.assertIn("time(v: 1000000000)", q)
        p = flux_probe("raw", ["lt000", "lt001"])
        self.assertIn("/^(lt000|lt001)$/", p)
        self.assertEqual(delete_predicate(), '_measurement="loadtest"')


if __name__ == "__main__":
    unittest.main()
