"""Unit tests for hub/api/api_core.py, and the API end to end on the fake hub when FastAPI is
installed (stdlib unittest: `python -m unittest discover tests`)."""
import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "hub" / "api"))
import api_core as core  # noqa: E402
from api_core import Query, Rec  # noqa: E402
from fake import FakeHub  # noqa: E402

NOW = 1796604800.0  # 2026-12-07T00:53:20Z


class Parsing(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(core.parse_duration("10s"), 10)
        self.assertEqual(core.parse_duration("1.5m"), 90)
        self.assertEqual(core.parse_duration("2h"), 7200)
        self.assertEqual(core.parse_duration("500ms"), 0.5)
        for bad in ("10", "0s", "-5s", "1w", "5 s s", ""):
            with self.assertRaises(ValueError, msg=bad):
                core.parse_duration(bad)

    def test_time(self):
        self.assertEqual(core.parse_time("now", NOW), NOW)
        self.assertEqual(core.parse_time("-1h", NOW), NOW - 3600)
        self.assertEqual(core.parse_time("1796590000", NOW), 1796590000)
        self.assertEqual(core.parse_time("2026-12-07T00:00:00Z", NOW), 1796601600)
        self.assertEqual(core.parse_time("2026-12-07T00:00:00", NOW), core.parse_time("2026-12-07T00:00:00+00:00", NOW))
        for bad in ("yesterday", "-x", "nan", "-1"):
            with self.assertRaises(ValueError, msg=bad):
                core.parse_time(bad, NOW)

    def test_names_reject_flux_injection(self):
        self.assertEqual(core.parse_field("ws/hwinfo/t_cpu_pkg"), ("ws", "hwinfo", "t_cpu_pkg"))
        self.assertEqual(core.parse_field("cooling/ws/nvml/t_gpu"), ("ws", "nvml", "t_gpu"))
        self.assertEqual(core.parse_source("power/levoit"), ("power", "levoit"))
        for bad in ('ws/hwinfo/t") |> drop(', "ws/hwinfo", "a/b/c/d", "ws/hw info/t", 'x/"y/z'):
            with self.assertRaises(ValueError, msg=bad):
                core.parse_field(bad)
        with self.assertRaises(ValueError):
            core.parse_source("ws")

    def test_split_list(self):
        self.assertEqual(core.split_list(["a,b", " c ", ""]), ["a", "b", "c"])
        self.assertEqual(core.split_list("a"), ["a"])
        self.assertEqual(core.split_list(None), [])


class Queries(unittest.TestCase):
    def test_latest_defaults_to_every_source(self):
        q = core.latest_query([], [], "15m", NOW)
        self.assertEqual(q.kind, "last")
        self.assertEqual(len(q.sources), len(core.SOURCES))
        self.assertEqual((q.start, q.stop), (NOW - 900, NOW))

    def test_latest_fields_decide_sources(self):
        q = core.latest_query(["ext/weather"], ["ws/hwinfo/t_cpu_pkg", "ws/hwinfo/p_cpu_pkg_w", "ws/nvml/t_gpu"],
                              "1h", NOW)
        self.assertEqual(q.sources, (("ws", "hwinfo"), ("ws", "nvml")))
        self.assertEqual(len(q.fields), 3)
        with self.assertRaises(ValueError):
            core.latest_query([], [], "30d", NOW)

    def test_window_limits(self):
        q = core.window_query(["ws/hwinfo/t_cpu_pkg", "ws/hwinfo/t_cpu_pkg"], "-1h", "now", "10s", "mean", NOW)
        self.assertEqual(q.fields, (("ws", "hwinfo", "t_cpu_pkg"),))
        self.assertEqual((q.stop - q.start, q.every_s), (3600, 10))
        cases = [([], "-1h", "now", "10s", "mean"),                      # no field
                 (["a/b/c"], "now", "-1h", "10s", "mean"),               # stop before start
                 (["a/b/c"], "-1d", "now", "1s", "mean"),                # 86400 points
                 (["a/b/c"], "-1h", "now", "500ms", "mean"),             # below 1 s
                 (["a/b/c"], "-60d", "now", "1h", "mean"),               # too long
                 (["a/b/c"], "-1h", "now", "10s", "sum"),                # fn not allowed
                 ([f"a/b/f{i}" for i in range(13)], "-1h", "now", "1m", "mean")]
        for args in cases:
            with self.assertRaises(ValueError, msg=args):
                core.window_query(*args, now=NOW)
        try:
            core.window_query(["a/b/c"], "-1d", "now", "1s", "mean", NOW)
        except ValueError as e:
            self.assertIn("at least 18s", str(e))

    def test_flux_last(self):
        q = core.latest_query([], ["ws/hwinfo/t_cpu_pkg"], "15m", NOW)
        f = core.build_flux(q, "raw")
        self.assertTrue(f.startswith('from(bucket: "raw")'))
        self.assertIn('range(start: time(v: "2026-12-07T00:38:20.000000Z"), stop: time(v: "2026-12-07T00:53:20.000000Z"))', f)
        self.assertIn('(r._measurement == "ws" and r.device == "hwinfo" and r._field == "t_cpu_pkg")', f)
        self.assertTrue(f.rstrip().endswith("|> last()"))

    def test_flux_window(self):
        q = core.window_query(["ws/nvml/t_gpu", "power/levoit/p_w"], "-1h", "now", "1.5s", "max", NOW)
        f = core.build_flux(q, "raw")
        self.assertTrue(f.startswith('import "types"\nfrom(bucket: "raw")'))
        self.assertIn("types.isNumeric(v: r._value)", f)
        self.assertIn('aggregateWindow(every: 1500ms, fn: max, createEmpty: false, timeSrc: "_start")', f)
        self.assertIn('(r._measurement == "power" and r.device == "levoit")', f)
        with self.assertRaises(ValueError):
            core.build_flux(q, 'raw") |> drop(')

    def test_flux_raw(self):
        f = core.build_flux(Query("raw", NOW - 60, NOW, (("jobs", "announce"),)), "raw")
        self.assertNotIn("last()", f)
        self.assertNotIn("aggregateWindow", f)


def _recs(src, fields, ts):
    m, d = src.split("/")
    return [Rec(m, d, k, ts, v) for k, v in fields.items()]


class Shaping(unittest.TestCase):
    def test_latest(self):
        recs = (_recs("ws/hwinfo", {"t_cpu_pkg": 61.0, "p_cpu_pkg_w": float("nan")}, NOW - 2)
                + [Rec("ws", "hwinfo", "seq", NOW - 1, 812)])
        out = core.shape_latest(recs, NOW)
        s = out["sources"]["ws/hwinfo"]
        self.assertEqual(s["age_s"], 1.0)
        self.assertEqual(s["fields"], {"p_cpu_pkg_w": None, "seq": 812, "t_cpu_pkg": 61.0})
        self.assertTrue(s["time"].endswith("Z"))
        self.assertEqual(s["field_age_s"], {"p_cpu_pkg_w": 2.0, "seq": 1.0, "t_cpu_pkg": 2.0})

    def test_panel_uses_field_age_not_source_age(self):
        # 8 Dec 2026: t_amb stopped while the ESP32 kept publishing other fields; the room tile
        # showed the array's age (~1 s) instead of t_amb's (~12 min).
        recs = (_recs("sensors/array", {"t_amb": 23.6}, NOW - 727)
                + _recs("sensors/array", {"t_top_front": 32.2, "ok": 1}, NOW - 1))
        latest = core.shape_latest(recs, NOW)
        self.assertEqual(latest["sources"]["sensors/array"]["age_s"], 1.0)
        t = core.shape_panel(latest, NOW)["tiles"]
        self.assertEqual((t["room"]["age_s"], t["room"]["stale"]), (727.0, True))
        self.assertEqual((t["exhaust"]["age_s"], t["exhaust"]["stale"]), (1.0, False))

    def test_window_keeps_empty_series_and_sorts(self):
        q = core.window_query(["ws/nvml/t_gpu", "ws/hwinfo/t_cpu_pkg"], "-1m", "now", "10s", "mean", NOW)
        recs = [Rec("ws", "nvml", "t_gpu", NOW - 10, 50.0), Rec("ws", "nvml", "t_gpu", NOW - 20, 49.0),
                Rec("ws", "nvml", "other", NOW - 20, 1.0)]
        out = core.shape_window(q, recs)
        self.assertEqual(out["series"]["ws/nvml/t_gpu"], [[NOW - 20, 49.0], [NOW - 10, 50.0]])
        self.assertEqual(out["series"]["ws/hwinfo/t_cpu_pkg"], [])
        self.assertEqual(set(out["series"]), {"ws/nvml/t_gpu", "ws/hwinfo/t_cpu_pkg"})

    def test_controller(self):
        latest = core.shape_latest(_recs("controller/state", {
            "mode": "C4", "levoit": 6, "off_chassis": 10.0, "off_cpu": 0.0, "off_gpu": 5.0, "shield": 0,
            "missing": 0, "solve_ms": 380.2, "p_fc_cpu": 90.0, "p_fc_gpu": 300.0, "xhat_hs_cpu": 1.2}, NOW - 3), NOW)
        c = core.shape_controller(latest, NOW)
        self.assertEqual(c["mode"], "C4")
        self.assertTrue(c["running"])
        self.assertEqual(c["action"], {"levoit": 6, "off_chassis": 10.0, "off_cpu": 0.0, "off_gpu": 5.0})
        self.assertEqual(c["estimates"], {"hs_cpu": 1.2})
        self.assertEqual(c["power_forecast_w"], {"cpu": 90.0, "gpu": 300.0})
        old = core.shape_latest(_recs("controller/state", {"mode": "C3"}, NOW - 120), NOW)
        self.assertFalse(core.shape_controller(old, NOW)["running"])
        none = core.shape_controller(core.shape_latest([], NOW), NOW)
        self.assertIsNone(none["mode"])
        self.assertFalse(none["running"])

    def test_jobs_fold_events(self):
        msgs = [core.announce(NOW - 600, 1, 7, "train", NOW - 480, 1200, 0),
                core.announce(NOW - 480, 2, 7, "train", NOW - 480, 1200, 1),
                core.announce(NOW - 30, 1, 9, "llm", NOW + 90, 300, 0)]
        recs = [Rec("jobs", "announce", k, m["ts"], v) for m in msgs for k, v in m.items() if k != "ts"]
        jobs = core.shape_jobs(recs, NOW)
        self.assertEqual([j["job_id"] for j in jobs], [9, 7])
        self.assertEqual(jobs[0]["state"], "announced")
        self.assertEqual(jobs[0]["starts_in_s"], 90)
        self.assertEqual(jobs[1]["state"], "started")
        self.assertEqual(jobs[1]["announced_ts"], NOW - 600)
        self.assertIsNone(jobs[1]["starts_in_s"])
        self.assertEqual(len(core.shape_jobs(recs, NOW, limit=1)), 1)

    def test_panel_fallback_and_staleness(self):
        recs = (_recs("ws/hwinfo", {"t_cpu_pkg": 70.0, "t_gpu": 55.0}, NOW - 1)
                + _recs("sensors/array", {"t_amb": 21.3}, NOW - 100)
                + _recs("ext/weather", {"t_out_c": 8.0}, NOW - 900))
        p = core.shape_panel(core.shape_latest(recs, NOW), NOW)
        t = p["tiles"]
        self.assertEqual((t["gpu_die"]["value"], t["gpu_die"]["field"]), (55.0, "ws/hwinfo/t_gpu"))
        self.assertFalse(t["cpu_die"]["stale"])
        self.assertTrue(t["room"]["stale"])
        self.assertFalse(t["t_out"]["stale"])       # ext sources may be up to an hour old
        self.assertIsNone(t["levoit"]["value"])
        self.assertTrue(t["levoit"]["stale"])
        self.assertIsNone(p["controller"]["mode"])
        for f in core.panel_fields():
            core.parse_field(f)


class Announce(unittest.TestCase):
    def test_payload(self):
        p = core.announcement(core.JobRequest("train", 120, 600), NOW)
        self.assertEqual(p, {"ts": NOW, "seq": 1, "job_id": core.new_job_id(NOW), "class": "train",
                             "start_ts": NOW + 120, "duration_s": 600.0, "event": 0})
        self.assertLess(p["job_id"], 2_000_000_000)

    def test_validation(self):
        for req in (core.JobRequest("Train"), core.JobRequest(""), core.JobRequest("a" * 33),
                    core.JobRequest("train", -1), core.JobRequest("train", 90000),
                    core.JobRequest("train", 0, 0), core.JobRequest("train", 0, 3 * 86400)):
            with self.assertRaises(ValueError, msg=req):
                core.announcement(req, NOW)

    def test_same_payload_as_cool_run(self):
        try:
            from controller.cool_run import announce as cool_run_announce
        except ImportError as e:  # controller needs numpy; the hub venv does not have it
            self.skipTest(f"controller not importable: {e}")
        args = (NOW + 0.12345, 3, 123456, "furmark", NOW + 120.98765, 300.04, 2)
        self.assertEqual(core.announce(*args), cool_run_announce(*args))

    def test_bearer(self):
        self.assertTrue(core.bearer_ok(None, ""))
        self.assertTrue(core.bearer_ok("Bearer s3cret", "s3cret"))
        self.assertFalse(core.bearer_ok("Bearer wrong", "s3cret"))
        self.assertFalse(core.bearer_ok("s3cret", "s3cret"))
        self.assertFalse(core.bearer_ok(None, "s3cret"))


class Config(unittest.TestCase):
    def test_sources_match_processing(self):
        topics = {s["topic"].removeprefix("cooling/")
                  for s in tomllib.loads((REPO / "processing" / "sources.toml").read_text(encoding="utf-8"))["sources"].values()}
        self.assertEqual(topics, set(core.SOURCES) - {"levoit/cmd", "fans/cmd"})

    def test_env(self):
        c = core.config_from_env({"API_INFLUX_TOKEN": "t", "MQTT_PORT": "8883", "API_WRITE_KEY": "k"})
        self.assertEqual((c.influx_token, c.mqtt_port, c.write_key, c.mqtt_user), ("t", 8883, "k", "api"))
        self.assertEqual(core.config_from_env({}).influx_url, "http://127.0.0.1:8086")


class Fake(unittest.TestCase):
    def test_fake_answers_every_kind(self):
        hub = FakeHub(clock=lambda: NOW)
        latest = core.shape_latest(hub.query(core.latest_query([], core.panel_fields(), "1h", NOW)), NOW)
        p = core.shape_panel(latest, NOW)
        self.assertEqual(p["controller"]["mode"], "C4")
        self.assertIsNotNone(p["tiles"]["cpu_die"]["value"])
        q = core.window_query(["ws/hwinfo/t_cpu_pkg"], "-30m", "now", "15s", "mean", NOW)
        self.assertEqual(len(core.shape_window(q, hub.query(q))["series"]["ws/hwinfo/t_cpu_pkg"]), 120)
        hub.publish(core.ANNOUNCE_TOPIC, core.announcement(core.JobRequest("llm", 60, 300), NOW))
        jobs = core.shape_jobs(hub.query(Query("raw", NOW - 86400, NOW + 60, (("jobs", "announce"),))), NOW)
        self.assertEqual([j["class"] for j in jobs], ["llm", "train"])


try:
    from fastapi.testclient import TestClient
except (ImportError, RuntimeError):  # FastAPI and httpx; with FastAPI alone (the hub venv) Starlette raises RuntimeError
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class App(unittest.TestCase):
    def client(self, **cfg):
        from app import create_app
        self.hub = FakeHub(clock=lambda: NOW)
        return TestClient(create_app(core.ApiConfig(**cfg), self.hub, self.hub, clock=lambda: NOW))

    def test_reads(self):
        c = self.client()
        self.assertIn("ws/hwinfo", c.get("/api/latest").json()["sources"])
        r = c.get("/api/latest", params={"field": "ws/nvml/t_gpu,power/levoit/p_w"}).json()
        self.assertEqual(set(r["sources"]), {"ws/nvml", "power/levoit"})
        w = c.get("/api/window", params=[("field", "ws/hwinfo/t_cpu_pkg"), ("field", "ws/nvml/t_gpu"),
                                         ("start", "-10m"), ("every", "1m")]).json()
        self.assertEqual({k: len(v) for k, v in w["series"].items()}, {"ws/hwinfo/t_cpu_pkg": 10, "ws/nvml/t_gpu": 10})
        self.assertEqual(c.get("/api/controller").json()["mode"], "C4")
        self.assertEqual(c.get("/api/panel").json()["tiles"]["room"]["unit"], "°C")
        self.assertEqual(c.get("/api/health").json()["influx"], True)
        self.assertIn("text/html", c.get("/").headers["content-type"])

    def test_bad_arguments_are_422(self):
        c = self.client()
        self.assertEqual(c.get("/api/window", params={"field": 'ws/x/y") |> drop('}).status_code, 422)
        self.assertEqual(c.get("/api/window", params={"field": "ws/x/y", "every": "1s", "start": "-7d"}).status_code, 422)
        self.assertEqual(c.get("/api/latest", params={"lookback": "soon"}).status_code, 422)

    def test_announce(self):
        c = self.client(write_key="k")
        body = {"class": "train", "lead_s": 120, "duration_s": 900}
        self.assertEqual(c.post("/api/jobs", json=body).status_code, 401)
        r = c.post("/api/jobs", json=body, headers={"Authorization": "Bearer k"})
        self.assertEqual(r.status_code, 201)
        topic, payload = self.hub.published[-1]
        self.assertEqual((topic, payload), (core.ANNOUNCE_TOPIC, r.json()["payload"]))
        self.assertEqual(payload["start_ts"], NOW + 120)
        self.assertEqual(c.post("/api/jobs", json={**body, "class": "Bad Class"},
                                headers={"Authorization": "Bearer k"}).status_code, 422)
        self.assertEqual(c.get("/api/jobs").json()[0]["starts_in_s"], 120)

    def test_store_failure_is_503(self):
        c = self.client()

        def boom(q):
            raise ConnectionError("refused")
        self.hub.query = boom
        self.assertEqual(c.get("/api/latest").status_code, 503)


if __name__ == "__main__":
    unittest.main()
