"""Tests for controller/ and evaluation/: shield, rule baseline, forecasts, CEM constraints, live
block building, job hook, metrics and a tiny closed loop (synthetic model, no network)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controller import live_core  # noqa: E402
from controller.baselines.rules import RuleController, StockController  # noqa: E402
from controller.cool_run import best_start, parse_duration  # noqa: E402
from controller.core import Action, ControllerConfig, FanMap, Job, Limits, Obs, ShieldConfig, load_config, stock_duty  # noqa: E402
from controller.mpc.forecast import Forecaster, JobProfiles  # noqa: E402
from controller.shield.shield import Shield  # noqa: E402
from evaluation.hw import accept, plan_session  # noqa: E402
from evaluation.metrics import event_metrics, paired, run_metrics  # noqa: E402
from model import data  # noqa: E402
from model.bundle import Bundle, new_model  # noqa: E402
from model.power import WallModel  # noqa: E402

SIG = data.load_signals()


def obs(B=1, y=(50, 60, 30, 25, 25, 22), p=(50, 300), t=1000.0, jobs=None, hist=None):
    y = np.tile(np.asarray(y, float), (B, 1))
    u = np.tile([0, 1000, 900, 1500.0], (B, 1))
    w = np.tile([p[0], p[1], 22.0], (B, 1))
    return Obs(t, y, u, w, hist if hist is not None else np.tile(np.asarray(p, float), (B, 12, 1)),
               jobs or [[] for _ in range(B)])


def tiny_bundle():
    norm = data.Norm(np.zeros(6), np.ones(6) * 5, np.zeros(4), np.ones(4), np.zeros(3), np.ones(3), (20.0, 24.0))
    m = new_model(SIG, residual=False, norm=norm)
    return Bundle(m, norm, WallModel(), SIG, {"residual": False}, Path(tempfile.mkdtemp()))


class ShieldTests(unittest.TestCase):
    def test_trips_holds_and_releases(self):
        lim, c = Limits(), ShieldConfig(release_steps=2)
        s = Shield(lim, c, B=1)
        a = Action.make(1, 3, (10, 10, 10))
        out = s.apply([70.0], [lim.gpu_max - 2.0], a)
        self.assertEqual(out.levoit[0], 12)
        self.assertTrue((out.offsets == 100).all())
        out = s.apply([70.0], [lim.gpu_max - 4.0], a)        # inside the release band: still active
        self.assertEqual(out.levoit[0], 12)
        for _ in range(3):
            out = s.apply([70.0], [60.0], a)
        self.assertEqual(out.levoit[0], 3)
        self.assertEqual(int(s.activations[0]), 1)

    def test_cpu_trip_cools_cpu_fans_only(self):
        lim, c = Limits(), ShieldConfig(release_steps=2)
        s = Shield(lim, c, B=1)
        a = Action.make(1, 3, (10, 20, 30))
        out = s.apply([lim.cpu_max - 1.0], [60.0], a)
        self.assertEqual(out.levoit[0], 3)                    # the Levoit does not cool the CPU
        self.assertEqual(out.offsets[0].tolist(), [100.0, 100.0, 30.0])
        self.assertTrue(s.active[0])
        out = s.apply([lim.cpu_max - 1.0], [lim.gpu_max - 1.0], a)   # GPU trips too: everything
        self.assertEqual(out.levoit[0], 12)
        self.assertTrue((out.offsets == 100).all())
        self.assertEqual(int(s.activations[0]), 2)

    def test_fans_only_gpu_trip_leaves_levoit_off(self):
        lim, c = Limits(), ShieldConfig(release_steps=2)
        s = Shield(lim, c, B=1, levoit=False)
        out = s.apply([70.0], [lim.gpu_max - 1.0], Action.make(1, 0, (10, 20, 30)))
        self.assertEqual(out.levoit[0], 0)                    # C7: fans only, even when tripped
        self.assertTrue((out.offsets == 100).all())
        s.reset(1)
        self.assertFalse(s.levoit)


class RuleTests(unittest.TestCase):
    def test_rate_limit_and_dwell(self):
        cfg = load_config()
        r = RuleController(cfg.limits, cfg.rule)
        o = obs(y=(70, 90, 30, 25, 25, 22))
        r.reset(o)
        a1 = r.act(o)
        self.assertLessEqual(a1.offsets[0, 0], 10)
        levs = [r.act(o).levoit[0] for _ in range(12)]
        changes = np.flatnonzero(np.diff([a1.levoit[0]] + levs))
        self.assertTrue(all(np.diff(changes) >= 6) if len(changes) > 1 else True)
        cold = obs(y=(40, 40, 25, 22, 22, 22))
        for _ in range(200):
            a = r.act(cold)
        self.assertEqual(a.offsets[0, 0], 0)

    def test_stock(self):
        a = StockController(12).act(obs(B=2))
        self.assertTrue(a.stock.all())
        self.assertTrue((a.levoit == 12).all())


class ForecastTests(unittest.TestCase):
    def test_modes(self):
        prof = JobProfiles({"furmark": np.tile([25.0, 440.0], (60, 1)), "idle": np.tile([12.0, 25.0], (30, 1))})
        o = obs(p=(12, 25), t=1000.0, jobs=[[Job("furmark", 1000.0 + 60, 120)]])
        r = Forecaster("reactive")(o, 60)
        self.assertTrue(np.allclose(r[0, :, 1], 25))
        f = Forecaster("forecast", prof)(o, 60)
        self.assertAlmostEqual(f[0, 0, 1], 25.0, delta=1)        # before the job: smoothed idle
        self.assertAlmostEqual(f[0, 20, 1], 440.0)               # during: the class profile
        self.assertAlmostEqual(f[0, 50, 1], 25.0, delta=1)       # after it ends
        unk = Forecaster("forecast", prof)(obs(p=(12, 25), jobs=[[Job("llm", 1000.0, 300)]]), 10)
        self.assertGreater(unk[0, 5, 1], 100)                    # unseen class: generic profile
        frame = pd.DataFrame({"p_cpu": [10, 10, 100, 100, 100, 10], "p_gpu": [20, 20, 30, 30, 30, 20],
                              "workload": ["idle", "idle", "cinebench", "cinebench", "cinebench", "idle"]})
        jp = JobProfiles.from_frames([frame, frame])
        self.assertAlmostEqual(jp.p["cinebench"][0, 0], 100)


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from controller.mpc.cem import Planner
        cfg = ControllerConfig()
        cfg.mpc.samples, cfg.mpc.iterations, cfg.mpc.horizon = 32, 2, 24
        cls.cfg = cfg
        cls.pl = Planner(tiny_bundle(), cfg)

    def test_plan_respects_bounds_dwell_and_rate(self):
        cur = Action.make(2, 4, (20, 20, 20))
        x0 = np.zeros((2, 15)); x0[:, :2] = 50
        plan, cost, mu = self.pl.solve(x0, [22, 22], np.tile([[50, 420]], (2, 24, 1)), np.ones((2, 24)), cur,
                                       [False, True], [70, 70], None, seed=1)
        self.assertEqual(plan.shape, (2, self.cfg.mpc.segments, 4))
        self.assertEqual(plan[0, 0, 0], 4)                       # dwell not over: Levoit held
        self.assertTrue(((plan[..., 0] >= 0) & (plan[..., 0] <= 12)).all())
        self.assertTrue(((plan[..., 1:] >= 0) & (plan[..., 1:] <= self.cfg.mpc.offset_max)).all())
        a = self.pl.first_move(plan, cur)
        self.assertTrue((np.abs(a.offsets - cur.offsets) <= self.cfg.mpc.offset_rate).all())
        self.assertTrue(np.isfinite(cost).all())

    def test_hot_state_asks_for_more_cooling(self):
        cur = Action.make(1, 0, (0, 0, 0))
        hot = np.zeros((1, 15)); hot[0, :2] = [70, 62]; hot[0, 2:4] = [50, 45]; hot[0, 4:7] = 15
        plan, _, _ = self.pl.solve(hot, [22], np.tile([[150, 440]], (1, 24, 1)), np.ones((1, 24)), cur,
                                   [True], [84], None, seed=2)
        self.assertGreater(plan[0, :2, 1:].sum(), 0)

    @unittest.skipUnless((ROOT / "model" / "runs" / "fit3_rc" / "meta.json").is_file(), "needs the pinned run fit3_rc")
    def test_idle_cool_gpu_gets_no_fan_for_leakage(self):
        """Rig dry run, 9 Dec 2026: with leakage counted at any temperature, C3 bought GPU fan at idle."""
        from controller.mpc.cem import Planner
        from model.bundle import load_bundle
        b = load_bundle("fit3_rc")
        u = torch.tensor([[0, 800.0, 600.0, 900.0]], dtype=torch.float64)
        w = torch.tensor([[30.0, 55.0, 22.0]], dtype=torch.float64)
        with torch.no_grad():
            x = b.model.init_state(torch.tensor([[20.0, 14.0, 3, 3, 3, 0]], dtype=torch.float64), u, w)
            for _ in range(300):
                x = b.model.step(x, u, w)
        x0 = x.numpy()
        cfg = ControllerConfig()
        cfg.mpc.samples, cfg.mpc.iterations = 64, 3
        plan, _, _ = Planner(b, cfg).solve(x0, [22], np.tile([[30, 55]], (1, 60, 1)), np.ones((1, 60)),
                                           Action.make(1, 0, (0, 0, 0)), [True], [x0[0, 1] + 22], None, seed=3)
        self.assertEqual(plan[0, :, 1:].max(), 0)                 # idle, GPU ~39 °C: no fan bought

    def test_levoit_switch_cost(self):
        from controller.mpc.cem import Planner
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        params = torch.zeros(1, 2, self.cfg.mpc.segments, 4, dtype=torch.float64)
        params[0, 1, :, 0] = 1.0                                  # plan 2: Levoit 0 -> 1, held
        x0 = np.zeros((1, 15)); x0[0, :2] = 30

        def cost(sw):
            cfg = ControllerConfig()
            cfg.mpc.samples, cfg.mpc.iterations, cfg.mpc.horizon = 32, 2, 24
            cfg.mpc.lambda_lev_switch = sw
            with torch.no_grad():
                c, _ = Planner(tiny_bundle(), cfg).rollout_cost(
                    params, t(x0), t([22]), t(np.tile([[30, 55]], (1, 24, 1))), t(np.ones((1, 24))),
                    t([0]), t([[0, 0, 0]]), torch.tensor([True]), t([52]))
            return c[0].numpy()
        np.testing.assert_allclose(cost(0.5) - cost(0.0), [0.0, 0.5])   # one switch costs 0.5

    def test_fans_only_plans_hold_levoit_off(self):
        from controller.mpc.cem import MPCController, Planner
        pl = Planner(tiny_bundle(), self.cfg, levoit=False)
        cur = Action.make(1, 0, (0, 0, 0))
        hot = np.zeros((1, 15)); hot[0, :2] = [70, 62]; hot[0, 2:4] = [50, 45]; hot[0, 4:7] = 15
        plan, cost, mu = pl.solve(hot, [22], np.tile([[150, 440]], (1, 24, 1)), np.ones((1, 24)), cur,
                                  [True], [84], None, seed=2)
        self.assertTrue((plan[..., 0] == 0).all())               # Levoit never planned
        self.assertTrue((mu[..., 0] == 0).all())
        self.assertGreater(plan[0, :2, 1:].sum(), 0)              # the fans still respond to heat
        self.assertTrue(np.isfinite(cost).all())
        c7 = MPCController(tiny_bundle(), self.cfg, "forecast", profiles=JobProfiles(), levoit=False)
        self.assertEqual((c7.name, c7.uses_levoit), ("C7", False))
        c4 = MPCController(tiny_bundle(), self.cfg, "forecast", profiles=JobProfiles())
        self.assertEqual((c4.name, c4.uses_levoit), ("C4", True))


class LiveTests(unittest.TestCase):
    def test_block_accumulator_offsets_and_snapping(self):
        acc = live_core.BlockAccumulator(5.0, {"t_lev_out": 0.5})
        acc.add("cooling/sensors/meta", {"ts": 99.0, "off_lev_out": 0.2})
        for ts in (100.001, 100.999, 101.999, 102.999, 103.999):
            acc.add("cooling/sensors/array", {"ts": ts, "seq": 1, "t_lev_out": 23.0})
        acc.add("cooling/sensors/array", {"ts": 104.6, "seq": 2, "t_lev_out": 99.0})     # snaps to 105: next block
        acc.add("cooling/ws/nvml", {"ts": 101.2, "seq": 1, "t_gpu": 60, "p_gpu_w": 300.0})
        row = acc.pop(100.0)
        self.assertAlmostEqual(row["sensors_array.t_lev_out"], 23.0 - 0.2 - 0.5)
        self.assertEqual(row["sensors_array.samples"], 5)
        s = live_core.signals_from_block(row, SIG)     # ambient reference = lev_out (signals.toml)
        self.assertAlmostEqual(s["y"][1], 60.0)
        self.assertAlmostEqual(s["w"][2], 22.3)
        self.assertNotIn(105.0, [b for b in acc.sums if b <= 100])

    def test_jobbook_and_payloads(self):
        jb = live_core.JobBook()
        jb.add({"ts": 10, "job_id": 7, "class": "train", "start_ts": 130, "duration_s": 240, "event": 0})
        self.assertEqual(jb.active(20)[0].cls, "train")
        jb.add({"ts": 135, "job_id": 7, "class": "train", "start_ts": 135, "duration_s": 240, "event": 1})
        jb.add({"ts": 300, "job_id": 7, "event": 2})
        self.assertEqual(jb.active(400), [])
        cmd = live_core.fans_cmd(1.0, 3, Action.make(1, 2, (10.4, 20, 30)))
        self.assertEqual((cmd["chassis"], cmd["mode"]), (10, "controller"))
        with self.assertRaises(ValueError):
            live_core.levoit_cmd(1.0, 1, 13)
        h = live_core.Hold(2, max_age=1)
        h.update(np.array([1.0, 2.0]))
        np.testing.assert_allclose(h.update(np.array([np.nan, 3.0])), [1.0, 3.0])
        self.assertTrue(np.isnan(h.update(np.array([np.nan, 3.0]))[0]))
        self.assertEqual(live_core.carbon_value({"ts": 1, "ci_forecast": 150, "ci_region_forecast": 90}), 90)

    def test_dry_run_link_listens_but_never_publishes(self):
        """A dry run that subscribes must connect (it plans from live blocks), under its own client
        id, and publish nothing; one that only sends stays offline."""
        import types
        from unittest import mock

        from controller import mqtt_io
        made = []

        class FakeClient:
            def __init__(self, *_a, client_id=None, **_k):
                self.client_id, self.published = client_id, []
                made.append(self)

            def __getattr__(self, name):
                return lambda *a, **k: None

            def publish(self, *a, **k):
                self.published.append(a)

            def is_connected(self):
                return True

        paho = types.ModuleType("paho")
        paho.mqtt = types.ModuleType("paho.mqtt")
        paho.mqtt.client = types.SimpleNamespace(Client=FakeClient, MQTTv5=5,
                                                 CallbackAPIVersion=types.SimpleNamespace(VERSION2=2))
        mods = {"paho": paho, "paho.mqtt": paho.mqtt, "paho.mqtt.client": paho.mqtt.client}
        mq = {"host": "h", "port": 1, "username": "u", "client_id": "ws-controller", "ca_path": "x"}
        with mock.patch.dict(sys.modules, mods), mock.patch.dict("os.environ", {"CTRL_MQTT_PASS": "p"}):
            offline = mqtt_io.Link(mq, dry_run=True)
            self.assertIsNone(offline.c)
            self.assertTrue(offline.connected())
            link = mqtt_io.Link(mq, on_message=lambda *_: None, subscribe=["cooling/ws/nvml"], dry_run=True)
            self.assertIs(link.c, made[-1])
            self.assertEqual(link.c.client_id, "ws-controller-dry")
            with mock.patch("builtins.print"):
                self.assertTrue(link.send("cooling/fans/cmd", {"gpu": 10}, command=True))
                link.send("cooling/controller/state", {"seq": 1})
            self.assertEqual(link.c.published, [])
            live = mqtt_io.Link(mq, on_message=lambda *_: None, subscribe=["cooling/ws/nvml"])
            self.assertEqual(live.c.client_id, "ws-controller")

    def test_cool_run_helpers(self):
        self.assertEqual(parse_duration("2m"), 120)
        slots = [(0, 300), (1800, 100), (3600, 50), (5400, 400)]
        start, ci = best_start(slots, 1800, 0, 7200)
        self.assertEqual(start, 3600)
        start, _ = best_start(slots, 1800, 0, 3000)               # deadline forces the first slot
        self.assertEqual(start, 0)


class EvalTests(unittest.TestCase):
    def test_metrics_and_paired(self):
        n = 240
        df = pd.DataFrame({"t_cpu_die": np.full(n, 60.0), "t_gpu_die": np.r_[np.full(120, 50.0), np.full(120, 80.0)],
                           "p_wall": np.full(n, 500.0), "p_lev": np.zeros(n), "work": np.full(n, 10.0),
                           "levoit": np.r_[np.zeros(100), np.full(140, 6)], "label": ["furmark"] * n,
                           "duty_chassis": 30.0, "duty_cpu": 30.0, "duty_gpu": 40.0})
        m = run_metrics(df, Limits())
        self.assertAlmostEqual(m["j_per_unit"], 500 * 5 / 10)
        self.assertEqual(m["above_ref_s"], 120 * 5)
        self.assertEqual(m["levoit_switches"], 1)
        ev = event_metrics(df)
        self.assertEqual(len(ev), 1)
        R = pd.DataFrame([{"controller": c, "trace": "T1", "seed": s, "j_per_unit": v + s * 0.01}
                          for s in range(5) for c, v in (("C0", 10.0), ("C3", 9.0))])
        P = paired(R, metrics=["j_per_unit"])
        self.assertAlmostEqual(P["mean_diff"].iloc[0], -1.0)
        self.assertLess(P["ci_hi"].iloc[0], 0)

    def test_session_plan_and_acceptance(self):
        p1, p2 = plan_session(1), plan_session(2)
        self.assertEqual(sorted(p1), [(c, t) for c in ("C0", "C3", "C4") for t in ("T1", "T4")])   # 6 runs, 3 h
        self.assertEqual(sorted(p2), [(c, t) for c in ("C0", "C4") for t in ("T1", "T4")])         # conditional, 2 h
        self.assertTrue({c for c, _ in p1 + p2}.isdisjoint({"C1", "C2", "C5", "C6", "C7"}))      # simulation only
        self.assertNotIn("T3", {t for _, t in p1 + p2})
        self.assertTrue(accept({"gpu_die": 30, "exh": 25}, {"gpu_die": 30.8, "exh": 24.5}))
        self.assertFalse(accept({"gpu_die": 30, "exh": 25}, {"gpu_die": 31.5, "exh": 25}))

    def test_stock_curve_and_fanmap(self):
        d = stock_duty(SIG, np.array([40.0, 100.0]), np.array([40.0, 100.0]))
        np.testing.assert_allclose(d[0], [20, 20, 30])
        np.testing.assert_allclose(d[1], [95, 95, 95])
        fm = FanMap(SIG)
        np.testing.assert_allclose(fm.duty([[0, 0, 0], [90, 90, 90]]), [[20, 20, 30], [100, 100, 100]])

    def test_safety_curve_hysteresis(self):
        from evaluation.sim import SafetyCurve
        sc = SafetyCurve(SIG, 1)
        floor = np.array([[20.0, 20.0, 30.0]])
        g = SIG.gpu_limit
        self.assertEqual(sc(floor, [60.0], [g - 4])[0, 2], 30)          # below the ramp: floor
        self.assertEqual(sc(floor, [60.0], [g + 0.5])[0, 2], 100)       # step up at once
        self.assertEqual(sc(floor, [60.0], [g])[0, 0], 20)              # chassis follows the CPU ramp only
        self.assertEqual(sc(floor, [60.0], [g - 2.5])[0, 2], 100)       # within the 3 °C down hysteresis: held
        steps = int(SIG.safety_resp_down_s / SIG.period_s)
        held = [sc(floor, [60.0], [g - 4])[0, 2] for _ in range(steps + 1)]
        self.assertTrue(all(d == 100 for d in held[:steps]))           # held for the response time
        self.assertEqual(held[-1], 30)                                  # then steps down
        self.assertEqual(sc(floor, [93.5], [g - 4])[0, 1], 50)          # CPU ramp, held temp rises at once

    def test_tiny_closed_loop(self):
        from controller.mpc.cem import MPCController
        from evaluation.sim import SimConfig, simulate
        from evaluation.traces import Event, Trace
        b = tiny_bundle()
        cfg = ControllerConfig()
        cfg.mpc.samples, cfg.mpc.iterations, cfg.mpc.horizon = 16, 1, 12
        tr = Trace("Tx", (Event(60, 60, "furmark"),), length_s=180, lead_s=30)
        sc = SimConfig(precool_s=20, settle_s=10, mismatch=0.0)
        torch.manual_seed(0)
        for ctrl in (StockController(0), MPCController(b, cfg, "forecast", profiles=JobProfiles())):
            log = simulate(b, ctrl, tr, [1, 2], sc, Shield(cfg.limits, cfg.shield) if ctrl.uses_experiment_config else None)
            self.assertEqual(log.y.shape, (36, 2, 6))
            self.assertTrue(np.isfinite(log.y).all())
            self.assertGreater(log.work.sum(), 0)
        c7 = MPCController(b, cfg, "forecast", profiles=JobProfiles(), levoit=False)
        log = simulate(b, c7, tr, [1, 2], sc, Shield(cfg.limits, cfg.shield, levoit=False))
        self.assertTrue((log.levoit == 0).all())

    def test_sim_cpu_die_clamped_at_tjmax(self):
        from evaluation.sim import SimConfig, simulate
        from evaluation.traces import Event, Trace
        b = tiny_bundle()
        tr = Trace("Tx", (Event(30, 150, "cinebench"),), length_s=180, lead_s=30)
        free = simulate(b, StockController(0), tr, [1, 2], SimConfig(precool_s=20, settle_s=10, mismatch=0.0,
                                                                       cpu_tjmax=1e9))
        tj = float(np.percentile(free.y[:, :, 0], 60))    # a clamp the free plant crosses
        log = simulate(b, StockController(0), tr, [1, 2], SimConfig(precool_s=20, settle_s=10, mismatch=0.0,
                                                                      cpu_tjmax=tj))
        self.assertLessEqual(log.y[:, :, 0].max(), tj)
        self.assertTrue((log.y[:, :, 0] == tj).any())               # held at TjMax: counts as throttled
        np.testing.assert_allclose(log.p, free.p)                    # power is the measured (throttled) profile


if __name__ == "__main__":
    unittest.main()
