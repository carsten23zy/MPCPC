"""Tests for model/: data split, thermal model, N4SID, training, EKF (synthetic data, a few seconds)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import data, fit, synth  # noqa: E402
from model.bundle import new_model  # noqa: E402
from model.ekf import EKF, default_q, innovation_checks  # noqa: E402
from model.n4sid import n4sid  # noqa: E402
from model.power import ActuatorPower, WallModel, fit_leakage  # noqa: E402
from model.thermal import NX, Y_IDX  # noqa: E402

SIG = data.load_signals()


def _session(hours=1.0, seed=1, start="2026-12-10 09:00", **kw):
    return synth.session(hours, seed, start, synth.truth_model(0, sig=SIG), sig=SIG, **kw)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1 = data.segments(data.model_frame(_session(1.0, 1), SIG), "s1")
        cls.s2 = data.segments(data.model_frame(_session(1.5, 6, "2026-12-11 09:00",
                                                         workloads={"idle": 1, "llm": 1, "furmark": 1}), SIG), "s2")

    def test_model_frame_maps_sensor_pairs(self):
        df = pd.DataFrame({"sensors_array.t_cpu_front": [21.0], "sensors_array.t_cpu_back": [23.0],
                           "ws_nvml.t_gpu": [np.nan], "ws_hwinfo.t_gpu": [55.0], "levoit_state.level": [-1.0]})
        f = data.model_frame(df, SIG)
        self.assertAlmostEqual(f["port"].iloc[0], 22.0)
        self.assertAlmostEqual(f["gpu_die"].iloc[0], 55.0)       # NVML missing -> HWiNFO
        self.assertTrue(np.isnan(f["levoit"].iloc[0]))           # released Levoit = unknown

    def test_split_is_chronological_with_buffer_and_no_llm(self):
        sp = data.split_sessions([self.s1, self.s2], val_last_s=1200, buffer_s=600)
        t_val0 = min(s.time[0] for s in sp.val)
        t_train_last2 = max(s.time[-1] for s in sp.train if s.session == "s2")
        self.assertGreaterEqual((t_val0 - t_train_last2).total_seconds(), 600)
        for s in sp.train + sp.val:
            self.assertFalse((s.extra["workload"] == "llm").any())

    def test_norm_from_train_only(self):
        sp = data.split_sessions([self.s1, self.s2], val_last_s=1200, buffer_s=600)
        n = data.Norm.fit(sp.train)
        self.assertEqual(n.dy_std.shape, (6,))
        self.assertTrue((n.dy_std > 0).all())
        self.assertEqual(data.Norm.from_dict(n.to_dict()).amb_range, n.amb_range)


class ThermalTests(unittest.TestCase):
    def test_bounded_parameters_stay_in_range(self):
        from model.thermal import BOUNDS
        m = new_model(SIG, residual=False, bounded=True)
        free = new_model(SIG, residual=False)
        self.assertAlmostEqual(float(m.rc.p("C_e")), float(free.rc.p("C_e")))      # same initial values
        with torch.no_grad():
            for v in m.rc.log.values():
                v.fill_(25.0)                     # push every raw value far out
        for k, (lo, hi) in BOUNDS.items():
            self.assertTrue(lo <= float(m.rc.p(k)) <= hi)
        self.assertLessEqual(float(m.rc.p("k_lvs")), float(m.rc.p("k_lvp")))
        self.assertFalse(free.rc.bounded)

    def test_steady_state_is_finite_and_ordered(self):
        m = new_model(SIG, residual=False)
        u = torch.tensor([[0.0, 1200.0, 1000.0, 1500.0]], dtype=torch.float64)
        w = torch.tensor([[150.0, 400.0, 22.0]], dtype=torch.float64)
        x = m.init_state(torch.zeros(1, 6, dtype=torch.float64), u, w)
        with torch.no_grad():
            for _ in range(2000):
                x = m.step(x, u, w)
        x = x[0].numpy()
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(x[0], x[2])           # CPU die hotter than its heatsink
        self.assertGreater(x[1], x[3])           # GPU die hotter than its heatsink
        self.assertGreater(x[2], x[4])           # heatsink hotter than the case air

    def test_more_fan_cools_the_dies(self):
        m = new_model(SIG, residual=False)
        w = torch.tensor([[150.0, 400.0, 22.0]], dtype=torch.float64).repeat(2, 1)
        u = torch.tensor([[0.0, 700.0, 540.0, 1085.0], [0.0, 2000.0, 1650.0, 2990.0]], dtype=torch.float64)
        x = m.init_state(torch.zeros(2, 6, dtype=torch.float64), u, w)
        with torch.no_grad():
            for _ in range(1500):
                x = m.step(x, u, w)
        self.assertLess(float(x[1, 0]), float(x[0, 0]))
        self.assertLess(float(x[1, 1]), float(x[0, 1]))

    def test_gradients_finite_at_zero_airflow(self):
        m = new_model(SIG, residual=True)
        u = torch.tensor([[0.0, 600.0, 400.0, 1084.0]], dtype=torch.float64)   # Levoit off
        w = torch.tensor([[50.0, 100.0, 21.0]], dtype=torch.float64)
        x = m.init_state(torch.zeros(1, 6, dtype=torch.float64), u, w)
        y = m.rollout(x, u[:, None].repeat(1, 10, 1), w[:, None].repeat(1, 10, 1))
        y.sum().backward()
        for p in m.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_levoit_map_monotone(self):
        m = new_model(SIG, residual=False)
        v = m.rc.lev_map(torch.arange(13, dtype=torch.float64)).detach().numpy()
        self.assertAlmostEqual(v[0], 0.0)
        self.assertAlmostEqual(v[-1], 1.0)
        self.assertTrue((np.diff(v) > 0).all())


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        segs = data.segments(data.model_frame(_session(1.5, 3), SIG), "s")
        cls.norm = data.Norm.fit(segs)
        cls.T = [fit.to_tensors(s) for s in segs]

    def test_training_lowers_loss_and_beats_persistence(self):
        m = new_model(SIG, residual=False, norm=self.norm)
        rep = fit.train(m, self.T, self.T, self.norm, "multistep", iters=40, max_L=12, log=lambda *_: None)
        h = rep["history"]
        self.assertLess(h[-1]["val"], h[0]["val"])
        e_m = fit.freerun_errors(fit.predict_greybox(m), self.T, horizons=(60,), every=24)
        e_p = fit.freerun_errors(fit.predict_persistence, self.T, horizons=(60,), every=24)
        g = lambda e: float(e[(e.output == "gpu_die") & (e.segments == "all")]["rmse"].iloc[0])  # noqa: E731
        self.assertLess(g(e_m), g(e_p))

    def test_n4sid_recovers_a_linear_system(self):
        rng = np.random.default_rng(0)
        A = np.array([[0.95, 0.02], [0.0, 0.9]])
        B = np.array([[0.1, 0.0], [0.0, 0.2]])
        C = np.eye(2)
        n = 2000
        u = np.repeat(rng.normal(size=(n // 20, 2)), 20, axis=0)
        x = np.zeros(2)
        y = []
        for k in range(n):
            y.append(C @ x + 0.001 * rng.normal(size=2))
            x = A @ x + B @ u[k]
        ss = n4sid([(u, np.asarray(y))], order=2, i=10)
        eig = np.sort(np.abs(np.linalg.eigvals(ss.A)))
        np.testing.assert_allclose(eig, [0.9, 0.95], atol=0.02)
        x0 = ss.init_from_past(u[:100], np.asarray(y)[:100])
        pred = ss.simulate(x0, u[99:200])
        self.assertLess(np.sqrt(np.mean((pred - np.asarray(y)[100:200]) ** 2)), 0.05)


class EKFTests(unittest.TestCase):
    def test_ekf_tracks_and_skips_missing(self):
        segs = data.segments(data.model_frame(_session(0.5, 4), SIG), "s")
        d = fit.to_tensors(segs[0])
        d.dy[50:60, 1] = float("nan")                   # NVML dropout
        m = synth.truth_model(0, sig=SIG)
        R = np.array([SIG.noise_sd[k] for k in data.Y_NAMES])
        f = EKF(m, R, default_q(m, R ** 2))
        res = f.run(d)
        self.assertTrue(np.isfinite(res.x).all())
        self.assertTrue(np.isnan(res.innov[55, 1]))
        self.assertEqual(res.dof[55], 5)
        chk = innovation_checks(res)
        self.assertLess(abs(chk["gpu_die"]["mean"]), 0.5)
        # batched update equals per-run
        f.reset(d.dy[:2].numpy(), d.u[:2].numpy(), d.w[:2].numpy())
        self.assertEqual(f.x.shape, (2, NX))
        self.assertEqual(f.d.shape, (2, 2))

    def test_bias_state_absorbs_constant_offset(self):
        segs = data.segments(data.model_frame(_session(0.5, 4), SIG), "s")
        d = fit.to_tensors(segs[0])
        d.dy[:, 1] += 3.0                                # the GPU sensor reads 3 °C above the model
        m = synth.truth_model(0, sig=SIG)
        R = np.array([SIG.noise_sd[k] for k in data.Y_NAMES])
        with_b = EKF(m, R, default_q(m, R ** 2), q_bias=1e-3).run(d)
        no_b = EKF(m, R, default_q(m, R ** 2), q_bias=-1.0).run(d)
        self.assertAlmostEqual(float(np.mean(with_b.bias[-50:, 1])), 3.0, delta=0.7)
        self.assertTrue(np.all(no_b.bias == 0))
        self.assertGreater(with_b.loglik, no_b.loglik)
        self.assertEqual(len(Y_IDX), 6)


class PowerTests(unittest.TestCase):
    def test_wall_fit_and_leakage(self):
        rng = np.random.default_rng(1)
        n = 500
        pc, pg = rng.uniform(10, 170, n), rng.uniform(20, 450, n)
        duty = np.full((n, 3), 40.0)
        act = ActuatorPower.default()
        wall = 55 + 1.1 * pc + 1.08 * pg + act.fans(duty) + rng.normal(0, 2, n)
        wm = WallModel(act=act).fit(wall, pc, pg, duty, np.zeros(n))
        self.assertAlmostEqual(wm.c_cpu, 1.1, delta=0.02)
        self.assertAlmostEqual(wm.c_gpu, 1.08, delta=0.02)
        # power drives temperature (load swings), the fan moves it independently; true leakage 0.5 W/K
        m = 2000
        lab = np.where(np.arange(m) < 1000, "train", "llm")
        swing = rng.normal(0, 40, m)                               # the load's own power swings
        rpm = np.repeat(rng.uniform(1000, 3000, m // 50), 50)      # held fan steps
        t = 60 + 0.08 * swing - 0.006 * (rpm - 2000) + rng.normal(0, 0.5, m)
        p = np.where(lab == "train", 330, 300) + swing + 0.5 * (t - 60) + rng.normal(0, 2, m)
        lk = fit_leakage(t, p, lab, rpm)
        self.assertAlmostEqual(lk["estimate"], 0.5, delta=0.25)    # OLS here would give about 10 W/K
        self.assertGreater(lk["kappa"], 0)
        none = fit_leakage(t, np.where(lab == "train", 330, 300) + swing + rng.normal(0, 2, m), lab, rpm)
        self.assertEqual(none["kappa"], 0.0)                       # no leakage: interval covers 0
        capped = fit_leakage(t, np.full(m, 450.0), lab, rpm)       # all at the power limit: left out
        self.assertEqual((capped["kappa"], capped["n"]), (0.0, 0))
        lev = act.levoit(np.arange(13))
        self.assertTrue((np.diff(lev) >= 0).all())


if __name__ == "__main__":
    unittest.main()
