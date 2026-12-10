"""MPC with the cross-entropy method on the learned model (design: "MPC controller").

Every 5 s: the EKF updates the state estimate; CEM searches move-blocked plans (6 segments x 4
actuators: Levoit level, chassis / CPU-cooler / GPU offsets) over a 60-step horizon; the first
move is applied. Objective per step k:

    lambda_E c_k P_wall Ts + sum_i lambda_T,i max(0, T_i - T_ref_i)^2 + lambda_D |du|^2 + rho s^2

with s the excess over the hard limits (a heavily weighted slack). Constraints by construction:
the Levoit is an integer 0-12 that changes only at segment boundaries and not within its 30 s
dwell; offsets are integers in [0, offset_max] that ramp at most offset_rate points per step
toward their segment's target; no fan goes below its floor (offsets >= 0; FanControl enforces it
too). Wall power uses the fitted wall model, the commissioning power map for fans and Levoit and
a GPU leakage term. Solving is batched over B independent runs (the simulator) and pinned to
`threads` CPU threads. On a deadline miss the previous plan, shifted one step, is applied.

levoit=False (C7, fans-only): the Levoit is held at 0 in every plan, so CEM searches the three fan
offsets only; it measures what the Levoit adds on top of the fans.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from model.bundle import Bundle, clone_model
from model.data import Y_NAMES
from model.ekf import build as build_ekf

from ..core import FANS, Action, Controller, ControllerConfig, FanMap, Obs
from .forecast import Forecaster


def _interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    t = ((x - x0) / (x1 - x0)).clamp(0, 1)
    return y0 + t * (y1 - y0)


class Planner:
    def __init__(self, bundle: Bundle, cfg: ControllerConfig, levoit: bool = True):
        self.cfg = cfg
        self.levoit = levoit
        self.m = cfg.mpc
        self.lim = cfg.limits
        self.sig = bundle.sig
        self.wall = bundle.wall
        model = clone_model(bundle, substeps=self.m.substeps)
        model.load_state_dict(bundle.model.state_dict())
        model.eval()
        self.model = model
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a, float), dtype=torch.float64)  # noqa: E731
        self.floor = t([bundle.sig.fans[f].floor for f in FANS])
        self.duty_rpm = [(t(bundle.sig.fans[f].duty_rpm[:, 0]), t(bundle.sig.fans[f].duty_rpm[:, 1])) for f in FANS]
        act = bundle.wall.act
        self.fan_pw = [(t(act.fan_duty[f]), t(act.fan_w[f])) for f in FANS]
        self.lev_pw = t(act.levoit_w)
        self.G = self.m.segments
        self.seg_len = int(np.ceil(self.m.horizon / self.G))

    # -- plan -> per-step actions and cost ----------------------------------------------------------
    def rollout_cost(self, params: torch.Tensor, x0: torch.Tensor, amb: torch.Tensor, p_fc: torch.Tensor,
                     c: torch.Tensor, cur_lev: torch.Tensor, cur_off: torch.Tensor, dwell_ok: torch.Tensor,
                     t_gpu0: torch.Tensor, bias: torch.Tensor | None = None):
        """params (B, S, G, 4) continuous; returns cost (B, S) and the integer plans (B, S, G, 4).
        bias (B, 2): the EKF's die biases, added to the predicted die temperatures (offset-free)."""
        m = self.m
        B, S, G, _ = params.shape
        lev = params[..., 0].clamp(0, 12).round()
        if not self.levoit:
            lev = torch.zeros_like(lev)
        off = params[..., 1:].clamp(0, m.offset_max).round()
        lev0 = torch.where(dwell_ok[:, None], lev[:, :, 0], cur_lev[:, None].to(lev.dtype))
        lev = torch.cat([lev0[..., None], lev[:, :, 1:]], dim=-1)
        plans = torch.cat([lev[..., None], off], dim=-1)
        x = x0[:, None].expand(B, S, -1).reshape(B * S, -1)
        ambf = amb[:, None].expand(B, S).reshape(-1)
        bias = torch.zeros(B, 2, dtype=torch.float64) if bias is None else bias
        bf = bias[:, None].expand(B, S, 2).reshape(B * S, 2)
        prev_off = cur_off[:, None].expand(B, S, 3).reshape(B * S, 3)
        prev_lev = cur_lev[:, None].expand(B, S).reshape(-1).to(torch.float64)
        levf = lev.reshape(B * S, G)
        offf = off.reshape(B * S, G, 3)
        P = self.model.params_now()
        cost = torch.zeros(B * S, dtype=torch.float64)
        Ts = self.sig.period_s
        for k in range(m.horizon):
            g = min(k // self.seg_len, G - 1)
            lv = levf[:, g]
            target = offf[:, g]
            o = prev_off + (target - prev_off).clamp(-m.offset_rate, m.offset_rate)
            duty = torch.minimum(torch.full_like(o, 100.0), self.floor + o)
            rpm = torch.stack([_interp(duty[:, j], *self.duty_rpm[j]) for j in range(3)], dim=-1)
            u = torch.cat([lv[:, None], rpm], dim=-1)
            pk = p_fc[:, k][:, None].expand(B, S, 2).reshape(B * S, 2)
            w = torch.cat([pk, ambf[:, None]], dim=-1)
            x = self.model.step(x, u, w, P)
            tc = x[:, 0] + ambf + bf[:, 0]
            tg = x[:, 1] + ambf + bf[:, 1]
            # leakage above leak_from_c only, relative to now (as the simulator's plant): at idle
            # (GPU 36 °C) cooling saves nothing, so it cannot pay for GPU fans (rig dry run, 9 Dec 2026)
            t0f = t_gpu0[:, None].expand(B, S).reshape(-1)
            leak = self.wall.kappa_gpu * ((tg - self.wall.leak_from_c).clamp(min=0)
                                          - (t0f - self.wall.leak_from_c).clamp(min=0))
            fan_w = sum(_interp(duty[:, j], *self.fan_pw[j]) for j in range(3))
            p_wall = (self.wall.c0 + self.wall.c_cpu * pk[:, 0] + self.wall.c_gpu * (pk[:, 1] + leak)
                      + fan_w + self.lev_pw[lv.long().clamp(0, 12)])
            ck = c[:, k][:, None].expand(B, S).reshape(-1)
            e = m.lambda_e * ck * p_wall * Ts
            tp = (m.lambda_t_cpu * (tc - self.lim.cpu_ref).clamp(min=0) ** 2
                  + m.lambda_t * (tg - self.lim.gpu_ref).clamp(min=0) ** 2)
            sl = m.rho * ((tc - self.lim.cpu_max).clamp(min=0) ** 2 + (tg - self.lim.gpu_max).clamp(min=0) ** 2)
            du = m.lambda_d * (((lv - prev_lev) / 12) ** 2 + (((o - prev_off) / m.offset_max) ** 2).sum(-1))
            du = du + m.lambda_lev_switch * (lv != prev_lev).to(du.dtype)
            cost = cost + e + tp + sl + du
            prev_off, prev_lev = o, lv
        return cost.reshape(B, S), plans

    def solve(self, x0, amb, p_fc, c, cur: Action, dwell_ok, t_gpu0, mu=None, seed=None, bias=None):
        """Returns (best integer plans (B, G, 4), their cost (B,), next warm start mean (B, G, 4))."""
        m = self.m
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        x0, amb, p_fc, c, t_gpu0 = t(x0), t(amb), t(p_fc), t(c), t(t_gpu0)
        bias = None if bias is None else t(bias)
        cur_lev, cur_off = t(cur.levoit), t(cur.offsets)
        dwell_ok = torch.as_tensor(np.asarray(dwell_ok, bool))
        B, G = len(x0), self.G
        hold = torch.cat([cur_lev[:, None, None].expand(B, G, 1), cur_off[:, None].expand(B, G, 3)], dim=-1)
        mu = hold.clone() if mu is None else t(mu)
        sd = torch.tensor([3.0 if self.levoit else 0.0, 20.0, 20.0, 20.0], dtype=torch.float64).expand(B, G, 4).clone()
        gen = torch.Generator().manual_seed(int(seed) if seed is not None else int(time.time_ns() % 2**31))
        n_elite = max(2, int(round(m.elite_frac * m.samples)))
        best_cost = torch.full((B,), float("inf"), dtype=torch.float64)
        best_plan = hold.clone()
        with torch.no_grad():
            for _ in range(m.iterations):
                eps = torch.randn((B, m.samples, G, 4), generator=gen, dtype=torch.float64)
                smp = mu[:, None] + sd[:, None] * eps
                smp[:, 0] = mu
                smp[:, 1] = hold
                cost, plans = self.rollout_cost(smp, x0, amb, p_fc, c, cur_lev, cur_off, dwell_ok, t_gpu0, bias)
                idx = torch.argsort(cost, dim=1)[:, :n_elite]
                el = torch.gather(plans, 1, idx[:, :, None, None].expand(B, n_elite, G, 4))
                mu = el.mean(1)
                sd = el.std(1).clamp(min=torch.tensor([0.5 if self.levoit else 0.0, 2.0, 2.0, 2.0], dtype=torch.float64))
                c0 = cost.gather(1, idx[:, :1])[:, 0]
                better = c0 < best_cost
                best_cost = torch.where(better, c0, best_cost)
                best_plan = torch.where(better[:, None, None], el[:, 0], best_plan)
        return best_plan.numpy(), best_cost.numpy(), mu.numpy()

    def first_move(self, plan: np.ndarray, cur: Action) -> Action:
        lev = plan[:, 0, 0].astype(int)
        off = cur.offsets + np.clip(plan[:, 0, 1:] - cur.offsets, -self.m.offset_rate, self.m.offset_rate)
        return Action(lev, np.round(off), np.zeros(len(lev), bool))

    def predict(self, x0, amb, p_fc, plan: np.ndarray, cur: Action, bias=None) -> np.ndarray:
        """Predicted (N, B, 2) CPU and GPU die temperatures along a plan (for logging)."""
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        B = len(x0)
        off = np.zeros((B, 2)) if bias is None else np.asarray(bias, float)
        x = t(x0)
        prev = t(cur.offsets)
        out = []
        with torch.no_grad():
            for k in range(self.m.horizon):
                g = min(k // self.seg_len, self.G - 1)
                o = prev + (t(plan[:, g, 1:]) - prev).clamp(-self.m.offset_rate, self.m.offset_rate)
                duty = torch.minimum(torch.full_like(o, 100.0), self.floor + o)
                rpm = torch.stack([_interp(duty[:, j], *self.duty_rpm[j]) for j in range(3)], dim=-1)
                u = torch.cat([t(plan[:, g, :1]), rpm], dim=-1)
                w = torch.cat([t(p_fc[:, k]), t(amb)[:, None]], dim=-1)
                x = self.model.step(x, u, w)
                out.append((x[:, :2] + t(amb)[:, None]).numpy() + off)
                prev = o
        return np.asarray(out).reshape(self.m.horizon, B, 2)


class MPCController(Controller):
    """C3 reactive, C4 forecast, C5 oracle (simulation only), C6 forecast + carbon weighting,
    C7 forecast with the Levoit held off (fans only; simulation only)."""

    NAMES = {("reactive", False, True): "C3", ("forecast", False, True): "C4", ("oracle", False, True): "C5",
             ("forecast", True, True): "C6", ("forecast", False, False): "C7"}

    def __init__(self, bundle: Bundle, cfg: ControllerConfig, mode: str = "reactive", carbon: bool = False,
                 profiles=None, seed: int | None = 0, levoit: bool = True):
        self.bundle, self.cfg = bundle, cfg
        self.uses_levoit = levoit
        self.planner = Planner(bundle, cfg, levoit)
        self.fc = Forecaster(mode, profiles, cfg.forecast.smoothing_alpha, bundle.sig.period_s)
        self.carbon = carbon
        self.name = self.NAMES.get((mode, carbon, levoit), f"MPC-{mode}")
        self.ekf = build_ekf(bundle)
        self.fanmap = FanMap(bundle.sig)
        self.seed = seed
        self.solve_s: list[float] = []
        self.misses = 0
        self._info: dict = {}

    def reset(self, obs: Obs) -> None:
        B = obs.B
        dy = obs.y - obs.w[:, 2:3]
        self.ekf.reset(dy, obs.u, obs.w)
        self.prev_obs = obs
        self.applied = Action.make(B)
        self.since_lev = np.full(B, self.cfg.mpc.levoit_dwell_steps)
        self.mu = None
        self.plan = None
        self.k = 0

    def act(self, obs: Obs) -> Action:
        if self.k > 0:
            # inputs measured during the block just ended drive the step into it (model.fit.to_tensors)
            self.ekf.predict(obs.u, obs.w)
            self.ekf.update(obs.y - obs.w[:, 2:3])
        self.k += 1
        self.prev_obs = obs
        N = self.cfg.mpc.horizon
        p_fc = self.fc(obs, N)
        c = obs.carbon if (self.carbon and obs.carbon is not None) else np.ones((obs.B, N))
        torch.set_num_threads(self.cfg.mpc.threads)
        t0 = time.perf_counter()
        dwell_ok = self.since_lev >= self.cfg.mpc.levoit_dwell_steps
        seed = None if self.seed is None else self.seed + self.k
        plan, cost, mu = self.planner.solve(self.ekf.x, obs.w[:, 2], p_fc, c, self.applied, dwell_ok,
                                            obs.y[:, 1], self.mu, seed, bias=self.ekf.d)
        dt = time.perf_counter() - t0
        # Batched (simulation): wall time per run is not meaningful; solve time is benchmarked live
        # (B = 1, python -m controller.bench). Live: a late plan is discarded for the previous one.
        self.solve_s.append(dt if obs.B == 1 else dt / obs.B)
        if obs.B == 1 and dt > self.cfg.mpc.deadline_s and self.plan is not None:
            self.misses += 1
            plan = self.plan
        self.plan, self.mu = plan, mu
        a = self.planner.first_move(plan, self.applied)
        changed = a.levoit != self.applied.levoit
        self.since_lev = np.where(changed, 0, self.since_lev + 1)
        self.applied = a.copy()
        self._info = {"cost": cost.tolist(), "solve_s": dt, "plan0": plan[:, 0].tolist(),
                      "x_hat": self.ekf.x.tolist(), "bias": self.ekf.d.tolist(), "p_fc_mean": p_fc.mean(1).tolist()}
        return a

    def note_applied(self, a: Action) -> None:
        """The action actually sent (after the shield), so rates and dwell count from it."""
        changed = a.levoit != self.applied.levoit
        self.since_lev = np.where(changed, 0, self.since_lev)
        self.applied = a.copy()

    def info(self) -> dict:
        return self._info

    def solve_stats(self) -> dict:
        s = np.asarray(self.solve_s)
        if not len(s):
            return {}
        return {"p50_s": float(np.percentile(s, 50)), "p99_s": float(np.percentile(s, 99)),
                "max_s": float(s.max()), "misses": int(self.misses), "steps": int(len(s))}


__all__ = ["Planner", "MPCController", "Y_NAMES"]
