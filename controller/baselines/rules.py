"""Baseline controllers (design: "Evaluation protocol", Controllers table).

C0  Stock configuration (FanControl's stock curves), Levoit off.
C1  Stock configuration, Levoit fixed at maximum.
C2  Experiment configuration, rule-based PI: the hottest die's excess over its T_ref drives one
    shared fan offset and the Levoit level, with the same rate and dwell limits as the MPC.
"""
from __future__ import annotations

import numpy as np

from ..core import Action, Controller, Limits, Obs, RuleConfig


class StockController(Controller):
    """C0 (levoit = 0) and C1 (levoit = 12). On hardware the fans follow FanControl's Stock
    configuration, which the operator loads; the controller only holds the Levoit."""
    uses_experiment_config = False

    def __init__(self, levoit: int = 0):
        self.levoit = int(levoit)
        self.name = "C0" if levoit == 0 else "C1"

    def act(self, obs: Obs) -> Action:
        return Action.make(obs.B, self.levoit, (0, 0, 0), stock=True)


class RuleController(Controller):
    name = "C2"

    def __init__(self, limits: Limits, cfg: RuleConfig, offset_max: float = 70, offset_rate: float = 10,
                 dwell_steps: int = 6):
        self.lim, self.cfg = limits, cfg
        self.offset_max, self.offset_rate, self.dwell = offset_max, offset_rate, dwell_steps
        self.integ = np.zeros(1)
        self.prev: Action | None = None
        self.since_lev = np.zeros(1, int)
        self.last_u = np.zeros(1)

    def reset(self, obs: Obs) -> None:
        B = obs.B
        self.integ = np.zeros(B)
        self.prev = Action.make(B)
        self.since_lev = np.full(B, self.dwell)
        self.last_u = np.zeros(B)

    def act(self, obs: Obs) -> Action:
        if self.prev is None or len(self.prev.levoit) != obs.B:
            self.reset(obs)
        e = np.fmax(obs.y[:, 0] - self.lim.cpu_ref, obs.y[:, 1] - self.lim.gpu_ref)
        e = np.nan_to_num(e, nan=0.0)
        c = self.cfg
        u_raw = c.kp * e + c.ki * (self.integ + e)
        # anti-windup: integrate only while the output is not saturated in the direction of e
        sat_hi, sat_lo = u_raw >= 1, u_raw <= 0
        grow = ~((sat_hi & (e > 0)) | (sat_lo & (e < 0)))
        self.integ = np.where(grow, self.integ + e, self.integ)
        u = np.clip(c.kp * e + c.ki * self.integ, 0, 1)
        self.last_u = u
        step = c.offset_step
        target = np.round(u * self.offset_max / step) * step
        prev = self.prev.offsets[:, 0]
        off = prev + np.clip(target - prev, -self.offset_rate, self.offset_rate)
        lev_target = np.round(u * 12).astype(int)
        change = (lev_target != self.prev.levoit) & (self.since_lev >= self.dwell)
        lev = np.where(change, lev_target, self.prev.levoit)
        self.since_lev = np.where(change, 0, self.since_lev + 1)
        a = Action(lev, np.repeat(off[:, None], 3, axis=1), np.zeros(obs.B, bool))
        self.prev = a.copy()
        return a

    def info(self) -> dict:
        return {"u": self.last_u.tolist()}
