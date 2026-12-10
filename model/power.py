"""Wall-power model (design: "Structure" and the MPC objective's P_wall).

P_wall = workstation plug (monitor subtracted) + Levoit plug
       = c0 + c_cpu P_cpu + c_gpu P_gpu + P_fans(duty) + P_levoit(level) + leakage

Fan and Levoit power come from the idle power map measured in commissioning
(commissioning/results/power_map.csv), since a few watts of fan power vanish in the noise of a
400-600 W reading. c0, c_cpu, c_gpu (PSU losses and the rest of the system) are a least-squares fit
on logged data. Leakage: at fixed work the GPU draws more when hotter, kappa W per K of die rise
above leak_from_c (60 °C; none at idle), counted from the forecast's starting temperature; it is
the coupling that lets cooling save energy.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
POWER_MAP = REPO / "commissioning" / "results" / "power_map.csv"

# Until the power map exists: the node's own `fan cal` table (firmware/esp32/levoit_codes.txt) for
# the Levoit, interpolated, and a cube law per fan scaled to a few watts at 100 %.
DEFAULT_LEVOIT_W = {0: 0.0, 1: 2.2, 2: 2.8, 6: 6.2, 12: 18.7}
DEFAULT_FAN_W100 = {"chassis": 2.5, "cpu": 2.5, "gpu": 8.0}


@dataclass
class ActuatorPower:
    levoit_w: list[float] = field(default_factory=list)         # 13 values, level 0..12
    fan_duty: dict[str, list[float]] = field(default_factory=dict)   # duty % grid per fan
    fan_w: dict[str, list[float]] = field(default_factory=dict)      # W above the floor duty
    source: str = "default"

    @staticmethod
    def default() -> "ActuatorPower":
        lv = sorted(DEFAULT_LEVOIT_W.items())
        levels = np.arange(13)
        lev = np.interp(levels, [k for k, _ in lv], [v for _, v in lv]).tolist()
        duty = np.linspace(0, 100, 11)
        fw = {n: (p100 * (duty / 100) ** 3).tolist() for n, p100 in DEFAULT_FAN_W100.items()}
        return ActuatorPower(lev, {n: duty.tolist() for n in fw}, fw, "default")

    @staticmethod
    def from_power_map(path: str | Path = POWER_MAP, floors: dict[str, float] | None = None) -> "ActuatorPower":
        """commissioning/results/power_map.csv: rows per step with actuator, level, levoit_w and
        ws_delta_w. Fan levels are offsets above the floor; missing pieces fall back to defaults."""
        ap = ActuatorPower.default()
        p = Path(path)
        if not p.is_file():
            return ap
        tab = pd.read_csv(p)
        floors = floors or {"chassis": 20, "cpu": 20, "gpu": 30}
        lev = tab[tab["actuator"] == "levoit"].groupby("level")["levoit_w"].mean()
        if len(lev):
            base = tab.loc[tab["actuator"] == "baseline", "levoit_w"].mean()
            pts = {0: float(base) if np.isfinite(base) else 0.0, **{int(k): float(v) for k, v in lev.items()}}
            ks = sorted(pts)
            ap.levoit_w = np.interp(np.arange(13), ks, [pts[k] for k in ks]).tolist()
        for fan in ("chassis", "cpu", "gpu"):
            rows = tab[tab["actuator"] == fan]
            if len(rows) >= 2 and "ws_delta_w" in rows:
                g = rows.groupby("level")["ws_delta_w"].mean().sort_index()
                duty = (floors[fan] + g.index.to_numpy(float)).clip(0, 100)
                # monotone, non-negative: the plug cannot resolve less; keep the shape honest
                w = np.maximum.accumulate(np.clip(g.to_numpy(float), 0, None))
                ap.fan_duty[fan] = [0.0, *duty.tolist()] if duty[0] > 0 else duty.tolist()
                ap.fan_w[fan] = [0.0, *w.tolist()] if duty[0] > 0 else w.tolist()
        ap.source = str(p)
        return ap

    def levoit(self, level) -> np.ndarray:
        return np.interp(np.clip(level, 0, 12), np.arange(13), self.levoit_w)

    def fans(self, duty: np.ndarray) -> np.ndarray:
        """duty: (..., 3) chassis, cpu, gpu % -> total fan power (W)."""
        d = np.asarray(duty, float)
        return sum(np.interp(d[..., i], self.fan_duty[n], self.fan_w[n]) for i, n in enumerate(("chassis", "cpu", "gpu")))


@dataclass
class WallModel:
    c0: float = 60.0                # idle rest of system (W at the wall)
    c_cpu: float = 1.12             # 1 / PSU efficiency, and VRM losses
    c_gpu: float = 1.10
    kappa_gpu: float = 0.4          # W per K of GPU die rise at fixed work (leakage)
    leak_from_c: float = 60.0       # ...counted only above this die temperature (none at idle)
    kappa_cpu: float = 0.15
    rmse_w: float = float("nan")
    n: int = 0
    leak_fit: dict = field(default_factory=dict)   # fit_leakage's estimate and interval
    act: ActuatorPower = field(default_factory=ActuatorPower.default)

    def predict(self, p_cpu, p_gpu, duty, level) -> np.ndarray:
        return (self.c0 + self.c_cpu * np.asarray(p_cpu) + self.c_gpu * np.asarray(p_gpu)
                + self.act.fans(duty) + self.act.levoit(level))

    def fit(self, p_wall, p_cpu, p_gpu, duty, level) -> "WallModel":
        """Least squares for c0, c_cpu, c_gpu with fan and Levoit power taken from the map."""
        p_wall, p_cpu, p_gpu = (np.asarray(a, float) for a in (p_wall, p_cpu, p_gpu))
        target = p_wall - self.act.fans(duty)          # the Levoit is on its own plug
        A = np.column_stack([np.ones_like(p_cpu), p_cpu, p_gpu])
        ok = np.isfinite(A).all(1) & np.isfinite(target)
        if ok.sum() < 10:
            return self
        coef, *_ = np.linalg.lstsq(A[ok], target[ok], rcond=None)
        self.c0, self.c_cpu, self.c_gpu = (float(c) for c in coef)
        self.rmse_w = float(np.sqrt(np.mean((A[ok] @ coef - target[ok]) ** 2)))
        self.n = int(ok.sum())
        return self

    def leak_gpu(self, t_gpu):
        """GPU leakage power (W) at die temperature t_gpu (°C): kappa_gpu above leak_from_c."""
        return self.kappa_gpu * np.clip(np.asarray(t_gpu, float) - self.leak_from_c, 0, None)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict) -> "WallModel":
        d = dict(d)
        act = ActuatorPower(**d.pop("act"))
        return WallModel(**d, act=act)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "WallModel":
        return WallModel.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_leakage(t_die: np.ndarray, p: np.ndarray, labels: np.ndarray, fan_rpm: np.ndarray,
                p_limit: float = 440.0, block: int = 60, n_boot: int = 300, seed: int = 0) -> dict:
    """GPU leakage (W per K of die temperature at fixed work), instrumented by the GPU fan.

    Within a workload, power and die temperature are correlated mostly because power drives
    temperature, so an OLS slope of power on temperature (used until 9 Dec 2026: 1.75 W/K on
    fit3's training split, 4.8 W/K on both sessions) measures that, not leakage. The excitation
    sets the GPU fan independently of the load, so the fan moves die temperature exogenously:
    kappa = cov(P, rpm) / cov(T, rpm), centred per label. Blocks at the power limit are left out
    (there the card holds board power and trades clocks instead, which the work model covers), and
    idle (no load to leak at). A 90 % block-bootstrap interval decides: kappa is the estimate if the
    interval lies above 0, else 0. Returns {"kappa", "estimate", "lo", "hi", "n"}."""
    df = pd.DataFrame({"t": t_die, "p": p, "lab": labels, "z": fan_rpm}).dropna()
    df = df[(df["lab"] != "") & (df["lab"] != "idle") & (df["p"] < p_limit)]
    out = {"kappa": 0.0, "estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(len(df))}
    if len(df) < 2 * block:
        return out
    for c in ("t", "p", "z"):
        df[c] = df[c] - df.groupby("lab")[c].transform("mean")
    t, pp, z = (df[c].to_numpy(float) for c in ("t", "p", "z"))

    def iv(ii):
        den = float((z[ii] * t[ii]).sum())
        return float((z[ii] * pp[ii]).sum()) / den if den else float("nan")

    est = iv(np.arange(len(df)))
    rng = np.random.default_rng(seed)
    n = len(df)
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, n // block)
        boots.append(iv(np.concatenate([np.arange(s0, s0 + block) for s0 in starts])))
    lo, hi = np.nanpercentile(boots, [5, 95])
    out.update(estimate=est, lo=float(lo), hi=float(hi), kappa=float(est) if lo > 0 else 0.0)
    return out
