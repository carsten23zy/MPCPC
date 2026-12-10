"""Shared controller types: configuration, actions, observations, fan maps, the controller
interface. Everything is batched over B independent runs (the simulator runs many in lockstep;
the live controller uses B = 1)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "controller" / "config.toml"
FANS = ("chassis", "cpu", "gpu")


@dataclass
class Limits:
    cpu_max: float = 100.0
    gpu_max: float = 84.0
    cpu_ref: float = 85.0
    gpu_ref: float = 78.0


@dataclass
class MPCConfig:
    horizon: int = 60
    segments: int = 6
    samples: int = 256
    iterations: int = 4
    elite_frac: float = 0.10
    substeps: int = 2
    offset_max: float = 70
    offset_rate: float = 10
    levoit_dwell_steps: int = 6
    lambda_e: float = 0.001
    lambda_t: float = 1.0
    lambda_t_cpu: float = 0.1
    lambda_d: float = 2.0
    lambda_lev_switch: float = 0.0   # fixed cost per Levoit level change (on top of lambda_d)
    rho: float = 100.0
    deadline_s: float = 5.0
    threads: int = 1


@dataclass
class RuleConfig:
    kp: float = 0.08
    ki: float = 0.004
    offset_step: int = 10


@dataclass
class ShieldConfig:
    margin_c: float = 3.0
    release_c: float = 2.0
    release_steps: int = 6


@dataclass
class ForecastConfig:
    smoothing_alpha: float = 0.3
    smoothing_window: int = 12
    profiles: str = "model/runs/main/job_profiles.json"


@dataclass
class ControllerConfig:
    limits: Limits = field(default_factory=Limits)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    rule: RuleConfig = field(default_factory=RuleConfig)
    shield: ShieldConfig = field(default_factory=ShieldConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    model_run: str = "main"
    raw: dict = field(default_factory=dict)


def load_config(path: str | Path = CONFIG) -> ControllerConfig:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    return ControllerConfig(Limits(**d.get("limits", {})), MPCConfig(**d.get("mpc", {})),
                            RuleConfig(**d.get("rule", {})), ShieldConfig(**d.get("shield", {})),
                            ForecastConfig(**d.get("forecast", {})), d.get("model", {}).get("run", "main"), d)


@dataclass
class Action:
    """Batched actions: levoit (B,) int 0-12; offsets (B, 3) points above each fan's floor.
    stock (B,) bool: fans on FanControl's Stock configuration (C0, C1), offsets then ignored."""
    levoit: np.ndarray
    offsets: np.ndarray
    stock: np.ndarray

    @staticmethod
    def make(B: int, levoit=0, offsets=(0, 0, 0), stock=False) -> "Action":
        return Action(np.full(B, int(levoit)), np.tile(np.asarray(offsets, float), (B, 1)), np.full(B, bool(stock)))

    def copy(self) -> "Action":
        return Action(self.levoit.copy(), self.offsets.copy(), self.stock.copy())

    def vector(self) -> np.ndarray:
        return np.column_stack([self.levoit, self.offsets])


@dataclass
class Job:
    """An announced job (cooling/jobs/announce): class, start, expected duration (s)."""
    cls: str
    start_ts: float
    duration_s: float = 600.0
    job_id: str = ""


@dataclass
class Obs:
    """What a controller sees at a 5 s step, batched over B runs.
    y: (B, 6) measured cpu_die, gpu_die, exh, port, stbd, lev (°C, NaN = missing)
    u: (B, 4) measured Levoit level and fan RPM (chassis, cpu, gpu)
    w: (B, 3) CPU and GPU power (W), room ambient (°C)
    p_hist: (B, k, 2) the last k blocks of CPU and GPU power, oldest first
    jobs: per run, the announced jobs known now
    p_future: (B, N, 2) true future power (oracle, simulation only), else None
    carbon: (B, N) energy weight c_k over the horizon, else None (= 1)."""
    t: float
    y: np.ndarray
    u: np.ndarray
    w: np.ndarray
    p_hist: np.ndarray
    jobs: list[list[Job]]
    p_future: np.ndarray | None = None
    carbon: np.ndarray | None = None

    @property
    def B(self) -> int:
        return len(self.y)


class FanMap:
    """Commanded duty -> RPM per fan (FanControl's own calibration, model/signals.toml)."""

    def __init__(self, sig):
        self.floor = np.array([sig.fans[f].floor for f in FANS])
        self.tables = [sig.fans[f].duty_rpm for f in FANS]

    def duty(self, offsets: np.ndarray) -> np.ndarray:
        return np.minimum(100.0, self.floor + np.asarray(offsets, float))

    def rpm(self, duty: np.ndarray) -> np.ndarray:
        d = np.asarray(duty, float)
        return np.stack([np.interp(d[..., i], t[:, 0], t[:, 1]) for i, t in enumerate(self.tables)], axis=-1)


def stock_duty(sig, t_cpu: np.ndarray, t_gpu: np.ndarray) -> np.ndarray:
    """Duty of each fan on the Stock configuration (C0): FanControl's curves."""
    src = {"cpu_die": np.asarray(t_cpu, float), "gpu_die": np.asarray(t_gpu, float)}
    out = []
    for f in FANS:
        c = sig.stock[f]
        pts = c["points"]
        out.append(np.interp(src[c["source"]], pts[:, 0], pts[:, 1]))
    return np.stack(out, axis=-1)


class Controller:
    """Interface: reset(obs) once, then act(obs) -> Action every 5 s; info() for logging."""
    name = "controller"
    uses_experiment_config = True
    uses_levoit = True           # False: the Levoit stays off, the shield included (C7)

    def reset(self, obs: Obs) -> None:
        pass

    def act(self, obs: Obs) -> Action:
        raise NotImplementedError

    def info(self) -> dict:
        return {}
