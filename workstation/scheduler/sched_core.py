"""Pure logic for the excitation scheduler: config, the random actuator processes and payloads.

No MQTT, clock or file access here, so it can be unit-tested on any machine
(tests/test_sched_core.py). The runner is excite.py.

Design (docs/Workload-Aware Cooling — Technical Design.md, "Actuator excitation"):

- Four actuators, each an independent random process: the Levoit level (0-12) and the chassis,
  CPU-cooler and GPU fan offsets (points above each fan's flat floor, from {0, 10, ..., 70}).
- Each actuator holds its value for its own random time (2-10 min), then steps to a different
  value drawn uniformly from the others. Switching times are independent, so the inputs are not
  correlated with each other.
- A regime process on top: about 20% of the time is stock-only (Levoit off, all offsets 0). Stock
  periods last stock_hold_*; excited periods are drawn so the long-run stock share is
  stock_fraction. The actuator clocks keep running through a stock period; when it ends, each
  actuator resumes whatever its own process holds at that moment.

Everything is driven by an injected random.Random and an explicit `now` (Unix seconds), so a
seed reproduces a schedule exactly.
"""
from __future__ import annotations

import random
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "telemetry"))
from hwinfo_core import MqttConfig  # noqa: E402

MODE = "excitation"
TOPIC_FANS = "cooling/fans/cmd"
TOPIC_LEVOIT = "cooling/levoit/cmd"
TOPIC_STATE = "cooling/jobs/excitation"
FANS = ("chassis", "cpu", "gpu")
ACTUATORS = ("levoit",) + FANS


# --- config -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ExcitationConfig:
    levoit_levels: tuple[int, ...] = tuple(range(13))           # 0 = off, 1-12
    offsets: tuple[int, ...] = (0, 10, 20, 30, 40, 50, 60, 70)  # points above the floor
    hold_min_s: float = 120.0
    hold_max_s: float = 600.0
    stock_fraction: float = 0.2
    stock_hold_min_s: float = 120.0
    stock_hold_max_s: float = 600.0
    start_stock: bool = True        # begin with a stock period: a clean baseline at session start
    fan_refresh_s: float = 5.0      # the FanControl plugin falls back to full cooling after 15 s
    levoit_refresh_s: float = 60.0  # re-assert the Levoit target (missed command, remote used)
    state_refresh_s: float = 5.0
    cmd_expiry_s: int = 15          # MQTT 5 message expiry on actuator commands
    on_exit_levoit: int = -1        # -1 = release to manual, 0 = off

    def __post_init__(self) -> None:
        object.__setattr__(self, "levoit_levels", tuple(int(v) for v in self.levoit_levels))
        object.__setattr__(self, "offsets", tuple(int(v) for v in self.offsets))
        if len(set(self.levoit_levels)) < 2 or len(set(self.offsets)) < 2:
            raise ValueError("levoit_levels and offsets need at least two distinct values")
        if any(not 0 <= v <= 12 for v in self.levoit_levels):
            raise ValueError("levoit_levels must be within 0-12")
        if any(not 0 <= v <= 100 for v in self.offsets):
            raise ValueError("offsets must be within 0-100 points (never below the floor)")
        if 0 in (self.hold_min_s, self.stock_hold_min_s) or self.hold_min_s > self.hold_max_s \
                or self.stock_hold_min_s > self.stock_hold_max_s:
            raise ValueError("hold ranges must be positive with min <= max")
        if not 0 <= self.stock_fraction < 1:
            raise ValueError("stock_fraction must be in [0, 1)")
        if self.on_exit_levoit not in (-1, 0):
            raise ValueError("on_exit_levoit must be -1 (release) or 0 (off)")

    @property
    def excited_mean_s(self) -> float:
        """Mean excited period that makes stock periods stock_fraction of the time."""
        stock_mean = (self.stock_hold_min_s + self.stock_hold_max_s) / 2
        f = self.stock_fraction
        return stock_mean * (1 - f) / f if f > 0 else float("inf")


@dataclass(frozen=True)
class SchedulerConfig:
    excitation: ExcitationConfig = field(default_factory=ExcitationConfig)
    mqtt: MqttConfig = field(default_factory=lambda: MqttConfig(client_id="ws-scheduler"))


def load_config(path: str | Path) -> SchedulerConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    mqtt = {"client_id": "ws-scheduler", **raw.get("mqtt", {})}
    return SchedulerConfig(
        excitation=ExcitationConfig(**raw.get("excitation", {})),
        mqtt=MqttConfig(**mqtt),
    )


# --- processes ----------------------------------------------------------------------------------

@dataclass
class ActuatorProcess:
    """Piecewise-constant random value: holds for U(hold_min, hold_max), then moves to another value."""
    name: str
    values: tuple[int, ...]
    hold_min_s: float
    hold_max_s: float
    value: int = 0
    next_switch: float = 0.0
    switches: int = 0

    def start(self, rng: random.Random, now: float) -> None:
        self.value = rng.choice(self.values)
        self.next_switch = now + rng.uniform(self.hold_min_s, self.hold_max_s)

    def advance(self, rng: random.Random, now: float) -> bool:
        """Apply every switch due by `now`; True if the value changed."""
        old = self.value
        while now >= self.next_switch:
            self.value = rng.choice([v for v in self.values if v != self.value])
            self.next_switch += rng.uniform(self.hold_min_s, self.hold_max_s)
            self.switches += 1
        return self.value != old


@dataclass(frozen=True)
class Setpoint:
    """What to command now. Fields are 0 during a stock period."""
    levoit: int
    chassis: int
    cpu: int
    gpu: int
    stock: bool
    changed: frozenset[str] = frozenset()   # outputs (and "stock") that differ from the last step

    def as_dict(self) -> dict[str, int]:
        return {"levoit": self.levoit, "chassis": self.chassis, "cpu": self.cpu, "gpu": self.gpu,
                "stock": int(self.stock)}


class Excitation:
    """The four actuator processes plus the stock/excited regime. Call step(now) with rising now."""

    def __init__(self, cfg: ExcitationConfig, rng: random.Random, now: float):
        self.cfg = cfg
        self.rng = rng
        self.procs = {
            "levoit": ActuatorProcess("levoit", cfg.levoit_levels, cfg.hold_min_s, cfg.hold_max_s),
            **{n: ActuatorProcess(n, cfg.offsets, cfg.hold_min_s, cfg.hold_max_s) for n in FANS},
        }
        for p in self.procs.values():
            p.start(rng, now)
        self.stock = cfg.start_stock and cfg.stock_fraction > 0
        self.regime_end = now + self._regime_length()
        self.last: Setpoint | None = None

    def _regime_length(self) -> float:
        c = self.cfg
        if self.stock:
            return self.rng.uniform(c.stock_hold_min_s, c.stock_hold_max_s)
        if c.stock_fraction == 0:
            return float("inf")
        m = c.excited_mean_s
        return self.rng.uniform(0.5 * m, 1.5 * m)

    def step(self, now: float) -> Setpoint:
        for p in self.procs.values():
            p.advance(self.rng, now)
        while now >= self.regime_end:
            self.stock = not self.stock
            self.regime_end += self._regime_length()
        if self.stock:
            vals = dict.fromkeys(ACTUATORS, 0)
        else:
            vals = {n: p.value for n, p in self.procs.items()}
        sp = Setpoint(**vals, stock=self.stock)
        prev = self.last.as_dict() if self.last else {}
        changed = frozenset(k for k, v in sp.as_dict().items() if prev.get(k) != v)
        sp = Setpoint(**vals, stock=self.stock, changed=changed)
        self.last = sp
        return sp


# --- payloads (hub payload rule: ts, seq, numeric fields; `mode` is the only string) -----------

def fans_cmd(ts: float, seq: int, sp: Setpoint, mode: str = MODE) -> dict:
    """cooling/fans/cmd, as the FanControl plugin's OffsetCore.TryApply expects."""
    return {"ts": round(ts, 3), "seq": seq, "mode": mode,
            "chassis": sp.chassis, "cpu": sp.cpu, "gpu": sp.gpu}


def fans_zero(ts: float, seq: int, mode: str = MODE) -> dict:
    return {"ts": round(ts, 3), "seq": seq, "mode": mode, "chassis": 0, "cpu": 0, "gpu": 0}


def levoit_cmd(ts: float, seq: int, level: int, mode: str = MODE) -> dict:
    """cooling/levoit/cmd, as the ESP32 firmware expects (level 0 = off, 1-12, -1 = release)."""
    if not -1 <= level <= 12:
        raise ValueError(f"Levoit level {level} out of range")
    # The firmware drops a command whose ts is more than 15 s from its clock; whole seconds suffice.
    return {"ts": round(ts, 3), "seq": seq, "mode": mode, "level": int(level)}


def excite_state(ts: float, seq: int, sp: Setpoint, seed: int) -> dict:
    """cooling/jobs/excitation: the commanded schedule, stored as measurement jobs/excitation."""
    return {"ts": round(ts, 3), "seq": seq, "mode": MODE, **sp.as_dict(), "seed": seed}


# --- offline plan / summary ---------------------------------------------------------------------

def simulate(cfg: ExcitationConfig, seed: int, hours: float, t0: float = 0.0,
             dt: float = 1.0) -> list[Setpoint]:
    ex = Excitation(cfg, random.Random(seed), t0)
    n = int(hours * 3600 / dt)
    return [ex.step(t0 + i * dt) for i in range(n)]


def _corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5


def summarise(sps: list[Setpoint], dt: float = 1.0) -> dict:
    """Stock share, per-actuator mean hold and value histogram, pairwise correlations."""
    out: dict = {"duration_h": len(sps) * dt / 3600,
                 "stock_fraction": sum(s.stock for s in sps) / max(len(sps), 1)}
    holds: dict[str, list[float]] = {}
    hist: dict[str, dict[int, int]] = {}
    excited = [s for s in sps if not s.stock]
    for a in ACTUATORS:
        # Hold lengths of the excited signal (stock periods cut holds, so these are lower bounds).
        runs, cur = [], 1
        series = [getattr(s, a) for s in excited]
        for prev, nxt in zip(series, series[1:]):
            if nxt == prev:
                cur += 1
            else:
                runs.append(cur * dt)
                cur = 1
        holds[a] = runs
        hist[a] = {}
        for v in series:
            hist[a][v] = hist[a].get(v, 0) + 1
    out["mean_hold_min"] = {a: (sum(r) / len(r) / 60 if r else float("nan")) for a, r in holds.items()}
    out["histogram"] = hist
    pairs = [(a, b) for i, a in enumerate(ACTUATORS) for b in ACTUATORS[i + 1:]]
    out["corr_all"] = {f"{a}~{b}": _corr([getattr(s, a) for s in sps], [getattr(s, b) for s in sps])
                       for a, b in pairs}
    out["corr_excited"] = {f"{a}~{b}": _corr([getattr(s, a) for s in excited],
                                             [getattr(s, b) for s in excited]) for a, b in pairs}
    return out
