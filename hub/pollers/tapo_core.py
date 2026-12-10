"""Pure logic for the Tapo P110 poller: config, payloads and the monitor calibration maths.

No network or MQTT here, so it can be unit-tested on any machine (tests/test_tapo_core.py).

Two plugs are metered:
  levoit       the Levoit tower fan alone                     -> cooling/power/levoit
  workstation  the PC *and* its monitor on one plug           -> cooling/power/workstation

The monitor is not part of the thermal system being modelled, so the workstation payload carries
the raw plug reading (p_plug_w), the monitor estimate that was subtracted (p_monitor_w) and the PC
share (p_w = p_plug_w - p_monitor_w, floored at 0). Keeping the raw reading means the subtraction
can be redone offline if the monitor is recalibrated.
"""
from __future__ import annotations

import math
import statistics
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PLUG_NAMES = ("workstation", "levoit")


@dataclass(frozen=True)
class TapoConfig:
    plugs: dict[str, str]                 # name -> IP address
    monitor_w: float = 0.0                # monitor share of the workstation plug (W)
    monitor_calibrated: str = ""          # free-text provenance of monitor_w
    period_s: float = 1.0
    timeout_s: float = 0.8                # per-request deadline, below the period

    def __post_init__(self) -> None:
        missing = [n for n in PLUG_NAMES if n not in self.plugs]
        if missing:
            raise ValueError(f"config is missing plug(s): {', '.join(missing)}")
        if not (math.isfinite(self.monitor_w) and self.monitor_w >= 0):
            raise ValueError(f"monitor.w must be a finite number >= 0, got {self.monitor_w!r}")
        if not 0 < self.timeout_s < self.period_s:
            raise ValueError("timeout_s must be > 0 and below period_s")


def load_config(path: str | Path) -> TapoConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    plugs = {name: str(p["ip"]) for name, p in raw.get("plugs", {}).items()}
    mon = raw.get("monitor", {})
    return TapoConfig(
        plugs=plugs,
        monitor_w=float(mon.get("w", 0.0)),
        monitor_calibrated=str(mon.get("calibrated", "")),
        period_s=float(raw.get("period_s", 1.0)),
        timeout_s=float(raw.get("timeout_s", 0.8)),
    )


def topic(name: str) -> str:
    """Three-level data topic, per the hub's topic rule."""
    return f"cooling/power/{name}"


@dataclass
class SeqCounter:
    """Per-source message counter (the payload rule's `seq`)."""
    _next: dict[str, int] = field(default_factory=dict)

    def __call__(self, name: str) -> int:
        n = self._next.get(name, 0) + 1
        self._next[name] = n
        return n


def plug_payload(name: str, ts: float, seq: int, power_mw: int, today_wh: int | None,
                 monitor_w: float) -> dict:
    """JSON payload for one reading. power_mw is the plug's reading in milliwatts."""
    plug_w = round(power_mw / 1000.0, 3)
    msg: dict = {"ts": round(ts, 3), "seq": seq}
    if name == "workstation":
        msg["p_plug_w"] = plug_w
        msg["p_monitor_w"] = round(monitor_w, 3)
        msg["p_w"] = round(max(0.0, plug_w - monitor_w), 3)
    else:
        msg["p_w"] = plug_w
    if today_wh is not None:
        msg["e_today_wh"] = today_wh
    return msg


# --- monitor calibration ------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationResult:
    deltas_w: list[float]     # per-cycle (monitor on) - (monitor off), W
    mean_w: float
    sd_w: float               # SD across cycles (0 for a single cycle)
    noise_w: float            # pooled within-window SD: how steady the idle PC was

    def summary(self) -> str:
        per = ", ".join(f"{d:.2f}" for d in self.deltas_w)
        return (f"monitor = {self.mean_w:.2f} W  (SD {self.sd_w:.2f} W over {len(self.deltas_w)} "
                f"cycles: {per}; within-window noise {self.noise_w:.2f} W)")


def settled(samples: list[tuple[float, float]], settle_s: float) -> list[float]:
    """Readings (W) from a window of (t, W) samples, dropping the first settle_s after it starts."""
    if not samples:
        return []
    t0 = samples[0][0]
    return [w for t, w in samples if t - t0 >= settle_s]


def monitor_delta(on_windows: list[list[tuple[float, float]]],
                  off_windows: list[list[tuple[float, float]]],
                  settle_s: float = 8.0) -> CalibrationResult:
    """Monitor power from paired on/off windows recorded on the workstation plug.

    Each cycle's delta is mean(on) - mean(off) of its own pair, so slow drift in the idle PC's
    draw cancels instead of biasing the result. The first settle_s of each window is discarded
    (the P110 reading lags, and the monitor ramps its backlight).
    """
    if len(on_windows) != len(off_windows) or not on_windows:
        raise ValueError("need the same, non-zero number of on and off windows")
    deltas, spreads = [], []
    for on, off in zip(on_windows, off_windows):
        a, b = settled(on, settle_s), settled(off, settle_s)
        if len(a) < 2 or len(b) < 2:
            raise ValueError("a window has fewer than 2 readings after settling; lengthen it")
        deltas.append(statistics.fmean(a) - statistics.fmean(b))
        spreads += [statistics.pvariance(a), statistics.pvariance(b)]
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    return CalibrationResult(deltas, statistics.fmean(deltas), sd,
                             math.sqrt(statistics.fmean(spreads)))
