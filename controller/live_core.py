"""Pure logic for the live controller: 1 Hz MQTT messages -> 5 s blocks -> model signals; jobs
announced through the hook; carbon weighting; command payloads. No network here (tests cover it).

Blocks are built the same way as processing/blocks5s.py: epoch-aligned 5 s blocks, samples
snapped to their whole second, the array with any firmware offsets undone and the versioned
offsets file subtracted, so the controller sees exactly what the model was trained on.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from model.data import U_NAMES, W_NAMES, Y_NAMES, Signals, model_frame

from .core import Action, Job

TOPIC_SOURCE = {
    "cooling/sensors/array": "sensors_array",
    "cooling/sensors/meta": "sensors_meta",
    "cooling/ws/hwinfo": "ws_hwinfo",
    "cooling/ws/nvml": "ws_nvml",
    "cooling/power/workstation": "power_workstation",
    "cooling/power/levoit": "power_levoit",
    "cooling/levoit/state": "levoit_state",
    "cooling/fans/state": "fans_state",
}
SKIP_FIELDS = {"ts", "seq"}
MODE = "controller"


def block_of(ts: float, period_s: float = 5.0) -> float:
    """Start of the epoch-aligned block of a sample, after snapping to the whole second."""
    return math.floor(round(ts) / period_s) * period_s


class BlockAccumulator:
    def __init__(self, period_s: float = 5.0, offsets: dict[str, float] | None = None):
        self.period_s = period_s
        self.offsets = offsets or {}           # t_<key> -> offset (processing/sensor_offsets.toml)
        self.fw_offsets: dict[str, float] = {}  # off_<key> from cooling/sensors/meta
        self.sums: dict[float, dict[str, list[float]]] = {}
        self.counts: dict[float, dict[str, int]] = {}

    def add(self, topic: str, msg: dict) -> None:
        src = TOPIC_SOURCE.get(topic)
        if src is None or "ts" not in msg:
            return
        if src == "sensors_meta":
            self.fw_offsets = {k[4:]: float(v) for k, v in msg.items() if k.startswith("off_") and _num(v)}
            return
        b = block_of(float(msg["ts"]), self.period_s)
        s = self.sums.setdefault(b, {})
        c = self.counts.setdefault(b, {})
        c[src] = c.get(src, 0) + 1
        for k, v in msg.items():
            if k in SKIP_FIELDS or not _num(v):
                continue
            x = float(v)
            if src == "sensors_array" and k.startswith("t_"):
                x = x - self.fw_offsets.get(k[2:], 0.0) - self.offsets.get(k, 0.0)
            s.setdefault(f"{src}.{k}", []).append(x)

    def pop(self, block_start: float) -> dict:
        """Means for one block (and drop it and anything older)."""
        s = self.sums.get(block_start, {})
        row = {k: float(np.mean(v)) for k, v in s.items()}
        row.update({f"{src}.samples": n for src, n in self.counts.get(block_start, {}).items()})
        for b in [b for b in self.sums if b <= block_start]:
            self.sums.pop(b, None)
            self.counts.pop(b, None)
        return row


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def signals_from_block(row: dict, sig: Signals) -> dict:
    """One block row -> y (6), u (4), w (3) arrays and extras, via model.data.model_frame."""
    f = model_frame(pd.DataFrame([row]), sig)
    return {"y": f[list(Y_NAMES)].to_numpy(float)[0], "u": f[list(U_NAMES)].to_numpy(float)[0],
            "w": f[list(W_NAMES)].to_numpy(float)[0], "extra": f.iloc[0].to_dict()}


class Hold:
    """Last valid value per channel, so one missing block does not stop the controller (the EKF
    skips missing measurements; inputs and disturbances are held, up to max_age blocks)."""

    def __init__(self, n: int, max_age: int = 6):
        self.v = np.full(n, np.nan)
        self.age = np.full(n, 10 ** 6)
        self.max_age = max_age

    def update(self, x: np.ndarray) -> np.ndarray:
        ok = np.isfinite(x)
        self.v = np.where(ok, x, self.v)
        self.age = np.where(ok, 0, self.age + 1)
        return np.where(self.age <= self.max_age, self.v, np.nan)


@dataclass
class JobBook:
    """Jobs announced on cooling/jobs/announce: {"ts", "seq", "job_id", "class", "start_ts",
    "duration_s", "event"}; event 0 = announced, 1 = started (start_ts = now), 2 = ended."""
    jobs: dict[int, Job] = field(default_factory=dict)

    def add(self, msg: dict) -> None:
        try:
            jid = int(msg["job_id"])
        except (KeyError, TypeError, ValueError):
            return
        ev = int(msg.get("event", 0))
        if ev == 2:
            j = self.jobs.get(jid)
            if j is not None:
                j.duration_s = max(0.0, float(msg.get("ts", j.start_ts)) - j.start_ts)
            return
        cls = str(msg.get("class", ""))
        start = float(msg.get("start_ts", msg.get("ts", 0)))
        dur = float(msg.get("duration_s", 600))
        self.jobs[jid] = Job(cls, start, dur, str(jid))

    def active(self, now: float) -> list[Job]:
        for jid in [k for k, j in self.jobs.items() if j.start_ts + j.duration_s < now - 3600]:
            self.jobs.pop(jid)
        return [j for j in self.jobs.values() if j.start_ts + j.duration_s > now]


class CarbonWeight:
    """c_k = latest grid intensity / median of the last 24 h received (1 until there is history)."""

    def __init__(self):
        self.hist: deque[tuple[float, float]] = deque()

    def add(self, ts: float, intensity: float) -> None:
        self.hist.append((ts, intensity))
        while self.hist and self.hist[0][0] < ts - 86400:
            self.hist.popleft()

    def weight(self) -> float:
        if len(self.hist) < 2:
            return 1.0
        med = float(np.median([v for _, v in self.hist]))
        return self.hist[-1][1] / med if med > 0 else 1.0


def carbon_value(msg: dict) -> float | None:
    """cooling/ext/carbon (hub/pollers/ext_core.py): London region first, then national."""
    for k in ("ci_region_forecast", "ci_actual", "ci_forecast"):
        v = msg.get(k)
        if _num(v):
            return float(v)
    return None


def fans_cmd(ts: float, seq: int, a: Action, i: int = 0) -> dict:
    o = a.offsets[i]
    return {"ts": round(ts, 3), "seq": seq, "mode": MODE,
            "chassis": int(round(o[0])), "cpu": int(round(o[1])), "gpu": int(round(o[2]))}


def levoit_cmd(ts: float, seq: int, level: int) -> dict:
    if not -1 <= level <= 12:
        raise ValueError(f"Levoit level {level} out of range")
    return {"ts": round(ts, 3), "seq": seq, "mode": MODE, "level": int(level)}


def state_msg(ts: float, seq: int, name: str, a: Action, info: dict, shield_active: bool, solve_s: float | None,
              x_hat: np.ndarray | None, missing: list[str]) -> dict:
    """cooling/controller/state: numeric fields only (Telegraf stores `mode` as the one string)."""
    m = {"ts": round(ts, 3), "seq": seq, "mode": name, "levoit": int(a.levoit[0]),
         "off_chassis": float(a.offsets[0, 0]), "off_cpu": float(a.offsets[0, 1]), "off_gpu": float(a.offsets[0, 2]),
         "shield": int(shield_active), "missing": len(missing)}
    if solve_s is not None:
        m["solve_ms"] = round(solve_s * 1000, 1)
    if "cost" in info and info["cost"]:
        m["cost"] = float(info["cost"][0])
    if x_hat is not None:
        for k, j in (("hs_cpu", 2), ("hs_gpu", 3), ("air_cpu", 4), ("air_gpu", 5), ("q_lev", 10)):
            m[f"xhat_{k}"] = round(float(x_hat[j]), 3)
    if info.get("bias"):
        m["bias_cpu"] = round(float(info["bias"][0][0]), 3)
        m["bias_gpu"] = round(float(info["bias"][0][1]), 3)
    if "p_fc_mean" in info:
        m["p_fc_cpu"] = round(float(info["p_fc_mean"][0][0]), 1)
        m["p_fc_gpu"] = round(float(info["p_fc_mean"][0][1]), 1)
    return m
