"""A fake hub for running the API without InfluxDB or Mosquitto (app.py --fake, and the tests).

FakeHub is both the store and the publisher: it makes up smooth readings for the sources the
control panel shows (a 20 min load cycle), and an announced job is kept and read back by GET /api/jobs.
Nothing here is data.
"""
from __future__ import annotations

import math
import threading
import time

import api_core as core


def _load(t: float) -> float:
    """0..1 load, a 20 min cycle with a flat idle half."""
    return max(0.0, math.sin(2 * math.pi * t / 1200))


SIGNALS = {
    ("ws", "hwinfo"): {"t_cpu_pkg": lambda t: 38 + 45 * _load(t), "p_cpu_pkg_w": lambda t: 12 + 150 * _load(t),
                       "t_gpu": lambda t: 34 + 40 * _load(t + 60), "p_gpu_w": lambda t: 20 + 380 * _load(t + 60),
                       "rpm_chassis": lambda t: 700 + 900 * _load(t)},
    ("ws", "nvml"): {"t_gpu": lambda t: 34 + 40 * _load(t + 60), "p_gpu_w": lambda t: 20 + 380 * _load(t + 60)},
    ("sensors", "array"): {"t_amb": lambda t: 21 + 0.5 * math.sin(2 * math.pi * t / 86400),
                           "t_top_front": lambda t: 24 + 9 * _load(t - 120),
                           "t_top_back": lambda t: 24 + 8 * _load(t - 120)},
    ("power", "workstation"): {"p_w": lambda t: 70 + 560 * _load(t)},
    ("power", "levoit"): {"p_w": lambda t: 2 + 20 * _load(t - 30)},
    ("levoit", "state"): {"level": lambda t: round(12 * _load(t - 30))},
    ("fans", "state"): {"chassis": lambda t: round(30 * _load(t)), "cpu": lambda t: round(20 * _load(t)),
                        "gpu": lambda t: round(25 * _load(t + 60)), "stale": lambda t: 0},
    ("ext", "weather"): {"t_out_c": lambda t: 7.5},
    ("ext", "carbon"): {"ci_region_forecast": lambda t: 180.0, "ci_forecast": lambda t: 170.0},
    ("controller", "state"): {"mode": lambda t: "C4", "levoit": lambda t: round(12 * _load(t)),
                              "off_chassis": lambda t: 30 * _load(t), "off_cpu": lambda t: 20 * _load(t),
                              "off_gpu": lambda t: 25 * _load(t + 60), "shield": lambda t: 0, "missing": lambda t: 0,
                              "solve_ms": lambda t: 410.0, "cost": lambda t: 1.7, "p_fc_cpu": lambda t: 12 + 150 * _load(t + 300),
                              "p_fc_gpu": lambda t: 20 + 380 * _load(t + 360), "xhat_hs_cpu": lambda t: 18 * _load(t),
                              "seq": lambda t: int(t / 5)},
}
AGE_S = {("ext", "weather"): 400.0, ("ext", "carbon"): 900.0, ("controller", "state"): 2.0}


class FakeHub:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.lock = threading.Lock()
        t = clock()
        self.published: list[tuple[str, dict]] = [
            (core.ANNOUNCE_TOPIC, core.announce(t - 3000, 1, 1, "train", t - 2880, 1200, 0)),
            (core.ANNOUNCE_TOPIC, core.announce(t - 2880, 2, 1, "train", t - 2880, 1200, 1)),
            (core.ANNOUNCE_TOPIC, core.announce(t - 1680, 3, 1, "train", t - 2880, 1200, 2)),
        ]

    def ping(self) -> bool:
        return True

    def publish(self, topic: str, payload: dict) -> None:
        with self.lock:
            self.published.append((topic, dict(payload)))

    def query(self, q: core.Query) -> list[core.Rec]:
        now = self.clock()
        fields = set(q.fields)
        out: list[core.Rec] = []
        if q.kind == "raw":
            with self.lock:
                msgs = [p for topic, p in self.published if topic == core.ANNOUNCE_TOPIC]
            for p in msgs:
                if ("jobs", "announce") in q.sources and q.start <= p["ts"] <= q.stop:
                    out += [core.Rec("jobs", "announce", k, p["ts"], v) for k, v in p.items() if k != "ts"]
            return out
        for (m, d) in q.sources:
            for f, fn in SIGNALS.get((m, d), {}).items():
                if fields and (m, d, f) not in fields:
                    continue
                if q.kind == "last":
                    ts = min(q.stop, now) - AGE_S.get((m, d), 1.0)
                    if ts >= q.start:
                        out.append(core.Rec(m, d, f, ts, fn(ts)))
                elif q.kind == "window":
                    v0 = fn(0)
                    if isinstance(v0, str):
                        continue
                    t = q.start - q.start % q.every_s
                    while t < min(q.stop, now):
                        if t >= q.start:
                            out.append(core.Rec(m, d, f, t, float(fn(t + q.every_s / 2))))
                        t += q.every_s
        return out
