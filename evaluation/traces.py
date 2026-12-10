"""Test traces (design: "Evaluation protocol", Test traces table). Each is 20 min of repeated load
events, announced through the job hook with a lead time, so metrics can be computed per event.

T1  two FurMark 2 pulses of 5 min with idle between
T2  Cinebench R23, repeated runs (simulation only; appendix)
T3  three PyTorch training jobs of 4 min with idle gaps
T4  llama-bench in a loop: the held-out workload, unseen in training
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model.loads import DEFAULT_PROFILES, Profile, power_sequence


@dataclass(frozen=True)
class Event:
    start_s: float
    dur_s: float
    label: str


@dataclass(frozen=True)
class Trace:
    name: str
    events: tuple[Event, ...]
    length_s: float = 1200.0
    lead_s: float = 120.0          # announcement lead time
    hardware: bool = True

    def labels(self, period_s: float = 5.0) -> np.ndarray:
        n = int(self.length_s / period_s)
        lab = np.array(["idle"] * n, dtype=object)
        for e in self.events:
            a, b = int(e.start_s / period_s), int((e.start_s + e.dur_s) / period_s)
            lab[a:b] = e.label
        return lab

    def power(self, rng: np.random.Generator, period_s: float = 5.0,
              profiles: dict[str, Profile] | None = None) -> np.ndarray:
        """(n, 2) CPU, GPU power; each event drawn fresh (run-to-run variation)."""
        lab = self.labels(period_s)
        p = power_sequence("idle", len(lab), rng, period_s, profiles)
        for e in self.events:
            a, b = int(e.start_s / period_s), int((e.start_s + e.dur_s) / period_s)
            p[a:b] = power_sequence(e.label, b - a, rng, period_s, profiles)
        return p


TRACES = {
    "T1": Trace("T1", (Event(300, 300, "furmark"), Event(900, 300, "furmark"))),
    "T2": Trace("T2", (Event(120, 1080, "cinebench"),), hardware=False),
    "T3": Trace("T3", (Event(120, 240, "train"), Event(540, 240, "train"), Event(960, 240, "train"))),
    "T4": Trace("T4", (Event(120, 420, "llm"), Event(660, 420, "llm"))),
}

UNITS = {k: v.unit for k, v in DEFAULT_PROFILES.items()}
