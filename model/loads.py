"""Workload power profiles and a throughput model, for the simulator and synthetic data.

Profiles give CPU package and GPU board power per 5 s block for each workload class of the
scheduler (idle, cinebench, furmark, train, sevenzip, llm). Defaults are rough figures for this rig
(i5-13600K, RTX 4090 at its 450 W limit); `profiles_from_blocks` replaces them with the medians and
spreads measured in the excitation sessions.

Throughput: work units per second at nominal clocks, scaled by a clock factor that falls with die
temperature (GPU Boost bins; the CPU near TjMax) and drops further when a thermal throttle flag
would be set. The GPU slope and throttle factor are fitted to the commissioning pilot by
`python -m model.clock_fit` (commissioning/results/work_model.json, loaded by WorkModel.load); the
CPU's stay assumptions, stated in the report: under all-core load the CPU throttles almost all the
time at TjMax, so there is no unthrottled reference to fit against.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Profile:
    cpu_w: float
    cpu_sd: float
    gpu_w: float
    gpu_sd: float
    pattern: str = "steady"        # steady | cinebench | sevenzip | llm | train
    unit: str = ""
    rate: float = 0.0              # work units per second at nominal clocks
    bound: str = "none"            # which die's clock sets throughput: cpu | gpu | none


DEFAULT_PROFILES: dict[str, Profile] = {
    "idle": Profile(12, 3, 25, 3, "steady"),
    "cinebench": Profile(165, 5, 30, 3, "cinebench", "point", 490.0, "cpu"),
    "furmark": Profile(25, 4, 440, 6, "steady", "frame", 300.0, "gpu"),
    "train": Profile(55, 10, 340, 25, "train", "image", 1400.0, "gpu"),
    "sevenzip": Profile(130, 30, 25, 3, "sevenzip", "MIPS", 140000.0, "cpu"),
    # llama-bench -p 8192 -n 32 -r 20 (T4 from 9 Dec 2026, rig check t4check2): ~24 s runs at the GPU's
    # 450 W limit with a dip to ~240 W between runs (model reload); 5 s means GPU 385 W, CPU 128 W;
    # 164480 tokens per 23.8 s run, 6900 tokens/s (prompt processing dominates). Was 260 W / 35 W / 130 tok/s.
    "llm": Profile(135, 10, 425, 15, "llm", "token", 6900.0, "gpu"),
}


def power_sequence(label: str, n: int, rng: np.random.Generator, period_s: float = 5.0,
                   profiles: dict[str, Profile] | None = None) -> np.ndarray:
    """(n, 2) CPU and GPU power for n blocks of a workload."""
    pr = (profiles or DEFAULT_PROFILES).get(label, DEFAULT_PROFILES["idle"])
    cpu = pr.cpu_w + pr.cpu_sd * rng.standard_normal(n)
    gpu = pr.gpu_w + pr.gpu_sd * rng.standard_normal(n)
    k = np.arange(n)
    if pr.pattern == "cinebench":          # a ~1 s gap between ~49 s runs, partly in one block
        gap = (k * period_s) % 50 < period_s
        cpu = np.where(gap, 0.8 * cpu, cpu)
    elif pr.pattern == "sevenzip":         # ~21 s passes: compress (high) then decompress (lower)
        phase = ((k * period_s) % 21) < 12
        cpu = np.where(phase, cpu + 25, cpu - 30)
    elif pr.pattern == "train":            # dataloader stalls every ~30 s
        stall = (k * period_s) % 30 < period_s
        gpu = np.where(stall, 0.7 * gpu, gpu)
    elif pr.pattern == "llm":              # llama-bench: ~24 s runs near the power limit, a reload dip between
        dip = (k * period_s) % 24 < period_s
        gpu = np.where(dip, 0.55 * gpu, gpu)
        cpu = np.where(dip, 0.75 * cpu, cpu)
    return np.column_stack([np.clip(cpu, 3, 250), np.clip(gpu, 10, 460)])


WORK_MODEL = Path(__file__).resolve().parents[1] / "commissioning" / "results" / "work_model.json"


@dataclass
class WorkModel:
    """Clock factor vs die temperature (fraction of nominal throughput). Defaults are assumptions;
    WorkModel.load() takes the fitted values from commissioning/results/work_model.json."""
    gpu_knee_c: float = 55.0
    gpu_slope: float = 0.0015       # per K above the knee (Boost bins: ~15 MHz per ~5 K)
    gpu_throttle_c: float = 84.0    # the card's temperature target: Boost trades clocks hard here
    gpu_throttle_factor: float = 0.85
    cpu_knee_c: float = 85.0
    cpu_slope: float = 0.002
    cpu_throttle_c: float = 100.0   # TjMax
    cpu_throttle_factor: float = 0.85

    def factor(self, bound: str, t_cpu: np.ndarray, t_gpu: np.ndarray) -> np.ndarray:
        if bound == "gpu":
            f = 1 - self.gpu_slope * np.clip(t_gpu - self.gpu_knee_c, 0, None)
            return np.where(t_gpu >= self.gpu_throttle_c, f * self.gpu_throttle_factor, f)
        if bound == "cpu":
            f = 1 - self.cpu_slope * np.clip(t_cpu - self.cpu_knee_c, 0, None)
            return np.where(t_cpu >= self.cpu_throttle_c, f * self.cpu_throttle_factor, f)
        return np.ones_like(np.asarray(t_gpu, float))

    @staticmethod
    def load(path: str | Path = WORK_MODEL) -> "WorkModel":
        """Defaults overridden by the fitted values in `path`, if it exists."""
        p = Path(path)
        wm = WorkModel()
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for f in fields(WorkModel):
                v = d.get(f.name)
                if isinstance(v, (int, float)) and np.isfinite(v):
                    setattr(wm, f.name, float(v))
        return wm

    def to_dict(self) -> dict:
        return asdict(self)

    def throttled(self, t_cpu, t_gpu) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(t_cpu) >= self.cpu_throttle_c, np.asarray(t_gpu) >= self.gpu_throttle_c


def profiles_from_blocks(frame: pd.DataFrame, min_blocks: int = 24) -> dict[str, Profile]:
    """Median and spread of CPU and GPU power per workload label from a model frame
    (model.data.model_frame); labels with too few blocks keep their defaults."""
    out = {k: Profile(**v.__dict__) for k, v in DEFAULT_PROFILES.items()}
    for lab, g in frame.groupby("workload"):
        if not lab or len(g) < min_blocks:
            continue
        base = out.get(lab, Profile(0, 0, 0, 0))
        base.cpu_w = float(g["p_cpu"].median()); base.cpu_sd = float(g["p_cpu"].std())
        base.gpu_w = float(g["p_gpu"].median()); base.gpu_sd = float(g["p_gpu"].std())
        out[lab] = base
    return out


def fit_clock_temp(t_gpu: np.ndarray, clk: np.ndarray, knee: float = 55.0) -> float:
    """Relative clock loss per K above the knee, from a GPU-bound block at its power limit."""
    t, c = np.asarray(t_gpu, float), np.asarray(clk, float)
    ok = np.isfinite(t) & np.isfinite(c) & (t > knee) & (c > 0)
    if ok.sum() < 20:
        return float("nan")
    slope, icpt = np.polyfit(t[ok] - knee, c[ok], 1)
    return float(max(0.0, -slope / icpt))
