"""Disturbance forecasts over the MPC horizon (design: "Workload information").

reactive  measured CPU and GPU power held constant (persistence)
forecast  announced jobs (cooling/jobs/announce) feed their class's learned power profile forward;
          before a job starts and after it ends, and for unannounced load, exponential smoothing
          of the last 60 s of power
oracle    the recorded future (simulation only)

Class profiles are learned from history: mean CPU and GPU power against time since the start of
each workload block of that class.

    python -m controller.mpc.forecast data/processed/excite1 data/processed/excite2 --out model/runs/main/job_profiles.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Job, Obs

IDLE = "idle"


class JobProfiles:
    """class -> (k, 2) mean CPU, GPU power per 5 s since the block started."""

    def __init__(self, profiles: dict[str, np.ndarray] | None = None, period_s: float = 5.0):
        self.p = {k: np.asarray(v, float) for k, v in (profiles or {}).items()}
        self.period_s = period_s

    def known(self, cls: str) -> bool:
        return cls in self.p

    def at(self, cls: str, since_start_s: np.ndarray) -> np.ndarray | None:
        prof = self.p.get(cls)
        if prof is None or not len(prof):
            return None
        k = np.clip((np.asarray(since_start_s) // self.period_s).astype(int), 0, len(prof) - 1)
        return prof[k]

    def idle(self) -> np.ndarray | None:
        prof = self.p.get(IDLE)
        return None if prof is None else prof.mean(0)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"period_s": self.period_s, "profiles": {k: v.tolist() for k, v in self.p.items()}}),
                              encoding="utf-8")

    @staticmethod
    def load(path) -> "JobProfiles":
        p = Path(path)
        if not p.is_file():
            return JobProfiles()
        d = json.loads(p.read_text(encoding="utf-8"))
        return JobProfiles(d["profiles"], d.get("period_s", 5.0))

    @staticmethod
    def from_frames(frames: list[pd.DataFrame], period_s: float = 5.0, max_len_s: float = 3600,
                    min_blocks: int = 2) -> "JobProfiles":
        """frames: model frames (model.data.model_frame) with p_cpu, p_gpu and workload."""
        acc: dict[str, list[np.ndarray]] = {}
        for f in frames:
            lab = f["workload"].fillna("").to_numpy()
            p = f[["p_cpu", "p_gpu"]].to_numpy(float)
            i, n = 0, len(f)
            while i < n:
                j = i
                while j < n and lab[j] == lab[i]:
                    j += 1
                if lab[i]:
                    acc.setdefault(lab[i], []).append(p[i: min(j, i + int(max_len_s / period_s))])
                i = j
        out = {}
        for cls, runs in acc.items():
            if len(runs) < min_blocks and cls != IDLE:
                continue
            L = max(len(r) for r in runs)
            stack = np.full((len(runs), L, 2), np.nan)
            for k, r in enumerate(runs):
                stack[k, : len(r)] = r
            prof = np.nanmean(stack, axis=0)
            # smooth the tail where few runs remain
            out[cls] = pd.DataFrame(prof).rolling(3, min_periods=1, center=True).mean().to_numpy()
        return JobProfiles(out, period_s)


def smoothed(p_hist: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential smoothing level of the history (B, k, 2) -> (B, 2)."""
    lvl = p_hist[:, 0].copy()
    for k in range(1, p_hist.shape[1]):
        x = p_hist[:, k]
        lvl = np.where(np.isfinite(x), alpha * x + (1 - alpha) * lvl, lvl)
    return lvl


class Forecaster:
    def __init__(self, mode: str, profiles: JobProfiles | None = None, alpha: float = 0.3,
                 period_s: float = 5.0):
        if mode not in ("reactive", "forecast", "oracle"):
            raise ValueError(mode)
        self.mode = mode
        self.prof = profiles or JobProfiles()
        self.alpha = alpha
        self.period_s = period_s

    def __call__(self, obs: Obs, N: int) -> np.ndarray:
        B = obs.B
        now = obs.w[:, :2]
        if self.mode == "reactive":
            return np.repeat(now[:, None], N, axis=1)
        if self.mode == "oracle":
            if obs.p_future is None:
                raise ValueError("oracle forecast needs obs.p_future (simulation only)")
            f = obs.p_future[:, :N]
            if f.shape[1] < N:
                f = np.concatenate([f, np.repeat(f[:, -1:], N - f.shape[1], axis=1)], axis=1)
            return f
        base = smoothed(obs.p_hist, self.alpha) if obs.p_hist.shape[1] else now
        out = np.repeat(base[:, None], N, axis=1).copy()
        t = obs.t + self.period_s * np.arange(1, N + 1)
        idle = self.prof.idle()
        generic = self._generic()
        for b in range(B):
            for job in obs.jobs[b] if obs.jobs else []:
                end = job.start_ts + job.duration_s
                if end <= obs.t:
                    continue
                inside = (t >= job.start_ts) & (t < end)
                if not inside.any():
                    continue
                prof = self.prof.at(job.cls, t[inside] - job.start_ts)
                if prof is None:
                    prof = generic
                if prof is not None:
                    out[b, inside] = prof
                # after a job ends inside the horizon: back to idle (if the job is still running now)
                after = t >= end
                if after.any() and idle is not None and obs.t >= job.start_ts:
                    out[b, after] = idle
        return out

    def _generic(self) -> np.ndarray | None:
        """An announced job of a class never seen (e.g. the held-out LLM workload): the mean of
        the known non-idle classes' steady power."""
        ps = [v[len(v) // 4:].mean(0) for k, v in self.prof.p.items() if k != IDLE and len(v)]
        return np.mean(ps, axis=0) if ps else None


def main() -> None:
    from model.data import load_signals, model_frame
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sig = load_signals()
    frames = []
    for s in a.sessions:
        p = Path(s)
        f = p / "blocks5s.parquet" if p.is_dir() else p
        mf = model_frame(pd.read_parquet(f), sig)
        mf.loc[mf["workload"] == "llm", "workload"] = ""      # held out: never learned
        frames.append(mf)
    jp = JobProfiles.from_frames(frames, sig.period_s)
    jp.save(a.out)
    for k, v in jp.p.items():
        print(f"{k:10s} {len(v):4d} blocks  mean CPU {v[:, 0].mean():6.1f} W  GPU {v[:, 1].mean():6.1f} W")


if __name__ == "__main__":
    main()
