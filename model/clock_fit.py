"""Fit the simulator's GPU throughput model (model.loads.WorkModel) to logged data.

    python -m model.clock_fit data/raw/commissioning/pilot-20261208-043312 [more run folders]

From FurMark loads at the GPU's power limit (board power above --p-min W):
- gpu_slope: relative FPS lost per K of mean GPU temperature over each 60 s FurMark loop
  (jobs.perf against ws.nvml); the slope of clock against temperature is printed as a check.
- gpu_throttle_factor: mean GPU clock with an NVML thermal-throttle reason set, over the mean
  clock without one, both at or above --band-c (so the extra loss is the throttle's, not the
  temperature's).

Writes commissioning/results/work_model.json, which WorkModel.load() and so the simulator use. The
CPU's factors are not fitted: under all-core load the CPU throttles at TjMax almost all the time,
so there is no unthrottled reference at the same load; they stay stated assumptions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .loads import WORK_MODEL, WorkModel, fit_clock_temp

THR_GPU = ("thr_sw_thermal", "thr_hw_thermal", "thr_hw_slowdown")


def _read(folder: Path, name: str) -> pd.DataFrame | None:
    f = folder / f"{name}.parquet"
    if not f.is_file():
        return None
    d = pd.read_parquet(f)
    d["time"] = pd.to_datetime(d["time"], utc=True)
    return d.sort_values("time")


def loop_temps(perf: pd.DataFrame, nvml: pd.DataFrame) -> pd.DataFrame:
    """One row per FurMark loop: FPS and the mean GPU temperature over the loop."""
    f = perf[perf["label"] == "furmark"].dropna(subset=["fps_avg", "run_s"]).copy()
    t = nvml.set_index("time")["t_gpu"]
    f["t_gpu"] = [t[(t.index > r.time - pd.Timedelta(seconds=float(r.run_s))) & (t.index <= r.time)].mean()
                  for r in f.itertuples()]
    return f.dropna(subset=["t_gpu"])


def fit(folders: list[Path], p_min: float = 350.0, band_c: float = 83.0, knee: float = 55.0) -> dict:
    loops, hot = [], []
    for folder in folders:
        nv, perf = _read(folder, "ws.nvml"), _read(folder, "jobs.perf")
        if nv is None:
            continue
        hot.append(nv[nv["p_gpu_w"] > p_min])
        if perf is not None:
            loops.append(loop_temps(perf, nv))
    out: dict = {"source": [str(f) for f in folders], "gpu_knee_c": knee}
    L = pd.concat(loops) if loops else pd.DataFrame()
    if len(L) >= 6 and L["t_gpu"].std() > 1.0:
        s, i = np.polyfit(L["t_gpu"] - knee, L["fps_avg"], 1)
        out["gpu_slope"] = float(max(0.0, -s / i))
        out["fps_loops"] = int(len(L))
        out["fps_t_range_c"] = [float(L["t_gpu"].min()), float(L["t_gpu"].max())]
    H = pd.concat(hot) if hot else pd.DataFrame()
    if len(H):
        out["clock_slope"] = fit_clock_temp(H["t_gpu"].to_numpy(), H["clk_gpu_mhz"].to_numpy(), knee)
        cols = [c for c in THR_GPU if c in H]
        b = H[H["t_gpu"] >= band_c]
        thr = b[cols].fillna(0).gt(0).any(axis=1) if cols else pd.Series(False, index=b.index)
        if thr.sum() >= 10 and (~thr).sum() >= 10:
            out["gpu_throttle_factor"] = float(b.loc[thr, "clk_gpu_mhz"].mean() / b.loc[~thr, "clk_gpu_mhz"].mean())
            out["throttle_samples"] = [int(thr.sum()), int((~thr).sum())]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--p-min", type=float, default=350.0, help="GPU power (W) that counts as power-limited load")
    ap.add_argument("--band-c", type=float, default=83.0, help="temperature band for the throttle comparison")
    ap.add_argument("--out", type=Path, default=WORK_MODEL)
    a = ap.parse_args()
    r = fit(a.folders, a.p_min, a.band_c)
    wm = WorkModel()
    for k in ("gpu_knee_c", "gpu_slope", "gpu_throttle_factor"):
        if k in r:
            setattr(wm, k, r[k])
    res = {**wm.to_dict(), "fit": r,
           "note": "gpu_* fitted (model.clock_fit); cpu_* are assumptions (no unthrottled CPU reference)"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
