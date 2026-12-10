"""Closed-loop metrics (design: "Metrics"), fixed before any results.

Primary, in this order (design, fixed at commissioning on 8 Dec 2026): GPU thermal-throttle time
and throughput (work units per second of load: frames, images, tokens); then energy per unit of
work from both plugs over the trace window (J per frame / image / token / point), stated with its
smallest detectable effect (PRIMARY, JPU_MDE_REL). CPU throttle time is reported but not
controlled: under all-core load the CPU throttles at TjMax whatever the cooling. Secondary: thermal (peak, time above T_ref, degree-seconds above
the limit), energy (Wh, gCO2), actuation effort (mean duty and RPM per fan, Levoit level, switch
counts), controller cost (solve time, misses, shield activations). Per-event metrics come from the
trace's load events, so two repeats give several events per controller and trace.

Works on simulator logs (evaluation.sim.RunLog) and on hardware runs (a per-step DataFrame with
the same column names; evaluation.hw).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from controller.core import FANS, Limits

PRIMARY = ["throttle_gpu_s", "work_rate", "j_per_unit"]
# Smallest detectable relative change in J per unit on hardware: about 2x the pilot's run-to-run
# SD (FurMark 0.026 J/frame on 0.78, 3.3 %; Cinebench 0.011 J/point on 0.42, 2.6 %).
JPU_MDE_REL = 0.06


def run_metrics(df: pd.DataFrame, lim: Limits, period_s: float = 5.0) -> dict:
    """df: one run, one row per 5 s step with t_cpu_die, t_gpu_die, p_wall, p_lev, work, label,
    duty_<fan>, rpm_<fan> (optional), levoit, ci (optional), thr_gpu, thr_cpu (optional)."""
    dt = period_s
    e_ws = float(df["p_wall"].sum() * dt)
    e_lev = float(df["p_lev"].sum() * dt)
    e = e_ws + e_lev
    work = float(df["work"].sum()) if "work" in df else float("nan")
    tc, tg = df["t_cpu_die"].to_numpy(float), df["t_gpu_die"].to_numpy(float)
    thr_gpu = df["thr_gpu"].to_numpy(float) if "thr_gpu" in df else (tg >= 84.0).astype(float)
    thr_cpu = df["thr_cpu"].to_numpy(float) if "thr_cpu" in df else (tc >= 100.0).astype(float)
    out = {
        "energy_wh": e / 3600, "energy_ws_wh": e_ws / 3600, "energy_levoit_wh": e_lev / 3600,
        "work_units": work, "j_per_unit": e / work if work and np.isfinite(work) and work > 0 else float("nan"),
        "work_rate": _work_rate(df, work, dt),
        "throttle_s": float((np.nan_to_num(thr_gpu) > 0).sum() * dt + (np.nan_to_num(thr_cpu) > 0).sum() * dt),
        "throttle_gpu_s": float((np.nan_to_num(thr_gpu) > 0).sum() * dt),
        "throttle_cpu_s": float((np.nan_to_num(thr_cpu) > 0).sum() * dt),
        "peak_cpu_c": float(np.nanmax(tc)), "peak_gpu_c": float(np.nanmax(tg)),
        "above_ref_s": float(((tc > lim.cpu_ref) | (tg > lim.gpu_ref)).sum() * dt),
        "degsec_above_limit": float((np.clip(tc - lim.cpu_max, 0, None) + np.clip(tg - lim.gpu_max, 0, None)).sum() * dt),
        "levoit_mean": float(df["levoit"].mean()),
        "levoit_switches": int((df["levoit"].diff().fillna(0) != 0).sum()),
        "amb_mean_c": float(df["amb"].mean()) if "amb" in df else float("nan"),
    }
    for f in FANS:
        if f"duty_{f}" in df:
            out[f"duty_{f}_mean"] = float(df[f"duty_{f}"].mean())
            out[f"duty_{f}_switches"] = int((df[f"duty_{f}"].diff().fillna(0).abs() > 0.5).sum())
        if f"rpm_{f}" in df:
            out[f"rpm_{f}_mean"] = float(df[f"rpm_{f}"].mean())
    out["fan_duty_mean"] = float(np.mean([out.get(f"duty_{f}_mean", np.nan) for f in FANS]))
    if "ci" in df:
        out["gco2"] = float((df["p_wall"] + df["p_lev"]).mul(df["ci"]).sum() * dt / 3.6e6)
        out["gco2_per_unit"] = out["gco2"] / work if work and work > 0 else float("nan")
    return out


def _work_rate(df: pd.DataFrame, work: float, dt: float) -> float:
    """Work units per second of load (steps whose label is not idle)."""
    if not np.isfinite(work) or "label" not in df:
        return float("nan")
    lab = df["label"].fillna("").astype(str)
    load_s = float(((lab != "") & (lab != "idle")).sum() * dt)
    return work / load_s if load_s > 0 else float("nan")


def event_metrics(df: pd.DataFrame, period_s: float = 5.0, tail_s: float = 60.0) -> pd.DataFrame:
    """Per load event (a run of the same non-idle label) plus the tail_s after it: energy per unit,
    peaks and throttle time."""
    lab = df["label"].to_numpy()
    rows = []
    i, n = 0, len(df)
    k = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        if lab[i] and lab[i] != "idle":
            end = min(n, j + int(tail_s / period_s))
            w = df.iloc[i:end]
            work = float(df["work"].iloc[i:j].sum()) if "work" in df else float("nan")
            e = float((w["p_wall"] + w["p_lev"]).sum() * period_s)
            rows.append({"event": k, "label": lab[i], "start_s": i * period_s, "dur_s": (j - i) * period_s,
                         "energy_j": e, "work_units": work, "j_per_unit": e / work if work > 0 else float("nan"),
                         "peak_cpu_c": float(w["t_cpu_die"].max()), "peak_gpu_c": float(w["t_gpu_die"].max())})
            k += 1
        i = j
    return pd.DataFrame(rows)


def paired(runs: pd.DataFrame, baseline: str = "C0", keys=("trace", "seed"), metrics=None,
           n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired differences against the baseline controller on the same (trace, seed), with mean,
    relative change and a bootstrap 95 % CI of the mean difference."""
    metrics = metrics or [*PRIMARY, "energy_wh", "throttle_s", "throttle_cpu_s", "peak_gpu_c", "peak_cpu_c", "above_ref_s",
                          "fan_duty_mean", "levoit_mean", "gco2"]
    rng = np.random.default_rng(seed)
    base = runs[runs["controller"] == baseline].set_index(list(keys))
    out = []
    for (ctrl, trace), g in runs[runs["controller"] != baseline].groupby(["controller", "trace"]):
        g = g.set_index(list(keys))
        common = g.index.intersection(base.index)
        for m in metrics:
            if m not in g or m not in base:
                continue
            d = (g.loc[common, m] - base.loc[common, m]).to_numpy(float)
            d = d[np.isfinite(d)]
            if not len(d):
                continue
            bm = base.loc[common, m].to_numpy(float)
            boots = rng.choice(d, (n_boot, len(d))).mean(1) if len(d) > 1 else np.array([d.mean()])
            out.append({"controller": ctrl, "trace": trace, "metric": m, "n": len(d), "mean_diff": float(d.mean()),
                        "rel_change": float(d.mean() / np.nanmean(bm)) if np.nanmean(bm) else float("nan"),
                        "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5)),
                        "baseline_mean": float(np.nanmean(bm))})
    return pd.DataFrame(out)
