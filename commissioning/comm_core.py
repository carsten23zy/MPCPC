"""Pure analysis for the commissioning tests (design phase 0). No MQTT, InfluxDB or files here, so
everything is unit-tested on synthetic data (tests/test_comm_core.py). The runners are the other
modules in this folder; they publish markers, export the window with processing/ and call these.

Field names are the ones the publishers send (processing/sources.toml lists the topics):
  sensors_array  t_<key>                         (ESP32, one per sensor)
  ws_hwinfo      t_cpu_pkg, t_cpu_core_max, t_gpu_hotspot, rpm_chassis, rpm_cpu_fan,
                 rpm_gpu_fan, thr_cpu_*          (workstation/config/telemetry.toml)
  ws_nvml        t_gpu, p_gpu_w, clk_gpu_mhz, duty_gpu_fan, thr_sw_thermal, thr_hw_thermal, ...
  power_*        p_w                             (workstation = PC without the monitor)
  fans_state     chassis, cpu, gpu, stale, age   (FanControl plugin, applied offsets)
  levoit_state   level, target, verified         (ESP32)
  jobs_perf      label, run_s, score | frames | images_per_s | mips
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Safety-curve ramp starts and limits (design: MPC controller, Constraints).
CPU_RAMP_C, GPU_RAMP_C = 87.0, 79.0
CPU_LIMIT_C, GPU_LIMIT_C = 90.0, 82.0
CPU_LIMIT_RAISED_C, CPU_TREF_RAISED_C = 95.0, 85.0
GPU_TREF_C, CPU_TREF_C = 75.0, 80.0
GPU_LIMIT_RAISED_C, GPU_TREF_RAISED_C = 84.0, 78.0
# Work unit per perf message, for energy per unit of work (design: Headline metric).
WORK_UNIT = {"cinebench": "score", "furmark": "frames", "train": "images", "sevenzip": None,
             "llm": "tokens"}


def _secs(times: pd.Series) -> np.ndarray:
    return times.astype("int64").to_numpy() / 1e9


def window(df: pd.DataFrame | None, t0, t1) -> pd.DataFrame:
    """Rows of df with t0 <= time < t1 (t0/t1: Timestamps or Unix seconds)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["time"])
    t0 = pd.Timestamp(t0, unit="s", tz="UTC") if not isinstance(t0, pd.Timestamp) else t0
    t1 = pd.Timestamp(t1, unit="s", tz="UTC") if not isinstance(t1, pd.Timestamp) else t1
    return df[(df["time"] >= t0) & (df["time"] < t1)]


# --- 1. sensor offsets and noise (closed box) ---------------------------------------------------

def resolution(x: pd.Series) -> float:
    """Smallest non-zero step between readings: the sensor's effective resolution."""
    d = np.abs(np.diff(x.dropna().to_numpy()))
    d = d[d > 1e-6]
    return float(np.round(d.min(), 4)) if len(d) else float("nan")


def offsets_noise(array: pd.DataFrame, fields: list[str] | None = None) -> pd.DataFrame:
    """Per sensor, over a window where all sensors sit at one temperature: mean, offset from the
    group median of the means, noise SD (of the sensor minus the across-sensor median at each
    second, linearly detrended, so a common room drift does not count as noise), resolution and
    sample count. Input: raw readings (firmware offsets already undone)."""
    fields = fields or sorted(c for c in array.columns if c.startswith("t_"))
    x = array[fields].astype(float)
    means = x.mean()
    med = float(np.median(means))
    common = x.median(axis=1)
    t = _secs(array["time"])
    rows = []
    for f in fields:
        rel = (x[f] - common).to_numpy()
        ok = ~np.isnan(rel)
        if ok.sum() >= 3:
            coef = np.polyfit(t[ok] - t[ok][0], rel[ok], 1)
            resid = rel[ok] - np.polyval(coef, t[ok] - t[ok][0])
            sd = float(np.std(resid, ddof=1))
        else:
            sd = float("nan")
        rows.append({"field": f, "mean": float(means[f]), "offset": float(means[f] - med),
                     "noise_sd": sd, "resolution": resolution(x[f]), "n": int(x[f].notna().sum())})
    return pd.DataFrame(rows)


def drift(array: pd.DataFrame, fields: list[str] | None = None) -> float:
    """How far the room drifted over the window (degC): the group median's mean over the last
    tenth minus over the first tenth (a range would count the sensors' noise as drift)."""
    fields = fields or sorted(c for c in array.columns if c.startswith("t_"))
    m = array[fields].median(axis=1).to_numpy()
    if len(m) < 10:
        return float("nan")
    k = len(m) // 10
    return float(abs(np.nanmean(m[-k:]) - np.nanmean(m[:k])))


# --- 2. sensor lag (step test) ------------------------------------------------------------------

@dataclass
class StepFit:
    field: str
    tau_s: float = float("nan")      # first-order time constant
    delay_s: float = 0.0             # dead time before the response starts
    y0: float = float("nan")
    y_inf: float = float("nan")
    step_c: float = float("nan")     # y_inf - y0
    rmse: float = float("nan")
    ok: bool = False
    note: str = ""


def _fit_tau(t: np.ndarray, y: np.ndarray, tau: float, delay: float):
    """Least squares y0, y_inf for a fixed tau and delay; returns (sse, y0, y_inf)."""
    e = np.where(t < delay, 1.0, np.exp(-(t - delay) / tau))
    A = np.column_stack([e, 1 - e])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float(r @ r), float(coef[0]), float(coef[1])


def fit_first_order(t: np.ndarray, y: np.ndarray, max_delay_s: float = 10.0,
                    tau_range: tuple[float, float] = (0.5, 1200.0)) -> tuple[float, float, float, float, float]:
    """Fit y(t) = y_inf + (y0 - y_inf) exp(-(t - d)/tau) for t >= d (y0 before d), t from the step.
    Grid search over tau (log-spaced) and delay, then golden-section refinement of tau.
    Returns (tau, delay, y0, y_inf, rmse)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    taus = np.geomspace(*tau_range, 80)
    delays = np.arange(0.0, max_delay_s + 0.5, 1.0)
    best = (math.inf, taus[0], 0.0)
    for d in delays:
        for tau in taus:
            sse = _fit_tau(t, y, tau, d)[0]
            if sse < best[0]:
                best = (sse, tau, d)
    _, tau, d = best
    i = int(np.searchsorted(taus, tau))
    lo, hi = taus[max(i - 1, 0)], taus[min(i + 1, len(taus) - 1)]
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(40):
        c1, c2 = b - g * (b - a), a + g * (b - a)
        if _fit_tau(t, y, c1, d)[0] < _fit_tau(t, y, c2, d)[0]:
            b = c2
        else:
            a = c1
    tau = (a + b) / 2
    sse, y0, yinf = _fit_tau(t, y, tau, d)
    return tau, d, y0, yinf, math.sqrt(sse / len(y))


def step_fits(array: pd.DataFrame, t_step: float, fields: list[str] | None = None,
              after_s: float = 300.0, before_s: float = 30.0, min_step_c: float = 0.5) -> list[StepFit]:
    """First-order fit per sensor to the response after the step at t_step (Unix s)."""
    fields = fields or sorted(c for c in array.columns if c.startswith("t_"))
    w = window(array, t_step - before_s, t_step + after_s)
    t = _secs(w["time"]) - t_step
    out = []
    for f in fields:
        y = w[f].to_numpy(float)
        sf = StepFit(f)
        post = t >= 0
        if post.sum() < 20:
            sf.note = "too few samples after the step"
            out.append(sf)
            continue
        tau, d, y0, yinf, rmse = fit_first_order(t[post], y[post])
        sf.tau_s, sf.delay_s, sf.y0, sf.y_inf, sf.step_c, sf.rmse = tau, d, y0, yinf, yinf - y0, rmse
        if abs(sf.step_c) < min_step_c:
            sf.note = f"step only {sf.step_c:+.2f} C: warm the sensors more"
        elif tau >= after_s / 2:
            sf.note = "tau over half the record: record longer"
        else:
            sf.ok = True
        out.append(sf)
    return out


def release_fit(array: pd.DataFrame, field: str, t_release: float, t_end: float, skip_s: float = 5.0,
                min_step_c: float = 1.0) -> StepFit:
    """Finger variant of the lag test: a board warmed by a fingertip, released at t_release, cools
    back to its air. The finger heats the board unevenly through the PCB, so the first skip_s
    seconds fall faster than a first-order response; they are left out of the fit (an exponential's
    time constant does not depend on where it starts). step_c is negative (warm -> air)."""
    sf = StepFit(field)
    if field not in array:
        sf.note = "sensor not in the array"
        return sf
    w = window(array, t_release, t_end)
    t = _secs(w["time"]) - t_release
    y = w[field].to_numpy(float)
    keep = t >= skip_s
    if keep.sum() < 20:
        sf.note = "too few samples after the release"
        return sf
    tau, d, y0, yinf, rmse = fit_first_order(t[keep] - skip_s, y[keep])
    sf.tau_s, sf.delay_s, sf.y0, sf.y_inf, sf.step_c, sf.rmse = tau, d + skip_s, y0, yinf, yinf - y0, rmse
    record = float(t.max())
    if abs(sf.step_c) < min_step_c:
        sf.note = f"step only {sf.step_c:+.2f} C: hold the finger on longer"
    elif sf.step_c > 0:
        sf.note = "reading rose after the release: not a release"
    elif tau >= record / 2:
        sf.note = "tau over half the record: record longer"
    else:
        sf.ok = True
    return sf


# --- 3. idle power map --------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    name: str          # e.g. "baseline", "levoit_6", "chassis_40"
    actuator: str      # baseline | levoit | chassis | cpu | gpu | all_fans
    level: int
    t0: float          # Unix s, step start (command sent)
    t1: float          # step end


def power_table(steps: list[Step], p_ws: pd.DataFrame, p_lev: pd.DataFrame, settle_s: float,
                rpm: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Mean wall power per step (after settle_s), on both plugs, with the workstation's change
    from the baseline. Baseline steps at the start and the end give a linear drift correction of
    the idle PC's draw between them. rpm: {"chassis": df with rpm_chassis, ...} adds mean RPM."""
    rows = []
    for s in steps:
        ws = window(p_ws, s.t0 + settle_s, s.t1)["p_w"]
        lv = window(p_lev, s.t0 + settle_s, s.t1)["p_w"]
        row = {"step": s.name, "actuator": s.actuator, "level": s.level, "t_mid": (s.t0 + settle_s + s.t1) / 2,
               "ws_w": float(ws.mean()), "ws_sd": float(ws.std()), "levoit_w": float(lv.mean()),
               "levoit_sd": float(lv.std()), "n": int(len(ws))}
        for name, df in (rpm or {}).items():
            col = next((c for c in df.columns if c.startswith("rpm") or c.startswith("duty")), None)
            if col:
                row[f"{name}_{col}"] = float(window(df, s.t0 + settle_s, s.t1)[col].mean())
        rows.append(row)
    tab = pd.DataFrame(rows)
    base = tab[tab["actuator"] == "baseline"]
    if len(base) >= 2:
        b = np.polyfit(base["t_mid"], base["ws_w"], 1)
        tab["ws_base_w"] = np.polyval(b, tab["t_mid"])
    elif len(base) == 1:
        tab["ws_base_w"] = float(base["ws_w"].iloc[0])
    else:
        tab["ws_base_w"] = float("nan")
    tab["ws_delta_w"] = tab["ws_w"] - tab["ws_base_w"]
    lev_off = tab.loc[(tab["actuator"] == "baseline"), "levoit_w"].mean()
    tab["levoit_delta_w"] = tab["levoit_w"] - lev_off
    tab["ws_se"] = tab["ws_sd"] / np.sqrt(tab["n"].clip(lower=1))
    return tab.drop(columns=["t_mid"])


# --- 4. pilot / placement -----------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    name: str          # e.g. "furmark_off_1"
    workload: str      # block label: cinebench | furmark
    levoit: int        # 0 = off, 12 = max
    placement: str     # "" (off) or the fixed placement, "front"
    t0: float          # load start (Unix s)
    t1: float          # load end


def energy_j(p_ws: pd.DataFrame, p_lev: pd.DataFrame | None, t0: float, t1: float) -> float:
    """Energy from both plugs over [t0, t1): sum of 1 Hz power samples times their spacing."""
    tot = 0.0
    for df in (p_ws, p_lev):
        if df is None or df.empty:
            continue
        w = window(df, t0, t1)
        if len(w) < 2:
            continue
        t = _secs(w["time"])
        tot += float(np.trapezoid(w["p_w"].to_numpy(float), t)) if hasattr(np, "trapezoid") \
            else float(np.trapz(w["p_w"].to_numpy(float), t))
        # trapezoid covers first..last sample; add the half-second edges at both ends
        tot += float(w["p_w"].iloc[0]) * min(1.0, t[0] - t0) + float(w["p_w"].iloc[-1]) * min(1.0, t1 - t[-1])
    return tot


def per_run(perf: pd.DataFrame, p_ws: pd.DataFrame, p_lev: pd.DataFrame | None, t0: float, t1: float) -> pd.DataFrame:
    """Each scored run (perf message) ending in [t0, t1]: its throughput, its energy over its own
    window [ts - run_s, ts] and energy per unit of work (J per point, frame, image or pass)."""
    w = window(perf, t0, t1 + 1)
    rows = []
    for r in w.itertuples(index=False):
        end = r.time.value / 1e9
        start = end - float(r.run_s)
        e = energy_j(p_ws, p_lev, start, end)
        unit = WORK_UNIT.get(getattr(r, "label", ""), None)
        work = float(getattr(r, unit)) if unit and not pd.isna(getattr(r, unit, np.nan)) else 1.0
        rows.append({"label": r.label, "end": end, "run_s": float(r.run_s), "energy_j": e,
                     "work": work, "j_per_unit": e / work if work else float("nan"),
                     "score": float(getattr(r, "score", np.nan)) if hasattr(r, "score") else float("nan"),
                     "fps_avg": float(getattr(r, "fps_avg", np.nan)) if hasattr(r, "fps_avg") else float("nan")})
    return pd.DataFrame(rows)


def condition_summary(c: Condition, perf, p_ws, p_lev, hwinfo, nvml, array,
                      intake: list[str] | None = None, tail_frac: float = 0.5) -> dict:
    """One pilot condition: throughput, J per unit of work, energy, temperatures. Temperatures are
    averaged over the last tail_frac of the load (closer to steady state) and peaked over all."""
    runs = per_run(perf, p_ws, p_lev, c.t0, c.t1)
    tail0 = c.t1 - tail_frac * (c.t1 - c.t0)
    out = {"condition": c.name, "workload": c.workload, "levoit": c.levoit, "placement": c.placement,
           "runs": len(runs), "energy_j": energy_j(p_ws, p_lev, c.t0, c.t1),
           "j_per_unit": float(runs["j_per_unit"].mean()) if len(runs) else float("nan"),
           "j_per_unit_se": float(runs["j_per_unit"].std() / math.sqrt(len(runs))) if len(runs) > 1 else float("nan"),
           "score": float(runs["score"].mean()) if len(runs) else float("nan"),
           "score_se": float(runs["score"].std() / math.sqrt(len(runs))) if len(runs) > 1 else float("nan"),
           "fps_avg": float(runs["fps_avg"].mean()) if len(runs) else float("nan")}
    for name, df, col in (("t_gpu", nvml, "t_gpu"), ("t_cpu", hwinfo, "t_cpu_pkg"),
                          ("p_gpu_w", nvml, "p_gpu_w"), ("clk_gpu", nvml, "clk_gpu_mhz")):
        if df is not None and col in df:
            out[name] = float(window(df, tail0, c.t1)[col].mean())
            out[name + "_peak"] = float(window(df, c.t0, c.t1)[col].max())
    if array is not None and not array.empty:
        fields = intake or [f for f in array.columns if f.startswith("t_")]
        tail = window(array, tail0, c.t1)
        for f in fields:
            if f in tail:
                out[f] = float(tail[f].mean())
        out["intake_mean"] = float(np.nanmean([out[f] for f in fields if f in out]))
    return out


def run_to_run_noise(summary: pd.DataFrame, metric: str) -> float:
    """Pooled SD of a metric between repeats of the same (workload, levoit, placement)."""
    num, den = 0.0, 0
    for _, g in summary.groupby(["workload", "levoit", "placement"]):
        v = g[metric].dropna()
        if len(v) >= 2:
            num += float(((v - v.mean()) ** 2).sum())
            den += len(v) - 1
    return math.sqrt(num / den) if den else float("nan")


def levoit_effect(summary: pd.DataFrame, workload: str, metric: str, placement: str | None = None) -> dict:
    """Effect of the Levoit at max vs off on a metric for one workload, against run-to-run noise
    (pooled over repeats; the within-run SE as a floor when there are no repeats)."""
    s = summary[summary["workload"] == workload]
    off = s[s["levoit"] == 0][metric].dropna()
    on = s[s["levoit"] > 0]
    if placement:
        on = on[on["placement"] == placement]
    on = on[metric].dropna()
    noise = run_to_run_noise(s, metric)
    se_col = metric + "_se"
    if (math.isnan(noise) or noise == 0) and se_col in s:
        noise = float(s[se_col].dropna().mean()) if s[se_col].notna().any() else noise
    eff = float(on.mean() - off.mean()) if len(on) and len(off) else float("nan")
    ratio = abs(eff) / noise if noise and not math.isnan(noise) else float("nan")
    return {"workload": workload, "metric": metric, "effect": eff, "noise": noise, "ratio": ratio,
            "beyond_noise": bool(ratio > 2) if not math.isnan(ratio) else False}


def ambient_rise(array: pd.DataFrame | None, field: str, t0: float, t1: float, edge_s: float = 60) -> float:
    """Change of one sensor over a window: mean of its last edge_s minus mean of its first edge_s.
    For the room sensor under load it shows whether the PC's own heat reaches it (it should not)."""
    if array is None or field not in array:
        return float("nan")
    a, b = window(array, t0, t0 + edge_s)[field], window(array, t1 - edge_s, t1)[field]
    if a.dropna().empty or b.dropna().empty:
        return float("nan")
    return float(b.mean() - a.mean())


# Which direction of a performance metric is better with the Levoit on.
PERF_BETTER = {"score": +1, "fps_avg": +1, "j_per_unit": -1}


def go_no_go(effects: list[dict]) -> tuple[bool, str]:
    """Design phase 0: if the Levoit's effect is within run-to-run noise, reframe before collecting.
    GO when the Levoit moves a thermal metric (die or intake temperature) by more than 2x noise.
    Performance counts as an evaluation axis only if a metric improves beyond noise; a metric
    that gets worse beyond noise (e.g. J per unit, which includes the Levoit's own power) is
    reported as a cost, not as an axis."""
    thermal = [e for e in effects if e["metric"] in ("t_gpu", "t_cpu", "intake_mean")]
    hits = [e for e in thermal if e["beyond_noise"]]
    perf = [e for e in effects if e["metric"] in PERF_BETTER and e["beyond_noise"]
            and not math.isnan(e["effect"])]
    better = [e for e in perf if PERF_BETTER[e["metric"]] * e["effect"] > 0]
    worse = [e for e in perf if PERF_BETTER[e["metric"]] * e["effect"] < 0]

    def fmt(es):
        return ", ".join(f"{e['workload']} {e['metric']} {e['effect']:+.3g} ({e['ratio']:.1f}x noise)" for e in es)
    if hits:
        msg = "GO: the Levoit changes " + ", ".join(f"{e['workload']} {e['metric']} by {e['effect']:+.2f} "
                                                   f"({e['ratio']:.1f}x noise)" for e in hits)
        if better:
            msg += "; performance improves beyond noise (" + fmt(better) + "): performance is an evaluation axis"
        else:
            msg += ("; performance does not improve beyond noise: frame results as equal performance with "
                    "less actuation effort and energy, backed by logged clocks")
        if worse:
            msg += "; the Levoit costs efficiency beyond noise (" + fmt(worse) + ")"
        return True, msg
    return False, ("NO-GO: the Levoit's effect is within run-to-run noise on every thermal metric; "
                   "reframe before collecting (design: Data collection, Pilot test)")


# --- 5. peak temperatures -----------------------------------------------------------------------

def throttle_seconds(df: pd.DataFrame | None, flags: tuple[str, ...]) -> int:
    """Seconds (1 Hz rows) with any of the throttle flags set; a row with two flags counts once."""
    cols = [c for c in flags if df is not None and c in df]
    if not cols:
        return 0
    return int(df[cols].fillna(0).gt(0).any(axis=1).sum())


def peak_check(hwinfo: pd.DataFrame | None, nvml: pd.DataFrame | None,
               windows: dict[str, tuple[float, float]]) -> dict:
    """Peak CPU and GPU die temperatures per workload window against the safety-ramp starts
    (CPU 87 C, GPU 79 C), with thermal-throttle seconds, and the design's recommendations."""
    rows, recs = [], []
    for name, (t0, t1) in windows.items():
        h, n = window(hwinfo, t0, t1), window(nvml, t0, t1)
        r = {"window": name,
             "t_cpu_pkg_peak": float(h["t_cpu_pkg"].max()) if "t_cpu_pkg" in h else float("nan"),
             "t_cpu_core_max_peak": float(h["t_cpu_core_max"].max()) if "t_cpu_core_max" in h else float("nan"),
             "t_gpu_peak": float(n["t_gpu"].max()) if "t_gpu" in n else float("nan"),
             "t_gpu_hotspot_peak": float(h["t_gpu_hotspot"].max()) if "t_gpu_hotspot" in h else float("nan"),
             "cpu_thermal_throttle_s": throttle_seconds(h, ("thr_cpu_core_thermal", "thr_cpu_pkg_thermal",
                                                             "thr_cpu_prochot")),
             "gpu_thermal_throttle_s": throttle_seconds(n, ("thr_sw_thermal", "thr_hw_thermal", "thr_hw_slowdown"))}
        rows.append(r)
    tab = pd.DataFrame(rows)
    cpu = float(np.nanmax(tab[["t_cpu_pkg_peak", "t_cpu_core_max_peak"]].to_numpy())) if len(tab) else float("nan")
    gpu = float(np.nanmax(tab["t_gpu_peak"].to_numpy())) if len(tab) else float("nan")
    if not math.isnan(cpu):
        if cpu >= CPU_RAMP_C:
            recs.append(f"CPU peaked at {cpu:.0f} C, at or above the {CPU_RAMP_C:.0f} C safety-ramp start: raise the "
                        f"CPU limit to {CPU_LIMIT_RAISED_C:.0f} C and T_ref to {CPU_TREF_RAISED_C:.0f} C before "
                        "collecting data (move the FanControl CPU safety curve to start at 92 C), so the safety "
                        "curve does not override the excitation during CPU blocks")
        else:
            recs.append(f"CPU peaked at {cpu:.0f} C, below the {CPU_RAMP_C:.0f} C ramp start: keep the "
                        f"{CPU_LIMIT_C:.0f} C limit and T_ref {CPU_TREF_C:.0f} C")
    if not math.isnan(gpu):
        if gpu >= GPU_RAMP_C:
            recs.append(f"GPU peaked at {gpu:.0f} C, at or above the {GPU_RAMP_C:.0f} C safety-ramp start on Stock: "
                        f"raise the GPU limit to {GPU_LIMIT_RAISED_C:.0f} C (the card's own temperature target) and "
                        f"T_ref to {GPU_TREF_RAISED_C:.0f} C before collecting data (move the FanControl GPU safety "
                        f"curve to start at {GPU_LIMIT_RAISED_C - 3:.0f} C), as for the CPU")
        elif gpu < GPU_TREF_C:
            recs.append(f"GPU peaked at {gpu:.0f} C, below T_ref {GPU_TREF_C:.0f} C under Stock FurMark: report that "
                        "the MPC trades that headroom for energy, and check its cost in clocks and work per joule")
        else:
            recs.append(f"GPU peaked at {gpu:.0f} C, between T_ref {GPU_TREF_C:.0f} C and the {GPU_RAMP_C:.0f} C ramp: "
                        "limits and T_ref stand")
    return {"table": tab, "cpu_peak": cpu, "gpu_peak": gpu, "recommendations": recs}


# --- 6. dry run: safety fallback ----------------------------------------------------------------

@dataclass
class Fallback:
    commanded_ok_pct: float = float("nan")   # share of state messages applying the command while sent
    t_stale_s: float = float("nan")          # seconds from the last command to stale = 1
    t_full_s: float = float("nan")           # ... to all offsets at the fallback (100)
    rpm_before: dict = field(default_factory=dict)
    rpm_after: dict = field(default_factory=dict)
    ok: bool = False
    note: str = ""


def fallback_check(fans_state: pd.DataFrame, t_cmd0: float, t_last_cmd: float, t_end: float,
                   cmd: tuple[int, int, int] | None = (0, 0, 0), fallback: int = 100,
                   limit_s: float = 20.0, rpm: pd.DataFrame | None = None) -> Fallback:
    """Design layer 2: a command older than 15 s sets every offset to the fallback (100). While
    commands arrive every 5 s, the plugin must apply them (stale = 0, and the offsets equal `cmd`
    when given; cmd=None for a varying schedule); after the last command, stale = 1 and all
    offsets = 100 within limit_s."""
    f = Fallback()
    during = window(fans_state, t_cmd0 + 10, t_last_cmd)
    if len(during):
        applied = during["stale"] == 0
        if cmd is not None:
            applied &= (during["chassis"] == cmd[0]) & (during["cpu"] == cmd[1]) & (during["gpu"] == cmd[2])
        f.commanded_ok_pct = float(applied.mean() * 100)
    after = window(fans_state, t_last_cmd, t_end)
    if len(after):
        t = _secs(after["time"]) - t_last_cmd
        st = t[after["stale"].to_numpy() == 1]
        full = t[((after[["chassis", "cpu", "gpu"]] == fallback).all(axis=1)).to_numpy()]
        f.t_stale_s = float(st[0]) if len(st) else float("nan")
        f.t_full_s = float(full[0]) if len(full) else float("nan")
    if rpm is not None and not rpm.empty:
        for c in [c for c in rpm.columns if c.startswith("rpm") or c.startswith("duty")]:
            f.rpm_before[c] = float(window(rpm, t_last_cmd - 30, t_last_cmd)[c].mean())
            f.rpm_after[c] = float(window(rpm, t_last_cmd + limit_s + 10, t_end)[c].mean())
    f.ok = (f.commanded_ok_pct >= 90) and (f.t_full_s <= limit_s)
    if math.isnan(f.commanded_ok_pct):
        f.note = "no fans/state messages while commanding"
    elif f.commanded_ok_pct < 90:
        f.note = "the plugin did not apply the commands (Experiment config loaded? ACL?)"
    elif math.isnan(f.t_full_s):
        f.note = "offsets never reached the fallback after the commands stopped"
    elif f.t_full_s > limit_s:
        f.note = f"fallback took {f.t_full_s:.0f} s (limit {limit_s:.0f} s)"
    return f


def follow_share(cmd: pd.DataFrame | None, cmd_col: str, state: pd.DataFrame | None, state_col: str,
                 lag_s: float = 60.0) -> float:
    """Share (%) of state samples equal to the command in force now or lag_s earlier (so a change
    may take up to lag_s to show): does an actuator follow its commands (e.g. the Levoit's target
    vs the scheduler's commanded level)?"""
    if cmd is None or state is None or cmd.empty or state.empty or cmd_col not in cmd or state_col not in state:
        return float("nan")
    c = cmd[["time", cmd_col]].dropna().sort_values("time").rename(columns={"time": "t_cmd", cmd_col: "_cmd"})
    st = state[["time", state_col]].dropna().sort_values("time").copy()
    st["t_cmd"] = st["time"]
    now = pd.merge_asof(st, c, on="t_cmd", direction="backward")["_cmd"].to_numpy()
    st["t_cmd"] = st["time"] - pd.Timedelta(seconds=lag_s)
    before = pd.merge_asof(st, c, on="t_cmd", direction="backward")["_cmd"].to_numpy()
    known = ~(pd.isna(now) & pd.isna(before))
    if not known.any():
        return float("nan")
    v = st[state_col].to_numpy()
    return float(((v == now) | (v == before))[known].mean() * 100)
