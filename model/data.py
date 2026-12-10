"""Model dataset: 5 s block tables -> aligned arrays, sessions, leak-free split, normalisation.

The design's split ("Train / validation / test without leakage"): sessions are chronological;
the excitation sessions are train except the last hour of the last session, which is validation,
with a 20 min buffer before it discarded. The held-out workload (LLM inference) is cut out of
train and validation entirely. Normalisation statistics come from the training rows only.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SIGNALS = REPO / "model" / "signals.toml"

Y_NAMES = ("cpu_die", "gpu_die", "exh", "port", "stbd", "lev")
U_NAMES = ("levoit", "rpm_chassis", "rpm_cpu", "rpm_gpu")
W_NAMES = ("p_cpu", "p_gpu", "t_amb")
FAN_NAMES = ("chassis", "cpu", "gpu")
HELD_OUT = ("llm",)


@dataclass
class FanSpec:
    name: str
    floor: float
    rpm_max: float
    duty_rpm: np.ndarray            # (k, 2): duty %, rpm

    def rpm(self, duty):
        return np.interp(duty, self.duty_rpm[:, 0], self.duty_rpm[:, 1])


@dataclass
class Signals:
    period_s: float
    columns: dict[str, list[str]]           # model signal -> candidate block columns
    combine: dict[str, str]
    fans: dict[str, FanSpec]
    stock: dict[str, dict]
    stock_step_per_s: float
    cpu_limit: float
    gpu_limit: float
    safety_ramp_c: float
    noise_sd: dict[str, float]
    sensor_tau_s: dict[str, float]
    min_samples: dict[str, int] = field(default_factory=dict)   # source -> fewest samples per block
    loss_scale_c: dict[str, float] = field(default_factory=dict)  # output -> training error scale, °C
    # the safety curve's hysteresis (experiment.json HysteresisConfig): up immediate, down only after
    # the temperature has fallen safety_hyst_down_c below the held value for safety_resp_down_s
    safety_hyst_up_c: float = 0.0
    safety_hyst_down_c: float = 3.0
    safety_resp_down_s: float = 15.0


def load_signals(path: str | Path = SIGNALS) -> Signals:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    cols: dict[str, list[str]] = {}
    for sec in ("outputs", "inputs", "disturbances", "extra"):
        cols.update({k: list(v) for k, v in d.get(sec, {}).items()})
    comb = {**d.get("combine", {}), **d.get("combine_extra", {})}
    fans = {n: FanSpec(n, float(v["floor"]), float(v["rpm_max"]), np.asarray(v["duty_rpm"], float))
            for n, v in d["fans"].items()}
    st = dict(d["stock"])
    step = float(st.pop("step_per_s", 8))
    stock = {n: {"source": v["source"], "points": np.asarray(v["points"], float)} for n, v in st.items()}
    sf = d["safety"]
    return Signals(float(d["sample"]["period_s"]), cols, comb, fans, stock, step,
                   float(sf["cpu_limit"]), float(sf["gpu_limit"]), float(sf["ramp_c"]),
                   {k: float(v) for k, v in d["noise_sd"].items()},
                   {k: float(v) for k, v in d["sensor_tau_s"].items()},
                   {k: int(v) for k, v in d.get("min_samples", {}).items()},
                   {k: float(v) for k, v in d.get("loss_scale_c", {}).items()},
                   float(sf.get("hyst_up_c", 0.0)), float(sf.get("hyst_down_c", 3.0)),
                   float(sf.get("resp_down_s", 15.0)))


def pick(table: pd.DataFrame, candidates: list[str], how: str = "mean") -> pd.Series:
    present = [c for c in candidates if c in table.columns]
    if not present:
        return pd.Series(np.nan, index=table.index)
    if how == "first":
        out = table[present[0]].astype(float).copy()
        for c in present[1:]:
            out = out.fillna(table[c].astype(float))
        return out
    return table[present].astype(float).mean(axis=1, skipna=True)


def mask_thin_blocks(table: pd.DataFrame, min_samples: dict[str, int]) -> pd.DataFrame:
    """Blank a source's columns in blocks where it delivered fewer than min_samples samples (a
    stalled logger repeats stale values; see signals.toml [min_samples])."""
    if not min_samples:
        return table
    table = table.copy()
    for src, k in min_samples.items():
        n = table.get(f"{src}.samples")
        if n is None:
            continue
        thin = n.fillna(0).to_numpy() < k
        cols = [c for c in table.columns if c.startswith(f"{src}.") and c != f"{src}.samples"]
        table.loc[thin, cols] = np.nan
    return table


def model_frame(table: pd.DataFrame, sig: Signals) -> pd.DataFrame:
    """Block table -> one column per model signal (absolute units), plus `workload`."""
    table = mask_thin_blocks(table, sig.min_samples)
    out = pd.DataFrame(index=table.index)
    for name, cands in sig.columns.items():
        out[name] = pick(table, cands, sig.combine.get(name, "mean"))
    # A released Levoit (manual) reports its measured level; level < 0 means unknown -> NaN.
    out.loc[out["levoit"] < 0, "levoit"] = np.nan
    out["workload"] = table["workload"] if "workload" in table.columns else ""
    out["workload"] = out["workload"].fillna("").astype(str)
    return out


@dataclass
class Segment:
    """A contiguous run of 5 s blocks with valid inputs and disturbances."""
    session: str
    time: pd.DatetimeIndex
    y: np.ndarray           # (n, 6) absolute °C, NaN where missing (masked in losses and the EKF)
    u: np.ndarray           # (n, 4) levoit level, rpm x3
    w: np.ndarray           # (n, 3) p_cpu, p_gpu, t_amb
    extra: pd.DataFrame     # p_wall, p_levoit, offsets, clocks, throttle flags, workload

    def __len__(self) -> int:
        return len(self.time)

    def slice(self, a: int, b: int) -> "Segment":
        return Segment(self.session, self.time[a:b], self.y[a:b], self.u[a:b], self.w[a:b],
                       self.extra.iloc[a:b])


def segments(frame: pd.DataFrame, session: str, period_s: float = 5.0, max_gap: int = 3,
             min_len: int = 24) -> list[Segment]:
    """Fill input/disturbance gaps of up to max_gap blocks, then split where they stay missing
    (or where the time grid jumps). Outputs keep their NaNs."""
    f = frame.sort_index()
    full = pd.date_range(f.index[0], f.index[-1], freq=f"{int(period_s)}s") if len(f) else f.index
    f = f.reindex(full)
    io = list(U_NAMES) + list(W_NAMES)
    f[io] = f[io].interpolate(limit=max_gap, limit_area="inside")
    ok = f[io].notna().all(axis=1).to_numpy()
    segs: list[Segment] = []
    i, n = 0, len(f)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        if j - i >= min_len:
            part = f.iloc[i:j]
            extra = part.drop(columns=list(Y_NAMES) + io)
            extra["workload"] = extra["workload"].fillna("").astype(str)
            segs.append(Segment(session, part.index, part[list(Y_NAMES)].to_numpy(float),
                                part[list(U_NAMES)].to_numpy(float), part[list(W_NAMES)].to_numpy(float),
                                extra))
        i = j
    return segs


def load_session(path: str | Path, sig: Signals | None = None, **kw) -> list[Segment]:
    """path: data/processed/<name> (or its blocks5s.parquet)."""
    sig = sig or load_signals()
    p = Path(path)
    f = p / "blocks5s.parquet" if p.is_dir() else p
    name = f.parent.name if f.name == "blocks5s.parquet" else f.stem
    return segments(model_frame(pd.read_parquet(f), sig), name, sig.period_s, **kw)


def drop_workloads(segs: list[Segment], labels=HELD_OUT, min_len: int = 24) -> list[Segment]:
    """Cut every block whose workload label is held out; keep the pieces between."""
    out = []
    for s in segs:
        bad = s.extra["workload"].isin(labels).to_numpy()
        i, n = 0, len(s)
        while i < n:
            if bad[i]:
                i += 1
                continue
            j = i
            while j < n and not bad[j]:
                j += 1
            if j - i >= min_len:
                out.append(s.slice(i, j))
            i = j
    return out


@dataclass
class Split:
    train: list[Segment]
    val: list[Segment]
    info: dict = field(default_factory=dict)


def split_sessions(sessions: list[list[Segment]], val_last_s: float = 3600, buffer_s: float = 1200,
                   period_s: float = 5.0, min_len: int = 24) -> Split:
    """Chronological split. sessions in time order; validation = the last val_last_s of the last
    session, with buffer_s before it discarded. Held-out workloads are cut from both."""
    if not sessions:
        raise ValueError("no sessions")
    *early, last = sessions
    train = [s for sess in early for s in sess]
    val: list[Segment] = []
    if last:
        t_end = max(s.time[-1] for s in last)
        t_val = t_end - pd.Timedelta(seconds=val_last_s)
        t_buf = t_val - pd.Timedelta(seconds=buffer_s)
        for s in last:
            tr = s.time < t_buf
            va = s.time >= t_val
            for mask, dst in ((tr, train), (va, val)):
                idx = np.flatnonzero(mask)
                if len(idx) >= min_len:
                    dst.append(s.slice(idx[0], idx[-1] + 1))
    train = drop_workloads(train, min_len=min_len)
    val = drop_workloads(val, min_len=min_len)
    info = {"train_blocks": sum(map(len, train)), "val_blocks": sum(map(len, val)),
            "train_segments": len(train), "val_segments": len(val),
            "held_out": list(HELD_OUT), "val_last_s": val_last_s, "buffer_s": buffer_s}
    return Split(train, val, info)


@dataclass
class Norm:
    """Per-channel mean/std from training rows (ΔT outputs above ambient, inputs, disturbances)."""
    dy_mean: np.ndarray
    dy_std: np.ndarray
    u_mean: np.ndarray
    u_std: np.ndarray
    w_mean: np.ndarray
    w_std: np.ndarray
    amb_range: tuple[float, float]

    @staticmethod
    def fit(segs: list[Segment]) -> "Norm":
        y = np.concatenate([s.y for s in segs])
        u = np.concatenate([s.u for s in segs])
        w = np.concatenate([s.w for s in segs])
        dy = y - w[:, 2:3]

        def ms(a):
            m = np.nanmean(a, axis=0)
            sd = np.nanstd(a, axis=0)
            return np.nan_to_num(m), np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        dym, dys = ms(dy)
        um, us = ms(u)
        wm, ws = ms(w)
        return Norm(dym, dys, um, us, wm, ws, (float(np.nanmin(w[:, 2])), float(np.nanmax(w[:, 2]))))

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else list(v)) for k, v in self.__dict__.items()}

    @staticmethod
    def from_dict(d: dict) -> "Norm":
        return Norm(*(np.asarray(d[k], float) for k in ("dy_mean", "dy_std", "u_mean", "u_std",
                                                         "w_mean", "w_std")), tuple(d["amb_range"]))
