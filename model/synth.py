"""Synthetic excitation sessions in the 5 s block-table format, from a known 'true' plant.

Used by the tests and for exercising the whole pipeline (train -> horizon -> EKF -> MPC -> matrix)
before real excitation data exists. The truth is the RC network with perturbed parameters plus an
effect the RC structure lacks (GPU exhaust heat reaching the port intake, less so with the Levoit
on), so the residual has something real to learn. Nothing here is used as evidence in the report.

    python -m model.synth --hours 3.5 --seed 1 --name synth1     # -> data/processed/synth1/blocks5s.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import REPO, load_signals
from .loads import WorkModel, power_sequence
from .thermal import ThermalModel

WORKLOAD_WEIGHTS = {"idle": 2, "cinebench": 2, "furmark": 2, "train": 2, "sevenzip": 1}
WORKLOAD_MIN = {"idle": (5, 30), "cinebench": (5, 20), "furmark": (5, 20), "train": (15, 60), "sevenzip": (5, 15), "llm": (10, 30)}


class TruthModel(ThermalModel):
    """The RC network plus an unmodelled path: GPU power warms the port intake via recirculation
    around the back of the case, which the Levoit's stream suppresses."""

    def __init__(self, *a, leak: float = 4e-5, **kw):
        super().__init__(*a, **kw)
        self.leak = leak

    def step(self, x, u, w, P=None):
        xn = super().step(x, u, w, P)
        extra = self.period_s * self.leak * w[..., 1] * (1 - 0.7 * xn[..., 10].clamp(0, 1))
        xn = xn.clone()
        xn[..., 7] = xn[..., 7] + extra
        return xn


def truth_model(seed: int = 0, spread: float = 0.15, sig=None) -> TruthModel:
    sig = sig or load_signals()
    m = TruthModel(tuple(sig.fans[n].rpm_max for n in ("chassis", "cpu", "gpu")), sig.sensor_tau_s)
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        for p in m.rc.log.values():
            p.add_(spread * torch.randn((), generator=g, dtype=torch.float64))
        m.rc.fan_beta_log.add_(0.1 * torch.randn(3, generator=g, dtype=torch.float64))
        m.rc.lev_inc.add_(0.3 * torch.randn(12, generator=g, dtype=torch.float64))
    return m


def _hold_process(n: int, values, lo: int, hi: int, rng, rest_mask=None, rest_value=0):
    out = np.empty(n)
    k = 0
    while k < n:
        d = int(rng.integers(lo, hi + 1))
        out[k:k + d] = rng.choice(values)
        k += d
    if rest_mask is not None:
        out[rest_mask] = rest_value
    return out


def safety_duty(duty: np.ndarray, t_cpu: float, t_gpu: float, sig) -> np.ndarray:
    """Experiment config's safety curve: ramp to 100 % over the last ramp_c below each limit."""
    def ramp(t, lim):
        return np.clip((t - (lim - sig.safety_ramp_c)) / sig.safety_ramp_c, 0, 1) * 100
    s_cpu = ramp(t_cpu, sig.cpu_limit)
    s_gpu = ramp(t_gpu, sig.gpu_limit)
    return np.maximum(duty, np.array([max(s_cpu, s_gpu), s_cpu, s_gpu]))


def session(hours: float = 3.5, seed: int = 1, start: str = "2026-12-10 09:00", truth: TruthModel | None = None,
            amb0: float = 21.5, amb_swing: float = 1.5, workloads: dict | None = None, sig=None,
            dropout: float = 0.01) -> pd.DataFrame:
    sig = sig or load_signals()
    rng = np.random.default_rng(seed)
    truth = truth or truth_model(0, sig=sig)
    dt = sig.period_s
    n = int(hours * 3600 / dt)
    time = pd.date_range(start, periods=n, freq=f"{int(dt)}s", tz="UTC")
    # workload blocks
    labels = np.empty(n, dtype=object)
    weights = workloads or WORKLOAD_WEIGHTS
    names = list(weights)
    pw = np.array([weights[k] for k in names], float)
    pw /= pw.sum()
    k = 0
    pwr = np.zeros((n, 2))
    while k < n:
        lab = names[rng.choice(len(names), p=pw)]
        lo, hi = WORKLOAD_MIN.get(lab, (5, 20))
        d = int(rng.uniform(lo, hi) * 60 / dt)
        labels[k:k + d] = lab
        pwr[k:k + d] = power_sequence(lab, len(labels[k:k + d]), rng, dt)
        k += d
    # excitation: independent holds of 3-8 min, ~20 % rest (all at floor, Levoit off)
    hold = (int(180 / dt), int(480 / dt))
    rest = _hold_process(n, [0, 0, 0, 0, 1], int(120 / dt), int(600 / dt), rng).astype(bool)
    lev = _hold_process(n, np.arange(13), *hold, rng, rest, 0)
    offs = np.column_stack([_hold_process(n, [0, 10, 20, 30, 40, 50, 60, 70], *hold, rng, rest, 0)
                            for _ in range(3)])
    floors = np.array([sig.fans[f].floor for f in ("chassis", "cpu", "gpu")])
    amb = amb0 + amb_swing * np.sin(2 * np.pi * (np.arange(n) * dt / 3600 / 6 + rng.uniform()))
    amb += np.cumsum(rng.normal(0, 0.003, n))
    # simulate
    x = None
    rows = []
    wm = WorkModel()
    with torch.no_grad():
        P = truth.params_now()
        for i in range(n):
            duty_cmd = np.minimum(100, floors + offs[i])
            if x is None:
                t_cpu, t_gpu = amb[i] + 10, amb[i] + 8
            else:
                t_cpu, t_gpu = float(x[0, 0]) + amb[i], float(x[0, 1]) + amb[i]
            duty = safety_duty(duty_cmd, t_cpu, t_gpu, sig)
            rpm = np.array([sig.fans[f].rpm(duty[j]) for j, f in enumerate(("chassis", "cpu", "gpu"))])
            rpm = rpm * (1 + 0.01 * rng.standard_normal(3))
            u = torch.tensor([[lev[i], *rpm]], dtype=torch.float64)
            w = torch.tensor([[pwr[i, 0], pwr[i, 1], amb[i]]], dtype=torch.float64)
            if x is None:
                x = truth.init_state(torch.zeros(1, 6, dtype=torch.float64), u, w)
                for _ in range(120):
                    x = truth.step(x, u, w, P)
            x = truth.step(x, u, w, P)
            y = x[0, [0, 1, 11, 12, 13, 14]].numpy() + amb[i]
            rows.append((y, rpm, duty, duty_cmd))
    Y = np.array([r[0] for r in rows])
    RPM = np.array([r[1] for r in rows])
    noise = np.array([sig.noise_sd[k] for k in ("cpu_die", "gpu_die", "exh", "port", "stbd", "lev")])
    Ym = Y + noise * rng.standard_normal(Y.shape)
    t_cpu_true, t_gpu_true = Y[:, 0], Y[:, 1]
    p_lev_w = np.interp(lev, [0, 1, 2, 6, 12], [0, 2.2, 2.8, 6.2, 18.7])
    fan_w = sum(p * (np.array([r[2][j] for r in rows]) / 100) ** 3 for j, p in enumerate((2.5, 2.5, 8.0)))
    p_wall = 60 + 1.12 * pwr[:, 0] + 1.10 * (pwr[:, 1] + 0.4 * (t_gpu_true - 60).clip(0)) + fan_w + rng.normal(0, 4, n)
    f_gpu = wm.factor("gpu", t_cpu_true, t_gpu_true)
    f_cpu = wm.factor("cpu", t_cpu_true, t_gpu_true)
    off_front = rng.normal(0, 0.15, 3)
    df = pd.DataFrame({
        "workload": labels.astype(str),
        "sensors_array.t_amb": amb + rng.normal(0, 0.05, n),
        "sensors_array.t_lev_out": Ym[:, 5],
        "sensors_array.t_cpu_front": Ym[:, 3] + off_front[0], "sensors_array.t_cpu_back": Ym[:, 3] - off_front[0],
        "sensors_array.t_gpu_front": Ym[:, 4] + off_front[1], "sensors_array.t_gpu_back": Ym[:, 4] - off_front[1],
        "sensors_array.t_top_front": Ym[:, 2] + off_front[2], "sensors_array.t_top_back": Ym[:, 2] - off_front[2],
        "ws_hwinfo.t_cpu_pkg": Ym[:, 0], "ws_nvml.t_gpu": Ym[:, 1],
        "ws_hwinfo.rpm_chassis": RPM[:, 0], "ws_hwinfo.rpm_cpu_fan": RPM[:, 1], "ws_hwinfo.rpm_gpu_fan": RPM[:, 2],
        "levoit_state.level": lev, "ws_hwinfo.p_cpu_pkg_w": pwr[:, 0], "ws_nvml.p_gpu_w": pwr[:, 1],
        "power_workstation.p_w": p_wall, "power_levoit.p_w": p_lev_w + rng.normal(0, 0.2, n).clip(0),
        "fans_state.chassis": offs[:, 0], "fans_state.cpu": offs[:, 1], "fans_state.gpu": offs[:, 2],
        "fans_state.stale": 0.0,
        "ws_nvml.clk_gpu_mhz": 2750 * f_gpu, "ws_hwinfo.clk_cpu_eff_mhz": 5100 * f_cpu,
        "ws_nvml.thr_sw_thermal": (t_gpu_true >= wm.gpu_throttle_c).astype(float),
        "ws_hwinfo.thr_cpu_pkg_thermal": (t_cpu_true >= wm.cpu_throttle_c).astype(float),
    }, index=pd.DatetimeIndex(time, name="time"))
    # telemetry dropouts (HWiNFO had gaps on 7 Dec)
    drop = rng.random(n) < dropout
    for c in [c for c in df.columns if c.startswith("ws_hwinfo.")]:
        df.loc[drop, c] = np.nan
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--truth-seed", type=int, default=0)
    ap.add_argument("--start", default="2026-12-10 09:00")
    ap.add_argument("--amb", type=float, default=21.5)
    ap.add_argument("--with-llm", action="store_true", help="include llm blocks (as the held-out workload)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(REPO / "data" / "processed"))
    a = ap.parse_args()
    wl = dict(WORKLOAD_WEIGHTS, **({"llm": 1} if a.with_llm else {}))
    df = session(a.hours, a.seed, a.start, truth_model(a.truth_seed), a.amb, workloads=wl)
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "blocks5s.parquet")
    print(f"{len(df)} synthetic blocks -> {out / 'blocks5s.parquet'} (not real data)")


if __name__ == "__main__":
    main()
