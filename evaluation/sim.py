"""Closed-loop simulator on the learned model (design: "Evaluation protocol": hardware confirms,
simulation explores).

One call runs B independent runs of one controller on one trace in lockstep. Run b is defined by
its seed: ambient, the trace's power draw, measurement noise, plant mismatch and carbon trace all
come from it, so the same seed gives the same conditions to every controller (paired runs).

Protocol per run, as on hardware: 8 min full cooling (offsets 100, Levoit 12), 2 min settling on
the run's configuration with the Levoit off, then the 20 min trace with the controller acting
every 5 s. The plant is the learned model with its parameters perturbed per run (mismatch), plus
process noise; the controller sees noisy measurements and runs its own EKF. Fans: Stock
configuration = FanControl's curves with its 8 %/s step limit; Experiment = floor + offset with the
safety curve on top. Wall power: the fitted wall model with GPU leakage; throughput: model.loads.
CPU TjMax: the real CPU throttles itself to hold its die at TjMax (100 °C), and the workload power
profiles were measured at that throttled state, so the plant's CPU die node is clamped at TjMax
(the chip sheds the excess power) and never reads above it (design: deviation "T2 TjMax clamp").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from controller.core import FANS, Controller, FanMap, Job, Obs, stock_duty
from controller.shield.shield import Shield
from model.bundle import Bundle, clone_model
from model.data import Y_NAMES
from model.loads import DEFAULT_PROFILES, Profile, WorkModel, power_sequence

from .traces import Trace


@dataclass
class SimConfig:
    precool_s: float = 480
    settle_s: float = 120
    mismatch: float = 0.05          # sd of log-parameter perturbation of the plant per run
    process_sd: float = 0.02        # °C per step on temperature nodes
    amb_range: tuple[float, float] | None = None   # default: the training ambient range
    amb_drift_sd: float = 0.002     # °C per step random walk
    profiles: dict[str, Profile] | None = None
    work: WorkModel = field(default_factory=WorkModel.load)   # fitted to the pilot when available
    carbon: np.ndarray | None = None   # (n_slots,) gCO2/kWh, 30 min slots, sampled per run
    p_hist_len: int = 12
    cpu_tjmax: float = 100.0        # °C; the plant's CPU die is clamped here (the chip's own throttle)


def synthetic_carbon(days: int = 7, seed: int = 0) -> np.ndarray:
    """A plausible GB daily profile (gCO2/kWh, 30 min slots) until the passive log has the real one."""
    rng = np.random.default_rng(seed)
    t = np.arange(days * 48) / 48
    base = 150 + 60 * np.sin(2 * np.pi * (t - 0.3)) + 25 * np.sin(4 * np.pi * t)
    return np.clip(base + np.cumsum(rng.normal(0, 4, len(t))) * 0.3, 30, None)


def plant_model(bundle: Bundle, B: int, seeds: np.ndarray, mismatch: float):
    """The plant: the learned model, or (mismatch > 0) a pool of 8 copies with their log-parameters
    perturbed, assigned to runs by seed, so the controller's model is never exactly the plant."""
    m = clone_model(bundle)
    m.load_state_dict(bundle.model.state_dict())
    m.eval()
    if mismatch <= 0:
        return [m], np.zeros(B, int)
    # a small pool of perturbed plants, assigned to runs by seed (keeps the batch cheap)
    pool = []
    for i in range(8):
        pm = clone_model(bundle)
        pm.load_state_dict(bundle.model.state_dict())
        g = torch.Generator().manual_seed(7919 * (i + 1))
        with torch.no_grad():
            for p in pm.rc.log.values():
                p.add_(mismatch * torch.randn((), generator=g, dtype=torch.float64))
        pm.eval()
        pool.append(pm)
    return pool, np.asarray(seeds) % len(pool)


@dataclass
class RunLog:
    """Per-step arrays (T, B) for the trace window, plus per-run scalars."""
    t: np.ndarray
    y: np.ndarray            # (T, B, 6) true temperatures
    p: np.ndarray            # (T, B, 2) CPU, GPU power
    duty: np.ndarray         # (T, B, 3)
    rpm: np.ndarray          # (T, B, 3)
    levoit: np.ndarray       # (T, B)
    offsets: np.ndarray      # (T, B, 3)
    p_wall: np.ndarray       # (T, B) workstation
    p_lev: np.ndarray        # (T, B)
    work: np.ndarray         # (T, B) work units in the step
    labels: np.ndarray       # (T,)
    ci: np.ndarray           # (T, B) carbon intensity gCO2/kWh
    amb: np.ndarray          # (T, B)
    shield_activations: np.ndarray
    shield_steps: np.ndarray
    solve: dict
    start_state: np.ndarray  # (B, 6) measured at the trace start


def simulate(bundle: Bundle, ctrl: Controller, trace: Trace, seeds, cfg: SimConfig | None = None,
             shield: Shield | None = None, trace_power: np.ndarray | None = None,
             amb_const: np.ndarray | None = None) -> RunLog:
    """trace_power (n_trace, B, 2) and amb_const (B,) replace the drawn load and ambient: used to
    replay a hardware run (its measured power and room temperature) in the simulator."""
    cfg = cfg or SimConfig()
    sig = bundle.sig
    seeds = np.asarray(seeds, int)
    B = len(seeds)
    dt = sig.period_s
    fm = FanMap(sig)
    rngs = [np.random.default_rng(int(s)) for s in seeds]
    lo, hi = cfg.amb_range or bundle.norm.amb_range
    amb0 = np.array([r.uniform(lo, hi) for r in rngs])
    n_pre = int((cfg.precool_s + cfg.settle_s) / dt)
    n_tr = int(trace.length_s / dt)
    n = n_pre + n_tr
    # disturbances: idle before the trace, then the trace's power
    P = np.zeros((n, B, 2))
    for b, r in enumerate(rngs):
        P[:n_pre, b] = power_sequence("idle", n_pre, r, dt, cfg.profiles)
        P[n_pre:, b] = trace.power(r, dt, cfg.profiles)
    if trace_power is not None:
        P[n_pre:] = trace_power[:n_tr]
    if amb_const is not None:
        amb0 = np.asarray(amb_const, float)
    amb = amb0[None] + np.cumsum(np.stack([r.normal(0, cfg.amb_drift_sd, n) for r in rngs], axis=1), axis=0)
    ci_src = cfg.carbon if cfg.carbon is not None else synthetic_carbon()
    ci = np.zeros((n, B))
    for b, r in enumerate(rngs):
        start = r.uniform(0, len(ci_src) - 2) * 1800
        slot = ((start + np.arange(n) * dt) // 1800).astype(int) % len(ci_src)
        ci[:, b] = ci_src[slot]
    plants, which = plant_model(bundle, B, seeds, cfg.mismatch)
    noise_sd = np.array([sig.noise_sd[k] for k in Y_NAMES])
    t0 = 1_800_000_000.0
    times = t0 + np.arange(n) * dt
    labels = trace.labels(dt)
    jobs = [[Job(e.label, t0 + n_pre * dt + e.start_s, e.dur_s, f"{trace.name}-{i}")
             for i, e in enumerate(trace.events)] for _ in range(B)]
    profiles = cfg.profiles or DEFAULT_PROFILES
    if shield is not None:
        shield.reset(B)
    safety = SafetyCurve(sig, B)

    # initial state: equilibrium at idle, full cooling
    x = None
    with torch.no_grad():
        u0 = torch.tensor(np.column_stack([np.full(B, 12.0), fm.rpm(np.full((B, 3), 100.0))]))
        w0 = torch.tensor(np.column_stack([P[0], amb[0]]))
        xs = []
        for pm in plants:
            xs.append(pm.init_state(torch.zeros(B, 6, dtype=torch.float64), u0, w0))
        x = torch.stack([xs[which[b]][b] for b in range(B)])
        for _ in range(240):
            x = _plant_step(plants, which, x, u0, w0)

    log = {k: [] for k in ("y", "p", "duty", "rpm", "levoit", "offsets", "p_wall", "p_lev", "work", "ci", "amb")}
    duty_prev = np.full((B, 3), 100.0)
    lev = np.full(B, 12)
    offs = np.full((B, 3), 100.0)
    stock = np.zeros(B, bool)
    started = False
    start_meas = None
    p_hist = np.repeat(P[0][:, None], cfg.p_hist_len, axis=1)
    wm = bundle.wall
    gen = np.random.default_rng(int(seeds.sum()) + 17)
    for k in range(n):
        y_true = x[:, [0, 1, 11, 12, 13, 14]].numpy() + amb[k][:, None]
        y_true[:, 0] = np.minimum(y_true[:, 0], cfg.cpu_tjmax)
        y_meas = y_true + noise_sd * gen.standard_normal(y_true.shape)
        phase = "precool" if k < int(cfg.precool_s / dt) else ("settle" if k < n_pre else "trace")
        if phase == "settle":
            lev[:] = 0
            offs[:] = 0
            stock[:] = not ctrl.uses_experiment_config
        if phase == "trace":
            obs = Obs(times[k], y_meas, _u_meas(lev, duty_prev, fm), np.column_stack([P[k - 1] if k else P[k], amb[k]]),
                      p_hist, jobs, P[k:k + 60].transpose(1, 0, 2), _ck(ci, k, 60))
            # jobs become known lead_s before they start
            obs.jobs = [[j for j in js if j.start_ts - trace.lead_s <= times[k]] for js in jobs]
            if not started:
                ctrl.reset(obs)
                started = True
                start_meas = y_meas.copy()
            a = ctrl.act(obs)
            if shield is not None:
                a = shield.apply(y_meas[:, 0], y_meas[:, 1], a)
                if hasattr(ctrl, "note_applied"):
                    ctrl.note_applied(a)
            lev, offs, stock = a.levoit.astype(int), a.offsets.astype(float), a.stock.astype(bool)
        # actuators -> duty -> rpm
        t_cpu, t_gpu = y_meas[:, 0], y_meas[:, 1]
        sd_target = stock_duty(sig, t_cpu, t_gpu)
        step = sig.stock_step_per_s * dt
        sd = duty_prev + np.clip(sd_target - duty_prev, -step, step)
        ex = fm.duty(offs)
        ex = safety(ex, t_cpu, t_gpu)
        duty = np.where(stock[:, None], sd, ex)
        duty_prev = duty
        rpm = fm.rpm(duty) * (1 + 0.01 * gen.standard_normal((B, 3)))
        u = torch.tensor(np.column_stack([lev, rpm]), dtype=torch.float64)
        w = torch.tensor(np.column_stack([P[k], amb[k]]), dtype=torch.float64)
        with torch.no_grad():
            x = _plant_step(plants, which, x, u, w)
            x[:, :10] += cfg.process_sd * torch.randn(B, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(k + int(seeds[0])))
            x[:, 0] = torch.minimum(x[:, 0], torch.as_tensor(cfg.cpu_tjmax - amb[k], dtype=torch.float64))
        p_hist = np.concatenate([p_hist[:, 1:], P[k][:, None]], axis=1)
        if phase == "trace":
            yt = x[:, [0, 1, 11, 12, 13, 14]].numpy() + amb[k][:, None]
            yt[:, 0] = np.minimum(yt[:, 0], cfg.cpu_tjmax)
            leak = wm.leak_gpu(yt[:, 1])
            p_ws = wm.c0 + wm.c_cpu * P[k, :, 0] + wm.c_gpu * (P[k, :, 1] + leak) + wm.act.fans(duty)
            p_lv = wm.act.levoit(lev)
            lab = labels[k - n_pre]
            prof = profiles.get(lab)
            work = (prof.rate * cfg.work.factor(prof.bound, yt[:, 0], yt[:, 1]) * dt
                    if prof is not None and prof.rate else np.zeros(B))
            for key, val in (("y", yt), ("p", P[k]), ("duty", duty), ("rpm", rpm), ("levoit", lev.copy()),
                             ("offsets", offs.copy()), ("p_wall", p_ws), ("p_lev", p_lv), ("work", work),
                             ("ci", ci[k]), ("amb", amb[k])):
                log[key].append(np.asarray(val, float))
    solve = ctrl.solve_stats() if hasattr(ctrl, "solve_stats") else {}
    return RunLog(times[n_pre:], *(np.asarray(log[k]) for k in ("y", "p", "duty", "rpm", "levoit", "offsets",
                                                                  "p_wall", "p_lev", "work")),
                  labels, np.asarray(log["ci"]), np.asarray(log["amb"]),
                  shield.activations.copy() if shield is not None else np.zeros(B, int),
                  shield.active_steps.copy() if shield is not None else np.zeros(B, int),
                  solve, start_meas)


def _plant_step(plants, which, x, u, w):
    if len(plants) == 1:
        return plants[0].step(x, u, w)
    out = torch.empty_like(x)
    for i, pm in enumerate(plants):
        idx = np.flatnonzero(which == i)
        if len(idx):
            ii = torch.as_tensor(idx)
            out[ii] = pm.step(x[ii], u[ii], w[ii])
    return out


def _u_meas(lev, duty, fm: FanMap) -> np.ndarray:
    return np.column_stack([lev, fm.rpm(duty)])


def _ck(ci: np.ndarray, k: int, N: int) -> np.ndarray:
    """c_k = intensity over the horizon / its trailing 24 h median (here: the run's own window)."""
    seg = ci[k:k + N].T
    if seg.shape[1] < N:
        seg = np.concatenate([seg, np.repeat(seg[:, -1:], N - seg.shape[1], axis=1)], axis=1)
    med = np.median(ci[max(0, k - 17280):k + 1], axis=0)
    return seg / np.where(med > 0, med, 1)[:, None]


class SafetyCurve:
    """FanControl's Experiment safety layer: each Limit Ramp (0 -> 100 % over the last ramp_c below
    the chip's limit) evaluated at a *held* temperature, as FanControl's HysteresisConfig does. The
    held value follows a rise at once (hyst_up_c, 1 s response < one step) and follows a fall only
    once the temperature has stayed more than hyst_down_c below it for resp_down_s. Mixed by Max
    with the controller's duty as in experiment.json: chassis and CPU cooler on the CPU ramp, GPU
    fan on the GPU ramp."""

    def __init__(self, sig, B: int):
        self.sig = sig
        self.held = np.full((B, 2), -np.inf)       # cpu, gpu
        self.below = np.zeros((B, 2), int)          # consecutive steps past the down hysteresis

    def ramp(self, t, lim):
        r = self.sig.safety_ramp_c
        return np.clip((np.asarray(t) - (lim - r)) / r, 0, 1) * 100

    def __call__(self, duty: np.ndarray, t_cpu, t_gpu) -> np.ndarray:
        sig = self.sig
        t = np.column_stack([t_cpu, t_gpu]).astype(float)
        up = t > self.held + sig.safety_hyst_up_c
        down = t < self.held - sig.safety_hyst_down_c
        self.below = np.where(down, self.below + 1, 0)
        due = down & ((self.below - 1) * sig.period_s >= sig.safety_resp_down_s)
        self.held = np.where(up | due, t, self.held)
        self.below[due] = 0
        s_cpu, s_gpu = self.ramp(self.held[:, 0], sig.cpu_limit), self.ramp(self.held[:, 1], sig.gpu_limit)
        return np.maximum(duty, np.stack([s_cpu, s_cpu, s_gpu], axis=1))


def _safety(duty: np.ndarray, t_cpu, t_gpu, sig) -> np.ndarray:
    """Memoryless form (no hysteresis), for one-off checks; the simulator uses SafetyCurve."""
    sc = SafetyCurve(sig, len(np.atleast_1d(t_cpu)))
    return sc(duty, t_cpu, t_gpu)


def to_frame(log: RunLog, run_ids, controller: str, trace: str) -> pd.DataFrame:
    """Long per-step table, for figures (one closed-loop trace)."""
    T, B = log.levoit.shape
    rows = []
    for b in range(B):
        d = {"run": run_ids[b], "controller": controller, "trace": trace, "t": log.t - log.t[0],
             "label": log.labels, "levoit": log.levoit[:, b], "p_cpu": log.p[:, b, 0], "p_gpu": log.p[:, b, 1],
             "p_wall": log.p_wall[:, b], "p_lev": log.p_lev[:, b], "amb": log.amb[:, b]}
        for j, n in enumerate(Y_NAMES):
            d[f"t_{n}"] = log.y[:, b, j]
        for j, f in enumerate(FANS):
            d[f"duty_{f}"] = log.duty[:, b, j]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


__all__ = ["SimConfig", "SafetyCurve", "simulate", "RunLog", "to_frame", "synthetic_carbon"]
