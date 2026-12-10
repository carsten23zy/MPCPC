"""The simulation matrix (design: "Evaluation protocol"): every controller on every trace, N paired
runs per cell, on the learned model.

    python -m evaluation.matrix --run main --runs 50 --name sim1
    python -m evaluation.matrix --run main --runs 4 --controllers C0 C2 C3 --traces T1 --name smoke

Runs with the same seed share ambient, load draw, noise, plant mismatch and carbon trace across
controllers, so results are paired differences against C0. Cells run in parallel processes, each
pinned to one thread. Writes evaluation/results/<name>/: runs.csv (one row per run), events.csv
(per load event), paired.csv (difference vs C0 with bootstrap 95 % CI), carbon_shift.csv (job
scheduling against the carbon forecast), traces.parquet (per-step logs of the first runs, for the
closed-loop figure) and summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "evaluation" / "results"
ALL_CONTROLLERS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7")


def make_controller(name: str, bundle, cfg, profiles):
    from controller.baselines.rules import RuleController, StockController
    from controller.mpc.cem import MPCController
    if name == "C0":
        return StockController(0)
    if name == "C1":
        return StockController(12)
    if name == "C2":
        return RuleController(cfg.limits, cfg.rule, cfg.mpc.offset_max, cfg.mpc.offset_rate, cfg.mpc.levoit_dwell_steps)
    mode, carbon, levoit = {"C3": ("reactive", False, True), "C4": ("forecast", False, True),
                            "C5": ("oracle", False, True), "C6": ("forecast", True, True),
                            "C7": ("forecast", False, False)}[name]     # C7: fans only, Levoit off
    return MPCController(bundle, cfg, mode, carbon, profiles, seed=0, levoit=levoit)


def run_cell(run: str, ctrl_name: str, trace_name: str, seeds: list[int], keep: int, overrides: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    from controller.core import load_config
    from controller.mpc.forecast import JobProfiles
    from controller.shield.shield import Shield
    from model.bundle import load_bundle

    from .metrics import event_metrics, run_metrics
    from .sim import SimConfig, simulate, to_frame
    from .traces import TRACES
    b = load_bundle(run)
    cfg = load_config()
    for k, v in overrides.items():
        setattr(cfg.mpc, k, v)
    prof_path = b.path / "job_profiles.json"
    profiles = JobProfiles.load(prof_path)
    ctrl = make_controller(ctrl_name, b, cfg, profiles)
    tr = TRACES[trace_name]
    shield = Shield(cfg.limits, cfg.shield, levoit=ctrl.uses_levoit) if ctrl.uses_experiment_config else None
    t0 = time.time()
    log = simulate(b, ctrl, tr, np.asarray(seeds), SimConfig(), shield)
    frame = to_frame(log, seeds, ctrl_name, trace_name)
    frame["work"] = log.work.T.reshape(-1)
    frame["ci"] = log.ci.T.reshape(-1)
    rows, events = [], []
    for s in seeds:
        df = frame[frame["run"] == s].rename(columns={"t_cpu_die": "t_cpu_die", "t_gpu_die": "t_gpu_die"})
        m = run_metrics(df, cfg.limits, b.sig.period_s)
        bi = list(seeds).index(s)
        m.update({"controller": ctrl_name, "trace": trace_name, "seed": s,
                  "shield_activations": int(log.shield_activations[bi]),
                  "shield_s": float(log.shield_steps[bi] * b.sig.period_s),
                  "start_gpu_c": float(log.start_state[bi, 1]), "start_exh_c": float(log.start_state[bi, 2])})
        rows.append(m)
        ev = event_metrics(df, b.sig.period_s)
        ev["controller"], ev["trace"], ev["seed"] = ctrl_name, trace_name, s
        events.append(ev)
    solve = log.solve
    return {"runs": rows, "events": pd.concat(events, ignore_index=True).to_dict("records"),
            "frame": frame[frame["run"].isin(seeds[:keep])].to_dict("list"), "solve": solve,
            "cell": f"{ctrl_name}/{trace_name}", "seconds": time.time() - t0}


def carbon_shift(runs: pd.DataFrame, frames: pd.DataFrame, deadline_h: float = 8.0, seed: int = 0) -> pd.DataFrame:
    """Job scheduling for C6 (design: 'Carbon-aware'): a job announced with a deadline starts in
    the lowest-intensity slot of the 48 h forecast that still meets it. Replayed on the carbon
    trace (synthetic until the passive log is long enough): gCO2 per unit of work at the announced
    time vs the chosen slot, using each C4 run's power profile."""
    from .sim import synthetic_carbon
    ci = synthetic_carbon(days=7, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for (trace, s), g in frames[frames["controller"] == "C4"].groupby(["trace", "run"]):
        p = (g["p_wall"] + g["p_lev"]).to_numpy(float)
        work = float(g["work"].sum())
        dur_slots = int(np.ceil(len(p) * 5 / 1800))
        start = int(rng.integers(0, len(ci) - 96 - dur_slots))
        window = int(deadline_h * 2) - dur_slots + 1
        cand = [float(np.mean(ci[start + k: start + k + dur_slots])) for k in range(max(1, window))]
        best = int(np.argmin(cand))
        e_kwh = p.sum() * 5 / 3.6e6
        rows.append({"trace": trace, "seed": s, "ci_announced": cand[0], "ci_shifted": cand[best],
                     "shift_h": best / 2, "gco2_announced": e_kwh * cand[0], "gco2_shifted": e_kwh * cand[best],
                     "gco2_per_unit_announced": e_kwh * cand[0] / work if work else np.nan,
                     "gco2_per_unit_shifted": e_kwh * cand[best] / work if work else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="main", help="model run (model/runs/<name>)")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--controllers", nargs="+", default=list(ALL_CONTROLLERS))
    ap.add_argument("--traces", nargs="+", default=["T1", "T2", "T3", "T4"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--samples", type=int, help="override CEM samples (speed)")
    ap.add_argument("--keep", type=int, default=2, help="runs per cell whose per-step logs are kept")
    a = ap.parse_args()
    seeds = list(range(1, a.runs + 1))
    overrides = {"samples": a.samples} if a.samples else {}
    out = RESULTS / a.name
    out.mkdir(parents=True, exist_ok=True)
    cells = [(c, t) for t in a.traces for c in a.controllers]
    runs, events, frames, solves = [], [], [], {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_cell, a.run, c, t, seeds, a.keep, overrides): (c, t) for c, t in cells}
        for f in as_completed(futs):
            r = f.result()
            runs += r["runs"]
            events += r["events"]
            frames.append(pd.DataFrame(r["frame"]))
            solves[r["cell"]] = r["solve"]
            print(f"{r['cell']:8s} done in {r['seconds']:.0f} s  ({time.time() - t0:.0f} s total)", flush=True)
    from controller.core import load_config

    from .metrics import paired
    R = pd.DataFrame(runs)
    R.to_csv(out / "runs.csv", index=False, float_format="%.5g")
    pd.DataFrame(events).to_csv(out / "events.csv", index=False, float_format="%.5g")
    F = pd.concat(frames, ignore_index=True)
    F.to_parquet(out / "traces.parquet")
    P = paired(R) if "C0" in a.controllers else pd.DataFrame()
    P.to_csv(out / "paired.csv", index=False, float_format="%.5g")
    cs = carbon_shift(R, F) if "C4" in a.controllers else pd.DataFrame()
    cs.to_csv(out / "carbon_shift.csv", index=False, float_format="%.5g")
    (out / "solve.json").write_text(json.dumps(solves, indent=2), encoding="utf-8")
    lim = load_config().limits
    lines = [f"# Simulation matrix `{a.name}`", "", f"Model run: {a.run}; {a.runs} paired runs per cell; "
             f"limits CPU {lim.cpu_max} / GPU {lim.gpu_max} °C, T_ref {lim.cpu_ref} / {lim.gpu_ref} °C.", ""]
    if len(R):
        cols = ["throttle_gpu_s", "work_rate", "j_per_unit", "energy_wh", "throttle_s", "peak_gpu_c", "peak_cpu_c", "above_ref_s", "fan_duty_mean",
                "levoit_mean", "shield_activations"]
        lines += ["Means per cell:", "", R.groupby(["trace", "controller"])[cols].mean().round(3).to_markdown(), ""]
    if len(P):
        pj = P[P["metric"].isin(["throttle_gpu_s", "work_rate", "j_per_unit", "peak_gpu_c"])]
        lines += ["Paired difference vs C0 (mean, bootstrap 95 % CI):", "",
                  pj[["trace", "controller", "metric", "n", "mean_diff", "rel_change", "ci_lo", "ci_hi"]].round(4).to_markdown(index=False), ""]
    if len(cs):
        lines += [f"Carbon-aware job shift (deadline 8 h, synthetic carbon trace until the passive log exists): "
                  f"mean gCO2 per job {cs['gco2_announced'].mean():.2f} at the announced time vs "
                  f"{cs['gco2_shifted'].mean():.2f} shifted ({(1 - cs['gco2_shifted'].sum() / cs['gco2_announced'].sum()):.1%} less).", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
