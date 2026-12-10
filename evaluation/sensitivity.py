"""Sensitivity of C4 - C3 (value of workload awareness) and C4 - C7 (value of the Levoit), simulation
only (design: "Predicted effect sizes", diagnosis of 9 Dec 2026): announcement lead, lambda_e,
lambda_t, kappa_gpu (plant and planner alike, a factor on the run's value), a hot room inside the
training range, a longer load. 4 paired seeds per cell, model run fit3_rc.

    KAPPA_BASE=1.746 python -m evaluation.sensitivity evaluation/results/sens_diag/sens1.csv base kappa0 ...

The runs of 9 Dec 2026 used KAPPA_BASE 1.746 W/K (the OLS value, before fit3_rc's was set to 0).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SEEDS = [1, 2, 3, 4]
CTRLS = ["C0", "C3", "C4", "C7"]


def traces():
    from evaluation.traces import TRACES, Event, Trace
    t = dict(TRACES)
    # a long idle lead-in so leads up to 10 min fit inside the trace (controller starts at t = 0)
    t["T1x"] = Trace("T1x", (Event(660, 300, "furmark"), Event(1260, 300, "furmark")), length_s=1800)
    t["T4x"] = Trace("T4x", (Event(660, 420, "llm"), Event(1260, 420, "llm")), length_s=1800)
    t["T1long"] = Trace("T1long", (Event(120, 900, "furmark"),), length_s=1200)
    return t


VARIANTS = {
    # name: (traces, mpc overrides, kappa scale, amb range, lead_s or None)
    "base": (["T1", "T4"], {}, 1.0, None, None),
    "kappa0": (["T1", "T4"], {}, 0.0, None, None),
    "kappa025": (["T1", "T4"], {}, 0.25, None, None),
    "lambda_e_x0.1": (["T1", "T4"], {"lambda_e": 0.0001}, 1.0, None, None),
    "lambda_e_x10": (["T1", "T4"], {"lambda_e": 0.01}, 1.0, None, None),
    "lambda_t_x10": (["T1", "T4"], {"lambda_t": 10.0}, 1.0, None, None),
    "hot": (["T1", "T4"], {}, 1.0, (24.0, 24.3), None),
    "long": (["T1long"], {}, 1.0, None, None),
    "lead120x": (["T1x", "T4x"], {}, 1.0, None, 120.0),
    "lead600x": (["T1x", "T4x"], {}, 1.0, None, 600.0),
    # combinations with the leakage removed
    "k0_hot": (["T1", "T4"], {}, 0.0, (24.0, 24.3), None),
    "k0_long": (["T1long"], {}, 0.0, None, None),
    "k0_lead120x": (["T1x", "T4x"], {}, 0.0, None, 120.0),
    "k0_lead600x": (["T1x", "T4x"], {}, 0.0, None, 600.0),
    "k0_lambda_e_x0.1": (["T1", "T4"], {"lambda_e": 0.0001}, 0.0, None, None),
    "k0_lambda_t_x10": (["T1", "T4"], {"lambda_t": 10.0}, 0.0, None, None),
    "k0_hot_long": (["T1long"], {}, 0.0, (24.0, 24.3), None),
}


def cell(variant, ctrl, trace_name, kappa_base=None):
    import torch
    torch.set_num_threads(1)
    from controller.core import load_config
    from controller.mpc.forecast import JobProfiles
    from controller.shield.shield import Shield
    from evaluation.matrix import make_controller
    from evaluation.metrics import run_metrics
    from evaluation.sim import SimConfig, simulate, to_frame
    from model.bundle import load_bundle
    trs, ov, ks, amb, lead = VARIANTS[variant]
    b = load_bundle("fit3_rc")
    if kappa_base is not None:
        b.wall.kappa_gpu = kappa_base
    b.wall.kappa_gpu *= ks
    cfg = load_config()
    for k, v in ov.items():
        setattr(cfg.mpc, k, v)
    prof = JobProfiles.load(b.path / "job_profiles.json")
    c = make_controller(ctrl, b, cfg, prof)
    tr = traces()[trace_name]
    if lead is not None:
        tr = replace(tr, lead_s=lead)
    sh = Shield(cfg.limits, cfg.shield, levoit=c.uses_levoit) if c.uses_experiment_config else None
    log = simulate(b, c, tr, np.asarray(SEEDS), SimConfig(amb_range=amb), sh)
    fr = to_frame(log, SEEDS, ctrl, trace_name)
    fr["work"] = log.work.T.reshape(-1)
    rows = []
    for s in SEEDS:
        df = fr[fr.run == s]
        m = run_metrics(df, cfg.limits, b.sig.period_s)
        ev0 = tr.events[0].start_s
        pre = df[(df.t >= ev0 - 30) & (df.t < ev0)]
        m.update({"variant": variant, "controller": ctrl, "trace": trace_name, "seed": s,
                  "gpu_at_start": float(pre.t_gpu_die.mean()), "duty_gpu_pre": float(pre.duty_gpu.mean()),
                  "levoit_pre": float(pre.levoit.mean())})
        rows.append(m)
    return rows


def main():
    out = sys.argv[1]
    vs = sys.argv[2:]
    jobs = [(v, c, t) for v in vs for t in VARIANTS[v][0] for c in CTRLS]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 16))) as ex:
        kb = float(os.environ["KAPPA_BASE"]) if "KAPPA_BASE" in os.environ else None
        futs = {ex.submit(cell, *j, kb): j for j in jobs}
        for f in as_completed(futs):
            rows += f.result()
            print(futs[f], f"{time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
