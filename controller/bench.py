"""Solve-time benchmark of the MPC (design: "Real time": p50, p99, deadline misses, target p99 < 1 s).

    python -m controller.bench --run main --steps 200 [--samples 256] [--threads 1]

Runs the planner alone (B = 1) from states drawn along a simulated T1 trace, pinned to `threads`
CPU threads as on the rig. Run it on the hub too, if torch installs there, to test the
controller-on-the-hub alternative.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from model.bundle import load_bundle

from .core import Action, load_config
from .mpc.cem import Planner


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--samples", type=int)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    cfg = load_config()
    if a.samples:
        cfg.mpc.samples = a.samples
    torch.set_num_threads(a.threads or cfg.mpc.threads)
    b = load_bundle(a.run or cfg.model_run)
    pl = Planner(b, cfg)
    rng = np.random.default_rng(0)
    N = cfg.mpc.horizon
    times = []
    mu = None
    for k in range(a.steps):
        x0 = np.zeros((1, 15))
        x0[0, :2] = rng.uniform(10, 55, 2)
        x0[0, 2:4] = x0[0, :2] * 0.6
        x0[0, 4:10] = rng.uniform(0, 8, 6)
        p = np.tile([[rng.uniform(10, 170), rng.uniform(25, 450)]], (1, N, 1))
        cur = Action.make(1, int(rng.integers(0, 13)), rng.integers(0, 8, 3) * 10)
        t0 = time.perf_counter()
        _, _, mu = pl.solve(x0, [22.0], p, np.ones((1, N)), cur, [True], [60.0], mu, k)
        times.append(time.perf_counter() - t0)
    t = np.asarray(times)
    print(f"{a.steps} solves, {cfg.mpc.samples} samples x {cfg.mpc.iterations} iterations, horizon {N}, "
          f"{torch.get_num_threads()} thread(s): p50 {np.percentile(t, 50) * 1000:.0f} ms, "
          f"p99 {np.percentile(t, 99) * 1000:.0f} ms, max {t.max() * 1000:.0f} ms, "
          f"misses (> {cfg.mpc.deadline_s} s) {int((t > cfg.mpc.deadline_s).sum())}")


if __name__ == "__main__":
    main()
