"""Fit and compare the dynamics models on the excitation sessions (design: "Learned dynamics model").

    python -m model.train data/processed/excite1 data/processed/excite2 --name m1
    python -m model.train data/processed/excite1 data/processed/excite2 --name m1 --test data/processed/eval1
    python -m model.train data/processed/synth1 data/processed/synth2 --name synth --quick

Sessions are given in time order. Validation is the last hour of the last session (20 min buffer
discarded); held-out LLM blocks are cut from train and validation. --test sessions (the C0
evaluation runs, with T4) are scored once, at the end.

Fits: persistence, N4SID, RC-only and RC + residual, each grey-box model trained one-step and
multi-step. The main model is RC + residual (multi-step) unless it fails to beat RC-only on
validation at 60 steps, in which case RC-only is kept and the report says so. Writes
model/runs/<name>/: thermal.pt (main model), variants/*.pt, n4sid.json, wall.json, norm.json,
meta.json, horizon.csv (error vs horizon per model) and report.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import fit
from .bundle import RUNS, Bundle, new_model
from .data import FAN_NAMES, Y_NAMES, Norm, load_session, load_signals, split_sessions
from .n4sid import n4sid
from .power import ActuatorPower, WallModel, fit_leakage
from .thermal import BOUNDS


def wall_fit(segs, sig) -> WallModel:
    ex = pd.concat([s.extra for s in segs])
    w = np.concatenate([s.w for s in segs])
    u = np.concatenate([s.u for s in segs])
    y = np.concatenate([s.y for s in segs])
    floors = np.array([sig.fans[f].floor for f in FAN_NAMES])
    offs = ex[["off_chassis", "off_cpu", "off_gpu"]].to_numpy(float)
    duty = np.minimum(100, floors + np.nan_to_num(offs))
    act = ActuatorPower.from_power_map(floors=dict(zip(FAN_NAMES, floors)))
    wm = WallModel(act=act).fit(ex["p_wall"].to_numpy(float), w[:, 0], w[:, 1], duty, u[:, 0])
    lk = fit_leakage(y[:, 1], w[:, 1], ex["workload"].to_numpy(), u[:, 3])
    wm.kappa_gpu = lk["kappa"]
    wm.leak_fit = lk
    return wm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="data/processed/<session> folders, in time order")
    ap.add_argument("--name", required=True)
    ap.add_argument("--test", nargs="*", default=[], help="test sessions, scored once")
    ap.add_argument("--val-last-min", type=float, default=60)
    ap.add_argument("--buffer-min", type=float, default=20)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--quick", action="store_true", help="few iterations (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amb", nargs="+", default=None, metavar="COLUMN",
                    help="override the ambient reference columns of signals.toml (e.g. sensors_array.t_amb); "
                         "saved in meta.json, so the controller and simulator use the same reference")
    ap.add_argument("--bounded", action="store_true",
                    help="physical bounds on C_e, C_ac and the Levoit side coupling (model.thermal.BOUNDS)")
    ap.add_argument("--rc-only", action="store_true", help="skip the residual variants; RC multi-step is the main model")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    sig = load_signals()
    if a.amb:
        sig.columns["t_amb"] = list(a.amb)
    iters = 60 if a.quick else a.iters
    sessions = [load_session(p, sig) for p in a.sessions]
    sp = split_sessions(sessions, a.val_last_min * 60, a.buffer_min * 60, sig.period_s)
    print("split:", sp.info)
    if not sp.train or not sp.val:
        raise SystemExit("need training and validation segments (check the sessions and the split)")
    norm = Norm.fit(sp.train)
    loss_scale = ([sig.loss_scale_c[k] for k in Y_NAMES] if sig.loss_scale_c else None)
    tr = [fit.to_tensors(s, sig.period_s) for s in sp.train]
    va = [fit.to_tensors(s, sig.period_s) for s in sp.val]
    out = RUNS / a.name
    (out / "variants").mkdir(parents=True, exist_ok=True)

    # N4SID
    pieces = fit.n4sid_pieces(tr)
    ss = n4sid(pieces)
    ss.save(out / "n4sid.json")
    rho = float(max(abs(np.linalg.eigvals(ss.A))))
    print(f"N4SID: order {ss.n}, spectral radius {rho:.4f}")

    # grey-box variants
    reports = {}
    models = {}
    variants = (("rc_onestep", False, "onestep", None),
                ("rc_multistep", False, "multistep", None),
                ("rcres_onestep", True, "onestep", "rc_onestep"),
                ("rcres_multistep", True, "multistep", "rc_multistep"))
    for name, residual, mode, init in variants[:2] if a.rc_only else variants:
        print(f"training {name}")
        m = new_model(sig, residual, norm, bounded=a.bounded)
        if init:
            m.rc.load_state_dict(models[init].rc.state_dict())
        reports[name] = fit.train(m, tr, va, norm, mode, iters=iters, seed=a.seed,
                                  max_L=60 if not a.quick else 24, loss_scale=loss_scale)
        models[name] = m
        torch.save(m.state_dict(), out / "variants" / f"{name}.pt")

    # error vs horizon on validation (and test, once)
    preds = {"persistence": fit.predict_persistence, "n4sid": fit.predict_n4sid(ss),
             **{k: fit.predict_greybox(m) for k, m in models.items()}}
    tables = []
    for split_name, data in (("val", va),):
        for k, f in preds.items():
            t = fit.freerun_errors(f, data)
            t.insert(0, "model", k); t.insert(0, "split", split_name)
            tables.append(t)
    test_info = []
    if a.test:
        test_segs = [s for p in a.test for s in load_session(p, sig)]
        te = [fit.to_tensors(s, sig.period_s) for s in test_segs]
        test_info = sorted({str(x) for s in test_segs for x in s.extra["workload"].unique()})
        for k, f in preds.items():
            t = fit.freerun_errors(f, te)
            t.insert(0, "model", k); t.insert(0, "split", "test")
            tables.append(t)
    hz = pd.concat(tables, ignore_index=True)
    hz.to_csv(out / "horizon.csv", index=False, float_format="%.4f")

    def score(model_name, h=60, output="gpu_die"):
        r = hz[(hz.split == "val") & (hz.model == model_name) & (hz.horizon == h) & (hz.output == output)
               & (hz.segments == "all")]
        return float(r["rmse"].iloc[0]) if len(r) else float("inf")

    keep_res = not a.rc_only and score("rcres_multistep") < score("rc_multistep")
    main_name = "rcres_multistep" if keep_res else "rc_multistep"
    main_model = models[main_name]
    wm = wall_fit(sp.train, sig)
    meta = {"main": main_name, "amb_columns": sig.columns["t_amb"], "loss_scale_c": loss_scale,
            "min_samples": sig.min_samples, "residual": main_model.res is not None, "substeps": main_model.substeps,
            "residual_kept": keep_res, "bounded": a.bounded, "rc_only": a.rc_only, "sessions": a.sessions, "test": a.test, "test_workloads": test_info,
            "split": sp.info, "n4sid_order": ss.n, "n4sid_spectral_radius": rho,
            "val_rmse_gpu_60": {k: score(k) for k in preds}, "val_rmse_cpu_60": {k: score(k, output="cpu_die") for k in preds},
            "params": main_model.rc.as_dict(), "training": {k: {kk: v for kk, v in r.items() if kk != "history"}
                                                          for k, r in reports.items()},
            "wall": {"c0": wm.c0, "c_cpu": wm.c_cpu, "c_gpu": wm.c_gpu, "rmse_w": wm.rmse_w,
                     "kappa_gpu": wm.kappa_gpu, "actuator_power": wm.act.source}}
    Bundle(main_model, norm, wm, sig, meta, out).save()
    (out / "history.json").write_text(json.dumps({k: r["history"] for k, r in reports.items()}), encoding="utf-8")

    piv = hz[(hz.split == "val") & (hz.segments == "all") & hz.output.isin(["gpu_die", "cpu_die"])].pivot_table(
        index=["output", "model"], columns="horizon", values="rmse")
    lines = [f"# Model run `{a.name}`", "", f"Sessions: {', '.join(a.sessions)}", "",
             f"Split: {sp.info}", "",
             f"Main model: **{main_name}** (residual "
             f"{'not fitted (--rc-only)' if a.rc_only else 'kept' if keep_res else 'dropped: it did not beat RC-only on validation at 60 steps'})"
             + (f"; bounded parameters {sorted(BOUNDS)} and k_lvs <= k_lvp" if a.bounded else ""),
             "", "Validation free-run RMSE (°C) by horizon (steps of 5 s):", "", piv.round(3).to_markdown(), "",
             f"N4SID order {ss.n}, spectral radius {rho:.4f}.",
             f"Wall power: c0 {wm.c0:.1f} W, c_cpu {wm.c_cpu:.3f}, c_gpu {wm.c_gpu:.3f}, RMSE {wm.rmse_w:.1f} W; "
             f"actuator power from {wm.act.source}."]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
