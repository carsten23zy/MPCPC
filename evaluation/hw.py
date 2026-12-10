"""Hardware evaluation sessions (design: "Evaluation protocol", phase 2 of the hardware budget).

    python -m evaluation.hw plan --session 1                  # the randomised order, printed
    python -m evaluation.hw run --session 1 [--only C3/T1] [--dry-run]
    python -m evaluation.hw analyse [--run main]              # metrics, paired vs C0, sim replay

Each session holds one repeat of every hardware controller x trace pair, in an order randomised by
the session number, so ambient drift falls on all controllers alike. Session 1: the main matrix
{C0, C3, C4} x {T1, T4} (6 runs of 30 min = 3 h). Session 2 is conditional: C0 and C4 on T1 and T4
again (4 runs = 2 h), only if session 1's throttle differences against C0 are too noisy to call
(e.g. a C0 run that does not throttle), or a run failed its acceptance check. Cut on 9 Dec 2026
from {C0, C3, C4} x {T1, T3, T4} + C2/T3 (10 runs) after the simulation predictions: T3 shows no
C0 throttling and every T3 effect is below the 6 % detection limit, and C2 saves no energy, so T3
and C2 stay in simulation. C7 (fans only) is simulation-only too: on hardware C4 barely uses the
Levoit, so a C7 run would repeat C4. C1 (Levoit at max) runs in simulation only: the commissioning pilot already
measured the Levoit at max against off on Stock.

One run (30 min): 8 min full cooling (offsets 100, Levoit 12; Experiment configuration), an
acceptance check at its end (GPU die and top exhaust within 1 °C of the session's reference, the
first run's pre-cool end state; pre-cool is extended up to 5 min, then the run goes ahead flagged;
until 9 Dec 2026 07:40 the check came after the settle), 2 min settling on the run's configuration with the Levoit off (the runner switches FanControl to Stock for C0/C1
through `FanControl.exe -c`), then the 20 min trace: `controller.run --mode <C>` drives the actuators while the workload blocks run and
cool-run announcements go out `lead` seconds ahead. The run folder (data/raw/eval/<C>_<T>-<time>)
gets the markers, the controller's step log and the raw export; evaluation/results/hw/manifest.jsonl
gets one line per run.

`analyse` turns every run folder into per-run and per-event metrics (energy per unit of work from
both plugs, throttle time, thermal, effort), paired differences against C0 per (session, trace),
the model's free-run error on the C3/C4 runs, and a replay of each run in the simulator (same
controller, measured load and ambient) for the per-run sim-to-real gap.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
HW_RESULTS = REPO / "evaluation" / "results" / "hw"
RAW_EVAL = REPO / "data" / "raw" / "eval"
MAIN = [(c, t) for c in ("C0", "C3", "C4") for t in ("T1", "T4")]
REPEAT = [(c, t) for c in ("C0", "C4") for t in ("T1", "T4")]    # conditional session 2
# C1 is simulation-only (the pilot covers it); C2, C7 and T3 too (design, 9 Dec 2026)
STOCK = {"C0", "C1"}
WORK_FIELD = {"furmark": "frames", "train": "images", "llm": "tokens", "cinebench": "score", "sevenzip": "mips"}
log = logging.getLogger("evaluation.hw")


def plan_session(session: int, cells=None) -> list[tuple[str, str]]:
    cells = list(cells or (MAIN if session == 1 else REPEAT))
    random.Random(10_000 + session).shuffle(cells)
    return cells


def accept(ref: dict | None, now: dict, tol: float = 1.0) -> bool:
    if ref is None:
        return True
    return all(abs(now[k] - ref[k]) <= tol for k in ("gpu_die", "exh") if np.isfinite(now.get(k, np.nan)))


# --- running --------------------------------------------------------------------------------------

def _readout() -> dict:
    """GPU die and top-exhaust means over the last 15 s, straight from InfluxDB."""
    from commissioning.common import latest
    from processing.proc_core import load_offsets
    out = {"gpu_die": np.nan, "exh": np.nan}
    try:
        nv = latest("ws_nvml", 15)
        out["gpu_die"] = float(nv["t_gpu"].mean())
        arr = latest("sensors_array", 15)
        off = load_offsets(REPO / "processing" / "sensor_offsets.toml").sensors
        cols = [c for c in ("t_top_front", "t_top_back") if c in arr]
        out["exh"] = float(np.mean([arr[c].mean() - off.get(c, 0.0) for c in cols])) if cols else np.nan
    except Exception as e:  # noqa: BLE001 - a readout failure must not stop the session
        log.warning("readout failed: %r", e)
    return out


FC_CACHE = Path(r"C:\Program Files (x86)\FanControl\Configurations\CACHE")
CONTINUE_FILE = HW_RESULTS / "continue"     # touch to pass a config prompt by hand


def _fc_config() -> str:
    """FanControl's active configuration file name ('' if unreadable)."""
    try:
        return str(json.loads(FC_CACHE.read_text(encoding="utf-8-sig")).get("CurrentConfigFileName", ""))
    except Exception:  # noqa: BLE001
        return ""


FC_EXE = Path(r"C:\Program Files (x86)\FanControl\FanControl.exe")
FC_CONFIGS = REPO / "workstation" / "config" / "fancontrol"


def _await_config(which: str, dry_run: bool) -> None:
    """Make FanControl load the `which` ('stock' / 'experiment') configuration from the repo
    (workstation/config/fancontrol/<which>.json): `FanControl.exe -c <file>` hands the file to the
    running instance (checked 9 Dec 2026: no second process, no admin needed, the repo files are not
    rewritten). The switch is confirmed from FanControl's CACHE file (CurrentConfigFileName). If it
    does not take within 60 s the runner waits for the operator to load it by hand; touching
    evaluation/results/hw/continue passes that wait."""
    if dry_run:
        log.info("dry run: FanControl stays on %s (wanted %s)", _fc_config() or "?", which)
        return
    if which not in _fc_config().lower():
        log.info("switching FanControl to %s.json (now %s)", which, _fc_config() or "?")
        try:
            subprocess.Popen([str(FC_EXE), "-c", str(FC_CONFIGS / f"{which}.json")])
        except OSError as e:
            log.warning("FanControl -c failed: %r", e)
        end = time.time() + 60
        while which not in _fc_config().lower() and time.time() < end:
            time.sleep(1)
    if which in _fc_config().lower():
        log.info("FanControl configuration %s; 10 s for it to take over", _fc_config())
        time.sleep(10)
        return
    print("\n" + "=" * 78 + f"\nACTION: load FanControl's {which.upper()} configuration "
          f"(now: {_fc_config() or '?'}). The run continues by itself once it is loaded.\n" + "=" * 78, flush=True)
    log.warning("WAITING for FanControl %s configuration (now %s)", which, _fc_config() or "?")
    CONTINUE_FILE.unlink(missing_ok=True)
    while which not in _fc_config().lower():
        if CONTINUE_FILE.exists():
            CONTINUE_FILE.unlink(missing_ok=True)
            log.warning("config prompt passed by hand (FanControl reports %s)", _fc_config() or "?")
            return
        time.sleep(2)
    log.info("FanControl configuration now %s; 10 s for it to take over", _fc_config())
    time.sleep(10)


def _announcer(trace, t0: float, link, stop: threading.Event, topic: str) -> None:
    from controller.cool_run import announce
    seq = 0
    for i, e in enumerate(trace.events):
        start = t0 + e.start_s
        if stop.wait(max(0.0, start - trace.lead_s - time.time())):
            return
        seq += 1
        link.send(topic, announce(time.time(), seq, int(t0) % 1_000_000 * 10 + i, e.label, start, e.dur_s, 0))


def run_one(ctrl: str, trace_name: str, session: int, ref: dict | None, dry_run: bool) -> dict:
    import commissioning.common as common
    from controller.core import load_config
    from controller.mqtt_io import Link

    from .traces import TRACES
    common.RUNS_DIR = RAW_EVAL
    tr = TRACES[trace_name]
    cfg = load_config()
    rig = common.Rig(f"{ctrl}_{trace_name}", dry_run)
    rec = {"session": session, "controller": ctrl, "trace": trace_name, "dir": str(rig.dir)}
    try:
        _await_config("experiment", dry_run)
        rig.mark("phase", "precool")
        rig.set_fans(100, 100, 100)
        rig.set_levoit(12)
        rig.sleep(480, "pre-cool")
        # acceptance at the end of pre-cool (deviation, 9 Dec 2026): the full-cooling end state is
        # reproducible (runs 1-2: GPU 28.0/28.0, exhaust 24.06/24.33 C), while after a loaded run the
        # 2 min floor-fan settle drifts upwards as stored heat leaks out, so extending the settle moved
        # away from a cold-start reference. Missing it extends the pre-cool, which converges.
        state = _readout() if not dry_run else {"gpu_die": np.nan, "exh": np.nan}
        tries = 0
        while not dry_run and not accept(ref, state) and tries < 5:
            log.info("not within 1 °C of the reference (%s vs %s): pre-cooling 60 s more", state, ref)
            rig.sleep(60, "pre-cool")
            state = _readout()
            tries += 1
        rec.update(start_state=state, accepted=bool(accept(ref, state)), extra_precool_s=60 * tries)
        rig.mark("phase", "settle")
        if ctrl in STOCK:
            rig.release_fans()
            _await_config("stock", dry_run)
        else:
            rig.set_fans(0, 0, 0)
        rig.set_levoit(0)
        rig.sleep(120, "settle")
        rec["settle_state"] = _readout() if not dry_run else {"gpu_die": np.nan, "exh": np.nan}
        # hand the actuators to the controller
        rig.release_fans()
        with rig._lock:
            rig.levoit = None
        logf = rig.dir / "controller.jsonl"
        cmd = [sys.executable, "-m", "controller.run", "--mode", ctrl, "--minutes", str(tr.length_s / 60 + 0.5),
               "--log-file", str(logf), "--on-exit-levoit", "0"] + (["--dry-run"] if dry_run else [])
        proc = subprocess.Popen(cmd, cwd=REPO)
        time.sleep(6)
        t0 = time.time()
        rig.mark("trace", "start", trace=trace_name, controller=ctrl)
        rec["t_start"] = t0
        stop = threading.Event()
        link = Link(cfg.raw["mqtt"], username="workstation", password_env="WS_MQTT_PASS",
                    client_id="ws-eval-announce", dry_run=dry_run)
        th = threading.Thread(target=_announcer, args=(tr, t0, link, stop, cfg.raw["run"]["announce_topic"]),
                              daemon=True)
        th.start()
        for e in tr.events:
            rig.sleep(max(0.0, e.start_s - (time.time() - t0)), "idle")
            rig.run_block(e.label, e.dur_s - max(0.0, (time.time() - t0) - e.start_s))
        rig.sleep(max(0.0, tr.length_s - (time.time() - t0)), "idle")
        rec["t_end"] = time.time()
        rig.mark("trace", "end")
        stop.set()
        link.close()
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
    finally:
        folder = rig.finish(levoit=0)
    rec["dir"] = str(folder)
    return rec


def cmd_run(a) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cells = plan_session(a.session)
    if a.only:
        cells = [tuple(x.split("/")) for x in a.only]
    HW_RESULTS.mkdir(parents=True, exist_ok=True)
    man = HW_RESULTS / "manifest.jsonl"
    ref_path = HW_RESULTS / f"reference-session{a.session}.json"
    ref = json.loads(ref_path.read_text()) if ref_path.is_file() else None
    done = set()
    if man.is_file():
        for line in man.read_text().splitlines():
            r = json.loads(line)
            if r.get("session") == a.session and r.get("t_end"):
                done.add((r["controller"], r["trace"]))
    for c, t in cells:
        if (c, t) in done and not a.redo:
            log.info("%s/%s already done in session %d", c, t, a.session)
            continue
        log.info("=== session %d: %s on %s ===", a.session, c, t)
        rec = run_one(c, t, a.session, ref, a.dry_run)
        if ref is None and not a.dry_run and np.isfinite(rec["start_state"].get("gpu_die", np.nan)):
            ref = rec["start_state"]
            ref_path.write_text(json.dumps(ref))
        if not a.dry_run:
            with open(man, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=float) + "\n")


# --- analysis -------------------------------------------------------------------------------------

def run_frame(folder: Path, t0: float, t1: float, sig=None) -> pd.DataFrame:
    """Per-step table for one run window from its raw export (5 s blocks, offsets applied). sig:
    the model run's signals (its ambient reference); default signals.toml."""
    from model.data import load_signals, model_frame
    from processing.blocks5s import read_raw
    from processing.proc_core import build_blocks, load_config, load_offsets
    cfg = load_config(REPO / "processing" / "sources.toml")
    raw = read_raw(folder, cfg)
    blocks = build_blocks(raw, cfg, load_offsets(REPO / "processing" / "sensor_offsets.toml"))
    sig = sig or load_signals()
    f = model_frame(blocks, sig)
    w = f[(f.index >= pd.Timestamp(t0, unit="s", tz="UTC")) & (f.index < pd.Timestamp(t1, unit="s", tz="UTC"))].copy()
    out = pd.DataFrame({"t_cpu_die": w["cpu_die"], "t_gpu_die": w["gpu_die"], "p_wall": w["p_wall"],
                        "p_lev": w["p_levoit"].fillna(0), "levoit": w["levoit"], "label": w["workload"].replace("", "idle"),
                        "amb": w["t_amb"], "p_cpu": w["p_cpu"], "p_gpu": w["p_gpu"]}, index=w.index)
    out["thr_gpu"] = w["thr_gpu_thermal"]
    out["thr_cpu"] = w["thr_cpu_thermal"]
    for f_, col in (("chassis", "rpm_chassis"), ("cpu", "rpm_cpu"), ("gpu", "rpm_gpu")):
        out[f"rpm_{f_}"] = w[col]
        tab = sig.fans[f_].duty_rpm
        out[f"duty_{f_}"] = np.interp(w[col], tab[:, 1], tab[:, 0])     # duty from RPM (Stock has no offsets)
    # work units from cooling/jobs/perf, spread over the 5 s blocks of each run
    out["work"] = 0.0
    perf_f = folder / "jobs.perf.parquet"
    if perf_f.is_file():
        perf = pd.read_parquet(perf_f)
        for _, r in perf.iterrows():
            lab = r.get("label")
            fld = WORK_FIELD.get(lab)
            if fld is None or fld not in r or not np.isfinite(r[fld]):
                continue
            t_end = pd.Timestamp(r["time"]).tz_convert("UTC") if pd.Timestamp(r["time"]).tzinfo else pd.Timestamp(r["time"], tz="UTC")
            t_beg = t_end - pd.Timedelta(seconds=float(r.get("run_s", 5)))
            m = (out.index >= t_beg.floor("5s")) & (out.index < t_end)
            if m.any():
                out.loc[m, "work"] += float(r[fld]) / m.sum()
    return out


def _cmd_switches(path: Path, t0: float, t1: float) -> int:
    """Commanded Levoit level changes inside [t0, t1) from the controller's step log."""
    if not path.is_file():
        return 0
    lv = [s["levoit"] for s in map(json.loads, filter(str.strip, path.read_text().splitlines()))
          if t0 <= s.get("ts", 0) < t1 and s.get("levoit") is not None]
    return int(sum(a != b for a, b in zip(lv, lv[1:])))


def _continuous_rate(folder: Path, t0: float, t1: float, df: pd.DataFrame, m: dict) -> dict:
    """Throughput not quantised by whole benchmark iterations (deviation, 9 Dec 2026, fixed before
    any paired difference): work_rate counts completed iterations, and one llm iteration is 164,480
    tokens (about 2.7 % of a T4 run), coarser than the effects looked for. work_rate_cont = work of
    the iterations that ended inside the trace / their summed run_s; j_per_unit_cont = trace energy
    / (work_rate_cont x load seconds), i.e. j_per_unit with the iteration count replaced by the
    continuous rate. Same rule for every run and label; the whole-iteration metrics stay reported."""
    out = {"work_rate_cont": float("nan"), "j_per_unit_cont": float("nan")}
    f = folder / "jobs.perf.parquet"
    if not f.is_file():
        return out
    perf = pd.read_parquet(f)
    t = pd.to_datetime(perf["time"], utc=True)
    perf = perf[(t >= pd.Timestamp(t0, unit="s", tz="UTC")) & (t < pd.Timestamp(t1, unit="s", tz="UTC"))]
    units = secs = 0.0
    for _, r in perf.iterrows():
        fld = WORK_FIELD.get(r.get("label"))
        if fld is None or fld not in r or not np.isfinite(r[fld]) or not np.isfinite(r.get("run_s", np.nan)):
            continue
        units += float(r[fld])
        secs += float(r["run_s"])
    if secs <= 0:
        return out
    rate = units / secs
    lab = df["label"].fillna("").astype(str)
    load_s = float(((lab != "") & (lab != "idle")).sum() * 5.0)
    e_j = m["energy_wh"] * 3600
    out.update(work_rate_cont=rate, j_per_unit_cont=e_j / (rate * load_s) if load_s > 0 else float("nan"))
    return out


def cmd_analyse(a) -> None:
    from controller.core import load_config

    from .metrics import event_metrics, paired, run_metrics
    man = HW_RESULTS / "manifest.jsonl"
    if not man.is_file():
        raise SystemExit(f"no hardware runs yet ({man})")
    lim = load_config().limits
    sig = None
    if a.run:
        from model.bundle import load_bundle
        sig = load_bundle(a.run).sig        # same ambient reference as the model the replay uses
    runs, events, frames = [], [], []
    for line in man.read_text().splitlines():
        r = json.loads(line)
        if not r.get("t_end"):
            continue
        df = run_frame(Path(r["dir"]), r["t_start"], r["t_end"], sig)
        if df.empty:
            log.warning("no data for %s", r["dir"])
            continue
        m = run_metrics(df, lim)
        # levoit_switches counts measured level changes (each IR step on the way to a target);
        # the controller's actuation effort is the commanded changes, from its step log
        m["levoit_cmd_switches"] = _cmd_switches(Path(r["dir"]) / "controller.jsonl", r["t_start"], r["t_end"])
        m.update(_continuous_rate(Path(r["dir"]), r["t_start"], r["t_end"], df, m))
        m.update({k: r[k] for k in ("session", "controller", "trace")}, accepted=r.get("accepted"),
                 seed=r["session"])
        runs.append(m)
        ev = event_metrics(df)
        ev["controller"], ev["trace"], ev["session"] = r["controller"], r["trace"], r["session"]
        events.append(ev)
        df["controller"], df["trace"], df["session"] = r["controller"], r["trace"], r["session"]
        frames.append(df.reset_index())
    R = pd.DataFrame(runs)
    out = HW_RESULTS
    R.to_csv(out / "runs.csv", index=False, float_format="%.5g")
    pd.concat(events).to_csv(out / "events.csv", index=False, float_format="%.5g")
    F = pd.concat(frames, ignore_index=True)
    F.to_parquet(out / "steps.parquet")
    from .metrics import PRIMARY
    P = paired(R, keys=("trace", "seed"),
               metrics=[*PRIMARY, "work_rate_cont", "j_per_unit_cont", "energy_wh", "throttle_s", "throttle_cpu_s",
                        "peak_gpu_c", "peak_cpu_c", "above_ref_s", "fan_duty_mean", "levoit_mean",
                        "levoit_cmd_switches", "gco2"])
    P.to_csv(out / "paired.csv", index=False, float_format="%.5g")
    if a.run:
        gap = sim_replay(a.run, F, R)
        gap.to_csv(out / "sim_gap.csv", index=False, float_format="%.5g")
        print(gap.groupby("controller")[[c for c in gap.columns if c.endswith("_gap")]].mean().round(3).to_string())
        cmd_modelcheck(a.run)
    print(R.groupby(["trace", "controller"])[["throttle_gpu_s", "work_rate", "j_per_unit", "peak_gpu_c", "energy_wh"]].mean().round(3))


def cmd_modelcheck(run: str) -> None:
    mc = model_check(run)
    mc.to_csv(HW_RESULTS / "model_check.csv", index=False, float_format="%.4f")
    sel = mc[(mc.segments == "all") & mc.output.isin(["gpu_die", "cpu_die"])]
    print(sel.pivot_table(index=["output", "model", "trace", "controller"], columns="horizon", values="rmse").round(2))


def model_check(run: str, lead_s: float = 300.0) -> pd.DataFrame:
    """The model's free-run error on the hardware runs (design: "Closed-loop check"): under MPC the
    actuators move differently from the excitation sessions, so the planner's model is scored where
    the controller actually drove it. Same scoring as validation (model.fit.freerun_errors: start
    from the measured state, true inputs and disturbances, no measurements re-injected), on each
    run's 20 min trace. The segment starts lead_s before the trace so the first scored start (60
    blocks in) falls at the trace start. C0 runs are the stock-actuation test set; persistence is
    scored alongside as the floor."""
    from model import fit
    from model.bundle import load_bundle
    from model.data import model_frame, segments
    from processing.blocks5s import read_raw
    from processing.proc_core import build_blocks, load_config as load_proc, load_offsets
    b = load_bundle(run)
    cfg = load_proc(REPO / "processing" / "sources.toml")
    offs = load_offsets(REPO / "processing" / "sensor_offsets.toml")
    preds = {"rc (" + run + ")": fit.predict_greybox(b.model), "persistence": fit.predict_persistence}
    tables = []
    for line in (HW_RESULTS / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("t_end"):
            continue
        f = model_frame(build_blocks(read_raw(Path(r["dir"]), cfg), cfg, offs), b.sig)
        t0 = pd.Timestamp(r["t_start"] - lead_s, unit="s", tz="UTC")
        t1 = pd.Timestamp(r["t_end"], unit="s", tz="UTC")
        segs = segments(f[(f.index >= t0) & (f.index < t1)], r["controller"], b.sig.period_s)
        data = [fit.to_tensors(s, b.sig.period_s) for s in segs]
        for name, p in preds.items():
            t = fit.freerun_errors(p, data, every=1)
            if t.empty:
                log.warning("no scorable blocks for %s", r["dir"])
                continue
            t.insert(0, "model", name)
            for k in ("trace", "controller", "session"):
                t.insert(0, k, r[k])
            tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def sim_replay(run: str, F: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """Replay each hardware run in the simulator: same controller and trace, its measured load and
    ambient. Gap = simulated minus measured, per run, for peak temperatures, time above T_ref and
    energy."""
    from controller.core import load_config
    from controller.mpc.forecast import JobProfiles
    from controller.shield.shield import Shield
    from model.bundle import load_bundle

    from .matrix import make_controller
    from .metrics import run_metrics
    from .sim import SimConfig, simulate
    from .traces import TRACES
    b = load_bundle(run)
    cfg = load_config()
    prof = JobProfiles.load(b.path / "job_profiles.json")
    rows = []
    for (sess, ctrl, trace), g in F.groupby(["session", "controller", "trace"]):
        tr = TRACES[trace]
        n = int(tr.length_s / b.sig.period_s)
        p = g[["p_cpu", "p_gpu"]].ffill().bfill().to_numpy(float)[:n]
        if len(p) < n:
            p = np.concatenate([p, np.repeat(p[-1:], n - len(p), axis=0)])
        c = make_controller(ctrl, b, cfg, prof)
        sh = Shield(cfg.limits, cfg.shield, levoit=c.uses_levoit) if c.uses_experiment_config else None
        log_ = simulate(b, c, tr, np.array([int(sess)]), SimConfig(mismatch=0.0), sh,
                        trace_power=p[:, None, :], amb_const=np.array([float(g["amb"].mean())]))
        sim_df = pd.DataFrame({"t_cpu_die": log_.y[:, 0, 0], "t_gpu_die": log_.y[:, 0, 1], "p_wall": log_.p_wall[:, 0],
                               "p_lev": log_.p_lev[:, 0], "work": log_.work[:, 0], "levoit": log_.levoit[:, 0],
                               "label": log_.labels})
        ms = run_metrics(sim_df, cfg.limits)
        mh = R[(R.session == sess) & (R.controller == ctrl) & (R.trace == trace)].iloc[0]
        row = {"session": sess, "controller": ctrl, "trace": trace}
        for k in ("peak_gpu_c", "peak_cpu_c", "above_ref_s", "energy_wh"):
            row[f"{k}_hw"], row[f"{k}_sim"] = float(mh[k]), float(ms[k])
            row[f"{k}_gap"] = float(ms[k] - mh[k])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--session", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--session", type=int, required=True)
    r.add_argument("--only", nargs="*", help="cells like C3/T1")
    r.add_argument("--redo", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    an = sub.add_parser("analyse")
    an.add_argument("--run", help="model run for the simulator replay (sim-to-real gap)")
    mc = sub.add_parser("modelcheck", help="the model's free-run error on the hardware runs")
    mc.add_argument("--run", required=True)
    a = ap.parse_args()
    if a.cmd == "modelcheck":
        cmd_modelcheck(a.run)
        return
    if a.cmd == "plan":
        for i, (c, t) in enumerate(plan_session(a.session), 1):
            print(f"{i:2d}. {c} on {t}  ({'Stock' if c in STOCK else 'Experiment'} configuration)")
        print(f"{len(plan_session(a.session))} runs x 30 min")
    elif a.cmd == "run":
        cmd_run(a)
    else:
        cmd_analyse(a)


if __name__ == "__main__":
    main()
