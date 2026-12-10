"""Sensor lag test (design: Sensor lag). Two ways:

Finger (on the mounts, no unmounting):

    python -m commissioning.sensor_lag finger --sensor amb --levoit 0
    python -m commissioning.sensor_lag finger --sensor lev_out --levoit 6
    python -m commissioning.sensor_lag analyse data/raw/commissioning/lag_finger_amb-<stamp>

Hold a fingertip on the board until a live readout shows it has stopped rising (a few °C above its
air), lift it cleanly, press Enter at that moment, and step back: the board cools back to its air,
and its first-order time constant is fitted (the first --skip-s seconds, where the finger's uneven
heating through the PCB fades, are left out; a refit from 3x that point checks it). Repeated --repeats times per sensor. `amb` sits in
still air (an upper bound); `lev_out` in the Levoit's stream, the airflow the model's lagged
sensors see. Each release goes to commissioning/results/sensor_lag.csv.

Step (the original plan: warm boards moved by hand into the Levoit's stream):

    python -m commissioning.sensor_lag run [--record-min 5] [--levoit 12]

Each response is fitted with y = y_inf + (y0 - y_inf) exp(-(t - d)/tau); compare tau with the 5 s
sample period and the case-air time constant.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from .comm_core import release_fit, step_fits
from .common import RESULTS_DIR, Rig, latest, load_run, prompt, raw_array, save_result, setup_logging

LAG_CSV = RESULTS_DIR / "sensor_lag.csv"


def analyse_step(folder: Path, markers, raw) -> None:
    step = next((m for m in markers if m["class"] == "step"), None)
    if step is None:
        raise SystemExit("no step marker in this run")
    end = next(m["ts"] for m in markers if m["mode"] == "end")
    fits = step_fits(raw_array(raw), step["ts"], after_s=end - step["ts"])
    tab = pd.DataFrame([f.__dict__ for f in fits])
    lines = [f"Sensor lag (first-order fit after the step at {pd.Timestamp(step['ts'], unit='s'):%H:%M:%S} UTC)",
             tab[["field", "tau_s", "delay_s", "step_c", "rmse", "ok", "note"]].to_string(
                 index=False, float_format=lambda v: f"{v:.2f}")]
    good = tab[tab["ok"]]
    if len(good):
        lines.append(f"tau: median {good['tau_s'].median():.1f} s, range {good['tau_s'].min():.1f}-"
                     f"{good['tau_s'].max():.1f} s vs the 5 s sample period; a sensor with tau well above "
                     "the case-air time constant biases the model (give it a sensor state in the EKF)")
    save_result(folder, "lag", "\n".join(lines))


def analyse_finger(folder: Path, markers, raw, skip_s: float) -> None:
    arr = raw_array(raw)
    rel = [m for m in markers if m["class"] == "release"]
    ends = sorted(m["ts"] for m in markers if m["class"] in ("hold", "release") or m["mode"] == "end")
    rows = []
    for m in rel:
        t_end = next((t for t in ends if t > m["ts"]), m["ts"] + 600)
        f = release_fit(arr, f"t_{m['sensor']}", m["ts"], t_end, skip_s)
        late = release_fit(arr, f"t_{m['sensor']}", m["ts"], t_end, 3 * skip_s, min_step_c=0.3)
        if f.ok and late.tau_s == late.tau_s and abs(late.tau_s - f.tau_s) > 0.2 * f.tau_s:
            f.note = (f"tau {late.tau_s:.1f} s when fitted from {3 * skip_s:g} s: the start is not first "
                      "order yet; rerun analyse with a larger --skip-s")
        rows.append({"tau_late_s": late.tau_s, "run": folder.name, "sensor": m["sensor"], "repeat": m["repeat"], "levoit": m["levoit"],
                     "release_utc": f"{pd.Timestamp(m['ts'], unit='s'):%Y-%m-%d %H:%M:%S}",
                     "record_s": round(t_end - m["ts"]), **{k: v for k, v in f.__dict__.items() if k != "field"}})
    if not rows:
        raise SystemExit("no release marker in this run")
    tab = pd.DataFrame(rows)
    cols = ["sensor", "repeat", "levoit", "tau_s", "tau_late_s", "delay_s", "step_c", "rmse", "ok", "note"]
    lines = [f"Sensor lag, finger release (first-order fit from {skip_s:g} s after each release)",
             tab[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}")]
    for s, g in tab[tab["ok"]].groupby("sensor"):
        lines.append(f"{s}: tau median {g['tau_s'].median():.1f} s over {len(g)} release(s), range "
                     f"{g['tau_s'].min():.1f}-{g['tau_s'].max():.1f} s (Levoit level {int(g['levoit'].iloc[0])})")
    save_result(folder, "lag", "\n".join(lines))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(LAG_CSV) if LAG_CSV.is_file() else pd.DataFrame()
    if len(old):
        old = old[old["run"] != folder.name]           # re-analysing a run replaces its rows
    pd.concat([old, tab], ignore_index=True).to_csv(LAG_CSV, index=False, float_format="%.3f")
    print(f"saved {LAG_CSV}")


def analyse(folder: Path, skip_s: float = 10.0) -> None:
    markers, raw = load_run(folder)
    if any(m["class"] == "release" for m in markers):
        analyse_finger(folder, markers, raw, skip_s)
    else:
        analyse_step(folder, markers, raw)


def _reading(sensor: str) -> float | None:
    try:
        d = latest("sensors_array", 8)
        v = d[f"t_{sensor}"].dropna()
        return float(v.iloc[-1]) if len(v) else None
    except Exception:  # a live readout is a convenience only
        return None


def wait_with_readout(sensor: str, dry_run: bool) -> bool:
    """Print the sensor every ~3 s until Enter (True) or q (False)."""
    if dry_run or sys.platform != "win32":
        return input("> Press Enter at the moment you lift your finger (q to abort): ").strip() != "q"
    import msvcrt
    print("> Live readout below. Press Enter at the moment you lift your finger (q to abort).", flush=True)
    hist: list[tuple[float, float]] = []
    nxt = 0.0
    while True:
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                return True
            if ch.lower() == "q":
                return False
        if time.time() >= nxt:
            v = _reading(sensor)
            if v is not None:
                hist.append((time.time(), v))
                old = [x for t, x in hist if t <= time.time() - 15]
                rise = f"   change over 15 s {v - old[-1]:+.2f} C" if old else ""
                print(f"  {sensor}: {v:6.2f} C{rise}", flush=True)
            nxt = time.time() + 3
        time.sleep(0.05)


def finger(sensor: str, levoit: int, repeats: int, record_min: float, settle_s: float, skip_s: float,
           dry_run: bool) -> None:
    rig = Rig(f"lag_finger_{sensor}", dry_run)
    try:
        rig.set_levoit(levoit)
        rig.mark("step", "levoit_on", level=levoit)
        if levoit > 0:
            print(f"Levoit -> {levoit}; waiting {settle_s:g} s for its motor and the stream to settle.")
            rig.sleep(settle_s, "settling")
        base = None if dry_run else _reading(sensor)
        if base is not None:
            print(f"{sensor} now reads {base:.2f} C")
        for r in range(1, repeats + 1):
            if prompt(f"Release {r} of {repeats}, sensor `{sensor}` (Levoit {levoit}).\n"
                      f"1. Press Enter, then put a fingertip flat on the `{sensor}` board, over the sensor chip,\n"
                      "   without moving the board or blocking its air with your hand more than you must.\n"
                      "2. Hold it until the readout stops rising (change over 15 s under about +0.1 C;\n"
                      "   typically 60-90 s, 5-8 C above its air).\n"
                      "3. Lift the finger cleanly, press Enter AT THAT MOMENT, and step back about 1 m:\n"
                      f"   keep your hands and body away for the {record_min:g} min recording.") == "q":
                return
            rig.mark("step", "hold", sensor=sensor, repeat=r)
            if not wait_with_readout(sensor, dry_run):
                return
            rig.mark("step", "release", sensor=sensor, repeat=r, levoit=levoit)
            rig.sleep(record_min * 60, f"recording release {r}")
            rig.check()
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=0, sources=["sensors_array", "sensors_meta", "levoit_state", "power_levoit"])
    if not dry_run:
        analyse(folder, skip_s)


def run(record_min: float, levoit: int, label: str, dry_run: bool) -> None:
    rig = Rig(f"lag{'_' + label if label else ''}", dry_run)
    try:
        rig.set_levoit(levoit)
        rig.mark("step", "levoit_on", level=levoit)
        print(f"Levoit -> {levoit}; it takes 20-40 s to reach and confirm the level.")
        if prompt("Warm the sensors in still air a few degrees above the room for about 10 min: hold the\n"
                  "bundle (or one or two boards) near the warm case top, out of the exhaust and out of the\n"
                  "Levoit's stream. Press Enter to see their current readings.") == "q":
            return
        if not dry_run:
            try:
                now = latest("sensors_array", 10)
                temps = now.filter(like="t_").mean().round(2)
                print("current readings (C):", temps.to_dict())
            except Exception as e:  # readout is a convenience only
                print(f"(no live readout: {e})")
        if prompt("The Levoit is running at its fixed place. In ONE movement, hold the sensors in its stream\n"
                  "~30 cm in front of it (between it and the front panel), then press Enter at once.\n"
                  f"Keep them still in the stream for {record_min:g} min.") == "q":
            return
        rig.mark("step", "step")
        rig.sleep(record_min * 60, "recording")
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=0, sources=["sensors_array", "sensors_meta", "levoit_state", "power_levoit"])
    if not dry_run:
        analyse(folder)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("finger", help="fingertip warm-and-release on a mounted sensor")
    f.add_argument("--sensor", required=True, help="node sensor name, e.g. amb or lev_out")
    f.add_argument("--levoit", type=int, default=0, help="Levoit level during the test (0 = off)")
    f.add_argument("--repeats", type=int, default=2)
    f.add_argument("--record-min", type=float, default=7)
    f.add_argument("--settle-s", type=float, default=60, help="wait after switching the Levoit on")
    f.add_argument("--skip-s", type=float, default=10, help="seconds after the release left out of the fit")
    f.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("run", help="warm boards moved into the Levoit's stream (original plan)")
    r.add_argument("--record-min", type=float, default=5)
    r.add_argument("--levoit", type=int, default=12)
    r.add_argument("--label", default="", help="e.g. mounted")
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    a.add_argument("--skip-s", type=float, default=10)
    args = ap.parse_args()
    if args.cmd == "finger":
        finger(args.sensor, args.levoit, args.repeats, args.record_min, args.settle_s, args.skip_s, args.dry_run)
    elif args.cmd == "run":
        run(args.record_min, args.levoit, args.label, args.dry_run)
    else:
        analyse(Path(args.folder), args.skip_s)


if __name__ == "__main__":
    main()
