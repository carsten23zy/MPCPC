"""Sensor offset and noise test: all sensors together in a closed box in still air for 30 min.

    python -m commissioning.sensor_offsets run [--minutes 30] [--settle-min 10]
    python -m commissioning.sensor_offsets analyse data/raw/commissioning/offsets-<stamp> [--write]
        [--rename c0_48=amb,c1_48=lev_out,...]

Before: bundle the sensors (boards touching or a few mm apart) in a closed box, 20 cm or more from
the ESP32, the PC and your hands, still plugged into the node. Name them first (`tname` on the
node console): the offsets are keyed by field name. A run made before naming is saved under the
final names with --rename old=new,... (keys without the t_ prefix; every sensor must be renamed).

Result (design, Time-series analysis: Sensor characterisation): each sensor's offset from the group
median and its noise SD, compared with the resolution. The offsets go to
processing/sensor_offsets.toml (version + 1), which processing/blocks5s.py subtracts; never into
the firmware. The first --settle-min minutes are dropped (box and boards settling).
"""
from __future__ import annotations

import argparse
import math
import tomllib
from datetime import date
from pathlib import Path

from .comm_core import drift, offsets_noise, window
from .common import REPO, Rig, fmt_table, load_run, prompt, raw_array, save_result, setup_logging

OFFSETS_FILE = REPO / "processing" / "sensor_offsets.toml"
SPEC_C = {0.0625: 0.5, 0.125: 2.0}      # MCP9808 +-0.5 C max; LM75 family +-2 C max


def drift_note(d: float, seconds: float, lag_spread_s: float = 30.0) -> str:
    """A common drift cancels in the offsets (each is relative to the group median at the same
    time); it biases them only through differences in sensor lag, by about rate x lag difference."""
    if d <= 0.3:
        return ""
    bias = d / max(seconds, 1.0) * lag_spread_s
    return (f"  (> 0.3 C: room drift; it biases the offsets only through lag differences, about "
            f"{bias:.3f} C for {lag_spread_s:g} s" + (", acceptable)" if bias < 0.05 else ": rerun in steadier air)"))


def parse_rename(spec: str | None) -> dict[str, str]:
    """'c0_48=amb,c1_48=lev_out' -> {'t_c0_48': 't_amb', 't_c1_48': 't_lev_out'}."""
    out: dict[str, str] = {}
    for part in filter(None, (x.strip() for x in (spec or "").split(","))):
        old, sep, new = part.partition("=")
        if not sep or not old.strip() or not new.strip():
            raise SystemExit(f"--rename: expected old=new, got {part!r}")
        out["t_" + old.strip().removeprefix("t_")] = "t_" + new.strip().removeprefix("t_")
    if len(set(out.values())) != len(out):
        raise SystemExit("--rename: two sensors get the same name")
    return out


def analyse(folder: Path, settle_min: float = 10.0, write: bool = False, rename: dict[str, str] | None = None) -> None:
    from processing.proc_core import offsets_toml
    markers, raw = load_run(folder)
    t0 = markers[0]["ts"] + settle_min * 60
    t1 = next(m["ts"] for m in markers if m["mode"] == "end")
    arr = window(raw_array(raw), t0, t1)
    if arr.empty:
        raise SystemExit("no sensors/array data in the window")
    tab = offsets_noise(arr)
    meta = raw.get("sensors_meta")
    for i, f in enumerate(tab["field"]):
        key = f[2:]
        if meta is not None and f"ch_{key}" in meta:
            tab.loc[i, "ch"] = int(meta[f"ch_{key}"].dropna().iloc[-1])
            tab.loc[i, "addr"] = int(meta[f"addr_{key}"].dropna().iloc[-1])
    if rename:
        missing = sorted(set(rename) - set(tab["field"]))
        unnamed = sorted(set(tab["field"]) - set(rename))
        if missing or unnamed:
            raise SystemExit(f"--rename must cover exactly the run's sensors {list(tab['field'])}: "
                             f"not in the run {missing}, not renamed {unnamed}")
        tab["field"] = tab["field"].map(rename)
    d = drift(arr)
    lines = [f"Sensor offsets and noise, {len(arr)} s from {arr['time'].iloc[0]:%Y-%m-%d %H:%M} UTC "
             f"(first {settle_min:g} min dropped)"
             + (", renamed " + ", ".join(f"{o[2:]}->{n[2:]}" for o, n in rename.items()) if rename else ""),
             fmt_table(tab[["field", "mean", "offset", "noise_sd", "resolution", "n"]], "{:.4f}"),
             f"group median drifted {d:.3f} C over the window" + drift_note(d, len(arr))]
    for r in tab.itertuples():
        spec = SPEC_C.get(r.resolution, 0.5)
        if abs(r.offset) > spec:
            lines.append(f"WARNING {r.field}: offset {r.offset:+.3f} C beyond the part's +-{spec} C spec "
                         "(warmer spot? move it and rerun)")
        if not math.isnan(r.noise_sd) and r.noise_sd > r.resolution:
            lines.append(f"note {r.field}: noise SD {r.noise_sd:.3f} C exceeds one resolution step ({r.resolution} C)")
    lines.append("Noise vs resolution: the 5 s block average divides white noise SD by sqrt(5) = 2.24.")
    save_result(folder, "offsets", "\n".join(lines))
    if write:
        old = tomllib.loads(OFFSETS_FILE.read_text(encoding="utf-8")) if OFFSETS_FILE.is_file() else {}
        version = int(old.get("version", 0)) + 1
        rows = [{k: v for k, v in r.items() if not (isinstance(v, float) and math.isnan(v))}
                for r in tab.to_dict("records")]
        for r in rows:
            for k in ("ch", "addr", "n"):
                if k in r:
                    r[k] = int(r[k])
        OFFSETS_FILE.write_text(offsets_toml(version, str(date.today()), "closed box, still air; offset = "
                                             "sensor mean - median of sensor means",
                                             f"{arr['time'].iloc[0]:%Y-%m-%dT%H:%M:%SZ}/{arr['time'].iloc[-1]:%H:%M:%SZ}",
                                             rows), encoding="utf-8")
        print(f"wrote {OFFSETS_FILE} (version {version}); commit it")


def run(minutes: float, settle_min: float, dry_run: bool) -> None:
    rig = Rig("offsets", dry_run)
    try:
        if prompt("Sensor offset test.\n"
                  "1. On the node console run `cal clear` (offsets belong in processing, not firmware)\n"
                  "   and check every sensor has its final name (`tname`).\n"
                  "2. Put all sensors together in a closed box, still plugged in, 20 cm or more from the\n"
                  "   ESP32, the PC and your hands. Do not touch the box until the end.") == "q":
            return
        rig.mark("step", "boxed")
        rig.sleep(minutes * 60, "closed box")
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=None, sources=["sensors_array", "sensors_meta"])
    if not dry_run:
        analyse(folder, settle_min)
        if input("Write these offsets to processing/sensor_offsets.toml? [y/N] ").strip().lower() == "y":
            analyse(folder, settle_min, write=True)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--minutes", type=float, default=30)
    r.add_argument("--settle-min", type=float, default=10)
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    a.add_argument("--settle-min", type=float, default=10)
    a.add_argument("--write", action="store_true", help="write processing/sensor_offsets.toml")
    a.add_argument("--rename", help="old=new,... to key a run made before `tname` by the final names")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.minutes, args.settle_min, args.dry_run)
    else:
        analyse(Path(args.folder), args.settle_min, args.write, parse_rename(args.rename))


if __name__ == "__main__":
    main()
