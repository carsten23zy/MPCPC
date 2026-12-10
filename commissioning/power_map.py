"""Idle fan and Levoit power map: step each actuator through its levels at idle, log both plugs.

    python -m commissioning.power_map run [--quick] [--fan-step-s 40] [--levoit-step-s 60]
    python -m commissioning.power_map analyse data/raw/commissioning/power_map-<stamp>

Needs FanControl on the **Experiment** configuration (offsets act on a flat floor) and the PC idle
with nothing else running. Sequence: baseline (all offsets 0, Levoit off), Levoit 1..12 (fans at
0), Levoit off, each fan through its offsets (others at 0), all three fans at +100, baseline again.
The two baselines give a linear drift correction of the idle PC's draw.

Result: a table of W per level on both plugs (design: MPC objective, "fan and Levoit power come from
the idle power map"), saved to commissioning/results/power_map.csv for the MPC. Fan power is a few
watts on a ~100 W idle reading, so read ws_delta_w with its standard error.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .comm_core import Step, power_table, window
from .common import RESULTS_DIR, Rig, fmt_table, load_run, prompt, save_result, setup_logging

FAN_OFFSETS = (0, 10, 20, 30, 40, 50, 60, 70, 100)
FAN_OFFSETS_QUICK = (0, 20, 40, 70, 100)
LEVOIT_LEVELS = tuple(range(1, 13))
LEVOIT_LEVELS_QUICK = (2, 4, 6, 8, 10, 12)


def steps_from_markers(markers: list[dict]) -> list[Step]:
    """Each step marker (with an `act` field) runs until the next step or the end marker."""
    marks = [m for m in markers if m["mode"] in ("step", "end")]
    return [Step(m["class"], m["act"], int(m.get("level", 0)), m["ts"], nxt["ts"])
            for m, nxt in zip(marks, marks[1:]) if m["mode"] == "step" and "act" in m]


def analyse(folder: Path, fan_settle_s: float = 15, levoit_settle_s: float = 40) -> pd.DataFrame:
    markers, raw = load_run(folder)
    steps = steps_from_markers(markers)
    base = [s for s in steps if s.actuator == "baseline"]
    lev = [s for s in steps if s.actuator == "levoit"]
    fans = [s for s in steps if s.actuator not in ("levoit", "baseline")]
    pw, pl = raw["power_workstation"], raw["power_levoit"]
    # The Levoit needs 20-40 s to reach a level, the fans a few seconds: different settle times.
    tab = pd.concat([power_table(base + fans, pw, pl, fan_settle_s),
                     power_table(base + lev, pw, pl, levoit_settle_s).query("actuator == 'levoit'")],
                    ignore_index=True)
    by = {s.name: s for s in steps}
    for i, r in tab.iterrows():
        st = by[r["step"]]
        a = st.t0 + (levoit_settle_s if st.actuator == "levoit" else fan_settle_s)
        for src, cols in (("ws_hwinfo", ("rpm_chassis", "rpm_cpu_fan", "rpm_gpu_fan")), ("ws_nvml", ("duty_gpu_fan",))):
            w = window(raw.get(src), a, st.t1)
            for c in cols:
                if c in w and len(w):
                    tab.loc[i, c] = w[c].mean()
        w = window(raw.get("levoit_state"), st.t1 - 10, st.t1)
        if "level" in w and len(w):
            tab.loc[i, "levoit_level"] = w["level"].iloc[-1]
    cols = [c for c in ("step", "actuator", "level", "ws_w", "ws_delta_w", "ws_se", "levoit_w", "levoit_delta_w",
                        "levoit_level", "rpm_chassis", "rpm_cpu_fan", "rpm_gpu_fan", "duty_gpu_fan", "n") if c in tab]
    lines = ["Idle power map (W). ws_delta_w: workstation change from the drift-corrected baseline (+- ws_se); "
             "levoit_level: the level the node measured",
             fmt_table(tab[cols], "{:.2f}")]
    if "levoit_level" in tab:
        bad = tab[(tab["actuator"] == "levoit") & (tab["levoit_level"] != tab["level"])]
        if len(bad):
            lines.append("WARNING: the Levoit was not confirmed at " + ", ".join(bad["step"]) +
                         " by the end of the step (longer --levoit-step-s?)")
    save_result(folder, "power_map", "\n".join(lines))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tab[cols].to_csv(RESULTS_DIR / "power_map.csv", index=False, float_format="%.3f")
    print(f"saved {RESULTS_DIR / 'power_map.csv'} (commit it: the MPC reads fan and Levoit power from it)")
    return tab


def run(quick: bool, fan_step_s: float, levoit_step_s: float, base_s: float, dry_run: bool) -> None:
    rig = Rig("power_map", dry_run)
    offsets = FAN_OFFSETS_QUICK if quick else FAN_OFFSETS
    levels = LEVOIT_LEVELS_QUICK if quick else LEVOIT_LEVELS
    total = 2 * base_s + (len(levels) + 1) * levoit_step_s + (3 * len(offsets) + 1) * fan_step_s
    try:
        if prompt("Idle power map (about %.0f min).\n"
                  "1. FanControl: load the Experiment configuration.\n"
                  "2. Close everything; leave the PC idle. Do not touch the PC, the Levoit or its remote.\n"
                  "3. Monitor on at the calibrated brightness; screen-off timer Never." % (total / 60)) == "q":
            return
        rig.set_fans(0, 0, 0)
        rig.set_levoit(0)
        rig.sleep(20)
        rig.mark("step", "baseline_start", act="baseline", level=0)
        rig.sleep(base_s, "baseline")
        for lv in levels:
            rig.set_levoit(lv)
            rig.mark("step", f"levoit_{lv}", act="levoit", level=lv)
            rig.sleep(levoit_step_s, f"Levoit {lv}")
        rig.set_levoit(0)
        rig.mark("step", "levoit_0", act="levoit", level=0)
        rig.sleep(levoit_step_s, "Levoit off")
        for fan in ("chassis", "cpu", "gpu"):
            for off in offsets:
                vals = {"chassis": 0, "cpu": 0, "gpu": 0, fan: off}
                rig.set_fans(**vals)
                rig.mark("step", f"{fan}_{off}", act=fan, level=off)
                rig.sleep(fan_step_s, f"{fan} +{off}")
        rig.set_fans(100, 100, 100)
        rig.mark("step", "all_fans_100", act="all_fans", level=100)
        rig.sleep(fan_step_s, "all fans +100")
        rig.set_fans(0, 0, 0)
        rig.mark("step", "baseline_end", act="baseline", level=0)
        rig.sleep(base_s, "baseline")
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=0, sources=["power_workstation", "power_levoit", "levoit_state", "fans_state",
                                               "ws_hwinfo", "ws_nvml"])
        print("Fan commands stopped: the plugin goes to full cooling within 15 s (expected).")
    if not dry_run:
        time.sleep(1)
        analyse(folder)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--quick", action="store_true", help="fewer levels (about 20 min instead of 34)")
    r.add_argument("--fan-step-s", type=float, default=40)
    r.add_argument("--levoit-step-s", type=float, default=60)
    r.add_argument("--base-s", type=float, default=60)
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.quick, args.fan_step_s, args.levoit_step_s, args.base_s, args.dry_run)
    else:
        analyse(Path(args.folder))


if __name__ == "__main__":
    main()
