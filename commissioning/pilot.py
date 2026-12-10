"""Pilot test, on the Stock fan configuration (design phase 0).

    python -m commissioning.pilot run [--load-min 4] [--rest-min 2] [--intake t_gpu_front,t_gpu_back]
    python -m commissioning.pilot analyse data/raw/commissioning/pilot-<stamp>

The Levoit has one fixed placement (design, Case and sensor placement): aimed at the solid front
panel, oscillation off. Its effect is measured against run-to-run noise by alternating it, never by
moving it. GPU part (FurMark 2): off, max, off, max, off. CPU part (Cinebench R23): off, max, off.
The repeats of each setting give the run-to-run noise. Each condition rests --rest-min at its
Levoit setting (so the motor has settled), then loads --load-min.

Reports per condition: throughput (Cinebench points, FurMark FPS), energy per unit of work from
both plugs (J per point, J per frame), die and side-intake temperatures, and how much the room
sensor rose during the load (it should not see the PC's heat); the Levoit's effect against
run-to-run noise; the go/no-go verdict; and the peak-temperature check, since the "off" runs are
Stock Cinebench and FurMark. Summary saved to commissioning/results/pilot.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .comm_core import Condition, ambient_rise, condition_summary, go_no_go, levoit_effect, peak_check
from .common import RESULTS_DIR, Rig, fmt_table, load_run, prompt, save_result, setup_logging

PLACEMENT = "front"
PLACEMENT_TEXT = "at its fixed place, aimed at the FRONT panel, oscillation OFF"
MAX = 12
AMB = "t_amb"
AMB_RISE_WARN_C = 0.3     # room sensor rising more than this under load: it sees the PC's heat
SEQUENCE = [("furmark_off_1", "furmark", 0), ("furmark_max_1", "furmark", MAX), ("furmark_off_2", "furmark", 0),
            ("furmark_max_2", "furmark", MAX), ("furmark_off_3", "furmark", 0),
            ("cinebench_off_1", "cinebench", 0), ("cinebench_max", "cinebench", MAX),
            ("cinebench_off_2", "cinebench", 0)]


def conditions_from_markers(markers: list[dict]) -> list[Condition]:
    out = []
    for m in markers:
        if m.get("cond") == 1:
            end = next(e for e in markers if e.get("cond_end") == 1 and e["class"] == m["class"] + "_end")
            out.append(Condition(m["class"], m["workload"], int(m["levoit"]), m.get("placement", ""),
                                 m["ts"], end["ts"]))
    return out


def default_intake(columns) -> list[str]:
    """The side-panel sensors (t_cpu_*, t_gpu_*); without them, every sensor but the room, the
    Levoit output and the exhaust."""
    side = [c for c in columns if c.startswith(("t_cpu_", "t_gpu_"))]
    return side or [c for c in columns if c.startswith("t_") and not c.startswith(("t_amb", "t_lev", "t_top"))]


def summarise(markers, raw, intake: list[str] | None) -> pd.DataFrame:
    from .common import raw_array
    arr = raw_array(raw)
    intake = intake or default_intake(arr.columns)
    rows = []
    for c in conditions_from_markers(markers):
        r = condition_summary(c, raw.get("jobs_perf"), raw.get("power_workstation"), raw.get("power_levoit"),
                              raw.get("ws_hwinfo"), raw.get("ws_nvml"), arr, intake)
        r["amb_rise"] = ambient_rise(arr, AMB, c.t0, c.t1)
        rows.append(r)
    return pd.DataFrame(rows)


def analyse(folder: Path, intake: list[str] | None = None) -> None:
    markers, raw = load_run(folder)
    s = summarise(markers, raw, intake)
    if s.empty:
        raise SystemExit("no completed conditions in this run")
    cols = [c for c in ("condition", "levoit", "runs", "score", "fps_avg", "j_per_unit", "energy_j",
                        "t_gpu", "t_gpu_peak", "t_cpu", "t_cpu_peak", "clk_gpu", "intake_mean", "amb_rise") if c in s]
    lines = ["Pilot: per condition (temperatures: mean over the last half of the load; j_per_unit: J per "
             "Cinebench point or FurMark frame, both plugs; amb_rise: room sensor change over the load)",
             fmt_table(s[cols], "{:.2f}")]
    rise = s["amb_rise"].dropna()
    if rise.empty:
        lines.append(f"room sensor {AMB} not found: name it `amb` (tname) or the ambient check is skipped")
    elif float(rise.max()) > AMB_RISE_WARN_C:
        lines.append(f"WARNING: the room sensor rose up to {rise.max():.2f} C during a load (limit "
                     f"{AMB_RISE_WARN_C} C): it sees the PC's heat. Move it away from the exhaust and the "
                     "case before collecting, or ambient becomes load-dependent in the model.")
    else:
        lines.append(f"room sensor: largest rise during a load {rise.max():.2f} C (limit {AMB_RISE_WARN_C} C): ok")
    effects = []
    for wl, metrics in (("furmark", ("t_gpu", "intake_mean", "fps_avg", "j_per_unit")),
                        ("cinebench", ("t_cpu", "intake_mean", "score", "j_per_unit"))):
        for m in metrics:
            if m in s and (s["workload"] == wl).any():
                effects.append(levoit_effect(s, wl, m))
    eff = pd.DataFrame(effects)
    lines += ["Levoit effect (max - off) against run-to-run noise (pooled SD of repeated conditions):",
              fmt_table(eff, "{:.3f}") if len(eff) else "(none)"]
    ok, verdict = go_no_go(effects)
    lines.append(verdict)
    windows = {c.name: (c.t0, c.t1) for c in conditions_from_markers(markers) if c.levoit == 0}
    pk = peak_check(raw.get("ws_hwinfo"), raw.get("ws_nvml"), windows)
    lines += ["Peak temperatures on Stock, Levoit off:", fmt_table(pk["table"], "{:.1f}")] + pk["recommendations"]
    save_result(folder, "pilot", "\n".join(lines))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(RESULTS_DIR / "pilot.csv", index=False, float_format="%.4f")
    eff.to_csv(RESULTS_DIR / "pilot_effects.csv", index=False, float_format="%.4f")
    print(f"saved {RESULTS_DIR / 'pilot.csv'} and pilot_effects.csv")


def run(load_min: float, rest_min: float, intake: list[str] | None, dry_run: bool) -> None:
    rig = Rig("pilot", dry_run)
    try:
        if prompt("Pilot test (about %.0f min).\n"
                  "1. FanControl: load the STOCK configuration.\n"
                  "2. Close everything else; leave the PC alone until it ends.\n"
                  "3. Levoit: plugged in, %s."
                  % (len(SEQUENCE) * (load_min + rest_min) + 2, PLACEMENT_TEXT)) == "q":
            return
        for name, workload, levoit in SEQUENCE:
            rig.set_levoit(levoit)
            rig.run_block("idle", rest_min * 60)
            rig.mark("step", name, cond=1, workload=workload, levoit=levoit,
                     placement=PLACEMENT if levoit else "")
            rig.run_block(workload, load_min * 60)
            rig.mark("step", name + "_end", cond_end=1)
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=0)
    if not dry_run:
        analyse(folder, intake)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--load-min", type=float, default=4)
    r.add_argument("--rest-min", type=float, default=2)
    r.add_argument("--intake", help="comma-separated t_ fields averaged as intake_mean (default: the t_cpu_* and t_gpu_* sensors)")
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    a.add_argument("--intake")
    args = ap.parse_args()
    intake = args.intake.split(",") if args.intake else None
    if args.cmd == "run":
        run(args.load_min, args.rest_min, intake, args.dry_run)
    else:
        analyse(Path(args.folder), intake)


if __name__ == "__main__":
    main()
