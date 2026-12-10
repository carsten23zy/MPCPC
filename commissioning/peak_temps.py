"""Peak-temperature check: Stock Cinebench and FurMark, peak CPU and GPU die temperatures against
the safety-ramp starts (CPU 87 C, GPU 79 C), with the design's recommendation on the CPU limit.

    python -m commissioning.peak_temps analyse data/raw/commissioning/pilot-<stamp>   # from the pilot
    python -m commissioning.peak_temps run [--minutes 5]                              # on its own

The pilot's Levoit-off runs are exactly Stock Cinebench and Stock FurMark, so normally this only
analyses the pilot run folder. `run` does the two loads on their own (Stock configuration,
Levoit off, 2 min rest between). Design (MPC controller, Constraints): if Stock Cinebench routinely
goes above 87 C, raise the CPU limit to 95 C (and T_ref to 85 C) before collecting data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .comm_core import peak_check
from .common import Rig, fmt_table, load_run, prompt, save_result, setup_logging
from .pilot import conditions_from_markers


def analyse(folder: Path) -> dict:
    markers, raw = load_run(folder)
    windows = {c.name: (c.t0, c.t1) for c in conditions_from_markers(markers) if c.levoit == 0}
    if not windows:
        raise SystemExit("no Levoit-off load windows in this run")
    pk = peak_check(raw.get("ws_hwinfo"), raw.get("ws_nvml"), windows)
    save_result(folder, "peak_temps", "\n".join(
        ["Peak temperatures, Stock configuration, Levoit off (C; throttle = seconds with a thermal flag)",
         fmt_table(pk["table"], "{:.1f}"), *pk["recommendations"]]))
    return pk


def run(minutes: float, dry_run: bool) -> None:
    rig = Rig("peak_temps", dry_run)
    try:
        if prompt("Peak-temperature check (about %.0f min). FanControl: STOCK configuration. Levoit off.\n"
                  "Close everything else." % (2 * minutes + 4)) == "q":
            return
        rig.set_levoit(0)
        for name, wl in (("cinebench_stock", "cinebench"), ("furmark_stock", "furmark")):
            rig.run_block("idle", 120)
            rig.mark("step", name, cond=1, workload=wl, levoit=0, placement="")
            rig.run_block(wl, minutes * 60)
            rig.mark("step", name + "_end", cond_end=1)
    except KeyboardInterrupt:
        print("aborted")
    finally:
        folder = rig.finish(levoit=0, sources=["ws_hwinfo", "ws_nvml", "jobs_perf", "jobs_block"])
    if not dry_run:
        analyse(folder)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--minutes", type=float, default=5)
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.minutes, args.dry_run)
    else:
        analyse(Path(args.folder))


if __name__ == "__main__":
    main()
