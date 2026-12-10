"""Measure the monitor's share of the workstation plug, for monitor.w in hub/config/tapo.toml.

The PC and the monitor share one P110. With the PC idle and steady, this records the plug with
the monitor ON and then OFF (its own power button, so it drops to standby) for several cycles,
and reports the paired difference. Run it interactively on the hub:

    ssh -t opz3
    cd /opt/cooling && set -a && . ./.env && set +a
    sudo systemctl stop cooling-tapo        # one client on the plug at a time
    .venv/bin/python hub/pollers/tapo_calibrate.py
    sudo systemctl start cooling-tapo

Before starting: set the brightness you will use for the whole project, show typical content
(desktop or an IDE, not a white page), close heavy apps, and let the PC settle at idle for a few
minutes. Keep that brightness fixed afterwards and set Windows "turn off the display" to Never
during collection, or the subtraction will be wrong while the screen is asleep.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tapo_core import load_config, monitor_delta  # noqa: E402
from tapo_poller import api_client  # noqa: E402


async def record(handler, seconds: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        t = time.monotonic()
        e = await handler.get_energy_usage()
        if e.current_power is not None:
            out.append((t, e.current_power / 1000.0))
            print(f"\r  {e.current_power / 1000:7.2f} W  ({len(out)} readings)", end="", flush=True)
        await asyncio.sleep(max(0.0, 1.0 - (time.monotonic() - t)))
    print()
    return out


async def calibrate(ip: str, cycles: int, window: float, settle: float) -> None:
    h = await api_client().p110(ip)
    on, off = [], []
    for i in range(1, cycles + 1):
        await asyncio.to_thread(input, f"[{i}/{cycles}] Turn the monitor ON, wait for the picture, press Enter ")
        on.append(await record(h, window))
        await asyncio.to_thread(input, f"[{i}/{cycles}] Turn the monitor OFF with its power button, press Enter ")
        off.append(await record(h, window))
    res = monitor_delta(on, off, settle)
    print("\n" + res.summary())
    if res.sd_w > max(1.0, 0.1 * res.mean_w):
        print("WARNING: cycles disagree; the PC was probably not idle. Repeat with fewer apps open.")
    print("\nPut this in hub/config/tapo.toml (and commit it):\n")
    print("[monitor]")
    print(f"w = {res.mean_w:.2f}")
    print(f'calibrated = "{date.today()}: {cycles}x{window:.0f} s on/off pairs, SD {res.sd_w:.2f} W, '
          f'brightness <set this>"')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="hub/config/tapo.toml")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--window", type=float, default=30.0, help="seconds per on or off window")
    ap.add_argument("--settle", type=float, default=8.0, help="seconds dropped at the start of each window")
    args = ap.parse_args()
    cfg = load_config(args.config)
    asyncio.run(calibrate(cfg.plugs["workstation"], args.cycles, args.window, args.settle))


if __name__ == "__main__":
    main()
