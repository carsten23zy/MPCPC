"""cool-run: announce a job to the controller, then run it (design: "Interaction", the job hook).

    python -m controller.cool_run --in 2m --class train -- python train.py
    python -m controller.cool_run --in 2m --class furmark --duration 5m -- furmark.exe ...
    python -m controller.cool_run --by 18:00 --class train --duration 40m -- python train.py

--in: start after this lead time; the controller pre-cools meanwhile.
--by: start in the lowest-carbon 30 min slot of the NESO 48 h forecast (London region) that still
      finishes by this time today (or tomorrow if it has passed); announced --lead before it.

Publishes cooling/jobs/announce as broker user `workstation` (ACL: cooling/jobs/#):
{"ts", "seq", "job_id", "class", "start_ts", "duration_s", "event"} with event 0 when announced,
1 when the job starts, 2 when it ends. Telegraf stores them as measurement jobs/announce.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .core import load_config
from .mqtt_io import Link

log = logging.getLogger("cool-run")
REPO = Path(__file__).resolve().parents[1]
NESO = "https://api.carbonintensity.org.uk/regional/intensity/{start}/fw48h/regionid/{region}"


def parse_duration(s: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", s)
    if not m:
        raise argparse.ArgumentTypeError(f"bad duration {s!r} (e.g. 90s, 2m, 1.5h)")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def deadline_ts(hhmm: str, now: datetime) -> float:
    h, m = (int(x) for x in hhmm.split(":"))
    d = now.astimezone().replace(hour=h, minute=m, second=0, microsecond=0)
    if d <= now.astimezone():
        d += timedelta(days=1)
    return d.timestamp()


def best_start(slots: list[tuple[float, float]], duration_s: float, earliest: float, deadline: float,
               slot_s: float = 1800) -> tuple[float, float]:
    """slots: (slot start ts, gCO2/kWh). Returns (start ts, mean intensity) of the start time on a
    slot boundary (or `earliest`) that minimises the mean intensity over the job and ends by the
    deadline. Falls back to `earliest` if nothing fits."""
    slots = sorted(slots)
    if not slots:
        return earliest, float("nan")

    def mean_ci(t0: float) -> float:
        t1 = t0 + duration_s
        tot, w = 0.0, 0.0
        for s, ci in slots:
            ov = max(0.0, min(t1, s + slot_s) - max(t0, s))
            tot += ov * ci
            w += ov
        return tot / w if w > 0 else float("inf")

    cands = [earliest] + [s for s, _ in slots if earliest <= s <= deadline - duration_s]
    cands = [c for c in cands if c + duration_s <= deadline] or [earliest]
    best = min(cands, key=mean_ci)
    return best, mean_ci(best)


def fetch_forecast(region: int = 13, now: datetime | None = None) -> list[tuple[float, float]]:
    now = now or datetime.now(timezone.utc)
    url = NESO.format(start=now.strftime("%Y-%m-%dT%H:%MZ"), region=region)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=15) as r:
        d = json.load(r)
    out = []
    for s in (d.get("data") or {}).get("data", []):
        t = datetime.strptime(s["from"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc).timestamp()
        ci = (s.get("intensity") or {}).get("forecast")
        if isinstance(ci, (int, float)):
            out.append((t, float(ci)))
    return out


def announce(ts: float, seq: int, job_id: int, cls: str, start_ts: float, duration_s: float, event: int) -> dict:
    return {"ts": round(ts, 3), "seq": seq, "job_id": job_id, "class": cls, "start_ts": round(start_ts, 3),
            "duration_s": round(duration_s, 1), "event": event}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--in", dest="lead", type=parse_duration, default=0.0, help="start after this lead (2m)")
    g.add_argument("--by", help="HH:MM deadline: start in the lowest-carbon slot that finishes by then")
    ap.add_argument("--class", dest="cls", required=True, help="job class (idle, furmark, train, cinebench, llm, ...)")
    ap.add_argument("--duration", type=parse_duration, default=600.0, help="expected run time (default 10m)")
    ap.add_argument("--lead", dest="lead_by", type=parse_duration, default=120.0,
                    help="with --by: announce this long before the chosen start")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("give the command after --")
    cfg = load_config()
    hook = cfg.raw.get("hook", {})
    link = Link(cfg.raw["mqtt"], username=hook.get("username", "workstation"),
                password_env=hook.get("password_env", "WS_MQTT_PASS"), client_id="ws-cool-run-%d" % (time.time() % 1e6),
                dry_run=a.dry_run)
    topic = cfg.raw.get("run", {}).get("announce_topic", "cooling/jobs/announce")
    job_id = int(time.time() * 1000) % 2_000_000_000
    now = time.time()
    if a.by:
        dl = deadline_ts(a.by, datetime.now(timezone.utc))
        try:
            slots = fetch_forecast(int(hook.get("carbon_region", 13)))
        except OSError as e:
            log.warning("carbon forecast unavailable (%s): starting now", e)
            slots = []
        start, ci = best_start(slots, a.duration, now + a.lead_by, dl)
        log.info("lowest-carbon start %s (%.0f gCO2/kWh)", datetime.fromtimestamp(start).strftime("%H:%M"), ci)
        wait_announce = max(0.0, start - a.lead_by - now)
        time.sleep(wait_announce)
    else:
        start = now + a.lead
    seq = 1
    for _ in range(50):
        if link.connected():
            break
        time.sleep(0.1)
    link.send(topic, announce(time.time(), seq, job_id, a.cls, start, a.duration, 0))
    log.info("announced job %d (%s) to start in %.0f s", job_id, a.cls, start - time.time())
    time.sleep(max(0.0, start - time.time()))
    seq += 1
    link.send(topic, announce(time.time(), seq, job_id, a.cls, time.time(), a.duration, 1))
    rc = subprocess.call(cmd)
    seq += 1
    link.send(topic, announce(time.time(), seq, job_id, a.cls, start, a.duration, 2))
    link.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
