"""30 min dry run of the whole pipeline: every source publishing, the scheduler driving the
actuators, and the safety fallback reached when the commands stop.

    python -m commissioning.dryrun run [--minutes 30] [--seed 1]
    python -m commissioning.dryrun analyse data/raw/commissioning/dryrun-<stamp>

It runs the real excitation scheduler (workstation/scheduler/excite.py: actuator excitation plus
workload blocks) for the first minutes - 2 min, prints a per-source message count every minute,
and then lets the scheduler stop: excite.py sends offsets 0 and goes silent, so the FanControl
plugin must switch to its fallback (all offsets 100, stale = 1) within 15-20 s. Needs FanControl on
the **Experiment** configuration, so the fallback is visible in fan RPM too.

If CTRL_MQTT_PASS (password of the read-only-on-cooling/# broker user `controller`; on the hub in
~/secrets/mqtt-controller.pw) is in the environment or C:\\cooling\\telemetry\\.env, it also
subscribes to cooling/# and records when each message arrives, so the report includes the
source-to-arrival clock offset and latency per source (InfluxDB keeps only the source ts).

PASS needs: every 1 Hz source >= 95% of its messages and >= 95% complete 5 s blocks, no seq losses
beyond 1%, the plugin applying the commands while they come, and the fallback within 20 s.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

from .comm_core import fallback_check, follow_share, window
from .common import REPO, Rig, load_run, prompt, save_result, setup_logging

EXCITE = REPO / "workstation" / "scheduler" / "excite.py"
ENV = Path(r"C:\cooling\telemetry\.env")
ONE_HZ = ("sensors_array", "ws_hwinfo", "ws_nvml", "power_workstation", "power_levoit", "levoit_state", "fans_state")


class ArrivalLog:
    """Subscribes to cooling/# as `controller` and records (topic, ts, seq, arrival)."""

    def __init__(self, password: str):
        import paho.mqtt.client as mqtt
        sys.path.insert(0, str(REPO / "workstation" / "scheduler"))
        from sched_core import load_config
        cfg = load_config(REPO / "workstation" / "config" / "scheduler.toml").mqtt
        self.rows: list[tuple] = []
        self.lock = threading.Lock()
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ws-dryrun-arrivals", protocol=mqtt.MQTTv5)
        c.username_pw_set("controller", password)
        c.tls_set(ca_certs=cfg.ca_path)
        c.on_connect = lambda cl, *_: cl.subscribe("cooling/#", qos=0)
        c.on_message = self._on_message
        c.connect_async(cfg.host, cfg.port)
        c.loop_start()
        self.c = c

    def _on_message(self, _c, _u, msg) -> None:
        now = time.time()
        try:
            d = json.loads(msg.payload)
            ts = float(d["ts"])
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            self.rows.append((msg.topic, ts, d.get("seq"), now))

    def save(self, path: Path) -> None:
        self.c.loop_stop()
        self.c.disconnect()
        with self.lock:
            df = pd.DataFrame(self.rows, columns=["topic", "ts", "seq", "arrival"])
        df.to_parquet(path, index=False)
        print(f"{len(df)} arrivals -> {path}")


def controller_password() -> str | None:
    if os.environ.get("CTRL_MQTT_PASS"):
        return os.environ["CTRL_MQTT_PASS"]
    if ENV.is_file():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if line.startswith("CTRL_MQTT_PASS="):
                return line.split("=", 1)[1].strip()
    return None


def minute_counts() -> str:
    """Messages per 1 Hz source over the last 60 s, from InfluxDB."""
    from .common import latest
    parts = []
    for s in ONE_HZ:
        try:
            parts.append(f"{s.split('_', 1)[1][:6]} {len(latest(s, 60)):2d}")
        except Exception:
            parts.append(f"{s} ?")
    return "  ".join(parts)


def analyse(folder: Path) -> bool:
    from processing.proc_core import load_config, quality, quality_table
    markers, raw = load_run(folder)
    cfg = load_config(REPO / "processing" / "sources.toml")
    t0 = next(m["ts"] for m in markers if m["class"] == "excite_start")
    t_last = next(m["ts"] for m in markers if m["class"] == "excite_stopped")
    t_end = next(m["ts"] for m in markers if m["mode"] == "end")
    arr_f = folder / "arrivals.parquet"
    arrivals = pd.read_parquet(arr_f) if arr_f.is_file() else None
    start, stop = pd.Timestamp(t0, unit="s", tz="UTC"), pd.Timestamp(t_last, unit="s", tz="UTC")
    rows = []
    for src in cfg.sources:
        if src.period_s == 0 or src.name not in raw and src.name not in ONE_HZ:
            continue
        a = arrivals[arrivals["topic"] == src.topic] if arrivals is not None else None
        rows.append(quality(src, window(raw.get(src.name), t0, t_last), start, stop, cfg.block_s, a))
    lines = ["Dry run: data quality while the scheduler ran", quality_table(rows)]
    ok = True
    for q in rows:
        if cfg.source(q.source).period_s != 1:
            continue
        bad = []
        if not q.received_pct >= 95:
            bad.append(f"received {q.received_pct:.1f}%")
        if not q.complete_blocks_pct >= 95:
            bad.append(f"complete 5 s blocks {q.complete_blocks_pct:.1f}%")
        if q.expected and q.seq_missing > 0.01 * q.expected:
            bad.append(f"{q.seq_missing} messages lost")
        if bad:
            ok = False
            lines.append(f"FAIL {q.source}: " + ", ".join(bad))
    perf = window(raw.get("jobs_perf"), t0, t_last)
    blocks = window(raw.get("jobs_block"), t0, t_last)
    lines.append(f"workload: {blocks['block_id'].nunique() if 'block_id' in blocks else 0} blocks, "
                 f"{len(perf)} scored runs ({', '.join(sorted(perf['label'].unique())) if 'label' in perf else '-'})")
    lev = follow_share(raw.get("jobs_excitation"), "levoit", window(raw.get("levoit_state"), t0, t_last), "target", 5)
    lines.append(f"Levoit target follows the schedule {lev:.0f}% of the time (5 s lag allowed)"
                 if not math.isnan(lev) else "Levoit: no schedule or state to compare")
    rpm = None
    if "ws_hwinfo" in raw:
        rpm = raw["ws_hwinfo"][[c for c in ("time", "rpm_chassis", "rpm_cpu_fan", "rpm_gpu_fan") if c in raw["ws_hwinfo"]]]
    fb = fallback_check(raw.get("fans_state"), t0, t_last, t_end, cmd=None, rpm=rpm)
    lines.append(f"fans: commands applied {fb.commanded_ok_pct:.1f}% of the time while sent; after the last "
                 f"command stale after {fb.t_stale_s:.0f} s, all offsets 100 after {fb.t_full_s:.0f} s")
    if fb.rpm_before:
        lines.append("fan speed before -> after the fallback: " + ", ".join(
            f"{k} {fb.rpm_before[k]:.0f} -> {fb.rpm_after.get(k, float('nan')):.0f}" for k in fb.rpm_before))
    if not fb.ok:
        ok = False
        lines.append(f"FAIL safety fallback: {fb.note}")
    if arrivals is None:
        lines.append("(no arrival log: clock offset not measured; set CTRL_MQTT_PASS to record one)")
    lines.append("DRY RUN PASS" if ok else "DRY RUN FAIL: fix the failures above before collecting data")
    save_result(folder, "dryrun", "\n".join(lines))
    return ok


def run(minutes: float, seed: int, dry_run: bool) -> None:
    rig = Rig("dryrun", dry_run)
    arrivals = None
    proc = None
    try:
        if prompt("Dry run (%.0f min).\n"
                  "1. FanControl: load the EXPERIMENT configuration; the FanControl plugin running.\n"
                  "2. HWiNFO logging and ws_telemetry running; ESP32 online; both plugs polled.\n"
                  "3. Leave the PC alone: the scheduler will start benchmarks and drive the fans and Levoit."
                  % minutes) == "q":
            return
        pw = controller_password()
        if pw and not dry_run:
            arrivals = ArrivalLog(pw)
        elif not pw:
            print("CTRL_MQTT_PASS not set: no arrival log (clock offset not measured)")
        hours = max(minutes - 2, 1) / 60
        cmd = [sys.executable, str(EXCITE), "--hours", f"{hours:.4f}", "--seed", str(seed)]
        if dry_run:
            cmd.append("--dry-run")
        rig.mark("step", "excite_start", seed=seed)
        proc = subprocess.Popen(cmd, cwd=str(REPO))
        while proc.poll() is None:
            rig.sleep(60)
            if proc.poll() is None and not dry_run:
                print(time.strftime("%H:%M:%S"), minute_counts(), flush=True)
        rig.mark("step", "excite_stopped", rc=proc.returncode)
        print("scheduler stopped; waiting 60 s for the plugin's fallback")
        rig.sleep(60)
    except KeyboardInterrupt:
        print("aborted")
        if proc is not None and proc.poll() is None:
            # Ctrl+C reached excite.py too (same console): give it time to kill its benchmark and
            # send its stop commands, then make sure it is gone.
            try:
                proc.wait(45)
            except subprocess.TimeoutExpired:
                proc.terminate()
    finally:
        folder = rig.finish(levoit=None)
        if arrivals is not None:
            arrivals.save(folder / "arrivals.parquet")
    if not dry_run:
        analyse(folder)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--minutes", type=float, default=30)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--dry-run", action="store_true", help="scheduler prints instead of publishing")
    a = sub.add_parser("analyse")
    a.add_argument("folder")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.minutes, args.seed, args.dry_run)
    else:
        sys.exit(0 if analyse(Path(args.folder)) else 1)


if __name__ == "__main__":
    main()
