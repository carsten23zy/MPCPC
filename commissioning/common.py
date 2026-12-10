"""Shared I/O for the commissioning scripts: MQTT markers and actuator commands, workload blocks,
prompts, and exporting a test's window from InfluxDB for analysis.

Every test publishes markers on cooling/jobs/commission (MQTT user `workstation`; Telegraf stores
them as measurement `jobs`, device `commission`):

    {"ts", "seq", "label": <test>, "class": <step>, "mode": "start" | "step" | "end", "step": i, ...}

and keeps them in data/raw/commissioning/<test>-<stamp>/markers.json, next to the raw export of
the test window (processing.export_raw), so every analysis can be rerun offline:

    python -m commissioning.<test> analyse data/raw/commissioning/<test>-<stamp>
"""
from __future__ import annotations

import json
import logging
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workstation" / "scheduler"))
sys.path.insert(0, str(REPO / "workstation" / "telemetry"))
sys.path.insert(0, str(REPO))

from processing.export_raw import export  # noqa: E402
from processing.influx_io import Influx  # noqa: E402
from processing.proc_core import load_config as load_proc_config  # noqa: E402

RUNS_DIR = REPO / "data" / "raw" / "commissioning"
RESULTS_DIR = REPO / "commissioning" / "results"
TOPIC_MARK = "cooling/jobs/commission"
MODE = "commissioning"
log = logging.getLogger("commissioning")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def prompt(msg: str) -> str:
    """Ask the person at the rig; returns what they typed."""
    print("\n" + "=" * 78 + "\n" + msg.strip() + "\n" + "=" * 78, flush=True)
    return input("> Press Enter when done (or type q to abort): ").strip()


class Rig:
    """One commissioning test: MQTT publisher (as the scheduler does), markers, fan and Levoit
    commands re-sent in the background (the plugin falls back to full cooling after 15 s of
    silence), workload blocks through run_block.BlockSession."""

    def __init__(self, test: str, dry_run: bool = False):
        from run_block import BlockSession
        from sched_core import FANS, Setpoint, fans_cmd, levoit_cmd
        self._Setpoint, self._fans_cmd, self._levoit_cmd, self._FANS = Setpoint, fans_cmd, levoit_cmd, FANS
        self.test = test
        self.dry_run = dry_run
        self.stop = threading.Event()
        for name in ("SIGINT", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self._on_signal)
        self.dir = RUNS_DIR / f"{test}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = BlockSession(dry_run=dry_run, record=None if dry_run else self.dir / "blocks.jsonl",
                                    stop=self.stop, client_id=f"ws-comm-{test}"[:23])   # two tests may run at once
        self.pub = self.session.pub
        self.seq = self.session.seq
        self.markers: list[dict] = []
        self._in_block = False
        self.last_fans_ts: float | None = None
        self.fans: dict[str, int] | None = None      # None = not commanding the fans
        self.levoit: int | None = None
        self._lock = threading.Lock()
        self._keeper = threading.Thread(target=self._keep, daemon=True)
        self._keeper.start()
        self.t_start = time.time()
        self.mark("start", "start")

    def _on_signal(self, *_):
        """Ctrl+C: set stop. Inside a workload block, the runner then kills the benchmark and ends
        the block itself; anywhere else (a prompt, a wait) it raises KeyboardInterrupt at once."""
        self.stop.set()
        if not self._in_block:
            raise KeyboardInterrupt

    def check(self) -> None:
        """Raise KeyboardInterrupt if the test was stopped (call after each block)."""
        if self.stop.is_set():
            raise KeyboardInterrupt

    # -- markers --

    def mark(self, mode: str, step: str, **extra) -> dict:
        now = time.time()
        msg = {"ts": round(now, 3), "seq": self.seq("commission"), "label": self.test, "class": step,
               "mode": mode, "step": len(self.markers), **extra}
        # Hub payload rule: numeric fields, strings only label/class/mode. Other strings (workload,
        # placement) stay in the local markers.json.
        self.pub.send(TOPIC_MARK, {k: v for k, v in msg.items()
                                   if not isinstance(v, str) or k in ("label", "class", "mode")}, command=False)
        self.markers.append(msg)
        (self.dir / "markers.json").write_text(json.dumps(self.markers, indent=1), encoding="utf-8")
        log.info("%s %s %s", self.test, mode, step)
        return msg

    # -- actuators --

    def set_fans(self, chassis: int, cpu: int, gpu: int) -> None:
        with self._lock:
            self.fans = {"chassis": int(chassis), "cpu": int(cpu), "gpu": int(gpu)}
        self._send_fans()

    def release_fans(self) -> None:
        """Stop commanding: the plugin goes to its fallback (full cooling) after 15 s."""
        with self._lock:
            self.fans = None

    def set_levoit(self, level: int) -> None:
        with self._lock:
            self.levoit = int(level)
        self._send_levoit()

    def _send_fans(self) -> None:
        with self._lock:
            f = self.fans
        if f is not None:
            sp = self._Setpoint(levoit=0, stock=False, **f)
            self.last_fans_ts = time.time()
            self.pub.send("cooling/fans/cmd", self._fans_cmd(time.time(), self.seq("fans"), sp, mode=MODE),
                          command=True)

    def _send_levoit(self) -> None:
        with self._lock:
            lv = self.levoit
        if lv is not None:
            self.pub.send("cooling/levoit/cmd", self._levoit_cmd(time.time(), self.seq("levoit"), lv, mode=MODE),
                          command=True)

    def _keep(self) -> None:
        n = 0
        while not self.stop.wait(5.0):
            n += 1
            self._send_fans()
            if n % 6 == 0:
                self._send_levoit()      # re-assert every 30 s (missed IR, remote pressed)

    # -- time --

    def sleep(self, seconds: float, label: str = "") -> None:
        """Wait, printing a countdown every 30 s."""
        end = time.time() + seconds
        while not self.stop.is_set():
            left = end - time.time()
            if left <= 0:
                return
            if label and int(left) % 30 == 0:
                print(f"  {label}: {left / 60:4.1f} min left", flush=True)
            self.stop.wait(min(1.0, left))

    def run_block(self, label: str, seconds: float):
        self._in_block = True
        try:
            return self.session.run(label, seconds)
        finally:
            self._in_block = False
            self.check()

    # -- end --

    def finish(self, levoit: int | None = 0, sources: list[str] | None = None, pad_s: float = 10) -> Path:
        """End marker, Levoit to `levoit` (None = leave it), stop the fan commands, wait for the
        last points to land, export the test window to the run folder. Returns the folder."""
        aborted = self.stop.is_set()
        self.mark("end", "aborted" if aborted else "end")
        if levoit is not None:
            self.set_levoit(levoit)
        self.release_fans()
        self.stop.set()
        self.pub.flush(3)
        self.session.close()
        if self.dry_run:
            print(f"(dry run: nothing exported; markers in {self.dir})")
            return self.dir
        time.sleep(pad_s)
        export_window(self.dir, self.t_start - 60, time.time(), sources)
        return self.dir


def export_window(folder: Path, t0: float, t1: float, sources: list[str] | None = None) -> None:
    cfg = load_proc_config(REPO / "processing" / "sources.toml")
    start = datetime.fromtimestamp(t0, tz=timezone.utc)
    stop = datetime.fromtimestamp(t1, tz=timezone.utc)
    print(f"exporting {start:%H:%M:%S}-{stop:%H:%M:%S} UTC to {folder}")
    export(cfg, start, stop, folder, sources)


def load_run(folder: str | Path) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Markers and every exported source of a run folder ({source name: DataFrame})."""
    folder = Path(folder)
    markers = json.loads((folder / "markers.json").read_text(encoding="utf-8"))
    cfg = load_proc_config(REPO / "processing" / "sources.toml")
    raw = {}
    for s in cfg.sources:
        f = folder / f"{s.file_stem}.parquet"
        if f.is_file():
            raw[s.name] = pd.read_parquet(f)
    return markers, raw


def raw_array(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The temperature array with the firmware's own offsets undone (offsets are analysed raw)."""
    from processing.proc_core import undo_firmware_offsets
    return undo_firmware_offsets(raw.get("sensors_array", pd.DataFrame(columns=["time"])),
                                 raw.get("sensors_meta"))


def latest(source: str, seconds: float = 15) -> pd.DataFrame:
    """The last few seconds of a source straight from InfluxDB (for live readouts)."""
    cfg = load_proc_config(REPO / "processing" / "sources.toml")
    s = cfg.source(source)
    flux = (f'from(bucket: "{cfg.bucket}") |> range(start: -{int(seconds)}s) '
            f'|> filter(fn: (r) => r._measurement == "{s.measurement}" and r.device == "{s.device}") '
            f'|> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") '
            f'|> drop(columns: ["_start", "_stop", "_measurement", "device"])')
    return Influx(cfg).query(flux)


def save_result(folder: Path, name: str, text: str) -> None:
    (Path(folder) / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(text)


def fmt_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    return df.to_string(index=False, float_format=lambda v: floatfmt.format(v))
