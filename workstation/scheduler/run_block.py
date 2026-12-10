"""Run one named workload block (or a few in a row) and log it to MQTT, as excite.py does.

For evaluation traces and commissioning, not excitation: it runs exactly the block you name,
including eval-only blocks such as the held-out LLM inference block (T4), which excite.py can never
draw. It sends no actuator commands.

    python workstation/scheduler/run_block.py --block llm --minutes 15
    python workstation/scheduler/run_block.py --block furmark --minutes 5 --repeat 2 --gap-min 5
    python workstation/scheduler/run_block.py --block train --minutes 4 --dry-run
    python workstation/scheduler/run_block.py --block combo --minutes 3 --threads 8

Publishes cooling/jobs/block and cooling/jobs/perf (MQTT user `workstation`, password WS_MQTT_PASS
in C:\\cooling\\telemetry\\.env), and appends the events to C:\\cooling\\scheduler\\blocks-<start>.jsonl.
Gaps between repeats are published as an `idle` block.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import random
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "telemetry"))
from excite import DEFAULT_CONFIG, DEFAULT_RECORD_DIR, Publisher, Recorder  # noqa: E402
from hwinfo_core import SeqCounter  # noqa: E402
from sched_core import load_config  # noqa: E402
from workload_core import BlockSpec, WorkloadConfig, load_workload_config  # noqa: E402
from workloads import WorkloadRunner  # noqa: E402
from ws_telemetry import DEFAULT_ENV, read_env_file  # noqa: E402

log = logging.getLogger("ws-scheduler")
IDLE = BlockSpec("idle", "idle", "idle", 1, 1e9)


class BlockSession:
    """An MQTT publisher plus a WorkloadRunner, for running named blocks from other scripts
    (commissioning, evaluation traces). Call run(label, seconds); close() at the end."""

    def __init__(self, config: str | Path = DEFAULT_CONFIG, dry_run: bool = False,
                 record: Path | None = None, stop: threading.Event | None = None,
                 env_file: Path = DEFAULT_ENV, client_id: str | None = None):
        if not dry_run:
            read_env_file(Path(env_file))
        self.cfg = load_config(config)
        if client_id:     # a second client next to excite.py needs its own id
            self.cfg = dataclasses.replace(self.cfg, mqtt=dataclasses.replace(self.cfg.mqtt, client_id=client_id))
        self.wcfg: WorkloadConfig = load_workload_config(config)
        self.stop = stop or threading.Event()
        self.pub = Publisher(self.cfg, dry_run)
        self.rec = Recorder(record)
        self.seq = SeqCounter()
        self.runner = WorkloadRunner(self.wcfg, random.Random(0), self.stop,
                                     lambda t, m: self.pub.send(t, m, command=False), self.seq,
                                     self.rec.write)
        self.block_id = int(time.time()) % 1_000_000 * 10   # distinct from excite.py's 1, 2, 3...

    def run(self, label: str, seconds: float, threads: int | None = None):
        spec = IDLE if label == "idle" else self.wcfg.block(label)
        if spec.kind == "combo":       # by name: the given count, else the first in its list
            spec = dataclasses.replace(spec, threads=(threads or spec.threads[0],))
        self.block_id += 1
        return self.runner.run_one(spec, seconds, self.block_id)

    def close(self) -> None:
        self.rec.close()
        self.pub.flush(3)
        self.pub.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", required=True, help="block label from scheduler.toml")
    ap.add_argument("--minutes", type=float, required=True, help="length of each block")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--gap-min", type=float, default=0.0, help="idle minutes between repeats")
    ap.add_argument("--threads", type=int, help="combo: 7-Zip thread count (default: the first in its list)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--env-file", default=str(DEFAULT_ENV))
    ap.add_argument("--dry-run", action="store_true", help="print payloads instead of publishing")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    record = None if args.dry_run else DEFAULT_RECORD_DIR / f"blocks-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    s = BlockSession(args.config, args.dry_run, record, stop, Path(args.env_file))
    s.wcfg.block(args.block) if args.block != "idle" else None    # fail fast on a bad label
    try:
        for i in range(args.repeat):
            if stop.is_set():
                break
            if i and args.gap_min > 0:
                s.run("idle", args.gap_min * 60)
            b = s.run(args.block, args.minutes * 60, args.threads)
            log.info("%s: %d runs, %d scored", args.block, b.runs, b.scored)
    finally:
        stop.set()
        s.close()


if __name__ == "__main__":
    main()
