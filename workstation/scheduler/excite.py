"""Data-collection scheduler: drives the Levoit and the three fan offsets with independent random
processes, and runs randomly drawn workload blocks (idle, Cinebench, FurMark 2, PyTorch training,
7-Zip) alongside them; never the eval-only (held-out) LLM block, which only run_block.py runs.
Logic and design notes: sched_core.py (excitation), workload_core.py (blocks); usage: README.md.

    python workstation/scheduler/excite.py --hours 8 --log-file C:\\cooling\\scheduler\\excite.log
    python workstation/scheduler/excite.py --plan 10 --seed 1     # simulate offline, print a summary
    python workstation/scheduler/excite.py --pick-seed 3.5        # rank seeds by their workload plan
    python workstation/scheduler/excite.py --dry-run              # print payloads instead of publishing
    python workstation/scheduler/excite.py --no-workloads         # actuators only (or --no-excitation)

Environment (or C:\\cooling\\telemetry\\.env, never the repo):
    WS_MQTT_PASS     password of MQTT user `workstation` (writes cooling/fans/cmd, cooling/levoit/cmd,
                     cooling/jobs/#)

Publishes, QoS 1, not retained:
    cooling/fans/cmd         {"ts","seq","mode":"excitation","chassis","cpu","gpu"}  every 5 s + on change
    cooling/levoit/cmd       {"ts","seq","mode":"excitation","level"}               every 60 s + on change
    cooling/jobs/excitation  {"ts","seq","mode","levoit","chassis","cpu","gpu","stock","seed"}  5 s + change
    cooling/jobs/block       {"ts","seq","label","class","block_id","active",...}  start, every 5 s, end
    cooling/jobs/perf        {"ts","seq","label","block_id","run","run_s","score",...}  per scored run
Commands carry an MQTT 5 message expiry (15 s) and are only sent while connected.

On stop (Ctrl+C, Ctrl+Break, --hours reached) it kills a running benchmark, ends the block, sends
all offsets 0 and releases the Levoit.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import random
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "telemetry"))
from hwinfo_core import SeqCounter  # noqa: E402
from sched_core import (  # noqa: E402
    ACTUATORS, TOPIC_FANS, TOPIC_LEVOIT, TOPIC_STATE, Excitation, SchedulerConfig, Setpoint,
    excite_state, fans_cmd, fans_zero, levoit_cmd, load_config, simulate, summarise,
)
from workload_core import (  # noqa: E402
    WorkloadConfig, drawn_threads, load_workload_config, pick_seeds, plan_blocks, plan_summary, workload_rng,
)
from workloads import WorkloadRunner  # noqa: E402
from ws_telemetry import DEFAULT_ENV, mqtt_client, read_env_file  # noqa: E402

log = logging.getLogger("ws-scheduler")
REPO = HERE.parents[1]
DEFAULT_CONFIG = REPO / "workstation" / "config" / "scheduler.toml"
DEFAULT_RECORD_DIR = Path(r"C:\cooling\scheduler")


class Publisher:
    """MQTT (or stdout for --dry-run) with an expiry on actuator commands."""

    def __init__(self, cfg: SchedulerConfig, dry_run: bool):
        self.dry_run = dry_run
        self.expiry = cfg.excitation.cmd_expiry_s
        self.lock = threading.Lock()
        self.mq = None if dry_run else mqtt_client(cfg.mqtt, status=False)
        self.warned_offline = False
        self.pending: list = []          # MQTTMessageInfo of the last send, for the stop commands

    def send(self, topic: str, msg: dict, command: bool) -> bool:
        """True if sent (or printed). Commands are not queued while disconnected: a queued one
        would arrive late on reconnect, so the caller sends a fresh one on its next tick."""
        payload = json.dumps(msg, separators=(",", ":"))
        if self.mq is None:
            with self.lock:
                print(topic, payload, flush=True)
            return True
        if command and not self.mq.is_connected():
            if not self.warned_offline:
                log.warning("not connected: holding actuator commands until the hub is back")
                self.warned_offline = True
            return False
        if command and self.warned_offline:
            log.info("connected again: sending actuator commands")
            self.warned_offline = False
        props = None
        if command:
            from paho.mqtt.packettypes import PacketTypes
            from paho.mqtt.properties import Properties
            props = Properties(PacketTypes.PUBLISH)
            props.MessageExpiryInterval = self.expiry
        info = self.mq.publish(topic, payload, qos=1, properties=props)
        if command:
            with self.lock:
                self.pending.append(info)
                del self.pending[:-4]
        return True

    def flush(self, timeout_s: float) -> None:
        """Wait for the last few messages (the stop commands) to reach the broker."""
        for info in self.pending:
            try:
                info.wait_for_publish(timeout_s)
            except (RuntimeError, ValueError) as e:
                log.warning("stop command not confirmed: %r", e)

    def close(self) -> None:
        if self.mq is not None:
            self.mq.loop_stop()
            self.mq.disconnect()


class Recorder:
    """Appends every setpoint change and block event to a JSONL file: the offline record."""

    def __init__(self, path: Path | None):
        self.f = None
        self.lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a", encoding="utf-8", buffering=1)
            log.info("recording the schedule to %s", path)

    def write(self, rec: dict) -> None:
        if self.f is not None:
            line = json.dumps({"ts": round(time.time(), 3), **rec}, separators=(",", ":")) + "\n"
            with self.lock:
                self.f.write(line)

    def close(self) -> None:
        if self.f is not None:
            self.f.close()


def describe(sp: Setpoint) -> str:
    if sp.stock:
        return "stock (Levoit off, offsets 0)"
    return f"levoit {sp.levoit:2d}  chassis +{sp.chassis:<3d} cpu +{sp.cpu:<3d} gpu +{sp.gpu:<3d}"


def run(cfg: SchedulerConfig, wcfg: WorkloadConfig | None, excite: bool, seed: int,
        hours: float | None, dry_run: bool, record_path: Path | None, stop: threading.Event) -> None:
    ecfg = cfg.excitation
    seq = SeqCounter()
    pub = Publisher(cfg, dry_run)
    rec = Recorder(record_path)
    t0 = time.time()
    deadline = t0 + hours * 3600 if hours else None
    rec.write({"event": "start", "seed": seed, "excitation": vars(ecfg) if excite else None,
               "workload": [vars(b) for b in wcfg.blocks] if wcfg else None})
    log.info("scheduler started, seed %d: %s%s", seed,
             " + ".join(n for n, on in (("excitation", excite), ("workloads", wcfg)) if on),
             f", stopping after {hours:g} h" if hours else "")

    worker = None
    if wcfg is not None:
        runner = WorkloadRunner(wcfg, workload_rng(seed), stop,
                                lambda topic, msg: pub.send(topic, msg, command=False), seq, rec.write)
        worker = threading.Thread(target=runner.run, name="workloads", daemon=True)
        worker.start()

    ex = Excitation(ecfg, random.Random(seed), t0) if excite else None
    next_fans = next_levoit = next_state = 0.0
    try:
        while not stop.is_set():
            now = time.time()
            if deadline is not None and now >= deadline:
                log.info("--hours reached")
                break
            if worker is not None and not worker.is_alive():
                log.error("the workload runner stopped; ending the session")
                break
            if ex is not None:
                sp = ex.step(now)
                if sp.changed:
                    log.info("%s", describe(sp))
                    rec.write({"event": "setpoint", **sp.as_dict(), "changed": sorted(sp.changed)})
                # A command held back while disconnected is retried on the next tick.
                if sp.changed & {"chassis", "cpu", "gpu"} or now >= next_fans:
                    if pub.send(TOPIC_FANS, fans_cmd(now, seq("fans"), sp), command=True):
                        next_fans = now + ecfg.fan_refresh_s
                if "levoit" in sp.changed or now >= next_levoit:
                    if pub.send(TOPIC_LEVOIT, levoit_cmd(now, seq("levoit"), sp.levoit), command=True):
                        next_levoit = now + ecfg.levoit_refresh_s
                if sp.changed or now >= next_state:
                    pub.send(TOPIC_STATE, excite_state(now, seq("state"), sp, seed), command=False)
                    next_state = now + ecfg.state_refresh_s
            stop.wait(1.0 - (time.time() % 1.0))     # tick on wall-clock seconds
    finally:
        stop.set()
        if worker is not None:
            worker.join(30)                           # kills a running benchmark, ends the block
            if worker.is_alive():
                log.warning("the workload runner did not finish within 30 s")
        if ex is not None:
            now = time.time()
            log.info("stopping: offsets to 0, Levoit %s",
                     "released to manual" if ecfg.on_exit_levoit < 0 else "off")
            pub.pending.clear()
            ok = pub.send(TOPIC_FANS, fans_zero(now, seq("fans")), command=True)
            ok &= pub.send(TOPIC_LEVOIT, levoit_cmd(now, seq("levoit"), ecfg.on_exit_levoit),
                           command=True)
            if not ok:
                log.warning("hub unreachable at stop: fans fall back to full cooling within 15 s on their "
                            "own; the Levoit keeps its last level")
            pub.flush(3)
        rec.write({"event": "stop"})
        rec.close()
        pub.close()


def plan(cfg: SchedulerConfig, wcfg: WorkloadConfig | None, seed: int, hours: float) -> None:
    if wcfg is not None:
        blocks = plan_blocks(wcfg, workload_rng(seed), hours)
        print(f"seed {seed}: workload blocks for {hours:g} h")
        for t, spec, dur in blocks:
            n = drawn_threads(spec)
            print(f"  {time.strftime('%H:%M:%S', time.gmtime(t))}  {spec.label:10s} {dur / 60:5.1f} min"
                  + (f"  (7-Zip {n} threads)" if n else ""))
        s = plan_summary(blocks, hours)
        print("  share (clipped at the end): "
              + ", ".join(f"{k} {v:.0%}" for k, v in sorted(s["share"].items())))
        print("  last hour (min): " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(s["last_min"].items())) + "\n")
    sps = simulate(cfg.excitation, seed, hours)
    print(f"seed {seed}, {hours:g} h simulated at 1 s")
    print("schedule (changes only):")
    for i, sp in enumerate(sps):
        if sp.changed:
            print(f"  {time.strftime('%H:%M:%S', time.gmtime(i))}  {describe(sp)}")
    s = summarise(sps)
    print(f"\nstock share: {s['stock_fraction']:.1%} (target {cfg.excitation.stock_fraction:.0%})")
    print("mean hold while excited (min; stock periods cut holds short):")
    for a in ACTUATORS:
        print(f"  {a:8s} {s['mean_hold_min'][a]:5.1f}   values: "
              + " ".join(f"{v}:{n / 60:.0f}m" for v, n in sorted(s['histogram'][a].items())))
    print("correlation between commanded inputs    all     excited only")
    for k in s["corr_all"]:
        print(f"  {k:16s}                      {s['corr_all'][k]:+.2f}   {s['corr_excited'][k]:+.2f}")
    print("(the shared stock periods correlate the inputs overall; within excited periods they are"
          " independent)")


def pick(wcfg: WorkloadConfig, hours: float, start: int, count: int) -> None:
    rows = pick_seeds(wcfg, hours, range(start, start + count))
    print(f"{len(rows)} of {count} seeds from {start} pass the checks in workload_core.pick_seeds; best first:")
    for seed, sc, s in rows[:10]:
        print(f"  --seed {seed}  score {sc:.2f}  share "
              + " ".join(f"{k} {v:.0%}" for k, v in sorted(s["share"].items()))
              + "  | last hour " + " ".join(f"{k} {v:.0f}m" for k, v in sorted(s["last_min"].items())))
    print("Check the one you choose with --plan <hours> --seed <n>.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--env-file", default=str(DEFAULT_ENV))
    ap.add_argument("--log-file", help="also log to this file (rotated, 5 x 2 MB)")
    ap.add_argument("--seed", type=int, help="random seed (default: the start time; always logged)")
    ap.add_argument("--hours", type=float, help="stop after this many hours (default: run until stopped)")
    ap.add_argument("--dry-run", action="store_true", help="print payloads instead of publishing")
    ap.add_argument("--plan", type=float, metavar="HOURS", help="simulate offline and print a summary")
    ap.add_argument("--pick-seed", type=float, metavar="HOURS",
                    help="rank seeds by their workload plan for a session of HOURS and print the best")
    ap.add_argument("--seed-start", type=int, default=1, help="first seed --pick-seed tries")
    ap.add_argument("--seed-count", type=int, default=2000, help="seeds --pick-seed tries")
    ap.add_argument("--no-workloads", action="store_true", help="actuator excitation only")
    ap.add_argument("--no-excitation", action="store_true", help="workload blocks only")
    ap.add_argument("--record-dir", default=str(DEFAULT_RECORD_DIR),
                    help="folder for the JSONL schedule record (not written with --dry-run)")
    args = ap.parse_args()

    handlers: list[logging.Handler] = [logging.StreamHandler()] if sys.stderr else []
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(args.log_file, maxBytes=2_000_000,
                                                             backupCount=5, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.no_workloads and args.no_excitation:
        sys.exit("--no-workloads and --no-excitation together leave nothing to do")
    wcfg = None if args.no_workloads else load_workload_config(args.config)
    if wcfg is not None and not wcfg.blocks:
        sys.exit(f"no [[workload.blocks]] in {args.config} (use --no-workloads for excitation only)")
    if args.pick_seed:
        if wcfg is None:
            sys.exit("--pick-seed ranks workload plans: drop --no-workloads")
        pick(wcfg, args.pick_seed, args.seed_start, args.seed_count)
        return
    seed = args.seed if args.seed is not None else int(time.time())
    if args.plan:
        plan(cfg, wcfg, seed, args.plan)
        return
    read_env_file(Path(args.env_file))

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    record = None if args.dry_run else (
        Path(args.record_dir) / f"session-{time.strftime('%Y%m%d-%H%M%S')}-seed{seed}.jsonl")
    run(cfg, wcfg, not args.no_excitation, seed, args.hours, args.dry_run, record, stop)


if __name__ == "__main__":
    main()
