"""Hub load test (design: Metrics, Scalability; requirement R8): N simulated sensor nodes against the
Orange Pi hub, and what that costs the hub.

    python -m evaluation.loadtest run [--n 1 10 50 100] [--warmup 60] [--measure 120] [--dry-run]
    python -m evaluation.loadtest analyse evaluation/results/loadtest/<run>
    python -m evaluation.loadtest cleanup [--dry-run]

NEVER run it during a rig session: it loads the hub that stores the rig's data, and the hub's CPU
and memory are the result. `run` asks for confirmation (skip with --yes) and refuses the 03:15-04:00
window of the nightly InfluxDB backup.

Each simulated node is its own MQTT 5 client over TLS (port 8883, the hub's CA) publishing the
ESP32's real cooling/sensors/array payload ({"ts","seq","n","ok","t_<key>"...}, 8 sensors, QoS 1)
at 1 Hz, with the nodes' phases spread over the second. They publish to cooling/loadtest/lt<NNN>,
which Telegraf stores as measurement `loadtest` (tag device=lt<NNN>) in bucket raw: the same write
path as the real data, but never the `sensors` measurement. All nodes share the broker user
`loadtest` (one password, own client ids); the hub needs that user, an ACL entry and a Telegraf
topic first (README: "Hub load test").

Per step (a baseline with N = 0, then each N ascending; the fleet grows between steps), after
`warmup` seconds, over `measure` seconds:
- hub CPU (all cores and per process: mosquitto, telegraf, influxd), memory and swap, from one
  long-lived `ssh opz3` shell loop reading /proc every 5 s;
- Mosquitto PUBLISH rate in and out from $SYS (1 min moving averages);
- Telegraf's write rate and InfluxDB's mean write latency, from InfluxDB's own /metrics
  (/api/v2/write requests and their duration; Telegraf is its only writer) in the same loop;
- end-to-end publish-to-store latency: a few probe nodes' points are polled back through an SSH
  tunnel every 0.5 s and compared with the source ts (bounded by the poll interval; the bound is
  reported); and message loss: stored vs published messages in the window.

Outputs in evaluation/results/loadtest/<stamp>/ (git-ignored): raw samples, summary.csv,
summary.md (table and the N at which the hub saturates) and loadtest.png. `run` ends with the
cleanup (it waits for the agg5s task's last pass, then deletes measurement `loadtest` from raw and
agg5s) unless --keep.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import random
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .loadtest_core import (
    MEASUREMENT, PROCS, SENSOR_KEYS, Thresholds, check_payload_shape, delete_predicate, flux_count,
    flux_probe, hub_rates, hub_script, mean, node_id, node_topic, parse_hub_block, parse_probe_csv,
    payload, pct, probe_latencies, saturated, saturation_n, schedule,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "evaluation" / "results" / "loadtest"
CTRL_CFG = REPO / "controller" / "config.toml"
SSH_HOST = "opz3"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
TUNNEL_PORT = 18086
USER = "loadtest"
PASS_ENV = "LOADTEST_MQTT_PASS"
SYS_TOPICS = ("$SYS/broker/load/publish/received/1min", "$SYS/broker/load/publish/sent/1min",
              "$SYS/broker/clients/connected", "$SYS/broker/heap/current")
log = logging.getLogger("evaluation.loadtest")


def read_env(path: Path) -> None:
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def mqtt_cfg() -> dict:
    with open(CTRL_CFG, "rb") as f:
        mq = tomllib.load(f)["mqtt"]
    read_env(Path(mq.get("env_file", r"C:\cooling\telemetry\.env")))
    return mq


# --- MQTT fleet --------------------------------------------------------------------------------

class Fleet:
    """N MQTT clients, one per simulated node. In a dry run they only check and count payloads."""

    def __init__(self, mq: dict, dry: bool, connect_per_s: float = 20.0):
        self.mq, self.dry, self.rate = mq, dry, connect_per_s
        self.clients: list = []
        self.seq: list[int] = []
        self.rng = random.Random(1)
        self.password = None if dry else os.environ.get(PASS_ENV)
        if not dry and not self.password:
            sys.exit(f"{PASS_ENV} is not set (environment or {mq.get('env_file')})")

    def grow(self, n: int) -> None:
        while len(self.clients) < n:
            i = len(self.clients)
            self.clients.append(None if self.dry else self._connect(i))
            self.seq.append(0)
            if not self.dry:
                time.sleep(1.0 / self.rate)        # a TLS handshake each: do not storm the hub
        if not self.dry:
            t_end = time.time() + 30
            while time.time() < t_end and not all(c.is_connected() for c in self.clients):
                time.sleep(0.2)
            down = sum(not c.is_connected() for c in self.clients)
            if down:
                log.warning("%d of %d nodes not connected after 30 s", down, n)

    def _connect(self, i: int):
        import paho.mqtt.client as mqtt
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"loadtest-{node_id(i)}",
                        protocol=mqtt.MQTTv5)
        c.username_pw_set(USER, self.password)
        c.tls_set(ca_certs=self.mq["ca_path"])
        c.reconnect_delay_set(1, 30)
        c.connect_async(self.mq["host"], int(self.mq["port"]), keepalive=60)
        c.loop_start()
        return c

    def publish(self, i: int) -> tuple[int, float]:
        self.seq[i] += 1
        ts = time.time()
        text = payload(ts, self.seq[i], self.rng)
        if self.dry:
            if self.seq[i] == 1 and not check_payload_shape(text):
                raise RuntimeError(f"payload shape check failed: {text}")
        else:
            self.clients[i].publish(node_topic(i), text, qos=1)
        return self.seq[i], ts

    def close(self) -> None:
        for c in self.clients:
            if c is not None:
                c.disconnect()
                c.loop_stop()


def publish_step(fleet: Fleet, n: int, t0: float, seconds: int, seed: int, sink: list) -> None:
    """Runs the step's schedule; appends (node, seq, ts, lag) per publish to sink."""
    for due, i in schedule(n, t0, seconds, seed):
        d = due - time.time()
        if d > 0:
            time.sleep(d)
        seq, ts = fleet.publish(i)
        sink.append((node_id(i), seq, ts, ts - due))


# --- $SYS listener --------------------------------------------------------------------------------

class SysListener:
    def __init__(self, mq: dict | None, password: str | None):
        self.rows: list[tuple[float, str, float]] = []
        self.lock = threading.Lock()
        self.c = None
        if mq is None:
            return
        import paho.mqtt.client as mqtt
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="loadtest-sys", protocol=mqtt.MQTTv5)
        c.username_pw_set(USER, password)
        c.tls_set(ca_certs=mq["ca_path"])
        c.on_connect = lambda cl, *_: [cl.subscribe(t, qos=0) for t in SYS_TOPICS]
        c.on_message = self._on
        c.connect_async(mq["host"], int(mq["port"]))
        c.loop_start()
        self.c = c

    def _on(self, _c, _u, m) -> None:
        try:
            v = float(m.payload.decode().split()[0])
        except (ValueError, IndexError, UnicodeDecodeError):
            return
        with self.lock:
            self.rows.append((time.time(), m.topic, v))

    def add(self, topic: str, v: float) -> None:       # dry run
        with self.lock:
            self.rows.append((time.time(), topic, v))

    def close(self) -> None:
        if self.c is not None:
            self.c.disconnect()
            self.c.loop_stop()


# --- hub sampler ------------------------------------------------------------------------------------

class HubSampler:
    """One `ssh opz3 sh -s` running HUB_SCRIPT; parses its blocks as they arrive."""

    def __init__(self, period_s: float = 5.0, dry_load=None):
        self.samples = []
        self.tck, self.ncpu = 100.0, 4
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.dry_load = dry_load
        if dry_load is not None:
            self.t = threading.Thread(target=self._fake, args=(period_s,), daemon=True)
            self.p = None
        else:
            # binary stdin: a text pipe on Windows turns "\n" into "\r\n", and sh then fails on
            # every line (the 9 Dec first real run recorded no hub samples because of it)
            self.p = subprocess.Popen(SSH + [SSH_HOST, "sh -s"], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.p.stdin.write(hub_script(period_s).encode("utf-8"))
            self.p.stdin.close()
            self.out = io.TextIOWrapper(self.p.stdout, encoding="utf-8", errors="replace")
            self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self) -> None:
        block: list[str] = []
        for line in self.out:
            line = line.rstrip("\r\n")
            if line.startswith("TCK "):
                f = line.split()
                self.tck, self.ncpu = float(f[1]), int(f[2])
            elif line == ".":
                s = parse_hub_block(block)
                if s:
                    with self.lock:
                        self.samples.append(s)
                block = []
            else:
                block.append(line)

    def _fake(self, period_s: float) -> None:
        """Dry run: synthetic /proc and /metrics text through the real parser."""
        rng = random.Random(2)
        tot = idle = 0.0
        ticks = {p: 0.0 for p in PROCS}
        wc = ws = pts = 0.0
        while not self.stop_ev.is_set():
            n = self.dry_load()
            dt = period_s * 100 * 4
            busy = min(0.95, 0.06 + 0.004 * n + rng.uniform(0, 0.01))
            tot += dt
            idle += dt * (1 - busy)
            for p, k in zip(PROCS, (0.002, 0.001, 0.0015)):
                ticks[p] += 100 * period_s * (0.01 + k * n)
            wc += period_s
            ws += period_s * (0.004 + 0.0001 * n)
            pts += period_s * (40 + 9 * n)
            lines = [f"@ {time.time():.6f}", f"cpu  {tot * busy:.0f} 0 0 {idle:.0f} 0 0 0 0 0 0",
                     "MemTotal:  988000 kB", f"MemAvailable: {520000 - 900 * n:.0f} kB",
                     "SwapTotal: 494000 kB", "SwapFree: 494000 kB", f"L {0.3 + 0.02 * n:.2f} 0.2 0.1 1/100 1"]
            lines += [f"P {p} {ticks[p]:.0f} 0 {30000 + 200 * n}" for p in PROCS]
            lines += [f'M http_api_request_duration_seconds_count{{method="POST",path="/api/v2/write",'
                      f'status="2XX"}} {wc:.0f}',
                      f'M http_api_request_duration_seconds_sum{{method="POST",path="/api/v2/write",'
                      f'status="2XX"}} {ws:.6f}',
                      f"M storage_writer_ok_points{{path=\"/var/lib/influxdb/engine\"}} {pts:.0f}"]
            s = parse_hub_block(lines)
            with self.lock:
                self.samples.append(s)
            self.stop_ev.wait(period_s)

    def rates(self) -> list[dict]:
        with self.lock:
            s = list(self.samples)
        return [hub_rates(a, b, self.tck, self.ncpu) for a, b in zip(s, s[1:])]

    def close(self) -> None:
        self.stop_ev.set()
        if self.p is not None:
            self.p.terminate()
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()


# --- InfluxDB query-back through an SSH tunnel ----------------------------------------------------

class InfluxHttp:
    def __init__(self, token: str, org: str = "cooling"):
        self.token, self.org = token, org
        self.tunnel = subprocess.Popen(SSH + ["-N", "-o", "ExitOnForwardFailure=yes", "-L",
                                              f"{TUNNEL_PORT}:127.0.0.1:8086", SSH_HOST])
        time.sleep(3)
        if self.tunnel.poll() is not None:
            raise RuntimeError(f"ssh tunnel to {SSH_HOST} failed (port {TUNNEL_PORT} in use?)")

    def query(self, flux: str, timeout: float = 10) -> str:
        body = json.dumps({"query": flux, "type": "flux", "dialect": {"annotations": [], "header": True}})
        req = urllib.request.Request(f"http://127.0.0.1:{TUNNEL_PORT}/api/v2/query?org={self.org}",
                                     data=body.encode(), headers={
                                         "Authorization": f"Token {self.token}",
                                         "Content-Type": "application/json", "Accept": "application/csv"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8")

    def close(self) -> None:
        self.tunnel.terminate()


class Probe:
    """Polls the probe nodes' stored points every `period` s; keeps (start, end, points) per poll."""

    def __init__(self, influx: InfluxHttp | None, period: float = 0.5, dry_store=None):
        self.influx, self.period, self.dry_store = influx, period, dry_store
        self.devices: list[str] = []
        self.polls: list[tuple[float, float, set]] = []
        self.errors = 0
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def set_devices(self, devs: list[str]) -> None:
        with self.lock:
            self.devices = devs
            self.polls = []                    # a new step starts a new poll series

    def _loop(self) -> None:
        while not self.stop_ev.is_set():
            with self.lock:
                devs = list(self.devices)
            start = time.time()
            pts = None
            if devs:
                try:
                    if self.dry_store is not None:
                        pts = self.dry_store(devs, start)
                    elif self.influx is not None:
                        pts = parse_probe_csv(self.influx.query(flux_probe("raw", devs)))
                except Exception as e:  # noqa: BLE001 - a failed poll is counted, not fatal
                    self.errors += 1
                    log.debug("probe poll failed: %s", e)
            if pts is not None:
                with self.lock:
                    if devs == self.devices:
                        self.polls.append((start, time.time(), pts))
            self.stop_ev.wait(max(0.0, self.period - (time.time() - start)))

    def take(self) -> list[tuple[float, float, set]]:
        with self.lock:
            return list(self.polls)

    def close(self) -> None:
        self.stop_ev.set()


# --- run -------------------------------------------------------------------------------------------

def confirm_safe(args) -> None:
    hhmm = datetime.now().strftime("%H:%M")
    if "03:15" <= hhmm <= "04:00" and not args.dry_run:
        sys.exit("03:15-04:00 is the hub's nightly InfluxDB backup window; run the load test another time")
    if args.yes or args.dry_run:
        return
    print("The load test loads the hub that stores the rig's data. It must not run during a rig session\n"
          "(excitation, commissioning, evaluation.hw, controller). Is the rig idle? [y/N] ", end="", flush=True)
    if input().strip().lower() not in ("y", "yes"):
        sys.exit("aborted")


def write_csv(path: Path, rows: list, header: list[str] | None = None) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows and isinstance(rows[0], dict):
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        else:
            w = csv.writer(f)
            if header:
                w.writerow(header)
            w.writerows(rows)


def cmd_run(args) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    confirm_safe(args)
    ns = sorted(set(args.n))
    steps = ([0] if args.baseline else []) + ns
    out = OUT / (datetime.now().strftime("%Y%m%d-%H%M%S") + ("-dry" if args.dry_run else ""))
    out.mkdir(parents=True, exist_ok=True)
    total = len(steps) * (args.warmup + args.measure)
    log.info("steps N = %s, %d s each: about %.0f min; results -> %s", steps, args.warmup + args.measure,
             total / 60, out)

    cur_n = [0]
    if args.dry_run:
        mq = None
        fleet = Fleet({}, dry=True)
        sysl = SysListener(None, None)
        hub = HubSampler(args.hub_period, dry_load=lambda: cur_n[0])
        rng = random.Random(3)
        stored: dict = {}                        # (device, ts) -> store time, synthetic

        def dry_store(devs, now):
            return {k for k, t in stored.items() if k[0] in devs and t <= now}
        influx, probe = None, Probe(None, args.probe_period, dry_store=dry_store)
    else:
        mq = mqtt_cfg()
        fleet = Fleet(mq, dry=False)
        sysl = SysListener(mq, fleet.password)
        hub = HubSampler(args.hub_period)
        token = os.environ.get("INFLUX_TOKEN")
        influx = InfluxHttp(token) if token else None
        if influx is None:
            log.warning("INFLUX_TOKEN not set: no end-to-end latency or loss (hub metrics still recorded)")
        probe = Probe(influx, args.probe_period)

    meta = {"args": {k: v for k, v in vars(args).items() if k != "func"}, "dry_run": args.dry_run,
            "sensor_keys": list(SENSOR_KEYS), "measurement": MEASUREMENT, "steps": []}
    pubs: list[tuple] = []
    lat_rows: list[dict] = []
    try:
        for n in steps:
            fleet.grow(n)
            cur_n[0] = n
            probe.set_devices([node_id(i) for i in range(min(n, args.probe_nodes))])
            t0 = math.ceil(time.time()) + 1.0
            sink: list = []
            secs = args.warmup + args.measure
            log.info("N = %d: publishing for %d s", n, secs)
            if args.dry_run:
                th = threading.Thread(target=publish_step, args=(fleet, n, t0, secs, n, sink), daemon=True)
                th.start()
                k = 0
                while th.is_alive() or k < len(sink):  # synthetic store: ts + 50..300 ms
                    for dev, _seq, ts, _lag in sink[k:]:
                        stored[(dev, round(ts, 3))] = ts + rng.uniform(0.05, 0.3)
                    k = len(sink)
                    if n == 0:
                        sysl.add(SYS_TOPICS[0], 60.0 * 5)
                    else:
                        sysl.add(SYS_TOPICS[0], 60.0 * (n + 5))
                        sysl.add(SYS_TOPICS[1], 60.0 * (n + 5))
                    sysl.add(SYS_TOPICS[2], n + 6)
                    th.join(0.5)
            elif n:
                publish_step(fleet, n, t0, secs, n, sink)
            else:
                time.sleep(max(0.0, t0 + secs - time.time()))
            m0, m1 = t0 + args.warmup, t0 + secs
            sent_meas = [r for r in sink if m0 <= r[2] < m1]
            time.sleep(args.grace)                    # let the last points reach InfluxDB
            stored_n = math.nan
            if args.dry_run:
                stored_n = sum(1 for r in sent_meas if (r[0], round(r[2], 3)) in stored)
            elif influx is not None and n:
                try:
                    txt = influx.query(flux_count("raw", int(m0 * 1e9), int(m1 * 1e9)))
                    vals = [row.get("_value") for row in csv.DictReader(txt.splitlines()) if row.get("_value")]
                    stored_n = float(vals[0]) if vals else 0.0
                except Exception as e:  # noqa: BLE001
                    log.warning("count query failed: %s", e)
            elif n == 0:
                stored_n = 0.0
            lat = [dict(r, n=n) for r in probe_latencies(probe.take()) if m0 <= r["ts"] < m1]
            lat_rows += lat
            pubs += [(n,) + r for r in sink]
            meta["steps"].append({"n": n, "t0": t0, "measure_start": m0, "measure_end": m1,
                                  "sent": len(sent_meas), "stored": stored_n, "probe_errors": probe.errors})
            log.info("N = %d: sent %d, stored %s, %d latency samples", n, len(sent_meas), stored_n, len(lat))
    finally:
        probe.close()
        hub.close()
        sysl.close()
        fleet.close()
        if influx is not None:
            influx.close()
        meta["hub"] = {"tck": hub.tck, "ncpu": hub.ncpu}
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        hub_rows = hub.rates()
        if not hub_rows:
            log.warning("no hub samples recorded (ssh %s sampler): hub CPU and memory columns will be empty", SSH_HOST)
        write_csv(out / "hub.csv", hub_rows)
        write_csv(out / "sys.csv", sysl.rows, ["t", "topic", "value"])
        write_csv(out / "latency.csv", lat_rows)
        write_csv(out / "publishes.csv", pubs, ["n", "device", "seq", "ts", "lag_s"])
    analyse(out)
    if not args.keep:
        if args.dry_run:
            cleanup(dry=True)
        else:
            log.info("waiting %d s for the agg5s task's last pass before the cleanup", args.agg_wait)
            time.sleep(args.agg_wait)
            cleanup(dry=False)
    return out


# --- analyse ----------------------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: (float(v) if _num(v) else v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def summarise(meta: dict, hub: list[dict], sysr: list[dict], lat: list[dict], pubs: list[dict]) -> list[dict]:
    rows = []
    for st in meta["steps"]:
        n, m0, m1 = st["n"], st["measure_start"], st["measure_end"]
        dur = m1 - m0
        h = [r for r in hub if m0 <= r["t"] - r["dt"] and r["t"] <= m1]
        s1 = [r for r in sysr if m0 + 60 <= r["t"] <= m1 + 15]         # 1 min averages inside the window
        if not s1:                                                      # step shorter than 75 s
            s1 = [r for r in sysr if m0 <= r["t"] <= m1 + 15]
        lt = [r["latency_s"] for r in lat if r["n"] == n]
        lag = [r["lag_s"] for r in pubs if r["n"] == n and m0 <= r["ts"] < m1]
        sent, stored = st["sent"], st["stored"]
        row = {"n": n, "sent": sent, "stored": stored,
               "loss_pct": 100.0 * (1 - stored / sent) if sent and not math.isnan(stored) else math.nan,
               "pub_per_s": sent / dur, "stored_per_s": stored / dur if not math.isnan(stored) else math.nan,
               "pub_lag_p99_s": pct(lag, 99)}
        for k in ("cpu_pct", "load1", "mem_used_mb", "swap_used_mb", "influx_writes_per_s",
                  "influx_points_per_s", "influx_write_ms") + tuple(f"{p}_cpu_pct" for p in PROCS) + \
                tuple(f"{p}_rss_mb" for p in PROCS):
            row[f"{k}_mean"] = mean([r.get(k, math.nan) for r in h])
        row["cpu_pct_max"] = max((r["cpu_pct"] for r in h if not math.isnan(r["cpu_pct"])), default=math.nan)
        row["mem_avail_mb_min"] = min((r["mem_avail_mb"] for r in h), default=math.nan)
        row["mem_total_mb"] = mean([r["mem_used_mb"] + r["mem_avail_mb"] for r in h])
        for key, topic in (("mosq_pub_in_per_s", SYS_TOPICS[0]), ("mosq_pub_out_per_s", SYS_TOPICS[1])):
            row[key] = mean([r["value"] / 60.0 for r in s1 if r["topic"] == topic])
        row["mosq_clients"] = mean([r["value"] for r in s1 if r["topic"] == SYS_TOPICS[2]])
        row["e2e_samples"] = len(lt)
        row["e2e_p50_s"], row["e2e_p95_s"] = pct(lt, 50), pct(lt, 95)
        row["e2e_max_s"] = max(lt) if lt else math.nan
        row["e2e_bound_s"] = mean([r["bound_s"] for r in lat if r["n"] == n])
        rows.append(row)
    return rows


TABLE = [("n", "N", "{:.0f}"), ("pub_per_s", "pub msg/s", "{:.1f}"), ("loss_pct", "loss %", "{:.2f}"),
         ("cpu_pct_mean", "hub CPU %", "{:.1f}"), ("cpu_pct_max", "CPU max %", "{:.1f}"),
         ("mosquitto_cpu_pct_mean", "mosq %core", "{:.1f}"), ("telegraf_cpu_pct_mean", "telegraf %core", "{:.1f}"),
         ("influxd_cpu_pct_mean", "influxd %core", "{:.1f}"), ("mem_used_mb_mean", "mem used MB", "{:.0f}"),
         ("mem_avail_mb_min", "mem avail min MB", "{:.0f}"), ("mosq_pub_in_per_s", "mosq in/s", "{:.1f}"),
         ("influx_writes_per_s_mean", "telegraf writes/s", "{:.2f}"),
         ("influx_points_per_s_mean", "influx points/s", "{:.0f}"), ("influx_write_ms_mean", "write ms", "{:.1f}"),
         ("e2e_p50_s", "e2e p50 s", "{:.3f}"), ("e2e_p95_s", "e2e p95 s", "{:.3f}"),
         ("pub_lag_p99_s", "gen lag p99 s", "{:.3f}")]


def fmt(v, f: str) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f.format(v)


def markdown(rows: list[dict], sat: dict, th: Thresholds, dry: bool) -> str:
    lines = ["# Hub load test" + (" - DRY RUN (synthetic hub, not evidence)" if dry else ""), "",
             "| " + " | ".join(h for _, h, _ in TABLE) + " |", "|" + " --- |" * len(TABLE)]
    lines += ["| " + " | ".join(fmt(r.get(k), f) for k, _, f in TABLE) + " |" for r in rows]
    n_sat = sat["n_sat"]
    lines += ["", f"Saturation criteria: hub CPU > {th.cpu_pct:g} %, MemAvailable < {th.mem_avail_mb:g} MB, "
              f"loss > {th.loss_pct:g} %, end-to-end p95 > {th.latency_p95_s:g} s.", "",
              "**Saturation N: " + ("not reached" if math.isinf(n_sat) else f"{n_sat:.0f}") +
              ("** (measured): " if sat["measured"] else "** (not measured): ") + sat["why"]]
    gen = [r["n"] for r in rows if r.get("pub_lag_p99_s", 0) > th.pub_lag_p99_s]
    if gen:
        lines += ["", f"Warning: the generator fell behind its schedule (lag p99 > {th.pub_lag_p99_s} s) at "
                  f"N = {gen}; those steps measure the workstation, not the hub."]
    for r in rows:
        why = saturated(r, th)
        if why:
            lines.append(f"- N = {r['n']:.0f}: {'; '.join(why)}")
    return "\n".join(lines) + "\n"


def figure(rows: list[dict], th: Thresholds, path: Path, dry: bool, ncpu: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = [r["n"] for r in rows]
    g = lambda k: [r.get(k, math.nan) for r in rows]  # noqa: E731
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    a = ax[0, 0]
    a.plot(n, g("cpu_pct_mean"), "o-", color="black", label="hub, all cores (%)")
    for p, c in zip(PROCS, ("C0", "C1", "C2")):
        a.plot(n, [v / ncpu for v in g(f"{p}_cpu_pct_mean")], "s--", color=c, ms=4, label=f"{p} (% of hub)")
    a.axhline(th.cpu_pct, color="grey", lw=0.8, ls=":")
    a.set(title="Hub CPU", ylabel="%")
    a.legend(fontsize=8)
    a = ax[0, 1]
    a.plot(n, g("mem_used_mb_mean"), "o-", color="black", label="used (total - available)")
    for p, c in zip(PROCS, ("C0", "C1", "C2")):
        a.plot(n, g(f"{p}_rss_mb_mean"), "s--", color=c, ms=4, label=f"{p} RSS")
    tot = mean(g("mem_total_mb"))
    if not math.isnan(tot):
        a.axhline(tot - th.mem_avail_mb, color="grey", lw=0.8, ls=":")
    a.set(title="Hub memory", ylabel="MB")
    a.legend(fontsize=8)
    a = ax[0, 2]
    a.plot(n, g("pub_per_s"), "k:", label="published (generator)")
    a.plot(n, g("mosq_pub_in_per_s"), "o-", label="Mosquitto PUBLISH in")
    a.plot(n, g("influx_points_per_s_mean"), "s-", label="InfluxDB points written")
    a.plot(n, g("stored_per_s"), "^-", label="loadtest messages stored")
    a.set(title="Message and write rates", ylabel="per s")
    a.legend(fontsize=8)
    a = ax[1, 0]
    a.plot(n, g("influx_write_ms_mean"), "o-")
    a2 = a.twinx()
    a2.plot(n, g("influx_writes_per_s_mean"), "s--", color="C1")
    a2.set_ylabel("Telegraf write requests / s", color="C1")
    a2.set_ylim(bottom=0)
    a.set(title="InfluxDB write latency (mean per request)", ylabel="ms")
    a = ax[1, 1]
    a.errorbar(n, g("e2e_p50_s"), yerr=g("e2e_bound_s"), fmt="o-", capsize=3, label="p50 (± poll bound)")
    a.plot(n, g("e2e_p95_s"), "s--", label="p95")
    a.axhline(th.latency_p95_s, color="grey", lw=0.8, ls=":")
    a.set(title="End-to-end publish-to-store latency", ylabel="s")
    a.legend(fontsize=8)
    a = ax[1, 2]
    a.plot(n, g("loss_pct"), "o-")
    a.axhline(th.loss_pct, color="grey", lw=0.8, ls=":")
    a.set(title="Message loss (stored vs published)", ylabel="%")
    for a in ax.flat:
        a.set_xlabel("simulated nodes N")
        a.grid(alpha=0.3)
    if dry:
        fig.suptitle("DRY RUN - synthetic hub data, not evidence", color="red")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse(run: Path, th: Thresholds | None = None) -> list[dict]:
    th = th or Thresholds()
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    rows = summarise(meta, read_csv(run / "hub.csv"), read_csv(run / "sys.csv"),
                     read_csv(run / "latency.csv"), read_csv(run / "publishes.csv"))
    write_csv(run / "summary.csv", rows)
    sat = saturation_n(rows, th)
    md = markdown(rows, sat, th, meta.get("dry_run", False))
    (run / "summary.md").write_text(md, encoding="utf-8")
    figure(rows, th, run / "loadtest.png", meta.get("dry_run", False), int(meta.get("hub", {}).get("ncpu", 4)))
    print(md)
    print(f"-> {run / 'summary.md'}, {run / 'loadtest.png'}")
    return rows


# --- cleanup ----------------------------------------------------------------------------------------

def cleanup(dry: bool) -> None:
    """Deletes measurement `loadtest` (all time) from raw and agg5s with the hub's admin influx CLI,
    then counts what is left. Run it at least 2 min after the last publish (agg5s reads -2m)."""
    stop = datetime.fromtimestamp(time.time() + 3600, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for bucket in ("raw", "agg5s"):
        cmd = (f"influx delete --bucket {bucket} --start 1970-01-01T00:00:00Z --stop {stop} "
               f"--predicate '{delete_predicate()}'")
        if dry:
            print(f"[dry run] ssh {SSH_HOST} {cmd}")
            continue
        r = subprocess.run(SSH + [SSH_HOST, cmd], capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"cleanup of {bucket} failed: {r.stderr.strip()[-400:]}")
        q = (f'from(bucket: "{bucket}") |> range(start: 0) '
             f'|> filter(fn: (r) => r._measurement == "{MEASUREMENT}") |> group() |> count()')
        r = subprocess.run(SSH + [SSH_HOST, "influx query --raw --file /dev/stdin"], input=q,
                           capture_output=True, text=True, timeout=300)
        left = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith("#") and "_value" not in ln]
        print(f"cleanup {bucket}: measurement {MEASUREMENT} deleted; points left: "
              f"{left[0].split(',')[-1] if left else 0}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evaluation.loadtest", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the load test (never during a rig session)")
    r.add_argument("--n", type=int, nargs="+", default=[1, 10, 50, 100])
    r.add_argument("--warmup", type=int, default=60, help="s per step before measuring")
    r.add_argument("--measure", type=int, default=120, help="s per step measured (>= 75 for the $SYS 1 min rates)")
    r.add_argument("--no-baseline", dest="baseline", action="store_false", help="skip the N = 0 step")
    r.add_argument("--probe-nodes", type=int, default=3)
    r.add_argument("--probe-period", type=float, default=0.5)
    r.add_argument("--hub-period", type=float, default=5.0)
    r.add_argument("--grace", type=float, default=5.0, help="s after a step before counting stored points")
    r.add_argument("--agg-wait", type=int, default=150, help="s before the cleanup (agg5s reads the last 2 min)")
    r.add_argument("--keep", action="store_true", help="do not clean up (run `cleanup` later)")
    r.add_argument("--dry-run", action="store_true", help="no hub: payloads checked, hub data synthetic")
    r.add_argument("--yes", action="store_true", help="skip the rig-idle confirmation")
    a = sub.add_parser("analyse", help="rebuild the table and figure of a run folder")
    a.add_argument("run", type=Path)
    c = sub.add_parser("cleanup", help="delete measurement loadtest from raw and agg5s")
    c.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "analyse":
        analyse(args.run)
    else:
        cleanup(args.dry_run)


if __name__ == "__main__":
    main()
