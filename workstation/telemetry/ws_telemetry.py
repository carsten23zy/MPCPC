"""Workstation telemetry: tails HWiNFO's CSV log and reads NVML, publishing both to the hub at 1 Hz.

Runs on the workstation as the scheduled task "Cooling telemetry" (see workstation/telemetry/README.md):

    python workstation/telemetry/ws_telemetry.py                 # run (config: workstation/config/telemetry.toml)
    python workstation/telemetry/ws_telemetry.py --check         # show column mapping + latest row, no MQTT
    python workstation/telemetry/ws_telemetry.py --dry-run       # print payloads instead of publishing

Environment (or C:\\cooling\\telemetry\\.env, never the repo):
    WS_MQTT_PASS     password of MQTT user `workstation` (writes cooling/ws/#)

Publishes, QoS 1, not retained (payloads: see hwinfo_core.hwinfo_payload / nvml_payload):
    cooling/ws/hwinfo           {"ts", "seq", <fields from [hwinfo.fields]>}  one per HWiNFO CSV row
    cooling/ws/nvml             {"ts", "seq", "p_gpu_w", "e_gpu_j", "t_gpu", ..., "thr_mask", "thr_*"}
    cooling/status/workstation  online / offline (retained, last will)

`ts` of an HWiNFO message is the row's own timestamp from the CSV (local time -> Unix), so the
reading is stamped when HWiNFO polled the sensors, not when the line was read.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hwinfo_core import (  # noqa: E402
    ColumnMap, HwinfoConfig, LineBuffer, MqttConfig, NvmlConfig, Row, SeqCounter, TelemetryConfig,
    hwinfo_payload, load_config, nvml_payload, parse_row, split_line,
)

log = logging.getLogger("ws-telemetry")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "workstation" / "config" / "telemetry.toml"
DEFAULT_ENV = Path(r"C:\cooling\telemetry\.env")
TOPIC_HWINFO = "cooling/ws/hwinfo"
TOPIC_NVML = "cooling/ws/nvml"


# --- HWiNFO CSV follower ------------------------------------------------------------------------

class CsvFollower:
    """Follows the newest HWiNFO CSV in log_dir and yields parsed rows as they are appended.

    On start it skips what is already in the newest file (the CSV itself is the archive); a file
    that appears later (HWiNFO restarted or rotated) is read from its first row.
    """

    RESCAN_S = 5.0

    def __init__(self, cfg: HwinfoConfig):
        self.cfg = cfg
        self.path: Path | None = None
        self.pos = 0
        self.cmap: ColumnMap | None = None
        self.buf = LineBuffer()
        self.next_scan = 0.0
        self.last_row = time.monotonic()
        self.stale = False
        self.started = False

    def newest(self) -> Path | None:
        try:
            files = [p for p in Path(self.cfg.log_dir).glob(self.cfg.pattern) if p.is_file()]
        except OSError:
            return None
        # By creation time: the old file can still be written (HWiNFO's footer) after the new one starts.
        def created(p: Path) -> float:
            st = p.stat()
            return getattr(st, "st_birthtime", st.st_ctime)
        return max(files, key=created, default=None)

    def _switch(self, path: Path, skip_existing: bool) -> None:
        self.path, self.cmap, self.pos = path, None, 0
        self.buf.reset()
        self._skip_existing = skip_existing
        log.info("following %s%s", path, " (from its end)" if skip_existing else "")

    def _read_header(self) -> bool:
        """Parse the first line once it is complete. False while HWiNFO has not written it yet."""
        assert self.path is not None
        with open(self.path, "rb") as f:
            first = f.readline()
            if not first.endswith(b"\n"):
                return False
            header = split_line(first.decode("cp1252", errors="replace").rstrip("\r\n"))
            if self._skip_existing:
                size = f.seek(0, os.SEEK_END)
                # Start after the last complete line, so a half-written row is not split.
                f.seek(max(len(first), size - 65536))
                tail = f.read()
                cut = tail.rfind(b"\n")
                self.pos = max(len(first), size - len(tail) + cut + 1)
            else:
                self.pos = len(first)
        self.cmap = ColumnMap.build(header, self.cfg.fields)
        log.info("%d of %d fields mapped (%d columns)", len(self.cmap.index), len(self.cfg.fields),
                 len(header))
        for fname, col in self.cmap.missing.items():
            log.warning("field %s: column %r is not in this log", fname, col)
        return True

    def poll(self) -> list[Row]:
        now = time.monotonic()
        rows: list[Row] = []
        if now >= self.next_scan:
            self.next_scan = now + self.RESCAN_S
            newest = self.newest()
            if newest is not None and newest != self.path:
                # Finish the old file first. A new file after the first one is read from its
                # start; the one found at startup from its end.
                rows += self._drain()
                self._switch(newest, skip_existing=not self.started)
            self.started = True
        rows += self._drain()
        if rows:
            self.last_row = now
            if self.stale:
                log.info("HWiNFO rows are arriving again")
                self.stale = False
        elif not self.stale and now - self.last_row > self.cfg.stale_s:
            log.warning("no new HWiNFO row for %.0f s (is HWiNFO logging? file %s)",
                        now - self.last_row, self.path)
            self.stale = True
        return rows

    def _drain(self) -> list[Row]:
        if self.path is None:
            return []
        try:
            if self.cmap is None and not self._read_header():
                return []
            with open(self.path, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if size < self.pos:          # truncated or replaced in place
                    log.warning("%s shrank; reading it again from the header", self.path)
                    self._switch(self.path, skip_existing=False)
                    return []
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError as e:
            log.warning("cannot read %s: %r", self.path, e)
            self.path = None
            return []
        self.pos += len(data)
        assert self.cmap is not None
        rows = []
        for line in self.buf.feed(data):
            row = parse_row(line, self.cmap, self.cfg)
            if row is not None:
                rows.append(row)
        return rows


# --- NVML ---------------------------------------------------------------------------------------

class Nvml:
    """Reads one GPU through NVML (package nvidia-ml-py). Unsupported readings come back as None."""

    def __init__(self, cfg: NvmlConfig):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(cfg.gpu_index)
        name = pynvml.nvmlDeviceGetName(self.h)
        log.info("NVML: GPU %d is %s, driver %s", cfg.gpu_index,
                 name.decode() if isinstance(name, bytes) else name,
                 self._s(pynvml.nvmlSystemGetDriverVersion()))
        self.reasons_fn = (getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                           or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons)

    @staticmethod
    def _s(v) -> str:
        return v.decode() if isinstance(v, bytes) else str(v)

    def _get(self, fn, *args):
        try:
            return fn(self.h, *args)
        except self.nv.NVMLError:
            return None

    def sample(self) -> dict:
        nv = self.nv
        power = self._get(nv.nvmlDeviceGetPowerUsage)                  # mW
        energy = self._get(nv.nvmlDeviceGetTotalEnergyConsumption)    # mJ since driver load
        limit = self._get(nv.nvmlDeviceGetEnforcedPowerLimit)         # mW
        util = self._get(nv.nvmlDeviceGetUtilizationRates)
        return {
            "p_gpu_w": power / 1000 if power is not None else None,
            "e_gpu_j": energy / 1000 if energy is not None else None,
            "p_gpu_limit_w": limit / 1000 if limit is not None else None,
            "t_gpu": self._get(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
            "clk_gpu_mhz": self._get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_GRAPHICS),
            "clk_sm_mhz": self._get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
            "clk_mem_mhz": self._get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM),
            "util_gpu": util.gpu if util is not None else None,
            "util_gpu_mem": util.memory if util is not None else None,
            "duty_gpu_fan": self._get(nv.nvmlDeviceGetFanSpeed),
            "pstate": self._get(nv.nvmlDeviceGetPerformanceState),
            "reasons": self._get(self.reasons_fn),
        }

    def close(self) -> None:
        try:
            self.nv.nvmlShutdown()
        except self.nv.NVMLError:
            pass


def nvml_loop(cfg: NvmlConfig, publish, seq: SeqCounter, stop: threading.Event) -> None:
    try:
        gpu = Nvml(cfg)
    except Exception as e:  # noqa: BLE001 - pynvml missing, no driver, wrong index
        log.error("NVML unavailable, cooling/ws/nvml disabled: %r", e)
        return
    try:
        while not stop.wait(cfg.period_s - (time.time() % cfg.period_s)):
            ts = time.time()
            try:
                msg = nvml_payload(ts, seq("nvml"), gpu.sample())
            except Exception as e:  # noqa: BLE001
                log.warning("NVML read failed: %r", e)
                continue
            publish(TOPIC_NVML, msg)
    finally:
        gpu.close()


# --- MQTT ---------------------------------------------------------------------------------------

def read_env_file(path: Path) -> None:
    """KEY=VALUE lines into os.environ (existing variables win)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def mqtt_client(cfg: MqttConfig, status: bool = True):
    """Connected-async paho client. status=False skips the retained online/offline status and last
    will (the ACL gives each broker user one status topic, which only one client may own)."""
    import paho.mqtt.client as mqtt

    password = os.environ.get("WS_MQTT_PASS")
    if not password:
        sys.exit(f"WS_MQTT_PASS is not set (expected in {DEFAULT_ENV}; run New-TelemetryConfig.ps1)")
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cfg.client_id, protocol=mqtt.MQTTv5)
    c.username_pw_set(cfg.username, password)
    c.tls_set(ca_certs=cfg.ca_path)
    if status:
        c.will_set(cfg.status_topic, "offline", qos=1, retain=True)
    c.max_queued_messages_set(1200)  # ~10 min of both topics while the hub is unreachable

    def on_connect(client, _userdata, _flags, reason, _props):
        if reason.is_failure:
            log.error("MQTT connect refused: %s", reason)
            return
        log.info("MQTT connected to %s:%d as %s", cfg.host, cfg.port, cfg.username)
        if status:
            client.publish(cfg.status_topic, "online", qos=1, retain=True)

    def on_disconnect(_client, _userdata, _flags, reason, _props):
        log.warning("MQTT disconnected: %s", reason)

    c.on_connect, c.on_disconnect = on_connect, on_disconnect
    c.reconnect_delay_set(1, 30)
    c.connect_async(cfg.host, cfg.port)
    c.loop_start()
    return c


# --- main ---------------------------------------------------------------------------------------

def run(cfg: TelemetryConfig, dry_run: bool) -> None:
    seq = SeqCounter()
    mq = None if dry_run else mqtt_client(cfg.mqtt)
    lock = threading.Lock()

    def publish(topic: str, msg: dict) -> None:
        payload = json.dumps(msg, separators=(",", ":"))
        if mq is None:
            with lock:
                print(topic, payload, flush=True)
            return
        info = mq.publish(topic, payload, qos=1)
        if info.rc not in (0,):
            log.debug("publish to %s not queued: rc=%s", topic, info.rc)

    stop = threading.Event()
    if cfg.nvml.enabled:
        threading.Thread(target=nvml_loop, args=(cfg.nvml, publish, seq, stop),
                         name="nvml", daemon=True).start()
    follower = CsvFollower(cfg.hwinfo)
    log.info("watching %s for %s", cfg.hwinfo.log_dir, cfg.hwinfo.pattern)
    try:
        while True:
            for row in follower.poll():
                publish(TOPIC_HWINFO, hwinfo_payload(row, seq("hwinfo")))
            time.sleep(0.2)
    finally:
        stop.set()
        if mq is not None:
            mq.publish(cfg.mqtt.status_topic, "offline", qos=1, retain=True).wait_for_publish(2)
            mq.loop_stop()
            mq.disconnect()


def check(cfg: TelemetryConfig) -> int:
    """Show how the config maps onto the newest CSV and what the last row would publish."""
    follower = CsvFollower(cfg.hwinfo)
    path = follower.newest()
    if path is None:
        print(f"no {cfg.hwinfo.pattern} in {cfg.hwinfo.log_dir}: is HWiNFO logging there?")
        return 1
    age = time.time() - path.stat().st_mtime
    print(f"newest log: {path} ({path.stat().st_size / 1e6:.1f} MB, written {age:.0f} s ago)")
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    header = split_line(lines[0].decode("cp1252", errors="replace").rstrip("\r"))
    cmap = ColumnMap.build(header, cfg.hwinfo.fields)
    print(f"{len(header)} columns; {len(cmap.index)} of {len(cfg.hwinfo.fields)} fields mapped")
    for fname, col in cmap.missing.items():
        print(f"  MISSING {fname}: {col!r}")
    rows = [r for ln in lines[1:] if (r := parse_row(ln.decode("cp1252", errors="replace").rstrip("\r"),
                                                    cmap, cfg.hwinfo)) is not None]
    if not rows:
        print("no data rows yet")
        return 1
    last = rows[-1]
    print(f"{len(rows)} rows; last at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last.ts))} "
          f"({time.time() - last.ts:.1f} s ago)")
    print(json.dumps(hwinfo_payload(last, len(rows)), indent=1))
    return 0 if not cmap.missing else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--env-file", default=str(DEFAULT_ENV))
    ap.add_argument("--log-file", help="also log to this file (rotated, 5 x 2 MB)")
    ap.add_argument("--check", action="store_true", help="show the column mapping and latest row, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print payloads instead of publishing")
    args = ap.parse_args()

    # pythonw (the scheduled task) has no stderr; log to the file only then.
    handlers: list[logging.Handler] = [logging.StreamHandler()] if sys.stderr else []
    if args.log_file:
        handlers.append(logging.handlers.RotatingFileHandler(args.log_file, maxBytes=2_000_000,
                                                             backupCount=5, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.check:
        sys.exit(check(cfg))
    read_env_file(Path(args.env_file))
    try:
        run(cfg, args.dry_run)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
