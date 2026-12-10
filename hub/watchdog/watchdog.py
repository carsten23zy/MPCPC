"""Hub watchdog: sends a phone notification (ntfy) when a data source stops publishing.

Runs on the hub as the systemd unit cooling-watchdog (hub/systemd/cooling-watchdog.service):

    python hub/watchdog/watchdog.py --config hub/config/watchdog.toml
    python hub/watchdog/watchdog.py --config hub/config/watchdog.toml --test   # send one test alert

Subscribes to every watched topic as MQTT user `watchdog` (read-only on cooling/#) and alerts
once when a source has been silent for its limit (default 2 min), and once when it is back. It
also checks that the nightly InfluxDB backup finished within the last 26 h.

Environment (from /opt/cooling/.env, never the repo):
    WATCHDOG_MQTT_PASS   password of MQTT user `watchdog`
    NTFY_URL             e.g. https://ntfy.sh/<long random topic>; unset = log only
    MQTT_HOST, MQTT_PORT default 127.0.0.1:1883, the hub's local listener
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watchdog_core import Tracker, WatchdogConfig, load_config  # noqa: E402

log = logging.getLogger("watchdog")
BACKUP = "nightly backup"


class Notifier:
    """POSTs to ntfy; a failed send is kept and retried on the next check (max 50 queued)."""

    def __init__(self, url: str | None):
        self.url = url
        self.pending: list[tuple[str, str, str]] = []

    def send(self, title: str, body: str, priority: str = "default") -> None:
        (log.info if priority == "low" else log.warning)("%s: %s", title, body.replace("\n", "; "))
        if self.url:
            self.pending = (self.pending + [(title, body, priority)])[-50:]
            self.flush()

    def flush(self) -> None:
        while self.pending:
            title, body, priority = self.pending[0]
            req = urllib.request.Request(self.url, data=body.encode(), method="POST", headers={
                "Title": title, "Priority": priority, "Tags": "warning" if priority == "high" else "white_check_mark"})
            try:
                urllib.request.urlopen(req, timeout=10).close()
            except OSError as e:
                log.error("ntfy send failed (will retry): %r", e)
                return
            self.pending.pop(0)


def mqtt_client(cfg: WatchdogConfig, tracker: Tracker, names: dict[str, str]):
    import paho.mqtt.client as mqtt

    pw = os.environ.get("WATCHDOG_MQTT_PASS")
    if not pw:
        sys.exit("WATCHDOG_MQTT_PASS is not set (expected in /opt/cooling/.env)")
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="watchdog", protocol=mqtt.MQTTv5)
    c.username_pw_set("watchdog", pw)

    def on_connect(client, _userdata, _flags, reason, _props):
        if reason.is_failure:
            log.error("MQTT connect refused: %s", reason)
            return
        log.info("MQTT connected; watching %d topics", len(names))
        client.subscribe([(t, 0) for t in names])

    def on_disconnect(_client, _userdata, _flags, reason, _props):
        log.warning("MQTT disconnected: %s", reason)

    def on_message(_client, _userdata, msg):
        # Arrival time, not the payload's ts: the question is whether data is still flowing.
        tracker.seen(names[msg.topic], time.time())

    c.on_connect, c.on_disconnect, c.on_message = on_connect, on_disconnect, on_message
    c.reconnect_delay_set(1, 30)
    c.connect_async(os.environ.get("MQTT_HOST", "127.0.0.1"), int(os.environ.get("MQTT_PORT", "1883")))
    return c


def backup_finished(path: str) -> float | None:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def run(cfg: WatchdogConfig, notifier: Notifier) -> None:
    tracker = Tracker(start=time.time())
    names = {s.topic: s.name for s in cfg.sources}
    for s in cfg.sources:
        tracker.watch(s.name, s.silence_s)
    if cfg.backup_file:
        tracker.watch(BACKUP, cfg.backup_max_age_h * 3600)
    mq = mqtt_client(cfg, tracker, names)
    mq.loop_start()
    notifier.send("Cooling watchdog started", "Watching: " + ", ".join(
        [s.name for s in cfg.sources] + ([BACKUP] if cfg.backup_file else [])), "low")
    try:
        while True:
            time.sleep(cfg.check_every_s)
            if cfg.backup_file and (t := backup_finished(cfg.backup_file)) is not None:
                tracker.seen(BACKUP, t)
            events = tracker.check(time.time())
            # One notification per kind per check, so a broker outage is one alert, not one per source.
            for kind, priority in (("silent", "high"), ("back", "default")):
                evs = [e for e in events if e.kind == kind]
                if evs:
                    title = evs[0].text() if len(evs) == 1 else f"{len(evs)} sources {kind}"
                    body = "\n".join(e.text() for e in evs)
                    if tracker.silent():
                        body += "\nNow silent: " + ", ".join(tracker.silent())
                    notifier.send(f"Cooling: {title}", body, priority)
            notifier.flush()
    finally:
        mq.loop_stop()
        mq.disconnect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="hub/config/watchdog.toml")
    ap.add_argument("--test", action="store_true", help="send one test notification and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    url = os.environ.get("NTFY_URL")
    if not url:
        log.warning("NTFY_URL is not set: alerts are only logged")
    notifier = Notifier(url)
    if args.test:
        notifier.send("Cooling watchdog test", "If you can read this on your phone, alerts work.", "high")
        sys.exit(1 if notifier.pending else 0)
    try:
        run(cfg, notifier)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
