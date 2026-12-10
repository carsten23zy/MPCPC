"""MQTT for the controller and the job hook: TLS, MQTT 5, an expiry on actuator commands (a queued
command must never fire late), and commands held back while disconnected.

A dry run publishes nothing (send() prints instead). If it subscribes to anything it still connects,
as client id `<client_id>-dry` so it never displaces a live client, to listen to the live messages."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from pathlib import Path

log = logging.getLogger("controller.mqtt")


def read_env_file(path: str | Path) -> None:
    """KEY=VALUE lines into os.environ (existing variables win)."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


class Link:
    def __init__(self, mq: dict, username: str | None = None, password_env: str | None = None,
                 client_id: str | None = None, on_message=None, subscribe=(), expiry_s: int = 15,
                 dry_run: bool = False):
        self.dry_run = dry_run
        self.expiry = expiry_s
        self.lock = threading.Lock()
        self.pending: list = []
        self.c = None
        if dry_run and not subscribe:
            return
        import paho.mqtt.client as mqtt
        read_env_file(mq.get("env_file", ""))
        env = password_env or mq.get("password_env", "CTRL_MQTT_PASS")
        password = os.environ.get(env)
        if not password:
            sys.exit(f"{env} is not set (expected in {mq.get('env_file')})")
        cid = (client_id or mq["client_id"]) + ("-dry" if dry_run else "")
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, protocol=mqtt.MQTTv5)
        c.username_pw_set(username or mq["username"], password)
        c.tls_set(ca_certs=mq["ca_path"])
        topics = list(subscribe)

        def on_connect(client, _u, _f, reason, _p):
            if reason.is_failure:
                log.error("MQTT connect refused: %s", reason)
                return
            log.info("MQTT connected to %s:%s", mq["host"], mq["port"])
            for t in topics:
                client.subscribe(t, qos=1)

        def on_msg(_client, _u, m):
            if on_message is None:
                return
            try:
                payload = json.loads(m.payload)
            except (ValueError, UnicodeDecodeError):
                return
            if isinstance(payload, dict):
                on_message(m.topic, payload)

        c.on_connect, c.on_message = on_connect, on_msg
        c.on_disconnect = lambda *_a: log.warning("MQTT disconnected")
        c.reconnect_delay_set(1, 30)
        c.connect_async(mq["host"], int(mq["port"]))
        c.loop_start()
        self.c = c

    def connected(self) -> bool:
        return self.c.is_connected() if self.c is not None else self.dry_run

    def send(self, topic: str, msg: dict, command: bool = False, retain: bool = False) -> bool:
        payload = json.dumps(msg, separators=(",", ":"))
        if self.dry_run:
            print(topic, payload, flush=True)
            return True
        if command and not self.c.is_connected():
            return False
        props = None
        if command:
            from paho.mqtt.packettypes import PacketTypes
            from paho.mqtt.properties import Properties
            props = Properties(PacketTypes.PUBLISH)
            props.MessageExpiryInterval = self.expiry
        info = self.c.publish(topic, payload, qos=1, retain=retain, properties=props)
        with self.lock:
            self.pending.append(info)
            del self.pending[:-8]
        return True

    def close(self, timeout_s: float = 3.0) -> None:
        if self.c is None:
            return
        for info in list(self.pending):
            try:
                info.wait_for_publish(timeout_s)
            except (RuntimeError, ValueError):
                pass
        self.c.loop_stop()
        self.c.disconnect()
