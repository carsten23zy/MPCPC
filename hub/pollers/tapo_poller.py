"""Tapo P110 poller: reads both plugs at 1 Hz over the LAN and republishes to MQTT.

Runs on the hub as the systemd unit cooling-tapo (hub/systemd/cooling-tapo.service):

    python hub/pollers/tapo_poller.py --config hub/config/tapo.toml            # run
    python hub/pollers/tapo_poller.py --config hub/config/tapo.toml --identify # which plug is which

Environment (from /opt/cooling/.env, never the repo):
    TAPO_USERNAME, TAPO_PASSWORD   Tapo app account (the local KLAP handshake needs it)
    TAPO_MQTT_PASS                 password of MQTT user `tapo` (writes cooling/power/#)
    MQTT_HOST, MQTT_PORT           default 127.0.0.1:1883, the hub's local listener

Publishes, QoS 1, not retained (payloads: see tapo_core.plug_payload):
    cooling/power/levoit       {"ts", "seq", "p_w", "e_today_wh"}
    cooling/power/workstation  {"ts", "seq", "p_plug_w", "p_monitor_w", "p_w", "e_today_wh"}
    cooling/status/tapo        online / offline (retained, last will)

A plug that fails or misses the per-request deadline is skipped for that tick and its session is
rebuilt with backoff, so one dead plug never stalls the other.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tapo_core import PLUG_NAMES, SeqCounter, TapoConfig, load_config, plug_payload, topic  # noqa: E402

log = logging.getLogger("tapo")
STATUS_TOPIC = "cooling/status/tapo"


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if not v:
        sys.exit(f"{name} is not set (expected in /opt/cooling/.env)")
    return v


def api_client():
    from tapo import ApiClient
    return ApiClient(env("TAPO_USERNAME"), env("TAPO_PASSWORD"), timeout_s=3)


class Plug:
    """One P110 with its own session, reconnect backoff and error logging."""

    def __init__(self, name: str, ip: str, client, timeout_s: float):
        self.name, self.ip, self.client, self.timeout_s = name, ip, client, timeout_s
        self.handler = None
        self.retry_at = 0.0
        self.backoff = 1.0
        self.failing = False

    async def read(self) -> tuple[int, int | None] | None:
        """(power mW, today Wh) or None if unavailable this tick."""
        now = time.monotonic()
        if self.handler is None:
            if now < self.retry_at:
                return None
            try:
                self.handler = await asyncio.wait_for(self.client.p110(self.ip), timeout=5)
            except Exception as e:  # noqa: BLE001 - the library raises its own exception types
                return self._fail(f"connect: {e!r}")
        try:
            r = await asyncio.wait_for(self.handler.get_energy_usage(), timeout=self.timeout_s)
        except Exception as e:  # noqa: BLE001
            self.handler = None
            return self._fail(f"read: {e!r}")
        if r.current_power is None:
            return self._fail("no current_power in reply", keep_session=True)
        if self.failing:
            log.info("%s (%s) recovered", self.name, self.ip)
        self.failing, self.backoff = False, 1.0
        return r.current_power, r.today_energy

    def _fail(self, why: str, keep_session: bool = False) -> None:
        if not self.failing:
            log.warning("%s (%s) unavailable: %s", self.name, self.ip, why)
        self.failing = True
        if not keep_session:
            self.retry_at = time.monotonic() + self.backoff
            self.backoff = min(self.backoff * 2, 30.0)
        return None


def mqtt_client():
    import paho.mqtt.client as mqtt

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="tapo", protocol=mqtt.MQTTv5)
    c.username_pw_set("tapo", env("TAPO_MQTT_PASS"))
    c.will_set(STATUS_TOPIC, "offline", qos=1, retain=True)

    def on_connect(client, _userdata, _flags, reason, _props):
        if reason.is_failure:
            log.error("MQTT connect refused: %s", reason)
            return
        log.info("MQTT connected")
        client.publish(STATUS_TOPIC, "online", qos=1, retain=True)

    def on_disconnect(_client, _userdata, _flags, reason, _props):
        log.warning("MQTT disconnected: %s", reason)

    c.on_connect, c.on_disconnect = on_connect, on_disconnect
    c.reconnect_delay_set(1, 30)
    c.connect_async(os.environ.get("MQTT_HOST", "127.0.0.1"), int(os.environ.get("MQTT_PORT", "1883")))
    c.loop_start()
    return c


async def run(cfg: TapoConfig) -> None:
    if cfg.monitor_w == 0:
        log.warning("monitor.w is 0: the workstation p_w still includes the monitor. "
                    "Run tapo_calibrate.py and set it in the config.")
    client = api_client()
    plugs = [Plug(n, cfg.plugs[n], client, cfg.timeout_s) for n in PLUG_NAMES]
    mq = mqtt_client()
    seq = SeqCounter()
    log.info("polling %s every %.1f s; monitor %.2f W",
             ", ".join(f"{p.name}={p.ip}" for p in plugs), cfg.period_s, cfg.monitor_w)
    try:
        while True:
            # Tick on wall-clock multiples of the period so samples line up with the 1 Hz array.
            await asyncio.sleep(cfg.period_s - (time.time() % cfg.period_s))
            ts = time.time()
            results = await asyncio.gather(*(p.read() for p in plugs))
            for p, res in zip(plugs, results):
                if res is None:
                    continue
                msg = plug_payload(p.name, ts, seq(p.name), res[0], res[1], cfg.monitor_w)
                mq.publish(topic(p.name), json.dumps(msg, separators=(",", ":")), qos=1)
    finally:
        mq.publish(STATUS_TOPIC, "offline", qos=1, retain=True).wait_for_publish(2)
        mq.loop_stop()
        mq.disconnect()


async def identify(cfg: TapoConfig) -> None:
    """Print what each configured IP is, so the name -> IP mapping can be checked."""
    client = api_client()
    for name, ip in cfg.plugs.items():
        try:
            h = await client.p110(ip)
            info = await h.get_device_info()
            e = await h.get_energy_usage()
            print(f"{name:12} {ip:15} nickname={info.nickname!r} model={info.model} "
                  f"mac={info.mac} on={info.device_on} power={e.current_power / 1000:.2f} W")
        except Exception as ex:  # noqa: BLE001
            print(f"{name:12} {ip:15} FAILED: {ex!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="hub/config/tapo.toml")
    ap.add_argument("--identify", action="store_true", help="print each plug's identity and power, then exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    try:
        asyncio.run(identify(cfg) if args.identify else run(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
