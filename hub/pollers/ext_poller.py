"""External-API poller: outdoor weather and GB grid carbon intensity, republished to MQTT.

Runs on the hub as the systemd unit cooling-ext (hub/systemd/cooling-ext.service):

    python hub/pollers/ext_poller.py --config hub/config/ext.toml           # run
    python hub/pollers/ext_poller.py --config hub/config/ext.toml --once    # fetch, print, exit

Environment (from /opt/cooling/.env, never the repo):
    APIS_MQTT_PASS       password of MQTT user `apis` (writes cooling/ext/#)
    MQTT_HOST, MQTT_PORT default 127.0.0.1:1883, the hub's local listener

Publishes, QoS 1, not retained, every period_s (default 5 min; payloads: see ext_core):
    cooling/ext/weather  {"ts", "seq", "t_out_c", "rh_out_pct", "dew_point_c", "p_msl_hpa",
                          "cloud_pct", "wind_kmh", "solar_w_m2", "is_day"}
    cooling/ext/carbon   {"ts", "seq", "ci_forecast", "ci_actual", "ci_index",
                          "ci_region_forecast", "ci_region_index", "gen_<fuel>_pct"}  one per slot
    cooling/status/apis  online / offline (retained, last will)

Not needed for the model (ambient comes from the room sensor): weather is context for the
report, carbon is the energy weight c_k of the carbon-aware controller variant.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ext_core import (CARBON_TOPIC, WEATHER_TOPIC, ExtConfig, SeqCounter,  # noqa: E402
                      carbon_payloads, carbon_urls, load_config, weather_payload, weather_url)

log = logging.getLogger("ext")
STATUS_TOPIC = "cooling/status/apis"
USER_AGENT = "cooling-hub/1.0"


def get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch(cfg: ExtConfig) -> list[tuple[str, dict]]:
    """One round of both sources -> [(topic, payload without seq)]. Logs and skips a failing source."""
    out: list[tuple[str, dict]] = []
    if cfg.weather:
        try:
            out.append((WEATHER_TOPIC, weather_payload(get_json(weather_url(cfg), cfg.timeout_s))))
            Failures.ok("weather")
        except Exception as e:  # noqa: BLE001 - network, HTTP, JSON and shape errors alike
            Failures.fail("weather", e)
    if cfg.carbon:
        try:
            national_url, regional_url = carbon_urls(cfg, datetime.now(timezone.utc))
            national = get_json(national_url, cfg.timeout_s)
            regional = None
            if regional_url:
                try:
                    regional = get_json(regional_url, cfg.timeout_s)
                except Exception as e:  # noqa: BLE001 - national data is still worth publishing
                    log.warning("carbon regional fetch failed: %r", e)
            out += [(CARBON_TOPIC, m) for m in carbon_payloads(national, regional)]
            Failures.ok("carbon")
        except Exception as e:  # noqa: BLE001
            Failures.fail("carbon", e)
    return out


class Failures:
    """Log the first failure of a streak and the recovery, not every poll."""
    failing: set[str] = set()

    @classmethod
    def fail(cls, name: str, e: Exception) -> None:
        if name not in cls.failing:
            log.warning("%s unavailable: %r", name, e)
        cls.failing.add(name)

    @classmethod
    def ok(cls, name: str) -> None:
        if name in cls.failing:
            log.info("%s recovered", name)
        cls.failing.discard(name)


def mqtt_client():
    import paho.mqtt.client as mqtt

    pw = os.environ.get("APIS_MQTT_PASS")
    if not pw:
        sys.exit("APIS_MQTT_PASS is not set (expected in /opt/cooling/.env)")
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="apis", protocol=mqtt.MQTTv5)
    c.username_pw_set("apis", pw)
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


def run(cfg: ExtConfig) -> None:
    mq = mqtt_client()
    seq = SeqCounter()
    log.info("polling every %.0f s: weather=%s (%.2f, %.2f), carbon=%s (region %d)",
             cfg.period_s, cfg.weather, cfg.latitude, cfg.longitude, cfg.carbon, cfg.region_id)
    try:
        while True:
            for topic, msg in fetch(cfg):
                msg = {"ts": msg["ts"], "seq": seq(topic), **{k: v for k, v in msg.items() if k != "ts"}}
                mq.publish(topic, json.dumps(msg, separators=(",", ":")), qos=1)
            time.sleep(cfg.period_s - (time.time() % cfg.period_s))
    finally:
        mq.publish(STATUS_TOPIC, "offline", qos=1, retain=True).wait_for_publish(2)
        mq.loop_stop()
        mq.disconnect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="hub/config/ext.toml")
    ap.add_argument("--once", action="store_true", help="fetch once, print the payloads, don't publish")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.once:
        rows = fetch(cfg)
        for topic, msg in rows:
            print(topic, json.dumps(msg))
        sys.exit(0 if rows else 1)
    try:
        run(cfg)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
