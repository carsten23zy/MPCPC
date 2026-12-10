"""Hub API: FastAPI service publishing the stored data and taking job announcements; it also serves
the control panel (control-panel/index.html), so nothing else runs for it.

Runs on the hub as the systemd unit cooling-api (hub/systemd/cooling-api.service):

    python hub/api/app.py                       # InfluxDB + MQTT from the environment, port 8000
    python hub/api/app.py --fake --port 8000    # synthetic data, announcements logged (no hub needed)

Environment (from /opt/cooling/.env, never the repo; see api_core.config_from_env):
    API_INFLUX_TOKEN   InfluxDB token with read access only (the `readonly` token)
    INFLUX_URL         default http://127.0.0.1:8086; INFLUX_ORG cooling; INFLUX_BUCKET raw
    API_MQTT_USER      broker user allowed to write cooling/jobs/announce (default `api`)
    API_MQTT_PASS      its password
    MQTT_HOST, MQTT_PORT default 127.0.0.1:1883, the hub's local listener; API_MQTT_CA = CA file for TLS
    API_WRITE_KEY      optional: POST /api/jobs then needs "Authorization: Bearer <key>"

Endpoints (JSON; interactive docs at /docs):
    GET  /                    control panel
    GET  /api/sources         known sources (topic without cooling/)
    GET  /api/latest          latest value of every field: ?source=ws/hwinfo&field=ws/nvml/t_gpu&lookback=15m
    GET  /api/window          resampled: ?field=ws/hwinfo/t_cpu_pkg&start=-1h&stop=now&every=10s&fn=mean
    GET  /api/controller      controller mode and its latest step (action, forecast, estimates)
    GET  /api/jobs            announced jobs, newest first: ?lookback=24h&limit=20
    POST /api/jobs            announce a job: {"class": "train", "lead_s": 120, "duration_s": 600}
    GET  /api/panel           the control panel's tiles in one call
    GET  /api/health          InfluxDB reachable?
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, Header, HTTPException, Query as Q
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_core as core  # noqa: E402

log = logging.getLogger("api")
PANEL_DIR = Path(__file__).resolve().parents[2] / "control-panel"
MAX_RECORDS = 200_000   # hard stop on one query's result, whatever the limits let through


class Store(Protocol):
    def query(self, q: core.Query) -> list[core.Rec]: ...
    def ping(self) -> bool: ...


class Publisher(Protocol):
    def publish(self, topic: str, payload: dict) -> None: ...


class InfluxStore:
    """influxdb-client, streaming records so a large result is never held as tables."""

    def __init__(self, cfg: core.ApiConfig):
        self.cfg = cfg
        self._client = None

    def _api(self):
        if self._client is None:
            from influxdb_client import InfluxDBClient
            if not self.cfg.influx_token:
                raise RuntimeError("API_INFLUX_TOKEN is not set")
            self._client = InfluxDBClient(url=self.cfg.influx_url, token=self.cfg.influx_token,
                                          org=self.cfg.influx_org, timeout=int(self.cfg.influx_timeout_s * 1000))
        return self._client

    def query(self, q: core.Query) -> list[core.Rec]:
        flux = core.build_flux(q, self.cfg.influx_bucket)
        out: list[core.Rec] = []
        for r in self._api().query_api().query_stream(flux, org=self.cfg.influx_org):
            v = r.values
            out.append(core.Rec(v["_measurement"], v.get("device", ""), v["_field"], v["_time"].timestamp(),
                                v["_value"]))
            if len(out) >= MAX_RECORDS:
                log.warning("query result cut at %d records", MAX_RECORDS)
                break
        return out

    def ping(self) -> bool:
        return bool(self._api().ping())


class MqttPublisher:
    """One short connection per announcement: they are rare, and nothing stays open between them."""

    def __init__(self, cfg: core.ApiConfig):
        self.cfg = cfg

    def publish(self, topic: str, payload: dict) -> None:
        import paho.mqtt.client as mqtt
        if not self.cfg.mqtt_pass:
            raise RuntimeError("API_MQTT_PASS is not set")
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"api-{int(time.time() * 1000) % 10**9}",
                        protocol=mqtt.MQTTv5)
        c.username_pw_set(self.cfg.mqtt_user, self.cfg.mqtt_pass)
        if self.cfg.mqtt_ca:
            c.tls_set(ca_certs=self.cfg.mqtt_ca)
        c.connect(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=10)
        c.loop_start()
        try:
            info = c.publish(topic, json.dumps(payload), qos=1)
            info.wait_for_publish(timeout=5)
            if not info.is_published():
                raise RuntimeError(f"broker did not acknowledge (rc {info.rc}); check the user's ACL")
        finally:
            c.disconnect()
            c.loop_stop()


class JobBody(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    job_class: str = Field(alias="class", description="job class: train, furmark, cinebench, llm, ...")
    lead_s: float = Field(120.0, description="seconds from now until the job starts (pre-cooling time)")
    duration_s: float = Field(600.0, description="expected run time, seconds")


def create_app(cfg: core.ApiConfig, store: Store, publisher: Publisher, panel_dir: Path = PANEL_DIR,
               clock=time.time) -> FastAPI:
    app = FastAPI(title="Workload-aware cooling hub API", version="1.0",
                  description="Latest readings, resampled windows, controller state and the job hook.")

    def run(q: core.Query) -> list[core.Rec]:
        try:
            return store.query(q)
        except Exception as e:  # noqa: BLE001 - connection, auth and query errors alike
            log.warning("query failed: %r", e)
            raise HTTPException(503, f"InfluxDB query failed: {e}") from None

    def bad(e: ValueError) -> HTTPException:
        return HTTPException(422, str(e))

    @app.get("/", include_in_schema=False)
    def panel():
        index = panel_dir / "index.html"
        if not index.is_file():
            raise HTTPException(404, f"control panel not found at {index}")
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    @app.get("/api")
    def index():
        return {"endpoints": ["/api/sources", "/api/latest", "/api/window", "/api/controller", "/api/jobs",
                              "/api/panel", "/api/health", "/docs"]}

    @app.get("/api/health")
    def health():
        try:
            ok = store.ping()
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"influx": False, "error": str(e)}, status_code=503)
        return {"influx": ok, "bucket": cfg.influx_bucket, "write_key": bool(cfg.write_key)}

    @app.get("/api/sources")
    def sources():
        return core.SOURCES

    @app.get("/api/latest")
    def latest(source: list[str] | None = Q(None, description="measurement/device, repeat or comma-separate"),
               field: list[str] | None = Q(None, description="measurement/device/field"),
               lookback: str = Q("15m", description="how far back to look for the last value")):
        now = clock()
        try:
            q = core.latest_query(core.split_list(source), core.split_list(field), lookback, now)
        except ValueError as e:
            raise bad(e) from None
        return core.shape_latest(run(q), now)

    @app.get("/api/window")
    def window(field: list[str] = Q(..., description="measurement/device/field, repeat or comma-separate"),
               start: str = Q("-1h", description="now, -1h, unix seconds or ISO 8601"),
               stop: str = Q("now"), every: str = Q("10s"), fn: str = Q("mean", description="mean|min|max|last")):
        now = clock()
        try:
            q = core.window_query(core.split_list(field), start, stop, every, fn, now)
        except ValueError as e:
            raise bad(e) from None
        return core.shape_window(q, run(q))

    @app.get("/api/controller")
    def controller(lookback: str = Q("1h")):
        now = clock()
        try:
            q = core.latest_query(["/".join(core.CONTROLLER)], [], lookback, now)
        except ValueError as e:
            raise bad(e) from None
        return core.shape_controller(core.shape_latest(run(q), now), now)

    @app.get("/api/jobs")
    def jobs(lookback: str = Q("24h"), limit: int = Q(20, ge=1, le=200)):
        now = clock()
        try:
            span = core.parse_duration(lookback)
            if span > core.MAX_LOOKBACK_S:
                raise ValueError("lookback is at most 7 d")
        except ValueError as e:
            raise bad(e) from None
        q = core.Query("raw", now - span, now + 60, (("jobs", "announce"),))
        return core.shape_jobs(run(q), now, limit)

    @app.post("/api/jobs", status_code=201)
    def announce(body: JobBody, authorization: str | None = Header(None)):
        if not core.bearer_ok(authorization, cfg.write_key):
            raise HTTPException(401, "needs Authorization: Bearer <API_WRITE_KEY>")
        try:
            payload = core.announcement(core.JobRequest(body.job_class, body.lead_s, body.duration_s), clock())
        except ValueError as e:
            raise bad(e) from None
        try:
            publisher.publish(core.ANNOUNCE_TOPIC, payload)
        except Exception as e:  # noqa: BLE001
            log.warning("announce failed: %r", e)
            raise HTTPException(503, f"MQTT publish failed: {e}") from None
        log.info("announced job %d (%s) to start in %.0f s", payload["job_id"], payload["class"], body.lead_s)
        return {"topic": core.ANNOUNCE_TOPIC, "payload": payload}

    @app.get("/api/panel")
    def panel_data():
        now = clock()
        q = core.latest_query([], core.panel_fields(), "1h", now)
        return core.shape_panel(core.shape_latest(run(q), now), now, cfg.stale_s)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fake", action="store_true", help="synthetic data and a logging publisher (no hub)")
    ap.add_argument("--access-log", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = core.config_from_env()
    if a.fake:
        from fake import FakeHub
        hub = FakeHub()
        store, pub = hub, hub
    else:
        store, pub = InfluxStore(cfg), MqttPublisher(cfg)
        if not cfg.write_key:
            log.warning("API_WRITE_KEY is not set: anyone on the LAN can announce jobs")
    import uvicorn
    uvicorn.run(create_app(cfg, store, pub), host=a.host, port=a.port, workers=1, access_log=a.access_log,
                log_level="info")


if __name__ == "__main__":
    main()
