"""Pure logic of the hub API (hub/api/app.py): argument parsing, Flux builders, result shaping and
the job-announcement payload. No network and no FastAPI here, so the tests run on the stdlib.

Data layout (hub/config/telegraf/telegraf.conf): topic cooling/<measurement>/<device> is stored in
bucket `raw` as measurement <measurement> with tag device=<device>; every numeric JSON field is a
field, `class`, `label` and `mode` are string fields, and the payload's `ts` is the point time.
A source is addressed as "<measurement>/<device>" (the topic without `cooling/`) and a field as
"<measurement>/<device>/<field>", e.g. "ws/hwinfo/t_cpu_pkg".
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

# Every source the hub stores (processing/sources.toml plus the actuator commands); "latest" with no
# filter covers these. A test keeps the list in step with processing/sources.toml.
SOURCES: dict[str, str] = {
    "sensors/array": "ESP32 temperature array, 1 Hz (t_<sensor>, uncorrected for offsets)",
    "sensors/meta": "ESP32 offsets and bus positions, every 60 s",
    "ws/hwinfo": "Workstation HWiNFO telemetry, 1 Hz",
    "ws/nvml": "Workstation NVML GPU telemetry, 1 Hz",
    "power/workstation": "Tapo P110: PC wall power (monitor subtracted), 1 Hz",
    "power/levoit": "Tapo P110: Levoit power, 1 Hz",
    "levoit/state": "Levoit level as measured by the ESP32, 1 Hz",
    "levoit/cmd": "Levoit level commands",
    "fans/state": "FanControl plugin: applied fan-duty offsets, 1 Hz",
    "fans/cmd": "Fan-duty offset commands",
    "ext/weather": "Open-Meteo outdoor weather, 15 min",
    "ext/carbon": "NESO grid carbon intensity, 30 min slots",
    "jobs/block": "Scheduler workload blocks",
    "jobs/perf": "Workload throughput",
    "jobs/excitation": "Scheduler excitation schedule",
    "jobs/commission": "Commissioning markers",
    "jobs/announce": "Job hook announcements (cool-run, this API)",
    "controller/state": "Controller step: mode, action, solve time, shield, EKF estimates, 5 s",
}

ANNOUNCE_TOPIC = "cooling/jobs/announce"
CONTROLLER = ("controller", "state")
CONTROLLER_PERIOD_S = 5.0
NAME = re.compile(r"[A-Za-z0-9_\-]{1,64}\Z")
JOB_CLASS = re.compile(r"[a-z0-9_\-]{1,32}\Z")
DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)\Z")
UNIT_S = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
AGG_FNS = ("mean", "min", "max", "last")

# Limits that keep one request inside the hub's memory (InfluxDB has 64 MB of query memory).
MAX_FIELDS = 12
MAX_POINTS_PER_FIELD = 5000
MAX_SPAN_S = 31 * 86400
MAX_LOOKBACK_S = 7 * 86400
MAX_LEAD_S = 24 * 3600
MAX_JOB_S = 48 * 3600


# --------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class ApiConfig:
    influx_url: str = "http://127.0.0.1:8086"
    influx_org: str = "cooling"
    influx_bucket: str = "raw"
    influx_token: str = ""
    influx_timeout_s: float = 15.0
    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_user: str = "api"
    mqtt_pass: str = ""
    mqtt_ca: str = ""             # CA file: set to use TLS (the LAN listener, 8883)
    write_key: str = ""           # if set, POST needs "Authorization: Bearer <key>"
    stale_s: float = 30.0         # a panel reading older than this is shown as stale


def config_from_env(env: dict[str, str] | None = None) -> ApiConfig:
    """Settings from the environment (on the hub: /opt/cooling/.env through the systemd unit)."""
    e = os.environ if env is None else env
    d = ApiConfig()
    return ApiConfig(
        influx_url=e.get("INFLUX_URL", d.influx_url),
        influx_org=e.get("INFLUX_ORG", d.influx_org),
        influx_bucket=e.get("INFLUX_BUCKET", d.influx_bucket),
        influx_token=e.get("API_INFLUX_TOKEN", ""),
        influx_timeout_s=float(e.get("INFLUX_TIMEOUT_S", d.influx_timeout_s)),
        mqtt_host=e.get("MQTT_HOST", d.mqtt_host),
        mqtt_port=int(e.get("MQTT_PORT", d.mqtt_port)),
        mqtt_user=e.get("API_MQTT_USER", d.mqtt_user),
        mqtt_pass=e.get("API_MQTT_PASS", ""),
        mqtt_ca=e.get("API_MQTT_CA", ""),
        write_key=e.get("API_WRITE_KEY", ""),
        stale_s=float(e.get("API_STALE_S", d.stale_s)),
    )


# --------------------------------------------------------------------------- argument parsing

def parse_duration(s: str) -> float:
    """'5s', '1.5m', '2h', '500ms', '1d' -> seconds (> 0)."""
    m = DURATION.fullmatch(str(s).strip())
    if not m:
        raise ValueError(f"bad duration {s!r} (e.g. 10s, 5m, 1h)")
    v = float(m.group(1)) * UNIT_S[m.group(2)]
    if v <= 0:
        raise ValueError(f"duration {s!r} must be positive")
    return v


def parse_time(s: str, now: float) -> float:
    """A time argument -> unix seconds: 'now', a relative '-1h' / '-30m', unix seconds, or ISO 8601
    (a naive ISO time is UTC)."""
    s = str(s).strip()
    if s == "now":
        return now
    if s.startswith("-"):
        return now - parse_duration(s[1:])
    try:
        v = float(s)
    except ValueError:
        pass
    else:
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"bad time {s!r}")
        return v
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"bad time {s!r} (now, -1h, unix seconds or ISO 8601)") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def check_name(part: str, what: str) -> str:
    if not NAME.fullmatch(part):
        raise ValueError(f"bad {what} {part!r} (letters, digits, _ and - only)")
    return part


def parse_source(s: str) -> tuple[str, str]:
    """'ws/hwinfo' or 'cooling/ws/hwinfo' -> ('ws', 'hwinfo')."""
    parts = str(s).strip().strip("/").split("/")
    if parts and parts[0] == "cooling":
        parts = parts[1:]
    if len(parts) != 2:
        raise ValueError(f"bad source {s!r} (measurement/device, e.g. ws/hwinfo)")
    return check_name(parts[0], "measurement"), check_name(parts[1], "device")


def parse_field(s: str) -> tuple[str, str, str]:
    """'ws/hwinfo/t_cpu_pkg' -> ('ws', 'hwinfo', 't_cpu_pkg')."""
    parts = str(s).strip().strip("/").split("/")
    if parts and parts[0] == "cooling":
        parts = parts[1:]
    if len(parts) != 3:
        raise ValueError(f"bad field {s!r} (measurement/device/field, e.g. ws/hwinfo/t_cpu_pkg)")
    return (check_name(parts[0], "measurement"), check_name(parts[1], "device"),
            check_name(parts[2], "field"))


def split_list(values: list[str] | str | None) -> list[str]:
    """Query lists may come repeated (?f=a&f=b) or comma-separated (?f=a,b)."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    return [p.strip() for v in values for p in v.split(",") if p.strip()]


@dataclass(frozen=True)
class Query:
    """What to read. kind: 'last' (latest value of each field), 'window' (aggregated every
    `every_s` with `fn`) or 'raw' (every point)."""
    kind: str
    start: float
    stop: float
    sources: tuple[tuple[str, str], ...] = ()                # empty = any source in SOURCES
    fields: tuple[tuple[str, str, str], ...] = ()            # restricts to these fields
    every_s: float = 0.0
    fn: str = "mean"


def latest_query(sources: list[str], fields: list[str], lookback: str, now: float) -> Query:
    """Latest value of every field of `sources` (default: all of SOURCES), or only of `fields`
    (which then decide the sources)."""
    fl = tuple(dict.fromkeys(parse_field(f) for f in fields))
    if fl:
        src = tuple(dict.fromkeys((m, d) for m, d, _ in fl))
    else:
        src = tuple(dict.fromkeys(parse_source(s) for s in (sources or SOURCES)))
    span = parse_duration(lookback)
    if span > MAX_LOOKBACK_S:
        raise ValueError(f"lookback is at most {MAX_LOOKBACK_S // 86400} d")
    return Query("last", now - span, now, src, fl)


def window_query(fields: list[str], start: str, stop: str, every: str, fn: str, now: float) -> Query:
    fl = tuple(dict.fromkeys(parse_field(f) for f in fields))
    if not fl:
        raise ValueError("give at least one field (measurement/device/field)")
    if len(fl) > MAX_FIELDS:
        raise ValueError(f"at most {MAX_FIELDS} fields per request")
    t0, t1 = parse_time(start, now), parse_time(stop, now)
    if t1 <= t0:
        raise ValueError("stop must be after start")
    if t1 - t0 > MAX_SPAN_S:
        raise ValueError(f"window is at most {MAX_SPAN_S // 86400} d")
    e = parse_duration(every)
    if e < 1:
        raise ValueError("every is at least 1s")
    if (t1 - t0) / e > MAX_POINTS_PER_FIELD:
        raise ValueError(f"{(t1 - t0) / e:.0f} points per field; at most {MAX_POINTS_PER_FIELD} "
                         f"(use a larger every, at least {math.ceil((t1 - t0) / MAX_POINTS_PER_FIELD)}s)")
    if fn not in AGG_FNS:
        raise ValueError(f"fn is one of {', '.join(AGG_FNS)}")
    return Query("window", t0, t1, tuple(dict.fromkeys((m, d) for m, d, _ in fl)), fl, e, fn)


# --------------------------------------------------------------------------- Flux

def rfc3339(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def flux_duration(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


def build_flux(q: Query, bucket: str) -> str:
    """Flux for a Query. Every name in it passed check_name, so nothing needs escaping."""
    check_name(bucket, "bucket")
    lines = [f'from(bucket: "{bucket}")',
             f'  |> range(start: time(v: "{rfc3339(q.start)}"), stop: time(v: "{rfc3339(q.stop)}"))']
    srcs = q.sources or tuple(parse_source(s) for s in SOURCES)
    cond = " or ".join(f'(r._measurement == "{m}" and r.device == "{d}")' for m, d in srcs)
    lines.append(f"  |> filter(fn: (r) => {cond})")
    if q.fields:
        cond = " or ".join(f'(r._measurement == "{m}" and r.device == "{d}" and r._field == "{f}")'
                           for m, d, f in q.fields)
        lines.append(f"  |> filter(fn: (r) => {cond})")
    if q.kind == "last":
        lines.append("  |> last()")
    elif q.kind == "window":
        lines.insert(0, 'import "types"')
        lines.append("  |> filter(fn: (r) => types.isNumeric(v: r._value))")
        lines.append(f'  |> aggregateWindow(every: {flux_duration(q.every_s)}, fn: {q.fn}, '
                     f'createEmpty: false, timeSrc: "_start")')
    elif q.kind != "raw":
        raise ValueError(f"unknown query kind {q.kind!r}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- result shaping

@dataclass(frozen=True)
class Rec:
    """One point: what the store returns, whatever its backend."""
    measurement: str
    device: str
    field: str
    ts: float
    value: object


def clean(v: object) -> object:
    """JSON-safe value: NaN/inf -> None, whole floats kept as floats."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def shape_latest(recs: list[Rec], now: float) -> dict:
    """{"now", "sources": {"ws/hwinfo": {"ts", "time", "age_s", "fields": {...}, "field_age_s": {...}}}}
    with each source's time the newest of its fields, and each field's own age: a sensor that has
    dropped out keeps its last value while the source as a whole stays fresh."""
    out: dict[str, dict] = {}
    for r in recs:
        s = out.setdefault(f"{r.measurement}/{r.device}", {"ts": r.ts, "fields": {}, "field_ts": {}})
        if r.ts >= s["field_ts"].get(r.field, -math.inf):
            s["fields"][r.field] = clean(r.value)
            s["field_ts"][r.field] = r.ts
        s["ts"] = max(s["ts"], r.ts)
    for s in out.values():
        s["time"] = rfc3339(s["ts"])
        s["age_s"] = round(now - s["ts"], 1)
        s["fields"] = dict(sorted(s["fields"].items()))
        s["field_age_s"] = {k: round(now - t, 1) for k, t in sorted(s.pop("field_ts").items())}
    return {"now": round(now, 3), "sources": dict(sorted(out.items()))}


def shape_window(q: Query, recs: list[Rec]) -> dict:
    """{"start", "stop", "every_s", "fn", "series": {"m/d/f": [[ts, value], ...]}}; every requested
    field is present, empty if it has no data."""
    series: dict[str, list] = {f"{m}/{d}/{f}": [] for m, d, f in q.fields}
    for r in recs:
        key = f"{r.measurement}/{r.device}/{r.field}"
        if key in series:
            series[key].append([round(r.ts, 3), clean(r.value)])
    for v in series.values():
        v.sort(key=lambda p: p[0])
    return {"start": rfc3339(q.start), "stop": rfc3339(q.stop), "every_s": q.every_s, "fn": q.fn,
            "series": series}


def shape_controller(latest: dict, now: float, stale_s: float = 6 * CONTROLLER_PERIOD_S) -> dict:
    """The controller's latest step (cooling/controller/state, controller/live_core.state_msg)
    grouped for display. mode is None when the controller has not published in the lookback."""
    s = latest["sources"].get("/".join(CONTROLLER))
    if not s:
        return {"mode": None, "running": False, "time": None, "age_s": None}
    f = s["fields"]
    return {
        "mode": f.get("mode"),
        "running": s["age_s"] <= stale_s,
        "time": s["time"],
        "age_s": s["age_s"],
        "seq": f.get("seq"),
        "action": {"levoit": f.get("levoit"), "off_chassis": f.get("off_chassis"),
                   "off_cpu": f.get("off_cpu"), "off_gpu": f.get("off_gpu")},
        "shield": f.get("shield"),
        "missing_inputs": f.get("missing"),
        "solve_ms": f.get("solve_ms"),
        "cost": f.get("cost"),
        "power_forecast_w": {"cpu": f.get("p_fc_cpu"), "gpu": f.get("p_fc_gpu")},
        "estimates": {k[len("xhat_"):]: v for k, v in f.items() if k.startswith("xhat_")},
    }


EVENTS = {0: "announced", 1: "started", 2: "ended"}


def shape_jobs(recs: list[Rec], now: float, limit: int = 20) -> list[dict]:
    """Announcement messages (one per point time) folded into one row per job_id, newest first:
    the latest event wins, start_ts/class/duration come from the latest message."""
    msgs: dict[float, dict] = {}
    for r in recs:
        msgs.setdefault(r.ts, {"ts": r.ts})[r.field] = clean(r.value)
    jobs: dict[int, dict] = {}
    for m in sorted(msgs.values(), key=lambda m: m["ts"]):
        if m.get("job_id") is None:
            continue
        jid = int(m["job_id"])
        j = jobs.setdefault(jid, {"job_id": jid, "announced_ts": m["ts"]})
        ev = int(m.get("event") or 0)
        j.update({"class": m.get("class", j.get("class")), "event": ev, "state": EVENTS.get(ev, str(ev)),
                  "start_ts": m.get("start_ts", j.get("start_ts")),
                  "duration_s": m.get("duration_s", j.get("duration_s")), "last_ts": m["ts"]})
    rows = sorted(jobs.values(), key=lambda j: j["last_ts"], reverse=True)[:limit]
    for j in rows:
        st = j.get("start_ts")
        j["starts_in_s"] = round(st - now, 1) if st is not None and j["event"] == 0 else None
        j["start_time"] = rfc3339(st) if st is not None else None
    return rows


# The control panel's tiles: key -> (label, unit, candidate fields; the first with data wins).
PANEL: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cpu_die": ("CPU die", "°C", ("ws/hwinfo/t_cpu_pkg",)),
    "gpu_die": ("GPU die", "°C", ("ws/nvml/t_gpu", "ws/hwinfo/t_gpu")),
    "room": ("Room", "°C", ("sensors/array/t_amb",)),
    "exhaust": ("Exhaust", "°C", ("sensors/array/t_top_front", "sensors/array/t_top_back")),
    "levoit": ("Levoit level", "", ("levoit/state/level",)),
    "off_chassis": ("Chassis fan offset", "%", ("fans/state/chassis",)),
    "off_cpu": ("CPU fan offset", "%", ("fans/state/cpu",)),
    "off_gpu": ("GPU fan offset", "%", ("fans/state/gpu",)),
    "p_wall": ("PC wall power", "W", ("power/workstation/p_w",)),
    "p_levoit": ("Levoit power", "W", ("power/levoit/p_w",)),
    "p_cpu": ("CPU package power", "W", ("ws/hwinfo/p_cpu_pkg_w",)),
    "p_gpu": ("GPU power", "W", ("ws/nvml/p_gpu_w", "ws/hwinfo/p_gpu_w")),
    "ci": ("Grid carbon (London)", "gCO₂/kWh", ("ext/carbon/ci_region_forecast", "ext/carbon/ci_forecast")),
    "t_out": ("Outdoor", "°C", ("ext/weather/t_out_c",)),
}
PANEL_STALE_S = {"ext": 3600.0}   # the ext pollers publish every 15-30 min


def panel_fields() -> list[str]:
    return list(dict.fromkeys(["/".join(CONTROLLER) + "/" + k for k in
                               ("mode", "seq", "levoit", "off_chassis", "off_cpu", "off_gpu", "shield",
                                "missing", "solve_ms", "cost", "p_fc_cpu", "p_fc_gpu")]
                              + [f for _, _, c in PANEL.values() for f in c]))


def shape_panel(latest: dict, now: float, stale_s: float = 30.0) -> dict:
    """The control panel's tiles from a latest() result: value, unit, age, stale flag and the field
    it came from, plus the controller's mode."""
    srcs = latest["sources"]
    tiles = {}
    for key, (label, unit, cands) in PANEL.items():
        tile = {"label": label, "unit": unit, "value": None, "age_s": None, "stale": True, "field": None}
        for c in cands:
            m, d, f = c.split("/")
            s = srcs.get(f"{m}/{d}")
            if s and s["fields"].get(f) is not None:
                limit = PANEL_STALE_S.get(m, stale_s)
                age = s.get("field_age_s", {}).get(f, s["age_s"])   # the field's own age, not the source's
                tile.update(value=s["fields"][f], age_s=age, stale=age > limit, field=c)
                break
        tiles[key] = tile
    return {"now": round(now, 3), "tiles": tiles, "controller": shape_controller(latest, now)}


# --------------------------------------------------------------------------- job announcement

@dataclass(frozen=True)
class JobRequest:
    job_class: str
    lead_s: float = 120.0
    duration_s: float = 600.0

    def validate(self) -> "JobRequest":
        if not JOB_CLASS.fullmatch(self.job_class or ""):
            raise ValueError("class: 1-32 of a-z, 0-9, _ and - (e.g. train, furmark, llm)")
        if not (0 <= self.lead_s <= MAX_LEAD_S):
            raise ValueError(f"lead_s is 0 to {MAX_LEAD_S:.0f}")
        if not (1 <= self.duration_s <= MAX_JOB_S):
            raise ValueError(f"duration_s is 1 to {MAX_JOB_S:.0f}")
        return self


def new_job_id(now: float) -> int:
    """Same scheme as controller/cool_run.py."""
    return int(now * 1000) % 2_000_000_000


def announce(ts: float, seq: int, job_id: int, cls: str, start_ts: float, duration_s: float, event: int) -> dict:
    """The cooling/jobs/announce payload, identical to controller/cool_run.announce (a test checks)."""
    return {"ts": round(ts, 3), "seq": seq, "job_id": job_id, "class": cls, "start_ts": round(start_ts, 3),
            "duration_s": round(duration_s, 1), "event": event}


def announcement(req: JobRequest, now: float) -> dict:
    """Event 0 (announced) for a job that starts `lead_s` from now, as cool-run --in sends it."""
    req.validate()
    return announce(now, 1, new_job_id(now), req.job_class, now + req.lead_s, req.duration_s, 0)


def bearer_ok(header: str | None, key: str) -> bool:
    """True if no key is configured, or the header is 'Bearer <key>'."""
    if not key:
        return True
    if not header or not header.startswith("Bearer "):
        return False
    import hmac
    return hmac.compare_digest(header[len("Bearer "):].strip().encode(), key.encode())
