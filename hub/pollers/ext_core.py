"""Pure logic for the external-API poller: config, URLs and API reply -> MQTT payload.

No network or MQTT here, so it can be unit-tested on any machine (tests/test_ext_core.py).

Two sources, both free and keyless:

  weather  Open-Meteo "current" conditions (15 min resolution)   -> cooling/ext/weather
  carbon   GB grid carbon intensity, NESO Carbon Intensity API   -> cooling/ext/carbon
           (half-hour slots; national forecast + actual, plus the regional forecast and
           generation mix for the current slot)

`ts` is the time the data refers to, not when it was fetched: the Open-Meteo `current.time`, or
the start of the carbon half-hour slot. Polling more often than the data changes is harmless:
InfluxDB overwrites a point with the same series and timestamp, so later polls fill in values
that were missing earlier (the national `actual` arrives after its slot has started).
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

WEATHER_TOPIC = "cooling/ext/weather"
CARBON_TOPIC = "cooling/ext/carbon"

# Open-Meteo variable -> payload field
WEATHER_FIELDS = {
    "temperature_2m": "t_out_c",
    "relative_humidity_2m": "rh_out_pct",
    "dew_point_2m": "dew_point_c",
    "pressure_msl": "p_msl_hpa",
    "cloud_cover": "cloud_pct",
    "wind_speed_10m": "wind_kmh",
    "shortwave_radiation": "solar_w_m2",
    "is_day": "is_day",
}
CARBON_INDEX = {"very low": 0, "low": 1, "moderate": 2, "high": 3, "very high": 4}


@dataclass(frozen=True)
class ExtConfig:
    period_s: float = 300.0
    timeout_s: float = 10.0
    weather: bool = True
    latitude: float = 51.50
    longitude: float = -0.17
    carbon: bool = True
    region_id: int = 13           # NESO region (13 = London); 0 = national only
    history_h: float = 3.0        # carbon slots re-fetched each poll, to pick up late actuals

    def __post_init__(self) -> None:
        if not self.period_s >= 60:
            raise ValueError("period_s must be >= 60 (the data changes every 15-30 min)")
        if not 0 < self.timeout_s < self.period_s:
            raise ValueError("timeout_s must be > 0 and below period_s")
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise ValueError("latitude/longitude out of range")
        if not 0 <= self.region_id <= 17:
            raise ValueError("region_id must be 0 (off) or a NESO region 1-17")
        if not 0 < self.history_h <= 24:
            raise ValueError("history_h must be in (0, 24]")


def load_config(path: str | Path) -> ExtConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    w, c = raw.get("weather", {}), raw.get("carbon", {})
    return ExtConfig(
        period_s=float(raw.get("period_s", 300)),
        timeout_s=float(raw.get("timeout_s", 10)),
        weather=bool(w.get("enabled", True)),
        latitude=float(w.get("latitude", 51.50)),
        longitude=float(w.get("longitude", -0.17)),
        carbon=bool(c.get("enabled", True)),
        region_id=int(c.get("region_id", 13)),
        history_h=float(c.get("history_h", 3)),
    )


# ---------------------------------------------------------------------------------- weather

def weather_url(cfg: ExtConfig) -> str:
    q = {"latitude": f"{cfg.latitude:.2f}", "longitude": f"{cfg.longitude:.2f}",
         "current": ",".join(WEATHER_FIELDS), "timezone": "GMT"}
    return "https://api.open-meteo.com/v1/forecast?" + urlencode(q, safe=",")


def weather_payload(reply: dict) -> dict:
    """Open-Meteo reply -> {"ts", <fields>} (no seq). Raises ValueError if unusable."""
    cur = reply.get("current")
    if not isinstance(cur, dict) or "time" not in cur:
        raise ValueError("no current conditions in reply")
    msg = {"ts": parse_time(cur["time"])}
    for src, dst in WEATHER_FIELDS.items():
        v = _num(cur.get(src))
        if v is not None:
            msg[dst] = v
    if len(msg) == 1:
        raise ValueError("no numeric fields in current conditions")
    return msg


# ---------------------------------------------------------------------------------- carbon

def carbon_urls(cfg: ExtConfig, now: datetime) -> tuple[str, str | None]:
    """(national history URL, regional current URL or None)."""
    base = "https://api.carbonintensity.org.uk"
    fmt = "%Y-%m-%dT%H:%MZ"
    start = now - timedelta(hours=cfg.history_h)
    national = f"{base}/intensity/{start.strftime(fmt)}/{now.strftime(fmt)}"
    regional = f"{base}/regional/regionid/{cfg.region_id}" if cfg.region_id else None
    return national, regional


def carbon_payloads(national: dict, regional: dict | None) -> list[dict]:
    """National slots (+ regional current slot) -> payloads (no seq), oldest first.

    National: ci_forecast, ci_actual (once known), ci_index (0 very low .. 4 very high).
    Regional current slot: ci_region_forecast, ci_region_index and gen_<fuel>_pct.
    Slots with no numeric data are dropped.
    """
    slots: dict[float, dict] = {}
    for s in national.get("data") or []:
        ts = parse_time(s["from"])
        it = s.get("intensity") or {}
        m = slots.setdefault(ts, {"ts": ts})
        _put(m, "ci_forecast", it.get("forecast"))
        _put(m, "ci_actual", it.get("actual"))
        _put(m, "ci_index", CARBON_INDEX.get(it.get("index")))
    for region in (regional or {}).get("data") or []:
        for s in region.get("data") or []:
            ts = parse_time(s["from"])
            it = s.get("intensity") or {}
            m = slots.setdefault(ts, {"ts": ts})
            _put(m, "ci_region_forecast", it.get("forecast"))
            _put(m, "ci_region_index", CARBON_INDEX.get(it.get("index")))
            for g in s.get("generationmix") or []:
                fuel = str(g.get("fuel", "")).strip().lower()
                if fuel.isidentifier():
                    _put(m, f"gen_{fuel}_pct", g.get("perc"))
    return [slots[t] for t in sorted(slots) if len(slots[t]) > 1]


# ---------------------------------------------------------------------------------- helpers

def parse_time(s: str) -> float:
    """ISO time from either API ("2026-12-03T00:30Z", or "2026-12-03T01:00" in GMT) -> Unix s."""
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1]
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _num(v) -> float | int | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return v


def _put(m: dict, key: str, v) -> None:
    v = _num(v)
    if v is not None:
        m[key] = v


class SeqCounter:
    """Per-source message counter (the payload's `seq`)."""

    def __init__(self) -> None:
        self._n: dict[str, int] = {}

    def __call__(self, name: str) -> int:
        self._n[name] = self._n.get(name, 0) + 1
        return self._n[name]
