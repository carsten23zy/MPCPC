"""Pure logic for the workstation telemetry publisher: config, HWiNFO CSV parsing and payloads.

No file watching, NVML or MQTT here, so it can be unit-tested on any machine
(tests/test_hwinfo_core.py).

HWiNFO's CSV log (Pro, started with `-l<file>`, or the free version's manual "Logging Start"):

    Date,Time,"Virtual Memory Committed [MB]",...,"CPU Package [°C]",...,"Total Errors []",
    3.12.2026,0:43:16.038,31035,...,Yes,No,...,0,

- cp1252 text, one row per sensor poll (1 s here), flushed every row; every line ends with ",".
- Date and time are local time, in the format of the Windows locale (here d.m.yyyy H:MM:SS.mmm).
- Column names are not unique: "CPU Package [°C]" appears three times (CPU DTS, CPU enhanced,
  motherboard). A column is therefore addressed as "Name" (first occurrence) or "Name#n"
  (n-th occurrence, 1-based). The order is fixed for a given machine and HWiNFO setup.
- Yes/No sensors (throttling flags) become 1/0; an empty cell means the sensor had no value.
- When logging stops, HWiNFO appends the header again and a row of sensor-group names. Any line
  whose first field is not a date is skipped, so these footers are harmless.
"""
from __future__ import annotations

import csv
import math
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ENCODING = "cp1252"


# --- config -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MqttConfig:
    host: str = "192.168.8.108"
    port: int = 8883
    username: str = "workstation"
    client_id: str = "ws-telemetry"
    ca_path: str = r"C:\cooling\telemetry\ca.crt"
    status_topic: str = "cooling/status/workstation"


@dataclass(frozen=True)
class HwinfoConfig:
    log_dir: str
    fields: dict[str, str]                       # payload field -> "Column [unit]" or "...#n"
    pattern: str = "*.csv"
    date_format: str = "%d.%m.%Y"
    time_format: str = "%H:%M:%S.%f"
    stale_s: float = 10.0                       # warn when no new row for this long

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("hwinfo.fields is empty")
        for name in self.fields:
            check_field_name(name)


@dataclass(frozen=True)
class NvmlConfig:
    enabled: bool = True
    period_s: float = 1.0
    gpu_index: int = 0


@dataclass(frozen=True)
class TelemetryConfig:
    hwinfo: HwinfoConfig
    nvml: NvmlConfig = field(default_factory=NvmlConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)


def check_field_name(name: str) -> None:
    """Payload fields must be numeric-looking identifiers (the hub's payload rule)."""
    if not name or not (name[0].isalpha() and all(c.isalnum() or c == "_" for c in name)):
        raise ValueError(f"bad field name {name!r}: use letters, digits and _")
    if name in ("ts", "seq", "class", "label", "mode"):
        raise ValueError(f"field name {name!r} is reserved")


def load_config(path: str | Path) -> TelemetryConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    h = dict(raw.get("hwinfo", {}))
    fields = {str(k): str(v) for k, v in h.pop("fields", {}).items()}
    return TelemetryConfig(
        hwinfo=HwinfoConfig(fields=fields, **h),
        nvml=NvmlConfig(**raw.get("nvml", {})),
        mqtt=MqttConfig(**raw.get("mqtt", {})),
    )


# --- CSV parsing --------------------------------------------------------------------------------

def split_line(line: str) -> list[str]:
    """One CSV line -> fields, without the empty field after HWiNFO's trailing comma."""
    row = next(csv.reader([line]), [])
    if row and row[-1] == "":
        row.pop()
    return row


def column_keys(header: list[str]) -> list[str]:
    """Unique key per column: the name for its first occurrence, "name#n" for the n-th."""
    seen: dict[str, int] = {}
    keys = []
    for name in header:
        n = seen.get(name, 0) + 1
        seen[name] = n
        keys.append(name if n == 1 else f"{name}#{n}")
    return keys


def normalise_key(col: str) -> str:
    """"Name#1" is the same column as "Name"."""
    name, sep, n = col.rpartition("#")
    return name if sep and n == "1" else col


@dataclass(frozen=True)
class ColumnMap:
    """Resolved field -> column index for one CSV header."""
    index: dict[str, int]                        # payload field -> column index
    missing: dict[str, str]                      # payload field -> column key not in the header

    @classmethod
    def build(cls, header: list[str], fields: dict[str, str]) -> "ColumnMap":
        pos = {k: i for i, k in enumerate(column_keys(header))}
        index, missing = {}, {}
        for fname, col in fields.items():
            key = normalise_key(col)
            if key in pos:
                index[fname] = pos[key]
            else:
                missing[fname] = col
        return cls(index, missing)


def parse_value(cell: str) -> float | None:
    s = cell.strip()
    if s == "":
        return None
    if s == "Yes":
        return 1.0
    if s == "No":
        return 0.0
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_timestamp(date: str, clock: str, date_format: str, time_format: str) -> float | None:
    """Local date + time from the CSV -> Unix seconds (None if the line is not a data row)."""
    try:
        dt = datetime.strptime(f"{date.strip()} {clock.strip()}", f"{date_format} {time_format}")
    except ValueError:
        return None
    # mktime interprets the naive datetime in local time, including DST.
    return time.mktime(dt.timetuple()) + dt.microsecond / 1e6


@dataclass(frozen=True)
class Row:
    ts: float
    values: dict[str, float]


def parse_row(line: str, cmap: ColumnMap, cfg: HwinfoConfig) -> Row | None:
    """A data line -> Row with the mapped fields, or None for headers, footers and junk."""
    cells = split_line(line)
    if len(cells) < 2:
        return None
    ts = parse_timestamp(cells[0], cells[1], cfg.date_format, cfg.time_format)
    if ts is None:
        return None
    values = {}
    for fname, i in cmap.index.items():
        if i < len(cells):
            v = parse_value(cells[i])
            if v is not None:
                values[fname] = v
    return Row(ts, values)


# --- payloads -----------------------------------------------------------------------------------

def hwinfo_payload(row: Row, seq: int) -> dict:
    msg: dict = {"ts": round(row.ts, 3), "seq": seq}
    for k, v in row.values.items():
        msg[k] = int(v) if v.is_integer() and abs(v) < 2**53 else round(v, 3)
    return msg


# NVML clock-event (throttle) reason bits, from nvml.h. Published as the raw mask plus one 0/1
# field per reason that matters for the evaluation's throttling metric.
NVML_REASONS = {
    "thr_idle": 0x1,
    "thr_app_clocks": 0x2,
    "thr_sw_power": 0x4,
    "thr_hw_slowdown": 0x8,
    "thr_sync_boost": 0x10,
    "thr_sw_thermal": 0x20,
    "thr_hw_thermal": 0x40,
    "thr_hw_power_brake": 0x80,
    "thr_display_clocks": 0x100,
}


def nvml_payload(ts: float, seq: int, sample: dict[str, float | int | None]) -> dict:
    """sample holds raw NVML readings (None = not supported); reasons is the bitmask."""
    msg: dict = {"ts": round(ts, 3), "seq": seq}
    for k, v in sample.items():
        if v is None or k == "reasons":
            continue
        msg[k] = round(v, 3) if isinstance(v, float) else v
    reasons = sample.get("reasons")
    if reasons is not None:
        msg["thr_mask"] = int(reasons)
        for name, bit in NVML_REASONS.items():
            msg[name] = 1 if reasons & bit else 0
    return msg


@dataclass
class SeqCounter:
    _next: dict[str, int] = field(default_factory=dict)

    def __call__(self, name: str) -> int:
        n = self._next.get(name, 0) + 1
        self._next[name] = n
        return n


# --- tailing ------------------------------------------------------------------------------------

class LineBuffer:
    """Bytes appended to a growing file -> complete lines (a partial last line is kept back)."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, data: bytes) -> list[str]:
        self._buf += data
        *lines, self._buf = self._buf.split(b"\n")
        return [ln.rstrip(b"\r").decode(ENCODING, errors="replace") for ln in lines if ln.strip()]

    def reset(self) -> None:
        self._buf = b""
