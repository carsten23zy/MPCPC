"""Pure logic for data processing: config, Flux queries, annotated-CSV parsing, sensor offsets,
5 s block averages and data-quality metrics.

No network or file I/O beyond reading small TOML files, so it is unit-tested on synthetic data
(tests/test_proc_core.py). The command-line tools are export_raw.py, blocks5s.py and quality.py.

Design (Technical Design, "Bookkeeping", "Sampling", "Data quality"):
- Raw 1 Hz data stays unmodified; every resampling step is a versioned script.
- 5 s block averages (anti-aliasing and the control period), aligned to multiples of 5 s since
  the Unix epoch, the same grid as the hub's agg5s task.
- Sensor offsets come from a versioned file (sensor_offsets.toml), never from firmware or raw data.
- Data quality per source: message rate, gaps and duplicates from sequence numbers,
  source-vs-arrival clock offset, and the share of complete 5 s blocks.
"""
from __future__ import annotations

import csv
import io
import math
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEQ_KINDS = ("message", "command", "none")
STRING_FIELDS = ("class", "label", "mode")      # telegraf.conf json_string_fields


# --- config -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    name: str
    topic: str
    period_s: float = 1.0
    seq: str = "message"
    blocks: bool = False

    def __post_init__(self) -> None:
        parts = self.topic.split("/")
        if len(parts) != 3 or parts[0] != "cooling":
            raise ValueError(f"{self.name}: topic {self.topic!r} is not cooling/<measurement>/<device>")
        if self.seq not in SEQ_KINDS:
            raise ValueError(f"{self.name}: seq must be one of {SEQ_KINDS}")
        if self.period_s < 0:
            raise ValueError(f"{self.name}: period_s must be >= 0")

    @property
    def measurement(self) -> str:      # Telegraf topic_parsing: cooling/<measurement>/<device>
        return self.topic.split("/")[1]

    @property
    def device(self) -> str:
        return self.topic.split("/")[2]

    @property
    def file_stem(self) -> str:
        return f"{self.measurement}.{self.device}"


@dataclass(frozen=True)
class ProcConfig:
    sources: tuple[Source, ...]
    bucket: str = "raw"
    ssh_host: str = "opz3"
    url: str = "http://127.0.0.1:8086"
    org: str = "cooling"
    chunk_h: float = 2.0
    block_s: float = 5.0
    offsets_file: str = "processing/sensor_offsets.toml"

    def source(self, name: str) -> Source:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(name)


def load_config(path: str | Path) -> ProcConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    srcs = tuple(Source(name=k, **v) for k, v in raw.get("sources", {}).items())
    inf = raw.get("influx", {})
    blk = raw.get("blocks", {})
    return ProcConfig(sources=srcs, bucket=inf.get("bucket", "raw"), ssh_host=inf.get("ssh_host", "opz3"),
                      url=inf.get("url", "http://127.0.0.1:8086"), org=inf.get("org", "cooling"),
                      chunk_h=float(inf.get("chunk_h", 2)), block_s=float(blk.get("period_s", 5)),
                      offsets_file=blk.get("offsets_file", "processing/sensor_offsets.toml"))


# --- time helpers -------------------------------------------------------------------------------

def parse_time(s: str | float | int) -> datetime:
    """'2026-12-07T21:00:00Z', '2026-12-07 21:00' (UTC), or Unix seconds -> aware UTC datetime."""
    if isinstance(s, (int, float)) or re.fullmatch(r"\d+(\.\d+)?", str(s)):
        return datetime.fromtimestamp(float(s), tz=timezone.utc)
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def rfc3339(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def chunks(start: datetime, stop: datetime, hours: float) -> list[tuple[datetime, datetime]]:
    out, t = [], start
    step = pd.Timedelta(hours=hours).to_pytimedelta()
    while t < stop:
        out.append((t, min(stop, t + step)))
        t = t + step
    return out


def range_tag(start: datetime, stop: datetime) -> str:
    f = "%Y%m%dT%H%M%SZ"
    return f"{start.astimezone(timezone.utc).strftime(f)}_{stop.astimezone(timezone.utc).strftime(f)}"


# --- Flux ---------------------------------------------------------------------------------------

def flux_source(bucket: str, src: Source, start: datetime, stop: datetime) -> str:
    """All fields of one source in [start, stop), one row per timestamp."""
    return (f'from(bucket: "{bucket}")\n'
            f'  |> range(start: {rfc3339(start)}, stop: {rfc3339(stop)})\n'
            f'  |> filter(fn: (r) => r._measurement == "{src.measurement}" and r.device == "{src.device}")\n'
            f'  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")\n'
            f'  |> drop(columns: ["_start", "_stop", "_measurement", "device"])\n')


_CONVERT = {
    "double": float, "long": int, "unsignedLong": int,
    "boolean": lambda v: v == "true", "string": str,
}


def parse_annotated_csv(text: str) -> pd.DataFrame:
    """InfluxDB annotated CSV (`influx query --raw`, or the HTTP API with annotations) -> one
    DataFrame. Tables with different columns are concatenated; `_time` becomes `time` (UTC);
    the result/table bookkeeping columns are dropped. Raises RuntimeError on an error reply."""
    frames: list[pd.DataFrame] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        rows = list(csv.reader(io.StringIO(block)))
        if not rows:
            continue
        types: list[str] | None = None
        i = 0
        while i < len(rows) and rows[i] and rows[i][0].startswith("#"):
            if rows[i][0] == "#datatype":
                types = rows[i]
            i += 1
        if i >= len(rows):
            continue
        header = rows[i]
        data = [r for r in rows[i + 1:] if r]
        if "error" in header and "reference" in header and data:
            raise RuntimeError(f"InfluxDB error: {data[0][header.index('error')]}")
        if not data:
            continue
        cols: dict[str, list] = {}
        for j, name in enumerate(header):
            if name in ("", "result", "table"):
                continue
            t = types[j] if types and j < len(types) else "string"
            vals = []
            for r in data:
                v = r[j] if j < len(r) else ""
                if v == "":
                    vals.append(None)
                elif t.startswith("dateTime"):
                    vals.append(v)
                else:
                    vals.append(_CONVERT.get(t, str)(v))
            cols[name] = vals
        df = pd.DataFrame(cols)
        for name in list(df.columns):
            if types and types[header.index(name)].startswith("dateTime"):
                df[name] = pd.to_datetime(df[name], utc=True, format="ISO8601")
        frames.append(df)
    if not frames:
        return pd.DataFrame({"time": pd.Series([], dtype="datetime64[ns, UTC]")})
    df = pd.concat(frames, ignore_index=True)
    if "_time" in df.columns:
        df = df.rename(columns={"_time": "time"})
    for c in df.columns:     # numbers parsed as object (None-mixed) -> float
        if c != "time" and c not in STRING_FIELDS and df[c].dtype == object:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum():
                df[c] = num
    return df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)


# --- sensor offsets -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Offsets:
    version: int
    sensors: dict[str, float] = field(default_factory=dict)   # field (t_<key>) -> degC to subtract
    created: str = ""


def load_offsets(path: str | Path) -> Offsets:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    sens = {k: float(v["offset"]) for k, v in raw.get("sensors", {}).items()}
    return Offsets(version=int(raw.get("version", 0)), sensors=sens, created=str(raw.get("created", "")))


def offsets_toml(version: int, created: str, method: str, window: str, rows: list[dict]) -> str:
    """The versioned offsets file. rows: {"field", "offset", "noise_sd", "mean", "n", ...}."""
    lines = [
        "# Per-sensor offsets for the temperature array, subtracted in processing (never in firmware",
        "# or in the raw data). Written by commissioning/sensor_offsets.py from the closed-box test:",
        "# offset = sensor mean minus the group median of sensor means; noise_sd = SD of the detrended",
        "# 1 Hz readings. Keys are MQTT field names (t_<key>). Processing first undoes any offset the",
        "# firmware applies (off_<key> in cooling/sensors/meta), then subtracts these.",
        "",
        f"version = {int(version)}",
        f'created = "{created}"',
        f'method = "{method}"',
        f'window = "{window}"',
        "",
        "[sensors]",
    ]
    for r in rows:
        extra = "".join(f", {k} = {_toml_num(r[k])}" for k in ("noise_sd", "mean", "n", "ch", "addr")
                        if k in r and r[k] is not None)
        lines.append(f'{r["field"]} = {{ offset = {_toml_num(r["offset"])}{extra} }}')
    return "\n".join(lines) + "\n"


def _toml_num(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.4f}"


def sensor_fields(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("t_"))


def undo_firmware_offsets(array: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    """Raw readings from cooling/sensors/array: subtract off_<key> that the firmware added, using
    the meta message in force at each reading (the latest before it; the first one before that)."""
    out = array.copy()
    if meta is None or meta.empty:
        return out
    offs = [c for c in meta.columns if c.startswith("off_")]
    if not offs:
        return out
    m = meta[["time"] + offs].sort_values("time")
    a = out.sort_values("time")
    j = pd.merge_asof(a[["time"]], m, on="time", direction="backward")
    first = m.iloc[0]
    for c in offs:
        col = "t_" + c[4:]
        if col not in a.columns:
            continue
        off = j[c].fillna(first[c]).fillna(0.0).to_numpy()
        a[col] = a[col].to_numpy() - off
    return a.reset_index(drop=True)


def apply_offsets(array: pd.DataFrame, offsets: Offsets) -> pd.DataFrame:
    """Subtract the versioned per-sensor offsets (sensor minus group median) from raw readings."""
    out = array.copy()
    for col, off in offsets.sensors.items():
        if col in out.columns:
            out[col] = out[col] - off
    return out


# --- 5 s blocks ---------------------------------------------------------------------------------

def snapped_ns(times: pd.Series, snap_s: float | None = None) -> pd.Series:
    """Times in ns, rounded to the nearest multiple of snap_s (the source's period). The ESP32
    stamps "whole" seconds as x.999 or x.001, so without snapping a 1 Hz sample can land in the
    neighbouring 5 s block, leaving one block with 4 samples and the next with 6."""
    v = times.astype("int64")
    if snap_s:
        q = int(snap_s * 1e9)
        v = (v + q // 2) // q * q
    return v


def block_index(times: pd.Series, block_s: float = 5.0, snap_s: float | None = None) -> pd.Series:
    """Start of the 5 s block each time falls in, on the epoch-aligned grid (like agg5s)."""
    ns = int(block_s * 1e9)
    return pd.to_datetime(snapped_ns(times, snap_s) // ns * ns, utc=True)


def block_means(df: pd.DataFrame, block_s: float = 5.0, prefix: str = "",
                snap_s: float | None = None) -> pd.DataFrame:
    """Numeric columns averaged per block, plus `<prefix>samples`, the samples in each block
    (5 = complete for a 1 Hz source). seq and the string fields are dropped. Index: block start
    (UTC). snap_s: the source period, see snapped_ns."""
    if df.empty:
        return pd.DataFrame()
    num = df.select_dtypes(include="number").drop(columns=["seq"], errors="ignore")
    g = num.groupby(block_index(df["time"], block_s, snap_s).to_numpy())
    out = g.mean()
    out.insert(0, "samples", g.size())
    out.index = pd.DatetimeIndex(out.index, name="time")
    if prefix:
        out.columns = [prefix + c for c in out.columns]
    return out


def workload_labels(block_events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """The workload block label active at each 5 s block start, from cooling/jobs/block events
    (start = 1 opens a block, active = 0 closes it), or "" when none is running."""
    out = pd.Series("", index=index, dtype=object)
    if block_events is None or block_events.empty or "label" not in block_events:
        return out
    ev = block_events.sort_values("time")
    open_: dict[float, tuple[pd.Timestamp, str]] = {}
    spans = []
    for r in ev.itertuples(index=False):
        bid = getattr(r, "block_id", None)
        if getattr(r, "start", None) == 1:
            open_[bid] = (r.time, r.label)
        elif getattr(r, "active", None) == 0 and bid in open_:
            t0, lab = open_.pop(bid)
            spans.append((t0, r.time, lab))
    end = index.max() + pd.Timedelta(1, "ns") if len(index) else ev["time"].iloc[-1]
    for t0, lab in open_.values():          # still running at the end of the range
        spans.append((t0, end, lab))
    for t0, t1, lab in spans:
        out[(index >= t0) & (index < t1)] = lab
    return out


# --- data quality -------------------------------------------------------------------------------

@dataclass
class Quality:
    source: str
    messages: int = 0
    span_s: float = 0.0
    rate_hz: float = float("nan")
    expected: int = 0
    received_pct: float = float("nan")
    seq_missing: int = 0
    seq_duplicates: int = 0
    seq_resets: int = 0
    time_gaps: int = 0
    longest_gap_s: float = 0.0
    complete_blocks_pct: float = float("nan")
    clock_offset_ms: float = float("nan")      # median(arrival - source ts)
    latency_p95_ms: float = float("nan")
    note: str = ""

    def row(self) -> dict:
        return dict(self.__dict__)


def seq_stats(seq: pd.Series, reset_drop: int = 1000) -> tuple[int, int, int]:
    """(missing, duplicates, resets) from a per-message sequence number ordered by time.
    A step of +k is k-1 lost messages; 0 or a small step back is a duplicate (a QoS 1 resend or
    the ESP32 re-sending its backlog); a large step back (or back to 1) is a publisher restart."""
    s = seq.dropna().astype("int64").to_numpy()
    if len(s) < 2:
        return 0, 0, 0
    d = np.diff(s)
    resets = int(np.sum((d < 0) & ((s[1:] <= 1) | (d < -reset_drop))))
    dups = int(np.sum((d <= 0))) - resets
    missing = int(np.sum(d[d > 1] - 1))
    return missing, dups, resets


def complete_block_share(times: pd.Series, t0: datetime, t1: datetime, period_s: float,
                         block_s: float = 5.0) -> float:
    """Share of the 5 s blocks in [t0, t1) holding every expected sample (block_s / period_s)."""
    need = int(round(block_s / period_s))
    ns = int(block_s * 1e9)
    first = -(-int(pd.Timestamp(t0).value) // ns)      # first whole block inside the range
    last = int(pd.Timestamp(t1).value) // ns
    total = last - first
    if total <= 0 or need < 1:
        return float("nan")
    b = snapped_ns(times, period_s) // ns
    counts = b[(b >= first) & (b < last)].value_counts()
    return float((counts >= need).sum() / total * 100)


def quality(src: Source, df: pd.DataFrame, t0: datetime, t1: datetime, block_s: float = 5.0,
            arrivals: pd.DataFrame | None = None) -> Quality:
    """Data-quality metrics for one source over [t0, t1). arrivals (optional): rows of
    {"ts", "arrival"} (Unix s) for this source from commissioning/dryrun.py, which records when
    each message reached the workstation; InfluxDB keeps only the source ts."""
    q = Quality(src.name)
    span = (pd.Timestamp(t1) - pd.Timestamp(t0)).total_seconds()
    q.span_s = span
    if df is None or df.empty:
        q.note = "no data"
        return q
    times = df["time"].sort_values()
    q.messages = len(times)
    q.rate_hz = q.messages / span if span > 0 else float("nan")
    if src.period_s > 0:
        q.expected = int(span // src.period_s)
        q.received_pct = 100 * q.messages / q.expected if q.expected else float("nan")
        dt = times.diff().dt.total_seconds().dropna()
        gaps = dt[dt > 2 * src.period_s]
        q.time_gaps = int(len(gaps))
        edges = [(times.iloc[0] - pd.Timestamp(t0)).total_seconds(),
                 (pd.Timestamp(t1) - times.iloc[-1]).total_seconds()]
        q.longest_gap_s = float(max([dt.max() if len(dt) else 0.0] + edges))
        if src.period_s <= block_s:
            q.complete_blocks_pct = complete_block_share(times, t0, t1, src.period_s, block_s)
    if src.seq == "message" and "seq" in df:
        q.seq_missing, q.seq_duplicates, q.seq_resets = seq_stats(df.sort_values("time")["seq"])
    elif src.seq == "command":
        q.note = "seq is the command's, so gaps come from timestamps only"
    elif src.seq == "none":
        q.note = "re-polled API data: gaps from timestamps only"
    if arrivals is not None and not arrivals.empty:
        lag = (arrivals["arrival"] - arrivals["ts"]) * 1000
        q.clock_offset_ms = float(lag.median())
        q.latency_p95_ms = float(lag.quantile(0.95))
    return q


def quality_table(rows: list[Quality]) -> str:
    """Fixed-width text table for the console and the report."""
    cols = [("source", "{:<18}"), ("messages", "{:>8}"), ("rate_hz", "{:>7.3f}"),
            ("received_pct", "{:>7.1f}"), ("seq_missing", "{:>6}"), ("seq_duplicates", "{:>5}"),
            ("seq_resets", "{:>4}"), ("time_gaps", "{:>5}"), ("longest_gap_s", "{:>8.1f}"),
            ("complete_blocks_pct", "{:>7.1f}"), ("clock_offset_ms", "{:>8.1f}"),
            ("latency_p95_ms", "{:>8.1f}")]
    heads = ["source", "msgs", "rate Hz", "recv %", "lost", "dup", "rst", "gaps", "max gap",
             "5s ok %", "clk ms", "p95 ms"]
    widths = [len(f.format(*(["x"] if "<" in f else [0]))) for _, f in cols]
    out = ["  ".join(h.rjust(w) if i else h.ljust(w) for i, (h, w) in enumerate(zip(heads, widths)))]
    for q in rows:
        cells = []
        for (k, f), w in zip(cols, widths):
            v = getattr(q, k)
            if isinstance(v, float) and math.isnan(v):
                cells.append("-".rjust(w))
            else:
                cells.append(f.format(v))
        line = "  ".join(cells)
        if q.note:
            line += f"   ({q.note})"
        out.append(line)
    return "\n".join(out)


def corrected_array(array: pd.DataFrame, meta: pd.DataFrame | None, offsets: Offsets) -> pd.DataFrame:
    """Temperature array as the model sees it: firmware offsets undone, versioned offsets applied."""
    return apply_offsets(undo_firmware_offsets(array, meta), offsets)


def build_blocks(raw: dict[str, pd.DataFrame], cfg: ProcConfig, offsets: Offsets) -> pd.DataFrame:
    """The 5 s table: one row per block, columns `<source>.<field>` (block means) and
    `<source>.samples` (samples in the block), for every source with blocks = true, plus `workload`
    (the active block label). raw maps source name -> its raw export."""
    parts = []
    for src in cfg.sources:
        if not src.blocks or src.name not in raw or raw[src.name].empty:
            continue
        df = raw[src.name]
        if src.name == "sensors_array":
            df = corrected_array(df, raw.get("sensors_meta"), offsets)
        snap = src.period_s if 0 < src.period_s <= cfg.block_s else None
        parts.append(block_means(df, cfg.block_s, prefix=f"{src.name}.", snap_s=snap))
    if not parts:
        return pd.DataFrame()
    table = pd.concat(parts, axis=1).sort_index()
    table.insert(0, "workload", workload_labels(raw.get("jobs_block"), table.index))
    table.attrs["offsets_version"] = offsets.version
    return table
