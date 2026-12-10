"""Pure logic of the hub load test (evaluation/loadtest.py): payloads, the publish schedule, parsing
of the hub's /proc and InfluxDB /metrics samples, per-step statistics, latency from query-back
polls, and the saturation rule. No network, no files: everything here is unit-tested.
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field

# The ESP32's real cooling/sensors/array keys (firmware/esp32/main/temp_pub.c; model/signals.toml).
SENSOR_KEYS = ("t_top_front", "t_top_back", "t_cpu_front", "t_cpu_back",
               "t_gpu_front", "t_gpu_back", "t_lev_out", "t_amb")
TOPIC_ROOT = "cooling/loadtest"          # Telegraf maps cooling/<measurement>/<device>
MEASUREMENT = "loadtest"                 # -> measurement "loadtest", never "sensors"
PROCS = ("mosquitto", "influxd", "telegraf")


def node_id(i: int) -> str:
    return f"lt{i:03d}"


def node_topic(i: int) -> str:
    return f"{TOPIC_ROOT}/{node_id(i)}"


def payload(ts: float, seq: int, rng: random.Random, keys=SENSOR_KEYS) -> str:
    """Same shape and number formatting as the firmware: {"ts":%.3f,"seq":..,"n":..,"ok":..,"t_<key>":%.4f}."""
    parts = [f'"ts":{ts:.3f}', f'"seq":{seq}', f'"n":{len(keys)}', f'"ok":{len(keys)}']
    parts += [f'"{k}":{rng.uniform(22.0, 45.0):.4f}' for k in keys]
    return "{" + ",".join(parts) + "}"


def phases(n: int, seed: int = 0) -> list[float]:
    """Each node's offset within the second, spread evenly then shuffled: real nodes are not
    synchronised, and a burst of N messages at the same instant would test something else."""
    ph = [(i + 0.5) / n for i in range(n)] if n else []
    random.Random(seed).shuffle(ph)
    return ph


def schedule(n: int, t0: float, seconds: int, seed: int = 0) -> list[tuple[float, int]]:
    """(due time, node index) for every publish of a step, in time order."""
    ph = phases(n, seed)
    out = [(t0 + s + ph[i], i) for s in range(seconds) for i in range(n)]
    out.sort()
    return out


# --- hub sampler -------------------------------------------------------------------------------

HUB_SCRIPT = r"""
tck=$(getconf CLK_TCK); ncpu=$(nproc)
echo "TCK $tck $ncpu"
while :; do
  echo "@ $(date +%s.%N)"
  head -1 /proc/stat
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
  cat /proc/loadavg | sed 's/^/L /'
  for p in mosquitto influxd telegraf; do
    pid=$(pidof -s $p)
    [ -n "$pid" ] && echo "P $p $(cut -d')' -f2- /proc/$pid/stat | awk '{print $12, $13}') $(awk '/^VmRSS/{print $2}' /proc/$pid/status)"
  done
  curl -s --max-time 2 http://127.0.0.1:8086/metrics \
    | grep -E '^(http_api_request_duration_seconds_(sum|count)|http_api_requests_total|storage_writer_ok_points)' \
    | grep -E 'api/v2/write|^storage_writer' | sed 's/^/M /'
  echo "."
  sleep __PERIOD__
done
"""


def hub_script(period_s: float) -> str:
    return HUB_SCRIPT.replace("__PERIOD__", f"{period_s:g}")


@dataclass
class HubSample:
    t: float
    cpu_total: float = 0.0           # jiffies, all cores
    cpu_idle: float = 0.0            # idle + iowait
    mem_total_kb: float = math.nan
    mem_avail_kb: float = math.nan
    swap_used_kb: float = math.nan
    load1: float = math.nan
    proc_ticks: dict = field(default_factory=dict)   # name -> utime + stime
    proc_rss_kb: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)      # (name, labels) -> value


_PROM = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prom_line(line: str):
    m = _PROM.match(line.strip())
    if not m:
        return None
    try:
        return (m.group(1), m.group(2) or ""), float(m.group(3))
    except ValueError:
        return None


def parse_hub_block(lines: list[str]) -> HubSample | None:
    """One block of HUB_SCRIPT output, from the '@ <time>' line to (not including) the '.' line."""
    s = None
    mem = {}
    for ln in lines:
        if ln.startswith("@ "):
            s = HubSample(t=float(ln[2:].strip()))
        elif s is None:
            continue
        elif ln.startswith("cpu "):
            v = [float(x) for x in ln.split()[1:]]
            s.cpu_total = sum(v[:8])                  # user..steal (guest is already in user)
            s.cpu_idle = v[3] + (v[4] if len(v) > 4 else 0.0)
        elif ln.split(":")[0] in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            k, v = ln.split(":", 1)
            mem[k] = float(v.split()[0])
        elif ln.startswith("L "):
            s.load1 = float(ln.split()[1])
        elif ln.startswith("P "):
            f = ln.split()
            if len(f) >= 5:
                s.proc_ticks[f[1]] = float(f[2]) + float(f[3])
                s.proc_rss_kb[f[1]] = float(f[4])
        elif ln.startswith("M "):
            r = parse_prom_line(ln[2:])
            if r:
                s.metrics[r[0]] = r[1]
    if s is None:
        return None
    s.mem_total_kb = mem.get("MemTotal", math.nan)
    s.mem_avail_kb = mem.get("MemAvailable", math.nan)
    if "SwapTotal" in mem and "SwapFree" in mem:
        s.swap_used_kb = mem["SwapTotal"] - mem["SwapFree"]
    return s


def metric_sum(metrics: dict, name: str, must: str = "") -> float:
    """Sum of one metric over every label set (e.g. all response codes) that contains `must`."""
    vals = [v for (n, lab), v in metrics.items() if n == name and must in lab]
    return sum(vals) if vals else math.nan


WRITE = 'path="/api/v2/write"'


def hub_rates(a: HubSample, b: HubSample, tck: float = 100.0, ncpu: int = 4) -> dict:
    """Rates between two consecutive samples. CPU in % of the whole hub (all cores = 100 %),
    per-process CPU in % of one core, memory in MB at the later sample, write latency in ms."""
    dt = b.t - a.t
    out = {"t": b.t, "dt": dt}
    dtot = b.cpu_total - a.cpu_total
    out["cpu_pct"] = 100.0 * (1.0 - (b.cpu_idle - a.cpu_idle) / dtot) if dtot > 0 else math.nan
    out["mem_used_mb"] = (b.mem_total_kb - b.mem_avail_kb) / 1024.0
    out["mem_avail_mb"] = b.mem_avail_kb / 1024.0
    out["swap_used_mb"] = b.swap_used_kb / 1024.0
    out["load1"] = b.load1
    for p in PROCS:
        if p in a.proc_ticks and p in b.proc_ticks and dt > 0:
            out[f"{p}_cpu_pct"] = 100.0 * (b.proc_ticks[p] - a.proc_ticks[p]) / tck / dt
        else:
            out[f"{p}_cpu_pct"] = math.nan
        out[f"{p}_rss_mb"] = b.proc_rss_kb.get(p, math.nan) / 1024.0
    dc = metric_sum(b.metrics, "http_api_request_duration_seconds_count", WRITE) - \
        metric_sum(a.metrics, "http_api_request_duration_seconds_count", WRITE)
    ds = metric_sum(b.metrics, "http_api_request_duration_seconds_sum", WRITE) - \
        metric_sum(a.metrics, "http_api_request_duration_seconds_sum", WRITE)
    dp = metric_sum(b.metrics, "storage_writer_ok_points") - metric_sum(a.metrics, "storage_writer_ok_points")
    out["influx_writes_per_s"] = dc / dt if dt > 0 and not math.isnan(dc) else math.nan
    out["influx_write_ms"] = 1000.0 * ds / dc if dc and dc > 0 else math.nan
    out["influx_points_per_s"] = dp / dt if dt > 0 and not math.isnan(dp) else math.nan
    return out


# --- end-to-end latency from query-back polls ----------------------------------------------------

def probe_latencies(polls: list[tuple[float, float, set]]) -> list[dict]:
    """polls: (request start, response end, {(device, ts), ...} visible in that response), in order.
    A point first seen in poll k became queryable after poll k-1 started and before poll k ended,
    so its publish-to-store latency lies in [start_{k-1} - ts, end_k - ts]. Returns the midpoint
    and the half-width of that bound per point. Points seen in the first poll are skipped (no
    earlier poll bounds them)."""
    seen: set = set()
    out = []
    prev_start = None
    for start, end, pts in polls:
        new = pts - seen
        if prev_start is not None:
            for dev, ts in sorted(new):
                lo, hi = prev_start - ts, end - ts
                out.append({"device": dev, "ts": ts, "latency_s": (lo + hi) / 2, "bound_s": (hi - lo) / 2})
        seen |= pts
        prev_start = start
    return out


# --- step summary and saturation -----------------------------------------------------------------

def pct(x: list[float], q: float) -> float:
    v = sorted(y for y in x if y is not None and not math.isnan(y))
    if not v:
        return math.nan
    k = (len(v) - 1) * q / 100.0
    f = math.floor(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def mean(x) -> float:
    v = [y for y in x if y is not None and not math.isnan(y)]
    return sum(v) / len(v) if v else math.nan


@dataclass
class Thresholds:
    cpu_pct: float = 80.0            # hub CPU, all cores
    mem_avail_mb: float = 100.0      # MemAvailable floor on the 1 GB hub
    loss_pct: float = 1.0            # stored vs published
    latency_p95_s: float = 1.0       # one sample period
    pub_lag_p99_s: float = 0.2       # generator side: above this the generator, not the hub, is the limit


def saturated(row: dict, th: Thresholds) -> list[str]:
    """Which saturation criteria one step's summary row breaks."""
    why = []
    if row.get("cpu_pct_mean", 0) > th.cpu_pct:
        why.append(f"CPU {row['cpu_pct_mean']:.0f}% > {th.cpu_pct:.0f}%")
    if row.get("mem_avail_mb_min", math.inf) < th.mem_avail_mb:
        why.append(f"MemAvailable {row['mem_avail_mb_min']:.0f} MB < {th.mem_avail_mb:.0f} MB")
    if row.get("loss_pct", 0) > th.loss_pct:
        why.append(f"loss {row['loss_pct']:.1f}% > {th.loss_pct:g}%")
    if row.get("e2e_p95_s", 0) > th.latency_p95_s:
        why.append(f"e2e p95 {row['e2e_p95_s']:.2f} s > {th.latency_p95_s:g} s")
    return why


def linfit(x: list[float], y: list[float]) -> tuple[float, float]:
    """Least-squares y = a + b x over the finite pairs; (nan, nan) with fewer than two."""
    pts = [(a, b) for a, b in zip(x, y) if not (math.isnan(a) or math.isnan(b))]
    if len(pts) < 2:
        return math.nan, math.nan
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return math.nan, math.nan
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
    return my - b * mx, b


def saturation_n(rows: list[dict], th: Thresholds) -> dict:
    """The first measured N that breaks a criterion; if none does, the N at which the CPU and memory
    lines fitted over the measured steps reach their thresholds (an extrapolation, labelled so)."""
    rows = sorted(rows, key=lambda r: r["n"])
    for r in rows:
        why = saturated(r, th)
        if why and r["n"] > 0:
            return {"n_sat": r["n"], "measured": True, "why": "; ".join(why)}
    ns = [float(r["n"]) for r in rows]
    a, b = linfit(ns, [r.get("cpu_pct_mean", math.nan) for r in rows])
    n_cpu = (th.cpu_pct - a) / b if b and b > 0 else math.inf
    a2, b2 = linfit(ns, [r.get("mem_used_mb_mean", math.nan) for r in rows])
    total = max((r.get("mem_total_mb", math.nan) for r in rows), default=math.nan)
    n_mem = ((total - th.mem_avail_mb) - a2) / b2 if b2 and b2 > 0 and not math.isnan(total) else math.inf
    n_sat = min(n_cpu, n_mem)
    if math.isnan(n_sat) or math.isinf(n_sat):
        return {"n_sat": math.inf, "measured": False, "why": "no criterion reached and no rising trend"}
    which = "CPU" if n_cpu <= n_mem else "memory"
    return {"n_sat": n_sat, "measured": False,
            "why": f"extrapolated: {which} reaches its threshold at N ~ {n_sat:.0f} "
                   f"(CPU {b:.3f} %/node, memory {b2:.2f} MB/node)"}


def flux_count(bucket: str, start_ns: int, stop_ns: int) -> str:
    """Stored loadtest messages with source ts in [start, stop): one `seq` point per message."""
    return (f'from(bucket: "{bucket}") |> range(start: time(v: {start_ns}), stop: time(v: {stop_ns}))'
            f' |> filter(fn: (r) => r._measurement == "{MEASUREMENT}" and r._field == "seq")'
            f' |> group() |> count()')


def flux_probe(bucket: str, devices: list[str], window_s: int = 20) -> str:
    rx = "^(" + "|".join(re.escape(d) for d in devices) + ")$"
    return (f'from(bucket: "{bucket}") |> range(start: -{window_s}s)'
            f' |> filter(fn: (r) => r._measurement == "{MEASUREMENT}" and r._field == "seq"'
            f' and r.device =~ /{rx}/) |> keep(columns: ["_time", "device"])')


def rfc3339_to_unix(s: str) -> float:
    """'2026-12-08T10:00:00.123Z' (any number of fraction digits, or none) -> Unix seconds."""
    import calendar
    import time as _time
    s = s.strip().rstrip("Z")
    base, _, frac = s.partition(".")
    sec = calendar.timegm(_time.strptime(base, "%Y-%m-%dT%H:%M:%S"))
    return sec + (float("0." + frac) if frac else 0.0)


def parse_probe_csv(text: str) -> set[tuple[str, float]]:
    """{(device, ts rounded to ms)} from an un-annotated Flux CSV with _time and device columns
    (one header per table, tables separated by blank lines)."""
    out = set()
    cols = None
    for line in text.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 2:
            cols = None
            continue
        if "_time" in f and "device" in f:
            cols = (f.index("_time"), f.index("device"))
            continue
        if cols and len(f) > max(cols):
            out.add((f[cols[1]], round(rfc3339_to_unix(f[cols[0]]), 3)))
    return out


def delete_predicate() -> str:
    return f'_measurement="{MEASUREMENT}"'


def check_payload_shape(text: str) -> bool:
    """True if `text` parses as the firmware's array payload (used by the dry run)."""
    d = json.loads(text)
    return (isinstance(d.get("ts"), float) and isinstance(d.get("seq"), int)
            and d["n"] == d["ok"] and sum(k.startswith("t_") for k in d) == d["n"])
