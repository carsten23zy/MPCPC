"""Export a time range of the raw 1 Hz bucket to Parquet, one file per source, unmodified.

    python -m processing.export_raw --start "2026-12-08 09:00" --stop "2026-12-08 12:30" --name excite1
    python -m processing.export_raw --last 30m                  # the last 30 minutes
    python -m processing.export_raw --start ... --stop ... --sources sensors_array,power_levoit

Times are UTC unless they carry an offset ("2026-12-08T10:00:00+00:00"); Unix seconds work too.
Writes data/raw/<name or range>/<measurement>.<device>.parquet (columns: time (UTC), seq, every
field) plus manifest.json (range, sources, row counts, query transport). data/raw is git-ignored;
the dataset is archived separately. Sources and transport: processing/sources.toml.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .influx_io import Influx
from .proc_core import ProcConfig, Source, chunks, flux_source, load_config, parse_time, range_tag

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "processing" / "sources.toml"
DEFAULT_OUT = REPO / "data" / "raw"


def parse_last(s: str) -> timedelta:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd])", s)
    if not m:
        raise argparse.ArgumentTypeError("use e.g. 90s, 30m, 3h, 2d")
    return timedelta(seconds=float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)])


def export_source(db: Influx, cfg: ProcConfig, src: Source, start: datetime, stop: datetime) -> pd.DataFrame:
    parts = [db.query(flux_source(cfg.bucket, src, a, b)) for a, b in chunks(start, stop, cfg.chunk_h)]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame({"time": pd.Series([], dtype="datetime64[ns, UTC]")})
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)


def export(cfg: ProcConfig, start: datetime, stop: datetime, out_dir: Path, names: list[str] | None = None,
           http: bool = False, log=print) -> dict[str, pd.DataFrame]:
    db = Influx(cfg, http=http)
    out_dir.mkdir(parents=True, exist_ok=True)
    result, counts = {}, {}
    for src in cfg.sources:
        if names and src.name not in names:
            continue
        t = time.monotonic()
        # sensors/meta every 60 s: reach back 10 min so the first array rows have their offsets
        s0 = start - timedelta(minutes=10) if src.name == "sensors_meta" else start
        df = export_source(db, cfg, src, s0, stop)
        df.to_parquet(out_dir / f"{src.file_stem}.parquet", index=False)
        result[src.name], counts[src.name] = df, len(df)
        log(f"  {src.name:18s} {len(df):7d} rows  {len(df.columns) - 1:3d} fields  ({time.monotonic() - t:.1f} s)")
    manifest = {"start": start.isoformat(), "stop": stop.isoformat(), "bucket": cfg.bucket,
                "transport": "http" if http else f"ssh {cfg.ssh_host}", "rows": counts,
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sources": {s.name: s.topic for s in cfg.sources if s.name in counts}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return result


def resolve_range(args) -> tuple[datetime, datetime]:
    if args.last:
        stop = datetime.now(timezone.utc)
        return stop - args.last, stop
    if not (args.start and args.stop):
        sys.exit("give --start and --stop, or --last")
    start, stop = parse_time(args.start), parse_time(args.stop)
    if stop <= start:
        sys.exit("--stop must be after --start")
    return start, stop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start")
    ap.add_argument("--stop")
    ap.add_argument("--last", type=parse_last, help="instead of --start/--stop, e.g. 30m")
    ap.add_argument("--name", help="output folder name under data/raw (default: the range)")
    ap.add_argument("--sources", help="comma-separated source names (default: all)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--http", action="store_true", help="query over HTTP (tunnel) instead of ssh")
    args = ap.parse_args()
    cfg = load_config(args.config)
    start, stop = resolve_range(args)
    out_dir = Path(args.out) / (args.name or range_tag(start, stop))
    print(f"exporting {start:%Y-%m-%d %H:%M:%S} - {stop:%Y-%m-%d %H:%M:%S} UTC to {out_dir}")
    export(cfg, start, stop, out_dir, args.sources.split(",") if args.sources else None, args.http)


if __name__ == "__main__":
    main()
