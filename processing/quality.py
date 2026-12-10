"""Data-quality report per source for a raw export (design: "Data quality").

    python -m processing.quality data/raw/excite1
    python -m processing.quality data/raw/excite1 --arrivals data/raw/dryrun-20261208/arrivals.parquet

Per source: messages, rate, share of the expected messages received, lost / duplicate messages
and publisher restarts from sequence numbers, time gaps (> 2 periods) and the longest, the share
of complete 5 s blocks, and, when an arrival log is given (commissioning/dryrun.py records one),
the source-to-arrival clock offset (median) and p95 latency. InfluxDB stores only the source
timestamp, so the clock offset needs that log. Writes quality.csv and quality.txt next to the data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .proc_core import load_config, parse_time, quality, quality_table

REPO = Path(__file__).resolve().parents[1]


def report(raw_dir: Path, cfg, arrivals: pd.DataFrame | None = None) -> list:
    man = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    t0, t1 = parse_time(man["start"]), parse_time(man["stop"])
    rows = []
    for src in cfg.sources:
        if src.period_s == 0:
            continue                         # event topics: no expected rate
        f = raw_dir / f"{src.file_stem}.parquet"
        df = pd.read_parquet(f) if f.is_file() else None
        if df is not None and src.name == "sensors_meta":
            df = df[df["time"] >= pd.Timestamp(t0)]
        arr = None
        if arrivals is not None and not arrivals.empty:
            arr = arrivals[arrivals["topic"] == src.topic]
        a, b = t0, t1
        if src.name == "controller_state" and df is not None and not df.empty:
            # the controller publishes only while it runs (an evaluation trace, not the pre-cool
            # and settle before it): expect messages over its last run, not the whole export. A
            # short earlier start (the runner's start-up check) is separated by a long gap.
            ts = pd.to_datetime(df["time"], utc=True).sort_values().reset_index(drop=True)
            brk = ts.diff().dt.total_seconds() > 60 * src.period_s
            first = int(brk[brk].index.max()) if brk.any() else 0
            df = df[pd.to_datetime(df["time"], utc=True) >= ts.iloc[first]]
            a, b = ts.iloc[first].to_pydatetime(), (ts.iloc[-1] + pd.Timedelta(seconds=src.period_s)).to_pydatetime()
        rows.append(quality(src, df, a, b, cfg.block_s, arr))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("--arrivals", help="arrivals.parquet from commissioning/dryrun.py")
    ap.add_argument("--config", default=str(REPO / "processing" / "sources.toml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw_dir = Path(args.raw_dir)
    arrivals = pd.read_parquet(args.arrivals) if args.arrivals else None
    rows = report(raw_dir, cfg, arrivals)
    text = quality_table(rows)
    print(text)
    pd.DataFrame([q.row() for q in rows]).to_csv(raw_dir / "quality.csv", index=False)
    (raw_dir / "quality.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
