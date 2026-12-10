"""Data quality per source (design: "Time-series analysis", Data quality).

    python -m analysis.quality data/raw/passive-20261208 [more raw folders] [--arrivals arrivals.parquet]

Per source and export (processing/quality.py does the counting): messages and rate, the share of
expected messages received, lost and duplicate messages and publisher restarts from the
sequence numbers, time gaps (> 2 periods) and the longest, the share of complete 5 s blocks, and,
with an arrival log from commissioning/dryrun.py, the source-to-arrival clock offset and p95
latency. The figure shows the received and complete-block shares and a coverage timeline (one bar
per stretch of data without a gap longer than two periods).

Writes analysis/results/<name>/quality.{png,pdf,csv,txt}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from processing.proc_core import load_config, parse_time, quality_table
from processing.quality import report

from .core import pool_quality
from .common import CONFIG, SERIES, TEXT2, dataset_name, load_raw, manifest, out_dir, save_fig, _style


def coverage(times: pd.Series, period_s: float) -> list[tuple[pd.Timestamp, pd.Timedelta]]:
    """(start, length) of each stretch without a gap longer than two periods."""
    t = times.sort_values().reset_index(drop=True)
    if t.empty:
        return []
    gap = t.diff().dt.total_seconds() > 2 * period_s
    out = []
    for _, g in t.groupby(gap.cumsum()):
        out.append((g.iloc[0], max(g.iloc[-1] - g.iloc[0], pd.Timedelta(seconds=period_s))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dirs", nargs="+")
    ap.add_argument("--arrivals", help="arrivals.parquet from commissioning/dryrun.py")
    ap.add_argument("--name")
    args = ap.parse_args()
    cfg = load_config(CONFIG)
    folders = [Path(d) for d in args.raw_dirs]
    out = out_dir(dataset_name(folders, args.name))
    plt = _style()
    arrivals = pd.read_parquet(args.arrivals) if args.arrivals else None

    tabs, texts, cov = [], [], {}
    for d in folders:
        rows = report(d, cfg, arrivals)
        texts.append(f"{d.name}\n{quality_table(rows)}")
        t = pd.DataFrame([q.row() for q in rows])
        t.insert(0, "export", d.name)
        tabs.append(t)
        raw = load_raw(d)
        man = manifest(d)
        t0 = pd.Timestamp(parse_time(man["start"]))
        for s in cfg.sources:
            if s.period_s > 0 and s.name in raw:
                times = raw[s.name]["time"]
                cov.setdefault(s.name, []).extend(coverage(times[times >= t0], s.period_s))
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(out / "quality.csv", index=False)
    (out / "quality.txt").write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    print("\n\n".join(texts))

    pooled = pool_quality(tab)
    order = [s.name for s in cfg.sources if s.name in pooled.index]
    pooled = pooled.loc[order]
    summary = pooled.rename_axis("source").reset_index()
    summary.to_csv(out / "quality_pooled.csv", index=False)
    print("\npooled over the exports:\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    y = np.arange(len(order))
    ax.barh(y - 0.2, pooled["received_pct"].clip(upper=110), height=0.4, color=SERIES[0], label="messages received")
    ax.barh(y + 0.2, pooled["complete_blocks_pct"].fillna(0), height=0.4, color=SERIES[2], label="complete 5 s blocks")
    ax.axvline(100, color=TEXT2, lw=0.8, ls=":")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("Share (%)")
    ax.set_title("(a) Completeness per source")
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(-0.05, -0.28), ncol=2)
    ax = axes[1]
    for i, s in enumerate(order):
        segs = cov.get(s, [])
        ax.broken_barh([(plt.matplotlib.dates.date2num(a), b / pd.Timedelta(days=1)) for a, b in segs], (i - 0.35, 0.7),
                       color=SERIES[i % 8])
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.xaxis_date()
    loc = plt.matplotlib.dates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.ConciseDateFormatter(loc))
    ax.set_xlabel("UTC")
    ax.set_title("(b) Coverage (breaks: gaps > 2 periods)")
    fig.tight_layout()
    save_fig(fig, out / "quality", plt)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
