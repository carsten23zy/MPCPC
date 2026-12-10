"""Build the 5 s block table from a raw export, with the versioned sensor offsets applied.

    python -m processing.blocks5s data/raw/excite1
    python -m processing.blocks5s data/raw/excite1 --offsets processing/sensor_offsets.toml

Reads data/raw/<name>/*.parquet (from export_raw.py) and writes
data/processed/<name>/blocks5s.parquet: one row per 5 s block on the epoch-aligned grid, columns
`<source>.<field>` (means) and `<source>.samples` (5 = complete for a 1 Hz source), and
`workload`. The temperature array has the firmware's own offsets undone and the offsets file's
values subtracted. blocks5s.json records the offsets version and the inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .proc_core import build_blocks, load_config, load_offsets

REPO = Path(__file__).resolve().parents[1]


def read_raw(folder: Path, cfg) -> dict[str, pd.DataFrame]:
    raw = {}
    for src in cfg.sources:
        f = folder / f"{src.file_stem}.parquet"
        if f.is_file():
            raw[src.name] = pd.read_parquet(f)
    return raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", help="a folder under data/raw")
    ap.add_argument("--config", default=str(REPO / "processing" / "sources.toml"))
    ap.add_argument("--offsets", help="offsets file (default: [blocks] offsets_file in the config)")
    ap.add_argument("--out", default=str(REPO / "data" / "processed"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    off_path = Path(args.offsets) if args.offsets else REPO / cfg.offsets_file
    offsets = load_offsets(off_path)
    raw_dir = Path(args.raw_dir)
    table = build_blocks(read_raw(raw_dir, cfg), cfg, offsets)
    out_dir = Path(args.out) / raw_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "blocks5s.parquet")
    n_cols = [c for c in table.columns if c.endswith(".samples")]
    info = {"raw_dir": str(raw_dir), "offsets_file": str(off_path), "offsets_version": offsets.version,
            "offsets": offsets.sensors, "blocks": len(table), "columns": len(table.columns),
            "complete_pct": {c[: -len(".samples")]: round(float((table[c] >= 5).mean() * 100), 2) for c in n_cols}}
    (out_dir / "blocks5s.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(table)} blocks x {len(table.columns)} columns -> {out_dir / 'blocks5s.parquet'}"
          f" (offsets v{offsets.version}, {len(offsets.sensors)} sensors)")
    if not offsets.sensors:
        print("WARNING: the offsets file has no sensors yet; the array is only firmware-offset-free")


if __name__ == "__main__":
    main()
