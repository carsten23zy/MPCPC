# Processing

Versioned scripts that turn the raw 1 Hz InfluxDB bucket into the dataset (design: "Bookkeeping",
"Sampling", "Data quality"). Raw data is never modified; every derived file can be rebuilt from
`data/raw`. Run from the repo root with a Python that has `processing/requirements.txt`
(the system Python on the workstation does).

| Step | Command | Output |
| --- | --- | --- |
| Export a time range, unmodified | `python -m processing.export_raw --start "2026-12-08 09:00" --stop "2026-12-08 12:30" --name excite1` | `data/raw/excite1/<measurement>.<device>.parquet`, `manifest.json` |
| 5 s blocks, sensor offsets applied | `python -m processing.blocks5s data/raw/excite1` | `data/processed/excite1/blocks5s.parquet`, `blocks5s.json` |
| Data-quality report | `python -m processing.quality data/raw/excite1 [--arrivals ...]` | printed table, `quality.csv`, `quality.txt` |

Times are UTC (or give an offset); `--last 30m` exports the last 30 minutes.

**Access.** InfluxDB is not exposed to the LAN, so queries go through `ssh opz3 influx query --raw`
(the hub's admin CLI config; no token on the workstation). With an SSH tunnel
(`ssh -N -L 8086:127.0.0.1:8086 opz3`), `--http` uses the HTTP API and the read-only token in
`INFLUX_TOKEN`. Queries are split into 2 h chunks (the hub has 64 MB of query memory).

**Sources** are listed in [`sources.toml`](sources.toml) with their topic, period and how their
`seq` behaves. Telegraf maps `cooling/<measurement>/<device>` to measurement and `device` tag and
stores the source `ts` as the point time, so the export is exactly what the publishers sent.

**5 s blocks.** Blocks sit on the epoch-aligned 5 s grid, like the hub's `agg5s` task. Each 1 Hz
sample is first snapped to its whole second: the ESP32 stamps whole seconds as x.999 or x.001, and
without snapping only 56% of the array's blocks were complete in a live test (100% with it).
Each source contributes `<source>.<field>` means and `<source>.samples`; `workload` is the active
workload block label.

**Sensor offsets** live in [`sensor_offsets.toml`](sensor_offsets.toml), written by the closed-box
test (`python -m commissioning.sensor_offsets`). Processing first undoes the offset the firmware
still applies (`off_<key>` in `cooling/sensors/meta`; the firmware's `cal` command saved some
before this pipeline existed), then subtracts the file's offsets. Clear the firmware offsets with
`cal clear` on the node console so raw and published readings agree.

**Data quality.** Lost messages and duplicates come from `seq` jumps for publishers whose `seq`
counts messages; `cooling/fans/state` repeats the last command's `seq`, and the weather and carbon
APIs are re-polled, so those use timestamps only. InfluxDB keeps only the source timestamp, so the
source-to-arrival clock offset needs an arrival log: `commissioning/dryrun.py` records one
(`arrivals.parquet`) while it runs.

Tests: `tests/test_proc_core.py` (synthetic data).
