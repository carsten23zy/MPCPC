"""Unit tests for processing/proc_core.py on synthetic data (pytest or unittest)."""
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from processing.proc_core import (  # noqa: E402
    Offsets, Source, apply_offsets, block_means, build_blocks, complete_block_share, flux_source,
    load_config, load_offsets, offsets_toml, parse_annotated_csv, parse_time, quality, seq_stats,
    undo_firmware_offsets, workload_labels,
)

T0 = datetime(2026, 12, 8, 9, 0, 0, tzinfo=timezone.utc)
ARRAY = Source("sensors_array", "cooling/sensors/array", 1, "message", True)


def times(n, start=T0, step=1.0, jitter=None):
    t = pd.Timestamp(start).value / 1e9 + np.arange(n) * step
    if jitter is not None:
        t = t + jitter
    return pd.to_datetime(np.round(t * 1e9).astype("int64"), utc=True)


# Real `influx query --raw` output shape (two tables with different columns, as pivot gives).
ANNOTATED = """#group,false,false,false,false,false
#datatype,string,long,dateTime:RFC3339,double,double
#default,_result,,,,
,result,table,_time,seq,t_c0_48
,,0,2026-12-08T09:00:00.001Z,1,21.5
,,0,2026-12-08T09:00:01.001Z,2,21.625

#group,false,false,false,double,string
#datatype,string,long,dateTime:RFC3339,double,string
#default,_result,,,,
,result,table,_time,seq,label
,,1,2026-12-08T09:00:02.000Z,3,idle
"""


class ConfigTests(unittest.TestCase):
    def test_repo_sources_match_telegraf(self):
        cfg = load_config(ROOT / "processing" / "sources.toml")
        telegraf = (ROOT / "hub" / "config" / "telegraf" / "telegraf.conf").read_text(encoding="utf-8")
        for s in cfg.sources:
            self.assertIn(f'"cooling/{s.measurement}/#"', telegraf, s.topic)   # Telegraf stores it
        self.assertEqual(cfg.source("sensors_array").file_stem, "sensors.array")
        self.assertEqual(cfg.source("fans_state").seq, "command")   # plugin echoes the command seq
        self.assertEqual(cfg.block_s, 5)

    def test_repo_offsets_file_loads(self):
        off = load_offsets(ROOT / "processing" / "sensor_offsets.toml")
        self.assertIsInstance(off.version, int)

    def test_bad_topic(self):
        with self.assertRaises(ValueError):
            Source("x", "cooling/sensors", 1)

    def test_parse_time(self):
        self.assertEqual(parse_time("2026-12-08 09:00"), T0)
        self.assertEqual(parse_time("2026-12-08T09:00:00Z"), T0)
        self.assertEqual(parse_time(T0.timestamp()), T0)

    def test_flux_query(self):
        q = flux_source("raw", ARRAY, T0, T0.replace(hour=10))
        self.assertIn('r._measurement == "sensors" and r.device == "array"', q)
        self.assertIn("range(start: 2026-12-08T09:00:00.000000Z, stop: 2026-12-08T10:00:00.000000Z)", q)
        self.assertIn("pivot(", q)


class CsvTests(unittest.TestCase):
    def test_annotated_csv(self):
        df = parse_annotated_csv(ANNOTATED)
        self.assertEqual(list(df["seq"]), [1, 2, 3])
        self.assertAlmostEqual(df["t_c0_48"].iloc[1], 21.625)
        self.assertTrue(np.isnan(df["t_c0_48"].iloc[2]))
        self.assertEqual(df["label"].iloc[2], "idle")
        self.assertEqual(str(df["time"].dt.tz), "UTC")
        self.assertNotIn("table", df.columns)

    def test_empty_and_error(self):
        self.assertTrue(parse_annotated_csv("").empty)
        err = "#datatype,string,string\n#group,true,true\n#default,,\n,error,reference\n,bad query,123\n"
        with self.assertRaises(RuntimeError):
            parse_annotated_csv(err)


class OffsetTests(unittest.TestCase):
    def test_undo_firmware_then_apply_versioned(self):
        n = 130
        tt = times(n)
        true = 22.0 + 0.01 * np.arange(n)
        meta_t = times(3, step=60.0)
        fw_off = np.where(tt < meta_t[1], 0.3, -0.2)        # firmware offset changes at the 2nd meta
        array = pd.DataFrame({"time": tt, "seq": np.arange(1, n + 1), "t_amb": true + 0.5 + fw_off})
        meta = pd.DataFrame({"time": meta_t, "off_amb": [0.3, -0.2, -0.2]})
        raw = undo_firmware_offsets(array, meta)
        np.testing.assert_allclose(raw["t_amb"], true + 0.5)     # firmware offset gone
        out = apply_offsets(raw, Offsets(1, {"t_amb": 0.5, "t_missing": 1.0}))
        np.testing.assert_allclose(out["t_amb"], true)            # sensor's own offset removed

    def test_reading_before_first_meta_uses_first_meta(self):
        array = pd.DataFrame({"time": times(3), "t_a": [20.1, 20.1, 20.1]})
        meta = pd.DataFrame({"time": times(1, start=T0.replace(second=30)), "off_a": [0.1]})
        np.testing.assert_allclose(undo_firmware_offsets(array, meta)["t_a"], 20.0)

    def test_no_meta_no_change(self):
        array = pd.DataFrame({"time": times(3), "t_a": [20.0, 20.0, 20.0]})
        pd.testing.assert_frame_equal(undo_firmware_offsets(array, None), array)

    def test_offsets_file_round_trip(self):
        text = offsets_toml(3, "2026-12-08", "closed box", "09:00-09:30",
                            [{"field": "t_amb", "offset": 0.1234, "noise_sd": 0.05, "n": 1800}])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.toml"
            p.write_text(text, encoding="utf-8")
            off = load_offsets(p)
        self.assertEqual(off.version, 3)
        self.assertAlmostEqual(off.sensors["t_amb"], 0.1234)


class BlockTests(unittest.TestCase):
    def test_means_on_epoch_grid(self):
        df = pd.DataFrame({"time": times(20, start=T0.replace(second=2)), "seq": range(20),
                           "x": np.arange(20, dtype=float)})
        b = block_means(df, 5.0, snap_s=1.0)
        self.assertEqual(b.index[0], pd.Timestamp("2026-12-08 09:00:00", tz="UTC"))
        self.assertEqual(list(b["samples"]), [3, 5, 5, 5, 2])
        self.assertAlmostEqual(b["x"].iloc[1], 5.0)               # mean of 3..7
        self.assertNotIn("seq", b.columns)

    def test_jittered_whole_seconds_snap_into_full_blocks(self):
        # ESP32 stamps whole seconds as x.999 or x.001: without snapping blocks get 4 and 6
        jitter = np.where(np.arange(50) % 2 == 0, -0.001, 0.001)
        df = pd.DataFrame({"time": times(50, jitter=jitter), "x": 1.0})
        self.assertTrue((block_means(df, 5.0, snap_s=1.0)["samples"] == 5).all())
        self.assertFalse((block_means(df, 5.0)["samples"] == 5).all())

    def test_build_blocks_table(self):
        cfg = load_config(ROOT / "processing" / "sources.toml")
        n = 60
        raw = {
            "sensors_array": pd.DataFrame({"time": times(n), "seq": range(n), "n": 8, "t_amb": 21.0}),
            "sensors_meta": pd.DataFrame({"time": times(1), "off_amb": [0.25]}),
            "power_levoit": pd.DataFrame({"time": times(n), "seq": range(n), "p_w": 10.0}),
            "jobs_block": pd.DataFrame({"time": times(2, step=30.0), "label": ["furmark", "furmark"],
                                        "block_id": [7, 7], "start": [1, np.nan], "active": [1, 0]}),
        }
        t = build_blocks(raw, cfg, Offsets(2, {"t_amb": -0.5}))
        self.assertEqual(len(t), 12)
        self.assertAlmostEqual(t["sensors_array.t_amb"].iloc[0], 21.0 - 0.25 + 0.5)
        self.assertTrue((t["power_levoit.samples"] == 5).all())
        self.assertEqual(list(t["workload"].iloc[[0, 5, 6]]), ["furmark", "furmark", ""])
        self.assertEqual(t.attrs["offsets_version"], 2)

    def test_workload_labels_open_block(self):
        idx = pd.DatetimeIndex(times(4, step=5.0))
        ev = pd.DataFrame({"time": times(1, start=T0.replace(second=5)), "label": ["train"],
                           "block_id": [1], "start": [1], "active": [1]})
        self.assertEqual(list(workload_labels(ev, idx)), ["", "train", "train", "train"])


class QualityTests(unittest.TestCase):
    def test_seq_stats(self):
        self.assertEqual(seq_stats(pd.Series([1, 2, 3, 5, 6, 6, 7, 10])), (3, 1, 0))
        self.assertEqual(seq_stats(pd.Series([5000, 5001, 1, 2, 3])), (0, 0, 1))     # restart
        self.assertEqual(seq_stats(pd.Series([1])), (0, 0, 0))

    def test_complete_blocks(self):
        tt = pd.Series(times(100))
        self.assertEqual(complete_block_share(tt, T0, T0.replace(second=0, minute=1, hour=9), 1.0), 100.0)
        dropped = tt.drop(index=[12, 13, 51])         # 2 blocks lose samples out of 12 in the first minute
        share = complete_block_share(dropped.reset_index(drop=True), T0, T0.replace(minute=1), 1.0)
        self.assertAlmostEqual(share, 100 * 10 / 12)

    def test_quality_metrics(self):
        n = 600
        keep = np.ones(n, bool)
        keep[100:130] = False                         # a 30 s outage: 30 messages lost
        df = pd.DataFrame({"time": times(n)[keep], "seq": np.arange(1, n + 1)[keep]})
        t1 = T0.replace(minute=10)
        arr = pd.DataFrame({"ts": df["time"].astype("int64") / 1e9})
        arr["arrival"] = arr["ts"] + 0.040
        q = quality(ARRAY, df, T0, t1, 5.0, arr)
        self.assertEqual((q.messages, q.expected, q.seq_missing, q.seq_duplicates), (570, 600, 30, 0))
        self.assertEqual(q.time_gaps, 1)
        self.assertAlmostEqual(q.longest_gap_s, 31.0)
        self.assertAlmostEqual(q.received_pct, 95.0)
        self.assertAlmostEqual(q.complete_blocks_pct, 100 * 114 / 120)   # the gap spans 6 whole blocks
        self.assertAlmostEqual(q.clock_offset_ms, 40.0, places=3)

    def test_command_seq_not_counted(self):
        src = Source("fans_state", "cooling/fans/state", 1, "command", True)
        df = pd.DataFrame({"time": times(10), "seq": [4] * 10})   # same command seq every second
        q = quality(src, df, T0, T0.replace(second=10))
        self.assertEqual((q.seq_missing, q.seq_duplicates), (0, 0))

    def test_no_data(self):
        self.assertEqual(quality(ARRAY, None, T0, T0.replace(minute=1)).note, "no data")


if __name__ == "__main__":
    unittest.main()
