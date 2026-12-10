"""Unit tests for workstation/telemetry/hwinfo_core.py (stdlib unittest: `python -m unittest discover tests`).

tests/data/hwinfo_sample.csv is the header and first two rows of a real HWiNFO 8.54 log from the
workstation (cp1252, 532 columns), so the repo config is checked against the real column names.
"""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workstation" / "telemetry"))
from hwinfo_core import (  # noqa: E402
    ColumnMap, HwinfoConfig, LineBuffer, Row, check_field_name, column_keys, hwinfo_payload,
    load_config, nvml_payload, parse_row, parse_timestamp, parse_value, split_line,
)

SAMPLE = ROOT / "tests" / "data" / "hwinfo_sample.csv"
REPO_CONFIG = ROOT / "workstation" / "config" / "telemetry.toml"


def sample_lines() -> list[str]:
    return SAMPLE.read_bytes().decode("cp1252").splitlines()


def cfg(fields: dict[str, str]) -> HwinfoConfig:
    return HwinfoConfig(log_dir=".", fields=fields)


class ParsingTests(unittest.TestCase):
    def test_split_drops_trailing_comma(self):
        self.assertEqual(split_line('Date,Time,"A [W]","B [°C]",'), ["Date", "Time", "A [W]", "B [°C]"])

    def test_duplicate_columns_get_occurrence_keys(self):
        self.assertEqual(column_keys(["x", "y", "x", "x"]), ["x", "y", "x#2", "x#3"])

    def test_values(self):
        self.assertEqual(parse_value("Yes"), 1.0)
        self.assertEqual(parse_value("No"), 0.0)
        self.assertEqual(parse_value("41.5"), 41.5)
        self.assertIsNone(parse_value(""))
        self.assertIsNone(parse_value("n/a"))
        self.assertIsNone(parse_value("nan"))

    def test_timestamp_is_local_time(self):
        ts = parse_timestamp("3.12.2026", "0:43:16.038", "%d.%m.%Y", "%H:%M:%S.%f")
        expected = time.mktime((2026, 12, 3, 0, 43, 16, 0, 0, -1)) + 0.038
        self.assertAlmostEqual(ts, expected, places=6)

    def test_non_dates_are_not_rows(self):
        self.assertIsNone(parse_timestamp("Date", "Time", "%d.%m.%Y", "%H:%M:%S.%f"))
        c = cfg({"a": "A"})
        cmap = ColumnMap.build(["Date", "Time", "A"], c.fields)
        self.assertIsNone(parse_row('Date,Time,"A",', cmap, c))               # repeated header
        self.assertIsNone(parse_row(',,"System: ASUS",', cmap, c))            # group-name footer
        self.assertIsNone(parse_row("", cmap, c))

    def test_row_with_occurrence_and_missing(self):
        header = ["Date", "Time", "T [°C]", "P [W]", "T [°C]", "Flag [Yes/No]"]
        c = cfg({"t1": "T [°C]", "t1b": "T [°C]#1", "t2": "T [°C]#2", "p": "P [W]",
                 "f": "Flag [Yes/No]", "gone": "Nope [W]"})
        cmap = ColumnMap.build(header, c.fields)
        self.assertEqual(cmap.missing, {"gone": "Nope [W]"})
        row = parse_row("3.12.2026,10:00:00.500,40.5,,55,Yes,", cmap, c)
        self.assertEqual(row.values, {"t1": 40.5, "t1b": 40.5, "t2": 55.0, "f": 1.0})  # empty P skipped

    def test_payload_keeps_ints_and_rounds(self):
        m = hwinfo_payload(Row(1792805616.12345, {"rpm": 812.0, "t": 41.23456}), 3)
        self.assertEqual(m, {"ts": 1792805616.123, "seq": 3, "rpm": 812, "t": 41.235})
        self.assertIsInstance(m["rpm"], int)

    def test_field_names(self):
        check_field_name("t_cpu_pkg")
        for bad in ("", "1x", "t-cpu", "ts", "mode"):
            with self.assertRaises(ValueError):
                check_field_name(bad)


class LineBufferTests(unittest.TestCase):
    def test_partial_lines_are_held_back(self):
        b = LineBuffer()
        self.assertEqual(b.feed(b"a,1,\r\nb,"), ["a,1,"])
        self.assertEqual(b.feed(b"2,\r\n"), ["b,2,"])
        self.assertEqual(b.feed(b"\xb0C"), [])
        self.assertEqual(b.feed(b"\n"), ["°C"])


class NvmlPayloadTests(unittest.TestCase):
    def test_reason_bits(self):
        m = nvml_payload(10.0, 1, {"p_gpu_w": 312.4567, "t_gpu": 61, "duty_gpu_fan": None,
                                   "reasons": 0x4 | 0x40})
        self.assertEqual(m["p_gpu_w"], 312.457)
        self.assertNotIn("duty_gpu_fan", m)
        self.assertNotIn("reasons", m)
        self.assertEqual(m["thr_mask"], 0x44)
        self.assertEqual((m["thr_sw_power"], m["thr_hw_thermal"], m["thr_idle"]), (1, 1, 0))


class RepoConfigTests(unittest.TestCase):
    """The committed config must resolve every field against the real HWiNFO header."""

    def test_all_fields_map_on_real_log(self):
        c = load_config(REPO_CONFIG)
        lines = sample_lines()
        cmap = ColumnMap.build(split_line(lines[0]), c.hwinfo.fields)
        self.assertEqual(cmap.missing, {})
        self.assertEqual(len(cmap.index), len(c.hwinfo.fields))

    def test_real_rows_parse(self):
        c = load_config(REPO_CONFIG)
        lines = sample_lines()
        cmap = ColumnMap.build(split_line(lines[0]), c.hwinfo.fields)
        rows = [parse_row(ln, cmap, c.hwinfo) for ln in lines[1:]]
        self.assertEqual(len(rows), 2)
        r = rows[0]
        self.assertGreater(rows[1].ts, r.ts)
        self.assertTrue(20 < r.values["t_cpu_pkg"] < 110)
        self.assertTrue(0 < r.values["p_cpu_pkg_w"] < 300)
        self.assertTrue(20 < r.values["t_gpu"] < 100)
        self.assertIn(r.values["thr_cpu_pkg_thermal"], (0.0, 1.0))
        # The three "CPU Package [°C]" columns are distinct sensors: #1 is the one mapped.
        keys = column_keys(split_line(lines[0]))
        self.assertIn("CPU Package [°C]#3", keys)


if __name__ == "__main__":
    unittest.main()
