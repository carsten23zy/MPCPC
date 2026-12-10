"""Loading raw exports and writing figures and tables for the Component 1 analysis scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation.figures import GRID, SERIES, TEXT, TEXT2, _style  # noqa: E402,F401  (the repo's plot style)
from processing.proc_core import apply_offsets, load_config, load_offsets, undo_firmware_offsets  # noqa: E402

from .core import to_grid  # noqa: E402

RESULTS = REPO / "analysis" / "results"
CONFIG = REPO / "processing" / "sources.toml"

# Signals used across the analyses: name -> (source, field). Die temperatures come from HWiNFO
# (CPU package) and NVML (GPU); the array is offset-corrected like the 5 s blocks.
DIE = {"t_cpu_pkg": ("ws_hwinfo", "t_cpu_pkg"), "t_gpu": ("ws_nvml", "t_gpu"),
       "t_gpu_hotspot": ("ws_hwinfo", "t_gpu_hotspot")}
AIR = ["t_amb", "t_lev_out", "t_cpu_front", "t_cpu_back", "t_gpu_front", "t_gpu_back", "t_top_front", "t_top_back"]
POWER = {"p_cpu": ("ws_hwinfo", "p_cpu_pkg_w"), "p_gpu": ("ws_nvml", "p_gpu_w"), "p_wall": ("power_workstation", "p_w")}
ACTUATORS = {"levoit": ("levoit_state", "level"), "fan_chassis": ("fans_state", "chassis"),
             "fan_cpu": ("fans_state", "cpu"), "fan_gpu": ("fans_state", "gpu")}
FANS_RPM = {"rpm_chassis": ("ws_hwinfo", "rpm_chassis"), "rpm_cpu_fan": ("ws_hwinfo", "rpm_cpu_fan"),
            "rpm_gpu_fan": ("ws_hwinfo", "rpm_gpu_fan")}
LABEL = {"t_cpu_pkg": "CPU package", "t_gpu": "GPU die", "t_gpu_hotspot": "GPU hotspot",
         "t_amb": "Room (amb)", "t_lev_out": "Levoit outlet", "t_cpu_front": "CPU intake, front",
         "t_cpu_back": "CPU intake, back", "t_gpu_front": "GPU intake, front", "t_gpu_back": "GPU intake, back",
         "t_top_front": "Exhaust, front", "t_top_back": "Exhaust, back", "p_cpu": "CPU power",
         "p_gpu": "GPU power", "p_wall": "Wall power", "levoit": "Levoit level", "fan_chassis": "Chassis fan offset",
         "fan_cpu": "CPU-cooler fan offset", "fan_gpu": "GPU fan offset"}


def load_raw(folder: str | Path) -> dict[str, pd.DataFrame]:
    """Every exported source of a raw folder ({source name: DataFrame}), empty ones left out."""
    folder = Path(folder)
    cfg = load_config(CONFIG)
    raw = {}
    for s in cfg.sources:
        f = folder / f"{s.file_stem}.parquet"
        if f.is_file():
            df = pd.read_parquet(f)
            if not df.empty:
                df["time"] = pd.to_datetime(df["time"], utc=True)
                raw[s.name] = df.sort_values("time").reset_index(drop=True)
    return raw


def manifest(folder: str | Path) -> dict:
    f = Path(folder) / "manifest.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def markers(folder: str | Path) -> list[dict]:
    f = Path(folder) / "markers.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []


def rename_map(fields) -> dict[str, str]:
    """t_c<ch>_<addr hex> (the node's names before `tname`) -> final name, from the channel and
    address recorded per sensor in the offsets file."""
    import tomllib
    cfg = load_config(CONFIG)
    f = REPO / cfg.offsets_file
    if not f.is_file():
        return {}
    sensors = tomllib.loads(f.read_text(encoding="utf-8")).get("sensors", {})
    return {f"t_c{int(v['ch'])}_{int(v['addr']):x}": k for k, v in sensors.items()
            if "ch" in v and "addr" in v and f"t_c{int(v['ch'])}_{int(v['addr']):x}" in fields}


def merge_renamed(arr: pd.DataFrame) -> pd.DataFrame:
    """One column per sensor across a rename: rows logged under the raw name fill the final name."""
    arr = arr.copy()
    for old, new in rename_map(list(arr.columns)).items():
        arr[new] = arr[new].fillna(arr[old]) if new in arr else arr[old]
        arr = arr.drop(columns=old)
    return arr


def array_corrected(raw: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """The temperature array as the 5 s blocks see it (firmware offsets undone, sensors renamed
    before 8 Dec merged into their final names, versioned offsets applied)."""
    if "sensors_array" not in raw:
        return None
    cfg = load_config(CONFIG)
    arr = merge_renamed(undo_firmware_offsets(raw["sensors_array"], raw.get("sensors_meta")))
    return apply_offsets(arr, load_offsets(REPO / cfg.offsets_file))


def signals(raw: dict[str, pd.DataFrame], spec: dict[str, tuple[str, str]], air: list[str] | None = None,
            period_s: float = 1.0, max_gap_s: float = 5.0) -> pd.DataFrame:
    """Named signals on one regular grid (inner range of the sources present)."""
    parts = []
    by_src: dict[str, dict[str, str]] = {}
    for name, (src, fld) in spec.items():
        if src in raw and fld in raw[src].columns:
            by_src.setdefault(src, {})[fld] = name
    for src, m in by_src.items():
        g = to_grid(raw[src], list(m), period_s, max_gap_s)
        parts.append(g.rename(columns=m))
    if air:
        arr = array_corrected(raw)
        if arr is not None:
            parts.append(to_grid(arr, [a for a in air if a in arr.columns], period_s, max_gap_s))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, axis=1).sort_index()
    return df.dropna(axis=1, how="all")


def out_dir(name: str) -> Path:
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, path: Path, plt) -> None:
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def save_table(df: pd.DataFrame, path: Path, header: str = "", floatfmt: str = "{:.3g}") -> str:
    """CSV for later use, plus a fixed-width text version (printed and returned)."""
    df.to_csv(path.with_suffix(".csv"), index=False)
    text = (header + "\n" if header else "") + df.to_string(index=False, float_format=lambda v: floatfmt.format(v))
    path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return text


def dataset_name(folders: list[Path], name: str | None) -> str:
    if name:
        return name
    return folders[0].name if len(folders) == 1 else f"{folders[0].name}+{len(folders) - 1}"
