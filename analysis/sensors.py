"""Sensor characterisation (design: "Time-series analysis", Sensor characterisation).

    python -m analysis.sensors data/raw/commissioning/offsets-20261207-220356
    python -m analysis.sensors data/raw/commissioning/offsets-20261207-220356 --passive data/raw/passive-20261208

(a) each sensor's offset from the group median with its noise SD (closed-box test), against the
    0.125 C resolution; (b) each sensor minus the group median over the test; (c) the first-order
    time constant from the lag test (commissioning/results/sensor_lag.csv, written by
    `python -m commissioning.sensor_lag analyse ...`) against the 5 s sample period, if it has run;
    (d) appendix: the Allan deviation of one sensor (default t_amb) over the quietest hour of the
    passive log (--passive), or of the closed-box test if none is given.

Writes analysis/results/sensors/sensors.{png,pdf}, offsets.{csv,txt}, allan.csv, lag.csv (if any).
Raw sensor names (t_c<ch>_<addr>) are mapped to the final names from the channels and addresses
in processing/sensor_offsets.toml.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from commissioning.comm_core import drift, offsets_noise
from processing.proc_core import undo_firmware_offsets

from .common import (REPO, rename_map, SERIES, TEXT2, array_corrected, load_raw, markers, out_dir, save_fig, save_table,
                     _style)
from .core import allan_deviation, to_grid

OFFSETS_TOML = REPO / "processing" / "sensor_offsets.toml"
LAG_CSV = REPO / "commissioning" / "results" / "sensor_lag.csv"
RESOLUTION = 0.125


def box_window(folder: Path, raw, settle_min: float) -> pd.DataFrame:
    mk = markers(folder)
    arr = undo_firmware_offsets(raw["sensors_array"], raw.get("sensors_meta"))
    if mk:
        t0 = pd.Timestamp(mk[0]["ts"] + settle_min * 60, unit="s", tz="UTC")
        t1 = pd.Timestamp(next(m["ts"] for m in mk if m["mode"] == "end"), unit="s", tz="UTC")
        arr = arr[(arr["time"] >= t0) & (arr["time"] < t1)]
    arr = arr.rename(columns=rename_map(list(arr.columns)))
    return arr.reset_index(drop=True)


def quiet_hour(passive: Path, sensor: str) -> tuple[pd.Series, str]:
    """The hour of the passive log where the sensor is steadiest (smallest range of its 1 min
    mean) and the workstation's wall power varies least; 1 Hz, offset-corrected."""
    raw = load_raw(passive)
    arr = array_corrected(raw)
    if arr is None or sensor not in arr:
        raise SystemExit(f"no {sensor} in {passive}")
    x = to_grid(arr, [sensor], 1.0, 5.0)[sensor]
    smooth = x.rolling(60, min_periods=50).mean()
    rng = smooth.rolling(3600, min_periods=3500).max() - smooth.rolling(3600, min_periods=3500).min()
    score = rng
    if "power_workstation" in raw:
        p = to_grid(raw["power_workstation"], ["p_w"], 1.0, 5.0)["p_w"].reindex(x.index)
        score = rng + p.rolling(3600, min_periods=3000).std() / 100.0     # 100 W SD ~ 1 C range
    full = x.notna().rolling(3600).sum() == 3600
    score = score[full]
    if score.dropna().empty:
        raise SystemExit("no complete hour in the passive log")
    end = score.idxmin()
    seg = x.loc[end - pd.Timedelta(seconds=3599): end]
    return seg, f"{passive.name}, {seg.index[0]:%d %b %H:%M}-{seg.index[-1]:%H:%M} UTC"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("offsets_dir", help="the closed-box run, e.g. data/raw/commissioning/offsets-20261207-220356")
    ap.add_argument("--passive", help="a passive-log export for the Allan deviation's quiet hour")
    ap.add_argument("--sensor", default="t_amb", help="sensor for the Allan deviation (default t_amb)")
    ap.add_argument("--settle-min", type=float, default=10.0, help="minutes dropped at the start of the box test")
    ap.add_argument("--lag", default=str(LAG_CSV))
    ap.add_argument("--name", default="sensors")
    args = ap.parse_args()
    folder = Path(args.offsets_dir)
    out = out_dir(args.name)
    plt = _style()

    raw = load_raw(folder)
    box = box_window(folder, raw, args.settle_min)
    fields = sorted(c for c in box.columns if c.startswith("t_"))
    tab = offsets_noise(box, fields)
    tab["noise_5s"] = tab["noise_sd"] / np.sqrt(5)
    span = (box["time"].iloc[-1] - box["time"].iloc[0]).total_seconds()
    head = (f"Closed-box test {folder.name}: {span / 60:.0f} min from {box['time'].iloc[0]:%d %b %H:%M} UTC; "
            f"room drift {drift(box, fields):.2f} C cancels in the offsets (relative to the group median)")
    lines = [save_table(tab, out / "offsets", head, "{:.4f}")]
    lines.append(f"offsets {tab['offset'].min():+.2f} to {tab['offset'].max():+.2f} C, noise SD "
                 f"{tab['noise_sd'].min():.3f}-{tab['noise_sd'].max():.3f} C (resolution {RESOLUTION} C; "
                 f"/sqrt(5) = {tab['noise_5s'].max():.3f} C or less in a 5 s block)")

    # lag test
    lag = None
    if Path(args.lag).is_file():
        lag = pd.read_csv(args.lag)
        lag = lag[lag.get("ok", True).astype(bool)] if "ok" in lag else lag
        if not lag.empty:
            summ = lag.groupby("sensor").agg(tau_median_s=("tau_s", "median"), tau_min_s=("tau_s", "min"),
                                             tau_max_s=("tau_s", "max"), releases=("tau_s", "size"),
                                             levoit=("levoit", "first")).reset_index()
            lines.append(save_table(summ, out / "lag", "Sensor lag (first-order fits, commissioning.sensor_lag)", "{:.1f}"))
    if lag is None or lag.empty:
        lines.append(f"lag: no fitted releases in {args.lag} yet (run commissioning.sensor_lag analyse); panel left empty")

    # Allan deviation
    if args.passive:
        seg, where = quiet_hour(Path(args.passive), args.sensor)
    else:
        name = args.sensor
        g = to_grid(box, [name], 1.0, 5.0)[name]
        seg, where = g.dropna(), f"closed-box test {folder.name}"
    taus, adev, _ = allan_deviation(seg.to_numpy(), 1.0)
    pd.DataFrame({"tau_s": taus, "adev_c": adev}).to_csv(out / "allan.csv", index=False)
    imin = int(np.argmin(adev))
    lines.append(f"Allan deviation of {args.sensor} over {where}: {adev[0]:.3f} C at 1 s, "
                 f"{np.interp(5, taus, adev):.3f} C at 5 s, minimum {adev[imin]:.4f} C at {taus[imin]:.0f} s "
                 "(averaging helps up to there; the 5 s block sits on the white-noise slope)")

    # figure
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.1, 1.3, 1.3, 1.15]})
    ax = axes[0]
    names = [f[2:] for f in tab["field"]]
    y = np.arange(len(names))
    ax.errorbar(tab["offset"], y, xerr=tab["noise_sd"], fmt="o", color=SERIES[0], ms=3.5, capsize=2, lw=1)
    ax.axvline(0, color=TEXT2, lw=0.8)
    for s in (-RESOLUTION, RESOLUTION):
        ax.axvline(s, color=TEXT2, lw=0.8, ls=":")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Offset ± noise SD (°C)")
    ax.set_title("(a) Offsets, closed box")
    ax = axes[1]
    med = box[fields].median(axis=1)
    tmin = (box["time"] - box["time"].iloc[0]).dt.total_seconds() / 60
    for i, f in enumerate(fields):
        ax.plot(tmin, (box[f] - med).rolling(30, center=True, min_periods=10).mean(), color=SERIES[i % 8],
                lw=0.9, label=f[2:])
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Sensor − median (°C)")
    ax.set_title("(b) Deviation from the group, 30 s mean")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=6, handlelength=1)
    ax = axes[2]
    ax.axhline(5, color=TEXT2, lw=0.8, ls=":")
    ax.text(0.5, 5, "5 s sample", color=TEXT2, fontsize=6, va="bottom", ha="center", transform=ax.get_yaxis_transform())
    if lag is not None and not lag.empty:
        ticks = []
        for i, (s, g) in enumerate(lag.groupby("sensor")):
            ax.plot(np.full(len(g), i), g["tau_s"], "o", color=SERIES[i % 8], ms=3.5)
            ticks.append(s)
            ax.text(i, float(g["tau_s"].max()) + 4, "Levoit\nstream" if float(g["levoit"].max()) > 0 else "still air",
                    fontsize=6, color=TEXT2, ha="center", va="bottom")
        ax.set_xticks(range(len(ticks)), ticks, fontsize=7)
        ax.set_xlim(-0.45, len(ticks) - 0.55)
        ax.set_ylim(0, 130)
    else:
        ax.text(0.5, 0.6, "lag test\npending", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_ylim(0, 60)
    ax.set_ylabel("First-order τ (s)")
    ax.set_title("(c) Sensor lag")
    ax = axes[3]
    ax.loglog(taus, adev, color=SERIES[0], marker="o", ms=2)
    ax.loglog(taus, adev[0] * taus ** -0.5, color=TEXT2, lw=0.8, ls=":", label="τ$^{-1/2}$")
    ax.axvline(5, color=TEXT2, lw=0.8, ls="--")
    ax.set_xlabel("Averaging time τ (s)")
    ax.set_ylabel("Allan deviation (°C)")
    ax.set_title(f"(d) Allan deviation, {args.sensor[2:]}")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save_fig(fig, out / "sensors", plt)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
