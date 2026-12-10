"""Sampling-rate justification (design: "Time-series analysis", Sampling-rate justification).

    python -m analysis.sampling data/raw/excite1 data/raw/excite2 [--ext data/raw/passive-20261208]
    python -m analysis.sampling data/raw/commissioning/pilot-20261208-043312 data/raw/commissioning/power_map-20261208-031613

Welch PSD (Hann, 50% overlap, segments linearly detrended) of the 1 Hz die temperatures (HWiNFO
CPU package, NVML GPU die, GPU hotspot) and the eight offset-corrected air temperatures, averaged
over every gap-free stretch of every session given that is at least one segment long. Per signal:
the frequency below which 99% of the non-DC variance lies, the same with the sensor's white
noise floor (median PSD above 0.25 Hz) removed (meaningful for the air sensors; the die
sensors have no such floor), and the share of the signal's variance above the
0.1 Hz Nyquist frequency of the 5 s blocks. With --ext, the update period of the weather and
carbon APIs against the 5 min poll period.

Writes analysis/results/<name>/sampling.{png,pdf,csv,txt}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import AIR, DIE, LABEL, SERIES, TEXT2, dataset_name, load_raw, out_dir, save_fig, save_table, signals, _style
from .core import freq_at_fraction, longest_run, share_above, welch_psd, white_floor

NYQ_5S = 0.1
FLOOR_FROM = 0.25
POLL_S = 300


def stretches(x: np.ndarray, min_len: int) -> list[np.ndarray]:
    """Gap-free stretches of x at least min_len long."""
    ok = np.isfinite(x)
    out, i = [], 0
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= min_len:
            out.append(x[a:b])
    return out


def session_psd(df: pd.DataFrame, nperseg: int) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """{signal: (f, summed PSD x seconds, seconds)} so sessions can be pooled by length."""
    out = {}
    for c in df.columns:
        for seg in stretches(df[c].to_numpy(float), nperseg):
            if np.nanstd(seg) == 0:
                continue
            f, p = welch_psd(seg, 1.0, nperseg)
            if c in out:
                out[c] = (f, out[c][1] + p * len(seg), out[c][2] + len(seg))
            else:
                out[c] = (f, p * len(seg), len(seg))
    return out


def ext_periods(folder: Path) -> list[dict]:
    raw = load_raw(folder)
    rows = []
    for src, nominal in (("ext_weather", 900), ("ext_carbon", 1800)):
        if src not in raw:
            continue
        t = raw[src]["time"].drop_duplicates().sort_values()
        dt = t.diff().dt.total_seconds().dropna()
        rows.append({"source": src, "samples": len(t), "update_s": float(dt.median()) if len(dt) else np.nan,
                     "nominal_s": nominal, "poll_s": POLL_S,
                     "polls_per_update": float(dt.median() / POLL_S) if len(dt) else np.nan})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dirs", nargs="+")
    ap.add_argument("--nperseg", type=int, default=1024, help="Welch segment length in seconds (default 1024)")
    ap.add_argument("--ext", help="a passive-log export for the weather and carbon update periods")
    ap.add_argument("--name")
    args = ap.parse_args()
    folders = [Path(d) for d in args.raw_dirs]
    out = out_dir(dataset_name(folders, args.name))
    plt = _style()

    pooled: dict[str, list] = {}
    for d in folders:
        df = signals(load_raw(d), DIE, AIR)
        for c, (f, ps, n) in session_psd(df, args.nperseg).items():
            if c in pooled:
                pooled[c][1] += ps
                pooled[c][2] += n
            else:
                pooled[c] = [f, ps, n]
    if not pooled:
        raise SystemExit(f"no gap-free stretch of {args.nperseg} s in {args.raw_dirs}")
    rows, spectra = [], {}
    order = [c for c in list(DIE) + AIR if c in pooled]
    for c in order:
        f, ps, n = pooled[c]
        p = ps / n
        spectra[c] = (f, p)
        fl = white_floor(f, p, FLOOR_FROM)
        rows.append({"signal": c, "seconds": n, "var_c2": float(np.sum(p[1:]) * (f[1] - f[0])),
                     "f99_hz": freq_at_fraction(f, p, 0.99), "f99_signal_hz": freq_at_fraction(f, p, 0.99, fl),
                     "above_0.1hz_pct": 100 * share_above(f, p, NYQ_5S),
                     "above_0.1hz_signal_pct": 100 * share_above(f, p, NYQ_5S, fl),
                     "noise_floor_sd_c": float(np.sqrt(fl * 0.5))})
    tab = pd.DataFrame(rows)
    head = (f"Welch PSD, {args.nperseg} s segments, sessions: {', '.join(d.name for d in folders)}. "
            f"f99 = 99% of non-DC variance below; '_signal' = white floor (median PSD >= {FLOOR_FROM} Hz) removed; "
            f"5 s blocks keep everything below {NYQ_5S} Hz")
    lines = [save_table(tab, out / "sampling", head)]
    die = tab[tab["signal"].isin(list(DIE))]
    if len(die):
        for _, r in die.iterrows():
            lines.append(f"{r['signal']}: f99 {r['f99_hz']:.3f} Hz vs {NYQ_5S} Hz; {r['above_0.1hz_pct']:.1f}% of "
                         "its non-DC variance lies above the 5 s Nyquist frequency (die sensors have no white "
                         "floor: a flat PSD there is real fast package dynamics, which the 5 s mean low-passes "
                         "and no fan, with time constants of tens of seconds, can follow)")
    air = tab[tab["signal"].isin(AIR)]
    if len(air):
        lines.append(f"air temperatures: f99 {air['f99_signal_hz'].min():.4f}-{air['f99_signal_hz'].max():.4f} Hz "
                     f"once the sensor noise floor is removed; with it, up to {air['above_0.1hz_pct'].max():.0f}% "
                     "of their variance is above 0.1 Hz, and that part is sensor noise the block average removes")
    if args.ext:
        ext = pd.DataFrame(ext_periods(Path(args.ext)))
        if len(ext):
            lines.append(save_table(ext, out / "sampling_ext", f"External APIs ({Path(args.ext).name}): update "
                                    f"period of the data vs the {POLL_S} s poll", "{:.1f}"))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
    for ax, group, title in ((axes[0], list(DIE), "Die temperatures"), (axes[1], AIR, "Air temperatures")):
        for i, c in enumerate([c for c in group if c in spectra]):
            f, p = spectra[c]
            ax.loglog(f[1:], p[1:], color=SERIES[i % 8], lw=1.0, label=LABEL.get(c, c))
            r = tab[tab["signal"] == c].iloc[0]
            f99 = r["f99_hz"] if c in DIE else r["f99_signal_hz"]      # air: sensor noise floor removed
            if np.isfinite(f99):
                ax.axvline(f99, color=SERIES[i % 8], lw=0.7, ls=":")
        ax.axvline(NYQ_5S, color=TEXT2, lw=1.0, ls="--")
        ax.text(NYQ_5S, 0.98, " 0.1 Hz\n (5 s Nyquist)", color=TEXT2, fontsize=6, va="top",
                transform=ax.get_xaxis_transform())
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (°C²/Hz)")
        ax.set_title(f"{title}; dotted: 99% of variance below")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6, ncol=3 if len(group) > 4 else 2)
    fig.tight_layout()
    save_fig(fig, out / "sampling", plt)
    (out / "sampling_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
