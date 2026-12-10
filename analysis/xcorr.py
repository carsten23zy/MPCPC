"""Cross-correlation and lag (design: "Time-series analysis", Cross-correlation and lag).

    python -m analysis.xcorr data/raw/excite1 data/raw/excite2 [--max-lag 600] [--name excitation]

On the 5 s block grid (--dt; the sampling analysis shows it keeps what the actuators can move, and
per-lag SNR is far better than at 1 Hz), for every input (CPU package power, GPU power, Levoit level, and the chassis, CPU-cooler and GPU
fan offsets) and every temperature (CPU package, GPU die, the eight offset-corrected air sensors):
both signals linearly detrended per session, then the cross-correlation r(k) = corr(x_t, y_t+k)
(k > 0: the input leads), raw and prewhitened (Box-Jenkins: an AR model of the input, order by
AIC, filters both signals, so a correlated input does not smear the peak). Sessions are pooled by
sample count. Per pair: the peak lag and r, the simultaneous 95% white-noise band over all lags
(Bonferroni; the pointwise 1.96/sqrt(n) band is crossed by chance with hundreds of lags), the
transport delay (first lag outside that band) and a time constant (63% rise of the cumulative prewhitened CCF, which is
the step response when the input is white, minus the delay). An input that is constant in every
session (fans on Stock) is reported and skipped.

The two-halves check: does GPU power reach the CPU-side intakes, and with what delay?

Writes analysis/results/<name>/xcorr.{png,pdf,csv,txt}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (ACTUATORS, AIR, LABEL, POWER, SERIES, TEXT, TEXT2, dataset_name, load_raw, out_dir,
                     save_fig, save_table, signals, _style)
from .core import CcfSummary, ar_filter, ar_fit, ccf, ccf_summary, detrend_linear

INPUTS = {"p_cpu": POWER["p_cpu"], "p_gpu": POWER["p_gpu"], **ACTUATORS}
OUT_DIE = {"t_cpu_pkg": ("ws_hwinfo", "t_cpu_pkg"), "t_gpu": ("ws_nvml", "t_gpu")}
OUTPUTS = list(OUT_DIE) + AIR
SHOWN = [("p_gpu", "t_gpu"), ("p_cpu", "t_cpu_pkg"), ("p_gpu", "t_gpu_front"), ("p_gpu", "t_cpu_front"),
         ("p_gpu", "t_top_back"), ("levoit", "t_gpu_front"), ("levoit", "t_gpu"), ("fan_gpu", "t_gpu"),
         ("fan_chassis", "t_cpu_pkg")]


def session_frames(folders: list[Path], dt: float) -> list[pd.DataFrame]:
    frames = []
    for d in folders:
        df = signals(load_raw(d), {**INPUTS, **OUT_DIE}, AIR, period_s=dt, max_gap_s=5 * dt)
        if len(df):
            frames.append(df)
    return frames


def pooled_ccf(frames: list[pd.DataFrame], x: str, y: str, max_lag: int, prewhiten: bool,
               ar_order: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(lags, r, n, AR order) pooled over sessions by sample count."""
    acc, n_tot, order = None, 0, 0
    lags = np.arange(-max_lag, max_lag + 1)
    for df in frames:
        if x not in df or y not in df:
            continue
        xs, ys = df[x].to_numpy(float), df[y].to_numpy(float)
        if np.nanstd(xs) == 0 or np.nanstd(ys) == 0 or np.isfinite(xs).sum() < 4 * max_lag // 2:
            continue
        xs, ys = detrend_linear(xs), detrend_linear(ys)
        if prewhiten:
            a = ar_fit(np.nan_to_num(xs), ar_order)
            order = max(order, len(a))
            xs, ys = ar_filter(xs, a), ar_filter(ys, a)
        lags, r, n = ccf(xs, ys, max_lag)
        if n < 3 or not np.isfinite(r).any():
            continue
        acc = r * n if acc is None else acc + np.nan_to_num(r) * n
        n_tot += n
    if acc is None:
        return lags, np.full(len(lags), np.nan), 0, order
    return lags, acc / n_tot, n_tot, order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dirs", nargs="+")
    ap.add_argument("--max-lag", type=float, default=600.0, help="largest lag in seconds (default 600)")
    ap.add_argument("--dt", type=float, default=5.0,
                    help="grid period in seconds (default 5: the block means the model uses; 1 = raw rate)")
    ap.add_argument("--ar-order", type=int, default=10, help="largest AR order for prewhitening")
    ap.add_argument("--name")
    args = ap.parse_args()
    folders = [Path(d) for d in args.raw_dirs]
    out = out_dir(dataset_name(folders, args.name))
    plt = _style()
    frames = session_frames(folders, args.dt)
    if not frames:
        raise SystemExit("no data")
    max_lag = int(args.max_lag / args.dt)

    rows, curves, constant = [], {}, []
    for x in INPUTS:
        if not any(x in f and np.nanstd(f[x]) > 0 for f in frames):
            constant.append(x)
            continue
        for y in OUTPUTS:
            lags, r_raw, n, _ = pooled_ccf(frames, x, y, max_lag, False, args.ar_order)
            if n == 0:
                continue
            _, r_pw, n_pw, order = pooled_ccf(frames, x, y, max_lag, True, args.ar_order)
            s_raw = ccf_summary(lags, r_raw, n, args.dt)
            s_pw = ccf_summary(lags, r_pw, n_pw, args.dt)
            curves[(x, y)] = (lags * args.dt, r_raw, r_pw, s_pw)
            rows.append({"input": x, "output": y, "n": n, "raw_peak_lag_s": s_raw.peak_lag_s, "raw_peak_r": s_raw.peak_r,
                         "pw_peak_lag_s": s_pw.peak_lag_s, "pw_peak_r": s_pw.peak_r, "band_sim": s_pw.band_sim,
                         "significant": s_pw.significant, "delay_s": s_pw.delay_s, "tau_s": s_pw.tau_s,
                         "ar_order": order})
    tab = pd.DataFrame(rows)
    head = (f"Cross-correlation, sessions {', '.join(d.name for d in folders)}; grid {args.dt:g} s, lags 0-"
            f"{args.max_lag:g} s, linear detrend per session; pw = prewhitened by an AR model of the input")
    lines = [save_table(tab, out / "xcorr", head)]
    if constant:
        lines.append("constant in every session, skipped: " + ", ".join(constant))
    for x, y in (("p_gpu", "t_cpu_front"), ("p_gpu", "t_cpu_back"), ("p_gpu", "t_gpu_front")):
        r = tab[(tab["input"] == x) & (tab["output"] == y)]
        if len(r):
            r = r.iloc[0]
            lines.append(f"two halves: {x} -> {y}: prewhitened peak r {r['pw_peak_r']:+.3f} at {r['pw_peak_lag_s']:.0f} s "
                         f"(simultaneous band {r['band_sim']:.3f}), raw peak r {r['raw_peak_r']:+.2f} at {r['raw_peak_lag_s']:.0f} s"
                         + (f", delay {r['delay_s']:.0f} s, tau {r['tau_s']:.0f} s" if r["significant"] else ", not significant"))

    # figure: (a) heat map of the raw peak r, annotated with its lag; (b) selected prewhitened CCFs
    ins = [i for i in INPUTS if i in set(tab["input"])]
    outs = [o for o in OUTPUTS if o in set(tab["output"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.3, 0.8]})
    ax = axes[0]
    M = np.full((len(ins), len(outs)), np.nan)
    L = np.full_like(M, np.nan)
    for _, r in tab.iterrows():
        M[ins.index(r["input"]), outs.index(r["output"])] = r["raw_peak_r"]
        L[ins.index(r["input"]), outs.index(r["output"])] = r["raw_peak_lag_s"]
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(ins)):
        for j in range(len(outs)):
            if np.isfinite(L[i, j]):
                edge = L[i, j] >= args.max_lag - args.dt / 2          # peak at the search edge: no peak inside
                ax.text(j, i, "–" if edge else f"{L[i, j]:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(M[i, j]) > 0.6 else TEXT)
    ax.set_xticks(range(len(outs)), [o[2:] for o in outs], rotation=60, ha="right")
    ax.set_yticks(range(len(ins)), [LABEL.get(i, i) for i in ins])
    ax.grid(False)
    ax.set_title(f"(a) Raw peak r; lag (s), –: none within {args.max_lag:g} s", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax = axes[1]
    k = 0
    for x, y in SHOWN:
        if (x, y) not in curves:
            continue
        lag_s, _, r_pw, s = curves[(x, y)]
        pos = (lag_s >= 0) & (lag_s <= 300)
        ax.plot(lag_s[pos], r_pw[pos], color=SERIES[k % 8], lw=1.0, ls="-" if k < 8 else "--", alpha=0.45 if (x, y) in SHOWN[:2] else 1.0, label=f"{x} → {y[2:]}")
        k += 1
    if curves:
        band = next(iter(curves.values()))[3].band_sim
        ax.axhspan(-band, band, color=TEXT2, alpha=0.15, lw=0)
    # the same-chip paths peak far above the cross-paths at lag 0: clip the axis and print their peaks
    top = 0.36
    off = [f"{x} → {y[2:]} {curves[(x, y)][2][curves[(x, y)][0] >= 0].max():.2f}" for x, y in SHOWN
           if (x, y) in curves and curves[(x, y)][2][curves[(x, y)][0] >= 0].max() > top]
    if off:
        ax.set_ylim(-0.16, top)
        ax.text(0.98, 0.97, "off scale at 0 s:\n" + "\n".join(off), transform=ax.transAxes, ha="right", va="top",
                fontsize=5.5, color=TEXT2)
    ax.set_xlabel("Lag (s), input leads")
    ax.set_ylabel("Prewhitened r")
    ax.set_title("(b) Prewhitened CCFs, simultaneous 95% band", fontsize=7.5)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save_fig(fig, out / "xcorr", plt)
    (out / "xcorr_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
