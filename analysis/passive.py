"""Physical and city signals together, from the passive log (design: "Time-series analysis",
Physical and city signals together).

    python -m analysis.passive data/raw/passive-20261208

1. STL (daily period, robust) of room ambient (`amb`, offset-corrected), outdoor temperature
   (Open-Meteo) and grid carbon intensity (NESO, London region forecast; national actual or
   forecast where the regional value is missing), on hourly means. Short gaps (up to --fill-h) are
   interpolated; STL runs on the longest gap-free stretch. No minimum log length is imposed:
   with fewer than two daily cycles (the least a daily-period STL can separate) the signal gets
   its mean hour-of-day profile instead, alongside the correlation and lag analysis below, and
   the summary says so; with fewer than four cycles the STL is marked indicative.
2. Outdoor vs room: cross-correlation of the detrended 15 min series (k > 0: outdoor leads) and
   the share of room variance explained by outdoor temperature and by the workstation's own heat:
   room ~ outdoor(t - L_out) + mean wall power over the previous hour (t - L_p), lags chosen by
   R^2, variance split by Shapley (LMG) shares.
3. Carbon: the mean daily profile of carbon intensity against the hours the workstation is busy
   (wall power more than --busy-w above its idle level), and the gCO2 saved per day if the energy
   above idle ran in the lowest-intensity hours instead (each hour holding at most the busiest
   hour's energy).

The passive log is meant to be ordinary use on the Stock configuration. Rig sessions
(commissioning, excitation, evaluation) are not: by default their wall power is left out of the
busy-hours and carbon profile (section 3) as missing data, found from the cooling/jobs/* messages
the scheduler sends at least every 5 s (--keep-sessions keeps it). The room series is kept: the
regression in section 2 explains the PC's own heat with wall power. Since 9 Dec 2026 the room is also
left out within 30 min of a session: the Levoit stirs the air at `amb` there, which wall power does not capture.

Times are UTC (the same as London time in winter). Writes analysis/results/<name>/passive.{png,pdf},
stl.csv, room_regression.{csv,txt}, carbon_profile.{csv,txt}, passive_summary.txt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import SERIES, TEXT2, array_corrected, load_raw, manifest, out_dir, save_fig, save_table, _style
from .core import busy_mask, near_events, ccf, detrend_linear, longest_run, ols, shapley_r2, shift_savings, stl, to_grid

CI_FIELDS = ("ci_region_forecast", "ci_actual", "ci_forecast")


def hourly(s: pd.Series, freq: str = "1h") -> pd.Series:
    return s.resample(freq).mean() if len(s) else s


def series(raw: dict, t0, t1) -> dict[str, pd.Series]:
    """Room, outdoor, carbon and wall power as time series (native rate, UTC index)."""
    out = {}
    arr = array_corrected(raw)
    if arr is not None and "t_amb" in arr:
        out["room"] = to_grid(arr, ["t_amb"], 1.0, 5.0)["t_amb"].dropna()
    if "ext_weather" in raw and "t_out_c" in raw["ext_weather"]:
        w = raw["ext_weather"].set_index("time")["t_out_c"].astype(float).dropna()
        out["outdoor"] = w[~w.index.duplicated(keep="last")]
    if "ext_carbon" in raw:
        c = raw["ext_carbon"].set_index("time")
        ci = pd.Series(np.nan, index=c.index)
        for f in CI_FIELDS:
            if f in c:
                ci = ci.fillna(c[f].astype(float))
        ci = ci.dropna()
        out["carbon"] = ci[~ci.index.duplicated(keep="last")]
    if "power_workstation" in raw and "p_w" in raw["power_workstation"]:
        out["power"] = to_grid(raw["power_workstation"], ["p_w"], 1.0, 5.0)["p_w"].dropna()
    jobs = [raw[k]["time"] for k in ("jobs_excitation", "jobs_block", "jobs_commission") if k in raw]
    out["session_events"] = (pd.Series(1.0, index=pd.DatetimeIndex(pd.concat(jobs)).sort_values())
                             if jobs else pd.Series(dtype=float))
    return {k: v[(v.index >= t0) & (v.index < t1)] if t0 is not None else v for k, v in out.items()}


def step_hold(s: pd.Series, freq: str, hold: str) -> pd.Series:
    """A sampled series (weather 15 min, carbon 30 min slots) on a regular grid: the value holds
    for its slot (`hold`), then nothing; averaged onto freq."""
    if s.empty:
        return s
    grid = pd.date_range(s.index[0].floor(freq), s.index[-1] + pd.Timedelta(hold), freq=freq, inclusive="left")
    lim = max(int(pd.Timedelta(hold) / pd.Timedelta(freq)) - 1, 0)
    out = s.resample(freq).mean().reindex(grid)
    return out.ffill(limit=lim) if lim > 0 else out


def stl_one(h: pd.Series, fill_h: int, period: int = 24) -> tuple[object, pd.DatetimeIndex, str]:
    """STL of an hourly series on its longest gap-free stretch (gaps up to fill_h interpolated)."""
    if h.empty:
        return None, None, "no data"
    f = h.interpolate(limit=fill_h, limit_area="inside")
    a, b = longest_run(f.notna().to_numpy())
    seg = f.iloc[a:b]
    hours = len(seg)
    if hours < 2 * period:
        return None, seg.index, (f"{hours} h gap-free: too short for a daily-period STL (two cycles, "
                                 f"{2 * period} h); hour-of-day profile and correlation/lag analysis used instead")
    res = stl(seg.to_numpy(), period)
    fs, ft = res.strength()
    note = (("indicative (fewer than 4 cycles); " if hours < 4 * period else "") + f"{hours} h from {seg.index[0]:%d %b %H:%M}; daily amplitude (max-min of seasonal) "
            f"{np.ptp(res.seasonal[-period:]):.2f}, seasonal strength {fs:.2f}, trend strength {ft:.2f}")
    return res, seg.index, note


def _dates(ax, plt) -> None:
    """Readable date ticks: whole days for multi-day spans, hours otherwise."""
    md = plt.matplotlib.dates
    lo, hi = ax.get_xlim()
    days = hi - lo
    if days > 2:
        ax.xaxis.set_major_locator(md.DayLocator(interval=max(1, int(round(days / 5)))))
        ax.xaxis.set_major_formatter(md.DateFormatter("%d"))
        ax.set_xlabel(md.num2date(lo).strftime("%B %Y (day, UTC)"))
    else:
        ax.xaxis.set_major_locator(md.HourLocator(interval=max(1, int(np.ceil(days * 24 / 3)))))
        ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M"))


def best_lag(y: pd.Series, x: pd.Series, lags: range, step: pd.Timedelta) -> tuple[int, float]:
    best = (0, -np.inf)
    for L in lags:
        xs = x.shift(L)
        _, r2 = ols(y.to_numpy(), xs.reindex(y.index).to_numpy())
        if np.isfinite(r2) and r2 > best[1]:
            best = (L, r2)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("--fill-h", type=int, default=3, help="longest gap (hours) interpolated before STL")
    ap.add_argument("--busy-w", type=float, default=30.0, help="busy = wall power this far above idle (W)")
    ap.add_argument("--max-lag-h", type=float, default=6.0, help="largest outdoor->room lag searched (h)")
    ap.add_argument("--keep-sessions", action="store_true",
                    help="keep rig sessions' wall power in the busy-hours and carbon profile")
    ap.add_argument("--name")
    args = ap.parse_args()
    folder = Path(args.raw_dir)
    out = out_dir(args.name or folder.name)
    plt = _style()
    man = manifest(folder)
    t0 = pd.Timestamp(man["start"]) if "start" in man else None
    t1 = pd.Timestamp(man["stop"]) if "stop" in man else None
    S = series(load_raw(folder), t0, t1)
    ev = S.pop("session_events")
    session_note = None
    if "power" in S and len(ev) and not args.keep_sessions:
        m = near_events(S["power"].index, ev.index)
        S["power_passive"] = S["power"][~m]
        session_note = (f"rig sessions (cooling/jobs/* messages): {m.sum() / 3600:.1f} h of wall power left out "
                        "of the busy-hours and carbon profile (--keep-sessions keeps it)")
        if "room" in S and len(S["room"]):
            # the Levoit drives `amb` in rig sessions (excitation findings), and a session's pre-cool
            # and after-heat sit outside its jobs messages: leave the room out within 30 min of one
            mr = near_events(S["room"].index, ev.index, within_s=1800.0)
            S["room"] = S["room"][~mr]
            session_note += f"; room ambient left out within 30 min of a session ({mr.sum() / 3600:.1f} h)"
    else:
        S["power_passive"] = S.get("power", pd.Series(dtype=float))
    lines = [f"Passive log {folder.name}: " + ", ".join(
        f"{k} {v.index[0]:%d %b %H:%M}-{v.index[-1]:%d %b %H:%M} ({len(v)} samples)" for k, v in S.items()
        if len(v) and k != "power_passive")]
    if session_note:
        lines.append(session_note)

    # --- 1. STL ---------------------------------------------------------------------------------
    H = {"room": hourly(S.get("room", pd.Series(dtype=float))),
         "outdoor": hourly(step_hold(S["outdoor"], "15min", "15min")) if "outdoor" in S else pd.Series(dtype=float),
         "carbon": hourly(step_hold(S["carbon"], "30min", "30min")) if "carbon" in S else pd.Series(dtype=float)}
    stls, stl_rows = {}, []
    for k, h in H.items():
        res, idx, note = stl_one(h, args.fill_h)
        stls[k] = (res, idx, h)
        lines.append(f"STL {k}: {note}")
        if res is not None:
            stl_rows.append(pd.DataFrame({"signal": k, "time": idx, "observed": res.observed, "trend": res.trend,
                                          "seasonal": res.seasonal, "resid": res.resid}))
    if stl_rows:
        pd.concat(stl_rows).to_csv(out / "stl.csv", index=False)

    # --- 2. outdoor vs room ---------------------------------------------------------------------
    q = "15min"
    room15 = S["room"].resample(q).mean() if "room" in S else pd.Series(dtype=float)
    out15 = step_hold(S["outdoor"], q, "15min") if "outdoor" in S else pd.Series(dtype=float)
    pow15 = S["power"].resample(q).mean() if "power" in S else pd.Series(dtype=float)
    both = pd.concat({"room": room15, "outdoor": out15, "power": pow15}, axis=1).sort_index()
    if len(both):
        # the longest continuous room stretch (gaps up to 1 h bridged): lags must not span an outage
        both = both.asfreq(q)
        both["room"] = both["room"].interpolate(limit=4, limit_area="inside")
        a, b = longest_run(both["room"].notna().to_numpy())
        both = both.iloc[a:b]
        lines.append(f"room vs outdoor on the longest continuous room stretch: {both.index[0]:%d %b %H:%M}-"
                     f"{both.index[-1]:%d %b %H:%M} ({len(both) / 4:.1f} h)")
    cc = None
    if both["outdoor"].notna().sum() >= 12:
        ok = both["outdoor"].notna()
        n_ok = int(ok.sum())
        max_lag = int(min(args.max_lag_h * 4, n_ok // 3))
        lags, r, n = ccf(detrend_linear(both["outdoor"].to_numpy()), detrend_linear(both["room"].to_numpy()), max_lag)
        cc = (lags * 0.25, r)
        i = int(np.nanargmax(np.abs(r)))
        lines.append(f"outdoor vs room ({n} x 15 min, detrended): zero-lag r {r[max_lag]:+.2f}; peak r {r[i]:+.2f} "
                     f"at {lags[i] * 0.25:+.2f} h (positive: outdoor leads); 95% band +-{1.96 / np.sqrt(n):.2f}")
        y = both["room"]
        lo, ro2 = best_lag(y, both["outdoor"], range(0, max_lag + 1), pd.Timedelta(q))
        X = {"outdoor": both["outdoor"].shift(lo)}
        lag_p = None
        if both["power"].notna().sum() >= 12:
            p1h = both["power"].rolling(4, min_periods=3).mean()          # mean over the previous hour
            lag_p, rp2 = best_lag(y, p1h, range(0, min(12, n_ok // 3) + 1), pd.Timedelta(q))
            X["wall_power_1h"] = p1h.shift(lag_p)
        Xm = pd.concat(X, axis=1)
        b, r2 = ols(y.to_numpy(), Xm.to_numpy())
        shares = shapley_r2(y.to_numpy(), Xm.to_numpy())
        reg = pd.DataFrame({"term": ["intercept"] + list(X), "coef": b,
                            "lag_h": [np.nan, lo * 0.25] + ([lag_p * 0.25] if lag_p is not None else []),
                            "r2_share": [np.nan] + list(shares)})
        lines.append(save_table(reg, out / "room_regression",
                                f"room ~ outdoor + wall power (15 min, n = {int(Xm.notna().all(axis=1).sum())}), "
                                f"R^2 = {r2:.3f}; r2_share: Shapley (LMG) share of R^2", "{:.4g}"))
    else:
        lines.append("outdoor vs room: too little overlap (fewer than 12 x 15 min)")

    # --- 3. carbon profile against busy hours ----------------------------------------------------
    prof = None
    if "carbon" in S and len(S["carbon"]):
        c30 = step_hold(S["carbon"], "30min", "30min").dropna()
        prof = c30.groupby(c30.index.hour).agg(["mean", lambda v: v.quantile(0.25), lambda v: v.quantile(0.75)])
        prof.columns = ["ci_mean", "ci_q25", "ci_q75"]
        prof = prof.reindex(range(24))
        prof["days"] = c30.groupby(c30.index.hour).size().reindex(range(24)).fillna(0) / 2
        if len(S["power_passive"]) > 3600:
            p = S["power_passive"]
            busy, idle = busy_mask(p.to_numpy(), margin_w=args.busy_w)
            above = np.where(busy, p.to_numpy() - idle, 0.0) / 3.6e6        # kWh per 1 s sample, busy only
            e = pd.Series(above, index=p.index)
            secs = pd.Series(1.0, index=p.index)
            hrs = p.index.hour
            days_cov = secs.groupby(hrs).sum().reindex(range(24)).fillna(0) / 3600   # days of data per hour slot
            prof["busy_share"] = pd.Series(busy.astype(float), index=p.index).groupby(hrs).mean().reindex(range(24))
            prof["above_idle_kwh_per_day"] = (e.groupby(hrs).sum().reindex(range(24)).fillna(0)
                                              / days_cov.where(days_cov > 0)).fillna(0)
            prof["power_days"] = days_cov
            ci = prof["ci_mean"].interpolate(limit_direction="both").to_numpy()
            ek = prof["above_idle_kwh_per_day"].to_numpy()
            sv = shift_savings(ek, ci, float(ek.max()))
            prof["shifted_kwh_per_day"] = sv["shifted_kwh"]
            total_g = float(np.sum(p.to_numpy() / 3.6e6 * ci[hrs]) / max(days_cov.mean(), 1e-9))
            lines.append(f"idle wall power {idle:.0f} W (when on; off {100 * (p.to_numpy() <= 5).mean():.0f}% of the time); busy (> idle + {args.busy_w:g} W) "
                         f"{100 * busy.mean():.0f}% of the {len(p) / 3600:.1f} h with power data")
            lines.append(f"carbon: energy above idle {sv['energy_kwh']:.3f} kWh/day at {sv['actual_g']:.0f} gCO2/day "
                         f"(daily-profile intensity); in the lowest-intensity hours {sv['shifted_g']:.0f} g: saves "
                         f"{sv['saved_g']:.0f} gCO2/day ({sv['saved_pct']:.0f}%); whole wall energy about "
                         f"{total_g:.0f} gCO2/day")
            if days_cov.min() < 1:
                lines.append(f"  (power covers {int((days_cov > 0).sum())}/24 hour slots, "
                             f"{days_cov.sum() / 24:.1f} days: hours without data count as zero energy; rerun on a longer log)")
        lines.append(f"carbon daily profile over {prof['days'].max():.0f} day(s): lowest {prof['ci_mean'].min():.0f} "
                     f"gCO2/kWh at {int(prof['ci_mean'].idxmin()):02d}:00, highest {prof['ci_mean'].max():.0f} at "
                     f"{int(prof['ci_mean'].idxmax()):02d}:00 UTC")
        prof.insert(0, "hour_utc", prof.index)
        lines.append(save_table(prof, out / "carbon_profile", "Carbon intensity daily profile (gCO2/kWh) and busy hours",
                                "{:.3g}"))

    # --- figure ----------------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0))
    units = {"room": "°C", "outdoor": "°C", "carbon": "gCO$_2$/kWh"}
    titles = {"room": "Room ambient (amb)", "outdoor": "Outdoor (Open-Meteo)", "carbon": "Carbon intensity (NESO)"}
    for j, k in enumerate(("room", "outdoor", "carbon")):
        res, idx, h = stls[k]
        a1, a2 = axes[0, j], axes[1, j]
        if len(h):
            a1.plot(h.index, h.to_numpy(), color=SERIES[j], lw=0.9, label="hourly")
        if res is not None:
            a1.plot(idx, res.trend, color=TEXT2, lw=1.0, label="trend")
            a2.plot(idx, res.seasonal, color=SERIES[j], lw=1.0, label="daily")
            a2.plot(idx, res.resid, color=TEXT2, lw=0.6, alpha=0.7, label="residual")
            a2.legend(fontsize=6, loc="upper left")
        a1.set_title(f"({'abc'[j]}) {titles[k]}")
        a1.set_ylabel(units[k])
        a2.set_ylabel(units[k])
        _dates(a1, plt)
        if res is not None:
            a2.set_title(f"({'def'[j]}) STL, daily period")
            _dates(a2, plt)
        elif len(h.dropna()):
            # too short for STL: the mean hour-of-day profile (minus its mean) instead
            hp = h.groupby(h.index.hour).mean()
            a2.plot(hp.index, hp.to_numpy() - hp.mean(), color=SERIES[j], marker="o", ms=2, lw=1.0)
            a2.set_xlabel("Hour of day (UTC)")
            a2.set_xticks([0, 6, 12, 18, 23])
            a2.set_title(f"({'def'[j]}) Hour-of-day profile (too short for STL)")
    ax = axes[2, 0]
    if len(both):
        ax.plot(both.index, both["room"], color=SERIES[0], lw=0.9, label="room")
        ax2 = ax.twinx()
        ax2.plot(both.index, both["outdoor"], color=SERIES[1], lw=0.9, label="outdoor")
        ax2.set_ylabel("Outdoor (°C)", color=SERIES[1])
        ax2.grid(False)
        ax.set_ylabel("Room (°C)", color=SERIES[0])
        _dates(ax, plt)
    ax.set_title("(g) Room and outdoor, 15 min")
    ax = axes[2, 1]
    if cc is not None:
        ax.plot(cc[0], cc[1], color=SERIES[0])
        ax.axvline(0, color=TEXT2, lw=0.8)
        nb = 1.96 / np.sqrt(max(both["outdoor"].notna().sum(), 1))
        ax.axhspan(-nb, nb, color=TEXT2, alpha=0.15, lw=0)
        ax.set_xlabel("Lag (h), outdoor leads")
    ax.set_ylabel("r (detrended)")
    ax.set_title("(h) Outdoor → room cross-correlation")
    ax = axes[2, 2]
    if prof is not None:
        ax.fill_between(prof["hour_utc"], prof["ci_q25"], prof["ci_q75"], color=SERIES[2], alpha=0.25, lw=0)
        ax.plot(prof["hour_utc"], prof["ci_mean"], color=SERIES[2], label="carbon intensity")
        ax.set_ylabel("gCO$_2$/kWh")
        ax.set_xlabel("Hour of day (UTC)")
        if "above_idle_kwh_per_day" in prof:
            ax2 = ax.twinx()
            ax2.bar(prof["hour_utc"] - 0.2, prof["above_idle_kwh_per_day"] * 1000, width=0.4, color=SERIES[3],
                    alpha=0.8, label="now")
            ax2.bar(prof["hour_utc"] + 0.2, prof["shifted_kwh_per_day"] * 1000, width=0.4, color=SERIES[0],
                    alpha=0.6, label="shifted")
            ax2.set_ylabel("Energy above idle (Wh/day)")
            ax2.grid(False)
            top = float(np.nanmax(np.r_[prof["above_idle_kwh_per_day"], prof["shifted_kwh_per_day"]])) * 1000
            if np.isfinite(top) and top > 0:
                ax2.set_ylim(0, top * 1.45)                        # headroom for the legend
            ax2.legend(fontsize=6, loc="upper center", ncol=2, framealpha=0.9)
        ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_title("(i) Carbon profile vs busy hours")
    fig.tight_layout()
    save_fig(fig, out / "passive", plt)
    (out / "passive_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
