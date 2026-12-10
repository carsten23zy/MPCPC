"""Pure computations for the Component 1 time-series analysis (design: "Time-series analysis").

No file or network I/O, so everything here is unit-tested on synthetic data
(tests/test_analysis_core.py). The command-line scripts (sensors, sampling, xcorr, passive,
quality) load the raw exports, call these and draw the figures.

- Regular grids: snap irregular source timestamps onto a fixed grid, fill only short gaps.
- Allan deviation (overlapping): where averaging stops reducing a sensor's noise.
- Welch PSD and the frequency below which a share of the non-DC variance lies.
- Cross-correlation with an AR prewhitening filter (Box-Jenkins), its peak lag and a time
  constant read from the cumulative (step-response-like) CCF.
- STL (Cleveland et al. 1990, loess-based seasonal-trend decomposition), implemented here so the
  analysis needs only numpy/scipy.
- OLS with Shapley (LMG) variance shares, and the carbon saved by moving shiftable energy to the
  lowest-intensity hours of the day.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


# --- regular grids --------------------------------------------------------------------------------

def to_grid(df: pd.DataFrame, cols: list[str], period_s: float = 1.0, max_gap_s: float = 5.0,
            t0=None, t1=None) -> pd.DataFrame:
    """Columns of a raw export on a regular UTC grid of period_s: each sample goes to the nearest
    grid point (the ESP32 stamps whole seconds as x.999 or x.001), duplicates are averaged, and
    gaps up to max_gap_s are filled linearly; longer gaps stay NaN."""
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return pd.DataFrame(columns=cols)
    ns = int(round(period_s * 1e9))
    t = pd.to_datetime(df["time"], utc=True)
    snapped = pd.to_datetime(((t.astype("int64") + ns // 2) // ns) * ns, utc=True)
    x = df[cols].apply(pd.to_numeric, errors="coerce").groupby(snapped.to_numpy()).mean()
    x.index = pd.DatetimeIndex(x.index, tz="UTC") if x.index.tz is None else x.index
    start = pd.Timestamp(t0) if t0 is not None else x.index[0]
    stop = pd.Timestamp(t1) if t1 is not None else x.index[-1]
    start = start.ceil(pd.Timedelta(ns, "ns"))
    grid = pd.date_range(start, stop, freq=pd.Timedelta(ns, "ns"))
    x = x.reindex(grid)
    limit = int(max_gap_s // period_s)
    if limit > 0:
        filled = x.interpolate(limit_area="inside")
        for c in x.columns:
            gap = x[c].isna()
            run = gap.groupby((~gap).cumsum()).transform("sum")       # length of the NaN run each NaN is in
            x[c] = x[c].where(~gap | (run > limit), filled[c])
    return x


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """[start, stop) of the longest run of True in mask ((0, 0) if none)."""
    best, cur_start, best_span = (0, 0), None, 0
    for i, m in enumerate(np.append(mask, False)):
        if m and cur_start is None:
            cur_start = i
        elif not m and cur_start is not None:
            if i - cur_start > best_span:
                best, best_span = (cur_start, i), i - cur_start
            cur_start = None
    return best


def detrend_linear(x: np.ndarray) -> np.ndarray:
    """x minus its least-squares line (NaN-aware: the line is fitted to the finite samples)."""
    x = np.asarray(x, float)
    t = np.arange(len(x), dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x - np.nanmean(x)
    a, b = np.polyfit(t[ok], x[ok], 1)
    return x - (a * t + b)


# --- Allan deviation ------------------------------------------------------------------------------

def allan_deviation(x: np.ndarray, dt: float = 1.0, m_list=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a sampled signal x (sample period dt). For each averaging
    factor m (tau = m dt): sigma^2 = 1 / (2 (N - 2m + 1)) sum_j (ybar_{j+m} - ybar_j)^2 over the
    overlapping m-sample means ybar. White noise falls as tau^-1/2; drift makes it rise again,
    and the minimum is where averaging stops helping. Returns (tau, adev, number of terms)."""
    x = np.asarray(x, float)
    n = len(x)
    if m_list is None:
        m_list = np.unique(np.round(np.logspace(0, np.log10(max(n // 3, 1)), 40)).astype(int))
    c = np.concatenate([[0.0], np.cumsum(x)])
    taus, adev, terms = [], [], []
    for m in m_list:
        if 2 * m >= n:
            break
        ybar = (c[m:] - c[:-m]) / m               # overlapping means, length n - m + 1
        d = ybar[m:] - ybar[:-m]                  # length n - 2m + 1
        taus.append(m * dt)
        adev.append(math.sqrt(0.5 * np.mean(d ** 2)))
        terms.append(len(d))
    return np.array(taus), np.array(adev), np.array(terms)


# --- spectra --------------------------------------------------------------------------------------

def welch_psd(x: np.ndarray, fs: float = 1.0, nperseg: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """One-sided Welch PSD (Hann window, 50% overlap, each segment linearly detrended)."""
    from scipy.signal import welch
    x = np.asarray(x, float)
    nperseg = int(min(nperseg, len(x)))
    return welch(x, fs=fs, nperseg=nperseg, detrend="linear")


def white_floor(f: np.ndarray, p: np.ndarray, f_min: float) -> float:
    """Median PSD at or above f_min: the white-noise floor of a sensor (quantisation and read noise)."""
    sel = p[f >= f_min]
    return float(np.median(sel)) if len(sel) else 0.0


def freq_at_fraction(f: np.ndarray, p: np.ndarray, frac: float = 0.99, floor: float = 0.0) -> float:
    """Frequency below which `frac` of the non-DC variance lies (the f = 0 bin is left out).
    floor: a white-noise PSD level subtracted first (clipped at 0), so the answer describes the
    signal rather than the sensor's noise. NaN if nothing is left."""
    sel = f > 0
    ff, pp = f[sel], np.clip(p[sel] - floor, 0.0, None)
    if not len(ff) or pp.sum() <= 0:
        return float("nan")
    c = np.cumsum(pp) / pp.sum()
    return float(ff[np.searchsorted(c, frac)]) if c[-1] >= frac else float(ff[-1])


def share_above(f: np.ndarray, p: np.ndarray, f_cut: float, floor: float = 0.0) -> float:
    """Share of the non-DC variance above f_cut (e.g. the 0.1 Hz Nyquist frequency of 5 s blocks)."""
    sel = f > 0
    pp = np.clip(p[sel] - floor, 0.0, None)
    tot = pp.sum()
    return float(pp[f[sel] > f_cut].sum() / tot) if tot > 0 else float("nan")


# --- prewhitening and cross-correlation -----------------------------------------------------------

def ar_fit(x: np.ndarray, max_order: int = 10) -> np.ndarray:
    """AR coefficients a (x_t = sum a_i x_{t-i} + e_t) by least squares, order chosen by AIC up
    to max_order. x should be zero-mean (detrended)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    best_aic, best = np.inf, np.zeros(0)
    for p in range(1, max(1, min(max_order, n // 10)) + 1):
        X = np.column_stack([x[p - i - 1: n - i - 1] for i in range(p)])
        y = x[p:]
        a, *_ = np.linalg.lstsq(X, y, rcond=None)
        s2 = float(np.mean((y - X @ a) ** 2))
        if s2 <= 0:
            return a
        aic = len(y) * math.log(s2) + 2 * p
        if aic < best_aic:
            best_aic, best = aic, a
    return best


def ar_filter(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Apply the whitening filter 1 - sum a_i z^-i (the first len(a) samples become NaN)."""
    x = np.asarray(x, float)
    out = x.copy()
    for i, ai in enumerate(a, start=1):
        out[i:] -= ai * x[:-i]
    out[: len(a)] = np.nan
    return out


def ccf(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Normalised cross-correlation r(k) = corr(x_t, y_{t+k}), k = -max_lag..max_lag, so k > 0
    means x leads y. Pairs with a NaN are dropped per lag; each lag is normalised by the overall
    standard deviations (the usual biased estimator, which keeps r(k) a valid correlation
    sequence). Returns (lags, r, n), n the number of finite samples (for the +-1.96/sqrt(n) band)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x - np.nanmean(x)
    y = y - np.nanmean(y)
    sx, sy = np.nanstd(x), np.nanstd(y)
    n = int(np.sum(np.isfinite(x) & np.isfinite(y)))
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.full(len(lags), np.nan)
    if sx == 0 or sy == 0 or n < 3:
        return lags, r, n
    N = len(x)
    for i, k in enumerate(lags):
        if abs(k) >= N:
            continue
        a, b = (x[: N - k], y[k:]) if k >= 0 else (x[-k:], y[: N + k])
        prod = a * b
        r[i] = np.nansum(prod) / (n * sx * sy)
    return lags, r, n


@dataclass
class CcfSummary:
    peak_lag_s: float = float("nan")    # lag of the largest |r| at k >= 0 (input leads)
    peak_r: float = float("nan")
    band: float = float("nan")          # pointwise 95% band for white noise, 1.96 / sqrt(n)
    band_sim: float = float("nan")      # simultaneous 95% band over all lags >= 0 (Bonferroni)
    delay_s: float = float("nan")       # first lag >= 0 outside band_sim with the peak's sign
    tau_s: float = float("nan")         # 63% rise of the cumulative CCF, minus the delay
    significant: bool = False           # |peak r| > band_sim


def sim_z(n_lags: int, alpha: float = 0.05) -> float:
    """z for a two-sided simultaneous band over n_lags lags (Bonferroni): with hundreds of lags the
    largest of white-noise correlations leaves the pointwise 1.96/sqrt(n) band almost surely."""
    from scipy.stats import norm
    return float(norm.ppf(1 - alpha / (2 * max(n_lags, 1))))


def ccf_summary(lags: np.ndarray, r: np.ndarray, n: int, dt: float = 1.0) -> CcfSummary:
    """Transport delay and time constant from a (prewhitened) CCF. With a white input, r(k) is
    proportional to the impulse response, so its cumulative sum is the step response: for a
    first-order path with dead time d it reaches 63% at d + tau."""
    s = CcfSummary()
    pos = lags >= 0
    k, rr = lags[pos], r[pos]
    if not np.isfinite(rr).any():
        return s
    s.band = 1.96 / math.sqrt(max(n, 1))
    s.band_sim = sim_z(len(k)) / math.sqrt(max(n, 1))
    i = int(np.nanargmax(np.abs(rr)))
    s.peak_lag_s, s.peak_r = float(k[i] * dt), float(rr[i])
    s.significant = abs(s.peak_r) > s.band_sim
    if not s.significant:
        return s
    sign = np.sign(s.peak_r)
    out = np.where(sign * np.nan_to_num(rr) > s.band_sim)[0]
    s.delay_s = float(k[out[0]] * dt)
    cum = np.nancumsum(sign * rr)
    j_end = int(np.argmax(cum))
    if cum[j_end] <= 0:
        return s
    j63 = int(np.argmax(cum[: j_end + 1] >= 0.632 * cum[j_end]))
    s.tau_s = float(max(k[j63] * dt - s.delay_s, 0.0))
    return s


# --- STL ------------------------------------------------------------------------------------------

def _odd(x: float) -> int:
    n = int(math.ceil(x))
    return n if n % 2 else n + 1


def loess(x: np.ndarray, y: np.ndarray, q: int, xe: np.ndarray, w: np.ndarray | None = None,
          degree: int = 1) -> np.ndarray:
    """Local polynomial (degree 0 or 1) regression of y on x with tricube weights over the q
    nearest neighbours, evaluated at xe; w are extra (robustness) weights."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    n = len(x)
    out = np.empty(len(xe))
    qq = min(q, n)
    for i, x0 in enumerate(xe):
        d = np.abs(x - x0)
        idx = np.argpartition(d, qq - 1)[:qq]
        h = d[idx].max()
        if q > n:
            h += (q - n) / 2.0               # Cleveland: widen the window when q > n
        h = max(h, 1e-12)
        u = np.clip(d[idx] / h, 0, 1)
        wt = (1 - u ** 3) ** 3 * w[idx]
        if wt.sum() <= 0:                    # every neighbour down-weighted: fall back to plain loess
            wt = (1 - u ** 3) ** 3
        if degree == 0 or qq < 3:
            out[i] = np.sum(wt * y[idx]) / wt.sum()
            continue
        xm = np.sum(wt * x[idx]) / wt.sum()
        ym = np.sum(wt * y[idx]) / wt.sum()
        sxx = np.sum(wt * (x[idx] - xm) ** 2)
        b = np.sum(wt * (x[idx] - xm) * (y[idx] - ym)) / sxx if sxx > 1e-12 else 0.0
        out[i] = ym + b * (x0 - xm)
    return out


def _ma(x: np.ndarray, m: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    return (c[m:] - c[:-m]) / m


@dataclass
class Stl:
    observed: np.ndarray
    trend: np.ndarray
    seasonal: np.ndarray
    resid: np.ndarray
    period: int

    def strength(self) -> tuple[float, float]:
        """Seasonal and trend strength (Wang, Smith & Hyndman 2006):
        F_s = max(0, 1 - var(R) / var(S + R)), F_t = max(0, 1 - var(R) / var(T + R))."""
        vr = np.var(self.resid)
        fs = max(0.0, 1 - vr / np.var(self.seasonal + self.resid)) if np.var(self.seasonal + self.resid) > 0 else 0.0
        ft = max(0.0, 1 - vr / np.var(self.trend + self.resid)) if np.var(self.trend + self.resid) > 0 else 0.0
        return fs, ft


def stl(y: np.ndarray, period: int, seasonal: int = 7, trend: int | None = None, inner: int = 2,
        outer: int = 5) -> Stl:
    """STL decomposition y = T + S + R (Cleveland, Cleveland, McRae & Terpenning 1990) of an
    evenly spaced series without gaps, at least two periods long. seasonal: the cycle-subseries
    loess span (odd, >= 7); trend: the trend span (default the smallest odd integer
    >= 1.5 period / (1 - 1.5 / seasonal)); outer: robustness iterations (bisquare weights)."""
    y = np.asarray(y, float)
    n = len(y)
    if period < 2 or n < 2 * period:
        raise ValueError(f"STL needs at least two periods ({2 * period} samples), got {n}")
    if not np.isfinite(y).all():
        raise ValueError("STL needs a series without gaps")
    ns = _odd(max(seasonal, 7))
    nt = _odd(trend if trend else 1.5 * period / (1 - 1.5 / ns))
    nl = _odd(period)
    t_idx = np.arange(n, dtype=float)
    T = np.zeros(n)
    S = np.zeros(n)
    rw = np.ones(n)
    for it in range(outer + 1):
        for _ in range(inner):
            detr = y - T
            C = np.empty(n + 2 * period)
            for s in range(period):
                idx = np.arange(s, n, period)
                xs = np.arange(len(idx), dtype=float)
                ev = np.arange(-1, len(idx) + 1, dtype=float)
                sm = loess(xs, detr[idx], ns, ev, rw[idx])
                C[s + period * np.arange(len(ev))] = sm
            L = _ma(_ma(_ma(C, period), period), 3)
            L = loess(t_idx, L, nl, t_idx)
            S = C[period: period + n] - L
            T = loess(t_idx, y - S, nt, t_idx, rw)
        if it == outer:
            break
        R = y - T - S
        h = 6 * np.median(np.abs(R))
        u = np.abs(R) / h if h > 0 else np.zeros(n)
        rw = np.where(u < 1, (1 - u ** 2) ** 2, 0.0)
    return Stl(y, T, S, y - T - S, period)


# --- regression ------------------------------------------------------------------------------------

def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    """OLS with an intercept: (coefficients [intercept, b1, ...], R^2). Rows with a NaN are dropped."""
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    A = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum((y - A @ b) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return b, r2


def shapley_r2(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Shapley (LMG) decomposition of R^2 among the columns of X: each predictor's average
    increase in R^2 over all orders of entry. The shares sum to the full model's R^2, so they say
    how much of the variance each source explains even when the predictors are correlated."""
    X = np.asarray(X, float).reshape(len(y), -1)
    p = X.shape[1]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = np.asarray(y, float)[ok], X[ok]
    r2 = {(): 0.0}
    for k in range(1, p + 1):
        for sub in itertools.combinations(range(p), k):
            r2[sub] = ols(y, X[:, sub])[1]
    out = np.zeros(p)
    for j in range(p):
        others = [i for i in range(p) if i != j]
        for k in range(p):
            for sub in itertools.combinations(others, k):
                wgt = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
                out[j] += wgt * (r2[tuple(sorted(sub + (j,)))] - r2[sub])
    return out


# --- carbon --------------------------------------------------------------------------------------

def shift_savings(energy_kwh: np.ndarray, ci: np.ndarray, cap_kwh: float) -> dict:
    """Carbon of shiftable energy at its actual hours vs moved into the lowest-intensity hours.
    energy_kwh[h], ci[h] (gCO2/kWh): per hour slot (e.g. 24 hours of the daily profile);
    cap_kwh: the most energy one slot can hold (the busiest slot's energy, so jobs keep their
    power). The same total energy is filled greedily into the cleanest slots."""
    e = np.asarray(energy_kwh, float)
    c = np.asarray(ci, float)
    total = float(e.sum())
    actual = float(np.sum(e * c))
    left, shifted = total, 0.0
    moved = np.zeros_like(e)
    for h in np.argsort(c):
        take = min(cap_kwh, left)
        moved[h] = take
        shifted += take * c[h]
        left -= take
        if left <= 1e-12:
            break
    return {"energy_kwh": total, "actual_g": actual, "shifted_g": shifted, "saved_g": actual - shifted,
            "saved_pct": 100 * (actual - shifted) / actual if actual > 0 else float("nan"),
            "shifted_kwh": moved}


def near_events(index: pd.DatetimeIndex, events: pd.DatetimeIndex, within_s: float = 120.0) -> np.ndarray:
    """True for each time in `index` that lies within `within_s` of an event time. The scheduler
    publishes a jobs message at least every 5 s while a session or block runs, so this marks the
    rig sessions (commissioning, excitation, evaluation) in a passive log."""
    if len(index) == 0 or len(events) == 0:
        return np.zeros(len(index), dtype=bool)
    ev = np.sort(events.asi8)
    t = index.asi8
    i = np.searchsorted(ev, t)
    lo = ev[np.clip(i - 1, 0, len(ev) - 1)]
    hi = ev[np.clip(i, 0, len(ev) - 1)]
    gap = np.minimum(np.abs(t - lo), np.abs(hi - t))
    return gap <= int(within_s * 1e9)


def busy_mask(power_w: np.ndarray, idle_q: float = 0.1, margin_w: float = 30.0,
              off_w: float = 5.0) -> tuple[np.ndarray, float]:
    """Busy when the power is more than margin_w above the idle level: the idle_q quantile of the
    samples where the machine is on (above off_w; off or asleep does not count as idle)."""
    p = np.asarray(power_w, float)
    on = p[np.isfinite(p) & (p > off_w)]
    idle = float(np.quantile(on, idle_q)) if len(on) else float("nan")
    return p > idle + margin_w, idle


# --- data quality ----------------------------------------------------------------------------------

def pool_quality(tab: pd.DataFrame) -> pd.DataFrame:
    """Pool processing.quality rows of several exports per source (sources with an expected rate):
    received share and complete-block share weighted by the expected message count; lost,
    duplicate and gap counts summed; the longest gap the largest. Index: source, in first-seen order."""
    rows = {}
    for src, x in tab[tab["expected"] > 0].groupby("source", sort=False):
        w = x["expected"].to_numpy(float)
        cb = x["complete_blocks_pct"].to_numpy(float)
        ok = np.isfinite(cb)
        rows[src] = {"received_pct": 100 * x["messages"].sum() / w.sum(),
                     "complete_blocks_pct": float(np.average(cb[ok], weights=w[ok])) if ok.any() else np.nan,
                     "lost": int(x["seq_missing"].sum()), "dup": int(x["seq_duplicates"].sum()),
                     "gaps": int(x["time_gaps"].sum()), "longest_gap_s": float(x["longest_gap_s"].max())}
    return pd.DataFrame.from_dict(rows, orient="index")
