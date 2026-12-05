"""Pre-open rails for 1, 5, 10 and 15 trading days.

Fig7–11 fit today's close into today's path and today's expanding quantile.
At these windows that fit swallows the move the rail is meant to judge, so
the rails here are known before the open:

- ``path_t`` extrapolates a log OLS on closes ``[t-N, t-1]`` by one step.
  N = 1 is yesterday's close.
- the P95 half-width is the expanding 95% quantile of ``|ln(close/path)|``
  over ``s ≤ t-1``.
- the EWMA half-width uses ``ewma_residual_sigma`` (already lagged one bar)
  times the expanding 95% quantile of ``|z|`` over ``s ≤ t-1``.

The signed percentiles include today, matching the fig7–11 hover. Research
only: this module does not change fig7–11, rules7, or hold_up.
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from etf_daily.lib.fair_path_research import (
    DEFAULT_EWMA_LAMBDA,
    ewma_residual_sigma,
    linear_quantile_sorted,
)

WINDOWS: tuple[int, ...] = (1, 5, 10, 15)
CONTROL_WINDOWS: tuple[int, ...] = (5, 10, 15)
Q = 0.95
MIN_BARS = 63
TRADING_DAYS_PER_YEAR = 252.0

_COLUMNS = (
    "path",
    "g",
    "residual",
    "ewma_sigma",
    "p95_upper",
    "p95_lower",
    "ewma_upper",
    "ewma_lower",
    "p95_pct",
    "ewma_pct",
)


def _empty_frame(index: pd.Index) -> pd.DataFrame:
    data = {name: np.full(len(index), np.nan, dtype=float) for name in _COLUMNS}
    return pd.DataFrame(data, index=index)


def _path_from_log_window(log_w: np.ndarray) -> tuple[float, float]:
    """One-step log OLS. ``log_w`` is length N; the prediction sits one step past it."""
    w = int(log_w.size)
    if w <= 0 or not np.isfinite(log_w).all():
        return float("nan"), float("nan")
    if w == 1:
        return float(np.exp(log_w[0])), 0.0
    x_mean = (w - 1) / 2.0
    dx = np.arange(w, dtype=np.float64) - x_mean
    y_mean = float(log_w.mean())
    dx2 = float(np.dot(dx, dx))
    if dx2 <= 0:
        return float("nan"), float("nan")
    b = float(np.dot(dx, log_w - y_mean) / dx2)
    pred = y_mean - b * x_mean + b * w
    if not np.isfinite(pred):
        return float("nan"), float("nan")
    g = float(np.exp(b * TRADING_DAYS_PER_YEAR) - 1.0)
    if not np.isfinite(g):
        g = float("nan")
    return float(np.exp(pred)), g


def preopen_path(close: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    """``(path, g)`` known before the close at t.

    ``g`` is the window slope annualized over 252 sessions. N = 1 has no
    slope, so ``g`` is 0 and ``path`` is yesterday's close.
    """
    y = pd.to_numeric(close, errors="coerce").to_numpy(dtype=float)
    n = int(y.size)
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1")
    path = np.full(n, np.nan, dtype=float)
    g = np.full(n, np.nan, dtype=float)
    log_y = np.full(n, np.nan, dtype=float)
    ok = np.isfinite(y) & (y > 0)
    log_y[ok] = np.log(y[ok])
    for t in range(w, n):
        sl = log_y[t - w : t]
        if not np.isfinite(sl).all():
            continue
        path[t], g[t] = _path_from_log_window(sl)
    idx = close.index
    return pd.Series(path, index=idx, dtype=float), pd.Series(g, index=idx, dtype=float)


def _signed_percentile(sorted_abs: list[float], value: float, min_bars: int) -> float:
    if len(sorted_abs) < min_bars or not np.isfinite(value):
        return float("nan")
    q_t = bisect.bisect_right(sorted_abs, abs(value)) / len(sorted_abs)
    if value > 0:
        return float(q_t)
    if value < 0:
        return float(-q_t)
    return 0.0


def _rails_from_history(
    path: np.ndarray,
    residual: np.ndarray,
    sigma: np.ndarray,
    *,
    q: float,
    min_bars: int,
) -> dict[str, np.ndarray]:
    """Rails from history strictly before t; percentiles include t."""
    n = int(path.size)
    p95_up = np.full(n, np.nan, dtype=float)
    p95_lo = np.full(n, np.nan, dtype=float)
    ewma_up = np.full(n, np.nan, dtype=float)
    ewma_lo = np.full(n, np.nan, dtype=float)
    p95_pct = np.full(n, np.nan, dtype=float)
    ewma_pct = np.full(n, np.nan, dtype=float)
    sorted_abs: list[float] = []
    sorted_z: list[float] = []
    qq = float(q)
    min_b = max(2, int(min_bars))
    for t in range(n):
        pt = float(path[t])
        rt = float(residual[t])
        st = float(sigma[t])
        ok_p = np.isfinite(pt) and pt > 0
        ok_s = np.isfinite(st) and st > 0
        if ok_p and len(sorted_abs) >= min_b:
            delta = linear_quantile_sorted(sorted_abs, qq)
            if np.isfinite(delta) and delta >= 0:
                p95_up[t] = pt * float(np.exp(delta))
                p95_lo[t] = pt * float(np.exp(-delta))
        if ok_p and ok_s and len(sorted_z) >= min_b:
            dz = linear_quantile_sorted(sorted_z, qq)
            if np.isfinite(dz) and dz >= 0:
                width = dz * st
                ewma_up[t] = pt * float(np.exp(width))
                ewma_lo[t] = pt * float(np.exp(-width))
        if np.isfinite(rt):
            bisect.insort(sorted_abs, abs(rt))
            p95_pct[t] = _signed_percentile(sorted_abs, rt, min_b)
        if ok_s and np.isfinite(rt):
            zt = rt / st
            if np.isfinite(zt):
                bisect.insort(sorted_z, abs(zt))
                ewma_pct[t] = _signed_percentile(sorted_z, zt, min_b)
    return {
        "p95_upper": p95_up,
        "p95_lower": p95_lo,
        "ewma_upper": ewma_up,
        "ewma_lower": ewma_lo,
        "p95_pct": p95_pct,
        "ewma_pct": ewma_pct,
    }


def preopen_frame(
    close: pd.Series,
    window: int,
    *,
    q: float = Q,
    min_bars: int = MIN_BARS,
    lam: float = DEFAULT_EWMA_LAMBDA,
) -> pd.DataFrame:
    """One row per session. Rails at t do not use the close at t."""
    idx = close.index
    if len(idx) == 0:
        return _empty_frame(idx)
    path, g = preopen_path(close, window)
    c = pd.to_numeric(close, errors="coerce").to_numpy(dtype=float)
    p = path.to_numpy(dtype=float)
    residual = np.full(len(idx), np.nan, dtype=float)
    ok = np.isfinite(p) & (p > 0) & np.isfinite(c) & (c > 0)
    residual[ok] = np.log(c[ok] / p[ok])
    r = pd.Series(residual, index=idx, dtype=float)
    sigma = ewma_residual_sigma(r, lam=lam).to_numpy(dtype=float)
    rails = _rails_from_history(p, residual, sigma, q=q, min_bars=min_bars)
    out = pd.DataFrame(
        {
            "path": p,
            "g": g.to_numpy(dtype=float),
            "residual": residual,
            "ewma_sigma": sigma,
            **rails,
        },
        index=idx,
    )
    out.index.name = idx.name
    return out


def next_session_rails(
    close: pd.Series,
    window: int,
    *,
    q: float = Q,
    min_bars: int = MIN_BARS,
    lam: float = DEFAULT_EWMA_LAMBDA,
) -> dict[str, float]:
    """Rails for the next session, fixed once today's close is known.

    Built by reading the last row of ``preopen_frame`` on the series plus a
    placeholder close. That row's path and both quantiles use closes and
    residuals through today only, so the placeholder price does not enter.
    """
    keys = (
        "path",
        "g",
        "p95_upper",
        "p95_lower",
        "ewma_upper",
        "ewma_lower",
        "p95_half",
        "ewma_half",
    )
    if close.empty:
        return {key: float("nan") for key in keys}
    last = close.index[-1]
    placeholder = pd.to_numeric(close.iloc[-1], errors="coerce")
    if not np.isfinite(placeholder) or placeholder <= 0:
        placeholder = 1.0
    extra = pd.Series([float(placeholder)], index=[last + pd.Timedelta(days=1)])
    frame = preopen_frame(
        pd.concat([close, extra]),
        window,
        q=q,
        min_bars=min_bars,
        lam=lam,
    )
    row = frame.iloc[-1]
    path = float(row["path"])
    p95_up = float(row["p95_upper"])
    ewma_up = float(row["ewma_upper"])

    def _half(upper: float) -> float:
        if not (np.isfinite(upper) and np.isfinite(path) and path > 0):
            return float("nan")
        return float(upper / path - 1.0)

    return {
        "path": path,
        "g": float(row["g"]),
        "p95_upper": p95_up,
        "p95_lower": float(row["p95_lower"]),
        "ewma_upper": ewma_up,
        "ewma_lower": float(row["ewma_lower"]),
        "p95_half": _half(p95_up),
        "ewma_half": _half(ewma_up),
    }


def session_hold_returns(
    open_: np.ndarray,
    close: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Signal at t, fill at the next open, exit at the close ``horizon`` sessions later.

    Horizon 1 exits on the entry session's close. The short return is
    ``entry / exit - 1``. Days without a full window are NaN.
    """
    o = np.asarray(open_, dtype=float)
    c = np.asarray(close, dtype=float)
    n = int(c.size)
    h = int(horizon)
    long_ret = np.full(n, np.nan, dtype=float)
    short_ret = np.full(n, np.nan, dtype=float)
    if h < 1 or n <= h:
        return long_ret, short_ret
    entry = o[1 : n - h + 1]
    exitp = c[h:]
    ok = np.isfinite(entry) & np.isfinite(exitp) & (entry > 0) & (exitp > 0)
    long_out = np.full(entry.size, np.nan, dtype=float)
    short_out = np.full(entry.size, np.nan, dtype=float)
    long_out[ok] = exitp[ok] / entry[ok] - 1.0
    short_out[ok] = entry[ok] / exitp[ok] - 1.0
    long_ret[: n - h] = long_out
    short_ret[: n - h] = short_out
    return long_ret, short_ret


def limit_fill_returns(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pre-open limit at the rail. A gap through the rail fills at the open.

    Days where both rails trade are marked and left unfilled: the daily bar
    does not say which print came first. Long MAE is ``(fill - low) / fill``.
    """
    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    lo = np.asarray(lower, dtype=float)
    up = np.asarray(upper, dtype=float)
    n = int(c.size)
    both = np.isfinite(lo) & np.isfinite(up) & (l <= lo) & (h >= up)
    fill_lo = np.where(o < lo, o, lo)
    fill_hi = np.where(o > up, o, up)
    long_ok = np.isfinite(lo) & (l <= lo) & ~both & np.isfinite(o) & (o > 0) & (fill_lo > 0)
    short_ok = np.isfinite(up) & (h >= up) & ~both & np.isfinite(o) & (o > 0) & (fill_hi > 0)
    next_o = np.full(n, np.nan, dtype=float)
    next_c = np.full(n, np.nan, dtype=float)
    if n > 1:
        next_o[:-1] = o[1:]
        next_c[:-1] = c[1:]

    def _long(exitp: np.ndarray) -> np.ndarray:
        ret = np.full(n, np.nan, dtype=float)
        ok = long_ok & np.isfinite(exitp) & (exitp > 0)
        ret[ok] = exitp[ok] / fill_lo[ok] - 1.0
        return ret

    def _short(exitp: np.ndarray) -> np.ndarray:
        ret = np.full(n, np.nan, dtype=float)
        ok = short_ok & np.isfinite(exitp) & (exitp > 0)
        ret[ok] = fill_hi[ok] / exitp[ok] - 1.0
        return ret

    mae_long = np.full(n, np.nan, dtype=float)
    mae_short = np.full(n, np.nan, dtype=float)
    ok_l = long_ok & np.isfinite(l)
    ok_s = short_ok & np.isfinite(h)
    mae_long[ok_l] = (fill_lo[ok_l] - l[ok_l]) / fill_lo[ok_l]
    mae_short[ok_s] = (h[ok_s] - fill_hi[ok_s]) / fill_hi[ok_s]
    return {
        "both": both,
        "long_close": _long(c),
        "long_next_open": _long(next_o),
        "long_next_close": _long(next_c),
        "short_close": _short(c),
        "short_next_open": _short(next_o),
        "short_next_close": _short(next_c),
        "mae_long": mae_long,
        "mae_short": mae_short,
    }


def expanding_percentile(values: np.ndarray, min_bars: int) -> np.ndarray:
    """Empirical CDF of ``values[s]`` for ``s ≤ t``, including t.

    NaN until ``min_bars`` finite observations, and NaN where ``values[t]`` is NaN.
    """
    x = np.asarray(values, dtype=float)
    out = np.full(x.size, np.nan, dtype=float)
    min_b = max(2, int(min_bars))
    ordered: list[float] = []
    for t, value in enumerate(x):
        v = float(value)
        if not np.isfinite(v):
            continue
        bisect.insort(ordered, v)
        if len(ordered) < min_b:
            continue
        out[t] = bisect.bisect_right(ordered, v) / len(ordered)
    return out


def frequency_matched_mask(
    score: np.ndarray,
    event: np.ndarray,
    eligible: np.ndarray,
    *,
    upper: bool,
) -> np.ndarray:
    """Days whose ``score`` is in the same tail, at this sample's event rate.

    ``event`` and ``eligible`` are boolean. The rate is the full-sample share of
    eligible days that are events, so the threshold level is not tradable; the
    score itself is.
    """
    s = np.asarray(score, dtype=float)
    ev = np.asarray(event, dtype=bool)
    ok = np.asarray(eligible, dtype=bool) & np.isfinite(s)
    out = np.zeros(s.size, dtype=bool)
    n = int(ok.sum())
    if n == 0:
        return out
    rate = float(ev[ok].sum()) / n
    if upper:
        out[ok] = s[ok] >= 1.0 - rate
    else:
        out[ok] = s[ok] <= rate
    return out


def insample_frame(
    close: pd.Series,
    window: int,
    *,
    q: float = Q,
) -> pd.DataFrame:
    """Fig7–11 formula on an N-bar trail. Today's close is inside the fit.

    Control only. N = 1 is degenerate (the path equals the close), so the
    test uses 5, 10 and 15.
    """
    from etf_daily.lib.fair_path_research import ewma_scaled_envelope
    from etf_daily.plots import plot_regime_transition_example as pm

    years = float(window) / TRADING_DAYS_PER_YEAR
    path, g = pm.trailing_log_trend_price_path(
        close,
        trail_years=years,
        min_bars=pm._trail_fit_min_bars(years),
    )
    upper, lower, _ = pm.erp_path_symmetric_envelope(
        path, close, q=q, min_bars=pm.rail_min_bars(years)
    )
    ewma_up, ewma_lo, _ = ewma_scaled_envelope(
        path, close, q=q, min_bars=pm.rail_min_bars(years)
    )
    return pd.DataFrame(
        {
            "path": path.to_numpy(dtype=float),
            "g": g.to_numpy(dtype=float),
            "p95_upper": upper.to_numpy(dtype=float),
            "p95_lower": lower.to_numpy(dtype=float),
            "ewma_upper": ewma_up.to_numpy(dtype=float),
            "ewma_lower": ewma_lo.to_numpy(dtype=float),
        },
        index=close.index,
    )
