#!/usr/bin/env python3
"""Pool test of the 1/5/10/15-day pre-open rails.

The pass rules are fixed in this file and copied into the report before the
numbers are read. Research only: nothing here changes fig7–11, rules7, or
hold_up.

Usage::

    PYTHONPATH=src python src/etf_daily/scripts/backtest_short_horizon_bands.py
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from etf_daily.lib.short_horizon_bands import (
    CONTROL_WINDOWS,
    MIN_BARS,
    WINDOWS,
    expanding_percentile,
    frequency_matched_mask,
    insample_frame,
    limit_fill_returns,
    next_session_rails,
    preopen_frame,
    session_hold_returns,
)
from etf_daily.plots.plot_short_horizon_bands import parse_regime_html_name

DEFAULT_LISTING = Path("/home/huangtuo/temp/plotly_outputs/20261113_from_listing")
DEFAULT_OUT = Path("/home/huangtuo/temp/plotly_outputs/20261113_short_horizon")

# Round trip. The verdict uses 10bp. 513190's tick is about 5.4bp.
COSTS = (0.0005, 0.0010, 0.0020)
VERDICT_COST = 0.0010
SPLIT_DAY = int(np.datetime64("2025-01-01", "D").astype(np.int64))
MIN_TRADES = 200
MIN_DATES = 100
MIN_SEGMENT = 30
T1_ALL = (0.03, 0.08)
T1_YEAR = (0.02, 0.12)
T1_YEAR_MIN_N = 200
BH_ALPHA = 0.10
BOOT_B = 1000
BOOT_SEED = 20261113
T3_HORIZONS = (1, 2, 3, 5)
T4_EXITS = ("close", "next_open", "next_close")
T5_HORIZONS = (1, 3, 5)
EXAMPLE = "SH513190"

# Exchange T+0 classes: cross-border, bond, gold, and commodity-futures ETFs.
# SH513190 (港股通金融) is cross-border. 黄金股 SH517400 is equity, so T+1.
T0_CODES = frozenset(
    {
        "SH511010",
        "SH511030",
        "SH511090",
        "SH511260",
        "SZ159600",
        "SH518880",
        "SH513050",
        "SH513080",
        "SH513090",
        "SH513100",
        "SH513190",
        "SH513290",
        "SH513310",
        "SH513350",
        "SH513360",
        "SH513400",
        "SH513520",
        "SH513650",
        "SH513730",
        "SH513850",
        "SH513970",
        "SH520600",
        "SH520830",
        "SH520870",
        "SH520990",
        "SZ159312",
        "SZ159502",
        "SZ159509",
        "SZ159529",
        "SZ159561",
        "SZ159892",
        "SZ159980",
        "SZ159981",
        "SZ159985",
    }
)

_T4_LONG = {"close": "long_close", "next_open": "long_next_open", "next_close": "long_next_close"}
_T4_SHORT = {"close": "short_close", "next_open": "short_next_open", "next_close": "short_next_close"}


def _dates(index: pd.Index) -> np.ndarray:
    return pd.DatetimeIndex(index).to_numpy(dtype="datetime64[D]").astype(np.int64)


def _n_day_log_return(close: np.ndarray, window: int) -> np.ndarray:
    out = np.full(close.size, np.nan, dtype=float)
    w = int(window)
    if 0 < w < close.size:
        base = close[:-w]
        now = close[w:]
        ok = np.isfinite(base) & np.isfinite(now) & (base > 0) & (now > 0)
        out[w:][ok] = np.log(now[ok] / base[ok])
    return out


def _atr_preopen(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = close.size
    prev = np.full(n, np.nan, dtype=float)
    if n > 1:
        prev[1:] = close[:-1]
    # fmax keeps a finite true range when the previous close is missing.
    tr = np.fmax(high - low, np.fmax(np.abs(high - prev), np.abs(low - prev)))
    atr = pd.Series(tr).rolling(20, min_periods=20).mean().to_numpy(dtype=float)
    out = np.full(n, np.nan, dtype=float)
    if n > 1:
        base = close[:-1]
        ok = np.isfinite(atr[:-1]) & np.isfinite(base) & (base > 0)
        out[1:][ok] = atr[:-1][ok] / base[ok]
    return out


def _open_template(open_: np.ndarray, close: np.ndarray) -> dict[str, np.ndarray]:
    """Unconditional T4 baselines. Long is exit/open - 1, short is open/exit - 1."""
    n = close.size
    next_o = np.full(n, np.nan, dtype=float)
    next_c = np.full(n, np.nan, dtype=float)
    if n > 1:
        next_o[:-1] = open_[1:]
        next_c[:-1] = close[1:]

    def _pair(exitp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        long_ret = np.full(n, np.nan, dtype=float)
        short_ret = np.full(n, np.nan, dtype=float)
        ok = np.isfinite(open_) & np.isfinite(exitp) & (open_ > 0) & (exitp > 0)
        long_ret[ok] = exitp[ok] / open_[ok] - 1.0
        short_ret[ok] = open_[ok] / exitp[ok] - 1.0
        return long_ret, short_ret

    lo_c, hi_c = _pair(close)
    lo_o, hi_o = _pair(next_o)
    lo_n, hi_n = _pair(next_c)
    return {
        "lo_close": lo_c,
        "hi_close": hi_c,
        "lo_next_open": lo_o,
        "hi_next_open": hi_o,
        "lo_next_close": lo_n,
        "hi_next_close": hi_n,
    }


class _Acc:
    def __init__(self) -> None:
        self.trades: dict[tuple, list] = defaultdict(list)
        self.bench: dict[tuple, list] = defaultdict(list)
        self.b1: dict[tuple, list] = defaultdict(list)
        self.t1: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(5, dtype=np.int64))
        self.t2: dict[tuple, list] = defaultdict(list)
        self.t5: dict[tuple, list] = defaultdict(list)
        self.mae: dict[tuple, list] = defaultdict(list)
        self.both: dict[tuple, int] = defaultdict(int)
        self.both_valid: dict[tuple, int] = defaultdict(int)
        self.codes: list[str] = []
        self.names: dict[str, str] = {}
        self.t0: list[str] = []
        self.t1_codes: list[str] = []
        self.example_next: dict[int, dict[str, float]] | None = None


def _push(book: dict, key: tuple, dates: np.ndarray, values: np.ndarray, mask: np.ndarray) -> None:
    keep = np.asarray(mask, dtype=bool) & np.isfinite(values)
    if not np.any(keep):
        return
    book[key].append((dates[keep], values[keep]))


def _rebreak(outside: np.ndarray) -> np.ndarray:
    n = outside.size
    again = np.zeros(n, dtype=bool)
    for step in range(1, 6):
        if step >= n:
            break
        again[: n - step] |= outside[step:]
    return again


def _add_t1(acc: _Acc, kind: str, window: int, rail: str, years: np.ndarray, valid, lo, hi) -> None:
    outside = lo | hi
    again = _rebreak(outside)
    buckets = [("all", np.ones(valid.size, dtype=bool))]
    for year in np.unique(years):
        buckets.append((str(int(year)), years == year))
    for bucket, mask in buckets:
        key = (kind, window, rail, bucket)
        row = acc.t1[key]
        row[0] += int((valid & mask).sum())
        row[1] += int((lo & mask).sum())
        row[2] += int((hi & mask).sum())
        row[3] += int((outside & mask).sum())
        row[4] += int((outside & again & mask).sum())


def _forward(close: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(close.size, np.nan, dtype=float)
    h = int(horizon)
    if h < 1 or close.size <= h:
        return out
    base = close[: close.size - h]
    nxt = close[h:]
    ok = np.isfinite(base) & np.isfinite(nxt) & (base > 0) & (nxt > 0)
    out[: close.size - h][ok] = nxt[ok] / base[ok] - 1.0
    return out


def _feed_rails(
    acc: _Acc,
    *,
    kind: str,
    window: int,
    dates: np.ndarray,
    years: np.ndarray,
    close: np.ndarray,
    frame: pd.DataFrame,
    n_day: np.ndarray,
    n_pct: np.ndarray,
    n_pct_lag: np.ndarray,
    abs_ret: np.ndarray,
    bar_range: np.ndarray,
    atr: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    t0: bool,
    open_base: dict[str, np.ndarray],
    with_t2: bool,
    with_t4: bool,
    with_t5: bool,
) -> None:
    path = frame["path"].to_numpy(dtype=float)
    for rail, up_name, lo_name in (
        ("p95", "p95_upper", "p95_lower"),
        ("ewma", "ewma_upper", "ewma_lower"),
    ):
        upper = frame[up_name].to_numpy(dtype=float)
        lower = frame[lo_name].to_numpy(dtype=float)
        valid = np.isfinite(upper) & np.isfinite(lower) & np.isfinite(close)
        lo = valid & (close < lower)
        hi = valid & (close > upper)
        _add_t1(acc, kind, window, rail, years, valid, lo, hi)
        eligible = valid & np.isfinite(n_pct)
        eligible_open = valid & np.isfinite(n_pct_lag)
        if with_t2:
            width = np.full(close.size, np.nan, dtype=float)
            ok_w = np.isfinite(upper) & np.isfinite(path) & (path > 0)
            width[ok_w] = upper[ok_w] / path[ok_w] - 1.0
            keep = np.isfinite(width) & np.isfinite(abs_ret) & np.isfinite(bar_range)
            if np.any(keep):
                acc.t2[(window, rail)].append(
                    np.column_stack(
                        [dates[keep], width[keep], abs_ret[keep], bar_range[keep], atr[keep]]
                    )
                )
        for horizon in T3_HORIZONS:
            long_ret, short_ret = session_hold_returns(opens, close, horizon)
            for side, event, ret in (("lo", lo, long_ret), ("hi", hi, short_ret)):
                key = ("T3", kind, window, rail, side, horizon)
                _push(acc.trades, key, dates, ret, event)
                matched = frequency_matched_mask(
                    n_pct, event, eligible, upper=(side == "hi")
                )
                _push(acc.bench, key, dates, ret, matched)
        if not with_t4:
            continue
        fills = limit_fill_returns(opens, highs, lows, close, lower, upper)
        acc.both[(window, rail)] += int(fills["both"].sum())
        acc.both_valid[(window, rail)] += int(np.isfinite(lower).sum())
        universes = ["all"]
        if t0:
            universes.append("t0")
        for universe in universes:
            for side, cols, mae_name in (
                ("lo", _T4_LONG, "mae_long"),
                ("hi", _T4_SHORT, "mae_short"),
            ):
                event = np.isfinite(fills[cols["close"]])
                # The limit is resting before the open, so the N-day score
                # has to end yesterday. Today's return is not known yet.
                matched = frequency_matched_mask(
                    n_pct_lag, event, eligible_open, upper=(side == "hi")
                )
                mae = fills[mae_name]
                _push(
                    acc.mae,
                    (universe, window, rail, side),
                    dates,
                    mae,
                    np.isfinite(mae),
                )
                for exit_name in T4_EXITS:
                    key = ("T4", universe, kind, window, rail, side, exit_name)
                    ret = fills[cols[exit_name]]
                    _push(acc.trades, key, dates, ret, np.isfinite(ret))
                    base = open_base[f"{side}_{exit_name}"]
                    _push(acc.bench, key, dates, base, matched)
        if with_t5 and "p95_pct" in frame.columns:
            pct_name = "p95_pct" if rail == "p95" else "ewma_pct"
            pct = frame[pct_name].to_numpy(dtype=float)
            fwds = [_forward(close, h) for h in T5_HORIZONS]
            keep = np.isfinite(pct)
            if np.any(keep):
                acc.t5[(window, rail)].append(
                    np.column_stack([dates[keep], pct[keep], *[f[keep] for f in fwds]])
                )


def feed(acc: _Acc, code: str, name: str, ohlcv: pd.DataFrame) -> None:
    ohlcv = ohlcv[~ohlcv.index.duplicated(keep="last")].sort_index()
    close = ohlcv["$close"].to_numpy(dtype=float)
    opens = ohlcv["$open"].to_numpy(dtype=float)
    highs = ohlcv["$high"].to_numpy(dtype=float)
    lows = ohlcv["$low"].to_numpy(dtype=float)
    dates = _dates(ohlcv.index)
    years = pd.DatetimeIndex(ohlcv.index).year.to_numpy()
    t0 = code in T0_CODES
    acc.codes.append(code)
    acc.names[code] = name
    (acc.t0 if t0 else acc.t1_codes).append(code)
    abs_ret = np.full(close.size, np.nan, dtype=float)
    if close.size > 1:
        base = close[:-1]
        now = close[1:]
        ok = np.isfinite(base) & np.isfinite(now) & (base > 0) & (now > 0)
        abs_ret[1:][ok] = np.abs(now[ok] / base[ok] - 1.0)
    bar_range = np.full(close.size, np.nan, dtype=float)
    ok_r = np.isfinite(highs) & np.isfinite(lows) & (lows > 0)
    bar_range[ok_r] = highs[ok_r] / lows[ok_r] - 1.0
    atr = _atr_preopen(highs, lows, close)
    open_base = _open_template(opens, close)
    for horizon in T3_HORIZONS:
        long_ret, short_ret = session_hold_returns(opens, close, horizon)
        _push(acc.b1, ("T3", "lo", horizon), dates, long_ret, np.isfinite(long_ret))
        _push(acc.b1, ("T3", "hi", horizon), dates, short_ret, np.isfinite(short_ret))
    for exit_name in T4_EXITS:
        for side in ("lo", "hi"):
            ret = open_base[f"{side}_{exit_name}"]
            _push(acc.b1, ("T4", side, exit_name), dates, ret, np.isfinite(ret))
    for window in WINDOWS:
        frame = preopen_frame(ohlcv["$close"], window)
        n_day = _n_day_log_return(close, window)
        n_pct = expanding_percentile(n_day, MIN_BARS)
        n_pct_lag = np.full(n_pct.size, np.nan, dtype=float)
        if n_pct.size > 1:
            n_pct_lag[1:] = n_pct[:-1]
        _feed_rails(
            acc,
            kind="preopen",
            window=window,
            dates=dates,
            years=years,
            close=close,
            frame=frame,
            n_day=n_day,
            n_pct=n_pct,
            n_pct_lag=n_pct_lag,
            abs_ret=abs_ret,
            bar_range=bar_range,
            atr=atr,
            opens=opens,
            highs=highs,
            lows=lows,
            t0=t0,
            open_base=open_base,
            with_t2=True,
            with_t4=True,
            with_t5=True,
        )
    for window in CONTROL_WINDOWS:
        frame = insample_frame(ohlcv["$close"], window)
        n_day = _n_day_log_return(close, window)
        n_pct = expanding_percentile(n_day, MIN_BARS)
        n_pct_lag = np.full(n_pct.size, np.nan, dtype=float)
        _feed_rails(
            acc,
            kind="insample",
            window=window,
            dates=dates,
            years=years,
            close=close,
            frame=frame,
            n_day=n_day,
            n_pct=n_pct,
            n_pct_lag=n_pct_lag,
            abs_ret=abs_ret,
            bar_range=bar_range,
            atr=atr,
            opens=opens,
            highs=highs,
            lows=lows,
            t0=t0,
            open_base=open_base,
            with_t2=False,
            with_t4=False,
            with_t5=False,
        )
    if code == EXAMPLE:
        acc.example_next = {window: next_session_rails(ohlcv["$close"], window) for window in WINDOWS}


def _cat(chunks: list) -> tuple[np.ndarray, np.ndarray]:
    if not chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    if isinstance(chunks[0], np.ndarray) and chunks[0].ndim == 2:
        stacked = np.concatenate(chunks, axis=0)
        return stacked[:, 0].astype(np.int64), stacked[:, 1]
    return (
        np.concatenate([d for d, _ in chunks]),
        np.concatenate([v for _, v in chunks]),
    )


def _cat_mae(chunks: list) -> np.ndarray:
    if not chunks:
        return np.empty(0, dtype=float)
    return np.concatenate([v for _, v in chunks])


def _mean(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(values.mean())


def _tail(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    cut = float(np.quantile(values, 0.05))
    worst = values[values <= cut]
    if worst.size == 0:
        return float("nan")
    return float(worst.mean())


def _daily(dates: np.ndarray, values: np.ndarray, all_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(all_dates.size, dtype=float)
    count = np.zeros(all_dates.size, dtype=float)
    if dates.size == 0:
        return total, count
    pos = np.searchsorted(all_dates, dates)
    np.add.at(total, pos, values)
    np.add.at(count, pos, 1.0)
    return total, count


def _boot_diff(sa, na, sb, nb, idx: np.ndarray) -> np.ndarray:
    sum_a = sa[idx].sum(axis=1)
    cnt_a = na[idx].sum(axis=1)
    sum_b = sb[idx].sum(axis=1)
    cnt_b = nb[idx].sum(axis=1)
    diff = np.full(idx.shape[0], np.nan, dtype=float)
    ok = (cnt_a > 0) & (cnt_b > 0)
    diff[ok] = sum_a[ok] / cnt_a[ok] - sum_b[ok] / cnt_b[ok]
    return diff


def _p_value(diff: np.ndarray) -> float:
    x = diff[np.isfinite(diff)]
    if x.size == 0:
        return 1.0
    n_le = int(np.sum(x <= 0.0))
    n_ge = int(np.sum(x >= 0.0))
    p = 2.0 * min((1 + n_le) / (x.size + 1), (1 + n_ge) / (x.size + 1))
    return float(min(p, 1.0))


def _bh(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = int(p.size)
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def _ci(diff: np.ndarray) -> tuple[float, float]:
    x = diff[np.isfinite(diff)]
    if x.size < 20:
        return float("nan"), float("nan")
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 30 or y.size < 30:
        return float("nan")
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if den <= 0:
        return float("nan")
    return float(np.dot(rx, ry) / den)


def _spearman_boot(dates, x, y, all_dates, idx) -> np.ndarray:
    pos = np.searchsorted(all_dates, dates)
    out = np.empty(idx.shape[0], dtype=float)
    for b in range(idx.shape[0]):
        counts = np.bincount(idx[b], minlength=all_dates.size)
        rep = counts[pos]
        if int(rep.sum()) < 30:
            out[b] = np.nan
            continue
        out[b] = _rho(np.repeat(x, rep), np.repeat(y, rep))
    return out


def _trade_row(dates: np.ndarray, rets: np.ndarray) -> dict:
    n_dates = int(np.unique(dates).size) if dates.size else 0
    pre = rets[dates < SPLIT_DAY] if rets.size else rets
    post = rets[dates >= SPLIT_DAY] if rets.size else rets
    mean = _mean(rets)
    mean_pre = _mean(pre)
    mean_post = _mean(post)
    split_ok = (
        pre.size >= MIN_SEGMENT
        and post.size >= MIN_SEGMENT
        and np.isfinite(mean_pre)
        and np.isfinite(mean_post)
        and (mean_pre - VERDICT_COST) * (mean_post - VERDICT_COST) > 0
    )
    return {
        "n": int(rets.size),
        "n_dates": n_dates,
        "mean": mean,
        "mean_5bp": mean - COSTS[0],
        "mean_10bp": mean - COSTS[1],
        "mean_20bp": mean - COSTS[2],
        "mean_pre": mean_pre - VERDICT_COST,
        "n_pre": int(pre.size),
        "mean_post": mean_post - VERDICT_COST,
        "n_post": int(post.size),
        "split_ok": bool(split_ok),
        "tail": _tail(rets),
    }


def _family_key_list() -> list[tuple]:
    keys = []
    for window in WINDOWS:
        for rail in ("p95", "ewma"):
            for side in ("lo", "hi"):
                for horizon in T3_HORIZONS:
                    keys.append(("T3", "preopen", window, rail, side, horizon))
                for exit_name in T4_EXITS:
                    universe = "t0" if exit_name == "close" else "all"
                    keys.append(("T4", universe, "preopen", window, rail, side, exit_name))
    return keys


def _t1_pass(counts: np.ndarray, year_rows: list[tuple[str, np.ndarray]]) -> bool:
    n_valid = int(counts[0])
    if n_valid <= 0:
        return False
    rate = float(counts[3]) / n_valid
    if not (T1_ALL[0] <= rate <= T1_ALL[1]):
        return False
    judged = []
    for _year, row in year_rows:
        if int(row[0]) < T1_YEAR_MIN_N:
            continue
        year_rate = float(row[3]) / float(row[0])
        judged.append(T1_YEAR[0] <= year_rate <= T1_YEAR[1])
    if not judged:
        return False
    return sum(judged) >= 0.5 * len(judged)


def summarize(acc: _Acc, *, judge: bool, boot: int) -> dict[str, pd.DataFrame]:
    all_dates_parts = []
    for chunks in list(acc.trades.values()) + list(acc.bench.values()) + list(acc.b1.values()):
        if chunks:
            all_dates_parts.append(np.concatenate([d for d, _ in chunks]))
    for chunks in acc.t2.values():
        if chunks:
            all_dates_parts.append(np.concatenate(chunks)[:, 0].astype(np.int64))
    if all_dates_parts:
        all_dates = np.unique(np.concatenate(all_dates_parts))
    else:
        all_dates = np.empty(0, dtype=np.int64)
    idx = None
    if judge and all_dates.size and boot > 0:
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, all_dates.size, size=(boot, all_dates.size))

    b1_mean: dict[tuple, float] = {}
    for key, chunks in acc.b1.items():
        _d, rets = _cat(chunks)
        b1_mean[key] = _mean(rets)

    t1_rows = []
    t1_ok: dict[tuple, bool] = {}
    for (kind, window, rail, bucket), counts in sorted(acc.t1.items()):
        n_valid = int(counts[0])
        rate = float(counts[3]) / n_valid if n_valid else float("nan")
        rebreak = float(counts[4]) / float(counts[3]) if counts[3] else float("nan")
        t1_rows.append(
            {
                "kind": kind,
                "window": window,
                "rail": rail,
                "bucket": bucket,
                "n_valid": n_valid,
                "n_lo": int(counts[1]),
                "n_hi": int(counts[2]),
                "n_out": int(counts[3]),
                "outside_rate": rate,
                "rebreak_rate": rebreak,
            }
        )
    t1 = pd.DataFrame(t1_rows)
    if not t1.empty:
        for (kind, window, rail), sub in t1.groupby(["kind", "window", "rail"]):
            all_row = sub[sub["bucket"] == "all"]
            years = [
                (str(r.bucket), np.array([r.n_valid, r.n_lo, r.n_hi, r.n_out, 0]))
                for r in sub.itertuples()
                if r.bucket != "all"
            ]
            counts = np.zeros(5)
            if not all_row.empty:
                one = all_row.iloc[0]
                counts[:] = [one.n_valid, one.n_lo, one.n_hi, one.n_out, 0]
            t1_ok[(kind, window, rail)] = _t1_pass(counts, years)

    family = _family_key_list() if judge else []
    family_set = set(family)
    diff_cache: dict[tuple, np.ndarray] = {}
    raw_rows = []
    keys = set(acc.trades) | set(acc.bench)
    for key in sorted(keys, key=str):
        d_s, r_s = _cat(acc.trades.get(key, []))
        d_b, r_b = _cat(acc.bench.get(key, []))
        row = _trade_row(d_s, r_s)
        row["b2_mean"] = _mean(r_b)
        row["b2_n"] = int(r_b.size)
        row["b2_tail"] = _tail(r_b)
        row["excess"] = row["mean"] - row["b2_mean"]
        if key[0] == "T3":
            row["b1_mean"] = b1_mean.get(("T3", key[4], key[5]), float("nan"))
            row["test"], row["kind"], row["window"], row["rail"], row["side"], row["horizon"] = key
            row["universe"] = "all"
            row["exit"] = ""
        else:
            row["test"], universe, row["kind"], row["window"], row["rail"], row["side"], row["exit"] = key
            row["universe"] = universe
            row["horizon"] = row["exit"]
            row["b1_mean"] = b1_mean.get(("T4", row["side"], row["exit"]), float("nan"))
        row["in_family"] = key in family_set
        row["ci_lo"] = float("nan")
        row["ci_hi"] = float("nan")
        row["p"] = float("nan")
        if judge and key in family_set and idx is not None:
            sa, na = _daily(d_s, r_s, all_dates)
            sb, nb = _daily(d_b, r_b, all_dates)
            diff = _boot_diff(sa, na, sb, nb, idx)
            diff_cache[key] = diff
            row["ci_lo"], row["ci_hi"] = _ci(diff)
            row["p"] = _p_value(diff)
        raw_rows.append((key, row))

    pvals = np.ones(len(family), dtype=float)
    key_to_i = {key: i for i, key in enumerate(family)}
    for key, row in raw_rows:
        if key in key_to_i and np.isfinite(row["p"]):
            pvals[key_to_i[key]] = row["p"]
    adjusted = _bh(pvals) if family else np.empty(0)
    trade_rows = []
    for key, row in raw_rows:
        row["p_bh"] = float(adjusted[key_to_i[key]]) if key in key_to_i else float("nan")
        ci_above = np.isfinite(row["ci_lo"]) and row["ci_lo"] > 0
        bh_ok = np.isfinite(row["p_bh"]) and row["p_bh"] <= BH_ALPHA
        tail_ok = (
            np.isfinite(row["tail"])
            and np.isfinite(row["b2_tail"])
            and row["tail"] >= row["b2_tail"]
        )
        row["pass_four"] = bool(
            row["in_family"]
            and row["n"] >= MIN_TRADES
            and row["n_dates"] >= MIN_DATES
            and row["mean_10bp"] > 0
            and ci_above
            and bh_ok
            and row["split_ok"]
            and tail_ok
        )
        trade_rows.append(row)
    trades = pd.DataFrame(trade_rows)

    t2_rows = []
    t2_p = []
    t2_order = []
    for key in sorted(acc.t2):
        stacked = np.concatenate(acc.t2[key], axis=0) if acc.t2[key] else np.empty((0, 5))
        window, rail = key
        if stacked.size == 0:
            rho_ret = rho_rng = rho_atr = float("nan")
            ci_lo = ci_hi = p = float("nan")
            n = 0
            med = float("nan")
        else:
            d = stacked[:, 0].astype(np.int64)
            width, aret, rng, atr_v = stacked[:, 1], stacked[:, 2], stacked[:, 3], stacked[:, 4]
            rho_ret = float(spearmanr(width, aret).statistic)
            rho_rng = float(spearmanr(width, rng).statistic)
            ok_a = np.isfinite(atr_v)
            rho_atr = (
                float(spearmanr(atr_v[ok_a], aret[ok_a]).statistic) if int(ok_a.sum()) >= 30 else float("nan")
            )
            n = int(width.size)
            med = float(np.median(width))
            if judge and idx is not None:
                diff = _spearman_boot(d, width, aret, all_dates, idx)
                ci_lo, ci_hi = _ci(diff)
                p = _p_value(diff)
            else:
                ci_lo = ci_hi = p = float("nan")
        t2_rows.append(
            {
                "window": window,
                "rail": rail,
                "n": n,
                "spearman_abs_ret": rho_ret,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p": p,
                "spearman_range": rho_rng,
                "spearman_atr": rho_atr,
                "median_width": med,
            }
        )
        t2_order.append(key)
        t2_p.append(p if np.isfinite(p) else 1.0)
    t2 = pd.DataFrame(t2_rows)
    if judge and not t2.empty:
        adj = _bh(np.asarray(t2_p, dtype=float))
        t2["p_bh"] = adj
        t2["t2_pass"] = (
            (t2["spearman_abs_ret"] > 0)
            & (t2["ci_lo"] > 0)
            & (t2["p_bh"] <= BH_ALPHA)
        )
    elif not t2.empty:
        t2["p_bh"] = np.nan
        t2["t2_pass"] = False

    t5_rows = []
    t5_rank_rows = []
    edges = np.linspace(-1.0, 1.0, 8)
    for key in sorted(acc.t5):
        stacked = np.concatenate(acc.t5[key], axis=0)
        window, rail = key
        pct = stacked[:, 1]
        fwds = [stacked[:, 2 + i] for i in range(3)]
        bins = np.digitize(pct, edges[1:-1], right=False)
        for b in range(7):
            m = bins == b
            rec = {
                "window": window,
                "rail": rail,
                "bin": b,
                "bin_lo": float(edges[b]),
                "bin_hi": float(edges[b + 1]),
                "n": int(m.sum()),
            }
            for i, horizon in enumerate(T5_HORIZONS):
                rec[f"mean_{horizon}"] = _mean(fwds[i][m & np.isfinite(fwds[i])])
            t5_rows.append(rec)
        rank_rec = {"window": window, "rail": rail, "n": int(pct.size)}
        for i, horizon in enumerate(T5_HORIZONS):
            ok = np.isfinite(fwds[i])
            rank_rec[f"spearman_{horizon}"] = (
                float(spearmanr(pct[ok], fwds[i][ok]).statistic) if int(ok.sum()) >= 30 else float("nan")
            )
            means = []
            order = []
            for b in range(7):
                m = (bins == b) & np.isfinite(fwds[i])
                if int(m.sum()) == 0:
                    continue
                order.append(b)
                means.append(float(fwds[i][m].mean()))
            rank_rec[f"bin_spearman_{horizon}"] = (
                float(spearmanr(order, means).statistic) if len(order) >= 3 else float("nan")
            )
        t5_rank_rows.append(rank_rec)
    t5 = pd.DataFrame(t5_rows)
    t5_rank = pd.DataFrame(t5_rank_rows)

    mae_rows = []
    for key, chunks in sorted(acc.mae.items(), key=str):
        values = _cat_mae(chunks)
        universe, window, rail, side = key
        mae_rows.append(
            {
                "universe": universe,
                "window": window,
                "rail": rail,
                "side": side,
                "n": int(values.size),
                "mae_mean": _mean(values),
                "mae_median": float(np.median(values)) if values.size else float("nan"),
            }
        )
    mae = pd.DataFrame(mae_rows)
    both_rows = []
    for (window, rail), n_both in sorted(acc.both.items()):
        both_rows.append(
            {
                "window": window,
                "rail": rail,
                "n_both": int(n_both),
                "n_rail": int(acc.both_valid[(window, rail)]),
            }
        )
    both = pd.DataFrame(both_rows)

    verdict_rows = []
    passed: dict[tuple, list[str]] = defaultdict(list)
    if not trades.empty:
        for rec in trades.itertuples():
            if rec.pass_four:
                label = f"{rec.test} {rec.horizon}"
                passed[(int(rec.window), rec.rail, rec.side)].append(label)
    for window in WINDOWS:
        for rail in ("p95", "ewma"):
            t1_flag = bool(t1_ok.get(("preopen", window, rail), False))
            t2_flag = False
            if not t2.empty:
                hit = t2[(t2["window"] == window) & (t2["rail"] == rail)]
                if not hit.empty:
                    t2_flag = bool(hit.iloc[0]["t2_pass"])
            for side in ("lo", "hi"):
                via = passed.get((window, rail, side), [])
                if via:
                    result = "有指导性"
                elif t1_flag and t2_flag:
                    result = "只能当波动尺子"
                else:
                    result = "没用"
                verdict_rows.append(
                    {
                        "window": window,
                        "rail": rail,
                        "side": side,
                        "result": result,
                        "via": "、".join(via),
                        "t1_pass": t1_flag,
                        "t2_pass": t2_flag,
                    }
                )
    return {
        "t1": t1,
        "t2": t2,
        "trades": trades,
        "t5": t5,
        "t5_rank": t5_rank,
        "mae": mae,
        "both": both,
        "verdict": pd.DataFrame(verdict_rows),
    }


def _pct(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.2%}"


def _num(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.3f}"


def _px(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.4f}"


def _md_table(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _key, label in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, rule]
    if frame is None or frame.empty:
        lines.append("| " + " | ".join("—" for _ in columns) + " |")
        return "\n".join(lines)
    for rec in frame.itertuples(index=False):
        got = rec._asdict() if hasattr(rec, "_asdict") else None
        cells = []
        for key, _label in columns:
            value = getattr(rec, key) if got is None else got[key]
            if key.endswith("rate") or key.startswith("mean") or key in {
                "excess", "ci_lo", "ci_hi", "tail", "b2_tail", "b1_mean", "b2_mean",
                "spearman_abs_ret", "spearman_range", "spearman_atr", "median_width",
                "mae_mean", "mae_median", "rebreak_rate", "outside_rate",
            } or key.startswith("spearman") or key.startswith("bin_spearman") or key.startswith("mean_"):
                cells.append(_pct(value) if "spearman" not in key else _num(value))
            elif key in {"p", "p_bh"}:
                cells.append(_num(value))
            elif key in {"pass_four", "t1_pass", "t2_pass", "split_ok", "in_family"}:
                cells.append("是" if bool(value) else "否")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_cell(value, kind: str) -> str:
    if kind == "pct":
        return _pct(value)
    if kind == "num":
        return _num(value)
    if kind == "bool":
        return "是" if bool(value) else "否"
    if kind == "int":
        try:
            if not np.isfinite(float(value)):
                return "—"
        except (TypeError, ValueError):
            return "—"
        return str(int(value))
    return str(value)


def _table(frame: pd.DataFrame, columns: list[tuple[str, str, str]]) -> str:
    header = "| " + " | ".join(label for _k, label, _f in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, rule]
    if frame is None or frame.empty:
        lines.append("| " + " | ".join("—" for _ in columns) + " |")
        return "\n".join(lines)
    records = frame.to_dict(orient="records")
    for rec in records:
        cells = [_format_cell(rec[key], kind) for key, _label, kind in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _rules_text(boot: int) -> str:
    return f"""## 事先写死的规则

窗口 N 为 1、5、10、15 个交易日。盘前路径用 `[t-N, t-1]` 的收盘做对数 OLS，外推一步；N=1 时路径就是昨收。因果 P95 用 `s ≤ t-1` 的 `|ln(收盘/路径)|` 的 expanding 95 分位。EWMA 的 σ 用 `ewma_residual_sigma`（λ=0.94，只用到 t-1），`|z|` 的 95 分位也只取到 t-1。预热 {MIN_BARS} 根。对照是图7–11 的原公式，当日收盘参与拟合，只做 5、10、15 日，不参与判定。

T3：收盘在轨外为事件，次日开盘进，持有到第 1、2、3、5 日收盘。下轨做多，上轨做空。T4：盘前在轨上挂限价，最低价触及下轨则买入，开盘已低于下轨按开盘价成交；上轨对称。同一天两边都碰到的日子单列并排除。当日收盘这一格只在可 T+0 的品种上判定；持有到次日开盘或次日收盘的格子用全池。

基准一是同一持有方式在全部交易日上的平均收益。基准二不用路径和 EWMA，只看 N 日涨跌幅自身的 expanding 分位，触发比例按每只 ETF 的全样本触轨（或成交）比例对齐。这个比例用了全样本，所以基准二的阈值水平本身不可交易。T3 的分位用到信号日收盘，次日开盘才进场。T4 的挂单在开盘前，分位只放到昨日收盘，进场价是开盘价；策略进场价是轨道限价，所以 T4 的超额同时包含选日和成交价。超额是策略均值减去基准二均值，往返成本两边相同，超额不随成本改变。

判定一个「窗口 × 轨 × 方向」有指导性，要求它至少有一个持有期同时满足：成交至少 {MIN_TRADES} 笔且分布在至少 {MIN_DATES} 个交易日；扣 10bp 后平均收益为正；超额的按日整块重抽 95% 区间整段落在 0 上方，并且该检验在家族内的 BH 调整 p 值不超过 {BH_ALPHA:.0%}；2025-01-01 前后两段扣 10bp 后同号，且每段至少 {MIN_SEGMENT} 笔；最差 5% 的平均收益不低于基准二。家族共 112 个检验（T3 的 4 个持有期，加 T4 的 3 个出场），双侧 p 值，重抽 {boot} 次，种子 {BOOT_SEED}。

T1 过关：两侧合计出轨比例落在 [{T1_ALL[0]:.0%}, {T1_ALL[1]:.0%}]，且有效样本不少于 {T1_YEAR_MIN_N} 的年份里至少一半落在 [{T1_YEAR[0]:.0%}, {T1_YEAR[1]:.0%}]。T2 过关：盘前半宽与当日绝对收益的秩相关为正，95% 区间在 0 上方，且在 8 个窗口×轨里通过 BH {BH_ALPHA:.0%}。T1 和 T2 都过、方向不过，记为只能当波动尺子。T1 不过就不能把 5% 读成一把尺子，记为没用。

T+0 按交易所品种类别：跨境、债券、黄金、商品期货。SH513190 港股通金融属于跨境。黄金股 SH517400 是股票，按 T+1。"""


def _lead(verdict: pd.DataFrame) -> str:
    if verdict.empty:
        return "没有可判定的格子。"
    guided = verdict[verdict["result"] == "有指导性"]
    if not guided.empty:
        bits = [
            f"短{int(r.window)}日 {r.rail} {r.side}（{r.via}）"
            for r in guided.itertuples()
        ]
        return "通过四条标准、可以谈到进出的格子：" + "；".join(bits) + "。"
    rulers = verdict[verdict["result"] == "只能当波动尺子"]
    if not rulers.empty:
        covered = {(int(r.window), r.rail) for r in rulers.itertuples()}
        bits = []
        for window in WINDOWS:
            rails = [rail for rail in ("p95", "ewma") if (window, rail) in covered]
            if rails:
                bits.append(f"短{window}日 " + "、".join(rails))
        return (
            "没有一个格子通过进出方向上的四条标准。"
            + "，".join(bits)
            + " 的 T1 和 T2 都过，只能当波动尺子，用来看带宽和挂单距离，不能用来决定买卖。"
        )
    return (
        "没有一个格子通过四条标准，也没有窗口同时通过 T1 和 T2。"
        "这些短周期轨不能当作日内或 1 到 5 日的进出依据，也不能把 5% 读成一把稳定的尺子。"
    )


def _sample_line(acc: _Acc) -> str:
    if len(acc.codes) == 1:
        code = acc.codes[0]
        name = acc.names.get(code, "")
        session = "可当日回转" if code in T0_CODES else "按 T+1"
        return f"样本是 {code} {name}，日线，截至 HTML 的最后一根。这只{session}。"
    extra = "513190 在可当日回转的一组里。" if EXAMPLE in acc.codes else ""
    return (
        f"样本是 `{DEFAULT_LISTING.name}` 的 {len(acc.codes)} 只 ETF，日线，截至各 HTML 的最后一根。"
        f"可当日回转 {len(acc.t0)} 只，其余 {len(acc.t1_codes)} 只按 T+1。{extra}"
    )


def _example_block(acc: _Acc, tables: dict[str, pd.DataFrame]) -> str:
    if EXAMPLE not in acc.codes:
        return ""
    lines = ["## SH513190", "", "这一只只列描述性数字，不套用上面的判定。样本大约三年，单边事件远少于 200 笔。", ""]
    if acc.example_next:
        lines.append(f"截至样本最后一根收盘，下一交易日的盘前轨（与 HTML 标题同一组数）：")
        lines.append("")
        for window in WINDOWS:
            row = acc.example_next[window]
            lines.append(
                f"- 短{window}日 P95 {_px(row['p95_lower'])}–{_px(row['p95_upper'])}（{_pct(row['p95_half'])}）"
                f"，EWMA {_px(row['ewma_lower'])}–{_px(row['ewma_upper'])}（{_pct(row['ewma_half'])}）"
            )
        lines.append("")
    t1 = tables["t1"]
    if not t1.empty:
        show = t1[(t1["kind"] == "preopen") & (t1["bucket"] == "all")]
        lines.append(_table(show, [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("n_valid", "有效日", "int"),
            ("outside_rate", "出轨比例", "pct"),
            ("rebreak_rate", "5日内再出轨", "pct"),
        ]))
        lines.append("")
    t2 = tables["t2"]
    if not t2.empty:
        lines.append(_table(t2, [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("median_width", "半宽中位", "pct"),
            ("spearman_abs_ret", "半宽与|收益|", "num"),
            ("spearman_atr", "ATR20与|收益|", "num"),
        ]))
        lines.append("")
    trades = tables["trades"]
    if not trades.empty:
        show = trades[
            (trades["kind"] == "preopen")
            & (
                ((trades["test"] == "T3") & (trades["horizon"].isin([1, 5])))
                | ((trades["test"] == "T4") & (trades["universe"] == "t0") & (trades["exit"] == "close"))
            )
        ]
        lines.append("下轨做多、上轨做空。T4 只留当日收盘，因为这只 ETF 可以当日回转。")
        lines.append("")
        lines.append(_table(show, [
            ("test", "测试", "text"),
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("side", "方向", "text"),
            ("horizon", "持有", "text"),
            ("n", "笔数", "int"),
            ("mean", "平均", "pct"),
            ("mean_10bp", "扣10bp", "pct"),
            ("b2_mean", "基准二", "pct"),
            ("tail", "最差5%", "pct"),
        ]))
        lines.append("")
    return "\n".join(lines)


def write_report(
    path: Path,
    acc: _Acc,
    pool: dict[str, pd.DataFrame],
    example: dict[str, pd.DataFrame],
    *,
    boot: int,
) -> None:
    verdict = pool["verdict"]
    t3 = pool["trades"]
    t3 = t3[t3["kind"] == "preopen"] if not t3.empty else t3
    parts = [
        "# 短周期盘前轨测试（1 / 5 / 10 / 15 日）",
        "",
        _sample_line(acc),
        "",
        _lead(verdict),
        "",
        _rules_text(boot),
        "",
        "## 逐格判定",
        "",
        _table(verdict, [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("side", "方向", "text"),
            ("result", "结论", "text"),
            ("via", "通过的持有期", "text"),
            ("t1_pass", "T1", "bool"),
            ("t2_pass", "T2", "bool"),
        ]),
        "",
        "方向 `lo` 是下轨做多，`hi` 是上轨做空。",
        "",
        "## T1 校准",
        "",
        "出轨指收盘在盘前轨之外。5 日内再出轨，是出轨日之后 5 个交易日内再次出轨的比例。",
        "",
        _table(
            pool["t1"][(pool["t1"]["kind"] == "preopen") & (pool["t1"]["bucket"] == "all")]
            if not pool["t1"].empty else pool["t1"],
            [
                ("window", "窗口", "int"),
                ("rail", "轨", "text"),
                ("n_valid", "有效日", "int"),
                ("n_lo", "下轨外", "int"),
                ("n_hi", "上轨外", "int"),
                ("outside_rate", "出轨比例", "pct"),
                ("rebreak_rate", "5日内再出轨", "pct"),
            ],
        ),
        "",
        "对照（当日收盘参与拟合）的出轨比例：",
        "",
        _table(
            pool["t1"][(pool["t1"]["kind"] == "insample") & (pool["t1"]["bucket"] == "all")]
            if not pool["t1"].empty else pool["t1"],
            [
                ("window", "窗口", "int"),
                ("rail", "轨", "text"),
                ("n_valid", "有效日", "int"),
                ("outside_rate", "出轨比例", "pct"),
            ],
        ),
        "",
        "## T2 带宽与当日波动",
        "",
        "半宽是盘前上轨相对路径的比例。ATR20 用到昨天为止，除以昨收，和半宽处于同一个信息集。秩相关的区间只针对「半宽与当日绝对收益」。",
        "",
        _table(pool["t2"], [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("n", "样本", "int"),
            ("median_width", "半宽中位", "pct"),
            ("spearman_abs_ret", "半宽与|收益|", "num"),
            ("ci_lo", "区间下", "num"),
            ("ci_hi", "区间上", "num"),
            ("p_bh", "BH p", "num"),
            ("spearman_range", "半宽与振幅", "num"),
            ("spearman_atr", "ATR20与|收益|", "num"),
            ("t2_pass", "T2", "bool"),
        ]),
        "",
        "## T3 触轨后 1 到 5 日",
        "",
        "扣 10bp 是判定用的成本。基准一是全部交易日按同样的「次日开盘进、第 h 日收盘出」。基准二是 N 日涨跌幅分位、触发比例对齐之后的同样持有。",
        "",
        _table(
            t3[t3["test"] == "T3"] if not t3.empty else t3,
            [
                ("window", "窗口", "int"),
                ("rail", "轨", "text"),
                ("side", "方向", "text"),
                ("horizon", "持有", "int"),
                ("n", "笔数", "int"),
                ("n_dates", "天数", "int"),
                ("mean_10bp", "扣10bp", "pct"),
                ("b1_mean", "基准一", "pct"),
                ("b2_mean", "基准二", "pct"),
                ("excess", "超额", "pct"),
                ("ci_lo", "区间下", "pct"),
                ("ci_hi", "区间上", "pct"),
                ("p_bh", "BH p", "num"),
                ("split_ok", "两段同号", "bool"),
                ("tail", "最差5%", "pct"),
                ("b2_tail", "基准二最差5%", "pct"),
                ("pass_four", "四条都过", "bool"),
            ],
        ),
        "",
        "## T4 盘前限价",
        "",
        "当日收盘的判定行是可 T+0 的子集。次日开盘和次日收盘用全池。两边都碰到的日子没有成交。"
        "基准二用截止到昨日的 N 日涨跌幅，在开盘价进出；策略在轨道限价成交。",
        "",
        _table(
            t3[t3["test"] == "T4"] if not t3.empty else t3,
            [
                ("universe", "范围", "text"),
                ("window", "窗口", "int"),
                ("rail", "轨", "text"),
                ("side", "方向", "text"),
                ("exit", "出场", "text"),
                ("n", "笔数", "int"),
                ("n_dates", "天数", "int"),
                ("mean_10bp", "扣10bp", "pct"),
                ("mean_5bp", "扣5bp", "pct"),
                ("mean_20bp", "扣20bp", "pct"),
                ("b2_mean", "基准二", "pct"),
                ("excess", "超额", "pct"),
                ("ci_lo", "区间下", "pct"),
                ("ci_hi", "区间上", "pct"),
                ("p_bh", "BH p", "num"),
                ("in_family", "参与判定", "bool"),
                ("pass_four", "四条都过", "bool"),
            ],
        ),
        "",
        "成交后的当日最大不利幅度。日线看不到成交之后的路径，这个数是当日最低价（做多）或最高价（做空）相对成交价，只作幅度参考。",
        "",
        _table(pool["mae"], [
            ("universe", "范围", "text"),
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("side", "方向", "text"),
            ("n", "笔数", "int"),
            ("mae_mean", "平均不利", "pct"),
            ("mae_median", "中位不利", "pct"),
        ]),
        "",
        _table(pool["both"], [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("n_both", "双边都碰到", "int"),
            ("n_rail", "有轨的日子", "int"),
        ]),
        "",
        "## T5 分位数",
        "",
        "分位是当日收盘相对盘前路径的因果分位，含当日，写法与图7–11 的悬停相同。七档把 [-1, 1] 等分。收益是之后 1、3、5 日的收盘对收盘。负的秩相关表示分位越高、之后的收益越低。",
        "",
        _table(pool["t5_rank"], [
            ("window", "窗口", "int"),
            ("rail", "轨", "text"),
            ("n", "样本", "int"),
            ("spearman_1", "1日秩相关", "num"),
            ("spearman_3", "3日秩相关", "num"),
            ("spearman_5", "5日秩相关", "num"),
            ("bin_spearman_1", "1日分档单调", "num"),
            ("bin_spearman_5", "5日分档单调", "num"),
        ]),
        "",
        _example_block(acc, example),
        "## 限制",
        "",
        "日线看不到最高价和最低价的先后，所以双边都碰到的日子排除在 T4 之外，也不能在成交之后做盘中止损。按日整块重抽处理了同一天各 ETF 的相关，没有处理持有期互相重叠，区间因此偏窄。基准二的触发比例用了全样本，只用来回答「比单纯跌多了多出什么」，不能当成一条可交易的规则。测试结果不改生产买卖，也不改 2026-11-10 冻结的 rules7。",
        "",
        "短 1 日的残差就是日对数收益，EWMA 的 λ=0.94 原本就是为这个频率设的。5 到 15 日的残差是对一条短趋势的偏离，自相关高，σ 会跟着最近的偏离走，轨会更窄、触轨会更多。这一点和图7–11 文档里对 EWMA 的保留意见是同一件事。",
        "",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    if frame is None or frame.empty:
        path.write_text("", encoding="utf-8")
        return
    frame.to_csv(path, index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listing-dir", type=Path, default=DEFAULT_LISTING)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--codes", default="", help="comma-separated codes; empty means the whole pool")
    parser.add_argument("--boot", type=int, default=BOOT_B)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    want = {item.strip().upper() for item in args.codes.split(",") if item.strip()}
    paths = sorted(args.listing_dir.glob("regime_transition_*_adaptive.html"))
    if want:
        paths = [p for p in paths if parse_regime_html_name(p)[0] in want]
    if not paths:
        raise SystemExit(f"no regime HTML under {args.listing_dir}")
    from etf_daily.lib.fair_path_band_signals import load_ohlcv_from_regime_html

    acc = _Acc()
    example = _Acc()
    t0 = time.perf_counter()
    for i, path in enumerate(paths, start=1):
        code, name = parse_regime_html_name(path)
        _close, ohlcv = load_ohlcv_from_regime_html(path)
        feed(acc, code, name, ohlcv)
        if code == EXAMPLE:
            feed(example, code, name, ohlcv)
        print(f"[{i}/{len(paths)}] {code} {len(ohlcv)} bars  {time.perf_counter() - t0:.0f}s", flush=True)
    print("summarizing", flush=True)
    pool = summarize(acc, judge=True, boot=int(args.boot))
    one = summarize(example, judge=False, boot=0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(pool["t1"], args.out_dir / "t1_calibration.csv")
    _write_csv(pool["t2"], args.out_dir / "t2_width.csv")
    _write_csv(pool["trades"], args.out_dir / "t3_t4_trades.csv")
    _write_csv(pool["t5"], args.out_dir / "t5_bins.csv")
    _write_csv(pool["t5_rank"], args.out_dir / "t5_rank.csv")
    _write_csv(pool["verdict"], args.out_dir / "verdict.csv")
    _write_csv(one["trades"], args.out_dir / "sh513190_trades.csv")
    write_report(args.out_dir / "report.md", acc, pool, one, boot=int(args.boot))
    print(args.out_dir / "report.md")
    if not pool["verdict"].empty:
        print(pool["verdict"]["result"].value_counts().to_string())


if __name__ == "__main__":
    main()
