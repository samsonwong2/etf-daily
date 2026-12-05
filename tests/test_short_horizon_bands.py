"""Causality of the 1/5/10/15-day pre-open rails. No Qlib."""
from __future__ import annotations

import numpy as np
import pandas as pd

from etf_daily.lib.fair_path_research import ewma_residual_sigma
from etf_daily.lib.short_horizon_bands import (
    MIN_BARS,
    WINDOWS,
    expanding_percentile,
    frequency_matched_mask,
    insample_frame,
    limit_fill_returns,
    next_session_rails,
    preopen_frame,
    preopen_path,
    session_hold_returns,
)
from etf_daily.plots.plot_short_horizon_bands import build_figure


def _close(n: int = 400, seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    shock = rng.normal(0.0002, 0.012, size=n)
    return pd.Series(100.0 * np.exp(np.cumsum(shock)), index=idx, name="close")


def _finite_equal(a: np.ndarray, b: np.ndarray) -> None:
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    m = np.isfinite(a)
    assert int(m.sum()) > 30
    np.testing.assert_allclose(a[m], b[m], rtol=0, atol=1e-12)


def test_window_of_one_path_is_yesterdays_close():
    close = _close()
    path, g = preopen_path(close, 1)
    assert not np.isfinite(path.iloc[0])
    np.testing.assert_allclose(path.iloc[1:].to_numpy(), close.iloc[:-1].to_numpy())
    np.testing.assert_allclose(g.iloc[1:].to_numpy(), np.zeros(len(close) - 1))
    frame = preopen_frame(close, 1)
    residual = np.log(close.to_numpy()[1:] / close.to_numpy()[:-1])
    np.testing.assert_allclose(frame["residual"].iloc[1:].to_numpy(), residual)


def test_today_close_does_not_move_today_rails():
    close = _close()
    t = 220
    base = preopen_frame(close, 5)
    bumped = close.copy()
    bumped.iloc[t] = float(close.iloc[t]) * 1.08
    alt = preopen_frame(bumped, 5)
    for col in ("path", "g", "p95_upper", "p95_lower", "ewma_upper", "ewma_lower", "ewma_sigma"):
        _finite_equal(base[col].iloc[: t + 1].to_numpy(), alt[col].iloc[: t + 1].to_numpy())
    assert base["residual"].iloc[t] != alt["residual"].iloc[t]
    assert base["p95_pct"].iloc[t] != alt["p95_pct"].iloc[t]
    # Tomorrow's path does use today's close.
    assert base["path"].iloc[t + 1] != alt["path"].iloc[t + 1]


def test_prefix_recompute_matches_full_frame():
    close = _close(480)
    full = preopen_frame(close, 10)
    cut = 300
    part = preopen_frame(close.iloc[:cut], 10)
    for col in full.columns:
        _finite_equal(full[col].iloc[:cut].to_numpy(), part[col].to_numpy())


def test_p95_half_width_matches_numpy_quantile_of_prior_residuals():
    close = _close(220)
    frame = preopen_frame(close, 5, min_bars=MIN_BARS)
    residual = frame["residual"].to_numpy(dtype=float)
    path = frame["path"].to_numpy(dtype=float)
    upper = frame["p95_upper"].to_numpy(dtype=float)
    checked = 0
    for t in range(len(close)):
        if not np.isfinite(upper[t]):
            continue
        hist = np.abs(residual[:t])
        hist = hist[np.isfinite(hist)]
        assert hist.size >= MIN_BARS
        delta = float(np.quantile(hist, 0.95))
        np.testing.assert_allclose(upper[t], path[t] * np.exp(delta), rtol=0, atol=1e-12)
        checked += 1
    assert checked > 30


def test_ewma_half_width_uses_lagged_sigma_and_prior_z():
    close = _close(220)
    frame = preopen_frame(close, 10, min_bars=MIN_BARS)
    sigma = ewma_residual_sigma(frame["residual"])
    np.testing.assert_allclose(
        frame["ewma_sigma"].to_numpy(),
        sigma.to_numpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    residual = frame["residual"].to_numpy(dtype=float)
    sig = frame["ewma_sigma"].to_numpy(dtype=float)
    path = frame["path"].to_numpy(dtype=float)
    upper = frame["ewma_upper"].to_numpy(dtype=float)
    z = np.full(len(close), np.nan)
    ok = np.isfinite(residual) & np.isfinite(sig) & (sig > 0)
    z[ok] = residual[ok] / sig[ok]
    checked = 0
    for t in range(len(close)):
        if not np.isfinite(upper[t]):
            continue
        hist = np.abs(z[:t])
        hist = hist[np.isfinite(hist)]
        assert hist.size >= MIN_BARS
        delta = float(np.quantile(hist, 0.95))
        np.testing.assert_allclose(
            upper[t], path[t] * np.exp(delta * sig[t]), rtol=0, atol=1e-12
        )
        checked += 1
    assert checked > 30


def test_next_session_rails_ignore_the_placeholder_close():
    close = _close(180)
    first = next_session_rails(close, 10)
    second = next_session_rails(close, 10)
    assert first == second
    last = close.index[-1]
    for scale in (0.85, 1.15):
        extra = pd.Series([float(close.iloc[-1]) * scale], index=[last + pd.Timedelta(days=1)])
        row = preopen_frame(pd.concat([close, extra]), 10).iloc[-1]
        assert float(row["path"]) == first["path"]
        assert float(row["p95_upper"]) == first["p95_upper"]
        assert float(row["p95_lower"]) == first["p95_lower"]
        assert float(row["ewma_upper"]) == first["ewma_upper"]
        assert float(row["ewma_lower"]) == first["ewma_lower"]
    assert np.isfinite(first["p95_upper"])
    assert first["p95_lower"] < first["path"] < first["p95_upper"]


def test_figure_title_lists_next_session_rails():
    close = _close(200)
    rng = np.random.default_rng(3)
    shock = rng.uniform(0.002, 0.01, size=len(close))
    ohlcv = pd.DataFrame(
        {
            "$open": close.to_numpy(),
            "$high": close.to_numpy() * (1.0 + shock),
            "$low": close.to_numpy() * (1.0 - shock),
            "$close": close.to_numpy(),
        },
        index=close.index,
    )
    frames = {window: preopen_frame(close, window) for window in WINDOWS}
    nxt = {window: next_session_rails(close, window) for window in WINDOWS}
    fig = build_figure(code="SH513190", name="测试", ohlcv=ohlcv, frames=frames, nxt=nxt)
    title = fig.layout.title.text
    assert "短1日" in title and "短15日" in title
    px = f"{nxt[5]['p95_lower']:.4f}"
    assert px in title
    assert sum(trace.type == "candlestick" for trace in fig.data) == 4


def test_session_hold_uses_next_open_and_the_named_close():
    o = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    c = np.array([10.5, 11.5, 12.5, 13.5, 14.5, 15.5])
    long_1, short_1 = session_hold_returns(o, c, 1)
    assert long_1[0] == 11.5 / 11.0 - 1.0
    assert short_1[0] == 11.0 / 11.5 - 1.0
    assert not np.isfinite(long_1[-1])
    long_5, _ = session_hold_returns(o, c, 5)
    assert long_5[0] == 15.5 / 11.0 - 1.0
    assert not np.isfinite(long_5[1])


def test_limit_fill_gaps_at_the_open_and_drops_double_touches():
    o = np.array([100.0, 88.0, 100.0])
    h = np.array([110.0, 95.0, 130.0])
    l = np.array([90.0, 85.0, 90.0])
    c = np.array([95.0, 90.0, 120.0])
    lower = np.array([92.0, 92.0, 92.0])
    upper = np.array([120.0, 120.0, 120.0])
    got = limit_fill_returns(o, h, l, c, lower, upper)
    assert got["long_close"][0] == 95.0 / 92.0 - 1.0
    assert got["mae_long"][0] == (92.0 - 90.0) / 92.0
    assert got["long_close"][1] == 90.0 / 88.0 - 1.0
    assert bool(got["both"][2])
    assert not np.isfinite(got["long_close"][2])
    assert not np.isfinite(got["short_close"][2])
    assert got["long_next_close"][0] == 90.0 / 92.0 - 1.0


def test_frequency_match_uses_the_event_rate():
    score = np.array([0.05, 0.15, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
    event = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    eligible = np.ones(10, dtype=bool)
    mask = frequency_matched_mask(score, event, eligible, upper=False)
    assert mask.tolist() == [True, True, False, False, False, False, False, False, False, False]
    rank = expanding_percentile(np.array([1.0, 3.0, 2.0, 0.0, np.nan, 4.0]), min_bars=3)
    assert not np.isfinite(rank[0])
    assert rank[2] == 2 / 3  # values 1, 3, 2; 2 is above 1 and tied with itself only
    assert not np.isfinite(rank[4])


def test_insample_control_moves_when_today_close_moves():
    close = _close(180)
    t = 150
    base = insample_frame(close, 5)
    bumped = close.copy()
    bumped.iloc[t] = float(close.iloc[t]) * 1.08
    alt = insample_frame(bumped, 5)
    assert np.isfinite(base["p95_upper"].iloc[t])
    assert float(base["path"].iloc[t]) != float(alt["path"].iloc[t])
    assert float(base["p95_upper"].iloc[t]) != float(alt["p95_upper"].iloc[t])
