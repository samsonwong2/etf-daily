"""Sine price: a lower-rail touch must be scored as a bounce, not a continuation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from etf_daily.scripts.backtest_sh518880_fig_rails import score_side  # noqa: E402


def test_sine_rail_touch_is_scored_as_reversion():
    t = np.arange(400)
    close = 100.0 + 10.0 * np.sin(2.0 * np.pi * t / 20.0)
    lower = np.full(close.shape, 90.5)
    upper = np.full(close.shape, 109.5)
    dates = np.datetime64("2013-01-01") + t.astype("timedelta64[D]")

    down = score_side(
        dates, close, lower, upper, "下轨", panel="图12", kind="primary", idx=None,
    )
    up = score_side(
        dates, close, lower, upper, "上轨", panel="图12", kind="primary", idx=None,
    )

    assert down.n >= 10
    assert down.win5 == 1.0
    assert down.median5 > 0.0
    assert up.n >= 10
    assert up.win5 == 1.0
    assert up.median5 < 0.0
