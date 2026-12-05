"""rules7 scan speed and checklist tie-break. No listing HTML."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from etf_daily.lib.fair_path_band_signals import RULES7_PANELS  # noqa: E402
from etf_daily.lib.fair_path_research import DEFAULT_MIN_BARS, residual_p95_envelope  # noqa: E402
from etf_daily.lib.rules7_scenario import load_anchor_close  # noqa: E402
from etf_daily.plots.plot_regime_transition_example import (  # noqa: E402
    erp_path_symmetric_envelope,
)
from etf_daily.scripts import run_reusable_extrema_state_machine as sm  # noqa: E402
from etf_daily.scripts.rules7_trade_report import _pick_buy  # noqa: E402
from etf_daily.scripts.scan_rules7_checklist import (  # noqa: E402
    attach_cluster_recommendations,
    watch_columns,
)


def _ohlcv(px: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {"$open": px, "$high": px * 1.01, "$low": px * 0.99, "$close": px},
        index=px.index,
    )


def test_p90_rail_matches_production_envelope():
    idx = pd.bdate_range("2020-01-01", periods=120)
    px = pd.Series(np.linspace(10.0, 12.0, 120) + np.sin(np.arange(120) / 3.0), index=idx)
    path = px.rolling(20, min_periods=1).mean()
    _, lower_research, _ = residual_p95_envelope(
        path, px, q=0.90, min_bars=int(DEFAULT_MIN_BARS),
    )
    _, lower_prod, _ = erp_path_symmetric_envelope(
        path, px, q=0.90, min_bars=int(DEFAULT_MIN_BARS),
    )
    np.testing.assert_array_equal(lower_research.to_numpy(), lower_prod.to_numpy())


def test_rules7_panels_skip_fig11():
    idx = pd.bdate_range("2024-01-01", periods=40)
    px = pd.Series(np.linspace(1.0, 1.2, 40), index=idx)
    anchor = px * 1.01
    narrowed = sm.build_feature_frame_from_series(
        px, _ohlcv(px), anchor, lookback=10, panels=RULES7_PANELS,
    )
    full = sm.build_feature_frame_from_series(px, _ohlcv(px), anchor, lookback=10)
    assert "fig10_lower" in narrowed.columns
    assert "fig11_path" not in narrowed.columns
    assert "fig11_path" in full.columns


def test_anchor_html_is_parsed_once(tmp_path: Path, monkeypatch):
    idx = pd.bdate_range("2024-01-01", periods=40)
    px = pd.Series(np.linspace(1.0, 1.2, 40), index=idx)
    ohlcv = _ohlcv(px)
    listing = tmp_path
    name = listing / "regime_transition_SH512530_红利_20190101_20240101_adaptive.html"
    anchor = listing / "regime_transition_SH510300_沪深300_20120101_20240101_adaptive.html"
    name.write_text("unused", encoding="utf-8")
    anchor.write_text("unused", encoding="utf-8")
    reads: list[str] = []

    def fake(path):
        reads.append(Path(path).name)
        return px.copy(), ohlcv.copy()

    monkeypatch.setattr(sm, "load_ohlcv_from_regime_html", fake)
    monkeypatch.setattr(
        "etf_daily.lib.fair_path_band_signals.load_ohlcv_from_regime_html", fake,
    )
    sm.build_feature_frame(name, listing, "SH510300", lookback=10)
    sm.build_feature_frame(name, listing, "SH510300", lookback=10)
    load_anchor_close(listing, "SH510300")
    assert reads.count(anchor.name) == 1


def test_cluster_tie_break_uses_absolute_distance():
    frame = pd.DataFrame({
        "代码": ["AAA", "BBB"],
        "名称": ["远", "近"],
        "今日动作": ["买", "买"],
        "_dist_lo9": [-0.08, 0.01],
    })
    cluster = pd.DataFrame({
        "code": ["AAA", "BBB"],
        "cluster": [1, 1],
        "is_representative": [False, False],
        "ret20_pct": [5.0, -5.0],
    })
    out = attach_cluster_recommendations(frame, cluster)
    picked = out.loc[out["推荐买入"].eq("是"), "代码"].tolist()
    assert picked == ["BBB"]


def test_report_pick_uses_absolute_distance():
    group = pd.DataFrame({
        "代码": ["AAA", "BBB"],
        "_is_rep": [False, False],
        "_dist_lo9": [-0.08, 0.01],
    })
    assert _pick_buy(group)["代码"] == "BBB"


def test_watch_columns_prints_the_error(capsys, monkeypatch):
    frame = pd.DataFrame({"fig9_path": [1.0], "px": [1.0]})

    def boom(*_args, **_kwargs):
        raise RuntimeError("broken rail")

    monkeypatch.setattr(
        "etf_daily.scripts.backtest_fig9_touch.prepare_fig9_touch_frame",
        lambda alt, **_kwargs: alt,
    )
    monkeypatch.setattr(
        "etf_daily.scripts.scan_rules7_checklist.rules7.evaluate", boom,
    )
    out = watch_columns("SH512530", frame, applicable=True)
    assert out["_w_buy_raw"] is False
    text = capsys.readouterr().out
    assert "SH512530" in text
    assert "RuntimeError" in text
    assert "broken rail" in text
