"""Incremental one-day patch versus the full-build constructors."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from etf_daily.lib.adaptive_stage_common import adaptive_book_title_html
from etf_daily.lib.incremental_from_listing import (
    _add_newday_overlay_markers,
    page_schema_stamp,
    read_page_schema_stamp,
    try_incremental_html,
)
from etf_daily.lib.regime_transition_plot import _causal_hover
from etf_daily.plots.plot_regime_transition_example import (
    _add_own_log_trail_kline_row,
    fair_path_hover_label,
    fair_path_rails_stamp,
)
from etf_daily.lib.plotly_html_autoscale import write_adaptive_html


def _ohlcv(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame(
        {
            "datetime": dates,
            "$open": close,
            "$high": close * 1.01,
            "$low": close * 0.99,
            "$close": close,
            "$volume": np.full(n, 1e6),
            "$pct_change": pd.Series(close).pct_change().to_numpy() * 100.0,
        }
    )


def test_full_build_hover_label_has_no_end_of_series_g():
    frame = _ohlcv(80, seed=4)
    fig = make_subplots(rows=1, cols=1)
    _add_own_log_trail_kline_row(
        fig,
        frame,
        row=1,
        close_fit=frame["$close"],
        trail_years=1.0 / 12.0,
        erp_ann=0.043,
        align_from_long_history=False,
        show_candles=True,
    )
    path = next(tr for tr in fig.data if "公平路径" in str(tr.name))
    label = fair_path_hover_label("1个月")
    assert all(str(cell).split("<br>")[1].startswith(label) for cell in path.customdata)
    assert "年化外推g≈" not in str(path.customdata[-1])
    assert "年化外推g≈" in str(path.name)


def test_new_triangle_stays_on_the_existing_rail_and_uses_causal_hover():
    row = pd.Series(
        {
            "as_of": pd.Timestamp("2024-06-03"),
            "action_label": "上行",
            "signal_level": "OBSERVE",
            "switch_side": "up",
            "quantile_switch": True,
        }
    )
    traces = [
        {
            "type": "scatter",
            "name": "上行切换",
            "yaxis": "y",
            "x": ["2024-06-02"],
            "y": [1.25, 1.25],
            "hovertext": ["old", "old"],
        }
    ]
    traces[0]["x"] = ["2024-06-02"]
    traces[0]["y"] = [1.25]
    traces[0]["hovertext"] = ["old"]
    _add_newday_overlay_markers(
        traces,
        new_date="2024-06-03",
        ohlcv_last=pd.Series({"$open": 1.0, "$high": 1.2, "$low": 0.9, "$close": 1.1}),
        prev_close=pd.Series([1.0, 1.1], index=pd.bdate_range("2024-06-01", periods=2)),
        early_marks=[],
        ed_marks=[],
        ru_marks=[],
        switch_side="up",
        switch_row=row,
        diamonds=[],
        vol_suffix="<br>vol_regime=波动率正常",
    )
    assert traces[0]["y"] == [1.25, 1.25]
    hover = traces[0]["hovertext"][-1]
    assert _causal_hover(row).split("<br>")[0] in hover
    assert "vol_regime=波动率正常" in hover


def test_book_title_names_buy_and_hold_and_the_segment_year():
    seg = pd.DataFrame(
        [{"regime": "up", "start": "2019-10-29", "end": "2019-11-13", "ret": 0.004}]
    )
    html = adaptive_book_title_html(
        title_note="note",
        stats={"compound": 0.1, "bh": 0.2, "edge": -0.1, "n": 3, "win": 0.5},
        seg_df=seg,
        open_mtm=None,
    )
    assert "买入持有" in html
    assert "2019-10-29~2019-11-13" in html
    assert "+0.4%" in html
    assert "不是交易收益" in html


def test_missing_page_schema_falls_back(tmp_path: Path):
    idx = pd.bdate_range("2024-01-02", periods=8)
    close = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]
    fig = go.Figure(
        data=[
            {
                "type": "candlestick",
                "name": "K线(净)",
                "yaxis": "y10",
                "x": [d.strftime("%Y-%m-%d") for d in idx[:-1]],
                "open": close[:-1],
                "high": close[:-1],
                "low": close[:-1],
                "close": close[:-1],
            }
        ]
    )
    prev = tmp_path / "prev"
    prev.mkdir()
    page = prev / "regime_transition_SH512530_name_20240102_20240104_adaptive.html"
    write_adaptive_html(fig, page, rails_stamp=fair_path_rails_stamp())
    text = page.read_text(encoding="utf-8")
    assert read_page_schema_stamp(text) is None
    ohlcv = pd.DataFrame(
        {
            "datetime": idx,
            "$open": close,
            "$high": close,
            "$low": close,
            "$close": close,
        }
    )
    out, reason = try_incremental_html(
        code="SH512530",
        prev_dir=prev,
        out_dir=tmp_path / "out",
        ohlcv=ohlcv,
        end_date=str(idx[-1].date()),
        close_tol=1e-6,
        extra_trail_years="off",
    )
    assert out is None
    assert reason == "schema_version"
    assert page_schema_stamp().startswith("page-schema:")
