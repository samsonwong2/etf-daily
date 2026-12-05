"""Four-panel HTML of the 1/5/10/15-day pre-open rails.

Reads qfq OHLC from an existing regime-transition HTML and writes a new
file. Does not modify the source page or fig7–11.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from etf_daily.lib.fair_path_band_signals import load_ohlcv_from_regime_html
from etf_daily.lib.plotly_html_autoscale import write_adaptive_html
from etf_daily.lib.short_horizon_bands import WINDOWS, next_session_rails, preopen_frame

DEFAULT_HTML = Path(
    "/home/huangtuo/temp/plotly_outputs/20261113_from_listing/"
    "regime_transition_SH513190_港股通金融ETF华夏_20231011_20261113_adaptive.html"
)
DEFAULT_OUT_DIR = Path("/home/huangtuo/temp/plotly_outputs/20261113_short_horizon")

_P95_UP = "#2ca02c"
_P95_DN = "#ff7f0e"
_EWMA_UP = "#17becf"
_EWMA_DN = "#e377c2"
_PATH = "#d62728"


def parse_regime_html_name(path: Path) -> tuple[str, str]:
    """``regime_transition_SH513190_港股通金融ETF华夏_20231011_20261113_adaptive.html``."""
    body = path.name.removeprefix("regime_transition_").removesuffix("_adaptive.html")
    parts = body.split("_")
    code = parts[0]
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        name = "_".join(parts[1:-2])
    else:
        name = "_".join(parts[1:])
    return code, name


def _fmt_pct(value: float) -> str:
    """Same spelling as the fig7–11 hover: ``+P72.3`` / ``-P45.1``."""
    if not np.isfinite(value):
        return "—"
    if value == 0.0:
        return "P0.0"
    sign = "+" if value > 0 else "-"
    return f"{sign}P{abs(value) * 100.0:.1f}"


def _fmt_px(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.4f}"


def _fmt_half(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"+{value:.2%}"


def _panel_title(window: int) -> str:
    if window == 1:
        return "短1日（路径 = 昨收）"
    return f"短{window}日"


def build_figure(
    *,
    code: str,
    name: str,
    ohlcv: pd.DataFrame,
    frames: dict[int, pd.DataFrame],
    nxt: dict[int, dict[str, float]],
) -> go.Figure:
    """Four stacked panels. ``nxt`` is ``next_session_rails`` per window."""
    asof = pd.Timestamp(ohlcv.index[-1]).strftime("%Y-%m-%d")
    title_lines = [
        f"{code} {name}  短周期盘前轨（1 / 5 / 10 / 15 个交易日）",
        f"下一交易日轨道，用截至 {asof} 的收盘算出。当日收盘不进入当日路径和带宽。研究图，不下单。",
    ]
    for window in WINDOWS:
        row = nxt[window]
        title_lines.append(
            f"短{window}日  P95 {_fmt_px(row['p95_lower'])}–{_fmt_px(row['p95_upper'])}"
            f"（{_fmt_half(row['p95_half'])}）"
            f"    EWMA {_fmt_px(row['ewma_lower'])}–{_fmt_px(row['ewma_upper'])}"
            f"（{_fmt_half(row['ewma_half'])}）"
        )
    fig = make_subplots(
        rows=len(WINDOWS),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=tuple(_panel_title(w) for w in WINDOWS),
    )
    x = ohlcv.index
    for row_i, window in enumerate(WINDOWS, start=1):
        frame = frames[window]
        p95_pct = frame["p95_pct"].to_numpy(dtype=float)
        ewma_pct = frame["ewma_pct"].to_numpy(dtype=float)
        opens = ohlcv["$open"].to_numpy(dtype=float)
        highs = ohlcv["$high"].to_numpy(dtype=float)
        lows = ohlcv["$low"].to_numpy(dtype=float)
        closes = ohlcv["$close"].to_numpy(dtype=float)
        ranks = [
            f"因果分位 {_fmt_pct(p)}<br>EWMA分位 {_fmt_pct(e)}"
            for p, e in zip(p95_pct, ewma_pct)
        ]
        hover = []
        for i in range(len(x)):
            day = pd.Timestamp(x[i]).strftime("%Y-%m-%d")
            hover.append(
                f"{day}<br>开 {opens[i]:.4f} 高 {highs[i]:.4f}"
                f"<br>低 {lows[i]:.4f} 收 {closes[i]:.4f}<br>{ranks[i]}"
            )
        fig.add_trace(
            go.Candlestick(
                x=x,
                open=ohlcv["$open"],
                high=ohlcv["$high"],
                low=ohlcv["$low"],
                close=ohlcv["$close"],
                name="K线",
                showlegend=False,
                hovertext=hover,
                hoverinfo="text",
            ),
            row=row_i,
            col=1,
        )
        path = frame["path"].to_numpy(dtype=float)
        g = frame["g"].to_numpy(dtype=float)
        path_hover = []
        for i in range(len(path)):
            g_txt = f"{g[i]:+.1%}" if np.isfinite(g[i]) else "—"
            px = f"{path[i]:.4f}" if np.isfinite(path[i]) else "—"
            path_hover.append(f"盘前路径 {px}<br>外推年化 {g_txt}<br>{ranks[i]}")
        fig.add_trace(
            go.Scatter(
                x=x,
                y=path,
                mode="lines",
                name=f"短{window}日 盘前路径",
                line=dict(color=_PATH, width=1.4, dash="dash"),
                customdata=path_hover,
                hovertemplate="%{x|%Y-%m-%d}<br>%{customdata}<extra></extra>",
            ),
            row=row_i,
            col=1,
        )
        _add_rail(
            fig,
            x,
            frame["p95_upper"],
            f"短{window}日 上轨 P95",
            _P95_UP,
            "dot",
            row_i,
        )
        _add_rail(
            fig,
            x,
            frame["p95_lower"],
            f"短{window}日 下轨 P95",
            _P95_DN,
            "dot",
            row_i,
        )
        _add_rail(
            fig,
            x,
            frame["ewma_upper"],
            f"短{window}日 上轨 EWMA",
            _EWMA_UP,
            "solid",
            row_i,
        )
        _add_rail(
            fig,
            x,
            frame["ewma_lower"],
            f"短{window}日 下轨 EWMA",
            _EWMA_DN,
            "solid",
            row_i,
        )
    fig.update_layout(
        title=dict(text="<br>".join(title_lines), font=dict(size=13)),
        height=1680,
        margin=dict(t=150, b=40, l=60, r=20),
        legend=dict(orientation="h", yanchor="top", y=-0.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def _add_rail(fig, x, y, name: str, color: str, dash: str, row: int) -> None:
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y.to_numpy(dtype=float),
            mode="lines",
            name=name,
            line=dict(color=color, width=1.2, dash=dash),
            hovertemplate="%{x|%Y-%m-%d}<br>" + name + " %{y:.4f}<extra></extra>",
        ),
        row=row,
        col=1,
    )


def output_path(out_dir: Path, code: str, name: str, ohlcv: pd.DataFrame) -> Path:
    start = pd.Timestamp(ohlcv.index[0]).strftime("%Y%m%d")
    end = pd.Timestamp(ohlcv.index[-1]).strftime("%Y%m%d")
    return out_dir / f"short_horizon_{code}_{name}_{start}_{end}.html"


def render(html_path: Path, out_dir: Path) -> Path:
    code, name = parse_regime_html_name(html_path)
    _close, ohlcv = load_ohlcv_from_regime_html(html_path)
    frames = {window: preopen_frame(ohlcv["$close"], window) for window in WINDOWS}
    nxt = {window: next_session_rails(ohlcv["$close"], window) for window in WINDOWS}
    fig = build_figure(code=code, name=name, ohlcv=ohlcv, frames=frames, nxt=nxt)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = output_path(out_dir, code, name, ohlcv)
    write_adaptive_html(fig, dest)
    return dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dest = render(args.html, args.out_dir)
    print(dest)


if __name__ == "__main__":
    main()
