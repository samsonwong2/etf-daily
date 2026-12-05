#!/usr/bin/env python3
"""One offline page: gold HMM price bands for the next 5, 10, and 20 sessions.

Reads the same forward-adjusted OHLCV as figure 1. Does not change the
regime HTML, hold_up, or the daily commands.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from etf_daily.lib.hmm_short_horizon import (
    HmmShortHorizonConfig,
    McSimulationOptions,
    _mc_sigma_scale,
    fit_hmm_2state,
    filtered_state_probs,
    simulate_hmm_paths,
)
from etf_daily.lib.price_jump_flags import drop_split_log_returns
from etf_daily.plots.plot_regime_transition_example import load_qlib_ohlcv

HORIZONS = (5, 10, 20)
HISTORY_BARS = 60
VOLUME_MEAN_BARS = 20
DEFAULT_CODE = "SH518880"
DEFAULT_END = "2026-11-26"
DEFAULT_OUT = Path(
    "/home/huangtuo/temp/plotly_outputs/20261126_from_listing/"
    "SH518880_hmm_prob_forecast.html"
)


def _load_ohlcv(code: str, end: str) -> pd.DataFrame:
    frame = load_qlib_ohlcv(
        code,
        "2013-01-01",
        end,
        clip_to_window=False,
    )
    frame = frame[frame["datetime"] <= pd.Timestamp(end)].copy()
    frame = frame.dropna(subset=["$close"]).sort_values("datetime")
    if frame.empty:
        raise ValueError(f"no close for {code} through {end}")
    return frame.reset_index(drop=True)


def _forecast_prices(
    last_close: float,
    returns: np.ndarray,
    fit,
    cfg: HmmShortHorizonConfig,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    regime_pi = filtered_state_probs(
        fit, returns, lookback=cfg.regime_filter_lookback
    )
    fit_for_mc = fit
    if not np.allclose(regime_pi, fit.pi_filt):
        fit_for_mc = replace(fit, pi_filt=regime_pi.astype(float))
    mc_opts = McSimulationOptions(
        zero_mean=cfg.mc_zero_mean,
        sigma_scale=_mc_sigma_scale(returns, cfg),
    )
    steps = simulate_hmm_paths(
        fit_for_mc,
        horizon,
        cfg.mc_samples,
        cfg.mc_seed + horizon,
        mc_opts=mc_opts,
    )
    if steps.size == 0:
        raise RuntimeError(f"HMM simulation failed for horizon {horizon}")
    cum = np.cumsum(steps, axis=1)
    mean = last_close * np.exp(cum.mean(axis=0))
    low = last_close * np.exp(np.quantile(cum, 0.05, axis=0))
    high = last_close * np.exp(np.quantile(cum, 0.95, axis=0))
    return mean, low, high


def _labels(history: pd.DataFrame, horizon: int) -> tuple[list[str], list[str]]:
    hist = [d.strftime("%Y-%m-%d") for d in history["datetime"]]
    future = [f"第{k}个交易日" for k in range(1, horizon + 1)]
    return hist, future


def _one_figure(
    history: pd.DataFrame,
    horizon: int,
    mean: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    volume_forecast: float,
    asof: pd.Timestamp,
    regime: str,
) -> go.Figure:
    hist_x, fut_x = _labels(history, horizon)
    last_x = hist_x[-1]
    last_close = float(history["$close"].iloc[-1])
    band_x = [last_x, *fut_x]
    mean_y = [last_close, *mean.tolist()]
    low_y = [last_close, *low.tolist()]
    high_y = [last_close, *high.tolist()]
    band_text = [f"{lo:.3f}–{hi:.3f}" for lo, hi in zip(low_y, high_y)]
    first_low = float(low[0])
    first_high = float(high[0])
    vol_y = [volume_forecast] * horizon

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
        subplot_titles=("收盘价", "成交量"),
    )
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=history["$close"],
            mode="lines",
            name="历史收盘",
            line=dict(color="#1f77b4", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=band_x,
            y=high_y,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=band_x,
            y=low_y,
            mode="lines",
            name="5%–95%",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(255,127,14,0.28)",
            customdata=band_text,
            hovertemplate="5%–95%：%{customdata}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[fut_x[0], fut_x[0]],
            y=[first_low, first_high],
            mode="markers+text",
            name="第1个交易日区间",
            text=[f"{first_low:.3f}", f"{first_high:.3f}"],
            textposition=["bottom center", "top center"],
            textfont=dict(color="#d35400", size=12),
            marker=dict(color="#d35400", size=8, symbol="line-ew"),
            hovertemplate="第1个交易日 %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=band_x,
            y=mean_y,
            mode="lines",
            name="路径均值",
            line=dict(color="#ff7f0e", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=hist_x,
            y=history["$volume"],
            name="历史成交量",
            marker_color="rgba(23,190,207,0.75)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=fut_x,
            y=vol_y,
            name="预测成交量（近20日均值，非隐马氏）",
            marker_color="rgba(255,127,14,0.75)",
        ),
        row=2,
        col=1,
    )
    order = hist_x + fut_x
    for row in (1, 2):
        fig.add_vline(
            x=last_x,
            line_dash="dash",
            line_color="#d62728",
            line_width=1.2,
            row=row,
            col=1,
        )
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=order,
            tickangle=-40,
            tickvals=order[::8] + [last_x],
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="价格", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)
    fig.update_layout(
        title=(
            f"黄金ETF华安 SH518880　未来 {horizon} 个交易日"
            f"<br><sup>截止 {asof:%Y-%m-%d} · 当前{regime} · "
            f"第1个交易日 {first_low:.3f}–{first_high:.3f} · "
            f"橙色带为 2000 条路径的 5%–95%"
            f"</sup>"
        ),
        height=640,
        margin=dict(l=60, r=24, t=88, b=80),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
        barmode="overlay",
        template="plotly_white",
    )
    return fig


def _regime_label(fit, returns: np.ndarray, cfg: HmmShortHorizonConfig) -> str:
    pi = filtered_state_probs(fit, returns, lookback=cfg.regime_filter_lookback)
    if not fit.regime_separated:
        return "两态未分离"
    return "高波动" if float(pi[-1]) >= float(pi[0]) else "低波动"


def build_page(code: str, end: str) -> tuple[str, pd.Timestamp]:
    ohlcv = _load_ohlcv(code, end)
    asof = pd.Timestamp(ohlcv["datetime"].iloc[-1])
    close = pd.Series(
        ohlcv["$close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(ohlcv["datetime"]),
    )
    cfg = HmmShortHorizonConfig()
    returns = drop_split_log_returns(
        close,
        end=asof,
        lookback_days=cfg.train_window,
        split_threshold=cfg.split_threshold,
    )
    fit = fit_hmm_2state(returns, cfg)
    if not fit.reliable:
        raise RuntimeError(f"HMM fit failed: {fit.flags}")
    regime = _regime_label(fit, returns, cfg)
    history = ohlcv.iloc[-HISTORY_BARS:].reset_index(drop=True)
    vol_window = ohlcv["$volume"].iloc[-VOLUME_MEAN_BARS:]
    volume_forecast = float(pd.to_numeric(vol_window, errors="coerce").mean())
    if not math.isfinite(volume_forecast):
        raise RuntimeError("recent volume mean is not finite")
    last_close = float(history["$close"].iloc[-1])

    sections = [
        "<!DOCTYPE html>",
        "<html lang='zh'>",
        "<head><meta charset='utf-8'>",
        "<title>黄金ETF华安 隐马氏概率预测</title>",
        "<style>body{font-family:sans-serif;margin:16px;} p{color:#444;max-width:920px;}</style>",
        "</head><body>",
        "<h1>黄金ETF华安 SH518880 隐马氏概率预测</h1>",
        (
            f"<p>截止 {asof:%Y-%m-%d} 收盘 {last_close:.3f}，当前{regime}。"
            "三张图分别是未来 5、10、20 个交易日。"
            "历史收盘和成交量与图1同一套前复权日线。"
            "橙色带是 2000 条路径每天的 5% 到 95%，不是最小到最大。"
            "路径均值贴近最后收盘，因为模拟把平均涨跌设成 0。"
            "橙色成交量柱是近 20 日成交量的平均，不是隐马氏模型的输出。"
            "横轴上「第k个交易日」是最后一根已实现 K 线之后的第 k 个交易日，没有编造日历日期。</p>"
        ),
    ]
    for i, horizon in enumerate(HORIZONS):
        mean, low, high = _forecast_prices(last_close, returns, fit, cfg, horizon)
        fig = _one_figure(
            history, horizon, mean, low, high, volume_forecast, asof, regime
        )
        sections.append(
            fig.to_html(
                full_html=False,
                include_plotlyjs=True if i == 0 else False,
            )
        )
    sections.append("</body></html>")
    return "\n".join(sections), asof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default=DEFAULT_CODE)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    html, asof = build_page(args.code, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} as-of {asof:%Y-%m-%d}")


if __name__ == "__main__":
    main()
