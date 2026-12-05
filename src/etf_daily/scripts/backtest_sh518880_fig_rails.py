#!/usr/bin/env python3
"""Fig7–13 rail touch win-rate test for SH518880. Research only.

Pass rules are fixed in ``RULES_MD`` and copied into the report before the
result table. Nothing here changes hold_up, the HTML, or fig7–11 drawing.

Usage::

    PYTHONPATH=src python src/etf_daily/scripts/backtest_sh518880_fig_rails.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --- pass rules (do not tune after seeing SH518880) ---

HOLD = 5
CONFIRM = 20
COST = 0.0010
MIN_N = 30
MIN_SEG = 10
WR_MIN = 0.60
BOOT_B = 1000
BOOT_SEED = 20261126
BH_ALPHA = 0.10
SPLIT = np.datetime64("2020-01-01")
N_PRIMARY = 14

DEFAULT_HTML = Path(
    "/home/huangtuo/temp/plotly_outputs/20261126_SH518880_d5_d10/"
    "regime_transition_SH518880_黄金ETF华安_20130729_20261126_adaptive.html"
)
DEFAULT_OUT = Path(
    "/home/huangtuo/temp/plotly_outputs/20261126_SH518880_d5_d10/"
    "fig7_13_rail_backtest_SH518880.md"
)

PANELS: tuple[tuple[str, float, str], ...] = (
    ("图7", 2.0, "html"),
    ("图8", 1.0, "html"),
    ("图9", 0.5, "html"),
    ("图10", 0.25, "html"),
    ("图11", 1.0 / 12.0, "html"),
    ("图12", 5.0 / 252.0, "preopen"),
    ("图13", 10.0 / 252.0, "preopen"),
)
EWMA_PANELS = frozenset({"图7", "图8", "图9", "图10"})
SIDES = ("下轨", "上轨")

RULES_MD = """\
## 过关规则

规则在读结果之前写死。主判定用回归：下轨之后看涨，上轨之后看跌。沿触轨方向继续走的命中率只作对照，不过关。

- 信号是当日收盘相对轨的位置。成交价是下一根收盘。5 日收益是成交价到其后第 5 根收盘，20 日同理。
- 一笔是一段连续触轨的第一天。从这笔信号日起算的 5 根内不再开新笔。笔数只计 5 日收益算得出来的笔。
- 主样本是因果 P95。图7–图11 用和页面相同的、含当日收盘的路径和分位。图12、图13 用开盘前就知道的轨：路径由截至昨日的窗口外推一天，P95 用截至昨日的残差。页面上含当日收盘的图12、图13 只作对照。
- 下轨的基线是全部可算收益的日子里未来上涨的比例。上轨的基线是这些日子里未来下跌的比例。超额是回归胜率减去这条基线。
- 独立笔数少于 30，或 2013–2019、2020–2026 任一段少于 10 笔：未定。
- 否则要同时满足：5 日回归胜率至少 60%；按日整块重抽 1000 次、种子 20261126，超额的 95% 区间整段在 0 上方；20 日超额与 5 日超额同为正；两段的 5 日超额都为正。
- 14 个主格（7 张图 × 上下两侧）一起做 BH，α = 10%。上面几条都过、BH 未过，标成未调整显著。BH 也过，标成过。
- 扣 10bp 来回成本后的胜率、中位数收益、均值都不参与过关。EWMA 只在图7–图10 的附录里，不过关。
"""


def streak_entries(touch: np.ndarray, hold: int) -> np.ndarray:
    """First bar of each touch run, then skip the next ``hold`` bars."""
    flag = np.asarray(touch, dtype=bool)
    out = np.zeros(flag.shape, dtype=bool)
    step = max(int(hold), 1)
    i = 0
    n = int(flag.size)
    while i < n:
        if flag[i]:
            out[i] = True
            i += step
        else:
            i += 1
    return out


def forward_return(close: np.ndarray, horizon: int) -> np.ndarray:
    """Return from the next close to ``horizon`` closes after that fill.

    ``out[t] = close[t+1+horizon] / close[t+1] - 1``. The signal close at t
    is not the fill.
    """
    px = np.asarray(close, dtype=float)
    n = int(px.size)
    out = np.full(n, np.nan, dtype=float)
    h = int(horizon)
    last = n - 2 - h
    if h < 1 or last < 0:
        return out
    fill = px[1 : last + 2]
    exit_px = px[1 + h : last + 2 + h]
    ok = np.isfinite(fill) & np.isfinite(exit_px) & (fill > 0) & (exit_px > 0)
    out[: last + 1][ok] = exit_px[ok] / fill[ok] - 1.0
    return out


def reversion_hit(side: str, ret: np.ndarray) -> np.ndarray:
    """1 when the forward return goes the mean-reversion way, else 0. NaN stays NaN."""
    r = np.asarray(ret, dtype=float)
    hit = np.full(r.shape, np.nan, dtype=float)
    ok = np.isfinite(r)
    if side == "下轨":
        hit[ok] = (r[ok] > 0.0).astype(float)
    elif side == "上轨":
        hit[ok] = (r[ok] < 0.0).astype(float)
    else:
        raise ValueError(f"unknown side: {side}")
    return hit


def _touch_mask(close: np.ndarray, lower: np.ndarray, upper: np.ndarray, side: str) -> np.ndarray:
    px = np.asarray(close, dtype=float)
    if side == "下轨":
        rail = np.asarray(lower, dtype=float)
        return np.isfinite(px) & np.isfinite(rail) & (px <= rail)
    if side == "上轨":
        rail = np.asarray(upper, dtype=float)
        return np.isfinite(px) & np.isfinite(rail) & (px >= rail)
    raise ValueError(f"unknown side: {side}")


def _rate(flags: np.ndarray) -> float:
    x = np.asarray(flags, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(x.mean())


def _median(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.median(x))


@dataclass
class Cell:
    panel: str
    side: str
    kind: str
    n: int
    win5: float
    base5: float
    excess5: float
    ci_lo: float
    ci_hi: float
    p: float
    excess20: float
    excess_early: float
    excess_late: float
    n_early: int
    n_late: int
    median5: float
    win5_net: float
    day_n: int
    day_win5: float
    verdict: str = ""
    p_bh: float = float("nan")


def _segment_excess(
    dates: np.ndarray,
    entry: np.ndarray,
    hit: np.ndarray,
    base_flag: np.ndarray,
    start: np.datetime64 | None,
    end: np.datetime64 | None,
) -> tuple[int, float]:
    mask = np.ones(dates.shape, dtype=bool)
    if start is not None:
        mask &= dates >= start
    if end is not None:
        mask &= dates < end
    n = int(np.sum(entry & mask & np.isfinite(hit)))
    if n == 0:
        return 0, float("nan")
    win = _rate(hit[entry & mask])
    base = _rate(base_flag[mask])
    if not np.isfinite(win) or not np.isfinite(base):
        return n, float("nan")
    return n, float(win - base)


def _bootstrap_excess(
    base_flag: np.ndarray,
    entry: np.ndarray,
    hit: np.ndarray,
    idx: np.ndarray,
) -> np.ndarray:
    """Day-block resample shared across cells. ``idx`` is (draws, n_days)."""
    sampled_base = base_flag[idx]
    cnt_b = np.isfinite(sampled_base).sum(axis=1)
    sum_b = np.nansum(sampled_base, axis=1)
    base = np.full(idx.shape[0], np.nan, dtype=float)
    ok_b = cnt_b > 0
    base[ok_b] = sum_b[ok_b] / cnt_b[ok_b]
    sampled_entry = entry[idx]
    sampled_hit = hit[idx]
    cnt_h = sampled_entry.sum(axis=1)
    sum_h = np.nansum(np.where(sampled_entry, sampled_hit, 0.0), axis=1)
    rate = np.full(idx.shape[0], np.nan, dtype=float)
    ok_h = cnt_h > 0
    rate[ok_h] = sum_h[ok_h] / cnt_h[ok_h]
    return rate - base


def _ci(diff: np.ndarray) -> tuple[float, float]:
    x = diff[np.isfinite(diff)]
    if x.size < 20:
        return float("nan"), float("nan")
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def _p_one_sided(diff: np.ndarray) -> float:
    x = diff[np.isfinite(diff)]
    if x.size == 0:
        return 1.0
    n_le = int(np.sum(x <= 0.0))
    return float((1 + n_le) / (x.size + 1))


def _bh(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = int(p.size)
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))
    ranked = np.where(np.isfinite(p[order]), p[order], 1.0)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def score_side(
    dates: np.ndarray,
    close: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    side: str,
    *,
    panel: str,
    kind: str,
    idx: np.ndarray | None,
) -> Cell:
    """Score one panel side. ``idx`` is the shared day-block bootstrap index."""
    px = np.asarray(close, dtype=float)
    touch = _touch_mask(px, lower, upper, side)
    entry = streak_entries(touch, HOLD)
    ret5 = forward_return(px, HOLD)
    ret20 = forward_return(px, CONFIRM)
    hit5 = reversion_hit(side, ret5)
    hit20 = reversion_hit(side, ret20)
    usable = entry & np.isfinite(hit5)
    n = int(usable.sum())
    win5 = _rate(hit5[usable])
    if side == "下轨":
        base_flag = np.where(np.isfinite(ret5), (ret5 > 0.0).astype(float), np.nan)
        base20 = np.where(np.isfinite(ret20), (ret20 > 0.0).astype(float), np.nan)
    else:
        base_flag = np.where(np.isfinite(ret5), (ret5 < 0.0).astype(float), np.nan)
        base20 = np.where(np.isfinite(ret20), (ret20 < 0.0).astype(float), np.nan)
    base5 = _rate(base_flag)
    excess5 = float(win5 - base5) if np.isfinite(win5) and np.isfinite(base5) else float("nan")
    usable20 = entry & np.isfinite(hit20)
    win20 = _rate(hit20[usable20])
    b20 = _rate(base20)
    excess20 = float(win20 - b20) if np.isfinite(win20) and np.isfinite(b20) else float("nan")
    n_early, excess_early = _segment_excess(dates, usable, hit5, base_flag, None, SPLIT)
    n_late, excess_late = _segment_excess(dates, usable, hit5, base_flag, SPLIT, None)
    traded = ret5[usable]
    if side == "下轨":
        win5_net = _rate((traded - COST > 0.0).astype(float))
    else:
        win5_net = _rate((-traded - COST > 0.0).astype(float))
    day_hit = hit5[touch & np.isfinite(hit5)]
    ci_lo = ci_hi = float("nan")
    p = 1.0
    if idx is not None and n > 0:
        diff = _bootstrap_excess(base_flag, usable.astype(bool), hit5, idx)
        ci_lo, ci_hi = _ci(diff)
        p = _p_one_sided(diff)
    return Cell(
        panel=panel,
        side=side,
        kind=kind,
        n=n,
        win5=win5,
        base5=base5,
        excess5=excess5,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        p=p,
        excess20=excess20,
        excess_early=excess_early,
        excess_late=excess_late,
        n_early=n_early,
        n_late=n_late,
        median5=_median(ret5[usable]),
        win5_net=win5_net,
        day_n=int(day_hit.size),
        day_win5=_rate(day_hit),
    )


def apply_verdicts(cells: list[Cell]) -> None:
    """Fill ``verdict`` and ``p_bh`` for the 14 primary cells, in place."""
    primary = [c for c in cells if c.kind == "primary"]
    if len(primary) != N_PRIMARY:
        raise RuntimeError(f"expected {N_PRIMARY} primary cells, got {len(primary)}")
    pvals = np.array([c.p if c.n >= MIN_N else 1.0 for c in primary], dtype=float)
    adj = _bh(pvals)
    for cell, p_bh in zip(primary, adj):
        cell.p_bh = float(p_bh)
        cell.verdict = _verdict(cell)


def _verdict(cell: Cell) -> str:
    if cell.n < MIN_N or cell.n_early < MIN_SEG or cell.n_late < MIN_SEG:
        return "未定"
    rules_ok = (
        np.isfinite(cell.win5)
        and cell.win5 >= WR_MIN
        and np.isfinite(cell.ci_lo)
        and cell.ci_lo > 0.0
        and np.isfinite(cell.excess5)
        and cell.excess5 > 0.0
        and np.isfinite(cell.excess20)
        and cell.excess20 > 0.0
        and np.isfinite(cell.excess_early)
        and cell.excess_early > 0.0
        and np.isfinite(cell.excess_late)
        and cell.excess_late > 0.0
    )
    if not rules_ok:
        return "不过"
    if not (np.isfinite(cell.p_bh) and cell.p_bh <= BH_ALPHA):
        return "未调整显著"
    return "过"


def _html_rails(close: pd.Series, years: float) -> tuple[np.ndarray, np.ndarray]:
    from etf_daily.plots.plot_regime_transition_example import (
        _trail_fit_min_bars,
        erp_path_symmetric_envelope,
        rail_min_bars,
        trailing_log_trend_price_path,
    )

    path, _g = trailing_log_trend_price_path(
        close,
        trail_years=float(years),
        min_bars=_trail_fit_min_bars(float(years)),
    )
    upper, lower, _delta = erp_path_symmetric_envelope(
        path, close, min_bars=rail_min_bars(float(years))
    )
    return lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)


def _preopen_rails(close: pd.Series, years: float) -> tuple[np.ndarray, np.ndarray]:
    from etf_daily.lib.short_horizon_bands import MIN_BARS, preopen_frame
    from etf_daily.plots.plot_regime_transition_example import _trail_bar_count

    window = _trail_bar_count(float(years))
    frame = preopen_frame(close, window, min_bars=MIN_BARS)
    return frame["p95_lower"].to_numpy(dtype=float), frame["p95_upper"].to_numpy(dtype=float)


def _ewma_rails(close: pd.Series, years: float) -> tuple[np.ndarray, np.ndarray]:
    from etf_daily.lib.fair_path_research import ewma_scaled_envelope
    from etf_daily.plots.plot_regime_transition_example import (
        _trail_fit_min_bars,
        rail_min_bars,
        trailing_log_trend_price_path,
    )

    path, _g = trailing_log_trend_price_path(
        close,
        trail_years=float(years),
        min_bars=_trail_fit_min_bars(float(years)),
    )
    upper, lower, _delta = ewma_scaled_envelope(
        path, close, min_bars=rail_min_bars(float(years))
    )
    return lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)


def _rails_for(close: pd.Series, years: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == "html":
        return _html_rails(close, years)
    if mode == "preopen":
        return _preopen_rails(close, years)
    raise ValueError(mode)


def _boot_index(n_days: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, int(n_days), size=(BOOT_B, int(n_days)))


def run(close: pd.Series) -> list[Cell]:
    """Score every primary cell, the EWMA appendix, and the HTML/pre-open contrasts."""
    dates = pd.DatetimeIndex(close.index).to_numpy(dtype="datetime64[D]")
    px = close.to_numpy(dtype=float)
    idx = _boot_index(len(px))
    cells: list[Cell] = []
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def rails(name: str, years: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
        key = (name, mode)
        if key not in cache:
            cache[key] = _rails_for(close, years, mode)
        return cache[key]

    for name, years, mode in PANELS:
        lower, upper = rails(name, years, mode)
        for side in SIDES:
            cells.append(
                score_side(
                    dates, px, lower, upper, side,
                    panel=name, kind="primary", idx=idx,
                )
            )
        if name in EWMA_PANELS:
            lo_e, up_e = _ewma_rails(close, years)
            for side in SIDES:
                cells.append(
                    score_side(
                        dates, px, lo_e, up_e, side,
                        panel=name, kind="ewma", idx=None,
                    )
                )
        other = "preopen" if mode == "html" else "html"
        if name in {"图11", "图12", "图13"}:
            lo2, up2 = rails(name, years, other)
            for side in SIDES:
                cells.append(
                    score_side(
                        dates, px, lo2, up2, side,
                        panel=name, kind=other, idx=None,
                    )
                )
    apply_verdicts(cells)
    return cells


def _pct(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value * 100:.1f}%"


def _num(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value * 100:+.2f}%"


def _cell_row(cell: Cell) -> str:
    ci = "—"
    if np.isfinite(cell.ci_lo) and np.isfinite(cell.ci_hi):
        ci = f"{cell.ci_lo * 100:+.2f} 到 {cell.ci_hi * 100:+.2f}"
    bh = "—" if not np.isfinite(cell.p_bh) else f"{cell.p_bh:.3f}"
    verdict = cell.verdict or "—"
    return (
        f"| {cell.panel} | {cell.side} | {cell.n} | {_pct(cell.win5)} | {_pct(cell.base5)} "
        f"| {_num(cell.excess5)} | {ci} | {_num(cell.excess20)} "
        f"| {cell.n_early} / {_num(cell.excess_early)} | {cell.n_late} / {_num(cell.excess_late)} "
        f"| {_num(cell.median5)} | {_pct(cell.win5_net)} | {bh} | {verdict} |"
    )


def _plain_row(cell: Cell) -> str:
    return (
        f"| {cell.panel} | {cell.side} | {cell.n} | {_pct(cell.win5)} | {_pct(cell.base5)} "
        f"| {_num(cell.excess5)} | {_num(cell.median5)} | {cell.day_n} | {_pct(cell.day_win5)} |"
    )


def render_report(close: pd.Series, cells: list[Cell], html_path: Path) -> str:
    start = pd.Timestamp(close.index[0]).date()
    end = pd.Timestamp(close.index[-1]).date()
    primary = [c for c in cells if c.kind == "primary"]
    passed = [c for c in primary if c.verdict == "过"]
    raw = [c for c in primary if c.verdict == "未调整显著"]
    pending = [c for c in primary if c.verdict == "未定"]
    lines = [
        "# SH518880 图7–图13 上下轨胜率",
        "",
        "研究记录。读的是页面里的前复权收盘，轨用和页面同一套路径与因果 P95 重算。不改生产买卖。",
        "",
        f"- 页面：`{html_path}`",
        f"- 样本：{start} 至 {end}，{len(close)} 根",
        f"- 过关 {len(passed)} 格，未调整显著 {len(raw)} 格，未定 {len(pending)} 格，其余为不过。",
        "",
        RULES_MD.rstrip(),
        "",
        "## 主判定",
        "",
        "| 图 | 侧 | 笔数 | 5日胜率 | 基线 | 5日超额 | 超额95%区间 | 20日超额 | 2019前 笔数/超额 | 2020起 笔数/超额 | 5日中位收益 | 扣10bp胜率 | BH p | 结论 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    lines.extend(_cell_row(c) for c in primary)
    lines.extend(["", "## 附录：逐日触轨（重叠，不过关）", ""])
    lines.append("| 图 | 侧 | 笔数 | 5日胜率 | 基线 | 5日超额 | 5日中位收益 | 触轨日数 | 逐日5日胜率 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.extend(_plain_row(c) for c in primary)
    ewma = [c for c in cells if c.kind == "ewma"]
    lines.extend(["", "## 附录：图7–图10 EWMA 轨（不过关）", ""])
    lines.append("| 图 | 侧 | 笔数 | 5日胜率 | 基线 | 5日超额 | 5日中位收益 | 触轨日数 | 逐日5日胜率 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.extend(_plain_row(c) for c in ewma)
    lines.extend(["", "## 附录：图11–图13 另一种轨", ""])
    lines.append("胜率差额是对照轨的 5 日胜率减去主判定的 5 日胜率。不过关。")
    lines.append("图11 的对照是开盘前轨。图12、图13 的对照是含当日收盘的页面轨。")
    lines.append("")
    lines.append("| 图 | 侧 | 主判定轨 | 对照轨 | 对照笔数 | 对照5日胜率 | 对照超额 | 胜率差额 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
    for name, _years, mode in PANELS:
        if name not in {"图11", "图12", "图13"}:
            continue
        other = "preopen" if mode == "html" else "html"
        other_label = "开盘前" if other == "preopen" else "含当日收盘"
        main_label = "含当日收盘" if mode == "html" else "开盘前"
        for side in SIDES:
            main = next(c for c in cells if c.panel == name and c.side == side and c.kind == "primary")
            alt = next(c for c in cells if c.panel == name and c.side == side and c.kind == other)
            gap = (
                float(alt.win5 - main.win5)
                if np.isfinite(alt.win5) and np.isfinite(main.win5)
                else float("nan")
            )
            lines.append(
                f"| {name} | {side} | {main_label} | {other_label} | {alt.n} "
                f"| {_pct(alt.win5)} | {_num(alt.excess5)} | {_num(gap)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    from etf_daily.lib.fair_path_band_signals import load_ohlcv_from_regime_html

    close, _ohlcv = load_ohlcv_from_regime_html(args.html)
    cells = run(close)
    text = render_report(close, cells, args.html)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}")
    for cell in cells:
        if cell.kind == "primary":
            print(f"{cell.panel} {cell.side} n={cell.n} win={cell.win5:.3f} {cell.verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
