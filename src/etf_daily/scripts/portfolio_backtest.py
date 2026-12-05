#!/usr/bin/env python3
"""回测约 7 只 ETF 的组合：三种选代表、四种再平衡、交易成本。

默认跑一组对照，而不是所有参数的全排列：

* 选代表（medoid / 夏普 / 回撤）× 再平衡（季度 / 偏离 / 混合 / 月度），成本 0 和 5 bp，优化器是收益/CDaR
* 同一混合规则下，再比最小 CDaR 和 HRP（成本 5 bp）
* medoid + 混合再补 2 bp 和 10 bp，以及一档把成本写进优化器的对照

管理费默认 0。样本外默认 2 年，之前再留 252 个交易日做估计。

::

    etf-daily portfolio-backtest --asof 2026-11-10
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from etf_daily.data.fund_names import load_fund_name_map, normalize_code
from etf_daily.hrp.dendrogram import load_cluster_mapping_codes
from etf_daily.lib.portfolio_backtest import (
    OPT_MAX_RATIO,
    OPTIMIZERS,
    REBALANCES,
    SELECTOR_MEDOID,
    SELECTORS,
    BacktestSpec,
    buy_and_hold_target,
    default_study_specs,
    equal_weight_target,
    filter_nonbond,
    nav_frame,
    oos_start_index,
    run_backtest,
    stationary_bootstrap_sharpe_diff,
    summarize,
    weights_frame,
    write_report,
)
from etf_daily.paths import (
    CLUSTER_MAPPING_SELECTED_TXT,
    FUND_LIST_CSV,
    QLIB_PROVIDER_URI,
)
from etf_daily.pool.builder.data_loading import load_data

BENCHMARK = "SH510300"
PACK_ROOT = Path.home() / "temp" / "decision_packs"


def _parse_asof(text: str) -> pd.Timestamp:
    raw = text.strip()
    if len(raw) == 8 and raw.isdigit():
        raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    stamp = pd.Timestamp(raw)
    if pd.isna(stamp):
        raise argparse.ArgumentTypeError(f"无法解析日期: {text}")
    return stamp


def load_panel(
    asof: pd.Timestamp,
    oos_years: float,
    *,
    provider_uri: str,
    cluster_txt: Path,
    fund_list: Path,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Forward-adjusted close from qlib, long enough for ``oos_years`` plus the training window."""
    codes = list(load_cluster_mapping_codes(cluster_txt))
    name_map = load_fund_name_map(fund_list)
    nonbond = filter_nonbond(codes, name_map)
    universe = list(dict.fromkeys([*nonbond, BENCHMARK]))
    start = (asof - pd.DateOffset(years=int(oos_years), days=450)).strftime("%Y-%m-%d")
    end = asof.strftime("%Y-%m-%d")
    close, _ = load_data(universe, provider_uri, (start, end))
    close = close.copy()
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()
    close = close.loc[close.index <= asof]
    close.columns = [normalize_code(column) for column in close.columns]
    if close.columns.duplicated().any():
        close = close.T.groupby(level=0).first().T
        close.index = pd.to_datetime(close.index)
    present = [code for code in nonbond if code in close.columns]
    return close, name_map, present


def _specs_from_args(args: argparse.Namespace) -> list[BacktestSpec]:
    base = BacktestSpec(
        n_holdings=args.n,
        train_days=args.train_days,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
        mgmt_fee_bps=args.mgmt_fee_bps,
    )
    full = (
        args.selector == "all"
        and args.rebalance == "all"
        and args.optimizer == "all"
        and args.cost_bps is None
        and not args.consider_cost
    )
    if full:
        return default_study_specs(base)
    selectors = SELECTORS if args.selector == "all" else (args.selector,)
    rebalances = REBALANCES if args.rebalance == "all" else (args.rebalance,)
    optimizers = OPTIMIZERS if args.optimizer == "all" else (args.optimizer,)
    costs = (0.0, 5.0) if args.cost_bps is None else (args.cost_bps,)
    specs = [
        replace(base, selector=selector, rebalance=rebalance, optimizer=optimizer, cost_bps=cost)
        for selector in selectors
        for rebalance in rebalances
        for optimizer in optimizers
        for cost in costs
    ]
    if args.consider_cost:
        specs = [replace(spec, consider_cost=True) for spec in specs]
    return specs


def _benchmarks(base: BacktestSpec, costs: list[float]) -> list[BacktestSpec]:
    rows = [
        replace(base, rebalance="quarterly", cost_bps=cost, label=f"equal_pool/quarterly/bps{cost:g}")
        for cost in costs
    ]
    rows.append(replace(base, rebalance="quarterly", cost_bps=0.0, label=BENCHMARK))
    return rows


def _focus_names(summary: pd.DataFrame) -> list[str]:
    wanted = []
    for selector in SELECTORS:
        key = f"{selector}/{OPT_MAX_RATIO}/hybrid/bps5"
        if key in set(summary["name"]):
            wanted.append(key)
    for label in ("equal_pool/quarterly/bps5", "equal_pool/quarterly/bps0", BENCHMARK):
        if label in set(summary["name"]):
            wanted.append(label)
    return wanted


def _bootstrap(results: dict[str, object], n_boot: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cost in (0.0, 5.0):
        base_key = f"{SELECTOR_MEDOID}/{OPT_MAX_RATIO}/hybrid/bps{cost:g}"
        base = results.get(base_key)
        if base is None:
            continue
        for selector in ("sharpe", "drawdown"):
            other_key = f"{selector}/{OPT_MAX_RATIO}/hybrid/bps{cost:g}"
            other = results.get(other_key)
            if other is None:
                continue
            diff = stationary_bootstrap_sharpe_diff(base.returns, other.returns, n_boot=n_boot)
            rows.append(
                {
                    "base": base_key,
                    "other": other_key,
                    "cost_bps": cost,
                    "sharpe_diff": diff["diff"],
                    "lo": diff["lo"],
                    "hi": diff["hi"],
                    "n_boot": int(diff["n_boot"]),
                }
            )
    return rows


def _print_table(summary: pd.DataFrame) -> None:
    show = [
        "name",
        "ann_return",
        "sharpe",
        "max_dd",
        "cdar",
        "annual_l1",
        "cost_drag",
        "mean_jaccard",
        "mean_corr",
        "sharpe_h1",
        "sharpe_h2",
    ]
    present = [column for column in show if column in summary.columns]
    with pd.option_context("display.max_rows", 80, "display.width", 160, "display.float_format", lambda v: f"{v: .3f}"):
        print(summary[present].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ETF 组合滚动回测（无前视聚类 + 再平衡 + 交易成本）")
    parser.add_argument("--asof", required=True, type=_parse_asof, help="截止日期，YYYY-MM-DD 或 YYYYMMDD")
    parser.add_argument("--oos-years", type=float, default=2.0)
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--train-days", type=int, default=252)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--max-weight", type=float, default=0.25)
    parser.add_argument("--selector", default="all", choices=[*SELECTORS, "all"])
    parser.add_argument("--optimizer", default="all", choices=[*OPTIMIZERS, "all"])
    parser.add_argument("--rebalance", default="all", choices=[*REBALANCES, "all"])
    parser.add_argument("--cost-bps", type=float, default=None, help="指定则只跑这一档；默认跑对照里的成本网格")
    parser.add_argument("--mgmt-fee-bps", type=float, default=0.0)
    parser.add_argument("--consider-cost", action="store_true", help="优化时把成本摊进预期收益")
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--provider-uri", default=str(QLIB_PROVIDER_URI))
    parser.add_argument("--cluster-mapping", type=Path, default=CLUSTER_MAPPING_SELECTED_TXT)
    parser.add_argument("--fund-list", type=Path, default=FUND_LIST_CSV)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    close, name_map, allowed_list = load_panel(
        args.asof,
        args.oos_years,
        provider_uri=args.provider_uri,
        cluster_txt=args.cluster_mapping,
        fund_list=args.fund_list,
    )
    if close.empty or len(allowed_list) < 2:
        print("价格面板为空，或非债 ETF 不足 2 只", file=sys.stderr)
        return 1
    oos_start = oos_start_index(pd.DatetimeIndex(close.index), args.asof, args.oos_years, args.train_days)
    allowed = set(allowed_list)
    print(
        f"价格 {close.index[0].date()} ~ {close.index[-1].date()}，"
        f"非债 {len(allowed_list)} 只，样本外从 {close.index[oos_start].date()} 起 "
        f"（{len(close) - oos_start} 个交易日）"
    )

    specs = _specs_from_args(args)
    cache: dict = {}
    results = []
    for spec in specs:
        print(f"跑 {spec.key()} ...", flush=True)
        results.append(run_backtest(close, name_map, spec, allowed, oos_start, cache=cache))

    cost_levels = sorted({spec.cost_bps for spec in specs if not spec.consider_cost})
    bench_base = replace(specs[0], consider_cost=False, selector=SELECTOR_MEDOID, optimizer=OPT_MAX_RATIO)
    for spec in _benchmarks(bench_base, cost_levels or [0.0]):
        target = buy_and_hold_target(BENCHMARK) if spec.label == BENCHMARK else equal_weight_target
        if spec.label == BENCHMARK and BENCHMARK not in close.columns:
            print(f"跳过 {BENCHMARK}：价格里没有这只")
            continue
        bench_allowed = allowed if spec.label != BENCHMARK else {BENCHMARK}
        print(f"跑 {spec.key()} ...", flush=True)
        results.append(
            run_backtest(close, name_map, spec, bench_allowed, oos_start, target_fn=target, cache=cache)
        )

    summary = pd.DataFrame([summarize(result) for result in results])
    by_name = {result.spec.key(): result for result in results}
    boot = _bootstrap(by_name, args.bootstrap) if args.bootstrap else []
    tag = args.asof.strftime("%Y%m%d")
    out = args.out or (PACK_ROOT / tag / "portfolio_backtest")
    focus = _focus_names(summary)
    write_report(
        out,
        summary,
        nav_frame(results),
        weights_frame(results, name_map),
        title=f"ETF 组合回测 {tag}",
        focus=focus,
        bootstrap_rows=boot,
    )
    _print_table(summary)
    if boot:
        print("\n夏普差（other - medoid）:")
        print(pd.DataFrame(boot).to_string(index=False))
    print(f"\n写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
