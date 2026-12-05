"""Cost accounting, drift rebalance, and no-lookahead checks for the portfolio backtest."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from etf_daily.lib.portfolio_backtest import (
    filter_nonbond,
    SELECTOR_DRAWDOWN,
    SELECTOR_MEDOID,
    SELECTOR_SHARPE,
    BacktestSpec,
    compute_target,
    decide_action,
    eligible_codes,
    project_box,
    run_backtest,
    select_representatives,
    stationary_bootstrap_sharpe_diff,
    summarize,
)


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2022-01-03", periods=n)


def test_trade_cost_is_charged_on_l1_turnover() -> None:
    close = pd.DataFrame({"A": 100.0, "B": 100.0}, index=_dates(8))

    def target(close, name_map, loc, spec, allowed, previous=None, cache=None):
        del close, name_map, spec, allowed, previous, cache
        if loc < 5:
            return pd.Series({"A": 0.5, "B": 0.5})
        return pd.Series({"A": 1.0, "B": 0.0})

    spec = BacktestSpec(rebalance="quarterly", quarter_every=5, cost_bps=10.0, mgmt_fee_bps=0.0)
    result = run_backtest(close, {}, spec, {"A", "B"}, 0, target_fn=target)

    # Each trade moves a full 1.0 of weight, so 10 bp costs 0.001 of NAV.
    assert len(result.events) == 2
    assert result.events[0].turnover == 1.0
    assert result.events[1].turnover == 1.0
    assert result.nav.iloc[0] == pytest.approx(0.999)
    assert result.nav.iloc[5] == pytest.approx(0.999 * 0.999)
    assert result.nav.iloc[-1] == pytest.approx(0.999 * 0.999)
    assert summarize(result)["n_rebalance"] == 2


def test_management_fee_accrues_only_while_invested() -> None:
    close = pd.DataFrame({"A": [100.0, 100.0]}, index=_dates(2))

    def target(close, name_map, loc, spec, allowed, previous=None, cache=None):
        del close, name_map, loc, spec, allowed, previous, cache
        return pd.Series({"A": 1.0})

    # 252 bp a year is 1 bp per trading day.
    spec = BacktestSpec(rebalance="quarterly", quarter_every=10, cost_bps=0.0, mgmt_fee_bps=252.0)
    result = run_backtest(close, {}, spec, {"A"}, 0, target_fn=target)

    assert result.nav.iloc[0] == pytest.approx(1.0)
    assert result.nav.iloc[1] == pytest.approx(1.0 - 0.0001)


def test_hybrid_drift_trades_back_without_reoptimizing() -> None:
    n = 40
    dates = _dates(n)
    close = pd.DataFrame(
        {
            "A": 100.0 * (1.01 ** np.arange(n)),
            "B": np.full(n, 100.0),
        },
        index=dates,
    )

    def target(close, name_map, loc, spec, allowed, previous=None, cache=None):
        del close, name_map, loc, spec, allowed, previous, cache
        return pd.Series({"A": 0.5, "B": 0.5})

    spec = BacktestSpec(
        rebalance="hybrid",
        quarter_every=100,
        min_gap=21,
        drift_abs=0.05,
        drift_rel=0.25,
        cost_bps=0.0,
    )
    result = run_backtest(close, {}, spec, {"A", "B"}, 0, target_fn=target)

    assert result.events[0].kind == "optimize"
    assert result.events[0].date == dates[0]
    drifts = [event for event in result.events if event.kind == "drift"]
    assert drifts, "价格拉开后应该触发一次调回"
    assert all(event.kind == "drift" for event in result.events[1:])
    assert drifts[0].max_abs_drift > 0.05
    gap = dates.get_indexer([drifts[0].date])[0]
    assert gap >= 21
    assert drifts[0].weights["A"] == pytest.approx(0.5)


def test_relative_drift_can_fire_before_the_absolute_band() -> None:
    n = 40
    dates = _dates(n)
    close = pd.DataFrame(
        {
            "A": np.full(n, 100.0),
            "B": 100.0 * (0.99 ** np.arange(n)),
        },
        index=dates,
    )

    def target(close, name_map, loc, spec, allowed, previous=None, cache=None):
        del close, name_map, loc, spec, allowed, previous, cache
        return pd.Series({"A": 0.05, "B": 0.95})

    spec = BacktestSpec(
        rebalance="hybrid",
        quarter_every=100,
        min_gap=21,
        drift_abs=0.05,
        drift_rel=0.25,
        cost_bps=0.0,
    )
    result = run_backtest(close, {}, spec, {"A", "B"}, 0, target_fn=target)
    drift = next(event for event in result.events if event.kind == "drift")
    assert drift.max_abs_drift < 0.05
    assert drift.max_rel_drift > 0.25


def test_decide_action_respects_the_gap_and_the_calendar() -> None:
    spec = BacktestSpec(rebalance="hybrid", quarter_every=63, min_gap=21, drift_abs=0.05, drift_rel=0.25)
    current = pd.Series({"A": 0.8, "B": 0.2})
    target = pd.Series({"A": 0.5, "B": 0.5})
    assert decide_action(0, 0, spec, current, target, None) == "optimize"
    assert decide_action(10, 0, spec, current, target, 0) is None
    assert decide_action(21, 0, spec, current, target, 0) == "drift"
    assert decide_action(63, 0, spec, current, target, 60) == "optimize"

    quarterly = BacktestSpec(rebalance="quarterly", quarter_every=63)
    assert decide_action(21, 0, quarterly, current, target, 0) is None
    drift = BacktestSpec(rebalance="drift", min_gap=21, drift_abs=0.05, drift_rel=0.25)
    assert decide_action(21, 0, drift, current, target, 0) == "optimize"


def test_bond_in_the_name_is_excluded_when_the_domain_classifier_misses_it() -> None:
    kept = filter_nonbond(
        ["SH510300", "SZ159600", "SH511010"],
        {
            "SH510300": "沪深300ETF华泰柏瑞",
            "SZ159600": "科创债ETF嘉实",
            "SH511010": "国债ETF国泰",
        },
    )
    assert kept == ["SH510300"]


def test_names_need_a_full_price_window_before_they_are_eligible() -> None:
    close = pd.DataFrame({"A": 1.0, "B": 1.0}, index=_dates(300))
    close.iloc[:100, 1] = np.nan
    allowed = {"A", "B"}
    assert eligible_codes(close, 120, 60, allowed) == ["A"]
    assert eligible_codes(close, 200, 60, allowed) == ["A", "B"]


def test_project_box_hits_bounds_and_sums_to_one() -> None:
    weights = project_box(pd.Series({"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}), 0.05, 0.25)
    assert weights.sum() == pytest.approx(1.0)
    assert weights.max() <= 0.25 + 1e-8
    assert weights.min() >= 0.05 - 1e-8


def test_sharpe_and_drawdown_selectors_pick_different_names() -> None:
    rng = np.random.default_rng(1)
    n = 160
    factor_a = rng.normal(0.0, 0.01, n)
    factor_b = rng.normal(0.0, 0.01, n)
    returns = pd.DataFrame(
        {
            "A": factor_a + rng.normal(0.0001, 0.001, n),
            "B": factor_a + rng.normal(0.0020, 0.001, n),
            "C": factor_b + rng.normal(0.0002, 0.001, n),
            "D": factor_b + rng.normal(0.0002, 0.001, n),
        }
    )
    # A shallow extra loss keeps D in C's cluster, but makes its drawdown worse.
    returns["D"] = returns["C"]
    returns.iloc[40:55, returns.columns.get_loc("D")] -= 0.004
    name_map = {code: code for code in returns.columns}
    spec = BacktestSpec(dist_t=0.8, train_days=n)
    sharpe_names = set(select_representatives(returns, name_map, replace(spec, selector=SELECTOR_SHARPE)))
    drawdown_names = set(select_representatives(returns, name_map, replace(spec, selector=SELECTOR_DRAWDOWN)))
    medoid_names = set(select_representatives(returns, name_map, replace(spec, selector=SELECTOR_MEDOID)))
    assert "B" in sharpe_names
    assert "A" not in sharpe_names
    assert "C" in drawdown_names
    assert "D" not in drawdown_names
    assert medoid_names <= {"A", "B", "C", "D"}
    assert len(medoid_names) == 2


def test_target_ignores_prices_after_the_decision_date() -> None:
    rng = np.random.default_rng(4)
    n = 280
    factor_a = rng.normal(0.0003, 0.01, n)
    factor_b = rng.normal(0.0001, 0.012, n)
    columns = {}
    for offset, factor in enumerate((factor_a, factor_b)):
        for j in range(3):
            columns[f"S{offset}{j}"] = 100 * np.cumprod(1 + factor + rng.normal(0, 0.002, n))
    close = pd.DataFrame(columns, index=_dates(n))
    name_map = {code: code for code in close.columns}
    allowed = set(close.columns)
    spec = BacktestSpec(
        n_holdings=4,
        train_days=80,
        min_weight=0.05,
        max_weight=0.40,
        selector=SELECTOR_MEDOID,
        rebalance="quarterly",
    )
    loc = 200
    full = compute_target(close, name_map, loc, spec, allowed)
    truncated = compute_target(close.iloc[: loc + 1].copy(), name_map, loc, spec, allowed)
    mutated = close.copy()
    mutated.iloc[loc + 1 :] *= 3.0
    shocked = compute_target(mutated, name_map, loc, spec, allowed)
    pd.testing.assert_series_equal(full.weights.sort_index(), truncated.weights.sort_index(), atol=1e-8)
    pd.testing.assert_series_equal(full.weights.sort_index(), shocked.weights.sort_index(), atol=1e-8)
    assert abs(full.weights.sum() - 1.0) < 1e-6
    assert len(full.weights) <= spec.n_holdings


def test_bootstrap_interval_covers_zero_for_identical_series() -> None:
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0.0004, 0.01, 200))
    diff = stationary_bootstrap_sharpe_diff(series, series, n_boot=80, block=10, seed=1)
    assert diff["diff"] == pytest.approx(0.0)
    assert diff["lo"] <= 0.0 <= diff["hi"]
