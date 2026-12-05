"""Point-in-time ETF portfolio backtest.

Each rebalance uses only the trailing return window. Cluster labels come from
``domain_ward_labels`` (same Ward distance cut as the d080 dendrogram). One
name is kept per non-bond cluster, then a two-stage optimizer picks about
``n_holdings`` names and applies weight bounds.

Transaction costs are charged on the realized book: ``cost_bps * sum(|dw|)``.
Management fees default to 0 because the close already nets fund fees out.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd
from skfolio import RiskMeasure
from skfolio.moments import ShrunkMu
from skfolio.optimization import HierarchicalRiskParity, MeanRisk, ObjectiveFunction
from skfolio.portfolio import Portfolio
from skfolio.prior import EmpiricalPrior

from etf_daily.hrp.dendrogram import (
    DEFAULT_MIN_CORR,
    DOMAIN_BOND,
    classify_cluster_domain,
    corr_medoid,
    domain_ward_labels,
)

SELECTOR_MEDOID = "medoid"
SELECTOR_SHARPE = "sharpe"
SELECTOR_DRAWDOWN = "drawdown"
SELECTORS = (SELECTOR_MEDOID, SELECTOR_SHARPE, SELECTOR_DRAWDOWN)

OPT_MAX_RATIO = "max_ratio_cdar"
OPT_MIN_CDAR = "min_cdar"
OPT_HRP = "hrp"
OPTIMIZERS = (OPT_MAX_RATIO, OPT_MIN_CDAR, OPT_HRP)

REBALANCE_QUARTERLY = "quarterly"
REBALANCE_MONTHLY = "monthly"
REBALANCE_DRIFT = "drift"
REBALANCE_HYBRID = "hybrid"
REBALANCES = (
    REBALANCE_QUARTERLY,
    REBALANCE_DRIFT,
    REBALANCE_HYBRID,
    REBALANCE_MONTHLY,
)

ANNUALIZATION = 252
TargetFn = Callable[..., "TargetDecision | pd.Series"]


@dataclass(frozen=True)
class BacktestSpec:
    n_holdings: int = 7
    train_days: int = 252
    min_weight: float = 0.05
    max_weight: float = 0.25
    l2_coef: float = 0.01
    dist_t: float = 0.8
    selector: str = SELECTOR_MEDOID
    optimizer: str = OPT_MAX_RATIO
    rebalance: str = REBALANCE_HYBRID
    cost_bps: float = 0.0
    mgmt_fee_bps: float = 0.0
    drift_abs: float = 0.05
    drift_rel: float = 0.25
    min_gap: int = 21
    quarter_every: int = 63
    month_every: int = 21
    consider_cost: bool = False
    label: str = ""

    def key(self) -> str:
        if self.label:
            return self.label
        flag = "+costaware" if self.consider_cost else ""
        return f"{self.selector}/{self.optimizer}/{self.rebalance}/bps{self.cost_bps:g}{flag}"


@dataclass
class TargetDecision:
    weights: pd.Series
    avg_corr: float


@dataclass
class RebalanceEvent:
    date: pd.Timestamp
    kind: str
    weights: pd.Series
    turnover: float
    cost: float
    avg_corr: float
    max_abs_drift: float
    max_rel_drift: float


@dataclass
class BacktestResult:
    spec: BacktestSpec
    returns: pd.Series
    nav: pd.Series
    gross_nav: pd.Series
    events: list[RebalanceEvent]


def _is_bond(code: str, name_map: dict[str, str]) -> bool:
    """Domain classifier plus a name check.

    ``classify_cluster_domain`` misses names like 科创债 (the pattern looks for
    国债 / 债券 / 货币, not a bare 债). Those still cannot be held.
    """
    name = name_map.get(code, "")
    if "债" in name:
        return True
    return classify_cluster_domain(code, name) == DOMAIN_BOND


def filter_nonbond(codes: list[str] | tuple[str, ...], name_map: dict[str, str]) -> list[str]:
    """Drop bond ETFs before clustering."""
    return [code for code in codes if not _is_bond(code, name_map)]


def _complete_prices(
    close: pd.DataFrame,
    loc: int,
    train_days: int,
    allowed: set[str],
) -> pd.DataFrame:
    """Prices from ``loc - train_days`` through ``loc``. Empty when the window is not in sample."""
    start = loc - int(train_days)
    if start < 0 or loc < 0 or loc >= len(close):
        return pd.DataFrame()
    prices = close.iloc[start : loc + 1]
    cols = [c for c in prices.columns if c in allowed]
    if not cols:
        return pd.DataFrame()
    prices = prices[cols]
    valid = [
        c
        for c in prices.columns
        if bool(prices[c].notna().all()) and bool((prices[c] > 0).all())
    ]
    if not valid:
        return pd.DataFrame()
    return prices[valid]


def training_returns(
    close: pd.DataFrame,
    loc: int,
    train_days: int,
    allowed: set[str],
) -> pd.DataFrame:
    """Trailing ``train_days`` returns ending at ``loc`` inclusive. No rows after ``loc``."""
    prices = _complete_prices(close, loc, train_days, allowed)
    if prices.empty:
        return pd.DataFrame()
    rets = prices.pct_change().iloc[1:]
    rets = rets.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="any")
    if rets.empty:
        return rets
    vol = rets.std(ddof=1)
    return rets.loc[:, vol > 1e-8]


def eligible_codes(close: pd.DataFrame, loc: int, train_days: int, allowed: set[str]) -> list[str]:
    """Names with a complete positive price window, i.e. listed long enough by ``loc``."""
    prices = _complete_prices(close, loc, train_days, allowed)
    return list(prices.columns)


def _sharpe(returns: pd.Series) -> float:
    sd = float(returns.std(ddof=1))
    if not np.isfinite(sd) or sd <= 1e-12:
        return -1e9
    return float(returns.mean()) / sd * np.sqrt(ANNUALIZATION)


def _max_drawdown(returns: pd.Series) -> float:
    """Positive magnitude of the worst peak-to-trough loss."""
    nav = (1.0 + returns).cumprod()
    drawdown = nav / nav.cummax() - 1.0
    loss = float(-drawdown.min())
    if not np.isfinite(loss):
        return 1e9
    return loss


def pick_representative(
    members: list[str],
    returns: pd.DataFrame,
    corr: pd.DataFrame,
    selector: str,
) -> str:
    if len(members) == 1 or selector == SELECTOR_MEDOID:
        return corr_medoid(members, corr)
    if selector == SELECTOR_SHARPE:
        return max(members, key=lambda code: _sharpe(returns[code]))
    if selector == SELECTOR_DRAWDOWN:
        return min(members, key=lambda code: (_max_drawdown(returns[code]), -_sharpe(returns[code])))
    raise ValueError(f"unknown selector: {selector}")


def select_representatives(
    returns: pd.DataFrame,
    name_map: dict[str, str],
    spec: BacktestSpec,
) -> list[str]:
    """One non-bond name per Ward cluster. Bonds are dropped even if they slipped into ``returns``."""
    if returns.shape[1] == 0:
        return []
    labels, domains, corr = domain_ward_labels(
        returns,
        name_map,
        dist_t=spec.dist_t,
        min_corr=DEFAULT_MIN_CORR,
    )
    chosen: list[str] = []
    for _, members_idx in labels.groupby(labels).groups.items():
        members = [str(code) for code in members_idx if not _is_bond(str(code), name_map)]
        if not members:
            continue
        chosen.append(pick_representative(members, returns, corr, spec.selector))
    # Preserve order while dropping a name that is the medoid of two tiny clusters.
    return list(dict.fromkeys(chosen))


def _feasible_bounds(n_assets: int, min_weight: float, max_weight: float) -> tuple[float, float]:
    if n_assets <= 1:
        return 0.0, 1.0
    lo = float(min_weight)
    hi = float(max_weight)
    if n_assets * hi < 1.0:
        hi = 1.0 / n_assets
    if n_assets * lo > 1.0:
        lo = 1.0 / n_assets
    if lo > hi:
        lo = hi
    return lo, hi


def project_box(weights: pd.Series, min_weight: float, max_weight: float) -> pd.Series:
    """Project positive weights onto the simplex with box bounds."""
    index = weights.index
    values = np.clip(weights.to_numpy(dtype=float), 0.0, None)
    if not np.isfinite(values).all() or float(values.sum()) <= 0:
        values = np.ones(len(index), dtype=float)
    values = values / values.sum()
    lo, hi = _feasible_bounds(len(values), min_weight, max_weight)
    if len(values) == 1:
        return pd.Series([1.0], index=index, dtype=float)
    clipped = np.clip(values, lo, hi)
    for _ in range(len(clipped) + 8):
        gap = 1.0 - float(clipped.sum())
        if abs(gap) < 1e-10:
            break
        if gap > 0:
            free = clipped < hi - 1e-12
            room = hi - clipped
        else:
            free = clipped > lo + 1e-12
            room = clipped - lo
        if not np.any(free):
            break
        capacity = float(room[free].sum())
        if capacity <= 1e-15:
            break
        step = min(abs(gap), capacity)
        clipped[free] += np.sign(gap) * step * (room[free] / capacity)
    total = float(clipped.sum())
    if total > 0 and abs(total - 1.0) > 1e-8:
        clipped = clipped / total
    return pd.Series(clipped, index=index, dtype=float)


def _cost_horizon(spec: BacktestSpec) -> int:
    if spec.rebalance == REBALANCE_MONTHLY:
        return max(int(spec.month_every), 1)
    if spec.rebalance == REBALANCE_DRIFT:
        return max(int(spec.min_gap), 1)
    return max(int(spec.quarter_every), 1)


def _fit_mean_risk(
    sample: pd.DataFrame,
    spec: BacktestSpec,
    *,
    min_weight: float,
    max_weight: float,
    previous: pd.Series | None,
) -> pd.Series:
    kwargs: dict[str, object] = {
        "risk_measure": RiskMeasure.CDAR,
        "min_weights": min_weight,
        "max_weights": max_weight,
    }
    if spec.optimizer == OPT_MAX_RATIO:
        kwargs.update(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            prior_estimator=EmpiricalPrior(mu_estimator=ShrunkMu()),
            l2_coef=spec.l2_coef,
        )
    if spec.consider_cost and spec.cost_bps > 0 and previous is not None:
        # MeanRisk subtracts cost from expected daily return, so a one-off
        # rebalance cost is spread over the expected holding period.
        daily_cost = (spec.cost_bps / 1e4) / _cost_horizon(spec)
        kwargs["transaction_costs"] = daily_cost
        kwargs["previous_weights"] = previous.reindex(sample.columns).fillna(0.0)
    model = MeanRisk(**kwargs)
    model.fit(sample)
    return pd.Series(model.weights_, index=list(sample.columns), dtype=float)


def _fit_hrp(sample: pd.DataFrame) -> pd.Series:
    model = HierarchicalRiskParity()
    model.fit(sample)
    return pd.Series(model.weights_, index=list(sample.columns), dtype=float)


def _equal(sample: pd.DataFrame) -> pd.Series:
    n_assets = sample.shape[1]
    return pd.Series(1.0 / n_assets, index=list(sample.columns), dtype=float)


def _stage_weights(sample: pd.DataFrame, spec: BacktestSpec, previous: pd.Series | None) -> pd.Series:
    lo, hi = _feasible_bounds(sample.shape[1], 0.0, spec.max_weight)
    if spec.optimizer == OPT_HRP:
        return _fit_hrp(sample)
    return _fit_mean_risk(sample, spec, min_weight=lo, max_weight=hi, previous=previous)


def allocate(sample: pd.DataFrame, spec: BacktestSpec, previous: pd.Series | None = None) -> pd.Series:
    """Two-stage weights: rank by the optimizer, keep ``n_holdings``, then enforce bounds."""
    if sample.shape[1] == 0:
        return pd.Series(dtype=float)
    if sample.shape[1] == 1:
        return pd.Series([1.0], index=list(sample.columns), dtype=float)
    try:
        first = _stage_weights(sample, spec, previous=None)
    except Exception as exc:
        print(f"stage-1 {spec.optimizer} fallback ({sample.shape[1]} assets): {exc}", file=sys.stderr)
        first = _equal(sample)
    sharpe = sample.mean() / sample.std(ddof=1).replace(0, np.nan)
    score = first.reindex(sample.columns).fillna(0.0) + 1e-8 * sharpe.rank(method="average").fillna(0.0)
    picked = list(score.sort_values(ascending=False).index[: min(spec.n_holdings, len(score))])
    chosen = sample[picked]
    try:
        if spec.optimizer == OPT_HRP:
            raw = _fit_hrp(chosen) if chosen.shape[1] > 1 else _equal(chosen)
        else:
            lo, hi = _feasible_bounds(chosen.shape[1], spec.min_weight, spec.max_weight)
            raw = _fit_mean_risk(chosen, spec, min_weight=lo, max_weight=hi, previous=previous)
    except Exception as exc:
        print(f"stage-2 {spec.optimizer} fallback ({chosen.shape[1]} assets): {exc}", file=sys.stderr)
        raw = _equal(chosen)
    return project_box(raw, spec.min_weight, spec.max_weight)


def _decision_cache_key(loc: int, spec: BacktestSpec, previous: pd.Series | None) -> tuple:
    prev_key: tuple | None = None
    if spec.consider_cost and previous is not None:
        prev_key = tuple(sorted((str(code), round(float(weight), 4)) for code, weight in previous.items() if weight))
    return (
        loc,
        spec.selector,
        spec.optimizer,
        spec.n_holdings,
        spec.min_weight,
        spec.max_weight,
        spec.l2_coef,
        spec.dist_t,
        spec.train_days,
        spec.consider_cost,
        spec.cost_bps if spec.consider_cost else 0.0,
        spec.rebalance if spec.consider_cost else "",
        prev_key,
    )


def _pairwise_corr(sample: pd.DataFrame) -> float:
    if sample.shape[1] < 2:
        return float("nan")
    corr = sample.corr().to_numpy(dtype=float)
    upper = corr[np.triu_indices(corr.shape[0], k=1)]
    if upper.size == 0 or np.all(np.isnan(upper)):
        return float("nan")
    return float(np.nanmean(upper))


def compute_target(
    close: pd.DataFrame,
    name_map: dict[str, str],
    loc: int,
    spec: BacktestSpec,
    allowed: set[str],
    previous: pd.Series | None = None,
    cache: dict | None = None,
) -> TargetDecision:
    """Weights for the close at ``loc``. Reads ``close.iloc[: loc + 1]`` only."""
    if loc < 0 or loc >= len(close):
        raise IndexError(loc)
    # Slice before any cache lookup so a caller who passes a longer frame
    # cannot leak future prices into a cached window from a shorter run.
    history = close.iloc[: loc + 1]
    key = _decision_cache_key(loc, spec, previous)
    if cache is not None and key in cache:
        cached: TargetDecision = cache[key]
        return TargetDecision(cached.weights.copy(), cached.avg_corr)
    window = training_returns(history, loc, spec.train_days, allowed)
    reps = select_representatives(window, name_map, spec)
    if not reps:
        decision = TargetDecision(pd.Series(dtype=float), float("nan"))
    else:
        sample = window[reps]
        weights = allocate(sample, spec, previous=previous)
        held = [code for code in weights.index if weights[code] > 1e-8]
        decision = TargetDecision(weights, _pairwise_corr(sample[held] if held else sample))
    if cache is not None:
        cache[key] = TargetDecision(decision.weights.copy(), decision.avg_corr)
    return decision


def equal_weight_target(
    close: pd.DataFrame,
    name_map: dict[str, str],
    loc: int,
    spec: BacktestSpec,
    allowed: set[str],
    previous: pd.Series | None = None,
    cache: dict | None = None,
) -> TargetDecision:
    """Equal weight over every eligible non-bond name. ``name_map`` is unused."""
    del name_map, previous, cache
    codes = eligible_codes(close.iloc[: loc + 1], loc, spec.train_days, allowed)
    if not codes:
        return TargetDecision(pd.Series(dtype=float), float("nan"))
    weights = pd.Series(1.0 / len(codes), index=codes, dtype=float)
    return TargetDecision(weights, float("nan"))


def buy_and_hold_target(code: str) -> TargetFn:
    def _target(
        close: pd.DataFrame,
        name_map: dict[str, str],
        loc: int,
        spec: BacktestSpec,
        allowed: set[str],
        previous: pd.Series | None = None,
        cache: dict | None = None,
    ) -> TargetDecision:
        del name_map, loc, spec, allowed, previous, cache
        if code not in close.columns:
            return TargetDecision(pd.Series(dtype=float), float("nan"))
        return TargetDecision(pd.Series({code: 1.0}), float("nan"))

    return _target


def _drift_stats(current: pd.Series, target: pd.Series) -> tuple[float, float]:
    if target.empty or float(target.sum()) <= 0:
        return 1.0, 1.0
    index = current.index.union(target.index)
    held = current.reindex(index).fillna(0.0)
    goal = target.reindex(index).fillna(0.0)
    gap = (held - goal).abs()
    max_abs = float(gap.max()) if len(gap) else 0.0
    base = goal.replace(0.0, np.nan)
    relative = gap / base
    max_rel = float(relative.max()) if relative.notna().any() else 0.0
    if not np.isfinite(max_rel):
        max_rel = 0.0
    return max_abs, max_rel


def _drifted(current: pd.Series, target: pd.Series, abs_limit: float, rel_limit: float) -> bool:
    max_abs, max_rel = _drift_stats(current, target)
    return max_abs > abs_limit + 1e-12 or max_rel > rel_limit + 1e-12


def decide_action(
    loc: int,
    oos_start: int,
    spec: BacktestSpec,
    current: pd.Series,
    target: pd.Series,
    last_trade: int | None,
) -> str | None:
    """``optimize`` rebuilds clusters and weights. ``drift`` trades back to the last target."""
    offset = loc - oos_start
    if spec.rebalance == REBALANCE_QUARTERLY:
        return "optimize" if offset % spec.quarter_every == 0 else None
    if spec.rebalance == REBALANCE_MONTHLY:
        return "optimize" if offset % spec.month_every == 0 else None
    gap_ok = last_trade is None or (loc - last_trade) >= spec.min_gap
    needs_drift = gap_ok and _drifted(current, target, spec.drift_abs, spec.drift_rel)
    if spec.rebalance == REBALANCE_DRIFT:
        if offset == 0 or needs_drift:
            return "optimize"
        return None
    if spec.rebalance == REBALANCE_HYBRID:
        if offset % spec.quarter_every == 0:
            return "optimize"
        if needs_drift:
            return "drift"
        return None
    raise ValueError(f"unknown rebalance: {spec.rebalance}")


def _l1(current: pd.Series, target: pd.Series) -> float:
    index = current.index.union(target.index)
    gap = current.reindex(index).fillna(0.0) - target.reindex(index).fillna(0.0)
    return float(gap.abs().sum())


def _as_decision(value: TargetDecision | pd.Series) -> TargetDecision:
    if isinstance(value, TargetDecision):
        return value
    return TargetDecision(value.astype(float), float("nan"))


def run_backtest(
    close: pd.DataFrame,
    name_map: dict[str, str],
    spec: BacktestSpec,
    allowed: set[str],
    oos_start: int,
    *,
    target_fn: TargetFn | None = None,
    cache: dict | None = None,
) -> BacktestResult:
    """Daily book. A decision at the close of day ``i`` earns the return from ``i`` to ``i+1``.

    On a decision day the asset return is realized first, then the trade cost
    is charged, matching a close-to-close hold followed by a close auction trade.
    """
    if oos_start < 0 or oos_start >= len(close):
        raise IndexError(oos_start)
    decide = target_fn or compute_target
    current = pd.Series(dtype=float)
    target = pd.Series(dtype=float)
    nav = 1.0
    gross = 1.0
    last_trade: int | None = None
    events: list[RebalanceEvent] = []
    returns: list[float] = []
    navs: list[float] = []
    gross_navs: list[float] = []
    dates: list[pd.Timestamp] = []
    fee_per_day = spec.mgmt_fee_bps / 1e4 / ANNUALIZATION

    for loc in range(oos_start, len(close)):
        asset_return = 0.0
        fee = 0.0
        if loc > oos_start and float(current.sum()) > 0:
            change = close.iloc[loc] / close.iloc[loc - 1] - 1.0
            held = current[current > 1e-12]
            asset_change = change.reindex(held.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            asset_return = float((held * asset_change).sum())
            fee = fee_per_day
            grown = held * (1.0 + asset_change)
            grown_sum = float(grown.sum())
            current = grown / grown_sum if grown_sum > 0 else held

        action = decide_action(loc, oos_start, spec, current, target, last_trade)
        cost = 0.0
        if action is not None:
            max_abs, max_rel = _drift_stats(current, target)
            avg_corr = float("nan")
            if action == "optimize":
                decision = _as_decision(
                    decide(
                        close,
                        name_map,
                        loc,
                        spec,
                        allowed,
                        previous=current,
                        cache=cache,
                    )
                )
                target = decision.weights.astype(float)
                avg_corr = decision.avg_corr
            if target.empty:
                action = None
            else:
                turnover = _l1(current, target)
                cost = turnover * spec.cost_bps / 1e4
                current = target.copy()
                last_trade = loc
                events.append(
                    RebalanceEvent(
                        date=pd.Timestamp(close.index[loc]),
                        kind=action,
                        weights=current.copy(),
                        turnover=turnover,
                        cost=cost,
                        avg_corr=avg_corr,
                        max_abs_drift=max_abs,
                        max_rel_drift=max_rel,
                    )
                )

        growth = (1.0 + asset_return - fee) * (1.0 - cost)
        nav *= growth
        gross *= 1.0 + asset_return - fee
        returns.append(growth - 1.0)
        navs.append(nav)
        gross_navs.append(gross)
        dates.append(pd.Timestamp(close.index[loc]))

    index = pd.DatetimeIndex(dates)
    return BacktestResult(
        spec=spec,
        returns=pd.Series(returns, index=index, name=spec.key()),
        nav=pd.Series(navs, index=index, name=spec.key()),
        gross_nav=pd.Series(gross_navs, index=index, name=spec.key()),
        events=events,
    )


def sharpe_ratio(returns: pd.Series | np.ndarray) -> float:
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    sd = float(values.std(ddof=1))
    if sd <= 1e-12:
        return float("nan")
    return float(values.mean()) / sd * np.sqrt(ANNUALIZATION)


def skfolio_metrics(returns: pd.Series) -> dict[str, float]:
    """Risk and return from a skfolio Portfolio on the net daily return stream."""
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 5:
        return {
            "ann_return": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "max_dd": float("nan"),
            "cdar": float("nan"),
            "calmar": float("nan"),
            "n_days": float(len(clean)),
        }
    portfolio = Portfolio(X=clean.to_frame("book"), weights=[1.0], compounded=True)
    return {
        "ann_return": float(portfolio.annualized_mean),
        "ann_vol": float(portfolio.annualized_standard_deviation),
        "sharpe": float(portfolio.annualized_sharpe_ratio),
        "max_dd": float(portfolio.max_drawdown),
        "cdar": float(portfolio.cdar),
        "calmar": float(portfolio.calmar_ratio),
        "n_days": float(len(clean)),
    }


def _mean_jaccard(events: list[RebalanceEvent]) -> float:
    sets = [frozenset(event.weights.index) for event in events if event.kind == "optimize" and not event.weights.empty]
    if len(sets) < 2:
        return float("nan")
    scores = []
    for left, right in zip(sets, sets[1:]):
        union = left | right
        scores.append(len(left & right) / len(union) if union else 1.0)
    return float(np.mean(scores))


def summarize(result: BacktestResult) -> dict[str, object]:
    metrics = skfolio_metrics(result.returns)
    optimize_events = [event for event in result.events if event.kind == "optimize"]
    corrs = [event.avg_corr for event in optimize_events if np.isfinite(event.avg_corr)]
    years = max(len(result.returns) / ANNUALIZATION, 1e-9)
    total_l1 = float(sum(event.turnover for event in result.events))
    half = max(len(result.returns) // 2, 1)
    first = skfolio_metrics(result.returns.iloc[:half])
    second = skfolio_metrics(result.returns.iloc[half:])
    end_gross = float(result.gross_nav.iloc[-1]) if len(result.gross_nav) else 1.0
    end_net = float(result.nav.iloc[-1]) if len(result.nav) else 1.0
    spec = result.spec
    return {
        "name": spec.key(),
        "selector": spec.selector,
        "optimizer": spec.optimizer,
        "rebalance": spec.rebalance,
        "cost_bps": spec.cost_bps,
        "mgmt_fee_bps": spec.mgmt_fee_bps,
        "consider_cost": spec.consider_cost,
        **metrics,
        "sharpe_h1": first["sharpe"],
        "sharpe_h2": second["sharpe"],
        "max_dd_h1": first["max_dd"],
        "max_dd_h2": second["max_dd"],
        "n_rebalance": len(result.events),
        "n_optimize": len(optimize_events),
        "annual_l1": total_l1 / years,
        "cost_drag": end_gross / end_net - 1.0 if end_net else float("nan"),
        "mean_jaccard": _mean_jaccard(result.events),
        "mean_corr": float(np.mean(corrs)) if corrs else float("nan"),
        "end_nav": end_net,
    }


def stationary_bootstrap_sharpe_diff(
    base: pd.Series,
    other: pd.Series,
    *,
    n_boot: int = 400,
    block: int = 21,
    seed: int = 7,
) -> dict[str, float]:
    """95% interval for Sharpe(other) - Sharpe(base) under a stationary bootstrap."""
    paired = pd.concat([base.rename("base"), other.rename("other")], axis=1, join="inner").dropna()
    observed = sharpe_ratio(paired["other"]) - sharpe_ratio(paired["base"])
    n_obs = len(paired)
    if n_boot <= 0 or n_obs < 10:
        return {"diff": observed, "lo": float("nan"), "hi": float("nan"), "n_boot": float(n_boot)}
    rng = np.random.default_rng(seed)
    probability = 1.0 / max(int(block), 1)
    left = paired["base"].to_numpy(dtype=float)
    right = paired["other"].to_numpy(dtype=float)
    diffs = np.empty(n_boot, dtype=float)
    for draw in range(n_boot):
        cursor = 0
        index = np.empty(n_obs, dtype=int)
        while cursor < n_obs:
            start = int(rng.integers(0, n_obs))
            length = int(rng.geometric(probability))
            for step in range(length):
                index[cursor] = (start + step) % n_obs
                cursor += 1
                if cursor >= n_obs:
                    break
        diffs[draw] = sharpe_ratio(right[index]) - sharpe_ratio(left[index])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": float(observed), "lo": float(lo), "hi": float(hi), "n_boot": float(n_boot)}


def default_study_specs(base: BacktestSpec) -> list[BacktestSpec]:
    """Selector x rebalance at 0 and 5 bp, plus optimizer, cost, and cost-aware slices.

    A full cartesian product of selectors, optimizers, rebalance rules, and the
    cost grid is several times larger and mostly repeats the same question.
    """
    specs: list[BacktestSpec] = []
    for selector in SELECTORS:
        for rebalance in REBALANCES:
            for cost in (0.0, 5.0):
                specs.append(
                    replace(
                        base,
                        selector=selector,
                        rebalance=rebalance,
                        cost_bps=cost,
                        optimizer=OPT_MAX_RATIO,
                    )
                )
    for optimizer in (OPT_MIN_CDAR, OPT_HRP):
        specs.append(
            replace(
                base,
                selector=SELECTOR_MEDOID,
                rebalance=REBALANCE_HYBRID,
                cost_bps=5.0,
                optimizer=optimizer,
            )
        )
    for cost in (2.0, 10.0):
        specs.append(
            replace(
                base,
                selector=SELECTOR_MEDOID,
                rebalance=REBALANCE_HYBRID,
                cost_bps=cost,
                optimizer=OPT_MAX_RATIO,
            )
        )
    specs.append(
        replace(
            base,
            selector=SELECTOR_MEDOID,
            rebalance=REBALANCE_HYBRID,
            cost_bps=5.0,
            optimizer=OPT_MAX_RATIO,
            consider_cost=True,
            label="medoid/max_ratio_cdar/hybrid/bps5+costaware",
        )
    )
    return specs


def oos_start_index(index: pd.DatetimeIndex, asof: pd.Timestamp, oos_years: float, train_days: int) -> int:
    cutoff = pd.Timestamp(asof) - pd.DateOffset(years=int(oos_years), days=int(round((oos_years % 1) * 365)))
    position = int(index.searchsorted(cutoff))
    position = max(position, int(train_days))
    if position >= len(index) - 5:
        raise ValueError(
            f"历史只到 {index[-1].date()}，从 {cutoff.date()} 起做样本外还要预留 {train_days} 个交易日"
        )
    return position


def weights_frame(results: list[BacktestResult], name_map: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result in results:
        for event in result.events:
            for code, weight in event.weights.items():
                rows.append(
                    {
                        "name": result.spec.key(),
                        "date": event.date,
                        "kind": event.kind,
                        "code": code,
                        "fund": name_map.get(str(code), str(code)),
                        "weight": float(weight),
                        "turnover": event.turnover,
                        "avg_corr": event.avg_corr,
                    }
                )
    return pd.DataFrame(rows)


def nav_frame(results: list[BacktestResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    return pd.concat([result.nav.rename(result.spec.key()) for result in results], axis=1)


LIMITATIONS = (
    "候选池是今天仍在 cluster_mapping_selected 里的 ETF，已退市或合并的不在里面（幸存者偏差）。",
    "这批 ETF 本身是按近期规则筛出来的，回测会偏乐观（选池偏差）。",
    "样本外大约 2 年，覆盖的市场环境有限，夏普差异的区间很宽时不要当成稳定结论。",
    "按夏普或回撤选代表会追逐训练窗里的强势品种，换手通常更高，要看扣成本之后的结果。",
    "管理费按 0 计：收盘价已经扣过管理费和托管费，再扣一次会重复。交易成本按 cost_bps * sum(|权重变化|) 扣，单边。",
    "每次调仓只用当时点之前 252 个交易日，但股票池是今天的池子，不是当时点的池子。",
)


def write_report(
    out_dir,
    summary: pd.DataFrame,
    nav: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    title: str,
    focus: list[str],
    bootstrap_rows: list[dict[str, object]] | None = None,
) -> None:
    """Write summary.csv, weights.csv, and an HTML page with the NAV chart."""
    from pathlib import Path

    import plotly.graph_objects as go

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary.to_csv(destination / "summary.csv", index=False)
    weights.to_csv(destination / "weights.csv", index=False)
    if bootstrap_rows:
        pd.DataFrame(bootstrap_rows).to_csv(destination / "sharpe_diff.csv", index=False)

    figure = go.Figure()
    plotted = [column for column in focus if column in nav.columns]
    if not plotted:
        plotted = list(nav.columns[:8])
    for column in plotted:
        series = nav[column].dropna()
        figure.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", name=column))
    figure.update_layout(
        title=title,
        yaxis_title="净值",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.2},
        margin={"l": 40, "r": 20, "t": 60, "b": 80},
    )
    notes = "".join(f"<li>{item}</li>" for item in LIMITATIONS)
    table = summary.to_html(index=False, float_format=lambda value: f"{value:.4f}")
    boot_html = ""
    if bootstrap_rows:
        boot_html = "<h2>夏普差（相对 medoid，平稳 bootstrap 95% 区间）</h2>" + pd.DataFrame(bootstrap_rows).to_html(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    page = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>ETF 组合回测</title>"
        "<style>body{font-family:sans-serif;margin:24px;} table{border-collapse:collapse;font-size:13px;}"
        "td,th{border:1px solid #ccc;padding:4px 6px;}</style></head><body>"
        f"<h1>{title}</h1><h2>局限</h2><ul>{notes}</ul>"
        "<h2>汇总</h2>"
        + table
        + boot_html
        + "<h2>净值</h2>"
        + figure.to_html(include_plotlyjs="cdn", full_html=False)
        + "</body></html>"
    )
    (destination / "report.html").write_text(page, encoding="utf-8")
