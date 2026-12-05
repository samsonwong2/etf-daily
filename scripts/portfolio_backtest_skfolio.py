"""3 年滚动回测: 簇内代表选法对比 + 交易成本 + 季度/偏离触发再平衡。

每个再平衡日只用当天及以前的数据(point-in-time):
1. 取近 252 个交易日收益, 剔除债券 ETF, 按 repo 的 domain-first Ward(1-corr) d080 切簇。
2. 每簇选 1 只代表, 选法对比:
   - medoid  : rules7 / dendrogram 的代表(簇内平均相关最高者)
   - sharpe  : 簇内近 252 日夏普最高
   - calmar  : 簇内近 252 日 年化收益 / 最大回撤 最高
   - minDD   : 簇内近 252 日最大回撤最小
3. 在代表里先跑一轮优化, 取权重最大的 N 只, 再对 N 只做带上下限的优化。
4. 权重模型: maxratio(收益/CDaR 最大化, ShrunkMu) 与 mincdar(最小 CDaR)。
5. 再平衡规则: monthly(21 日) / quarterly(63 日) / drift(偏离 >5pp 触发, 间隔 21~126 日)。
6. 成本: 单边成本 bps 乘以 sum|目标权重-漂移后权重|。
7. 管理费: ETF 价格已是净值口径(费用已体现在涨跌中), 回测收益不再重复扣除;
   只报告按持仓估算的年化管理费拖累, 或用 --deduct-fee 做保守敏感性测试。

决策日收盘出权重, 次日收益起生效(避免同日前视)。

用法 (py312 环境):
    python scripts/portfolio_backtest_skfolio.py --refresh-data
"""

from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from skfolio import RiskMeasure
from skfolio.moments import ShrunkMu
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import EmpiricalPrior

from etf_daily.data.fund_names import load_fund_name_map
from etf_daily.hrp.dendrogram import corr_medoid, domain_ward_labels
from etf_daily.paths import FUND_LIST_CSV, QLIB_PROVIDER_URI
from etf_daily.pool.builder.data_loading import load_data

warnings.filterwarnings("ignore")

WORK = Path("/home/huangtuo/temp/portfolio_bt")
PACK = Path("/home/huangtuo/temp/decision_packs/20261110")
LOOKBACK = 252
MIN_OBS = 180
DIST_T = 0.8
MIN_CORR = 0.55

# 年化管理费+托管费假设(价格已含, 仅用于报告/敏感性)。无 per-ETF 数据时的粗略假设。
FEE_BY_DOMAIN = {"domestic": 0.0060, "overseas": 0.0100, "bond": 0.0030}


# ----------------------------------------------------------------- data
def load_close(refresh: bool) -> pd.DataFrame:
    cache = WORK / "close_long.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    WORK.mkdir(parents=True, exist_ok=True)
    codes = list(pd.read_pickle(PACK / "hrp_close_20261110_lb252.pkl").columns)
    close, _ = load_data(codes, provider_uri=str(QLIB_PROVIDER_URI), test_period=("2022-10-01", "2026-11-10"))
    close.to_pickle(cache)
    return close


# ------------------------------------------------------------ selection
def max_drawdown(r: pd.DataFrame) -> pd.Series:
    nav = (1 + r.fillna(0)).cumprod()
    return (1 - nav / nav.cummax()).max()


def make_model(kind: str, min_w: float, max_w: float, fees: np.ndarray | None = None) -> MeanRisk:
    if kind == "maxratio":
        return MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=RiskMeasure.CDAR,
            prior_estimator=EmpiricalPrior(mu_estimator=ShrunkMu()),
            min_weights=min_w, max_weights=max_w, l2_coef=0.01,
            management_fees=fees,
        )
    return MeanRisk(
        risk_measure=RiskMeasure.CDAR,
        min_weights=min_w, max_weights=max_w, l2_coef=0.01,
        management_fees=fees,
    )


class Selector:
    """point-in-time 选股 + 权重, 结果缓存(与再平衡规则无关)。"""

    def __init__(self, R: pd.DataFrame, domains: pd.Series, name_map: dict, n: int, min_w: float, max_w: float,
                 fee_in_opt: bool):
        self.R, self.domains, self.name_map = R, domains, name_map
        self.n, self.min_w, self.max_w, self.fee_in_opt = n, min_w, max_w, fee_in_opt
        self._clusters: dict[int, tuple] = {}
        self._cache: dict[tuple, pd.Series] = {}

    def _prep(self, i: int):
        if i in self._clusters:
            return self._clusters[i]
        win = self.R.iloc[i - LOOKBACK + 1 : i + 1]
        ok = [c for c in win.columns
              if self.domains.get(c) != "bond" and win[c].notna().sum() >= MIN_OBS and pd.notna(win[c].iloc[-1])]
        w = win[ok]
        w = w.fillna(w.mean())
        w = w.loc[:, w.var() > 0]
        labels, _, corr = domain_ward_labels(w, self.name_map, dist_t=DIST_T, min_corr=MIN_CORR)
        win_raw = win[w.columns]
        ann = win_raw.mean() * 252
        sharpe = win_raw.mean() / win_raw.std() * np.sqrt(252)
        mdd = max_drawdown(win_raw)
        stats = {
            "sharpe": sharpe,
            "calmar": ann / mdd.replace(0, np.nan),
            "minDD": -mdd,
        }
        self._clusters[i] = (w, labels, corr, stats)
        return self._clusters[i]

    def reps(self, i: int, method: str) -> list[str]:
        w, labels, corr, stats = self._prep(i)
        out = []
        for _, members in labels.groupby(labels).groups.items():
            ms = [str(m) for m in members]
            if method == "medoid":
                out.append(corr_medoid(ms, corr))
            else:
                out.append(stats[method].reindex(ms).idxmax())
        return out

    def target(self, i: int, method: str, model: str) -> pd.Series:
        key = (i, method, model)
        if key in self._cache:
            return self._cache[key]
        w, *_ = self._prep(i)
        reps = self.reps(i, method)
        X = w[reps]
        n = min(self.n, len(reps))
        fees = (np.array([FEE_BY_DOMAIN[self.domains[c]] for c in X.columns]) / 252) if self.fee_in_opt else None
        first = make_model(model, 0.0, self.max_w, fees).fit(X)
        s = pd.Series(first.weights_, index=X.columns).sort_values(ascending=False)
        picked = list(s.index[:n])
        Xs = X[picked]
        fees2 = (np.array([FEE_BY_DOMAIN[self.domains[c]] for c in picked]) / 252) if self.fee_in_opt else None
        final = make_model(model, min(self.min_w, 1 / n), max(self.max_w, 1 / n), fees2).fit(Xs)
        out = pd.Series(final.weights_, index=picked)
        self._cache[key] = out
        return out


# ----------------------------------------------------------- simulation
def simulate(R: pd.DataFrame, start_i: int, policy: str, target_fn, cost: float, drift_thr: float,
             fee_daily: pd.Series | None = None) -> dict:
    cols = R.columns
    w = pd.Series(0.0, index=cols)
    target = None
    last = -10**9
    nav, navs, turn_total, cost_total, n_reb = 1.0, [], 0.0, 0.0, 0
    holdings_fee = []
    for i in range(start_i, len(R) - 1):
        gap = i - last
        if policy == "monthly":
            trig = target is None or gap >= 21
        elif policy == "quarterly":
            trig = target is None or gap >= 63
        else:  # drift
            dev = float((w - target.reindex(cols).fillna(0)).abs().max()) if target is not None else 1.0
            trig = target is None or (gap >= 21 and dev > drift_thr) or gap >= 126
        if trig:
            tgt = target_fn(i).reindex(cols).fillna(0.0)
            turn = float((tgt - w).abs().sum())
            c = turn * cost
            nav *= 1 - c
            turn_total += turn
            cost_total += c
            n_reb += 1
            w, target, last = tgt, tgt, i
        r = R.iloc[i + 1].fillna(0.0)
        if fee_daily is not None:
            r = r - fee_daily.reindex(cols).fillna(0.0)
        pr = float((w * r).sum())
        holdings_fee.append(float((w * fee_daily.reindex(cols).fillna(0)).sum()) if fee_daily is not None else 0.0)
        nav *= 1 + pr
        w = w * (1 + r) / (1 + pr)
        navs.append((R.index[i + 1], nav))
    s = pd.Series(dict(navs))
    return {"nav": s, "turnover": turn_total, "cost": cost_total, "n_reb": n_reb, "fee_daily": np.mean(holdings_fee)}


def metrics(res: dict) -> dict:
    nav = res["nav"]
    ret = nav.pct_change().dropna()
    yrs = len(nav) / 252
    ann = nav.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(252)
    mdd = float((1 - nav / nav.cummax()).max())
    return {
        "年化收益": ann, "年化波动": vol, "夏普": ann / vol if vol else np.nan, "最大回撤": mdd,
        "Calmar": ann / mdd if mdd else np.nan, "年换手": res["turnover"] / yrs,
        "再平衡次数": res["n_reb"], "年交易成本拖累": res["cost"] / yrs, "估算年管理费(已含于价格)": res["fee_daily"] * 252,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--min-w", type=float, default=0.05)
    ap.add_argument("--max-w", type=float, default=0.25)
    ap.add_argument("--cost-bps", type=float, default=5.0, help="单边交易成本(佣金+点差/冲击), bps")
    ap.add_argument("--drift", type=float, default=0.05, help="偏离触发阈值(绝对权重)")
    ap.add_argument("--deduct-fee", action="store_true", help="在价格之外再扣管理费(保守敏感性测试)")
    ap.add_argument("--fee-in-opt", action="store_true", help="把管理费传给优化器")
    ap.add_argument("--refresh-data", action="store_true")
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--phases", default="0,10,20,30,40,50,60", help="起点偏移(交易日), 用于平滑再平衡相位噪声")
    args = ap.parse_args()

    close = load_close(args.refresh_data)
    name_map = load_fund_name_map(FUND_LIST_CSV)
    from etf_daily.hrp.dendrogram import classify_cluster_domain
    domains = pd.Series({c: classify_cluster_domain(c, name_map.get(c, c)) for c in close.columns})
    # 科创债/信用债等名称含"债"的也一律当债券剔除(分类器会把它归到 domestic)
    domains[[c for c in close.columns if "债" in name_map.get(c, "")]] = "bond"
    R = close.pct_change()
    start_i = max(LOOKBACK, int(R.index.searchsorted(pd.Timestamp(args.start))))
    print(f"回测区间 {R.index[start_i].date()} ~ {R.index[-1].date()}  ({len(R) - start_i} 日), "
          f"池 {len(close.columns)} 只(非债 {(domains != 'bond').sum()}), 单边成本 {args.cost_bps}bps")

    fee_daily = (domains.map(FEE_BY_DOMAIN) / 252) if args.deduct_fee else pd.Series(0.0, index=close.columns)
    fee_report = domains.map(FEE_BY_DOMAIN) / 252
    sel = Selector(R, domains, name_map, args.n, args.min_w, args.max_w, args.fee_in_opt)
    cost = args.cost_bps / 1e4

    rows, navs = [], {}
    methods = ["medoid", "sharpe", "calmar", "minDD"]
    models = ["maxratio", "mincdar"]
    policies = ["monthly", "quarterly", "drift"]
    phases = [int(x) for x in args.phases.split(",")]
    fd = fee_report if not args.deduct_fee else fee_daily
    for method, model, policy in itertools.product(methods, models, policies):
        for ph in phases:
            res = simulate(R, start_i + ph, policy, lambda i, m=method, md=model: sel.target(i, m, md), cost,
                           args.drift, fd)
            rows.append({"代表选法": method, "权重模型": model, "再平衡": policy, "起点偏移": ph, **metrics(res)})
            navs[(method, model, policy, ph)] = res["nav"]
        sub = pd.DataFrame(rows[-len(phases):])
        print(f"  {method:7s} {model:8s} {policy:9s} 年化 {sub['年化收益'].mean():6.1%} 夏普 {sub['夏普'].mean():5.2f} "
              f"(±{sub['夏普'].std():.2f}) 回撤 {sub['最大回撤'].mean():5.1%} 换手/年 {sub['年换手'].mean():4.1f}",
              flush=True)

    # 基准: 沪深300 买入持有; 非债全池等权(季度)
    bm = (1 + R["SH510300"].iloc[start_i + 1 :].fillna(0)).cumprod()
    bench = [{"代表选法": "基准:沪深300", "权重模型": "-", "再平衡": "买入持有", "起点偏移": 0,
              **metrics({"nav": bm, "turnover": 1.0, "cost": cost, "n_reb": 1, "fee_daily": 0.0})}]

    def pool_ew(i: int) -> pd.Series:
        w, *_ = sel._prep(i)
        return pd.Series(1 / len(w.columns), index=w.columns)

    for ph in phases:
        res = simulate(R, start_i + ph, "quarterly", pool_ew, cost, args.drift, fd)
        bench.append({"代表选法": "基准:非债全池等权", "权重模型": "-", "再平衡": "quarterly", "起点偏移": ph,
                      **metrics(res)})
    rows += bench
    navs[("hs300", "-", "buyhold", 0)] = bm

    df = pd.DataFrame(rows)
    df.to_csv(WORK / f"summary_{args.tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"|".join(map(str, k)): v for k, v in navs.items()}).to_csv(WORK / f"nav_{args.tag}.csv")
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 250
    cols = ["年化收益", "年化波动", "夏普", "最大回撤", "Calmar", "年换手", "再平衡次数", "年交易成本拖累"]
    print(f"\n==== 每个组合 {len(phases)} 个起点偏移的均值 ====")
    print(df.groupby(["代表选法", "权重模型", "再平衡"], sort=False)[cols].mean().to_string())
    for dim in ("代表选法", "再平衡", "权重模型"):
        print(f"\n==== 按 {dim} 汇总(对其余维度和起点取均值) ====")
        print(df[df["权重模型"] != "-"].groupby(dim, sort=False)[cols].mean().to_string())
    print("\n==== 基准(起点均值) ====")
    print(df[df["权重模型"] == "-"].groupby("代表选法")[cols].mean().to_string())

    # 当前(最新日)建议组合
    last_i = len(R) - 1
    print("\n==== 最新日目标权重(各代表选法, 权重模型 maxratio / mincdar) ====")
    for method in methods:
        for model in models:
            t = sel.target(last_i, method, model)
            print(f"[{method}/{model}] " + ", ".join(f"{c}{name_map.get(c, '')} {v:.0%}" for c, v in t.items()))


if __name__ == "__main__":
    main()
