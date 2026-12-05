#!/usr/bin/env python3
"""Check run_state_machine on every buy/sell/G1 mask up to a bound.

Exit 0 when every case holds. Exit 1 on the first failure, printed as a
short bar sequence. The function under test is the one in this checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "src" / "etf_daily").is_dir())
sys.path.insert(0, str(ROOT / "src"))

from etf_daily.lib.rules7 import run_state_machine  # noqa: E402

SEED = 20261108
EXHAUSTIVE_MAX = 4
SAMPLE_NS = (5, 6, 7, 8)
SAMPLES_PER_N = 64
TRAILS = (None, 0.10)


def series(index: pd.DatetimeIndex, values, dtype=float) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=dtype), index=index)


def masks_for(n: int, exhaustive: bool, rng: np.random.Generator):
    if exhaustive:
        for bits in range(2 ** (3 * n)):
            buy, sell, g1 = [], [], []
            for i in range(n):
                if bits & 1:
                    buy.append(i)
                bits >>= 1
                if bits & 1:
                    sell.append(i)
                bits >>= 1
                if bits & 1:
                    g1.append(i)
                bits >>= 1
            yield buy, sell, g1
        return
    for _ in range(SAMPLES_PER_N):
        yield (
            [i for i in range(n) if rng.random() < 0.5],
            [i for i in range(n) if rng.random() < 0.5],
            [i for i in range(n) if rng.random() < 0.5],
        )


def close_for(index: pd.DatetimeIndex, kind: str) -> pd.Series:
    n = len(index)
    if kind == "flat":
        values = np.full(n, 10.0)
    else:
        values = np.full(n, 10.0)
        values[-1] = 8.0
    return series(index, values)


def locate(index: pd.DatetimeIndex, label) -> int:
    found = index.get_loc(label)
    if isinstance(found, slice) or not isinstance(found, (int, np.integer)):
        raise AssertionError(f"index label {label} is not one bar")
    return int(found)


def fail(message: str) -> int:
    print(message)
    return 1


def check_case(close: pd.Series, buy: pd.Series, sell: pd.Series, g1: pd.Series, trail: float | None) -> str | None:
    result = run_state_machine(close, buy, sell, g1=g1, trail=trail)
    index = close.index
    g1_flags = g1.astype(bool).to_numpy()
    last_sell = -1
    for trade in result["trades"]:
        buy_i = locate(index, trade["buy"])
        sell_i = locate(index, trade["sell"])
        why = trade["why"]
        if buy_i >= sell_i or buy_i <= last_sell:
            return f"trades overlap or run backwards: buy bar {buy_i} sell bar {sell_i}"
        last_sell = sell_i
        if why not in {"卖点", "回落"}:
            return f"trade why {why!r} is outside 卖点/回落"
        if why == "卖点" and g1_flags[buy_i + 1 : sell_i + 1].any():
            return (
                "卖点 while G1 already seen in this trade: "
                f"buy bar {buy_i} ({index[buy_i].date()}), "
                f"sell bar {sell_i} ({index[sell_i].date()})"
            )
        if why == "回落" and sell_i < buy_i + 2:
            return f"回落 on or before the fill bar: buy bar {buy_i} sell bar {sell_i}"
    state = result["state"]
    action = state["action"]
    if action not in {"买", "卖", "持有", "观望"}:
        return f"action {action!r} is outside 买/卖/持有/观望"
    if action == "卖" and state["why"] == "卖点" and state["buy_date"] is not None:
        buy_i = locate(index, state["buy_date"])
        if g1_flags[buy_i + 1 :].any():
            return (
                "last action 卖点 while G1 already seen in this trade: "
                f"buy bar {buy_i} ({index[buy_i].date()}), last bar {len(index) - 1} ({index[-1].date()})"
            )
    if action == "卖" and state["why"] == "回落" and state["buy_date"] is not None:
        buy_i = locate(index, state["buy_date"])
        if len(index) - 1 < buy_i + 2:
            return f"last action 回落 on or before the fill bar: buy bar {buy_i}"
    if len(result["equity"]) != len(close):
        return "equity length differs from close"
    return None


def describe(n: int, kind: str, trail: float | None, buy: list[int], sell: list[int], g1: list[int], problem: str) -> str:
    trail_text = "none" if trail is None else str(trail)
    return (
        f"FAIL {problem}\n"
        f"n={n} close={kind} trail={trail_text} buy={buy} sell={sell} g1={g1}"
    )


def main() -> int:
    rng = np.random.default_rng(SEED)
    checked = 0
    for n in range(1, EXHAUSTIVE_MAX + 1):
        index = pd.bdate_range("2024-01-01", periods=n)
        for kind in ("flat", "dip"):
            close = close_for(index, kind)
            for trail in TRAILS:
                for buy_on, sell_on, g1_on in masks_for(n, True, rng):
                    problem = check_case(
                        close,
                        series(index, [i in buy_on for i in range(n)], bool),
                        series(index, [i in sell_on for i in range(n)], bool),
                        series(index, [i in g1_on for i in range(n)], bool),
                        trail,
                    )
                    checked += 1
                    if problem:
                        print(describe(n, kind, trail, buy_on, sell_on, g1_on, problem))
                        return 1
    for n in SAMPLE_NS:
        index = pd.bdate_range("2024-01-01", periods=n)
        for kind in ("flat", "dip"):
            close = close_for(index, kind)
            for trail in TRAILS:
                for buy_on, sell_on, g1_on in masks_for(n, False, rng):
                    problem = check_case(
                        close,
                        series(index, [i in buy_on for i in range(n)], bool),
                        series(index, [i in sell_on for i in range(n)], bool),
                        series(index, [i in g1_on for i in range(n)], bool),
                        trail,
                    )
                    checked += 1
                    if problem:
                        print(describe(n, kind, trail, buy_on, sell_on, g1_on, problem))
                        return 1
    print(
        f"PASS checked={checked} bounds=n=1..{EXHAUSTIVE_MAX} exhaustive buy/sell/g1 masks; "
        f"n={SAMPLE_NS[0]}..{SAMPLE_NS[-1]} {SAMPLES_PER_N} samples seed {SEED}; "
        "trails none and 0.10; closes flat and last-bar dip to 8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
