"""Row-loop references for the vectorized regime labelers. No qlib in the synthetic cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_daily.scripts.eval_causal_regime_switch_pool import (
    _ma_stack_raw_labels,
    apply_hysteresis,
    causal_smooth,
    method_adx_di,
    method_adx_di_params,
    method_hybrid_v1_params,
)


def _frame(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = np.cumsum(rng.normal(0.001, 0.02, n)) + 8.0
    close = np.abs(close) + 0.5
    ma20 = pd.Series(close).rolling(20, min_periods=1).mean().to_numpy()
    ma60 = pd.Series(close).rolling(60, min_periods=1).mean().to_numpy()
    prior20 = pd.Series(close).pct_change(20).to_numpy()
    prior60 = pd.Series(close).pct_change(60).to_numpy()
    band60 = rng.random(n) * 0.5
    adx = rng.random(n) * 40.0
    plus_di = rng.random(n) * 30.0
    minus_di = rng.random(n) * 30.0
    holes = rng.choice(n, size=12, replace=False)
    for arr in (close, ma20, ma60, prior20, prior60, band60, adx, plus_di, minus_di):
        arr[holes[:4]] = np.nan
    close[3] = 1e-8
    adx[4] = np.inf
    ma20[5] = np.inf
    prior60[6] = np.nan
    return pd.DataFrame(
        {
            "$close": close,
            "MA20": ma20,
            "MA60": ma60,
            "prior20": prior20,
            "prior60": prior60,
            "band60": band60,
            "adx14": adx,
            "plus_di": plus_di,
            "minus_di": minus_di,
        }
    )


def _ma_stack_rows(px: pd.DataFrame, *, soft_hold60: bool) -> list[str]:
    """The iterrows implementation replaced by ``_ma_stack_raw_labels``."""
    raw: list[str] = []
    for _, r in px.iterrows():
        if pd.isna(r["MA20"]) or pd.isna(r["MA60"]):
            raw.append("range")
            continue
        c, m20, m60 = float(r["$close"]), float(r["MA20"]), float(r["MA60"])
        p20 = float(r["prior20"]) if pd.notna(r["prior20"]) else 0.0
        p60 = float(r["prior60"]) if pd.notna(r["prior60"]) else 0.0
        band = float(r["band60"]) if pd.notna(r["band60"]) else np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            hug = abs(m20 - m60) / c < 0.02
        chop = (pd.notna(band) and band < 0.22 and abs(p60) < 0.10) or (
            hug and abs(p60) < 0.12
        )
        if soft_hold60:
            up = m20 > m60 and c > m20 and c >= m60 and (p60 >= 0.02 or p20 >= 0.02)
            down = m20 < m60 and c < m20 and c <= m60 and (p60 <= -0.02 or p20 <= -0.02)
        else:
            up = (m20 > m60 and c > m20 and p60 >= 0.03) or (
                m20 > m60 and c > m20 and p20 >= 0.03
            )
            if c > m20 and p20 >= 0.06 and (m20 > m60 or p60 <= -0.08 or p60 >= 0.08):
                up = True
            down = (m20 < m60 and c < m20 and p60 <= -0.03) or (
                m20 < m60 and c < m20 and p20 <= -0.03
            )
        if up and not down:
            lab = "up"
        elif down and not up:
            lab = "down"
        elif chop:
            lab = "range"
        else:
            lab = "range"
        raw.append(lab)
    return raw


def _hybrid_rows(px: pd.DataFrame, *, confirm: int = 3, smooth: int = 3) -> np.ndarray:
    """The iloc loop replaced by ``method_hybrid_v1_params``."""
    from etf_daily.scripts.eval_causal_regime_switch_pool import method_ma_stack_params

    stacked = method_ma_stack_params(px, confirm=confirm, smooth=smooth)
    out = []
    for i, lab in enumerate(stacked):
        row = px.iloc[i]
        adx = float(row["adx14"]) if pd.notna(row["adx14"]) else 0.0
        p20 = float(row["prior20"]) if pd.notna(row["prior20"]) else 0.0
        p60 = float(row["prior60"]) if pd.notna(row["prior60"]) else 0.0
        c = float(row["$close"])
        m20 = float(row["MA20"]) if pd.notna(row["MA20"]) else np.nan
        mom = abs(p60) >= 0.06 or abs(p20) >= 0.04
        above = np.isfinite(m20) and c > m20
        if lab in ("up", "down") and adx < 15 and not mom and not (
            lab == "up" and above and p20 >= 0.02
        ):
            out.append("range")
        else:
            out.append(lab)
    return np.asarray(out, dtype=object)


def _adx_params_rows(
    px: pd.DataFrame, *, adx_thr: float = 18, smooth: int = 5
) -> np.ndarray:
    raw = []
    for _, r in px.iterrows():
        adx = float(r["adx14"]) if pd.notna(r["adx14"]) else 0.0
        pdi = float(r["plus_di"]) if pd.notna(r["plus_di"]) else 0.0
        mdi = float(r["minus_di"]) if pd.notna(r["minus_di"]) else 0.0
        if adx < adx_thr:
            lab = "range"
        elif pdi > mdi:
            lab = "up"
        elif mdi > pdi:
            lab = "down"
        else:
            lab = "range"
        raw.append(lab)
    above20 = (px["$close"] > px["MA20"]).fillna(False).to_numpy(bool)
    labs = apply_hysteresis(
        raw,
        above20=above20,
        ma20=px["MA20"].to_numpy(float),
        ma60=px["MA60"].to_numpy(float),
        close=px["$close"].to_numpy(float),
        confirm=2,
    )
    return np.array(causal_smooth(labs, max(1, int(smooth))), dtype=object)


def _adx_rows(px: pd.DataFrame) -> np.ndarray:
    raw = []
    for _, r in px.iterrows():
        adx = float(r["adx14"]) if pd.notna(r["adx14"]) else 0.0
        pdi = float(r["plus_di"]) if pd.notna(r["plus_di"]) else 0.0
        mdi = float(r["minus_di"]) if pd.notna(r["minus_di"]) else 0.0
        c = float(r["$close"])
        m20 = float(r["MA20"]) if pd.notna(r["MA20"]) else np.nan
        m60 = float(r["MA60"]) if pd.notna(r["MA60"]) else np.nan
        p20 = float(r["prior20"]) if pd.notna(r["prior20"]) else 0.0
        p60 = float(r["prior60"]) if pd.notna(r["prior60"]) else 0.0
        if adx < 18:
            if (
                np.isfinite(m20)
                and np.isfinite(m60)
                and m20 > m60
                and c >= m20
                and (p20 >= 0.02 or p60 >= 0.03)
            ):
                lab = "up"
            elif (
                np.isfinite(m20)
                and np.isfinite(m60)
                and m20 < m60
                and c <= m20
                and (p20 <= -0.02 or p60 <= -0.03)
            ):
                lab = "down"
            else:
                lab = "range"
        elif pdi > mdi:
            lab = "up"
        elif mdi > pdi:
            lab = "down"
        else:
            lab = "range"
        raw.append(lab)
    above20 = (px["$close"] > px["MA20"]).fillna(False).to_numpy(bool)
    labs = apply_hysteresis(
        raw,
        above20=above20,
        ma20=px["MA20"].to_numpy(float),
        ma60=px["MA60"].to_numpy(float),
        close=px["$close"].to_numpy(float),
        confirm=2,
    )
    return np.array(causal_smooth(labs, 3), dtype=object)


def _assert_same_labels(left: np.ndarray, right: np.ndarray) -> None:
    assert len(left) == len(right)
    assert list(np.asarray(left, dtype=object)) == list(np.asarray(right, dtype=object))


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ma_stack_matches_row_loop(soft: bool, seed: int):
    px = _frame(seed=seed)
    assert _ma_stack_raw_labels(px, soft_hold60=soft) == _ma_stack_rows(px, soft_hold60=soft)


@pytest.mark.parametrize("confirm,smooth", [(3, 3), (2, 1), (5, 4)])
def test_hybrid_matches_iloc_loop(confirm: int, smooth: int):
    px = _frame(seed=confirm + smooth)
    got = method_hybrid_v1_params(px, confirm=confirm, smooth=smooth)
    _assert_same_labels(got, _hybrid_rows(px, confirm=confirm, smooth=smooth))


def test_adx_params_and_escape_match_row_loops():
    px = _frame(seed=7)
    _assert_same_labels(method_adx_di_params(px, adx_thr=12, smooth=2), _adx_params_rows(px, adx_thr=12, smooth=2))
    _assert_same_labels(method_adx_di(px), _adx_rows(px))


@pytest.mark.qlib
def test_vector_labels_match_rows_on_real_etfs():
    pytest.importorskip("qlib")
    from etf_daily.lib.adaptive_stage_common import prepare_features
    from etf_daily.plots import plot_adaptive_stage_pool as pool

    pm = pool._load_pm()
    ev = pool._load_ev()
    pm._init_qlib(None)
    for code in ("SH510300", "SH512880", "SZ159985"):
        ohlcv = pool._load_ohlcv(pm, code, "2026-11-10", train_cutoff="2026-04-01")
        px = prepare_features(ev, ohlcv)
        assert _ma_stack_raw_labels(px, soft_hold60=False) == _ma_stack_rows(px, soft_hold60=False)
        assert _ma_stack_raw_labels(px, soft_hold60=True) == _ma_stack_rows(px, soft_hold60=True)
        _assert_same_labels(method_hybrid_v1_params(px), _hybrid_rows(px))
        _assert_same_labels(method_adx_di_params(px), _adx_params_rows(px))
        _assert_same_labels(method_adx_di(px), _adx_rows(px))
