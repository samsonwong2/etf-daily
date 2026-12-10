"""Regime labels at t may use bars through t only.

The hindsight merge rewrites a short leading trend once a later run exists.
The as-of merge confirms a trend only after ``min_bars`` consecutive raw bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from etf_daily.scripts import eval_causal_regime_switch_pool as ev


def _px(n: int) -> pd.DataFrame:
    return pd.DataFrame({"as_of": pd.bdate_range("2024-01-02", periods=n)})


def _reference_asof(labels: np.ndarray, min_bars: int) -> np.ndarray:
    """Independent copy of the as-of rule, so the production function cannot drift."""
    raw = np.asarray(labels, dtype=object)
    out = np.empty(len(raw), dtype=object)
    run_start = 0
    for t, lab in enumerate(raw):
        if t > 0 and lab != raw[t - 1]:
            run_start = t
        run_len = t - run_start + 1
        if lab == "range" or run_len >= min_bars:
            out[t] = lab
        elif run_start == 0:
            out[t] = "range"
        else:
            out[t] = out[run_start - 1]
    return out


def test_hindsight_merge_rewrites_a_short_leading_trend():
    raw = np.array(["up"] * 5 + ["down"] * 20, dtype=object)
    merged = ev.merge_short_segments(raw, min_bars=10)
    assert list(merged[:5]) == ["down"] * 5


def test_finalize_regime_labels_match_a_prefix_replay():
    raw = np.array(["up"] * 5 + ["down"] * 20 + ["range"] * 2 + ["up"] * 3, dtype=object)
    px = _px(len(raw))
    full = ev.finalize_regime_labels(raw, px, min_seg=10)
    for t in range(len(raw)):
        prefix = ev.finalize_regime_labels(raw[: t + 1], px.iloc[: t + 1], min_seg=10)
        assert prefix[-1] == full[t], (t, prefix[-1], full[t])


def test_asof_merge_matches_the_stated_rule_and_prefix_replay_after_an_anchor():
    raw = np.array(
        ["range"] * 3
        + ["up"] * 4
        + ["down"] * 12
        + ["up"] * 2
        + ["range"] * 2
        + ["down"] * 10,
        dtype=object,
    )
    got = ev.merge_short_segments_asof(raw, min_bars=10)
    assert list(got) == list(_reference_asof(raw, 10))
    anchored = False
    for t in range(len(raw)):
        replay = str(ev.merge_short_segments(raw[: t + 1], min_bars=10)[-1])
        run_len = 1
        k = t
        while k > 0 and raw[k - 1] == raw[t]:
            run_len += 1
            k -= 1
        if raw[t] == "range" or run_len >= 10:
            anchored = True
        if anchored:
            assert got[t] == replay, (t, got[t], replay)
