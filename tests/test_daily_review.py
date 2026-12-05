"""Offline checks for cluster-review report bugs. No Qlib store."""
from __future__ import annotations

import numpy as np
import pandas as pd

from etf_daily.pool.builder.audit import (
    _raw_close_covers,
    build_portfolio_returns,
    compute_trailing_return_metrics,
    pick_primary_rep,
    pick_primary_rep_detail,
    qfq_window,
)
from etf_daily.pool.builder.daily_review import (
    build_csv_proxy_future_df,
    build_daily_markdown,
    build_missed_clusters,
    build_rep_lag,
    format_missed_df_for_markdown,
    main,
    selected_codes_missing_return,
    unmatched_hand_codes,
)


def _close_panel() -> pd.DataFrame:
    idx = pd.bdate_range("2026-01-01", "2026-11-10")
    return pd.DataFrame({"sh1": 1.0}, index=idx)


def test_portfolio_returns_match_codes_regardless_of_case():
    audit = pd.DataFrame({"code": ["sh1", "sh2"], "fwd_ret_20d": [0.1, 0.3]})
    result = build_portfolio_returns(audit, ["SH1", "SH2"], [20])
    assert result[20] == pd.Series([0.1, 0.3]).mean()


def test_low_volume_flag_follows_the_stronger_code():
    mapping = pd.DataFrame(
        {
            "code": ["sh1", "sh2"],
            "cluster": [1, 1],
            "n": [2, 2],
            "name": ["kept", "stronger"],
            "reason": ["", ""],
        }
    )
    future = pd.DataFrame({"code": ["sh1", "sh2"], "fwd_ret_20d": [0.01, 0.05]})
    metrics = pd.DataFrame(
        {
            "code": ["sh1", "sh2"],
            "stock_avg_volume": [100.0, 10.0],
            "volume_rank_in_cluster": [1.0, 2.0],
        }
    )
    lag = build_rep_lag(mapping, ["SH1"], future, metrics, min_regret=0.01)
    assert bool(lag.iloc[0]["likely_due_to_low_volume"]) is True

    metrics["stock_avg_volume"] = [10.0, 100.0]
    metrics["volume_rank_in_cluster"] = [2.0, 1.0]
    lag = build_rep_lag(mapping, ["SH1"], future, metrics, min_regret=0.01)
    assert bool(lag.iloc[0]["likely_due_to_low_volume"]) is False


def test_rank_fallback_when_volume_is_missing():
    mapping = pd.DataFrame(
        {
            "code": ["sh1", "sh2"],
            "cluster": [1, 1],
            "n": [2, 2],
            "name": ["kept", "stronger"],
            "reason": ["", ""],
        }
    )
    future = pd.DataFrame({"code": ["sh1", "sh2"], "fwd_ret_20d": [0.01, 0.05]})
    metrics = pd.DataFrame({"code": ["sh1", "sh2"], "volume_rank_in_cluster": [1.0, 5.0]})
    lag = build_rep_lag(mapping, ["SH1"], future, metrics, min_regret=0.01)
    assert bool(lag.iloc[0]["likely_due_to_low_volume"]) is True


def test_missing_selected_return_is_not_a_laggard():
    mapping = pd.DataFrame(
        {
            "code": ["sh1", "sh2", "sh3"],
            "cluster": [1, 1, 1],
            "n": [3, 3, 3],
            "name": ["a", "b", "c"],
            "reason": ["", "", ""],
        }
    )
    future = pd.DataFrame({"code": ["sh1", "sh2", "sh3"], "fwd_ret_20d": [0.05, 0.01, np.nan]})
    lag = build_rep_lag(mapping, ["SH3"], future, pd.DataFrame(), min_regret=0.01)
    assert lag.empty
    missing = selected_codes_missing_return(["SH3"], future, 20, {"SH3"})
    assert missing == ["SH3"]


def test_raw_close_covers_an_unclosed_or_weekend_request(tmp_path):
    raw = _close_panel()
    assert _raw_close_covers(raw, "2026-06-01", "2026-11-11") is True
    assert _raw_close_covers(raw, "2026-06-01", "2026-11-14") is False
    assert _raw_close_covers(raw, "2025-01-01", "2026-11-10") is False

    calendar = tmp_path / "calendars"
    calendar.mkdir()
    (calendar / "day.txt").write_text("2026-11-10\n2026-11-13\n", encoding="utf-8")
    assert _raw_close_covers(raw, "2026-06-01", "2026-11-14", provider_uri=tmp_path) is False
    (calendar / "day.txt").write_text("2026-11-10\n", encoding="utf-8")
    assert _raw_close_covers(raw, "2026-06-01", "2026-11-11", provider_uri=tmp_path) is True


def test_new_listing_does_not_inherit_a_backfilled_return():
    idx = pd.bdate_range("2026-09-01", periods=60)
    close = pd.DataFrame(
        {
            "old": np.linspace(1.0, 1.2, 60),
            "new": [np.nan] * 50 + list(np.linspace(1.0, 1.3, 10)),
        },
        index=idx,
    )
    window = qfq_window(close, str(idx[0].date()), str(idx[-1].date()))
    assert pd.isna(window["new"].iloc[0])
    metrics = compute_trailing_return_metrics(window, str(idx[-1].date()), [5, 20, 60])
    row = metrics.set_index("code").loc["new"]
    assert pd.notna(row["fwd_ret_5d"])
    assert pd.isna(row["fwd_ret_20d"])
    assert pd.isna(row["fwd_ret_60d"])
    assert metrics.attrs["anchor_date"] == idx[-1].strftime("%Y-%m-%d")


def test_focus_window_is_named_in_the_report():
    missed = pd.DataFrame(
        {
            "cluster": [4],
            "n": [2],
            "members_preview": ["SH6"],
            "best_code": ["SH6"],
            "best_60d_ret": [0.05],
            "reason_kind": ["target_count_not_selected"],
            "drop_seed_codes": [""],
            "covered_selection_clusters": [""],
        }
    )
    rep_lag = pd.DataFrame(
        {
            "cluster": [4],
            "selected_code": ["SH1"],
            "best_code": ["SH2"],
            "selected_60d_ret": [0.01],
            "best_60d_ret": [0.06],
            "regret_60d": [0.05],
            "rank_60d": [2],
            "likely_due_to_low_volume": [False],
        }
    )
    formatted = format_missed_df_for_markdown(missed, {}, 5, focus_window=60)
    assert "最强近60日收益" in formatted.columns
    report = build_daily_markdown(
        review_date="2026-11-11",
        hand_count=1,
        mapping_count=2,
        missed_df=missed,
        rep_lag_df=rep_lag,
        added_n=0,
        removed_n=0,
        diff_path=None,
        audit_summary="",
        top_n=5,
        name_map={},
        focus_window=60,
        anchor_date="2026-11-10",
        anchor_stale=True,
    )
    assert "最强近60日收益" in report
    assert "regret≈5.00%" in report
    assert "regret≈0.00%" not in report
    assert "请求审查日" in report
    assert "2026-11-10" in report
    assert "落后超过 1 个交易日" in report
    assert "未比较" in report


def test_suggestion_skips_intentional_drops_and_covered_selection_clusters():
    mapping = pd.DataFrame(
        {
            "code": ["sh1", "sh2", "sh3", "sh4", "sh5", "sh6", "sh7"],
            "cluster": [1, 1, 2, 3, 3, 4, 4],
            "selection_cluster": [7, 7, 7, 8, 8, 9, 9],
            "n": [2, 2, 2, 2, 2, 2, 2],
            "name": ["a", "b", "c", "d", "e", "f", "g"],
            "reason": ["", "", "", "always_drop_cluster_code", "", "", ""],
        }
    )
    future = pd.DataFrame(
        {
            "code": mapping["code"],
            "fwd_ret_20d": [0.20, 0.10, 0.01, 0.50, 0.40, 0.05, 0.02],
        }
    )
    missed = build_missed_clusters(mapping, ["SH3"], future, min_cluster_n=2, focus_window=20)
    report = build_daily_markdown(
        review_date="2026-11-11",
        hand_count=1,
        mapping_count=len(mapping),
        missed_df=missed,
        rep_lag_df=pd.DataFrame(),
        added_n=0,
        removed_n=0,
        diff_path=None,
        audit_summary="",
        top_n=5,
        name_map={},
    )
    suggestion = report.split("## 今日建议", 1)[1]
    assert "簇 4" in suggestion
    assert "簇 3" not in suggestion
    assert "已由 selection 簇 7 覆盖" in report
    assert unmatched_hand_codes(mapping, ["SH3", "SH9"]) == ["SH9"]


def test_hand_only_rep_falls_back_to_highest_volume():
    code, source = pick_primary_rep_detail(
        ["A", "B"],
        {"A": "", "B": ""},
        {"A": 1, "B": 1},
        volume_by_code={"A": 1.0, "B": 9.0},
    )
    assert (code, source) == ("B", "highest_volume")
    assert pick_primary_rep(
        ["A", "B"],
        {"A": "cluster_1_rank_1", "B": "cluster_1_rank_2"},
        1,
        volume_by_code={"B": 100.0},
    ) == "A"
    kept, kept_source = pick_primary_rep_detail(
        ["A", "B"],
        {"A": "forced_keep", "B": ""},
        {"A": 1, "B": 1},
        volume_by_code={"B": 100.0},
    )
    assert (kept, kept_source) == ("A", "forced_keep")


def test_csv_proxy_keeps_the_first_mean_return():
    mapping = pd.DataFrame({"code": ["a", "a"], "mean_return": [0.1, 0.9]})
    proxy = build_csv_proxy_future_df(mapping, [5, 20])
    assert len(proxy) == 1
    assert proxy.iloc[0]["fwd_ret_5d"] == 0.1
    assert proxy.iloc[0]["fwd_ret_20d"] == 0.1


def test_empty_hand_pool_exits(tmp_path, capsys):
    selected = tmp_path / "selected.csv"
    selected.write_text("code\n", encoding="utf-8")
    rc = main(["--selected-csv", str(selected), "--skip-audit", "--skip-diff"])
    assert rc == 2
    assert "empty" in capsys.readouterr().err.lower()
