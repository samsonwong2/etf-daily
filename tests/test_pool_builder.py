"""Offline checks for pool selection, export, and the review helpers."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from etf_daily.pool.builder import constants as C
from etf_daily.pool.builder.audit import (
    _make_cluster_module_shim,
    build_code_map_state,
    pick_primary_rep,
)
from etf_daily.pool.builder.cli import resolve_auto_selected_suffix, seed_hand_selected_if_missing
from etf_daily.pool.builder.clustering import _build_multi_rep_cluster_pool
from etf_daily.pool.builder.export import export_mapping
from etf_daily.pool.builder.filter_txt import _read_csv_with_fallback
from etf_daily.pool.builder.selector import _resolve_current_cluster_drop_codes

_EXCHANGE_CODE = re.compile(r"^(SH|SZ)\d{6}$")


def test_curated_code_lists_are_exchange_codes():
    for name in ("ALWAYS_KEEP_CODES", "ALWAYS_DROP_CODES", "ALWAYS_DROP_CLUSTER_CODES"):
        codes = getattr(C, name)
        assert codes
        assert len(codes) == len(set(codes))
        bad = [code for code in codes if not _EXCHANGE_CODE.match(code)]
        assert bad == []


def test_pick_primary_rep_uses_selection_cluster_and_lowest_rank():
    reasons = {
        "A": "multi_rep_equal_cluster_94_rank_2",
        "B": "multi_rep_equal_cluster_94_rank_1_coverage",
        "C": "multi_rep_equal_cluster_9_rank_1_coverage",
    }
    assert pick_primary_rep(["A", "B", "C"], reasons, 9) == "C"
    assert pick_primary_rep(["A", "B"], reasons, 94) == "B"
    assert pick_primary_rep(["A"], {"A": "forced_keep"}, 94) == "A"
    assert pick_primary_rep(["A", "B"], reasons, {"A": 94, "B": 94}) == "B"
    assert pick_primary_rep(["Z"], {"Z": ""}, 1) == "Z"


def test_export_mapping_keeps_cluster_metrics_and_history(tmp_path):
    out = tmp_path / "cluster_mapping.csv"
    selected = tmp_path / "selected.csv"
    cluster_df = pd.DataFrame(
        [
            {
                "cluster": 1,
                "members": ["AAA", "BBB"],
                "n": 2,
                "mean_corr": 0.5,
                "mean_volatility": 0.02,
                "mean_return": 0.001,
                "avg_volume": 10.0,
            }
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {"code": "AAA", "available_history_days": 200, "recent_valid_days": 180},
            {"code": "BBB", "available_history_days": 10, "recent_valid_days": 0},
        ]
    )
    export_mapping(
        ["AAA", "BBB"],
        pd.Series({"AAA": 1, "BBB": 1}),
        ["AAA"],
        {"AAA": "forced_keep"},
        cluster_df,
        {"AAA": "甲", "BBB": "乙"},
        diagnostics_df=diagnostics,
        out_csv=str(out),
        selected_csv=str(selected),
    )
    frame = pd.read_csv(out)
    row = frame.set_index("code").loc["AAA"]
    assert row["mean_return"] == 0.001
    assert row["mean_corr"] == 0.5
    assert row["avg_volume"] == 10.0
    assert row["available_history_days"] == 200
    assert row["recent_valid_days"] == 180
    assert pd.read_csv(selected)["code"].tolist() == ["AAA"]


def test_candidate_caps_follow_global_score(monkeypatch):
    monkeypatch.setenv("POOL_SCORING_MODE", "legacy_mean")
    monkeypatch.setenv("POOL_PLAN_B_COVERAGE", "1")
    high = [f"H{i}" for i in range(10)]
    low = [f"L{i}" for i in range(10)]
    codes = high + low
    means = {f"H{i}": 1.0 - i * 0.01 for i in range(10)}
    means.update({f"L{i}": 0.1 - i * 0.001 for i in range(10)})
    returns = pd.DataFrame({code: np.full(5, mean) for code, mean in means.items()})
    corr = pd.DataFrame(np.eye(len(codes)), index=codes, columns=codes)
    cluster_df = pd.DataFrame(
        [
            {"cluster": 1, "members": low},
            {"cluster": 2, "members": high},
        ]
    )
    selected, _reasons = _build_multi_rep_cluster_pool(
        cluster_df,
        returns,
        history_days=pd.Series(200.0, index=codes),
        target_count=4,
        corr=corr,
        near_clone_corr_limit=1.0,
        intra_cluster_corr_limit=1.0,
    )
    assert selected[:4] == ["H0", "L0", "H1", "H2"]


def test_coverage_rescue_skips_family_blocked_member(monkeypatch):
    monkeypatch.setenv("POOL_SCORING_MODE", "legacy_mean")
    monkeypatch.setenv("POOL_PLAN_B_COVERAGE", "1")
    rng = np.random.default_rng(0)
    n = 80
    base = rng.normal(0.0, 0.01, n)
    returns = pd.DataFrame(
        {
            "P": base + 0.02,
            "D": base + 0.01,
            "B": rng.normal(0.0, 0.01, n),
            "A": rng.normal(0.0, 0.01, n),
        }
    )
    corr = returns.corr()
    assert float(corr.loc["D", "P"]) > 0.9
    assert abs(float(corr.loc["B", "P"])) < 0.5
    assert abs(float(corr.loc["B", "A"])) < 0.5
    cluster_df = pd.DataFrame(
        [
            {"cluster": 1, "members": ["P"]},
            {"cluster": 2, "members": ["D", "B"]},
        ]
    )
    family = pd.Series({"A": 1, "B": 1, "D": 2, "P": 2})
    selected, _reasons = _build_multi_rep_cluster_pool(
        cluster_df,
        returns,
        history_days=pd.Series(200.0, index=list(returns.columns)),
        target_count=10,
        force_keep_codes=["A"],
        corr=corr,
        near_clone_corr_limit=0.75,
        intra_cluster_corr_limit=0.6,
        family_clusters=family,
    )
    assert "A" in selected
    assert "P" in selected
    assert "D" not in selected
    assert "B" not in selected


def test_resolve_auto_selected_suffix_defaults_to_today():
    assert resolve_auto_selected_suffix(None, today="20261111") == "20261111"
    assert resolve_auto_selected_suffix("-", today="20261111") is None
    assert resolve_auto_selected_suffix("none", today="20261111") is None
    assert resolve_auto_selected_suffix("20260101", today="20261111") == "20260101"


def test_seed_hand_selected_only_when_missing(tmp_path):
    dated = tmp_path / "dated.csv"
    hand = tmp_path / "hand.csv"
    dated.write_text("code\nAAA\n", encoding="utf-8")
    assert seed_hand_selected_if_missing(hand, dated) is True
    assert hand.read_text(encoding="utf-8") == dated.read_text(encoding="utf-8")
    dated.write_text("code\nBBB\n", encoding="utf-8")
    assert seed_hand_selected_if_missing(hand, dated) is False
    assert "AAA" in hand.read_text(encoding="utf-8")


def test_utf8_csv_is_not_classified_as_gbk(tmp_path):
    path = tmp_path / "pool.csv"
    path.write_text("code,name\nSH510300,代\n", encoding="utf-8")
    frame, encoding = _read_csv_with_fallback(path)
    assert encoding.startswith("utf-8")
    assert frame.loc[0, "name"] == "代"


def test_gbk_csv_still_reads(tmp_path):
    path = tmp_path / "pool.csv"
    path.write_bytes("code,name\nSH510300,黄金\n".encode("gbk"))
    frame, encoding = _read_csv_with_fallback(path)
    assert encoding == "gbk"
    assert frame.loc[0, "name"] == "黄金"


def test_cluster_drop_warns_when_force_keep_shares_the_cluster(capsys):
    index = pd.bdate_range("2024-01-01", periods=260)
    path = np.linspace(1.0, 2.0, 260)
    close = pd.DataFrame({"SH510600": path, "SH518880": path * 1.0001}, index=index)
    dropped = _resolve_current_cluster_drop_codes(
        close,
        None,
        ["SH510600"],
        force_keep_codes=["SH518880"],
    )
    assert any(str(code).upper() == "SH518880" for code in dropped)
    message = capsys.readouterr().out
    assert "ALWAYS_KEEP" in message
    assert "SH518880" in message


def test_audit_shim_keeps_fixed_income_anchors(tmp_path):
    csv_path = tmp_path / "fund_list.csv"
    csv_path.write_text(
        "基金代码,基金简称,类型,成立日期\n"
        "SH511010,国债,指数型-固收,2013-01-01\n"
        "SH511999,其他固收,指数型-固收,2013-01-01\n"
        "SH510300,沪深300,指数型-股票,2012-01-01\n",
        encoding="utf-8",
    )
    shim = _make_cluster_module_shim()
    shim.FUND_LIST_CSV = str(csv_path)
    _code_map, _excluded, selected = build_code_map_state(shim, pd.DataFrame())
    selected_upper = {code.upper() for code in selected}
    assert "SH511010" in selected_upper
    assert "SH510300" in selected_upper
    assert "SH511999" not in selected_upper
