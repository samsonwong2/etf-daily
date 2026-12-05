"""Offline tests for regime day-already-scored skip and qfq idempotence."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from etf_daily.data.price_adjustments import auto_qfq_adjust_close_panel
from etf_daily.regime.backtest_regime_transition_signals import (
    _atomic_tmp,
    _codes_with_empty_labels,
    _read_signal_frame,
    _write_frame_atomic,
    backfill_labels,
    day_already_scored,
    evaluate_go_no_go,
    plan_month_resume,
    regime_outputs_current,
)


def _write(path: Path, dates: list[str]) -> None:
    pd.DataFrame({"as_of": dates, "code": ["SH510300"] * len(dates)}).to_csv(path, index=False)


def test_day_already_scored_when_both_cover(tmp_path: Path):
    shard = tmp_path / "2026-09.signals.csv"
    signals = tmp_path / "signals_oos.csv"
    _write(shard, ["2026-09-29", "2026-09-30"])
    _write(signals, ["2026-09-30"])
    assert day_already_scored(shard, signals, "2026-09-30") is True
    assert day_already_scored(shard, signals, "2026-09-29") is True


def test_day_already_scored_false_when_stale_or_missing(tmp_path: Path):
    shard = tmp_path / "2026-09.signals.csv"
    signals = tmp_path / "signals_oos.csv"
    assert day_already_scored(shard, signals, "2026-09-30") is False
    _write(shard, ["2026-09-29"])
    _write(signals, ["2026-09-29"])
    assert day_already_scored(shard, signals, "2026-09-30") is False
    empty = tmp_path / "empty.csv"
    empty.write_text("as_of,code\n", encoding="utf-8")
    assert day_already_scored(empty, signals, "2026-09-29") is False


def test_qfq_twice_is_identity():
    close = pd.DataFrame({"A": [10.0, 10.0, 4.0, 4.0]})
    once, _ = auto_qfq_adjust_close_panel(close)
    twice, _ = auto_qfq_adjust_close_panel(once)
    pd.testing.assert_frame_equal(once, twice)
    assert float(once.loc[0, "A"]) != 10.0


def test_backfill_labels_fills_mature_rows_and_keeps_existing():
    idx = pd.bdate_range("2024-01-02", periods=40)
    panel = pd.DataFrame({"AAA": [100.0 + i for i in range(len(idx))]}, index=idx)
    frame = pd.DataFrame(
        {
            "as_of": [idx[22], idx[24], idx[-1], idx[24]],
            "code": ["AAA", "AAA", "AAA", "BBB"],
            "label_trend_up": [False, float("nan"), float("nan"), float("nan")],
        }
    )
    out, filled = backfill_labels(
        frame, panel, horizon=10, kappa_ret=0.0, kappa_eff=0.0, kappa_mae=10.0
    )
    assert filled == 1
    assert bool(out.loc[0, "label_trend_up"]) is False
    assert bool(out.loc[1, "label_trend_up"]) is True
    assert pd.isna(out.loc[2, "label_trend_up"])
    assert pd.isna(out.loc[3, "label_trend_up"])
    assert pd.isna(frame.loc[1, "label_trend_up"])


def test_empty_labels_outside_the_loaded_panel_are_listed(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    pd.DataFrame(
        {
            "as_of": ["2026-09-29", "2026-09-29"],
            "code": ["SH510300", "SH510880"],
            "label_trend_up": [True, float("nan")],
        }
    ).to_csv(shard_dir / "2026-09.signals.csv", index=False)
    assert _codes_with_empty_labels(shard_dir, {"SH510300"}) == ["SH510880"]
    assert _codes_with_empty_labels(shard_dir, {"SH510300", "SH510880"}) == []


def test_month_resume_appends_missing_month_end():
    """A finished marker is irrelevant: coverage is the last trading day."""
    days = pd.DatetimeIndex(pd.to_datetime(["2026-09-28", "2026-09-29", "2026-09-30"]))
    short = pd.DataFrame({"as_of": ["2026-09-28", "2026-09-29"], "code": ["SH510300", "SH510300"]})
    action, score = plan_month_resume(short, days)
    assert action == "append"
    assert list(pd.DatetimeIndex(score).strftime("%Y-%m-%d")) == ["2026-09-30"]
    covered = pd.DataFrame({"as_of": ["2026-09-28", "2026-09-29", "2026-09-30"]})
    action, score = plan_month_resume(covered, days)
    assert action == "reuse"
    assert len(score) == 0


def _pack(root: Path, provider: Path, shard_rows: dict[str, list[tuple[str, object]]]) -> None:
    (provider / "calendars").mkdir(parents=True, exist_ok=True)
    (provider / "calendars" / "day.txt").write_text(
        "2026-09-29\n2026-09-30\n2026-11-05\n2026-11-06\n",
        encoding="utf-8",
    )
    shard_dir = root / "shards"
    if shard_dir.exists():
        for child in shard_dir.iterdir():
            child.unlink()
    shard_dir.mkdir(parents=True, exist_ok=True)
    for month, rows in shard_rows.items():
        pd.DataFrame(
            {
                "as_of": [row[0] for row in rows],
                "code": ["SH510300"] * len(rows),
                "label_trend_up": [row[1] for row in rows],
            }
        ).to_csv(shard_dir / f"{month}.signals.csv", index=False)
        (shard_dir / f"{month}.done").write_text("ok\n", encoding="utf-8")
    pd.DataFrame({"as_of": ["2026-11-06"], "code": ["SH510300"]}).to_csv(
        root / "signals_oos.csv", index=False
    )
    (root / "universe_audit.json").write_text(
        json.dumps({"codes": ["SH510300"]}),
        encoding="utf-8",
    )


def test_outputs_current_on_weekend_when_friday_is_scored(tmp_path: Path):
    provider = tmp_path / "qlib"
    out = tmp_path / "out"
    _pack(
        out,
        provider,
        {"2026-11": [("2026-11-05", True), ("2026-11-06", True)]},
    )
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH510300"], horizon=10
    ) is True


def test_outputs_current_false_when_month_end_or_labels_or_universe_pending(tmp_path: Path):
    provider = tmp_path / "qlib"
    out = tmp_path / "out"
    _pack(
        out,
        provider,
        {
            "2026-09": [("2026-09-29", True)],
            "2026-11": [("2026-11-05", True), ("2026-11-06", True)],
        },
    )
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH510300"], horizon=10
    ) is False

    _pack(
        out,
        provider,
        {"2026-11": [("2026-11-05", float("nan")), ("2026-11-06", True)]},
    )
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH510300"], horizon=1
    ) is False
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH510300"], horizon=10
    ) is True
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH511010"], horizon=10
    ) is False


def test_outputs_current_ignores_labels_outside_the_universe(tmp_path: Path):
    provider = tmp_path / "qlib"
    out = tmp_path / "out"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "2026-09-29\n2026-09-30\n2026-11-05\n2026-11-06\n",
        encoding="utf-8",
    )
    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "as_of": ["2026-09-29", "2026-09-30", "2026-09-29"],
            "code": ["SH510300", "SH510300", "SH510880"],
            "label_trend_up": [True, True, float("nan")],
        }
    ).to_csv(shard_dir / "2026-09.signals.csv", index=False)
    pd.DataFrame(
        {
            "as_of": ["2026-11-05", "2026-11-06"],
            "code": ["SH510300", "SH510300"],
            "label_trend_up": [True, True],
        }
    ).to_csv(shard_dir / "2026-11.signals.csv", index=False)
    pd.DataFrame({"as_of": ["2026-11-06"], "code": ["SH510300"]}).to_csv(
        out / "signals_oos.csv", index=False
    )
    (out / "universe_audit.json").write_text(
        json.dumps({"codes": ["SH510300"]}),
        encoding="utf-8",
    )
    assert regime_outputs_current(
        out, "2026-11-08", provider_uri=provider, codes=["SH510300"], horizon=10
    ) is True


def test_missing_anchor_does_not_fail_go_no_go():
    signals = pd.DataFrame(
        {
            "as_of": ["2026-01-02"],
            "code": ["SH510300"],
            "month": ["2026-01"],
            "signal_level": ["OBSERVE"],
            "label_trend_up": [True],
            "quantile_switch": [True],
            "p_trend_cal": [0.4],
            "return_z": [0.1],
            "direction_up": [True],
            "is_candidate": [True],
        }
    )
    result = evaluate_go_no_go(signals)
    assert result["checks"]["anchor"]["pass"] is None
    assert result["checks"]["anchor"]["applicable"] is False
    assert result["pass"] is False
    blocking = [
        name
        for name, payload in result["checks"].items()
        if isinstance(payload, dict) and payload.get("pass") is False
    ]
    assert "anchor" not in blocking

    signals["code"] = "SZ159647"
    signals["as_of"] = "2026-06-29"
    signals["quantile_switch"] = False
    present = evaluate_go_no_go(signals)
    assert present["checks"]["anchor"]["pass"] is False
    assert present["pass"] is False


def test_empty_signal_csv_is_reread_as_missing_and_writes_are_atomic(tmp_path: Path):
    path = tmp_path / "2026-11.signals.csv"
    path.write_text("", encoding="utf-8")
    assert _read_signal_frame(path) is None
    _write_frame_atomic(path, pd.DataFrame(columns=["as_of", "code", "label_trend_up"]))
    loaded = pd.read_csv(path)
    assert list(loaded.columns) == ["as_of", "code", "label_trend_up"]
    assert loaded.empty
    assert list(tmp_path.glob("*.tmp")) == []
    tmp = _atomic_tmp(path)
    assert str(os.getpid()) in tmp.name
    assert tmp.suffix == ".tmp"
