"""Offline unit tests for sina ETL skip / merge / dump-mode helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from etf_daily.etl.sina_fund_etl import (
    HTTP_TIMEOUT,
    RetryableFetchError,
    fetch_and_save_data_parallel,
    fetch_sina_etf_daily,
    fetch_with_retry,
    resolve_run_as_of,
)
from etf_daily.etl.sina_helpers import (
    build_update_stage,
    calendars_day_exists,
    choose_dump_mode,
    csv_max_date,
    failure_blocks_dump,
    finish_etl,
    merge_ohlcv,
    polite_delay_seconds,
    resolve_as_of,
    should_skip_fund,
    verify_bins,
    write_csv_atomic,
)


def test_csv_max_date_missing(tmp_path: Path):
    assert csv_max_date(tmp_path / "nope.csv") is None


def test_csv_max_date_valid(tmp_path: Path):
    path = tmp_path / "sh510300.csv"
    pd.DataFrame(
        {
            "date": ["2026-09-28", "2026-09-30", "2026-09-29"],
            "close": [1.0, 1.2, 1.1],
        }
    ).to_csv(path, index=False)
    assert csv_max_date(path) == "2026-09-30"


def test_csv_max_date_empty_file(tmp_path: Path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    assert csv_max_date(path) is None


def test_should_skip_fund():
    assert should_skip_fund("2026-09-30", "2026-09-30") is True
    assert should_skip_fund("2026-09-30", "2026-09-29") is True
    assert should_skip_fund("2026-09-29", "2026-09-30") is False
    assert should_skip_fund(None, "2026-09-30") is False


def test_merge_ohlcv_dedupe_and_sort():
    old = pd.DataFrame(
        {
            "date": ["2026-09-28", "2026-09-29"],
            "open": [1.0, 1.1],
            "close": [1.0, 1.1],
            "high": [1.0, 1.1],
            "low": [1.0, 1.1],
            "volume": [10, 20],
            "code": ["sh510300", "sh510300"],
        }
    )
    new = pd.DataFrame(
        {
            "date": ["2026-09-29", "2026-09-30"],
            "open": [9.9, 1.2],
            "close": [9.9, 1.2],
            "high": [9.9, 1.2],
            "low": [9.9, 1.2],
            "volume": [99, 30],
            "code": ["sh510300", "sh510300"],
        }
    )
    out = merge_ohlcv(old, new)
    assert list(out["date"]) == ["2026-09-28", "2026-09-29", "2026-09-30"]
    assert float(out.loc[out["date"] == "2026-09-29", "close"].iloc[0]) == 9.9


def test_merge_ohlcv_empty_new_keeps_old():
    old = pd.DataFrame({"date": ["2026-09-30"], "close": [1.0]})
    out = merge_ohlcv(old, pd.DataFrame())
    assert list(out["date"]) == ["2026-09-30"]
    assert float(out["close"].iloc[0]) == 1.0


def test_choose_dump_mode():
    assert choose_dump_mode(full=True, calendars_exist=True) == "dump_all"
    assert choose_dump_mode(full=True, calendars_exist=False) == "dump_all"
    assert choose_dump_mode(full=False, calendars_exist=False) == "dump_all"
    assert choose_dump_mode(full=False, calendars_exist=True) == "dump_update"


def test_polite_delay_seconds_disabled():
    assert polite_delay_seconds(False) == 0.0
    assert polite_delay_seconds(False, rng=object()) == 0.0


def test_polite_delay_seconds_enabled_range():
    class FixedRng:
        def randint(self, a, b):
            assert a == 1 and b == 3
            return 2

    assert polite_delay_seconds(True, rng=FixedRng()) == 2.0


def test_calendars_day_exists(tmp_path: Path):
    assert calendars_day_exists(tmp_path) is False
    cal = tmp_path / "calendars"
    cal.mkdir()
    (cal / "day.txt").write_text("2026-09-30\n", encoding="utf-8")
    assert calendars_day_exists(tmp_path) is True


def test_resolve_as_of_explicit_and_reference():
    assert resolve_as_of("2026-11-11", "2026-11-10", "2026-11-01") == "2026-11-01"
    assert resolve_as_of("2026-11-11", "2026-11-10") == "2026-11-10"
    assert resolve_as_of("2026-11-11", "2026-11-12") == "2026-11-11"
    assert resolve_as_of("2026-11-11", None) == "2026-11-11"


def test_resolve_run_as_of_uses_reference_bar():
    def fetch(symbol, session):
        assert symbol == "sh510300"
        assert session == "session"
        return pd.DataFrame({"date": ["2026-11-10"], "close": [1.0]})

    as_of, cached = resolve_run_as_of(None, "session", today="2026-11-11", fetch=fetch)
    assert as_of == "2026-11-10"
    assert list(cached) == ["sh510300"]


def test_resolve_run_as_of_explicit_does_not_fetch():
    def fetch(symbol, session):
        raise AssertionError(symbol)

    as_of, cached = resolve_run_as_of("2026-11-01", None, today="2026-11-11", fetch=fetch)
    assert as_of == "2026-11-01"
    assert cached == {}


def test_resolve_run_as_of_falls_back_when_reference_fails():
    def fetch(symbol, session):
        raise RetryableFetchError("down")

    as_of, cached = resolve_run_as_of(None, None, today="2026-11-11", fetch=fetch)
    assert as_of == "2026-11-11"
    assert cached == {}


def test_finish_etl_threshold():
    assert finish_etl(0, 1713) == (True, 0)
    assert failure_blocks_dump(0, 1713) is False
    assert finish_etl(2, 100) == (True, 1)
    assert failure_blocks_dump(2, 100) is False
    assert finish_etl(3, 100) == (False, 1)
    assert failure_blocks_dump(3, 100) is True
    assert finish_etl(1, 10) == (False, 1)


def test_fetch_with_retry_then_success():
    calls = {"n": 0}
    slept: list[float] = []

    def flaky(symbol, session):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableFetchError("reset")
        return pd.DataFrame({"date": ["2026-11-10"]})

    out = fetch_with_retry(
        "sh510300",
        session=None,
        max_retries=5,
        fetch=flaky,
        sleep=slept.append,
        jitter=lambda: 0.0,
    )
    assert calls["n"] == 3
    assert slept == [1.0, 1.5]
    assert list(out["date"]) == ["2026-11-10"]


def test_fetch_with_retry_exhausted():
    def always(symbol, session):
        raise RetryableFetchError("nope")

    with pytest.raises(RetryableFetchError):
        fetch_with_retry(
            "sh510300",
            session=None,
            max_retries=3,
            fetch=always,
            sleep=lambda _delay: None,
            jitter=lambda: 0.0,
        )


def test_fetch_with_retry_does_not_swallow_bugs():
    def bug(symbol, session):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        fetch_with_retry("sh510300", None, fetch=bug, sleep=lambda _delay: None, jitter=lambda: 0.0)


class _TimeoutSession:
    def __init__(self):
        self.kwargs = None

    def get(self, *_args, **kwargs):
        self.kwargs = kwargs
        raise requests.ConnectionError("reset")


def test_fetch_sina_etf_daily_retries_connection_errors_with_timeout():
    session = _TimeoutSession()
    with pytest.raises(RetryableFetchError):
        fetch_sina_etf_daily("sh510300", session)
    assert session.kwargs["timeout"] == HTTP_TIMEOUT


class _StatusResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code
        self.text = ""

    def raise_for_status(self):
        raise requests.HTTPError(str(self.status_code))


class _StatusSession:
    def __init__(self, status_code: int):
        self.response = _StatusResponse(status_code)
        self.calls = 0

    def get(self, *_args, **_kwargs):
        self.calls += 1
        return self.response


def test_fetch_sina_missing_symbol_is_empty():
    session = _StatusSession(404)
    frame = fetch_sina_etf_daily("sh589450", session)
    assert frame.empty
    assert session.calls == 1


def _write_ohlcv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _mini_qlib(root: Path, calendar: list[str], instruments: list[tuple[str, str, str]]) -> None:
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (root / "instruments").mkdir()
    lines = [f"{code.upper()}\t{start}\t{end}" for code, start, end in instruments]
    (root / "instruments" / "all.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_update_stage_tails_gaps_and_new_codes(tmp_path: Path):
    change = tmp_path / "change_csv"
    change.mkdir()
    qlib = tmp_path / "qlib"
    stage = tmp_path / "stage"
    calendar = ["2026-11-06", "2026-11-09", "2026-11-10", "2026-11-12"]
    _mini_qlib(
        qlib,
        calendar,
        [
            ("sh510300", "2026-11-06", "2026-11-10"),
            ("sh515160", "2026-11-06", "2026-11-06"),
        ],
    )
    _write_ohlcv(
        change / "sh510300.csv",
        [
            {"date": "2026-11-06", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 10, "code": "sh510300"},
            {"date": "2026-11-09", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 10, "code": "sh510300"},
            {"date": "2026-11-10", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 10, "code": "sh510300"},
        ],
    )
    _write_ohlcv(
        change / "sh515160.csv",
        [
            {"date": "2026-11-06", "open": 1, "high": 1, "low": 1, "close": 1.40, "volume": 10, "code": "sh515160"},
            {"date": "2026-11-10", "open": 1, "high": 1, "low": 1, "close": 1.42, "volume": 11, "code": "sh515160"},
            {"date": "2026-11-11", "open": 9, "high": 9, "low": 9, "close": 9, "volume": 9, "code": "sh515160"},
            {"date": "2026-11-12", "open": 1, "high": 1, "low": 1, "close": 1.43, "volume": 12, "code": "sh515160"},
        ],
    )
    _write_ohlcv(
        change / "sz159999.csv",
        [
            {"date": "2026-11-10", "open": 2, "high": 2, "low": 2, "close": 2, "volume": 5, "code": "sz159999"},
            {"date": "2026-11-12", "open": 3, "high": 3, "low": 3, "close": 3, "volume": 6, "code": "sz159999"},
        ],
    )
    original = (change / "sh515160.csv").read_text(encoding="utf-8")
    staged = build_update_stage(change, qlib, stage)
    assert (change / "sh515160.csv").read_text(encoding="utf-8") == original
    assert not (stage / "sh510300.csv").exists()
    assert set(staged.codes) == {"sh515160", "sz159999"}
    assert staged.gap_rows == 1

    gap = pd.read_csv(stage / "sh515160.csv")
    assert list(gap["date"]) == ["2026-11-09", "2026-11-10", "2026-11-12"]
    assert pd.isna(gap.loc[0, "close"])
    assert float(gap.loc[1, "close"]) == 1.42
    assert gap.loc[0, "code"] == "sh515160"

    fresh = pd.read_csv(stage / "sz159999.csv")
    assert list(fresh["date"]) == ["2026-11-10", "2026-11-12"]
    assert not list(stage.glob("*.tmp"))


def test_write_csv_atomic(tmp_path: Path):
    target = tmp_path / "sh510300.csv"
    write_csv_atomic(pd.DataFrame({"date": ["2026-11-10"], "close": [1.0]}), target)
    assert target.is_file()
    assert not (tmp_path / "sh510300.csv.tmp").exists()
    assert pd.read_csv(target)["close"].iloc[0] == 1.0


def _write_close_bin(path: Path, start: int, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.array([start, *values], dtype="<f").tofile(path)


def test_verify_bins_reports_short_and_shifted_spans(tmp_path: Path):
    calendar = ["2026-11-06", "2026-11-09", "2026-11-10"]
    _mini_qlib(
        tmp_path,
        calendar,
        [
            ("sh510300", "2026-11-06", "2026-11-10"),
            ("sh515160", "2026-11-06", "2026-11-10"),
            ("sz159642", "2026-11-06", "2026-11-10"),
        ],
    )
    _write_close_bin(tmp_path / "features" / "sh510300" / "close.day.bin", 0, [1.0, 1.1, 1.2])
    _write_close_bin(tmp_path / "features" / "sh515160" / "close.day.bin", 0, [1.0, 1.1])
    _write_close_bin(tmp_path / "features" / "sz159642" / "close.day.bin", 1, [1.1, 1.2])
    assert verify_bins(tmp_path) == ["sh515160", "sz159642"]


def test_fetch_counts_empty_skipped_and_retried(tmp_path: Path, monkeypatch):
    import etf_daily.etl.sina_fund_etl as etl

    monkeypatch.setattr(etl, "FUND_LIST_CSV", tmp_path / "fund_list.csv")
    calls: dict[str, int] = {}

    def fake_fetch(symbol, session):
        calls[symbol] = calls.get(symbol, 0) + 1
        if symbol == "sz159001":
            return pd.DataFrame()
        if symbol == "sh588000" and calls[symbol] == 1:
            raise RetryableFetchError("reset")
        return pd.DataFrame(
            {"date": ["2026-11-10"], "open": [1], "high": [1], "low": [1], "close": [1.5], "volume": [10]}
        )

    csv_dir = tmp_path / "change"
    csv_dir.mkdir()
    _write_ohlcv(
        csv_dir / "sh510300.csv",
        [{"date": "2026-11-10", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1, "code": "sh510300"}],
    )
    listed = pd.DataFrame({"基金代码": ["510300", "159001", "588000"]})
    counts = fetch_and_save_data_parallel(
        str(csv_dir),
        as_of="2026-11-10",
        workers=2,
        session=object(),
        fetch=fake_fetch,
        list_fetcher=lambda: listed,
    )
    assert counts.total == 3
    assert counts.skipped == 1
    assert counts.empty == 1
    assert counts.ok == 1
    assert counts.failed == []
    assert calls["sh588000"] == 2
    assert "sh510300" not in calls
    saved = pd.read_csv(csv_dir / "sh588000.csv")
    assert float(saved["close"].iloc[0]) == 1.5
    assert (tmp_path / "fund_list.csv").is_file()
