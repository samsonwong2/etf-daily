"""Partial listing results survive a broken worker pool. No qlib."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from etf_daily.plots import plot_adaptive_from_listing as listing


class _FakePm:
    def _init_qlib(self, _uri) -> None:
        return None


def _ctx() -> dict:
    return dict(
        pool=object(),
        pm=_FakePm(),
        ev=object(),
        rt={},
        out_dir=Path("/tmp"),
        end_date="2026-11-10",
        as_of="2026-11-10",
        train_cutoff="2026-04-01",
        start_override=None,
        listing_lookup={},
        incremental_mode="off",
        prev_listing=None,
        incremental_close_tol=1e-6,
        fair_path_extra_trail_years="off",
    )


def test_broken_pool_keeps_finished_rows(monkeypatch, capsys):
    class _Fut:
        def __init__(self, code: str) -> None:
            self.code = code

        def result(self):
            if self.code == "BAD":
                raise listing.BrokenProcessPool("worker died")
            return (
                self.code,
                {"code": self.code, "listing": "2020-01-01"},
                {"code": self.code, "method": "adx_di"},
                None,
            )

    class _Exec:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args) -> bool:
            del args
            return False

        def submit(self, fn, code: str):
            del fn
            return _Fut(code)

    monkeypatch.setattr(listing, "ProcessPoolExecutor", _Exec)
    monkeypatch.setattr(listing, "as_completed", lambda futs: list(futs))
    rows, summary, errors = listing._run_listing_batch(
        codes=["OK", "BAD", "LATER"],
        jobs=2,
        ctx=_ctx(),
        fail_fast=False,
    )
    assert [row["code"] for row in rows] == ["OK"]
    assert [row["code"] for row in summary] == ["OK"]
    assert errors[0]["code"] == "BAD"
    assert "BrokenProcessPool" in errors[0]["error"]
    assert "keeping 1 finished" in capsys.readouterr().out


def test_gap_fallback_names_the_multi_session_rebuild(monkeypatch, capsys):
    def _fake(code: str, **kwargs):
        del kwargs
        return (
            code,
            {"code": code, "listing": "2020-01-01", "plot_start": "2020-01-01", "plot_end": "2026-11-10"},
            {"code": code, "method": "adx_di", "_fallback_reason": "gap"},
            None,
        )

    monkeypatch.setattr(listing, "_process_one_listing_code", _fake)
    rows, summary, errors = listing._run_listing_batch(
        codes=["SH510300"],
        jobs=1,
        ctx=_ctx(),
        fail_fast=False,
    )
    assert not errors
    assert rows[0]["code"] == "SH510300"
    assert "_fallback_reason" not in summary[0]
    text = capsys.readouterr().out
    assert "reason=gap" in text
    assert "more than one new session" in text


def test_last_qlib_bar_before_as_of_warns():
    frame = pd.DataFrame(
        {"datetime": pd.to_datetime(["2026-11-09", "2026-11-06"]), "$close": [1.0, 1.1]}
    )
    warn = listing._qlib_last_bar_warn(frame, "2026-11-10")
    assert warn is not None
    assert "2026-11-09" in warn
    assert "2026-11-10" in warn
    assert listing._qlib_last_bar_warn(frame, "2026-11-09") is None


def test_listing_shell_disables_caches_and_still_runs_fig12():
    shell = Path("scripts/daily_adaptive_from_listing.sh").read_text(encoding="utf-8")
    assert "--no-train-cache" in shell
    assert "--no-listing-cache" in shell
    assert "--fair-path-extra-trail-years off" in shell
    assert "|| listing_rc=$?" in shell
    assert "|| fig12_rc=$?" in shell
    assert 'exit "${listing_rc}"' in shell
