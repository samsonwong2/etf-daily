"""Lock return values and defaults a later move must not change."""
from __future__ import annotations

import subprocess
from pathlib import Path

from etf_daily.cli import _dated
from etf_daily import morning as morning_mod
from etf_daily.plots.add_fig12_six_states import parse_html_label as fig12_page_label
from etf_daily.regime.backtest_regime_transition_signals import build_parser
from etf_daily.scripts.backtest_fig12_six_states_pool import (
    list_equity_html,
    parse_html_label,
)

_NAME = "regime_transition_SH510300_沪深300_20200101_20261106_adaptive.html"
_BOND = "regime_transition_SH511010_国债ETF_20200101_20261106_adaptive.html"


def test_html_labels_keep_their_second_values():
    path = Path(_NAME)
    assert parse_html_label(path) == ("SH510300", "沪深300")
    assert fig12_page_label(path) == ("SH510300", "SH510300 沪深300")


def test_list_equity_html_prints_skip_bond(tmp_path: Path, capsys):
    equity = tmp_path / _NAME
    bond = tmp_path / _BOND
    equity.write_text("", encoding="utf-8")
    bond.write_text("", encoding="utf-8")
    found = list_equity_html(tmp_path)
    printed = capsys.readouterr().out
    assert found == [equity]
    assert "[skip bond]" in printed
    assert "SH511010 国债ETF" in printed


def test_dated_jobs_default_is_eight(monkeypatch):
    seen: list[dict[str, str]] = []

    def fake_run(cmd, cwd, env, check):
        del cwd, check
        seen.append(dict(env))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("etf_daily.cli.subprocess.run", fake_run)
    assert _dated([], "etf-daily regime", "daily_regime_transition_validation.sh") == 0
    assert seen[-1]["JOBS"] == "8"
    assert build_parser().get_default("jobs") == 1


def test_morning_default_hrp_path_uses_d080(tmp_path: Path, monkeypatch):
    hrp_root = tmp_path / "hrp"
    listing = tmp_path / "listing"
    seen: list[Path] = []
    real_receipt = morning_mod.build_receipt

    def spy(**kwargs):
        seen.append(kwargs["hrp_file"])
        return real_receipt(**kwargs)

    monkeypatch.setenv("HRP_OUTPUT_DIR", str(hrp_root))
    monkeypatch.setattr(morning_mod, "build_receipt", spy)
    code = morning_mod.main(
        [
            "--as-of",
            "2026-11-06",
            "--next-day",
            "2026-11-09",
            "--listing-dir",
            str(listing),
            "--pool-txt",
            str(tmp_path / "missing-pool.txt"),
            "--validation-dir",
            str(tmp_path / "validation"),
            "--adaptive-dir",
            str(tmp_path / "adaptive"),
        ]
    )
    assert code == 1
    assert seen[-1] == hrp_root / "20261106" / "hrp_dendrogram_20261106_d080.html"
    assert (listing / "morning.html").is_file()
