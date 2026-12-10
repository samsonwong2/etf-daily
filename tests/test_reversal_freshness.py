"""Reversal-layer freshness: title note and the morning lag window."""
from __future__ import annotations

from datetime import date

import pandas as pd

from etf_daily.morning import reversal_sessions_behind
from etf_daily.plots.plot_adaptive_stage_pool import reversal_layer_note


def test_reversal_sessions_behind_counts_weekdays_before_as_of():
    assert reversal_sessions_behind(date(2026, 9, 22), date(2026, 9, 24)) == 2
    assert reversal_sessions_behind(date(2026, 9, 18), date(2026, 9, 24)) == 4
    assert reversal_sessions_behind(date(2026, 9, 24), date(2026, 9, 24)) == 0


def test_reversal_note_names_a_stale_layer(capsys):
    days = pd.bdate_range("2026-09-01", "2026-09-24")
    oos = pd.DataFrame({"as_of": days})
    rev = pd.DataFrame({"as_of": days[:-4]})
    note = reversal_layer_note(oos, rev, "2026-09-24")
    assert "反转确认层截至" in note
    assert "2026-09-18" in note
    assert "WARN" in capsys.readouterr().out


def test_reversal_note_is_empty_within_three_sessions(capsys):
    days = pd.bdate_range("2026-09-01", "2026-09-24")
    oos = pd.DataFrame({"as_of": days})
    rev = pd.DataFrame({"as_of": days[:-2]})
    assert reversal_layer_note(oos, rev, "2026-09-24") == ""
    assert capsys.readouterr().out == ""


def test_reversal_note_is_empty_when_current():
    days = pd.bdate_range("2026-09-01", "2026-09-24")
    frame = pd.DataFrame({"as_of": days})
    assert reversal_layer_note(frame, frame, "2026-09-24") == ""
