"""Pure helpers for sina ETL incremental skip / merge / dump mode.

Kept free of akshare / network so unit tests stay offline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

POLITE_DELAY_MIN_S = 1
POLITE_DELAY_MAX_S = 3
FAILURE_RATIO_LIMIT = 0.02
OHLCV_FIELDS = ("open", "high", "low", "close", "volume")
STAGE_COLUMNS = ("date", *OHLCV_FIELDS, "code")


def csv_max_date(path: str | Path) -> Optional[str]:
    """Return max YYYY-MM-DD in CSV ``date`` column, or None if missing/empty."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        df = pd.read_csv(p, usecols=["date"])
    except (ValueError, pd.errors.EmptyDataError, OSError):
        return None
    if df.empty or "date" not in df.columns:
        return None
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dates.empty:
        return None
    return dates.max().strftime("%Y-%m-%d")


def should_skip_fund(max_date: Optional[str], as_of: str) -> bool:
    """Skip network fetch when local CSV already covers ``as_of`` (inclusive)."""
    if max_date is None:
        return False
    return str(max_date)[:10] >= str(as_of)[:10]


def merge_ohlcv(old_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Concat OHLCV frames, drop duplicate dates (keep last), sort by date."""
    if new_df is None or new_df.empty:
        return old_df.copy() if old_df is not None else pd.DataFrame()
    if old_df is None or old_df.empty:
        out = new_df.copy()
    else:
        out = pd.concat([old_df, new_df], ignore_index=True, sort=False)
    if "date" not in out.columns:
        return out
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out = out.drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def choose_dump_mode(full: bool, calendars_exist: bool) -> str:
    """Return ``dump_all`` or ``dump_update`` for qlib dump_bin.py."""
    if full or not calendars_exist:
        return "dump_all"
    return "dump_update"


def polite_delay_seconds(
    enabled: bool,
    rng: Any = None,
    *,
    min_s: int = POLITE_DELAY_MIN_S,
    max_s: int = POLITE_DELAY_MAX_S,
) -> float:
    """Return sleep seconds; 0 when polite delay is disabled."""
    if not enabled:
        return 0.0
    if rng is None:
        import random

        return float(random.randint(min_s, max_s))
    if hasattr(rng, "integers"):
        return float(rng.integers(min_s, max_s + 1))
    return float(rng.randint(min_s, max_s))


def calendars_day_exists(qlib_dir: str | Path) -> bool:
    return Path(qlib_dir).joinpath("calendars", "day.txt").is_file()


def resolve_as_of(today: str, reference_max: Optional[str], explicit: Optional[str] = None) -> str:
    """Pick the incremental cutoff.

    An explicit ``--as-of`` wins. Otherwise use the earlier of today and the
    reference fund's latest bar, so a pre-close or weekend run does not treat
    today as a missing session. Fall back to today when the reference bar is
    unknown.
    """
    if explicit:
        return str(explicit)[:10]
    today_text = str(today)[:10]
    if not reference_max:
        return today_text
    return min(today_text, str(reference_max)[:10])


def failure_blocks_dump(failed: int, total: int, limit: float = FAILURE_RATIO_LIMIT) -> bool:
    """True when failures are too large a share of the universe to dump.

    A ratio equal to ``limit`` still dumps. The caller exits non-zero whenever
    any failure remains, including when the ratio is inside the limit.
    """
    if failed <= 0 or total <= 0:
        return False
    return (failed / total) > limit


def finish_etl(failed: int, total: int, limit: float = FAILURE_RATIO_LIMIT) -> tuple[bool, int]:
    """Return ``(run_dump, exit_code)`` after the retry pass.

    Over the failure ratio, skip dump and exit 1. Fewer failures still dump
    (their CSVs are already written) and then exit 1. No failures exit 0.
    """
    if failure_blocks_dump(failed, total, limit):
        return False, 1
    if failed > 0:
        return True, 1
    return True, 0


def write_csv_atomic(frame: pd.DataFrame, path: str | Path) -> None:
    """Write CSV via a sibling temp file so a killed run cannot truncate it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, target)


def read_calendar_days(qlib_dir: str | Path) -> list[str]:
    path = Path(qlib_dir) / "calendars" / "day.txt"
    if not path.is_file():
        return []
    days: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()[:10]
        if len(text) == 10:
            days.append(text)
    return days


def read_instruments(qlib_dir: str | Path) -> list[tuple[str, str, str]]:
    """Return ``(symbol_lower, start, end)`` from ``instruments/all.txt``."""
    path = Path(qlib_dir) / "instruments" / "all.txt"
    if not path.is_file():
        return []
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        rows.append((parts[0].strip().lower(), parts[1].strip()[:10], parts[2].strip()[:10]))
    return rows


def prepare_ohlcv_frame(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    """Normalize dates and OHLCV columns. Duplicate dates keep the last row."""
    if frame is None or frame.empty or "date" not in frame.columns:
        return pd.DataFrame(columns=list(STAGE_COLUMNS))
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out = out[out["date"].str.len() == 10]
    for column in OHLCV_FIELDS:
        if column not in out.columns:
            out[column] = np.nan
        else:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    out["code"] = code
    out = out.drop_duplicates(subset=["date"], keep="last")
    return out.loc[:, list(STAGE_COLUMNS)].sort_values("date").reset_index(drop=True)


def _rows_on_calendar(frame: pd.DataFrame, calendar: set[str], last_calendar_day: str) -> pd.DataFrame:
    """Drop dates that sit inside the calendar span but are not sessions.

    Dates after the current calendar are kept: dump_update treats them as new
    sessions. A non-session inside the span would be appended as an extra bar
    and shift every later value.
    """
    if frame.empty:
        return frame
    if not last_calendar_day:
        return frame
    dates = frame["date"]
    return frame[dates.isin(calendar) | (dates > last_calendar_day)].reset_index(drop=True)


@dataclass(frozen=True)
class UpdateStage:
    codes: tuple[str, ...]
    gap_rows: int


def build_update_stage(change_csv_dir: str | Path, qlib_dir: str | Path, stage_dir: str | Path) -> UpdateStage:
    """Write only the rows ``dump_update`` needs, plus NaN bars for missing sessions.

    Existing instruments contribute rows dated after their instrument end.
    Calendar sessions in ``(end, last row]`` that the CSV lacks become NaN
    OHLCV rows, so qlib appends a bar per session instead of closing the gap
    by shifting later prices forward. Symbols absent from ``all.txt`` are
    copied in full. Symbols with nothing after their end are omitted.

    Gap rows are written only under ``stage_dir``. ``change_csv`` is not modified.
    """
    change_dir = Path(change_csv_dir)
    stage = Path(stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    for stale in stage.glob("*.csv"):
        stale.unlink()

    calendar = read_calendar_days(qlib_dir)
    calendar_set = set(calendar)
    last_calendar_day = calendar[-1] if calendar else ""
    ends = {code: end for code, _start, end in read_instruments(qlib_dir)}

    tails: dict[str, tuple[str, pd.DataFrame]] = {}
    fresh: dict[str, pd.DataFrame] = {}
    new_dates: set[str] = set()

    for csv_path in sorted(change_dir.glob("*.csv")):
        code = csv_path.stem.lower()
        if not code:
            continue
        try:
            date_only = pd.read_csv(csv_path, usecols=["date"])
        except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        probed = pd.to_datetime(date_only["date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna()
        if probed.empty:
            continue
        inst_end = ends.get(code)
        if inst_end is not None and str(probed.max()) <= inst_end:
            continue
        try:
            raw = pd.read_csv(csv_path)
        except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        frame = prepare_ohlcv_frame(raw, code)
        if frame.empty:
            continue
        if inst_end is None:
            fresh[code] = frame
            new_dates.update(day for day in frame["date"] if not last_calendar_day or day > last_calendar_day)
            continue
        kept = _rows_on_calendar(frame, calendar_set, last_calendar_day)
        tail = kept[kept["date"] > inst_end]
        if tail.empty:
            continue
        tail = tail.reset_index(drop=True)
        tails[code] = (inst_end, tail)
        new_dates.update(day for day in tail["date"] if not last_calendar_day or day > last_calendar_day)

    extended = list(calendar)
    seen = set(calendar)
    for day in sorted(new_dates):
        if day not in seen:
            extended.append(day)
            seen.add(day)

    written: list[str] = []
    gap_rows = 0
    for code, frame in sorted(fresh.items()):
        write_csv_atomic(frame, stage / f"{code}.csv")
        written.append(code)

    for code, (inst_end, tail) in sorted(tails.items()):
        last = str(tail["date"].max())
        have = set(tail["date"])
        missing = [day for day in extended if inst_end < day <= last and day not in have]
        pieces = [tail]
        if missing:
            gap = pd.DataFrame(
                {
                    "date": missing,
                    "open": np.nan,
                    "high": np.nan,
                    "low": np.nan,
                    "close": np.nan,
                    "volume": np.nan,
                    "code": code,
                }
            )
            gap_rows += len(missing)
            pieces.append(gap)
        out = pd.concat(pieces, ignore_index=True)
        out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        write_csv_atomic(out.loc[:, list(STAGE_COLUMNS)], stage / f"{code}.csv")
        written.append(code)

    return UpdateStage(codes=tuple(written), gap_rows=gap_rows)


def verify_bins(qlib_dir: str | Path) -> list[str]:
    """Return lowercase codes whose ``close.day.bin`` span disagrees with ``all.txt``.

    The first float is the calendar index of the first bar. ``start + n - 1``
    must be the calendar index of the instrument end, and the stored start
    index must match the instrument start. A missing session that was appended
    without a NaN bar fails this check.
    """
    calendar = read_calendar_days(qlib_dir)
    index = {day: position for position, day in enumerate(calendar)}
    bad: list[str] = []
    for code, start, end in read_instruments(qlib_dir):
        bin_path = Path(qlib_dir) / "features" / code / "close.day.bin"
        if not bin_path.is_file():
            bad.append(code)
            continue
        try:
            values = np.fromfile(bin_path, dtype="<f")
        except OSError:
            bad.append(code)
            continue
        if values.size < 2 or not np.isfinite(values[0]):
            bad.append(code)
            continue
        start_idx = int(values[0])
        last_idx = start_idx + int(values.size) - 2
        expected_end = index.get(end)
        expected_start = index.get(start)
        if expected_end is None or last_idx != expected_end:
            bad.append(code)
            continue
        if expected_start is not None and start_idx != expected_start:
            bad.append(code)
    return bad
