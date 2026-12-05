"""Print the AkShare spot reading for SH518880 against two hand-copied cards.

Uses the same Sina ETF spot fetch as the intraday snapshot
(``ak.fund_etf_category_sina``). One name, one request, then exit.
Not a daily command, and not an order.
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from etf_daily.lib.one_etf_spot_alert import EXAMPLE_CODE, format_once
from etf_daily.lib.regime_transition_live_snapshot import fetch_akshare_etf_spot_ohlcv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=date.today().isoformat(), help="session date, YYYY-MM-DD")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    captured_at = pd.Timestamp.now().isoformat(timespec="seconds")
    frame = fetch_akshare_etf_spot_ohlcv(
        [EXAMPLE_CODE],
        as_of=args.as_of,
        captured_at=captured_at,
    )
    row = frame.iloc[0]
    volume = float(row["volume"]) if pd.notna(row["volume"]) else None
    print(
        format_once(
            float(row["close"]),
            volume=volume,
            source=str(row["source"]),
            captured_at=str(row["captured_at"]),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
