# Morning receipt

Morning receipt reads one listing directory and writes `morning.html` plus `morning_receipt.json` into it. `TODAY` means the landed files are present and the last bar is `--as-of`, and the page shows the short list. `STOP` means a landed file is missing, the page says so, and the short list is hidden.

## Sub-features

- `morning-today` writes a `TODAY` receipt and a page that contains the short list for `SH510300`.
- `morning-stop` writes a `STOP` receipt when the pool file is missing and hides the table.

## How to get to it (user POV)

- Run `etf-daily morning --as-of YYYY-MM-DD --next-day YYYY-MM-DD` after `accept_eod`, using that day's `{YYYYMMDD}_from_listing` directory.
- Open `morning.html` in the listing directory and read the status line and, when the day is ready, the table.

## Driving it with verify-etf-daily

Preconditions:

- `ETF_DAILY_VERIFY_RUN` is set to a new id.
- Doctor printed `doctor: ok` for this checkout.
- The seed is the one `drive.py` writes. It is a scratch listing for `2026-09-24` / `2026-09-25` with equity `SH510300`, bond `SH511010`, a pool file, triggers, `go_nogo.json` with `pass: true`, a reversal file dated `2026-09-24`, and a d080 HTML file. Do not replace it with `~/etf-daily-output`.

- **Ready day.** Run `python3 .cursor/skills/verify-etf-daily/scripts/drive.py morning-today`. Exit code in `exit_code.txt` is `0`. `morning_receipt.json` has `"label": "TODAY"`. `morning.html` contains `文件齐，最后一根是 2026-09-24`, `<table>`, and `SH510300`. Stdout contains `morning TODAY`.
- **Missing pool.** Run `python3 .cursor/skills/verify-etf-daily/scripts/drive.py morning-stop` with a different `ETF_DAILY_VERIFY_RUN` or after cleanup and a new drive. Exit code is `1`. The receipt label is `STOP`. The page contains `STOP 这页不是今天` and does not contain `<table>`.
- **Proof.** Keep `command.txt`, `stdout.txt`, `stderr.txt`, `exit_code.txt`, `morning_receipt.json`, and `morning.html` under `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN/`.

## Gotchas

- Omitting `--listing-dir` writes into `$PLOTLY_ROOT`. This drive always passes scratch paths, and it also points `PLOTLY_ROOT` at the scratch tree.
- `STOP` is a successful observation of the missing-pool path. It is not a pass for `morning-today`.
- The bond `SH511010` is in the seed pool and must not show up as a missing trigger on the `TODAY` receipt.
- `go_nogo` false is `WARN`, not `STOP`. The seed sets `pass` true so `morning-today` is `TODAY`.
- The one-candle HTML is scaffolding for morning. It is not a from-listing batch and must not be reused as a rules7 proof.
