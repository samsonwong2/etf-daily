# Rules7 checklist

Rules7 reads every equity HTML file in a from-listing directory and writes `rules7_checklist_{YYYYMMDD}.csv` and `.md` back into that directory. Bond names are skipped. The page is research output for day T. It does not send orders.

## Sub-features

- `rules7` writes the checklist csv and markdown for the scratch copy, with no per-name skip file.

## How to get to it (user POV)

- Run `etf-daily rules7 --listing-dir "$PLOTLY_ROOT/YYYYMMDD_from_listing"` after `listing` has written that directory.
- Open the markdown checklist in that directory.

## Driving it with verify-etf-daily

Preconditions:

- `ETF_DAILY_VERIFY_RUN` is set and the scratch directory exists or will be created by `drive.py`.
- A real equity from-listing directory has been copied into the scratch tree. `ETF_DAILY_RULES7_LISTING` points at that copy.
- The copy's name contains the day as eight digits, or the command cannot derive `--as-of`.
- Doctor printed `doctor: ok`. The listing path is under `/tmp/etf-daily-verify-$ETF_DAILY_VERIFY_RUN/`.

- **Unmet seed.** Run `python3 .cursor/skills/verify-etf-daily/scripts/drive.py rules7` without `ETF_DAILY_RULES7_LISTING`. The drive exits 1 and `failure.txt` says the seed has no equity from-listing HTML batch. That is a failure, not a pass.
- **Checklist.** With the copy in place, run `ETF_DAILY_RULES7_LISTING=<scratch copy> python3 .cursor/skills/verify-etf-daily/scripts/drive.py rules7`. Exit code is `0`. The copy contains `rules7_checklist_*.csv` and the matching `.md`. It does not contain `rules7_checklist_*_skipped.csv`. Stdout contains `[OK]`.
- **Proof.** Keep `command.txt`, `stdout.txt`, `stderr.txt`, `exit_code.txt`, and the copied checklist files under `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN/`.

## Gotchas

- The morning one-candle scaffold is not a from-listing batch. Pointing rules7 at it fails the scan and must not be recorded as a checklist pass.
- The command writes the checklist into the listing directory it was given. A path under the live `PLOTLY_ROOT` is refused because it is outside the scratch instance.
- Cluster annotation reads a d080 CSV under the home decision-pack directories when `--cluster-csv` is omitted. A missing cluster file skips annotation. It does not by itself fail the checklist. Do not copy those CSVs into the repo to make the drive pass.
- Bond HTML is skipped on purpose. A skip line for a bond is not a failed equity scan. A `*_skipped.csv` means an equity name threw, and the drive fails.
