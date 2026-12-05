# Command dispatch

Running `etf-daily` with no arguments prints the command list and exits 0. An unknown first word prints that word and the same list, and exits 2.

## Sub-features

- `command-list` prints `etf-daily commands:` and exits 0.
- `unknown-command` prints `unknown command: not-a-command` and exits 2.

## How to get to it (user POV)

- Run `etf-daily` or `etf-daily --help` in a terminal to see the commands.
- Run `etf-daily` with a misspelled command and read the error.

## Driving it with verify-etf-daily

Preconditions:

- `ETF_DAILY_VERIFY_RUN` is set.
- Doctor printed `doctor: ok`.
- No data files are required. The drive still creates a scratch directory so the run is marked and cleaned up.

- **List commands.** Run `python3 .cursor/skills/verify-etf-daily/scripts/drive.py command-list`. Exit code is `0`. `stdout.txt` contains `etf-daily commands:` and the names `morning` and `rules7`.
- **Unknown command.** Run `python3 .cursor/skills/verify-etf-daily/scripts/drive.py unknown-command`. Exit code is `2`. `stderr.txt` contains `unknown command: not-a-command` and `etf-daily commands:`.
- **Proof.** Keep `command.txt`, `stdout.txt`, `stderr.txt`, and `exit_code.txt` under `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN/`.

## Gotchas

- `--help` and no arguments both exit 0. Do not treat exit 0 from `--help` as a pass for `unknown-command`.
- This drive does not source `config.env`. A dispatch check that only works because a local install's `etf-daily` script is on `PATH` is the wrong binary. The harness uses `python -m etf_daily` with this checkout's `src` on `PYTHONPATH`.
