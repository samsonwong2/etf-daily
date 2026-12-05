---
name: verify-etf-daily
description: "Drive the etf-daily CLI the way a user does and capture proof. Use for the morning receipt, the command list, an unknown command, or a rules7 checklist on a scratch copy of a from-listing directory. Use when a change touches cli.py, morning.py, or the rules7 scan and the behavior has to be shown on the real command, not only in unit tests."
---

# Verify etf-daily

Primary surface: the `etf-daily` CLI (`python -m etf_daily`). It is a one-shot process, not a server. Secondary surface: HTML and JSON files the command writes. There is no web port, no login, and no database migration.

`etl`, `pool`, `cluster-review`, `regime`, `adaptive`, `listing`, `hrp`, `triggers`, and `b1235` read `config.env`, the Qlib store, or `runtime/decision_packs`. This skill does not drive them. Two of those runs would share the user's data. A missing Qlib store is a failed precondition, not a pass by another command.

Scripts live next to this file. Run them from the repo root with `python3`. They are executable.

## Launch

No process stays up. Ready means this checkout imports.

```bash
PYTHONPATH=src python3 -c "import etf_daily; print(etf_daily.__version__)"
```

Ready when stdout is `0.2.0` and the exit code is 0. Python must be 3.12 or newer. The import does not read `config.env`.

Each drive creates an empty scratch directory `/tmp/etf-daily-verify-$ETF_DAILY_VERIFY_RUN/` and, for morning, writes verification scaffolding into it (a fake listing, pool file, validation dir, and d080 page). That scaffolding is not user data. `drive.py` then starts `python -m etf_daily` with `PYTHONPATH` set to this checkout's `src`, and with `PLOTLY_ROOT`, `HRP_OUTPUT_DIR`, and `VALIDATION_DIR` pointed at the scratch directory so a missed flag cannot fall through to `~/etf-daily-output`.

Pick a new run id per attempt. Reusing an id reuses that scratch directory.

```bash
export ETF_DAILY_VERIFY_RUN=run1
python3 .cursor/skills/verify-etf-daily/scripts/drive.py morning-today
```

Teardown is `cleanup.py` in the Cleanup section. It does not delete the evidence directory.

## Doctor

Run this before trusting a drive, and whenever a drive looks wrong. It only reads.

```bash
python3 .cursor/skills/verify-etf-daily/scripts/doctor.py
```

With no `ETF_DAILY_VERIFY_ROOT`, a healthy checkout prints `doctor: ok`, `version: 0.2.0`, `surface: cli`, `port: none`, and `instance: none`.

After a drive has created the scratch directory, point doctor at it:

```bash
export ETF_DAILY_VERIFY_ROOT=/tmp/etf-daily-verify-$ETF_DAILY_VERIFY_RUN
python3 .cursor/skills/verify-etf-daily/scripts/doctor.py
```

Worth driving only when it also prints `marker: ok` and `production_paths: untouched`. The marker file is `.verify-etf-daily`, written by `drive.py`. Doctor exits 1 when the path is missing that marker, sits outside `/tmp/etf-daily-verify-*`, or overlaps `config.env`'s `PLOTLY_ROOT` / `HRP_OUTPUT_DIR` / `TEMP_DIR`, `~/etf-daily-output`, or the repo's `runtime/` tree.

## Drive

The harness is `drive.py`. One feature id per invocation. It records the command, stdout, stderr, and exit code under `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN/`.

```bash
export ETF_DAILY_VERIFY_RUN=run1
python3 .cursor/skills/verify-etf-daily/scripts/drive.py morning-today
python3 .cursor/skills/verify-etf-daily/scripts/drive.py morning-stop
python3 .cursor/skills/verify-etf-daily/scripts/drive.py command-list
python3 .cursor/skills/verify-etf-daily/scripts/drive.py unknown-command
ETF_DAILY_RULES7_LISTING=/tmp/etf-daily-verify-run1/listing-copy \
  python3 .cursor/skills/verify-etf-daily/scripts/drive.py rules7
```

`morning-today` and `morning-stop` build their own seed. `command-list` runs `python -m etf_daily` with no arguments. `unknown-command` runs `python -m etf_daily not-a-command`. `rules7` does not invent a from-listing batch. See `features/rules7.md`.

Stable handles are the command names in `src/etf_daily/cli.py` (`COMMANDS`) and the morning flags `--as-of`, `--next-day`, `--listing-dir`, `--adaptive-dir`, `--pool-txt`, `--validation-dir`, `--hrp-file`. Do not drive morning by omitting those flags. The default listing path is `$PLOTLY_ROOT/{YYYYMMDD}_from_listing`.

A second run with a different `ETF_DAILY_VERIFY_RUN` can proceed beside the first. They do not share a port or a data directory. Do not point either run at the user's `config.env` paths.

## Evidence

Proof for a drive is the set of files in `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN/`:

- `feature.txt` — feature id
- `command.txt` — the `python -m etf_daily` invocation
- `stdout.txt`, `stderr.txt`, `exit_code.txt`
- for morning: `morning_receipt.json` and `morning.html`, copied from the scratch listing directory
- for rules7, on success: the checklist `.csv` and `.md`
- `instance.txt` — scratch path cleanup will delete
- `failure.txt` — present only when the drive failed

Standards:

- Exercise `python -m etf_daily`. Do not call `morning.main` or `run_state_machine` and call that this skill's proof.
- Keep the action (the command file) and the resulting state (exit code plus the written receipt or checklist).
- Morning's side effect is two files in the listing directory: `morning_receipt.json` and `morning.html`. Rules7's side effect is `rules7_checklist_{YYYYMMDD}.csv` and the `.md` beside it.
- The morning seed is scaffolding the drive creates. It does not mock the CLI. There is no test-only endpoint.
- This CLI has no dry-run flag. A real `morning` or `rules7` write is the observation. Confirm the files exist under the scratch listing directory, then confirm the copies exist under the evidence directory.

## Cleanup

```bash
export ETF_DAILY_VERIFY_RUN=run1
python3 .cursor/skills/verify-etf-daily/scripts/cleanup.py
```

Cleanup reads `instance.txt` and deletes that directory only when it is `/tmp/etf-daily-verify-<run>/` and it is not the evidence directory. It does not kill by process name. The morning and dispatch commands are already finished when `drive.py` returns. Evidence under `/tmp/etf-daily-verify-evidence/<run>/` stays.

## Helpers

- `python3 .cursor/skills/verify-etf-daily/scripts/doctor.py`
- `python3 .cursor/skills/verify-etf-daily/scripts/drive.py <feature-id>`
- `python3 .cursor/skills/verify-etf-daily/scripts/cleanup.py`

`drive.py` requires `ETF_DAILY_VERIFY_RUN`. Feature recipes are in `features/README.md`.
