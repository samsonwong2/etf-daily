# etf-daily verification map

This directory is the maintained source for verifying user-facing `etf-daily` behavior that this skill can drive in isolation. Read this index, then use the matching feature file.

## Baseline preconditions

- Repo root is the checkout that contains `src/etf_daily` and `pyproject.toml`.
- `PYTHONPATH=src python3 -c "import etf_daily; print(etf_daily.__version__)"` prints `0.2.0`.
- `ETF_DAILY_VERIFY_RUN` is a new short id. Scratch is `/tmp/etf-daily-verify-$ETF_DAILY_VERIFY_RUN`. Evidence is `/tmp/etf-daily-verify-evidence/$ETF_DAILY_VERIFY_RUN`.
- Doctor reports `doctor: ok` before the drive, and `marker: ok` if a scratch instance is already being checked.
- Never pass a live `PLOTLY_ROOT`, `HRP_OUTPUT_DIR`, Qlib store, or `runtime/decision_packs` path to a drive.

## Driving conventions

- Start morning from the seed `drive.py` writes. Do not reuse a previous run's listing directory.
- Treat every command in the feature file as literal.
- Run actions through `python3 .cursor/skills/verify-etf-daily/scripts/drive.py <feature-id>`.
- Leave `/tmp/etf-daily-verify-evidence/<run>/` in place. Cleanup removes only the scratch directory named in `instance.txt`.

## Proof and skip reporting

- Capture the command, stdout, stderr, exit code, and the files the command wrote.
- Record the feature id from `feature.txt` with the artifact.
- An unmet precondition is a failure. Write the reason. Do not mark the feature verified through a different command.
- `etl`, `pool`, `regime`, `listing`, and `hrp` are outside this map until a drive exists that does not touch the shared store.

## Feature entry contract

Each feature file has an H1, one opening paragraph, then four H2 sections: `Sub-features`, `How to get to it (user POV)`, `Driving it with verify-etf-daily`, and `Gotchas`.

## Features

- [Morning receipt](./morning.md) covers a ready day (`TODAY`) and a missing pool (`STOP`).
- [Command dispatch](./command-dispatch.md) covers the command list and an unknown command.
- [Rules7 checklist](./rules7.md) covers the checklist write. The seed has no equity HTML batch, so the journey fails until a scratch copy is supplied.
