# Candidate pool

`etf-daily pool` builds the candidate pool from the local Qlib fund store and `paths.fund_list_csv`. It writes under `paths.temp_dir`:

- `cluster_mapping.csv` — every name considered, with its cluster, cluster metrics (`mean_corr`, `mean_volatility`, `mean_return`, `avg_volume`), and history-day counts
- `cluster_mapping_selected_YYYYMMDD.csv` — the machine selection for that run
- `cluster_mapping_selected.txt` — the hand-maintained selection in Qlib instrument format

The hand-maintained file is `cluster_mapping_selected.csv`. A normal run does not overwrite it. `cluster-review` treats that file as the pool under review. If it does not exist yet, `pool` copies the dated CSV into place and says so. `--auto-selected-suffix -` writes the hand file directly. `scripts/accept_eod.sh` passes the as-of date as the suffix.

`etf-daily cluster-review` then checks that each selected name is still a reasonable representative of its cluster. `--future-end` defaults to today.

`src/etf_daily/pool/shared_filter_config.json` only holds `provider_uri`, `test_period`, and `fund_list_csv`. Clustering and filter thresholds live in `src/etf_daily/pool/builder/constants.py`. `POOL_DIST_T`, `POOL_TARGET_COUNT`, `POOL_INTRA_CLUSTER_CORR_LIMIT`, `POOL_SCORING_MODE`, `POOL_PLAN_B_COVERAGE`, and `POOL_NEAR_CLONE_IDX` override the matching constants without editing the file.

`test_period[1]` (currently `2026-10-30`) is a frozen build end, not "today". It sets the clustering window and the inception cutoff. `cluster-review` scores a trailing window that ends on the last bar on or before `--future-end`, and the report names that bar as the anchor date. The audit extension inside the same command still scores forward from `test_period[1]`. Names listed after the frozen build end stay out of the machine pool; add them by editing the hand CSV. The inception filter uses the fund list's 成立日期 column, not the exchange listing date, so a fund incorporated before the cutoff and listed after it is not dropped as `inception_after_cutoff`. If Qlib has no bars for it inside the frozen window it is marked `missing_from_qlib_data`.

The implementation is `src/etf_daily/pool/builder/` (`cli.py` runs the build, `daily_review.py` runs the review). `src/etf_daily/pool/build_pool.py` is a thin wrapper around the same build.

There is no CSI800/CSI1000 merge step. Edit the fund list CSV to add or remove a fund, then run `etf-daily pool` again.
