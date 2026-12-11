# etf-daily

Daily commands for a local Chinese ETF universe: refresh fund data, build a candidate pool, update the regime-transition signal, draw one HTML page per fund from its listing date, and write an HRP dendrogram plus a rules checklist.

The pages are research output. They do not send orders.

Qlib fund data is required and is not downloaded by `pip`. Install Qlib the way you already do on this machine, then install this checkout. `pyqlib` is an optional extra for environments where that wheel installs cleanly.

中文说明：[README_zh.md](README_zh.md)。

## Example

`listing` writes the main page: one HTML file per fund, from its listing date through the as-of day. This checkout includes one page, so the layout can be read without a local Qlib store. Chart labels are Chinese. The same walkthrough is in [README_zh.md](README_zh.md#产出示例).

[沪深300红利ETF建信 SH512530, 2019-09-23 to 2026-12-11](examples/listing/regime_transition_SH512530_沪深300红利ETF建信_20190923_20261211_adaptive.html)

Clone or download the file and open it in a browser. The GitHub file view shows the source. This copy is the intraday snapshot taken at 2026-12-11 12:35:43. The header marks it as provisional, ahead of the official close, and the trend, ED layer, and trade marks include that bar.

The fund is 沪深300红利ETF建信 (SH512530), 1,750 daily bars. The header states the trend as MA20缠绕, 0.3% under MA20 = 1.7469, and says the state is not a forecast. The rule drawn on the page is `adx_di` adaptive segments, long only: buy when price enters the up state, sell when it leaves. Down and range states stay in cash. A segment is colored from its confirmation day, after it has lasted at least 10 bars.

On this fund the self-trained choice is buy and hold. Using only this fund's history before the train cutoff 2026-04-01, hold_up was −12.2%, buy-and-hold was +65.2%, and cash was 0. That choice is an annotation. The hold_up buy and sell marks stay on the chart. On the header's closed-trade count, with the open position marked to the last bar, hold_up is −13.8% and buy-and-hold is +76.9%, across 22 round trips with a 41% win rate. Prices exclude dividends, and costs are not deducted. The header records the gap as edge −90.7 percentage points.

The bar at the top sets `start-date` and `end-date`. After a change, every row rescales its Y axis to that window. The figure 1 screenshot uses 2025-06-01 through 2026-12-11. The other screenshots use the full range from the listing date.

### Figure 12, six-state background

![Figure 12, six-state background for SH512530 from the listing date through 2026-12-11](docs/images/example-sh512530/fig12-six-states.png)

Figure 12 is a clean candlestick chart. The background is six trend states: ①过热, ②急跌刀锋, ③趋势下行, ④底部修复, ⑤趋势上行, ⑥震荡. The heading on this page names the current state ②急跌刀锋. The shading is a trend partition.

### Figure 1, price, 2025-06-01 to 2026-12-11

![Figure 1 price and volume, window 2025-06-01 to 2026-12-11](docs/images/example-sh512530/price-202506-202612.png)

Figure 1 is price: candles, MA5 / MA10 / MA20, the up / down / range background, and figure 2 volume underneath. The last bar's close on this snapshot is 1.742.

Marks on this panel:

- Triangles are quantile switches observable that day. The default tags are up and down. A buy or sell tag is drawn only after the lockbox gate passes.
- Hollow diamonds are reversal confirmations, placed on the confirmation day. Light diamonds are T+3. Dark diamonds are T+10. The header says they use future `post_ret`, and it labels them 非买卖单.
- Green diamonds marked B and red diamonds marked S are the hold_up buys and sells. On the full page the last buy mark is 2026-09-09 and the last sell mark is 2026-11-13.
- ED and RU sit on the diagnostic layer. The header says they leave the buy and sell marks unchanged.

### Figures 3–5, volatility and fair annualized return

![Figures 3 to 5, realized volatility, fair annualized return, and the gap](docs/images/example-sh512530/vol-fair-return.png)

Figure 3 draws annualized rv5 and rv20 on the left and the 120-day percentile of vol5 on the right. On the last bar, rv5 is about 6.6%, rv20 is about 12.0%, and the vol5 percentile is about 6.7%. Figure 4 is the fair annualized need, erp × σ / σ_anchor, set against the 4.3% calendar anchor of 沪深300ETF. The bars are the 20-day realized return minus that fair return. The last fair annualized reading is about 2.5%. Figure 5 uses rv5, and the bars are the 5-day gap.

### Figure 6, net value

![Figure 6, buy-and-hold, hold_up, and cash, rebased to 1](docs/images/example-sh512530/nav.png)

Figure 6 starts at 1. The red line is buy and hold, the blue line is hold_up, and the dashed line is cash. On the last bar the three levels are about 1.77, 0.86, and 1.00. The note beside the train cutoff 2026-04-01 is why this fund's selected policy is buy and hold.

### Figures 7–11, fair path

![Figures 7 to 11, candles against the fair path at five horizons](docs/images/example-sh512530/fair-path-fig7-11.png)

Figures 7–11 draw the same candles against a causal log-linear trend at five horizons: 2 years, 1 year, 6 months, 3 months, and 1 month. The middle line is that trend, fit through the close of that day. Figure 4's fair annualized series is separate, and is anchored at 4.3% on 沪深300ETF. The outer rails are an expanding 95th percentile of absolute log residuals. Figures 7–10 also draw that day's EWMA residual rail. On the last bar the path's annualized slope `g` reads 7.5%, 8.0%, 35.9%, 36.1%, and −8.1%. The 2-year P95 rail is ±10.1%, and the 2-year EWMA rail is ±6.7%. How to read the rails is in [docs/fair-path.md](docs/fair-path.md).

The page is research output. It does not send orders.

## Install

```bash
pip install -e ".[dev]"
cp config.env.example config.env
cp configs/paths.example.json configs/paths.json
```

Edit the two copies. `config.env` sets `PY`, `PLOTLY_ROOT`, `HRP_OUTPUT_DIR`, and `TEMP_DIR`. `configs/paths.json` holds data paths, including `paths.qlib_scripts_dir` for `etl`. A missing file exits and names the example.

`configs/production_regime_switch_ewma_shrink.json` is still read when `configs/paths.json` is absent.

Point two symlinks at your regime shard directory and model cache. Do not copy those CSVs into git:

```bash
scripts/link_decision_packs.sh /path/to/decision_packs
```

That links `runtime/decision_packs/20260720` and `runtime/decision_packs/regime_transition_model_cache`.

## Daily order

Run these in order. `listing` reads frozen hold-up configs from `$PLOTLY_ROOT/_train_cache` and trains any pool name that cache does not have yet. It does not read `{YYYYMMDD}all_adaptive`.

Only `listing` writes the HTML under `$PLOTLY_ROOT/20261026_from_listing`. The date comes from `--as-of`. The other commands write fund data, a candidate pool, cluster tables, a regime signal shard, an HRP page, or a checklist.

```bash
etf-daily etl
etf-daily pool
etf-daily cluster-review
etf-daily regime --skip-html
etf-daily listing --as-of 2026-10-26
etf-daily hrp --as-of 2026-10-26
etf-daily hrp --dist-t 0.8 --as-of 2026-10-26
etf-daily rules7 --listing-dir "$PLOTLY_ROOT/20261026_from_listing"
etf-daily forward --listing-dir "$PLOTLY_ROOT/20261026_from_listing"
etf-daily forward-page --listing-dir "$PLOTLY_ROOT/20261026_from_listing"
```

`listing` is incremental unless the shell is run with `INCREMENTAL=0`. A change to the page text, hover, legend, or regime-label version redraws that name in full once, then later nights append again. Figure 12 runs unless `FIG12=0`.

`scripts/accept_eod.sh --as-of YYYY-MM-DD --next-day YYYY-MM-DD` runs etl, pool, cluster-review for that date, regime, listing, `hrp --dist-t 0.8`, triggers, and the morning receipt. It exits first if `config.env` or a paths json is missing.

### `etf-daily etl`

Refreshes the fund list and Qlib binary data. This needs network access and `paths.qlib_scripts_dir`. Prices written to CSV are unadjusted. Later commands apply a forward adjustment when they load Qlib bars.

```bash
etf-daily etl
etf-daily etl -- --full
etf-daily etl -- --as-of 2026-10-26 --skip-dump
```

- `etf-daily etl` skips funds whose local CSV already covers the latest trading day. The default `--as-of` is the earlier of today and the latest Sina bar of `sh510300`, so a run before the close or on a weekend does not re-download the whole universe. It uses `dump_update` when `calendars/day.txt` exists, otherwise `dump_all`.
- `etf-daily etl -- --full` re-fetches every fund and always runs `dump_all`.
- `--skip-dump` writes CSVs and the fund list only.

### `etf-daily pool`

Builds the candidate pool. Writes `cluster_mapping.csv` and `cluster_mapping_selected_YYYYMMDD.csv` under `paths.temp_dir`, and does not overwrite the hand-maintained `cluster_mapping_selected.csv`. `cluster_mapping_selected.txt` is filtered from that hand file. If the hand file is missing, the dated CSV is copied in as a seed. `--auto-selected-suffix -` writes the hand file directly. See [docs/pool.md](docs/pool.md).

### `etf-daily cluster-review`

Audits `cluster_mapping_selected.csv` against the full `cluster_mapping.csv` from the same select run. `--future-end` defaults to today.

### `etf-daily regime --skip-html`

Updates the regime-transition signal shard for the month of `--as-of` (today when omitted) and rebuilds reversal labels. `--skip-html` skips the regime HTML. The shard lives under `runtime/decision_packs/20260720`. `listing` reads it. `--skip-rebuild` skips the reversal rebuild and is only for a signal-only refresh; do not combine it with HTML that reads reversal columns.

### `etf-daily listing --as-of 2026-10-26`

Draws one HTML per name from its listing date through that day. Frozen methods come from `$PLOTLY_ROOT/_train_cache`. A missing name is trained and added. HTML goes to `$PLOTLY_ROOT/20261026_from_listing`. Incremental mode appends the single new session after the newest older `*_from_listing` directory. A gap of more than one session redraws that name in full. Figure 12 is added unless `FIG12=0`.

How to read figures 7–11: [docs/fair-path.md](docs/fair-path.md). One full page, SH512530, is in the [example](#example).

### `etf-daily hrp`

Builds the HRP dendrogram for the cluster pool. Lookback is 252 days. The page is `$HRP_OUTPUT_DIR/{YYYYMMDD}/hrp_dendrogram_{YYYYMMDD}.html`.

### `etf-daily hrp --dist-t 0.8`

Same dendrogram with a coarser distance cut. The page is `$HRP_OUTPUT_DIR/{YYYYMMDD}/hrp_dendrogram_{YYYYMMDD}_d080.html`, so it does not replace the default page.

### `etf-daily rules7 --listing-dir "$PLOTLY_ROOT/YYYYMMDD_from_listing"`

Applies the buy/sell rules in [docs/rules7.md](docs/rules7.md) to every equity HTML in that directory and writes `rules7_checklist_{YYYYMMDD}.csv` and `.md` back into it. Bond names are skipped. The 7 documented codes use their own rules. Every other code is typed from its own history.

The output describes day T only. Rows are annotated from the HRP coarse clusters for that day: one recommended buy per cluster. Research only. It does not change production `hold_up`.

### `etf-daily forward` and `etf-daily forward-page`

`forward` replays the frozen rules7 spec on the listing HTML and writes `$PLOTLY_ROOT/rules7_forward/` (a trade ledger with the next-session fill, a one-day strip, and a pass/fail report). `forward-page` writes a separate HTML per name to `$PLOTLY_ROOT/{YYYYMMDD}_forward/`. The default set is the 7 documented ETFs. `--all` or `--codes SH512530,SH518880` selects others. Neither command rewrites `*_from_listing`. Failure tests and the freeze date are in [docs/rules7.md](docs/rules7.md).

## Optional commands

### `etf-daily adaptive --as-of YYYY-MM-DD`

Not part of the daily order. Draws the adaptive-stage HTML for the cluster-selected names into `$PLOTLY_ROOT/{YYYYMMDD}all_adaptive`. `listing` does not read that directory.

### `etf-daily triggers --listing-dir "$PLOTLY_ROOT/YYYYMMDD_from_listing"`

Writes next-session trigger prices into that directory. When `--as-of` and `--next-day` are omitted, the date in the directory name is T and T+1 is the next weekday. Pass `--next-day` when the next session is not the next weekday.

### `etf-daily b1235` and `etf-daily b1235-backtest`

Scores four auxiliary buy conditions on that day's from-listing HTML, or replays them on every historical bar. Notes: [docs/b1235.md](docs/b1235.md). Bond ETFs are skipped. The flags do not change production `hold_up`.

### `etf-daily morning --as-of YYYY-MM-DD --next-day YYYY-MM-DD`

Writes `morning.html` and `morning_receipt.json` into `$PLOTLY_ROOT/{YYYYMMDD}_from_listing`. `STOP` means a landed file is missing or the last bar is not `--as-of`. `WARN` still shows the list.

## Intraday

Run these during the session, while Qlib still has no bar for today. `--as-of` defaults to today and must be that machine date, because the snapshot rejects any other day. The clock names the pack directory.

```bash
etf-daily regime --skip-html --intraday
etf-daily listing --intraday
etf-daily hrp --dist-t 0.8
etf-daily rules7 --listing-dir "$PLOTLY_ROOT/YYYYMMDD_from_listing"
```

`listing` uses the newest directory under `runtime/decision_packs/intraday/{YYYYMMDD}/` that contains both `signals_oos.csv` and `live_snapshot.csv`. The formal shard under `runtime/decision_packs/20260720` stays as it was.

## Layout

```
src/etf_daily/cli.py          command dispatch
src/etf_daily/etl/            Sina fund refresh
src/etf_daily/pool/builder/   candidate pool
src/etf_daily/regime/         signal shard
src/etf_daily/plots/          listing HTML, plus the separate rules7 forward page
src/etf_daily/hrp/            dendrogram
src/etf_daily/data/           Qlib load and forward adjustment
scripts/                      shells used by regime, adaptive, and listing
configs/paths.example.json    data paths
```

## Tests

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q -m "not qlib"
bash tests/test_daily_env.sh
```

`pytest` without the marker also runs the tests that read a local Qlib store. Those are skipped when Qlib is not installed.

## License

MIT. See [LICENSE](LICENSE).
