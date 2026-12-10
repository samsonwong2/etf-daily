# etf-daily

本地 ETF 日更命令：刷新基金数据、生成候选池、更新 regime 信号、从上市日画到当天的 HTML、HRP 树状图，以及 rules7 清单。

这些页面是研究输出，不会下单。

Qlib 基金数据需要单独准备，`pip` 不会下载。先按本机已有方式装好 Qlib，再安装本仓库。

## 安装

```bash
pip install -e ".[dev]"
cp config.env.example config.env
cp configs/paths.example.json configs/paths.json
```

`config.env` 填写 `PY`、`PLOTLY_ROOT`、`HRP_OUTPUT_DIR`、`TEMP_DIR`。`configs/paths.json` 填写数据路径，其中 `paths.qlib_scripts_dir` 给 `etl` 用。没有 `paths.json` 时仍会读旧文件名 `configs/production_regime_switch_ewma_shrink.json`。

regime 分片不要放进 git，用符号链接：

```bash
scripts/link_decision_packs.sh /path/to/decision_packs
```

## 每日顺序

```bash
etf-daily etl
etf-daily pool
etf-daily cluster-review
etf-daily regime --skip-html
etf-daily listing --as-of 2026-12-1
etf-daily hrp --as-of 2026-12-01
etf-daily hrp --dist-t 0.8 --as-of 2026-12-01
etf-daily rules7 --listing-dir "$PLOTLY_ROOT/2026120_from_listing"
etf-daily forward --listing-dir "$PLOTLY_ROOT/20261109_from_listing"
etf-daily forward-page --listing-dir "$PLOTLY_ROOT/20261109_from_listing"
```

`regime --skip-html` 更新信号分片并重算反转标签，不画 regime 自己的 HTML。`listing` 读这份反转标签。`--skip-rebuild` 会让反转层停在旧文件，不要和画页面一起用。

`listing` 默认增量，只补上一份目录之后的一根新 K 线。缺了不止一个交易日时，该代码整页重画。页面文字、悬停、图例或状态标签的版本变了，该代码也会整页重画一次，之后的晚上再回到增量。趋势要连续够根数，才从确认日起上色。图 12 默认打开，`FIG12=0` 可关。

`rules7` 同时写当日目录里的 `rules7_trade_report_{YYYYMMDD}.md`。上海时间 15:00 前、并且 as-of 就是今天时，文件名带启动时刻，例如 `rules7_trade_report_20261105_1030.md`。日报不推断持仓。每个 P95 买点单独计一笔，持有期内再出的买点也算，统计用上市以来的全部已平仓。今天的买点在「今日 P95 买点」。最近 20 个交易日的信号另成一表，标出待成交、持有中、明日到期、明日止损或已止损，只有实际买过的才适用。还有「P90 观察档」和「明日情景」：情景里的买入覆盖全部适用 ETF。当天全池 P95 买点占比不到 5% 时，这些买点降到「单独出现」，不占簇位；5% 到 8% 标「一般」，不低于 8% 标「集中」。`--breadth-filter off` 关掉过滤。信号账本默认写在当日目录上一级的 `rules7_signal_ledger.csv`，`--no-ledger` 不写。

`forward` 用冻结的 rules7 重放当日目录，把每笔的 T+1 成交价写到 `$PLOTLY_ROOT/rules7_forward/`。`forward-page` 另写 `$PLOTLY_ROOT/{YYYYMMDD}_forward/`，默认 7 只，不改 `*_from_listing` 里的原图。失败标准见 [docs/rules7.md](docs/rules7.md)。

各命令的参数，以及可选的 `adaptive`、`triggers`、`b1235`、`morning` 见 [README.md](README.md)。图 7–图 11 的读法见 [docs/fair-path.md](docs/fair-path.md)。rules7 的规则见 [docs/rules7.md](docs/rules7.md)。

## 日中

交易时段跑。这时 Qlib 还没有今天这根 K 线。`--as-of` 默认今天，而且必须是本机当天，快照会拒绝其他日期。目录名用启动时刻，不用手写时间戳。

```bash
etf-daily regime --skip-html --intraday
etf-daily listing --intraday
etf-daily hrp --dist-t 0.8
etf-daily rules7 --listing-dir "$PLOTLY_ROOT/2026121_from_listing"
```

按这个顺序。`listing` 和收盘一样读 `$PLOTLY_ROOT/_train_cache`，不用先跑 `adaptive --intraday`。

`regime --skip-html --intraday` 抓一份冻结的 AkShare 快照，把当天信号和反转标签写到 `runtime/decision_packs/intraday/{YYYYMMDD}/{HHMMSS}/`。`HHMMSS` 是命令启动时刻。正式分片 `runtime/decision_packs/20260720` 不动。不要加 `--skip-rebuild`，反转标签算在这份包里。`--skip-html` 只跳过 regime 的 HTML。

`listing --intraday` 用当天最新一份同时有 `signals_oos.csv` 和 `live_snapshot.csv` 的盘中包，把这根实时 bar 叠到上市日图上。HTML 在 `$PLOTLY_ROOT/{YYYYMMDD}_from_listing`。没有盘中包时会退出，并提示先跑上面的 `regime`。

`adaptive --intraday` 可选，出图到 `$PLOTLY_ROOT/{YYYYMMDD}all_adaptive`。它复用日期早于今天的最新一份 `all_adaptive` 配置，默认不重训，并另抓一份快照。`listing` 不读这个目录。

## 测试

```bash
ruff check src tests
pytest -q -m "not qlib"
bash tests/test_daily_env.sh
```

没有 Qlib 时，依赖本地数据的测试会跳过。
