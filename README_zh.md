# etf-daily

本地 ETF 日更命令：刷新基金数据、生成候选池、更新 regime 信号、从上市日画到当天的 HTML、HRP 树状图，以及 rules7 清单。

这些页面是研究输出，不会下单。

Qlib 基金数据需要单独准备，`pip` 不会下载。先按本机已有方式装好 Qlib，再安装本仓库。

## 产出示例

`listing` 写出主要的一页：每只基金一个 HTML，从上市日画到 as-of 当天。仓库里放了一页，没有本地 Qlib 数据也能看版式。

[沪深300红利ETF建信 SH512530，2019-09-23 至 2026-12-11](examples/listing/regime_transition_SH512530_沪深300红利ETF建信_20190923_20261211_adaptive.html)

克隆或下载后用浏览器打开。GitHub 的文件页只显示源码。这一份是 2026-12-11 12:35:43 的盘中快照。页头标明还不是收盘正式稿，趋势、ED 和买卖标记都含当天这根 bar。

标的是沪深300红利ETF建信（SH512530），1750 根日 K。页头的趋势状态是 MA20缠绕，距 MA20 −0.3%，MA20 = 1.7469，并写明状态≠预测。图上的规则是 `adx_di` 自适应分段，只做多：进入上涨态买入，离开上涨态卖出。下跌态和横盘态空仓。一段趋势要连续够 10 根，才从确认日起上色。

这只基金的自训练选择是买入持有。只用它自己在训练截止日 2026-04-01 之前的样本，hold_up 为 −12.2%，买入持有为 +65.2%，现金为 0。这个选择写在图上。生产用的 hold_up 买卖标记仍留在图里。按页头的已平仓口径，未平仓按最后一根 bar 盯市，hold_up 为 −13.8%，买入持有为 +76.9%，22 笔，胜率 41%。价格不含分红，未扣手续费。页头把两者的差记成 edge −90.7 个百分点。

页顶可以改 `start-date` 和 `end-date`。改完以后每一行的 Y 轴按这个窗口重算。下面图1 的截图窗口是 2025-06-01 至 2026-12-11。其余截图是上市以来的全区间。

### 图12 六状态背景

![图12 六状态背景色，沪深300红利ETF建信，2019-09-23 至 2026-12-11](docs/images/example-sh512530/fig12-six-states.png)

图12 是干净的 K 线。背景是六种趋势状态：①过热、②急跌刀锋、③趋势下行、④底部修复、⑤趋势上行、⑥震荡。这一页的标题写当前状态为②急跌刀锋。背景是趋势划分。

### 图1 价格（2025-06-01 至 2026-12-11）

![图1 价格与成交量，窗口 2025-06-01 至 2026-12-11](docs/images/example-sh512530/price-202506-202612.png)

图1 是价格：K 线、MA5 / MA10 / MA20，背景是上涨、下跌、横盘，下面是图2 成交量。快照最后一根 bar 的收盘价是 1.742。

图上的标记：

- 三角是当天就能看到的分位切换。默认标上行或下行。偏买、偏卖要 lockbox 门控通过才标。
- 空心菱形是反转确认，标在确认日。浅色是 T+3，深色是 T+10。页头写明它们用到未来的 `post_ret`，并注明「非买卖单」。
- 标着 B 的绿菱形、标着 S 的红菱形是 hold_up 的上涨买和上涨卖。全区间最后一笔上涨买在 2026-09-09，最后一笔上涨卖在 2026-11-13。
- ED 和 RU 在诊断层。页头写明它们不改买卖。

### 图3–图5 波动率与公平年化

![图3 至图5，年化波动、公平年化与差额](docs/images/example-sh512530/vol-fair-return.png)

图3 左轴是年化 rv5、rv20，右轴是 vol5 在 120 日里的分位。最后一根 bar 上，rv5 约 6.6%，rv20 约 12.0%，vol5 分位约 6.7%。图4 是公平年化需求收益 erp × σ / σ_anchor，对照沪深300ETF 的 4.3% 日历年化锚。柱是 20 日实现收益减去这条公平年化。最后一根的公平年化约 2.5%。图5 换成 rv5，柱是 5 日差额。

### 图6 净值

![图6 买入持有、hold_up 与现金净值，起点为 1](docs/images/example-sh512530/nav.png)

图6 从 1 起算。红线是买入持有，蓝线是 hold_up，虚线是现金。最后一根上大约是 1.77、0.86 和 1.00。训练截止 2026-04-01 旁边的字，就是这只基金选买入持有的原因。

### 图7–图11 公平路径

![图7 至图11，五个窗口的 K 线与公平路径](docs/images/example-sh512530/fair-path-fig7-11.png)

图7 到图11 是同一串 K 线对五个窗口的对数线性趋势：2 年、1 年、6 个月、3 个月、1 个月。中线是截至当日收盘拟合的趋势。图4 的公平年化是另一条序列，锚在沪深300ETF 的 4.3%。上下轨是对数残差绝对值的因果 expanding P95。图7 到图10 另外画了当日的 EWMA 残差轨。最后一根上，路径年化斜率 g 依次是 7.5%、8.0%、35.9%、36.1%、−8.1%。2 年 P95 轨是 ±10.1%，2 年 EWMA 轨是 ±6.7%。轨道的读法见 [docs/fair-path.md](docs/fair-path.md)。

这一页是研究输出，不会下单。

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

各命令的参数，以及可选的 `adaptive`、`triggers`、`b1235`、`morning` 见 [README.md](README.md)。图 7–图 11 的读法见 [docs/fair-path.md](docs/fair-path.md)。rules7 的规则见 [docs/rules7.md](docs/rules7.md)。SH512530 的整页见[产出示例](#产出示例)。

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
