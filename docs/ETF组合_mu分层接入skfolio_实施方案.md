# ETF 组合 μ 分层接入 skfolio：实施方案

| 项 | 内容 |
| --- | --- |
| 日期 | 2026-11-24 |
| 状态 | 草案，等你确认。本文只规定改什么、怎么验，没有改任何代码 |
| 方法来源 | `/home/huangtuo/ashare-daily/docs/沪深300_mu分层接入skfolio_实施方案.md`。那份是沪深300行业内复制。本文把同一套 μ 分层用到 ETF 组合上，标的是簇代表，不是成分股 |
| 动到的文件 | 新增 `src/etf_daily/lib/portfolio_mu.py`、`tests/test_portfolio_mu.py`。改 `src/etf_daily/lib/portfolio_backtest.py`、`src/etf_daily/scripts/portfolio_backtest.py`。默认研究网格不加入新优化器 |
| 运行环境 | `/home/huangtuo/python/envs/py312`（skfolio 1.12.8，cvxpy 1.7.3，带 SCIP）。默认 `python3` 是 skfolio 0.15.2，有 `EquilibriumMu`，求解器只有 CLARABEL 和 SCIPY，没有 SCIP，带持仓数上限的测试跑不了 |
| 证据口径 | 下文数字来自合成夹具上的实测，脚本没有入库。没有跑真实 ETF 池，也没有联网检索。夹具的抽样顺序写在 §7，测试按这个顺序重放 |
| 工作量 | 人约 1 天，CC 约 1 到 2 小时，另加 4 次回放。18 只夹具上一次求解在 15 秒时限内结束（H 6.0 秒，G 9.8 秒）。真实代表股数量没有在这份草案里数过，回放耗时以第一次 R0 的 `time` 为准 |

## 0. 摘要

**做什么。** 在现有的点时 ETF 回测旁边加一条优化器：μ = 均衡先验 π + 过门槛才打开的小倾斜 α。门槛没有数据、默认关闭，α 恒为 0。这时这条优化器就是「用大约 7 只簇代表，去跟踪这些代表的等权篮子」，成本按持有期摊销。现有的收益/CDaR、最小 CDaR、HRP 一行不动，继续做对照。

ETF 组合和沪深300行业内复制不是同一个问题，有四件事先写死：

1. 先验权重是**决策日的簇代表等权**，不是沪深300 ETF，也不是全池每只 ETF 等权。代表由现有的 `select_representatives` 产生（Ward，`dist_t=0.8`，默认 medoid，债券已剔除）。全池等权和沪深300 ETF 仍然只作为回测里的两条对照净值。
2. 持有哪些名字由一次带 `cardinality` 的求解给出。现有 `allocate` 的两段式（先优化、再按权重取前 7 只、再优化）不用于这条新优化器。
3. 5% 的下限不能写成 `min_weights=0.05`。skfolio 在持仓数上限打开时要求允许权重为 0，否则直接报错。下限用 `threshold_long`。
4. α=0 时不要求和新复制器选出同名。15 秒时限内两者都解完，跟踪误差比 1.009，最大权重差 0.135，名字差一只。验收看跟踪误差。

**要你拍板的三件事（默认值已给，不回复就按默认做）：**

| 问题 | 默认 | 备选 |
| --- | --- | --- |
| 先验组合 w_b | 决策日簇代表等权 | 全池合格非债等权（现有回测里的那条对照） |
| 风险厌恶 δ | 每个决策日 δ = 0.043 / σ_b²，σ_b 是该训练窗上等权篮子的年化波动。灵敏度另跑固定 1.9 | 全部决策日固定 1.9 |
| 成本摊销天数 | 63 个交易日，等于现有 hybrid 的 `quarter_every`。灵敏度 21 | 20（沪深300那份用的数） |

0.043 是沪深300那份用的股权风险溢价锚，不是这只 ETF 篮子测出来的溢价。α=0 且优化器成本为 0 时，δ 会从目标函数里约掉，跟踪误差验收不依赖它。成本和 α 打开之后它才决定组合有多黏。

## 1. 范围

**做：**

- 新优化器 `equilibrium`：μ = π + α，`MeanRisk` 最大化效用，λ = δ/2，风险用方差。
- 新优化器 `equilibrium_replicate`：同一套持仓数上限和权重盒，用 `BenchmarkTracker` 做 α=0 的对照。它不进默认研究网格。
- 成本按持有期摊销。不设 `max_turnover`。
- 门槛函数照做，默认 α 尺度为 0。回放不读任何评分文件。
- 覆盖报告和回退计数。
- 新测试。现有 `tests/test_portfolio_backtest.py` 继续通过。
- 4 次回放：一次对账复制器，一次主配置，两次灵敏度。

**不做：**

- 改收益/CDaR、最小 CDaR、HRP 的目标函数、两段式选股和默认研究网格。
- 把沪深300 ETF 或基金规模当成先验权重。
- 把 rules7、图7 到图10、公平路径折价接进 μ。那些页面是买卖研究，规则在冻结日之前看过成交才写成，不作为期望收益。
- 做截面 IC 研究、写 `scores.csv`、打开门槛。
- 加债券袖子或现金。管理费维持 0：收盘价已经扣过管理费和托管费。
- 改候选池的聚类阈值。`pool` 的 `DIST_T=0.40` 和回测的 `dist_t=0.8` 保持各自的现值。
- 设 `max_tracking_error`。夹具上 7 只对 18 只等权篮子的日跟踪误差大约 0.0025；真实代表股更多时这条上限会不会把问题卡死，没有测过。先报告跟踪误差，不把它写成约束。

## 2. 已核对的事实

代码事实，来自 `src/etf_daily/lib/portfolio_backtest.py` 和 `src/etf_daily/scripts/portfolio_backtest.py`：

| 编号 | 事实 |
| --- | --- |
| C1 | 决策日只用截至当日的 252 个交易日。先剔除名称里带「债」的基金，再按 Ward 每个非债簇留一只代表，然后 `allocate` |
| C2 | `allocate` 是两段式：第一段在全部代表上求解并用它排名，留下 `n_holdings`（默认 7）只，第二段在 0.05 到 0.25 的盒里再解一次。第一段不传上期持仓 |
| C3 | 现有均值优化器是 `MAXIMIZE_RATIO` + CDaR + `ShrunkMu`。求解失败时退回等权，只打一行 stderr |
| C4 | 账本成本是 `cost_bps * sum(\|Δw\|)`，单边，在当日收益之后扣。`consider_cost` 默认关。打开时，优化器里的日成本 = `(cost_bps/1e4) / 持有期`。hybrid 和季度的持有期是 `quarter_every=63`，月度和偏离是 21 |
| C5 | hybrid 每 63 个交易日重新求解；中间只按偏离把仓位调回上一份目标，不重新聚类、不重新求解 |
| C6 | 对照净值有两条：买入持有 `SH510300`，以及全部合格非债 ETF 等权。后者不经过聚类 |
| C7 | 仓库里没有 ETF 的 `scores.csv` 或 `verdict.csv` |

夹具事实。除特别声明外，夹具 A 的构造见 §7，求解器时限 15 秒，能在时限内结束的才当作解完。

| 编号 | 事实 | 实测 | 对方案的影响 |
| --- | --- | --- | --- |
| F1 | 效用是 μᵀw − λ·方差，没有 1/2。π = δ Σ w_b 要配 λ = δ/2 | 5 资产、不等权 0.40/0.25/0.15/0.12/0.08：λ=δ/2 的最大权重差 3.1e-4；λ=δ 的最大权重差 0.482（0.882/0.110/0/0.008/0） | λ=δ/2 写死 |
| F2 | 等权先验不会把 λ 设错这件事藏起来 | 夹具 A、无持仓数上限、`max_weights=0.25`、CLARABEL：λ=δ/2 时 18 只全是 1/18，跟踪误差 0。λ=δ 时最大权重 0.135，跟踪误差 0.00138 | 回归测试两条都要有：还原等权，以及 λ 设成 δ 时还原失败 |
| F3 | `BenchmarkTracker` 不吃成本 | 它是 `MINIMIZE_RISK`，方差项里没有交易成本；成本只从期望收益里扣。凸问题（12 只、无持仓数上限、上期持仓在另 3 只上）：成本 0 和 5% 的权重差是 0 | 复制器不改。用凸问题做特征化测试 |
| F4 | 一次性成本放进日度效用会把组合冻住 | 上期持仓取 α=0 的解，倾斜尺度 0.2，成本 5 bps。求解都在 0.2 秒内结束。摊销 1 天：换手 0。摊销 63 天：换手 1.59。α=0、摊销 63 天：换手 0.005 | `transaction_costs = cost / 摊销天数` |
| F5 | `max_turnover` 是逐资产的权重变动上限 | skfolio 文档原文。`previous=None`、上限 0.5、持仓数上限 7：解出 3 只，最大权重 0.50 | 新优化器不传这个参数 |
| F6 | 解完以后，效用和复制器仍然可以不同名 | 夹具 A、持仓数上限 7、`max_weights=0.25`、时限 15 秒：H 6.0 秒结束，日跟踪误差 0.002453；G 9.8 秒结束，0.002432；比值 1.009；最大权重差 0.135；名字差 1 只。3 秒时限的解是另一组名字，不采用 | 验收用跟踪误差比值 ≤ 1.02。不同名、权重差 0.10 以上都算正常 |
| F7 | 持仓数上限和严格正的 `min_weights` 不能一起用 | `min_weights=0.05` 加 `cardinality=7` 抛 `ValueError`。`threshold_long=0.05` 在 3 秒时限上返回可行解：7 只，最小持仓 0.113，跟踪误差 0.002484。测试只要求可行（每只 ≥ 0.05、只数 ≤ 7、不回退），不冻结这两个小数 | 5% 下限用 `threshold_long` |
| F8 | 现有的收益/CDaR 对 μ 的尺度不敏感，而且会整段失败 | μ 乘 0.2，权重 L1 变化 1e-9。两套独立噪声 μ 的权重 L1 距离 0.87。夹具 A 上 `ShrunkMu` + CDaR 最大化比率直接报错：收缩后的期望收益全部不超过无风险利率 0。`allocate` 会接住异常并退回等权 | 新优化器用效用，不替换这条旧优化器。旧优化器的回退行为用现有测试保住 |
| F9 | 代表股一多，15 秒不够把混合整数问题证完 | 另造的 30 只、40 只夹具，时限 10 秒都用满了 10 秒，各自返回 7 只，日跟踪误差 0.00286 和 0.00297。这是时限内的可行解，不是证完的最优 | `SOLVER_SECONDS=15`。回放要报告有多少次求解顶到时限。不因为账本去加时限 |

补充：夹具 A 上 `EmpiricalCovariance` 打过「协方差不是正定、已裁剪」的警告。F2 的等权还原仍然成立。本计划不更换协方差估计器。

## 3. 和沪深300方案的差异

| 沪深300那份 | 本方案 | 原因 |
| --- | --- | --- |
| 每个行业一个子问题，先验是行业内指数权重 | 一个问题，先验是簇代表等权 | ETF 账本没有行业内指数权重。C6 的全池等权会把近复制的基金重复计进去，聚类就是为了去掉这件事 |
| 对照是已经进账本的变体 G | 对照是新加的 `equilibrium_replicate`。收益/CDaR 和 HRP 留在原处 | 现有账本不是最小跟踪误差 |
| `min_weights=0`，行业持仓上限 1 或 2 | `min_weights=0`，`threshold_long=0.05`，`max_weights=0.25`，`cardinality=7` | F7。盒和只数沿用 `BacktestSpec` 的默认值 |
| 保留 `max_tracking_error=0.01` | 不设 | §1。先看见真实跟踪误差，再决定要不要上限 |
| 摊销 20 天，信号期限 5 天 | 摊销 63 天，信号期限也是 63 天，两个常数分开写 | C4、C5。5 日是那份反转研究的持有期，这个组合按季度重新求解 |
| δ 固定 1.9 | 主配置用 0.043/σ_b²，灵敏度固定 1.9 | 15% 是那份文档里的指数波动假设。ETF 等权篮子的波动随代表集合变 |
| 已有 `verdict.csv`，没过门槛则 α=0 | 没有评分文件。函数留着，回放的 α 尺度固定为 0 | C7 |
| 求解时限 3 秒 | 15 秒 | F6、F9。18 只选 7 只，复制器 9.8 秒才结束 |

## 4. 设计

### 4.1 标的和 μ

决策日的宇宙就是 `select_representatives` 的输出，和现有回测同一套簇、同一个 medoid 规则。新优化器不再对这个宇宙做两段式排名。

| 项 | 定义 | 说明 |
| --- | --- | --- |
| w_b | 宇宙里每只 1/N，和为 1 | `EquilibriumMu` 按给定权重原样使用，不替你归一化。代码在送进去之前归一化 |
| Σ | `EmpiricalCovariance` | 先验和效用的风险项用同一种估计器 |
| π | δ Σ w_b | |
| λ | δ/2 | F1 |
| δ | 0.043 / σ_b² | σ_b 是该窗上等权篮子日收益的样本标准差乘 √252。测试和灵敏度可以传入固定值，跳过这个公式 |
| α_i | κ · IC · σ_i · z_i / √h | 默认整段为 0 |
| σ_i | r_i 减等权篮子之后的样本标准差 | 特质波动的代用品。缺收益的列在进宇宙之前已经被 `training_returns` 丢掉 |
| z_i | 宇宙内评分的 z 分数，ddof=1 | 只用有评分的名字计算。缺评分记 0。有评分的名字不足 2 个时，z 全为 0 |
| h | 63 | `SIGNAL_HORIZON_DAYS`。和摊销天数数值相同，常数分开，以后改信号期限不动摊销 |
| κ | max(0, 1 − 1/t²) | t=2.5 时 0.84。启发式，不调参 |
| IC、t | 门槛函数的参数 | 本计划的回放不提供它们 |

α 要除以 √h：IC 衡量的是评分对 h 日收益的相关，h 日收益的期望是 IC·σ_日·√h·z，折成每天是 IC·σ_日·z/√h。门槛关着的时候这条公式不参与回放，常数先冻住，避免以后对着结果选期限。

α=0 时，效用 πᵀw − λ wᵀΣw 等于 −λ (w−w_b)ᵀΣ(w−w_b) 加常数。最大化效用就是最小化对等权篮子的跟踪方差。这是它和 `BenchmarkTracker` 可以对照的代数来源。两者的程序并不相同：一个是方差效用，一个是超额收益的标准差，再加一个混合整数求解器，所以同名不是验收条件（F6）。

### 4.2 优化设置

`equilibrium` 用 `MeanRisk`（`MAXIMIZE_UTILITY`，`RiskMeasure.VARIANCE`）。不能用 `BenchmarkTracker` 装 α：它是 `MINIMIZE_RISK`，没有收益项。`equilibrium_replicate` 才用 `BenchmarkTracker`，风险测度用它的默认标准差。

| 参数 | 新优化器 |
| --- | --- |
| `risk_aversion` | δ/2。复制器不使用 |
| `prior_estimator` | `EmpiricalPrior(mu_estimator=EquilibriumAlphaMu(...), covariance_estimator=EmpiricalCovariance())` |
| `cardinality` | 宇宙人数大于 `n_holdings` 时设为 `n_holdings`，否则不设 |
| `min_weights` | 0 |
| `threshold_long` | 有持仓数上限时为 `min_weight`（默认 0.05）；没有持仓数上限时不设，改用 `min_weights` 的可行盒 |
| `max_weights` | `max_weight`（默认 0.25） |
| 求解器 | 有持仓数上限时 SCIP，否则 CLARABEL |
| `solver_params` | SCIP 时 `limits/time = 15` |
| `previous_weights` | 上期持仓。第一天没有上期持仓，不传成本 |
| `transaction_costs` | `cost_bps/1e4 / 摊销天数`。复制器不传 |
| `max_turnover` | 不传 |
| 失败 | 退回 §4.4，并计数 |

权重盒如果和只数冲突（例如只数乘下限大于 1），沿用现有 `_feasible_bounds` 把上下限收进可行域，再写进 `threshold_long` 和 `max_weights`。

摊销天数：命令行没写时用现有 `_cost_horizon`。hybrid 和季度因此是 63，月度和偏离是 21。回放主配置是 hybrid，所以是 63。

求解成功后直接用求解器的权重，不再调用 `project_box`。持有指权重大于 1e-4。

### 4.3 开关

- `alpha_scale_from_gate(mean_ic, t_stat, positive_year_fraction, stress_nonnegative) -> float`。不过门槛返回 0。过了返回 `mean_ic * max(0, 1 - 1/t_stat**2)`。门槛条件和沪深300那份相同：IC>0、t>2、至少三分之二的年份为正、压力年不翻。压力年仍是 2015、2018、2022、2024。没上市的基金不能靠更短的窗口算作通过。本计划不跑这个检验。
- `allocate_equilibrium` 的 `alpha_scale` 默认 0。忘了传就是不倾斜。
- 命令行 `--alpha-scale` 默认 0。四次回放都不传它。
- 评分是可选的 `Series`。回放不读文件。

### 4.4 覆盖、回退、跟踪误差

- `alpha_coverage(scores, member_weight) -> (缺评分的只数, 缺评分的权重占比)`。w_b 是等权，权重占比等于只数占比。每个求解日记录，结束时打印平均和最大。α 关着的时候也打印；没有评分就按全部缺失计。
- `stats` 字典记录 `solved` 和 `fallback`。结束时打印回退比例。
- 跟踪误差是训练窗上的 RMSE：组合日收益减等权篮子日收益，开方前不减均值。求解成功时写进 `TargetDecision`，再写进再平衡事件。H 和 G 用同一个定义比较，尽管两者的目标函数不一样。
- 回退组合：对篮子残差波动最小的 `n_holdings` 只，等权，再 `project_box` 到权重盒。求解器没返回权重、或抛异常，都走这里。

### 4.5 接口

| 对象 | 变化 | 说明 |
| --- | --- | --- |
| `EquilibriumAlphaMu(BaseMu)` | 新增 | `weights`、`risk_aversion`、`alpha`、`covariance_estimator`。`mu_` 等于 `EquilibriumMu` 的 `mu_` 加 `alpha`。`alpha` 为空时与 `EquilibriumMu` 逐位相同 |
| `allocate_equilibrium` | 新增 | 见 §4.2。`alpha_scale=0.0`，`delta=None` 时用公式，`cost_amortization_days=None` 时用 `_cost_horizon`，`scores=None`，`stats=None` |
| `OPT_EQUILIBRIUM`、`OPT_EQUILIBRIUM_REPLICATE` | 加进 `OPTIMIZERS` | 不加入 `default_study_specs`。`--optimizer all` 且其他维度不是 all 时会跑到它们；默认的全网格走 `default_study_specs`，不会 |
| `BacktestSpec` | 三个有默认值的字段：`mu_delta=None`、`cost_amortization_days=63`、`alpha_scale=0.0` | 现有调用不用改。这三个字段进入 `_decision_cache_key`，避免灵敏度跑命中上一次的缓存 |
| `TargetDecision`、`RebalanceEvent` | 各加一个带默认值的 `tracking_error` | 旧调用放在末尾的默认值上，现有测试不用改 |
| `allocate` | `optimizer` 为上述两个新名字时改走新函数 | 其他名字仍走两段式 |

复制器忽略 `alpha_scale`、`mu_delta` 和优化器成本。账本上的单边成本仍按 `cost_bps` 扣，两边一样。

## 5. 预注册：常量与判据（冻结表）

提交本文档即冻结。冻结之后任何改动都在文末「变更记录」加一行并写明原因。回放结果不能用来回头改这张表。

| 项 | 值 | 来源或理由 |
| --- | --- | --- |
| 溢价锚 | 0.043 | 与沪深300方案同一锚。不是 ETF 篮子的估计 |
| δ | 0.043 / σ_b² | §0。灵敏度：固定 1.9 |
| λ | δ/2 | F1 |
| `SIGNAL_HORIZON_DAYS` | 63 | 与季度重求解同一持有期。本计划不估计 IC |
| κ | max(0, 1 − 1/t²) | 启发式，不调参 |
| 摊销天数 | 63 | hybrid 的 `quarter_every`。灵敏度：21 |
| `n_holdings`、权重盒 | 7、0.05、0.25 | 现有 `BacktestSpec` 默认值 |
| 选代表 | medoid，`dist_t=0.8` | 现有默认。夏普和回撤选代表不进入这四次回放 |
| `SOLVER_SECONDS` | 15 | F6、F9 |
| 再平衡 | hybrid | 现有默认研究里的主规则 |
| 账本成本 | R0 为 0；R1 到 R3 为 5 bps | 5 bps 是现有研究网格的主成本 |
| 管理费 | 0 | C 表之前已有的口径 |
| 样本 | `--asof 2026-11-10`，`--oos-years 2`，训练窗 252 | 与 `portfolio-backtest` 的默认样本外长度一致。2026-11-10 是 rules7 的冻结日，这里只借用这个截止日期，不用那套买卖规则 |
| 夹具还原（无持仓数上限） | λ=δ/2 时最大权重差 ≤ 1e-3；λ=δ 时最大权重差 ≥ 0.40 | F1 实测 3.1e-4 与 0.482；F2 实测 0 与 0.135 |
| 夹具等价（持仓数上限 7） | H 的跟踪误差 ≤ G 的 1.02 倍。不要求同名，不要求权重差上限 | F6 实测 1.009、权重差 0.135 |
| 实盘重放判据（R0，优化器成本 0，α=0） | 每个重新求解日，H 的样本内跟踪误差 ≤ 该日 G 的 1.02 倍；两边日期对齐；回退占比 ≤ 5%。净值、换手、顶到时限的次数只报告 | 夹具比值 1.009。没有现成账本可对 |
| 判据不达标时 | 不放宽。列出跟踪误差比值大于 1.02 的日期，以及该日两边的持仓名字。时限内的可行解不算自动豁免 | 防止事后调阈值 |
| 主配置与灵敏度 | R1：公式 δ、摊销 63、成本 5 bps、α=0。R2：δ 固定 1.9。R3：摊销 21。**只报告，不据净值挑参数** | 大约两年、一条 hybrid 规则，只够做健全性检查 |

## 6. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `src/etf_daily/lib/portfolio_mu.py` | 新增。常量、`EquilibriumAlphaMu`、`alpha_scale_from_gate`、`alpha_coverage`、`allocate_equilibrium`、回退组合 |
| `src/etf_daily/lib/portfolio_backtest.py` | 两个优化器名字、三个 spec 字段、缓存键、`tracking_error` 字段、`allocate` 的分支。`default_study_specs` 不增加行 |
| `src/etf_daily/scripts/portfolio_backtest.py` | `--mu-delta`、`--cost-amort-days`、`--alpha-scale`。`--optimizer equilibrium` 时在同一次进程里再跑 `equilibrium_replicate`，按日期打印跟踪误差比值、回退比例、覆盖、每个求解日的 δ、顶到时限的次数 |
| `tests/test_portfolio_mu.py` | §7 的测试 |

`run_backtest` 的扣费顺序不变：先实现当日收益，再扣单边成本。

## 7. 测试计划（先写测试）

夹具 A，调用顺序固定：

- `default_rng(7)`。`T=252`，`n=18`。
- 先抽 `f1 ~ N(0, 0.010, T)`、`f2 ~ N(0, 0.008, T)`、`f3 ~ N(0, 0.012, T)`。
- 对 `i = 0..17`：块号 0 到 7 为 0、8 到 13 为 1、14 到 17 为 2；beta 取 0.9、1.1、0.7；特异波动取 0.008、0.010、0.014。收益 = beta × 对应因子 + `N(0, 特异波动, T)` + 0.0004。
- 然后覆盖第 16 列：`0.15*f1 + N(0.0001, 0.009, T)`。再覆盖第 17 列：`0.25*f1 + 0.4*f2 + N(0.0002, 0.011, T)`。
- 列名 `E00` 到 `E17`。

5 资产夹具，给 λ 用：`default_rng(5)`，`T=250`。先抽公共因子 `N(0, 0.01, T)`，再抽噪声 `N(0, 1, (T, 5))`。beta 为 0.8、0.9、1.0、1.1、1.2，特异波动为 0.002、0.004、0.006、0.009、0.012。权重 0.40/0.25/0.15/0.12/0.08。

z 向量：`linspace(-1.5, 1.5, 18)`，再在这 18 个数上做 ddof=1 的 z 分数。评分测试用它，不用再抽随机数。

跟踪误差指组合日收益相对等权篮子日收益的 RMSE。「持有」指权重大于 1e-4。

需要 SCIP 的测试在求解器列表里没有 SCIP 时跳过。py312 上不允许跳过。不需要 SCIP 的是测试 1、2、3、9、10，以及测试 8 里只检查 `ValueError` 的那一半。

| # | 测试 | 断言 | 依据 |
| --- | --- | --- | --- |
| 1 | `test_equilibrium_alpha_mu_is_prior_plus_alpha` | `alpha` 为空时 `mu_` 与 `EquilibriumMu` 逐位相同；加上 α 之后两者之差等于 α | 构造 |
| 2 | `test_risk_aversion_is_half_of_delta` | 5 资产夹具，无持仓数上限，成本 0。λ=δ/2：最大权重差 ≤ 1e-3。λ=δ：最大权重差 ≥ 0.40 | F1 |
| 3 | `test_equal_prior_is_recovered_and_double_lambda_is_not` | 夹具 A，无持仓数上限，CLARABEL，`max_weights=0.25`，α=0，成本 0。λ=δ/2：最大权重差 ≤ 1e-3。λ=δ：最大权重差 ≥ 0.10 | F2 |
| 4 | `test_zero_alpha_tracks_the_replicator` | 夹具 A，α=0，成本 0，持仓数上限 7，`max_weights=0.25`，时限 15 秒。H 的跟踪误差 ≤ G × 1.02。两边权重和为 1，持有数 ≤ 7 | F6 |
| 5 | `test_closed_gate_zeroes_alpha` | 门槛函数对非正 IC、t≤2、正年份比例 < 2/3、压力年翻负都返回 0；对 (0.02, 2.5, 0.7, True) 返回 0.0168。夹具 A 上给很强的评分且 `alpha_scale=0`，权重与没有评分时逐位相同 | 构造 |
| 6 | `test_open_gate_tilts_toward_alpha` | 夹具 A，`alpha_scale=0.0168`，h=63，σ 用对篮子的残差波动，成本 0。组合的 z 暴露比 α=0 时至少高 0.5；持有数 ≤ 7；权重和为 1；跟踪误差 ≤ 0.01 | 8 秒时限下实测 z 暴露从 −0.003 到 0.969，跟踪误差从 0.00245 到 0.00382 |
| 7 | `test_one_off_cost_is_amortized` | 上期持仓取 α=0 的解，`alpha_scale=0.2`，成本 5 bps。摊销 1 天：换手 ≤ 1e-4。摊销 63 天：换手 ≥ 1.0 | F4（实测 0 与 1.59） |
| 8 | `test_threshold_long_is_the_floor` | `threshold_long=0.05`：回退次数为 0，持有数 ≤ 7，每只持有权重 ≥ 0.05。另测 `min_weights=0.05` 与 `cardinality=7` 一起构造时抛 `ValueError`，生产路径不这样调用 | F7 |
| 9 | `test_benchmark_tracker_ignores_transaction_costs` | 凸问题，成本 0 与 0.05 的权重逐位相同 | F3 |
| 10 | `test_alpha_coverage_counts_missing_names` | 4 只等权，评分只给前两只：返回 (2, 0.5) | 构造 |
| 11 | `test_fallback_box_sums_to_one` | 直接调用回退函数：权重和为 1，只数 ≤ 7，落在 0.05 到 0.25 | 构造 |
| 12 | `test_default_study_omits_equilibrium` | `default_study_specs` 的优化器名字里没有 `equilibrium` 和 `equilibrium_replicate` | 默认网格不变 |

测试 4、6、7、8 每次 SCIP 求解在 18 只上大约 6 到 10 秒。文件整体按一分钟量级估，不按现有回测测试的秒级估。

现有 `tests/test_portfolio_backtest.py` 全部继续通过。

## 8. 实施步骤

| 步 | 做什么 | 完成标准 |
| --- | --- | --- |
| 0 | 你提交本文档。实现从这个提交开始，便于回滚 | 文档进入 git |
| 1 | 跑现有组合测试。先写测试 9 和测试 12 | 现有测试通过；9 和 12 通过 |
| 2 | 写其余新测试 | 在 py312 上是红的：导入失败或断言失败。全绿说明测试没测到东西 |
| 3 | 实现。顺序：`EquilibriumAlphaMu`（测试 1）；等权与 λ（2、3）；持仓数上限那条（4、6、8）；门槛、覆盖、回退（5、10、11）；成本（7）；接到 `allocate` 和缓存键（12 仍通过） | py312 上新测试全部通过，且没有跳过；现有组合测试通过 |
| 4 | 接命令行 | 不带新优化器名字时，`default_study_specs` 的行数和优化器名字与改动前一致 |
| 5 | R0 | 满足 §5 的重放判据 |
| 6 | R1、R2、R3 | 三次都跑完。并排表没有通过线 |
| 7 | 把 R0 到 R3 的表记到变更记录下面，不改冻结表 | 数字来自当次输出目录 |

测试命令：

```bash
cd /home/huangtuo/etf-daily
/home/huangtuo/python/envs/py312/bin/python -m pytest \
  tests/test_portfolio_mu.py tests/test_portfolio_backtest.py -q -rs
```

py312 的输出里 `test_portfolio_mu.py` 不得出现 skipped。

回放命令。输出目录另起，不写进 `~/temp/decision_packs/`：

```bash
cd /home/huangtuo/etf-daily
PY=/home/huangtuo/python/envs/py312/bin/python

# R0：优化器成本和账本成本都是 0，α=0。同一次进程里含复制器
$PY -m etf_daily portfolio-backtest --asof 2026-11-10 \
  --selector medoid --rebalance hybrid --optimizer equilibrium \
  --cost-bps 0 \
  --out /home/huangtuo/temp/etf_mu/r0

# R1 主配置：公式 δ，摊销 63，账本 5 bps，α=0
$PY -m etf_daily portfolio-backtest --asof 2026-11-10 \
  --selector medoid --rebalance hybrid --optimizer equilibrium \
  --cost-bps 5 \
  --out /home/huangtuo/temp/etf_mu/r1

# R2：--mu-delta 1.9        --out /home/huangtuo/temp/etf_mu/r2
# R3：--cost-amort-days 21 --out /home/huangtuo/temp/etf_mu/r3
```

R0 用 `time` 记一次耗时。

## 9. 验收与回滚

**验收：**

1. py312 上 §8 的 pytest 全绿，`test_portfolio_mu.py` 没有跳过。现有组合测试全绿。
2. R0 满足 §5。同一次运行里，收益/CDaR、HRP、全池等权、沪深300 ETF 这几行只在它们本来就会跑的时候出现；默认全网格命令不因为这次改动多出 `equilibrium`。
3. R1 跑通，并排给出 H、复制器、以及当次命令里实际跑到的旧优化器：毛净值、净净值、年化波动、最大回撤、年化换手、换股成本、回退比例、覆盖、求解日 δ 的最小和最大、顶到时限的次数。**这张表没有通过线。** H 和复制器的净值差来自求解器落点和成本摊销，先看成设计的结果。
4. 四次回放的打印里 α 尺度都是 0。

**回滚：** 新优化器要显式点名才会跑。默认 `etf-daily portfolio-backtest --asof ...` 仍走 `default_study_specs`。要撤销，把 §6 的四个路径还原到步 0 的提交。

## 10. 风险与未决问题

| 风险或问题 | 影响 | 处理 |
| --- | --- | --- |
| 代表股远多于 18 只时，15 秒只给出可行解（F9） | H 和 G 的名字更不稳定，跟踪误差比值仍是判据 | R0 报告顶到时限的次数。比值超过 1.02 就按 §5 列日期，不加时限 |
| 近似并列的名字会翻转（F6） | 换手可能比「只跟踪一个篮子」的直觉多 | R1 报告换手。R3 看摊销天数 |
| δ 用了股权溢价锚，篮子里有黄金和海外股票 | 成本和 α 打开后，黏度取决于这个锚 | 预注册公式，R2 给固定 1.9 的对照，不按夏普挑选 |
| 协方差裁剪在夹具上出现过 | π 和风险项如果裁成两个不同的 Σ，等权还原会坏 | 测试 3 守住还原。两边都用 `EmpiricalCovariance`。不在本计划里换估计器 |
| 候选池是今天的池子，退市基金不在里面 | 回测偏乐观 | 沿用 `portfolio_backtest.py` 里已有的限制说明 |
| 复制器在默认 SCIP 容差下和效用解不同名（F6） | 复制器不是严格的唯一最小跟踪误差 | 不收紧容差。R0 用跟踪误差比值 |
| 以后若把 5 日反转的 IC 直接乘进来 | h 和 σ 的定义会对不上，倾斜尺度是错的 | 门槛研究另写预注册，写在看见 IC 之前。那份预注册要重申 h 和 σ |

## 11. 本计划之外

- 截面信号的预注册和 IC 检验。通过之前，α 保持为 0。
- rules7 和公平路径。它们继续按 `docs/rules7.md` 的冻结规则做买卖研究。
- 用全池等权或沪深300 ETF 替换 w_b。
- 给复制器加成本，或给新优化器加 `max_tracking_error`。
- 把 `equilibrium` 放进默认研究网格。那要等 R0 通过之后另写一页，不在这四次回放里顺手做。

## 变更记录

| 日期 | 改动 | 原因 |
| --- | --- | --- |
| 2026-11-24 | 初稿 | |
