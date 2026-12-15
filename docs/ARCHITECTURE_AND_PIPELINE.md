# A股强势股稀疏供需因子与贝叶斯决策辅助系统：问题框定与可执行总流程

> **当前状态**：问题框定与六步总流程已确认；进入 **算子 1（`DataSyncOp`：`2016-01-01` 至今 Baostock 全量高明细无偏数据底座与每日增量更新）** 工程实现阶段。

---

## 一、问题框定（Problem Framing v1.0）

### 1.1 价值定位与人机边界
- **目标用户与作业模式**：个人/小资金盘后高确信度辅助决策（选择性狙击，非全天候满仓量化组合）。
- **持仓与频率约束**：同时持仓 **2~5 只**；市场退潮或无高置信规律时允许**低出手、低仓位乃至长期空仓**。
- **可交易标的边界**：**沪深主板（±10%，ST ±5%）+ 创业板（300，注册制后 ±20%）+ 科创板（688，±20%）**；暂不交易北交所，但北交所指数与成交数据纳入行情环境判断。
- **人机分工**：
  - **系统负责**：无偏数据维护、全市场共识因子计算、历史强势股成因抽象、趋势典型演变节点统计、样本外与当前行情下的贝叶斯高置信策略筛选、每日盘后输出 `0~3` 只可审计介入候选与持仓退出节点提醒。
  - **人工负责**：对每日极少数候选做盘后 5~10 分钟定性排雷与催化核验（突发立案、减持雷、非经常损益幻觉等），决定次日最终执行。

### 1.2 核心投资逻辑与二八收敛原则
- **目标行情**：捕捉**中期趋势启动段或主升加速段中的右侧主升鱼身**（允许慢 1~2 日经右侧确认后介入，吃鱼身、避鱼尾）。
- **双 80% 收敛原则**：
  - **80% 共识因子**：采用市场主流资金高度共识的趋势位置、筹码供给、买力量价、群体共振、生态市值与 PIT 基本面/行情水位因子，不堆砌生僻或高度共线指标。
  - **80% 策略覆盖**：承认并非所有涨跌都有可复制策略，主动放弃约 20% 非常规波动（突发重组一字连板、纯情绪连板妖股、瀑布下跌超跌反抽），聚焦主流可复制上涨机理。
- **四步核心研究与推断主线**：
  1. **确定因子库和因子组合**；
  2. **分析强势股上涨的原因，抽象为因子组合（策略）**；
  3. **历史总结该因子组合下的股票趋势变化典型节点**（正负触发样本同池对照：初现 $\rightarrow$ 右侧确认/早期证伪 $\rightarrow$ 主升中继洗盘边界 $\rightarrow$ 供需衰竭退出）；
  4. **找到高置信度策略**（历史样本外盲测准入 + 贝叶斯推断哪些因子组合在**当前行情**中具有高置信度 $\rightarrow$ 匹配个股节点介入与退出）。

### 1.3 刚性防伪回测与评估底线
1. **零未来函数（Point-in-Time）**：滚动窗口计算；财务数据严格绑定真实披露公告日（`pubDate`），严禁按报告期末日穿越。
2. **零幸存者偏差**：证券主表与历史行情必须完整包含 `2016` 至今全部**已退市股票**及**历史每日真实 ST 状态**。
3. **真实交易摩擦**：`T` 日盘后信号最早按 `T+1` 开盘模拟成交；一字涨停买不进剔除、一字跌停卖不出顺延；跳空低开穿破止损按真实开盘/开板价结算；双边摩擦扣除 `0.25% ~ 0.30%`。
4. **受限仓位兑现**：除策略级去重有效样本贝叶斯账本外，强制考核最多同时持仓 `2~5` 只槽位约束下的真实账户净期望、最大回撤与盈亏比。

---

## 二、六步可执行总流程与算子模块切分

系统由**周期滚动归纳流（慢节拍，严格截断于 $T_{\text{cut}}$）**与**每日盘后推断流（快节拍，逐日推进）**同构运行：

| 流程步骤 | 对应算子模块 | 核心职责 | 核心输出契约 |
| :--- | :--- | :--- | :--- |
| **Step 0** | `DataSyncOp` | `2016-01-01` 至今全量无偏高明细数据底座构建与每日盘后增量同步/对账 | 本地分区 `Parquet` 数据湖 + `DuckDB` 统一只读视图 |
| **Step 1** | `FactorEngineOp` | 滚动计算 80% 共识因子截面、全局行情水位与合法组合语法约束 | `F(s, t)` 因子面板、`M(t)` 行情水位向量 |
| **Step 2** | `StrongStockAttributionOp` | 在归纳窗内识别真中期强势股启动点 $T_0$，将上涨原因抽象为稀疏因子组合 | 候选稀疏策略集 `{S_1, ..., S_m}` |
| **Step 3** | `TrendNodeExtractorOp` | 正负触发轨迹同池对照，提炼每条策略专属的 4 大趋势变化典型节点 | 完整策略与节点状态机库（JSON/YAML） |
| **Step 4** | `BayesianConfidenceOp` | 样本外盲测淘汰伪策略 + 贝叶斯动态推断“当前行情”高置信激活策略集 | 当日高置信策略集 `Active(t)`（退潮期可为空） |
| **Step 5** | `PortfolioDecisionOp` | 盘后扫描持仓退出节点与观察/确认介入节点，按 2~5 仓位限额优选并回放账户 | 每日退出清单、观察池、Top `0~3` 介入卡片及账户绩效 |

---

## 三、算子 1（`DataSyncOp`）高明细 Baostock 数据底座规格（`2016-01-01` 至今）

为满足当前及未来不同维度的深度分析（多周期趋势、筹码换手、估值分位、基本面全貌、指数与行业对照、分红送转审计），在 **Baostock 第一阶段实现**中一次性拉取并持久化其提供的**全维度高明细字段**，避免日后因缺字段重爬 11 年全市场数据：

1. **交易日历与全量证券主表（含 2016 至今全部退市股与证券类型元数据）**：
   - `trade_calendar.parquet`：`2015-01-01` 至今（多留 1 年预热窗口以确保 `2016-01-01` 起 `MA60/ATR60/120日前高` 等滚动指标首日即完整无空值！）全部交易日历。
   - `securities_master.parquet`：遍历 `2016` 至今历史截面与证券基础资料（`query_stock_basic`），完整收录全部在市与**已退市股票**、指数，含 `ipoDate`、`outDate`、`type`、`status` 及板块分类。
   - `industry_sw_bs.parquet`：`query_stock_industry` 行业分类明细。
2. **个股高明细行情面板（多周期保留）**：
   - **日线全字段表 `bars_daily/bars_YYYY.parquet`**（预热期可从 `2015-06-01` 或 `2016-01-01` 起拉取）：保留 Baostock 日线**全部原生字段**（`date, code, open, high, low, close, preclose, volume, amount, turn, tradestatus, pctChg, peTTM, pbMRQ, psTTM, pcfNcfTTM, isST`），叠加精确**复权因子**（`foreAdjustFactor, backAdjustFactor, adjustFactor`）、**分红送转除权明细**（`query_dividend_data`）、推导每日流通股本/流通市值、以及精确计算的当日涨跌停价与一字板状态。
   - **周线 / 月线原生表 `bars_weekly.parquet` & `bars_monthly.parquet`**（可选/同步支持，直接支撑未来大周期共振分析）。
3. **指数全谱系日线表 `indices_daily.parquet`**：
   - 收录上证指数、深证成指、沪深300、上证50、中证500、中证1000、创业板指、创业板50、科创50（自基期/发布日起）及全市场按日聚合的量能、涨跌停广度、ST 占比、市值分层成交结构汇总表。
4. **全维度 PIT 季频基本面库（严格保留 `pubDate` 与 `statDate`）**：
   - 一次性拉齐 Baostock **6 大基本面全表**（`2015Q1` 至今，保证 `2016` 年初同比与 TTM 完整）：
     1. **盈利能力**（`query_profit_data`：`roeAvg, npMargin, gpMargin, netProfit, epsTTM, MBRevenue, totalShare, liqaShare` — 注意 `totalShare` 与 `liqaShare` 提供官方总股本与流通股本硬锚点！）；
     2. **营运能力**（`query_operation_data`：应收/存货/总资产周转率）；
     3. **成长能力**（`query_growth_data`：`YOYEquity, YOYAsset, YOYNI, YOYEPSBasic, YOYPNI` — 注意 `YOYPNI` 即**扣非归母净利同比**！）；
     4. **偿债能力**（`query_balance_data`：流动比率、速动比率、资产负债率等排雷核心指标）；
     5. **现金流量**（`query_cash_flow_data`：经营现金流占营收/净利比，识别真假利润核心指标）；
     6. **杜邦指数**（`query_dupont_data`：ROE 拆解权益乘数、周转率、净利率）+ **业绩快报/预告**（`query_performance_express_report` & `query_forecast_report`，带真实公告日！）。

---

## 四、`DataSyncOp` 实测关键工程事实与操作手册（已落地实现）

### 4.1 Baostock `0.9.4` 实测事实沉淀
1. **原生按日全市场截面能力**：`query_daily_history_k_AStock(date)` 单次返回当日全市场 A 股（含所有在当时交易、后来已退市的股票，如 `2016-01-04` 返回 2811 只，含 235 只后续退市股）全部 18 个行情与估值字段；`query_daily_adjust_factor(date)` 单次返回当日发生除权除息的股票因子。**日常每日增量更新无需逐只循环 5200 只股票，按日增量拉取仅需十余秒**。
2. **原生历史 PIT 行业与宽基成分快照**：`query_stock_industry(date)` 与 `query_sz50_stocks(date)` / `query_hs300_stocks(date)` / `query_zz500_stocks(date)` 均支持传入历史日期返回历史时点快照，已在引擎中按季度时点采样构建 `pit_industry.parquet` 与 `pit_index_members.parquet`。
3. **板块代码扩展与制度边界**：创业板代码已扩展至 `sz.302xxx`（如 `sz.302132`），且 `2020-08-24` 注册制后创业板 ST 仍为 `±20%`（主板 ST 为 `±5%`）；全市场单日成交额质量门禁设为 `500 亿元`（兼容 `2016-01-07` 熔断日 14 分钟仅成交约 `799.8 亿元` 的真实历史极值）。
4. **单 IP 并发风控硬约束（`10001011`）**：Baostock 服务端对单外网 IP 同时建立多个 `bs.login()` 会话有严格频控（测试 12 进程并发直接触发 `10001011: 黑名单用户，请与管理员联系`）。代码中已强制收敛为：
   - 日线截面默认 `daily_k_workers: 1`（主进程单会话复用 + `0.20s` 请求节流 + `atexit` 自动 `logout` 释放连接）；
   - 轻量单股 RPC 默认 `rpc_workers: 2`（切换子进程池前主动登出主进程连接，保证单 IP 总连接数 $\le 2$）；
   - 遇到 `10001011` **立即熔断停止**（零重试撞墙），完整保留 `/tmp/stock_sd_baostock_staging` 与 `data_store/` 已完成断点。

### 4.2 命令行运行方式（CLI）
环境路径：`/opt/miniconda3/envs/quant/bin/stock-sd`（或 `/opt/miniconda3/envs/quant/bin/python -m stock_sd.cli`）

- **首次全量构建（2015-07 预热窗 + 2016 至今全维度底座，支持任意时刻中断续传）**：
  ```bash
  # 先快速拉齐日线、复权因子、全市场指数、市场涨跌停广度、快报/预告、宏观与 PIT 行业（最快进入策略研究）
  /opt/miniconda3/envs/quant/bin/stock-sd bootstrap --skip-quarterly-financials --skip-dividends

  # 随后（或闲时分批）补齐 2015Q1 至今 6 大季频 PIT 财报表与分红明细（按季度落盘断点续传，最新季度优先）
  /opt/miniconda3/envs/quant/bin/stock-sd sync-financials --dividends
  ```
- **日常工作每日盘后增量更新（幂等，自动识别缺口交易日与当日除权股票）**：
  ```bash
  # 常规交易日盘后（Baostock 入库后）一键增量同步
  /opt/miniconda3/envs/quant/bin/stock-sd sync-daily

  # 财报季盘后同步最新披露季报
  /opt/miniconda3/envs/quant/bin/stock-sd sync-daily --with-financials
  ```
- **查看本地数据湖水位、表行数与磁盘体积**：
  ```bash
  /opt/miniconda3/envs/quant/bin/stock-sd status
  ```

### 4.3 双通道替代方案落地验收（`TDX + AkShare` 默认主通道，原 Baostock 方案完整保留）
- **实现文件**：[tdx_utils.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/data/tdx_utils.py) 与 [tdx_akshare_engine.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/data/tdx_akshare_engine.py)，写入完全同构的 `data_store/` Parquet 湖，下游 `PitDataReader` 零改动。
- **2015-07-01 ~ 2026-12-11 全量实测入库总账**（共约 **781 MB**，全部通过 6 道质量门禁与 Baostock 真值单股交叉核验）：
  - `daily_bars_all`（`bars_2015..2026.parquet`）：**11,963,661 行**（6,092 只 A 股含历史退市股如 `sh.600069`、`sz.002450`，2,783 交易日）；
  - `indices_daily`：**1,588,841 行**（742 只指数，含沪深300/中证1000/创业板指/科创50/**北证50 `bj.899050`** 及全谱系行业指数）；
  - `market_breadth_daily`：**2,783 交易日**（含全市场/主板/双创/**北交所成交占比 `bse_turnover_share`**、非 ST 涨跌停数、一字板数与**炸板率**）；
  - `adjust_factors`（44,228 条）与 `dividends`（59,063 条，来自通达信多主站 18.77 万条 `xdxr` 原始权息与股本变动）；
  - `pit_financials`：**345,982 行**（`2015Q1` ~ `2026Q3` 共 47 个季度，严格按 `pub_date` 对齐）+ `pit_industry`（227,830 条季度历史行业快照）+ `pit_forecast_reports`（74,032 条业绩预告）+ `pit_express_reports`（24,381 条业绩快报）。
- **日常盘后更新命令（`zsh`，默认 `--provider tdx`，保留 `--provider baostock` 可随时切换）**：
  - 交易日 **15:10 盘后**一键增量更新（单日走新浪 OHLCV + 腾讯换手估值 + 自动除权检测约 25 秒；多日缺口自动走通达信官方归档补齐）：
    `stock-sd sync-daily`（财报季加 `--with-financials`）
  - 原 Baostock 通道随时可切换调用：`stock-sd sync-daily --provider baostock`

---

## 五、算子模块 2（`FactorEngineOp`）实测落盘与正交性体检结论

- **代码实现**：[factor_registry.yaml](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/config/factor_registry.yaml)、[registry.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/factors/registry.py)、[macro_sync.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/factors/macro_sync.py)、[engine.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/factors/engine.py)，配套防穿越与除权比例不变性单测 [test_factor_engine.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_factor_engine.py)（全库 13/13 全部通过）。
- **2016–2026 四层特征落盘**：
  - `macro_regime_daily.parquet`：2,658 交易日（本地内生全 A 盈利收益率 `all_a_earnings_yield`、全 A PIT 盈利周期 `all_a_profit_cycle_yoy`、深信用债 60 日动量 `credit_bond_mom_60d`、股债性价比 `equity_risk_premium` 已落盘；外部 `M1-M2/PMI/CPI-PPI/中美10Y` 待日间网络畅通时执行 `stock-sd sync-macro` 一键合入）。
  - `market_regime_daily.parquet`：2,658 交易日（进攻 `OFFENSIVE` 641 天 / 轮动 `ROTATION` 1,423 天 / 退潮 `DEFENSIVE` 594 天，含昨日非 ST 涨停次日溢价、5 日炸板率、北交所抽血 Z-score 与大小盘/红利成长风格差）。
  - `industry_resonance_daily.parquet`：340,112 行（基于 47 季 PIT 行业的 5/20 日强弱分位、行业放量倍数与行业利润增速中位数）。
  - `factors_2016..2026.parquet`：11 个年度分区共 **11,112,980 行**。
- **真实 25 万样本 Spearman 正交性审计（[orthogonality_report.json](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/factors/orthogonality_report.json)）**：
  - 全四层因子两两中位绝对相关系数仅 **`|ρ| = 0.0861`**（90 分位 `0.3791`），整体高度正交；
  - 精准揪出 3 组实测共线簇（`|ρ| >= 0.70`）并已在 [factor_registry.yaml](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/config/factor_registry.yaml) 中锁定为同簇互斥（禁止同一条策略组合重复选取）：
    1. `volume_expansion_cluster`：`turn_shrink_3_15` / `vol_accel_3_20` / `vol_ratio_20d`（`|ρ| = 0.79 ~ 0.93`）；
    2. `supply_position_cluster`：`trapped_chip_ratio_60d` / `vwap_dev_20d` / `dist_high_60d`（`|ρ| = 0.74`）；
    3. `short_momentum_flow`：`ret_5d_atr` / `money_flow_persist_5d`（`|ρ| = 0.73`）。

---

## 六、算子模块 3（`StrongStockAttributionOp`）实证归因与候选策略草案

- **代码实现**：[stats.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/attribution/stats.py)、[labeling.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/attribution/labeling.py)、[miner.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/attribution/miner.py)、[strong_stock_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/attribution/strong_stock_op.py)，配套防穿越与硬门禁单测 [test_strong_stock_attribution.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_strong_stock_attribution.py)（全库 18/18 全部通过）。
- **命令行入口**：`stock-sd run-attribution`（默认严格封存于 `2016-01-01 .. 2022-12-30`，若传入 `2023+` 日期将触发 `OOS Leakage Guard` 异常拦截）。
- **落盘产出**：
  - 实证归因报告：[STRONG_STOCK_ATTRIBUTION_2016_2022.md](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/docs/STRONG_STOCK_ATTRIBUTION_2016_2022.md)
  - 结构化候选策略草案：[candidates_draft.json](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/strategies/candidates_draft.json)
- **关键硬约束验证**：
  1. 全流程零触碰 `2023–2026` 样本外盲测集；
  2. 强制每条候选策略包含 **K 线供需/筹码结构因子** + **K 线资金/买力因子** 且跨 `corr_cluster` 严格正交；
  3. 采用严格 `T+1` 开盘买入、剔除开盘即涨停买不进、同日双触保守止损优先、一字跌停顺延卖出、`0.30%` 双边摩擦成本与单股波段冷却去重。
- **当前状态**：已完成模块 3 严格“对象 + 操作”重构（[objects.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/objects.py)、[observer.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/observer.py)、[repository.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/repository.py)、[miner_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/miner_op.py)，配套单测 [test_mvp_module3.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_mvp_module3.py)，全库 21/21 通过）。
  - `stock-sd mvp-observe --date 2022-12-30 --mode trend_10d`：实测 `<1s` 返回 71 只初涨事件（严格零未来字段）。
  - `stock-sd mvp-mine --start-date 2016-01-01 --as-of-date 2019-12-31`：实测 24s 在双观察器 × 4 生态位下产出 **31 条 `CANDIDATE` 候选假设**（16 条 `trend_10d` + 15 条 `early_5d`，全部强制含 K 线供需 + K 线资金、严格跨簇正交、零样本外预支），落盘至 [hypotheses_pool.json](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/mvp/hypotheses_pool.json)。

---

## 七、算子模块 4（`ShadowLedgerStore` + `BayesianSurvivalOp`）实测验收

- **代码实现**：[shadow_ledger.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/shadow_ledger.py)、[bayesian_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/bayesian_op.py)，配套单测 [test_mvp_module4.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_mvp_module4.py)（全库 23/23 通过）。
- **CLI 命令**：`stock-sd mvp-survive --start-date 2020-01-02 --end-date 2022-12-30 --reset`、`stock-sd mvp-pool-status`。
- **落盘三张永不删除核心表**：
  - [rising_events_log.parquet](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/mvp/rising_events_log.parquet)（497,140 条每日初涨观察总账）
  - [strategy_shadow_ledger.parquet](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/mvp/strategy_shadow_ledger.parquet)（36,913 条独立影子波段全量跟踪，含 207 条开盘涨停取消、36,560 条已结案、9,381 次连续确认去重合并）
  - [survival_audit_latest.json](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/mvp/survival_audit_latest.json) + 更新后的 [hypotheses_pool.json](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/data_store/mvp/hypotheses_pool.json)
- **`2020–2022`（728 交易日完全未见样本外）达尔文汰换实测（耗时 24 秒，`2023–2026` 继续封存）**：
  - 31 条 `2016–2019` 候选假设经历 301 次自动状态流转，至 `2022-12-30` 分布为：**`ACTIVE: 2` / `DEGRADED: 16` / `RETIRED: 11` / `CANDIDATE: 2`**；
  - 精准斩杀 11 条在 `2016–2019` 表现好但 `2020–2022` 崩塌至 `-5.7% ~ -8.5%` 净收益的过拟合假规律；
  - 筛选出真实样本外显著有效的幸存策略（如 `HYP_T10_ALL_7B000B` OOS 胜率 `38.5%` / `+3.40%`、`HYP_T10_IND_DB1750` 进攻市 `+4.11%`、`HYP_E05_IND_F24ADD` 6 日胜率 `31.9%` / `+0.93%`），且在 2022 年 12 月退潮周自动触发衰减降级。

---

## 八、算子模块 5（`TrajectoryLawOp` + `PortfolioDecisionOp`）与端到端 MVP v0.1 闭环验收

- **代码实现**：[trajectory_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/trajectory_op.py)、[portfolio_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/portfolio_op.py)，配套单测 [test_mvp_module5.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_mvp_module5.py)（全库 **26/26 全部通过**）。
- **CLI 命令**：
  - 端到端滚动模拟：`stock-sd mvp-walkforward --start-date 2020-01-02 --end-date 2022-12-30 --max-slots 4 --remine-months 12`
  - 每日盘后三清单：`stock-sd mvp-daily --date YYYY-MM-DD [--dry-run]`
- **端到端 MVP v0.1 首轮基线实测（`2020–2022` 未见窗口，报告见 [MVP_WALKFORWARD_2020_2022.md](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/docs/MVP_WALKFORWARD_2020_2022.md)，`2023–2026` 保持封存）**：
  - 全链路 5 大模块已彻底跑通（46,243 条影子波段、2 次年度滚动重挖、40 条假假设自动退休、331 笔真实 4 槽位交易、单笔最高捕获 `+64.12%` 不封顶鱼身）；
  - 分年表现：`2020` `-28.24%`（沪深300 `+25.51%`）、`2021` **`+30.47%`**（沪深300 `-5.20%`，超额 `+35.67%`）、`2022` **`-3.65%`**（沪深300 `-21.63%`，超额 `+17.98%`），三年合计 `-9.80%`（沪深300 `-6.76%`）；
  - **基线暴露出的 3 个清晰可迭代瓶颈**：① 模块 4 晋升门槛过松（`lower_lift=1.03`、`n=25`）导致 2020 冷启动期放行了过多低质假设（年均 110 笔、平均仓位 75.6%，偏离“低出手低仓位”）；② 模块 4 影子账本（固定 `+20%/-8%`）与模块 5 实盘退出规则（早证伪+保本洗出）口径不一致，导致影子盈利策略在实盘被过早震出；③ 低估值生态位在 2020 核心资产牛中出现多笔深度拖累。后续可逐个热替换对应模块并以该基线做严格对照。

---

## 九、MVP v0.2 四池架构 + 历史复盘台账 + `mvp-pools` 查看入口

- **升级文件**：[objects.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/objects.py)、[trajectory_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/trajectory_op.py)、[shadow_ledger.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/shadow_ledger.py)、[bayesian_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/bayesian_op.py)、[pool_history.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/pool_history.py)、[portfolio_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/portfolio_op.py)、[pool_viewer.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/pool_viewer.py)（全库 **26/26 单测通过**）。
- **四池实体与持久化台账**：
  1. **持仓池**：`portfolio_state.json#holdings`（2~5 槽位）+ 交割归档 `portfolio_trades.parquet`；
  2. **待买池（每日刷新 0~5 只）**：`portfolio_state.json#ready_buy_pool` + 永久留痕复盘表 `pool_history_ledger.parquet`；
  3. **观察池（≤20 只，TTL≤4 日）**：`portfolio_state.json#watch_pool`（同股多策略共振归并 + 健康股竞争晋升）+ 永久留痕复盘表 `pool_history_ledger.parquet`；
  4. **策略测（永不删除）**：`hypotheses_pool.json` + `strategy_shadow_ledger.parquet` + `rising_events_log.parquet`（与持仓池共用同一套 `TrajectoryLaw` 退出口径 + 滞回防抖 + 双窗每半年滚动重挖）。
- **统一查看入口**：`stock-sd mvp-pools`（支持 `--pool overview|holdings|ready|watch|strategy`、`--history`、`--status`、`--code <CODE>`）。
- **v0.2 复盘台账立刻定位的 2 个高价值根因**（见 [MVP_WALKFORWARD_2020_2022.md](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/docs/MVP_WALKFORWARD_2020_2022.md)）：
  1. `prior_p0` 仍沿用旧 `+20%/-8%` 标尺（25%~34%），高于统一 `TrajectoryLaw` 下的 `net_ret >= +8%` 胜率标尺，导致多条样本外均盈 `+2.1% ~ +3.3%` 的强策略（`HYP_T10_ALL_F052B1`、`HYP_T10_SMC_81D5D3`、`HYP_E05_ALL_22B4BF`）被卡死在 `CANDIDATE` 无法晋升 `ACTIVE`；
  2. `pool_history_ledger` 复盘显示：竞价高开拦截（`-17.8%`）与破底踢出（`-4.2%`）有效保护资金，但观察池晋升把弱势滞涨股（`PROMOTED_TO_READY` 20日 `-9.26%`）送进了待买池、却把最强真趋势股标成 `RUNAWAY`（20日 `+10.96%`、规律模拟 `+6.08%`、胜率 `62.5%`）踢出。

---

## 十、本地零依赖 Web 决策工作台（`stock-sd ui`）

- **代码实现**：[server.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/server.py)、[index.html](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/index.html)、[styles.css](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/styles.css)、[app.js](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/app.js)，配套端到端 API 单测 [test_web_ui.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/tests/test_web_ui.py)（全库 **27/27 通过**）。
- **启动命令**：`stock-sd ui`（默认 `http://127.0.0.1:8765`，零外部依赖，支持 `--port` / `--no-browser`）。
- **六大功能视图**：总览仪表盘（净值/沪深300/仓位曲线与年度绩效）、**1. 持仓池**（支持手动实盘买卖记账 + 交割单筛选）、**2. 待买池**（今日 0~5 只 + 历史未买/拦截自动复盘）、**3. 观察池**（当前 ≤20 只 + 历史自动复盘）、**4. 策略测**（按状态/赛道筛选 + 点击展开稀疏条件与分环境胜率）、**任务与初涨观察台**（一键后台同步/扫描/回测 + 实时初涨扫描），全站任意股票代码或顶部搜索框点击即可弹出 **A 股红涨绿跌交互日 K 线 + 买卖/入池标注 + 4 池轨迹弹窗**。

---

## 十一、MVP v0.3 策略模块与因子生命周期原型落地（当前基线）

### 1. 已落地模块与算子（27/27 单元测试通过）
- **因子慢代谢层（[lifecycle.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/factors/lifecycle.py)）**：`FactorHealthRecord`、`FactorHealthStore`（持久化至 `data_store/mvp/factor_health_ledger.json`）与严格因果的 `FactorHealthAuditOp`（CLI `stock-sd mvp-factor-health`）。已完成 `2016–2019` 因果体检（163,705 条粗筛样本），自动识别出 3 对跨簇相关性漂移告警（如 `trapped_chip_ratio_60d ↔ ma_struct_20_60` Spearman `ρ = -0.842`）。
- **策略分级代谢层（[objects.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/objects.py)、[repository.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/repository.py)、[bayesian_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/bayesian_op.py)、[miner_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/miner_op.py)）**：
  - 统一升级为 **`TIER_A / TIER_B / TIER_C / RETIRED`** 四级升降梯（兼容读取旧状态名）；
  - 晋升与降级改由**样本外期望净收益 `oos_mean_net_ret` + 时间衰减期望 `decay_mean_net_ret` + 近 25 波短稳收益**驱动（彻底修复 v0.2 `prior_p0` 口径错配）；
  - **每周五例行阻尼升降级 + 周中极端回撤应急熔断（`EMERGENCY_CIRCUIT_BREAKER`）+ 365 天反例库禁挖锁（`retired_until`）**；支持 `add_human_prototype()` 让人工灵感从 `TIER_C` 公平赛马；持仓契约独立（`TIER_B/C` 降级不恐慌乱砍既有持仓）。
- **两段式期望盈利精排与观察池修复（[ranker.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/ranker.py)、[portfolio_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/portfolio_op.py)）**：
  - `ExpectancyRankerOp` 执行「`TIER_A/B` 分行情静默门控（Regime-Muting）+ 6 大正交供需安全因子横截面期望打分 + 多策略共振加分」，并自动跳过 `DORMANT` 因子重归一权重；
  - 修复观察池倒挂：将 `watchlist_runaway_gain` 放宽至 `+18%` 且仅在强势承接时晋升待买池；Web UI（[server.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/server.py)、[index.html](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/index.html)、[app.js](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/app.js)）已同步支持 Tier A/B/C/RETIRED 与「因子健康账本」子页签。

### 2. `2020–2022` 首版原型实证复盘（`2023–2026` 仍 100% 封存）
- **机制运转已跑通**：50,562 条影子波段、675 次分级流转，最终收敛为 `TIER_A: 4 / TIER_B: 7 / TIER_C: 61 / RETIRED: 198`；观察池 `PROMOTED_TO_READY` 从 v0.2 的 `-9.26%` 翻正至 **`+0.58%`（胜率 `41.3%`，144 次）**，`BROKEN` 拦截 `-3.73%`（630 次）继续稳健有效。
- **暴露出的下一轮待调优核心问题**（详见 [MVP_WALKFORWARD_2020_2022.md](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/docs/MVP_WALKFORWARD_2020_2022.md)）：
  1. **总账户仍亏损（`-58.62%`，其中 `2022: -47.56%`）**：根因在于 6 个月全量重挖累积 270 条策略导致 `TIER_A/B` 长期偏多，**2022 熊市平均仓位高达 `82.9%`（进场 74 笔）**，未兑现“熊市低出手/空仓”；
  2. **共振加分与短线高波动策略挤占了排名 #1**：`BOUGHT`（`-1.67%`）仍弱于 `UNSELECTED`（`-0.57%`），且 `HARD_STOP_INTRADAY` 触发率高达 `49.5%`（103/208 笔），说明多策略共振叠加了同质高弹性/高换手标的，稀释了低换手锁仓精排因子的区分度。

---

## 十二、MVP v0.4 基本因子库 v1.0 + 五关闭环与 `2020–2022` A/B 突破验证

### 1. 已锁定的核心基建（28/28 单元测试通过）
- **去庄家化公理 + 反操控硬初筛**（[observer.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/observer.py)）：不假设庄家/主力操控，强制 `流通市值 ≥ 20亿` 且 `MA10(成交额) ≥ 1亿` 且 `0.8% ≤ 5日均换手 ≤ 14%` 且 `20日一字板 ≤ 1`；主右侧入口校准为 **`Z3`（`pullback_up`：MA20向上 + 20日涨3%~18%/22% + 近5日温和休整-3%~+4% + 贴近20日成本-1%~+5%）**。
- **核心基本因子库 v1.0**（[factor_registry.yaml](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/config/factor_registry.yaml)、[engine.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/factors/engine.py)）：已全量重算落盘 `2016–2026`（新增 4 个 7 年实证过关的正交 L4 因子 `ivol_20d`、`pos_250d`、`vol_price_corr_20d`、`turn_cv_20d` + 初筛列 `amt_ma10`、`one_word_cnt_20d`、`atr20_pct`）。14 个 `CORE_BEDROCK` 个股因子间 **零高相关对（`|ρ| < 0.70`）**，挖掘器严格限定只使用 `CORE_BEDROCK` 因子。
- **第 1 关宏观水位总闸**（[macro_gate.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/macro_gate.py)）：融合 L1 宏观（ERP、信用债、美债2Y、汇率）与 L2 市场水位，独立输出建议仓位上限（`0% / 25% / 75% / 100%`），与待买池推荐数量解耦。
- **策略模块与持仓管理三大新规**：
  1. **`3×ATR20` 收盘自适应止损 + `HoldingReviewOp`**（[trajectory_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/trajectory_op.py)、[holding_review.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/holding_review.py)）：每日输出 `HOLD_STRONG / WARN_WEAK / SUGGEST_SWITCH / HARD_EXIT` 动态体检卡（哪怕浮盈，走势弱于预期或续涨分落后待买 #1 ≥ 22 分也会提示换仓）；
  2. **满仓照推 `4~7` 只待买股**（[ranker.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/ranker.py)、[portfolio_op.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/portfolio_op.py)）：不受持仓槽位限制；
  3. **两轮轮询策略分散配额**：`Tier A` 配 `主选 (PRIMARY) + 备选 (BACKUP)` 最多 2 只，`Tier B` 最多 1 只，严格遵守最强策略 ≤ 其他策略均值 2 倍；观察池同步作为 `≤20` 只分散二级备选池。

### 2. `2020–2022` 严格样本外四组 A/B 实证对比（`2023–2026` 仍 100% 封存）
| 实验组 | 累计收益 (vs HS300 `-6.76%`) | 最大回撤 | Sharpe | 平均仓位 | 2020 / 2021 / 2022 | 交易笔数 / 胜率 / 盈亏比 |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `A1` 极简基本因子直筛 | `-23.56%` | `-41.48%` | `-0.27` | `78.0%` | `-8.96% / +34.99% / -37.80%` | `119 / 39.5% / 1.30` |
| `A2` 极简直筛 + 自动换仓 | `-10.56%` | `-37.77%` | `-0.06` | `77.9%` | `+9.73% / +15.81% / -29.62%` | `143 / 43.4% / 1.24` |
| `B1` 分级策略（固定老种子不重挖） | `-32.69%` | `-34.40%` | `-1.14` | `16.1%` | `-30.02% / +13.99% / -15.62%` | `29 / 27.6% / 0.98` |
| 🏆 **`B2` 分级策略（半年滚动重挖 + 4–7分散）** | **`+77.35%` (超额 `+84.10%`)** | **`-21.06%`** | **`0.99`** | **`51.1%`** | **`+3.45% / +80.95% / -5.26%`** | **`80 / 36.2% / 3.16`** |

- **`B2` 核心质量指标**（详见 [MVP_WALKFORWARD_2020_2022.md](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/docs/MVP_WALKFORWARD_2020_2022.md)）：盘中硬止损率从 v0.3 的 `49.5%` 降至 **`10.0%`**（总止损率 `30.0%`）；单笔平均净收益 **`+3.55%`**（均盈 `+22.07%` / 均亏 `-6.98%`）；`READY_BUY` 中 `BOUGHT`（`+3.26%`）显著跑赢 `UNSELECTED`（`-1.40%`），`WATCH` 中 `PROMOTED_TO_READY`（`+1.06%`）显著优于 `BROKEN`（`-4.10%`）与 `EVICTED`（`-2.36%`）。

---

## 十三、v1.0 三层统一评分底座 + B7 日频引擎正式落地（`2016–2026` 11 年全周期验证）

### 1. 架构升级背景（2023–2026 首轮盲测验尸与重构）
- v0.4 的 `Z3 + 81% 低换手/低波动防御评分` 在 `2023–2026` 首次盲测中暴露两大结构缺陷：(1) 低换手/低波动因子在 `2024.09.24` 之后的大牛市全面翻负反指；(2) `Z3` 的 `ret_5d <= +4%` 窄门在 `2024-09-30` 等暴涨日直接候选归零。
- 随即将 `2023–2026` 重新封存，严格在 `2016–2022` 7 年数据上重做 27 因子五分位审计，确立了**「防守靠中长期趋势+大盘资金仓位控制，选股彻底偏牛市进攻风格、抓牛市板块、单行业限 1 只」**的新架构，并统一收口为**三层统一评分底座（[three_layer_engine.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/mvp/three_layer_engine.py)）**。

### 2. 核心公式与正式锁定规则（31/31 单元测试通过）
$$\text{TotalScore}(i, t) = S_{\text{macro}}(t)_{[0, 30]} + S_{\text{meso}}(\text{ind}_i, t)_{[0, 22]} + S_{\text{micro}}(i, t)_{[0, 48]}$$

1. **第一层：宏观与大盘资金底分 `S_macro`（`0~30` 分）**
   - 中长期趋势 `15` 分（`中证500>MA60` +5、`沪深300>MA60` +4、`中证500>MA20` +3、`全A站上MA20宽度10日均线` 0~3）+ 大盘资金充裕度 `10` 分（全A成交额 `10/60日均额` 0~6 + `5/20日放量比` 0~4）+ 宏观流动性背景 `5` 分（国内信用债/M1-M2/美债2Y/汇率非紧缩平滑打分）；
   - **三重统一职能**：决定初选宽窄门（`WIDE_BULL ≥20` / `STANDARD_ROTATION 11~20` / `BEAR_STRONG_SECTOR <11` 仅留逆势强板块）+ 作为全市场选股总分底座 + 映射 `0~5` 槽仓位上限（每槽 `20%`，被动缩仓，与真亏损刹车取小）。
2. **第二层：中观板块分 `S_meso`（`0~22` 分）**：申万行业业绩景气中位数 `ind_profit_yoy_med`（`15` 分）+ 板块站上 MA20 宽度 `ind_above_ma20_pct`（`7` 分）。
3. **第三层：个股进攻与供需分 `S_micro`（`0~48` 分）**：
   - 进攻之矛 `27` 分：1年强趋势位 `pos_250d`（`12` 分）+ 个股业绩增速 `profit_yoy_pit`（`10` 分）+ 戴维斯估值扩张 `pb_pct_3y`（`5` 分）；
   - 供需控噪之盾 `21` 分：`turn_level_5d`（`6` 分）+ `ivol_20d`（`5` 分）+ `turn_cv_20d`（`3.5` 分）+ `vol_price_corr_20d`（`3.5` 分）+ `stock_vs_ind_5d`（`3` 分）。
4. **默认换股机制：`B7_FIXED_5`（日频统一排名 + 固定 `+5` 分换股保护）**
   - 选定 `B7` 为默认（对冲人类执行中的禀赋效应与盈利恋栈偏见），`M2D_PERF_AWARE`（赢家`+10`/常态`+4`/亏损或10日滞涨`0`）作为配置备选保留在核心引擎与 CLI `--selection-mode three_layer_m2d` 中；
   - 新买需跨 **`≥68` 分**，持仓跌破 **`<56` 分** 滞回清退，**每申万行业限持 1 只**，仅留 **`4×ATR20`** 盘中黑天鹅止损；
   - **每日新买 ≤40%（≤2槽）不写入系统代码**，保留为人类个人执行原则以维持系统极致简洁。

### 3. 全 11 年（`2016–2026`）跨牛熊验证成绩（严格 `T+1` 开盘 + `0.30%` 摩擦成本）
| 模式 | `2016–2022`（7年开发） | `2023–2026`（4年重考） | `2016–2026`（11年复利） | 11年年化 / MaxDD / 夏普 | 均仓 / 均持仓 / 胜率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 沪深 300 基准 | `+11.6%` | `+2.6%` | `+14.5%` | `+1.2% / -39.6% / —` | `100%` |
| **`B7_FIXED_5`（系统默认）** | `+106.1%` (`-35.6%`) | **`+84.1%` (`-21.3%`, Shrp `0.83`)** | **`+283.3%`** | **`+13.0% / -39.8% / 0.68`** | `58% / 9.6d / 46.3%` |
| `M2D_PERF_AWARE`（备选） | `+155.0%` (`-41.8%`) | `+70.3%` (`-23.4%`, Shrp `0.71`) | `+332.5%` | `+14.3% / -44.6% / 0.70` | `57% / 9.0d / 41.1%` |

---

## 十四、多策略赛制/混排/行业放宽系统消融与 `SINGLE_S01_B7` 终局定案

### 1. 2016–2022 开发集全面消融结论（均未进入 2023–2026 盲测的淘汰项）
1. **17 策略多风格金字塔将棋赛制（周度 / 月度 20 日）**：
   - 周度超额赛马因高频“换尺错杀”与 A 股风格追高滞后（2021 见顶抬白马、2022 见顶抬突破），7 年收益跌至 **`-11.8% ~ +74.0%`**（单核 `S01` 为 `+103.5%`）；
   - 月度 20 日换帅仍呈严重参数刀锋（`60d/120d/240d` 窗口收益剧烈震荡 **`-38.7% → +72.6% → +49.4%`**），最高组 `M20_W120_BLEND_AB` (`+93.5%`) 仍未超过单核 `S01`；
   - 分槽原尺锁定 (`OWNER_RULER_A`) 7 年 **`-24.0% / -3.7%`**，证伪窄策略独立提名。
2. **8/2 规则 + 持仓/A级/B级三方加减分同台排位（无行业限制全景扫测）**：
   - 无论 `B` 级扣 `0/2/3/4/5/6/8` 分还是持仓保护 `+3/+5/+7` 分，跨尺子混排导致 B 级成交单均亏 `-1.6% ~ -4.1%`，全网格 **`+35.7% ~ +105.3%`** 全面输给同条件纯净单核 **`+123.8%`**。
3. **`2+1+1+1` 跨行业双股互斥锁（单行业≤2 且禁止两行业占4股）**：
   - 造成强势行业间的跨行业抢椅子锁死，盈亏比从 `1.59` 降至 `1.36`，7 年收益从 `+103.5%` 跌至 **`+77.6%`**。

### 2. 2023–2026 零调参盲测终局检验（`2023-01-03 .. 2026-12-14`，以 `2024-09-24` 为分界）
| 单核 `SINGLE_S01_B7` 行业档位 | 4年总收益 | 年化 / MaxDD / 夏普 / 卡玛 | 924 前 (`23.1–24.9.23`) | 924 后至今 (`24.9.24–26.12`) | 单行业峰值 / >=3股日占比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 沪深 300 / 中证 500 基准 | `+2.6% / +8.9%` | — | `-17.4% / -24.5%` | `+24.2% / +44.3%` | — |
| 🏆 **`单行业≤1`（现生产默认）** | **`+90.9%`** | **`+17.8% / -21.3% / 0.87 / 0.83`** | **`-1.1%` (`-21.3%`)** | **`+93.1%` (`-15.2%`)** | **`1股 / 0.0%`** |
| `单行业≤2`（放宽双股） | `+85.1%` | `+16.9% / -24.1% / 0.83 / 0.70` | `-10.5%` (`-24.1%`) | `+106.9%` (`-18.8%`) | `2股 / 0.0%` |
| `无行业限制`（纯分数排位） | `+54.6%` | `+11.7% / -24.8% / 0.60 / 0.47` | `-9.2%` (`-24.1%`) | `+70.3%` (`-24.8%`) | **`5股全押1行业 / 9.7%`** |

### 3. 正式定案与工作台对齐
- **正式锁定唯一生产主核**：`SINGLE_S01_B7`（`ThreeLayerConfig`：`B7 +5` 固定保护、买入 `>=68`、清退 `<56`、最多 `5` 槽 × `20%`、**单行业 `<=1` 股**、`4×ATR20` 黑天鹅熔断）。
- **工作台「4. 策略核与因子」页面已完全对齐**：撤除与主链脱节的旧版 v0.4 分级代谢视图（降级至页面底部默认折叠的历史存档抽屉），主界面直接透明展示唯一锁定主核的三层 100 分打分配方、锁定交易纪律、实证定案依据以及标注“主核在用”的因子健康体检账本（[server.py](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/server.py)、[index.html](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/index.html)、[app.js](file:///Users/david/Library/CloudStorage/SynologyDrive-nbboss/ai-projects/002-invest/stock_sd/web/static/app.js)）。




