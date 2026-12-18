## Context

`P02-T013` 按 [D070](../../../research/decisions.md#d070-r0-神经模型两折时间回测)、[D072](../../../research/decisions.md#d072-t013-两折回测协议冻结与优先推进) 与 [T013 协议](../../../research/phases/P02/t013-backtest-protocol.md)（`P2-t013-r0-backtest-L6-H3-v1`）检验 `r0/count`（2,335 节点）上三种无外部图神经模型（`GRU`、`LSTM`、`EvolveGCN-H` 仅自环）在主训练观察期内部 A（18 月）、B（21 月）两折上的跨期与跨 seed 稳定性。

现有代码分布于三个彼此独立且均硬编码了约束的包：
- `benchmark/nograph_baseline` 已提供不可变的 `FOLD_A`、`FOLD_B`（`SplitDefinition`）、折内基线生成（`LastValue`、`SharedRidge`、`TrainMean18`/`TrainMean21` 等）和分组指标。但本地工作区不含 `P01-T007` 的大型 `metrics.json`/`.npy` 数组（仅保留 `provenance.json`/`summary.md` 与分析报告摘要）。
- `benchmark/multivariate_time_series/temporal` 实现了 `GRU`/`LSTM` 的 `RecurrentForecaster`、确定性配置与分块梯度累积引擎，但 `protocol.py`/`data.py`/`report.py` 写死了 19 个训练窗、27 个月 RMS、`2023-06` 截断和仅单胜者四窗口测试报告。
- `benchmark/evolvegcn_h_comparison` 实现了 `EvolveGCN-H` 仅自环（`no_edge`）模型与整段反传引擎，但 `ablation/` 写死了 19 个训练窗、27 个月 RMS、主切分固定学习率与 18 条图消融矩阵。

## Goals / Non-Goals

**Goals:**

- 新建独立子包 `benchmark/temporal_backtest` 与统一分阶段 CLI，复用现有三个包的底层模型、折定义、基线与指标算子，完成 Fold A/B × 3 模型 × 44 条拟合的预检、采样、训练、恢复、选模、两折统一锁定、全 seed 评估与纯 NumPy 脱机复算。
- 硬性保证训练/选模阶段对当折 `eval` 与主测试期标签物理隔离，且必须两折 6 块全部锁定才允许解码 `eval`。
- 对齐校验 `P01-T007` `r0` 折内身份和公开数值，以 `LastValue` 为主参照输出全 seed 明细、跨 seed 均值/离散度/最差表现与验证→评估排名变化。

**Non-Goals:**

- 不修改 `benchmark/nograph_baseline`、`benchmark/multivariate_time_series/temporal`、`benchmark/evolvegcn_h_comparison` 的主切分协议守卫、历史 CLI 接口或既有产物格式。
- 不支持 `region`/`r1`/`r2` 粒度、不加载发布图或共享图（留待 `T010`）、不实施多种子联合调参（留待 `D069` 讨论）。

## Decisions

### 1. 新建独立编排包 `benchmark/temporal_backtest` 而非侵入修改旧包

- **选择**：新增 `benchmark/temporal_backtest/`（含 `protocol.py`、`data.py`、`matrix.py`、`engine.py`、`ledger.py`、`runner.py`、`baselines.py`、`report.py`、`checks.py`、`cli.py`），对外暴露 `python -m benchmark.temporal_backtest`。
- **原因**：`temporal` 与 `evolvegcn_h_comparison/ablation` 均内置严格的协议版本与硬编码窗数守卫（`19` 窗、`27` 月 RMS、主切分 `test` 报告），直接改动旧包既增加历史回归风险，也难以把“两折 6 块跨模型统一锁定后才能解锁 `eval`”的状态机收拢到一处。
- **替代方案**：分别给 `temporal` 与 `ablation` 打补丁并再写外层胶水脚本。该方案会导致状态分散在两套账本中，难以保证跨模型同步锁定与统一 `recompute`，故否决。

### 2. 基于 `p01.FOLD_A/FOLD_B` 的列投影折数据适配与物理标签隔离

- **选择**：在 `temporal_backtest/data.py` 复用 `p01.FOLD_A`、`p01.FOLD_B` 与 `published_graph_comparison.data` 的 Parquet 列投影读取。拟合与选模阶段只读取 `months[:fit_boundary]`（Fold A 为前 21 月 `2021-01..2022-09`，Fold B 为前 24 月 `2021-01..2022-12`），绝不解码当折 `eval` 目标月（`2022-10..12` / `2023-01..03`）及折外/主测试月份（`2023-07..12`）；仅在 `report` 校验 `lock.json` 通过后读取 `eval` 窗口。
- **折内统计**：每折单独用前 `M_fit`（18 / 21）个月计算 `float64` 统一 RMS `s_fold`，并复用 `p01_data.activity_group_masks` 构造 `fit18_*` / `fit21_*` 与 `constant_fit18` / `constant_fit21` 掩码，避免与主切分 `train27` 混用。

### 3. 统一调度双引擎并保持各自原生优化语义与轮边界快照

- **选择**：
  - `GRU`/`LSTM` 复用 `temporal.model.RecurrentForecaster`（与 `set_determinism`）和按窗分块积累、每窗一次 `max_norm=1.0` 裁剪与 Adam 更新的语义（Fold A 每轮 10 步、Fold B 每轮 13 步，共 400 轮），仅从独立层调用而不硬绑 `19` 窗断言；
  - `EvolveGCN-H` 仅自环复用 `evolvegcn_h_comparison.model`（关闭自动加自环，显式构建单位阵自环边张量）与整段跨快照反传（Fold A 10 窗、Fold B 13 窗，每轮一次全局裁剪与 Adam 更新，共 500 轮），每轮及 `validation`/`eval` 前向均显式从可学习初值冷启动。
  - 所有轨迹使用统一的轮边界原子保存（`weights/best.pt`、`recovery/last.pt`、完整 `history.json`、梯度与饱和/TopK 诊断），恢复校验科学计算身份（不绑定无关目录路径）。

### 4. 非阻断学习诊断与跨两折 6 块统一锁定门（`lock.json`）

- **选择**：每个 `(fold, model)` 块内的 `seed 0` 筛选（`GRU`/`LSTM` 2 候选、`EvolveGCN-H` 3 候选）、`seed 1/2 a` 与 `seed 0/1/2 b` 均由独立账本追踪；对每个块计算 P02 §5 学习有效性、末段变化（`320->400` / `400->500`）与 `learning_ready` 标记，但不以此阻断锁定。新增显式 `lock` 子命令，仅当 Fold A 与 Fold B 全部 6 个块均已完成 `select`、44 条轨迹全有限、且全部 18 对 `a/b` 在当折 `validation` 通过后端重复容差（CPU `<= 1e-6`、CUDA `<= 1e-4`）后，才冻结写入包含全部摘要的 `lock.json`。
- **原因**：`T013` 的核心目的是观察并区分时期差异与类似 `EvolveGCN-H seed 1` 的早期停滞/末段波动，若按 T006 规则在学习启发式未达标时阻断评估，将无法产出完整跨期诊断；同时统一 `lock` 门能硬性防止单折看完 `eval` 后影响另一折选模。

### 5. `P01-T007` 同源基线对齐与纯 NumPy 全量 `recompute`

- **选择**：`baselines.py` 直接调用 `benchmark.nograph_baseline` 在 `r0.parquet` 上对 `FOLD_A`/`FOLD_B` 生成 `Zero`、`LastValue`、`WindowMean6`、`TrainMean18`/`TrainMean21`、`SeasonalNaive12` 与 `SharedRidge`（折内 `lambda` 选择）的 `validation`/`eval` 数组存入交付目录，并在运行时硬性核对数据 SHA-256、节点键 SHA-256 以及 [P01-T007 分析报告](../../../research/analyses/p01-t007-backtest-20261017-01/report.md) 公开的 A/B 折 `SharedRidge lambda`（`0.1` / `1.0`）和 `LastValue` / `SharedRidge` 关键指标。`checks.py` 使用纯 NumPy（不导入 `torch`/`pandas`）脱机重算全部 `validation`/`eval` 指标、18 对 `a/b` 重复差、相对 `LastValue` 收益、模型间/模型内排名变化及两折平均正收益判定。

## Risks / Trade-offs

- [44 条拟合在单一批中串行执行较长] → 利用现有分块与 10 轮成本门，分 `(fold, model)` 块推进，每轮原子保存断点，支持无缝中断恢复。
- [两个底层引擎模块中部分循环硬编码了 19 窗常量] → 在底层引擎仅加最小、默认保持主切分行为的显式参数（或直接复用其模型/层与损失/裁剪原语于 `temporal_backtest/engine.py`），并通过既有全套回归测试确认主切分零行为变化。
- [本地缺 P01-T007 大型 `.npy` 缓存] → 由同一源码包 `nograph_baseline` 当场确定性重建并核验与 P01-T007 已公开数值逐项一致，再写入交付目录供后续脱机 `recompute`。

## Migration Plan

通过新增 `benchmark/temporal_backtest/` 包上线，独立输出根目录、独立账本与 `fixture` 隔离目录均从空身份起步。验收后运行原有 `nograph_baseline`、`multivariate_time_series` 与 `evolvegcn_h_comparison` 回归测试套件确认无任何回归。
