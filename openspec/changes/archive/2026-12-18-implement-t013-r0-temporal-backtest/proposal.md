## Why

在主切分上，`r0/GRU`、`r0/LSTM` 与 `r0/EvolveGCN-H` 仅自环相对 `LastValue` 的验证领先在四窗口测试集均明显收窄或反转。按 [D070](../../../research/decisions.md#d070-r0-神经模型两折时间回测)、[D072](../../../research/decisions.md#d072-t013-两折回测协议冻结与优先推进) 与 [T013 协议](../../../research/phases/P02/t013-backtest-protocol.md)，需在主训练观察期内部建立协议隔离的 A、B 两折开发时间回测流程，以区分时期差异与随机种子初始化波动。

## What Changes

- 新增独立 CLI 入口 `python -m benchmark.temporal_backtest`，实现 `P2-t013-r0-backtest-L6-H3-v1` 的分阶段工作流（`preflight`、`cost-sample`、`fit`、`resume`、`select`、`lock`、`report`、`recompute`），保持 `formal` 与 `fixture` 输出完全隔离。
- 复用 `benchmark.nograph_baseline` 的不可变 `FOLD_A`（18 月拟合 `2021-01..2022-06`）与 `FOLD_B`（21 月拟合 `2021-01..2022-09`）切分，按折独立重算统一 float64 RMS 与 `fit18`/`fit21` 活跃度掩码，硬性隔离当折 `eval` 标签及主测试期 `2023-07..12`。
- 为 `r0/count` 上的 `GRU`（3,459 参、400 轮）、`LSTM`（4,579 参、400 轮）与 `EvolveGCN-H` 仅自环（315 参、500 轮）编排全量 44 条独立拟合（每折 `seed 0` 折内验证 MSE 筛选学习率、配对 `seeds 0/1/2` 的全量 `a/b` 独立重复），并引入跨两折 6 块统一锁定门（`lock`）——未锁定前禁止访问 `eval`。
- 对齐引用 `P01-T007` 已记录的 `r0` 两折基线身份与公开数值，在两折锁定后一次性生成全部 `seeds 0/1/2` 的 `validation`/`eval` 评估、相对主参照 `LastValue` 的 MAE 收益、排名变化与跨 seed 离散度/最差表现报告，并支持纯 NumPy 脱机 `recompute`。

## Capabilities

### New Capabilities

- `r0-temporal-backtest`: 为 `P2-t013-r0-backtest-L6-H3-v1` 提供 `r0/count` 两折（Fold A/B）三神经模型全量 44 条独立拟合、跨两折统一锁定、全 seed 开发评估及脱机复算工作流。

### Modified Capabilities

## Impact

- 在 `benchmark/temporal_backtest/` 新增独立编排包与测试，复用 `benchmark.nograph_baseline` 折切分/基线/分组指标、`benchmark.multivariate_time_series.temporal` GRU/LSTM 模型与分块优化算子、以及 `benchmark.evolvegcn_h_comparison` 仅自环 EvolveGCN-H 模型与整段引擎。
- 不修改已归档主切分协议守卫、历史 CLI 命令、现有产物契约、历史 run 或已有验收结论。
