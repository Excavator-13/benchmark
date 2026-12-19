# Run p02-t013-r0-20261219-01

类型：experiment。所属任务：P02-T013。执行者：本机会话（Windows `NVIDIA GeForce RTX 4060 Laptop GPU`，`D:\venvs\benchmark-t008\Scripts\python.exe`）。2026-12-19 完成。运行状态：`succeeded`。

按 [T013 两折时间回测协议](../../phases/P02/t013-backtest-protocol.md)（`P2-t013-r0-backtest-L6-H3-v1`）与 [配置](../../phases/P02/t013-r0-backtest-v1-cuda.json)，在 `r0/count`（2,335 节点，`L=6, H=3`，无外部图）的 A（18 月拟合期）与 B（21 月拟合期）两折上独立完成 `GRU`、`LSTM` 与 `EvolveGCN-H` 仅自环的全量 44 条拟合（14 条 `seed 0` 筛选 + 12 条 `seed 1/2 a` + 18 条全量 `seed 0/1/2 b`）。基准提交：`b787234`（分支 `fjw2013`，工作区在运行前干净）。

## 环境、预检与成本门

- **环境**：Python `3.11.9`、PyTorch `2.4.0+cu121`、`PyG 2.8.1`、`PyG-Temporal 0.54.0`、`numpy 1.26.4`、`pandas 3.0.6`、`pyarrow 17.0.0`、`psutil 7.2.2`；确定性 `torch.float32`、关闭 AMP 与 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、单 worker 单线程。
- **预检**：首次 `preflight` 因命令行未预设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 被阻断（记账 `8.517s`）；补齐后第二次 `preflight` 全部通过（`5.813s`，`compute_probe` 11/11 通过，可用 RAM `7.22 GiB` / VRAM `6.94 GiB` / 磁盘 `121 GiB`，`P01-T007` 身份一致，`eval_labels_used=false`，`test_labels_used=false`）。
- **成本门**：`cost-sample` 6 块首候选 10 轮采样全部通过（记账 `12.189s`），稳态单轮中位数 `0.095–0.136s`，含 `2×` 外推与 `30%` 报告余量的保守总需求 `5,530.64s`（远低于 `28,800s` 限额）。
- **实测总成本**：独立账本 `ledger.json`（ID `1b2e766a433446298b45b5be888958bc`，共 55 条记录）累计计费 **`2,714.421s`（45.2 分钟）**：`preflight` `14.330s`、`cost-sample` `12.189s`、`fit` `2,681.899s`（`A:GRU` `346.979s`、`A:LSTM` `357.338s`、`A:EvolveGCNH` `546.492s`、`B:GRU` `404.312s`、`B:LSTM` `415.298s`、`B:EvolveGCNH` `611.479s`）、`select`/`lock` `0.0s`、`report` `6.004s`。

## 选模、锁定、重复性与脱机复算

- **折内验证选模**：Fold A 冻结 `GRU=0.001`、`LSTM=0.003`、`EvolveGCN-H=0.01`；Fold B 冻结 `GRU=0.003`、`LSTM=0.003`、`EvolveGCN-H=0.003`。全部 6 条 10 轮样本从断点无缝续跑至目标轮数，其余 38 条一次完成，零中断、零 `NaN`/`Inf`。
- **两折统一锁定**：`lock.json`（SHA-256 `114d1a4422276197a58bbd1f82f74beb8f60be4528b5cf1e048b1f207c5b0f49`）核验全部 6 块选模、44 条有限轨迹、18 对 `a/b` 验证重复全部通过（归一化 MAE 差与最大绝对预测差均为 `0.0`），`eval_unlocked=true`。非阻断学习诊断显示 5/6 块 `learning_ready=true`，`A:GRU` 为 `false`（末段 `320→400` 仅 1/3 seed `≤ 1%`）。
- **报告与复算**：`report/report.json`（SHA-256 `7268637dfb421710c27e18f6d2db5812be01196ad4db2874fbd101fdc309f685`）对齐校验 `P01-T007` A/B 折全部通过；`eval` 阶段 18 对 `a/b` 重复归一化 MAE 差与最大绝对预测差均为 `0.0`；纯 NumPy 脱机 `recompute` 通过（`passed=true`、`max_abs_diff=0.0`、`tolerance=1e-12`、`source_parquet_touched=false`、`model_refit=false`）。

## 主要结果与分析入口

- **证据角色**：`development_backtest`（开发时间回测，不替代主测试期 `2023-07..12`，无外部图收益结论）。
- **跨期判定摘要**（主参照 `LastValue`）：仅 **`LSTM`** 两折跨 seed 平均 `eval` MAE 收益均为正（Fold A `+0.94%`、Fold B `+14.56%`，均值 `+7.75%`），但 Fold A 平均 RMSE 恶化 `+1.98%`（超 `1%` 约束）；`GRU` 一负一正（`-1.34%` / `+6.64%`）；`EvolveGCN-H` 仅自环两折均负且高离散（`-99.84%` / `-21.58%`）。
- 完整逐 seed 明细、跨 seed 统计、排名变化、活跃度分组、学习诊断与主切分历史对照见 [T013 跨折分析报告](../../analyses/p02-t013-r0-backtest-20261219-01/report.md)。

## 保存状态与限制

本运行目录位于本地工作区（`mutable`），完整 `trajectories/`、`report/arrays.npz`、`lock.json`、`ledger.json` 等产物受 `.gitignore` 规则保留在本机；尚未提交、未推送、未封存，异地备份未核验。保存状态以[归档索引](../../archives/index.md#p02-t013-r0-两折时间回测2026-12-19)为准。
