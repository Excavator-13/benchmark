# 扩展纯时序参数化正式域以支持 P02-T008 LSTM 协议族

## Why

研究决策 D053 与 v6 协议（`research/phases/P02/protocol-v6-t008-lstm.md`、冻结绑定 `research/phases/P02/protocol-v6-t008-lstm.binding.json` 及首批运行计划 `research/phases/P02/t008-r0-lstm-v6-cuda.json`）要求在 `P2-effective-training-L6-H3-v6-t008-lstm` 口径下为 P02-T008 放行正式 `count/LSTM` 运行，用于同条件对比 P02-T006 验收的 `count/GRU` 基线。当前 `benchmark/multivariate_time_series/temporal/` 的参数化 formal scope 仅允许 `P2-effective-training-L6-H3-v5-parametric-gru` 下的 `GRU` 与 `T006` 账本，无法解析、校验、训练或复算 v6 `LSTM` 运行及独立 T008 账本。

## What Changes

- 新增 `P2-effective-training-L6-H3-v6-t008-lstm` 参数化 `LSTM` profile：支持 `r0`/`region`/`r1` 粒度、`count` 模式、`LSTM` 模型、学习率候选 `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}` 非空子集、目标 `epochs` 200–1200、诊断点包含 `10` 与末段起点、且末段起点满足 `tail_start_epoch <= floor(0.8 * target_epoch)`。
- 新增对 v6 研究冻结绑定 `protocol-v6-t008-lstm.binding.json` 及其有序祖先文档链（`protocol-v6-t008-lstm.md` -> `protocol-v5-parametric-gru.md` -> `protocol-v3.md` -> `protocol-v2.md` -> `protocol.md`）的完整性与哈希校验。
- 校验 `LSTM` 运行时实测参数量为 `4,579`（单层单向 `LSTM(1, 32)` + `Linear(32, 3)`，每个节点/窗口 `(h, c)` 从零开始，仅取输出隐状态 `h` 送入输出头）。
- 继承 `v5` 的训练期统一 RMS 缩放、全模型梯度裁剪（`max_norm=1.0`）、`a/b` 独立重复、成本门、诊断门、同配置父子延续（continuation）、四窗口测试隔离与 saved-only `recompute`，以及本机确定性 `float32` CUDA 执行与设备身份绑定（涵盖 `RTX 4060 Laptop GPU`、`D:\venvs\benchmark-t008`）。
- 启用独立的 T008 `batch_id` 与累计账本（`p02-t008-lstm-v6-20261210-01`、`research/reports/p02-t008-execution-20261210-01/ledger.json`），首次正式 `preflight` 创建账本并锁定 `ledger_id`，严格隔离 `T006` 与 `T008` 账本，防止跨任务混用。
- 保持既有 `v1..v5` 协议绑定、CLI 默认行为与 `P02-T006` 历史运行及账本语义完全不变。

## Capabilities

### New Capabilities

（无）

### Modified Capabilities

- `recurrent-forecasting-entry`：扩展参数化 formal scope 与主规格以支持 `P2-effective-training-L6-H3-v6-t008-lstm` 协议族、`4,579` 参数 `LSTM` 模型检验、独立 T008 累计账本与 batch 隔离、以及 `v5`/`v6` 共用的 opt-in CUDA 与同条件延续/复算语义，同时不改变既有 `v1..v5` 与 `T006` 历史行为。

## Impact

- 受影响代码：`benchmark/multivariate_time_series/temporal/` 下 `protocol.py`、`plan.py`、`resources.py`、`cli.py`、`runner.py`、`diagnostics.py`、`selection.py`、`checkpoints.py`、`recovery.py`、`checks.py`（`model.py` 已实现 `LSTM` 与 `4579` 检验逻辑，必要时核对兼容）。
- 受影响测试：`benchmark/multivariate_time_series/tests/test_temporal_plan.py`、`test_temporal_cli.py` 等时序回归套件。
- 受影响规格：`openspec/specs/recurrent-forecasting-entry/spec.md`。

## Non-goals

- 修改数值定义（数据切分、RMS 缩放公式、Adam 超参、梯度裁剪、损失定义、诊断门槛或资源/成本上限）。
- 允许 `v5` 与 `v6` 之间跨版本延续（continuation）或混合 candidate/a-b cohort。
- 在本软件变更中运行正式 `r0/count/LSTM` 实验或修改 `DELEGATION.md` / `research/` 下的研究状态记录。
- 实现 `EvolveGCN-H` 对照（由后续独立变更 `add-t008-evolvegcn-h-comparison` 承接）。
