# Tasks

## 1. 协议与计划扩展

- [x] 1.1 在 `benchmark/multivariate_time_series/temporal/protocol.py` 新增 `PARAMETRIC_LSTM_SCIENTIFIC_VERSION`、`P02_PARAMETRIC_LSTM_PROTOCOL_PATH`、`P02_PARAMETRIC_LSTM_BINDING_PATH`、`P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS`（`v6` -> `v5` -> `v3` -> `v2` -> `v1`），并将其加入 `SCIENTIFIC_VERSIONS` 与 `PROFILE_DOCUMENTS`。
- [x] 1.2 在 `protocol.py` 新增 `PARAMETRIC_PROFILE_MODELS`、`PARAMETRIC_SCIENTIFIC_VERSIONS`、`is_parametric_version()` 及 `require_finalized_parametric_protocol(scientific_version, identity)`，保留 `require_finalized_parametric_gru_protocol()` 作为向后兼容封装，并放开 CUDA 准入至已解析的 `v5`/`v6` 参数化计划。
- [x] 1.3 在 `benchmark/multivariate_time_series/temporal/plan.py` 扩展 `ExperimentPlan.validate`、`tier_fit_limit` 与 `require_formal_region_plan`（及关联门控），按 `PARAMETRIC_PROFILE_MODELS` 校验 `v5`=`GRU` 与 `v6`=`LSTM`、允许粒度/学习率/目标 epoch/诊断点与末段起点，并要求研究冻结绑定，同时保持 `v1..v4` 不变。

## 2. 独立 T008 账本与隔离

- [x] 2.1 在 `benchmark/multivariate_time_series/temporal/resources.py` 新增 `T008_BATCH_ID = "p02-t008-lstm-v6-20261210-01"`、`T008_LEDGER_PATH`（`research/reports/p02-t008-execution-20261210-01/ledger.json`）、`require_t008_ledger(path, batch_id, *, allow_create=False)` 与 `require_t008_budget(budget)`，支持首次正式 `v6` `preflight` 创建账本并锁定 `ledger_id`，同时保持 `T006` 常量与逻辑完全不变。
- [x] 2.2 在 `resources.py` 新增版本分派函数 `require_formal_ledger(...)` 与 `require_formal_budget(...)`，并在 `account_stage`、`runner.py` 与 `cli.py` 中接入分派逻辑，拒绝 `v6` 使用 `T006` 账本及 `v5`/`v4` 使用 `T008` 账本。

## 3. 执行路径与公开 CLI 泛化

- [x] 3.1 泛化 `runner.py`、`cli.py`、`diagnostics.py`、`selection.py`、`checkpoints.py`、`recovery.py` 与 `checks.py` 中的 `v5` 专属分支，统一通过 `is_parametric_version` 与 `PARAMETRIC_PROFILE_MODELS` 校验模型、参数量（`LSTM` 为 `4,579`）、同条件 continuation、cohort 一致性、诊断门、saved-only `recompute` 与 CUDA 设备/环境绑定。
- [x] 3.2 在 `cli.py` 保持 `--model` 默认 `"GRU"`，要求正式 `v6` 命令（除未指定 `--model` 而从父运行继承的 `resume` 外）显式传入 `--model LSTM` 并在冲突时提前拒绝，且未显式覆盖账本参数时默认解析到 `T008` 账本与批次。
- [x] 3.3 禁止跨越 `v5` 与 `v6` 的父子 continuation，禁止在 selection 或 `a/b` readiness cohort 中混合 `v5` 与 `v6` 证据，并保留 `v5` 既有报错语义以兼容历史测试。

## 4. 回归与新增测试覆盖

- [x] 4.1 在 `benchmark/multivariate_time_series/tests/test_temporal_plan.py` 与 `test_temporal_cli.py` 中新增测试：验证研究侧 `t008-r0-lstm-v6-cuda.json` 解析与 `v6` 绑定校验、越界计划/篡改绑定/跨版本模型（`GRU`-in-`v6` 与 `LSTM`-in-`v5`）拒绝。
- [x] 4.2 新增合成 `v6` `LSTM` 拟合测试，验证实测参数量 `4,579` 记录、RMS 缩放、梯度裁剪、`a/b` 重复、诊断与四窗口 saved-only `recompute`。
- [x] 4.3 新增 `v6` 同条件 continuation（`200 -> 400` 与连续 400 轮等价）测试，以及跨版本（`v5` <-> `v6`）continuation 与混合 `v5`/`v6` cohort 拒绝测试。
- [x] 4.4 新增 `T008` 独立账本测试（使用 monkeypatch 临时账本路径）：验证首次正式 `v6` `preflight` 创建账本并绑定 `ledger_id`、`T006` 与 `T008` 账本互相拒绝、以及 `v6` 显式 `--model LSTM` 校验与 `resume` 继承行为。
- [x] 4.5 新增 `v6` `LSTM` CUDA 冒烟测试（无 CUDA 时 skip）：验证确定性 `float32` 前向/反向、checkpoint 与 CUDA RNG 状态恢复及恢复后预测一致性。
- [x] 4.6 确认现有 `v1..v5` 与 `T006` 回归测试全部保持兼容。

## 5. 全面验证与交付准备

- [x] 5.1 运行 `python -m compileall -q benchmark/multivariate_time_series/temporal` 与定向 `unittest` 用例。
- [x] 5.2 使用 `D:\venvs\benchmark-t008\Scripts\python.exe` 在本机 RTX 4060 CUDA 环境下完整运行 `python -m unittest discover -s benchmark/multivariate_time_series/tests -p "test_temporal*.py"` 与 `test_effective_temporal_training.py`。
- [x] 5.3 在 `openspec/changes/extend-effective-temporal-lstm-t008/implementation-notes.md` 持久化实现与验证记录，供后续独立 `openspec-e13-verify-change` 核查（不得修改 `DELEGATION.md` 或 `research/`）。
