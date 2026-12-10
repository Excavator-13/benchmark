## ADDED Requirements

### Requirement: Parameterized T008 LSTM plans
The staged entry SHALL support frozen `P2-effective-training-L6-H3-v6-t008-lstm` (`v6`) `count/LSTM` plans for `r0`, `region`, and `r1`. 计划 SHALL 绑定允许的学习率非空子集 `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`、目标 `epochs`（200 至 1200 的整数）、诊断点（须包含 `10`、`tail_start_epoch` 与 `target_epoch`）、末段起点（`tail_start_epoch <= floor(0.8 * target_epoch)`）、研究冻结绑定 `research/phases/P02/protocol-v6-t008-lstm.binding.json` 及其有序祖先文档链（`protocol-v6-t008-lstm.md`、`protocol-v5-parametric-gru.md`、`protocol-v3.md`、`protocol-v2.md`、`protocol.md`）与规范化 plan snapshot/hash。`LSTM` 模型 SHALL 为单层单向 `LSTM(1, 32)` 接共享 `Linear(32, 3)`，每个节点与窗口的 `(h, c)` 均从零开始，仅取最后输出隐状态 `h` 送入输出头，且运行时实测参数量 MUST 等于 `4,579`。

#### Scenario: Research v6 LSTM plan resolves and freezes
- **WHEN** 正式或开发请求加载 `research/phases/P02/t008-r0-lstm-v6-cuda.json`（`r0`/`count`/`LSTM`、候选 `[0.001, 0.003]`、`400` 轮、诊断点 `[10, 50, 100, 200, 300, 320, 400]`、末段 `320..400`）
- **THEN** 入口 SHALL 解析并冻结其规范化 plan snapshot 与 `sha256` 身份，并通过 `v6` 协议文档链与绑定校验

#### Scenario: Out-of-scope or malformed v6 plan is rejected
- **WHEN** `v6` 计划声明了 `GRU` 或其他非 `LSTM` 模型、非 `count` 模式、非 `r0/region/r1` 粒度、越界学习率、不在 `200..1200` 内的目标 epoch、缺少 `10` 或 `tail_start_epoch` 的诊断点，或 `tail_start_epoch > floor(0.8 * target_epoch)`
- **THEN** 入口 SHALL 在预留输出目录或启动训练 worker 之前拒绝该计划并保持既有证据完整

#### Scenario: Tampered binding or ancestor document fails preflight
- **WHEN** `protocol-v6-t008-lstm.binding.json` 缺失、内容偏离允许范围，或绑定链中的任一协议文档（`v6`、`v5`、`v3`、`v2`、`v1`）内容发生变化
- **THEN** 正式 `preflight`、拟合、恢复或诊断入口 SHALL 明确拒绝该版本不匹配，不得发布完整证据

#### Scenario: Observed LSTM parameter count mismatches 4579
- **WHEN** `v6` 模型构建或恢复后的实测可训练参数量不等于 `4,579`
- **THEN** 入口 SHALL 在执行训练前报错拒绝并中止运行

#### Scenario: V5 evidence is supplied to a v6 operation
- **WHEN** 将 `v5` (`P2-effective-training-L6-H3-v5-parametric-gru`) 的已保存证据传入 `v6` 的 `select`、`diagnose`、`report`、`recompute` 或 `resume`
- **THEN** 入口 SHALL 因 `scientific_version` / 协议谱系不匹配而拒绝，且不修改原证据

### Requirement: T008 work uses an independent cumulative ledger
正式 `v6` (`P2-effective-training-L6-H3-v6-t008-lstm`) 运行 SHALL 使用代码绑定的独立 T008 批次与累计账本：`batch_id` 为 `p02-t008-lstm-v6-20261210-01`，账本路径为 `research/reports/p02-t008-execution-20261210-01/ledger.json`。首次正式 `preflight` SHALL 创建该账本并生成唯一的 `ledger_id`，此后所有正式阶段（`fit`、`resume`、`select`、`diagnose`、`stage`、`report`、`recompute`）SHALL 校验保存证据中的 `budget.path`、`budget.batch_id` 与 `budget.ledger_id` 与当前 T008 账本完全一致。入口 SHALL 禁止 `v6` 使用 `T006` 账本，并禁止 `v5` 或历史正式 `region` 运行使用 `T008` 账本。累计有效墙钟上限（12 小时）、单次拟合上限（60 分钟）、10 轮成本样本上限（15 分钟）、可用内存下限（6 GiB）、RSS 停止线（8 GiB）、盘空闲下限（5 GiB）与监控间隔（<= 5 秒）SHALL 保持不变。

#### Scenario: First formal v6 preflight initializes the T008 ledger
- **WHEN** T008 账本文件尚不存在时执行首次 `v6` 正式 `preflight`
- **THEN** 入口 SHALL 在 `research/reports/p02-t008-execution-20261210-01/ledger.json` 创建 `batch_id` 为 `p02-t008-lstm-v6-20261210-01` 的账本，写入非空 `ledger_id` 并记录本次 preflight 成本，同时不触碰 `T006` 账本

#### Scenario: Cross-ledger usage between T006 and T008 is rejected
- **WHEN** `v6` 正式请求显式传入 `T006` 账本或 `p02-t006-effective-20261108-01` 批次，或 `v5` 正式请求传入 `T008` 账本或 `p02-t008-lstm-v6-20261210-01` 批次，或已保存证据的 `budget.ledger_id` 与当前 T008 账本不一致
- **THEN** 入口 SHALL 在预留输出目录或读取测试标签之前拒绝该请求

### Requirement: V6 inherits v5 continuation, cohort, diagnostics and recompute rules
`v6` (`P2-effective-training-L6-H3-v6-t008-lstm`) 运行 SHALL 继承 `v5` 的训练期统一 RMS 缩放、全模型梯度裁剪（`max_norm=1.0`）、同条件父子延续（continuation）、cohort 一致性校验、学习有效性门、末段稳定性门、`a/b` 独立重复门、测试窗口隔离以及四窗口 saved-only `recompute` 规则。入口 SHALL 拒绝跨越 `v5` 与 `v6` 的延续，并拒绝在同一个选择或 `a/b` readiness cohort 中混合 `v5` 与 `v6`、不同账本或不同执行设备环境的证据。

#### Scenario: V6 completed trajectory extends to a higher target epoch
- **WHEN** 一个 `v6` `LSTM` 父运行在相同数据、切分、seed、学习率、设备、协议与 T008 账本条件下完成较低目标 epoch（例如 200），并显式请求延续到更高的允许目标 epoch（例如 400）
- **THEN** 子运行 SHALL 从父运行最后完整 epoch 的模型、优化器、RNG、历史与最佳检查点状态恢复，继承同一 T008 账本与执行身份，不覆盖父运行且继续按剩余工作计费

#### Scenario: Cross-version continuation or mixed v5/v6 cohort is rejected
- **WHEN** 尝试将 `v5` 父运行延续为 `v6` 子运行（或相反），或选择/readiness 队列混入 `v5` 与 `v6` 候选或 `a/b` 重复
- **THEN** 入口 SHALL 在预留子目录或访问测试窗口之前明确拒绝

#### Scenario: V6 test access requires full readiness and supports saved-only recompute
- **WHEN** `v6` `r0`/`region`/`r1` 队列未全部满足学习有效性、末段稳定性与 `a/b` 重复门时请求 `report`
- **THEN** 入口 SHALL 拒绝读取测试标签；仅当全部门控通过后，正式 `report` 才可生成四窗口测试结果并可通过 `recompute` 仅凭已保存数组独立复算

### Requirement: Historical profiles and T006 evidence remain unchanged
既有 `v1..v5` 协议绑定、默认 `--model GRU` CLI 行为、`T006` 账本常量（`T006_BATCH_ID`、`T006_LEDGER_ID`、`T006_LEDGER_PATH`）以及历史已保存工件的格式与校验语义 SHALL 保持完全不变。

#### Scenario: Existing v1-v5 profile or T006 artifact is exercised
- **WHEN** 调用既有的 `v3` `r0/GRU`、`v4` `region/GRU`、`v5` `r0/region/r1 GRU` 计划或读取历史 `T006` 证据
- **THEN** 入口 SHALL 保留原有身份校验、CLI 默认值、`T006` 账本强制逻辑与报告结果，不要求或重标为 `v6` 或 `T008`

## MODIFIED Requirements

### Requirement: V5 supports opt-in CUDA with a bound execution environment
The entry SHALL default to CPU and allow explicit CUDA execution only for a resolved v5 GRU or v6 LSTM parametric plan. CUDA execution SHALL use deterministic float32, a usable-device preflight, and device and library provenance. A new CUDA block SHALL use fresh run identities and cost samples within the original ledger budget. Recovery, selection, readiness and device-bound reporting SHALL require compatible execution identities.

#### Scenario: A compatible CUDA device is explicitly selected
- **WHEN** a new v5/v6 fit requests CUDA and an actual CUDA operation succeeds in preflight
- **THEN** the fit initializes from its registered seed on the selected device, records the CUDA device and PyTorch/CUDA build, and trains in float32 under the existing cost, resource and validation gates

#### Scenario: CUDA is unavailable or incompatible
- **WHEN** a v5/v6 request selects CUDA and the installed build cannot execute a CUDA operation on the selected device
- **THEN** preflight reports the device failure before output reservation or worker launch

#### Scenario: A CUDA run resumes in its original environment
- **WHEN** a CUDA child inherits or explicitly selects its parent's device in a matching environment
- **THEN** recovery restores the parent model, optimizer and selected-device RNG state and retains the run and ledger lineage

#### Scenario: Saved evidence has an incompatible execution identity
- **WHEN** a resume overrides the parent device, a recovered or report device environment differs from the recorded fit, or selection or a/b readiness mixes CPU and CUDA evidence or incompatible CUDA environments
- **THEN** the operation rejects that mismatch before fitting or reading test observations and preserves the saved evidence

#### Scenario: Legacy CPU execution or evidence is used
- **WHEN** a historical profile is invoked, with or without an explicit device, or a historical CPU artifact is read
- **THEN** CPU remains the historical execution device, explicit CUDA is rejected for that profile, and saved evidence retains its CPU identity and compatibility
