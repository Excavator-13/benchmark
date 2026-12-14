# 技术设计：扩展纯时序参数化正式域以支持 P02-T008 LSTM 协议族

## Context

当前 `benchmark/multivariate_time_series/temporal/` 的底层模型实现已包含部分 `LSTM` 支撑，但参数化正式域（formal scope）及账本强制逻辑仍将 `v5` (`GRU`) 与 `T006` 写死。经代码核查确认以下事实：

- `model.py` 已支持 `LSTM`（`nn.LSTM`、隐状态 `hidden_sequence` 仅取输出隐状态 `h_n` 而非 cell state `c_n`、支持 CPU/CUDA 确定性训练及 RNG 状态保存恢复）。
- `protocol.PARAMETER_COUNTS["LSTM"]` 已定义为 `4579`。
- `v5` 分支以 `scientific_version == protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION` 硬编码在以下位置：`protocol.py:534`、`plan.py:218/238/307/462`、`cli.py:678-693/757/779/1182`、`runner.py:58-61/508/544/594/895/1173-1213`、`diagnostics.py:130/966/1224-1236`、`selection.py:164/249/308`、`checkpoints.py:150`、`recovery.py:67`。
- `T006` 账本硬编码位置：`resources.py:1482-1503` 与 `1515-1562`、`runner.py:444-453` 与 `1643`、`cli.py:390-408`。

研究侧已冻结 `P2-effective-training-L6-H3-v6-t008-lstm` 协议（`research/phases/P02/protocol-v6-t008-lstm.md`）、绑定文件（`research/phases/P02/protocol-v6-t008-lstm.binding.json`）及首批 `r0/count/LSTM` 400 轮计划（`research/phases/P02/t008-r0-lstm-v6-cuda.json`），且本机已就绪 `D:\venvs\benchmark-t008`（Python 3.11.9、PyTorch `2.4.0+cu121`、`NVIDIA GeForce RTX 4060 Laptop GPU`）。

## Goals / Non-Goals

**Goals:**

- 在 `protocol.py` 与 `plan.py` 中注册 `P2-effective-training-L6-H3-v6-t008-lstm` 参数化 `LSTM` profile 与研究冻结绑定校验，支持 `r0`/`region`/`r1`、`count`、`LSTM`、学习率 `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}` 子集及 `200..1200` epoch 计划。
- 泛化 `plan`/`runner`/`cli`/`diagnostics`/`selection`/`checkpoints`/`recovery`/`checks` 中的所有 `v5` 专属分支为参数化协议族分派，确保 `LSTM` 参数量 `4,579` 校验、RMS 缩放、梯度裁剪、`a/b` 重复、诊断、同条件 continuation、四窗口 saved-only `recompute` 与 opt-in CUDA 对 `v5` (`GRU`) 和 `v6` (`LSTM`) 均按对应绑定模型生效。
- 在 `resources.py`、`cli.py` 与 `runner.py` 中实现独立的 `T008` 账本常量绑定与防交叉隔离机制。
- 保持 `v1..v5` 既有协议、默认行为与 `P02-T006` 历史运行与账本语义完全不变。

**Non-Goals:**

- 修改模型结构、RMS 缩放公式、Adam 超参、梯度裁剪阈值、损失函数、诊断门槛或资源/成本停止线。
- 允许 `v5` 与 `v6` 之间进行父子延续或混合 cohort。
- 修改 `DELEGATION.md` 或 `research/` 下的任何研究文件，或在本软件变更中启动正式 `r0/count/LSTM` 实验。
- 实现 `EvolveGCN-H` 对照逻辑（留待 `add-t008-evolvegcn-h-comparison`）。

## Decisions

### 1. 协议常量与参数化 Profile 注册表（`protocol.py`）

- 新增常量：
  - `PARAMETRIC_LSTM_SCIENTIFIC_VERSION = "P2-effective-training-L6-H3-v6-t008-lstm"`
  - `P02_PARAMETRIC_LSTM_PROTOCOL_PATH = p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v6-t008-lstm.md"`
  - `P02_PARAMETRIC_LSTM_BINDING_PATH = P02_PARAMETRIC_LSTM_PROTOCOL_PATH.with_suffix(".binding.json")`
  - `P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS = (("research/phases/P02/protocol-v6-t008-lstm.md", P02_PARAMETRIC_LSTM_PROTOCOL_PATH), ("research/phases/P02/protocol-v5-parametric-gru.md", P02_PARAMETRIC_GRU_PROTOCOL_PATH), *P02_PROTOCOL_DOCUMENTS)`
- 更新 `SCIENTIFIC_VERSIONS` 与 `PROFILE_DOCUMENTS`，纳入 `PARAMETRIC_LSTM_SCIENTIFIC_VERSION`。
- 新增参数化注册表与辅助函数：
  - `PARAMETRIC_PROFILE_MODELS = {PARAMETRIC_GRU_SCIENTIFIC_VERSION: "GRU", PARAMETRIC_LSTM_SCIENTIFIC_VERSION: "LSTM"}`
  - `PARAMETRIC_SCIENTIFIC_VERSIONS = tuple(PARAMETRIC_PROFILE_MODELS)`
  - `def is_parametric_version(scientific_version: Any) -> bool`
  - `def require_finalized_parametric_protocol(scientific_version: str, identity: Mapping[str, Any]) -> None`：按 `scientific_version` 读取对应的绑定路径（`v5` 或 `v6`）、文档链、允许模型（`"GRU"` 或 `"LSTM"`）、允许粒度 `["r0", "region", "r1"]`、`"count"`、学习率集合、`target_epochs` 范围 `200..1200` 与 `"same-condition-parent-linked"`，校验完整一致。原 `require_finalized_parametric_gru_protocol(identity)` 保留为向后兼容 wrapper。
- **替代方案与理由**：未选择把 `v5` 的 `model` 放宽为 `("GRU", "LSTM")`，因为科研协议将 `v5` 严格冻结为 `GRU`、将 `v6` 严格冻结为 `LSTM`；以 `PARAMETRIC_PROFILE_MODELS` 显式映射可保证版本与模型一一对应且互不污染。

### 2. 泛化参数化执行路径与兼容性保护

- 将上述列出的 `protocol.py:534`、`plan.py:218/238/307/462`、`cli.py:678-693/757/779/1182`、`runner.py:58-61/508/544/594/895/1173-1213`、`diagnostics.py:130/966/1224-1236`、`selection.py:164/249/308`、`checkpoints.py:150`、`recovery.py:67` 中的 `== protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION` 判断统一改为基于 `protocol.is_parametric_version(...)` 与 `PARAMETRIC_PROFILE_MODELS[version]` 的分派校验。
- 模型校验：计划层 `ExperimentPlan.validate` 对参数化版本强制 `self.model == protocol.PARAMETRIC_PROFILE_MODELS[version]`，保证 `v5` 只收 `GRU`、`v6` 只收 `LSTM`。运行层 `engine` 与 `runner` 保持核对 `parameter_count == protocol.PARAMETER_COUNTS[config.model]`（`LSTM` 为 `4579`）。
- CUDA 准入：`protocol.py:534` 与 `runner.py:1173` 等处放开为“仅允许已解析的参数化 `v5` (`GRU`) 或 `v6` (`LSTM`) 计划启用 CUDA”。
- 报错文案兼容性：凡既有 `v5` 测试可能断言原始文案的错误路径，保留等价的 `v5` 原有错误信息或按版本输出参数化错误信息，确保既有 `v5` 与 `v1..v4` 回归测试零破坏。

### 3. 独立 T008 账本绑定与跨任务隔离（`resources.py`、`cli.py`、`runner.py`）

- 在 `resources.py` 中保持 `T006_BATCH_ID`、`T006_LEDGER_ID`、`T006_LEDGER_PATH`、`require_t006_ledger`、`require_t006_budget` 不变，并新增：
  - `T008_BATCH_ID = "p02-t008-lstm-v6-20261210-01"`
  - `T008_LEDGER_PATH = protocol.p01.REPO_ROOT / "research" / "reports" / "p02-t008-execution-20261210-01" / "ledger.json"`
  - `require_t008_ledger(path: Path, batch_id: str, *, allow_create: bool = False) -> Ledger`：强制 `path` 解析为 `T008_LEDGER_PATH` 且 `batch_id == T008_BATCH_ID`。若账本尚未存在且 `allow_create=True`（仅限首次正式 `v6` `preflight`），则通过 `Ledger(path, batch_id=batch_id, require_existing=False)` 创建新账本并由 `uuid.uuid4().hex` 生成 `ledger_id`（不在代码里硬编码 `ledger_id`）；若已存在或 `allow_create=False`，则 `require_existing=True` 并验证账本内部 `batch_id` 与结构合法。
  - `require_t008_budget(budget: Mapping[str, Any]) -> None`：验证 `budget["path"]` 指向 `T008_LEDGER_PATH`、`budget["batch_id"] == T008_BATCH_ID`，且若 `T008_LEDGER_PATH` 已存在则 `budget["ledger_id"]` 必须匹配当前账本的 `ledger_id`（防止删改或替换账本）。
  - 版本分派函数 `require_formal_ledger(plan, path, batch_id, *, allow_create=False)` 与 `require_formal_budget(scientific_version, budget)`：`v4`/`v5` 走 `T006`，`v6` 走 `T008`。
- `account_stage`（`resources.py:1515-1562`）、`runner.py:444-453` 与 `1643` 以及 `cli.py:390-408` 改用分派函数，从而避免 `v6` 误入 `T006` 或 `v5`/`v4` 误入 `T008`。
- **替代方案与理由**：此前考虑过仅由命令行显式传入 `--ledger`/`--batch-id` 而不固定路径常量；最终采用代码固定 `T008_BATCH_ID` 与 `T008_LEDGER_PATH` 常量（首次正式 preflight 动态生成 `ledger_id`），与 `T006` 同等强度的防篡改与防分账规避保障一致。

### 4. CLI 模型与账本解析策略（`cli.py`）

- `--model` 参数默认值保持 `"GRU"`，不改变任何已有脚本或 `v1..v5` 测试的默认调用行为。
- 正式 `v6` 命令（如 `preflight`、`fit`、`diagnose`、`select`、`stage`、`report`、`recompute`、`compare`）必须显式传入 `--model LSTM`（或对于由父运行恢复的 `resume` 命令不传 `--model` 时从父运行配置继承 `LSTM`）；若传入 `--model` 与 `v6` 计划要求的 `LSTM` 冲突（包括未传 `--model` 而取默认 `"GRU"`），在保留输出目录或启动训练前明确报错拒绝。
- 当未显式覆盖 `--ledger`/`--batch-id` 且解析的正式计划为 `v6` 时，CLI 默认使用 `T008_LEDGER_PATH` 与 `T008_BATCH_ID`；若调用方显式传了 `T006` 路径或 `T006` batch，由 `require_formal_ledger` 拒绝。

### 5. 验证策略

- 使用合成数据夹具、临时输出目录、通过 monkeypatch 隔离的临时账本路径（替换 `resources.T008_LEDGER_PATH`）与临时协议绑定副本完成全部测试，不向真实 `research/reports/` 写入正式实验账本或运行数据。
- 在本机 `D:\venvs\benchmark-t008\Scripts\python.exe` 与 `NVIDIA GeForce RTX 4060 Laptop GPU` 上执行 `v6` `LSTM` CUDA 确定性前向/反向、checkpoint 与 CUDA RNG 状态恢复及预测一致性冒烟验证，同时保留无 CUDA 环境下的 `skip` 保护。

## Risks / Trade-offs

- [Risk] `v5` 与 `v6` 证据交叉污染（例如误用 `v5` 父运行延续出 `v6` 子运行，或在 selection/a-b cohort 中混用 `GRU` 与 `LSTM` 工件） → Mitigation：在 `plan`、`recovery`、`selection`、`diagnostics`、`checks` 与 `checkpoints` 中均绑定并比对 `scientific_version`、`model` 与 `cohort_identity`，确保仅同版本、同模型、同账本、同设备环境的候选可组合。
- [Risk] 新建或替换独立账本以规避 12 小时累计墙钟上限 → Mitigation：代码层固定 `T008_BATCH_ID` 与 `T008_LEDGER_PATH` 常量，仅允许首次正式 `preflight` 创建账本，此后所有操作强制核对 `ledger_id` 一致性且拒绝非绑定账本。
- [Risk] CUDA 上 `LSTM` 的确定性行为或 cuBLAS workspace 配置缺失导致复现偏差或运行时异常 → Mitigation：沿用 `model.py` 中 `set_determinism(..., device="cuda")` 对 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、关闭 TF32、`torch.use_deterministic_algorithms(True)` 及 `float32` 约束，并在本机 RTX 4060 上实测 `LSTM` 前向/反向、checkpoint 恢复与预测一致。
- [Risk] 泛化 `v5` 错误提示文案导致既有回归测试对异常文本的精确断言失败 → Mitigation：逐一检查 `test_temporal_*.py` 断言，对 `v5` 保留兼容错误语义，必要时按 `scientific_version` 分支输出。
