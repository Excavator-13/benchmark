# Implementation Verification

- Change: `extend-effective-temporal-lstm-t008`
- Schema: `spec-driven`
- Verdict: PASS
- Verified at: `2026-12-10T19:05:50+08:00`
- Implementation roots: `D:\benchmark`
- Verified revision: `c9469144686115e56fa411191cb6fad7f1553d41`（dirty working tree：仅含 `benchmark/multivariate_time_series/temporal/` 9 个文件、`benchmark/multivariate_time_series/tests/` 2 个测试文件、`openspec/changes/extend-effective-temporal-lstm-t008/tasks.md` 的已追踪改动，以及 apply 产出的 `implementation-notes.md`；`DELEGATION.md`、`research/` 与其余源码均未修改）

## Summary

独立核验确认 `extend-effective-temporal-lstm-t008` 的规划工件、参数化 `v6` (`P2-effective-training-L6-H3-v6-t008-lstm`) `LSTM` 实现、独立 `T008` 账本与批次隔离、同条件 continuation/cohort/诊断/saved-only 复算规则、opt-in CUDA 执行与 RNG 恢复、以及对既有 `v1..v5` 与 `T006` 行为的兼容性均满足 `specs/recurrent-forecasting-entry/spec.md` 与 `design.md` 要求，OpenSpec 严格校验通过，判定 `PASS`。

非阻塞残留说明：
1. **既有 Windows 符号链接测试权限限制（`WinError 1314`）**：全量时序测试（237 项）中有 234 项通过、3 项既有测试报错，全部位于测试夹具调用 `Path.symlink_to(..., target_is_directory=True)` 处（`test_temporal_cli.py:263`、`test_temporal_artifacts_checks.py:74`、`test_temporal_repairs.py:115`），因非管理员/未启用开发者模式的 Windows Shell 缺少 `SeCreateSymbolicLinkPrivilege` 触发。独立源码审阅确认上述 3 项测试及底层 `artifacts.check_development_namespace`、`checks.reject_destination` 均未在本变更中被修改，且该测试直接传入真实路径的前置断言均已执行通过，不影响本变更任一强制需求或场景。
2. **真机可用内存约束**：`T008LedgerCliTests` 中针对首次正式 `preflight` 建账本测试通过 `mock.patch.object(resources, "resource_availability", ...)` 隔离宿主机瞬时空闲内存波动；真实正式 `preflight` 仍按协议强制要求可用内存 `>= 6 GiB`。
3. **软件就绪边界**：本次 `PASS` 仅代表软件实现与测试就绪，不触发真实 `r0/count/LSTM` 正式实验、不创建真实 `research/reports/p02-t008-execution-20261210-01/ledger.json`，且未修改 `DELEGATION.md` 或 `research/` 下的任何研究文件。

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| ------------- | ---------------------------------------------- |
| `D:\benchmark`（`git-tracked-and-unignored`，排除 `scratch/**` 与 `openspec/changes/archive/**`） | `verification-state.json` SHA-256: `997e12cceb797b34dcce00518015b33dbc54db8a91618f4eef7436f09056a428`（共 2745 个文件；Git `HEAD` `c9469144686115e56fa411191cb6fad7f1553d41` + 本变更工作区改动） |

- `verification-state.json` 路径：`openspec/changes/extend-effective-temporal-lstm-t008/verification-state.json`
- 快照捕获命令：
  `D:\venvs\benchmark-t008\Scripts\python.exe d:\benchmark\.agents\skills\openspec-e13-verify-change\scripts\verification_snapshot.py capture --root d:\benchmark --exclude 'scratch/**' --exclude 'openspec/changes/archive/**' --output <snapshot.json>`
- 前后快照比对命令：
  `D:\venvs\benchmark-t008\Scripts\python.exe d:\benchmark\.agents\skills\openspec-e13-verify-change\scripts\verification_snapshot.py compare <before-state.json> <after-state.json>` -> 返回 `{"changed": false, "roots": []}`（exit 0），确认验证期间被追踪源码、测试、规范与研究区均未发生非预期变更。
- 排除说明：`scratch/**`（含测试临时目录 `scratch/temporal-test-tmp`）与 `openspec/changes/archive/**`（已归档历史变更）不属于本变更的实现/规划输入，故予以排除；工作流文件（`implementation-notes.md`、`verification.md`、`verification-state.json`）由快照脚本自动排除。
- 核验范围说明：因不存在先前的独立 `verification-state.json` 基线，本次执行**全量首次核验**（独立审阅全部 `git diff` 与关键模块源码、完整复核所有规格需求/场景、并独立重新执行全部静态检查、专项新增测试与完整时序回归套件，未直接复用 `implementation-notes.md` 的自述测试结果）。

## Apply Handoff Review

- Handoff 文件：`openspec/changes/extend-effective-temporal-lstm-t008/implementation-notes.md`（存在，标识变更 `extend-effective-temporal-lstm-t008`、基准提交 `c946914`，与磁盘当前工作区文件清单一致，未发现过时或错配信息）。
- Verification Reminders 独立处置：
  1. **Reminder 1（Windows 符号链接权限限制 `WinError 1314`）**：**confirmed with evidence（非回归环境限制）**。独立运行全量时序测试复现该 3 项 `ERROR`（`test_temporal_cli.py:263`、`test_temporal_artifacts_checks.py:74`、`test_temporal_repairs.py:115`），并独立审阅源码与 `git status` 确认此 3 项测试及 `artifacts.py`/`checks.py` 均未修改，报错仅源于非管理员 Windows 环境无法创建目录符号链接，不影响本变更强制需求。
  2. **Reminder 2（`D:\venvs\benchmark-t008\Scripts\python.exe` 沙箱外执行与环境变量设置）**：**confirmed with evidence**。核验期间均在 `BypassSandbox: true` 下配置 `PYTHONPATH='d:\benchmark;d:\benchmark\benchmark\multivariate_time_series\tests'` 与 `TEMP/TMP='d:\benchmark\scratch\temporal-test-tmp'` 独立完成所有命令执行。
  3. **Reminder 3（本机可用内存波动与 `T008LedgerCliTests` mock 隔离）**：**confirmed with evidence**。审阅 `test_temporal_cli.py:850-861` 确认仅在验证首个正式 `preflight` 建账本路径时 mock 了 `resources.resource_availability` 以排除宿主机瞬时内存波动，账本创建、路径校验、`ledger_id` 锁定与双向隔离均真实执行；正式运行仍保留真实 `>= 6 GiB` 门控。
  4. **Reminder 4（重点核验 `T008ParametricLstmTests`、`T008LedgerCliTests`、绑定哈希与研究区未改动）**：**confirmed with evidence**。已全部通过独立执行与只读核查验证。

## Checks

| Command or inspection | Result | Notes |
| --------------------- | ------ | ----- |
| `openspec status --change "extend-effective-temporal-lstm-t008" --json` & `openspec instructions apply --change "extend-effective-temporal-lstm-t008" --json` | Passed (exit 0) | `isComplete: true`, `progress: 17/17` |
| `openspec validate "extend-effective-temporal-lstm-t008" --type change --strict --json --no-interactive` | Passed (exit 0) | `valid: true`, `issues: []` |
| `git status --short` & `git status --short -- DELEGATION.md research/ ...` | Passed (exit 0) | `DELEGATION.md`、`research/`（含 `protocol-v6-t008-lstm.binding.json`）、`artifacts.py`、`checks.py`、`model.py`、`engine.py` 均无任何修改；`research/reports/p02-t008-execution-20261210-01` 不存在（`False`） |
| `D:\venvs\benchmark-t008\Scripts\python.exe -c "... protocol.require_finalized_parametric_protocol(p.scientific_version, p.protocol_identity()) ..."` | Passed (exit 0) | `t008-r0-lstm-v6-cuda.json` 解析并通过 `protocol-v6-t008-lstm.binding.json` 与 5 份有序祖先文档哈希校验（`binding_ok: True`） |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m compileall -q benchmark/multivariate_time_series/temporal` | Passed (exit 0) | 所有时序模块字节码编译通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -c "import torch; ..."` | Passed (exit 0) | `torch: 2.4.0+cu121`, `cuda_available: True`, `device: NVIDIA GeForce RTX 4060 Laptop GPU` |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_plan.T008ParametricLstmTests test_temporal_cli.T008LedgerCliTests -v` | Passed (**6/6 OK**, 161.914s) | 含在 RTX 4060 CUDA 上实际执行 `test_v6_lstm_cuda_smoke_and_rng_recovery`（未 skip） |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest discover -s benchmark/multivariate_time_series/tests -p "test_effective_temporal_training.py" -v` | Passed (**7/7 OK**, 43.808s) | 公开入口与开发链路回归全通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_plan test_temporal_selection_diagnostics test_temporal_resources_recovery test_temporal_stage_rules -v` | Passed (**109/109 OK**, 421.292s) | 计划、选择诊断、资源恢复与阶段规则回归全通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_data test_temporal_engine test_temporal_report test_temporal_stage_limits -v` | Passed (**41/41 OK**, 203.013s) | 数据、引擎、报告与阶段限额回归全通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_region_flow -v` | Passed (**23/23 OK**, 198.343s) | D045 `region` 流程与成本投射回归全通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_cli test_temporal_artifacts_checks -v` | 40/42 OK, 2 ERROR (474.556s) | 2 项报错均为既有目录符号链接别名测试的 Windows `WinError 1314`；其余 40 项（含 `T008LedgerCliTests` 与全部 CLI/saved-only 校验）全通过 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_repairs -v` | 21/22 OK, 1 ERROR (98.850s) | 唯一报错为 `test_diagnose_writes_one_report_and_keeps_all_inputs_identical` 第 115 行的 Windows `WinError 1314`；其余 21 项全通过 |
| 源码与 `git diff` 独立审查（`protocol.py`、`plan.py`、`resources.py`、`cli.py`、`runner.py`、`diagnostics.py`、`selection.py`、`checkpoints.py`、`recovery.py`、`checks.py`、`model.py`、`engine.py`、`stages.py`） | Passed | 确认 `is_parametric_version`、`PARAMETRIC_PROFILE_MODELS`、`require_formal_ledger`/`require_formal_budget`、CLI `--model` 默认 `"GRU"` 与 `v6` 强制检查、跨版本隔离及未改模块边界一致 |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| ---------------------- | -------- | ------ |
| **ADDED** `Parameterized T008 LSTM plans` — Scenario: `Research v6 LSTM plan resolves and freezes` | `protocol.py` (`PARAMETRIC_LSTM_SCIENTIFIC_VERSION`, `P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS`)、`plan.py`、`model.py` (`LSTM(1,32)+Linear(32,3)`, 取输出 `h`)；`T008ParametricLstmTests.test_v6_research_plan_resolves_and_validates_binding` 与 Python 直接加载校验 `research/phases/P02/t008-r0-lstm-v6-cuda.json`（均 PASS） | PASS |
| **ADDED** `Parameterized T008 LSTM plans` — Scenario: `Out-of-scope or malformed v6 plan is rejected` | `plan.py:218-240`；`T008ParametricLstmTests.test_v6_plan_rejects_invalid_scope_and_tampered_binding`（覆盖 `GRU`、`r2`、`value`、越界学习率、epoch `199`/`1201`、缺少 `10`/缺少 `tail_start_epoch`、`tail_start_epoch > floor(0.8*epochs)` 及 `LSTM`-in-`v5`，PASS） | PASS |
| **ADDED** `Parameterized T008 LSTM plans` — Scenario: `Tampered binding or ancestor document fails preflight` | `protocol.py:358-402` (`require_finalized_parametric_protocol`)、`plan.py:464-468`；`T008ParametricLstmTests.test_v6_plan_rejects_invalid_scope_and_tampered_binding`（篡改绑定或 `v6` 文档均抛 `ProtocolError`，PASS） | PASS |
| **ADDED** `Parameterized T008 LSTM plans` — Scenario: `Observed LSTM parameter count mismatches 4579` | `protocol.py` (`PARAMETER_COUNTS["LSTM"] == 4579`)、`model.py:121-134`、`engine.py`；`T008ParametricLstmTests.test_v6_lstm_parameter_count_ab_diagnostics_and_saved_only_recompute`（验证实测 `4579` 且 mock 失配 `3459` 时 `engine.Trajectory` 报错拒绝，PASS） | PASS |
| **ADDED** `Parameterized T008 LSTM plans` — Scenario: `V5 evidence is supplied to a v6 operation` | `plan.py:602-607` (`verify_plan_binding`)、`diagnostics.py`、`selection.py`、`recovery.py`、`runner.py`；`T008ParametricLstmTests.test_v6_lstm_parameter_count_ab_diagnostics_and_saved_only_recompute` 与 `test_v6_continuation_and_cross_version_rejection`（PASS） | PASS |
| **ADDED** `T008 work uses an independent cumulative ledger` — Scenario: `First formal v6 preflight initializes the T008 ledger` | `resources.py:1488-1625` (`T008_BATCH_ID`, `T008_LEDGER_PATH`, `require_t008_ledger`, `account_stage`)、`cli.py:648`；`T008LedgerCliTests.test_v6_formal_preflight_creates_t008_ledger_and_isolates_t006`（PASS） | PASS |
| **ADDED** `T008 work uses an independent cumulative ledger` — Scenario: `Cross-ledger usage between T006 and T008 is rejected` | `resources.py:1529-1580` (`require_t008_ledger`, `require_t008_budget`, `require_formal_ledger`, `require_formal_budget`)、`runner.py:447,1652`、`cli.py:400-427,1289-1295`；`T008LedgerCliTests.test_v6_formal_preflight_creates_t008_ledger_and_isolates_t006`（双向拒绝及替换 `T008` 账本后 `ledger_id` 失效均 PASS） | PASS |
| **ADDED** `V6 inherits v5 continuation, cohort, diagnostics and recompute rules` — Scenario: `V6 completed trajectory extends to a higher target epoch` | `recovery.py:67`、`runner.py:485-545,897`；`T008ParametricLstmTests.test_v6_continuation_and_cross_version_rejection`（`200 -> 400` 延续与连续 400 轮验证 MSE 相等、父目录消化不变且记 continuation lineage，PASS） | PASS |
| **ADDED** `V6 inherits v5 continuation, cohort, diagnostics and recompute rules` — Scenario: `Cross-version continuation or mixed v5/v6 cohort is rejected` | `recovery.py`、`selection.py:164,249`、`diagnostics.py:130,966`、`checks.py`；`T008ParametricLstmTests.test_v6_continuation_and_cross_version_rejection`（`v6->v5`、`v5->v6` continuation 及 selection/diagnostics 混用均被拒，PASS） | PASS |
| **ADDED** `V6 inherits v5 continuation, cohort, diagnostics and recompute rules` — Scenario: `V6 test access requires full readiness and supports saved-only recompute` | `runner.py:1604-1657`、`checks.py:455-667`；`T008ParametricLstmTests.test_v6_lstm_parameter_count_ab_diagnostics_and_saved_only_recompute`（未通过诊断门前 `run_report` 拒绝；全门通过后生成四窗口报告并由 `checks.run_recompute` saved-only 复算通过，PASS） | PASS |
| **ADDED** `Historical profiles and T006 evidence remain unchanged` — Scenario: `Existing v1-v5 profile or T006 artifact is exercised` | `protocol.py`、`resources.py:1482-1525` (`T006_BATCH_ID`/`T006_LEDGER_ID`/`T006_LEDGER_PATH`)、`cli.py:60`（`--model` 默认 `"GRU"`）；`test_temporal_plan`、`test_temporal_region_flow`、`test_temporal_cli`、`test_temporal_artifacts_checks`、`test_temporal_resources_recovery`、`test_temporal_stage_rules` 等既有 `v1..v5` 与 `T006` 回归全通过 | PASS |
| **MODIFIED** `V5 supports opt-in CUDA with a bound execution environment` — Scenarios: `A compatible CUDA device is explicitly selected`, `CUDA is unavailable or incompatible`, `A CUDA run resumes in its original environment`, `Saved evidence has an incompatible execution identity`, `Legacy CPU execution or evidence is used` | `protocol.py:582-586`、`runner.py:1174-1180`、`model.py:57-93,163-184`；`T008ParametricLstmTests.test_v6_lstm_cuda_smoke_and_rng_recovery`（在 RTX 4060 上实测确定性 CUDA `float32` 拟合、第 3 轮中断后 CUDA RNG 恢复与预测一致、以及 `cuda->cpu` 切换被拒，PASS）；`test_temporal_cli.CliContractTests`（`test_cuda_preflight_requires_v5_plan`、`test_cuda_preflight_pass_requires_a_working_kernel`、`test_resume_inherits_cuda_device_and_refuses_explicit_cpu`，PASS） | PASS |
| Scope & Non-goals boundary（`proposal.md` / `design.md`） | `git status --short -- DELEGATION.md research/` 为空；`t008_reports_exists: False`；未修改数值定义、未执行正式实验、未触碰 `DELEGATION.md` 与 `research/` | PASS |
