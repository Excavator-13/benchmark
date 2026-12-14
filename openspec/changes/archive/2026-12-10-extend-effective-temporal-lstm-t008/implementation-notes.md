# Implementation Notes

- Change: `extend-effective-temporal-lstm-t008`
- Schema: `spec-driven`
- Store: `local`
- Implementation roots: `D:\benchmark`
- Updated: `2026-12-10T18:35:00+08:00`
- Implementation revision: `c946914`（dirty working tree：仅修改 `benchmark/multivariate_time_series/temporal/` 9 个模块、`benchmark/multivariate_time_series/tests/` 2 个测试文件及本变更目录；未触碰 `DELEGATION.md` 与 `research/`）
- Progress: `17/17 tasks complete`（apply 阶段完成，待独立 `openspec-e13-verify-change` 核验后归档）

## Implementation Map

| Task / requirement / scenario | Code and tests | Decisions / context |
| ----------------------------- | -------------- | ------------------- |
| Tasks 1.1–1.2 / `Parameterized T008 LSTM plans` & `V5 supports opt-in CUDA with a bound execution environment` | `benchmark/multivariate_time_series/temporal/protocol.py` (`PARAMETRIC_LSTM_SCIENTIFIC_VERSION`, `P02_PARAMETRIC_LSTM_PROTOCOL_PATH`, `P02_PARAMETRIC_LSTM_BINDING_PATH`, `P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS`, `PARAMETRIC_PROFILE_MODELS`, `PARAMETRIC_SCIENTIFIC_VERSIONS`, `is_parametric_version`, `parametric_model_for`, `require_finalized_parametric_protocol`, `FitConfig.validate`) | 注册 `v6` 协议版本与有序 5 文档祖先链（`v6 -> v5 -> v3 -> v2 -> v1`）；以 `PARAMETRIC_PROFILE_MODELS` 严格隔离 `v5=GRU` 与 `v6=LSTM`；CUDA 错误提示保留 `"resolved v5 parametric GRU plan"` 子串以兼容既有 CLI 测试。 |
| Task 1.3 / `Parameterized T008 LSTM plans` | `benchmark/multivariate_time_series/temporal/plan.py` (`ExperimentPlan.validate`, `tier_fit_limit`, `require_formal_region_plan`); `benchmark/multivariate_time_series/tests/test_temporal_plan.py` (`T008ParametricLstmTests.test_v6_research_plan_resolves_and_validates_binding`, `test_v6_plan_rejects_invalid_scope_and_tampered_binding`) | `v6` 限定 `r0`/`region`/`r1`、`count`、`LSTM`、allowlist 学习率、epochs `200..1200`、诊断点含 `10` 与 `tail_start_epoch` 且 `tail_start_epoch <= floor(0.8 * target_epoch)`；`require_formal_region_plan` 校验 `protocol-v6-t008-lstm.binding.json`。 |
| Tasks 2.1–2.2 / `T008 work uses an independent cumulative ledger` | `benchmark/multivariate_time_series/temporal/resources.py` (`T008_BATCH_ID`, `T008_LEDGER_PATH`, `formal_ledger_path`, `formal_batch_id`, `require_t008_ledger`, `require_t008_budget`, `require_formal_ledger`, `require_formal_budget`, `account_stage`); `runner.py`; `cli.py`; `test_temporal_cli.py` (`T008LedgerCliTests`) | 代码固定 `T008_BATCH_ID = "p02-t008-lstm-v6-20261210-01"` 与 `T008_LEDGER_PATH = research/reports/p02-t008-execution-20261210-01/ledger.json`；仅首次正式 `v6` `preflight`（且参数合法）时创建账本并生成 `ledger_id`；`T006` 常量及逻辑保持不变且与 `T008` 双向隔离。 |
| Tasks 3.1–3.3 / `V6 inherits v5 continuation, cohort, diagnostics and recompute rules` & `Historical profiles and T006 evidence remain unchanged` | `runner.py`, `cli.py`, `diagnostics.py`, `selection.py`, `checkpoints.py`, `recovery.py`, `checks.py` (`v5_cohort_identity`); `test_temporal_plan.py` (`test_v6_lstm_parameter_count_ab_diagnostics_and_saved_only_recompute`, `test_v6_continuation_and_cross_version_rejection`, `test_v6_lstm_cuda_smoke_and_rng_recovery`) | 泛化所有 `v5` 分支至 `is_parametric_version`；`cli.py` 保持 `--model` 默认 `"GRU"`，要求正式 `v6` 非 `resume` 命令显式 `--model LSTM`（`resume` 省略 `--model` 时从父运行继承，冲突则拒绝）；跨 `v5`/`v6` continuation 与混合 cohort 在加载与选择门控层拒绝；实测 `LSTM` 参数量 `4,579` 与 CUDA RNG 恢复在 RTX 4060 上验证通过。 |
| Tasks 4.1–4.6, 5.1–5.3 / 全量回归与交接 | `test_temporal_plan.py`, `test_temporal_cli.py`, `tasks.md`, `implementation-notes.md` | 全部 17 项任务已勾选完成，未执行正式实验或修改研究状态。 |

## Checks Run

| Command | Working directory / setup | Result / evidence | Run time or revision |
| ------- | ------------------------- | ----------------- | -------------------- |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m compileall -q benchmark/multivariate_time_series/temporal` | `D:\benchmark`, `PYTHONPATH=d:\benchmark`, `BypassSandbox=true` | Passed (exit 0) | 2026-12-10 (`c946914` + edits) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_plan.T008ParametricLstmTests.test_v6_lstm_parameter_count_ab_diagnostics_and_saved_only_recompute -v` | `D:\benchmark`, `PYTHONPATH=d:\benchmark;d:\benchmark\benchmark\multivariate_time_series\tests`, `TEMP/TMP=d:\benchmark\scratch\temporal-test-tmp` | Passed (1/1 OK, 111.864s); 校验 `parameter_count == 4579`, `matches_protocol_architecture == True`, RMS, 梯度裁剪, `a/b` compare, `diagnose`, 四窗口 `report`, saved-only `recompute` | 2026-12-10 (`c946914` + edits) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest test_temporal_plan.T008ParametricLstmTests test_temporal_cli.T008LedgerCliTests -v` (含 CUDA 冒烟与前 5/6) | 同上 + `RTX 4060 Laptop GPU` (`torch 2.4.0+cu121`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) | 5/6 在汇总次通过（含 `test_v6_lstm_cuda_smoke_and_rng_recovery`、`test_v6_continuation_and_cross_version_rejection`、`test_v6_formal_preflight_creates_t008_ledger_and_isolates_t006` 等），第 6 项修复 `masks.npz` 后在上一行单跑与下方全量套件中均通过 | 2026-12-10 (`c946914` + edits) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest discover -s benchmark/multivariate_time_series/tests -p "test_temporal*.py" -v` | 同上 | 237 tests ran in 2323.959s: **234 OK**, **3 ERROR**（全部为 Windows 非管理员 `os.symlink` 缺少权限 `OSError: [WinError 1314]`：`test_development_output_inside_formal_namespace_is_rejected`, `test_development_output_alias_into_formal_namespace_is_rejected`, `test_diagnose_writes_one_report_and_keeps_all_inputs_identical`；所有新增 `T008ParametricLstmTests` 与 `T008LedgerCliTests` 及全部 `v1..v5` 逻辑回归均通过） | 2026-12-10 (`c946914` + edits) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest discover -s benchmark/multivariate_time_series/tests -p "test_effective_temporal_training.py" -v` | 同上 | Passed (7/7 OK, 41.430s) | 2026-12-10 (`c946914` + edits) |

## Verification Reminders

1. **Windows 符号链接权限限制（`WinError 1314`）**：本机非管理员/未开启开发者模式的 Windows Shell 中，`os.symlink` 会触发 `OSError: [WinError 1314]`，导致 3 条既有符号链接别名测试（`test_development_output_inside_formal_namespace_is_rejected`、`test_development_output_alias_into_formal_namespace_is_rejected`、`test_diagnose_writes_one_report_and_keeps_all_inputs_identical`）无法在非提权环境运行；建议独立 verify 时重点关注并单独核查此项是否仅为宿主机权限限制（非本变更引入回归），可辅以提权或审阅该 3 条测试源码确认。
2. **`D:\venvs\benchmark-t008\Scripts\python.exe` 需在沙箱外执行**：由于该虚拟环境位于工作区之外，命令行调用时需 `BypassSandbox: true` 并设置 `PYTHONPATH='d:\benchmark;d:\benchmark\benchmark\multivariate_time_series\tests'`；建议将 `TEMP`/`TMP` 指向 `d:\benchmark\scratch\temporal-test-tmp`。
3. **本机可用内存波动**：在非 mock 场景跑真机 `formal preflight` 时，若宿主机当前空闲内存 < 6 GiB（测试期间实测曾为 ~2.56 GiB），真实 `resource_availability` 会报内存不足（`T008LedgerCliTests` 中已使用 `mock.patch.object(resources, "resource_availability", ...)` 隔离此环境波动）。
4. **验证范围重点**：请独立核验 `T008ParametricLstmTests`（含 `RTX 4060` CUDA `LSTM` 前向/反向与 RNG 恢复）、`T008LedgerCliTests`（含首次 formal `preflight` 建账本与 `T006`/`T008` 双向隔离）、`protocol-v6-t008-lstm.binding.json` 哈希校验，以及确认 `DELEGATION.md` 与 `research/` 未被修改。
