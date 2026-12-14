# Implementation Verification

- Change: repair-evolvegcn-h-report-ridge-tolerance
- Schema: spec-driven
- Verdict: PASS
- Verified at: 2026-12-14T13:27:30+08:00
- Implementation roots: `D:\benchmark\benchmark\evolvegcn_h_comparison`
- Verified revision: 基线 `HEAD` 提交 `c2045e6`（dirty worktree：包含研究侧在先状态 `DELEGATION.md`、`research/phases/P02/plan.md`、`research/state.md`、`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/` 与 `research/runs/p02-t008-region-*`；本变更范围改动限定于 `benchmark/evolvegcn_h_comparison/data.py`、`benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 与 `openspec/changes/repair-evolvegcn-h-report-ridge-tolerance/`）

## Summary

经本轮独立代码审查、OpenSpec 严格结构校验、编译检查、4 个核心与端到端单元测试模块（17 项用例，296.750s 全部通过）以及针对发布数据集 `region`（16,345 节点）与 `r1`（32,690 节点）的只读内存探针验证，变更 `repair-evolvegcn-h-report-ridge-tolerance` 完全满足修订后的 `t008-evolvegcn-h-comparison` 规范、`proposal.md` 范围与 `design.md` 约束。`evaluate_report_baselines` 已将布局一致性检查由纯绝对容差更新为 `np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)` 并清除了末尾不可达的重复 `return` 死代码；对 `region` 实测超 `1e-12` 的 4 项（最大值 `3.637978807091713e-12`，相对误差 `~2.04e-16–2.20e-16`）与 `r1` 实测超 `1e-12` 的 5 项（最大值 `3.637978807091713e-12`，相对误差 `~1.84e-16–2.02e-16`）均可正常通过，同时真实错位布局仍继续抛出 `ProtocolError("SharedRidge test target layout does not match ReportArrays")`。

非阻塞范围说明：
- 本变更仅涉及纯 NumPy / `float64` 数值容差校验与死代码清理，未触及 PyTorch/PyG 模型结构或 CUDA 训练循环，因此本轮独立验证运行了覆盖协议、数据/图、模型/引擎及端到端报告流程的 4 个非 CUDA 测试模块（17 项），未重跑耗时的 `test_cuda_smoke`（该用例在 `apply` 阶段全量测试中已报告通过）。

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| ------------- | ---------------------------------------------- |
| 仓储与变更受控快照（`verification-state.json`） | `sha256: 0459052ffd28b71a5179d89ab5ce51417cfa632c437e285a8cdbab2012651686`（共 `1007` 个文件） |

- 捕获命令（验证前后一致，`changed: false`）：
  `python "d:\benchmark\.agents\skills\openspec-e13-verify-change\scripts\verification_snapshot.py" capture --root "d:\benchmark" --exclude "scratch/**" --exclude "**/__pycache__/**" --exclude "**/*.pyc" --exclude "dataset/**" --exclude "experiments_archive/**" --exclude "research/runs/**" --exclude "research/reports/**" --output "<temp_before_or_after.json>"`
- 比对命令：`verification_snapshot.py compare verify_before.json verify_after.json` -> `{"changed": false, "roots": []}`（退出码 `0`）。
- 范围与排除依据：此前 `verification-state.json` 不存在，本次建立首个独立基线；排除 `scratch/**`、`__pycache__`、`*.pyc`、`dataset/**`、`experiments_archive/**`、`research/runs/**` 与 `research/reports/**`，完整覆盖全部源码、测试、OpenSpec 产物及核心仓储记录。本轮未复用 `apply` 阶段的单元测试结果作为验收依据，全部相关行为均已由本轮独立重新执行验证。

## Apply Handoff Review

经核对 [implementation-notes.md](file:///d:/benchmark/openspec/changes/repair-evolvegcn-h-report-ridge-tolerance/implementation-notes.md)，其变更名（`repair-evolvegcn-h-report-ridge-tolerance`）、基线提交（`c2045e6`）及文件映射与磁盘一致；逐条提醒核验如下：

| Reminder | Disposition | Independent Evidence / Notes |
| -------- | ----------- | ---------------------------- |
| 1. 需使用包含 `pyarrow`/`torch` 的项目虚拟环境 `D:\venvs\benchmark-t008\Scripts\python.exe` 执行测试 | **Confirmed with evidence** | 本轮使用 `D:\venvs\benchmark-t008\Scripts\python.exe` 独立完成编译、17 项核心单元测试与发布数据只读探针（均退出码 `0`）。 |
| 2. 未在真实正式运行目录上触发 `report` 执行，改由合成大计数测试覆盖 `> 1e-12` ULP 误差与错位拒绝 | **Confirmed with evidence** | 独立审查 [test_data_graph_and_modes.py](file:///d:/benchmark/benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py#L132-L209) 确认合成用例确定触发 `1e-12 < max_abs_err < 1e-9` 并验证 3 种错位拒绝；本轮另追加只读内存探针直接实测发布 `region` 与 `r1` 数据均通过且错位被拒，未触碰已落盘 `region` 运行目录。 |
| 3. 工作区含研究侧在先未提交改动，核对变更范围时需与本次改动区分 | **Confirmed with evidence** | 核查 `git status --short` 与 `git diff --stat -- benchmark/`，本次仅修改 `benchmark/evolvegcn_h_comparison/data.py`（`+1/-5`）与 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py`（`+80`），研究侧在先状态与历史产物未被本变更改动。 |

## Checks

| Command or inspection | Result | Notes |
| --------------------- | ------ | ----- |
| `openspec validate "repair-evolvegcn-h-report-ridge-tolerance" --type change --strict --json --no-interactive` | **PASS**（exit `0`，`passed: 1, failed: 0`） | OpenSpec 变更、delta spec 与任务格式严格校验通过 |
| 源码与测试静态审查（[data.py](file:///d:/benchmark/benchmark/evolvegcn_h_comparison/data.py#L421-L449)、[test_data_graph_and_modes.py](file:///d:/benchmark/benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py#L132-L209)） | **PASS** | 确认 L442 已改为 `np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`，重复 `return` 死代码已移除，回归测试真实执行 `fit_shared_ridge_reference` / `build_design` / `inverse_nodes_last` / `evaluate_report_baselines` 且无伪 mock |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m compileall -q benchmark/evolvegcn_h_comparison` & 4 个非 CUDA 核心测试模块（`test_plan_and_protocol`, `test_data_graph_and_modes`, `test_model_and_engine`, `test_staged_flow_and_isolation`） | **PASS**（`Ran 17 tests in 296.750s -> OK`） | 涵盖新增大计数值往返与错位回归用例、发布数据集与发布图断言、阶段门控与离线 `recompute`/`compare` 端到端链路 |
| 发布数据集 `region` 与 `r1` 只读内存探针（`D:\venvs\benchmark-t008\Scripts\python.exe -c ...`） | **PASS**（exit `0`，零文件写入） | 实测旧纯绝对容差下 `region` 有 `4` 项超 `1e-12`（最大 `3.637978807091713e-12`，相对误差 `2.04e-16–2.20e-16`）、`r1` 有 `5` 项超 `1e-12`（最大 `3.637978807091713e-12`，相对误差 `1.84e-16–2.02e-16`）；修复后两者均返回形状 `(4, 16345, 3)` 与 `(4, 32690, 3)` 的有限 `float64` 预测，且 `region` 窗口倒序错位仍抛出 `ProtocolError("SharedRidge test target layout does not match ReportArrays")` |
| `git status --short` & `git diff --stat -- benchmark/` | **PASS** | 确认仅修改 `data.py` 与 `test_data_graph_and_modes.py`，科学协议、绑定 JSON、历史 `r0` 报告、已落盘 `region` 目录、`DELEGATION.md` 与 `research/` 均未受本变更修改 |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| ---------------------- | -------- | ------ |
| `t008-evolvegcn-h-comparison` / `Requirement: Isolated four-window test reporting and saved-only checks`（容差组合检查） | `benchmark/evolvegcn_h_comparison/data.py`（L442）；`test_end_to_end_staged_flow_gates_control_trigger_and_offline_cli`、只读发布数据 `region`/`r1` 探针 | **PASS** |
| `Scenario: Incomplete readiness blocks test access while saved-only recompute succeeds offline` | `test_end_to_end_staged_flow_gates_control_trigger_and_offline_cli`（本轮重跑通过） | **PASS** |
| `Scenario: Large-count SharedRidge target round-trip passes layout verification` | `test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection`（合成 `~1.8e4` 序列实测 `1e-12 < max_abs_err < 1e-9` 且通过）+ `region`/`r1` 只读内存探针 | **PASS** |
| `Scenario: Misaligned SharedRidge target layout is still rejected` | `test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection`（窗口倒序、节点倒序、单元素 `+1.0` 篡改均抛出目标 `ProtocolError`）+ `region` 发布数据错位探针 | **PASS** |
| `Proposal` 死代码清理与隔离非目标约束（清理不可达重复 `return`；不触碰协议、绑定、历史报告、已落盘运行目录、`DELEGATION.md`、`research/`） | `benchmark/evolvegcn_h_comparison/data.py`（L446–L449 单一返回路径）；`git status --short` 与 `git diff --stat -- benchmark/` | **PASS** |
