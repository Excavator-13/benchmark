# Implementation Notes

- Change: add-t008-evolvegcn-h-comparison
- Schema: spec-driven
- Store: local
- Implementation roots: `d:\benchmark\benchmark\evolvegcn_h_comparison`, `d:\benchmark\README.md`, `d:\benchmark\openspec\changes\add-t008-evolvegcn-h-comparison`
- Updated: 2026-12-11
- Implementation revision: 基线 commit `a0a84c3`；工作区中既有的 `DELEGATION.md`、`research/phases/P02/plan.md`、`research/state.md` 及 `research/phases/P02/{protocol-t008-evolvegcn-h.binding.json,t008-*.json}` 为会话开始前既有文件，本变更未对其进行修改；亦未创建真实正式账本或正式运行产物
- Progress: 15/15 tasks complete（已完成全部实现、单元测试、RTX 4060 CUDA 冒烟验证与历史回归对比核查）

## Implementation Map

| Task / Requirement / Scenario | Code and tests | Decisions / context |
| ----------------------------- | -------------- | ------------------- |
| 1.1 协议常量、绑定与格式 v2 产物基础设施 | `benchmark/evolvegcn_h_comparison/__init__.py`, `protocol.py`, `artifacts.py`; `tests/test_plan_and_protocol.py` | 冻结 `P2-t008-evolvegcn-h-L6-H3-v1`、`L6/H3` 切分、27 月 RMS 公式辅助、`scratch/evolvegcn-h-comparison/` 与 `research/runs/` 命名空间保护及 CUDA/PyG/PyG-Temporal 环境与源码快照采集 |
| 1.2 阶段化计划解析与冻结绑定校验 | `benchmark/evolvegcn_h_comparison/plan.py`; `tests/test_plan_and_protocol.py` | 支持省略 `protocol_documents` 时默认补齐 `research/phases/P02/protocol-t008-evolvegcn-h.md`，验证 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json` 及 `protocol-t008-evolvegcn-h.binding.json` |
| 1.3 独立账本、预算门与监控机制 | `benchmark/evolvegcn_h_comparison/resources.py`; `tests/test_staged_flow_and_isolation.py` | 锁定 `p02-t008-evolvegcn-h-v1-20261211-01` (`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json`)，物理隔离并拒绝 `T006` 与 `T008-LSTM` 账本；实现 `WorkerLock`、`Watchdog`、`cost_gate`（900s / 3600s / 1.3x / 43200s / 6 GiB / 8 GiB / 5 GiB / `<= 5s`）与 `budget-debit` |
| 2.1 三粒度需求加载、RMS 与测试隔离 | `benchmark/evolvegcn_h_comparison/data.py`; `tests/test_data_graph_and_modes.py`, `tests/test_model_and_engine.py` | 复用 `p01_data.load_demand(..., allow_r1=True)`、`p01_ridge` 与 `p01_metrics`，校验 `r0`/`region`/`r1` 网格（2335 / 16345 / 32690）及稠密索引，物理隔离 `FitArrays` 与 `ReportArrays` |
| 2.2 发布图校验、固定覆盖掩码与 `real`/`no_edge`/`shuffled` | `benchmark/evolvegcn_h_comparison/graph.py`; `tests/test_data_graph_and_modes.py` | 验证无独立权列、无自环、上下文隔离及发布规模（60804 / 218840 / 200736 边，覆盖 314 / 2185 / 3756 节点）；实现 `dds-v2`（`10*E_ctx` / `500*E_ctx` / `PCG64(SeedSequence([shuffle_seed, *context]))`）三模式执行图与运行目录自包含边/掩码持久化 |
| 3.1 `EvolveGCNH` 模型封装与确定性配置 | `benchmark/evolvegcn_h_comparison/model.py`; `tests/test_model_and_engine.py`, `tests/test_cuda_smoke.py` | 通过 `importlib.util.spec_from_file_location` 安全加载 `benchmark/graph_method/models/evolvegcnh.py`（零改动该目录），校验 `N >= 6`、315 参数量、每次遍历起点 `W=None` 重置，及 CUDA `float32` / 禁 TF32 / `CUBLAS_WORKSPACE_CONFIG=:4096:8` / `use_deterministic_algorithms(True)` |
| 3.2 全序列优化引擎与不可变最佳快照 | `benchmark/evolvegcn_h_comparison/engine.py`; `tests/test_model_and_engine.py` | 每轮顺序遍历 `0..18`（单次梯度裁剪 `max_norm=1.0` + 1 次 Adam 默认更新），`float64` 原始单位验证 MSE 选模（平局保留较早轮），记录 `init`/诊断轮/`best` 固定重评分数与 CUDA 峰值显存 |
| 3.3 原子检查点发布与同条件恢复/升档 | `benchmark/evolvegcn_h_comparison/checkpoints.py`, `recovery.py`; `tests/test_staged_flow_and_isolation.py`, `tests/test_cuda_smoke.py` | 格式 v2 原子检查点（`weights/best.pt` 与 `recovery/last.pt`），绑定 `graph_mode`、`shuffle_seed`、图/覆盖哈希、CPU/CUDA RNG 与继承账本；支持断点续训及 `500 -> 800 -> 1200` continuation |
| 4.1–4.3 选模、门控、触发判据、报告、脱机检查与 CLI | `benchmark/evolvegcn_h_comparison/{selection,diagnostics,stages,report,checks,runner,cli,__main__}.py`, `README.md` | 选模平局偏好小学习率并复用 `0/a`；实施 6 项 `a`-stage 门、`a/b` 重复门（`<= 1e-6`）与验证集 5% `control_trigger`；`learning_ready=true` 解锁四窗口 `report`；`recompute`（`<= 1e-12`）、`compare`、`summarize-shuffled` 零重依赖纯 NumPy 脱机执行；CLI 退出码 `0/1/2/3/4` |
| 5.1–5.4 单元套件、CUDA 冒烟与回归核对 | `benchmark/evolvegcn_h_comparison/tests/{__init__,fixtures,test_plan_and_protocol,test_data_graph_and_modes,test_model_and_engine,test_staged_flow_and_isolation,test_cuda_smoke}.py` | 共 17 项单元与 RTX 4060 CUDA 冒烟测试覆盖全部核心契约与边界，独立验证提醒见下方 |

## Checks Run

| Command | Working directory / setup | Result / evidence | Run time or revision |
| ------- | ------------------------- | ----------------- | -------------------- |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m compileall -q benchmark/evolvegcn_h_comparison` & `D:\venvs\benchmark-t008\Scripts\python.exe -u -m unittest discover -s benchmark/evolvegcn_h_comparison/tests -p "test_*.py" -v` | `d:\benchmark`; `PYTHONPATH=d:\benchmark`, `TEMP=TMP=d:\benchmark\scratch\evolvegcn-test-tmp`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | 退出码 `0`：compileall 无误，`Ran 17 tests in 1788.644s` -> `OK`（0 failures, 0 errors, 0 skipped；含 RTX 4060 CUDA `real`/`no_edge`/`shuffled` 冒烟与 250->500 恢复等价、端到端阶段流、脱机无 `torch`/`pyg`/`pandas` CLI 检查） | 最后一次代码编辑后 (`task-532`, `a0a84c3` 工作区) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -u -m unittest test_temporal_plan.T008ParametricLstmTests test_temporal_cli.T008LedgerCliTests -v` | `d:\benchmark`; `PYTHONPATH=d:\benchmark;d:\benchmark\benchmark\multivariate_time_series\tests` | 退出码 `0`：`Ran 6 tests in 362.072s` -> `OK`（T008-LSTM 与 T006 账本隔离未受影响） | `task-558` (`a0a84c3` 工作区) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -u -m unittest discover -s benchmark/graph_method/tests -p "test_*.py" -v` | `d:\benchmark`; `PYTHONPATH=d:\benchmark` | `Ran 176 tests in 54.146s` -> `FAILED (failures=6, skipped=4)`（166 passed, 4 skipped）：其中 5 项失败来自既有 `DocumentationContractTests` 从 `### 4.4` 截取到 `\n## ` 并包含基线既有 `### 4.5..4.8`（含 `--model` 与 `-B`/`-c`/`-`/`-m`），1 项来自 `test_evolvegcnh.py:80` 在 RTX 4060 默认 TF32 下 CPU vs GPU 精度差 `0.0067 > rtol=1e-4, atol=1e-5`（`benchmark/graph_method/` 本变更未做任何修改） | `task-531` (`a0a84c3` 工作区) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -u -m unittest discover -s benchmark/nograph_baseline/tests -p "test_*.py" -v` | `d:\benchmark`; `PYTHONPATH=d:\benchmark`, `TEMP=TMP=d:\benchmark\scratch\evolvegcn-test-tmp` | `Ran 288 tests in 1401.599s` -> `FAILED (failures=9, errors=3, skipped=3)`（273 passed）：9 项失败全因 `TEMP` 置于主仓库 `.git` 内被外层 Git 识别；3 项错误为 Windows 非管理员无 `os.symlink` 权限（`WinError 1314`） | `task-557` (`a0a84c3` 工作区) |
| `D:\venvs\benchmark-t008\Scripts\python.exe -u -m unittest test_runner_cli.SourceCaptureDeltaTests test_runner_cli.RepairRegressionTests -v` | `d:\benchmark`; `PYTHONPATH=d:\benchmark;d:\benchmark\benchmark\nograph_baseline\tests`，使用系统默认外部 `TEMP` | 退出码 `0`：`Ran 25 tests in 121.747s` -> `OK (skipped=1)`（24 passed, 1 skipped，确认移除仓库内 `TEMP` 后上述 9 项原失败 Git 捕获/恢复测试全部通过） | `task-588` (`a0a84c3` 工作区) |
| `git rev-parse --short HEAD; git status --short; Test-Path "d:\benchmark\research\reports\p02-t008-evolvegcn-h-execution-20261211-01\ledger.json"` | `d:\benchmark` | 基线 `a0a84c3`；受保护源码/数据与 `DELEGATION.md`/`research/` 均无变更；正式账本路径返回 `False` | 全部代码与测试完成后 |

## Verification Reminders

1. 批量长轮次端到端集成测试（`test_end_to_end_staged_flow_gates_control_trigger_and_offline_cli`、`test_select_tie_breaks_to_smaller_learning_rate`）与 CUDA 冒烟测试（`test_cuda_deterministic_modes_peak_memory_and_resume_equivalence`）在测试上下文中 patch 了 `checkpoints.os.fsync` 为 no-op 以避免 ~11,000 次 Windows NTFS 硬件刷盘开销；真实的 `os.fsync` 路径由 `test_atomic_checkpoint_save_and_load_with_real_fsync` 实测覆盖。
2. 正式环境资源检查、账本首次创建与三方账本互斥测试（`test_formal_ledger_creation_and_cross_ledger_isolation`）通过 mock 隔离至临时账本路径，未在真实 `research/reports/` 与 `research/runs/` 写入任何产物。
3. 运行 `benchmark/nograph_baseline/tests` 时请勿将 `TEMP`/`TMP` 指向主 `.git` 仓库内部目录（如 `d:\benchmark\scratch`），否则其内建的无 Git 临时目录测试会向上探测到主仓库 `.git`。
4. 既有 `benchmark/graph_method/tests/test_main.py` 中的 `DocumentationContractTests` 会从 `README.md` 的 `### 4.4` 截取至下一个 `## ` 二级标题；若需要全部 `graph_method` 回归纯通过，可提示后续在单独规范范围内评估是否将 `README.md` 文档章节独立成二级标题（当前保持原 `## 4` 下的 `### 4.9` 与原有 `### 4.5..4.8` 结构不变，且 `benchmark/graph_method/` 保持零修改）。
