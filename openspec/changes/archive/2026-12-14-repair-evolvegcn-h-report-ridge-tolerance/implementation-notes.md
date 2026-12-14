# Implementation Notes

- Change: repair-evolvegcn-h-report-ridge-tolerance
- Schema: spec-driven
- Store: local
- Implementation roots: `D:\benchmark\benchmark\evolvegcn_h_comparison`
- Updated: 2026-12-14T13:19:00+08:00
- Implementation revision: `c2045e6` (dirty worktree: 包含研究侧在先状态的 `DELEGATION.md`、`research/phases/P02/plan.md`、`research/state.md`、`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/` 与 `research/runs/p02-t008-region-*`；本变更仅新增修改 `benchmark/evolvegcn_h_comparison/data.py`、`benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 及 `openspec/changes/repair-evolvegcn-h-report-ridge-tolerance/`)
- Progress: 6/6 tasks complete; all implementation, regression tests, and isolation checks finished

## Implementation Map

| Task / requirement / scenario | Code and tests | Decisions / context |
| ----------------------------- | -------------- | ------------------- |
| 1.1 & Req `Isolated four-window test reporting and saved-only checks`（容差修复） | `benchmark/evolvegcn_h_comparison/data.py` (`evaluate_report_baselines`, L442) | 将 `np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0)` 改为 `np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`，保留 `protocol.ProtocolError("SharedRidge test target layout does not match ReportArrays")` 报错路径 |
| 1.2 死代码清理 | `benchmark/evolvegcn_h_comparison/data.py` (`evaluate_report_baselines`, 末尾) | 删除原第 450–453 行不可达的重复 `return` 语句，保留单一返回路径 |
| 2.1 & 2.2 & 新增 Scenarios（大计数值往返与错位拒绝） | `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` (`test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection`) | 构造 `(0, 1, 2) x 4` 多上下文 12 节点合成数据，包含确定触发 `float64` 标准化/反标准化往返 `1-ULP`（`3.637978807091713e-12 > 1e-12`）误差的 `~1.8e4` 量级整数计数序列；正向断言 `evaluate_report_baselines` 返回有效 `LastValue`/`SharedRidge`，反向断言窗口倒序、节点倒序与单元素 `+1.0` 篡改均抛出 `ProtocolError` |
| 3.1 & 3.2 回归与隔离检查 | `D:\venvs\benchmark-t008\Scripts\python.exe`、`git status --short`、`git diff --stat` | 确认全套 18 项测试通过，且未触碰科学协议、绑定 JSON、历史 `r0` 报告、已落盘 `region` 目录、`DELEGATION.md` 或 `research/` 下任何文件 |

## Checks Run

| Command | Working directory / setup | Result / evidence | Run time or revision |
| ------- | ------------------------- | ----------------- | -------------------- |
| `python -m unittest benchmark.evolvegcn_h_comparison.tests.test_data_graph_and_modes.DataGraphAndModesTests.test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection -v` | `D:\benchmark`（系统 Python 3.14，纯 NumPy/适配器用例） | PASS (`Ran 1 test in 0.003s -> OK`)；显式验证 `1e-12 < max_abs_err < 1e-9` 且 3 种错位布局均被拦截 | `c2045e6` + 本次改动 |
| `D:\venvs\benchmark-t008\Scripts\python.exe -m unittest discover -s benchmark/evolvegcn_h_comparison/tests -v` | `D:\benchmark`（项目 venv `D:\venvs\benchmark-t008`，含 PyArrow/PyTorch/CUDA） | PASS (`Ran 18 tests in 748.553s -> OK`，0 skipped，0 failures，0 errors；含 `test_cuda_smoke` 与发布数据集/图校验） | `c2045e6` + 本次改动 |
| `git status --short` & `git diff --stat` & `git diff -- benchmark/` | `D:\benchmark` | 源码与测试仅修改 `benchmark/evolvegcn_h_comparison/data.py`（`+1/-5`）与 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py`（`+80`）；研究目录与历史产物保持在先状态未新增改动 | `c2045e6` + 本次改动 |

## Verification Reminders

- 项目虚拟环境位于 `D:\venvs\benchmark-t008\Scripts\python.exe`（系统默认 `python` 缺少 `pyarrow`，会导致 Parquet 相关测试报 `ImportError`；且沙箱下直接执行 `D:\venvs\benchmark-t008\Scripts\python.exe` 会遇到目录访问拒绝，独立验证若运行测试需使用该项目 venv）。
- 真实发布数据 `region` / `r1` 上的 `python -m benchmark.evolvegcn_h_comparison report` 未在本次软件修复 `apply` 中执行（依工作边界约束，不触发任何真实正式实验运行，也不修改已落盘 `region` 运行目录）；`test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection` 在合成多上下文大计数序列上确定复现了同量级 `3.64e-12` ULP 往返误差。
- 工作区内存在研究侧在先未提交改动（`DELEGATION.md`、`research/phases/P02/plan.md`、`research/state.md`、`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/`、`research/runs/p02-t008-region-*`），独立验证做差异比对时应区分这些在先文件与本次变更文件。
