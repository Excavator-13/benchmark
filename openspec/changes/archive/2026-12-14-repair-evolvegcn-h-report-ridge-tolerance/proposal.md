## Why

`python -m benchmark.evolvegcn_h_comparison report` 在 `region`（及后续 `r1`）粒度上执行报告阶段时报错退出：`SharedRidge test target layout does not match ReportArrays`（`exit_code: 2`）。根因在于 `benchmark/evolvegcn_h_comparison/data.py` 第 442–445 行的 `evaluate_report_baselines` 在校验 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 与 `targets` 的一致性时使用了纯绝对容差 `np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0)`；在 `float64` 逐节点标准化再反标准化往返中，约 `17,849–17,981` 量级的计数值在 1–2 ULP 舍入下会产生约 `3.64e-12` 的绝对误差（相对误差约 `2e-16`：`region` 有 4 项超 `1e-12`，`r1` 有 5 项超 `1e-12`），导致合法往返被误判为布局不匹配；同时同函数第 450–453 行还遗留了一段不可达的重复 `return` 死代码。

## What Changes

- 修改 `benchmark/evolvegcn_h_comparison/data.py` 中的 `evaluate_report_baselines`，将测试目标布局一致性校验改为同时包含合理相对容差与绝对容差的检查（`np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`），在容忍大计数值 `float64` 往返 ULP 舍入误差的同时保持对真实布局错位或数值不一致的严格拒绝。
- 清理 `benchmark/evolvegcn_h_comparison/data.py` 中 `evaluate_report_baselines` 第 450–453 行不可达的重复 `return` 死代码。
- 在 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 中补充大计数值（`~1.8e4` 量级及多上下文布局）的 `evaluate_report_baselines` 往返一致性回归测试与真实布局错位拒绝回归测试。

## Capabilities

### New Capabilities
<!-- 本次变更不引入新的能力 -->

### Modified Capabilities
- `t008-evolvegcn-h-comparison`: 修订隔离四窗口测试报告基线计算中的 `SharedRidge` 往返布局一致性校验容差规则，使其采用相对与绝对组合容差（`rtol=1e-12, atol=1e-12`）并继续严格拒绝真实错位布局。

## Impact

- **受影响代码与测试**：仅修改 `benchmark/evolvegcn_h_comparison/data.py` 与 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py`。`benchmark/evolvegcn_h_comparison/report.py` 第 100 行对该函数的调用签名与返回结构保持不变。
- **隔离与非侵入约束**：严格不修改任何科学协议文档、冻结绑定 JSON、历史 `r0` 报告、已落盘的 `region` 拟合/诊断运行目录、`DELEGATION.md` 或 `research/` 下任何文件；仅完成软件修复与独立验证归档。
