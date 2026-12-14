## Context

在 `benchmark/evolvegcn_h_comparison/report.py`（第 99–102 行）执行正式报告阶段时，系统会调用 `fit_shared_ridge_reference` 与 `evaluate_report_baselines` 计算四窗口测试基线预测 `LastValue` 与 `SharedRidge`。`evaluate_report_baselines`（位于 `benchmark/evolvegcn_h_comparison/data.py` 第 421–453 行）通过 `p01_ridge.build_design` 生成标准化后的测试目标 `y_test_std`，再用 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 还原到原始单位，并与 `ReportArrays.test_targets`（形状 `[4, N, 3]`，`float64`）进行布局一致性断言。

当前实现第 442 行使用纯绝对容差 `np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0)`。在 `r0` 粒度上因最大计数相对较小尚未越过 `1e-12`，但在 `region` 与 `r1` 上存在约 `17,849–17,981` 量级的计数值；在 IEEE 754 `float64`（约 `53` 位尾数精度，`1 ULP` 约为 `3.64e-12` 量级）下，逐节点减均值除以标准差再乘标准差加均值的往返会产生 `1–2 ULP` 舍入误差（绝对误差约 `3.64e-12`，相对误差约 `2e-16`：`region` 有 4 项超过 `1e-12`，`r1` 有 5 项超过 `1e-12`），导致 `report` 误报 `SharedRidge test target layout does not match ReportArrays` 并以 `exit_code: 2` 退出。此外，该函数第 450–453 行存在一组完全重复且不可达的 `return` 语句死代码。

## Goals / Non-Goals

**Goals:**
- 修复 `evaluate_report_baselines` 的布局一致性校验容差，使其能够安全容忍大计数值在 `float64` 标准化/反标准化往返中的 ULP 舍入误差，同时对真实的布局错位（节点顺序、窗口顺序或预测步长错位）与数值不一致保持严格拒绝。
- 清理 `evaluate_report_baselines` 末尾不可达的重复 `return` 死代码。
- 在 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 补充大计数值（`~1.8e4` 量级、多上下文布局）的往返一致性与错位拒绝回归测试。

**Non-Goals:**
- 不修改科学协议文档、冻结绑定 JSON、历史 `r0` 报告以及已落盘的 `region` 拟合/诊断运行目录。
- 不更改 `p01_ridge.build_design` 或 `stats.inverse_nodes_last` 的标准化数值实现。
- 不修改 `recompute` 与 `compare` 的指标复算容差（仍保持 `<= 1e-12` 与 `<= 1e-6`）。
- 不触发任何真实正式实验运行，不修改 `DELEGATION.md` 与 `research/` 下任何文件。

## Decisions

1. **容差策略选择：`rtol=1e-12, atol=1e-12`**
   - **依据**：`np.allclose(a, b, rtol=1e-12, atol=1e-12)` 使用判据 `|a - b| <= atol + rtol * |b|`。对于 `~1.8e4` 量级的计数，`rtol=1e-12` 对应的允许偏差约为 `1.8e-8`，相较实际 `1–2 ULP` 误差（`~3.64e-12`）留有约 `5000x` 的数值安全裕度；即使计数继续增长到 `1e6` 以上，相对误差 `~2e-16` 仍远低于 `1e-12`。同时，对于任何真实的整数/非零计数错位（最小差值 `>= 1`，相对误差 `>= 5e-5`）或零值节点的微小错位（由 `atol=1e-12` 覆盖），该检查仍会严格失败并抛出 `ProtocolError("SharedRidge test target layout does not match ReportArrays")`。
   - **替代方案**：仅调大 `atol`（例如 `atol=1e-8, rtol=0.0`）会削弱零值或小值节点的精度校验，且在更高量级计数下仍会再次失效；因此采用 `rtol=1e-12, atol=1e-12` 显著优于纯绝对容差。

2. **清理不可达重复 `return` 死代码**
   - 直接删除 `benchmark/evolvegcn_h_comparison/data.py` 第 450–453 行的重复 `return` 块，保留单一清晰的返回路径，不改变函数输入输出契约。

3. **回归测试设计**
   - 在 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 中新增测试方法，构造包含多个上下文（如 `(0, 1)` 或 `(2, 10)`）且具有 `~1.8e4` 量级大计数（覆盖 `17,849–17,981` 区间并可产生 `> 1e-12` 绝对 `float64` 往返误差）的合成 `DemandDataAdapter`，先通过 `fit_shared_ridge_reference` 拟合得到 `ridge_ref`：
     - 正向验证：对真实 `report_arrays = adapter.report_arrays()`，断言即便存在超过 `1e-12` 的绝对往返 ULP 误差，`evaluate_report_baselines(adapter, report_arrays, ridge_ref)` 仍顺利通过并返回形状为 `(4, N, 3)`、`dtype=float64` 且全有限的 `LastValue` 与 `SharedRidge` 数组。
     - 反向验证：构造布局错位的 `ReportArrays`（例如在节点轴或窗口轴上置换 `test_targets`，以及篡改单个目标值），断言 `evaluate_report_baselines` 仍抛出 `protocol.ProtocolError` 并匹配 `"SharedRidge test target layout does not match ReportArrays"`。

## Risks / Trade-offs

- **[Risk] 合成数据未必每次都恰好在某个具体数值上产生 `> 1e-12` 的 ULP 差** → **Mitigation**: 在回归测试中构造或直接包含 `17,849–17,981` 量级的平滑/波动序列，并可在测试中显式检查或断言存在 `np.max(np.abs(y_test_orig - targets)) > 1e-12`（确保真正命中此前会失败的边界条件）。
- **[Risk] 放宽 `rtol` 是否可能漏掉极微小的数据篡改** → **Mitigation**: `rtol=1e-12` 仅允许 `10^-12` 量级的相对误差，任何真实计数、窗口顺序、节点排序或预测步长错位导致的偏差均高出数个数量级，依然会被可靠拦截。
