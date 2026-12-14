## MODIFIED Requirements

### Requirement: Isolated four-window test reporting and saved-only checks
系统 MUST 在 `fit`、`resume`、`select`、`stage` 与 `diagnose` 阶段物理隔离四窗口测试标签（起点 `24..27`）。仅当 `diagnose` 返回 `learning_ready=true` 且所有 `a/b` 配对与条件绑定（含 `graph_mode` 与 `shuffle_seed`）校验通过后，正式 `report` 才允许构建测试窗口，恢复最佳权重并在 `float64` 原始单位上一次性评估 `24..27` 四窗口（`4*N*3` 元素），输出总体、逐窗口、逐预测步长、27 月活跃度分组、平衡活跃度 MAE、常量/非常量分组、上下文分组、冻结原始源图非自环邻居覆盖分组、负预测比例、单列非负裁剪诊断及相对 `LastValue`/`SharedRidge` 差值，并在运行目录保存自包含数组与清单。在计算测试基线预测时，`evaluate_report_baselines` 校验 `SharedRidge` 逐节点标准化再反标准化往返测试目标 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 与 `ReportArrays.test_targets` 的布局一致性时 MUST 使用同时包含相对容差与绝对容差的检查（`np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`），以容忍大计数值（如 `~1.8e4` 量级）在 `float64` 往返中的 ULP 舍入误差，同时 MUST 对真实的布局错位或数值不一致继续抛出 `ProtocolError`（`SharedRidge test target layout does not match ReportArrays`）予以拒绝。`recompute` 与 `compare` MUST 在禁止源数据读取、禁止图重读且禁止 PyTorch/PyG 模型前向传播的条件下，仅凭已保存数组与元数据复算全部指标于归一化容差 `<= 1e-12`（同条件 `compare` 校验条件一致且归一化 MAE 差 `<= 1e-6`），并将结果写入单一、全新且不覆盖输入或既有报告的 JSON 文件。

#### Scenario: Incomplete readiness blocks test access while saved-only recompute succeeds offline
- **WHEN** 在 `learning_ready=false` 时尝试正式 `report`；以及在全部 `a/b` 就绪后完成 `report` 并切断源数据与模型前向接口执行 `recompute`
- **THEN** 未就绪正式 `report` 在访问测试标签前拒绝；完整报告后的 `recompute` 在 `<= 1e-12` 容差内精确复现全部总体、四窗口与覆盖分组指标，且所有输入文件字节保持不变

#### Scenario: Large-count SharedRidge target round-trip passes layout verification
- **WHEN** 在包含多上下文且计数值达到 `~1.8e4` 量级（例如 `17,849–17,981`）的数据上调用 `evaluate_report_baselines`，且 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 与 `ReportArrays.test_targets` 存在 `1–2 ULP` 舍入导致的超过 `1e-12` 绝对误差（约 `3.64e-12`，相对误差约 `2e-16`）但布局完全一致
- **THEN** 布局一致性校验 SHALL 通过并正常返回包含 `LastValue` 与 `SharedRidge`（形状与 `test_targets` 一致且为 `float64`）的基线预测字典

#### Scenario: Misaligned SharedRidge target layout is still rejected
- **WHEN** `ReportArrays.test_targets` 发生真实布局错位（如节点顺序或测试窗口顺序互换）或与标准化往返测试目标存在实质性数值偏差时调用 `evaluate_report_baselines`
- **THEN** 校验 SHALL 失败并抛出 `ProtocolError`，其错误信息包含 `SharedRidge test target layout does not match ReportArrays`
