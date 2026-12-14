## 1. Implementation

- [x] 1.1 修改 `benchmark/evolvegcn_h_comparison/data.py` 中 `evaluate_report_baselines`（第 442 行）的布局一致性校验，将 `np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0)` 更新为 `np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`，保留 `protocol.ProtocolError("SharedRidge test target layout does not match ReportArrays")` 拒绝路径。
- [x] 1.2 删除 `benchmark/evolvegcn_h_comparison/data.py` 中 `evaluate_report_baselines` 末尾（第 450–453 行）不可达的重复 `return` 死代码。

## 2. Regression Tests

- [x] 2.1 在 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py` 中补充 `evaluate_report_baselines` 回归测试：构造包含多上下文且计数值达 `~1.8e4` 量级（确保复现 `float64` 标准化/反标准化往返中 `> 1e-12` 绝对 ULP 舍入误差）的合成 `DemandDataAdapter`，验证 `evaluate_report_baselines` 通过并返回形状与 `dtype=float64` 正确的 `LastValue` 与 `SharedRidge` 预测。
- [x] 2.2 在同一测试文件中补充真实布局错位检测回归测试：对 `ReportArrays.test_targets` 施加节点/窗口顺序置换及数值偏差，确认 `evaluate_report_baselines` 仍抛出包含 `"SharedRidge test target layout does not match ReportArrays"` 的 `protocol.ProtocolError`。

## 3. Verification & Isolation Check

- [x] 3.1 运行 `python -m unittest discover -s benchmark/evolvegcn_h_comparison/tests -v`（以及相关回归测试）验证新增测试与既有测试全部通过。
- [x] 3.2 检查 `git status` 与 `git diff`，确认仅修改 `benchmark/evolvegcn_h_comparison/data.py` 与 `benchmark/evolvegcn_h_comparison/tests/test_data_graph_and_modes.py`，严格未修改任何科学协议、绑定 JSON、历史 `r0` 报告、已落盘 `region` 运行目录、`DELEGATION.md` 与 `research/` 下任何文件。
