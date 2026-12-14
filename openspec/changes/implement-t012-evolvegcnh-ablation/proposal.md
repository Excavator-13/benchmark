## Why

P02-T007 的结果来自 GRU 固定融合，P01 的邻接探针只验证了 EvolveGCN-H 的前向敏感性。P02-T012 需要在目标架构中独立拟合仅自环、真实发布图和保度打乱图，分别估计沿边传播和具体连边的贡献。[D056、D060、D062](../../../research/decisions.md#d056-evolvegcnh-图消融独立任务候选)

## What Changes

- 为 `P2-EvolveGCNH-ablation-L6-H3-v1` 提供同一分阶段入口，按配置独立执行 r0、region、r1 的预检、成本采样、拟合、恢复、验证选模、报告与复算。软件交付覆盖三粒度，首批正式实验范围为 r0。
- 冻结每粒度 15 条主轨迹及 3 条抽样重复。统一全图 TopK、权重演化、训练预算与验证选模，使用发布图和 DDS v2 保度打乱图。
- 按计算身份、运行探针与迁移数值检查判定恢复资格，记录各执行段环境、差异与成本。验证检查及选择冻结后开放测试报告，保存可独立复算的证据。
- 将协议 §7 纳入软件交付，以三粒度小样例、模型与图结构检查、恢复和准入失败用例提供独立验证证据。正式执行与研究侧验收属于后续研究工作。[T012 协议](../../../research/phases/P02/t012-evolvegcnh-protocol.md) · [P02 阶段计划](../../../research/phases/P02/plan.md)

## Capabilities

### New Capabilities

### Modified Capabilities

- `graph-forecast-experiments` 增加 T012 分阶段图消融入口及其实验、恢复、报告与软件验收要求。

## Impact

- 新入口复用 `benchmark/graph_method` 的 EvolveGCN-H 层和预测头，以及 T006、T007 与 P01 的数据、图、审计和评分能力。T012 使用独立的协议身份、批次账本和产物命名。
- 兼容旧图预测命令、T006/T007 命令与历史结果解释。T012 结论限于固定评测期的开发比较，稳定收益仍遵循 P01 的五 seed 与重复规则。
