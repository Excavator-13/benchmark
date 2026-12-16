## Why

T008 已完成三粒度真实图架构比较，验证了 EvolveGCN-H 的整段训练路径并确定各粒度学习率。T012 v2 在这些固定条件下独立拟合仅自环、真实图与保度打乱图，区分沿边传播和具体连边的贡献。[D064–D066](../../../research/decisions.md#d064-p02-t008-研究侧整体验收与跨架构比较收口)

## What Changes

- 为 `P2-EvolveGCNH-ablation-L6-H3-v2` 提供同一分阶段入口。r0、region、r1 按配置各自完成预检、成本采样、拟合、恢复、选模、报告和复算，首批正式范围为 r0。
- 固定 r0 学习率 0.003、region 和 r1 0.01。每粒度独立完成 15 条主轨迹和 3 条抽样重复，每条 500 轮。报告说明学习率在真实图上筛选的影响，T008 运行产物及对照触发规则均不作为 T012 准入证据。
- 支持按计算身份和数值证据跨机恢复。按协议 §7 从实际交付目录核验逐轮曲线、选中点、权重、预测和标签，并提供三粒度小样例及独立复算证据。[T012 v2 协议](../../../research/phases/P02/t012-evolvegcnh-protocol.md)

## Capabilities

### New Capabilities

### Modified Capabilities

- `graph-forecast-experiments` 增加 T012 v2 消融流程、跨机恢复及实际交付物验收要求。

## Impact

- 在 `benchmark/evolvegcn_h_comparison` 复用 T008 的模型、训练及产物工具和 T007 构图能力，通过 T012 专用入口、协议身份与累计账本执行批次。
- T008 的命令、历史产物和验收按原协议解释。T012 的固定评测期开发比较按本版报告，稳定收益仍遵循 P01 五 seed 及重复规则。
