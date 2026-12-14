# 当前状态

更新时间：2026-12-14，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。下一任务是 P02-T012 EvolveGCN-H 图消融。

## 恢复位置

T007 已按 D060 收口。T008 已完成研究侧验收，见 [D064](decisions.md#d064-p02-t008-研究侧整体验收与跨架构比较收口)。

按 [D066](decisions.md#d066-t012-训练条件与历史产物复用) 冻结 [T012 消融协议 v2](phases/P02/t012-evolvegcnh-protocol.md)。首批 r0，已有 [P01 邻接探针](analyses/p01-t002-adjacency-probe-20261011-01/report.md) 仅支持前向敏感性判断。

[T012 提案](../openspec/changes/implement-t012-evolvegcnh-ablation/proposal.md) 已提出，尚未 apply。T008 的实现已合入，现有提案仍基于 v1，未启动训练。

## 下一可执行动作

获授权推进时先登记委托，按 v2 更新现有 change，再实现并独立验证 §7。首批仅 r0，无需等待 T008 原机补件。
