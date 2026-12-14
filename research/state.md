# 当前状态

更新时间：2026-12-14，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。下一任务是 P02-T012 EvolveGCN-H 图消融。

## 恢复位置

T007 已按 D060 收口。T008 已完成研究侧验收，见 [D064](decisions.md#d064-p02-t008-研究侧整体验收与跨架构比较收口)。

按 [D065](decisions.md#d065-t012-开发协议与抽样重复) 冻结 [T012 消融协议 v1](phases/P02/t012-evolvegcnh-protocol.md)。首批 r0，已有 [P01 邻接探针](analyses/p01-t002-adjacency-probe-20261011-01/report.md) 仅支持前向敏感性判断。

[T012 提案](../openspec/changes/implement-t012-evolvegcnh-ablation/proposal.md) 已提出，尚未 apply。T008 的实现已合入，T012 训练条件保持不变。

## 下一可执行动作

获授权启动实现时先登记 OpenSpec 委托，按协议 §7 开发并独立验证三粒度通用入口、抽样重复及跨机恢复。软件验收后再按实际资源确定 r0 执行额度并采样估时。
