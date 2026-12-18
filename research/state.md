# 当前状态

更新时间：2026-12-18，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。当前优先任务为 `P02-T013` r0 神经模型两折时间回测（状态 `todo`）；`P02-T010` 保持待执行。

## 恢复位置

已按 [D072](decisions.md#d072-t013-两折回测协议冻结与优先推进) 冻结 [T013 两折回测协议](phases/P02/t013-backtest-protocol.md)（`P2-t013-r0-backtest-L6-H3-v1`），在 [DELEGATION.md](../DELEGATION.md) 登记软件委托 `implement-t013-r0-temporal-backtest` 为 `open` 并建立 OpenSpec 提案。[D069](decisions.md#d069-evolvegcnh-多种子调参候选) 仍为待讨论建议，本轮未启动实验。

## 下一可执行动作

在 OpenSpec 侧对 `implement-t013-r0-temporal-backtest` 完成实现、独立验证（`PASS`）与归档；研究侧只读核对回收软件就绪后，在本机 `RTX 4060` CUDA 环境下执行 T013 预检与两折正式回测，随后接续 `P02-T010`。
