# 当前状态

更新时间：2026-11-30，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md)，尚未验收结束。
当前任务：P02-T006，阶段计划为任务状态权威；T009 由其他成员负责，本轮未介入。
当前执行者：v3 r0/count/GRU 有界块的拟合、诊断、四窗口测试报告和 saved-only recompute 均已完成；当前无人执行，无训练进程。
本次范围：完成 D041 的 v3 r0/GRU 有界块执行及记录交接。T006 整体仍进行中。

## 恢复位置

- v1 首个 r0/GRU 块和 v2 六条 a/b 轨迹的历史结论保留；v2 因预算末段门失败，`learning_ready=false`，未生成测试。详情见[v2 诊断](reports/p02-t006-v2-diagnosis-20261128-01/report.md)。
- [D041](decisions.md#d041-t006-v2-预算末段失败后的固定预算跟进候选)已接受；[v3 协议](phases/P02/protocol-v3.md) finalized。原 OpenSpec PASS 是对当时 dirty worktree 的历史核验；提交后复核及可恢复性纠正见[恢复审计](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。
- v3 runtime 源码已正常入库，本地实现提交为 `550c5ce`，协议测试修正提交为 `ea74341`；完整 recurrent suite 在 `ea74341` 上 159/159 通过。源码与运行 provenance manifest 的 27 个条目哈希一致。代码和测试提交已推送至 `origin/zzy_p02_t006`；委托指针的修正见[恢复审计](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。
- v3 r0/count/GRU 的七条 400-epoch 拟合完成，selection 冻结为 `1e-3`；seed-0/1/2 的预算末段门和其他 section-5 readiness gates 全部通过，`learning_ready=true`。四窗口测试报告完成，saved-only recompute PASS。过程、结果和限制见[本轮执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)。
- 原 batch/ledger 延续，ledger ID `f93290f346bc47e9914be45203c5edc3`；拟合中两次 ledger 原子替换错误已按新身份恢复，失败/暂停/恢复耗时均保留记账。详细条目见[归档索引](archives/index.md#p02-t006-v3-r0gru-执行与测试2026-11-29)和报告所链机器证据。

## 下一可执行动作

动作：审阅并决定是否接受 [D042](decisions.md#d042-v3-r0gru-readiness-后的-t006-后续范围候选)，即是否先制定 region/count/GRU 的独立版本化协议与软件 formal scope。
前置条件：D041 的 v3 块只覆盖 r0/count/GRU，不能自动扩展其他数据组或模型；D042 当前为 proposed，尚未授权新协议、软件范围或拟合。若后续接受，须先完成相应协议/软件验证与 fresh preflight，并继续使用原 ledger 和 12 小时累计上限。
验收边界：本轮结果不表示完整 T006 完成，不放行 T007，不建立新盲测结论或图收益结论。

## 待处理事项

- T006 整体仍 `in_progress`；其余数据组和 LSTM 的后续范围及条件尚待研究侧安排。v3 test report 的 context-qualified neighbor coverage 不可用，见执行报告限制。
- 本轮研究报告和可读 run 记录纳入用户授权的 research/ 提交；大型模型数组、权重仍在本机且未封存，异地备份和恢复未核验。
