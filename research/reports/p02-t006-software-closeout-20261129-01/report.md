# P02-T006 v3 软件就绪验收与委托回收

类型：software acceptance / handoff。所属任务：P02-T006。
日期：2026-11-29，Asia/Shanghai。执行者：本会话研究侧 Codex。
对象：`extend-effective-training-budget-v3` 归档交付；只读核对归档判据、Verification Basis 与当前实现并完成研究侧回收。

## 验收结论

**接受 v3 软件就绪证据并关闭 OpenSpec 委托。** `openspec/changes/extend-effective-training-budget-v3` 已不存在；[归档 verification](../../../openspec/changes/archive/2026-11-29-extend-effective-training-budget-v3/verification.md) 的 Verdict 为 `PASS`。报告记录 recurrent suite 159 项通过、legacy/no-graph suite 287 项通过且 3 项 skip、Python 编译及 `git diff --check` 通过，使用合成或临时数据，没有运行正式研究拟合，也没有宣称 T006 完成。

验证报告记载基准为分支 `zzy_p02_t006`、提交 `6776f6e` 及当时包含实现的工作树。当前 HEAD 是后续归档/规格同步提交 `a7f562f`。只读 SHA-256 比对 verification snapshot 与当前 checkout 中相对 `6776f6e` 有改动的 13 个实现、测试和 README 文件，13/13 内容指纹一致。归档 verification-state 自身 SHA-256 为 `6d0d95365cc82ff1ae38f5361f794738fe1a6e5fc9f1fe87af37d48f5c46b25e`，与验证报告记录一致。归档和规格同步带来的规格文档变动不改变该实现比对结论。

## 正式研究前置与当前任务状态

研究侧文件 `research/phases/P02/protocol-v3.md` 尚不存在。软件实现的 formal v3 preflight/operations 会在协议未 finalized 或缺失时拒绝执行。因此本次接受仅表示**软件就绪**，不表示 v3 科学协议已定稿、formal 运行获准、实验成本/有效性已接受或 T006 完成。T006 保持 `blocked`，v2 `learning_ready=false` 和预算末段失败结论保持原样。

下一步由研究侧依据已接受的 D041 编写并定稿 `protocol-v3.md`，绑定 v2 与 v1 祖先身份、400 epoch 条件、`b320`/`b400` 预算末段门和 r0/GRU 首块范围。协议落盘后，才可按软件要求重新 fresh preflight、使用原累计 ledger 测首候选成本门；其他数据组和模型成本仍未知，不自动展开。跨验证集重复使用限制及 12 小时累计预算继续适用。

## 证据与保存

- OpenSpec 归档交付：[archive](../../../openspec/changes/archive/2026-11-29-extend-effective-training-budget-v3/)
- 独立验证：[verification.md](../../../openspec/changes/archive/2026-11-29-extend-effective-training-budget-v3/verification.md)
- 研究决定：[D041](../../decisions.md#d041-t006-v2-预算末段失败后的固定预算跟进候选)
- T006 原失败诊断：[v2 readiness report](../p02-t006-v2-diagnosis-20261128-01/report.md)

本报告和相关状态记录位于本机 Git 工作区，尚未提交；封存和异地备份未核验。
