# 委托指针（科研记录 ↔ OpenSpec 变更）

本文件只保存一件事：当前有没有研究任务被委托给一个 OpenSpec 变更，以及回收时欠哪些研究侧收尾。
它不记录任务进度、不替代 [research/state.md](research/state.md)、不替代阶段计划，也不替代变更目录里的工件。

规则（稳定政策）见 [AGENTS.md](AGENTS.md)。本文件的**唯一写入者是 research-maintainer（研究侧会话）**；
OpenSpec 的 propose / apply / verify / fix / archive 既不读也不写它，也不负责更新它。

## 状态

| 取值 | 含义 | r-m 启动时该做什么 |
| --- | --- | --- |
| `none` | 没有在途委托 | 什么也不做 |
| `open` | 已委派给某个变更，OpenSpec 侧可能仍在工作 | 只读核对结束判据；结果为"未结束"就只提醒，为"已结束"就做研究侧收尾并关闭 |
| `closed` | 已回收且研究侧收尾完成 | 什么也不做 |

`open` 的两种观察结果**只观察、不单独存状态**（存了就是多一个要维护的字段）：

1. **未结束** → 只提醒用户（例如"`openspec/changes/<变更名>` 仍在，未归档"）。不代跑 apply/verify/fix/archive，不改代码、不移目录、不 commit/push。
2. **已结束但尚未回收** → 按"研究侧收尾"字段更新科研记录，然后把 `Status` 改为 `closed` 并填 `Recycle record`。

## 结束判据（只读，两条都满足才算结束）

1. `openspec/changes/<变更名>` 已不存在；
2. `openspec/changes/archive/*-<变更名>/verification.md` 存在，`Verdict: PASS`，且其 Verification Basis 与当前实现一致。

第 2 条不满足或无法比对时，记为"未结束/存疑"，不推断完成。
归档目录加日期前缀，所以登记时**只记变更名，不记路径**。

## 边界

- 同时最多一条在途委托。历史由 Git 承担，不在本文件另存一份。
- 本文件是指针，不是进度表：不要把 `tasks.md` 的勾选状态镜像到这里、`research/state.md` 或阶段计划。
  研究任务状态以阶段计划为准，变更级进度以变更目录为准；OpenSpec 的 PASS 是研究验收的**证据**，不是验收本身。
- 研究侧收尾属于常规记录维护；若收尾包含需要新授权的动作（正式运行实验、封存、commit、push），只报告并等待授权。
- 本文件不改变任何 skill；`.agents/skills/` 下的 skill 保持未修改，并对各自的流程保持权威。

## 当前委托

| 字段 | 值 |
| --- | --- |
| Status | `closed` |
| 变更名 | `extend-effective-temporal-lstm-t008` |
| 研究任务 | P02-T008 |
| 结束判据 | 活跃变更目录 `openspec/changes/extend-effective-temporal-lstm-t008` 已不存在；对应归档 `openspec/changes/archive/*-extend-effective-temporal-lstm-t008/verification.md` 存在、`Verdict: PASS`，且其 Verification Basis 与当前实现一致 |
| 研究侧收尾 | 对照 [D043](research/decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)、[D044](research/decisions.md#d044-p02-后续实验粒度)、[D053](research/decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托) 及 [v6 LSTM 协议](research/phases/P02/protocol-v6-t008-lstm.md)与其冻结绑定，核对归档独立验证 PASS、主规格 `recurrent-forecasting-entry` 同步及当前实现内容指纹，验收 T008 LSTM 软件就绪并关闭本委托。保持 T008 的正式实验与研究验收由研究侧负责；软件 PASS 后进入 `r0/count/LSTM` 正式预检与执行，随后筹备第二条委托 `add-t008-evolvegcn-h-comparison`。 |
| Recycle record | 2026-12-10 回收关闭：活跃变更目录已移除，归档 `2026-12-10-extend-effective-temporal-lstm-t008/verification.md` 为 `Verdict: PASS`（2026-12-10T19:05:50+08:00），2,745 项验证快照全量比对及主规格 `recurrent-forecasting-entry` 同步一致；验收报告见 [v6 LSTM 软件就绪验收](research/reports/p02-t008-lstm-software-closeout-20261210-01/report.md)。T008 保持 `todo`，尚未启动正式实验，第二条委托 `add-t008-evolvegcn-h-comparison` 待后续登记；本次未 commit/push。 |
