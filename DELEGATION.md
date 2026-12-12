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
| 变更名 | `add-t008-evolvegcn-h-comparison` |
| 研究任务 | P02-T008 |
| 结束判据 | 活跃变更目录 `openspec/changes/add-t008-evolvegcn-h-comparison` 已不存在；对应归档 `openspec/changes/archive/*-add-t008-evolvegcn-h-comparison/verification.md` 存在、`Verdict: PASS`，且其 Verification Basis 与当前实现一致 |
| 研究侧收尾 | 对照 [D044](research/decisions.md#d044-p02-后续实验粒度)、[D053](research/decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)、[D054](research/decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 及 [EvolveGCN-H 协议](research/phases/P02/protocol-t008-evolvegcn-h.md)与其[冻结绑定](research/phases/P02/protocol-t008-evolvegcn-h.binding.json)，核对归档独立验证 PASS、主规格同步及当前实现内容指纹，验收 T008 EvolveGCN-H 软件就绪并关闭本委托。保持 T008 正式实验（`r0`/`region`/`r1` 真实发布图及按需触发空边/保度打乱对照）与研究验收由研究侧负责；不修改既有 `benchmark/graph_method/main.py` 历史兼容入口及 `v1..v6` 时序入口与账本。 |
| Recycle record | 2026-12-12 回收关闭：活跃变更目录已移除，归档 `2026-12-12-add-t008-evolvegcn-h-comparison/verification.md` 为 `Verdict: PASS`（2026-12-12T19:46:00+08:00），1,001 项验证快照全量比对及主规格 `t008-evolvegcn-h-comparison` 8 项需求同步一致；验收报告见 [EvolveGCN-H 软件就绪验收](research/reports/p02-t008-evolvegcn-h-software-closeout-20261212-01/report.md)。`P02-T008` 保持 `in_progress`，尚未启动 EvolveGCN-H 正式实验；随本次授权本地提交保存（提交身份由 Git 历史追溯），未推送/未封存。 |
