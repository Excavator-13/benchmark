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
| 变更名 | `repair-evolvegcn-h-report-ridge-tolerance` |
| 研究任务 | P02-T008 |
| 结束判据 | 活跃变更目录 `openspec/changes/repair-evolvegcn-h-report-ridge-tolerance` 已不存在；对应归档 `openspec/changes/archive/*-repair-evolvegcn-h-report-ridge-tolerance/verification.md` 存在、`Verdict: PASS`，且其 Verification Basis 与当前实现一致 |
| 研究侧收尾 | 核对归档独立验证 PASS、主规格同步及当前实现内容指纹；确认仅修复 `benchmark/evolvegcn_h_comparison/data.py` 第 442 行 `evaluate_report_baselines` 中 `np.allclose(y_test_orig, targets, ...)` 的纯绝对容差过严问题（含清理同函数末尾第 450–453 行冗余 `return` 死代码及补充 `region`/`r1` 级大数值往返单测回归），未改动科学协议、绑定、已有 `r0` 报告数值与已落盘的 `region` 拟合/诊断身份；关闭本委托后，直接复用已落盘的 `region` 8 条拟合与诊断产物补跑 `region` 的 `report` 与 `recompute`，并继续完成 `r1` 全流程。 |
| Recycle record | 2026-12-14 回收关闭：活跃变更目录已移除，归档 `openspec/changes/archive/2026-12-14-repair-evolvegcn-h-report-ridge-tolerance/verification.md` 为 `Verdict: PASS`（2026-12-14T13:27:30+08:00），1,007 项验证快照与 `data.py`（SHA-256 `953d764d...`）一致，主规格 `t008-evolvegcn-h-comparison` 已同步；确认仅修复 `evaluate_report_baselines` 往返容差并清理末尾重复 `return` 死代码，未改动协议、绑定与已落盘的 `r0`/`region` 运行产物。现复用已落盘的 `region` 拟合产物补跑 `report`/`recompute` 并继续 `r1` 正式实验。 |
