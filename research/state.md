# 当前状态

更新时间：2026-12-12，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。T006 三粒度 GRU 自身历史基线与 T009 首批共享图已验收；`P02-T008` 正在进行：`r0/count/LSTM` 已按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 手动收口，第二条软件委托 `add-t008-evolvegcn-h-comparison` 已归档独立 PASS 并经研究侧回收验收就绪（[DELEGATION](../DELEGATION.md) 已关闭），待授权启动 `r0`/`region`/`r1` 真实发布图 `EvolveGCN-H` 正式预检与执行。T007 发布图对照可按 §4.3 并行准备。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

T006 验收后的补查已收齐。原 Windows 执行机回传的 r1 seed 2 逐轮轨迹、三粒度 GRU 覆盖组误差和逐节点配对计数，已在补查报告中核对。[基线补查](analyses/p02-t006-baseline-followup-20261205-01/report.md)

T009 已冻结基于 r2 训练期职业需求的 cosine 共享技能图。冻结身份及 Jaccard 审计见[真实图审计](reports/p02-t009-20261107-01/report.md)，完整数组位置见[归档索引](archives/index.md#p02-t009-真实构图与审计2026-11-07)。T010 依赖 T007，若选 r1 目标先补核对映射，见 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界)。

P02-T008 已完成 `r0/count/LSTM` 正式实验并按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 在 `r0` 手动收口（[执行与 D043 判定报告](reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)，已随 `a0a84c3` 本地入库）。针对第二阶段 `EvolveGCN-H` 跨粒度比较，已完成 [EvolveGCN-H 绑定](phases/P02/protocol-t008-evolvegcn-h.binding.json) 与三粒度 500 轮计划（[r0](phases/P02/t008-r0-evolvegcn-h-v1-cuda.json)、[region](phases/P02/t008-region-evolvegcn-h-v1-cuda.json)、[r1](phases/P02/t008-r1-evolvegcn-h-v1-cuda.json)），并通过 `add-t008-evolvegcn-h-comparison` 归档独立 PASS（[verification.md](../openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/verification.md)）及研究侧软件就绪验收与委托回收（[软件就绪验收](reports/p02-t008-evolvegcn-h-software-closeout-20261212-01/report.md)）。真实 EvolveGCN-H 账本 `research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json` 尚未创建，正式实验尚未启动；本次委托编排、实现代码、OpenSpec 归档与回收记录随授权本地提交保存（身份由 Git 历史追溯），尚未推送远端或封存。

## 下一可执行动作

1. 待用户授权后，先确认本机空闲内存满足 `>= 6 GiB` 门槛，再在 `D:\venvs\benchmark-t008`（`RTX 4060 Laptop GPU`）上按 [EvolveGCN-H 协议](phases/P02/protocol-t008-evolvegcn-h.md)依次启动 `r0`、`region`、`r1` 真实发布图 500 轮正式预检、10 轮成本门、有限选模（`{1e-3, 3e-3, 1e-2}`）、3-seed `a/b` 拟合、readiness 与四窗口 saved-only 复算，并按验证集 5% `control_trigger` 规则决定是否触发空边去图与保度打乱对照。
2. T007（与 T008 无串行阻塞）可同时按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 核对发布图和节点顺序，准备固定融合强度、真实图与保度打乱对照，并验证正式入口对 r1 覆盖掩码的接入。
