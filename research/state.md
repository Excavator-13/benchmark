# 当前状态

更新时间：2026-12-14，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。T006 三粒度 GRU 自身历史基线与 T009 首批共享图已验收；`P02-T008` 正在进行：`r0/count/LSTM` 已按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 手动收口；`EvolveGCN-H` 首个真实发布图粒度块 `r0/count/EvolveGCNH`（500 轮 CUDA）已完成全部 7 步正式实验、四窗口评估及 saved-only 复算（`learning_ready=true`，`control_trigger.triggered=false`，不主张图增益），待用户确认是否本地提交 `r0` 产物或授权启动 `region` 与 `r1` 正式实验。T007 发布图对照可按 §4.3 并行准备。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

T006 验收后的补查已收齐。原 Windows 执行机回传的 r1 seed 2 逐轮轨迹、三粒度 GRU 覆盖组误差和逐节点配对计数，已在补查报告中核对。[基线补查](analyses/p02-t006-baseline-followup-20261205-01/report.md)

T009 已冻结基于 r2 训练期职业需求的 cosine 共享技能图。冻结身份及 Jaccard 审计见[真实图审计](reports/p02-t009-20261107-01/report.md)，完整数组位置见[归档索引](archives/index.md#p02-t009-真实构图与审计2026-11-07)。T010 依赖 T007，若选 r1 目标先补核对映射，见 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界)。

P02-T008 已完成 `r0/count/LSTM` 正式实验并按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 在 `r0` 手动收口（[执行与 D043 判定报告](reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)，已随 `a0a84c3` 本地入库）。第二阶段 `EvolveGCN-H` 跨粒度比较已于 `21398c3` 完成软件就绪验收，并于 2026-12-14 在 `RTX 4060 Laptop GPU`（`D:\venvs\benchmark-t008`）上按 [EvolveGCN-H 协议](phases/P02/protocol-t008-evolvegcn-h.md) 完成首个粒度块 **`r0/count/EvolveGCNH`（`real`，500 轮）** 全部 7 步正式流程（[执行报告](reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md)）：选定 `lr=0.003`、3-seed `a/b` 完全可重复（`learning_ready=true`，[独立账本](reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json) 累计 14 条实测耗时 `1,085.705` / `43,200.0s`）、四窗口测试 3-seed 集成总体 MAE `564.0001` / MSE `4,782,934.0821`、saved-only `recompute` 163 项 0 误差通过；`control_trigger` 检测验证 MSE 均值（`1,307,235.1780`）与中位数（`1,654,942.2430`）显著高于 `r0/GRU`（`187,697.1127`，相对差距 `+596.46%` / `+781.71%`），未触发去图/打乱对照，明确不主张在 `r0` 存在图增益。`r0` 实验产物与报告目前留在本地工作区，尚未 `git commit`、`push` 或封存；`region` 与 `r1` 正式实验尚未启动。

## 下一可执行动作

1. 由用户决定：先为 `r0/count/EvolveGCNH` 实验产物与执行记录做一次本地 `git commit`，或直接授权继续在满足 `>= 6 GiB` 可用内存门槛前提下于 `D:\venvs\benchmark-t008`（`RTX 4060 Laptop GPU`）按顺序启动 `region` 与 `r1` 真实发布图 500 轮正式预检与拟合。
2. T007（与 T008 无串行阻塞）可同时按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 核对发布图和节点顺序，准备固定融合强度、真实图与保度打乱对照，并验证正式入口对 r1 覆盖掩码的接入。
