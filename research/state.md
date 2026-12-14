# 当前状态

更新时间：2026-12-14，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。T006 三粒度 GRU 自身历史基线、T009 首批职业子类共享图及 P02-T008（`r0/LSTM` 与三粒度 `EvolveGCN-H` 跨架构比较）均已完成研究侧验收（[D055](decisions.md#d055-p02-t008-研究侧整体验收与跨架构比较收口)）。下一步可按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 推进 `P02-T007`（发布图对照与固定融合强度）。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

T006 验收后的补查已收齐。原 Windows 执行机回传的 r1 seed 2 逐轮轨迹、三粒度 GRU 覆盖组误差和逐节点配对计数，已在补查报告中核对。[基线补查](analyses/p02-t006-baseline-followup-20261205-01/report.md)

T009 已冻结基于 r2 训练期职业需求的 cosine 共享技能图。冻结身份及 Jaccard 审计见[真实图审计](reports/p02-t009-20261107-01/report.md)，完整数组位置见[归档索引](archives/index.md#p02-t009-真实构图与审计2026-11-07)。T010 依赖 T007，若选 r1 目标先补核对映射，见 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界)。

P02-T008 已按 [D055](decisions.md#d055-p02-t008-研究侧整体验收与跨架构比较收口) 完成研究侧整体验收并更新为 `done`：`r0/count/LSTM` 按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 在 `r0` 手动收口（[LSTM 报告](reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)，`a0a84c3` 入库）；`r0`、`region`、`r1` 三粒度 `EvolveGCN-H`（`real`，500 轮 CUDA）均已完成全 7 步流程、四窗口评估与脱机 saved-only 复算（[r0 报告](reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md)、[region 报告](reports/p02-t008-region-evolvegcn-h-v1-cuda-20261214-01/report.md)、[r1 报告](reports/p02-t008-r1-evolvegcn-h-v1-cuda-20261214-01/report.md)，`learning_ready=true`、`control_trigger.triggered=false` 均不主张图增益；[独立账本](reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json) 41 条实测共 `2,459.940` / `43,200.0s`）。全面对比与历史 `region` 不可比核对见[跨架构汇总分析](analyses/p02-t008-architecture-comparison-20261214-01/report.md)。本轮修复变更与全套记录产物随本次授权本地提交保存（身份由 Git 历史追溯），尚未推送远端或封存。

## 下一可执行动作

1. 待用户授权后，按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 启动 **`P02-T007`（发布图对照与固定融合强度）**：核对三粒度发布图与节点顺序，验证正式图入口对 `r1` 覆盖掩码的接入，并在固定融合强度下开展有效 `GRU` 自身／真实图／保度打乱三对配对受控对照。
2. `P02-T010` 等待 `T007` 发布图对照证据完成后，按 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界) 与 `T009` 冻结共享图衔接。
