# 当前状态

更新时间：2026-12-11，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。T006 三粒度 GRU 自身历史基线与 T009 首批共享图已验收；`P02-T008` 已转入 `in_progress`，完成 `r0/count/LSTM` 400 轮 CUDA 正式块并按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 在 `r0` 手动收口（不再扩展 `region`/`r1`），下一步筹备第二条委托 `add-t008-evolvegcn-h-comparison`。T007 发布图对照可按 §4.3 并行准备。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

T006 验收后的补查已收齐。原 Windows 执行机回传的 r1 seed 2 逐轮轨迹、三粒度 GRU 覆盖组误差和逐节点配对计数，已在补查报告中核对。[基线补查](analyses/p02-t006-baseline-followup-20261205-01/report.md)

T009 已冻结基于 r2 训练期职业需求的 cosine 共享技能图。冻结身份及 Jaccard 审计见[真实图审计](reports/p02-t009-20261107-01/report.md)，完整数组位置见[归档索引](archives/index.md#p02-t009-真实构图与审计2026-11-07)。T010 依赖 T007，若选 r1 目标先补核对映射，见 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界)。

P02-T008 已在 `D:\venvs\benchmark-t008`（`RTX 4060 Laptop GPU`，CUDA 确定性 float32）上按 [v6 LSTM 协议](phases/P02/protocol-v6-t008-lstm.md)与 [r0 400 轮计划](phases/P02/t008-r0-lstm-v6-cuda.json)完成 `r0/count/LSTM` 正式实验：选中 `lr=1e-3`、3-seed `a/b` 全部通过 readiness（`learning_ready=true`、`a/b` 预测差为 `0.0`），四窗口测试与 saved-only 复算通过，独立 T008 账本 [ledger.json](reports/p02-t008-execution-20261210-01/ledger.json) 累计有效用量 `757.033 / 43,200` 秒。按 D043 对照 `r0/count/GRU`，3-seed `a` 验证 MSE 均值改善 `+3.38%`、中位数改善 `+8.26%`（超过 5% 阈值），但结合跨 seed 方差与 MAE 表现，已按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 在 `r0` 手动收口，不再扩展 `region`/`r1`；详细数据见[执行与 D043 判定报告](reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)。`EvolveGCN-H` 协议（[protocol-t008-evolvegcn-h.md](phases/P02/protocol-t008-evolvegcn-h.md)）待第二条委托实现；本次记录与报告随授权本地提交保存（身份由 Git 历史追溯），尚未推送远端或封存。

## 下一可执行动作

1. `r0/count/LSTM` 已按 [D054](decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 收口，下一步筹备并登记 `EvolveGCN-H` 软件委托 `add-t008-evolvegcn-h-comparison`（按 [protocol-t008-evolvegcn-h.md](phases/P02/protocol-t008-evolvegcn-h.md) 推进 OpenSpec propose → apply → verify → archive）。
2. T007（与 T008 无串行阻塞）可同时按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 核对发布图和节点顺序，准备固定融合强度、真实图与保度打乱对照，并验证正式入口对 r1 覆盖掩码的接入。
