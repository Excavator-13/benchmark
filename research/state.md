# 当前状态

更新时间：2026-12-10，Asia/Shanghai。
当前阶段：[P02](phases/P02/plan.md) 进行中。T006 三粒度 GRU 自身历史基线与 T009 首批共享图已验收；T008 架构比较协议已按 [D053](decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托) 定稿，首批 `v6` LSTM 软件委托 `extend-effective-temporal-lstm-t008` 已归档独立 PASS 并经研究侧回收验收就绪（[DELEGATION](../DELEGATION.md) 已关闭），`P02-T008` 保持 `todo`，待授权启动 `r0/count/LSTM` 正式预检与执行。T007 发布图对照可按 §4.3 并行准备。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

T006 验收后的补查已收齐。原 Windows 执行机回传的 r1 seed 2 逐轮轨迹、三粒度 GRU 覆盖组误差和逐节点配对计数，已在补查报告中核对。[基线补查](analyses/p02-t006-baseline-followup-20261205-01/report.md)

T009 已冻结基于 r2 训练期职业需求的 cosine 共享技能图。冻结身份及 Jaccard 审计见[真实图审计](reports/p02-t009-20261107-01/report.md)，完整数组位置见[归档索引](archives/index.md#p02-t009-真实构图与审计2026-11-07)。T010 依赖 T007，若选 r1 目标先补核对映射，见 [P02 §4.4](phases/P02/plan.md#44-t010-共享图适用边界)。

P02-T008 已完成本机 `RTX 4060 Laptop GPU` 独立 CUDA 环境（`D:\venvs\benchmark-t008`，Python 3.11.9、PyTorch `2.4.0+cu121`、`PyG 2.8.1`、`PyG-Temporal 0.54.0`）配置与严格确定性前向冒烟验证；冻结 [v6 LSTM 协议](phases/P02/protocol-v6-t008-lstm.md)、[绑定文件](phases/P02/protocol-v6-t008-lstm.binding.json)、[r0 400 轮计划](phases/P02/t008-r0-lstm-v6-cuda.json)及 [EvolveGCN-H 协议](phases/P02/protocol-t008-evolvegcn-h.md)；并已通过 `extend-effective-temporal-lstm-t008` 归档独立 PASS（[verification.md](../openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/verification.md)）及研究侧软件就绪验收与委托回收（[软件就绪验收](reports/p02-t008-lstm-software-closeout-20261210-01/report.md)）。当前工作区包含已验收的 9 源码、2 测试、主规格 `recurrent-forecasting-entry`、OpenSpec 归档及本次研究收尾记录（尚未 commit/push）；真实 T008 账本 `research/reports/p02-t008-execution-20261210-01/ledger.json` 尚未创建，正式实验尚未启动。

## 下一可执行动作

1. 待用户授权后，先确认本机空闲内存满足 `>= 6 GiB` 门槛，再在 `D:\venvs\benchmark-t008`（`RTX 4060 Laptop GPU`）上启动 `r0/count/LSTM`（[r0 400 轮计划](phases/P02/t008-r0-lstm-v6-cuda.json)）的正式 fresh preflight（初始化独立 T008 账本 `p02-t008-lstm-v6-20261210-01`）与 10 轮成本门、双学习率筛选与 3-seed `a/b` 拟合、readiness 诊断与四窗口复算，并对照 D043 收束判据；随后筹备并登记第二条委托 `add-t008-evolvegcn-h-comparison`（期间可由用户决定是否先对当前已验收实现与研究收尾做一次 commit）。
2. T007（与 T008 无串行阻塞）可同时按 [P02 §4.3](phases/P02/plan.md#43-t007-基线误差与覆盖对照) 核对发布图和节点顺序，准备固定融合强度、真实图与保度打乱对照，并验证正式入口对 r1 覆盖掩码的接入。
