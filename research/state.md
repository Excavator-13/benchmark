# 当前状态

更新时间：2026-12-04，Asia/Shanghai。
当前阶段与任务：[P02](phases/P02/plan.md) 进行中，P02-T006 已验收完成。T009 由其他成员负责。
region 的 [D045 分档预算](decisions.md#d045-region-gru-的分档训练预算)已写入[冻结协议](phases/P02/protocol-v4-region.md)。阶段粒度见 [D044](decisions.md#d044-p02-后续实验粒度)，T006 与 LSTM 安排见 [D043](decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

r1/count/GRU 已按 [v5 CUDA 运行计划](phases/P02/t006-r1-gru-v5-cuda.json)完成筛选及三组同 seed a/b 重复，完整 readiness、四窗口测试报告及保存产物复算通过。r0、region 和 r1 的证据已按阶段计划完成 T006 研究侧验收。原账本已入账，worker 锁已释放。[r1 执行与验收](reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

## 下一可执行动作

T007 的发布图对照依赖已满足，可按阶段计划准备固定融合强度、真实图和保度打乱对照。T008 的 LSTM 与 EvolveGCN-H 架构参照按 D043/D044 准备。当前交接点为 T006 验收完成。
