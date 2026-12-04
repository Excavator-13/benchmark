# 当前状态

更新时间：2026-12-04，Asia/Shanghai。
当前阶段与任务：[P02-T006](phases/P02/plan.md)，进行中。T009 由其他成员负责。后续 T006 GRU 参数变化按 [D046](decisions.md#d046-t006-参数化训练族与同配置延长) 和 [v5 参数化协议](phases/P02/protocol-v5-parametric-gru.md)登记。GPU 执行环境按 [D047](decisions.md#d047-t006-gru-的-gpu-执行环境)单独记录。
region 的 [D045 分档预算](decisions.md#d045-region-gru-的分档训练预算)已写入[冻结协议](phases/P02/protocol-v4-region.md)。阶段粒度见 [D044](decisions.md#d044-p02-后续实验粒度)，T006 与 LSTM 安排见 [D043](decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已按 [GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)完成 600 轮块并经研究侧验收。`1e-3` 经验证 MSE 选出，三组 a/b 重复通过，四窗口测试已保存和复算。400 轮末段判定、600 轮证据和诊断摘要处理见 [GPU 执行报告](reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)。此前 CPU 候选保留在 [v4 执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

诊断摘要身份顺序缺陷已按 D046/v5 软件范围修复，独立 OpenSpec 验证及合成报告入口回归通过。研究侧核对和范围边界见[软件就绪验收](reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)。这项软件收尾不改变上述 GPU 实验结果、原始诊断及其已生成的修补副本，也不表示 T006 完成。

## 下一可执行动作

准备 r1/count/GRU 的数据与 LastValue、Ridge 参照，登记 r1 运行计划并预检，按实测成本确认剩余额度能否覆盖完整块。LSTM 转入 T008，比较条件见 D043。
