# 当前状态

更新时间：2026-12-03，Asia/Shanghai。
当前阶段与任务：[P02-T006](phases/P02/plan.md)，进行中。T009 由其他成员负责。后续 T006 GRU 参数变化按 [D046](decisions.md#d046-t006-参数化训练族与同配置延长) 和 [v5 参数化协议](phases/P02/protocol-v5-parametric-gru.md)登记。GPU 执行环境按 [D047](decisions.md#d047-t006-gru-的-gpu-执行环境)单独记录。
region 的 [D045 分档预算](decisions.md#d045-region-gru-的分档训练预算)已写入[冻结协议](phases/P02/protocol-v4-region.md)。阶段粒度见 [D044](decisions.md#d044-p02-后续实验粒度)，T006 与 LSTM 安排见 [D043](decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已完成 seed-0、`1e-3` 候选的 400 轮拟合和保存指标复算。第二个 seed-0、`3e-3` 候选完成 10 轮成本样本后因单 fit 与整块投影超预算停止，尚未完成学习率选择、a/b 重复与 readiness。两次候选证据见[执行报告](reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)。

## 下一可执行动作

已接受 [D046/D047 软件交付](../openspec/changes/archive/2026-12-03-parameterize-effective-temporal-gru/verification.md)并回收委托。按 [region GPU 运行计划](phases/P02/t006-region-gru-v5-cuda.json)和原 T006 账本，在本机 RTX 5060 Laptop GPU 上进行 fresh preflight，随后从默认初始化启动 400 轮档 seed 0、`1e-3` 的同轨迹成本门。后续候选为 `3e-3`，600 轮档由 400 轮诊断和预算决定。

region 之后准备 r1/count/GRU 的数据与 LastValue、Ridge 参照，按实测成本确认剩余额度能否覆盖完整块。LSTM 转入 T008，比较条件见 D043。
