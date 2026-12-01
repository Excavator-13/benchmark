# 当前状态

更新时间：2026-12-01，Asia/Shanghai。
当前阶段与任务：[P02-T006](phases/P02/plan.md)，进行中。T009 由其他成员负责。
region 的 [D045 分档预算](decisions.md#d045-region-gru-的分档训练预算)已写入[冻结协议](phases/P02/protocol-v4-region.md)。阶段粒度见 [D044](decisions.md#d044-p02-后续实验粒度)，T006 与 LSTM 安排见 [D043](decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)。

## 恢复位置

r0/count/GRU 已通过学习与重复检查，四窗口测试指标已复算。实验条件与限制见[执行报告](reports/p02-t006-v3-r0-gru-20261129-01/report.md)，软件依据见[提交后复核](reports/p02-t006-v3-implementation-recovery-20261130-01/report.md)。

region/count/GRU 已完成[软件交接](../DELEGATION.md)及[配置绑定](phases/P02/protocol-v4-region.binding.json)，等待实机预检和成本测量。

## 下一可执行动作

在选定执行环境，以 [D045 配置](../benchmark/multivariate_time_series/temporal/plans/d045-region-v1.json)对 region 400 轮档的首个 seed-0、`1e-3` 候选执行 fresh preflight。预检通过并取得执行授权后，按协议用同轨迹前 10 轮实测完成成本门，沿用[原账本](reports/p02-t006-execution-20261108-01/ledger.json)及累计 12 小时上限。

region 之后准备 r1/count/GRU 的数据与 LastValue、Ridge 参照，按实测成本确认剩余额度能否覆盖完整块。LSTM 转入 T008，比较条件见 D043。
