## Why

P02-T006 需要检验仅使用地区节点自身历史的 GRU 能否有效学习。现有入口将 r0 v3 的 400 轮条件分布在训练和证据消费路径中。D045 的地区 400／600 轮路线需要由同一份可校验、可冻结的实验配置驱动。 [地区协议草案](../../../research/phases/P02/protocol-v4-region.md) · [D045](../../../research/decisions.md#d045-region-gru-的分档训练预算)

## What Changes

- 为 `P2-effective-training-L6-H3-v4-region` 定义结构化实验配置，声明粒度、各档轮数、诊断点和末段区间。训练、选模、成本估算、诊断、恢复和报告消费同一解析结果。产物绑定协议与配置哈希、档位、数据和运行身份。
- 用可复用的阶段规则先检查三条 a，再补同档独立 b。仅末段门失败、已配置下一档且余额覆盖其完整矩阵时，才可从默认初始化进入下一档。D045 地区配置只允许一次 400 → 600 轮跟进。
- 沿用 T006 原 batch 和 ledger 的累计 12 小时上限。各档首候选以新预检和同轨迹实测样本核算该档剩余矩阵。600 轮还需先以 400 轮实测通过进入前的成本检查。
- 完整同档 a/b 验收通过后才允许显式生成四窗口测试报告和保存证据重算。用合成数据和临时账本验证地区流程、r0 v3 回归，以及为另一种已支持的粒度和轮数组合仅新增配置即可复用全流程。

## Capabilities

### New Capabilities

### Modified Capabilities

- `recurrent-forecasting-entry` 增加冻结实验配置、可复用阶段规则和地区 GRU 协议，补充配置身份、资源成本、恢复及测试门禁。 [现有规范](../../specs/recurrent-forecasting-entry/spec.md)

## Impact

涉及 `benchmark/multivariate_time_series/temporal/` 的入口、证据消费路径及其测试。r0 v3 的现有命令和历史证据继续按 v3 契约使用。D045 的正式变更范围限于 `region/count/GRU` 的 400／600 轮路线。另一粒度和轮数组合仅用于合成配置复用验收。正式运行仍需冻结协议和配置、通过软件独立验证、由研究侧接收并授权。
