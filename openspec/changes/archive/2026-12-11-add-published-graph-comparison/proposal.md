## Why

P02-T006 已交付三粒度有效的自身历史 GRU，P02-T007 需要在同等训练条件下测量发布图相对自身历史与保度打乱图的收益。当前有效 GRU 入口和旧发布图骨架分别提供了训练流程和打乱算法，尚缺覆盖 r0、region、r1 的端到端比较入口。

## What Changes

- 增加 `P2-published-graph-L6-H3-v1` 正式训练和报告入口，覆盖 r0、region、r1 的自身、真实发布图和 DDS v2 保度打乱图。融合强度与运行矩阵直接采用 `research/phases/P02/t007-published-graph-protocol.md` §1–2。
- 复用 T006 的有效 GRU 训练、检查点与运行监控。接入 r1 发布图，使用 T006 补查的规范节点顺序和逐节点覆盖掩码核对训练与报告的图身份。依据 `research/analyses/p02-t006-baseline-followup-20261205-01/report.md` 的「发布图邻居覆盖」。
- 在读取测试期之前冻结验证选模和重复性证据。支持设备预检、同轨迹十轮成本采样、累计账本、暂停及恢复。以 T007 协议 §3–4 为依据。
- 在相同四窗口和固定掩码上并列三个 GRU 分支、LastValue 与 SharedRidge，保存可重算结果，按 T007 协议 §5 判定配对收益并披露发布图构建截止时间未知。

## Capabilities

### New Capabilities

### Modified Capabilities

- `recurrent-forecasting-entry` 增加具有独立协议身份的发布图 GRU 训练、验证准入和四窗口报告。

## Impact

- `benchmark/multivariate_time_series/temporal/` 提供 GRU、训练、诊断、checkpoint 和监督控制的复用基础。新增 T007 入口负责条件注册、图与训练接线、阶段准入和报告。
- 复用 `benchmark/graph_value_skeleton/` 的端点映射与 DDS v2，以及 `benchmark/nograph_baseline/` 的指标和简单基线。现有 T006、旧发布图骨架及无图入口继续按原协议解释已有命令和产物。
- 软件交付覆盖图对齐、设备和成本门的可执行检查。正式矩阵执行与科学结果由 P02-T007 研究工作记录。
