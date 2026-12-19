## Why

P02-T010 需要在既有 GRU 训练条件下检验 T009 冻结的职业需求 cosine 技能关系是否相对自身历史与保度打乱图提供独立预测收益。`P2-shared-graph-L6-H3-v1` 已冻结，现有 T007 runner 的等权消息、同设备恢复限制及矩阵结构需要为 T010 单独适配。

## What Changes

- 增加独立的 r0/count + GRU T010 入口，提供来源预检、图准备、成本采样、拟合、恢复、验证准入、报告和保存产物复算。科学条件以 `research/phases/P02/t010-shared-graph-protocol.md` §§1–5 为准。
- 只读导入 T007 r0 自身、发布图及其打乱对照的逐 seed 预测、验证选择、重复回执和必要权重，核验历史身份及索引，保留发布图原选 α=0.5 和另一档敏感性结果。
- 消费 T009 冻结 cosine 原始 float64 边权，实现按目的节点归一化的残差消息与跨块梯度，以及三张技能层保度重连、权重置换的控制图。
- 按冻结条件执行新增 48 条独立轨迹的验证选模、a/b 检查与测试准入，支持 RTX 2080 Ti / RTX 3080 跨实例及单轨迹断点迁移，保留环境分段、累计成本与失败证据。
- 交付完整可复算报告及小样例的软件验证入口。正式数据训练、研究判定执行及协议修订由后续研究工作决定；本变更的软件交付只运行 fixture 与受控验证。

## Capabilities

### New Capabilities

### Modified Capabilities

- `recurrent-forecasting-entry` 增加 T010 专用共享关系图比较的要求，覆盖来源复用、加权传播、控制图、跨卡恢复、成本与报告。T007 的既有要求继续适用于其原入口。

## Impact

- 新增 `benchmark/multivariate_time_series/shared_graph_comparison/`，含入口、局部适配代码、使用说明和专属 `tests/`。运行产物分别位于 `scratch/t010-shared-graph/` 与 `research/runs/p02-t010-shared-graph-<run-id>/` 的新目录。
- 只读依赖 T007、T006、T009、T012 已有实现与 P01 指标工具。T010 需要改变语义的模块复制至专用包后适配。所有旧入口、历史产物及 T013 文件均排除在改动范围外，禁止跨任务公共重构。
- 复用现有 NumPy、PyTorch、数据读取依赖及已冻结协议；T010 使用独立的协议身份、图缓存、恢复格式、账本与交付清单。允许单一卡型或两类 GPU 混用，实机与模拟验证证据分开记录。
