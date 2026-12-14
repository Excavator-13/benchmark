# 为 P02-T008 新增阶段化 EvolveGCN-H 跨粒度比较入口

## Why

研究决策 D044、D053、D054 与已定稿协议 `P2-t008-evolvegcn-h-L6-H3-v1`（`research/phases/P02/protocol-t008-evolvegcn-h.md`、冻结绑定 `research/phases/P02/protocol-t008-evolvegcn-h.binding.json` 及三份初始计划 `research/phases/P02/t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json`）在 `r0` 手动收口纯时序 `LSTM` 后，要求在 `r0`、`region`、`r1` 三粒度 `count` 模式下开展与 T006/T008 时序基线同条件的 `EvolveGCN-H` 跨架构比较与按需内部去图/保度打乱对照。既有 `benchmark/graph_method/main.py` 采用隐式单次训练加测试、raw count 口径、无全模型梯度裁剪、无阶段化选模/诊断/恢复与累计账本门控，无法满足该协议要求；同时历史 `P01-T005` 入口及 `v1..v6` 纯时序入口均必须保持零破坏。

## What Changes

- 新增独立阶段化实验包与公开 CLI 入口 `benchmark.evolvegcn_h_comparison`（支持 `preflight`、`fit`、`resume`、`select`、`stage`、`diagnose`、`report`、`recompute`，以及配套 saved-only 检查 `compare`、`summarize-shuffled` 和账本 `budget-debit`）。
- 实现 `P2-t008-evolvegcn-h-L6-H3-v1` 协议与 `protocol-t008-evolvegcn-h.binding.json` 完整性及哈希校验，原生解析 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json` 及同族 `500..1200` 轮、多 `graph_mode` 计划并冻结规范化计划快照。
- 直接复用已修复的 `benchmark/graph_method/models/evolvegcnh.py`（`EvolveGCNH(N, 6)` 跨时间快照演化图卷积权重 `W`、每次遍历从 `initial_weight` 重置状态、`stable=True` TopK 排序）接 `ReLU` 与 `Linear(6, 3)`（实测总参数量恒为 `315`），遵循 L6/H3 主切分（训练 `0..18`、验证 `21`、省略 `19,20,22,23`、四窗口测试 `24..27`）。
- 支持 `r0`、`region`、`r1` 三粒度 `count` 模式需求表与 `dataset/graph/{r0,region,r1}.parquet` 读取，执行规范升序节点校验 `(context_id, skill_id)`、发布数据与发布图断言，以及按原始发布图非自环邻居覆盖掩码和 27 月活跃度分组报告指标。
- 对齐 T006/T008 时序基线训练与验证口径：训练观察期 27 个月统一 RMS 缩放 `s = max(1, sqrt(sum(y^2)/(N*27)))`、Adam 默认超参、全模型梯度裁剪 `max_norm=1.0`、跨 19 个训练快照顺序递归累加缩放 MSE 后每轮更新一次；支持在候选 `{1e-3, 3e-3, 1e-2}` 中仅凭 seed `0` 原始单位验证 MSE 筛选学习率（精确平局取较小学习率并链接复用为 `0/a`），以及受控对照直接绑定真实图冻结学习率；支持 `500..1200` 轮档、同条件 parent-linked `resume`/continuation、学习有效性/末段稳定性（`<= 1%`）/`a-b` 重复门（`<= 1e-6`）、验证期按需对照触发评估（相对同粒度 `GRU` 与 `LastValue` 较优验证原始单位 MSE 差距 `<= 5%`）、测试标签隔离与 saved-only `recompute`。
- 支持三种受控 `graph_mode`：`real`（真实发布图无自环有向二值边）、`no_edge`（移除全部非自环边，仅保留层内自环归一化）、`shuffled`（上下文内 `dds-v2` 保入/出度双边交换，`shuffle_seed` `0, 1, 2` 及三图平均 MAE/MSE 汇总）；三种模式共享同一原始发布图非自环邻居覆盖掩码。
- 支持确定性 CPU 与确定性 CUDA（`D:\venvs\benchmark-t008`，`float32`、关闭 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、显存与进程树 RSS 监控）及独立累计账本 `p02-t008-evolvegcn-h-v1-20261211-01`（`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json`），与 `T006` 及 `T008-LSTM` 账本双向隔离。

## Capabilities

### New Capabilities
- `t008-evolvegcn-h-comparison`: 为 P02-T008 提供协议绑定、多粒度图加载与覆盖掩码、复用 `EvolveGCNH` 演化权重与全序列缩放训练、`real`/`no_edge`/`shuffled` 三种图模式、阶段化选模/续训/诊断/按需触发判定/四窗口报告、saved-only 复算与独立 CUDA 账本隔离能力。

### Modified Capabilities
- 无（既有 `openspec/specs/` 下的 7 项主规格均保持不变）。

## Impact

- 新增代码目录：`benchmark/evolvegcn_h_comparison/`（阶段化协议、计划、数据、图与打乱、模型封装、全序列引擎、检查点与恢复、资源账本、选模、诊断、阶段规则、报告、只读复算、runner 与 CLI）及 `benchmark/evolvegcn_h_comparison/tests/` 单元测试套件。
- 文档增量：在 `README.md` 新增 `benchmark.evolvegcn_h_comparison` 的开发与检查命令小节（于 `apply` 阶段更新）。
- 运行时依赖：复用本机已就绪环境 `D:\venvs\benchmark-t008`（Python 3.11.9、`torch 2.4.0+cu121`、`PyG 2.8.1`、`PyG-Temporal 0.54.0`、`numpy 1.26.4`、`pandas 3.0.6`、`pyarrow 17.0.0`），并兼容纯 CPU 确定性运行与无 PyTorch 环境的 saved-only 检查。
- 零破坏保护：`benchmark/graph_method/` 全部既有源码与 `P01-T005` 历史产物、`benchmark/nograph_baseline/`、`benchmark/multivariate_time_series/` 的 `v1..v6` 行为及 `T006`/`T008-LSTM` 账本均不作修改。

## Non-goals

- 修改 `benchmark/graph_method/main.py`、`dataset.py`、`prepare_graph_data.py`、`models/evolvegcnh.py` 或任何既有 `v1..v6` 时序入口与历史账本。
- 修改科学协议数值定义（L6/H3 切分、27 月 RMS 公式、Adam 默认超参、梯度裁剪 `1.0`、学习/末段/重复门槛、5% 对照触发阈值或资源/账本上限）。
- 在本软件变更中启动任何真实正式实验、向 `research/reports/` 写入真实账本，或修改 `DELEGATION.md` 与 `research/` 下的研究文件。
