# Tasks

## 1. 协议绑定、计划解析与独立账本基础设施

- [x] 1.1 创建独立包 `benchmark/evolvegcn_h_comparison/`（`__init__.py`、`protocol.py`、`artifacts.py`）：注册 `P2-t008-evolvegcn-h-L6-H3-v1` 常量、L6/H3 主切分与 27 月 RMS 公式辅助、开发目录（`scratch/evolvegcn-h-comparison/`）与正式目录（`research/runs/`）命名空间保护、格式 v2 运行/块目录预留、Git/源码快照与环境采集（含 CUDA/PyG/PyG-Temporal 版本与峰值 RSS）。
- [x] 1.2 实现 `benchmark/evolvegcn_h_comparison/plan.py`：解析并验证阶段化配置 JSON（支持省略 `protocol_documents` 时默认补齐 `research/phases/P02/protocol-t008-evolvegcn-h.md`，原生解析 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json`），校验 `r0/region/r1`、`count`、`EvolveGCNH`、`graph_mode`（`real/no_edge/shuffled`）、`learning_rates` 子集 `{1e-3, 3e-3, 1e-2}`、`500..1200` 轮与诊断/末段约束、规范化快照 `plan_sha256` 及 `protocol-t008-evolvegcn-h.binding.json` 哈希校验。
- [x] 1.3 实现 `benchmark/evolvegcn_h_comparison/resources.py`：固定绑定独立账本 `T008_EVOLVEGCNH_BATCH_ID = "p02-t008-evolvegcn-h-v1-20261211-01"` 与 `T008_EVOLVEGCNH_LEDGER_PATH = research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json`；支持首次合法正式 `preflight` 创建账本并锁定 `ledger_id`，强制拒绝与 `T006` 和 `T008-LSTM` 账本交叉混用，并执行 900s 样本、3600s 单次拟合、1.3 倍保守外推、43200s 累计上限、6 GiB 可用内存、8 GiB 进程树 RSS、5 GiB 磁盘及 `<= 5s` 监控采样门控。

## 2. 三粒度需求/发布图加载、覆盖掩码与三种图模式

- [x] 2.1 实现 `benchmark/evolvegcn_h_comparison/data.py`：复用 `p01_data.load_demand(..., allow_r1=True)` 加载 `r0/region/r1` `count` 需求表并支持小型合成 fixture，按整数键升序排列，校验 36 连续月列与有限非负值，断言发布网格规模（`2335/16345/32690` 节点、上下文 `{0}/0..6/0..13`、`skill_id 0..2334` 及稠密偏移公式），严格隔离训练/验证数组与 `report` 阶段四窗口测试数组，计算 27 月 RMS 缩放、训练期活跃度分组掩码及 5 项朴素基线验证参考。
- [x] 2.2 实现 `benchmark/evolvegcn_h_comparison/graph.py`：读取并校验 `dataset/graph/{r0,region,r1}.parquet` 与 fixture 图（禁止独立权重/频率列、自环源边与未匹配端点，发布模式断言 `60804/218840/200736` 无自环对称有向边与上下文块隔离）；基于原始源图计算并冻结 `has_nonself_neighbor` 覆盖掩码（发布覆盖 `314/2185/3756`）；实现 `real`、`no_edge`（空 `[2, 0]` 非自环边，由层内自环归一化）与 `shuffled`（上下文内 `dds-v2` `10*E_ctx`/`500*E_ctx` 保入/出度交换，`shuffle_seed 0/1/2`）三模式构图与运行目录自包含边集/审计持久化。

## 3. EvolveGCN-H 模型封装、全序列训练引擎与检查点恢复

- [x] 3.1 实现 `benchmark/evolvegcn_h_comparison/model.py`：在不修改 `benchmark/graph_method/` 源码的前提下安全导入并复用 `benchmark/graph_method/models/evolvegcnh.py` 中的 `EvolveGCNH(num_of_nodes=N, in_channels=6)` + `F.relu` + `nn.Linear(6, 3)`；强制校验 `N >= 6` 与实测总参数量等于 `315`；实现 CPU 与确定性 CUDA（`float32`、禁 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True)`、单线程）配置、默认超参 Adam 构造以及支持显式重置/传递演化权重 `W` 的遍历预测。
- [x] 3.2 实现 `benchmark/evolvegcn_h_comparison/engine.py`：实现 `EvolveGCNH` 全序列训练循环（每轮遍历 `0..18` 从 `initial_weight` 起步、在缩放空间顺序传递 `W` 累加 19 个快照平均平方误差后除以 `19` 执行一次 `backward()`、`max_norm=1.0` 全模型梯度裁剪与一次 Adam 更新；验证 `21` 与固定参数重评每次从 `initial_weight` 起步并在 `float64` 原始单位计算指标），按验证原始单位 MSE 最低（平局取最早轮）保存不可变最佳快照，记录 `init`/诊断轮/`best` 分数、梯度裁剪统计、10 轮成本样本与 CUDA 峰值显存（`torch.cuda.init()` 后采集）。
- [x] 3.3 实现 `benchmark/evolvegcn_h_comparison/checkpoints.py` 与 `recovery.py`：原子发布与校验包含 `graph_mode`、`shuffle_seed`、`plan`、模型/优化器状态、CPU/CUDA RNG 状态、完整历史、最佳快照、源码/环境指纹及账本计费信息的恢复检查点；支持同条件中断恢复与向 `500..1200` 更高目标轮数 parent-linked continuation，拒绝任何跨 `graph_mode`、`shuffle_seed`、数据源、设备或协议的恢复。

## 4. 选模、诊断、阶段准入、四窗口报告与只读复算 CLI

- [x] 4.1 实现 `benchmark/evolvegcn_h_comparison/selection.py`、`diagnostics.py` 与 `stages.py`：实现 `{1e-3, 3e-3, 1e-2}` 多候选 `seed 0` 验证 MSE 筛选（平局取较小学习率并链接复用为 `0/a`）及内部对照绑定真实图冻结学习率；实现 `a`-stage 门、末段门（`<= 1%`）、`a/b` 重复门（`<= 1e-6`）及一次流转 `stage` 决策；实现基于验证原始单位 MSE 与同粒度 `GRU`（可选 `--gru-reference`）和 `LastValue` 较优参考的 `<= 5%` 按需内部对照触发评估（全程不碰测试标签）。
- [x] 4.2 实现 `benchmark/evolvegcn_h_comparison/report.py`、`checks.py` 与 `runner.py`：保证仅在完整 `a/b` readiness `learning_ready=true` 后才解锁正式 `report`，恢复最佳权重遍历测试窗口 `24..27` 输出总体/分窗口/分步长/活跃度/平衡 MAE/上下文/冻结覆盖掩码/负预测比例/裁剪诊断及相对 `LastValue`/`SharedRidge` 差值；实现无 PyTorch/PyG 且无源数据/原图读取的 saved-only `recompute`（`<= 1e-12`）、同条件 `compare`（`<= 1e-6`）与三图平均 `summarize-shuffled`。
- [x] 4.3 实现 `benchmark/evolvegcn_h_comparison/cli.py` 与 `__main__.py`，暴露 `preflight`、`fit`、`resume`、`select`、`stage`、`diagnose`、`report`、`recompute`、`compare`、`summarize-shuffled`、`budget-debit` 子命令并对齐退出码契约（0/1/2/3/4）；在 `README.md` 新增 `benchmark.evolvegcn_h_comparison` 使用与检查命令小节。

## 5. 单元测试、CUDA 冒烟与历史兼容性回归验证

- [x] 5.1 在 `benchmark/evolvegcn_h_comparison/tests/` 编写合成 fixture 与完整单元测试：覆盖 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json` 解析与 `protocol-t008-evolvegcn-h.binding.json` 校验、越界与篡改拒绝、`r0/region/r1` 乱序与发布断言（含 `N < 6` 拒绝）、`315` 参数量与跨快照 `W` 状态边界/梯度裁剪、27 月 RMS 与学习率平局选择、`real`/`no_edge`/`shuffled`（`dds-v2` 保度验证、固定源图覆盖掩码复用与 `summarize-shuffled`）。
- [x] 5.2 编写阶段流与隔离测试：覆盖 `a/b` readiness 门、5% 按需对照触发判据（`GRU` vs `LastValue`）、同条件 `500 -> 800` continuation 与跨 `graph_mode`/`shuffle_seed` 拒绝、测试标签哨兵隔离与四窗口 `report`、无 PyTorch/源数据的 saved-only `recompute`/`compare`、独立账本 `p02-t008-evolvegcn-h-v1-20261211-01` 首次 `preflight` 创建与 `T006`/`T008-LSTM` 三方互斥，以及开发命名空间越界拦截。
- [x] 5.3 编写并运行确定性 CUDA 冒烟测试（`RTX 4060`，无 CUDA 时 skip）：验证 `EvolveGCNH` 在 `real`、`no_edge` 与 `shuffled` 下的 `float32` 确定性前向/反向、显存峰值记录及 CUDA RNG 中断恢复一致性。
- [x] 5.4 使用 `D:\venvs\benchmark-t008\Scripts\python.exe` 运行新包全量测试、`compileall` 及既有回归套件（`benchmark/graph_method/tests`、`benchmark/nograph_baseline/tests`、`benchmark/multivariate_time_series/tests` 关键集），确认既有代码与 `P01-T005`/`T006`/`T008-LSTM` 零破坏；在 `openspec/changes/add-t008-evolvegcn-h-comparison/implementation-notes.md` 持久化实现与检查记录（不得修改 `DELEGATION.md` 或 `research/`）。
