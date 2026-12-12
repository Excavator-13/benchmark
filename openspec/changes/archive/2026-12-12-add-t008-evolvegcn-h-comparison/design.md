# 技术设计：为 P02-T008 新增阶段化 EvolveGCN-H 跨粒度比较入口

## Context

研究决策 D044、D053、D054 与定稿协议 `P2-t008-evolvegcn-h-L6-H3-v1`（`research/phases/P02/protocol-t008-evolvegcn-h.md`、`research/phases/P02/protocol-t008-evolvegcn-h.binding.json`）规定在 `r0`、`region`、`r1` 三粒度 `count` 模式下运行新条件 `EvolveGCN-H`，并与同条件 `GRU` 及 `LastValue` 进行跨架构比较；仅当某个粒度在验证集通过全部 readiness 门控且相对 `GRU` 与 `LastValue` 中较优者的原始单位 MSE 差距不超过 5% 时，才按需触发该粒度的空边去图（`no_edge`）与保度打乱（`shuffled`，`shuffle_seed 0,1,2`）内部对照。

前期只读检查确认了以下现有实现与数据/环境事实：

- **图模型骨架**：`benchmark/graph_method/models/evolvegcnh.py` 已实现可微 `initial_weight`、跨时间快照显式传入/返回 `W`、层内无持久缓存状态及 `stable=True` TopK 节点摘要排序；`benchmark/graph_method/main.py` 中的 `EvolveGCNH` 结构为 `EvolveGCNH(num_nodes, 6)` + `F.relu` + `Linear(6, 3)`，实测总参数量恒为 `315`（与节点数 `N` 和边数无关）。但 `benchmark/graph_method/main.py` 是隐式单次训练+测试脚本，采用 raw count、固定 `lr=0.01`、无梯度裁剪、无阶段化选模/诊断/恢复/账本控制，且承担 `P01-T005` 历史兼容契约。
- **纯时序参考底座**：`benchmark/multivariate_time_series/temporal/` 已完成 `v1..v6`（`GRU` 与 `LSTM`）阶段化流水线，但高度耦合于每节点独立样本、无图依赖（`model.py` 不引入 PyG）以及 `T006`/`T008-LSTM` 账本。
- **三粒度发布数据与发布图**：在 `D:\venvs\benchmark-t008`（Python 3.11.9、`torch 2.4.0+cu121`、`PyG 2.8.1`、`PyG-Temporal 0.54.0`、`numpy 1.26.4`、`pandas 3.0.6`、`pyarrow 17.0.0`）下实测：
  - `r0`：`2,335` 节点（`r0_id` `0..0` × `skill_id` `0..2334`），`60,804` 条唯一无自环双向对称边，非自环覆盖 `314` 节点；
  - `region`：`16,345` 节点（`region_id` `0..6` × `skill_id` `0..2334`），`218,840` 条唯一无自环双向对称边，非自环覆盖 `2,185` 节点；
  - `r1`：`32,690` 节点（`r1_id` `0..13` × `skill_id` `0..2334`），`200,736` 条唯一无自环双向对称边，非自环覆盖 `3,756` 节点；且 `dds-v2`（`10*E_ctx`/`500*E_ctx`）在 `r1` `shuffle_seed 0,1,2` 上均可在 ~18.6s 完成 `2,007,360` 次交换。
  - 注意：`benchmark.nograph_baseline.coverage.load_graph_coverage` 默认调用 `p01.context_columns(data_name)` 时未传 `allow_r1=True`，因此新包图/覆盖加载层需显式传递 `allow_r1=True` 而不改动 `nograph_baseline` 默认作用域。
- **CUDA 确定性实测**：在 `RTX 4060 Laptop GPU` 上开启 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、关闭 TF32、`torch.use_deterministic_algorithms(True)` 时，`EvolveGCNH`（含 `GCNConv_Fixed_W`）在有边图与空边 `[2, 0]` 下的 `float32` 前向与反向传播均可确定性执行；重置显存峰值统计前须先调用 `torch.cuda.init()`。

## Goals / Non-Goals

**Goals:**

- 建立独立阶段化入口包 `benchmark/evolvegcn_h_comparison/`，完整实现 `P2-t008-evolvegcn-h-L6-H3-v1` 协议、`protocol-t008-evolvegcn-h.binding.json` 校验及三份研究计划 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json` 的原生解析与冻结。
- 直接复用 `benchmark/graph_method/models/evolvegcnh.py` 中的 `EvolveGCNH` 层、L6/H3 主切分与 `benchmark/nograph_baseline` 的数据/指标/覆盖定义，同时对齐 T006/T008 时序基线的 27 月 RMS 缩放、默认 Adam、全模型梯度裁剪 `1.0`、有限学习率筛选、`500..1200` 轮与同条件 continuation、readiness 门控、验证期 5% 按需对照触发判据、测试隔离与 saved-only `recompute`。
- 支持 `real`、`no_edge` 与 `shuffled`（`dds-v2` 保入/出度交换与 `summarize-shuffled` 三图平均）三种 `graph_mode`，并始终冻结原始源图非自环邻居覆盖掩码。
- 实现确定性 CPU/CUDA（`D:\venvs\benchmark-t008`）与独立账本 `p02-t008-evolvegcn-h-v1-20261211-01`（`research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json`），与 `T006` 及 `T008-LSTM` 账本双向隔离。
- 保持既有 `benchmark/graph_method/main.py`、`P01-T005` 历史产物与 `v1..v6` 纯时序代码完全不变。

**Non-Goals:**

- 修改 `benchmark/graph_method/` 任何文件、`benchmark/nograph_baseline/` 公开行为或 `benchmark/multivariate_time_series/` 任何代码。
- 扩展至 `r2`、`rate` 模式、`EvolveGCNO` 或 `T009` 职业共享图（`P2-occupation-skill-graph-v1` 留待 T010）。
- 运行任何真实正式实验、向 `research/reports/` 写入真实账本，或修改 `DELEGATION.md` 与 `research/` 下的任何研究文件。

## Decisions

### 1. 独立包 `benchmark/evolvegcn_h_comparison/` 架构与模块划分

- **方案**：新建独立包 `benchmark/evolvegcn_h_comparison/`，公开 CLI 入口为 `python -m benchmark.evolvegcn_h_comparison`（`__main__.py` -> `cli.py`），内部按职责分层：
  - 协议与配置：`protocol.py`、`plan.py`、`artifacts.py`、`resources.py`
  - 数据、图与模型：`data.py`、`graph.py`、`model.py`、`engine.py`
  - 状态与阶段流：`checkpoints.py`、`recovery.py`、`selection.py`、`diagnostics.py`、`stages.py`、`report.py`、`checks.py`、`runner.py`、`cli.py`
  - 默认输出根目录：开发模式为 `scratch/evolvegcn-h-comparison/`，正式模式为 `research/runs/`，选模/诊断块为 `<root>/blocks/`。
- **替代方案与理由**：
  - 方案 A（直接在 `benchmark/graph_method/main.py` 上叠装）：会破坏 `P01-T005` 兼容接口，且将大量 stage/ledger/recovery 耦合进旧教学基准脚本。
  - 方案 B（强行嵌入 `benchmark/multivariate_time_series/temporal/`）：时序包严格面向无 PyG/图结构的每节点独立 GRU/LSTM 与 `v1..v6` 回归契约，强行加入图构建、PyG 导入与 `no_edge`/`shuffled` 轴不仅污染 `runtime_source_paths` 和 `test_temporal*.py`，还存在跨版本回归风险。
  - 因此选择独立包并按纯函数/无 PyTorch 边界设计 `protocol.py`、`plan.py`、`checks.py`、`diagnostics.py`、`selection.py`、`stages.py`，确保 saved-only 检查（`recompute`、`compare`、`summarize-shuffled`）不依赖 `torch` 或 PyG，也不读取原始 Parquet。

### 2. `EvolveGCNH` 模型安全复用、参数量 `315` 校验与全序列 BPTT 更新语义

- **方案**：
  - `model.py` 在构造模型时安全加载 `benchmark/graph_method/models/evolvegcnh.py`（通过显式文件路径或受控模块加载保证不触发 `benchmark/graph_method/main.py` 且不修改该文件），装配 `self.recurrent = EvolveGCNH(num_of_nodes=num_nodes, in_channels=6)` 与 `self.linear = nn.Linear(6, 3)`，前向计算 `raw, next_weight = self.recurrent(x, edge_index, edge_weight, weight)` 后接 `self.linear(F.relu(raw))`。
  - 启动前断言 `num_nodes >= 6`（满足 `TopKPooling` 选择 `in_channels=6` 个摘要节点的硬前置条件），并校验 `sum(p.numel() for p in model.parameters()) == 315`（`initial_weight` 36 + `select.weight` 6 + `GRU(6,6)` 252 + `Linear(6,3)` 21）。
  - 训练期按时间顺序遍历 19 个训练窗口 `0..18`：每轮起点 `weight = None`（由 `initial_weight` 开始），对每个窗口 `t` 用缩放输入 `X_t / s` 与目标 `Y_t / s`（`float32`）前向得到 `pred_t` 与 `weight`，累加 `mean((pred_t - Y_t / s)^2)`；19 个快照全部累加完毕后除以 `19` 执行一次 `backward()`、`clip_grad_norm_(model.parameters(), 1.0)` 与一次 Adam `step()`（`betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False`）。
  - 验证遍历（窗口 `21`）、固定参数重评（`init`/诊断轮/`best`）及报告阶段测试遍历（`24..27`）均在各自遍历起点将 `weight` 重置为 `None`，反变换 `prediction = s * model_output` 后在 `float64` 原始单位计算指标；选模按验证原始单位 MSE 最低（精确平局取最早轮）深拷贝模型与优化器 CPU 快照。
- **替代方案与理由**：`benchmark/multivariate_time_series/temporal/engine.py` 按单窗口独立更新（每轮 19 步），而 `EvolveGCN-H` 的核心机制在于跨连续时间快照演化权重 `W`（见协议 §2.2“保持 EvolveGCN-H 的跨快照顺序递归遍历与每轮更新方式”与 `graph_method/main.py:run_split`）。因此保持每轮跨 19 个快照递归演化并在遍历结束做一次全局平均梯度的更新步，既忠实于 `EvolveGCN-H` 架构定义又严格满足 RMS 缩放与 `max_norm=1.0` 梯度裁剪对齐要求。

### 3. 三粒度（`r0`/`region`/`r1`）数据与发布图加载、覆盖掩码与三种 `graph_mode`

- **方案**：
  - 需求数据通过 `p01_data.load_demand(data_name, mode="count", demand_path=..., allow_r1=True)` 加载，按各自整数键 `(r0_id|region_id|r1_id, skill_id)` 严格升序排列；发布模式分别断言 `2335`/`16345`/`32690` 节点、上下文 `{0}`/`0..6`/`0..13`、技能 `0..2334`、36 个连续月列 `2021-01..2023-12` 与 `context_ordinal * 2335 + skill_id` 稠密偏移等价性。
  - 图与覆盖在 `graph.py` 中直接实现支持 `r0`/`region`/`r1` 的 Parquet 读取与校验（要求 `context_column`, `row_id`, `col_id`，允许 pandas 导出残留 `__index_level_0__` 等非权重列，严格拒绝 `weight`/`frequency` 等独立边权列、自环行与未匹配端点；发布模式断言 `60804`/`218840`/`200736` 唯一无自环边、反向对称率 `1.0` 与上下文块隔离）。
  - 始终基于**原始源图**计算并冻结 `has_nonself_neighbor` 布尔覆盖掩码（发布图覆盖数 `314`/`2185`/`3756`）及 27 月训练观察期活跃度分组掩码。
  - 三种 `graph_mode` 构图行为：
    1. `real`：全部唯一有向无自环边 `[2, E]`，统一二值边权 `ones(E, dtype=float32)`（已验证三组发布图均无重边，二值边权与源行重数完全等价）；禁止 `--shuffle-seed`。
    2. `no_edge`：传入空非自环边 `zeros((2, 0), dtype=int64)` 与空边权 `zeros((0,), dtype=float32)`，由 `EvolveGCNH` 内部 `GCNConv_Fixed_W(normalize=True, add_self_loops=True)` 自动插入自环与对称归一化 `D^-1/2 A_hat D^-1/2`；禁止 `--shuffle-seed`；仍保存原始源图覆盖掩码用于分组对比。
    3. `shuffled`：要求 `--shuffle-seed 0|1|2`，调用或复用与 `benchmark.graph_value_skeleton.shuffle` 完全一致的 `dds-v2` 算法（`10*E_ctx` 接受交换、`500*E_ctx` 尝试上限、`4096` 批量提议、`PCG64(SeedSequence([shuffle_seed, context_id...]))`）在各上下文内部生成保入/出度双边交换图（已实测 `r1` 三种子均在 ~18.6s 完成），将结果边集 `graph/edges.npy`（或等价 `.npz`）与完整逐上下文审计写入运行目录，并暴露 `summarize-shuffled` 子命令计算同模型 seed 下 `shuffle_seed 0,1,2` 的三图平均 MAE 与 MSE。
- **替代方案与理由**：未直接修改 `benchmark/nograph_baseline/coverage.py`（因其受 `nograph-baseline-entry` 规格限定 `r0/region/r2`），而是在新包 `graph.py` 中实现与 P01 完全同口径的覆盖掩码并传 `allow_r1=True`，从而做到零破坏且支持 `r1` 与小型非稠密 fixture。

### 4. 计划解析、学习率筛选、对照冻结绑定、同条件 continuation 与按需触发判定

- **方案**：
  - **计划解析与默认文档链**：`plan.py` 解析配置 JSON，当省略 `protocol_documents` 时默认补齐 `("research/phases/P02/protocol-t008-evolvegcn-h.md",)`，使研究侧 `t008-{r0,region,r1}-evolvegcn-h-v1-cuda.json` 原样可用；校验 `graph_mode` 属于 `{"real", "no_edge", "shuffled"}`、`learning_rates` 为 `{1e-3, 3e-3, 1e-2}` 非空唯一子集、`epochs` 在 `500..1200`、诊断点含 `10`、`tail_start_epoch` 与 `epochs` 且 `tail_start_epoch <= floor(0.8 * epochs)`；`formal` 模式经 `protocol-t008-evolvegcn-h.binding.json` 及文档 Git 归一化 SHA256 双重校验。
  - **选模与对照学习率绑定**：`real` 筛选计划要求 `len(learning_rates) >= 2`（初始三份计划均为 `[0.001, 0.003, 0.01]`），`select` 接收对应全部 candidate（`seed 0`, `candidate_role=screening`, `repeat_role=a`），按最佳验证原始单位 MSE 择优（精确平局取较小学习率），胜出运行作为 `0/a` 链接。针对 `no_edge` / `shuffled` 内部对照（协议 §3.3 要求使用与 `real` 相同的冻结学习率），允许计划直接声明单元素 `learning_rates: [frozen_lr]`，并由 `select --reference-selection <real_selection.json>`（或显式单候选冻结）核对学习率与真实图胜者一致后冻结，无需重复筛选其他学习率。
  - **Continuation 与 Cohort 一致性**：`resume` 支持中断恢复与向 `500..1200` 更高目标轮数同条件 continuation，cohort 校验绑定 `scientific_version`、`dataset`、`mode`、`model`、`graph_mode`、`shuffle_seed`、`plan_sha256`、`tier_id`、数据源/键哈希、环境与账本身份，严格禁止跨 `graph_mode` 或跨 `shuffle_seed` 混用或延续。
  - **按需对照触发判据（仅验证集）**：`diagnose`（及 `stage`）支持可选 `--gru-reference <path>` 与 `--ridge <path>`（读取同粒度 `GRU`/`SharedRidge` 验证期 JSON 指标与身份校验），结合内建计算的 `LastValue` 验证原始单位 MSE，计算 `best_ref = min(MSE_GRU, MSE_LastValue)` 与 `rel_gap = (MSE_EvolveGCNH - best_ref) / best_ref`（对 3-seed `a` 均值与中位数分别记录），输出 `control_trigger: {"eligible": learning_ready and (mean_gap <= 0.05 or median_gap <= 0.05), "mean_relative_gap": ..., "median_relative_gap": ..., "best_reference_name": ..., ...}`。该计算绝对不读取测试窗口标签。

### 5. 确定性 CUDA（`D:\venvs\benchmark-t008`）与独立账本三方隔离

- **方案**：
  - `model.py` 与 `artifacts.py` 沿用并加强确定性控制：`set_determinism` 在 CUDA 下设置 `CUBLAS_WORKSPACE_CONFIG` 默认 `:4096:8`（仅接受 `:4096:8` 或 `:16:8`）、禁用 `matmul.allow_tf32` 与 `cudnn.allow_tf32`、启用 `torch.use_deterministic_algorithms(True)`、单线程设置；`runner.py` 在训练计时前调用 `torch.cuda.init()` 与 `torch.cuda.reset_peak_memory_stats()`，结束后记录 `peak_cuda_allocated_bytes`、`peak_cuda_reserved_bytes` 与 `peak_rss_bytes`（Windows 下通过 `GetProcessMemoryInfo` 测量）。
  - `resources.py` 固定绑定本协议专属账本常量：
    - `T008_EVOLVEGCNH_BATCH_ID = "p02-t008-evolvegcn-h-v1-20261211-01"`
    - `T008_EVOLVEGCNH_LEDGER_PATH = p01.REPO_ROOT / "research" / "reports" / "p02-t008-evolvegcn-h-execution-20261211-01" / "ledger.json"`
  - 仅首次合法正式 `preflight` 在该路径不存在时创建账本并生成唯一 `ledger_id`；所有后续正式阶段强制校验账本路径、`batch_id` 与 `ledger_id` 一致，并显式拒绝任何与 `T006`（`p02-t006-effective-20261108-01`）或 `T008-LSTM`（`p02-t008-lstm-v6-20261210-01`）账本的交叉使用。成本门按冻结绑定执行：10 轮样本 `<= 900s`、单次拟合 `<= 3600s`、保守外推 `1.3*(setup + 2*E*t)`、累计 `43200s`、可用内存 `>= 6 GiB`、RSS `<= 8 GiB`、可用磁盘 `>= 5 GiB`、采样间隔 `<= 5.0s`。

### 6. 单元测试、CUDA 冒烟与历史兼容性验证策略

- **方案**：全部测试在 `benchmark/evolvegcn_h_comparison/tests/` 中使用合成小型多上下文 fixture（`N >= 6`，含活跃度 0 与非零组、可交换有向边）、临时输出目录与 monkeypatch 隔离的临时账本路径完成，绝不写入 `research/reports/` 或触发真实正式运行；在 `D:\venvs\benchmark-t008\Scripts\python.exe`（RTX 4060 CUDA）上实测 `EvolveGCNH` 前向/反向、显存峰值记录、checkpoint 与 CUDA RNG 状态恢复一致性，并保留无 CUDA 环境的 `skip` 保护；同时运行 `benchmark/graph_method/tests`、`benchmark/nograph_baseline/tests` 与 `benchmark/multivariate_time_series/tests` 相关套件核验零回归。

## Risks / Trade-offs

- [Risk] `r1`（32,690 节点、200,736 边）在 19 个时间步全序列保留计算图进行 BPTT 时，RTX 4060 8 GB 显存或 `dds-v2` 打乱耗时存在内存/时间不确定性 → Mitigation：本变更在代码层实现精确的 `torch.cuda.init()` 后显存峰值记录、`8 GiB` 进程树 RSS 监控、10 轮样本（`900s`）及 `1.3*(setup+2*E*t)` 成本门；`r1` 三组打乱已实测每图 ~18.6s；真正执行 `r1` 正式实验时的实际可行性由研究侧按 `preflight` 与 10 轮成本门实测决定，不预先捏造 ETA。
- [Risk] Windows 非管理员环境下 `os.symlink` 权限不足（`WinError 1314`）可能导致符号链接测试报错 → Mitigation：涉及开发命名空间别名拦截的测试优先使用目录联接/路径解析或按平台权限显式检测/保护，避免无意义的权限阻塞同时保证路径解析防御真实有效。
- [Risk] `benchmark/graph_method/models/evolvegcnh.py` 依赖相对同级或外部 `sys.path` 才能导入 → Mitigation：在 `benchmark/evolvegcn_h_comparison/model.py` 中使用包安全的路径导入封装加载 `EvolveGCNH` 类（不修改 `benchmark/graph_method/` 源码且不破坏 `sys.modules` 中既有符号），确保在任意工作目录以 `python -m benchmark.evolvegcn_h_comparison` 运行均可正常加载。
- [Risk] `no_edge` / `shuffled` 对照与 `real` 主线之间发生学习率不一致、覆盖掩码不一致或错误延续 → Mitigation：在 `selection.py`、`diagnostics.py`、`recovery.py` 与 `report.py` 中强制校验证据中的 `graph_mode`、`shuffle_seed`、`coverage` 源图哈希与真实图冻结学习率参考，阻止跨分支混用或掩码重算。
