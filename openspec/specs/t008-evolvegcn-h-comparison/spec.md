# t008-evolvegcn-h-comparison Specification

## Purpose

定义符合 `P2-t008-evolvegcn-h-L6-H3-v1` 的阶段化 EvolveGCN-H 跨粒度比较入口 `benchmark.evolvegcn_h_comparison`，涵盖协议绑定与计划解析、三粒度需求/图校验与固定非自环邻居覆盖掩码、EvolveGCN-H 模型复用与全序列优化、`real`/`no_edge`/`shuffled` 三图模式、完整阶段化命令流、隔离四窗口测试报告与 saved-only 复算、确定性 CUDA/CPU 运行时与独立账本，以及对既有代码与研究记录的非侵入隔离。

## Requirements

### Requirement: Protocol binding and plan resolution for T008 EvolveGCN-H
系统 SHALL 注册并校验科学版本 `P2-t008-evolvegcn-h-L6-H3-v1`，绑定权威协议文档 `research/phases/P02/protocol-t008-evolvegcn-h.md` 与冻结绑定文件 `research/phases/P02/protocol-t008-evolvegcn-h.binding.json` 的完整性及 Git 归一化（CRLF 转 LF）SHA256 哈希。入口 SHALL 解析并验证阶段化实验计划 JSON（含研究初始计划 `research/phases/P02/t008-r0-evolvegcn-h-v1-cuda.json`、`t008-region-evolvegcn-h-v1-cuda.json` 与 `t008-r1-evolvegcn-h-v1-cuda.json`），当计划文件省略 `protocol_documents` 字段时默认绑定 `("research/phases/P02/protocol-t008-evolvegcn-h.md",)`；计划 MUST 限定 `dataset` 属于 `{"r0", "region", "r1"}`、`mode == "count"`、`model == "EvolveGCNH"`、`graph_mode` 属于 `{"real", "no_edge", "shuffled"}`、`learning_rates` 为 `{1e-3, 3e-3, 1e-2}` 的非空唯一子集（`real` 筛选计划至少包含 2 个候选学习率，或已锁定单学习率对照计划绑定真实图冻结选择）、每个 tier 的 `epochs` 为 `500..1200` 整数且严格递增、`diagnostic_epochs` 严格递增且包含 `10`、`tail_start_epoch` 与 `epochs`、`tail_start_epoch <= floor(0.8 * epochs)` 且 `tail_end_epoch == epochs`。任何越界计划、未知字段或被篡改的协议绑定 MUST 在预留输出目录、启动训练 worker 或读取测试标签前显式拒绝。

#### Scenario: Research initial plans resolve and freeze
- **WHEN** 正式或开发请求加载 `research/phases/P02/t008-r0-evolvegcn-h-v1-cuda.json`、`t008-region-evolvegcn-h-v1-cuda.json` 或 `t008-r1-evolvegcn-h-v1-cuda.json`（均省略 `protocol_documents`，`graph_mode="real"`，`learning_rates=[0.001, 0.003, 0.01]`，`500` 轮，诊断点 `[10, 50, 100, 200, 300, 400, 500]`，末段 `400..500`）
- **THEN** 入口 SHALL 自动补齐默认协议文档链、生成规范化 plan snapshot 与 `plan_sha256`，并通过 `protocol-t008-evolvegcn-h.binding.json` 及协议文档哈希校验

#### Scenario: Out-of-scope plan or tampered binding fails preflight
- **WHEN** 计划声明 `r2`、`rate` 模式、非 `EvolveGCNH` 模型、越界学习率（如 `1e-4`）、`epochs < 500` 或 `> 1200`、缺少 `10` 或 `tail_start_epoch` 的诊断点、`tail_start_epoch > floor(0.8 * epochs)`，或者 `protocol-t008-evolvegcn-h.binding.json` / `protocol-t008-evolvegcn-h.md` 哈希与冻结值不匹配
- **THEN** 入口 SHALL 在预留任何输出目录或启动训练前报错拒绝，且不创建或篡改既有产物

### Requirement: Canonical demand, published graph validation and frozen neighbor coverage across r0, region and r1
系统 SHALL 支持 `r0`、`region` 与 `r1` 三个粒度的 `count` 模式需求表与 `dataset/graph/{r0,region,r1}.parquet` 图表加载，按各自整数键 `(r0_id, skill_id)`、`(region_id, skill_id)`、`(r1_id, skill_id)` 严格升序排列节点并校验 36 个连续月列（`2021-01..2023-12`）与有限非负值，遵循 L6/H3 主切分（训练窗口起点 `0..18`、验证起点 `21`、省略 `19,20,22,23`、四窗口测试起点 `24..27`）。对于发布数据与发布图，入口 MUST 断言节点数 `2335`/`16345`/`32690`（`skill_id` `0..2334`，上下文 `{0}`/`0..6`/`0..13`）、发布图列仅含上下文列与 `row_id`/`col_id`（禁止独立 `weight`/`frequency` 列，允许无业务语义索引残留列被忽略或校验）、唯一有向无自环边数 `60804`/`218840`/`200736`、反向对称率 `1.0` 与上下文块对角隔离，并依据原始发布图生成并冻结非自环邻居覆盖掩码（覆盖节点数分别为 `314`、`2185`、`3756`）及 27 个训练观察月（`2021-01..2023-03`）活跃度分组掩码。小型合成 fixture SHALL 支持相同列结构且不要求发布规模。不论运行 `real`、`no_edge` 还是 `shuffled` 图模式，评估掩码 MUST 始终冻结为同一原始源图的非自环邻居覆盖掩码。

#### Scenario: Published r0, region and r1 datasets and graphs pass canonical assertions
- **WHEN** 入口分别以 `r0`、`region`、`r1` 的 `count` 模式加载发布需求表与发布图
- **THEN** 节点排序与上下文隔离保持一致，发布规模（`2335/16345/32690` 节点、`60804/218840/200736` 边）及原始源图非自环邻居覆盖节点数（`314/2185/3756`）均通过校验并写入固定掩码

#### Scenario: Invalid endpoints, self-loops or non-dense fixture reordering
- **WHEN** 合成多上下文 fixture 乱序到达（如数值上下文 ID `10` 与 `2`）时节点与边按整数键升序对齐；当图包含未匹配需求节点的端点、自环源边、重复节点键或独立权重/频率列时
- **THEN** 合法乱序 fixture 产生与升序输入完全一致的张量与掩码，而非法图或需求表在训练启动前报错拒绝

### Requirement: Reused EvolveGCN-H architecture, traversal boundaries and scaled full-sequence optimization
系统 MUST 直接复用 `benchmark/graph_method/models/evolvegcnh.py` 中的 `EvolveGCNH(num_of_nodes=N, in_channels=6)` 层接 `F.relu` 与 `torch.nn.Linear(6, 3)` 输出头（当 `N < 6` 时 MUST 在建图或建模型前明确报错拒绝），且运行时实测可训练参数总量 MUST 严格等于 `315`。模型在每次训练遍历（`0..18`）、验证遍历（`21`）、固定参数重评及测试遍历（`24..27`）开始时 MUST 将递归图卷积权重状态重置为 `None`（由层内可学习 `initial_weight` 起步），仅在同一次遍历内部按时间顺序将前一个快照返回的演化权重 `W` 传入下一快照，禁止跨轮或跨切分残留状态。预处理 MUST 在 `float64` 上仅使用 27 个唯一训练观察月（`2021-01..2023-03`）计算统一 RMS 缩放标量 `s = max(1, sqrt(sum(y^2)/(N*27)))`，在缩放空间输入 `x / s` 与目标 `y / s`（`float32`）上按时间顺序前向遍历全部 `19` 个训练快照、累加 `19` 个快照的平均平方误差并除以 `19`（或等效求均值）后执行一次反向传播、全模型梯度 L2 裁剪 `max_norm=1.0` 及一次 Adam 默认超参（`betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0`, `amsgrad=false`）优化步；反变换 `prediction = s * model_output` 后在 `float64` 原始单位上计算验证与测试指标，并按验证原始单位 MSE 最低选择最佳不可变模型与优化器快照（精确平局取最早轮），同时在 `scores.json` 记录 `init`、全部诊断轮及 `best` 的固定参数训练/验证分数与每轮在线混合参数损失。

#### Scenario: EvolveGCN-H parameter count, state reset and scaled full-sequence optimization
- **WHEN** 在节点数 `N >= 6` 的有效 fixture 上运行多轮拟合
- **THEN** 实测可训练参数量为 `315`，验证观察变化不改变训练 RMS 标量与参数更新轨迹，每轮产生 `1` 次全模型梯度裁剪（`max_norm=1.0`）与 `1` 次 Adam 更新，并在每次验证遍历与最终测试遍历前将 `W` 重置为 `initial_weight`

#### Scenario: Validation MSE tie breaks to earliest epoch and small node count is rejected
- **WHEN** 某轮验证 MSE 与更早轮次精确平局，或节点数 `N < 6`
- **THEN** 选模保留更早轮次的不可变权重与优化器状态；而 `N < 6` 在初始化阶段即明确失败不进入训练

### Requirement: Graph modes real, no_edge and degree-preserving shuffled controls
系统 SHALL 在配置、命令参数与证据身份中显式支持三种 `graph_mode`：`real`、`no_edge` 与 `shuffled`。`real` 模式使用规范有向无自环二值图（边权 `1.0`）且 MUST 拒绝传入 `--shuffle-seed`；`no_edge` 模式移除全部非自环边（传入 `[2, 0]` 空边张量，仅保留 `GCNConv_Fixed_W` 内置自环与对称度归一化）且 MUST 拒绝传入 `--shuffle-seed`；`shuffled` 模式 MUST 显式指定 `--shuffle-seed` 为 `0`、`1` 或 `2`，按上下文在源边集上独立执行 `dds-v2`（`accept_target_factor=10`、`attempt_limit_factor=500`、`proposal_batch_size=4096`、`PCG64(SeedSequence([shuffle_seed, context_id...]))`）有向双边端点交换，确保每节点入度与出度严格不变、无自环、无重边、无跨上下文边且每个非空上下文边集必发生变化，并将自包含的打乱边数组与完整审计写入运行目录。配套 `summarize-shuffled` 子命令 SHALL 仅从已保存的三份 `shuffled` 运行证据计算同模型 seed 下 `shuffle_seed 0, 1, 2` 的三图平均 MAE 与 MSE，并保留各图明细与身份校验。

#### Scenario: No-edge and shuffled modes preserve fixed coverage mask and deterministic swap invariants
- **WHEN** 在同一多上下文 fixture 上分别运行 `real`、`no_edge` 与 `shuffled`（`shuffle_seed` `0, 1, 2`）
- **THEN** `no_edge` 不含任何非自环边且与 `real` 共享同一原始源图覆盖掩码；`shuffled` 在相同源图与 `shuffle_seed` 下可跨运行复现完全一致的规范边集、严格保持每个节点入/出度且 `summarize-shuffled` 输出精确的 `(MAE_0 + MAE_1 + MAE_2) / 3` 与 MSE 均值

#### Scenario: Invalid shuffle axes or incomplete shuffled cohort are rejected
- **WHEN** `real` 或 `no_edge` 传入 `--shuffle-seed`、`shuffled` 缺失 `--shuffle-seed` 或传入越界值、非空上下文无合法交换可做，或 `summarize-shuffled` 缺少任一 `0/1/2` 种子或混入不同模型 seed/数据源
- **THEN** 入口 SHALL 报错拒绝并保留清晰诊断信息，绝不将未改变的原图标记为 `shuffled` 或用子集均值替代三图平均

### Requirement: Staged selection, continuation, readiness gates and validation-only control trigger
系统 SHALL 提供完整的阶段化命令流：`preflight`、`fit`、`resume`、`select`、`stage`、`diagnose`、`report`、`recompute`、`compare`、`summarize-shuffled` 与 `budget-debit`。在真实图筛选路径下，`select` MUST 仅读取 `seed 0` 候选集（`{1e-3, 3e-3, 1e-2}` 中至少 2 个候选）的验证原始单位 MSE 择优冻结学习率（精确平局取较小学习率），并将胜出轨迹按链接复用为 `0/a`；对于内部对照（`no_edge` 与 `shuffled`），计划与 `select`/`diagnose` SHALL 支持直接使用从真实图冻结的单一学习率绑定并校验其学习率与真实图胜者一致。`resume` SHALL 支持同条件 parent-linked 中断恢复与从已完成低轮档（如 `500`）向同一系列更高目标轮档（`500..1200`）continuation，并严格拒绝跨 `graph_mode`、`shuffle_seed`、数据源、模型、设备或协议版本的延续。`diagnose` 与 `stage` SHALL 执行学习有效性门（至少 2/3 `a` seed 训练 MSE 降 `>= 10%` 且验证 MSE 降 `>= 5%`、相对 `Zero` 验证 MAE 降 `>= 5%`）、末段稳定性门（至少 2/3 `a` seed 在 `[tail_start_epoch, tail_end_epoch]` 内最佳验证 MSE 相对改善 `<= 1%`）与 `a/b` 归一化验证 MAE 重复门（全部 `0,1,2` 对均 `<= 1e-6`）；当传入同粒度 `GRU`（及可选 `SharedRidge`）验证参考证据时，`diagnose` SHALL 仅使用验证集原始单位 MSE 评估协议 §3.2 内部对照按需触发判据（`learning_ready == true` 且 3-seed `a` 平均或中位验证原始单位 MSE 相对同粒度 `GRU` 与 `LastValue` 中较优者的相对差距 `(MSE_EvolveGCNH - MSE_best_ref) / MSE_best_ref <= 0.05`），全程禁止访问测试标签。

#### Scenario: Learning-rate tie-break, control trigger evaluation and continuation isolation
- **WHEN** `seed 0` 在 `{1e-3, 3e-3, 1e-2}` 上的验证 MSE 出现精确平局时执行 `select`；当已完成 `500` 轮的轨迹向 `800` 轮同条件 continuation；以及当 `diagnose` 收到同粒度 `GRU` 验证参考 JSON 时
- **THEN** `select` 选择较小的平局学习率并链接为 `0/a`；`resume` 从父运行最后完整 epoch 延续且跨 `graph_mode`/`shuffle_seed` 延续被拒绝；`diagnose` 仅根据验证 MSE 计算触发判据（均值与中位独立判定、`<= 0.05` 为触发），且测试标签哨兵在整个过程中完全未被访问

### Requirement: Isolated four-window test reporting and saved-only checks
系统 MUST 在 `fit`、`resume`、`select`、`stage` 与 `diagnose` 阶段物理隔离四窗口测试标签（起点 `24..27`）。仅当 `diagnose` 返回 `learning_ready=true` 且所有 `a/b` 配对与条件绑定（含 `graph_mode` 与 `shuffle_seed`）校验通过后，正式 `report` 才允许构建测试窗口，恢复最佳权重并在 `float64` 原始单位上一次性评估 `24..27` 四窗口（`4*N*3` 元素），输出总体、逐窗口、逐预测步长、27 月活跃度分组、平衡活跃度 MAE、常量/非常量分组、上下文分组、冻结原始源图非自环邻居覆盖分组、负预测比例、单列非负裁剪诊断及相对 `LastValue`/`SharedRidge` 差值，并在运行目录保存自包含数组与清单。在计算测试基线预测时，`evaluate_report_baselines` 校验 `SharedRidge` 逐节点标准化再反标准化往返测试目标 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 与 `ReportArrays.test_targets` 的布局一致性时 MUST 使用同时包含相对容差与绝对容差的检查（`np.allclose(y_test_orig, targets, rtol=1e-12, atol=1e-12)`），以容忍大计数值（如 `~1.8e4` 量级）在 `float64` 往返中的 ULP 舍入误差，同时 MUST 对真实的布局错位或数值不一致继续抛出 `ProtocolError`（`SharedRidge test target layout does not match ReportArrays`）予以拒绝。`recompute` 与 `compare` MUST 在禁止源数据读取、禁止图重读且禁止 PyTorch/PyG 模型前向传播的条件下，仅凭已保存数组与元数据复算全部指标于归一化容差 `<= 1e-12`（同条件 `compare` 校验条件一致且归一化 MAE 差 `<= 1e-6`），并将结果写入单一、全新且不覆盖输入或既有报告的 JSON 文件。

#### Scenario: Incomplete readiness blocks test access while saved-only recompute succeeds offline
- **WHEN** 在 `learning_ready=false` 时尝试正式 `report`；以及在全部 `a/b` 就绪后完成 `report` 并切断源数据与模型前向接口执行 `recompute`
- **THEN** 未就绪正式 `report` 在访问测试标签前拒绝；完整报告后的 `recompute` 在 `<= 1e-12` 容差内精确复现全部总体、四窗口与覆盖分组指标，且所有输入文件字节保持不变

#### Scenario: Large-count SharedRidge target round-trip passes layout verification
- **WHEN** 在包含多上下文且计数值达到 `~1.8e4` 量级（例如 `17,849–17,981`）的数据上调用 `evaluate_report_baselines`，且 `stats.inverse_nodes_last(y_test_std.reshape(targets.shape))` 与 `ReportArrays.test_targets` 存在 `1–2 ULP` 舍入导致的超过 `1e-12` 绝对误差（约 `3.64e-12`，相对误差约 `2e-16`）但布局完全一致
- **THEN** 布局一致性校验 SHALL 通过并正常返回包含 `LastValue` 与 `SharedRidge`（形状与 `test_targets` 一致且为 `float64`）的基线预测字典

#### Scenario: Misaligned SharedRidge target layout is still rejected
- **WHEN** `ReportArrays.test_targets` 发生真实布局错位（如节点顺序或测试窗口顺序互换）或与标准化往返测试目标存在实质性数值偏差时调用 `evaluate_report_baselines`
- **THEN** 校验 SHALL 失败并抛出 `ProtocolError`，其错误信息包含 `SharedRidge test target layout does not match ReportArrays`

### Requirement: Deterministic CUDA/CPU runtime and isolated T008 EvolveGCN-H cumulative ledger
系统 SHALL 默认支持 CPU 并为已解析的 `P2-t008-evolvegcn-h-L6-H3-v1` 计划支持显式 `--device cuda` 确定性执行：强制 `float32` 模型算术、关闭 `torch.backends.cuda.matmul.allow_tf32` 与 `torch.backends.cudnn.allow_tf32`、启用 `torch.use_deterministic_algorithms(True)` 与 `CUBLAS_WORKSPACE_CONFIG`（`:4096:8` 或 `:16:8`）、单线程设置、完整 GPU/CUDA/PyG 环境绑定及显存峰值（`torch.cuda.init()` 后记录 allocated/reserved 字节）与进程树 RSS 监控。全部资源与成本上限 MUST 按冻结绑定生效：10 轮成本样本上限 `900s`、单次拟合上限 `3600s`、保守外推 `1.3 * (setup + 2 * E * t)`、累计有效墙钟上限 `43200s`（12 小时）、启动可用内存下限 `6 GiB`（`6442450944` 字节）、进程树 RSS 停止线 `8 GiB`（`8589934592` 字节）、磁盘可用下限 `5 GiB`（`5368709120` 字节）与监控采样间隔 `<= 5.0s`。正式运行 MUST 绑定独立累计账本 `batch_id = "p02-t008-evolvegcn-h-v1-20261211-01"` 与 `path = "research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json"`：仅允许首次合法正式 `preflight` 创建账本并生成 `ledger_id`，后续全部正式操作校验 `budget.path`、`budget.batch_id` 与 `ledger_id` 一致，并严格拒绝与 `T006` 账本（`p02-t006-effective-20261108-01`）及 `T008-LSTM` 账本（`p02-t008-lstm-v6-20261210-01`）的任何混用。

#### Scenario: First formal preflight initializes independent EvolveGCN-H ledger and rejects cross-ledger usage
- **WHEN** 在独立 T008 EvolveGCN-H 账本不存在时执行首次正式 `preflight`（可经测试 monkeypatch 临时路径），以及当正式请求或恢复显式传入 `T006` 或 `T008-LSTM` 的账本路径或批次 ID 时
- **THEN** 首次正式 `preflight` 创建包含非空 `ledger_id` 与 `batch_id == "p02-t008-evolvegcn-h-v1-20261211-01"` 的账本；跨账本请求在预留任何运行目录前被明确拒绝，且已有 `T006` 与 `T008-LSTM` 账本文件不受任何影响

#### Scenario: Deterministic CUDA smoke and RNG recovery
- **WHEN** 在具备可用 CUDA GPU 的环境下以 `--device cuda` 运行 `EvolveGCNH` 训练、中断并在 epoch 边界恢复
- **THEN** 前向/反向在 `float32` 下完成且关闭 TF32、记录显存峰值与 GPU 环境信息，恢复后继续训练与连续训练在既定数值容差内保持一致

### Requirement: Non-interference with legacy graph runner, temporal profiles and research records
新入口 `--purpose` SHALL 默认为 `development` 并将输出写入被忽略的 `scratch/evolvegcn-h-comparison/`（或未指向受保护目录的临时目录），任何解析后落入 `research/runs/`、`research/`、`experiments_archive/` 或源码/数据目录（含通过符号链接别名）的开发输出 MUST 在创建目录前拒绝。本变更 MUST 保持 `benchmark/graph_method/main.py`、`dataset.py`、`prepare_graph_data.py`、`models/evolvegcnh.py` 与 `P01-T005` 历史产物，以及 `benchmark/multivariate_time_series/` 下的 `v1..v6` 时序入口与既有账本完全不变。软件实现、单元测试与独立验证 MUST 仅使用合成 fixture 与临时/隔离账本，不得启动任何真实正式实验或修改 `DELEGATION.md` 与 `research/` 下的任何文件。

#### Scenario: Development namespace protection and legacy regression isolation
- **WHEN** 开发请求通过直接路径或符号链接别名试图写入 `research/runs/`；以及当分别运行新入口测试与既有 `graph_method`、`nograph_baseline`、`multivariate_time_series` 回归测试时
- **THEN** 越界开发输出在预留前被拒绝，所有既有入口与历史测试行为保持完全兼容，且工作区内 `DELEGATION.md` 与 `research/` 保持零修改
