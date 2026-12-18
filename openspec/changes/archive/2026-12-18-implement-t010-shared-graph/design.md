## Context

唯一科学依据为 `research/phases/P02/t010-shared-graph-protocol.md`（D072，`P2-shared-graph-L6-H3-v1`），以及其中明确引用的 T007、T006 和 P02 判定定义。T007 的同设备约束由 T010 §4 替代。T009 图冻结身份以 `research/reports/p02-t009-20261107-01/report.md` 及其审计为准。

现有实现的适配依据如下。

- `benchmark/multivariate_time_series/published_graph_comparison/model.py` 已实现全节点分块编码、等权 `NeighborIndex`、完整窗口的 loss 与跨块梯度。`engine.py` 在每个窗口更新一次，按验证最小 MSE 选择 checkpoint；其恢复身份含 device，latest checkpoint 尚需增加迁移所需的该轮原始验证预测与分段证据。`data.py` 已有训练/验证列投影、`TEST_ACCESS` 和训练期掩码。`stages.py` 的历史三样本、跨粒度与同设备准入不能直接用于 T010。`report.py` 已有四窗口报告及固定覆盖分组，但只处理一张真实图及其打乱对照。
- `benchmark/occupation_skill_graph/` 已输出独立技能表、规范无向边及 float64 权重、映射描述符。`data.array_sha256` 与 `canonical_key_sha256` 是两种既有规范摘要定义，`mapping.py` 提供上下文内复制依据。
- `benchmark/evolvegcn_h_comparison/ablation/state.py` 的 scientific identity、environment segments、sealed checkpoint 和 validation replay 提供移植设计参考；`cost.py`、`ledger.py` 和 `gates.py` 提供设备变化估时、累计费用与实际交付证据核验的参考。模型、粒度、重复矩阵和学习门属于 T012 自己的协议。
- 本机可见原 T007 r0 运行目录的 `fits/`、`validation/`、`report/` 和 T009 的 `artifacts/`；目前只检查了目录、元数据及读写实现。完整来源校验由拟实现的预检完成。二者大量数值产物不在 Git 跟踪范围，参见 `research/archives/index.md`。

## Goals / Non-Goals

**Goals**

- 一个具备完整独立状态生命周期的 T010 入口，将旧证据复用、冻结图计算、独立训练、设备迁移、报告与复算绑定到同一科学身份。
- 在本变更内部复用已有实现中语义相同的部分，形成可独立移植、可逐段核验、可由实际交付目录验证的产物。

**Non-Goals**

- T013、其他任务的实现改动或公共模块重构，历史产物格式升级，科研文档或科学条件修订。
- 其他粒度、其他切分、Jaccard、可学习 α、其他架构、直接职业输入与双图融合的训练。正式数据执行及研究验收另行授权。

## Decisions

### 1. 文件范围、依赖和调用入口

采用独立 Python 包 `benchmark/multivariate_time_series/shared_graph_comparison/`，由 `python -m benchmark.multivariate_time_series.shared_graph_comparison` 进入。下面按拟新增文件划分职责，实际仅增加本包实现、专属测试、执行说明和当前变更的 OpenSpec 工件。

| 新增文件（相对该包） | 参考来源及适配边界 |
| --- | --- |
| `__init__.py`, `__main__.py`, `cli.py`, `protocol.py` | T007 CLI/协议本地复制适配。独立 T010 版本、矩阵、purpose、路径、资源和阶段参数。 |
| `data.py` | 复制 T007 数据加载和测试访问守卫，绑定 r0 主切分及两图掩码。 |
| `historical.py` | T010 专用 T007 只读解析、预检、校验、历史预测索引、baseline 导入。 |
| `graph.py` | T009 冻结产物读取、技能层 shuffle、映射与审计、加权邻接索引。 |
| `model.py`, `engine.py` | 复制 T007 GRU、融合及窗口优化路径。在本包增加权重、完整有限性检查、初始化摘要、最新/最佳验证输出和恢复边界。 |
| `state.py`, `artifacts.py` | 参考 T012 状态/完整性封印与 T007 原子 I/O，采用 T010 独立身份与格式。 |
| `resources.py`, `cost.py` | 复制 T007 资源监督与账本中适用部分，参考 T012 设备变更估时，适配独立单粒度、两样本、跨机账本。 |
| `stages.py`, `selection.py` | 复制 T007 阶段及选模机制的适用部分，改为 48 条矩阵与全部验证配对准入。 |
| `report.py` | 参考 T007 原始单位指标、配对收益、分组报告和 T012 saved-only 完整性/判定检查，增加历史复算、两图覆盖、两图互补性及跨卡证据。 |
| `tests/`, `EXECUTION.md` | 专用 fixture、测试、验证入口与运行/迁移命令，均放在本包内。 |

允许直接只读调用语义相同的既有函数，如 T006 `temporal.model.set_determinism` 与 `temporal.engine.chunk_ranges`、P01 `nograph_baseline.metrics` 和数据/窗口常量、T009 `data.array_sha256`、`canonical_key_sha256` 与合适的映射函数。使用前确认它们的输入、精度、状态与副作用适合 T010。包含任务专属全局状态、输出路径、检查规则或需要改动的函数先复制到 T010 包再调整 import 和实现。T012 是恢复设计参考，所有 T012 专用协议、模型、账本和 gate 保持只读。整个 T010 不依赖 T013 的模块、目录、输出或开发分支。无需修改顶层 runner、公共依赖清单、`.gitignore`、已有测试或主协议。以明确的运行源码文件清单及实际 diff 核验边界，仓库其他任务的 HEAD 或文档变化只记来源。

运行路径约定为 fixture `scratch/t010-shared-graph/<run-id>/`（或经核验的独立临时目录），正式运行 `research/runs/p02-t010-shared-graph-<run-id>/`。Run ID、purpose、协议、账本身份在初始化时固定，解析绝对路径及 symlink 后检查目的地，防止覆盖历史输入及其他任务目录。各 run 内有 `inputs/`、`graph/`、`fits/<condition>/<attempt>/`、`cost/`、`validation/`、`report/`、`ledger.json` 和 manifest。复算结果使用明确的 T010 外部输出路径。脚本只通过显式参数接收历史目录及迁移来源，路径可重新绑定；任何传输不得写回来源。软件验证产物使用专属 fixture 空间，正式入口必须显式指定 formal 并使用固定配置。

该方案选择局部复制，因为 T007 现有阶段和状态身份与新协议有实质差异，直接修改会影响并行任务使用的接口。无副作用且无需适配的函数继续使用原实现，以减少分叉。已有 `recurrent-forecasting-entry` 能力只需增加 T010 要求。

### 2. 训练前历史身份检查与分阶段读取

历史入口绑定 `research/runs/p02-t007-r0-20261212T074123Z/`（仅根部 r0，排除 `region*` 子目录）。读取来源 `source-commit.txt`（r0 执行基准 `70b657aacfa39fd06cb660ea080855057bd32cc3`）、`source-files.txt`、`run.json`、`preflight.json`、`manifest.json`、`validation/records.json`、`validation/admission.json`、图/掩码证据及 `fits/<slug>/summary.json`, `last.pt`, `validation-prediction.npz`。按 T007 的 slug 和 `predict_key` 解析完整 27 a/27 b 历史矩阵，逐条件验证原选轮次、原选择 α、配对 seed、图身份及重复回执。历史 self seed 0 a 的 checkpoint `best.model_state` 和验证预测/标签是每个新环境的推理基准，核对该最佳轮次与回执。历史原初始化定义读取其源码与设置，保存 seed 配对检查，不要求历史格式具有新设计的字段，禁止伪造缺失摘要。T010 新轨迹独立记录默认初始化摘要并按 seed 比较。

预检输出结构化逐字段对照表（期望、历史值、T010 值、结果、证据路径/摘要与差异），包括源数据 SHA-256、规范节点键摘要、36 月 schema 与训练/验证/测试起点、训练 RMS 及输入统计、活动及发布覆盖掩码身份、GRU 参数和全窗口优化设置。T007 环境是历史来源字段，按 T010 §4 的环境兼容原则处理。可使用历史 `report/predictions.npz` 和 `report/evidence.npz` 的文件清单、存在性、摘要作来源核对，测试数组内容和历史测试分数在准入前不解析。预检/fit/resume/validate 只投影前 30 月，数据、历史报告、基线和 NPZ 测试内容均受 T010 专用门约束。完整旧数据文件 SHA-256 的流式字节核对用于身份校验。

准入后读取 T007 的 `report/evidence.npz` 中 `keys`, `labels`, `coverage` 及活动掩码，将规范有序节点、每窗口起点、三个 horizon 及对应目标月与 T010 实际预测坐标逐项核验。T007 NPZ 按 `predict_key` 命名（`self-a0-s0`、`published-a0.5-s0`、`shuffled-a0.5-s0-g0` 等，b 带 `repeat-b-` 前缀），以原报告/回执关联数组位置，核对所有 labels、shape、索引、预测文件摘要及逐条件 scores。不能用相同 shape 证明同序，不能尝试排序来修复身份冲突。按 T007 原评分函数及报告规则复算旧 MAE/MSE/RMSE、分组与重复证据，对照旧 report 保存差异，保留 T007 自己的 α=0.5 与 α=1。LastValue 用相同可见输入的最后观测重复三步，并核验历史值。SharedRidge 优先复用身份相同的冻结预测（T007 `p01-r0-sharedridge-002.tar.gz` 有完整基线 manifest、split、labels 和预测），对照旧报告，校验基线训练/验证来源和测试期 label/index；使用现有冻结权重方式时同样核验其原选择身份。缺件/错位写明归档索引、缺件清单和具体阻断原因，等待补齐或解决身份冲突。历史预测可留在报告机，训练机只搬运预检证明与实际训练/迁移所需资料；报告机重做需要访问实际文件的核对。

### 3. 冻结图输入、打乱及权重索引

从 `research/runs/p02-t009-occupation-20261107-01/` 读取 `artifacts-sha256.json`、`artifacts/skills.npy`、`artifacts/candidates/cosine/{edge_index.npy,edge_score.npy,graph-hashes.json}` 及 `artifacts/targets/r0/{keys.npy,skills.npy,contexts.npy,mapping_cosine.json.json,population.json.json}`。正式输入须对应冻结报告的 manifest SHA-256 `6ada13a59b76ac0452481141be8126ce8fa308129eb33a12c31941a995de7f88`，规范数组 SHA-256 分别为 edge_index `66e602bd11f70a841b7be8707fd50e5496610c634762555360b7069e04cf436c`、edge_score `c9256d0ec3634a90ce1119900490bd0b7bdc11dc7059a495b792d146801e27c9`；完整 payload 清单见 T009 `audit.json`。检查 file byte SHA 与 T009 数组 payload SHA 的各自定义。edge_index 为 `[E,2]` 规范无向技能位置，edge_score 是 `[E]` float64，利用技能表映射实际 ID；正式 r0 有 2,335 技能，17,629 无向边，35,258 双向消息。fixture 使用非密集 ID、小型完整上下文与自有冻结身份。

在技能位置层保留边槽数组和边集合。每个 seed 新建 PCG64 RNG，先按小端/大端排序原始边，再循环：均匀无放回抽取两个不同槽，四端点互异时等概率选交叉连接方式，将新边端点规范化并用集合拒绝重复、自环；成功时更新原来的两个槽及集合，记录尝试/成功/拒绝数。达到 10E 成功立即结束，100E 尝试耗尽即保留失败审计。将最终边表排序后以同一个 RNG 对原始 float64 权重数组做 permutation 并按顺序赋值。固定记录 RNG 调用方式、边槽顺序和 NumPy 版本，使用相同版本可生成同一结果。此算法区别于 T007 的有向 DDS v2，故独立实现。保存四图边/权重、度、加权强度/变化、覆盖、六个两两边重叠统计（交集及率，注明分母）、交换计数、规范摘要。验证所有控制的度和权重多重集（float64 精确值）相等、四个边集不同、覆盖逐节点不变；不重选种子或降低交换目标。

先完成技能层图审计，再按每个上下文完整技能表复制，展开两方向，验证上下文一致及端点合法，不按本地需求过滤。按 `(target, source)` 稳定排序执行边，保存等权和加权表示的来源映射及执行摘要。对每个 destination 在 CPU 上用 float64 权重计算总强度和归一化系数，后转 FP32 缓存为与边顺序对齐的张量。运行 `m = zeros.index_add(target, hidden[source] * coeff[:,None])` 或经等价确定性检验的聚合操作，孤立行始终为零。原始非归一化权重、执行系数及对应摘要均保留。禁止旧图的自动去重或修复逻辑掩盖非法输入。

### 4. 窗口训练与验证冻结

复刻 T007 GRU 的 CPU 默认初始化后转 GPU，记录按参数名、dtype、shape 和 tensor bytes 的规范摘要；seed 相同的 16 条新轨迹（每 seed 8 条 a/8 条 b）摘要相等，每条创建独立 Adam、状态和 RNG。计算顺序固定为 canonical chunks 2048，完整隐状态拼接后聚合，`h + α*m` 接原线性头。明确用全节点全 horizon 缩放空间 MSE，分块仅控制编码而非独立优化，保留邻居端梯度；按 canonical 顺序累积完整窗口梯度，clip 一次、step 一次。α=0 走无消息路径，单位权重与 T007 同权重推理的等权路径在记录的浮点容差内一致。手算 weighted message 和 unchunked autograd 参考覆盖跨块、孤立、不同上下文和局部全零。

固定 400×19 个更新，逐窗口记录 loss、pre-clip norm、clipping、有限性、更新号；每轮保存原始单位 validation MAE/MSE 及用时、latest 状态预测；初始与选中固定参数下计算 train/val MSE、Zero 对比、末段 `b320`/`b400`（均零取零），按 T007 §3 记录有效性，历史自身学习准入证据复用，图分支异常按协议诊断保留。完整训练后独立验证每轮连续、更新数、模型权重与验证输出、配对初始摘要。对每条选择 epoch 1..400 最早最低 MSE；每个 α 的选择将每 seed 的 cosine 与三张 shuffled 的均值等权，再三 seed 等权，仅 a 参与。冻结选择 ID 绑定全部验证曲线、选中权重/预测及选择得分；所有 24 个 a/b 原始验证 MAE 归一化差 ≤1e-4，最大预测绝对差另记。只有重验冻结选择、完整矩阵、数字和配对门通过才发出报告/test access 许可；测试对全部相同条件再校验一次，失败记 pause 和测试证据，保留原选择。

### 5. 可移植恢复、分段记录和成本

延续 T012 科学身份与环境分段的实现思路，在 T010 本包定义 checkpoint 与 manifest。科学 ID 包含冻结协议及其引用文档内容、实际运行相关源码内容/差异、固定训练设置、数据与网格/掩码/缩放、实际图/权重/聚合索引、seed、α、repeat、初始化与 run/ledger ID。环境 ID 包含 host、目录、GPU 型号、ordinal、驱动、PyTorch、CUDA、cuDNN、实际确定性与精度标志，按每个执行分段记录。以运行相关源码清单内容和科学字段校验等价；Git commit、主机名、路径、设备编号或允许卡型变化不直接参与科学等同性判定。只接受两种指定 GPU 的正式训练；CPU fixtures 与实机 CUDA 探针有独立 purpose。记录 CUBLAS_WORKSPACE_CONFIG、随机源及 FP32、AMP/TF32 关闭等实际状态，不能把环境字段缺失默认为通过。

迁移流程（对应 `preflight` / `resume`）：

1. 保存/传输 T010 run identity、命令和配置、协议和相关源码快照/差异、输入清单（数据可在目的机另行定位）、图缓存、当前所有必要的 trajectory/attempt 文件、最新 checkpoint、验证记录、ledger 及 manifest。历史 seed 0 自身的最佳模型及验证证据单独携带。正式 T007 test NPZ 可以留在报告机。先核对文件摘要及 run/attempt/ledger 和 scientific ID，路径仅用于定位。每台新机实测 GRU 和 weighted graph 的真实 forward、backward、optimizer step 及数值有限，探针使用临时模型。实际重算 T007 seed 0 a best validation，比较与原预测对同一标签的归一化 MAE 差 ≤1e-4 和最大预测差。未通过禁止该环境继续训练。
2. `last.pt` 一次原子发布完整 epoch 边界：CPU 可移植 tensor payload、最新模型和 Adam moments/steps、Python/NumPy/Torch CPU 与 CUDA RNG、next_epoch、latest validation prediction/labels 或其明确绑定、best epoch/state/validation outputs、初始摘要、完整历史和更新记录、ledger linkage。用内容封印/文件摘要验证完整性，避免 sidecar 与 checkpoint 发布不同步（参考 T012 的原子封印）。临时文件或损坏文件不得成为恢复点。保留 checkpoint 发布轮次与 ledger 事务序号，重启对账处理已经计费但未提交训练轮的工作。禁止重复收费已提交的样本、历史段；中途失败或重新执行的时间应计费。
3. 先以 map_location CPU 加载，再显式映射模型、Adam 状态与 RNG 到目标 GPU，核验相同配置和完整性。用 latest state（epoch E，区别于 best）和同一 validation grid 复算预测，以 saved latest prediction 计算双方 MAE 并核对容差和最大预测差。探针及 replay 不产生正式训练更新，恢复最新 RNG 状态后才从 E+1 开始更新。记录起止 epoch、old/new 环境、摘要、回放统计、失败原因和用时。卡型/环境变化不要求二进制完全一致。失败保留原 checkpoint，在预算内允许新 attempt 从默认初始化开始，采用首次完成且通过所有身份/数值完整性校验的尝试作为该条件证据，依据运行完整性与尝试顺序，任何验证或测试成绩不得决定替换。超限重复不触发择优重跑，已完成且有效的轨迹继续复用。
4. 同一 run 单 worker 持有写入权；交接停止源端 worker，验证账本和 checkpoint 的最终摘要后才在目的机恢复写入。禁止源端和目标端同时更新同一 run/ledger；重入时识别在途/失败段与唯一 charge ID，保留所有已耗、失败、迁移、回放、报告和复算成本。迁移清单做相对路径与摘要，不以机器绝对路径绑定身份；显式保留原件和回执。

资源限制沿 T007 r0：1 worker/CPU thread、启动可用 RAM ≥6 GiB / disk ≥5 GiB、RSS 上限 8 GiB 且≤5 秒监控，单条 60 分钟，10 轮采样单条 15 分钟。T010 独立 8 小时累计主动执行上限，失败/中断/迁移检查/恢复/报告/复算都计入。先测 α=1 seed 0 a 的 cosine 与 shuffled cosine g0 各 10 轮，真实 CUDA 样本计时含完整 checkpoint I/O，`P = T10 + 2*(400-10)*median(t6..10)`，取两样本较大 P 作为初始估值，按条件扣除已执行拟合部分（样本不是额外轨迹）。准入及运行中用实测和剩余量重新评估 `spent + 1.3 * remaining_fit_projection <= 8h` 与单条上限。换卡保留原账本和保守估值，用新卡前 10 个完整训练轮的观测更新剩余投影，不足 10 轮不降低估值。按 epoch/卡型记录估计与实际成本，实时预算不足暂停。调度按 model seed、α 交错 cosine 与三个 shuffle 条件及 a/b；样本优先，后续执行顺序以身份、卡型分布和恢复需要决定。记录每条件实际设备/分段、跨卡 a/b 以及设备与分支完全重合的情况。跨卡回放和重复通过只能说明各自阈值内可比。

### 6. 报告与独立复算

保存统一坐标（有序 key、start、horizon、月份）、validation 和 test labels、各历史/新增预测数组与身份映射、训练期活动、发布图与 cosine 各自覆盖 mask，二者通过真实图固定并对所有方法共享。保留原始浮点预测和 float64 误差归约，主评价为未裁剪，另报负预测比例、截零误差。按 T007 `score_method` 与 P01 `metrics` 生成各 a、LastValue、SharedRidge 全格、每窗口/步长、活动度及两套 coverage 有/无邻居的节点数、元素数、占比和误差；空组显式标记。发布图维持原 α=0.5，cosine 自己选择 α；同时列两档的同 α 横向对照。按卡型记录训练和推理成本，跨卡段费用留原始分段信息。

对每 seed 与历史自己以及同 α 的三张 shuffled cosine MAE 算术均值分别计算收益。相对 B=0 保留绝对差/B 不可评估，保持完整三 seed 判定，无效比较不构成通过条件。两对照各 ≥2 正收益且中位数≥1% 与总体三 seed 平均 RMSE vs LastValue 恶化≤1% 共同构成总体判定。仅预设分组达到配对门时保留组内主张，整体 RMSE 约束与整体不通过原因仍报告。分组采用预先冻结的活动阈值及两套真实图掩码。对达标范围内，保存逐 seed、逐节点两图各相对自身绝对误差差值，检查发布图在 cosine 未改善的预设组中是否仍具有独立收益证据，保留发布图自身/打乱对照的组内配对结果。未达标记录不融合理由；仅有互补证据时输出进一步融合的研究候选，不启动融合。历史 test 已查看、发布图截止未知、shuffle 同时改变拓扑和权重、设备完全混淆条件、直接职业分布输入对照的缺席均进入主张范围说明。

复算从实际交付的 manifest 开始，校验每个必要路径及 digest，核查矩阵与 attempt 身份、每段账本、完整 epoch/update history、实际选中 checkpoint 的绑定、验证标签/预测、历史/新测试数组及两图 mask。根据保存曲线重新求最早 best 和 α、复算新旧验证与测试重复、旧分数、所有指标及 benefit/互补性判定，与原报告逐字段比较，并保存复算差异。时间、路径等运行描述作为已保存事实核验，不用新复算时钟替换原记录。复算读取保存证据、无需训练或原数据；可在报告机 CPU 上执行数组计算，运行时成本仍入 T010 账本（对 evidence snapshot 的只读校验与当前账本追加分开）。将实际交付文件清单和检查结果纳入外部回执。避免只凭 report.json 的成功状态或导入的汇总分数通过验收。

## Risks / Trade-offs

- 历史关键数值文件本地保存且未核验异地备份 → 从归档索引定位、明确传输、逐项身份检查；缺件与冲突暂停，保持历史物证。
- 真实图度分布可能使四图交换目标无法实现 → 保存失败审计和确切交换计数，停止，保留原冻结算法和上限。
- CUDA kernel、浮点归约顺序及不同驱动可能造成数值差 → 实际算子探针、T007 最佳权重锚点、latest 验证回放与独立重复；失败暂停，不调整科学容差。设备分布导致的条件可比性在报告显式呈现。
- 400 轮逐轮保存及 GPU 同步计时可能占较多成本 → 原子 latest 与独立 best/历史证据，测量实际 I/O，按冻结两样本方法与运行中估计及时停止。
- 模块局部复制产生后续分叉维护成本 → 标注来源、只调用稳定的既有只读函数，以专属测试验证适配与历史接口兼容。

## Migration Plan

本变更新增独立入口，无旧格式迁移。先在 fixture 完成完整矩阵、已知 weighted reference、历史对照错位/缺失、样本续跑、换路径、模拟两卡/跨实例恢复、失败回执与 saved-only 复算。核对 T007/T009/T012 相关既有 fixture 回归测试及文件范围，避免消费 T013 的开发产物。若具备合格实机，另用小型 fixture 记录 RTX 2080 Ti 与 RTX 3080 之间的 checkpoint 传输和恢复实证；否则标记具体未覆盖的设备/迁移路径，由未来获授权的正式预检实际核验，模拟全通过也不当成实机证据。交付状态以独立软件验证为依据，后续实际训练由研究侧授权；暂停时保留本包和 T010 产物，其他入口可独立使用。
