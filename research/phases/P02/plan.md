# 第二阶段计划：图是否带来额外预测价值

所属阶段：P02。生效日期：2026-10-18（P01-T008 完成时建立）。
更新时间：2026-12-19，Asia/Shanghai。阶段状态：`done`，见 [D079](../../decisions.md#d079-p02-验收与-p03-范围)。
后续范围见 [P03 计划](../P03/plan.md)。
科学协议：原始骨架沿用 [P01 协议](../P01/protocol.md) `P1-count-L6-H3-v3` 和 [D023](../../decisions.md#d023-t008-阶段验收与-p02-骨架范围)。T006 [v1](protocol.md) 对应历史首块，[v2](protocol-v2.md) 修订首块预算，[v3](protocol-v3.md) 冻结 r0 的 400 轮块，[v4](protocol-v4-region.md) 规定 region CPU 的分档预算，[v5](protocol-v5-parametric-gru.md) 定义 r0、region、r1 参数化 GRU 训练族，实际覆盖 region 和 r1 的 CUDA 执行。T008 采用 [v6 LSTM 协议](protocol-v6-t008-lstm.md)（`P2-effective-training-L6-H3-v6-t008-lstm`）与 [EvolveGCN-H 协议](protocol-t008-evolvegcn-h.md)（`P2-t008-evolvegcn-h-L6-H3-v1`）。各运行按原冻结版本解释，评价边界和适用范围见 §4。

## 1. 本阶段回答什么

使用同一个时序编码器，真实图相对自身分支与度保持打乱图，是否带来可重复、超过 §6.2 门槛的 MAE 收益；若没有，问题出在实现、尺度还是图语义。

这是 P01 留下的唯一核心问题（见 [P01 阶段汇总](../../analyses/p01-t008-stage-summary-20261018-01/report.md) §3）。本阶段**不**先给新模型命名，产出是"图收益出现在哪里"的证据。

D037 将后续范围扩展为：先建立有效的时序学习，再检验发布图在不同融合强度和架构下的增量，并构造、独立检验跨粒度技能关系。完整任务评价与训练期固定分组共同限定结论；发布图无稳定增量不排除继续检验新关系。

## 2. 原始骨架（T001–T003 冻结条件）

本节保留既有实验身份；T005 起的新条件须独立记录，不把本节改写成历史 run 使用过新配置。

- 编码器：每个节点一个 GRU，输入为 6 个月原始 count，hidden 32，取最后隐状态 `h_v`。
- 输出头：`Linear(32, 3)`，所有节点共享。
- 自身分支：`ŷ_v = W h_v + b`。
- 图分支：`h'_v = h_v + mean_{u ∈ N_in(v)} h_u`；孤立节点消息为 0，使其与自身分支完全一致；**不引入额外可学习参数**，两分支参数量相同（实现需报告实际参数量）。
- 图：发布图、上下文限定节点（协议 §4.2）；T002 已确认图完全对称，聚合按入边即可。
- 打乱图：在每个上下文内做保持入/出度序列的双边交换，验证度序列不变且边集改变；3 个打乱 seed（0,1,2）；每个模型 seed 用三图平均 MAE 构造对照（§6.2 #4），不挑最弱图。
- 数据、切分、活跃度/邻居掩码、`NaiveRef` 复用 P01 入口与常量，保证与 T004/T006/T007 同一身份。

## 3. 任务

| ID | 任务 | 状态 | 依赖 | 完成判据 |
| --- | --- | --- | --- | --- |
| P02-T001 | 实现骨架与打乱图 | done | T008 | OpenSpec `add-graph-value-skeleton` 归档 PASS 且研究侧接受实现就绪：[归档报告](../../../openspec/changes/archive/2026-10-19-add-graph-value-skeleton/verification.md)（2026-10-19T10:41:02Z）、[实现说明](../../../openspec/changes/archive/2026-10-19-add-graph-value-skeleton/implementation-notes.md)、[主规格](../../../openspec/specs/graph-value-skeleton/spec.md)、[D025](../../decisions.md#d025-p02-t001-实现研究侧验收与委托回收)。实现符合 D023 骨架口径（参数量 3,459、图分支无额外参数、保度打乱 3 seed、复用 P01 身份）；无正式 run |
| P02-T002 | 开发对照运行 | done | T001 | 原定三数据组、模型 seeds、方法/三图平均及独立重复矩阵已按 [D031](../../decisions.md#d031-p02-t002-研究侧验收与收尾)接受执行交付；[研究侧验收与清理判断](../../reports/p02-t002-closeout-20261022-01/report.md)、[执行入口](t002-execution.md)。完整数组仍在原执行根，本机未实机核验；不含 T003 图收益判定 |
| P02-T003 | 门槛判定与诊断 | done | T002 | 已按 §6.2 #1–#5 判定并完成失败诊断：[报告](../../reports/p02-t003-20261022-01/report.md)、[判定脚本/输出](../../reports/p02-t003-20261022-01/gate.json)、[诊断脚本/输出](../../reports/p02-t003-20261022-01/diagnose.json)。三组均未通过 #4/#5，无组级同时达标；诊断指向训练预算/尺度而非实现或图语义，边界见 [D032](../../decisions.md#d032-p02-t003-门槛未通过与诊断验收) |
| P02-T004 | 后续范围决定 | done | T003 | 用户按 [D037](../../decisions.md#d037-中期后图收益检验融合强度与跨粒度关系的路线候选) 接受四条路线，完成任务拆分与依赖、验收安排；本次计划修订为范围落盘依据，不代表新实验完成 |

### 3.1 D037 后续任务

任务状态与证据随实际执行维护。依赖指研究交付依赖，不要求所有任务串行，也不预设全部模型／图／粒度的交叉矩阵。上表 T001 的 T008 依赖指 P01-T008。

| ID | 任务 | 状态 | 依赖 | 验收 | 证据 |
| --- | --- | --- | --- | --- | --- |
| P02-T005 | 新训练条件与成本方案 | done | T004 | 明确 GRU/LSTM 的训练有效性检查、尺度／优化／更新预算候选、统一选模与搜索边界、三数据组开发顺序、设备／时间／内存上限及异常停止条件；给出协议兼容性和所需实现范围，形成后续可执行的条件方案 | [方案报告](../../reports/p02-t005-20261107-01/report.md)、[新协议](protocol.md)、[D038](../../decisions.md#d038-t005-新训练条件与成本方案) |
| P02-T006 | 多粒度 GRU 自身历史基线 | done | T005 | 按接受的版本化协议逐块完成r0、region、r1 三组 count 数据的 GRU 的有限选择、学习有效性判定、同条件 a/b 重复和适用的四窗口测试／可重算证据，经研究侧验收；未通过块按协议停止并保留诊断，不以软件 PASS 代替任务完成 | [v1 首块执行](../../reports/p02-t006-execution-20261108-01/report.md)、[v1 软件收尾](../../reports/p02-t006-software-closeout-20261108-01/report.md)、[v2 readiness 诊断](../../reports/p02-t006-v2-diagnosis-20261128-01/report.md)、[D041](../../decisions.md#d041-t006-v2-预算末段失败后的固定预算跟进候选)、[v3 软件验收与独立验证](../../reports/p02-t006-software-closeout-20261129-01/report.md)、[v3 r0/GRU 执行与测试报告](../../reports/p02-t006-v3-r0-gru-20261129-01/report.md)、[v4 region 首候选执行](../../reports/p02-t006-region-gru-v4-execution-20261202-01/report.md)、[v5 region GPU 执行与测试报告](../../reports/p02-t006-region-gru-v5-cuda-20261203-01/report.md)、[诊断摘要软件就绪验收](../../reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)、[D046 参数化协议](../../decisions.md#d046-t006-参数化训练族与同配置延长)、[v5 r1 GPU 执行与研究侧验收](../../reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md) |
| P02-T007 | 发布图对照与固定融合强度 | done | T006 | 在 r0 和 Region 的有效 GRU 条件下完成自身／真实／保度打乱对照及预定 alpha；同条件独立训练与重复、配对 seeds、验证选配置，按 §4.3 和 §5 报告总体和固定分组收益，判断是否有进入自适应融合的依据 | [D060](../../decisions.md#d060-t007-范围与图消融优先级)、[两粒度验收依据](../../runs/p02-t007-r0-20261212T074123Z/summary.md)、[比较协议](t007-published-graph-protocol.md)、[T006 基线与覆盖补查](../../analyses/p02-t006-baseline-followup-20261205-01/report.md) |
| P02-T008 | EvolveGCN-H 粒度扩展与架构比较 | done | T006 | 补充市场 r0 与职业大类 r1，核对既有地区证据的可比性；在可比条件下比较 LastValue、Ridge、GRU、EvolveGCN-H；LSTM 先在 r0 与 GRU 配对，按 [D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照) 的验证条件决定是否扩展，公开各模型训练／搜索成本；任何架构图增益主张须有其内部去图／打乱等受控证据 | [D062](../../decisions.md#d062-p02-t008-架构比较协议与首批-lstm-软件委托)、[D063](../../decisions.md#d063-p02-t008-lstm-参照在-r0-手动收口)、[D064](../../decisions.md#d064-p02-t008-研究侧整体验收与跨架构比较收口)、[v6 LSTM 协议](protocol-v6-t008-lstm.md)、[r0 LSTM 计划](t008-r0-lstm-v6-cuda.json)、[v6 LSTM 软件就绪验收](../../reports/p02-t008-lstm-software-closeout-20261210-01/report.md)、[r0/LSTM 执行与 D043 判定](../../reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)、[EvolveGCN-H 协议](protocol-t008-evolvegcn-h.md)、[EvolveGCN-H 绑定](protocol-t008-evolvegcn-h.binding.json)、[r0](t008-r0-evolvegcn-h-v1-cuda.json)/[region](t008-region-evolvegcn-h-v1-cuda.json)/[r1](t008-r1-evolvegcn-h-v1-cuda.json) 计划、[EvolveGCN-H 软件就绪验收](../../reports/p02-t008-evolvegcn-h-software-closeout-20261212-01/report.md)、[r0/EvolveGCN-H 执行报告](../../reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md)、[region/EvolveGCN-H 执行报告](../../reports/p02-t008-region-evolvegcn-h-v1-cuda-20261214-01/report.md)、[r1/EvolveGCN-H 执行报告](../../reports/p02-t008-r1-evolvegcn-h-v1-cuda-20261214-01/report.md)、[跨架构汇总分析](../../analyses/p02-t008-architecture-comparison-20261214-01/report.md) |
| P02-T009 | 跨粒度技能关系构造与审计 | done | T005 | 按首批职业子类共享图协议完成软件就绪接受、真实源与目标身份预检、构图及结构／趋势／成本审计，经研究侧接受后冻结少量待比较图；保留完整节点和时间边界，不以有行代替实际需求 | [构图协议](t009-graph-protocol.md)、[软件回收核对](../../reports/p02-t009-software-acceptance-20261107-01/report.md)、[真实图审计与冻结身份](../../reports/p02-t009-20261107-01/report.md)、[保存产物检查](../../reports/p02-t009-20261107-01/check.json)、[D051](../../decisions.md#d051-t009-真实图审计与首批候选冻结)；冻结 cosine，Jaccard 平分限制及暂不冻结理由见报告，无预测收益结论 |
| P02-T010 | 新关系图的独立价值与互补性 | done | T007、T009、T012 | 用有效时序骨架比较自身、发布图、新图及相应打乱对照；需要时加入直接输入场景分布的无图对照。先判定新图独立价值，再依据证据开展新旧图融合或记录不进入融合的理由；报告各自收益、代价与信息来源 | [v1 协议](t010-shared-graph-protocol.md)，[D073 软件就绪](../../decisions.md#d073-t010-软件就绪验收)，[r0 负结果](../../runs/p02-t010-shared-graph-20261219T015441Z/summary.md) |
| P02-T013 | r0 神经模型两折时间回测 | done | T006、T008、T012 | 按 §3.2 对照两折验证及开发评估，区分跨期与跨 seed 波动，交付可复算结果和主张边界 | [D078](../../decisions.md#d078-p02-t013-研究侧验收)、[r0 运行摘要](../../runs/p02-t013-r0-20261219-01/summary.md)、[跨折分析](../../analyses/p02-t013-r0-backtest-20261219-01/report.md)、[回测协议](t013-backtest-protocol.md)、[D070](../../decisions.md#d070-r0-神经模型两折时间回测)、[D076](../../decisions.md#d076-t013-两折回测协议冻结与优先推进)、[D077](../../decisions.md#d077-t013-软件就绪验收与委托回收)（软件） |
| P02-T011 | 阶段汇总与方法阶段范围决定 | done | T007、T008、T010、T012、T013 | 逐项关联证据、条件兼容性、成本与主张边界；依据 §5 决定进入 P03 的具体模块／节点范围，或调整／收敛路线，完成研究侧阶段验收 | [阶段汇总](../../analyses/p02-t011-stage-summary-20261219-01/report.md) |
| P02-T012 | EvolveGCN-H 图消融 | done | T007 | 先在 r0 上保留 TopK 与权重演化，按匹配训练条件、配对 seeds 和统一验证选模规则独立训练仅自环、真实发布图、保度打乱图，分别判断沿边传播与具体连边的贡献 | [D068](../../decisions.md#d068-t012-r0-研究侧验收)、[r0 结果](../../runs/p02-t012-r0-20261216T234336Z/summary.md)、[D067](../../decisions.md#d067-t012-软件就绪验收)（软件）、[D056](../../decisions.md#d056-evolvegcnh-图消融独立任务候选)、[D060](../../decisions.md#d060-t007-范围与图消融优先级) |

结合 T012 消融结果确定 T010 的架构和投入范围，并按 §4.4 核对共享图映射。即使发布图无收益，仍须独立检验新图。

T012 采用[消融协议 v2](t012-evolvegcnh-protocol.md)。§4.1 的同 seed 重复覆盖范围在本次开发比较中按 [D065](../../decisions.md#d065-t012-开发协议与抽样重复) 执行。

### 3.2 T013 两折时间回测

按 [P01 §8](../P01/protocol.md#8-少量时间数据下的验证策略) 的 A、B 折，在 r0/count 完整网格比较 GRU、LSTM 自身历史和 EvolveGCN-H 仅自环，保留 TopK 与权重演化。以 LastValue 为主参照，身份一致时直接引用 P01-T007 的 LastValue、SharedRidge 折内结果。两折均不引入发布图或共享图。

- 沿用 L6/H3。每折按拟合截止月重建窗口、预处理和活动分组，模型从头训练，配对 seeds 0、1、2。开跑前冻结候选、更新预算、重复与成本规则。仅用折内验证原始单位 MSE 选配置与 checkpoint，不带入主切分选优结果。两折选择全部锁定后再比较开发评估，禁止按评估结果挑 seed。
- 按折、模型及 seed 报告验证与开发评估 MAE、RMSE、相对 LastValue 的 MAE 收益及排名变化，列出各折跨 seed 均值、离散程度和最差表现。按 P01 §6.2，仅两折各自平均 MAE 收益均为正才支持跨期正收益。保留选模依据和可复算预测，负结果同样可验收。两折有时间重叠，仅作开发证据。

T013 采用[两折回测协议](t013-backtest-protocol.md)（`P2-t013-r0-backtest-L6-H3-v1`），全量 3-seed `a/b` 重复（44 条拟合）、两折统一锁定门控与软件交付检查见 [D076](../../decisions.md#d076-t013-两折回测协议冻结与优先推进)。

## 4. 条件身份与冻结边界

### 4.1 D037 新比较

- **保留的评价边界：** 按 [D044](../../decisions.md#d044-p02-后续实验粒度)，P02 后续预测实验先在 `r0`、`region`、`r1` 开展，其他目标粒度留待后期检验。T009 已冻结的共享图以 `r2` 训练期职业子类需求构造，适用边界见 §4.4。各组沿用 L6/H3 主切分、训练期分组与原始单位 MAE/RMSE、验证原始单位 MSE 选模、LastValue 参照，以及 P01 协议 §6.2 重复性和收益门槛。模型间可用不同合理训练配置。同一图增益比较的编码器、预处理、状态规则、训练与搜索预算须一致。
- **允许制定的新条件：** 输入／目标尺度、优化行为与按参数更新次数计的预算、LSTM 与所列 EvolveGCN-H 比较、固定 alpha、跨粒度新图。原始 count／200 epoch 不作为新比较必须沿用的条件；T005 已将首批 GRU/LSTM 条件写入新协议，alpha 集合及构图算法仍在相应比较前确定。
- **启动前明确：** T005 先定义有效性判据、有限候选与资源停止线；各比较启动前确定自己的数据范围、模型／图／seed 清单、成本和条件身份。开发优先沿用 seeds 0/1/2 与保度打乱三图平均；最终重点配置扩到 0..4 时单独记录。不得凭测试排名增加候选或挑选 seed／打乱图。
- **协议与可比性：** 预处理只拟合协议允许的训练历史；T005 新协议明确以统一 RMS 缩放替代首批神经模型的逐节点标准化公式，继承 P01 §3.3 的训练月份边界。改变科学计算定义须在新比较前形成新版本／补充协议，并逐项说明继承与修改内容；不覆盖 P01 协议、原 run 快照或原验收。旧结果仅在实现、数据、选模与状态等条件适用时复用，历史负结果与新条件结果分别报告。
- **CPU/GPU 预测分数：** 按 D047，数据、切分、模型定义与验证指标一致时，可以跨 CPU/GPU 对照预测结果，报告设备、精度和浮点／确定性设置即可。普通预测分数对照无需跨设备复跑。续跑身份、同块学习率候选池和成本估算各按原执行条件处理。[D047](../../decisions.md#d047-t006-gru-的-gpu-执行环境)
- **有效性与成本门：** 学习曲线、输出尺度、相对简单基线的行为及重复性共同用于检查时序学习是否有效；具体阈值在 T005 先定，不按测试表现事后放宽。不满足时先诊断并记录条件修订，不盲目扩大图比较；达到时间／内存上限时按预定规则暂停和交接。

### 4.2 T001–T003 原始冻结配置

| 项 | 开发 | 最终 |
| --- | --- | --- |
| 数据 | `r0`、`region`、`r2`（count） | 同 |
| 切分 | 主协议 L6/H3；窗口起点 0..18 / 21 / 24..27 | 同 |
| seeds | 0,1,2 | 0..4 |
| 方法 | 自身、真实图、打乱图（3 seed 平均） | 同 |
| 指标 | 总体 MAE（主）、RMSE（约束）、逐窗口/horizon/活跃度/邻居分组、负预测比例 | 同 |
| 参照 | `NaiveRef=LastValue`（三组，P01 已定） | 同 |
| 预算 | 每模型固定 200 epoch、Adam、hidden 32；正式比较前统一确认一次成本 | 同 |
| 重复 | 同 seed 至少两次；CPU 归一化差 ≤1e-6 | 同 |

以上为 D023 批次的原始条件，预算只允许在该批正式比较开始前统一调整，不按中间结果调整。D037 的后续实验另建条件身份，并在各新比较开始前冻结；不借新条件改写原批次。

### 4.3 T007 基线误差与覆盖对照

正式比较的训练条件、融合强度、选模、配对矩阵及成本门见 [T007 补充协议](t007-published-graph-protocol.md)。软件就绪依据见 [D054](../../decisions.md#d054-t007-软件就绪验收与委托回收)，r0 实测与恢复位置见[运行摘要](../../runs/p02-t007-r0-20261212T074123Z/summary.md)。

Region 成本采样的跨粒度准入修订已按 [D057](../../decisions.md#d057-t007-跨粒度环境可比性候选)完成[软件就绪验收](../../decisions.md#d058-t007-跨粒度准入修订的软件就绪验收)。

- 按 D048，在同一四窗口、节点、预测步长和训练期掩码上并列自身、真实、打乱图与 LastValue/Ridge，报告原始单位 MAE、MSE/RMSE、相对简单基线的差值及活动度分解。结果表同时列明训练损失、验证选模指标、主评价指标与推进门槛。图增益仍按 §5 的受控对照判断。[D048](../../decisions.md#d048-t006-基线补查与-t007-发布图覆盖口径) · [跨任务指标表与四窗口基线](../../analyses/p02-t006-baseline-followup-20261205-01/report.md)
- 启动前用图源 SHA-256 和规范节点顺序核对 r0、Region 的覆盖掩码。在所有方法中复用同一掩码，报告有／无非自环邻居的节点和预测元素数、占比、误差。缺失证据登记为未知。按 D015 披露发布图构建截止时间未知，主张限定于固定评测期。[覆盖映射与掩码](../../analyses/p02-t006-baseline-followup-20261205-01/report.md#发布图邻居覆盖) · [D015](../../decisions.md#d015-发布图使用范围与重建时机)

- 按 [D060](../../decisions.md#d060-t007-范围与图消融优先级) 取消本轮 r1 正式接入与运行。r1 仅有离线基线及覆盖证据。

### 4.4 T010 共享图适用边界

- 首批 cosine 以 r2 职业子类训练期需求构成定义技能间相似度。图在技能层固定，每个目标上下文复用同一边和相似度。T009 已审计 r0、region 和 r2 上的映射。若 T010 选择 r1，需用冻结图补做技能集、规范节点顺序及上下文内边映射的核对。[冻结图及目标身份](../../reports/p02-t009-20261107-01/report.md)
- 正式比较前确定相似度如何用于消息聚合及相应的打乱对照。冻结图适用于训练截止 2023-03 的主切分，训练期内部回测需逐折重拟合。完整产物位置见[归档索引](../../archives/index.md#p02-t009-真实构图与审计2026-11-07)。

## 5. 判定

**收束原则**　只有当新发现可能直接改变“图能否带来额外预测价值”的结论，且现有任务无法回答时，才考虑在 P02 追加任务。其余问题（如进一步调参、解释初始化波动或时间分布变化）记录证据和建议，留待后续阶段评估，不作为 P02 验收前提。

真实图必须相对自身分支**与**打乱图平均同时满足 §6.2 #4（≥2/3 seed 正、收益中位数 ≥1%），且总体 RMSE 相对参照恶化 ≤1%。只满足分组门槛时按 D006 限定主张，不升级为整体图收益。未通过时按 roadmap 第二阶段末段处理：先查实现、尺度与图语义，再决定改图来源或收敛为系统性评估，并暂缓门控与剪枝。

D037 后续比较继续遵守该边界：固定融合强度、架构比较和新关系检验属于 P02 的证据建立；跨模型排名不等于图增益，新关系增加的信息也不自动归因于图传播。对真实图与打乱对照比较时使用相同的融合与训练／选择规则。只有新图的独立价值已检验后才考虑融合；复杂门控与边选择进入 P03 前仍需收益证据和明确范围决定。

阶段完成条件：T005–T010、T012 和 T013 按各自判据交付证据并经研究侧接受，T011 完成综合判断及下一阶段／收敛范围决定；阶段完成不以必须出现正收益为条件。未完成任务如需延期或取消，须保留身份并记录决定，不能以删任务宣称完成。

## 6. 记录与保存

正式 run 使用 `research/runs/<run-id>/`，记录要求按协议 §6.1；检查报告放 `research/reports/`；阶段分析放 `research/analyses/`。实现委托登记在 [DELEGATION](../../../DELEGATION.md)，研究侧不代跑 OpenSpec。

需要新增／修改软件时使用现有 OpenSpec 工作流，并仅在真正启动时由研究侧登记委托；独立验证 PASS 是软件研究侧验收的证据，不代表实验或阶段已完成。保存事实以归档索引和 Git 历史为准。

## 7. 计划修订

- 2026-10-18：P01-T008 完成时建立；骨架、数据、seeds 与预算按 [D023](../../decisions.md#d023-t008-阶段验收与-p02-骨架范围) 冻结；P02-T001 的变更名预登记为 `add-graph-value-skeleton`；尚未启动，启动前先按规则登记委托。
- 2026-10-18（晚于建立）：用户决定启动 P02-T001，已按 [AGENTS.md](../../../AGENTS.md) 在 [DELEGATION](../../../DELEGATION.md) 登记 `add-graph-value-skeleton` 为 `open`，由 OpenSpec 侧执行 propose → apply → verify → archive；本表 T001 状态待归档 PASS 且研究侧接受实现就绪后更新。
- 2026-10-19：`add-graph-value-skeleton` 归档 PASS，研究侧按 [D025](../../decisions.md#d025-p02-t001-实现研究侧验收与委托回收) 接受实现就绪，T001 → `done` 并回收委托；无正式 run。T002 未启动，正式比较前须统一确认一次成本（§4）。
- 2026-10-19（T001 回收后）：用户授权启动 T002；开始本机环境准备与成本预检，T002 → `in_progress`。正式比较范围与预算仍按 §4，执行事实见[执行入口](t002-execution.md)。
- 2026-10-19（成本试跑后）：真实 r2 打乱 seed 0 在现有尝试上限内未完成成功交换目标，T002 → `blocked`；正式比较未开始。原因与后续修复范围见[批次报告](../../reports/p02-t002-20261019-01/report.md)及[交接](t002-repair-handoff.md)，不降低原完成条件。
- 2026-10-20（D027）：修复归档并接受软件就绪，回收委托；T002解除实现阻塞，恢复限时成本判断，正式矩阵须通过成本门。旧运行与科学配置不变。
- 2026-10-20（成本判断）：按D027与用户预定停止条件，当前路线预计无法在截止前完成，T002 → `paused`；诊断证据见[报告](../../reports/p02-t002-20261020-01/report.md)，不启动正式矩阵、不自动续跑，不降低原完成条件。
- 2026-10-20（D028）：用户重新授权r2运行窗口并允许D盘独立副本，r2正式顺序批次启动，T002 → `in_progress`。本批次只覆盖r2，不改变完整任务的r0/region依赖或科学验收门槛；全部r2拟合与检查成功后按用户要求提交推送。

- 2026-10-20（D029）：检查点变更独立PASS归档并研究侧验收，回收委托；r2使用新批次20-02重启，旧中断现场不变。T002仍in_progress，软件就绪不替代30次/51项检查及完整数据范围验收。

- 2026-10-22（D030）：r2执行块已全部通过并推送，用户要求完成region及r0；建立新组合批次顺序执行，T002仍in_progress，原完成条件不变。

- 2026-10-22（D031）：PR 合入后按用户要求完成研究侧交付验收与清理判断，T002 → `done`；证据及存储限制见收尾报告。T003/T004 保持 `todo`，P02 未结束，不改变科学配置或主张范围。

- 2026-10-22（T003）：用户授权执行门槛判定与诊断。按 §6.2 #1–#5 对三组作配对 seed 判定，全部未通过，且没有预注册分组同时满足自身与打乱对照；随后核对实现身份、学习进程、尺度与图覆盖。T003 → `done`，主张边界见 [D032](../../decisions.md#d032-p02-t003-门槛未通过与诊断验收)；T004 范围候选见 [D033](../../decisions.md#d033-p02-t004-范围候选)，未接受，未启动实验。

- 2026-10-22（T002/T003 关闭）：90 份正式 run 权重与训练历史、最终回执及旧中断批次材料随 [D034](../../decisions.md#d034-t002-模型与训练历史入库)入库，并由[正式 run 材料核验](../../analyses/p02-t003-formal-artifacts-20261022-01/report.md)复核（180/180 SHA256、输出上限、MAE 地板、步数估算）；T002/T003 无未决项，均保持 `done`。P02 只剩 T004 范围决定。

- 2026-10-23（D035）：用户因 2026-10-28 前提交中期报告，决定将当前结果作为报告截点并暂停研究推进；T004 → `paused`。未选择 D033 的重设训练条件或结束图收益路线，不改变已有实验、协议与验收，不自动续跑。

- 2026-11-06（D037）：用户接受全部四条后续路线，解除研究暂停，T004 → `done`；新增 T005–T011（均 `todo`），明确新条件与历史冻结条件的适用边界、依赖和验收。允许在新条件下改善训练、检验融合强度／架构与跨粒度新关系，复杂方法仍按证据推进；既有实验及其验收不变，本轮未启动实验或软件委托。

- 2026-11-07（D038）：用户要求启动 T005，完成现有能力核对、条件与成本方案及版本化新协议，T005 经 `in_progress` 后 → `done`。软件实现／独立验证、实际机器预检与成本测量留在 T006 启动步骤；未开始 T006 训练或 OpenSpec 委托，旧实验身份与验收不变。



- 2026-11-08（D039）：软件修复归档 PASS 并经研究侧接受就绪、关闭委托；依据原协议纠正 T006 从 `done` 为 `in_progress`，保留旧 r0 预实验及其局限，完整真实实验和研究验收仍待完成。未改科学定义或 T009，未启动正式重跑。

- 2026-11-08（真实执行）：用户授权启动首个 r0/GRU 块；按协议预算末段失败分支停止，T006 → `blocked`。解除需先明确版本化预算修订并重新取得适用的成本／有效性证据；候选见 D040，尚未接受。保留完整任务范围及旧证据，未生成新测试或展开其他块，T009 不变。

- 2026-11-08（D040 接受）：用户授权提交后继续，采用单独的固定 200 轮 v2 协议；v1 不覆盖。T006 保持 `blocked`，当前解除条件为相应软件归档独立 PASS、研究侧接受就绪，再重新预检与测量成本；没有启动新训练，T009 不变。

- 2026-11-28：`extend-effective-training-budget-v2` 归档独立 PASS，研究侧接受软件就绪并关闭委托。T006 仍为 `blocked`，等待按 v2 登记保守准备成本扣除、完成真实环境新预检与首候选成本门；没有启动训练，T009 不变。[研究侧验收](../../reports/p02-t006-software-closeout-20261128-01/report.md)

- 2026-11-28：按 v2 协议在原 batch/ledger 登记 900 秒保守准备成本扣除。T006 仍为 `blocked`，待选定正式执行环境完成 fresh preflight 与首候选成本门；无训练启动。[预算登记报告](../../reports/p02-t006-v2-budget-debit-20261128-01/report.md)

- 2026-11-28：用户选择当前 Windows 本机作为 v2 执行环境。fresh preflight 的协议、数据、依赖、磁盘和预算检查通过，可用内存未达 6 GiB 门槛，T006 继续 `blocked`；无拟合启动。[预检报告](../../reports/p02-t006-preflight-20261128-01/report.md)

- 2026-11-28：Windows 可用内存恢复后重跑 fresh preflight 并全部通过。T006 仍 `blocked`，下一步为首个 v2 r0/GRU 候选的第 10 轮真实成本门；训练尚未启动。[通过报告](../../reports/p02-t006-preflight-20261128-02/report.md)

- 2026-11-28：v2 r0/GRU seed 0、学习率 `1e-3` screening/a 候选完成 200 epoch，10 轮成本门通过；T006 → `in_progress`。第一候选不构成冻结选择或研究验收，下一步运行 `3e-3` 候选。[执行报告](../../reports/p02-t006-v2-execution-20261128-01/report.md)

- 2026-11-28：seed 0 的 `1e-3` 与 `3e-3` screening 候选均完成 200 epoch，按验证原始单位 MSE 冻结 `1e-3`；胜者链接复用为 repetition a。T006 继续 `in_progress`，下一步为 seed 1/a confirmation。[执行报告](../../reports/p02-t006-v2-execution-20261128-01/report.md)

- 2026-11-28：seed 1/a confirmation 因账本原子替换 WinError 5 在 epoch 144 暂停，保留父 run 和 checkpoint；以新的同版本 recovery 身份完成 epoch 145–200，得到 200 epoch 轨迹。T006 继续 `in_progress`，下一步为 seed 2/a。[执行与恢复报告](../../reports/p02-t006-v2-execution-20261128-02/report.md)

- 2026-11-28：seed 2/a confirmation 完成 200 epoch，成本门通过，reproduction 差异为 0。T006 继续 `in_progress`；三个 a 齐全，下一步按矩阵运行 seed 0/b，随后补 seed 1/2 b。[执行报告](../../reports/p02-t006-v2-execution-20261128-03/report.md)

- 2026-11-28：seed 0/b confirmation 完成 200 epoch，成本门通过；seed 0/a 与 b 的验证摘要指标相同，完整配对判定留待诊断流程。T006 继续 `in_progress`，下一步为 seed 1/b。[执行报告](../../reports/p02-t006-v2-execution-20261128-04/report.md)

- 2026-11-28：seed 1/b confirmation 完成 200 epoch，成本门通过；seed 1/a 与 b 的验证摘要指标相同，配对判定留待诊断流程。T006 继续 `in_progress`，下一步为 seed 2/b。[执行报告](../../reports/p02-t006-v2-execution-20261128-05/report.md)

- 2026-11-28：seed 2/b confirmation 完成 200 epoch，三个 a/b 对均通过重复门；section-5 诊断因三个 seed 的预算末段变化均超过 1% 而失败，`learning_ready=false`。T006 → `blocked`，不生成测试或自动加轮。[诊断报告](../../reports/p02-t006-v2-diagnosis-20261128-01/report.md)

- 2026-11-28：研究侧复核后提出 [D041](../../decisions.md#d041-t006-v2-预算末段失败后的固定预算跟进候选)：固定 400 轮 r0/GRU 有界跟进块，等待决定；T006 保持 `blocked`。[预算复核](../../reports/p02-t006-budget-review-20261128-01/report.md)

- 2026-11-29：`extend-effective-training-budget-v3` 归档独立 PASS，研究侧接受软件就绪并关闭委托。[v3 协议](protocol-v3.md) 已按 D041 定稿；实现 guard 读取该文件并校验冻结的 v2/v1 身份。当前 Windows 上 seed-0、`1e-3`、r0/GRU 首 screening/a 首次尝试在 epoch 0 前因系统 Temp 清理权限失败，11.67 秒已计入账本；失败 run 保留。新身份 `p02-t006-r0-gru-v3-s0-lr1e3-a-20261129-02` 的 fresh preflight 通过，epoch 6–10 中位数 0.26594 秒、10-epoch 样本 11.93 秒，成本门状态 `ok`，单 fit 估算 288.60 秒、七 fit 投影 3,730.66 秒；同一轨迹完成 400 epochs，验证 MSE/MAE 为 193,911.81/110.153，验证最优 epoch 240，saved reproduction PASS。T006 → `in_progress`，尚未选择学习率或完成 readiness；下一步对 seed-0、`3e-3` 第二候选 fresh preflight 并按同一预算规则执行。[研究侧验收](../../reports/p02-t006-software-closeout-20261129-01/report.md)；[失败 run](../../runs/p02-t006-r0-gru-v3-s0-lr1e3-a-20261129-01/report.json)；[完成 run](../../runs/p02-t006-r0-gru-v3-s0-lr1e3-a-20261129-02/report.json)

- 2026-11-29：D041 的 v3 r0/count/GRU 有界块完成两候选 selection、三 seed a/b、saved-evidence section-5、四窗口 formal report 及 saved-only recompute。所有 readiness gates 通过，`learning_ready=true`；T006 整体仍 `in_progress`。下一步由研究侧决定其余 region/r2/LSTM 范围及适用版本条件，不自动扩展 v3。[执行与诊断报告](../../reports/p02-t006-v3-r0-gru-20261129-01/report.md)

- 2026-11-29：根据 v3 r0/GRU readiness PASS，提出 [D042](../../decisions.md#d042-v3-r0gru-readiness-后的-t006-后续范围候选)，候选为先制定 region/count/GRU 独立版本化协议与软件 formal scope；尚未接受或启动软件/实验。T006 保持 `in_progress`。

- 2026-12-01（[D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)）：因 r2 预算压力调整 T006 职业粒度，将 LSTM 参照移至 T008。T006 仍在进行，T007 继续依赖 T006。

- 2026-12-01（D044）：确定后续预测对照优先使用三个计算开销较低的粒度，T008 的职业粒度改为 r1，其他预测目标留待研究后期评估。构图来源按 2026-12-05 用户确认的适用边界处理。

- `extend-effective-training-region-gru` 归档后，研究侧核对了[独立验证报告](../../../openspec/changes/archive/2026-12-01-extend-effective-training-region-gru/verification.md)记录的快照哈希。实现与测试内容匹配 `86e1b8e`，工件哈希匹配归档前路径，主规格差异与归档 delta 一致。研究侧接受 region 软件就绪，使用正式入口的配置校验函数核对[冻结绑定](protocol-v4-region.binding.json)，并回收委托。T006 保持 `in_progress`，下一步见[当前状态](../../state.md)。

- 2026-12-02：按冻结 D045 region 400 轮档启动 seed-0、`1e-3` formal screening/a。fresh preflight 与第 10 轮成本门通过，成本估算支持该档完整矩阵。执行在 epoch 366 被会话中断后，保留 parent 并以 parent-linked recovery 完成 400 轮，验证最优 epoch 346，saved metric reproduction PASS。seed-0 `3e-3` 候选两次 fresh preflight 均因可用内存低于 6 GiB 而停止，未启动拟合。执行报告记录 run、账本与资源证据。恢复过程中发现 formal region resume CLI 对 `args.model` 的缺失访问；软件修复留给 OpenSpec 工作流。T006 继续 `in_progress`，下一步为内存门通过后的 `3e-3` fresh preflight。

- 2026-12-02（续）：seed-0、`3e-3` fresh preflight 在内存恢复后通过，前 10 轮成本样本完成，但单 fit 估算 8,266.114 秒、区块投影 53,481.435 秒，均未通过 D045 成本门，run 在 epoch 10 保存为 `paused/cost_stop`。region 400 轮档停止，不执行恢复、a/b 重复、readiness 或四窗口测试；T006 保持 `in_progress`，研究侧需依据成本证据决定后续范围。

- 2026-12-02（D046）：研究侧接受参数化 GRU 训练族协议，允许在 `r0`、`region`、`r1` 的 `count/GRU` 范围内登记学习率、目标 epoch 和同配置 continuation，保留所有学习、末段、重复、测试隔离和资源门槛。后续软件支持、region resume bug 修复和独立验证登记为 OpenSpec 委托；未启动新训练。

- 2026-12-03（D047）：用户授权继续 T006 并允许使用 GPU。研究侧将 GPU 作为独立执行环境，要求新的 device/CUDA/PyTorch provenance、成本样本和 fresh preflight；已有 CPU region run 不续接到 GPU，待软件修复与 CUDA 环境就绪后重新运行 GPU 计划。

- 2026-12-03：`parameterize-effective-temporal-gru` 已同步主规格并归档。研究侧核对[独立 PASS](../../../openspec/changes/archive/2026-12-03-parameterize-effective-temporal-gru/verification.md)、验证快照和 CUDA 实机证据，接受 D046/D047 软件就绪并回收委托。T006 的正式运行和研究验收见[当前状态](../../state.md)。

- 2026-12-04：`repair-temporal-diagnostics-identity` 已通过独立验证、同步主规格并归档。研究侧按 D046/v5 核对摘要修复、报告入口合成回归及归档验证 basis，接受本项软件就绪并回收委托。T006 仍为 `in_progress`，r1/count/GRU 的计划登记与预检仍是下一步；未改 region GPU 历史结果或 T006 整体验收条件。[软件就绪验收](../../reports/p02-t006-diagnostics-identity-closeout-20261204-01/report.md)

- 2026-12-04：r1/count/GRU 完成冻结选择、学习有效性和独立重复检查、四窗口测试及保存产物复算，研究侧接受 r1 块。r0、region 和 r1 的证据满足 T006 验收条件，T006 → `done`。后续图对照见 T007，架构参照见 T008。[r1 执行与验收](../../reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)

- 2026-12-05：按 D048 补查四窗口基线误差、r1 seed 2 末段证据及三粒度发布图覆盖。§4.3 登记 T007 的基线距离与覆盖报告口径。T006 保持 `done`，原运行按冻结版本解释。[补查报告](../../analyses/p02-t006-baseline-followup-20261205-01/report.md)

- 2026-12-05：合并两条研究分支，保留 T006 与 T009 各自的验收和证据。按用户澄清更新 D044 的预测粒度范围，登记 T010 的共享图适用边界（§4.4）。

- 2026-12-10（[D062](../../decisions.md#d062-p02-t008-架构比较协议与首批-lstm-软件委托)）：按用户确认定稿 T008 两份协议（[v6 LSTM 协议](protocol-v6-t008-lstm.md)含 D043 事前 5% 收束门槛及冻结绑定，[EvolveGCN-H 协议](protocol-t008-evolvegcn-h.md)确立新旧口径分列与按需触发去图/打乱对照规则），并完成本机 `RTX 4060 Laptop GPU` 独立 CUDA 环境（`D:\venvs\benchmark-t008`）冒烟就绪。登记首批软件委托 `extend-effective-temporal-lstm-t008` 为 `open`（预规划 `add-t008-evolvegcn-h-comparison` 待其关闭后再登记）。T008 保持 `todo`，尚未修改源码、启动训练、封存或 commit/push。
- 2026-12-10（委托回收）：`extend-effective-temporal-lstm-t008` 已同步主规格并归档独立 PASS，研究侧核对 2,745 项验证快照及主规格差异后接受 `v6` LSTM 软件就绪并关闭委托（[DELEGATION](../../../DELEGATION.md) → `closed`）。T008 保持 `todo`，尚未启动正式训练、未创建真实 T008 账本、未改动历史证据、未封存或 commit/push，下一步待授权启动 `r0/count/LSTM` 正式预检与执行。[软件就绪验收](../../reports/p02-t008-lstm-software-closeout-20261210-01/report.md)
- 2026-12-11（D053）：冻结 [T007 发布图补充协议](t007-published-graph-protocol.md)，将组内公平对照、验证选择、重复与成本门落实为正式入口的研究输入。等待软件提案与后续运行。
- 2026-12-11（`r0/count/LSTM` 正式执行与 [D063](../../decisions.md#d063-p02-t008-lstm-参照在-r0-手动收口) 收口）：按 `v6` 协议与 `RTX 4060` CUDA 环境完成 `r0/count/LSTM` 400 轮档 7 条拟合、readiness 诊断、四窗口测试与 saved-only 复算，T008 → `in_progress`。D043 对照显示均值验证 MSE 改善 `+3.38%`、中位数改善 `+8.26%`（超过 5% 阈值），但 LSTM 跨 seed 方差大且验证/测试 MAE 略弱于 GRU；用户按 D063 决定在 `r0` 手动收口，不再扩展 `LSTM` 至 `region`/`r1`，下一步筹备并登记第二条委托 `add-t008-evolvegcn-h-comparison`。随本次授权本地提交保存（提交身份由 Git 历史追溯），未推送或封存。[r0/LSTM 执行与 D043 判定](../../reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)
- 2026-12-12（D054）：接受 T007 软件就绪并回收委托。实测待启动，T007 保持 `todo`。
- 2026-12-12：按用户授权启动真实 r0，T007 → `in_progress`。成本准入通过，停止在三条 10 轮样本结束处。[运行摘要](../../runs/p02-t007-r0-20261212T074123Z/summary.md)
- 2026-12-12（D055）：r0 对照完成研究侧验收，T007 继续 `in_progress`。见 [r0 研究侧验收](../../decisions.md#d055-t007-r0-研究侧验收)。
- 2026-12-12（`EvolveGCN-H` 委托回收）：`add-t008-evolvegcn-h-comparison` 已同步主规格并归档独立 PASS，研究侧核对 1,001 项验证快照及主规格 8 项需求后接受 `EvolveGCN-H` 软件就绪并关闭委托（[DELEGATION](../../../DELEGATION.md) → `closed`）。`P02-T008` 保持 `in_progress`，尚未启动 EvolveGCN-H 正式实验或创建真实账本，下一步待授权依次启动 `r0`、`region`、`r1` 真实发布图正式预检与拟合；随本次授权本地提交保存（提交身份由 Git 历史追溯），未推送或封存。[软件就绪验收](../../reports/p02-t008-evolvegcn-h-software-closeout-20261212-01/report.md)
- 2026-12-13（D058）：接受跨粒度准入修订的软件就绪并回收委托。T007 保持 `in_progress`，待原批次的 Region 重新预检和真实成本采样。[研究侧验收](../../decisions.md#d058-t007-跨粒度准入修订的软件就绪验收)
- 2026-12-13（D059）：Region 正式对照完成研究侧验收。T007 保持 `in_progress`，r1 执行范围待决定。[研究侧验收](../../decisions.md#d059-t007-region-研究侧验收)
- 2026-12-13（[D060](../../decisions.md#d060-t007-范围与图消融优先级)）：考虑预算及目标架构的证据需求，T007 按已验收的 r0 和 Region 范围转为 `done`，原协议和判定门槛不变。新增 T012，优先准备 r0 消融。
- 2026-12-13（[D061](../../decisions.md#d061-图消融与阶段验收依赖)）：T010 和 T011 均增加 T012 为前置，阶段验收纳入目标架构的图消融证据。
- 2026-12-14（`r0/count/EvolveGCNH` 真实图正式执行）：按 `P2-t008-evolvegcn-h-L6-H3-v1` 在本机 `RTX 4060` CUDA 环境下完成 `r0/count/EvolveGCNH`（`real`）500 轮档全部 7 步正式流程：预检、三学习率筛选并按验证原始单位 MSE 冻结 `lr=0.003`、3-seed `a/b` 拟合与完全一致重复性验证（`learning_ready=true`，账本 14 条实测共 `1,085.705s`）、四窗口正式测试评估（3-seed 集成总体 MAE `564.0001` / MSE `4,782,934.0821`）及 saved-only `recompute`（163 项 0 误差 `passed=true`）。`control_trigger` 检测验证 MSE 均值（`1,307,235.1780`）与中位数（`1,654,942.2430`）均远劣于 `r0/GRU`（`187,697.1127`，相对差距 `+596.46%` / `+781.71%`），故未触发 `no_edge`/`shuffled` 对照，明确不主张在 `r0` 存在图增益。`P02-T008` 保持 `in_progress`，下一步待用户确认是否先本地提交 `r0` 结果或继续开展 `region` 与 `r1` 正式实验；尚未 commit/push/封存。[r0/EvolveGCN-H 执行报告](../../reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md)
- 2026-12-14（`r0` 提交及 `region/count/EvolveGCNH` 第 1–5 步与修复委托）：已将 `r0/count/EvolveGCNH` 产物与科研记录完成本地提交（`c2045e6`，未推送）。随后完成 `region/count/EvolveGCNH`（`real`，500 轮 CUDA）第 1–5 步：`preflight-region-01`（`16,345` 节点、`218,840` 条边、覆盖 `2,185` 节点 `13.37%`）、三学习率筛选冻结 `lr=0.01`（val MSE `31,591.6667`，MAE `37.9476`）、3-seed `a/b` 拟合（`seed 1/a` `20,047.5648`、`seed 2/a` `23,168.6136`）及完整 `diagnose`（`learning_ready=true`，`a/b` 差 `0.0`，`control_trigger.triggered=false`：相对 `region/GRU` `13,681.7169` 的均值/中位差距为 `+82.26%` / `+69.34%`）。第 6 步运行 `report` 时因 `benchmark/evolvegcn_h_comparison/data.py:442` 使用 `np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0)` 校验 `SharedRidge` 往返精度报错 `"SharedRidge test target layout does not match ReportArrays"` 受阻；只读核查确认系约 `1.8e4` 量级计数值在 `float64` 标准化/反标准化 1–2 ULP 舍入所致（`region` 最大绝对差 `3.64e-12`、超 `1e-12` 计 4 项，`r1` 最大 `3.64e-12`、超 `1e-12` 计 5 项，相对误差约 `2e-16`）。按方案 A 已在 [DELEGATION](../../../DELEGATION.md) 登记在途修复委托 `repair-evolvegcn-h-report-ridge-tolerance`（`open`），未修改源码、未启动 `r1`、`P02-T008` 保持 `in_progress`。
- 2026-12-14（委托回收与 `region/count/EvolveGCNH` 完成）：`repair-evolvegcn-h-report-ridge-tolerance` 归档独立验证 PASS（`1,007` 项快照及 `data.py` 指纹 `953d764d...` 一致，主规格已同步），研究侧核对确认仅修改往返容差与清除冗余 `return` 死代码后回收并关闭委托（[DELEGATION](../../../DELEGATION.md) → `closed`）。随后复用已落盘的 `region` 拟合与诊断产物补跑四窗口正式 `report`（3-seed 集成测试总体 MAE `41.9293` / MSE `50,832.2005` / RMSE `225.4600`）与脱机 saved-only `recompute`（187 项 0 误差 `passed=true`），账本本块耗时 `682.641s`。明确不主张 `EvolveGCN-H` 在 `region` 存在图增益；`P02-T008` 保持 `in_progress`，接续推进 `r1/count/EvolveGCNH` 正式实验。[region/EvolveGCN-H 执行报告](../../reports/p02-t008-region-evolvegcn-h-v1-cuda-20261214-01/report.md)
- 2026-12-14（`r1/count/EvolveGCNH` 完成）：在本机 `RTX 4060` CUDA 环境下一次通过完成 `r1/count/EvolveGCNH`（`real`，500 轮）全部 7 步正式流程：`preflight-r1-01`（`32,690` 节点、`200,736` 条边、覆盖 `3,756` 节点 `11.49%`）、三学习率筛选冻结 `lr=0.01`（val MSE `15,895.7038`，MAE `17.5724`）、3-seed `a/b` 拟合与完全一致重复性验证（`learning_ready=true`，`a/b` 差 `0.0`，本块账本 13 条实测 `691.594s`；三粒度累计 `41` 条 `2,459.940 / 43,200.0s`）、四窗口正式评估（3-seed 集成测试总体 MAE `25.4242` / MSE `60,017.0808` / RMSE `244.9838`）及脱机 saved-only `recompute`（215 项 0 误差 `passed=true`）。`control_trigger` 检测验证 MSE 均值（`20,534.1829`）与中位数（`17,169.9768`）均劣于 `r1/GRU`（`12,793.6211`，相对差距 `+60.50%` / `+34.21%`），不触发 `no_edge`/`shuffled` 对照，明确不主张在 `r1` 存在图增益。`P02-T008` 保持 `in_progress`，待研究侧最终验收并随用户授权做本地提交。[r1/EvolveGCN-H 执行报告](../../reports/p02-t008-r1-evolvegcn-h-v1-cuda-20261214-01/report.md)
- 2026-12-14（[D064](../../decisions.md#d064-p02-t008-研究侧整体验收与跨架构比较收口) 研究侧验收与收口）：对照本表完成判据、D062 与 D063 逐项复核，补齐[跨架构汇总分析](../../analyses/p02-t008-architecture-comparison-20261214-01/report.md)（含验证期/四窗口测试期/覆盖分组对比、非负裁剪敏感性、`P01-T005` 历史原口径不可比对照与成本汇总），正式接受 `P02-T008` → `done`。随本次授权本地提交保存（身份由 Git 历史追溯），未推送远端或封存；后续可推进 T007。
- 2026-12-14（[D065](../../decisions.md#d065-t012-开发协议与抽样重复)）：冻结 T012 的开发矩阵、抽样重复和跨粒度、跨设备验收规则，减少重复开销及环境绑定。既有运行不变。
- 2026-12-14（[D066](../../decisions.md#d066-t012-训练条件与历史产物复用)）：T012 对齐 T008 验证选定条件，保留独立拟合并明确逐轮交付要求。
- 2026-12-17（[D068](../../decisions.md#d068-t012-r0-研究侧验收)）：按 r0 有效负结果完成 T012，T010 前置条件已满足。
- 2026-12-17（[D070](../../decisions.md#d070-r0-神经模型两折时间回测)）：新增 T013 验证跨期表现，纳入 T011 和阶段验收，不改变 T010 前置。
- 2026-12-18（[D071](../../decisions.md#d071-p02-收束原则)）：明确追加任务的条件，保留现有任务和验收要求。
- 2026-12-18（[D076](../../decisions.md#d076-t013-两折回测协议冻结与优先推进)）：用户决定优先推进 T013 并冻结 [r0 两折时间回测协议](t013-backtest-protocol.md)（固定 400/400/500 轮、折内 seed 0 选学习率、全量 3-seed a/b 重复共 44 条拟合、两折全锁定后解锁全 seed eval），登记软件委托 `implement-t013-r0-temporal-backtest` 为 `open`。当时 fjw2013 分支上 T013 与 T010 保持 `todo`，未启动训练，既有主切分结果与验收不变。
- 2026-12-18（[D077](../../decisions.md#d077-t013-软件就绪验收与委托回收)）：`implement-t013-r0-temporal-backtest` 已同步主规格并归档独立验证 `PASS`，研究侧核对快照指纹一致后接受软件就绪并关闭委托。当时 fjw2013 分支上 T013 与 T010 保持 `todo`，未启动正式训练或提交，下一步待授权提交软件并执行 `r0` 两折正式预检与 44 条拟合。
- 2026-12-19（[D078](../../decisions.md#d078-p02-t013-研究侧验收)）：接受 `p02-t013-r0-20261219-01`（44 条 CUDA 拟合、18 对零误差重复、纯 NumPy 脱机 `recompute` 通过），`P02-T013` → `done`。
- 2026-12-19：合并 T010 与 T013 的并行验收记录，保留两项 `done`，下一步为 T011。T013 原决定 D072 至 D074 顺延为 D076 至 D078。
