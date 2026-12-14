# P02-T008 r1/count/EvolveGCNH（real）有界块执行、控制触发判定与四窗口评估

类型：formal experiment / cross-architecture & control_trigger comparison。所属任务：P02-T008。
日期：2026-12-14，Asia/Shanghai。执行环境：当前 Windows 本机，`NVIDIA GeForce RTX 4060 Laptop GPU`（`8,585,216,000` bytes ≈ 8 GiB VRAM，CUDA runtime `12.1`，compute capability `[8, 9]`；`D:\venvs\benchmark-t008`，Python `3.11.9`、PyTorch `2.4.0+cu121`、PyTorch Geometric `2.8.1`、PyTorch Geometric Temporal `0.54.0`；确定性 `torch.float32`、关闭 `cudnn_allow_tf32` 与 `matmul_allow_tf32`、`deterministic_algorithms=true`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，单线程）。
基准提交：`c2045e6754efcb6bd6ae7f6c5cdd8e25f7d0b8ea`（分支 `fjw's-change`，叠加已归档 PASS 修复 `2026-12-14-repair-evolvegcn-h-report-ridge-tolerance`）。
协议：[EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md)（`P2-t008-evolvegcn-h-L6-H3-v1`，`protocol_sha256`: `31e8caed4139f91a41909e759d6c0db921b1d33d8a619a28b1c9f620ca2c4b5c`），计划：[r1 500 轮 CUDA 计划](../../phases/P02/t008-r1-evolvegcn-h-v1-cuda.json)（`plan_sha256`: `7666cc4743b59afc34a9e697550de600334fc06ddb3763e323dd0fc3dbf6d95d`），决定依据：[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)。

## 完成范围与过程记录

按 `P2-t008-evolvegcn-h-L6-H3-v1` 协议一次通过完成 `r1/count/EvolveGCNH` 真实发布图（`graph_mode=real`）500 轮档全部 7 步正式流程（零暂停、零失败）：

1. 正式 `preflight`（[preflight-r1-01](../p02-t008-evolvegcn-h-execution-20261211-01/preflight-r1-01/preflight.json)）：实测可用内存 `6,866,862,080` bytes（约 `6.40 GiB`）、可用磁盘 `44,783,251,456` bytes，一次通过。
2. `seed 0` 三学习率 `{1e-3, 3e-3, 1e-2}` 500 轮筛选（含第 10 轮成本门与单条 `recompute`）。
3. 验证原始单位 MSE 冻结 `select`（`lr=0.01`）。
4. `seed 1/a`、`seed 2/a` 拟合及 `a` 阶段门 `stage`（[stage-r1-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/stage-r1-real-500-20261214-01.json)，`a_stage_status="pass"`, `action="run_b"`）。
5. `seed 0/1/2` 独立 `b` 组重复拟合及完整 `diagnose`（`learning_ready=true`, `control_trigger.triggered=false`）。
6. 四窗口正式 `report` 与脱机纯 NumPy saved-only `recompute`（`passed=true`）。
7. `control_trigger` 未触发，按协议不展开 `r1` 空边（`no_edge`）与保度打乱（`shuffled`）对照，本报告同时明确声明**不主张 `EvolveGCN-H` 在 `r1` 存在图增益**。

### 数据与发布图覆盖身份

- **需求数据（`r1` count）**：[r1.parquet](../../../dataset/demand/r1.parquet)（`source_sha256`: `cde2c6a8ba7f9487a4e3208f434ccfd318856049ccfd52cbc28f7656ac58e1da`），`32,690` 节点 × `36` 月（`2021-01`–`2023-12`），`keys_sha256`: `0fccfb892e0dab994cab689123a56503cff25174cce93f86e7e67136bfd62b88`。主切分 `P1-count-L6-H3-v3/main`：训练起点 `0..18`（目标月 `2021-07`–`2023-03`）、验证起点 `[21]`（目标月 `2023-04`–`2023-06`，`98,070` 元素）、测试起点 `24..27`（目标月 `2023-07`–`2023-12`，`392,280` 元素）。统一 RMS 缩放因子为 `476.6524640693132`。
- **发布图（`real`）**：[r1.parquet](../../../dataset/graph/r1.parquet)（`source_sha256`: `68a510bbf6afc8ab660e7246681296fe69f9784bd6c8bbc046234444aecc72fa`），`14` 个上下文，`200,736` 条边（`symmetry_rate=1.0`，`source_edges_sha256`/`exec_edges_sha256`: `43f2ea5243cce0de7bd8618f041e0da8108ce3e8e3f5690093e822588318f2cd`），自环策略为 `added_inside_evolvegcnh_gcnconv`。
- **非自环邻居覆盖**（`p1-count-L6-H3-context-qualified-nonself-endpoints-v1`, `coverage_sha256`: `0263c0a6a05037281fd7d242e3e476906ae3c04cbae4e431402d10af393a96d6`）：覆盖节点 `3,756` / `32,690`（`11.4898%`），无非自环邻居节点 `28,934`（`88.5102%`）。
- **模型可训练参数量**：`315`。

## 拟合、选模与 Readiness 诊断

全部 8 条 500 轮正式拟合轨迹均一次完成，第 10 轮成本门、过程内存看门狗与单条 `recompute` 均全部通过。所有 8 条拟合的 CUDA 峰值已分配显存（`max_memory_allocated_bytes`）均为 `329,311,744` bytes（约 `314.06 MiB`），峰值保留显存（`max_memory_reserved_bytes`）为 `356,515,840` bytes（约 `340.00 MiB`）；进程峰值 RSS 介于 `1,446,932,480`–`1,460,449,280` bytes（约 `1.35–1.36 GiB`）。

### 1. seed 0 三学习率筛选与选模

| Seed | 学习率 | Role | 10 轮样本 / 中位数 (s) | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `0.001` | `a` / screening | `1.6354` / `0.14515` | 83.015 | 500 | `64,428.0529` | `33.2382` |
| 0 | `0.003` | `a` / screening | `1.6255` / `0.14696` | 83.266 | 498 | `20,722.7791` | `19.7829` |
| 0 | `0.01` | `a` / **screening 胜者** | `1.5832` / `0.13918` | 82.625 | 156 | **`15,895.7038`** | `17.5724` |

`select`（[selection.json](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-select-20261214-01/selection.json)，`selection_sha256`: `1815995406370c565e4a6696d49e3ea9b66ee6257fa4bc691a95b856530bcf72`）按最低原始单位验证 MSE 冻结胜者 **`lr=0.01`**，复用 `p02-t008-r1-evolvegcn-h-v1-real-500-s0-lr1e2-a-20261214-01` 为 `seed 0/a`。

### 2. 全矩阵 `a/b` 6 轨迹诊断与重复性门控

| Seed | Role | 10 轮样本 / 中位数 (s) | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE | 末段 `400→500` 相对下降 | 同 seed `a/b` 最大预测差 / 归一化 MAE 差 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `a` | `1.5832` / `0.13918` | 82.625 | 156 | `15,895.7038` | `17.5724` | `0.0000%`（pass） | — |
| 1 | `a` | `1.5908` / `0.14986` | 83.860 | 153 | `28,536.8682` | `25.0781` | `0.0000%`（pass） | — |
| 2 | `a` | `1.6604` / `0.15130` | 84.281 | 348 | `17,169.9768` | `21.0173` | `0.0000%`（pass） | — |
| 0 | `b` | `1.5622` / `0.14022` | 87.844 | 156 | `15,895.7038` | `17.5724` | — | `0.0` / `0.0` |
| 1 | `b` | `1.5306` / `0.14343` | 82.609 | 153 | `28,536.8682` | `25.0781` | — | `0.0` / `0.0` |
| 2 | `b` | `1.5536` / `0.14483` | 83.437 | 348 | `17,169.9768` | `21.0173` | — | `0.0` / `0.0` |

- **身份与完整性（`frozen_evidence_identity` & `complete_and_finite_trajectories`）**：全部 6 条 `a/b` 轨迹共享一致的数据、发布图、覆盖掩码、500 轮档位与 `lr=0.01`，均完成 500 轮有限值训练，`pass`。
- **确有学习（`definite_learning`）**：3 个 `a` seed 训练 MSE 较初始化下降 `94.99%–98.43%`（门槛 `>= 10%`），验证 MSE 较初始化下降 `95.02%–96.98%`（门槛 `>= 5%`），3/3 `pass`。
- **超越零基线（`beyond_zero_baseline`）**：相对 `Zero` 基线验证 MAE（`74.4807`），3 个 `a` seed 改善 `66.33%–76.41%`（门槛 `>= 5%`），3/3 `pass`。
- **末段稳定性（`budget_tail_stability`）**：3 个 `a` seed 的最优点均在第 153–348 轮取得，在 `400→500` 间相对改善率均为 `0.0%`（`<= 1%`），3/3 `pass`。
- **同条件独立重复（`a_vs_b_reproducibility`）**：3 对 `a/b` 在确定性 CUDA 下验证预测最大绝对差与归一化 MAE 差均为 `0.0`（门槛 `<= 1e-6`），3/3 `pass`。
- **Readiness 总结**：[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-r1-real-500-20261214-01/diagnostics.json) 判定 `learning_ready=true`，`stage_decision.action="report"`, `eligible=true`。

## `control_trigger` 判定与同粒度参考对照

按 [EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md) §4，`control_trigger` 基于**验证集原始单位 MSE** 将 `EvolveGCN-H` 与同数据、同主切分上的已有参考对比（未使用测试标签）：

| 模型 / 基线（`r1` 验证期） | Seed 0 / `a` MSE | Seed 1 / `a` MSE | Seed 2 / `a` MSE | 3-seed 均值 MSE | 3-seed 中位 MSE | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LastValue` | — | — | — | `14,535.5100` | — | 自身滞后参照 |
| `GRU`（[v5 报告](../p02-t006-r1-gru-v5-cuda-preflight-20261204-01/report.md)，3,459 参，CUDA） | `12,748.0008` | `13,202.8309` | `12,430.0316` | **`12,793.6211`** | **`12,748.0008`** | `best_reference_model` |
| `EvolveGCN-H`（`real`，315 参，CUDA） | `15,895.7038` | `28,536.8682` | `17,169.9768` | **`20,534.1829`** | **`17,169.9768`** | 本次实验（均劣于 `GRU` 与 `LastValue`） |

- `relative_gap_mean = (20,534.1829 - 12,793.6211) / 12,793.6211 = +0.605033`（高于 `GRU` **`+60.50%`**）。
- `relative_gap_median = (17,169.9768 - 12,793.6211) / 12,793.6211 = +0.342073`（高于 `GRU` **`+34.21%`**）。
- 均值与中位数相对差距均未落在 `5%`（`0.05`）触发阈值内（`gap_within_threshold=false`），因此 **`control_trigger.triggered = false`**，`recommended_controls = []`。
- **主张边界**：不触发 `r1` 空边或保度打乱对照；虽然 `EvolveGCN-H` 在 `r1` 的描述性测试整体 MAE（`25.4242`）低于 `GRU` 历史冻结单 seed 参考（`32.7487`），但其验证 MSE（及测试 MSE `60,017.08`）显著劣于 `GRU`（`12,793.62` / `39,002.60`），且在有图边覆盖节点上的测试误差（MAE `57.6343`, MSE `199,172.97`）反高于 `LastValue`（MAE `11.8188`, MSE `28,037.26`）与未覆盖节点（MAE `21.2429`, MSE `41,952.88`），因此**明确不主张 `EvolveGCN-H` 在 `r1` 存在图增益**。

## 四窗口正式评估与 Saved-Only 复算

四窗口正式测试报告（[report.json](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-report-20261214-01/report.json)）由冻结选模 `lr=0.01` 的 3 个 `a` 组模型（`seed 0` ep `156`、`seed 1` ep `153`、`seed 2` ep `348`）在测试期 `24..27` 共 `392,280` 个元素上生成；测试分数仅用于描述，未参与任何选模或门控决策。

### 1. 3-seed 集成测试指标与跨 seed 分布

- **3-seed 平均预测整体指标（`test_metrics.overall`）**：MAE **`25.4242`**，MSE **`60,017.0808`**，RMSE **`244.9838`**；负预测比例 `0.141317`（截断非负后 MAE `25.3747`、MSE `60,017.0250`）。
- **逐 seed 独立测试总体表现（`per_seed` & `per_seed_test_summary`）**：

| Seed | 最优 epoch | 测试 MAE | 测试 MSE | 测试 RMSE | 覆盖节点 MAE / MSE | 未覆盖节点 MAE / MSE | `balanced_activity_MAE` | `test_relu_zero_fraction` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 156 | `23.3644` | `58,616.2066` | `242.1078` | `57.1603` / `199,301.79` | `18.9773` / `40,353.43` | `16.6229` | `0.6595` |
| 1 | 153 | `36.9829` | `97,631.8466` | `312.4610` | `60.5601` / `200,000.60` | `33.9223` / `84,343.08` | `25.4117` | `0.4794` |
| 2 | 348 | `26.0724` | `62,705.0982` | `250.4099` | `55.8673` / `199,258.83` | `22.2046` / `44,978.69` | `18.4455` | `0.6130` |
| 3-seed 汇总 | — | 均值 `28.8066` / 中位 `26.0724` | 均值 `72,984.3838` / 中位 `62,705.0982` | — | — | — | — | — |

### 2. 总体、逐 Horizon 与逐窗口细分（3-seed 集成口径）

| 汇总 / Horizon / 起点 | 目标月份 | MAE | MSE | RMSE | 负预测比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| **四窗口合并（`overall`）** | `2023-07`–`2023-12` | **`25.4242`** | **`60,017.0808`** | **`244.9838`** | `0.1413` |
| `h1` | — | `20.9747` | `35,010.7892` | `187.1117` | `0.4193` |
| `h2` | — | `27.0774` | `76,909.9228` | `277.3264` | `0.0001` |
| `h3` | — | `28.2204` | `68,130.5304` | `261.0183` | `0.0046` |
| 起点 `2023-06`（`start=24`） | `2023-07`–`2023-09` | `27.4222` | `67,189.4304` | `259.2092` | `0.1416` |
| 起点 `2023-07`（`start=25`） | `2023-08`–`2023-10` | `25.3582` | `40,712.7984` | `201.7741` | `0.1422` |
| 起点 `2023-08`（`start=26`） | `2023-09`–`2023-11` | `22.3008` | `44,028.6022` | `209.8299` | `0.1404` |
| 起点 `2023-09`（`start=27`） | `2023-10`–`2023-12` | `26.6154` | `88,137.4922` | `296.8796` | `0.1412` |

### 3. 活跃度与发布图邻居覆盖分层及同口径测试基线对比

- **训练期活跃度分组（`activity_groups`）**：`high`（`12,899` 节点，`154,788` 元素）MAE `58.2362` / RMSE `388.0070`；`medium`（`3,568` 节点）`7.0885` / `38.8075`；`low`（`8,476` 节点）`4.4027` / `36.8332`；`inactive`（`7,747` 节点，同 `constant_train27`）`2.2355` / `20.1598`；`balanced_activity_group_MAE = 17.9907`。
- **发布图非自环邻居覆盖分组（`coverage_groups`）**：
  - `covered_nonself_neighbor`（`3,756` 节点，`45,072` 元素）：MAE `57.6343`，MSE `199,172.9714`，RMSE `446.2880`，负预测比例 `0.0195`。
  - `uncovered_no_nonself_neighbor`（`28,934` 节点，`347,208` 元素）：MAE `21.2429`，MSE `41,952.8821`，RMSE `204.8240`，负预测比例 `0.1571`。
- **同四窗口简单基线与历史架构测试参考**（`GRU` 报告为冻结单 seed 口径，`EvolveGCN-H` 报告为 3-seed 集成口径）：
  - `LastValue`（本次报告内同口径计算）：MAE `18.5812`，MSE `34,275.4669`，RMSE `185.1363`（`EvolveGCN-H` 相对改善率：MAE `-36.83%`，MSE `-75.10%`）；其中覆盖节点 `LastValue` MAE `11.8188`、未覆盖节点 `19.4591`。
  - `SharedRidge`（`lambda=1e-4`）：MAE `27.4715`，MSE `140,831.8269`，RMSE `375.2757`（`EvolveGCN-H` 相对改善率：MAE `+7.45%`，MSE `+57.38%`）。
  - `GRU`（`v5` `r1` 报告冻结 `seed 0`）：MAE `32.7487`，MSE `39,002.60`，RMSE `197.4908`。
- **Saved-only 脱机纯 NumPy 复算**：[recompute-r1-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-r1-real-500-20261214-01.json) 检查 `215` 个字段，`tolerance=1e-12`，`max_abs_diff=0.0`，`source_parquet_touched=false`，**`passed=true`**。

## 证据、独立账本与边界

- **拟合与报告产物**：
  - 筛选运行：`s0/lr=1e-3`（[s0-lr1e3-a](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s0-lr1e3-a-20261214-01/metrics.json)）、`s0/lr=3e-3`（[s0-lr3e3-a](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s0-lr3e3-a-20261214-01/metrics.json)）、`s0/lr=1e-2`（[s0-lr1e2-a](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s0-lr1e2-a-20261214-01/metrics.json)）、冻结选模（[selection.json](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-select-20261214-01/selection.json)）。
  - `a` 组确认：`s1/a`（[s1-lr1e2-a](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s1-lr1e2-a-20261214-01/metrics.json)）、`s2/a`（[s2-lr1e2-a](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s2-lr1e2-a-20261214-01/metrics.json)）。
  - `b` 组重复：`s0/b`（[s0-lr1e2-b](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s0-lr1e2-b-20261214-01/metrics.json)）、`s1/b`（[s1-lr1e2-b](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s1-lr1e2-b-20261214-01/metrics.json)）、`s2/b`（[s2-lr1e2-b](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-s2-lr1e2-b-20261214-01/metrics.json)）。
  - 阶段门、诊断、正式报告与复算：[stage-r1-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/stage-r1-real-500-20261214-01.json)、[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-r1-real-500-20261214-01/diagnostics.json)、[report.json](../../runs/p02-t008-r1-evolvegcn-h-v1-real-500-report-20261214-01/report.json)、[recompute-r1-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-r1-real-500-20261214-01.json)。
- **独立 `EvolveGCN-H` 账本**：[ledger.json](../p02-t008-evolvegcn-h-execution-20261211-01/ledger.json)（batch `p02-t008-evolvegcn-h-v1-20261211-01`，`ledger_id`: `72d096f89af24808b55d09d4303c137f`）。`r1` 块共产生 `13` 条条目（序号 28–40，一次通过无失败），本块耗时 **`691.594` 秒（约 11 分 32 秒）**；全批次累计 `41` 条实测条目，总耗时 **`2,459.940` / `43,200.0` 秒（约 41 分 00 秒，占预算 `5.69%`）**，剩余 `40,740.060` 秒（约 11 小时 19 分）。
- **边界与保存状态**：至此 `P02-T008` 计划的 `r0`/`region`/`r1` 三个真实发布图 `EvolveGCN-H` 500 轮正式实验块已全部完成（均未触发去图/打乱对照），连同此前 `r0/count/LSTM`（[D054](../../decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口)），全部实验证据已齐备，待研究侧最终验收并决定是否提交本地更改与将 `P02-T008` 标记为 `done`。当前 `region`/`r1` 产物与本次修复变更留在本地工作区，尚未 `git commit`、`push` 或封存。
