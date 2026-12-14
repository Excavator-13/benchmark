# P02-T008 region/count/EvolveGCNH（real）有界块执行、控制触发判定与四窗口评估

类型：formal experiment / cross-architecture & control_trigger comparison。所属任务：P02-T008。
日期：2026-12-14，Asia/Shanghai。执行环境：当前 Windows 本机，`NVIDIA GeForce RTX 4060 Laptop GPU`（`8,585,216,000` bytes ≈ 8 GiB VRAM，CUDA runtime `12.1`，compute capability `[8, 9]`；`D:\venvs\benchmark-t008`，Python `3.11.9`、PyTorch `2.4.0+cu121`、PyTorch Geometric `2.8.1`、PyTorch Geometric Temporal `0.54.0`；确定性 `torch.float32`、关闭 `cudnn_allow_tf32` 与 `matmul_allow_tf32`、`deterministic_algorithms=true`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，单线程）。
基准提交：`c2045e6754efcb6bd6ae7f6c5cdd8e25f7d0b8ea`（分支 `fjw's-change`，叠加已归档 PASS 修复 `2026-12-14-repair-evolvegcn-h-report-ridge-tolerance`）。
协议：[EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md)（`P2-t008-evolvegcn-h-L6-H3-v1`，`protocol_sha256`: `31e8caed4139f91a41909e759d6c0db921b1d33d8a619a28b1c9f620ca2c4b5c`），计划：[region 500 轮 CUDA 计划](../../phases/P02/t008-region-evolvegcn-h-v1-cuda.json)（`plan_sha256`: `f9680c945a9b2fe90b65b0ce5d43e9b59afbb30ea0593427932595ab716b0e9c`），决定依据：[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)。

## 完成范围与过程记录

按 `P2-t008-evolvegcn-h-L6-H3-v1` 协议完成 `region/count/EvolveGCNH` 真实发布图（`graph_mode=real`）500 轮档全部 7 步正式流程：

1. 正式 `preflight`（[preflight-region-01](../p02-t008-evolvegcn-h-execution-20261211-01/preflight-region-01/preflight.json)）：实测可用内存 `7,668,789,248` bytes（约 `7.14 GiB`）、可用磁盘 `44,948,099,072` bytes，一次通过。
2. `seed 0` 三学习率 `{1e-3, 3e-3, 1e-2}` 500 轮筛选（含第 10 轮成本门与单条 `recompute`）。
3. 验证原始单位 MSE 冻结 `select`（`lr=0.01`）。
4. `seed 1/a`、`seed 2/a` 拟合及 `a` 阶段门 `stage`（[stage-region-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/stage-region-real-500-20261214-01.json)，`a_stage_status="pass"`, `action="run_b"`）。
5. `seed 0/1/2` 独立 `b` 组重复拟合及完整 `diagnose`（`learning_ready=true`, `control_trigger.triggered=false`）。
6. 四窗口正式 `report` 与脱机纯 NumPy saved-only `recompute`：首次运行 `report` 因 `benchmark/evolvegcn_h_comparison/data.py` 第 442 行对 `SharedRidge` 往返检查使用纯绝对容差 `atol=1e-12, rtol=0.0` 报错（`region` 测试集中约 `17,849` 量级计数值在 `float64` 标准化/反标准化往返中产生 `3.64e-12` 绝对差 / `2e-16` 相对差，记账 `1.641s`）；经 OpenSpec 委托 `repair-evolvegcn-h-report-ridge-tolerance` 独立验证归档 PASS（改为 `rtol=1e-12, atol=1e-12`）并回收关闭后，直接复用已落盘的 8 条拟合与诊断产物成功生成正式四窗口 `report`（`10.375s`）及脱机 `recompute`（`passed=true`）。
7. `control_trigger` 未触发，按协议不展开 `region` 空边（`no_edge`）与保度打乱（`shuffled`）对照，本报告同时明确声明**不主张 `EvolveGCN-H` 在 `region` 存在图增益**。

### 数据与发布图覆盖身份

- **需求数据（`region` count）**：[region.parquet](../../../dataset/demand/region.parquet)（`source_sha256`: `27a946c787efcd5f1d2b25ca35bebd1392320d9b10920e771405a664db5e4a3f`），`16,345` 节点 × `36` 月（`2021-01`–`2023-12`），`keys_sha256`: `ebb131183fa8a52b48287ee751471781e7fba0baa03466810533740f003a2d86`。主切分 `P1-count-L6-H3-v3/main`：训练起点 `0..18`（目标月 `2021-07`–`2023-03`）、验证起点 `[21]`（目标月 `2023-04`–`2023-06`，`49,035` 元素）、测试起点 `24..27`（目标月 `2023-07`–`2023-12`，`196,140` 元素）。统一 RMS 缩放因子为 `665.4296994753548`。
- **发布图（`real`）**：[region.parquet](../../../dataset/graph/region.parquet)（`source_sha256`: `c0bed3290be3691fbb07c4834c96e8d567e1f54cdfb2120d8a0846a86b64d87c`），`7` 个上下文，`218,840` 条边（`symmetry_rate=1.0`，`source_edges_sha256`/`exec_edges_sha256`: `a5da1ab31c1e53a7758dd8b86df6d236cc9594c497139b510ef83eefa17458e3`），自环策略为 `added_inside_evolvegcnh_gcnconv`。
- **非自环邻居覆盖**（`p1-count-L6-H3-context-qualified-nonself-endpoints-v1`, `coverage_sha256`: `f6126ca05342e8a90c8ed51ff91bef9e9228ab8b2a3828a074a2b6899dbdb972`）：覆盖节点 `2,185` / `16,345`（`13.3680%`），无非自环邻居节点 `14,160`（`86.6320%`）。
- **模型可训练参数量**：`315`。

## 拟合、选模与 Readiness 诊断

全部 8 条 500 轮正式拟合轨迹均一次完成，第 10 轮成本门、过程内存看门狗与单条 `recompute` 均全部通过。所有 8 条拟合的 CUDA 峰值已分配显存（`max_memory_allocated_bytes`）均为 `302,762,496` bytes（约 `288.74 MiB`），峰值保留显存（`max_memory_reserved_bytes`）为 `333,447,168` bytes（约 `318.00 MiB`）；进程峰值 RSS 介于 `1,390,727,168`–`1,396,346,880` bytes（约 `1.30 GiB`）。

### 1. seed 0 三学习率筛选与选模

| Seed | 学习率 | Role | 10 轮样本 / 中位数 (s) | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `0.001` | `a` / screening | `1.5676` / `0.13878` | 80.843 | 192 | `317,537.0796` | `96.0443` |
| 0 | `0.003` | `a` / screening | `1.5746` / `0.14568` | 82.047 | 177 | `79,387.7051` | `54.8526` |
| 0 | `0.01` | `a` / **screening 胜者** | `1.5920` / `0.13772` | 84.250 | 155 | **`31,591.6667`** | `37.9476` |

`select`（[selection.json](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-select-20261214-01/selection.json)，`selection_sha256`: `4a4a9b4dc0d40649cdf763c8babe412f4e0e71b681f3cf2a81d70e2df698935d`）按最低原始单位验证 MSE 冻结胜者 **`lr=0.01`**，复用 `p02-t008-region-evolvegcn-h-v1-real-500-s0-lr1e2-a-20261214-01` 为 `seed 0/a`。

### 2. 全矩阵 `a/b` 6 轨迹诊断与重复性门控

| Seed | Role | 10 轮样本 / 中位数 (s) | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE | 末段 `400→500` 相对下降 | 同 seed `a/b` 最大预测差 / 归一化 MAE 差 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `a` | `1.5920` / `0.13772` | 84.250 | 155 | `31,591.6667` | `37.9476` | `0.0000%`（pass） | — |
| 1 | `a` | `1.5400` / `0.13706` | 80.782 | 189 | `20,047.5648` | `32.2447` | `0.0000%`（pass） | — |
| 2 | `a` | `1.4999` / `0.13363` | 84.016 | 282 | `23,168.6136` | `35.4699` | `0.0000%`（pass） | — |
| 0 | `b` | `1.5791` / `0.13759` | 82.437 | 155 | `31,591.6667` | `37.9476` | — | `0.0` / `0.0` |
| 1 | `b` | `1.5824` / `0.14550` | 83.828 | 189 | `20,047.5648` | `32.2447` | — | `0.0` / `0.0` |
| 2 | `b` | `1.6239` / `0.14518` | 83.219 | 282 | `23,168.6136` | `35.4699` | — | `0.0` / `0.0` |

- **身份与完整性（`frozen_evidence_identity` & `complete_and_finite_trajectories`）**：全部 6 条 `a/b` 轨迹共享一致的数据、发布图、覆盖掩码、500 轮档位与 `lr=0.01`，均完成 500 轮有限值训练，`pass`。
- **确有学习（`definite_learning`）**：3 个 `a` seed 训练 MSE 较初始化下降 `95.95%–99.05%`（门槛 `>= 10%`），验证 MSE 较初始化下降 `95.19%–99.41%`（门槛 `>= 5%`），3/3 `pass`。
- **超越零基线（`beyond_zero_baseline`）**：相对 `Zero` 基线验证 MAE（`148.9613`），3 个 `a` seed 改善 `74.53%–78.35%`（门槛 `>= 5%`），3/3 `pass`。
- **末段稳定性（`budget_tail_stability`）**：3 个 `a` seed 的最优点均在第 155–282 轮取得，在 `400→500` 间相对改善率均为 `0.0%`（`<= 1%`），3/3 `pass`。
- **同条件独立重复（`a_vs_b_reproducibility`）**：3 对 `a/b` 在确定性 CUDA 下验证预测最大绝对差与归一化 MAE 差均为 `0.0`（门槛 `<= 1e-6`），3/3 `pass`。
- **Readiness 总结**：[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-region-real-500-20261214-01/diagnostics.json) 判定 `learning_ready=true`，`stage_decision.action="report"`, `eligible=true`。

## `control_trigger` 判定与同粒度参考对照

按 [EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md) §4，`control_trigger` 基于**验证集原始单位 MSE** 将 `EvolveGCN-H` 与同数据、同主切分上的已有参考对比（未使用测试标签）：

| 模型 / 基线（`region` 验证期） | Seed 0 / `a` MSE | Seed 1 / `a` MSE | Seed 2 / `a` MSE | 3-seed 均值 MSE | 3-seed 中位 MSE | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LastValue` | — | — | — | `19,084.3444` | — | 自身滞后参照 |
| `GRU`（[v5 报告](../p02-t006-region-gru-v5-cuda-20261203-01/report.md)，3,459 参，CUDA） | `15,035.9399` | `13,222.0530` | `12,787.1578` | **`13,681.7169`** | **`13,222.0530`** | `best_reference_model` |
| `EvolveGCN-H`（`real`，315 参，CUDA） | `31,591.6667` | `20,047.5648` | `23,168.6136` | **`24,935.9484`** | **`23,168.6136`** | 本次实验（均劣于 `GRU` 与 `LastValue`） |

- `relative_gap_mean = (24,935.9484 - 13,681.7169) / 13,681.7169 = +0.822575`（高于 `GRU` **`+82.26%`**）。
- `relative_gap_median = (23,168.6136 - 13,681.7169) / 13,681.7169 = +0.693400`（高于 `GRU` **`+69.34%`**）。
- 均值与中位数相对差距均未落在 `5%`（`0.05`）触发阈值内（`gap_within_threshold=false`），因此 **`control_trigger.triggered = false`**，`recommended_controls = []`。
- **主张边界**：不触发 `region` 空边或保度打乱对照；尽管 `EvolveGCN-H` 在 `region` 跨 seed 训练稳定且后续描述性四窗口测试误差接近 `GRU` 历史单 seed 口径，但其验证误差显著高于 `GRU`（以及 `LastValue`），**明确不主张 `EvolveGCN-H` 在 `region` 存在图增益**。

## 四窗口正式评估与 Saved-Only 复算

四窗口正式测试报告（[report.json](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-report-20261214-01/report.json)）由冻结选模 `lr=0.01` 的 3 个 `a` 组模型（`seed 0` ep `155`、`seed 1` ep `189`、`seed 2` ep `282`）在测试期 `24..27` 共 `196,140` 个元素上生成；测试分数仅用于描述，未参与任何选模或门控决策。

### 1. 3-seed 集成测试指标与跨 seed 分布

- **3-seed 平均预测整体指标（`test_metrics.overall`）**：MAE **`41.9293`**，MSE **`50,832.2005`**，RMSE **`225.4600`**；负预测比例 **`0.0`**（`clipped_nonnegative` 与原始一致）。
- **逐 seed 独立测试总体表现（`per_seed` & `per_seed_test_summary`）**：

| Seed | 最优 epoch | 测试 MAE | 测试 MSE | 测试 RMSE | 覆盖节点 MAE / MSE | 未覆盖节点 MAE / MSE | `balanced_activity_MAE` | `test_relu_zero_fraction` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 155 | `49.3336` | `58,469.7213` | `241.8051` | `80.9959` / `146,482.41` | `44.4478` / `44,888.67` | `23.1724` | `0.5400` |
| 1 | 189 | `44.9363` | `59,550.6021` | `244.0299` | `77.7104` / `146,552.02` | `39.8789` / `46,125.60` | `21.2255` | `0.4272` |
| 2 | 282 | `41.1958` | `59,647.1618` | `244.2277` | `74.7353` / `146,605.01` | `36.0204` / `46,228.88` | `19.4353` | `0.5375` |
| 3-seed 汇总 | — | 均值 `45.1552` / 中位 `44.9363` | 均值 `59,222.4950` / 中位 `59,550.6021` | — | — | — | — | — |

注：`region` 上 3-seed 平均集成预测的测试 MAE（`41.9293`）与 MSE（`50,832.2005`）低于任一单 seed 测试误差。

### 2. 总体、逐 Horizon 与逐窗口细分（3-seed 集成口径）

| 汇总 / Horizon / 起点 | 目标月份 | MAE | MSE | RMSE | 负预测比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| **四窗口合并（`overall`）** | `2023-07`–`2023-12` | **`41.9293`** | **`50,832.2005`** | **`225.4600`** | `0.0000` |
| `h1` | — | `41.5042` | `37,527.8409` | `193.7210` | `0.0000` |
| `h2` | — | `40.8284` | `50,971.4197` | `225.7685` | `0.0000` |
| `h3` | — | `43.4552` | `63,997.3410` | `252.9770` | `0.0000` |
| 起点 `2023-06`（`start=24`） | `2023-07`–`2023-09` | `40.3175` | `37,865.9988` | `194.5919` | `0.0000` |
| 起点 `2023-07`（`start=25`） | `2023-08`–`2023-10` | `38.8607` | `32,379.3312` | `179.9426` | `0.0000` |
| 起点 `2023-08`（`start=26`） | `2023-09`–`2023-11` | `44.7910` | `62,786.0399` | `250.5714` | `0.0000` |
| 起点 `2023-09`（`start=27`） | `2023-10`–`2023-12` | `43.7480` | `70,297.4322` | `265.1366` | `0.0000` |

### 3. 活跃度与发布图邻居覆盖分层及同口径测试基线对比

- **训练期活跃度分组（`activity_groups`）**：`high`（`10,294` 节点，`123,528` 元素）MAE `63.2300` / RMSE `283.5948`；`medium`（`1,817` 节点）`8.1570` / `29.1434`；`low`（`2,885` 节点）`5.2474` / `19.2810`；`inactive`（`1,349` 节点，同 `constant_train27`）`3.3242` / `15.6685`；`balanced_activity_group_MAE = 19.9897`。
- **发布图非自环邻居覆盖分组（`coverage_groups`）**：
  - `covered_nonself_neighbor`（`2,185` 节点，`26,220` 元素）：MAE `77.6429`，MSE `146,441.1244`，RMSE `382.6763`，负预测比例 `0.0000`。
  - `uncovered_no_nonself_neighbor`（`14,160` 节点，`169,920` 元素）：MAE `36.4184`，MSE `36,078.9873`，RMSE `189.9447`，负预测比例 `0.0000`。
- **同四窗口简单基线与历史架构测试参考**（`GRU` 报告为冻结单 seed 口径，`EvolveGCN-H` 报告为 3-seed 集成口径）：
  - `LastValue`（本次报告内同口径计算）：MAE `35.3099`，MSE `37,576.6025`，RMSE `193.8469`（`EvolveGCN-H` 相对改善率：MAE `-18.75%`，MSE `-35.28%`）；其中覆盖节点 `LastValue` MAE `20.9140`、未覆盖节点 `37.5312`。
  - `SharedRidge`（`lambda=1e-4`）：MAE `47.5984`，MSE `106,400.6310`，RMSE `326.1911`（`EvolveGCN-H` 相对改善率：MAE `+11.91%`，MSE `+52.23%`）。
  - `GRU`（`v5` `region` 报告冻结 `seed 0`）：MAE `42.4433`，MSE `52,152.01`，RMSE `228.3681`。
- **Saved-only 脱机纯 NumPy 复算**：[recompute-region-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-region-real-500-20261214-01.json) 检查 `187` 个字段，`tolerance=1e-12`，`max_abs_diff=0.0`，`source_parquet_touched=false`，**`passed=true`**。

## 证据、独立账本与边界

- **拟合与报告产物**：
  - 筛选运行：`s0/lr=1e-3`（[s0-lr1e3-a](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s0-lr1e3-a-20261214-01/metrics.json)）、`s0/lr=3e-3`（[s0-lr3e3-a](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s0-lr3e3-a-20261214-01/metrics.json)）、`s0/lr=1e-2`（[s0-lr1e2-a](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s0-lr1e2-a-20261214-01/metrics.json)）、冻结选模（[selection.json](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-select-20261214-01/selection.json)）。
  - `a` 组确认：`s1/a`（[s1-lr1e2-a](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s1-lr1e2-a-20261214-01/metrics.json)）、`s2/a`（[s2-lr1e2-a](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s2-lr1e2-a-20261214-01/metrics.json)）。
  - `b` 组重复：`s0/b`（[s0-lr1e2-b](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s0-lr1e2-b-20261214-01/metrics.json)）、`s1/b`（[s1-lr1e2-b](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s1-lr1e2-b-20261214-01/metrics.json)）、`s2/b`（[s2-lr1e2-b](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-s2-lr1e2-b-20261214-01/metrics.json)）。
  - 阶段门、诊断、正式报告与复算：[stage-region-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/stage-region-real-500-20261214-01.json)、[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-region-real-500-20261214-01/diagnostics.json)、[report.json](../../runs/p02-t008-region-evolvegcn-h-v1-real-500-report-20261214-01/report.json)、[recompute-region-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-region-real-500-20261214-01.json)。
- **独立 `EvolveGCN-H` 账本**：[ledger.json](../p02-t008-evolvegcn-h-execution-20261211-01/ledger.json)（batch `p02-t008-evolvegcn-h-v1-20261211-01`，`ledger_id`: `72d096f89af24808b55d09d4303c137f`）。`region` 块共产生 `14` 条条目（序号 14–27，含预检、8 次拟合、选模、阶段门、诊断、失败 `report` 尝试 `1.641s` 与成功 `report` `10.375s`），本块耗时 **`682.641` 秒（约 11 分 23 秒）**；账本截至目前共 `28` 条实测条目，累计耗时 **`1,768.346` / `43,200.0` 秒（约 29 分 28 秒，占预算 `4.09%`）**，剩余 `41,431.654` 秒。
- **边界与保存状态**：`r0` 与 `region` 真实图粒度块均已完成，正接续开展 `r1` 正式实验，`P02-T008` 保持 `in_progress`。本次修复变更与 `region` 实验产物目前留在本地工作区，尚未 `git commit`、`push` 或封存。
