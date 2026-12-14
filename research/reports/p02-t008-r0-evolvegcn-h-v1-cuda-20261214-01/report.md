# P02-T008 r0/count/EvolveGCNH（real）有界块执行、控制触发判定与四窗口评估

类型：formal experiment / cross-architecture & control_trigger comparison。所属任务：P02-T008。
日期：2026-12-14，Asia/Shanghai。执行环境：当前 Windows 本机，`NVIDIA GeForce RTX 4060 Laptop GPU`（`8,585,216,000` bytes ≈ 8 GiB VRAM，CUDA runtime `12.1`，compute capability `[8, 9]`；`D:\venvs\benchmark-t008`，Python `3.11.9`、PyTorch `2.4.0+cu121`、PyTorch Geometric `2.8.1`、PyTorch Geometric Temporal `0.54.0`；确定性 `torch.float32`、关闭 `cudnn_allow_tf32` 与 `matmul_allow_tf32`、`deterministic_algorithms=true`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，单线程）。
基准提交：`21398c3bea29a948c56c435e73a2a0b011e4bf39`（分支 `fjw's-change`）。
协议：[EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md)（`P2-t008-evolvegcn-h-L6-H3-v1`，`protocol_sha256`: `31e8caed4139f91a41909e759d6c0db921b1d33d8a619a28b1c9f620ca2c4b5c`），计划：[r0 500 轮 CUDA 计划](../../phases/P02/t008-r0-evolvegcn-h-v1-cuda.json)（`plan_sha256`: `852016933678415344fc96d1ad35e61292f70ebdd89a81e3764619ae9dbfe458`），决定依据：[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)。

## 完成范围与资源门控

按 `P2-t008-evolvegcn-h-L6-H3-v1` 协议完成 `r0/count/EvolveGCNH` 真实发布图（`graph_mode=real`）500 轮档全部 7 步正式流程：

1. 正式 `preflight`（`2026-12-12` 初次预检因可用内存不足 6 GiB 门控失败并记账 `0.156s`；`2026-12-13` 释放内存后 [preflight-r0-02](../p02-t008-evolvegcn-h-execution-20261211-01/preflight-r0-02/preflight.json) 实测可用内存 `6,951,559,168` bytes ≈ 6.47 GiB 通过，记账 `18.094s`）。
2. `seed 0` 三学习率 `{1e-3, 3e-3, 1e-2}` 500 轮筛选（含第 10 轮成本门与单条 `recompute`）。
3. 验证原始单位 MSE 冻结 `select`（`lr=0.003`）。
4. `seed 1/a`、`seed 2/a` 拟合及 `a` 阶段门 `stage`（`eligible=true`, `action="run_b"`）。
5. `seed 0/1/2` 独立 `b` 组重复拟合及完整 `diagnose`（期间 `seed 0/b` 启动前两次与 `seed 1/b` 启动前一次因系统可用内存分别实测 `6,259,572,736`、`6,296,887,296` 与 `6,188,896,256` bytes 低于 6 GiB 门槛而拒跑，未绕过门槛，释放内存后重试通过）。
6. 四窗口正式 `report` 与脱机纯 NumPy saved-only `recompute`（`passed=true`）。
7. `control_trigger` 未触发，按协议不展开 `r0` 空边（`no_edge`）与保度打乱（`shuffled`）对照，本报告同时明确声明**不主张 `EvolveGCN-H` 在 `r0` 存在图增益**。本轮未启动 `region` 或 `r1`。

### 数据与发布图覆盖身份

- **需求数据（`r0` count）**：[r0.parquet](../../../dataset/demand/r0.parquet)（`source_sha256`: `fc8ebd497f3100f76bc92078529535055a34c281857d61a8d7bd8034898c6946`），`2,335` 节点 × `36` 月（`2021-01`–`2023-12`），`keys_sha256`: `8928c4f21d4585d4dc79811e72d0c733649fa525ef900fb8db25328d7f9cb6fa`。主切分 `P1-count-L6-H3-v3/main`：训练起点 `0..18`（目标月 `2021-07`–`2023-03`）、验证起点 `[21]`（目标月 `2023-04`–`2023-06`，`7,005` 元素）、测试起点 `24..27`（目标月 `2023-07`–`2023-12`，`28,020` 元素）。统一 RMS 缩放因子为 `3505.721244333227`。
- **发布图（`real`）**：[r0.parquet](../../../dataset/graph/r0.parquet)（`source_sha256`: `c49bc2ecfddd24ddc7a6c6654fdc7bf2e908820139a987f99a115c11b583aa5b`），`1` 个上下文，`60,804` 条边（`symmetry_rate=1.0`，`source_edges_sha256`/`exec_edges_sha256`: `21515adfd8a6ac7ea02a1936376f5abd8300775f9b794e89b902eddd11541416`），自环策略为 `added_inside_evolvegcnh_gcnconv`。
- **非自环邻居覆盖**（`p1-count-L6-H3-context-qualified-nonself-endpoints-v1`, `coverage_sha256`: `9a131787508fa8bd9d288c21e1e173e5fe1e7a5c0f6dc28cb607ef8ddac71a69`）：覆盖节点 `314` / `2,335`（`13.4475%`），无非自环邻居节点 `2,021`（`86.5525%`）。
- **模型可训练参数量**：`315`。

## 拟合、选模与 Readiness 诊断

全部 8 条 500 轮正式拟合轨迹均一次完成，第 10 轮成本门、过程内存看门狗与单条 `recompute` 均全部通过。所有 8 条拟合的 CUDA 峰值已分配显存（`max_memory_allocated_bytes`）均为 `126,556,160` bytes（约 `120.69 MiB`），峰值保留显存（`max_memory_reserved_bytes`）为 `144,703,488` bytes（约 `138.00 MiB`）；进程峰值 RSS 介于 `1,330,298,880`–`1,335,779,328` bytes（约 `1.24 GiB`）。

### 1. seed 0 三学习率筛选与选模

| Seed | 学习率 | Role | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | `0.001` | `a` / screening | 182.906 | 326 | `5,663,321.6712` | `515.6286` |
| 0 | `0.003` | `a` / **screening 胜者** | 165.188 | 500 | **`365,730.7433`** | `168.4603` |
| 0 | `0.01` | `a` / screening | 178.047 | 473 | `366,559.7837` | `161.6865` |

`select`（[selection.json](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-select-20261213-01/selection.json)，`selection_sha256`: `a9f11853c3db1805f99a95eed04b7fee27a7c274cbf4d98c949e285b47efede1`）按最低原始单位验证 MSE 冻结胜者 **`lr=0.003`**，复用 `p02-t008-r0-evolvegcn-h-v1-real-500-s0-lr3e3-a-20261213-01` 为 `seed 0/a`。

### 2. 全矩阵 `a/b` 6 轨迹诊断与重复性门控

| Seed | Role | 账本实测耗时 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE | 末段 `400→500` 相对下降 | 同 seed `a/b` 最大预测差 / 归一化 MAE 差 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `a` | 165.188 | 500 | `365,730.7433` | `168.4603` | `62.9768%`（fail） | — |
| 1 | `a` | 179.938 | 16 | `1,654,942.2430` | `642.3199` | `0.0000%`（pass） | — |
| 2 | `a` | 161.109 | 142 | `1,901,032.5478` | `324.5676` | `0.0000%`（pass） | — |
| 0 | `b` | 62.047 | 500 | `365,730.7433` | `168.4603` | — | `0.0` / `0.0` |
| 1 | `b` | 65.016 | 16 | `1,654,942.2430` | `642.3199` | — | `0.0` / `0.0` |
| 2 | `b` | 63.843 | 142 | `1,901,032.5478` | `324.5676` | — | `0.0` / `0.0` |

注：`b` 组 3 条运行第 10 轮成本门样本耗时分别为 `1.2450s`、`1.2016s`、`1.2466s`，Epoch 6–10 稳态单轮中位数分别为 `0.10094s`、`0.10263s`、`0.11013s`，单 fit 估算 `132.525s`、`134.176s`、`143.864s`（均远低于 3,600 秒上限）。

- **身份与完整性（`frozen_evidence_identity` & `complete_and_finite_trajectories`）**：全部 6 条 `a/b` 轨迹共享一致的数据、发布图、覆盖掩码、500 轮档位与 `lr=0.003`，均完成 500 轮有限值训练，`pass`。
- **确有学习（`definite_learning`）**：3 个 `a` seed 训练 MSE 较初始化下降 `82.08%–97.46%`（门槛 `>= 10%`），验证 MSE 较初始化下降 `90.95%–98.04%`（门槛 `>= 5%`），3/3 `pass`。
- **超越零基线（`beyond_zero_baseline`）**：相对 `Zero` 基线验证 MAE（`1042.7292`），3 个 `a` seed 改善 `38.40%–83.84%`（门槛 `>= 5%`），3/3 `pass`。
- **末段稳定性（`budget_tail_stability`）**：seed 0 在 `400→500` 间验证 MSE 由 `987,841.9613` 降至 `365,730.7433`（相对下降 `62.98%` > `1%`），而 seed 1 与 seed 2 相对变化均为 `0.0%`（`<= 1%`），满足“至少 2/3 seed `<= 1%`”门槛，`pass`。
- **同条件独立重复（`a_vs_b_reproducibility`）**：3 对 `a/b` 在确定性 CUDA 下验证预测最大绝对差与归一化 MAE 差均为 `0.0`（门槛 `<= 1e-6`），`pass`。
- **Readiness 总结**：[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-r0-real-500-20261214-01/diagnostics.json) 判定 `learning_ready=true`，`stage_decision.action="report"`, `eligible=true`。

## `control_trigger` 判定与同粒度参考对照

按 [EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md) §4，`control_trigger` 基于**验证集原始单位 MSE** 将 `EvolveGCN-H` 与同数据、同主切分上的已有参考对比（未使用测试标签）：

| 模型 / 基线（`r0` 验证期） | Seed 0 / `a` MSE | Seed 1 / `a` MSE | Seed 2 / `a` MSE | 3-seed 均值 MSE | 3-seed 中位 MSE | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LastValue` | — | — | — | `397,984.1727` | — | 自身滞后参照 |
| `GRU`（[v3 报告](../p02-t006-v3-r0-gru-20261129-01/report.md)，3,459 参） | `193,911.8134` | `184,018.4272` | `185,161.0974` | **`187,697.1127`** | **`185,161.0974`** | `best_reference_model` |
| `LSTM`（[v6 报告](../p02-t008-r0-lstm-v6-cuda-20261211-01/report.md)，4,579 参） | `169,870.6483` | `220,954.1210` | `153,227.3740` | `181,350.7144` | `169,870.6483` | 仅作并行参照（已按 D054 收口） |
| `EvolveGCN-H`（`real`，315 参，CUDA） | `365,730.7433` | `1,654,942.2430` | `1,901,032.5478` | **`1,307,235.1780`** | **`1,654,942.2430`** | 本次实验（`seed 1/2` 显著劣于 `GRU`） |

- `relative_gap_mean = (1,307,235.1780 - 187,697.1127) / 187,697.1127 = +5.964599`（高于 `GRU` **`+596.46%`**）。
- `relative_gap_median = (1,654,942.2430 - 187,697.1127) / 187,697.1127 = +7.817090`（高于 `GRU` **`+781.71%`**）。
- 均值与中位数相对差距均未落在 `5%`（`0.05`）触发阈值内（`gap_within_threshold=false`），因此 **`control_trigger.triggered = false`**，`recommended_controls = []`。
- **主张边界**：不触发 `r0` 空边或保度打乱对照；`EvolveGCN-H` 在 `r0` 上虽然自身通过了学习有效性检查，但其验证误差显著高于单步无图时序基线 `GRU`（且跨 seed 方差很大，seed 1 最优停在第 16 轮、seed 2 停在第 142 轮），**明确不主张 `EvolveGCN-H` 在 `r0` 存在图增益**。

## 四窗口正式评估与 Saved-Only 复算

四窗口正式测试报告（[report.json](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-report-20261214-01/report.json)）由冻结选模 `lr=0.003` 的 3 个 `a` 组模型（`seed 0` ep `500`、`seed 1` ep `16`、`seed 2` ep `142`）在测试期 `24..27` 共 `28,020` 个元素上生成；测试分数仅用于描述，未参与任何选模或门控决策。

### 1. 3-seed 集成测试指标与跨 seed 分布

- **3-seed 平均预测整体指标（`test_metrics.overall`）**：MAE **`564.0001`**，MSE **`4,782,934.0821`**，RMSE **`2,186.9920`**；负预测比例 `0.127944`（截断非负后 MAE `559.1889`、MSE `4,782,601.2452`）。
- **逐 seed 独立测试总体表现（`per_seed` & `per_seed_test_summary`）**：

| Seed | 最优 epoch | 测试 MAE | 测试 MSE | 测试 RMSE | 覆盖节点 MAE / MSE | 未覆盖节点 MAE / MSE | `balanced_activity_MAE` | `test_relu_zero_fraction` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 500 | `250.9277` | `1,457,372.8237` | `1,207.2170` | `521.0717` / `3,749,855.01` | `208.9558` / `1,101,193.01` | `90.9754` | `0.5032` |
| 1 | 16 | `1,406.2620` | `26,093,142.6472` | `5,108.1447` | `790.9600` / `4,146,981.20` | `1,501.8607` / `29,502,887.67` | `787.6523` | `0.4480` |
| 2 | 142 | `267.1342` | `1,737,056.5351` | `1,317.9744` | `521.6287` / `3,751,488.55` | `227.5937` / `1,424,076.99` | `105.7989` | `0.5141` |
| 3-seed 汇总 | — | 均值 `641.4413` / 中位 `267.1342` | 均值 `9,762,524.0020` / 中位 `1,737,056.5351` | — | — | — | — | — |

### 2. 总体、逐 Horizon 与逐窗口细分（3-seed 集成口径）

| 汇总 / Horizon / 起点 | 目标月份 | MAE | MSE | RMSE | 负预测比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| **四窗口合并（`overall`）** | `2023-07`–`2023-12` | **`564.0001`** | **`4,782,934.08`** | **`2,186.9920`** | `0.1279` |
| `h1` | — | `683.1011` | `5,994,773.57` | `2,448.4227` | `0.0000` |
| `h2` | — | `568.7916` | `3,825,393.68` | `1,955.8614` | `0.0000` |
| `h3` | — | `440.1076` | `4,528,635.00` | `2,128.0590` | `0.3838` |
| 起点 `2023-06`（`start=24`） | `2023-07`–`2023-09` | `574.9248` | `5,586,728.14` | `2,363.6261` | `0.1242` |
| 起点 `2023-07`（`start=25`） | `2023-08`–`2023-10` | `572.2230` | `5,003,429.06` | `2,236.8346` | `0.1288` |
| 起点 `2023-08`（`start=26`） | `2023-09`–`2023-11` | `675.0527` | `6,114,238.87` | `2,472.6987` | `0.1409` |
| 起点 `2023-09`（`start=27`） | `2023-10`–`2023-12` | `433.7999` | `2,427,340.26` | `1,557.9924` | `0.1179` |

### 3. 活跃度与发布图邻居覆盖分层及同口径测试基线对比

- **训练期活跃度分组（`activity_groups`）**：`high`（`2,068` 节点，`24,816` 元素）MAE `610.9868` / RMSE `2,322.1554`；`medium`（`129` 节点）`199.3800` / `248.2335`；`low`（`111` 节点）`206.1358` / `259.3508`；`inactive`（`27` 节点，同 `constant_train27`）`178.4606` / `214.3904`；`balanced_activity_group_MAE = 298.7408`。
- **发布图非自环邻居覆盖分组（`coverage_groups`）**：
  - `covered_nonself_neighbor`（`314` 节点，`3,768` 元素）：MAE `569.4448`，MSE `3,800,589.4245`，RMSE `1,949.5100`，负预测比例 `0.0000`。
  - `uncovered_no_nonself_neighbor`（`2,021` 节点，`24,252` 元素）：MAE `563.1542`，MSE `4,935,559.6252`，RMSE `2,221.6119`，负预测比例 `0.1478`。
- **同四窗口简单基线与历史架构测试参考**（注意 `GRU`/`LSTM` 报告均为冻结胜者单 seed 测试口径，`EvolveGCN-H` 报告为 3-seed 集成测试口径）：
  - `LastValue`（本次报告内同口径计算）：MAE `189.8751`，MSE `856,109.6096`，RMSE `925.2619`（`EvolveGCN-H` 相对改善率：MAE `-197.04%`，MSE `-458.68%`）；其中覆盖节点 `LastValue` MAE `99.2667`、未覆盖节点 `203.9528`。
  - `SharedRidge`（`lambda=1e-4`）：MAE `274.7654`，MSE `2,496,115.5113`，RMSE `1,579.9100`（`EvolveGCN-H` 相对改善率：MAE `-105.27%`，MSE `-91.62%`）。
  - `GRU`（`v3` `r0` 报告冻结 `seed 0`）：MAE `181.9078`，MSE `979,142.05`，RMSE `989.5161`。
  - `LSTM`（`v6` `r0` 报告冻结 `seed 0`）：MAE `183.6482`，MSE `915,889.96`，RMSE `957.0214`。
- **Saved-only 脱机纯 NumPy 复算**：[recompute-r0-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-r0-real-500-20261214-01.json) 检查 `163` 个字段，`tolerance=1e-12`，`max_abs_diff=0.0`，`source_parquet_touched=false`，**`passed=true`**。

## 证据、独立账本与边界

- **拟合与报告产物**：
  - 筛选运行：`s0/lr=1e-3`（[s0-lr1e3-a](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s0-lr1e3-a-20261213-01/metrics.json)）、`s0/lr=3e-3`（[s0-lr3e3-a](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s0-lr3e3-a-20261213-01/metrics.json)）、`s0/lr=1e-2`（[s0-lr1e2-a](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s0-lr1e2-a-20261213-01/metrics.json)）、冻结选模（[selection.json](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-select-20261213-01/selection.json)）。
  - `a` 组确认：`s1/a`（[s1-lr3e3-a](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s1-lr3e3-a-20261213-01/metrics.json)）、`s2/a`（[s2-lr3e3-a](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s2-lr3e3-a-20261213-01/metrics.json)）。
  - `b` 组重复：`s0/b`（[s0-lr3e3-b](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s0-lr3e3-b-20261214-01/metrics.json)）、`s1/b`（[s1-lr3e3-b](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s1-lr3e3-b-20261214-01/metrics.json)）、`s2/b`（[s2-lr3e3-b](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-s2-lr3e3-b-20261214-01/metrics.json)）。
  - 诊断、正式报告与复算：[diagnostics.json](../p02-t008-evolvegcn-h-execution-20261211-01/diagnose-r0-real-500-20261214-01/diagnostics.json)、[report.json](../../runs/p02-t008-r0-evolvegcn-h-v1-real-500-report-20261214-01/report.json)、[recompute-r0-real-500-20261214-01.json](../p02-t008-evolvegcn-h-execution-20261211-01/recompute-r0-real-500-20261214-01.json)。
- **独立 `EvolveGCN-H` 账本**：[ledger.json](../p02-t008-evolvegcn-h-execution-20261211-01/ledger.json)（batch `p02-t008-evolvegcn-h-v1-20261211-01`，`ledger_id`: `72d096f89af24808b55d09d4303c137f`）。共记录 **`14`** 条实测条目（2 次预检、8 次 500 轮拟合、选模、阶段门、诊断、四窗口报告），累计实测耗时 **`1,085.705` / `43,200.0` 秒（约 18 分 06 秒，占预算 `2.51%`）**，剩余 **`42,114.295` 秒（约 11 小时 41 分 54 秒）**。历史 `T006` 与 `T008-LSTM` 账本未受任何影响。
- **边界与保存状态**：本次仅完成 `P02-T008` 第二阶段的 `r0/count/EvolveGCNH`（`real`）粒度块；`region` 与 `r1` 粒度块待用户授权后按顺序开展，`P02-T008` 保持 `in_progress`。本报告及本次实验运行产物目前保留在本地工作区，尚未 `git commit`、`push` 或封存，异地备份未核验。
