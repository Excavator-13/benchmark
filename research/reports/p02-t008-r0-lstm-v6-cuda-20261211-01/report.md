# P02-T008 r0/count/LSTM 有界块执行、四窗口测试与 D043 对照

类型：formal experiment / D043 comparison。所属任务：P02-T008。
日期：2026-12-11，Asia/Shanghai。执行环境：当前 Windows 本机，`NVIDIA GeForce RTX 4060 Laptop GPU`（`D:\venvs\benchmark-t008`，Python 3.11.9、PyTorch `2.4.0+cu121`，确定性 `float32`、关闭 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，单线程）。
基准提交：`ad04786bf7af51b70aff4d2d2560039577cc0ee1`。
协议：[v6 LSTM 协议](../../phases/P02/protocol-v6-t008-lstm.md)（`P2-effective-training-L6-H3-v6-t008-lstm`），计划：[r0 400 轮计划](../../phases/P02/t008-r0-lstm-v6-cuda.json)（`plan_sha256`: `f9888fefb33b6e9bc250be245d72838410c29d38624c22719fa860ea97b131da`），决定依据：[D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)、[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)。

## 完成范围

按 D053 与 `v6` 协议完成 `r0/count/LSTM` 400 轮档全部 7 步正式流程：首次正式 `preflight`、seed 0 双学习率 `{1e-3, 3e-3}` 筛选与 10 轮成本门、验证原始单位 MSE 冻结 `select`、seed `1/2` `a` 轨迹与 `a` 阶段门、携带 `admission` 的 seed `0/1/2` 独立 `b` 重复、完整 `diagnose` 与最终 `stage`（`learning_ready=true`）、冻结胜者四窗口正式 `report` 与 saved-only `recompute`，以及与同条件 `r0/count/GRU`（[v3 报告](../p02-t006-v3-r0-gru-20261129-01/report.md)）的 D043 验证期对照。

首次正式预检 [preflight-s0-lr1e3-a-01.json](../p02-t008-execution-20261210-01/preflight-s0-lr1e3-a-01.json) 于 10:51:01 因宿主机空闲内存 `4,837,494,784` bytes（约 4.51 GiB）低于 6 GiB 门槛而按协议失败（记录 `2.438s`）；释放内存后复检 [preflight-s0-lr1e3-a-02.json](../p02-t008-execution-20261210-01/preflight-s0-lr1e3-a-02.json)（可用内存 `7,046,922,240` bytes ≈ 6.56 GiB）通过。

首候选 `seed 0 / lr=1e-3 / a` 在执行期间两次因 Windows 替换账本文件偶发 `WinError 5`（`"ledger accounting failed"`）暂停（分别在 epoch 100 与恢复子运行 epoch 203），均按协议保留父 run 目录，通过 checkpoint 恢复预检与同环境 `resume` 从最后完整 epoch 续跑至 400 轮。其余 6 条完整轨迹（`seed 0 / lr=3e-3`、`seed 1/a`、`seed 2/a`、`seed 0/1/2 b`）均一次完成 400 轮，无中断。

## 拟合、选模与 readiness 诊断

全部 7 条 400 轮轨迹及第 10 轮成本门均通过，模型实测可训练参数量均为 **`4,579`**（单层单向 `LSTM(1, 32)` + 共享 `Linear(32, 3)`，仅取输出隐状态 `h`）。统一 RMS 缩放因子为 `3505.721244333227`。

### 1. seed 0 双学习率筛选与选模

| Seed | 学习率 | Role | 10 轮样本 (s) | Epoch 6–10 中位数 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `1e-3` | `a` / screening 胜者 | 19.531 | 0.15600 | 271 | **169,870.6483** | 113.5050 |
| 0 | `3e-3` | `a` / screening | 19.141 | 0.17200 | 84 | 170,139.8295 | 104.7443 |

`select`（[selection.json](../../runs/p02-t008-r0-lstm-v6-cuda-400-20261211-01/selection.json)）按最低原始单位验证 MSE 冻结胜者 **`lr=1e-3`**，复用 `p02-t008-r0-lstm-v6-cuda-400-s0-lr1e3-a-resume-20261211-02` 为 `seed 0/a`。

### 2. 全矩阵 `a/b` 轨迹与验证门控

| Seed | Repetition | 10 轮样本 (s) | Epoch 6–10 中位数 (s) | 最优 epoch | 最佳验证 MSE | 最佳验证 MAE | 末段 `320→400` 改善率 | 同 seed `a/b` 最大预测差 / 归一化 MAE 差 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `a` (resume-02) | 19.531 | 0.15600 | 271 | 169,870.6483 | 113.5050 | 0.0000% | — |
| 1 | `a` | 19.016 | 0.15600 | 343 | 220,954.1210 | 133.1274 | 2.4028% | — |
| 2 | `a` | 19.218 | 0.15600 | 244 | 153,227.3740 | 104.0234 | 0.0000% | — |
| 0 | `b` | 19.516 | 0.15600 | 271 | 169,870.6483 | 113.5050 | — | `0.0` / `0.0` |
| 1 | `b` | 19.375 | 0.15600 | 343 | 220,954.1210 | 133.1274 | — | `0.0` / `0.0` |
| 2 | `b` | 19.297 | 0.15600 | 244 | 153,227.3740 | 104.0234 | — | `0.0` / `0.0` |

- **学习有效性**：3 个 `a` seed 训练 MSE 较初始化下降 `95.65%–96.18%`（≥10%），验证 MSE 较初始化下降 `98.63%–99.11%`（≥5%），验证 MAE 较 `Zero` 基线（`1042.7292`）改善 `87.23%–90.02%`（≥5%），全部 3/3 通过。
- **末段稳定性**：seed 0 与 seed 2 在 `320→400` 相对改善率为 `0.0%`（≤1%），seed 1 为 `2.4028%`（>1%）；满足“至少 2/3 `a` seed ≤1%”规则，通过。
- **同条件独立重复**：3 对 `a/b` 在相同 CUDA 确定性环境下预测最大绝对差与归一化 MAE 差均为 `0.0`（≤`1e-6`），通过。
- **Readiness 总结**：`a` 阶段门 [stage-r0-a-20261211-01.json](../p02-t008-execution-20261210-01/stage-r0-a-20261211-01.json)（`next="b"`）、完整诊断 [diagnose-r0-ab-20261211-01.json](../p02-t008-execution-20261210-01/diagnose-r0-ab-20261211-01.json)（`learning_ready=true`, `status="pass"`）及最终阶段门 [stage-r0-ab-20261211-01.json](../p02-t008-execution-20261210-01/stage-r0-ab-20261211-01.json)（`next="report"`）均全部通过。

## 四窗口测试结果与 saved-only 复算

四窗口正式报告（[test-report](../../runs/p02-t008-r0-lstm-v6-cuda-400-test-report-20261211-01/report.json)）由冻结胜者 `seed 0 / lr=1e-3 / a`（第 271 轮 checkpoint）生成，共 28,020 个预测元素（`[4, 2335, 3]`），负预测比例 `0.0`。测试分数仅用于描述，未参与选择或 readiness 判定。

| 汇总 / Horizon | MAE | MSE | RMSE |
| --- | ---: | ---: | ---: |
| 四窗口合并 | **183.6482** | **915,889.96** | **957.0214** |
| h1 | 170.9704 | 675,715.22 | 822.0190 |
| h2 | 208.7672 | 1,133,479.21 | 1,064.6498 |
| h3 | 171.2071 | 938,475.44 | 968.7494 |

| 预测起点 | 目标月份 | MAE | MSE | RMSE |
| --- | --- | ---: | ---: | ---: |
| 2023-06 | 2023-07–09 | 193.0553 | 1,030,380.33 | 1,015.0765 |
| 2023-07 | 2023-08–10 | 176.4112 | 692,212.86 | 831.9933 |
| 2023-08 | 2023-09–11 | 170.4562 | 697,049.85 | 834.8951 |
| 2023-09 | 2023-10–12 | 194.6700 | 1,243,916.79 | 1,115.3102 |

- **活跃度分组（训练期分组）**：`high`（2,068 节点）MAE `203.7128` / RMSE `1,016.8693`；`medium`（129 节点）`28.0115` / `28.5840`；`low`（111 节点）`28.6434` / `32.4324`；`inactive`（27 节点）`27.6838` / `27.7612`。`coverage_available=false`（未提供图覆盖掩码）。
- **Saved-only 复算**：[recompute-r0-test-20261211-01.json](../p02-t008-execution-20261210-01/recompute-r0-test-20261211-01.json) 通过（`status="pass"`），对比 142 个主指标路径与 3 个 `clipped_nonnegative` 路径在 `1e-12` 容差内 `differences=[]`。

## D043 收束判据精确复核

对照 [v6 LSTM 协议 §4](../../phases/P02/protocol-v6-t008-lstm.md#4-d043-事前冻结的-r0-收束判据) 与 [D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)，将 `r0/count/LSTM` 与同数据、同切分、同 3-seed `a/b` 配对的 `r0/count/GRU`（[v3 r0/GRU 报告](../p02-t006-v3-r0-gru-20261129-01/report.md)）及 `r0` 验证参照（[ridge-r0-validation.json](../p02-t006-execution-20261108-01/ridge-r0-validation.json)）对比：

| 模型 / 基线 (`r0` 验证期) | Seed 0 / `a` MSE | Seed 1 / `a` MSE | Seed 2 / `a` MSE | 3-seed 均值 MSE | 3-seed 中位 MSE | 3-seed 均值 MAE | 3-seed 中位 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LastValue` | — | — | — | 397,984.1727 | — | 185.6266 | — |
| `SharedRidge` (`lambda=1e-4`) | — | — | — | 375,887.1958 | — | 149.0428 | — |
| `GRU` (`v3`, 参数量 3,459, CPU) | 193,911.8134 | 184,018.4272 | 185,161.0974 | 187,697.1127 | 185,161.0974 | 112.4105 | 111.1819 |
| `LSTM` (`v6`, 参数量 4,579, CUDA) | 169,870.6483 | 220,954.1210 | 153,227.3740 | 181,350.7144 | 169,870.6483 | 116.8853 | 113.5050 |

逐项判定结果：

1. **条件 1（`r0/count/LSTM` 完整 readiness）**：**满足**（`learning_ready=true`）。
2. **条件 2（相对 `LastValue` 与 `SharedRidge` 的验证 MAE/MSE 相对强弱方向一致）**：**满足**。`GRU` 与 `LSTM` 的每个 seed 在验证 MAE 与 MSE 上均显著优于 `SharedRidge` 与 `LastValue`。
3. **条件 3（平均与中位验证 MSE 改善率均 ≤ 5%）**：**未满足**：
   - `mean_improvement = (187,697.1127 - 181,350.7144) / 187,697.1127 = +3.3812%`（≤ 5%）；
   - `median_improvement = (185,161.0974 - 169,870.6483) / 185,161.0974 = +8.2579%`（**> 5%**）。

**判定结论**：按协议 §4 事前冻结规则，由于 **3-seed `a` 中位验证 MSE 改善率（`+8.26%`）超过 5% 阈值**，**`r0/count/LSTM` 未满足自动收束在 `r0` 的全部条件**。同时记录跨 seed 方差与指标分裂现象：LSTM 在 seed 0 与 seed 2 上的验证 MSE 分别低于 GRU `12.40%` 与 `17.25%`，但在 seed 1 上高于 GRU `20.07%`（且 seed 1 末段仍有 `2.40%` 改善）；验证期均值与中位 MAE 反而是 GRU 略低（`112.41` vs `116.89`、`111.18` vs `113.51`），描述性四窗口测试上 LSTM 合并 MAE 略高（`183.65` vs `181.91`）而合并 MSE/RMSE 略低（`915,890` vs `979,142`）。根据协议 §4，已完整留存证据，**是否将 LSTM 扩展至 `region` 或 `r1` 交由研究侧决策**，本轮不自动展开。

## 证据、账本与边界

- **运行输出目录**：
  - `seed 0 / 1e-3 / a`：父 run `p02-t008-r0-lstm-v6-cuda-400-s0-lr1e3-a-20261211-01`（epoch 100 暂停）、首次恢复 `...-resume-20261211-01`（epoch 203 暂停）、完成运行 [s0-lr1e3-a-resume-20261211-02](../../runs/p02-t008-r0-lstm-v6-cuda-400-s0-lr1e3-a-resume-20261211-02/report.json)
  - `seed 0 / 3e-3 / a`：[s0-lr3e3-a-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s0-lr3e3-a-20261211-01/report.json)
  - `seed 1 / a`：[s1-lr1e3-a-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s1-lr1e3-a-20261211-01/report.json)
  - `seed 2 / a`：[s2-lr1e3-a-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s2-lr1e3-a-20261211-01/report.json)
  - `seed 0 / b`：[s0-lr1e3-b-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s0-lr1e3-b-20261211-01/report.json)
  - `seed 1 / b`：[s1-lr1e3-b-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s1-lr1e3-b-20261211-01/report.json)
  - `seed 2 / b`：[s2-lr1e3-b-20261211-01](../../runs/p02-t008-r0-lstm-v6-cuda-400-s2-lr1e3-b-20261211-01/report.json)
  - 冻结选模：[selection.json](../../runs/p02-t008-r0-lstm-v6-cuda-400-20261211-01/selection.json)
  - 四窗口测试：[test-report](../../runs/p02-t008-r0-lstm-v6-cuda-400-test-report-20261211-01/report.json)
- **过程检查与独立 T008 账本**：
  - 账本：[ledger.json](../p02-t008-execution-20261210-01/ledger.json)（batch `p02-t008-lstm-v6-20261210-01`，`ledger_id`: `c6addeda85b24649b29626a83afc6aec`）。共记录 **26** 条实测条目（含预检、暂停、恢复、完整拟合、选模、阶段门、诊断、测试报告与复算），累计有效用量为 **`757.033` / `43,200.0` 秒（约 12 分 37 秒）**，剩余 **`42,442.967` 秒（约 11 小时 47 分 23 秒）**。`T006` 已结算账本未受任何影响。
- **边界与保存说明**：`P02-T008` 的 `EvolveGCN-H` 部分仍待通过第二条 OpenSpec 委托 `add-t008-evolvegcn-h-comparison` 实现并执行，`P02-T008` 转入 `in_progress`；本次实验产物与本报告均位于本地工作区，尚未 `git commit`、`push` 或封存，异地备份未核验。
