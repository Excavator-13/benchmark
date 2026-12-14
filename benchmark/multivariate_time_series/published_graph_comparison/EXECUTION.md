# P02-T007 发布图比较：正式执行说明

本文件面向 P02-T007 的正式研究执行，说明软件入口、各阶段应生成的证据以及
暂停条件。软件验证与 fixture 证据只说明入口行为；正式矩阵、科学验收、保存与
回收仍按研究工作流程决定。

科学版本固定为 `P2-published-graph-L6-H3-v1`，协议见
`research/phases/P02/t007-published-graph-protocol.md`。

## 环境

- 仓库根目录运行，`PYTHONPATH=.`。
- 单 worker、CPU 单线程数值设置；CUDA 运行时使用 `--device cuda`，精度固定
  float32，关闭 TF32，并启用确定性算法。
- 三条协议成本样本由 `cost-sample` 自动按 seed 0/a 的自身、真实图 `α=1`、
  打乱图 seed 0 `α=1` 生成，不需要手工挑选条件。

## 每个粒度的命令

以下以 `r0` 为例；`region`、`r1` 只需替换 `--dataset`。三个粒度按顺序执行，
后一粒度只在前一粒度预检、实测成本和可比证据通过后开始。

```sh
PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  preflight --run-dir research/runs/<run-id> --run-id <run-id> \
  --dataset r0 --purpose formal --device cuda

PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  cost-sample --run-dir research/runs/<run-id> --run-id <run-id> \
  --dataset r0 --purpose formal --device cuda

PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  fit --run-dir research/runs/<run-id> --run-id <run-id> \
  --dataset r0 --purpose formal --device cuda

PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  validate --run-dir research/runs/<run-id> --run-id <run-id> \
  --dataset r0 --purpose formal --device cuda

PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  report --run-dir research/runs/<run-id> --run-id <run-id> \
  --dataset r0 --purpose formal --device cuda \
  --baselines <sealed-shared-ridge.npz>

PYTHONPATH=. python -m benchmark.multivariate_time_series.published_graph_comparison \
  recompute --run-dir research/runs/<run-id> --run-id <run-id> --dataset r0
```

`report` 或 `recompute` 失败后不重新选模；从同一 checkpoint 执行 `resume`
（异常暂停时）或修正证据后重跑对应阶段。`resume --condition <slug>` 只接受同一
条件、数据、图、设备、分块和剩余预算。

## 应保存的证据

| 阶段 | 产物 | 口径 |
| --- | --- | --- |
| preflight | `preflight.json`、`graph/<粒度>.json`、`graph/<粒度>-inputs.npz` | 数据键、30 个月投影边界、训练期 RMS、发布图 SHA-256、逐节点覆盖、DDS v2 三张控制图、参数数、`α=0`/孤立节点/分块检查、设备与软件构建、资源门 |
| cost-sample | `cost/sample-*.json`、`cost/decision-<粒度>.json`、`ledger.json` | 三条原轨迹的 `T10`、第 6–10 轮完整耗时中位数、单条与粒度/累计投影、余量、机器可读准入 |
| fit | `fits/<condition>/summary.json`、`last.pt`、验证预测 | 每条轨迹的完整历史、最佳验证 checkpoint、学习/末段诊断、逐轮账本片段 |
| validate | `validation/admission.json`、`validation/records.json` | 54 条 a/b 轨迹、共同 α 的选择表与敏感性 α、a/b 重复检查、证据摘要；冻结后测试期才可读 |
| report | `report/report.json`、`report/predictions.npz`、`report/evidence.npz` | 四窗口同网格 MAE/MSE/RMSE、逐窗口/horizon/活动度/邻居分组、负预测比例、裁剪敏感性、配对收益与结论范围、图构建截止时间未知 |
| recompute | `recompute.json` | 仅用保存的预测、标签、键、掩码和准入复算的报告差异 |

CUDA 预检回执必须落在 `preflight.json` 的 `checks.probe`：实际设备名、torch 与
CUDA 版本、float32 精度、确定性设置、跨分块图聚合的前向、反向与一次优化步。
本机验证环境没有 CUDA 设备，因此正式 CUDA 回执必须由执行机生成。

## 暂停条件

以下任一条件成立时保存最后完整轮与结构审计，并暂停受影响粒度：

- 图 SHA-256、节点顺序、边结构或任一覆盖位与离线证据不一致；
- DDS v2 控制构造失败、非空上下文未改变或三张控制图边集重复；
- `T10` 超过 15 分钟、单条投影超过 60 分钟、粒度或累计投影超过协议上限；
- 启动时可用内存低于 6 GiB、目标盘空闲低于 5 GiB，或进程树 RSS 超过 8 GiB；
- 身份、数值、学习、a/b 重复或测试 a/b 容差检查失败；
- 前一粒度缺少可比较的通过证据。

成本与资源门、身份、数值和重复门与测试收益无关；暂停后不得自动放宽预算、
换 seed 或跳过条件。

## 软件验证证据

在仓库根目录：

```sh
cd benchmark/multivariate_time_series/tests
PYTHONPATH=../../.. python -m unittest \
  test_t007_protocol_matrix test_t007_data_graph test_t007_fusion_engine \
  test_t007_cost_selection test_t007_report test_t007_guardrails test_t007_end_to_end
```

fixture 端到端覆盖 `preflight -> cost-sample -> fit -> validate -> report ->
recompute`，其中 report 使用保存的 SharedRidge 预测替代正式封存预测。fixture
预算只用于软件演练，不构成正式科学证据。
