## 1. 协议常量、矩阵与数据隔离

- [x] 1.1 建立 `benchmark/temporal_backtest` 包结构与 CLI 入口，绑定 `P2-t013-r0-backtest-L6-H3-v1` 协议文档摘要、Fold A/B 共 6 块 44 条完整拟合矩阵枚举（含 `seed 0` 胜者复用为 `seed 0/a` 及全量 `a/b` 重复），并校验正式目录与 `fixture` 输出隔离及对主切分（T006/T008/T012）产物的拒绝。
- [x] 1.2 复用 `benchmark.nograph_baseline.protocol` 的 `FOLD_A`（18 月）与 `FOLD_B`（21 月）切分实现列投影数据适配，计算各自折内 float64 统一 RMS 与 `fit18`/`fit21` 活跃度/常数掩码，并通过列读取哨兵测试验证 `preflight`、`cost-sample`、`fit`、`resume`、`select`、`lock` 均不解码当折 `eval` 目标月或主测试期 `2023-07..12`。

## 2. 三模型训练引擎与折内选模

- [x] 2.1 复用 `RecurrentForecaster` 与分块梯度累积原语实现 Fold A（10 窗/轮）与 Fold B（13 窗/轮）下 `GRU`（3,459 参、400 轮）和 `LSTM`（4,579 参、仅取 `h`、400 轮）的确定性训练、全局 L2 裁剪（`max_norm=1.0`）与 Adam 更新，验证两模型参数量、候选初值摘要配对及隐状态饱和诊断记录。
- [x] 2.2 复用 `EvolveGCN-H` 层（关闭自动加自环并显式构建单位阵自环边）与整段反传原语实现 Fold A/B 下 `EvolveGCN-H` 仅自环（315 参、500 轮）的冷启动遍历与权重演化，验证全图稳定 `TopK(k=6)` 节点序平局打破、`validation`/`eval` 冷启动隔离及逐轮 `history.json`/梯度/TopK 饱和记录。
- [x] 2.3 实现逐轨迹 epoch `1..target_epoch` 最早最低验证 MSE checkpoint 选择（排除 epoch 0 初始化）与各 `(fold, model)` 块 `seed 0` 折内验证 MSE 学习率选择（精确平局取较小值），验证主切分超参不渗透且支持同配置逐轮原子断点恢复。

## 3. 预检、成本门控、非阻断诊断与两折锁定

- [x] 3.1 实现独立 T013 批次账本、机器可读 `preflight`（含依赖、单 worker 锁、资源下限与 CPU/CUDA 小图算子/有限性探针）及每块首候选 10 轮 `cost-sample` 投影与 30% 余量预算门控。
- [x] 3.2 实现 18 对 `a/b` 验证重复检查（CPU `<= 1e-6`、CUDA `<= 1e-4`）与非阻断学习有效性/末段诊断（`learning_ready` 标记）；实现 `lock` 子命令，核验全部 6 块选模、44 条有限拟合与 18 对验证重复通过后冻结写入 `lock.json`，并在任一条件缺失、超限或损坏时阻断 `lock` 与 `report`。

## 4. 基线对齐、全 seed 评估与离线复算

- [x] 4.1 复用 `benchmark.nograph_baseline` 在 `r0` 身份下生成 Fold A/B 的 `LastValue`、`SharedRidge`、`TrainMean18`/`TrainMean21`、`WindowMean6`、`SeasonalNaive12`、`Zero` 数组与指标，并硬性核验与 `P01-T007` 已公开身份及数值一致及身份不匹配时的显式拒绝。
- [x] 4.2 实现解锁后的全 seed（`0, 1, 2`）`validation`/`eval`（严禁命名 `test`，`evidence_role="development_backtest"`）评估报告与 `eval` 阶段 18 对 `a/b` 重复复核，输出相对 `LastValue` MAE 收益、跨 seed 均值/中位数/标准差/极差/最差表现、`validation->eval` 模型间与模型内排名变化及两折跨期平均正收益判定。
- [x] 4.3 实现纯 NumPy 脱机 `recompute`（不读原始 parquet、不重训），在 `1e-12` 容差内复现全部指标、重复差、排名变化与跨期判定，并测试移走源数据成功复算与缺件/篡改交付目录的拒绝行为。

## 5. 小样例端到端验证与回归检查

- [x] 5.1 使用小规模合成 fixture 跑通 `preflight` -> `cost-sample` -> 44 条完整矩阵 `fit`/`resume` -> 6 块 `select` -> `lock` -> `report` -> 脱机 `recompute` 全流程，覆盖非阻断 `learning_ready=false` 场景与中断恢复一致性。
- [x] 5.2 运行 `nograph_baseline`、`multivariate_time_series` 与 `evolvegcn_h_comparison` 现有回归测试套件，确认所有主切分入口、产物格式与历史验收行为零回归。
