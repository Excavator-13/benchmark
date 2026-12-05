# P02-T006 region GRU 的 CUDA 执行

执行开始于 2026-12-03，Asia/Shanghai。按 [D046/D047](../../decisions.md#d047-t006-gru-的-gpu-执行环境)和[登记计划](../../phases/P02/t006-region-gru-v5-cuda.json)，在本机 RTX 5060 Laptop GPU 上以确定性 float32 运行。PyTorch 为 `2.7.1+cu128`，安装在项目专用依赖目录，驱动版本为 621.01。正式执行使用原 T006 账本和 12 小时累计上限。此前 CPU 数据用于历史对照，两条 GPU 候选从 seed 0 的默认初始化出发。

## 预检与执行证据

- [首次预检](../p02-t006-execution-20261108-01/preflight-region-gru-v5-cuda-20261203-01.json)漏传数据路径，CUDA 和资源检查通过，数据检查失败。[带 region 数据路径的预检](../p02-t006-execution-20261108-01/preflight-region-gru-v5-cuda-20261203-02.json)通过。
- [首次拟合](../../runs/p02-t006-region-gru-v5-cuda-400-s0-lr1e3-a-20261203-01/report.json)在源码证据收集时遇到 Windows 沙箱临时目录权限错误，未完成首轮。重试使用普通 Windows 权限，费用继续进入原账本。
- [`1e-3` 候选记录](../../runs/p02-t006-region-gru-v5-cuda-400-s0-lr1e3-a-20261203-02/report.json)完成 400 轮、7,600 次更新。10 轮成本样本为 57.31 秒，第 6 至 10 轮中位为 1.551 秒。最佳验证 MSE/MAE 为 15,035.9399 / 33.7577，最佳 epoch 为 346。
- [`3e-3` 候选记录](../../runs/p02-t006-region-gru-v5-cuda-400-s0-lr3e3-a-20261203-01/report.json)完成 400 轮，10 轮成本门通过。最佳验证 MSE/MAE 为 15,613.4678 / 47.7850，最佳 epoch 为 148。

## 400 轮判定

[冻结选模](../../runs/p02-t006-region-gru-v5-cuda-400-20261203-01/selection.json)选择 `1e-3`。seed 1 在第 314 轮后因账本原子替换报 Windows WinError 5 暂停，随后用原预算及同设备恢复并[完成 400 轮](../../runs/p02-t006-region-gru-v5-cuda-400-s1-lr1e3-a-resume-20261203-01/report.json)。[seed 2](../../runs/p02-t006-region-gru-v5-cuda-400-s2-lr1e3-a-20261203-01/report.json)同样完成。阶段判断使用 [Ridge 验证证据](../p02-t006-execution-20261108-01/ridge-region-validation.json)，该证据来自已接受的 P01 region Ridge 归档，其源数据和节点键哈希与本次输入一致。

[400 轮 a 阶段判定](../p02-t006-execution-20261108-01/stage-region-gru-v5-cuda-400-a-20261203-01.json)只在末段门失败，seed 0、1、2 从 `b320` 到 `b400` 的改善为 3.23%、4.87%、8.87%。未进入该档 b 或测试。600 轮完整七次拟合投影约 4.81 小时，低于当时原账本剩余约 9.97 小时，已记录进入 600 档的判定。为保持 a 与独立 b 的训练方式一致，600 轮档使用默认初始化重新比较两个学习率。

## 600 轮筛选

| 学习率 | 最佳验证 MSE | 最佳 epoch | 单次拟合实耗 | 10 轮样本推算上界 |
| --- | ---: | ---: | ---: | ---: |
| `1e-3` | 15,035.94 | 346 | 884.79 秒 | 2,369.76 秒 |
| `3e-3` | 15,230.43 | 503 | 673.54 秒 | 1,155.40 秒 |

两条 GPU 候选完成 600 轮，各更新 11,400 次，成本门均通过。[冻结选模](../../runs/p02-t006-region-gru-v5-cuda-600-20261203-01/selection.json)复用 `1e-3` 胜者作为 seed 0/a。[`1e-3` 拟合](../../runs/p02-t006-region-gru-v5-cuda-600-s0-lr1e3-a-20261203-01/report.json)、[`3e-3` 拟合](../../runs/p02-t006-region-gru-v5-cuda-600-s0-lr3e3-a-20261203-01/report.json)

## 600 轮 a 阶段判定

| Seed | 最佳验证 MSE | 最佳 epoch | 第 480 至 600 轮的最佳验证 MSE 改善率 |
| ---: | ---: | ---: | ---: |
| 0 | 15,035.94 | 346 | 0.00% |
| 1 | 13,222.05 | 361 | 0.00% |
| 2 | 12,787.16 | 413 | 0.00% |

[600 轮 a 阶段判定](../p02-t006-execution-20261108-01/stage-region-gru-v5-cuda-600-a-20261203-01.json)的六项门全部通过，允许执行三个同条件独立 b。[seed 1/a](../../runs/p02-t006-region-gru-v5-cuda-600-s1-lr1e3-a-20261203-01/report.json)、[seed 2/a](../../runs/p02-t006-region-gru-v5-cuda-600-s2-lr1e3-a-20261203-01/report.json)

## 600 轮独立重复

[seed 0/b](../../runs/p02-t006-region-gru-v5-cuda-600-s0-lr1e3-b-20261203-01/status.json)在第 51 轮后因 Windows 账本原子替换错误暂停，86.52 秒已计入原账本。[恢复 run](../../runs/p02-t006-region-gru-v5-cuda-600-s0-lr1e3-b-resume-20261203-01/config.json)沿用同一设备和计划，从第 52 轮继续这条独立轨迹。

[seed 2/b](../../runs/p02-t006-region-gru-v5-cuda-600-s2-lr1e3-b-20261203-01/status.json)在第 50 轮后遇到同样的账本错误，89.84 秒已入账，随后[从 checkpoint 恢复](../../runs/p02-t006-region-gru-v5-cuda-600-s2-lr1e3-b-resume-20261203-01/config.json)。[seed 1/b](../../runs/p02-t006-region-gru-v5-cuda-600-s1-lr1e3-b-20261203-01/report.json)连续完成。该档七条拟合轨迹均完成，三组 a/b 的验证预测最大绝对差和归一化 MAE 差都为 0。[正式诊断](../p02-t006-execution-20261108-01/diagnosis-region-gru-v5-cuda-600-20261203-01.json)为 PASS，[独立阶段判定](../p02-t006-execution-20261108-01/stage-region-gru-v5-cuda-600-ab-20261203-01.json)确认 `learning_ready=true`、`next=report`。

## 四窗口测试与验收

首次 `report` 读取诊断时返回 `diagnostics content identity is invalid`，此时尚未读取测试标签。当前 `diagnose` 先计算摘要，再追加 `stage` 字段。保留原诊断，核对原摘要覆盖的正文与已发布的阶段判定，确认追加字段与正式阶段判定完全一致，再为完整正文计算摘要，另存[诊断副本](../p02-t006-execution-20261108-01/diagnosis-region-gru-v5-cuda-600-20261203-01-verified.json)。原诊断的文件哈希及阶段判定哈希记录在副本的 `digest_reissue` 中。正式报告入口读入副本后重新核对门槛和证据。此次实验使用已发布的 runner 源码和校验后的诊断副本，诊断摘要错序仍存在于 runner 中。

[四窗口正式报告](../../runs/p02-t006-region-gru-v5-cuda-600-test-report-20261203-01/report.json)使用冻结的 seed 0 胜者，共 196,140 个预测元素。四窗口合并 MAE 为 **42.4433**、MSE 为 **52,152.01**、RMSE 为 **228.3681**。[保存产物复算](../p02-t006-execution-20261108-01/recompute-region-gru-v5-cuda-600-20261203-01.json)通过。测试分数仅作描述，报告记录邻居覆盖分组不可用。

研究侧接受 region/count/GRU 的 600 轮 GPU 块。原 [T006 批次账本](../p02-t006-execution-20261108-01/ledger.json)累计计入 11,318.28 秒实测及回放费用和 900.00 秒既有准备扣除，合计 12,218.28 秒，剩余 30,981.72 秒（约 8 小时 36 分钟）。T006 整体仍进行中，r1 尚未启动。本报告和精选可读记录随 Git 提交入库。运行目录中的完整历史数组、预测标签数组、checkpoint、模型权重和本机 CUDA 依赖仍仅保存在本地，未封存，异地备份未核验。
