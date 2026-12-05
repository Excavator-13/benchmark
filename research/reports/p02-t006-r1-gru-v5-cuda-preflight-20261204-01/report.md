# P02-T006 r1/count/GRU 运行、四窗口测试与研究验收

2026-12-04，Asia/Shanghai。r1 的 CUDA 600 轮块已完成冻结选模、学习有效性检查和三组同 seed a/b 重复，四窗口测试及保存产物复算通过，研究侧已接受该块并完成 T006 验收。运行依据为 [D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)、[D046](../../decisions.md#d046-t006-参数化训练族与同配置延长)、[D047](../../decisions.md#d047-t006-gru-的-gpu-执行环境)及 [v5 协议](../../phases/P02/protocol-v5-parametric-gru.md)。

## 运行登记（2026-12-04 预检时）

本节至「预检与预算」记录当天拟合前的状态。当时验证参照核对和正式预检已执行，训练及 10 轮成本测量待后续授权。

- [运行计划](../../phases/P02/t006-r1-gru-v5-cuda.json)为单一 600 轮档，每轮 19 次完整窗口更新，共 11,400 次。`1e-3` 和 `3e-3` 沿用 r0、region 的有限候选对，先用 seed 0 从默认初始化分别训练，按原始单位验证 MSE 选择，精确平局取较小学习率。`1e-3` 先跑成本门，因为此前两组均按验证 MSE 选出该值。
- 600 轮取自 [region GPU 块](../p02-t006-region-gru-v5-cuda-20261203-01/report.md)的验证轨迹。该块 400 轮仅在末段门失败，600 轮通过。选单一 600 轮档是为了避免先跑短档后从头重跑的额外开销。r1 有 32,690 个节点，约为 region 的两倍，训练进度和实际耗时须单独验证。诊断点为 `10, 50, 100, 200, 300, 320, 400, 480, 600`，保留前两块的轨迹观察点。末段起点用 `floor(0.8 × 600) = 480`，对比截至第 480 与第 600 轮的最佳验证 MSE，至少两个 a seed 的改善率须 ≤1%。
- 胜者复用为 seed 0/a，随后补 seed 1/2 的 a。a 阶段门通过后，同配置独立运行 seed 0/1/2 的 b。完整块共七条拟合轨迹。完整 readiness 通过后才进入四窗口测试。
- 固定 GRU 一层、hidden 32、共享三步输出头、训练期 RMS 缩放、Adam 默认设置、梯度裁剪 1.0、node chunk 2048、单线程。新 CUDA block 使用本机 `cuda`（GPU 0，RTX 5060 Laptop GPU，驱动 621.01）、Python 3.13 和项目依赖 `scratch/t006-gpu-packages` 中的 PyTorch `2.7.1+cu128`。拟合入口配置为确定性 float32、关闭 TF32，CuBLAS workspace 为 `:4096:8`。跨粒度比较沿用协议和验证口径，各块有独立节点、缩放、权重和成本证据。
- 首候选运行 ID 为 `p02-t006-r1-gru-v5-cuda-600-s0-lr1e3-a-20261204-01`。使用原 batch `p02-t006-effective-20261108-01` 及 [账本](../p02-t006-execution-20261108-01/ledger.json)，ledger ID 为 `f93290f346bc47e9914be45203c5edc3`。准备前有效用量为 12,218.28 秒，余额为 30,981.72 秒。完整七条轨迹的成本门待 r1 同轨迹第 6–10 轮实测，单 fit 1 小时、10 轮样本 15 分钟、批次累计 12 小时的限制照协议执行。

## 预检命令

在仓库根目录使用 PowerShell 运行。

```powershell
$env:PYTHONPATH = (Resolve-Path 'scratch/t006-gpu-packages').Path
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -m benchmark.multivariate_time_series.effective_temporal_training preflight `
  --purpose formal --plan research/phases/P02/t006-r1-gru-v5-cuda.json --tier 600 `
  --data-name r1 --data dataset/demand/r1.parquet --model GRU --seed 0 --device cuda `
  --run-id p02-t006-r1-gru-v5-cuda-600-s0-lr1e3-a-20261204-01 --output-root research/runs `
  --batch-id p02-t006-effective-20261108-01 `
  --ledger research/reports/p02-t006-execution-20261108-01/ledger.json `
  --out research/reports/p02-t006-r1-gru-v5-cuda-preflight-20261204-01/preflight.json
```

## 数据与验证参照

- [r1 需求表](../../../dataset/demand/r1.parquet)通过正式加载检查。数据为 `count`，36 个月，按 `(r1_id, skill_id)` 规范排序的 32,690 个节点。数据 SHA-256 和节点顺序 SHA-256 记录在[预检结果](preflight.json)和[验证参照结果](validation-baselines.json)中，两次读取身份完全一致。
- L6/H3 主切分训练窗口起点为 `0..18`，训练观察期至 2023-03。验证窗口起点为 `21`，使用 2022-10 至 2023-03 的输入预测 2023-04 至 2023-06。LastValue 对每个节点把 2023-03 的原始 count 重复三次，在同一验证窗口对 98,070 个元素计分。MAE 为 18.416702，MSE 为 14,535.510023，与 P01 实现逐项一致。验证参照核对未使用测试标签。
- 在本工作区的 `research/archives`、`research/runs`、`research/reports/nograph-baseline` 和归档索引中未找到 r1 共享 Ridge 验证证据。现存共享 Ridge 主协议包适用于 r0、region、r2。r1 Ridge 仍需绑定相同数据 SHA-256、节点顺序、训练期与验证窗口，使用 [P01 §5.2](../../phases/P01/protocol.md#52-共享-ridge主要的稳定学习参照) 的 27 个月逐节点标准化（`ddof=0`，常数节点标准差设 1），在固定五个 λ 中按原始单位验证 MSE 选择，平局取较大 λ，并保存验证 MAE/MSE。GRU 的训练期 RMS 与 Ridge 的逐节点标准化分别遵循各自协议。现有 P01 命令行的数据选项为 r0、region、r2，本轮到参照核对为止。

验证参照复算入口见 [check_validation_baselines.py](check_validation_baselines.py)。首次执行为 `python -m research.reports.p02-t006-r1-gru-v5-cuda-preflight-20261204-01.check_validation_baselines`，使用同一个 `PYTHONPATH`，在原账本计量并以独占创建模式保存结果。

## 预检与预算

[正式预检](preflight.json)于 2026-12-04 12:20:34（Asia/Shanghai）结束，退出码 1，`status=fail`。唯一失败项是系统可用内存 2,350,112,768 字节（2.19 GiB），门槛为 6 GiB。v5 计划及继承协议、源码、数据、依赖、单线程、输出目录、账本、worker 锁、RSS 监测和磁盘均通过。CUDA 基础张量运算通过，预检记录可用显存 1.39 GiB、总显存 7.93 GiB、CUDA 12.8、cuDNN 90701，具体设备 UUID 见 JSON。归一化计划 SHA-256 为 `1fcd8e14449e8e9a6c8ca29c0db42d3ff51e9c3e17a3a02eab5b2ea2e3358a9b`。

首次正式预检记 4.33 秒，LastValue/Zero 验证参照核对记 1.61 秒。内存恢复后，沿用上面的命令和原账本，将 `--out` 的文件名改为 `preflight-retry-02.json`。

[正式复检](preflight-retry-02.json)于 2026-12-04 18:22:16（Asia/Shanghai）通过，退出码 0，失败项为空。实测可用内存 13.65 GiB、磁盘 48.27 GiB、CUDA 可用显存 6.85 GiB。已核对两次预检的源码、计划哈希、数据与节点身份、线程约束和 GPU UUID 一致。

从[原账本](../p02-t006-execution-20261108-01/ledger.json)复核，复检记 3.58 秒。截至复检，累计实测及回放 11,327.80 秒，既有准备扣除 900.00 秒，有效用量 12,227.80 / 43,200.00 秒，余额 **30,972.20 秒（约 8 小时 36 分钟）**。完整块可行性需由 r1 成本样本判定。

停在正式复检通过。首候选拟合目录尚未创建，未启动 10 轮成本测量或拟合。Ridge 验证参照仍待补齐。证据保存在当前工作区。

## 续办的 Ridge 验证参照与首候选

收到继续操作的指示后，通过 [准备脚本](prepare_ridge_evidence.py) 在 CPU 单线程调用 P01 共享 Ridge 的现有 NumPy 实现。使用原 r1 数据、19 个训练窗口、27 个月训练期标准化及原始单位验证 MSE。五个 λ 均完成验证，选中 `1e-4`，验证 MAE 为 16.947256，MSE 为 21,053.146274。所选权重的预测已对原始验证标签复算，数据与节点哈希、月份、预处理和选模口径通过 T006 兼容性检查。五个候选、所选权重和数据身份见 [Ridge 验证证据](ridge-r1-validation.json)。原账本记 1.74 秒，首候选启动前余额为 30,970.46 秒。

首候选按冻结配置使用 `fit --purpose formal --data-name r1 --data dataset/demand/r1.parquet --model GRU --seed 0 --learning-rate 0.001 --device cuda --candidate-role screening --repeat-role a --plan research/phases/P02/t006-r1-gru-v5-cuda.json --tier 600 --remaining-fits 7`，沿用预检记录中的 run ID、输出根、batch 与账本。入口在同一训练轨迹的第 10 轮检查成本，通过后继续至第 600 轮。授权续办范围到首候选的成本判定及该轨迹的协议停止点。

[10 轮成本门](../../runs/p02-t006-r1-gru-v5-cuda-600-s0-lr1e3-a-20261204-01/cost.json)通过。样本耗时 54.69 秒，第 6–10 轮中位耗时 2.0179 秒。单次拟合保守估算为 3,192.32 秒，入口加计已用样本后的单 fit 检查值为 3,247.01 秒，低于 3,600 秒上限。在本样本耗时条件下，原账本累计七条拟合轨迹的投影为 34,575.81 / 43,200 秒，留下约 8,624.19 秒余量。其余候选仍需各自通过适用成本门。

[首候选报告](../../runs/p02-t006-r1-gru-v5-cuda-600-s0-lr1e3-a-20261204-01/report.json)于 2026-12-04 19:02:21（Asia/Shanghai）完成。600 轮、11,400 次更新的历史齐全，验证原始单位 MSE 最优点为第 552 轮，MSE 12,748.000768、MAE 29.732264。最优 checkpoint 的验证指标复算差异为 0。seed 0 这条轨迹按末段公式改善 0.3603%，区块的三 seed 末段门仍待判定。验证、源码、环境、命令和 checkpoint 随 run 保存在本地，`recovery/last.pt` SHA-256 已与完成状态核对。

原账本对首候选记 1,242.63 秒，累计有效用量为 13,472.16 / 43,200 秒，余额 **29,727.84 秒（约 8 小时 15 分钟）**。worker 锁已释放。下一条为 seed 0、`3e-3` 的 600 轮候选，仍需 fresh preflight 和同轨迹成本门。两条候选齐全后才冻选学习率。本轮到首候选完成为止，未运行第二候选或访问测试窗口。

## 第二候选与有限选择

seed 0、`3e-3` 的[正式预检](preflight-lr3e3-01.json)于 2026-12-04 19:05:48（Asia/Shanghai）通过，系统可用内存 11.26 GiB。计划、数据、源码、依赖和 CUDA 设备身份与首候选一致。第二候选 `p02-t006-r1-gru-v5-cuda-600-s0-lr3e3-a-20261204-01` 从默认初始化开始，使用原账本，剩余拟合数为 6。

[第二候选成本门](../../runs/p02-t006-r1-gru-v5-cuda-600-s0-lr3e3-a-20261204-01/cost.json)通过。10 轮样本为 52.25 秒，第 6–10 轮中位耗时为 1.8898 秒，单次拟合保守估算为 2,989.38 秒。按当前样本，含剩余六条拟合轨迹的累计用量投影为 31,410.33 / 43,200 秒。

[第二候选](../../runs/p02-t006-r1-gru-v5-cuda-600-s0-lr3e3-a-20261204-01/report.json)于 2026-12-04 19:25:45（Asia/Shanghai）完成 600 轮、11,400 次更新，最佳验证轮次为 248，MSE 13,270.224842，MAE 29.108853。验证指标复算通过，恢复文件哈希与完成状态一致。

[正式选模](../../runs/p02-t006-r1-gru-v5-cuda-600-20261204-01/selection.json)按原始单位验证 MSE 冻结 `1e-3`，复用第一条已完成轨迹作为 seed 0/a。两个候选各完成 600 轮。正式选模仅使用验证证据。本轮停在冻结学习率，seed 1/2 的 a 仍待运行。

原账本计第二候选预检 1.90 秒、拟合 1,148.88 秒、选模 6.13 秒。累计有效用量 14,629.08 / 43,200 秒，余额 **28,570.92 秒（约 7 小时 56 分钟）**。worker 锁已释放。

## 三条 a 轨迹与阶段判定

按冻结学习率补 seed 1/a 和 2/a。两条轨迹依次启动，沿用 600 轮计划、CUDA 环境和原账本。seed 1/a 的[正式预检](preflight-seed1-a-01.json)通过，剩余拟合数为 5。

seed 1/a 的[成本门](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-a-20261204-01/cost.json)通过，10 轮样本耗时 52.19 秒，第 6–10 轮中位耗时 1.8990 秒。Windows 替换账本文件时返回 WinError 5，父 run [暂停](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-a-20261204-01/status.json)，原账本登记 447.50 秒实耗。[恢复预检](preflight-seed1-a-resume-01.json)验证最后完整 checkpoint 为第 287 轮，随后从第 288 轮在同一 CUDA 环境和原账本内继续。

[seed 1/a 恢复运行](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-a-resume-20261204-01/report.json)完成第 288–600 轮，累计 11,400 次更新，最佳验证轮次为 584，MSE 13,202.830860，MAE 28.468439。最佳 checkpoint 复算通过，恢复文件哈希一致，续跑额外计入原账本 365.55 秒。seed 2/a 的[正式预检](preflight-seed2-a-01.json)通过，剩余拟合数为 4。

seed 2/a 的[成本门](../../runs/p02-t006-r1-gru-v5-cuda-600-s2-lr1e3-a-20261204-01/cost.json)通过，10 轮样本耗时 38.95 秒，第 6–10 轮中位耗时 0.9122 秒。父 run 因同一 Windows 账本替换错误[暂停](../../runs/p02-t006-r1-gru-v5-cuda-600-s2-lr1e3-a-20261204-01/status.json)，原账本登记 513.45 秒实耗。[恢复预检](preflight-seed2-a-resume-01.json)验证最后完整 checkpoint 为第 297 轮，随后从第 298 轮按原计划继续。

[seed 2/a 恢复运行](../../runs/p02-t006-r1-gru-v5-cuda-600-s2-lr1e3-a-resume-20261204-01/report.json)完成第 298–600 轮，累计 11,400 次更新，最佳验证轮次为 600，MSE 12,430.031616，MAE 27.986117。最佳 checkpoint 复算通过，恢复文件哈希一致，续跑额外计入原账本 465.25 秒。三条 a 的 epoch 历史均完整。

[正式 a 阶段判定](stage-r1-a-20261204-01.json)于 2026-12-04 20:05:57（Asia/Shanghai）通过，六项检查均通过，`next=b`。截至第 480 轮与截至第 600 轮的最佳验证 MSE 改善率分别为 seed 0 **0.3603%**、seed 1 **0.1989%**、seed 2 **10.9382%**。seed 0 和 1 满足 ≤1%，达到 2/3 规则。Ridge 验证证据通过兼容性检查。此时 `learning_ready=false`，还需三条独立 b 及完整重复性判定。

阶段命令使用正式 `stage` 子命令、v5 计划及 `--tier 600`，读取冻结选择目录、胜出 seed 0/a 和两条完成的恢复子运行作为 `--a-run`，并读取本目录的 `ridge-r1-validation.json`。阶段证据中保存所有实际输入的身份。阶段判定计入原账本 2.26 秒，累计有效用量 16,429.60 / 43,200 秒，余额 **26,770.40 秒（约 7 小时 26 分钟）**，worker 锁已释放。本轮完成 a 阶段判定，尚未启动 b 或测试。

## 独立 b 轨迹与完整 readiness

以[正式 a 阶段判定](stage-r1-a-20261204-01.json)作为 `--admission`，用冻结条件依次独立初始化 seed 0/1/2 的 b。每条轨迹仍需正式预检、同轨迹成本门和完整 600 轮。seed 0/b 的[正式预检](preflight-seed0-b-01.json)通过，剩余拟合数为 3。

[seed 0/b](../../runs/p02-t006-r1-gru-v5-cuda-600-s0-lr1e3-b-20261204-01/report.json)通过 10 轮成本门并完成 600 轮，原账本计 699.76 秒，验证摘要与同 seed a 一致。seed 1/b 的[正式预检](preflight-seed1-b-01.json)通过，剩余拟合数为 2。

seed 1/b 的[成本门](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-b-20261204-01/cost.json)通过，10 轮样本耗时 41.22 秒。Windows 账本替换错误触发[暂停](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-b-20261204-01/status.json)，原账本计 628.47 秒。[恢复预检](preflight-seed1-b-resume-01.json)验证第 440 轮检查点，同一条独立 b 轨迹从第 441 轮续跑。

[seed 1/b 恢复运行](../../runs/p02-t006-r1-gru-v5-cuda-600-s1-lr1e3-b-resume-20261204-01/report.json)完成 600 轮，原账本额外计 345.85 秒，验证摘要与同 seed a 一致。seed 2/b 的[正式预检](preflight-seed2-b-01.json)通过，剩余拟合数为 1。

[seed 2/b](../../runs/p02-t006-r1-gru-v5-cuda-600-s2-lr1e3-b-20261204-01/report.json)通过 10 轮成本门，样本耗时 51.51 秒，并于 2026-12-04 20:59:47（Asia/Shanghai）完成 600 轮。原账本计 1,173.01 秒。三条 b 均核对完成状态、11,400 次更新、最佳 checkpoint 验证复算及最后恢复 checkpoint 哈希。

[正式诊断](diagnose-r1-ab-20261204-01.json)通过。三组同 seed a/b 的验证预测最大绝对差和归一化 MAE 差均为 0。完整诊断正文的 SHA-256 已按现有实现复核。[正式 a/b 阶段判定](stage-r1-ab-20261204-01.json)确认七条拟合轨迹齐全、`learning_ready=true`、`next=report`。本轮结束于 readiness 通过，未访问测试窗口。

正式诊断和阶段判定分别记 0.47 秒及 2.16 秒。T006 原累计账本有效用量为 19,285.98 / 43,200 秒，余额 **23,914.02 秒（约 6 小时 39 分钟）**，worker 锁已释放。下一步用被冻结的 seed 0 胜者和完整通过的诊断生成四窗口测试报告，随后复算保存的指标。

## 四窗口测试与研究验收

[正式测试报告](../../runs/p02-t006-r1-gru-v5-cuda-600-test-report-20261204-01/report.json)用冻结的 seed 0/a（`1e-3`，第 552 轮 checkpoint）和原 CUDA 环境生成。报告入口通过完整诊断身份校验，随后对主切分起点 `24–27` 做 L6/H3 滚动预测，共 392,280 个预测元素。每一窗口使用对应时点的真实观测历史，测试分数仅用于描述。

| 预测起点 | 目标月份 | MAE | MSE | RMSE |
| --- | --- | ---: | ---: | ---: |
| 2023-06 | 2023-07–09 | 33.9610 | 41,842.18 | 204.5536 |
| 2023-07 | 2023-08–10 | 32.3721 | 21,239.36 | 145.7373 |
| 2023-08 | 2023-09–11 | 30.5675 | 31,167.68 | 176.5437 |
| 2023-09 | 2023-10–12 | 34.0942 | 61,761.16 | 248.5179 |
| 四窗口合并 | 2023-07–12，按窗口计入 | **32.7487** | **39,002.60** | **197.4908** |

[保存产物复算](recompute-r1-test-20261204-01.json)通过。复算读取保存的预测、标签、键、掩码和窗口身份，272 个数值字段及 3 个非负裁剪附加字段在 `1e-12` 容差内一致。邻居覆盖分组标记为不可用，现有原图覆盖入口的粒度校验限于 r0、region 和 r2。活动度、常数节点、职业上下文、窗口和预测步长结果见正式报告。

正式报告和复算分别计入原账本 21.81 秒和 0.46 秒。最终累计有效用量为 19,308.25 / 43,200 秒，其中既有准备扣除为 900 秒，余额 **23,891.75 秒（约 6 小时 38 分钟）**。worker 锁已释放。产物保存状态见[归档索引](../../archives/index.md#p02-t006-r1countgru-gpu-600-轮块2026-12-04)。

研究侧接受 r1/count/GRU 的 600 轮块。[r0/GRU](../p02-t006-v3-r0-gru-20261129-01/report.md)、[region/GRU](../p02-t006-region-gru-v5-cuda-20261203-01/report.md)和 r1/GRU 已各自完成有限选模、学习有效性检查、三组同 seed a/b 重复和四窗口测试复算，满足[阶段计划](../../phases/P02/plan.md)的 T006 验收条件。T006 结论适用于各粒度已登记的自身历史 GRU 条件，后续图增量检验按 T007 进行。

同口径简单基线比较、seed 2 末段解释和发布图覆盖映射见[后续补查](../../analyses/p02-t006-baseline-followup-20261205-01/report.md)。
