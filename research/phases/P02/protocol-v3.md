# P02-T006 有界跟进协议 v3：r0/GRU 固定 400 轮

科学版本：`P2-effective-training-L6-H3-v3`。制定及冻结日期：2026-11-29。
依据：[D041](../../decisions.md#d041-t006-v2-预算末段失败后的固定预算跟进候选)及用户接受决定。
适用范围：仅为 P02-T006 的 r0/count/GRU 有界跟进块定义条件。它不是三粒度 GRU/LSTM 完整任务验收，也不自动放行 T007。
状态：研究侧协议已冻结；软件独立验证见 [v3 OpenSpec 归档](../../../openspec/changes/archive/2026-11-29-extend-effective-training-budget-v3/verification.md)。formal 执行仍须在本机 fresh preflight，且逐块通过成本门。

## 1. 版本关系与历史身份

本版本继承 [v2](protocol-v2.md)，并通过 v2 继承 [v1](protocol.md) 和 P01 对应定义。除本文件明确替换的训练预算、固定诊断点、预算末段区间、r0/GRU 首块范围及相应身份外，沿用 v2/v1 中的数据边界、27 个月训练观察期、统一 RMS、L6/H3、窗口和分组、模型初始化、更新次序、Adam 与梯度裁剪、CPU 确定性单线程、有限验证选模、三 seed a/b、原始单位指标、测试隔离、学习与重复阈值、资源限制及保存规则。

祖先文档固定身份如下。

| 文档 | 固定 SHA-256 |
| --- | --- |
| 本文件，v3 | 由软件入口按 UTF-8/LF 规范化后读取并写入每个 v3 产物身份；不可在运行中改写 |
| [P02 v2](protocol-v2.md) | `c454954e9443cc363ebf94a23809d8ee003ecdc7844b693d38cb5f304db283d0` |
| [P02 v1](protocol.md) | `2f583a3a7f771cfe82c36eb8983e37bfadf65c7c1ee62355d97bdae34872a5f2` |

每个 v3 provenance、effective condition、selection、report 与 recovery 必须绑定有序身份 `v3 → v2 → v1`。旧 v1/v2 run、预算、selection、diagnostic、checkpoint 和结论保持原样，不续训、不拼接、不重标成 v3。v1/v2 与 v3 使用相同验证期，因此 v3 是预算跟进，不是新的盲测，也不能单独建立跨时间泛化结论。

## 2. 相对 v2 的唯一科学替换

| v2 条目 | v3 冻结定义 |
| --- | --- |
| 完整拟合预算 | 每条 v3 fit 固定 400 epochs、每轮 19 次更新，共 7,600 updates；不早停、不按曲线动态延长 |
| 固定参数诊断点 | 初始化、10/50/100/200/300/400 epochs 及最终所选 checkpoint；中间诊断点不构成额外候选或独立 fit |
| checkpoint 选择 | 在 epoch 1..400 的验证原始单位 MSE 中选最优，精确平局选较早 checkpoint；模型和对应 optimizer 状态不可变 |
| 预算末段门 | 对每个 a seed 比较 `b320=min(best validation MSE through epoch 1..320)` 与 `b400=min(best validation MSE through epoch 1..400)`，计算 `(b320-b400)/max(1e-12,b320)`；二者均为零时记 0。至少 2/3 个 a seeds 不超过 1% 才通过 |
| 保守拟合估计 | 同一候选 epoch 6..10 完整 epoch 时间中位数为 `t`，估计为 `1.3*(setup+2*400*t)`；该估计不代替首候选实测成本门 |

继承 v2 的确有学习门、Zero 基线门、有限轨迹门、a/b 重复门、身份门和其他全部 section-5 门槛，不因本次预算末段失败而放宽。只有所有 required readiness gates 全部通过，才可生成显式四窗口测试报告。未通过时保留失败诊断，不读取测试期。

## 3. 范围、有限矩阵与重新初始化

本版 software/formal scope 仅为 `r0/count/GRU`。它先检验 D041 接受的单个有界跟进块，不自动扩展到 region、r2、LSTM、图比较、T007 或后续预算版本。其余 T006 范围仍保留，之后是否及如何继续须依据本块证据和研究决定另行安排。

本块最多七次 400-epoch fit。

| 顺序 | Seed | 角色 | 学习率 | 规则 |
| --- | ---: | --- | --- | --- |
| 1 | 0 | screening/a | `1e-3` | 完整 400 epochs；首先作为首候选取得 10-epoch 同轨迹成本样本 |
| 2 | 0 | screening/a | `3e-3` | 完整 400 epochs；按验证 MSE 与第一候选完成有限选择 |
| 3 | 1 | confirmation/a | 冻结胜者 | 新默认初始化 |
| 4 | 2 | confirmation/a | 冻结胜者 | 新默认初始化 |
| 5 | 0 | confirmation/b | 冻结胜者 | 与胜者 seed-0 a 作独立重复 |
| 6 | 1 | confirmation/b | 冻结胜者 | 与 seed-1 a 作独立重复 |
| 7 | 2 | confirmation/b | 冻结胜者 | 与 seed-2 a 作独立重复 |

只使用验证原始单位 MSE 选学习率，精确平局选择较小值；胜出的 seed-0 screening 轨迹通过链接复用为 a，不重训。b 不参与配置选择。每条 v3 轨迹从对应 seed 的默认初始化开始，不能从 v1/v2 checkpoint、v2 a/b 或失败部分续接。每次 fit、恢复 child 和 report 使用不覆盖历史的新 v3 身份；被中断或失败的尝试保留并计入累计预算，不允许无限重试或换身份重置成本。

## 4. 成本连续性、资源门与正式执行顺序

沿用 v2 的原 batch `p02-t006-effective-20261108-01`、原 ledger `research/reports/p02-t006-execution-20261108-01/ledger.json` 及 ledger ID。保留全部 v1/v2 measured/replayed 条目和已登记预算扣除，不清空、不重建、不另开 ledger。整个修订链累计主动执行上限继续为 12 h。

以下限制逐项继承：单次拟合最多 60 min；成本样本最多 15 min；单 worker、单线程；启动可用内存至少 6 GiB；目标盘空闲至少 5 GiB；进程树 RSS 停止线 8 GiB，采样间隔不超过 5 s。资源监测失败或越界即停止并保存最后完整 epoch checkpoint。

每个执行对象均用当前 Windows 执行机、实际源码/依赖、协议身份及原 ledger 重新 fresh preflight。不能复用先前 v2 preflight 作为 v3 放行依据。首个 `1e-3` seed-0 候选须先在同一训练轨迹上完成 10 epochs 成本样本，单次样本上限 15 min、拟合估计上限 60 min、本块剩余拟合成本投影须处于当前 batch 12 h 额度内；通过后在同一轨迹继续到 400 epochs，不重启样本。未实测块的成本仍未知，不因 r0/GRU 结果自动展开。

正式顺序为：v3 协议 finalized 并绑定身份 → 首候选 fresh preflight → 首候选同轨迹成本门 → 第二学习率候选 → 冻结 selection → 其余 a/b fit → saved-evidence section-5 诊断 → 诊断全通过后才可显式生成测试报告及适用的 saved-only recompute/compare。任何上游 gate 失败都按本协议停止，不访问测试标签。

## 5. 执行证据与解释边界

软件实现、独立验证和 synthetic fixtures 只证明软件就绪，不证明真实数据学习门、真实成本门、`learning_ready` 或 T006 完成。v2 的 200-epoch a/b 结果保留为历史失败与预算依据，不计作 v3 拟合、selection 或 readiness 证据。v3 与旧版本共享验证期，报告须明示这一点；不能称为新盲测或把 400-epoch 结果推广至其他数据/模型。

D041 预算复核对七次新 400-epoch r0/GRU fit 的约 3,382.7 秒估算仅供预估，绝不替代 fresh preflight、实测成本门或当前 ledger 可用额度检查。若首候选成本门失败、任何资源/身份门失败、预算末段门失败或累计 12 h 将耗尽，保存证据并停止；不得自动改成更高 epochs、放宽阈值、进入图比较或启动其他数据块。后续条件变化须另有被接受的版本化研究决定及其软件/验证流程。
