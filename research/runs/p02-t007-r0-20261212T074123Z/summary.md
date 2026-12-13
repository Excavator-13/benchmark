# P02-T007 真实 r0 发布图对照

Run ID 为 `p02-t007-r0-20261212T074123Z`。2026-12-12 由 Codex 在用户提供的 Linux RTX 2080 Ti 云机执行。先按 [r0 云机执行指导](../../phases/P02/t007-r0-cloud-guide.md)完成正式预检与成本采样，后按用户授权续跑全矩阵并完成报告与复算。

完整克隆超时后，复用既有 CUDA 小样例的源码子集，并补齐真实需求、发布图和冻结的覆盖掩码。云机逐项校验全部 37 个 Git blob，本机将回传清单与提交 `70b657aacfa39fd06cb660ea080855057bd32cc3` 再核对。实际执行见[命令](execute.sh)、[文件清单](source-files.txt)和[运行身份](run.json)。运行使用 PyTorch 2.8.0+cu128、CUDA 12.8、单线程与节点分块 2048。与 T006 r0 在 count 数据、切分和自身 GRU 定义上有条件可比。设备、执行入口和本轮采样范围不同，成本采用本批实测。

真实数据[预检](preflight.json)通过，预检和成本采样的[退出码](exit-codes.txt)均为 0。三条样本均完成第 10 轮和 190 次更新，云机 checkpoint 的 SHA-256 与轨迹摘要一致。

| 轨迹 | 前 10 轮实测 | 400 轮外推 |
| --- | ---: | ---: |
| 自身 | 2.23 秒 | 59.92 秒 |
| 发布图 α=1 | 1.28 秒 | 74.61 秒 |
| 保度打乱图 α=1，图 seed 0 | 1.13 秒 | 74.41 秒 |

[成本判定](cost/decision-r0.json)通过。含已用时间和 30% 报告、复算及其他开销余量，54 条完整拟合的 r0 总成本投影为 5,183 秒，约 86 分钟，低于 8 小时上限。累计活动耗时见[账本](ledger.json)。

成本采样停在准入处。云机运行目录为 `/root/t007-formal-r0.ofH9PE6y/research/runs/p02-t007-r0-20261212T074123Z`，三个采样 checkpoint 的哈希见[校验记录](checkpoint-sha256.txt)。本机完整产物的位置和保存状态见[归档索引](../../archives/index.md#p02-t007-r0-对照2026-12-12)。

## 完整矩阵后台启动

2026-12-12 按用户授权，在同一云机核对三个采样 checkpoint 的 SHA-256 后，沿用同一工作目录、批次身份、环境和参数，以 `nohup` 执行 `fit --dataset r0 --purpose formal --device cuda`。后台启动进程 PID 为 3699，Python 训练进程 PID 为 3700。启动检查时自身分支的 checkpoint 已在训练中更新。

按约定确认启动后交还控制，用户返回后核对退出状态、54 条轨迹及暂停记录。见[拟合回执](fit-result.json)。

## r0 完成与验收

54 条轨迹均完成 400 轮，最后一条在北京时间 17:36 完成。随后 [验证准入](validation/admission.json)通过，在读取测试窗口前选定 α=0.5。SharedRidge 冻结基线下载首次超时，自动重试完成并通过 Git blob 校验。四窗口报告和保存产物复算都通过，复算报告 ID 一致且无差异。见[执行脚本](validate-report.sh)、[退出码](exit-codes.txt)及[复算回执](recompute.stdout.json)。

在固定四窗口上，发布图相较自身历史和三图打乱均值的配对 MAE 收益中位数分别为 −3.69% 和 −0.10%，两个对照均为 0/3 seed 正收益。发布图的平均 RMSE 较 LastValue 高 5.07%，超过 1% 上限。全网格及预设分组均未达到收益标准。结果适用于本 r0 固定评测期和协议。见[本机完整报告](report/report.json)及[研究侧验收](../../decisions.md#d055-t007-r0-研究侧验收)。

## Region 预检与采样准入

2026-12-13，Codex 在原云机工作目录和共享批次中按 [Region 指导](../../phases/P02/t007-region-cloud-guide.md)执行。r0 累计账本与六份前置回执的本机和云机 SHA-256 一致。Region 执行前逐项核对了源码及冻结输入的 40 个 Git blob，基准为 `70b657aacfa39fd06cb660ea080855057bd32cc3`。实际命令见[执行脚本](region/execute.sh)。

[真实数据预检](region/preflight.json)通过，覆盖 16,345 个节点，三张 DDS v2 控制图、覆盖掩码、CUDA 探针及资源检查均通过。成本入口在第一条轨迹启动前返回 2，暂停原因为 `previous_granularity`。三条采样轨迹均未启动。见[退出码](region/exit-codes.txt)、[暂停回执](region/pause.json)和[累计账本快照](region/ledger-after-region-sampling.json)。

逐项核对 `_previous_evidence` 时，批次 ID、协议、训练设置以及 r0 的预检、成本判定、验证准入、报告和复算回执均通过。运行环境仅有 Linux 内核版本不同，r0 为 `5.4.0-182-generic`，Region 为 `5.4.0-126-generic`。RTX 2080 Ti、计算能力、显存、glibc、PyTorch 2.8.0+cu128、CUDA 12.8、cuDNN 9.10.2、NumPy 1.26.4 与确定性设置一致。跨粒度的前序证据有条件可比，内核差异可能影响计时，Region 成本以本粒度实测为准。当前软件仍按环境全等阻断，处理候选见 [D057](../../decisions.md#d057-t007-跨粒度环境可比性候选)。
