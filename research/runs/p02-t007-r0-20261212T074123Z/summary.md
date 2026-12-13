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

## Region CUDA 成本采样通过

2026-12-13，Codex 在新的云机宿主环境中恢复原批次。云机内核与 r0 一致，和上次 Region 预检不同。旧 Region 目录保留为 `region-pre-d058/`，当时未启动轨迹。沿用原共享账本和 r0 回执，在验收提交 `212a26f03936e91238792c1d9cbfbf51d94c6822` 下重新建立 Region 运行身份并预检。40 个源码及输入 Git blob 已校验，执行前后对照见[命令](region-formal/execute.sh)和[清单](region-formal/source-files.txt)。

[预检](region-formal/preflight.json)和[成本判定](region-formal/cost/decision-region.json)均通过。三条样本各完成 10 轮、190 次更新，第 10 轮 checkpoint 已核对 SHA-256。

| 轨迹 | 前 10 轮实测 | 600 轮外推 |
| --- | ---: | ---: |
| 自身 | 7.11 秒 | 11 分 54 秒 |
| 发布图 α=1 | 6.75 秒 | 12 分 41 秒 |
| 保度打乱图 α=1，图 seed 0 | 6.73 秒 | 12 分 42 秒 |

含 30% 余量，Region 全矩阵投影约 14 小时 49 分，低于 48 小时上限。r0 与 Region 当前累计投影约 16 小时 35 分，低于 124 小时上限。与 r0 的跨粒度前序证据可比。本次运行环境身份与 r0 匹配，成本入口走完全匹配路径，内核差异路径的依据见 [D058](../../decisions.md#d058-t007-跨粒度准入修订的软件就绪验收)。Region 与 T006 Region 在数据和自身 GRU 条件上有条件可比，图融合、软件入口和计时范围不同，成本采用本轮实测。

本轮停在成本准入。后续正式拟合使用同一运行身份，在原云机共享批次下调用 `fit --dataset region --purpose formal --device cuda`，从三条第 10 轮 checkpoint 接续。产物保存位置见[归档索引](../../archives/index.md#p02-t007-region-cuda-成本采样2026-12-13)。

## Region 正式拟合后台启动

2026-12-13 10:37:49（北京时间），经用户授权，在原工作目录 `/root/t007-formal-r0.ofH9PE6y` 以原解释器及依赖设置后台启动 `fit --run-dir "$PWD/research/runs/p02-t007-r0-20261212T074123Z" --run-id p02-t007-r0-20261212T074123Z --dataset region --purpose formal --device cuda`。启动前核对三个采样 checkpoint、运行身份、预检、成本准入及共享账本，云机与本机副本的 SHA-256 一致。后台启动进程为 1585，训练进程为 1587。启动核验时首条自身轨迹已接续，账本记录至第 22 轮。

收尾时先在云机原批次的 `region/` 核对 `exit-codes.txt`、`fit.stdout.json`、`fit.stderr.log` 和可能的 `pause.json`，再核对 54 条轨迹及最后完整轮。拟合完成后按冻结协议检查验证准入。

## Region 完成与验收

54 条轨迹于 2026-12-13 19:09（北京时间）完成，每条 600 轮。验证与测试的 a/b 重复检查均通过。测试前按验证 MSE 冻结 α=1。SharedRidge 归档从云机直接下载超时，改用本机 Git 中的同一公开归档，上传后校验 Git blob `269c27fdc9083cabee7b31954d95da38a8733a9a`。报告与保存产物复算均成功，复算报告 ID 一致且无差异。见[退出码](region-formal/exit-codes.txt)、[验证准入](region-formal/validation/admission.json)和[复算](region-formal/recompute.json)。

固定四窗口上，发布图在主 α 下相对自身历史的配对 MAE 收益中位数为 −14.94%，0/3 seed 为正。相对三张打乱图均值为 +0.25%，3/3 seed 为正，低于 1% 门槛。平均 RMSE 较 LastValue 高 17.30%。总体和预设分组均未达到门槛。敏感性 α=0.5 下，相对自身和打乱图的配对 MAE 收益中位数分别为 −7.65% 和 +0.08%，也没有达标分组。见[四窗口报告](region-formal/report/report.json)及[研究侧验收](../../decisions.md#d059-t007-region-研究侧验收)。

验证、报告和复算沿用上述解释器、模块及 Region 公共参数，依次调用 `validate`、`report --baselines "$region/p01-region-sharedridge-002.tar.gz"` 和 `recompute`。其中 `region` 是云机原批次下的 `region/` 目录。
