# P02-T010 共享技能图 r0 实机运行

## 计时观察

按本地回传账本从零起算的 200、15000、33000 位置各取 800 条记录，训练和检查点两类计时段的中位数之和分别约为 0.53、1.12、1.71 秒。每轮两次记账都扫描历史并重写账本，可能增加后期开销。未单独测量各项耗时，无法确定因果占比。

## 运行与验收

2026-12-19，Codex 经 SSH 在 RTX 2080 Ti 上按 [v1 协议](../../phases/P02/t010-shared-graph-protocol.md)执行。预检及成本准入通过，48 条轨迹完成，验证通过，16:32 完成复算。账本累计 23757.93 秒，低于 8 小时上限。未换机。

远端工作目录为 `/root/autodl-tmp/t010-1219`，证据在其下同名 research/runs 目录。前两次初始化因协议文档缺失留下 015249Z、015405Z 目录，均未训练。正式运行使用本地基准 `1ab3fb78ab2ee6e8cfb506105e38f542acdb2fce` 的 T010 模块与图加载依赖，其他模块及 r0 数据来自远端 `/root/t007-formal-r0.ofH9PE6y`，依赖来自 `/root/t007-cuda-v007-20261212-01/deps`。实际源码以 run.json 和 preflight.json 的身份记录为准。

按 [执行指导](../../../benchmark/multivariate_time_series/shared_graph_comparison/EXECUTION.md) 顺序执行 init-run、prepare、sample、fit、validate、report、recompute。r0 数据及 T007 历史目录来自上述旧工作区，SharedRidge 使用该历史目录下的 p01-r0-sharedridge-002.tar.gz，T009 使用 p02-t009-occupation-20261107-01。各阶段输出见 return/ 下日志。与 T007 在同四窗口配对条件下有条件可比，历史测试已查看，发布图截止日期未知。

[报告](return/report.log)选出 α=0.5。三个种子的总体 MAE 均劣于自身和同 α 打乱图均值，收益中位数分别为 −184.25% 和 −4.01%。总体 RMSE 均值 1301.74，LastValue 为 925.26。总体和预设组均未达标。结论仅覆盖固定评测期的整套加权关系。

[实机复算回执](return/scratch/t010-shared-graph/receipt.json)通过，报告与复算结果一致。本地核对 [清单](return/research/runs/p02-t010-shared-graph-20261219T015441Z/manifest.json) 全部 427 项，含 426 个直接匹配文件和账本前 38460 条，后续两条为报告与复算。源码快照中的 `._` 文件按原始字节保留。未另做本机复算。
