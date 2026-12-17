# Run p02-t012-r0-20261216T234336Z

类型：experiment。所属任务：P02-T012。执行者：Codex，用户指定的 Linux RTX 2080 Ti 云机。2026-12-17 08:13（北京时间）完成。运行状态：succeeded。

按 [T012 v2](../../phases/P02/t012-evolvegcnh-protocol.md) 检验 r0 的真实发布图相对于仅自环和三张保度打乱图的收益。基准提交为 `b63260398a959468f5de1967c51181e13841f2b0`。从该提交导出的源码及输入在云机通过归档 SHA-256 与 536 个 Git blob 校验。云机使用导出目录，runner 的 `git_head` 记为 `unknown`，来源以导出包内的提交身份与 blob 校验为准。

## 预检与采样

[预检](preflight.json)在真实 r0 数据和三张控制图上通过，CUDA 小图算子探针通过，训练路径使用 FP32、关 AMP 和 TF32。三条模型 seed 0 的 A、B、C0 各完成十轮，按[成本回执](cost-sample.json)整批 18 条拟合预计尚需 29.6 分钟，含累计消耗及 30% 报告余量的总投影为 38.6 分钟，成本准入通过。[执行配置](execution-config.json)采用历史 r0 的 8 小时作为本次运行和账本时长上限，并取 RAM、显存、磁盘各 4 GiB 作为最低可用资源阈值。

与 [T008 r0 真实图历史运行](../../reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md)有条件可比。需求内容、节点顺序、训练 RMS、学习率和每条训练轮数一致。云机设备、依赖版本及图执行实现存在差异，T008 结果仅供参照，成本使用本次实测，T012 的配对在本批内完成。

实际依赖在 [预检环境段](preflight.json)记录。PyG Temporal 从 T012 独立依赖目录导入，安装包元数据为 `0.56.2`，包内 `__version__` 为 `0.54.0`，后者是 runner 写入的值。

## 执行与恢复

云机运行目录为 `/root/autodl-tmp/p02-t012-b632603/research/runs/p02-t012-r0-20261216T234336Z`。从三条采样轨迹的 checkpoint 接续，先依次完成三组 a/b。runner 要求三组验证重复均通过才放行剩余 12 条 a。选模须通过验证检查才能进入测试报告，再从已保存产物复算。

[验证重复回执](pair-gate.json)三组均通过，归一化 MAE 差和最大预测差均为 0。北京时间 07:56:55，[后台脚本](continue-background.sh)在云机独立会话中接管，PID 为 3971。接管时七条轨迹均已完成 500 轮，下一条训练已启动。回来先读云机的 `background.exit`、`background.log`、`exit-codes.txt`。无退出文件时核对 PID 及当前轨迹。有退出文件时按退出码、各阶段回执和暂停记录核对最终状态。

## 四窗口结果

18 条轨迹各完成 500 轮，[选模](selection.json)与测试准入通过。三组测试 a/b 的归一化 MAE 差和最大预测差均为 0。[退出记录](exit-codes.txt)各阶段均为 0，[保存产物复算](recompute.json)通过，最大绝对差为 0。

[测试报告](report.json)按冻结门槛判为 `valid_no_gain`。真实图的总体 MAE 相对仅自环的配对中位收益为 −24.70%，0/3 个 seed 为正。相比三张保度打乱图的 MAE 均值，中位收益为 +0.053%，3/3 个 seed 为正，低于 1% 门槛。真实图跨 seed 平均 RMSE 相比 LastValue 高 174.84%。预设分组均未达到两项 MAE 收益门槛。结论限于 r0 固定评测期和本协议共同配置。

## 初始化敏感性

[测试报告](report.json)中，seed 1 在仅自环、真实图和打乱图上均于第 16 轮选模，测试 MAE 均远高于另两个 seed。[T008 r0](../../reports/p02-t008-r0-evolvegcn-h-v1-cuda-20261214-01/report.md) 的真实图出现相近现象。固定 seed 的执行重复与不同初始化的表现差异可以并存。三个 seed 各自的真实图 MAE 均高于仅自环，退化方向不依赖单个异常 seed。现有结果不足以定位优化原因。

保存位置与状态见[归档索引](../../archives/index.md#p02-t012-r0cuda-图消融2026-12-17)。
