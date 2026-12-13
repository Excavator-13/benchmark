# P02-T007 云机 Region 预检与成本测量

本轮检查真实 Region 数据、发布图、三张保度打乱图和 CUDA 路径的准入。预检通过后测三条 10 轮样本，到成本判定处停止。600 轮目标、固定学习率、选模与测试边界见[冻结协议](t007-published-graph-protocol.md)。

## 准备与执行

使用 [r0 的原云机批次](../../runs/p02-t007-r0-20261212T074123Z/summary.md)，复用共享批次 ID、CUDA 环境、2048 节点分块和累计账本。开始前核对 r0 的账本、运行身份、预检、成本准入、验证准入、正式报告和复算回执。七个文件的 SHA-256 应与已确认的本机副本一致，且批次下应没有既有 `region/`。正式入口在采样前再次检查 r0 回执和运行环境身份。

从源码基准 `70b657aacfa39fd06cb660ea080855057bd32cc3` 补入下列路径。按执行脚本的 Git blob 清单核对复用源码和三个输入，任何差异均停止。

- `dataset/demand/region.parquet`
- `dataset/graph/region.parquet`
- `research/analyses/p02-t006-baseline-followup-20261205-01/region-neighbors.npz`

使用随本批次回传的执行脚本。脚本先调用 `preflight`，成功后调用 `cost-sample`。两个阶段都传入相同的 `--run-dir <原 r0 批次目录> --run-id p02-t007-r0-20261212T074123Z --dataset region --purpose formal --device cuda`。预检断言由正式入口生成，覆盖节点顺序、图 SHA-256、逐节点掩码、DDS v2、CUDA 探针和资源门。采样固定为 seed 0/a 的自身、发布图 α=1、打乱图 seed 0 α=1，各留第 10 轮 checkpoint。

## 停止与回传

准入按 `region/cost/decision-region.json` 判断，单条或总预算未通过时保留原始证据和暂停原因。准入通过后，正式拟合从三条原轨迹续跑，沿用同一批次、设备、设置及累计账本。

回传批次 ID、`region/` 内的执行脚本、源码清单、阶段退出码、预检、成本判定、日志、暂停回执（如有）和采样 checkpoint。另保存成本采样后的共享账本快照。核对回传清单与传输摘要，把条件可比性及尚未执行的项目记入运行摘要。

2026-12-13 实机核对覆盖上传、源码校验、真实数据预检和成本入口。成本入口在任何训练启动前被跨粒度环境校验拦下，10 轮采样与 checkpoint 回传尚无实机结果。见[实测记录](../../runs/p02-t007-r0-20261212T074123Z/summary.md#region-预检与采样准入)。

2026-12-13 按 D058 恢复时，先验证旧 Region 无拟合或成本样本，将其目录保留为 `region-pre-d058/`。在同一批次新建 `region/`，以当前同粒度运行身份重新预检。历史环境差异和执行脚本见[采样记录](../../runs/p02-t007-r0-20261212T074123Z/summary.md#region-cuda-成本采样通过)。
