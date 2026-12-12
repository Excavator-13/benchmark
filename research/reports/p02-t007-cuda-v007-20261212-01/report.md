# P02-T007 CUDA 小样例验证证据

执行 ID 为 `p02-t007-cuda-v007-20261212-01`，2026-12-12 在用户提供的 Linux RTX 2080 Ti 实例执行。范围是 [OpenSpec V-007](../../../openspec/changes/archive/2026-12-11-add-published-graph-comparison/verification.md#v-007-compatible-cuda-execution-evidence-is-unavailable) 的 CUDA 硬件验证。

## 条件与来源

云机通过 GitHub 公开 API 取回提交 `70b657aacfa39fd06cb660ea080855057bd32cc3` 的 34 个必要文件。逐文件校验 Git blob 哈希，回传后又核对本地文件的 SHA-256 与 OpenSpec 已归档快照一致。文件清单和复跑命令见[源码清单](source-files.txt)与[执行脚本](run-fixture.sh)。

使用仓库 fixture 生成的 8 节点 `r0` 合成数据，开发模式预算 12 轮、节点分块 4，GRU 为协议的 3,459 个参数。设备环境为 RTX 2080 Ti、驱动 580.76.05、Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8，使用确定性 float32 并关闭 TF32。与既有 CPU 小样例在被测 CLI 路径和模型定义上有条件可比。设备、软件栈和短预算有别，提供 CUDA 行为证据。实测配置见[环境版本](receipts/evidence/fixture.json)与[运行身份](receipts/run/run.json)。

## 回执与核对

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| CUDA 预检 | `pass`。跨分块图聚合的前向、反向和优化器更新成功，资源检查通过 | [预检回执](receipts/run/preflight.json) |
| 样例成本 | 三条 10 轮样本完成，样例成本准入 `pass` | [成本判定](receipts/run/cost/decision-r0.json) · [账本](receipts/run/ledger.json) |
| 发布图续跑 | 在同一设备上从 `r0-published-a1-s0-a` 第 10 轮续至第 12 轮，优化器更新次数从 190 增至 228。完整 checkpoint 身份与前 10 轮历史一致，两份 checkpoint 均含优化器状态 | [续跑 CLI 回执](receipts/evidence/resume.stdout.json) · [续跑核对](receipts/evidence/continuation-check.json) |

三个 CLI 退出码均为 0。首次回执核对读取了错误的 JSON 层级。修正脚本后针对原 checkpoint 重读核对并通过，两份 checkpoint 下载后的 SHA-256 均与云机记录一致。 [退出码](receipts/evidence/exit-codes.txt) · [第 10 轮摘要](receipts/evidence/published-epoch-10-summary.json) · [第 12 轮摘要](receipts/evidence/published-epoch-12-summary.json)

本轮执行止于 V-007 的合成样例。预检、采样和续跑材料留在本工作区及云实例，尚未提交、封存或核验异地备份。下一步由 OpenSpec 独立复核 V-007，软件验收以正式验证报告为准。
