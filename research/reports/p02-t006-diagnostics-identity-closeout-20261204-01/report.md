# P02-T006 诊断摘要身份修复软件就绪验收

类型：software acceptance / delegation recycle。所属任务：P02-T006。
日期：2026-12-04，Asia/Shanghai。执行者：本会话研究侧 Codex。
对象：`repair-temporal-diagnostics-identity` 归档交付；核对 D046/v5 范围内的诊断摘要完整性修复并回收委托。

## 验收结论

**接受诊断摘要身份修复作为软件就绪证据并关闭 OpenSpec 委托。** 修复在配置化 diagnose 追加 `stage` 判定后，对最终诊断内容重算 `diagnostics_sha256`。报告入口仍校验摘要，未绕过既有消费者校验。合成回归将写出的摘要与除自身外的全部诊断字段重算比对，通过 `load_block_diagnostics` 读取保存的 diagnose 报告，并确认更改 `stage` 后会因摘要不匹配而拒绝。

归档 [独立验证报告](../../../openspec/changes/archive/2026-12-04-repair-temporal-diagnostics-identity/verification.md) 为 `Verdict: PASS`。验证状态文件 SHA-256 `35db408bea2b1e76c082bce0ffc4d46d40a47f9f8eb0edbd52f98f39537aff99` 与报告一致。当前 `diagnostics.py` 与回归测试 SHA-256 分别为 `41a6bb433fe8d03bb240a85abdeece7050acfe11a5de5f548da90bda8c9f8398` 和 `58f9b2f5d041bec9323309887347f6cba45a45de5ad3ee5bf03528482c4f8622`，均与验证快照相符。归档前确认活动变更目录已移除，归档 verification 的 basis 与当前实现内容一致。

诊断测试模块 29 项通过。用户在普通 PowerShell 运行的严格 change 校验为 1/1 通过；`openspec validate --specs` 为 6 项通过、0 项失败，输出中的长 requirement 提示均为 INFO。未访问正式测试期数据，未运行拟合或改变模型选择、学习、末段稳定性、重复性、测试隔离、成本或资源门槛。

## D046/v5 与已有研究证据边界

本修复补齐 D046 参数化训练族和 v5 staged reporting 已有行为的实现缺口，使带 stage 判定的诊断摘要符合报告入口已有的完整内容校验。修复和回归测试不改 v5 冻结协议、不改变 D047 GPU 执行环境身份，也不改变 region GPU 600 轮块的研究结论。

[region GPU 执行报告](../p02-t006-region-gru-v5-cuda-20261203-01/report.md)记载的原始 diagnose 报告、人工核验后生成的诊断修补副本、stage 判定、run、checkpoint 和四窗口测试结果均保留为历史证据，未重写或重跑。此次软件就绪不替代后续 r1/count/GRU 计划、fresh preflight、成本门、正式拟合或 T006 整体研究验收。T006 保持 `in_progress`。

## 证据与保存

- OpenSpec 归档：[change](../../../openspec/changes/archive/2026-12-04-repair-temporal-diagnostics-identity/)
- 独立验证：[verification](../../../openspec/changes/archive/2026-12-04-repair-temporal-diagnostics-identity/verification.md)
- 主规格：[recurrent-forecasting-entry](../../../openspec/specs/recurrent-forecasting-entry/spec.md)
- 既有实验事实：[region GPU 执行报告](../p02-t006-region-gru-v5-cuda-20261203-01/report.md)
- 决定：[D046](../../decisions.md#d046-t006-参数化训练族与同配置延长)、[D047](../../decisions.md#d047-t006-gru-的-gpu-执行环境)

本报告及相关研究状态记录随本次授权的软件收尾提交保存，提交身份由 Git 历史追溯；异地备份未核验。
