# P02-T006 v3 实现恢复与提交后复核

类型：implementation recovery audit / post-commit verification。所属任务：P02-T006。
日期：2026-11-30，Asia/Shanghai。执行环境：当前 Windows 本机。
对象：`extend-effective-training-budget-v3` 的实现来源、研究侧委托指针和提交后验证基准。

## 结论

v3 runtime 已直接保存在现有 `benchmark/` 源码路径，并由 Git 提交恢复。实现提交为 `550c5cebf57c8763cd0c5c823c256797bc921034`，协议测试修正提交为 `ea743417c519c47977c66eb4d4b19e047e749a50`。完整 recurrent suite 在 `ea74341` 上 159 项通过。T006 仍未完成。

此前 v3 run provenance 的来源字段指向本机 `code-untracked/` 快照，`patch_bytes` 为 0。该目录被 `.gitignore` 忽略。本次逐一核对 manifest 中的 27 个源文件，27/27 均为 Git 跟踪文件，当前字节 SHA-256 与原 manifest 相符，因此源码可由提交恢复；本报告不把 ignored 快照目录说成已入库，也不移动源代码至特殊目录。

## 提交后验证

验证基准：当前分支 `zzy_p02_t006`，HEAD `ea743417c519c47977c66eb4d4b19e047e749a50`。v3 运行代码由其祖先 `550c5cebf57c8763cd0c5c823c256797bc921034` 保存；研究协议 `protocol-v3.md` 已在祖先提交 `3e01f2826017182c21a2f9cae6e76726ef42ec12` 中。

| 检查 | 结果 | 说明 |
| --- | --- | --- |
| manifest 源身份 | PASS | 27 个文件均 tracked，SHA-256 全部匹配；0 个缺失、0 个差异 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests` | PASS | 159 tests，684.039 秒；使用当前 checkout 下 ignored `scratch/` 作为 Windows Temp |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_temporal_engine.py -k test_configuration_violations_are_rejected` | PASS | 1 test；覆盖最终协议存在时接受合法 formal controls、拒绝非协议 epoch，并检查 v3→v2→v1 文档身份 |

首次提交后完整测试发现一条旧断言仍预期 `protocol-v3.md` 缺失时拒绝 formal controls。协议已冻结并入库后，该断言不再符合当前行为。本次更新测试检查 finalized protocol identity，并在新测试提交后重跑完整 suite。先前的沙箱测试因 PyArrow 写临时文件遇到 WinError 5，不计作代码失败。

## 历史 OpenSpec 验证的适用范围

原 [OpenSpec verification](../../../openspec/changes/archive/2026-11-29-extend-effective-training-budget-v3/verification.md) 保留原样。它记录的验证基准是 `6776f6e` 加 dirty worktree，并明确当时 `protocol-v3.md` 不存在。其 PASS 是该历史工作树的软件验证，不能单独证明代码已进入 Git、协议已纳入验证输入或远端已保存。

Git 顺序显示 OpenSpec archive 提交 `a7f562f` 早于包含 v3 research protocol 的 `3e01f28`；runtime 源码到 `550c5ce` 才正常提交。无法重排已发生的历史流程。本次通过在协议与 runtime 都已入库后，以当前提交运行完整 suite，建立了提交后的复核基准。原 verification 和原 closeout 报告均未改写。

## 委托记录

当前 `DELEGATION.md` 之前在工作树中指向 v3 `closed`，但未进入 v3 archive 或 research 交付提交。现按可确认事实修正指针并引用本报告。当前文件不能证明 OpenSpec propose 前已登记委托，Git 历史也未保存 v3 `open` 状态；登记先后不作推断。

## 边界

本报告验证的是已提交软件身份及其测试，不是新的正式实验，不重算 T006 结果、不重写旧 provenance、不修改 OpenSpec 历史报告。代码与协议测试提交已于 2026-11-30 推送到 `origin/zzy_p02_t006`，推送后的远端 HEAD 为 `ea743417c519c47977c66eb4d4b19e047e749a50`。测试日志位于 ignored `scratch/recurrent-tests-20261130-final.log`，不会作为仓库交付物。
