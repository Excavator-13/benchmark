# P02-T006 v3 r0/GRU 有界块执行与诊断

类型：formal experiment / saved-evidence diagnosis。所属任务：P02-T006。
日期：2026-11-29，Asia/Shanghai。执行环境：当前 Windows 本机，CPU 单线程。
协议：[P02 v3](../../phases/P02/protocol-v3.md)，科学版本 `P2-effective-training-L6-H3-v3`。

## 完成范围

按 D041 完成 v3 的 r0/count/GRU 有界块：两条 seed-0 screening/a 候选、验证 MSE 冻结 selection、seed 1/2 confirmation/a、三个 seed 的 confirmation/b、saved-evidence section-5 诊断、胜者四窗口 formal test report 和 saved-only recompute。D041 规定此块不自动扩展到 region、r2、LSTM 或 T007。T006 整体仍未完成。

首个 `1e-3` screening 尝试在 epoch 0 前因系统 Temp 目录清理权限错误失败，耗时 11.67 秒并保留在账本。`3e-3` screening 在 epoch 38 和 seed-2/a 在 epoch 376 均因 ledger 临时文件原子替换 WinError 5 暂停，已分别保留父 run，并以新身份从最后完整 checkpoint 恢复。恢复后两条轨迹均达到 400 epochs；所有暂停和恢复时长持续计入原账本。

## 拟合与选择

七条 400-epoch 轨迹及成本门均完成。两条 seed-0 screening 的验证原始单位 MSE 分别为 `1e-3: 193,911.81`、`3e-3: 243,982.37`，selection 冻结胜者为 `1e-3`，seed-0 胜者 run 链接复用为 repetition a。确认 a/b 的验证预测逐 seed 完全相同。

| Seed | Repetition | Epoch 6–10 中位数（秒） | 10-epoch 样本（秒） | 400-epoch 最佳验证 MSE / MAE | 最优 epoch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | a / screening 胜者 | 0.26594 | 11.93 | 193,911.81 / 110.153 | 240 |
| 1 | a | 0.57216 | 15.74 | 184,018.43 / 115.897 | 257 |
| 2 | a | 0.56521 | 16.25 | 185,161.10 / 111.182 | 268 |
| 0 | b | 0.60419 | 15.61 | 193,911.81 / 110.153 | 240 |
| 1 | b | 0.53561 | 16.33 | 184,018.43 / 115.897 | 257 |
| 2 | b | 0.55860 | 15.34 | 185,161.10 / 111.182 | 268 |

每条拟合的 epoch-10 成本门通过。三条 a 的 `b320` 与 `b400` 相同，预算末段相对变化均为 0。全部 required readiness gates 通过，诊断 `learning_ready=true`。零基线、确有学习、轨迹完整性、selection、身份及 a/b 重复门均通过；诊断没有读取测试分数。

## 四窗口测试结果

四窗口由冻结胜者 seed-0 `1e-3` a 轨迹生成，共 28,020 个预测元素。测试分数仅作描述，没有用于选择或 readiness 判定。

| 汇总 | MAE | MSE | RMSE |
| --- | ---: | ---: | ---: |
| 四窗口合并 | 181.9078 | 979,142.05 | 989.5161 |
| h1 | 172.1876 | 721,199.56 | 849.2347 |
| h2 | 207.8276 | 1,292,236.60 | 1,136.7659 |
| h3 | 165.7082 | 923,990.00 | 961.2440 |

| Forecast origin | Target months | MAE | MSE | RMSE |
| --- | --- | ---: | ---: | ---: |
| 2023-06 | 2023-07–09 | 212.2446 | 1,341,066.85 | 1,158.0444 |
| 2023-07 | 2023-08–10 | 163.9022 | 686,627.24 | 828.6297 |
| 2023-08 | 2023-09–11 | 172.6615 | 734,659.75 | 857.1229 |
| 2023-09 | 2023-10–12 | 178.8230 | 1,154,214.37 | 1,074.3437 |

测试报告标记 `coverage_available=false`，因此 context-qualified neighbor 分组不可用。该输出没有被转换为全隔离节点结论。

## 证据、记账与边界

- 首候选成本门及拟合：[seed-0 `1e-3` run](../../runs/p02-t006-r0-gru-v3-s0-lr1e3-a-20261129-02/)。
- 第二学习率候选：[seed-0 `3e-3` 父 run](../../runs/p02-t006-r0-gru-v3-s0-lr3e3-a-20261129-01/)及[恢复 child](../../runs/p02-t006-r0-gru-v3-s0-lr3e3-a-resume-20261129-01/)。
- Confirmation fits：[seed 1/a](../../runs/p02-t006-r0-gru-v3-s1-lr1e3-a-20261129-01/)、[seed 2/a 父 run](../../runs/p02-t006-r0-gru-v3-s2-lr1e3-a-20261129-01/)及[恢复 child](../../runs/p02-t006-r0-gru-v3-s2-lr1e3-a-resume-20261129-01/)、[seed 0/b](../../runs/p02-t006-r0-gru-v3-s0-lr1e3-b-20261129-01/)、[seed 1/b](../../runs/p02-t006-r0-gru-v3-s1-lr1e3-b-20261129-01/)、[seed 2/b](../../runs/p02-t006-r0-gru-v3-s2-lr1e3-b-20261129-01/)。
- 冻结 selection：[selection.json](../../runs/p02-t006-r0-gru-v3-20261129-01/selection.json)。
- Readiness diagnosis：[PASS JSON](../p02-t006-execution-20261108-01/diagnosis-r0-gru-v3-20261129-02.json)。第一次未提供 Ridge 的 incomplete 尝试保留在 `diagnosis-r0-gru-v3-20261129-01.json`，随后用既有 compatible Ridge evidence 生成 PASS。
- Four-window report：[formal test report](../../runs/p02-t006-r0-gru-v3-test-report-20261129-01/report.json)；saved-only metric verification：[recompute PASS](../p02-t006-execution-20261108-01/recompute-r0-gru-v3-test-20261129-01.json)。A/B 验证重复比较已由 readiness diagnosis 完成；只有冻结胜者有测试报告，故独立测试期 A/B compare 不适用。
- 预算：[原 batch ledger](../p02-t006-execution-20261108-01/ledger.json)，batch `p02-t006-effective-20261108-01`，ledger ID `f93290f346bc47e9914be45203c5edc3`。运行结束后 measured/replayed 与既有 900 秒保守扣除均保留，12 小时额度未耗尽。

v1/v2 与 v3 共用验证期，v3 不是新盲测。此块结果只支持当前协议下 r0/count/GRU 的 v3 readiness 与四窗口描述，不证明 region、r2、LSTM 或图收益，也不完成完整 T006。未 commit、push 或封存；异地备份未核验。
