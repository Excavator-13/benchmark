# P02-T006 region/GRU v4 首候选执行与交接

类型：formal preflight / cost gate / fit / recovery。所属任务：P02-T006。
日期：2026-12-02，Asia/Shanghai。执行环境：当前 Windows 本机，CPU 单线程。
协议：`P2-effective-training-L6-H3-v4-region`，冻结 D045 400 轮档。

## 完成范围

使用正式入口对 seed 0、学习率 `1e-3` 的首候选进行 fresh preflight，并在同一轨迹上通过前 10 轮成本门。正式拟合达到 epoch 366 时，本会话进程被中断。检查点及账本保留后，以 parent-linked recovery 完成 epoch 367–400，完整轨迹共 400 轮（7,600 次更新）。这是 seed-0 两个学习率候选中的第一个，不构成冻结选择、readiness 或研究侧验收。没有生成四窗口测试结果。

## 预检与成本门

冻结计划 `benchmark/multivariate_time_series/temporal/plans/d045-region-v1.json` 的 SHA-256 为 `a0309a4a3cf1d7dba80c326bc104360a8589d6e76fa8cc98c31dd4582129e7f4`。fresh preflight 确认数据为 `dataset/demand/region.parquet`，16,345 个 region 节点、36 个月，数据 SHA-256 为 `27a946c787efcd5f1d2b25ca35bebd1392320d9b10920e771405a664db5e4a3f`，节点键 SHA-256 为 `ebb131183fa8a52b48287ee751471781e7fba0baa03466810533740f003a2d86`。冻结协议绑定、依赖、单线程、资源监测、输出身份及原 batch/ledger 检查均通过。可用内存约 18.8 GiB，磁盘余量约 60.6 GiB。

首轨迹 epoch 6–10 中位耗时为 3.06696 秒，10 轮耗时 61.729 秒。400 轮拟合估算为 3,228.343 秒，连同测得单 fit 时间低于 3,600 秒上限；剩余 7 次拟合的投影为 25,898.401 秒，成本门状态 `ok`。同一轨迹累计实际计费时间为 1,317.643 秒，其中 parent 执行 1,134.256 秒，recovery 执行 183.387 秒。成本样本只由 parent 第 10 轮产生，recovery 报告中的 `not_measured` 是恢复子进程单独生成的摘要，不覆盖 parent 已通过的成本门。

## 拟合结果与恢复

完成 run 为 [recovery child](../../runs/p02-t006-region-gru-v4-s0-lr1e3-a-resume-20261202-01/)。验证最优 epoch 为 346，原始单位 MSE 为 15,035.9690，MAE 为 33.7579；初始验证 MSE/MAE 为 586,877.6210 / 193.5328。保存指标复算的最大差异为 0，低于协议 `1e-6` 容差。完整拟合证据由 [parent](../../runs/p02-t006-region-gru-v4-s0-lr1e3-a-20261202-01/) 的 epoch 1–366 checkpoint/history 与 recovery child 的 epoch 367–400 延续共同构成。Parent 的 ledger 项记为 `paused`，child 为 `completed`，均使用 ledger ID `f93290f346bc47e9914be45203c5edc3` 和 batch `p02-t006-effective-20261108-01`。

恢复时发现正式 region `resume` CLI 在 parent 校验前访问不存在的 `args.model`，会抛出 `AttributeError`。测试尝试也发现 Windows 临时目录权限拒绝，导致两个测试模块的大量临时文件用例在 `C:\Users\...\AppData\Local\Temp` 下失败，无法据此确认代码修复。为避免改变已开始轨迹绑定源码，本次没有保留 CLI 源码修改；恢复通过给内部 handler 注入 parent 中已冻结的 `GRU` 字段完成。后续应通过既有 OpenSpec 工作流修复并独立验证正式 region resume 入口。该软件缺陷不改变已经完成轨迹的身份或训练数值。

## 后续候选与预算

第二学习率候选 seed 0、`3e-3` 的两次 fresh preflight 均因可用内存低于 6 GiB 门槛失败，分别测得约 5.62 GiB 和 5.32 GiB。第一次为 fit 内部预检，第二次留下[预检 JSON](../p02-t006-execution-20261108-01/preflight-region-gru-v4-20261202-02.json)。两次检查均未创建拟合 run。第二次预检后 ledger 有效累计用量约 4,620.52 秒，包含 900 秒既有保守扣除，剩余约 38,579.48 秒。

在可用内存恢复后，seed-0 `3e-3` 候选的 [fresh preflight](../p02-t006-execution-20261108-01/preflight-region-gru-v4-20261202-03.json)通过。该候选完成前 10 轮后触发成本停止。第 6 至 10 轮中位耗时为 7.76894 秒，400 轮估算为 8,142.775 秒。按成本门再计入已用样本时间，单 fit 判定值为 8,266.114 秒，高于 3,600 秒上限。剩余 6 次拟合的区块投影为 53,481.435 秒，也超过累计预算。[该 run](../../runs/p02-t006-region-gru-v4-s0-lr3e3-a-20261202-02/report.json)在第 10 轮以 `paused/cost_stop` 保存，验证 MSE/MAE 为 100,978.4296 / 59.8220。该证据用于成本诊断，完整选模、重复和测试留待后续。

当前 400 轮档只有 `1e-3` 完整轨迹和 `3e-3` epoch-10 成本诊断。研究任务仍为 `in_progress`，后续需由研究侧依据 D045 的成本和档位规则决定是否保留首候选证据、调整可执行范围或停止 region 块。

没有 commit、push、封存或核验异地备份。
