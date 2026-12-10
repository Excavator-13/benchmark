# P02-T008 v6 LSTM 软件就绪验收与委托回收

类型：software acceptance / delegation recycle。所属任务：P02-T008。
日期：2026-12-10，Asia/Shanghai。执行者：本会话研究侧。
对象：`extend-effective-temporal-lstm-t008` 归档交付；对照 [D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)、[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托) 及 [v6 LSTM 协议](../../phases/P02/protocol-v6-t008-lstm.md)与其[冻结绑定](../../phases/P02/protocol-v6-t008-lstm.binding.json)，核对独立验证与内容指纹并回收委托。

## 验收结论

**接受 `extend-effective-temporal-lstm-t008` 作为 P02-T008 v6 LSTM 软件就绪证据并关闭 OpenSpec 委托。** 本次交付在参数化 `v5` 基础上扩展了 `P2-effective-training-L6-H3-v6-t008-lstm`（`v6`）`count/LSTM` 正式入口支持，保持 `LSTM(1, 32)` + 共享 `Linear(32, 3)`、`4,579` 运行时参数量校验、仅取最后输出隐状态 `h`、`r0`/`region`/`r1` 范围与冻结协议链/绑定哈希校验、独立 T008 批次与累计账本（`p02-t008-lstm-v6-20261210-01`、`research/reports/p02-t008-execution-20261210-01/ledger.json`）及与 `T006` 的双向隔离、同条件 continuation、cohort 校验、readiness 门控、saved-only 复算以及 opt-in CUDA 确定性执行，同时保持既有 `v1..v5` 协议、CLI 默认 `--model GRU` 与历史 `T006` 证据不变。

## 结束判据与内容指纹核对

按 [DELEGATION](../../../DELEGATION.md) 结束判据逐条只读核对：

1. **活跃变更目录已移除**：`openspec/changes/extend-effective-temporal-lstm-t008` 已不存在（仅保留归档目录）。
2. **归档独立验证 PASS 与 Basis 一致**：
   - 归档报告 [verification.md](../../../openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/verification.md) 存在，`Verdict: PASS`（Verified at `2026-12-10T19:05:50+08:00`；Verified revision `c9469144686115e56fa411191cb6fad7f1553d41` + 本变更工作区改动）。
   - 归档 `verification-state.json` 自身 SHA-256 为 `997e12cceb797b34dcce00518015b33dbc54db8a91618f4eef7436f09056a428`，与 `verification.md` 记录一致。
   - 全量比对 `verification-state.json` 所记录的 **2,745** 个文件：
     - 归档前 5 个变更目录文件（`.openspec.yaml`、`proposal.md`、`design.md`、`tasks.md`、`specs/recurrent-forecasting-entry/spec.md`）映射到归档目录 `openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/` 后 **5/5 一致（0 mismatch）**。
     - 其余 2,740 个文件中 **2,739/2,740 一致**，包含全部 9 个 `benchmark/multivariate_time_series/temporal/*.py` 源码文件、2 个测试文件（`test_temporal_cli.py`、`test_temporal_plan.py`）、[v6 LSTM 协议](../../phases/P02/protocol-v6-t008-lstm.md)、[冻结绑定](../../phases/P02/protocol-v6-t008-lstm.binding.json)、[r0 400 轮计划](../../phases/P02/t008-r0-lstm-v6-cuda.json)、[DELEGATION](../../../DELEGATION.md) 及全部 `research/` 文件。
     - 唯一变动文件为同步后的主规格 [recurrent-forecasting-entry/spec.md](../../../openspec/specs/recurrent-forecasting-entry/spec.md)（SHA-256 由 `c87ab4283094b905a31cc7c07b850fbb1c8935d5abd65e486240c93d5ef060fc` 变为 `cf0c7dce9e8d910cecc52c696e1b8fc352c31c80dd4fdbfc9e3e0e3bbc8bc833`，`git diff` 为 `+59/-3` 行），逐行核对与归档 delta spec 中的 1 条 `MODIFIED`（允许 `v6` LSTM opt-in CUDA）和 4 条 `ADDED` 需求完全一致。

## 独立验证摘要与非阻塞残留

引用归档 [verification.md](../../../openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/verification.md) 的独立核验结果（研究侧不重跑整套验证）：

- `openspec status`（`17/17` 完成）与 `openspec validate --strict`（`valid: true, issues: []`）通过；`t008-r0-lstm-v6-cuda.json` 通过 `protocol-v6-t008-lstm.binding.json` 与 5 份有序祖先文档哈希校验（`binding_ok: True`）。
- 专项测试 `T008ParametricLstmTests` 与 `T008LedgerCliTests` **6/6 PASS**（含在 `NVIDIA GeForce RTX 4060 Laptop GPU` CUDA 上实际执行 `test_v6_lstm_cuda_smoke_and_rng_recovery`、实测参数量 `4,579`、首次正式 `preflight` 建 T008 账本与 `T006` 双向隔离、同条件 continuation 与跨版本 `v5`/`v6` 拒绝、readiness 门控与 saved-only `recompute`）。
- 公开入口回归 `test_effective_temporal_training.py` **7/7 PASS**；全量时序回归（237 项）**234 PASS / 3 ERROR**，其中 3 项报错全部源于非管理员 Windows 环境下调用 `Path.symlink_to(..., target_is_directory=True)` 缺少 `SeCreateSymbolicLinkPrivilege`（`OSError: [WinError 1314]`，位于未改动的既有测试与未改动模块 `artifacts.py`/`checks.py`），属于非回归环境限制。
- **正式运行条件提醒**：`T008LedgerCliTests` 中针对首次正式 `preflight` 建账本路径通过 `mock.patch.object(resources, "resource_availability", ...)` 隔离了宿主机瞬时空闲内存波动（验证期间实测曾为 ~2.56 GiB）；真实正式 `preflight` 仍按协议强制要求可用内存 `>= 6 GiB`。

## 研究边界与保存说明

- 本次软件就绪验收**不代表**正式实验已经开始或 P02-T008 已完成；`research/reports/p02-t008-execution-20261210-01` 目录当前尚不存在，真实 T008 账本尚未创建，未触及正式测试窗口。
- 既有 `v1..v5` 协议、历史 `T006` 证据及旧运行身份均未修改；`P02-T008` 保持 `todo`，下一步待授权后执行 `r0/count/LSTM` 正式 fresh preflight 与实验，随后再筹备第二条委托 `add-t008-evolvegcn-h-comparison`。
- 本次回收仅更新研究记录与关闭委托，未启动实验、未封存、未执行 `git commit` 或 `git push`；异地备份未核验。

## 证据与关联链接

- OpenSpec 归档：[2026-12-10-extend-effective-temporal-lstm-t008](../../../openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/)
- 独立验证：[verification.md](../../../openspec/changes/archive/2026-12-10-extend-effective-temporal-lstm-t008/verification.md)
- 主规格：[recurrent-forecasting-entry/spec.md](../../../openspec/specs/recurrent-forecasting-entry/spec.md)
- 协议与计划：[v6 LSTM 协议](../../phases/P02/protocol-v6-t008-lstm.md)、[冻结绑定](../../phases/P02/protocol-v6-t008-lstm.binding.json)、[r0 400 轮计划](../../phases/P02/t008-r0-lstm-v6-cuda.json)
- 决定依据：[D043](../../decisions.md#d043-t006-多粒度-gru-基线与-t008-lstm-参照)、[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)
