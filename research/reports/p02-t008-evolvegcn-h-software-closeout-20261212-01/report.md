# P02-T008 EvolveGCN-H 软件就绪验收与委托回收

类型：software acceptance / delegation recycle。所属任务：P02-T008。
日期：2026-12-12，Asia/Shanghai。执行者：本会话研究侧。
对象：`add-t008-evolvegcn-h-comparison` 归档交付；对照 [D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)、[D054](../../decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口) 及 [EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md)与其[冻结绑定](../../phases/P02/protocol-t008-evolvegcn-h.binding.json)，核对独立验证与内容指纹并回收委托。

## 验收结论

**接受 `add-t008-evolvegcn-h-comparison` 作为 P02-T008 EvolveGCN-H 软件就绪证据并关闭 OpenSpec 委托。** 本次交付在独立模块 `benchmark/evolvegcn_h_comparison/` 实现了符合 `P2-t008-evolvegcn-h-L6-H3-v1` 的阶段化正式入口（`preflight`/`fit`/`resume`/`select`/`stage`/`diagnose`/`report`/`recompute`/`compare`/`summarize-shuffled`/`budget-debit`），安全复用 `benchmark/graph_method/models/evolvegcnh.py`（315 个可训练参数、每次遍历从 `W=None` 重置、`stable=True` TopK）、支持 `r0`/`region`/`r1` 三粒度 `count` 数据与发布图及固定覆盖掩码校验、训练期 27 月统一 RMS 缩放、全模型梯度裁剪（`max_norm=1.0`）、`{1e-3, 3e-3, 1e-2}` 有限选模、`500..1200` 轮档与同条件 continuation、`real`/`no_edge`/`shuffled`（`dds-v2` 保度打乱 seeds `0, 1, 2`）三种图模式、验证期 `5%` 按需触发对照门控（`control_trigger`）、确定性 CUDA 运行以及独立账本（`p02-t008-evolvegcn-h-v1-20261211-01` -> `research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json`）与 `T006`/`T008-LSTM` 账本三方隔离，同时保持既有 `benchmark/graph_method/main.py`、`v1..v6` 时序入口及历史证据不变。

## 结束判据与内容指纹核对

按 [DELEGATION](../../../DELEGATION.md) 结束判据逐条只读核对：

1. **活跃变更目录已移除**：`openspec/changes/add-t008-evolvegcn-h-comparison` 已不存在（已归档）。
2. **归档独立验证 PASS 与 Basis 一致**：
   - 归档报告 [verification.md](../../../openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/verification.md) 存在，`Verdict: PASS`（Verified at `2026-12-12T19:46:00+08:00`；基线 `HEAD` 提交 `a0a84c3`）。
   - 归档 `verification-state.json` 自身 SHA-256 为 `f5b1220da1fd7253bfd1682fd3707408ee867477fd57243fbd0ffca57254bd10`，与 `verification.md` 记录一致。
   - 全量比对 `verification-state.json` 所记录的 **1,001** 个文件：
     - 归档前 5 个变更目录文件映射到归档目录 `openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/` 后 **5/5 一致（0 mismatch）**。
     - 其余 **996/996** 记录文件（含全部 `benchmark/evolvegcn_h_comparison/`、`README.md`、协议/绑定/三份初始计划以及受保护目录）**0 modified/missing**。
     - 新建主规格 [t008-evolvegcn-h-comparison/spec.md](../../../openspec/specs/t008-evolvegcn-h-comparison/spec.md)（SHA-256 `f80ed582f10a6629259b9486765ac891667961b7eb33eafcddc11ff450edc985`）包含与归档 delta spec 完全对应的全部 8 项 Requirements。

## 独立验证摘要与非阻塞说明

引用归档 [verification.md](../../../openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/verification.md) 的独立核验结果（研究侧不重跑整套验证）：

- `openspec validate --strict` PASS；`compileall` 与 `python -m benchmark.evolvegcn_h_comparison --help` PASS。
- 新增 17 项单元与 RTX 4060 确定性 CUDA 冒烟测试全部 PASS（`12/12` 计划/数据/图模式/315 参数与引擎 + `5/5` 端到端阶段流、`500->800` 续训、脱机纯 NumPy `recompute`/`compare`、三方账本隔离及 RTX 4060 三图模式与 `250->500` 恢复等价）；CLI 退出码（`0/2/3/4`）与 `stages` 三分支探针全部 PASS。
- 兼容性回归：`multivariate_time_series` 的 T008-LSTM/T006 隔离测试 `3/3` PASS；`benchmark/graph_method/tests` 核心功能回归 `138` 项（`41/41` + `32/32` + `65` 项中 `63 passed, 2 skipped`）全部 PASS。
- 非阻塞说明：
  1. 既有 `benchmark/graph_method/tests/test_main.py` 中的 `DocumentationContractTests` 从 `README.md` `### 4.4` 截取至下一个 `## ` 标题（含基线既有 `### 4.5..4.8`），且 `test_evolvegcnh.py:80` 在默认开启 TF32 的新 GPU 上触发精度容差报错；因边界保持 `benchmark/graph_method/` 零修改而未强行改写基线测试，不影响本变更任一强制需求。
  2. 真实发布尺度 `r1`（32,690 节点）19 步全序列 BPTT 在 8 GB 显存上的实际耗时仍待研究侧后续正式 `preflight` 与第 10 轮成本门实测确认。

## 研究边界与保存说明

- 本次软件就绪验收**不代表** EvolveGCN-H 正式实验已经开始或 `P02-T008` 已验收完成；`research/reports/p02-t008-evolvegcn-h-execution-20261211-01` 目录当前尚不存在（`False`），真实账本尚未创建，正式测试窗口未访问。
- 既有 `benchmark/graph_method/main.py`、`v1..v6` 时序入口及 `T006`/`T008-LSTM` 账本与证据均未修改；`P02-T008` 保持 `in_progress`。
- 本报告及相关委托编排、实现、归档与回收记录随本次授权本地提交保存，提交身份由 Git 历史追溯；未推送远端、未封存，异地备份未核验。

## 证据与关联链接

- OpenSpec 归档：[2026-12-12-add-t008-evolvegcn-h-comparison](../../../openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/)
- 独立验证：[verification.md](../../../openspec/changes/archive/2026-12-12-add-t008-evolvegcn-h-comparison/verification.md)
- 主规格：[t008-evolvegcn-h-comparison/spec.md](../../../openspec/specs/t008-evolvegcn-h-comparison/spec.md)
- 协议与计划：[EvolveGCN-H 协议](../../phases/P02/protocol-t008-evolvegcn-h.md)、[冻结绑定](../../phases/P02/protocol-t008-evolvegcn-h.binding.json)、[r0](../../phases/P02/t008-r0-evolvegcn-h-v1-cuda.json)、[region](../../phases/P02/t008-region-evolvegcn-h-v1-cuda.json)、[r1](../../phases/P02/t008-r1-evolvegcn-h-v1-cuda.json)
- 决定依据：[D044](../../decisions.md#d044-p02-后续实验粒度)、[D053](../../decisions.md#d053-p02-t008-架构比较协议与首批-lstm-软件委托)、[D054](../../decisions.md#d054-p02-t008-lstm-参照在-r0-手动收口)
