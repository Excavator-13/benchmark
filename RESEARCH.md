# 科研记录入口

接手研究先读[当前状态](research/state.md)，再读其指向的阶段任务与证据。

- [总计划与研究假设](research/roadmap.md)
- [第一阶段任务与验收](research/phases/P01/plan.md)
- [实验协议](research/phases/P01/protocol.md)
- [T005 原服务器受控复跑指导](research/phases/P01/t005-evolvegcnh-guide.md)
- [T007 训练期内部两折无图回测指导](research/phases/P01/t007-backtest-guide.md)
- [第二阶段计划](research/phases/P02/plan.md)
- [P02 阶段汇总与节点诊断](research/analyses/p02-t011-stage-summary-20261219-01/report.md)
- [第三阶段计划](research/phases/P03/plan.md)
- [P02 后续训练协议](research/phases/P02/protocol.md)
- [P02-T007 发布图固定融合强度协议](research/phases/P02/t007-published-graph-protocol.md)
- [P02-T009 职业子类共享技能图协议](research/phases/P02/t009-graph-protocol.md)
- [P02-T010 共享技能图协议](research/phases/P02/t010-shared-graph-protocol.md)
- [P02-T012 EvolveGCN-H 发布图消融协议](research/phases/P02/t012-evolvegcnh-protocol.md)
- [P02-T013 r0 神经模型两折时间回测协议](research/phases/P02/t013-backtest-protocol.md)
- [P02-T005 训练条件与成本方案](research/reports/p02-t005-20261107-01/report.md)
- [P01 阶段汇总](research/analyses/p01-t008-stage-summary-20261018-01/report.md)
- [委托指针](DELEGATION.md)
- [研究想法及重访条件](research/ideas.md)
- [研究决定及待决提案](research/decisions.md)
- [实验与归档索引](research/archives/index.md)
- [首次记录标准化](research/archives/migrations/20261006-standardize-research.md)
- [历史材料整理与路径映射](research/archives/migrations/20261008-legacy-cleanup.md)
- [新版记录约定的增量采用](research/archives/migrations/20261220-incremental-adoption.md)
- [上游参考与本地文献说明](references/README.md)

总计划描述研究方向；阶段计划是任务和验收状态的权威来源；state 提供当前交接点；ideas 维护可重访的想法及条件；decisions 维护提案与决定；run 和分析保存执行事实与证据；归档索引维护产物保存及备份状态。当前阶段采用新版模板，已结束阶段和历史证据可沿用原有布局，范围见增量采用记录。

按仓库内的 [research-maintainer skill](.agents/skills/research-maintainer/SKILL.md)维护，其他 agent 无需依赖本机全局安装；本项目以仓库版本为准。运行代码 commit 是历史身份，无需随 HEAD 更新。旧包和包内快照保持封存时内容；后续提交和备份在外部索引记录。
