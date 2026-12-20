# 记录约定

按职责选 [模板目录](../assets/templates/) 中的同名模板。除入口外，路径相对 research/。

| 权威位置 | 模板 | 内容 |
| --- | --- | --- |
| 项目 RESEARCH.md | research.md | 稳定入口 |
| roadmap.md | roadmap.md | 研究问题与阶段目标 |
| state.md | state.md | 当前交接点 |
| phases/P01/plan.md | phase-plan.md | 阶段与任务状态、依赖、验收、修订 |
| ideas.md | idea.md | 每条想法 |
| decisions.md | decision.md | 每条提案或决定 |
| runs/<id>/summary.md | run-summary.md | 执行事实，来源清单可用 provenance.json |
| analyses/<id>/report.md | analysis.md | 分析与检查 |
| archives/index.md | archive-index.md | 产物保存事实 |

模板正文必填，注释标条件和可选项。替换示例 ID 和尖括号，字段独占一行。未知事实注明限制，不能充当验收证据。ID 稳定且唯一，其他位置链接或引用。来源 JSON 按需取字段，未知用 null。

在项目根运行 `python3 <skill>/scripts/research_records.py check --changed`。Git 下对比 HEAD，含未跟踪记录。非 Git 或混有无关改动时用 `check --id D081`、`--phase P02` 或 `--file research/state.md` 指定范围。整体审查才用 `--all`。

脚本检查标准路径的计划、state、I/D 记录和本地链接。其余模板、旧格式、未覆盖范围或无 Python 时对照模板人工检查。修复本轮错误，说明无法核验项。科学判断和证据充分性由接手者核对。
