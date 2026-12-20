import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]
TOOL = SKILL / "scripts/research_records.py"


def template(name):
    text = (SKILL / "assets/templates" / (name + ".md")).read_text(encoding="utf8")
    return re.sub(r"<([^!>\n]+)>", r"\1", text)


class Records(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "research/phases/P01/plan.md"
        self.plan.parent.mkdir(parents=True)
        self.plan.write_text(template("phase-plan"))
        self.decisions = self.root / "research/decisions.md"

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, str(TOOL), *args], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def test_handoff(self):
        state = self.root / "research/state.md"
        for step in range(3):
            state.write_text(template("state").replace("阶段 ID 或无", "P01")
                             .replace("任务 ID 或无", "P01-T001")
                             .replace("最后成功步骤", f"步骤 {step}"))
            self.cli("check", "--all")
        state.write_text(state.read_text().replace("T001", "T002"))
        self.assertIn("P01-T002", self.cli("check", "--all", code=1))

    def test_missing_plan_structure(self):
        self.plan.write_text(template("phase-plan").split("## 计划修订")[0]
                             .replace("完成条件", "备注").replace("依赖", "")
                             .replace("证据（链接）", ""))
        output = self.cli("check", "--phase", "P01", code=1)
        for field in ("完成条件", "依赖", "证据", "计划修订"):
            self.assertIn(field, output)

    def test_returned_result(self):
        self.plan.write_text(template("phase-plan").replace("todo", "done"))
        self.assertIn("证据", self.cli("check", "--all", code=1))
        self.plan.write_text(self.plan.read_text().replace("判据 | —", "判据 | [报告](report.md)"))
        self.assertIn("失效链接", self.cli("check", "--all", code=1))
        self.plan.with_name("report.md").write_text("外部结果，范围待研究侧核对")
        self.cli("check", "--all")

    def test_dependency_cycle(self):
        plan = template("phase-plan").replace("todo | —", "todo | P01-T002")
        self.plan.write_text(plan.replace("<!-- 依赖", "| P01-T002 | 复核 | todo | P01-T001 | 报告 | — |\n<!-- 依赖"))
        self.assertIn("循环依赖", self.cli("check", "--all", code=1))

    def test_blocked(self):
        self.plan.write_text(template("phase-plan").replace("todo", "blocked"))
        self.assertIn("解除条件", self.cli("check", "--id", "P01-T001", code=1))

    def test_reference(self):
        ideas = self.root / "research/ideas.md"
        ideas.write_text(template("idea").replace("open", "promoted") + "\n承接：D082\n")
        self.assertIn("D082", self.cli("check", "--id", "I001", code=1))

    def test_rediscover(self):
        self.decisions.write_text(template("decision").replace("proposed", "accepted")
                                  + "\n决定：采用\n决定依据：协议\n决定日期：2026-01-01\n")
        ideas = self.root / "research/ideas.md"
        ideas.write_text("\n".join(template("idea").replace("I001", f"I00{i}")
                         .replace("记录 ID、链接或讨论", "D001")
                         .replace("具体事件或证据", f"条件{i}") + suffix
                         for i, suffix in enumerate(("\n关联：P01-T001", "", "", ""), 1)))
        self.cli("check", "--all")
        self.assertEqual(self.cli("decisions", "--status", "proposed"), "")
        self.assertEqual(self.cli("ideas", "--active").count("条件"), 4)
        self.assertEqual(self.cli("ideas", "--task", "P01-T001").count("条件"), 1)
        ideas.write_text(ideas.read_text().replace("open", "promoted", 1))
        self.cli("check", "--all", code=1)

    def test_incremental(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True)

        git("init")
        report = self.plan.with_name("report.md")
        report.write_text("已核对")
        self.plan.write_text(template("phase-plan").replace("判据 | —", "判据 | [报告](report.md)"))
        self.decisions.write_text("".join(f"## D{i:03}: 旧选择\n状态：accepted\n" for i in range(1, 81)))
        git("add", "research")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org",
            "-c", "commit.gpgsign=false", "commit", "-m", "fixture")
        with self.decisions.open("a") as f:
            f.write(template("decision").replace("D001", "D081"))
        self.cli("check", "--changed")
        report.unlink()
        self.assertIn("失效链接", self.cli("check", "--changed", code=1))
        self.decisions.write_text(self.decisions.read_text().replace("议题：", "记录："))
        output = self.cli("check", "--changed", code=1)
        self.assertIn("D081", output)
        self.assertNotIn("D012", output)
