"""Read-only checks and lookups for research-maintainer's Markdown templates."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path("research")
TASK = r"P\d+-T\d+"
EMPTY = {"", "-", "—", "...", "未知", "无", "不适用", "待定", "未核验"}
FIELDS = {
    "I": "状态 提出日期 来源 动机 重访条件",
    "D": "状态 日期 议题 依据 影响",
    "P": "更新时间 阶段状态 目标 完成条件",
    "state": "更新时间 当前阶段 当前任务 恢复位置 下一动作",
}
STATES = {
    "I": "open deferred promoted closed",
    "D": "proposed accepted rejected superseded",
    "P": "planned active completed cancelled",
    "T": "todo in_progress blocked paused done cancelled",
}


def blank(value):
    return value in EMPTY or re.fullmatch(r"<[^>]+>", value)


def fields(text):
    return re.findall(r"^([^：:\n|]{1,16})[：:][ \t]*(.*)$", text, re.M)


def entries(text):
    headings = list(re.finditer(r"^##[ \t]+([^：:\s]+)[：: \t]*(.*)$", text, re.M))
    for i, heading in enumerate(headings):
        end = headings[i+1].start() if i+1 < len(headings) else len(text)
        yield heading[1], heading[2] or "", text[heading.start():end].strip()


def lookup(args):
    path = ROOT / (args.command + ".md")
    if not path.exists():
        print(f"未找到 {path}")
        return
    for key, title, body in entries(path.read_text(encoding="utf8")):
        data = dict(fields(body))
        status = re.split(r"[，,\s]", data.get("状态", "?").strip())[0]
        if args.command == "ideas":
            if status in ("closed", "promoted"):
                continue
            if args.task:
                targets = re.findall(TASK + r"|P\d+", body)
                if not {args.task, args.task.split("-")[0]}.intersection(targets):
                    continue
            if args.topic and args.topic.casefold() not in body.casefold():
                continue
            print(key, status, title, data.get("重访条件", "缺重访条件"))
        elif args.status is None or status == args.status or status == "?":
            print(key, status, title)


def cells(line):
    return [s.strip() for s in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def validate(files, exists=Path.exists):
    problems, ids, deps, refs = [], {}, {}, []

    for path, raw in files.items():
        text = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
        key = path.stem

        def error(message):
            problems.append((path, key, message))

        def register(name):
            if name in ids:
                error(f"重复 ID {name}")
            ids[name] = path

        def require(names):
            for name in names.split():
                if blank(data.get(name, "")) and not (
                        name in ("当前阶段", "当前任务", "下一动作") and data.get(name) == "无"):
                    error(f"缺少 {name}")

        def check_fields(kind, body):
            pairs = fields(body)
            data.update((k, v.strip()) for k, v in pairs)
            for k, n in Counter(k for k, _ in pairs).items():
                if n > 1:
                    error(f"重复字段 {k}")
            require(FIELDS[kind])
            if kind != "state":
                status = data.get("阶段状态" if kind == "P" else "状态", "")
                if status not in STATES[kind].split():
                    error(f"非法状态 {status}")

        def links(body):
            for link in re.findall(r"\]\(([^)\n]+)\)", body):
                url = urlsplit(link)
                if not url.scheme and not url.netloc and url.path:
                    if not exists(path.parent / unquote(url.path)):
                        error(f"失效链接 {link}")

        def reference(value, pattern):
            matches = re.findall(pattern, value)
            if not matches:
                error(f"无有效引用 {value}")
            for target in set(matches):
                refs.append((path, key, target))

        data = {}
        if key in ("ideas", "decisions"):
            kind = key[0].upper()
            records = list(entries(text))
            if not records:
                error("未识别记录")
            for key, title, body in records:
                data = {}
                register(key)
                if not re.fullmatch(kind + r"\d+", key) or blank(title):
                    error("检查 ID 和标题")
                check_fields(kind, body)
                links(body)
                status = data.get("状态")
                if kind == "D" and status in ("accepted", "rejected", "superseded"):
                    require("决定 决定依据 决定日期")
                    if status == "superseded":
                        reference(data.get("替代决定", ""), r"D\d+")
                if status == "promoted":
                    reference(data.get("承接", ""), TASK + r"|D\d+")
                if status == "closed":
                    require("原因")
                if kind == "I" and data.get("关联"):
                    reference(data["关联"], TASK + r"|P\d+")
            continue

        links(text)
        if key == "state":
            check_fields(key, text)
            for name, pattern in (("当前阶段", r"P\d+"), ("当前任务", TASK)):
                value = data.get(name, "无")
                if value != "无":
                    reference(value, pattern)
            continue

        key = path.parent.name
        register(key)
        if not re.fullmatch(r"P\d+", key) or not re.match(r"# " + re.escape(key) + r"[：:][ \t]*\S", text):
            error("阶段 ID 与标题不符")
        check_fields("P", text.split("\n## ")[0])
        if not re.search(r"^## 计划修订[ \t]*\n\s*\S", text, re.M):
            error("缺少计划修订")
        rows = [cells(line) for line in text.split("## 计划修订")[0].splitlines()
                if line.lstrip().startswith("|")]
        if not rows:
            error("缺少任务表")
            continue
        header = [c.replace("证据（链接）", "证据") for c in rows[0]]
        for name in "ID 任务 状态 依赖 验收 证据".split():
            if header.count(name) != 1:
                error(f"缺少或重复列 {name}")
        if (len(rows) < 3 or len(rows[1]) != len(header)
                or not all(re.fullmatch(":?-{3,}:?", c) for c in rows[1])):
            error("检查任务表分隔行及任务行")
        for row in rows[2:]:
            data = dict(zip(header, row))
            key = data.get("ID", "?")
            if len(row) != len(header):
                error("任务列数不符")
            if not re.fullmatch(TASK, key) or key.split("-")[0] != path.parent.name:
                error("任务 ID 不符")
                continue
            register(key)
            require("任务 验收")
            if data.get("状态") not in STATES["T"].split():
                error("非法任务状态")
            if data.get("状态") == "done":
                require("证据")
            for status, label in (("blocked", "解除条件"), ("cancelled", "取消原因")):
                if data.get("状态") == status:
                    note = re.search(label + r"[：:]\s*(.+)", data.get("任务", ""))
                    if not note or blank(note[1].strip()):
                        error(f"缺少 {label}")
            dep = data.get("依赖", "")
            deps[key] = re.findall(TASK, dep)
            if dep not in ("无", "—", "-"):
                reference(dep, TASK)

    for path, key, target in refs:
        if target not in ids or target == key:
            problems.append((path, key, f"引用不存在或指向自身 {target}"))

    visited, active = set(), set()

    def visit(node):
        if node in active:
            problems.append((ids[node], node, "循环依赖"))
        elif node not in visited:
            visited.add(node)
            active.add(node)
            for child in deps.get(node, []):
                visit(child)
            active.remove(node)

    for node in deps:
        visit(node)
    return problems, ids


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode()


def baseline():
    git("rev-parse", "--show-toplevel")
    try:
        git("rev-parse", "--verify", "HEAD")
    except subprocess.CalledProcessError:
        return Counter()
    names = git("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", "research").split("\0")
    old = {Path(p): git("show", "HEAD:./" + p) for p in names if supported(Path(p))}

    def existed(path):
        if path.exists():
            return True
        try:
            rel = path.resolve().relative_to(Path.cwd())
            git("cat-file", "-e", "HEAD:./" + str(rel))
            return True
        except (ValueError, subprocess.CalledProcessError):
            return False

    return Counter(validate(old, existed)[0])


def supported(path):
    return re.fullmatch(r"research/(?:(?:ideas|decisions|state)|phases/[^/]+/plan)\.md", str(path))


def check(args):
    paths = [ROOT / name for name in ("state.md", "ideas.md", "decisions.md")]
    paths.extend(sorted(ROOT.glob("phases/*/plan.md")))
    files = {p: p.read_text(encoding="utf8") for p in paths if p.is_file()}
    issues, ids = validate(files)
    target = args.id or args.phase
    if (not files or (target and target not in ids)
            or (args.file and args.file not in files)):
        sys.exit("未找到指定的标准记录，请对照模板检查")
    if args.changed:
        previous = baseline()
        current = Counter(issues)
        count = sum((current & previous).values())
        if count:
            print(f"跳过 {count} 项存量问题")
        issues = list((current - previous).elements())
    elif args.id:
        issues = [item for item in issues if item[1] == target]
    elif args.phase or args.file:
        selected = args.file or ids[target]
        issues = [item for item in issues if item[0] == selected]
    for path, key, message in issues:
        print(f"ERROR {path} {key} {message}")
    print(f"标准记录结构检查，发现 {len(issues)} 项错误")
    return int(bool(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scope = commands.add_parser("check").add_mutually_exclusive_group(required=True)
    scope.add_argument("--changed", action="store_true", help="new problems since HEAD")
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--id")
    scope.add_argument("--phase")
    scope.add_argument("--file", type=Path)
    ideas = commands.add_parser("ideas").add_mutually_exclusive_group(required=True)
    ideas.add_argument("--active", action="store_true")
    ideas.add_argument("--task")
    ideas.add_argument("--topic")
    commands.add_parser("decisions").add_argument("--status", choices=STATES["D"].split())
    args = parser.parse_args()
    try:
        return check(args) if args.command == "check" else lookup(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(f"检查未完成，请核对路径、Git 和记录格式。{exc}")


if __name__ == "__main__":
    sys.exit(main())
