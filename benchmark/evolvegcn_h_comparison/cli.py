"""``benchmark.evolvegcn_h_comparison`` 命令行入口与退出码契约。

仅在顶层导入轻量纯 Python / NumPy 模块；重依赖（PyTorch / PyG / pandas / 图训练）
按子命令延迟导入，确保 ``recompute``、``compare`` 与 ``summarize-shuffled`` 可在
无 PyTorch/PyG/pandas 且无源 Parquet 环境下独立脱机执行。

退出码契约：
- ``0``: 操作成功完成且所要求检查均通过；
- ``2``: 协议/配置/计划/输入参数/命名空间/资源门违规；
- ``3``: 门控/准入/可复现比对或脱机复算未通过（或报告未达标被拒绝）；
- ``4``: 墙钟/累计预算耗尽或轨迹因限制干净暂停（``paused``）；
- ``1``: 其余未预期内部错误。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

from . import artifacts, checks, plan as ev_plan, protocol, resources


def _parse_seed_dirs(items: Sequence[str]) -> Dict[int, Path]:
    mapping: Dict[int, Path] = {}
    for raw in items:
        if "=" in raw:
            seed_str, path_str = raw.split("=", 1)
            mapping[int(seed_str)] = Path(path_str)
        else:
            mapping[len(mapping)] = Path(raw)
    return mapping


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.evolvegcn_h_comparison",
        description="T008 EvolveGCN-H staged comparison entry (P2-t008-evolvegcn-h-L6-H3-v1)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_plan_args(p: argparse.ArgumentParser, *, required_plan: bool = True) -> None:
        p.add_argument("--plan", required=required_plan, help="Path to plan JSON")
        p.add_argument("--tier", required=required_plan, help="Tier id in plan (e.g. 500, 800, 1200)")
        p.add_argument("--purpose", default="development", choices=list(protocol.PURPOSES))
        p.add_argument("--ledger", dest="ledger_path", help="Batch ledger path")
        p.add_argument("--batch-id", help="Batch ledger id")
        p.add_argument("--demand-path", help="Optional custom demand parquet path")
        p.add_argument("--graph-path", help="Optional custom graph parquet path")
        p.add_argument("--skip-published-check", action="store_true", help="Skip published dataset grid assertions")

    # preflight
    p_pre = sub.add_parser("preflight", help="Verify protocol, data, graph, environment and initialize ledger")
    add_common_plan_args(p_pre, required_plan=True)
    p_pre.add_argument("--dataset", choices=list(protocol.DATASETS))
    p_pre.add_argument("--mode", choices=list(protocol.MODES))
    p_pre.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_pre.add_argument("--shuffle-seed", type=int, choices=list(protocol.SHUFFLE_SEEDS))
    p_pre.add_argument("--output-dir", help="Optional directory to save preflight summary")

    # fit
    p_fit = sub.add_parser("fit", help="Fit one trajectory from initialization")
    add_common_plan_args(p_fit, required_plan=True)
    p_fit.add_argument("--output-dir", required=True, help="Output run directory")
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--lr", type=float, required=True)
    p_fit.add_argument("--repeat-role", default="a", choices=list(protocol.REPEAT_ROLES))
    p_fit.add_argument("--graph-mode", choices=list(protocol.GRAPH_MODES))
    p_fit.add_argument("--shuffle-seed", type=int, choices=list(protocol.SHUFFLE_SEEDS))
    p_fit.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_fit.add_argument("--epochs", type=int, help="Override epoch count (development only)")
    p_fit.add_argument("--reference-selection", help="Path to reference selection.json for control LR lock")
    p_fit.add_argument("--takeover-stale", action="store_true")
    p_fit.add_argument("--no-cost-gate", action="store_true")

    # resume
    p_res = sub.add_parser("resume", help="Resume or extend a trajectory from parent last checkpoint")
    add_common_plan_args(p_res, required_plan=True)
    p_res.add_argument("--parent-dir", required=True)
    p_res.add_argument("--output-dir", required=True)
    p_res.add_argument("--takeover-stale", action="store_true")

    # select
    p_sel = sub.add_parser("select", help="Freeze seed-0 learning rate selection and link as 0/a")
    p_sel.add_argument("--candidates", nargs="+", required=True)
    p_sel.add_argument("--output-dir", required=True)
    p_sel.add_argument("--reference-selection")
    p_sel.add_argument("--purpose", default="development", choices=list(protocol.PURPOSES))
    p_sel.add_argument("--ledger", dest="ledger_path")
    p_sel.add_argument("--batch-id")

    # diagnose & stage
    for cmd_name, help_text in (
        ("diagnose", "Evaluate readiness gates and validation control trigger"),
        ("stage", "Evaluate explicit next-stage admission transition"),
    ):
        p_st = sub.add_parser(cmd_name, help=help_text)
        p_st.add_argument("--selection", required=True)
        p_st.add_argument("--a-runs", nargs="+", required=True, help="Entries formatted as seed=path")
        p_st.add_argument("--b-runs", nargs="*", default=[], help="Entries formatted as seed=path")
        p_st.add_argument("--gru-reference", help="Numeric validation MSE or JSON file path for GRU reference")
        p_st.add_argument("--purpose", default="development", choices=list(protocol.PURPOSES))
        p_st.add_argument("--ledger", dest="ledger_path")
        p_st.add_argument("--batch-id")
        if cmd_name == "diagnose":
            p_st.add_argument("--output-dir")

    # report
    p_rep = sub.add_parser("report", help="Generate gated 4-window test report")
    p_rep.add_argument("--selection", required=True)
    p_rep.add_argument("--a-runs", nargs="+", required=True, help="Entries formatted as seed=path")
    p_rep.add_argument("--b-runs", nargs="+", required=True, help="Entries formatted as seed=path")
    p_rep.add_argument("--output-dir", required=True)
    p_rep.add_argument("--purpose", default="development", choices=list(protocol.PURPOSES))
    p_rep.add_argument("--ledger", dest="ledger_path")
    p_rep.add_argument("--batch-id")
    p_rep.add_argument("--demand-path")
    p_rep.add_argument("--graph-path")
    p_rep.add_argument("--skip-published-check", action="store_true")

    # recompute (saved-only pure NumPy)
    p_rec = sub.add_parser("recompute", help="Offline saved-only pure-NumPy recomputation check")
    p_rec.add_argument("--run-dir", required=True)
    p_rec.add_argument("--tolerance", type=float, default=protocol.RECOMPUTE_TOLERANCE)
    p_rec.add_argument("--output", dest="output_path", help="Exclusive output JSON path (must not exist)")

    # compare (saved-only pure NumPy)
    p_cmp = sub.add_parser("compare", help="Compare two same-condition repetitions (a vs b)")
    p_cmp.add_argument("--run-a", required=True)
    p_cmp.add_argument("--run-b", required=True)
    p_cmp.add_argument("--tolerance", type=float, default=protocol.REPETITION_TOLERANCE)
    p_cmp.add_argument("--output", dest="output_path", help="Exclusive output JSON path (must not exist)")

    # summarize-shuffled (saved-only pure NumPy)
    p_shf = sub.add_parser("summarize-shuffled", help="Offline mean/std summary across shuffle seeds 0,1,2")
    p_shf.add_argument("--run-dirs", nargs=3, required=True)
    p_shf.add_argument("--output", dest="output_path", help="Exclusive output JSON path (must not exist)")

    # budget-debit
    p_deb = sub.add_parser("budget-debit", help="Record an explicit debit against the T008 EvolveGCN-H ledger")
    p_deb.add_argument("--debit-id", required=True)
    p_deb.add_argument("--seconds", type=float, required=True)
    p_deb.add_argument("--note", default="manual debit")
    p_deb.add_argument("--purpose", default="development", choices=list(protocol.PURPOSES))
    p_deb.add_argument("--ledger", dest="ledger_path")
    p_deb.add_argument("--batch-id")

    # T012 v2 ablation workflow (protocol-isolated command group)
    from .ablation.cli import add_parser as _add_ablation_parser

    _add_ablation_parser(sub)

    return parser


def _dispatch(args: argparse.Namespace, raw_argv: Sequence[str]) -> Dict[str, Any]:
    cmd = args.command

    # 脱机只读命令直接路由到纯 NumPy checks，绝不触发 torch / pandas 导入
    if cmd == "recompute":
        return checks.recompute_run(
            Path(args.run_dir),
            tolerance=float(args.tolerance),
            output_path=Path(args.output_path) if args.output_path else None,
        )
    if cmd == "compare":
        return checks.compare_runs(
            Path(args.run_a),
            Path(args.run_b),
            tolerance=float(args.tolerance),
            output_path=Path(args.output_path) if args.output_path else None,
        )
    if cmd == "summarize-shuffled":
        return checks.summarize_shuffled_runs(
            [Path(p) for p in args.run_dirs],
            output_path=Path(args.output_path) if args.output_path else None,
        )
    if cmd == "ablation":
        from .ablation import cli as ablation_cli

        return ablation_cli.dispatch(args, raw_argv)

    from . import runner

    if cmd == "preflight":
        return runner.run_preflight(
            {
                "plan": args.plan,
                "tier_id": args.tier,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "dataset": args.dataset,
                "mode": args.mode,
                "device": args.device,
                "shuffle_seed": args.shuffle_seed,
                "demand_path": args.demand_path,
                "graph_path": args.graph_path,
                "require_published_shape": False if args.skip_published_check else None,
                "output_dir": args.output_dir,
                "argv": list(raw_argv),
            }
        )
    if cmd == "fit":
        return runner.run_fit(
            {
                "plan": args.plan,
                "tier_id": args.tier,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "output_dir": args.output_dir,
                "seed": args.seed,
                "lr": args.lr,
                "repeat_role": args.repeat_role,
                "graph_mode": args.graph_mode,
                "shuffle_seed": args.shuffle_seed,
                "device": args.device,
                "epochs": args.epochs,
                "reference_selection": args.reference_selection,
                "demand_path": args.demand_path,
                "graph_path": args.graph_path,
                "require_published_shape": False if args.skip_published_check else None,
                "takeover_stale": args.takeover_stale,
                "enforce_cost_gate": not args.no_cost_gate,
                "argv": list(raw_argv),
            }
        )
    if cmd == "resume":
        return runner.run_resume(
            {
                "plan": args.plan,
                "tier_id": args.tier,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "parent_dir": args.parent_dir,
                "output_dir": args.output_dir,
                "demand_path": args.demand_path,
                "graph_path": args.graph_path,
                "require_published_shape": False if args.skip_published_check else None,
                "takeover_stale": args.takeover_stale,
                "argv": list(raw_argv),
            }
        )
    if cmd == "select":
        return runner.run_select(
            {
                "candidates": args.candidates,
                "output_dir": args.output_dir,
                "reference_selection": args.reference_selection,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "argv": list(raw_argv),
            }
        )
    if cmd == "diagnose":
        return runner.run_diagnose(
            {
                "selection": args.selection,
                "a_runs": _parse_seed_dirs(args.a_runs),
                "b_runs": _parse_seed_dirs(args.b_runs),
                "gru_reference": args.gru_reference,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "output_dir": args.output_dir,
                "argv": list(raw_argv),
            }
        )
    if cmd == "stage":
        return runner.run_stage(
            {
                "selection": args.selection,
                "a_runs": _parse_seed_dirs(args.a_runs),
                "b_runs": _parse_seed_dirs(args.b_runs),
                "gru_reference": args.gru_reference,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
            }
        )
    if cmd == "report":
        return runner.run_report(
            {
                "selection": args.selection,
                "a_runs": _parse_seed_dirs(args.a_runs),
                "b_runs": _parse_seed_dirs(args.b_runs),
                "output_dir": args.output_dir,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
                "demand_path": args.demand_path,
                "graph_path": args.graph_path,
                "require_published_shape": False if args.skip_published_check else None,
                "argv": list(raw_argv),
            }
        )
    if cmd == "budget-debit":
        return runner.run_budget_debit(
            {
                "debit_id": args.debit_id,
                "seconds": args.seconds,
                "note": args.note,
                "purpose": args.purpose,
                "ledger_path": args.ledger_path,
                "batch_id": args.batch_id,
            }
        )
    raise protocol.ProtocolError(f"unsupported command {cmd!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        result = _dispatch(args, raw_argv)
        print(json.dumps(artifacts.safe_json(result), indent=2, ensure_ascii=False))
        if result.get("paused"):
            return 4
        if args.command in {"recompute", "compare"} and not result.get("passed", False):
            return 3
        if args.command == "diagnose" and not result.get("learning_ready", False):
            return 3
        if args.command == "stage" and not (result.get("stage_decision") or {}).get("eligible", False):
            return 3
        if (
            args.command == "ablation"
            and getattr(args, "ablation_command", None) == "recompute"
            and not result.get("passed", False)
        ):
            return 3
        return 0
    except resources.BatchBudgetExceeded as exc:
        print(json.dumps({"error": str(exc), "exit_code": 4}, ensure_ascii=False), file=sys.stderr)
        return 4
    except Exception as exc:
        exc_name = type(exc).__name__
        if isinstance(exc, checks.CheckError) or exc_name == "ReportError":
            code = 3
        elif isinstance(
            exc,
            (
                protocol.ProtocolError,
                ev_plan.PlanError,
                resources.ResourceError,
                artifacts.ArtifactError,
                ValueError,
            ),
        ) or exc_name in {"GraphError", "SelectionError", "RecoveryError"}:
            code = 2
        else:
            code = 1
        print(
            json.dumps(
                {"error": str(exc) if code in {2, 3} else f"{exc_name}: {exc}", "exit_code": code},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return code


if __name__ == "__main__":
    raise SystemExit(main())
