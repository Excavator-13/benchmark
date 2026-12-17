"""``ablation`` command group for ``python -m benchmark.evolvegcn_h_comparison``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from . import protocol as ab_protocol


def add_parser(subparsers: Any) -> Any:
    parser = subparsers.add_parser(
        "ablation",
        help="T012 EvolveGCN-H published-graph ablation (P2-EvolveGCNH-ablation-L6-H3-v2)",
        description="Protocol-isolated T012 v2 ablation workflow (preflight, cost-sample, fit, resume, select, report, recompute).",
    )
    sub = parser.add_subparsers(dest="ablation_command", required=True)

    def with_config(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True, help="Path to T012 ablation configuration JSON")
        return p

    with_config("preflight", "Static/full preflight, graph audit, compute probe, resource checks")
    with_config("cost-sample", "Run the three sampled a trajectories to epoch 10 and project cost")
    fit = with_config("fit", "Fit one T012 trajectory from default initialization (or continue)")
    fit.add_argument("--trajectory", required=True, help="T012 trajectory id (e.g. a-s0-A)")
    fit.add_argument("--attempt", type=int, default=None, help="Explicit attempt number (default: resume/new)")
    resume = with_config("resume", "Resume a T012 trajectory from its last complete epoch")
    resume.add_argument("--trajectory", required=True)
    resume.add_argument("--attempt", type=int, default=None)
    with_config("select", "Freeze validation selection and validation gates before test access")
    with_config("report", "Evaluate frozen checkpoints on the four-window test grid")
    recompute = sub.add_parser(
        "recompute", help="Saved-evidence offline recomputation (no source parquet, no torch)"
    )
    recompute.add_argument("--delivery-dir", required=True, help="T012 delivery directory")
    recompute.add_argument(
        "--tolerance", type=float, default=ab_protocol.RECOMPUTE_TOLERANCE
    )
    recompute.add_argument("--output", dest="output_path", default=None)
    return parser


def _load_config(path: str) -> ab_protocol.AblationConfig:
    return ab_protocol.AblationConfig.load(Path(path))


def dispatch(args: argparse.Namespace, raw_argv: Sequence[str]) -> Dict[str, Any]:
    command = str(args.ablation_command)
    try:
        if command == "recompute":
            from . import checks as ab_checks

            result = ab_checks.recompute_delivery(
                Path(args.delivery_dir),
                tolerance=float(args.tolerance),
                output_path=Path(args.output_path) if args.output_path else None,
            )
            return result
        config = _load_config(args.config)
        if command == "report":
            from . import report as ab_report

            return ab_report.build_report(config, argv=raw_argv)
        from . import runner as ab_runner

        if command == "preflight":
            return ab_runner.run_preflight(config, argv=raw_argv)
        if command == "cost-sample":
            return ab_runner.run_cost_sample(config, argv=raw_argv)
        if command == "fit":
            return ab_runner.run_fit(
                config, args.trajectory, attempt=args.attempt, argv=raw_argv
            )
        if command == "resume":
            return ab_runner.run_resume(
                config, args.trajectory, attempt=args.attempt, argv=raw_argv
            )
        if command == "select":
            return ab_runner.run_select(config, argv=raw_argv)
        raise ab_protocol.T012Error(f"unsupported ablation command {command!r}")
    except ab_protocol.T012Paused as exc:
        payload = exc.payload()
        payload["exit_code"] = 4
        return payload
