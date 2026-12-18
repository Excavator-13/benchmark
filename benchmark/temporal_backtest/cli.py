"""``python -m benchmark.temporal_backtest`` 统一分阶段命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from . import protocol


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.temporal_backtest",
        description=(
            "P02-T013 r0 two-fold temporal backtest workflow "
            f"({protocol.SCIENTIFIC_VERSION})"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _with_config(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True, help="Path to T013 configuration JSON")
        return p

    pre = _with_config(
        "preflight",
        "Validate config, isolation, protocol digest, resources, fold fit data, and compute probe",
    )
    pre.add_argument(
        "--takeover-stale",
        action="store_true",
        help="Take over a stale worker lock left by a dead process",
    )

    _with_config(
        "cost-sample",
        "Run first screening candidate of all 6 blocks to sample_epochs and gate budget (+30%% reserve)",
    )

    fit = _with_config("fit", "Fit one trajectory (or --all-screening / --all-pending)")
    fit.add_argument("--trajectory", default=None, help="T013 trajectory_id (e.g. A-GRU-s0-lr1e-3-screen)")
    fit.add_argument("--block", default=None, help="Filter batch fit to block (e.g. A:GRU)")
    fit.add_argument("--all-screening", action="store_true", help="Fit all 14 screening trajectories")
    fit.add_argument("--all-pending", action="store_true", help="Fit all pending trajectories allowed by current stage")
    fit.add_argument("--attempt", type=int, default=None, help="Explicit attempt number")
    fit.add_argument(
        "--resume-from",
        default=None,
        help="External checkpoint/directory path (main-split artifacts are rejected)",
    )

    res = _with_config("resume", "Resume an interrupted trajectory from its last complete epoch")
    res.add_argument("--trajectory", required=True, help="T013 trajectory_id")
    res.add_argument("--attempt", type=int, default=None, help="Explicit attempt number")
    res.add_argument(
        "--resume-from",
        default=None,
        help="Optional explicit checkpoint/directory path to resume from",
    )

    sel = _with_config("select", "Select per-(fold, model) learning rate using seed 0 validation MSE")
    sel.add_argument("--block", default=None, help="Optional block filter (e.g. A:GRU)")

    _with_config(
        "lock",
        "Verify all 6 selections, 44 finite fits, and 18 validation a/b repeats; write immutable lock.json",
    )

    _with_config(
        "report",
        "Verify lock.json, evaluate all paired seeds on validation/eval, align P01-T007 baselines, write report",
    )

    rec = sub.add_parser(
        "recompute",
        help="Pure NumPy offline recomputation of delivered T013 artifacts (no source parquet, no torch)",
    )
    rec.add_argument("--delivery-dir", required=True, help="T013 delivery directory")
    rec.add_argument(
        "--tolerance",
        type=float,
        default=protocol.RECOMPUTE_TOLERANCE,
        help="Max allowed absolute numeric difference (default 1e-12)",
    )
    rec.add_argument("--output", dest="output_path", default=None, help="Optional exclusive JSON output path")
    return parser


def dispatch(argv: Sequence[str]) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(list(argv))
    command = str(args.command)

    if command == "recompute":
        from . import checks

        result = checks.recompute_delivery(
            Path(args.delivery_dir),
            tolerance=float(args.tolerance),
            output_path=Path(args.output_path) if args.output_path else None,
        )
        result.setdefault("exit_code", 0 if result.get("passed") else 1)
        return result

    config_path = Path(args.config)
    protocol.reject_main_split_artifact(config_path, label="config")
    config = protocol.BacktestConfig.load(config_path)

    from . import runner

    if command == "preflight":
        return runner.run_preflight(
            config,
            argv=argv,
            takeover_stale=bool(args.takeover_stale),
        )
    if command == "cost-sample":
        return runner.run_cost_sample(config, argv=argv)
    if command == "fit":
        return runner.run_fit(
            config,
            trajectory_id=args.trajectory,
            block=args.block,
            all_screening=bool(args.all_screening),
            all_pending=bool(args.all_pending),
            attempt=args.attempt,
            resume_from=Path(args.resume_from) if args.resume_from else None,
            argv=argv,
        )
    if command == "resume":
        return runner.run_resume(
            config,
            trajectory_id=str(args.trajectory),
            attempt=args.attempt,
            resume_from=Path(args.resume_from) if args.resume_from else None,
            argv=argv,
        )
    if command == "select":
        return runner.run_select(config, block=args.block, argv=argv)
    if command == "lock":
        return runner.run_lock(config, argv=argv)
    if command == "report":
        from . import report

        return report.run_report(config, argv=argv)
    raise protocol.T013Error(f"unsupported command {command!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        payload = dispatch(raw)
        code = int(payload.pop("exit_code", 0))
        print(json.dumps(protocol.safe_json(payload), indent=2, sort_keys=True, ensure_ascii=False))
        return code
    except protocol.T013Paused as exc:
        payload = exc.payload()
        print(json.dumps(protocol.safe_json(payload), indent=2, sort_keys=True, ensure_ascii=False))
        return 4
    except protocol.T013Error as exc:
        payload = {"error": True, "type": type(exc).__name__, "message": str(exc)}
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), file=sys.stderr)
        return 2
