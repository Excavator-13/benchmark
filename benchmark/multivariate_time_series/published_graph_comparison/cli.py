"""Command line for the staged T007 published-graph comparison."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import artifacts
from . import protocol
from . import resources
from . import stages

MODULE = "benchmark.multivariate_time_series.published_graph_comparison"
SUBCOMMANDS = (
    "preflight",
    "cost-sample",
    "fit",
    "resume",
    "validate",
    "report",
    "recompute",
)
EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_PAUSED = 3
EXIT_INCOMPLETE = 4


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="shared batch directory for r0, region and r1",
    )
    parser.add_argument("--dataset", choices=list(protocol.DATASETS), required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--purpose", choices=["formal", "development"], default="development")
    parser.add_argument("--hidden-size", type=int, default=protocol.HIDDEN_SIZE)
    parser.add_argument("--layers", type=int, default=protocol.LAYERS)
    parser.add_argument("--node-chunk", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="development-only reduced budget; formal runs use 400/600",
    )
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--graph", type=Path, default=None)
    parser.add_argument("--coverage", type=Path, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    parser.add_argument("--version", action="store_true", help="print the scientific version")
    subparsers = parser.add_subparsers(dest="handler")

    preflight = subparsers.add_parser("preflight", help="validate data, graph, device and resources")
    _add_common(preflight)

    sample = subparsers.add_parser("cost-sample", help="run the three ten-epoch protocol samples")
    _add_common(sample)

    fit = subparsers.add_parser("fit", help="fit or continue the formal trajectory matrix")
    _add_common(fit)
    fit.add_argument("--max-conditions", type=int, default=None)
    fit.add_argument("--max-epochs", type=int, default=None)

    resume = subparsers.add_parser("resume", help="resume one trajectory from its checkpoint")
    _add_common(resume)
    resume.add_argument("--condition", type=str, required=True)
    resume.add_argument("--max-epochs", type=int, default=None)

    validate = subparsers.add_parser("validate", help="freeze the validation admission")
    _add_common(validate)

    report = subparsers.add_parser("report", help="score the four test windows after admission")
    _add_common(report)
    report.add_argument(
        "--baselines", type=Path, default=None,
        help="P01 SharedRidge .tar.gz archive or .npz with SharedRidge, labels and identity",
    )
    report.add_argument(
        "--ridge-weights", type=Path, default=None,
        help="frozen T006 Ridge validation JSON with model weights and validation scores",
    )

    recompute = subparsers.add_parser("recompute", help="recompute the saved report from evidence")
    _add_common(recompute)
    return parser


def _context(args: argparse.Namespace) -> stages.RunContext:
    grain_dir = args.run_dir if args.dataset == "r0" else args.run_dir / args.dataset
    saved_run = grain_dir / "run.json"
    run_id = args.run_id
    if run_id is None and saved_run.is_file():
        run_id = artifacts.read_json(saved_run)["run_id"]
    return stages.RunContext(
        run_dir=grain_dir,
        batch_dir=args.run_dir,
        dataset=args.dataset,
        device=args.device,
        purpose=args.purpose,
        hidden_size=args.hidden_size,
        layers=args.layers,
        node_chunk=args.node_chunk,
        threads=args.threads,
        epoch_override=args.epochs,
        demand_path=args.data,
        graph_path=args.graph,
        coverage_path=args.coverage,
        run_id=run_id or f"t007-{args.dataset}-{uuid.uuid4().hex[:10]}",
    )


def _handle(args: argparse.Namespace) -> int:
    context = _context(args)
    handler = args.handler
    if handler == "preflight":
        payload = stages.run_preflight(context)
    elif handler == "cost-sample":
        payload = stages.run_cost_sample(context)
    elif handler == "fit":
        payload = stages.run_fit(
            context,
            max_conditions=args.max_conditions,
            max_epochs=args.max_epochs,
        )
    elif handler == "resume":
        payload = stages.run_resume(
            context, slug=args.condition, max_epochs=args.max_epochs
        )
    elif handler == "validate":
        payload = stages.run_validate(context)
    elif handler == "report":
        payload = stages.run_report(
            context,
            baselines_path=args.baselines,
            ridge_weights_path=args.ridge_weights,
        )
    elif handler == "recompute":
        payload = stages.run_recompute(context)
    else:  # pragma: no cover - argparse already restricts this
        raise protocol.ProtocolError(f"unknown handler {handler!r}")
    _emit({"status": payload.get("status", "ok"), "stage": handler, "result": payload})
    if handler == "validate" and payload.get("status") != "pass":
        return EXIT_INCOMPLETE
    if handler in {"report", "recompute"} and payload.get("status") != "pass":
        return EXIT_INCOMPLETE
    if payload.get("status") == "paused":
        return EXIT_PAUSED
    if handler in {"preflight", "cost-sample"} and payload.get("status") != "pass":
        return EXIT_INCOMPLETE
    return EXIT_OK


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not arguments:
        parser.print_help()
        return EXIT_OK
    if arguments[0] in {"--version"}:
        print(protocol.SCIENTIFIC_VERSION)
        return EXIT_OK
    if arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return EXIT_OK
    if arguments[0] not in SUBCOMMANDS:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    args = parser.parse_args(arguments)
    resources.configure_threads()
    try:
        return _handle(args)
    except protocol.ProtocolError as exc:
        _emit({"status": "fail", "kind": "protocol", "error": str(exc)})
        return EXIT_USAGE
    except resources.StageTimeout as exc:
        _emit({"status": "paused", "kind": "stage_timeout", "error": str(exc)})
        return EXIT_PAUSED
    except resources.ResourceStop as exc:
        _emit(
            {
                "status": "paused",
                "kind": "resource_stop",
                "error": str(exc),
                "detail": exc.detail,
            }
        )
        return EXIT_PAUSED
    except Exception as exc:  # pragma: no cover - unexpected failure
        _emit({"status": "fail", "kind": type(exc).__name__, "error": str(exc)})
        return EXIT_FAIL
