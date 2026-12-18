"""Public command surface for the T010 shared-graph comparison (chapters 1-3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import artifacts
from . import graph
from . import historical
from . import preflight
from . import protocol

MODULE = "benchmark.multivariate_time_series.shared_graph_comparison"
SUBCOMMANDS = (
    "plan",
    "init-run",
    "preflight",
    "historical-check",
    "graph-prepare",
    "prepare", "sample", "fit", "resume", "validate", "report", "recompute", "migration-manifest", "verify-migration", "fixture",
)
EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_PAUSED = 3


def _condition_dict(condition: protocol.Condition) -> Dict[str, Any]:
    return {
        "slug": condition.slug(),
        "condition_id": condition.condition_id(),
        "predict_key": condition.predict_key(),
        "npz_key": condition.npz_key(),
        "method": condition.method,
        "alpha": condition.alpha,
        "model_seed": condition.model_seed,
        "graph_seed": condition.graph_seed,
        "repeat": condition.repeat,
        "epochs": condition.epochs,
        "updates": condition.updates,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    parser.add_argument("--version", action="store_true", help="print the scientific version")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="repository root for deterministic destination checks (default: this checkout)",
    )
    subparsers = parser.add_subparsers(dest="handler")

    plan = subparsers.add_parser(
        "plan", help="print the exact T010 matrix, samples and protocol binding"
    )

    init_run = subparsers.add_parser(
        "init-run", help="create an isolated T010 fixture/formal run directory"
    )
    init_run.add_argument("--purpose", choices=list(artifacts.PURPOSES), default="fixture")
    init_run.add_argument("--run-id", required=True)
    init_run.add_argument("--run-dir", type=Path, default=None)

    preflight_parser = subparsers.add_parser(
        "preflight", help="verify data, T007 history and T009 frozen graph inputs"
    )
    preflight_parser.add_argument("--purpose", choices=list(artifacts.PURPOSES), default="fixture")
    preflight_parser.add_argument("--run-id", required=True)
    preflight_parser.add_argument("--run-dir", type=Path, default=None)
    preflight_parser.add_argument("--data", type=Path, default=None)
    preflight_parser.add_argument("--t009-dir", type=Path, default=None)
    preflight_parser.add_argument("--t007-run", type=Path, default=None)
    preflight_parser.add_argument(
        "--skip-checkpoint-histories",
        action="store_true",
        help="validate metadata/validation predictions without loading 54 checkpoint histories",
    )
    preflight_parser.add_argument(
        "--skip-graph-cache",
        action="store_true",
        help="do not build the three controls/indexes (preflight remains input-only)",
    )

    historical_check = subparsers.add_parser(
        "historical-check", help="verify the complete T007 r0 historical controls without testing"
    )
    historical_check.add_argument("--run-dir", type=Path, default=None)
    historical_check.add_argument("--no-checkpoints", action="store_true")
    historical_check.add_argument("--full", action="store_true")
    historical_check.add_argument("--output", type=Path, default=None)

    graph_prepare = subparsers.add_parser(
        "graph-prepare", help="verify T009 cosine and prepare reusable controls/index caches"
    )
    graph_prepare.add_argument("--t009-dir", type=Path, default=None)
    graph_prepare.add_argument("--cache-dir", type=Path, required=True)
    graph_prepare.add_argument("--fixture", action="store_true")
    graph_prepare.add_argument("--manifest-sha256", type=str, default=None)
    for command in ('prepare', 'sample', 'fit', 'resume', 'validate', 'report', 'recompute', 'migration-manifest', 'verify-migration'):
        stage = subparsers.add_parser(command)
        stage.add_argument('--run-dir', type=Path, required=True)
        if command in ('prepare', 'sample', 'fit', 'resume', 'report'):
            stage.add_argument('--data', type=Path, required=True)
            stage.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        if command == 'resume':
            stage.add_argument('--new-attempt', metavar='CONDITION')
        if command in ('prepare', 'report'):
            stage.add_argument('--t007-run', type=Path, required=True)
        if command == 'prepare':
            stage.add_argument('--t009-dir', type=Path, required=True)
        if command == 'report':
            stage.add_argument('--ridge-archive', type=Path, required=True)
        if command == 'recompute':
            stage.add_argument('--output', type=Path, required=True)
    fixture = subparsers.add_parser('fixture')
    fixture.add_argument('--root', type=Path, required=True)
    fixture.add_argument('--epochs', type=int, default=2)
    return parser


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _condition_summary(condition: protocol.Condition) -> Dict[str, Any]:
    return {
        "slug": condition.slug(),
        "condition_id": condition.condition_id(),
        "predict_key": condition.predict_key(),
        "npz_key": condition.npz_key(),
        "method": condition.method,
        "alpha": condition.alpha,
        "model_seed": condition.model_seed,
        "graph_seed": condition.graph_seed,
        "repeat": condition.repeat,
        "epochs": condition.epochs,
        "updates": condition.updates,
    }


def _plan() -> Dict[str, Any]:
    matrix = protocol.condition_matrix()
    samples = protocol.sample_conditions()
    return {
        "status": "pass",
        "kind": "t010-plan",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "task_id": protocol.TASK_ID,
        "protocol_id": protocol.protocol_content_sha256(),
        "protocol_documents": protocol.protocol_identity_payload(),
        "source_inventory_id": protocol.source_inventory_id(),
        "formal_config": protocol.FormalConfig().as_dict(),
        "matrix": protocol.condition_counts(),
        "conditions": [_condition_summary(condition) for condition in matrix],
        "sample_conditions": [_condition_summary(condition) for condition in samples],
        "sample_count": len(samples),
        "historical_control_count": len(historical.historical_conditions()),
        "historical_control_slugs": [
            condition.slug() for condition in historical.historical_conditions()
        ],
        "historical_roles": {
            "a": sum(condition.repeat == "a" for condition in historical.historical_conditions()),
            "b": sum(condition.repeat == "b" for condition in historical.historical_conditions()),
            "original_selected_alpha": historical.T007_EXPECTED_SELECTED_ALPHA,
            "sensitivity_alpha": historical.T007_EXPECTED_SENSITIVITY_ALPHA,
        },
        "matrix_requirements": {
            "new_cosine_a": 6,
            "new_cosine_b": 6,
            "new_shuffled_a": 18,
            "new_shuffled_b": 18,
            "new_total": 48,
        },
        "no_other_dataset_or_model": True,
        "learnable_alpha": False,
        "formal_epochs_fixed": True,
    }


def _handle_plan(args: argparse.Namespace) -> int:
    _emit(_plan())
    return EXIT_OK


def _handle_init_run(args: argparse.Namespace) -> int:
    run = artifacts.create_run(
        purpose=args.purpose,
        run_id=args.run_id,
        run_dir=args.run_dir,
        command={"handler": "init-run", "argv": sys.argv[1:]},
        repo_root=args.repo_root,
    )
    _emit(
        {
            "status": "pass",
            "stage": "init-run",
            "run_id": run.run_id,
            "purpose": run.purpose,
            "run_dir": str(run.root),
            "identity_id": run.identity.get("identity_id"),
            "ledger": str(run.paths.ledger_json),
            "ledger_seconds": run.ledger().total_seconds,
        }
    )
    return EXIT_OK


def _handle_preflight(args: argparse.Namespace) -> int:
    run = artifacts.open_or_create_run(
        purpose=args.purpose,
        run_id=args.run_id,
        run_dir=args.run_dir,
        command={"handler": "preflight", "argv": sys.argv[1:]},
        repo_root=args.repo_root,
    )
    try:
        from . import resources, stages
        if args.purpose == 'formal':
            if args.skip_checkpoint_histories or args.skip_graph_cache:
                raise protocol.ProtocolError('formal preparation requires complete input verification')
            result = stages.prepare(run, args.data, args.t009_dir, args.t007_run, 'cuda')
        else:
            with resources.worker(run), resources.ActiveStage(run, 'preflight'):
                result = preflight.run_input_preflight(
                    run, data_path=args.data, t009_dir=args.t009_dir,
                    t007_run=args.t007_run, read_checkpoints=not args.skip_checkpoint_histories,
                    build_graph_cache=not args.skip_graph_cache)
    except historical.HistoricalError as exc:
        # A paused identity/missing-evidence check leaves a machine-readable
        # receipt and the archive-index recovery pointer in the T010 run.
        artifacts.atomic_write_json(
            run.paths.pause_json,
            {
                **exc.receipt,
                "run_id": run.run_id,
                "purpose": run.purpose,
                "created_at": artifacts.now(),
            },
        )
        _emit(
            {
                "status": "paused",
                "stage": "preflight",
                "run_id": run.run_id,
                "receipt": exc.receipt,
            }
        )
        return EXIT_PAUSED
    except protocol.ProtocolError as exc:
        _emit({"status": "fail", "stage": "preflight", "kind": "protocol", "error": str(exc)})
        return EXIT_USAGE
    _emit(
        {
            "status": "pass",
            "stage": "preflight",
            "run_id": run.run_id,
            "run_dir": str(run.root),
            "preflight_id": result.get("preflight_id"),
            "checks": {
                key: (value.get("status") if isinstance(value, dict) and "status" in value else "pass")
                for key, value in (result.get("checks") or {}).items()
            },
        }
    )
    return EXIT_OK


def _historical_summary(audit: historical.HistoricalAudit) -> Dict[str, Any]:
    return {
        "status": "pass",
        "kind": "t010-historical-preflight",
        "run_id": audit.run_id,
        "run_dir": str(audit.run_dir),
        "records_a": len(audit.records.get("a", [])),
        "records_b": len(audit.records.get("b", [])),
        "selected_alpha": audit.selection.get("selected_alpha"),
        "sensitivity_alpha": audit.selection.get("sensitivity_alpha"),
        "selected_score": audit.selection.get("selected_score"),
        "comparison_count": len(audit.comparisons),
        "failing_comparisons": sum(not item["match"] for item in audit.comparisons),
        "manifest_warnings": audit.manifest_warnings,
        "checkpoint_histories_audited": len(audit.checkpoint_audits),
        "test_arrays_decoded": False,
        "historical_retraining_performed": False,
        "archive_index": audit.archive_reference,
    }


def _handle_historical_check(args: argparse.Namespace) -> int:
    output = artifacts.resolve_helper_output(args.output, repo_root=args.repo_root) if args.output is not None else None
    try:
        audit = historical.validate_historical_run(
            args.run_dir, read_checkpoints=not args.no_checkpoints
        )
    except historical.HistoricalError as exc:
        _emit({"status": "paused", "stage": "historical-check", "receipt": exc.receipt})
        return EXIT_PAUSED
    if output is not None:
        artifacts.atomic_write_json(output, audit.as_dict())
    result = audit.as_dict() if args.full else _historical_summary(audit)
    _emit({"status": "pass", "stage": "historical-check", "result": result})
    return EXIT_OK


def _handle_graph_prepare(args: argparse.Namespace) -> int:
    cache_dir = artifacts.resolve_helper_output(args.cache_dir, repo_root=args.repo_root)
    try:
        frozen = graph.load_frozen_graph(
            args.t009_dir,
            formal=not args.fixture,
            expected_manifest_sha256=args.manifest_sha256,
        )
        summary = graph.prepare_graph_cache(frozen, cache_dir)
    except graph.GraphError as exc:
        _emit({"status": "fail", "stage": "graph-prepare", "kind": "graph", "error": str(exc)})
        return EXIT_USAGE
    _emit(
        {
            "status": "pass",
            "stage": "graph-prepare",
            "cache_dir": str(Path(args.cache_dir)),
            "source_identity_id": summary.get("source_identity_id"),
            "indexes": summary.get("indexes"),
            "control_audit_id": (summary.get("control_audit") or {}).get("audit_id"),
            "three_controls_generated_once": True,
        }
    )
    return EXIT_OK


def _handle(args: argparse.Namespace) -> int:
    if args.handler == "plan":
        return _handle_plan(args)
    if args.handler == "init-run":
        return _handle_init_run(args)
    if args.handler == "preflight":
        return _handle_preflight(args)
    if args.handler == "historical-check":
        return _handle_historical_check(args)
    if args.handler == "graph-prepare":
        return _handle_graph_prepare(args)
    from . import report, resources, selection, stages, state
    if args.handler == 'fixture':
        from .tests import fixtures
        root = artifacts.resolve_helper_output(args.root, repo_root=args.repo_root)
        if root.exists():
            raise protocol.ProtocolError('fixture root must be new')
        run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=root / 'run',
                                   config={'fixture_epochs': args.epochs})
        fixture_data = fixtures.fixture_data(root / 'data.parquet')
        old = fixtures.build_t007_fixture(root / 't007', source_sha256=fixture_data['fit'].identity['source_sha256'])
        fixtures.build_t009_fixture(root / 't009')
        stages.prepare(run, fixture_data['path'], root / 't009', root / 't007', 'cpu')
        stages.sample_and_fit(run, fixture_data['path'], 'cpu', samples_only=True)
        stages.sample_and_fit(run, fixture_data['path'], 'cpu')
        result = report.generate(run, fixture_data['path'], root / 't007', old['sharedridge_archive'], 'cpu')
        report.recompute(run, root / 'recompute.json')
        _emit({'status': 'pass', 'run_dir': str(run.root), 'selected_alpha': result['selected_alpha']})
        return EXIT_OK
    run = artifacts.open_run(args.run_dir, repo_root=args.repo_root)
    if args.handler == 'prepare':
        result = stages.prepare(run, args.data, args.t009_dir, args.t007_run, args.device)
    elif args.handler in ('sample', 'fit', 'resume'):
        result = stages.sample_and_fit(run, args.data, args.device, samples_only=args.handler == 'sample',
                                       new_attempt=getattr(args, 'new_attempt', None))
    elif args.handler == 'validate':
        with resources.worker(run), resources.ActiveStage(run, 'validate'):
            result = selection.validate(run)
    elif args.handler == 'report':
        result = report.generate(run, args.data, args.t007_run, args.ridge_archive, args.device)
    elif args.handler == 'recompute':
        result = report.recompute(run, args.output)
    elif args.handler == 'migration-manifest':
        with resources.worker(run):
            with resources.ActiveStage(run, 'migration-prepare'):
                result = state.migration_manifest(run)
    elif args.handler == 'verify-migration':
        with resources.worker(run, allow_handoff=True):
            with resources.ActiveStage(run, 'migration-verification'):
                result = state.verify_migration(run)
    else:
        raise protocol.ProtocolError(f"unknown T010 handler {args.handler!r}")
    _emit(result)
    return EXIT_OK if result.get('status', 'pass') == 'pass' else EXIT_PAUSED


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not arguments:
        parser.print_help()
        return EXIT_OK
    if arguments[0] == "--version":
        print(protocol.SCIENTIFIC_VERSION)
        return EXIT_OK
    if arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return EXIT_OK
    args = parser.parse_args(arguments)
    try:
        return _handle(args)
    except protocol.ProtocolError as exc:
        _emit({"status": "fail", "kind": "protocol", "error": str(exc)})
        return EXIT_USAGE
    except Exception as exc:  # pragma: no cover - unexpected failure
        _emit({"status": "fail", "kind": type(exc).__name__, "error": str(exc)})
        return EXIT_FAIL
