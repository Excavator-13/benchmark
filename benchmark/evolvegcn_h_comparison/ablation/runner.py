"""T012 staged runner: preflight, cost-sample, fit, resume, select."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import artifacts as t008_artifacts
from .. import data as t008_data
from .. import engine as t008_engine
from .. import model as t008_model
from .. import resources
from . import cost as ab_cost
from . import data as ab_data
from . import engine as ab_engine
from . import evidence as ab_evidence
from . import gates as ab_gates
from . import graphs as ab_graphs
from . import ledger as ab_ledger
from . import probe as ab_probe
from . import protocol as ab_protocol
from . import state as ab_state


# ---------------------------------------------------------------------------
# small helpers


def _write_json(path: Path, payload: Any) -> None:
    t008_artifacts.write_json_atomic(Path(path), t008_artifacts.safe_json(payload))


def _command_record(delivery: Path, stage: str, argv: Optional[Sequence[str]]) -> None:
    record = {
        "stage": stage,
        "argv": [str(v) for v in argv] if argv is not None else None,
        "cwd": str(Path.cwd()),
        "python": sys.executable,
        "recorded": ab_protocol.utc_now(),
    }
    path = Path(delivery) / "commands.jsonl"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@contextmanager
def _single_worker(config: ab_protocol.AblationConfig, operation: str):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = resources.worker_lock_path(config.ledger_path)
    owner = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "grain": config.grain,
        "operation": operation,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    lock = resources.WorkerLock(path, owner)
    state = lock.acquire(takeover_stale=False)
    if state.get("status") != "acquired":
        ab_ledger.record_pause(
            config.output_dir, operation, "worker_lock_conflict", state
        )
        raise ab_protocol.T012Paused("worker_lock_conflict", state)
    try:
        yield
    finally:
        lock.release()


def _record_pause(config: ab_protocol.AblationConfig, stage: str, reason: str, detail: Any = None) -> ab_protocol.T012Paused:
    ab_ledger.record_pause(config.output_dir, stage, reason, detail if isinstance(detail, Mapping) else {"detail": detail})
    return ab_protocol.T012Paused(reason, detail if isinstance(detail, Mapping) else {"detail": detail})


def _dependency_report() -> Dict[str, Any]:
    required = (
        "numpy",
        "pandas",
        "pyarrow",
        "torch",
        "psutil",
        "torch_geometric",
        "torch_geometric_temporal",
    )
    checks: Dict[str, Any] = {}
    for name in required:
        try:
            checks[name] = {"available": importlib.util.find_spec(name) is not None}
        except Exception:  # pragma: no cover - defensive
            checks[name] = {"available": False}
    missing = [name for name, row in checks.items() if not row["available"]]
    return {"status": "pass" if not missing else "fail", "missing": missing, "checks": checks}


def _resource_report(config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    missing_limits = config.missing_limits()
    report: Dict[str, Any] = {
        "applicable_missing_limits": missing_limits,
        "configured_limits": config.limits.payload(),
        "checks": {},
        "status": "static_only" if missing_limits else "pass",
        "reason": None,
    }
    if missing_limits:
        report["reason"] = "missing applicable limits; static preflight only"
    try:
        import psutil

        available_mem = int(psutil.virtual_memory().available)
        disk_target = config.output_dir
        while not Path(disk_target).exists():
            disk_target = Path(disk_target).parent
        disk_free = int(shutil.disk_usage(disk_target).free)
        rss = int(psutil.Process(os.getpid()).memory_info().rss)
        report["checks"]["psutil"] = {"available": True, "rss_bytes": rss}
        report["available_memory_bytes"] = available_mem
        report["disk_free_bytes"] = disk_free
        if not missing_limits:
            report["checks"]["memory_available"] = {
                "value": available_mem,
                "limit": config.limits.ram_bytes,
                "status": "pass" if available_mem >= int(config.limits.ram_bytes) else "fail",
            }
            report["checks"]["disk_free"] = {
                "value": disk_free,
                "limit": config.limits.disk_bytes,
                "status": "pass" if disk_free >= int(config.limits.disk_bytes) else "fail",
            }
        if config.device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
                free, total = torch.cuda.mem_get_info()
                report["checks"]["vram_free"] = {
                    "value": int(free),
                    "limit": config.limits.vram_bytes,
                    "status": (
                        "pass"
                        if not missing_limits and free >= int(config.limits.vram_bytes or 0)
                        else "fail"
                    ),
                }
            except Exception as exc:
                report["checks"]["cuda"] = {"status": "fail", "error": str(exc)}
    except Exception as exc:
        report["checks"]["psutil"] = {"available": False, "error": str(exc)}
        if not missing_limits:
            report["status"] = "fail"
            report["reason"] = f"resource measurement failed: {exc}"
    if report["status"] == "pass":
        failures = [
            name for name, row in report["checks"].items() if row.get("status") == "fail"
        ]
        if failures:
            report["status"] = "fail"
            report["reason"] = f"resource limit exceeded or unavailable: {failures}"
            report["failed"] = failures
    return report


def _runtime_source_files() -> List[Path]:
    repo = t008_artifacts.repo_root()
    paths: List[Path] = []
    package = repo / "benchmark" / "evolvegcn_h_comparison"
    paths.extend(sorted(package.glob("*.py")))
    paths.extend(sorted((package / "ablation").glob("*.py")))
    extra = [
        repo / "benchmark" / "__init__.py",
        repo / "benchmark" / "graph_method" / "models" / "evolvegcnh.py",
        repo / "benchmark" / "nograph_baseline" / "protocol.py",
        repo / "benchmark" / "nograph_baseline" / "data.py",
        repo / "benchmark" / "nograph_baseline" / "metrics.py",
        repo / "benchmark" / "nograph_baseline" / "ridge.py",
        repo / "benchmark" / "multivariate_time_series" / "published_graph_comparison" / "data.py",
        repo / "benchmark" / "multivariate_time_series" / "published_graph_comparison" / "graph.py",
        repo / "benchmark" / "multivariate_time_series" / "published_graph_comparison" / "protocol.py",
        repo / "benchmark" / "multivariate_time_series" / "temporal" / "data.py",
        ab_protocol.PROTOCOL_PATH,
    ]
    for path in extra:
        if path.is_file():
            paths.append(path)
    unique: List[Path] = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def capture_source_snapshot(delivery: Path) -> Dict[str, Any]:
    """Copy the exact runtime source and protocol into the delivery directory."""
    repo = t008_artifacts.repo_root()
    target = Path(delivery) / "source"
    target.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Any] = {}
    for path in _runtime_source_files():
        rel = str(path.relative_to(repo))
        out = target / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        files[rel] = {"sha256": ab_protocol.sha256_file(out), "bytes": out.stat().st_size}
    manifest: Dict[str, Any] = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "captured": ab_protocol.utc_now(),
        "files": files,
        "protocol": {
            "path": ab_protocol.PROTOCOL_REL,
            "sha256": ab_protocol.sha256_file(ab_protocol.PROTOCOL_PATH),
        },
    }
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, timeout=15
        )
        manifest["git_head"] = head.stdout.strip() if head.returncode == 0 else "unknown"
        diff = subprocess.run(
            ["git", "diff", "--binary"], cwd=str(repo), capture_output=True, timeout=30
        )
        if diff.returncode == 0:
            (target / "git-diff.patch").write_bytes(diff.stdout)
            manifest["git_diff_bytes"] = len(diff.stdout)
            manifest["git_diff_sha256"] = ab_protocol.sha256_bytes(diff.stdout)
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo), capture_output=True, text=True, timeout=15
        )
        manifest["git_status_porcelain"] = status.stdout.splitlines() if status.returncode == 0 else []
    except Exception as exc:  # pragma: no cover - git may be unavailable
        manifest["git_error"] = str(exc)
    _write_json(target / "manifest.json", manifest)
    return manifest


def _ensure_config_binding(config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    """Bind the delivery root to one frozen scientific configuration."""
    delivery = config.output_dir
    delivery.mkdir(parents=True, exist_ok=True)
    path = delivery / "config.json"
    existing = ab_evidence.read_json(path, default=None)
    if existing is not None:
        version = existing.get("scientific_version")
        if version != ab_protocol.SCIENTIFIC_VERSION:
            raise ab_protocol.T012Error(
                "delivery root contains non-T012 evidence "
                f"(scientific_version={version!r}); refusing to mix with T012"
            )
        previous = existing.get("config") or {}
        try:
            previous_config = ab_protocol.AblationConfig.from_payload(previous)
        except Exception as exc:
            raise ab_protocol.T012Error(f"saved T012 config binding is invalid: {exc}") from exc
        if previous_config.science_snapshot() != config.science_snapshot():
            raise ab_protocol.T012Error(
                "configuration changed frozen scientific conditions: "
                f"{previous_config.science_snapshot()} != {config.science_snapshot()}"
            )
        if previous_config.grain != config.grain:
            raise ab_protocol.T012Error("configuration grain differs from the saved delivery binding")
        return existing
    binding = {
        "schema_version": ab_protocol.CONFIG_SCHEMA_VERSION,
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "config": config.snapshot(),
        "protocol_identity": ab_protocol.protocol_identity_payload(),
        "plan": ab_protocol.plan_payload(config),
        "bound_at": ab_protocol.utc_now(),
    }
    _write_json(path, binding)
    _write_json(delivery / "plan.json", ab_protocol.plan_payload(config))
    return binding


def _load_preflight(config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    path = config.output_dir / ab_protocol.DELIVERY_FILES["preflight"]
    doc = ab_evidence.read_json(path, default=None)
    if not doc:
        raise _record_pause(config, "preflight_required", "preflight_required", {"missing": str(path)})
    if doc.get("protocol_identity_sha256") != ab_protocol.protocol_identity_sha256():
        raise _record_pause(
            config, "preflight_required", "protocol_identity_changed", {"path": str(path)}
        )
    return doc


def _verify_data_against_preflight(
    config: ab_protocol.AblationConfig, fit_bundle: ab_data.FitBundle, preflight: Mapping[str, Any]
) -> None:
    saved = (preflight.get("data") or {}).get("science_sha256")
    if saved != fit_bundle.identity.get("science_sha256"):
        raise _record_pause(
            config,
            "data_identity_check",
            "data_identity_changed",
            {
                "saved": saved,
                "current": fit_bundle.identity.get("science_sha256"),
            },
        )


# ---------------------------------------------------------------------------
# preflight


def run_preflight(config: ab_protocol.AblationConfig, *, argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    config.validate()
    delivery = config.output_dir
    delivery.mkdir(parents=True, exist_ok=True)
    with _single_worker(config, "preflight"):
        binding = _ensure_config_binding(config)
        _command_record(delivery, "preflight", argv)
        ab_ledger.record_limit_history(config, reason="preflight config snapshot")
        try:
            ledger = ab_ledger.SessionLedger.load_or_create(
                config, require_existing=(delivery / ab_protocol.DELIVERY_FILES["preflight"]).is_file()
            )
        except (ValueError, OSError) as exc:
            raise _record_pause(config, "preflight", "inherited_ledger_invalid", {"error": str(exc)}) from exc

        dependencies = _dependency_report()
        if dependencies["status"] != "pass":
            raise _record_pause(config, "preflight", "dependencies_missing", dependencies)

        source_manifest = capture_source_snapshot(delivery)
        try:
            fit_bundle = ab_data.load_fit_bundle(config.grain, demand_path=config.demand_path)
        except Exception as exc:
            raise _record_pause(
                config, "preflight", "data_load_failed", {"error": f"{type(exc).__name__}: {exc}"}
            ) from exc

        baselines = t008_data.naive_validation_baselines(fit_bundle.arrays)
        try:
            graph_bundle = ab_graphs.build_graph_bundle(
                config.grain,
                fit_bundle.arrays,
                graph_path=config.graph_source_path(),
                coverage_path=config.coverage_bundle_path(),
                published=config.published_inputs,
            )
        except ab_graphs.GraphAuditError as exc:
            raise _record_pause(
                config,
                "preflight",
                "graph_audit_failed",
                {"error": str(exc), "diagnostics": exc.detail},
            ) from exc
        except Exception as exc:
            raise _record_pause(
                config,
                "preflight",
                "graph_audit_failed",
                {"error": f"{type(exc).__name__}: {exc}"},
            ) from exc

        graph_manifest = ab_graphs.save_graph_bundle(
            delivery, graph_bundle, fit_identity=fit_bundle.identity
        )
        probe = ab_probe.run_compute_probe(config.device)
        if probe.get("status") != "pass":
            raise _record_pause(config, "preflight", "compute_probe_failed", probe)

        resources_report = _resource_report(config)
        if resources_report["status"] == "fail":
            raise _record_pause(
                config, "preflight", "resource_limit_exceeded", resources_report
            )

        env = ab_state.capture_environment(config.device, stage="preflight")
        ab_state.append_environment_segment(delivery, env)

        payload: Dict[str, Any] = {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "artifact_format_version": ab_protocol.ARTIFACT_FORMAT_VERSION,
            "protocol_identity_sha256": ab_protocol.protocol_identity_sha256(),
            "grain": config.grain,
            "purpose": config.purpose,
            "device": config.device,
            "recorded": ab_protocol.utc_now(),
            "test_labels_used": False,
            "config_snapshot": config.science_snapshot(),
            "plan_sha256": ab_protocol.plan_payload(config)["plan_sha256"],
            "data": fit_bundle.identity,
            "training_rms": fit_bundle.training_rms,
            "baselines": baselines,
            "graph_bindings": graph_manifest["bindings"],
            "graph_manifest_sha256": ab_protocol.content_sha256(graph_manifest["bindings"]),
            "dependencies": dependencies,
            "resources": resources_report,
            "compute_probe": probe,
            "precision": probe.get("precision", {}),
            "environment": env,
            "limits": config.limits.payload(),
            "limits_missing": config.missing_limits(),
            "state": "static_only" if config.missing_limits() else "ready",
            "source_manifest": {
                "git_head": source_manifest.get("git_head", "unknown"),
                "file_count": len(source_manifest.get("files", {})),
            },
            "ledger": ledger.summary(),
        }
        _write_json(delivery / ab_protocol.DELIVERY_FILES["preflight"], payload)
        return payload


# ---------------------------------------------------------------------------
# trajectory execution


def _attempts_summary(delivery: Path, spec: ab_protocol.TrajectorySpec) -> Dict[str, Any]:
    attempts = ab_evidence.list_attempts(delivery, spec.trajectory_id)
    rows = []
    for attempt in attempts:
        status = ab_evidence.attempt_status(delivery, spec.trajectory_id, attempt)
        rows.append(
            {
                "attempt": attempt,
                "state": status.get("state"),
                "completed_epoch": status.get("completed_epoch"),
            }
        )
    return {"trajectory_id": spec.trajectory_id, "attempts": rows}


def _resumable_attempt(
    delivery: Path, spec: ab_protocol.TrajectorySpec, *, include_failed: bool = False
) -> Optional[int]:
    resumable: List[int] = []
    for attempt in ab_evidence.list_attempts(delivery, spec.trajectory_id):
        status = ab_evidence.attempt_status(delivery, spec.trajectory_id, attempt)
        last = ab_evidence.attempt_dir(delivery, spec.trajectory_id, attempt) / ab_protocol.RUN_FILES["last_recovery"]
        state = status.get("state")
        if last.is_file() and (state in {"running", "sampled", "paused"} or (include_failed and state == "failed")):
            resumable.append(attempt)
    return min(resumable) if resumable else None


def _save_t012_last(
    *,
    root: Path,
    traj: Any,
    spec: ab_protocol.TrajectorySpec,
    attempt: int,
    config: ab_protocol.AblationConfig,
    fit_config: Any,
    identity: Mapping[str, Any],
    ledger_link: Mapping[str, Any],
    environment: Mapping[str, Any],
    fit_bundle: ab_data.FitBundle,
    binding: Mapping[str, Any],
) -> Dict[str, Any]:
    best_block: Optional[Dict[str, Any]] = None
    if traj.best is not None:
        best_block = {
            "epoch": int(traj.best.epoch),
            "updates": int(traj.best.updates),
            "validation": dict(traj.best.validation),
            "scale": float(traj.best.scale),
            "model_state": t008_model.deepcopy_state(traj.best.model_state),
            "optimizer_state": t008_model.deepcopy_state(traj.best.optimizer_state),
        }
        if traj._best_validation_prediction is not None:
            best_block["validation_prediction"] = np.ascontiguousarray(
                traj._best_validation_prediction, dtype=np.float64
            )
            best_block["validation_prediction_sha256"] = ab_engine.array_sha256(
                traj._best_validation_prediction
            )
    latest_validation = dict(traj.history[-1]) if traj.history else {}
    payload: Dict[str, Any] = {
        "artifact_format_version": ab_protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "kind": "t012_last",
        "trajectory_id": spec.trajectory_id,
        "attempt": int(attempt),
        "scientific_identity": dict(identity),
        "config": fit_config.to_payload(),
        "completed_epoch": int(traj.completed_epoch),
        "updates": int(traj.updates),
        "next_epoch": int(traj.completed_epoch) + 1,
        "model_state": t008_model.deepcopy_state(traj.model.state_dict()),
        "optimizer_state": t008_model.deepcopy_state(traj.optimizer.state_dict()),
        "random_states": traj.random_states(),
        "history": [dict(record) for record in traj.history],
        "scores": json.loads(json.dumps(t008_artifacts.safe_json(traj.scores))),
        "update_records": [dict(record) for record in traj.update_records],
        "best": best_block,
        "scale": float(traj.scale),
        "data": dict(fit_bundle.identity),
        "graph": dict(binding),
        "init_digest": str(identity.get("init_digest")),
        "latest_validation_prediction": np.ascontiguousarray(
            traj._last_validation_prediction, dtype=np.float64
        ),
        "best_validation_prediction": (
            np.ascontiguousarray(traj._best_validation_prediction, dtype=np.float64)
            if traj._best_validation_prediction is not None
            else None
        ),
        "latest_validation_metrics": {
            "MSE": float(latest_validation.get("validation_MSE", float("nan"))),
            "MAE": float(latest_validation.get("validation_MAE", float("nan"))),
        },
        "latest_validation_prediction_sha256": (
            ab_engine.array_sha256(traj._last_validation_prediction)
            if traj._last_validation_prediction is not None
            else None
        ),
        "environment": dict(environment),
        "ledger": dict(ledger_link),
    }
    return ab_state.save_checkpoint(root / ab_protocol.RUN_FILES["last_recovery"], payload)


def _checkpoint_identity_against_delivery(
    config: ab_protocol.AblationConfig,
    spec: ab_protocol.TrajectorySpec,
    payload: Mapping[str, Any],
    fit_bundle: ab_data.FitBundle,
    binding: Mapping[str, Any],
) -> List[str]:
    saved = payload.get("scientific_identity") or {}
    expected = ab_state.scientific_identity_payload(
        config,
        spec,
        data_identity=fit_bundle.identity,
        graph_binding=binding,
        training_rms=fit_bundle.training_rms,
        init_digest=str(saved.get("init_digest", "")),
    )
    return ab_state.identity_diff(saved, expected)


def _execute_attempt(
    config: ab_protocol.AblationConfig,
    spec: ab_protocol.TrajectorySpec,
    attempt: int,
    *,
    target_epochs: int,
    stage: str,
) -> Dict[str, Any]:
    started = time.perf_counter()
    delivery = config.output_dir
    attempt_delivery = ab_cost.measurement_delivery(config) if stage == "cost-remeasure" else delivery
    root = ab_evidence.attempt_dir(attempt_delivery, spec.trajectory_id, attempt)
    fresh = not (root / ab_protocol.RUN_FILES["last_recovery"]).is_file()
    if fresh and stage == "resume":
        raise _record_pause(config, stage, "no_resumable_attempt",
                            {"trajectory_id": spec.trajectory_id, "attempt": attempt})
    resources_now = _resource_report(config)
    if resources_now["status"] != "pass":
        raise _record_pause(config, stage, "resource_admission_failed", resources_now)
    root.mkdir(parents=True, exist_ok=True)

    fit_bundle = ab_data.load_fit_bundle(config.grain, demand_path=config.demand_path)
    preflight = _load_preflight(config)
    _verify_data_against_preflight(config, fit_bundle, preflight)
    exec_graph, binding = ab_graphs.load_execution_graph(
        delivery, grain=config.grain, label=spec.branch_label, arrays=fit_bundle.arrays
    )
    fit_config = ab_engine.build_fit_config(config, spec)
    tier = ab_engine.tier_for(config)

    # environment / migration evidence
    segments = ab_state.load_environment_segments(delivery)
    previous_env = segments[-1] if segments else None
    current_env = ab_state.capture_environment(config.device, stage=stage)
    current_env.update(trajectory_id=spec.trajectory_id, attempt=attempt)
    env_diff = ab_state.environment_diff(previous_env, current_env) if previous_env else {}

    payload = None
    if not fresh:
        try:
            payload = ab_state.load_checkpoint(root / ab_protocol.RUN_FILES["last_recovery"])
        except ab_state.CheckpointError as exc:
            raise _record_pause(
                config, stage, "checkpoint_integrity_failed", {"error": str(exc), "path": str(root)}
            ) from exc
        try:
            ab_state.verify_checkpoint_identity(
                payload,
                identity=payload.get("scientific_identity")
                or ab_state.scientific_identity_payload(
                    config,
                    spec,
                    data_identity=fit_bundle.identity,
                    graph_binding=binding,
                    training_rms=fit_bundle.training_rms,
                    init_digest=str((payload.get("scientific_identity") or {}).get("init_digest", "")),
                ),
                trajectory_id=spec.trajectory_id,
                attempt=attempt,
            )
        except ab_state.CheckpointError as exc:
            raise _record_pause(
                config, stage, "checkpoint_identity_failed", {"error": str(exc)}
            ) from exc
        diffs = _checkpoint_identity_against_delivery(config, spec, payload, fit_bundle, binding)
        if diffs:
            raise _record_pause(
                config,
                stage,
                "scientific_identity_mismatch",
                {"diffs": diffs[:20], "trajectory_id": spec.trajectory_id},
            )
        previous_env = payload["environment"]
        env_diff = ab_state.environment_diff(previous_env, current_env)

    try:
        ledger = ab_ledger.SessionLedger.load_or_create(config, require_existing=True)
        if payload is not None:
            ledger.verify_checkpoint_link(payload.get("ledger") or {})
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise _record_pause(config, stage, "inherited_ledger_invalid", {"error": str(exc)}) from exc

    execution_id = f"{spec.trajectory_id}:attempt-{attempt:02d}:{stage}:{uuid.uuid4().hex[:8]}"
    charged_before = ledger.total_charged_seconds()
    ledger_link = {
        "ledger_id": ledger.ledger_id, "path": str(ledger.path),
        "charged_before_segment_seconds": charged_before,
        "entries_count": len(ledger.entries), "entries_sha256": ab_protocol.content_sha256(ledger.entries),
        "attempt": attempt, "execution_id": execution_id,
    }

    def charge(status: str) -> float:
        row = ledger.record(
            execution_id=execution_id, trajectory_id=spec.trajectory_id, attempt=attempt,
            kind="measured", status=status, seconds=max(0.0, time.perf_counter() - started),
            device=config.device, stage=stage, note=f"T012 {stage} segment",
        )
        return float(row["seconds"])

    charge("running")
    if env_diff:
        probe = ab_probe.run_compute_probe(config.device)
        migration: Dict[str, Any] = {
            "recorded": ab_protocol.utc_now(),
            "trajectory_id": spec.trajectory_id,
            "attempt": attempt,
            "stage": stage,
            "environment_diff": env_diff,
            "checkpoint_sha256": payload.get("payload_sha256") if payload else None,
            "source_environment": previous_env,
            "destination_environment": current_env,
            "probe": probe,
            "outcome": "passed" if probe.get("status") == "pass" else "blocked",
        }
        if probe.get("status") != "pass":
            ab_state.append_migration_record(delivery, migration)
            charge("failed")
            raise _record_pause(config, stage, "environment_probe_failed", migration)
        if payload is not None and int(payload.get("completed_epoch", 0)) >= 1:
            saved_pred = payload.get("latest_validation_prediction")
            saved_mae = (payload.get("latest_validation_metrics") or {}).get("MAE")
            if saved_pred is None or saved_mae is None:
                migration["outcome"] = "blocked"
                migration["reason"] = "checkpoint has no validation output for replay"
                ab_state.append_migration_record(delivery, migration)
                charge("failed")
                raise _record_pause(config, stage, "migration_replay_unavailable", migration)
            try:
                replay = ab_state.replay_validation(
                    model_state=payload["model_state"],
                    arrays=fit_bundle.arrays,
                    graph=exec_graph,
                    fit_config=fit_config,
                    scale=float(payload["scale"]),
                    saved_prediction=np.asarray(saved_pred, dtype=np.float64),
                    saved_mae=float(saved_mae),
                    saved_device=str(
                        ((payload.get("environment") or {}).get("device_actual") or "unknown")
                    ),
                    current_device=str(config.device),
                )
            except Exception as exc:
                migration["outcome"] = "blocked"
                migration["reason"] = f"replay failed: {type(exc).__name__}: {exc}"
                ab_state.append_migration_record(delivery, migration)
                charge("failed")
                raise _record_pause(config, stage, "migration_replay_error", migration) from exc
            migration["replay"] = replay
            migration["outcome"] = "passed" if replay.get("passed") else "blocked"
            ab_state.append_migration_record(delivery, migration)
            if not replay.get("passed"):
                charge("failed")
                raise _record_pause(config, stage, "migration_replay_exceeded", migration)
        else:
            ab_state.append_migration_record(delivery, migration)
    current_env = ab_state.append_environment_segment(delivery, current_env)

    restore: Optional[t008_engine.RestoreState] = None
    identity: Optional[Dict[str, Any]] = None
    if payload is not None:
        identity = dict(payload["scientific_identity"])
        restore = t008_engine.RestoreState(
            completed_epoch=int(payload["completed_epoch"]),
            updates=int(payload["updates"]),
            model_state=payload["model_state"],
            optimizer_state=payload["optimizer_state"],
            history=payload["history"],
            scores=payload["scores"],
            update_records=payload["update_records"],
            best=payload.get("best"),
            random_states=payload["random_states"],
        )
        restore.init_digest = identity.get("init_digest")
        restore.best_validation_prediction = payload.get("best_validation_prediction")

    status_state = "failed"
    failure: Optional[BaseException] = None
    result: Any = None
    paused_exc: Optional[ab_protocol.T012Paused] = None
    timing_path = root / ab_protocol.RUN_FILES["timing"]
    timing = ab_evidence.read_json(timing_path, default={})
    full_rounds = {
        epoch: row for epoch, row in timing.get("full_rounds", {}).items()
        if payload is not None and int(epoch) <= int(payload["completed_epoch"])
    }
    round_started = started
    checkpoint = payload
    timing_device = ab_cost.timing_device(config)

    def _save_epoch(traj: Any) -> None:
        nonlocal checkpoint, round_started
        ledger_link["segment_seconds_at_checkpoint"] = charge("running")
        checkpoint = _save_t012_last(
            root=root,
            traj=traj,
            spec=spec,
            attempt=attempt,
            config=config,
            fit_config=fit_config,
            identity=traj_identity_ref["value"],
            ledger_link=ledger_link,
            environment=current_env,
            fit_bundle=fit_bundle,
            binding=binding,
        )
        published = time.perf_counter()
        full_rounds[str(traj.completed_epoch)] = {
            "seconds": max(0.0, published - round_started),
            "device": timing_device,
            "segment_id": current_env["segment_id"],
        }
        _write_json(timing_path, {
            "epochs": {
                str(int(record["epoch"])): float(record["wall_seconds"])
                for record in traj.history
            },
            "full_rounds": full_rounds,
        })
        round_started = published

    traj_identity_ref: Dict[str, Any] = {"value": identity}

    def _check_budget() -> None:
        current_resources = _resource_report(config)
        if current_resources["status"] != "pass":
            raise t008_engine.PauseRequest("resource_limit_reached", current_resources)
        elapsed = time.perf_counter() - started
        if config.limits.time_seconds is not None and elapsed > float(config.limits.time_seconds):
            raise t008_engine.PauseRequest(
                "time_limit_reached",
                {"elapsed_seconds": elapsed, "limit_seconds": config.limits.time_seconds},
            )
        if config.limits.spend_seconds is not None:
            charged = charged_before + elapsed
            if charged > float(config.limits.spend_seconds):
                raise t008_engine.PauseRequest(
                    "spend_limit_reached",
                    {"charged_seconds": charged, "limit_seconds": config.limits.spend_seconds},
                )

    def _after_epoch(traj: Any) -> None:
        if traj.completed_epoch >= int(target_epochs) and int(target_epochs) < int(config.epochs):
            raise t008_engine.PauseRequest(
                "target_epoch_reached",
                {"target_epochs": int(target_epochs)},
            )

    hooks = t008_engine.Hooks(
        on_epoch_complete=_save_epoch,
        after_epoch=_after_epoch,
        check_stop=_check_budget,
    )

    status_path = root / ab_protocol.RUN_FILES["status"]
    _write_json(
        status_path,
        {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "trajectory_id": spec.trajectory_id,
            "attempt": int(attempt),
            "state": "running",
            "completed_epoch": int(payload.get("completed_epoch", 0)) if payload else 0,
            "updates": int(payload.get("updates", 0)) if payload else 0,
            "target_epochs": int(config.epochs),
            "stage": stage,
            "device": config.device,
            "updated": ab_protocol.utc_now(),
        },
    )
    _write_json(
        root / ab_protocol.RUN_FILES["config"],
        {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "trajectory_id": spec.trajectory_id,
            "attempt": int(attempt),
            "config": fit_config.to_payload(),
            "grain_config": config.science_snapshot(),
            "matrix": spec.payload(),
        },
    )
    _write_json(
        root / ab_protocol.RUN_FILES["matrix"],
        {**spec.payload(), "plan_sha256": preflight.get("plan_sha256")},
    )

    try:
        try:
            _check_budget()
        except t008_engine.PauseRequest as exc:
            raise _record_pause(config, stage, exc.reason, exc.detail) from exc
        trajectory = ab_engine.T012Trajectory(
            fit_bundle.arrays,
            exec_graph,
            fit_config,
            hooks=hooks,
            restore=restore,
            tier=tier,
        )
        if identity is None:
            identity = ab_state.scientific_identity_payload(
                config,
                spec,
                data_identity=fit_bundle.identity,
                graph_binding=binding,
                training_rms=fit_bundle.training_rms,
                init_digest=trajectory.init_digest,
            )
        traj_identity_ref["value"] = identity
        new_init_digest = trajectory.init_digest if restore is None else identity.get("init_digest")
        if identity.get("init_digest") not in (None, new_init_digest):
            raise ab_protocol.T012Error("initialization digest mismatch on resume")
        _write_json(root / ab_protocol.RUN_FILES["identity"], identity)
        _write_json(
            root / ab_protocol.RUN_FILES["init_digest"],
            {
                "sha256": identity.get("init_digest"),
                "parameter_count": int(trajectory.parameter_count),
                "seed": int(spec.model_seed),
                "model": ab_protocol.MODEL,
                "note": "SHA-256 over named float32 parameters before any update",
            },
        )
        _write_json(
            root / ab_protocol.RUN_FILES["provenance"],
            {
                "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                "artifact_format_version": ab_protocol.ARTIFACT_FORMAT_VERSION,
                "trajectory_id": spec.trajectory_id,
                "attempt": int(attempt),
                "identity_sha256": identity.get("identity_sha256"),
                "data": fit_bundle.identity,
                "graph": dict(binding),
                "training_rms": fit_bundle.training_rms,
                "config": fit_config.to_payload(),
                "matrix": spec.payload(),
                "environment": current_env,
                "environment_diff": env_diff,
                "test_labels_used": False,
                "source_manifest_sha256": ab_protocol.sha256_file(delivery / "source" / "manifest.json")
                if (delivery / "source" / "manifest.json").is_file()
                else None,
                "ledger_id": ledger.ledger_id,
            },
        )
        _write_json(
            root / ab_protocol.RUN_FILES["preprocessing"],
            {
                "training_rms": fit_bundle.training_rms,
                "fit_largest_observation_month": "2023-06",
                "test_labels_used": False,
            },
        )
        _write_json(
            root / ab_protocol.RUN_FILES["baselines"],
            {**t008_data.naive_validation_baselines(fit_bundle.arrays), "identity": {
                "source_sha256": fit_bundle.identity.get("source_sha256"),
                "node_keys_sha256": fit_bundle.identity.get("node_keys_sha256"),
                "starts": [21],
            }},
        )
        # persist the graph evidence that the trajectory actually executed
        graph_root = root / "graph"
        graph_root.mkdir(parents=True, exist_ok=True)
        _write_json(graph_root / "audit.json", exec_graph.audit)
        np.save(graph_root / "exec_edges.npy", np.asarray(exec_graph.exec_edges, dtype=np.int64))
        np.save(graph_root / "edges.npy", np.asarray(exec_graph.exec_edges, dtype=np.int64))
        np.save(
            graph_root / "nonself_edges.npy",
            np.asarray(exec_graph.exec_edges[exec_graph.exec_edges[:, 0] != exec_graph.exec_edges[:, 1]], dtype=np.int64),
        )
        np.save(graph_root / "source_edges.npy", np.asarray(exec_graph.source_graph.edges, dtype=np.int64))
        np.save(graph_root / "coverage.npy", np.asarray(exec_graph.has_nonself_neighbor, dtype=np.bool_))

        result = trajectory.run()
        status_state = "completed" if result.status == "completed" else "paused"
        if result.status == "paused":
            pause = result.pause or {}
            status_state = "sampled" if pause.get("reason") == "target_epoch_reached" and target_epochs < config.epochs else "paused"
        if checkpoint is not None:
            best_doc = {
                key: checkpoint[key]
                for key in ("artifact_format_version", "scientific_version", "trajectory_id", "attempt",
                            "scientific_identity", "config", "init_digest")
            }
            ab_state.save_checkpoint(root / ab_protocol.RUN_FILES["best_weights"],
                                     {**best_doc, **checkpoint["best"], "kind": "t012_best"})
    except ab_protocol.T012Paused as exc:
        failure = exc
        paused_exc = exc
    except Exception as exc:  # record ledger charge and status, then surface
        failure = exc
    finally:
        charge_status = "paused" if paused_exc is not None else ("failed" if failure is not None else status_state)
        elapsed = charge(charge_status)
        if failure is not None:
            try:
                _write_json(
                    status_path,
                    {
                        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                        "trajectory_id": spec.trajectory_id,
                        "attempt": int(attempt),
                        "state": "paused" if paused_exc else "failed",
                        "completed_epoch": int((checkpoint or {}).get("completed_epoch", 0)),
                        "target_epochs": int(config.epochs),
                        "stage": stage,
                        "device": config.device,
                        "error": f"{type(failure).__name__}: {failure}",
                        "updated": ab_protocol.utc_now(),
                    },
                )
            except Exception:
                pass

    if failure is not None:
        if paused_exc is not None:
            raise paused_exc
        raise _record_pause(
            config,
            stage,
            "trajectory_failed",
            {"trajectory_id": spec.trajectory_id, "attempt": attempt, "error": f"{type(failure).__name__}: {failure}"},
        ) from failure

    assert result is not None and identity is not None
    # ---- final artifact writes (still test-label free) -----------------
    completed_epoch = int(result.completed_epoch)
    final_state = status_state
    if final_state == "completed" and completed_epoch == int(config.epochs):
        final_state = "completed"
    _write_json(root / ab_protocol.RUN_FILES["history"], {"epochs": result.history})
    _write_json(root / ab_protocol.RUN_FILES["scores"], result.scores)
    _write_json(root / ab_protocol.RUN_FILES["gradients"], {"updates": result.update_records})
    _write_json(root / ab_protocol.RUN_FILES["fit_diagnostics"], result.fit_diagnostics)
    np.savez(
        root / ab_protocol.RUN_FILES["arrays"],
        validation_prediction=np.ascontiguousarray(result.validation_prediction, dtype=np.float64),
        validation_targets=np.ascontiguousarray(result.validation_targets, dtype=np.float64),
        preprocessing_values=np.ascontiguousarray(fit_bundle.arrays.preprocessing_values, dtype=np.float64),
    )
    _write_json(
        root / "metrics.json",
        {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "artifact_format_version": ab_protocol.ARTIFACT_FORMAT_VERSION,
            "trajectory_id": spec.trajectory_id,
            "grain": config.grain,
            "model": ab_protocol.MODEL,
            "parameter_count": int(result.parameter_count),
            "parameter_report": result.parameter_report,
            "best": result.best,
            "validation": {
                "best": result.validation_metrics,
                "initial": result.initial_validation,
            },
            "state": result.status,
            "completed_epoch": completed_epoch,
            "updates": int(result.updates),
            "cuda_memory": result.cuda_memory,
            "warnings": list(result.warnings),
            "test_labels_used": False,
        },
    )
    billing = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "ledger_id": ledger.ledger_id,
        "trajectory_id": spec.trajectory_id,
        "attempt": int(attempt),
        "execution_id": execution_id,
        "execution_seconds": float(elapsed),
        "charged_before_seconds": float(charged_before),
        "charged_after_seconds": float(ledger.total_charged_seconds()),
        "device": str(config.device),
    }
    _write_json(root / ab_protocol.RUN_FILES["billing"], billing)
    pause_payload = result.pause if result.status == "paused" else None
    if pause_payload and final_state == "paused":
        ab_ledger.record_pause(delivery, stage, pause_payload["reason"], pause_payload)
    _write_json(
        status_path,
        {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "trajectory_id": spec.trajectory_id,
            "attempt": int(attempt),
            "state": final_state,
            "completed_epoch": completed_epoch,
            "updates": int(result.updates),
            "target_epochs": int(config.epochs),
            "stage": stage,
            "device": config.device,
            "pause": pause_payload,
            "updated": ab_protocol.utc_now(),
        },
    )
    return {
        "trajectory_id": spec.trajectory_id,
        "attempt": int(attempt),
        "run_dir": str(root),
        "state": final_state,
        "completed_epoch": completed_epoch,
        "updates": int(result.updates),
        "target_epochs": int(target_epochs),
        "paused": bool(result.paused),
        "pause": pause_payload,
        "device": config.device,
    }


def _find_attempt_for_run(
    config: ab_protocol.AblationConfig,
    spec: ab_protocol.TrajectorySpec,
    *,
    requested_attempt: Optional[int] = None,
) -> Tuple[int, bool]:
    """Return ``(attempt, resume)`` choosing completed reuse then resumable then new."""
    delivery = config.output_dir
    complete = ab_evidence.find_completed_attempt(
        delivery, spec.trajectory_id, epochs=config.epochs
    )
    if complete is not None:
        return complete, False
    if requested_attempt is not None:
        return int(requested_attempt), True
    resumable = _resumable_attempt(delivery, spec)
    if resumable is not None:
        return resumable, True
    attempts = ab_evidence.list_attempts(delivery, spec.trajectory_id)
    return (max(attempts) + 1 if attempts else 1), False


# ---------------------------------------------------------------------------
# cost sample


def run_cost_sample(
    config: ab_protocol.AblationConfig, *, argv: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    config.validate()
    with _single_worker(config, "cost-sample"):
        _load_preflight(config)
        ab_ledger.record_limit_history(config, reason="cost-sample admission")
        if config.missing_limits():
            raise _record_pause(
                config,
                "cost-sample",
                "missing_applicable_limits",
                {"missing": config.missing_limits()},
            )
        _command_record(config.output_dir, "cost-sample", argv)
        specs = ab_protocol.trajectory_specs(
            config.grain, purpose=config.purpose, epochs=config.epochs
        )
        sampled = [s for s in specs if s.is_sampled]
        delivery = config.output_dir
        cost_path = delivery / ab_protocol.DELIVERY_FILES["cost_sample"]
        previous = ab_evidence.read_json(cost_path, default={})
        device = ab_cost.timing_device(config)
        projected_branches = {
            row["branch_label"] for row in previous.get("entries", [])
            if (projection := row.get("by_device", {}).get(device, {})).get("complete")
            and not projection.get("measurement_only")
        }
        for spec in sampled:
            if spec.branch_label in projected_branches or ab_cost.find_sample_projection(delivery, spec, config):
                continue
            stage = "cost-sample"
            target = config.sample_epochs
            complete = ab_evidence.find_completed_attempt(delivery, spec.trajectory_id, epochs=config.epochs)
            attempt = _resumable_attempt(delivery, spec) if complete is None else None
            if complete is not None:
                stage = "cost-remeasure"
            elif attempt is not None:
                data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
                target = int(data["status"].get("completed_epoch", 0)) + ab_cost.sample_rounds_needed(data, config)
                if target > config.epochs:
                    stage = "cost-remeasure"
            if stage == "cost-remeasure":
                # Use the same seed and graph in an isolated timing run.
                measurements = ab_cost.measurement_delivery(config)
                attempts = ab_evidence.list_attempts(measurements, spec.trajectory_id)
                attempt = max(attempts, default=0) + 1
                target = config.sample_epochs
            elif attempt is None:
                attempts = ab_evidence.list_attempts(delivery, spec.trajectory_id)
                attempt = max(attempts) + 1 if attempts else 1
                target = config.sample_epochs
            result = _execute_attempt(
                config,
                spec,
                attempt,
                target_epochs=target,
                stage=stage,
            )
            if result["completed_epoch"] < target:
                pause = result["pause"]
                raise _record_pause(config, "cost-sample", pause["reason"], pause)
        doc = ab_cost.build_cost_sample(delivery, config, specs)
        _write_json(cost_path, doc)
        if not doc.get("complete"):
            raise _record_pause(config, "cost-sample", "cost_sample_incomplete", doc)
        ledger = ab_ledger.SessionLedger.load_or_create(config, require_existing=True)
        admission = ab_cost.evaluate_admission(delivery, config, specs, ledger)
        doc["admission"] = admission
        _write_json(cost_path, doc)
        if admission.get("status") != "pass":
            raise _record_pause(
                config, "cost-sample", "cost_gate_rejected", admission
            )
        return {"cost_sample": doc, "admission": admission}


# ---------------------------------------------------------------------------
# fit / resume guards


def _pair_gate(config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    specs = ab_protocol.trajectory_specs(
        config.grain, purpose=config.purpose, epochs=config.epochs
    )
    return ab_gates.validation_pair_gate(config.output_dir, specs, config)


def _require_cost_sample_passed(config: ab_protocol.AblationConfig, stage: str,
                                *, attempts: Optional[Mapping[str, int]] = None) -> None:
    if config.missing_limits():
        raise _record_pause(
            config, stage, "missing_applicable_limits", {"missing": config.missing_limits()}
        )
    ab_ledger.record_limit_history(config, reason=f"{stage} admission")
    try:
        ledger = ab_ledger.SessionLedger.load_or_create(config, require_existing=True)
    except (ValueError, OSError) as exc:
        raise _record_pause(config, stage, "inherited_ledger_invalid", {"error": str(exc)}) from exc
    specs = ab_protocol.trajectory_specs(config.grain, purpose=config.purpose, epochs=config.epochs)
    path = config.output_dir / ab_protocol.DELIVERY_FILES["cost_sample"]
    doc = ab_evidence.read_json(path, default={})
    admission = ab_cost.evaluate_admission(config.output_dir, config, specs, ledger,
                                            attempts=attempts)
    if doc:
        doc["admission"] = admission
        _write_json(path, doc)
    if admission["status"] != "pass":
        raise _record_pause(config, stage, "cost_gate_rejected", admission)


def _require_stage_admission(config: ab_protocol.AblationConfig, stage: str,
                             spec: ab_protocol.TrajectorySpec) -> None:
    if spec.is_sampled:
        return
    if spec.repeat_role == "b":
        a_id = f"a-s{spec.model_seed}-{spec.branch_label}"
        if ab_evidence.find_completed_attempt(config.output_dir, a_id, epochs=config.epochs) is None:
            raise _record_pause(config, stage, "paired_a_not_complete",
                                {"trajectory_id": spec.trajectory_id, "pair_a": a_id})
        return
    pair = _pair_gate(config)
    _write_json(config.output_dir / ab_protocol.DELIVERY_FILES["pair_gate"], pair)
    if pair["status"] != "pass":
        raise _record_pause(config, stage, "validation_pair_gate_not_passed", pair)


def run_fit(
    config: ab_protocol.AblationConfig,
    trajectory_id: str,
    *,
    attempt: Optional[int] = None,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    config.validate()
    spec = ab_protocol.spec_by_id(config.grain, config.purpose, config.epochs, trajectory_id)
    with _single_worker(config, "fit"):
        _load_preflight(config)
        _command_record(config.output_dir, "fit", argv)
        _require_stage_admission(config, "fit", spec)
        chosen, _resume_flag = _find_attempt_for_run(config, spec, requested_attempt=attempt)
        if ab_evidence.find_completed_attempt(
            config.output_dir, spec.trajectory_id, epochs=config.epochs
        ) is not None:
            data = ab_evidence.load_attempt(config.output_dir, spec.trajectory_id, chosen)
            return {
                "trajectory_id": spec.trajectory_id,
                "attempt": chosen,
                "run_dir": data["run_dir"],
                "state": "completed",
                "completed_epoch": int((data.get("status") or {}).get("completed_epoch", 0)),
                "reused": True,
                "device": config.device,
                "recomputed_reused": True,
            }
        _require_cost_sample_passed(config, "fit", attempts={spec.trajectory_id: chosen})
        result = _execute_attempt(
            config, spec, chosen, target_epochs=int(config.epochs), stage="fit"
        )
        result["reused"] = False
        return result


def run_resume(
    config: ab_protocol.AblationConfig,
    trajectory_id: str,
    *,
    attempt: Optional[int] = None,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    config.validate()
    spec = ab_protocol.spec_by_id(
        config.grain, config.purpose, config.epochs, trajectory_id
    )
    with _single_worker(config, "resume"):
        _load_preflight(config)
        _command_record(config.output_dir, "resume", argv)
        _require_stage_admission(config, "resume", spec)
        if attempt is None:
            complete = ab_evidence.find_completed_attempt(
                config.output_dir, spec.trajectory_id, epochs=config.epochs
            )
            if complete is not None:
                data = ab_evidence.load_attempt(config.output_dir, spec.trajectory_id, complete)
                return {
                    "trajectory_id": spec.trajectory_id,
                    "attempt": complete,
                    "run_dir": data["run_dir"],
                    "state": "completed",
                    "completed_epoch": int((data.get("status") or {}).get("completed_epoch", 0)),
                    "reused": True,
                    "device": config.device,
                }
            attempt = _resumable_attempt(config.output_dir, spec, include_failed=True)
        if attempt is None:
            raise _record_pause(
                config, "resume", "no_resumable_attempt", {"trajectory_id": spec.trajectory_id}
            )
        status = ab_evidence.attempt_status(config.output_dir, spec.trajectory_id, attempt)
        root = ab_evidence.attempt_dir(config.output_dir, spec.trajectory_id, attempt)
        if not (root / ab_protocol.RUN_FILES["last_recovery"]).is_file():
            raise _record_pause(config, "resume", "no_resumable_attempt",
                                {"trajectory_id": trajectory_id, "attempt": attempt})
        if ab_evidence.attempt_is_complete(config.output_dir, spec.trajectory_id, attempt, epochs=config.epochs):
            return {
                "trajectory_id": spec.trajectory_id,
                "attempt": attempt,
                "state": "completed",
                "completed_epoch": int(status.get("completed_epoch", 0)),
                "reused": True,
                "device": config.device,
            }
        _require_cost_sample_passed(config, "resume", attempts={spec.trajectory_id: attempt})
        result = _execute_attempt(
            config, spec, int(attempt), target_epochs=int(config.epochs), stage="resume"
        )
        result["reused"] = False
        return result


# ---------------------------------------------------------------------------
# validation selection freeze


def _check_best_checkpoint(data: Mapping[str, Any], selected_epoch: int) -> List[str]:
    problems: List[str] = []
    root = Path(data["run_dir"])
    best_path = root / ab_protocol.RUN_FILES["best_weights"]
    if not best_path.is_file():
        return ["weights/best.pt is missing"]
    try:
        payload = ab_state.load_checkpoint(best_path)
    except Exception as exc:
        return [f"best checkpoint unreadable: {exc}"]
    if payload.get("kind") != "t012_best":
        problems.append("best checkpoint kind is not t012_best")
    if int(payload.get("epoch", -1)) != int(selected_epoch):
        problems.append("best checkpoint epoch differs from the reconstructed selection")
    if (payload.get("scientific_identity") or {}).get("identity_sha256") != (data.get("identity") or {}).get("identity_sha256"):
        problems.append("best checkpoint identity differs from the trajectory identity")
    if payload.get("validation_prediction_sha256"):
        import numpy as np

        arrays = root / ab_protocol.RUN_FILES["arrays"]
        try:
            with np.load(arrays, allow_pickle=False) as loaded:
                sha = ab_engine.array_sha256(loaded["validation_prediction"])
            if sha != payload["validation_prediction_sha256"]:
                problems.append("best validation prediction array hash differs from checkpoint")
        except Exception as exc:
            problems.append(f"validation prediction array unreadable: {exc}")
    try:
        import torch

        for name, tensor in (payload.get("model_state") or {}).items():
            if not bool(torch.isfinite(tensor).all().item()):
                problems.append(f"non-finite parameter in best checkpoint: {name}")
                break
    except ImportError:  # pragma: no cover
        pass
    return problems


def run_select(
    config: ab_protocol.AblationConfig, *, argv: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    config.validate()
    specs = ab_protocol.trajectory_specs(
        config.grain, purpose=config.purpose, epochs=config.epochs
    )
    delivery = config.output_dir
    with _single_worker(config, "select"):
        preflight = _load_preflight(config)
        _command_record(delivery, "select", argv)
        _require_cost_sample_passed(config, "select")
        tier = ab_engine.tier_for(config)
        gates = ab_gates.all_validation_gates(delivery, specs, config, tier)
        # additional checkpoint and prediction checks
        selected: Dict[str, Any] = {}
        extra_problems: List[str] = []
        for spec in specs:
            attempt = ab_evidence.find_completed_attempt(
                delivery, spec.trajectory_id, epochs=config.epochs
            )
            if attempt is None:
                extra_problems.append(f"{spec.trajectory_id}: missing completed attempt")
                continue
            data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
            checked = ab_gates.check_history(data, config=config)
            best_epoch = checked.get("best_epoch_from_history")
            if best_epoch is None:
                extra_problems.append(f"{spec.trajectory_id}: cannot reconstruct best epoch")
                continue
            problems = _check_best_checkpoint(data, int(best_epoch))
            if problems:
                extra_problems.extend(
                    f"{spec.trajectory_id}: {problem}" for problem in problems
                )
            try:
                with np.load(Path(data["run_dir"]) / ab_protocol.RUN_FILES["arrays"], allow_pickle=False) as loaded:
                    val_pred = np.asarray(loaded["validation_prediction"])
                    val_targets = np.asarray(loaded["validation_targets"])
            except Exception as exc:
                extra_problems.append(f"{spec.trajectory_id}: arrays unreadable: {exc}")
                continue
            if not np.isfinite(val_pred).all() or not np.isfinite(val_targets).all():
                extra_problems.append(f"{spec.trajectory_id}: non-finite validation arrays")
            link = (data["history"][int(best_epoch) - 1]).get("validation_prediction_link") or {}
            if link.get("sha256") != ab_engine.array_sha256(val_pred):
                extra_problems.append(f"{spec.trajectory_id}: best validation prediction link mismatch")
            selected[spec.trajectory_id] = {
                "attempt": attempt,
                "selected_epoch": int(best_epoch),
                "validation_MSE": float(data["history"][int(best_epoch) - 1]["validation_MSE"]),
                "validation_MAE": float(data["history"][int(best_epoch) - 1]["validation_MAE"]),
                "identity_sha256": (data.get("identity") or {}).get("identity_sha256"),
                "history_sha256": ab_protocol.sha256_file(Path(data["run_dir"]) / ab_protocol.RUN_FILES["history"]),
                "best_weights_sha256": ab_protocol.sha256_file(
                    Path(data["run_dir"]) / ab_protocol.RUN_FILES["best_weights"]
                )
                if (Path(data["run_dir"]) / ab_protocol.RUN_FILES["best_weights"]).is_file()
                else None,
                "arrays_sha256": ab_protocol.sha256_file(Path(data["run_dir"]) / ab_protocol.RUN_FILES["arrays"]),
                "validation_prediction_sha256": ab_engine.array_sha256(val_pred),
                "reused_attempt_rule": "earliest completed attempt by attempt number",
            }
        validation_status = gates.get("status")
        if extra_problems:
            validation_status = "fail" if validation_status == "pass" else validation_status
            gates.setdefault("reasons", []).extend(extra_problems)
            gates["extra_problems"] = extra_problems
        gates_sha = ab_protocol.content_sha256(gates)
        selection_payload: Dict[str, Any] = {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "report_version": ab_protocol.REPORT_VERSION,
            "grain": config.grain,
            "purpose": config.purpose,
            "epochs": int(config.epochs),
            "sample_epochs": int(config.sample_epochs),
            "tail_start_epoch": int(config.tail_start_epoch),
            "tail_end_epoch": int(config.tail_end_epoch),
            "protocol_identity_sha256": ab_protocol.protocol_identity_sha256(),
            "plan_sha256": ab_protocol.plan_payload(config)["plan_sha256"],
            "selection_rule": {
                "metric": "validation original-unit MSE",
                "range": [1, int(config.epochs)],
                "tie_break": "earliest epoch on an exact tie",
                "initialization_selected": False,
                "independent_fit_from_default_init": True,
            },
            "selected": selected,
            "trajectories": [spec.payload() for spec in specs],
            "validation_gates": gates,
            "validation_gates_sha256": gates_sha,
            "validation_status": validation_status,
            "test_unlocked": bool(validation_status == "pass"),
            "proof": {
                "data_source_sha256": (preflight.get("data") or {}).get("source_sha256"),
                "data_science_sha256": (preflight.get("data") or {}).get("science_sha256"),
                "node_keys_sha256": (preflight.get("data") or {}).get("node_keys_sha256"),
                "graph_manifest_sha256": preflight.get("graph_manifest_sha256"),
                "limits": config.limits.payload(),
                "device": config.device,
            },
            "scoring_rules": {
                "primary_metric": "unclipped inverse-scaled original-unit MAE, float64",
                "baselines": ["LastValue", "SharedRidge", "Zero"],
                "c_reference": "arithmetic mean of the three C MAEs per model seed",
                "benefit": "(reference_MAE - B_MAE) / reference_MAE",
                "positive_seed_fraction": ">= 2/3",
                "median_benefit_min": ab_protocol.GAIN_MIN,
                "b_rmse_degradation_vs_lastvalue_max": ab_protocol.RMSE_DEGRADATION_MAX,
                "zero_denominator": "non-assessable",
                "groups": [
                    "inactive",
                    "low",
                    "medium",
                    "high",
                    "covered_nonself_neighbor",
                    "uncovered_no_nonself_neighbor",
                ],
            },
            "budget_snapshot": config.limits.payload(),
            "frozen_at": ab_protocol.utc_now(),
        }
        selection_payload["selection_sha256"] = ab_protocol.content_sha256(selection_payload)
        _write_json(delivery / ab_protocol.DELIVERY_FILES["selection"], selection_payload)
        if validation_status != "pass":
            raise _record_pause(
                config,
                "select",
                "validation_gate_failed",
                {"validation_status": validation_status, "reasons": gates.get("reasons", [])},
            )
        return {
            "selection_path": str(delivery / ab_protocol.DELIVERY_FILES["selection"]),
            "selection_sha256": selection_payload["selection_sha256"],
            "validation_status": validation_status,
            "test_unlocked": True,
            "selected_count": len(selected),
        }
