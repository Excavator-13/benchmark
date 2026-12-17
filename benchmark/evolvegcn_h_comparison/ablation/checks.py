"""T012 saved-evidence verification and offline recomputation (pure NumPy)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics

from .. import checks as t008_checks
from . import claims as ab_claims
from . import evidence as ab_evidence
from . import gates as ab_gates
from . import protocol as ab_protocol


class RecomputeError(ValueError):
    pass


def array_sha256(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(arr)
    inner = hashlib.sha256(data.tobytes()).hexdigest()
    return ab_protocol.content_sha256(
        {"shape": list(data.shape), "dtype": str(data.dtype), "bytes_sha256": inner}
    )


def _array_identity_hash(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(arr)
    return ab_protocol.content_sha256(
        {"shape": list(data.shape), "sha256": ab_protocol.sha256_bytes(data.tobytes())}
    )


def _safe_key(trajectory_id: str) -> str:
    return "traj__" + trajectory_id.replace("-", "_")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _tree_diff(actual: Any, expected: Any, path: str, tolerance: float, diffs: List[str], limit: int = 20) -> None:
    if len(diffs) >= limit:
        return
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if set(actual) != set(expected):
            diffs.append(
                f"{path}: key set differs (missing={sorted(set(expected) - set(actual))}, "
                f"extra={sorted(set(actual) - set(expected))})"
            )
            return
        for key in sorted(actual):
            _tree_diff(actual[key], expected[key], f"{path}.{key}", tolerance, diffs, limit)
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            diffs.append(f"{path}: length {len(actual)} != {len(expected)}")
            return
        for index, (left, right) in enumerate(zip(actual, expected)):
            _tree_diff(left, right, f"{path}[{index}]", tolerance, diffs, limit)
        return
    if _is_number(actual) and _is_number(expected):
        if not (math.isfinite(float(actual)) and math.isfinite(float(expected))):
            if not (isinstance(actual, float) and math.isnan(actual) and isinstance(expected, float) and math.isnan(expected)):
                diffs.append(f"{path}: non-finite numeric comparison")
            return
        if abs(float(actual) - float(expected)) > tolerance:
            diffs.append(f"{path}: {actual!r} != {expected!r}")
        return
    if actual != expected:
        diffs.append(f"{path}: {actual!r} != {expected!r}")


def _max_numeric_diff(actual: Any, expected: Any, path: str = "") -> Tuple[float, str]:
    best = (0.0, "")
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        for key in set(actual) & set(expected):
            diff, where = _max_numeric_diff(actual[key], expected[key], f"{path}.{key}")
            if diff > best[0]:
                best = (diff, where)
        return best
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        for index, (left, right) in enumerate(zip(actual, expected)):
            diff, where = _max_numeric_diff(left, right, f"{path}[{index}]")
            if diff > best[0]:
                best = (diff, where)
        return best
    if _is_number(actual) and _is_number(expected):
        return abs(float(actual) - float(expected)), path
    return best


def _fail(reasons: List[str], **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "operation": "t012-recompute",
        "saved_only": True,
        "source_parquet_touched": False,
        "passed": False,
        "reasons": list(reasons),
    }
    payload.update(extra)
    return payload


_ROOT_EVIDENCE = (
    "config.json", "plan.json", "preflight.json", "graphs.json", "limits-history.json",
    "cost-sample.json", "pair-gate.json", "ledger.json", "commands.jsonl",
    "source/manifest.json", ab_protocol.ENV_SEGMENTS_FILE,
)
_RUN_EVIDENCE = (
    "config", "matrix", "identity", "provenance", "billing", "timing", "preprocessing",
    "baselines", "fit_diagnostics", "graph_source_edges", "last_recovery",
    "graph_audit", "graph_exec_edges", "graph_edges", "graph_coverage",
)


def _delivery_evidence_paths(delivery: Path, selection: Mapping[str, Any]) -> Dict[str, Path]:
    paths = {name: delivery / name for name in _ROOT_EVIDENCE}
    cost_sample = ab_evidence.read_json(paths[ab_protocol.DELIVERY_FILES["cost_sample"]], default={})
    for entry in cost_sample.get("entries", []):
        for projection in entry.get("by_device", {}).values():
            if not projection.get("measurement_only"):
                continue
            timing = Path(projection["timing_path"])
            if (not timing.is_relative_to("cost-measurements") or ".." in timing.parts
                    or timing.name != ab_protocol.RUN_FILES["timing"]):
                raise RecomputeError(f"invalid measurement evidence path: {timing}")
            for path in (timing, timing.with_name(ab_protocol.RUN_FILES["billing"])):
                paths[path.as_posix()] = delivery / path
    for branch in ("A", "B", "C0", "C1", "C2"):
        for file in ("exec_edges.npy", "nonself_edges.npy", "coverage.npy", "audit.json"):
            name = f"graphs/{branch}/{file}"
            paths[name] = delivery / name
    for tid, entry in selection["selected"].items():
        root = ab_evidence.attempt_dir(delivery, tid, int(entry["attempt"]))
        for name in _RUN_EVIDENCE:
            path = root / ab_protocol.RUN_FILES[name]
            paths[path.relative_to(delivery).as_posix()] = path
    name = ab_protocol.MIGRATIONS_FILE
    if (delivery / name).is_file():
        paths[name] = delivery / name
    return paths


def delivery_evidence_manifest(delivery: Path, selection: Mapping[str, Any]) -> Dict[str, Any]:
    result = {}
    for name, path in _delivery_evidence_paths(delivery, selection).items():
        if not path.is_file():
            raise RecomputeError(f"missing required delivered file: {name}")
        result[name] = {"sha256": ab_protocol.sha256_file(path), "bytes": path.stat().st_size}
    return result


def _verify_provenance(delivery: Path, selection: Mapping[str, Any], report: Mapping[str, Any],
                       provenance: Mapping[str, Any], reasons: List[str]) -> None:
    manifest = report.get("delivery_evidence")
    paths = _delivery_evidence_paths(delivery, selection)
    for name in paths.keys() | (manifest or {}).keys():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            reasons.append(f"invalid delivery evidence path: {name}")
            continue
        path = delivery / relative
        if not path.is_file():
            reasons.append(f"missing required delivered file: {name}")
        elif manifest is not None:
            entry = manifest.get(name)
            if not entry:
                reasons.append(f"delivery evidence manifest does not cover {name}")
                continue
            if name in {"commands.jsonl", ab_protocol.ENV_SEGMENTS_FILE, ab_protocol.MIGRATIONS_FILE}:
                with path.open("rb") as handle:
                    digest = hashlib.sha256(handle.read(int(entry["bytes"]))).hexdigest()
            elif name == "ledger.json":
                # Later accounting entries are checked against the frozen prefix below.
                continue
            else:
                digest = ab_protocol.sha256_file(path)
            if digest != entry["sha256"]:
                reasons.append(f"delivery evidence hash mismatch: {name}")

    source = delivery / "source"
    source_manifest = source / "manifest.json"
    if source_manifest.is_file():
        if ab_protocol.sha256_file(source_manifest) != provenance.get("source_manifest_sha256"):
            reasons.append("source/manifest.json hash differs from report provenance")
        source_doc = ab_evidence.read_json(source_manifest)
        source_files = source_doc.get("files") or {}
        protocol = source_doc.get("protocol") or {}
        if (protocol.get("path") != ab_protocol.PROTOCOL_REL or
                protocol.get("sha256") != (source_files.get(ab_protocol.PROTOCOL_REL) or {}).get("sha256")):
            reasons.append("source manifest is missing the matching protocol snapshot")
        for name, expected in source_files.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                reasons.append(f"invalid source snapshot path: {name}")
                continue
            path = source / relative
            if not path.is_file():
                reasons.append(f"missing source snapshot: source/{name}")
            elif ab_protocol.sha256_file(path) != expected["sha256"]:
                reasons.append(f"source snapshot hash mismatch: source/{name}")
        if "git_diff_bytes" in source_doc:
            patch = source / "git-diff.patch"
            if not patch.is_file() or patch.stat().st_size != source_doc["git_diff_bytes"]:
                reasons.append("missing or incomplete source/git-diff.patch")
            elif source_doc.get("git_diff_sha256") and ab_protocol.sha256_file(patch) != source_doc["git_diff_sha256"]:
                reasons.append("source/git-diff.patch hash mismatch")

    commands = delivery / "commands.jsonl"
    if commands.is_file():
        rows = [json.loads(line) for line in commands.read_text(encoding="utf-8").splitlines() if line.strip()]
        stages = {row["stage"] for row in rows}
        if not {"preflight", "cost-sample", "select", "report"} <= stages or not stages & {"fit", "resume"}:
            reasons.append("commands.jsonl is missing required stages")

    ledger = ab_evidence.read_json(delivery / "ledger.json")
    if ledger is not None:
        saved = report["cost"]["ledger_summary"]
        entries = ledger["entries"][:saved["entry_count"]]
        if ledger.get("ledger_id") != saved["ledger_id"] or entries != saved["entries"]:
            reasons.append("ledger.json identity or charges differ from the report")
        by_execution = {row["execution_id"]: row for row in entries}
        for tid, selected in selection["selected"].items():
            root = ab_evidence.attempt_dir(delivery, tid, int(selected["attempt"]))
            bill = ab_evidence.read_json(root / ab_protocol.RUN_FILES["billing"])
            if bill is None:
                continue
            entry = by_execution.get(bill.get("execution_id"), {})
            if (bill.get("ledger_id") != saved["ledger_id"] or entry.get("trajectory_id") != tid
                    or entry.get("attempt") != selected["attempt"]
                    or entry.get("seconds") != bill.get("execution_seconds")):
                reasons.append(f"{tid}: billing.json does not match the delivered ledger")


def verify_delivered_trajectories(
    delivery: Path,
    selection: Mapping[str, Any],
    *,
    tolerance: float = ab_protocol.RECOMPUTE_TOLERANCE,
) -> Dict[str, Any]:
    """Re-derive every trajectory's selection evidence from the actual delivery tree."""
    reasons: List[str] = []
    checked: Dict[str, Any] = {}
    required = (
        "history",
        "scores",
        "gradients",
        "metrics",
        "init_digest",
        "status",
        "best_weights",
        "arrays",
        "graph_audit",
        "graph_exec_edges",
        "graph_edges",
        "graph_coverage",
    )
    for trajectory_id, entry in (selection.get("selected") or {}).items():
        attempt = int(entry.get("attempt", 0))
        root = ab_evidence.attempt_dir(delivery, trajectory_id, attempt)
        missing = [
            ab_protocol.RUN_FILES[name]
            for name in required
            if not (root / ab_protocol.RUN_FILES[name]).is_file()
        ]
        if missing:
            reasons.append(f"{trajectory_id}: missing delivered file(s) {missing}")
            continue
        try:
            history_doc = json.loads((root / ab_protocol.RUN_FILES["history"]).read_text(encoding="utf-8"))
            gradients_doc = json.loads((root / ab_protocol.RUN_FILES["gradients"]).read_text(encoding="utf-8"))
            metrics = json.loads((root / ab_protocol.RUN_FILES["metrics"]).read_text(encoding="utf-8"))
            scores = json.loads((root / ab_protocol.RUN_FILES["scores"]).read_text(encoding="utf-8"))
            status = json.loads((root / ab_protocol.RUN_FILES["status"]).read_text(encoding="utf-8"))
            init_doc = json.loads((root / ab_protocol.RUN_FILES["init_digest"]).read_text(encoding="utf-8"))
        except Exception as exc:
            reasons.append(f"{trajectory_id}: unreadable evidence JSON: {exc}")
            continue
        history = list(history_doc.get("epochs") or [])
        updates = list(gradients_doc.get("updates") or [])
        epochs = int(selection.get("epochs", 0))
        if status.get("state") != "completed":
            reasons.append(f"{trajectory_id}: state is {status.get('state')!r}, not completed")
        if len(history) != epochs:
            reasons.append(f"{trajectory_id}: history has {len(history)} epochs, expected {epochs}")
            continue
        if [int(r.get("epoch", -1)) for r in history] != list(range(1, epochs + 1)):
            reasons.append(f"{trajectory_id}: history epoch sequence is not contiguous 1..{epochs}")
        if len(updates) != epochs:
            reasons.append(f"{trajectory_id}: gradient record count {len(updates)} != {epochs}")
        for index, record in enumerate(history):
            if int(record.get("updates", -1)) != index + 1:
                reasons.append(f"{trajectory_id}: epoch {index + 1} updates != {index + 1}")
            for field in (
                "validation_MSE",
                "validation_MAE",
                "online_train_loss_mixed_parameters",
                "pre_clip_norm_max",
                "initial_weight_grad_norm_pre_clip",
            ):
                value = record.get(field)
                if not _is_number(value) or not math.isfinite(float(value)):
                    reasons.append(f"{trajectory_id}: epoch {index + 1} missing/non-finite {field}")
            if record.get("clipped_updates") not in (0, 1, True, False):
                reasons.append(f"{trajectory_id}: epoch {index + 1} has no clipping decision")
            if not (record.get("validation_prediction_link") or {}).get("sha256"):
                reasons.append(f"{trajectory_id}: epoch {index + 1} has no validation prediction link")
            topk = record.get("topk_saturation") or {}
            if not topk.get("train") or not topk.get("validation"):
                reasons.append(f"{trajectory_id}: epoch {index + 1} has no TopK saturation diagnostic")
        for index, (record, gradient) in enumerate(zip(history, updates)):
            if int(gradient.get("epoch", -1)) != index + 1 or int(gradient.get("update", -1)) != index + 1:
                reasons.append(f"{trajectory_id}: gradient record {index} epoch/update mismatch")
            if gradient.get("pre_clip_norm") != record.get("pre_clip_norm_max"):
                reasons.append(f"{trajectory_id}: epoch {index + 1} gradient norm differs from history")
            if bool(gradient.get("clipped")) != bool(record.get("clipped_updates")):
                reasons.append(f"{trajectory_id}: epoch {index + 1} clipping decision differs")
            if gradient.get("train_loss_scaled") != record.get("online_train_loss_mixed_parameters"):
                reasons.append(f"{trajectory_id}: epoch {index + 1} training loss differs")

        values = [float(r["validation_MSE"]) for r in history]
        minimum = min(values)
        earliest = values.index(minimum) + 1
        if int(entry.get("selected_epoch", -1)) != earliest:
            reasons.append(
                f"{trajectory_id}: selected epoch {entry.get('selected_epoch')} != earliest minimum {earliest}"
            )
        if int((metrics.get("best") or {}).get("epoch", -1)) != earliest:
            reasons.append(f"{trajectory_id}: metrics best epoch differs from reconstructed earliest epoch")
        if abs(float((metrics.get("best") or {}).get("validation", {}).get("MSE", "nan")) - minimum) > tolerance:
            reasons.append(f"{trajectory_id}: metrics best validation MSE differs from history minimum")

        arrays_path = root / ab_protocol.RUN_FILES["arrays"]
        try:
            with np.load(arrays_path, allow_pickle=False) as loaded:
                val_pred = np.asarray(loaded["validation_prediction"], dtype=np.float64)
                val_gold = np.asarray(loaded["validation_targets"], dtype=np.float64)
        except Exception as exc:
            reasons.append(f"{trajectory_id}: arrays.npz is missing validation prediction/labels: {exc}")
            continue
        if not np.isfinite(val_pred).all() or not np.isfinite(val_gold).all():
            reasons.append(f"{trajectory_id}: validation prediction/labels are not finite")
        if val_pred.shape != val_gold.shape:
            reasons.append(f"{trajectory_id}: validation prediction shape differs from labels")
        link = (history[earliest - 1].get("validation_prediction_link") or {}).get("sha256")
        if link != array_sha256(val_pred):
            reasons.append(f"{trajectory_id}: best validation prediction link does not match arrays.npz")
        if entry.get("validation_prediction_sha256") != array_sha256(val_pred):
            reasons.append(f"{trajectory_id}: frozen selection prediction hash differs from arrays.npz")
        if entry.get("history_sha256") != ab_protocol.sha256_file(root / ab_protocol.RUN_FILES["history"]):
            reasons.append(f"{trajectory_id}: history file hash differs from frozen selection")
        if entry.get("best_weights_sha256") != ab_protocol.sha256_file(root / ab_protocol.RUN_FILES["best_weights"]):
            reasons.append(f"{trajectory_id}: best weights hash differs from frozen selection")
        if entry.get("arrays_sha256") != ab_protocol.sha256_file(arrays_path):
            reasons.append(f"{trajectory_id}: arrays file hash differs from frozen selection")
        reproduced = p01_metrics.error_metrics(val_pred, val_gold)
        best_metrics = ((metrics.get("validation") or {}).get("best") or {})
        if abs(float(reproduced["MAE"]) - float(best_metrics.get("MAE", "nan"))) > 1e-12:
            reasons.append(f"{trajectory_id}: validation best MAE differs from recomputed arrays")
        if abs(float(reproduced["MSE"]) - float(best_metrics.get("MSE", "nan"))) > 1e-12:
            reasons.append(f"{trajectory_id}: validation best MSE differs from recomputed arrays")
        if not init_doc.get("sha256"):
            reasons.append(f"{trajectory_id}: init-digest has no sha256")
        checked[trajectory_id] = {
            "attempt": attempt,
            "epochs": epochs,
            "reconstructed_best_epoch": earliest,
            "history_sha256": entry.get("history_sha256"),
            "best_weights_present": True,
            "validation_prediction_sha256": entry.get("validation_prediction_sha256"),
        }
    return {"checked": checked, "reasons": reasons}


def recompute_delivery(
    delivery_dir: Path,
    *,
    tolerance: float = ab_protocol.RECOMPUTE_TOLERANCE,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify frozen identity, regenerate metrics/repeats/claims from saved arrays.

    Does not open source Parquet files, retrain, or import torch.
    """
    delivery = Path(delivery_dir)
    reasons: List[str] = []
    selection_path = delivery / ab_protocol.DELIVERY_FILES["selection"]
    report_dir = delivery / "report"
    report_path = report_dir / "report.json"
    arrays_path = report_dir / "arrays.npz"
    manifest_path = report_dir / "artifacts-sha256.json"
    for path, label in (
        (selection_path, "selection.json"),
        (report_path, "report/report.json"),
        (arrays_path, "report/arrays.npz"),
        (manifest_path, "report/artifacts-sha256.json"),
    ):
        if not path.is_file():
            return _fail([f"missing required delivered file: {label}"])

    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail([f"cannot read delivered JSON evidence: {exc}"])

    # integrity of the report directory
    files = manifest.get("files") or {}
    for rel, expected in files.items():
        target = report_dir / rel
        if not target.is_file():
            reasons.append(f"report artifact missing: {rel}")
        elif ab_protocol.sha256_file(target) != expected:
            reasons.append(f"report artifact hash mismatch: {rel}")
    for required in ("report.json", "arrays.npz", "provenance.json"):
        if required not in files:
            reasons.append(f"report artifact manifest does not cover {required}")

    selection_body = dict(selection)
    recorded_selection = selection_body.pop("selection_sha256", None)
    if recorded_selection != ab_protocol.content_sha256(selection_body):
        reasons.append("selection.json sha256 does not match its content")
    report_body = dict(report)
    recorded_report = report_body.pop("report_sha256", None)
    if recorded_report != ab_protocol.content_sha256(report_body):
        reasons.append("report.json sha256 does not match its content")
    if report.get("selection_sha256") != selection.get("selection_sha256"):
        reasons.append("report selection_sha256 differs from selection.json")
    if report.get("scientific_version") != ab_protocol.SCIENTIFIC_VERSION:
        reasons.append("report scientific_version is not T012 v2")
    if report.get("protocol_identity_sha256") != selection.get("protocol_identity_sha256"):
        reasons.append("report protocol identity differs from frozen selection")
    if report.get("validation_gates_sha256") != selection.get("validation_gates_sha256"):
        reasons.append("report validation gate receipt differs from frozen selection")
    if not selection.get("test_unlocked"):
        reasons.append("selection is not test-unlocked")
    # Re-derive the frozen validation gate receipt from the delivered evidence;
    # a forged receipt whose hash was recomputed must still fail here.
    try:
        binding = json.loads((delivery / "config.json").read_text(encoding="utf-8"))
        cfg = ab_protocol.AblationConfig.from_payload(binding["config"])
        specs = ab_protocol.trajectory_specs(
            cfg.grain, purpose=cfg.purpose, epochs=cfg.epochs
        )
        if cfg.purpose == "formal":
            diag = (10, 50, 100, 200, 300, 400, 500)
        else:
            diag = tuple(
                sorted(
                    {
                        int(cfg.sample_epochs),
                        int(cfg.tail_start_epoch),
                        int(cfg.epochs),
                    }
                )
            )
        tier = SimpleNamespace(
            id=f"{cfg.purpose}-{cfg.epochs}",
            epochs=int(cfg.epochs),
            diagnostic_epochs=diag,
            tail_start_epoch=int(cfg.tail_start_epoch),
            tail_end_epoch=int(cfg.tail_end_epoch),
            allowed_learning_rates=(float(cfg.learning_rate),),
        )
        rederived = ab_gates.all_validation_gates(delivery, specs, cfg, tier)
        if rederived.get("status") != "pass":
            reasons.append("validation gates do not re-derive to pass from delivered evidence")
        if ab_protocol.content_sha256(rederived) != selection.get("validation_gates_sha256"):
            reasons.append("frozen validation gate receipt does not match re-derived gates")
    except Exception as exc:
        reasons.append(f"cannot re-derive validation gates: {exc}")

    try:
        with np.load(arrays_path, allow_pickle=False) as loaded:
            arrays = {key: np.array(loaded[key]) for key in loaded.files}
    except Exception as exc:
        return _fail(reasons + [f"cannot read report arrays: {exc}"])

    # validate frozen trajectory delivery (history, selection, weights, arrays)
    trajectory_verify = verify_delivered_trajectories(delivery, selection, tolerance=tolerance)
    reasons.extend(trajectory_verify["reasons"])

    # baseline identity / hashes
    baseline_identity = (report.get("baselines") or {}).get("identity") or {}
    provenance_path = report_dir / "provenance.json"
    provenance = {}
    if provenance_path.is_file():
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except Exception:
            provenance = {}
    try:
        _verify_provenance(delivery, selection, report, provenance, reasons)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        reasons.append(f"invalid delivered provenance: {exc}")
    data_identity = provenance.get("data_identity") or {}
    for field in ("node_keys_sha256", "source_sha256"):
        expected = data_identity.get(field)
        if expected is None:
            expected = (selection.get("proof") or {}).get(field)
        if baseline_identity.get(field) != expected:
            reasons.append(f"baseline identity mismatch on {field}")
    baseline_names = {"LastValue": "lastvalue_test_prediction", "SharedRidge": "sharedridge_test_prediction", "Zero": "zero_test_prediction"}
    saved_hashes = (report.get("baselines") or {}).get("prediction_sha256") or {}
    for name, key in baseline_names.items():
        if key not in arrays:
            reasons.append(f"report arrays missing baseline prediction {name}")
        elif saved_hashes.get(name) != array_sha256(arrays[key]):
            reasons.append(f"baseline prediction hash mismatch for {name}")

    node_contexts = arrays.get("node_contexts")
    coverage_mask = arrays.get("coverage_mask")
    constant_mask = arrays.get("constant_train27")
    if node_contexts is None or coverage_mask is None or constant_mask is None:
        return _fail(reasons + ["report arrays missing masks/contexts"])
    activity_masks = {key: arrays[key] for key in arrays if key.startswith("activity_")}
    starts = [int(v) for v in np.asarray(arrays.get("starts", [])).tolist()]
    targets = arrays.get("test_targets")
    if targets is None:
        return _fail(reasons + ["report arrays missing test targets"])
    if starts != [24, 25, 26, 27]:
        reasons.append(f"unexpected saved test starts {starts}")
    if list(baseline_identity.get("starts") or []) != starts:
        reasons.append("baseline identity starts differ from the saved test grid")
    if arrays.get("test_inputs") is not None and baseline_identity.get(
        "test_inputs_sha256"
    ) != _array_identity_hash(arrays["test_inputs"]):
        reasons.append("baseline test-input identity hash differs from saved inputs")
    if baseline_identity.get("test_targets_sha256") != _array_identity_hash(targets):
        reasons.append("baseline test-target identity hash differs from saved targets")

    max_diff = 0.0
    worst_path = ""
    diffs: List[str] = []
    recomputed_records: Dict[str, Any] = {}
    per_a = report.get("per_a") or {}
    predictions: Dict[str, np.ndarray] = {}
    for trajectory_id, record in per_a.items():
        key = _safe_key(trajectory_id)
        pred = arrays.get("test_prediction__" + key)
        if pred is None:
            reasons.append(f"{trajectory_id}: report arrays missing test prediction")
            continue
        predictions[trajectory_id] = pred
        if pred.shape != targets.shape:
            reasons.append(f"{trajectory_id}: test prediction shape differs from labels")
            continue
        if not np.isfinite(pred).all() or not np.isfinite(targets).all():
            reasons.append(f"{trajectory_id}: non-finite test prediction or label")
            continue
        if record.get("device"):
            pass
        grouped = t008_checks.compute_grouped_forecast_metrics(
            pred,
            targets,
            starts=starts,
            activity_masks=activity_masks,
            constant_mask=constant_mask,
            coverage_mask=coverage_mask,
            node_contexts=node_contexts,
            baselines={
                "LastValue": arrays["lastvalue_test_prediction"],
                "SharedRidge": arrays["sharedridge_test_prediction"],
                "Zero": arrays["zero_test_prediction"],
            },
        )
        direct = p01_metrics.error_metrics(pred, targets)
        local_before = len(diffs)
        _tree_diff(grouped, record.get("test_metrics"), f"per_a.{trajectory_id}.test_metrics", tolerance, diffs)
        _tree_diff(
            {
                "MSE": float(direct["MSE"]),
                "MAE": float(direct["MAE"]),
                "RMSE": float(direct["RMSE"]),
                "elements": int(direct["elements"]),
                "negative_prediction_fraction": float(direct.get("negative_prediction_ratio", 0.0)),
            },
            record.get("test_overall"),
            f"per_a.{trajectory_id}.test_overall",
            tolerance,
            diffs,
        )
        clipped_mae = float(
            p01_metrics.error_metrics(np.maximum(pred, 0.0), targets)["MAE"]
        )
        _tree_diff(
            clipped_mae,
            (record.get("clipping_sensitivity") or {}).get("clipped_MAE"),
            f"per_a.{trajectory_id}.clipping_sensitivity.clipped_MAE",
            tolerance,
            diffs,
        )
        recomputed_records[trajectory_id] = {
            "test_metrics": grouped,
            "test_overall": {
                "MSE": float(direct["MSE"]),
                "MAE": float(direct["MAE"]),
                "RMSE": float(direct["RMSE"]),
                "elements": int(direct["elements"]),
                "negative_prediction_fraction": float(direct.get("negative_prediction_ratio", 0.0)),
            },
            "groups": {
                **{k: {"MAE": v.get("MAE"), "MSE": v.get("MSE"), "nodes": v.get("nodes")} for k, v in (grouped.get("activity_groups") or {}).items() if isinstance(v, Mapping)},
                **{k: {"MAE": v.get("MAE"), "MSE": v.get("MSE"), "nodes": v.get("nodes")} for k, v in (grouped.get("coverage_groups") or {}).items() if isinstance(v, Mapping)},
            },
        }
        if len(diffs) > local_before:
            continue

    # validation evidence from saved arrays vs report record
    for trajectory_id, record in per_a.items():
        key = _safe_key(trajectory_id)
        val_pred = arrays.get("validation_prediction__" + key)
        val_gold = arrays.get("validation_targets__" + key)
        if val_pred is None or val_gold is None:
            reasons.append(f"{trajectory_id}: report arrays missing validation prediction/labels")
            continue
        val_metric = p01_metrics.error_metrics(val_pred, val_gold)
        best = record.get("validation_best") or {}
        if abs(float(val_metric["MSE"]) - float(best.get("MSE", "nan"))) > tolerance:
            reasons.append(f"{trajectory_id}: validation best MSE does not match saved validation arrays")
        if abs(float(val_metric["MAE"]) - float(best.get("MAE", "nan"))) > tolerance:
            reasons.append(f"{trajectory_id}: validation best MAE does not match saved validation arrays")

    # replicate test repetition from saved predictions
    repetition = report.get("test_repetition") or {}
    recomputed_pairs: List[Dict[str, Any]] = []
    if arrays.get("test_prediction__" + _safe_key("b-s0-A")) is None:
        pass
    pair_ids = [("a-s0-A", "b-s0-A"), ("a-s0-B", "b-s0-B"), ("a-s0-C0", "b-s0-C0")]
    for a_id, b_id in pair_ids:
        a_pred = arrays.get("test_prediction__" + _safe_key(a_id))
        b_pred = arrays.get("test_prediction__" + _safe_key(b_id))
        if a_pred is None or b_pred is None:
            reasons.append(f"missing saved test prediction for pair {a_id}/{b_id}")
            continue
        a_mae = float(p01_metrics.error_metrics(a_pred, targets)["MAE"])
        b_mae = float(p01_metrics.error_metrics(b_pred, targets)["MAE"])
        max_abs = float(np.max(np.abs(a_pred - b_pred))) if a_pred.size else 0.0
        norm = abs(a_mae - b_mae) / max(1.0, a_mae, b_mae)
        recomputed_pairs.append(
            {
                "trajectory_a": a_id,
                "trajectory_b": b_id,
                "a_MAE": a_mae,
                "b_MAE": b_mae,
                "normalized_MAE_diff": norm,
                "max_abs_prediction_diff": max_abs,
            }
        )
    recorded_pairs = {f"{p.get('trajectory_a')}/{p.get('trajectory_b')}": p for p in (repetition.get("pairs") or [])}
    for pair in recomputed_pairs:
        key = f"{pair['trajectory_a']}/{pair['trajectory_b']}"
        recorded = recorded_pairs.get(key)
        if recorded is None:
            reasons.append(f"report missing repeat pair {key}")
            continue
        for field in ("a_MAE", "b_MAE", "normalized_MAE_diff", "max_abs_prediction_diff"):
            if abs(float(pair[field]) - float(recorded.get(field, "nan"))) > max(tolerance, 1e-12):
                reasons.append(f"repeat pair {key} field {field} differs from saved arrays")

    # re-evaluate claims
    try:
        claim_inputs = report.get("claim_inputs")
        environment_receipt = report.get("environment") or {}
        environments = ab_evidence.training_environments(delivery, selection["selected"])
        branches = {spec.trajectory_id: spec.branch for spec in specs if spec.repeat_role == "a"}
        confounding = ab_claims.environment_confounding(environments, branches)
        saved_confounding = environment_receipt.get("confounding") or {}
        if "training_by_trajectory" in environment_receipt:
            _tree_diff(environments, environment_receipt["training_by_trajectory"],
                       "environment.training_by_trajectory", tolerance, diffs)
            _tree_diff(confounding, saved_confounding, "environment.confounding", tolerance, diffs)
        elif confounding["confounded"] != saved_confounding.get("confounded"):
            reasons.append("environment confounding differs from delivered trajectory evidence")
        claims = ab_claims.evaluate_claims(
            claim_inputs,
            formal_conclusion_allowed=bool(repetition.get("status") == "pass"),
            environment_confounded=confounding["confounded"],
            gate_reasons=(
                []
                if repetition.get("status") == "pass"
                else ["test-period repetition gate failed; formal conclusion blocked"]
            ),
        )
        _tree_diff(claims, report.get("claims"), "claims", tolerance, diffs)
        # recompute claim inputs from saved metrics
        rebuilt_inputs = _rebuild_claim_inputs(recomputed_records, arrays, starts)
        if rebuilt_inputs is not None:
            _tree_diff(rebuilt_inputs, claim_inputs, "claim_inputs", tolerance, diffs)
    except Exception as exc:
        reasons.append(f"claim recomputation failed: {exc}")

    diffs = (diffs + reasons)[:40]
    for diff in diffs:
        if diff not in reasons:
            reasons.append(diff)
    max_diff, worst_path = _max_numeric_diff(
        {k: {"test_metrics": v["test_metrics"], "test_overall": v["test_overall"]} for k, v in recomputed_records.items()},
        {k: {"test_metrics": record.get("test_metrics"), "test_overall": record.get("test_overall")} for k, record in per_a.items()},
    )
    payload: Dict[str, Any] = {
        "operation": "t012-recompute",
        "saved_only": True,
        "source_parquet_touched": False,
        "passed": not reasons and bool(per_a) and len(per_a) == 15,
        "tolerance": float(tolerance),
        "selection_sha256": selection.get("selection_sha256"),
        "report_sha256": report.get("report_sha256"),
        "checked": {
            "trajectories": len(per_a),
            "recomputed_metrics": len(recomputed_records),
            "pairs": len(recomputed_pairs),
        },
        "max_abs_diff": float(max_diff),
        "worst_field": worst_path,
        "reasons": reasons[:40],
        "claims_status": (report.get("claims") or {}).get("status"),
    }
    if not payload["passed"] and not payload["reasons"]:
        payload["reasons"] = ["no a-trajectory metrics recomputed"]
    if output_path is not None:
        _write_exclusive(Path(output_path), delivery, payload)
        payload = {**payload, "output_path": str(output_path)}
    return payload


def _rebuild_claim_inputs(
    recomputed_records: Mapping[str, Any],
    arrays: Mapping[str, Any],
    starts: Sequence[int],
) -> Optional[Dict[str, Any]]:
    if not all(tid in recomputed_records for tid in ab_protocol_required_ids()):
        return None
    targets = arrays["test_targets"]
    lv = p01_metrics.error_metrics(arrays["lastvalue_test_prediction"], targets)
    per_seed: Dict[str, Any] = {}
    for seed in ab_protocol.MODEL_SEEDS:
        a_id, b_id = f"a-s{seed}-A", f"a-s{seed}-B"
        c_ids = [f"a-s{seed}-C{g}" for g in ab_protocol.C_GRAPH_SEEDS]
        def _block(tid: str) -> Dict[str, Any]:
            rec = recomputed_records[tid]
            groups = {k: {"MAE": v.get("MAE")} for k, v in rec["groups"].items()}
            return {
                "MAE": rec["test_overall"]["MAE"],
                "RMSE": rec["test_overall"]["RMSE"],
                "groups": groups,
            }
        per_seed[str(seed)] = {
            "A": _block(a_id),
            "B": _block(b_id),
            "C": [{"graph_seed": g, **_block(f"a-s{seed}-C{g}")} for g in ab_protocol.C_GRAPH_SEEDS],
            "LastValue": {"RMSE": float(lv["RMSE"])},
        }
    return {
        "seeds": list(ab_protocol.MODEL_SEEDS),
        "group_names": list(ab_claims.GROUPS),
        "per_seed": per_seed,
    }


def ab_protocol_required_ids() -> List[str]:
    ids = []
    for seed in ab_protocol.MODEL_SEEDS:
        for label in ("A", "B", "C0", "C1", "C2"):
            ids.append(f"a-s{seed}-{label}")
    return ids


def _write_exclusive(path: Path, delivery: Path, payload: Any) -> None:
    path = Path(path)
    if path.exists():
        raise RecomputeError(f"refusing to overwrite existing output: {path}")
    resolved = path.resolve()
    base = Path(delivery).resolve()
    if resolved == base or base in resolved.parents:
        raise RecomputeError("output path must not be inside the recomputed delivery directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
