"""T012 frozen test report: evaluate frozen checkpoints on the shared grid."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01
from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data

from .. import checks as t008_checks
from .. import data as t008_data
from .. import model as t008_model
from .. import protocol as t008_protocol
from . import checks as ab_checks
from . import claims as ab_claims
from . import data as ab_data
from . import engine as ab_engine
from . import evidence as ab_evidence
from . import gates as ab_gates
from . import graphs as ab_graphs
from . import ledger as ab_ledger
from . import protocol as ab_protocol
from . import runner as ab_runner
from . import state as ab_state

DISCLOSURES = (
    "The four-window test period has been viewed in prior research; this report is a fixed-evaluation-period development comparison.",
    "The graph construction cutoff time is unknown.",
    "Branch A retains the full-graph TopK summary and shared evolving weights; it does not remove all cross-node information flow.",
    "The common learning rate was selected on the T008 real graph for seed 0 and may favor branch B; results hold only under this common frozen setting.",
    "Stable benefits require the separate P01 five-seed and repeatability evidence; this sampled-repeat comparison does not generalize to all seeds.",
    "The three designated a/b pairs are the only repeatability evidence; b runs are excluded from benefit estimation.",
)


def _safe_key(trajectory_id: str) -> str:
    return "traj__" + trajectory_id.replace("-", "_")


def _group_map(test_metrics: Mapping[str, Any]) -> Dict[str, Any]:
    groups: Dict[str, Any] = {}
    for name, row in (test_metrics.get("activity_groups") or {}).items():
        if isinstance(row, Mapping):
            groups[name] = {
                "MAE": row.get("MAE"),
                "MSE": row.get("MSE"),
                "nodes": row.get("nodes"),
                "elements": row.get("elements"),
            }
    for name, row in (test_metrics.get("coverage_groups") or {}).items():
        if isinstance(row, Mapping):
            groups[name] = {
                "MAE": row.get("MAE"),
                "MSE": row.get("MSE"),
                "nodes": row.get("nodes"),
                "elements": row.get("elements"),
            }
    return groups


def _array_identity_hash(arr: Any) -> str:
    data = np.ascontiguousarray(arr)
    return ab_protocol.content_sha256(
        {
            "shape": list(data.shape),
            "sha256": ab_protocol.sha256_bytes(data.tobytes()),
        }
    )


def verify_baseline_identity(
    identity: Mapping[str, Any],
    *,
    data_identity: Mapping[str, Any],
    report_arrays: Any,
) -> None:
    """Reject baselines that do not match the frozen data grid identity."""
    for field in ("node_keys_sha256", "source_sha256"):
        if identity.get(field) != data_identity.get(field):
            raise ab_protocol.T012Error(
                f"baseline identity mismatch on {field}: "
                f"{identity.get(field)!r} != {data_identity.get(field)!r}"
            )
    if list(identity.get("starts") or []) != list(report_arrays.starts):
        raise ab_protocol.T012Error("baseline window starts differ from the frozen test grid")
    if identity.get("test_inputs_sha256") != _array_identity_hash(report_arrays.test_inputs):
        raise ab_protocol.T012Error("baseline test-input hash differs from the frozen grid")
    if identity.get("test_targets_sha256") != _array_identity_hash(report_arrays.test_targets):
        raise ab_protocol.T012Error("baseline test-target hash differs from the frozen grid")


def _verify_selection_frozen(
    config: ab_protocol.AblationConfig,
    selection: Mapping[str, Any],
    specs: Sequence[ab_protocol.TrajectorySpec],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    delivery = config.output_dir
    body = dict(selection)
    recorded = body.pop("selection_sha256", None)
    if recorded != ab_protocol.content_sha256(body):
        raise ab_protocol.T012Error("selection.json sha256 does not match its content")
    if selection.get("scientific_version") != ab_protocol.SCIENTIFIC_VERSION:
        raise ab_protocol.T012Error("selection is not T012 v2 evidence")
    if selection.get("grain") != config.grain or int(selection.get("epochs", -1)) != int(config.epochs):
        raise ab_protocol.T012Error("selection grain/epochs differ from the requested report")
    if selection.get("protocol_identity_sha256") != ab_protocol.protocol_identity_sha256():
        raise ab_protocol.T012Error("selection protocol identity differs from the current protocol")
    if not selection.get("test_unlocked"):
        raise ab_protocol.T012Paused("test_access_locked", {"validation_status": selection.get("validation_status")})
    tier = ab_engine.tier_for(config)
    gates = ab_gates.all_validation_gates(delivery, specs, config, tier)
    if gates.get("status") != "pass":
        raise ab_protocol.T012Error(
            f"recomputed validation gates are not pass: {gates.get('reasons')}"
        )
    if ab_protocol.content_sha256(gates) != selection.get("validation_gates_sha256"):
        raise ab_protocol.T012Error("frozen validation gate receipt does not match recomputed gates")
    selected = selection.get("selected") or {}
    if len(selected) != len(specs):
        raise ab_protocol.T012Error("selection does not freeze every required trajectory")
    for spec in specs:
        entry = selected.get(spec.trajectory_id)
        if not isinstance(entry, Mapping):
            raise ab_protocol.T012Error(f"{spec.trajectory_id}: missing from frozen selection")
        attempt = ab_evidence.find_completed_attempt(
            delivery, spec.trajectory_id, epochs=config.epochs
        )
        if attempt is None or int(attempt) != int(entry.get("attempt")):
            raise ab_protocol.T012Error(
                f"{spec.trajectory_id}: frozen attempt differs from the earliest valid attempt"
            )
        data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
        checked = ab_gates.check_history(data, config=config)
        if int(entry.get("selected_epoch", -1)) != int(checked.get("best_epoch_from_history", -2)):
            raise ab_protocol.T012Error(
                f"{spec.trajectory_id}: frozen epoch differs from the earliest minimum-MSE epoch"
            )
        root = Path(data["run_dir"])
        for field, filename in (
            ("history_sha256", ab_protocol.RUN_FILES["history"]),
            ("best_weights_sha256", ab_protocol.RUN_FILES["best_weights"]),
            ("arrays_sha256", ab_protocol.RUN_FILES["arrays"]),
        ):
            current = ab_protocol.sha256_file(root / filename)
            if current != entry.get(field):
                raise ab_protocol.T012Error(
                    f"{spec.trajectory_id}: frozen {field} differs from the delivered file"
                )
    return gates, selected


def _predict_test(
    *,
    config: ab_protocol.AblationConfig,
    spec: ab_protocol.TrajectorySpec,
    attempt: int,
    selection_entry: Mapping[str, Any],
    fit_bundle: ab_data.FitBundle,
    report_arrays: Any,
) -> Dict[str, Any]:
    import torch

    delivery = config.output_dir
    data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
    root = Path(data["run_dir"])
    best = ab_state.load_checkpoint(root / ab_protocol.RUN_FILES["best_weights"])
    if best.get("kind") != "t012_best":
        raise ab_protocol.T012Error(f"{spec.trajectory_id}: best checkpoint kind is not t012_best")
    if int(best.get("epoch", -1)) != int(selection_entry["selected_epoch"]):
        raise ab_protocol.T012Error(
            f"{spec.trajectory_id}: checkpoint epoch differs from the frozen selection"
        )
    if best.get("validation_prediction_sha256") != selection_entry.get("validation_prediction_sha256"):
        raise ab_protocol.T012Error(
            f"{spec.trajectory_id}: checkpoint validation prediction hash differs from selection"
        )
    fit_config = ab_engine.build_fit_config(config, spec)
    exec_graph, _binding = ab_graphs.load_execution_graph(
        delivery, grain=config.grain, label=spec.branch_label, arrays=fit_bundle.arrays
    )
    model = t008_model.build_model(
        int(fit_bundle.arrays.node_count), fit_config, add_self_loops=False
    )
    model.load_state_dict(
        {
            name: tensor.to(device=config.device, dtype=torch.float32)
            for name, tensor in best["model_state"].items()
        }
    )
    pred, relu_zero = t008_model.predict_sequence(
        model,
        report_arrays.test_inputs,
        exec_graph.edge_index_array(),
        float(best["scale"]),
        str(config.device),
    )
    if not np.isfinite(pred).all():
        raise ab_protocol.T012Error(f"{spec.trajectory_id}: test predictions are not finite")
    return {
        "prediction": np.ascontiguousarray(pred, dtype=np.float64),
        "relu_zero_fraction": float(relu_zero),
        "scale": float(best["scale"]),
        "exec_graph": exec_graph,
        "best": best,
        "data": data,
    }


def build_report(
    config: ab_protocol.AblationConfig,
    *,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    config.validate()
    delivery = config.output_dir
    specs = ab_protocol.trajectory_specs(
        config.grain, purpose=config.purpose, epochs=config.epochs
    )
    with ab_runner._single_worker(config, "report"):
        preflight = ab_runner._load_preflight(config)
        ab_runner._command_record(delivery, "report", argv)
        selection = ab_evidence.read_json(
            delivery / ab_protocol.DELIVERY_FILES["selection"], default=None
        )
        if not selection:
            raise ab_runner._record_pause(config, "report", "selection_required", {})
        try:
            gates, selected = _verify_selection_frozen(config, selection, specs)
        except ab_protocol.T012Paused as exc:
            raise ab_runner._record_pause(config, "report", exc.reason, exc.detail) from exc
        except ab_protocol.T012Error as exc:
            raise ab_runner._record_pause(
                config, "report", "frozen_selection_invalid", {"error": str(exc)}
            ) from exc

        fit_bundle = ab_data.load_fit_bundle(config.grain, demand_path=config.demand_path)
        ab_runner._verify_data_against_preflight(config, fit_bundle, preflight)

        # Only after the frozen selection and validation gates have been verified
        # is test-period data decoded.
        t007_data.TEST_ACCESS.arm("t012-report")
        try:
            report_bundle = ab_data.load_report_bundle(
                config.grain, demand_path=config.demand_path
            )
        finally:
            t007_data.TEST_ACCESS.disarm()
        ab_data.verify_report_identity(fit_bundle.identity, report_bundle.identity)
        if report_bundle.identity.get("source_sha256") != preflight["data"].get("source_sha256"):
            raise ab_runner._record_pause(
                config,
                "report",
                "test_sample_changed_after_freeze",
                {
                    "frozen_source_sha256": preflight["data"].get("source_sha256"),
                    "report_source_sha256": report_bundle.identity.get("source_sha256"),
                },
            )
        report_arrays = report_bundle.report_arrays
        adapter = ab_data.report_adapter(fit_bundle, report_bundle)
        ridge = t008_data.fit_shared_ridge_reference(adapter)
        baseline_preds = dict(t008_data.evaluate_report_baselines(adapter, report_arrays, ridge))
        baseline_preds["Zero"] = np.zeros_like(np.asarray(report_arrays.test_targets))
        baseline_identity = {
            "dataset": config.grain,
            "node_keys_sha256": report_bundle.identity.get("node_keys_sha256"),
            "source_sha256": report_bundle.identity.get("source_sha256"),
            "starts": list(report_arrays.starts),
            "test_inputs_sha256": ab_protocol.content_sha256(
                {
                    "shape": list(np.asarray(report_arrays.test_inputs).shape),
                    "sha256": ab_protocol.sha256_bytes(
                        np.ascontiguousarray(report_arrays.test_inputs).tobytes()
                    ),
                }
            ),
            "test_targets_sha256": ab_protocol.content_sha256(
                {
                    "shape": list(np.asarray(report_arrays.test_targets).shape),
                    "sha256": ab_protocol.sha256_bytes(
                        np.ascontiguousarray(report_arrays.test_targets).tobytes()
                    ),
                }
            ),
            "baseline_names": ["LastValue", "SharedRidge", "Zero"],
            "shared_ridge_selected_lambda": float(ridge["selected_lambda"]),
            "shared_ridge_validation": ridge["validation"],
        }
        verify_baseline_identity(
            baseline_identity,
            data_identity=report_bundle.identity,
            report_arrays=report_arrays,
        )

        coverage_mask = np.asarray(
            report_bundle.report_arrays.node_keys[:, 0]
        )  # placeholder; replaced below with real-graph coverage
        # Load the real-graph coverage from the frozen delivery manifest.
        _b_graph, _ = ab_graphs.load_execution_graph(
            delivery, grain=config.grain, label="B", arrays=fit_bundle.arrays
        )
        coverage_mask = np.asarray(_b_graph.has_nonself_neighbor, dtype=np.bool_)
        node_contexts = np.asarray(report_bundle.report_arrays.node_keys[:, 0], dtype=np.int64)
        activity_masks = {
            key: value
            for key, value in fit_bundle.masks.items()
            if key.startswith("activity_")
        }
        constant_mask = np.asarray(fit_bundle.masks["constant_train27"], dtype=np.bool_)

        predictions: Dict[str, np.ndarray] = {}
        per_a: Dict[str, Any] = {}
        per_b: Dict[str, Any] = {}
        for spec in specs:
            entry = selected[spec.trajectory_id]
            produced = _predict_test(
                config=config,
                spec=spec,
                attempt=int(entry["attempt"]),
                selection_entry=entry,
                fit_bundle=fit_bundle,
                report_arrays=report_arrays,
            )
            pred = produced["prediction"]
            predictions[spec.trajectory_id] = pred
            direct = p01_metrics.error_metrics(pred, report_arrays.test_targets)
            record: Dict[str, Any] = {
                "trajectory_id": spec.trajectory_id,
                "model_seed": int(spec.model_seed),
                "repeat_role": spec.repeat_role,
                "branch": spec.branch,
                "graph_seed": spec.graph_seed,
                "attempt": int(entry["attempt"]),
                "selected_epoch": int(entry["selected_epoch"]),
                "validation_best": (produced["data"].get("metrics") or {}).get("validation", {}).get("best", {}),
                "scale": produced["scale"],
                "relu_zero_fraction": produced["relu_zero_fraction"],
                "test_overall": {
                    "MSE": float(direct["MSE"]),
                    "MAE": float(direct["MAE"]),
                    "RMSE": float(direct["RMSE"]),
                    "elements": int(direct["elements"]),
                    "negative_prediction_fraction": float(direct.get("negative_prediction_ratio", 0.0)),
                },
                "clipping_sensitivity": {
                    "unclipped_MAE": float(direct["MAE"]),
                    "clipped_MAE": float(
                        p01_metrics.error_metrics(np.maximum(pred, 0.0), report_arrays.test_targets)["MAE"]
                    ),
                    "clipped_MSE": float(
                        p01_metrics.error_metrics(np.maximum(pred, 0.0), report_arrays.test_targets)["MSE"]
                    ),
                },
                "device": (produced["data"].get("provenance") or {})
                .get("environment", {})
                .get("device_actual", "unknown"),
            }
            if spec.repeat_role == "a":
                grouped = t008_checks.compute_grouped_forecast_metrics(
                    pred,
                    report_arrays.test_targets,
                    starts=list(report_arrays.starts),
                    activity_masks=activity_masks,
                    constant_mask=constant_mask,
                    coverage_mask=coverage_mask,
                    node_contexts=node_contexts,
                    baselines={
                        "LastValue": baseline_preds["LastValue"],
                        "SharedRidge": baseline_preds["SharedRidge"],
                        "Zero": baseline_preds["Zero"],
                    },
                )
                record["test_metrics"] = grouped
                record["groups"] = _group_map(grouped)
                per_a[spec.trajectory_id] = record
            else:
                per_b[spec.trajectory_id] = record

        # Test-period repetition check on the three designated pairs only.
        pair_rows: List[Dict[str, Any]] = []
        cross_backend: List[Dict[str, Any]] = []
        for a_id, b_id in ab_protocol.repeated_pair_ids(specs):
            a_rec = per_a[a_id]
            b_rec = per_b[b_id]
            a_mae = float(a_rec["test_overall"]["MAE"])
            b_mae = float(b_rec["test_overall"]["MAE"])
            devices = [str(a_rec["device"]), str(b_rec["device"])]
            same_backend = devices[0] == devices[1] and devices[0] in ("cpu", "cuda")
            max_abs = float(np.max(np.abs(predictions[a_id] - predictions[b_id])))
            if not same_backend:
                cross_backend.append(
                    {
                        "trajectory_a": a_id,
                        "trajectory_b": b_id,
                        "devices": devices,
                        "status": "reported_separately",
                    }
                )
                pair_rows.append(
                    {
                        "trajectory_a": a_id,
                        "trajectory_b": b_id,
                        "a_MAE": a_mae,
                        "b_MAE": b_mae,
                        "normalized_MAE_diff": abs(a_mae - b_mae) / max(1.0, a_mae, b_mae),
                        "max_abs_prediction_diff": max_abs,
                        "devices": devices,
                        "same_backend": False,
                        "tolerance": None,
                        "status": "fail",
                        "reasons": ["cross CPU/CUDA comparison cannot satisfy the same-backend repeat gate"],
                    }
                )
                continue
            tolerance = (
                ab_protocol.REPETITION_TOLERANCE_CUDA
                if devices[0] == "cuda"
                else ab_protocol.REPETITION_TOLERANCE_CPU
            )
            norm_diff = abs(a_mae - b_mae) / max(1.0, a_mae, b_mae)
            passed = norm_diff <= tolerance and math.isfinite(max_abs)
            pair_rows.append(
                {
                    "trajectory_a": a_id,
                    "trajectory_b": b_id,
                    "a_MAE": a_mae,
                    "b_MAE": b_mae,
                    "normalized_MAE_diff": norm_diff,
                    "max_abs_prediction_diff": max_abs,
                    "devices": devices,
                    "same_backend": True,
                    "tolerance": tolerance,
                    "status": "pass" if passed else "fail",
                    "reasons": [] if passed else ["test repeat exceeds tolerance"],
                }
            )
        test_repeat_pass = len(pair_rows) == 3 and all(p["status"] == "pass" for p in pair_rows)
        repetition = {
            "pairs": pair_rows,
            "cross_backend_reported_separately": cross_backend,
            "status": "pass" if test_repeat_pass else "fail",
            "required_pairs": 3,
            "rule": "abs(MAE_a-MAE_b)/max(1,MAE_a,MAE_b) <= 1e-6 CPU or 1e-4 CUDA; same backend only",
        }

        # Claim inputs per model seed (a runs only).
        lastvalue_metrics = p01_metrics.error_metrics(
            baseline_preds["LastValue"], report_arrays.test_targets
        )
        per_seed: Dict[str, Any] = {}
        for seed in ab_protocol.MODEL_SEEDS:
            a_id = f"a-s{seed}-A"
            b_id = f"a-s{seed}-B"
            c_ids = [f"a-s{seed}-C{g}" for g in ab_protocol.C_GRAPH_SEEDS]
            per_seed[str(seed)] = {
                "A": {
                    "MAE": per_a[a_id]["test_overall"]["MAE"],
                    "RMSE": per_a[a_id]["test_overall"]["RMSE"],
                    "groups": {k: {"MAE": v["MAE"]} for k, v in per_a[a_id]["groups"].items()},
                },
                "B": {
                    "MAE": per_a[b_id]["test_overall"]["MAE"],
                    "RMSE": per_a[b_id]["test_overall"]["RMSE"],
                    "groups": {k: {"MAE": v["MAE"]} for k, v in per_a[b_id]["groups"].items()},
                },
                "C": [
                    {
                        "graph_seed": g,
                        "MAE": per_a[f"a-s{seed}-C{g}"]["test_overall"]["MAE"],
                        "RMSE": per_a[f"a-s{seed}-C{g}"]["test_overall"]["RMSE"],
                        "groups": {
                            k: {"MAE": v["MAE"]}
                            for k, v in per_a[f"a-s{seed}-C{g}"]["groups"].items()
                        },
                    }
                    for g in ab_protocol.C_GRAPH_SEEDS
                ],
                "LastValue": {"RMSE": float(lastvalue_metrics["RMSE"])},
            }
        claim_inputs = {
            "seeds": list(ab_protocol.MODEL_SEEDS),
            "group_names": list(ab_claims.GROUPS),
            "per_seed": per_seed,
        }
        device_by_trajectory = {
            tid: str(rec["device"])
            for tid, rec in per_a.items()
            if tid.split("-")[0] == "a"
        }
        branch_of = {
            tid: rec["branch"] for tid, rec in per_a.items() if tid.split("-")[0] == "a"
        }
        environments = ab_evidence.training_environments(delivery, selected)
        environment_confounding = ab_claims.environment_confounding(
            environments, branch_of
        )
        claims = ab_claims.evaluate_claims(
            claim_inputs,
            formal_conclusion_allowed=bool(test_repeat_pass),
            environment_confounded=bool(environment_confounding["confounded"]),
            gate_reasons=(
                []
                if test_repeat_pass
                else ["test-period repetition gate failed; formal conclusion blocked"]
            ),
        )

        ledger = ab_ledger.SessionLedger.load_or_create(config, require_existing=True)
        cost_by_device: Dict[str, Any] = {}
        for entry in ledger.entries:
            key = str(entry.get("device", "unknown"))
            bucket = cost_by_device.setdefault(key, {"seconds": 0.0, "entries": 0})
            if entry.get("kind") in {"measured", "replayed"}:
                bucket["seconds"] += float(entry.get("seconds", 0.0))
                bucket["entries"] += 1

        month_labels = list(p01.MONTHS)
        test_months = {
            str(start): list(p01.window_target_months(start)) for start in report_arrays.starts
        }

        report: Dict[str, Any] = {
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "artifact_format_version": ab_protocol.ARTIFACT_FORMAT_VERSION,
            "report_version": ab_protocol.REPORT_VERSION,
            "protocol_identity_sha256": ab_protocol.protocol_identity_sha256(),
            "plan_sha256": preflight.get("plan_sha256"),
            "selection_sha256": selection.get("selection_sha256"),
            "grain": config.grain,
            "purpose": config.purpose,
            "epochs": int(config.epochs),
            "sample_epochs": int(config.sample_epochs),
            "test_labels_used": True,
            "split": {
                "train_starts": list(range(0, 19)),
                "validation_starts": [21],
                "test_starts": list(report_arrays.starts),
                "input_length": 6,
                "horizon": 3,
                "train_months": 27,
            },
            "test_grid": {
                "starts": list(report_arrays.starts),
                "target_months_by_start": test_months,
                "months": month_labels,
                "node_count": int(report_arrays.node_keys.shape[0]),
            },
            "baselines": {
                "identity": baseline_identity,
                "names": ["LastValue", "SharedRidge", "Zero"],
                "shared_ridge_selected_lambda": float(ridge["selected_lambda"]),
                "shared_ridge_validation": ridge["validation"],
                "prediction_sha256": {
                    name: ab_checks.array_sha256(pred)
                    for name, pred in baseline_preds.items()
                },
                "validation_scores": preflight.get("baselines", {}).get("scores"),
            },
            "per_a": per_a,
            "per_b": per_b,
            "claim_inputs": claim_inputs,
            "claims": claims,
            "test_repetition": repetition,
            "environment": {
                "by_trajectory": device_by_trajectory,
                "training_by_trajectory": environments,
                "confounding": environment_confounding,
            },
            "delivery_evidence": ab_checks.delivery_evidence_manifest(delivery, selection),
            "cost": {
                "by_device": cost_by_device,
                "ledger_summary": {
                    "ledger_id": ledger.ledger_id,
                    "total_charged_seconds": ledger.total_charged_seconds(),
                    "entry_count": len(ledger.entries),
                    "entries": ledger.entries,
                },
            },
            "disclosures": list(DISCLOSURES),
            "validation_gates_sha256": selection.get("validation_gates_sha256"),
            "selected_epochs": {
                tid: int(entry["selected_epoch"]) for tid, entry in selected.items()
            },
        }
        report["report_sha256"] = ab_protocol.content_sha256(report)

        report_dir = delivery / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        ab_runner._write_json(report_dir / "report.json", report)

        arrays_payload: Dict[str, np.ndarray] = {
            "test_targets": np.ascontiguousarray(report_arrays.test_targets, dtype=np.float64),
            "test_inputs": np.ascontiguousarray(report_arrays.test_inputs, dtype=np.float64),
            "node_keys": np.ascontiguousarray(report_arrays.node_keys, dtype=np.int64),
            "node_contexts": np.ascontiguousarray(node_contexts, dtype=np.int64),
            "starts": np.asarray(list(report_arrays.starts), dtype=np.int64),
            "months": np.asarray(month_labels, dtype="U16"),
            "constant_train27": constant_mask,
            "coverage_mask": coverage_mask,
            "lastvalue_test_prediction": np.ascontiguousarray(baseline_preds["LastValue"], dtype=np.float64),
            "sharedridge_test_prediction": np.ascontiguousarray(baseline_preds["SharedRidge"], dtype=np.float64),
            "zero_test_prediction": np.ascontiguousarray(baseline_preds["Zero"], dtype=np.float64),
        }
        for name, value in activity_masks.items():
            arrays_payload[name] = np.ascontiguousarray(value, dtype=np.bool_)
        for spec in specs:
            key = _safe_key(spec.trajectory_id)
            arrays_payload["test_prediction__" + key] = np.ascontiguousarray(
                predictions[spec.trajectory_id], dtype=np.float64
            )
            if spec.repeat_role == "a":
                data = ab_evidence.load_attempt(delivery, spec.trajectory_id, int(selected[spec.trajectory_id]["attempt"]))
                with np.load(Path(data["run_dir"]) / ab_protocol.RUN_FILES["arrays"], allow_pickle=False) as loaded:
                    arrays_payload["validation_prediction__" + key] = np.ascontiguousarray(
                        loaded["validation_prediction"], dtype=np.float64
                    )
                    arrays_payload["validation_targets__" + key] = np.ascontiguousarray(
                        loaded["validation_targets"], dtype=np.float64
                    )
        np.savez(report_dir / "arrays.npz", **arrays_payload)
        ab_runner._write_json(
            report_dir / "provenance.json",
            {
                "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                "protocol_identity": ab_protocol.protocol_identity_payload(),
                "selection_sha256": selection.get("selection_sha256"),
                "report_sha256": report["report_sha256"],
                "config": config.snapshot(),
                "data_identity": report_bundle.identity,
                "test_access": {
                    "armed_stage": "t012-report",
                    "disarmed": True,
                    "test_labels_used": True,
                },
                "source_manifest_sha256": ab_protocol.sha256_file(delivery / "source" / "manifest.json")
                if (delivery / "source" / "manifest.json").is_file()
                else None,
                "recorded": ab_protocol.utc_now(),
            },
        )
        ab_runner._write_json(report_dir / "command.json", {"argv": [str(v) for v in (argv or [])], "cwd": str(Path.cwd())})
        files: Dict[str, str] = {}
        for child in sorted(report_dir.rglob("*")):
            if child.is_file() and child.name not in {"artifacts-sha256.json", "recompute.json"}:
                rel = str(child.relative_to(report_dir))
                files[rel] = ab_protocol.sha256_file(child)
        ab_runner._write_json(
            report_dir / "artifacts-sha256.json",
            {
                "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                "generated": ab_protocol.utc_now(),
                "files": files,
            },
        )

        recompute = ab_checks.recompute_delivery(delivery)
        ab_runner._write_json(report_dir / "recompute.json", recompute)
        if not recompute.get("passed"):
            raise ab_runner._record_pause(
                config, "report", "saved_recompute_failed", recompute
            )
        if not test_repeat_pass:
            raise ab_runner._record_pause(
                config,
                "report",
                "test_repetition_gate_failed",
                {
                    "pairs": pair_rows,
                    "cross_backend": cross_backend,
                    "formal_conclusion_allowed": False,
                },
            )
        return {
            "report_dir": str(report_dir),
            "report_sha256": report["report_sha256"],
            "claims_status": claims.get("status"),
            "scope": claims.get("scope"),
            "formal_conclusion_allowed": claims.get("formal_conclusion_allowed"),
            "recompute": recompute,
        }
